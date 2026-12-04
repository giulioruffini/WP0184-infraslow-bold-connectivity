"""Pinned, serial entry point for the accepted R1 isolated-node stage.

Usage: ../.venv/bin/python r1_stage1_launch.py APPROVAL_JSON APPROVAL_SHA256
The approval supplies reviewed hashes and a conservative carry-forward charge.
No later stage, automatic restart, or alternate case selection is available here.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
STATUS = "STAGE1_ONLY_ACCEPTED"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_approval(path, expected_sha, root=ROOT):
    if sha(path) != expected_sha:
        raise RuntimeError("approval hash mismatch")
    approval = json.loads(Path(path).read_text())
    if approval.get("status") != STATUS or approval.get("stage") != 1:
        raise RuntimeError("approval does not release Stage 1 alone")
    if approval.get("case_count") != 60 or approval.get("workers") != 1:
        raise RuntimeError("approval changes the serial 60-case stage")
    pins = approval["pins"]
    for rel, expected in pins.items():
        p = (root / rel).resolve()
        if not p.is_relative_to(root.resolve()) or sha(p) != expected:
            raise RuntimeError(f"reviewed pin mismatch: {rel}")
    if approval["accepted_manifest_path"] not in pins:
        raise RuntimeError("accepted manifest is not pinned")
    return approval


def check_process_snapshot(snapshot, own_pid):
    """Ignore this invocation's ancestry, retaining every unrelated launcher.

    Parent shells can carry the entire launch command in their argv. Use the
    PID/PPID tree from one snapshot rather than matching that text as a job.
    An incomplete, cyclic or malformed ancestry refuses the launch.
    """
    rows = {}
    for line in snapshot.splitlines():
        if not line.strip():
            continue
        parts = line.strip().split(maxsplit=2)
        if len(parts) != 3:
            raise RuntimeError("malformed process snapshot")
        try:
            pid, ppid = int(parts[0]), int(parts[1])
        except ValueError as exc:
            raise RuntimeError("malformed process identifiers") from exc
        if pid < 0 or ppid < 0 or pid in rows:
            raise RuntimeError("invalid or duplicate process identifier")
        rows[pid] = (ppid, parts[2])
    ancestry, current = set(), own_pid
    while current != 0:
        if current in ancestry or current not in rows:
            raise RuntimeError("incomplete or cyclic launcher ancestry")
        ancestry.add(current)
        current = rows[current][0]
    hits = []
    pattern = re.compile(r"(?:^|[/\s])(?:network82_[\w]+_launch|r1_stage[1-4]_launch)\.py(?:\s|$)")
    excluded = []
    for pid, (ppid, command) in rows.items():
        if pattern.search(command):
            if pid in ancestry:
                excluded.append(pid)
            else:
                hits.append(f"{pid} {ppid} {command}")
    if hits:
        raise RuntimeError("other campaign launcher present: " + "; ".join(hits))
    return {"command": "ps -axo pid=,ppid=,command=", "competing_launchers": [],
            "own_pid": own_pid, "ancestor_pids": sorted(ancestry - {own_pid}),
            "excluded_matching_pids": sorted(excluded)}


def competing_jobs():
    proc = subprocess.run(["ps", "-axo", "pid=,ppid=,command="],
                          capture_output=True, text=True, check=True)
    return check_process_snapshot(proc.stdout, os.getpid())


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        raise SystemExit(__doc__)
    started = time.time()
    path, expected_sha = Path(args[0]).resolve(), args[1]
    approval = read_approval(path, expected_sha, ROOT)
    competition = competing_jobs()
    # Verify source bytes before importing the reviewed scientific modules.
    import r1_stage1 as s1
    import r1_store as rs

    def checked_pins():
        a = read_approval(path, expected_sha, ROOT)
        return dict(a["pins"], approval_sha256=expected_sha)

    checked_pins()
    out = ROOT / approval["output_path"]
    ledger_path = ROOT / approval["ledger_path"]
    receipt_path = ROOT / approval["receipt_path"]
    for p in (out, ledger_path, receipt_path):
        if p.exists():
            raise FileExistsError(f"refusing to overwrite {p}")
    manifest = json.loads((ROOT / approval["accepted_manifest_path"]).read_text())["stage1_manifest"]
    if len(manifest) != 60 or len({c["id"] for c in manifest}) != 60:
        raise RuntimeError("accepted manifest is not 60 distinct cases")
    caps = approval["caps"]
    carry = approval["carry_forward"]
    if (carry["processing_s"] + 600 + caps["summary_reserve_s"] > caps["processing_s"]
            or carry["active_elapsed_s"] + 600 + caps["summary_reserve_s"] > caps["elapsed_s"]
            or carry["output_bytes"] + approval["stage1_output_reservation_bytes"] > caps["output_bytes"]):
        raise RuntimeError("Stage-1 forecast exceeds a cumulative cap")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with receipt_path.open("x") as f:
        json.dump({"status": "started", "approval_sha256": expected_sha}, f)
    ledger = rs.Ledger(str(ledger_path))
    ledger.add(kind="job_done", job="pre_stage1_carry_forward", charged_s=carry["processing_s"],
               output_bytes=carry["output_bytes"], provenance=carry)
    # A duration-only accounting interval, not a claimed historical timestamp.
    ledger.add(kind="stage_interval", stage="pre_stage1_duration_carry_forward",
               t0=0.0, t1=carry["active_elapsed_s"], coordinate="duration_only")
    base_proc, base_bytes = ledger.processing_s(), ledger.output_bytes()
    result, error, status = None, None, "failed"
    try:
        result = s1.launch(caps, str(ledger_path), manifest, checked_pins,
                           f"{path.relative_to(ROOT.resolve())} sha256={expected_sha}", out_dir=str(out))
        checked_pins()
        status = result["status"]
        error = result.get("error")
        ledger = rs.Ledger(str(ledger_path))
        wall = time.time() - started
        actual_bytes = rs.dir_bytes(str(out))
        if (wall > 600 or base_proc + wall + caps["summary_reserve_s"] > caps["processing_s"]
                or carry["active_elapsed_s"] + wall + caps["summary_reserve_s"] > caps["elapsed_s"]
                or base_bytes + actual_bytes + 65536 > caps["output_bytes"]
                or rs.rss_bytes() > caps["rss_bytes"]):
            raise RuntimeError("measured Stage-1 resource cap exceeded")
    except Exception as exc:
        error, status = repr(exc), "failed"
    finally:
        receipt = dict(status=status, error=error, approval_path=str(path), approval_sha256=expected_sha,
                       wrapper_sha256=sha(__file__), competition=competition, carry_forward=carry,
                       wall_before_closure_s=time.time() - started,
                       cost_note="The ledger also charges the receipt write and any uncharged stage-output bytes.",
                       stage_result_count=len((result or {}).get("results", [])),
                       later_stages_released=False)
        with receipt_path.open("w") as f:
            json.dump(receipt, f, indent=2, allow_nan=False)
        ledger = rs.Ledger(str(ledger_path))
        ended = time.time()
        extra_s = max(0.0, ended - started - (ledger.processing_s() - base_proc))
        actual_bytes = rs.dir_bytes(str(out)) + receipt_path.stat().st_size
        extra_bytes = max(0, actual_bytes - (ledger.output_bytes() - base_bytes))
        ledger.add(kind="job_done" if status == "ok" else "job_failed", job="stage1_wrapper_closure",
                   charged_s=extra_s, output_bytes=extra_bytes, error=error, rss_bytes=rs.rss_bytes())
        ledger.add(kind="stage_interval", stage="stage1_wrapper", t0=started, t1=ended, status=status)
    print(json.dumps(receipt, indent=2))
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())

