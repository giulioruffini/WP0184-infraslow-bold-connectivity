"""Pinned, serial entry point for R1 Stage 2: algebra only, 180 declared cases.

Usage: ../.venv/bin/python r1_stage2_launch.py APPROVAL_JSON APPROVAL_SHA256
The completed Stage-1 ledger is read only. This stage has its own cumulative
ledger and receipt. No trajectories, later stages, or automatic restart.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
STATUS = "STAGE2_ONLY_ACCEPTED"
STAGE_CAP_S = 3600.0
REQUIRED_PINS = (
    "manuscript/code/ping/r1_stage2_launch.py",
    "manuscript/code/ping/r1_stage1_launch.py",
    "manuscript/code/ping/r1_stage2.py",
    "manuscript/code/ping/r1_store.py",
    "notes/2026-10-17_kaiti_campaign_review/R1_release.json",
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def under_root(rel, root=None):
    root = ROOT if root is None else root
    p = (root / rel).resolve()
    if not p.is_relative_to(root.resolve()):
        raise RuntimeError(f"path outside project: {rel}")
    return p


def read_approval(path, expected_sha, root=ROOT):
    if sha(path) != expected_sha:
        raise RuntimeError("approval hash mismatch")
    a = json.loads(Path(path).read_text())
    if (a.get("status") != STATUS or a.get("stage") != 2
            or a.get("case_count") != 180 or a.get("workers") != 1):
        raise RuntimeError("approval does not release the serial 180-case Stage 2")
    pins = a["pins"]
    needed = (*REQUIRED_PINS, a["accepted_manifest_path"],
              a["prior_ledger_path"], *a["evidence_paths"])
    if any(p not in pins for p in needed):
        raise RuntimeError("approval omits a required pin")
    for rel, expected in pins.items():
        if sha(under_root(rel, root)) != expected:
            raise RuntimeError(f"reviewed pin mismatch: {rel}")
    paths = [under_root(a[k], root) for k in
             ("output_path", "ledger_path", "receipt_path", "prior_ledger_path")]
    if len(set(paths)) != len(paths) or any(paths[0] in p.parents for p in paths[1:]):
        raise RuntimeError("stage output, ledgers and receipt must be separate")
    return a


def source_state():
    dirty = subprocess.run(["git", "status", "--porcelain", "--", "manuscript/code/ping"],
                           cwd=ROOT, capture_output=True, text=True, check=True).stdout
    if dirty.strip():
        raise RuntimeError("scientific source tree is not clean")
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT,
                          capture_output=True, text=True, check=True).stdout.strip()
    return {"git_head": head, "ping_tree_clean": True}


def admission(a):
    """Reserve the entire Stage-2 cap, later-stage forecasts and final summary.

    The later-stage forecasts are reservations for admission, not releases.
    They will be recomputed from the measured ledger before those stages.
    """
    c, caps, f = a["carry_forward"], a["caps"], a["forecast"]
    if (caps["processing_s"] != 21600 or caps["elapsed_s"] != 14400
            or caps["summary_reserve_s"] != 1800 or caps["rss_bytes"] != 36e9
            or caps["output_bytes"] != 8e9 or caps["scratch_bytes"] != 24e9
            or caps["workers"] != 2):
        raise RuntimeError("approval changes the R1 resource caps")
    proc = c["processing_s"] + STAGE_CAP_S + f["later_processing_s"] + caps["summary_reserve_s"]
    elapsed = c["active_elapsed_s"] + STAGE_CAP_S + f["later_elapsed_s"] + caps["summary_reserve_s"]
    output = c["output_bytes"] + f["stage2_output_reservation_bytes"] + f["later_output_reservation_bytes"]
    if (proc > caps["processing_s"] or elapsed > caps["elapsed_s"]
            or output > caps["output_bytes"] or f["stage2_processing_s"] > STAGE_CAP_S):
        raise RuntimeError("full Stage-2 admission exceeds a cumulative cap")
    return dict(processing_s=proc, active_elapsed_s=elapsed, output_bytes=output,
                stage2_cap_reserved_s=STAGE_CAP_S)


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        raise SystemExit(__doc__)
    started = time.time()
    path, expected_sha = Path(args[0]).resolve(), args[1]
    approval = read_approval(path, expected_sha, ROOT)
    # This shared guard is pinned above. It imports no scientific modules and
    # excludes only this invocation's verified PID/PPID ancestry.
    import r1_stage1_launch as guard
    competition = guard.competing_jobs()
    git_state = source_state()
    reserved = admission(approval)
    out, ledger_path, receipt_path = [under_root(approval[k]) for k in
                                     ("output_path", "ledger_path", "receipt_path")]
    for p in (out, ledger_path, receipt_path):
        if p.exists():
            raise FileExistsError(f"refusing to overwrite {p}")
    preflight = json.loads(under_root(approval["accepted_manifest_path"]).read_text())
    manifest = preflight["stage2_manifest"]
    if not preflight["pass_all"] or len(manifest) != 180 or len({c["id"] for c in manifest}) != 180:
        raise RuntimeError("accepted preflight is not a passing 180-case manifest")
    import r1_stage2 as s2
    import r1_store as rs

    def checked_pins():
        a = read_approval(path, expected_sha, ROOT)
        return dict(a["pins"], approval_sha256=expected_sha)

    checked_pins()
    if s2.STAGE_CAP_S != STAGE_CAP_S:
        raise RuntimeError("driver changes the Stage-2 cap")
    old = rs.Ledger(str(under_root(approval["prior_ledger_path"])))
    old_totals = dict(processing_s=old.processing_s(), active_elapsed_s=old.elapsed_s(), output_bytes=old.output_bytes())
    if old_totals != approval["prior_ledger_totals"]:
        raise RuntimeError("completed Stage-1 ledger differs from the accepted carry")
    caps, carry = approval["caps"], approval["carry_forward"]
    if any(carry[k] < old_totals[k] for k in old_totals):
        raise RuntimeError("carry omits completed Stage-1 cost")
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with receipt_path.open("x") as fh:
        json.dump(dict(status="started", approval_sha256=expected_sha), fh)
    ledger = rs.Ledger(str(ledger_path))
    ledger.add(kind="job_done", job="pre_stage2_carry_forward", charged_s=carry["processing_s"],
               output_bytes=carry["output_bytes"], provenance=carry)
    ledger.add(kind="stage_interval", stage="pre_stage2_duration_carry_forward", t0=0.0,
               t1=carry["active_elapsed_s"], coordinate="duration_only")
    base_proc, base_bytes = ledger.processing_s(), ledger.output_bytes()
    result, error, status = None, None, "failed"
    try:
        result = s2.launch(caps, str(ledger_path), manifest, checked_pins,
                           f"{path.relative_to(ROOT.resolve())} sha256={expected_sha}", out_dir=str(out))
        checked_pins()
        status, error = result["status"], result.get("error")
        if status == "ok":
            ids = [r["id"] for r in result["rows"]]
            if len(ids) != 180 or len(set(ids)) != 180 or set(ids) != {c["id"] for c in manifest}:
                raise RuntimeError("successful stage lacks the complete declared case ledger")
        wall = time.time() - started
        actual_bytes = rs.dir_bytes(str(out))
        if (wall > STAGE_CAP_S or base_proc + wall + caps["summary_reserve_s"] > caps["processing_s"]
                or carry["active_elapsed_s"] + wall + caps["summary_reserve_s"] > caps["elapsed_s"]
                or base_bytes + actual_bytes + 65536 > caps["output_bytes"]
                or rs.rss_bytes() > caps["rss_bytes"]):
            raise RuntimeError("measured Stage-2 resource cap exceeded")
    except Exception as exc:
        error, status = repr(exc), "failed"
    finally:
        receipt = dict(status=status, error=error, approval_path=str(path), approval_sha256=expected_sha,
                       wrapper_sha256=sha(__file__), competition=competition, **git_state,
                       admission=reserved, carry_forward=carry, wall_before_closure_s=time.time() - started,
                       cost_note="Ledger includes partial outputs, receipt bytes and wrapper time; prior ledger is unchanged.",
                       stage_result_count=len((result or {}).get("rows", [])), later_stages_released=False)
        with receipt_path.open("w") as fh:
            json.dump(receipt, fh, indent=2, allow_nan=False)
        ledger = rs.Ledger(str(ledger_path))
        ended = time.time()
        extra_s = max(0.0, ended - started - (ledger.processing_s() - base_proc))
        actual_bytes = rs.dir_bytes(str(out)) + receipt_path.stat().st_size
        extra_bytes = max(0, actual_bytes - (ledger.output_bytes() - base_bytes))
        ledger.add(kind="job_done" if status == "ok" else "job_failed", job="stage2_wrapper_closure",
                   charged_s=extra_s, output_bytes=extra_bytes, error=error, rss_bytes=rs.rss_bytes())
        ledger.add(kind="stage_interval", stage="stage2_wrapper", t0=started, t1=ended, status=status)
    print(json.dumps(receipt, indent=2))
    return 0 if status == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
