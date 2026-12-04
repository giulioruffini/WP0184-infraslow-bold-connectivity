"""Pinned serial entry point for R1 Stage 3 only.

Usage: ../.venv/bin/python r1_stage3_launch.py APPROVAL_JSON APPROVAL_SHA256
The completed Stage-2 ledger is immutable. No restart or later-stage launch.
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
STATUS = "STAGE3_ONLY_ACCEPTED"
STAGE_CAP_S = 7000.0
COUNTS = {"autonomous": 48, "controls": 16, "subcritical": 16}
SUCCESS = ("ok", "ok_with_finite_failures")
REQUIRED_PINS = (
    "manuscript/code/ping/r1_stage3_launch.py",
    "manuscript/code/ping/r1_stage1_launch.py",
    "manuscript/code/ping/r1_stage3.py",
    "manuscript/code/ping/r1_core.py",
    "manuscript/code/ping/r1_observe.py",
    "manuscript/code/ping/r1_store.py",
    "manuscript/code/ping/r1_queue.py",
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


def read_approval(path, expected_sha, root=None):
    root = ROOT if root is None else root
    if sha(path) != expected_sha:
        raise RuntimeError("approval hash mismatch")
    a = json.loads(Path(path).read_text())
    if (a.get("status") != STATUS or a.get("stage") != 3
            or a.get("record_counts") != COUNTS or a.get("workers") != 1):
        raise RuntimeError("approval does not release the declared serial Stage 3")
    pins = a["pins"]
    needed = (*REQUIRED_PINS, a["accepted_manifest_path"],
              a["prior_ledger_path"], *a["evidence_paths"])
    if any(p not in pins for p in needed):
        raise RuntimeError("approval omits a required pin")
    for rel, expected in pins.items():
        if sha(under_root(rel, root)) != expected:
            raise RuntimeError(f"reviewed pin mismatch: {rel}")
    paths = [under_root(a[k], root) for k in
             ("output_path", "scratch_path", "ledger_path", "receipt_path", "prior_ledger_path")]
    if len(set(paths)) != len(paths) or any(x in y.parents for x in paths for y in paths if x != y):
        raise RuntimeError("output, scratch, ledgers and receipt must be separate")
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
    """Reserve a 7000-s Stage-3 ceiling, Stage-4 forecasts and final summary.

    Stage 4 is only a reservation. Its implementation and measured costs still
    require review. The serial driver also enforces the Stage-3 time ceiling.
    """
    c, caps, f = a["carry_forward"], a["caps"], a["forecast"]
    if (caps["processing_s"] != 21600 or caps["elapsed_s"] != 14400
            or caps["summary_reserve_s"] != 1800 or caps["rss_bytes"] != 36e9
            or caps["output_bytes"] != 8e9 or caps["scratch_bytes"] != 24e9
            or caps["workers"] != 2):
        raise RuntimeError("approval changes the R1 resource caps")
    proc = c["processing_s"] + STAGE_CAP_S + f["later_processing_s"] + caps["summary_reserve_s"]
    elapsed = c["active_elapsed_s"] + STAGE_CAP_S + f["later_elapsed_s"] + caps["summary_reserve_s"]
    output = c["output_bytes"] + f["stage3_output_reservation_bytes"] + f["later_output_reservation_bytes"]
    if (proc > caps["processing_s"] or elapsed > caps["elapsed_s"]
            or output > caps["output_bytes"] or f["stage3_processing_s"] > STAGE_CAP_S
            or f["scratch_pair_bytes"] > caps["scratch_bytes"]):
        raise RuntimeError("full Stage-3 admission exceeds a cumulative cap")
    return dict(processing_s=proc, active_elapsed_s=elapsed, output_bytes=output,
                stage3_cap_reserved_s=STAGE_CAP_S)


def read_manifest(a):
    m = json.loads(under_root(a["accepted_manifest_path"]).read_text())["manifest"]
    for kind, n in COUNTS.items():
        if len(m[kind]) != n or len({c["id"] for c in m[kind]}) != n:
            raise RuntimeError(f"accepted manifest has the wrong {kind} cases")
    if len(m["charts"]) != 2 or len(m["initial_states"]) != 4:
        raise RuntimeError("accepted manifest lacks the declared charts or initial states")
    # Finite JSON, exact ordered identities and states are bound by the file pin.
    json.dumps(m, allow_nan=False)
    return m


def validate_result(result, manifest):
    """Require every predeclared pair to have an outcome, including failures.

    Controls are the declared first two passing settings per alpha, ordered by
    G then beta. A completed controller is not a scientific pass.
    """
    auto = {(c["alpha"], c["beta_over_H"], c["ell"], c["ic"]) for c in manifest["autonomous"]}
    if set(result["results"]) != auto or set(result["decisions"]) != {k[:3] for k in auto}:
        raise RuntimeError("successful stage lacks a declared autonomous outcome")
    G_of = {(c["alpha"], c["beta_over_H"], c["ell"]): c["G"] for c in manifest["autonomous"]}
    expected_controls = set()
    for a in (0, 1):
        passing = sorted((G_of[k], k[1], k) for k, d in result["decisions"].items()
                         if k[0] == a and d.get("status") == "ok"
                         and d.get("regime_pass") and d.get("incoming_resolved"))[:2]
        expected = [k for _, _, k in passing]
        selected = result["selection"][str(a)]["selected"]
        actual = [(s["alpha"], s["beta_over_H"], s["ell"]) for s in selected]
        if actual != expected:
            raise RuntimeError("control selection differs from the frozen rule")
        expected_controls.update(k for k in auto if k[:3] in expected)
    if set(result["controls"]) != expected_controls:
        raise RuntimeError("successful stage lacks a selected control outcome")
    sub_pairs = {(str(c["alpha"]), c["ic"]) for c in manifest["subcritical"]}
    expected_returns = set()
    for key in sub_pairs:
        if key in result["returns"] and result["returns"][key].get("status") == "failed":
            expected_returns.add(key)
        else:
            expected_returns.update((*key, arm) for arm in ("connected", "disconnected"))
    if set(result["returns"]) != expected_returns:
        raise RuntimeError("successful stage lacks a declared subcritical outcome")
    if result["status"] == "ok" and result["failures"]:
        raise RuntimeError("finite failures are absent from the completion status")


def main(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if len(args) != 2:
        raise SystemExit(__doc__)
    started = time.time()
    path, expected_sha = Path(args[0]).resolve(), args[1]
    approval = read_approval(path, expected_sha)
    import r1_stage1_launch as guard
    competition = guard.competing_jobs()
    git_state = source_state()
    reserved = admission(approval)
    out, scratch, ledger_path, receipt_path = [under_root(approval[k]) for k in
        ("output_path", "scratch_path", "ledger_path", "receipt_path")]
    for p in (out, scratch, ledger_path, receipt_path):
        if p.exists():
            raise FileExistsError(f"refusing to overwrite {p}")
    manifest = read_manifest(approval)
    import r1_stage3 as s3
    import r1_store as rs

    def checked_pins():
        a = read_approval(path, expected_sha)
        return dict(a["pins"], approval_sha256=expected_sha)

    checked_pins()
    old = rs.Ledger(str(under_root(approval["prior_ledger_path"])))
    old_totals = dict(processing_s=old.processing_s(), active_elapsed_s=old.elapsed_s(), output_bytes=old.output_bytes())
    if old_totals != approval["prior_ledger_totals"]:
        raise RuntimeError("completed Stage-2 ledger differs from the accepted carry")
    caps, carry = approval["caps"], approval["carry_forward"]
    if any(carry[k] < old_totals[k] for k in old_totals):
        raise RuntimeError("carry omits completed Stage-2 cost")
    effective = dict(caps)
    effective["processing_s"] = min(caps["processing_s"], carry["processing_s"] + STAGE_CAP_S + caps["summary_reserve_s"])
    effective["elapsed_s"] = min(caps["elapsed_s"], carry["active_elapsed_s"] + STAGE_CAP_S + caps["summary_reserve_s"])
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with receipt_path.open("x") as fh:
        json.dump(dict(status="started", approval_sha256=expected_sha), fh)
    ledger = rs.Ledger(str(ledger_path))
    ledger.add(kind="job_done", job="pre_stage3_carry_forward", charged_s=carry["processing_s"],
               output_bytes=carry["output_bytes"], provenance=carry)
    ledger.add(kind="stage_interval", stage="pre_stage3_duration_carry_forward", t0=0.0,
               t1=carry["active_elapsed_s"], coordinate="duration_only")
    base_proc, base_bytes = ledger.processing_s(), ledger.output_bytes()
    result, error, status = None, None, "failed"
    try:
        result = s3.launch(effective, str(ledger_path), manifest, checked_pins,
                           f"{path.relative_to(ROOT.resolve())} sha256={expected_sha}",
                           approval["job_costs"], out_dir=str(out), scratch_root=str(scratch))
        checked_pins()
        status, error = result["status"], result.get("error")
        if status in SUCCESS:
            validate_result(result, manifest)
        wall = time.time() - started
        actual_bytes = rs.dir_bytes(str(out))
        if (wall > STAGE_CAP_S or base_proc + wall + caps["summary_reserve_s"] > caps["processing_s"]
                or carry["active_elapsed_s"] + wall + caps["summary_reserve_s"] > caps["elapsed_s"]
                or base_bytes + actual_bytes + 65536 > caps["output_bytes"]
                or rs.dir_bytes(str(scratch)) > caps["scratch_bytes"] or rs.rss_bytes() > caps["rss_bytes"]):
            raise RuntimeError("measured Stage-3 resource cap exceeded")
    except Exception as exc:
        error, status = repr(exc), "failed"
    finally:
        receipt = dict(status=status, error=error, approval_path=str(path), approval_sha256=expected_sha,
                       wrapper_sha256=sha(__file__), competition=competition, **git_state,
                       admission=reserved, carry_forward=carry, global_caps=caps, effective_driver_caps=effective,
                       wall_before_closure_s=time.time() - started, live_scratch_bytes=rs.dir_bytes(str(scratch)),
                       cost_note="Partial permanent outputs, receipt bytes and wrapper time are charged; scratch is reported separately. Stage-2 ledger unchanged.",
                       autonomous_pair_outcomes=len((result or {}).get("results", {})),
                       control_pair_outcomes=len((result or {}).get("controls", {})),
                       subcritical_return_outcomes=len((result or {}).get("returns", {})), later_stages_released=False)
        with receipt_path.open("w") as fh:
            json.dump(receipt, fh, indent=2, allow_nan=False)
        ledger = rs.Ledger(str(ledger_path))
        ended = time.time()
        extra_s = max(0.0, ended - started - (ledger.processing_s() - base_proc))
        actual_bytes = rs.dir_bytes(str(out)) + receipt_path.stat().st_size
        extra_bytes = max(0, actual_bytes - (ledger.output_bytes() - base_bytes))
        ledger.add(kind="job_done" if status in SUCCESS else "job_failed", job="stage3_wrapper_closure",
                   charged_s=extra_s, output_bytes=extra_bytes, error=error, rss_bytes=rs.rss_bytes(),
                   live_scratch_bytes=rs.dir_bytes(str(scratch)))
        ledger.add(kind="stage_interval", stage="stage3_wrapper", t0=started, t1=ended, status=status)
    print(json.dumps(receipt, indent=2))
    return 0 if status in SUCCESS else 1


if __name__ == "__main__":
    raise SystemExit(main())
