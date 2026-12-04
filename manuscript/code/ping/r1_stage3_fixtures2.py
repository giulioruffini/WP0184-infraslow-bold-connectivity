"""TN0486 R1 Stage 0h: boundary and retention fixtures for the Stage-3 driver after Kaiti's repair review (bb2c41e). No trajectories.

Synthetic decision inputs reproduce her witnesses A1-A7 on the corrected functions (exact values), and two lightweight
mocked controllers exercise the nonfinite stop (A8) and the real BOLD-normalization retention path through the production
launcher at production dimensions. rc.run_native is patched to refuse. The 354-s Stage-0g suite is not rerun; its
evidence stands where the source path is unchanged. Run once from manuscript/code/ping after committing this file,
r1_stage3.py and r1_stage3_fixtures.py:   ../.venv/bin/python r1_stage3_fixtures2.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import json, shutil, subprocess, sys, tempfile, time
from unittest.mock import patch
import numpy as np
import network82_auto as au
import r1_core as rc, r1_observe as ro, r1_queue as rq, r1_store as rs, r1_stage3 as s3
import r1_stage3_fixtures as f1                       # shared prescribed-signal mock, carry table and forecast

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(rc.OUT, "stage0h")
SCRATCH = os.path.join(rc.SCRATCH, "stage3_fixtures")
RUN3_RECORD = os.path.join(rc.OUT, "stage0g_run3", "stage0g_fixtures.json")
LEDGER = []; COST = {}


def flag(cid, cond, formula, **extra):
    LEDGER.append(dict(id=cid, formula=formula, passed=bool(cond), **extra)); return bool(cond)


def record(n=8, w=2):
    """Kaiti's synthetic record of R1_stage3_repair_audit.py (bb2c41e), reproduced exactly."""
    return dict(power=np.ones((3, w, 2, n)), coef=np.ones((3, w, 2, n, 1), complex), scale=np.ones((3, w, 2)),
                flag=np.zeros((3, w, 2, n), bool), e_cadence=np.zeros((3, w, n)), e_const=np.full((3, w, n), .001),
                rate_window=np.broadcast_to([1., 1., .1, 1.9], (w, n, 4)).copy(), f_cross=np.full((w, n), 40.),
                incoming_rms=np.ones((w, n)), physical_ok=np.ones(n, bool))


def run_launch(tmp, name, run_record, grids, extra_patches=()):
    """The production launcher with a prescribed run_record, native integration refused, and optional extra patches."""
    os.makedirs(os.path.join(tmp, name), exist_ok=True)
    out_dir = os.path.join(tmp, name, "out"); scratch = os.path.join(tmp, name, "scratch"); ledger = os.path.join(tmp, name, "ledger.json")
    patches = [patch.object(rq, k, v) for k, v in grids.items()] + [patch.object(s3, "run_record", run_record), patch.object(rc, "run_native", side_effect=AssertionError("neural integration prohibited"))] + list(extra_patches)
    for p_ in patches:
        p_.start()
    try:
        S = s3.setup(); M = s3.manifest(S); M.pop("_setup")
        t0 = time.time(); r = s3.launch(f1.CAPS, ledger, M, lambda: {"fixture": "2"}, "stage0h-fixture", f1.COSTS, out_dir=out_dir, scratch_root=scratch); wall = time.time() - t0
    finally:
        for p_ in patches:
            p_.stop()
    rec = json.load(open(os.path.join(out_dir, "stage3_launch_record.json"))) if os.path.exists(os.path.join(out_dir, "stage3_launch_record.json")) else None
    files = sorted(os.listdir(scratch)) if os.path.isdir(scratch) else []
    return dict(result=r, record=rec, ledger=rs.Ledger(ledger), out_dir=out_dir, scratch=scratch, scratch_files=files, scratch_bytes=rs.dir_bytes(scratch) if os.path.isdir(scratch) else 0, wall=wall)


def main():
    t_start = time.time(); threads = rs.enforce_threads()
    os.makedirs(OUT, exist_ok=False); os.makedirs(SCRATCH, exist_ok=True)
    src = dict(driver=rc.sha(os.path.join(HERE, "r1_stage3.py")), fixtures1=rc.sha(os.path.join(HERE, "r1_stage3_fixtures.py")), fixtures2=rc.sha(__file__))
    n, w = 8, 2
    with patch.object(rc, "run_native", side_effect=AssertionError("no trajectories permitted")):
        # B1 (A1): the low-band screen does not enter the S-versus-E resolution status
        co, fi = record(), record(); co["flag"][:] = True; fi["flag"][:] = True
        ps = s3.pair_stats(co, fi, w); v = s3.s_vs_e(co, fi, ps)
        flag("B1_A1_resolution_separate_from_screen", (v["status"] == 0).all() and (v["S"] > 10 * v["E"]).all() and (ps["power_status"] == 2).all() and (ps["fc_status"] == 2).all() and (ps["power_reason"] == 3).all(),
             "S = 1 against E = 0.001 with both records screened: resolution passes while the power and FC comparisons stay unassessed (reason: both screened)",
             S=1.0, E=0.001, resolution_status=int(v["status"][0, 0, 0]), power_status=int(ps["power_status"][0, 0, 0]))
        # B2 (A2): the BOLD screen equals the frozen inheritance network82_auto.stats_from_coeffs(..., flag=drive_flag)
        rng = np.random.default_rng(3); F = rng.standard_normal((n, 5)) + 1j * rng.standard_normal((n, 5)); F[2] = 0.0; scale = 0.7; drive_flag = np.array([0, 1, 0, 1, 0, 0, 1, 0], bool)
        pw = np.diag(np.real(F @ F.conj().T)) * scale; inherited = au.stats_from_coeffs(F, scale, np.full(n, 1e12), flag=drive_flag)["low_band_fraction"]
        flag("B2_A2_BOLD_screen_is_the_frozen_inheritance", s3.bold_flag(drive_flag, pw).tolist() == inherited and inherited == (drive_flag | (pw <= 0)).tolist() and sum(inherited) == 4,
             "bold_flag(drive_flag, P_BOLD) reproduces stats_from_coeffs(flag=drive_flag): drive flag or nonpositive BOLD power, no BOLD band-fraction screen", flags=inherited)
        # B3 (A3): a changed flag on finite observations fails even when the relative difference is undefined
        co, fi = record(), record(); fi["power"][0, 0, 0, :] = 0.; fi["flag"][0, 0, 0, :] = True
        ps = s3.pair_stats(co, fi, w)
        flag("B3_A3_changed_flag_fails_with_undefined_relative", (ps["power_status"][0, 0] == 1).all() and (ps["power_reason"][0, 0] == 1).all() and (~np.isfinite(ps["power_rel"][0, 0])).all() and (ps["power_status"][1:] == 0).all(),
             "fine power zero with its flag set against an unscreened coarse record: status fail, reason 'changed low-band flag', relative difference left undefined",
             status=ps["power_status"][0, 0].tolist(), reason=ps["power_reason"][0, 0].tolist())
        co, fi = record(), record(); fi["power"][0, 0, 0, :] = np.nan; co["power"][0, 0, 0, :] = np.nan
        ps = s3.pair_stats(co, fi, w)
        flag("B3b_missing_observation_unassessed", (ps["power_status"][0, 0] == 2).all() and (ps["power_reason"][0, 0] == 4).all(), "missing observations keep their own unassessed status (reason: missing observation)")
        # B4 (A4): incoming resolution at both steps
        co, fi = record(), record(); co["incoming_rms"][:] = 9.5; fi["incoming_rms"][:] = 10.5
        m1 = s3.regime_masks(co, fi, s3.pair_stats(co, fi, w)); co["incoming_rms"][:] = 10.5; fi["incoming_rms"][:] = 11.5; m2 = s3.regime_masks(co, fi, s3.pair_stats(co, fi, w))
        flag("B4_A4_incoming_resolution_both_steps", (~m1["incoming_ok"]).all() and m2["incoming_ok"].all(),
             "coarse/fine incoming RMS 9.5/10.5 against ten times their discrepancy (10) is not resolved; 10.5/11.5 is", rejected=(9.5, 10.5), accepted=(10.5, 11.5))
        # B5 (A5): effect eligibility intersects the physical masks of all four arm/step records
        conn = dict(co=record(), fi=record()); ctrl = dict(co=record(), fi=record()); ctrl["co"]["rate_window"][:, :, 1] = ctrl["fi"]["rate_window"][:, :, 1] = .8
        ctrl["co"]["physical_ok"][:] = False
        e1 = s3.effect_masks(conn, ctrl, s3.pair_stats(conn["co"], conn["fi"], w), s3.pair_stats(ctrl["co"], ctrl["fi"], w))
        ctrl["co"]["physical_ok"][:] = True; conn["co"]["physical_ok"][:3] = False
        e2 = s3.effect_masks(conn, ctrl, s3.pair_stats(conn["co"], conn["fi"], w), s3.pair_stats(ctrl["co"], ctrl["fi"], w))
        conn["co"]["physical_ok"][:] = True
        e3 = s3.effect_masks(conn, ctrl, s3.pair_stats(conn["co"], conn["fi"], w), s3.pair_stats(ctrl["co"], ctrl["fi"], w))
        flag("B5_A5_effect_physical_masks_all_four_records", (~e1["rms"]).all() and (~e1["eligible"]).all() and (~e2["rms"][:, :3]).all() and e2["rms"][:, 3:].all() and e3["rms"].all(),
             "a coarse control with range violations yields no effect; a coarse connected violation at three nodes excludes those nodes; all four records valid yields the 20 percent effect")
        # B6 (A6): subcritical difference resolution at both steps
        coarse = s3.interaction_stat(np.full((n, 1000), .9), np.full((n, 1000), -.05), np.zeros(n), .001, 1.)
        fine = s3.interaction_stat(np.ones((n, 2000)), np.full((n, 2000), -.05), np.zeros(n), .0005, 1.)
        dc, _ = s3.arm_step_discrepancy(np.full((n, 1000), .9), np.ones((n, 2000)), .001, .0005, 1.)
        v1 = s3.interaction_decision(coarse, fine, dc, np.zeros(n))
        coarse2 = s3.interaction_stat(np.full((n, 1000), 1.), np.full((n, 1000), -.05), np.zeros(n), .001, 1.); dc2, _ = s3.arm_step_discrepancy(np.full((n, 1000), 1.), np.ones((n, 2000)), .001, .0005, 1.)
        v2 = s3.interaction_decision(coarse2, fine, dc2, np.zeros(n))
        flag("B6_A6_subcritical_resolution_both_steps", (~v1["mask"]).all() and abs(float(coarse["num"][0]) - .95) < 1e-9 and abs(float(10 * dc[0]) - 1.0) < 1e-9 and v2["mask"].all(),
             "coarse/fine difference amplitudes 0.95/1.05 against ten times the summed arm discrepancy (1.0) are rejected; identical arms at both steps are accepted",
             coarse_difference=float(coarse["num"][0]), fine_difference=float(fine["num"][0]), ten_times_discrepancy=float(10 * dc[0]), normalized=dict(fine=float(v1["summed_arm_discrepancy_normalized"][0]), coarse=float(v1["summed_arm_discrepancy_normalized_coarse"][0])))
        # B7 (A7): both return rate thresholds must be resolved
        co = dict(ref_rate=np.array([.1]), tail_rate_max=np.array([.00099]), tail_state_norm_max=np.array([0.]))
        fi = dict(ref_rate=np.array([1.]), tail_rate_max=np.array([.00049]), tail_state_norm_max=np.array([0.]))
        r1 = s3.return_decision(co, fi); co2 = dict(co, ref_rate=np.array([1.])); r2 = s3.return_decision(co2, fi)
        flag("B7_A7_both_rate_thresholds_resolved", r1["aggregate"] == "unassessed" and r1["per_node"][0]["resolved_rate_coarse"] is False and r1["per_node"][0]["resolved_rate_fine"] is True
             and abs(r1["per_node"][0]["threshold_rate_coarse"] - .001) < 1e-12 and r2["aggregate"] == "pass",
             "coarse/fine references 0.1/1 with tail maxima 0.00099/0.00049: the coarse threshold 0.001 is below ten times the tail discrepancy (0.005), so the node is unassessed; with both references 1 it passes",
             coarse_threshold=r1["per_node"][0]["threshold_rate_coarse"], fine_threshold=r1["per_node"][0]["threshold_rate_fine"], ten_times_tail_discrepancy=10 * r1["per_node"][0]["tail_disc_rate"])
        # regression of the earlier witnesses that these functions also serve
        fine = s3.interaction_stat(np.ones((8, 1000)), np.full((8, 1000), .9), np.zeros(8), .001, 1.0); coarse = s3.interaction_stat(np.full((8, 500), 2.), np.full((8, 500), 1.8), np.zeros(8), .002, 1.0)
        dc, _ = s3.arm_step_discrepancy(np.full((8, 500), 2.), np.ones((8, 1000)), .002, .001, 1.0); dd, _ = s3.arm_step_discrepancy(np.full((8, 500), 1.8), np.full((8, 1000), .9), .002, .001, 1.0)
        idec = s3.interaction_decision(coarse, fine, dc, dd)
        co = dict(ref_rate=np.ones(1), tail_rate_max=np.array([.02]), tail_state_norm_max=np.array([.02])); fi = dict(ref_rate=np.ones(1), tail_rate_max=np.zeros(1), tail_state_norm_max=np.zeros(1))
        rd = s3.return_decision(co, fi)
        flag("B7b_W10_W12_unchanged", (~idec["mask"]).all() and abs(float(idec["summed_arm_discrepancy_normalized"][0]) - 1.9) < 1e-12 and rd["aggregate"] == "unassessed" and rd["n_fail"] == 0,
             "the W10 summed-discrepancy rejection and the W12 unresolved-is-unassessed outcomes are unchanged")
    # B8 (A8): the native nonfinite exception stops submissions through the production launcher
    tmp = tempfile.mkdtemp(prefix="r1_s3h_", dir=SCRATCH); grids = dict(ALPHAS=(0,), BETAS=(0.0,), ELL_S3=(0.003,), IC_S3=(1401, 1402))
    try:
        base_mock = f1.mock_run_record_factory(); target = s3.auto_id(0, 0.0, 0.003, 1401, rq.S3_STEPS[0])

        def nonfinite_mock(S, c, x0, p, G, m, modal, scratch, tail_states=False):
            out = base_mock(S, c, x0, p, G, m, modal, scratch, tail_states=tail_states)
            if c["id"] == target:
                raise FloatingPointError("nonfinite state in chunk starting at step 0")        # rc.run_native's exception for a nonfinite state
            return out
        t0 = time.time(); b = run_launch(tmp, "nonfinite", nonfinite_mock, grids); COST["nonfinite_controller_s"] = time.time() - t0
        rows = b["ledger"].rows; failed_rows = [r for r in rows if r.get("kind") == "job_failed"]; record_rows = [r for r in rows if r.get("kind") == "job_done" and str(r.get("job", "")).startswith("s3_")]
        flag("B8_A8_nonfinite_state_stops_submissions", b["result"]["status"] == "failed" and "nonfinite state" in b["result"]["error"] and b["record"]["stop_kind"] == "integrity_or_resource_or_unexpected"
             and b["record"]["n_results"] == 0 and b["result"]["failures"] == [] and len(failed_rows) == 1 and failed_rows[0]["job"] == target and record_rows == []
             and len(b["scratch_files"]) == 3 and all(f.startswith(target) for f in b["scratch_files"]) and b["record"]["live_scratch_bytes"] == b["scratch_bytes"] > 0,
             "a FloatingPointError from the first record stops the stage: no finite failure, no later record submitted, the one failed job charged, its three scratch files present and accounted",
             error=b["result"]["error"], scratch_files=b["scratch_files"], scratch_bytes=b["scratch_bytes"], wall_s=b["wall"])
        # B9: the real BOLD-normalization failure path retains the pair's raw evidence; neural decisions are unaffected
        state = dict(k=0); real_bold = ro.bold; real_analyze = s3.analyze_record

        def bold_fail_first(x, mask, store):
            k = state["k"]; state["k"] += 1
            return (None, 0.0) if k == 0 else real_bold(x, mask, store)          # the first BOLD normalization of each record (node 0's signal) fails

        def analyze_reset(*a, **kw):
            state["k"] = 0; return real_analyze(*a, **kw)
        grids1 = dict(grids, IC_S3=(1401,))
        t0 = time.time(); c = run_launch(tmp, "retention", f1.mock_run_record_factory(), grids1, extra_patches=(patch.object(ro, "bold", bold_fail_first), patch.object(s3, "analyze_record", analyze_reset)))
        COST["retention_controller_s"] = time.time() - t0
        R, rec, L = c["result"], c["record"], c["ledger"]; key = (0, 0.0, 0.003, 1401)
        res = R["results"][key]; ctl = R["controls"].get(key, {}); dec = list(R["decisions"].values())[0]; sel = R["selection"]["0"]["selected"]
        retired = sum(1 for f in os.listdir(os.path.join(c["out_dir"], "records")) if f.endswith("_retention.json"))
        kept_rows = [r for r in L.rows if str(r.get("job", "")).endswith("scratch retained")]
        fo_ok = all(len(v) == 1 and v[0]["node"] == 0 and "normalization" in v[0]["reason"] for v in res["failed_observations"].values()) and len(res["failed_observations"]) == 2
        flag("B9_normalization_failure_retains_evidence", R["status"] == "ok" and res["status"] == "ok" and res["scratch_retained"] is True and fo_ok and ctl.get("status") == "ok" and ctl.get("scratch_retained") is True
             and dec["status"] == "ok" and dec["regime_pass"] and dec["n_regime_nodes"] == 82 and len(sel) == 1 and len(rec["retained_scratch"]) == 2
             and all(len(x["scratch"]) == 6 and x["bytes"] > 0 for x in rec["retained_scratch"]) and len(c["scratch_files"]) == 12 and rec["live_scratch_bytes"] == c["scratch_bytes"] == sum(x["bytes"] for x in rec["retained_scratch"])
             and retired == 8 and len(kept_rows) == 2 and all(r["retained_bytes"] > 0 and r["n_failed_observations"] == 2 for r in kept_rows) and len(R["returns"]) == 4,
             "a real failed BOLD normalization at node 0 of every analyzed record: both autonomous and control pairs keep their 6 scratch files with the reasons, ledger rows and receipt account them, the regime decision and control selection are unchanged, the 8 subcritical records retire",
             retained=[dict(pair=x["pair"], bytes=x["bytes"], n_files=len(x["scratch"])) for x in rec["retained_scratch"]], retention_logs=retired, selection=sel, scratch_files=len(c["scratch_files"]), wall_s=c["wall"])
        # the archived autonomous record carries the status and the inherited BOLD flag rule
        cid = s3.auto_id(0, 0.0, 0.003, 1401, rq.S3_STEPS[0]); base = os.path.join(c["out_dir"], "records", cid); side = json.load(open(base + ".json"))
        with np.load(base + ".npz") as z:
            arr = {k: z[k] for k in ("flag", "power", "coef", "scale", "bold_status")}
        inh = all(au.stats_from_coeffs(arr["coef"][2, wi, 0], float(arr["scale"][2, wi, 0]), np.full(82, 1e12), flag=arr["flag"][1, wi, 0])["low_band_fraction"] == arr["flag"][2, wi, 0].tolist() for wi in range(2))
        flag("B9b_archived_status_and_inherited_flag", int(arr["bold_status"][0]) == 2 and (arr["bold_status"][1:] == 0).all() and (arr["power"][2, :, :, 0] == -1).all() and arr["flag"][2, :, :, 0].all() and inh
             and side["meta"]["bold_reasons"][0] is not None and all(x is None for x in side["meta"]["bold_reasons"][1:]),
             "the archive records bold_status unassessed at node 0 with its reason and the sentinel power, and the BOLD flags of every node and window equal stats_from_coeffs(flag=drive flag) on the archived coefficients")
        t03 = json.load(open(os.path.join(c["out_dir"], "T03_regime_map_native.json")))
        flag("B9c_decision_json_lists_retention", len(t03["retained_scratch"]) == 2 and list(t03["failed_observations"].values())[0] == res["failed_observations"], "T03_regime_map_native.json lists the retained scratch and the failed observations")
        d = run_launch(tmp, "clean", f1.mock_run_record_factory(), grids1)
        flag("B9d_no_failure_no_retention", d["result"]["status"] == "ok" and d["record"]["retained_scratch"] == [] and d["scratch_files"] == [] and d["result"]["results"][key]["scratch_retained"] is False,
             "without a failed observation the same controller retires everything (ordinary screens and unresolved entries do not retain)", wall_s=d["wall"])
        COST["clean_controller_s"] = d["wall"]
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    wall = time.time() - t_start
    run3 = json.load(open(RUN3_RECORD)); fc = f1.forecast(run3["costs"]["record_bytes"], wall)
    fc["note"] = "carry = Stage-2 ledger + CARRY (now including Kaiti's 2-s repair-review charge and the three Stage-0g runs) + this script's wall; record sizes from stage0g_run3"
    rec = dict(release="37d2cc7", code_commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=rc.ROOT).stdout.strip(),
               code_dirty=bool(subprocess.run(["git", "status", "--porcelain", "manuscript/code/ping"], capture_output=True, text=True, cwd=rc.ROOT).stdout.strip()),
               source_sha256=src, threads=threads, simulated=dict(native_82=0.0, linear_82=0.0, isolated=0.0), checks=LEDGER, n_checks=len(LEDGER), n_failed=sum(not x["passed"] for x in LEDGER),
               pass_all=all(x["passed"] for x in LEDGER), costs=COST, forecast=fc, environment=dict(python=sys.version, numpy=np.__version__), cost=dict(wall_s=wall, rss_bytes=rs.rss_bytes()))
    with open(os.path.join(OUT, "stage0h_fixtures.json"), "x") as fh:
        json.dump(rec, fh, indent=1, allow_nan=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps(dict(n_checks=rec["n_checks"], n_failed=rec["n_failed"], pass_all=rec["pass_all"], wall_s=wall, stage3_s=fc["stage3_s"], processing_total_s=fc["processing_total_s"], elapsed_total_s=fc["elapsed_total_s"], fits=fc["fits"], driver_sha256=src["driver"]), indent=1))
    for x in LEDGER:
        if not x["passed"]:
            print("FAILED", x["id"], x["formula"])
    return 0 if rec["pass_all"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
