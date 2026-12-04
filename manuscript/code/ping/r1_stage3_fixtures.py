"""TN0486 R1 Stage 0g: repair fixtures for the Stage-3 driver after Kaiti's implementation review (4a6507f). No trajectories.

The scientific integrator is replaced by a prescribed-signal mock that writes analytic rate, projection and raw series
into the real scratch sinks at production dimensions (82 nodes, T = 300 s or 20 s, both steps, the actual early
endpoints), so analysis, pair statistics, decisions, archives, retirement and closure run unchanged. rc.run_native is
patched to refuse, so no neural integration can occur. Run once from manuscript/code/ping after committing this file
and r1_stage3.py:   ../.venv/bin/python r1_stage3_fixtures.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import copy, json, shutil, subprocess, sys, tempfile, time
from unittest.mock import patch
import numpy as np
import nodes
import r1_core as rc, r1_observe as ro, r1_queue as rq, r1_store as rs, r1_stage3 as s3

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(rc.OUT, "stage0g_run3")          # runs 1-2 preserved with FAILURE notes (path error; archive witness at setup); run 3 passed 22/22. Bump before any rerun.
SCRATCH = os.path.join(rc.SCRATCH, "stage3_fixtures")
CARRY = dict(stage2_ledger="notes/2026-10-17_klaus_R1/R1_stage2_processing_ledger.json", s2_audit_s=5.0, stage0f_run1_s=33.124990940093994, stage0f_run2_s=31.966001987457275,
             s3_review_s=2.0, development_reservation_s=180.0, stage0g_run1_s=2.0, stage0g_run2_s=303.33315086364746, stage0g_run3_s=354.3315107822418, s3_repair_review_s=2.0,
             note="closed Stage-2 ledger + Kaiti's 5-s Stage-2 audit charge + both Stage-0f preflights + Kaiti's 2-s Stage-3 review charge + a 180-s reservation for the smoke tests of the repair work "
                  "+ the three Stage-0g fixture runs (run 1 charged at its 2-s upper bound; no record); every key ending in _s is summed; a further run adds its own wall time")
STAGE4 = dict(stage4_s=4919.401868958283, stage4_elapsed_s=3031.6, summary_reserve_s=1800.0, source="stage0b forecast (4e0d2518)")
LEDGER = []; COST = {}
CAPS = dict(processing_s=21600., elapsed_s=14400., summary_reserve_s=1800., output_bytes=8e9, scratch_bytes=24e9, rss_bytes=36e9, workers=2)
COSTS = dict(us_per_step=32.3, analysis_s_per_record=30.2, record_bytes=6e6)


def flag(cid, cond, formula, **extra):
    LEDGER.append(dict(id=cid, formula=formula, passed=bool(cond), **extra)); return bool(cond)


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False


# ------------------------------------------------------------------ prescribed-signal mock -----------
def mock_run_record_factory(behaviour=None):
    """Writes analytic signals into the record's scratch sinks; `behaviour` maps case id to 'finite_failure' or 'raise'."""
    behaviour = behaviour or {}

    def mock(S, c, x0, p, G, m, modal, scratch, tail_states=False):
        if behaviour.get(c["id"]) == "finite_failure":
            raise s3.ScientificFailure("injected finite observation failure")
        if behaviour.get(c["id"]) == "raise":
            raise RuntimeError("injected unexpected failure after scratch allocation")
        N = S["net"]["N"]; dt = c["dt"]; T = c["T"]; n = rc.steps(T, dt); ph = np.linspace(0, 2 * np.pi, N, endpoint=False)
        r = scratch.maps["r"]; zp = scratch.maps["zp"]; raw = scratch.maps["raw"]
        t05 = ro.times(r.shape[1], rc.STORE_R); t1 = ro.times(zp.shape[1], rc.STORE_Z); traw = ro.times(n, dt)
        if c["kind"] == "subcritical_return":
            s = S["sub"][str(c["alpha"])]; d = s["damping"]; A = 0.05 if c["arm"] == "connected" else 0.045
            for i in range(N):
                raw[i] = s["r"][i] + A * np.exp(-d * traw) * np.sin(2 * np.pi * 40.0 * traw + ph[i]); r[i] = s["r"][i]; zp[i] = 1e-6
            x_star = s["x"].reshape(N, 10); tail_start = int(round(0.9 * n)); idx = np.arange(tail_start + rc.steps(1e-3, dt), n + 1, rc.steps(1e-3, dt))
            tails = np.array([x_star + np.exp(-d * k * dt) * (np.asarray(x0) - x_star) for k in idx])
            acc = dict(usum=np.zeros((0, N)), usq=np.zeros((0, N)), umin=np.zeros((0, N)), umax=np.zeros((0, N)), rmin=np.full(N, 0.4), rmax=np.full(N, 0.6), pvmin=np.full(N, 0.2), pvmax=np.full(N, 0.25), nneg=np.zeros(N, np.int64), nhigh=np.zeros(N, np.int64))
            return dict(final=tails[-1], filter_init=np.asarray(s["r"], float), filter_final=np.zeros((N, 2)), acc=acc, counts=dict(r=r.shape[1], zp=zp.shape[1], raw=n), segments=1,
                        tail_states=tails, tail_index=idx.astype(np.int64), tail_times=idx * dt, n_steps=n)
        amp = 0.05 if c["kind"] == "autonomous" else 0.047                              # the control has 6 percent less carrier RMS
        for i in range(N):
            r[i] = 0.5 + 0.01 * np.sin(2 * np.pi * 0.05 * t05 + ph[i]) + 0.001 * np.sin(2 * np.pi * 0.7 * t05)
            zp[i] = 0.3 * np.exp(1j * (2 * np.pi * 40.2 * t1 + ph[i]))
            raw[i] = 0.5 + amp * np.sin(2 * np.pi * 40.2 * traw + ph[i]) + 0.01 * np.sin(2 * np.pi * 0.05 * traw + ph[i])
        wins = [tuple(w) for w in c["windows"]] + [tuple(c["norm"])]; cnt = s3.window_counts(wins, dt)
        ubar = np.asarray(p, float) + (G * (S["net"]["W"] @ (np.full(N, 0.5) - m)) if G > 0 else 0.0); rms_u = 0.02 if G > 0 else 0.0
        acc = dict(usum=np.outer(cnt, ubar), usq=np.outer(cnt, ubar ** 2 + rms_u ** 2), umin=np.tile(ubar - 2 * rms_u, (len(wins), 1)), umax=np.tile(ubar + 2 * rms_u, (len(wins), 1)),
                   rmin=np.full(N, 0.4), rmax=np.full(N, 0.6), pvmin=np.full(N, 0.2), pvmax=np.full(N, 0.25), nneg=np.zeros(N, np.int64), nhigh=np.zeros(N, np.int64))
        return dict(final=np.asarray(x0, float), filter_init=np.full(N, 0.5), filter_final=np.zeros((N, 2)), acc=acc, counts=dict(r=r.shape[1], zp=zp.shape[1], raw=n), segments=1,
                    tail_states=None, tail_index=None, tail_times=None, n_steps=n)
    return mock


def run_launch(tmp, name, behaviour=None, accepted=None, caps=CAPS, grids=None, save_patch=None):
    grids = grids or dict(ALPHAS=(0,), BETAS=(0.0,), ELL_S3=(0.003,), IC_S3=tuple(rq.IC_S3))
    os.makedirs(os.path.join(tmp, name), exist_ok=True)
    out_dir = os.path.join(tmp, name, "out"); scratch = os.path.join(tmp, name, "scratch"); ledger = os.path.join(tmp, name, "ledger.json")
    patches = [patch.object(rq, k, v) for k, v in grids.items()] + [patch.object(s3, "run_record", mock_run_record_factory(behaviour)), patch.object(rc, "run_native", side_effect=AssertionError("neural integration prohibited"))]
    if save_patch:
        patches.append(patch.object(s3, "save_record", save_patch))
    for p_ in patches:
        p_.start()
    try:
        S = s3.setup(); M = s3.manifest(S); M.pop("_setup")
        acc = accepted if accepted is not None else M
        t0 = time.time(); r = s3.launch(caps, ledger, acc, lambda: {"fixture": "1"}, "stage0g-fixture", COSTS, out_dir=out_dir, scratch_root=scratch); wall = time.time() - t0
    finally:
        for p_ in patches:
            p_.stop()
    rec = json.load(open(os.path.join(out_dir, "stage3_launch_record.json"))) if os.path.exists(os.path.join(out_dir, "stage3_launch_record.json")) else None
    L = rs.Ledger(ledger)
    files = sorted(os.listdir(scratch)) if os.path.isdir(scratch) else []
    return dict(result=r, record=rec, ledger=L, out_dir=out_dir, scratch=scratch, scratch_files=files, scratch_bytes=rs.dir_bytes(scratch) if os.path.isdir(scratch) else 0, wall=wall)


def forecast(record_bytes, this_script_s):
    """Serial Stage-3 forecast from the independent schemas and the measured Stage-0f run-2 unit costs. Records: 48
    autonomous, up to 16 controls, 16 subcritical (2 settings x 2 initial conditions x 2 arms x 2 steps; run 3's
    forecast had dropped the initial-condition factor and was corrected here without rerunning the witnesses). The
    carry is the closed Stage-2 ledger, the charges in CARRY and this script's own wall time."""
    N = 82; wn = 2
    sub_bytes = s3.expected_bytes(s3.expected_schema_sub(N, 2000)); auto_bytes = max(record_bytes.get("auto", 0), s3.expected_bytes(s3.expected_schema_auto(N, wn, 10, 2 * N * 4100)))
    pair_bytes = s3.expected_bytes(s3.expected_schema_pair(N, wn, with_effect=True)); setup_bytes = record_bytes.get("setup", 3e5)
    out_bytes = 48 * auto_bytes + 16 * auto_bytes + 16 * sub_bytes + 32 * pair_bytes + setup_bytes + 2e7
    us = 32.3; analysis = 30.2; archive = 1.2
    rec_s = lambda T, dt: rc.steps(T, dt) * us * 1e-6 + analysis + archive
    auto = sum(rec_s(300.0, dt) for dt in rq.S3_STEPS) * 24; ctrl = sum(rec_s(300.0, dt) for dt in rq.S3_STEPS) * 8
    sub = sum(rc.steps(20.0, dt) * us * 1e-6 * 2 + 20.0 for dt in rq.S3_STEPS) * 2 * len(rq.IC_S3)        # per step: two arms + 20-s analysis; x 2 settings x ICs
    stage3 = (auto + ctrl + sub + 120.0) * 1.1
    L2 = rs.Ledger(os.path.join(rc.ROOT, CARRY["stage2_ledger"]))
    carry = L2.processing_s() + sum(v for k, v in CARRY.items() if k.endswith("_s")) + this_script_s
    proc = carry + stage3 + STAGE4["stage4_s"] + STAGE4["summary_reserve_s"]; elapsed = carry + stage3 + STAGE4["stage4_elapsed_s"] + STAGE4["summary_reserve_s"]
    scratch_pair = max(rc.steps(300.0, dt) * N * 8 + rc.steps(300.0, dt) // rc.steps(5e-4, dt) * N * 8 + rc.steps(300.0, dt) // rc.steps(1e-3, dt) * N * 16 for dt in rq.S3_STEPS) * 2
    return dict(stage3_s=stage3, stage3_autonomous_s=auto, stage3_controls_s=ctrl, stage3_subcritical_s=sub, n_records=dict(autonomous=48, controls_max=16, subcritical=16),
                unit_costs=dict(us_per_step=us, analysis_s=analysis, archive_s=archive, source="stage0f run 2 measured (+20/+30 percent already applied)"),
                bytes=dict(auto_record=auto_bytes, sub_record=sub_bytes, pair_record=pair_bytes, setup=setup_bytes, stage3_output=out_bytes, measured_mock=record_bytes),
                scratch_pair_bytes=scratch_pair, carry=dict(CARRY, stage2_ledger_processing_s=L2.processing_s(), this_script_s=this_script_s, carry_processing_s=carry),
                processing_total_s=proc, elapsed_total_s=elapsed, previous=STAGE4,
                fits=dict(processing=proc <= CAPS["processing_s"], elapsed=elapsed <= CAPS["elapsed_s"], output=(L2.output_bytes() + out_bytes) <= CAPS["output_bytes"], scratch=scratch_pair <= CAPS["scratch_bytes"]),
                assumptions="serial; controls at the maximum 16; subcritical T = 20 s at both settings; tail storage 2000 x 82 x 10 x 8 per subcritical record from the independent schema; the 1800-s summary reserve is included in active elapsed")


def main():
    t_start = time.time(); threads = rs.enforce_threads()
    os.makedirs(OUT, exist_ok=False); os.makedirs(SCRATCH, exist_ok=True)
    src = dict(driver=rc.sha(os.path.join(HERE, "r1_stage3.py")), fixtures=rc.sha(__file__))
    tmp = tempfile.mkdtemp(prefix="r1_s3g_", dir=SCRATCH)
    try:
        # F1 complete controller: one setting, both ICs, both steps; controls; subcritical at both settings; retirement; closure
        t0 = time.time(); a = run_launch(tmp, "complete"); COST["complete_controller_s"] = time.time() - t0
        rec, L = a["record"], a["ledger"]; R = a["result"]
        rows = L.rows; retired = sum(1 for f in os.listdir(os.path.join(a["out_dir"], "records")) if f.endswith("_retention.json"))
        sel = R["selection"]["0"]["selected"] if R["selection"] else []
        flag("F1_complete_controller", R["status"] == "ok" and rec["status"] == "ok" and a["scratch_files"] == [] and retired == 2 * 2 + 2 * 2 + 16 and len(R["returns"]) == 8 and len(R["interactions"]) == 4
             and len(sel) == 1 and all(v.get("status") == "ok" for v in R["controls"].values()) and os.path.exists(os.path.join(a["out_dir"], "T03_subcritical.json")),
             "the mocked production path runs autonomous pairs, selects and runs controls, runs both subcritical settings, archives, retires every scratch file and closes with status ok",
             status=R["status"], scratch_left=a["scratch_files"], retention_logs=retired, selection=R["selection"], effects={str(k): {kk: vv for kk, vv in v.items() if kk in ("n_regions", "exploratory_effect", "n_rms_regions")} for k, v in R["effects"].items()},
             returns={"_".join(map(str, k)): v["aggregate"] for k, v in R["returns"].items()}, interactions={str(k): v["n_regions"] for k, v in R["interactions"].items()}, wall_s=a["wall"])
        dec = list(R["decisions"].values())[0]
        flag("F1b_decisions_on_prescribed_signals", dec["status"] == "ok" and dec["regime_pass"] and dec["incoming_resolved"] and dec["n_regime_nodes"] == 82,
             "prescribed 40.2-Hz carriers with resolved native incoming RMS pass the regime screen on all 82 nodes", decision={k: v for k, v in dec.items() if k not in ("regime_mask", "incoming_mask", "details")})
        subs = json.load(open(os.path.join(a["out_dir"], "T03_subcritical.json")))
        flag("F1c_subcritical_products", all(v["interaction_status"] == "ok" and v["stage2_response"]["transfer_check_passed"] for v in subs["settings"].values())
             and all(v["aggregate"] == "pass" for v in subs["returns"].values()) and all(abs(v["last_s"] - 1.846875) < 2e-3 or abs(v["last_s"] - 1.926875) < 2e-3 for v in subs["interactions"].values()),
             "returns pass on the prescribed decays, interaction intervals end at the recorded timestamps below the selected early endpoints, and the Stage-2 response travels with its provenance",
             last_s={k: v["last_s"] for k, v in subs["interactions"].items()}, n_samples={k: v["n_samples"] for k, v in subs["interactions"].items()})
        closure = [r for r in rows if r.get("job") == "stage3_closure_bytes"][0]
        flag("F1d_closure_accounting", L.output_bytes() == rs.dir_bytes(a["out_dir"]) and closure["live_scratch_bytes"] == 0 and any(r.get("kind") == "stage_interval" for r in rows),
             "ledger output equals bytes on disk including the closing record; live scratch measured zero after retirement", ledger_output=L.output_bytes(), disk=rs.dir_bytes(a["out_dir"]))
        setup_rec = json.load(open(os.path.join(a["out_dir"], "records", "stage3_setup.json")))
        flag("F1e_setup_archive_bound", setup_rec["meta"]["manifest_initial_states"] == json.load(open(os.path.join(a["out_dir"], "stage3_manifest.json")))["manifest"]["initial_states"]
             and "sub_a0_q" in setup_rec["schema"] and "ic_b0_ic1401_x0" in setup_rec["schema"], "the setup archive holds the exact states, charts, inputs, subcritical vectors and perturbations bound to the manifest")
        # record sizes for the forecast
        sizes = {}
        for f in os.listdir(os.path.join(a["out_dir"], "records")):
            if f.endswith(".npz"):
                kind = "sub" if f.startswith("s3_sub") else "pair" if "pair" in f else "setup" if "setup" in f else "auto"
                sizes.setdefault(kind, []).append(os.path.getsize(os.path.join(a["out_dir"], "records", f)))
        COST["record_bytes"] = {k: int(max(v)) for k, v in sizes.items()}
        # F2 failure witnesses
        b = run_launch(tmp, "alloc", behaviour={s3.auto_id(0, 0.0, 0.003, 1401, rq.S3_STEPS[0]): "raise"})
        flag("F2a_unexpected_failure_stops_and_accounts_scratch", b["result"]["status"] == "failed" and b["record"]["stop_kind"] == "integrity_or_resource_or_unexpected" and b["record"]["live_scratch_bytes"] == b["scratch_bytes"] > 0
             and len(b["record"]["scratch_files"]) == 3 and any(r.get("kind") == "job_failed" for r in b["ledger"].rows) and b["record"]["n_results"] == 0,
             "an unexpected exception after scratch allocation stops the stage; the receipt records the files and bytes actually present and the failure is charged", scratch_bytes=b["scratch_bytes"], files=b["record"]["scratch_files"])
        c = run_launch(tmp, "finite", behaviour={s3.auto_id(0, 0.0, 0.003, 1402, rq.S3_STEPS[1]): "finite_failure"})
        Rc = c["result"]
        flag("F2b_finite_failure_excludes_case_and_continues", Rc["status"] == "ok_with_finite_failures" and len(Rc["failures"]) == 1 and Rc["results"][(0, 0.0, 0.003, 1402)]["status"] == "failed"
             and Rc["results"][(0, 0.0, 0.003, 1401)]["status"] == "ok" and list(Rc["decisions"].values())[0]["status"] == "unassessed" and len(Rc["returns"]) == 8 and c["scratch_files"] != [],
             "a finite observation failure of one record marks its pair failed with scratch kept, the setting unassessed, and the subcritical cases still run", failures=Rc["failures"], scratch_left=c["scratch_files"])
        real_save = s3.save_record

        def bad_save(out, cid, arrays, expected, ident, meta, emeta, sources, state):
            # the setup archive precedes any scratch; the fault must land on the first record archive (run 2 raised at setup)
            if cid == "stage3_setup":
                return real_save(out, cid, arrays, expected, ident, meta, emeta, sources, state)
            raise ValueError("injected archive failure")
        d = run_launch(tmp, "archive", save_patch=bad_save)
        flag("F2c_archive_failure_keeps_scratch", d["result"]["status"] == "failed" and "injected archive failure" in d["result"]["error"] and d["scratch_bytes"] > 0 and d["record"]["live_scratch_bytes"] == d["scratch_bytes"],
             "an archive failure stops the stage with its scratch preserved and accounted", scratch_bytes=d["scratch_bytes"])
        S = s3.setup(); M = s3.manifest(S); M.pop("_setup")
        nanM = copy.deepcopy(M); nanM["autonomous"][0]["G"] = float("nan")
        e = run_launch(tmp, "nan", accepted=nanM)
        flag("F2d_nonfinite_manifest_refused_by_launcher", e["result"]["status"] == "failed" and "nonfinite" in e["result"]["error"] and e["record"]["n_results"] == 0, "a NaN in the accepted manifest is refused before any record", error=e["result"]["error"][:100])
        tiny = run_launch(tmp, "cap", caps=dict(CAPS, scratch_bytes=1.0))
        flag("F2e_scratch_cap_refusal", tiny["result"]["status"] == "failed" and "scratch cap" in tiny["result"]["error"], "a one-byte scratch cap stops the first record at its prospective check")
        # F3 independent archive contracts
        N = S["net"]["N"]; wn = 2; pair_exp = s3.expected_schema_pair(N, wn)
        good = {k: (np.zeros(v["shape"], dtype=v["dtype"])) for k, v in pair_exp.items()}
        base = os.path.join(tmp, "pair_ok"); rs.save_archive(base, dict(case="p"), good, pair_exp, dict(pins={}), dict(pins={})); rs.load_archive(base, dict(case="p"), pair_exp, dict(pins={}))
        wrong = dict(good); wrong["fc_abs"] = np.zeros((3, wn, N)); base2 = os.path.join(tmp, "pair_wrong")
        np.savez(base2 + ".npz", **wrong); side = json.load(open(base + ".json")); side["npz_sha256"] = rc.sha(base2 + ".npz"); side["schema"] = rs.schema(wrong); json.dump(side, open(base2 + ".json", "w"))
        flag("F3a_wrong_shaped_rehashed_pair_refused", raises(lambda: rs.load_archive(base2, dict(case="p"), pair_exp, dict(pins={})), ValueError) and raises(lambda: rs.save_archive(os.path.join(tmp, "pair_w2"), dict(case="p"), wrong, pair_exp, dict(pins={}), dict(pins={})), ValueError),
             "a self-consistently rehashed pair archive with a wrong-shaped FC block is refused by the independent pair schema on reload and on save")
        setup_data = s3.manifest(S).pop("_setup"); arr = s3.setup_arrays(S, setup_data); exp = s3.expected_schema_setup(N, M)
        tam = dict(arr); tam["ic_b0_ic1401_x0"] = arr["ic_b0_ic1401_x0"] + 1e-9
        flag("F3b_changed_setup_values_refused", rs.schema(arr) == exp and not s3.setup_binding(M, arr) and bool(s3.setup_binding(M, tam)), "the setup arrays match their independent schema and reproduce the manifest hashes; a 1e-9 change of one initial state is refused")
        # F4 decision fixtures (the review's W5-W12 scenarios on the repaired functions)
        n = 8
        def rec():
            return dict(power=np.ones((3, wn, 2, n)), coef=np.ones((3, wn, 2, n, 1), complex), scale=np.ones((3, wn, 2)), var=np.full((3, wn, 2, n), 1e6), flag=np.zeros((3, wn, 2, n), bool),
                        e_cadence=np.zeros((3, wn, n)), e_const=np.zeros((3, wn, n)), rate_window=np.broadcast_to([1., .1, .8, 1.2], (wn, n, 4)).copy(), f_cross=np.full((wn, n), 40.),
                        incoming_rms=np.full((wn, n), .1), delivered=dict(mean=np.full((3, n), 350.)), counters=np.zeros((n, 6)), physical_ok=np.ones(n, bool))
        co, fi = rec(), rec(); fi["power"][:, :, 1] = 1.02; ps = s3.pair_stats(co, fi, wn)
        flag("F4_W5_cadence_status", (ps["cadence_status"] == 1).all() and (ps["power_status"] == 0).all(), "a 2 percent cadence-power discrepancy fails the separate cadence status while the timestep status passes")
        co, fi = rec(), rec(); co["flag"][:] = True; fi["flag"][:] = True; ps = s3.pair_stats(co, fi, wn)
        sve6 = s3.s_vs_e(co, fi, ps)        # corrected after Kaiti's bb2c41e (A1): the screen leaves the S-versus-E resolution status untouched
        flag("F4_W6_screened_unassessed", (ps["power_status"] == 2).all() and (ps["fc_status"] == 2).all() and (sve6["status"] == 0).all() and (sve6["S"] > 10 * sve6["E"]).all(),
             "two screened signals are unassessed for power and FC while the S-versus-E resolution status is assessed on its own terms")
        co, fi = rec(), rec(); co["flag"][0, 0, 0, :3] = True; ps = s3.pair_stats(co, fi, wn)
        flag("F4_W6b_changed_flag_fails", (ps["power_status"][0, 0, :3] == 1).all() and (ps["power_status"][0, 0, 3:] == 0).all() and ps["changed_flag"][0, 0, :3].all(), "a changed low-band flag fails that comparison")
        co, fi = rec(), rec(); co["physical_ok"][:3] = False; m = s3.regime_masks(co, fi, s3.pair_stats(co, fi, wn))
        flag("F4_W7_physical_eligibility", (~m["node"][:, :3]).all() and m["node"][:, 3:].all(), "range violations exclude a node from the regime mask")
        conn = dict(co=rec(), fi=rec()); ctrl = dict(co=rec(), fi=rec()); conn["co"]["rate_window"][:, :, 1] = 1.; conn["fi"]["rate_window"][:, :, 1] = 1.; ctrl["fi"]["rate_window"][:, :, 1] = .949; ctrl["co"]["rate_window"][:, :, 1] = .9501
        pc = s3.pair_stats(conn["co"], conn["fi"], wn); pd_ = s3.pair_stats(ctrl["co"], ctrl["fi"], wn); pd_["rate_rms_abs"][:] = .0011; pd_["rate_step_ok"][:] = True
        em1 = s3.effect_masks(conn, ctrl, pc, pd_); ctrl["co"]["rate_window"][:, :, 1] = .949; em2 = s3.effect_masks(conn, ctrl, pc, pd_)
        flag("F4_W8_both_steps_required", (~em1["rms"]).all() and em2["rms"].all(), "a 5.1 percent fine effect with 4.99 percent at the coarse step is rejected; the same effect at both steps is accepted")
        ctrl2 = dict(co=rec(), fi=rec()); ctrl2["co"]["rate_window"][:, :, 1] = 5.1; ctrl2["fi"]["rate_window"][:, :, 1] = 5.0; em3 = s3.effect_masks(conn, ctrl2, pc, s3.pair_stats(ctrl2["co"], ctrl2["fi"], wn))
        flag("F4_W9_control_eligibility", (~em3["rms"]).all() and (~em3["eligible"]).all(), "a control with a 2 percent RMS step discrepancy is ineligible; no effect is counted")
        fine = s3.interaction_stat(np.ones((8, 1000)), np.full((8, 1000), .9), np.zeros(8), .001, 1.0); coarse = s3.interaction_stat(np.full((8, 500), 2.), np.full((8, 500), 1.8), np.zeros(8), .002, 1.0)
        dc, _ = s3.arm_step_discrepancy(np.full((8, 500), 2.), np.ones((8, 1000)), .002, .001, 1.0); dd, _ = s3.arm_step_discrepancy(np.full((8, 500), 1.8), np.full((8, 1000), .9), .002, .001, 1.0)
        idec = s3.interaction_decision(coarse, fine, dc, dd)
        flag("F4_W10_summed_arm_discrepancies", (~idec["mask"]).all() and abs(float(idec["summed_arm_discrepancy_normalized"][0]) - 1.9) < 1e-12, "identical ratios with summed arm discrepancies of 1.9 are rejected")
        ends = {dt: s3.interaction_stat(np.ones((1, 20000)), np.zeros((1, 20000)), np.zeros(1), dt, 1.8469555507809816) for dt in rq.S3_STEPS}
        flag("F4_W3_recorded_timestamps", all(v["n_samples"] > 0 and v["last_s"] <= 1.8469555507809816 and v["last_s"] > 1.8469555507809816 - 2 * dt for dt, v in ends.items()),
             "the selected early endpoint is applied to recorded timestamps at both steps", ends={str(k): (v["n_samples"], v["last_s"]) for k, v in ends.items()})
        co = dict(ref_rate=np.ones(1), tail_rate_max=np.array([.02]), tail_state_norm_max=np.array([.02])); fi = dict(ref_rate=np.ones(1), tail_rate_max=np.zeros(1), tail_state_norm_max=np.zeros(1))
        rd = s3.return_decision(co, fi)
        flag("F4_W12_unresolved_is_unassessed", rd["aggregate"] == "unassessed" and rd["n_unassessed"] == 1 and rd["n_fail"] == 0 and rd["returned_all"] is False, "an unresolved threshold is unassessed, not a failed return")
        raw = .5 + .1 * np.sin(2 * np.pi * 40 * (np.arange(2000) + 1) * 5e-4); u_rms = float(np.sqrt(np.mean((raw - raw.mean()) ** 2)))
        acc = dict(usum=np.array([[2000 * 350.0]]), usq=np.array([[2000 * (350.0 ** 2 + u_rms ** 2)]]), umin=np.zeros((1, 1)), umax=np.zeros((1, 1)))
        ds = s3.delivered_stats(acc, [(0.0, 1.0)], 5e-4)
        flag("F4_W11_incoming_from_native_accumulators", abs(ds["rms"][0, 0] - u_rms) < 1e-6, "the native delivered-input accumulator reproduces the raw transmitted RMS (constant offsets drop out)", rms=float(ds["rms"][0, 0]), raw_rms=u_rms)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    wall = time.time() - t_start; fc = forecast(COST["record_bytes"], wall); stage3 = fc["stage3_s"]
    rec = dict(release="37d2cc7", code_commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=rc.ROOT).stdout.strip(),
               code_dirty=bool(subprocess.run(["git", "status", "--porcelain", "manuscript/code/ping"], capture_output=True, text=True, cwd=rc.ROOT).stdout.strip()),
               source_sha256=src, threads=threads, simulated=dict(native_82=0.0, linear_82=0.0, isolated=0.0), checks=LEDGER, n_checks=len(LEDGER), n_failed=sum(not x["passed"] for x in LEDGER),
               pass_all=all(x["passed"] for x in LEDGER), costs=COST, forecast=fc, environment=dict(python=sys.version, numpy=np.__version__), cost=dict(wall_s=wall, rss_bytes=rs.rss_bytes()))
    with open(os.path.join(OUT, "stage0g_fixtures.json"), "x") as fh:
        json.dump(rec, fh, indent=1, allow_nan=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps(dict(n_checks=rec["n_checks"], n_failed=rec["n_failed"], pass_all=rec["pass_all"], wall_s=wall, stage3_s=stage3, fits=fc["fits"], driver_sha256=src["driver"]), indent=1))
    for x in LEDGER:
        if not x["passed"]:
            print("FAILED", x["id"], x["formula"])
    return 0 if rec["pass_all"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
