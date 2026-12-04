"""TN0486 R1 Stage 0f: bounded preflight of the Stage-3 driver (r1_stage3.py) within the remaining 82-node allowance.

Trajectory budget: the Stage-0 allowance of 82-node native integration. Run 1 (stage0f/) used 10.15 s of the 15.838 s
that remained after stage0c; run 2 uses 5.401 s of the remaining 5.688 s: a 0.001-s warm-up, one autonomous
coarse/fine pair of 1.0 s, one matched-control pair of 1.0 s and the subcritical connected/disconnected arms at both
steps of 0.35 s. Those short records exercise the executable path end to end (initialization, scratch sinks,
segmented integration, analysis, archive, reload, retirement); their carrier and band statistics are unassessed by
construction (too few periods, no band bins) and are preserved as such.
The full-dimension statistics, decision masks, return estimator and selection logic are exercised on prescribed
synthetic signals at production dimensions, which cost no allowance. Run once from manuscript/code/ping after
committing this file and r1_stage3.py:   ../.venv/bin/python r1_preflight5.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import copy, json, shutil, subprocess, sys, tempfile, time
import numpy as np
import nodes
import r1_core as rc, r1_observe as ro, r1_queue as rq, r1_store as rs, r1_stage3 as s3

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(rc.OUT, "stage0f_run2")          # run 1 (stage0f/) preserved: 47/48, a wrong fixture ordering and a kernel timing that included analysis
SCRATCH = os.path.join(rc.SCRATCH, "stage3_preflight")
SOURCE_FILES = ("r1_core.py", "r1_observe.py", "r1_store.py", "r1_queue.py", "r1_stage1.py", "r1_stage2.py", "r1_stage3.py", "r1_preflight5.py",
                "nodes.py", "normal_form.py", "network_fields.py", "network82.py", "network82_overnight.py", "network82_het.py", "network_compare.py",
                "noise_compare.py", "sampler_nb.py", "network_full.py", "network82_auto.py", "hemodynamics.py", "network82_calib.py", "receptor_crosswalk_scale033.csv")
ALLOWANCE = dict(native_82_s=5.688, linear_82_s=15.88875, isolated_s=84.375,
                 source="remaining after Stage-0f run 1 (15.838 - 10.15, which included the 0.15-s development charge); stage0c run 2 before that")
DEV_CHARGE_S = 0.0                      # the 0.15-s development smoke was charged in run 1
WARMUP_S = 0.001                        # one 0.001-s call so that the timed runs exclude the compiled kernel's cache load
PLANNED_S = WARMUP_S + 2 * 1.0 + 2 * 1.0 + 4 * 0.35   # autonomous pair, control pair, subcritical arms at both steps
PREV = dict(stage4_s=4919.401868958283, stage4_elapsed_s=3031.6, summary_reserve_s=1800.0, s2_audit_charge_s=5.0,
            source="stage0b forecast (4e0d2518) for Stage 4; Kaiti's Stage-2 results review for the 5-s audit charge")
LEDGER = []; DIAG = []; COST = {}; SIM = dict(native_82_s=0.0, linear_82_s=0.0, isolated_s=0.0)


def pins():
    p = {f"manuscript/code/ping/{f}": rc.sha(os.path.join(HERE, f)) for f in SOURCE_FILES}
    import network82_overnight as ov
    for path in (rc.RELEASE_MD, rc.RELEASE_JSON, rc.SPEC, rc.ATLAS, ov.PET, ov.LABELS, os.path.join(HERE, "..", "data", "sc_enigma82", "strucMatrix_with_sctx.csv"),
                 os.path.join(HERE, "..", "data", "sc_enigma82", "strucLabels_with_sctx.csv")):
        p[os.path.relpath(os.path.realpath(path), rc.ROOT)] = rc.sha(path)
    for k, rel in s3.PRED.items():
        p[rel] = rc.sha(os.path.join(rc.ROOT, rel))
    return p


def check(cid, value, tol, formula, **extra):
    fin = bool(np.isfinite(value)); ok = bool(fin and value <= tol)
    LEDGER.append(dict(id=cid, formula=formula, value=float(value) if fin else None, tolerance=tol, passed=ok, **extra)); return ok


def flag(cid, cond, formula, **extra):
    return check(cid, 0.0 if cond else 1.0, 0.0, formula, **extra)


def charge(kind, s):
    SIM[kind] += s
    if SIM[kind] > ALLOWANCE[kind] + 1e-9:
        raise RuntimeError(f"Stage-0f {kind} allowance exceeded")


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False


def short_case(base, cid, T, windows, norm, dt, kind="autonomous", **kw):
    return dict(base, id=cid, T=T, windows=windows, norm=norm, dt=dt, kind=kind, **kw)


# ------------------------------------------------------------------ initialization checks ----------
def init_checks(S, M, charts, ics):
    for b, ch in charts.items():
        flag(f"I1_chart_available_b{b:g}", not ch["unavailable"] and np.all(ch["R"] > 0), f"all 82 continued charts and positive radii at beta/beta_H = {b}", R_min=float(ch["R"].min()), R_max=float(ch["R"].max()),
             lam_re=[float(ch["lam"].real.min()), float(ch["lam"].real.max())])
        for ic in rq.IC_S3:
            st = ics[(b, ic)]; z = st["z"]; x0 = st["x0"]
            lin = 2 * np.real(ch["q"] * z[:, None])
            zlin = np.array([np.vdot(ch["p"][i], lin[i]) for i in range(x0.shape[0])]); zfull = np.array([np.vdot(ch["p"][i], x0[i] - ch["x_star"][i]) for i in range(x0.shape[0])])
            check(f"I2_chart_normalization_b{b:g}_ic{ic}", float(np.max(np.abs(zlin - z) / np.abs(z))), 1e-10, "p^H of the linear part 2 Re(q z) returns z exactly (p^H q = 1, p^H conj(q) = 0)",
                  full_map_projection_residual=float(np.max(np.abs(zfull - z) / np.abs(z))), note="the full quadratic map's projection differs from z by the h11/h20 terms at this amplitude; diagnostic, not a gate")
            theta, fac = s3.draws(ic, x0.shape[0])
            flag(f"I3_draw_order_b{b:g}_ic{ic}", np.allclose(st["theta"], theta) and np.allclose(st["fac"], fac) and theta.min() >= 0 and theta.max() < 2 * np.pi and fac.min() >= 0.8 and fac.max() <= 1.2,
                 "PCG64(key): phases first in [0, 2 pi), radius factors second in [0.8, 1.2], reproducible")
    ids = {}
    for c in M["autonomous"]:
        ids.setdefault((c["beta_over_H"], c["ic"]), set()).add(c["x0_sha"])
    flag("I4_identical_state_across_G_alpha_step", all(len(v) == 1 for v in ids.values()) and len(ids) == 4, "one physical initial state per (beta, IC) shared by every G, alpha and step")
    flag("I5_manifest_counts", len(M["autonomous"]) == 48 and len(M["controls"]) == 16 and len(M["subcritical"]) == 16 and all(c["status"] == "ok" for c in M["autonomous"] + M["subcritical"]),
         "48 autonomous, 16 control slots, 16 subcritical cases, all launchable")
    flag("I6_physical_inputs_recorded", all(c["I_phys_negative_nodes"] == 0 for c in M["autonomous"]), "every autonomous case records its physical tonic range; none negative at the +4 grid",
         ranges=sorted({(c["alpha"], c["ell"], round(c["I_phys_min"], 3), round(c["I_phys_max"], 3)) for c in M["autonomous"]}))
    for a in ("0", "1"):
        s = S["sub"][a]; pert = s3.perturbation(S, s)
        check(f"I7_local_critical_eigenpairs_a{a}", pert["eig_residual_max"], 1e-10, "local critical eigenpair residuals at the actual coupled equilibrium and delivered inputs", setting=s["id"], damping=s["damping"], T=s["T"], early=s["early"])
        ok8 = True
        for ic in rq.IC_S3:
            theta, _ = s3.draws(ic, S["net"]["N"]); A = s3.AMP[ic] * S["R1"]
            rec = 2 * np.real(pert["q"] * (A * np.exp(1j * theta))[:, None])
            ok8 = ok8 and np.allclose(rec, pert["dx"][ic]) and np.all(np.linalg.norm(pert["dx"][ic], axis=1) <= 2 * A * np.linalg.norm(pert["q"], axis=1) + 1e-12)
        flag(f"I8_perturbation_prescription_a{a}", ok8 and abs(s3.AMP[1402] / s3.AMP[1401] - 300.0) < 1e-12,
             "dx_i = 2 Re(q_i A e^{i theta_i}) reproduces from the key's phase draw with A = 0.001 R_+1 (1401) and 0.3 R_+1 (1402); |dx_i| <= 2 A |q_i|",
             amplitudes={str(ic): s3.AMP[ic] * S["R1"] for ic in rq.IC_S3})


# ------------------------------------------------------------------ synthetic estimator fixtures ----
def synthetic_checks(S):
    N = S["net"]["N"]
    # S1 crossing record on a prescribed carrier with a modal phasor; shared endpoints and endpoint phases
    dt = 1.25e-4; T = 20.0; t = (np.arange(rc.steps(T, dt)) + 1) * dt; f0 = 40.2
    raw = 0.5 + 0.05 * np.sin(2 * np.pi * f0 * t + 0.3); tz = (np.arange(rc.steps(T, 1e-3)) + 1) * 1e-3; zp = 0.3 * np.exp(1j * (2 * np.pi * f0 * tz + 0.3))
    cr = s3.crossing_record(raw, dt, 5.0, 20.0, zp)
    flag("S1_crossing_record", cr["status"] == "ok" and abs(cr["f_cross_hz"] - f0) < 1e-3 and abs(cr["f_phase_hz"] - f0) < 1e-3 and cr["crossing_times"].size == cr["n_crossings"]
         and abs(cr["crossing_times"][0] - cr["first_s"]) < 1e-12 and abs(cr["crossing_times"][-1] - cr["last_s"]) < 1e-12 and cr["phase_endpoints"] is not None
         and abs((cr["phase_endpoints"][1] - cr["phase_endpoints"][0]) / (2 * np.pi * (cr["last_s"] - cr["first_s"])) - f0) < 1e-3,
         "prescribed 40.2-Hz carrier: crossing and phase frequencies agree; crossing times retained with the shared first/last endpoints and endpoint phases",
         f_cross=cr["f_cross_hz"], f_phase=cr["f_phase_hz"], n=cr["n_crossings"], resid=cr["fit_resid_rms_s"])
    short = s3.crossing_record(raw[:rc.steps(1.0, dt)], dt, 0.0, 1.0, zp[:rc.steps(1.0, 1e-3)])
    flag("S1b_short_window_unassessed", short["status"] == "unassessed" and short["crossing_times"].size > 0, "a 1-s window (40 periods) is unassessed yet keeps its crossing times")
    # S2 return estimator with a zero t = 0 rate displacement
    dtr = 2.5e-4; Tr = 2.0; n = rc.steps(Tr, dtr); tr = (np.arange(n) + 1) * dtr
    r_star = np.full(N, 0.47); x_star = np.tile(np.linspace(0.0, 1.0, 10), (N, 1))
    amp = 0.01; decay = 2.0
    raw_syn = r_star[:, None] + amp * np.exp(-decay * tr)[None, :] * np.sin(2 * np.pi * 40.0 * tr)[None, :]      # zero at t -> 0, max in the first 0.1 s
    x0 = x_star.copy(); x0[:, 1] += 1.0                                                                          # derivative components only: no rate change at t = 0
    tail_times = np.arange(0.9 * Tr + 1e-3, Tr + 1e-9, 1e-3); tails = np.array([x_star + np.exp(-decay * tt) * (x0 - x_star) for tt in tail_times])
    run = dict(tail_states=tails, tail_times=tail_times)
    class FakeScratch:
        maps = {"raw": raw_syn}
    c = dict(dt=dtr, T=Tr, x0=x0, r0=r_star.copy())
    st = s3.return_stats(S, None, c, run, FakeScratch, x_star, r_star)
    flag("S2a_rate_reference_not_t0", np.all(st["exact_t0_rate"] == 0) and np.all(st["ref_rate"] > 0.9 * amp) and np.all(st["tail_rate_max"] < st["ref_rate"]),
         "zero exact t = 0 rate displacement while the first-0.1-s maximum sets the reference", ref=float(st["ref_rate"][0]), tail=float(st["tail_rate_max"][0]))
    st2 = copy.deepcopy(st); st2["tail_rate_max"] = st["tail_rate_max"] * 1.0
    dec = s3.return_decision(st, st2)
    exp_state = np.exp(-decay * 0.9 * Tr)
    flag("S2b_return_decision", dec["returned_all"] == bool(exp_state < s3.RETURN_FRACTION and np.all(st["tail_rate_max"] < s3.RETURN_FRACTION * st["ref_rate"])) and dec["n_unresolved"] == 0,
         "return decided from the tail maxima against 1 percent of the references with zero step discrepancy (resolved)", returned=dec["returned_all"], state_tail=float(st["tail_state_norm_max"][0]))
    st3 = copy.deepcopy(st); st3["tail_rate_max"] = st["tail_rate_max"] + 0.5 * s3.RETURN_FRACTION * st["ref_rate"]
    dec3 = s3.return_decision(st, st3)
    flag("S2c_unresolved_threshold_unassessed", dec3["n_unresolved"] == N and not dec3["returned_all"], "a tail step discrepancy above a tenth of the threshold leaves the return unassessed")
    # S3 decision masks with failed and missing values
    wins_n = 2
    def fake_res(fvals, rms, inc):
        return dict(f_cross=np.array(fvals, float), rate_window=np.stack([np.zeros((wins_n, N)), np.full((wins_n, N), rms), np.zeros((wins_n, N)), np.zeros((wins_n, N))], -1), incoming_rms=np.full((wins_n, N), inc))
    co = fake_res(np.full((wins_n, N), 40.0), 0.01, 1e-3); fi = fake_res(np.full((wins_n, N), 40.001), 0.01, 1e-3)
    fi["f_cross"][0, :5] = np.nan; fi["rate_window"][1, 5:10, 1] = 1e-5
    ps = dict(rate_rms_abs=np.abs(co["rate_window"][..., 1] - fi["rate_window"][..., 1]), f_abs=np.abs(co["f_cross"] - fi["f_cross"]), rate_mean_rel=np.zeros((wins_n, N)),
              rate_rms_rel=np.abs(co["rate_window"][..., 1] - fi["rate_window"][..., 1]) / fi["rate_window"][..., 1], incoming_rms_abs=np.zeros((wins_n, N)))
    m = s3.regime_masks(co, fi, ps)
    flag("S3a_regime_masks", (~m["node"][0, :5]).all() and (~m["node"][1, 5:10]).all() and m["node"][0, 10:].all() and m["node"][1, 10:].all() and m["incoming_ok"].all(),
         "nodes with an unassessed carrier or an unresolved RMS fail their window; the rest pass; incoming resolved")
    results = {(1, 0.0, 0.003, 1401): dict(status="ok", masks=m), (1, 0.0, 0.003, 1402): dict(status="ok", masks=m)}
    d = s3.setting_decision(results, 1, 0.0, 0.003); d_missing = s3.setting_decision(results, 1, 0.0, 0.01)
    flag("S3b_setting_decision", d["status"] == "ok" and d["n_regime_nodes"] == N - 10 and d["regime_pass"] is False and d["incoming_resolved"] is True and d_missing["status"] == "unassessed",
         "72 passing nodes fail the 78-node intersection; a missing IC pair is unassessed", n=d["n_regime_nodes"])
    good = dict(d, regime_pass=True); dec_all = {(0, 0.0, 0.003): good, (0, 0.5, 0.003): good, (0, 0.0, 0.01): dict(good, incoming_resolved=False), (0, 0.0, 0.03): good, (1, 0.0, 0.003): d_missing}
    G_of = {(0, 0.0, 0.003): 2.16, (0, 0.5, 0.003): 2.16, (0, 0.0, 0.01): 7.13, (0, 0.0, 0.03): 21.6, (1, 0.0, 0.003): 2.16}
    sel = s3.select_controls(dec_all, G_of)
    flag("S3c_control_selection", [(s["beta_over_H"], s["ell"]) for s in sel["0"]["selected"]] == [(0.0, 0.003), (0.5, 0.003)] and sel["1"]["selected"] == [],
         "G then beta order, first two with resolved incoming fluctuation; an unassessed setting is not selectable", selection=sel)
    em = {"rms": np.ones((wins_n, N), bool), "freq": np.zeros((wins_n, N), bool)}; em["rms"][0, :78] = False
    em2 = {"rms": np.ones((wins_n, N), bool), "freq": np.zeros((wins_n, N), bool)}; em2["rms"][1, 70:78] = False
    ed = s3.effect_decision([em, em2])
    flag("S3d_effect_same_type_everywhere", ed["n_rms_regions"] == 4 and ed["exploratory_effect"] is False, "the same effect type must hold in every window and IC; 4 regions do not reach 8")
    # S4 full-dimension analysis on prescribed signals with the real scratch/archive/retirement path
    tmp = tempfile.mkdtemp(prefix="r1_s3f_"); root = os.path.join(SCRATCH, "synthetic")
    try:
        T, dt = 300.0, 1.25e-4; cid = "s3_synthetic_full"; c = dict(stage=3, kind="autonomous", id=cid, dt=dt, T=T, windows=list(s3.WINDOWS), norm=list(s3.NORM), alpha=1, beta_over_H=0.0, ell=0.01, ic=1401)
        sc = s3.Scratch(root, cid, N, dt, T)
        t05 = ro.times(sc.maps["r"].shape[1], 5e-4); t1 = ro.times(sc.maps["zp"].shape[1], 1e-3); traw = ro.times(sc.maps["raw"].shape[1], dt)
        ph = np.linspace(0, 2 * np.pi, N, endpoint=False)
        w0 = time.time()
        for i in range(N):
            sc.maps["r"][i] = 0.5 + 0.01 * np.sin(2 * np.pi * 0.05 * t05 + ph[i]) + 0.001 * np.sin(2 * np.pi * 0.7 * t05)
            sc.maps["zp"][i] = 0.3 * np.exp(1j * (2 * np.pi * 40.2 * t1 + ph[i]))
            sc.maps["raw"][i] = 0.5 + 0.05 * np.sin(2 * np.pi * 40.2 * traw + ph[i]) + 0.01 * np.sin(2 * np.pi * 0.05 * traw + ph[i])
        sc.flush(); COST["synthetic_build_s"] = time.time() - w0
        wins = [tuple(w) for w in s3.WINDOWS] + [tuple(s3.NORM)]
        acc = dict(usum=np.full((3, N), 373.6 * 400000.0), usq=np.full((3, N), 373.6 ** 2 * 400000.0), umin=np.full((3, N), 373.5), umax=np.full((3, N), 373.7),
                   rmin=np.full(N, 0.4), rmax=np.full(N, 0.6), pvmin=np.full(N, 0.2), pvmax=np.full(N, 0.25), nneg=np.zeros(N, np.int64), nhigh=np.zeros(N, np.int64))
        acc["usum"][:2] = 373.6 * 200000.0; acc["usq"][:2] = 373.6 ** 2 * 200000.0
        run = dict(final=np.zeros((N, 10)), filter_init=np.full(N, 0.5), filter_final=np.full((N, 2), 0.5), acc=acc)
        P = S["parent"]; inp = rc.inputs(P["I"], 1, 0.0, 0.01 / P["h0"], P["m"], S["net"])
        w0 = time.time(); res = s3.analyze_record(S, c, sc, run, inp["p"], 0.01 / P["h0"], P["m"]); COST["analysis_300s_s"] = time.time() - w0
        f_ok = np.isfinite(res["f_cross"]).all() and np.allclose(res["f_cross"], 40.2, atol=2e-3)
        nb = res["coef"].shape[4]
        flag("S4a_full_dimension_analysis", f_ok and nb >= 9 and np.all(res["power"][0, :, :, :] > 0) and np.all(np.array(res["bold_mu"]) > 0) and res["n_cross"].min() >= 4000,
             "prescribed 300-s record: carriers at 40.2 Hz on all nodes and windows, band bins present, powers and normalizations positive", nb=nb, n_cross_min=int(res["n_cross"].min()),
             analysis_s=COST["analysis_300s_s"], e_const_max=float(res["e_const"].max()))
        srcs = sc.sources(); arrays = s3.archive_auto(res, run, srcs); expected = s3.expected_schema_auto(N, 2, nb, int(arrays["crossing_times"].size))
        flag("S4b_archive_schema_independent", rs.schema(arrays) == expected, "archive arrays match the expectation from N, windows, band bins and crossing count", bytes=sum(a.nbytes for a in arrays.values()))
        ident = dict(case=cid, release="37d2cc7", acceptance="synthetic"); meta = dict(case=c, pins={}, raw_sources=srcs); emeta = dict(case=c, pins={})
        base = os.path.join(tmp, "records", cid); w0 = time.time()
        rec = rs.save_archive(base, ident, arrays, expected, meta, emeta, raw_sources=[s["path"] for s in srcs]); _, back = rs.load_archive(base, ident, expected, emeta)
        COST["archive_s"] = time.time() - w0; COST["record_bytes"] = os.path.getsize(base + ".npz") + os.path.getsize(base + ".json")
        flag("S4c_round_trip", all(np.array_equal(back[k], arrays[k]) for k in arrays), "reload returns identical arrays", record_bytes=COST["record_bytes"])
        wrong = {k: v for k, v in arrays.items() if k != "plv"}
        flag("S4d_missing_block_refused", raises(lambda: rs.save_archive(os.path.join(tmp, "w"), ident, wrong, expected, meta, emeta), ValueError), "an archive without the PLV block is refused by the independent schema")
        before = sc.bytes(); log = rs.retire(base, ident, expected, emeta, scratch_root=rc.SCRATCH)
        flag("S4e_retirement_after_validation", len(log["deleted"]) == 3 and not any(os.path.exists(p) for p in sc.paths.values()) and before > 2e9, "the three scratch files are deleted only after the archive validated; retention log written", scratch_bytes=before)
        COST["scratch_bytes_300s_fine"] = before
        sc2 = s3.Scratch(root, cid + "_b", N, dt, 1.0); sc2.maps["raw"][:] = 1.0; sc2.flush(); srcs2 = sc2.sources()
        base2 = os.path.join(tmp, "records", cid + "_b"); arrays2 = {"a": np.ones(3)}
        rs.save_archive(base2, dict(case="b"), arrays2, rs.schema(arrays2), dict(pins={}), dict(pins={}), raw_sources=[s["path"] for s in srcs2])
        sc2.maps["raw"][0, 0] = 2.0; sc2.flush()
        flag("S4f_changed_raw_not_retired", raises(lambda: rs.retire(base2, dict(case="b"), rs.schema(arrays2), dict(pins={}), scratch_root=rc.SCRATCH), ValueError) and all(os.path.exists(p) for p in sc2.paths.values()),
             "a scratch file changed after archiving is refused and kept")
        for p in sc2.paths.values():
            os.remove(p)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    # S5 manifest binding
    M = s3.manifest(S); M.pop("_charts"); M.pop("_ics")
    alt = copy.deepcopy(M); alt["autonomous"][3]["x0_sha"] = "0" * 64
    short_m = copy.deepcopy(M); short_m["subcritical"] = short_m["subcritical"][:-1]
    altc = copy.deepcopy(M); altc["charts"]["0.5"]["chart_sha"] = "1" * 64
    flag("S5_manifest_binding", bool(s3.manifest_mismatches(alt, M)) and bool(s3.manifest_mismatches(short_m, M)) and bool(s3.manifest_mismatches(altc, M)) and not s3.manifest_mismatches(copy.deepcopy(M), M),
         "a changed initial-state hash, a missing case and a changed chart hash are refused; an identical manifest passes")
    return M


# ------------------------------------------------------------------ short real runs (allowance) ----
def real_runs(S, M, charts, ics):
    N = S["net"]["N"]; P = S["parent"]; net = S["net"]; root = os.path.join(SCRATCH, "real"); tmp = tempfile.mkdtemp(prefix="r1_s3r_")
    out = {}
    try:
        # autonomous pair, alpha = 1, beta = 0, ell = 0.01, IC 1401, T = 2 s; windows [0.5, 1.25), [1.25, 2.0); norm [0.5, 2.0)
        ch = charts[0.0]; x0 = ics[(0.0, 1401)]["x0"]; modal = (ch["x_star"], ch["p"]); G = 0.01 / P["h0"]; inp = rc.inputs(P["I"], 1, 0.0, G, P["m"], net)
        wins = [[0.25, 0.625], [0.625, 1.0]]; norm = [0.25, 1.0]; done = {}; T_SHORT = 1.0
        charge("native_82_s", WARMUP_S)                                   # cache load of the compiled kernel, excluded from the timed runs
        rc.run_native(x0, inp["p"], G, P["m"], rq.S3_STEPS[0], WARMUP_S, net["csr"], modal, store_raw=False, chunk=rc.steps(WARMUP_S, rq.S3_STEPS[0]))
        for dt in rq.S3_STEPS:
            c = dict(stage=3, kind="autonomous", id=f"pf_auto_dt{dt * 1e3:g}ms", dt=dt, T=T_SHORT, windows=wins, norm=norm, alpha=1, beta_over_H=0.0, ell=0.01, ic=1401, G=G)
            charge("native_82_s", c["T"]); w0 = time.time(); ex = s3.execute(S, c, x0, inp["p"], G, P["m"], modal, root); COST[f"auto_execute_dt{dt * 1e3:g}ms_s"] = time.time() - w0
            COST[f"auto_run_dt{dt * 1e3:g}ms_s"] = ex["run_s"]; COST[f"auto_analysis_short_dt{dt * 1e3:g}ms_s"] = ex["analysis_s"]
            COST[f"steps_dt{dt * 1e3:g}ms"] = rc.steps(c["T"], dt); done[dt] = (c, ex)
        co, fi = done[rq.S3_STEPS[0]][1]["res"], done[rq.S3_STEPS[1]][1]["res"]
        ps = s3.pair_stats(co, fi, 2); masks = s3.regime_masks(co, fi, ps); sve = s3.s_vs_e(co, fi, ps)
        rate_rms_rel = float(np.nanmax(ps["rate_rms_rel"])); mean_rel = float(np.nanmax(ps["rate_mean_rel"]))
        flag("R1_autonomous_pair_executes", all(ex["run"]["counts"]["raw"] == rc.steps(T_SHORT, c["dt"]) for c, ex in done.values()) and np.all(co["counters"][:, 4] == 0) and np.all(co["counters"][:, 5] == 0)
             and all((cs[0] == "unassessed") for w in co["carrier_status"] for cs in w) and (~masks["node"]).all(),
             "both steps integrate 1.5 s from the pinned state with no range violation; 0.5-s windows leave every carrier unassessed and every regime mask false, as declared",
             rate_rms_rel_max=rate_rms_rel, rate_mean_rel_max=mean_rel, delivered_mean_range=[float(co["delivered"]["mean"].min()), float(co["delivered"]["mean"].max())],
             raw_rms_range=[float(np.nanmin(co["rate_window"][:, :, 1])), float(np.nanmax(co["rate_window"][:, :, 1]))])
        check("R1b_step_agreement_rate_mean", mean_rel, s3.STEP_REL, "coarse vs fine window mean of the raw rate (2-s run)")
        check("R1c_step_agreement_rate_rms", rate_rms_rel, 0.05, "coarse vs fine centered RMS of the raw rate over 0.75-s windows (transient, diagnostic bound 5 percent)")
        entries = []
        for dt, (c, ex) in done.items():
            srcs = ex["scratch"].sources(); arrays = s3.archive_auto(ex["res"], ex["run"], srcs); nb = arrays["coef"].shape[4]
            expected = s3.expected_schema_auto(N, 2, nb, int(arrays["crossing_times"].size)); ident = dict(case=c["id"], release="37d2cc7", acceptance="preflight")
            base = os.path.join(tmp, "records", c["id"]); rs.save_archive(base, ident, arrays, expected, dict(case=c, pins={}, raw_sources=srcs), dict(case=c, pins={}), raw_sources=[s["path"] for s in srcs])
            rs.load_archive(base, ident, expected, dict(case=c, pins={})); entries.append((base, ident, expected, dict(case=c, pins={})))
            COST[f"auto_record_bytes_short_dt{dt * 1e3:g}ms"] = os.path.getsize(base + ".npz")
        for e in entries:
            rs.retire(*e, scratch_root=rc.SCRATCH)
        flag("R1d_pair_archived_and_retired", not any(os.path.exists(p) for c, ex in done.values() for p in ex["scratch"].paths.values()), "both records archived with raw provenance and their scratch retired")
        out["control_u"] = {dt: done[dt][1]["res"]["delivered"]["mean"][2] for dt in rq.S3_STEPS}
        # matched control pair at the frozen means
        cdone = {}
        for dt in rq.S3_STEPS:
            u = out["control_u"][dt]; c = dict(stage=3, kind="matched_control", id=f"pf_ctrl_dt{dt * 1e3:g}ms", dt=dt, T=T_SHORT, windows=wins, norm=norm, alpha=1, beta_over_H=0.0, ell=0.01, ic=1401)
            charge("native_82_s", c["T"]); w0 = time.time(); ex = s3.execute(S, c, x0, u, 0.0, 0.0, modal, root, control_u=u); COST[f"ctrl_run_dt{dt * 1e3:g}ms_s"] = time.time() - w0; cdone[dt] = (c, ex)
        cco, cfi = cdone[rq.S3_STEPS[0]][1]["res"], cdone[rq.S3_STEPS[1]][1]["res"]; cps = s3.pair_stats(cco, cfi, 2)
        em = s3.effect_masks(fi, cfi, ps, cps)
        flag("R2_control_pair_executes", all(ex["run"]["counts"]["raw"] == rc.steps(T_SHORT, c["dt"]) for c, ex in cdone.values()) and np.all(cco["incoming_rms"] == 0) and np.allclose(cco["delivered"]["mean"][2], out["control_u"][rq.S3_STEPS[0]]),
             "uncoupled controls at the frozen total inputs integrate with zero incoming fluctuation and the frozen means reproduced", d_rms_max=float(np.nanmax(em["d_rms"])), n_rms_effects=int(em["rms"].sum()))
        for c, ex in cdone.values():
            for p in ex["scratch"].paths.values():
                os.remove(p)
        # subcritical pair at the alpha = 0 setting: connected and disconnected, both steps, T = 1 s
        s = S["sub"]["0"]; pert = s3.perturbation(S, s); x_star = s["x"].reshape(N, 10); x0s = x_star + pert["dx"][1402]; r0 = nodes.sigmoid(x0s[:, 0] + x0s[:, 2] + x0s[:, 4], nodes.V0_P2)
        sdone = {}; T_SUB = 0.35
        for arm in ("connected", "disconnected"):
            for dt in rq.S3_STEPS:
                c = dict(stage=3, kind="subcritical_return", id=f"pf_sub_{arm}_dt{dt * 1e3:g}ms", dt=dt, T=T_SUB, windows=[], norm=None, alpha=0, arm=arm, ic=1402)
                if arm == "connected":
                    inp = rc.inputs(s["I"], s["alpha"], s["beta_over_H"], s["G"], s["m"], net); p, G = inp["p"], s["G"]
                else:
                    p, G = s["u"], 0.0
                charge("native_82_s", c["T"]); w0 = time.time(); ex = s3.execute(S, c, x0s, p, G, s["m"], (x_star, pert["p"]), root, tail_states=True, r0=r0)
                COST[f"sub_run_{arm}_dt{dt * 1e3:g}ms_s"] = time.time() - w0; sdone[(arm, dt)] = (c, ex)
        stc, stf = sdone[("connected", rq.S3_STEPS[0])][1]["stats"], sdone[("connected", rq.S3_STEPS[1])][1]["stats"]
        dec = s3.return_decision(stc, stf)
        n_tail = int(round(0.1 * T_SUB / 1e-3))
        flag("R3_subcritical_pair_executes", stc["n_tail"] == n_tail and stc["tail_grid"].size == n_tail and abs(stc["tail_grid"][-1] - T_SUB) < 1e-9 and np.all(np.isfinite(stc["ref_rate"])) and np.all(stc["ref_rate"] > 0)
             and np.all(np.isfinite(stc["exact_t0_rate"])) and np.all(np.isfinite(stc["tail_state_norm_max"])) and all(ex["run"]["counts"]["raw"] == rc.steps(T_SUB, c["dt"]) for c, ex in sdone.values()),
             "connected and disconnected arms at both steps integrate from the distributed displacement with the 1-ms tail grid over the last 10 percent; the first-0.1-s rate reference and the exact t = 0 deviation are both retained (run 1 wrongly required an ordering between them)",
             ref_rate_range=[float(stc["ref_rate"].min()), float(stc["ref_rate"].max())], exact_t0_range=[float(stc["exact_t0_rate"].min()), float(stc["exact_t0_rate"].max())],
             tail_state_norm_max=float(stc["tail_state_norm_max"].max()), n_returned_short=dec["n_returned"], n_unresolved=dec["n_unresolved"], n_tail=n_tail)
        inter = s3.interaction_stat(sdone[("connected", rq.S3_STEPS[1])][1]["raw"], sdone[("disconnected", rq.S3_STEPS[1])][1]["raw"], s["r"], rq.S3_STEPS[1], T_SUB)
        flag("R3b_interaction_statistic_finite", np.all(np.isfinite(inter["ratio"])) and np.all(inter["den"] > 0), "the early-interval interaction ratio is finite on every node", ratio_median=float(np.median(inter["ratio"])), ratio_max=float(inter["ratio"].max()))
        for (arm, dt), (c, ex) in sdone.items():
            srcs = ex["scratch"].sources(); arrays = s3.archive_sub(ex["stats"], ex["run"], srcs); expected = s3.expected_schema_sub(N, int(ex["run"]["tail_states"].shape[0]))
            flag(f"R3c_subcritical_schema_{arm}_dt{dt * 1e3:g}ms", rs.schema(arrays) == expected, "subcritical archive arrays match the expected schema")
            for p in ex["scratch"].paths.values():
                os.remove(p)
        out["sub_ratio_median"] = float(np.median(inter["ratio"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True); shutil.rmtree(root, ignore_errors=True)
    return out


def guard_checks(S, M):
    tmp = tempfile.mkdtemp(prefix="r1_s3g_")
    try:
        caps = dict(processing_s=21600, elapsed_s=14400, summary_reserve_s=1800, rss_bytes=36e9, output_bytes=8e9, scratch_bytes=24e9, workers=2)
        costs = dict(us_per_step=25.0, analysis_s_per_record=60.0, record_bytes=3e7)
        bad = copy.deepcopy(M); bad["autonomous"][0]["x0_sha"] = "f" * 64
        r = s3.launch(caps, os.path.join(tmp, "l1.json"), bad, lambda: {"a": "1"}, "synthetic", costs, out_dir=os.path.join(tmp, "s3a"), scratch_root=os.path.join(tmp, "scr"))
        flag("G1_manifest_mismatch_refused", r["status"] == "failed" and "manifest differs" in (r["error"] or "") and not os.path.exists(os.path.join(tmp, "s3a", "records")), "a changed accepted initial-state hash fails the launch before any record", error=(r["error"] or "")[:120])
        tiny = dict(caps, scratch_bytes=1.0)
        r2 = s3.launch(tiny, os.path.join(tmp, "l2.json"), M, lambda: {"a": "1"}, "synthetic", costs, out_dir=os.path.join(tmp, "s3b"), scratch_root=os.path.join(tmp, "scr2"))
        L2 = rs.Ledger(os.path.join(tmp, "l2.json"))
        flag("G2_scratch_cap_refused_before_run", r2["status"] == "failed" and "scratch cap" in (r2["error"] or "") and any(x.get("kind") == "job_failed" for x in L2.rows) and L2.output_bytes() == rs.dir_bytes(os.path.join(tmp, "s3b")),
             "a one-byte scratch cap stops the first record at its prospective check; failure charged and closure bytes reconciled", error=(r2["error"] or "")[:80])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


# ------------------------------------------------------------------ forecast -------------------------
def forecast(S, real, stage0f_s):
    N = S["net"]["N"]; us = {}
    for dt in rq.S3_STEPS:
        us[dt] = COST[f"auto_run_dt{dt * 1e3:g}ms_s"] / COST[f"steps_dt{dt * 1e3:g}ms"] * 1e6          # integration only (run_record), warm cache
    us_per_step = max(max(us.values()), 20.76) * 1.2                                                     # never below the Stage-0 measurement
    analysis = COST["analysis_300s_s"] * 1.3
    def rec_s(T, dt):
        return rc.steps(T, dt) * us_per_step * 1e-6 + analysis + COST["archive_s"]
    auto = sum(rec_s(300.0, dt) for dt in rq.S3_STEPS) * 24; ctrl = sum(rec_s(300.0, dt) for dt in rq.S3_STEPS) * 8
    sub_T = {a: (S["sub"][a]["T"] if S["sub"][a] else 0.0) for a in ("0", "1")}
    sub = sum(rc.steps(sub_T[a], dt) * us_per_step * 1e-6 * 2 + 20.0 for a in ("0", "1") for dt in rq.S3_STEPS) * 2
    stage3 = (auto + ctrl + sub + 120.0) * 1.1
    scratch_pair = max(rc.steps(300.0, dt) * N * 8 + rc.steps(300.0, dt) // rc.steps(5e-4, dt) * N * 8 + rc.steps(300.0, dt) // rc.steps(1e-3, dt) * N * 16 for dt in rq.S3_STEPS) * 2
    out_bytes = (48 + 16) * COST["record_bytes"] * 1.2 + 16 * 2e6 + 40 * 5e5 + 1e7
    L2 = rs.Ledger(os.path.join(rc.ROOT, s3.PRED["s2_ledger"]))
    carry_s = L2.processing_s() + PREV["s2_audit_charge_s"] + stage0f_s; carry_el = L2.elapsed_s() + PREV["s2_audit_charge_s"] + stage0f_s
    proc = carry_s + stage3 + PREV["stage4_s"] + PREV["summary_reserve_s"]; elapsed = carry_el + stage3 + PREV["stage4_elapsed_s"]
    return dict(us_per_step_measured=us, us_per_step_used=us_per_step, analysis_s_per_record=analysis, archive_s=COST["archive_s"], record_bytes=COST["record_bytes"],
                stage3_s=stage3, stage3_autonomous_s=auto, stage3_controls_s=ctrl, stage3_subcritical_s=sub, stage3_output_bytes=out_bytes, scratch_pair_bytes=scratch_pair,
                subcritical_T=sub_T, carry_processing_s=carry_s, carry_elapsed_s=carry_el, stage2_ledger_processing_s=L2.processing_s(), stage0f_s=stage0f_s,
                processing_total_s=proc, elapsed_total_s=elapsed, previous=PREV, serial=True,
                fits=dict(processing=proc <= 21600, elapsed=elapsed <= 14400, output=(L2.output_bytes() + out_bytes) <= 8e9, scratch=scratch_pair <= 24e9),
                assumptions="serial; per-step cost from the 2-s real runs (+20%), analysis from the prescribed 300-s record (+30%), controls assumed at the maximum 16; "
                            "subcritical durations from the Stage-2 damping; carry = closed Stage-2 ledger + 5-s audit charge + this preflight; Stage 4 unchanged from stage0b")


def main():
    t_start = time.time(); threads = rs.enforce_threads(); p0 = pins()
    os.makedirs(OUT, exist_ok=False); os.makedirs(SCRATCH, exist_ok=True)
    charge("native_82_s", DEV_CHARGE_S)                      # development smoke runs made before commit, charged first
    S = s3.setup(); M = s3.manifest(S); charts = M.pop("_charts"); ics = M.pop("_ics")
    init_checks(S, M, charts, ics)
    Msyn = synthetic_checks(S)
    guard_checks(S, M)
    real = real_runs(S, M, charts, ics)                      # last: the only consumer of the trajectory allowance
    flag("P0_pins_unchanged", pins() == p0, "all source, input and predecessor hashes equal before and after")
    flag("A0_allowance_respected", SIM["native_82_s"] <= ALLOWANCE["native_82_s"] and abs(SIM["native_82_s"] - (PLANNED_S + DEV_CHARGE_S)) < 1e-9,
         "10.0 s of planned runs plus the 0.1-s development charge against the remaining 15.838 s of 82-node native allowance; nothing else simulated", simulated=SIM)
    stage0f_s = time.time() - t_start
    fc = forecast(S, real, stage0f_s)
    rec = dict(release="37d2cc7", code_commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=rc.ROOT).stdout.strip(),
               code_dirty=bool(subprocess.run(["git", "status", "--porcelain", "manuscript/code/ping"], capture_output=True, text=True, cwd=rc.ROOT).stdout.strip()),
               threads=threads, allowance=ALLOWANCE, simulated=SIM, remaining_allowance_after={k: ALLOWANCE[k] - SIM[k] for k in SIM}, checks=LEDGER, n_checks=len(LEDGER),
               n_failed=sum(not c["passed"] for c in LEDGER), pass_all=all(c["passed"] for c in LEDGER), stage3_manifest=M, parent=S["parent"], R1=S["R1"],
               subcritical_settings={a: ({k: v for k, v in s.items() if k not in ("x", "u", "r", "p", "lam")} if s else None) for a, s in S["sub"].items()},
               predecessors=S["predecessors"], diagnostics=DIAG, costs=COST, forecast=fc, pins=p0, environment=dict(python=sys.version, numpy=np.__version__),
               cost=dict(wall_s=stage0f_s, rss_bytes=rs.rss_bytes()))
    with open(os.path.join(OUT, "stage0f_preflight.json"), "x") as fh:
        json.dump(rec, fh, indent=1, allow_nan=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps(dict(n_checks=rec["n_checks"], n_failed=rec["n_failed"], pass_all=rec["pass_all"], wall_s=stage0f_s, simulated=SIM, forecast=fc["fits"], stage3_s=fc["stage3_s"]), indent=1))
    for c in LEDGER:
        if not c["passed"]:
            print("FAILED", c["id"], c["value"], c["tolerance"], c["formula"])
    return 0 if rec["pass_all"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
