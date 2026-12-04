"""Test A (isolation control) of Kaiti's fast-input specification notes/2026-10-22_kaiti_fast_input/proposal.md (82aff90):
the native T13 operating point with exact zero dynamic interparcel coupling. Prepared, not released.

Each parcel keeps its local PING recurrence, receptor heterogeneity, initial neural state (ICs 1401/1402), no noise, no delay and
the 0.25-ms RK4 step; T = 2400 s, windows [400, 1400) and [1400, 2400), normalization [400, 2400), as in the T13 native records,
which are the comparators. Two constant inputs:

    A-reference  u_i = p_i                         the compensated reference input (alpha = 1: p_i = I + beta rho_i, G-independent)
    A-mean       u_i = delivered_mean[2]_i          the paired T13 native record's mean total input p_i + mean(C_i) over [400, 2400)

The field is f(X_i, u_i) with no network term (G_dynamic = 0 in r1_q2.native_chunk_q2, arm native, so the delivered signal C is
identically zero); the observation is X_i = 270 r_i + u_i, with no counterfactual network input. Input vectors are written once
(plan) to notes/2026-10-22_klaus_iso/inputs and pinned by hash together with the native archive they come from.

    ../.venv/bin/python r1_q2iso.py check                  # executable checks (checks.json), no production trajectories
    ../.venv/bin/python r1_q2iso.py plan                   # input vectors and the four-case manifest (queue.json), no execution
    ../.venv/bin/python r1_q2iso.py fixture                # one short end-to-end record through the worker path (fixture.json)
    ../.venv/bin/python r1_q2iso.py run <release-commit>   # one worker, one-hour ceiling, 40-GB resident ceiling (not released)
    ../.venv/bin/python r1_q2iso.py record <case.json>     # one record (worker)
"""
import glob, json, os, subprocess, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import network_compare as nk, hemodynamics as hd
import r1_core as rc, r1_observe as ro, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_delay as rd, r1_variants as rv, r1_signal_io as sio
import r1_q2 as q2

BLOCK = "q2iso"; OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_iso"); SCRATCH = os.path.join(rc.SCRATCH, "fit_q2iso")
SPEC = "82aff90"; SPEC_NOTE = "notes/2026-10-22_kaiti_fast_input/proposal.md"
Q2_OUT = q2.OUT; ICS = q2.ICS_Q2; MODES = ("ref", "mean")
MODE_DESC = {"ref": "A-reference: zero dynamic coupling, constant input p_i (the compensated reference input, unchanged)",
             "mean": "A-mean: zero dynamic coupling, constant input delivered_mean[2]_i of the paired T13 native record (p_i + mean C_i over [400, 2400))"}
G_DYN = 0.0; HOURS_CEILING = 1.0; RSS_CEILING_GB = 40.0; RECORD_S_EST = 500.0; WORKERS = 1
FIXTURE = os.environ.get("Q2ISO_FIXTURE")                              # set by the fixture command: short record into a scratch folder
if FIXTURE:
    OUT = FIXTURE; SCRATCH = os.path.join(FIXTURE, "scratch")


def native_id(ic):
    return f"s3b_q2native_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms"


def native_archive(ic):
    """The paired T13 native archive, its recorded hash and its mean-input arrays."""
    path = os.path.join(Q2_OUT, "records", native_id(ic) + ".npz"); res = json.load(open(os.path.join(Q2_OUT, "results", native_id(ic) + ".json")))
    sha = rc.sha(path)
    if sha != res["npz_sha256"]:
        raise RuntimeError(f"native archive {path} differs from its recorded hash")
    z = np.load(path)
    return dict(path=os.path.relpath(path, rc.ROOT), sha=sha, delivered_mean=np.asarray(z["delivered_mean"], float), delivered_rms=np.asarray(z["delivered_rms"], float))


def input_path(ic, mode):
    return os.path.join(OUT if not FIXTURE else os.path.join(rc.NOTES, "2026-10-22_klaus_iso"), "inputs", f"u_{mode}_ic{ic}.npy")


def reference_input(S):
    P = S["parent"]; return rv.inputs_general(P["I"], q2.ALPHA_Q2, q2.BOV_Q2, G_DYN, P["m"], S["net"])["p"]


def iso_cases(S=None):
    S = s3.setup() if S is None else S; S, ch, ics = s3b.setup_auto(q2.BOV_Q2, ICS, S=S); cases = []; p = reference_input(S)
    for ic in ICS:
        na = native_archive(ic)
        for mode in MODES:
            c = s3b.general_case(S, ch, ics, q2.ALPHA_Q2, q2.BOV_Q2, G_DYN, ic, q2.T_Q2, q2.WIN_Q2, q2.NORM_Q2, f"q2iso{mode}")
            u = p if mode == "ref" else na["delivered_mean"][2]
            c.update(variant=f"q2iso{mode}", variant_desc=MODE_DESC[mode], release=None, release_note=None, spec=SPEC, spec_note=SPEC_NOTE, task="Q2 test A",
                     G_dynamic=G_DYN, G_reference=float(q2.G_Q2), input_mode=mode, u_applied_sha=s3.sha_arr(u), u_applied_file=os.path.relpath(input_path(ic, mode), rc.ROOT),
                     native_comparator=dict(id=native_id(ic), archive=na["path"], npz_sha256=na["sha"], source_array="delivered_mean[2] (mean of u = p + C over [400, 2400))"),
                     filter=dict(arm="native", nsec=0, cmul=0.0, applied_to="none: the dynamic network term is zero (G_dynamic = 0); no interparcel signal is delivered"),
                     observation="X_i = 270 r_i + u_i (no counterfactual network input)", status="ok")
            cases.append(c)
    return cases, S, ch, ics


def load_input(c):
    path = os.path.join(rc.ROOT, c["u_applied_file"]); u = np.load(path)
    if s3.sha_arr(u) != c["u_applied_sha"]:
        raise RuntimeError(f"applied input {path} differs from the case hash")
    if c["input_mode"] == "mean":
        na = native_archive(int(c["ic"]))
        if na["sha"] != c["native_comparator"]["npz_sha256"] or not np.array_equal(na["delivered_mean"][2], u):
            raise RuntimeError("A-mean input differs from the pinned native archive's delivered_mean[2]")
    return u


# ------------------------------------------------------------------ worker -------------------------------------------
def export_signals_iso(out_dir, c, net, u, scratch, arrays, t05, idx, ex_masks, exn, env_slow):
    """Isolated-parcel BOLD (X = 270 r_f + u) of all 82 regions at 0.1 s, the filtered rate and drive at 0.1 s, the gamma envelope
    display export and per-window excerpts (2 s raw P2 rate of all regions; 30 s of six regions)."""
    os.makedirs(out_dir, exist_ok=True); N = net["N"]; labels = np.array(net["labels"]); uu = np.asarray(u, float)
    R = scratch.maps["r"]; norm_mask = ro.mask(t05, *c["norm"]); B = np.full((N, idx.size), np.nan); mu = np.zeros(N); status = np.zeros(N, np.int64); Rg = np.empty((N, idx.size))
    Rex = [np.empty((len(exn), int(mk.sum()))) for mk in ex_masks]; Bex = [np.full((len(exn), int(mk.sum())), np.nan) for mk in ex_masks]
    for i in range(N):
        Ri = np.asarray(R[i]); Xi = rc.M_LOCAL * Ri + uu[i]; Rg[i] = Ri[idx]; bi, mu[i] = ro.bold(Xi, norm_mask, rc.STORE_R)
        if bi is None:
            status[i] = s3.STATUS["unassessed"]
        else:
            B[i] = bi[idx]
        if i in exn:
            k = list(exn).index(i)
            for e, mk in enumerate(ex_masks):
                Rex[e][k] = Ri[mk]
                if bi is not None:
                    Bex[e][k] = bi[mk]
    ok = status == s3.STATUS["pass"]
    checks = dict(bold_mu_equals_archive=bool(np.array_equal(mu[ok], np.asarray(arrays["bold_mu"])[ok])), bold_status_equals_archive=bool(np.array_equal(status, np.asarray(arrays["bold_status"]))), n_unassessed_nodes=int(np.sum(~ok)))
    np.savez(os.path.join(out_dir, "bold_0p1s.npz"), t_s=t05[idx], bold=B, bold_mu=mu, bold_status=status, labels=labels, windows=np.array(c["windows"], float), norm=np.array(c["norm"], float))
    np.savez(os.path.join(out_dir, "slow_0p1s.npz"), t_s=t05[idx], rate_filtered=Rg, drive=rc.M_LOCAL * Rg + uu[:, None], u_applied=uu, labels=labels,
             note="5-Hz anti-aliased rate and the isolated drive X = 270 r + u subsampled to 0.1 s; residual 5-10 Hz content aliases; the archive's band arrays are the spectral reference")
    raw = scratch.maps["raw"]; traw = ro.times(raw.shape[1], c["dt"]); exc = dict(nodes=np.array(exn, np.int64), labels=np.array(sio.EXCERPT_LABELS))
    for e, (lo, _) in enumerate(c["windows"]):
        mraw = ro.mask(traw, lo, lo + q2.EXCERPT_S); tag = f"w{e + 1}"
        exc[f"{tag}_t_raw_s"] = traw[mraw]; exc[f"{tag}_rate_raw_all82"] = np.stack([np.asarray(raw[i])[mraw] for i in range(N)])
        exc[f"{tag}_t05_s"] = t05[ex_masks[e]]; exc[f"{tag}_rate_filtered"] = Rex[e]; exc[f"{tag}_bold"] = Bex[e]
    np.savez(os.path.join(out_dir, "excerpts.npz"), **exc)
    np.savez(os.path.join(out_dir, "envelope_0p1s.npz"), t_s=q2.GRID_S * (np.arange(env_slow.shape[1]) + 1), envelope=env_slow, labels=labels, note="display export of the modal gamma envelope after the 5-Hz anti-alias filter; the archive's env arrays are the reference")
    with open(os.path.join(out_dir, "signals.json"), "w") as fh:
        json.dump(dict(case=c["id"], created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks=checks, input_mode=c["input_mode"]), fh, indent=1)
    return checks


def record_main(case_path):
    threads = rs.enforce_threads(); c = json.load(open(case_path)); cid = c["id"]
    os.makedirs(os.path.join(OUT, "results"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True); res_path = os.path.join(OUT, "results", cid + ".json"); log_path = os.path.join(OUT, "logs", cid + ".progress")
    def log(msg):
        with open(log_path, "a") as fh:
            fh.write(time.strftime("%H:%M:%S ") + msg + "\n")
    t_all = time.time(); sc = None
    try:
        S = s3.setup(); N = S["net"]["N"]; p0 = s3b.pins(); p0["manuscript/code/ping/r1_q2iso.py"] = rc.sha(os.path.abspath(__file__)); p0["manuscript/code/ping/r1_q2.py"] = rc.sha(os.path.join(HERE, "r1_q2.py"))
        if s3.sha_arr(S["net"]["W"]) != c["W_sha"]:
            raise RuntimeError("worker network matrix differs from the case")
        S, ch, ics = s3b.setup_auto(float(c["beta_over_H"]), (int(c["ic"]),), S=S); x0 = ics[c["ic"]][0]; P = S["parent"]; p = reference_input(S); m = P["m"]; modal = (ch["x_star"], ch["p"])
        if s3.sha_arr(x0) != c["x0_sha"] or s3.chart_sha(ch) != c["chart_sha"] or s3.sha_arr(p) != c["p_sha"]:
            raise RuntimeError("initial state, chart or reference input differs from the case")
        if c["G_dynamic"] != 0.0 or c["G"] != 0.0 or c["filter"]["arm"] != "native":
            raise RuntimeError("test A requires exact zero dynamic coupling and no filter")
        u = load_input(c); G = 0.0
        os.makedirs(SCRATCH, exist_ok=True); sc = q2.Q2Scratch(SCRATCH, cid, N, c["dt"], c["T"])
        t0 = time.time(); run = q2.run_record_fit_q2(S, c, x0, u, G, m, modal, sc, log=log); sc.flush(); run_s = time.time() - t0; log(f"integration done {run_s:.0f} s")
        cmax = float(np.max(np.abs(np.asarray(sc.maps["c"])))); dmean = s3.delivered_stats(run["acc"], [tuple(w) for w in c["windows"]] + [tuple(c["norm"])], c["dt"])
        iso = dict(stored_delivered_signal_max_abs=cmax, c_last_max_abs=float(np.max(np.abs(run["c_last"]))),
                   input_mean_max_rel_err=float(np.max(np.abs(dmean["mean"] - u[None, :]) / np.abs(u)[None, :])), input_rms_max=float(np.max(dmean["rms"])))
        if cmax != 0.0 or iso["c_last_max_abs"] != 0.0 or iso["input_mean_max_rel_err"] > 1e-9:          # accumulated-sum rounding over 9.6e6 steps; the field reads u directly
            raise RuntimeError(f"isolation check failed: {iso}")
        t0 = time.time(); res = rd.analyze_record_fit_delay(S, c, sc, run, u, G, m); log(f"production analysis done {time.time() - t0:.0f} s")
        t05, gidx, ex_masks = q2.export_grid(c, sc.maps["r"].shape[1]); exn = [list(S["net"]["labels"]).index(l) for l in sio.EXCERPT_LABELS]
        sp = q2.slow_spectra(S, c, sc, u, G, m); analysis_s = time.time() - t0; log(f"slow spectra done; analysis {analysis_s:.0f} s")
        srcs = sc.sources(); arrays = s3.archive_auto(res, run, srcs); nb = arrays["coef"].shape[4]
        expected = s3.expected_schema_auto(N, len(c["windows"]), nb, int(arrays["crossing_times"].size)); expected["raw_sources"] = {"shape": [len(srcs), 1], "dtype": "float64"}
        extra = dict(u_applied=np.asarray(u, float), p_reference=np.asarray(p, float), fc_init=run["fc_init"], fc_final=run["fc_final"], c_last=run["c_last"],
                     bandpow=sp["bandpow"], xpow=sp["xpow"], env_bandpow=sp["env_bandpow"], env_coef=sp["env_coef"], env_power=sp["env_power"], env_mean=sp["env_mean"])
        for kk, vv in extra.items():
            arrays[kk] = vv; expected[kk] = {"shape": list(vv.shape), "dtype": str(vv.dtype)}
        ident = dict(case=cid, release=c["release"], block=f"fit_{BLOCK}", x0_sha=c["x0_sha"], chart_sha=c.get("chart_sha"), setting=None, variant=c.get("variant"), W_sha=c.get("W_sha"))
        meta = dict(case=c, pins=p0, threads=threads, raw_sources=srcs, carrier_reasons=res["carrier_reason_text"], bold_reasons=res["bold_reason"], mu_eff=res["mu_eff"], isolation=iso,
                    spectra=dict(bandpow="(window, signal, band, node): Hann-periodogram power of the 0.5-ms signals rate r_f, local 270 r_f + u, incoming C_f (identically zero), drive X = 270 r_f + u over [0, 0.01), [0.01, 0.1), [0.1, 1), [1, 5) Hz",
                                 xpow="as in r1_q2 (pairs involving the zero incoming signal are zero)", envelope="as in r1_q2"))
        emeta = dict(case=c, pins=p0); st = dict(alloc=0); base, rec = s3.save_record(OUT, cid, arrays, expected, ident, meta, emeta, srcs, st)
        scratch_bytes = sc.bytes(); sig_checks = export_signals_iso(os.path.join(OUT, "signals", cid), c, S["net"], u, sc, arrays, t05, gidx, ex_masks, exn, sp["env_slow_0p1s"]); log("signals exported")
        rs.retire(base, ident, expected, emeta, scratch_root=os.path.dirname(SCRATCH) if FIXTURE else rc.SCRATCH)
        out = dict(status="ok", id=cid, mode=c["input_mode"], run_s=run_s, analysis_s=analysis_s, wall_s=time.time() - t_all, archive_bytes=st["alloc"], scratch_bytes=scratch_bytes, peak_rss_bytes=rs.rss_bytes(),
                   n_steps=run["n_steps"], npz_sha256=rec["npz_sha256"], isolation=iso, bold_unassessed_nodes=int(np.sum(arrays["bold_status"] == 2)), physical_ok_nodes=int(np.sum(arrays["physical_ok"])),
                   carrier_assessed=int(np.sum(arrays["carrier_status"] == 0)), threads=threads, signal_export=sig_checks)
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(),
                   scratch_kept=[pth for pth in getattr(sc, "paths", {}).values() if os.path.exists(pth)] if sc is not None else [])
    with open(res_path, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "traceback"}))
    sys.exit(0 if out["status"] == "ok" else 1)


# ------------------------------------------------------------------ checks -------------------------------------------
def checks_main():
    S = s3.setup(); N = S["net"]["N"]; dt = s3b.DT; out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, checks={})
    S, ch, ics = s3b.setup_auto(q2.BOV_Q2, ICS, S=S); P = S["parent"]; m = P["m"]; modal = (ch["x_star"], ch["p"]); csr = S["net"]["csr"]
    p0 = reference_input(S); pG = rv.inputs_general(P["I"], q2.ALPHA_Q2, q2.BOV_Q2, q2.G_Q2, P["m"], S["net"])["p"]
    # 1. identities: initial states and chart are the T13 native cases'; at alpha = 1 the reference input does not depend on G
    nat = {int(json.load(open(f))["ic"]): json.load(open(f)) for f in glob.glob(os.path.join(Q2_OUT, "cases", "s3b_q2native_*.json"))}
    out["checks"]["identity_with_T13_native"] = {f"ic{ic}": dict(x0_sha=s3.sha_arr(ics[ic][0]) == nat[ic]["x0_sha"], chart_sha=s3.chart_sha(ch) == nat[ic]["chart_sha"], p_sha=s3.sha_arr(p0) == nat[ic]["p_sha"]) for ic in ICS}
    out["checks"]["identity_with_T13_native"]["p_G0_equals_p_Gstar_bitwise"] = bool(np.array_equal(p0, pG))
    # 2. the A-mean input: archive hash, meaning (norm interval = union of the two equal windows), Kaiti's quoted ranges
    inp = {}
    for ic in ICS:
        na = native_archive(ic); dm = na["delivered_mean"]; inc = dm[2] - p0
        sig = np.load(os.path.join(Q2_OUT, "signals", native_id(ic), "slow_0p1s.npz")); tt = sig["t_s"]; sel = (tt > q2.NORM_Q2[0]) & (tt <= q2.NORM_Q2[1])
        cmean_export = sig["delivered_c_filtered"][:, sel].mean(1)
        inp[f"ic{ic}"] = dict(archive=na["path"], npz_sha256=na["sha"], hash_matches_result=True,
                              norm_mean_equals_window_average_max_rel=float(np.max(np.abs(0.5 * (dm[0] + dm[1]) - dm[2]) / np.abs(dm[2]))),
                              incoming_mean_vs_0p1s_export_max_abs=float(np.max(np.abs(cmean_export - inc))),
                              incoming_mean_min=float(inc.min()), incoming_mean_max=float(inc.max()), incoming_mean_median=float(np.median(inc)),
                              window_total_input_abs_diff_median=float(np.median(np.abs(dm[1] - dm[0]))), u_mean_min=float(dm[2].min()), u_mean_max=float(dm[2].max()))
    inp["p_min"] = float(p0.min()); inp["p_max"] = float(p0.max())
    inp["pass_"] = bool(all(v["norm_mean_equals_window_average_max_rel"] < 1e-12 and v["incoming_mean_vs_0p1s_export_max_abs"] < 0.05 for k, v in inp.items() if k.startswith("ic")))
    out["checks"]["mean_input_definition"] = inp
    # 3. zero dynamic coupling: the q2 kernel at G = 0 equals the production kernel at G = 0 bitwise; the delivered signal is zero;
    #    perturbing one parcel's initial state leaves every other parcel's trajectory bitwise unchanged
    x0 = ics[1401][0]; T = 2.0; wins = ((0.5, 1.5),)
    o_ref = rc.run_native(x0, p0, 0.0, m, dt, T, csr, modal, windows=wins, store_raw=True, chunk=rc.steps(1.0, dt))
    o_iso = q2.run_native_q2(x0, q2.q_init(x0, m, 0), p0, 0.0, m, dt, T, csr, "native", modal, windows=wins, chunk=rc.steps(1.0, dt))
    same = {k: bool(np.array_equal(o_ref["mem"][k], o_iso["mem"][k])) for k in ("r", "zp", "raw")}; same["final"] = bool(np.array_equal(o_ref["final"], o_iso["final"]))
    xp = x0.copy(); xp[0] = xp[0] * (1 + 1e-6); o_p = q2.run_native_q2(xp, q2.q_init(xp, m, 0), p0, 0.0, m, dt, T, csr, "native", modal, windows=wins, chunk=rc.steps(1.0, dt))
    others = np.arange(1, N)
    iso = dict(q2_equals_production_kernel_G0=same, stored_c_max_abs=float(np.max(np.abs(o_iso["mem"]["c"]))), c_last_max_abs=float(np.max(np.abs(o_iso["c_last"]))),
               others_unchanged_after_perturbing_node0=bool(np.array_equal(o_p["mem"]["raw"][others], o_iso["mem"]["raw"][others]) and np.array_equal(o_p["final"][others], o_iso["final"][others])),
               node0_changed=bool(not np.array_equal(o_p["final"][0], o_iso["final"][0])))
    iso["pass_"] = bool(all(same.values()) and iso["stored_c_max_abs"] == 0.0 and iso["c_last_max_abs"] == 0.0 and iso["others_unchanged_after_perturbing_node0"] and iso["node0_changed"])
    out["checks"]["zero_dynamic_coupling_2s"] = iso
    # 4. the A-mean input is what the field receives: the delivered accumulator equals u exactly in mean with zero rms; the run differs from A-reference
    u1 = native_archive(1401)["delivered_mean"][2]; o_m = q2.run_native_q2(x0, q2.q_init(x0, m, 0), u1, 0.0, m, dt, T, csr, "native", modal, windows=wins, chunk=rc.steps(1.0, dt))
    ds = s3.delivered_stats(o_m["acc"], list(wins), dt); ds0 = s3.delivered_stats(o_iso["acc"], list(wins), dt)
    out["checks"]["applied_input_reaches_field_2s"] = dict(mean_max_rel_err=float(np.max(np.abs(ds["mean"][0] - u1) / np.abs(u1))), rms_max=float(np.max(ds["rms"])),
                                                           ref_mean_max_rel_err=float(np.max(np.abs(ds0["mean"][0] - p0) / np.abs(p0))), differs_from_reference=bool(not np.array_equal(o_m["final"], o_iso["final"])),
                                                           pass_=bool(np.max(np.abs(ds["mean"][0] - u1) / np.abs(u1)) < 1e-12 and np.max(np.abs(ds0["mean"][0] - p0) / np.abs(p0)) < 1e-12 and not np.array_equal(o_m["final"], o_iso["final"])))
    # 5. observation: the analysis drive is X = 270 r_f + u (the stored C is zero); recomputed from the 2-s record
    X = rc.M_LOCAL * o_m["mem"]["r"] + u1[:, None] + o_m["mem"]["c"]; Xd = rc.M_LOCAL * o_m["mem"]["r"] + u1[:, None]
    out["checks"]["observation_drive"] = dict(equal_bitwise=bool(np.array_equal(X, Xd)), pass_=bool(np.array_equal(X, Xd)))
    def ok(v):
        return v.get("pass", v.get("pass_", all(x for x in v.values() if isinstance(x, bool)) and all(ok(x) for x in v.values() if isinstance(x, dict))))
    out["pass_all"] = bool(all(ok(v) for v in out["checks"].values()))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "checks.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(out["checks"], indent=1, default=float)); print("pass_all", out["pass_all"])
    return out


# ------------------------------------------------------------------ plan, fixture, run ------------------------------
def plan_main():
    S = s3.setup(); S, ch, ics = s3b.setup_auto(q2.BOV_Q2, ICS, S=S); p = reference_input(S); os.makedirs(os.path.join(OUT, "inputs"), exist_ok=True); files = {}
    for ic in ICS:
        for mode in MODES:
            u = p if mode == "ref" else native_archive(ic)["delivered_mean"][2]; path = input_path(ic, mode)
            if os.path.exists(path):
                if not np.array_equal(np.load(path), u):
                    raise RuntimeError(f"existing input file differs: {path}")
            else:
                np.save(path, u)
            files[os.path.relpath(path, rc.ROOT)] = dict(array_sha=s3.sha_arr(u), file_sha256=rc.sha(path), min=float(u.min()), max=float(u.max()))
    cases, S, ch, ics = iso_cases(S)
    man = dict(spec=SPEC, spec_note=SPEC_NOTE, task="Q2 test A", release=None, operating_point=dict(alpha=q2.ALPHA_Q2, beta_over_H=q2.BOV_Q2, G_dynamic=G_DYN, G_reference=q2.G_Q2, ics=list(ICS), T=q2.T_Q2,
               windows=[list(w) for w in q2.WIN_Q2], norm=list(q2.NORM_Q2), dt=s3b.DT, noise=None, delay=None), modes=MODE_DESC, inputs=files, workers=WORKERS, hours_ceiling=HOURS_CEILING,
               rss_ceiling_gb=RSS_CEILING_GB, record_s_estimate=RECORD_S_EST,
               cases=[dict(id=c["id"], mode=c["input_mode"], ic=c["ic"], x0_sha=c["x0_sha"], chart_sha=c["chart_sha"], p_sha=c["p_sha"], u_applied_sha=c["u_applied_sha"], native=c["native_comparator"]) for c in cases])
    with open(os.path.join(OUT, "queue.json"), "w") as fh:
        json.dump(dict(manifest=man, queue=cases), fh, indent=1, default=str)
    verify_queue(cases); print(json.dumps(man["cases"], indent=1)); print("queue verified against rebuilt cases"); return cases


def verify_queue(cases):
    fresh, S, ch, ics = iso_cases(); keys = ("id", "x0_sha", "chart_sha", "p_sha", "W_sha", "G", "G_dynamic", "alpha", "beta_over_H", "beta", "ic", "T", "windows", "norm", "dt", "variant", "input_mode", "u_applied_sha", "native_comparator", "filter")
    if [(c["input_mode"], int(c["ic"])) for c in cases] != [(md, ic) for ic in ICS for md in MODES]:
        raise RuntimeError("queue is not the specified four cases")
    for c, f in zip(cases, fresh):
        for k in keys:
            if json.dumps(c.get(k), sort_keys=True, default=str) != json.dumps(f.get(k), sort_keys=True, default=str):
                raise RuntimeError(f"queue case {c['id']} differs from the rebuilt case in {k}")
        load_input(c)
    return True


def fixture_main():
    """One short A-mean record (IC 1401, 60 s, windows [10, 35) and [35, 60)) through the full worker path into the scratch fixture folder."""
    root = os.path.join(rc.SCRATCH, "fixture_q2iso"); os.makedirs(root, exist_ok=True)
    cases, S, ch, ics = iso_cases(); c = dict([cc for cc in cases if cc["input_mode"] == "mean" and cc["ic"] == 1401][0])
    c.update(id=c["id"] + "_fixture60s", T=60.0, windows=[[10.0, 35.0], [35.0, 60.0]], norm=[10.0, 60.0]); cp = os.path.join(root, "case.json")
    with open(cp, "w") as fh:
        json.dump(c, fh, indent=1, default=str)
    env = dict(os.environ, Q2ISO_FIXTURE=root, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1")
    t0 = time.time(); pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record", cp], cwd=HERE, env=env); rss = 0.0
    while pr.poll() is None:
        time.sleep(1); r = q2._rss_gb(pr.pid); rss = max(rss, r) if np.isfinite(r) else rss
    res = json.load(open(os.path.join(root, "results", c["id"] + ".json"))); wall = time.time() - t0
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), case=c["id"], T_s=c["T"], status=res["status"], error=res.get("error"), wall_s=wall, run_s=res.get("run_s"), analysis_s=res.get("analysis_s"),
               rss_monitor_max_gb=rss, peak_rss_bytes=res.get("peak_rss_bytes"), isolation=res.get("isolation"), signal_export=res.get("signal_export"), bold_unassessed_nodes=res.get("bold_unassessed_nodes"),
               carrier_assessed=res.get("carrier_assessed"), physical_ok_nodes=res.get("physical_ok_nodes"))
    if res["status"] == "ok":
        z = np.load(os.path.join(root, "records", c["id"] + ".npz")); u = np.load(os.path.join(rc.ROOT, c["u_applied_file"]))
        out["archive"] = dict(u_applied_equals_input=bool(np.array_equal(z["u_applied"], u)), delivered_mean_norm_max_rel_err=float(np.max(np.abs(z["delivered_mean"][2] - u) / np.abs(u))),
                              delivered_rms_norm_max=float(np.max(z["delivered_rms"][2])), incoming_bandpow_max=float(np.max(np.abs(z["bandpow"][:, 2]))),
                              rate_slow_power_median=[float(np.median(z["bandpow"][w, 0, 1])) for w in range(2)])
    # forecast from T13 (same step, length, scratch layout; no counterfactual pass)
    led = [e for e in json.load(open(os.path.join(Q2_OUT, "ledger.json")))["rows"] if e.get("kind") == "job_done" and "native" in e["job"]]
    out["forecast"] = dict(basis="T13 native records (same kernel, step, duration and scratch); test A skips the counterfactual and common-normalization passes",
                           T13_native_wall_s=[e["wall_s"] for e in led], T13_native_run_s=[e["run_s"] for e in led], T13_native_analysis_s=[e["analysis_s"] for e in led], T13_peak_rss_gb=max(e["rss_monitor_max_gb"] for e in led),
                           fixture_run_s_per_sim_s=(res.get("run_s") or float("nan")) / c["T"], record_wall_s_upper=max(e["wall_s"] for e in led), block_wall_s_upper=4 * max(e["wall_s"] for e in led))
    with open(os.path.join(OUT, "fixture.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


def run_main(release_commit):
    cases = json.load(open(os.path.join(OUT, "queue.json")))["queue"]; ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time(); t_end = t_open + HOURS_CEILING * 3600.0
    if not json.load(open(os.path.join(OUT, "checks.json"))).get("pass_all"):
        raise RuntimeError("checks did not pass")
    verify_queue(cases); pins = s3b.pins(); pins["manuscript/code/ping/r1_q2iso.py"] = rc.sha(os.path.abspath(__file__)); pins["manuscript/code/ping/r1_q2.py"] = rc.sha(os.path.join(HERE, "r1_q2.py"))
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", spec=SPEC, release_commit=release_commit, t0=t_open, t_end=t_end, hours=HOURS_CEILING, workers=WORKERS, rss_ceiling_gb=RSS_CEILING_GB,
               git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), pins=pins, checks_sha=rc.sha(os.path.join(OUT, "checks.json")), queue_sha=rc.sha(os.path.join(OUT, "queue.json")),
               queue_verified=True, free_gb=s3b.free_gb())
    os.makedirs(os.path.join(OUT, "cases"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1"); env.pop("Q2ISO_FIXTURE", None)
    done = {}
    for c in cases:
        cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if os.path.exists(cp):
            if json.dumps(json.load(open(cp)), sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(c, default=str)), sort_keys=True):
                raise RuntimeError(f"existing case file differs from the queue: {cp}")
        else:
            with open(cp, "w") as fh:
                json.dump(c, fh, indent=1, default=str)
        rp = os.path.join(OUT, "results", c["id"] + ".json")
        if os.path.exists(os.path.join(OUT, "records", c["id"] + ".npz")) and os.path.exists(rp) and json.load(open(rp)).get("status") == "ok":
            ledger.add(kind="job_skipped", job=c["id"], note="archive present"); continue
        if time.time() + RECORD_S_EST > t_end:
            ledger.add(kind="job_skipped", job=c["id"], reason="deadline"); continue
        if s3b.free_gb() < s3b.MIN_FREE_GB:
            ledger.add(kind="job_skipped", job=c["id"], reason="disk"); continue
        logf = open(os.path.join(OUT, "logs", c["id"] + ".log"), "w"); t0 = time.time()
        pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record", cp], cwd=HERE, env=env, stdout=logf, stderr=subprocess.STDOUT)
        ledger.add(kind="job_start", job=c["id"], pid=pr.pid, t0=t0, free_gb=s3b.free_gb()); rss_max = 0.0; breach = None
        while pr.poll() is None:
            time.sleep(5); r = q2._rss_gb(pr.pid); rss_max = max(rss_max, r) if np.isfinite(r) else rss_max
            if np.isfinite(r) and r > RSS_CEILING_GB:
                breach = f"rss {r:.1f} GB above the {RSS_CEILING_GB} GB ceiling"
            elif time.time() > t_end:
                breach = "deadline reached during the record"
            if breach:
                pr.terminate()
                try:
                    pr.wait(60)
                except subprocess.TimeoutExpired:
                    pr.kill(); pr.wait()
                break
        rcode = pr.returncode; logf.close(); wall = time.time() - t0
        res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"no result file, exit code {rcode}")
        if breach:
            res = dict(res, status="failed", error=breach, scratch_kept=sorted(glob.glob(os.path.join(SCRATCH, c["id"] + "_*.dat"))))
        ok = res.get("status") == "ok"
        ledger.add(kind="job_done" if ok else "job_failed", job=c["id"], wall_s=wall, exit_code=rcode, run_s=res.get("run_s"), analysis_s=res.get("analysis_s"), rss_monitor_max_gb=rss_max,
                   output_bytes=res.get("archive_bytes", 0), scratch_bytes=res.get("scratch_bytes"), error=res.get("error"), scratch_kept=res.get("scratch_kept"), free_gb=s3b.free_gb())
        done[c["id"]] = res
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, n_ok=sum(1 for v in done.values() if v.get("status") == "ok"),
               n_failed=sum(1 for v in done.values() if v.get("status") != "ok"))
    print("block done", time.time() - t_open)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        checks_main()
    elif cmd == "plan":
        plan_main()
    elif cmd == "fixture":
        fixture_main()
    elif cmd == "run":
        run_main(sys.argv[2])
    elif cmd == "record":
        record_main(sys.argv[2])
    else:
        raise SystemExit(__doc__)
