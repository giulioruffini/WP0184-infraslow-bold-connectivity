"""PING- noisy isolation (Kaiti's notes/2026-10-22_kaiti_fast_input/ping_minus_selection.md, b0c37e5; decision b2a6df8). Prepared, not
released. The selected block-4 point (mu -4, alpha 1, beta/beta_H +0.5, G 427.933, c 100, seeds 4101/4102) with exact zero dynamic
interparcel coupling, the native initial equilibrium and each region's original noise path (PCG64(seed), the same ordered draws,
dW ~ N(0, dt), w = sigma dW/dt held over all four RK4 stages; the frozen r1_stage3b noisy kernel and segment runner). Two constant
inputs per seed:

    reference   u_i = p_i
    mean        u_i = delivered_mean[2]_i of the paired native record (mean of p + G W (r - m) over [100, 2100); excludes the noise)

Observation X_i = 270 r_i + u_i + xi_i, xi the 5-Hz filtered direct noise (native convention). T = 2100 s, windows [100, 1100) and
[1100, 2100), normalization [100, 2100), as the native records (the comparators). Added before retirement: native-cadence component
BOLD, the linear BOLD of the local input (270 r + u)/mu - 1 and of the noise input xi/mu over the full record, with waveform and
band-covariance closure against the archived total.

    ../.venv/bin/python r1_q2isominus.py check
    ../.venv/bin/python r1_q2isominus.py plan
    ../.venv/bin/python r1_q2isominus.py fixture
    ../.venv/bin/python r1_q2isominus.py run <release-commit>
    ../.venv/bin/python r1_q2isominus.py record <case.json>
"""
import glob, json, os, subprocess, sys, tempfile, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import hemodynamics as hd
import r1_core as rc, r1_observe as ro, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_fc_score_saved as fs
import r1_q2 as q2

BLOCK = "q2isominus"; OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_isominus"); SCRATCH = os.path.join(rc.SCRATCH, "fit_q2isominus")
SPEC = "b2a6df8"; SPEC_NOTE = "notes/2026-10-22_kaiti_fast_input/ping_minus_selection.md"
NATIVE_DIR = os.path.join(rc.NOTES, "2026-10-18_klaus_fit", "block4"); SEEDS = (4101, 4102); MODES = ("ref", "mean")
HOURS_CEILING = 1.0; RSS_CEILING_GB = 40.0; RECORD_S_EST = 560.0
FIXTURE = os.environ.get("Q2ISOM_FIXTURE")
if FIXTURE:
    OUT = FIXTURE; SCRATCH = os.path.join(FIXTURE, "scratch")


def native_id(seed):
    return f"s3b_noisy_a1_b0.5_ell0.6_c100_seed{seed}_dt0.25ms"


def native(seed):
    path = os.path.join(NATIVE_DIR, "records", native_id(seed) + ".npz"); side = json.load(open(path[:-4] + ".json"))
    if fs.sha(path) != side["npz_sha256"]:
        raise RuntimeError(f"native archive hash changed: {path}")
    c = json.load(open(os.path.join(NATIVE_DIR, "cases", native_id(seed) + ".json")))
    return dict(path=os.path.relpath(path, rc.ROOT), sha=side["npz_sha256"], case=c, a=np.load(path))


def input_path(seed, mode):
    return os.path.join(rc.NOTES, "2026-10-22_klaus_isominus", "inputs", f"u_{mode}_seed{seed}.npy")


def setting(S, c):
    s = s3b.setup_sub(S, c["alpha"], c["ell"], float(c["beta_over_H"]))
    if s3.sha_arr(s["x"].reshape(S["net"]["N"], 10)) != c["x0_sha"] or s3.sha_arr(s["p"]) != c["p_sha"] or s["npz_sha256"] != c["setting_npz_sha256"]:
        raise RuntimeError("equilibrium or input vector differs from the native case")
    return s


def cases_minus(S=None):
    S = s3.setup() if S is None else S; out = []
    for seed in SEEDS:
        nv = native(seed); nc_ = nv["case"]; s = setting(S, nc_)
        for mode in MODES:
            u = s["p"] if mode == "ref" else np.asarray(nv["a"]["delivered_mean"][2], float)
            c = json.loads(json.dumps(nc_)); c.update(id=nc_["id"].replace("s3b_noisy", f"s3b_q2isominus{mode}"), G=0.0, G_dynamic=0.0, G_reference=nc_["G"], input_mode=mode,
                                                       u_applied_sha=s3.sha_arr(u), u_applied_file=os.path.relpath(input_path(seed, mode), rc.ROOT), release=None, spec=SPEC, spec_note=SPEC_NOTE,
                                                       task="PING- noisy isolation", native_comparator=dict(id=nc_["id"], archive=nv["path"], npz_sha256=nv["sha"],
                                                       source_array="delivered_mean[2]: mean of p + G W (r - m) over [100, 2100); the instantaneous noise is not included"),
                                                       observation="X = 270 r + u + xi (5-Hz filtered direct noise), no network input", variant=f"q2isominus{mode}")
            out.append(c)
    return out, S


def load_input(c):
    u = np.load(os.path.join(rc.ROOT, c["u_applied_file"]))
    if s3.sha_arr(u) != c["u_applied_sha"]:
        raise RuntimeError("applied input differs from the case hash")
    if c["input_mode"] == "mean":
        nv = native(int(c["seed"]))
        if nv["sha"] != c["native_comparator"]["npz_sha256"] or not np.array_equal(np.asarray(nv["a"]["delivered_mean"][2], float), u):
            raise RuntimeError("mean input differs from the pinned native archive")
    return u


def component_bold(sc, c, u, mu, coef_total):
    """Native-cadence linear BOLD of the local input (270 r + u)/mu - 1 and the noise input xi/mu over the full record; returns the
    window band coefficients of each component and the waveform and band-covariance closure against the archived total."""
    R = sc.maps["r"]; Xi = sc.maps["x"]; N = R.shape[0]; wins = [tuple(w) for w in c["windows"]]; nb = coef_total.shape[-1]
    F = np.zeros((2, len(wins), N, nb), complex); wave_err = 0.0
    for i in range(N):
        r = np.asarray(R[i], float); xi = np.asarray(Xi[i], float)
        bl = hd.linear_exact((rc.M_LOCAL * r + u[i]) / mu[i] - 1.0, rc.STORE_R); bn = hd.linear_exact(xi / mu[i], rc.STORE_R)
        bt = hd.linear_exact((rc.M_LOCAL * r + u[i] + xi) / mu[i] - 1.0, rc.STORE_R); wave_err = max(wave_err, float(np.max(np.abs(bl + bn - bt)) / max(np.max(np.abs(bt)), 1e-300)))
        for w, (lo, hi) in enumerate(wins):
            for k, b in enumerate((bl, bn)):
                y05, y1 = ro.windowed_pair(b, lo, hi); bs = s3.band_stats(y05, y1); F[k, w, i, :bs["F"][0].size] = bs["F"][0]
    clos = []
    for w in range(len(wins)):
        Ft = F[0, w] + F[1, w]; A = coef_total[2, w, 0]; Kt = np.real(Ft @ Ft.conj().T); Ka = np.real(A @ A.conj().T)
        clos.append(dict(window=list(wins[w]), cov_rel_frobenius=float(np.linalg.norm(Kt - Ka) / np.linalg.norm(Ka)), coef_max_abs_rel=float(np.max(np.abs(Ft - A)) / np.max(np.abs(A)))))
    return F, dict(waveform_max_rel=wave_err, windows=clos)


def require_component_closure(closure):
    errors = [closure["waveform_max_rel"]]
    for window in closure["windows"]:
        errors.extend((window["cov_rel_frobenius"], window["coef_max_abs_rel"]))
    if not errors or not np.all(np.isfinite(errors)) or max(errors) > 1e-9:
        raise RuntimeError(f"component BOLD closure failed; preserve scratch: {closure}")


def record_main(case_path):
    threads = rs.enforce_threads(); c = json.load(open(case_path)); cid = c["id"]
    os.makedirs(os.path.join(OUT, "results"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True); res_path = os.path.join(OUT, "results", cid + ".json")
    def log(msg):
        with open(os.path.join(OUT, "logs", cid + ".progress"), "a") as fh:
            fh.write(time.strftime("%H:%M:%S ") + msg + "\n")
    t_all = time.time(); sc = None
    try:
        S = s3.setup(); N = S["net"]["N"]; p0 = s3b.pins(); p0["manuscript/code/ping/r1_q2isominus.py"] = rc.sha(os.path.abspath(__file__))
        if s3.sha_arr(S["net"]["W"]) != c["W_sha"] if c.get("W_sha") else False:
            raise RuntimeError("worker network matrix differs from the case")
        if c["G"] != 0.0 or c["G_dynamic"] != 0.0:
            raise RuntimeError("isolation requires exact zero dynamic coupling")
        s = setting(S, c); x0 = s["x"].reshape(N, 10); m = s["m"]; modal = s["modal"]; u = load_input(c)
        sig = c["noise"]["sigma_input"]; gen = rc.noise_stream(c["seed"], N)
        os.makedirs(SCRATCH, exist_ok=True); sc = s3b.FitScratch(SCRATCH, cid, N, c["dt"], c["T"], True)
        t0 = time.time(); run = s3b.run_record_fit(S, c, x0, u, 0.0, m, modal, sc, sig=sig, gen=gen, log=log); sc.flush(); run_s = time.time() - t0; log(f"integration done {run_s:.0f} s")
        dm = s3.delivered_stats(run["acc"], [tuple(w) for w in c["windows"]] + [tuple(c["norm"])], c["dt"])
        iso = dict(input_mean_max_rel_err=float(np.max(np.abs(dm["mean"] - u[None, :]) / np.abs(u)[None, :])), accumulator_rms_max=float(np.max(dm["rms"])),
                   note="the accumulator holds p + G W (r - m) without the noise; at G = 0 it is u; the rms is cancellation in sum(u^2)/n - mean^2 (physical value 0)")
        if iso["input_mean_max_rel_err"] > 1e-9:
            raise RuntimeError(f"isolation check failed: {iso}")
        t0 = time.time(); res = s3b.analyze_record_fit(S, c, sc, run, u, 0.0, m, xi=np.asarray(sc.maps["x"])); log(f"analysis done {time.time() - t0:.0f} s")
        srcs = sc.sources(); arrays = s3.archive_auto(res, run, srcs)
        Fc, clos = component_bold(sc, c, u, np.asarray(arrays["bold_mu"], float), arrays["coef"]); analysis_s = time.time() - t0; log(f"component BOLD done {analysis_s:.0f} s")
        require_component_closure(clos)
        expected = s3.expected_schema_auto(N, len(c["windows"]), arrays["coef"].shape[4], int(arrays["crossing_times"].size)); expected["raw_sources"] = {"shape": [len(srcs), 1], "dtype": "float64"}
        extra = dict(fx_final=np.asarray(run["fx_final"], float), u_applied=np.asarray(u, float), p_reference=np.asarray(s["p"], float), bold_component_coef=Fc)
        for kk, vv in extra.items():
            arrays[kk] = vv; expected[kk] = {"shape": list(vv.shape), "dtype": str(vv.dtype)}
        ident = dict(case=cid, release=c["release"], block=f"fit_{BLOCK}", x0_sha=c["x0_sha"], chart_sha=c.get("chart_sha"), setting=c.get("setting"), variant=c.get("variant"), W_sha=c.get("W_sha"))
        meta = dict(case=c, pins=p0, threads=threads, raw_sources=srcs, carrier_reasons=res["carrier_reason_text"], bold_reasons=res["bold_reason"], mu_eff=res["mu_eff"], isolation=iso, component_bold_closure=clos,
                    bold_component_coef="(component, window, node, bin): production primary-band coefficients of the linear BOLD of component 0 (270 r + u)/mu - 1 and component 1 xi/mu, full-record zero-state integration at 0.5 ms; they sum to coef[2, w, 0]")
        emeta = dict(case=c, pins=p0); st = dict(alloc=0); base, rec = s3.save_record(OUT, cid, arrays, expected, ident, meta, emeta, srcs, st)
        scratch_bytes = sc.bytes(); rs.retire(base, ident, expected, emeta, scratch_root=rc.SCRATCH)
        out = dict(status="ok", id=cid, mode=c["input_mode"], seed=c["seed"], run_s=run_s, analysis_s=analysis_s, wall_s=time.time() - t_all, archive_bytes=st["alloc"], scratch_bytes=scratch_bytes,
                   peak_rss_bytes=rs.rss_bytes(), n_steps=run["n_steps"], npz_sha256=rec["npz_sha256"], isolation=iso, component_bold_closure=clos, bold_unassessed_nodes=int(np.sum(arrays["bold_status"] == 2)),
                   physical_ok_nodes=int(np.sum(arrays["physical_ok"])), threads=threads)
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(),
                   scratch_kept=[pth for pth in getattr(sc, "paths", {}).values() if os.path.exists(pth)] if sc is not None else [])
    with open(res_path, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "traceback"}, default=str))
    sys.exit(0 if out["status"] == "ok" else 1)


# ------------------------------------------------------------------ checks -------------------------------------------
def checks_main():
    S = s3.setup(); N = S["net"]["N"]; W = np.asarray(S["net"]["W"], float); dt = s3b.DT; out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, checks={})
    empty = (np.zeros(N + 1, np.int64), np.zeros(0, np.int64), np.zeros(0)); csr = S["net"]["csr"]
    # 1. identities and the mean input: delivered_mean[2] = p + G W (b - m) (b: mean sender rate over the two equal windows), no noise term
    mm = {}
    for seed in SEEDS:
        nv = native(seed); c = nv["case"]; s = setting(S, c); a = nv["a"]; b = np.asarray(a["rate_window"][:, :, 0], float).mean(axis=0)
        rec = s["p"] + c["G"] * (W @ (b - s["m"])); dm = np.asarray(a["delivered_mean"], float)
        mm[f"seed{seed}"] = dict(archive=nv["path"], npz_sha256=nv["sha"], identity_ok=True, m_case=c["m"], m_setting=float(np.asarray(s["m"]).ravel()[0]) if np.ndim(s["m"]) else float(s["m"]),
                                 mean_vs_sender_reconstruction_max_abs=float(np.max(np.abs(dm[2] - rec))), norm_equals_window_average_max_rel=float(np.max(np.abs(0.5 * (dm[0] + dm[1]) - dm[2]) / np.abs(dm[2]))),
                                 incoming_mean_min=float((dm[2] - s["p"]).min()), incoming_mean_max=float((dm[2] - s["p"]).max()), incoming_mean_median=float(np.median(dm[2] - s["p"])))
    mm["pass_"] = bool(all(v["mean_vs_sender_reconstruction_max_abs"] < 1e-9 and v["norm_equals_window_average_max_rel"] < 1e-12 for k, v in mm.items() if k.startswith("seed")))
    out["checks"]["identities_and_mean_input"] = mm
    nv = native(4101); c = nv["case"]; s = setting(S, c); x0 = s["x"].reshape(N, 10); m = s["m"]; modal = s["modal"]; sig = c["noise"]["sigma_input"]; p = s["p"]; T = 2.0; wins = ((0.5, 1.5),)
    run = lambda par, G, net, seed=4101, chunk=rc.steps(1.0, dt), xs=x0: s3b.run_native_noisy(xs, par, G, m, dt, T, net, modal, sig, rc.noise_stream(seed, N), None, windows=wins, chunk=chunk)
    # 2. zero coupling: G = 0 with the full CSR equals G = 0 with the empty network bitwise; perturbing parcel 0 leaves the others unchanged
    a0 = run(p, 0.0, empty); a1 = run(p, 0.0, csr)
    same = {k: bool(np.array_equal(a0["mem"][k], a1["mem"][k])) for k in a0["mem"]}; same["final"] = bool(np.array_equal(a0["final"], a1["final"]))
    xp = x0.copy(); xp[0] = xp[0] * (1 + 1e-6); ap = run(p, 0.0, empty, xs=xp); oth = np.arange(1, N)
    zc = dict(empty_vs_full_csr_at_G0=same, others_unchanged=bool(np.array_equal(ap["mem"]["raw"][oth], a0["mem"]["raw"][oth]) and np.array_equal(ap["final"][oth], a0["final"][oth])), node0_changed=bool(not np.array_equal(ap["final"][0], a0["final"][0])))
    zc["pass_"] = bool(all(same.values()) and zc["others_unchanged"] and zc["node0_changed"]); out["checks"]["zero_coupling_2s"] = zc
    # 3. noise path: chunking-invariant bitwise; identical across the reference and mean arms (the filtered noise observation does not depend on the state); same in the coupled native kernel
    b1 = run(p, 0.0, empty, chunk=rc.steps(0.5, dt)); um = np.asarray(nv["a"]["delivered_mean"][2], float); bm = run(um, 0.0, empty); bn = run(p, c["G"], csr)
    npth = dict(chunking_bitwise=bool(np.array_equal(b1["final"], a0["final"]) and np.array_equal(b1["mem"]["x"], a0["mem"]["x"])), xi_identical_ref_vs_mean=bool(np.array_equal(bm["mem"]["x"], a0["mem"]["x"])),
                xi_identical_iso_vs_coupled_native=bool(np.array_equal(bn["mem"]["x"], a0["mem"]["x"])), mean_arm_differs=bool(not np.array_equal(bm["final"], a0["final"])), coupled_differs=bool(not np.array_equal(bn["final"], a0["final"])),
                xi_nonzero=bool(np.max(np.abs(a0["mem"]["x"])) > 0))
    npth["pass_"] = all(npth.values()); out["checks"]["noise_path"] = npth
    # 4. observation closure and isolation witnesses on the 2-s run: X = 270 r + u + xi (ro.drive at G = 0 adds an exact zero)
    X = ro.drive(bm["mem"]["r"], um, W, 0.0, m, xi=bm["mem"]["x"]); Xd = rc.M_LOCAL * bm["mem"]["r"] + um[:, None] + bm["mem"]["x"]
    ds = s3.delivered_stats(bm["acc"], list(wins), dt)
    out["checks"]["observation_and_input"] = dict(drive_equals_270r_u_xi_bitwise=bool(np.array_equal(X, Xd)), accumulator_mean_max_rel_err=float(np.max(np.abs(ds["mean"][0] - um) / np.abs(um))),
                                                   pass_=bool(np.array_equal(X, Xd) and np.max(np.abs(ds["mean"][0] - um) / np.abs(um)) < 1e-12))
    # 5. component BOLD linearity on the 2-s run (waveform closure)
    mu = Xd.mean(1); r = bm["mem"]["r"]; xi = bm["mem"]["x"]; e = 0.0
    for i in range(N):
        bl = hd.linear_exact((rc.M_LOCAL * r[i] + um[i]) / mu[i] - 1.0, rc.STORE_R); bnn = hd.linear_exact(xi[i] / mu[i], rc.STORE_R); bt = hd.linear_exact(Xd[i] / mu[i] - 1.0, rc.STORE_R)
        e = max(e, float(np.max(np.abs(bl + bnn - bt)) / max(np.max(np.abs(bt)), 1e-300)))
    out["checks"]["component_bold_waveform_closure"] = dict(max_rel=e, pass_=bool(e < 1e-9))
    cases, _ = cases_minus(S)
    out["checks"]["cases"] = dict(ids=[cc["id"] for cc in cases], pass_=bool(len(cases) == 4 and all(cc["G"] == 0.0 for cc in cases)))
    out["pass_all"] = bool(all(v.get("pass_", False) for v in out["checks"].values()))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "checks.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(out["checks"], indent=1, default=float)[:5000]); print("pass_all", out["pass_all"])


def plan_main():
    S = s3.setup(); os.makedirs(os.path.join(OUT, "inputs"), exist_ok=True); files = {}
    for seed in SEEDS:
        nv = native(seed); s = setting(S, nv["case"])
        for mode in MODES:
            u = s["p"] if mode == "ref" else np.asarray(nv["a"]["delivered_mean"][2], float); pth = input_path(seed, mode)
            if os.path.exists(pth):
                if not np.array_equal(np.load(pth), u):
                    raise RuntimeError(f"existing input differs: {pth}")
            else:
                np.save(pth, u)
            files[os.path.relpath(pth, rc.ROOT)] = dict(array_sha=s3.sha_arr(u), file_sha256=rc.sha(pth))
    cases, _ = cases_minus(S)
    man = dict(spec=SPEC, note=SPEC_NOTE, task="PING- noisy isolation", release=None, inputs=files, workers=1, hours_ceiling=HOURS_CEILING, rss_ceiling_gb=RSS_CEILING_GB, record_s_estimate=RECORD_S_EST,
               cases=[dict(id=c["id"], mode=c["input_mode"], seed=c["seed"], u_applied_sha=c["u_applied_sha"], native=c["native_comparator"]) for c in cases])
    with open(os.path.join(OUT, "queue.json"), "w") as fh:
        json.dump(dict(manifest=man, queue=cases), fh, indent=1, default=str)
    verify_queue(cases); print(json.dumps(man["cases"], indent=1)); print("queue verified")


def verify_queue(cases):
    fresh, _ = cases_minus()
    if len(cases) != 4 or any(json.dumps(a, sort_keys=True, default=str) != json.dumps(b, sort_keys=True, default=str) for a, b in zip(cases, fresh)):
        raise RuntimeError("queue differs from the rebuilt four cases")
    for c in cases:
        load_input(c)
    return True


def fixture_main():
    """One short mean-input record (seed 4101, 60 s, windows [10, 35) and [35, 60)) through the full worker path, outside the project."""
    root = tempfile.mkdtemp(prefix="fixture_q2isominus_", dir=rc.SCRATCH)
    cases, _ = cases_minus(); c = dict([cc for cc in cases if cc["input_mode"] == "mean" and cc["seed"] == 4101][0])
    c.update(id=c["id"] + "_fixture60s", T=60.0, windows=[[10.0, 35.0], [35.0, 60.0]], norm=[10.0, 60.0]); cp = os.path.join(root, "case.json"); json.dump(c, open(cp, "w"), indent=1, default=str)
    env = dict(os.environ, Q2ISOM_FIXTURE=root, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1")
    t0 = time.time(); pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record", cp], cwd=HERE, env=env); rss = 0.0
    while pr.poll() is None:
        time.sleep(1); r = q2._rss_gb(pr.pid); rss = max(rss, r) if np.isfinite(r) else rss
    res = json.load(open(os.path.join(root, "results", c["id"] + ".json")))
    led = [e for e in json.load(open(os.path.join(NATIVE_DIR, "ledger.json")))["rows"] if e.get("kind") == "job_done" and "noisy_a1_b0.5_ell0.6_c100" in e.get("job", "")]
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), case=c["id"], status=res["status"], error=res.get("error"), wall_s=time.time() - t0, run_s=res.get("run_s"), analysis_s=res.get("analysis_s"),
               rss_monitor_max_gb=rss if rss > 0 else None, worker_peak_rss_gb=res.get("peak_rss_bytes", 0) / 1e9, fixture_root=root,
               isolation=res.get("isolation"), component_bold_closure=res.get("component_bold_closure"), physical_ok_nodes=res.get("physical_ok_nodes"), bold_unassessed_nodes=res.get("bold_unassessed_nodes"),
               forecast=dict(basis="block-4 native records of this point (same kernel, step and length); component BOLD adds three linear BOLD integrations per node", native_wall_s=[e["wall_s"] for e in led],
                             native_run_s=[e["run_s"] for e in led], native_analysis_s=[e["analysis_s"] for e in led], native_peak_rss_gb=[e.get("rss_bytes", 0) / 1e9 for e in led],
                             fixture_analysis_over_native_analysis_per_sim_s=((res.get("analysis_s") or 0) / 60.0) / (np.mean([e["analysis_s"] for e in led]) / 2100.0) if led else None))
    if res.get("traceback"):
        out["traceback"] = res["traceback"][-3000:]
    os.makedirs(os.path.join(rc.NOTES, "2026-10-22_klaus_isominus"), exist_ok=True)
    with open(os.path.join(rc.NOTES, "2026-10-22_klaus_isominus", "fixture.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


def run_main(release_commit):
    cases = json.load(open(os.path.join(OUT, "queue.json")))["queue"]; verify_queue(cases)
    if not json.load(open(os.path.join(OUT, "checks.json"))).get("pass_all"):
        raise RuntimeError("checks did not pass")
    ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time(); t_end = t_open + HOURS_CEILING * 3600.0; pins = s3b.pins(); pins["manuscript/code/ping/r1_q2isominus.py"] = rc.sha(os.path.abspath(__file__))
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=release_commit, spec=SPEC, t0=t_open, t_end=t_end, workers=1, rss_ceiling_gb=RSS_CEILING_GB, pins=pins,
               git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), queue_sha=rc.sha(os.path.join(OUT, "queue.json")), checks_sha=rc.sha(os.path.join(OUT, "checks.json")))
    os.makedirs(os.path.join(OUT, "cases"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1"); env.pop("Q2ISOM_FIXTURE", None); stop = None
    for c in cases:
        c = dict(c, release=release_commit)
        cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if os.path.exists(cp):
            if json.load(open(cp)) != c:
                raise RuntimeError(f"existing case differs from the released queue: {cp}")
        else:
            json.dump(c, open(cp, "w"), indent=1, default=str)
        if stop or time.time() + RECORD_S_EST > t_end or s3b.free_gb() < s3b.MIN_FREE_GB:
            ledger.add(kind="job_skipped", job=c["id"], reason=stop or "deadline or disk"); continue
        logf = open(os.path.join(OUT, "logs", c["id"] + ".log"), "w"); t0 = time.time()
        pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record", cp], cwd=HERE, env=env, stdout=logf, stderr=subprocess.STDOUT)
        ledger.add(kind="job_start", job=c["id"], pid=pr.pid, t0=t0); rss_max = 0.0; breach = None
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
        logf.close(); wall = time.time() - t0; rp = os.path.join(OUT, "results", c["id"] + ".json")
        res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"no result file, exit code {pr.returncode}")
        if breach:
            res = dict(res, status="failed", error=breach, scratch_kept=sorted(glob.glob(os.path.join(SCRATCH, c["id"] + "_*.dat"))))
        ok = res.get("status") == "ok"
        ledger.add(kind="job_done" if ok else "job_failed", job=c["id"], wall_s=wall, run_s=res.get("run_s"), analysis_s=res.get("analysis_s"), rss_monitor_max_gb=rss_max, error=res.get("error"))
        if not ok:
            stop = f"stopped after the failure of {c['id']}"; ledger.add(kind="submissions_stopped", reason=stop)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, stopped=stop)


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
