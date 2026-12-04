"""TN0486 R1 Stage 0: changed-code preflight, resource measurement and complete-queue forecast.

Release 37d2cc7 (R1_release.md). Every check's fixture, scale and tolerance is fixed below and committed before the
single first execution; failures are recorded, never silently rerun. Integration used here is bounded by the Stage 0
allowance (82-node native <= 20 simulated s, 82-node linear <= 20 s, isolated <= 100 s) and is tallied in the output.

    OMP_NUM_THREADS=1 ../.venv/bin/python r1_preflight.py        # writes notes/2026-10-17_klaus_R1/stage0/
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, platform, shutil, sys, tempfile, time
import numpy as np
import scipy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nodes, normal_form as nf, network_fields as nfd, noise_compare as nc, network_compare as nk  # noqa: E402
import network82_calib as cal, hemodynamics as hd  # noqa: E402
import r1_core as rc, r1_observe as ro, r1_store as rs, r1_queue as rq  # noqa: E402

OUT = os.path.join(rc.OUT, "stage0")
TOL = dict(state_rel=1e-10, state_abs_degenerate=1e-14, identity_rel=1e-10, exact=0.0, recurrence_rel=1e-9,
           filter_rel=1e-12, transfer_rel=1e-9, disc_cont_power_rel=0.01, disc_cont_fc_abs=1e-3, accumulator_rel=1e-12)
ALLOW = dict(native_82_s=20.0, linear_82_s=20.0, isolated_s=100.0)
CAPS = dict(processing_s=21600.0, elapsed_s=14400.0, summary_reserve_s=1800.0, rss_bytes=36e9, output_bytes=8e9, scratch_bytes=24e9)
SIM = dict(native_82_s=0.0, linear_82_s=0.0, isolated_s=0.0)
LEDGER = []

SOURCE_FILES = ["r1_core.py", "r1_observe.py", "r1_store.py", "r1_queue.py", "r1_preflight.py", "nodes.py", "normal_form.py",
                "network_fields.py", "network82.py", "network82_overnight.py", "network82_het.py", "network_compare.py",
                "noise_compare.py", "sampler_nb.py", "network_full.py", "network82_auto.py", "hemodynamics.py", "network82_calib.py",
                "receptor_crosswalk_scale033.csv"]


def pins():
    p = {f"manuscript/code/ping/{f}": rc.sha(os.path.join(HERE, f)) for f in SOURCE_FILES}
    for path in (rc.RELEASE_MD, rc.RELEASE_JSON, rc.SPEC, rc.ATLAS, cal.ov.PET, cal.ov.LABELS,
                 os.path.join(HERE, "..", "data", "sc_enigma82", "strucMatrix_with_sctx.csv")):
        p[os.path.relpath(path, rc.ROOT)] = rc.sha(path)
    return p


def check(cid, value, tol, formula, kind="max", **extra):
    fin = bool(np.isfinite(value))
    ok = bool(fin and (value <= tol if kind == "max" else value >= tol))
    LEDGER.append(dict(id=cid, formula=formula, value=float(value) if fin else None, tolerance=tol, comparison=kind, passed=ok, **extra))
    return ok


def charge(kind, seconds):
    SIM[kind] += seconds
    if SIM[kind] > ALLOW[kind] + 1e-9:
        raise RuntimeError(f"Stage 0 {kind} allowance exceeded: {SIM[kind]}")


# ------------------------------------------------------------------ fixtures ---------------------
def fixture():
    """Representative heterogeneous network at mu = +4: alpha = 1, beta/beta_H = 0.5, ell = 0.01; m = the isolated
    equilibrium rate as a PREFLIGHT PLACEHOLDER (the measured cycle mean comes from Stage 1). Initial state: continued
    local equilibria at I_init,i plus 2 Re(q z), |z| = 0.5 R (accelerated Hopf c1), phases from PCG64(4001)."""
    net = rc.network(); lad = rc.ladder(); hc = rc.hopf_coefficients()
    I_mu = lad[4.0]; lp = rc.local_point(I_mu, hc["x_H"])
    G = 0.01 / lp["h0"]
    inp = rc.inputs(I_mu, 1, 0.5, G, lp["r"], net)
    rng = np.random.Generator(np.random.PCG64(4001)); ph = rng.uniform(0, 2 * np.pi, net["N"])
    X0 = np.empty((net["N"], 10)); x0 = np.empty((net["N"], 10)); pc = np.empty((net["N"], 10), complex)
    R = np.sqrt(4.0 / -hc["c1"].real)
    for i in range(net["N"]):
        li = rc.local_point(inp["I_init"][i], lp["x"])
        z = 0.5 * R * np.exp(1j * ph[i])
        X0[i] = li["x"] + 2 * np.real(li["q"] * z); x0[i] = li["x"]; pc[i] = li["p"]
    return dict(net=net, lad=lad, hc=hc, I_mu=I_mu, lp=lp, G=G, inp=inp, X0=X0, modal=(x0, pc), m=lp["r"])


def component_scales(X_ref, X_init):
    return np.max(np.abs(X_ref), axis=0) + np.max(np.abs(X_ref - X_init), axis=0)


def state_check(cid, X, X_ref, X_init, formula):
    sc = component_scales(X_ref, X_init); err = np.max(np.abs(X - X_ref), axis=0)
    deg = sc == 0
    rel = np.where(deg, 0.0, err / np.where(deg, 1.0, sc))
    ok_abs = bool(np.all(err[deg] <= TOL["state_abs_degenerate"]))
    return check(cid, float(rel.max()) if ok_abs else np.inf, TOL["state_rel"], formula,
                 componentwise_abs=err.tolist(), component_scale=sc.tolist())


# ------------------------------------------------------------------ native checks ----------------
def native_checks(fx):
    net, G, p, m = fx["net"], fx["G"], fx["inp"]["p"], fx["m"]
    dt = 2.5e-4; nst = 20
    # N1: kernel vs independent NumPy RK4 (explicit k, dense W, coupling at every stage)
    steps = rc.steps(0.005, dt)
    o = rc.run_native(fx["X0"], p, G, m, dt, 0.005, net["csr"], fx["modal"], store_raw=True)
    charge("native_82_s", 0.005)
    ref = rc.numpy_rk4_reference(fx["X0"], p, G, m, net["W"], dt, steps)
    charge("native_82_s", 0.005)
    state_check("N1_kernel_vs_numpy_rk4", o["final"], ref, fx["X0"], f"{steps} RK4 steps at 0.25 ms, mu=+4, alpha=1, beta=0.5 beta_H, ell=0.01")
    # N1b: k enters the field: k=1 kernel differs from k
    o1 = rc.run_native(fx["X0"], p, G, m, dt, 0.005, net["csr"], fx["modal"], store_raw=False, k=1.0)
    charge("native_82_s", 0.005)
    ref1 = rc.numpy_rk4_reference(fx["X0"], p, G, m, net["W"], dt, steps, k=1.0)
    charge("native_82_s", 0.005)
    state_check("N2_k1_kernel_vs_numpy_rk4", o1["final"], ref1, fx["X0"], "k = 1 reproduction against NumPy RK4")
    # N2b: k = 1 equals the audited calibration kernel (ts = 1) exactly
    X = fx["X0"].copy(); N = net["N"]; rp, ci, wv = net["csr"]; x0, pc = fx["modal"]
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt); fst = np.array([nc.filter_init(coef, nk._sender(1, X[i])) for i in range(N)])
    br = np.empty((N, 10)); bz = np.empty((N, 5), complex)
    st, *_ = cal.rk4_ping_chunk(X, np.asarray(p, float), 1.0, dt, steps, 0, rp, ci, wv, G, np.full(N, m), rc.PORT, rc.B_GAIN, x0,
                                pc.real.copy(), pc.imag.copy(), coef, fst, 2, 4, br, bz, 0, steps, np.zeros(N), np.full(N, np.inf),
                                np.full(N, -np.inf), np.zeros(N, np.int64), 5.0, np.zeros(N, np.int64))
    charge("native_82_s", 0.005)
    state_check("N2b_k1_equals_audited_calibration_kernel", o1["final"], X, fx["X0"],
                "r1 native_chunk(k = 1) against the audited calibration kernel rk4_ping_chunk(ts = 1), 20 steps")
    # N3: chunk invariance
    oa = rc.run_native(fx["X0"], p, G, m, dt, 0.05, net["csr"], fx["modal"], store_raw=True, chunk=40, windows=[(0.01, 0.03)])
    ob = rc.run_native(fx["X0"], p, G, m, dt, 0.05, net["csr"], fx["modal"], store_raw=True, chunk=400, windows=[(0.01, 0.03)])
    charge("native_82_s", 0.1)
    d = max(float(np.max(np.abs(oa["mem"][k] - ob["mem"][k]))) for k in ("r", "zp", "raw"))
    d = max(d, float(np.max(np.abs(oa["final"] - ob["final"]))), max(float(np.max(np.abs(oa["acc"][k] - ob["acc"][k]))) for k in ("usum", "usq", "umin", "umax")))
    check("N3_chunk_invariance", d, TOL["exact"], "chunk 40 vs 400 steps: rates, modal, raw, final state, input accumulators")
    # N4: exact sample grids and window step counts
    g_ok = oa["counts"] == dict(r=100, zp=50, raw=200) and oa["mem"]["r"].shape == (N, 100) and float(oa["window_steps"][0]) == 80.0
    check("N4_sample_grids", 0.0 if g_ok else 1.0, TOL["exact"], "0.05 s at 0.25 ms: 100 rate (0.5 ms), 50 modal (1 ms), 200 raw; window [0.01,0.03) = 80 steps")
    # N5: physical observation without k: stored raw rate = sigmoid of the final state; filtered rate = biquad of raw from init
    rraw = np.array([nodes.nmm1_rate_P2(oa["final"][i]) for i in range(N)])
    check("N5a_raw_rate_physical", float(np.max(np.abs(oa["mem"]["raw"][:, -1] - rraw)) / np.max(np.abs(rraw))), TOL["identity_rel"],
          "last stored raw P2 rate equals nodes.nmm1_rate_P2(final state) (no factor k)")
    co = oa["filter_coef"]; refl = np.empty_like(oa["mem"]["r"])
    for i in range(N):
        s = nc.filter_init(co, oa["filter_init"][i]).copy(); y = []
        for u in oa["mem"]["raw"][i]:
            yy = co[0] * u + s[0]; s[0] = co[1] * u - co[3] * yy + s[1]; s[1] = co[2] * u - co[4] * yy; y.append(yy)
        refl[i] = np.array(y)[1::2]
    check("N5b_filtered_rate_reconstruction", float(np.max(np.abs(refl - oa["mem"]["r"])) / np.max(np.abs(oa["mem"]["r"]))), TOL["filter_rel"],
          "stored 0.5-ms filtered rate equals the 5-Hz biquad applied to the stored raw rate from the steady-state initialization")
    # N6: raw range counters and delivered-input accumulators
    check("N6a_range_counters", float(max(np.max(np.abs(oa["acc"]["rmin"] - oa["mem"]["raw"].min(1))),
                                          np.max(np.abs(oa["acc"]["rmax"] - oa["mem"]["raw"].max(1))))), TOL["exact"],
          "P2 min/max counters equal the stored raw-rate extrema")
    t = (np.arange(200) + 1) * dt; wm = ro.mask(t, 0.01, 0.03)
    U = np.asarray(p, float)[:, None] + G * (net["W"] @ (oa["mem"]["raw"][:, wm] - m))
    check("N6b_delivered_input_mean", float(np.max(np.abs(oa["acc"]["usum"][0] / 80 - U.mean(1))) / np.max(np.abs(U))), TOL["accumulator_rel"],
          "window accumulator mean equals p + G W (r - m) recomputed from stored raw rates on the same post-update steps")
    # N7: input identities for both alphas
    lad = fx["lad"]; errs = []
    for a in (0, 1):
        q = rc.inputs(fx["I_mu"], a, 0.5, G, m, net)
        r_t = m + 0.01 * np.sin(np.arange(N))
        u1 = q["p"] + G * (net["W"] @ (r_t - m)); u2 = q["I_phys"] + G * (net["W"] @ r_t)
        errs.append(float(np.max(np.abs(u1 - u2)) / np.max(np.abs(u1))))
        errs.append(float(np.max(np.abs(q["p"] - q["I_phys"] - G * m * net["k"])) / fx["I_mu"]))
        if a == 0:
            q2 = rc.inputs(fx["I_mu"], 0, 0.5, 2 * G, m, net)
            errs.append(float(np.max(np.abs(q2["I_phys"] - q["I_phys"])) / fx["I_mu"]))
    check("N7_input_identities", max(errs), TOL["identity_rel"],
          "p + G W (r - m) = I_phys + G W r and p - I_phys = G m k_i for alpha = 0, 1; alpha = 0 keeps I_phys fixed as G doubles")
    # N8: zero-coupling independence: G = 0 network equals single-node runs
    oz = rc.run_native(fx["X0"], p, 0.0, m, dt, 0.005, net["csr"], fx["modal"], store_raw=False)
    charge("native_82_s", 0.005)
    errs = []
    for i in (0, 41, 81):
        o_i = rc.run_native(fx["X0"][i:i + 1], p[i:i + 1], 0.0, m, dt, 0.005, (np.zeros(2, np.int64), np.zeros(0, np.int64), np.zeros(0)),
                            (fx["modal"][0][i:i + 1], fx["modal"][1][i:i + 1]), store_raw=False)
        charge("isolated_s", 0.005)
        errs.append(float(np.max(np.abs(o_i["final"][0] - oz["final"][i]))))
    check("N8_zero_coupling_independence", max(errs), TOL["exact"], "G = 0 network nodes 0, 41, 81 equal isolated single-node runs")
    # N9: nonfinite guard
    Xb = fx["X0"].copy(); Xb[3, 2] = np.nan
    try:
        rc.run_native(Xb, p, G, m, dt, 0.001, net["csr"], fx["modal"], store_raw=False); raised = False
    except FloatingPointError:
        raised = True
    charge("native_82_s", 0.001)
    check("N9_nonfinite_guard", 0.0 if raised else 1.0, TOL["exact"], "a NaN initial state raises FloatingPointError")


# ------------------------------------------------------------------ linear checks ----------------
def linear_fixture(fx):
    """Representative subcritical linear system: mu = -4, alpha = 1, beta = 0, ell = 0.03; the homogeneous compensated
    coupled equilibrium equals the isolated equilibrium (r = m = r*). sigma = 1 (unit input; Stage 4 sets its amplitude)."""
    net = fx["net"]; I_m = fx["lad"][-4.0]; lp = rc.local_point(I_m, fx["hc"]["x_H"])
    G = 0.03 / lp["h0"]; m = lp["r"]
    cn = rc.coupled_net(net, G, m, rc.inputs(I_m, 1, 0.0, G, m, net)["p"])
    x, F, it = rc.coupled_equilibrium(cn, np.tile(lp["x"], net["N"]))
    Jl, A, r = rc.port_matrices(cn, x)
    lin = dict(Jk=Jl, Jkd=Jl.copy(), A=A, Ad=A.copy(), rstar=r, rstar_d=r.copy(), G=G, csr=net["csr"], W=net["W"])
    return lin, dict(I=I_m, G=G, m=m, eq_residual=float(np.max(np.abs(F))), newton_iterations=it, x=x, cn=cn, lp=lp)


def linear_checks(fx):
    lin, info = linear_fixture(fx)
    N = lin["A"].shape[0]; h = 2.5e-4
    t0 = time.time(); rc.run_linear(lin, 1.0, h, 0.001, 1709, 1.25e-4); charge("linear_82_s", 0.001); t_comp = time.time() - t0
    t0 = time.time(); J, L = rc.dense_linear(lin); Ah, Bh = rc.rk4_recurrence(J, L, h); t_rec = time.time() - t0
    rng = np.random.Generator(np.random.PCG64(4002))
    Y0 = rng.standard_normal((N, 10)) * 1e-3; dW = rng.standard_normal((1, N)) * np.sqrt(h)
    Yc = Y0.copy(); Yd = Y0.copy(); coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, h); z2 = np.zeros((N, 2))
    oc = np.empty((N, 1)); od = np.empty((N, 1)); ox = np.empty((N, 1))
    rp, ci, wv = lin["csr"]
    rc.linear_chunk(Yc, Yd, lin["Jk"], lin["Jkd"], lin["A"], lin["Ad"], rc.K * rc.B_GAIN, rc.PORT, rp, ci, wv, lin["G"], 1.0, h, dW,
                    lin["rstar"], lin["rstar_d"], coef, z2.copy(), z2.copy(), z2.copy(), 2, 0, oc, od, ox)
    charge("linear_82_s", h)
    pred = Ah @ Y0.ravel() + Bh @ dW[0]
    scale = np.max(np.abs(Ah @ Y0.ravel())) + np.max(np.abs(Bh @ dW[0]))
    check("L1_one_step_recurrence", float(np.max(np.abs(Yc.ravel() - pred)) / scale), TOL["recurrence_rel"],
          "one kernel step equals A_h y + B_h dW (A_h, B_h of RK4 with step-average input), 820 states")
    # L2: chunk invariance and coarse/fine pairing of increments
    a = rc.run_linear(lin, 1.0, h, 0.05, 1701, 1.25e-4, chunk_fine=40)
    b = rc.run_linear(lin, 1.0, h, 0.05, 1701, 1.25e-4, chunk_fine=400)
    charge("linear_82_s", 0.1)
    check("L2_chunk_invariance", max(float(np.max(np.abs(a["mem"][k] - b["mem"][k]))) for k in ("rc", "rd", "x")), TOL["exact"],
          "coarse 0.25-ms linear run, fine-increment chunks of 40 vs 400")
    g1 = rc.noise_stream(1701, N); f_ = rc.draw_increments(g1, 400, N, 1.25e-4, False)
    g2 = rc.noise_stream(1701, N); c_ = rc.draw_increments(g2, 400, N, 1.25e-4, True)
    check("L3_coarse_is_sum_of_fine", float(np.max(np.abs(c_ - (f_[0::2] + f_[1::2])))), TOL["exact"], "coarse increment = sum of its two fine increments")
    # L4: disconnected arm equals connected arm at G = 0
    lin0 = dict(lin, G=0.0)
    z = rc.run_linear(lin0, 1.0, h, 0.01, 1701, 1.25e-4)
    charge("linear_82_s", 0.01)
    check("L4_zero_coupling_arms_equal", float(np.max(np.abs(z["mem"]["rc"] - z["mem"]["rd"]))), TOL["exact"], "connected arm at G = 0 equals the disconnected arm")
    # L5: shared filtered direct input equals the biquad of sigma dW / h
    g = rc.noise_stream(1701, N); dWc = rc.draw_increments(g, 200 * 2, N, 1.25e-4, True)[:200]
    refx = np.empty((N, 100))
    for i in range(N):
        s = np.zeros(2); y = []
        for u in dWc[:, i] / h:
            yy = coef[0] * u + s[0]; s[0] = coef[1] * u - coef[3] * yy + s[1]; s[1] = coef[2] * u - coef[4] * yy; y.append(yy)
        refx[i] = np.array(y)[1::2]
    check("L5_direct_input_filter", float(np.max(np.abs(refx - a["mem"]["x"])) / np.max(np.abs(refx))), TOL["filter_rel"],
          "stored direct input equals the 5-Hz biquad of sigma dW/h (zero initial state), 0.5-ms samples")
    # L6: discrete recurrence vs continuous expected primary-band rate power and FC (algebra)
    t0 = time.time()
    fr = np.linspace(0.01, 0.1, 33)
    Cr = np.zeros((N, N * 10))
    for i in range(N):
        Cr[i, i * 10:(i + 1) * 10] = lin["A"][i]
    Sd = []; Sc = []
    I_ = np.eye(J.shape[0])
    for f in fr:
        zz = np.exp(2j * np.pi * f * h)
        Hd = Cr @ np.linalg.solve(zz * I_ - Ah, Bh) * h
        Hc = Cr @ np.linalg.solve(2j * np.pi * f * I_ - J, L)
        Fd = nc.butter2_response(coef, f, h)
        Sd.append((Fd * Hd) @ (Fd * Hd).conj().T); Sc.append(Hc @ Hc.conj().T)
    Pd = np.real(np.trapezoid(np.array(Sd), fr, axis=0)); Pc = np.real(np.trapezoid(np.array(Sc), fr, axis=0))
    dp = float(np.max(np.abs(np.diag(Pd) - np.diag(Pc)) / np.diag(Pc)))
    fcd = Pd / np.sqrt(np.outer(np.diag(Pd), np.diag(Pd))); fcc = Pc / np.sqrt(np.outer(np.diag(Pc), np.diag(Pc)))
    t_l6 = time.time() - t0
    check("L6a_discrete_vs_continuous_band_power", dp, TOL["disc_cont_power_rel"], "filtered discrete-recurrence vs continuous rate power, 0.01-0.1 Hz (33-node trapezoid)")
    check("L6b_discrete_vs_continuous_band_fc", float(np.max(np.abs(fcd - fcc))), TOL["disc_cont_fc_abs"], "same, rate FC")
    # L7: compact vs full transfer at 0, 0.01, 0.03, 0.1, 40 Hz
    t0 = time.time(); errs = []
    for f in (0.0, 0.01, 0.03, 0.1, 40.0):
        Tc, hh = rc.compact_transfer(lin["Jk"], lin["A"], lin["W"], lin["G"], f)
        Tf, _ = rc.full_transfer(lin["Jk"], lin["A"], lin["W"], lin["G"], f)
        errs.append(float(np.max(np.abs(Tc - Tf)) / (1.0 + np.max(np.abs(Tf - np.eye(N))))))
    t_tr = (time.time() - t0) / 5
    check("L7_compact_vs_full_transfer", max(errs), TOL["transfer_rel"], "max |T_X - T_X^full| / (|I| + |neural term|) at 0, 0.01, 0.03, 0.1, 40 Hz")
    return lin, info, dict(recurrence_build_s=t_rec, l6_s=t_l6, full_transfer_per_freq_s=t_tr, linear_compile_or_cache_load_s=t_comp)


# ------------------------------------------------------------------ archive / scheduler -------
def _job_ok(job):
    return dict(status="ok", output_bytes=10)


def _job_fail(job):
    return dict(status="failed")


def _job_raise(job):
    raise RuntimeError("synthetic exception")


def store_checks():
    tmp = tempfile.mkdtemp(prefix="r1_store_")
    try:
        base = os.path.join(tmp, "rec"); ident = dict(case="synthetic", n=3)
        arr = dict(a=np.arange(6.0).reshape(2, 3), z=np.array([1 + 2j, 3 - 1j]))
        rs.save_archive(base, ident, arr)
        try:
            rs.save_archive(base, ident, arr); ow = False
        except FileExistsError:
            ow = True
        check("S1_overwrite_refused", 0.0 if ow else 1.0, TOL["exact"], "second save to the same base raises")
        _, back = rs.load_archive(base, ident)
        check("S2_reload_roundtrip", float(np.max(np.abs(back["a"] - arr["a"]))), TOL["exact"], "reload returns identical arrays")
        bad = []
        try:
            rs.load_archive(base, dict(case="synthetic", n=4)); bad.append("identity")
        except ValueError:
            pass
        js = json.load(open(base + ".json")); js["schema"]["a"]["shape"] = [3, 2]; json.dump(js, open(base + "_s.json", "w"))
        shutil.copy(base + ".npz", base + "_s.npz")
        try:
            rs.load_archive(base + "_s", ident); bad.append("schema")
        except ValueError:
            pass
        shutil.copy(base + ".npz", base + "_h.npz"); shutil.copy(base + ".json", base + "_h.json")
        with open(base + "_h.npz", "ab") as fh:
            fh.write(b"tamper")
        try:
            rs.load_archive(base + "_h", ident); bad.append("hash")
        except ValueError:
            pass
        check("S3_identity_schema_hash_rejected", float(len(bad)), TOL["exact"], "changed identity, schema or bytes are rejected", accepted=bad)
        try:
            rs.save_archive(os.path.join(tmp, "nan"), ident, dict(a=np.array([np.nan]))); nan_ok = False
        except ValueError:
            nan_ok = True
        check("S4_nonfinite_refused", 0.0 if nan_ok else 1.0, TOL["exact"], "nonfinite arrays are not archived")
        scr = os.path.join(tmp, "scratch.npy"); np.save(scr, np.zeros(10))
        try:
            rs.retire([scr], base + "_h", ident); kept = False
        except ValueError:
            kept = os.path.exists(scr)
        files = rs.retire([scr], base, ident)
        check("S5_retire_only_after_validation", 0.0 if (kept and not os.path.exists(scr) and files[0]["bytes"] > 0) else 1.0, TOL["exact"],
              "retirement refuses an invalid archive (scratch kept), then retires after validation with a hash record")
        caps = dict(processing_s=100.0, rss_bytes=1e9, scratch_bytes=100.0, output_bytes=1e6)
        mk = lambda i, scr_b=10.0: dict(id=f"j{i}", reserve=dict(processing_s=1.0, rss_bytes=1e8, scratch_bytes=scr_b, output_bytes=10))
        s1 = rs.Scheduler(caps, dict(processing_s=0.0, output_bytes=0.0))
        log = s1.run_serial([mk(0), dict(mk(1), fail=True), mk(2)], lambda j: _job_fail(j) if j.get("fail") else _job_ok(j))
        stop_ok = [l["admitted"] for l in log] == [True, True, False] and log[2]["reasons"] == ["stopped after failure"]
        s2 = rs.Scheduler(caps, dict(processing_s=0.0, output_bytes=0.0))
        log2 = s2.run_serial([mk(0, 200.0)], _job_ok)
        res_ok = log2[0]["admitted"] is False and "scratch cap" in log2[0]["reasons"]
        s3 = rs.Scheduler(caps, dict(processing_s=0.0, output_bytes=0.0))
        log3 = s3.run_serial([mk(0), mk(1)], _job_raise)
        exc_ok = log3[0]["status"] == "exception" and log3[1]["admitted"] is False and s3.used["processing_s"] > 0
        s4 = rs.Scheduler(caps, dict(processing_s=0.0, output_bytes=0.0))
        log4 = s4.run_parallel([mk(0), dict(mk(1), fail=True), mk(2), mk(3), mk(4)], _parallel_runner)
        par_ok = any(l.get("status") == "failed" for l in log4) and any(l["admitted"] is False for l in log4)
        check("S6_scheduler", 0.0 if (stop_ok and res_ok and exc_ok and par_ok) else 1.0, TOL["exact"],
              "stop after failure, scratch reservation refusal, exception accounted and stops, two-worker executor stops after a failure",
              serial=log, reservation=log2, exception=log3, parallel=log4)
        p0 = pins(); p1 = dict(p0); k0 = next(iter(p1)); p1[k0] = "0" * 64
        check("S7_pin_change_detected", 0.0 if [k for k in p0 if p0[k] != p1[k]] == [k0] else 1.0, TOL["exact"], "a changed source hash is detected")
    finally:
        shutil.rmtree(tmp)


def _parallel_runner(job):
    return _job_fail(job) if job.get("fail") else _job_ok(job)


# ------------------------------------------------------------------ timing and extraction -------
def timing(fx, lin):
    net = fx["net"]; out = {}
    for dt in (2.5e-4, 1.25e-4):
        rc.run_native(fx["X0"], fx["inp"]["p"], fx["G"], fx["m"], dt, 0.01, net["csr"], fx["modal"])   # compile/warm
        charge("native_82_s", 0.01)
        t0 = time.process_time(); w0 = time.time()
        rc.run_native(fx["X0"], fx["inp"]["p"], fx["G"], fx["m"], dt, 2.0, net["csr"], fx["modal"])
        charge("native_82_s", 2.0)
        out[f"native_us_per_step_dt{dt:g}"] = (time.time() - w0) / rc.steps(2.0, dt) * 1e6
    for dt in (2.5e-4, 1.25e-4):
        t0 = time.time()
        rc.run_linear(lin, 1.0, dt, 2.0, 1701, 1.25e-4)
        charge("linear_82_s", 2.0)
        out[f"linear_us_per_step_dt{dt:g}"] = (time.time() - t0) / rc.steps(2.0, dt) * 1e6
    x1 = fx["X0"][:1]; md = (fx["modal"][0][:1], fx["modal"][1][:1]); e = (np.zeros(2, np.int64), np.zeros(0, np.int64), np.zeros(0))
    rc.run_native(x1, fx["inp"]["p"][:1], 0.0, fx["m"], 6.25e-5, 0.01, e, md)
    charge("isolated_s", 0.01)
    t0 = time.time(); rc.run_native(x1, fx["inp"]["p"][:1], 0.0, fx["m"], 6.25e-5, 10.0, e, md)
    charge("isolated_s", 10.0)
    out["isolated_us_per_step"] = (time.time() - t0) / rc.steps(10.0, 6.25e-5) * 1e6
    # Stage 2 unit costs: one coupled equilibrium + 820-state eigendecomposition
    lp = fx["lp"]; cn = rc.coupled_net(net, fx["G"], fx["m"], fx["inp"]["p"])
    t0 = time.time(); x, F, it = rc.coupled_equilibrium(cn, np.tile(lp["x"], net["N"])); Jl, A, r = rc.port_matrices(cn, x)
    _, Jn = rc.full_transfer(Jl, A, net["W"], fx["G"], 0.0); np.linalg.eigvals(Jn)
    out["equilibrium_plus_eig_s"] = time.time() - t0
    t0 = time.time()
    for f in np.linspace(0.01, 0.1, 16):
        rc.compact_transfer(Jl, A, net["W"], fx["G"], f)
    out["compact_transfer_per_freq_s"] = (time.time() - t0) / 16
    return out


def extraction_costs(fx):
    """Representative-dimension extraction on prescribed synthetic signals (not native results)."""
    net = fx["net"]; N = net["N"]; W = net["W"]; G = fx["G"]; p = fx["inp"]["p"]; m = fx["m"]
    out = {}
    # autonomous record: 300 s, 0.5-ms rates, 1-ms modal, 0.125-ms raw P2
    T05, T1, Traw = 600_000, 300_000, 2_400_000
    t05 = ro.times(T05, 5e-4); t1 = ro.times(T1, 1e-3); traw = ro.times(Traw, 1.25e-4)
    ph = np.linspace(0, 2 * np.pi, N, endpoint=False)[:, None]
    w0 = time.time()
    r = 0.5 + 0.01 * np.sin(2 * np.pi * 0.05 * t05 + ph) + 0.001 * np.sin(2 * np.pi * 0.7 * t05)
    zp = 0.3 * np.exp(1j * (2 * np.pi * 40.2 * t1 + ph))
    raw = 0.5 + 0.05 * np.sin(2 * np.pi * 40.2 * traw + ph)
    out["auto_synthetic_build_s"] = time.time() - w0
    w0 = time.time()
    X = ro.drive(r, p, W, G, m); norm = ro.mask(t05, 100, 300)
    wins = [ro.mask(t05, 100, 200), ro.mask(t05, 200, 300)]
    stats = 0
    for i in range(N):
        b, mu = ro.bold(X[i], norm, 5e-4)
        for wm in wins:
            for y in (r[i], X[i], b):
                ro.band(y[wm], 5e-4); ro.band(y[wm][1::2], 1e-3); stats += 1
            ro.e_step(r[i][wm], r[i][wm] * (1 + 1e-9), 5e-4); ro.e_cadence(r[i][wm], r[i][wm][1::2])
        for lo, hi in ((100, 200), (200, 300)):
            ro.carrier_frequency(raw[i], 1.25e-4, lo, hi, zp[i], 1e-3)
    for lo, hi in ((100, 200), (200, 300)):
        ro.phase_stats(zp[:, ro.mask(t1, lo, hi)])
    out["auto_extraction_s"] = time.time() - w0
    out["auto_extraction_rss_bytes"] = rs.rss_bytes()
    del r, zp, raw, X
    # linear job: 2100 s at 0.5 ms; three arrays (two rate arms, shared direct); one channel/window reduced at a time
    T = 4_200_000; t = ro.times(T, 5e-4)
    w0 = time.time()
    rcn = np.empty((N, T)); rdn = np.empty((N, T)); xn = np.empty((N, T))
    for i in range(N):
        rcn[i] = 0.5 + 1e-4 * np.sin(2 * np.pi * 0.03 * t + i); rdn[i] = 0.5 + 1e-4 * np.sin(2 * np.pi * 0.04 * t + i)
        xn[i] = 1e-3 * np.sin(2 * np.pi * 0.02 * t - i)
    out["linear_synthetic_build_s"] = time.time() - w0
    w0 = time.time()
    norm = ro.mask(t, 100, 2100); wins = [ro.mask(t, 100, 1100), ro.mask(t, 1100, 2100)]
    for arm in (rcn, rdn):
        for i in range(N):
            Xi = rc.M_LOCAL * arm[i] + p[i] + xn[i] + G * ro.incoming(arm, W, i, m)
            b, mu = ro.bold(Xi, norm, 5e-4)
            for wm in wins:
                for y in (arm[i], Xi, b):
                    ro.band(y[wm], 5e-4); ro.band(y[wm][1::2], 1e-3)
    out["linear_extraction_s"] = time.time() - w0
    out["linear_extraction_rss_bytes"] = rs.rss_bytes()
    out["linear_job_array_bytes"] = int(3 * N * T * 8)
    # scratch write/read throughput on 1 GB
    os.makedirs(rc.SCRATCH, exist_ok=True)
    path = os.path.join(rc.SCRATCH, "stage0_io_probe.npy")
    if os.path.exists(path):
        raise FileExistsError(path)
    blk = rcn[:30]                                                       # 30 x 4.2e6 x 8 B ~ 1.0 GB
    w0 = time.time(); np.save(path, blk); out["io_write_s_per_GB"] = (time.time() - w0) / (blk.nbytes / 1e9)
    w0 = time.time(); rc.sha(path); out["io_hash_s_per_GB"] = (time.time() - w0) / (blk.nbytes / 1e9)
    os.remove(path)
    del rcn, rdn, xn
    return out


# ------------------------------------------------------------------ forecast --------------------
def forecast(tm, ex, lin_t):
    nat = max(tm["native_us_per_step_dt0.00025"], tm["native_us_per_step_dt0.000125"]) * 1e-6
    linc = max(tm["linear_us_per_step_dt0.00025"], tm["linear_us_per_step_dt0.000125"]) * 1e-6
    iso = tm["isolated_us_per_step"] * 1e-6
    s1 = sum(rc.steps(c["T"], c["dt"]) for c in rq.stage1()) * iso
    c2 = rq.stage2_counts()
    s2 = (c2["equilibria"] + c2["bisections_max"]) * tm["equilibrium_plus_eig_s"] + c2["equilibria"] * (c2["quadrature_nodes"] * tm["compact_transfer_per_freq_s"]
         + 5 * lin_t["full_transfer_per_freq_s"]) + 12 * 5 * lin_t["full_transfer_per_freq_s"]
    auto, ctrl, sub = rq.stage3()
    ext = ex["auto_extraction_s"]                                       # one 300-s record, both windows, both cadences
    s3_int = sum(rc.steps(c["T"], c["dt"]) for c in auto + ctrl) * nat + sum(rc.steps(c["T_max"], c["dt"]) for c in sub) * nat
    s3 = s3_int + (len(auto) + len(ctrl)) * ext + len(sub) * ext * (200 / 300)
    jobs = rq.stage4()
    s4_int = sum(rc.steps(c["T"], c["dt"]) for c in jobs) * linc
    s4 = s4_int + len(jobs) * (ex["linear_extraction_s"] + ex["linear_job_array_bytes"] / 1e9 * (ex["io_write_s_per_GB"] + 2 * ex["io_hash_s_per_GB"]))
    prep = 8 * lin_t["recurrence_build_s"] + 2 * lin_t["l6_s"] * 4                     # Stage 4 recurrence / PSD checks per setting
    total = s1 + s2 + s3 + s4 + prep + CAPS["summary_reserve_s"]
    pair_s4 = max(rc.steps(2100, 2.5e-4), rc.steps(2100, 1.25e-4)) * linc + 2 * ex["linear_extraction_s"]
    elapsed = s1 + s2 + s3 / 2 + 4 * pair_s4 + prep + CAPS["summary_reserve_s"]
    return dict(stage1_s=s1, stage2_s=s2, stage3_s=s3, stage3_integration_s=s3_int, stage4_s=s4, stage4_integration_s=s4_int,
                stage4_checks_s=prep, summary_reserve_s=CAPS["summary_reserve_s"], processing_total_s=total,
                elapsed_total_s=elapsed, stage4_pair_elapsed_s=pair_s4,
                stage4_peak_scratch_bytes=2 * ex["linear_job_array_bytes"], stage3_peak_scratch_bytes=2 * 82 * (2_400_000 + 600_000 + 2 * 300_000) * 8,
                peak_rss_bytes_per_worker_estimate=max(ex["linear_extraction_rss_bytes"], ex["auto_extraction_rss_bytes"]),
                fits=dict(processing=total <= CAPS["processing_s"], elapsed=elapsed <= CAPS["elapsed_s"],
                          stage1=s1 <= 600, stage2=s2 <= 3600, scratch=2 * ex["linear_job_array_bytes"] <= CAPS["scratch_bytes"],
                          rss=max(ex["linear_extraction_rss_bytes"], ex["auto_extraction_rss_bytes"]) <= CAPS["rss_bytes"]))


def main():
    t_wall, t_cpu = time.time(), time.process_time()
    if os.path.exists(OUT) and os.listdir(OUT):
        raise SystemExit(f"refusing to run: {OUT} is not empty")
    os.makedirs(OUT, exist_ok=True)
    p_before = pins()
    commit = os.popen(f"git -C '{rc.ROOT}' rev-parse HEAD").read().strip()
    dirty = os.popen(f"git -C '{rc.ROOT}' status --porcelain manuscript/code/ping/r1_*.py").read().strip()
    phases = {}
    t0 = time.time(); fx = fixture(); phases["fixture_s"] = time.time() - t0
    t0 = time.time(); rc.run_native(fx["X0"], fx["inp"]["p"], fx["G"], fx["m"], 2.5e-4, 0.001, fx["net"]["csr"], fx["modal"])
    charge("native_82_s", 0.001); phases["native_compile_or_cache_load_s"] = time.time() - t0
    t0 = time.time(); native_checks(fx); phases["native_checks_s"] = time.time() - t0
    t0 = time.time(); lin, linfo, lin_t = linear_checks(fx); phases["linear_checks_s"] = time.time() - t0
    t0 = time.time(); store_checks(); phases["store_checks_s"] = time.time() - t0
    t0 = time.time(); tm = timing(fx, lin); phases["timing_s"] = time.time() - t0
    t0 = time.time(); ex = extraction_costs(fx); phases["extraction_costs_s"] = time.time() - t0
    fc = forecast(tm, ex, lin_t)
    fc["stage0_actual_s"] = time.time() - t_wall
    fc["processing_total_s"] += fc["stage0_actual_s"]; fc["elapsed_total_s"] += fc["stage0_actual_s"]
    fc["fits"]["processing"] = fc["processing_total_s"] <= CAPS["processing_s"]; fc["fits"]["elapsed"] = fc["elapsed_total_s"] <= CAPS["elapsed_s"]
    p_after = pins()
    check("P1_pins_unchanged_during_run", 0.0 if p_before == p_after else 1.0, TOL["exact"], "all source/input hashes equal before and after")
    passed = all(c["passed"] for c in LEDGER)
    rec = dict(release="37d2cc7", code_commit=commit, code_dirty=bool(dirty), tolerances=TOL, allowance=ALLOW, simulated=SIM,
               checks=LEDGER, n_checks=len(LEDGER), n_failed=sum(not c["passed"] for c in LEDGER), pass_all=passed,
               fixture=dict(I_mu=fx["I_mu"], G=fx["G"], h0=fx["lp"]["h0"], m_placeholder=fx["m"], beta=fx["inp"]["beta"]),
               linear_fixture=dict(I=linfo["I"], G=linfo["G"], m=linfo["m"], eq_residual=linfo["eq_residual"], newton_iterations=linfo["newton_iterations"]),
               timing=tm, extraction=ex, linear_algebra_costs=lin_t, forecast=fc, queue_counts=rq.counts(), caps=CAPS, phases=phases,
               pins=p_before, environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                               platform=platform.platform(), threads={v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "NUMBA_NUM_THREADS")}),
               cost=dict(wall_s=time.time() - t_wall, cpu_s=time.process_time() - t_cpu, peak_rss_bytes=rs.rss_bytes()))
    with open(os.path.join(OUT, "stage0_preflight.json"), "x") as fh:
        json.dump(rec, fh, indent=1, allow_nan=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps(dict(pass_all=passed, failed=[c["id"] for c in LEDGER if not c["passed"]], simulated=SIM, forecast=fc,
                          cost=rec["cost"]), indent=1, default=str))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
