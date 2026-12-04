"""TN0486 R1 Stage 0, part 2: repaired common infrastructure, targeted regressions for Kaiti's Stage-0 witnesses
(cf02001), independent observation fixtures, Stage-1 manifest and estimator fixtures, measured pair RSS and a
conservative complete-queue forecast.

The first Stage-0 record (notes/2026-10-17_klaus_R1/stage0/stage0_preflight.json, 28/28) is preserved; unchanged kernel
comparisons are not repeated. New integration is bounded by the remaining allowance (native82 15.848 s, linear82
15.88875 s, isolated 89.975 s). Fixtures, scales and tolerances below are committed before the single execution.

    ../.venv/bin/python r1_preflight2.py        # writes notes/2026-10-17_klaus_R1/stage0b/
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import json, platform, shutil, sys, tempfile, time
import numpy as np
import scipy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nodes, noise_compare as nc, network_compare as nk, network82_calib as cal, hemodynamics as hd, network_fields as nfd  # noqa: E402
import r1_core as rc, r1_observe as ro, r1_store as rs, r1_queue as rq, r1_stage1 as s1  # noqa: E402

OUT = os.path.join(rc.OUT, "stage0b")
REMAIN = dict(native_82_s=15.848, linear_82_s=15.88875, isolated_s=89.975)
SIM = dict(native_82_s=0.0, linear_82_s=0.0, isolated_s=0.0)
TOL = dict(exact=0.0, rel=1e-10, bold_rel=1e-6, dft_rel=1e-10, cadence_rel=1e-9, const_rel=1e-12, freq_hz=1e-5,
           ring_rel=1e-9, fold_rel=1e-3, sl_rel=1e-10, linpred_rel=1e-6, state_rel=1e-10)
CAPS = dict(processing_s=21600.0, elapsed_s=14400.0, summary_reserve_s=1800.0, rss_bytes=36e9, output_bytes=8e9, scratch_bytes=24e9, workers=2)
PRIOR_STAGE0_S = 84.0 + 1.0                            # first preflight wall + Kaiti's audit charge
LEDGER = []
SOURCE_FILES = ["r1_core.py", "r1_observe.py", "r1_store.py", "r1_queue.py", "r1_stage1.py", "r1_preflight2.py", "nodes.py",
                "normal_form.py", "network_fields.py", "network82.py", "network82_overnight.py", "network82_het.py", "network_compare.py",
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
    LEDGER.append(dict(id=cid, formula=formula, value=float(value) if fin else None, tolerance=tol, passed=ok, **extra))
    return ok


def flag(cid, cond, formula, **extra):
    return check(cid, 0.0 if cond else 1.0, TOL["exact"], formula, **extra)


def charge(kind, s):
    SIM[kind] += s
    if SIM[kind] > REMAIN[kind] + 1e-9:
        raise RuntimeError(f"Stage-0 {kind} allowance exceeded")


# ------------------------------------------------------------------ store / scheduler regressions
def _mk(i, **res):
    r = dict(processing_s=1.0, elapsed_s=1.0, rss_bytes=100.0, output_bytes=5.0, scratch_bytes=10.0); r.update(res)
    return dict(id=f"j{i}", reserve=r)


def _runner_ok(job):
    return dict(status="ok", output_bytes=job["reserve"]["output_bytes"], rss_bytes=50)


def _runner_rss(job):
    return dict(status="ok", output_bytes=1, rss_bytes=2000)


def _runner_alloc_raise(job):
    with open(job["scratch_paths"][0], "wb") as fh:
        fh.write(b"x" * 1000)
    raise RuntimeError("synthetic worker failure after allocation")


def store_regressions():
    tmp = tempfile.mkdtemp(prefix="r1_s0b_")
    try:
        small = dict(CAPS, processing_s=100.0, elapsed_s=1.0, summary_reserve_s=0.0, rss_bytes=1000.0, output_bytes=8.0, scratch_bytes=100.0)
        L = rs.Ledger(None); L.add(kind="stage_interval", stage=0, t0=0.0, t1=2.0)
        flag("R1_elapsed_cap_refusal", "elapsed cap" in rs.Scheduler(small, L).admit(_mk(0), [], 0), "2 s used against a 1 s elapsed cap refuses admission")
        sc = rs.Scheduler(dict(small, elapsed_s=1e9), rs.Ledger(None))
        run = [dict(_mk(0), t0=time.time())]
        flag("R2a_running_output_reserved", "output cap" in sc.admit(_mk(1), run, 0), "two 5-byte output reservations under an 8-byte cap: the second is refused while the first runs")
        sc2 = rs.Scheduler(dict(small, elapsed_s=1e9), rs.Ledger(None)); log = sc2.run([_mk(0), _mk(1)], _runner_ok)
        flag("R2b_completed_output_counted", [l["admitted"] for l in log] == [True, False], "after a 5-byte job completes, a second 5-byte job is refused", log=log)
        sc3 = rs.Scheduler(dict(small, elapsed_s=1e9), rs.Ledger(None)); log3 = sc3.run([_mk(0, output_bytes=1.0), _mk(1, output_bytes=1.0)], _runner_rss)
        flag("R3_measured_rss_breach_stops", sc3.failed and log3[0]["breach"] == ["measured rss above cap"] and log3[1]["admitted"] is False,
             "a reported 2000-byte RSS against a 1000-byte cap is a breach and stops new submissions", log=log3)
        flag("R3b_worker_limit", _raises(lambda: rs.Scheduler(dict(CAPS, workers=3), rs.Ledger(None)), ValueError), "a third computation worker is refused")
        # archives against independent expectations
        base = os.path.join(tmp, "rec"); ident = dict(case="synthetic", regions=2, samples=3)
        exp = dict(a=dict(shape=[2, 3], dtype="float64")); emeta = dict(filter_init=[0.5, 0.5], pins={"x": "1"})
        meta = dict(filter_init=[0.5, 0.5], pins={"x": "1"})
        flag("R4a_wrong_shape_save_refused", _raises(lambda: rs.save_archive(os.path.join(tmp, "w"), ident, dict(a=np.zeros((3, 2))), exp, meta, emeta), ValueError),
             "saving a 3x2 array for a 2-region, 3-sample identity is refused")
        bw = os.path.join(tmp, "bad"); np.savez(bw + ".npz", a=np.zeros((3, 2)))
        json.dump(dict(identity=ident, schema=dict(a=dict(shape=[3, 2], dtype="float64")), npz_sha256=rc.sha(bw + ".npz"), meta=meta, raw_sources=[]), open(bw + ".json", "w"))
        flag("R4b_self_consistent_wrong_archive_rejected", _raises(lambda: rs.load_archive(bw, ident, exp, emeta), ValueError),
             "an archive whose own schema and hash agree with a 3x2 array is rejected by the independent 2x3 expectation")
        os.makedirs(os.path.join(tmp, "scratch")); raw = os.path.join(tmp, "scratch", "raw.bin")
        with open(raw, "wb") as fh:
            fh.write(b"0123456789")
        rs.save_archive(base, ident, dict(a=np.zeros((2, 3))), exp, meta, emeta, raw_sources=[raw])
        flag("R5_edited_filter_init_rejected", _raises(lambda: rs.load_archive(base, ident, exp, dict(emeta, filter_init=[999.0, 999.0])), ValueError),
             "a changed filter-initialization expectation rejects the archive")
        with open(raw, "ab") as fh:
            fh.write(b"changed")
        flag("R6a_changed_raw_not_retired", _raises(lambda: rs.retire(base, ident, exp, emeta, scratch_root=os.path.join(tmp, "scratch")), ValueError)
             and os.path.exists(raw), "a raw file changed after archiving is refused and kept")
        base2 = os.path.join(tmp, "rec2"); out_raw = os.path.join(tmp, "outside.bin")
        with open(out_raw, "wb") as fh:
            fh.write(b"abc")
        rs.save_archive(base2, ident, dict(a=np.zeros((2, 3))), exp, meta, emeta, raw_sources=[out_raw])
        flag("R6b_outside_scratch_not_retired", _raises(lambda: rs.retire(base2, ident, exp, emeta, scratch_root=os.path.join(tmp, "scratch")), ValueError)
             and os.path.exists(out_raw), "a raw file outside the release scratch root is refused and kept")
        base3 = os.path.join(tmp, "rec3"); raw3 = os.path.join(tmp, "scratch", "raw3.bin")
        with open(raw3, "wb") as fh:
            fh.write(b"zz")
        rs.save_archive(base3, ident, dict(a=np.zeros((2, 3))), exp, meta, emeta, raw_sources=[raw3])
        log_r = rs.retire(base3, ident, exp, emeta, scratch_root=os.path.join(tmp, "scratch"))
        rec_r = json.load(open(base3 + "_retention.json"))
        flag("R6c_valid_retirement_logged", not os.path.exists(raw3) and rec_r["deleted"] == [os.path.realpath(raw3)] and "completed" in rec_r,
             "a verified raw file is deleted with intent and per-file completion recorded")
        # worker exception after allocation, real two-worker spawned executor
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        Lx = rs.Ledger(os.path.join(tmp, "ledger.json")); sx = rs.Scheduler(dict(small, elapsed_s=1e9, output_bytes=1e9, scratch_bytes=1e9), Lx)
        jobs = [dict(_mk(0, processing_s=2.0), scratch_paths=[os.path.join(tmp, "scratch", "w0.bin")]), _mk(1), _mk(2), _mk(3)]
        with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn")) as ex:
            logx = sx.run(jobs[:1] + jobs[1:], _runner_alloc_raise_or_ok, executor=ex)
        failed_row = [r for r in Lx.rows if r.get("kind") == "job_failed" and r["job"] == "j0"]
        flag("R7_worker_exception_after_allocation", bool(failed_row) and failed_row[0]["scratch_bytes_used"] == 1000 and failed_row[0]["charged_s"] >= 2.0
             and sx.failed and any(l["admitted"] is False for l in logx) and os.path.exists(Lx.path),
             "a worker failing after writing 1000 scratch bytes is charged at least its reservation, its allocation is recorded in the persistent ledger, and submissions stop",
             log=logx)
        # pin guard before output
        target = os.path.join(tmp, "should_not_exist.npz")
        def job_with_guard():
            rs.guard({"a": "1"}, {"a": "2"}); np.savez(target, x=np.zeros(1))
        flag("R8_pin_change_refused_before_output", _raises(job_with_guard, RuntimeError) and not os.path.exists(target),
             "a changed source/wrapper/input pin raises before any output is created")
    finally:
        shutil.rmtree(tmp)


def _runner_alloc_raise_or_ok(job):
    if job["id"] == "j0":
        return _runner_alloc_raise(job)
    time.sleep(0.5)
    return _runner_ok(job)


def _raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    return False


# ------------------------------------------------------------------ observation fixtures --------
def observation_fixtures():
    rng = np.random.Generator(np.random.PCG64(5001))
    N, T = 4, 600_000; t05 = ro.times(T, 5e-4)
    W = np.abs(rng.standard_normal((N, N))); np.fill_diagonal(W, 0); G = 1.7; m = np.array([0.4, 0.5, 0.6, 0.45]); p = np.array([350.0, 340.0, 360.0, 355.0])
    r = 0.5 + 0.01 * np.sin(2 * np.pi * 0.05 * t05[None, :] + np.arange(N)[:, None]) + 0.002 * np.sin(2 * np.pi * 0.7 * t05)[None, :]
    X = ro.drive(r, p, W, G, m)
    ref = np.empty_like(X)
    for i in range(N):
        acc = 270.0 * r[i] + p[i]
        for j in range(N):
            acc = acc + G * W[i, j] * (r[j] - m[j])
        ref[i] = acc
    check("O1_drive_explicit", float(np.max(np.abs(X - ref)) / np.max(np.abs(ref))), TOL["rel"], "drive vs explicit loops")
    u = np.array([1.0, 2.0, 3.0, 4.0])
    check("O1b_control_drive", float(np.max(np.abs(ro.drive_control(r, u) - (270.0 * r + u[:, None])))), TOL["rel"], "matched-control drive uses the frozen constant input")
    b, mu = ro.bold(-np.ones(10), np.ones(10, bool), 5e-4)
    flag("O2_normalization_failure", b is None and mu < 0, "negative-mean drive yields no normalized BOLD")
    A0, f0 = 0.01, 0.03; y = hd.linear_exact(A0 * np.sin(2 * np.pi * f0 * t05), 5e-4); Hh = hd.transfer(f0)[0]
    ya = A0 * abs(Hh) * np.sin(2 * np.pi * f0 * t05 + np.angle(Hh)); wm = ro.mask(t05, 100, 300)
    check("O3_bold_analytic", float(np.max(np.abs(y - ya)[wm]) / (A0 * abs(Hh))), TOL["bold_rel"], "linear_exact vs analytic transfer at 0.03 Hz")
    x = r[0][ro.mask(t05, 100, 200)]; n = x.size
    F, scale, P = ro.band(x, 5e-4)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n); f = np.arange(n // 2 + 1) / (n * 5e-4)
    sel = nc.band_bins(f, (0.01, 0.1)); ks = np.nonzero(sel)[0]
    xc = (x - x.mean()) * w
    Fd = np.array([np.sum(xc * np.exp(-2j * np.pi * k * np.arange(n) / n)) for k in ks])
    check("O4_band_coefficients_direct_dft", float(np.max(np.abs(F - Fd)) / np.max(np.abs(Fd))), TOL["dft_rel"], "Hann band coefficients vs explicit DFT sums")
    Pd = 2 * 5e-4 / np.sum(w ** 2) * (f[1] - f[0]) * np.sum(np.abs(Fd) ** 2)
    check("O4b_band_power", abs(P - Pd) / Pd, TOL["dft_rel"], "band power vs explicit DFT power")
    x2 = r[1][ro.mask(t05, 100, 200)]
    Fe, _, Pe = ro.band(x - x2, 5e-4)
    check("O5_e_step", abs(ro.e_step(x, x2, 5e-4) - np.sqrt(Pe)) / np.sqrt(Pe), 1e-9, "E_step equals the band amplitude of the difference")
    y05, y1 = ro.windowed_pair(r[0], 100.0, 200.0)
    t1g = ro.times(T // 2, 1e-3)
    flag("O6a_cadence_grid_alignment", np.array_equal(y1, r[0][1::2][ro.mask(t1g, 100, 200)]) and np.array_equal(y1, y05[1::2] if False else y05[0::2]),
         "1-ms window equals the global decimation of the 1-ms grid and the even samples of the 0.5-ms window starting at 100.000 s")
    sig = np.sin(2 * np.pi * 0.05 * t05); a05, a1 = ro.windowed_pair(sig, 100.0, 200.0)
    check("O6b_cadence_smooth_signal", ro.e_cadence(a05, a1), TOL["cadence_rel"], "E_cadence of an aligned unit 0.05-Hz sinusoid")
    cs = ro.const_pipeline(0.5, 0.5, 1.25e-4, 5e-4, 600_000)
    wmc = ro.mask(t05, 100, 300)
    check("O7_constant_pipeline", float(np.max(np.abs(cs[wmc] - 0.5)) / 0.5), TOL["const_rel"], "constant through the initialized 5-Hz filter")
    flag("O8_mask_counts", int(ro.mask(t05, 100, 200).sum()) == 200_000 and int(ro.mask(t1g, 100, 200).sum()) == 100_000, "window sample counts at 0.5 and 1 ms")
    # carrier and phase validity
    dt = 1.25e-4; tr = ro.times(1_600_000, dt); fT = 40.2
    raw = 0.5 + 0.05 * np.cos(2 * np.pi * fT * tr) + 0.01 * np.cos(4 * np.pi * fT * tr + 0.4)
    tz = ro.times(200_000, 1e-3); zp = 0.3 * np.exp(1j * 2 * np.pi * fT * tz)
    cf = ro.carrier_frequency(raw, dt, 100, 200, zp, 1e-3)
    check("O9a_carrier_frequency", abs(cf["f_cross_hz"] - fT) if cf["status"] == "ok" else np.inf, TOL["freq_hz"], "crossing frequency of a 40.2-Hz test signal", result=cf)
    zbad = zp.copy(); zbad[ro.mask(tz, 150, 150.01)] = np.nan
    flag("O9b_nonfinite_phase_unassessed", ro.carrier_frequency(raw, dt, 100, 200, zbad, 1e-3)["status"] == "unassessed", "a nonfinite modal sample in the crossing interval makes the frequency unassessed")
    zz = np.zeros_like(zp)
    flag("O9c_zero_phase_unassessed", ro.carrier_frequency(raw, dt, 100, 200, zz, 1e-3)["status"] == "unassessed", "an all-zero projection makes the frequency unassessed")
    Z = np.vstack([zp[:100_000], zp[:100_000], np.zeros(100_000, complex), zp[:100_000].copy(), zp[:100_000].copy()])
    Z[3, :50] = 0.0                                           # 0.05% edge gap: valid
    Z[4, 50_000:50_200] = 0.0                                 # 0.2% internal gap: invalid
    ps = ro.phase_stats(Z)
    flag("O10_phase_validity", ps["phase_valid"] == [True, True, False, True, False] and ps["plv"][0][2] is None and ps["plv"][0][4] is None
         and abs(ps["plv"][0][1] - 1.0) < 1e-12 and ps["kuramoto_mean"] is None and ps["kuramoto_valid_subset_mean"] is not None,
         "invalid node pairs are None; edge gap under 0.1% valid; internal gap invalid; all-node Kuramoto unassessed")


# ------------------------------------------------------------------ Stage-1 fixtures -------------
def stage1_fixtures():
    t0 = time.time(); S = s1.setup(); cases = s1.manifest(S); t_setup = time.time() - t0
    kinds = {k: sum(c["kind"] == k for c in cases) for k in ("cycle", "ringdown", "probe")}
    flag("E1a_manifest_counts", len(cases) == 60 and kinds == dict(cycle=18, ringdown=18, probe=24) and abs(sum(c["T"] for c in cases) - 1665.0) < 1e-9,
         "60 unique cases: 18 cycles, 18 ringdowns, 24 probes; 1665 simulated s", kinds=kinds)
    refs = {c["x0"]["from_case"] for c in cases if isinstance(c["x0"], dict)}
    ids = {c["id"] for c in cases}
    flag("E1b_probe_references", refs <= ids and len(refs) == 3, "positive probes reference the three 0.0625-ms 2R cycle runs")
    errs = []
    for mu in rc.MU:
        P = S["pts"][mu]; z = 0.7 * np.exp(0.3j)
        errs.append(abs(np.vdot(P["p"], 2 * np.real(P["q"] * z)) - z) / abs(z))
    check("E1c_first_order_projection_identity", max(errs), TOL["sl_rel"], "p^H (2 Re(q z)) = z (p^H q = 1, p^H conj(q) = 0)")
    # cycle estimators on synthetic signals
    fT, dt = 40.2, 6.25e-5; T = 60.0; n = rc.steps(T, dt); t = ro.times(n, dt)
    raw = 0.5 + 0.05 * np.cos(2 * np.pi * fT * t) + 0.01 * np.cos(4 * np.pi * fT * t + 0.4)
    zp = 0.3 * np.exp(1j * 2 * np.pi * fT * ro.times(60_000, 1e-3))
    bs = [s1.block_stats(raw, zp, dt, lo, hi) for lo, hi in s1.BLOCKS]
    check("E2a_block_frequency", max(abs(b["freq"]["f_cross_hz"] - fT) for b in bs), TOL["freq_hz"], "block crossing frequency on a 40.2-Hz test cycle (201 cycles per 5-s block)")
    check("E2b_block_zeta_rms", max(abs(b["zeta_rms"] - 0.3) for b in bs) / 0.3, 1e-9, "centered projected RMS of a pure rotation equals its radius")
    flag("E2c_settled_logic", s1.settled(bs) and not s1.settled(bs[:-1] + [dict(bs[-1], mean=bs[-1]["mean"] * 1.002)]), "identical blocks settle; a 0.2% mean change does not")
    d, om, z0 = 2.0, 2 * np.pi * 39.5, 0.09
    zr = z0 * np.exp((-d + 1j * om) * ro.times(5000, 1e-3))
    fit = s1.ringdown_fit(zr, -2.0)
    check("E3_ringdown_fit", max(abs(fit["decay"] - d) / d, abs(fit["omega"] - om) / om), TOL["ring_rel"], "ringdown fit of an exact damped rotation")
    wv = lambda th: 0.5 + 0.05 * np.cos(th) + 0.01 * np.cos(2 * th + 0.4)
    per = 1 / fT; wf = s1.fold(raw, dt, 55.0, 60.0, per, 0.0)
    th = 2 * np.pi * (np.arange(s1.NTHETA) + 0.5) / s1.NTHETA
    check("E4_fold_waveform", float(np.max(np.abs(wf - wv(th))) / 0.05), TOL["fold_rel"], "harmonic-series cycle waveform vs the generating waveform (bin-center phases)")
    sl = s1.sl_orbit(S, 4.0)
    check("E5_sl_first_order_projection", abs(sl["zeta1"][1] - sl["R"]) / sl["R"], TOL["sl_rel"], "first-order SL orbit projects to a circle of radius R")
    c = dict(kind="probe", mu=-2.0, sign=+1, dt=6.25e-5, T=20.0, delta_I=0.01 * abs(S["pts"][-2.0]["I"] - rc.I_H))
    tl, rf, rcr = s1.probe_linear_prediction(S, c)
    P = S["pts"][-2.0]; Jk = rc.K * P["J0"]; b = np.zeros(10); b[rc.PORT] = rc.K * rc.B_GAIN
    y = np.zeros(10); h = 5e-5; ref = []; k = 0
    for s in range(rc.steps(20.0, h)):
        tt = s * h; u = c["delta_I"] if 5.0 <= tt < 10.0 else 0.0
        f = lambda yy: Jk @ yy + b * u
        k1 = f(y); k2 = f(y + h / 2 * k1); k3 = f(y + h / 2 * k2); k4 = f(y + h * k3); y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        if (s + 1) % 20 == 0:
            ref.append(P["r"] + P["a"] @ y)
    ref = np.array(ref); resp = np.max(np.abs(ref - P["r"]))
    check("E6_probe_linear_prediction", float(np.max(np.abs(rf - ref)) / resp), TOL["linpred_rel"], "exact zero-order-hold Jacobian step response vs independent fine RK4 (5e-5 s)")
    fake = []
    for mu in rc.MU:
        if mu > 0:
            for amp in (0.01, 2.0):
                for dtm in (0.5, 0.25, 0.0625):
                    fake.append(dict(id=f"s1_cycle_mu{mu:+g}_amp{amp:g}R_dt{dtm:g}ms", settled=True, carrier_ok=mu != 4.0,
                                     blocks=[dict(mean=0.5, rms=0.03, ptp=0.1, zeta_rms=0.3, freq=dict(status="ok", f_cross_hz=40.1))] * 4,
                                     freq_40_60=dict(status="ok", period_s=1 / 40.1, f_cross_hz=40.1), range=dict(nneg=0, nhigh=0)))
        else:
            for amp in (0.001, 0.3):
                for dtm in (0.5, 0.25, 0.0625):
                    fake.append(dict(id=f"s1_ring_mu{mu:+g}_amp{amp:g}R1_dt{dtm:g}ms", fit=dict(status="ok" if mu != -4.0 else "unassessed", decay=-mu, f_hz=39.5),
                                     carrier_ok=True, returned=True))
    dec = s1.decide(fake)
    flag("E7_selection_rule", dec["selected_positive"] == 2.0 and dec["selected_negative"] == -2.0,
         "largest qualified |mu| per regime; mu=+4 fails its carrier, mu=-4 its fit, so +2 and -2 are selected", decision=dec)
    # analysis cost on Stage-1 dimensions (synthetic)
    res = dict(raw=raw, zp=zp, rmin=0.4, rmax=0.6, pvmin=0.0, pvmax=1.0, nneg=0, nhigh=0)
    t0 = time.time(); s1.analyze(dict(id="x", kind="cycle", mu=4.0, dt=dt), res, S); t_cycle = time.time() - t0
    t0 = time.time(); s1.analyze(dict(id="y", kind="probe", mu=2.0, dt=6.25e-5, delta_I=0.1), dict(res, raw=raw[:rc.steps(20, dt)], zp=zp[:20_000]), S)
    t_probe = time.time() - t0
    return S, cases, dict(setup_s=t_setup, analyze_cycle_s=t_cycle, analyze_probe_s=t_probe)


def segmentation_and_default(S):
    """Segmented isolated run (filter/state continued) equals one call; updated run_native default path still equals the
    audited calibration kernel at k = 1 (82 regions, 20 steps)."""
    P = S["pts"][2.0]; md = (P["x"][None, :], P["p"][None, :]); x0 = (P["x"] + 2 * np.real(P["q"] * 50.0))[None, :]
    one = rc.run_native(x0, np.array([P["I"]]), 0.0, P["r"], 6.25e-5, 0.3, s1.EMPTY_CSR, md); charge("isolated_s", 0.3)
    X, fst, parts = x0, None, []
    for T in (0.1, 0.1, 0.1):
        o = rc.run_native(X, np.array([P["I"]]), 0.0, P["r"], 6.25e-5, T, s1.EMPTY_CSR, md, filter_state=fst); charge("isolated_s", T)
        parts.append(o); X, fst = o["final"], o["filter_final"]
    d = max(float(np.max(np.abs(np.concatenate([q["mem"][k] for q in parts], axis=1) - one["mem"][k]))) for k in ("r", "zp", "raw"))
    flag("E8_segmented_equals_single", d == 0.0 and np.array_equal(X, one["final"]), "three 0.1-s segments with continued state and filter equal one 0.3-s call", max_abs=d)
    net = rc.network(); lad = rc.ladder(); lp = rc.local_point(lad[4.0], S["hc"]["x_H"])
    N = net["N"]; Xn = np.tile(lp["x"], (N, 1)) + 0.01 * np.sin(np.arange(N * 10)).reshape(N, 10)
    G = 0.01 / lp["h0"]; p = np.full(N, lad[4.0]); md82 = (np.tile(lp["x"], (N, 1)), np.tile(lp["p"], (N, 1)))
    o1 = rc.run_native(Xn, p, G, lp["r"], 2.5e-4, 0.005, net["csr"], md82, store_raw=False, k=1.0); charge("native_82_s", 0.005)
    Xc = Xn.copy(); rp, ci, wv = net["csr"]; coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, 2.5e-4)
    fstc = np.array([nc.filter_init(coef, nk._sender(1, Xc[i])) for i in range(N)])
    cal.rk4_ping_chunk(Xc, p, 1.0, 2.5e-4, 20, 0, rp, ci, wv, G, np.full(N, lp["r"]), rc.PORT, rc.B_GAIN, md82[0], md82[1].real.copy(),
                       md82[1].imag.copy(), coef, fstc, 2, 4, np.empty((N, 10)), np.empty((N, 5), complex), 0, 20, np.zeros(N),
                       np.full(N, np.inf), np.full(N, -np.inf), np.zeros(N, np.int64), 5.0, np.zeros(N, np.int64)); charge("native_82_s", 0.005)
    sc = np.max(np.abs(Xc), axis=0) + np.max(np.abs(Xc - Xn), axis=0)
    check("E9_default_path_unchanged_k1", float(np.max(np.abs(o1["final"] - Xc) / sc)), TOL["state_rel"], "updated run_native (k = 1) vs audited calibration kernel, 20 steps")


# ------------------------------------------------------------------ measured pair RSS and costs ---
def pair_extraction_measure(net):
    """Synthetic Stage-4 pair (coarse and fine jobs, each two rate arms + shared direct, 2100 s at 0.5 ms) held together, with
    E_step and per-node drive/BOLD/band reductions for 4 nodes; peak RSS measured, per-node time extrapolated."""
    N, T = net["N"], 4_200_000; t = ro.times(T, 5e-4); W = net["W"]; p = np.full(N, 335.6); m = 0.47; G = 21.4
    w0 = time.time()
    J = [{k: np.empty((N, T)) for k in ("rc", "rd", "x")} for _ in range(2)]
    for jb, jd in enumerate(J):
        for i in range(N):
            jd["rc"][i] = 0.47 + 1e-4 * np.sin(2 * np.pi * 0.03 * t + i + 1e-6 * jb); jd["rd"][i] = 0.47 + 1e-4 * np.sin(2 * np.pi * 0.04 * t + i)
            jd["x"][i] = 1e-3 * np.sin(2 * np.pi * 0.02 * t - i)
    build = time.time() - w0
    norm = ro.mask(t, 100, 2100); wins = [(100.0, 1100.0), (1100.0, 2100.0)]
    w0 = time.time(); nodes_done = 4
    for i in range(nodes_done):
        for arm in ("rc", "rd"):
            Xs = []
            for jd in J:
                inc = ro.incoming(jd[arm], W, i, m) if arm == "rc" else 0.0
                Xi = rc.M_LOCAL * jd[arm][i] + p[i] + jd["x"][i] + G * inc
                b, mu = ro.bold(Xi, norm, 5e-4); Xs.append((jd[arm][i], Xi, b))
            for lo, hi in wins:
                for k in range(3):
                    yc05, yc1 = ro.windowed_pair(Xs[0][k], lo, hi); yf05, yf1 = ro.windowed_pair(Xs[1][k], lo, hi)
                    ro.band(yc05, 5e-4); ro.band(yc1, 1e-3); ro.band(yf05, 5e-4); ro.band(yf1, 1e-3)
                    ro.e_step(yc05, yf05, 5e-4); ro.e_cadence(yf05, yf1)
    per_node = (time.time() - w0) / nodes_done
    out = dict(pair_build_s=build, pair_extraction_per_node_s=per_node, pair_extraction_s=per_node * N, pair_peak_rss_bytes=rs.rss_bytes(),
               pair_array_bytes=int(6 * N * T * 8))
    del J
    return out


def algebra_costs(net, S):
    lp = S["pts"][-4.0]; G = 0.1 / lp["h0"]; cn = rc.coupled_net(net, G, lp["r"], np.full(net["N"], lp["x"][0] * 0 + S["pts"][-4.0]["I"]))
    x = np.tile(lp["x"], net["N"])
    t0 = time.time()
    for _ in range(3):
        F = nfd.rhs(cn, x); Jn = nfd.jac(cn, x); np.linalg.solve(Jn, -F)
    newton = (time.time() - t0) / 3
    t0 = time.time(); np.linalg.eig(rc.K * Jn); eigv = time.time() - t0
    return dict(newton_iteration_s=newton, eig_with_vectors_s=eigv)


def archive_size_measure(tmp):
    """Representative permanent archives: Stage 1 (expected schema at 0.0625 ms, 60 s) and a Stage-3 record of
    coefficients, summaries and 10-ms decimated filtered rates (82 x 30,000)."""
    c = dict(kind="cycle", mu=4.0, amp_over_R=2.0, dt=6.25e-5, T=60.0)
    ex = s1.expected_schema(c)
    arr = {k: np.zeros(v["shape"], dtype=v["dtype"]) for k, v in ex.items()}
    b1 = os.path.join(tmp, "s1"); rs.save_archive(b1, dict(c="x"), arr, ex, {}, {})
    s3 = dict(rate10ms=np.zeros((82, 30_000)), coef=np.zeros((3, 2, 2, 82, 11), complex), plv=np.zeros((2, 82, 82)), stats=np.zeros((82, 64)))
    b3 = os.path.join(tmp, "s3"); rs.save_archive(b3, dict(c="y"), s3, rs.schema(s3), {}, {})
    return dict(stage1_record_bytes=os.path.getsize(b1 + ".npz"), stage3_record_bytes=os.path.getsize(b3 + ".npz"))


def forecast(tm, s1c, pair, alg, sizes):
    nat = 20.8e-6 * 1.2; lin = 31.2e-6 * 1.2; iso = 0.25e-6 * 1.2           # first-preflight unit costs with a 20% margin
    s1_int = sum(rc.steps(c["T"], c["dt"]) for c in rq.stage1()) * iso
    s1_an = 18 * s1c["analyze_cycle_s"] + 24 * s1c["analyze_probe_s"] + 18 * 0.5
    s1 = s1_int + s1_an + 60 * 0.2
    branches = 6 * 2 * 2
    s2 = (branches * 64 * (8 * alg["newton_iteration_s"] + alg["eig_with_vectors_s"]) + 144 * (8 * alg["newton_iteration_s"] + alg["eig_with_vectors_s"])
          + 180 * 112 * 0.0008 * 1.2 + branches * 5 * 0.024 * 1.2 + 180 * 0.5)
    auto, ctrl, sub = rq.stage3()
    s3_int = (sum(rc.steps(c["T"], c["dt"]) for c in auto + ctrl) + sum(rc.steps(c["T_max"], c["dt"]) for c in sub)) * nat
    s3_ext = (len(auto) + len(ctrl) + len(sub)) * tm["auto_extraction_s"] * 1.5
    s3 = s3_int + s3_ext + 80 * 2.0
    jobs = rq.stage4()
    s4_int = sum(rc.steps(c["T"], c["dt"]) for c in jobs) * lin
    s4 = s4_int + 4 * (pair["pair_extraction_s"] + pair["pair_build_s"] * 0) + 8 * 8.27 * (0.56 + 2 * 0.51) + 2 * 60.0
    stage0 = PRIOR_STAGE0_S + tm["this_run_s"]
    total = s1 + s2 + s3 + s4 + CAPS["summary_reserve_s"] + stage0
    pair_el = max(rc.steps(2100, 2.5e-4), rc.steps(2100, 1.25e-4)) * lin + pair["pair_extraction_s"] + 8.27 * 2 * (0.56 + 2 * 0.51)
    elapsed = s1 + s2 + s3 / 2 + 4 * pair_el + 2 * 60 + CAPS["summary_reserve_s"] + stage0
    out_bytes = 60 * sizes["stage1_record_bytes"] + 80 * sizes["stage3_record_bytes"] + 8 * 50e6 + 0.2e9 + 0.1e9
    return dict(stage0_s=stage0, stage1_s=s1, stage2_bound_s=s2, stage3_s=s3, stage3_integration_s=s3_int, stage4_s=s4, stage4_integration_s=s4_int,
                summary_reserve_s=CAPS["summary_reserve_s"], processing_total_s=total, elapsed_total_s=elapsed, stage4_pair_elapsed_s=pair_el,
                permanent_output_bytes=out_bytes, stage4_pair_scratch_bytes=pair["pair_array_bytes"], stage4_pair_peak_rss_bytes=pair["pair_peak_rss_bytes"],
                assumptions="unit integration costs from the first preflight +20%; Stage-2 bound 24 branches x 64 steps x (8 Newton + eig) + 144 bisections; "
                            "Stage-3 extraction 1.5x the measured synthetic record; Stage-4 pair extraction measured on 4 nodes and scaled to 82; "
                            "Stage-4 I/O = write + two hashes of 8.27 GB per job; permanent Stage-4 50 MB/job, Stage-2 0.2 GB, ledgers 0.1 GB",
                fits=dict(processing=total <= CAPS["processing_s"], elapsed=elapsed <= CAPS["elapsed_s"], stage1=s1 <= 600, stage2=s2 <= 3600,
                          output=out_bytes <= CAPS["output_bytes"], scratch=pair["pair_array_bytes"] <= CAPS["scratch_bytes"],
                          rss=pair["pair_peak_rss_bytes"] <= CAPS["rss_bytes"]))


def main():
    t_wall, t_cpu = time.time(), time.process_time()
    if os.path.exists(OUT) and os.listdir(OUT):
        raise SystemExit(f"refusing to run: {OUT} is not empty")
    os.makedirs(OUT, exist_ok=True)
    threads = rs.enforce_threads()
    p0 = pins()
    commit = os.popen(f"git -C '{rc.ROOT}' rev-parse HEAD").read().strip()
    dirty = os.popen(f"git -C '{rc.ROOT}' status --porcelain manuscript/code/ping/r1_*.py").read().strip()
    ph = {}
    t0 = time.time(); store_regressions(); ph["store_regressions_s"] = time.time() - t0
    t0 = time.time(); observation_fixtures(); ph["observation_fixtures_s"] = time.time() - t0
    t0 = time.time(); S, cases, s1c = stage1_fixtures(); ph["stage1_fixtures_s"] = time.time() - t0
    t0 = time.time(); segmentation_and_default(S); ph["segmentation_default_s"] = time.time() - t0
    net = rc.network()
    t0 = time.time(); alg = algebra_costs(net, S); ph["algebra_costs_s"] = time.time() - t0
    tmp = tempfile.mkdtemp(prefix="r1_s0b_size_")
    try:
        sizes = archive_size_measure(tmp)
    finally:
        shutil.rmtree(tmp)
    # re-measure the corrected autonomous extraction on a synthetic 300-s record (one record, both windows/cadences)
    t0 = time.time(); auto_ext = _auto_extraction(net); ph["auto_extraction_s"] = time.time() - t0
    t0 = time.time(); pair = pair_extraction_measure(net); ph["pair_measure_s"] = time.time() - t0
    tm = dict(auto_extraction_s=auto_ext, this_run_s=time.time() - t_wall)
    fc = forecast(tm, s1c, pair, alg, sizes)
    p1 = pins()
    flag("P1_pins_unchanged_during_run", p0 == p1, "all source/input hashes equal before and after")
    manifest = [{k: (v if k != "x0" or isinstance(v, dict) else rc.sha_bytes(np.asarray(v, float).tobytes())) for k, v in c.items()} for c in cases]
    passed = all(c["passed"] for c in LEDGER)
    rec = dict(release="37d2cc7", review="cf02001", code_commit=commit, code_dirty=bool(dirty), threads=threads, tolerances=TOL, simulated=SIM,
               remaining_allowance_before=REMAIN, checks=LEDGER, n_checks=len(LEDGER), n_failed=sum(not c["passed"] for c in LEDGER), pass_all=passed,
               stage1_manifest=manifest, stage1_costs=s1c, algebra_costs=alg, archive_sizes=sizes, pair=pair, forecast=fc, phases=ph, pins=p0,
               environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform()),
               cost=dict(wall_s=time.time() - t_wall, cpu_s=time.process_time() - t_cpu, peak_rss_bytes=rs.rss_bytes()))
    with open(os.path.join(OUT, "stage0b_preflight.json"), "x") as fh:
        json.dump(rec, fh, indent=1, allow_nan=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else (repr(o) if isinstance(o, complex) else str(o)))
    print(json.dumps(dict(pass_all=passed, failed=[c["id"] for c in LEDGER if not c["passed"]], simulated=SIM, forecast=fc, cost=rec["cost"]), indent=1, default=str))
    return 0 if passed else 1


def _auto_extraction(net):
    N = net["N"]; W = net["W"]; G = 7.2; p = np.full(N, 373.6); m = 0.52
    t05 = ro.times(600_000, 5e-4); t1 = ro.times(300_000, 1e-3); traw = ro.times(2_400_000, 1.25e-4)
    ph = np.linspace(0, 2 * np.pi, N, endpoint=False)[:, None]
    r = 0.5 + 0.01 * np.sin(2 * np.pi * 0.05 * t05 + ph); zp = 0.3 * np.exp(1j * (2 * np.pi * 40.2 * t1 + ph))
    raw = 0.5 + 0.05 * np.sin(2 * np.pi * 40.2 * traw + ph)
    w0 = time.time()
    X = ro.drive(r, p, W, G, m); norm = ro.mask(t05, 100, 300)
    for i in range(N):
        b, mu = ro.bold(X[i], norm, 5e-4)
        for lo, hi in ((100.0, 200.0), (200.0, 300.0)):
            for y in (r[i], X[i], b):
                a05, a1 = ro.windowed_pair(y, lo, hi); ro.band(a05, 5e-4); ro.band(a1, 1e-3); ro.e_cadence(a05, a1); ro.e_step(a05, a05 * (1 + 1e-9), 5e-4)
            ro.carrier_frequency(raw[i], 1.25e-4, lo, hi, zp[i], 1e-3)
    for lo, hi in ((100.0, 200.0), (200.0, 300.0)):
        ro.phase_stats(zp[:, ro.mask(t1, lo, hi)])
    return time.time() - w0


if __name__ == "__main__":
    sys.exit(main())
