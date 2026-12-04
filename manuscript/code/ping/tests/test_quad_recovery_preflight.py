"""Preflight of the saved-trajectory quadratic recovery (network82_quad_recovery.py; release 85db5a1). No neural
integration. One worker, BLAS threads 1. Synthetic checks: coefficient algebra (cubic remainder for the full map and
the sigmoid-only sensitivity, full Re(g20 z^2) convention), analytic difference tone, independent small-network drive
and BOLD with region-dependent coefficients and incoming-region mixing, filter initialization and continuity,
timestamps and exact decimation, constant control, covariance identity, refusals. Saved data: a bounded slice of the
12.5-us record (first 200 s) for the first-order processing check (labeled, not a recovery result) and timing.
Writes the record to the path given; exits nonzero on any failure."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import json, sys, time, resource
import numpy as np
from scipy.signal import lfilter
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import network82_quad_recovery as qr, network82_het as h, network82_auto as au, nodes, hemodynamics as hd


def main(record):
    t_all = time.time(); src0 = qr.sources()
    res = dict(checks={}, timing={}, env={v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}, sources_before=src0, pins=qr.pins())
    def check(name, ok, **kw):
        res["checks"][name] = dict(status="pass" if ok else "FAIL", **kw); print(name, res["checks"][name]["status"], kw if kw else "", flush=True)
    R, Rs, net, _, _ = h.setup(au.GS[qr.GTAG], qr.ALPHA)
    co = qr.coefficients(R, Rs)
    res["coefficients"] = dict(kappa=dict(min=float(co["kappa"].min()), median=float(np.median(co["kappa"])), max=float(co["kappa"].max())),
                               kappa_state_median=float(np.median(co["kappa_state"])), kappa_sig_median=float(np.median(co["kappa_sig"])),
                               abs_g20_median=float(np.median(np.abs(co["g20"]))), hv=co["hv"], h20v=[co["h20v"].real, co["h20v"].imag],
                               provenance="continued x0_i, q_i from network82_het.setup(3G*, alpha=0); frozen Hopf h11, h20 from its base reduction; P2 sigmoid derivatives at v0_i")

    # ---------------- algebra
    L = nodes._NMM1_LV[0]; hv, h20v = co["hv"], co["h20v"]
    ratios = dict(full=[], sigmoid_only=[], half_g20=[])
    for i in (0, 41, 81):
        v0, qv = co["v0"][i], co["qv"][i]; r0, d1, d2, _ = nodes._sig_derivs(v0, nodes.V0_P2)
        for nm in ratios:
            errs = []
            for eps in (1.0, 0.5):
                e_ = []
                for ph in (0.2, 0.9, 1.6):
                    z = eps * np.exp(1j * ph)
                    if nm == "sigmoid_only":
                        exact = nodes.sigmoid(v0 + 2 * (qv * z).real, nodes.V0_P2)
                        approx = r0 + 2 * (Rs[i]["g1"] * z).real + co["kappa_sig"][i] * abs(z) ** 2 + (co["g20_sig"][i] * z ** 2).real
                    else:
                        exact = nodes.sigmoid(v0 + 2 * (qv * z).real + hv * abs(z) ** 2 + (h20v * z ** 2).real, nodes.V0_P2)
                        g = co["g20"][i] * (0.5 if nm == "half_g20" else 1.0)
                        approx = r0 + 2 * (Rs[i]["g1"] * z).real + co["kappa"][i] * abs(z) ** 2 + (g * z ** 2).real
                    e_.append(abs(exact - approx))
                errs.append(max(e_))
            ratios[nm].append(errs[0] / errs[1])
    check("algebra_full_map_cubic_remainder", all(6 < r < 10 for r in ratios["full"]), ratios=ratios["full"])
    check("algebra_sigmoid_only_cubic_remainder", all(6 < r < 10 for r in ratios["sigmoid_only"]), ratios=ratios["sigmoid_only"])
    check("algebra_halved_g20_breaks_order", all(r < 5 for r in ratios["half_g20"]), ratios=ratios["half_g20"])
    check("algebra_parts_sum", np.allclose(co["kappa"], co["kappa_state"] + co["kappa_sig"], rtol=0, atol=1e-20) and np.allclose(co["g20"], co["g20_state"] + co["g20_sig"], rtol=0, atol=1e-20))

    # ---------------- analytic difference tone
    dt = 1e-3; T = 1_000_000; t = (np.arange(T) + 1) * dt
    a1, a2, f1, f2 = 0.7, 0.4, 32.30, 32.25
    z = (a1 * np.exp(2j * np.pi * f1 * t) + a2 * np.exp(2j * np.pi * f2 * t))[None, :]
    z0 = np.array([a1 + a2 + 0j]); kap = np.array([2.8e-7]); g20 = np.array([2.0e-6 + 0.5e-6j])
    c = qr.correction(z, z0, kap, g20, dt)[0]
    P = au.nc.band_variance(c[100_000:], dt); expect = (kap[0] * 2 * a1 * a2) ** 2 / 2
    check("difference_tone_band_power", abs(P / expect - 1) < 2e-3, measured=P, expected=expect)

    # ---------------- independent small-network drive and BOLD
    N3 = 3; W3 = np.array([[0, .5, .2], [.3, 0, .1], [.4, .6, 0]]); G3 = 0.8; m3 = np.array([0.5, 0.5, 0.5]); par3 = np.array([354.4, 354.6, 354.9])
    net3 = dict(W=W3, G=G3, m=m3, N=N3, par=par3, name="NMM1")
    rng = np.random.default_rng(5); Ts = 200_000
    zz = 1.0 * np.exp(1j * (2 * np.pi * np.array([[32.2], [32.25], [32.3]]) * (np.arange(Ts) + 1) * dt + rng.uniform(0, 6, (3, 1))))
    kap3 = np.array([2.7e-7, 2.8e-7, 2.9e-7]); g3 = np.array([2e-6, 1.9e-6 + 1e-7j, 2.1e-6])
    r1 = 0.5 + 1e-3 * np.sin(2 * np.pi * 0.03 * (np.arange(Ts) + 1) * dt)[None, :] * np.array([[1], [2], [3]])
    r2 = r1 + qr.correction(zz, zz[:, 0] * 0 + 1, kap3, g3, dt)
    ser, mus, Wn = qr.observe(r2, R, net3, dt, 20.0, 80.0)
    M = au.sd.drive_constants(dict(R["pt"], par=float(R["pt"]["par"])))[0]
    tt = (np.arange(Ts) + 1) * dt; norm = (tt >= 20 - 1e-12) & (tt < 180 - 1e-12)
    worst = 0.0
    for i in range(N3):
        X = (M * r2[i] + par3[i] - G3 * (W3[i] @ m3) + G3 * sum(W3[i, j] * r2[j] for j in range(N3))) / R["ts"]
        u = X / X[norm].mean(); b = hd.linear_exact(u - 1, dt)
        worst = max(worst, float(np.max(np.abs(ser[("drive", "full")][i] - u))), float(np.max(np.abs(ser[("bold", "full")][i] - b))))
    check("independent_drive_and_bold_with_mixing", worst < 1e-12, max_abs=worst)
    # streaming coefficients (memory repair): amplitudes, difference amplitudes and the 2/1-ms cadence term
    o1_ = qr.observe_record(r2, R, net3, dt, 20.0, 80.0); C1, sc1 = o1_['coeffs'], o1_['scale']
    r2b = r2 * (1 + 1e-4 * np.sin(2 * np.pi * 0.04 * tt))[None, :]
    serb, _, _ = qr.observe(r2b, R, net3, dt, 20.0, 80.0); Cb = qr.observe_record(r2b, R, net3, dt, 20.0, 80.0)['coeffs']
    r2c = r2[:, 1::2]; ser2, _, W2n = qr.observe(r2c, R, net3, 2e-3, 20.0, 80.0); C2 = qr.observe_record(r2c, R, net3, 2e-3, 20.0, 80.0)['coeffs']
    wst = 0.0
    for key in ser:
        for w, wm in Wn.items():
            for i in range(N3):
                a1_ = au.nfu.band_amp(ser[key][i][wm], dt); a2_ = qr.amp(C1[key][w][i], sc1)
                d1_ = au.nfu.band_amp(serb[key][i][wm] - ser[key][i][wm], dt); d2_ = qr.amp(Cb[key][w][i] - C1[key][w][i], sc1)
                e1_ = qr.hann_e(ser2[key][i][W2n[w]], ser[key][i][wm], 2e-3, dt); e2_ = qr.cadence_amp(C2[key][w][i], C1[key][w][i], int(80.0 / 2e-3), int(80.0 / dt), sc1)
                wst = max(wst, abs(a1_ - a2_) / max(a1_, 1e-300), abs(d1_ - d2_) / max(d1_, 1e-300), abs(e1_ - e2_) / max(e1_, 1e-300))
    check("streaming_coefficients_equal_series_amplitudes", wst < 1e-9, max_rel=wst)

    # ---------------- filter initialization and continuity
    cst = qr.lowpass_from(np.full(5000, 3.7), 3.7, dt)
    x = rng.normal(size=20000); cf = au.nc.butter2_lowpass(au.nc.AA_CUTOFF_HZ, dt); bb, aa = cf[:3], np.r_[1.0, cf[3:]]
    y1, zf = lfilter(bb, aa, x[:7000], zi=au.nc.filter_init(cf, x[0] * 0 + 1.0)); y2, _ = lfilter(bb, aa, x[7000:], zi=zf)
    check("filter_steady_initialization", float(np.max(np.abs(cst - 3.7))) < 1e-13, max_abs=float(np.max(np.abs(cst - 3.7))))
    check("filter_chunk_continuity", np.allclose(np.r_[y1, y2], qr.lowpass_from(x, 1.0, dt), rtol=0, atol=1e-14))

    # ---------------- timestamps and decimation
    Tz = 4000; tz = (np.arange(Tz) + 1) * 1e-3; tr = (np.arange(2 * Tz) + 1) * 5e-4
    arr = dict(zc=(tz + 0j)[None, :].repeat(2, 0), r=np.stack([np.tile(tr, (2, 1)), np.tile(tr, (2, 1))]))
    meta = dict(initial=dict(z=[[0.0, 0.0], [0.0, 0.0]]))
    co0 = dict(kappa=np.zeros(2), g20=np.zeros(2, complex), kappa_sig=np.zeros(2), g20_sig=np.zeros(2, complex))
    a_ = qr.recovered_rates(arr, meta, co0, "full"); b_ = qr.recovered_rates(arr, meta, co0, "full", every=2)
    check("decimation_1ms_and_2ms", np.allclose(a_[0], tz) and np.allclose(b_[0], tz[1::2]) and np.isclose(b_[0][0], 2e-3))

    # ---------------- constant control and covariance identity
    # revised after the first outcome: the frozen native-step recurrence (80 steps per 1-ms sample) accumulates
    # rounding of order 1e-9 relative; the in-band amplitude, which enters E_const, is the quantity checked
    k = qr.const_control(0.5, 0.5, 1e-7, 1e-7, 1.25e-5, 200_000)
    check("constant_control_steady", float(np.ptp(k)) < 1e-8 and au.nfu.band_amp(k[100_000:], 1e-3) < 1e-12, ptp=float(np.ptp(k)), band_amp=au.nfu.band_amp(k[100_000:], 1e-3))
    k2 = qr.const_control(0.5, 0.49, 1e-7, 2e-7, 1.25e-5, 200_000)
    check("constant_control_transient_from_initialization", float(np.ptp(k2)) > 1e-3 and abs(k2[-1] - (0.5 + 1e-7)) < 1e-8, final=float(k2[-1]))
    yF = rng.normal(size=100_000); yL = 0.7 * yF + rng.normal(size=100_000)
    PF, PL, PD = (au.nc.band_variance(v, dt) for v in (yF, yL, yF - yL))
    F_, f_, s_ = qr.nfu.hann_coeffs(yL, dt); Fd, _, _ = qr.nfu.hann_coeffs(yF - yL, dt)
    cov = float(s_ * np.sum(np.real(F_ * np.conj(Fd))))
    check("covariance_identity", abs(PF - (PL + PD + 2 * cov)) / PF < 1e-10, residual=abs(PF - (PL + PD + 2 * cov)) / PF)

    # ---------------- refusals
    def refuses(fn, word):
        try:
            fn(); return False
        except RuntimeError as e:
            return word in str(e)
    Rs_bad = [dict(S) for S in Rs]; Rs_bad[3]["g1"] = Rs_bad[3]["g1"] * (1 + 1e-9)
    check("refuses_changed_first_order_coefficient", refuses(lambda: qr.coefficients(R, Rs_bad), "first-order coefficient"))
    check("refuses_unknown_variant", refuses(lambda: qr.variant(co, "envelope_only"), "unknown"))
    # revised: the first test used 2-s and 1.5-s windows with no in-band bins, so both grids were empty
    check("refuses_cadence_grid_mismatch", refuses(lambda: qr.hann_e(np.zeros(100_000), np.zeros(150_000), 2e-3, 1e-3), "cadence"))
    # revised after run 3: windows must share their start time (as the [100, 1100) and [1100, 2100) masks do on the
    # 2-ms and 1-ms grids); a one-sample offset gave 2.2e-4, aligned windows give ~1e-18
    check("cadence_check_zero_for_identical_signal", qr.hann_e(np.sin(2 * np.pi * 0.05 * np.arange(1, 100_001) * 2e-3), np.sin(2 * np.pi * 0.05 * np.arange(2, 200_002) * 1e-3), 2e-3, 1e-3) < 1e-12)
    t2g, W2g, _ = au.grid(1_050_000, 2e-3, 100.0, 1000.0); t1g, W1g, _ = au.grid(2_100_000, 1e-3, 100.0, 1000.0)
    check("cadence_window_masks_share_start", all(np.isclose(t2g[W2g[w]][0], t1g[W1g[w]][0]) for w in ("W1", "W2")))

    # ---------------- bounded saved slice: first-order processing check (12.5-us record, 0-200 s)
    t0 = time.time()
    inputs = qr.load_inputs()
    res["timing"]["load_and_hash_s"] = time.time() - t0
    a12, m12 = inputs["us12p5"]
    n = 200_000
    t1 = time.time()
    zc = np.asarray(a12["zc"][:, :n]); z0 = qr.z0_of(m12)
    r1_saved = np.asarray(a12["r"][1, :, 1:2 * n:2])
    g1 = np.array([S["g1"] for S in Rs]); r0 = np.array([S["r0"] for S in Rs])
    raw = r0[:, None] + 2 * np.real(g1[:, None] * zc)
    recon = np.array([qr.lowpass_from(raw[i], r0[i], 1e-3) for i in range(82)])
    wsl = slice(100_000, 200_000)
    disc = [au.nfu.band_amp(recon[i][wsl] - r1_saved[i][wsl], 1e-3) for i in range(82)]
    Ssl = [au.nfu.band_amp(r1_saved[i][wsl], 1e-3) for i in range(82)]
    res["first_order_processing_check"] = dict(label="processing check on 100-200 s of the saved 12.5-us record, not a recovery result",
                                               band_discrepancy_amp=dict(median=float(np.median(disc)), max=float(np.max(disc))),
                                               saved_SL1_band_amp=dict(median=float(np.median(Ssl)), max=float(np.max(Ssl))))
    check("first_order_reconstruction_finite", bool(np.all(np.isfinite(disc))), **res["first_order_processing_check"]["band_discrepancy_amp"])
    zero = qr.recovered_rates(a12, m12, co0 | dict(kappa=np.zeros(82), g20=np.zeros(82, complex)), "full", sl_slice=n)
    check("zero_coefficients_reproduce_saved_channel", np.array_equal(zero, r1_saved))
    t2 = time.time()
    for name in qr.VARIANTS:
        rr_ = qr.recovered_rates(a12, m12, co, name, sl_slice=n)
        ser, _, _ = qr.observe(rr_, R, net, 1e-3, 50.0, 75.0)
    per_sample = (time.time() - t2) / (2 * n)
    res["timing"]["slice_processing_s"] = time.time() - t1
    T_full = 2_100_000
    # full analysis: 2 variants x (12.5-us + 25-us + 2-ms + constant) observations, plus PING once, plus FC/coefficients
    fc_s = per_sample * T_full * (2 * 3.5 + 1) * 1.5
    res["forecast_full_analysis"] = dict(per_variant_per_sample_s=per_sample, forecast_s=fc_s, forecast_h=fc_s / 3600,
                                         memory_note="per observation: rates (82 x 2.1e6 float64, 1.4 GB), long-range term (1.4 GB), five series (7 GB); peak estimated 15-25 GB",
                                         proposed_budget=dict(workers=1, elapsed_h=2.0, output_GB=16.0, rss_GB=40.0))
    res["timing"]["total_s"] = time.time() - t_all
    res["peak_rss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    res["sources_after"] = qr.sources()
    check("sources_unchanged", res["sources_after"] == src0)
    res["all_pass"] = all(c["status"] == "pass" for c in res["checks"].values()); res["overall"] = "pass" if res["all_pass"] else "FAIL"
    os.makedirs(os.path.dirname(record), exist_ok=True)
    json.dump(au.ck._clean(res), open(record, "w"), indent=1, default=str)
    return res["all_pass"]


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
