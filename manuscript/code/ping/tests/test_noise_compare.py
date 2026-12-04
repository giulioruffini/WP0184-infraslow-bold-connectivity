"""Checks for noise_compare.py (protocol notes/2026-10-10_kaiti_noise_compare).

Run from manuscript/code/ping with the TN0486 venv:  ../.venv/bin/python tests/test_noise_compare.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import noise_compare as nc, ou_pilot as op

PTS = {(m, r): nc.setup_point(m, r, 0.3 if r == "fixed" else 0.1) for m in ("NMM1", "NMM2") for r in ("fixed", "osc")}


def python_reference(pt, sigma, dt, dW, nburn, every):
    """Plain NumPy Heun for PING, SL, full Jacobian and stable subspace on the same increments, with the
    six rate components filtered by scipy.signal.lfilter (same coefficients and initial states)."""
    from scipy.signal import lfilter
    node = pt["node"]; par = pt["par"]
    L = op.noise_vector(pt["name"], pt["x_eq"].size) * sigma
    x, z = nc.initial_states(pt); x = x.copy()
    b = np.vdot(pt["m"]["p"], L); lam, c1 = pt["lam"], pt["c1"]
    y = np.zeros_like(x); w = np.zeros(x.size - 2)
    Bc = pt["U"].T @ (pt["Qs"] @ L); A_s = pt["A_s"]; J = pt["J"]
    f = lambda zz: lam * zz + c1 * abs(zz) ** 2 * zz
    rc = pt["rc"]; full = pt["regime"] == "fixed"
    comps, raw = [], []
    for k, d in enumerate(dW):
        f0 = node["rhs"](x, par); xp = x + f0 * dt + L * d; x = x + 0.5 * (f0 + node["rhs"](xp, par)) * dt + L * d
        h0 = f(z); zp = z + h0 * dt + b * d; z = z + 0.5 * (h0 + f(zp)) * dt + b * d
        if full:
            g0 = J @ y; yp = y + g0 * dt + L * d; y = y + 0.5 * (g0 + J @ yp) * dt + L * d
        v0 = A_s @ w; wp = w + v0 * dt + Bc * d; w = w + 0.5 * (v0 + A_s @ wp) * dt + Bc * d
        rnow = nc.sc.rate_of(node, x)[0]
        r1 = pt["r_eq"] + 2 * (rc["g1"] * z).real
        r2 = r1 + rc["s11"] * abs(z) ** 2 + (rc["g20"] * z ** 2).real
        comps.append([rnow, r1, r2, pt["a"] @ (pt["U"] @ w), pt["a"] @ y if full else 0.0,
                      nc.sc.rate_of(node, pt["x_eq"] + y)[0]])
        raw.append((rnow, z, np.vdot(pt["m"]["p"], x - pt["x_eq"])))
    comps = np.array(comps)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt * pt["ts"])
    init = (pt["r_eq"], pt["r_eq"], pt["r_eq"], 0.0, 0.0, pt["r_eq"])
    filt = np.array([lfilter(coef[:3], [1, coef[3], coef[4]], comps[:, c], zi=nc.filter_init(coef, init[c]))[0]
                     for c in range(6)])
    idx = [k for k in range(len(dW)) if k + 1 - nburn >= 0 and (k + 1 - nburn) % every == 0]
    return raw, filt, idx


def test_identical_increments_and_chunks():
    for (m, r), pt in PTS.items():
        dt = nc.DT[m]; ts = pt["ts"]
        n = 3000; nburn, every = 1000, 200
        dW = np.random.default_rng(1).standard_normal(n) * np.sqrt(dt)
        sigma = 2 * nc.SIGMA0[m]
        raw, filt, idx = python_reference(pt, sigma, dt, dW, nburn, every)
        for chunk in (10 ** 6, 777):
            pos = {"k": 0}
            def inc(mm):
                out = dW[pos["k"]:pos["k"] + mm]; pos["k"] += mm; return out
            o = nc.run_pair(pt, sigma, dt, nburn * dt * ts, (n - nburn) * dt * ts, every * dt * ts, increments=inc, chunk=chunk)
            assert np.allclose(o["r"], [raw[k][0] for k in idx], rtol=1e-11, atol=1e-14), (m, r)
            assert np.allclose(o["z"], [raw[k][1] for k in idx], rtol=1e-11, atol=1e-14), (m, r)
            assert np.allclose(o["zeta"], [raw[k][2] for k in idx], rtol=1e-9, atol=1e-12), (m, r)
            for c, name in enumerate(nc.FILTERED):
                if name in o["filtered"]:
                    assert np.allclose(o["filtered"][name], filt[c, idx], rtol=1e-9, atol=1e-13), (m, r, name)
            assert len(o["t"]) == (n - nburn) // every + 1 and abs(o["t"][0] - nburn * dt * ts) < 1e-12


def test_zero_noise():
    for (m, r), pt in PTS.items():
        dt = nc.DT[m]; ts = pt["ts"]
        o = nc.run_pair(pt, 0.0, dt, 1000 * dt * ts, 2000 * dt * ts, 500 * dt * ts, increments=lambda mm: np.zeros(mm))
        if r == "fixed":
            assert np.max(np.abs(o["r"] - pt["r_eq"])) < 1e-9 and np.max(np.abs(o["z"])) == 0
            assert np.max(np.abs(o["filtered"]["linear"])) == 0 and np.max(np.abs(o["filtered"]["stable"])) == 0
            assert np.allclose(o["filtered"]["PING"], pt["r_eq"], rtol=1e-9)
        else:
            assert np.allclose(np.abs(o["z"]), pt["R"], rtol=1e-6)        # z0 = R is the SL cycle


def test_rejections():
    pt = PTS[("NMM2", "fixed")]; dt = nc.DT["NMM2"]; ts = pt["ts"]
    good = dict(increments=lambda mm: np.zeros(mm))
    def expect(exc, *a, **k):
        try:
            nc.run_pair(*a, **k)
        except exc:
            return
        raise AssertionError(f"{exc.__name__} not raised")
    expect(ValueError, pt, 0.0, dt, 0.0, 10 * dt * ts, dt * ts, **good)                  # zero burn-in
    expect(ValueError, pt, 0.0, dt, 1.5 * dt * ts, 10 * dt * ts, dt * ts, **good)        # off-grid burn
    expect(ValueError, pt, 0.0, dt, dt * ts, 10 * dt * ts, 3 * dt * ts, **good)          # retained not multiple of store
    expect(ValueError, pt, 0.0, dt, dt * ts, 10 * dt * ts, dt * ts)                      # neither increments nor rng
    expect(ValueError, pt, 0.0, dt, dt * ts, 10 * dt * ts, dt * ts, increments=lambda mm: np.zeros(mm - 1))
    expect(ValueError, pt, 0.0, dt, dt * ts, 10 * dt * ts, dt * ts, chunk=0, **good)          # chunk 0
    expect(ValueError, pt, 0.0, dt, dt * ts, 10 * dt * ts, dt * ts, z0=complex(np.nan, 0), **good)
    for bad in (("NMM3", "fixed"), ("NMM1", "drift")):
        try:
            nc.setup_point(*bad, 0.3)
            raise AssertionError("bad model/regime accepted")
        except ValueError:
            pass
    try:                                             # guard: non-finite state or non-positive MPR rate
        nc.run_pair(pt, 1e7, dt, 10 * dt * ts, 1000 * dt * ts, 10 * dt * ts, rng=np.random.default_rng(0))
        raise AssertionError("guard not triggered")
    except FloatingPointError:
        pass


def test_metadata_and_filter():
    pt = PTS[("NMM1", "osc")]; dt = nc.DT["NMM1"]; ts = pt["ts"]
    x0 = pt["x_eq"] + 1e-3; z0 = 0.5 + 0.25j
    o = nc.run_pair(pt, 0.0, dt, 10 * dt * ts, 10 * dt * ts, 10 * dt * ts, increments=lambda mm: np.zeros(mm), x0=x0, z0=z0)
    assert np.allclose(o["x_init"], x0) and o["z_init"] == [0.5, 0.25]
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt * ts)
    g = nc.butter2_gain2(coef, [0.01, 0.1, 500.0], dt * ts)
    assert abs(g[0] - 1) < 1e-8 and abs(g[1] - 1) < 2e-7 and g[2] < 1e-7
    assert o["filter"]["cutoff_hz"] == nc.AA_CUTOFF_HZ and len(o["filter"]["coefficients"]) == 5


def test_transfer_split():
    for pt in PTS.values():
        f = np.linspace(0.01, 0.1, 7)
        F, C, S = nc.transfer_split(pt, f)
        assert np.max(np.abs(F - C - S) / np.abs(F)) < 1e-10
        Ff, Cf, Sf = nc.transfer_split(pt, f, aa_dt_s=nc.DT[pt["name"]] * pt["ts"])   # filter gain carried
        g2 = np.abs(Ff / F) ** 2
        assert np.all(np.abs(g2 - 1) < 1e-6)    # passband; ~1e-9 excess is coefficient rounding
        assert np.allclose(Cf / C, Ff / F) and np.allclose(Sf / S, Ff / F)
    f = np.fft.rfftfreq(100000, 1e-3)                                  # 100 s half-open record
    sel = f[nc.band_bins(f)]
    assert sel.size == 10 and abs(sel[0] - 0.01) < 1e-12 and abs(sel[-1] - 0.1) < 1e-12


def test_band_variance_known_signals():
    dt = 1e-3; t = np.arange(0, 400.0, dt)
    for f0, A in ((0.0531, 0.7), (0.0777, 1.3)):                      # off-bin tones inside the band
        y = A * np.sin(2 * np.pi * f0 * t + 0.3)
        assert abs(nc.band_variance(y, dt) / (A ** 2 / 2) - 1) < 0.02
    carrier = 50.0 * np.sin(2 * np.pi * 32.257 * t + 0.1)             # leakage of a large carrier
    assert nc.band_variance(carrier, dt) < 1e-10 * 50.0 ** 2
    rng = np.random.default_rng(3); wn = rng.standard_normal(t.size)  # white: density 2*dt*var
    v = nc.band_variance(wn, dt); expect = 2 * dt * 1.0 * 0.09
    assert abs(v / expect - 1) < 0.1


if __name__ == "__main__":
    for f in (test_transfer_split, test_metadata_and_filter, test_band_variance_known_signals, test_rejections, test_zero_noise,
              test_identical_increments_and_chunks):
        f(); print(f.__name__, "ok")
