"""Full-duration analysis tools (network_full.py): storage cadence, windows, cadence error, carrier template,
applicability, injections, constant floor."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import network_full as nf_, network_compare as nk, network_fields as nfd, noise_compare as nc


def test_store_s_decimation_reproduces_1ms():
    R = nk.reduced_setup("NMM1", "osc_noise")
    net = nfd.make_network("NMM1", nk.MOTIFS["chain"], nk.G_NONZERO["NMM1"], np.full(3, R["a0"]), R["pt"]["par"])
    init = nk.initial_conditions(R, net, 401)
    dt = 2.5e-6; n = int(round(0.01 / dt))
    dW = np.random.default_rng(0).standard_normal((n, 3)) * np.sqrt(dt)
    def src():
        k = {"n": 0}
        def f(m, agg):
            a = dW[k["n"]:k["n"] + m]; k["n"] += m; return a
        return f
    a = nk.run_network(R, net, nc.SIGMA0["NMM1"], dt, 0.004, 0.006, src(), 1, init)
    b = nk.run_network(R, net, nc.SIGMA0["NMM1"], dt, 0.004, 0.006, src(), 1, init, store_s=5e-4)
    d = nf_.decimate(b)
    assert np.array_equal(d["t"], a["t"]) and np.array_equal(d["f"], a["f"]) and np.array_equal(d["zp"], a["zp"])
    assert np.array_equal(d["retained"], a["retained"]) and a["retained"].sum() == 6
    assert np.isclose(b["t"][0], 5e-4) and np.isclose(a["t"][0], 1e-3)


def test_hann_coefficients_and_cadence():
    t05 = 100.0 + np.arange(2_000_000) * 5e-4                      # window [100, 1100) on both grids
    y05 = np.sin(2 * np.pi * 0.05 * t05) + 3 * np.cos(2 * np.pi * 32.27 * t05)
    c, f, sc = nf_.hann_coeffs(y05, 5e-4)
    assert np.isclose(sc * np.sum(np.abs(c) ** 2), nc.band_variance(y05, 5e-4, nf_.BAND), rtol=1e-10)
    y1 = y05[0::2]                                                  # same timestamps at 1 ms
    assert nf_.e_cadence(y05, y1) < 1e-6 * nf_.band_amp(y1, 1e-3)
    assert f.size == 91


def test_template_and_applicability():
    dt = 1e-3; t = np.arange(1, 2_100_001) * dt
    f0 = 32.27; th = 2 * np.pi * f0 * t + 0.3
    y = 0.5 + 0.02 * np.cos(th) + 0.005 * np.sin(2 * th) + 0.001 * np.cos(3 * th)
    zeta = 30 * np.exp(1j * th)
    fit = (t >= 100) & (t < 2100)
    win = {"W1": (t >= 100) & (t < 1100), "W2": (t >= 1100) & (t < 2100)}
    ctrl, info = nf_.carrier_control(t, zeta, y, fit, win, 30.0, 2.5e-6, dt)
    assert info["K"] == 13 and abs(info["f_hz"] - f0) < 1e-9
    assert np.max(np.abs(ctrl - y)) < 1e-7 and all(v["applicable"] for v in info["applicability"].values())
    am = y + 0.02 * 0.05 * np.sin(2 * np.pi * 0.003 * t) * np.cos(th)                 # slow AM: block criterion
    _, i2 = nf_.carrier_control(t, zeta, am, fit, win, 30.0, 2.5e-6, dt)
    assert not i2["applicability"]["W1"]["block_ok"]
    wob = 30 * np.exp(1j * (th + 0.2 * np.sin(2 * np.pi * 0.02 * t)))                  # phase wobble
    _, i3 = nf_.carrier_control(t, wob, y, fit, win, 30.0, 2.5e-6, dt)
    assert not i3["applicability"]["W1"]["phase_ok"]
    _, i4 = nf_.carrier_control(t, zeta * 0.4, y, fit, win, 30.0, 2.5e-6, dt)
    assert not i4["applicability"]["W1"]["radius_ok"]
    slow = y + 1e-3 * np.sin(2 * np.pi * 0.05 * t)                                       # slow part must not disqualify
    _, i5 = nf_.carrier_control(t, zeta, slow, fit, win, 30.0, 2.5e-6, dt)
    assert i5["applicability"]["W1"]["fast_ok"]


def test_injection_identity_and_const_floor():
    dt = 1e-3; t = np.arange(1, 1_000_001) * dt + 99.0
    ctrl = 0.5 + 0.02 * np.cos(2 * np.pi * 32.27 * t)
    s = np.sin(2 * np.pi * 0.05 * t)
    r = nf_.injection(ctrl, s, 1e-6, 1e-4, dt)
    assert all(row["rel_error"] < 1e-6 for row in r["rows"]) and r["recovered_at_or_below_signal"]
    assert [row["level"] for row in r["rows"]][-1] == "signal"
    z = nf_.injection(ctrl, s, 0.0, 1e-4, dt)
    assert z["note"] and len(z["rows"]) == 1
    # constant control: the actual kernel recurrence, not a collapsed tail
    import noise_compare as nc_
    dti = 2.5e-5; n_out = 50
    y = nf_.const_rate_series(0.497, 0.4975, dti, dt, n_out)
    coef = nc_.butter2_lowpass(nc_.AA_CUTOFF_HZ, dti); st = nc_.filter_init(coef, 0.4975).copy()
    ref = []
    for k in range(n_out * 40):
        v = nc_._biquad.py_func(coef, st, 0.497)
        if (k + 1) % 40 == 0:
            ref.append(v)
    assert np.array_equal(y, np.array(ref))


def test_cached_integration_validation():
    import network_compare as nk_, network_checkpoint as ck_
    R = nk_.reduced_setup("NMM1", "osc_nonoise")
    m0 = 0.4978
    R_, net, xs, eq = ck_.build("NMM1", "osc_nonoise", "chain", True, dict(m_pooled=m0))
    init = nk_.initial_conditions(R_, net, 401)
    old = (nf_.B_BURN, nf_.B_WIN)
    nf_.B_BURN, nf_.B_WIN = 0.002, 0.003
    try:
        exp = nf_.expected_B(R_, net, "NMM1", m0, "coarse", init)
        T = 8; t = (np.arange(T) + 1) * 1e-3
        z = dict(t=t, f=np.zeros((nk_.NCH, 3, T)), zp=np.ones((3, T), complex), zc=np.ones((3, T), complex),
                 za=np.ones((3, T), complex), retained=(t >= 0.002 - 1e-12) & (t < 0.008 - 1e-12))
        meta = dict(identity=exp)
        nf_.validate_cached(meta, z, exp, 3)                                      # accepted
        bad_meta = [dict(identity=dict(exp, model="NMM2")), dict(identity=dict(exp, m=0.5)), dict(identity=dict(exp, dt_s=5e-6)),
                    dict(identity=dict(exp, ic=dict(exp["ic"], replica=402))), dict(identity=dict(exp, G=0.0)), dict()]
        for bm in bad_meta:
            try:
                nf_.validate_cached(bm, z, exp, 3); assert False, bm
            except RuntimeError:
                pass
        bad_z = [dict(z, t=t + 5e-4), dict(z, f=np.zeros((nk_.NCH, 3, T - 1))), dict(z, zp=np.full((3, T), np.nan, complex)),
                 dict(z, retained=np.ones(T, bool))]
        for bz in bad_z:
            try:
                nf_.validate_cached(meta, bz, exp, 3); assert False
            except RuntimeError:
                pass
    finally:
        nf_.B_BURN, nf_.B_WIN = old


if __name__ == "__main__":
    for f in (test_store_s_decimation_reproduces_1ms, test_hann_coefficients_and_cadence, test_template_and_applicability,
              test_injection_identity_and_const_floor,
              test_cached_integration_validation):
        f(); print(f.__name__, "ok")
