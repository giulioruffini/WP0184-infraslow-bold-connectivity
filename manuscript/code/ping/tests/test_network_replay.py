"""Receiver-replay sampler (network_replay.py): plain-NumPy agreement, identity copy, one-way wiring, chunk
invariance, guards, native ports and the frozen filters."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import network_replay as rp, network_compare as nk, network_fields as nfd, noise_compare as nc

PREFLIGHT = os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", "notes", "2026-10-13_kaiti_replay", "filter_preflight.json")
DT = {"NMM1": 1e-5, "NMM2": 5e-6}


def _setup(name, m_shift=0.0):
    R = nk.reduced_setup(name, "osc_noise")
    net = nfd.make_network(name, nk.MOTIFS["chain"], nk.G_NONZERO[name], np.full(3, R["a0"] + m_shift), R["pt"]["par"])
    return R, net, nk.initial_conditions(R, net, 401)


def _src(dW):
    k = {"n": 0}
    def f(m, agg):
        a = dW[k["n"]:k["n"] + m]; k["n"] += m; return a
    return f


def _run(name, dW, init, chunk=500_000, net=None, R=None):
    if net is None:
        R, net, _ = _setup(name)
    dt = DT[name]
    return rp.run_replay(R, net, nc.SIGMA0[name], dt, 20 * dt, 40 * dt, _src(dW), init, chunk=chunk,
                         store_s=10 * dt, diag_s=5 * dt)


def test_kernel_matches_plain_heun(name="NMM1"):
    R, net, init = _setup(name, m_shift=0.003)
    dW = np.random.default_rng(1).standard_normal((60, 3)) * np.sqrt(DT[name])
    o = _run(name, dW, init, net=net, R=R)
    ref = rp.reference_steps(R, net, nc.SIGMA0[name], DT[name], dW, init)
    assert np.allclose(o["final"]["x"], ref["x"], rtol=1e-12, atol=1e-12)
    assert np.allclose(o["final"]["xs"], ref["xs"], rtol=1e-12, atol=1e-12)
    qa = np.array(o["filter_states_final"]["a"]); qr = np.array(o["filter_states_final"]["r"])
    assert np.allclose(qa[0], ref["qa"]["H"], rtol=1e-12, atol=1e-15) and np.allclose(qa[1, :2], ref["qa"]["S"], rtol=1e-12, atol=1e-15)
    if name == "NMM2":
        assert np.allclose(qr[0], ref["qr"]["H"], rtol=1e-12, atol=1e-15) and np.allclose(qr[1, :2], ref["qr"]["S"], rtol=1e-12, atol=1e-15)
    # the copies differ from each other: the filters act at both stages
    assert not np.array_equal(o["final"]["xs"][1], o["final"]["xs"][3])


def test_identity_copy_and_unchanged_parent(name="NMM1"):
    R, net, init = _setup(name)
    dt = DT[name]
    dW = np.random.default_rng(2).standard_normal((60, 3)) * np.sqrt(dt)
    o = _run(name, dW, init)
    assert o["identity_max_abs"] == 0.0
    assert np.array_equal(o["final"]["xs"][0], o["final"]["x"][0])
    p = nk.run_network(R, net, nc.SIGMA0[name], dt, 20 * dt, 40 * dt, _src(dW), 1, init, ping_only=True, store_s=10 * dt)
    assert np.array_equal(o["t"], p["t"]) and np.array_equal(o["f"][0], p["f"][0]) and np.array_equal(o["f"][1], p["f"][7])
    assert np.array_equal(o["zp"], p["zp"]) and np.array_equal(o["final"]["x"], p["final"]["x"])
    assert np.array_equal(o["rs"][0], o["f"][0][0])                         # identity copy observation


def test_chunk_invariance():
    R, net, init = _setup("NMM1")
    dW = np.random.default_rng(3).standard_normal((60, 3)) * np.sqrt(DT["NMM1"])
    a, b = _run("NMM1", dW, init, chunk=7), _run("NMM1", dW, init)
    for k in ("f", "zp", "rs", "zs", "tobs", "diag"):
        assert np.array_equal(a[k], b[k])
    assert a["input_mean"] == b["input_mean"] and a["extrema"] == b["extrema"]


def test_guards():
    R, net, init = _setup("NMM2")
    bad = dict(init); x = np.array(init["x"], float).copy(); x[0, 1] = -1e6; bad["x"] = x
    dW = np.zeros((60, 3))
    try:
        _run("NMM2", dW, bad); raise AssertionError("guard did not trip")
    except FloatingPointError:
        pass
    try:
        rp.run_replay(R, net, nc.SIGMA0["NMM2"], DT["NMM2"], 20 * DT["NMM2"], 40 * DT["NMM2"], _src(dW), init,
                      store_s=10 * DT["NMM2"], diag_s=3 * DT["NMM2"])
        raise AssertionError("storage validation did not trip")
    except ValueError:
        pass


def test_native_port_units(name="NMM1"):
    """A copy driven by the identity transform has the parent's node-0 field: 325 G W01 d in derivative 5
    (NMM1, s) or G W01 d / 0.001 in the v_E derivative (NMM2)."""
    R, net, init = _setup(name, m_shift=0.01)
    X = np.array(init["x"], float); n = R["n"]
    d = rp._sender_np(name, X[1]) - net["m"][1]
    out = np.empty(n); f = np.empty(n)
    rp._copy_drift(nc.MODEL_ID[name], X[0].copy(), float(net["par"][0]), R["ts"], net["W"][0, 1], net["G"],
                   nfd.SPEC[name]["port"], nfd.SPEC[name]["port_gain"], d, out, f)
    assert np.allclose(out, nfd.rhs(net, X.ravel())[:n], rtol=1e-13, atol=1e-9)
    port = 5 if name == "NMM1" else 1
    gain = 325.0 if name == "NMM1" else 1.0
    out0 = np.empty(n)
    rp._copy_drift(nc.MODEL_ID[name], X[0].copy(), float(net["par"][0]), R["ts"], net["W"][0, 1], net["G"],
                   nfd.SPEC[name]["port"], nfd.SPEC[name]["port_gain"], 0.0, out0, f)
    diff = out - out0
    assert np.isclose(diff[port], gain * net["G"] * net["W"][0, 1] * d / R["ts"], rtol=1e-12)
    assert np.allclose(np.delete(diff, port), 0.0)


def test_filters_against_preflight():
    pf = json.load(open(PREFLIGHT)); F = rp.filters()
    assert F["alpha"] == pf["allpass_alpha_per_s"] and np.allclose(F["hp_den"], pf["HP_denominator"], rtol=0, atol=0)
    for row in pf["table"]:
        h = rp.analog_response(*F["H"], row["Hz"]); s = rp.analog_response(*F["S"], row["Hz"])
        assert np.isclose(abs(h) ** 2, row["HP_power"], rtol=1e-9, atol=1e-15)
        assert np.isclose(abs(s) ** 2, row["sham_power"], rtol=1e-12)
        assert np.isclose(abs(h - s), row["complex_difference"], rtol=1e-6, atol=1e-14)
    assert abs(rp.analog_response(*F["H"], 0.0)) < 1e-15 and np.isclose(rp.analog_response(*F["S"], 0.0), 1.0)


def test_filter_heun_steady_state_and_rest():
    F = rp.filters(); dt = 1e-3
    for key in ("H", "S"):
        A, B, C, D = F[key]
        q = rp.filter_equilibrium(A, B, 0.7) if key == "H" else np.array([0.7, -0.7])
        y = rp.filter_heun(A, B, C, D, q.copy(), np.full(1000, 0.7), dt)
        assert np.allclose(y, 0.0 if key == "H" else 0.7, atol=1e-12)        # initialized at rest
        for fz in (0.1, 0.5, 2.0):
            t = np.arange(int(round(150 / dt))) * dt
            u = np.sin(2 * np.pi * fz * t)
            y = rp.filter_heun(A, B, C, D, np.zeros(len(A)), u, dt)
            H = rp.analog_response(A, B, C, D, fz)
            tail = t >= 100
            ex = np.imag(H * np.exp(2j * np.pi * fz * t[tail]))
            assert np.max(np.abs(y[tail] - ex)) < 1e-5


def test_analysis_smoke():
    """analyze_replay and compare_levels run end to end on short records at two steps of one path."""
    for name in ("NMM1", "NMM2"):
        R, net, init = _setup(name)
        dt = DT[name]; n = int(round(0.03 / dt))
        fine = np.random.default_rng(4).standard_normal((2 * n, 3)) * np.sqrt(dt / 2)
        coarse = fine[0::2] + fine[1::2]
        oc = rp.run_replay(R, net, nc.SIGMA0[name], dt, 0.01, 0.02, _src(coarse), init)
        of = rp.run_replay(R, net, nc.SIGMA0[name], dt / 2, 0.01, 0.02, _src(fine), init)
        c, sc = rp.analyze_replay(R, net, oc, nc.SIGMA0[name], dt, 0.0)
        f, sf = rp.analyze_replay(R, net, of, nc.SIGMA0[name], dt / 2, 0.0)
        cmp_ = rp.compare_levels(c, f, sc, sf, oc, of)
        assert set(cmp_["copies"]) == set(rp.COPIES) and "numerically_separated" in cmp_["paired_response"]
        assert set(c["input_spectra"]) == ({"a", "r"} if name == "NMM2" else {"a"})
        json.dumps(rp.ck._clean(dict(c=c, cmp=cmp_)), allow_nan=False)


if __name__ == "__main__":
    for name in ("NMM1", "NMM2"):
        for f in (test_kernel_matches_plain_heun, test_identity_copy_and_unchanged_parent, test_native_port_units):
            f(name); print(f.__name__, name, "ok")
    for f in (test_chunk_invariance, test_guards, test_filters_against_preflight, test_filter_heun_steady_state_and_rest,
              test_analysis_smoke):
        f(); print(f.__name__, "ok")
