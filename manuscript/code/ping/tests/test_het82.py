"""Partial-compensation 82-region PING versus derived SL (network82_het.py): alpha = 1 reproduces the released kernel
bitwise, the alpha = 0 field equals the physical common-subtraction field at arbitrary states, per-node reductions are
valid, uncoupled nodes evolve independently at their own parameters, and the heterogeneous analysis uses each node's
own drive baseline (and equals the released analysis at alpha = 1)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import network82_het as h, network82_auto as au, network_fields as nfd, noise_compare as nc, nodes, sampler_nb as sn
import test_auto82 as ta

DT = 1e-5


def test_alpha1_reproduces_release_bitwise():
    R, Rs, net, rcsr, _ = h.setup(au.GS["G3star"], 1.0)
    R0, net0, rcsr0, _ = au.setup(au.GS["G3star"])
    for S in Rs:
        for k in ("lam", "c1", "pb", "a0", "dq", "r0", "g1"):
            assert S[k] == R0[k]
        assert np.array_equal(S["x0"], R0["x0"]) and np.array_equal(S["p"], R0["p"])
    init = h.initial_conditions(R, Rs, net, 401); init0 = au.nk.initial_conditions(R0, net0, 401)
    assert np.array_equal(init["x"], init0["x"]) and np.array_equal(init["z"], init0["z"])
    o = h.run_het(R, Rs, net, rcsr, DT, 0.002, 0.001, init, 1e-3)
    o0 = au.run_auto(R0, net0, rcsr0, DT, 0.002, 0.001, init0, 1e-3)
    for k in ("r", "zp", "zc"):
        assert np.array_equal(o["mem"][k], o0["mem"][k]), k
    for k in ("window_sender_means", "raw_rate_min", "raw_rate_max"):
        assert np.array_equal(o[k], o0[k]), k
    assert np.array_equal(o["final"]["x"], o0["final"]["x"]) and np.array_equal(o["final"]["z"], o0["final"]["z"])


def test_alpha0_field_is_common_subtraction():
    G = au.GS["G3star"]
    R, Rs, net, rcsr, _ = h.setup(G, 0.0)
    W = net["W"]; N = net["N"]; k = W.sum(1); kbar = k.mean(); m = au.M_POOLED
    port, gain = nfd.SPEC["NMM1"]["port"], nfd.SPEC["NMM1"]["port_gain"]
    rng = np.random.default_rng(7)
    for trial in range(3):
        X = np.array([S["x0"] for S in Rs]) + rng.normal(0, 0.5 + trial, (N, R["n"]))
        out = np.empty((N, R["n"])); f = np.empty(R["n"]); a = np.empty(N)
        h._ping_drift(X, np.array(net["par"]), R["ts"], *rcsr, G, np.array(net["m"]), port, gain, out, f, a)
        r = np.array([sn._sig(x[0] + x[2] + x[4], sn._V0P2) for x in X])
        ref = np.array([R["pt"]["node"]["rhs"](X[i], au.PAR) for i in range(N)]) / R["ts"]
        ref[:, port] += gain * (W @ (G * r) - G * m * kbar) / R["ts"]
        assert np.max(np.abs(out - ref) / (1 + np.abs(ref))) < 1e-10


def test_node_reductions_valid():
    R, Rs, net, _, _ = h.setup(au.GS["G3star"], 0.0)
    node = R["pt"]["node"]
    d_par = np.array(net["par"]) - au.PAR
    assert np.ptp(d_par) > 0.5 and all(S["lam"].real > 0 and S["rest_per_s"] < 0 for S in Rs)
    for S in Rs[::7]:
        x, q, p = S["x0"], S["q"], S["p"]
        assert np.max(np.abs(node["rhs"](x, S["par"]))) < 1e-9
        J = node["jac"](x, S["par"])
        assert np.linalg.norm(J @ q - S["lam"] * q) < 1e-8 * np.linalg.norm(J)
        assert abs(np.vdot(p, q) - 1) < 1e-10
        assert S["a0"] == S["r0"] == float(nodes.nmm1_rate_P2(x)) and S["dq"] == S["g1"]
        assert np.isclose(S["g1"], nc.rate_gradient("NMM1", x) @ q, rtol=1e-14)
        assert np.isclose(S["pb"], np.vdot(p, R["b_s"]), rtol=1e-14)
    rec = h.reduction_record(R, Rs, net)
    assert len(rec["cycle_freq_hz"]) == 82 and np.ptp(rec["cycle_freq_hz"]) < np.ptp(rec["linear_freq_hz"])


def test_uncoupled_nodes_at_own_parameters():
    R, Rs, net, rcsr, _ = h.setup(au.GS["G3star"], 0.0)
    init = h.initial_conditions(R, Rs, net, 402)
    net0 = dict(net, G=0.0)
    o = h.run_het(R, Rs, net0, rcsr, DT, 0.002, 0.001, init, 1e-3)
    for i in (0, 41, 81):
        n1 = nfd.make_network("NMM1", np.zeros((1, 1)), 0.0, [au.M_POOLED], [net["par"][i]])
        one = dict(x=init["x"][i:i + 1], z=init["z"][i:i + 1])
        o1 = h.run_het(R, [Rs[i]], n1, au.csr(np.zeros((1, 1))), DT, 0.002, 0.001, one, 1e-3)
        for k in ("r", "zp", "zc"):
            assert np.array_equal(o["mem"][k][..., i:i + 1, :] if k == "r" else o["mem"][k][i:i + 1], o1["mem"][k]), (i, k)


def _het_synthetic(alpha, G="G3star"):
    R, net, rc, rh, zc, zf, fm, burn, win = ta._synthetic(win=100.0)
    W = net["W"]
    R, Rs, net, _, _ = h.setup(au.GS[G], alpha, W=W)
    fm = dict(fm, filter_initialization=dict(PING=[R["r0"]] * 4, SL=[R["r0"]] * 4))
    return R, Rs, net, rc, rh, zc, zf, fm, burn, win


def test_analysis_uses_node_baselines():
    R, Rs, net, rc, rh, zc, zf, fm, burn, win = _het_synthetic(0.0)
    res = h.analyze_arrays(R, Rs, net, rc, rh, zc, zf, fm, burn, win, inj=False)
    W, G = net["W"], net["G"]; kbar = W.sum(1).mean(); m = au.M_POOLED
    _, _, norm = au.grid(rc.shape[2], 1e-3, burn, win)
    assert np.ptp(net["par"]) > 0
    for ai, a in enumerate(au.ARMS):
        r = rh[ai][:, 1::2]
        X = 270.0 * r + au.PAR - G * m * kbar + G * (W @ r)          # physical common-subtraction drive (ts = 1)
        for i in range(4):
            assert np.isclose(res["normalization_means"][f"{a}/d/node{i}"]["full"], X[i, norm].mean(), rtol=1e-12)
    assert all("n_within_1pct" in v for v in res["residuals"].values())


def test_analysis_alpha1_equals_release():
    R, Rs, net, rc, rh, zc, zf, fm, burn, win = _het_synthetic(1.0, "Gstar")
    res = h.analyze_arrays(R, Rs, net, rc, rh, zc, zf, fm, burn, win, inj=False)
    fm0 = dict(fm, filter_initialization=dict(PING=fm["filter_initialization"]["PING"], SL=R["r0"]))
    ref = au.analyze_arrays(R, net, rc, rh, zc, zf, fm0, burn, win, inj=False)
    for k, row in ref["budget"].items():
        for e in ("S", "E_step", "E_cadence", "E_const", "E_carrier"):
            assert row[e] == res["budget"][k][e], (k, e)
    assert ref["normalization_means"] == res["normalization_means"]


def _numpy_heun(R, Rs, net, X, Z, dt, steps):
    """Independent NumPy Heun: PING with the common external input p0 - G m kbar, SL written out per node."""
    W, G = net["W"], net["G"]; kbar = W.sum(1).mean(); m = au.M_POOLED; port, gain = 5, 325.0
    node = R["pt"]["node"]; pc = au.PAR - G * m * kbar
    lam = np.array([S["lam"] for S in Rs]); pb = np.array([S["pb"] for S in Rs]); r0 = np.array([S["r0"] for S in Rs])
    g1 = np.array([S["g1"] for S in Rs]); c1 = R["c1"]
    def fx(X):
        r = np.array([sn._sig(x[0] + x[2] + x[4], sn._V0P2) for x in X])
        F = np.array([node["rhs"](x, pc) for x in X]); F[:, port] += gain * G * (W @ r); return F
    def fz(Z):
        src = r0 + 2 * np.real(g1 * Z) - m
        return lam * Z + c1 * np.abs(Z) ** 2 * Z + pb * G * (W @ src)
    for _ in range(steps):
        F0 = fx(X); X = X + 0.5 * (F0 + fx(X + F0 * dt)) * dt
        z0 = fz(Z); Z = Z + 0.5 * (z0 + fz(Z + z0 * dt)) * dt
    return X, Z


def test_heun_against_independent_numpy():
    R, Rs, net, rcsr, _ = h.setup(au.GS["G3star"], 0.0)
    init = h.initial_conditions(R, Rs, net, 401)
    X, Z = np.array(init["x"]), np.array(init["z"])
    A = h.arrays(Rs); Xk, Zk = X.copy(), Z.copy()
    st = h.het_chunk(Xk, Zk, np.array(net["par"]), R["ts"], DT, 30, 0, *rcsr, net["G"], np.array(net["m"]), 5, 325.0, A["lam"], A["c1"],
                     A["pb"], A["a0"], A["dq"], A["r0"], A["g1"], A["x0"], A["pr"], A["pim"], au.nc.butter2_lowpass(au.nc.AA_CUTOFF_HZ, DT),
                     np.zeros((2, 82, 2)), 10**9, 10**9, np.empty((2, 82, 1)), np.empty((82, 1), complex), np.empty((82, 1), complex),
                     10**9, 10**9, 10**9, np.zeros((2, 2, 82)), np.full((2, 82), np.inf), np.full((2, 82), -np.inf),
                     np.zeros((2, 82), np.int64), 5.0, np.zeros((2, 82), np.int64))
    assert st[0] == 0
    Xn, Zn = _numpy_heun(R, Rs, net, X, Z, DT, 30)
    assert np.max(np.abs(Xk - Xn) / (1 + np.abs(Xn))) < 1e-11 and np.max(np.abs(Zk - Zn)) < 1e-10 * np.max(np.abs(Zn))


def test_chunk_invariance_and_storage():
    R, Rs, net, rcsr, _ = h.setup(au.GS["G3star"], 0.0)
    init = h.initial_conditions(R, Rs, net, 401)
    a = h.run_het(R, Rs, net, rcsr, DT, 0.002, 0.001, init, 1e-3, chunk=200_000)
    b = h.run_het(R, Rs, net, rcsr, DT, 0.002, 0.001, init, 1e-3, chunk=100)
    for k in ("r", "zp", "zc"):
        assert np.array_equal(a["mem"][k], b["mem"][k])
    assert a["mem"]["r"].shape == (2, 82, 4) and a["mem"]["zc"].shape == (82, 4)
    f = h.run_het(R, Rs, net, rcsr, 5e-6, 0.002, 0.001, init, 5e-4)
    assert f["mem"]["r"].shape == (2, 82, 8)
    assert np.all(a["raw_negative_count"] == 0) and np.all(a["raw_rate_min"] <= a["raw_rate_max"])
    # PING modal coordinate uses node i's own x0_i and pL_i
    i = 17; x = a["final"]["x"][i]
    assert np.isclose(a["mem"]["zp"][i, -1], np.vdot(Rs[i]["p"], x - Rs[i]["x0"]), rtol=1e-12)


def test_cache_identity_failure_accounting(tmp=None):
    import tempfile
    d = tempfile.mkdtemp()
    old = (h.CACHE, h.OUT); h.CACHE, h.OUT = d, d
    try:
        launch = h.pins(0.0, "G3star", 401)
        for bad in (dict(launch, sources=dict(launch["sources"], **{"network82_het.py": "0" * 64})),
                    dict(launch, inputs=dict(launch["inputs"], het_protocol="0" * 64)),
                    dict(launch, setup={"a0/G3star/ic401": "0" * 64})):
            try:
                h.integrate(0.0, "G3star", 401, "coarse", bad, burn=0.002, win=0.001); assert False
            except RuntimeError as e:
                assert "pinned" in str(e)
        assert not os.path.exists(h.paths(0.0, "G3star", 401, "coarse")[1])
        meta = h.integrate(0.0, "G3star", 401, "coarse", launch, burn=0.002, win=0.001)
        out, m2 = h.load(0.0, "G3star", 401, "coarse", burn=0.002, win=0.001)
        assert m2["tag"] == meta["tag"] and out["r"].shape == (2, 82, 4)
        side = h.paths(0.0, "G3star", 401, "coarse")[1]; import json as _j
        good = _j.load(open(side)); badm = dict(good, launch=dict(good["launch"], inputs=dict(good["launch"]["inputs"], sc="0" * 64)))
        _j.dump(badm, open(side, "w"))
        try:
            h.load(0.0, "G3star", 401, "coarse", burn=0.002, win=0.001); assert False
        except RuntimeError as e:
            assert "pinned" in str(e)
        _j.dump(good, open(side, "w"))
        try:
            h.integrate(0.0, "G3star", 401, "coarse", launch, burn=0.002, win=0.001); assert False
        except RuntimeError as e:
            assert "overwrite" in str(e)
        arr, side = h.paths(0.0, "G3star", 401, "coarse")
        z = np.load(arr["zc"], mmap_mode="r+"); z[0, 0] = np.nan; z.flush(); del z
        try:
            h.load(0.0, "G3star", 401, "coarse", burn=0.002, win=0.001); assert False
        except RuntimeError as e:
            assert "hash" in str(e)
        try:                                                      # wrong identity (different window) is refused
            h.load(0.0, "G3star", 401, "coarse", burn=0.002, win=0.002); assert False
        except RuntimeError:
            pass
        orig = h.run_het
        def boom(*a, **k):
            raise FloatingPointError("injected")
        h.run_het = boom
        try:
            h.integrate(0.0, "G3star", 402, "coarse", h.pins(0.0, "G3star", 402), burn=0.002, win=0.001); assert False
        except FloatingPointError:
            pass
        finally:
            h.run_het = orig
        import json
        fm = json.load(open(h.paths(0.0, "G3star", 402, "coarse")[1]))
        assert fm["status"] == "failed" and fm["allocated_bytes"] > 0 and "elapsed_s" in fm
        try:
            h.load(0.0, "G3star", 402, "coarse", burn=0.002, win=0.001); assert False
        except RuntimeError as e:
            assert "status" in str(e)
    finally:
        h.CACHE, h.OUT = old


def test_pair_outcome_stops():
    ok = dict(step_comparison={"W1": {"overall": "pass on assessed channels"}}, residuals={"PING/W1": dict(within_1pct_per_node=[True] * 3, n_within_1pct=3)},
              normalization_failures=[], physical=dict(range_failure_count=0))
    assert h.pair_outcome(ok) == []
    for mod in (dict(step_comparison={"W1": {"overall": "FAIL"}}), dict(residuals={"SL/W2": dict(within_1pct_per_node=[True, False], n_within_1pct=1)}),
                dict(normalization_failures=[{"node": 1}]), dict(physical=dict(range_failure_count=2))):
        assert h.pair_outcome(dict(ok, **mod)), mod
    try:
        h.main_pair(0.0, "G3star", 401, {"coarse": 16.0, "fine": 16.0}, workers=3); assert False
    except SystemExit as e:
        assert "workers" in str(e)
    fc = h.forecast({"coarse": 16.0, "fine": 16.0}, now=time_at("2026-10-16 07:00"))
    assert not fc["ok"]
    assert h.forecast({"coarse": 16.0, "fine": 16.0}, now=time_at("2026-10-15 23:00"))["ok"]


def time_at(s):
    import time
    return time.mktime(time.strptime(s, "%Y-%m-%d %H:%M"))


def test_residual_and_bold_against_independent():
    R, Rs, net, rc, rh, zc, zf, fm, burn, win = _het_synthetic(0.0)
    sm = [[0.4975, 0.4980, 0.4979, 0.4977]] * 2
    fm = dict(fm, window_sender_means=dict(PING=sm, SL=sm))
    res = h.analyze_arrays(R, Rs, net, rc, rh, zc, zf, fm, burn, win, inj=False)
    W, G = net["W"], net["G"]
    delta = G * (W @ (np.array(sm[0]) - au.M_POOLED))
    node = R["pt"]["node"]
    for i in range(4):
        x1 = au.nk.nf.equilibrium(node, Rs[i]["par"] + delta[i], Rs[i]["x0"])
        l1 = au.nk.nf.critical_pair(node["jac"](x1, Rs[i]["par"] + delta[i]))[0] - Rs[i]["lam"] * R["ts"]
        got = res["residuals"]["PING/W1"]["lambda_shift_per_s"][i]
        assert np.isclose(got[0], l1.real, rtol=1e-9, atol=1e-14) and np.isclose(got[1], l1.imag, rtol=1e-9, atol=1e-14)
    # BOLD power from an independent per-node drive
    kbar = W.sum(1).mean(); _, Wm, norm = au.grid(rc.shape[2], 1e-3, burn, win)
    r = rh[0][:, 1::2]; X = 270.0 * r + au.PAR - G * au.M_POOLED * kbar + G * (W @ r)
    u = X / X[:, norm].mean(1)[:, None]
    for w, wm in Wm.items():
        yb = np.array([au.hd.linear_exact(ui - 1, 1e-3) for ui in u])
        st = au.ck.band_stats(yb[:, wm], store_s=1e-3)
        assert np.allclose(res["window_stats"]["d"][w]["arms"]["PING"]["bold"]["full"]["power"], st["power"], rtol=1e-9)


if __name__ == "__main__":
    import time
    for f in (test_alpha1_reproduces_release_bitwise, test_alpha0_field_is_common_subtraction, test_node_reductions_valid,
              test_uncoupled_nodes_at_own_parameters, test_analysis_uses_node_baselines, test_analysis_alpha1_equals_release, test_heun_against_independent_numpy,
              test_chunk_invariance_and_storage, test_cache_identity_failure_accounting, test_pair_outcome_stops,
              test_residual_and_bold_against_independent):
        t0 = time.time(); f(); print(f"PASS {f.__name__} ({time.time() - t0:.1f} s)", flush=True)
