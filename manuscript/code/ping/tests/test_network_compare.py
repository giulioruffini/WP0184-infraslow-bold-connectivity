"""Network sampler (network_compare.py): compiled kernel vs plain NumPy, limits, chunks, guards."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import network_compare as nk, network_fields as nfd, noise_compare as nc

SETUPS = {(name, cond): nk.reduced_setup(name, cond) for name in ("NMM1", "NMM2") for cond in ("fixed_noise", "osc_noise")}


def case(name, cond, W, G, m_shift=0.0):
    R = SETUPS[(name, cond)]
    N = len(W)
    net = nfd.make_network(name, W, G, np.full(N, R["a0"] + m_shift), R["pt"]["par"])
    xs = None
    if cond == "fixed_noise":
        xs, res, ev, ok = nk.coupled_equilibrium(net, np.tile(R["x0"], N))
        assert ok and res < 1e-8 and ev.real.max() < 0
    init = nk.initial_conditions(R, net, 401, x_star=xs)
    return R, net, xs, init


def short(R, net, xs, init, sigma, dW, chunk=500_000):
    k = {"n": 0}
    def incs(m, agg):
        a = dW[k["n"]:k["n"] + m]; k["n"] += m; return a
    dt = nk.DT_S[R["name"]]
    T = len(dW) * dt
    nb = int(round(nk.STORE_S / dt))
    burn = nk.STORE_S
    rem = len(dW) - nb
    return nk.run_network(R, net, sigma, dt, burn, rem * dt, incs, 1, init, x_star=xs, chunk=chunk)


def test_kernel_matches_numpy_all_arms_directed_edge():
    rng = np.random.default_rng(3)
    for (name, cond) in SETUPS:
        for W in (np.array([[0.0, 0.0], [1.0, 0.0]]), nk.MOTIFS["chain"]):
            R, net, xs, init = case(name, cond, W, nk.G_NONZERO[name] * 3, m_shift=1e-3)
            dt = nk.DT_S[name]; nsteps = 2 * int(round(nk.STORE_S / dt))
            dW = rng.standard_normal((nsteps, len(W))) * np.sqrt(dt)
            sig = 3 * nc.SIGMA0[name]
            out = short(R, net, xs, init, sig, dW)
            ref = nk.reference_steps(R, net, sig, dt, dW, init, x_star=xs)
            for k in ("x", "z", "za", "w"):
                assert np.allclose(out["final"][k], ref[k], rtol=1e-10, atol=1e-12 * (1 + np.abs(ref[k]).max())), (name, cond, k)
            if xs is not None:
                assert np.allclose(out["final"]["y"], ref["y"], rtol=1e-10, atol=1e-12 * (1 + np.abs(ref["y"]).max()))


def test_zero_coupling_decouples_and_chunk_invariance():
    rng = np.random.default_rng(4)
    for name in ("NMM1", "NMM2"):
        R, net, xs, init = case(name, "osc_noise", nk.MOTIFS["chain"], 0.0)
        dt = nk.DT_S[name]; nsteps = 3 * int(round(nk.STORE_S / dt))
        dW = rng.standard_normal((nsteps, 3)) * np.sqrt(dt)
        a = short(R, net, xs, init, nc.SIGMA0[name], dW)
        b = short(R, net, xs, init, nc.SIGMA0[name], dW, chunk=37)
        assert np.array_equal(a["f"], b["f"]) and np.array_equal(a["zc"], b["zc"])
        # zero coupling: node 1 alone (pair of uncoupled copies) evolves as in a 1-node network
        net1 = nfd.make_network(name, [[0.0]], 0.0, [R["a0"]], R["pt"]["par"])
        init1 = dict(x=init["x"][1:2], z=init["z"][1:2], za=init["za"][1:2], w=init["w"][1:2])
        c = short(R, net1, None, init1, nc.SIGMA0[name], dW[:, 1:2])
        assert np.allclose(c["final"]["x"][0], a["final"]["x"][1], rtol=1e-12)
        assert np.allclose(c["final"]["z"][0], a["final"]["z"][1], rtol=1e-12)


def test_affine_limit_and_timestamps():
    """With c1 = 0 the augmented system is the affine first-order field: one Heun step from the reference
    state equals the full Jacobian step mapped through T (no noise, small displacement)."""
    for name in ("NMM1", "NMM2"):
        R, net, xs, init = case(name, "fixed_noise", nk.MOTIFS["chain"], nk.G_NONZERO[name])
        dt = nk.DT_S[name]; nsteps = int(round(nk.STORE_S / dt)) * 2
        dW = np.zeros((nsteps, 3))
        out = short(R, net, xs, init, 0.0, dW)
        assert out["t"][0] == nk.STORE_S and out["f"].shape[2] == 2
        # equilibrium start with zero noise: Jacobian arm stays at zero, PING stays at x*
        assert np.max(np.abs(out["final"]["y"])) == 0.0
        assert np.max(np.abs(out["final"]["x"] - xs.reshape(3, -1))) < 1e-9
        R0 = dict(R, c1=0j)
        u = 1e-4 * np.random.default_rng(5).standard_normal((3, R["ns"]))
        z = 1e-4 * (1 + 1j) * np.arange(1, 4)
        ini = dict(x=xs.reshape(3, -1), z=z, za=z, w=u)
        a = nk.reference_steps(R0, net, 0.0, dt, np.zeros((1, 3)), ini)
        # first-order field about x0 for the displacement T(z, w), with J_net at x0 and frozen m
        dx = 2 * np.real(z[:, None] * R["q"][None, :]) + u @ R["U"].T
        net0 = nfd.make_network(name, net["W"], net["G"], net["m"], R["pt"]["par"])
        x0n = np.tile(R["x0"], 3)
        J0 = nfd.jac(net0, x0n); F0 = nfd.rhs(net0, x0n)
        lin = dx.ravel() + (F0 + J0 @ dx.ravel()) * dt + 0.5 * dt ** 2 * J0 @ (F0 + J0 @ dx.ravel())
        rec = 2 * np.real(a["za"][:, None] * R["q"][None, :]) + a["w"] @ R["U"].T
        assert np.max(np.abs(rec.ravel() - lin)) < 1e-9 * np.max(np.abs(lin))


def test_guards_and_frozen_m():
    R, net, xs, init = case("NMM2", "osc_noise", nk.MOTIFS["pair"], nk.G_NONZERO["NMM2"])
    dt = nk.DT_S["NMM2"]; nsteps = int(round(nk.STORE_S / dt)) * 2
    dW = np.zeros((nsteps, 2))
    bad_init = dict(init, x=init["x"].copy()); bad_init["x"][0, 1] = -1e6        # Heun step overshoots r_E < 0
    try:
        short(R, net, xs, bad_init, nc.SIGMA0["NMM2"], dW); assert False
    except FloatingPointError:
        pass
    m = np.array([0.1, 0.2]); netm = nfd.make_network("NMM2", nk.MOTIFS["pair"], 1.0, m, R["pt"]["par"])
    m[0] = 99.0
    assert netm["m"][0] == 0.1
    for bad in (dict(dt_s=0.0), dict(burn_s=-1.0), dict(chunk=0)):
        kw = dict(dt_s=dt, burn_s=nk.STORE_S, T_s=nk.STORE_S, chunk=10); kw.update(bad)
        try:
            nk.run_network(R, net, 0.0, kw["dt_s"], kw["burn_s"], kw["T_s"], lambda m_, a_: np.zeros((m_, 2)), 1, init,
                           chunk=kw["chunk"]); assert False
        except ValueError:
            pass


def test_increments_aggregate():
    f = nk.increment_source("NMM1", "osc_noise", 401, 3, 1e-5)
    g = nk.increment_source("NMM1", "osc_noise", 401, 3, 1e-5)
    a = f(10, 2); b = g(20, 1)
    assert np.allclose(a, b.reshape(10, 2, 3).sum(1), rtol=1e-14, atol=0)
    h = nk.increment_source("NMM1", "osc_noise", 402, 3, 1e-5)
    assert not np.allclose(h(10, 2), a)


def test_drive_variants_keep_compensation():
    import network_checkpoint as ck
    W = nk.MOTIFS["chain"]; m = np.array([0.1, 0.2, 0.3]); r = np.random.default_rng(1).uniform(0.4, 0.6, (3, 50))
    Nd = np.random.default_rng(2).standard_normal((3, 50))
    V, comp, lr = ck.drive_variants(270.0, 350.0, 0.4, W, m, r, Nd, 1.0)
    assert np.allclose(V["full"], 270 * r + 350 - 0.4 * (W @ m)[:, None] + 0.4 * W @ r + Nd)
    assert np.allclose(V["no_long_range"], 270 * r + 350 - 0.4 * (W @ m)[:, None] + Nd)       # -G W m retained
    assert np.allclose(V["no_direct"], V["full"] - Nd)
    t1 = ck.compensated_tonic("NMM1", 0.4, W, m, 340.0); t2 = ck.compensated_tonic("NMM2", 0.4, W, m, 1.05)
    assert np.allclose(t1["P2_input_p"], 340 - 0.4 * W @ m)
    assert np.allclose(t2["eta_E"], 1.05 - 15.0 * 0.4 * W @ m) and t2["eta_I"] == [1.05] * 3


def test_jacobian_linear_source_mean_and_raw_extrema():
    rng = np.random.default_rng(9)
    for name in ("NMM1", "NMM2"):
        R, net, xs, init = case(name, "fixed_noise", nk.MOTIFS["chain"], nk.G_NONZERO[name], m_shift=1e-3)
        dt = nk.DT_S[name]; ev = int(round(nk.STORE_S / dt)); nsteps = 3 * ev
        dW = rng.standard_normal((nsteps, 3)) * np.sqrt(dt) * 30
        sig = nc.SIGMA0[name]
        out = short(R, net, xs, init, sig, dW)
        ref = nk.reference_steps(R, net, sig, dt, dW, init, x_star=xs, trace_y=True)
        Xs = xs.reshape(3, -1)
        sstar = nfd.sender(net, Xs); dstar = np.array([nfd._dsender(net, Xs[i]) for i in range(3)])
        Yr = ref["y_trace"][ev:].reshape(-1, 3, R["n"])                           # retained steps
        lin = (sstar[None, :] + np.einsum("tik,ik->ti", Yr, dstar)).mean(0)
        assert np.allclose(out["a_mean"][3], lin, rtol=1e-10)
        if name == "NMM2":
            assert np.allclose(out["a_mean"][3], out["a_mean"][4], rtol=1e-12)   # s_E is linear in y
        else:
            assert not np.array_equal(out["a_mean"][3], out["a_mean"][4])
        assert np.all(out["raw_rate_min"][:7] <= out["raw_rate_max"][:7]) and out["raw_negative_count"].sum() == 0
        assert np.all(out["raw_rate_min"][0] >= out["rate_min"] - 1e-15)


def test_zeta_S_projection_and_runner_rejections():
    R, net, xs, init = case("NMM1", "osc_noise", nk.MOTIFS["pair"], nk.G_NONZERO["NMM1"])
    z = np.array([1e-3 + 2e-3j, 0.5 - 0.2j])
    zS = (nk.quad_reconstruct(R, z) - R["x0"][None, :]) @ np.conj(R["p"])
    assert abs(zS[0] - z[0]) < 1e-4 * abs(z[0])                                    # equals z to first order
    dt = nk.DT_S["NMM1"]; inc = lambda m_, a_: np.zeros((m_, 2))
    good = dict(sigma_native=0.0, dt_s=dt, burn_s=nk.STORE_S, T_s=nk.STORE_S, incs=inc, agg=1, init=init)
    bad_cases = [dict(sigma_native=np.nan), dict(sigma_native=-1.0), dict(agg=0), dict(agg=True), dict(agg=1.5),
                 dict(init=dict(init, x=init["x"][:1])), dict(init=dict(init, z=np.array([np.nan, 0j]))),
                 dict(blocks_s=[2 * nk.STORE_S])]
    for bad in bad_cases:
        kw = dict(good); kw.update(bad)
        try:
            nk.run_network(R, net, kw["sigma_native"], kw["dt_s"], kw["burn_s"], kw["T_s"], kw["incs"], kw["agg"], kw["init"],
                           blocks_s=kw.get("blocks_s")); assert False, bad
        except ValueError:
            pass
    het = nfd.make_network("NMM1", nk.MOTIFS["pair"], 0.1, [0.5, 0.5], [R["pt"]["par"], R["pt"]["par"] + 1])
    other = nfd.make_network("NMM2", nk.MOTIFS["pair"], 0.1, [0.05, 0.05], 1.05)
    for nt in (het, other):
        try:
            nk.run_network(R, nt, 0.0, dt, nk.STORE_S, nk.STORE_S, inc, 1, init); assert False
        except ValueError:
            pass
    import network_checkpoint as ck
    try:
        ck.run_case(("NMM1", "osc_noise", "chain", True, dict(m_pooled=0.5), 0.25)); assert False
    except ValueError:
        pass


def test_compare_steps_flags():
    import network_checkpoint as ck
    def run(p, flags):
        bs = dict(cov=[[p, 0], [0, p]], power=[p, p], low_band_fraction=flags, fc=[[1, 0.2], [0.2, 1]])
        return dict(arms={"PING": dict(rate=bs, drive={}, bold={})}, modal={"PING": dict(mean=[1.0, 1.0])},
                    _series={("modal", "PING"): [np.zeros(3), np.zeros(3)]})
    r = ck.compare_steps(run(1.0, [True, True]), run(1.0, [True, True]))
    assert r["power_rel"]["status"] == "UNASSESSED" and r["fc_abs"]["status"] == "UNASSESSED"
    assert r["overall"] == "pass on assessed channels"
    r = ck.compare_steps(run(1.0, [False, True]), run(1.0, [False, False]))
    assert r["flag_changed_unresolved"] == ["PING/rate/node1"] and r["overall"] == "FAIL"
    r = ck.compare_steps(run(1.0, [False, False]), run(1.02, [False, False]))
    assert r["power_rel"]["status"] == "FAIL"


if __name__ == "__main__":
    for fn in (test_kernel_matches_numpy_all_arms_directed_edge, test_zero_coupling_decouples_and_chunk_invariance,
               test_affine_limit_and_timestamps, test_guards_and_frozen_m, test_increments_aggregate,
               test_drive_variants_keep_compensation, test_jacobian_linear_source_mean_and_raw_extrema,
               test_zeta_S_projection_and_runner_rejections, test_compare_steps_flags):
        fn(); print(fn.__name__, "ok")
