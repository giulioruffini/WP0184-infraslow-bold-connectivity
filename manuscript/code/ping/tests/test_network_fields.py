"""Coupled PING network fields (network_fields.py)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nodes, network_fields as nf, noise_compare as nc, synaptic_drive as sd

RNG = np.random.default_rng(7)
PAR = {"NMM1": 340.0, "NMM2": 1.05}


def state(name, N):
    """Random states near each node's equilibrium (native coordinates)."""
    pt = nc.setup_point(name, "fixed", 0.3)
    x = np.tile(pt["x_eq"], N)
    return x + 0.05 * np.abs(x).max() * RNG.standard_normal(x.size) * (1 if name == "NMM1" else 0.2), pt


def W3():
    W = RNG.uniform(0.1, 1.0, (3, 3)); np.fill_diagonal(W, 0); return W


def test_zero_coupling_matches_nodes():
    for name in ("NMM1", "NMM2"):
        x, _ = state(name, 3)
        net = nf.make_network(name, W3(), 0.0, [0.1, 0.2, 0.3], PAR[name])
        n, ts = net["n"], net["ts"]
        node = nf.SPEC[name]["node"]
        ref = np.concatenate([node["rhs"](x[i * n:(i + 1) * n], PAR[name]) for i in range(3)]) / ts
        assert np.array_equal(nf.rhs(net, x), ref)
        Jref = np.zeros((3 * n, 3 * n))
        for i in range(3):
            Jref[i * n:(i + 1) * n, i * n:(i + 1) * n] = node["jac"](x[i * n:(i + 1) * n], PAR[name])
        assert np.array_equal(nf.jac(net, x), Jref / ts)


def test_jacobian_directional_fd():
    for name in ("NMM1", "NMM2"):
        x, _ = state(name, 3)
        net = nf.make_network(name, W3(), 2.5, RNG.uniform(0, 0.1, 3), PAR[name])
        J = nf.jac(net, x)
        for _ in range(6):
            d = RNG.standard_normal(x.size); d /= np.linalg.norm(d)
            h = 1e-6 * max(1.0, np.abs(x).max())
            fd = (nf.rhs(net, x + h * d) - nf.rhs(net, x - h * d)) / (2 * h)
            assert np.linalg.norm(fd - J @ d) < 1e-6 * np.linalg.norm(J @ d), name


def test_one_directed_edge_and_port():
    for name in ("NMM1", "NMM2"):
        x, _ = state(name, 2)
        W = np.array([[0.0, 0.0], [1.0, 0.0]])                    # 0 -> 1 only
        net = nf.make_network(name, W, 3.0, [0.0, 0.0], PAR[name])
        n = net["n"]
        base = nf.rhs(net, x)
        J = nf.jac(net, x)
        assert np.all(J[:n, n:] == 0)                              # node 0 receives nothing
        rows = np.nonzero(np.any(J[n:, :n] != 0, axis=1))[0]
        assert list(rows) == [net["port"]]                         # receiving population, port row only
        x2 = x.copy(); x2[n:] += 1e-3 * np.abs(x[n:]).max()        # perturb the receiver: sender unaffected
        assert np.array_equal(nf.rhs(net, x2)[:n], base[:n])


def test_source_versus_rate_and_units():
    # NMM2: coupling uses s_E (index 4), not r_E (index 0); per-second scaling by 1/0.001
    x, _ = state("NMM2", 2)
    net = nf.make_network("NMM2", [[0, 0], [1.0, 0]], 2.0, [0.0, 0.0], PAR["NMM2"])
    net0 = nf.make_network("NMM2", [[0, 0], [1.0, 0]], 0.0, [0.0, 0.0], PAR["NMM2"])
    diff = nf.rhs(net, x) - nf.rhs(net0, x)
    assert np.count_nonzero(diff) == 1 and diff[8 + 1] != 0
    assert np.isclose(diff[9], 2.0 * x[4] / 1e-3, rtol=1e-12)
    J = nf.jac(net, x)
    assert J[9, 0] == 0 and np.isclose(J[9, 4], 2.0 / 1e-3)
    # NMM1: coupling enters the external P2 synapse derivative (index 5) with gain 325, not a voltage
    x, _ = state("NMM1", 2)
    net = nf.make_network("NMM1", [[0, 0], [1.0, 0]], 2.0, [0.0, 0.0], PAR["NMM1"])
    net0 = nf.make_network("NMM1", [[0, 0], [1.0, 0]], 0.0, [0.0, 0.0], PAR["NMM1"])
    diff = nf.rhs(net, x) - nf.rhs(net0, x)
    assert np.count_nonzero(diff) == 1 and diff[10 + 5] != 0
    rP2 = nodes.nmm1_rate_P2(x[:10])
    assert np.isclose(diff[15], 325.0 * 2.0 * rP2, rtol=1e-12)
    # equivalence with raising the receiver's p by G W r
    p_eff = PAR["NMM1"] + 2.0 * rP2
    assert np.allclose(nf.rhs(net, x)[10:], nodes.nmm1_rhs(x[10:], p_eff), rtol=1e-13)


def test_frozen_compensation_and_validation():
    for name in ("NMM1", "NMM2"):
        x, _ = state(name, 3)
        W = W3()
        a = nf.sender(nf.make_network(name, W, 1.0, np.zeros(3), PAR[name]), x.reshape(3, -1))
        net_c = nf.make_network(name, W, 1.7, a, PAR[name])           # m equal to the current sender values
        net_0 = nf.make_network(name, W, 0.0, a, PAR[name])
        assert np.allclose(nf.rhs(net_c, x), nf.rhs(net_0, x), rtol=0, atol=1e-12 * np.abs(nf.rhs(net_0, x)).max())
        assert np.array_equal(nf.jac(net_c, x), nf.jac(nf.make_network(name, W, 1.7, a + 5.0, PAR[name]), x))
        try:
            net_c["m"][0] = 1.0; assert False                          # frozen
        except ValueError:
            pass
    for bad in (dict(W=[[1.0, 0], [0, 0]]), dict(W=[[0, -1.0], [0, 0]]), dict(G=-1.0), dict(G=np.nan),
                dict(m=[0.0]), dict(W=np.zeros((2, 3)))):
        kw = dict(name="NMM1", W=[[0, 1.0], [0, 0]], G=1.0, m=[0.0, 0.0], par=PAR["NMM1"]); kw.update(bad)
        try:
            nf.make_network(**kw); assert False, bad
        except ValueError:
            pass


def test_noise_and_drive_units():
    for name in ("NMM1", "NMM2"):
        net = nf.make_network(name, W3(), 0.0, np.zeros(3), PAR[name])
        D = nf.noise_matrix(net, 0.03)
        n, ts = net["n"], net["ts"]
        k, g = {"NMM1": (5, 325.0), "NMM2": (1, 1 / nodes.TAU_E)}[name]
        assert D.shape == (3 * n, 3) and np.count_nonzero(D) == 3
        assert np.isclose(D[n + k, 1], g * 0.03 / np.sqrt(ts))
        # G = 0 drive equals the single-node convention of synaptic_drive (per second)
        x, pt = state(name, 3)
        X = x.reshape(3, n)
        M, b, _ = sd.drive_constants(dict(pt, par=PAR[name]))
        r = nf.rate_observation(net, X)
        assert np.allclose(nf.deterministic_drive(net, X), M * r / ts + b, rtol=1e-13)
        # with coupling: + G W (r - m) / ts, r the rate observation (r_E, not the transmitted s_E, in NMM2)
        netc = nf.make_network(name, W3(), 1.3, np.full(3, 0.01), PAR[name])
        assert np.allclose(nf.deterministic_drive(netc, X) - nf.deterministic_drive(nf.make_network(name, netc["W"], 0.0, netc["m"], PAR[name]), X),
                           1.3 * netc["W"] @ (r - 0.01) / ts, rtol=1e-12)
        T = np.stack([X, X])                                            # time-batched input
        assert nf.deterministic_drive(netc, T).shape == (2, 3)


def test_nmm2_drive_observes_r_E_not_s_E():
    """Directed edge 0 -> 1 with r_E != s_E at the sender: the drive's long-range term follows r_E while
    the dynamics follow s_E (fails if the drive used the transmitted s_E)."""
    x, _ = state("NMM2", 2)
    X = x.reshape(2, 8).copy()
    X[0, 0], X[0, 4] = 0.04, 0.09                                  # sender r_E != s_E
    net = nf.make_network("NMM2", [[0, 0], [1.0, 0]], 2.0, [0.02, 0.0], PAR["NMM2"])
    net0 = nf.make_network("NMM2", [[0, 0], [1.0, 0]], 0.0, [0.02, 0.0], PAR["NMM2"])
    dX = nf.deterministic_drive(net, X) - nf.deterministic_drive(net0, X)
    assert dX[0] == 0 and np.isclose(dX[1], 2.0 * (0.04 - 0.02) / 1e-3, rtol=1e-13)
    assert not np.isclose(dX[1], 2.0 * (0.09 - 0.02) / 1e-3)
    assert np.isclose(nf.coupling_input(net, X)[1], 2.0 * (0.09 - 0.02))  # dynamics: s_E


if __name__ == "__main__":
    for f in (test_zero_coupling_matches_nodes, test_jacobian_directional_fd, test_one_directed_edge_and_port,
              test_source_versus_rate_and_units, test_frozen_compensation_and_validation, test_noise_and_drive_units,
              test_nmm2_drive_observes_r_E_not_s_E):
        f(); print(f.__name__, "ok")
