"""82-region fixed-point sampler (network82.py): pinned structure, block Jacobian action, dense reference, old sampler,
chunk invariance and guards."""
import os, shutil, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import network82 as n82, network_compare as nk, network_fields as nfd, network_checkpoint as ck, noise_compare as nc

_CACHE = {}


def _built(name, gname):
    if (name, gname) not in _CACHE:
        _CACHE[(name, gname)] = n82.build82(name, n82.couplings(name)[gname])
    return _CACHE[(name, gname)]


def _src(dW):
    k = {"n": 0}
    def f(m, agg):
        a = dW[k["n"]:k["n"] + m]; k["n"] += m; return a
    return f


def test_structure_pinned():
    W, labels, prov = n82.load_sc82()
    assert np.isclose(prov["rho"], 238.79645, rtol=1e-7) and np.isclose(np.max(np.linalg.eigvalsh(W)), 1.0, rtol=1e-12)
    assert labels[0] == "L_bankssts" and labels[67].startswith("R_") and labels[-1] == "Rthal"
    assert int((W[68:, 68:] > 0).sum()) == 152
    old = n82.DATA
    with tempfile.TemporaryDirectory() as tmp:
        for f in ("strucMatrix_with_sctx.csv", "strucLabels_with_sctx.csv"):
            shutil.copy(os.path.join(old, f), tmp)
        with open(os.path.join(tmp, "strucMatrix_with_sctx.csv"), "a") as fh:
            fh.write(" ")
        try:
            n82.DATA = tmp
            try:
                n82.load_sc82(); raise AssertionError("altered SC accepted")
            except ValueError:
                pass
        finally:
            n82.DATA = old


def test_equilibria_and_block_jacobian():
    rng = np.random.default_rng(0)
    for name in ("NMM1", "NMM2"):
        for gname in ("G*", "G_hi"):
            R, net, xs, eq, _, _ = _built(name, gname)
            assert eq["newton_converged"] and eq["stable"] and eq["rates_positive"], (name, gname)
            Jb, D = n82.jac_blocks(net, xs)
            Y = rng.standard_normal((82, R["n"]))
            dense = nfd.jac(net, xs) @ Y.ravel()
            assert np.allclose(n82.jac_action(net, Jb, D, Y).ravel(), dense, rtol=1e-12, atol=1e-9 * np.max(np.abs(dense)))


def test_kernel_matches_dense_reference():
    for name in ("NMM1", "NMM2"):
        R, net, xs, _, _, _ = _built(name, "G_hi")
        dt = n82.STEPS[name][0]
        dW = np.random.default_rng(1).standard_normal((40, 82)) * np.sqrt(dt)
        o = n82.run82(R, net, nc.SIGMA0[name], dt, 20 * dt, 20 * dt, _src(dW), 1, xs, store_s=10 * dt)
        X, Y = n82.reference_steps(R, net, nc.SIGMA0[name], dt, dW, xs)
        assert np.allclose(o["final"]["x"], X, rtol=1e-12, atol=1e-12)
        assert np.allclose(o["final"]["y"], Y, rtol=1e-9, atol=1e-13 * max(1.0, np.max(np.abs(Y))))


def test_matches_old_sampler_on_chain():
    """On the three-node chain the new kernel reproduces run_network's PING and Jacobian observations."""
    for name in ("NMM1", "NMM2"):
        R, net, xs, eq = ck.build(name, "fixed_noise", "chain", True, dict(m_pooled=nk.reduced_setup(name, "fixed_noise")["a0"] + 1e-4))
        dt = n82.STEPS[name][0]
        dW = np.random.default_rng(2).standard_normal((200, 3)) * np.sqrt(dt)
        init = nk.initial_conditions(R, net, 401, x_star=xs)
        old = nk.run_network(R, net, nc.SIGMA0[name], dt, 100 * dt, 100 * dt, _src(dW), 1, init, x_star=xs, store_s=10 * dt)
        new = n82.run82(R, net, nc.SIGMA0[name], dt, 100 * dt, 100 * dt, _src(dW), 1, xs, store_s=10 * dt)
        assert np.array_equal(old["t"], new["t"])
        assert np.array_equal(old["f"][0], new["f"][0]) and np.array_equal(old["f"][7], new["f"][3])
        for co, cn in ((5, 1), (6, 2)):
            assert np.allclose(old["f"][co], new["f"][cn], rtol=1e-12, atol=1e-15)
        assert np.allclose(old["a_mean"][0], new["a_mean"][0], rtol=1e-14) and np.allclose(old["a_mean"][3], new["a_mean"][1], rtol=1e-12)


def test_chunk_invariance_and_guards():
    R, net, xs, _, _, _ = _built("NMM2", "G*")
    dt = n82.STEPS["NMM2"][0]
    dW = np.random.default_rng(3).standard_normal((40, 82)) * np.sqrt(dt)
    a = n82.run82(R, net, nc.SIGMA0["NMM2"], dt, 20 * dt, 20 * dt, _src(dW), 1, xs, store_s=10 * dt, chunk=7)
    b = n82.run82(R, net, nc.SIGMA0["NMM2"], dt, 20 * dt, 20 * dt, _src(dW), 1, xs, store_s=10 * dt)
    assert np.array_equal(a["f"], b["f"]) and np.array_equal(a["a_mean"], b["a_mean"]) and np.array_equal(a["final"]["y"], b["final"]["y"])
    bad = xs.reshape(82, -1).copy(); bad[5, 1] = -1e6
    try:
        n82.run82(R, net, nc.SIGMA0["NMM2"], dt, 20 * dt, 20 * dt, _src(dW), 1, bad.ravel(), store_s=10 * dt)
        raise AssertionError("guard did not trip")
    except FloatingPointError:
        pass
    for kw in (dict(store_s=3.3 * dt), dict(chunk=0), dict(chunk=2.5), dict(agg=0), dict(agg=True), dict(store_s=1e-7 * dt),
               dict(x_star=np.full(xs.size, np.nan)), dict(x_star=xs[:-1])):
        args = dict(store_s=10 * dt, agg=1, x_star=xs); args.update(kw)
        x_star = args.pop("x_star"); agg = args.pop("agg")
        try:
            n82.run82(R, net, nc.SIGMA0["NMM2"], dt, 20 * dt, 20 * dt, _src(dW), agg, x_star, **args)
            raise AssertionError(f"{kw} accepted")
        except ValueError:
            pass


def test_setup_rejection():
    _, _, _, eq, _, _ = _built("NMM2", "G_hi")
    assert len(eq["spectrum"]) == eq["n_eig"] == 656 and len(eq["x_star"]) == 82 and "checkpoint_json" in eq["hashes"]
    n82.check_setup(eq)
    n82.check_setup(dict(eq, tonic_positive=False))                 # signed effective input: recorded, not rejected
    for k, v in (("newton_converged", False), ("x_star_finite", False), ("spectrum_finite", False), ("residual_relative", 2e-10), ("stable", False),
                 ("rates_positive", False)):
        try:
            n82.check_setup(dict(eq, **{k: v})); raise AssertionError(f"{k} accepted")
        except ValueError:
            pass


if __name__ == "__main__":
    for f in (test_structure_pinned, test_equilibria_and_block_jacobian, test_kernel_matches_dense_reference,
              test_matches_old_sampler_on_chain, test_chunk_invariance_and_guards, test_setup_rejection):
        f(); print(f.__name__, "ok", flush=True)
