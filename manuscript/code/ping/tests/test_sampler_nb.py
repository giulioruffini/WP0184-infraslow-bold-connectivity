"""Compiled sampler against the canonical Python Heun implementation (ou_pilot.BATCH right-hand
sides, ou_pilot.observables) on identical supplied Brownian increments.

Run from manuscript/code/ping with the TN0486 venv:  ../.venv/bin/python tests/test_sampler_nb.py
"""
import os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import ou_pilot as op, sampler_nb as sn


def canonical(name, x0, par, p, L, sigma, dt, dW, nburn, store_every):
    rhs = op.BATCH[name]
    x = x0[:, None].copy(); Lc = (L * sigma)[:, None]
    tr = op.Tracker(name, 1); out = []
    for k, w in enumerate(dW):
        f0 = rhs(x, np.array([par]))
        xp = x + f0 * dt + Lc * w
        x = x + 0.5 * (f0 + rhs(xp, np.array([par]))) * dt + Lc * w
        tr.update(x, k)
        if k >= nburn and (k - nburn) % store_every == 0:
            out.append(abs(np.conj(p) @ (x[:, 0] - x0)) ** 2)
    return np.array(out), tr.lo[:, 0], tr.hi[:, 0]


def test_identical_increments():
    for name, dt in (("NMM1", 1e-4), ("NMM2", 5e-2)):
        node, pts, L, sigma, c1 = op.setup(name)
        for pt in pts:                           # all three operating points
            rng = np.random.default_rng(42)
            n = 20000
            dW = rng.standard_normal(n) * np.sqrt(dt)
            ref, lo_r, hi_r = canonical(name, pt["x"], pt["par"], pt["p"], L, sigma, dt, dW, 5000, 20)
            stream = iter([dW])
            pw, lo, hi = sn.run(name, pt["x"], pt["par"], pt["p"], L, sigma, dt, n, 5000, 20,
                                lambda m: next(stream))
            assert pw.shape == ref.shape
            assert np.max(np.abs(pw - ref)) <= 1e-9 * np.max(ref), (name, np.max(np.abs(pw - ref)))
            assert np.allclose(lo, lo_r, rtol=1e-11, atol=1e-14) and np.allclose(hi, hi_r, rtol=1e-11, atol=1e-14)
            assert abs(pw.mean() - ref.mean()) <= 1e-10 * ref.mean() and abs(pw.var() - ref.var()) <= 1e-9 * ref.var()


def test_chunking_invariance():
    name, dt = "NMM2", 5e-2
    node, pts, L, sigma, c1 = op.setup(name)
    rng = np.random.default_rng(7); n = 30000
    dW = rng.standard_normal(n) * np.sqrt(dt)
    def stream():
        pos = {"k": 0}
        def nxt(m):
            a = dW[pos["k"]:pos["k"] + m]; pos["k"] += m; return a
        return nxt
    args = (name, pts[0]["x"], pts[0]["par"], pts[0]["p"], L, sigma, dt, n, 1000, 10)
    one, lo1, hi1 = sn.run(*args, stream())
    two, lo2, hi2 = sn.run(*args, stream(), chunk=777)
    assert np.array_equal(one, two) and np.array_equal(lo1, lo2) and np.array_equal(hi1, hi2)


def test_rejections():
    node, pts, L, sigma, c1 = op.setup("NMM2")
    pt = pts[0]
    base = ("NMM2", pt["x"], pt["par"], pt["p"], L, sigma, 5e-2, 100, 10, 5)
    def expect(exc, *args, **kw):
        try:
            sn.run(*args, **kw)
        except exc:
            return
        raise AssertionError(f"{exc.__name__} not raised")
    good = lambda m: np.zeros(m)
    expect(ValueError, *base, lambda m: np.zeros(m - 1))                        # short increments
    expect(ValueError, *base, lambda m: np.zeros(m + 1))                        # long increments
    expect(ValueError, *base, lambda m: np.full(m, np.nan))                     # non-finite increments
    expect(ValueError, "NMM3", *base[1:], good)                                 # unknown model
    expect(ValueError, "NMM1", *base[1:], good)                                 # wrong vector length
    expect(ValueError, *base[:6], -1.0, *base[7:], good)                        # negative dt
    expect(ValueError, *base[:8], 200, *base[9:], good)                         # nburn > nsteps
    expect(TypeError, *base[:7], 100.0, *base[8:], good)                        # non-integer nsteps
    p_bad = pt["p"].copy(); p_bad[0] = np.nan
    expect(ValueError, *base[:3], p_bad, *base[4:], good)                       # non-finite p


if __name__ == "__main__":
    t0 = time.time()
    for t in (test_identical_increments, test_chunking_invariance, test_rejections):
        t(); print(t.__name__, "ok")
    print(f"{time.time() - t0:.1f} s")
