"""Balloon-Windkessel implementation (hemodynamics.py): rest, tones, linear model, timestamps, guards."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import hemodynamics as hd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..")
DT = 1e-3


def test_matrices_match_audit_and_transfer():
    A, B, C = hd.linear_matrices()
    aud = json.load(open(os.path.join(ROOT, "notes", "2026-10-12_kaiti_hemodynamics", "preflight_audit.json")))
    assert np.allclose(A, aud["linear_state_matrix"], rtol=1e-14, atol=1e-15)
    assert np.allclose(B, aud["input_column"]) and np.allclose(C, aud["output_row"], rtol=1e-13, atol=1e-16)
    # numerical Jacobian of the nonlinear field and observation at rest
    import numba  # noqa: F401
    def F(x, u):
        out = np.empty(4); hd._rhs.py_func(x, u, out); return out
    eps = 1e-7; Jn = np.empty((4, 4))
    for j in range(4):
        e = np.zeros(4); e[j] = eps
        Jn[:, j] = (F(hd.REST + e, 1.0) - F(hd.REST - e, 1.0)) / (2 * eps)
        assert abs((hd._bold.py_func(hd.REST + e) - hd._bold.py_func(hd.REST - e)) / (2 * eps) - C[j]) < 1e-7
    assert np.allclose(Jn, A, atol=1e-7)


def test_rest_preserved():
    u = np.ones(20001)
    r = hd.nonlinear_rk4(u, DT)
    assert r["status"] == "ok" and np.max(np.abs(r["y"])) == 0.0
    assert np.max(np.abs(hd.linear_exact(u - 1, DT))) == 0.0
    y, cl = hd.neurotwin_seq(u, DT)
    assert np.max(np.abs(y)) == 0.0 and cl == 0


def test_tones_match_transfer():
    A = 1e-4
    for f0 in (0.01, 0.05, 0.1):
        T = 200 + 5 / f0; n = int(round(T / DT)) + 1; t = np.arange(n) * DT
        u = 1 + A * np.sin(2 * np.pi * f0 * t)
        Hf = hd.transfer(f0)[0]
        m = t >= 200
        X = np.c_[np.sin(2 * np.pi * f0 * t[m]), np.cos(2 * np.pi * f0 * t[m]), np.ones(m.sum())]
        for y in (hd.nonlinear_rk4(u, DT)["y"], hd.linear_exact(u - 1, DT)):
            c = np.linalg.lstsq(X, y[m], rcond=None)[0]
            g = (c[0] + 1j * c[1]) / A                          # A sin -> A Re(H) sin + A Im(H) cos
            assert abs(g - Hf) / abs(Hf) < 1e-3, (f0, g, Hf)


def test_linear_exact_vs_rk4_superposition_timestamps():
    rng = np.random.default_rng(0)
    w1 = np.cumsum(rng.standard_normal(30001)) * 1e-4; w2 = np.sin(np.arange(30001) * 1e-3)
    y1, y2, y12 = hd.linear_exact(w1, DT), hd.linear_exact(w2, DT), hd.linear_exact(w1 + w2, DT)
    assert np.max(np.abs(y1 + y2 - y12)) < 1e-12 * np.max(np.abs(y12))
    assert y1.size == w1.size and y1[0] == 0.0
    A, B, C = hd.linear_matrices()                              # linear RK4 on the same interpolant
    x = np.zeros(4); out = [0.0]
    f = lambda x, a: A @ x + B * a
    for i in range(3000):
        a0, a1 = w1[i], w1[i + 1]; am = (a0 + a1) / 2
        k1 = f(x, a0); k2 = f(x + DT / 2 * k1, am); k3 = f(x + DT / 2 * k2, am); k4 = f(x + DT * k3, a1)
        x = x + DT / 6 * (k1 + 2 * k2 + 2 * k3 + k4); out.append(C @ x)
    assert np.max(np.abs(np.array(out) - y1[:3001])) < 1e-10 * np.max(np.abs(y1[:3001]))
    x0 = np.array([1e-3, 2e-3, -1e-3, 5e-4])                     # initial state is reported at sample 0
    assert hd.linear_exact(np.zeros(10), DT, x0=x0)[0] == C @ x0
    r = hd.nonlinear_rk4(np.ones(5), DT, y0=hd.equilibrium(1.0))
    assert r["y"].size == 5 and r["y"][0] == 0.0


def test_half_step_and_equilibrium_init():
    u = 1 + 0.05 * np.sin(np.arange(200001) * DT * 2 * np.pi * 0.07)
    a, b = hd.nonlinear_rk4(u, DT)["y"], hd.nonlinear_rk4(u, DT, sub=2)["y"]
    assert np.max(np.abs(a - b)) < 1e-9 * np.max(np.abs(a))
    for u0 in (0.9, 1.0, 1.2):
        y0 = hd.equilibrium(u0)
        r = hd.nonlinear_rk4(np.full(5001, u0), DT, y0=y0)
        assert np.max(np.abs(r["y"] - r["y"][0])) < 1e-12
        xl = hd.linear_equilibrium(u0)
        yl = hd.linear_exact(np.full(5001, u0 - 1), DT, x0=xl)
        assert np.max(np.abs(yl - yl[0])) < 1e-14


def test_guards_and_clamp():
    u = np.ones(20001); u[1000:] = -200.0                       # strong negative input drives f below zero
    r = hd.nonlinear_rk4(u, DT)
    assert r["y"] is None and r["status"] in ("non-positive f, v or q", "non-finite state") and r["failed_interval"] >= 999
    with np.errstate(all="ignore"):
        y, cl = hd.neurotwin_seq(u, DT)
    assert cl > 0
    for bad in (np.array([1.0]), np.array([1.0, np.nan]), np.ones((2, 2))):
        try:
            hd.nonlinear_rk4(bad, DT); assert False
        except ValueError:
            pass
    for kw in (dict(dt_in=0.0), dict(dt_in=DT, sub=0), dict(dt_in=DT, y0=[0, 1, -1, 1])):
        try:
            hd.nonlinear_rk4(np.ones(3), **kw); assert False
        except ValueError:
            pass
    try:
        hd.equilibrium(0.5); assert False                       # f0 = 1 - 0.5/0.41 < 0
    except ValueError:
        pass


if __name__ == "__main__":
    for fn in (test_matrices_match_audit_and_transfer, test_rest_preserved, test_tones_match_transfer,
               test_linear_exact_vs_rk4_superposition_timestamps, test_half_step_and_equilibrium_init, test_guards_and_clamp):
        fn(); print(fn.__name__, "ok")
