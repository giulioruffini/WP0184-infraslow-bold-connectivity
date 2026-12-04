"""Near the Hopf (mu = 0.1 /s) the PING limit cycle must match the leading-order derived SL within
the 5% operational tolerance on fundamental amplitude, nonlinear frequency correction and
cycle-mean rate shift, with numerical spread (initial amplitude, dt/2, cycle blocks) below 0.5%.

Run from manuscript/code/ping with the TN0486 venv:  ../.venv/bin/python tests/test_sl_compare.py
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import sl_compare as sc


def test_near_hopf_cycle():
    for name in ("NMM1", "NMM2"):
        row = sc.compare_point(name, 0.1)
        assert row["within_5pct"], row
        for k in ("amp", "corr", "rate_dc"):
            assert abs(row[k]["rel_err"]) < 0.01, (name, k, row[k])


def test_known_waveform():
    """Synthetic signals with nonzero DC, fundamental and second harmonic, sampled on a grid that
    does not contain the cycle boundaries: cycle detection, means, complex harmonics and phase."""
    import numpy as np, nodes
    node = nodes.NMM2                                    # rate_of reads state 0 as the rate
    w, A, phi = 2 * np.pi * 7.3, 0.8, 0.37
    a0, a1, a2, p1, p2 = 0.05, 0.02, 0.007, 1.1, -0.6
    dt = 1e-3
    t = 0.000123 + np.arange(0, 3.0, dt)
    X = np.zeros((t.size, 8))
    X[:, 1] = A * np.cos(w * t + phi)                    # modal signal (p = e_1)
    X[:, 0] = a0 + a1 * np.cos(w * t + p1) + a2 * np.cos(2 * w * t + p2)
    p = np.zeros(8, complex); p[1] = 1.0
    x_eq = np.zeros(8)
    tc = sc.cycles(t, X, x_eq, p)
    assert np.allclose(np.diff(tc), 2 * np.pi / w, rtol=1e-6)
    assert np.allclose(np.cos(w * tc + phi), 0, atol=1e-5) and np.all(np.sin(w * tc + phi) < 0)
    st = sc.cycle_stats(node, t, X, x_eq, p, 0.01, tc)
    assert abs(st["omega"] / w - 1) < 1e-6
    assert abs(st["amp"] - A / 2) < 1e-5 * A
    assert abs(np.angle(np.exp(1j * (st["phase"] + np.pi / 2)))) < 1e-4
    assert abs(st["rate_dc"] - (a0 - 0.01)) < 1e-7
    assert abs(st["c1r"] - a1 / 2 * np.exp(1j * (p1 - phi - np.pi / 2))) < 1e-5 * a1
    assert abs(st["c2r"] - a2 / 2 * np.exp(1j * (p2 - 2 * phi - np.pi))) < 1e-5 * a1


def test_timestamps():
    """rk4_record sample k is the state at time k * every * dt (sample 0 = initial state)."""
    import numpy as np, nodes, normal_form as nf
    node = nodes.NMM2
    par, x_h, *_ = nf.hopf(node, 1.0, 1.2)
    x0 = x_h + 1e-3
    X, st = sc.rk4_record(2, x0.copy(), float(par), 0.025, 40, 10)
    assert st == 0 and np.array_equal(X[0], x0) and X.shape[0] == 5
    Y, _ = sc.rk4_record(2, x0.copy(), float(par), 0.025, 10, 10)
    assert np.array_equal(X[1], Y[-1])


if __name__ == "__main__":
    for f in (test_known_waveform, test_timestamps, test_near_hopf_cycle):
        f(); print(f.__name__, "ok")
