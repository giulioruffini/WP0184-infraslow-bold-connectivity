"""Nested bridge increments at dt/4 (noise_bridge_dt4.py)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import noise_bridge_dt4 as nd

DT = 1e-3
S0, S1, S2 = [1, 2], [1, 2, 9], [1, 2, 9, 7]


def level2(sizes):
    l2 = nd.SplitIncrements(nd.level1(S0, S1, DT), np.random.default_rng(S2), DT / 2,
                            check_parent=nd.level1(S0, S1, DT))
    return np.concatenate([l2(m) for m in sizes]), l2


def test_nested_aggregation_and_chunks():
    a, la = level2([40000])
    b, lb = level2([1, 3, 19997, 2, 19997])
    assert np.array_equal(a, b)
    l1 = nd.level1(S0, S1, DT)
    half = np.concatenate([l1(m) for m in (7, 19993)])                              # parent grid dt/2
    assert np.max(np.abs(a[0::2] + a[1::2] - half)) < 1e-16
    D = np.random.default_rng(S0).standard_normal(10000) * np.sqrt(DT)              # original grid dt
    assert np.max(np.abs(a.reshape(-1, 4).sum(1) - D)) < 1e-15
    assert la.summary()["max_abs_parent_minus_copy"] == 0.0 and lb.summary()["max_abs_parent_minus_copy"] == 0.0


def test_moments():
    a, l2 = level2([800000])
    s = l2.summary()
    assert all(abs(v - 1) < 0.01 for v in s["fine_var_over_half_h"]) and abs(s["fine_pair_corr"]) < 0.01
    assert abs(a.var() / (DT / 4) - 1) < 0.01
    assert abs(np.corrcoef(a[0::4], a[2::4])[0, 1]) < 0.01


if __name__ == "__main__":
    for f in (test_nested_aggregation_and_chunks, test_moments):
        f(); print(f.__name__, "ok")
