"""Third bridge level (noise_bridge_dt8.py): aggregation to every parent grid, chunk invariance, moments."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import noise_bridge_dt4 as nd
import noise_bridge_dt8 as n8

DT = 1e-3
S0, S1 = [1, 2], [1, 2, 9]
S3 = S1 + [nd.LEVEL2_TAG, 5]


def level3(sizes):
    l3 = nd.SplitIncrements(n8.level2(S0, S1, DT), np.random.default_rng(S3), DT / 4, check_parent=n8.level2(S0, S1, DT))
    return np.concatenate([l3(m) for m in sizes]), l3


def test_aggregation_all_parents_and_chunks():
    a, la = level3([80000])
    b, lb = level3([1, 3, 5, 39991, 2, 39998])
    assert np.array_equal(a, b)
    l2 = n8.level2(S0, S1, DT); q = np.concatenate([l2(m) for m in (3, 39997)])
    l1 = nd.level1(S0, S1, DT); h = np.concatenate([l1(m) for m in (11, 19989)])
    D = np.random.default_rng(S0).standard_normal(10000) * np.sqrt(DT)
    assert np.max(np.abs(a.reshape(-1, 2).sum(1) - q)) < 1e-16
    assert np.max(np.abs(a.reshape(-1, 4).sum(1) - h)) < 1e-16
    assert np.max(np.abs(a.reshape(-1, 8).sum(1) - D)) < 1e-15
    assert la.summary()["max_abs_parent_minus_copy"] == 0.0 and lb.summary()["max_abs_parent_minus_copy"] == 0.0


def test_moments():
    a, l3 = level3([1600000])
    s = l3.summary()
    assert all(abs(v - 1) < 0.01 for v in s["fine_var_over_half_h"]) and abs(s["fine_pair_corr"]) < 0.01
    assert abs(a.var() / (DT / 8) - 1) < 0.01


if __name__ == "__main__":
    for f in (test_aggregation_all_parents_and_chunks, test_moments):
        f(); print(f.__name__, "ok")
