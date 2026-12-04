"""Bridge-split increments for the full-record refinement (noise_bridge_refine.py)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import noise_bridge_refine as nb

DT = 1e-3


def draw(sizes, seed=(1, 2)):
    inc = nb.BridgeIncrements(np.random.default_rng(list(seed)), np.random.default_rng(list(seed) + [9]), DT,
                              check_rng=np.random.default_rng(list(seed)))
    return np.concatenate([inc(m) for m in sizes]), inc


def test_chunk_invariance_and_pair_sums():
    a, ia = draw([10000])
    b, ib = draw([3, 1, 4997, 2, 4997])                      # odd sizes cross pair boundaries
    assert np.array_equal(a, b)
    D = np.random.default_rng([1, 2]).standard_normal(5000) * np.sqrt(DT)
    assert np.max(np.abs(a[0::2] + a[1::2] - D)) < 1e-15
    assert ia.summary()["max_abs_D_minus_frozen"] == 0.0 and ib.summary()["max_abs_D_minus_frozen"] == 0.0


def test_moments():
    a, inc = draw([400000])
    s = inc.summary()
    assert abs(s["fine_var_over_half_dt"][0] - 1) < 0.01 and abs(s["fine_var_over_half_dt"][1] - 1) < 0.01
    assert abs(s["fine_pair_corr"]) < 0.01 and abs(s["coarse_bridge_corr"]) < 0.01
    assert abs(a.var() / (DT / 2) - 1) < 0.01


def test_pending_half_kept():
    inc = nb.BridgeIncrements(np.random.default_rng([3]), np.random.default_rng([4]), DT)
    x = inc(1)
    assert inc.pending is not None
    y = inc(1)
    assert inc.pending is None
    D = np.random.default_rng([3]).standard_normal(1) * np.sqrt(DT)
    assert abs(x[0] + y[0] - D[0]) < 1e-16


if __name__ == "__main__":
    for f in (test_chunk_invariance_and_pair_sums, test_moments, test_pending_half_kept):
        f(); print(f.__name__, "ok")
