"""Bridge increments for the network refinement (network_refine.py)."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import network_refine as nr, network_compare as nk


def test_parent_matches_original_fine_stream():
    h = nk.DT_S["NMM1"] / 2
    incs, _ = nr.node_increments("NMM1", 3, h)
    orig = nk.increment_source("NMM1", "osc_noise", 401, 3, h)
    assert np.array_equal(incs(1000, 1), orig(1000, 1))


def test_split_odd_chunks_and_aggregation():
    h = nk.DT_S["NMM2"] / 2
    a, sa = nr.node_increments("NMM2", 3, h, split=True)
    b, _ = nr.node_increments("NMM2", 3, h, split=True)
    x = a(4000, 1)
    y = np.vstack([b(k, 1) for k in (1, 3, 1995, 1, 2000)])
    assert np.array_equal(x, y)
    parent, _ = nr.node_increments("NMM2", 3, h)
    P = parent(2000, 1)
    assert np.max(np.abs(x[0::2] + x[1::2] - P)) < 1e-17
    for s in sa:
        assert s.summary()["max_abs_pair_sum_minus_parent"] < 1e-17
    big, _ = nr.node_increments("NMM2", 3, h, split=True)
    z = big(400000, 1)
    assert np.all(np.abs(z.var(0) / (h / 2) - 1) < 0.01)
    assert abs(np.corrcoef(z[0::2, 0], z[1::2, 0])[0, 1]) < 0.01
    try:
        a(10, 2); assert False
    except ValueError:
        pass


def test_nested_depths_aggregate_to_every_parent():
    h = nk.DT_S["NMM1"] / 2
    seqs = {}
    for d in (0, 1, 2, 3):
        f, _ = nr.node_increments("NMM1", 3, h, depth=d)
        seqs[d] = f(1000 * 2 ** d, 1)
    for d in (1, 2, 3):
        x = seqs[d]
        for up in range(1, d + 1):
            agg = x.reshape(-1, 2 ** up, 3).sum(1)
            assert np.max(np.abs(agg - seqs[d - up])) < 1e-16 * 4 ** up, (d, up)
    a, _ = nr.node_increments("NMM1", 3, h, depth=3)
    b, _ = nr.node_increments("NMM1", 3, h, depth=3)
    x = a(8000, 1); y = np.vstack([b(k, 1) for k in (3, 1, 7, 3989, 4000)])
    assert np.array_equal(x, y)
    big, srcs = nr.node_increments("NMM1", 3, h, depth=2)
    z = big(800000, 1)
    assert np.all(np.abs(z.var(0) / (h / 4) - 1) < 0.01)
    for s in srcs:
        assert abs(s.summary()["fine_pair_corr"]) < 0.01
    try:
        nr.node_increments("NMM1", 3, h, depth=4); assert False
    except ValueError:
        pass


if __name__ == "__main__":
    for f in (test_parent_matches_original_fine_stream, test_split_odd_chunks_and_aggregation,
              test_nested_depths_aggregate_to_every_parent):
        f(); print(f.__name__, "ok")
