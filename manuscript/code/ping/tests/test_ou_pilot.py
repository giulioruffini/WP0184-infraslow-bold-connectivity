"""Checks for ou_pilot.py: batched right-hand sides equal the single-node ones; the noise
calibration reproduces Kaiti's physical values (notes/2026-10-09_kaiti_step1).

Run from manuscript/code/ping:  python tests/test_ou_pilot.py
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nodes, ou_pilot as op


def test_batch_rhs():
    for name in ("NMM1", "NMM2"):
        node, pts, *_ = op.setup(name)
        rng = np.random.default_rng(3)
        X = np.stack([pt["x"] * (1 + 1e-3 * rng.standard_normal(node["n"])) for pt in pts], axis=1)
        par = np.array([pt["par"] for pt in pts])
        B = op.BATCH[name](X, par)
        for j, pt in enumerate(pts):
            ref = node["rhs"](X[:, j], pt["par"])
            assert np.max(np.abs(B[:, j] - ref)) <= 1e-12 * (1 + np.max(np.abs(ref)))


def test_noise_calibration():
    _, _, _, s1, _ = op.setup("NMM1")
    _, _, _, s2, _ = op.setup("NMM2")
    assert abs(op.sigma_physical("NMM1", s1) - 0.0286458157495) / 0.0286458157495 < 1e-8
    assert abs(op.sigma_physical("NMM2", s2) - 0.000996749011002) / 0.000996749011002 < 1e-8
    assert abs(s2 - 0.03151997130) / 0.03151997130 < 1e-8


def test_band_power_parseval():
    rng = np.random.default_rng(5)
    for n in (1000, 1001):
        y = rng.standard_normal(n)
        total = op.band_power_variance(y, 1.0, band=(0.0, 0.5))
        assert abs(total - np.var(y)) < 1e-12 * np.var(y) * 10, (n, total, np.var(y))


if __name__ == "__main__":
    for t in (test_batch_rhs, test_noise_calibration, test_band_power_parseval):
        t(); print(t.__name__, "ok")
