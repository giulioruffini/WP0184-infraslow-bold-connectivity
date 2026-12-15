"""Rank contralateral partners using the saved covariance matrices and two-tone spectra.

The six starts are the replication units. Ranks of the 34 parcels in a start
are descriptive and need not be independent.
"""
import json
from pathlib import Path

import numpy as np

from tones_gsr import PHASE, covariance, experiment, regress

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "bilateral_covariances.npz"
SUMMARY = HERE / "specificity.json"
UPPER = np.triu_indices(82)
GROUPS = ("cycle_shared", "cycle_fitted", "cycle_none", "damped_shared", "damped_fitted")


def read(path):
    return json.loads(path.read_text())


def correlation(c):
    sd = np.sqrt(np.diag(c))
    assert np.all(sd > 0) and np.all(np.isfinite(sd))
    return c / np.outer(sd, sd)


def remove_mean(c):
    """Residual covariance after fitting the mean of all 82 signals."""
    s = c.sum(axis=0)
    return c - np.outer(s, s) / s.sum()


def block(c):
    return correlation(c)[:34, 34:68]


def unpack(row):
    c = np.zeros((82, 82))
    c[UPPER] = c[UPPER[::-1]] = row
    return c


def scores(c, residual):
    lr = block(residual)
    off = lr[~experiment.MATCH]
    match = lr.diagonal()
    best_other = np.where(experiment.MATCH, -np.inf, lr).max(1)
    margin = match - best_other
    assert np.all(margin != 0)
    power = np.trace(residual[:68, :68])
    return dict(correct=int((margin > 0).sum()), mean_match=float(match.mean()),
                mean_other=float(off.mean()), gap=float(match.mean() - off.mean()),
                median_margin=float(np.median(margin)), high_abs_other=int((abs(off) > .95).sum()),
                power_left_pct=float(100 * power / np.trace(c[:68, :68])),
                first_pc_pct=float(100 * np.linalg.eigvalsh(residual[:68, :68])[-1] / power))


def controls(a):
    with np.load(PHASE / "spectra.npz") as src:
        np.testing.assert_array_equal(src["names"], a["labels"])
        assert src["seed"][0] == 486
        h, _ = experiment.responses(src)
        slow = experiment.slow(486)
        linear = np.einsum("fij,fj->fi", h, slow)
        full = src["hemo"] * (slow + src["spectrum"][0] @ src["mix"].T)
    return {"reference": linear, "both": full, "tone_only": a["tone_only"]}


def analyze(a):
    out = {}
    for key, z in controls(a).items():
        r = regress(z)
        out[key] = scores(covariance(z, z), covariance(r, r))
    for key in sorted(set(a) - {"labels", "tone_only"}):
        rows = [scores(c, remove_mean(c)) for c in map(unpack, a[key])]
        assert len(rows) == 6
        out[key] = dict(by_start=[r["correct"] for r in rows],
                        mean={k: float(np.mean([r[k] for r in rows])) for k in rows[0]},
                        total=sum(r["correct"] for r in rows))
    assert out["tone_only"]["high_abs_other"] == 1089
    assert out["damped_shared_simulation"]["by_start"] == [33, 34, 34, 34, 34, 34]
    assert out["damped_shared_quadratic"]["total"] == 200
    assert out["damped_shared_earlier"]["total"] == 202
    return out


if __name__ == "__main__":
    with np.load(ARCHIVE, allow_pickle=False) as data:
        summary = analyze(data)
    experiment.compare(summary, read(SUMMARY))
    for group in GROUPS:
        print(group, {name: summary[f"{group}_{name}"]["total"]
                      for name in ("simulation", "quadratic", "squares")})
