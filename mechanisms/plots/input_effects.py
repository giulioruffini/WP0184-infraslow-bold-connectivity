"""Reconstruct Figure 9 from simulated BOLD covariance sums without global signal regression."""
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REGIMES = ("cycle", "damped")
ORDER = ("background", "independent", "fitted")
EDGES = np.triu_indices(82, 1)
UPPER = np.triu_indices(82)


def fc(row):
    """Normalize once after summing the selected runs and both 1,000 s windows."""
    a = np.empty((82, 82))
    a[UPPER] = a[UPPER[::-1]] = row
    sd = np.sqrt(np.diag(a))
    assert np.all(sd > 0)
    return (a / np.outer(sd, sd))[EDGES]


def summary(data, reg):
    w = data["weights"]

    def point(row):
        f = fc(row)
        return np.array([f.mean(), np.corrcoef(f, w)[0, 1]])

    result = {}
    for mode in ORDER:
        values = data[reg + "_" + mode]
        assert values.shape == (6, 3403)
        total = values.sum(0)
        omit = np.stack([point(total - sample) for sample in values])
        result[mode] = dict(value=point(total), se=np.sqrt(5) * omit.std(0),
                            runs=np.stack([point(x) for x in values]), fc=fc(total))
    return result


def check():
    rounded = {"cycle": [[.09, .52], [.32, .54], [.45, .40]],
               "damped": [[.11, .61], [.39, .48], [.53, .34]]}
    with np.load(HERE / "pooled.npz") as data:
        for i, reg in enumerate(REGIMES):
            group = summary(data, reg)
            np.testing.assert_array_equal(np.round([group[k]["value"] for k in ORDER], 2), rounded[reg])
            for a, b in zip(ORDER, ORDER[1:]):
                changes = group[b]["runs"] - group[a]["runs"]
                assert np.all(changes * (group[b]["value"] - group[a]["value"]) > 0)
            delta = group["fitted"]["fc"] - group["independent"]["fc"]
            r = np.corrcoef(delta, data["weights"])[0, 1]
            assert len(delta) == 3321 and (delta < 0).sum() == (301, 43)[i]
            assert round(float(r), 3) == (-.215, -.240)[i]
            print(reg, "mean change", delta.mean(), "pairs decreasing", (delta < 0).sum(),
                  "correlation of change with tract strength", r)


if __name__ == "__main__":
    check()
