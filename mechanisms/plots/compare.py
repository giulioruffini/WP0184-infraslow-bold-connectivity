"""Verify the FC maps against the reported angles and correlations."""
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
EDGES = np.triu_indices(82, 1)


def agreement(x, y):
    u, v = (np.linalg.svd(a, hermitian=True)[0][:, 0] for a in (x, y))
    angle = np.degrees(np.arccos(np.clip(abs(u @ v), 0, 1)))
    r = np.corrcoef(x[EDGES], y[EDGES])[0, 1]
    return (angle, r)


def panels(data, stats):
    for group, regime, left, right in (
        ("matched", "cycle", "cycle", "sl1"), ("matched", "damped", "damped", "linear"),
        ("reconstruction", "cycle", "input_only", "observed"),
        ("reconstruction", "cycle", "diagonal", "observed"),
        ("reconstruction", "cycle", "quadratic", "observed"),
    ):
        d = stats[group][regime + "_fitted"]
        ref = d if group == "matched" else d["estimates"][left]
        np.testing.assert_allclose(agreement(data[left], data[right]),
                                   (ref["angle_deg"], ref["pair_r"]), rtol=0, atol=1e-8)
        print(left, right, "degrees and Pearson r", *agreement(data[left], data[right]))
    for regime, rounded in (("cycle", [33, 8, 2]), ("damped", [29, 9, 4])):
        estimates = stats["reconstruction"][regime + "_fitted"]["estimates"]
        assert [round(estimates[n]["angle_deg"]) for n in ("input_only", "diagonal", "quadratic")] == rounded
        assert estimates["exact"]["angle_deg"] < .01


if __name__ == "__main__":
    with np.load(HERE / "maps.npz") as data:
        panels(data, json.loads((HERE / "contrasts.json").read_text()))
    saved = json.loads((HERE / "two_tones.json").read_text())
    a, b = [np.asarray(saved[k]) for k in ("simulated", "predicted")]
    assert a.shape == b.shape == (3321,)
    assert sum(a > 0) == 2871 and sum(a < 0) == 450
    assert sum(np.sign(a) != np.sign(b)) == 1
    np.testing.assert_allclose(np.linalg.norm(b-a)/np.linalg.norm(a),
                               saved["steps"]["4000"][-1]["relative_error"], atol=2e-12, rtol=0)
