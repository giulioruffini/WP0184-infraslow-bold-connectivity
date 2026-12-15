"""Recompute paired local power and network contributions in the left rostral middle frontal parcel (S14)."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SITE = "L_rostralmiddlefrontal"
TONIC = (-1, 0, 1, 2)
OFFSETS = (0., .5, -.5)
ORDER = ("rate", "filtered_local", "drive", "bold")
STAGES = ("local", "other", "cross")
DRAWS = np.random.default_rng(20261128).integers(0, 8, (20000, 8))


def estimate(log_ratio):
    means = log_ratio[DRAWS].mean(1)
    return (100*np.expm1(np.r_[log_ratio.mean(), np.percentile(means, [2.5, 97.5])])).tolist()


def evaluate(rows, group):
    assert group["point"]["id"] == "cycle_edd72e9d53e7"
    assert group["bootstrap"] == dict(seed=20261128, draws=20000)
    assert len(set(group["keys"])) == 8 and len(rows) == 96
    components, values, effects, changes = {}, {}, {}, []
    for t in TONIC:
        for u in OFFSETS:
            selected = [r for r in rows if (r["tonic_mV"], r["polarization_mV"]) == (t,u)]
            assert [r["start"] for r in selected] == list(range(8))
            a, b = [np.array([r[k] for r in selected]) for k in ("drive", "bold")]
            p = dict(rate=a[:,0]/270**2, filtered_local=b[:,0], drive=a.sum(1), bold=b.sum(1))
            for k in ("rate", "drive", "bold"):
                ref = group["absolute"][str(float(t))]["target"][str(u)][k]
                np.testing.assert_allclose(p[k], ref, rtol=1e-10, atol=0)
            components[t,u] = dict(drive=a, bold=b)
            values[t,u] = p
            if u == 0:
                continue
            change = dict(tonic_mV=t, polarization_mV=u)
            for k in ORDER:
                x = np.log(p[k]/values[t,0][k])
                effects[t,u,k] = x
                change[k] = estimate(x)
            for k in ("drive", "bold"):
                diff = components[t,u][k]-components[t,0][k]
                pp = 100 * diff/values[t,0][k][:,None]
                np.testing.assert_allclose(pp.sum(1), 100*np.expm1(effects[t,u,k]), atol=1e-11)
                change[k+"_contributions"] = dict(zip(STAGES, pp.mean(0).tolist()))
            changes.append(change)
    contrasts = []
    for u in OFFSETS[1:]:
        for t in (0, 1):
            x, y = [effects[j,u,"rate"] for j in (t,t+1)]
            assert np.all(x*y < 0)
            for v in (x,y,y-x):
                lo, hi = estimate(v)[1:]
                assert lo*hi > 0
            contrasts.append(dict(from_tonic_mV=t, to_tonic_mV=t+1, polarization_mV=u,
                                  reversed_starts=int(sum(x*y<0)), ratio_change_percent=estimate(y-x)))
    maximum = max(abs(row["drive"][0]-row["bold"][0]) for row in changes)
    assert maximum < .08
    return dict(parcel=SITE, band_Hz=[.01,.1], paired_starts=8,
                units="Percent change from matched zero polarization, geometric mean and 95% limits",
                contributions="Mean percentage points of total unpolarized power across starts",
                changes=changes, firing_rate_power_contrasts=contrasts,
                maximum_drive_vs_bold_change_difference_pp=maximum)


def compare(x, y):
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for k, v in x.items():
            compare(v, y[k])
    elif isinstance(x, list):
        for v, w in zip(x, y, strict=True):
            compare(v, w)
    elif isinstance(x, float):
        np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-13)
    else:
        assert x == y


if __name__ == "__main__":
    group = json.loads((HERE / "baseline.json").read_text())
    rows = json.loads((HERE / "target_powers.json").read_text())
    summary = evaluate(rows, group)
    compare(summary, json.loads((HERE / "target_changes.json").read_text()))
    print("Paired changes at", SITE, ORDER)
    for row in summary["changes"]:
        print(row["tonic_mV"], row["polarization_mV"], [round(row[k][0], 3) for k in ORDER])
