"""Saved SL BOLD against SC and the existing empirical fitting target.

Flagged first-order SL+ scores remain diagnostics; small power is not a reason
to set a Pearson correlation to zero. No new trajectories or parameter fits.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "manuscript/code/ping"))
import network82_calib as cal
import r1_fc_score_saved as fs
import r1_stage3 as s3

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
target = cal.load_target()
ix = np.triu_indices(82, 1)
sc = np.asarray(s3.setup()["net"]["W"])[ix]
out = dict(target=cal.TARGET, target_sha256=sha(cal.TARGET), sources={}, settings={},
           convention="SC: signed per-record FC edge Pearson. Empirical: per-record "
           "rectify/cap/Fisher transform, average realizations within each window, "
           "score, then average window scores. Existing fitting target, not held-out validation. "
           "Flagged SL+ X1 is diagnostic, not resolved FC. All observations are mathematical "
           "signed-rate surrogates with the physical qualifications in the production report.")
base = ROOT / "notes/2026-10-22_klaus_slcal"
for branch, ids, suffix in (("plus", (1401, 1402), "ic"), ("minus", (4101, 4102), "seed")):
    for readout in ("native", "X1", "X2_local", "X2_reconstructed"):
        rows = []
        zbars = {0: [], 1: []}
        for realization in ids:
            cid = f"slcal_{branch}_{suffix}{realization}"
            result = json.loads((base / "results" / f"{cid}.json").read_text())
            if readout == "native":
                path = ROOT / result["native_normalization"]["source"]
                expected = result["native_normalization"]["sha256"]
            elif readout == "X1":
                path = ROOT / result["archive"]
                expected = result["npz_sha256"]
            else:
                spec = result["light"][readout]
                path, expected = ROOT / spec["file"], spec["sha256"]
            assert sha(path) == expected
            out["sources"][str(path.relative_to(ROOT))] = expected
            with np.load(path) as a:
                for w in (0, 1):
                    A = a["coef"][2, w, 0]
                    F = fs.fc_of(A.real @ A.real.T + A.imag @ A.imag.T)
                    assert F is not None
                    score, transformed = fs.score_edges(F[ix], target)
                    assert score is not None
                    flag = a["flag"][2, w, 0] if readout in ("native", "X1") else a["flag"][2, w]
                    power = a["power"][2, w, 0] if readout in ("native", "X1") else a["power"][2, w]
                    rows.append(dict(realization=realization, window=w+1,
                                     r_sc=float(np.corrcoef(F[ix], sc)[0, 1]),
                                     flags=int(flag.sum()), power_median=float(np.median(power)),
                                     empirical=score))
                    zbars[w].append(transformed)
        out["settings"][f"{branch}_{readout}"] = dict(records=rows, empirical=fs.ensemble(zbars, target),
                         diagnostic_only=any(r["flags"] for r in rows))
(OUT / "sl_target_scores.json").write_text(json.dumps(out, indent=2) + "\n")
lines = ["# SL BOLD against SC and empirical FC", "", out["convention"], "",
         "| Branch/readout | Signed FC–SC r (record/window range) | Empirical pattern r | Fisher-z RMSE | Status |",
         "|---|---:|---:|---:|---|"]
for key, value in out["settings"].items():
    values = [r["r_sc"] for r in value["records"]]
    e = value["empirical"]
    status = "82/82 low-band flagged in every window; diagnostic only" if value["diagnostic_only"] else "No low-band flags"
    lines.append(f"| {key} | {min(values):.3f} to {max(values):.3f} | {e['mean_z_pearson']:.3f} | {e['mean_z_rmse']:.3f} | {status} |")
lines += ["", "First-order noise-free SL has negligible ISO power relative to PING, but this does not "
          "mathematically imply zero FC or zero FC–SC/empirical correlation: Pearson FC is invariant "
          "to positive rescaling of regional signals. At exactly zero variance FC is undefined. "
          "The tiny flagged output supplies no resolved FC claim. Noise-driven SL retains ISO supplied "
          "by noise and may acquire structural covariance through coupling without generating ISO by "
          "sigmoid quadratic mixing. Empirical scoring against a fixed target does not use PING's noise "
          "realization as the comparator; its across-seed stability remains a separate question."]
(OUT / "sl_target_scores.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
