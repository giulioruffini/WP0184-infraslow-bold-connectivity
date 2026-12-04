"""Paired and independent-seed FC comparisons from frozen saved coefficients.

No new trajectories or parameters. Both seed assignments are reported, with
within-model cross-seed repeatability. Windows are not independent replicates.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "manuscript/code/ping"))
import r1_stage3 as s3

W = np.asarray(s3.setup()["net"]["W"])
IX = np.triu_indices(82, 1)
SOURCES = {}
DATA = {}


def load(path, expected):
    path = ROOT / path
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest == expected, str(path)
    SOURCES[str(path.relative_to(ROOT))] = digest
    with np.load(path) as a:
        cf = a["coef"][:, :, 0]
        comp = a["bold_component_coef"]
        closure = np.linalg.norm(comp.sum(0) - cf[2]) / np.linalg.norm(cf[2])
        assert closure < 1e-9
        return dict(rate=cf[0], drive=cf[1], BOLD=cf[2],
                    BOLD_without_direct_noise=comp[0] + comp[1],
                    BOLD_direct_noise=comp[2])


def edges(a):
    cov = a.real @ a.real.T + a.imag @ a.imag.T
    variance = np.diag(cov)
    assert np.all(np.isfinite(cov)) and np.all(variance > 0)
    return (cov / np.sqrt(variance[:, None] * variance[None, :]))[IX]


def corr(x, y):
    x, y = x - x.mean(), y - y.mean()
    assert np.linalg.norm(x) > 1e-9 and np.linalg.norm(y) > 1e-9
    return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def compare(test, seed, reference, ref_seed, signal, window):
    a, b = DATA[test, seed][signal][window], DATA[reference, ref_seed][signal][window]
    x, y = edges(a), edges(b)
    return dict(test=test, seed=seed, reference=reference, ref_seed=ref_seed,
                same_seed=seed == ref_seed, signal=signal, window=window + 1,
                nodes=82, edges=len(x), r=corr(x, y),
                rmse=float(np.sqrt(np.mean((x-y)**2))),
                test_r_sc=corr(x, W[IX]), reference_r_sc=corr(y, W[IX]),
                power_ratio=float(np.median(np.sum(abs(a)**2, axis=1) /
                                           np.sum(abs(b)**2, axis=1))))


for seed in (4101, 4102):
    for arm in ("native", "hpass", "lpass"):
        base = ROOT / "notes/2026-10-22_klaus_noisyf"
        cid = f"s3b_q2m{arm}_a1_b0.5_ell0.6_c100_seed{seed}_dt0.25ms"
        result = json.loads((base / "results" / f"{cid}.json").read_text())
        path = (base / "records" / f"{cid}.npz").relative_to(ROOT)
        DATA["PING_" + arm, seed] = load(path, result["npz_sha256"])
    base = ROOT / "notes/2026-10-22_klaus_slcal"
    result = json.loads((base / "results" / f"slcal_minus_seed{seed}.json").read_text())
    DATA["SL_X1", seed] = load(result["archive"], result["npz_sha256"])
    for readout in ("X2_local", "X2_reconstructed"):
        spec = result["light"][readout]
        DATA["SL_" + readout, seed] = load(spec["file"], spec["sha256"])

rows = []
signals = tuple(DATA["PING_native", 4101])
models = sorted({key[0] for key in DATA})
for test in models:
    for seed in (4101, 4102):
        for ref_seed in (4101, 4102):
            for signal in signals:
                for window in (0, 1):
                    rows.append(compare(test, seed, "PING_native", ref_seed, signal, window))
repeatability = [compare(model, 4101, model, 4102, signal, window)
                 for model in models for signal in signals for window in (0, 1)]
result = dict(sources=SOURCES, comparisons=rows, within_model=repeatability,
              scope="Two independent seeds only; seed4101 contributed calibration targets. "
                    "Within each seed noise is shared across models/arms. Crossed assignments use "
                    "independent paths with the same specified distribution. No confidence intervals "
                    "or equivalence claim. Direct-noise removal is an observation diagnostic on "
                    "unchanged noisy trajectories, not removal of dynamical noise.")
(OUT / "noise_crosscheck.json").write_text(json.dumps(result, indent=2) + "\n")
lines = ["# Shared noise inflates finite-window FC agreement", "",
         result["scope"], "", "All 12 archive hashes and component closures pass. "
         "Signed FC uses all 82 nodes (3,321 edges), identical primary ISO band and "
         "absolute windows [1000,2000) / [2000,3000) s. Ranges cover both seed "
         "assignments and both windows; they are not confidence intervals.", "",
         "| Model/arm vs native PING− | Observable | Same-noise FC r | Independent-noise FC r | Own cross-seed FC r |",
         "|---|---|---:|---:|---:|"]
def span(values):
    return f"{min(values):.3f}–{max(values):.3f}"
for model in models:
    for signal in ("rate", "BOLD", "BOLD_without_direct_noise"):
        same = [v["r"] for v in rows if v["test"] == model and v["signal"] == signal and v["same_seed"]]
        independent = [v["r"] for v in rows if v["test"] == model and v["signal"] == signal and not v["same_seed"]]
        own = [v["r"] for v in repeatability if v["test"] == model and v["signal"] == signal]
        lines.append(f"| {model} | {signal} | {span(same)} | {span(independent)} | {span(own)} |")
lines += ["", "The low independent-seed similarity must be compared with native PING−'s own "
          "repeatability. It does not by itself reject equality of ensemble FC. The high same-noise "
          "similarity tests response to the same forcing, not reproducibility across realizations. "
          "The direct-noise-removed diagnostic retains noise-driven neural activity and its cross terms."]
(OUT / "noise_crosscheck.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
