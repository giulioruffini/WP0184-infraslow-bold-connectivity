#!/usr/bin/env python3
"""Recomputation of the primary endpoints of the confirmation from the archives, with code independent of the pinned report.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcslong/confirmation_recompute.py <report.json> <out.json>

Reads the 72 archives that the report names in its design (base/records and arm/records) and forms, with numpy only:
    the trajectory power at the target: the mean over the ten windows of cn_power[window, 0, 25] (BOLD under the reference
    normalization, 0.01 to 0.1 Hz, 0.5 ms cadence), and the natural log of its ratio to the zero-field record of the same state and key;
    the trajectory FC: the mean over the ten windows of win_cov[bold_ref], divided by the square roots of its diagonal, and on the 81
    edges of the target row the contrast of the +0.5 mV record minus the −0.5 mV record;
    the interactions, deeper state minus current state, per key, and their resampling summary with the declared seed and index rule.
It compares these with the values of the report and writes the largest absolute differences. It imports nothing of the project,
admits nothing and estimates nothing new: admission and resolution are those of the report, which found every parcel resolved. If
the report counts an unresolved parcel this script refuses, since it applies no mask.
"""
import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TARGET = 25
SIGNALS = ("rate", "drive", "bold_own", "bold_ref")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(src, out):
    with open(src) as f:
        R = json.load(f)
    with open(os.path.join(HERE, "confirmation_config.json")) as f:
        an = json.load(f)["analysis"]
    E = R["estimands"]; P = E["endpoints"]; D = R["design"]; keys, states, arms, ids = D["keys"], D["states"], D["arms"], D["ids"]
    if E["unresolved"]["parcels"] != 0 or R["resolution"]["trajectories_with_an_unresolved_parcel"] != 0:
        sys.exit("refused: the report counts unresolved parcels and this recomputation applies no mask")
    nk, ns, na = len(keys), len(states), len(arms); power = np.zeros((nk, ns, na)); fc = np.zeros((nk, ns, na, 82, 82)); files = {}
    for d in range(nk):
        for s in range(ns):
            for a in range(na):
                cid = ids[d][s][a]; phase = "base" if arms[a] == an["baseline_arm"] else "arm"; p = os.path.join(HERE, phase, "records", cid + ".npz"); files[cid] = sha(p)
                with np.load(p, allow_pickle=False) as A:
                    cn = np.asarray(A["cn_power"], float); wc = np.asarray(A["win_cov"], float)[SIGNALS.index("bold_ref")]
                if cn.shape[0] != an["windows"] or wc.shape != (an["windows"], 82, 82):
                    sys.exit(f"refused: {cid} does not hold {an['windows']} windows of 82 parcels")
                power[d, s, a] = cn[:, 0, TARGET].mean(); C = wc.mean(axis=0); sd = np.sqrt(np.diag(C)); fc[d, s, a] = C / np.outer(sd, sd)
    ib, ip, im = arms.index(an["baseline_arm"]), arms.index(an["positive_arm"]), arms.index(an["negative_arm"]); s0, s1, s2 = (states.index(an[k]) for k in ("current_state", "intermediate_state", "deeper_state"))
    eff = np.log(power) - np.log(power[:, :, [ib]]); neg = eff[:, :, im]; pos = eff[:, :, ip]; edges = [j for j in range(82) if j != TARGET]
    row = fc[:, :, ip, TARGET][:, :, edges] - fc[:, :, im, TARGET][:, :, edges]
    mine = dict(negative_log_power_by_state=neg, positive_log_power_by_state=pos, power_interaction=neg[:, s2] - neg[:, s0], power_interaction_intermediate=neg[:, s1] - neg[:, s0], fc_contrast_by_state=row,
                fc_row_interaction=row[:, s2] - row[:, s0], fc_row_interaction_intermediate=row[:, s1] - row[:, s0], fc_row_mean_interaction=(row[:, s2] - row[:, s0]).mean(axis=-1), fc_row_mean_by_state=row.mean(axis=-1))
    rng = np.random.default_rng(an["bootstrap"]["seed"]); idx = rng.integers(0, nk, size=(an["bootstrap"]["resamples"], nk)); cmp = {}
    for k, v in mine.items():
        e = P[k]; flat = v.reshape(nk, -1); m = flat[idx].mean(axis=1); lo, hi = np.quantile(m, an["bootstrap"]["interval"], axis=0); se = m.std(axis=0, ddof=1)
        cmp[k] = dict(values=int(flat.size), per_key_max_abs_difference=float(np.max(np.abs(flat - np.asarray(e["per_key"], float).reshape(nk, -1)))),
                      mean_max_abs_difference=float(np.max(np.abs(flat.mean(axis=0) - np.asarray(e["mean"], float).reshape(-1)))),
                      ci95_max_abs_difference=float(max(np.max(np.abs(lo - np.asarray(e["ci95"][0], float).reshape(-1))), np.max(np.abs(hi - np.asarray(e["ci95"][1], float).reshape(-1))))),
                      standard_error_max_abs_difference=float(np.max(np.abs(se - np.asarray(e["standard_error"], float).reshape(-1)))))
    worst = max(max(c[x] for x in c if x != "values") for c in cmp.values())
    O = dict(report=os.path.basename(src), report_sha256=sha(src), script_sha256=sha(os.path.abspath(__file__)), archives=len(files), archives_sha256=hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest(),
             index_sha256=hashlib.sha256(idx.tobytes()).hexdigest(), index_sha256_equals_report=bool(hashlib.sha256(idx.tobytes()).hexdigest() == E["bootstrap"]["index_sha256"]), comparison=cmp, largest_absolute_difference=float(worst),
             recomputed=dict(power_interaction=dict(mean=float(mine["power_interaction"].mean()), per_key=mine["power_interaction"].tolist()),
                             fc_row_mean_interaction=dict(mean=float(mine["fc_row_mean_interaction"].mean()), per_key=mine["fc_row_mean_interaction"].tolist())),
             scope="arithmetic of nine endpoints from the archived window covariances and powers; admission, resolution and the secondary rate, drive, own-normalization, whole-network and mean-window endpoints are not recomputed here")
    with open(out, "w") as f:
        json.dump(O, f, indent=1)
        f.write("\n")
    print(json.dumps({k: v for k, v in O.items() if k != "recomputed"}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
