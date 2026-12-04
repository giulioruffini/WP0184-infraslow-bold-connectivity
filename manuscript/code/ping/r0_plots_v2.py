"""Corrected R0 component-spectrum figure (full-range axes) from the saved R0 tables; the original figure is kept.

    python3 r0_plots_v2.py
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "notes", "2026-10-17_klaus_campaign_review", "R0")
dst = os.path.join(OUT, "component_spectrum_v2.png")
if os.path.exists(dst):
    raise SystemExit("refusing to overwrite component_spectrum_v2.png")
obs = json.load(open(os.path.join(OUT, "t01_observation.json")))
colors = {"local": "C0", "direct": "C1", "long_range": "C2", "tonic_transient": "C7"}
fig, axs = plt.subplots(1, 2, figsize=(9.5, 3.8))
for ax, level in zip(axs, ("drive", "bold")):
    lo, hi = 0.0, 1.0
    for i in range(4):
        s = obs["spectra"][f"{level}|node{i}|W1"]
        C = np.array(s["band_cov"]); auto = np.diag(C) / s["P_full"]; cross = (C.sum() - np.trace(C)) / s["P_full"]
        bottom = 0.0
        for a, v in zip(s["components"], auto):
            ax.bar(i - 0.15, v, width=0.3, bottom=bottom, color=colors[a], label=a if i == 0 else None)
            bottom += v
        ax.bar(i + 0.17, cross, width=0.3, color="k", label="sum of cross terms" if i == 0 else None)
        lo, hi = min(lo, cross), max(hi, bottom, cross)
    pad = 0.08 * (hi - lo)
    ax.set_ylim(lo - pad, hi + pad)
    ax.axhline(1, color="0.5", lw=0.6); ax.axhline(0, color="0.3", lw=0.6)
    ax.set_xticks(range(4)); ax.set_xlabel("synthetic node")
    ax.set_ylabel("fraction of full band power (dimensionless)")
    ax.set_title(f"{level}: W1, 0.01-0.1 Hz; autos stacked, cross terms in black", fontsize=8)
axs[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(dst, dpi=150)
