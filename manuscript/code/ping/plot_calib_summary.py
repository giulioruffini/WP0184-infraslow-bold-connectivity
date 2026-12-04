"""Plot the calibration summary JSON (z-space RMSE vs G per beta; per IC and 3-IC ensemble). Needs only matplotlib.

    python3 plot_calib_summary.py <calib_summary.json> <out.png>
"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main(src, dst):
    out = json.load(open(src)); conds = out["conditions"]; base = out["target"]["mean_only_rmse"]
    betas = sorted({v["beta_over_beta_H"] for v in conds.values()})
    fig, axs = plt.subplots(1, len(betas), figsize=(5 * len(betas), 3.8), sharey=True)
    for ax, b in zip(axs, betas):
        cs = sorted((v for v in conds.values() if v["beta_over_beta_H"] == b), key=lambda v: v["G_over_Gstar"])
        for ic, mk in zip(("402", "403", "404"), ("o", "s", "^")):
            pts = [(v["G_over_Gstar"], v["per_ic"].get(ic, {}).get("score", {}).get("rmse")) for v in cs]
            pts = [p for p in pts if p[1] is not None]
            ax.plot([p[0] for p in pts], [p[1] for p in pts], mk, mfc="none", label=f"IC {ic}")
        ens = [(v["G_over_Gstar"], v["ensemble"]["score"]["rmse"]) for v in cs if v["ensemble"]["score"]]
        ax.plot([p[0] for p in ens], [p[1] for p in ens], "k-", label="3-IC ensemble")
        ax.axhline(base, color="gray", ls="--", label="mean-only baseline")
        ax.set_xscale("log"); ax.set_xlabel("G / G*"); ax.set_title(f"beta = {b:g} beta_H")
    axs[0].set_ylabel("z-space RMSE vs HCP FC"); axs[-1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(dst, dpi=130)


if __name__ == "__main__":
    main(*sys.argv[1:3])
