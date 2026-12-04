"""Render the proposed Figure 7 from the archived condition summaries.

From the project root, run
    manuscript/code/.venv/bin/python review/2026-12-02_mean_input/figure7.py
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


HERE = Path(__file__).resolve().parent
NOTES = HERE.parents[1] / "notes"
WIDTH = 160 / 25.4
ARMS = {-0.5: "neg050", 0.0: "native", 0.5: "pol050"}
TONIC = (-1, 0, 1, 2)


def make_figure():
    with (NOTES / "2026-12-02_klaus_low_tonic_results/state_cells.csv").open() as source:
        cells = {(float(r["tonic_shift_mv"]), float(r["polarization_mv"])): r
                 for r in csv.DictReader(source)}
    with (NOTES / "2026-12-02_klaus_paper_figures/paper_figures.json").open() as source:
        positions = {(r["state"], r["arm"]): r for r in json.load(source)["cells"]}

    reference_input = positions["T0", "native"]["position_mv"]
    reference_rate = float(cells[0, 0]["mean_rate_per_s"])
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 8, "pdf.fonttype": 42,
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.edgecolor": "#53575a", "axes.labelcolor": "#22292d",
        "xtick.color": "#41474b", "ytick.color": "#41474b",
        "lines.solid_capstyle": "round", "legend.frameon": False,
    })
    fig, (neural, bold) = plt.subplots(1, 2, figsize=(WIDTH, 3.06))
    fig.subplots_adjust(left=.10, right=.985, bottom=.19, top=.78, wspace=.37)
    for ax in (neural, bold):
        ax.tick_params(labelsize=7.5, width=.6, length=3)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e2e5e6", lw=.55)

    slow_color = "#187269"
    for tonic in TONIC:
        x, slow_power, mean_rate = [], [], []
        for field, arm in ARMS.items():
            row = cells[tonic, field]
            position = positions[row["state"], arm]
            x.append(position["position_mv"] - reference_input)
            rate_power = float(row["rate_power_to_T0_native_gm"])
            np.testing.assert_allclose(rate_power, position["slow_rate_power_to_unshifted"])
            slow_power.append(rate_power)
            mean_rate.append(float(row["mean_rate_per_s"]) / reference_rate)

        # A segment joins only conditions starting from the same tonic input.
        neural.plot(x, slow_power, "-o", color=slow_color, lw=1.6, ms=4.2,
                    label="Infraslow firing-rate power" if tonic == -1 else None)
        neural.plot(x, mean_rate, "--s", color="#4d515b", lw=1.05, ms=3.5,
                    mfc="white", mew=.8, label="Mean firing rate" if tonic == -1 else None)
        if tonic in (0, 2):
            start = np.array([x[1], slow_power[1]])
            step = np.array([x[2], slow_power[2]]) - start
            neural.annotate("", xy=start + .76 * step, xytext=start + .28 * step,
                            arrowprops=dict(arrowstyle="-|>", mutation_scale=11,
                                            color=slow_color, lw=1.15))
    neural.set(xlim=(-1.73, 2.76), xticks=[-1, 0, 1, 2], ylim=(-.09, 2.54),
               yticks=[0, .5, 1, 1.5, 2, 2.5], ylabel="Fraction of original baseline",
               xlabel="Effective mean input shift (mV-equivalent)")
    neural.legend(loc="lower left", bbox_to_anchor=(-.015, 1.014), borderaxespad=0,
                  fontsize=7.4, handlelength=2.2, labelspacing=.24)

    for field, dodge, color, marker in ((.5, .065, "#aa460a", "s"),
                                        (-.5, -.065, "#306594", "o")):
        rows = [cells[tonic, field] for tonic in TONIC]
        center, low, high = (100 * (np.array([float(r[k]) for r in rows]) - 1)
                             for k in ("ratio_mean", "ratio_ci_low", "ratio_ci_high"))
        bold.errorbar(np.array(TONIC) + dodge, center, yerr=[center - low, high - center],
                      fmt=marker, ms=4.5, color=color, lw=1.2, capsize=2.8,
                      label=("+0.5 mV  depolarization" if field > 0 else
                             "−0.5 mV  hyperpolarization"))
    bold.axhline(0, color="#666b70", lw=.85, zorder=1)
    bold.set(xlim=(-1.38, 2.38), xticks=TONIC, ylim=(-67, 90),
             yticks=[-60, -30, 0, 30, 60, 90], ylabel="Change in slow BOLD power (%)",
             xlabel="Tonic input shift (mV-equivalent)")
    bold.legend(loc="lower left", bbox_to_anchor=(-.015, 1.014), borderaxespad=0,
                fontsize=7.4, handlelength=2.2, labelspacing=.24)
    for ax, title in ((neural, "(a)  Activity of the target parcel"),
                      (bold, "(b)  Response to polarization")):
        ax.text(0, 1.29, title, transform=ax.transAxes, ha="left", va="baseline",
                fontweight="bold", fontsize=8.5, color="#20282b")
    return fig


if __name__ == "__main__":
    figure = make_figure()
    figure.savefig(HERE / "figure7_mean_input.pdf", metadata={"CreationDate": None})
    figure.savefig(HERE / "figure7_mean_input.png", dpi=210)
    plt.close(figure)
