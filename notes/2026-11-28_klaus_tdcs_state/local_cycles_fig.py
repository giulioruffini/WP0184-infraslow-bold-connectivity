"""Figure of the isolated-parcel cycle map (local_cycles.json) with the positions of the 82 parcels (../2026-11-28_klaus_tdcsdose_mechanism/state.json).

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcs_state/local_cycles_fig.py
writes local_cycles.{pdf,png} and local_cycles_figcheck.json; the caption is in local_cycles_page.tex and README.md.
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__)); MECH = os.path.join(os.path.dirname(HERE), "2026-11-28_klaus_tdcsdose_mechanism")
BLUE, INK, SECOND, MUTED, GRID, BAND = "#2a78d6", "#0b0b0b", "#52514e", "#8a8983", "#dddcd6", "#f3c9b5"
FIGCHECK = os.path.expanduser("~/.claude/skills/figcheck/scripts")
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 9, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "axes.titlepad": 7, "figure.dpi": 100, "savefig.dpi": 200})


def main():
    o = json.load(open(os.path.join(HERE, "local_cycles.json"))); st = json.load(open(os.path.join(MECH, "state.json"))); rows = o["rows"]; lo, hi = o["hopf_inputs_per_s"]; g = o["input_shift_per_mv"]
    nat = o["native_target"]["frozen_native_mean_input_per_s"]; p = np.array([r["p"] for r in rows]); cyc = np.array([r["cycle"] for r in rows])
    f = lambda k: np.array([r["up"][k] if r["cycle"] else np.nan for r in rows]); rms = np.where(cyc, f("rms"), 0.0); mean = np.array([r["up"]["mean"] for r in rows]); eq = np.array([r["eq_rate"] for r in rows])
    rmin = np.where(cyc, f("rate_min"), eq); rmax = np.where(cyc, f("rate_max"), eq); fc = f("f_hz"); fl = np.array([r["linear_f_hz"] for r in rows]); kap = np.array([r["kappa_s"] if r["cycle"] else np.nan for r in rows])
    ret = np.array([(r.get("return") or {}).get("rate_per_s") or np.nan for r in rows]); two_mu = np.array([2 * r["growth_per_s"] for r in rows])
    d_par = np.array(st["parcels"]["d"]); p_par = lo + g * d_par; rms_par = np.array(st["parcels"]["rms"]); u_eq = (p - nat) / g
    fig, ax = plt.subplots(2, 3, figsize=(10.0, 6.5)); fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.085, wspace=0.34, hspace=0.62)

    def whole(a, title, ylabel, xlabel=False):
        a.set_title(title, loc="left", fontweight="bold", color=INK); a.set_ylabel(ylabel); a.set_xlim(150, 3800); a.set_xticks([500, 1000, 1500, 2000, 2500, 3000, 3500]); a.set_xticklabels(["0.5", "1", "1.5", "2", "2.5", "3", "3.5"])
        for h in (lo, hi):
            a.axvline(h, color=MUTED, lw=0.9, ls=(0, (1, 2)), zorder=1)
        a.axvspan(p_par.min(), p_par.max(), color=BAND, zorder=0, lw=0)
        a.set_xlabel("Tonic input to the parcel (10$^{3}$ s$^{-1}$)"); a.tick_params(length=3, color=SECOND)

    def zoom(a, title, ylabel):
        a.set_title(title, loc="left", fontweight="bold", color=INK); a.set_ylabel(ylabel); a.set_xlim(-1.35, 3.1); a.set_xticks([-1, 0, 1, 2, 3]); a.set_xticklabels(["−1", "0", "+1", "+2", "+3"])
        a.axvline((lo - nat) / g, color=MUTED, lw=0.9, ls=(0, (1, 2)), zorder=1); a.axvline(0, color=GRID, lw=0.8, zorder=0); a.set_xlabel("Offset equivalent at the target (mV)"); a.tick_params(length=3, color=SECOND)

    a = ax[0, 0]; whole(a, "a  The cycle fills the sigmoid in mid-interval", "Pyramidal firing rate (s$^{-1}$)")
    a.fill_between(p, rmin, rmax, color=BLUE, alpha=0.22, lw=0, zorder=2); a.plot(p, mean, color=BLUE, lw=1.4, zorder=3); a.plot(p, eq, color=SECOND, lw=1.0, ls=(0, (5, 2)), zorder=3); a.set_ylim(0, 5.2)
    a.text(1900, 0.45, "range of the rate\nover one cycle", fontsize=8, color=SECOND, ha="center", va="bottom", linespacing=1.1)
    a = ax[0, 1]; whole(a, "b  Cycle amplitude: one arch", "RMS of the firing rate (s$^{-1}$)"); a.plot(p, rms, color=BLUE, lw=1.4, zorder=3); a.set_ylim(0, 2.4)
    a.annotate("all 82 parcels\nsit here", xy=(p_par.mean(), 0.32), xytext=(700, 1.25), fontsize=8, color=SECOND, ha="left", va="center", linespacing=1.1, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7, shrinkB=2))
    a = ax[0, 2]; whole(a, "c  Frequency: 40 Hz to 75 Hz", "Frequency (Hz)"); a.plot(p, fc, color=BLUE, lw=1.4, zorder=3); a.plot(p, fl, color=SECOND, lw=1.0, ls=(0, (5, 2)), zorder=2); a.set_ylim(35, 88)
    a = ax[1, 0]; whole(a, "d  Rectification changes sign in mid-interval", "Rectification κ (s)"); a.axhline(0, color=GRID, lw=0.8, zorder=0); a.plot(p, kap, color=BLUE, lw=1.4, zorder=3); a.set_ylim(-0.03, 0.07)
    a = ax[1, 1]; zoom(a, "e  Lower edge of the interval", "RMS of the firing rate (s$^{-1}$)")
    m = (u_eq > -1.3) & (u_eq < 3.3); a.plot(u_eq[m], rms[m], color=BLUE, lw=1.4, zorder=3); a.plot((p_par - nat) / g, rms_par, "o", color="#a5a49d", ms=3.4, mec="white", mew=0.4, zorder=2); a.set_ylim(0, 0.72)
    for u, lab in ((-1.0, "new"), (2.0, "new")):
        a.annotate(lab, xy=(u, 0.0), xytext=(u, 0.085), fontsize=8, color=SECOND, ha="center", va="bottom", arrowprops=dict(arrowstyle="-|>", color=SECOND, lw=0.8, shrinkA=0, shrinkB=0))
    for u in (-0.5, -0.25, -0.1, 0.25, 0.5, 1.0):
        a.plot([u, u], [0, 0.03], color=SECOND, lw=1.0, zorder=3)
    a = ax[1, 2]; zoom(a, "f  The isolated cycle stiffens with drive", "Return rate (s$^{-1}$)"); a.plot(u_eq[m], two_mu[m], color=SECOND, lw=1.0, ls=(0, (5, 2)), zorder=2); a.plot(u_eq[m], ret[m], "o", color=BLUE, ms=4.6, mec="white", mew=0.5, zorder=3); a.set_ylim(0, 42)
    h = [Line2D([], [], color=BLUE, lw=1.4, label="Limit cycle of the parcel alone (integrated; mean rate in panel a)"), Patch(fc=BLUE, alpha=0.22, lw=0, label="Range of the rate over one cycle (panel a)"),
         Line2D([], [], color=SECOND, lw=1.0, ls=(0, (5, 2)), label="Equilibrium: its rate (a), its eigenfrequency (c), twice its growth rate (f)"),
         Line2D([], [], color=MUTED, lw=0.9, ls=(0, (1, 2)), label="Hopf points of the parcel alone, 354 and 3606 s$^{-1}$"),
         Patch(fc=BAND, lw=0, label="Inputs of the 82 parcels without offset, 357 to 404 s$^{-1}$"),
         Line2D([], [], marker="o", color="none", mfc="#a5a49d", mec="white", mew=0.4, ms=5.5, label="The 82 parcels in the network, no offset (panel e)"),
         Line2D([], [], marker="o", color="none", mfc=BLUE, mec="white", mew=0.5, ms=6, label="Measured return rate of the cycle amplitude (panel f)"),
         Line2D([], [], color=SECOND, lw=1.0, label="Offsets already run (ticks) and in preparation (arrows), panel e")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.065, 0.995), ncol=2, frameon=False, columnspacing=2.0, handletextpad=0.6, labelspacing=0.38, borderaxespad=0)
    chk = {}
    if os.path.isdir(FIGCHECK):
        sys.path.insert(0, FIGCHECK); import overlap
        fnd = overlap.check(fig, placed_frac=0.84, name="local_cycles", min_pt=6.0, textwidth_in=267.0 / 25.4, check_clipping=True, quiet=True); chk = dict(placed_frac=0.84, findings=[str(x) for x in fnd])
    json.dump(chk, open(os.path.join(HERE, "local_cycles_figcheck.json"), "w"), indent=1)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"local_cycles.{ext}"))
    print("figure written;", chk)


if __name__ == "__main__":
    main()
