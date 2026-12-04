"""Figure, number macros and one-page note for the deep tonic comparison (Klaus, 28 November 2026). No simulation.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsdeep/figure_deep.py
reads the pinned reports of the arm (arm/analysis_report.json), of the baselines (base/analysis_report.json), of the dose block
(+1 mV) and of the extension block (+2 mV), and mechanism_ext.json for the FC of the ramped records; writes fig_deep.{pdf,png},
figcheck.json and numbers_deep.tex next to this file. Every marker is one 1000-s window. Three comparisons are drawn side by side:
  D-1 against D            a field of -1 mV applied from the deep tonic baseline, D's normalization (the direct comparison)
  ramped +1 against +2 mV  the same nominal change between two records ramped from the native state, native normalization
  D against ramped +2 mV   two records with the same neural plateau state under the plateau identity, with different onset histories
                           and a direct tonic term in the BOLD drive of D only; not a calibrated estimate of sampling error
Nothing is averaged over the two initial conditions. The five inputs are bound to the SHA-256 and the release of the accepted versions
(ACCEPTED): a changed input stops the script instead of replacing the reviewed values.
"""
import hashlib, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "notes/2026-11-28_klaus_tdcsext_mechanism"))
import figures_ext as F

F.PLACED_FRAC = 0.50 * 188.0 * (10.0 / 3.9) / 267.0        # deep_page.tex places the figure at 0.50 of the 188-mm text height
BLUE, ORANGE, INK, SECOND, MUTED, GRID = F.BLUE, F.ORANGE, F.INK, F.SECOND, F.MUTED, F.GRID; COL = F.COL; ICS = (1402, 1401); W4 = [(ic, w) for ic in ICS for w in (0, 1)]
SRC = dict(arm="notes/2026-11-28_klaus_tdcsdeep/arm/analysis_report.json", base="notes/2026-11-28_klaus_tdcsdeep/base/analysis_report.json", dose="notes/2026-11-27_klaus_tdcsdose/analysis_report.json",
           ext="notes/2026-11-28_klaus_tdcsext/analysis_report.json", mech="notes/2026-11-28_klaus_tdcsext_mechanism/mechanism_ext.json")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
ACCEPTED = dict(   # input: (SHA-256 of the accepted file, release of its complete admission); Kaiti's reviews e0629a8 and 34dca83
    arm=("40b5fd4cc1628ca5d556facfb46abd3ff6e2e2b1931a978ce85344c9988f30be", "4f1fe1c"), base=("4069fab1e0af0388222578bff4d5c5e3d64dcad3696cdb4a84458ac3f24c5b72", "b564a42"),
    dose=("5dee41088073aefb48b7cc698cac842f7f30a1caf6617a89a6bc93124049fd40", "3b3cfe4"), ext=("d580b0be8058f0ec73788acc8180c941ef53d08b332ee97cf95e0c950ea70ef9", "0cbd518"),
    mech=("c5d090d77feffd2a5284e66b3452778fb4c0383fa423c355971bb74de341e050", None))
GROUPS = (("field", "D−1\nagainst D"), ("ramped", "ramped +1\nagainst +2"), ("history", "D against\nramped +2"))


def load():
    J = {k: json.load(open(os.path.join(ROOT, p))) for k, p in SRC.items()}; pins = {p: sha(os.path.join(ROOT, p)) for p in SRC.values()}
    for k, (h, rel) in ACCEPTED.items():
        assert pins[SRC[k]] == h, f"{SRC[k]} is not the accepted file ({pins[SRC[k]][:12]} against {h[:12]})"
    for k in ("arm", "base", "dose", "ext"):
        a = J[k]["admission"]; assert a["admitted"] == a["declared"] and not a["partial"] and a["release"] == ACCEPTED[k][1], k
    dose = lambda R, u: next(d for d in R["doses"] if abs(d["u_mv"] - u) < 1e-9); wl = lambda d, ic, q: d["ics"][str(ic)][q]["window_log_ratios"]
    arm = dose(J["arm"], -1.0); p1 = dose(J["dose"], 1.0); p2 = dose(J["ext"], 2.0); rb = {r["ic"]: r for r in J["base"]["records"]}; ra = {r["ic"]: r for r in J["arm"]["records"]}
    mk = {(r["u_mv"], r["ic"], r["window"]): r for r in J["mech"]["rows"]}; V = {}
    for q, lab in (("rate_iso", "iso"), ("bold_fixed_iso", "bold")):
        hq = "rate_iso_power" if q == "rate_iso" else "bold_fluctuation_power_native_normalization"
        V[lab] = dict(field=[wl(arm, ic, q)[w] for ic, w in W4], ramped=[wl(p1, ic, q)[w] - wl(p2, ic, q)[w] for ic, w in W4], history=[rb[ic]["history_comparison"]["windows"][w][hq]["log_ratio_D_over_ramped"] for ic, w in W4])
    V["bold_own"] = dict(field=[wl(arm, ic, "bold_own_iso")[w] for ic, w in W4], ramped=[wl(p1, ic, "bold_own_iso")[w] - wl(p2, ic, "bold_own_iso")[w] for ic, w in W4])
    V["fc"] = dict(field=[ra[ic]["covariance"][w]["fc_mean_change"] for ic, w in W4], ramped=[mk[(1.0, ic, w + 1)]["vs_native"]["d_fc_mean"] - mk[(2.0, ic, w + 1)]["vs_native"]["d_fc_mean"] for ic, w in W4],
                   history=[rb[ic]["covariance"][w]["fc_mean"] - mk[(2.0, ic, w + 1)]["fc_mean"] for ic, w in W4])
    V["sd"] = dict(field=[wl(arm, ic, "target_rate_rms")[w] for ic, w in W4], ramped=[wl(p1, ic, "target_rate_rms")[w] - wl(p2, ic, "target_rate_rms")[w] for ic, w in W4],
                   history=[rb[ic]["history_comparison"]["windows"][w]["rate_rms"]["log_ratio_D_over_ramped"] for ic, w in W4])
    scr = {ic: dose(J["arm"], -1.0)["regime_screens"][str(ic)]["windows"] for ic in ICS}
    return V, pins, scr


def panel(a, title, ylabel, vals, ref=0.0, ratio_axis=False):
    a.set_title(title, loc="left", fontweight="bold", color=INK); a.set_ylabel(ylabel); a.axhline(ref, color=GRID, lw=0.8, zorder=0); a.tick_params(length=3, color=SECOND)
    for gi, (g, _) in enumerate(GROUPS):
        if g not in vals:
            continue
        for (ic, w), y in zip(W4, vals[g]):
            x = gi + (-0.16 if ic == 1402 else 0.16) + (-0.05 if w == 0 else 0.05)
            a.plot(x, y, "o" if w == 0 else "s", color=COL[ic], mec="white", mew=0.6, ms=6.2 if w == 0 else 5.6, zorder=4) if g == "field" else a.plot(x, y, "o" if w == 0 else "s", mfc="white", mec=COL[ic] if g == "ramped" else SECOND, mew=1.1, ms=5.4 if w == 0 else 4.8, zorder=3)
    a.set_xlim(-0.6, len(GROUPS) - 0.4); a.set_xticks(range(len(GROUPS))); a.set_xticklabels([lab for _, lab in GROUPS], fontsize=8.6)
    if ratio_axis:
        lo, hi = a.get_ylim(); sec = a.secondary_yaxis("right", functions=(np.exp, lambda x: np.log(np.maximum(x, 1e-300)))); tk = [t for t in (0.5, 0.75, 1, 1.5, 2, 3) if lo <= np.log(t) <= hi]; sec.set_yticks(tk); sec.set_yticklabels([f"×{t:g}" for t in tk]); sec.tick_params(length=3, color=SECOND, labelsize=8.6)
        sec.spines["right"].set_visible(False)


def figure(V, checks):
    plt.rcParams.update({"xtick.labelsize": 8.6, "ytick.labelsize": 8.6})
    fig, ax = plt.subplots(1, 3, figsize=(10.0, 3.9)); fig.subplots_adjust(left=0.07, right=0.975, top=0.70, bottom=0.17, wspace=0.42)
    panel(ax[0], "a  Infraslow power of the firing rate", "Log ratio", V["iso"], ratio_axis=True); panel(ax[1], "b  BOLD fluctuation power, 0.01–0.1 Hz", "Log ratio", V["bold"], ratio_axis=True)
    panel(ax[2], "c  Mean FC of the target with 81 parcels", "Difference of mean FC", V["fc"])
    h = [Line2D([], [], marker="o", color="none", mfc=COL[ic], mec="white", mew=0.6, ms=6.8, label=f"Initial condition {ic}: circle window 1, square window 2") for ic in ICS] + \
        [Line2D([], [], marker="o", color="none", mfc=SECOND, mec="white", mew=0.6, ms=6.8, label="Filled: a −1 mV field applied from the deep tonic baseline D"),
         Line2D([], [], marker="o", color="none", mfc="white", mec=BLUE, mew=1.1, ms=6.0, label="Open, colored: ramped +1 mV against ramped +2 mV, both from the native state"),
         Line2D([], [], marker="o", color="none", mfc="white", mec=SECOND, mew=1.1, ms=6.0, label="Open, gray: D against ramped +2 mV, one neural plateau state, two onset histories")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.065, 0.995), ncol=2, frameon=False, columnspacing=2.2, handletextpad=0.6, labelspacing=0.40, borderaxespad=0)
    F.trim_ticks(ax[2]); F.CHECKS.clear(); F.selfcheck(fig, "fig_deep"); checks.update(F.CHECKS)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"fig_deep.{ext}"))
    plt.close(fig)


def macros(V, pins, scr):
    def rg(v, fmt, ratio=False):
        v = [float(np.exp(x)) for x in v] if ratio else list(v); a, b = format(min(v), fmt), format(max(v), fmt); neg = min(v) < 0 or fmt.startswith("+")
        return (a if a == b else (f"{a} to {b}" if neg else f"{a}--{b}")).replace("-", "$-$") if neg else (a if a == b else f"{a}--{b}")
    seq = lambda v, fmt: ", ".join(format(x, fmt) for x in v).replace("-", "$-$"); pos = lambda v: sum(1 for x in v if x > 0); word = {0: "none", 1: "one", 2: "two", 3: "three", 4: "four"}
    m = dict(deepfieldbold=seq(V["bold"]["field"], "+.2f"), deepfieldboldratio=seq([float(np.exp(x)) for x in V["bold"]["field"]], ".2f"), deepfieldiso=seq(V["iso"]["field"], "+.2f"), deepfieldisoratio=seq([float(np.exp(x)) for x in V["iso"]["field"]], ".2f"),
             deepfieldboldown=seq(V["bold_own"]["field"], "+.2f"), deepfieldfc=seq(V["fc"]["field"], "+.3f"), deeprampedbold=seq(V["bold"]["ramped"], "+.2f"), deeprampediso=seq(V["iso"]["ramped"], "+.2f"), deeprampedfc=seq(V["fc"]["ramped"], "+.3f"),
             deephistbold=seq(V["bold"]["history"], "+.2f"), deephistiso=seq(V["iso"]["history"], "+.2f"), deephistfc=seq(V["fc"]["history"], "+.3f"), deepfieldsd=rg(V["sd"]["field"], ".2f", True), deephistsd=rg([abs(x) for x in V["sd"]["history"]], ".4f"),
             deepfieldboldpos=word[pos(V["bold"]["field"])], deepfieldisopos=word[pos(V["iso"]["field"])], deepwonebold=rg([V["bold"]["field"][0], V["bold"]["field"][2]], ".1f", True), deepwtwobold=rg([V["bold"]["field"][1], V["bold"]["field"][3]], ".2f", True),
             deephistboldabs=rg([abs(x) for x in V["bold"]["history"]], ".2f"), deepscreen=("all four windows" if all(all(v) for v in scr.values()) else "some windows"), deeparmsha=pins[SRC["arm"]][:12], deepbasesha=pins[SRC["base"]][:12])
    open(os.path.join(HERE, "numbers_deep.tex"), "w").write("% generated by figure_deep.py; do not edit\n" + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()) + "\n"); return m


if __name__ == "__main__":
    V, pins, scr = load(); checks = {}; figure(V, checks); m = macros(V, pins, scr); json.dump(dict(checks=checks, values=V, pins=pins), open(os.path.join(HERE, "figcheck.json"), "w"), indent=1); print(json.dumps(checks), m)
