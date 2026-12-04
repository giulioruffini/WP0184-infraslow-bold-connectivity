"""Two figures for the target parcel under the voltage offsets of mechanism_ext.json, -1 to +2.5 mV (Klaus, 28 November 2026). Reads that file only.
Every marker is one 1000-s window; where a quantity is summarized over the four windows of an offset it is drawn as their range (a band), never as a mean,
because the pinned reports form no pooled estimate where the regime-review screen is set.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsext_mechanism/figures_ext.py [--json PATH] [--out DIR]
writes fig1_target_ext.{pdf,png}, fig2_bold_fc_ext.{pdf,png}, figcheck.json and figure_numbers.json (the numbers quoted in the panel
titles and in the captions of note_ext.tex) next to this file.
"""
import argparse, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__))
FIGCHECK = os.path.expanduser("~/.claude/skills/figcheck/scripts"); CHECKS = {}; NUM = {}
TEXTWIDTH_IN = 267.0 / 25.4; PLACED_FRAC = 0.775 * 188.0 * (10.0 / 6.5) / 267.0    # note_ext.tex: landscape A4, figure placed at 0.775 of the 188-mm text height
BLUE, ORANGE, INK, SECOND, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#8a8983", "#dddcd6"   # validated pair (dataviz validate_palette.js, light surface)
BAND = "#a3a29a"                                                                                                 # range of the four windows of an offset
COL = {1402: BLUE, 1401: ORANGE}; MRK = {1402: "o", 1401: "D"}; DX = {1402: -0.028, 1401: 0.028}; MS = {1402: 5.4, 1401: 4.8}
XT = [-1.0, -0.5, 0, 0.5, 1.0, 2.0]; XTL = ["−1", "−0.5", "0", "+0.5", "+1", "+2"]; XM = [-0.25, -0.1, 0.25]; XL = (-1.18, 2.18); NEWX = (-1.0, 2.0)


def configure(o):
    """Axis range, ticks and shaded offsets from the offsets present in the data."""
    global XT, XTL, XL, NEWX
    NEWX = tuple(o.get("new_offsets", NEWX))
    if max(o["offsets"]) > 2.0:
        XT = [-1.0, -0.5, 0, 0.5, 1.0, 1.5, 2.0, 2.5]; XTL = ["−1", "−0.5", "0", "+0.5", "+1", "+1.5", "+2", "+2.5"]; XL = (-1.18, 2.68)


def new_label():
    return "Shaded: the offsets run on November 28"
plt.rcParams.update({"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "legend.fontsize": 9, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none", "axes.titlepad": 7, "figure.dpi": 100, "savefig.dpi": 200})


def selfcheck(fig, name):
    """figcheck overlap.check (collisions, clipping, printed type size) when K's skill is installed; findings go to figcheck.json."""
    if not os.path.isdir(FIGCHECK):
        CHECKS[name] = "figcheck skill not installed; not checked"; return
    sys.path.insert(0, FIGCHECK); import overlap
    f = overlap.check(fig, placed_frac=PLACED_FRAC, name=name, min_pt=6.0, textwidth_in=TEXTWIDTH_IN, check_clipping=True, quiet=True)
    CHECKS[name] = dict(placed_frac=round(PLACED_FRAC, 3), textwidth_in=round(TEXTWIDTH_IN, 2), min_pt=6.0, findings=[str(x) for x in f])


def pts(ax, rows, f, native=True):
    for r in rows:
        if r["u_mv"] == 0 and not native:
            continue
        ax.plot(r["u_mv"] + DX[r["ic"]], f(r), MRK[r["ic"]], color=COL[r["ic"]], ms=MS[r["ic"]], mec="white", mew=0.6, zorder=4, clip_on=False)


def frame(ax, title, ylabel, xlabel=True, ref=None):
    ax.set_title(title, loc="left", fontweight="bold", color=INK); ax.set_ylabel(ylabel); ax.set_xlim(*XL); ax.set_xticks(XT); ax.set_xticklabels(XTL)
    ax.set_xticks(XM, minor=True); ax.tick_params(which="minor", length=2.2, color=SECOND); ax.axvline(0, color=GRID, lw=0.8, zorder=0)
    for x in NEWX:
        ax.axvspan(x - 0.11, x + 0.11, color="#f1f0ea", zorder=0, lw=0)
    if ref is not None:
        ax.axhline(ref, color=GRID, lw=0.8, zorder=0)
    if xlabel:
        ax.set_xlabel("Voltage offset at the target (mV)")
    ax.tick_params(length=3, color=SECOND)


def vals(rows, u, f):
    return [f(r) for r in rows if r["u_mv"] == u]


def band(ax, us, lohi, color=BAND):
    """Range over the four windows at each offset, joined across the sampled offsets; the edge keeps it visible where the range is narrow."""
    lohi = np.asarray(lohi, float); ax.fill_between(us, lohi[:, 0], lohi[:, 1], facecolor=color, edgecolor=color, lw=0.9, zorder=2)


def trim_ticks(*axes):
    """Keep only the y ticks inside the view, so that no unseen tick label is left for the collision check to trip on."""
    for a in axes:
        lo, hi = a.get_ylim(); a.set_yticks([t for t in a.get_yticks() if lo <= t <= hi]); a.set_ylim(lo, hi)


def opn(ax, x, y, ic):
    ax.plot(x + DX[ic], y, MRK[ic], mfc="white", mec=COL[ic], mew=0.9, ms=MS[ic] - 0.7, zorder=3, clip_on=False)


def mean4(rows, u, f):
    return float(np.mean(vals(rows, u, f)))


def gmean4(rows, u, f):
    return float(np.exp(np.mean(np.log(vals(rows, u, f)))))


def span(rows, u, f, fmt, pre="", post=""):
    v = vals(rows, u, f); a, b = format(min(v), fmt), format(max(v), fmt)
    return (pre + (a if a == b else f"{a} to {b}") + post).replace("-", "−")


TICKS = (0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100)


def logy(ax, lo, hi, ticks):
    ax.set_yscale("log"); ax.set_ylim(lo, hi); ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks]); ax.minorticks_off()


def ic_handles():
    return [Line2D([], [], marker=MRK[ic], color="none", mfc=COL[ic], mec="white", mew=0.6, ms=MS[ic] + 1.5, label=f"Network run from initial condition {ic} (one marker per 1000-s window)") for ic in (1402, 1401)]


def fig1(o, rows, out):
    iso = o["isolated"]["rows"]; ui = np.array([r["u_mv"] for r in iso]); uh = o["isolated"]["hopf_offset_mv"]; us = o["offsets"]; vn = lambda k: (lambda r: r["vs_native"][k])
    fig, ax = plt.subplots(2, 3, figsize=(10.0, 6.5)); fig.subplots_adjust(left=0.07, right=0.985, top=0.818, bottom=0.085, wspace=0.34, hspace=0.52)
    for a in ax.flat:
        a.axvline(uh, color=MUTED, lw=0.9, ls=(0, (1, 2)), zorder=1)
    N = NUM["fig1"] = dict(mean_rate_pct={f"{u:+.2f}": [min(vals(rows, u, vn("mean_rate_pct"))), max(vals(rows, u, vn("mean_rate_pct")))] for u in NEWX},
                           rms_ratio={f"{u:+.2f}": [min(vals(rows, u, vn("rms_ratio"))), max(vals(rows, u, vn("rms_ratio")))] for u in NEWX},
                           f_shift={f"{u:+.2f}": [min(vals(rows, u, vn("f_target_shift"))), max(vals(rows, u, vn("f_target_shift")))] for u in NEWX},
                           modulation_pct={f"{u:+.2f}": [min(vals(rows, u, lambda r: 100 * r["env_cv"])), max(vals(rows, u, lambda r: 100 * r["env_cv"]))] for u in us},
                           slips={f"{u:+.2f}": [min(vals(rows, u, lambda r: r["slips"])), max(vals(rows, u, lambda r: r["slips"]))] for u in us},
                           rate_iso_ratio={f"{u:+.2f}": sorted(float(np.exp(x)) for x in vals(rows, u, vn("log_rate_iso"))) for u in us if u != 0},
                           bold_ratio={f"{u:+.2f}": sorted(vals(rows, u, vn("bold_var_ratio"))) for u in us if u != 0},
                           gamma_power_ratio={f"{u:+.2f}": sorted(vals(rows, u, vn("carrier_power_ratio"))) for u in us if u != 0}, hopf_offset_mv=uh)
    # a mean rate
    a = ax[0, 0]; frame(a, "a  Mean firing rate", "Mean firing rate (s$^{-1}$)", xlabel=False)
    a.plot(ui, [r["mean_rate"] for r in iso], color=SECOND, lw=1.3, zorder=2); pts(a, rows, lambda r: r["mean_rate"])
    lo = min(min(r["mean_rate"] for r in rows), min(r["mean_rate"] for r in iso)); hi = max(max(r["mean_rate"] for r in rows), max(r["mean_rate"] for r in iso)); a.set_ylim(lo - 0.06 * (hi - lo), hi + 0.10 * (hi - lo))
    # b gamma amplitude
    a = ax[0, 1]; frame(a, "b  Firing-rate SD", "SD of the firing rate (s$^{-1}$)", xlabel=False)      # sqrt of the rate variance: a proxy for the gamma amplitude
    uu = np.r_[XL[0], ui[ui < uh].max(), uh, ui[ui > uh]]; yy = np.r_[0, 0, 0, [r["rms"] for r in iso if r["u_mv"] > uh]]; a.plot(uu, yy, color=SECOND, lw=1.3, zorder=2)
    pts(a, rows, lambda r: r["rate_rms"]); top = max(max(r["rate_rms"] for r in rows), max(yy)); a.set_ylim(0, 1.12 * top)
    # c frequency
    a = ax[0, 2]; frame(a, "c  Weighted gamma frequency", "Shift from no offset (Hz)", xlabel=False, ref=0)
    f0 = next(r["f_hz"] for r in iso if r["u_mv"] == 0); a.plot(ui[ui > uh], [r["f_hz"] - f0 for r in iso if r["u_mv"] > uh], color=SECOND, lw=1.3, zorder=2)
    for r in rows:
        if r["u_mv"] != 0:
            a.plot(r["u_mv"] + DX[r["ic"]], r["vs_native"]["f_neighbors_shift"], "s", mfc="white", mec=SECOND, mew=0.9, ms=4.2, zorder=3)
    pts(a, rows, vn("f_target_shift"), native=False); a.plot(0, 0, "+", color=INK, ms=7, mew=1.1, zorder=5); lo_, hi_ = a.get_ylim(); a.set_yticks([t for t in (0.0, 0.2, 0.4, 0.6, 0.8) if lo_ <= t <= hi_]); a.set_ylim(lo_, hi_)
    # d envelope modulation depth
    a = ax[1, 0]; frame(a, "d  Modulation of the gamma envelope", "Modulation depth of the envelope (%)")
    pts(a, rows, lambda r: 100 * r["env_cv"]); top = max(100 * r["env_cv"] for r in rows); a.set_ylim(0, 1.30 * top)
    for u, x, ha in ((-1.0, XL[0] + 0.04, "left"), (0.0, 0.06, "center"), (1.0, 1.0, "center")) + (((1.5, 1.5, "center"), (2.0, 2.0, "center"), (2.5, XL[1] - 0.04, "right")) if 2.5 in us else ((2.0, XL[1] - 0.04, "right"),)):
        s = vals(rows, u, lambda r: r["slips"]); a.text(x, 1.19 * top, (f"{min(s)}" if min(s) == max(s) else f"{min(s)}–{max(s)}"), fontsize=8, color=SECOND, ha=ha, va="bottom")
    a.text(0.52, 1.19 * top, "slips", fontsize=8, color=SECOND, ha="center", va="bottom")
    # e ISO power of the rate
    a = ax[1, 1]; frame(a, "e  Infraslow power of the firing rate", "Infraslow power, ratio to no offset", ref=1)
    g = [(1.0, 1.0) if u == 0 else (min(vals(rows, u, vn("carrier_power_ratio"))), max(vals(rows, u, vn("carrier_power_ratio")))) for u in us]; band(a, us, g)
    y = [float(np.exp(r["vs_native"]["log_rate_iso"])) for r in rows if r["u_mv"] != 0]; pts(a, rows, lambda r: np.exp(r["vs_native"]["log_rate_iso"]), native=False); a.plot(0, 1, "+", color=INK, ms=7, mew=1.1, zorder=5)
    lo, hi = min(min(y), min(min(g))), max(max(y), max(max(g))); E = (lo / 1.6, hi * 1.6); logy(a, *E, [t for t in TICKS if E[0] <= t <= E[1]])
    # f BOLD power under both normalizations, per window (own = native times a factor that depends only on the offset: checked below)
    a = ax[1, 2]; frame(a, "f  BOLD fluctuation power, 0.01–0.1 Hz", "Power ratio to no offset", ref=1)
    bn = {(e["ic"], e["window"]): e for e in o["bold_normalization"]}; yo = []; yn = []
    for r in rows:
        if r["u_mv"] != 0:
            e = bn[(r["ic"], r["window"])]; k = f"{r['u_mv']:+.2f}"; assert abs(np.exp(e["fixed"][k]) - r["vs_native"]["bold_var_ratio"]) < 1e-9
            yo.append(float(np.exp(e["own"][k]))); yn.append(r["vs_native"]["bold_var_ratio"]); opn(a, r["u_mv"], yo[-1], r["ic"])
    pts(a, rows, vn("bold_var_ratio"), native=False); a.plot(0, 1, "+", color=INK, ms=7, mew=1.1, zorder=5)
    F = (min(yn + yo) / 1.9, max(yn + yo) * 1.3); logy(a, *F, [t for t in TICKS if F[0] <= t <= F[1]])
    a.legend(handles=[Line2D([], [], marker="o", color="none", mfc=SECOND, mec="white", mew=0.6, ms=6, label="native normalization"),
                      Line2D([], [], marker="o", color="none", mfc="white", mec=SECOND, mew=0.9, ms=5, label="own normalization")],
             loc="lower right", frameon=False, fontsize=8, borderaxespad=0.1, labelspacing=0.3, handletextpad=0.3)
    N["bold_own_ratio"] = {f"{u:+.2f}": sorted(float(np.exp(e["own"][f"{u:+.2f}"])) for e in o["bold_normalization"]) for u in us if u != 0}
    N["own_over_native"] = {f"{u:+.2f}": sorted(float(np.exp(e["own"][f"{u:+.2f}"] - e["fixed"][f"{u:+.2f}"])) for e in o["bold_normalization"]) for u in us if u != 0}
    h = ic_handles() + [Line2D([], [], color=SECOND, lw=1.3, label="The same parcel alone, without the network (calculated)"),
                        Line2D([], [], color=MUTED, lw=0.9, ls=(0, (1, 2)), label=f"Hopf point of the parcel alone ({uh:+.2f} mV)".replace("-", "−")),
                        Line2D([], [], marker="s", color="none", mfc="white", mec=SECOND, mew=0.9, ms=5.5, label="Structural neighbors of the target, weighted mean (panel c)"),
                        Line2D([], [], marker="+", color="none", mec=INK, mew=1.1, ms=8, label="No offset (the reference of every ratio and shift)"),
                        Patch(fc=BAND, ec=BAND, label="Gray band (panel e): gamma power in 25–60 Hz, range of the four windows"),
                        Patch(fc="#f1f0ea", ec="none", label=new_label())]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.065, 0.995), ncol=2, frameon=False, columnspacing=2.2, handletextpad=0.6, labelspacing=0.40, borderaxespad=0)
    selfcheck(fig, "fig1_target_ext")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig1_target_ext.{ext}"))
    plt.close(fig)


def fig2(o, rows, out):
    us = o["offsets"]; vn = lambda k: (lambda r: r["vs_native"][k])
    fig, ax = plt.subplots(2, 3, figsize=(10.0, 6.5)); fig.subplots_adjust(left=0.075, right=0.985, top=0.818, bottom=0.085, wspace=0.36, hspace=0.52)
    dfc = [r["vs_native"][k] for r in rows if r["u_mv"] != 0 for k in ("d_fc_mean", "d_fc_incoming_mean", "d_fc_local_mean")]; m = 1.12 * max(abs(min(dfc)), abs(max(dfc))); YL = (-m, m)
    NUM["fig2"] = dict(d_fc_mean={f"{u:+.2f}": sorted(vals(rows, u, vn("d_fc_mean"))) for u in us if u != 0}, d_fc_local={f"{u:+.2f}": sorted(vals(rows, u, vn("d_fc_local_mean"))) for u in us if u != 0},
                       d_fc_incoming={f"{u:+.2f}": sorted(vals(rows, u, vn("d_fc_incoming_mean"))) for u in us if u != 0}, fc_r_native={f"{u:+.2f}": sorted(vals(rows, u, vn("fc_row_r_native"))) for u in us if u != 0},
                       local_share_pct={f"{u:+.2f}": sorted(vals(rows, u, lambda r: 100 * r["bold_var_local"] / r["bold_var"])) for u in us},
                       cross_ic_r={f"{r['u_mv']:+.2f}": dict(fc=r["cross_ic_r_fc"], incoming=r["cross_ic_r_incoming"], local=r["cross_ic_r_local"]) for r in o["reproducibility"]})
    # a BOLD power by component, per window, each as a share of the total of the matched window without offset. Two stacked axes share the offset axis:
    #   top, total (crosses) and local component (filled); bottom, cross term (open) and the range of the incoming component (band).
    ss = ax[0, 0].get_subplotspec(); ax[0, 0].remove(); gs = ss.subgridspec(2, 1, height_ratios=[1.5, 1], hspace=0.14); at = fig.add_subplot(gs[0]); ab = fig.add_subplot(gs[1]); bc = o["bold_components"]
    frame(at, "a  BOLD power, % of the no-offset total", "Total, local", xlabel=False); at.set_xticklabels([]); frame(ab, "", "Cross, incoming", xlabel=False, ref=0); at.axhline(100, color=GRID, lw=0.8, zorder=0)
    band(ab, us, [(100 * min(e["incoming"] for e in bc if e["u_mv"] == u), 100 * max(e["incoming"] for e in bc if e["u_mv"] == u)) for u in us])
    for e in bc:
        assert abs(e["local"] + e["incoming"] + e["cross"] - e["total"]) < 1e-9
        at.plot(e["u_mv"] + DX[e["ic"]], 100 * e["local"], MRK[e["ic"]], color=COL[e["ic"]], ms=MS[e["ic"]], mec="white", mew=0.6, zorder=4, clip_on=False)
        at.plot(e["u_mv"] + DX[e["ic"]], 100 * e["total"], "x", color=INK, ms=3.6, mew=0.9, zorder=5, clip_on=False); opn(ab, e["u_mv"], 100 * e["cross"], e["ic"])
    top = 100 * max(e["total"] for e in bc); at.set_ylim(0, 1.08 * top); at.set_yticks([t for t in (0, 100, 200, 300, 400) if t <= 1.05 * top])
    cr = [100 * e["cross"] for e in bc]; ab.set_ylim(min(cr) - 12, max(cr) + 10); ab.set_yticks([t for t in (-40, -20, 0, 20, 40, 60) if min(cr) - 8 <= t <= max(cr) + 6]); fig.align_ylabels([at, ab])
    # b mean FC change
    a = ax[0, 1]; frame(a, "b  Mean FC of the target with 81 parcels", "Change of mean FC", xlabel=False, ref=0)
    pts(a, rows, vn("d_fc_mean"), native=False); a.plot(0, 0, "+", color=INK, ms=7, mew=1.1, zorder=5); a.set_ylim(*YL)
    # c map similarity
    a = ax[0, 2]; frame(a, "c  FC map of the target against no offset", "Correlation over 81 connections", xlabel=False)
    b = o["native_baseline"]["windows"]; lo, hi = min(b[k]["fc"] for k in b), max(b[k]["fc"] for k in b); a.axhspan(lo, hi, color="#d9d8d0", zorder=1, lw=0)
    y = [r["vs_native"]["fc_row_r_native"] for r in rows if r["u_mv"] != 0]; pts(a, rows, vn("fc_row_r_native"), native=False); a.set_ylim(min(min(y), lo) - 0.08, max(max(y), hi) + 0.06)
    # d incoming-component term
    a = ax[1, 0]; frame(a, "d  FC term through the incoming component", "Change of that term of mean FC", ref=0)
    pr = [(0.0, 0.0) if u == 0 else (min(vals(rows, u, vn("dilution_prediction_mean"))), max(vals(rows, u, vn("dilution_prediction_mean")))) for u in us]; band(a, us, pr)
    pts(a, rows, vn("d_fc_incoming_mean"), native=False); a.plot(0, 0, "+", color=INK, ms=7, mew=1.1, zorder=5); a.set_ylim(min(YL[0], 1.12 * min(min(pr))), max(YL[1], 1.12 * max(max(pr))))
    # e local-component term
    a = ax[1, 1]; frame(a, "e  FC term through the local component", "Change of that term of mean FC", ref=0)
    pts(a, rows, vn("d_fc_local_mean"), native=False); a.plot(0, 0, "+", color=INK, ms=7, mew=1.1, zorder=5); a.set_ylim(*YL)
    # f reproducibility across initial conditions
    a = ax[1, 2]; frame(a, "f  Agreement between the two runs", "Correlation of the two change maps", ref=0)
    rp = o["reproducibility"]; x = [r["u_mv"] for r in rp]; hh = []; ally = []
    for k, mk, c, lab in (("cross_ic_r_incoming", "s", SECOND, "incoming-component term"), ("cross_ic_r_fc", "o", INK, "FC"), ("cross_ic_r_local", "^", MUTED, "local-component term")):
        y = [r[k] for r in rp]; ally += y; a.plot(x, y, "-", color=c, lw=1.0, zorder=2); a.plot(x, y, mk, color=c, ms=5.5, mec="white", mew=0.6, zorder=3)
        hh.append(Line2D([], [], marker=mk, color=c, lw=1.0, ms=5.5, mec="white", mew=0.6, label=lab))
    a.set_ylim(min(-0.25, min(ally) - 0.08), max(ally) + 0.42); a.legend(handles=hh, loc="upper left", frameon=False, fontsize=8, borderaxespad=0.2, labelspacing=0.35, handlelength=1.6)
    h = ic_handles() + [Line2D([], [], marker="+", color="none", mec=INK, mew=1.1, ms=8, label="No offset (the reference of every change)"),
                        Line2D([], [], marker="x", color="none", mec=INK, mew=0.9, ms=5.5, label="Panel a: crosses, total; filled, local component; open, cross term"),
                        Patch(fc=BAND, ec=BAND, label="Dark band (panel a): incoming component, range of the four windows"),
                        Patch(fc=BAND, ec=BAND, label="Dark band (panel d): amplitude-only predictor, range over the windows"),
                        Patch(fc="#d9d8d0", ec="none", label="Light band (panel c): the no-offset map, window 1 against window 2"),
                        Patch(fc="#f1f0ea", ec="none", label=new_label())]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.07, 0.995), ncol=2, frameon=False, columnspacing=2.2, handletextpad=0.6, labelspacing=0.40, borderaxespad=0)
    trim_ticks(*[x for x in fig.axes if x is not at and x is not ab]); selfcheck(fig, "fig2_bold_fc_ext")
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig2_bold_fc_ext.{ext}"))
    plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--json", default=os.path.join(HERE, "mechanism_ext.json")); ap.add_argument("--out", default=HERE); a = ap.parse_args()
    o = json.load(open(a.json)); rows = o["rows"]; configure(o); fig1(o, rows, a.out); fig2(o, rows, a.out)
    json.dump(CHECKS, open(os.path.join(a.out, "figcheck.json"), "w"), indent=1); json.dump(NUM, open(os.path.join(a.out, "figure_numbers.json"), "w"), indent=1)
    print("figures written;", json.dumps(CHECKS, indent=1))
