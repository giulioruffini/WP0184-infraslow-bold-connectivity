#!/usr/bin/env python3
"""Two captioned figures of the 72-trajectory confirmation, from the closed report (Klaus, 30 November 2026). No simulation.

    manuscript/code/.venv/bin/python notes/2026-11-30_klaus_confirmation_figures/figures.py [--captions]
    cd notes/2026-11-30_klaus_confirmation_figures && xelatex -interaction=nonstopmode confirmation_figures.tex

With --captions the figures and the tables on disk are left as they are (they must have the hashes that sources.json records) and only
captions.md and confirmation_figures.tex are rewritten; sources.json then names the run that wrote the figures.

Sources, each bound by SHA-256 before anything is drawn (a mismatch refuses the run):
    the closed confirmation report notes/2026-11-28_klaus_tdcslong/confirmation_report.json (REPORT_SHA below, commit 3e80224), which
    names its configuration and the ledgers of the two phases; the configuration and the two ledgers on disk at those hashes;
    the 72 archives of the report's design, each at the hash that the job_done row of its ledger names; the parcel labels at the
    hash that the block_open row of the field ledger pins.
Nothing of the report is rewritten or re-estimated. Read from the report: the log effects of the BOLD fluctuation power in 0.01 to
0.1 Hz at the target for every initialization, their means and whole-key 95% intervals; the FC contrast of the target row by state,
its change from T0 to T2 for every initialization, the means and pointwise intervals; the cumulative row-mean estimates over the
first 2, 5 and 10 windows. Read from the archives, because the report carries only window-by-window ratios of them: the mean firing
rate of the target in every window (rate_window[:, 25, 0]) and the power of its raw rate in 25 to 60 Hz (fast_bandpow[:, 0, band,
25]); both are averaged over the ten windows of a trajectory before a ratio to the baseline of the same state and initialization is
formed, the convention of the declared power endpoint. These two ratios and every geometric mean of ratios over the eight
initializations of the fast quantities are descriptive summaries formed here; they carry no interval.

Figure A (figA_state_responses): ratio to the matched baseline of the target's mean firing rate, 25 to 60 Hz rate power and BOLD
fluctuation power, by tonic state and polarity, one point per complete trajectory. Figure B (figB_target_row_fc): the FC contrast of
the target row (+0.5 mV minus −0.5 mV) by state and its change from T0 to T2 on one signed color scale, every parcel labeled in the
order of the atlas with the two hemispheres side by side; the change edge by edge for every initialization with the pointwise
interval; the row mean of the change against the scored duration, and its difference between the two halves of the record.
Written next to this file: the two figures (pdf, png), figA_table.csv, figA_summary.csv, figB_table.csv, figB_duration.csv,
figB_halves.csv, captions.md, confirmation_figures.tex (both figures with their captions, one per page), sources.json, figcheck.json.
"""
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter, NullLocator

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); LONG = os.path.join(ROOT, "notes", "2026-11-28_klaus_tdcslong")
REPORT = os.path.join(LONG, "confirmation_report.json"); CONFIG = os.path.join(LONG, "confirmation_config.json"); LABELS = "manuscript/code/data/sc_enigma82/strucLabels_with_sctx.csv"
REPORT_SHA = "45c9b631aa38ee046687b519db4f3e0f92309e35c6735bd71fa9526fa368140a"                 # the closed report of commit 3e80224; another report refuses the run
FIGCHECK = os.path.expanduser("~/.claude/skills/figcheck/scripts"); TARGET = 25; N = 82; TEXTWIDTH_IN = 180.0 / 25.4      # confirmation_figures.tex: portrait A4, 180-mm text width
FIG_A = (6.7, 2.95); FIG_B = (6.7, 7.3); PLACED = dict(figA_state_responses=170.0 / 180.0, figB_target_row_fc=170.0 / 180.0)   # both placed at 170 mm, their own width
BLUE, ORANGE, INK, SECOND, MUTED, GRID = "#2a78d6", "#eb6834", "#0b0b0b", "#52514e", "#8a8983", "#dddcd6"                 # validated pair (dataviz validate_palette.js, light surface)
DIVERGING = ["#0d366b", "#1c5cab", "#3987e5", "#86b6ef", "#cde2fb", "#f0efec", "#ffd4d0", "#f3958d", "#e34948", "#a82428", "#681013"]  # blue ramp of the palette, neutral midpoint, red arm matched to it in OKLab lightness
RC = {"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 8.5, "axes.titlesize": 8.8, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.7,
      "xtick.major.width": 0.7, "ytick.major.width": 0.7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none", "figure.dpi": 100, "savefig.dpi": 220}
POL = (("neg050", "−0.5 mV", BLUE, "o", -0.19), ("pol050", "+0.5 mV", ORANGE, "s", 0.19))
CHECKS = {}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def refuse(cond, msg):
    if not cond:
        sys.exit("refused: " + msg)


def gmean(v):
    return float(np.exp(np.mean(np.log(np.asarray(v, float)))))


def load():
    """The report, the bound sources and the trajectory quantities of every cell."""
    refuse(sha(REPORT) == REPORT_SHA, "the confirmation report is not the closed report of commit 3e80224")
    with open(REPORT) as f:
        R = json.load(f)
    refuse(sha(CONFIG) == R["configuration_sha256"], "the configuration on disk is not the one the report names")
    with open(CONFIG) as f:
        cfg = json.load(f)
    an = cfg["analysis"]; D = R["design"]; keys, states, arms, ids = D["keys"], D["states"], D["arms"], D["ids"]
    refuse(R["records"] == 72 and len(keys) == 8 and states == ["T0", "T1", "T2"] and len(arms) == 3, "the report is not the complete design of 72 trajectories")
    refuse(R["estimands"]["unresolved"]["parcels"] == 0 and all(not np.any(np.asarray(e["unassessed_keys"])) for e in R["estimands"]["endpoints"].values()), "the report holds an unresolved parcel or an unassessed endpoint, which these figures do not draw")
    src = dict(report=dict(path=os.path.relpath(REPORT, ROOT), sha256=REPORT_SHA, created=R["created"], script_sha256=R["script_sha256"]), configuration=dict(path=os.path.relpath(CONFIG, ROOT), sha256=R["configuration_sha256"]), ledgers={}, archives={})
    named = {}; pins = None
    for phase in ("base", "arm"):
        lp = os.path.join(LONG, phase, "ledger.json"); refuse(sha(lp) == R["admission"][phase]["ledger_sha256"], f"the ledger of phase {phase} is not the one the report admitted")
        with open(lp) as f:
            rows = json.load(f)["rows"]
        src["ledgers"][phase] = dict(path=os.path.relpath(lp, ROOT), sha256=R["admission"][phase]["ledger_sha256"], release=R["admission"][phase]["release"])
        named.update({r["job"]: (phase, r["npz_sha256"]) for r in rows if r["kind"] == "job_done"}); pins = rows[0]["pins"] if phase == "arm" else pins
    refuse(sha(os.path.join(ROOT, LABELS)) == pins[LABELS], "the parcel labels are not at the hash that the field ledger pins"); src["labels"] = dict(path=LABELS, sha256=pins[LABELS])
    with open(os.path.join(ROOT, LABELS)) as f:
        labels = f.read().strip().split(",")
    refuse(len(labels) == N and labels[TARGET] == cfg["target"]["label"] and an["target"] == TARGET, "the labels do not place the declared target at parcel 25")
    reg = {r["id"]: r for r in R["regime"]}; nk, ns, na = len(keys), len(states), len(arms); rate = np.zeros((nk, ns, na)); gam = np.zeros((nk, ns, na)); agree = dict(mean_rate=0.0, band_ratio=0.0); bandw = {}
    for d in range(nk):
        for s in range(ns):
            for a in range(na):
                cid = ids[d][s][a]; phase, want = named[cid]; p = os.path.join(LONG, phase, "records", cid + ".npz"); got = sha(p); refuse(got == want, f"archive of {cid} is not at the hash its ledger names")
                with open(os.path.join(LONG, phase, "cases", cid + ".json")) as f:
                    bands = json.load(f)["fast_measurement"]["bands_hz"]
                jb = [i for i, b in enumerate(bands) if list(b) == [25.0, 60.0]]; refuse(len(jb) == 1, f"{cid} does not measure the band 25 to 60 Hz once")
                with np.load(p, allow_pickle=False) as A:
                    rw = np.asarray(A["rate_window"], float)[:, TARGET, 0]; fb = np.asarray(A["fast_bandpow"], float)[:, 0, jb[0], TARGET]
                refuse(rw.shape == (an["windows"],) and fb.shape == (an["windows"],) and np.all(np.isfinite(rw)) and np.all(fb > 0), f"{cid} does not hold ten finite windows of the fast quantities")
                rate[d, s, a] = rw.mean(); gam[d, s, a] = fb.mean(); bandw[cid] = fb; src["archives"][cid] = dict(phase=phase, sha256=got)
                agree["mean_rate"] = max(agree["mean_rate"], float(np.max(np.abs(rw - np.asarray(reg[cid]["mean_rate"], float)))))
    ib = arms.index(an["baseline_arm"])
    for d in range(nk):
        for s in range(ns):
            for a in range(na):
                agree["band_ratio"] = max(agree["band_ratio"], float(np.max(np.abs(bandw[ids[d][s][a]] / bandw[ids[d][s][ib]] - np.asarray(reg[ids[d][s][a]]["band_25_60_ratio_to_baseline"], float)))))
    refuse(agree["mean_rate"] < 1e-12 and agree["band_ratio"] < 1e-9, f"the fast quantities of the archives do not reproduce the regime table of the report ({agree})")
    src["agreement_with_report_regime_table"] = dict(agree, note="largest absolute difference between the window values read here from the archives and those of the report's regime table (window mean rates; window ratios of the 25 to 60 Hz power to the baseline)")
    return R, cfg, labels, rate, gam, src


# ------------------------------------------------------------------ figure A ------------------------------------------------------------
def table_a(R, cfg, rate, gam):
    D = R["design"]; keys, states, arms = D["keys"], D["states"], D["arms"]; an = cfg["analysis"]; P = R["estimands"]["endpoints"]; ib = arms.index(an["baseline_arm"]); rows = []; summ = []
    dp = {s["label"]: s for s in cfg["states"]}
    for arm, name, *_ in POL:
        a = arms.index(arm); e = P["negative_log_power_by_state" if arm == an["negative_arm"] else "positive_log_power_by_state"]
        for s, st in enumerate(states):
            rr = rate[:, s, a] / rate[:, s, ib]; gr = gam[:, s, a] / gam[:, s, ib]; le = [e["per_key"][d][s] for d in range(len(keys))]
            for d, k in enumerate(keys):
                rows.append(dict(state=st, tonic_increment_per_s=dp[st]["dp_fraction"], polarization_mv=name.replace(" mV", "").replace("−", "-"), initialization=k, id=D["ids"][d][s][a], mean_rate_per_s=rate[d, s, a], mean_rate_baseline_per_s=rate[d, s, ib],
                                 mean_rate_ratio=rr[d], rate_power_25_60=gam[d, s, a], rate_power_25_60_baseline=gam[d, s, ib], rate_power_25_60_ratio=gr[d], bold_log_effect=le[d], bold_power_ratio=math.exp(le[d])))
            summ.append(dict(state=st, tonic_increment_per_s=dp[st]["dp_fraction"], polarization_mv=name.replace(" mV", "").replace("−", "-"), arm=arm, mean_rate_ratio_geometric_mean_descriptive=gmean(rr), mean_rate_ratio_min=float(rr.min()), mean_rate_ratio_max=float(rr.max()),
                             rate_power_25_60_ratio_geometric_mean_descriptive=gmean(gr), rate_power_25_60_ratio_min=float(gr.min()), rate_power_25_60_ratio_max=float(gr.max()), bold_log_effect_mean_report=e["mean"][s],
                             bold_log_effect_ci95_low_report=e["ci95"][0][s], bold_log_effect_ci95_high_report=e["ci95"][1][s], bold_power_ratio_geometric_mean=math.exp(e["mean"][s]), bold_power_ratio_ci95_low=math.exp(e["ci95"][0][s]),
                             bold_power_ratio_ci95_high=math.exp(e["ci95"][1][s]), trajectories=len(keys)))
    return rows, summ


def log_axis(ax, lo, hi, ticks):
    ax.set_yscale("log"); ax.set_ylim(lo, hi); ax.set_yticks([t for t in ticks if lo <= t <= hi]); ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}")); ax.yaxis.set_minor_locator(NullLocator())


def fig_a(rows, summ, states):
    plt.rcParams.update(RC); fig, axs = plt.subplots(1, 3, figsize=FIG_A); fig.subplots_adjust(left=0.078, right=0.992, top=0.755, bottom=0.25, wspace=0.36)
    spec = (("a", "Mean firing rate", "descriptive", "mean_rate_ratio", "mean_rate_ratio_geometric_mean_descriptive", (0.95, 1, 1.05), 3, 1.012),
            ("b", "Rate power, 25–60 Hz", "descriptive", "rate_power_25_60_ratio", "rate_power_25_60_ratio_geometric_mean_descriptive", (0.3, 0.5, 1, 2, 3), 2, 1.22),
            ("c", "BOLD power, 0.01–0.1 Hz", "geometric mean, 95% interval", "bold_power_ratio", "bold_power_ratio_geometric_mean", (0.4, 0.6, 1, 1.5, 2), 2, 1.17))
    for ax, (letter, title, sub, col, gcol, ticks, dec, pad) in zip(axs, spec):
        v = [r[col] for r in rows]; lo, hi = min(v) / pad ** 1.9, max(v) * pad ** 1.9; log_axis(ax, lo, hi, ticks); ax.axhline(1.0, color=GRID, lw=0.9, zorder=0)
        for arm, name, color, mk, dx in POL:
            for s, st in enumerate(states):
                g = [r for r in rows if r["state"] == st and r["polarization_mv"] == name.replace(" mV", "").replace("−", "-")]; y = [r[col] for r in g]; x = [s + dx + (j - 3.5) * 0.030 for j in range(len(g))]
                ax.plot(x, y, mk, color=color, ms=3.5 if mk == "o" else 3.2, mec="white", mew=0.45, zorder=4, clip_on=False)
                q = [z for z in summ if z["state"] == st and z["arm"] == arm][0]; gm = q[gcol]
                if letter == "c":
                    ax.vlines(s + dx, q["bold_power_ratio_ci95_low"], q["bold_power_ratio_ci95_high"], color=INK, lw=1.3, zorder=5); ax.plot([s + dx - 0.15, s + dx + 0.15], [gm, gm], color=INK, lw=1.0, zorder=5)
                up = gm >= 1.0
                if arm == POL[1][0]:                                            # both polarities on the same side of 1 and close: the second label goes to the other side of its markers
                    g0 = [z for z in summ if z["state"] == st and z["arm"] == POL[0][0]][0][gcol]; up = (not up) if ((g0 >= 1.0) == up and abs(math.log(gm / g0)) < 0.25) else up
                ax.annotate(f"×{gm:.{dec}f}", (s + dx, max(y) if up else min(y)), xytext=(0, 5 if up else -5), textcoords="offset points", ha="center", va="bottom" if up else "top", fontsize=6.9, color=INK)
        ax.set_xlim(-0.55, 2.55); ax.set_xticks(range(len(states))); ax.set_xticklabels([f"{st}\n{inc}" for st, inc in zip(states, ("0", "400/13", "800/13"))]); ax.tick_params(length=3, color=SECOND)
        ax.set_title(f"{letter}  {title}", loc="left", fontweight="bold", color=INK, pad=15); ax.text(0.0, 1.035, sub, transform=ax.transAxes, fontsize=7.2, color=SECOND, ha="left", va="bottom")
    axs[0].set_ylabel("Ratio to the matched baseline"); fig.supxlabel("Tonic state and increment of the target's tonic input (s$^{-1}$)", fontsize=8.5, y=0.012)
    h = [Line2D([], [], marker=mk, color="none", mfc=color, mec="white", mew=0.45, ms=5, label=f"{name} at the target") for _, name, color, mk, _ in POL]
    h.append(Line2D([], [], marker="_", color=INK, ms=9, mew=1.0, lw=1.3, label="geometric mean, 95% interval (c)"))
    fig.legend(handles=h, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.53, 1.005), columnspacing=1.8, handletextpad=0.5)
    return fig


# ------------------------------------------------------------------ figure B ------------------------------------------------------------
def table_b(R, labels):
    E = R["estimands"]; P = E["endpoints"]; edges = E["edges"]; keys = R["design"]["keys"]; cs = P["fc_contrast_by_state"]; fr = P["fc_row_interaction"]; rows = []
    for j, p in enumerate(edges):
        r = dict(parcel=p, label=labels[p])
        for s, st in enumerate(R["design"]["states"]):
            r.update({f"contrast_{st}_mean": cs["mean"][s][j], f"contrast_{st}_ci95_low": cs["ci95"][0][s][j], f"contrast_{st}_ci95_high": cs["ci95"][1][s][j]})
        r.update(change_T2_minus_T0_mean=fr["mean"][j], change_ci95_low=fr["ci95"][0][j], change_ci95_high=fr["ci95"][1][j], change_standard_error=fr["standard_error"][j])
        r.update({f"change_initialization_{k}": fr["per_key"][d][j] for d, k in enumerate(keys)}); rows.append(r)
    C = R["convergence"]; dur = [dict(windows=int(k.split("_")[1]), scored_seconds=1000 * int(k.split("_")[1]), row_mean_change_mean=C[k]["fc_row_mean_interaction"]["mean"], ci95_low=C[k]["fc_row_mean_interaction"]["ci95"][0],
                                      ci95_high=C[k]["fc_row_mean_interaction"]["ci95"][1]) for k in sorted((k for k in C if k.startswith("first_") and k.endswith("_windows")), key=lambda x: int(x.split("_")[1]))]
    h = C["first_minus_second_half_per_key"]["fc_row_mean_interaction"]; halves = [dict(initialization=k, row_mean_change_first_half_minus_second_half=h[d]) for d, k in enumerate(keys)]
    return rows, dur, halves


SUBCORTICAL = dict(accumb="accumbens", amyg="amygdala", caud="caudate", hippo="hippocampus", pal="pallidum", put="putamen", thal="thalamus")


def short(label):
    """The atlas name of a parcel without its hemisphere prefix; the abbreviated subcortical names are written out."""
    return label[2:] if label[1] == "_" else SUBCORTICAL[label[1:]]


def pairs(labels):
    """Rows of Figure B: the atlas order within a hemisphere, each row a left parcel and its right homologue (cortical 0-33 and 34-67, subcortical 68-74 and 75-81)."""
    rows = [(i, 34 + i) for i in range(34)] + [(68 + k, 75 + k) for k in range(7)]
    refuse(all(short(labels[l]) == short(labels[r]) and labels[l][0] == "L" and labels[r][0] == "R" for l, r in rows) and sorted(x for lr in rows for x in lr) == list(range(N)), "the atlas labels do not pair the two hemispheres row by row")
    return rows


def fig_b(rows, dur, halves, labels, states):
    plt.rcParams.update(RC); W, H = FIG_B; fig = plt.figure(figsize=FIG_B); A = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H]); by = {r["parcel"]: r for r in rows}; PR = pairs(labels)
    P = 0.115; cw = 0.165; y_s = 0.72; y_c = y_s + 7 * P + 0.10; top = y_c + 34 * P; groups = ((PR[:34], y_c), (PR[34:], y_s)); XH = (1.47, 2.33); XW = (3.30, 4.93); WW = 1.55      # inches: row pitch, cell width, blocks
    K = [k for k in rows[0] if k.startswith("change_initialization_")]; vals = [abs(r[f"contrast_{st}_mean"]) for r in rows for st in states] + [abs(r["change_T2_minus_T0_mean"]) for r in rows]
    vmax = math.ceil(max(vals) / 0.05) * 0.05; cmap = LinearSegmentedColormap.from_list("palette_diverging", DIVERGING); cmap.set_bad("white")
    ext = max(max(abs(r[k]) for k in K) for r in rows); lim = math.ceil(max(ext, max(max(abs(r["change_ci95_low"]), abs(r["change_ci95_high"])) for r in rows)) * 1.04 / 0.1) * 0.1; im = None
    for h, side in enumerate(("Left", "Right")):
        for pr, y0 in groups:
            n = len(pr); ps = [x[h] for x in pr]
            S_ = np.array([[by[p][f"contrast_{st}_mean"] if p in by else np.nan for st in states] for p in ps]); C_ = np.array([[by[p]["change_T2_minus_T0_mean"] if p in by else np.nan] for p in ps])
            for Z, x, lab in ((S_, XH[h], states), (C_, XH[h] + 3 * cw + 0.05, ["T2 − T0"])):
                ax = A(x, y0, Z.shape[1] * cw, n * P); im = ax.imshow(np.ma.masked_invalid(Z), cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto", extent=(0, Z.shape[1], n, 0), interpolation="nearest"); ax.set_yticks([])
                for i, p in enumerate(ps):
                    if p == TARGET:
                        ax.add_patch(Rectangle((0, i), Z.shape[1], 1, facecolor="white", edgecolor=MUTED, hatch="//////", lw=0.0))
                for sp in ax.spines.values():
                    sp.set_visible(False)
                if n == 7:
                    ax.set_xticks([j + 0.5 for j in range(Z.shape[1])]); ax.set_xticklabels(lab, rotation=90, fontsize=7.2); ax.tick_params(length=0, pad=2)
                else:
                    ax.set_xticks([])
            ax = A(XW[h], y0, WW, n * P); ax.set_xlim(-lim, lim); ax.set_ylim(n, 0); ax.axvline(0, color=GRID, lw=0.9, zorder=1)
            for i, p in enumerate(ps):
                if i % 2 == 0:
                    ax.axhspan(i, i + 1, facecolor="#f4f3ee", lw=0, zorder=0)
                if p == TARGET:
                    ax.axhspan(i, i + 1, facecolor="white", edgecolor=MUTED, hatch="//////", lw=0.0, zorder=1); continue
                r = by[p]; v = [r[k] for k in K]; ax.plot(v, [i + 0.5] * len(v), "o", color=MUTED, ms=1.9, mew=0, zorder=2); ax.hlines(i + 0.5, r["change_ci95_low"], r["change_ci95_high"], color=INK, lw=1.0, zorder=3)
                ax.plot(r["change_T2_minus_T0_mean"], i + 0.5, "o", color=INK, ms=2.7, mew=0, zorder=4)
            ax.set_yticks([])
            for k_, sp in ax.spines.items():
                sp.set_visible(k_ == "bottom" and n == 7)
            if n == 7:
                tk = [t for t in (-0.4, -0.2, 0.0, 0.2, 0.4) if abs(t) <= lim - 0.1 + 1e-9]; ax.set_xticks(tk); ax.set_xticklabels([f"{t:+.1f}".replace("-", "−").replace("+0.0", "0") for t in tk]); ax.tick_params(length=3, color=SECOND)   # no label at the ends, where the two panels meet
                ax.set_xlabel("FC difference, T2 − T0", labelpad=2)
            else:
                ax.set_xticks([])
        fig.text((XH[h] + 2 * cw + 0.025) / W, (top + 0.05) / H, side, ha="center", va="bottom", fontsize=7.8, color=SECOND); fig.text((XW[h] + WW / 2) / W, (top + 0.05) / H, side, ha="center", va="bottom", fontsize=7.8, color=SECOND)
    for pr, y0 in groups:
        for i, (l, r_) in enumerate(pr):
            fig.text((XH[0] - 0.06) / W, (y0 + (len(pr) - i - 0.5) * P) / H, short(labels[l]) + (" (left: target)" if l == TARGET else ""), ha="right", va="center", fontsize=6.3, color=INK, fontweight="bold" if l == TARGET else "normal")
    fig.text(0.05 / W, (top + 0.27) / H, "a  FC contrast, +0.5 mV minus −0.5 mV", ha="left", va="bottom", fontsize=8.8, fontweight="bold", color=INK)
    fig.text(XW[0] / W, (top + 0.27) / H, "b  Change from T0 to T2 on every edge", ha="left", va="bottom", fontsize=8.8, fontweight="bold", color=INK)
    cax = A(XH[0], top + 1.02, XH[1] + 4 * cw + 0.05 - XH[0], 0.085); cb = fig.colorbar(im, cax=cax, orientation="horizontal"); tk = [t for t in (-0.4, -0.2, 0.0, 0.2, 0.4) if abs(t) <= vmax + 1e-9]; cb.set_ticks(tk)
    cb.ax.set_xticklabels([f"{t:+.1f}".replace("-", "−").replace("+0.0", "0") for t in tk]); cb.ax.tick_params(labelsize=7.2, length=2.5); cb.outline.set_linewidth(0.5)
    fig.text(XH[0] / W, (top + 1.15) / H, "FC difference (panel a)", ha="left", va="bottom", fontsize=7.8, color=INK)
    axc = A(XW[0] + 0.62, top + 0.93, 1.38, 0.52); xs = [d["windows"] for d in dur]; axc.axhline(0, color=GRID, lw=0.9, zorder=0)
    for d in dur:
        axc.vlines(d["windows"], d["ci95_low"], d["ci95_high"], color=INK, lw=1.2, zorder=3); axc.plot(d["windows"], d["row_mean_change_mean"], "o", color=INK, ms=4, mew=0, zorder=4)
    m = max(max(abs(d["ci95_low"]), abs(d["ci95_high"])) for d in dur); lc = math.ceil(m * 1.08 / 0.02) * 0.02; axc.set_ylim(-lc, lc); axc.set_xlim(0.5, max(xs) + 1.0); axc.set_xticks(xs); axc.set_xticklabels([str(x) for x in xs]); axc.tick_params(length=3, color=SECOND)
    axc.set_yticks([-(lc - 0.02), 0, lc - 0.02]); axc.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.2f}".replace("-", "−").replace("+0.00", "0").replace("−0.00", "0"))); axc.set_xlabel("Scored windows of 1000 s", labelpad=2)
    fig.text(XW[0] / W, (top + 1.56) / H, "c  Row mean, by scored duration", ha="left", va="bottom", fontsize=8.8, fontweight="bold", color=INK)
    axd = A(XW[1] + WW - 0.62, top + 0.93, 0.62, 0.52); hv = [x["row_mean_change_first_half_minus_second_half"] for x in halves]; axd.axhline(0, color=GRID, lw=0.9, zorder=0)
    axd.plot([(j - (len(hv) - 1) / 2) * 0.09 for j in range(len(hv))], hv, "o", color=MUTED, ms=2.6, mew=0, zorder=2, clip_on=False); axd.plot([-0.42, 0.42], [np.mean(hv)] * 2, color=INK, lw=1.3, zorder=3)
    ld = math.ceil(max(abs(x) for x in hv) * 1.08 / 0.05) * 0.05; axd.set_ylim(-ld, ld); axd.set_xlim(-0.6, 0.6); axd.set_xticks([0]); axd.set_xticklabels(["first minus\nsecond half"], fontsize=7.6); axd.tick_params(length=3, color=SECOND)
    axd.set_yticks([-ld, 0, ld]); axd.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:+.2f}".replace("-", "−").replace("+0.00", "0").replace("−0.00", "0")))
    fig.text((XW[1] + WW - 1.05) / W, (top + 1.56) / H, "d  Half records", ha="left", va="bottom", fontsize=8.8, fontweight="bold", color=INK)
    h_ = [Line2D([], [], marker="o", color="none", mfc=MUTED, mew=0, ms=3.2, label="one initialization"), Line2D([], [], marker="o", color=INK, mfc=INK, mew=0, ms=3.6, lw=1.0, label="mean and pointwise 95% interval (b)")]
    fig.legend(handles=h_, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=((XW[0] + XW[1] + WW) / 2 / W, 0.0), columnspacing=1.6, handletextpad=0.5, fontsize=7.6)
    return fig, vmax


# ------------------------------------------------------------------ check, text and files ------------------------------------------------
def selfcheck(fig, name):
    """figcheck overlap.check (collisions, clipping, printed type size) when the skill is installed."""
    if not os.path.isdir(FIGCHECK):
        CHECKS[name] = "figcheck skill not installed; not checked"; return
    sys.path.insert(0, FIGCHECK); import overlap
    f = overlap.check(fig, placed_frac=PLACED[name], name=name, min_pt=6.0, textwidth_in=TEXTWIDTH_IN, check_clipping=True, quiet=True)
    CHECKS[name] = dict(placed_frac=round(PLACED[name], 3), textwidth_in=round(TEXTWIDTH_IN, 2), min_pt=6.0, findings=[str(x) for x in f])


def num(v, d=4):
    s = f"{v:.{d}f}"; s = s.lstrip("-") if float(s) == 0 else s; return s.replace("-", "−")


def captions(R, cfg, summ, rowsb, dur, halves, vmax):
    P = R["estimands"]["endpoints"]; pw = P["power_interaction"]; fm = P["fc_row_mean_interaction"]; bs = R["estimands"]["bootstrap"]; q = {(z["state"], z["arm"]): z for z in summ}; st = cfg["states"]
    rng = lambda col: f"{min(z[col] for z in summ):.3f} to {max(z[col] for z in summ):.3f}"
    ratio = lambda s, a: f"{q[(s, a)]['bold_power_ratio_geometric_mean']:.2f} ({q[(s, a)]['bold_power_ratio_ci95_low']:.2f} to {q[(s, a)]['bold_power_ratio_ci95_high']:.2f})"
    posn = sum(r["change_T2_minus_T0_mean"] > 0 for r in rowsb); negn = sum(r["change_T2_minus_T0_mean"] < 0 for r in rowsb); mn = min(r["change_T2_minus_T0_mean"] for r in rowsb); mx = max(r["change_T2_minus_T0_mean"] for r in rowsb)
    fsm = P["fc_row_mean_by_state"]; h = R["convergence"]["first_minus_second_half_per_key"]["fc_row_mean_interaction"]
    ta = (f"A −0.5 mV polarization of the target multiplies its BOLD fluctuation power by {q[('T0', 'neg050')]['bold_power_ratio_geometric_mean']:.2f} in state T0 and by {q[('T2', 'neg050')]['bold_power_ratio_geometric_mean']:.2f} in state T2")
    tb = (f"The polarity contrast of the target's FC changes from T0 to T2 by −{abs(mn):.2f} to +{mx:.2f} on single edges and by {num(fm['mean'])} on the row mean")
    ca = ("**Figure A. Responses of the target parcel to a polarization of −0.5 and +0.5 mV in three tonic states, as ratios to the matched zero-field record.** "
          f"The model is the deterministic whole-brain network of 82 parcels; the target is parcel {TARGET}, the left rostral middle frontal cortex. The tonic states T0, T1 and T2 raise the target's tonic input from initialization by "
          f"{st[0]['dp_fraction']}, {st[1]['dp_fraction']} and {st[2]['dp_fraction']} $\\mathrm{{s}}^{{-1}}$ (about {st[0]['dp_per_s']:.1f}, {st[1]['dp_per_s']:.1f} and {st[2]['dp_per_s']:.1f} $\\mathrm{{s}}^{{-1}}$), nominally the shifts of a polarization of "
          f"{st[0]['mv_equivalent']:g}, {st[1]['mv_equivalent']:g} and {st[2]['mv_equivalent']:g} mV; a tonic increment acts from initialization and the field is ramped in later, so equal nominal levels do not share an onset history. "
          "The field is zero through 400 s and reaches its value at 600 s; every record lasts 11,000 s and is scored in ten windows of 1000 s over 1000 to 11,000 s. "
          f"Each marker is one complete trajectory, eight initializations per state and polarity (blue circles −0.5 mV, orange squares +0.5 mV), divided by the zero-field record of the same state and initialization; the gray line marks a ratio of 1 "
          "and the vertical axes are logarithmic. The number at each group is the geometric mean of its eight ratios. "
          "**a**, mean firing rate of the target, averaged over the ten windows. **b**, power of the target's firing rate in 25 to 60 Hz, averaged over the ten windows. Panels a and b are descriptive: their ratios and geometric means are "
          f"formed here from the archived window values and carry no interval; the geometric means of the six groups, not single trajectories, range from {rng('mean_rate_ratio_geometric_mean_descriptive')} for the mean rate and from "
          f"{rng('rate_power_25_60_ratio_geometric_mean_descriptive')} for the 25 to 60 Hz power. "
          "**c**, BOLD fluctuation power of the target in 0.01 to 0.1 Hz, the arithmetic mean of the ten window powers. The BOLD signal of every field record is normalized by the fixed means of its zero-field record over 1000 to 11,000 s, so "
          "numerator and denominator share one normalization. The black bar is the geometric mean, the exponential of the mean log ratio over the eight initializations, and the black line its 95% percentile interval from "
          f"{bs['resamples']:,} resamples of whole initializations, both from the confirmation report: −0.5 mV gives {ratio('T0', 'neg050')} at T0, {ratio('T1', 'neg050')} at T1 and {ratio('T2', 'neg050')} at T2; +0.5 mV gives "
          f"{ratio('T0', 'pol050')}, {ratio('T1', 'pol050')} and {ratio('T2', 'pol050')}. The declared primary endpoint, the log ratio for −0.5 mV at T2 minus that at T0, is {num(pw['mean'])} ({num(pw['ci95'][0])} to {num(pw['ci95'][1])}), "
          f"positive in {sum(x > 0 for x in pw['per_key'])} of {len(pw['per_key'])} initializations. The intervals describe this ensemble of eight initializations of a deterministic model; the polarizations are model values at one parcel "
          "and imply no montage or current.")
    cb = ("**Figure B. Functional connectivity of the target with the 81 other parcels: polarity contrast by tonic state and its change from T0 to T2.** "
          "FC is that of the BOLD signal in 0.01 to 0.1 Hz, formed for each trajectory from the mean of its ten window covariances; the contrast is the FC of the +0.5 mV record minus that of the −0.5 mV record of the same state and "
          "initialization. Every parcel has a row, in the order of the atlas within its hemisphere and with the left and the right parcel of the same name side by side: the 68 cortical parcels, 0 to 33 and 34 to 67, carry their names in the Desikan–Killiany "
          "atlas, and the 14 further parcels, 68 to 74 and 75 to 81, are subcortical structures. The hatched cell is the target itself. "
          f"**a**, mean contrast over the eight initializations in T0, T1 and T2 and, in the fourth column, its change from T0 to T2, all on one color scale from −{vmax:.2f} (blue) through zero (light gray) to +{vmax:.2f} (red). "
          "**b**, the change from T0 to T2 on every edge: gray dots are the eight initializations, the black dot their mean and the black line the pointwise 95% percentile interval; the shading of alternate rows only guides the eye. Every edge is "
          "drawn and none is selected; the intervals are pointwise, so their number above or below zero is no familywise evidence about the row. The root-mean-square standard error over the edges is "
          f"{R['estimands']['precision']['rms_edge_standard_error']:.6f}, against a declared reporting target of {R['estimands']['precision']['targets']['rms_edge_standard_error']}. "
          f"**c**, the mean of the change over the 81 edges when the first 2, 5 and all 10 windows are scored, with its 95% interval: " + ", ".join(f"{num(d['row_mean_change_mean'])} ({num(d['ci95_low'])} to {num(d['ci95_high'])})" for d in dur)
          + f". The row mean is small because changes of opposite sign cancel: {posn} edges have a positive mean change and {negn} a negative one, between {num(mn)} and {num(mx)}, while the mean contrast of the row is "
          + ", ".join(f"{num(fsm['mean'][s])} in {t}" for s, t in enumerate(R["design"]["states"])) + f". **d**, the row mean of the change estimated on the first five windows minus that on the last five, one gray dot per initialization and the black bar their mean, {num(sum(h) / len(h))}, positive in "
          f"{sum(x > 0 for x in h)} of {len(h)}; the mean is a descriptive summary formed here from the report's values, and the report carries no interval for it. Panels c and d do not establish convergence of the row mean, and no "
          "stationarity is claimed. "
          "The intervals describe the eight initializations of a deterministic model.")
    return ta, tb, ca, cb


def tex(s):
    """A caption written in the Markdown of captions.md, as LaTeX: bold, percent signs and the plain minus sign."""
    out = []; parts = s.split("**")
    for i, p in enumerate(parts):
        p = p.replace("%", "\\%").replace("&", "\\&"); out.append("\\textbf{" + p + "}" if i % 2 else p)
    return "".join(out)


def write_csv(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader()
        for r in rows:
            w.writerow({k: (repr(float(v)) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()})


DRAWN = ("figA_state_responses.pdf", "figA_state_responses.png", "figB_target_row_fc.pdf", "figB_target_row_fc.png", "figA_table.csv", "figA_summary.csv", "figB_table.csv", "figB_duration.csv", "figB_halves.csv")


def main(captions_only=False):
    R, cfg, labels, rate, gam, src = load(); states = R["design"]["states"]; ra, sa = table_a(R, cfg, rate, gam); rb, dur, halves = table_b(R, labels); kept = None
    if captions_only:                                                           # the figures and tables stay as they are on disk, at the hashes of the run that wrote them
        with open(os.path.join(HERE, "sources.json")) as f:
            prev = json.load(f)
        with open(os.path.join(HERE, "figcheck.json")) as f:
            CHECKS.update(json.load(f))
        refuse(all(sha(os.path.join(HERE, n)) == prev["outputs"][n] for n in DRAWN), "a figure or a table on disk is not the one that sources.json records; run without --captions")
        vmax = prev["color_scale"]["limit"]; kept = prev.get("figures_and_tables") or dict(written=prev["generated"], git_head=prev["git_head"], generator_sha256=prev["generator"]["sha256"])
    else:
        fa = fig_a(ra, sa, states); selfcheck(fa, "figA_state_responses"); fb, vmax = fig_b(rb, dur, halves, labels, states); selfcheck(fb, "figB_target_row_fc")
        for fig, name in ((fa, "figA_state_responses"), (fb, "figB_target_row_fc")):
            for ext in ("pdf", "png"):
                fig.savefig(os.path.join(HERE, f"{name}.{ext}"))
            plt.close(fig)
        write_csv(os.path.join(HERE, "figA_table.csv"), ra); write_csv(os.path.join(HERE, "figA_summary.csv"), sa); write_csv(os.path.join(HERE, "figB_table.csv"), rb); write_csv(os.path.join(HERE, "figB_duration.csv"), dur); write_csv(os.path.join(HERE, "figB_halves.csv"), halves)
    ta, tb, ca, cb = captions(R, cfg, sa, rb, dur, halves, vmax); stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z"); head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    by = (f"Klaus, {stamp}. Prepared for scientific review; no manuscript claim follows from these figures. Drawn from the confirmation report {REPORT_SHA[:12]}… (72 admitted trajectories; baselines of release "
          f"{R['admission']['base']['release']}, field records of release {R['admission']['arm']['release']}; configuration {R['configuration_sha256'][:12]}…) and, for panels a and b of Figure A, from the 72 archives at the hashes their ledgers name. "
          "Generator figures.py; values in the tables beside it; hashes in sources.json.")
    with open(os.path.join(HERE, "captions.md"), "w") as f:
        f.write(f"# {ta}\n\n{by}\n\n![Figure A](figA_state_responses.png)\n\n{ca}\n\n# {tb}\n\n![Figure B](figB_target_row_fc.png)\n\n{cb}\n")
    page = lambda title, fig, width, cap, by=None: ("{\\large\\bfseries " + tex(title) + "}" + ("\\\\[2pt]\n{\\small " + tex(by) + "}" if by else "") + "\n\n\\begin{center}\n\\includegraphics[width=" + width + "]{" + fig + "}\n\\end{center}\n\\vspace{-4pt}\n{\\small " + tex(cap) + "\\par}\n")
    with open(os.path.join(HERE, "confirmation_figures.tex"), "w") as f:
        f.write("% generated by figures.py; do not edit\n\\documentclass[10pt]{article}\n\\usepackage[a4paper,left=15mm,right=15mm,top=12mm,bottom=12mm]{geometry}\n\\usepackage{fontspec}\n\\usepackage{amsmath}\n\\usepackage{graphicx}\n"
                "\\setlength{\\parindent}{0pt}\\setlength{\\parskip}{3pt}\n\\pagestyle{empty}\n\\begin{document}\n" + page(ta, "figA_state_responses.pdf", "170mm", ca, by) + "\\newpage\n" + page(tb, "figB_target_row_fc.pdf", "170mm", cb) + "\\end{document}\n")
    src.update(generated=stamp, git_head=head, generator=dict(path=os.path.relpath(os.path.abspath(__file__), ROOT), sha256=sha(os.path.abspath(__file__))), archives_count=len(src["archives"]),
               outputs={n: sha(os.path.join(HERE, n)) for n in DRAWN + ("captions.md", "confirmation_figures.tex")},
               descriptive=["mean firing-rate ratios and their geometric means (Figure A, panel a)", "25 to 60 Hz rate-power ratios and their geometric means (Figure A, panel b)", "counts of edges with a positive or a negative mean change, and the range of the mean changes (caption of Figure B)",
                            "mean over the initializations of the report's first-half minus second-half values of the row-mean change (Figure B, panel d)"],
               color_scale=dict(colors=DIVERGING, limit=vmax, note="one signed scale for the three state rows and the change row of Figure B, symmetric about zero"))
    if kept:
        src["figures_and_tables"] = dict(kept, note="the two figures (pdf, png) and the five tables were written by that run and are unchanged since; a later run with --captions rewrote captions.md and confirmation_figures.tex only")
    with open(os.path.join(HERE, "sources.json"), "w") as f:
        json.dump(src, f, indent=1); f.write("\n")
    with open(os.path.join(HERE, "figcheck.json"), "w") as f:
        json.dump(CHECKS, f, indent=1); f.write("\n")
    print(json.dumps(dict(figures=["figA_state_responses", "figB_target_row_fc"], trajectories=len(ra) + 24, archives=len(src["archives"]), agreement=src["agreement_with_report_regime_table"], figcheck=CHECKS, color_limit=vmax, titles=[ta, tb]), indent=1))


if __name__ == "__main__":
    main(captions_only="--captions" in sys.argv[1:])
