#!/usr/bin/env python3
"""Three candidate figures that summarize the polarization results for the paper, each on one page with its caption. Proposals in a
notes folder: the manuscript and its figures are Kaiti's, and nothing here writes into them. No simulation: the saved reports, the
values of the sweep's page, the two tables of the cycle map and the accepted archives at the hashes of their ledgers.

    manuscript/code/.venv/bin/python notes/2026-12-02_klaus_paper_figures/paper_figures.py
    cd notes/2026-12-02_klaus_paper_figures && xelatex -interaction=nonstopmode paper_figures.tex

Figure 1, the target across its gamma cycle: the fast fluctuation and the slow power against the position of the target above the
lower edge of its own gamma cycle, over the whole cycle (tonic sweep) and near the lower edge (four tonic inputs, each without field
and with -0.5 or +0.5 mV). Figure 2, the response to the field at the four tonic inputs (mean rate, fast power, slow BOLD power) and
the split of the slow BOLD power into the target's own term and the input from the network. Figure 3, the FC of the target.

Color has one meaning in the three figures: blue is -0.5 mV, black or gray no field, orange +0.5 mV. The loaders and checks are those
of notes/2026-12-02_klaus_low_tonic_results/state_page.py, which is imported; palette, page template and figure check are those of the
cycle map. Declared endpoints are taken from the reports with their intervals; everything else is descriptive. The records at the
lowered tonic input and of the sweep come from releases that Kaiti has not reviewed; every page says so.
"""
import csv, hashlib, importlib.util, json, os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
def module(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
ST = module("state_page", os.path.join(ROOT, "notes", "2026-12-02_klaus_low_tonic_results", "state_page.py")); CM = ST.CM
BLUE, INK, SECOND, MUTED, GRID, SHADE, AMBER = ST.BLUE, ST.INK, ST.SECOND, ST.MUTED, ST.GRID, ST.SHADE, ST.AMBER; TARGET = ST.TARGET; LOW, LONG = ST.LOW, ST.LONG
ARMS, U, COL, MK, SHIFT, STATES = ST.ARMS, ST.U, ST.COL, ST.MK, ST.SHIFT, ST.STATES; sha, arr, gm, n_ = ST.sha, ST.arr, ST.gm, ST.n_
SWEEP = os.path.join(ROOT, "notes", "2026-12-01_klaus_gamma_sweep"); MAP = os.path.join(ROOT, "notes", "2026-12-01_klaus_gamma_cycle_map"); LAB = {"Tm1": "−1", "T0": "0", "T1": "+1", "T2": "+2"}
SPREAD = {(1402, 1): -1.8, (1402, 2): -0.6, (1401, 1): 0.6, (1401, 2): 1.8}; ICM = {1402: "o", 1401: "s"}; ZOOM = (-2.4, 3.3)


def extra(cells):
    """Per cell and starting state: the position above the lower edge of the isolated parcel's cycle (from the record's own delivered
    input, plus the polarization) and the rate power in 25-60 Hz (mean of the ten windows). The report of the extension holds both for
    the lowered and the original input; for the two raised inputs they are read from the archives, and the original input is read both
    ways as a check."""
    cfg = json.load(open(os.path.join(LOW, "low_tonic_config.json"))); X = json.load(open(os.path.join(LOW, "extension_report.json"))); C = json.load(open(os.path.join(ROOT, cfg["reference"]["report"]["file"])))
    keys = C["design"]["keys"]; ac_ = C["design"]["arms"]; sts = C["design"]["states"]; h0 = cfg["local_reference"]["lower_hopf_input_per_s"]; g = cfg["states"][0]["dp_per_s"] / cfg["states"][0]["mv_equivalent"]
    diag = {(r["state"], r["arm"], r["key"]): r for s_ in ("lowered", "original") for r in X["diagnostics"][s_]}; done = {}; cross = dict(position=0.0, fast=0.0); read = 0
    for ph in ("base", "arm"):
        done.update({r["job"]: (ph, r["npz_sha256"]) for r in json.load(open(os.path.join(LONG, ph, "ledger.json")))["rows"] if r.get("kind") == "job_done"})
    for st in STATES:
        for a in ARMS:
            pos, fast = [], []
            for d, k in enumerate(keys):
                if (st, a, k) in diag:
                    pos.append(diag[(st, a, k)]["position_above_isolated_lower_hopf_mv"]); fast.append(float(np.mean(diag[(st, a, k)]["rate_power_25_60"])))
                if st != "Tm1":
                    cid = C["design"]["ids"][d][sts.index(st)][ac_.index(a)]; ph, want = done[cid]; ap = os.path.join(LONG, ph, "records", cid + ".npz"); assert sha(ap) == want
                    case = json.load(open(os.path.join(LONG, ph, "cases", cid + ".json"))); jb = [i for i, b in enumerate(case["fast_measurement"]["bands_hz"]) if list(b) == [25.0, 60.0]]; assert len(jb) == 1
                    with np.load(ap, allow_pickle=False) as z:
                        p_ = float((z["delivered_mean"][-1, TARGET] - h0) / g); f_ = float(np.mean(z["fast_bandpow"][:, 0, jb[0], TARGET]))
                    read += 1
                    if (st, a, k) in diag:
                        cross["position"] = max(cross["position"], abs(p_ - pos[-1])); cross["fast"] = max(cross["fast"], abs(f_ / fast[-1] - 1))
                    else:
                        pos.append(p_); fast.append(f_)
            cells[(st, a)]["position"] = np.array(pos) + U[a]; cells[(st, a)]["fast"] = np.array(fast)
    return dict(g_per_mv=g, lower_hopf_input_per_s=h0, archives_read=read, largest_difference_archive_against_report_at_the_original_input=cross)


def sweep_data():
    pj = json.load(open(os.path.join(SWEEP, "production_pages", "sweep_pages.json"))); rp = os.path.join(SWEEP, "sweep", "analysis_report.json")
    assert pj["report_sha256"] == sha(rp), "the values of the sweep's page were not generated from the committed closure record"
    fl = lambda x: float(x) if x not in ("", None, "None") else np.nan
    rows = [{k: (int(float(v)) if k in ("ic", "w") else fl(v)) for k, v in r.items()} for r in csv.DictReader(open(os.path.join(SWEEP, "production_pages", "sweep_windows.csv")))]
    iso = list(csv.DictReader(open(os.path.join(MAP, "cycle_map_isolated.csv")))); edge = list(csv.DictReader(open(os.path.join(MAP, "cycle_map_network.csv"))))
    I = dict(x=np.array([fl(r["position_mv_above_switch_on"]) for r in iso]), sd=np.array([fl(r["rate_rms_per_s"]) for r in iso]))
    E = [dict(x=fl(r["position_mv"]), sd=fl(r["rate_rms_per_s"])) for r in edge if r["experiment"] == "closing-edge control"]
    return rows, I, E, dict(report_sha256=pj["report_sha256"], upper_edge_mv=pj["upper_reference_mv"], windows=len(rows), levels=pj["levels_mv"])


def base(ax):
    ax.tick_params(length=3, color=SECOND); ax.grid(axis="y", color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
def title(ax, t):
    ax.set_title(t, loc="left", fontweight="bold", color=INK, pad=4)
def logy(ax, ticks, lo, hi):
    ax.set_yscale("log"); ax.set_ylim(lo, hi); ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks]); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())


def fig1(cells, comp, rows, I, E, width):
    plt.rcParams.update(CM.RC); FIG = (6.7, 5.72); fig = plt.figure(figsize=FIG); W, H = FIG; A = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    ys = (4.14, 2.64, 1.14); ax = [[A(0.68, y, 2.85, 1.2), A(4.22, y, 2.33, 1.2)] for y in ys]
    def sweep(a, key, zoom):
        for r in rows:
            if np.isfinite(r[key]) and (not zoom or ZOOM[0] < r["d"] < ZOOM[1]):
                a.plot([r["d"] + (0 if zoom else SPREAD[(r["ic"], r["w"])])], [r[key]], ICM[r["ic"]], color=SECOND, mfc=(SECOND if r["w"] == 1 else "white"), mec=SECOND, mew=0.7, ms=3.2, zorder=4, clip_on=False)
    def four(a, value, agg, ms=5.0):
        for st in STATES:
            for arm in ARMS:
                c = cells[(st, arm)]; a.plot([float(np.mean(c["position"]))], [agg(value(st, arm))], MK[arm], color=COL[arm], ms=ms, mec="white", mew=0.5, zorder=6, clip_on=False)
    mean = lambda v: float(np.mean(v))
    for j, zoom in enumerate((False, True)):
        for i in range(3):
            a = ax[i][j]; base(a); a.axvline(0, color=MUTED, lw=0.7, zorder=1)
            if zoom:
                a.set_xlim(*ZOOM); a.set_xticks([-2, -1, 0, 1, 2, 3]); a.set_xticklabels(["−2", "−1", "0", "1", "2", "3"])
            else:
                a.set_xlim(-9, 112); a.set_xticks([0, 20, 40, 60, 80, 100]); a.axvline(width, color=MUTED, lw=0.7, zorder=1); a.axvspan(ZOOM[0], ZOOM[1], color=SHADE, lw=0, zorder=0)
            if i < 2:
                a.tick_params(labelbottom=False)
        a = ax[0][j]; a.plot(I["x"], I["sd"], color=INK, lw=1.0, zorder=3); sweep(a, "sd", zoom); four(a, lambda st, arm: cells[(st, arm)]["rate_sd"], mean, ms=(5.0 if zoom else 3.6))
        if not zoom:
            a.plot([e["x"] for e in E], [e["sd"] for e in E], "D", color=MUTED, mfc=MUTED, mec="white", mew=0.3, ms=3.0, zorder=3)
        a.set_ylim(0, 0.72 if zoom else 2.4); a.set_yticks([0, 0.2, 0.4, 0.6] if zoom else [0, 0.5, 1, 1.5, 2])
        a = ax[1][j]; sweep(a, "rate_ratio", zoom); four(a, lambda st, arm: cells[(st, arm)]["ratio"]["rate"], gm, ms=(5.0 if zoom else 3.6)); logy(a, [0.01, 0.1, 1], 0.003, 4.5); a.axhline(1, color=MUTED, lw=0.7, zorder=1)
        a = ax[2][j]; sweep(a, "bold_fixed_ratio", zoom); four(a, lambda st, arm: np.array([comp[(st, arm)]["level"]["total"]]), gm, ms=(5.0 if zoom else 3.6)); logy(a, [0.1, 0.3, 1, 3], 0.04, 4.5); a.axhline(1, color=MUTED, lw=0.7, zorder=1)
        if zoom:
            inc = [c["level"]["incoming"] for c in comp.values()]; a.axhspan(min(inc), max(inc), xmin=0.14, xmax=0.93, color=AMBER, alpha=0.22, lw=0, zorder=2); a.text(3.2, min(inc) * 0.74, "input from the network alone", ha="right", va="top", fontsize=7.5, color=SECOND)
    ax[0][0].set_ylabel("Rate SD (s$^{-1}$)"); ax[1][0].set_ylabel("Rate power / original"); ax[2][0].set_ylabel("BOLD power / original")
    title(ax[0][0], "a  Fast fluctuation, whole cycle"); title(ax[0][1], "b  Near the oscillation onset"); title(ax[1][0], "c  Slow power of the firing rate"); title(ax[1][1], "d  Near the oscillation onset"); title(ax[2][0], "e  Slow BOLD power, fixed normalization"); title(ax[2][1], "f  Near the oscillation onset")
    ax[2][0].set_xlabel("Input of the target above its oscillation onset, ξ (mV-equivalent)"); ax[2][1].set_xlabel("ξ (mV-equivalent)")
    ax[0][0].text(52, 0.18, "the parcel alone oscillates\nbetween the two lines", ha="center", va="bottom", fontsize=7.5, color=SECOND, linespacing=1.15)
    h = [Line2D([], [], color=INK, lw=1.0, label="parcel alone"), Line2D([], [], marker="o", color="none", mfc=SECOND, mec=SECOND, ms=4.2, label="tonic sweep (one window)"),
         Line2D([], [], marker="D", color="none", mfc=MUTED, mec="white", ms=4.2, label="control at the upper edge"), Line2D([], [], marker="v", color="none", mfc=BLUE, mec="white", ms=6, label="four tonic inputs, polarization −0.5 mV"),
         Line2D([], [], marker="o", color="none", mfc=INK, mec="white", ms=5.6, label="four tonic inputs, no polarization"), Line2D([], [], marker="^", color="none", mfc=AMBER, mec="white", ms=6, label="four tonic inputs, polarization +0.5 mV")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.004), ncol=3, frameon=False, handletextpad=0.3, columnspacing=1.4, handlelength=1.4)
    return fig


def by_state(a, cells, value, declared=None):
    """Per tonic input: the eight starting states as dots, and the geometric mean (with the declared interval where one exists)."""
    a.axvspan(-1.42, -0.58, color=SHADE, lw=0, zorder=0); a.set_xlim(-1.5, 2.5); a.set_xticks([-1, 0, 1, 2]); a.set_xticklabels(["−1\nlowered", "0\noriginal", "+1\nraised", "+2\nraised"]); a.axhline(1.0, color=MUTED, lw=0.8, zorder=1)
    for st in STATES:
        for arm, off in (("neg050", -0.13), ("pol050", 0.13)):
            c = cells[(st, arm)]; x = SHIFT[st] + off; r = value(st, arm); jit = np.linspace(-0.07, 0.07, r.size); a.plot(x + jit, r, ".", color=COL[arm], ms=3.2, alpha=0.45, mew=0, zorder=2)
            if declared:
                a.plot([x, x], np.exp(c["L"]["ci"]), color=COL[arm], lw=1.6, zorder=3, solid_capstyle="butt")
            a.plot([x], [gm(r)], MK[arm], color=COL[arm], ms=6.0, mec="white", mew=0.6, zorder=4)


def fig2(cells, comp):
    plt.rcParams.update(CM.RC); FIG = (6.7, 5.75); fig = plt.figure(figsize=FIG); W, H = FIG; A = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    a = A(0.68, 3.75, 2.5, 1.6); b = A(4.05, 3.75, 2.5, 1.6); c = A(0.68, 1.05, 2.5, 1.6); d = A(4.05, 1.05, 2.5, 1.6); ratio = lambda q: (lambda st, arm: cells[(st, arm)][q] / cells[(st, "native")][q])
    for x in (a, b, c, d):
        base(x)
    by_state(a, cells, ratio("mean_rate")); a.set_ylim(0.93, 1.07); a.set_yticks([0.95, 1.0, 1.05]); a.set_ylabel("Rate, polarized / not polarized"); title(a, "a  Mean firing rate"); a.text(-1.0, 1.066, "new", ha="center", va="top", fontsize=7.5, color=SECOND)
    by_state(b, cells, ratio("fast")); logy(b, [0.3, 0.5, 1, 2, 3], 0.22, 4.2); b.set_ylabel("Power, polarized / not polarized"); title(b, "b  Rate power in 25–60 Hz")
    by_state(c, cells, lambda st, arm: np.exp(cells[(st, arm)]["L"]["per_key"]), declared=True); logy(c, [0.4, 0.6, 0.8, 1, 1.5, 2], 0.36, 2.15); c.set_ylabel("Power, polarized / not polarized"); title(c, "c  Slow BOLD power, 0.01–0.1 Hz")
    for x in (a, b, c):
        x.set_xlabel("Change of the target's tonic input, s (mV-equivalent)")
    order = sorted(comp, key=lambda k: (float(np.mean(cells[k]["position"])), SHIFT[k[0]])); xs = [float(np.mean(cells[k]["position"])) for k in order]; d.axvline(0, color=MUTED, lw=0.7, zorder=1)
    for q, ls, mk in (("total", "-", "o"), ("local", "--", "s"), ("incoming", ":", "D")):
        ys = [comp[k]["level"][q] for k in order]; d.plot(xs, ys, ls, color=INK, lw=1.0, zorder=3); d.plot(xs, ys, mk, color=INK, ms=3.6, mec="white", mew=0.4, zorder=4)
    peak = max(comp[k]["level"]["total"] for k in order); xp = xs[int(np.argmax([comp[k]["level"]["total"] for k in order]))]
    d.text(xp, peak + 0.1, "total", ha="center", va="bottom", fontsize=7.5, color=SECOND); d.text(xp, 1.25, "own term", ha="center", va="top", fontsize=7.5, color=SECOND); d.text(xs[-1], comp[order[-1]]["level"]["incoming"] + 0.1, "input from the network", ha="right", va="bottom", fontsize=7.5, color=SECOND)
    d.set_xlim(-1.75, 3.1); d.set_xticks([-1, 0, 1, 2, 3]); d.set_xticklabels(["−1", "0", "1", "2", "3"]); d.set_ylim(0, 2.45); d.set_yticks([0, 0.5, 1, 1.5, 2]); d.set_ylabel("Slow power / total of the original"); d.set_xlabel("Input above the oscillation onset, ξ (mV-equivalent)")
    title(d, "d  The two terms of the slow BOLD power")
    h = [Line2D([], [], marker="v", color="none", mfc=BLUE, mec="white", mew=0.6, ms=6.5, label="polarization −0.5 mV"), Line2D([], [], marker="^", color="none", mfc=AMBER, mec="white", mew=0.6, ms=6.5, label="polarization +0.5 mV"),
         Line2D([], [], marker=".", color="none", mfc=SECOND, mec="none", ms=6, alpha=0.6, label="one starting state"), Line2D([], [], marker="o", color=INK, lw=1.0, mfc=INK, mec="white", ms=4.5, label="the twelve conditions in order of ξ (d)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.008), ncol=4, frameon=False, handletextpad=0.3, columnspacing=1.3)
    return fig


def fig3(fc, EX):
    plt.rcParams.update(CM.RC); FIG = (6.7, 5.15); fig = plt.figure(figsize=FIG); W, H = FIG; A = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H]); ep = EX["endpoints"]
    a = A(0.72, 3.2, 2.45, 1.6); b = A(4.1, 3.2, 1.75, 1.6); c = A(0.72, 0.9, 5.83, 1.42)
    for x in (a, b, c):
        base(x)
    a.axvspan(-1.42, -0.58, color=SHADE, lw=0, zorder=0); a.axhline(0.0, color=MUTED, lw=0.8, zorder=1)
    for st in STATES:
        f = fc[st]; x = SHIFT[st]; jit = np.linspace(-0.09, 0.09, f["per_key"].size); a.plot(x + jit, f["per_key"], ".", color=INK, ms=3.2, alpha=0.4, mew=0, zorder=2); a.plot([x, x], f["ci"], color=INK, lw=1.6, zorder=3, solid_capstyle="butt")
        a.plot([x], [f["mean"]], "s", color=INK, ms=5.2, mec="white", mew=0.6, zorder=4)
    a.set_xlim(-1.5, 2.5); a.set_xticks([-1, 0, 1, 2]); a.set_xticklabels(["−1\nlowered", "0\noriginal", "+1\nraised", "+2\nraised"]); a.set_ylim(-0.105, 0.008); a.set_yticks([-0.1, -0.075, -0.05, -0.025, 0]); a.set_yticklabels(["−0.1", "−0.075", "−0.05", "−0.025", "0"])
    a.set_ylabel("Mean difference of correlation"); a.set_xlabel("Change of the target's tonic input, s (mV-equivalent)"); title(a, "a  Mean over the 81 connections"); a.text(-1.0, -0.006, "new", ha="center", va="top", fontsize=7.5, color=SECOND)
    lo_ = arr(ep["fc_polarity_lowered"]["mean"]); or_ = arr(ep["fc_polarity_original"]["mean"]); m = arr(ep["fc_row_interaction"]["mean"]); ci = arr(ep["fc_row_interaction"]["ci95"]); out = (ci[0] > 0) | (ci[1] < 0)
    lim = (-0.2, 0.09); b.plot(lim, lim, color=MUTED, lw=0.8, zorder=1); b.axhline(0, color=GRID, lw=0.6, zorder=0); b.axvline(0, color=GRID, lw=0.6, zorder=0)
    b.plot(or_[~out], lo_[~out], "o", color=MUTED, ms=3.0, mec="white", mew=0.3, zorder=3); b.plot(or_[out], lo_[out], "o", color=INK, ms=3.0, mec="white", mew=0.3, zorder=4)
    b.set_xlim(*lim); b.set_ylim(*lim); b.set_xticks([-0.2, -0.1, 0]); b.set_yticks([-0.2, -0.1, 0]); b.set_xticklabels(["−0.2", "−0.1", "0"]); b.set_yticklabels(["−0.2", "−0.1", "0"]); b.set_aspect("equal")
    b.set_xlabel("Difference at the original input (s = 0)"); b.set_ylabel("Difference at the lowered input (s = −1)"); title(b, "b  Connection by connection")
    o = np.argsort(m); x = np.arange(m.size); c.axhline(0, color=MUTED, lw=0.8, zorder=1)
    for k, i in enumerate(o):
        col = INK if out[i] else MUTED; c.plot([k, k], [ci[0][i], ci[1][i]], color=col, lw=1.0, zorder=2); c.plot([k], [m[i]], "o", color=col, ms=2.6, mec="white", mew=0.3, zorder=3)
    c.set_xlim(-1.5, m.size + 0.5); c.set_xticks([0, 20, 40, 60, 80]); c.set_xticklabels(["1", "21", "41", "61", "81"]); c.set_xlabel("The 81 connections of the target, ordered by the contrast"); c.set_ylabel("Lowered minus original")
    c.set_ylim(-0.24, 0.24); c.set_yticks([-0.2, -0.1, 0, 0.1, 0.2]); c.set_yticklabels(["−0.2", "−0.1", "0", "0.1", "0.2"]); title(c, "c  Declared contrast of every connection, with its pointwise 95% interval")
    h = [Line2D([], [], marker="s", color="none", mfc=INK, mec="white", ms=5.6, label="mean, 95% interval (a)"), Line2D([], [], marker=".", color="none", mfc=SECOND, mec="none", ms=6, alpha=0.6, label="one starting state (a)"),
         Line2D([], [], marker="o", color="none", mfc=INK, mec="white", ms=4.5, label="interval excludes zero (b, c)"), Line2D([], [], marker="o", color="none", mfc=MUTED, mec="white", ms=4.5, label="other connections (b, c)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.004), ncol=4, frameon=False, handletextpad=0.3, columnspacing=1.2)
    return fig, dict(edges=int(m.size), excluding_zero=int(out.sum()), negative=int((ci[1] < 0).sum()), positive=int((ci[0] > 0).sum()), below_identity=int(np.sum(lo_ < or_)))


def main():
    cells, fc, EX, facts = ST.load(); comp, comp_facts = ST.components(cells); xf = extra(cells); rows, I, E, sw = sweep_data(); width = sw["upper_edge_mv"]; stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z"); checks = {}
    f3, fcx = fig3(fc, EX); figs = dict(paper_fig1_cycle=fig1(cells, comp, rows, I, E, width), paper_fig2_response=fig2(cells, comp), paper_fig3_fc=f3)
    if os.path.isdir(CM.FIGCHECK):
        sys.path.insert(0, CM.FIGCHECK); import overlap
        for k, fig in figs.items():
            checks[k] = [str(x) for x in overlap.check(fig, placed_frac=CM.PLACED, name=k, min_pt=6.0, textwidth_in=CM.TEXTWIDTH_IN, check_clipping=True, quiet=True)]
    for k, fig in figs.items():
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(HERE, f"{k}.{ext}"), dpi=200)
        plt.close(fig)
    # ---- numbers of the titles and captions
    pos = {k: float(np.mean(c["position"])) for k, c in cells.items()}; sdm = {k: float(np.mean(c["rate_sd"])) for k, c in cells.items()}; ratep = {k: gm(c["ratio"]["rate"]) for k, c in cells.items()}
    top = max(rows, key=lambda r: r["sd"]); kmax = max(ratep, key=ratep.get); rr = lambda st, a: (float(np.exp(cells[(st, a)]["L"]["mean"])), float(np.exp(cells[(st, a)]["L"]["ci"][0])), float(np.exp(cells[(st, a)]["L"]["ci"][1])))
    iv = lambda t, d=2: f"{n_(t[0], d)} (95\\% interval {n_(t[1], d)} to {n_(t[2], d)})"; rg = lambda v, d=2: n_(min(v), d) if n_(min(v), d) == n_(max(v), d) else f"{n_(min(v), d)} to {n_(max(v), d)}"; lev = lambda key: [r[key] for r in rows]
    at = lambda v, key: [r[key] for r in rows if r["v"] == v and np.isfinite(r[key])]; fratio = lambda st, a: gm(cells[(st, a)]["fast"] / cells[(st, "native")]["fast"]); mratio = lambda st, a: gm(cells[(st, a)]["mean_rate"] / cells[(st, "native")]["mean_rate"])
    inc = comp_facts["incoming_level_over_cells"]; loc = {k: c["level"]["local"] for k, c in comp.items()}; ep = EX["endpoints"]; e3 = lambda k: (ep[k]["mean"], ep[k]["ci95"][0], ep[k]["ci95"][1]); fcv = lambda st: (fc[st]["mean"], fc[st]["ci"][0], fc[st]["ci"][1])
    by = (f"Klaus, {stamp}, candidate figure for K and Kaiti. Saved results only, no simulation. Generator paper\\_figures.py. The records at the lowered tonic input (releases {facts['releases']['base']}, {facts['releases']['arm']}) and of the tonic sweep "
          "were released on K's instruction and are not yet reviewed by Kaiti.")
    common = ("The model is the accepted noise-free network of 82 parcels; the target is parcel 25, left rostral middle frontal cortex. The tonic input of the target, the steady background input of its pyramidal "
              f"population, is changed for the whole record by $s$ mV-equivalent, where one mV-equivalent is {xf['g_per_mv']:.2f} inputs per second, the change of input that polarizes the pyramidal membrane by 1~mV: $s=0$ is the original model, "
              "$s=-1$ a lowered input, and $s=+1$ and $+2$ raised inputs. A steady polarization of −0.5 or +0.5~mV of the pyramidal membrane potential is switched on between 400 and 600~s. ")
    left = max(pos[k] for k in ratep if ratep[k] < 0.1); right = min(min(at(v, "d")) for v in sw["levels"] if min(at(v, "d")) > pos[kmax] and max(at(v, "rate_ratio")) < 0.1)
    t1 = (f"Across its gamma cycle the fast fluctuation of the target is an inverted U; its slow power is largest when its input is {n_(pos[kmax], 1)} mV-equivalent above the onset of its own oscillation, and below a tenth of the original value at {n_(left, 1)} and at {n_(right, 1)}")
    c1 = ("\\textbf{Figure 1. The target across its gamma cycle.} " + common + "The horizontal axis $\\xi$ is the total steady input of the target in mV-equivalent, counted from the input at which the parcel alone, uncoupled, starts to oscillate: "
          f"its tonic input, plus the mean input it receives from the network, plus the polarization. The parcel alone oscillates for $\\xi$ between 0 and {width:.1f}, the two vertical lines; the original model without polarization sits at $\\xi$ = {n_(pos[('T0', 'native')], 2)}. "
          f"The black line is the parcel alone at constant input. Gray circles and squares are the tonic sweep, in which only the tonic input is changed, to ten levels from $s=-5$ to $s=+95$ (two starting states; filled and open are the windows "
          "1000–2000~s and 2000–3000~s; each marker is one window, drawn side by side in the left column and at its $\\xi$ in the right column). Gray diamonds are the accepted control at the upper end of the cycle. Colored markers are the four tonic inputs "
          "$s=-1,0,+1,+2$, each without polarization (black) and with −0.5~mV (blue) or +0.5~mV (orange): means over eight starting states and ten 1000-s windows. The right column enlarges the shaded strip of the left. "
          f"\\textbf{{a, b}}, standard deviation of the firing rate about its window mean, the total fluctuation at all frequencies. In the sweep it is {rg(at(-5.0, 'sd'), 3)} per second at the lowest level, "
          f"largest at $\\xi$ = {n_(top['d'], 1)} ({n_(top['sd'], 2)}), and {rg(at(95.0, 'sd'), 2)} at the highest level. \\textbf{{c, d}}, fluctuation power of the firing rate in 0.01–0.1~Hz divided by that of the original model without polarization. "
          f"Among the twelve conditions it is largest at $\\xi$ = {n_(pos[kmax], 1)} ({n_(ratep[kmax], 2)}) and falls to {n_(min(ratep.values()), 2)} at the lowest; in the sweep it is {rg(at(-2.0, 'rate_ratio'), 2)} at $\\xi$ = {n_(at(-2.0, 'd')[0], 1)} and "
          f"{rg(at(5.0, 'rate_ratio'), 2)} at $\\xi$ = {n_(at(5.0, 'd')[0], 1)}. \\textbf{{e, f}}, the same for the BOLD signal under the normalization of the original model, so that the ratio is that of the slow power of the drive of the BOLD model. "
          f"The band in f is the slow power of the input from the network alone, {n_(inc[0], 2)} to {n_(inc[1], 2)} in the twelve conditions. "
          "The sweep is exploratory: two starting states, single windows, nothing pooled and no interval. The values of $s$ and $\\xi$ are coordinates of model states, not stimulation doses.")
    t2 = (f"The polarization's effect on slow BOLD power changes sign between tonic inputs while its effects on the mean rate and the fast power keep theirs; at the lowered input −0.5 mV lowers the slow power by {ST.pct(rr('Tm1', 'neg050')[0])}\\%")
    c2 = ("\\textbf{Figure 2. Response of the target to a polarization at four tonic inputs.} " + common + "The four tonic inputs are $s=-1$ (lowered; shaded, new), $s=0$ (original), and $s=+1$ and $+2$ (raised); each condition holds eight records "
          "of 11,000~s from the same eight starting states, scored in ten 1000-s windows. Blue is the polarization −0.5~mV and orange +0.5~mV; small dots are the starting states and large markers their geometric mean. Every ratio is taken against the record "
          "without polarization at the same tonic input and starting state. "
          f"\\textbf{{a}}, mean firing rate: from {n_(min(mratio(s, 'neg050') for s in STATES), 3)} to {n_(max(mratio(s, 'neg050') for s in STATES), 3)} for −0.5~mV and from {n_(min(mratio(s, 'pol050') for s in STATES), 3)} to {n_(max(mratio(s, 'pol050') for s in STATES), 3)} for +0.5~mV. "
          f"\\textbf{{b}}, rate power in 25–60~Hz (mean of the ten windows): from {n_(min(fratio(s, 'neg050') for s in STATES), 2)} to {n_(max(fratio(s, 'neg050') for s in STATES), 2)} for −0.5~mV and from {n_(min(fratio(s, 'pol050') for s in STATES), 2)} to "
          f"{n_(max(fratio(s, 'pol050') for s in STATES), 2)} for +0.5~mV. \\textbf{{c}}, the declared quantity, BOLD fluctuation power in 0.01–0.1~Hz under the normalization of the record without polarization, with 95\\% percentile intervals over "
          f"{facts['resamples']:,} resamples of the starting states: " + "; ".join(f"at $s$ = {LAB[s]}, {iv(rr(s, 'neg050'))} and {iv(rr(s, 'pol050'))}" for s in STATES) + ". "
          f"The declared contrast between $s=-1$ and $s=0$ for the polarization −0.5~mV, a difference of natural logarithms, is {iv(e3('power_interaction'), 3)}. "
          "\\textbf{d}, the slow BOLD power of the twelve conditions split into the power of the target's own term (the BOLD model applied to 270 times its filtered firing rate plus its tonic input), the power of the input from the other parcels, "
          "and their cross term, which is not drawn; all in units of the drive, relative to the total of the original model without polarization. The horizontal axis $\\xi$ is the total steady input of the target above the onset of the oscillation of the parcel alone, "
          "as in Figure 1 (geometric means over starting states; lines join the conditions in order of $\\xi$). "
          f"The input from the network stays between {n_(inc[0], 2)} and {n_(inc[1], 2)}; the own term runs from {n_(min(loc.values()), 2)} to {n_(max(loc.values()), 2)}, largest at $\\xi$ = {n_(pos[max(loc, key=loc.get)], 1)}. "
          "Panels a, b and d are descriptive and no declared endpoint.")
    t3 = (f"The polarization changes the target's FC more at the lowered tonic input: {n_(fcv('Tm1')[0], 3)} against {n_(fcv('T0')[0], 3)} in the mean over 81 connections")
    c3 = ("\\textbf{Figure 3. Functional connectivity of the target.} " + common + "For every starting state, the BOLD correlation of the target with each of the 81 other parcels is taken from the mean of the ten window covariances, and the record with the polarization −0.5~mV "
          "is subtracted from the record with +0.5~mV. \\textbf{a}, mean of that difference over the 81 connections at the four tonic inputs: squares are means over the eight starting states with 95\\% percentile intervals, dots the starting states. "
          "It is " + "; ".join(f"{iv(fcv(s), 3)} at $s$ = {LAB[s]}" for s in STATES) + f". The declared contrast between $s=-1$ and $s=0$ is {iv(e3('fc_row_mean_interaction'), 3)}. "
          f"\\textbf{{b}}, the difference of every connection at the lowered input, $s=-1$, against the same connection at the original input, $s=0$ (means over starting states); the gray line is equality, and {fcx['below_identity']} of the {fcx['edges']} connections lie below it. "
          f"\\textbf{{c}}, the declared contrast of every connection ($s=-1$ minus $s=0$), ordered, with its pointwise 95\\% interval; {fcx['excluding_zero']} of the {fcx['edges']} intervals exclude zero ({fcx['negative']} negative, {fcx['positive']} positive, black). "
          "The intervals are pointwise, without a familywise claim, and describe eight starting states of a noise-free model.")
    pages = [(t1, c1, "paper_fig1_cycle.pdf"), (t2, c2, "paper_fig2_response.pdf"), (t3, c3, "paper_fig3_fc.pdf")]
    with open(os.path.join(HERE, "paper_figures.tex"), "w") as f:
        f.write("% generated by paper_figures.py; do not edit\n\\documentclass[10pt]{article}\n\\usepackage[a4paper,left=15mm,right=15mm,top=12mm,bottom=12mm]{geometry}\n\\usepackage{fontspec}\n\\usepackage{amsmath}\n\\usepackage{graphicx}\n"
                "\\setlength{\\parindent}{0pt}\\setlength{\\parskip}{3pt}\n\\pagestyle{empty}\n\\begin{document}\n")
        for i, (t, c, pdf) in enumerate(pages):
            f.write(("\\newpage\n" if i else "") + "{\\large\\bfseries " + t.replace("−", "$-$") + "}\\\\[2pt]\n{\\small " + by + "}\n\n\\begin{center}\n\\includegraphics[width=170mm]{" + pdf + "}\n\\end{center}\n\\vspace{-6pt}\n{\\footnotesize " + c.replace("−", "$-$") + "\\par}\n")
        f.write("\\end{document}\n")
    S = dict(generated=stamp, script_sha256=sha(os.path.abspath(__file__)), state_page_script_sha256=sha(os.path.join(ROOT, "notes", "2026-12-02_klaus_low_tonic_results", "state_page.py")), sources=facts, sweep=sw, positions_and_fast_power=xf, components=comp_facts,
             figcheck=checks, titles=[t.replace("\\%", "%") for t in (t1, t2, t3)], fc_edges=fcx, cells=[dict(state=st, arm=a, position_mv=pos[(st, a)], rate_sd_per_s=sdm[(st, a)], slow_rate_power_to_unshifted=ratep[(st, a)],
             mean_rate_ratio=(mratio(st, a) if a != "native" else None), fast_power_ratio=(fratio(st, a) if a != "native" else None), slow_bold_ratio=(rr(st, a) if a != "native" else None), own_term=comp[(st, a)]["level"]["local"],
             network_input=comp[(st, a)]["level"]["incoming"], total=comp[(st, a)]["level"]["total"]) for st in STATES for a in ARMS])
    json.dump(S, open(os.path.join(HERE, "paper_figures.json"), "w"), indent=1)
    md = ["# Three candidate figures carry the polarization results: the gamma cycle of the target, the response at four tonic inputs, and the FC of the target", "",
          f"Klaus, {stamp}, for K and Kaiti. Generated by `paper_figures.py`; the pages are `paper_figures.pdf` (one figure with its caption per page), the figures alone `paper_fig1_cycle.pdf`, `paper_fig2_response.pdf` and `paper_fig3_fc.pdf`, "
          "and the numbers of the titles and captions `paper_figures.json`. These are proposals in a notes folder. The manuscript, its figures and its text are Kaiti's, and nothing here writes into them. The records at the lowered tonic input "
          f"(releases {facts['releases']['base']} and {facts['releases']['arm']}) and of the tonic sweep were released on K's instruction and are not yet reviewed by Kaiti; her review decides whether they may enter the paper.", "",
          "## What each figure carries", "",
          "| Figure | Result | Sources | Relation to draft 0.5.0-draft1 |", "|---|---|---|---|",
          f"| 1, the gamma cycle | The SD of the target's firing rate against its position above the lower edge of its own gamma cycle, over the whole cycle and near the lower edge; the slow power of the rate and of the BOLD signal against the same position | tonic sweep "
          f"({sw['windows']} windows), the parcel alone, the control at the upper edge, the four tonic inputs of the confirmation | new; extends the supplement's subsection on the local cycle |",
          "| 2, the response to the field | Ratios with field to without for the mean rate, the rate power in 25–60 Hz and the slow BOLD power at the tonic shifts −1, 0, +1 and +2 mV-equivalent; the split of the slow BOLD power into the target's own term and the input from the network | "
          "the reports of the completed study and of the extension, the archived components | panels a to c are Figure 7 with the shift −1 added; panel d is new |",
          "| 3, FC of the target | The difference of the target's BOLD correlations between +0.5 and −0.5 mV: its mean over 81 edges at the four tonic shifts, edge by edge at the shifts −1 and 0, and the declared contrast of every edge with its interval | the same two reports | "
          "panel a extends the supplement's FC figure to the shift −1; panels b and c are new |", "",
          "## Declared and descriptive", "",
          "Declared endpoints, taken from the reports with their intervals: the slow BOLD power ratios of Figure 2c and their contrast, and the FC quantities of Figure 3. Descriptive, chosen after seeing the data and without intervals: Figure 1, and panels a, b and d of Figure 2. "
          "The sweep is exploratory (two starting states, single windows, nothing pooled).", "",
          "## Left for the supplement, from earlier notes", "",
          "- The sweep's two pages with the frequency of the largest spectral peak, the rate and input spectra and both BOLD normalizations: `notes/2026-12-01_klaus_gamma_sweep/production_pages/`.",
          "- The table of the twelve cells, the agreement of tonic shift and polarization at a shared total, and the check that BOLD power is the slow power of the drive over the squared mean drive: `notes/2026-12-02_klaus_low_tonic_results/README.md`.",
          "- The duration and half-record diagnostics and the anatomical map of the FC row of the completed study: `notes/2026-11-30_klaus_confirmation_figures/`.", "",
          f"The figure check lists {sum(len(v) for v in checks.values())} findings; each page was also read as rendered.", ""]
    open(os.path.join(HERE, "README.md"), "w").write("\n".join(md))
    print(json.dumps(dict(titles=S["titles"], figcheck=checks, cross=xf["largest_difference_archive_against_report_at_the_original_input"], fc=fcx, positions={f"{st} {a}": round(pos[(st, a)], 3) for st in STATES for a in ARMS}), indent=1))


if __name__ == "__main__":
    main()
