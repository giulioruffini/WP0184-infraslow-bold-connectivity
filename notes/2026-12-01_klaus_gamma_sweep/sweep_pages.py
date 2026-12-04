#!/usr/bin/env python3
"""The two captioned pages of the tonic sweep: the main page (mean firing rate, total rate SD, assessed spectral-peak frequency and slow
powers of the target against its achieved position d) and the companion page (rate and incoming-input spectra of the target across
levels; BOLD fluctuation power under both normalizations as ratios to native). No simulation: a report of r1_tdcssweep_report.py and
the spectral files it names.

    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_gamma_sweep/sweep_pages.py [--report REPORT.json] [--out FOLDER] [--kind production|fixture]
    cd FOLDER && xelatex -interaction=nonstopmode sweep_main_page.tex && xelatex -interaction=nonstopmode sweep_companion_page.tex

Default: the production report sweep/analysis_report.json and this folder. With --kind fixture the pages are headed as fixture pages:
300-s implementation records whose windows begin 100 s after the change of tonic input, which test the generator and are no result.

Every marker is one window of one record; nothing is averaged and no curve is fitted or drawn through the network points. The palette,
the page template and the figure check are those of notes/2026-12-01_klaus_gamma_cycle_map/cycle_map.py, which is imported. The isolated
reference (cycle_map_isolated.csv) is drawn only for the quantities it shares with the network record: mean rate, rate SD and line
frequency. The accepted edge records (cycle_map_network.csv) are drawn with their own symbols and their own coordinate definitions.
"""
import argparse, csv, hashlib, importlib.util, json, os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); MAP = os.path.join(ROOT, "notes", "2026-12-01_klaus_gamma_cycle_map")
spec_ = importlib.util.spec_from_file_location("cycle_map", os.path.join(MAP, "cycle_map.py")); CM = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(CM)
BLUE, INK, SECOND, MUTED, GRID, SHADE = CM.BLUE, CM.INK, CM.SECOND, CM.MUTED, CM.GRID, CM.SHADE; AMBER = "#c8641e"; TARGET = 25; ICS = (1402, 1401); MARK = {1402: "o", 1401: "s"}
STEP = 4.0; FLOOR = 5.0   # companion page: decades between the traces of two successive levels; decades below its own largest value at which a trace is cut
n_ = lambda v, d=2: f"{v:.{d}f}".replace("-", "−"); rng_ = lambda vs, d=2: n_(min(vs), d) if n_(min(vs), d) == n_(max(vs), d) else f"{n_(min(vs), d)} to {n_(max(vs), d)}"


def load(report_path):
    R = json.load(open(report_path)); rows = []; spec = {}
    for r in R["records"]:
        f_ = R["admission"]["spectral_exports"][r["id"]]["file"]; f_ = f_ if os.path.isabs(f_) else os.path.join(ROOT, f_)
        with np.load(f_, allow_pickle=False) as z:
            spec[(r["v_mv"], r["ic"])] = dict(f=z["f"], rate=z["psd_r"][:, TARGET], incoming=z["psd_C"][:, TARGET])
        for w in range(2):
            g = r["spectra"]["windows"][w]["rate_gamma"]; s = r["slow_powers"]["rows"][w]
            rows.append(dict(v=r["v_mv"], ic=r["ic"], w=w + 1, d=r["position"]["rows"][w]["d_mv"], mean=r["all_parcels"][w]["target"]["mean_rate"], sd=r["all_parcels"][w]["target"]["rate_rms"], f=(g["f_hz"] if g["assessed"] else None),
                             rate_pow=s["rate_iso"]["power"], bold_fixed=s["bold_fixed_iso"]["power"], bold_own=s["bold_own_iso"]["power"], bold_fixed_ratio=s["bold_fixed_iso"]["ratio_to_native"], bold_own_ratio=s["bold_own_iso"]["ratio_to_native"],
                             rate_ratio=s["rate_iso"]["ratio_to_native"]))
    iso = list(csv.DictReader(open(os.path.join(MAP, "cycle_map_isolated.csv")))); edge = list(csv.DictReader(open(os.path.join(MAP, "cycle_map_network.csv")))); fl = lambda x: float(x) if x not in ("", None) else np.nan
    I = dict(x=np.array([fl(r["position_mv_above_switch_on"]) for r in iso]), sd=np.array([fl(r["rate_rms_per_s"]) for r in iso]), f=np.array([fl(r["line_hz"]) for r in iso]), mean=np.array([fl(r["mean_rate_per_s"]) for r in iso]))
    E = [dict(exp=r["experiment"], x=fl(r["position_mv"]), sd=fl(r["rate_rms_per_s"]), f=fl(r["line_hz"]), mean=fl(r["mean_rate_per_s"]), position=r["position"]) for r in edge]
    return R, rows, spec, I, E


SPREAD = {(1402, 1): -1.8, (1402, 2): -0.6, (1401, 1): 0.6, (1401, 2): 1.8}   # horizontal offset of a marker, mV-equivalent: the four windows of one level lie within a few hundredths of one another and would hide each other


def pts(ax, rows, key, color=BLUE, scale=1.0):
    """One marker per window: circle for initial condition 1402 and square for 1401; filled for window 1 and open for window 2. The
    four markers of a level are drawn side by side, each displaced by its entry of SPREAD; the exact positions are in the table."""
    for r in rows:
        if r[key] is not None and np.isfinite(r[key]):
            ax.plot([r["d"] + SPREAD[(r["ic"], r["w"])]], [r[key] * scale], MARK[r["ic"]], color=color, mfc=(color if r["w"] == 1 else "white"), mec=color, mew=0.8, ms=3.4, zorder=5, clip_on=False)


def decades(ax, vals):
    """Logarithmic axis whose limits and ticks are the whole decades that enclose the values drawn."""
    v = [x for x in vals if x is not None and np.isfinite(x) and x > 0]
    if v:
        lo, hi = int(np.floor(np.log10(min(v)) - 0.15)), int(np.ceil(np.log10(max(v)) + 0.15)); st = max(1, int(np.ceil((hi - lo) / 5))); ax.set_ylim(10.0 ** lo, 10.0 ** hi); ax.set_yticks([10.0 ** k for k in range(lo, hi + 1, st)])
    ax.minorticks_off()


def edges(ax, E, key):
    for exp, mk in (("dose series", "^"), ("closing-edge control", "D")):
        xs = [(e["x"], e[key]) for e in E if e["exp"] == exp and np.isfinite(e[key])]
        if xs:
            ax.plot([a for a, _ in xs], [b for _, b in xs], mk, color=MUTED, mfc=MUTED, mec="white", mew=0.3, ms=3.2, zorder=3)


def main_figure(rows, I, E, width):
    plt.rcParams.update(CM.RC); FIG = (6.7, 5.55); fig = plt.figure(figsize=FIG); W, H = FIG; A = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    a = A(0.62, 3.2, 2.55, 1.65); b = A(3.98, 3.2, 2.55, 1.65); c = A(0.62, 0.55, 2.55, 1.95); d1 = A(3.98, 1.62, 2.55, 0.88); d2 = A(3.98, 0.55, 2.55, 0.88); lo = min(-9.0, min(r["d"] for r in rows) - 4); hi = max(width + 5, max(r["d"] for r in rows) + 4)
    xt = [x for x in (0, 20, 40, 60, 80, 100) if lo < x < hi]
    for ax, key, lab, ttl in ((a, "mean", "Mean firing rate (s$^{-1}$)", "a  Mean firing rate"), (b, "sd", "SD of the firing rate (s$^{-1}$)", "b  Total rate fluctuation"), (c, "f", "Frequency of the largest peak (Hz)", "c  Spectral peak in 25–90 Hz")):
        ax.axvline(0, color=GRID, lw=0.9, zorder=0); ax.axvline(width, color=GRID, lw=0.9, zorder=0); ax.plot(I["x"], I[key], color=INK, lw=1.2, zorder=2); edges(ax, E, key); pts(ax, rows, key)
        ax.set_xlim(lo, hi); ax.set_xticks(xt); ax.set_ylabel(lab); ax.set_title(ttl, loc="left", fontweight="bold", color=INK, pad=5); ax.tick_params(length=3, color=SECOND)
    a.set_ylim(0, 5.0); a.set_yticks([0, 1, 2, 3, 4, 5]); b.set_ylim(0, 2.4); b.set_yticks([0, 0.5, 1.0, 1.5, 2.0]); c.set_ylim(25, 90); c.set_yticks([30, 40, 50, 60, 70, 80, 90])
    for ax in (d1, d2):
        ax.axvline(0, color=GRID, lw=0.9, zorder=0); ax.axvline(width, color=GRID, lw=0.9, zorder=0); ax.set_xlim(lo, hi); ax.set_xticks(xt); ax.set_yscale("log"); ax.tick_params(length=3, color=SECOND); ax.tick_params(which="minor", length=0)
    pts(d1, rows, "rate_pow"); pts(d2, rows, "bold_fixed"); pts(d2, rows, "bold_own", color=AMBER); d1.tick_params(labelbottom=False); d1.set_ylabel("Rate power (s$^{-2}$)"); d2.set_ylabel("BOLD power")
    decades(d1, [r["rate_pow"] for r in rows]); decades(d2, [r[k] for r in rows for k in ("bold_fixed", "bold_own")])
    d1.set_title("d  Slow power, 0.01–0.1 Hz", loc="left", fontweight="bold", color=INK, pad=5)
    for ax in (c, d2):
        ax.set_xlabel("Achieved position d (mV-equivalent)")
    h = [Line2D([], [], color=INK, lw=1.2, label="parcel alone, constant input"), Line2D([], [], marker="o", color="none", mfc=BLUE, mec=BLUE, ms=4.5, label="sweep, start 1402, window 1"), Line2D([], [], marker="o", color="none", mfc="white", mec=BLUE, ms=4.5, label="start 1402, window 2"),
         Line2D([], [], marker="s", color="none", mfc=BLUE, mec=BLUE, ms=4.5, label="start 1401, window 1"), Line2D([], [], marker="s", color="none", mfc="white", mec=BLUE, ms=4.5, label="start 1401, window 2"),
         Line2D([], [], marker="^", color="none", mfc=MUTED, mec="white", ms=4.5, label="dose series (nominal position)"), Line2D([], [], marker="D", color="none", mfc=MUTED, mec="white", ms=4.2, label="closing-edge control"),
         Line2D([], [], marker="o", color="none", mfc=AMBER, mec=AMBER, ms=4.5, label="BOLD, own normalization (panel d)")]
    fig.legend(handles=h, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.2, handletextpad=0.4, fontsize=7.2, borderaxespad=0.2)
    return fig


def companion_figure(rows, spec, width):
    plt.rcParams.update(CM.RC); FIG = (6.7, 7.2); fig = plt.figure(figsize=FIG); W, H = FIG; A = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H]); levels = sorted({k[0] for k in spec}); step = STEP; floor = FLOOR
    cm_ = plt.get_cmap("viridis"); col = {v: cm_(0.05 + 0.85 * i / max(len(levels) - 1, 1)) for i, v in enumerate(levels)}
    for j, (sig, lab) in enumerate((("rate", "Rate spectrum"), ("incoming", "Incoming-input spectrum"))):
        for i, ic in enumerate(ICS):
            ax = A(0.62 + 3.3 * i, 4.72 - 2.33 * j, 2.72, 1.85)
            for k, v in enumerate(levels):
                S = spec.get((v, ic))
                if S is None:
                    continue
                for w, ls in ((0, "-"), (1, (0, (1.5, 1.2)))):
                    y = np.log10(np.maximum(S[sig][w], 1e-300)); y = np.maximum(y - np.max(y), -floor); ax.plot(S["f"], y + step * k, color=col[v], lw=0.8, ls=ls, zorder=3)
            ax.set_xlim(10, 130); ax.set_xticks([20, 40, 60, 80, 100, 120]); ax.tick_params(length=3, color=SECOND); ax.axvspan(25, 90, color=SHADE, lw=0, zorder=0); ax.set_yticks([]); ax.set_ylim(-floor - 0.3, step * (len(levels) - 1) + 0.4)
            ax.set_title(f"{'ab'[j] if i == 0 else 'cd'[j]}  {lab}, start {ic}", loc="left", fontweight="bold", color=INK, pad=5)
            if j == 1:
                ax.set_xlabel("Frequency (Hz)")
            if i == 0:
                ax.set_ylabel("log$_{10}$ density, shifted by level")
    e = A(0.62, 0.52, 5.9, 0.95); e.axhline(1.0, color=GRID, lw=0.9, zorder=0); e.axvline(0, color=GRID, lw=0.9, zorder=0); e.axvline(width, color=GRID, lw=0.9, zorder=0)
    pts(e, rows, "bold_fixed_ratio"); pts(e, rows, "bold_own_ratio", color=AMBER); e.set_yscale("log"); lo = min(-9.0, min(r["d"] for r in rows) - 4); hi = max(width + 5, max(r["d"] for r in rows) + 4); e.set_xlim(lo, hi)
    e.set_xticks([x for x in (0, 20, 40, 60, 80, 100) if lo < x < hi]); e.tick_params(length=3, color=SECOND); decades(e, [r[k] for r in rows for k in ("bold_fixed_ratio", "bold_own_ratio")] + [1.0])
    e.set_xlabel("Achieved position d (mV-equivalent)"); e.set_ylabel("BOLD power / native"); e.set_title("e  BOLD fluctuation power in 0.01–0.1 Hz, ratio to native", loc="left", fontweight="bold", color=INK, pad=5)
    h = [Line2D([], [], color=col[v], lw=1.6, label=("v = 0" if v == 0 else f"v = {v:+g}".replace("-", "−"))) for v in levels] + [Line2D([], [], color=INK, lw=0.8, label="window 1"), Line2D([], [], color=INK, lw=0.8, ls=(0, (1.5, 1.2)), label="window 2"),
         Line2D([], [], marker="o", color="none", mfc=BLUE, mec=BLUE, ms=4.5, label="fixed normalization (e)"), Line2D([], [], marker="o", color="none", mfc=AMBER, mec=AMBER, ms=4.5, label="own normalization (e)")]
    fig.legend(handles=h, loc="upper center", ncol=min(7, int(np.ceil(len(h) / 2))), frameon=False, bbox_to_anchor=(0.5, 1.0), columnspacing=1.0, handletextpad=0.4, handlelength=1.4, fontsize=7.0, borderaxespad=0.2)
    return fig


def page(path, title, by, cap, pdf):
    with open(path, "w") as f:
        f.write("% generated by sweep_pages.py; do not edit\n\\documentclass[10pt]{article}\n\\usepackage[a4paper,left=15mm,right=15mm,top=12mm,bottom=12mm]{geometry}\n\\usepackage{fontspec}\n\\usepackage{amsmath}\n\\usepackage{graphicx}\n"
                "\\setlength{\\parindent}{0pt}\\setlength{\\parskip}{3pt}\n\\pagestyle{empty}\n\\begin{document}\n{\\large\\bfseries " + title.replace("−", "$-$") + "}\\\\[2pt]\n{\\small " + by + "}\n\n\\begin{center}\n\\includegraphics[width=170mm]{" + pdf + "}\n\\end{center}\n\\vspace{-6pt}\n{\\footnotesize "
                + cap.replace("−", "$-$") + "\\par}\n\\end{document}\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--report", default=os.path.join(HERE, "sweep", "analysis_report.json")); ap.add_argument("--out", default=HERE)
    ap.add_argument("--kind", choices=("production", "fixture"), default="production"); args = ap.parse_args(); os.makedirs(args.out, exist_ok=True); rp = os.path.abspath(args.report)
    R, rows, spec, I, E = load(args.report); width = R["tonic"]["upper_reference_mv"]; g = R["tonic"]["g_per_mv"]; stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z"); fix = args.kind == "fixture"; levels = sorted({r["v"] for r in rows}); checks = {}
    figs = dict(sweep_main=main_figure(rows, I, E, width), sweep_companion=companion_figure(rows, spec, width))
    if os.path.isdir(CM.FIGCHECK):
        sys.path.insert(0, CM.FIGCHECK); import overlap
        for k, fig in figs.items():
            checks[k] = dict(placed_frac=round(CM.PLACED, 3), textwidth_in=round(CM.TEXTWIDTH_IN, 2), min_pt=6.0, findings=[str(x) for x in overlap.check(fig, placed_frac=CM.PLACED, name=k, min_pt=6.0, textwidth_in=CM.TEXTWIDTH_IN, check_clipping=True, quiet=True)])
    for k, fig in figs.items():
        for ext in ("pdf", "png"):
            fig.savefig(os.path.join(args.out, f"{k}.{ext}"))
        plt.close(fig)
    with open(os.path.join(args.out, "sweep_windows.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    nass = sum(r["f"] is not None for r in rows); at = lambda v, key: [r[key] for r in rows if r["v"] == v and r[key] is not None]; what = ("Fixture pages: 300-s implementation records whose windows begin 100 s after the change of tonic input. They test this generator and are no result. " if fix else "")
    kind = "fixture records" if fix else "tonic sweep"; scope = ("Exploratory: two starting states and two windows each; every marker is one window, nothing is averaged, no interval is formed and no curve is fitted or drawn through the network points.")
    by = (f"Klaus, {stamp}, for K. {what}Saved results only, no simulation. Generator sweep\\_pages.py; values in sweep\\_windows.csv beside it; report SHA-256 {hashlib.sha256(open(args.report, 'rb').read()).hexdigest()[:16]}\\ldots")
    title1 = f"The target across its gamma cycle ({kind}): {len(levels)} tonic levels, {len(rows)} windows, positions {rng_([r['d'] for r in rows], 1)} mV-equivalent"
    cap1 = ("\\textbf{Figure. The target parcel in the network against its achieved position.} The target is parcel 25, left rostral middle frontal cortex. Its tonic input was set from the start of each record to its native value plus "
            f"$g\\,v$, with $v$ the prescribed coordinate and $g = {g:.2f}$ inputs per second for 1~mV of steady pyramidal polarization; no field was applied. The horizontal axis is the achieved position "
            "$d = (p_{\\mathrm{target}} + \\bar{C} - I_{H,\\mathrm{lower}})/g$: the tonic input plus the mean input $\\bar{C}$ that the target received from the network in that window, measured from the input at which the parcel alone starts to "
            f"oscillate and written in mV-equivalent. The parcel alone oscillates between the two gray lines, $d = 0$ and $d = {width:.1f}$. These are coordinates of model operating states, not stimulation doses, and $d$ does not locate a "
            "bifurcation of the coupled network. Blue markers are the sweep: circles for the starting state 1402 and squares for 1401, filled for the window 1000–2000~s and open for 2000–3000~s"
            + (" (100–200~s and 200–300~s in these fixture records)" if fix else "") + f". The four markers of one level lie within a few hundredths of a mV-equivalent of one another and are drawn side by side, displaced by up to {max(SPREAD.values()):g} "
            "mV-equivalent; their exact positions are in sweep\\_windows.csv. The black line is the parcel alone, uncoupled, at constant input, drawn only where it measures the same quantity. Gray triangles are the accepted dose "
            "series near the opening edge, whose position is nominal (fitted input plus field offset); gray diamonds are the accepted closing-edge control, whose position is computed from its measured mean input. "
            "\\textbf{a}, mean firing rate over the window. \\textbf{b}, standard deviation of the firing rate about its window mean: the total fluctuation of the rate at all frequencies, not the amplitude of one gamma line. "
            f"\\textbf{{c}}, frequency of the largest peak of the rate spectrum between 25 and 90~Hz (Welch, 8-s Hann segments), drawn only where it is assessed: a band power above the numerical zero level, a largest bin inside the band and a "
            f"peak at least 10 times the median density of the band; {nass} of {len(rows)} windows are assessed. The largest peak is not necessarily an autonomous rhythm or the fundamental frequency. "
            "\\textbf{d}, slow fluctuation power in 0.01–0.1~Hz after removal of the window mean, on logarithmic axes: above, of the firing rate, in s$^{-2}$; below, of the BOLD signal, which is dimensionless, under the fixed "
            "normalization (the mean drive of the matched record without tonic change; blue) and under the record's own mean drive (orange). The two differ because a change of tonic input changes the mean of the drive. " + scope)
    title2 = f"Spectra of the target across the tonic levels and both BOLD normalizations ({kind})"
    cap2 = ("\\textbf{Figure. Rate and incoming-input spectra of the target, and BOLD fluctuation power under both normalizations.} \\textbf{a}–\\textbf{d}, Welch power spectral density (8-s Hann segments, 0.125-Hz bins, 10–130~Hz) of the "
            "target's firing rate (a, c) and of the input it receives from the network (b, d), for the starting states 1402 (left) and 1401 (right). Each trace is one tonic level, identified by its prescribed coordinate $v$ in "
            f"mV-equivalent, from {n_(levels[0], 0)} at the bottom to {n_(levels[-1], 0)} at the top, with the colors of the legend. Each trace is the logarithm of the density relative to its own largest value, cut {FLOOR:g} decades below it, and "
            f"successive levels are shifted by {STEP:g} decades, so heights are comparable within a trace and not between traces. Solid lines are the first window and dotted lines the second. The shaded band, 25–90~Hz, is the band in which the largest peak is assessed; the stored densities keep further peaks and harmonics "
            "visible. \\textbf{e}, BOLD fluctuation power in 0.01–0.1~Hz divided by that of the matched record without tonic change, against the achieved position $d$ of the main page, under the fixed normalization of that record (blue) "
            "and under the record's own normalization (orange); circles and squares are the two starting states, filled and open the two windows; the horizontal gray line is a ratio of one. A ratio is drawn only where both powers are "
            "resolved. " + scope)
    page(os.path.join(args.out, "sweep_main_page.tex"), title1, by, cap1, "sweep_main.pdf"); page(os.path.join(args.out, "sweep_companion_page.tex"), title2, by, cap2, "sweep_companion.pdf")
    json.dump(dict(generated=stamp, kind=args.kind, script_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(), report=(os.path.relpath(rp, ROOT) if rp.startswith(ROOT + os.sep) else rp),
                   report_sha256=hashlib.sha256(open(args.report, "rb").read()).hexdigest(), levels_mv=levels, windows=len(rows), frequency_assessed=nass, upper_reference_mv=width, figcheck=checks, titles=[title1, title2],
                   mean_rate_by_level={f"{v:+g}": [min(at(v, "mean")), max(at(v, "mean"))] for v in levels}, rate_sd_by_level={f"{v:+g}": [min(at(v, "sd")), max(at(v, "sd"))] for v in levels},
                   frequency_by_level={f"{v:+g}": ([min(at(v, "f")), max(at(v, "f"))] if at(v, "f") else None) for v in levels}), open(os.path.join(args.out, "sweep_pages.json"), "w"), indent=1)
    print(json.dumps(dict(kind=args.kind, levels=levels, windows=len(rows), frequency_assessed=nass, figcheck={k: v["findings"] for k, v in checks.items()}), indent=1))


if __name__ == "__main__":
    main()
