#!/usr/bin/env python3
"""The gamma cycle of the target against its tonic input, with the places where the network has been simulated (Klaus, 1 December 2026,
on K's request for the full curve). No simulation: saved results only.

    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_gamma_cycle_map/cycle_map.py
    cd notes/2026-12-01_klaus_gamma_cycle_map && xelatex -interaction=nonstopmode cycle_map_page.tex

Reads, and records with their SHA-256 in sources.json:
    notes/2026-11-28_klaus_tdcs_closing/closing.json           the isolated parcel at 78 constant inputs: RMS of the rate about its mean, line
                                                               frequency, mean rate; the two Hopf inputs and the conversion of input to mV
    notes/2026-11-28_klaus_tdcsext_mechanism/mechanism_ext.json the exploratory dose series in the network: field offsets of -1 to +2.5 mV at the
                                                               fitted tonic level, two starting states, two 1000-s windows each
    notes/2026-11-28_klaus_tdcsup (figure_up.load)             the closing-edge control in the network: a high tonic state without field and with
                                                               -1 and +1 mV, two starting states, two 1000-s windows each
Position is the constant input of the target expressed in mV (input divided by the conversion gain), measured from the lower Hopf input of
the isolated parcel. For the dose series it is nominal: the fitted effective input plus the field offset. For the closing-edge control it
is the position that its own report computes from the mean incoming input measured in each window. Every network marker is one window;
nothing is averaged. Writes cycle_map.{pdf,png}, cycle_map_isolated.csv, cycle_map_network.csv, cycle_map_page.tex, sources.json and
figcheck.json beside this file.
"""
import csv, hashlib, importlib.util, json, os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CLOSING = "notes/2026-11-28_klaus_tdcs_closing/closing.json"; DOSE = "notes/2026-11-28_klaus_tdcsext_mechanism/mechanism_ext.json"; UP = "notes/2026-11-28_klaus_tdcsup/figure_up.py"
FIGCHECK = os.path.expanduser("~/.claude/skills/figcheck/scripts"); FIG = (6.7, 4.75); TEXTWIDTH_IN = 180.0 / 25.4; PLACED = 170.0 / 180.0
BLUE, INK, SECOND, MUTED, GRID, SHADE = "#2a78d6", "#0b0b0b", "#52514e", "#8a8983", "#dddcd6", "#f1f0ea"
RC = {"font.family": ["Helvetica Neue", "Arial", "DejaVu Sans"], "font.size": 8.5, "axes.titlesize": 8.8, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "axes.linewidth": 0.7,
      "xtick.major.width": 0.7, "ytick.major.width": 0.7, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "svg.fonttype": "none", "figure.dpi": 100, "savefig.dpi": 220}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load():
    C = json.load(open(os.path.join(ROOT, CLOSING))); I = C["isolated"]; g = C["input_shift_per_mv"]; h0, h1 = C["hopf_inputs_per_s"]; nat = C["native_effective_input_per_s"]; k = np.argsort(I["p"])
    iso = dict(x=(np.array(I["p"])[k] - h0) / g, rms=np.array(I["rms"], float)[k], f=np.array([np.nan if v is None else v for v in I["f_hz"]], float)[k], mean=np.array(I["mean"], float)[k])
    M = json.load(open(os.path.join(ROOT, DOSE))); fitted = (nat - h0) / g; net = []
    for r in M["rows"]:
        net.append(dict(experiment="dose series", start=r["ic"], window=r["window"], field_mv=r["u_mv"], position_mv=fitted + r["u_mv"], position="nominal: fitted effective input plus field offset", rate_rms_per_s=r["rate_rms"], line_hz=r["f_target"],
                        mean_rate_per_s=r["mean_rate"]))
    spec = importlib.util.spec_from_file_location("figure_up", os.path.join(ROOT, UP)); FU = importlib.util.module_from_spec(spec); spec.loader.exec_module(FU); D, _, pins = FU.load(); width = (h1 - h0) / g
    for ph in ("neg", "base", "pos"):
        for r in D[ph]["rows"]:
            net.append(dict(experiment="closing-edge control", start=r["ic"], window=r["w"] + 1, field_mv=r["u"], position_mv=width + r["x"], position="from the mean incoming input measured in the window", rate_rms_per_s=r["sd"],
                            line_hz=(r["up_f"] if r["rule"] else None), mean_rate_per_s=r["mean"]))
    src = {CLOSING: sha(os.path.join(ROOT, CLOSING)), DOSE: sha(os.path.join(ROOT, DOSE)), UP: sha(os.path.join(ROOT, UP)), **pins}
    return iso, net, dict(g=g, h0=h0, h1=h1, width=width, fitted=fitted, peak_x=float(iso["x"][int(np.nanargmax(iso["rms"]))]), peak_rms=float(np.nanmax(iso["rms"])), peak_f=float(iso["f"][int(np.nanargmax(iso["rms"]))])), src


def draw(iso, net, K):
    plt.rcParams.update(RC); fig = plt.figure(figsize=FIG); W, H = FIG; A = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    a = A(0.62, 2.72, 5.92, 1.52); b = A(0.62, 0.55, 1.62, 1.42); c = A(2.78, 0.55, 1.62, 1.42); d = A(4.92, 0.55, 1.62, 1.42)
    dose = [r for r in net if r["experiment"] == "dose series"]; up = [r for r in net if r["experiment"] == "closing-edge control"]; lo, hi = min(r["position_mv"] for r in dose), max(r["position_mv"] for r in dose); ulo, uhi = min(r["position_mv"] for r in up), max(r["position_mv"] for r in up)
    net_pts = lambda ax, rows, key: ax.plot([r["position_mv"] for r in rows if r[key] is not None], [r[key] for r in rows if r[key] is not None], "o", color=BLUE, ms=3.3, mec="white", mew=0.4, zorder=4, clip_on=False)
    # a: the whole cycle
    a.axvspan(lo, hi, color=SHADE, lw=0, zorder=0); a.axvspan(ulo, uhi, color=SHADE, lw=0, zorder=0); a.plot(iso["x"], iso["rms"], color=INK, lw=1.4, zorder=3); net_pts(a, dose + up, "rate_rms_per_s")
    a.set_xlim(-4, K["width"] + 4); a.set_ylim(0, 2.45); a.set_xticks([0, 20, 40, 60, 80, 100]); a.set_yticks([0, 1, 2]); a.tick_params(length=3, color=SECOND)
    a.set_ylabel("RMS of the firing rate (s$^{-1}$)"); a.set_xlabel("Tonic input of the target, in mV above the point where its gamma switches on", labelpad=2)
    a.annotate("field experiments\n(dose series, confirmation)", (hi, 0.50), xytext=(11, 0.78), fontsize=7.4, color=INK, ha="left", va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=2))
    a.annotate("closing-edge\ncontrol", (ulo, 0.36), xytext=(K["width"] - 11, 0.78), fontsize=7.4, color=INK, ha="right", va="center", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=2))
    a.text(K["peak_x"], K["peak_rms"] + 0.07, f"largest sampled amplitude, {K['peak_f']:.0f} Hz", ha="center", va="bottom", fontsize=7.4, color=INK)
    a.text(K["peak_x"], 1.25, "network not simulated\nbetween the two shaded ranges", ha="center", va="center", fontsize=7.4, color=SECOND, linespacing=1.05)
    a.set_title("a  Gamma amplitude over the whole cycle", loc="left", fontweight="bold", color=INK, pad=5)
    # b: opening end
    b.axvline(0, color=GRID, lw=0.9, zorder=0); m = (iso["x"] > -1.6) & (iso["x"] < 3.4); b.plot(iso["x"][m], iso["rms"][m], color=INK, lw=1.4, zorder=3); net_pts(b, dose, "rate_rms_per_s")
    b.set_xlim(-1.3, 3.1); b.set_ylim(0, 0.72); b.set_xticks([-1, 0, 1, 2, 3]); b.set_yticks([0, 0.3, 0.6]); b.tick_params(length=3, color=SECOND); b.set_ylabel("RMS of the firing rate (s$^{-1}$)"); b.set_title("b  Opening end", loc="left", fontweight="bold", color=INK, pad=5)
    # c: closing end
    c.axvline(K["width"], color=GRID, lw=0.9, zorder=0); m = (iso["x"] > K["width"] - 3.2) & (iso["x"] < K["width"] + 1.4); c.plot(iso["x"][m], iso["rms"][m], color=INK, lw=1.4, zorder=3); net_pts(c, up, "rate_rms_per_s")
    c.set_xlim(K["width"] - 2.6, K["width"] + 1.1); c.set_ylim(0, 0.72); c.set_xticks([104, 105, 106]); c.set_yticks([0, 0.3, 0.6]); c.tick_params(length=3, color=SECOND); c.set_title("c  Closing end", loc="left", fontweight="bold", color=INK, pad=5)
    # d: frequency
    d.plot(iso["x"], iso["f"], color=INK, lw=1.4, zorder=3); net_pts(d, dose + up, "line_hz"); d.set_xlim(-4, K["width"] + 4); d.set_ylim(36, 78); d.set_xticks([0, 50, 100]); d.set_yticks([40, 50, 60, 70]); d.tick_params(length=3, color=SECOND)
    d.set_ylabel("Frequency of the gamma line (Hz)"); d.set_title("d  Frequency", loc="left", fontweight="bold", color=INK, pad=5)
    fig.text((0.62 + 6.54) / 2 / W, 0.10 / H, "Tonic input of the target (mV above the switch-on point)", ha="center", va="bottom", fontsize=8.5, color=INK)
    h = [Line2D([], [], color=INK, lw=1.4, label="the parcel alone, at constant input"), Line2D([], [], marker="o", color="none", mfc=BLUE, mec="white", mew=0.4, ms=5, label="the target in the network, one 1000-s window")]
    fig.legend(handles=h, loc="upper right", ncol=2, frameon=False, bbox_to_anchor=(6.56 / W, 1.0), columnspacing=1.6, handletextpad=0.5)
    return fig


def main():
    iso, net, K, src = load(); fig = draw(iso, net, K); checks = {}
    if os.path.isdir(FIGCHECK):
        sys.path.insert(0, FIGCHECK); import overlap
        checks = dict(placed_frac=round(PLACED, 3), textwidth_in=round(TEXTWIDTH_IN, 2), min_pt=6.0, findings=[str(x) for x in overlap.check(fig, placed_frac=PLACED, name="cycle_map", min_pt=6.0, textwidth_in=TEXTWIDTH_IN, check_clipping=True, quiet=True)])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"cycle_map.{ext}"))
    plt.close(fig)
    with open(os.path.join(HERE, "cycle_map_isolated.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["position_mv_above_switch_on", "rate_rms_per_s", "line_hz", "mean_rate_per_s"]); w.writerows([[repr(float(x)), repr(float(r)), "" if np.isnan(q) else repr(float(q)), repr(float(mn))] for x, r, q, mn in zip(iso["x"], iso["rms"], iso["f"], iso["mean"])])
    with open(os.path.join(HERE, "cycle_map_network.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(net[0].keys())); w.writeheader(); w.writerows(net)
    dose = [r for r in net if r["experiment"] == "dose series"]; up = [r for r in net if r["experiment"] == "closing-edge control"]; n = lambda v, d=2: f"{v:.{d}f}".replace("-", "−"); stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    lo, hi = min(r["position_mv"] for r in dose), max(r["position_mv"] for r in dose); ulo, uhi = min(r["position_mv"] for r in up), max(r["position_mv"] for r in up); at = lambda u: [r["rate_rms_per_s"] for r in dose if r["field_mv"] == u]
    below = [r for r in dose if r["position_mv"] < 0]; ups = {u: [r["rate_rms_per_s"] for r in up if r["field_mv"] == u] for u in sorted({r["field_mv"] for r in up})}
    title = f"The target's gamma cycle is {K['width']:.0f} mV wide; the field experiments cover {n(lo, 1)} to {n(hi, 1)} mV of it and the closing-edge control {n(ulo, 1)} to {n(uhi, 1)} mV"
    by = (f"Klaus, {stamp}, for K. Saved results only, no simulation. Exploratory: the network markers come from two starting states and two 1000-s windows each, and carry no interval. Generator cycle\\_map.py; values in the two tables beside it; "
          "hashes of the sources in sources.json.")
    cap = ("\\textbf{Figure. Gamma amplitude and frequency of the target parcel against its tonic input.} The horizontal axis is the constant input of the target, written as the steady depolarization it produces "
           f"({K['g']:.2f} inputs per second for 1~mV) and measured from the input at which the parcel alone starts to oscillate. The black line is the parcel alone, uncoupled, at 78 constant inputs: its oscillation exists between 0 and "
           f"{K['width']:.1f}~mV. Blue circles are the same parcel inside the whole-brain network, one circle for each 1000-s window. "
           "\\textbf{a}, root-mean-square fluctuation of the firing rate about its mean, which is the amplitude of the gamma rhythm. The two shaded ranges are the only places where the network has been simulated. "
           f"The parcel alone is largest at the sampled point {K['peak_x']:.0f}~mV, with {K['peak_rms']:.2f} per second. "
           f"\\textbf{{b}}, the opening end: the exploratory dose series, with field offsets of $-1$ to $+2.5$~mV applied at the fitted tonic level, which itself sits {n(K['fitted'])}~mV above the switch-on point (gray line). Positions here are nominal, "
           f"the fitted input plus the offset. Below the switch-on point the parcel alone is silent, while in the network it still oscillates ({n(min(r['rate_rms_per_s'] for r in below), 3)} to {n(max(r['rate_rms_per_s'] for r in below), 3)} per second), "
           "driven by its neighbors. The nine conditions of the 72-run confirmation lie inside this range. "
           "\\textbf{c}, the closing end: the control of November 28, a high tonic level without field and with $-1$ and $+1$~mV; the gray line is the input at which the parcel alone stops oscillating. Positions here are computed from the mean "
           "input that the target received in each window. " + "Amplitudes, per second: " + "; ".join((n(min(v), 3) if n(min(v), 3) == n(max(v), 3) else f"{n(min(v), 3)} to {n(max(v), 3)}") + (" without field" if u == 0 else f" at {'+' if u > 0 else '−'}{abs(u):g}~mV") for u, v in ups.items()) + ". "
           "\\textbf{d}, frequency of the gamma line; for the closing-edge control a circle is drawn only where its report assessed a line. "
           "Between the two shaded ranges the network has not been simulated, so the middle of the curve is known for the parcel alone only.")
    with open(os.path.join(HERE, "cycle_map_page.tex"), "w") as f:
        f.write("% generated by cycle_map.py; do not edit\n\\documentclass[10pt]{article}\n\\usepackage[a4paper,left=15mm,right=15mm,top=12mm,bottom=12mm]{geometry}\n\\usepackage{fontspec}\n\\usepackage{amsmath}\n\\usepackage{graphicx}\n"
                "\\setlength{\\parindent}{0pt}\\setlength{\\parskip}{3pt}\n\\pagestyle{empty}\n\\begin{document}\n{\\large\\bfseries " + title.replace("−", "$-$") + "}\\\\[2pt]\n{\\small " + by + "}\n\n\\begin{center}\n\\includegraphics[width=170mm]{cycle_map.pdf}\n\\end{center}\n\\vspace{-4pt}\n{\\small "
                + cap.replace("−", "$-$") + "\\par}\n\\end{document}\n")
    json.dump(dict(generated=stamp, script_sha256=sha(os.path.abspath(__file__)), sources=src, constants=K, network_windows=dict(dose_series=len(dose), closing_edge_control=len(up)), title=title), open(os.path.join(HERE, "sources.json"), "w"), indent=1)
    json.dump(dict(cycle_map=checks), open(os.path.join(HERE, "figcheck.json"), "w"), indent=1)
    print(json.dumps(dict(title=title, constants={k: round(v, 3) for k, v in K.items()}, dose_windows=len(dose), up_windows=len(up), figcheck=checks.get("findings"), closing_amplitudes={str(u): [round(min(v), 3), round(max(v), 3)] for u, v in ups.items()},
                          up_positions=[round(r["position_mv"], 2) for r in up], up_lines=[None if r["line_hz"] is None else round(r["line_hz"], 2) for r in up]), indent=1))


if __name__ == "__main__":
    main()
