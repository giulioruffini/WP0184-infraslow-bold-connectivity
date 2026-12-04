"""Shared figure style for the TN0486 article (Klaus, October 24, 2026; aesthetics only, no data logic).

Sources are generated at their placement width, so LaTeX scales nothing. Type: Helvetica Neue (Arial fallback),
base 8 pt, ticks 7.5 pt, panel letters 9 pt bold; mathtext in the same face with Computer Modern fallback glyphs.
Color denotes model or branch where models are compared (PING+ orange, PING- blue, SL teal, cross pairs gray);
quantity pairs keep their own neutral colors (rate gray, BOLD ink). Window 1 is a circle, window 2 a triangle.
Marks are small and spread on categorical axes only."""
import json, os, subprocess, sys
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.text import Text
import numpy as np

sys.path.insert(0, os.path.expanduser("~/.agents/skills/figcheck/scripts")); import overlap  # noqa: E402

MM = 1 / 25.4
INK = "#253844"; PLUS, MINUS, SL, CROSS = "#B45926", "#227AA1", "#248479", "#4F5B63"
RATE, BOLD = "#758792", "#182F40"
SOURCE_COLORS = ["#247E81", "#C27B32", "#527DA5", "#9B658F"]
GUIDE, BAND, AXIS = "#C6CDD1", "#DEE2E5", "#75828A"
_available = {f.name for f in font_manager.fontManager.ttflist}
FONT = next(f for f in ("Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans") if f in _available)
BASE, TICK, LETTER = 8.0, 7.5, 9.0


def apply(base=BASE, tick=TICK):
    plt.rcParams.update({
        "font.family": FONT, "font.size": base, "axes.labelsize": base, "axes.titlesize": base,
        "xtick.labelsize": tick, "ytick.labelsize": tick, "legend.fontsize": tick, "legend.title_fontsize": base,
        "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold",
        "mathtext.fallback": "cm", "pdf.fonttype": 42, "svg.fonttype": "none",
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.size": 1.5, "ytick.minor.size": 1.5, "xtick.major.pad": 2, "ytick.major.pad": 2,
        "axes.labelpad": 2.5, "lines.linewidth": 1.2, "lines.markersize": 3.5,
        "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
        "legend.frameon": False, "legend.handletextpad": 0.4, "legend.columnspacing": 1.2, "legend.borderaxespad": 0.3,
        "figure.constrained_layout.h_pad": 0.02, "figure.constrained_layout.w_pad": 0.02,
        "figure.constrained_layout.hspace": 0.03, "figure.constrained_layout.wspace": 0.03,
        "savefig.dpi": 220})


def mm(width_mm, height_mm):
    return (width_mm * MM, height_mm * MM)


def figure(width_mm, height_mm, **kw):
    return plt.figure(figsize=mm(width_mm, height_mm), layout="constrained", **kw)


def subplots(nrow, ncol, width_mm, height_mm, **kw):
    return plt.subplots(nrow, ncol, figsize=mm(width_mm, height_mm), layout="constrained", **kw)


def panel(ax, letter, title=None, pad=4):
    ax.set_title(letter, loc="left", weight="bold", fontsize=LETTER, pad=pad)
    if title:
        ax.set_title(title, loc="center", pad=pad)


def points(ax, x, values, color, marker="o", hollow=False, width=0.06, size=14, lw=0.7):
    """Categorical strip: thin line over the range, a short median stroke, small marks spread across +-width."""
    values = np.asarray(values, float)
    ax.plot([x, x], [values.min(), values.max()], color=color, lw=0.8, zorder=2)
    ax.plot([x - 0.06, x + 0.06], [np.median(values)] * 2, color=color, lw=1.6, zorder=3)
    xs = x + (np.linspace(-width, width, len(values)) if len(values) > 1 else 0.0)
    ax.scatter(xs, values, marker=marker, s=size, edgecolor=color, facecolor="white" if hollow else color, lw=lw, zorder=4)


def _text_sizes(fig):
    sizes = [t.get_fontsize() for t in fig.findobj(Text) if t.get_text().strip() and t.get_visible()]
    return (min(sizes), max(sizes)) if sizes else (None, None)


def save(fig, name, out_dir, min_pt=7.0):
    """figcheck at placement scale, save pdf+png, record the actual PDF width and the embedded fonts."""
    fig.canvas.draw()
    width_in = fig.get_figwidth()
    findings = overlap.check(fig, name=name, placed_frac=1.0, min_pt=min_pt, textwidth_in=width_in, check_clipping=True)
    pdf = os.path.join(out_dir, name + ".pdf"); fig.savefig(pdf); fig.savefig(os.path.join(out_dir, name + ".png"))
    info = subprocess.run(["pdfinfo", pdf], capture_output=True, text=True).stdout
    size = next(l for l in info.splitlines() if l.startswith("Page size")).split()
    fonts = subprocess.run(["pdffonts", pdf], capture_output=True, text=True).stdout.strip().splitlines()[2:]
    lo, hi = _text_sizes(fig)
    rec = dict(findings=findings, nominal_width_mm=round(width_in * 25.4, 2), nominal_height_mm=round(fig.get_figheight() * 25.4, 2),
               pdf_width_mm=round(float(size[2]) * 25.4 / 72, 2), pdf_height_mm=round(float(size[4]) * 25.4 / 72, 2),
               min_text_pt=lo, max_text_pt=hi, min_pt_required=min_pt, font=FONT,
               embedded_fonts=sorted({l.split()[0].split("+")[-1] for l in fonts}), all_embedded=all(l.split()[-5] == "yes" for l in fonts))
    return rec
