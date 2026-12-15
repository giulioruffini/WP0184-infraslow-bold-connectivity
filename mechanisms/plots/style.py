"""Type and colors at the printed panel dimensions."""
from matplotlib import pyplot as plt
from matplotlib import font_manager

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


def panel(ax, letter, title=None, pad=4):
    ax.set_title(f"({letter})", loc="left", weight="bold", fontsize=LETTER, pad=pad)
    if title:
        ax.set_title(title, loc="center", pad=pad)
