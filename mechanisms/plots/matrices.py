"""Plot the measured FC matrices in Figures 5 and 7 at their printed size."""
from pathlib import Path
import json
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from style import FONT

HERE = Path(__file__).resolve().parent
NAMES = json.loads((HERE / "names.json").read_text())
DATA = np.load(HERE / "maps.npz", allow_pickle=False)
M = json.loads((HERE / "contrasts.json").read_text())
os.environ["SOURCE_DATE_EPOCH"] = "1797206400"
plt.rcParams.update({"font.family": FONT, "pdf.fonttype": 42,
                     "text.hinting": "none", "savefig.bbox": None})
W = 166 * 72 / 25.4
INK, GRAY = "#213B4A", "#506775"
CM = LinearSegmentedColormap.from_list(
    "signed", ["#1D4976", "#5897BE", "#FAF8F3", "#DD845F", "#7F1532"], N=257)


def plot(dest, name, letters, labels, fields, groups, metrics):
    h = 183
    fig = plt.figure(figsize=(W / 72, h / 72), dpi=144, facecolor="white")

    def label(x, y, text, size=8.6, bold=False, align="center", color=INK):
        fig.text(x / W, 1 - y / h, text, fontsize=size,
                 weight="bold" if bold else "regular",
                 color=color, va="top", ha=align)

    def rule(x0, x1, y):
        fig.add_artist(Line2D([x0 / W, x1 / W], [1-y/h]*2, lw=.65,
                              color="#B5C4C9", transform=fig.transFigure))

    # Blocks run from left cortex to right cortex and the 14 subcortical parcels.
    roi = DATA["labels"].tolist()
    assert len(roi) == 82 and [r[2:] for r in roi[:34]] == [r[2:] for r in roi[34:68]]
    assert all(r.startswith("L_") for r in roi[:34]) and all(r.startswith("R_") for r in roi[34:68])
    size, top = 99, 34
    left = [13, 127, 254, 368] if len(groups) == 2 else [13, 131, 249, 367]
    for title, a, b in groups:
        label((left[a] + left[b] + size) / 2, 1, title, 9.5, True)
        rule(left[a], left[b]+size, 14)
    for i, (x, letter, title, key) in enumerate(zip(left, letters, labels, fields, strict=True)):
        label(x-1, 18, f"({letter})", 9.1, True, "left")
        label(x+size/2+6, 18, title)
        f = DATA[key]
        assert f.shape == (82, 82) and np.allclose(f.T, f)
        assert np.min(f) >= -1-1.e-12 and np.max(f) <= 1+1.e-12
        ax = fig.add_axes((x / W, 1-(top+size)/h, size / W, size / h))
        # One constant color per edge. No interpolation between regions.
        ax.imshow(f, cmap=CM, vmin=-1, vmax=1, interpolation="none")
        for b in (33.5, 67.5):
            ax.axhline(b, lw=.45, color=INK, alpha=.72)
            ax.axvline(b, lw=.45, color=INK, alpha=.72)
        for sp in ax.spines.values():
            sp.set_linewidth(.45)
            sp.set_edgecolor(GRAY)
        ax.set_xticks([])
        ax.set_yticks([])
        for tag, coord in zip(("L", "R", "S"), (17, 51, 75)):
            label(x+size*coord/82, top+size+1.6, tag, 8.3, color=GRAY)
            if i == 0:
                label(x-3.2, top+size*coord/82-4.9, tag, 8.3, align="right", color=GRAY)
    for s, a, b in metrics:
        label((left[a]+left[b]+size)/2, 148, s, 8.6, True)
    ax = fig.add_axes((221/W, 14.5/h, 117/W, 6/h))
    ax.imshow(np.linspace(-1., 1., 257)[None], vmin=-1, vmax=1,
              aspect="auto", interpolation="none", cmap=CM)
    ax.set_axis_off()
    label(213, 160, "BOLD correlation", 8.6, align="right")
    for x, v in zip((221, 279.5, 338), ("−1", "0", "1")):
        label(x, 171, v, 8.3, color=GRAY)
    fig.savefig(dest / NAMES[name], metadata={"Title": groups[0][0]})
    plt.close(fig)


def main(dest):
    matched = M["matched"]
    driven = M["reconstruction"]["cycle_fitted"]["estimates"]
    plot(dest, "matched_fc", "cdef", ("PING", "SL reduction", "PING", "Linearization"),
         ("cycle", "sl1", "damped", "linear"),
         [("Self-sustaining PING and its reduction", 0, 1),
          ("Damped PING and its linearization", 2, 3)],
         [(f"{matched[k]['angle_deg']:.0f}° between leading patterns", j, j+1)
          for k, j in (("cycle_fitted", 0), ("damped_fitted", 2))])
    steps = ("input_only", "diagonal", "quadratic")
    plot(dest, "fitted_products", "defg",
         ("External term", "Add squares", "Add cross terms", "Full simulation"),
         (*steps, "observed"), [("Self-sustaining PING with both fitted inputs", 0, 3)],
         [(f"{driven[k]['angle_deg']:.0f}° from (g)", j, j) for j, k in enumerate(steps)]
         + [("Reference", 3, 3)])
