"""Draw Supplement Figures S4, S6 and S7 from the December 2 figure data."""
from pathlib import Path
import runpy

from matplotlib.legend_handler import HandlerTuple
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
ORIGINAL = REPO / "notes/2026-12-02_klaus_paper_figures/paper_figures.py"


def relabel(axes, replacements):
    for artist in axes.texts:
        if artist.get_text() in replacements:
            label = replacements[artist.get_text()]
            if label:
                artist.set_text(label)
            else:
                artist.remove()


def add_sweep_key(figure, gray):
    legend = figure.legends[0]
    handles = list(legend.legend_handles)
    # Both initial states (circle and square) occur in both windows (filled and open).
    handles[1] = tuple(
        Line2D([], [], marker=shape, linestyle="none", markeredgecolor=gray,
               markerfacecolor=face, markersize=3.7, markeredgewidth=0.7)
        for shape in ("o", "s") for face in (gray, "white")
    )
    legend.remove()
    figure.legend(
        handles, ["parcel alone", "tonic sweep", "closing-edge control",
                  "four tonic inputs, −0.5 mV", "four tonic inputs, zero field",
                  "four tonic inputs, +0.5 mV"],
        handler_map={tuple: HandlerTuple(ndivide=None, pad=0.2)},
        loc="lower center", bbox_to_anchor=(0.5, 0.004), ncol=3, frameon=False,
        handletextpad=0.4, columnspacing=1.2, handlelength=2.7,
    )


def figures():
    paper = runpy.run_path(str(ORIGINAL))
    state = paper["ST"]
    cells, fc, extension, _ = state.load()
    components, _ = state.components(cells)
    paper["extra"](cells)
    rows, isolated, edge, sweep = paper["sweep_data"]()

    response = paper["fig2"](cells, components)
    relabel(response.axes[0], {"new": ""})
    relabel(response.axes[3], {"own term": "local", "input from the network": "incoming"})

    connectivity, _ = paper["fig3"](fc, extension)
    relabel(connectivity.axes[0], {"new": ""})
    paper["title"](connectivity.axes[2], "c  Lower-minus-original contrasts across connections")

    cycle = paper["fig1"](cells, components, rows, isolated, edge, sweep["upper_edge_mv"])
    add_sweep_key(cycle, paper["SECOND"])
    return {"supp_components": response, "supp_lower_fc": connectivity, "supp_cycle": cycle}


if __name__ == "__main__":
    for name, figure in figures().items():
        figure.savefig(HERE / f"{name}.pdf", metadata={"CreationDate": None}, dpi=200)
