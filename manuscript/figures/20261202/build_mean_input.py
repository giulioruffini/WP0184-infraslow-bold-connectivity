"""Build article Figure 7 from the reviewed plot and its measured condition summaries."""

from pathlib import Path
import runpy


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
REVIEWED_PLOT = REPO / "review/2026-12-02_mean_input/figure7.py"


def article_figure():
    make_figure = runpy.run_path(str(REVIEWED_PLOT))["make_figure"]
    figure = make_figure()
    figure.set_figheight(3.24)
    figure.subplots_adjust(bottom=.22)
    figure.axes[1].set_xticks(
        [-1, 0, 1, 2],
        ["Lowered\n−1", "Original\n0", "Raised\n+1", "Raised\n+2"],
    )
    return figure


if __name__ == "__main__":
    article_figure().savefig(HERE / "mean_input.pdf", metadata={"CreationDate": None})
