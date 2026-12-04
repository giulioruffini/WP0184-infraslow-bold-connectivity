"""Rebuild Figure 1 with rounded coupling strengths and distinct filter line styles."""
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "code/ping"))
os.environ.setdefault("SOURCE_DATE_EPOCH", "1796256000")
import plot_paper_compact as compact


def save_figure(fig, name):
    filters = fig.axes[2]
    low_pass, high_pass = filters.get_lines()
    assert [line.get_label() for line in (low_pass, high_pass)] == ["Low-pass", "High-pass"]
    low_pass.set_color("#272727")
    high_pass.set_color("#5a5a5a")
    high_pass.set_linestyle("--")
    filters.legend(frameon=False, loc="upper left")

    replacements = {"324.01": "324", "427.93": "428"}
    for label in fig.axes[-1].texts:
        for original, rounded in replacements.items():
            label.set_text(label.get_text().replace(f"$G={original}$", rf"$G\approx {rounded}$"))

    with TemporaryDirectory() as work:
        checks = compact.ps.save(fig, name, work)
        assert not checks["findings"] and checks["all_embedded"], checks
        basename = name + ".pdf"
        original_pdf = HERE.parent / "jne" / basename
        revised_pdf = Path(work) / basename
        def extracted(path):
            return subprocess.check_output(["pdftotext", "-raw", str(path), "-"], text=True)
        expected = extracted(original_pdf)
        for original, rounded in replacements.items():
            assert expected.count(f"G = {original}") == 1
            expected = expected.replace(f"G = {original}", f"G ≈ {rounded}")
        assert extracted(revised_pdf) == expected
        copyfile(revised_pdf, HERE / basename)


if __name__ == "__main__":
    with patch.object(compact, "save", save_figure):
        compact.schematic()
