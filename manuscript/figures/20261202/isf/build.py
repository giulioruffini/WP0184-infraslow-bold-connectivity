"""Reproduce the three ISF-labeled plates with the original data and plotting code."""
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
FIGURES = REPO / "manuscript/figures"
os.environ.setdefault("SOURCE_DATE_EPOCH", "1796169600")
sys.path.insert(0, str(REPO / "manuscript/code/ping"))
import plot_paper_compact as compact
from plot_paper_generation import generation
from matplotlib import rc_context, rcParamsDefault
from matplotlib.text import Text


def stored(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pdf_text(path):
    return subprocess.check_output(["pdftotext", "-raw", str(path), "-"], text=True)


def main():
    original_labels = Text.set_text

    def set_display_text(artist, value):
        if isinstance(value, str):
            value = re.sub(r"\bISO\b", "ISF", value)
        return original_labels(artist, value)

    analytic = FIGURES / "20261024/linear_and_mixing.py"
    previous = FIGURES / "jne"
    stems = {"fig2_generation_and_beating": 3, "fig3_sl_sigmoid_mixing_contrast": 2,
             "figS3_frequency_conversion": 1}
    sources = {}
    with TemporaryDirectory() as work:
        work = Path(work)
        # The published compact plots read frozen production records. Only their output
        # directory and displayed text change. Internal keys (including 'iso') remain intact.
        with patch.object(compact, "OUT", work), patch.object(Text, "set_text", set_display_text):
            generation()
            compact.sl_contrast()
            assert compact.DATA["fig2_generation"] == stored(previous / "generation_data.json")
            assert compact.DATA["fig3_sl"] == stored(previous / "main_figure_data.json")["fig3_sl"]
            assert all(not result["findings"] and result["all_embedded"]
                       for result in compact.CHECKS.values())
            # S3 writes beside its own source. Run an exact copy in the staging directory
            # with default rcParams, as in its original independent Python process.
            copyfile(analytic, work / analytic.name)
            with rc_context(rc=rcParamsDefault):
                runpy.run_path(str(work / analytic.name), run_name="__main__")
            assert stored(work / "checks.json") == stored(analytic.parent / "checks.json")

        for stem, count in stems.items():
            path = work / (stem + ".pdf")
            baseline = (analytic.parent if stem.startswith("figS") else previous) / path.name
            old, new = pdf_text(baseline), pdf_text(path)
            assert len(re.findall(r"\bISO\b", old)) == count
            assert new == re.sub(r"\bISO\b", "ISF", old), stem
            sources[path.name] = {"previous_artwork": str(baseline.relative_to(REPO)),
                                  "previous_sha256": sha(baseline),
                                  "sha256": sha(path), "changed_labels": count}
        for name in sources:
            copyfile(work / name, HERE / name)
    (HERE / "manifest.json").write_text(json.dumps(sources, indent=2) + "\n")


if __name__ == "__main__":
    main()
