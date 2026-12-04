"""Write a figure-data file without the embedded structural connectivity matrix.

Usage:  python3 strip_sc_matrix.py SOURCE OUTPUT

The figure generators record the normalized structural matrix in their data file, under
provenance.sc_matrix. That matrix is third-party data and is not redistributed in this
repository (fetch_inputs.py downloads it). This script copies every other field unchanged and
replaces the matrix by a note. It accepts only the two source files it was written for, which
it identifies by SHA-256:

    manuscript/figures/jne/main_figure_data.json       -> jne/main_figure_data_without_sc.json
    manuscript/figures/20261023/main_figure_data.json  -> 20261023/main_figure_data_without_sc.json
"""
from pathlib import Path
import hashlib
import json
import sys

SOURCES = {
    "35a513596bcf6c3f5f0a0d606247693d5a2fa14128c12bd552f582d225720a1f": "manuscript/figures/jne/main_figure_data.json",
    "79177d4a0755ed27cf9fb16ef3cafb9dcc3d370f5452dbb85c7a052eb5c54a12": "manuscript/figures/20261023/main_figure_data.json",
}


def main(source, output):
    raw = Path(source).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest not in SOURCES:
        sys.exit(f"{source}: SHA-256 {digest} is not one of the two recorded source files")
    data = json.loads(raw)
    matrix = data["provenance"].pop("sc_matrix")
    assert len(matrix) == 82 and all(len(row) == 82 for row in matrix)
    data["provenance"]["sc_matrix_omitted"] = (
        "third-party matrix removed; sc_sha256 is the SHA-256 of its float64 bytes after "
        "division by the spectral radius")
    data["provenance"]["derived_from"] = {"path": SOURCES[digest], "sha256": digest}
    Path(output).write_text(json.dumps(data, indent=2) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
