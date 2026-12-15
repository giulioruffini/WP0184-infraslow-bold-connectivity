"""Build matched structural and functional connectomes from the MICA-MICs release."""

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
SOURCE = "https://sftp.conp.ca/users/MICA/MICs_release/derivatives/micapipe"
TR_SECONDS = 0.6
BAND_HZ = (0.01, 0.10)


def input_file(subject, kind, checksum, cache):
    modality, space = ("dwi", "dwinative") if kind == "sc" else ("func", "fsnative")
    name = f"sub-{subject}_ses-01_space-{space}_atlas-aparc_desc-{kind}.txt"
    path = cache / name
    if path.exists() and hashlib.md5(path.read_bytes()).hexdigest() == checksum:
        return path
    url = f"{SOURCE}/sub-{subject}/ses-01/{modality}/{name}"
    with urllib.request.urlopen(url, timeout=60) as response:
        data = response.read()
    if hashlib.md5(data).hexdigest() != checksum:
        raise ValueError(f"{name} differs from the published git-annex checksum")
    with tempfile.NamedTemporaryFile(dir=cache, delete=False) as staged:
        staged.write(data)
    Path(staged.name).replace(path)
    return path


def source_matrix(path, keep):
    matrix = np.loadtxt(path, delimiter=",")
    if matrix.shape != (86, 86) or not np.isfinite(matrix).all() or np.tril(matrix, -1).any():
        raise ValueError(f"Expected a finite 86-region upper triangle in {path}")
    matrix += np.triu(matrix, 1).T
    return matrix[np.ix_(keep, keep)]


def band_fc(series):
    """Zero-lag correlation from the real cross-spectrum of centered parcel series."""
    spectrum = np.fft.rfft(series * np.hanning(len(series))[:, None], axis=0)
    freq = np.fft.rfftfreq(len(series), TR_SECONDS)
    selected = spectrum[(freq >= BAND_HZ[0]) & (freq <= BAND_HZ[1])]
    covariance = (selected.conj().T @ selected).real
    scale = np.sqrt(np.diag(covariance))
    if not np.all(scale > 0):
        raise ValueError("A parcel has zero power in the analysis band")
    return covariance / np.outer(scale, scale)


def participant(row, keep, cache):
    subject = row["participant"]
    files = {k: input_file(subject, k, row[f"{k}_md5"], cache) for k in ("sc", "fc", "timeseries")}
    sc = source_matrix(files["sc"], keep)
    if (sc < 0).any():
        raise ValueError(f"Negative tract weight for {subject}")
    np.fill_diagonal(sc, 0.0)
    reference = source_matrix(files["fc"], keep)
    recorded = np.loadtxt(files["timeseries"], delimiter=",")
    if recorded.ndim != 2 or recorded.shape[1] != 86 or not np.isfinite(recorded).all():
        raise ValueError(f"Invalid BOLD time series for {subject}")
    series = recorded[:, keep]
    series -= series.mean(axis=0)
    fc = np.corrcoef(series.T)
    error = np.max(np.abs(fc - reference))
    # Both files are rounded independently in the release.
    if not np.isfinite(error) or error > 3e-5:
        raise ValueError(f"Pearson FC differs from the released FC for {subject} by {error:g}")
    global_signal = series.mean(axis=1)
    variance_sum = global_signal @ global_signal
    if variance_sum <= 0:
        raise ValueError(f"Constant parcel-mean global signal for {subject}")
    slopes = (global_signal @ series) / variance_sum
    residuals = series - global_signal[:, None] * slopes
    fc_gsr = np.corrcoef(residuals.T)
    matrices = {
        "sc_mean": sc,
        "fc_mean_no_gsr": fc,
        "fc_mean_parcel_gsr": fc_gsr,
        "fc_isf_no_gsr": band_fc(series),
        "fc_isf_parcel_gsr": band_fc(residuals),
    }
    return matrices, float(error), len(series)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=HERE / ".cache", help="source file directory")
    parser.add_argument("--output", type=Path, default=HERE, help="directory for group matrices")
    args = parser.parse_args()
    args.cache.mkdir(parents=True, exist_ok=True)
    with (HERE / "subjects.csv").open() as stream:
        subjects = list(csv.DictReader(stream))
    with (HERE / "regions.csv").open() as stream:
        regions = list(csv.DictReader(stream))
    keep = [int(row["source_index_0"]) for row in regions]
    if len(keep) != 82 or len(set(keep)) != 82 or min(keep) < 0 or max(keep) >= 86:
        raise ValueError("Unexpected atlas manifest")
    if [r["participant"] for r in subjects] != [f"HC{i:03d}" for i in range(1, 51)]:
        raise ValueError("Unexpected atlas or participant manifest")
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = [pool.submit(participant, row, keep, args.cache) for row in subjects]
        results = [job.result() for job in jobs]
    means = {k: np.mean([r[0][k] for r in results], axis=0) for k in results[0][0]}
    for key, matrix in means.items():
        if not np.isfinite(matrix).all() or not np.allclose(matrix, matrix.T, atol=1e-12, rtol=0):
            raise ValueError(f"Invalid group matrix {key}")
    pairs = np.triu_indices(len(keep), 1)
    weights = np.sort(means["sc_mean"][pairs])
    strongest_count = round(0.1 * weights.size)
    report = {
        "participants": len(subjects),
        "parcels": len(keep),
        "TR_seconds": TR_SECONDS,
        "band_Hz": list(BAND_HZ),
        "retained_frames_range": [min(r[2] for r in results), max(r[2] for r in results)],
        "max_difference_from_published_subject_FC": max(r[1] for r in results),
        "connected_pairs": int(np.count_nonzero(means["sc_mean"][pairs])),
        "pairs": len(pairs[0]),
        "strongest_decile_share_of_weight": float(weights[-strongest_count:].sum() / weights.sum()),
        "FC": {},
    }
    for name in means.keys() - {"sc_mean"}:
        edges = means[name][pairs]
        report["FC"][name] = {
            "negative_pairs": int(np.sum(edges < 0)),
            "range": [float(edges.min()), float(edges.max())],
            "correlation_with_sc": float(np.corrcoef(edges, means["sc_mean"][pairs])[0, 1]),
        }
    args.output.mkdir(parents=True, exist_ok=True)
    if args.output.resolve() != HERE:
        shutil.copyfile(HERE / "regions.csv", args.output / "regions.csv")
    for name, matrix in means.items():
        np.savetxt(args.output / f"{name}.csv", matrix, delimiter=",", fmt="%.12g")
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"Built {len(means)} matrices in {args.output} from {len(subjects)} matched participants.")


if __name__ == "__main__":
    main()
