"""Extract the held-out waveform comparison from the records of the multifrequency analysis.

Usage:  python3 extract_waveform_comparison.py SUMMARY_MF_JSON VAL_MF_PER_CASE_JSON OUTPUT

multifreq.py scores, for every parcel and initialization, two predictions of the held-out slow
firing rate: the conditional reconstruction from the carrier product measured in the test
windows (r2_conditional_full) and the forecast from the family of difference frequencies
identified in the training windows (r2_family_forecast). Its result files also hold the
outcome of spectral tests that the paper does not report. This script copies only the
waveform-comparison fields of the 656 validation pairs, together with the eligibility flag
and the summary quantiles, and identifies its two source files by SHA-256.
"""
from pathlib import Path
import hashlib
import json
import sys

EXPECTED = {
    "summary_mf.json": "49dff68ca300bdde22d1ea7cf25c4477bd4e58a76d5a7a339944d365bd64037e",
    "val/mf_per_case.json": "b3e9367df3bcde082cf765e4685d41531c890edd3b084fc66b7b6174b8d4386d",
}
FIELDS = ("r2_conditional_full", "r2_family_forecast")


def load(path, name):
    raw = Path(path).read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if digest != EXPECTED[name]:
        sys.exit(f"{path}: SHA-256 {digest} differs from the recorded {name}")
    return json.loads(raw)


def main(summary_path, per_case_path, output):
    summary = load(summary_path, "summary_mf.json")["val"]
    cases = load(per_case_path, "val/mf_per_case.json")
    rows = [{"parcel": c["parcel"], "label": c["label"], "ic": c["ic"], "eligibility": c["eligibility"],
             **{k: c.get(k) for k in FIELDS}} for c in cases]
    out = {
        "sources": {name: {"sha256": digest} for name, digest in EXPECTED.items()},
        "validation": {"cases": summary["cases"], "eligible": summary["eligible"],
                       **{k: summary[k] for k in FIELDS}},
        "per_case": rows,
    }
    assert len(rows) == out["validation"]["cases"]
    assert sum(r["eligibility"] == "eligible" for r in rows) == out["validation"]["eligible"]
    Path(output).write_text(json.dumps(out, indent=1, allow_nan=False) + "\n")


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
