"""Download the third-party inputs that the code in this repository loads.

Usage:  python3 fetch_inputs.py [--root DIR] [--check]

The repository does not redistribute these files. Each is fetched from a public URL pinned to
a commit of its upstream repository and accepted only if its SHA-256 equals the value recorded
below, which is the hash of the copy used for the paper. Standard library only.

    --root DIR   place the files under DIR instead of this repository (for a trial run)
    --check      verify files that are already present and download nothing
"""
from pathlib import Path
import hashlib
import sys
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parent
ENIGMA = ("https://raw.githubusercontent.com/MICA-MNI/ENIGMA/"
          "b08974b55243060cbc1fad12c87048037446e8f7/"
          "enigmatoolbox/datasets/matrices/hcp_connectivity/")
HANSEN = ("https://raw.githubusercontent.com/netneurolab/hansen_receptors/"
          "f8b41da92a733f99368c1f39d4959731aa1316c1/"
          "data/PET_parcellated/scale033/")

# destination (relative to the repository root), source URL, SHA-256 of the file used for the paper
INPUTS = (
    ("manuscript/code/data/sc_enigma82/strucMatrix_with_sctx.csv",
     ENIGMA + "strucMatrix_with_sctx.csv",
     "ee3825eed9d83786fbfa4804c13c78ef4b94267ad48b517e2a732f2c05300634"),
    ("manuscript/code/data/sc_enigma82/strucLabels_with_sctx.csv",
     ENIGMA + "strucLabels_with_sctx.csv",
     "331333840228ccb9489d7b63f6d12c08bef9ee12ec0fbe95e27b7d86759ce97a"),
    ("manuscript/code/data/fc_enigma_hcp/funcMatrix_with_sctx.csv",
     ENIGMA + "funcMatrix_with_sctx.csv",
     "623b719ee4de65e2eed119e31ed400b4d21187978c5655a2d02ce21a72c75058"),
    ("manuscript/code/data/fc_enigma_hcp/funcLabels_with_sctx.csv",
     ENIGMA + "funcLabels_with_sctx.csv",
     "331333840228ccb9489d7b63f6d12c08bef9ee12ec0fbe95e27b7d86759ce97a"),
    ("references/receptor_maps_hansen2022/5HT2a_cimbi_hc29_beliveau.csv",
     HANSEN + "5HT2a_cimbi_hc29_beliveau.csv",
     "5b724b1575e3f5bff256dbe2c9ad30bd5bfc8b77b805f56db07348a6ecda651e"),
)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main(argv):
    root = ROOT
    check_only = "--check" in argv
    if "--root" in argv:
        root = Path(argv[argv.index("--root") + 1]).resolve()
    failures = 0
    for relative, url, expected in INPUTS:
        target = root / relative
        if target.exists():
            found = sha256(target)
            if found == expected:
                print(f"present   {relative}")
                continue
            if check_only:
                print(f"MISMATCH  {relative}: found {found}, expected {expected}")
                failures += 1
                continue
        elif check_only:
            print(f"missing   {relative}")
            failures += 1
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as handle:
            scratch = Path(handle.name)
            with urllib.request.urlopen(url, timeout=60) as response:
                handle.write(response.read())
        found = sha256(scratch)
        if found != expected:
            scratch.unlink()
            print(f"MISMATCH  {relative}: downloaded {found}, expected {expected}")
            failures += 1
            continue
        scratch.replace(target)
        print(f"fetched   {relative}")
    if failures:
        sys.exit(f"{failures} input file(s) missing or different from the recorded hash")
    print(f"all {len(INPUTS)} input files present with the recorded SHA-256")


if __name__ == "__main__":
    main(sys.argv[1:])
