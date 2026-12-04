"""Launch wrapper for the released noise-free NMM1 batch (notes/2026-10-15_kaiti_autonomous82/release.md, f521148).

Records the release, wrapper and input/source pins and the actual HEAD before the first job, then calls
network82_auto.main_run with the release's submission estimates and the frozen defaults. The audited numerical and
analysis functions are unchanged; existing output names are refused by main_run.

    ../.venv/bin/python network82_auto_launch.py
"""
import json, os, subprocess, time
import network82_auto as au
from noise_refine import sha

RELEASE = os.path.join(au.NOTES, "2026-10-15_kaiti_autonomous82", "release.md")
US_PER_STEP = {"coarse": 16.1, "fine": 16.1}
ANALYSIS_H = 1.0
OUT_NAME = "auto82_batch.json"


def prelaunch():
    pre = os.path.join(au.OUT, OUT_NAME.replace(".json", "_prelaunch.json"))
    if os.path.exists(pre):
        raise SystemExit("refusing to overwrite the prelaunch record")
    head = subprocess.run(["git", "-C", au.HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", au.HERE, "status", "--porcelain", "--", "."], capture_output=True, text=True).stdout.strip()
    if dirty:
        raise SystemExit("launch requires a clean committed ping tree")
    rec = dict(time=time.strftime("%Y-%m-%d %H:%M:%S %Z"), git_head=head, release_sha256=sha(RELEASE),
               wrapper_sha256=sha(os.path.abspath(__file__)), us_per_step=US_PER_STEP, analysis_h=ANALYSIS_H,
               order=[list(o) for o in au.ORDER], caps=au.CAPS, **au.pins())
    os.makedirs(au.OUT, exist_ok=True)
    json.dump(rec, open(pre, "w"), indent=1)
    return rec


if __name__ == "__main__":
    prelaunch()
    res = au.main_run(US_PER_STEP, analysis_h=ANALYSIS_H, out_name=OUT_NAME)
    print(json.dumps(res["totals"]), flush=True)
