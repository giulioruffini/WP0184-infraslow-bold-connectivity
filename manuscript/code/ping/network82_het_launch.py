"""Launch wrapper for the one released common-subtraction pair (overnight_common_offset_protocol.md): alpha = 0, 3G*,
IC 401, two workers of its own. Without a recorded authorization for four total workers it waits until the homogeneous
batch (network82_auto_launch.py) has exited, then launches; main_pair refuses if the forecast breaks a cap or 08:15.

    ../.venv/bin/python network82_het_launch.py                     # queue after the batch
    ../.venv/bin/python network82_het_launch.py "K, <time>: <text>"  # K's explicit four-worker approval, recorded verbatim
"""
import json, os, subprocess, sys, time
import network82_het as h

def batch_running():
    """True while the homogeneous batch runs; pgrep exit 1 means no match, any other failure raises (fail closed)."""
    rc = subprocess.run(["pgrep", "-f", "network82_auto_launch.py"], capture_output=True).returncode
    if rc == 0:
        return True
    if rc == 1:
        return False
    raise RuntimeError(f"pgrep failed with exit code {rc}; not launching")


def main():
    auth = sys.argv[1] if len(sys.argv) > 1 else None
    if auth is None:
        while batch_running():
            time.sleep(60)
    us = json.load(open(os.path.join(h.OUT, "timing_het82.json")))["us_per_step"]
    me = os.path.abspath(__file__)
    h.main_pair(0.0, "G3star", 401, us, workers=2, authorization=auth or "none: queued after the homogeneous batch (two-worker total)",
                wrapper=dict(path=os.path.relpath(me, h.HERE), sha256=h.sha(me)))


if __name__ == "__main__":     # spawned pool workers re-import this module; only the parent launches
    main()
