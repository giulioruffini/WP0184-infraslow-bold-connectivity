"""Launch wrapper for the one RK4 pair (alpha = 0, 3G*, IC 401). Requires Kaiti's production release note
(network82_rk4_run.RELEASE) and an authorization text, recorded verbatim. Refuses while any other network82 integration
or analysis process runs (two-worker total; pgrep fails closed). Timing from the preflight record.

    ../.venv/bin/python network82_rk4_launch.py "<who, when: release reference>"
"""
import json, os, subprocess, sys
import network82_rk4_run as rr


def other_runs():
    """Other network82 processes; pgrep exit 1 means none, any other failure raises (fail closed)."""
    p = subprocess.run(["pgrep", "-f", "network82_(auto|het)_launch.py|network82_rk4_launch.py"], capture_output=True, text=True)
    if p.returncode == 1:
        return []
    if p.returncode != 0:
        raise RuntimeError(f"pgrep failed with exit code {p.returncode}; not launching")
    return [int(x) for x in p.stdout.split() if int(x) != os.getpid()]


def main():
    if len(sys.argv) != 2 or not sys.argv[1].strip():
        raise SystemExit(__doc__)
    busy = other_runs()
    if busy:
        raise SystemExit(f"other network82 launches running: {busy}")
    us = {lv: v["us_per_step"] for lv, v in json.load(open(os.path.join(rr.rk.OUT, "preflight_rk4.json")))["timing_82"].items()}
    me = os.path.abspath(__file__)
    print(rr.main_pair(us, sys.argv[1], dict(path=os.path.relpath(me, rr.HERE), sha256=rr.sha(me))))


if __name__ == "__main__":     # spawned pool workers re-import modules; only the parent launches
    main()
