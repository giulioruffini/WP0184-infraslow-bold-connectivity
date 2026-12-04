"""Launch wrapper for the one 12.5-us RK4 refinement run (rk4_refinement_protocol.md). Requires the protocol file
(network82_rk4_refine.RELEASE) and an authorization text, recorded verbatim. Refuses while any other network82 launch
runs (pgrep fails closed). Forecast from the completed 25-us reference integration time.

    ../.venv/bin/python network82_rk4_refine_launch.py "<who, when: release reference>"
"""
import os, subprocess, sys
import network82_rk4_refine as rf


def other_runs():
    """Other network82 launches; pgrep exit 1 means none, any other failure raises (fail closed)."""
    p = subprocess.run(["pgrep", "-f", "network82_(auto|het)_launch.py|network82_rk4(_refine)?_launch.py"], capture_output=True, text=True)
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
    me = os.path.abspath(__file__)
    print(rf.main(sys.argv[1], dict(path=os.path.relpath(me, rf.HERE), sha256=rf.sha(me))))


if __name__ == "__main__":     # spawned pool workers re-import modules; only the parent launches
    main()
