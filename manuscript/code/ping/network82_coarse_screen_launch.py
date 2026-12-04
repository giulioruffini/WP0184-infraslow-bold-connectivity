"""Launch wrapper for the Stage A coarse-step screen (staged_revision.md): RK4 at 1, 0.5 and 0.25 ms, IC 401, two
spawned workers, then the screen analysis. Requires the release note, a passing committed preflight record and an
authorization text, recorded verbatim. Refuses while any other network82 launch runs (pgrep fails closed).

    ../.venv/bin/python network82_coarse_screen_launch.py "<who, when: release reference>"
"""
import os, subprocess, sys
import network82_coarse_screen as cs


def other_runs():
    """Other network82 launches; pgrep exit 1 means none, any other failure raises (fail closed)."""
    p = subprocess.run(["pgrep", "-f", "network82_(auto|het)_launch.py|network82_rk4(_refine)?_launch.py|network82_coarse_screen_launch.py"],
                       capture_output=True, text=True)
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
    print(cs.main(sys.argv[1], dict(path=os.path.relpath(me, cs.HERE), sha256=cs.sha(me))))


if __name__ == "__main__":     # spawned pool workers re-import modules; only the parent launches
    main()
