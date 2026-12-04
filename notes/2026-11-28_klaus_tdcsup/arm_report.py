"""Run the pinned report command of one arm phase of the upper-state control U and record how it ended.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsup/arm_report.py neg|pos <release>

Starts the original command, unchanged, as a subprocess from manuscript/code/ping:
    ../.venv/bin/python r1_tdcsup_report.py --report <phase> --release <release> --output ../../../notes/2026-11-28_klaus_tdcsup/<phase>/analysis_report.json
keeps its standard output and error in <phase>/logs/report_<release>.stdout, and writes <phase>_report_run.json next to this file with
the command, the exit code, the clock times, the hash of the report script and, if the command wrote one, the hash of the report.
This file adds nothing to the report and replaces nothing in it; the exit code of this script is that of the pinned command.
"""
import hashlib, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); PING = os.path.join(ROOT, "manuscript", "code", "ping")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    phase, release = sys.argv[1:3]; assert phase in ("neg", "pos")
    out = f"../../../notes/2026-11-28_klaus_tdcsup/{phase}/analysis_report.json"; cmd = ["../.venv/bin/python", "r1_tdcsup_report.py", "--report", phase, "--release", release, "--output", out]
    logp = os.path.join(HERE, phase, "logs", f"report_{release}.stdout"); os.makedirs(os.path.dirname(logp), exist_ok=True); rp = os.path.join(HERE, phase, "analysis_report.json")
    assert not os.path.exists(rp), "a report of this phase exists already; it is not overwritten here"
    script = sha(os.path.join(PING, "r1_tdcsup_report.py")); t0 = time.time(); started = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    with open(logp, "w") as fh:
        code = subprocess.run(cmd, cwd=PING, stdout=fh, stderr=subprocess.STDOUT).returncode
    rec = dict(phase=phase, release=release, command=" ".join(cmd), cwd="manuscript/code/ping", exit_code=code, started=started, ended=time.strftime("%Y-%m-%d %H:%M:%S %Z"), seconds=round(time.time() - t0, 1),
               report_script_sha256=script, report_script_sha256_after=sha(os.path.join(PING, "r1_tdcsup_report.py")), log=os.path.relpath(logp, ROOT),
               report=(os.path.relpath(rp, ROOT) if os.path.exists(rp) else None), report_sha256=(sha(rp) if os.path.exists(rp) else None),
               report_md_sha256=(sha(rp[:-5] + ".md") if os.path.exists(rp[:-5] + ".md") else None))
    json.dump(rec, open(os.path.join(HERE, f"{phase}_report_run.json"), "w"), indent=1); print(json.dumps(rec)); sys.exit(code)


if __name__ == "__main__":
    main()
