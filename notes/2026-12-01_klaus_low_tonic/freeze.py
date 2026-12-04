"""Freeze record of the preparation of the lower-tonic extension: writes freeze.json in one command.

    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_low_tonic/freeze.py

The record holds the SHA-256 of the four new sources, of the five frozen sources they stand on, of the patches, of the launch files
and scripts of this folder, of the declared files (configuration, gates, queue and manifest of phase base) and of every evidence file; the
last commit that changed one of the new sources, patches, launch files or declared files (git); and the time (system clock). It
refuses while one of the frozen files of this record is untracked or has an uncommitted change, and while an evidence file names
other source hashes than the files on disk. readiness_build.py reads the record and writes the readiness note only if the files
still have these hashes. It imports no simulation module and writes only freeze.json.
"""
import hashlib, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); D = os.path.relpath(HERE, ROOT); PING = "manuscript/code/ping"
SOURCES = (f"{PING}/r1_tdcslow.py", f"{PING}/r1_tdcslow_run.py", f"{PING}/r1_tdcslow_check.py", f"{PING}/r1_tdcslow_report.py")
FROZEN = (f"{PING}/r1_tdcslong.py", f"{PING}/r1_tdcslong_check.py", f"{PING}/r1_tdcslong_run.py", f"{PING}/r1_tdcslong_report.py", f"{PING}/r1_tdcsdose_run.py")
PATCHES = (f"{D}/patches/r1_tdcslow_run.patch", f"{D}/patches/r1_tdcslow_check.patch", f"{D}/patches/phase_gate.patch", f"{D}/patches/phase_close.patch", f"{D}/patches/arm_plan_check.patch", f"{D}/patches/queue_admission_check.patch")
LAUNCH = (f"{D}/phase_gate.py",); DECLARED = (f"{D}/low_tonic_config.json", f"{D}/gates.json", f"{D}/base/queue.json", f"{D}/base/manifest.json")
SCRIPTS = (f"{D}/extension_recompute.py", f"{D}/identity_check.py", f"{D}/phase_gate_witness.py", f"{D}/phase_close.py", f"{D}/arm_plan_check.py", f"{D}/queue_admission_check.py", f"{D}/freeze.py", f"{D}/readiness_build.py")
EVIDENCE = (f"{D}/checks.json", f"{D}/fixture.json", f"{D}/run_witnesses.json", f"{D}/report_witness.json", f"{D}/report_static.json", f"{D}/identity_witness.json", f"{D}/identity_check.json", f"{D}/phase_gate_witness.json",
            f"{D}/reference_recompute.json", f"{D}/base_queue_admission_check.json", f"{D}/phase_gate_base_run_rehearsal.json")
TIMINGS = tuple(f"{D}/time_{k}.txt" for k in ("check", "fixture", "witness", "report_witness", "report_static", "identity", "plan_base", "identity_check"))      # the /usr/bin/time records of the runs
BOUND = ("checks.json", "fixture.json", "run_witnesses.json", "report_witness.json", "report_static.json", "identity_witness.json")     # evidence files that name the six bound sources of the launcher
sha = lambda p: hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()
git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout


def main():
    frozen_now = SOURCES + PATCHES + LAUNCH + DECLARED + SCRIPTS + TIMINGS; missing = [p for p in frozen_now + FROZEN + EVIDENCE if not os.path.isfile(os.path.join(ROOT, p))]
    if missing:
        sys.exit(f"refused: absent: {missing}")
    dirty = [ln for ln in git("status", "--short", "--", *(frozen_now + EVIDENCE)).splitlines() if ln.strip()]
    if dirty:
        sys.exit("refused: untracked or uncommitted: " + "; ".join(dirty))
    man = json.load(open(os.path.join(ROOT, f"{D}/base/manifest.json"))); src = man["sources"]; on_disk = {p: sha(p) for p in src}; off = [f for f in BOUND if json.load(open(os.path.join(HERE, f))).get("sources") != on_disk]
    if src != on_disk or off:
        sys.exit(f"refused: the manifest or an evidence file names other source hashes than the files on disk: {off or 'manifest'}")
    failing = [os.path.basename(p) for p in EVIDENCE if "rehearsal" not in p and json.load(open(os.path.join(ROOT, p))).get("pass_all") is not True]
    if failing:
        sys.exit(f"refused: evidence that did not pass: {failing}")
    out = dict(sources={p: sha(p) for p in SOURCES}, frozen_sources={p: sha(p) for p in FROZEN}, patches={p: sha(p) for p in PATCHES}, launch_files={p: sha(p) for p in LAUNCH}, declared={p: sha(p) for p in DECLARED}, scripts={p: sha(p) for p in SCRIPTS},
               evidence={p: sha(p) for p in EVIDENCE}, timings={p: sha(p) for p in TIMINGS}, bound_sources=on_disk, commit=git("log", "-1", "--format=%h", "--", *(SOURCES + PATCHES + LAUNCH + DECLARED)).strip(), head=git("rev-parse", "--short", "HEAD").strip(), time=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    json.dump(out, open(os.path.join(HERE, "freeze.json"), "w"), indent=1); print(json.dumps({k: (v if isinstance(v, str) else len(v)) for k, v in out.items()}, indent=1)); return out


if __name__ == "__main__":
    main()
