#!/usr/bin/env python3
"""Trial of launch_gate.py and of timed_launch.py with the real probes, against a stand-in audit. It starts nothing.

    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_gamma_sweep/gate_trial.py <folder outside the repository>

Before Kaiti's review no release audit exists, so the launch gate has no audit to read and would never have run before the night of the
launch. This trial writes a stand-in audit into the folder given, which must lie outside the repository. The stand-in pins the present
hashes of the files a release would pin and names HEAD as the release. The trial runs the gate on it as its own process, then runs
timed_launch.run twice in this process with its real probes of power, lid, processes and gate and with --dry-run: once with a due time
in the past, and once armed a few seconds before its due time, with the real clock, the real wait and the wrapper's own wait assertion.
In both runs the launch function is replaced by one that only records a call. The stand-in audit and the gate record are removed
afterwards, whatever happened: a stand-in that passes the gate must not stay where a launch could read it. The wrapper's evidence
files stay in the folder given and their content is copied into the record.

Writes gate_trial.json in this folder. The record shows that the gate and the wrapper run on the real state of the repository and of
the machine at that moment, and which conditions held then. It is no release: the stand-in is written by this script, and a pass or
a refusal here says nothing about Kaiti's review or about the state of the machine at the launch.
"""
import hashlib, json, os, signal, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); PING = os.path.join(ROOT, "manuscript", "code", "ping"); B = os.path.join(HERE, "sweep"); N = "notes/2026-12-01_klaus_gamma_sweep/"
PINNED = ["manuscript/code/ping/r1_tdcssweep.py", "manuscript/code/ping/r1_tdcssweep_run.py", "manuscript/code/ping/r1_tdcssweep_report.py", N + "launch_gate.py", N + "timed_launch.py"] + \
         [N + "sweep/" + n for n in ("manifest.json", "queue.json", "checks.json", "fixture.json", "initial_vectors.json", "report_witness.json", "run_witnesses.json", "recompute.json")] + [N + "timed_launch_witness.json", N + "freeze.json"]
LEAD_S = 6                                                                      # the second run of the wrapper is armed this long before its due time, to the second
CHECK_KEYS = ("name", "time", "ok", "command", "raw", "problems", "exit_code", "record_pass_all", "record_failed", "record_time", "not_simulation_processes")
GATE_KEYS = ("time", "pass_all", "conditions", "launch_problems", "other_workers", "tdcs_processes", "memory_level", "free_gb", "free_gb_required_per_record", "power", "pinned_changed_since_release", "pinned_modified_uncommitted",
             "pinned_untracked", "ledger_exists", "production_scratch_exists", "production_scratch_files", "fixture_flags", "guards", "tonic_levels_mv", "worker_pins", "queue_sha256", "manifest_sha256")


def sha(p):
    with open(p, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def main():
    out_dir = os.path.abspath(sys.argv[1]); assert not (out_dir + os.sep).startswith(ROOT + os.sep), "the folder of the stand-in audit must lie outside the repository"
    os.makedirs(out_dir, exist_ok=True); man = json.load(open(os.path.join(B, "manifest.json"))); q = man["queue_sha256"]; pins = {f: sha(os.path.join(ROOT, f)) for f in PINNED}
    head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip(); rec = os.path.join(HERE, "launch_gate_sweep.json"); ap = os.path.join(out_dir, "standin_audit_of_the_gate_trial.json")
    assert not os.path.exists(rec), "a gate record exists in this folder; the trial would overwrite it"
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), script=N + "gate_trial.py", script_sha256=sha(os.path.abspath(__file__)), gate_sha256=sha(os.path.join(HERE, "launch_gate.py")), wrapper_sha256=sha(os.path.join(HERE, "timed_launch.py")),
               head=head, release_named=head, queue_sha256=q, standin=dict(written_outside_the_repository=True, pins=pins, n=len(pins), keys=["release_pins", "pass_all", "phase", "queue_sha256"]),
               note="trial against a stand-in audit written by this script; no release, and nothing was started")
    called = []; before = set(os.listdir(out_dir))
    try:
        json.dump(dict(note="stand-in audit of gate_trial.py; not a release", phase="sweep", pass_all=True, queue_sha256=q, release_pins=pins), open(ap, "w"), indent=1)
        r = subprocess.run([sys.executable, os.path.join(HERE, "launch_gate.py"), "sweep", head, q, ap], capture_output=True, text=True, cwd=PING); G = json.load(open(rec)) if os.path.exists(rec) else None
        out["gate"] = dict(command="launch_gate.py sweep <HEAD> <queue-sha256> <stand-in audit>", exit_code=r.returncode, stdout=r.stdout.strip()[-600:], stderr=r.stderr.strip()[-1500:], record_written=G is not None,
                           failed=([k for k, v in G["conditions"].items() if not v] if G else None), queue_records=(len(G["queue_ids"]) if G else None), pins_mismatching=(G["release_pins"]["mismatches"] if G else None),
                           **({k: G[k] for k in GATE_KEYS} if G else {}))
        if G is not None:
            os.remove(rec)
        sys.path.insert(0, HERE); import timed_launch as TL
        args = TL.parser().parse_args(["--due", time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() - 60)), "--release", head, "--queue-sha", q, "--audit", ap, "--dry-run", "--no-wait-assertion"])
        code = TL.run(args, probes=dict(launch=lambda cmd, cwd: called.append(list(cmd))), evidence_dir=out_dir, argv=["gate_trial.py: timed_launch.run with the real probes, --dry-run, the launch function replaced"])
        new = sorted(set(os.listdir(out_dir)) - before - {os.path.basename(ap)}); ev = json.load(open(os.path.join(out_dir, new[-1]))) if new else None
        out["wrapper"] = dict(exit_code=code, dry_run=True, evidence_file_outside_the_repository=(new[-1] if new else None), refused=(ev or {}).get("refused"), launcher=(ev or {}).get("launcher"),
                              armed_after_the_due_time=(ev or {}).get("armed_after_the_due_time"), launcher_command=(ev or {}).get("launcher_command"),
                              checks=[{k: c.get(k) for k in CHECK_KEYS if k in c} for c in (ev or {}).get("checks", [])])
        if os.path.exists(rec):
            os.remove(rec)
        TL.REAL["launch"] = lambda cmd, cwd: called.append(list(cmd)); before = set(os.listdir(out_dir))   # second run: no probe is passed in, so the wrapper takes its real clock, sleep and wait assertion; its launch entry is the recorder
        args = TL.parser().parse_args(["--due", time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(time.time() + LEAD_S)), "--release", head, "--queue-sha", q, "--audit", ap, "--dry-run"])
        code = TL.run(args, probes=None, evidence_dir=out_dir, argv=["gate_trial.py: timed_launch.run armed before its due time, real clock, wait and wait assertion, --dry-run, the launch function replaced"])
        new = sorted(set(os.listdir(out_dir)) - before - {os.path.basename(ap)}); ev = json.load(open(os.path.join(out_dir, new[-1]))) if new else {}; wa = ev.get("wait_assertion") or {}
        held = subprocess.run(["ps", "-p", str(wa.get("pid")), "-o", "command="], capture_output=True, text=True).stdout.strip() if wa.get("pid") else ""
        if held == wa.get("command"):
            os.kill(wa["pid"], signal.SIGTERM)                                  # the assertion would end with this process; it is ended here so that nothing outlives the trial
        out["wrapper_armed_before_the_due_time"] = dict(exit_code=code, dry_run=True, evidence_file_outside_the_repository=(new[-1] if new else None), armed=ev.get("armed"), due_local=ev.get("due_local"), proceeded=ev.get("proceeded"),
                                                        armed_after_the_due_time=ev.get("armed_after_the_due_time"), waited_s=ev.get("waited_s"), late_by_s=ev.get("late_by_s"), wait_assertion=wa, wait_assertion_process_found=held,
                                                        wait_assertion_held=bool(held) and held == wa.get("command"), refused=ev.get("refused"), launcher=ev.get("launcher"), checks=[{k: c.get(k) for k in CHECK_KEYS if k in c} for c in ev.get("checks", [])])
    finally:
        for p in (ap, rec):
            if os.path.exists(p):
                os.remove(p)
    out["launch_function_called"] = bool(called); out["standin"]["removed"] = not os.path.exists(ap); out["gate_record_removed"] = not os.path.exists(rec); out["ledger_exists_after"] = os.path.exists(os.path.join(B, "ledger.json"))
    w2 = out.get("wrapper_armed_before_the_due_time") or {}
    out["ran_as_written"] = bool(out["gate"]["record_written"] and out["wrapper"]["checks"] and w2.get("checks") and w2.get("armed_after_the_due_time") is False and w2.get("wait_assertion_held") and not called and out["standin"]["removed"]
                                 and out["gate_record_removed"] and not out["ledger_exists_after"])
    json.dump(out, open(os.path.join(HERE, "gate_trial.json"), "w"), indent=1)
    print(json.dumps(dict(gate_exit=out["gate"]["exit_code"], gate_failed=out["gate"]["failed"], wrapper_exit=out["wrapper"]["exit_code"], wrapper_checks=[(c["name"], c["ok"]) for c in out["wrapper"]["checks"]],
                          wrapper_refused=(out["wrapper"]["refused"] or {}).get("condition"), second_run={k: w2.get(k) for k in ("exit_code", "armed", "due_local", "proceeded", "waited_s", "late_by_s", "wait_assertion_held")},
                          second_run_checks=[(c["name"], c["ok"]) for c in w2.get("checks", [])], launch_function_called=bool(called), ran_as_written=out["ran_as_written"]), indent=1))


if __name__ == "__main__":
    main()
