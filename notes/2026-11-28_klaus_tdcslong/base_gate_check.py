"""Evaluates the launch gate of phase base read only and writes base_gate_check.json. It releases nothing and starts nothing: no ledger is
opened, no case file is written, no process is started, and the block folder base/ is only read.

The gate is the launcher's own. The statements of r1_tdcslong_run.run_main from its first statement to the refusal
`if bad: raise RuntimeError("launch refused: ...")` are taken from the source of the imported launcher by its syntax tree and
executed in the launcher's namespace with the arguments of a first launch of the phase (kind production, phase base, the queue
hash of the plan, no resume). These statements read the manifest, the queue and the configuration, rebuild the cases, evaluate
launch_problems (pins, frozen sources, the four sources, coordinator, queue, gates, runtime, configuration, and the four
evidence files), ask for other simulation workers, read the ledger by ledger_state and the budget by attempt_budget. They
write nothing; the script checks that they call no name of FORBIDDEN (the ledger class, the coordinator, the writing and
removing functions) and open files with a path alone, and it compares the files of base/ before and after the evaluation.

There is no release. The release argument is the placeholder RELEASE; it enters only the reading of the ledger and of its
budget, and the phase has no ledger. A launch needs Kaiti's release, which names a commit and the hash of the queue, and the
conditions of the machine at that time; the conditions that are no part of the launcher's gate are recorded here under
`machine`, as the state at the time of this evaluation, and are no verdict on a later launch.

    cd manuscript/code/ping && ../.venv/bin/python ../../../notes/2026-11-28_klaus_tdcslong/base_gate_check.py
"""
import ast, hashlib, inspect, json, os, subprocess, sys, textwrap, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); CODE = os.path.join(ROOT, "manuscript", "code", "ping"); PHASE = "base"; RELEASE = "unreleased"
FORBIDDEN = ("Ledger", "run_block", "schedule", "dump", "write_canon", "makedirs", "Popen", "rename", "replace", "remove", "rmtree", "_write")   # names that the extracted statements must not call


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def gate_statements(fn):
    """The statements of a function from its first statement after the docstring to the statement `if bad: raise ...`, which is not
    included, as (list of statements, source lines of the first and last one)."""
    f = ast.parse(textwrap.dedent(inspect.getsource(fn))).body[0]; first = inspect.getsourcelines(fn)[1]; body = f.body[1:] if (isinstance(f.body[0], ast.Expr) and isinstance(getattr(f.body[0], "value", None), ast.Constant)) else f.body; out = []
    for st in body:
        if isinstance(st, ast.If) and isinstance(st.test, ast.Name) and st.test.id == "bad" and len(st.body) == 1 and isinstance(st.body[0], ast.Raise):
            return f, out, (first + out[0].lineno - 1, first + out[-1].end_lineno - 1)
        out.append(st)
    raise SystemExit("the refusal `if bad: raise` was not found in run_main: the gate cannot be evaluated by this script")


if __name__ == "__main__":
    sys.path.insert(0, CODE)
    import r1_tdcslong_run as R
    import r1_tdcsdose as dd
    D = R.PHASE_DIR[PHASE]; mp = os.path.join(D, "manifest.json"); qp = os.path.join(D, "queue.json"); lp = os.path.join(D, "ledger.json")
    if not (os.path.isfile(mp) and os.path.isfile(qp)):
        raise SystemExit("phase base is not planned: base/manifest.json or base/queue.json is absent")
    before = {f: (os.path.getsize(os.path.join(dp, f)), os.stat(os.path.join(dp, f)).st_mtime_ns) for dp, _, fs in os.walk(D) for f in fs}; entries_before = sorted(os.listdir(D)); man = json.load(open(mp)); queue_sha = sha(qp)
    f, stmts, lines = gate_statements(R.run_main); called = sorted({n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", "") for st in stmts for n in ast.walk(st) if isinstance(n, ast.Call)}); forbidden = sorted(set(called) & set(FORBIDDEN))
    opens = [n for st in stmts for n in ast.walk(st) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "open"]
    if forbidden or any(len(n.args) != 1 or n.keywords for n in opens):          # a file is opened with its path alone, that is, for reading
        raise SystemExit(f"the statements of the gate call {forbidden} or open a file with a mode: they are not evaluated")
    g = ast.FunctionDef(name="gate_of_run_main", args=f.args, body=stmts + [ast.Return(value=ast.Call(func=ast.Name(id="locals", ctx=ast.Load()), args=[], keywords=[]))], decorator_list=[], returns=None, type_comment=None, type_params=[])
    mod = ast.Module(body=[g], type_ignores=[]); ast.fix_missing_locations(mod); ns = {}; exec(compile(mod, "<gate of run_main>", "exec"), R.__dict__, ns); t = time.time()
    loc = ns["gate_of_run_main"]("production", PHASE, RELEASE, queue_sha)
    after = {f_: (os.path.getsize(os.path.join(dp, f_)), os.stat(os.path.join(dp, f_)).st_mtime_ns) for dp, _, fs in os.walk(D) for f_ in fs}; bad = list(loc["bad"]); need = man["gates"]["min_free_gb"]; free = float(R.s3b.free_gb())
    try:
        level = dd.mem_level()
    except Exception as e:
        level = repr(e)
    power = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True); scratch = R.lg.SCRATCH; chains = sorted(os.listdir(scratch)) if os.path.isdir(scratch) else []
    pins_now = R.lg.pins(); gates, gpr = R.load_gates("production", pins_now)
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(t)), phase=PHASE, release=RELEASE, release_note="no release exists; the placeholder enters only the reading of the ledger and of its budget, and the phase has no ledger",
               git_head=subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip(), launcher_sha256=sha(os.path.join(CODE, "r1_tdcslong_run.py")), sources=R.source_hashes(),
               gate=dict(function="r1_tdcslong_run.run_main", source_lines=list(lines), statements=len(stmts), calls=called, forbidden_calls=forbidden, extracted="the statements of run_main before its refusal, executed in the launcher's namespace; nothing else of run_main runs"),
               manifest_sha256=sha(mp), queue_sha256=queue_sha, manifest_queue_sha256=man["queue_sha256"], queue_records=len(loc["cases"]), queue_equals_the_rebuilt_cases=bool(loc["cases"] == loc["cases_now"]),
               launch_problems=bad, other_workers=loc["workers"], ledger=dict(exists=os.path.exists(lp), attempts_of_this_release=loc["n_att"], problems=loc["lpr"], accepted=loc["accepted"]),
               budget=dict(budget_s=loc["budget"], spent_s=loc["spent"], problems=loc["bpr"], record_estimate_s=man["gates"]["est_record_s"]), gates=dict(problems=gpr, sha256=sha(R.GATES["production"]), manifest_gates_sha256=man.get("gates_sha256"), provenance=man.get("gates_provenance")),
               evidence=R.evidence_problems(pins_now, R.source_hashes(), True), pass_gate=bool(not bad),
               machine=dict(note="state at the time of this evaluation; no part of the launcher's gate before the block opens, and no verdict on a later launch", free_gb=free, free_gb_required_per_running_record=need, free_gb_required_for_two_workers=2 * need,
                            disk_enough_for_two_workers=bool(free >= 2 * need), memory_level=level, memory_level_second_start=man["runtime"]["guards"]["memory_level_second_start"], memory_level_runtime=man["runtime"]["guards"]["memory_level_runtime"],
                            power=(power.stdout.splitlines()[0] if power.returncode == 0 and power.stdout.strip() else None), fixture_permission_present=os.path.exists(os.path.join(HERE, "FIXTURES_ALLOWED")),
                            production_scratch_root=os.path.relpath(scratch, ROOT), production_scratch_entries=chains, production_scratch_entries_of_this_queue=sorted(set(chains) & {c["id"] for c in loc["cases"]})),
               block_folder=dict(entries=entries_before, files_unchanged_by_this_evaluation=bool(before == after), entries_unchanged=bool(entries_before == sorted(os.listdir(D))), ledger_absent=not os.path.exists(lp), cases_folder_absent=not os.path.isdir(os.path.join(D, "cases"))),
               launch_command=man["launch"].replace("<queue-sha256>", queue_sha), launch_command_note="<release-commit> is the commit of Kaiti's release; this evaluation releases nothing")
    json.dump(out, open(os.path.join(HERE, "base_gate_check.json"), "w"), indent=1, default=str)
    print(json.dumps({k: out[k] for k in ("created", "pass_gate", "launch_problems", "other_workers", "ledger", "budget", "evidence", "queue_records", "queue_equals_the_rebuilt_cases", "block_folder", "launch_command")}, indent=1, default=str)); print(json.dumps(out["machine"], indent=1, default=str))
    sys.exit(0 if out["pass_gate"] and out["block_folder"]["files_unchanged_by_this_evaluation"] else 1)
