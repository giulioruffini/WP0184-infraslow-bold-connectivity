"""Runs the witnesses of the resume preflight on the launcher of commit 5e5220b, the preparation whose benchmark Kaiti accepted and whose
resume preflight she asked to repair before the confirmation is frozen (notes/2026-11-29_kaiti_tdcslong_review/admission_review.md,
notes/2026-11-29_kaiti_tdcslong_results/ACCEPTANCE.md): ledger_state of that launcher counts the opened and closed blocks and returns
every job_done identifier, without reading the ledger in order. No trajectory is integrated and no process is started. The old
launcher is read from git into a temporary folder and imported from there under another name; the witness functions are those
of the current file:
    resume     resume_witnesses of r1_tdcslong_run.py, called with the old launcher module: run_main of that launcher with the block
               function of the coordinator replaced by a recorder, on stand-in blocks, on the ledger of the benchmark, and on the
               block of the fixture that the coordinator closed after an interrupt and that run_main resumed. That block is a
               saved one, written by the fixture of the current sources; the script therefore runs after that fixture.
A row is one scenario of the witness. A refusal row is expected to fail on the old launcher when the old preflight does not have
the rule, and it then records which records the old launcher would have submitted instead. A control row (a resumable history, a
refusal by a rule that the old preflight already had, the unaltered ledgers) is expected to pass on both.
The script also evaluates the statements of the witness continuation_attempts of commit 5e5220b, unchanged, on the old and on the
current ledger_state, and records the assertion of that witness that no longer holds and why: its stand-in ledger accepts a record
by a job_done row without a job_start row and without an attempt number, which the current preflight refuses. The statements are
taken from the old source text and are checked to be part of it.
The other three sources (worker, check script, report) are the same files at 5e5220b and now; this is checked.
One adaptation makes the old module importable from the temporary folder and changes no row: its module constant HERE is set to the
code folder, where the frozen coordinator and the worker lie that it hashes and names.
Writes superseded_5e5220b/new_witnesses_on_5e5220b.json; the superseded folder is the place for evidence on the old sources.

    cd manuscript/code/ping && ../.venv/bin/python ../../../notes/2026-11-28_klaus_tdcslong/old_behavior_5e5220b.py
"""
import hashlib, importlib.util, json, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); CODE = os.path.join(ROOT, "manuscript", "code", "ping"); COMMIT = "5e5220b"
SOURCES = ("r1_tdcslong.py", "r1_tdcslong_check.py", "r1_tdcslong_run.py", "r1_tdcslong_report.py"); LAUNCHER = "r1_tdcslong_run.py"; OLD = os.path.join(HERE, "superseded_5e5220b"); OUT = os.path.join(OLD, "new_witnesses_on_5e5220b.json")
ADAPTATION = "HERE of the old launcher module set to the code folder, where the frozen coordinator and the worker lie that it hashes and names"
# the statements of the witness continuation_attempts in witness_main of commit 5e5220b (lp: a ledger path in an empty temporary folder)
EARLIER = ('L_ = rs.Ledger(lp); a0 = ledger_state(lp, "rel"); L_.add(kind="block_open", release="rel", attempt=1); a1 = ledger_state(lp, "rel"); L_.add(kind="job_done", job="x"); L_.add(kind="job_failed", job="y")',
           'L_.add(kind="block_done", release="rel", stopped="stopped after y"); a2 = ledger_state(lp, "rel"); a3 = ledger_state(lp, "other")',
           'a0 == (0, [], []) and a1[0] == 1 and a1[1] and a2 == (1, [], ["x"]) and a3[0] == 0 and a3[1]')


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def rows(d, prefix=""):
    """The rows of a witness result as {name: verdict}: every dictionary that carries the key ok and holds no further such dictionary."""
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            sub = rows(v, prefix + k + " / ")
            if sub:
                out.update(sub)
            elif "ok" in v:
                out[prefix + k] = bool(v["ok"])
    return out


def detail(d, names, prefix=""):
    """What the named rows recorded: the refusal or its absence, and what the coordinator would have received."""
    keep = ("refused", "reason", "reason_as_expected", "coordinator_calls", "submitted_instead", "attempt", "already_accepted", "submitted", "expected", "problems", "accepted", "attempts", "ledger_unchanged", "submitted_cases_unchanged", "problem")
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            if prefix + k in names:
                out[prefix + k] = {q: v[q] for q in keep if q in v}
            else:
                out.update(detail(v, names, prefix + k + " / "))
    return out


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod); return mod


def earlier_witness(m, rs):
    """The statements EARLIER on ledger_state of the launcher module m, in a fresh temporary folder. Returns the four states and the verdict of the assertion."""
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcslong_earlier_") as tmp:
        ns = dict(rs=rs, ledger_state=m.ledger_state, lp=os.path.join(tmp, "ledger.json")); exec(EARLIER[0], ns); exec(EARLIER[1], ns); ok = bool(eval(EARLIER[2], ns))
        return dict(empty=ns["a0"], open_block=ns["a1"], closed_block=ns["a2"], other_release=ns["a3"], assertion_holds=ok)


if __name__ == "__main__":
    t0 = time.time(); sys.path.insert(0, CODE); current = {f"manuscript/code/ping/{f}": sha(os.path.join(CODE, f)) for f in SOURCES}
    old = {f"manuscript/code/ping/{f}": hashlib.sha256(subprocess.run(["git", "show", f"{COMMIT}:manuscript/code/ping/{f}"], cwd=ROOT, capture_output=True, check=True).stdout).hexdigest() for f in SOURCES}
    same = sorted(f for f in current if current[f] == old[f]); differ = sorted(f for f in current if current[f] != old[f])
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcslong_5e5220b_") as tmp:
        b = subprocess.run(["git", "show", f"{COMMIT}:manuscript/code/ping/{LAUNCHER}"], cwd=ROOT, capture_output=True, check=True).stdout; open(os.path.join(tmp, LAUNCHER), "wb").write(b); text = b.decode()
        import r1_tdcslong_run as new_lr
        import r1_store as rs
        old_lr = load(os.path.join(tmp, LAUNCHER), "old_r1_tdcslong_run"); old_lr.HERE = new_lr.HERE
        statements_in_the_old_source = bool(all(s in text for s in EARLIER)); statements_in_the_current_source = bool(all(s in open(os.path.join(CODE, LAUNCHER)).read() for s in EARLIER))
        try:
            r_old = new_lr.resume_witnesses(m=old_lr); raised = None
        except Exception as e:
            r_old = {}; raised = repr(e)[:400]
        r_new = new_lr.resume_witnesses(); ew_old = earlier_witness(old_lr, rs); ew_new = earlier_witness(new_lr, rs)
    ro = rows(r_old); rn = rows(r_new); failing = sorted(k for k, v in ro.items() if not v); passing = sorted(k for k, v in ro.items() if v)
    # a refusal row that fails on the old launcher: the old run_main was not refused and called the coordinator; the records it would have submitted are recorded
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), commit=COMMIT, sources_of_the_commit=old, witness_sources=current, sources_equal_at_the_commit_and_now=same, sources_that_differ=differ, adaptation=ADAPTATION,
               scope="resume_witnesses of the current launcher, called with the launcher of this commit; no trajectory and no process; a row that passes here does not distinguish the old preflight from the current one: it is a control, or a rule that the old preflight already had",
               raised=raised, pass_on_the_old_launcher=bool(r_old.get("pass_")), pass_on_the_current_launcher=bool(r_new.get("pass_")), rows=len(ro), rows_failing=failing, rows_passing=passing, rows_of_the_current_run=len(rn),
               rows_failing_on_the_current_launcher=sorted(k for k, v in rn.items() if not v), same_rows_in_both_runs=bool(set(ro) == set(rn)), failing=detail(r_old, set(failing)),
               earlier_witness=dict(statements=list(EARLIER), statements_are_in_the_source_of_the_commit=statements_in_the_old_source, statements_are_in_the_current_source=statements_in_the_current_source, on_the_launcher_of_the_commit=ew_old, on_the_current_launcher=ew_new,
                                    reason="the stand-in ledger of that witness accepts the record x by a job_done row without a job_start row and without an attempt number; the current ledger_state reads the ledger by the attempt lineage, refuses that row and returns no identifier"),
               wall_s=time.time() - t0)
    out["pass_all"] = bool(raised is None and out["pass_on_the_current_launcher"] and not out["pass_on_the_old_launcher"] and failing and out["same_rows_in_both_runs"] and not out["rows_failing_on_the_current_launcher"] and differ == [f"manuscript/code/ping/{LAUNCHER}"]
                           and statements_in_the_old_source and ew_old["assertion_holds"] and not ew_new["assertion_holds"])
    json.dump(out, open(OUT, "w"), indent=1, default=str)
    print(json.dumps(dict(pass_all=out["pass_all"], raised=raised, rows=len(ro), failing=len(failing), passing=len(passing), same_rows=out["same_rows_in_both_runs"], sources_that_differ=differ, earlier_on_old=ew_old["assertion_holds"], earlier_on_new=ew_new["assertion_holds"],
                          closed_block_on_new=ew_new["closed_block"]), indent=1, default=str)); print("rows that pass on the launcher of", COMMIT); print("\n".join("  " + r for r in passing)); print("written", os.path.relpath(OUT, ROOT)); sys.exit(0 if out["pass_all"] else 1)
