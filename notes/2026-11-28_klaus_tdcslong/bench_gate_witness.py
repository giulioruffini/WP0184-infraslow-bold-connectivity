"""Witnesses of bench_gate.py with mocked reads: no process query, no git call, no simulation module, no file outside this folder.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcslong/bench_gate_witness.py

writes bench_gate_witness.json next to this file and exits 0 only if every row passes. The rows cover the helpers one by one (a read
that fails, times out or returns nothing; a process listing that is unknown; a scratch traversal error; an audit without an exact
pass_all or queue hash; a revision that does not resolve) and the whole evaluation on one synthetic set of inputs: the unaltered set
passes, and each single fault refuses the launch on the condition that names it. Two rows are controls of what is not a condition: a
failed or non-empty read of the release-to-HEAD difference leaves the gate passing and is recorded.
"""
import copy, hashlib, importlib.util, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); GATE = os.path.join(HERE, "bench_gate.py")
spec = importlib.util.spec_from_file_location("bench_gate", GATE); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
assert not any(m.startswith("r1_") for m in sys.modules), "the gate imported a simulation module at import time"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); ROWS = []


def row(group, name, got, want):
    ROWS.append(dict(group=group, name=name, want=want, got=got, pass_=bool(got == want)))


class Result:
    def __init__(self, code, out="", err=""):
        self.returncode = code; self.stdout = out; self.stderr = err


def runner(code=0, out="", err="", exc=None):
    def run(cmd, **kw):
        if exc is not None:
            raise exc
        return Result(code, out, err)
    return run


def unit():
    # a required read
    row("read", "exit status 0 is ok", G.checked(["x"], runner=runner(0, "a\n"))["ok"], True)
    row("read", "nonzero exit status is not ok", G.checked(["x"], runner=runner(1, "", "boom"))["ok"], False)
    row("read", "nonzero exit status with output is not ok", G.checked(["x"], runner=runner(2, "partial\n"))["ok"], False)
    row("read", "a timeout is not ok", G.checked(["x"], runner=runner(exc=subprocess.TimeoutExpired("x", 1)))["ok"], False)
    row("read", "a missing command is not ok", G.checked(["x"], runner=runner(exc=FileNotFoundError("x")))["ok"], False)
    # the process listing
    me = 500; quiet = "1 0 100 0:01 /sbin/launchd\n400 1 2000 0:10 /bin/zsh -c ../.venv/bin/python bench_gate.py && ../.venv/bin/python r1_tdcslong_run.py bench\n500 400 90000 0:01 python bench_gate.py\n600 1 300000 3:00 /usr/bin/python3 some_tool.py\n"
    ps = lambda out, ok=True: dict(ok=ok, out=out, error=None if ok else "exit status 1")
    row("listing", "failed query is unknown", G.inventory(ps("", ok=False), me)[0], None)
    row("listing", "failed query with stale output is unknown", G.inventory(ps(quiet, ok=False), me)[0], None)
    row("listing", "empty output is unknown", G.inventory(ps(""), me)[0], None)
    row("listing", "unparsable output is unknown", G.inventory(ps("garbage\nmore garbage\n"), me)[0], None)
    row("listing", "a listing without this process is unknown", G.inventory(ps(quiet), 777)[0], None)
    row("listing", "quiet machine: no worker; this process and its shell are not workers", G.inventory(ps(quiet), me)[0], [])
    w, _ = G.inventory(ps(quiet + "700 1 900000 5:00 /x/Python /repo/manuscript/code/ping/r1_tdcslong.py record case.json\n"), me)
    row("listing", "a python process naming r1_ is a worker", [x["pid"] for x in w], [700])
    w, _ = G.inventory(ps(quiet + "710 1 7000000 9:00 /x/python analysis.py\n"), me)
    row("listing", "a python process above 5 GB is a worker", [x["pid"] for x in w], [710])
    w, _ = G.inventory(ps(quiet + "720 1 2000 0:30 /usr/bin/time -l ../.venv/bin/x r1_tdcslong_run.py fixture\n"), me)
    row("listing", "any process naming r1_tdcs is a worker", [x["pid"] for x in w], [720])
    w, _ = G.inventory(ps(quiet + "730 1 2000 0:30 /bin/zsh -c ../.venv/bin/python r1_tdcsup.py check base\n"), me)
    row("listing", "a foreign shell naming python and r1_ is a worker", [x["pid"] for x in w], [730])
    w, _ = G.inventory(ps(quiet + "740 1 100 0:30 caffeinate -i ../.venv/bin/python r1_tdcslong_run.py bench\n"), me)
    row("listing", "a caffeinate holder alone is not a worker", w, [])
    # the scratch root
    def walk_err(root, onerror=None):
        onerror(PermissionError(13, "Permission denied", root + "/sub")); return iter(())
    def walk_files(root, onerror=None):
        return iter([(root, ["a"], ["f1", "f2"]), (root + "/a", [], ["f3"])])
    row("scratch", "absent root: no file, no error", G.scratch_files("/nowhere", exists=lambda p: False), (0, []))
    row("scratch", "three files counted", G.scratch_files("/s", walk=walk_files, exists=lambda p: True), (3, []))
    n, errs = G.scratch_files("/s", walk=walk_err, exists=lambda p: True); row("scratch", "a traversal error is reported, not counted as empty", (n, len(errs)), (0, 1))
    # the audit
    q = "c" * 64; good = dict(pass_all=True, queue_sha256=q, release_pins={"a/b.py": "1" * 64})
    row("audit", "valid audit", G.audit_problems(good, q), [])
    for name, a in (("pass_all absent", {k: v for k, v in good.items() if k != "pass_all"}), ("pass_all None", dict(good, pass_all=None)), ("pass_all the string true", dict(good, pass_all="true")),
                    ("pass_all the integer 1", dict(good, pass_all=1)), ("pass_all False", dict(good, pass_all=False)), ("queue hash absent", {k: v for k, v in good.items() if k != "queue_sha256"}),
                    ("queue hash None", dict(good, queue_sha256=None)), ("another queue hash", dict(good, queue_sha256="d" * 64)), ("no pins", dict(good, release_pins={})), ("pins not a map", dict(good, release_pins=["a"])),
                    ("a pin that is not a SHA-256", dict(good, release_pins={"a/b.py": "xyz"})), ("audit not an object", ["x"])):
        row("audit", name + " is refused", bool(G.audit_problems(a, q)), True)
    row("audit", "a released queue hash that is not a SHA-256 is refused", bool(G.audit_problems(good, "short")), True)
    # the revision
    row("revision", "failed lookup resolves to nothing", G.resolve(dict(ok=False, out="", error="exit status 128")), None)
    row("revision", "failed lookup with output resolves to nothing", G.resolve(dict(ok=False, out="a" * 40 + "\n")), None)
    row("revision", "empty output resolves to nothing", G.resolve(dict(ok=True, out="\n")), None)
    row("revision", "an abbreviated name in the output resolves to nothing", G.resolve(dict(ok=True, out="c789abd\n")), None)
    row("revision", "a full commit name resolves", G.resolve(dict(ok=True, out="a" * 40 + "\n")), "a" * 40)


def inputs():
    """One synthetic, valid set of inputs of evaluate()."""
    q = "c" * 64; mp = "notes/x/bench/manifest.json"; pins = {"code/a.py": "1" * 64, "code/b.py": "2" * 64, mp: "3" * 64, "notes/y/records/r.npz": "4" * 64}; ok = lambda out: dict(ok=True, out=out, error=None, cmd="mock")
    listing = "1 0 100 0:01 /sbin/launchd\n400 1 2000 0:10 /bin/zsh -c gate && launcher\n500 400 90000 0:01 python bench_gate.py\n"
    return dict(release="abc1234", queue_sha=q, audit_path="notes/k/audit.json", audit_sha256="9" * 64, audit=dict(pass_all=True, queue_sha256=q, release_pins=pins), disk_hashes=dict(pins), me=500,
                time="2026-01-01 00:00:00 UTC", t=0.0, ps=ok(listing), status=ok("?? notes/y/records/r.npz\n"), power=ok("Now drawing from 'AC Power'\n -InternalBattery-0 100%\n"), release_read=ok("a" * 40 + "\n"),
                head_read=ok("b" * 40 + "\n"), diff=ok(""), scratch_path="scratch/fit", scratch=(0, []), flags={"f1": False, "f2": False},
                launcher=dict(queue_sha256=q, manifest_sha256="3" * 64, manifest_queue_sha256=q, manifest_path=mp, queue_ids=["u", "r"], sources={"s.py": "5" * 64}, worker_pins=118, launch_problems=[], other_workers=[],
                              ledger=dict(exists=False, attempts_of_this_release=0, problems=[], accepted=[]), budget=dict(budget_s=9000.0, spent_s=0.0, problems=[]), memory_level=57, memory_level_second_start=35,
                              free_gb=600.0, min_free_gb=72.7, workers=2, gates=dict(est_record_s=4500.0, block_ceiling_s=9000.0, min_free_gb=72.7), runtime=dict(workers=2)))


def whole():
    base = inputs(); r = G.evaluate(copy.deepcopy(base)); row("whole", "valid inputs pass", (r["pass_all"], [k for k, v in r["conditions"].items() if not v]), (True, []))
    bad = lambda out="", error="exit status 1": dict(ok=False, out=out, error=error, cmd="mock"); ok = lambda out: dict(ok=True, out=out, error=None, cmd="mock")
    def fault(name, change, conds):
        I = copy.deepcopy(base); change(I); r = G.evaluate(I); failed = sorted(k for k, v in r["conditions"].items() if not v)
        row("whole", name, (r["pass_all"], failed), (False, sorted(conds)))
    def control(name, change, check):
        I = copy.deepcopy(base); change(I); r = G.evaluate(I); row("whole", name, (r["pass_all"], check(r)), (True, True))
    L = lambda I: I["launcher"]
    fault("process query fails", lambda I: I.update(ps=bad()), ["process_listing_known", "no_other_worker"])
    fault("process query fails but returns a stale listing", lambda I: I.update(ps=bad(out=base["ps"]["out"])), ["process_listing_known", "no_other_worker"])
    fault("process query returns nothing", lambda I: I.update(ps=ok("")), ["process_listing_known", "no_other_worker"])
    fault("process listing lacks this process", lambda I: I.update(me=999), ["process_listing_known", "no_other_worker"])
    fault("a worker in the checked listing", lambda I: I.update(ps=ok(base["ps"]["out"] + "700 1 900000 5:00 /x/Python /r/r1_tdcslong.py record c.json\n")), ["no_other_worker"])
    fault("a worker reported by the frozen call only", lambda I: L(I).update(other_workers=[dict(pid=7)]), ["no_other_worker"])
    fault("tracked-status query fails", lambda I: I.update(status=bad()), ["no_pinned_tracked_file_modified"])
    fault("a tracked pinned file is modified", lambda I: I.update(status=ok(" M code/a.py\n?? notes/y/records/r.npz\n")), ["no_pinned_tracked_file_modified"])
    fault("power query fails", lambda I: I.update(power=bad()), ["mains"])
    fault("power query returns nothing", lambda I: I.update(power=ok("")), ["mains"])
    fault("on battery", lambda I: I.update(power=ok("Now drawing from 'Battery Power'\n")), ["mains"])
    fault("the release does not resolve", lambda I: I.update(release_read=bad(error="exit status 128: fatal: Needed a single revision")), ["release_is_a_commit"])
    fault("HEAD does not resolve", lambda I: I.update(head_read=bad()), ["release_is_a_commit"])
    fault("audit pass_all None", lambda I: I["audit"].update(pass_all=None), ["audit_usable"])
    fault("audit pass_all absent", lambda I: I["audit"].pop("pass_all"), ["audit_usable"])
    fault("audit queue hash absent", lambda I: I["audit"].pop("queue_sha256"), ["audit_usable"])
    fault("audit names another queue", lambda I: I["audit"].update(queue_sha256="d" * 64), ["audit_usable"])
    fault("audit without pins", lambda I: I["audit"].update(release_pins={}), ["audit_usable", "pins_match", "manifest_pinned"])
    fault("a pinned file changed on disk", lambda I: I["disk_hashes"].update({"code/a.py": "e" * 64}), ["pins_match"])
    fault("a pinned file is missing", lambda I: I["disk_hashes"].update({"code/b.py": "missing"}), ["pins_match"])
    fault("the manifest is not the pinned one", lambda I: L(I).update(manifest_sha256="f" * 64), ["manifest_pinned"])
    fault("the released queue hash is not that of the queue file", lambda I: I.update(queue_sha="d" * 64), ["audit_usable", "queue_is_released"])
    fault("the queue file differs from the manifest", lambda I: L(I).update(manifest_queue_sha256="d" * 64), ["queue_is_released"])
    fault("the launcher's own gate lists a problem", lambda I: L(I).update(launch_problems=["pin changed: x"]), ["file_gate_clean"])
    fault("an earlier attempt of the release", lambda I: L(I)["ledger"].update(attempts_of_this_release=1), ["no_earlier_attempt"])
    fault("a ledger problem", lambda I: L(I)["ledger"].update(problems=["ledger of another release"]), ["no_earlier_attempt"])
    fault("the budget is spent", lambda I: L(I)["budget"].update(spent_s=9000.0), ["budget_available"])
    fault("scratch traversal error", lambda I: I.update(scratch=(0, ["PermissionError: [Errno 13]"])), ["production_scratch_readable", "production_scratch_empty"])
    fault("files in the scratch root", lambda I: I.update(scratch=(3, [])), ["production_scratch_empty"])
    fault("a fixture permission is granted", lambda I: I["flags"].update(f2=True), ["fixture_permissions_withdrawn"])
    fault("memory level below the second-start level", lambda I: L(I).update(memory_level=20), ["memory"])
    fault("memory level unknown", lambda I: L(I).update(memory_level=None), ["memory"])
    fault("free disk below the requirement of two workers", lambda I: L(I).update(free_gb=100.0), ["disk"])
    control("control: the difference read fails; the gate passes and records the failure", lambda I: I.update(diff=bad()), lambda r: r["pinned_changed_since_release"] is None and r["reads"]["diff"]["ok"] is False)
    control("control: a pinned file differs between the release and HEAD in git; the gate passes and lists it", lambda I: I.update(diff=ok("notes/x/bench/manifest.json\n")), lambda r: r["pinned_changed_since_release"] == ["notes/x/bench/manifest.json"])
    control("control: untracked pinned archives are listed and do not refuse", lambda I: None, lambda r: r["pinned_untracked"] == ["notes/y/records/r.npz"] and r["pinned_modified_uncommitted"] == [])


def main():
    unit(); whole(); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), gate="notes/2026-11-28_klaus_tdcslong/bench_gate.py", gate_sha256=sha(GATE), witness_sha256=sha(os.path.abspath(__file__)),
                                 rows=ROWS, n=len(ROWS), passed=sum(r["pass_"] for r in ROWS), pass_all=all(r["pass_"] for r in ROWS),
                                 scope="mocked reads only: no process query, no git call, no simulation module; the live reads of gather() are exercised only by running the gate itself")
    json.dump(out, open(os.path.join(HERE, "bench_gate_witness.json"), "w"), indent=1, default=str)
    by = {}
    for r in ROWS:
        by.setdefault(r["group"], []).append(r["pass_"])
    print(json.dumps(dict(gate_sha256=out["gate_sha256"], rows=out["n"], passed=out["passed"], pass_all=out["pass_all"], groups={k: f"{sum(v)} of {len(v)}" for k, v in by.items()})))
    for r in ROWS:
        if not r["pass_"]:
            print("FAIL", r["group"], "|", r["name"], "| want", r["want"], "| got", r["got"])
    sys.exit(0 if out["pass_all"] else 1)


if __name__ == "__main__":
    main()
