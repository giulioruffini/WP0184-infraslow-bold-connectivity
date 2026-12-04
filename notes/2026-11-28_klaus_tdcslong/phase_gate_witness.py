"""Witnesses of phase_gate.py: mocked reads, and one real Git history in a temporary repository. No process query, no simulation module,
no trajectory, and no file of this repository other than phase_gate_witness.json is written.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcslong/phase_gate_witness.py

writes phase_gate_witness.json next to this file and exits 0 only if every row passes.

Mocked rows. The helpers of this gate one by one, on a mocked file tree and a recorded command runner (the entries of the scratch root;
a kept chain against the backup inventory; the command line; the commit to which the Git reads bind the audit; the name of a record;
the exit status), and the whole evaluation on synthetic inputs for the four cases: first launch and continuation attempt of phase base
and of phase arm. Each unaltered set passes; each fault refuses the launch on exactly the conditions listed for it. Rows named
"control" state what is accepted and must stay accepted. These rows test the conditions; they do not show that a history can occur.

Git history (history()). A temporary repository, written with Git itself, in which the sequence of a stop and its review occurs in
order: a release commit with the audit of the first launch; then a synthetic ledger of attempt 1 under that release, with one record
accepted and one stopped; then a second commit with a second audit, which names attempt 2 and the SHA-256 of that ledger. The gate's
own git_reads() and ledger_facts() run on this repository, the second with ledger_state, attempt_lineage, attempt_budget and
budget_spent of the launcher, taken from its source by syntax tree and executed without importing a simulation module. The rows show
that the audit of the first launch passes under the release commit, that the second audit under its own commit permits attempt 2 while
the release, the queue, the manifest and the budget spent stay those of the first launch, and that a wrong commit, a changed audit, a
wrong attempt, a changed ledger, an open block, a spent budget, another simulation release and a replayed authorization refuse. The
ledgers are synthetic: no record is computed. Machine, process and scratch inputs of these rows are the synthetic ones of inputs().

The helpers imported from bench_gate.py have their own witnesses (bench_gate_witness.json); here one row binds the file by its SHA-256.
"""
import ast, copy, hashlib, importlib.util, json, os, shutil, subprocess, sys, tempfile, time, types

HERE = os.path.dirname(os.path.abspath(__file__)); GATE = os.path.join(HERE, "phase_gate.py")
spec = importlib.util.spec_from_file_location("phase_gate", GATE); P = importlib.util.module_from_spec(spec); spec.loader.exec_module(P)
assert not any(m.startswith("r1_") for m in sys.modules), "the gate imported a simulation module at import time"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); ROWS = []; CASES = {}; HISTORY = {}
LAUNCHER = os.path.join(P.ROOT, "manuscript", "code", "ping", "r1_tdcslong_run.py"); PREFLIGHT = ("ledger_state", "attempt_lineage", "attempt_budget", "budget_spent", "finite_positive")


def row(group, name, got, want):
    ROWS.append(dict(group=group, name=name, want=want, got=got, pass_=bool(got == want)))


class Tree:
    """A mocked file tree: files {path: bytes}, empty folders, and paths whose listing, traversal or size read fails."""
    def __init__(self, files, dirs=(), fail_list=(), fail_walk=(), fail_size=()):
        self.files = dict(files); self.dirs = set(dirs); self.fail_list = set(fail_list); self.fail_walk = set(fail_walk); self.fail_size = set(fail_size)

    def isdir(self, p):
        return p in self.dirs or any(f.startswith(p + "/") for f in list(self.files) + list(self.dirs))

    def exists(self, p):
        return p in self.files or self.isdir(p)

    def listdir(self, p):
        if p in self.fail_list:
            raise PermissionError(13, "Permission denied", p)
        return sorted({f[len(p) + 1:].split("/")[0] for f in list(self.files) + list(self.dirs) if f.startswith(p + "/")})

    def walk(self, top, onerror=None):
        todo = [top]
        while todo:
            d = todo.pop(0)
            if d in self.fail_walk or d in self.fail_list:                      # os.walk reports a folder that it cannot list to onerror and goes on
                onerror(PermissionError(13, "Permission denied", d)); continue
            names = self.listdir(d); ds = [n for n in names if self.isdir(d + "/" + n)]; yield d, ds, [n for n in names if d + "/" + n in self.files]; todo += [d + "/" + n for n in ds]

    def getsize(self, p):
        if p in self.fail_size:
            raise OSError(5, "Input/output error", p)
        return self.files[p]

    def kw(self, *names):
        return {n: getattr(self, n) for n in names}


def unit():
    row("binding", "the helper file is the reviewed bench_gate.py", (P.HELPERS_OK, sha(P.HELPERS) == P.HELPERS_SHA256), (True, True))
    row("binding", "the gate names its own path", os.path.abspath(os.path.join(P.ROOT, P.GATE)) == os.path.abspath(GATE), True)
    # the entries of the scratch root
    S = "/s/fit"; se = lambda t: P.scratch_entries(S, **t.kw("exists", "listdir", "isdir", "walk", "getsize"))
    row("scratch", "absent root: no entry, no error", se(Tree({})), ([], []))
    row("scratch", "an existing, empty root: no entry, no error", se(Tree({}, dirs=[S])), ([], []))
    t = Tree({f"{S}/rec/chain/0_1/state.bin": 10, f"{S}/rec/chain/1_2/state.bin": 20, f"{S}/rec/record.json": 5, f"{S}/note.txt": 7}, dirs=[f"{S}/empty"])
    row("scratch", "a record folder with two committed intervals, an empty folder and a file",
        se(t), ([dict(name="empty", is_dir=True, files=0, bytes=0, committed_intervals=None), dict(name="note.txt", is_dir=False, files=1, bytes=7, committed_intervals=None),
                 dict(name="rec", is_dir=True, files=3, bytes=35, committed_intervals=2)], []))
    e, err = se(Tree({f"{S}/rec/record.json": 5}, fail_list=[S])); row("scratch", "a root that cannot be listed is an error, not an empty root", (e, len(err)), ([], 1))
    e, err = se(Tree({f"{S}/rec/chain/0_1/state.bin": 10}, fail_walk=[f"{S}/rec/chain"])); row("scratch", "a folder that cannot be traversed is an error", (len(e), len(err)), (1, 1))
    e, err = se(Tree({f"{S}/rec/record.json": 5}, fail_size=[f"{S}/rec/record.json"])); row("scratch", "a file whose size cannot be read is an error", (len(e), len(err)), (1, 1))
    e, err = se(Tree({f"{S}/rec/chain/0_1/state.bin": 10}, fail_list=[f"{S}/rec/chain"])); row("scratch", "a chain folder that cannot be listed is an error", (e[0]["committed_intervals"], len(err) >= 1), (None, True))
    # a kept chain against the inventory
    R = "/repo"; rel = "scratch/fit/bench_u"; inv = [dict(path=f"{rel}/chain/0_1/state.bin", bytes=10), dict(path=f"{rel}/record.json", bytes=5), dict(path="scratch/fit/bench_r/record.json", bytes=5)]
    ca = lambda t: P.chain_against_inventory(rel, inv, root=R, **t.kw("isdir", "walk", "getsize")); pick = lambda c: (c["present"], c.get("files"), c.get("inventory_files"), c.get("n_missing"), c.get("n_additional"), c.get("n_other_size"), len(c.get("errors") or []))
    good = {f"{R}/{rel}/chain/0_1/state.bin": 10, f"{R}/{rel}/record.json": 5}
    row("chain", "the files of the inventory, and only the entries under this folder are counted", pick(ca(Tree(good))), (True, 2, 2, 0, 0, 0, 0))
    row("chain", "an absent folder is absent, with the count of the inventory", pick(ca(Tree({}))), (False, None, 2, None, None, None, 0))
    row("chain", "a missing file", pick(ca(Tree({f"{R}/{rel}/record.json": 5}))), (True, 1, 2, 1, 0, 0, 0))
    row("chain", "an additional file", pick(ca(Tree(dict(good, **{f"{R}/{rel}/work/x.partial": 3})))), (True, 3, 2, 0, 1, 0, 0))
    row("chain", "a file of another size", pick(ca(Tree(dict(good, **{f"{R}/{rel}/record.json": 6})))), (True, 2, 2, 0, 0, 1, 0))
    row("chain", "a folder that cannot be traversed is an error", pick(ca(Tree(good, fail_walk=[f"{R}/{rel}/chain"])))[6], 1)
    row("chain", "a sibling folder whose name extends this one is not counted", P.chain_against_inventory("scratch/fit/bench", inv, root=R, **Tree(good).kw("isdir", "walk", "getsize"))["inventory_files"], 0)
    # the command line
    five = ["base", "aaaaaaa", "c" * 64, "notes/k/audit.json"]; arg = lambda *a: (lambda r: (r[0][:1], r[1], r[2], r[3] is None))(P.arguments(list(a)))
    row("arguments", "a first launch", arg("run", *five), (["run"], False, None, True))
    row("arguments", "a continuation attempt with its authorization commit", arg("resume", *five, "--authorization-commit", "eeeeeee"), (["resume"], False, "eeeeeee", True))
    row("arguments", "the authorization commit may precede the other arguments", arg("--authorization-commit", "eeeeeee", "resume", *five, "--rehearsal"), (["resume"], True, "eeeeeee", True))
    row("arguments", "a continuation attempt without an authorization commit is unusable", arg("resume", *five)[3], False)
    row("arguments", "a first launch with an authorization commit is unusable", arg("run", *five, "--authorization-commit", "eeeeeee")[3], False)
    row("arguments", "an authorization commit without its value is unusable", arg("resume", *five, "--authorization-commit")[3], False)
    row("arguments", "an authorization commit followed by another option is unusable", arg("resume", *five, "--authorization-commit", "--rehearsal")[3], False)
    row("arguments", "an authorization commit given twice is unusable", arg("resume", *five, "--authorization-commit", "eeeeeee", "--authorization-commit", "fffffff")[3], False)
    row("arguments", "four arguments are unusable", arg("run", *five[:3])[3], False)
    row("arguments", "an unknown mode or phase is unusable", [arg("launch", *five)[3], arg("run", "other", *five[1:])[3]], [False, False])
    # the commit to which the Git reads bind the audit
    seen = []; real = P.B.checked
    def recorder(cmd, **kw):
        seen.append(" ".join(cmd)); return dict(ok=True, out="", error=None, code=0, cmd=" ".join(cmd[:4]))
    P.B.checked = recorder
    try:
        def reads(mode, authorization):
            seen.clear(); g = P.git_reads(mode, "aaaaaaa", "notes/k/audit.json", {"code/a.py": "1" * 64}, authorization, cwd="/nowhere"); return g, list(seen)
        g, cmds = reads("run", None)
        row("git reads", "a first launch binds the audit to the release commit", (g["audit_bound_to"], "git rev-parse --verify aaaaaaa:notes/k/audit.json" in cmds, "authorization_read" in g, "ancestry" in g), ("release", True, False, False))
        g, cmds = reads("resume", "eeeeeee")
        row("git reads", "a continuation attempt binds the audit to the authorization commit and never to the release",
            (g["audit_bound_to"], "git rev-parse --verify eeeeeee:notes/k/audit.json" in cmds, any(c.startswith("git rev-parse --verify aaaaaaa:") for c in cmds)), ("authorization", True, False))
        row("git reads", "a continuation attempt resolves the authorization commit and asks whether the release is its ancestor",
            ("git rev-parse --verify eeeeeee^{commit}" in cmds, "git merge-base --is-ancestor aaaaaaa eeeeeee" in cmds, "git rev-parse --verify aaaaaaa^{commit}" in cmds), (True, True, True))
        g, cmds = reads("resume", None)
        row("git reads", "a continuation attempt without an authorization commit has three failed reads and none against the release",
            ([g[k]["ok"] for k in ("audit_in_commit", "authorization_read", "ancestry")], any(":notes/k/audit.json" in c for c in cmds), g["audit_bound_to"]), ([False, False, False], False, "authorization"))
        g, cmds = reads("run", "eeeeeee")
        row("git reads", "an authorization commit passed with a first launch does not move the binding from the release", (g["audit_bound_to"], "git rev-parse --verify aaaaaaa:notes/k/audit.json" in cmds, "authorization_read" in g), ("release", True, False))
        seen.clear(); g = P.git_reads("run", "aaaaaaa", "notes/k/audit.json", {}, None, cwd="/nowhere"); row("git reads", "without pins the status and difference reads are failed reads", (g["status"]["ok"], g["diff"]["ok"], any("status" in c or "diff" in c for c in seen)), (False, False, False))
    finally:
        P.B.checked = real
    # the record and the exit status
    row("record", "one record per call, named by attempt and time", P.record_name("run", "base", 1, "20261129-150000", False), "phase_gate_base_attempt1_20261129-150000.json")
    row("record", "an unknown attempt is named as unknown", P.record_name("resume", "arm", None, "20261129-150000", False), "phase_gate_arm_attemptX_20261129-150000.json")
    row("record", "a rehearsal has its own file for each phase and mode", [P.record_name("run", "base", 1, "20261129-150000", True), P.record_name("resume", "base", 2, "20261129-150000", True)],
        ["phase_gate_base_run_rehearsal.json", "phase_gate_base_resume_rehearsal.json"])
    row("exit", "status 0 only for a passing gate that is no rehearsal", [P.exit_code(True, False), P.exit_code(True, True), P.exit_code(False, False), P.exit_code(None, False), P.exit_code(1, False), P.exit_code("True", False)], [0, 1, 1, 1, 1, 1])


def inputs(mode="run", phase="base"):
    """One synthetic, valid set of inputs of evaluate() for a mode and a phase."""
    q = "c" * 64; mp = f"notes/x/{phase}/manifest.json"; pins = {"code/a.py": "1" * 64, "code/b.py": "2" * 64, mp: "3" * 64, P.GATE: "7" * 64, "notes/y/records/r.npz": "4" * 64}; ok = lambda out: dict(ok=True, out=out, error=None, cmd="mock")
    listing = "1 0 100 0:01 /sbin/launchd\n400 1 2000 0:10 /bin/zsh -c gate && launcher\n500 400 90000 0:01 python phase_gate.py\n"; ent = lambda name, files=662, k=110: dict(name=name, is_dir=True, files=files, bytes=1000, committed_intervals=k)
    chain = lambda: dict(present=True, files=662, bytes=30 * 10 ** 9, inventory_files=662, inventory_bytes=30 * 10 ** 9, n_missing=0, n_additional=0, n_other_size=0, first_missing=[], first_additional=[], errors=[])
    I = dict(mode=mode, phase=phase, release="aaaaaaa", queue_sha=q, audit_path="notes/k/audit.json", audit_sha256="9" * 64, audit=dict(pass_all=True, queue_sha256=q, release_pins=pins), disk_hashes=dict(pins), me=500,
             authorization=None, audit_bound_to="release", time="2026-01-01 00:00:00 UTC", t=0.0, gate_sha256="7" * 64, ps=ok(listing), status=ok("?? notes/y/records/r.npz\n"), power=ok("Now drawing from 'AC Power'\n -InternalBattery-0 100%\n"), release_read=ok("a" * 40 + "\n"),
             head_read=ok("b" * 40 + "\n"), diff=ok(""), audit_in_commit=ok("d" * 40 + "\n"), audit_on_disk=ok("d" * 40 + "\n"), scratch=dict(path="scratch/fit", entries=[ent("bench_r"), ent("bench_u")], errors=[]),
             inventory=dict(path="notes/b/inventory.json", sha256="8" * 64, status="ok", verified_ok=1324, verified_failed=0, files=1324, bytes=60 * 10 ** 9, created="2026-01-01", error=None),
             kept_chains=dict(bench_u=chain(), bench_r=chain()), flags=dict(f1=False, f2=False),
             launcher=dict(errors=[], queue_sha256=q, manifest_sha256="3" * 64, manifest_queue_sha256=q, manifest_path=mp, queue_ids=["rec_a", "rec_b", "rec_c"], sources={"s.py": "5" * 64}, worker_pins=118, launch_problems=[], other_workers=[],
                           ledger=dict(exists=False, sha256=None, attempts_of_this_release=0, problems=[], accepted=[], opens=[], closes=[], releases_in_ledger=[]),
                           binding=dict(manifest_sha="3" * 64, queue_sha=q, phase=phase, coordinator_sha256="6" * 64), budget=dict(budget_s=45000.0, spent_s=0.0, problems=[]), memory_level=57, memory_level_second_start=35,
                           free_gb=545.0, min_free_gb=60.0, workers=2, gates=dict(est_record_s=3744.0, min_free_gb=60.0), runtime=dict(workers=2), kept_chain_ids=["bench_u", "bench_r"], baselines=None))
    if mode == "resume":
        I["launcher"]["ledger"].update(exists=True, sha256="e" * 64, attempts_of_this_release=1, accepted=["rec_a"], closes=[dict(stopped="coordinator failure: KeyboardInterrupt()", wall_s=5000.0)], releases_in_ledger=["aaaaaaa"],
                                       opens=[dict(attempt=1, manifest_sha="3" * 64, queue_sha=q, phase=phase, pins_equal=True, sources_equal=True, coordinator_sha256="6" * 64, t0=1.0, already_accepted=0)])
        I["launcher"]["budget"].update(spent_s=5000.0); I["audit"].update(resume_attempt=2, ledger_sha256="e" * 64); I["scratch"]["entries"].append(ent("rec_b", files=30, k=13))
        I.update(authorization="eeeeeee", audit_bound_to="authorization", authorization_read=ok("e" * 40 + "\n"), ancestry=ok(""), audit_in_commit=ok("9" * 40 + "\n"), audit_on_disk=ok("9" * 40 + "\n"))
    if phase == "arm":
        bl = "notes/x/base/ledger.json"; bm = "notes/x/base/manifest.json"
        I["launcher"]["baselines"] = dict(problems=[], release="aaa1111", attempts=1, records=24, ids=24, ledger_path=bl, ledger_sha256="a1" * 32, manifest_path=bm, manifest_sha256="b2" * 32)
        for p, h in ((bl, "a1" * 32), (bm, "b2" * 32)):
            I["audit"]["release_pins"][p] = h; I["disk_hashes"][p] = h
    return I


def whole():
    bad = lambda out="", error="exit status 1": dict(ok=False, out=out, error=error, cmd="mock"); ok = lambda out: dict(ok=True, out=out, error=None, cmd="mock"); L = lambda I: I["launcher"]; led = lambda I: I["launcher"]["ledger"]
    ent = lambda name, d=True: dict(name=name, is_dir=d, files=3, bytes=10, committed_intervals=(2 if d else None))
    def fault(name, change, conds, mode="run", phase="base"):
        I = inputs(mode, phase); change(I); r = P.evaluate(I); row(f"{mode} {phase}", name, (r["pass_all"], sorted(k for k, v in r["conditions"].items() if v is not True)), (False, sorted(conds)))
    def control(name, change, check, mode="run", phase="base"):
        I = inputs(mode, phase); change(I); r = P.evaluate(I); row(f"{mode} {phase}", "control: " + name, (r["pass_all"], bool(check(r))), (True, True))
    def drop(I, path):
        I["audit"]["release_pins"].pop(path); I["disk_hashes"].pop(path)
    for mode in P.MODES:
        for phase in P.PHASES:
            r = P.evaluate(inputs(mode, phase)); CASES[f"{mode} {phase}"] = list(r["conditions"]); row(f"{mode} {phase}", "valid inputs pass", (r["pass_all"], [k for k, v in r["conditions"].items() if v is not True], r["attempt"]), (True, [], 2 if mode == "resume" else 1))
    # ---- first launch of phase base: every condition that does not depend on the mode or the phase
    fault("process query fails", lambda I: I.update(ps=bad()), ["process_listing_known", "no_other_worker"])
    fault("process query fails but returns a stale listing", lambda I: I.update(ps=bad(out=inputs()["ps"]["out"])), ["process_listing_known", "no_other_worker"])
    fault("process listing lacks this process", lambda I: I.update(me=999), ["process_listing_known", "no_other_worker"])
    fault("a worker in the checked listing", lambda I: I.update(ps=ok(I["ps"]["out"] + "700 1 900000 5:00 /x/Python /r/r1_tdcslong.py record c.json\n")), ["no_other_worker"])
    fault("a worker reported by the frozen call only", lambda I: L(I).update(other_workers=[dict(pid=7)]), ["no_other_worker"])
    fault("the frozen worker query raised", lambda I: L(I).update(other_workers=None, errors=["other_workers: OSError"]), ["launcher_reads_complete", "no_other_worker"])
    fault("tracked-status query fails", lambda I: I.update(status=bad()), ["no_pinned_tracked_file_modified"])
    fault("a tracked pinned file is modified", lambda I: I.update(status=ok(" M code/a.py\n?? notes/y/records/r.npz\n")), ["no_pinned_tracked_file_modified"])
    fault("power query fails", lambda I: I.update(power=bad()), ["mains"])
    fault("power query returns nothing", lambda I: I.update(power=ok("")), ["mains"])
    fault("on battery", lambda I: I.update(power=ok("Now drawing from 'Battery Power'\n")), ["mains"])
    fault("the release does not resolve", lambda I: I.update(release_read=bad(error="exit status 128: fatal: Needed a single revision")), ["release_is_a_commit"])
    fault("HEAD does not resolve", lambda I: I.update(head_read=bad()), ["release_is_a_commit"])
    fault("the release is named HEAD", lambda I: I.update(release="HEAD"), ["release_is_a_commit"])
    fault("the release is named by a branch", lambda I: I.update(release="main"), ["release_is_a_commit"])
    fault("the release is abbreviated to fewer than seven characters", lambda I: I.update(release="aaaaaa"), ["release_is_a_commit"])
    fault("the name of the release is not the beginning of the resolved commit", lambda I: I.update(release="aaaaaab"), ["release_is_a_commit"])
    fault("the release is not a string", lambda I: I.update(release=None), ["release_is_a_commit"])
    control("the full commit name is accepted as the release", lambda I: I.update(release="a" * 40), lambda r: r["release_commit"] == "a" * 40)
    fault("the audit file is not in the tree of the release", lambda I: I.update(audit_in_commit=bad(error="exit status 128: fatal: path does not exist in the release")), ["audit_is_in_the_release"])
    fault("the audit on disk differs from the audit of the release", lambda I: I.update(audit_on_disk=ok("e" * 40 + "\n")), ["audit_is_in_the_release"])
    fault("the audit on disk cannot be hashed", lambda I: I.update(audit_on_disk=bad()), ["audit_is_in_the_release"])
    fault("neither audit read succeeds", lambda I: I.update(audit_on_disk=bad(), audit_in_commit=bad()), ["audit_is_in_the_release"])
    fault("the audit of a first launch was read against another commit than the release", lambda I: I.update(audit_bound_to="authorization"), ["audit_is_in_the_release"])
    fault("an authorization commit is supplied with a first launch", lambda I: I.update(authorization="eeeeeee"), ["no_authorization_commit_on_a_first_launch"])
    fault("an authorization commit was resolved for a first launch", lambda I: I.update(authorization_read=ok("e" * 40 + "\n")), ["no_authorization_commit_on_a_first_launch"])
    fault("audit pass_all None", lambda I: I["audit"].update(pass_all=None), ["audit_usable"])
    fault("audit pass_all absent", lambda I: I["audit"].pop("pass_all"), ["audit_usable"])
    fault("audit pass_all the integer 1", lambda I: I["audit"].update(pass_all=1), ["audit_usable"])
    fault("audit queue hash absent", lambda I: I["audit"].pop("queue_sha256"), ["audit_usable"])
    fault("audit names another queue", lambda I: I["audit"].update(queue_sha256="d" * 64), ["audit_usable"])
    fault("audit without pins", lambda I: I["audit"].update(release_pins={}), ["audit_usable", "pins_match", "manifest_pinned", "gate_pinned"])
    fault("the audit is not a JSON object", lambda I: I.update(audit=["x"]), ["audit_usable", "pins_match", "manifest_pinned", "gate_pinned"])
    fault("the audit could not be read", lambda I: (I.update(audit=None), L(I).update(errors=["audit: FileNotFoundError"])), ["launcher_reads_complete", "audit_usable", "pins_match", "manifest_pinned", "gate_pinned"])
    fault("a pinned file changed on disk", lambda I: I["disk_hashes"].update({"code/a.py": "e" * 64}), ["pins_match"])
    fault("a pinned file is missing", lambda I: I["disk_hashes"].update({"code/b.py": "missing"}), ["pins_match"])
    fault("the manifest is not the pinned one", lambda I: L(I).update(manifest_sha256="f" * 64), ["manifest_pinned"])
    fault("the manifest is absent", lambda I: L(I).update(manifest_sha256=None, errors=["manifest: FileNotFoundError"]), ["launcher_reads_complete", "manifest_pinned"])
    fault("the manifest is not among the pins", lambda I: drop(I, I["launcher"]["manifest_path"]), ["manifest_pinned"])
    fault("this gate is not among the pins", lambda I: drop(I, P.GATE), ["gate_pinned"])
    fault("this gate differs from the pinned gate", lambda I: I.update(gate_sha256="f" * 64), ["gate_pinned"])
    fault("the released queue hash is not that of the queue file", lambda I: I.update(queue_sha="d" * 64), ["audit_usable", "queue_is_released"])
    fault("the queue file differs from the manifest", lambda I: L(I).update(manifest_queue_sha256="d" * 64), ["queue_is_released"])
    fault("the queue file is absent", lambda I: L(I).update(queue_sha256=None), ["queue_is_released"])
    fault("the launcher's own gate lists a problem", lambda I: L(I).update(launch_problems=["pin changed: x"]), ["file_gate_clean"])
    fault("the launcher's own gate raised", lambda I: L(I).update(launch_problems=None, errors=["launch_problems: KeyError"]), ["launcher_reads_complete", "file_gate_clean"])
    fault("another read of the launcher raised", lambda I: L(I).update(errors=["model setup: RuntimeError"]), ["launcher_reads_complete"])
    fault("the budget is spent", lambda I: L(I)["budget"].update(spent_s=45000.0), ["budget_available"])
    fault("the launcher reports a budget problem", lambda I: L(I)["budget"].update(problems=["the elapsed budget of this release is spent"]), ["budget_available"])
    fault("the budget is unknown", lambda I: L(I).update(budget=None, errors=["attempt_budget: KeyError"]), ["launcher_reads_complete", "budget_available"])
    fault("the budget is not a finite number", lambda I: L(I)["budget"].update(spent_s=float("nan")), ["budget_available"])
    fault("the scratch root cannot be read", lambda I: I["scratch"].update(errors=["PermissionError: [Errno 13]"]), ["production_scratch_readable", "scratch_entries_allowed"])
    fault("another folder in the scratch root", lambda I: I["scratch"]["entries"].append(ent("stray")), ["scratch_entries_allowed"])
    fault("a file in the scratch root", lambda I: I["scratch"]["entries"].append(ent("notes.txt", d=False)), ["scratch_entries_allowed"])
    fault("a kept-chain name that is a file", lambda I: I["scratch"]["entries"].__setitem__(0, ent("bench_r", d=False)), ["scratch_entries_allowed"])
    fault("scratch_exceptions is not a list of names", lambda I: I["audit"].update(scratch_exceptions="bench_u"), ["scratch_entries_allowed"])
    fault("scratch_exceptions holds a value that is no name", lambda I: I["audit"].update(scratch_exceptions=["bench_u", 3]), ["scratch_entries_allowed"])
    fault("an exception that names another entry does not cover a stray folder", lambda I: (I["scratch"]["entries"].append(ent("stray")), I["audit"].update(scratch_exceptions=["other"])), ["scratch_entries_allowed"])
    control("an entry named in scratch_exceptions is accepted and recorded", lambda I: (I["scratch"]["entries"].append(ent("stray")), I["audit"].update(scratch_exceptions=["stray"])),
            lambda r: r["scratch_unexpected"] == [] and r["audit"]["scratch_exceptions"] == ["stray"] and any(e["name"] == "stray" for e in r["scratch_entries"]))
    control("a file named in scratch_exceptions is accepted", lambda I: (I["scratch"]["entries"].append(ent("notes.txt", d=False)), I["audit"].update(scratch_exceptions=["notes.txt"])), lambda r: r["scratch_unexpected"] == [])
    fault("a kept chain lacks a file of the backup", lambda I: I["kept_chains"]["bench_u"].update(n_missing=1, files=661), ["kept_chains_as_backed_up"])
    fault("a kept chain holds an additional file", lambda I: I["kept_chains"]["bench_u"].update(n_additional=1, files=663), ["kept_chains_as_backed_up"])
    fault("a file of a kept chain has another size", lambda I: I["kept_chains"]["bench_r"].update(n_other_size=1), ["kept_chains_as_backed_up"])
    fault("a kept chain could not be read", lambda I: I["kept_chains"]["bench_r"].update(errors=["PermissionError: [Errno 13]"]), ["kept_chains_as_backed_up"])
    fault("the backup inventory is unreadable", lambda I: (I.update(inventory=dict(path="notes/b/inventory.json", error="the backup inventory is absent or unreadable")), L(I).update(errors=["backup inventory: FileNotFoundError"])),
          ["launcher_reads_complete", "kept_chains_as_backed_up"])
    fault("the backup inventory records a failed verification", lambda I: I["inventory"].update(verified_failed=1), ["kept_chains_as_backed_up"])
    fault("the backup inventory is not marked complete", lambda I: I["inventory"].update(status="partial"), ["kept_chains_as_backed_up"])
    fault("the inventory holds files outside the kept chains", lambda I: I["inventory"].update(files=2000), ["kept_chains_as_backed_up"])
    fault("the inventory holds no file of a kept chain", lambda I: I["kept_chains"]["bench_u"].update(inventory_files=0, files=0), ["kept_chains_as_backed_up"])
    fault("the kept chains are unknown", lambda I: (L(I).update(kept_chain_ids=[], errors=["benchmark queue: FileNotFoundError"]), I.update(kept_chains={})), ["launcher_reads_complete", "kept_chains_as_backed_up", "scratch_entries_allowed"])
    control("a kept chain that is absent is recorded as absent", lambda I: (I["kept_chains"].update(bench_u=dict(present=False, inventory_files=662, inventory_bytes=30 * 10 ** 9)), I["scratch"]["entries"].pop(1)),
            lambda r: r["kept_chains"]["bench_u"]["present"] is False and [e["name"] for e in r["scratch_entries"]] == ["bench_r"])
    control("both kept chains absent and an empty scratch root", lambda I: (I["kept_chains"].update(bench_u=dict(present=False, inventory_files=662, inventory_bytes=1), bench_r=dict(present=False, inventory_files=662, inventory_bytes=1)),
                                                                             I["scratch"].update(entries=[])), lambda r: r["scratch_entries"] == [])
    fault("a fixture permission is granted", lambda I: I["flags"].update(f2=True), ["fixture_permissions_withdrawn"])
    fault("the fixture permissions are unknown", lambda I: I.update(flags={}), ["fixture_permissions_withdrawn"])
    fault("memory level below the second-start level", lambda I: L(I).update(memory_level=20), ["memory"])
    fault("memory level unknown", lambda I: L(I).update(memory_level=None, errors=["memory level: ValueError"]), ["launcher_reads_complete", "memory"])
    fault("the manifest declares no second-start level", lambda I: L(I).update(memory_level_second_start=None), ["memory"])
    fault("free disk below the requirement of two workers", lambda I: L(I).update(free_gb=100.0), ["disk"])
    fault("free disk unknown", lambda I: L(I).update(free_gb=None, errors=["free disk: OSError"]), ["launcher_reads_complete", "disk"])
    fault("the manifest declares no disk requirement", lambda I: L(I).update(min_free_gb=None), ["disk"])
    fault("the manifest declares no number of workers", lambda I: L(I).update(workers=None), ["disk"])
    fault("an unknown mode", lambda I: I.update(mode="launch"), ["arguments_valid"])
    fault("an unknown phase", lambda I: I.update(phase="other"), ["arguments_valid", "baselines_admitted", "baseline_block_pinned"])
    control("the difference read fails; the gate passes and records the failure", lambda I: I.update(diff=bad()), lambda r: r["pinned_changed_since_release"] is None and r["reads"]["diff"]["ok"] is False)
    control("a pinned file differs between the release and HEAD in git; the gate passes and lists it", lambda I: I.update(diff=ok("notes/x/base/manifest.json\n")), lambda r: r["pinned_changed_since_release"] == ["notes/x/base/manifest.json"])
    control("untracked pinned archives are listed and do not refuse", lambda I: None, lambda r: r["pinned_untracked"] == ["notes/y/records/r.npz"] and r["pinned_modified_uncommitted"] == [])
    # ---- first launch: the ledger and the audit of a first launch
    fault("a ledger lies in the phase folder", lambda I: led(I).update(exists=True, sha256="e" * 64), ["no_ledger"])
    fault("an earlier attempt of the release", lambda I: led(I).update(exists=True, attempts_of_this_release=1), ["no_ledger"])
    fault("a ledger problem", lambda I: led(I).update(problems=["the ledger holds blocks of another release: ['x']"]), ["no_ledger"])
    fault("the state of the ledger is unknown", lambda I: (led(I).update(attempts_of_this_release=None, problems=["the state of the ledger is unknown"]), L(I).update(errors=["ledger_state: ValueError"])), ["launcher_reads_complete", "no_ledger"])
    fault("the folder of a record of the queue lies in the scratch root", lambda I: I["scratch"]["entries"].append(ent("rec_a")), ["scratch_entries_allowed"])
    fault("the audit of a first launch carries a resume authorization", lambda I: I["audit"].update(resume_attempt=1), ["audit_is_for_a_first_launch"])
    fault("the audit of a first launch carries a ledger hash", lambda I: I["audit"].update(ledger_sha256="e" * 64), ["audit_is_for_a_first_launch"])
    # ---- continuation attempt of phase base
    R = dict(mode="resume"); three = ["authorization_is_a_commit", "authorization_follows_the_release", "audit_is_in_the_authorization_commit"]
    fault("no authorization commit", lambda I: I.update(authorization=None, authorization_read=bad(error="no authorization commit"), ancestry=bad(error="no authorization commit"), audit_in_commit=bad(error="no authorization commit")), three, **R)
    fault("the authorization commit does not resolve", lambda I: I.update(authorization_read=bad(error="exit status 128: fatal: Needed a single revision")), three, **R)
    fault("the authorization commit was not read", lambda I: I.pop("authorization_read"), three, **R)
    fault("the authorization commit is named HEAD", lambda I: I.update(authorization="HEAD"), ["authorization_is_a_commit"], **R)
    fault("the authorization commit is named by a branch", lambda I: I.update(authorization="main"), ["authorization_is_a_commit"], **R)
    fault("the authorization commit is abbreviated to fewer than seven characters", lambda I: I.update(authorization="eeeeee"), ["authorization_is_a_commit"], **R)
    fault("the name of the authorization commit is not the beginning of the resolved commit", lambda I: I.update(authorization="eeeeeef"), ["authorization_is_a_commit"], **R)
    fault("the authorization commit is the release commit", lambda I: I.update(authorization="aaaaaaa", authorization_read=ok("a" * 40 + "\n")), ["authorization_follows_the_release"], **R)
    fault("the release commit is not an ancestor of the authorization commit", lambda I: I.update(ancestry=bad(error="exit status 1: ")), ["authorization_follows_the_release"], **R)
    fault("the ancestry read fails", lambda I: I.update(ancestry=bad(error="exit status 128: fatal: Not a valid commit name")), ["authorization_follows_the_release"], **R)
    fault("the ancestry was not read", lambda I: I.pop("ancestry"), ["authorization_follows_the_release"], **R)
    fault("the release does not resolve on a resume", lambda I: I.update(release_read=bad()), ["release_is_a_commit", "authorization_follows_the_release"], **R)
    fault("the audit file is not in the tree of the authorization commit", lambda I: I.update(audit_in_commit=bad(error="exit status 128: fatal: path does not exist in the commit")), ["audit_is_in_the_authorization_commit"], **R)
    fault("the audit on disk differs from the audit of the authorization commit", lambda I: I.update(audit_on_disk=ok("d" * 40 + "\n")), ["audit_is_in_the_authorization_commit"], **R)
    fault("the audit of a resume was read against the release commit", lambda I: I.update(audit_bound_to="release"), ["audit_is_in_the_authorization_commit"], **R)
    control("the full commit name is accepted as the authorization commit", lambda I: I.update(authorization="e" * 40), lambda r: r["authorization_commit"] == "e" * 40 and r["release_commit"] == "a" * 40, **R)
    control("both commits are recorded, and the conditions of a resume hold no binding of the audit to the release", lambda I: None,
            lambda r: (r["release"], r["authorization"], r["audit"]["bound_to"]) == ("aaaaaaa", "eeeeeee", "authorization") and "audit_is_in_the_release" not in r["conditions"], **R)
    fault("no ledger to resume", lambda I: led(I).update(exists=False, sha256=None, attempts_of_this_release=0, accepted=[], opens=[], closes=[]), ["ledger_resumable", "earlier_attempts_bound_to_this_manifest", "resume_authorized"], **R)
    fault("an attempt of the release is not closed", lambda I: led(I).update(problems=["an earlier block of this release is not closed in the ledger"], accepted=[]), ["ledger_resumable"], **R)
    fault("a completion row outside the attempt lineage", lambda I: led(I).update(problems=["the job_done row of rec_b lies outside every attempt of the ledger"], accepted=[]), ["ledger_resumable"], **R)
    fault("every record is accepted: nothing is left to run", lambda I: (led(I).update(accepted=["rec_a", "rec_b", "rec_c"]), I["scratch"]["entries"].pop()), ["ledger_resumable"], **R)
    fault("the queue is unknown", lambda I: (L(I).update(queue_ids=[], errors=["queue: FileNotFoundError"]), I["scratch"]["entries"].pop()), ["launcher_reads_complete", "ledger_resumable"], **R)
    fault("the state of the ledger is unknown on a resume", lambda I: (led(I).update(attempts_of_this_release=None, problems=["the state of the ledger is unknown"], accepted=[]), L(I).update(errors=["ledger_state: ValueError"])),
          ["launcher_reads_complete", "ledger_resumable", "earlier_attempts_bound_to_this_manifest", "resume_authorized"], **R)
    for what, change in (("another manifest", dict(manifest_sha="f" * 64)), ("another queue hash", dict(queue_sha="d" * 64)), ("another phase", dict(phase="other")), ("other worker pins", dict(pins_equal=False)),
                         ("other sources", dict(sources_equal=False)), ("another coordinator", dict(coordinator_sha256="f" * 64)), ("no manifest hash in its row", dict(manifest_sha=None))):
        fault(f"an earlier attempt was opened under {what}", lambda I, c=change: led(I)["opens"][0].update(c), ["earlier_attempts_bound_to_this_manifest"], **R)
    fault("the manifest was written again after the first attempt", lambda I: (L(I).update(manifest_sha256="f" * 64), L(I)["binding"].update(manifest_sha="f" * 64)), ["manifest_pinned", "earlier_attempts_bound_to_this_manifest"], **R)
    fault("the block_open rows do not match the number of attempts", lambda I: led(I).update(opens=[]), ["earlier_attempts_bound_to_this_manifest"], **R)
    fault("the ledger rows could not be read", lambda I: (led(I).update(opens=None, closes=None), L(I).update(errors=["ledger rows: JSONDecodeError"])), ["launcher_reads_complete", "earlier_attempts_bound_to_this_manifest"], **R)
    fault("the current manifest hash is unknown", lambda I: (L(I)["binding"].update(manifest_sha=None), led(I)["opens"][0].update(manifest_sha=None)), ["earlier_attempts_bound_to_this_manifest"], **R)
    fault("the audit carries no resume authorization", lambda I: I["audit"].pop("resume_attempt"), ["resume_authorized"], **R)
    fault("the audit authorizes the attempt that already ran", lambda I: I["audit"].update(resume_attempt=1), ["resume_authorized"], **R)
    fault("the audit authorizes a later attempt", lambda I: I["audit"].update(resume_attempt=3), ["resume_authorized"], **R)
    fault("the authorized attempt is not an integer", lambda I: I["audit"].update(resume_attempt=2.0), ["resume_authorized"], **R)
    fault("the authorized attempt is a string", lambda I: I["audit"].update(resume_attempt="2"), ["resume_authorized"], **R)
    fault("the audit carries no ledger hash", lambda I: I["audit"].pop("ledger_sha256"), ["resume_authorized"], **R)
    fault("the ledger changed after the review of the stop", lambda I: led(I).update(sha256="f" * 64), ["resume_authorized"], **R)
    fault("the folder of an accepted record lies in the scratch root", lambda I: I["scratch"]["entries"].append(ent("rec_a")), ["scratch_entries_allowed"], **R)
    fault("another folder in the scratch root on a resume", lambda I: I["scratch"]["entries"].append(ent("stray")), ["scratch_entries_allowed"], **R)
    fault("the budget of the release is spent by its closed blocks", lambda I: L(I)["budget"].update(spent_s=45000.0), ["budget_available"], **R)
    fault("a fixture permission is granted on a resume", lambda I: I["flags"].update(f1=True), ["fixture_permissions_withdrawn"], **R)
    control("the folder of a record not yet accepted, with its committed intervals, is accepted", lambda I: None, lambda r: [e["committed_intervals"] for e in r["scratch_entries"] if e["name"] == "rec_b"] == [13] and r["scratch_unexpected"] == [], **R)
    control("a record not yet accepted that has no scratch folder is accepted", lambda I: I["scratch"]["entries"].pop(), lambda r: r["ledger"]["unaccepted"] == 2, **R)
    control("a second stopped attempt is resumed as attempt 3", lambda I: (led(I).update(attempts_of_this_release=2, opens=led(I)["opens"] + [dict(led(I)["opens"][0], attempt=2)]), I["audit"].update(resume_attempt=3)), lambda r: r["attempt"] == 3, **R)
    # ---- phase arm
    A = dict(phase="arm"); bl = lambda I: I["launcher"]["baselines"]
    fault("the block of the baselines is not admitted", lambda I: bl(I).update(problems=["records not accepted in the ledger: ['x']"]), ["baselines_admitted"], **A)
    fault("the admission holds fewer records than the queue of the baselines", lambda I: bl(I).update(records=23), ["baselines_admitted"], **A)
    fault("the admission lists no problem list", lambda I: bl(I).update(problems=None), ["baselines_admitted"], **A)
    fault("the queue of the baselines is empty", lambda I: bl(I).update(records=0, ids=0), ["baselines_admitted"], **A)
    fault("the admission of the baselines raised", lambda I: L(I).update(baselines=None, errors=["admission of the baselines: FileNotFoundError"]), ["launcher_reads_complete", "baselines_admitted", "baseline_block_pinned"], **A)
    fault("the ledger of phase base is not among the pins", lambda I: drop(I, bl(I)["ledger_path"]), ["baseline_block_pinned"], **A)
    fault("the manifest of phase base is not among the pins", lambda I: drop(I, bl(I)["manifest_path"]), ["baseline_block_pinned"], **A)
    fault("the ledger of phase base changed after the audit", lambda I: (bl(I).update(ledger_sha256="f" * 64), I["disk_hashes"].update({bl(I)["ledger_path"]: "f" * 64})), ["pins_match", "baseline_block_pinned"], **A)
    fault("the ledger of phase base is absent", lambda I: (bl(I).update(ledger_sha256=None, problems=["absent in the block folder: ['ledger.json']"]), I["disk_hashes"].update({bl(I)["ledger_path"]: "missing"})),
          ["pins_match", "baselines_admitted", "baseline_block_pinned"], **A)
    fault("the folder of a record of the arm queue lies in the scratch root", lambda I: I["scratch"]["entries"].append(ent("rec_c")), ["scratch_entries_allowed"], **A)
    fault("a ledger lies in the folder of phase arm", lambda I: led(I).update(exists=True, sha256="e" * 64), ["no_ledger"], **A)
    fault("the baselines are not admitted on a resume of phase arm", lambda I: bl(I).update(problems=["a block that must have ended without a stop was stopped"]), ["baselines_admitted"], mode="resume", phase="arm")
    fault("the resume of phase arm is not authorized", lambda I: I["audit"].pop("resume_attempt"), ["resume_authorized"], mode="resume", phase="arm")

# ------------------------------------------------------------------ a real Git history in a temporary repository ------------------------
GIT_ID = dict(GIT_AUTHOR_NAME="witness", GIT_AUTHOR_EMAIL="witness@example.invalid", GIT_COMMITTER_NAME="witness", GIT_COMMITTER_EMAIL="witness@example.invalid", GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
COORD = "6" * 64; BUDGET = 45000.0; EST = 3744.0; BLOCK = "block"; A1 = "review/release_audit.json"; A2 = "review/resume_audit_attempt2.json"; A3 = "review/resume_audit_attempt3.json"; STOP = "coordinator failure: KeyboardInterrupt()"


def preflight():
    """ledger_state, attempt_lineage, attempt_budget, budget_spent and finite_positive of the launcher, taken from its source by syntax tree
    and executed with the standard os and json, numpy and a file hash: the launcher's own preflight and budget, without the import of
    a simulation module."""
    import numpy as np
    body = [n for n in ast.parse(open(LAUNCHER).read()).body if isinstance(n, ast.FunctionDef) and n.name in PREFLIGHT]; assert {n.name for n in body} == set(PREFLIGHT)
    env = dict(os=os, json=json, np=np, rc=types.SimpleNamespace(sha=sha)); exec(compile(ast.Module(body=body, type_ignores=[]), "<launcher preflight>", "exec"), env); return env


def git(repo, *args, n=0):
    """One Git command in a witness repository, with a fixed identity and the fixed time of commit number n, so that the history is the same in every run."""
    date = f"2026-01-01T00:00:{n:02d}+0000"; r = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True, env=dict(os.environ, GIT_AUTHOR_DATE=date, GIT_COMMITTER_DATE=date))
    assert r.returncode == 0, (args, r.stderr[:300]); return r.stdout.strip()


def put(repo, rel, obj):
    path = os.path.join(repo, rel); os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(obj) if isinstance(obj, str) else json.dump(obj, f, indent=1, sort_keys=True)
    return path


def release_repo(tmp, name):
    """A new repository with the release commit: this gate, two stand-in sources, the queue and the manifest of a block of three records, and
    the audit of the first launch, which pins them. Returns (repository, release commit, manifest)."""
    repo = os.path.join(tmp, name); os.makedirs(os.path.dirname(os.path.join(repo, P.GATE))); git(repo, "init", "-q", "-b", "main"); shutil.copyfile(GATE, os.path.join(repo, P.GATE))
    put(repo, "code/worker.py", "# stand-in worker\n"); put(repo, "code/launcher.py", "# stand-in launcher\n"); ids = ["rec_a", "rec_b", "rec_c"]; q = put(repo, f"{BLOCK}/queue.json", dict(queue=[dict(id=i) for i in ids]))
    man = dict(kind="production", phase="base", queue_sha256=sha(q), ids=ids, pins={"code/worker.py": sha(os.path.join(repo, "code/worker.py"))}, sources={"code/launcher.py": sha(os.path.join(repo, "code/launcher.py"))},
               runtime=dict(workers=2, guards=dict(block_ceiling_s=BUDGET)), gates=dict(est_record_s=EST))
    put(repo, f"{BLOCK}/manifest.json", man); pins = {x: sha(os.path.join(repo, x)) for x in (P.GATE, "code/worker.py", "code/launcher.py", f"{BLOCK}/queue.json", f"{BLOCK}/manifest.json")}
    put(repo, A1, dict(pass_all=True, queue_sha256=man["queue_sha256"], release_pins=pins, decision="release of the first launch (witness)"))
    git(repo, "add", "-A"); git(repo, "commit", "-q", "-m", "release of phase base (witness)", n=1); return repo, git(repo, "rev-parse", "HEAD"), man


def stopped_block(repo, release, man, closed=True, wall_s=5000.0):
    """The synthetic ledger of attempt 1 under the release, in the row format of the launcher: rec_a accepted, rec_b started. closed: the
    coordinator stopped rec_b and closed the block; otherwise the ledger ends at the start of rec_b, as after a launcher that ended
    without closing its block. No record is computed. Returns the path of the ledger."""
    case = {i: sha(put(repo, f"{BLOCK}/cases/{i}.json", dict(id=i, release=release))) for i in man["ids"]}
    rows = [dict(kind="block_open", block="fit_witness", phase="base", release=release, attempt=1, continuation_of=None, already_accepted=[], queue_sha=man["queue_sha256"], manifest_sha=sha(os.path.join(repo, f"{BLOCK}/manifest.json")),
                 pins=man["pins"], sources=man["sources"], coordinator_sha256=COORD, t0=1000.0),
            dict(kind="job_start", job="rec_a", t0=1001.0, case_sha=case["rec_a"], attempt=1), dict(kind="job_done", job="rec_a", attempt=1, wall_s=2400.0, exit_code=0),
            dict(kind="job_start", job="rec_b", t0=1301.0, case_sha=case["rec_b"], attempt=1)]
    if closed:
        rows += [dict(kind="job_failed", job="rec_b", wall_s=2000.0, exit_code=-15), dict(kind="submissions_stopped", reason=STOP), dict(kind="block_done", block="fit_witness", release=release, wall_s=wall_s, stopped=STOP)]
    return put(repo, f"{BLOCK}/ledger.json", dict(rows=rows))


def second_attempt(repo, release, man):
    """Attempt 2 appended to the ledger: rec_b accepted, rec_c started and stopped, the block closed."""
    lp = os.path.join(repo, f"{BLOCK}/ledger.json"); rows = json.load(open(lp))["rows"]; case = lambda i: sha(os.path.join(repo, f"{BLOCK}/cases/{i}.json"))
    rows += [dict(rows[0], attempt=2, continuation_of=release, already_accepted=["rec_a"], t0=7000.0), dict(kind="job_start", job="rec_b", t0=7001.0, case_sha=case("rec_b"), attempt=2), dict(kind="job_done", job="rec_b", attempt=2, wall_s=1500.0, exit_code=0),
             dict(kind="job_start", job="rec_c", t0=7301.0, case_sha=case("rec_c"), attempt=2), dict(kind="job_failed", job="rec_c", wall_s=2000.0, exit_code=-15), dict(kind="submissions_stopped", reason=STOP),
             dict(kind="block_done", block="fit_witness", release=release, wall_s=4000.0, stopped=STOP)]
    return put(repo, f"{BLOCK}/ledger.json", dict(rows=rows))


def authorize(repo, path, attempt, n, **extra):
    """Commit number n: the audit of a continuation attempt at path. It is the audit of the first launch with the attempt it authorizes, the
    SHA-256 of the ledger as it stands and the pin of that ledger. The commit is not written into the audit. Returns the commit."""
    A = json.load(open(os.path.join(repo, A1))); lp = os.path.join(repo, f"{BLOCK}/ledger.json"); A.pop("resume_attempt", None); A.pop("ledger_sha256", None)
    A.update(resume_attempt=attempt, ledger_sha256=sha(lp), decision=f"authorization of attempt {attempt} after the review of a stop (witness)", release_pins=dict(A["release_pins"], **{f"{BLOCK}/ledger.json": sha(lp)}), **extra)
    put(repo, path, A); git(repo, "add", "-A"); git(repo, "commit", "-q", "-m", f"authorize attempt {attempt} (witness)", n=n); return git(repo, "rev-parse", "HEAD")


def assemble(repo, mode, release, audit, authorization, pf, unfinished="rec_b"):
    """The inputs of evaluate() for the block of a witness repository. From the repository: the gate's git_reads() and ledger_facts(), the
    launcher's preflight and budget functions on the ledger, and the files for the audit, the pins, the queue and the manifest. From
    inputs(): the synthetic machine, process, inventory and scratch state, with the scratch folder of the one unfinished record on a
    continuation attempt."""
    I = inputs(mode, "base"); errors = []; full = lambda rel: os.path.join(repo, rel); lp = full(f"{BLOCK}/ledger.json"); mp = full(f"{BLOCK}/manifest.json"); qp = full(f"{BLOCK}/queue.json")
    def read(name, fn, default=None):
        try:
            return fn()
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {e}"); return default
    A = json.load(open(full(audit))); pins = A.get("release_pins") or {}; man = json.load(open(mp)); queue = json.load(open(qp))["queue"]
    for k in ("audit_bound_to", "release_read", "head_read", "status", "diff", "audit_on_disk", "audit_in_commit", "authorization_read", "ancestry"):
        I.pop(k, None)
    I.update(release=release, authorization=authorization, audit_path=audit, audit=A, audit_sha256=sha(full(audit)), queue_sha=sha(qp), gate_sha256=sha(GATE), disk_hashes={x: (sha(full(x)) if os.path.isfile(full(x)) else "missing") for x in pins},
             **P.git_reads(mode, release, audit, pins, authorization, cwd=repo))
    bg = read("attempt_budget", lambda: pf["attempt_budget"](man, lp, release)); kept = I["launcher"]["kept_chain_ids"]
    I["scratch"]["entries"] = [e for e in I["scratch"]["entries"] if e["name"] in kept] + ([dict(name=unfinished, is_dir=True, files=30, bytes=1000, committed_intervals=13)] if mode == "resume" else [])
    I["launcher"].update(errors=errors, queue_sha256=sha(qp), manifest_sha256=sha(mp), manifest_queue_sha256=man["queue_sha256"], manifest_path=f"{BLOCK}/manifest.json", queue_ids=[c["id"] for c in queue],
                         ledger=P.ledger_facts(lp, release, man, pf["ledger_state"], read), binding=dict(manifest_sha=sha(mp), queue_sha=man["queue_sha256"], phase="base", coordinator_sha256=COORD),
                         budget=(dict(budget_s=bg[0], spent_s=bg[1], problems=bg[2]) if bg is not None else None))
    return I


def history():
    pf = preflight(); saved = {k: os.environ.get(k) for k in GIT_ID}; os.environ.update(GIT_ID); G = "git history"; failed = lambda r: sorted(k for k, v in r["conditions"].items() if v is not True)
    def passes(name, I, facts, want):
        r = P.evaluate(I); row(G, "passes: " + name, (r["pass_all"], failed(r), facts(r)), (True, [], want)); return r
    def refuses(name, I, conds, facts=None, want=None):
        r = P.evaluate(I); row(G, "refuses: " + name, (r["pass_all"], failed(r)) + ((facts(r),) if facts else ()), (False, sorted(conds)) + ((want,) if facts else ())); return r
    try:
        with tempfile.TemporaryDirectory(prefix="phase_gate_witness_") as tmp:
            def fresh(name, **kw):
                repo, R, man = release_repo(tmp, name); return repo, R, R[:7], man, stopped_block(repo, R[:7], man, **kw)
            # ---- the history in order, in one repository
            repo, R, man = release_repo(tmp, "main"); R7 = R[:7]
            passes("the audit of the first launch under the release commit, before a ledger exists", assemble(repo, "run", R7, A1, None, pf),
                   lambda r: (r["release_commit"] == R, r["authorization_commit"], r["audit"]["bound_to"], r["ledger"]["exists"], r["attempt"]), (True, None, "release", False, 1))
            lp = stopped_block(repo, R7, man); st = pf["ledger_state"](lp, R7)
            row(G, "the preflight of the launcher on the stopped ledger: one closed attempt, no problem, the accepted record", [st[0], st[1], st[2]], [1, [], ["rec_a"]])
            refuses("a first launch once the ledger exists", assemble(repo, "run", R7, A1, None, pf), ["no_ledger"])
            refuses("the audit of the first launch, under the release commit, as the authorization of a resume", assemble(repo, "resume", R7, A1, R7, pf), ["authorization_follows_the_release", "resume_authorized"])
            C2 = authorize(repo, A2, 2, n=2); git(repo, "commit", "-q", "--allow-empty", "-m", "a later commit (witness)", n=3); C3 = git(repo, "rev-parse", "HEAD")
            row(G, "the release commit does not carry the second audit; the second commit carries both audits", [subprocess.run(["git", "cat-file", "-e", f"{c}:{a}"], cwd=repo, capture_output=True).returncode == 0 for c, a in ((R, A2), (C2, A2), (C2, A1))], [False, True, True])
            r = passes("the second audit under its own commit permits attempt 2, and the release, queue, manifest and budget spent are those of the first launch", assemble(repo, "resume", R7, A2, C2[:7], pf),
                       lambda r: (r["release_commit"] == R, r["authorization_commit"] == C2, r["audit"]["bound_to"], r["attempt"], r["ledger"]["accepted"], r["ledger"]["unaccepted"], r["budget"]["spent_s"], r["budget"]["budget_s"],
                                  r["queue_sha256"] == man["queue_sha256"], r["ledger"]["opens"][0]["manifest_sha"] == r["manifest_sha256"], r["ledger"]["releases_in_ledger"] == [R7]),
                       (True, True, "authorization", 2, ["rec_a"], 2, 5000.0, BUDGET, True, True, True))
            HISTORY.update(release_commit=R, authorization_commit=C2, later_commit=C3, audit_blob_in_release=git(repo, "rev-parse", f"{R}:{A1}"), audit_blob_in_authorization=git(repo, "rev-parse", f"{C2}:{A2}"),
                           ledger_sha256=sha(lp), conditions_of_the_resume=list(r["conditions"]), reads_of_the_resume=sorted(r["reads"]))
            passes("a later commit that carries the same audit unchanged binds it as well", assemble(repo, "resume", R7, A2, C3[:7], pf), lambda r: (r["authorization_commit"] == C3, r["attempt"]), (True, 2))
            refuses("the release commit given as the authorization commit of the second audit", assemble(repo, "resume", R7, A2, R7, pf), ["audit_is_in_the_authorization_commit", "authorization_follows_the_release"])
            refuses("the audit of the first launch under the second commit", assemble(repo, "resume", R7, A1, C2[:7], pf), ["resume_authorized"])
            refuses("the authorization commit given as a new simulation release", assemble(repo, "resume", C2[:7], A2, C3[:7], pf), ["earlier_attempts_bound_to_this_manifest", "ledger_resumable", "resume_authorized"],
                    lambda r: (r["ledger"]["attempts_of_this_release"], any("another release" in x for x in r["ledger"]["problems"])), (0, True))
            # ---- one change each, in a repository of its own
            repo, R, R7, man, lp = fresh("changed_on_disk"); C = authorize(repo, A2, 2, n=2); A = json.load(open(os.path.join(repo, A2))); put(repo, A2, dict(A, decision="changed after the commit"))
            refuses("the audit changed on disk after its commit", assemble(repo, "resume", R7, A2, C[:7], pf), ["audit_is_in_the_authorization_commit"])
            repo, R, R7, man, lp = fresh("amended"); C = authorize(repo, A2, 2, n=2); Cb = authorize(repo, A2, 2, n=3, note="amended")
            refuses("an authorization commit that carries another content of the audit", assemble(repo, "resume", R7, A2, C[:7], pf), ["audit_is_in_the_authorization_commit"])
            passes("the amended audit under the commit that carries it", assemble(repo, "resume", R7, A2, Cb[:7], pf), lambda r: (r["authorization_commit"] == Cb, r["attempt"]), (True, 2))
            repo, R, R7, man, lp = fresh("attempt_3"); C = authorize(repo, A2, 3, n=2)
            refuses("a committed audit that authorizes attempt 3 when attempt 2 is next", assemble(repo, "resume", R7, A2, C[:7], pf), ["resume_authorized"])
            repo, R, R7, man, lp = fresh("attempt_1"); C = authorize(repo, A2, 1, n=2)
            refuses("a committed audit that authorizes attempt 1, which has run", assemble(repo, "resume", R7, A2, C[:7], pf), ["resume_authorized"])
            repo, R, R7, man, lp = fresh("ledger_changed"); C = authorize(repo, A2, 2, n=2); rows = json.load(open(lp))["rows"]; rows[-1]["wall_s"] = 5001.0; put(repo, f"{BLOCK}/ledger.json", dict(rows=rows))
            refuses("the ledger changed after its review", assemble(repo, "resume", R7, A2, C[:7], pf), ["no_pinned_tracked_file_modified", "pins_match", "resume_authorized"], lambda r: r["ledger"]["problems"], [])
            repo, R, R7, man, lp = fresh("open_block", closed=False); C = authorize(repo, A2, 2, n=2)
            refuses("an open block, although a committed audit names its ledger and attempt 2", assemble(repo, "resume", R7, A2, C[:7], pf), ["ledger_resumable"],
                    lambda r: (r["conditions"]["resume_authorized"], r["ledger"]["attempts_of_this_release"], any("not closed" in x for x in r["ledger"]["problems"]), r["ledger"]["accepted"]), (True, 1, True, []))
            repo, R, R7, man, lp = fresh("budget_spent", wall_s=44000.0); C = authorize(repo, A2, 2, n=2)
            refuses("a release whose budget the stopped attempt has spent, although the resume is authorized", assemble(repo, "resume", R7, A2, C[:7], pf), ["budget_available"],
                    lambda r: (r["conditions"]["resume_authorized"], r["budget"]["spent_s"], any("later technical release" in x for x in r["budget"]["problems"])), (True, 44000.0, True))
            repo, R, R7, man, lp = fresh("orphan"); C = authorize(repo, A2, 2, n=2); git(repo, "checkout", "-q", "--orphan", "side"); git(repo, "rm", "-rq", "--cached", "."); git(repo, "add", A2)
            git(repo, "commit", "-q", "-m", "the same audit outside the history of the release (witness)", n=4); O = git(repo, "rev-parse", "HEAD"); git(repo, "checkout", "-q", "-f", "main")
            refuses("an authorization commit outside the history of the release, although it carries the same audit", assemble(repo, "resume", R7, A2, O[:7], pf), ["authorization_follows_the_release"],
                    lambda r: (r["authorization_commit"] == O, r["conditions"]["audit_is_in_the_authorization_commit"]), (True, True))
            repo, R, R7, man, lp = fresh("same_path"); C = authorize(repo, A1, 2, n=2)
            passes("the second audit committed at the path of the first", assemble(repo, "resume", R7, A1, C[:7], pf), lambda r: (r["release_commit"] == R, r["authorization_commit"] == C, r["attempt"]), (True, True, 2))
            repo, R, R7, man, lp = fresh("third_attempt"); C2b = authorize(repo, A2, 2, n=2); second_attempt(repo, R7, man); C3b = authorize(repo, A3, 3, n=3)
            passes("a second stop, reviewed in a third commit, is resumed as attempt 3 under the same release with the budget of both attempts spent", assemble(repo, "resume", R7, A3, C3b[:7], pf, unfinished="rec_c"),
                   lambda r: (r["release_commit"] == R, r["authorization_commit"] == C3b, r["attempt"], r["ledger"]["accepted"], r["budget"]["spent_s"], [o["attempt"] for o in r["ledger"]["opens"]]), (True, True, 3, ["rec_a", "rec_b"], 9000.0, [1, 2]))
            refuses("the authorization of attempt 2 presented again after attempt 2 has run", assemble(repo, "resume", R7, A2, C2b[:7], pf, unfinished="rec_c"), ["pins_match", "resume_authorized"])
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)
    HISTORY.update(preflight_source="manuscript/code/ping/r1_tdcslong_run.py", preflight_source_sha256=sha(LAUNCHER), preflight_functions=list(PREFLIGHT), git_version=subprocess.run(["git", "--version"], capture_output=True, text=True).stdout.strip(),
                   scope="synthetic ledgers written in the row format of the launcher; real Git objects in a temporary repository that is removed; the launcher's preflight and budget functions executed from its source; no record computed")


def main():
    unit(); whole(); history(); by = {}; assert not any(m.startswith("r1_") for m in sys.modules), "a simulation module was imported"
    for r in ROWS:
        by.setdefault(r["group"], []).append(r["pass_"])
    kinds = dict(valid=sum(1 for r in ROWS if r["name"] == "valid inputs pass"), controls=sum(1 for r in ROWS if r["name"].startswith("control: ")),
                 helper_rows=sum(1 for r in ROWS if r["group"] in ("binding", "scratch", "chain", "arguments", "git reads", "record", "exit")), git_history_passes=sum(1 for r in ROWS if r["group"] == "git history" and r["name"].startswith("passes: ")),
                 git_history_refusals=sum(1 for r in ROWS if r["group"] == "git history" and r["name"].startswith("refuses: ")), git_history_facts=sum(1 for r in ROWS if r["group"] == "git history" and not r["name"].startswith(("passes: ", "refuses: "))))
    kinds["faults"] = len(ROWS) - sum(kinds.values())
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), gate=P.GATE, gate_sha256=sha(GATE), helpers_sha256=sha(P.HELPERS), witness_sha256=sha(os.path.abspath(__file__)), conditions=CASES, git_history=HISTORY, rows=ROWS, n=len(ROWS),
               passed=sum(r["pass_"] for r in ROWS), pass_all=all(r["pass_"] for r in ROWS), groups={k: dict(rows=len(v), passed=sum(v)) for k, v in by.items()}, kinds=kinds,
               scope="mocked reads, and one real Git history in a temporary repository with synthetic ledgers and the launcher's preflight executed from its source; no process query, no simulation module, no record; the live reads of "
                     "gather() on this repository are exercised only by running the gate itself, as a rehearsal or before a launch")
    json.dump(out, open(os.path.join(HERE, "phase_gate_witness.json"), "w"), indent=1, default=str)
    print(json.dumps(dict(gate_sha256=out["gate_sha256"], rows=out["n"], passed=out["passed"], pass_all=out["pass_all"], kinds=kinds, groups={k: f"{sum(v)} of {len(v)}" for k, v in by.items()})))
    for r in ROWS:
        if not r["pass_"]:
            print("FAIL", r["group"], "|", r["name"], "| want", r["want"], "| got", r["got"])
    sys.exit(0 if out["pass_all"] else 1)


if __name__ == "__main__":
    main()
