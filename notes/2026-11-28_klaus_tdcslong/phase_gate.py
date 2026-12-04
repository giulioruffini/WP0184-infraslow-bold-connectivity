"""Pre-launch gate of a production phase of the long-record confirmation (base: the 24 zero-field records; arm: the 48 field records),
for a first launch (run) and for a continuation attempt (resume): recheck the release pins and measure the live gates, in one process.

    cd manuscript/code/ping
    ../.venv/bin/python ../../../notes/2026-11-28_klaus_tdcslong/phase_gate.py run <base|arm> <release> <queue-sha256> <release_audit.json> [--rehearsal]
    ../.venv/bin/python ../../../notes/2026-11-28_klaus_tdcslong/phase_gate.py resume <base|arm> <release> <queue-sha256> <resume_audit.json> --authorization-commit <commit> [--rehearsal]

Writes notes/2026-11-28_klaus_tdcslong/phase_gate_<phase>_attempt<n>_<date>-<time>.json, n being the attempt that the launch would open,
and exits 0 only if every condition holds, so that the launch can be chained after it with `&&`. It starts nothing and changes no
pinned file. The record of a gate call is never overwritten. With --rehearsal the record is phase_gate_<phase>_<mode>_rehearsal.json,
which the next rehearsal of that phase and mode replaces, and the exit status is 1 whatever the conditions say, so that nothing chained
after a rehearsal can start.

The launcher repeats its own gate when it opens the ledger. This record adds the recheck of Kaiti's release pins, the binding of the
audit to the commit that carries it, and the state of the machine a few seconds before the launch, with the time read from the system
clock in this process. The helpers of the benchmark gate (bench_gate.py, reviewed with that gate) are imported unchanged; the file is bound
here by its SHA-256 and this gate refuses to run on another one.

Two commits. The release is the simulation release: the commit under which the block was first launched and which its ledger and its
submitted cases carry. It stays the same for every attempt. A first launch is authorized by an audit that lies in the tree of the
release commit with the content that it has on disk, and takes no authorization commit. The audit of a continuation attempt names the
SHA-256 of the stopped ledger, which did not exist when the release was committed, so it cannot lie in the release commit. It is
committed later, and its commit is given to the gate as --authorization-commit: the gate resolves that commit, requires that the
release commit is an ancestor of it and another commit, requires that the audit on disk is the blob of that path in the authorization
commit, and records both commits. The authorization commit is not written into its own audit. Release and authorization commit are
each named by a hexadecimal abbreviation of the commit, of seven characters or more; a branch name or HEAD is refused.

What the gate requires of the audit, besides pass_all exactly True, the exact queue hash and a non-empty map of pins that equal the
files on disk:
    the pins hold the manifest of the phase and this gate, each with its current SHA-256;
    for a first launch, the audit carries no resume_attempt and no ledger_sha256;
    for a continuation attempt, resume_attempt is the number of the attempt that it authorizes (attempts in the ledger plus one) and
        ledger_sha256 is the SHA-256 of the ledger as it stands, so that the review of a stop is bound to the ledger that was reviewed;
    for phase arm, the pins hold the ledger and the manifest of phase base with their current SHA-256;
    scratch_exceptions, if present, is a list of entry names of the production scratch root that the review accepts as they are.

Ledger. A first launch requires that the phase folder holds no ledger. A continuation attempt requires a ledger of this release
without a problem of the launcher's preflight (ledger_state), which refuses an attempt that is not closed, at least one record not yet
accepted, and every earlier block_open row of the release opened under the current manifest hash, queue hash, phase, worker pins,
sources and coordinator. The admission requires the same of every block at the closure; a manifest written again between two attempts
is refused here, before records are computed under it. A continuation attempt therefore keeps the release, the queue, the manifest
and the sources of the first launch, and its budget is what the launcher's attempt_budget leaves after the closed blocks.

Scratch. The confirmation records share the production scratch root with the two kept chains of the benchmark, so the root is not
required to be empty. Every entry of the root must be one of: a kept chain folder of the benchmark; on a continuation attempt, the
folder of a record of the queue that is not yet accepted; an entry named in scratch_exceptions. A folder of a record of the queue
before a first launch, a folder of an accepted record, any other folder and any file refuse the launch. A kept chain that is present
must hold the files of the verified backup inventory, compared by path and size and not hashed again; a kept chain that is absent is
recorded as absent.

Phase arm. The block of phase base must pass the launcher's admission (admit_block), which hashes every artifact of every baseline.

Every required read fails closed, as in the benchmark gate: a failed, timed-out or empty read is unknown state and refuses the launch.
A read of the launcher that raises is recorded and refuses the launch. gather() performs the live reads and imports the launcher;
evaluate() is a pure function of what gather() returns, so that phase_gate_witness.py can exercise every refusal with mocked reads.
git_reads() and ledger_facts() are the parts of gather() that the witness also runs on a real Git history in a temporary repository,
the second with the preflight of the launcher taken from its source.
"""
import hashlib, importlib.util, json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); PING = os.path.join(ROOT, "manuscript", "code", "ping")
HELPERS = os.path.join(HERE, "bench_gate.py"); HELPERS_SHA256 = "91ec5255ee20f852808b1d087adc6f0597bf45404c1d907186045ad76525368b"
INVENTORY = "notes/2026-10-23_klaus_backup/incremental_2026-11-29_tdcslong_bench_chains_ef92f93_inventory.json"      # the verified backup of the two kept chains
GATE = "notes/2026-11-28_klaus_tdcslong/phase_gate.py"; MODES = ("run", "resume"); PHASES = ("base", "arm")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
HELPERS_OK = os.path.isfile(HELPERS) and sha(HELPERS) == HELPERS_SHA256
if HELPERS_OK:
    _spec = importlib.util.spec_from_file_location("bench_gate", HELPERS); B = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(B)
number = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v == v and abs(v) != float("inf"); ABBREV = re.compile(r"^[0-9a-f]{7,40}$")


def scratch_entries(root, exists=os.path.exists, listdir=os.listdir, isdir=os.path.isdir, walk=os.walk, getsize=os.path.getsize):
    """The entries of the production scratch root, each with its number of files, its bytes and the number of committed intervals in its
    chain folder, and the errors of the reading. Returns (entries, errors). An absent root has no entry. An entry that cannot be read is
    an error, never an empty one."""
    if not exists(root):
        return [], []
    try:
        names = sorted(listdir(root))
    except OSError as e:
        return [], [f"{type(e).__name__}: {e}"]
    out = []; errors = []
    for nm in names:
        p = os.path.join(root, nm); d = bool(isdir(p)); n = 0; b = 0; k = None; bad = []
        if d:
            for dp, _, fs in walk(p, onerror=bad.append):
                for f in fs:
                    n += 1
                    try:
                        b += getsize(os.path.join(dp, f))
                    except OSError as e:
                        bad.append(e)
            if isdir(os.path.join(p, "chain")):
                try:
                    k = len(listdir(os.path.join(p, "chain")))
                except OSError as e:
                    bad.append(e)
        else:
            n = 1
            try:
                b = getsize(p)
            except OSError as e:
                bad.append(e)
        errors += [f"{type(e).__name__}: {e}" for e in bad]; out.append(dict(name=nm, is_dir=d, files=n, bytes=b, committed_intervals=k))
    return out, errors


def chain_against_inventory(rel, entries, root=ROOT, isdir=os.path.isdir, walk=os.walk, getsize=os.path.getsize):
    """A kept chain folder (path relative to the repository) against the entries of the verified backup inventory that lie under it:
    the files on disk and in the inventory, and the files that are missing, additional or of another size. present is False when the
    folder does not exist. Files are compared by path and size; nothing is hashed."""
    want = {e["path"]: e["bytes"] for e in entries if isinstance(e, dict) and isinstance(e.get("path"), str) and e["path"].startswith(rel + "/")}; d = os.path.join(root, rel)
    if not isdir(d):
        return dict(present=False, inventory_files=len(want), inventory_bytes=sum(want.values()))
    have = {}; bad = []
    for dp, _, fs in walk(d, onerror=bad.append):
        for f in fs:
            p = os.path.join(dp, f)
            try:
                have[os.path.relpath(p, root)] = getsize(p)
            except OSError as e:
                bad.append(e)
    miss = sorted(set(want) - set(have)); add = sorted(set(have) - set(want))
    return dict(present=True, files=len(have), bytes=sum(have.values()), inventory_files=len(want), inventory_bytes=sum(want.values()), n_missing=len(miss), n_additional=len(add),
                n_other_size=sum(1 for p in want if p in have and have[p] != want[p]), first_missing=miss[:3], first_additional=add[:3], errors=[f"{type(e).__name__}: {e}" for e in bad])


def record_name(mode, phase, attempt, stamp, rehearsal):
    """The file of a gate record: one per call, named by the attempt that the launch would open and by the time of the call; one per phase
    and mode for a rehearsal."""
    return f"phase_gate_{phase}_{mode}_rehearsal.json" if rehearsal else f"phase_gate_{phase}_attempt{attempt if type(attempt) is int else 'X'}_{stamp}.json"


def arguments(argv):
    """The command line as (the five positional arguments, rehearsal, authorization commit, problem). problem names what makes the call
    unusable: a wrong number of arguments, an unknown mode or phase, an authorization commit without its value or given twice, a
    continuation attempt without an authorization commit, or a first launch with one."""
    argv = list(argv); rehearsal = "--rehearsal" in argv; argv = [a for a in argv if a != "--rehearsal"]; authorization = None; flag = "--authorization-commit"
    if flag in argv:
        k = argv.index(flag)
        if k + 1 >= len(argv) or argv[k + 1].startswith("--") or argv.count(flag) > 1:
            return argv, rehearsal, None, f"{flag} needs one commit and is given once"
        authorization = argv[k + 1]; argv = argv[:k] + argv[k + 2:]
    if len(argv) != 5 or argv[0] not in MODES or argv[1] not in PHASES:
        return argv, rehearsal, authorization, "five arguments are needed: run or resume, base or arm, the release, the queue hash and the audit file"
    if (argv[0] == "resume") != (authorization is not None):
        return argv, rehearsal, authorization, (f"a continuation attempt needs {flag}" if argv[0] == "resume" else f"a first launch takes no {flag}")
    return argv, rehearsal, authorization, None


def exit_code(pass_all, rehearsal):
    """0 only for a gate that passed and is no rehearsal."""
    return 0 if (pass_all is True and not rehearsal) else 1


def git_reads(mode, release, audit_path, pins, authorization=None, cwd=ROOT):
    """The checked Git reads of a gate call in the repository cwd. The audit is bound to one commit: the release commit for a first
    launch, the authorization commit for a continuation attempt. audit_in_commit is the blob of the audit path in that commit and
    audit_on_disk the blob of the file as it stands. For a continuation attempt the authorization commit is resolved and the release
    commit must be its ancestor (exit status 0 of merge-base --is-ancestor); without an authorization commit these reads are failed
    reads, never reads against the release."""
    run = lambda cmd: B.checked(cmd, cwd=cwd); paths = [p for p in pins if isinstance(p, str)]; none = lambda what, why: dict(ok=False, out="", error=why, cmd=what); resume = mode == "resume"
    out = dict(audit_bound_to=("authorization" if resume else "release"), release_read=run(["git", "rev-parse", "--verify", f"{release}^{{commit}}"]), head_read=run(["git", "rev-parse", "--verify", "HEAD^{commit}"]),
               status=(run(["git", "status", "--short", "--", *paths]) if paths else none("git status", "no pins to query")),
               diff=(run(["git", "diff", "--name-only", release, "HEAD", "--", *paths]) if paths else none("git diff", "no pins to query")), audit_on_disk=run(["git", "hash-object", "--", audit_path]))
    bind = authorization if resume else release
    out["audit_in_commit"] = run(["git", "rev-parse", "--verify", f"{bind}:{audit_path}"]) if isinstance(bind, str) and bind else none("git rev-parse", "no authorization commit")
    if resume:
        given = isinstance(authorization, str) and bool(authorization)
        out["authorization_read"] = run(["git", "rev-parse", "--verify", f"{authorization}^{{commit}}"]) if given else none("git rev-parse", "no authorization commit")
        out["ancestry"] = run(["git", "merge-base", "--is-ancestor", release, authorization]) if given else none("git merge-base", "no authorization commit")
    return out


def ledger_facts(lp, release, man, ledger_state, read):
    """The ledger of a block folder as the gate evaluates it: the preflight of the launcher (ledger_state: attempts of the release, problems,
    accepted records), the file hash, and every block_open row of the release with what it was opened under, compared with the
    manifest man. read(name, fn) is the guarded reader of gather: a read that raises is recorded there and returns None."""
    st = read("ledger_state", lambda: ledger_state(lp, release)); n_att, lpr, accepted = st if st is not None else (None, ["the state of the ledger is unknown"], [])
    rows = read("ledger rows", lambda: (json.load(open(lp))["rows"] if os.path.exists(lp) else [])); mine = lambda kind: [r for r in (rows or []) if r.get("kind") == kind and r.get("release") == release]
    mpins = man.get("pins"); msrc = man.get("sources")
    opens = None if rows is None else [dict(attempt=r.get("attempt"), manifest_sha=r.get("manifest_sha"), queue_sha=r.get("queue_sha"), phase=r.get("phase"), pins_equal=bool(mpins and r.get("pins") == mpins),
                                            sources_equal=bool(msrc and r.get("sources") == msrc), coordinator_sha256=r.get("coordinator_sha256"), t0=r.get("t0"), already_accepted=len(r.get("already_accepted") or [])) for r in mine("block_open")]
    closes = None if rows is None else [dict(stopped=r.get("stopped"), wall_s=r.get("wall_s")) for r in mine("block_done")]
    return dict(exists=os.path.exists(lp), sha256=(sha(lp) if os.path.isfile(lp) else None), attempts_of_this_release=n_att, problems=lpr, accepted=sorted(accepted) if accepted else [], opens=opens, closes=closes,
                releases_in_ledger=(None if rows is None else sorted({str(r.get("release")) for r in rows if r.get("kind") == "block_open"})))


def evaluate(I):
    """Conditions of the launch from gathered inputs I (see gather). Pure: no read, no import of a simulation module."""
    mode = I["mode"]; phase = I["phase"]; L = I["launcher"]; A = I["audit"] if isinstance(I["audit"], dict) else {}; led = L["ledger"]
    workers, wprob = B.inventory(I["ps"], I["me"]); status = [ln for ln in I["status"].get("out", "").splitlines() if ln.strip()] if I["status"].get("ok") else None
    release_commit = B.resolve(I["release_read"]); head = B.resolve(I["head_read"]); aprob = B.audit_problems(I["audit"], I["queue_sha"]); pins = A.get("release_pins"); pins = pins if isinstance(pins, dict) else {}
    bad = {p: I["disk_hashes"].get(p, "missing") for p, h in pins.items() if I["disk_hashes"].get(p) != h}; power_ok = bool(I["power"].get("ok") and I["power"].get("out", "").strip())
    blob = lambda r: r.get("out", "").strip() if r.get("ok") and B.HEX40.match(r.get("out", "").strip()) else None; blob_commit = blob(I["audit_in_commit"]); blob_disk = blob(I["audit_on_disk"])
    auth = I.get("authorization"); auth_commit = B.resolve(I["authorization_read"]) if isinstance(I.get("authorization_read"), dict) else None; named = lambda name, commit: bool(isinstance(name, str) and ABBREV.match(name) and commit is not None and commit.startswith(name))
    ids = L["queue_ids"] or []; accepted = led["accepted"] or []; n_att = led["attempts_of_this_release"]; unaccepted = [i for i in ids if i not in accepted]; kept = L["kept_chain_ids"] or []
    exc = A.get("scratch_exceptions"); exc_ok = exc is None or (isinstance(exc, list) and all(isinstance(x, str) and x for x in exc)); exc = list(exc) if (exc_ok and exc) else []
    allowed_dirs = set(kept) | (set(unaccepted) if mode == "resume" else set()); ents = I["scratch"]["entries"]; serr = I["scratch"]["errors"]
    unexpected = [e["name"] for e in ents if e["name"] not in exc and not (e["name"] in allowed_dirs and e["is_dir"])]
    inv = I["inventory"]; kc = I["kept_chains"]; inv_ok = inv.get("error") is None and inv.get("status") == "ok" and inv.get("verified_failed") == 0 and type(inv.get("files")) is int and inv["files"] > 0
    whole = lambda v: type(v) is int and v > 0
    chain_ok = lambda c: c.get("present") is False or (c.get("present") is True and c.get("errors") == [] and c.get("n_missing") == 0 and c.get("n_additional") == 0 and c.get("n_other_size") == 0 and whole(c.get("files")) and c["files"] == c.get("inventory_files"))
    chains_ok = bool(inv_ok and kept and set(kc) == set(kept) and all(whole(c.get("inventory_files")) for c in kc.values()) and sum(c["inventory_files"] for c in kc.values()) == inv["files"] and all(chain_ok(c) for c in kc.values()))
    cur = L["binding"]; opens = led["opens"]; bg = L["budget"]; g2 = L["memory_level_second_start"]; need = L["min_free_gb"] * L["workers"] if number(L["min_free_gb"]) and number(L["workers"]) else None
    bound = lambda o: (o.get("manifest_sha") == cur["manifest_sha"] and o.get("queue_sha") == cur["queue_sha"] and o.get("phase") == cur["phase"] and o.get("pins_equal") is True and o.get("sources_equal") is True
                       and o.get("coordinator_sha256") == cur["coordinator_sha256"])
    rec = dict(
        kind="production", mode=mode, phase=phase, attempt=(n_att + 1 if type(n_att) is int else None), release=I["release"], release_commit=release_commit, authorization=auth, authorization_commit=auth_commit, git_head=head, time=I["time"], t=I["t"],
        audit=dict(path=I["audit_path"], sha256=I["audit_sha256"], pass_all=A.get("pass_all"), queue_sha256=A.get("queue_sha256"), problems=aprob, bound_to=I.get("audit_bound_to"), blob_in_bound_commit=blob_commit, blob_on_disk=blob_disk,
                   resume_attempt=A.get("resume_attempt"), ledger_sha256=A.get("ledger_sha256"), scratch_exceptions=A.get("scratch_exceptions")),
        release_pins=dict(n=len(pins), mismatches=bad), reads={k: dict(ok=I[k].get("ok"), error=I[k].get("error"), cmd=I[k].get("cmd")) for k in ("ps", "status", "power", "release_read", "head_read", "diff", "audit_in_commit", "audit_on_disk", "authorization_read", "ancestry") if isinstance(I.get(k), dict)},
        launcher_read_errors=L["errors"], pinned_changed_since_release=([ln for ln in I["diff"].get("out", "").splitlines() if ln.strip()] if I["diff"].get("ok") else None),
        pinned_modified_uncommitted=(None if status is None else [ln for ln in status if not ln.startswith("??")]), pinned_untracked=(None if status is None else [ln[3:] for ln in status if ln.startswith("??")]),
        queue_sha256=L["queue_sha256"], manifest_sha256=L["manifest_sha256"], manifest_queue_sha256=L["manifest_queue_sha256"], manifest_path=L["manifest_path"], manifest_pin=pins.get(L["manifest_path"]), gate_pin=pins.get(GATE),
        gate_sha256_at_evaluation=I["gate_sha256"], queue_records=len(ids), queue_ids=ids, sources=L["sources"], worker_pins=L["worker_pins"], launch_problems=L["launch_problems"], other_workers_frozen_call=L["other_workers"],
        workers_in_checked_listing=workers, process_listing_problem=wprob, ledger=dict(led, unaccepted=len(unaccepted)), binding=cur, budget=bg, production_scratch=I["scratch"]["path"], scratch_entries=ents, scratch_errors=serr,
        scratch_unexpected=unexpected, scratch_exceptions_usable=exc_ok, kept_chain_ids=kept, kept_chains=kc, backup_inventory=inv, fixture_flags=I["flags"], memory_level=L["memory_level"], memory_level_required=g2,
        free_gb=L["free_gb"], free_gb_required=need, workers=L["workers"], gates=L["gates"], runtime=L["runtime"], baselines=L["baselines"], power=I["power"].get("out", "").splitlines()[0] if power_ok else None)
    ok = dict(
        arguments_valid=mode in MODES and phase in PHASES, launcher_reads_complete=not L["errors"], audit_usable=not aprob,
        release_is_a_commit=bool(head is not None and named(I["release"], release_commit)), pins_match=bool(pins) and not bad, no_pinned_tracked_file_modified=status is not None and not rec["pinned_modified_uncommitted"],
        queue_is_released=isinstance(I["queue_sha"], str) and L["queue_sha256"] == I["queue_sha"] == L["manifest_queue_sha256"], manifest_pinned=bool(pins) and L["manifest_sha256"] is not None and pins.get(L["manifest_path"]) == L["manifest_sha256"],
        gate_pinned=bool(pins) and I["gate_sha256"] is not None and pins.get(GATE) == I["gate_sha256"], file_gate_clean=L["launch_problems"] == [], process_listing_known=workers is not None,
        no_other_worker=workers == [] and L["other_workers"] == [])
    in_commit = blob_commit is not None and blob_commit == blob_disk
    if mode == "resume":
        ok.update(authorization_is_a_commit=named(auth, auth_commit),
                  authorization_follows_the_release=bool(release_commit is not None and auth_commit is not None and auth_commit != release_commit and isinstance(I.get("ancestry"), dict) and I["ancestry"].get("ok") is True),
                  audit_is_in_the_authorization_commit=bool(I.get("audit_bound_to") == "authorization" and auth_commit is not None and in_commit),
                  ledger_resumable=bool(led["exists"] is True and type(n_att) is int and n_att >= 1 and led["problems"] == [] and ids and unaccepted),
                  earlier_attempts_bound_to_this_manifest=bool(isinstance(opens, list) and type(n_att) is int and len(opens) == n_att >= 1 and all(v is not None for v in cur.values()) and all(bound(o) for o in opens)),
                  resume_authorized=bool(type(A.get("resume_attempt")) is int and type(n_att) is int and A["resume_attempt"] == n_att + 1 and isinstance(led["sha256"], str) and A.get("ledger_sha256") == led["sha256"]))
    else:
        ok.update(no_authorization_commit_on_a_first_launch=auth is None and I.get("authorization_read") is None, audit_is_in_the_release=bool(I.get("audit_bound_to") == "release" and in_commit),
                  no_ledger=bool(led["exists"] is False and n_att == 0 and led["problems"] == []), audit_is_for_a_first_launch=A.get("resume_attempt") is None and A.get("ledger_sha256") is None)
    ok.update(budget_available=bool(isinstance(bg, dict) and bg.get("problems") == [] and number(bg.get("budget_s")) and number(bg.get("spent_s")) and bg["budget_s"] - bg["spent_s"] > 0),
              production_scratch_readable=not serr, scratch_entries_allowed=bool(not serr and exc_ok and not unexpected), kept_chains_as_backed_up=chains_ok, fixture_permissions_withdrawn=bool(I["flags"]) and not any(I["flags"].values()),
              memory=bool(number(L["memory_level"]) and number(g2) and L["memory_level"] >= g2), disk=bool(number(L["free_gb"]) and need is not None and L["free_gb"] >= need), mains=power_ok and "AC Power" in I["power"]["out"])
    if phase != "base":
        bl = L["baselines"] if isinstance(L["baselines"], dict) else {}
        ok.update(baselines_admitted=bool(bl.get("problems") == [] and type(bl.get("ids")) is int and bl["ids"] > 0 and bl.get("records") == bl["ids"]),
                  baseline_block_pinned=bool(pins and bl.get("ledger_sha256") and bl.get("manifest_sha256") and pins.get(bl.get("ledger_path")) == bl["ledger_sha256"] and pins.get(bl.get("manifest_path")) == bl["manifest_sha256"]))
    rec["conditions"] = ok; rec["pass_all"] = all(v is True for v in ok.values()); return rec


def gather(mode, phase, release, queue_sha, audit_path, authorization=None):
    """The live reads. Imports the launcher, which imports the simulation modules; starts nothing and writes no file of a block."""
    sys.path.insert(0, PING)
    import r1_tdcslong_run as R
    td = R.td; dd = R.dd; lg = R.lg; errors = []
    def read(name, fn, default=None):
        try:
            return fn()
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:300]}"); return default
    D = R.PHASE_DIR[phase]; mp = os.path.join(D, "manifest.json"); qp = os.path.join(D, "queue.json"); lp = os.path.join(D, "ledger.json"); rel = lambda p: os.path.relpath(p, ROOT)
    man = read("manifest", lambda: json.load(open(mp))); man = man if isinstance(man, dict) else {}; queue = read("queue", lambda: json.load(open(qp))["queue"]) or []
    cfg = read("configuration", lambda: json.load(open(R.CONFIG))); S = read("model setup", lambda: R.s3.setup()); cases_now = read("rebuilt cases", lambda: R.phase_cases(phase, cfg, S=S))
    problems = read("launch_problems", lambda: R.launch_problems(D, man, qp, cases_now, "production", need_fixture=True)); others = read("other_workers", td.other_workers)
    ledger = ledger_facts(lp, release, man, R.ledger_state, read); bg = read("attempt_budget", lambda: R.attempt_budget(man, lp, release)); mpins = man.get("pins")
    binding = dict(manifest_sha=(sha(mp) if os.path.isfile(mp) else None), queue_sha=man.get("queue_sha256"), phase=phase, coordinator_sha256=R.COORDINATOR_SHA)
    rt = man.get("runtime") or {}; guards = rt.get("guards") or {}; g = man.get("gates") or {}; scratch = lg.SCRATCH
    kept = read("benchmark queue", lambda: [c["id"] for c in json.load(open(os.path.join(R.BENCH_DIR, "queue.json")))["queue"]]) or []
    def inventory_read():
        p = os.path.join(ROOT, INVENTORY); d = json.load(open(p))
        return dict(path=INVENTORY, sha256=sha(p), status=d.get("status"), verified_ok=d.get("verified_ok"), verified_failed=d.get("verified_failed"), files=d.get("files"), bytes=d.get("bytes"), created=d.get("created"), error=None), d.get("entries") or []
    iv = read("backup inventory", inventory_read); inv, entries = iv if iv is not None else (dict(path=INVENTORY, error="the backup inventory is absent or unreadable"), [])
    chains = {i: chain_against_inventory(rel(os.path.join(scratch, i)), entries) for i in kept}; baselines = None
    if phase != "base":
        def admission():
            BD = R.PHASE_DIR["base"]; bc = R.phase_cases("base", cfg, S=S); a = R.admit_block(BD, "production", "base", bc); bl = os.path.join(BD, "ledger.json"); bm = os.path.join(BD, "manifest.json")
            return dict(problems=a.get("problems"), release=a.get("release"), attempts=a.get("attempts"), records=len(a.get("records") or {}), ids=len(bc), ledger_path=rel(bl), ledger_sha256=(sha(bl) if os.path.isfile(bl) else None),
                        manifest_path=rel(bm), manifest_sha256=(sha(bm) if os.path.isfile(bm) else None))
        baselines = read("admission of the baselines", admission)
    ents, serr = scratch_entries(scratch); mem = read("memory level", dd.mem_level); free = read("free disk", lambda: round(float(R.s3b.free_gb()), 1)); ap = os.path.join(ROOT, audit_path)
    A = read("audit", lambda: json.load(open(ap))); pins = A.get("release_pins") if isinstance(A, dict) and isinstance(A.get("release_pins"), dict) else {}
    disk = {p: (sha(os.path.join(ROOT, p)) if os.path.isfile(os.path.join(ROOT, p)) else "missing") for p in pins if isinstance(p, str)}
    launcher = dict(errors=errors, queue_sha256=(sha(qp) if os.path.isfile(qp) else None), manifest_sha256=binding["manifest_sha"], manifest_queue_sha256=man.get("queue_sha256"), manifest_path=rel(mp), queue_ids=[c.get("id") for c in queue],
                    sources=read("source hashes", R.source_hashes), worker_pins=(len(mpins) if isinstance(mpins, dict) else None), launch_problems=problems, other_workers=others, ledger=ledger, binding=binding,
                    budget=(dict(budget_s=bg[0], spent_s=bg[1], problems=bg[2]) if bg is not None else None), memory_level=mem, memory_level_second_start=guards.get("memory_level_second_start"), free_gb=free,
                    min_free_gb=g.get("min_free_gb"), workers=rt.get("workers"), gates={k: g[k] for k in ("est_record_s", "phase_budget_s", "min_free_gb") if k in g}, runtime=rt, kept_chain_ids=kept, baselines=baselines)
    return dict(mode=mode, phase=phase, release=release, authorization=authorization, queue_sha=queue_sha, audit_path=audit_path, audit_sha256=(sha(ap) if os.path.isfile(ap) else None), audit=A, disk_hashes=disk, me=os.getpid(),
                time=time.strftime("%Y-%m-%d %H:%M:%S %Z"), t=time.time(), gate_sha256=sha(os.path.abspath(__file__)), ps=B.checked(["ps", "-axo", "pid=,ppid=,rss=,etime=,command="]), power=B.checked(["pmset", "-g", "batt"]),
                scratch=dict(path=rel(scratch), entries=ents, errors=serr), inventory=inv, kept_chains=chains, flags={f: os.path.exists(os.path.join(ROOT, f)) for f in B.FLAGS}, launcher=launcher,
                **git_reads(mode, release, audit_path, pins, authorization))


def main():
    args, rehearsal, authorization, problem = arguments(sys.argv[1:])
    if not HELPERS_OK:
        print(f"refused: {os.path.relpath(HELPERS, ROOT)} is absent or is not the reviewed file {HELPERS_SHA256}"); sys.exit(2)
    if problem:
        print(__doc__); print("refused: " + problem); sys.exit(2)
    mode, phase, release, queue_sha, audit_path = args; rec = evaluate(gather(mode, phase, release, queue_sha, audit_path, authorization)); rec["gate_sha256"] = sha(os.path.abspath(__file__)); rec["helpers_sha256"] = sha(HELPERS); rec["rehearsal"] = rehearsal
    name = record_name(mode, phase, rec["attempt"], time.strftime("%Y%m%d-%H%M%S", time.localtime(rec["t"])), rehearsal); path = os.path.join(HERE, name)
    if os.path.exists(path) and not rehearsal:
        print(f"refused: the gate record {name} exists and is not overwritten"); sys.exit(1)
    json.dump(rec, open(path, "w"), indent=1, default=str)
    print(json.dumps(dict(time=rec["time"], record=name, mode=mode, phase=phase, attempt=rec["attempt"], rehearsal=rehearsal, pass_all=rec["pass_all"], failed=[k for k, v in rec["conditions"].items() if v is not True],
                          release=(rec["release_commit"] or "")[:7], authorization=(rec["authorization_commit"] or "")[:7] or None, head=(rec["git_head"] or "")[:7], pins=rec["release_pins"]["n"], memory_level=rec["memory_level"], free_gb=rec["free_gb"])))
    sys.exit(exit_code(rec["pass_all"], rehearsal))


if __name__ == "__main__":
    main()
