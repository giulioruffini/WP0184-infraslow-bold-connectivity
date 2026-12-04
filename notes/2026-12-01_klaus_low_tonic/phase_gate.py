"""Pre-launch gate of a production phase of the lower-tonic extension of the confirmation (base: the 8 zero-field records; arm: the
16 field records), for a first launch (run) and for a continuation attempt (resume): recheck the release pins, read the state of the
sweep block for the handoff, and measure the live gates, in one process.

    cd manuscript/code/ping
    ../.venv/bin/python ../../../notes/2026-12-01_klaus_low_tonic/phase_gate.py run base <release> <queue-sha256> <release_audit.json> \
        --sweep-block <folder of the sweep block> --sweep-release <release of the sweep> --sweep-admission "<admission command>" [--rehearsal]
    ../.venv/bin/python ../../../notes/2026-12-01_klaus_low_tonic/phase_gate.py resume base <release> <queue-sha256> <resume_audit.json> \
        --authorization-commit <commit> --sweep-block ... --sweep-release ... --sweep-admission "..." [--rehearsal]
    ../.venv/bin/python ../../../notes/2026-12-01_klaus_low_tonic/phase_gate.py run arm <release> <queue-sha256> <release_audit.json> [--rehearsal]

Writes notes/2026-12-01_klaus_low_tonic/phase_gate_<phase>_attempt<n>_<date>-<time>.json, n being the attempt that the launch would open,
and exits 0 only if every condition holds, so that the launch can be chained after it with `&&`. It starts no record and changes no
pinned file. The record of a gate call is never overwritten. With --rehearsal the record is phase_gate_<phase>_<mode>_rehearsal.json,
which the next rehearsal of that phase and mode replaces, and the exit status is 1 whatever the conditions say, so that nothing chained
after a rehearsal can start. A condition that fails starts nothing and leaves the record with every reading.

Derived file: the phase gate of the completed study (notes/2026-11-28_klaus_tdcslong/phase_gate.py, SHA-256 5049f315...) with the
declared diff patches/phase_gate.patch. Unchanged: the two commits and what the gate requires of the audit, the ledger rules, the
fail-closed reads, and the functions scratch_entries, record_name, exit_code, git_reads and ledger_facts. The helpers of the benchmark
gate of the completed study (bench_gate.py, reviewed with that gate) are imported by path, unchanged, and bound by SHA-256. Changed:
the launcher is r1_tdcslow_run; the production scratch root is that of the extension, which holds no kept chain, so the comparison of
kept chains with a backup inventory is gone; the fixture permissions of the extension and of the sweep are read beside those of the
helpers; the lid must be open; and phase base carries the conditions of the handoff from the sweep.

Two commits. The release is the simulation release: the commit under which the block was first launched and which its ledger and its
submitted cases carry. It stays the same for every attempt. A first launch is authorized by an audit that lies in the tree of the
release commit with the content that it has on disk, and takes no authorization commit. The audit of a continuation attempt names the
SHA-256 of the stopped ledger, is committed later, and its commit is given as --authorization-commit: the release commit must be an
ancestor of it and another commit, and the audit on disk must be the blob of that path in the authorization commit. Release and
authorization commit are each named by a hexadecimal abbreviation of the commit, of seven characters or more.

What the gate requires of the audit, besides pass_all exactly True, the exact queue hash and a non-empty map of pins that equal the
files on disk:
    the pins hold the manifest of the phase and this gate, each with its current SHA-256;
    for a first launch, the audit carries no resume_attempt and no ledger_sha256;
    for a continuation attempt, resume_attempt is the number of the attempt that it authorizes and ledger_sha256 is the SHA-256 of the
        ledger as it stands;
    for phase arm, the pins hold the ledger and the manifest of phase base with their current SHA-256;
    scratch_exceptions, if present, is a list of entry names of the production scratch root that the review accepts as they are.

Handoff from the sweep (phase base; Kaiti's notes/2026-12-01_kaiti_gamma_sweep/SCHEDULE.md). The eight baselines may follow the tonic
sweep under a release given in advance. The gate then requires a complete, successful, admitted sweep and a closed sweep ledger
without a stop. Nothing of the sweep is hard-coded here: its block folder, its release and its admission command are arguments.
    ledger      <sweep block>/ledger.json exists; every block_open is followed by its block_done; no block_done carries a stop; the
                blocks are of one release, and that release and --sweep-release name one commit; every record of
                <sweep block>/queue.json has a job_done row, no other record has one, and the ledger holds no job_failed row
    admission   the admission command of the sweep block, the one its readiness note names, is run once from manuscript/code/ping
                with {release} replaced by --sweep-release and {output} by a file in a temporary folder outside the repository;
                the gate requires exit status 0 within ADMISSION_TIMEOUT_S. Both placeholders must occur in the command.
The gate reads the status of the sweep and never its values: it records the exit status, the end of the error output of a refusal, the
wall time, and the size and SHA-256 of the output file, which it does not open and removes with its temporary folder; the standard
output of the command is counted in bytes and not kept. No case of the extension is chosen or changed from a result of the sweep: the queue is
bound by its hash before the sweep exists. A continuation attempt of phase base requires the same of the sweep. Phase arm takes no
sweep option: it requires the admitted baselines, as in the completed study.

Ledger. A first launch requires that the phase folder holds no ledger. A continuation attempt requires a ledger of this release
without a problem of the launcher's preflight (ledger_state), at least one record not yet accepted, and every earlier block_open row of
the release opened under the current manifest hash, queue hash, phase, worker pins, sources and coordinator.

Scratch. The production scratch root of the extension is its own (fit_tdcslow). Every entry of it must be, on a continuation attempt,
the folder of a record of the queue that is not yet accepted, or an entry named in scratch_exceptions. A folder of a record of the
queue before a first launch, a folder of an accepted record, any other folder and any file refuse the launch.

Open lid. `ioreg -r -k AppleClamshellState -d 4` must report the state No, as the timed launch of the sweep requires it: a closed lid
puts the machine to sleep whatever power assertion a launcher holds. An unreadable state refuses.

No active simulation worker. The checked process listing must hold no simulation worker of any block besides this process and its
ancestors (the rule of the helpers: a Python process naming r1_, network82, run_all, slcal or noise_, or above 5 GB, or any process
naming r1_tdcs), and the frozen worker inventory of the launcher must be empty. The admission command of the sweep has ended before
the listing is read.

Every required read fails closed: a failed, timed-out or empty read is unknown state and refuses the launch. gather() performs the
live reads and imports the launcher; evaluate() is a pure function of what gather() returns, so that phase_gate_witness.py can
exercise the refusals with changed readings.
"""
import hashlib, importlib.util, json, os, re, shlex, shutil, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); PING = os.path.join(ROOT, "manuscript", "code", "ping")
HELPERS = os.path.join(ROOT, "notes", "2026-11-28_klaus_tdcslong", "bench_gate.py"); HELPERS_SHA256 = "91ec5255ee20f852808b1d087adc6f0597bf45404c1d907186045ad76525368b"      # the reviewed helpers of the completed study, read only
GATE = "notes/2026-12-01_klaus_low_tonic/phase_gate.py"; MODES = ("run", "resume"); PHASES = ("base", "arm")
EXTRA_FLAGS = ("notes/2026-12-01_klaus_low_tonic/FIXTURES_ALLOWED", "notes/2026-12-01_klaus_gamma_sweep/FIXTURES_ALLOWED")    # fixture permissions of the extension and of the sweep, read beside those of the helpers
SWEEP_OPTIONS = ("--sweep-block", "--sweep-release", "--sweep-admission"); PLACEHOLDERS = ("{release}", "{output}"); HANDOFF_PHASE = "base"
ADMISSION_TIMEOUT_S = 6 * 3600.0                                                # the admission of the sweep replays every chunk of twenty records; it has not run on a production block, so its time is not measured
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
sys.dont_write_bytecode = True                                                  # the helpers are imported from the folder of the completed study, in which this gate writes nothing, a cache file included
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


def record_name(mode, phase, attempt, stamp, rehearsal):
    """The file of a gate record: one per call, named by the attempt that the launch would open and by the time of the call; one per phase
    and mode for a rehearsal."""
    return f"phase_gate_{phase}_{mode}_rehearsal.json" if rehearsal else f"phase_gate_{phase}_attempt{attempt if type(attempt) is int else 'X'}_{stamp}.json"


def arguments(argv):
    """The command line as (the five positional arguments, rehearsal, authorization commit, sweep options, problem). problem names what
    makes the call unusable: a wrong number of arguments, an unknown mode or phase, an option without its value or given twice, a
    continuation attempt without an authorization commit or a first launch with one, phase base without the three sweep options, or
    another phase with one of them."""
    argv = list(argv); rehearsal = "--rehearsal" in argv; argv = [a for a in argv if a != "--rehearsal"]; opts = {}; flag = "--authorization-commit"
    for name in (flag,) + SWEEP_OPTIONS:
        if name in argv:
            k = argv.index(name)
            if k + 1 >= len(argv) or argv[k + 1].startswith("--") or argv.count(name) > 1:
                return argv, rehearsal, None, None, f"{name} needs one value and is given once"
            opts[name] = argv[k + 1]; argv = argv[:k] + argv[k + 2:]
    authorization = opts.get(flag); sweep = {n[2:].replace("-", "_"): opts[n] for n in SWEEP_OPTIONS if n in opts} or None
    if len(argv) != 5 or argv[0] not in MODES or argv[1] not in PHASES:
        return argv, rehearsal, authorization, sweep, "five arguments are needed: run or resume, base or arm, the release, the queue hash and the audit file"
    if (argv[0] == "resume") != (authorization is not None):
        return argv, rehearsal, authorization, sweep, (f"a continuation attempt needs {flag}" if argv[0] == "resume" else f"a first launch takes no {flag}")
    if (argv[1] == HANDOFF_PHASE) != (sweep is not None and len(sweep) == len(SWEEP_OPTIONS)):
        return argv, rehearsal, authorization, sweep, (f"phase {HANDOFF_PHASE} needs {', '.join(SWEEP_OPTIONS)}" if argv[1] == HANDOFF_PHASE else f"phase {argv[1]} takes no sweep option")
    return argv, rehearsal, authorization, sweep, None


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


def admission_command(template, release, output):
    """The admission command of the sweep as a list of arguments, with its placeholders replaced; None when the template cannot be
    split, is empty or lacks a placeholder."""
    try:
        tokens = shlex.split(template) if isinstance(template, str) else []
    except ValueError:
        return None
    if not tokens or not all(any(p in t for t in tokens) for p in PLACEHOLDERS):
        return None
    return [t.replace("{release}", str(release)).replace("{output}", str(output)) for t in tokens]


def command_status(cmd, timeout, cwd, runner=subprocess.run):
    """One run of the admission command: whether it ended with exit status 0 inside the time limit, its exit status, and the end of its
    error output when it did not. Its standard output is counted in bytes and not returned."""
    try:
        r = runner(cmd, capture_output=True, text=True, cwd=cwd, timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(ok=False, code=None, error=f"no result within {timeout:g} s", stdout_bytes=None)
    except OSError as e:
        return dict(ok=False, code=None, error=f"{type(e).__name__}: {e}", stdout_bytes=None)
    return dict(ok=bool(r.returncode == 0), code=r.returncode, error=(None if r.returncode == 0 else f"exit status {r.returncode}: {(r.stderr or '').strip()[-400:]}"), stdout_bytes=len(r.stdout or ""))


def sweep_ledger(block, root=ROOT):
    """The ledger and the queue of the sweep block as the handoff reads them: counts and names only, no value of a record."""
    D = os.path.join(root, block); lp = os.path.join(D, "ledger.json"); qp = os.path.join(D, "queue.json"); mp = os.path.join(D, "manifest.json"); errors = []; out = dict(folder=block, exists=os.path.isfile(lp))
    def read(name, fn, default=None):
        try:
            return fn()
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:200]}"); return default
    rows = read("ledger rows", lambda: json.load(open(lp))["rows"], []) if out["exists"] else []; ids = read("queue", lambda: [c["id"] for c in json.load(open(qp))["queue"]], [])
    rows = [r for r in rows if isinstance(r, dict)]; kinds = [r.get("kind") for r in rows if r.get("kind") in ("block_open", "block_done")]; opens = [r for r in rows if r.get("kind") == "block_open"]; dones = [r for r in rows if r.get("kind") == "block_done"]
    done = [r.get("job") for r in rows if r.get("kind") == "job_done"]; failed = [r.get("job") for r in rows if r.get("kind") == "job_failed"]
    out.update(sha256=(sha(lp) if out["exists"] else None), queue_sha256=(sha(qp) if os.path.isfile(qp) else None), manifest_sha256=(sha(mp) if os.path.isfile(mp) else None), rows=len(rows), blocks_opened=len(opens), blocks_closed=len(dones),
               every_block_closed_in_order=bool(opens and kinds == ["block_open", "block_done"] * len(opens)), releases=sorted({str(r.get("release")) for r in opens}), stops=[str(r.get("stopped"))[:200] for r in dones if r.get("stopped") is not None],
               queue_records=len(ids), accepted_records=len(set(done) & set(ids)), completion_rows=len(done), records_outside_the_queue=len([j for j in done if j not in ids]), failed_rows=len(failed), errors=errors)
    return out


def sweep_reads(sweep, checked=None, root=ROOT, timeout=ADMISSION_TIMEOUT_S, runner=subprocess.run):
    """The readings of the sweep block for the handoff (module docstring): its ledger, the commit of its release, and one run of its
    admission command, of which only the status is kept. checked: the guarded reader of the helpers, for the two Git reads; runner:
    what runs the admission command (subprocess.run)."""
    checked = B.checked if checked is None else checked; block = sweep.get("sweep_block"); release = sweep.get("sweep_release"); template = sweep.get("sweep_admission")
    out = dict(block=block, release=release, admission_template=template, ledger=sweep_ledger(block, root) if isinstance(block, str) and block else dict(exists=False, errors=["no sweep block given"]))
    out["release_read"] = checked(["git", "rev-parse", "--verify", f"{release}^{{commit}}"], cwd=root) if isinstance(release, str) and ABBREV.match(release) else dict(ok=False, out="", error="the release of the sweep is no hexadecimal abbreviation of a commit", cmd="git rev-parse")
    rels = out["ledger"].get("releases") or []
    out["ledger_release_read"] = checked(["git", "rev-parse", "--verify", f"{rels[0]}^{{commit}}"], cwd=root) if len(rels) == 1 and ABBREV.match(rels[0]) else dict(ok=False, out="", error="the ledger of the sweep does not name one release by a commit", cmd="git rev-parse")
    tmp = tempfile.mkdtemp(prefix="tn0486_tdcslow_gate_"); target = os.path.join(tmp, "sweep_admission_output.json"); cmd = admission_command(template, release, target); adm = dict(template_usable=cmd is not None, ran=False)
    try:
        if cmd is not None:
            t0 = time.time(); r = command_status(cmd, timeout, PING, runner); adm.update(ran=True, command=[c.replace(target, "{output}") for c in cmd], ok=r["ok"], code=r["code"], error=r["error"], wall_s=time.time() - t0,
                                                                                    started=time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(t0)), stdout_bytes=r["stdout_bytes"],
                                                                                    output=dict(written=os.path.isfile(target), bytes=(os.path.getsize(target) if os.path.isfile(target) else None), sha256=(sha(target) if os.path.isfile(target) else None)))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out["admission"] = adm; return out


def evaluate(I):
    """Conditions of the launch from gathered inputs I (see gather). Pure: no read, no import of a simulation module."""
    mode = I["mode"]; phase = I["phase"]; L = I["launcher"]; A = I["audit"] if isinstance(I["audit"], dict) else {}; led = L["ledger"]
    workers, wprob = B.inventory(I["ps"], I["me"]); status = [ln for ln in I["status"].get("out", "").splitlines() if ln.strip()] if I["status"].get("ok") else None
    release_commit = B.resolve(I["release_read"]); head = B.resolve(I["head_read"]); aprob = B.audit_problems(I["audit"], I["queue_sha"]); pins = A.get("release_pins"); pins = pins if isinstance(pins, dict) else {}
    bad = {p: I["disk_hashes"].get(p, "missing") for p, h in pins.items() if I["disk_hashes"].get(p) != h}; power_ok = bool(I["power"].get("ok") and I["power"].get("out", "").strip())
    blob = lambda r: r.get("out", "").strip() if r.get("ok") and B.HEX40.match(r.get("out", "").strip()) else None; blob_commit = blob(I["audit_in_commit"]); blob_disk = blob(I["audit_on_disk"])
    auth = I.get("authorization"); auth_commit = B.resolve(I["authorization_read"]) if isinstance(I.get("authorization_read"), dict) else None; named = lambda name, commit: bool(isinstance(name, str) and ABBREV.match(name) and commit is not None and commit.startswith(name))
    ids = L["queue_ids"] or []; accepted = led["accepted"] or []; n_att = led["attempts_of_this_release"]; unaccepted = [i for i in ids if i not in accepted]
    exc = A.get("scratch_exceptions"); exc_ok = exc is None or (isinstance(exc, list) and all(isinstance(x, str) and x for x in exc)); exc = list(exc) if (exc_ok and exc) else []
    allowed_dirs = set(unaccepted) if mode == "resume" else set(); ents = I["scratch"]["entries"]; serr = I["scratch"]["errors"]
    unexpected = [e["name"] for e in ents if e["name"] not in exc and not (e["name"] in allowed_dirs and e["is_dir"])]; whole = lambda v: type(v) is int and v > 0
    cur = L["binding"]; opens = led["opens"]; bg = L["budget"]; g2 = L["memory_level_second_start"]; need = L["min_free_gb"] * L["workers"] if number(L["min_free_gb"]) and number(L["workers"]) else None
    bound = lambda o: (o.get("manifest_sha") == cur["manifest_sha"] and o.get("queue_sha") == cur["queue_sha"] and o.get("phase") == cur["phase"] and o.get("pins_equal") is True and o.get("sources_equal") is True
                       and o.get("coordinator_sha256") == cur["coordinator_sha256"])
    sw = I["sweep"] if isinstance(I.get("sweep"), dict) else None
    lid = re.findall(r'"AppleClamshellState"\s*=\s*(\w+)', I["lid"].get("out", "")) if isinstance(I.get("lid"), dict) and I["lid"].get("ok") else None
    rec = dict(
        kind="production", mode=mode, phase=phase, attempt=(n_att + 1 if type(n_att) is int else None), release=I["release"], release_commit=release_commit, authorization=auth, authorization_commit=auth_commit, git_head=head, time=I["time"], t=I["t"],
        audit=dict(path=I["audit_path"], sha256=I["audit_sha256"], pass_all=A.get("pass_all"), queue_sha256=A.get("queue_sha256"), problems=aprob, bound_to=I.get("audit_bound_to"), blob_in_bound_commit=blob_commit, blob_on_disk=blob_disk,
                   resume_attempt=A.get("resume_attempt"), ledger_sha256=A.get("ledger_sha256"), scratch_exceptions=A.get("scratch_exceptions")),
        release_pins=dict(n=len(pins), mismatches=bad), reads={k: dict(ok=I[k].get("ok"), error=I[k].get("error"), cmd=I[k].get("cmd")) for k in ("ps", "status", "power", "lid", "release_read", "head_read", "diff", "audit_in_commit", "audit_on_disk", "authorization_read", "ancestry") if isinstance(I.get(k), dict)},
        lid_states=lid, launcher_read_errors=L["errors"], pinned_changed_since_release=([ln for ln in I["diff"].get("out", "").splitlines() if ln.strip()] if I["diff"].get("ok") else None),
        pinned_modified_uncommitted=(None if status is None else [ln for ln in status if not ln.startswith("??")]), pinned_untracked=(None if status is None else [ln[3:] for ln in status if ln.startswith("??")]),
        queue_sha256=L["queue_sha256"], manifest_sha256=L["manifest_sha256"], manifest_queue_sha256=L["manifest_queue_sha256"], manifest_path=L["manifest_path"], manifest_pin=pins.get(L["manifest_path"]), gate_pin=pins.get(GATE),
        gate_sha256_at_evaluation=I["gate_sha256"], queue_records=len(ids), queue_ids=ids, sources=L["sources"], worker_pins=L["worker_pins"], launch_problems=L["launch_problems"], other_workers_frozen_call=L["other_workers"],
        workers_in_checked_listing=workers, process_listing_problem=wprob, ledger=dict(led, unaccepted=len(unaccepted)), binding=cur, budget=bg, production_scratch=I["scratch"]["path"], scratch_entries=ents, scratch_errors=serr,
        scratch_unexpected=unexpected, scratch_exceptions_usable=exc_ok, fixture_flags=I["flags"], memory_level=L["memory_level"], memory_level_required=g2,
        free_gb=L["free_gb"], free_gb_required=need, workers=L["workers"], gates=L["gates"], runtime=L["runtime"], baselines=L["baselines"], power=I["power"].get("out", "").splitlines()[0] if power_ok else None, sweep=sw)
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
              production_scratch_readable=not serr, scratch_entries_allowed=bool(not serr and exc_ok and not unexpected), fixture_permissions_withdrawn=bool(I["flags"]) and not any(I["flags"].values()),
              memory=bool(number(L["memory_level"]) and number(g2) and L["memory_level"] >= g2), disk=bool(number(L["free_gb"]) and need is not None and L["free_gb"] >= need), mains=power_ok and "AC Power" in I["power"]["out"], lid_open=bool(lid and all(x == "No" for x in lid)))
    if phase == HANDOFF_PHASE:                                                  # the handoff from the sweep: status only
        s_ = sw or {}; sl = s_.get("ledger") if isinstance(s_.get("ledger"), dict) else {}; sa = s_.get("admission") if isinstance(s_.get("admission"), dict) else {}
        sweep_commit = B.resolve(s_["release_read"]) if isinstance(s_.get("release_read"), dict) else None; ledger_commit = B.resolve(s_["ledger_release_read"]) if isinstance(s_.get("ledger_release_read"), dict) else None
        rec["sweep_release_commit"] = sweep_commit; rec["sweep_ledger_release_commit"] = ledger_commit
        ok.update(sweep_arguments_given=bool(isinstance(s_.get("block"), str) and s_["block"] and isinstance(s_.get("admission_template"), str) and sa.get("template_usable") is True),
                  sweep_release_is_a_commit=named(s_.get("release"), sweep_commit),
                  sweep_ledger_closed=bool(sl.get("exists") is True and sl.get("errors") == [] and whole(sl.get("blocks_opened")) and sl.get("blocks_closed") == sl["blocks_opened"] and sl.get("every_block_closed_in_order") is True),
                  sweep_ledger_of_the_given_release=bool(sweep_commit is not None and ledger_commit == sweep_commit and len(sl.get("releases") or []) == 1),
                  sweep_without_a_stop=bool(sl.get("exists") is True and sl.get("errors") == [] and sl.get("stops") == []),
                  sweep_complete=bool(sl.get("errors") == [] and whole(sl.get("queue_records")) and sl.get("accepted_records") == sl["queue_records"] == sl.get("completion_rows") and sl.get("records_outside_the_queue") == 0 and sl.get("failed_rows") == 0),
                  sweep_admitted=bool(sa.get("ran") is True and sa.get("ok") is True and sa.get("code") == 0))
    else:
        bl = L["baselines"] if isinstance(L["baselines"], dict) else {}
        ok.update(no_sweep_option=sw is None, baselines_admitted=bool(bl.get("problems") == [] and type(bl.get("ids")) is int and bl["ids"] > 0 and bl.get("records") == bl["ids"]),
                  baseline_block_pinned=bool(pins and bl.get("ledger_sha256") and bl.get("manifest_sha256") and pins.get(bl.get("ledger_path")) == bl["ledger_sha256"] and pins.get(bl.get("manifest_path")) == bl["manifest_sha256"]))
    rec["conditions"] = ok; rec["pass_all"] = all(v is True for v in ok.values()); return rec


def gather(mode, phase, release, queue_sha, audit_path, authorization=None, sweep=None):
    """The live reads. Imports the launcher, which imports the simulation modules; starts no record and writes no file of a block. The
    readings of the sweep come first, because its admission command takes time: the state of the machine is read after it."""
    sweep_state = sweep_reads(sweep) if (phase == HANDOFF_PHASE and isinstance(sweep, dict)) else None
    sys.path.insert(0, PING)
    import r1_tdcslow_run as R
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
    rt = man.get("runtime") or {}; guards = rt.get("guards") or {}; g = man.get("gates") or {}; scratch = lg.SCRATCH; baselines = None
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
                    min_free_gb=g.get("min_free_gb"), workers=rt.get("workers"), gates={k: g[k] for k in ("est_record_s", "phase_budget_s", "min_free_gb") if k in g}, runtime=rt, baselines=baselines)
    return dict(mode=mode, phase=phase, release=release, authorization=authorization, queue_sha=queue_sha, audit_path=audit_path, audit_sha256=(sha(ap) if os.path.isfile(ap) else None), audit=A, disk_hashes=disk, me=os.getpid(),
                time=time.strftime("%Y-%m-%d %H:%M:%S %Z"), t=time.time(), gate_sha256=sha(os.path.abspath(__file__)), ps=B.checked(["ps", "-axo", "pid=,ppid=,rss=,etime=,command="]), power=B.checked(["pmset", "-g", "batt"]), lid=B.checked(["ioreg", "-r", "-k", "AppleClamshellState", "-d", "4"]),
                scratch=dict(path=rel(scratch), entries=ents, errors=serr), flags={f: os.path.exists(os.path.join(ROOT, f)) for f in tuple(B.FLAGS) + EXTRA_FLAGS}, launcher=launcher, sweep=sweep_state,
                **git_reads(mode, release, audit_path, pins, authorization))


def main():
    args, rehearsal, authorization, sweep, problem = arguments(sys.argv[1:])
    if not HELPERS_OK:
        print(f"refused: {os.path.relpath(HELPERS, ROOT)} is absent or is not the reviewed file {HELPERS_SHA256}"); sys.exit(2)
    if problem:
        print(__doc__); print("refused: " + problem); sys.exit(2)
    mode, phase, release, queue_sha, audit_path = args; rec = evaluate(gather(mode, phase, release, queue_sha, audit_path, authorization, sweep)); rec["gate_sha256"] = sha(os.path.abspath(__file__)); rec["helpers_sha256"] = sha(HELPERS); rec["rehearsal"] = rehearsal
    name = record_name(mode, phase, rec["attempt"], time.strftime("%Y%m%d-%H%M%S", time.localtime(rec["t"])), rehearsal); path = os.path.join(HERE, name)
    if os.path.exists(path) and not rehearsal:
        print(f"refused: the gate record {name} exists and is not overwritten"); sys.exit(1)
    json.dump(rec, open(path, "w"), indent=1, default=str)
    print(json.dumps(dict(time=rec["time"], record=name, mode=mode, phase=phase, attempt=rec["attempt"], rehearsal=rehearsal, pass_all=rec["pass_all"], failed=[k for k, v in rec["conditions"].items() if v is not True],
                          release=(rec["release_commit"] or "")[:7], authorization=(rec["authorization_commit"] or "")[:7] or None, head=(rec["git_head"] or "")[:7], pins=rec["release_pins"]["n"], memory_level=rec["memory_level"], free_gb=rec["free_gb"])))
    sys.exit(exit_code(rec["pass_all"], rehearsal))


if __name__ == "__main__":
    main()
