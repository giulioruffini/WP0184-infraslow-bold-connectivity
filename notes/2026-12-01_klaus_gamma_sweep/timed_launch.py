"""Timed launch of the tonic sweep: one background command that waits until a due time, checks the machine, runs the reviewed launch
gate and, only if every check and the gate pass, starts the launcher under caffeinate.

    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_gamma_sweep/timed_launch.py --due 2026-12-02T23:00:00 \
        --release <release-commit> --queue-sha <queue-sha256> --audit <release_audit.json> [--phase sweep] [--max-late-s S] [--dry-run]
    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_gamma_sweep/timed_launch.py --witness <output.json>

The due time is local time. The process waits inside itself until the due time. It runs once: it never reschedules itself for another
time and never reuses an earlier gate result.

A wait that overruns its due time refuses. Armed before the due time, the wrapper has to proceed within MAX_LATE_S (300 s) of it. If
the wait ends later, as it does when the machine sleeps through the due time and wakes hours afterwards, the wrapper refuses with the
condition due_time_missed before any machine check: no probe is read, the gate is not called and no launcher is started, so that a
launch never moves silently to a time nobody chose. Armed after the due time, the wrapper proceeds at once, whatever the lateness:
that is a late arming after a late release, the decision of the person who arms it, and the evidence marks it. --max-late-s sets
another bound, in seconds, for one arming; the bound used is in the evidence.

When it proceeds, in this order:

    1. mains power     `pmset -g batt` reports 'AC Power'
    2. open lid        `ioreg -r -k AppleClamshellState -d 4` shows "AppleClamshellState" = No; an unreadable state refuses
    3. idle allocation no simulation process of any r1_tdcs* block is running: no process run by a Python interpreter or held by
                       caffeinate whose command line names an r1_tdcs* source (workers and launchers); a shell or a search that only
                       quotes such a name is listed in the evidence and is not a simulation process
    4. launch gate     launch_gate.py <phase> <release> <queue-sha256> <audit> exits 0, and the record it wrote was written by this
                       run of it, passes and names this phase, release and queue
    5. launcher        caffeinate -i <python> r1_tdcssweep_run.py run <phase> <release> <queue-sha256>, from manuscript/code/ping

A failed check stops the sequence there: the later checks do not run, the gate is not called after a failed check, and no launcher is
started. Before the launcher starts, or at a refusal, one evidence file is written in this folder: the scheduled command line, the due
time, the time of arming, the time at which the wait ended with its lateness and the bound on it, the time of each check with its raw
reading, the gate outcome with the path and SHA-256 of the gate record, and the start time of the launcher. A refusal writes the same
record with the failed condition and exits with code 3. With --dry-run the sequence stops where the launcher would start: the evidence
is written and nothing is started.

The time budget of the release starts when the launcher opens its ledger (the launcher's own t0). This file opens no ledger, imports
no simulation source and starts no clock of the block; the gate it calls reads files and the process table only. During the wait it
holds a power assertion (`caffeinate -i -w <own pid>`), which is not a simulation process; --no-wait-assertion leaves it out. The
launcher replaces this process (exec), so the exit code of the background command is the launcher's.

--witness exercises this file without any simulation, gate or launcher: every refusal path and the pass path with injected probe
results and an injected clock, and the three machine probes once with their real readings as information.
"""
import argparse, hashlib, json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); PING = os.path.join(ROOT, "manuscript", "code", "ping")
GATE = os.path.join(HERE, "launch_gate.py"); LAUNCHER = "r1_tdcssweep_run.py"; PATTERN = "r1_tdcs"; REFUSED = 3; WAIT_STEP_S = 30.0
MAX_LATE_S = 300.0                                                              # armed before its due time, the wrapper refuses if its wait ends more than this long after the due time
MISSED = "due_time_missed"                                                      # the condition of that refusal; it precedes every machine check
ORDER = ("mains_power", "lid_open", "idle_allocation", "launch_gate")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def stamp(t):
    return time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(t))


def out_of(*cmd):
    r = subprocess.run(cmd, capture_output=True, text=True); return r.stdout


def probe_power():
    raw = out_of("pmset", "-g", "batt"); first = raw.splitlines()[0] if raw.strip() else ""
    return dict(command="pmset -g batt", raw=raw.strip(), ok=bool("AC Power" in first))


def probe_lid():
    raw = out_of("ioreg", "-r", "-k", "AppleClamshellState", "-d", "4"); m = re.findall(r'"AppleClamshellState"\s*=\s*(\w+)', raw)
    return dict(command="ioreg -r -k AppleClamshellState -d 4", raw=[ln.strip() for ln in raw.splitlines() if "AppleClamshellState" in ln], states=m, ok=bool(m and all(x == "No" for x in m)))


def classify(rows, mine=()):
    """Of the process rows (pid, etime, command) whose command line names an r1_tdcs* source: those that are simulation processes,
    which are the ones run by a Python interpreter or held by caffeinate, and those that only quote such a name (a shell that wraps a
    command line, a search, a pager). A wrapped worker or launcher is listed on its own as a Python process. Processes of mine (this
    process and its ancestors) are left out."""
    sim = []; other = []
    for pid, etime, cmd in rows:
        if pid in mine or PATTERN not in cmd:
            continue
        prog = os.path.basename(cmd.split()[0]).lower(); row = dict(pid=pid, etime=etime, command=cmd[:200])
        (sim if (prog.startswith("python") or prog == "caffeinate") else other).append(row)
    return sim, other


def probe_processes():
    """Simulation processes of any r1_tdcs* block: workers and launchers, apart from this process and its ancestors."""
    mine = {os.getpid()}; pid = os.getpid()
    for _ in range(12):
        s = out_of("ps", "-o", "ppid=", "-p", str(pid)).strip()
        if not s.isdigit() or int(s) <= 1:
            break
        pid = int(s); mine.add(pid)
    rows = []
    for ln in out_of("ps", "-axo", "pid=,etime=,command=").splitlines():
        parts = ln.split(None, 2)
        if len(parts) == 3 and parts[0].isdigit():
            rows.append((int(parts[0]), parts[1], parts[2]))
    sim, other = classify(rows, mine)
    return dict(command="ps -axo pid=,etime=,command=", pattern=PATTERN, raw=sim, not_simulation_processes=other, ok=not sim)


def probe_gate(phase, release, queue_sha, audit, python=sys.executable):
    """The reviewed launch gate, run now as its own process; its record is read back and must be the one this run wrote."""
    record = os.path.join(HERE, f"launch_gate_{phase}.json"); t0 = time.time(); cmd = [python, GATE, phase, release, queue_sha, audit]
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=PING); rec = json.load(open(record)) if os.path.exists(record) else None
    return dict(command=" ".join(cmd), cwd=PING, exit_code=r.returncode, stdout=r.stdout.strip()[-2000:], stderr=r.stderr.strip()[-2000:], started=t0, record=record, record_sha256=(sha(record) if rec is not None else None), record_content=rec)


def gate_ok(g, phase, release, queue_sha):
    """Whether a gate outcome releases the launch: exit 0 and a record written by this run that passes and names this phase, release and queue."""
    rec = g.get("record_content") or {}; why = []
    if g.get("exit_code") != 0:
        why.append(f"gate exit code {g.get('exit_code')}")
    if not rec:
        why.append("no gate record")
    else:
        if rec.get("pass_all") is not True:
            why.append("gate record does not pass: " + ", ".join(k for k, v in (rec.get("conditions") or {}).items() if not v))
        if not isinstance(rec.get("t"), (int, float)) or rec["t"] < g.get("started", float("inf")):
            why.append("gate record is older than this run of the gate")
        if (rec.get("phase"), rec.get("release"), rec.get("queue_sha256_given")) != (phase, release, queue_sha):
            why.append("gate record names another phase, release or queue")
    return why


def launch(cmd, cwd):
    os.chdir(cwd); os.execvp(cmd[0], cmd)


REAL = dict(power=probe_power, lid=probe_lid, processes=probe_processes, gate=probe_gate, launch=launch, clock=time.time, sleep=time.sleep)


def run(args, probes=None, evidence_dir=HERE, argv=None):
    """The whole sequence. probes: replacements of the machine probes, the gate, the launch, the clock and the sleep (witness only)."""
    bound = float(args.max_late_s)
    if not (0.0 <= bound < float("inf")):                                       # also refuses a value that is not a number
        raise SystemExit(f"--max-late-s must be a finite number of seconds, zero or more; got {args.max_late_s}")
    P = dict(REAL, **(probes or {})); now = P["clock"]; armed = now(); due = time.mktime(time.strptime(args.due, "%Y-%m-%dT%H:%M:%S"))
    cmd = ["caffeinate", "-i", args.python, LAUNCHER, "run", args.phase, args.release, args.queue_sha]
    ev = dict(file=None, scheduled_command=" ".join(argv if argv is not None else sys.argv), wrapper=os.path.relpath(os.path.abspath(__file__), ROOT), wrapper_sha256=sha(os.path.abspath(__file__)), pid=os.getpid(),
              phase=args.phase, release=args.release, queue_sha256=args.queue_sha, audit=args.audit, dry_run=bool(args.dry_run), due=args.due, due_local=stamp(due), due_epoch=due, armed=stamp(armed), armed_epoch=armed,
              armed_after_the_due_time=bool(armed >= due), max_late_s=bound, max_late_s_default=MAX_LATE_S, launcher_command=" ".join(cmd), launcher_cwd=os.path.relpath(PING, ROOT), checks=[], refused=None, launcher=None,
              budget="the time budget of the release starts at the launcher's block opening; this wrapper opens no ledger and starts no clock of the block")
    ev["file"] = os.path.join(evidence_dir, f"timed_launch_{args.phase}_{time.strftime('%Y%m%d_%H%M%S', time.localtime(armed))}.json")
    if os.path.exists(ev["file"]):
        raise SystemExit(f"evidence file exists: {ev['file']}")
    def save():
        with open(ev["file"] + ".tmp", "w") as fh:
            json.dump(ev, fh, indent=1, default=str)
        os.replace(ev["file"] + ".tmp", ev["file"])
    holder = None
    if armed < due and not args.no_wait_assertion and probes is None:
        holder = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())]); ev["wait_assertion"] = dict(command=f"caffeinate -i -w {os.getpid()}", pid=holder.pid)
    slept = 0.0
    while now() < due:                                                          # the wait: inside this process, until the due time and no longer
        step = min(WAIT_STEP_S, max(due - now(), 0.01)); P["sleep"](step); slept += step
    t_due = now(); late = t_due - due; ev.update(waited_s=slept, proceeded=stamp(t_due), proceeded_epoch=t_due, late_by_s=late)
    ev["due_time"] = dict(armed=ev["armed"], due=ev["due_local"], proceeded=ev["proceeded"], late_by_s=late, max_late_s=bound, armed_after_the_due_time=bool(armed >= due), bound_applies=bool(armed < due), ok=bool(armed >= due or late <= bound),
                          rule="armed before the due time, the wrapper refuses if its wait ends more than max_late_s after the due time; armed after the due time, it proceeds at once")
    if not ev["due_time"]["ok"]:                                                # the wait overran its due time, as after a sleep through it: refuse before any machine check
        ev["refused"] = dict(condition=MISSED, time=stamp(now()), not_run=list(ORDER), launcher_started=False, armed=ev["armed"], due=ev["due_local"], proceeded=ev["proceeded"], late_by_s=late, max_late_s=bound); save()
        print(json.dumps(dict(refused=MISSED, late_by_s=late, max_late_s=bound, evidence=ev["file"]))); return REFUSED
    def check(name, fn):
        t = now(); r = fn(); ev["checks"].append(dict(name=name, time=stamp(t), time_epoch=t, **r)); return r
    r = check("mains_power", P["power"])
    if r["ok"]:
        r = check("lid_open", P["lid"])
    if r["ok"]:
        r = check("idle_allocation", P["processes"])
    if r["ok"]:
        t = now(); g = P["gate"](args.phase, args.release, args.queue_sha, args.audit); why = gate_ok(g, args.phase, args.release, args.queue_sha); r = dict(ok=not why)
        ev["checks"].append(dict(name="launch_gate", time=stamp(t), time_epoch=t, ok=not why, problems=why, command=g.get("command"), exit_code=g.get("exit_code"), stdout=g.get("stdout"), stderr=g.get("stderr"),
                                 record=(os.path.relpath(g["record"], ROOT) if g.get("record") else None), record_sha256=g.get("record_sha256"), record_time=(g.get("record_content") or {}).get("time"),
                                 record_pass_all=(g.get("record_content") or {}).get("pass_all"), record_failed=[k for k, v in ((g.get("record_content") or {}).get("conditions") or {}).items() if not v]))
    if not r["ok"]:
        ev["refused"] = dict(condition=ev["checks"][-1]["name"], time=stamp(now()), not_run=[n for n in ORDER[len(ev["checks"]):]], launcher_started=False); save()
        print(json.dumps(dict(refused=ev["refused"]["condition"], evidence=ev["file"]))); return REFUSED
    t = now(); ev["launcher"] = dict(command=" ".join(cmd), cwd=os.path.relpath(PING, ROOT), start=stamp(t), start_epoch=t, started=not args.dry_run,
                                     note=("dry run: the sequence stops here and nothing is started" if args.dry_run else "the launcher replaces this process directly after this record is written"))
    save(); print(json.dumps(dict(passed=True, dry_run=bool(args.dry_run), evidence=ev["file"], start=ev["launcher"]["start"])))
    if args.dry_run:
        return 0
    sys.stdout.flush(); P["launch"](cmd, PING); return 0


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--due"); ap.add_argument("--release"); ap.add_argument("--queue-sha"); ap.add_argument("--audit"); ap.add_argument("--phase", default="sweep"); ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--dry-run", action="store_true"); ap.add_argument("--no-wait-assertion", action="store_true"); ap.add_argument("--witness")
    ap.add_argument("--max-late-s", type=float, default=MAX_LATE_S, help="armed before the due time, refuse if the wait ends more than this many seconds after it (default: MAX_LATE_S)")
    return ap


def witness(path):
    """Every refusal path and the pass path with injected probes and an injected clock; no gate, launcher or simulation is run. Each
    case writes its evidence into a temporary folder; the evidence of the case is kept in the witness record."""
    import glob, tempfile
    ok_p = lambda: dict(command="injected", raw="Now drawing from 'AC Power'", ok=True); ok_l = lambda: dict(command="injected", raw=['"AppleClamshellState" = No'], states=["No"], ok=True); ok_i = lambda: dict(command="injected", pattern=PATTERN, raw=[], ok=True)
    base = ["--due", "2026-12-02T23:00:00", "--release", "0123abc", "--queue-sha", "f" * 64, "--audit", "notes/audit.json"]; due = time.mktime(time.strptime("2026-12-02T23:00:00", "%Y-%m-%dT%H:%M:%S")); rows = {}
    def case(name, t_start, extra=(), expect=None, jump=None, **over):          # jump = (k, seconds): during the k-th step of the wait the machine sleeps, and the clock advances by that much more
        calls = []; clock = [t_start]; state = dict(evidence_exists_at_launch=None, file=None)
        def wrap(k, fn):
            def f(*a, **kw):
                calls.append(k); return fn(*a, **kw)
            return f
        def gate(phase, release, queue_sha, audit):
            t0 = clock[0]; clock[0] += 2.0; rec = dict(pass_all=True, conditions=dict(pins_match=True), t=clock[0], time=stamp(clock[0]), phase=phase, release=release, queue_sha256_given=queue_sha)
            return dict(command="injected gate", exit_code=0, stdout="", stderr="", started=t0, record=os.path.join(HERE, "launch_gate_sweep.json"), record_sha256="0" * 64, record_content=rec)
        def sleep_(s):
            calls.append("sleep"); clock[0] += s + (jump[1] if jump and calls.count("sleep") == jump[0] else 0.0)
        with tempfile.TemporaryDirectory(prefix="tn0486_timed_launch_") as tmp:
            def launch_(cmd, cwd):                                              # stands in for the exec of the launcher: records the call and whether the evidence file was already complete on disk
                fs_ = glob.glob(os.path.join(tmp, "timed_launch_*.json")); state["evidence_exists_at_launch"] = bool(len(fs_) == 1 and json.load(open(fs_[0])).get("launcher")); state["launched"] = [list(cmd), cwd]
            P = dict(power=ok_p, lid=ok_l, processes=ok_i, gate=gate, launch=launch_); P.update(over); P = {k: wrap(k, v) for k, v in P.items()}; P.update(clock=lambda: clock[0], sleep=sleep_)
            args = parser().parse_args(base + list(extra))
            code = run(args, P, evidence_dir=tmp, argv=["timed_launch.py"] + base + list(extra)); fs = glob.glob(os.path.join(tmp, "timed_launch_*.json")); ev = json.load(open(fs[0])) if len(fs) == 1 else None
        seq = [c for c in calls if c != "sleep"]; row = dict(exit_code=code, calls=seq, sleeps=calls.count("sleep"), waited_s=(ev or {}).get("waited_s"), late_by_s=(ev or {}).get("late_by_s"), max_late_s=(ev or {}).get("max_late_s"),
                                                             due_time=(ev or {}).get("due_time"), jump=(dict(step=jump[0], seconds=jump[1]) if jump else None), evidence_files=len(fs), refused=(ev or {}).get("refused"),
                                                             checks=[dict(name=c["name"], ok=c["ok"]) for c in (ev or {}).get("checks", [])], launcher=(ev or {}).get("launcher"), launched=state.get("launched"),
                                                             evidence_written_before_the_launch=state["evidence_exists_at_launch"], evidence=ev)
        row["ok"] = bool(ev is not None and expect(row)); rows[name] = row
    refused_at = lambda cond, calls: (lambda r: r["exit_code"] == REFUSED and (r["refused"] or {}).get("condition") == cond and r["calls"] == calls and r["launched"] is None and r["launcher"] is None and (r["refused"] or {}).get("launcher_started") is False)
    bad = lambda **kw: (lambda: dict(command="injected", ok=False, **kw))
    case("battery_power", due + 1, expect=refused_at("mains_power", ["power"]), power=bad(raw="Now drawing from 'Battery Power'"))
    case("closed_lid", due + 1, expect=refused_at("lid_open", ["power", "lid"]), lid=bad(raw=['"AppleClamshellState" = Yes'], states=["Yes"]))
    case("unreadable_lid", due + 1, expect=refused_at("lid_open", ["power", "lid"]), lid=bad(raw=[], states=[]))
    case("running_simulation_process", due + 1, expect=refused_at("idle_allocation", ["power", "lid", "processes"]), processes=bad(pattern=PATTERN, raw=[dict(pid=4242, etime="03:10", command="python r1_tdcslow.py record case.json")]))
    def failing_gate(phase, release, queue_sha, audit):
        return dict(command="injected gate", exit_code=1, stdout="", stderr="", started=due, record="x", record_sha256="1" * 64, record_content=dict(pass_all=False, conditions=dict(pins_match=False, mains=True), t=due + 5, time="t", phase=phase, release=release, queue_sha256_given=queue_sha))
    def stale_gate(phase, release, queue_sha, audit):
        return dict(command="injected gate", exit_code=0, stdout="", stderr="", started=due + 10, record="x", record_sha256="2" * 64, record_content=dict(pass_all=True, conditions=dict(pins_match=True), t=due - 3600.0, time="t", phase=phase, release=release, queue_sha256_given=queue_sha))
    def other_gate(phase, release, queue_sha, audit):
        return dict(command="injected gate", exit_code=0, stdout="", stderr="", started=due, record="x", record_sha256="3" * 64, record_content=dict(pass_all=True, conditions=dict(pins_match=True), t=due + 5, time="t", phase=phase, release="fedcba9", queue_sha256_given=queue_sha))
    def no_record_gate(phase, release, queue_sha, audit):
        return dict(command="injected gate", exit_code=0, stdout="", stderr="", started=due, record=None, record_sha256=None, record_content=None)
    for nm, g in (("failing_gate", failing_gate), ("gate_record_of_an_earlier_run", stale_gate), ("gate_record_of_another_release", other_gate), ("gate_without_record", no_record_gate)):
        case(nm, due + 1, expect=refused_at("launch_gate", ["power", "lid", "processes", "gate"]), gate=g)
    passed = lambda dry: (lambda r: r["exit_code"] == 0 and r["refused"] is None and [c["name"] for c in r["checks"]] == list(ORDER) and all(c["ok"] for c in r["checks"]) and (r["launcher"] or {}).get("started") is (not dry)
                          and (r["launcher"] or {}).get("command") == "caffeinate -i " + sys.executable + " r1_tdcssweep_run.py run sweep 0123abc " + "f" * 64)
    case("pass_dry_run", due + 1, extra=["--dry-run"], expect=lambda r: passed(True)(r) and r["calls"] == ["power", "lid", "processes", "gate"] and r["launched"] is None)
    case("pass_with_an_injected_launch", due + 1, expect=lambda r: passed(False)(r) and r["calls"] == ["power", "lid", "processes", "gate", "launch"] and r["evidence_written_before_the_launch"] is True
         and r["launched"] == [["caffeinate", "-i", sys.executable, "r1_tdcssweep_run.py", "run", "sweep", "0123abc", "f" * 64], PING])
    case("armed_before_the_due_time", due - 3600.0, extra=["--dry-run"], expect=lambda r: passed(True)(r) and r["sleeps"] == 120 and abs(r["waited_s"] - 3600.0) < 1e-6 and 0.0 <= r["late_by_s"] < 1e-6 and r["evidence"]["armed_after_the_due_time"] is False
         and r["due_time"]["bound_applies"] is True and r["due_time"]["ok"] is True)
    case("armed_after_the_due_time", due + 7200.0, extra=["--dry-run"], expect=lambda r: passed(True)(r) and r["sleeps"] == 0 and r["waited_s"] == 0.0 and abs(r["late_by_s"] - 7200.0) < 1e-6 and r["evidence"]["armed_after_the_due_time"] is True
         and r["due_time"]["bound_applies"] is False and r["late_by_s"] > r["max_late_s"] == MAX_LATE_S)   # a late arming proceeds at once although it is later than the bound
    # The wait overruns the due time. Each of these cases is armed one hour before the due time, and the machine sleeps during the tenth 30-s step of the wait, so the clock stands 3330 s before the due time when that step
    # begins; the jump is chosen so that the wait ends the stated time after the due time. A refusal must precede every probe: no reading, no gate, no launch.
    missed = lambda late, bound: (lambda r: refused_at(MISSED, [])(r) and r["checks"] == [] and r["sleeps"] == 10 and abs(r["late_by_s"] - late) < 1e-6 and r["refused"]["not_run"] == list(ORDER) and abs(r["refused"]["late_by_s"] - late) < 1e-6
                                  and r["refused"]["max_late_s"] == bound == r["max_late_s"] and r["due_time"]["bound_applies"] is True and r["due_time"]["ok"] is False and r["evidence"]["armed_after_the_due_time"] is False)
    inside = lambda late, bound: (lambda r: passed(True)(r) and r["calls"] == ["power", "lid", "processes", "gate"] and r["launched"] is None and r["sleeps"] == 10 and abs(r["late_by_s"] - late) < 1e-6 and r["max_late_s"] == bound
                                  and r["due_time"]["bound_applies"] is True and r["due_time"]["ok"] is True and r["evidence"]["armed_after_the_due_time"] is False)
    case("slept_through_the_due_time", due - 3600.0, jump=(10, 3300.0 + 25500.0), expect=missed(25500.0, MAX_LATE_S))
    case("woke_just_inside_the_bound", due - 3600.0, extra=["--dry-run"], jump=(10, 3300.0 + MAX_LATE_S - 1.0), expect=inside(MAX_LATE_S - 1.0, MAX_LATE_S))
    case("woke_just_past_the_bound", due - 3600.0, jump=(10, 3300.0 + MAX_LATE_S + 1.0), expect=missed(MAX_LATE_S + 1.0, MAX_LATE_S))
    case("bound_lowered_by_argument", due - 3600.0, extra=["--max-late-s", "60"], jump=(10, 3300.0 + 120.0), expect=missed(120.0, 60.0))
    case("bound_raised_by_argument", due - 3600.0, extra=["--max-late-s", "900", "--dry-run"], jump=(10, 3300.0 + 600.0), expect=inside(600.0, 900.0))
    invalid = {}                                                                # a bound that is negative, not a number or infinite is refused when the wrapper is armed, before any wait
    for v in ("-1", "nan", "inf"):
        with tempfile.TemporaryDirectory(prefix="tn0486_timed_launch_") as tmp:
            try:
                run(parser().parse_args(base + ["--max-late-s", v, "--dry-run"]), dict(power=bad(raw="injected"), lid=ok_l, processes=ok_i, gate=failing_gate, launch=lambda cmd, cwd: None, clock=lambda: due + 1.0, sleep=lambda s: None), evidence_dir=tmp,
                    argv=["timed_launch.py"]); invalid[v] = "accepted"
            except SystemExit as e:
                invalid[v] = "refused at arming: " + str(e)
    inv = dict(values=invalid, ok=bool(all(x.startswith("refused at arming") for x in invalid.values())))
    ps_rows = [(101, "10:00", "/x/.venv/bin/python r1_tdcssweep.py record case.json"), (102, "10:00", "caffeinate -i ../.venv/bin/python r1_tdcslow_run.py run base abc def"), (103, "00:01", "/bin/zsh -c cd ping && python r1_tdcssweep.py check sweep"),
               (104, "00:01", "pgrep -fl r1_tdcs"), (105, "02:00", "/x/.venv/bin/python other_job.py"), (106, "00:05", "/x/.venv/bin/python notes/timed_launch.py --due 2026-12-02T23:00:00"), (107, "00:05", "/x/Python r1_tdcsup_run.py run pos a b")]
    sim, other = classify(ps_rows, mine={106}); sim2, _ = classify(ps_rows + [(108, "00:01", "/x/python r1_tdcssweep_run.py run sweep a b")], mine={106, 108})
    cls = dict(rows=[list(r_) for r_ in ps_rows], simulation_pids=[r_["pid"] for r_ in sim], quoting_only_pids=[r_["pid"] for r_ in other], own_and_ancestors_left_out=[r_["pid"] for r_ in sim2],
               ok=bool([r_["pid"] for r_ in sim] == [101, 102, 107] and [r_["pid"] for r_ in other] == [103, 104] and [r_["pid"] for r_ in sim2] == [101, 102, 107]))
    for r_ in rows.values():
        r_["launched"] = r_["launched"] and [list(r_["launched"][0]), r_["launched"][1]]
    real = dict(mains_power=probe_power(), lid_open=probe_lid(), idle_allocation=probe_processes())
    out = dict(created=stamp(time.time()), wrapper=os.path.relpath(os.path.abspath(__file__), ROOT), wrapper_sha256=sha(os.path.abspath(__file__)), gate=os.path.relpath(GATE, ROOT), gate_sha256=sha(GATE), max_late_s_default=MAX_LATE_S,
               due_time_condition=MISSED, cases=rows, process_classification=cls, invalid_bound=inv,
               real_probes=dict(readings=real, note="the three machine probes read once on this machine, as information: they show that the commands run and are parsed here; the idle-allocation reading lists whatever "
                                                    "r1_tdcs* process ran at that moment and is no condition of this witness"),
               not_exercised="the real launch gate and the real launcher: the gate needs a release audit, which does not exist before the release, and the launcher starts production",
               scope="injected probe results and an injected clock; no simulation, no launch gate, no launcher, no ledger", pass_all=bool(all(r["ok"] for r in rows.values()) and len(rows) == 17 and cls["ok"] and inv["ok"]))
    json.dump(out, open(path, "w"), indent=1, default=str); print(json.dumps({k: v["ok"] for k, v in rows.items()}, indent=1)); print("pass_all", out["pass_all"]); return 0 if out["pass_all"] else 1


def main():
    ap = parser(); args = ap.parse_args()
    if args.witness:
        return witness(args.witness)
    if not (args.due and args.release and args.queue_sha and args.audit):
        ap.error("--due, --release, --queue-sha and --audit are required")
    return run(args)


if __name__ == "__main__":
    sys.exit(main())
