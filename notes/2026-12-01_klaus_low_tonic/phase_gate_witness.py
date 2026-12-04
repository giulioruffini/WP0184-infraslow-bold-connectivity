"""Witness of the phase gate of the lower-tonic extension (phase_gate.py): its conditions on changed readings, without a simulation, a
launcher or a gate record; writes phase_gate_witness.json.

    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_low_tonic/phase_gate_witness.py

The gate separates its live reads (gather) from its conditions (evaluate, a pure function of the readings). This witness builds one set
of readings under which every condition of a first launch of phase base holds, checks that it passes, and then changes one reading at
a time: each change must fail the conditions named for it and no other. It covers the conditions of the handoff from the sweep, which
are new in this gate, and the ordinary conditions that this gate keeps from the gate of the completed study. The functions of that gate
that are unchanged here (scratch_entries, git_reads, ledger_facts, record_name, exit_code) were witnessed with it
(notes/2026-11-28_klaus_tdcslong/phase_gate_witness.json) and are not exercised again.

    sweep ledgers   sweep_ledger() on stand-in block folders in a temporary folder outside the repository: closed and complete; absent;
                    an open block; a stop; a stop followed by a resume that completes; a failed record; a record without completion;
                    a completion outside the queue; two releases
    admission       sweep_reads() with real runs of harmless shell commands (exit status 0, exit status 3, no result within the time
                    limit) and with a stand-in runner whose standard output is long: the status, the
                    size and hash of the output file and the byte count of the standard output are kept, the output file and its
                    temporary folder are gone, and no text of the standard output is in the record
    templates       admission_command(): both placeholders required
    arguments       arguments(): phase base needs the three sweep options, phase arm takes none
    conditions      evaluate() on the changed readings
    production ledgers  sweep_ledger() on the closed production ledgers that the same coordinator wrote in this repository (the three
                    blocks of the closing-edge control, from whose launcher the launcher of the sweep derives, and the two phases
                    and the benchmark of the long-record study), read where they lie and never written: each must read as closed in
                    order, of one release, without a stop and complete, and must pass every condition when its reading stands in
                    the place of the sweep ledger. This shows that the reader understands ledgers as the coordinator writes them;
                    it is no reading of the sweep

No reading here is of the real sweep block, of the real queue or of the machine.
"""
import copy, hashlib, importlib.util, json, os, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); GATE = os.path.join(HERE, "phase_gate.py")
spec = importlib.util.spec_from_file_location("phase_gate", GATE); G = importlib.util.module_from_spec(spec); spec.loader.exec_module(G)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); H = lambda c: c * 64; C40 = lambda s: (s + "0" * 40)[:40]
PRODUCTION_LEDGERS = ("notes/2026-11-28_klaus_tdcsup/base", "notes/2026-11-28_klaus_tdcsup/pos", "notes/2026-11-28_klaus_tdcsup/neg",          # closed blocks of the reviewed coordinator, read only
                      "notes/2026-11-28_klaus_tdcslong/base", "notes/2026-11-28_klaus_tdcslong/arm", "notes/2026-11-28_klaus_tdcslong/bench")


def ledger(tmp, name, rows, queue=("a", "b", "c")):
    """A stand-in sweep block folder with a queue and, unless rows is None, a ledger. Returns its path relative to the repository."""
    D = os.path.join(tmp, name); os.makedirs(D); json.dump(dict(queue=[dict(id=i) for i in queue]), open(os.path.join(D, "queue.json"), "w")); json.dump(dict(stand_in=True), open(os.path.join(D, "manifest.json"), "w"))
    if rows is not None:
        json.dump(dict(rows=rows), open(os.path.join(D, "ledger.json"), "w"))
    return os.path.relpath(D, ROOT)


def history(release="1234567", done=("a", "b", "c"), stop=None, close=True, failed=(), extra=()):
    rows = [dict(kind="block_open", release=release, attempt=1)]
    for j in done:
        rows += [dict(kind="job_start", job=j, attempt=1), dict(kind="job_done", job=j, attempt=1)]
    rows += [dict(kind="job_failed", job=j) for j in failed] + list(extra)
    return rows + ([dict(kind="block_done", release=release, stopped=stop, wall_s=10.0)] if close else [])


def passing(sweep):
    """Readings under which every condition of a first launch of phase base holds."""
    Q = H("1"); M = H("2"); Gs = H("3"); mp = "notes/2026-12-01_klaus_low_tonic/base/manifest.json"; ids = [f"rec{k}" for k in range(8)]
    led = dict(exists=False, sha256=None, attempts_of_this_release=0, problems=[], accepted=[], opens=[], closes=[], releases_in_ledger=[])
    L = dict(errors=[], queue_sha256=Q, manifest_sha256=M, manifest_queue_sha256=Q, manifest_path=mp, queue_ids=ids, sources={}, worker_pins=118, launch_problems=[], other_workers=[], ledger=led,
             binding=dict(manifest_sha=M, queue_sha=Q, phase="base", coordinator_sha256=H("4")), budget=dict(budget_s=18000.0, spent_s=0.0, problems=[]), memory_level=50, memory_level_second_start=35, free_gb=300.0, min_free_gb=60.0, workers=2, gates={}, runtime={},
             baselines=None)
    read = lambda out: dict(ok=True, out=out, error=None, cmd="stand-in")
    return dict(mode="run", phase="base", release="abcdef1", authorization=None, queue_sha=Q, audit_path="audit.json", audit_sha256=H("5"), audit=dict(pass_all=True, queue_sha256=Q, release_pins={mp: M, G.GATE: Gs}), disk_hashes={mp: M, G.GATE: Gs}, me=100,
                time="stand-in", t=1.0, gate_sha256=Gs, ps=read("100 1 1000 00:01 python phase_gate.py\n1 0 100 01:00 launchd\n"), power=read("Now drawing from 'AC Power'\n -InternalBattery-0\n"), lid=read('  |   "AppleClamshellCausesSleep" = No\n  |   "AppleClamshellState" = No\n'), scratch=dict(path="scratch", entries=[], errors=[]),
                flags={f: False for f in tuple(G.B.FLAGS) + G.EXTRA_FLAGS}, launcher=L, sweep=sweep, audit_bound_to="release", release_read=read(C40("abcdef1")), head_read=read(C40("f")), status=read(""), diff=read(""), audit_on_disk=read(C40("b")),
                audit_in_commit=read(C40("b")))


def main():
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), gate_sha256=sha(GATE), script_sha256=sha(os.path.abspath(__file__)), helpers_sha256=sha(G.HELPERS), checks={}); t0 = time.time(); read = lambda o: dict(ok=True, out=o, error=None, cmd="stand-in")
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcslow_gw_") as tmp:
        # ---- sweep ledgers
        cases = dict(closed_and_complete=history(), absent=None, open_block=history(close=False), stopped=history(done=("a",), stop="stopped after b"),
                     stopped_then_resumed_to_completion=history(done=("a",), stop="stopped after b") + [dict(kind="block_open", release="1234567", attempt=2), dict(kind="job_done", job="b", attempt=2), dict(kind="job_done", job="c", attempt=2), dict(kind="block_done", release="1234567", stopped=None)],
                     failed_record=history(done=("a", "b"), failed=("c",)), record_without_completion=history(done=("a", "b")), completion_outside_the_queue=history(extra=[dict(kind="job_done", job="x", attempt=1)]),
                     two_releases=history() + [dict(kind="block_open", release="7654321", attempt=1), dict(kind="block_done", release="7654321", stopped=None)])
        SL = {k: G.sweep_ledger(ledger(tmp, k, v)) for k, v in cases.items()}
        def sweep(ledger_reading, release="1234567", commit=None, ledger_commit=None, admission=None, template="check {release} {output}"):
            return dict(block="stand-in/sweep", release=release, admission_template=template, ledger=ledger_reading, release_read=read(C40(release) if commit is None else commit), ledger_release_read=read(C40("1234567") if ledger_commit is None else ledger_commit),
                        admission=dict(template_usable=True, ran=True, ok=True, code=0, error=None, wall_s=1.0, stdout_bytes=10, output=dict(written=True, bytes=1, sha256=H("6"))) if admission is None else admission)
        I0 = passing(sweep(SL["closed_and_complete"])); r0 = G.evaluate(copy.deepcopy(I0)); names = sorted(r0["conditions"]); sweep_names = sorted(k for k in names if k.startswith("sweep_"))
        out["checks"]["passing_readings"] = dict(conditions=len(names), sweep_conditions=sweep_names, failed=[k for k, v in r0["conditions"].items() if v is not True], pass_all=r0["pass_all"], pass_=bool(r0["pass_all"] is True and len(sweep_names) == 7))
        pl = {}                                                                 # ---- the same reader on closed production ledgers of the coordinator
        for b in PRODUCTION_LEDGERS:
            before = sha(os.path.join(ROOT, b, "ledger.json")); sl = G.sweep_ledger(b, ROOT); r = G.evaluate(passing(sweep(sl))); failed = sorted(k for k, v in r["conditions"].items() if v is not True)
            pl[b] = dict({k: sl[k] for k in ("exists", "sha256", "rows", "blocks_opened", "blocks_closed", "every_block_closed_in_order", "releases", "queue_records", "accepted_records", "completion_rows", "records_outside_the_queue", "failed_rows", "errors")},
                         stops=len(sl["stops"]), conditions_failed=failed, ledger_unchanged_by_the_read=bool(sha(os.path.join(ROOT, b, "ledger.json")) == before == sl["sha256"]),
                         ok=bool(r["pass_all"] is True and failed == [] and sl["exists"] is True and sl["errors"] == [] and len(sl["releases"]) == 1 and type(sl["queue_records"]) is int and sl["queue_records"] > 0
                                 and sl["accepted_records"] == sl["queue_records"] and sha(os.path.join(ROOT, b, "ledger.json")) == before == sl["sha256"]))
        out["checks"]["production_ledgers"] = dict(pl, pass_=bool(len(pl) == len(PRODUCTION_LEDGERS) and all(v["ok"] for v in pl.values())))
        rows = {}
        def case(name, change, expect):
            I = copy.deepcopy(I0); change(I); r = G.evaluate(I); failed = sorted(k for k, v in r["conditions"].items() if v is not True); rows[name] = dict(failed=failed, expected=sorted(expect), pass_all=r["pass_all"], ok=bool(failed == sorted(expect) and r["pass_all"] is False))
        setl = lambda key: (lambda I: I.update(sweep=sweep(SL[key])))
        case("no ledger in the sweep block", setl("absent"), ["sweep_complete", "sweep_ledger_closed", "sweep_ledger_of_the_given_release", "sweep_without_a_stop"])
        case("a block of the sweep is not closed", setl("open_block"), ["sweep_ledger_closed"])
        case("the sweep was stopped", setl("stopped"), ["sweep_complete", "sweep_without_a_stop"])
        case("the sweep was stopped and resumed to completion", setl("stopped_then_resumed_to_completion"), ["sweep_without_a_stop"])
        case("a record of the sweep failed", setl("failed_record"), ["sweep_complete"])
        case("a record of the sweep has no completion", setl("record_without_completion"), ["sweep_complete"])
        case("a completion outside the queue of the sweep", setl("completion_outside_the_queue"), ["sweep_complete"])
        case("the sweep ledger holds two releases", setl("two_releases"), ["sweep_ledger_of_the_given_release"])
        case("the ledger of the sweep names another commit than --sweep-release", lambda I: I.update(sweep=sweep(SL["closed_and_complete"], ledger_commit=C40("9"))), ["sweep_ledger_of_the_given_release"])
        case("--sweep-release is no commit", lambda I: I["sweep"].update(release_read=dict(ok=False, out="", error="exit status 128", cmd="git rev-parse")), ["sweep_ledger_of_the_given_release", "sweep_release_is_a_commit"])
        case("the admission of the sweep exits with status 1", lambda I: I["sweep"]["admission"].update(ok=False, code=1, error="exit status 1: refused"), ["sweep_admitted"])
        case("the admission of the sweep gives no result within the time limit", lambda I: I["sweep"]["admission"].update(ok=False, code=None, error="no result within 21600 s"), ["sweep_admitted"])
        case("the admission command lacks a placeholder", lambda I: I["sweep"].update(admission=dict(template_usable=False, ran=False)), ["sweep_admitted", "sweep_arguments_given"])
        case("no reading of the sweep", lambda I: I.update(sweep=None), sweep_names)
        out["checks"]["handoff_conditions"] = dict(rows, sweep_ledgers={k: {q: v[q] for q in ("exists", "blocks_opened", "blocks_closed", "every_block_closed_in_order", "releases", "stops", "queue_records", "accepted_records", "completion_rows", "records_outside_the_queue", "failed_rows", "errors")}
                                                                       for k, v in SL.items()}, pass_=bool(all(v["ok"] for v in rows.values())))
        # ---- ordinary conditions kept from the gate of the completed study
        rows = {}
        case("a simulation worker of another block runs", lambda I: I.update(ps=read(I["ps"]["out"] + "200 1 9000000 05:00 /venv/bin/python r1_tdcssweep.py record case.json\n")), ["no_other_worker"])
        case("a launcher of another block runs", lambda I: I.update(ps=read(I["ps"]["out"] + "201 1 9000 05:00 caffeinate -i /venv/bin/python r1_tdcssweep_run.py run sweep abc def\n202 201 9000 05:00 /venv/bin/python r1_tdcssweep_run.py run sweep abc def\n")), ["no_other_worker"])
        case("the frozen worker inventory of the launcher finds a worker", lambda I: I["launcher"].update(other_workers=[dict(pid=7)]), ["no_other_worker"])
        case("the process listing cannot be read", lambda I: I.update(ps=dict(ok=False, out="", error="no result within 20 s", cmd="ps")), ["no_other_worker", "process_listing_known"])
        case("the phase folder holds a ledger", lambda I: I["launcher"]["ledger"].update(exists=True, attempts_of_this_release=1), ["no_ledger"])
        case("a pinned file differs from its pin", lambda I: I["disk_hashes"].update({G.GATE: H("9")}), ["pins_match"])
        case("the manifest is not among the pins", lambda I: (I["audit"]["release_pins"].pop(I["launcher"]["manifest_path"]), I["disk_hashes"].pop(I["launcher"]["manifest_path"])), ["manifest_pinned"])
        case("the gate is not among the pins", lambda I: (I["audit"]["release_pins"].pop(G.GATE), I["disk_hashes"].pop(G.GATE)), ["gate_pinned"])
        case("the audit did not pass", lambda I: I["audit"].update(pass_all=False), ["audit_usable"])
        case("another queue hash", lambda I: I.update(queue_sha=H("8")), ["audit_usable", "queue_is_released"])
        case("the launcher's own gate has a problem", lambda I: I["launcher"].update(launch_problems=["fixture.json missing"]), ["file_gate_clean"])
        case("a read of the launcher raised", lambda I: I["launcher"].update(errors=["manifest: FileNotFoundError"]), ["launcher_reads_complete"])
        case("the elapsed budget is spent", lambda I: I["launcher"].update(budget=dict(budget_s=18000.0, spent_s=18000.0, problems=[])), ["budget_available"])
        case("an entry in the production scratch root", lambda I: I["scratch"].update(entries=[dict(name="rec0", is_dir=True, files=3, bytes=10, committed_intervals=1)]), ["scratch_entries_allowed"])
        case("a fixture permission is present", lambda I: I["flags"].update({G.EXTRA_FLAGS[0]: True}), ["fixture_permissions_withdrawn"])
        case("the fixture permission of the sweep is present", lambda I: I["flags"].update({G.EXTRA_FLAGS[1]: True}), ["fixture_permissions_withdrawn"])
        case("memory level below the second-start level", lambda I: I["launcher"].update(memory_level=20), ["memory"])
        case("free disk below two records", lambda I: I["launcher"].update(free_gb=100.0), ["disk"])
        case("battery power", lambda I: I.update(power=read("Now drawing from 'Battery Power'\n")), ["mains"])
        case("the lid is closed", lambda I: I.update(lid=read('  |   "AppleClamshellState" = Yes\n')), ["lid_open"])
        case("the state of the lid cannot be read", lambda I: I.update(lid=dict(ok=False, out="", error="no result within 20 s", cmd="ioreg")), ["lid_open"])
        case("a reading of the lid without its state", lambda I: I.update(lid=read("")), ["lid_open"])
        case("the release names no commit", lambda I: I.update(release_read=dict(ok=False, out="", error="exit status 128", cmd="git rev-parse")), ["release_is_a_commit"])
        case("the audit is not in the release commit", lambda I: I.update(audit_in_commit=read(C40("c"))), ["audit_is_in_the_release"])
        case("a tracked pinned file is modified", lambda I: I.update(status=read(" M notes/2026-12-01_klaus_low_tonic/base/manifest.json\n")), ["no_pinned_tracked_file_modified"])
        out["checks"]["ordinary_conditions"] = dict(rows, pass_=bool(all(v["ok"] for v in rows.values())))
        # ---- phase arm: no sweep option, admitted baselines
        rows = {}; bl = dict(problems=[], release="abcdef1", attempts=1, records=8, ids=8, ledger_path="base/ledger.json", ledger_sha256=H("a"), manifest_path="base/manifest.json", manifest_sha256=H("b"))
        def arm(I):
            I.update(phase="arm", sweep=None); I["launcher"].update(baselines=dict(bl), binding=dict(I["launcher"]["binding"], phase="arm")); I["audit"]["release_pins"].update({"base/ledger.json": H("a"), "base/manifest.json": H("b")}); I["disk_hashes"].update({"base/ledger.json": H("a"), "base/manifest.json": H("b")})
        Ia = copy.deepcopy(I0); arm(Ia); ra = G.evaluate(copy.deepcopy(Ia)); keep0 = I0
        def case_arm(name, change, expect):
            I = copy.deepcopy(Ia); change(I); r = G.evaluate(I); failed = sorted(k for k, v in r["conditions"].items() if v is not True); rows[name] = dict(failed=failed, expected=sorted(expect), ok=bool(failed == sorted(expect)))
        case_arm("a sweep reading is given to phase arm", lambda I: I.update(sweep=sweep(SL["closed_and_complete"])), ["no_sweep_option"])
        case_arm("the baselines are not admitted", lambda I: I["launcher"]["baselines"].update(problems=["a record is not accepted"]), ["baselines_admitted"])
        case_arm("the block of the baselines is not pinned", lambda I: I["audit"]["release_pins"].pop("base/ledger.json"), ["baseline_block_pinned"])
        out["checks"]["phase_arm"] = dict(rows, passing=dict(pass_all=ra["pass_all"], conditions=len(ra["conditions"]), sweep_conditions=[k for k in ra["conditions"] if k.startswith("sweep_")]), pass_=bool(ra["pass_all"] is True and all(v["ok"] for v in rows.values())
                                                                                                                                                                                            and not any(k.startswith("sweep_") for k in ra["conditions"])))
        # ---- the admission command: status only
        adm = {}; blockdir = ledger(tmp, "for_admission", history())
        def reading(template, timeout=60.0, runner=None):
            kw = {} if runner is None else dict(runner=runner)
            before = set(os.listdir(tempfile.gettempdir())); r = G.sweep_reads(dict(sweep_block=blockdir, sweep_release="1234567", sweep_admission=template), timeout=timeout, **kw); left = sorted(x for x in set(os.listdir(tempfile.gettempdir())) - before if x.startswith("tn0486_tdcslow_gate_"))
            return r["admission"], left
        a, left = reading('/bin/sh -c "printf status > {output}; echo admitted {release}"')
        adm["exit_status_0"] = dict(a, temporary_folders_left=left, ok=bool(a["ran"] and a["ok"] is True and a["code"] == 0 and a["output"]["written"] and a["output"]["bytes"] == 6 and a["output"]["sha256"] == hashlib.sha256(b"status").hexdigest() and not left and "out" not in a))
        a, left = reading('/bin/sh -c "echo refused: {release} is not admitted 1>&2; exit 3 # {output}"')
        adm["exit_status_3"] = dict(a, temporary_folders_left=left, ok=bool(a["ran"] and a["ok"] is False and a["code"] == 3 and "refused" in (a["error"] or "") and a["output"]["written"] is False and not left))
        a, left = reading('/bin/sh -c "sleep 5; echo {release} {output}"', timeout=1.0)
        adm["no_result_within_the_time_limit"] = dict(a, temporary_folders_left=left, ok=bool(a["ran"] and a["ok"] is False and a["code"] is None and "no result within" in (a["error"] or "") and not left))
        secret = "value-that-must-not-be-kept " * 400
        class Done:
            returncode = 0; stdout = secret; stderr = ""
        def long_output(cmd, **kw):
            open(cmd[-1], "w").write(secret); return Done()
        a, left = reading("report {release} {output}", runner=long_output); text = json.dumps(a)
        adm["long_standard_output"] = dict({k: v for k, v in a.items()}, temporary_folders_left=left, ok=bool(a["ok"] is True and a["stdout_bytes"] == len(secret) and "value-that-must-not-be-kept" not in text and a["output"]["bytes"] == len(secret) and not left))
        a, left = reading("report {release}")
        adm["template_without_the_output_placeholder"] = dict(a, ok=bool(a["template_usable"] is False and a["ran"] is False))
        out["checks"]["admission_command"] = dict(adm, pass_=bool(all(v["ok"] for v in adm.values())))
    # ---- templates and arguments
    tp = dict(both=G.admission_command("python report.py --release {release} --output {output}", "abc", "/tmp/x"), without_output=G.admission_command("python report.py --release {release}", "abc", "/tmp/x"), without_release=G.admission_command("python report.py --output {output}", "abc", "/tmp/x"),
              empty=G.admission_command("", "abc", "/tmp/x"), unbalanced_quote=G.admission_command('python "report.py {release} {output}', "abc", "/tmp/x"), inside_one_argument=G.admission_command('/bin/sh -c "x {release} > {output}"', "abc", "/tmp/x"))
    out["checks"]["templates"] = dict(tp, pass_=bool(tp["both"] == ["python", "report.py", "--release", "abc", "--output", "/tmp/x"] and tp["without_output"] is None and tp["without_release"] is None and tp["empty"] is None and tp["unbalanced_quote"] is None
                                                     and tp["inside_one_argument"] == ["/bin/sh", "-c", "x abc > /tmp/x"]))
    S3 = ["--sweep-block", "b", "--sweep-release", "1234567", "--sweep-admission", "c {release} {output}"]; base = ["run", "base", "abcdef1", H("1"), "audit.json"]; pr = lambda argv: G.arguments(argv)[4]
    ar = dict(base_with_the_three_options=pr(base + S3), base_without_them=pr(base), base_with_two_of_them=pr(base + S3[:4]), arm_without_them=pr(["run", "arm"] + base[2:]), arm_with_them=pr(["run", "arm"] + base[2:] + S3), option_without_value=pr(base + ["--sweep-block"]),
              option_twice=pr(base + S3 + ["--sweep-block", "b"]), resume_without_authorization=pr(["resume"] + base[1:] + S3), resume_with_authorization=pr(["resume"] + base[1:] + S3 + ["--authorization-commit", "1234567"]), rehearsal=pr(base + S3 + ["--rehearsal"]),
              parsed=G.arguments(base + S3)[3])
    out["checks"]["arguments"] = dict(ar, pass_=bool(ar["base_with_the_three_options"] is None and "needs --sweep-block" in (ar["base_without_them"] or "") and "needs --sweep-block" in (ar["base_with_two_of_them"] or "") and ar["arm_without_them"] is None
                                                     and "takes no sweep option" in (ar["arm_with_them"] or "") and "needs one value" in (ar["option_without_value"] or "") and "needs one value" in (ar["option_twice"] or "")
                                                     and "needs --authorization-commit" in (ar["resume_without_authorization"] or "") and ar["resume_with_authorization"] is None and ar["rehearsal"] is None
                                                     and ar["parsed"] == dict(sweep_block="b", sweep_release="1234567", sweep_admission="c {release} {output}")))
    out["exit_codes"] = dict(passing=G.exit_code(True, False), passing_rehearsal=G.exit_code(True, True), failing=G.exit_code(False, False))
    out["wall_s"] = time.time() - t0; out["pass_all"] = bool(all(v["pass_"] for v in out["checks"].values()) and out["exit_codes"] == dict(passing=0, passing_rehearsal=1, failing=1))
    json.dump(out, open(os.path.join(HERE, "phase_gate_witness.json"), "w"), indent=1, default=str); print(json.dumps({k: v["pass_"] for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"]); return out


if __name__ == "__main__":
    sys.exit(0 if main()["pass_all"] else 1)
