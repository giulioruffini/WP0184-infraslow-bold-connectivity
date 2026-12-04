"""Runs the witnesses of the two further repairs on the four sources of commit 655ded6, the preparation that Kaiti's second review held
(notes/2026-11-28_kaiti_tdcslong_review/repair/DECISION.md), to show which rows fail on the behavior that the review found: a
publication journal that is not checked against the files that the case requires, and job rows of a ledger that are not bound to the
attempt that encloses them. No trajectory is integrated. The old sources are read from git into a temporary folder and imported from
there; the witness functions are those of the current files:
    publication      the publication witness of r1_tdcslong_check.py (stand-in files), with r1_tdcslong resolved to the old worker
    lineage          lineage_witnesses of r1_tdcslong_run.py, called with the old launcher module (stand-in blocks, no record)
    report_lineage   lineage_witnesses of r1_tdcslong_report.py, called with the old report module (stand-in phases, no record)
    launcher         repair_witnesses of r1_tdcslong_run.py, called with the old launcher module; its blocks are assembled around saved
                     records of the process witness and of the fixture of the current worker, so it runs after the refreshed evidence
    report_phases    phase_witnesses of r1_tdcslong_report.py, called with the old report module, on saved records of the same fixture
A row is one scenario of a witness. A row is called new when the evidence of the preparation at 655ded6 (superseded_655ded6/) does not
hold it; the other rows are those of the first repair, which the old sources already satisfy. Among the new rows, a refusal row is
expected to fail on the old sources, and a control (a valid set that is published, a valid history that is admitted, an interrupted
publication that completes) is expected to pass on both. The adaptations that make the current witnesses callable on the old modules
are listed in the output and change no row:
    launcher   the module constant HERE of the old launcher is set to the code folder, because the old file hashes the frozen coordinator
               beside itself and would not find it in the temporary folder
    report     the module constants ROOT, NOTES, CONFIG and REFERENCE of the old report are set, because it computes them from its own path
The script also runs two witnesses of 655ded6, unchanged, on the current sources, and records why they no longer pass: the publication
witness of its check script on the current worker (it staged a set of files without the all-parcel demodulation that its case
declares) and the phase witness of its report on the current report (it wrote ledgers without job_start rows). These are the reasons
why the current witnesses stage another set and write the start rows.
Writes superseded_655ded6/new_witnesses_on_655ded6.json; the superseded folder is the place for evidence on the old sources.

    cd manuscript/code/ping && ../.venv/bin/python ../../../notes/2026-11-28_klaus_tdcslong/old_behavior_655ded6.py [small]
With the argument small only the parts that need no saved record run (publication, lineage, report_lineage), and nothing is written.
"""
import contextlib, hashlib, importlib.util, io, json, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); CODE = os.path.join(ROOT, "manuscript", "code", "ping"); COMMIT = "655ded6"
SOURCES = ("r1_tdcslong.py", "r1_tdcslong_check.py", "r1_tdcslong_run.py", "r1_tdcslong_report.py"); OLD = os.path.join(HERE, "superseded_655ded6"); OUT = os.path.join(OLD, "new_witnesses_on_655ded6.json")
THREADS = dict(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
ADAPTATIONS = ["launcher: HERE of the old launcher module set to the code folder, where the frozen coordinator lies that it hashes",
               "report: ROOT, NOTES, CONFIG and REFERENCE of the old report module set to those of the current report module"]
EARLIER_ADAPTATION = "for the run of the earlier phase witness on the current report, the file path of the old report module is also set to that of the current one, because that witness looks for the saved fixture records beside its own file"
SMALL = ("publication_part", "lineage_part"); FULL = SMALL + ("records_part", "earlier_part")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def old_sources(tmp):
    """The four sources as committed at COMMIT, written into tmp. Returns their SHA-256."""
    out = {}
    for f in SOURCES:
        b = subprocess.run(["git", "show", f"{COMMIT}:manuscript/code/ping/{f}"], cwd=ROOT, capture_output=True, check=True).stdout; open(os.path.join(tmp, f), "wb").write(b); out[f"manuscript/code/ping/{f}"] = hashlib.sha256(b).hexdigest()
    return out


def rows(d, prefix=""):
    """The rows of a witness result as {name: verdict}: every dictionary that carries the key ok and holds no further such dictionary. A
    group that only sums its rows is not counted as a row."""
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
    """What the named failing rows recorded: status, reason and the comparisons of the folders, or the problems of an admission."""
    keep = ("status", "reason", "refused", "problems", "admitted", "record_folder_unchanged", "output_folder_unchanged", "added_to_the_record_folder", "result_in_the_output_folder", "pass_all", "comparator_calls", "accepted_in_attempt", "statements_equal")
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


def run(fn):
    try:
        r = fn(); rw = rows(r); return dict(pass_=bool(r.get("pass_")), rows=rw, failing=detail(r, {k for k, v in rw.items() if not v}), problem=r.get("problem") or (r.get("saved_pair") or {}).get("problem"))
    except Exception as e:
        return dict(pass_=False, raised=repr(e)[:300], rows={}, failing={})


def publication_part(tmp):
    """The current publication witness with r1_tdcslong resolved to the old worker."""
    os.remove(os.path.join(tmp, "r1_tdcslong_check.py")); sys.path.insert(0, CODE); sys.path.insert(0, tmp)
    import r1_tdcslong as lg
    assert os.path.dirname(os.path.abspath(lg.__file__)) == os.path.abspath(tmp), lg.__file__
    ck = load(os.path.join(CODE, "r1_tdcslong_check.py"), "r1_tdcslong_check"); assert ck.lg is lg
    return dict(publication=run(ck.w_publication))


def old_modules(tmp):
    """The current launcher and report modules, and the old ones loaded from tmp under other names with the adaptations of the docstring."""
    sys.path.insert(0, CODE)
    import r1_tdcslong_run as new_lr, r1_tdcslong_report as new_rp
    old_lr = load(os.path.join(tmp, "r1_tdcslong_run.py"), "old_r1_tdcslong_run"); old_rp = load(os.path.join(tmp, "r1_tdcslong_report.py"), "old_r1_tdcslong_report")
    old_lr.HERE = new_lr.HERE; old_rp.ROOT = new_rp.ROOT; old_rp.NOTES = new_rp.NOTES; old_rp.CONFIG = new_rp.CONFIG; old_rp.REFERENCE = new_rp.REFERENCE; return new_lr, new_rp, old_lr, old_rp


def lineage_part(tmp):
    """The attempt-lineage witnesses of launcher and report on the old modules: stand-in folders, no record."""
    new_lr, new_rp, old_lr, old_rp = old_modules(tmp); return dict(lineage=run(lambda: new_lr.lineage_witnesses(m=old_lr)), report_lineage=run(lambda: new_rp.lineage_witnesses(m=old_rp)))


def records_part(tmp):
    """The repair witnesses of the launcher and the phase witnesses of the report on the old modules, around saved records of the current worker."""
    new_lr, new_rp, old_lr, old_rp = old_modules(tmp); return dict(launcher=run(lambda: new_lr.repair_witnesses(m=old_lr)), report_phases=run(lambda: new_rp.phase_witnesses(m=old_rp)))


def earlier_part(tmp):
    """The publication witness of the check script of COMMIT, unchanged, on the current worker: its record commands and why they are refused."""
    sys.path.insert(0, CODE)
    import r1_tdcslong as lg
    assert os.path.dirname(os.path.abspath(lg.__file__)) == os.path.abspath(CODE), lg.__file__
    ck = load(os.path.join(tmp, "r1_tdcslong_check.py"), "check_of_655ded6"); buf = io.StringIO(); raised = None
    with contextlib.redirect_stdout(buf):
        try:
            ck.w_publication()
        except Exception as e:
            raised = repr(e)[:200]
    calls = [json.loads(l) for l in buf.getvalue().splitlines() if l.startswith('{"status"')]; why = "does not list the all-parcel demodulation"; root = os.path.join(lg.WIT_DIR, "publication")
    if os.path.isdir(root):                                                     # the folder of that witness, which it removes itself only when it ends
        import shutil; shutil.rmtree(root)
    out = dict(earlier_publication_witness_on_the_current_worker=dict(record_commands=len(calls), refused=sum(c.get("status") == "refused" for c in calls), accepted=sum(c.get("status") == "ok" for c in calls),
                                                                        refused_for_the_missing_demodulation=sum(why in str(c.get("error")) for c in calls), reason=why, witness_ended=raised is None, raised=raised,
                                                                        first_refusal=next((str(c.get("error"))[:330] for c in calls if str(c.get("error", "")).startswith("publish: the publication journal " + why)), None)))
    # the phase witness of the report of COMMIT, unchanged, calling the current report: its ledgers hold no job_start row
    new_rp = load(os.path.join(CODE, "r1_tdcslong_report.py"), "r1_tdcslong_report")              # by path: the old check script has put the temporary folder first in the module path
    assert os.path.dirname(os.path.abspath(new_rp.__file__)) == os.path.abspath(CODE), new_rp.__file__
    old_rp = load(os.path.join(tmp, "r1_tdcslong_report.py"), "report_of_655ded6"); old_rp.ROOT = new_rp.ROOT; old_rp.NOTES = new_rp.NOTES; old_rp.CONFIG = new_rp.CONFIG; old_rp.REFERENCE = new_rp.REFERENCE
    old_rp.__file__ = new_rp.__file__                                           # the old witness looks for the saved fixture records beside its own file
    try:
        r = old_rp.phase_witnesses(m=new_rp); rw = rows(r); adm = r.get("admitted") or {}
        out["earlier_phase_witness_on_the_current_report"] = dict(pass_=bool(r.get("pass_")), rows=len(rw), rows_failing=sum(1 for v in rw.values() if not v), admitted=bool(adm.get("ok")), reason=str(adm.get("error"))[:330], refused_for_a_missing_start_row=bool("has no job_start row" in str(adm.get("error"))),
                                                                  problem=r.get("problem"))
    except Exception as e:
        out["earlier_phase_witness_on_the_current_report"] = dict(pass_=False, raised=repr(e)[:300])
    return out


def earlier_rows():
    """The rows that the evidence of the preparation at COMMIT holds, by witness, from the files of superseded_655ded6/."""
    ck = json.load(open(os.path.join(OLD, "checks.json")))["checks"]; ru = json.load(open(os.path.join(OLD, "run_witnesses.json")))["repairs"]; rw = json.load(open(os.path.join(OLD, "report_witness.json")))["checks"]["phases"]
    return dict(publication=set(rows(ck["publication"])), launcher=set(rows(ru)), report_phases=set(rows(rw)))


if __name__ == "__main__":
    PARTS = dict(publication_part=publication_part, lineage_part=lineage_part, records_part=records_part, earlier_part=earlier_part)
    if len(sys.argv) == 3 and sys.argv[1] in PARTS:
        sys.stdout = sys.stderr; res = PARTS[sys.argv[1]](sys.argv[2]); sys.__stdout__.write("\nRESULT " + json.dumps(res) + "\n"); sys.exit(0)
    small = len(sys.argv) == 2 and sys.argv[1] == "small"; res = {}; t0 = time.time(); current = {f"manuscript/code/ping/{f}": sha(os.path.join(CODE, f)) for f in SOURCES}
    for part in (SMALL if small else FULL):                                     # each part in its own process and its own copy of the old sources
        with tempfile.TemporaryDirectory(prefix="tn0486_tdcslong_655ded6_") as tmp:
            old = old_sources(tmp); p = subprocess.run([sys.executable, os.path.abspath(__file__), part, tmp], cwd=CODE, env=dict(os.environ, **THREADS), capture_output=True, text=True)
        line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
        res.update(json.loads(line[-1][7:]) if line else {part: dict(pass_=False, raised=f"exit code {p.returncode}: " + p.stderr[-600:], rows={}, failing={})})
    before = earlier_rows(); wit = {}; earlier = res.pop("earlier_publication_witness_on_the_current_worker", None); earlier_ph = res.pop("earlier_phase_witness_on_the_current_report", None)
    for k, v in res.items():
        new = {n: ok for n, ok in v["rows"].items() if n not in before.get(k, set())}; ear = {n: ok for n, ok in v["rows"].items() if n in before.get(k, set())}
        wit[k] = dict(pass_=v["pass_"], raised=v.get("raised"), problem=v.get("problem"), rows=len(v["rows"]), new_rows=len(new), new_rows_failing=sorted(n for n, ok in new.items() if not ok), new_rows_passing=sorted(n for n, ok in new.items() if ok),
                      earlier_rows=len(ear), earlier_rows_failing=sorted(n for n, ok in ear.items() if not ok), earlier_rows_absent=sorted(before.get(k, set()) - set(v["rows"])), failing=v["failing"])
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), commit=COMMIT, sources_of_the_commit=old, witness_sources=current, scope="the witnesses of the two further repairs that integrate nothing, run on the four sources of this commit; a new row that passes "
               "here does not distinguish the old behavior from the new: it is a control, or a rule that the old sources already had", adaptations=ADAPTATIONS, adaptation_of_the_earlier_phase_witness=EARLIER_ADAPTATION, witnesses=wit, earlier_publication_witness_on_the_current_worker=earlier, earlier_phase_witness_on_the_current_report=earlier_ph, wall_s=time.time() - t0)
    print(json.dumps({k: {q: (len(v[q]) if isinstance(v[q], list) else v[q]) for q in ("pass_", "raised", "problem", "rows", "new_rows", "new_rows_failing", "new_rows_passing", "earlier_rows", "earlier_rows_failing", "earlier_rows_absent")} for k, v in wit.items()}, indent=1))
    if small:
        print("small parts only: nothing written")
        for k, v in wit.items():
            print(k, "new rows that pass on the old sources:", json.dumps(v["new_rows_passing"], indent=1))
        sys.exit(0)
    print(json.dumps(earlier, indent=1)); print(json.dumps(earlier_ph, indent=1)); json.dump(out, open(OUT, "w"), indent=1); print("written", os.path.relpath(OUT, ROOT))
