"""Evaluates, before any record of a phase of the lower-tonic extension exists, the rules that the pinned report script applies to the
manifest and the queue of that phase when it admits the phase at the closure, and writes <phase>_queue_admission_check.json.

    TMPDIR=<scratch folder> manuscript/code/.venv/bin/python notes/2026-12-01_klaus_low_tonic/queue_admission_check.py <base|arm>

Derived file: arm_queue_admission_check.py of the completed study (notes/2026-11-28_klaus_tdcslong, SHA-256 e40b772d...) with the
declared diff patches/queue_admission_check.patch. The function rules() is unchanged. Changed: the phase is an argument, so that the
queue of phase base is evaluated before its release as well; the pinned report is given the block name of the extension; the
configuration is low_tonic_config.json; and the controls of phase base are those that its rules can refuse.

admit_phase of r1_tdcslong_report.py first reads the manifest, the queue and the ledger, then requires the manifest to bind the
configuration, the report script, the worker and the queue, and the queue to hold exactly the cases that the configuration declares
(cfg["arms_planned"]), in its order, each with its key, tonic state, initial vector, arm and field value, its reference, and no
difference from the baseline of its state and key outside the arm (case_core). A queue that fails one of these rules could be run and
never admitted. The launcher does not evaluate them: its gate compares the queue with the cases that it rebuilds.

The statements are the report script's own. They are taken from the source of admit_phase by its syntax tree, from its first
statement to the loop over the queue and the declared cases, without the one assignment that reads the ledger (the phase has none;
an empty list of rows is passed instead), and executed in the namespace of the imported report script. Nothing after the loop runs:
the ledger rules and the records are evaluated at the closure. The baseline facts that the loop reads are the queue of phase base by
identifier, which is what admit_phase returns for phase base.

Controls. The same statements run on copies of the phase folder in a temporary folder, each with one change of the queue and a
manifest that names the changed queue, so that the refusal comes from the rule under test. Phase arm: two records exchanged, another
field value, another key outside the arm. Phase base: two records exchanged, another tonic increment, a key outside the declared
variation (the hash of the complete case), a nonzero field value. Each must be refused with the message of its rule.

The script imports the report script, which imports numpy and the node constants; it runs no simulation and writes only its record.
"""
import ast, hashlib, importlib.util, inspect, json, os, shutil, sys, tempfile, textwrap, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); PING = os.path.join(ROOT, "manuscript", "code", "ping"); D = os.path.relpath(HERE, ROOT)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def rules(RP):
    """The statements of admit_phase from its first statement to the loop over the queue and the declared cases, without the assignment
    of the ledger rows, as a function (B, phase, cfg, cfg_sha, base, rows) in the namespace of the report script. Returns (function,
    first and last source line, number of statements)."""
    f = ast.parse(textwrap.dedent(inspect.getsource(RP.admit_phase))).body[0]; first = inspect.getsourcelines(RP.admit_phase)[1]
    body = f.body[1:] if (isinstance(f.body[0], ast.Expr) and isinstance(getattr(f.body[0], "value", None), ast.Constant)) else f.body
    loop = next(i for i, st in enumerate(body) if isinstance(st, ast.For) and isinstance(st.iter, ast.Call) and getattr(st.iter.func, "id", "") == "zip")
    reads_rows = lambda st: isinstance(st, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "rows" for t in st.targets); kept = [st for st in body[:loop + 1] if not reads_rows(st)]
    if len(body[:loop + 1]) - len(kept) != 1:
        raise SystemExit("admit_phase does not read the ledger rows in one assignment before its queue rules: the statements cannot be taken by this script")
    args = ast.arguments(posonlyargs=[], args=[ast.arg(arg=a) for a in ("B", "phase", "cfg", "cfg_sha", "base", "rows")], kwonlyargs=[], kw_defaults=[], defaults=[])
    g = ast.FunctionDef(name="queue_rules_of_admit_phase", args=args, body=kept + [ast.Return(value=ast.Constant(value=True))], decorator_list=[], returns=None, type_comment=None, type_params=[])
    mod = ast.Module(body=[g], type_ignores=[]); ast.fix_missing_locations(mod); ns = {}; exec(compile(mod, "<queue rules of admit_phase>", "exec"), RP.__dict__, ns)
    return ns["queue_rules_of_admit_phase"], [first + kept[0].lineno - 1, first + kept[-1].end_lineno - 1], len(kept)


def verdict(fn, B, phase, cfg, cfg_sha, base):
    try:
        return dict(admitted=bool(fn(B, phase, cfg, cfg_sha, base, [])), refusal=None)
    except ValueError as e:
        return dict(admitted=False, refusal=str(e))


BLOCK = "fit_tdcslow"                                                           # the block name of the extension, which the manifests of both phases must carry


def main():
    phase = sys.argv[1] if len(sys.argv) == 2 and sys.argv[1] in ("base", "arm") else None
    if phase is None:
        print(__doc__); sys.exit(2)
    sys.path.insert(0, PING); spec = importlib.util.spec_from_file_location("r1_tdcslong_report", os.path.join(PING, "r1_tdcslong_report.py")); RP = importlib.util.module_from_spec(spec); spec.loader.exec_module(RP); RP.BLOCK = BLOCK
    cfgp = os.path.join(HERE, "low_tonic_config.json"); cfg = json.load(open(cfgp)); cfg_sha = sha(cfgp); A = os.path.join(HERE, phase); bq = json.load(open(os.path.join(HERE, "base", "queue.json")))["queue"]
    base = dict(phase="base", queue={c["id"]: c for c in bq}) if phase == "arm" else None; fn, lines, n = rules(RP); before = {f: sha(os.path.join(A, f)) for f in sorted(os.listdir(A))}; live = verdict(fn, A, phase, cfg, cfg_sha, base); ctl = []

    def control(name, want, change):
        with tempfile.TemporaryDirectory() as T:
            for f in ("manifest.json", "queue.json"):
                shutil.copy2(os.path.join(A, f), os.path.join(T, f))
            q = json.load(open(os.path.join(T, "queue.json"))); change(q["queue"]); json.dump(q, open(os.path.join(T, "queue.json"), "w"), indent=1)
            man = json.load(open(os.path.join(T, "manifest.json"))); man["queue_sha256"] = sha(os.path.join(T, "queue.json")); man["ids"] = [c["id"] for c in q["queue"]]; json.dump(man, open(os.path.join(T, "manifest.json"), "w"), indent=1)
            v = verdict(fn, T, phase, cfg, cfg_sha, base); ctl.append(dict(control=name, must_refuse_with=want, refusal=v["refusal"], pass_=bool(v["admitted"] is False and v["refusal"] and want in v["refusal"])))
    control("two records of the queue exchanged", "in its order", lambda q: q.__setitem__(slice(0, 2), [q[1], q[0]]))
    if phase == "arm":
        control("a record with another field value", "declared arm and polarization", lambda q: q[0]["field"].__setitem__("u_mv", q[0]["field"]["u_mv"] / 2))
        control("a record with another key outside the arm", "outside the arm", lambda q: q[0].__setitem__("ell", q[0]["ell"] + 0.05))
    else:
        control("a record with another tonic increment", "does not carry the key, tonic state and initial vector", lambda q: q[0]["field"]["tonic"].__setitem__("dp_per_s", 0.0))
        control("a record with another key outside the declared variation", "is not the baseline case that the configuration declares by hash", lambda q: q[0].__setitem__("ell", q[0]["ell"] + 0.05))
        control("a record with a field", "is not the baseline case that the configuration declares by hash", lambda q: q[0]["field"].__setitem__("u_mv", 0.25))
    unchanged = before == {f: sha(os.path.join(A, f)) for f in sorted(os.listdir(A))}; declared = cfg["arms_planned"] if phase == "arm" else cfg["baselines"]
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), script_sha256=sha(os.path.abspath(__file__)), report_sha256=sha(os.path.join(PING, "r1_tdcslong_report.py")), function="r1_tdcslong_report.admit_phase", block=BLOCK, phase=phase, source_lines=lines, statements=n,
               omitted="the assignment of the ledger rows; an empty list is passed", queue_sha256=before.get("queue.json"), manifest_sha256=before.get("manifest.json"), base_queue_sha256=sha(os.path.join(HERE, "base", "queue.json")),
               configuration_sha256=cfg_sha, declared_records=len(declared), queue_records=len(json.load(open(os.path.join(A, "queue.json")))["queue"]), live=live, controls=ctl, phase_folder_unchanged=unchanged,
               pass_all=bool(live["admitted"] is True and ctl and all(c["pass_"] for c in ctl) and unchanged),
               scope="the rules of admit_phase on the manifest and the queue; its rules on the ledger and on the records are evaluated at the closure")
    json.dump(out, open(os.path.join(HERE, f"{phase}_queue_admission_check.json"), "w"), indent=1); print(json.dumps({k: out[k] for k in ("created", "phase", "pass_all", "source_lines", "statements", "live", "phase_folder_unchanged", "declared_records", "queue_records")}))
    for c in ctl:
        print(c["pass_"], "|", c["control"], "|", c["refusal"])
    sys.exit(0 if out["pass_all"] else 1)


if __name__ == "__main__":
    main()
