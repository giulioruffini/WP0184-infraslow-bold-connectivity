"""Runs the witnesses of the repair on the four sources of commit fe87584, the preparation that Kaiti's review held
(notes/2026-11-28_kaiti_tdcslong_review/REVIEW.md), to show which of them fail on the behavior that the review found. No trajectory:
only the witnesses that integrate nothing are run (geometry and publication of r1_tdcslong_check.py, repair_witnesses of
r1_tdcslong_run.py, the record and phase witnesses of r1_tdcslong_report.py). The old sources are read from git into a temporary
folder and imported from there; the witness functions are those of the current files. The adaptations below make the current
witnesses callable on the old modules, and nothing else is changed:
    worker     write_journal did not exist: the journal is written with the three fields that the old final stage wrote
               released took no layout: the layout argument is dropped
               three guards in a temporary copy of the check script (GUARDS) turn an exception of the old worker into a failed
               row: in the verification, the release map and the retirement of the geometry witness, and where the publication
               witness alters a genesis file that the old worker has already removed; a guard cannot make a row pass
    launcher   the scratch-sampler file of an assembled block is rewritten in the merged form that the old report read; the sampler row of
               repair_witnesses is left out, and the old sampler class is probed directly with the same injected read error
    report     the module constants ROOT, NOTES, CONFIG and REFERENCE are set, because the old file computes them from its own path
Writes superseded_fe87584/repair_witnesses_on_fe87584.json; the superseded folder is the place for evidence on the old sources.

    cd manuscript/code/ping && ../.venv/bin/python ../../../notes/2026-11-28_klaus_tdcslong/old_behavior.py
"""
import importlib.util, json, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); CODE = os.path.join(ROOT, "manuscript", "code", "ping"); COMMIT = "fe87584"
SOURCES = ("r1_tdcslong.py", "r1_tdcslong_check.py", "r1_tdcslong_run.py", "r1_tdcslong_report.py"); OUT = os.path.join(HERE, "superseded_fe87584", "repair_witnesses_on_fe87584.json")
THREADS = dict(OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


GUARDS = (
    # geometry: an exception in the old verification or in the old release map is recorded as the problem of the row
    ("""edit(P, w, fn); mans, pr, _ = lg.verify_derived(P, G, L, segs); rel = lg.released(P, L); gone, err = retire(v, P, segs); held = len(mans)""",
     """edit(P, w, fn)
        try:
            mans, pr, _ = lg.verify_derived(P, G, L, segs)
        except Exception as e_:
            mans, pr = [], [f"the verification raised {e_!r}"]
        try:
            rel = lg.released(P, L)
        except Exception as e_:
            rel = {}; pr = pr + [f"the release map raised {e_!r}"]
        gone, err = retire(v, P, segs); held = len(mans)"""),
    # geometry: an exception in the old retirement is recorded like a refusal
    ("""        try:
            Rv.retire_fast(); err = None
        except lg.Refused as e:
            err = str(e)[:200]""",
     """        try:
            Rv.retire_fast(); err = None
        except Exception as e:
            err = repr(e)[:200]"""),
    # publication: the row that alters the genesis file needs the record folder, which the old worker has removed by then
    ("""gp = json.load(open(P["genesis"])); g2 = dict(gp, pins_sha256="0" * 64); open(P["genesis"], "wb").write(lg.canon(g2)); refused("genesis_file_of_other_pins", h["cp"], "genesis file of the record differs"); open(P["genesis"], "wb").write(lg.canon(gp))""",
     """if os.path.exists(P["genesis"]):
        gp = json.load(open(P["genesis"])); g2 = dict(gp, pins_sha256="0" * 64); open(P["genesis"], "wb").write(lg.canon(g2)); refused("genesis_file_of_other_pins", h["cp"], "genesis file of the record differs"); open(P["genesis"], "wb").write(lg.canon(gp))
    else:
        rows["genesis_file_of_other_pins"] = dict(status="not run: the record folder with its genesis file is gone", ok=False)"""))


def old_sources(tmp):
    """The four sources as committed at COMMIT, written into tmp."""
    for f in SOURCES:
        open(os.path.join(tmp, f), "wb").write(subprocess.run(["git", "show", f"{COMMIT}:manuscript/code/ping/{f}"], cwd=ROOT, capture_output=True, check=True).stdout)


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


def worker_part(tmp):
    """The current geometry and publication witnesses with r1_tdcslong resolved to the old worker."""
    sys.path.insert(0, CODE); sys.path.insert(0, tmp)
    import r1_tdcslong as lg
    assert os.path.dirname(os.path.abspath(lg.__file__)) == os.path.abspath(tmp), lg.__file__
    def write_journal(R):                                                       # the statement of the old final stage
        SD = R.P["final"]; files = sorted(os.path.relpath(os.path.join(dp, f), SD) for dp, _, fs in os.walk(SD) for f in fs); files = [f for f in files if not f.startswith("results")] + [f for f in files if f.startswith("results")]
        lg.write_canon(R.P["publish"], dict(id=R.cid, result=os.path.join("results", R.cid + ".json"), files=[dict(rel=f, sha256=lg.sha_file(os.path.join(SD, f)), bytes=os.path.getsize(os.path.join(SD, f))) for f in files]))
    old_released = lg.released; lg.write_journal = write_journal; lg.released = lambda P, L=None: old_released(P)
    src = open(os.path.join(CODE, "r1_tdcslong_check.py")).read()              # the current witnesses, with three guards so that an exception of the old worker ends one row and not the witness
    for a, b in GUARDS:
        assert src.count(a) == 1, a[:80]
        src = src.replace(a, b)
    open(os.path.join(tmp, "r1_tdcslong_check.py"), "w").write(src); sys.path.insert(0, tmp)       # the frozen modules that the worker imports put their own folder first again
    import r1_tdcslong_check as ck
    assert os.path.dirname(os.path.abspath(ck.__file__)) == os.path.abspath(tmp), ck.__file__
    out = {}
    for name, fn in (("geometry", ck.w_geometry), ("publication", ck.w_publication)):
        try:
            r = fn(); out[name] = dict(pass_=bool(r.get("pass_")), rows=rows(r))
        except Exception as e:
            out[name] = dict(pass_=False, raised=repr(e)[:300], rows={})
    return out


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec); sys.modules[name] = mod; spec.loader.exec_module(mod); return mod


def launcher_part(tmp):
    """The current repair witnesses of the launcher and the record and phase witnesses of the report, called on the old modules."""
    sys.path.insert(0, CODE)
    import r1_tdcslong_run as new_lr, r1_tdcslong_report as new_rp
    from pathlib import Path
    old_lr = load(os.path.join(tmp, "r1_tdcslong_run.py"), "old_r1_tdcslong_run"); old_rp = load(os.path.join(tmp, "r1_tdcslong_report.py"), "old_r1_tdcslong_report")
    old_rp.ROOT = new_rp.ROOT; old_rp.NOTES = new_rp.NOTES; old_rp.CONFIG = new_rp.CONFIG; old_rp.REFERENCE = new_rp.REFERENCE
    def merged(D):                                                              # the form of disk.json that the old report read
        p = os.path.join(D, "disk.json")
        if os.path.exists(p):
            d = json.load(open(p))
            if isinstance(d, dict) and isinstance(d.get("attempts"), list) and d["attempts"]:
                a = d["attempts"][-1]; json.dump(dict(peak_bytes=a.get("peak_bytes") or {}, sum_peak_bytes=a.get("sum_peak_bytes") or 0, free_gb_min=a.get("free_gb_min"), samples=a.get("samples") or 0, every_s=a.get("every_s")), open(p, "w"))
    out = {}; old_sampler = old_lr.DiskSampler
    try:                                                                        # the sampler row of repair_witnesses reads fields that an old attempt record does not have: that row runs on the current sampler and is left out, and the old sampler is probed below
        old_lr.DiskSampler = new_lr.DiskSampler; r = new_lr.repair_witnesses(m=old_lr, prepare=merged); out["launcher"] = dict(pass_=bool(r.get("pass_")), rows={k: v for k, v in rows(r).items() if k != "scratch_sampler"})
    except Exception as e:
        out["launcher"] = dict(pass_=False, raised=repr(e)[:300], rows={})
    finally:
        old_lr.DiskSampler = old_sampler
    import contextlib, io
    import r1_stage3b as s3b
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcslong_old_") as t:       # the old sampler itself: an injected read error, then a second sampler on the same file
        d1 = os.path.join(t, "sampled"); os.makedirs(d1); fb = os.path.join(d1, "f.bin"); open(fb, "wb").write(b"x" * 5000); dp = os.path.join(t, "disk.json"); real = s3b.free_gb; n = dict(k=0)
        def failing():
            n["k"] += 1
            if n["k"] >= 2:
                raise RuntimeError("injected free-disk read error")
            return real()
        s3b.free_gb = failing
        try:
            with contextlib.redirect_stderr(io.StringIO()):
                smp = old_sampler(dict(case=d1), dp, every_s=0.05); smp.start(); time.sleep(0.5); smp.stop()
        finally:
            s3b.free_gb = real
        rec = json.load(open(dp)); open(fb, "wb").write(b"x" * 100); smp = old_sampler(dict(case=d1), dp, every_s=0.05); smp.start(); time.sleep(0.5); smp.stop(); rec2 = json.load(open(dp))
        r1 = {"a failed read leaves an attempt marked failed with its error": bool(rec.get("status") == "failed" and rec.get("error")),
              "a retry is a separate attempt with its own peak": bool(isinstance(rec2.get("attempts"), list) and len(rec2["attempts"]) == 2 and (rec2["attempts"][-1].get("peak_bytes") or {}).get("case") == 100)}
        out["launcher_sampler"] = dict(pass_=all(r1.values()), rows=r1, record_after_failure=rec, record_after_retry=rec2)
    try:
        r = new_rp.phase_witnesses(m=old_rp); out["report_phases"] = dict(pass_=bool(r.get("pass_")), rows=rows(r))
    except Exception as e:
        out["report_phases"] = dict(pass_=False, raised=repr(e)[:300], rows={})
    # the pin binding of a single record: the saved baseline of the in-process witnesses, with the worker pin of its sidecar set to zeros
    import shutil
    W = Path(CODE) / "cache_noise_ensemble" / "r1_scratch" / "witness_tdcslong" / "continuation" / "out_U"; rps = sorted((W / "results").glob("*.json")) if (W / "results").is_dir() else []
    if not rps:
        out["report_record_pins"] = dict(pass_=False, raised="the saved record of the in-process witnesses is absent", rows={})
    else:
        cid = json.loads(rps[0].read_text())["id"]; case = json.loads((W / "continuation" / (cid + ".json")).read_text())["genesis"]["case"]
        with tempfile.TemporaryDirectory(prefix="tn0486_tdcslong_old_") as t:
            t = Path(t)
            for sub in ("results", "records", "continuation", "norm"):
                shutil.copytree(W / sub, t / sub)
            sp = t / "records" / (cid + ".json"); side = json.loads(sp.read_text()); side["meta"]["pins"]["manuscript/code/ping/r1_tdcslong.py"] = "0" * 64; sp.write_text(json.dumps(side))
            try:
                old_rp.admit_record(t, case, windows=len(case["windows"])); refused = False; why = None
            except ValueError as e:
                refused = True; why = str(e)[:200]
        out["report_record_pins"] = dict(pass_=refused, rows={"record with a zeroed worker pin is refused": refused}, reason=why)
    return out


if __name__ == "__main__":
    if len(sys.argv) == 3:
        part = dict(worker=worker_part, launcher=launcher_part)[sys.argv[1]]; sys.stdout = sys.stderr; res = part(sys.argv[2]); sys.__stdout__.write("\nRESULT " + json.dumps(res) + "\n"); sys.exit(0)
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcslong_fe87584_") as tmp:
        old_sources(tmp); res = {}; t0 = time.time()
        for part in ("worker", "launcher"):
            p = subprocess.run([sys.executable, os.path.abspath(__file__), part, tmp], cwd=CODE, env=dict(os.environ, **THREADS), capture_output=True, text=True)
            line = [l for l in p.stdout.splitlines() if l.startswith("RESULT ")]
            res.update(json.loads(line[-1][7:]) if line else {part: dict(pass_=False, raised=f"exit code {p.returncode}: " + p.stderr[-400:], rows={})})
    failing = {k: sorted(n for n, ok in v["rows"].items() if not ok) for k, v in res.items()}; passing = {k: sorted(n for n, ok in v["rows"].items() if ok) for k, v in res.items()}
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), commit=COMMIT, scope="the witnesses of the repair that integrate nothing, run on the four sources of this commit; a witness that passes here does not distinguish the old behavior from the new",
               adaptations=["worker: journal written with the fields of the old final stage (record, result, files)", "worker: released called without the layout",
                            "check script: three guards in a temporary copy turn an exception of the old worker into a failed row (geometry: verification, release map, retirement; publication: the row that alters a genesis file the old worker has removed)", "launcher: disk.json of an assembled block rewritten in the merged form of the old report; the sampler row of repair_witnesses left out and the old sampler class probed directly",
                            "report: ROOT, NOTES, CONFIG and REFERENCE set to those of the current report module"],
               witnesses={k: dict(pass_=v["pass_"], raised=v.get("raised"), rows_failing=len(failing[k]), rows_passing=len(passing[k])) for k, v in res.items()}, rows_failing=failing, rows_passing=passing, wall_s=time.time() - t0)
    json.dump(out, open(OUT, "w"), indent=1); print(json.dumps(out["witnesses"], indent=1)); print("written", os.path.relpath(OUT, ROOT))
