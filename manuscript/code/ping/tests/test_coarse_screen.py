"""Preflight of the Stage A coarse-step screen (network82_coarse_screen.py, staged_revision.md), in one temporary folder:
  numpy   - kernel against the independent NumPy RK4 of test_rk4_82 at 1, 0.5 and 0.25 ms (30 steps);
  chunk   - chunk invariance at 1 ms over 3 s;
  guard   - a nonfinite initial state is rejected by the kernel guard;
  repro   - 1 s at 25 us and 12.5 us reproduces the first samples of the saved fine records bitwise;
  tiny    - tiny 25/12.5-us references and the three candidates: driver output equals a direct kernel call, reload,
            exact 0.5-ms -> 1-ms decimation, refusal of overwrite, changed source/reference/wrapper pins, corrupted
            caches, changed initial state and filter initialization;
  import  - importing the guarded launch wrapper in a fresh interpreter submits no work;
  saved   - the screen reduction of the saved 25- and 12.5-us records reproduces the saved refinement analysis (step
            criteria in both windows; S, E_cadence, E_const of every assessed 12.5-us budget row);
  e2e     - main() through two spawned workers with burn 1 s and 10-s windows against tiny references (labeled driver
            test), analysis present with all comparisons.
Exits nonzero on any failure; writes the record (with summed test integration time) to the path given."""
import json, os, shutil, subprocess, sys, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tests"))
import network82_coarse_screen as cs, network82_rk4_refine as rf, network82_rk4_run as rr, network82_rk4 as rk
import network82_het as h, network82_auto as au
import test_rk4_82 as t82

B, W = 0.004, 0.002
EB, EW = 1.0, 10.0
LABEL = "driver test (not production; burn 1 s, 10-s windows)"


def main(record):
    root = tempfile.mkdtemp(prefix="coarse_screen_preflight_")
    res = dict(tmp=root, checks={}, timing={})
    def check(name, ok, **kw):
        res["checks"][name] = dict(status="pass" if ok else "FAIL", **kw); print(name, res["checks"][name]["status"], kw if kw else "", flush=True)
    def refuses(fn, word):
        try:
            fn(); return False
        except RuntimeError as e:
            return word in str(e)
    me = os.path.abspath(__file__); wrapper = dict(path=os.path.relpath(me, cs.HERE), sha256=cs.sha(me))
    R, Rs, net, rcsr, _ = h.setup(au.GS[cs.GTAG], cs.ALPHA); init = h.initial_conditions(R, Rs, net, cs.IC)

    # ---------------- numpy, chunk, guard
    t0 = time.time()
    sx, sz = rk.state_scales(R, Rs)
    X, Z = np.array(init["x"]), np.array(init["z"])
    for lv, L in cs.LEVELS.items():
        xs, zs = rk._states_rk4(R, Rs, net, rcsr, init, L["dt_s"], 30 * L["dt_s"], every_s=30 * L["dt_s"])
        Xn, Zn = t82._numpy_rk4(R, Rs, net, X, Z, L["dt_s"], 30)
        ex = np.abs(xs[-1] - Xn); ez = np.abs(zs[-1] - Zn)
        dg = sx < rk.DEGENERATE * sx.max(1, keepdims=True)
        rel = max(float(np.max((ex / sx)[~dg])), float(np.max(ez / sz)))
        dabs = float(np.max(ex[dg])) if dg.any() else 0.0
        check(f"numpy_rk4_{lv}", rel < 1e-11 and dabs < 1e-11, max_scale_normalized=rel, degenerate_max_abs=dabs)
    a = rk.run_rk4(R, Rs, net, rcsr, 1e-3, 1.0, 1.0, init, 1e-3)
    b = rk.run_rk4(R, Rs, net, rcsr, 1e-3, 1.0, 1.0, init, 1e-3, chunk=777)
    check("chunk_invariance_h1ms", all(np.array_equal(a["mem"][k], b["mem"][k]) for k in ("r", "zp", "zc"))
          and np.array_equal(a["final"]["x"], b["final"]["x"]) and np.array_equal(a["final"]["z"], b["final"]["z"]))
    bad = dict(init, x=np.array(init["x"], float).copy()); bad["x"][0][0] = np.nan
    try:
        rk.run_rk4(R, Rs, net, rcsr, 1e-3, 0.004, 0.002, bad, 1e-3); check("nonfinite_rejected", False)
    except FloatingPointError as e:
        check("nonfinite_rejected", True, message=str(e))
    res["timing"]["numpy_chunk_guard_s"] = time.time() - t0

    # ---------------- reproduction of the saved fine records (first second)
    t0 = time.time()
    a25, _ = rr.load("fine", rr.DIRS); a12, _ = rf.load(rf.DIRS, rr.DIRS)
    for name, dt, arrs in (("us25", 2.5e-5, a25), ("us12p5", 1.25e-5, a12)):
        o = rk.run_rk4(R, Rs, net, rcsr, dt, 0.5, 0.25, init, 5e-4)
        n_r, n_z = o["mem"]["r"].shape[-1], o["mem"]["zp"].shape[-1]
        same = (np.array_equal(o["mem"]["r"], np.asarray(arrs["r"][..., :n_r])) and np.array_equal(o["mem"]["zp"], np.asarray(arrs["zp"][:, :n_z]))
                and np.array_equal(o["mem"]["zc"], np.asarray(arrs["zc"][:, :n_z])))
        check(f"reproduces_saved_{name}_first_second", same, n_rate=n_r, n_modal=n_z)
    del a25, a12
    res["timing"]["repro_s"] = time.time() - t0

    # ---------------- tiny runs
    t0 = time.time()
    r25 = dict(out=os.path.join(root, "r25_out"), cache=os.path.join(root, "r25_cache"))
    r12 = dict(out=os.path.join(root, "r12_out"), cache=os.path.join(root, "r12_cache"))
    new = dict(out=os.path.join(root, "new_out"), cache=os.path.join(root, "new_cache"))
    ref = dict(us25=dict(dirs=r25), us12p5=dict(dirs=r12))
    rr.integrate("fine", dict(rr.pins(), wrapper=wrapper), r25, B, W)
    rf.integrate(dict(rf.pins(r25), wrapper=wrapper), r12, r25, B, W)
    launch = dict(cs.pins(ref), wrapper=wrapper)
    for lv, L in cs.LEVELS.items():
        meta = cs.integrate(lv, launch, new, ref, B, W)
        o = rk.run_rk4(R, Rs, net, rcsr, L["dt_s"], B, W, init, L["store_r"])
        arr = {k: np.load(p) for k, p in cs.paths(lv, new)[0].items()}
        same = all(np.array_equal(arr[k], o["mem"][k]) for k in ("r", "zp", "zc"))
        same &= np.array_equal(np.array(meta["final_state"]["x"]), o["final"]["x"])
        same &= np.array_equal(np.array([complex(*c) for c in meta["final_state"]["z"]]), o["final"]["z"])
        for k in ("raw_rate_min", "raw_rate_max", "raw_negative_count", "raw_above_max_count"):
            same &= np.array_equal(np.array(meta[k]), o[k])
        same &= np.array_equal(np.array(meta["filter_coefficients"]), au.nc.butter2_lowpass(au.nc.AA_CUTOFF_HZ, L["dt_s"]))
        check(f"driver_equals_direct_kernel_{lv}", bool(same), shapes=meta["shapes"])
        ar, m = cs.load(lv, new, ref, B, W)
        check(f"reload_{lv}", m["identity"]["dt_s"] == L["dt_s"] == m["identity"]["filter_cadence_s"])
        if L["store_r"] == 5e-4:
            d1 = rk.run_rk4(R, Rs, net, rcsr, L["dt_s"], B, W, init, 1e-3)
            check(f"decimation_{lv}", np.array_equal(np.asarray(ar["r"][..., 1::2]), d1["mem"]["r"]) and np.array_equal(np.asarray(ar["zc"]), d1["mem"]["zc"]))
    lv = "h1ms"
    check("overwrite_refused", refuses(lambda: cs.integrate(lv, launch, new, ref, B, W), "overwrite"))
    check("changed_source_pin_refused", refuses(lambda: cs.check_pins(dict(launch, sources=dict(launch["sources"], **{"network82_coarse_screen.py": "0" * 64})), ref), "sources"))
    check("changed_reference_pin_refused", refuses(lambda: cs.check_pins(dict(launch, reference=dict(launch["reference"], us25=dict(launch["reference"]["us25"], sidecar_sha256="0" * 64))), ref), "reference"))
    check("changed_wrapper_refused", refuses(lambda: cs.check_pins(dict(launch, wrapper=dict(wrapper, sha256="0" * 64)), ref), "wrapper"))
    for name, paths_, loader in (("corrupted_reference_cache_refused", rf.paths(r12)[0], lambda: cs.load_references(launch, ref, B, W)),
                                 ("corrupted_new_cache_refused", cs.paths(lv, new)[0], lambda: cs.load(lv, new, ref, B, W))):
        p = paths_["zc"]; keep = p + ".keep"; shutil.copy(p, keep)
        z = np.load(p, mmap_mode="r+"); z[3, 1] += 1e-12; z.flush(); del z
        check(name, refuses(loader, "hash")); shutil.move(keep, p)
    side = cs.paths(lv, new)[1]; good = json.load(open(side))
    for name, edit, word in (("changed_initial_state_refused", lambda d: d["initial"]["x"][0].__setitem__(0, d["initial"]["x"][0][0] + 1e-12), "initial state"),
                             ("changed_filter_init_refused", lambda d: d["filter_initialization"]["SL"].__setitem__(0, d["filter_initialization"]["SL"][0] + 1e-12), "filter initialization")):
        d = json.loads(json.dumps(good)); edit(d); json.dump(d, open(side, "w"))
        check(name, refuses(lambda: cs.load(lv, new, ref, B, W), word))
    json.dump(good, open(side, "w")); cs.load(lv, new, ref, B, W); check("restored_reloads", True)
    res["timing"]["tiny_s"] = time.time() - t0

    # ---------------- import guard
    before = os.path.exists(cs.DIRS["out"]) and sorted(os.listdir(cs.DIRS["out"]))
    p = subprocess.run([sys.executable, "-c", "import network82_coarse_screen_launch"], cwd=cs.HERE, capture_output=True, text=True, timeout=300)
    after = os.path.exists(cs.DIRS["out"]) and sorted(os.listdir(cs.DIRS["out"]))
    check("import_submits_no_work", p.returncode == 0 and before == after and not p.stdout.strip(), returncode=p.returncode)

    # ---------------- reduction reproduces the saved refinement analysis
    t0 = time.time()
    saved = json.load(open(os.path.join(rf.DIRS["out"], f"analysis_rk4_refine_a{cs.ALPHA:g}_{cs.GTAG}_ic{cs.IC}.json")))
    a25, m25 = rr.load("fine", rr.DIRS); red25 = cs.reduce_record(a25["r"], a25["zp"], a25["zc"], 2.5e-5, 5e-4, m25["filter_initialization"], R, Rs, net); del a25
    a12, m12 = rf.load(rf.DIRS, rr.DIRS); red12 = cs.reduce_record(a12["r"], a12["zp"], a12["zc"], 1.25e-5, 5e-4, m12["filter_initialization"], R, Rs, net); del a12
    worst = 0.0; nrow = 0
    for w in ("W1", "W2"):
        sc = au.ck.compare_steps(red25["stats"][w], red12["stats"][w])
        for k in ("power_rel", "fc_abs", "modal_mean_rel", "acf_abs"):
            x, y = sc[k]["max"], saved["step_comparison"][w][k]["max"]
            worst = max(worst, abs(x - y) / max(abs(y), 1e-300)); same_n = sc[k]["n_assessed"] == saved["step_comparison"][w][k]["n_assessed"]
            if not same_n:
                worst = np.inf
    rows = cs.summarize_rows(red12["rows"]); worst_row = 0.0
    for key, row in saved["budget"].items():
        mine = rows.get(key)
        if mine is None:
            worst_row = np.inf; continue
        for q in ("S", "E_cadence", "E_const"):
            if row.get(q) is not None:
                worst_row = max(worst_row, abs(mine[q] - row[q]) / max(abs(row[q]), 1e-300)); nrow += 1
    check("reduction_reproduces_saved_step_criteria", worst < 1e-9, max_rel_difference=worst)
    check("reduction_reproduces_saved_budget_rows", worst_row < 1e-9, max_rel_difference=worst_row, n_values=nrow)
    del red25, red12
    res["timing"]["saved_reduction_s"] = time.time() - t0

    # ---------------- end to end
    t0 = time.time()
    e25 = dict(out=os.path.join(root, "e25_out"), cache=os.path.join(root, "e25_cache"))
    e12 = dict(out=os.path.join(root, "e12_out"), cache=os.path.join(root, "e12_cache"))
    enew = dict(out=os.path.join(root, "enew_out"), cache=os.path.join(root, "enew_cache"))
    eref = dict(us25=dict(dirs=e25), us12p5=dict(dirs=e12))
    rr.integrate("fine", dict(rr.pins(), wrapper=wrapper), e25, EB, EW)
    rf.integrate(dict(rf.pins(e25), wrapper=wrapper), e12, e25, EB, EW)
    res["timing"]["e2e_reference_s"] = time.time() - t0
    t1 = time.time()
    caps = dict(cs.CAPS)
    logp = cs.main(LABEL, wrapper, enew, eref, EB, EW, caps, require_release=False, label=LABEL)
    res["timing"]["e2e_main_s"] = time.time() - t1
    log = json.load(open(logp)); res["log"] = log["log"]; res["forecast"] = log["launch"]["forecast"]
    ev = [e["event"] for e in log["log"]]
    check("e2e_events", ev == ["launched coarse screen", "completed", "completed", "completed", "screen comparisons", "finished"], events=ev)
    an = json.load(open(os.path.join(enew["out"], f"analysis_coarse_screen_ic{cs.IC}.json")))
    want = {f"{c}_vs_{r_}" for c in list(cs.LEVELS) + ["us25"] for r_ in ("us12p5", "us25") if c != r_}
    check("e2e_analysis_complete", set(an["comparisons"]) == want and an["label"] == LABEL and an["reference"] == log["launch"]["reference"]
          and set(an["phases"]) == set(cs.LEVELS) | {"us25", "us12p5"},
          overall={c: {w: v["step_criteria"]["overall"] for w, v in d.items()} for c, d in an["comparisons"].items()}, analysis_s=an["analysis_s"])
    res["all_pass"] = all(c["status"] == "pass" for c in res["checks"].values())
    res["overall"] = "pass" if res["all_pass"] else "FAIL"
    res["timing"]["total_s"] = sum(v for k, v in res["timing"].items() if k != "total_s")
    res["integration_seconds"] = res["timing"]["total_s"]           # conservative: all test wall time counted as integration
    res["sources"] = cs.sources()
    os.makedirs(os.path.dirname(record), exist_ok=True)
    json.dump(res, open(record, "w"), indent=1, default=str)
    shutil.rmtree(root)
    return res["all_pass"]


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
