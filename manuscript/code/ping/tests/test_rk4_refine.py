"""Preflight of the 12.5-us RK4 refinement driver (network82_rk4_refine.py, rk4_refinement_protocol.md) in one explicit
temporary directory, reused by every part:
  tiny  - a 25-us reference and a 12.5-us run (burn 2 ms, windows 1 ms): driver output equals a direct call to the
          unchanged kernel (arrays, final states, sender means, ranges, counters, filter state); reload; reference
          decimation [..., 1::2] equals a direct 25-us run stored at 1 ms; refusal of overwrite, a changed reference pin,
          a corrupted reference cache, a corrupted new cache, a changed initial state, a changed filter initialization
          and a changed wrapper;
  import - importing the guarded launch wrapper in a fresh interpreter submits no work;
  e2e   - main() through the spawned single worker with burn 1 s and 100-s windows (statistics labeled as a driver
          test), and the driver's analysis equals a direct network82_het.analyze_arrays call with the 12.5-us metadata.
Exits nonzero on any failure; writes the record to the path given as the first argument."""
import json, os, shutil, subprocess, sys, tempfile, time
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import network82_rk4_refine as rf, network82_rk4_run as rr, network82_rk4 as rk, network82_het as h, network82_auto as au

B, W = 0.002, 0.001
EB, EW = 1.0, 100.0
LABEL = "driver test (not production; burn 1 s, 100-s windows)"


def main(record):
    root = tempfile.mkdtemp(prefix="rk4_refine_preflight_")
    res = dict(tmp=root, checks={}, timing={})
    def check(name, ok, **kw):
        res["checks"][name] = dict(status="pass" if ok else "FAIL", **kw); print(name, res["checks"][name]["status"], kw if kw else "", flush=True)
    def refuses(fn, word):
        try:
            fn(); return False
        except RuntimeError as e:
            return word in str(e)
    me = os.path.abspath(__file__); wrapper = dict(path=os.path.relpath(me, rf.HERE), sha256=rf.sha(me))

    # ---------------- tiny runs
    t0 = time.time()
    ref = dict(out=os.path.join(root, "tiny_ref_out"), cache=os.path.join(root, "tiny_ref_cache"))
    new = dict(out=os.path.join(root, "tiny_out"), cache=os.path.join(root, "tiny_cache"))
    rr.integrate("fine", dict(rr.pins(), wrapper=wrapper), ref, B, W)
    launch = dict(rf.pins(ref), wrapper=wrapper)
    meta = rf.integrate(launch, new, ref, B, W)
    R, Rs, net, rcsr, _ = h.setup(au.GS[rf.GTAG], rf.ALPHA); init = h.initial_conditions(R, Rs, net, rf.IC)
    o = rk.run_rk4(R, Rs, net, rcsr, 1.25e-5, B, W, init, 5e-4)
    arr = {k: np.load(p) for k, p in rf.paths(new)[0].items()}
    same = all(np.array_equal(arr[k], o["mem"][k]) for k in ("r", "zp", "zc"))
    same &= np.array_equal(np.array(meta["final_state"]["x"]), o["final"]["x"])
    same &= np.array_equal(np.array([complex(*c) for c in meta["final_state"]["z"]]), o["final"]["z"])
    same &= np.array_equal(np.array(meta["window_sender_means"]["PING"]), o["window_sender_means"][:, 0])
    same &= np.array_equal(np.array(meta["window_sender_means"]["SL"]), o["window_sender_means"][:, 1])
    for k in ("raw_rate_min", "raw_rate_max", "raw_negative_count", "raw_above_max_count"):
        same &= np.array_equal(np.array(meta[k]), o[k])
    same &= np.array_equal(np.array(meta["filter_coefficients"]), np.asarray(o["filter_coef"]))
    check("driver_equals_direct_kernel", bool(same), dt_s=meta["identity"]["dt_s"], shapes=meta["shapes"])
    a, m = rf.load(new, ref, B, W)
    check("reload_and_12p5us_metadata", m["identity"]["dt_s"] == 1.25e-5 and m["identity"]["filter_cadence_s"] == 1.25e-5
          and np.array_equal(np.array(m["filter_coefficients"]), au.nc.butter2_lowpass(au.nc.AA_CUTOFF_HZ, 1.25e-5)))
    ac, mc = rf.load_reference(launch, ref, B, W)
    d1 = rk.run_rk4(R, Rs, net, rcsr, 2.5e-5, B, W, init, 1e-3)
    check("reference_decimation_grid", np.array_equal(np.asarray(ac["r"]), d1["mem"]["r"]) and np.array_equal(np.asarray(ac["zc"]), d1["mem"]["zc"])
          and ac["r"].shape[-1] == au._steps(B + 2 * W, 1e-3) == ac["zp"].shape[-1], decimated_shape=list(ac["r"].shape))
    check("overwrite_refused", refuses(lambda: rf.integrate(launch, new, ref, B, W), "overwrite"))
    bad = dict(launch, reference=dict(launch["reference"], sidecar_sha256="0" * 64))
    check("changed_reference_pin_refused", refuses(lambda: rf.check_pins(bad, ref), "reference"))
    check("changed_wrapper_refused", refuses(lambda: rf.check_pins(dict(launch, wrapper=dict(wrapper, sha256="0" * 64)), ref), "wrapper"))
    for name, paths_, word, loader in (("corrupted_reference_cache_refused", rr.paths("fine", ref)[0], "hash", lambda: rf.load_reference(launch, ref, B, W)),
                                       ("corrupted_new_cache_refused", rf.paths(new)[0], "hash", lambda: rf.load(new, ref, B, W))):
        p = paths_["zc"]; keep = p + ".keep"; shutil.copy(p, keep)
        z = np.load(p, mmap_mode="r+"); z[3, 1] += 1e-12; z.flush(); del z
        check(name, refuses(loader, word)); shutil.move(keep, p)
    side = rf.paths(new)[1]; good = json.load(open(side))
    for name, edit, word in (("changed_initial_state_refused", lambda d: d["initial"]["x"][0].__setitem__(0, d["initial"]["x"][0][0] + 1e-12), "initial state"),
                             ("changed_filter_init_PING_refused", lambda d: d["filter_initialization"]["PING"].__setitem__(0, d["filter_initialization"]["PING"][0] + 1e-12), "filter initialization"),
                             ("changed_filter_init_SL_refused", lambda d: d["filter_initialization"]["SL"].__setitem__(0, d["filter_initialization"]["SL"][0] + 1e-12), "filter initialization")):
        d = json.loads(json.dumps(good)); edit(d); json.dump(d, open(side, "w"))
        check(name, refuses(lambda: rf.load(new, ref, B, W), word))
    json.dump(good, open(side, "w")); rf.load(new, ref, B, W); check("restored_reloads", True)
    res["timing"]["tiny_s"] = time.time() - t0

    # ---------------- import guard
    before = os.path.exists(rf.DIRS["out"]) and sorted(os.listdir(rf.DIRS["out"]))
    p = subprocess.run([sys.executable, "-c", "import network82_rk4_refine_launch"], cwd=rf.HERE, capture_output=True, text=True, timeout=300)
    after = os.path.exists(rf.DIRS["out"]) and sorted(os.listdir(rf.DIRS["out"]))
    check("import_submits_no_work", p.returncode == 0 and before == after and not p.stdout.strip(), returncode=p.returncode)

    # ---------------- end to end
    t0 = time.time()
    ref = dict(out=os.path.join(root, "e2e_ref_out"), cache=os.path.join(root, "e2e_ref_cache"))
    new = dict(out=os.path.join(root, "e2e_out"), cache=os.path.join(root, "e2e_cache"))
    rr.integrate("fine", dict(rr.pins(), wrapper=wrapper), ref, EB, EW)
    res["timing"]["e2e_reference_s"] = time.time() - t0
    t1 = time.time()
    caps = dict(rf.CAPS, finish_by="2099-01-01 00:00 CET")
    logp = rf.main(LABEL, wrapper, new, ref, EB, EW, True, caps, require_release=False, label=LABEL)
    res["timing"]["e2e_main_s"] = time.time() - t1
    log = json.load(open(logp)); res["log"] = log["log"]; res["forecast"] = log["launch"]["forecast"]
    ev = [e["event"] for e in log["log"]]
    check("e2e_events", ev == ["launched refinement", "completed", "refinement checks", "finished"], events=ev)
    an = json.load(open(os.path.join(new["out"], f"analysis_rk4_refine_a0_G3star_ic401.json")))
    check("e2e_roles_and_cadence", an["filter_cadence_s"] == dict(coarse=2.5e-5, fine=1.25e-5) and an["dt_s"] == dict(coarse=2.5e-5, fine=1.25e-5)
          and an["label"] == LABEL and an["reference"] == log["launch"]["reference"],
          overall={w: s["overall"] for w, s in an["step_comparison"].items()}, analysis_s=an["analysis_s"])
    t2 = time.time()
    af, mf = rf.load(new, ref, EB, EW); acr, _ = rf.load_reference(mf["launch"], ref, EB, EW)
    fm = dict(dt_s=1.25e-5, filter_initialization=mf["filter_initialization"], window_sender_means=mf["window_sender_means"])
    direct = au.ck._clean(h.analyze_arrays(R, Rs, net, acr["r"], af["r"], dict(PING=acr["zp"], SL=acr["zc"]), dict(PING=af["zp"], SL=af["zc"]), fm, EB, EW, True))
    direct = json.loads(json.dumps(direct))
    keys = [k for k in direct if k not in ("analysis_s", "peak_rss_MB_analysis")]
    diff = [k for k in keys if direct[k] != an.get(k)]
    check("e2e_analysis_equals_direct_call", not diff, compared=len(keys), differing=diff)
    res["timing"]["e2e_direct_analysis_s"] = time.time() - t2
    res["all_pass"] = all(c["status"] == "pass" for c in res["checks"].values())
    res["timing"]["total_s"] = sum(v for k, v in res["timing"].items() if k != "total_s")
    os.makedirs(os.path.dirname(record), exist_ok=True)
    json.dump(res, open(record, "w"), indent=1, default=str)
    shutil.rmtree(root)
    return res["all_pass"]


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
