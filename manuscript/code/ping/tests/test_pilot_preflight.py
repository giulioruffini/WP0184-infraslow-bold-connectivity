"""Stage B compact-extraction preflight, revised pass (network82_pilot.py; requests 56614cc and 7262b9e). One
computation worker, BLAS threads fixed to one. Neural integration: at most one simulated second per coarse step
in total (a 0.5-s driver check and a 0.5-s job test at each step).
  short    - driver equals the frozen kernel and IC generator (IC 402); reload; refusals of overwrite, changed pins,
             corrupted raw, changed initial state / filter initialization; failure sidecar from a failing kernel;
  job      - success path archives, validates and retires raw (retention record, all deleted); physical-range and
             normalization failures keep raw and are failures; retirement verifies every raw hash before deleting;
  gap      - phase_stats_v2: a brief dropout accepted by the former rule is unassessed, its pairs excluded, global
             Kuramoto unassessed with a labeled valid-subset value; gap-free output equals the frozen helper;
  sched    - mocked physical, normalization, RSS and worker-exception failures stop submission, running jobs are
             accounted, RSS failures count as failed, worker exceptions recover integration cost from the sidecar and
             count as unknown cost; admission with one job's scratch already on disk (no double counting) and refusal
             when the true combined allocation exceeds the cap; the forecast blocks at the compute cap;
  full     - extraction of the frozen IC-401 h0p5ms record (read-only) in a spawned worker reproduces the frozen
             coefficients, powers, FC and rows exactly, and the full phase diagnostic set per field (atol 1e-12, rtol 0;
             masks, counts and classifications exact); measured time and peak RSS;
  archive  - synthetic archives: reload bound to level/IC/sidecar/pins; refusal of corrupted NPZ, swapped archive,
             changed sidecar, changed manifest summary, missing key and NaN primary coefficient (consistent hashes);
  synth    - 1-ms storage and a zero-power node; ensemble summary over synthetic archives (2 ICs x 3 levels).
Writes the record to the path given; exits nonzero on any failure."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import json, shutil, subprocess, sys, tempfile, time, resource
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import network82_pilot as pl, network82_coarse_screen as cs, network82_rk4 as rk, network82_het as h, network82_auto as au

STAGE_A = cs.DIRS
ATOL = 1e-12
PH_FLOAT = ("freq_hz", "phase_coverage", "envelope_rms_over_R0", "envelope_min_over_R0", "net_relative_phase_displacement_rad",
            "plv_mean", "plv_quantiles", "locked_pair_fraction", "kuramoto_mean", "kuramoto_sd")
PH_EXACT = ("phase_valid", "oscillatory", "n_oscillatory", "n_valid_pairs", "global_locking_label")


def _full_extract(tmpdirs):
    """Spawned worker: extract the frozen IC-401 h0p5ms record read-only; archive it under a test sidecar; reload."""
    t0 = time.time()
    R, Rs, net, _, _ = h.setup(au.GS[cs.GTAG], cs.ALPHA)
    a, m = cs.load("h0p5ms", STAGE_A, cs.REF)
    A, S = pl.extract(a["r"], a["zp"], a["zc"], 5e-4, 5e-4, m["filter_initialization"], R, Rs, net)
    del a
    t_ext = time.time() - t0
    os.makedirs(tmpdirs["archive"], exist_ok=True)
    side = dict(m, tag=pl.tag("h0p5ms", 401), identity=pl.identity("h0p5ms", 401), launch=pl.pins(),
                note="TEST sidecar: Stage A IC-401 h0p5ms metadata relabeled for the archive-binding test")
    json.dump(side, open(pl.sidecar_path("h0p5ms", 401, tmpdirs), "w"), indent=1)
    t1 = time.time()
    pl.write_archive("h0p5ms", 401, A, S, dict(caches=m["caches"]), tmpdirs); pl.validate_archive("h0p5ms", 401, A, S, tmpdirs)
    A2, man = pl.load_archive("h0p5ms", 401, tmpdirs)
    t_arc = time.time() - t1
    npz, js, _ = pl.archive_paths("h0p5ms", 401, tmpdirs)
    return dict(extraction_s=t_ext, archive_s=t_arc, archive_bytes=os.path.getsize(npz) + os.path.getsize(js),
                peak_rss_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, S=man["summaries"],
                A={k: v for k, v in A2.items() if k.startswith(("F1|", "var|"))})


def _synthetic(level, ic, R, Rs, net, burn, win):
    rng = np.random.default_rng(ic)
    store = pl.LEVELS[level]["store_r"]; T = int(round((burn + 2 * win) / store)); T1 = int(round((burn + 2 * win) / 1e-3))
    tt = (np.arange(T) + 1) * store; t1 = (np.arange(T1) + 1) * 1e-3
    r = 0.5 + 1e-4 * np.sin(2 * np.pi * 0.05 * tt + rng.uniform(0, 6, (2, 82, 1))) + 1e-5 * np.sin(2 * np.pi * 0.03 * tt + rng.uniform(0, 6, (2, 82, 1)))
    r[:, 5, :] = 0.5
    R0 = np.array([h.r_iso(S_) for S_ in Rs])[:, None]
    z = R0 * np.exp(1j * (2 * np.pi * (32.3 + rng.normal(0, 2e-3, (82, 1))) * t1 + rng.uniform(0, 6, (82, 1))))
    return r, z


def _write_synth_archive(level, ic, dirs, R, Rs, net, burn, win):
    r, z = _synthetic(level, ic, R, Rs, net, burn, win)
    A, S = pl.extract(r, z, z, pl.LEVELS[level]["dt_s"], pl.LEVELS[level]["store_r"], dict(PING=[0.5] * 82, SL=[0.5] * 82), R, Rs, net, burn, win)
    os.makedirs(dirs["archive"], exist_ok=True)
    json.dump(dict(tag=pl.tag(level, ic), status="complete", identity=pl.identity(level, ic, burn, win), launch=pl.pins(), note="TEST synthetic"),
              open(pl.sidecar_path(level, ic, dirs), "w"), indent=1)
    pl.write_archive(level, ic, A, S, dict(caches={}, _burn_win=(burn, win)), dirs); pl.validate_archive(level, ic, A, S, dirs, burn, win)
    return A, S


def _rewrite_npz(level, ic, dirs, edit):
    npz, js, _ = pl.archive_paths(level, ic, dirs)
    A = dict(np.load(npz)); edit(A); np.savez(npz, **A)
    man = json.load(open(js)); man["npz_sha256"] = pl.sha(npz); man["arrays"] = {k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in A.items()}
    json.dump(man, open(js, "w"), indent=1)


class SlowSubmit:
    """ThreadPoolExecutor whose submit waits briefly, so a job can allocate before the next admission check."""
    def __init__(self, n, delay):
        self.ex = ThreadPoolExecutor(n); self.delay = delay
    def submit(self, fn, *a):
        f = self.ex.submit(fn, *a); time.sleep(self.delay); return f
    def __enter__(self):
        return self
    def __exit__(self, *a):
        self.ex.shutdown()


def main(record):
    t_all = time.time()
    root = tempfile.mkdtemp(prefix="pilot_preflight_")
    res = dict(tmp=root, checks={}, timing={}, env={v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
               criterion_change="phase float diagnostics compared with atol 1e-12, rtol 0 (Kaiti 7262b9e); masks, counts, classifications exact; first outcome 30/31 FAIL preserved in preflight_pilot_first_outcome.json")
    def check(name, ok, **kw):
        res["checks"][name] = dict(status="pass" if ok else "FAIL", **kw); print(name, res["checks"][name]["status"], kw if kw else "", flush=True)
    def refuses(fn, word):
        try:
            fn(); return False
        except RuntimeError as e:
            return word in str(e)
    R, Rs, net, rcsr, _ = h.setup(au.GS[pl.GTAG], pl.ALPHA)
    dirs = dict(out=os.path.join(root, "out"), archive=os.path.join(root, "out", "archive"), scratch=os.path.join(root, "scratch"))
    launch = dict(pl.pins())
    Bs, Ws = 0.25, 0.125
    integ = 0.0

    # ---------------- short driver checks
    t0 = time.time()
    for lv, L in pl.LEVELS.items():
        meta = pl.integrate(lv, 402, launch, dirs, Bs, Ws); integ += meta["wall_s"]
        init = h.initial_conditions(R, Rs, net, 402)
        o = rk.run_rk4(R, Rs, net, rcsr, L["dt_s"], Bs, Ws, init, L["store_r"])
        arr = {k: np.load(p) for k, p in pl.raw_paths(lv, 402, dirs).items()}
        same = all(np.array_equal(arr[k], o["mem"][k]) for k in ("r", "zp", "zc")) and np.array_equal(np.array(meta["final_state"]["x"]), o["final"]["x"])
        check(f"short_driver_equals_kernel_{lv}", bool(same), wall_s=meta["wall_s"])
        a, m = pl.load_raw(lv, 402, dirs, Bs, Ws)
        check(f"short_reload_{lv}", m["identity"]["ic"] == 402 and m["identity"]["dt_s"] == L["dt_s"])
    lv = "h1ms"
    check("overwrite_refused", refuses(lambda: pl.integrate(lv, 402, launch, dirs, Bs, Ws), "overwrite"))
    check("changed_source_pin_refused", refuses(lambda: pl.check_pins(dict(launch, sources=dict(launch["sources"], **{"network82_pilot.py": "0" * 64}))), "sources"))
    p = pl.raw_paths(lv, 402, dirs)["zc"]; keep = p + ".keep"; shutil.copy(p, keep)
    z = np.load(p, mmap_mode="r+"); z[3, 1] += 1e-12; z.flush(); del z
    check("corrupted_raw_refused", refuses(lambda: pl.load_raw(lv, 402, dirs, Bs, Ws), "hash"))
    meta402 = json.load(open(pl.sidecar_path(lv, 402, dirs)))
    check("retire_refuses_mismatched_raw_and_deletes_nothing", refuses(lambda: pl.retire_raw(lv, 402, meta402, dirs), "nothing deleted")
          and all(os.path.exists(q) for q in pl.raw_paths(lv, 402, dirs).values()))
    shutil.move(keep, p)
    side = pl.sidecar_path(lv, 402, dirs); good = json.load(open(side))
    for name, edit, word in (("changed_initial_state_refused", lambda d: d["initial"]["x"][0].__setitem__(0, d["initial"]["x"][0][0] + 1e-12), "initial state"),
                             ("changed_filter_init_refused", lambda d: d["filter_initialization"]["SL"].__setitem__(0, d["filter_initialization"]["SL"][0] + 1e-12), "filter initialization")):
        d = json.loads(json.dumps(good)); edit(d); json.dump(d, open(side, "w"))
        check(name, refuses(lambda: pl.load_raw(lv, 402, dirs, Bs, Ws), word))
    json.dump(good, open(side, "w"))
    def bad_kernel(*a_, **k_):
        raise FloatingPointError("injected kernel failure")
    try:
        pl.integrate(lv, 403, launch, dirs, Bs, Ws, kernel=bad_kernel); ok = False
    except FloatingPointError:
        fs = json.load(open(pl.sidecar_path(lv, 403, dirs))); ok = fs["status"] == "failed" and "injected" in fs["error"]
    check("failure_sidecar_written", ok)
    res["timing"]["short_s"] = time.time() - t0

    # ---------------- job paths (0.5 s each; test-scoped substitutions of this new module's own functions)
    t0 = time.time()
    acc = pl.job(("h1ms", 404, launch, dirs, Bs, Ws)); integ += acc["integration_s"] or 0
    ret = json.load(open(pl.archive_paths("h1ms", 404, dirs)[2]))
    check("job_success_archives_and_retires", acc["status"] == "ok" and ret["status"] == "retired" and all(v["deleted"] for v in ret["raw"].values())
          and not any(os.path.exists(q) for q in pl.raw_paths("h1ms", 404, dirs).values()) and acc["archive_s"] is not None and acc["retire_s"] is not None,
          costs={k: acc[k] for k in pl.COST_KEYS})
    real_extract, real_integrate = pl.extract, pl.integrate
    def norm_fail_extract(*a_, **k_):
        A_, S_ = real_extract(*a_, **k_); S_["failures"].append(dict(arm="PING", node=0, variant="full", mean=None, note="injected")); return A_, S_
    pl.extract = norm_fail_extract
    try:
        acc = pl.job(("h0p5ms", 404, launch, dirs, Bs, Ws)); integ += acc["integration_s"] or 0
    finally:
        pl.extract = real_extract
    check("job_normalization_failure_keeps_raw", acc["status"] == "normalization_failure" and all(os.path.exists(q) for q in pl.raw_paths("h0p5ms", 404, dirs).values())
          and not os.path.exists(pl.archive_paths("h0p5ms", 404, dirs)[2]) and acc["extraction_s"] is not None)
    def range_fail_integrate(*a_, **k_):
        m_ = real_integrate(*a_, **k_); m_["raw_negative_count"][0][0] = 1; return m_
    pl.integrate = range_fail_integrate
    try:
        acc = pl.job(("h0p25ms", 404, launch, dirs, Bs, Ws)); integ += acc["integration_s"] or 0
    finally:
        pl.integrate = real_integrate
    check("job_physical_failure_keeps_raw_before_extraction", acc["status"] == "physical_range_failure" and acc["extraction_s"] is None
          and all(os.path.exists(q) for q in pl.raw_paths("h0p25ms", 404, dirs).values()))
    res["timing"]["job_s"] = time.time() - t0; res["integration_s"] = integ

    # ---------------- phase gap
    t = (np.arange(2_000_000) + 1) * 1e-3; w0 = 2 * np.pi * 32.0
    zg = np.vstack([np.exp(1j * (w0 + 2 * np.pi * 1e-3) * t), np.exp(1j * w0 * t), np.exp(1j * (w0 - 2 * np.pi * 2e-3) * t)])
    zg[0, 1_200_000:1_201_500] = 0.0
    Wm = {"W": np.ones(t.size, bool)}; R0 = np.ones(3)
    old = cs.phase_stats(zg, R0, w0, Wm, t)["W"]; new, _ = pl.phase_stats_v2(zg, R0, w0, Wm, t); new = new["W"]
    check("gap_former_rule_accepts", bool(old["phase_valid"][0] and old["phase_coverage"][0] < 1), coverage=old["phase_coverage"][0])
    check("gap_v2_unassessed", (not new["phase_valid"][0]) and new["freq_hz"][0] is None and new["n_valid_pairs"] == 1 and new["global_locking_label"] is None
          and new["kuramoto_mean"] is None and new["kuramoto_valid_subset"] is not None and new["kuramoto_valid_subset"]["node_mask"] == [False, True, True],
          n_valid_pairs=new["n_valid_pairs"], kuramoto_valid_subset_mean=new["kuramoto_valid_subset"]["mean"] if new["kuramoto_valid_subset"] else None)
    zf = zg.copy(); zf[0] = np.exp(1j * (w0 + 2 * np.pi * 1e-3) * t)
    old = cs.phase_stats(zf, R0, w0, Wm, t)["W"]; new, _ = pl.phase_stats_v2(zf, R0, w0, Wm, t); new = new["W"]
    dif = {k: float(np.max(np.abs(np.array(old[k], float) - np.array(new[k], float)))) for k in PH_FLOAT}
    exact = {k: old[k] == new[k] for k in PH_EXACT}
    check("gap_free_v2_matches_frozen", all(v <= ATOL for v in dif.values()) and all(exact.values()) and new["kuramoto_valid_subset"] is None, per_field=dif)

    # ---------------- scheduler
    def mk(fail_at, status, rss=1.0, slow=0.05):
        def fn(j):
            time.sleep(slow * (1 + j[1] % 2))
            return dict(level=j[0], ic=j[1], status=status if j[1] == fail_at else "ok", integration_s=1.0, extraction_s=1.0, archive_s=0.1, retire_s=0.1,
                        peak_rss_GB=rss if j[1] == fail_at else 1.0)
        return fn
    jobs = [("h1ms", ic, None, dirs, 0, 0) for ic in range(402, 410)]
    caps = dict(pl.CAPS)
    for status, rss in (("physical_range_failure", 1.0), ("normalization_failure", 1.0), ("ok", 99.0)):
        log = []
        with ThreadPoolExecutor(2) as ex:
            out = pl.run_queue(jobs, mk(404, status, rss), ex, caps, dirs, log)
        stops = [i for i, e in enumerate(log) if e["event"] == "stop"]
        after = [e for e in log[stops[0]:] if e["event"] == "submitted"] if stops else ["no stop"]
        fin = [e for e in log if e["event"] == "job finished" and e["ic"] == 404]
        check(f"sched_stops_on_{status if rss < 50 else 'rss'}", bool(stops) and not after and out["totals"]["completed"] + out["totals"]["failed"] == out["totals"]["submitted"]
              and out["totals"]["failed"] == 1 and fin and fin[0]["status"] != "ok",
              submitted=out["totals"]["submitted"], failed=out["totals"]["failed"], stop=out["stop"]["reason"] if out["stop"] else None)
    exc_dirs = dict(dirs); os.makedirs(exc_dirs["archive"], exist_ok=True)
    json.dump(dict(tag=pl.tag("h1ms", 403), status="complete", wall_s=7.0), open(pl.sidecar_path("h1ms", 403, exc_dirs), "w"))
    def boom(j):
        if j[1] == 403:
            raise RuntimeError("worker died")
        time.sleep(0.05); return dict(level=j[0], ic=j[1], status="ok", integration_s=1.0, extraction_s=1.0, archive_s=0.1, retire_s=0.1, peak_rss_GB=1.0)
    log = []
    with ThreadPoolExecutor(2) as ex:
        out = pl.run_queue(jobs, boom, ex, caps, exc_dirs, log)
    fin = [e for e in log if e["event"] == "job finished" and e["ic"] == 403][0]
    check("sched_exception_stops_and_recovers_cost", out["stop"]["reason"] == "worker_exception" and len(out["not_submitted"]) == 6 and fin["integration_s"] == 7.0
          and out["totals"]["unknown_cost_jobs"] == 1, compute_s=out["totals"]["compute_s"])
    alloc = {"scr": 0.0}
    def allocating(j):
        alloc["scr"] += 11e9; time.sleep(0.4); alloc["scr"] -= 11e9
        return dict(level=j[0], ic=j[1], status="ok", integration_s=1.0, extraction_s=1.0, archive_s=0.1, retire_s=0.1, peak_rss_GB=1.0)
    for name, per_job, want_two in (("sched_admits_22GB_pair_without_double_count", 11e9, True), ("sched_refuses_26GB_pair", 13e9, False)):
        alloc["scr"] = 0.0
        def allocating2(j, per=per_job):
            alloc["scr"] += per; time.sleep(0.4); alloc["scr"] -= per
            return dict(level=j[0], ic=j[1], status="ok", integration_s=1.0, extraction_s=1.0, archive_s=0.1, retire_s=0.1, peak_rss_GB=1.0)
        log = []
        with SlowSubmit(2, 0.1) as ex:
            out = pl.run_queue(jobs[:2], allocating2, ex, caps, dirs, log, forecast_job=lambda j, per=per_job: dict(scratch_bytes=per, compute_s=1.0),
                               allocated=lambda j, per=per_job: (0, per), measure=lambda: (0, alloc["scr"]))
        concurrent = len([e for e in log if e["event"] == "submitted"]) == 2 and not any(e["event"] == "stop" for e in log[:3])
        check(name, concurrent if want_two else (out["stop"] is not None and out["stop"]["reason"] == "cap forecast before submission" and out["totals"]["submitted"] == 1),
              submitted=out["totals"]["submitted"], stop=out["stop"]["reason"] if out["stop"] else None)
    log = []
    with ThreadPoolExecutor(2) as ex:
        out = pl.run_queue(jobs, mk(0, "ok"), ex, dict(caps, compute_hours=5.0 / 3600), dirs, log, forecast_job=lambda j: dict(compute_s=2.2))
    check("sched_precheck_blocks_at_compute_cap", out["stop"] is not None and out["totals"]["submitted"] == 2, submitted=out["totals"]["submitted"], reason=out["stop"]["reason"] if out["stop"] else None)
    p = subprocess.run([sys.executable, "-c", "import network82_pilot, network82_pilot_launch"], cwd=pl.HERE, capture_output=True, text=True, timeout=300)
    check("import_submits_no_work", p.returncode == 0 and not p.stdout.strip())
    p = subprocess.run([sys.executable, "network82_pilot_launch.py", "test"], cwd=pl.HERE, capture_output=True, text=True, timeout=300)
    check("production_wrapper_refuses_without_release", p.returncode != 0 and "not released" in (p.stderr + p.stdout), out=(p.stderr + p.stdout).strip()[-120:])

    # ---------------- full IC-401 extraction, read-only, spawned worker
    t0 = time.time()
    frozen = np.load(os.path.join(STAGE_A["out"], "coeffs_coarse_screen_ic401.npz"))
    fa = json.load(open(os.path.join(STAGE_A["out"], "analysis_coarse_screen_ic401.json")))
    raw_hash_before = {k: au.sha(p) for k, p in cs.paths("h0p5ms", STAGE_A)[0].items()}
    fdirs = dict(dirs, archive=os.path.join(root, "full_archive"))
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        fx = ex.submit(_full_extract, fdirs).result()
    res["timing"]["full_extraction_wall_s"] = time.time() - t0
    res["full_extraction"] = {k: fx[k] for k in ("extraction_s", "archive_s", "archive_bytes", "peak_rss_GB")}
    A, S = fx["A"], fx["S"]
    worst_c = 0.0; nk = 0
    for k in frozen.files:
        rec, a, q, v, w = k.split("|")
        if rec == "h0p5ms":
            worst_c = max(worst_c, float(np.max(np.abs(A[f"F1|{a}|{q}|{v}|{w}"] - frozen[k])))); nk += 1
    check("full_coefficients_equal_frozen", worst_c == 0.0 and nk > 0, max_abs=worst_c, n_arrays=nk)
    wp = fa["window_power"]["h0p5ms"]; worst_p = 0.0; worst_fc = 0.0
    Afull = dict(A); Afull.update({k: v for k, v in A.items()})
    for w in ("W1", "W2"):
        for a in ("PING", "SL"):
            for q, v, key in (("rate", "-", "rate"), ("drive", "full", "drive_full"), ("drive", "local", "drive_local"), ("bold", "full", "bold_full"), ("bold", "local", "bold_local")):
                st = pl.stats_from_archive(Afull, S, a, (q, v), w)
                P = np.array(st["power"]); Pf = np.array(wp[w][a][key])
                Ffc = np.array([[np.nan if x is None else x for x in row] for row in st["fc"]])
                Fr = au.stats_from_coeffs(frozen[f"h0p5ms|{a}|{q}|{v}|{w}"], S["scale"], np.ones(82))["fc"]
                Fr = np.array([[np.nan if x is None else x for x in row] for row in Fr])
                if a == "PING":
                    worst_p = max(worst_p, float(np.max(np.abs(P - Pf) / np.abs(Pf)))); worst_fc = max(worst_fc, float(np.nanmax(np.abs(Ffc - Fr))))
    check("full_PING_power_rel_below_1e-9", worst_p < 1e-9, max_rel=worst_p)
    check("full_PING_FC_abs_below_1e-9", worst_fc < 1e-9, max_abs=worst_fc)
    rows_f = fa["rows"]["h0p5ms"]; worst_r = 0.0; nr = 0
    for k_, r_ in rows_f.items():
        for q in ("S", "E_const", "E_cadence"):
            if r_.get(q) is not None:
                worst_r = max(worst_r, abs(S["rows"][k_][q] - r_[q]) / max(abs(r_[q]), 1e-300)); nr += 1
    check("full_rows_equal_frozen", worst_r == 0.0 and nr > 0, max_rel=worst_r, n_values=nr)
    ph_f = fa["phases"]["h0p5ms"]; per_field = {}; exact_ok = True
    for a in ("PING", "SL"):
        for w in ("W1", "W2"):
            for k_ in PH_FLOAT:
                x = np.array(S["phases"][a][w][k_], float); y = np.array(ph_f[a][w][k_], float)
                d = np.abs(x - y); i = int(np.argmax(d)) if d.ndim else 0
                per_field[f"{a}/{w}/{k_}"] = dict(max_abs=float(d.max()), at=i)
            for k_ in ("sd", "range"):
                per_field[f"{a}/{w}/freq_spread_{k_}"] = dict(max_abs=abs(S["phases"][a][w]["freq_spread_hz"][k_] - ph_f[a][w]["freq_spread_hz"][k_]), at=None)
            for k_ in PH_EXACT:
                exact_ok &= S["phases"][a][w][k_] == ph_f[a][w][k_]
    nonzero = {k: v for k, v in per_field.items() if v["max_abs"] > 0}
    check("full_phase_diagnostics_within_1e-12", all(v["max_abs"] <= ATOL for v in per_field.values()), n_fields=len(per_field), nonzero_fields=nonzero)
    check("full_phase_masks_counts_classifications_exact", bool(exact_ok))
    check("full_raw_unchanged", raw_hash_before == {k: au.sha(p) for k, p in cs.paths("h0p5ms", STAGE_A)[0].items()})
    check("full_rss_below_40GB", fx["peak_rss_GB"] < 40, peak_rss_GB=fx["peak_rss_GB"])
    res["timing"]["full_s"] = time.time() - t0

    # ---------------- synthetic archives: binding, refusals, summary
    t0 = time.time()
    Bsy, Wsy = 10.0, 100.0
    sdirs = dict(out=os.path.join(root, "sout"), archive=os.path.join(root, "sout", "archive"), scratch=os.path.join(root, "sscratch"))
    for lv_ in pl.LEVELS:
        for ic in (402, 403):
            A1, S1 = _write_synth_archive(lv_, ic, sdirs, R, Rs, net, Bsy, Wsy)
    A1, S1 = pl.load_archive("h1ms", 402, sdirs, Bsy, Wsy)
    st = pl.stats_from_archive(A1, S1["summaries"], "PING", ("rate", "-"), "W1")
    check("synthetic_1ms_no_cadence_channel", all(v["E_cadence"] is None for v in S1["summaries"]["rows"].values()) and not any(k.startswith("C05|") for k in A1))
    check("synthetic_zero_power_handled", st["power"][5] == 0.0 and all(x is None for x in st["fc"][5]) and st["low_band_fraction"][5])
    summ = pl.summarize((402, 403), tuple(pl.LEVELS), sdirs, Bsy, Wsy, W=net["W"])
    json.dumps(summ, allow_nan=False)
    check("summary_runs_on_archives", set(summ["windows"]) == {"W1", "W2"} and "h1ms_vs_h0p5ms" in summ["windows"]["W1"]["bold|full"]["pairs"])
    npz, js, _ = pl.archive_paths("h1ms", 403, sdirs); bak = {x: open(x, "rb").read() for x in (npz, js, pl.sidecar_path("h1ms", 403, sdirs))}
    def restore():
        for x, b in bak.items():
            open(x, "wb").write(b)
    with open(npz, "r+b") as fh:
        fh.seek(200); c = fh.read(1); fh.seek(200); fh.write(bytes([c[0] ^ 1]))
    check("archive_corrupted_npz_refused", refuses(lambda: pl.load_archive("h1ms", 403, sdirs, Bsy, Wsy), "hash")); restore()
    for x in (npz, js):
        shutil.copy(x.replace("ic403", "ic402"), x)
    check("archive_swapped_refused", refuses(lambda: pl.load_archive("h1ms", 403, sdirs, Bsy, Wsy), "identity")); restore()
    sp = pl.sidecar_path("h1ms", 403, sdirs); d = json.load(open(sp)); d["note"] = "changed"; json.dump(d, open(sp, "w"))
    check("archive_changed_sidecar_refused", refuses(lambda: pl.load_archive("h1ms", 403, sdirs, Bsy, Wsy), "sidecar")); restore()
    d = json.load(open(js)); d["summaries"]["scale"] *= 1.0000001; json.dump(d, open(js, "w"))
    check("archive_changed_manifest_refused", refuses(lambda: pl.load_archive("h1ms", 403, sdirs, Bsy, Wsy), "summaries")); restore()
    _rewrite_npz("h1ms", 403, sdirs, lambda A_: A_.pop("F2|PING|rate|-|W1"))
    check("archive_missing_key_refused", refuses(lambda: pl.load_archive("h1ms", 403, sdirs, Bsy, Wsy), "schema")); restore()
    def nanit(A_):
        A_["F1|PING|bold|full|W1"][3, 2] = np.nan
    _rewrite_npz("h1ms", 403, sdirs, nanit)
    check("archive_nan_primary_refused", refuses(lambda: pl.load_archive("h1ms", 403, sdirs, Bsy, Wsy), "not finite")); restore()
    pl.load_archive("h1ms", 403, sdirs, Bsy, Wsy); check("archive_restored_reloads", True)
    res["timing"]["synthetic_s"] = time.time() - t0

    res["all_pass"] = all(c["status"] == "pass" for c in res["checks"].values())
    res["overall"] = "pass" if res["all_pass"] else "FAIL"
    res["timing"]["total_s"] = time.time() - t_all
    res["peak_rss_GB_main"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    res["persistent_output_bytes_full_archive"] = pl.dir_bytes(fdirs["archive"])
    res["sources"] = pl.sources()
    os.makedirs(os.path.dirname(record), exist_ok=True)
    json.dump(res, open(record, "w"), indent=1, default=str)
    shutil.rmtree(root)
    return res["all_pass"]


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
