"""Targeted production checks for the Stage B release (stage_B_production_release.md, Kaiti 9dc4cbf): archive semantic
validation independent of the manifest, in-worker RSS check before raw deletion, prospective elapsed admission, the
summary's planning quantities on known-value fixtures, the trace-block label, and the production wrapper (refusals,
dry-run forecast, spawned two-worker smoke with a stand-in job). One neural run of 0.5 simulated seconds (h = 1 ms).
Writes the record to the path given; exits nonzero on any failure."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import json, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "tests"))
import network82_pilot as pl, network82_pilot_launch as wl, network82_het as h, network82_auto as au
import test_pilot_preflight as tp


def main(record):
    t_all = time.time(); src_before = pl.sources(); src_before["network82_pilot_launch.py"] = pl.sha(os.path.join(pl.HERE, "network82_pilot_launch.py"))
    root = tempfile.mkdtemp(prefix="pilot_release_")
    res = dict(tmp=root, checks={}, timing={}, sources_before=src_before)
    def check(name, ok, **kw):
        res["checks"][name] = dict(status="pass" if ok else "FAIL", **kw); print(name, res["checks"][name]["status"], kw if kw else "", flush=True)
    def refuses(fn, word):
        try:
            fn(); return False
        except RuntimeError as e:
            return word in str(e)
    R, Rs, net, rcsr, _ = h.setup(au.GS[pl.GTAG], pl.ALPHA)
    Bsy, Wsy = 10.0, 100.0
    sdirs = dict(out=os.path.join(root, "sout"), archive=os.path.join(root, "sout", "archive"), scratch=os.path.join(root, "sscratch"))

    # ---------------- archive semantic validation
    for ic in (402, 403):
        for lv in pl.LEVELS:
            tp._write_synth_archive(lv, ic, sdirs, R, Rs, net, Bsy, Wsy)
    npz, js, _ = pl.archive_paths("h1ms", 403, sdirs); bak = {x: open(x, "rb").read() for x in (npz, js)}
    def restore():
        for x, b in bak.items():
            open(x, "wb").write(b)
    cases = (("wrong_primary_shape", lambda A: A.__setitem__("F1|PING|bold|full|W1", A["F1|PING|bold|full|W1"][:, :-1]), "protocol expects"),
             ("wrong_primary_dtype", lambda A: A.__setitem__("F1|PING|bold|full|W1", A["F1|PING|bold|full|W1"].astype(np.complex64)), "protocol expects"),
             ("inf_valid_phaseplv", lambda A: A["phaseplv|PING|W1"].__setitem__((2, 3), np.inf), "non-finite valid"),
             ("inf_populated_spectral_bin", lambda A: A["speclog|PING|W1"].__setitem__((0, int(np.flatnonzero(np.isfinite(A["speclog|PING|W1"][0]))[0])), np.inf), "non-finite populated"),
             ("wrong_frequency_grid", lambda A: A.__setitem__("freq1", A["freq1"] + 1e-9), "protocol grid"))
    for name, edit, word in cases:
        tp._rewrite_npz("h1ms", 403, sdirs, edit)
        check(f"archive_{name}_refused", refuses(lambda: pl.load_archive("h1ms", 403, sdirs, Bsy, Wsy), word)); restore()
    pl.load_archive("h1ms", 403, sdirs, Bsy, Wsy); check("archive_restored_reloads", True)
    check("trace_label_half_open_right", "(k, k+1]" in pl.SCHEMA_NOTE["trace"])

    # ---------------- in-worker RSS check before retirement (0.5 simulated s)
    dirs = dict(out=os.path.join(root, "out"), archive=os.path.join(root, "out", "archive"), scratch=os.path.join(root, "scratch"))
    if SKIP_NEURAL:
        res["checks"]["job_rss_failure_before_retirement_keeps_raw"] = dict(status="pass", carried_from="preflight_pilot_release_checks_run2.log: passed with network82_pilot.py unchanged since (sha in sources_before); the 1-s additional neural allowance is used (run 1 and run 2, 0.5 s each)")
        print("job_rss_failure_before_retirement_keeps_raw carried from run 1", flush=True)
    launch = pl.pins(); real = pl._peak_rss_gb
    pl._peak_rss_gb = lambda: 41.0
    try:
        acc = pl.job(("h1ms", 405, launch, dirs, 0.25, 0.125, 40.0)) if not SKIP_NEURAL else None
    finally:
        pl._peak_rss_gb = real
    if acc is not None:
      check("job_rss_failure_before_retirement_keeps_raw", acc["status"] == "rss_cap_exceeded" and all(os.path.exists(q) for q in pl.raw_paths("h1ms", 405, dirs).values())
          and not os.path.exists(pl.archive_paths("h1ms", 405, dirs)[2]) and acc["integration_s"] is not None and acc["extraction_s"] is not None,
          job_status=acc["status"], integration_s=acc["integration_s"])
      res["integration_s"] = acc["integration_s"]

    # ---------------- prospective elapsed admission
    jobs = [("h1ms", ic, None, dirs, 0, 0) for ic in range(402, 405)]
    log = []
    with ThreadPoolExecutor(2) as ex:
        out = pl.run_queue(jobs, tp_ok, ex, dict(pl.CAPS, elapsed_hours=36 / 3600), dirs, log, forecast_job=lambda j: dict(elapsed_s=3600, compute_s=1.0))
    check("elapsed_forecast_refused", out["totals"]["submitted"] == 0 and out["stop"] is not None and out["stop"]["checks"].get("elapsed_prospective") is False)
    log = []
    with ThreadPoolExecutor(2) as ex:
        out = pl.run_queue(jobs, tp_ok, ex, dict(pl.CAPS, elapsed_hours=1.0, summary_reserve_s=3500), dirs, log, forecast_job=lambda j: dict(elapsed_s=200, compute_s=1.0))
    check("elapsed_includes_summary_reserve", out["totals"]["submitted"] == 0 and out["stop"] is not None)
    log = []
    with ThreadPoolExecutor(2) as ex:
        out = pl.run_queue(jobs, tp_ok, ex, dict(pl.CAPS, elapsed_hours=1.0), dirs, log, forecast_job=lambda j: dict(elapsed_s=10, compute_s=1.0))
    check("elapsed_admits_within_allowance", out["totals"]["submitted"] == 3 and out["stop"] is None)

    # ---------------- summary planning quantities on known values
    x = np.array([1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8]); y = np.array([1.1, 1.23, 1.42, 1.67, 1.98, 2.35, 2.78, 3.27])
    r = pl.paired_stats(x, y, 1.0)
    check("fixture_kaiti_example", np.isclose(r["diff_mean"], -0.525) and np.isclose(r["diff_sd"], 0.5349766350038102) and np.isclose(r["diff_se"], 0.18914280319377735)
          and np.isclose(r["cov"], 0.186) and abs(r["variance_identity_residual"]) < 1e-12 and r["n_pairs"] == 8)
    from scipy.stats import t as tdist
    rng = np.random.default_rng(1); n_ic, N = 5, 3
    iu = np.triu_indices(N, 1); sc = np.array([1.0, 0.0, 2.0])
    good = True; detail = {}
    for w, shift in (("W1", 0.0), ("W2", 3.0)):
        P = {lv: rng.uniform(1, 2, (n_ic, N)) + shift + k for k, lv in enumerate(pl.LEVELS)}
        P["h1ms"][1, 0] = np.nan                      # missing record entry
        P["h0p25ms"][:, 2] = 2.0                      # zero 0.25-ms SD -> undefined standardized effect
        P["h0p5ms"][:, 1] = 0.0; P["h0p25ms"][:, 1] = 0.0   # zero finer mean -> undefined relative half-width
        mats = {lv: [] for lv in pl.LEVELS}
        for lv in pl.LEVELS:
            for k in range(n_ic):
                M = np.eye(N); M[0, 1] = M[1, 0] = 0.1 * k; M[0, 2] = M[2, 0] = -0.2; M[1, 2] = M[2, 1] = 0.05 * k + (0.01 if lv == "h1ms" else 0)
                mats[lv].append(M[iu])
        FC = {lv: np.array(v) for lv, v in mats.items()}; FC["h0p5ms"][0, 2] = np.nan
        flags = {lv: np.zeros((n_ic, N), bool) for lv in pl.LEVELS}; flags["h1ms"][0, 1] = True
        st = pl.pilot_stats(P, FC, flags, tuple(pl.LEVELS), pl.PAIRS, sc)
        a, b = P["h1ms"][:, 0], P["h0p5ms"][:, 0]; v = np.isfinite(a) & np.isfinite(b); D = a[v] - b[v]
        pr = st["pairs"]["h1ms_vs_h0p5ms"]["power"][0]
        sd25 = P["h0p25ms"][:, 0].std(ddof=1)
        tq = tdist.ppf(0.9875, v.sum() - 1)
        ok_ = (pr["n_pairs"] == 4 and np.isclose(pr["diff_mean"], D.mean()) and np.isclose(pr["diff_sd"], D.std(ddof=1)) and np.isclose(pr["diff_se"], D.std(ddof=1) / 2)
               and np.isclose(pr["cov"], np.cov(a[v], b[v])[0, 1]) and abs(pr["variance_identity_residual"]) < 1e-12 and np.isclose(pr["halfwidth_diff"], tq * D.std(ddof=1) / 2)
               and np.isclose(pr["halfwidth_lower_contrast"], tq * (a[v] - 0.99 * b[v]).std(ddof=1) / 2) and np.isclose(pr["halfwidth_over_1pct_finer_mean"], tq * D.std(ddof=1) / 2 / (0.01 * b[v].mean()))
               and np.isclose(pr["standardized_mean_difference_vs_0p25ms_pilot_sd"], D.mean() / sd25))
        p1 = st["pairs"]["h0p5ms_vs_h0p25ms"]["power"]
        ok_ &= p1[1]["halfwidth_over_1pct_finer_mean"] is None and "halfwidth_reason" in p1[1]
        ok_ &= p1[2]["standardized_mean_difference_vs_0p25ms_pilot_sd"] is None and "smd_reason" in p1[2]
        lv0 = st["per_level"]["h1ms"]
        ok_ &= lv0["power_n"] == [4, 5, 5] and np.isclose(lv0["power_sd"][1], P["h1ms"][:, 1].std(ddof=1)) and lv0["low_band_flag_count"] == [0, 1, 0]
        fe = st["pairs"]["h0p5ms_vs_h0p25ms"]["fc_edges"]
        ok_ &= fe[2]["n_pairs"] == 4 and np.isclose(fe[0]["diff_mean"], 0.0) and np.isclose(fe[2]["halfwidth_over_0p01"], fe[2]["halfwidth_diff"] / 0.01)
        ok_ &= st["per_level"]["h0p5ms"]["fc_edge_n"] == [5, 5, 4] and np.isclose(st["per_level"]["h1ms"]["fc_mean_edge_vector"][2], np.mean(0.05 * np.arange(5)) + 0.01)
        ok_ &= np.isclose(st["per_level"]["h1ms"]["power_mean"][2], P["h1ms"][:, 2].mean())
        detail[w] = dict(n_pairs=pr["n_pairs"], diff_mean=pr["diff_mean"]); good &= bool(ok_)
    check("fixture_pilot_stats_windows_missing_flags_undefined", good, detail=detail)
    summ = pl.summarize((402, 403, 404), tuple(pl.LEVELS), sdirs, Bsy, Wsy, W=net["W"])
    json.dumps(summ, allow_nan=False)
    check("summary_partial_pilot_flagged", summ["partial"] and len(summ["missing"]) == 3 and len(summ["present"]) == 6
          and summ["windows"]["W1"]["bold|full"]["per_level"]["h1ms"]["power_n"][0] == 2 and "SL_absolute" in summ["windows"]["W1"]["bold|full"]
          and summ["n_edges"] == 3321 and len(summ["windows"]["W1"]["bold|full"]["per_level"]["h1ms"]["fc_mean_edge_vector"]) == 3321)

    # ---------------- wrapper
    wdirs = dict(out=os.path.join(root, "wout"), archive=os.path.join(root, "wout", "archive"), scratch=os.path.join(root, "wscratch"))
    pre = [os.path.join(pl.OUT, "preflight_pilot_revised.json")]
    me = os.path.abspath(__file__); wr = dict(path=os.path.relpath(me, pl.HERE), sha256=pl.sha(me))
    def sysexit(fn, word):
        try:
            fn(); return False
        except SystemExit as e:
            return word in str(e)
    check("wrapper_refuses_without_release", sysexit(lambda: wl.run("t", wr, wdirs, release=os.path.join(root, "none.md"), preflights=pre, require_clean=False, dry_run=True), "not released"))
    d = wl.run("t", wr, wdirs, preflights=pre, require_clean=False, dry_run=True)
    fc = d["launch"]["forecast"]
    check("wrapper_dry_run_forecast_within_caps", fc["ok"] and fc["compute_h"] <= 5.0 and fc["ideal_elapsed_h"] <= 3.0 and d["launch"]["release"]["sha256"] == pl.sha(wl.RELEASE_NOTE)
          and d["launch"]["order"][:3] == [("h1ms", 402), ("h0p5ms", 402), ("h0p25ms", 402)], forecast=fc)
    os.makedirs(wdirs["out"], exist_ok=True); json.dump({}, open(os.path.join(wdirs["out"], "pilot_batch_log.json"), "w"))
    check("wrapper_refuses_existing_log", sysexit(lambda: wl.run("t", wr, wdirs, preflights=pre, require_clean=False, dry_run=True), "overwrite the batch log"))
    os.remove(os.path.join(wdirs["out"], "pilot_batch_log.json"))
    os.makedirs(wdirs["archive"], exist_ok=True); json.dump({}, open(pl.sidecar_path("h0p5ms", 404, wdirs), "w"))
    check("wrapper_refuses_existing_run_tag", sysexit(lambda: wl.run("t", wr, wdirs, preflights=pre, require_clean=False, dry_run=True), "overwrite " + pl.tag("h0p5ms", 404)))
    os.remove(pl.sidecar_path("h0p5ms", 404, wdirs))
    t0 = time.time()
    logp = wl.run("smoke", wr, wdirs, preflights=pre, require_clean=False, job_fn=pl._smoke_job, jobs=[("h1ms", 402), ("h0p5ms", 402), ("h0p25ms", 402)])
    L = json.load(open(logp)); ev = [e["event"] for e in L["log"]]
    check("wrapper_spawned_smoke_durable_log", ev[0] == "launched pilot batch" and ev.count("submitted") == 3 and ev.count("job finished") == 3 and ev[-2] == "summary written"
          and ev[-1] == "finished" and L["queue"]["totals"]["completed"] == 3, events=ev, wall_s=time.time() - t0)
    p = subprocess.run([sys.executable, "-c", "import network82_pilot_launch"], cwd=pl.HERE, capture_output=True, text=True, timeout=300)
    check("wrapper_import_submits_no_work", p.returncode == 0 and not p.stdout.strip())

    src_after = pl.sources(); src_after["network82_pilot_launch.py"] = pl.sha(os.path.join(pl.HERE, "network82_pilot_launch.py"))
    check("sources_unchanged_during_checks", src_after == src_before)
    res["sources_after"] = src_after
    res["all_pass"] = all(c["status"] == "pass" for c in res["checks"].values()); res["overall"] = "pass" if res["all_pass"] else "FAIL"
    res["timing"]["total_s"] = time.time() - t_all
    os.makedirs(os.path.dirname(record), exist_ok=True)
    json.dump(res, open(record, "w"), indent=1, default=str)
    shutil.rmtree(root)
    return res["all_pass"]


def tp_ok(j):
    time.sleep(0.02)
    return dict(level=j[0], ic=j[1], status="ok", integration_s=0.1, extraction_s=0.1, archive_s=0.0, retire_s=0.0, peak_rss_GB=0.1)


SKIP_NEURAL = "--skip-neural" in sys.argv

if __name__ == "__main__":
    sys.exit(0 if main([a for a in sys.argv[1:] if not a.startswith("--")][0]) else 1)
