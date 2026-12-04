"""Overnight campaign wrapper (overnight_release.md, Kaiti 4ee5e0b): homogeneous block (3G*, beta = 0, IC 402-409)
then the receptor grid (G/G* in {0,1,3} x beta/beta_H in {0,0.8,1.6}, IC 402-404, the 3G*, beta = 0 cell reused), each
(condition, IC) a pair job (0.5 then 0.25 ms) on two spawned workers, BLAS 1. Admission reserves the full pair, the
running pairs and the 30-min summary; stops on any failure or cap. Refuses without the release, a passing committed
preflight, a clean ping tree, or with competing launches or existing outputs.

    ../.venv/bin/python network82_overnight_launch.py "<authorization text>"
    ../.venv/bin/python network82_overnight_launch.py --dry-run "<label>"
"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import json, subprocess, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import network82_overnight as ov, network82_pilot as pl, network82_pilot_launch as pwl

PREFLIGHT = os.path.join(ov.OUT, "preflight_overnight.json")
CAMPAIGN_START = "2026-10-16 18:36"          # release time; the 12-h campaign clock
DEADLINE = "2026-10-17 08:30"
LOAD = 1.35


def _epoch(s):
    return time.mktime(time.strptime(s, "%Y-%m-%d %H:%M"))


def caps_now(used_processing_h, summary_s=1800.0):
    el = min(_epoch(CAMPAIGN_START) + 12 * 3600, _epoch(DEADLINE)) - time.time()
    return dict(workers=2, compute_hours=24.0 - used_processing_h, elapsed_hours=el / 3600, output_GB=16.0, scratch_GB=40.0, rss_GB=36.0, summary_reserve_s=summary_s)


def forecast_job_factory(meas):
    def fj(j):
        c = LOAD * sum(meas["integration_s"][lv] + meas["extraction_s"] + meas["io_s"] for lv in ("h0p5ms", "h0p25ms"))
        return dict(compute_s=c, elapsed_s=c, scratch_bytes=ov.raw_bytes("h0p5ms"), output_bytes=2 * meas["archive_bytes"])
    return fj


def allocated_factory(dirs):
    def al(j):
        b = 0
        for lv in ov.LEVELS:
            b += sum(os.path.getsize(p) for p in ov.raw_paths(j[0], j[1], lv, j[2], dirs).values() if os.path.exists(p))
        return 0, b
    return al


def batch_forecast(meas, caps):
    fj = forecast_job_factory(meas); js = ov.campaign_order()
    comp = sum(fj(j)["compute_s"] for j in js) + caps["summary_reserve_s"]
    el = comp / caps["workers"]
    return dict(n_pairs=len(js), n_records=2 * len(js), compute_h=comp / 3600, ideal_elapsed_h=el / 3600, peak_scratch_GB=2 * ov.raw_bytes("h0p5ms") / 1e9,
                output_GB=2 * len(js) * meas["archive_bytes"] / 1e9, measured=meas, load_factor=LOAD,
                fits=bool(comp / 3600 <= caps["compute_hours"] and el / 3600 <= caps["elapsed_hours"]))


def run(authorization, wrapper, dirs=ov.DIRS, dry_run=False, used_processing_h=0.0, job_fn=None, jobs=None, require_clean=True, preflight=PREFLIGHT):
    bad = []
    if not os.path.exists(ov.RELEASE):
        bad.append("no overnight release")
    if not os.path.exists(preflight) or json.load(open(preflight)).get("overall") != "pass":
        bad.append("preflight missing or not passing")
    elif require_clean and not pwl.committed(preflight):
        bad.append("preflight not committed")
    os.makedirs(dirs["out"], exist_ok=True)
    logp = os.path.join(dirs["out"], "overnight_batch_log.json")
    if os.path.exists(logp):
        bad.append("refusing to overwrite the batch log")
    for g, b, ic in ov.campaign_order():
        for lv in ov.LEVELS:
            if any(os.path.exists(x) for x in list(ov.raw_paths(g, b, lv, ic, dirs).values()) + [ov.sidecar_path(g, b, lv, ic, dirs)]):
                bad.append(f"refusing to overwrite {ov.tag(g, b, lv, ic)}")
    lr = ov.au.launch_record()
    if require_clean and not lr["ping_tree_clean"]:
        bad.append("ping tree not clean")
    if pwl.other_runs():
        bad.append("other network82 launches running")
    if bad:
        raise SystemExit("not launching: " + "; ".join(bad))
    meas = json.load(open(preflight))["forecast_inputs"]
    caps = caps_now(used_processing_h)
    fc = batch_forecast(meas, caps)
    launch = dict(lr, **ov.pins(), caps=caps, forecast=fc, worker_authorization=authorization, wrapper=wrapper,
                  release=dict(path=os.path.relpath(ov.RELEASE, ov.HERE), sha256=ov.sha(ov.RELEASE)),
                  preflight=dict(path=os.path.relpath(preflight, ov.HERE), sha256=ov.sha(preflight)), order=ov.campaign_order(), blas_threads=os.environ.get("VECLIB_MAXIMUM_THREADS"))
    launch.pop("order_auto", None)
    if dry_run:
        return dict(launch=launch)
    log = pwl.DurableLog(logp, dict(launch=launch))
    log.append(dict(t=time.strftime("%H:%M:%S"), event="launched overnight campaign", n_pairs=len(ov.campaign_order()), forecast_fits=fc["fits"]))
    js = jobs if jobs is not None else [(g, b, ic, launch, dirs, ov.BURN, ov.WIN, caps["rss_GB"]) for g, b, ic in ov.campaign_order()]
    with ProcessPoolExecutor(caps["workers"], mp_context=mp.get_context("spawn")) as ex:
        q = pl.run_queue(js, job_fn or ov.pair_job, ex, caps, dirs, log, t_start=time.time(), forecast_job=forecast_job_factory(meas), allocated=allocated_factory(dirs))
    log.save(queue=q)
    log.append(dict(t=time.strftime("%H:%M:%S"), event="finished", compute_h=q["totals"]["compute_s"] / 3600, stop=q["stop"], not_submitted=q["not_submitted"]))
    return logp


def main():
    args = sys.argv[1:]; dry = bool(args) and args[0] == "--dry-run"
    if dry:
        args = args[1:]
    if len(args) != 1 or not args[0].strip():
        raise SystemExit(__doc__)
    used = float(os.environ.get("OVERNIGHT_USED_PROCESSING_H", "0"))
    me = os.path.abspath(__file__)
    res = run(args[0], dict(path=os.path.relpath(me, ov.HERE), sha256=ov.sha(me)), dry_run=dry, used_processing_h=used)
    print(json.dumps(res["launch"]["forecast"], indent=1, default=str) if dry else res)


if __name__ == "__main__":     # spawned pool workers re-import modules; only the parent launches
    main()
