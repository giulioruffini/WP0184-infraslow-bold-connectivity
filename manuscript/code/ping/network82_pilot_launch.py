"""Production wrapper for the Stage B pilot (network82_pilot.py; release stage_B_production_release.md, Kaiti 9dc4cbf).
24 records: IC 402-409 ascending, steps 1, 0.5, 0.25 ms within each IC; two spawned workers; single-threaded BLAS.
Refuses unless the release note, the passing preflight records, a clean committed ping tree and no competing network82
launch are present, and refuses to overwrite the batch log or any prescribed run tag. Pins the release, wrapper,
sources, setup/inputs and preflight records; the pilot functions recheck the source/setup/input pins before
integration, raw reload and archive reload. The log is written after every event. The final summary runs inside the
production clock and caps; a stopped batch is summarized as a partial pilot.

    ../.venv/bin/python network82_pilot_launch.py "<who, when: release reference>"
    ../.venv/bin/python network82_pilot_launch.py --dry-run "<label>"      (all checks and forecast, no submission)
"""
import os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import json, subprocess, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import network82_pilot as pl

RELEASE_NOTE = os.path.join(pl.au.NOTES, "2026-10-16_kaiti_statistical_steps", "stage_B_production_release.md")
PREFLIGHTS = [os.path.join(pl.OUT, f) for f in ("preflight_pilot_revised.json", "preflight_pilot_release_checks.json")]
CAPS = dict(workers=2, compute_hours=5.0, elapsed_hours=3.0, output_GB=5.0, scratch_GB=24.0, rss_GB=40.0, summary_reserve_s=360.0)
LOAD = 1.35
# measured components (Stage A integration walls; dac6068 extraction 274 s upper; ~30 s raw hash/reload/retirement; archive < 1 s)
INTEG_S = dict(h1ms=74.4277777671814, h0p5ms=146.5550410747528, h0p25ms=277.45992493629456)
EXTRACT_S, IO_S, ARCHIVE_S = 274.4, 30.0, 0.5
RAW_BYTES = {lv: sum(int(pl.np.prod(s)) * (8 if d == "float64" else 16) for s, d in pl.expected_arrays(lv).values()) for lv in pl.LEVELS}
ARCHIVE_BYTES = 81.76e6


def jobs_order():
    return [(lv, ic) for ic in pl.ICS for lv in ("h1ms", "h0p5ms", "h0p25ms")]


def forecast_job(j):
    c = LOAD * (INTEG_S[j[0]] + EXTRACT_S + IO_S + ARCHIVE_S)
    return dict(compute_s=c, elapsed_s=c, scratch_bytes=RAW_BYTES[j[0]], output_bytes=ARCHIVE_BYTES + 3e5)


def batch_forecast(caps=CAPS):
    js = jobs_order(); fc = [forecast_job(j) for j in js]
    comp = sum(f["compute_s"] for f in fc) + caps["summary_reserve_s"]
    el = sum(f["elapsed_s"] for f in fc) / caps["workers"] + caps["summary_reserve_s"]
    peak_scr = max(RAW_BYTES[a] + RAW_BYTES[b] for a in RAW_BYTES for b in RAW_BYTES)
    out = len(js) * (ARCHIVE_BYTES + 3e5)
    ok = comp / 3600 <= caps["compute_hours"] and el / 3600 <= caps["elapsed_hours"] and peak_scr / 1e9 <= caps["scratch_GB"] and out / 1e9 <= caps["output_GB"]
    return dict(n_jobs=len(js), compute_h=comp / 3600, ideal_elapsed_h=el / 3600, peak_scratch_GB=peak_scr / 1e9, output_GB=out / 1e9, load_factor=LOAD,
                components=dict(integration_s=INTEG_S, extraction_s=EXTRACT_S, io_s=IO_S, archive_s=ARCHIVE_S, summary_reserve_s=caps["summary_reserve_s"]), ok=bool(ok))


def other_runs():
    p = subprocess.run(["pgrep", "-f", "network82_(auto|het)_launch.py|network82_rk4(_refine)?_launch.py|network82_coarse_screen_launch.py|network82_pilot_launch.py"],
                       capture_output=True, text=True)
    if p.returncode == 1:
        return []
    if p.returncode != 0:
        raise RuntimeError(f"pgrep failed with exit code {p.returncode}; not launching")
    return [int(x) for x in p.stdout.split() if int(x) != os.getpid()]


def committed(path):
    rel = os.path.relpath(path, pl.HERE)
    r = subprocess.run(["git", "-C", pl.HERE, "status", "--porcelain", "--", rel], capture_output=True, text=True)
    t = subprocess.run(["git", "-C", pl.HERE, "ls-files", "--error-unmatch", rel], capture_output=True, text=True)
    return r.returncode == 0 and not r.stdout.strip() and t.returncode == 0


class DurableLog(list):
    def __init__(self, path, head):
        super().__init__(); self.path = path; self.head = head; self.save()
    def append(self, e):
        super().append(e); self.save()
    def save(self, **extra):
        self.head.update(extra)
        json.dump(dict(self.head, log=list(self)), open(self.path, "w"), indent=1, default=str)


def preconditions(dirs=pl.DIRS, release=RELEASE_NOTE, preflights=PREFLIGHTS, require_clean=True, require_committed=True):
    os.makedirs(dirs["out"], exist_ok=True)
    logp = os.path.join(dirs["out"], "pilot_batch_log.json")
    bad = []
    if not os.path.exists(release):
        bad.append("no production release; Stage B is not released")
    for p in preflights:
        if not os.path.exists(p) or json.load(open(p)).get("overall") != "pass":
            bad.append(f"preflight {os.path.basename(p)} missing or not passing")
        elif require_committed and not committed(p):
            bad.append(f"preflight {os.path.basename(p)} not committed")
    if os.path.exists(logp):
        bad.append("refusing to overwrite the batch log")
    for lv, ic in jobs_order():
        if any(os.path.exists(x) for x in list(pl.raw_paths(lv, ic, dirs).values()) + [pl.sidecar_path(lv, ic, dirs)] + list(pl.archive_paths(lv, ic, dirs))):
            bad.append(f"refusing to overwrite {pl.tag(lv, ic)}")
    lr = pl.au.launch_record()
    if require_clean and not lr["ping_tree_clean"]:
        bad.append("ping tree not clean")
    if other_runs():
        bad.append("other network82 launches running")
    return bad, logp, lr


def run(authorization, wrapper, dirs=pl.DIRS, caps=CAPS, release=RELEASE_NOTE, preflights=PREFLIGHTS, require_clean=True, require_committed=True,
        dry_run=False, job_fn=None, jobs=None, burn=pl.BURN, win=pl.WIN, ics=pl.ICS):
    bad, logp, lr = preconditions(dirs, release, preflights, require_clean, require_committed)
    if bad:
        raise SystemExit("not launching: " + "; ".join(bad))
    fc = batch_forecast(caps)
    launch = dict(lr, **pl.pins(), caps=caps, forecast=fc, worker_authorization=authorization, wrapper=wrapper,
                  release=dict(path=os.path.relpath(release, pl.HERE), sha256=pl.sha(release)),
                  preflights=[dict(path=os.path.relpath(p, pl.HERE), sha256=pl.sha(p)) for p in preflights], order=jobs_order(),
                  blas_threads=os.environ.get("VECLIB_MAXIMUM_THREADS"))
    if not fc["ok"]:
        raise SystemExit(f"forecast breaks a cap: {fc}")
    if dry_run:
        return dict(launch=launch, dry_run=True)
    head = dict(launch=launch)
    log = DurableLog(logp, head)
    log.append(dict(t=time.strftime("%H:%M:%S"), event="launched pilot batch", n_jobs=len(jobs_order())))
    t_start = time.time()
    js = jobs if jobs is not None else [(lv, ic, launch, dirs, burn, win, caps["rss_GB"]) for lv, ic in jobs_order()]
    with ProcessPoolExecutor(caps["workers"], mp_context=mp.get_context("spawn")) as ex:
        q = pl.run_queue(js, job_fn or pl.job, ex, caps, dirs, log, t_start=t_start, forecast_job=forecast_job)
    log.save(queue=q)
    t1 = time.time()
    try:
        summ = pl.summarize(ics, tuple(pl.LEVELS), dirs, burn, win) if job_fn is None else dict(smoke=True)
        json.dump(summ, open(os.path.join(dirs["out"], "pilot_summary.json"), "w"), indent=1, allow_nan=False)
        st = dict(t=time.strftime("%H:%M:%S"), event="summary written", summary_s=time.time() - t1, partial=summ.get("partial"))
    except Exception as e:
        st = dict(t=time.strftime("%H:%M:%S"), event="summary failed", error=repr(e), summary_s=time.time() - t1)
    log.append(st)
    total_compute = q["totals"]["compute_s"] + st["summary_s"]
    log.append(dict(t=time.strftime("%H:%M:%S"), event="finished", elapsed_h=(time.time() - t_start) / 3600, compute_h=total_compute / 3600,
                    unknown_cost_jobs=q["totals"]["unknown_cost_jobs"], stop=q["stop"],
                    caps_ok=dict(compute=total_compute / 3600 <= caps["compute_hours"], elapsed=(time.time() - t_start) / 3600 <= caps["elapsed_hours"],
                                 output=pl.dir_bytes(dirs["out"]) / 1e9 <= caps["output_GB"])))
    return logp


def main():
    args = sys.argv[1:]
    dry = bool(args) and args[0] == "--dry-run"
    if dry:
        args = args[1:]
    if len(args) != 1 or not args[0].strip():
        raise SystemExit(__doc__)
    me = os.path.abspath(__file__)
    res = run(args[0], dict(path=os.path.relpath(me, pl.HERE), sha256=pl.sha(me)), dry_run=dry)
    print(json.dumps(res["launch"]["forecast"], indent=1) if dry else res)


if __name__ == "__main__":     # spawned pool workers re-import modules; only the parent launches
    main()
