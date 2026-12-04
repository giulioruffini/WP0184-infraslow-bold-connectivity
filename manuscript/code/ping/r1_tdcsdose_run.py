"""Coordinator and launch entry of the PING+ dose sweep (Kaiti's repair review of 27 November 2026, 19:31, on driver 15759e4f).

r1_tdcsdose.py stays byte-identical to the driver of the accepted checks and fixtures (sha256 15759e4f...): the record worker commands,
cases, pins, pre-retirement physical gate and archive-based acceptance are imported from it unchanged, so its checks.json and fixture.json
remain evidence on the release's worker pins. This module supersedes that file's schedule, plan, witness and run entries. Its manifest
declares the runtime under runtime.guards, which the superseded launcher refuses ("runtime configuration differs from the manifest").

Coordinator, relative to r1_tdcsdose.schedule (coordinator_diff.md):
    gate          evaluated in a helper thread, so that sampling of every live worker continues during source hashing; a gate that raises
                  or does not return within 120 s is a coordinator failure
    failures      a throwing gate, a ledger write error, an interrupt or any other exception in the coordinator terminates and reaps
                  every active child (scratch kept), records it failed and the remaining jobs skipped, and returns; run_block then writes
                  block_done with the stop reason, so a failed block is always closed in the ledger
    relaunch      after a passing gate the stop decision, pending acceptances, exited children, deadline and memory level are read again
                  immediately before launch; if they changed, the job stays pending and is gated again
    sampling      every 0.5 s; the largest interval between consecutive samples of live workers is recorded in block_done
Unchanged: at most two workers (K's decision), 300-s stagger and memory level >= 35 for a second start, level >= 15 for any start and at
runtime, 45 GB per worker and 70 GB combined RSS, fail-closed monitor reads, the four-hour deadline, and the distinction between a normal
record failure (new submissions stop, a healthy running record completes under the guards) and a resource, monitor, deadline or
coordinator failure (every active worker is terminated).

    ../.venv/bin/python r1_tdcsdose_run.py plan | witness | run <release> <queue-sha256>
"""
import copy, difflib, inspect, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_tdcsdose as dd
import r1_core as rc, r1_store as rs, r1_stage3b as s3b
td = dd.td

WORKER_DRIVER = "manuscript/code/ping/r1_tdcsdose.py"; WORKER_DRIVER_SHA = "15759e4f763347b368ebae69c429ffaa7f615189f93f5f4064dfac13f0fcc593"
LAUNCHER = "manuscript/code/ping/r1_tdcsdose_run.py"; OUT = dd.OUT; WORKERS = dd.WORKERS
POLL_S = 0.5; GATE_TIMEOUT_S = 120.0
GUARDS = dict(stagger_s=dd.STAGGER_S, memory_level_second_start=dd.MEM_LEVEL_START2, memory_level_runtime=dd.MEM_LEVEL_RUN, rss_ceiling_gb=dd.RSS_CEILING_GB, rss_sum_ceiling_gb=dd.RSS_SUM_GB,
              poll_s=POLL_S, kill_wait_s=dd.KILL_WAIT_S, accept_grace_s=dd.ACCEPT_GRACE_S, gate_timeout_s=GATE_TIMEOUT_S, min_free_gb=dd.MIN_FREE_GB, margin_gb=dd.MARGIN_GB,
              block_ceiling_s=dd.BLOCK_CEILING_S)
RUNTIME = dict(workers=WORKERS, coordinator=LAUNCHER, guards=GUARDS)
REVIEWS = dd.REVIEWS


def _safe_add(ledger, st, **row):
    try:
        ledger.add(**row)
    except BaseException as e:
        st.setdefault("ledger_errors", []).append(repr(e))


def schedule(jobs, ledger, deadline, gate, on_start, on_done, workers=WORKERS, stagger_s=dd.STAGGER_S, mem_start2=dd.MEM_LEVEL_START2, mem_run=dd.MEM_LEVEL_RUN,
             worker_ceiling_gb=dd.RSS_CEILING_GB, sum_ceiling_gb=dd.RSS_SUM_GB, mem_fn=dd.mem_level, rss_fn=dd.rss_gb, poll_s=POLL_S, kill_wait_s=dd.KILL_WAIT_S, popen=dd._popen,
             accept_grace_s=dd.ACCEPT_GRACE_S, gate_timeout_s=GATE_TIMEOUT_S):
    """Single coordinator (module docstring). jobs: dicts with id, cmd, log. gate(job, n_running) -> refusal reason or None, in a helper thread;
    on_start(job, n_running, level) writes the start row; on_done(job, code, peak_rss_gb, breach, t_start) -> (ok, problems, ledger_row) runs
    in a helper thread, and an exception, a malformed return or no return within accept_grace_s after the deadline is a failed record."""
    st = dict(stop=None, resource_stop=None, coordinator_error=None, last_start=-1e18, max_conc=0, starts=[], ends=[], deferred_by_memory=0, sum_rss_peak_gb=0.0, mem_level_min=None, samples=0,
              max_sample_gap_s=0.0)
    pending = list(jobs); running = {}; finishing = {}; gating = None; candidate = None; deferring = False; last_sample = None
    def read(fn, *a):
        try:
            v = fn(*a); return None if v is None or not np.isfinite(float(v)) else float(v)
        except Exception:
            return None
    def exited():
        return any(r["proc"].poll() is not None for r in running.values())
    def stop(reason, resource=False):
        if st["stop"] is None:
            st["stop"] = reason; ledger.add(kind="submissions_stopped", reason=reason, resource=resource)
        if resource:
            st["resource_stop"] = st["resource_stop"] or reason
            for r in running.values():
                r["breach"] = r.get("breach") or reason
            dd._terminate([r["proc"] for r in running.values()], kill_wait_s)
    try:
        while True:
            if running:
                now = time.time()
                if last_sample is not None:
                    st["max_sample_gap_s"] = max(st["max_sample_gap_s"], now - last_sample)
                last_sample = now; lvl = read(mem_fn); st["samples"] += 1
                if lvl is None:
                    stop("monitor failure: memory level unreadable", True)
                else:
                    st["mem_level_min"] = lvl if st["mem_level_min"] is None else min(st["mem_level_min"], lvl)
                    if lvl < mem_run:
                        stop(f"memory level {lvl:.0f} below {mem_run}", True)
                total = 0.0
                for jid, r in list(running.items()):
                    if r["proc"].poll() is not None:
                        continue
                    v = read(rss_fn, r["proc"].pid)
                    if v is None:
                        if r["proc"].poll() is None:
                            stop(f"monitor failure: RSS of live worker {jid} unreadable", True)
                        continue
                    r["peak"] = max(r["peak"], v); total += v
                    if v > worker_ceiling_gb:
                        r["breach"] = r.get("breach") or f"rss {v:.1f} GB above the {worker_ceiling_gb} GB worker ceiling"; stop(r["breach"], True)
                st["sum_rss_peak_gb"] = max(st["sum_rss_peak_gb"], total)
                if total > sum_ceiling_gb:
                    stop(f"combined worker RSS {total:.1f} GB above the {sum_ceiling_gb} GB ceiling", True)
                if time.time() > deadline:
                    stop("shared deadline reached", True)
            else:
                last_sample = None
            for jid, r in list(running.items()):
                code = r["proc"].poll()
                if code is None:
                    continue
                try:
                    r["logf"].close()
                except Exception:
                    pass
                del running[jid]; st["ends"].append((jid, time.time()))
                th, box = dd._call(on_done, r["job"], code, r["peak"], r.get("breach"), r["t0"]); finishing[jid] = dict(th=th, box=box, code=code, breach=r.get("breach"), peak=r["peak"])
            for jid, f in list(finishing.items()):
                if not f["th"].is_alive():
                    v = f["box"].get("value")
                    if isinstance(v, tuple) and len(v) == 3 and isinstance(v[2], dict):
                        ok, pr, row = v
                    else:
                        ok = False; pr = [f"acceptance raised {f['box'].get('error')!r}" if "error" in f["box"] else f"acceptance returned {v!r}"]
                        row = dict(kind="job_failed", job=jid, exit_code=f["code"], breach=f["breach"], rss_monitor_max_gb=f["peak"], problems=pr)
                    del finishing[jid]; ledger.add(**row)
                    if not ok:
                        stop(f"stopped after {jid}: " + "; ".join(map(str, pr)))
                elif time.time() > deadline + accept_grace_s:
                    pr = ["acceptance not completed by the shared deadline"]; del finishing[jid]
                    ledger.add(kind="job_failed", job=jid, exit_code=f["code"], breach=f["breach"], rss_monitor_max_gb=f["peak"], problems=pr); stop(f"stopped after {jid}: {pr[0]}")
            if gating is not None and st["stop"] is None:
                g = gating
                if not g["th"].is_alive():
                    gating = None
                    if "error" in g["box"]:
                        reason = f"coordinator failure: gate raised {g['box']['error']!r}"; pending.remove(g["job"]); ledger.add(kind="job_skipped", job=g["job"]["id"], reason=reason); stop(reason, True)
                    elif g["box"].get("value"):
                        reason = str(g["box"]["value"]); pending.remove(g["job"]); ledger.add(kind="job_skipped", job=g["job"]["id"], reason=reason); stop(reason)
                    else:
                        candidate = g["job"]
                elif time.time() - g["t0"] > gate_timeout_s:
                    gating = None; reason = f"coordinator failure: gate not completed in {gate_timeout_s:.0f} s"; pending.remove(g["job"])
                    ledger.add(kind="job_skipped", job=g["job"]["id"], reason=reason); stop(reason, True)
            if st["stop"]:
                gating = None; candidate = None
                for j in pending:
                    ledger.add(kind="job_skipped", job=j["id"], reason=st["stop"])
                pending = []
            if not pending and not running and not finishing:
                break
            n = len(running)
            if candidate is not None:                                          # the gate passed: read every start condition again immediately before launch
                j = candidate; candidate = None; lvl = read(mem_fn)
                if st["stop"] is None and not finishing and n < workers and time.time() < deadline and not exited() and lvl is not None and lvl >= (mem_start2 if n else mem_run):
                    pending.remove(j); t0 = time.time(); logf = None
                    try:
                        on_start(j, n, lvl); logf = open(j["log"], "w"); proc = popen(j["cmd"], logf)
                    except Exception as e:
                        if logf is not None:
                            logf.close()
                        ledger.add(kind="job_failed", job=j["id"], exit_code=None, problems=[f"launch failed: {e!r}"]); stop(f"launch failed for {j['id']}: {e!r}"); continue
                    running[j["id"]] = dict(job=j, proc=proc, logf=logf, t0=t0, peak=0.0)
                    st["last_start"] = t0; st["max_conc"] = max(st["max_conc"], n + 1); st["starts"].append((j["id"], t0, n + 1, lvl)); continue
            elif gating is None and pending and st["stop"] is None and not finishing and n < workers and time.time() - st["last_start"] >= (stagger_s if n else 0.0) and not exited():
                lvl = read(mem_fn); need = mem_start2 if n else mem_run
                if lvl is None or lvl < need:
                    if n == 0:
                        j = pending.pop(0); reason = f"memory level {lvl} unreadable or below {mem_run}: start refused"; ledger.add(kind="job_skipped", job=j["id"], reason=reason); stop(reason); continue
                    st["deferred_by_memory"] += (not deferring); deferring = True
                else:
                    deferring = False; th, box = dd._call(gate, pending[0], n); gating = dict(th=th, box=box, job=pending[0], t0=time.time())
            time.sleep(poll_s)
    except BaseException as e:                                                  # never leave a worker alive or the ledger open
        err = f"coordinator failure: {e!r}"; st["coordinator_error"] = err; st["interrupted"] = isinstance(e, KeyboardInterrupt)
        try:
            dd._terminate([r["proc"] for r in running.values()], kill_wait_s)
        except BaseException as e2:
            st.setdefault("ledger_errors", []).append(f"terminate: {e2!r}")
        for jid, r in list(running.items()):
            try:
                r["logf"].close()
            except Exception:
                pass
            _safe_add(ledger, st, kind="job_failed", job=jid, exit_code=r["proc"].poll(), breach=r.get("breach") or err, rss_monitor_max_gb=r["peak"], problems=[err])
        for jid, f in list(finishing.items()):
            _safe_add(ledger, st, kind="job_failed", job=jid, exit_code=f["code"], breach=f["breach"], rss_monitor_max_gb=f["peak"], problems=[err + " before acceptance completed"])
        for j in pending:
            _safe_add(ledger, st, kind="job_skipped", job=j["id"], reason=err)
        if st["stop"] is None:
            _safe_add(ledger, st, kind="submissions_stopped", reason=err, resource=True)
        st["stop"] = st["stop"] or err; st["resource_stop"] = st["resource_stop"] or err
    return st


def run_block(ledger, open_row, jobs, deadline, gate, on_start, on_done, **kw):
    """block_open, the coordinator, and an unconditional block_done carrying the stop reason."""
    ledger.add(**open_row); t0 = time.time(); st = None; err = None
    try:
        st = schedule(jobs, ledger, deadline, gate, on_start, on_done, **kw)
    except BaseException as e:
        err = f"launcher failure: {e!r}"
    stopped = err or (st or {}).get("stop")
    row = dict(kind="block_done", block=open_row.get("block"), release=open_row.get("release"), wall_s=time.time() - t0, stopped=stopped)
    if st:
        row.update(resource_stop=st["resource_stop"], coordinator_error=st["coordinator_error"], max_concurrent=st["max_conc"], deferred_by_memory=st["deferred_by_memory"], sum_rss_peak_gb=st["sum_rss_peak_gb"],
                   memory_level_min=st["mem_level_min"], samples=st["samples"], max_sample_gap_s=st["max_sample_gap_s"], ledger_errors=st.get("ledger_errors"))
    try:
        row["free_gb"] = s3b.free_gb(); ledger.add(**row)
    except BaseException as e:
        print(f"block_done could not be written: {e!r}", file=sys.stderr)
    return st, stopped


# ------------------------------------------------------------------ plan and launch gate ----------------------------------------------
def launch_problems(man, qp, pins_now=None, report_now=None, worker_sha=None, launcher_sha=None, need_witness=True):
    pins_now = dd.pins() if pins_now is None else pins_now; report_now = dd.report_pins() if report_now is None else report_now
    bad = [f"pin changed: {k}" for k in man["pins"] if pins_now.get(k) != man["pins"][k]] + [f"unpinned source: {k}" for k in pins_now if k not in man["pins"]]
    bad += [f"report pin changed: {k}" for k in man["report_pins"] if report_now.get(k) != man["report_pins"][k]]
    if not ((worker_sha or rc.sha(os.path.join(HERE, "r1_tdcsdose.py"))) == WORKER_DRIVER_SHA == man.get("driver_sha256")):
        bad.append("worker driver r1_tdcsdose.py differs from the driver of the accepted checks and fixtures")
    if rc.sha(os.path.join(HERE, "r1_tdcs.py")) != dd.RELEASED["driver_sha256"]:
        bad.append("accepted driver r1_tdcs.py differs from release bc0c9ba")
    lsha = launcher_sha or rc.sha(os.path.abspath(__file__))
    if man.get("launcher_sha256") != lsha:
        bad.append("launcher differs from the manifest")
    if man["queue_sha256"] != rc.sha(qp):
        bad.append("queue file differs from the manifest")
    if json.load(open(qp))["queue"] != json.loads(json.dumps(dd.dose_cases(), default=str)):
        bad.append("queue differs from the rebuilt cases")
    if man.get("runtime") != json.loads(json.dumps(RUNTIME)):
        bad.append("runtime configuration differs from the manifest")
    for nm in ("checks", "fixture"):
        pth = os.path.join(OUT, nm + ".json")
        if not os.path.exists(pth):
            bad.append(f"{nm}.json missing"); continue
        d = json.load(open(pth))
        if not d.get("pass_all"):
            bad.append(f"{nm} did not pass")
        if d.get("pins") != man["pins"] or d.get("driver_sha256") != WORKER_DRIVER_SHA:
            bad.append(f"{nm} ran on sources that differ from the manifest pins")
    if need_witness:
        pth = os.path.join(OUT, "run_witnesses.json"); d = json.load(open(pth)) if os.path.exists(pth) else {}
        if not d.get("pass_all") or d.get("launcher_sha256") != lsha:
            bad.append("coordinator witnesses missing, failed or run on another launcher")
    return bad


def plan_main():
    """The manifest of r1_tdcsdose.plan_main (queue, worker pins, report pins, declared cases) with the launcher, its runtime and gates."""
    dd.plan_main(); mp = os.path.join(OUT, "manifest.json"); man = json.load(open(mp)); g = man["gates"]
    man.update(worker_configuration=man["runtime"].get("configure"), launcher=LAUNCHER, launcher_sha256=rc.sha(os.path.abspath(__file__)), runtime=RUNTIME, review_pins={f: rc.sha(os.path.join(rc.ROOT, f)) for f in REVIEWS},
               worker_driver_note="r1_tdcsdose.py is byte-identical to the driver of checks.json and fixture.json; its schedule, plan, witness and run entries are superseded by the launcher, "
                                  "and its launch gate refuses this manifest's runtime",
               launch="cd manuscript/code/ping && caffeinate -i ../.venv/bin/python r1_tdcsdose_run.py run <release-commit> <queue-sha256>")
    g.update(provenance="accepted driver byte-identical to bc0c9ba; worker driver byte-identical to the driver of the checks and fixtures; current worker pins, report pins, launcher and queue equal this "
                        "manifest; checks.json and fixture.json pass on these pins; run_witnesses.json passes on this launcher",
             workers=f"at most {WORKERS} concurrent workers (K's decision) under one coordinator; a second start needs kern.memorystatus_level >= {dd.MEM_LEVEL_START2} and {dd.STAGGER_S:.0f} s since the previous "
                     f"start; any start needs a readable level >= {dd.MEM_LEVEL_RUN}; the gate runs in a helper thread and every start condition is read again before launch; no other simulation worker at launch",
             resources=f"sampled every {POLL_S} s, also during gate evaluation: worker RSS <= {dd.RSS_CEILING_GB} GB, combined worker RSS <= {dd.RSS_SUM_GB} GB, memory level >= {dd.MEM_LEVEL_RUN}; a breach, an "
                       "unreadable live-worker RSS or memory level, the deadline, a throwing or hanging gate or any coordinator exception terminates every active worker (scratch kept) and closes the ledger failed",
             failure="a failed record (exit, acceptance, exception, malformed result) stops new submissions while healthy running records complete under the guards; resource, monitor, deadline and "
                     "coordinator failures terminate active workers; block_done is always written")
    json.dump(man, open(mp, "w"), indent=1, default=float); print("launcher_sha256", man["launcher_sha256"]); return man


# ------------------------------------------------------------------ witnesses ---------------------------------------------------------
def _dummy(jid, secs, code=0):
    return dict(id=jid, cmd=[sys.executable, "-c", f"import time, sys; time.sleep({secs}); sys.exit({code})"], log=os.devnull)


class _Recorder:
    """Popen wrapper that keeps every child, so a witness can assert that none is left alive."""
    def __init__(self):
        self.procs = []
    def __call__(self, cmd, logf):
        p = dd._popen(cmd, logf); self.procs.append(p); return p
    def all_dead(self):
        return bool(self.procs) and all(p.poll() is not None for p in self.procs)


class _FailingLedger(rs.Ledger):
    def __init__(self, fail_kind):
        super().__init__(None); self.fail_kind = fail_kind; self.failed = 0
    def add(self, **row):
        if row.get("kind") == self.fail_kind and not self.failed:
            self.failed += 1; raise OSError("ledger write failed")
        super().add(**row)


def _run(jobs, gate=None, on_done=None, deadline_s=60.0, ledger=None, block=False, **kw):
    L = ledger or rs.Ledger(None); rec = _Recorder(); kw.setdefault("mem_fn", lambda: 90); kw.setdefault("rss_fn", lambda pid: 0.1); kw.setdefault("poll_s", 0.2); kw.setdefault("kill_wait_s", 5.0)
    def on_start(j, n, lvl):
        L.add(kind="job_start", job=j["id"], concurrent=n + 1, level=lvl)
    def od(j, code, rss, breach, t0):
        ok = code == 0 and breach is None; return ok, ([] if ok else [f"exit {code}, breach {breach}"]), dict(kind="job_done" if ok else "job_failed", job=j["id"], code=code, breach=breach)
    t0 = time.time(); g = gate or (lambda j, n: None)
    if block:
        st, stopped = run_block(L, dict(kind="block_open", block="witness", release="w"), jobs, time.time() + deadline_s, g, on_start, on_done or od, popen=rec, **kw)
    else:
        st = schedule(jobs, L, time.time() + deadline_s, g, on_start, on_done or od, popen=rec, **kw)
    return st, L.rows, time.time() - t0, rec


def gate_and_failure_witnesses():
    out = {}; kinds = dd._kinds
    def throwing(j, n):
        if j["id"] == "M":
            raise OSError("source pin unreadable")
        return None
    st, rows, el, rec = _run([_dummy("L", 30), _dummy("M", 1), _dummy("N", 1)], gate=throwing, stagger_s=0.2, block=True)
    out["throwing_gate_live_child"] = dict(kinds=kinds(rows), stop=st["stop"], elapsed_s=el, children_dead=rec.all_dead(), last_row=rows[-1], breach=[r.get("breach") for r in rows if r.get("job") == "L" and r["kind"] == "job_failed"],
                                           pass_=bool(kinds(rows) == {"L": "job_failed", "M": "job_skipped", "N": "job_skipped"} and "gate raised" in str(st["stop"]) and st["resource_stop"] and rec.all_dead() and len(rec.procs) == 1
                                                      and rows[0]["kind"] == "block_open" and rows[-1]["kind"] == "block_done" and "gate raised" in str(rows[-1]["stopped"]) and el < 15))
    def always_throwing(j, n):
        raise OSError("source pin unreadable")
    st, rows, el, rec = _run([_dummy("A", 1), _dummy("B", 1)], gate=always_throwing, block=True)
    out["throwing_gate_no_child"] = dict(kinds=kinds(rows), stop=st["stop"], pass_=bool(kinds(rows) == {"A": "job_skipped", "B": "job_skipped"} and not rec.procs and "gate raised" in str(rows[-1]["stopped"])))
    def hanging(j, n):
        if j["id"] == "M":
            time.sleep(30)
        return None
    st, rows, el, rec = _run([_dummy("L", 30), _dummy("M", 1)], gate=hanging, stagger_s=0.2, gate_timeout_s=1.5, block=True)
    out["hanging_gate_live_child"] = dict(kinds=kinds(rows), stop=st["stop"], elapsed_s=el, children_dead=rec.all_dead(),
                                          pass_=bool(kinds(rows) == {"L": "job_failed", "M": "job_skipped"} and "gate not completed" in str(st["stop"]) and rec.all_dead() and rows[-1]["kind"] == "block_done" and el < 15))
    times = []; span = {}
    def stamped():
        times.append(time.time()); return 90
    def slow(j, n):
        if j["id"] == "M":
            span["t0"] = time.time(); time.sleep(3.0); span["t1"] = time.time()
        return None
    st, rows, el, rec = _run([_dummy("L", 6), _dummy("M", 1)], gate=slow, stagger_s=0.2, mem_fn=stamped)
    inside = [t for t in times if span["t0"] <= t <= span["t1"]]
    out["monitor_active_during_gate"] = dict(samples_during_gate=len(inside), gate_s=span["t1"] - span["t0"], max_sample_gap_s=st["max_sample_gap_s"], kinds=kinds(rows), starts=[r["job"] for r in rows if r["kind"] == "job_start"],
                                             pass_=bool(len(inside) >= 8 and st["max_sample_gap_s"] < 0.6 and kinds(rows) == {"L": "job_done", "M": "job_done"} and [r["job"] for r in rows if r["kind"] == "job_start"] == ["L", "M"]))
    st, rows, el, rec = _run([_dummy("F", 0.5), _dummy("L", 30), _dummy("P", 1)], stagger_s=0.2, ledger=_FailingLedger("job_done"), block=True)
    out["ledger_failure_live_child"] = dict(kinds=kinds(rows), stop=st["stop"], error=st["coordinator_error"], elapsed_s=el, children_dead=rec.all_dead(), last_row=rows[-1]["kind"],
                                            pass_=bool("ledger write failed" in str(st["coordinator_error"]) and rec.all_dead() and kinds(rows).get("L") == "job_failed" and kinds(rows).get("P") == "job_skipped"
                                                       and rows[-1]["kind"] == "block_done" and rows[-1]["stopped"] and el < 15))
    calls = dict(n=0)
    def interrupting():
        calls["n"] += 1
        if calls["n"] > 4:
            raise KeyboardInterrupt()
        return 90
    st, rows, el, rec = _run([_dummy("L", 30), _dummy("Q", 1)], stagger_s=60.0, mem_fn=interrupting, block=True)
    out["interrupt_live_child"] = dict(kinds=kinds(rows), stop=st["stop"], interrupted=st.get("interrupted"), children_dead=rec.all_dead(), elapsed_s=el,
                                       pass_=bool(st.get("interrupted") and rec.all_dead() and kinds(rows) == {"L": "job_failed", "Q": "job_skipped"} and rows[-1]["kind"] == "block_done" and "KeyboardInterrupt" in str(rows[-1]["stopped"]) and el < 15))
    lv = dict(v=90)
    def changing(j, n):
        if j["id"] == "B":
            lv["v"] = 30; time.sleep(1.5)                                       # during B's gate the level falls below the second-start threshold
        return None
    st, rows, el, rec = _run([_dummy("A", 4), _dummy("B", 1), _dummy("C", 1)], gate=changing, stagger_s=0.2, mem_fn=lambda: lv["v"])
    out["conditions_reread_after_gate"] = dict(kinds=kinds(rows), max_concurrent=st["max_conc"], deferred=st["deferred_by_memory"], elapsed_s=el,
                                               pass_=bool(kinds(rows) == {"A": "job_done", "B": "job_done", "C": "job_done"} and st["max_conc"] == 1 and st["deferred_by_memory"] > 0))
    return out


def coordinator_diff():
    a = inspect.getsource(dd.schedule).splitlines(); b = inspect.getsource(schedule).splitlines()
    d = list(difflib.unified_diff(a, b, fromfile="r1_tdcsdose.py:schedule (15759e4f)", tofile="r1_tdcsdose_run.py:schedule", lineterm="", n=1))
    lines = ["# Coordinator against the superseded r1_tdcsdose.schedule", "", "Generated by `r1_tdcsdose_run.py witness`. `r1_tdcsdose.py` is imported, never edited.", "", "```diff"] + d + ["```", ""]
    open(os.path.join(OUT, "coordinator_diff.md"), "w").write("\n".join(lines) + "\n"); return dict(diff_lines=len(d), superseded_lines=len(a), coordinator_lines=len(b))


def witness_main():
    """Launch-gate refusals, the unchanged worker driver, the seventeen coordinator witnesses of r1_tdcsdose on this coordinator, and the gate and
    coordinator-failure witnesses; dummy processes only, no trajectory."""
    man = json.load(open(os.path.join(OUT, "manifest.json"))); qp = os.path.join(OUT, "queue.json"); pn = dd.pins(); rpn = dd.report_pins(); lsha = rc.sha(os.path.abspath(__file__))
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), launcher_sha256=lsha); lp_ = lambda m=man, **kw: launch_problems(m, qp, kw.pop("pins_now", pn), kw.pop("report_now", rpn), need_witness=False, **kw)
    clean = lp_(); out["launch_state"] = dict(problems=clean, pass_=not clean)
    t_ = copy.deepcopy(man); t_["pins"]["manuscript/code/ping/r1_q2natc.py"] = "0" * 64; b_ = lp_(t_); out["changed_pin"] = dict(problems=b_, pass_=any(p.startswith("pin changed") for p in b_))
    b_ = lp_(worker_sha="1" * 64); out["changed_worker_driver"] = dict(problems=b_, pass_=any("worker driver" in p for p in b_))
    b_ = lp_(launcher_sha="2" * 64); out["changed_launcher"] = dict(problems=b_, pass_="launcher differs from the manifest" in b_)
    r2 = dict(rpn); r2[dd.REPORT_FILES[0]] = "3" * 64; b_ = lp_(report_now=r2); out["changed_report"] = dict(problems=b_, pass_=any(p.startswith("report pin changed") for p in b_))
    t_ = copy.deepcopy(man); t_["runtime"]["guards"]["rss_sum_ceiling_gb"] = 90.0; b_ = lp_(t_); out["changed_runtime"] = dict(problems=b_, pass_="runtime configuration differs from the manifest" in b_)
    cur = dict(pn); cur["manuscript/code/ping/extra.py"] = "1" * 64; b_ = lp_(pins_now=cur); out["unpinned_source"] = dict(problems=b_, pass_=any(p.startswith("unpinned source") for p in b_))
    b_ = launch_problems(man, qp, pn, rpn, launcher_sha="4" * 64); out["witnesses_bound_to_launcher"] = dict(problems=b_, pass_=any("coordinator witnesses" in p for p in b_))
    led = [dict(kind="block_open", release="w")]; out["duplicate_launch"] = dict(pass_=bool(td.duplicate_launch(led, "w") and not td.duplicate_launch(led, "v")))
    old = dd.launch_problems(man, qp, pn, rpn); out["superseded_launcher_refuses_manifest"] = dict(problems=old, pass_="runtime configuration differs from the manifest" in old)
    ck = json.load(open(os.path.join(OUT, "checks.json"))); fx = json.load(open(os.path.join(OUT, "fixture.json"))); wsha = rc.sha(os.path.join(HERE, "r1_tdcsdose.py"))
    out["worker_driver_unchanged"] = dict(sha256=wsha, checks_driver=ck.get("driver_sha256"), fixture_driver=fx.get("driver_sha256"), checks_pins_current=bool(ck.get("pins") == pn), fixture_pins_current=bool(fx.get("pins") == pn),
                                          record_command="r1_tdcsdose.py record <case>, the command and environment of r1_tdcsdose._popen exercised by the fixtures",
                                          pass_=bool(wsha == WORKER_DRIVER_SHA == ck.get("driver_sha256") == fx.get("driver_sha256") and ck.get("pins") == pn and fx.get("pins") == pn and ck.get("pass_all") and fx.get("pass_all")))
    prev = dd.schedule; dd.schedule = schedule                                 # the seventeen witnesses of r1_tdcsdose, unchanged, on this coordinator
    try:
        out["coordinator_17"] = dd.scheduler_witnesses()
    finally:
        dd.schedule = prev
    out["gate_and_failure"] = gate_and_failure_witnesses(); out["coordinator_diff"] = coordinator_diff()
    out["pass_all"] = bool(all(v["pass_"] for k, v in out.items() if isinstance(v, dict) and "pass_" in v) and all(v["pass_"] for v in out["coordinator_17"].values()) and all(v["pass_"] for v in out["gate_and_failure"].values()))
    json.dump(out, open(os.path.join(OUT, "run_witnesses.json"), "w"), indent=1, default=str)
    print(json.dumps({k: (v.get("pass_") if isinstance(v, dict) and "pass_" in v else {kk: vv["pass_"] for kk, vv in v.items()} if k in ("coordinator_17", "gate_and_failure") else v) for k, v in out.items()}, indent=1))
    print("pass_all", out["pass_all"]); return out


# ------------------------------------------------------------------ production --------------------------------------------------------
def run_main(release, queue_sha):
    """Production block after Kaiti's technical pin: the launch gate, then run_block with the declared guards."""
    man = json.load(open(os.path.join(OUT, "manifest.json"))); qp = os.path.join(OUT, "queue.json"); cases = json.load(open(qp))["queue"]
    bad = launch_problems(man, qp) + ([] if queue_sha == man["queue_sha256"] == rc.sha(qp) else ["queue hash differs from the pinned hash"])
    workers = td.other_workers()
    if workers:
        bad.append(f"other simulation workers running: {workers}")
    lp = os.path.join(OUT, "ledger.json")
    if os.path.exists(lp) and td.duplicate_launch(json.load(open(lp))["rows"], release):
        bad.append("duplicate launch")
    if bad:
        raise RuntimeError("launch refused: " + "; ".join(bad))
    ledger = rs.Ledger(lp); t0 = time.time(); deadline = t0 + dd.BLOCK_CEILING_S; need = max(dd.MIN_FREE_GB, max(v["scratch_gb"] for v in td.requirements().values()) + dd.MARGIN_GB); jobs = []
    for d in ("cases", "logs"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    for c in cases:
        c = dict(c, release=release); cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if os.path.exists(cp) and json.dumps(json.load(open(cp)), sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(c, default=str)), sort_keys=True):
            raise RuntimeError(f"existing case file differs: {cp}")
        json.dump(c, open(cp, "w"), indent=1, default=str)
        jobs.append(dict(id=c["id"], case=c, cp=cp, cmd=[sys.executable, os.path.join(HERE, "r1_tdcsdose.py"), "record", cp], log=os.path.join(OUT, "logs", c["id"] + ".log")))
    try:
        lvl0 = dd.mem_level()
    except Exception:
        lvl0 = None
    open_row = dict(kind="block_open", block=f"fit_{dd.BLOCK}", release=release, queue_sha=queue_sha, manifest_sha=rc.sha(os.path.join(OUT, "manifest.json")), pins=man["pins"], report_pins=man["report_pins"],
                    launcher=LAUNCHER, launcher_sha256=man["launcher_sha256"], t0=t0, t_end=deadline, workers=WORKERS, runtime=RUNTIME, memory_level=lvl0, free_gb_required_per_record=need,
                    git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), free_gb=s3b.free_gb())
    def gate(j, n):
        free = s3b.free_gb(); pn = dd.pins(); pb = [k for k in man["pins"] if pn.get(k) != man["pins"][k]] + [k for k in pn if k not in man["pins"]]
        return (f"sources changed: {pb}" if pb else None) or ("launcher changed" if rc.sha(os.path.abspath(__file__)) != man["launcher_sha256"] else None) \
            or ("deadline" if time.time() + dd.EST_RECORD_S > deadline else None) or (f"free disk {free:.1f} GB below {need * (n + 1):.1f} GB" if free < need * (n + 1) else None)
    def on_start(j, n, lvl):
        ledger.add(kind="job_start", job=j["id"], t0=time.time(), free_gb=s3b.free_gb(), case_sha=rc.sha(j["cp"]), concurrent=n + 1, memory_level=lvl)
    def on_done(j, code, rss, breach, ts):
        rp = os.path.join(OUT, "results", j["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"exit {code}")
        ok, pr = dd.accept(j["case"], res, OUT, code, breach)
        return ok, pr, dict(kind="job_done" if ok else "job_failed", job=j["id"], wall_s=time.time() - ts, exit_code=code, rss_monitor_max_gb=rss, breach=breach, problems=pr, npz_sha256=res.get("npz_sha256"),
                            witnesses=res.get("witnesses"), timings_s=res.get("timings_s"), rss_now_gb=res.get("rss_now_gb"), retention=res.get("retention"), free_gb_after=s3b.free_gb())
    st, stopped = run_block(ledger, open_row, jobs, deadline, gate, on_start, on_done)
    return 1 if stopped else 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "plan":
        plan_main()
    elif cmd == "witness":
        witness_main()
    elif cmd == "run":
        sys.exit(run_main(sys.argv[2], sys.argv[3]))
    else:
        raise SystemExit(__doc__)
