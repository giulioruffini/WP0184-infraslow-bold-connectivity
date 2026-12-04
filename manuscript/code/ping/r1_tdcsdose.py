"""PING+ target-polarization dose sweep (Kaiti's specification notes/2026-11-27_kaiti_tdcs_followup/README.md, 55abffe, with the scoring
additions of b2a9079 and the repairs of preparation_review.md, a714789; K's request of 27 November 2026 for stronger polarization and his
decision "do parallel").

The accepted driver r1_tdcs.py (release bc0c9ba, sha256 89b53322...) is imported and never edited: its numerical functions, record worker,
witnesses and acceptance run unchanged. The runtime configuration is declared here, by assignment to r1_tdcs module globals before any case
is built or record is run (configure()):
    ARMS     six offset arms added, neg010 pol025 neg025 pol050 neg050 pol100 (-0.10 ... +1.00 mV); the released arms are unchanged
    BLOCK    "tdcsdose": case block fit_tdcsdose, record identity and verify_record
    PREFIX   "tdcsdose": case namespace s3b_tdcsdose<arm>_...
    OUT      notes/2026-11-27_klaus_tdcsdose, scratch <scratch>/fit_tdcsdose, fixture folders likewise
    SPEC     55abffe, SPEC_NOTES the follow-up README and statistics review (the preparation review is pinned in the manifest)
    pins     r1_tdcs.pins plus this driver, so that every archive carries the release's worker pins
and, in the record worker processes only (install_gate()), a pre-retirement physical gate in front of r1_store.retire: the saved archive's
dose and target, 82 physical nodes, zero post-step and RK4-stage negative delivered counts and finite positive delivered minima must hold
before any scratch is deleted; otherwise the worker raises, the record fails and its scratch is kept. Everything else is the released
PING+ case: target 25, parameters, step, initialization, 400-s shadow and 400-600-s cosine ramp, 3000-s records, windows [1000, 2000) and
[2000, 3000), normalization [1000, 3000), the matched block-N natives, analysis and archive.

Order (Kaiti): within each IC -0.10, +0.25, -0.25, +0.50, -0.50, +1.00 mV; IC 1402 then IC 1401.

Workers (K's decision, Kaiti's guards): one coordinator owns every child process and is the only writer of the ledger and of the stop
decision. It samples each live worker's RSS and kern.memorystatus_level at least once per second. A worker above 45 GB RSS, a combined
worker RSS above 70 GB, a memory level below 15, an unreadable memory level or live-worker RSS (a missing PID is accepted only after the
process has exited), or the shared four-hour deadline terminates every active worker, keeps its scratch and stops the block. A normal
record failure (non-zero exit, failed acceptance, an exception or a malformed result in acceptance) stops new submissions while a healthy
running record completes under the same guards. A start requires no stop, no unprocessed exit and no pending acceptance, a passing gate
(sources, deadline, free disk >= 60 GB or measured scratch + 10 GB per running record), a readable memory level >= 15, and for a second
concurrent worker >= 35 and 300 s since the previous start, all rechecked immediately before launch. The stagger does not guarantee
non-overlapping analysis peaks; the combined ceiling bounds them. The report scripts are pinned in the manifest and gate the launch.

    ../.venv/bin/python r1_tdcsdose.py check | fixture | plan | witness | run <release> <queue-sha256>
"""
import copy, glob, json, os, subprocess, sys, threading, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_tdcs as td
import nodes, sampler_nb as sn, r1_core as rc, r1_stage3 as s3, r1_stage3b as s3b, r1_store as rs, r1_slcal as sl, r1_q2natc as qn, r1_q2fast as fq
from r1_q2onset import _ramp

RELEASED = dict(release="bc0c9ba", driver_sha256="89b53322263f29fd329474bda9824aec318a22c06568f9a00f16e272d4181c3b", manifest="notes/2026-11-27_klaus_tdcs/manifest.json")
DOSES = (("neg010", -0.10), ("pol025", 0.25), ("neg025", -0.25), ("pol050", 0.50), ("neg050", -0.50), ("pol100", 1.00))
ARM_ORDER = tuple(a for a, _ in DOSES); U_OF = dict(DOSES); ICS = (1402, 1401); FIX_ARMS = ("neg050", "pol100"); FORCED = (1402, "neg010")
BLOCK = "tdcsdose"; OUT = os.path.join(rc.NOTES, "2026-11-27_klaus_tdcsdose"); SCRATCH = os.path.join(rc.SCRATCH, "fit_tdcsdose")
FIX_DIR = os.path.join(rc.SCRATCH, "fixture_tdcsdose"); FIX_SCRATCH = os.path.join(rc.SCRATCH, "fit_tdcsdose_fixture"); FORCED_SCRATCH = os.path.join(rc.SCRATCH, "fit_tdcsdose_forced")
SPEC = "55abffe"; SPEC_NOTES = ["notes/2026-11-27_kaiti_tdcs_followup/README.md", "notes/2026-11-27_kaiti_tdcs_followup/statistics_review.md"]
REVIEWS = ["notes/2026-11-27_kaiti_tdcs_followup/preparation_review.md"]   # recorded in the manifest; the cases, and so the queue, keep the 6205af6 content
REPORT_FILES = ("manuscript/code/ping/r1_tdcsdose_report.py", "manuscript/code/ping/r1_tdcs_report.py")
WORKERS = 2; STAGGER_S = 300.0; MEM_LEVEL_START2 = 35; MEM_LEVEL_RUN = 15; RSS_CEILING_GB = 45.0; RSS_SUM_GB = 70.0; MIN_FREE_GB = 60.0; MARGIN_GB = 10.0
POLL_S = 1.0; KILL_WAIT_S = 60.0; ACCEPT_GRACE_S = 120.0; BLOCK_CEILING_S = 4.0 * 3600.0; EST_RECORD_S = 900.0
EST_BASIS = ("bc0c9ba PING+ records took 721-879 s with one worker (integration 268-300 s, analysis 256-368 s); a concurrent record is expected to take "
             "about the same or up to ~20% longer. Twelve records: about 1.6-2 h with two workers, 2.7 h if the memory gates hold the block to one worker")
THREAD_ENV = dict(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1")   # as r1_slcal._monitored
_RELEASED_ARMS = copy.deepcopy(td.ARMS); _td_pins = td.pins; _rs_retire = rs.retire


def pins():
    """Worker pins: the released driver's pins (every executed source and the matched natives) plus this driver."""
    p = _td_pins(); p["manuscript/code/ping/r1_tdcsdose.py"] = rc.sha(os.path.abspath(__file__)); return p


def report_pins():
    return {f: rc.sha(os.path.join(rc.ROOT, f)) for f in REPORT_FILES}


def configure():
    for a, u in DOSES:
        d = dict(u_mv=float(u), hp=False, desc=f"target pyramidal somatic offset {u:+.2f} mV inside the P2 sigmoid, gradual onset (dose sweep)")
        if a in td.ARMS and td.ARMS[a] != d:
            raise RuntimeError(f"arm {a} is already defined differently")
        td.ARMS[a] = d
    td.BLOCK = BLOCK; td.PREFIX = BLOCK; td.OUT = OUT; td.SCRATCH = SCRATCH; td.FIX_DIR = FIX_DIR; td.FIX_SCRATCH = FIX_SCRATCH
    td.SPEC = SPEC; td.SPEC_NOTES = list(SPEC_NOTES); td.pins = pins


configure()


def dose_cases(sched=None, nrefs=None, ics=ICS, arms=ARM_ORDER):
    out = []
    for ic in ics:
        out += td.tdcs_cases(sched, arms=tuple(arms), which=[("plus", ic)], nrefs=nrefs)
    return out


def mem_level():
    """kern.memorystatus_level (0-100); raises when unreadable."""
    v = int(subprocess.run(["sysctl", "-n", "kern.memorystatus_level"], capture_output=True, text=True, timeout=10).stdout.strip())
    if not 0 <= v <= 100:
        raise ValueError(f"memory level {v} out of range")
    return v


def rss_gb(pid):
    """Resident set of a process in decimal GB; None when ps reports no such process."""
    s = subprocess.run(["ps", "-o", "rss=", "-p", str(int(pid))], capture_output=True, text=True, timeout=10).stdout.strip()
    return int(s) * 1024 / 1e9 if s else None


def released_pins():
    return json.load(open(os.path.join(rc.ROOT, RELEASED["manifest"])))["pins"]


# ------------------------------------------------------------------ physical gate and acceptance -------------------------------------
PHYS_ZERO = ("nnegdeliv_total", "nneg_onset", "stage_neg_onset", "stage_neg_retained")
PHYS_MIN = ("dmin_onset", "dmin_retained", "stage_min_onset", "stage_min_retained", "sender_delivered_min")


def physical_gate(npz_path, case, force=False):
    """Problems read from a saved archive: archived dose equal to the case and the arm table, target 25 and no filter, 82 physical nodes,
    zero post-step and RK4-stage negative delivered counts, finite positive delivered minima. force marks node 0 non-physical (fixture
    witness command only)."""
    pr = []; arm = case["filter"]["arm"]
    with np.load(npz_path) as z:
        u = float(z["field_u_mv"][0])
        if arm not in td.ARMS or not (u == float(case["field"]["u_mv"]) == float(td.ARMS[arm]["u_mv"])):
            pr.append(f"dose: archived {u}, case {case['field']['u_mv']}, arm {td.ARMS.get(arm, {}).get('u_mv')}")
        if case["field"]["target"] != td.TARGET or case["filter"]["target"] != td.TARGET or case["filter"]["hp"]:
            pr.append("target or filter differs from the design")
        phys = np.asarray(z["physical_ok"], bool).copy()
        if force:
            phys[0] = False
        if phys.shape != (82,) or not phys.all():
            pr.append(f"{int(phys.sum())} of 82 nodes physical")
        pr += [f"{k} nonzero" for k in PHYS_ZERO if not np.all(np.asarray(z[k]) == 0)]
        pr += [f"{k} not finite and positive" for k in PHYS_MIN if not (np.all(np.isfinite(np.asarray(z[k], float))) and np.all(np.asarray(z[k], float) > 0))]
    return pr


def install_gate(force=False):
    """Record worker processes only: r1_store.retire behind the physical gate, read from the archive just saved by r1_tdcs.record_tdcs."""
    def gated_retire(base, identity, expected_schema, expected_meta, scratch_root=rc.SCRATCH):
        pr = physical_gate(base + ".npz", expected_meta["case"], force=force)
        if pr:
            raise RuntimeError("pre-retirement physical gate failed (scratch kept): " + "; ".join(pr))
        return _rs_retire(base, identity, expected_schema, expected_meta, scratch_root=scratch_root)
    rs.retire = gated_retire


def accept(c, res, out_dir, code, breach):
    """r1_tdcs.verify_record, the physical gate on the archive, and result fields cross-checked against the archive."""
    ok, pr = td.verify_record(c, res, out_dir, code, breach)
    if not ok:
        return ok, pr
    npz = os.path.join(out_dir, "records", c["id"] + ".npz"); pr += physical_gate(npz, c); ng = res.get("negative_delivered_rate_samples") or {}
    with np.load(npz) as z:
        cross = dict(physical_ok_nodes=(res.get("physical_ok_nodes"), int(np.sum(z["physical_ok"]))), negative_total=(ng.get("total"), int(np.sum(z["nnegdeliv_total"]))),
                     negative_onset=(ng.get("onset_phase"), int(np.sum(z["nneg_onset"]))), stage_onset=(ng.get("stage_onset"), int(np.sum(z["stage_neg_onset"]))),
                     stage_retained=(ng.get("stage_retained"), int(np.sum(z["stage_neg_retained"]))), delivered_min=((res.get("delivered_min") or {}).get("min"), float(np.min(z["sender_delivered_min"]))))
    pr += [f"result {k} {a!r} differs from archive {b!r}" for k, (a, b) in cross.items() if a != b]
    return not pr, pr


# ------------------------------------------------------------------ coordinator ------------------------------------------------------
def _popen(cmd, logf):
    return subprocess.Popen(cmd, cwd=sl.HERE, env=dict(os.environ, **THREAD_ENV), stdout=logf, stderr=subprocess.STDOUT)


def _terminate(procs, wait_s):
    for p in procs:
        if p.poll() is None:
            try:
                p.terminate()
            except Exception:
                pass
    t_end = time.time() + wait_s
    for p in procs:
        while p.poll() is None and time.time() < t_end:
            time.sleep(0.2)
        if p.poll() is None:
            try:
                p.kill()
            except Exception:
                pass
            p.wait()


def _call(fn, *a):
    box = {}
    def run():
        try:
            box["value"] = fn(*a)
        except BaseException as e:
            box["error"] = e
    th = threading.Thread(target=run, daemon=True); th.start(); return th, box


def schedule(jobs, ledger, deadline, gate, on_start, on_done, workers=WORKERS, stagger_s=STAGGER_S, mem_start2=MEM_LEVEL_START2, mem_run=MEM_LEVEL_RUN,
             worker_ceiling_gb=RSS_CEILING_GB, sum_ceiling_gb=RSS_SUM_GB, mem_fn=mem_level, rss_fn=rss_gb, poll_s=POLL_S, kill_wait_s=KILL_WAIT_S, popen=_popen, accept_grace_s=ACCEPT_GRACE_S):
    """Single coordinator (module docstring). jobs: dicts with id, cmd, log. gate(job, n_running) -> refusal reason or None;
    on_start(job, n_running, level) writes the start row; on_done(job, code, peak_rss_gb, breach, t_start) -> (ok, problems, ledger_row) runs
    in a helper thread, and an exception, a malformed return or no return within accept_grace_s after the deadline is a failed record."""
    st = dict(stop=None, resource_stop=None, last_start=-1e18, max_conc=0, starts=[], ends=[], deferred_by_memory=0, sum_rss_peak_gb=0.0, mem_level_min=None, samples=0)
    pending = list(jobs); running = {}; finishing = {}; deferring = False
    def read(fn, *a):
        try:
            v = fn(*a); return None if v is None or not np.isfinite(float(v)) else float(v)
        except Exception:
            return None
    def stop(reason, resource=False):
        if st["stop"] is None:
            st["stop"] = reason; ledger.add(kind="submissions_stopped", reason=reason, resource=resource)
        if resource:
            st["resource_stop"] = st["resource_stop"] or reason
            for r in running.values():
                r["breach"] = r.get("breach") or reason
            _terminate([r["proc"] for r in running.values()], kill_wait_s)
    while True:
        if running:
            lvl = read(mem_fn); st["samples"] += 1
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
        for jid, r in list(running.items()):
            code = r["proc"].poll()
            if code is None:
                continue
            try:
                r["logf"].close()
            except Exception:
                pass
            del running[jid]; st["ends"].append((jid, time.time()))
            th, box = _call(on_done, r["job"], code, r["peak"], r.get("breach"), r["t0"]); finishing[jid] = dict(th=th, box=box, code=code, breach=r.get("breach"), peak=r["peak"])
        for jid, f in list(finishing.items()):
            if not f["th"].is_alive():
                v = f["box"].get("value")
                if isinstance(v, tuple) and len(v) == 3 and isinstance(v[2], dict):
                    ok, pr, row = v
                else:
                    ok = False; pr = [f"acceptance raised {f['box'].get('error')!r}" if "error" in f["box"] else f"acceptance returned {v!r}"]
                    row = dict(kind="job_failed", job=jid, exit_code=f["code"], breach=f["breach"], rss_monitor_max_gb=f["peak"], problems=pr)
                ledger.add(**row); del finishing[jid]
                if not ok:
                    stop(f"stopped after {jid}: " + "; ".join(map(str, pr)))
            elif time.time() > deadline + accept_grace_s:
                pr = ["acceptance not completed by the shared deadline"]; ledger.add(kind="job_failed", job=jid, exit_code=f["code"], breach=f["breach"], rss_monitor_max_gb=f["peak"], problems=pr)
                del finishing[jid]; stop(f"stopped after {jid}: {pr[0]}")
        if st["stop"] and pending:
            for j in pending:
                ledger.add(kind="job_skipped", job=j["id"], reason=st["stop"])
            pending = []
        if not pending and not running and not finishing:
            break
        n = len(running)
        if pending and st["stop"] is None and not finishing and n < workers and time.time() - st["last_start"] >= (stagger_s if n else 0.0) \
                and not any(r["proc"].poll() is not None for r in running.values()):
            lvl = read(mem_fn); need = mem_start2 if n else mem_run
            if lvl is None or lvl < need:
                if n == 0:
                    j = pending.pop(0); reason = f"memory level {lvl} unreadable or below {mem_run}: start refused"; ledger.add(kind="job_skipped", job=j["id"], reason=reason); stop(reason); continue
                st["deferred_by_memory"] += (not deferring); deferring = True
            else:
                deferring = False; j = pending[0]; reason = gate(j, n)
                if reason:
                    pending.pop(0); ledger.add(kind="job_skipped", job=j["id"], reason=reason); stop(reason); continue
                if st["stop"] is None and not finishing and time.time() < deadline and not any(r["proc"].poll() is not None for r in running.values()):
                    pending.pop(0); t0 = time.time()
                    logf = None
                    try:
                        on_start(j, n, lvl); logf = open(j["log"], "w"); proc = popen(j["cmd"], logf)
                    except Exception as e:
                        if logf is not None:
                            logf.close()
                        ledger.add(kind="job_failed", job=j["id"], exit_code=None, problems=[f"launch failed: {e!r}"]); stop(f"launch failed for {j['id']}: {e!r}"); continue
                    running[j["id"]] = dict(job=j, proc=proc, logf=logf, t0=t0, peak=0.0)
                    st["last_start"] = t0; st["max_conc"] = max(st["max_conc"], n + 1); st["starts"].append((j["id"], t0, n + 1, lvl)); continue
        time.sleep(poll_s)
    return st


def overlap(st):
    """Pairs of jobs whose [start, end] intervals overlap."""
    t1 = {i: t for i, t in st["ends"]}; iv = [(i, t, t1.get(i, np.inf)) for i, t, _, _ in st["starts"]]
    return [(a[0], b[0]) for k, a in enumerate(iv) for b in iv[k + 1:] if a[1] < b[2] and b[1] < a[2]]


# ------------------------------------------------------------------ checks ------------------------------------------------------------
def deep_diff(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        return [d for k in sorted(set(a) | set(b)) for d in deep_diff(a.get(k), b.get(k), f"{path}.{k}" if path else k)]
    return [] if json.dumps(a, sort_keys=True, default=str) == json.dumps(b, sort_keys=True, default=str) else [path]


ALLOWED_VS_RELEASED = {"id", "variant", "variant_desc", "id_prefix", "block", "release", "spec", "spec_notes", "filter.arm", "field.u_mv"}


def checks_main():
    S = s3.setup(); N = S["net"]["N"]; W = np.asarray(S["net"]["W"], float); csr = S["net"]["csr"]; t = td.TARGET; dt = s3b.DT; T = 1.0; wins = ((0.25, 0.75),); ck = rc.steps(0.5, dt)
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, spec_notes=SPEC_NOTES, checks={}); K_ = rc.K
    # 0. frozen sources: the accepted driver byte-identical to the release, every released pin unchanged, released arms unchanged
    rp_ = released_pins(); cur = pins(); changed = sorted(k for k in rp_ if cur.get(k) != rp_[k])
    out["checks"]["frozen_sources"] = dict(r1_tdcs_sha256=rc.sha(os.path.join(HERE, "r1_tdcs.py")), released_sha256=RELEASED["driver_sha256"], released_pins=len(rp_), changed_pins=changed,
                                           added_pins=sorted(set(cur) - set(rp_)), released_arms_unchanged=bool(all(td.ARMS[a] == v for a, v in _RELEASED_ARMS.items())),
                                           arms_added={a: td.ARMS[a]["u_mv"] for a in ARM_ORDER},
                                           pass_=bool(rc.sha(os.path.join(HERE, "r1_tdcs.py")) == RELEASED["driver_sha256"] and not changed and sorted(set(cur) - set(rp_)) == ["manuscript/code/ping/r1_tdcsdose.py"]
                                                      and all(td.ARMS[a] == v for a, v in _RELEASED_ARMS.items())))
    refs = {ic: td.reference("plus", ic) for ic in ICS}
    P = td.branch_setup(S, dict(refs[1402]["case"], branch="plus"))
    def cfg_(u):
        U = np.zeros(N); U[t] = u; return dict(U=U, tgt=t, hp=False, bo_t=0.0)
    # 1. native bitwise against the accepted PING+ kernels
    nat = td.run_tdcs(P["x0"], np.zeros((1, 0)), P["p"], P["G"], P["m"], dt, T, csr, cfg_(0.0), P["modal"], 0.0, 400.0, 600.0, windows=wins, chunk=ck)
    pb = qn.run_native_beat(P["x0"], qn.q_init_beat(P["x0"], P["m"], "native"), P["p"], P["G"], P["m"], dt, T, csr, "native", P["modal"], 0.0, 400.0, 600.0, windows=wins, chunk=ck)
    pf = fq.run_native_fast(P["x0"], fq.q_init_fast(P["x0"], P["m"], "native"), P["p"], P["G"], P["m"], dt, T, csr, "native", P["modal"], 0.0, 400.0, 600.0, windows=wins, chunk=ck)
    rb = td._cmp_runs(nat, pb); rb["acc_dmin"] = bool(np.array_equal(nat["acc"]["dmin"], pb["acc"]["dmin"])); rb["pass"] = all(v for k, v in rb.items() if k != "pass"); rf = td._cmp_runs(nat, pf)
    out["checks"]["native_bitwise_accepted_kernels"] = dict(plus_vs_r1_q2natc=rb, plus_vs_r1_q2fast=rf, pass_=bool(rb["pass"] and rf["pass"]))
    # 2. shadow: every dose bitwise native before the ramp
    rows = {}
    for a, u in DOSES:
        o = td.run_tdcs(P["x0"], np.zeros((1, 0)), P["p"], P["G"], P["m"], dt, T, csr, cfg_(u), P["modal"], 0.0, 400.0, 600.0, windows=wins, chunk=ck)
        rr = td._cmp_runs(o, nat, mem=("r", "zp", "raw", "c", "y", "x")); rr["field_zero"] = bool(o["u_last"] == 0.0); rr["acc_dmin"] = bool(np.array_equal(o["acc"]["dmin"], nat["acc"]["dmin"]))
        rr["pass"] = all(v for k, v in rr.items() if k != "pass"); rows[a] = rr
    out["checks"]["shadow_bitwise_native"] = dict(rows, pass_=all(r_["pass"] for r_ in rows.values()))
    # 3. field locality, outgoing-column routing, all-stage and post-step rates at fixed states, every dose and representative ramp values
    Xf = nat["final"]; par = P["p"]; mv = np.broadcast_to(np.asarray(P["m"], float), (N,)); Wt = W[:, t]; syn = [(1, 0), (7, 3)]; rows = []; obs = {}
    po = td.stage_prod(Xf, par, P["G"], P["m"], csr); v_t = Xf[t, 0] + Xf[t, 2] + Xf[t, 4]
    for tt in (399.99975, 400.0, 400.000125, 450.0, 500.0, 599.999875, 600.0, 1000.0):
        al = float(_ramp(tt, 400.0, 600.0))
        for a, u0 in DOSES:
            U = np.zeros(N); U[t] = u0; fo = td.stage_once(Xf, np.zeros((1, 0)), par, P["G"], P["m"], csr, U, t, False, 0.0, al)
            dr = nodes.sigmoid(v_t + al * u0, nodes.V0_P2) - nodes.sigmoid(v_t, nodes.V0_P2); exp_ = np.zeros((N, 10))
            for idx, s_ in syn:
                exp_[t, idx] += K_ * nodes.NMM1_a[s_] * nodes.NMM1_A[s_] * nodes.NMM1_C[s_] * dr
            exp_[:, rc.PORT] += K_ * rc.B_GAIN * P["G"] * Wt * dr
            d = fo["KX"] - po["KX"]; chg = np.zeros((N, 10), bool); chg[t, 1] = chg[t, 7] = True; chg[Wt != 0, rc.PORT] = True
            err = float(np.max(np.abs(d - exp_))); scale = float(max(np.max(np.abs(exp_)), 1e-300))
            r_ = dict(t=tt, a=al, arm=a, u_mv=u0, dr=float(dr), max_abs_err=err, rel_err=err / scale if scale > 1e-300 else None, unchanged_bitwise=bool(np.all(fo["KX"][~chg] == po["KX"][~chg])),
                      y_nontarget_bitwise=bool(np.array_equal(np.delete(fo["y"], t), np.delete(po["y"], t))), y_target_err=float(abs((fo["y"][t] - po["y"][t]) - dr)),
                      rate_target=bool(fo["a"][t] == sn._sig(v_t + al * u0, sn._V0P2)), field_value=bool(fo["uf"][t] == al * u0))
            r_["ok"] = bool(((al == 0.0 and np.array_equal(fo["KX"], po["KX"])) or (al > 0 and err <= 1e-9 * scale + 1e-12 * np.max(np.abs(po["KX"])))) and r_["unchanged_bitwise"] and r_["y_nontarget_bitwise"]
                            and r_["y_target_err"] <= 1e-15 + 1e-12 * abs(dr) and r_["rate_target"] and r_["field_value"])
            rows.append(r_)
    for a, u0 in DOSES:
        U = np.zeros(N); U[t] = u0; ob = td.run_tdcs(Xf, np.zeros((1, 0)), par, P["G"], P["m"], dt, 0.001, csr, dict(U=U, tgt=t, hp=False, bo_t=0.0), P["modal"], 999.0, 400.0, 600.0)
        rr_ = np.empty(N); td._rates(ob["final"], U, rr_)
        obs[a] = dict(raw_last_is_polarized=bool(np.array_equal(ob["mem"]["raw"][:, -1], rr_)), init_rate_polarized=bool(ob["filter_init"][t] == sn._sig(v_t + u0, sn._V0P2)), field_last=bool(ob["u_last"] == u0),
                      nontarget_raw_unpolarized=bool(np.array_equal(np.delete(ob["filter_init"], t), np.delete(sn_rates(Xf), t))))
    out["checks"]["field_fixed_state_witness"] = dict(rows=rows, observation=obs, pass_=bool(all(r_["ok"] for r_ in rows) and all(all(v.values()) for v in obs.values())))
    # 4. Kaiti's independent dense field oracle at every dose and onset weight (production SC and a small nonsymmetric matrix)
    sys.path.insert(0, os.path.join(rc.NOTES, "2026-11-27_kaiti_tdcs_plan")); import field_reference as fr
    rng = np.random.default_rng(486); Ns = 5; Wsm = rng.uniform(0.1, 1.0, (Ns, Ns)) * (rng.uniform(size=(Ns, Ns)) < 0.8); np.fill_diagonal(Wsm, 0.0); Wsm[1, 2] = 0.0; Wsm[2, 1] = 0.7; csr_s = rc.csr(Wsm); ts_ = 2
    sel = [3, 10, 25, 40, 70]; xi_s = np.random.default_rng(27).normal(size=Ns) * 3.0; orows = []
    for lab, Xo, po_, mo_, Wo, csro, to_, xo in (("small_nonsymmetric", Xf[sel], par[sel], mv[sel], Wsm, csr_s, ts_, xi_s), ("production_sc", Xf, par, mv, W, csr, t, np.zeros(N))):
        No = Xo.shape[0]
        for al in (0.0, 0.43, 1.0):
            for a, u0 in DOSES:
                Uo = np.zeros(No); Uo[to_] = u0; mine = td.stage_once(Xo, np.zeros((1, 0)), po_ + xo, P["G"], mo_, csro, Uo, to_, False, 0.0, al)
                ref = fr.reference_field(Xo, po_, Wo, P["G"], mo_, target=to_, acceleration=rc.K, field_mv=al * u0, highpass=False, onset=al, q_target=None, baseline_rate=None, pole_rad_s=float(fq.WC), noise_rate=xo)
                e_rhs = float(np.max(np.abs(mine["KX"] - ref["rhs"])) / np.max(np.abs(ref["rhs"]))); e_y = float(np.max(np.abs(mine["y"] - ref["delivered"]))); e_r = float(np.max(np.abs(mine["a"] - ref["rate"])))
                orows.append(dict(matrix=lab, arm=a, a=al, rhs_rel=e_rhs, delivered_abs=e_y, rate_abs=e_r, ok=bool(e_rhs < 1e-12 and e_y < 1e-14 and e_r < 1e-14)))
    out["checks"]["independent_reference"] = dict(source="notes/2026-11-27_kaiti_tdcs_plan/field_reference.py", source_sha256=rc.sha(os.path.join(rc.NOTES, "2026-11-27_kaiti_tdcs_plan", "field_reference.py")),
                                                  rows=orows, max_rhs_rel=max(r_["rhs_rel"] for r_ in orows), pass_=bool(all(r_["ok"] for r_ in orows)))
    # 5. segmentation across the ramp midpoint, every dose: one 1-s run equals two 0.5-s segments
    seg = {}; ck2 = rc.steps(0.25, dt)
    for a, u0 in DOSES:
        cf_ = cfg_(u0); a1 = td.run_tdcs(P["x0"], np.zeros((1, 0)), P["p"], P["G"], P["m"], dt, 1.0, csr, cf_, P["modal"], 450.0, 400.0, 600.0, chunk=ck2)
        s1 = td.run_tdcs(P["x0"], np.zeros((1, 0)), P["p"], P["G"], P["m"], dt, 0.5, csr, cf_, P["modal"], 450.0, 400.0, 600.0, chunk=ck2)
        s2 = td.run_tdcs(s1["final"], s1["Q_final"], P["p"], P["G"], P["m"], dt, 0.5, csr, cf_, P["modal"], 450.5, 400.0, 600.0, fx_state=s1["fx_final"], fst=s1["filter_final"], fc=s1["fc_final"], chunk=ck2)
        e = dict(final=bool(np.array_equal(a1["final"], s2["final"])), fst=bool(np.array_equal(a1["filter_final"], s2["filter_final"])), fc=bool(np.array_equal(a1["fc_final"], s2["fc_final"])),
                 u_last=bool(a1["u_last"] == s2["u_last"]),
                 **{f"mem_{k}": bool(np.array_equal(a1["mem"][k], np.concatenate([s1["mem"][k], s2["mem"][k]], 1))) for k in ("r", "zp", "raw", "c", "y", "x")})
        e["pass"] = all(e.values()); seg[a] = e
    out["checks"]["segmentation_mid_ramp"] = dict(seg, pass_=all(e["pass"] for e in seg.values()))
    # 6. cases: twelve, declared keys only against the native, only dose and identity against the released case of the same IC
    cases = dose_cases(); ids = [c["id"] for c in cases]; probs = {c["id"]: td.case_problems(c, refs[c["ic"]]["case"]) for c in cases}
    rel = {ic: json.load(open(os.path.join(rc.NOTES, "2026-11-27_klaus_tdcs", "cases", f"s3b_tdcspol010_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.json"))) for ic in ICS}
    vs_rel = {c["id"]: sorted(set(deep_diff(c, dict(rel[c["ic"]], release=None))) - ALLOWED_VS_RELEASED) for c in cases}
    used = []; own = tuple(os.path.abspath(p_) for p_ in (OUT, FIX_DIR, FIX_SCRATCH, SCRATCH))
    for root in (rc.NOTES, rc.SCRATCH):
        for dp, dn, fn in os.walk(root):
            if not os.path.abspath(dp).startswith(own):
                used += [os.path.relpath(os.path.join(dp, f), rc.ROOT) for f in fn if any(i in f for i in ids)]
    order = [(c["ic"], c["filter"]["arm"], c["field"]["u_mv"]) for c in cases]; want = [(ic, a, u) for ic in ICS for a, u in DOSES]
    nref_ok = all(c["native_reference"]["npz_sha256"] == refs[c["ic"]]["npz_sha256"] == rel[c["ic"]]["native_reference"]["npz_sha256"] and c["native_reference"]["archive"] == rel[c["ic"]]["native_reference"]["archive"] for c in cases)
    out["checks"]["cases"] = dict(ids=ids, order=order, problems_vs_native=probs, beyond_dose_identity_vs_released=vs_rel, unused_elsewhere=used, native_references_match_release=nref_ok,
                                  pass_=bool(len(cases) == 12 and order == want and len(set(ids)) == 12 and all(not v for v in probs.values()) and all(not v for v in vs_rel.values()) and not used and nref_ok
                                             and all(not c["filter"]["hp"] and c["field"]["target"] == t and c["block"] == f"fit_{BLOCK}" for c in cases)))
    # 7. plumbing of every queued case through the worker setup: verified initial state/chart/input, dose vector, matched native reference,
    #    and the plateau field after a short integration from the native initial state at t = 1000 s
    plumb = {}
    for c in cases:
        Bs = td.branch_setup(S, c); cfg = td.intervention(c, Bs["m"], N); mu, info = td.reference_mu(c)
        o = td.run_tdcs(Bs["x0"], np.zeros((1, 0)), Bs["p"], Bs["G"], Bs["m"], dt, 0.002, csr, cfg, Bs["modal"], 1000.0, c["onset"]["shadow_end"], c["onset"]["ramp_end"])
        plumb[c["id"]] = dict(u_target=float(cfg["U"][t]), others_zero=bool(np.count_nonzero(cfg["U"]) == 1), u_last=float(o["u_last"]), native=info["id"], mu_assessed=int(np.isfinite(mu).sum()),
                              ok=bool(cfg["U"][t] == U_OF[c["filter"]["arm"]] and np.count_nonzero(cfg["U"]) == 1 and o["u_last"] == U_OF[c["filter"]["arm"]] and info["id"] == refs[c["ic"]]["id"]))
    out["checks"]["queued_dose_plumbing"] = dict(rows=plumb, pass_=all(v["ok"] for v in plumb.values()))
    out["pins"] = pins(); out["spec_pins"] = td.spec_pins(); out["driver_sha256"] = rc.sha(os.path.abspath(__file__)); out["free_gb"] = s3b.free_gb()
    out["other_workers"] = td.other_workers(); out["memory_level"] = mem_level()
    out["pass_all"] = bool(all(v.get("pass_", v.get("pass", False)) for v in out["checks"].values()))
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(os.path.join(OUT, "checks.json"), "w"), indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    print(json.dumps({k: v.get("pass_", v.get("pass")) for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"]); return out


def sn_rates(X):
    r = np.empty(X.shape[0]); td._rates(X, np.zeros(X.shape[0]), r); return r



# ------------------------------------------------------------------ fixture -------------------------------------------------------------
def fixture_main():
    """Compressed full-worker records outside the project (shadow 40 s, ramp 40-60 s, 300 s, windows [100, 200), [200, 300)), per IC: the
    production native worker (r1_q2natc.record_beat) and this worker's native (own normalization), then neg050 and pol100 referenced to
    that native. Each phase runs through the production coordinator with two workers (20-s stagger, second-start memory gate open for these
    small records, every runtime guard at its production value); pol100 at IC 1402 is then repeated alone and compared bitwise with its
    concurrent record; finally neg010 at IC 1402 runs with the physical gate forced to fail (record_fixture_forced), which must keep its
    scratch and archive and be refused by the runner."""
    workers = td.other_workers()
    if workers:
        raise RuntimeError(f"other simulation workers are running: {workers}")
    if glob.glob(os.path.join(FIX_SCRATCH, "*")):
        raise RuntimeError(f"fixture scratch is not empty (a failed record keeps its scratch for diagnosis): {FIX_SCRATCH}")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for d in (FIX_DIR, FORCED_SCRATCH):                                         # earlier attempts are preserved, never read
        if os.path.isdir(d) and os.listdir(d):
            os.rename(d, d + "_attempt" + stamp)
    os.makedirs(os.path.join(FIX_DIR, "cases"), exist_ok=True); S = s3.setup(); pins_ = pins(); rows = []; led = rs.Ledger(os.path.join(FIX_DIR, "ledger.json")); phases = []
    def job(c, cmd, d=FIX_DIR):
        os.makedirs(os.path.join(d, "cases"), exist_ok=True); cp = os.path.join(d, "cases", c["id"] + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str)
        return dict(id=c["id"], case=c, cp=cp, dir=d, cmd=[sys.executable, os.path.abspath(__file__)] + cmd + [cp, d], log=os.path.join(d, c["id"] + ".out"), kind=cmd[0])
    def on_start(j, n, lvl):
        led.add(kind="job_start", job=j["id"], dir=os.path.relpath(j["dir"], FIX_DIR), concurrent=n + 1, memory_level=lvl)
    def on_done(j, code, rss, breach, t0):
        rp = os.path.join(j["dir"], "results", j["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"exit {code}")
        row = dict(id=j["id"], arm=j["case"].get("filter", {}).get("arm", "native"), ic=j["case"].get("ic"), cmd=j["kind"], dir=os.path.relpath(j["dir"], FIX_DIR), exit_code=code, breach=breach,
                   rss_monitor_max_gb=rss, monitor_wall_s=time.time() - t0, **{k: res.get(k) for k in ("status", "error", "witnesses", "retention", "timings_s", "wall_s", "physical_ok_nodes",
                                                                                                       "negative_delivered_rate_samples", "delivered_min", "fixed_normalization", "npz_sha256", "scratch_kept")})
        row["scratch_left"] = sorted(glob.glob(os.path.join(FIX_SCRATCH, j["id"] + "_*"))); ok = bool(res.get("status") == "ok" and code == 0 and breach is None and not row["scratch_left"])
        if j["kind"] != "prod_fixture":
            ok2, pr2 = accept(j["case"], res, j["dir"], code, breach); row["acceptance"] = dict(ok=ok2, problems=pr2); ok = ok and ok2
        if not ok:
            row["traceback"] = (res.get("traceback") or "")[-3000:]
        rows.append(row); return ok, ([] if ok else [f"{j['id']} refused"]), dict(kind="job_done" if ok else "job_failed", job=j["id"], dir=row["dir"], exit_code=code, rss_monitor_max_gb=rss, breach=breach)
    def run_phase(name, jobs, workers=WORKERS):
        st = schedule(jobs, led, time.time() + 3600.0, lambda j, n: None, on_start, on_done, workers=workers, stagger_s=20.0, mem_start2=0)
        phases.append(dict(phase=name, jobs=[j["id"] for j in jobs], workers=workers, max_concurrent=st["max_conc"], overlaps=overlap(st), stop=st["stop"], resource_stop=st["resource_stop"],
                           sum_rss_peak_gb=st["sum_rss_peak_gb"], memory_level_min=st["mem_level_min"], samples=st["samples"])); return st["stop"] is None
    ok = True; nat = {}; arms = {}; wit = {}; forced = None
    jobs = []
    for ic in ICS:
        pc = dict(td.prod_fixture_case("plus", ic, S), release="fixture"); nc_ = dose_cases(td.FIX_SCHED, nrefs={("plus", ic): dict(self=True, rule="fixture: own normalization (cn witness)")}, ics=(ic,), arms=("native",))[0]
        nc_["release"] = "fixture"; nat[ic] = (pc, nc_); jobs += [job(pc, ["prod_fixture"]), job(nc_, ["record_fixture"])]
    ok = run_phase("natives", jobs)
    nrefs = {}
    if ok:
        jobs = []
        for ic in ICS:
            na = os.path.join(FIX_DIR, "records", nat[ic][1]["id"] + ".npz"); nsha = rc.sha(na)
            nrefs[ic] = {("plus", ic): dict(id=nat[ic][1]["id"], archive=os.path.relpath(na, rc.ROOT), npz_sha256=nsha, branch="plus", realization=ic, self=False, rule="fixture: the fixture native of this worker")}
            for a in FIX_ARMS:
                c = dose_cases(td.FIX_SCHED, nrefs=nrefs[ic], ics=(ic,), arms=(a,))[0]; c["release"] = "fixture"; arms[(ic, a)] = c; jobs.append(job(c, ["record_fixture"]))
        ok = run_phase("extreme doses", jobs)
    if ok:
        ok = run_phase("serial repeat", [job(arms[(1402, "pol100")], ["record_fixture"], os.path.join(FIX_DIR, "serial"))], workers=1)
    if ok:
        ic, a = FORCED; c = dose_cases(td.FIX_SCHED, nrefs=nrefs[ic], ics=(ic,), arms=(a,))[0]; c["release"] = "fixture"; fd = os.path.join(FIX_DIR, "forced")
        run_phase("forced physical-gate failure", [job(c, ["record_fixture_forced"], fd)], workers=1)
        res = json.load(open(os.path.join(fd, "results", c["id"] + ".json"))); base = os.path.join(fd, "records", c["id"]); kept = sorted(glob.glob(os.path.join(FORCED_SCRATCH, c["id"] + "_*")))
        lrow = [r for r in led.rows if r.get("job") == c["id"] and r.get("kind") in ("job_done", "job_failed")]
        forced = dict(id=c["id"], status=res.get("status"), error=res.get("error"), scratch_kept_listed=res.get("scratch_kept"), scratch_kept_on_disk=kept, archive_kept=os.path.exists(base + ".npz"),
                      retention_file=os.path.exists(base + "_retention.json"), runner_row=(lrow[-1]["kind"] if lrow else None), stop=phases[-1]["stop"],
                      gate_alone=physical_gate(base + ".npz", c) if os.path.exists(base + ".npz") else None)
        forced["pass_"] = bool(res.get("status") == "failed" and "pre-retirement physical gate failed" in str(res.get("error")) and "81 of 82 nodes physical" in str(res.get("error"))
                               and kept and set(res.get("scratch_kept") or []) <= set(kept) and forced["archive_kept"] and not forced["retention_file"]
                               and forced["runner_row"] == "job_failed" and forced["stop"] and forced["gate_alone"] == [])
    if ok:
        for ic in ICS:
            pa = os.path.join(FIX_DIR, "records", nat[ic][0]["id"] + ".npz"); na = os.path.join(FIX_DIR, "records", nat[ic][1]["id"] + ".npz"); Zn = np.load(na); w_ = dict(native_equivalence=td.compare_archives(pa, na))
            for a in FIX_ARMS:
                Z = np.load(os.path.join(FIX_DIR, "records", arms[(ic, a)]["id"] + ".npz")); u = U_OF[a]
                w_[a] = dict(field_end_mv=float(Z["onset_u"][-1]), field_end_ok=bool(Z["onset_u"][-1] == u), target_mean_rate=Z["rate_window"][:, td.TARGET, 0].tolist(), native_mean_rate=Zn["rate_window"][:, td.TARGET, 0].tolist(),
                             field_changes_target_rate=bool(np.all(Z["rate_window"][:, td.TARGET, 0] != Zn["rate_window"][:, td.TARGET, 0])),
                             mean_rate_shift_sign_matches_offset=bool(np.all(np.sign(Z["rate_window"][:, td.TARGET, 0] - Zn["rate_window"][:, td.TARGET, 0]) == np.sign(u))),
                             target_rate_rms=Z["rate_window"][:, td.TARGET, 1].tolist(), native_rate_rms=Zn["rate_window"][:, td.TARGET, 1].tolist(),
                             cn_mu_equals_native_bold_mu=bool(np.array_equal(Z["cn_mu"][Zn["bold_status"] == 0], Zn["bold_mu"][Zn["bold_status"] == 0])),
                             regime=dict(car_f=Z["car_f"][:, td.TARGET].tolist(), car_f_status=Z["car_f_status"][:, td.TARGET].tolist(), car_low=Z["car_low"][:, td.TARGET].tolist(), car_rel=Z["car_rel"][:, td.TARGET].tolist(),
                                         ridge_f=Z["ridge_f"][:, td.TARGET].tolist(), ridge_p=Z["ridge_p"][:, td.TARGET].tolist(), native_car_f=Zn["car_f"][:, td.TARGET].tolist(), native_ridge_p=Zn["ridge_p"][:, td.TARGET].tolist(),
                                         gamma_power_rate=Z["tgt_spec"][:, 0, 5].tolist(), native_gamma_power_rate=Zn["tgt_spec"][:, 0, 5].tolist(),
                                         crossing_carrier_status=Z["carrier_status"][:, td.TARGET].tolist(), native_crossing_carrier_status=Zn["carrier_status"][:, td.TARGET].tolist(),
                                         note="diagnostic, not gating: a finite physical regime change is an outcome, not an implementation failure"))
            w_["pass_"] = bool(w_["native_equivalence"]["pass_"] and all(w_[a]["field_end_ok"] and w_[a]["field_changes_target_rate"] and w_[a]["cn_mu_equals_native_bold_mu"] for a in FIX_ARMS)); wit[str(ic)] = w_
        c = arms[(1402, "pol100")]; wit["serial_vs_concurrent"] = td.compare_archives(os.path.join(FIX_DIR, "records", c["id"] + ".npz"), os.path.join(FIX_DIR, "serial", "records", c["id"] + ".npz"), skip_prefix=())
    good = [r_ for r_ in rows if r_["dir"] != "forced"]; conc = bool(len(phases) >= 2 and all(p_["max_concurrent"] == 2 and p_["overlaps"] for p_ in phases[:2]))
    svc = wit.get("serial_vs_concurrent") or {}
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, schedule=td.FIX_SCHED, fixture_dir=os.path.relpath(FIX_DIR, rc.ROOT), note="compressed implementation fixture outside the project, not a result",
               pins=pins_, driver_sha256=rc.sha(os.path.abspath(__file__)), rows=rows, phases=phases, witnesses=wit, forced_physical_gate_failure=forced, other_workers_at_start=workers,
               acceptance="nine records: status ok, exit 0, no breach, no scratch left, and for this worker's records the archive-based acceptance; per-IC witnesses; two concurrent workers overlapped in both "
                          "parallel phases; the repeated single-worker record equals the concurrent one in every archived array; the forced physical-gate failure kept its scratch and archive, wrote no "
                          "retention log and was refused by the runner, while the same gate unforced passes on that archive",
               pass_all=bool(ok and len(good) == 9 and all(r_.get("status") == "ok" and r_["exit_code"] == 0 and r_["breach"] is None and not r_["scratch_left"] for r_ in good) and conc
                             and all(wit.get(str(ic), {}).get("pass_") for ic in ICS) and svc.get("pass_") and svc.get("same", 0) > 0 and not svc.get("shape_differs") and not svc.get("only_production")
                             and not svc.get("only_tdcs") and forced and forced["pass_"]))
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(os.path.join(OUT, "fixture.json"), "w"), indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    for r_ in rows:
        print(r_.get("ic"), r_["arm"], r_["cmd"], r_["dir"], r_.get("status"), "wall", round(r_.get("wall_s") or 0), "rss", round(r_["rss_monitor_max_gb"], 2), r_.get("acceptance"))
    print(json.dumps(phases, default=str)); print(json.dumps(forced, default=str)); print("pass_all", out["pass_all"]); return out


# ------------------------------------------------------------------ plan, launch gates, witnesses, run --------------------------------
RUNTIME = dict(workers=WORKERS, stagger_s=STAGGER_S, memory_level_second_start=MEM_LEVEL_START2, memory_level_runtime=MEM_LEVEL_RUN, rss_ceiling_gb=RSS_CEILING_GB,
               rss_sum_ceiling_gb=RSS_SUM_GB, poll_s=POLL_S, kill_wait_s=KILL_WAIT_S, accept_grace_s=ACCEPT_GRACE_S, min_free_gb=MIN_FREE_GB, margin_gb=MARGIN_GB, block_ceiling_s=BLOCK_CEILING_S)


def plan_main():
    cases = dose_cases(); qp = os.path.join(OUT, "queue.json")
    if os.path.exists(qp) and json.load(open(qp))["queue"] != json.loads(json.dumps(cases, default=str)):
        raise RuntimeError("existing queue differs from the rebuilt cases")
    json.dump(dict(queue=cases), open(qp, "w"), indent=1, default=str)
    rel_rows = [r for r in json.load(open(os.path.join(rc.NOTES, "2026-11-27_klaus_tdcs", "ledger.json")))["rows"] if r.get("kind") == "job_done" and "_ell0.45_" in r["job"]]
    man = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, spec_notes=SPEC_NOTES, spec_pins=td.spec_pins(), block=f"fit_{BLOCK}", driver="manuscript/code/ping/r1_tdcsdose.py",
               driver_sha256=rc.sha(os.path.abspath(__file__)), accepted_driver="manuscript/code/ping/r1_tdcs.py", accepted_driver_sha256=RELEASED["driver_sha256"], accepted_release=RELEASED["release"],
               pins=pins(), report_pins=report_pins(), review_pins={f: rc.sha(os.path.join(rc.ROOT, f)) for f in REVIEWS}, queue_sha256=rc.sha(qp), ids=[c["id"] for c in cases],
               declared=[dict(id=c["id"], branch=c["branch"], realization=c["ic"], arm=c["filter"]["arm"], u_mv=c["field"]["u_mv"], hp=c["filter"]["hp"]) for c in cases],
               native_references={c["id"]: c["native_reference"] for c in cases}, released_plus_costs=[dict(job=r["job"], wall_s=r["wall_s"], rss_monitor_max_gb=r["rss_monitor_max_gb"]) for r in rel_rows],
               estimate=dict(record_s=EST_RECORD_S, block_ceiling_s=BLOCK_CEILING_S, basis=EST_BASIS), runtime=dict(RUNTIME, configure=__doc__.split("\n\n")[1]),
               gates=dict(release="Kaiti's technical pin: run <release> <queue-sha256> requires the given hash to equal this manifest's queue_sha256",
                          provenance="accepted driver byte-identical to bc0c9ba; current worker pins, report pins, driver and queue equal this manifest; checks.json and fixture.json pass on these pins",
                          workers=f"at most {WORKERS} concurrent workers (K's decision) under one coordinator; a second start needs kern.memorystatus_level >= {MEM_LEVEL_START2} and {STAGGER_S:.0f} s since the previous start; "
                                  f"any start needs a readable level >= {MEM_LEVEL_RUN}; no other simulation worker at launch",
                          resources=f"sampled every {POLL_S:.0f} s: worker RSS <= {RSS_CEILING_GB} GB, combined worker RSS <= {RSS_SUM_GB} GB, memory level >= {MEM_LEVEL_RUN}; a breach, an unreadable live-worker RSS or memory level, "
                                    "or the deadline terminates every active worker (scratch kept) and stops the block",
                          disk=f"free disk >= max({MIN_FREE_GB} GB, measured scratch + {MARGIN_GB} GB) per running record before each start",
                          time=f"shared ceiling {BLOCK_CEILING_S:.0f} s; a record is not started when {EST_RECORD_S:.0f} s exceeds the remaining time",
                          retirement="in the worker, scratch is retired only after the archive passes the physical gate (dose, target, 82 physical nodes, zero negative delivered counts, finite positive minima)",
                          acceptance="r1_tdcs.verify_record plus the physical gate on the archive and result fields cross-checked against it",
                          failure="a failed record (exit, acceptance, exception, malformed result) stops new submissions while healthy running records complete under the guards; resource, monitor and deadline stops terminate active workers",
                          power="caffeinate -i for the launch"),
               launch="cd manuscript/code/ping && caffeinate -i ../.venv/bin/python r1_tdcsdose.py run <release-commit> <queue-sha256>")
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), indent=1, default=float)
    for c in cases:
        print(c["id"], c["filter"]["arm"], c["field"]["u_mv"])
    print("queue_sha256", man["queue_sha256"]); return man


def launch_problems(man, qp, pins_now=None, report_now=None, accepted_sha=None):
    pins_now = pins() if pins_now is None else pins_now; report_now = report_pins() if report_now is None else report_now
    bad = [f"pin changed: {k}" for k in man["pins"] if pins_now.get(k) != man["pins"][k]] + [f"unpinned source: {k}" for k in pins_now if k not in man["pins"]]
    bad += [f"report pin changed: {k}" for k in man["report_pins"] if report_now.get(k) != man["report_pins"][k]]
    if (accepted_sha or rc.sha(os.path.join(HERE, "r1_tdcs.py"))) != RELEASED["driver_sha256"]:
        bad.append("accepted driver r1_tdcs.py differs from release bc0c9ba")
    if man["driver_sha256"] != rc.sha(os.path.abspath(__file__)):
        bad.append("driver differs from the manifest")
    if man["queue_sha256"] != rc.sha(qp):
        bad.append("queue file differs from the manifest")
    if json.load(open(qp))["queue"] != json.loads(json.dumps(dose_cases(), default=str)):
        bad.append("queue differs from the rebuilt cases")
    if man.get("runtime", {}).get("workers") != WORKERS or any(man["runtime"].get(k) != v for k, v in RUNTIME.items()):
        bad.append("runtime configuration differs from the manifest")
    for nm in ("checks", "fixture"):
        pth = os.path.join(OUT, nm + ".json")
        if not os.path.exists(pth):
            bad.append(f"{nm}.json missing"); continue
        d = json.load(open(pth))
        if not d.get("pass_all"):
            bad.append(f"{nm} did not pass")
        if d.get("pins") != man["pins"]:
            bad.append(f"{nm} ran on sources that differ from the manifest pins")
    return bad


def _dummy(jid, secs, code=0):
    return dict(id=jid, cmd=[sys.executable, "-c", f"import time, sys; time.sleep({secs}); sys.exit({code})"], log=os.devnull)


def _run_dummy(jobs, gate=None, on_done=None, deadline_s=60.0, **kw):
    """The production coordinator on dummy processes; RSS and memory readings are injected through rss_fn and mem_fn."""
    L = rs.Ledger(None); kw.setdefault("mem_fn", lambda: 90); kw.setdefault("rss_fn", lambda pid: 0.1)
    def on_start(j, n, lvl):
        L.add(kind="job_start", job=j["id"], concurrent=n + 1, level=lvl)
    def od(j, code, rss, breach, t0):
        ok = code == 0 and breach is None; return ok, ([] if ok else [f"exit {code}, breach {breach}"]), dict(kind="job_done" if ok else "job_failed", job=j["id"], code=code, breach=breach)
    t0 = time.time(); st = schedule(jobs, L, time.time() + deadline_s, gate or (lambda j, n: None), on_start, on_done or od, poll_s=0.2, kill_wait_s=5.0, **kw)
    return st, L.rows, time.time() - t0


def _kinds(rows):
    return {r["job"]: r["kind"] for r in rows if r.get("job") and r["kind"] in ("job_done", "job_failed", "job_skipped")}


def _started_after_stop(rows):
    k = next((i for i, r in enumerate(rows) if r["kind"] == "submissions_stopped"), None)
    return k is not None and any(r["kind"] == "job_start" for r in rows[k + 1:])


def scheduler_witnesses():
    out = {}
    st, rows, _ = _run_dummy([_dummy(f"d{k}", 3) for k in range(4)], stagger_s=1.0)
    gaps = np.diff([s_[1] for s_ in st["starts"]]).tolist()
    out["concurrency_and_stagger"] = dict(max_concurrent=st["max_conc"], start_gaps_s=gaps, overlaps=len(overlap(st)), pass_=bool(st["max_conc"] == 2 and min(gaps) >= 0.99 and overlap(st) and list(_kinds(rows).values()).count("job_done") == 4))
    st, rows, _ = _run_dummy([_dummy(f"m{k}", 1) for k in range(3)], stagger_s=0.5, mem_fn=lambda: 30)
    out["second_start_memory_gate"] = dict(max_concurrent=st["max_conc"], deferred=st["deferred_by_memory"], pass_=bool(st["max_conc"] == 1 and not overlap(st) and st["deferred_by_memory"] > 0 and list(_kinds(rows).values()).count("job_done") == 3))
    def unreadable():
        raise OSError("sysctl failed")
    for name, fn in (("no_worker_low_memory_refused", lambda: 10), ("no_worker_unreadable_memory_refused", unreadable)):
        st, rows, _ = _run_dummy([_dummy("a", 1), _dummy("b", 1)], mem_fn=fn)
        out[name] = dict(stop=st["stop"], kinds=_kinds(rows), pass_=bool(st["stop"] and "start refused" in st["stop"] and not any(r["kind"] == "job_start" for r in rows) and set(_kinds(rows).values()) == {"job_skipped"}))
    calls = dict(n=0)
    def dropping():
        calls["n"] += 1; return 50 if calls["n"] <= 3 else 10
    st, rows, el = _run_dummy([_dummy("r", 30), _dummy("s", 1)], mem_fn=dropping, stagger_s=60.0)
    out["runtime_memory_guard"] = dict(stop=st["stop"], resource=st["resource_stop"], kinds=_kinds(rows), elapsed_s=el, pass_=bool(st["resource_stop"] and "below 15" in st["resource_stop"] and _kinds(rows).get("r") == "job_failed" and _kinds(rows).get("s") == "job_skipped" and el < 20))
    calls["n"] = 0
    def failing():
        calls["n"] += 1
        if calls["n"] > 3:
            raise OSError("sysctl failed")
        return 50
    st, rows, el = _run_dummy([_dummy("r", 30)], mem_fn=failing)
    out["runtime_memory_unreadable"] = dict(stop=st["stop"], kinds=_kinds(rows), elapsed_s=el, pass_=bool(st["resource_stop"] and "memory level unreadable" in st["resource_stop"] and _kinds(rows).get("r") == "job_failed" and el < 20))
    st, rows, el = _run_dummy([_dummy("r", 30)], rss_fn=lambda pid: None)
    out["live_rss_unreadable"] = dict(stop=st["stop"], kinds=_kinds(rows), elapsed_s=el, pass_=bool(st["resource_stop"] and "RSS of live worker r unreadable" in st["resource_stop"] and _kinds(rows).get("r") == "job_failed" and el < 20))
    st, rows, el = _run_dummy([_dummy("r", 30)], rss_fn=lambda pid: 50.0)
    out["worker_rss_ceiling"] = dict(stop=st["stop"], kinds=_kinds(rows), elapsed_s=el, pass_=bool(st["resource_stop"] and "worker ceiling" in st["resource_stop"] and _kinds(rows).get("r") == "job_failed" and el < 20))
    st, rows, el = _run_dummy([_dummy("p", 30), _dummy("q", 30)], rss_fn=lambda pid: 40.0, stagger_s=0.2)
    out["combined_rss_ceiling"] = dict(stop=st["stop"], kinds=_kinds(rows), max_concurrent=st["max_conc"], sum_peak=st["sum_rss_peak_gb"], elapsed_s=el,
                                       pass_=bool(st["resource_stop"] and "combined worker RSS" in st["resource_stop"] and st["max_conc"] == 2 and _kinds(rows) == {"p": "job_failed", "q": "job_failed"} and el < 20))
    st, rows, el = _run_dummy([_dummy("s0", 4), _dummy("s1", 1, code=1), _dummy("s2", 1), _dummy("s3", 1)], stagger_s=0.5)
    out["normal_failure_running_completes"] = dict(kinds=_kinds(rows), stop=st["stop"], resource=st["resource_stop"],
                                                   pass_=bool(_kinds(rows) == {"s0": "job_done", "s1": "job_failed", "s2": "job_skipped", "s3": "job_skipped"} and st["stop"] and not st["resource_stop"] and not _started_after_stop(rows)))
    def slow_gate(j, n):
        if j["id"] == "B":
            time.sleep(2.5)
        return None
    st, rows, _ = _run_dummy([_dummy("A", 1, code=1), _dummy("B", 1)], gate=slow_gate, stagger_s=0.2)
    out["stop_gate_race"] = dict(kinds=_kinds(rows), starts=[r["job"] for r in rows if r["kind"] == "job_start"], pass_=bool(_kinds(rows) == {"A": "job_failed", "B": "job_skipped"} and [r["job"] for r in rows if r["kind"] == "job_start"] == ["A"] and not _started_after_stop(rows)))
    def raising(j, code, rss, breach, t0):
        if j["id"] == "X":
            raise ValueError("malformed result")
        return True, [], dict(kind="job_done", job=j["id"])
    st, rows, el = _run_dummy([_dummy("X", 0.5), _dummy("Y", 0.5)], on_done=raising, stagger_s=10.0)
    out["acceptance_exception"] = dict(kinds=_kinds(rows), stop=st["stop"], elapsed_s=el, pass_=bool(_kinds(rows) == {"X": "job_failed", "Y": "job_skipped"} and "malformed result" in str(st["stop"]) and el < 10))
    st, rows, el = _run_dummy([_dummy("X", 0.5)], on_done=lambda *a: "not a tuple")
    out["acceptance_malformed_return"] = dict(kinds=_kinds(rows), stop=st["stop"], pass_=bool(_kinds(rows) == {"X": "job_failed"} and "acceptance returned" in str(st["stop"])))
    st, rows, el = _run_dummy([_dummy("p", 30), _dummy("q", 30)], deadline_s=3.0, stagger_s=0.2)
    dl = [r for r in rows if r["kind"] == "job_failed"]
    out["deadline_active_workers"] = dict(kinds=_kinds(rows), stop=st["stop"], elapsed_s=el, rows=dl, pass_=bool(_kinds(rows) == {"p": "job_failed", "q": "job_failed"} and st["resource_stop"] == "shared deadline reached"
                                                                                                and all(r.get("breach") == "shared deadline reached" for r in dl) and el < 15))
    st, rows, el = _run_dummy([_dummy("h", 0.5)], on_done=lambda *a: time.sleep(30), deadline_s=3.0, accept_grace_s=1.0)
    out["acceptance_hang_deadline"] = dict(kinds=_kinds(rows), stop=st["stop"], elapsed_s=el, pass_=bool(_kinds(rows) == {"h": "job_failed"} and "acceptance not completed" in str(st["stop"]) and el < 8))
    st, rows, _ = _run_dummy([dict(id="z", cmd=["/nonexistent/simulation/worker"], log=os.devnull), _dummy("y", 1)])
    out["launch_failure"] = dict(kinds=_kinds(rows), stop=st["stop"], pass_=bool(_kinds(rows) == {"z": "job_failed", "y": "job_skipped"} and "launch failed" in str(st["stop"])))
    st, rows, _ = _run_dummy([_dummy("g0", 1), _dummy("g1", 1)], gate=lambda j, n: "deadline" if j["id"] == "g1" else None, stagger_s=0.2)
    out["gate_refusal"] = dict(kinds=_kinds(rows), stop=st["stop"], pass_=bool(st["stop"] == "deadline" and _kinds(rows) == {"g0": "job_done", "g1": "job_skipped"}))
    return out


def witness_main():
    """Refusal witnesses on saved data and the coordinator witnesses on dummy processes (no trajectory)."""
    man = json.load(open(os.path.join(OUT, "manifest.json"))); qp = os.path.join(OUT, "queue.json"); pn = pins(); rpn = report_pins(); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    clean = launch_problems(man, qp, pn, rpn); out["launch_state"] = dict(problems=clean, pass_=not clean)
    t_ = copy.deepcopy(man); k0 = "manuscript/code/ping/r1_q2natc.py"; t_["pins"][k0] = "0" * 64; b_ = launch_problems(t_, qp, pn, rpn); out["changed_pin"] = dict(problems=b_, pass_=any(p.startswith("pin changed") for p in b_))
    t_ = copy.deepcopy(man); t_["driver_sha256"] = "0" * 64; b_ = launch_problems(t_, qp, pn, rpn); out["changed_driver"] = dict(problems=b_, pass_="driver differs from the manifest" in b_)
    b_ = launch_problems(man, qp, pn, rpn, accepted_sha="1" * 64); out["changed_accepted_driver"] = dict(problems=b_, pass_="accepted driver r1_tdcs.py differs from release bc0c9ba" in b_)
    r2 = dict(rpn); r2[REPORT_FILES[0]] = "2" * 64; b_ = launch_problems(man, qp, pn, r2); out["changed_report"] = dict(problems=b_, pass_=any(p.startswith("report pin changed") for p in b_))
    t_ = copy.deepcopy(man); t_["runtime"]["rss_sum_ceiling_gb"] = 90.0; b_ = launch_problems(t_, qp, pn, rpn); out["changed_runtime"] = dict(problems=b_, pass_="runtime configuration differs from the manifest" in b_)
    cur = dict(pn); cur["manuscript/code/ping/extra.py"] = "1" * 64; b_ = launch_problems(man, qp, cur, rpn); out["unpinned_source"] = dict(problems=b_, pass_=any(p.startswith("unpinned source") for p in b_))
    led = [dict(kind="block_open", release="w")]; out["duplicate_launch"] = dict(pass_=bool(td.duplicate_launch(led, "w") and not td.duplicate_launch(led, "v")))
    rec = {}
    for cp in sorted(glob.glob(os.path.join(FIX_DIR, "cases", f"s3b_{BLOCK}*.json"))):
        c = json.load(open(cp)); rp = os.path.join(FIX_DIR, "results", c["id"] + ".json")
        if c["filter"]["arm"] == "native" or not os.path.exists(rp):
            continue
        res = json.load(open(rp)); ok0, pr0 = accept(c, res, FIX_DIR, 0, None); other = "pol100" if c["filter"]["arm"] != "pol100" else "neg050"
        var = dict(wrong_release=dict(c, release="witness"), wrong_id=dict(c, id=c["id"] + "x"), wrong_realization=dict(c, ic=9999), wrong_initial_state=dict(c, x0_sha="0" * 64),
                   wrong_windows=dict(c, windows=[[0.0, 1.0], [1.0, 2.0]]), wrong_dose=dict(c, field=dict(c["field"], u_mv=U_OF[other]), filter=dict(c["filter"], arm=other)),
                   wrong_target=dict(c, field=dict(c["field"], target=24)), wrong_native_reference=dict(c, native_reference=dict(c["native_reference"], npz_sha256="0" * 64)))
        rows = {k: accept(v, res, FIX_DIR, 0, None) for k, v in var.items()}
        rr = dict(result_physical_count=dict(res, physical_ok_nodes=81), result_negative_total=dict(res, negative_delivered_rate_samples=dict(res["negative_delivered_rate_samples"], total=2)),
                  result_delivered_min=dict(res, delivered_min=dict(res["delivered_min"], min=0.5)))
        rows.update({k: accept(c, v, FIX_DIR, 0, None) for k, v in rr.items()})
        rec[c["id"]] = dict(saved_accepted=ok0, problems=pr0, refused={k: not v[0] for k, v in rows.items()}, pass_=bool(ok0 and all(not v[0] for v in rows.values())))
    out["record_identity_and_archive_cross_checks"] = rec
    out["coordinator"] = scheduler_witnesses()
    out["pass_all"] = bool(all(v["pass_"] for k, v in out.items() if isinstance(v, dict) and "pass_" in v) and rec and all(v["pass_"] for v in rec.values()) and all(v["pass_"] for v in out["coordinator"].values()))
    json.dump(out, open(os.path.join(OUT, "witnesses.json"), "w"), indent=1, default=str)
    print(json.dumps({k: (v.get("pass_") if isinstance(v, dict) and "pass_" in v else {kk: vv["pass_"] for kk, vv in v.items()} if isinstance(v, dict) else v) for k, v in out.items()}, indent=1)); print("pass_all", out["pass_all"]); return out


def run_main(release, queue_sha):
    """Production block after Kaiti's technical pin; the coordinator with the declared guards; stop rules in the module docstring."""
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
    ledger = rs.Ledger(lp); t0 = time.time(); deadline = t0 + BLOCK_CEILING_S; need = max(MIN_FREE_GB, max(v["scratch_gb"] for v in td.requirements().values()) + MARGIN_GB)
    for d in ("cases", "logs"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    try:
        lvl0 = mem_level()
    except Exception:
        lvl0 = None
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=release, queue_sha=queue_sha, manifest_sha=rc.sha(os.path.join(OUT, "manifest.json")), pins=man["pins"], report_pins=man["report_pins"], t0=t0, t_end=deadline,
               workers=WORKERS, runtime=RUNTIME, memory_level=lvl0, free_gb_required_per_record=need, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), free_gb=s3b.free_gb())
    jobs = []
    for c in cases:
        c = dict(c, release=release); cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if os.path.exists(cp) and json.dumps(json.load(open(cp)), sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(c, default=str)), sort_keys=True):
            raise RuntimeError(f"existing case file differs: {cp}")
        json.dump(c, open(cp, "w"), indent=1, default=str)
        jobs.append(dict(id=c["id"], case=c, cp=cp, cmd=[sys.executable, os.path.abspath(__file__), "record", cp], log=os.path.join(OUT, "logs", c["id"] + ".log")))
    def gate(j, n):
        free = s3b.free_gb(); pn = pins(); pb = [k for k in man["pins"] if pn.get(k) != man["pins"][k]] + [k for k in pn if k not in man["pins"]]
        return (f"sources changed: {pb}" if pb else None) or ("deadline" if time.time() + EST_RECORD_S > deadline else None) or (f"free disk {free:.1f} GB below {need * (n + 1):.1f} GB" if free < need * (n + 1) else None)
    def on_start(j, n, lvl):
        ledger.add(kind="job_start", job=j["id"], t0=time.time(), free_gb=s3b.free_gb(), case_sha=rc.sha(j["cp"]), concurrent=n + 1, memory_level=lvl)
    def on_done(j, code, rss, breach, ts):
        rp = os.path.join(OUT, "results", j["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"exit {code}")
        ok, pr = accept(j["case"], res, OUT, code, breach)
        return ok, pr, dict(kind="job_done" if ok else "job_failed", job=j["id"], wall_s=time.time() - ts, exit_code=code, rss_monitor_max_gb=rss, breach=breach, problems=pr, npz_sha256=res.get("npz_sha256"),
                            witnesses=res.get("witnesses"), timings_s=res.get("timings_s"), rss_now_gb=res.get("rss_now_gb"), retention=res.get("retention"), free_gb_after=s3b.free_gb())
    st = schedule(jobs, ledger, deadline, gate, on_start, on_done)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", release=release, wall_s=time.time() - t0, stopped=st["stop"], resource_stop=st["resource_stop"], max_concurrent=st["max_conc"], deferred_by_memory=st["deferred_by_memory"],
               sum_rss_peak_gb=st["sum_rss_peak_gb"], memory_level_min=st["mem_level_min"], samples=st["samples"], free_gb=s3b.free_gb())
    return 1 if st["stop"] else 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "check":
        checks_main()
    elif cmd == "fixture":
        fixture_main()
    elif cmd == "plan":
        plan_main()
    elif cmd == "witness":
        witness_main()
    elif cmd == "run":
        sys.exit(run_main(sys.argv[2], sys.argv[3]))
    elif cmd == "record":
        install_gate(); r_ = td.record_tdcs(sys.argv[2], out_dir=OUT, scratch_root=SCRATCH); sys.exit(0 if r_["status"] == "ok" else 1)
    elif cmd == "record_fixture":
        install_gate(); r_ = td.record_tdcs(sys.argv[2], out_dir=sys.argv[3], scratch_root=FIX_SCRATCH); sys.exit(0 if r_["status"] == "ok" else 1)
    elif cmd == "record_fixture_forced":                                        # fixture witness only: the physical gate marks node 0 non-physical
        install_gate(force=True); r_ = td.record_tdcs(sys.argv[2], out_dir=sys.argv[3], scratch_root=FORCED_SCRATCH); sys.exit(0 if r_["status"] == "ok" else 1)
    elif cmd == "prod_fixture":
        r_ = qn.record_beat(sys.argv[2], out_dir=sys.argv[3], scratch_root=FIX_SCRATCH); sys.exit(0 if r_["status"] == "ok" else 1)
    else:
        raise SystemExit(__doc__)
