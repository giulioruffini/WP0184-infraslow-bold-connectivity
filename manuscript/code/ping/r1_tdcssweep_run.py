"""Launch entry of the PING+ tonic sweep of target 25 across the gamma cycle (r1_tdcssweep.py), on the reviewed coordinator of
r1_tdcsdose_run.py (sha256 0a87671d...), which is imported and never edited: its schedule and run_block run unchanged, with their
reviewed defaults (at most two workers, 300-s stagger, memory level >= 35 for a second start and >= 15 for any start and at runtime,
45 GB per worker and 70 GB combined RSS, 0.5-s sampling also during gate evaluation, fail-closed monitor reads, every start condition
read again after the gate, block_done always written, a normal record failure stops new submissions while a healthy running record
completes, a resource, monitor, deadline or coordinator failure terminates every active worker and keeps its scratch).

One phase, "sweep", with its folder, checks, fixture, queue, manifest, report witness, run witnesses, ledger and release: twenty
records without field, the ten levels of r1_tdcssweep.LEVELS_MV in increasing order with initial condition 1402 then 1401 at each,
every record referenced to the block-N native of its initial condition. No record of the block is the reference of another, so one
queue and one release hold the whole block.

Declared differences from r1_tdcsup_run.py (79b3ccc0...), from which this file is derived and whose form it keeps:
    names        block tdcssweep, worker r1_tdcssweep.py record <case>, report r1_tdcssweep_report.py, folder notes/2026-12-01_klaus_gamma_sweep/sweep
    phases       one; the commands keep the phase argument. The closure of a baseline block, the arm cases and their witnesses are removed
    acceptance   r1_tdcssweep.accept: the acceptance of r1_tdcsdose, the tonic state of the declared level and the kernel-boundary record,
                 the diagnostic export, the spectral file with its tie to the production demodulation and with the diagnostics of the
                 declared band, then the stage inputs with their replay; no shadow identity with another record. The ledger row carries
                 the level and whether a frequency of the declared band is assessed
    costs        the three completed phases of the closing-edge control join the measured blocks; the shared ceiling is four hours and the
                 manifest states the expected length of the block with two workers and with one
    witnesses    refusals of altered levels and of altered diagnostics of the declared band beside those of altered exports, spectral
                 files, stage inputs and tonic records

Order of preparation: r1_tdcssweep.py check sweep, r1_tdcssweep.py fixture sweep, plan sweep (queue and manifest), then
r1_tdcssweep_report.py --witness --phase sweep --fixture-dir <fixture> --block-dir <phase folder>, whose result names the manifest
hash, then witness sweep. A new plan needs a new report witness.

    ../.venv/bin/python r1_tdcssweep_run.py plan sweep | witness sweep | run sweep <release> <queue-sha256>
"""
import copy, glob, inspect, json, os, shutil, subprocess, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_tdcssweep as ex
import r1_tdcsdose_run as dr                                                    # frozen coordinator; r1_tdcsdose is already imported and configured by r1_tdcssweep
import r1_core as rc, r1_store as rs, r1_stage3b as s3b
dd = ex.dd; td = ex.td

WORKER_DRIVER = "manuscript/code/ping/r1_tdcssweep.py"; LAUNCHER = "manuscript/code/ping/r1_tdcssweep_run.py"; COORDINATOR = "manuscript/code/ping/r1_tdcsdose_run.py"
COORDINATOR_SHA = ex.FROZEN[COORDINATOR]; ACCEPTED_WITNESSES = "notes/2026-11-27_klaus_tdcsdose/run_witnesses.json"
MEASURED = ("notes/2026-11-28_klaus_tdcsext", "notes/2026-11-28_klaus_tdcsbrk", "notes/2026-11-28_klaus_tdcsdeep/base", "notes/2026-11-28_klaus_tdcsup/base", "notes/2026-11-28_klaus_tdcsup/neg",
            "notes/2026-11-28_klaus_tdcsup/pos")   # closed blocks of the same worker form with the same export (deep/base and tdcsup/base also with the stage inputs, the three of tdcsup with the spectra): cost basis
REPORT_FILES = ("manuscript/code/ping/r1_tdcssweep_report.py", "manuscript/code/ping/r1_tdcsdose_report.py", "manuscript/code/ping/r1_tdcs_report.py")
BLOCK_CEILING_S = 4.0 * 3600.0; EST_RECORD_S = dd.EST_RECORD_S
GUARDS = dict(dr.GUARDS, block_ceiling_s=BLOCK_CEILING_S)
RUNTIME = dict(workers=dr.WORKERS, coordinator=COORDINATOR, coordinator_sha256=COORDINATOR_SHA, launcher=LAUNCHER, guards=GUARDS)


def report_pins():
    return {f: rc.sha(os.path.join(rc.ROOT, f)) for f in REPORT_FILES}


def measured_costs():
    """Completed records of the measured blocks of the same worker form, from their ledgers, each with the release its ledger names."""
    out = []
    for folder in MEASURED:
        lp = os.path.join(rc.ROOT, folder, "ledger.json"); rows = json.load(open(lp))["rows"] if os.path.exists(lp) else []; rel = next((r.get("release") for r in rows if r.get("kind") == "block_open"), None)
        out += [dict(release=rel, folder=folder, job=r["job"], wall_s=r["wall_s"], rss_monitor_max_gb=r["rss_monitor_max_gb"], diagnostic_export_bytes=r.get("diagnostic_export_bytes"), spectral_export_bytes=r.get("spectral_export_bytes"),
                     stage_inputs_bytes=r.get("stage_inputs_bytes"), carrier_s=(r.get("timings_s") or {}).get("carrier")) for r in rows if r.get("kind") == "job_done"]
    return out


def stage_cost(out_dir):
    """Measured cost of the stage-input retention on the fixture records and its linear extrapolation to a 3000-s record."""
    pth = os.path.join(out_dir, "fixture.json")
    if not os.path.exists(pth):
        return None
    fx = json.load(open(pth)); rows = []
    for ic, w in (fx.get("witnesses") or {}).items():
        for lab in fixture_levels():
            s_ = w[lab]["stage_inputs"]; k = rc.steps(3000.0, s3b.DT) / s_["checks"]["steps"]
            rows.append(dict(ic=int(ic), level=lab, fixture_steps=s_["checks"]["steps"], bytes=s_["bytes"], write_s=s_["cost"]["write_s"], check_s=s_["cost"]["check_s"], capture_bytes=s_["cost"]["capture_bytes"],
                             extrapolated_3000_s=dict(bytes=s_["bytes"] * k, write_s=s_["cost"]["write_s"] * k, check_s=s_["cost"]["check_s"] * k, capture_bytes=s_["cost"]["capture_bytes"] * k),
                             fixture_wall_s=w[lab]["cost"]["wall_s"], fixture_monitor_peak_rss_gb=w[lab]["cost"]["monitor_peak_rss_gb"]))
    return dict(rows=rows, rule="bytes, write time and check time scale with the number of steps; the extrapolation to 12,000,000 steps is linear and is not a measurement")


def spectra_cost(out_dir):
    """Measured cost of the spectra and of the upper-carrier demodulation on the fixture records with adapters, and its extrapolation to a
    3000-s record: the time of both passes scales with the retained samples; of the bytes, the demodulates scale with them and the
    densities do not."""
    pth = os.path.join(out_dir, "fixture.json")
    if not os.path.exists(pth):
        return None
    fx = json.load(open(pth)); rows = []; k = 2400.0 / fx["schedule"]["retain"]
    for ic, w in (fx.get("witnesses") or {}).items():
        for lab in fixture_levels():
            if lab in w:
                c_ = w[lab]["cost"]["spectra"]; rows.append(dict(ic=int(ic), level=lab, bytes=w[lab]["spectra"]["bytes"], psd_s=c_["psd_s"], demod_s=c_["demod_s"], write_s=c_["write_s"], check_s=c_["check_s"],
                                                                rss_before_gb=c_["rss_before_gb"], rss_after_gb=c_["rss_after_gb"], carrier_phase_s=(w[lab]["cost"]["timings_s"]["with_adapters"] or {}).get("carrier"),
                                                                carrier_phase_plain_s=(w[lab]["cost"]["timings_s"]["plain"] or {}).get("carrier"), extrapolated_3000_s=dict(psd_s=c_["psd_s"] * k, demod_s=c_["demod_s"] * k)))
    return dict(rows=rows, retained_ratio=k, rule="the Welch pass and the demodulation pass read the retained record once each; their times are scaled by the ratio of the retained lengths, which is an extrapolation and not a "
                                                  "measurement; they are spent inside the worker's carrier phase")


def block_estimate(n, walls):
    """Expected length of a block of n records from the measured record lengths: with two workers the records run in two interleaved
    chains, the second started one stagger after the first; with one worker they run in sequence."""
    lo, hi = min(walls), max(walls); half = (n + 1) // 2; two = [dd.STAGGER_S + half * lo, dd.STAGGER_S + half * hi]; one = [n * lo, n * hi]
    return dict(records=n, record_wall_s=[lo, hi], two_workers_s=two, one_worker_s=one, two_workers_within_ceiling=bool(two[1] <= BLOCK_CEILING_S), one_worker_within_ceiling=bool(one[1] <= BLOCK_CEILING_S),
                records_startable_with_one_worker=int(min(n, 1 + (BLOCK_CEILING_S - EST_RECORD_S) // hi)),
                rule="two workers: stagger + ceil(n / 2) record lengths; one worker: n record lengths; a record is not started when the estimate per record exceeds the remaining time")


def plan_main(phase):
    ex.configure(phase); OUT = ex.OUT[phase]
    cases = ex.phase_cases(phase); qp = os.path.join(OUT, "queue.json"); os.makedirs(OUT, exist_ok=True)
    if os.path.exists(qp) and json.load(open(qp))["queue"] != json.loads(json.dumps(cases, default=str)):
        raise RuntimeError("existing queue differs from the rebuilt cases")
    json.dump(dict(queue=cases), open(qp, "w"), indent=1, default=str); mc = measured_costs(); walls = [r["wall_s"] for r in mc]; rss = [r["rss_monitor_max_gb"] for r in mc]
    S = ex.s3.setup(); vec = {}                                                 # the actual initial vectors of the queued records, through the frozen worker setup (which verifies them against the case hashes)
    for c in cases:
        x0 = np.asarray(ex._td_branch_setup(S, c)["x0"], float); h = ex.s3.sha_arr(x0); k = str(c["ic"]); vec.setdefault(k, dict(sha256=h, shape=list(x0.shape), dtype=str(x0.dtype), cases=[], values=x0.tolist()))
        if not (h == vec[k]["sha256"] == c["x0_sha"]):
            raise RuntimeError(f"initial vector of {c['id']} differs from its case hash or from the vector of its initial condition")
        vec[k]["cases"].append(c["id"])
    ivp = os.path.join(OUT, "initial_vectors.json")
    json.dump(dict(note="full neural initial vector of each initial condition (parcel x state, states u1, du1, ..., u5, du5 of the NMM1 node), as r1_tdcs.branch_setup returns it for every queued case of that initial condition; the "
                        "worker integrates this vector unchanged at every level and records its SHA-256 at the kernel boundary. No translated state is used and no record continues from another level.",
                   hash_rule="r1_stage3.sha_arr: SHA-256 of the C-contiguous float64 bytes", vectors=vec), open(ivp, "w"), indent=0)
    est = block_estimate(len(cases), walls); sizes = {k: sorted({r[k] for r in mc if r.get(k)}) for k in ("diagnostic_export_bytes", "spectral_export_bytes", "stage_inputs_bytes")}
    basis = (f"{len(mc)} completed 3000-s PING+ records of the same worker form with the same export (releases {', '.join(sorted({str(m['release']) for m in mc}))}) took {min(walls):.0f}-{max(walls):.0f} s each with two workers "
             f"(coordinator peak RSS {min(rss):.1f}-{max(rss):.1f} GB per worker). Twenty records with two workers run as two interleaved chains of ten, the second started 300 s after the first. Every record holds the "
             "stage inputs of the target in memory and writes and replays them before retirement, and computes the spectra and the upper-carrier demodulation inside its carrier phase; both costs were measured at 3000 s "
             "in the records of the closing-edge control and are measured again on the fixture (stage_input_cost, spectral_cost). The diagnostics of the declared band are computed from the stored densities. The cost of "
             "a record does not depend on the tonic level in the worker's code; it is not measured at these levels at 3000 s")
    man = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=ex.SPEC, spec_notes=ex.SPEC_NOTES, spec_pins=td.spec_pins(), block=f"fit_{ex.BLOCK}", phase=phase, driver=WORKER_DRIVER, driver_sha256=rc.sha(os.path.join(HERE, "r1_tdcssweep.py")),
               accepted_driver="manuscript/code/ping/r1_tdcs.py", accepted_driver_sha256=dd.RELEASED["driver_sha256"], accepted_release=dd.RELEASED["release"], frozen=ex.frozen_hashes(), pins=ex.pins(phase), report_pins=report_pins(),
               queue_sha256=rc.sha(qp), ids=[c["id"] for c in cases], declared=[dict(id=c["id"], branch=c["branch"], realization=c["ic"], arm=c["filter"]["arm"], u_mv=c["field"]["u_mv"], hp=c["filter"]["hp"]) for c in cases],
               target=dict(index=td.TARGET, label=td.TARGET_LABEL, note="the accepted constant of r1_tdcs; never assigned"),
               tonic=dict(levels_mv=list(ex.LEVELS_MV), states={ex.level_label(v): ex.tonic_decl(v) for v in ex.LEVELS_MV}, of={c["id"]: c["field"]["tonic"]["level"] for c in cases}), native_references={c["id"]: c["native_reference"] for c in cases},
               diagnostic_export=ex.export_decl(phase), initial_vectors=dict(file="initial_vectors.json", sha256=rc.sha(ivp), sha256_of_vectors={k: v["sha256"] for k, v in vec.items()}, cases_per_vector={k: len(v["cases"]) for k, v in vec.items()},
                                                                             all_equal_case_hashes=bool(sum(len(v["cases"]) for v in vec.values()) == len(cases))),
               reused_references=dict(release=ex.ACCEPTED["release"], folder=ex.ACCEPTED["folder"], note="the matched natives (block N) are compared, not rerun; no record of this block is the reference of another"),
               decisions=dict(levels_mv=list(ex.LEVELS_MV), fixture_levels_mv=list(ex.FIXTURE_LEVELS_MV), phase_arms={k: list(v) for k, v in ex.PHASE_ARMS.items()}, retain_stage=list(ex.RETAIN_STAGE), gamma_band_hz=list(ex.GAMMA_BAND),
                              gamma_prominence_min=ex.GAMMA_PROM_MIN, signal_scale_per_s=dict(ex.SIGNAL_SCALE), zero_power=dict(ex.ZERO_POWER), f_upper_hz=ex.F_UPPER_HZ, upper_passband_hz=list(ex.UPPER_PASS_HZ), spectra_segment_s=ex.SPEC_SEG_S,
                              spectra_stored_hz=list(ex.SPEC_STORE_HZ), line_bands_hz={k: list(v) for k, v in ex.LINE_BANDS.items()}, line_half_width_hz=ex.LINE_HALF_HZ, prominence_exclusion_hz=ex.PROM_EXCLUDE_HZ,
                              prominence_min=ex.PROM_MIN, input_passband_hz=list(ex.INPUT_PASS_HZ), input_prominence_min=ex.INPUT_PROM_MIN, conjugacy_levels_mv=list(ex.CONJ_LEVELS_MV), conjugacy_tolerances=dict(ex.CONJ_TOL),
                              onset_schedule=("the accepted schedule of the native case" if ex.ONSET_SCHED is None else ex.ONSET_SCHED),
                              note="named constants of r1_tdcssweep.py; each is a decision of the lead reviewer and is fixed in the frozen worker driver"),
               measured_costs=mc, measured_sizes=sizes, stage_input_cost=stage_cost(OUT), spectral_cost=spectra_cost(OUT), estimate=dict(record_s=EST_RECORD_S, block_ceiling_s=BLOCK_CEILING_S, block=est, basis=basis),
               disk=dict(free_gb_required_per_record=max(dd.MIN_FREE_GB, max(v["scratch_gb"] for v in td.requirements().values()) + dd.MARGIN_GB), free_gb_at_plan=s3b.free_gb()), launcher=LAUNCHER, launcher_sha256=rc.sha(os.path.abspath(__file__)), runtime=RUNTIME,
               worker_configuration=next(p_ for p_ in ex.__doc__.split("\n\n") if p_.startswith("Runtime configuration")),
               gates=dict(release="Kaiti's technical pin: run <phase> <release> <queue-sha256> requires the given hash to equal this manifest's queue_sha256",
                          provenance="the seventeen frozen files at their reviewed hashes; current worker pins, report pins, launcher, coordinator and queue equal this manifest; checks.json and fixture.json of this phase pass "
                                     "on these pins and this worker driver; run_witnesses.json passes on this launcher and coordinator; report_witness.json passes on the pinned report script, its independent checks "
                                     "admitted the exports, spectral files and stage files named in fixture.json, and the frozen admission passed its manifest and ledger levels on this manifest and queue",
                          workers=f"at most {dr.WORKERS} concurrent workers under the reviewed coordinator; a second start needs kern.memorystatus_level >= {dd.MEM_LEVEL_START2} and {dd.STAGGER_S:.0f} s since the previous start; "
                                  f"any start needs a readable level >= {dd.MEM_LEVEL_RUN}; the gate runs in a helper thread and every start condition is read again before launch; no other simulation worker at launch",
                          resources=f"sampled every {dr.POLL_S} s, also during gate evaluation: worker RSS <= {dd.RSS_CEILING_GB} GB, combined worker RSS <= {dd.RSS_SUM_GB} GB, memory level >= {dd.MEM_LEVEL_RUN}; a breach, an "
                                    "unreadable live-worker RSS or memory level, the deadline, a throwing or hanging gate or any coordinator exception terminates every active worker (scratch kept) and closes the ledger failed",
                          disk=f"free disk >= max({dd.MIN_FREE_GB} GB, measured scratch + {dd.MARGIN_GB} GB) per running record before each start",
                          time=f"shared ceiling {BLOCK_CEILING_S:.0f} s; a record is not started when {EST_RECORD_S:.0f} s exceeds the remaining time",
                          retirement="in the worker, scratch is retired only after the archive passes the physical gate, the kernel is shown to have integrated the tonic input of the declared level from the accepted initial vector, "
                                     "the diagnostic export has been written, read back, verified against the archive and renamed, the spectral file has been written and verified and the upper-carrier function has reproduced the "
                                     "production demodulation of the target at 40.8 Hz, and the stage inputs have been written, read back and replayed bitwise",
                          acceptance="r1_tdcs.verify_record, the physical gate on the archive, result fields cross-checked against it, the tonic record of the declared level, the export, the spectral file with the "
                                     "diagnostics of the declared band, then the stage file with its replay; a weak, missing or shifted spectral line, the legacy 25-60 Hz screen and a position outside the isolated "
                                     "cycle refuse no record",
                          failure="a failed record (exit, acceptance, exception, malformed result) stops new submissions while a healthy running record completes under the guards; resource, monitor, deadline and "
                                  "coordinator failures terminate active workers; block_done is always written; no automatic retry",
                          power="caffeinate -i for the launch"),
               launch=f"cd manuscript/code/ping && caffeinate -i ../.venv/bin/python r1_tdcssweep_run.py run {phase} <release-commit> <queue-sha256>")
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), indent=1, default=float)
    for c in cases:
        print(c["id"], c["field"]["tonic"]["v_mv"], c["ic"], c["native_reference"]["id"])
    print("queue_sha256", man["queue_sha256"]); print("launcher_sha256", man["launcher_sha256"]); print(json.dumps(est)); return man


def fixture_levels():
    return tuple(ex.level_label(v) for v in ex.FIXTURE_LEVELS_MV)


def fixture_hashes(fx):
    """Export, spectral and stage hashes of the fixture records with adapters, as fixture.json names them."""
    out = []
    for w in (fx.get("witnesses") or {}).values():
        out += [w[k][f]["sha256"] for k in fixture_levels() if k in w for f in ("export", "spectra", "stage_inputs")]
    return sorted(out)


def launch_problems(phase, man, qp, pins_now=None, report_now=None, worker_sha=None, launcher_sha=None, coordinator_sha=None, frozen_now=None, need_witness=True, report_witness=None):
    OUT = ex.OUT[phase]; pins_now = ex.pins(phase) if pins_now is None else pins_now; report_now = report_pins() if report_now is None else report_now; frozen_now = ex.frozen_hashes() if frozen_now is None else frozen_now
    bad = [f"pin changed: {k}" for k in man["pins"] if pins_now.get(k) != man["pins"][k]] + [f"unpinned source: {k}" for k in pins_now if k not in man["pins"]]
    bad += [f"report pin changed: {k}" for k in man["report_pins"] if report_now.get(k) != man["report_pins"][k]]
    bad += [f"frozen source changed: {k}" for k, v in ex.FROZEN.items() if frozen_now.get(k) != v or man.get("frozen", {}).get(k) != v]
    if man.get("phase") != phase or man.get("block") != f"fit_{ex.BLOCK}":
        bad.append("manifest belongs to another phase or block")
    wsha = worker_sha or rc.sha(os.path.join(HERE, "r1_tdcssweep.py"))
    if man.get("driver_sha256") != wsha:
        bad.append("worker driver r1_tdcssweep.py differs from the manifest")
    lsha = launcher_sha or rc.sha(os.path.abspath(__file__))
    if man.get("launcher_sha256") != lsha:
        bad.append("launcher differs from the manifest")
    csha = coordinator_sha or rc.sha(os.path.join(HERE, "r1_tdcsdose_run.py"))
    if not (csha == COORDINATOR_SHA == man.get("runtime", {}).get("coordinator_sha256")):
        bad.append("coordinator r1_tdcsdose_run.py differs from the reviewed coordinator")
    if man["queue_sha256"] != rc.sha(qp):
        bad.append("queue file differs from the manifest")
    if json.load(open(qp))["queue"] != json.loads(json.dumps(ex.phase_cases(phase), default=str)):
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
        if d.get("pins") != man["pins"] or d.get("driver_sha256") != wsha or d.get("phase") != phase:
            bad.append(f"{nm} ran on sources that differ from the manifest pins")
    pth = os.path.join(OUT, "report_witness.json"); d = report_witness if report_witness is not None else (json.load(open(pth)) if os.path.exists(pth) else {})
    if d.get("status") != "pass" or d.get("script_sha256") != report_now.get(REPORT_FILES[0]) or d.get("phase") != phase:
        bad.append("report witnesses missing, failed or run on another report script")
    else:                                                                       # the report's independent checks must have admitted the exports, spectral files and stage files of this fixture
        pth = os.path.join(OUT, "fixture.json"); fx = json.load(open(pth)) if os.path.exists(pth) else {}; fe = d.get("fixture_records") or {}; want = fixture_hashes(fx)
        got = sorted([r.get(k) for r in fe.get("records", []) if r.get("tonic") for k in ("export_sha256", "spectra_sha256", "stage_sha256")])
        if fe.get("status") != "pass" or len(want) != 3 * len(fixture_levels()) * len(ex.ICS) or got != want:
            bad.append("report witnesses did not admit the exports, spectral files and stage files of this fixture")
        ma = d.get("manifest_admission") or {}; mp = os.path.join(OUT, "manifest.json")   # and the frozen admission must have passed the manifest and ledger levels on this manifest and queue
        if ma.get("status") != "pass" or ma.get("manifest_sha256") != (rc.sha(mp) if os.path.exists(mp) else None) or ma.get("queue_sha256") != rc.sha(qp):
            bad.append("report witnesses did not pass the frozen admission on this manifest and queue")
    if need_witness:
        pth = os.path.join(OUT, "run_witnesses.json"); d = json.load(open(pth)) if os.path.exists(pth) else {}
        if not d.get("pass_all") or d.get("launcher_sha256") != lsha or d.get("coordinator_sha256") != csha or d.get("phase") != phase:
            bad.append("coordinator witnesses missing, failed or run on another launcher or coordinator")
    return bad


# ------------------------------------------------------------------ witnesses ---------------------------------------------------------
def acceptance_witnesses(OUT):
    """Acceptance on the saved fixture records with adapters (the four fixture levels of both initial conditions), then refusals: each variant lives
    in a temporary folder whose records are the saved ones and whose demod, spec or stage folder, result or case is altered; consistently re-hashed
    variants must be refused by the content checks, not by a stale hash."""
    out = {}; FIX = ex.FIX_DIR; ids = json.load(open(os.path.join(OUT, "fixture.json")))["ids"]; acc = lambda c_, r_, d_: ex.accept(c_, r_, d_, 0, None, levels=ex.ALL_LEVELS_MV)
    for ic in ex.ICS:
        for lab in fixture_levels():
            cid = ids[lab][str(ic)]; c = json.load(open(os.path.join(FIX, "cases", cid + ".json"))); res = json.load(open(os.path.join(FIX, "results", cid + ".json"))); base = ex.phase_of(c) in ex.RETAIN_STAGE
            ok0, pr0 = acc(c, res, FIX); ep, es = ex.export_paths(FIX, cid); sp, ss = ex.stage_paths(FIX, cid); xp, xs = ex.spec_paths(FIX, cid); rows = {}; v0 = c["field"]["tonic"]["v_mv"]; vo = next(v_ for v_ in ex.LEVELS_MV if v_ not in ex.FIXTURE_LEVELS_MV)
            with np.load(ep) as z:
                E = {k: z[k] for k in z.files}
            with np.load(xp) as z:
                X_ = {k: z[k] for k in z.files}
            S_ = None
            if base:
                with np.load(sp) as z:
                    S_ = {k: z[k] for k in z.files}
            def variant(name, kind="demod", mutate=None, drop=False, flip=False, res_edit=None, side_edit=None):
                key = dict(demod="diagnostic_export", stage="stage_inputs", spec="spectral_export")[kind]; src, srcs = dict(demod=(ep, es), stage=(sp, ss), spec=(xp, xs))[kind]; arrays = dict(demod=E, stage=S_, spec=X_)[kind]
                with tempfile.TemporaryDirectory(prefix="tn0486_tdcssweep_wit_") as tmp:
                    os.symlink(os.path.join(FIX, "records"), os.path.join(tmp, "records"))
                    for k_ in ("demod", "stage", "spec"):                                # the folder not under test is the saved one
                        if k_ != kind and os.path.isdir(os.path.join(FIX, k_)):
                            os.symlink(os.path.join(FIX, k_), os.path.join(tmp, k_))
                    os.makedirs(os.path.join(tmp, kind)); tp, ts = dict(demod=ex.export_paths, stage=ex.stage_paths, spec=ex.spec_paths)[kind](tmp, cid); r2 = copy.deepcopy(res); sd = json.load(open(srcs))
                    if not drop:
                        if mutate is not None:
                            A = {k: v.copy() for k, v in arrays.items()}; mutate(A); np.savez(tp, **A)
                        else:
                            shutil.copyfile(src, tp)
                        if flip:
                            with open(tp, "r+b") as fh:
                                fh.seek(os.path.getsize(tp) // 2); b = fh.read(1); fh.seek(-1, 1); fh.write(bytes([b[0] ^ 1]))
                        if mutate is not None:                                  # consistent re-hash: file, sidecar and result agree, only the content differs from the record
                            sd.update(sha256=rc.sha(tp), bytes=os.path.getsize(tp)); r2[key].update(sha256=sd["sha256"], bytes=sd["bytes"])
                        if side_edit:
                            side_edit(sd)
                        json.dump(sd, open(ts, "w"), indent=1)
                        if mutate is not None or side_edit:
                            r2[key]["sidecar_sha256"] = rc.sha(ts)
                    if res_edit:
                        res_edit(r2)
                    ok, pr = acc(c, r2, tmp); rows[name] = dict(refused=not ok, problems=[str(x)[:240] for x in pr])
            variant("export_missing", drop=True)
            variant("export_corrupt_byte", flip=True)
            variant("result_without_export", res_edit=lambda r: r.pop("diagnostic_export"))
            variant("export_bound_to_another_archive", side_edit=lambda s_: s_.update(record_npz_sha256="0" * 64), res_edit=lambda r: r["diagnostic_export"].update(record_npz_sha256="0" * 64))
            k1 = int(np.searchsorted(E["t"], c["carrier"]["diag_windows_abs"][0][0] + 20.0))   # a sample inside the first guarded window
            variant("rehashed_envelope_of_another_parcel", mutate=lambda A: A["a"].__setitem__((3, k1), A["a"][3, k1] * 1.001))
            variant("rehashed_slow_rate", mutate=lambda A: A["s"].__setitem__((7, k1 + 13), A["s"][7, k1 + 13] * 1.001 + 1e-6))
            variant("rehashed_target_trace_outside_windows", mutate=lambda A: A["a"].__setitem__((td.TARGET, 5), A["a"][td.TARGET, 5] * (1 + 1e-12)))
            variant("rehashed_export_nonfinite", mutate=lambda A: A["sC"].__setitem__((0, 0), np.inf))
            ton = res["tonic"]; kb = res["kernel_boundary"]
            variant("result_without_tonic_record", res_edit=lambda r: r.pop("tonic"))
            variant("result_other_tonic_input", res_edit=lambda r: r["tonic"].update(p_target=ton["p_target"] * (1 + 1e-12)))
            variant("result_other_increment", res_edit=lambda r: r["tonic"].update(dp_per_s=ton["dp_per_s"] + 1.0))
            variant("result_changed_other_inputs", res_edit=lambda r: r["tonic"].update(others_unchanged=False))
            variant("result_other_level", res_edit=lambda r: r["tonic"].update(v_mv=vo))
            variant("result_zero_increment_flag", res_edit=lambda r: r["tonic"].update(tonic_vector_bitwise_native=not ton["tonic_vector_bitwise_native"]))
            if v0 != 0.0:                                                       # at the zero level the native input is the declared input: not an altered copy
                variant("kernel_integrated_native_input", res_edit=lambda r: r["kernel_boundary"].update(par_target=ton["p_target_native"]))
            variant("kernel_other_initial_vector", res_edit=lambda r: r["kernel_boundary"].update(x0_sha="0" * 64))
            variant("kernel_other_field", res_edit=lambda r: r["kernel_boundary"].update(field_target_mv=kb["field_target_mv"] + 0.5))
            variant("result_without_shadow_chain", res_edit=lambda r: r.pop("shadow_state"))
            kx = int(np.argmax(X_["psd_r"][0, td.TARGET]))                             # the largest bin of the target's rate density in window 1
            variant("spectra_missing", kind="spec", drop=True)
            variant("spectra_corrupt_byte", kind="spec", flip=True)
            variant("result_without_spectra", kind="spec", res_edit=lambda r: r.pop("spectral_export"))
            variant("spectra_bound_to_another_archive", kind="spec", side_edit=lambda s_: s_.update(record_npz_sha256="0" * 64), res_edit=lambda r: r["spectral_export"].update(record_npz_sha256="0" * 64))
            variant("rehashed_density_at_the_largest_line", kind="spec", mutate=lambda A: A["psd_r"].__setitem__((0, td.TARGET, kx), A["psd_r"][0, td.TARGET, kx] * 1.001))
            variant("rehashed_incoming_density_of_another_parcel", kind="spec", mutate=lambda A: A["psd_C"].__setitem__((1, 3, kx), A["psd_C"][1, 3, kx] * 1.001))
            variant("rehashed_upper_demodulate", kind="spec", mutate=lambda A: A["aU"].__setitem__((0, k1), A["aU"][0, k1] * 1.001))
            variant("rehashed_spectra_nonfinite", kind="spec", mutate=lambda A: A["psd_C"].__setitem__((0, 0, 0), np.inf))
            variant("rehashed_negative_density", kind="spec", mutate=lambda A: A["psd_r"].__setitem__((0, 0, 0), -1.0))
            variant("rehashed_time_vector", kind="spec", mutate=lambda A: A["t"].__setitem__(5, A["t"][5] + 1e-9))
            variant("rehashed_spectra_truncated", kind="spec", mutate=lambda A: A.__setitem__("psd_r", A["psd_r"][:, :, :-1]))
            variant("rehashed_other_segment_count", kind="spec", mutate=lambda A: A["nseg"].__setitem__(0, A["nseg"][0] + 1.0))
            variant("sidecar_failed_tie", kind="spec", side_edit=lambda s_: s_["tie"].update(pass_=False), res_edit=lambda r: r["spectral_export"]["tie"].update(pass_=False))
            variant("sidecar_tie_above_tolerance", kind="spec", side_edit=lambda s_: s_["tie"].update(a_max_rel=1e-6), res_edit=lambda r: r["spectral_export"]["tie"].update(a_max_rel=1e-6))
            variant("sidecar_other_carrier_center", kind="spec", side_edit=lambda s_: s_["declaration"]["upper_carrier"].update(f0_hz=70.0))
            variant("sidecar_other_prominence_rule", kind="spec", side_edit=lambda s_: s_["declaration"]["applicability"].update(prominence_min=2.0))
            variant("sidecar_other_input_rule", kind="spec", side_edit=lambda s_: s_["declaration"]["applicability"]["input"].update(prominence_min=2.0))
            variant("result_other_applicability", kind="spec", res_edit=lambda r: r["spectral_export"]["target"][0]["applicability"].update(applicable=not r["spectral_export"]["target"][0]["applicability"]["applicable"]))
            kg = int(np.argmax(X_["psd_C"][1, td.TARGET] * ((X_["f"] >= ex.GAMMA_BAND[0]) & (X_["f"] < ex.GAMMA_BAND[1]))))   # the largest bin of the target's incoming density of window 2 inside the declared band
            variant("rehashed_incoming_density_in_the_declared_band", kind="spec", mutate=lambda A: A["psd_C"].__setitem__((1, td.TARGET, kg), A["psd_C"][1, td.TARGET, kg] * 1.001))
            variant("sidecar_other_declared_band", kind="spec", side_edit=lambda s_: s_["declaration"]["gamma_band"].update(band_hz=[30.0, 90.0]))
            variant("sidecar_other_zero_level", kind="spec", side_edit=lambda s_: s_["declaration"]["gamma_band"]["zero_power"].update(rate=0.0))
            variant("sidecar_other_band_frequency", kind="spec", side_edit=lambda s_: s_["summary"]["gamma_band"]["rate"][0]["band_power"].__setitem__(td.TARGET, s_["summary"]["gamma_band"]["rate"][0]["band_power"][td.TARGET] * 1.001))
            variant("result_other_band_assessment", kind="spec", res_edit=lambda r: r["spectral_export"]["target"][0]["rate_gamma"].update(assessed=not r["spectral_export"]["target"][0]["rate_gamma"]["assessed"]))
            if base:
                n = S_["v"].shape[0]; km = n // 2
                variant("stage_missing", kind="stage", drop=True)
                variant("stage_corrupt_byte", kind="stage", flip=True)
                variant("result_without_stage_inputs", kind="stage", res_edit=lambda r: r.pop("stage_inputs"))
                variant("stage_bound_to_another_archive", kind="stage", side_edit=lambda s_: s_.update(record_npz_sha256="0" * 64), res_edit=lambda r: r["stage_inputs"].update(record_npz_sha256="0" * 64))
                variant("rehashed_stage_input_1e-6", kind="stage", mutate=lambda A: A["v"].__setitem__((km, 1), A["v"][km, 1] * (1 + 1e-6)))
                variant("rehashed_post_step_input_1e-6", kind="stage", mutate=lambda A: A["v"].__setitem__((km + 3, 4), A["v"][km + 3, 4] * (1 + 1e-6)))
                variant("rehashed_last_stage_input", kind="stage", mutate=lambda A: A["v"].__setitem__((n - 1, 3), A["v"][n - 1, 3] * (1 + 1e-6)))
                variant("rehashed_tonic_input_1e-9", kind="stage", mutate=lambda A: A.__setitem__("par_t", A["par_t"] * (1 + 1e-9)))
                if v0 != 0.0:
                    variant("rehashed_native_tonic_input", kind="stage", mutate=lambda A: A.__setitem__("par_t", np.array([ton["p_target_native"]])))
                variant("rehashed_initial_state", kind="stage", mutate=lambda A: A["x_init"].__setitem__(4, A["x_init"][4] + 1e-9))
                variant("rehashed_other_field", kind="stage", mutate=lambda A: A.__setitem__("u_t", np.array([-1.0])))
                variant("rehashed_truncated", kind="stage", mutate=lambda A: A.__setitem__("v", A["v"][:-4]))
                variant("rehashed_stage_wrong_dtype", kind="stage", mutate=lambda A: A.__setitem__("v", A["v"].astype(np.float32)))
                variant("rehashed_stage_nonfinite", kind="stage", mutate=lambda A: A["v"].__setitem__((7, 0), np.nan))
                variant("rehashed_missing_chunk", kind="stage", mutate=lambda A: (A.__setitem__("chunks", A["chunks"][:-1]), A.__setitem__("x_end", A["x_end"][:-1])))
                variant("sidecar_other_series_hash", kind="stage", side_edit=lambda s_: s_["closed_loop_series_sha256"].update(raw="0" * 64), res_edit=lambda r: r["stage_inputs"]["closed_loop_series_sha256"].update(raw="0" * 64))
            # record identity and archive cross-checks of r1_tdcsdose on this block's records, through this acceptance
            var = dict(wrong_release=dict(c, release="witness"), wrong_id=dict(c, id=cid + "x"), wrong_realization=dict(c, ic=9999), wrong_initial_state=dict(c, x0_sha="0" * 64), wrong_windows=dict(c, windows=[[0.0, 1.0], [1.0, 2.0]]),
                       wrong_arm=dict(c, field=dict(c["field"], u_mv=dd.U_OF["pol100"]), filter=dict(c["filter"], arm="pol100")), wrong_target=dict(c, field=dict(c["field"], target=24)),
                       wrong_native_reference=dict(c, native_reference=dict(c["native_reference"], npz_sha256="0" * 64)), no_declared_export=dict(c, demod=dict(c["demod"], export=False)),
                       no_tonic_declaration=dict(c, field={k: v for k, v in c["field"].items() if k != "tonic"}), other_declared_increment=dict(c, field=dict(c["field"], tonic=dict(c["field"]["tonic"], dp_per_s=c["field"]["tonic"]["dp_per_s"] + 1.0))),
                       other_declared_level=dict(c, field=dict(c["field"], tonic=json.loads(json.dumps(ex.tonic_decl(vo))))), undeclared_level=dict(c, field=dict(c["field"], tonic=dict(c["field"]["tonic"], v_mv=v0 + 1.0))),
                       other_declared_band=dict(c, demod=dict(c["demod"], spectra=dict(c["demod"]["spectra"], gamma_band=dict(c["demod"]["spectra"]["gamma_band"], band_hz=[30.0, 90.0])))),
                       no_declared_spectra=dict(c, demod=dict(c["demod"], spectra=dict(c["demod"]["spectra"], retain=False))), other_declared_passband=dict(c, demod=dict(c["demod"], spectra=dict(c["demod"]["spectra"], upper_carrier=dict(c["demod"]["spectra"]["upper_carrier"], f0_hz=70.0)))))
            ident = {}
            for k, v in var.items():
                try:
                    ident[k] = acc(v, res, FIX)
                except RuntimeError as e:                                       # a case without tonic declaration is not a case of this block
                    ident[k] = (False, [repr(e)])
            rr = dict(result_physical_count=dict(res, physical_ok_nodes=81), result_negative_total=dict(res, negative_delivered_rate_samples=dict(res["negative_delivered_rate_samples"], total=2)),
                      result_delivered_min=dict(res, delivered_min=dict(res["delivered_min"], min=0.5)), failed_closure_witness=dict(res, witnesses=dict(res["witnesses"], component_closure=False)))
            ident.update({k: acc(c, v, FIX) for k, v in rr.items()})
            need = [("rehashed_envelope_of_another_parcel", "compact diagnostics"), ("rehashed_slow_rate", "compact diagnostics"), ("result_other_tonic_input", "tonic increment"),
                    ("rehashed_density_at_the_largest_line", "spectral summary"), ("rehashed_incoming_density_of_another_parcel", "spectral summary"), ("rehashed_upper_demodulate", "spectral summary"), ("rehashed_time_vector", "time vector"),
                    ("sidecar_failed_tie", "tie of the upper-carrier function"), ("sidecar_tie_above_tolerance", "tie of the upper-carrier function"), ("sidecar_other_carrier_center", "spectral declaration"),
                    ("result_other_applicability", "target rows"), ("rehashed_incoming_density_in_the_declared_band", "spectral summary"), ("sidecar_other_declared_band", "spectral declaration"),
                    ("sidecar_other_zero_level", "spectral declaration"), ("sidecar_other_band_frequency", "spectral summary"), ("result_other_band_assessment", "target rows"), ("result_other_level", "tonic increment of its level")]
            need += [("rehashed_stage_input_1e-6", "self-replay differs"), ("rehashed_post_step_input_1e-6", "self-replay differs"), ("rehashed_tonic_input_1e-9", "self-replay differs"), ("rehashed_initial_state", "self-replay differs"),
                     ("sidecar_other_series_hash", "self-replay differs"), ("rehashed_last_stage_input", "differs")] if base else []
            need += [("kernel_integrated_native_input", "kernel did not integrate")] if v0 != 0.0 else []
            out[cid] = dict(level=lab, v_mv=v0, saved_accepted=ok0, problems=pr0, refusals=rows, identity_refusals={k: dict(refused=not v[0], problems=[str(x)[:240] for x in v[1]]) for k, v in ident.items()},
                            refused_by_content={n_: any(m_ in p for p in rows[n_]["problems"]) for n_, m_ in need},
                            pass_=bool(ok0 and all(v["refused"] for v in rows.values()) and all(not v[0] for v in ident.values()) and all(any(m_ in p for p in rows[n_]["problems"]) for n_, m_ in need)))
    return out


def witness_main(phase):
    """Launch-gate refusals, the unchanged coordinator with its witnesses run unchanged (the seventeen of r1_tdcsdose and the gate and failure
    witnesses of r1_tdcsdose_run; dummy processes only), and the acceptance and refusal witnesses on the saved fixture records."""
    ex.configure(phase); OUT = ex.OUT[phase]
    man = json.load(open(os.path.join(OUT, "manifest.json"))); qp = os.path.join(OUT, "queue.json"); pn = ex.pins(phase); rpn = report_pins(); lsha = rc.sha(os.path.abspath(__file__)); csha = rc.sha(os.path.join(HERE, "r1_tdcsdose_run.py"))
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), phase=phase, launcher_sha256=lsha, coordinator_sha256=csha); lp_ = lambda m=man, **kw: launch_problems(phase, m, qp, kw.pop("pins_now", pn), kw.pop("report_now", rpn), need_witness=False, **kw)
    clean = lp_(); out["launch_state"] = dict(problems=clean, pass_=not clean)
    t_ = copy.deepcopy(man); t_["pins"]["manuscript/code/ping/r1_q2natc.py"] = "0" * 64; b_ = lp_(t_); out["changed_pin"] = dict(problems=b_, pass_=any(p.startswith("pin changed") for p in b_))
    b_ = lp_(worker_sha="1" * 64); out["changed_worker_driver"] = dict(problems=b_, pass_=any("worker driver" in p for p in b_))
    b_ = lp_(launcher_sha="2" * 64); out["changed_launcher"] = dict(problems=b_, pass_="launcher differs from the manifest" in b_)
    b_ = lp_(coordinator_sha="5" * 64); out["changed_coordinator"] = dict(problems=b_, pass_=any("coordinator r1_tdcsdose_run.py differs" in p for p in b_))
    fz = dict(ex.frozen_hashes()); fz["manuscript/code/ping/r1_tdcsdose.py"] = "6" * 64; b_ = lp_(frozen_now=fz); out["changed_frozen_worker"] = dict(problems=b_, pass_=any(p.startswith("frozen source changed") for p in b_))
    r2 = dict(rpn); r2[REPORT_FILES[0]] = "3" * 64; b_ = lp_(report_now=r2); out["changed_report"] = dict(problems=b_, pass_=any(p.startswith("report pin changed") for p in b_) and any("report witnesses" in p for p in b_))
    rw = json.load(open(os.path.join(OUT, "report_witness.json"))); r3 = {k: v for k, v in rw.items() if k != "fixture_records"}; r4 = copy.deepcopy(rw); r4["fixture_records"]["records"][-1]["export_sha256"] = "7" * 64
    b3 = lp_(report_witness=r3); b4 = lp_(report_witness=r4); msg = "report witnesses did not admit the exports, spectral files and stage files of this fixture"
    out["report_without_fixture_records"] = dict(problems=b3, pass_=b3 == [msg]); out["report_on_other_exports"] = dict(problems=b4, pass_=b4 == [msg])
    r5 = {k: v for k, v in rw.items() if k != "manifest_admission"}; r6 = copy.deepcopy(rw); r6["manifest_admission"]["manifest_sha256"] = "8" * 64; msg2 = "report witnesses did not pass the frozen admission on this manifest and queue"
    b5 = lp_(report_witness=r5); b6 = lp_(report_witness=r6); out["report_without_manifest_admission"] = dict(problems=b5, pass_=b5 == [msg2]); out["report_on_other_manifest"] = dict(problems=b6, pass_=b6 == [msg2])
    t_ = copy.deepcopy(man); t_["runtime"]["guards"]["block_ceiling_s"] = 3600.0; b_ = lp_(t_); out["changed_runtime"] = dict(problems=b_, pass_="runtime configuration differs from the manifest" in b_)
    t_ = copy.deepcopy(man); t_["phase"] = "base"; b_ = lp_(t_); out["manifest_of_the_other_phase"] = dict(problems=b_, pass_="manifest belongs to another phase or block" in b_)
    cur = dict(pn); cur["manuscript/code/ping/extra.py"] = "1" * 64; b_ = lp_(pins_now=cur); out["unpinned_source"] = dict(problems=b_, pass_=any(p.startswith("unpinned source") for p in b_))
    b_ = launch_problems(phase, man, qp, pn, rpn, launcher_sha="4" * 64); out["witnesses_bound_to_launcher"] = dict(problems=b_, pass_=any("coordinator witnesses" in p for p in b_))
    led = [dict(kind="block_open", release="w")]; out["duplicate_launch"] = dict(pass_=bool(td.duplicate_launch(led, "w") and not td.duplicate_launch(led, "v")))
    q2 = copy.deepcopy(json.load(open(qp))); q2["queue"][0], q2["queue"][1] = q2["queue"][1], q2["queue"][0]; q3 = copy.deepcopy(json.load(open(qp))); q3["queue"][-1]["field"]["tonic"]["v_mv"] = 96.0
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcssweep_queue_") as tmp:                                           # a queue in another order, or with another level, is not the planned queue
        rows_ = {}
        for nm, q_ in (("queue_in_another_order", q2), ("queue_with_another_level", q3)):
            p_ = os.path.join(tmp, nm + ".json"); json.dump(q_, open(p_, "w"), indent=1, default=str); b_ = launch_problems(phase, dict(man, queue_sha256=rc.sha(p_)), p_, pn, rpn, need_witness=False)
            rows_[nm] = dict(problems=b_, pass_="queue differs from the rebuilt cases" in b_)
    out["altered_queue"] = dict(rows_, pass_=bool(all(r_["pass_"] for r_ in rows_.values())))
    ck = json.load(open(os.path.join(OUT, "checks.json"))); fx = json.load(open(os.path.join(OUT, "fixture.json"))); wsha = rc.sha(os.path.join(HERE, "r1_tdcssweep.py"))
    out["worker_driver_unchanged"] = dict(sha256=wsha, checks_driver=ck.get("driver_sha256"), fixture_driver=fx.get("driver_sha256"), checks_pins_current=bool(ck.get("pins") == pn), fixture_pins_current=bool(fx.get("pins") == pn),
                                          pass_=bool(wsha == ck.get("driver_sha256") == fx.get("driver_sha256") == man.get("driver_sha256") and ck.get("pins") == pn and fx.get("pins") == pn and ck.get("pass_all") and fx.get("pass_all")))
    aw = json.load(open(os.path.join(rc.ROOT, ACCEPTED_WITNESSES)))
    out["coordinator_unchanged"] = dict(file=COORDINATOR, sha256=csha, reviewed_sha256=COORDINATOR_SHA, accepted_witnesses=ACCEPTED_WITNESSES, accepted_witnesses_sha256=rc.sha(os.path.join(rc.ROOT, ACCEPTED_WITNESSES)),
                                        accepted_witnesses_launcher=aw.get("launcher_sha256"), schedule_defaults={k: v.default for k, v in inspect.signature(dr.schedule).parameters.items()
                                                                                                                 if k in ("workers", "stagger_s", "mem_start2", "mem_run", "worker_ceiling_gb", "sum_ceiling_gb", "poll_s", "kill_wait_s", "accept_grace_s", "gate_timeout_s")},
                                        pass_=bool(csha == COORDINATOR_SHA == aw.get("launcher_sha256") and aw.get("pass_all")))
    prev = dd.schedule; dd.schedule = dr.schedule                               # the seventeen witnesses of r1_tdcsdose, unchanged, on the reviewed coordinator
    try:
        out["coordinator_17"] = dd.scheduler_witnesses()
    finally:
        dd.schedule = prev
    out["gate_and_failure"] = dr.gate_and_failure_witnesses()
    out["acceptance_and_identity"] = acceptance_witnesses(OUT)
    out["pass_all"] = bool(all(v["pass_"] for k, v in out.items() if isinstance(v, dict) and "pass_" in v) and all(v["pass_"] for v in out["coordinator_17"].values()) and all(v["pass_"] for v in out["gate_and_failure"].values())
                           and len(out["acceptance_and_identity"]) == len(fixture_levels()) * len(ex.ICS) and all(v["pass_"] for v in out["acceptance_and_identity"].values()))
    json.dump(out, open(os.path.join(OUT, "run_witnesses.json"), "w"), indent=1, default=str)
    print(json.dumps({k: (v.get("pass_") if isinstance(v, dict) and "pass_" in v else {kk: vv["pass_"] for kk, vv in v.items()} if k in ("coordinator_17", "gate_and_failure", "acceptance_and_identity") else v) for k, v in out.items()}, indent=1))
    print("pass_all", out["pass_all"]); return out


# ------------------------------------------------------------------ production --------------------------------------------------------
def run_main(phase, release, queue_sha):
    """Production block after Kaiti's technical pin: the launch gate, then r1_tdcsdose_run.run_block with its reviewed guards and the four-hour shared deadline."""
    ex.configure(phase); OUT = ex.OUT[phase]
    man = json.load(open(os.path.join(OUT, "manifest.json"))); qp = os.path.join(OUT, "queue.json"); cases = json.load(open(qp))["queue"]
    bad = launch_problems(phase, man, qp) + ([] if queue_sha == man["queue_sha256"] == rc.sha(qp) else ["queue hash differs from the pinned hash"])
    workers = td.other_workers()
    if workers:
        bad.append(f"other simulation workers running: {workers}")
    lp = os.path.join(OUT, "ledger.json")
    if os.path.exists(lp) and td.duplicate_launch(json.load(open(lp))["rows"], release):
        bad.append("duplicate launch")
    if bad:
        raise RuntimeError("launch refused: " + "; ".join(bad))
    ledger = rs.Ledger(lp); t0 = time.time(); deadline = t0 + BLOCK_CEILING_S; need = max(dd.MIN_FREE_GB, max(v["scratch_gb"] for v in td.requirements().values()) + dd.MARGIN_GB); jobs = []
    for d in ("cases", "logs"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    for c in cases:
        c = dict(c, release=release); cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if os.path.exists(cp) and json.dumps(json.load(open(cp)), sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(c, default=str)), sort_keys=True):
            raise RuntimeError(f"existing case file differs: {cp}")
        json.dump(c, open(cp, "w"), indent=1, default=str)
        jobs.append(dict(id=c["id"], case=c, cp=cp, cmd=[sys.executable, os.path.join(HERE, "r1_tdcssweep.py"), "record", cp], log=os.path.join(OUT, "logs", c["id"] + ".log")))
    try:
        lvl0 = dd.mem_level()
    except Exception:
        lvl0 = None
    open_row = dict(kind="block_open", block=f"fit_{ex.BLOCK}", phase=phase, release=release, queue_sha=queue_sha, manifest_sha=rc.sha(os.path.join(OUT, "manifest.json")), pins=man["pins"], report_pins=man["report_pins"],
                    launcher=LAUNCHER, launcher_sha256=man["launcher_sha256"], coordinator=COORDINATOR, coordinator_sha256=COORDINATOR_SHA, t0=t0, t_end=deadline, workers=dr.WORKERS, runtime=RUNTIME, memory_level=lvl0,
                    free_gb_required_per_record=need, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), free_gb=s3b.free_gb())
    def gate(j, n):
        free = s3b.free_gb(); pn = ex.pins(phase); pb = [k for k in man["pins"] if pn.get(k) != man["pins"][k]] + [k for k in pn if k not in man["pins"]]; rpn = report_pins()
        return (f"sources changed: {pb}" if pb else None) or ("launcher changed" if rc.sha(os.path.abspath(__file__)) != man["launcher_sha256"] else None) \
            or ("coordinator changed" if rc.sha(os.path.join(HERE, "r1_tdcsdose_run.py")) != COORDINATOR_SHA else None) or ("report changed" if rpn != man["report_pins"] else None) \
            or ("deadline" if time.time() + EST_RECORD_S > deadline else None) or (f"free disk {free:.1f} GB below {need * (n + 1):.1f} GB" if free < need * (n + 1) else None)
    def on_start(j, n, lvl):
        ledger.add(kind="job_start", job=j["id"], t0=time.time(), free_gb=s3b.free_gb(), case_sha=rc.sha(j["cp"]), concurrent=n + 1, memory_level=lvl)
    def on_done(j, code, rss, breach, ts):
        rp = os.path.join(OUT, "results", j["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"exit {code}")
        ok, pr = ex.accept(j["case"], res, OUT, code, breach); de = res.get("diagnostic_export") or {}; sx = res.get("spectral_export") or {}; sg = res.get("stage_inputs") or {}; sh = res.get("shadow_state") or {}
        return ok, pr, dict(kind="job_done" if ok else "job_failed", job=j["id"], wall_s=time.time() - ts, exit_code=code, rss_monitor_max_gb=rss, breach=breach, problems=pr, npz_sha256=res.get("npz_sha256"),
                            diagnostic_export_sha256=de.get("sha256"), diagnostic_export_bytes=de.get("bytes"), diagnostic_export_sidecar_sha256=de.get("sidecar_sha256"),
                            spectral_export_sha256=sx.get("sha256"), spectral_export_bytes=sx.get("bytes"), spectral_export_sidecar_sha256=sx.get("sidecar_sha256"), upper_line_applicable=[r_["applicability"]["applicable"] for r_ in (sx.get("target") or [])], gamma_frequency_assessed=[r_["rate_gamma"]["assessed"] for r_ in (sx.get("target") or [])], tonic_level_mv=(res.get("tonic") or {}).get("v_mv"),
                            stage_inputs_sha256=sg.get("sha256"), stage_inputs_bytes=sg.get("bytes"), stage_inputs_sidecar_sha256=sg.get("sidecar_sha256"), shadow_chain_sha256=sh.get("chain_sha256"),
                            tonic_input_target=(res.get("kernel_boundary") or {}).get("par_target"), witnesses=res.get("witnesses"), timings_s=res.get("timings_s"), rss_now_gb=res.get("rss_now_gb"), retention=res.get("retention"),
                            free_gb_after=s3b.free_gb())
    st, stopped = dr.run_block(ledger, open_row, jobs, deadline, gate, on_start, on_done)
    return 1 if stopped else 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""; ph = sys.argv[2] if len(sys.argv) > 2 else ""
    if cmd not in ("plan", "witness", "run") or ph not in ex.PHASES:
        raise SystemExit(__doc__)
    if cmd == "plan":
        plan_main(ph)
    elif cmd == "witness":
        witness_main(ph)
    else:
        sys.exit(run_main(ph, sys.argv[3], sys.argv[4]))
