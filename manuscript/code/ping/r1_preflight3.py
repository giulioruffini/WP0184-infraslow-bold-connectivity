"""TN0486 R1 Stage 0, part 3: Stage-1 driver corrections after Kaiti's review (83ed962).

Fixtures (committed before the single execution): waveform alignment with positive/negative shifts and a common
first/quadratic alignment; decision table with failed and unassessed native criteria at 0.25 and 0.0625 ms; the guarded
launcher end to end with a mocked integrator (success, exhausted processing/elapsed/output caps, a pin change, a
post-allocation analysis exception, a manifest mismatch); the fixed-chart probe comparator (zero-input and linear limits,
pulse timing, inversion residual); complete-cycle mean; stable-mode residual; one real isolated case through the
segmented run_case and its archive expectations; store regressions affected by the numeric metadata tolerance.
Remaining Stage-0 allowance: native82 15.838 s, linear82 15.88875 s, isolated 89.375 s.

    ../.venv/bin/python r1_preflight3.py        # writes notes/2026-10-17_klaus_R1/stage0c/
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import copy, json, platform, shutil, sys, tempfile, time
import numpy as np
import scipy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nodes, network82_calib as cal  # noqa: E402
import r1_core as rc, r1_observe as ro, r1_store as rs, r1_queue as rq, r1_stage1 as s1  # noqa: E402

OUT = os.path.join(rc.OUT, "stage0c_run2")              # run 1 (stage0c/) failed L1, L4, L5, P7; see stage0c/FAILURE.md
ACCEPTED = os.path.join(rc.OUT, "stage0b", "stage0b_preflight.json")
REMAIN = dict(native_82_s=15.838, linear_82_s=15.88875, isolated_s=86.875)  # after run 1 (2.5 isolated s)
SIM = dict(native_82_s=0.0, linear_82_s=0.0, isolated_s=0.0)
TOL = dict(exact=0.0, align=1e-12, limit_rel=1e-8, mean_rel=1e-6, resid=1e-12, meta_rel=1e-12)
CAPS = dict(processing_s=21600.0, elapsed_s=14400.0, summary_reserve_s=1800.0, rss_bytes=36e9, output_bytes=8e9, scratch_bytes=24e9, workers=2)
LEDGER = []
SOURCE_FILES = ["r1_core.py", "r1_observe.py", "r1_store.py", "r1_queue.py", "r1_stage1.py", "r1_preflight3.py", "nodes.py", "normal_form.py",
                "network_fields.py", "network82.py", "network82_overnight.py", "network82_het.py", "network_compare.py", "noise_compare.py",
                "sampler_nb.py", "network_full.py", "network82_auto.py", "hemodynamics.py", "network82_calib.py", "receptor_crosswalk_scale033.csv"]


def pins():
    p = {f"manuscript/code/ping/{f}": rc.sha(os.path.join(HERE, f)) for f in SOURCE_FILES}
    for path in (rc.RELEASE_MD, rc.RELEASE_JSON, rc.SPEC, rc.ATLAS, cal.ov.PET, cal.ov.LABELS,
                 os.path.join(HERE, "..", "data", "sc_enigma82", "strucMatrix_with_sctx.csv")):
        p[os.path.relpath(path, rc.ROOT)] = rc.sha(path)
    return p


def check(cid, value, tol, formula, **extra):
    fin = bool(np.isfinite(value)); ok = bool(fin and value <= tol)
    LEDGER.append(dict(id=cid, formula=formula, value=float(value) if fin else None, tolerance=tol, passed=ok, **extra))
    return ok


def flag(cid, cond, formula, **extra):
    return check(cid, 0.0 if cond else 1.0, TOL["exact"], formula, **extra)


def charge(kind, s):
    SIM[kind] += s
    if SIM[kind] > REMAIN[kind] + 1e-9:
        raise RuntimeError(f"Stage-0 {kind} allowance exceeded")


# ------------------------------------------------------------------ alignment and decision ------
def alignment_fixtures():
    th = 2 * np.pi * (np.arange(s1.NTHETA) + 0.5) / s1.NTHETA
    wr = lambda t: 0.5 + 0.05 * np.cos(t) + 0.02 * np.sin(2 * t + 0.3) + 0.01 * np.cos(3 * t - 1.1)
    errs = []
    for phi in (0.37, -0.37, 1.3, -2.2):
        w = wr(th + phi)
        est = s1.phase_shift(wr(th), w)
        errs.append(abs(np.angle(np.exp(1j * (est - phi)))))
        errs.append(float(np.max(np.abs(s1.shift(w, est) - wr(th)))))
    check("A1_alignment_shifts", max(errs), TOL["align"], "phase_shift recovers +-0.37, 1.3, -2.2 rad and shift() undoes it for a three-harmonic waveform")
    r1 = 0.5 + 0.05 * np.cos(th); r2 = r1 + 0.004 + 0.012 * np.cos(2 * th + 0.4)
    phi = 0.9; wf = 0.5 + 0.004 + 0.05 * np.cos(th + phi) + 0.012 * np.cos(2 * (th + phi) + 0.4)
    ph = s1.phase_shift(wf, r1)
    check("A2_common_alignment", float(np.max(np.abs(s1.shift(r2, ph) - wf))), TOL["align"],
          "one phase from the first-order map aligns the quadratic map to a shifted native waveform (no amplitude/offset fit)")


def _fake_cycle(mu, a, d, **over):
    r = dict(id=f"s1_cycle_mu{mu:+g}_amp{a:g}R_dt{d}ms", settled=True, carrier_ok=True, range=dict(ok=True, nneg=0, nhigh=0),
             blocks=[dict(mean=0.5, rms=0.03, ptp=0.1, zeta_rms=0.3, freq=dict(status="ok", f_cross_hz=40.1))] * 4,
             freq_40_60=dict(status="ok", period_s=1 / 40.1, f_cross_hz=40.1), cycle_mean=dict(value=0.5, agree=True))
    r.update(over); return r


def _fake_ring(mu, a, d, **over):
    r = dict(id=f"s1_ring_mu{mu:+g}_amp{a:g}R1_dt{d}ms", fit=dict(status="ok", decay=-mu, f_hz=39.5), carrier_ok=True, returned=True,
             range=dict(ok=True, nneg=0, nhigh=0))
    r.update(over); return r


def _table(mods):
    out = []
    for mu in rc.MU:
        for a in ((0.01, 2.0) if mu > 0 else (0.001, 0.3)):
            for d in ("0.5", "0.25", "0.0625"):
                o = mods.get((mu, a, d), {})
                out.append(_fake_cycle(mu, a, d, **o) if mu > 0 else _fake_ring(mu, a, d, **o))
    return out


def decision_fixtures():
    bad_range = dict(range=dict(ok=False, nneg=3, nhigh=0))
    t1 = s1.decide(_table({(4.0, 2.0, "0.25"): bad_range}))
    t2 = s1.decide(_table({(-4.0, 0.3, "0.0625"): bad_range}))
    t3 = s1.decide(_table({(-4.0, 0.3, "0.25"): dict(returned=False)}))
    t4 = s1.decide(_table({(4.0, 0.01, "0.5"): bad_range}))
    t5 = s1.decide(_table({(2.0, 2.0, "0.25"): dict(freq_40_60=dict(status="unassessed"), carrier_ok=False)}))
    flag("D1_range_violation_at_selection_step", t1["selected_positive"] == 2.0 and t1["table"]["4.0"]["native_qualified"] is False,
         "a negative-rate count at 0.25 ms disqualifies mu=+4")
    flag("D2_finest_step_range_violation", t2["selected_negative"] == -2.0 and t2["table"]["-4.0"]["native_qualified"] is False,
         "a range violation of the large ringdown at 0.0625 ms disqualifies mu=-4")
    flag("D3_failed_large_return", t3["selected_negative"] == -2.0 and t3["table"]["-4.0"]["native_qualified"] is False,
         "a failed large-displacement return at 0.25 ms disqualifies mu=-4")
    flag("D4_half_ms_diagnostic_only", t4["selected_positive"] == 4.0, "a 0.5-ms range problem is diagnostic and does not change eligibility")
    flag("D5_unassessed_distinct", t5["table"]["2.0"]["native_qualified"] is None and t5["selected_positive"] == 4.0,
         "an unassessed 0.25-ms carrier makes mu=+2 unassessed (None), distinct from failed")


# ------------------------------------------------------------------ launcher end to end ----------
def _mock_run(c, S, x0):
    """Synthetic record with the exact expected schema and the independently expected filter initialization."""
    sch = s1.expected_schema(c); rng = np.random.Generator(np.random.PCG64(6001))
    arr = {k: (rng.standard_normal(v["shape"]) * 0.01 + (0.5 if k != "zp" else 0)).astype(v["dtype"]) for k, v in sch.items()}
    fi = s1.expected_filter_init(x0, c["dt"])
    return dict(r=arr["r"], zp=arr["zp"] + 0.1, raw=arr["raw"], raw_t0=s1.raw_t0(c), states=arr["states"], final=np.asarray(x0, float),
                x0=np.asarray(x0, float), filter_init=fi, filter_final=fi, rmin=0.4, rmax=0.6, pvmin=0.1, pvmax=1.0, nneg=0, nhigh=0)


def _mock_analyze(c, res, S):
    return dict(id=c["id"], kind=c["kind"], mu=c["mu"], dt=c["dt"])


def _raise_analyze(c, res, S):
    raise RuntimeError("synthetic analysis failure after archiving")


def launcher_fixtures(accepted):
    only = {"s1_ring_mu-4_amp0.001R1_dt0.25ms", "s1_ring_mu-4_amp0.001R1_dt0.0625ms"}
    tmp = tempfile.mkdtemp(prefix="r1_s0c_")
    try:
        def run(name, caps=CAPS, pins_fn=pins, analyze_fn=_mock_analyze, acc=accepted):
            led = os.path.join(tmp, name + "_ledger.json"); od = os.path.join(tmp, name)
            t0 = time.time()
            out = s1.launch(caps, led, acc, pins_fn, f"test-{name}", out_dir=od, run_fn=_mock_run, analyze_fn=analyze_fn, only=only)
            wall = time.time() - t0
            L = rs.Ledger(led); rec = json.load(open(os.path.join(od, "stage1_launch_record.json"))) if os.path.exists(os.path.join(od, "stage1_launch_record.json")) else None
            return out, L, rec, wall, od
        out, L, rec, wall, od = run("ok")
        kinds = [r["kind"] for r in L.rows]; jobs = [r.get("job") for r in L.rows if r["kind"] == "job_done"]
        flag("L1_success_end_to_end", out["status"] == "ok" and kinds[0] == "stage_open" and kinds[-1] == "stage_interval"
             and jobs[:4] == ["setup", "s1_ring_mu-4_amp0.001R1_dt0.25ms", "s1_ring_mu-4_amp0.001R1_dt0.0625ms", "decision"]
             and abs(L.processing_s() - rec["wall_s"]) < 1e-6 and L.output_bytes() > 0 and os.path.exists(os.path.join(od, "stage1_manifest.json")),
             "two mocked cases: manifest, archives validated on reload, per-case and overhead charges equal the stage wall, interval closed",
             processing_s=L.processing_s(), stage_wall_s=rec["wall_s"], output_bytes=L.output_bytes())
        o2, L2, r2, _, od2 = run("proc_cap", caps=dict(CAPS, processing_s=CAPS["summary_reserve_s"] + 0.5))
        flag("L2_processing_cap_refused", o2["status"] == "failed" and "processing cap" in o2["error"] and not os.path.exists(os.path.join(od2, "records"))
             and L2.rows[-1]["kind"] == "stage_interval" and r2["status"] == "failed", "an exhausted processing cap refuses before any case; interval and record closed")
        o3, L3, _, _, _ = run("elapsed_cap", caps=dict(CAPS, elapsed_s=0.0, summary_reserve_s=0.0))
        o4, L4, _, _, od4 = run("output_cap", caps=dict(CAPS, output_bytes=1.0))
        flag("L3_elapsed_and_output_caps_refused", o3["status"] == "failed" and "elapsed cap" in o3["error"] and o4["status"] == "failed"
             and "output cap" in o4["error"] and not os.path.exists(os.path.join(od4, "records")),
             "zero elapsed cap and a one-byte output cap refuse before writing records")
        calls = {"n": 0}
        def drifting_pins():
            calls["n"] += 1; p = pins()
            if calls["n"] > 3:
                p = dict(p); p["manuscript/code/ping/r1_stage1.py"] = "0" * 64
            return p
        o5, L5, r5, _, _ = run("pin_change", pins_fn=drifting_pins)
        fr = [r for r in L5.rows if r["kind"] == "job_failed"]
        flag("L4_pin_change_stops", o5["status"] == "failed" and "pin mismatch" in o5["error"] and len(fr) == 1 and fr[0]["charged_s"] > 0
             and L5.rows[-1]["kind"] == "stage_interval", "a source pin changing mid-stage raises at the next guard; failure charged and interval closed",
             failed_job=fr[0]["job"] if fr else None)
        o6, L6, r6, w6, _ = run("post_alloc", analyze_fn=_raise_analyze)
        fr6 = [r for r in L6.rows if r["kind"] == "job_failed"]
        flag("L5_post_allocation_exception", o6["status"] == "failed" and len(fr6) == 1 and fr6[0]["output_bytes"] > 0 and fr6[0]["charged_s"] > 0
             and abs(L6.processing_s() - r6["wall_s"]) < 1e-6 and L6.rows[-1]["kind"] == "stage_interval",
             "an analysis exception after archiving is charged with its allocated bytes; total charge equals the stage wall",
             allocated=fr6[0]["output_bytes"] if fr6 else None)
        bad = copy.deepcopy(accepted); bad[0]["x0"] = "0" * 64
        o7, L7, _, _, od7 = run("manifest_mismatch", acc=bad)
        flag("L6_manifest_mismatch_refused", o7["status"] == "failed" and "accepted preflight manifest" in o7["error"] and not os.path.exists(os.path.join(od7, "records")),
             "an initial-state hash differing from the accepted preflight manifest stops before any case")
    finally:
        shutil.rmtree(tmp)


# ------------------------------------------------------------------ probe comparator and estimators
def probe_and_estimator_fixtures(S):
    flag("P1_pulse_timing", list(s1.pulse([4.999, 5.0, 9.999, 10.0], 2.0)) == [0.0, 2.0, 2.0, 0.0], "input on [5, 10) by left endpoint")
    mu = 2.0; R = S["R"][mu]; c = dict(kind="probe", mu=mu, sign=1, dt=6.25e-5, T=20.0, delta_I=0.0)
    s1.probe_sl_prediction(S, c, None, z0=R + 0j)
    check("P2_zero_input_limit_cycle", abs(abs(s1.probe_sl_prediction.last_final_z) - R) / R, TOL["limit_rel"], "zero input keeps |z| = R on the cubic limit cycle")
    S0 = dict(S, hc=dict(S["hc"], c1=0j)); P = S["pts"][-2.0]; dI = 0.3
    c2 = dict(kind="probe", mu=-2.0, sign=1, dt=6.25e-5, T=10.0, delta_I=dI)
    s1.probe_sl_prediction(S0, c2, None, z0=0j, T=10.0)
    z_exact = P["pkb"] * dI * (np.exp(P["lam"] * 5.0) - 1) / P["lam"]
    check("P3_linear_limit", abs(s1.probe_sl_prediction.last_final_z - z_exact) / abs(z_exact), TOL["limit_rel"], "c1 = 0, z0 = 0: z(10 s) = p^H k b dI (e^{5 lam} - 1)/lam")
    t, rf, rcr = s1.probe_linear_prediction(S, dict(kind="probe", mu=-2.0, delta_I=0.0))
    flag("P4_linear_prediction_zero_input", np.all(rf == P["r"]) and np.all(rcr == P["r"]), "zero input keeps the full and critical predictions at r*")
    inv = {}
    for amp in (0.05, 0.2):
        z = amp * S["R"][4.0] * np.exp(0.7j); Q = S["pts"][4.0]
        x = Q["x"] + 2 * np.real(Q["q"] * z) + S["hc"]["h11"] * abs(z) ** 2 + np.real(S["hc"]["h20"] * z ** 2)
        z0, res = s1.invert_projection(S, 4.0, x)
        inv[str(amp)] = dict(z_err_rel=abs(z0 - z) / abs(z), reconstruction_residual_rel=res)
    LEDGER.append(dict(id="P5_inversion_diagnostic", passed=True, recorded=inv, formula="second-order inversion error and residual (recorded, no threshold)"))
    dt = 6.25e-5; t = 40.0 + (np.arange(rc.steps(20.0, dt)) + 1) * dt; f = 40.2
    t = (40.0 - dt) + (np.arange(rc.steps(20.0, dt)) + 1) * dt                  # first sample at 40.000 s (raw_t0 convention)
    raw = 0.5 + 0.05 * np.cos(2 * np.pi * f * t) + 0.01 * np.cos(4 * np.pi * f * t + 0.4)
    cf = s1._carrier(raw, 40.0 - dt, dt, 40.0, 60.0, None)
    cm = s1.cycle_mean(raw, 40.0 - dt, dt, cf)
    _, const, _, _ = s1.harmonic_fit(raw, 40.0 - dt, dt, 40.0, 60.0, cf["period_s"], cf["first_s"])
    flag("P6b_raw_time_convention", abs(t[0] - 40.0) < 1e-12 and s1.raw_t0(dict(kind="cycle", dt=dt)) == 40.0 - dt
         and s1.raw_count(dict(kind="cycle", dt=dt)) == raw.size, "cycle raw samples start at 40.000 s and count 20 s / dt")
    check("P6_complete_cycle_mean", max(abs(cm - 0.5), abs(const - 0.5)) / 0.5, TOL["mean_rel"], "complete-cycle mean and harmonic constant of a 0.5-mean cycle")
    Q = S["pts"][-1.0]; zz = 0.01 * np.exp(1j * np.linspace(0, 6, 7))
    st = Q["x"][None, :] + 2 * np.real(zz[:, None] * Q["q"][None, :])
    check("P7_stable_residual_zero", float(s1.stable_residual(st, S, -1.0).max()) / float(np.linalg.norm(Q["x"])), TOL["resid"],
          "states on the critical plane have zero stable-mode residual, relative to |x*| (run 1 divided by the 0.01 displacement, below the rounding scale of x)")


def real_case_fixture(S, cases):
    """One real isolated case through the segmented run_case (2.5 s): schema, filter-init expectation, archive round trip."""
    c = next(x for x in cases if x["id"] == "s1_ring_mu-4_amp0.001R1_dt0.25ms")
    t0 = time.time(); res = s1.run_case(c, S, np.array(c["x0"])); wall = time.time() - t0; charge("isolated_s", c["T"])
    tmp = tempfile.mkdtemp(prefix="r1_s0c_real_")
    try:
        base = os.path.join(tmp, "rec"); ident = dict(case=c["id"])
        emeta = dict(filter_init=s1.expected_filter_init(c["x0"], c["dt"]).tolist())
        rs.save_archive(base, ident, s1.archive_arrays(res), s1.expected_schema(c), dict(filter_init=np.asarray(res["filter_init"]).tolist()), emeta)
        rs.load_archive(base, ident, s1.expected_schema(c), emeta)
        ok_arch = True
    except Exception as e:
        ok_arch = repr(e)
    finally:
        shutil.rmtree(tmp)
    a = s1.analyze(c, res, S)
    flag("R1_real_case_segmented_archive", ok_arch is True and np.array_equal(res["states"][0], np.array(c["x0"])) and a["fit"]["status"] in ("ok", "unassessed"),
         "real mu=-4 small ringdown at 0.25 ms through run_case: expected schema, independent filter init, archive round trip, analysis",
         archive=ok_arch, fit=a["fit"], stable_residual=a["stable_mode_residual"], wall_s=wall)
    return dict(run_case_wall_s=wall, simulated_s=c["T"], steps=rc.steps(c["T"], c["dt"]), per_step_s=wall / rc.steps(c["T"], c["dt"]))


def store_regressions():
    tmp = tempfile.mkdtemp(prefix="r1_s0c_store_")
    try:
        exp = dict(a=dict(shape=[2, 3], dtype="float64")); ident = dict(case="x")
        base = os.path.join(tmp, "r"); rs.save_archive(base, ident, dict(a=np.zeros((2, 3))), exp, dict(filter_init=[0.5, 0.5]), dict(filter_init=[0.5, 0.5]))
        e1 = _raises(lambda: rs.load_archive(base, ident, exp, dict(filter_init=[999.0, 999.0])))
        e2 = not _raises(lambda: rs.load_archive(base, ident, exp, dict(filter_init=[0.5 * (1 + 1e-15), 0.5])))
        e3 = _raises(lambda: rs.load_archive(base, ident, exp, dict(filter_init=[0.5 * (1 + 1e-9), 0.5])))
        flag("S1_meta_tolerance", e1 and e2 and e3, "metadata: 999 edit and a 1e-9 relative change rejected; a 1e-15 rounding difference accepted")
    finally:
        shutil.rmtree(tmp)


def _raises(fn):
    try:
        fn()
    except ValueError:
        return True
    return False


def main():
    t_wall, t_cpu = time.time(), time.process_time()
    if os.path.exists(OUT) and os.listdir(OUT):
        raise SystemExit(f"refusing to run: {OUT} is not empty")
    os.makedirs(OUT, exist_ok=True)
    threads = rs.enforce_threads(); p0 = pins()
    commit = os.popen(f"git -C '{rc.ROOT}' rev-parse HEAD").read().strip()
    dirty = os.popen(f"git -C '{rc.ROOT}' status --porcelain manuscript/code/ping/r1_*.py").read().strip()
    accepted = json.load(open(ACCEPTED))["stage1_manifest"]
    ph = {}
    t0 = time.time(); alignment_fixtures(); decision_fixtures(); ph["alignment_decision_s"] = time.time() - t0
    t0 = time.time(); launcher_fixtures(accepted); ph["launcher_s"] = time.time() - t0
    S = s1.setup(); cases = s1.manifest(S)
    t0 = time.time(); probe_and_estimator_fixtures(S); ph["probe_estimators_s"] = time.time() - t0
    t0 = time.time(); real = real_case_fixture(S, cases); ph["real_case_s"] = time.time() - t0
    t0 = time.time(); store_regressions(); ph["store_s"] = time.time() - t0
    steps_total = sum(rc.steps(c["T"], c["dt"]) for c in rq.stage1())
    stage1_forecast = dict(integration_s=steps_total * real["per_step_s"] * 1.2, analysis_s=60 * 2.0, archive_s=60 * 0.5,
                           total_s=steps_total * real["per_step_s"] * 1.2 + 150.0,
                           output_bytes=sum(s1.expected_bytes(c) for c in cases), cap_s=s1.STAGE_CAP_S)
    stage1_forecast["fits_stage_cap"] = stage1_forecast["total_s"] <= s1.STAGE_CAP_S
    p1 = pins()
    flag("P0_pins_unchanged", p0 == p1, "all source/input hashes equal before and after")
    passed = all(c["passed"] for c in LEDGER)
    rec = dict(release="37d2cc7", review="83ed962", code_commit=commit, code_dirty=bool(dirty), threads=threads, tolerances=TOL, simulated=SIM,
               remaining_allowance_before=REMAIN, checks=LEDGER, n_checks=len(LEDGER), n_failed=sum(not c["passed"] for c in LEDGER), pass_all=passed,
               real_case=real, stage1_forecast=stage1_forecast, phases=ph, pins=p0,
               environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform()),
               cost=dict(wall_s=time.time() - t_wall, cpu_s=time.process_time() - t_cpu, peak_rss_bytes=rs.rss_bytes()))
    with open(os.path.join(OUT, "stage0c_preflight.json"), "x") as fh:
        json.dump(rec, fh, indent=1, allow_nan=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else (repr(o) if isinstance(o, complex) else str(o)))
    print(json.dumps(dict(pass_all=passed, failed=[c["id"] for c in LEDGER if not c["passed"]], simulated=SIM, stage1_forecast=stage1_forecast,
                          cost=rec["cost"]), indent=1, default=str))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
