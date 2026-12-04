"""Complementary transmission experiment (K's high-pass/low-pass proposal; Kaiti's notes/2026-10-22_kaiti_fast_input/complementary_spec.md,
967e2a7). Prepared, not released. Uses the r1_q2fast kernel and worker (four 5-Hz low-pass sections, float64 delivered-y record,
streamed Welch spectra) with three arms per IC:

    native   total input p + G W (r - m)                 exact bypass
    lpass    p + G W L4[r - m]                            = pbar + G W L4[z], delivered b + L4[z]
    hpass    p + G W (d - q4 + (b - m)),  d = r - m       = pbar + G W H[z],  delivered b + H[z],  H = 1 - L4

with z = r - b, pbar = p + G W (b - m), and b the frozen native sender mean of the paired T13 archive (mean of rate_window[:, :, 0]
over the two equal 1000-s windows), pinned by hash. Onset as r1_q2onset: shadow filtering 0-400 s, cosine blend 400-600 s, full
filtering after; T = 3000 s, retained 600-3000 s, windows [1000, 2000) and [2000, 3000) s, normalization [1000, 3000) s absolute.
The delivered term (including the high-pass baseline) feeds the field and the observation X = 270 r + p + C alike. No clipping.

    ../.venv/bin/python r1_q2comp.py check       # executable checks (checks.json)
    ../.venv/bin/python r1_q2comp.py plan        # frozen means and the six-case queue (queue.json)
    ../.venv/bin/python r1_q2comp.py fixture     # compressed three-arm fixture at both ICs outside the project (fixture.json)
    ../.venv/bin/python r1_q2comp.py run <release-commit>
    ../.venv/bin/python r1_q2comp.py record <case.json>
"""
import glob, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import network_compare as nk
import r1_core as rc, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_variants as rv
import r1_q2 as q2, r1_q2iso as iso, r1_q2fast as fq

BLOCK = "q2comp"; OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_comp"); SCRATCH = os.path.join(rc.SCRATCH, "fit_q2comp")
SPEC = "967e2a7"; SPEC_NOTE = "notes/2026-10-22_kaiti_fast_input/complementary_spec.md"; KAITI_CHECK = os.path.join(rc.NOTES, "2026-10-22_kaiti_fast_input", "complementary_check.json")
ARM_ORDER = ("native", "hpass", "lpass"); PREFIX = "q2c"
HOURS_CEILING = 2.0; RSS_CEILING_GB = 40.0; RECORD_S_EST = 700.0


def H_tf(f):
    return 1.0 - fq.transfer(f, "lfast")


def frozen_mean(ic):
    na = iso.native_archive(ic); z = np.load(os.path.join(rc.ROOT, na["path"]))
    return np.asarray(z["rate_window"][:, :, 0], float).mean(axis=0), na


def mean_path(ic):
    return os.path.join(rc.NOTES, "2026-10-22_klaus_comp", "inputs", f"b_ic{ic}.npy")


def comp_cases(S=None, shadow_end=fq.SHADOW_END, ramp_end=fq.RAMP_END, t_total=fq.T_TOTAL, retain=fq.RETAIN, win_abs=fq.WIN_ABS, norm_abs=fq.NORM_ABS, ics=q2.ICS_Q2):
    cases, S, ch, ics_ = fq.fast_cases(S, shadow_end, ramp_end, t_total, retain, win_abs, norm_abs, ics)          # template identities (x0, chart, p, W, onset)
    out = []; tmpl = {(c["ic"], c["filter"]["arm"]): c for c in cases}
    for ic in ics:
        b, na = frozen_mean(ic)
        for arm in ARM_ORDER:
            c = json.loads(json.dumps(tmpl[(ic, "native")], default=str)); old = "q2fnative"
            c["id"] = c["id"].replace(old, f"{PREFIX}{arm}"); c["variant"] = f"{PREFIX}{arm}"; c["id_prefix"] = PREFIX; c["block"] = f"fit_{BLOCK}"
            c.update(variant_desc=fq.ARMS[arm]["desc"] + "; gradual onset", spec=SPEC, spec_notes=[SPEC_NOTE], task="Q2 complementary transmission", release=None)
            c["filter"] = dict(arm=arm, kind=fq.ARMS[arm]["kind"], n_states=fq.ARMS[arm]["ns"], pole_hz=fq.POLE_HZ, wc_rad_s=float(fq.WC),
                               sections="four low-pass sections dq/dt = wc (v - q); lpass delivers q4, hpass delivers d - q4 + (b - m); native exact bypass",
                               initialization="every state at d(0)", clocks="physical seconds", integration="joint RK4 with the neural states at all four stages")
            if arm == "hpass":
                c["filter"]["baseline"] = dict(file=os.path.relpath(mean_path(ic), rc.ROOT), sha=s3.sha_arr(b), source=na["path"], source_sha256=na["sha"],
                                               rule="mean(rate_window[:, :, 0], axis=0) over the two equal 1000-s windows of the paired T13 native record")
            out.append(c)
    return out, S, ch, ics_


# ------------------------------------------------------------------ checks -------------------------------------------
def checks_main():
    S = s3.setup(); N = S["net"]["N"]; dt = s3b.DT; W = np.asarray(S["net"]["W"], float); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, checks={})
    _, S, ch, ics = q2.q2_cases(S); x0 = ics[1401][0]; P = S["parent"]; p = rv.inputs_general(P["I"], 1, q2.BOV_Q2, q2.G_Q2, P["m"], S["net"])["p"]; m = P["m"]
    mv = np.broadcast_to(np.asarray(m, float), (N,)); modal = (ch["x_star"], ch["p"]); csr = S["net"]["csr"]; G = q2.G_Q2; T = 1.0; wins = ((0.25, 0.75),); ck = rc.steps(0.5, dt)
    # 1. frozen means: Kaiti's vectors bitwise, and the archived native mean incoming input reconstructed
    kc = json.load(open(KAITI_CHECK)); mm = {}
    for ic in q2.ICS_Q2:
        b, na = frozen_mean(ic); k = [x for x in kc["means"] if x["ic"] == ic][0]; z = np.load(os.path.join(rc.ROOT, na["path"]))
        err = float(np.max(np.abs(G * (W @ (b - mv)) - (z["delivered_mean"][2] - p))))
        mm[f"ic{ic}"] = dict(equals_kaiti_bitwise=bool(np.array_equal(b, np.array(k["sender_mean"]))), sha_equals_kaiti=s3.sha_arr(b) == k["sender_mean_sha256"], incoming_mean_max_abs_err=err,
                             b_min=float(b.min()), b_max=float(b.max()), b_minus_m_min=float((b - mv).min()), b_minus_m_max=float((b - mv).max()))
    mm["pass_"] = bool(all(v["equals_kaiti_bitwise"] and v["sha_equals_kaiti"] and v["incoming_mean_max_abs_err"] < 1e-10 for v in mm.values() if isinstance(v, dict)))
    out["checks"]["frozen_means"] = mm
    b1401 = frozen_mean(1401)[0]; bo = b1401 - mv
    # 2. high-pass section response against 1 - L4 (bo = 0), low-pass as before; constant behavior
    rows = []
    for f in (0.01, 0.1, 1.0, 2.0, 3.23, 5.0, 10.0, 30.0, 41.0, 82.0, 200.0):
        t_set = 5.0; t_fit = max(3.0 / f, 1.0); y = fq._filter_sine_fast(1.0, f, 0.0, t_set + t_fit, dt, 3, 4, fq.WC); t = dt * np.arange(1, y.size + 1); sel = t > t_set
        Hm = q2.fit_sine(y[sel], t[sel], f); Ha = complex(H_tf(f)); rows.append(dict(f_hz=f, measured=[Hm.real, Hm.imag], analytic=[Ha.real, Ha.imag], abs_err=abs(Hm - Ha), power=abs(Ha) ** 2))
    cst = dict(lpass_constant_c_bitwise=bool(np.array_equal(fq._filter_sine_fast(0.0, 1.0, 0.3, 5.0, dt, 1, 4, fq.WC), np.full(rc.steps(5.0, dt), 0.3))),
               hpass_constant_gives_baseline_bitwise=bool(np.array_equal(fq._filter_sine_fast(0.0, 1.0, 0.3, 5.0, dt, 3, 4, fq.WC, 0.07), np.full(rc.steps(5.0, dt), 0.07))))
    out["checks"]["hpass_response_and_constants"] = dict(rows=rows, max_abs_err=max(r["abs_err"] for r in rows), **cst, pass_=bool(max(r["abs_err"] for r in rows) < 1e-6 and all(cst.values())))
    # 3. shared-path complementarity on a real state: low + high = d + (b - m) at the same stage input and states
    o = fq.run_native_fast(x0, fq.q_init_fast(x0, m, "lpass"), p, G, m, dt, T, csr, "lpass", modal, 1000.0, 400.0, 600.0, chunk=ck)
    u = np.array([nk._sender(1, o["final"][i]) for i in range(N)]) - mv; lo = np.empty(N); hi = np.empty(N); dq = np.empty((N, 4))
    fq._fast_filter(u, o["Q_final"], 1, fq.WC, bo, lo, dq); fq._fast_filter(u, o["Q_final"], 3, fq.WC, bo, hi, dq)
    rec = lo + hi; ref = u + bo
    out["checks"]["shared_path_complementarity"] = dict(max_abs_err=float(np.max(np.abs(rec - ref))), scale=float(np.max(np.abs(ref))), delivered_rates_sum_minus_baseline_err=float(np.max(np.abs((mv + lo) + (mv + hi) - b1401 - (u + mv)))),
                                                        pass_=bool(np.max(np.abs(rec - ref)) < 1e-12 * max(1.0, float(np.max(np.abs(ref))))))
    # 4. native bypass: bitwise r1_q2 native (with a nonzero bo passed, which the native arm must ignore)
    nat = q2.run_native_q2(x0, q2.q_init(x0, m, 0), p, G, m, dt, T, csr, "native", modal, windows=wins, chunk=ck)
    fn = fq.run_native_fast(x0, fq.q_init_fast(x0, m, "native"), p, G, m, dt, T, csr, "native", modal, 500.0, 400.0, 600.0, windows=wins, chunk=ck, bo=bo)
    same = {k_: bool(np.array_equal(nat[k_], fn[k_])) for k_ in ("final", "filter_final", "fc_final", "c_last")}; same.update({k_: bool(np.array_equal(nat["mem"][k_], fn["mem"][k_])) for k_ in ("r", "zp", "raw", "c")})
    same["pass"] = all(same.values()); out["checks"]["native_bitwise_mid_ramp_with_baseline_present"] = same
    # 5. shadow: hpass and lpass neural trajectories bitwise native; states track
    for arm in ("hpass", "lpass"):
        o0 = fq.run_native_fast(x0, fq.q_init_fast(x0, m, arm), p, G, m, dt, T, csr, arm, modal, 0.0, 400.0, 600.0, windows=wins, chunk=ck, bo=bo)
        sh = {k_: bool(np.array_equal(nat[k_], o0[k_])) for k_ in ("final", "filter_final", "fc_final", "c_last")}; sh["r"] = bool(np.array_equal(nat["mem"]["r"], o0["mem"]["r"]))
        sh["states_track"] = bool(not np.array_equal(o0["Q_final"], fq.q_init_fast(x0, m, arm))); sh["pass"] = all(sh.values()); out["checks"][f"{arm}_shadow_bitwise_native"] = sh
    # 6. delivered witness (mid-ramp and full) for hpass, including the baseline; the stored C contains G W (b - m) at full intervention
    rows = {}
    for tag, tabs in (("mid_ramp", 500.0), ("full", 1000.0)):
        o = fq.run_native_fast(x0, fq.q_init_fast(x0, m, "hpass"), p, G, m, dt, T, csr, "hpass", modal, tabs, 400.0, 600.0, chunk=ck, bo=bo)
        u = np.array([nk._sender(1, o["final"][i]) for i in range(N)]) - mv; yf = np.empty(N); dq = np.empty((N, 4)); fq._fast_filter(u, o["Q_final"], 3, fq.WC, bo, yf, dq)
        al = float(fq._ramp(tabs + T, 400.0, 600.0)); yy = (1 - al) * u + al * yf; cc = G * (W @ yy)
        lo_ = np.empty(N); fq._fast_filter(u, o["Q_final"], 1, fq.WC, bo, lo_, dq)
        rows[tag] = dict(a=al, c_rel=float(np.max(np.abs(cc - o["c_last"])) / np.max(np.abs(cc))), y_last_equal=bool(np.array_equal(o["mem"]["y"][:, -1], yy)),
                         baseline_term_in_C_max_abs_err=(float(np.max(np.abs(o["c_last"] - G * (W @ (u - lo_)) - G * (W @ bo)))) if al == 1.0 else None), negative_delivered=int(o["acc"]["nnegtot"].sum()),
                         delivered_min=float((mv[:, None] + o["mem"]["y"]).min()))
    rows["pass_"] = bool(all(r["c_rel"] < 1e-12 and r["y_last_equal"] for r in rows.values() if isinstance(r, dict)) and rows["full"]["baseline_term_in_C_max_abs_err"] < 1e-9)
    out["checks"]["hpass_delivered_witness"] = rows
    # 7. segmentation bitwise mid-ramp (hpass)
    Qi = fq.q_init_fast(x0, m, "hpass"); ck2 = rc.steps(0.25, dt)
    a1 = fq.run_native_fast(x0, Qi, p, G, m, dt, 1.0, csr, "hpass", modal, 450.0, 400.0, 600.0, chunk=ck2, bo=bo)
    s1 = fq.run_native_fast(x0, Qi, p, G, m, dt, 0.5, csr, "hpass", modal, 450.0, 400.0, 600.0, chunk=ck2, bo=bo)
    s2 = fq.run_native_fast(s1["final"], s1["Q_final"], p, G, m, dt, 0.5, csr, "hpass", modal, 450.5, 400.0, 600.0, fst=s1["filter_final"], fc=s1["fc_final"], chunk=ck2, bo=bo)
    seg = dict(final=bool(np.array_equal(a1["final"], s2["final"])), Q=bool(np.array_equal(a1["Q_final"], s2["Q_final"])), y=bool(np.array_equal(a1["mem"]["y"], np.concatenate([s1["mem"]["y"], s2["mem"]["y"]], 1))))
    seg["pass"] = all(seg.values()); out["checks"]["hpass_segmentation_bitwise_mid_ramp"] = seg
    # 8. cases and worker baseline loading
    cases, _, _, _ = comp_cases(S); t13 = {c["ic"]: c for c in q2.q2_cases(S)[0] if c["filter"]["arm"] == "native"}
    bl_ok = all(np.array_equal(fq.baseline_offset(c, m, N), (frozen_mean(c["ic"])[0] - mv) if c["filter"]["arm"] == "hpass" else np.zeros(N)) for c in cases) if all(os.path.exists(mean_path(ic)) for ic in q2.ICS_Q2) else None
    out["checks"]["cases"] = dict(n=len(cases), ids=[c["id"] for c in cases], x0_equal_t13=[c["x0_sha"] == t13[c["ic"]]["x0_sha"] for c in cases], p_equal_t13=[c["p_sha"] == t13[c["ic"]]["p_sha"] for c in cases],
                                  worker_baseline_loading=bl_ok, pass_=bool(len(cases) == 6 and all(c["x0_sha"] == t13[c["ic"]]["x0_sha"] for c in cases) and bl_ok is not False))
    out["pass_all"] = bool(all(v.get("pass", v.get("pass_", False)) for v in out["checks"].values()))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "checks.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps({k: v.get("pass", v.get("pass_")) for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"])
    return out


# ------------------------------------------------------------------ plan, fixture, run --------------------------------
def write_means():
    os.makedirs(os.path.join(OUT, "inputs"), exist_ok=True); info = {}
    for ic in q2.ICS_Q2:
        b, na = frozen_mean(ic); pth = mean_path(ic)
        if os.path.exists(pth):
            if not np.array_equal(np.load(pth), b):
                raise RuntimeError(f"existing frozen mean differs: {pth}")
        else:
            np.save(pth, b)
        info[os.path.relpath(pth, rc.ROOT)] = dict(array_sha=s3.sha_arr(b), file_sha256=rc.sha(pth), source=na["path"], source_sha256=na["sha"])
    return info


def plan_main():
    files = write_means(); cases, S, ch, ics = comp_cases()
    man = dict(spec=SPEC, note=SPEC_NOTE, task="Q2 complementary transmission", release=None, onset=cases[0]["onset"], arms={a: fq.ARMS[a] for a in ARM_ORDER}, frozen_means=files,
               fast_measurement=cases[0]["fast_measurement"], y_record_dtype=np.dtype(fq.REC_DTYPE).name, workers=1, hours_ceiling=HOURS_CEILING, rss_ceiling_gb=RSS_CEILING_GB, record_s_estimate=RECORD_S_EST,
               cases=[dict(id=c["id"], arm=c["filter"]["arm"], ic=c["ic"], x0_sha=c["x0_sha"], chart_sha=c["chart_sha"], p_sha=c["p_sha"], W_sha=c["W_sha"], baseline=c["filter"].get("baseline")) for c in cases])
    with open(os.path.join(OUT, "queue.json"), "w") as fh:
        json.dump(dict(manifest=man, queue=cases), fh, indent=1, default=str)
    verify_queue(cases); print(json.dumps(man["cases"], indent=1)); print("queue verified"); return cases


def verify_queue(cases):
    fresh, _, _, _ = comp_cases()
    if len(cases) != 6 or any(json.dumps(a, sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(b, default=str)), sort_keys=True) for a, b in zip(cases, fresh)):
        raise RuntimeError("queue differs from the rebuilt six cases")
    return True


def fixture_main():
    """Compressed three-arm fixture at each IC outside the project (shadow 40 s, ramp 40-60 s, total 300 s, retained 240 s, windows
    [100, 200) and [200, 300) s absolute), full worker path, one process per record under the RSS monitor."""
    write_means(); fix = os.path.join(rc.SCRATCH, "fixture_q2comp"); os.makedirs(os.path.join(fix, "cases"), exist_ok=True)
    cases, _, _, _ = comp_cases(shadow_end=40.0, ramp_end=60.0, t_total=300.0, retain=240.0, win_abs=((100.0, 200.0), (200.0, 300.0)), norm_abs=(100.0, 300.0))
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1"); rows = []
    for c in cases:
        cp = os.path.join(fix, "cases", c["id"] + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str); t0 = time.time()
        pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record_fixture", cp, fix], cwd=HERE, env=env); rss = 0.0
        while pr.poll() is None:
            time.sleep(1); r = q2._rss_gb(pr.pid); rss = max(rss, r) if np.isfinite(r) else rss
        res = json.load(open(os.path.join(fix, "results", c["id"] + ".json")))
        row = {k: res.get(k) for k in ("id", "arm", "status", "error", "run_s", "fast_s", "analysis_s", "wall_s", "rss_after_phase_bytes", "scratch_bytes", "c_witness", "negative_delivered_rate_samples", "delivered_min", "common_normalization")}
        row.update(ic=c["ic"], rss_monitor_max_gb=rss, monitor_wall_s=time.time() - t0)
        if res["status"] != "ok":
            row["traceback"] = res.get("traceback", "")[-3000:]; rows.append(row); break
        z = np.load(os.path.join(fix, "records", c["id"] + ".npz")); st = []
        for w in range(2):
            cs = z["carrier_status"][w] == 0
            st.append(dict(rate_slow_median=float(np.median(z["bandpow"][w, 0, 1])), rate_band_medians=np.median(z["bandpow"][w, 0], axis=1).tolist(), env_slow_median=float(np.median(z["env_bandpow"][w, 1])),
                           drive_slow_median=float(np.median(z["bandpow"][w, 3, 1])), incoming_slow_median=float(np.median(z["bandpow"][w, 2, 1])),
                           carrier_median=float(np.median(z["f_cross"][w][cs])) if cs.any() else None, carrier_assessed=int(cs.sum()),
                           kuramoto_all=(None if z["kuramoto"][w][0] < 0 else float(z["kuramoto"][w][0])), kuramoto_valid=float(z["kuramoto"][w][1]), phase_valid=int(z["phase_valid"][w].sum()),
                           rate_mean_median=float(np.median(z["rate_window"][w, :, 0])), rate_rms_median=float(np.median(z["rate_window"][w, :, 1])), env_mean_median=float(np.median(z["env_mean"][w])),
                           delivered_mean_median=float(np.median(z["delivered_mean"][w])), fast_C_band_medians=np.median(z["fast_bandpow"][w, 2], axis=1).tolist(),
                           fast_rate_band_medians=np.median(z["fast_bandpow"][w, 0], axis=1).tolist(), neg_delivered=int(z["nnegdeliv"][w].sum())))
        row["windows"] = st; rows.append(row)
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, schedule="shadow 0-40 s, ramp 40-60 s, total 300 s, retained 240 s, windows [100, 200) and [200, 300) s absolute; ICs 1401 and 1402",
               note="compressed implementation fixture, not a result: short windows, early times after the onset", rows=rows)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "fixture.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    for r in rows:
        print(r["ic"], r["arm"], r["status"], "rss", round(r["rss_monitor_max_gb"], 2), "neg", r.get("negative_delivered_rate_samples"), "dmin", r.get("delivered_min"))
        for w in r.get("windows", []):
            print("   slow rate", f"{w['rate_slow_median']:.3g}", "drive", f"{w['drive_slow_median']:.3g}", "carrier", w["carrier_median"], w["carrier_assessed"], "kur", w["kuramoto_valid"], "rms", round(w["rate_rms_median"], 4),
                  "C fast", [f"{x:.3g}" for x in w["fast_C_band_medians"]])
    return out


def run_main(release_commit):
    """One worker, queue verified, RSS/deadline monitor, stop on failure."""
    cases = json.load(open(os.path.join(OUT, "queue.json")))["queue"]; verify_queue(cases)
    if not json.load(open(os.path.join(OUT, "checks.json"))).get("pass_all"):
        raise RuntimeError("checks did not pass")
    ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time(); t_end = t_open + HOURS_CEILING * 3600.0; pins = s3b.pins()
    for nm in ("r1_q2.py", "r1_q2onset.py", "r1_q2fast.py", "r1_q2comp.py", "r1_q2iso.py"):
        pins[f"manuscript/code/ping/{nm}"] = rc.sha(os.path.join(HERE, nm))
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=release_commit, spec=SPEC, t0=t_open, t_end=t_end, workers=1, rss_ceiling_gb=RSS_CEILING_GB, pins=pins,
               git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), queue_sha=rc.sha(os.path.join(OUT, "queue.json")), checks_sha=rc.sha(os.path.join(OUT, "checks.json")))
    os.makedirs(os.path.join(OUT, "cases"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1"); stop = None
    for c in cases:
        cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if os.path.exists(cp) and json.dumps(json.load(open(cp)), sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(c, default=str)), sort_keys=True):
            raise RuntimeError(f"existing case file differs from the queue: {cp}")
        json.dump(c, open(cp, "w"), indent=1, default=str)
        if stop or time.time() + RECORD_S_EST > t_end or s3b.free_gb() < s3b.MIN_FREE_GB:
            ledger.add(kind="job_skipped", job=c["id"], reason=stop or "deadline or disk"); continue
        logf = open(os.path.join(OUT, "logs", c["id"] + ".log"), "w"); t0 = time.time()
        pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record", cp], cwd=HERE, env=env, stdout=logf, stderr=subprocess.STDOUT)
        ledger.add(kind="job_start", job=c["id"], pid=pr.pid, t0=t0); rss_max = 0.0; breach = None
        while pr.poll() is None:
            time.sleep(5); r = q2._rss_gb(pr.pid); rss_max = max(rss_max, r) if np.isfinite(r) else rss_max
            if np.isfinite(r) and r > RSS_CEILING_GB:
                breach = f"rss {r:.1f} GB above the {RSS_CEILING_GB} GB ceiling"
            elif time.time() > t_end:
                breach = "deadline reached during the record"
            if breach:
                pr.terminate()
                try:
                    pr.wait(60)
                except subprocess.TimeoutExpired:
                    pr.kill(); pr.wait()
                break
        logf.close(); wall = time.time() - t0; rp = os.path.join(OUT, "results", c["id"] + ".json")
        res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"no result file, exit code {pr.returncode}")
        if breach:
            res = dict(res, status="failed", error=breach, scratch_kept=sorted(glob.glob(os.path.join(SCRATCH, c["id"] + "_*.dat"))))
        ok = res.get("status") == "ok"
        ledger.add(kind="job_done" if ok else "job_failed", job=c["id"], charged_s=wall, wall_s=wall, exit_code=pr.returncode, run_s=res.get("run_s"), fast_s=res.get("fast_s"), analysis_s=res.get("analysis_s"),
                   rss_monitor_max_gb=rss_max, error=res.get("error"), scratch_kept=res.get("scratch_kept"), delivered_min=res.get("delivered_min"), negative_delivered=res.get("negative_delivered_rate_samples"))
        if not ok:
            stop = f"stopped after the failure of {c['id']} (scratch preserved)"; ledger.add(kind="submissions_stopped", reason=stop)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), stopped=stop)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        checks_main()
    elif cmd == "plan":
        plan_main()
    elif cmd == "fixture":
        fixture_main()
    elif cmd == "run":
        run_main(sys.argv[2])
    elif cmd == "record":
        r = fq.record_main(sys.argv[2], out_dir=OUT, scratch_root=SCRATCH); sys.exit(0 if r["status"] == "ok" else 1)
    elif cmd == "record_fixture":
        r = fq.record_main(sys.argv[2], out_dir=sys.argv[3], scratch_root=os.path.join(rc.SCRATCH, "fit_q2comp_fixture")); sys.exit(0 if r["status"] == "ok" else 1)
    else:
        raise SystemExit(__doc__)
