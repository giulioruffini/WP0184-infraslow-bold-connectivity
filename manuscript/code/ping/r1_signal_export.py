"""Replay one saved fit-block case to export its actual BOLD, drive and rate time series (Kaiti's signal-inspection request
for K, 19 October 2026, 09:01).

The fit-block archives keep the Hann coefficients of the 0.01-0.1-Hz band per signal, window and node, not the traces; the
scratch traces (raw P2 rate at 0.25 ms, 5-Hz filtered rate and direct-drive noise at 0.5 ms, modal projection at 1 ms)
were deleted at retirement, as each record's *_retention.json records. This script replays one saved case through the
unchanged production path (the record_main setup and hash checks of r1_stage3b, run_record_fit, analyze_record_fit,
archive_auto), compares every replay array with the original archive, exports the actual signals from the replay scratch
and then deletes that scratch. Production sources, records and scratch roots are not touched; no parameter, step,
duration or convention changes; no new condition. Discrepancies are reported, not gated.

Exports, under notes/2026-10-19_klaus_signal_inspection/<case>/
  bold_0p1s.npz        all 82 actual BOLD traces on the grid t = 0.1, 0.2, ..., 2100.0 s: every 200th sample of the 0.5-ms
                       linear_exact BOLD of the mean-normalized drive (normalization [100, 2100) s), no further filtering;
                       the normalization means and statuses
  drive_rate_0p1s.npz  the 5-Hz filtered P2 rate and the physical drive X = 270 r + p (+ xi) + G W (r - m) on the same grid,
                       plain subsamples (the second-order 5-Hz filter leaves a residual carrier that aliases on this grid;
                       the native excerpts show the unaliased signals); xi for a noisy case
  excerpts_native.npz  six nodes at native cadence: raw unfiltered P2 rate at 0.25 ms over [1000, 1002) s; filtered rate,
                       drive (xi) and BOLD at 0.5 ms over [1000, 1030) s
  fc_band.npz          the production BOLD FC of the replay per window (correlation of the 0.01-0.1-Hz Hann band
                       coefficients): a spectral-band quantity, not a time series
  replay.json          case, identity, pins (archived, current, differing), archive comparison, scores, cost, retention
  replay_archive.npz   only when a replay array differs bitwise from the original archive

    ../.venv/bin/python r1_signal_export.py check block4 <case_id>     setup reconstruction and hash checks only
    ../.venv/bin/python r1_signal_export.py run block4 <case_id>       replay, comparison, export, scratch deletion
"""
import json, os, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
MODE = sys.argv[1] if len(sys.argv) > 1 else "check"
BLOCK = sys.argv[2] if len(sys.argv) > 2 else os.environ.get("R1_FIT_BLOCK", "block4")
os.environ["R1_FIT_BLOCK"] = BLOCK                      # r1_stage3b binds its block (release, folders) at import
import r1_core as rc, r1_stage3 as s3, r1_observe as ro, r1_store as rs, r1_stage3b as sb, r1_fc_score_saved as fs
import network82_calib as cal

INSPECT = os.path.join(rc.NOTES, "2026-10-19_klaus_signal_inspection")
SCRATCH = os.path.join(rc.SCRATCH, "signal_inspection")
GRID_S = 0.1
EXCERPT_LABELS = ("L_precentral", "L_superiorfrontal", "R_lateraloccipital", "Lthal", "Rput", "Lhippo")
EXCERPT_RAW = (1000.0, 1002.0); EXCERPT_05 = (1000.0, 1030.0)
PIN_DIFF_ALLOWED = {"manuscript/code/ping/r1_stage3b.py", "manuscript/code/ping/r1_fc_score_saved.py", "manuscript/code/ping/r1_variants.py"}
MIN_FREE_GB = sb.MIN_FREE_GB
IU = np.triu_indices(82, 1)


def stamp():
    return time.strftime("%Y-%m-%d %H:%M:%S %Z")


def load_case(cid):
    """The saved case, its archive sidecar and the archive base; the archive must match its sidecar hash and the case file."""
    cp = os.path.join(sb.FIT_DIR, BLOCK, "cases", cid + ".json"); base = os.path.join(sb.FIT_DIR, BLOCK, "records", cid)
    c = json.load(open(cp)); side = json.load(open(base + ".json"))
    if rc.sha(base + ".npz") != side["npz_sha256"]:
        raise RuntimeError(f"original archive hash differs from its sidecar: {cid}")
    if c != side["meta"]["case"]:
        raise RuntimeError(f"case file differs from the archived case: {cid}")
    if c["release"] != sb.RELEASE:
        raise RuntimeError(f"case release {c['release']} is not the {BLOCK} release {sb.RELEASE}")
    if side["identity"]["block"] != f"fit_{BLOCK}":
        raise RuntimeError(f"archive block {side['identity']['block']} is not fit_{BLOCK}")
    return c, side, base


def pin_diff(archived, current):
    changed = sorted(k for k in archived if k in current and archived[k] != current[k])
    missing = sorted(k for k in archived if k not in current); added = sorted(k for k in current if k not in archived)
    return dict(changed=changed, missing=missing, added=added, blocking=sorted((set(changed) - PIN_DIFF_ALLOWED) | set(missing)))


def rebuild(c):
    """The record_main setup of r1_stage3b with its hash checks; nothing is written."""
    S = s3.setup(); N = S["net"]["N"]
    if c.get("variant"):
        import r1_variants as rv
        S = rv.apply(S, c["variant"])
        if S["net"]["W_sha"] != c["W_sha"] or S["net"]["base_W_sha"] != c["base_W_sha"]:
            raise RuntimeError(f"reconstructed a different {c['variant']} matrix than the case")
    if c.get("parent_mu") is not None:
        import r1_variants as rv
        S = rv.parent(S, c["parent_mu"]); P = S["parent"]
        if (P["I"], P["m"], P["h0"], P["beta_H"]) != (c["I"], c["m"], c["h0"], c["beta_H"]):
            raise RuntimeError(f"rebuilt a different mu = {c['parent_mu']} parent than the case")
    if c.get("W_sha") and s3.sha_arr(S["net"]["W"]) != c["W_sha"]:
        raise RuntimeError("network matrix differs from the case")
    noisy = c["kind"] == "noisy_subcritical"
    if c["kind"] == "autonomous":
        bov = float(c.get("beta_over_H", 0.0)); S, ch, ics = sb.setup_auto(bov, (int(c["ic"]),), S=S); x0 = ics[c["ic"]][0]; P = S["parent"]
        inp = rc.inputs(P["I"], c["alpha"], bov, c["G"], P["m"], S["net"]); p = inp["p"]; G = c["G"]; m = P["m"]; modal = (ch["x_star"], ch["p"]); sig = 0.0; gen = None
        if s3.sha_arr(x0) != c["x0_sha"] or s3.chart_sha(ch) != c["chart_sha"] or s3.sha_arr(p) != c["p_sha"]:
            raise RuntimeError("initial state, chart or input vector differs from the case")
        setting = dict(kind="autonomous", beta=inp["beta"], I_phys_min=float(inp["I_phys"].min()), I_phys_max=float(inp["I_phys"].max()))
    elif noisy:
        mu = float(c.get("mu", sb.MU_SUB)); s = sb.setup_sub(S, c["alpha"], c["ell"], float(c.get("beta_over_H", 0.0))) if mu == sb.MU_SUB else sb.setup_sub_mu(S, mu, c["alpha"], c["G"])
        x0 = s["x"].reshape(N, 10); p = s["p"]; G = s["G"]; m = s["m"]; modal = s["modal"]; sig = c["noise"]["sigma_input"]; gen = rc.noise_stream(c["seed"], N)
        if s3.sha_arr(x0) != c["x0_sha"] or s3.sha_arr(p) != c["p_sha"] or s["npz_sha256"] != c["setting_npz_sha256"]:
            raise RuntimeError("equilibrium or input vector differs from the case")
        setting = dict(kind="noisy_subcritical", setting=s["id"], damping=s["damping"], sigma_input=sig, seed=c["seed"])
    else:
        raise RuntimeError(f"unsupported case kind {c['kind']!r}")
    return dict(S=S, N=N, x0=x0, p=p, G=float(G), m=float(m), modal=modal, sig=float(sig), gen=gen, noisy=noisy, setting=setting)


def compare_arrays(new, old):
    out = {}
    for k in sorted(set(new) | set(old)):
        if k not in new or k not in old:
            out[k] = dict(status="missing in " + ("replay" if k not in new else "archive"), identical=False); continue
        a = np.asarray(new[k]); b = np.asarray(old[k])
        if a.shape != b.shape or a.dtype != b.dtype:
            out[k] = dict(status="shape or dtype differs", identical=False, replay=[list(a.shape), str(a.dtype)], archive=[list(b.shape), str(b.dtype)]); continue
        same = bool(np.array_equal(a, b)); d = dict(status="identical" if same else "differs", identical=same)
        if not same:
            d["n_differing"] = int(np.sum(a != b))
            if a.dtype.kind in "fc":
                diff = np.abs(a - b); scale = float(np.abs(b).max())
                d.update(max_abs_diff=float(diff.max()), max_rel_diff=(float(diff.max() / scale) if scale > 0 else None))
        out[k] = d
    return out


def bold_fc_scores(coef, z):
    """Per window: the production BOLD FC (0.5-ms cadence coefficients) and its scores against the target."""
    per = {}
    for w in range(coef.shape[1]):
        F = coef[2, w, 0]; fc = fs.fc_of(np.real(F @ F.conj().T))
        if fc is None:
            per[w] = dict(status="unassessed", fc=None); continue
        sc, _ = fs.score_edges(fc[IU], z)
        per[w] = dict(status="ok", z_pearson=sc["z_pearson"], z_rmse=sc["z_rmse"], raw_pearson=sc["raw_pearson"], fc=fc)
    return per


def export(out_dir, c, b, sc, arrays):
    """Actual signals from the replay scratch: BOLD, drive and filtered rate on the 0.1-s grid; native-cadence excerpts."""
    N = b["N"]; W = b["S"]["net"]["W"]; labels = list(b["S"]["net"]["labels"]); noisy = b["noisy"]
    R = np.asarray(sc.maps["r"]); xi = np.asarray(sc.maps["x"]) if noisy else None
    X = ro.drive(R, b["p"], W, b["G"], b["m"], xi=xi)
    t05 = ro.times(R.shape[1], rc.STORE_R); norm_mask = ro.mask(t05, *c["norm"])
    per = rc.steps(GRID_S, rc.STORE_R); idx = np.arange(per - 1, R.shape[1], per); t_out = t05[idx]
    if not np.allclose(t_out, GRID_S * np.arange(1, idx.size + 1), rtol=0, atol=1e-9) or idx.size != rc.steps(c["T"], GRID_S):
        raise RuntimeError("the 0.1-s grid does not land on the 0.5-ms samples")
    ex = [labels.index(l) for l in EXCERPT_LABELS]; m05 = ro.mask(t05, *EXCERPT_05)
    traw = ro.times(sc.maps["raw"].shape[1], c["dt"]); mraw = ro.mask(traw, *EXCERPT_RAW)
    B = np.full((N, idx.size), np.nan); mu = np.zeros(N); status = np.zeros(N, np.int64); Bex = np.full((len(ex), int(m05.sum())), np.nan)
    for i in range(N):
        bi, mu_i = ro.bold(X[i], norm_mask, rc.STORE_R); mu[i] = mu_i
        if bi is None:
            status[i] = s3.STATUS["unassessed"]; continue
        B[i] = bi[idx]
        if i in ex:
            Bex[ex.index(i)] = bi[m05]
    ok = status == s3.STATUS["pass"]
    checks = dict(bold_mu_equals_archive=bool(np.array_equal(mu[ok], np.asarray(arrays["bold_mu"])[ok])), bold_status_equals_archive=bool(np.array_equal(status, np.asarray(arrays["bold_status"]))),
                  n_unassessed_nodes=int(np.sum(~ok)), excerpt_nodes={l: int(i) for l, i in zip(EXCERPT_LABELS, ex)})
    sub = np.array(["_" not in l for l in labels]); lab = np.array(labels)
    common = dict(labels=lab, subcortical=sub, windows=np.array(c["windows"], float), norm=np.array(c["norm"], float))
    np.savez(os.path.join(out_dir, "bold_0p1s.npz"), t_s=t_out, bold=B, bold_mu=mu, bold_status=status, **common)
    dr = dict(t_s=t_out, drive=X[:, idx], rate_filtered=R[:, idx], **common)
    if noisy:
        dr["xi"] = xi[:, idx]
    np.savez(os.path.join(out_dir, "drive_rate_0p1s.npz"), **dr)
    raw = sc.maps["raw"]
    exc = dict(nodes=np.array(ex, np.int64), labels=np.array(EXCERPT_LABELS), t_raw_s=traw[mraw], rate_raw=np.stack([np.asarray(raw[i])[mraw] for i in ex]),
               t05_s=t05[m05], rate_filtered=R[ex][:, m05], drive=X[ex][:, m05], bold=Bex)
    if noisy:
        exc["xi"] = xi[ex][:, m05]
    np.savez(os.path.join(out_dir, "excerpts_native.npz"), **exc)
    schema = dict(
        bold_0p1s=dict(kind="actual time series", cadence_s=GRID_S, grid="t_s = 0.1 j, j = 1..21000 (sample at t = (s + 1) 0.5 ms, s = 200 j - 1)",
                       arrays=dict(t_s="sample times (s)", bold="(82, 21000) linear_exact BOLD of X / mu - 1, dimensionless, NaN rows where the normalization failed",
                                   bold_mu="(82,) normalization mean of X over [100, 2100) s", bold_status="(82,) 0 pass, 2 unassessed", labels="(82,) region labels", subcortical="(82,) bool")),
        drive_rate_0p1s=dict(kind="actual time series (plain subsamples of the 0.5-ms stores)", cadence_s=GRID_S,
                             arrays=dict(drive="(82, 21000) X = 270 r + p (+ xi) + G W (r - m), input units", rate_filtered="(82, 21000) 5-Hz filtered P2 rate r, 1/s (sigmoid maximum 5 1/s)",
                                         xi="(82, 21000) 5-Hz filtered direct-drive noise (noisy case only)")),
        excerpts_native=dict(kind="actual time series at native cadence", arrays=dict(rate_raw=f"(6, n) unfiltered P2 rate at 0.25 ms over {list(EXCERPT_RAW)} s, 1/s",
                                                                                     rate_filtered=f"(6, n) 5-Hz filtered rate at 0.5 ms over {list(EXCERPT_05)} s", drive="(6, n) X at 0.5 ms",
                                                                                     bold="(6, n) BOLD at 0.5 ms", xi="(6, n) filtered noise (noisy case only)", nodes="indices of the six regions")),
        fc_band=dict(kind="spectral-band quantity, not a time series", arrays=dict(fc_bold_w1="(82, 82) correlation of the 0.01-0.1-Hz Hann band coefficients of BOLD, window [100, 1100) s",
                                                                                   fc_bold_w2="(82, 82) the same for [1100, 2100) s")),
        not_exported="inverse-Hann-band reconstructions (none computed)")
    return checks, schema


def run(cid):
    t_all = time.time(); started = stamp(); threads = rs.enforce_threads()
    c, side, base = load_case(cid); out_dir = os.path.join(INSPECT, cid); os.makedirs(out_dir, exist_ok=True)
    for name in ("bold_0p1s.npz", "drive_rate_0p1s.npz", "excerpts_native.npz", "fc_band.npz", "replay.json", "replay_archive.npz"):
        if os.path.exists(os.path.join(out_dir, name)):
            raise FileExistsError(os.path.join(out_dir, name))
    log_path = os.path.join(out_dir, "replay.log")
    def log(msg):
        with open(log_path, "a") as fh:
            fh.write(time.strftime("%H:%M:%S ") + msg + "\n")
    log(f"start {started}  case {cid}  block {BLOCK}  release {sb.RELEASE}")
    cur = sb.pins(); pd = pin_diff(side["meta"]["pins"], cur)
    if pd["blocking"]:
        raise RuntimeError(f"pinned sources changed since the record: {pd['blocking']}")
    if sb.free_gb() < MIN_FREE_GB:
        raise RuntimeError(f"free disk below {MIN_FREE_GB} GB")
    b = rebuild(c); S, N = b["S"], b["N"]; log("setup rebuilt and verified against the case")
    os.makedirs(SCRATCH, exist_ok=True); sc = sb.FitScratch(SCRATCH, cid, N, c["dt"], c["T"], b["noisy"])
    t0 = time.time(); run_ = sb.run_record_fit(S, c, b["x0"], b["p"], b["G"], b["m"], b["modal"], sc, sig=b["sig"], gen=b["gen"], log=log); sc.flush(); run_s = time.time() - t0
    log(f"integration done {run_s:.0f} s")
    t0 = time.time(); res = sb.analyze_record_fit(S, c, sc, run_, b["p"], b["G"], b["m"], xi=np.asarray(sc.maps["x"]) if b["noisy"] else None); analysis_s = time.time() - t0
    log(f"analysis done {analysis_s:.0f} s")
    srcs = sc.sources(); arrays = s3.archive_auto(res, run_, srcs)
    if b["noisy"]:
        arrays["fx_final"] = np.asarray(run_["fx_final"], float)
    t0 = time.time()
    with np.load(base + ".npz") as zo:
        old = {k: zo[k] for k in zo.files}
    cmp = compare_arrays(arrays, old); identical = bool(all(v.get("identical") for v in cmp.values()))
    z = cal.load_target(); new_sc = bold_fc_scores(arrays["coef"], z); old_sc = bold_fc_scores(old["coef"], z)
    fc_cmp = {str(w + 1): dict(replay={k: v for k, v in new_sc[w].items() if k != "fc"}, archive={k: v for k, v in old_sc[w].items() if k != "fc"},
                               fc_max_abs_diff=(float(np.abs(new_sc[w]["fc"] - old_sc[w]["fc"]).max()) if new_sc[w]["fc"] is not None and old_sc[w]["fc"] is not None else None))
              for w in new_sc}
    np.savez(os.path.join(out_dir, "fc_band.npz"), **{f"fc_bold_w{w + 1}": (new_sc[w]["fc"] if new_sc[w]["fc"] is not None else np.full((N, N), np.nan)) for w in new_sc},
             labels=np.array(list(S["net"]["labels"])))
    if not identical:
        np.savez(os.path.join(out_dir, "replay_archive.npz"), **arrays)
    compare_s = time.time() - t0; log(f"comparison done {compare_s:.0f} s; bitwise identical to the archive: {identical}")
    t0 = time.time(); checks, schema = export(out_dir, c, b, sc, arrays); export_s = time.time() - t0; log(f"export done {export_s:.0f} s")
    deleted = []
    for s in srcs:
        os.remove(s["path"]); deleted.append(s["path"])
    log("replay scratch deleted")
    out = dict(case=c, identity=side["identity"], block=BLOCK, release=sb.RELEASE, started=started, completed=stamp(), threads=threads, setting=b["setting"],
               original_archive=dict(path=os.path.relpath(base + ".npz", rc.ROOT), npz_sha256=side["npz_sha256"], npz_bytes=side["npz_bytes"]),
               pins=dict(archived=side["meta"]["pins"], current=cur, diff=pd),
               replay=dict(bitwise_identical_to_archive=identical, arrays=cmp, bold_fc=fc_cmp, replay_archive_saved=not identical),
               export_checks=checks, exports=schema,
               cost=dict(run_s=run_s, analysis_s=analysis_s, compare_s=compare_s, export_s=export_s, wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(), n_steps=run_["n_steps"],
                         scratch_bytes=sum(s["bytes"] for s in srcs), output_bytes=sum(os.path.getsize(os.path.join(out_dir, f)) for f in os.listdir(out_dir))),
               scratch=dict(root=SCRATCH, sources=srcs, deleted=deleted, deleted_at=stamp()))
    with open(os.path.join(out_dir, "replay.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    log(f"completed {out['completed']}  wall {out['cost']['wall_s']:.0f} s")
    print(json.dumps(dict(id=cid, status="ok", identical=identical, cost=out["cost"], bold_fc=fc_cmp), default=str))


def check(cid):
    c, side, base = load_case(cid); cur = sb.pins(); pd = pin_diff(side["meta"]["pins"], cur); b = rebuild(c)
    out = dict(id=cid, block=BLOCK, release=sb.RELEASE, archive_sha=side["npz_sha256"], hashes_ok=True, noisy=b["noisy"], setting=b["setting"], G=b["G"], m=b["m"], pins_diff=pd,
               excerpt_nodes={l: list(b["S"]["net"]["labels"]).index(l) for l in EXCERPT_LABELS}, free_gb=sb.free_gb(), scratch_root=SCRATCH, out_dir=os.path.join(INSPECT, cid))
    print(json.dumps(out, indent=1, default=str)); return out


if __name__ == "__main__":
    cid = sys.argv[3]
    if MODE == "check":
        check(cid)
    elif MODE == "run":
        try:
            run(cid)
        except Exception as e:
            print(json.dumps(dict(id=cid, status="failed", error=repr(e), traceback=traceback.format_exc())))
            sys.exit(1)
    else:
        raise SystemExit(__doc__)
