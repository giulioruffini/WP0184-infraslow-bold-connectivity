"""Ensemble FC report for the independent-noise records (notes/2026-10-23_kaiti_synthesis/noise_followup.md, b1a7106; admission and
accounting repairs per noise_implementation_review.md, fcf9b8e). Saved coefficients only.

Admission (production): the block manifest declares the eight cases and seeds; every declared case needs a ledger job_done row of the
closed block (block_done without a stop), a worker result with status ok, an archive whose hash equals the ledger, the result and the
sidecar, and an archive identity and archived case naming that case, release, block and seed. Extra result files are rejected; a
missing or failing record refuses the full report; `--partial` admits what passes and labels the counts. Every admitted record must
have finite coefficients, finite component closure below 1e-9, and positive finite band variance in every node (undefined FC refuses).

Observables per record and window: rate, drive, total BOLD (coef[0..2, w, 0]) and local-plus-incoming BOLD (bold_component_coef[0] +
[1]). Signed FC of one record: the correlation of the band covariance Re Re^T + Im Im^T over all 82 nodes (3,321 edges). Ensemble
mean FC within a window is the mean of the per-seed signed FCs; the FC of the seed-averaged covariance is reported as a separately
labeled diagnostic. Comparisons: every cross-model seed pairing (shared-path pairings, which only the dry run has, are marked and
ranged separately), every within-model pairing, ensemble-mean against ensemble-mean (r and RMSE), mean FC, FC-SC alignment, and the
empirical fitting-target score in the fitting convention (per-record rectify, cap, Fisher, mean z over seeds within each window, then
the window mean), which is distinct from the signed FC. Power: the archived band power equals a constant spectral scale times the
sum of squared coefficients (the scale is recovered from the archive and its constancy checked); the local-plus-incoming band power
uses the same scale, with the witness that the power of the summed components reproduces the archived total BOLD power. Resolution
flags are reported for rate, drive and BOLD; the inherited low-band flag of the local-plus-incoming component is unassessed because
its full-spectrum variance is not archived, and its finite, variance and closure checks are reported instead. Seeds are the
replicates; windows and edges are not independent replicates.

    ../.venv/bin/python r1_noise_ens_report.py [<out_dir>] [--partial]   production records of the ensemble block (default out_dir)
    ../.venv/bin/python r1_noise_ens_report.py --reviewed                 dry run on the reviewed paired seeds 4101/4102 (two-seed ensembles)
    ../.venv/bin/python r1_noise_ens_report.py --witness                  saved-data refusal witnesses on the compressed fixture records
"""
import json, os, shutil, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import network82_calib as cal
import r1_core as rc, r1_stage3 as s3, r1_fc_score_saved as fs

ENS = os.path.join(rc.NOTES, "2026-10-23_klaus_noiseens"); IX = np.triu_indices(82, 1); CLOSURE_TOL = 1e-9; SCALE_TOL = 1e-9
OBS = ("rate", "drive", "BOLD", "BOLD_local_incoming"); COEF_ROW = dict(rate=0, drive=1, BOLD=2)


def load_record(archive, expected_sha):
    p = os.path.join(rc.ROOT, archive)
    if rc.sha(p) != expected_sha:
        raise RuntimeError(f"archive hash differs: {archive}")
    with np.load(p) as a:
        cf = a["coef"][:, :, 0]; comp = a["bold_component_coef"]; flag = a["flag"][:, :, 0]; power = a["power"][:, :, 0]
    if not (np.all(np.isfinite(cf)) and np.all(np.isfinite(comp)) and np.all(np.isfinite(power))):
        raise RuntimeError(f"nonfinite coefficients or power: {archive}")
    den = float(np.linalg.norm(cf[2])); clos = float(np.linalg.norm(comp.sum(0) - cf[2]) / den) if den > 0 else float("nan")
    if not (np.isfinite(clos) and clos < CLOSURE_TOL):
        raise RuntimeError(f"component closure {clos!r} fails: {archive}")
    sumsq = np.sum(np.abs(cf) ** 2, axis=-1)
    if not np.all(sumsq > 0):
        raise RuntimeError(f"nonpositive band variance: {archive}")
    scale = power / sumsq; scale0 = float(np.median(scale)); spread = float(np.max(np.abs(scale / scale0 - 1.0)))
    if not (np.isfinite(scale0) and scale0 > 0 and spread < SCALE_TOL):
        raise RuntimeError(f"spectral scale not constant across the archive (spread {spread:.2e}): {archive}")
    li = comp[0] + comp[1]; li_power = scale0 * np.sum(np.abs(li) ** 2, axis=-1); tot = scale0 * np.sum(np.abs(comp.sum(0)) ** 2, axis=-1); pw_wit = float(np.max(np.abs(tot - power[2]) / power[2]))
    out = {k: cf[v] for k, v in COEF_ROW.items()}; out["BOLD_local_incoming"] = li
    pw = {k: np.median(power[v], axis=1) for k, v in COEF_ROW.items()}; pw["BOLD_local_incoming"] = np.median(li_power, axis=1)
    return dict(coef=out, flags={k: flag[v].sum(1) for k, v in COEF_ROW.items()}, power=pw, power_nodes={k: power[v] for k, v in COEF_ROW.items()} | {"BOLD_local_incoming": li_power},
                closure=clos, spectral_scale=scale0, spectral_scale_spread=spread, component_power_witness_max_rel=pw_wit, li_variance_positive=bool(np.all(li_power > 0)))


def cov_of(a):
    return a.real @ a.real.T + a.imag @ a.imag.T


def fc_edges(K):
    F = fs.fc_of(K)
    if F is None:
        raise RuntimeError("undefined FC (nonfinite or nonpositive variance)")
    return F[IX]


def corr(x, y):
    x = x - x.mean(); y = y - y.mean(); return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))


def rmse(x, y):
    return float(np.sqrt(np.mean((x - y) ** 2)))


def sources_production(out_dir, partial=False):
    """(model, seed) -> (archive, sha) for the declared ensemble, admitted through the manifest, the closed ledger and the archive
    identities; problems refuse the full report unless partial."""
    man = json.load(open(os.path.join(out_dir, "manifest.json"))); led = json.load(open(os.path.join(out_dir, "ledger.json")))["rows"]; pr = []
    opens = [r for r in led if r.get("kind") == "block_open"]
    if not opens:
        raise RuntimeError("no block_open in the ledger")
    release = opens[-1]["release"]; dones = [r for r in led if r.get("kind") == "block_done" and r.get("release") == release]
    if not dones:
        pr.append(f"block {release} not closed (no block_done)")
    elif dones[-1].get("stopped"):
        pr.append(f"block {release} stopped: {dones[-1]['stopped']}")
    jobs = {}
    for r in led:
        if r.get("kind") == "job_done" and r.get("release", release) == release:
            jobs[r["job"]] = r
    declared = man["declared"]; ids = {d["id"] for d in declared}; src = {}
    for fn in os.listdir(os.path.join(out_dir, "results")):
        if fn.endswith(".json") and not fn.endswith("_preanalysis.json") and fn[:-5] not in ids:
            pr.append(f"undeclared result file {fn}")
    for d in declared:
        cid, model, seed = d["id"], d["model"], d["seed"]; j = jobs.get(cid)
        if j is None:
            pr.append(f"{cid}: no job_done row for release {release}"); continue
        rp = os.path.join(out_dir, "results", cid + ".json")
        if not os.path.exists(rp):
            pr.append(f"{cid}: result missing"); continue
        r = json.load(open(rp)); arc = os.path.join(rc.ROOT, j["archive"])
        if r.get("status") != "ok" or r.get("id") != cid:
            pr.append(f"{cid}: result status {r.get('status')}"); continue
        if not os.path.exists(arc):
            pr.append(f"{cid}: archive missing"); continue
        h = rc.sha(arc); side = json.load(open(arc[:-4] + ".json")); ident = side.get("identity", {}); mc = side.get("meta", {}).get("case", {})
        if not (h == j.get("npz_sha256") == r.get("npz_sha256") == side.get("npz_sha256")):
            pr.append(f"{cid}: archive hash differs between file, ledger, result and sidecar"); continue
        if not (ident.get("case") == cid and ident.get("release") == release and ident.get("block") == man["block"]):
            pr.append(f"{cid}: archive identity {ident.get('case')}/{ident.get('release')}/{ident.get('block')} differs from {cid}/{release}/{man['block']}"); continue
        aseed = mc.get("seed") if model == "ping" else mc.get("noise_seed")
        if not (aseed == seed and mc.get("release") == release and mc.get("id") == cid and mc.get("model") == model):
            pr.append(f"{cid}: archived case seed/release/id/model differ"); continue
        src[model, seed] = (os.path.relpath(arc, rc.ROOT), h)
    adm = dict(release=release, declared=len(declared), admitted=len(src), problems=pr, partial=partial)
    if pr and not partial:
        raise RuntimeError("report refused:\n" + "\n".join(pr))
    return src, adm


def sources_reviewed():
    src = {}
    for sd in (4101, 4102):
        cid = f"s3b_q2mnative_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms"; r = json.load(open(os.path.join(rc.NOTES, "2026-10-22_klaus_noisyf", "results", cid + ".json")))
        src["ping", sd] = (os.path.relpath(os.path.join(rc.NOTES, "2026-10-22_klaus_noisyf", "records", cid + ".npz"), rc.ROOT), r["npz_sha256"])
        r = json.load(open(os.path.join(rc.NOTES, "2026-10-22_klaus_slcal", "results", f"slcal_minus_seed{sd}.json"))); src["sl", sd] = (r["archive"], r["npz_sha256"])
    return src, dict(release="reviewed (block M f914dbc natives; SL 7de3704)", declared=4, admitted=4, problems=[], partial=False, dry_run=True)


def report(src, adm, out_dir, label, tag=""):
    z_emp = cal.load_target(); W_full = np.asarray(s3.setup()["net"]["W"], float); W = W_full[IX]; data = {k: load_record(*v) for k, v in src.items()}
    seeds = {m: sorted(sd for mm, sd in data if mm == m) for m in ("ping", "sl")}; nw = 2; rows = dict(records=[], within=[], cross=[], ensemble=[])
    for (m, sd), d in sorted(data.items()):
        for w in range(nw):
            rows["records"].append(dict(model=m, seed=sd, window=w + 1, closure=d["closure"], spectral_scale=d["spectral_scale"], component_power_witness_max_rel=d["component_power_witness_max_rel"],
                                        **{f"{o}_flags": int(d["flags"][o][w]) for o in COEF_ROW}, **{f"{o}_power_median": float(d["power"][o][w]) for o in OBS},
                                        BOLD_local_incoming_resolution="unassessed: the inherited low-band flag needs the component's full-spectrum variance, which is not archived; finite coefficients, positive band variance and closure checked",
                                        **{f"{o}_r_sc": corr(fc_edges(cov_of(d["coef"][o][w])), W) for o in OBS}))
    for o in OBS:
        for w in range(nw):
            E = {(m, sd): fc_edges(cov_of(data[m, sd]["coef"][o][w])) for (m, sd) in data}; Z = {}
            for (m, sd), a in data.items():
                s_, zb = fs.score_edges(E[m, sd], z_emp)
                if zb is None:
                    raise RuntimeError(f"empirical score undefined for {m} seed {sd}")
                Z[m, sd] = zb
            for m in ("ping", "sl"):
                S = seeds[m]
                for i, a in enumerate(S):
                    for b in S[i + 1:]:
                        rows["within"].append(dict(model=m, observable=o, window=w + 1, seed_a=a, seed_b=b, r=corr(E[m, a], E[m, b]), rmse=rmse(E[m, a], E[m, b])))
            for a in seeds["sl"]:
                for b in seeds["ping"]:
                    rows["cross"].append(dict(observable=o, window=w + 1, sl_seed=a, ping_seed=b, shared_path=bool(a == b), r=corr(E["sl", a], E["ping", b]), rmse=rmse(E["sl", a], E["ping", b])))
            ens = {}
            for m in ("ping", "sl"):
                S = seeds[m]
                if not S:
                    continue
                mean_fc = np.mean([E[m, sd] for sd in S], 0); cov_fc = fc_edges(np.mean([cov_of(data[m, sd]["coef"][o][w]) for sd in S], 0))
                emp = fs.ensemble({w: [Z[m, sd] for sd in S]}, z_emp)["windows"][str(w)]
                ens[m] = dict(n=len(S), mean_fc=dict(offdiag_mean=float(mean_fc.mean()), r_sc=corr(mean_fc, W), r_to_cov_average_fc=corr(mean_fc, cov_fc), rmse_to_cov_average_fc=rmse(mean_fc, cov_fc)),
                              cov_average_fc_diagnostic=dict(offdiag_mean=float(cov_fc.mean()), r_sc=corr(cov_fc, W)), empirical_fit=dict(z_pearson=emp["pearson"], z_rmse=emp["rmse"], convention="mean per-seed Fisher z, then score"),
                              power_median_over_seeds_of_regional_medians=float(np.median([data[m, sd]["power"][o][w] for sd in S])), flags_total=(int(sum(data[m, sd]["flags"][o][w] for sd in S)) if o in COEF_ROW else None),
                              resolution=("flags counted" if o in COEF_ROW else "unassessed (see records rows)"))
                ens[m]["_mean_fc"] = mean_fc; ens[m]["_cov_fc"] = cov_fc
            row = dict(observable=o, window=w + 1, **{m: {k: v for k, v in ens[m].items() if not k.startswith("_")} for m in ens})
            if "ping" in ens and "sl" in ens:
                num = np.median([data["sl", a]["power_nodes"][o][w] for a in seeds["sl"]], 0); den = np.median([data["ping", b]["power_nodes"][o][w] for b in seeds["ping"]], 0)
                row["sl_vs_ping"] = dict(mean_fc_r=corr(ens["sl"]["_mean_fc"], ens["ping"]["_mean_fc"]), mean_fc_rmse=rmse(ens["sl"]["_mean_fc"], ens["ping"]["_mean_fc"]), cov_average_fc_r_diagnostic=corr(ens["sl"]["_cov_fc"], ens["ping"]["_cov_fc"]),
                                         power_ratio=float(np.median(num / den)), power_ratio_definition="median over regions of [across-seed median of the regional band power, SL-] / [across-seed median of the regional band power, PING-]; unpaired")
            rows["ensemble"].append(row)
    shared = [r for r in rows["cross"] if r["shared_path"]]
    scope = (f"{label}. Seeds per model: PING- {seeds['ping']}, SL- {seeds['sl']}. " + ("Seeds are disjoint across models, so every cross-model pairing is a crossed path (different PCG64 paths of the same specified noise process). " if not shared else
             "DRY RUN on shared seeds: cross-model pairings with the same seed share the noise path and are marked shared_path and ranged separately from the crossed paths; the ensemble-against-ensemble values mix both and are inflated by the shared forcing; only the within-model values are independent here. ") +
             "Signed FC over 82 nodes, 3,321 edges, primary ISO band, absolute windows [1000, 2000) and [2000, 3000) s. Ensemble mean FC is the mean of per-seed FCs; the FC of the averaged covariance is a labeled diagnostic. "
             "The empirical score uses the fitting target and convention (rectify, cap, Fisher), not held-out validation. Pairings share records and are not independent statistical replicates; ranges are not confidence intervals; four seeds bound an initial ensemble and do not certify equivalence.")
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), admission=adm, sources={f"{m}_seed{sd}": dict(archive=a, sha256=h) for (m, sd), (a, h) in sorted(src.items())},
               inputs=dict(empirical_target=os.path.relpath(cal.TARGET, rc.ROOT), empirical_target_sha256=rc.sha(cal.TARGET), empirical_target_pinned_sha256=cal.TARGET_SHA, sc_W_sha=s3.sha_arr(W_full),
                           report_script_sha256=rc.sha(os.path.abspath(__file__))), scope=scope, closure_tolerance=CLOSURE_TOL, **rows)
    os.makedirs(out_dir, exist_ok=True); json.dump(out, open(os.path.join(out_dir, f"ensemble_report{tag}.json"), "w"), indent=1, default=float)
    sp = lambda v: (f"{min(v):.3f}–{max(v):.3f}" if len(v) > 1 else (f"{v[0]:.3f}" if v else "–"))
    hdr = f"# Independent-noise ensemble FC{' (dry run on the reviewed paired seeds)' if adm.get('dry_run') else ''}"
    L = [hdr, "", scope, "", f"Admission: release {adm['release']}; {adm['admitted']} of {adm['declared']} declared records admitted" + (f"; PARTIAL report, problems: {adm['problems']}" if adm["problems"] else "") + ".", "",
         "| Observable | Window | PING− within r | SL− within r | Crossed-path r | " + ("Shared-path r | " if shared else "") + "Ensemble r | Ensemble RMSE | r(SC) PING− / SL− | Empirical z-r PING− / SL− | Power SL−/PING− |",
         "|---|---|---:|---:|---:|" + ("---:|" if shared else "") + "---:|---:|---:|---:|---:|"]
    for row in rows["ensemble"]:
        o, w = row["observable"], row["window"]; wp = [r["r"] for r in rows["within"] if r["model"] == "ping" and r["observable"] == o and r["window"] == w]; ws = [r["r"] for r in rows["within"] if r["model"] == "sl" and r["observable"] == o and r["window"] == w]
        cr = [r["r"] for r in rows["cross"] if r["observable"] == o and r["window"] == w and not r["shared_path"]]; sh = [r["r"] for r in rows["cross"] if r["observable"] == o and r["window"] == w and r["shared_path"]]
        x = row.get("sl_vs_ping", {}); P, Sl = row.get("ping", {}), row.get("sl", {}); f = lambda d, *ks: (lambda v: f"{v:.3f}" if isinstance(v, float) else "–")(_get(d, ks))
        L.append(f"| {o} | {w} | {sp(wp)} | {sp(ws)} | {sp(cr)} | " + (f"{sp(sh)} | " if shared else "") + f"{f(x, 'mean_fc_r')} | {f(x, 'mean_fc_rmse')} | {f(P, 'mean_fc', 'r_sc')} / {f(Sl, 'mean_fc', 'r_sc')} | {f(P, 'empirical_fit', 'z_pearson')} / {f(Sl, 'empirical_fit', 'z_pearson')} | {f(x, 'power_ratio')} |")
    L += ["", "Power SL−/PING− is the median over regions of the ratio of across-seed medians of regional band power (unpaired). Resolution flags per observable, window and seed, the local-plus-incoming power (same spectral scale; summed-component power reproduces the archived total BOLD power to the recorded witness), "
          "its unassessed inherited flag, the covariance-averaged ensemble FC and its agreement with the mean FC, and every pairing are in the JSON. Within-model r is the finite-window repeatability against which the cross-model r must be read; neither is an equivalence test."]
    open(os.path.join(out_dir, f"ensemble_report{tag}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L)); return out


def _get(d, ks):
    for k in ks:
        d = d.get(k, {}) if isinstance(d, dict) else {}
    return d


def witness_main():
    """Saved-data refusal witnesses for the production admission, built from the compressed fixture records in a temporary directory:
    a consistent synthetic block is admitted; a wrong release, an undeclared seed, a missing block completion and nonfinite data refuse."""
    import r1_noise_ens as ne
    fix = ne.FIX_DIR; out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), review=ne.REVIEW); tmp = tempfile.mkdtemp(prefix="noiseens_witness_", dir=rc.SCRATCH)
    try:
        cids = [c for c in os.listdir(os.path.join(fix, "cases"))]; cases = {c[:-5]: json.load(open(os.path.join(fix, "cases", c))) for c in cids}
        def build(root, release="fixture", drop_done=False, declared_override=None, nan_cid=None, wrong_release_cid=None):
            os.makedirs(os.path.join(root, "results"), exist_ok=True); os.makedirs(os.path.join(root, "records"), exist_ok=True); rows = [dict(kind="block_open", release=release)]; declared = []
            for cid, c in cases.items():
                r = json.load(open(os.path.join(fix, "results", cid + ".json"))); arc_src = os.path.join(rc.ROOT, r["archive"]) if c["model"] == "sl" else os.path.join(fix, "records", cid + ".npz")
                arc = os.path.join(root, "records", os.path.basename(arc_src)); shutil.copy(arc_src, arc); side = json.load(open(arc_src[:-4] + ".json")); h = r["npz_sha256"]
                if nan_cid == cid:
                    with np.load(arc) as a:
                        arrays = {k: a[k] for k in a.files}
                    arrays["coef"] = arrays["coef"].copy(); arrays["coef"][2, 0, 0, 0, 0] = np.nan; np.savez(arc, **arrays); h = rc.sha(arc); side = dict(side, npz_sha256=h); r = dict(r, npz_sha256=h)
                if wrong_release_cid == cid:
                    side = dict(side, identity=dict(side["identity"], release="other-release"))
                json.dump(side, open(arc[:-4] + ".json", "w")); r = dict(r, archive=os.path.relpath(arc, rc.ROOT)); json.dump(r, open(os.path.join(root, "results", cid + ".json"), "w"))
                seed = c["seed"] if c["model"] == "ping" else c["noise_seed"]; declared.append(dict(id=cid, model=c["model"], seed=seed)); rows.append(dict(kind="job_done", job=cid, release=release, archive=os.path.relpath(arc, rc.ROOT), npz_sha256=h))
            if not drop_done:
                rows.append(dict(kind="block_done", release=release, stopped=None))
            json.dump(dict(declared=(declared_override or declared), block="fit_noiseens"), open(os.path.join(root, "manifest.json"), "w")); json.dump(dict(rows=rows), open(os.path.join(root, "ledger.json"), "w"))
        def attempt(name, **kw):
            root = os.path.join(tmp, name); build(root, **kw)
            try:
                src, adm = sources_production(root); ok = True; msg = f"admitted {adm['admitted']}/{adm['declared']}"
                if kw.get("nan_cid"):
                    {k: load_record(*v) for k, v in src.items()}
            except Exception as e:
                ok = False; msg = str(e)[:300]
            return dict(admitted=ok, message=msg)
        out["consistent_block_admitted"] = attempt("consistent")
        out["wrong_release_refused"] = attempt("wrong_release", wrong_release_cid=f"slcal_minus_seed{ne.SL_SEEDS[0]}")
        d2 = [dict(id=cid, model=c["model"], seed=(c["seed"] if c["model"] == "ping" else c["noise_seed"])) for cid, c in cases.items()]; d2[0] = dict(d2[0], seed=9999)
        out["undeclared_seed_refused"] = attempt("wrong_seed", declared_override=d2)
        out["missing_completion_refused"] = attempt("no_done", drop_done=True)
        out["nonfinite_data_refused"] = attempt("nan", nan_cid=f"s3b_{ne.PREFIX}native_a1_b0.5_ell0.6_c100_seed{ne.PING_SEEDS[0]}_dt0.25ms")
        out["pass_all"] = bool(out["consistent_block_admitted"]["admitted"] and not out["wrong_release_refused"]["admitted"] and not out["undeclared_seed_refused"]["admitted"] and not out["missing_completion_refused"]["admitted"] and not out["nonfinite_data_refused"]["admitted"])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    json.dump(out, open(os.path.join(ENS, "report_witnesses.json"), "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str)); return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; flags = {a for a in sys.argv[1:] if a.startswith("--")}
    if "--reviewed" in flags:
        src, adm = sources_reviewed(); report(src, adm, ENS, "Dry run on the reviewed paired records (seeds 4101 and 4102 of block M native and the SL- production)", tag="_reviewed_dryrun")
    elif "--witness" in flags:
        witness_main()
    else:
        od = args[0] if args else ENS; src, adm = sources_production(od, partial="--partial" in flags); report(src, adm, od, "Production ensemble records of fit_noiseens", tag=("_partial" if adm["problems"] else ""))
