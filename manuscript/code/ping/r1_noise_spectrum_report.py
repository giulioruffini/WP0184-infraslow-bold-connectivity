"""Report for the external-noise spectrum block (notes/2026-10-23_kaiti_synthesis/noise_spectrum_handoff.md, f4a0fe8). Saved coefficients only.

Admission (production): the block manifest declares the four cases (seed, arm); every declared case needs a ledger job_done row of the
closed block (block_done without a stop), a worker result with status ok, an archive whose hash equals the ledger, the result and the
sidecar, and an archive identity and archived case naming that case, release, block, seed and filter kind. Extra result files are
rejected; a missing or failing record refuses the full report; `--partial` admits what passes and labels the counts. The accepted native
records of seeds 4201 and 4202 (ensemble block, release 496fdb6) are the paired baselines (same latent noise path).

Per record and window: rate, drive, total BOLD (coef[0..2, w, 0]) and local-plus-incoming BOLD (bold_component_coef[0] + [1]) band
coefficients; signed FC over 82 nodes (3,321 edges); comparison with the paired native (r, RMSE, node-paired power ratio), mean FC, FC-SC
alignment, the empirical fitting-target score in the fitting convention (rectify, cap, Fisher), the between-seed r within each arm, the
component band powers (local, incoming, direct; same spectral scale; not causal fractions), the inherited resolution flags, regime
diagnostics (rate range, carrier frequency, Kuramoto order, physical counters, negative delivered samples). Input: the measured delivered
input band powers at native cadence against the white reference and the digital gains, the onset intervals and the warm-up. Linear
transfer and leakage are APPROXIMATE DIAGNOSTICS, quarantined from the primary results (noise_spectrum_preparation_review.md): binwise
multiplication of windowed input coefficients by the transfer is not the windowed output of the linear system (windowing and filtering do
not commute), the native reconstruction from the low-pass input divided by its bin response is not exact, and the coarse leakage figure
(archived coarse band powers spread uniformly, mean Hann kernel, distances below two bins ignored) omits near-edge main-lobe spill and is
not conservative: a unit cosine at 0.1004 Hz gives an exact ISO power of 0.2878 against an estimate of 4.5e-7 (report_witnesses.json).
Neither is a linear-regime test, a measured floor, or evidence that an arm is linear; excess-ISO claims need a separately validated
finite-window linear null. Admission binds every record to its submitted release-bound case (cases/), to the queue and manifest
identities, and to r1_noise_spectrum.verify_record (full archived case, filter, closure, retention, witnesses).

    ../.venv/bin/python r1_noise_spectrum_report.py [<out_dir>] [--partial]   production records (default out_dir)
    ../.venv/bin/python r1_noise_spectrum_report.py --fixture                 the compressed fixture records (bypass, hpnoise, lpnoise) against the frozen fixture native
    ../.venv/bin/python r1_noise_spectrum_report.py --witness                 saved-data refusal witnesses on the fixture records
"""
import json, os, shutil, sys, tempfile, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import network82_calib as cal, noise_compare as nc, hemodynamics as hd
import r1_core as rc, r1_observe as ro, r1_stage2 as s2, r1_stage3 as s3, r1_fc_score_saved as fs, r1_q2isominus as qim, r1_noise_ens as ne, r1_noise_ens_report as ner, r1_noise_spectrum as ns

IX = np.triu_indices(82, 1); OBS = ("rate", "drive", "BOLD", "BOLD_local_incoming"); COEF_ROW = dict(rate=0, drive=1, BOLD=2); COMP = ("local", "incoming", "direct")
SIGNALS = ("rate", "local", "incoming", "drive"); SPEC_BANDS = ((0.0, 0.01), (0.01, 0.1), (0.1, 1.0), (1.0, 5.0))


def load_full(archive, sha):
    """ner.load_record plus the arrays this block reports on."""
    d = ner.load_record(archive, sha); p = os.path.join(rc.ROOT, archive); d["raw"] = {}
    with np.load(p) as a:
        for k in ("scale", "var", "bold_component_coef", "rate_window", "f_cross", "kuramoto", "physical_ok", "counters", "nnegdeliv_total", "nneg_onset", "sender_delivered_min", "delivered_min", "bandpow", "bold_mu", "bold_status", "carrier_status"):
            d["raw"][k] = a[k]
        d["input"] = {k: a[k] for k in a.files if k.startswith("input_")}
    side = json.load(open(p[:-4] + ".json")); d["meta"] = side["meta"]; d["case"] = side["meta"]["case"]; d["identity"] = side["identity"]
    sc = d["spectral_scale"]; d["comp_power"] = {c: sc * np.sum(np.abs(d["raw"]["bold_component_coef"][k]) ** 2, axis=-1) for k, c in enumerate(COMP)}       # (window, node)
    return d


def admit_production(out_dir, partial=False):
    """Declared cases of the manifest, each bound to its submitted release-bound case file (cases/<id>.json), to the queue case plus the
    release, to a job_done row of the closed block, to a worker result with status ok, to an archive hash equal across ledger, result and
    sidecar, and to r1_noise_spectrum.verify_record (archive identity, complete archived case, filter, closure, retention, observation
    witness, latent identity). Extra result files are rejected; problems refuse the full report unless partial."""
    man = json.load(open(os.path.join(out_dir, "manifest.json"))); led = json.load(open(os.path.join(out_dir, "ledger.json")))["rows"]; pr = []
    queue = {c["id"]: c for c in json.load(open(os.path.join(out_dir, "queue.json")))["queue"]}
    opens = [r for r in led if r.get("kind") == "block_open"]
    if not opens:
        raise RuntimeError("no block_open in the ledger")
    release = opens[-1]["release"]; dones = [r for r in led if r.get("kind") == "block_done" and r.get("release") == release]
    if not dones:
        pr.append(f"block {release} not closed (no block_done)")
    elif dones[-1].get("stopped"):
        pr.append(f"block {release} stopped: {dones[-1]['stopped']}")
    if man.get("queue_sha256") and man["queue_sha256"] != rc.sha(os.path.join(out_dir, "queue.json")):
        pr.append("queue file differs from the manifest")
    jobs = {r["job"]: r for r in led if r.get("kind") == "job_done" and r.get("release", release) == release}
    ids = {d["id"] for d in man["declared"]}; src = {}
    for fn in os.listdir(os.path.join(out_dir, "results")):
        if fn.endswith(".json") and fn[:-5] not in ids:
            pr.append(f"undeclared result file {fn}")
    for d in man["declared"]:
        cid, seed, arm = d["id"], d["seed"], d["arm"]; j = jobs.get(cid); cp = os.path.join(out_dir, "cases", cid + ".json")
        if j is None:
            pr.append(f"{cid}: no job_done row for release {release}"); continue
        if not os.path.exists(cp):
            pr.append(f"{cid}: submitted case file missing"); continue
        c = json.load(open(cp)); q = queue.get(cid)
        if q is None or json.loads(json.dumps(dict(q, release=release), default=str)) != c:
            pr.append(f"{cid}: submitted case differs from the queue case with release {release}"); continue
        if not (c.get("release") == release and c.get("id") == cid and c.get("seed") == seed and c.get("noise_filter", {}).get("kind") == arm):
            pr.append(f"{cid}: submitted case does not match the declared identity"); continue
        rp = os.path.join(out_dir, "results", cid + ".json")
        if not os.path.exists(rp):
            pr.append(f"{cid}: result missing"); continue
        r = json.load(open(rp)); arc = os.path.join(rc.ROOT, j["archive"])
        if j["archive"] != os.path.relpath(os.path.join(out_dir, "records", cid + ".npz"), rc.ROOT):
            pr.append(f"{cid}: ledger archive path differs from the block's record path"); continue
        ok, _, problems = ns.verify_record(c, r, out_dir, j.get("exit_code", 0), j.get("error") if j.get("kind") == "job_failed" else None)
        if not ok:
            pr.append(f"{cid}: verify_record refuses: " + "; ".join(problems)); continue
        h = rc.sha(arc)
        if not (h == j.get("npz_sha256") == r.get("npz_sha256")):
            pr.append(f"{cid}: archive hash differs between file, ledger and result"); continue
        src[arm, seed] = (os.path.relpath(arc, rc.ROOT), h)
    adm = dict(release=release, declared=len(man["declared"]), admitted=len(src), problems=pr, partial=partial)
    if pr and not partial:
        raise RuntimeError("report refused:\n" + "\n".join(pr))
    natives = {sd: (ns.baseline(sd)["archive"], ns.baseline(sd)["npz_sha256"]) for sd in sorted({sd for _, sd in src})}
    return src, natives, adm


def admit_fixture():
    """The three fixture records through verify_record against their fixture case files (release fixture); the frozen ensemble fixture
    native of the same seed is the paired baseline."""
    sd = ns.SEEDS[0]; src = {}; pr = []
    for kind in ("none",) + ns.ARMS:
        cid = f"s3b_{ns.PREFIX}{kind}_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms"; c = json.load(open(os.path.join(ns.FIX_DIR, "cases", cid + ".json"))); r = json.load(open(os.path.join(ns.FIX_DIR, "results", cid + ".json")))
        ok, arc, problems = ns.verify_record(c, r, ns.FIX_DIR, 0, None)
        if not ok:
            pr.append(f"{cid}: " + "; ".join(problems)); continue
        src[kind, sd] = (arc, r["npz_sha256"])
    if pr:
        raise RuntimeError("fixture report refused:\n" + "\n".join(pr))
    fr = os.path.join(ne.FIX_DIR, "records", f"s3b_q2enative_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms.npz"); natives = {sd: (os.path.relpath(fr, rc.ROOT), json.load(open(fr[:-4] + ".json"))["npz_sha256"])}
    return src, natives, dict(release="fixture", declared=3, admitted=3, problems=[], partial=False, fixture=True)


def corr_c(a, b):
    """Complex coefficient correlation |<a, b>| / (|a| |b|) over all entries."""
    a = a.ravel(); b = b.ravel(); return float(abs(np.vdot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)))


def linear_setup(case):
    S = s3.setup(); st = qim.setting(S, case); S2 = s2.setup(); cnet, _ = s2.make_cnet(S2, case["mu"], case["alpha"], case["beta_over_H"], case["G"]); pd = s2.port_data(cnet, st["x"])
    return dict(pd=pd, W=np.asarray(S["net"]["W"], float), dt=case["dt"], coef_aa=nc.butter2_lowpass(nc.AA_CUTOFF_HZ, case["dt"]))


def linear_prediction(L, A_in, f_bins, bold_mu):
    """Predicted normalized band coefficients (rate, drive, BOLD) per node and bin from the normalized input coefficients A_in (node, bin)."""
    N, nb = A_in.shape; out = dict(rate=np.zeros((N, nb), complex), drive=np.zeros((N, nb), complex), BOLD=np.zeros((N, nb), complex))
    for k, f in enumerate(f_bins):
        T = s2.transfers(L["pd"], f); haa = nc.butter2_response(L["coef_aa"], f, L["dt"]); hh = hd.transfer(f)[0]
        x = T["TX"] @ A_in[:, k] * haa; out["rate"][:, k] = T["Tr"] @ A_in[:, k] * haa; out["drive"][:, k] = x; out["BOLD"][:, k] = hh * x / bold_mu
    return out


def hann_leak_kernel(nu):
    """Mean over fractional bin offsets of the normalized periodic-Hann power kernel |W|^2 at integer bin distance nu (>= 2)."""
    x = nu + np.linspace(0.0, 1.0, 64, endpoint=False); W = np.sin(np.pi * x) / (np.pi * x) / (1.0 - x ** 2); return float(np.mean(W ** 2))


_KTAB = {}


def hann_kernel_cumsum(nmax):
    """Cumulative sum of the mean Hann power kernel over integer bin distances 0..nmax (zero below distance 2; exact average below 64,
    the asymptotic 1 / (2 pi^2 nu^2 (nu^2 - 1)^2) beyond)."""
    if nmax not in _KTAB:
        K = np.zeros(nmax + 1); top = min(64, nmax + 1)
        for n in range(2, top):
            K[n] = hann_leak_kernel(n)
        if nmax >= 64:
            nu = np.arange(64, nmax + 1, dtype=float); K[64:] = 1.0 / (2.0 * np.pi ** 2 * nu ** 2 * (nu ** 2 - 1.0) ** 2)
        _KTAB[nmax] = np.cumsum(K)
    return _KTAB[nmax]


def leakage_estimate(d, w, s_row, sig_name):
    """ISO-band power the Hann estimator receives from the series' own out-of-band power: coarse band powers (0.5-ms store) and the remaining
    variance spread uniformly within their frequency ranges, summed through the mean Hann power kernel over all band bins; per node. An
    estimate, not a bound."""
    lo_w, hi_w = d["case"]["windows"][w]; T = float(hi_w - lo_w); df = 1.0 / T; nb = d["coef"]["rate"][w].shape[-1]; fb = 0.01 + np.arange(nb) * df; nyq = 1.0 / (2 * rc.STORE_R)
    var = d["raw"]["var"][s_row, w, 0]
    if sig_name in SIGNALS:
        si = SIGNALS.index(sig_name); bp = d["raw"]["bandpow"][w, si]                                                                       # (band, node)
        parts = [(lo, hi, bp[b]) for b, (lo, hi) in enumerate(SPEC_BANDS) if hi <= 0.01 or lo >= 0.1]; parts.append((5.0, nyq, np.clip(var - bp.sum(0), 0.0, None)))
    else:
        parts = [(0.1, nyq, np.clip(var - d["power_nodes"][sig_name][w], 0.0, None))]
    nmax = int(np.ceil(nyq / df)) + 2; C = hann_kernel_cumsum(nmax); leak = np.zeros(var.size)
    for lo, hi, P in parts:
        nbins = max(int(round((hi - lo) / df)), 1); per_bin = P / nbins
        for f in fb:
            if lo >= f:
                nu0 = max(int(round((lo + 0.5 * df - f) / df)), 2); nu1 = max(int(round((hi - 0.5 * df - f) / df)), nu0)
            else:
                nu0 = max(int(round((f - (hi - 0.5 * df)) / df)), 2); nu1 = max(int(round((f - (lo + 0.5 * df)) / df)), nu0)
            nu1 = min(nu1, nmax); leak += (C[nu1] - C[nu0 - 1]) * per_bin
    return leak


def report(src, natives, adm, out_dir, tag=""):
    z_emp = cal.load_target(); data = {k: load_full(*v) for k, v in src.items()}; nat = {sd: load_full(*v) for sd, v in natives.items()}
    seeds = sorted({sd for _, sd in data}); arms = sorted({a for a, _ in data}); wn = 2; W_full = None; rows = dict(records=[], vs_native=[], between_seeds=[], arms=[], input=[], linear=[], leakage=[])
    first = next(iter(data.values())); L = linear_setup(first["case"]); W_full = L["W"]; Wv = W_full[IX]
    f_bins = None
    for (a, sd), d in sorted(data.items()):
        n0 = nat[sd]
        for w in range(wn):
            rw = d["raw"]["rate_window"][w]; ok = d["raw"]["physical_ok"]
            rows["records"].append(dict(arm=a, seed=sd, window=w + 1, closure=d["closure"], spectral_scale=d["spectral_scale"], component_power_witness_max_rel=d["component_power_witness_max_rel"],
                                        **{f"{o}_flags": int(d["flags"][o][w]) for o in COEF_ROW}, **{f"{o}_power_median": float(d["power"][o][w]) for o in OBS},
                                        **{f"{c}_power_median": float(np.median(d["comp_power"][c][w])) for c in COMP}, **{f"{o}_r_sc": ner.corr(ner.fc_edges(ner.cov_of(d["coef"][o][w])), Wv) for o in OBS},
                                        regime=dict(rate_mean_median=float(np.median(rw[:, 0])), rate_rms_median=float(np.median(rw[:, 1])), rate_min=float(np.min(rw[:, 2])), rate_max=float(np.max(rw[:, 3])), f_cross_median=float(np.nanmedian(d["raw"]["f_cross"][w])),
                                                    carrier_assessed=int(np.sum(d["raw"]["carrier_status"][w] == 0)), kuramoto=float(d["raw"]["kuramoto"][w, 1]), physical_ok_nodes=int(ok.sum()), negative_delivered_total=int(d["raw"]["nnegdeliv_total"].sum()),
                                                    sender_delivered_min=float(d["raw"]["sender_delivered_min"].min()), bold_unassessed=int(np.sum(d["raw"]["bold_status"] == 2))),
                                        native_regime=dict(rate_mean_median=float(np.median(n0["raw"]["rate_window"][w][:, 0])), rate_rms_median=float(np.median(n0["raw"]["rate_window"][w][:, 1])), f_cross_median=float(np.nanmedian(n0["raw"]["f_cross"][w])), kuramoto=float(n0["raw"]["kuramoto"][w, 1]))))
            for o in OBS:
                E = ner.fc_edges(ner.cov_of(d["coef"][o][w])); En = ner.fc_edges(ner.cov_of(n0["coef"][o][w])); pr = d["power_nodes"][o][w] / n0["power_nodes"][o][w]
                s_, zb = fs.score_edges(E, z_emp); sn, zn = fs.score_edges(En, z_emp)
                rows["vs_native"].append(dict(arm=a, seed=sd, observable=o, window=w + 1, r_native=ner.corr(E, En), rmse_native=ner.rmse(E, En), power_ratio_median=float(np.median(pr)), power_ratio_iqr=[float(np.percentile(pr, 25)), float(np.percentile(pr, 75))],
                                              mean_fc=float(E.mean()), mean_fc_native=float(En.mean()), r_sc=ner.corr(E, Wv), r_sc_native=ner.corr(En, Wv), empirical_z_r=(s_["z_pearson"] if s_ else None), empirical_z_rmse=(s_["z_rmse"] if s_ else None), empirical_z_r_native=(sn["z_pearson"] if sn else None)))
            # input spectra
            inp = d["input"]; nf = d["meta"]["noise_filter"]; wv = d["meta"]["input_spectra"]["white_var"]; frac = np.array(nf["expected_band_fraction"]["filtered"]); white = np.array(nf["expected_band_fraction"]["white"])
            bp = np.median(inp["input_bandpow"][w], axis=1); rows["input"].append(dict(arm=a, seed=sd, window=w + 1, bands_hz=nf["expected_band_fraction"]["bands_hz"], measured_median=bp.tolist(), expected_filtered=(wv * frac).tolist(), expected_white=(wv * white).tolist(),
                                                                                         ratio_measured_over_expected=(bp / (wv * frac)).tolist(), iso_power_median=float(np.median(inp["input_iso_power"][w])), iso_over_white=float(np.median(inp["input_iso_power"][w]) / (wv * white[1])),
                                                                                         var_median=float(np.median(inp["input_var"][w])), var_over_white=float(np.median(inp["input_var"][w]) / wv),
                                                                                         onset_bandpow_median={str(iv): np.median(inp["input_onset_bandpow"][o_], axis=1).tolist() for o_, iv in enumerate(d["meta"]["input_spectra"].get("onset_abs_used", d["meta"]["input_spectra"]["onset_abs"]))} if w == 0 else None,
                                                                                         warmup_var_1s_over_ref_median=(np.median(inp["input_var_1s"] / inp["input_var_ref"][:, None], axis=0).tolist() if w == 0 else None),
                                                                                         witness=d["meta"]["input_witness"], latent=d["meta"]["latent"]))
            # linear transfer
            nb = d["coef"]["rate"][w].shape[-1]; T_win = d["case"]["windows"][w][1] - d["case"]["windows"][w][0]; f_bins = 0.01 + np.arange(nb) * (1.0 / T_win)
            A_in = np.sqrt(inp["input_iso_scale"][w]) * inp["input_iso_coef"][w]; mu = d["raw"]["bold_mu"]; pred = linear_prediction(L, A_in, f_bins, mu)
            lin = dict(arm=a, seed=sd, window=w + 1, bins=int(nb), f_first=float(f_bins[0]), f_last=float(f_bins[-1]))
            lin["status"] = "approximate diagnostic: binwise transfer times windowed input coefficients is not the windowed output of the linear system; not a linear-regime test or a measured floor"
            for o in ("rate", "drive", "BOLD"):
                A_act = np.sqrt(d["raw"]["scale"][COEF_ROW[o], w, 0]) * d["coef"][o][w]; Pa = np.sum(np.abs(A_act) ** 2, -1); Pp = np.sum(np.abs(pred[o]) ** 2, -1); ratio = Pa / Pp
                lin[o] = dict(power_actual_over_predicted_median=float(np.median(ratio)), power_actual_over_predicted_iqr=[float(np.percentile(ratio, 25)), float(np.percentile(ratio, 75))], coefficient_correlation=corr_c(A_act, pred[o]),
                              residual_norm_over_actual=float(np.linalg.norm(A_act - pred[o]) / np.linalg.norm(A_act)), residual_norm_over_actual_median_node=float(np.median(np.linalg.norm(A_act - pred[o], axis=-1) / np.linalg.norm(A_act, axis=-1))),
                              fc_r_actual_vs_predicted=ner.corr(ner.fc_edges(ner.cov_of(A_act)), ner.fc_edges(ner.cov_of(pred[o]))), predicted_r_sc=ner.corr(ner.fc_edges(ner.cov_of(pred[o])), Wv), predicted_power_median=float(np.median(Pp)))
            if a == "lpnoise":                                                                                             # native prediction from the low-pass input deconvolved at the bins
                H = ns.response(ns.design("lpnoise"), f_bins); A_nat = A_in / H[None, :]; predn = linear_prediction(L, A_nat, f_bins, n0["raw"]["bold_mu"]); lin["native_from_lp_input"] = dict(status="approximate: the low-pass window coefficients divided by the bin response do not recover the native finite-window input exactly")
                for o in ("rate", "drive", "BOLD"):
                    A_act = np.sqrt(n0["raw"]["scale"][COEF_ROW[o], w, 0]) * n0["coef"][o][w]; Pa = np.sum(np.abs(A_act) ** 2, -1); Pp = np.sum(np.abs(predn[o]) ** 2, -1); ratio = Pa / Pp
                    lin["native_from_lp_input"][o] = dict(power_actual_over_predicted_median=float(np.median(ratio)), power_actual_over_predicted_iqr=[float(np.percentile(ratio, 25)), float(np.percentile(ratio, 75))], coefficient_correlation=corr_c(A_act, predn[o]), residual_norm_over_actual=float(np.linalg.norm(A_act - predn[o]) / np.linalg.norm(A_act)),
                                                          fc_r_actual_vs_predicted=ner.corr(ner.fc_edges(ner.cov_of(A_act)), ner.fc_edges(ner.cov_of(predn[o]))), predicted_r_sc=ner.corr(ner.fc_edges(ner.cov_of(predn[o])), Wv), min_abs_H_lp_at_bins=float(np.min(np.abs(H))))
            rows["linear"].append(lin)
            # finite-window leakage estimate
            lk = dict(arm=a, seed=sd, window=w + 1, status="approximate, nonconservative coarse estimate: omits near-edge main-lobe spill (report_witnesses.json estimator tones); not a resolution decision")
            for o, sname in (("rate", "rate"), ("drive", "drive"), ("BOLD", "BOLD")):
                leak = leakage_estimate(d, w, COEF_ROW[o], sname); Pa = d["power_nodes"][o][w]
                lk[o] = dict(leak_estimate_median=float(np.median(leak)), leak_over_actual_median=float(np.median(leak / Pa)), leak_over_actual_max=float(np.max(leak / Pa)), variance_median=float(np.median(d["raw"]["var"][COEF_ROW[o], w, 0])))
            rows["leakage"].append(lk)
    for a in arms:
        S_ = [sd for sd in seeds if (a, sd) in data]
        for o in OBS:
            for w in range(wn):
                E = {sd: ner.fc_edges(ner.cov_of(data[a, sd]["coef"][o][w])) for sd in S_}; En = {sd: ner.fc_edges(ner.cov_of(nat[sd]["coef"][o][w])) for sd in S_}
                for i, s1 in enumerate(S_):
                    for s2_ in S_[i + 1:]:
                        rows["between_seeds"].append(dict(arm=a, observable=o, window=w + 1, seed_a=s1, seed_b=s2_, r=ner.corr(E[s1], E[s2_]), r_native=ner.corr(En[s1], En[s2_])))
                if S_:
                    Z = {sd: fs.score_edges(E[sd], z_emp)[1] for sd in S_}; mean_fc = np.mean([E[sd] for sd in S_], 0)
                    emp = fs.ensemble({w: [Z[sd] for sd in S_]}, z_emp)["windows"][str(w)] if all(z is not None for z in Z.values()) else None
                    Zn = {sd: fs.score_edges(En[sd], z_emp)[1] for sd in S_}; empn = fs.ensemble({w: [Zn[sd] for sd in S_]}, z_emp)["windows"][str(w)] if all(z is not None for z in Zn.values()) else None
                    rows["arms"].append(dict(arm=a, observable=o, window=w + 1, n=len(S_), mean_fc_r_sc=ner.corr(mean_fc, Wv), mean_fc_r_native_mean=ner.corr(mean_fc, np.mean([En[sd] for sd in S_], 0)), empirical_z_r=(emp["pearson"] if emp else None), empirical_z_rmse=(emp["rmse"] if emp else None),
                                             native_mean_fc_r_sc=ner.corr(np.mean([En[sd] for sd in S_], 0), Wv), native_empirical_z_r=(empn["pearson"] if empn else None),
                                             power_median_over_seeds=float(np.median([data[a, sd]["power"][o][w] for sd in S_])), native_power_median_over_seeds=float(np.median([nat[sd]["power"][o][w] for sd in S_])), flags_total=(int(sum(data[a, sd]["flags"][o][w] for sd in S_)) if o in COEF_ROW else None)))
    scope = (f"External-noise spectrum block, release {adm['release']}: arms {arms}, seeds {seeds}, paired with the accepted native records of the same seeds (same latent PCG64 path). Signed FC over 82 nodes, 3,321 edges, primary band 0.01-0.1 Hz, "
             f"windows {first['case']['onset']['windows_abs']} s absolute. Arm-against-native comparisons are path-matched intervention contrasts; the two seeds are a small reproducibility sample and do not support a population-level estimate. The empirical score uses the fitting target and "
             "convention (rectify, cap, Fisher), not held-out validation. Component band powers are observation terms under one normalization, not causal fractions. Resolution flags are the inherited low-band screen. The linear-transfer and leakage "
             "entries are approximate diagnostics quarantined from the primary results: not a linear-regime test, not a measured floor, not evidence that an arm is linear; excess-ISO claims need a separately validated finite-window linear null. "
             "Paired latent noise controls the input realization, not finite-realization uncertainty; two seeds are a limited reproducibility check; intervention outcomes are reported separately from any source attribution.")
    approx = dict(status="APPROXIMATE DIAGNOSTICS, not primary results: see noise_spectrum_preparation_review.md; not a linear-regime test, a measured floor or evidence of linearity; the leakage figure is nonconservative (estimator tone witnesses in report_witnesses.json)",
                  linear=rows.pop("linear"), leakage=rows.pop("leakage"))
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), admission=adm, sources={f"{a}_seed{sd}": dict(archive=p, sha256=h) for (a, sd), (p, h) in sorted(src.items())}, natives={str(sd): dict(archive=p, sha256=h) for sd, (p, h) in natives.items()},
               inputs=dict(empirical_target=os.path.relpath(cal.TARGET, rc.ROOT), empirical_target_sha256=rc.sha(cal.TARGET), empirical_target_pinned_sha256=cal.TARGET_SHA, sc_W_sha=s3.sha_arr(W_full), atlas=os.path.relpath(ns.ATLAS, rc.ROOT), atlas_sha256=rc.sha(ns.ATLAS),
                           report_script_sha256=rc.sha(os.path.abspath(__file__)), driver_sha256=rc.sha(os.path.join(HERE, "r1_noise_spectrum.py"))), scope=scope, **rows, approximate_diagnostics=approx)
    os.makedirs(out_dir, exist_ok=True); json.dump(out, open(os.path.join(out_dir, f"spectrum_report{tag}.json"), "w"), indent=1, default=float)
    f3 = lambda v: ("–" if v is None else (f"{v:.3f}" if abs(v) >= 1e-3 or v == 0 else f"{v:.2e}"))
    L_ = [f"# External-noise spectrum test{' (fixture)' if adm.get('fixture') else ''}", "", scope, "", f"Admission: release {adm['release']}; {adm['admitted']} of {adm['declared']} declared records admitted" + (f"; PARTIAL, problems: {adm['problems']}" if adm["problems"] else "") + ".", "",
          "| Arm | Seed | Window | Observable | Power arm/native (median) | FC r vs native | FC–SC arm / native | Empirical z-r arm / native | Flags |", "|---|---|---|---|---:|---:|---:|---:|---:|"]
    for r in rows["vs_native"]:
        fl = next(x for x in rows["records"] if x["arm"] == r["arm"] and x["seed"] == r["seed"] and x["window"] == r["window"]).get(f"{r['observable']}_flags")
        L_.append(f"| {r['arm']} | {r['seed']} | {r['window']} | {r['observable']} | {f3(r['power_ratio_median'])} | {f3(r['r_native'])} | {f3(r['r_sc'])} / {f3(r['r_sc_native'])} | {f3(r['empirical_z_r'])} / {f3(r['empirical_z_r_native'])} | {'–' if fl is None else fl} |")
    L_ += ["", "Approximate diagnostics (quarantined; not a linear-regime test, not a measured floor, leakage estimate nonconservative):", "",
           "| Arm | Seed | Window | Input ISO power / white | Input variance / white | Rate actual/linear | Drive actual/linear | BOLD actual/linear | BOLD FC r actual vs linear | Coarse leak/actual rate | Coarse leak/actual BOLD |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for li, ii, lk in zip(approx["linear"], rows["input"], approx["leakage"]):
        L_.append(f"| {li['arm']} | {li['seed']} | {li['window']} | {f3(ii['iso_over_white'])} | {f3(ii['var_over_white'])} | {f3(li['rate']['power_actual_over_predicted_median'])} | {f3(li['drive']['power_actual_over_predicted_median'])} | {f3(li['BOLD']['power_actual_over_predicted_median'])} | {f3(li['BOLD']['fc_r_actual_vs_predicted'])} | {f3(lk['rate']['leak_over_actual_median'])} | {f3(lk['BOLD']['leak_over_actual_median'])} |")
        if "native_from_lp_input" in li:
            n_ = li["native_from_lp_input"]; L_.append(f"| native (via lp input) | {li['seed']} | {li['window']} | 1 (white) | 1 (white) | {f3(n_['rate']['power_actual_over_predicted_median'])} | {f3(n_['drive']['power_actual_over_predicted_median'])} | {f3(n_['BOLD']['power_actual_over_predicted_median'])} | {f3(n_['BOLD']['fc_r_actual_vs_predicted'])} | – | – |")
    L_ += ["", "| Arm | Seed | Window | Rate mean / RMS (median) | Rate min–max | Carrier Hz (median; nodes assessed) | Kuramoto | Physical-ok nodes | Negative delivered | Local / incoming / direct BOLD power (median) |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows["records"]:
        g = r["regime"]; L_.append(f"| {r['arm']} | {r['seed']} | {r['window']} | {f3(g['rate_mean_median'])} / {f3(g['rate_rms_median'])} | {f3(g['rate_min'])}–{f3(g['rate_max'])} | {f3(g['f_cross_median']) if g['f_cross_median'] > 0 else 'unassessed'} ({g['carrier_assessed']}) | {f3(g['kuramoto'])} | {g['physical_ok_nodes']} | {g['negative_delivered_total']} | {r['local_power_median']:.2e} / {r['incoming_power_median']:.2e} / {r['direct_power_median']:.2e} |")
    L_ += ["", "Between-seed FC r within each arm (and the natives' value), the ensemble rows, the input band table against the digital gains, the onset intervals, the warm-up, the witness and latent fields are in the JSON; the linear and leakage entries (with coefficient residual norms) are under approximate_diagnostics. "
           "Powers are the archived primary-band Hann powers. Nothing here is a causal fraction, an equivalence test or a linear-regime test."]
    open(os.path.join(out_dir, f"spectrum_report{tag}.md"), "w").write("\n".join(L_) + "\n"); print("\n".join(L_)); return out


def estimator_tone_witness(freqs=(0.1004, 0.101, 0.105, 0.2), T=1000.0):
    """Exact production-cadence Hann ISO power of a unit cosine outside the band against the coarse leakage estimate (the tone's power 0.5
    placed in the [0.1, 1) band of a synthetic record). Witness against the coarse estimator, not about the records."""
    n = rc.steps(T, rc.STORE_R); t = ro.times(n, rc.STORE_R); rows = []
    for f in freqs:
        y = np.cos(2 * np.pi * f * t); _, _, P = ro.band(y, rc.STORE_R)
        d = dict(case=dict(windows=[[0.0, T]], onset=dict(t_total=3000.0)), coef=dict(rate=[np.zeros((1, 91))]), raw=dict(var=np.full((3, 1, 1), 0.5), bandpow=np.zeros((1, 4, 4, 1))), power_nodes=dict(BOLD=[np.zeros(1)]))
        d["raw"]["bandpow"][0, 0, 2, 0] = 0.5; est = float(leakage_estimate(d, 0, 0, "rate")[0])
        rows.append(dict(frequency_hz=f, exact_hann_iso_power=float(P), coarse_estimate=est, exact_over_estimate=float(P / est) if est > 0 else None))
    off = [r for r in rows if r["frequency_hz"] in (0.1004, 0.101)]
    return dict(rows=rows, statement="near the band edge (0.1004, 0.101 Hz) the exact Hann ISO power exceeds the coarse estimate by five to six orders of magnitude (near-edge main-lobe spill omitted: the estimate is not conservative); for tones exactly on a bin (0.105, 0.2 Hz) the periodic Hann leaks nothing into the band and the estimate overstates; the estimate is therefore not an error bound in either direction and stays outside the resolution decision",
                pass_=bool(all(r["exact_over_estimate"] and r["exact_over_estimate"] > 1e3 for r in off)))


def witness_main():
    """Refusals on saved data: a consistent temporary block is admitted; an undeclared result, a missing completion, a failed witness, a NaN
    coefficient, a mutated archived filter cutoff, a mutated archived window, and a retention set to false are refused. Plus the estimator
    tone witness. Originals are never modified (temporary copies)."""
    src, natives, adm = admit_fixture(); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z")); tmp = tempfile.mkdtemp(prefix="nsrep_witness_")
    try:
        cases = [json.load(open(os.path.join(ns.FIX_DIR, "cases", f"s3b_{ns.PREFIX}{k}_a1_b0.5_ell0.6_c100_seed{ns.SEEDS[0]}_dt0.25ms.json"))) for k in ns.ARMS]
        def build(release="fixture", drop_done=None, extra_result=None, bad_witness=None, nan_case=None, mutate_case=None, bad_retention=None):
            d = tempfile.mkdtemp(dir=tmp)
            for sub in ("results", "records", "cases"):
                os.makedirs(os.path.join(d, sub))
            rows = [dict(kind="block_open", release=release)]; declared = []; queue = []
            for c in cases:
                cid = c["id"]; r = json.load(open(os.path.join(ns.FIX_DIR, "results", cid + ".json"))); arc = os.path.join(ns.FIX_DIR, "records", cid + ".npz"); dst = os.path.join(d, "records", cid + ".npz")
                shutil.copy(arc, dst); side = json.load(open(arc[:-4] + ".json")); side["identity"]["release"] = release; side["meta"]["case"]["release"] = release
                sub = dict(c, release=release); queue.append(dict(c, release=None)); json.dump(sub, open(os.path.join(d, "cases", cid + ".json"), "w"), indent=1, default=str)
                if mutate_case and mutate_case[0] == cid:
                    mutate_case[1](side["meta"]["case"])
                if nan_case == cid:
                    with np.load(dst) as a:
                        arrs = {k: a[k] for k in a.files}
                    arrs["coef"][2, 0, 0, 0, 0] = np.nan; np.savez(dst, **arrs)
                h = rc.sha(dst); side["npz_sha256"] = h; json.dump(side, open(dst[:-4] + ".json", "w")); r["npz_sha256"] = h
                if bad_witness == cid:
                    r["input_witness"] = dict(r["input_witness"], pass_=False)
                if bad_retention == cid:
                    r["retention"] = dict(retired=False)
                json.dump(r, open(os.path.join(d, "results", cid + ".json"), "w")); declared.append(dict(id=cid, model="ping", seed=c["seed"], arm=c["noise_filter"]["kind"]))
                if drop_done != cid:
                    rows.append(dict(kind="job_done", job=cid, release=release, archive=os.path.relpath(dst, rc.ROOT), npz_sha256=h, exit_code=0))
            rows.append(dict(kind="block_done", release=release, stopped=None)); json.dump(dict(rows=rows), open(os.path.join(d, "ledger.json"), "w"))
            if extra_result:
                json.dump(dict(status="ok", id=extra_result), open(os.path.join(d, "results", extra_result + ".json"), "w"))
            qp = os.path.join(d, "queue.json"); json.dump(dict(queue=queue), open(qp, "w"), indent=1, default=str)
            json.dump(dict(declared=declared, block="fit_noisespectrum", queue_sha256=rc.sha(qp)), open(os.path.join(d, "manifest.json"), "w")); return d
        def attempt(d, run_report=False):
            try:
                s_, n_, a_ = admit_production(d)
                if run_report:
                    report(s_, n_, a_, d, tag="_witness")
                return dict(refused=False, admitted=a_["admitted"])
            except Exception as e:
                return dict(refused=True, error=str(e)[:400])
        cid0 = cases[0]["id"]
        def cutoff(mc):
            mc["noise_filter"]["cutoff_hz"] = 2.0
        def window(mc):
            mc["windows"] = [[0.0, 100.0], [100.0, 200.0]]
        def sos(mc):
            mc["noise_filter"]["sos"] = (np.asarray(mc["noise_filter"]["sos"]) * (1 + 1e-9)).tolist()
        tests = dict(consistent_block_admitted=(build(), False), undeclared_result_refused=(build(extra_result="s3b_q2shpnoise_undeclared"), True), missing_completion_refused=(build(drop_done=cid0), True),
                     failed_witness_refused=(build(bad_witness=cid0), True), nan_refused=(build(nan_case=cid0), True), mutated_archived_cutoff_refused=(build(mutate_case=(cid0, cutoff)), True),
                     mutated_archived_window_refused=(build(mutate_case=(cid0, window)), True), mutated_archived_sos_refused=(build(mutate_case=(cid0, sos)), True), retention_false_refused=(build(bad_retention=cid0), True))
        for name, (d, expect_refusal) in tests.items():
            r = attempt(d, run_report=(name == "nan_refused")); r["pass_"] = bool(r["refused"] == expect_refusal and (expect_refusal or r.get("admitted") == 2)); out[name] = r
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out["estimator_tones"] = estimator_tone_witness()
    out["pass_all"] = bool(all(v["pass_"] for k, v in out.items() if isinstance(v, dict)))
    json.dump(out, open(os.path.join(ns.OUT, "report_witnesses.json"), "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str)); return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; flags = [a for a in sys.argv[1:] if a.startswith("--")]
    if "--witness" in flags:
        witness_main()
    elif "--fixture" in flags:
        src, natives, adm = admit_fixture(); report(src, natives, adm, ns.OUT, tag="_fixture")
    else:
        out_dir = args[0] if args else ns.OUT; src, natives, adm = admit_production(out_dir, partial="--partial" in flags); report(src, natives, adm, out_dir)
