"""Report for the initial-condition sensitivity block (notes/2026-10-23_kaiti_synthesis/ping_minus_ic_handoff.md, 2230393). Saved data only.

Admission (production): the manifest declares the four cases (path seed, state seed, x_init hash); every declared case needs its submitted
release-bound case file equal to the queue case plus the release, a ledger job_done row of the closed block, a worker result with status
ok, r1_ping_ic.verify_record (archive identity with the initial-state hash, complete archived case, archived x_init hashing to the pin,
worker state check, startup witness, closure, retention) and an archive hash equal across ledger, result and sidecar. Extra result files
are rejected; problems refuse the full report unless `--partial`. The accepted equilibrium-start records of the same path seeds are the
baselines (same latent noise path).

Per record and window, against its baseline: signed FC r and RMSE for rate, drive, total BOLD and local-plus-incoming BOLD, node-paired
band-power ratios, mean FC, FC-SC and empirical fitting-target scores for both, the final-state difference relative to the baseline's own
excursion from the equilibrium, component closure, inherited flags and regime diagnostics. Startup: the 1-s replays (record start against
the equilibrium start under the same path) and the archived 10-s onset diagnostics against the baseline's, with the difference at the
end of the 600-s pre-retention interval relative to its start (decay is reported, not assumed). Dependence: for each state the FC
agreement between the two paths (against the natives' value) and for each path the agreement between the two states. Four records are a
sensitivity test, not independent noise realizations or an equivalence test.

    ../.venv/bin/python r1_ping_ic_report.py [<out_dir>] [--partial]
    ../.venv/bin/python r1_ping_ic_report.py --fixture
    ../.venv/bin/python r1_ping_ic_report.py --witness                 saved-data witnesses: 2 x 2 dependence indexing with independent correlations; admission refusals
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import network82_calib as cal
import r1_core as rc, r1_stage3 as s3, r1_fc_score_saved as fs, r1_noise_ens as ne, r1_noise_ens_report as ner, r1_ping_ic as ic

IX = np.triu_indices(82, 1); OBS = ("rate", "drive", "BOLD", "BOLD_local_incoming"); COEF_ROW = dict(rate=0, drive=1, BOLD=2); COMP = ("local", "incoming", "direct")


def load_full(archive, sha):
    d = ner.load_record(archive, sha); p = os.path.join(rc.ROOT, archive); d["raw"] = {}
    with np.load(p) as a:
        for k in ("final", "rate_window", "f_cross", "kuramoto", "physical_ok", "nnegdeliv_total", "sender_delivered_min", "bold_status", "carrier_status", "onset_t", "onset_rate_mean", "onset_env_mean", "bold_component_coef"):
            d["raw"][k] = a[k]
        for k in ("x_init", "x_init_minus_equilibrium", "startup_rate_1s", "startup_env_1s", "startup_rate_1s_equilibrium", "startup_env_1s_equilibrium"):
            if k in a.files:
                d["raw"][k] = a[k]
    side = json.load(open(p[:-4] + ".json")); d["meta"] = side["meta"]; d["case"] = side["meta"]["case"]; d["identity"] = side["identity"]
    sc = d["spectral_scale"]; d["comp_power"] = {c: sc * np.sum(np.abs(d["raw"]["bold_component_coef"][k]) ** 2, axis=-1) for k, c in enumerate(COMP)}
    return d


def admit_production(out_dir, partial=False):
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
    if man.get("queue_sha256") != rc.sha(os.path.join(out_dir, "queue.json")):
        pr.append("queue file differs from the manifest")
    jobs = {r["job"]: r for r in led if r.get("kind") == "job_done" and r.get("release", release) == release}
    ids = {d["id"] for d in man["declared"]}; src = {}
    for fn in os.listdir(os.path.join(out_dir, "results")):
        if fn.endswith(".json") and fn[:-5] not in ids:
            pr.append(f"undeclared result file {fn}")
    for d in man["declared"]:
        cid = d["id"]; j = jobs.get(cid); cp = os.path.join(out_dir, "cases", cid + ".json")
        if j is None:
            pr.append(f"{cid}: no job_done row for release {release}"); continue
        if not os.path.exists(cp):
            pr.append(f"{cid}: submitted case file missing"); continue
        c = json.load(open(cp)); q = queue.get(cid)
        if q is None or json.loads(json.dumps(dict(q, release=release), default=str)) != c:
            pr.append(f"{cid}: submitted case differs from the queue case with release {release}"); continue
        if not (c.get("release") == release and c.get("seed") == d["seed"] and c["initial_state"]["source_seed"] == d["state_seed"] and c["initial_state"]["x_init_sha"] == d["x_init_sha"]):
            pr.append(f"{cid}: submitted case does not match the declared identity"); continue
        rp = os.path.join(out_dir, "results", cid + ".json")
        if not os.path.exists(rp):
            pr.append(f"{cid}: result missing"); continue
        r = json.load(open(rp)); arc = os.path.join(rc.ROOT, j["archive"])
        if j["archive"] != os.path.relpath(os.path.join(out_dir, "records", cid + ".npz"), rc.ROOT):
            pr.append(f"{cid}: ledger archive path differs from the block's record path"); continue
        ok, _, problems = ic.verify_record(c, r, out_dir, j.get("exit_code", 0), None)
        if not ok:
            pr.append(f"{cid}: verify_record refuses: " + "; ".join(problems)); continue
        h = rc.sha(arc)
        if not (h == j.get("npz_sha256") == r.get("npz_sha256")):
            pr.append(f"{cid}: archive hash differs between file, ledger and result"); continue
        src[d["state_seed"], d["seed"]] = (os.path.relpath(arc, rc.ROOT), h)
    adm = dict(release=release, declared=len(man["declared"]), admitted=len(src), problems=pr, partial=partial)
    if pr and not partial:
        raise RuntimeError("report refused:\n" + "\n".join(pr))
    natives = {sd: (ic.accepted(sd)["archive"], ic.accepted(sd)["npz_sha256"]) for sd in sorted({sd for _, sd in src})}
    return src, natives, adm


def admit_fixture():
    sd = ic.PATH_SEEDS[0]; src = {}; pr = []
    for tag, key in (("none", "equilibrium"), (f"state{ic.STATE_SEEDS[0]}", ic.STATE_SEEDS[0])):
        cid = f"s3b_{ic.PREFIX}{tag}_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms"; c = json.load(open(os.path.join(ic.FIX_DIR, "cases", cid + ".json"))); r = json.load(open(os.path.join(ic.FIX_DIR, "results", cid + ".json")))
        ok, arc, problems = ic.verify_record(c, r, ic.FIX_DIR, 0, None)
        if not ok:
            pr.append(f"{cid}: " + "; ".join(problems)); continue
        src[key, sd] = (arc, r["npz_sha256"])
    if pr:
        raise RuntimeError("fixture report refused:\n" + "\n".join(pr))
    fr = os.path.join(ne.FIX_DIR, "records", f"s3b_q2enative_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms.npz"); natives = {sd: (os.path.relpath(fr, rc.ROOT), json.load(open(fr[:-4] + ".json"))["npz_sha256"])}
    return src, natives, dict(release="fixture", declared=2, admitted=2, problems=[], partial=False, fixture=True)


def report(src, natives, adm, out_dir, tag=""):
    z_emp = cal.load_target(); src = {(str(st), int(sd)): v for (st, sd), v in src.items()}; natives = {int(sd): v for sd, v in natives.items()}       # state labels are strings, path seeds ints, at the report boundary
    data = {k: load_full(*v) for k, v in src.items()}; nat = {sd: load_full(*v) for sd, v in natives.items()}
    W_full = np.asarray(s3.setup()["net"]["W"], float); Wv = W_full[IX]; wn = 2; rows = dict(records=[], vs_baseline=[], startup=[], dependence=[])
    E = {}
    for (st, sd), d in sorted(data.items()):
        n0 = nat[sd]; ist = d["meta"]["initial_state"]; x_eq = d["raw"]["x_init"] - d["raw"]["x_init_minus_equilibrium"]
        fin_dev = float(np.sqrt(np.mean((d["raw"]["final"] - n0["raw"]["final"]) ** 2))); base_exc = float(np.sqrt(np.mean((n0["raw"]["final"] - x_eq) ** 2)))
        for w in range(wn):
            rw = d["raw"]["rate_window"][w]
            rows["records"].append(dict(state=st, path_seed=sd, window=w + 1, initial_state_kind=ist["kind"], x_init_dev_rms=float(np.sqrt(np.mean(d["raw"]["x_init_minus_equilibrium"] ** 2))), closure=d["closure"], spectral_scale=d["spectral_scale"],
                                        **{f"{o}_flags": int(d["flags"][o][w]) for o in COEF_ROW}, **{f"{o}_power_median": float(d["power"][o][w]) for o in OBS}, **{f"{c}_power_median": float(np.median(d["comp_power"][c][w])) for c in COMP},
                                        final_state_rms_diff_from_baseline=fin_dev, baseline_final_rms_excursion_from_equilibrium=base_exc, final_diff_over_baseline_excursion=(fin_dev / base_exc if base_exc > 0 else None),
                                        regime=dict(rate_mean_median=float(np.median(rw[:, 0])), rate_rms_median=float(np.median(rw[:, 1])), rate_min=float(np.min(rw[:, 2])), rate_max=float(np.max(rw[:, 3])), f_cross_median=float(np.nanmedian(d["raw"]["f_cross"][w])),
                                                    carrier_assessed=int(np.sum(d["raw"]["carrier_status"][w] == 0)), kuramoto=float(d["raw"]["kuramoto"][w, 1]), physical_ok_nodes=int(d["raw"]["physical_ok"].sum()), negative_delivered_total=int(d["raw"]["nnegdeliv_total"].sum()),
                                                    sender_delivered_min=float(d["raw"]["sender_delivered_min"].min()), bold_unassessed=int(np.sum(d["raw"]["bold_status"] == 2))),
                                        baseline_regime=dict(rate_mean_median=float(np.median(n0["raw"]["rate_window"][w][:, 0])), rate_rms_median=float(np.median(n0["raw"]["rate_window"][w][:, 1])), kuramoto=float(n0["raw"]["kuramoto"][w, 1]))))
            for o in OBS:
                e = ner.fc_edges(ner.cov_of(d["coef"][o][w])); en = ner.fc_edges(ner.cov_of(n0["coef"][o][w])); E[st, sd, o, w] = e; E["native", sd, o, w] = en; pr = d["power_nodes"][o][w] / n0["power_nodes"][o][w]
                s_, _ = fs.score_edges(e, z_emp); sn, _ = fs.score_edges(en, z_emp)
                rows["vs_baseline"].append(dict(state=st, path_seed=sd, observable=o, window=w + 1, r_baseline=ner.corr(e, en), rmse_baseline=ner.rmse(e, en), power_ratio_median=float(np.median(pr)), power_ratio_iqr=[float(np.percentile(pr, 25)), float(np.percentile(pr, 75))],
                                                mean_fc=float(e.mean()), mean_fc_baseline=float(en.mean()), r_sc=ner.corr(e, Wv), r_sc_baseline=ner.corr(en, Wv), empirical_z_r=(s_["z_pearson"] if s_ else None), empirical_z_rmse=(s_["z_rmse"] if s_ else None), empirical_z_r_baseline=(sn["z_pearson"] if sn else None)))
        # startup: 1-s replays (record start vs equilibrium start, same path) and archived 10-s onset diagnostics vs the baseline's
        sr, se = d["raw"]["startup_rate_1s"], d["raw"]["startup_rate_1s_equilibrium"]; ev, ee = d["raw"]["startup_env_1s"], d["raw"]["startup_env_1s_equilibrium"]
        dr = np.median(np.abs(sr - se), axis=0); de = np.median(np.abs(ev - ee), axis=0); ref_r = float(np.median(np.std(se, axis=1))); ref_e = float(np.median(np.std(ee, axis=1)))
        ot = d["raw"]["onset_t"]; orm, oem = d["raw"]["onset_rate_mean"], d["raw"]["onset_env_mean"]; nrm, nem = n0["raw"]["onset_rate_mean"], n0["raw"]["onset_env_mean"]; pre = ot <= d["case"]["onset"]["t_retain0"] + 1e-9
        drm = np.abs(orm - nrm); dem = np.abs(oem - nem)
        def pick(arr, tsel):                                                                           # exact archived times only; a requested time beyond the record is reported unavailable
            out_ = {}
            for t in tsel:
                k = np.flatnonzero(np.abs(ot - t) < 1e-6); out_[f"{int(t)}s"] = dict(value=float(arr[k[0]]), selected_s=float(ot[k[0]])) if k.size else dict(value=None, selected_s=None, note="requested time not in the record")
            return out_
        rows["startup"].append(dict(state=st, path_seed=sd, replay_seconds=int(sr.shape[1]), pre_retention_end_s=float(ot[pre][-1]), rate_abs_diff_median_at_s={f"{k}": float(dr[k - 1]) for k in (1, 2, 5, 10, 30, 60) if k <= dr.size},
                                    modal_abs_diff_median_at_s={f"{k}": float(de[k - 1]) for k in (1, 2, 5, 10, 30, 60) if k <= de.size}, modal_note="modal-projection magnitude |z|: a diagnostic without a validated envelope interpretation for this branch; rate and full-state differences are the convergence evidence",
                                    equilibrium_replay_rate_std_median=ref_r, equilibrium_replay_modal_std_median=ref_e, onset_rate_mean_abs_diff_vs_baseline=pick(drm, (10, 100, 300, 600)), onset_modal_mean_abs_diff_vs_baseline=pick(dem, (10, 100, 300, 600)),
                                    onset_rate_diff_last_over_first_pre_retention=float(drm[pre][-1] / drm[pre][0]) if drm[pre][0] > 0 else None, onset_modal_diff_last_over_first_pre_retention=float(dem[pre][-1] / dem[pre][0]) if dem[pre][0] > 0 else None,
                                    baseline_onset_rate_mean_sd_pre_retention=float(np.std(nrm[pre])), baseline_onset_modal_mean_sd_pre_retention=float(np.std(nem[pre])), onset_rate_diff_retained_median=float(np.median(drm[~pre])) if (~pre).any() else None,
                                    statement="differences are reported against the baseline's own variability; decay before the windows is assessed from these numbers, not assumed"))
    states = sorted({st for st, _ in data}); paths = sorted({sd for _, sd in data})
    for o in OBS:
        for w in range(wn):
            for st in states:
                P = [sd for sd in paths if (st, sd, o, w) in E]
                if len(P) == 2:
                    rows["dependence"].append(dict(kind="same state, two paths", state=st, observable=o, window=w + 1, r=ner.corr(E[st, P[0], o, w], E[st, P[1], o, w]), r_natives_two_paths=ner.corr(E["native", P[0], o, w], E["native", P[1], o, w])))
            for sd in paths:
                Sx = [st for st in states if (st, sd, o, w) in E]
                if len(Sx) == 2:
                    rows["dependence"].append(dict(kind="same path, two states", path_seed=sd, observable=o, window=w + 1, r=ner.corr(E[Sx[0], sd, o, w], E[Sx[1], sd, o, w]), r_each_vs_baseline=[ner.corr(E[st, sd, o, w], E["native", sd, o, w]) for st in Sx]))
    scope = (f"Initial-condition sensitivity block, release {adm['release']}: path seeds {paths}, replacement states {states} (final states of the accepted seed-4203/4204 records), each against the accepted equilibrium-start record of the same path (same latent PCG64 path). "
             "Signed FC over 82 nodes, primary band 0.01-0.1 Hz, production windows. The empirical score uses the fitting target and convention (rectify, cap, Fisher), not held-out validation. Component powers are observation terms, not causal fractions. "
             "Four records are a sensitivity test of equilibrium versus typical fluctuating starts, not independent noise realizations, not a basin search and not an equivalence test; decay before the windows is assessed from the startup numbers, not assumed.")
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), admission=adm, sources={f"state{st}_path{sd}": dict(archive=p, sha256=h) for (st, sd), (p, h) in sorted(src.items(), key=lambda kv: (str(kv[0][0]), kv[0][1]))}, baselines={str(sd): dict(archive=p, sha256=h) for sd, (p, h) in natives.items()},
               inputs=dict(empirical_target=os.path.relpath(cal.TARGET, rc.ROOT), empirical_target_sha256=rc.sha(cal.TARGET), empirical_target_pinned_sha256=cal.TARGET_SHA, sc_W_sha=s3.sha_arr(W_full), report_script_sha256=rc.sha(os.path.abspath(__file__)), driver_sha256=rc.sha(os.path.join(HERE, "r1_ping_ic.py"))), scope=scope, **rows)
    os.makedirs(out_dir, exist_ok=True); json.dump(out, open(os.path.join(out_dir, f"ic_report{tag}.json"), "w"), indent=1, default=float)
    f3 = lambda v: ("–" if v is None else (f"{v:.3f}" if abs(v) >= 1e-3 or v == 0 else f"{v:.2e}"))
    L = [f"# Initial-condition sensitivity of noisy PING−{' (fixture)' if adm.get('fixture') else ''}", "", scope, "", f"Admission: release {adm['release']}; {adm['admitted']} of {adm['declared']} declared records admitted" + (f"; PARTIAL, problems: {adm['problems']}" if adm["problems"] else "") + ".", "",
         "| State | Path | Window | Observable | Power state/baseline (median) | FC r vs baseline | FC RMSE | FC–SC state / baseline | Empirical z-r state / baseline | Flags |", "|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in rows["vs_baseline"]:
        fl = next(x for x in rows["records"] if x["state"] == r["state"] and x["path_seed"] == r["path_seed"] and x["window"] == r["window"]).get(f"{r['observable']}_flags")
        L.append(f"| {r['state']} | {r['path_seed']} | {r['window']} | {r['observable']} | {f3(r['power_ratio_median'])} | {f3(r['r_baseline'])} | {f3(r['rmse_baseline'])} | {f3(r['r_sc'])} / {f3(r['r_sc_baseline'])} | {f3(r['empirical_z_r'])} / {f3(r['empirical_z_r_baseline'])} | {'–' if fl is None else fl} |")
    L += ["", "| State | Path | Window | x_init RMS dev. from eq. | Final RMS diff / baseline excursion | Rate mean / RMS (median) | Kuramoto state / baseline | Physical-ok | Negative delivered | Local / incoming / direct BOLD power |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows["records"]:
        g = r["regime"]; L.append(f"| {r['state']} | {r['path_seed']} | {r['window']} | {f3(r['x_init_dev_rms'])} | {f3(r['final_diff_over_baseline_excursion'])} | {f3(g['rate_mean_median'])} / {f3(g['rate_rms_median'])} | {f3(g['kuramoto'])} / {f3(r['baseline_regime']['kuramoto'])} | {g['physical_ok_nodes']} | {g['negative_delivered_total']} | {r['local_power_median']:.2e} / {r['incoming_power_median']:.2e} / {r['direct_power_median']:.2e} |")
    L += ["", "| State | Path | Rate |Δ| median at 1 / 10 / 60 s (eq. replay SD) | Modal |z| |Δ| median at 1 / 10 / 60 s (diagnostic; eq. replay SD) | Onset rate-mean |Δ| vs baseline at 10 / 100 / 300 / 600 s (baseline SD; – if not in the record) | last/first over the pre-retention interval (end s) |", "|---|---|---:|---:|---:|---:|"]
    for r in rows["startup"]:
        a = r["rate_abs_diff_median_at_s"]; b = r["modal_abs_diff_median_at_s"]; c_ = r["onset_rate_mean_abs_diff_vs_baseline"]; g = lambda k: f3(c_[k]["value"])
        L.append(f"| {r['state']} | {r['path_seed']} | {f3(a.get('1'))} / {f3(a.get('10'))} / {f3(a.get('60'))} ({f3(r['equilibrium_replay_rate_std_median'])}) | {f3(b.get('1'))} / {f3(b.get('10'))} / {f3(b.get('60'))} ({f3(r['equilibrium_replay_modal_std_median'])}) | {g('10s')} / {g('100s')} / {g('300s')} / {g('600s')} ({f3(r['baseline_onset_rate_mean_sd_pre_retention'])}) | {f3(r['onset_rate_diff_last_over_first_pre_retention'])} ({r['pre_retention_end_s']:g} s) |")
    L += ["", "| Dependence | Observable | Window | r | Reference |", "|---|---|---|---:|---:|"]
    for r in rows["dependence"]:
        ref = f"natives two paths {f3(r['r_natives_two_paths'])}" if "r_natives_two_paths" in r else "each vs baseline " + " / ".join(f3(x) for x in r["r_each_vs_baseline"])
        L.append(f"| {r['kind']} ({r.get('state', r.get('path_seed'))}) | {r['observable']} | {r['window']} | {f3(r['r'])} | {ref} |")
    L += ["", "Every row, the startup replays, the onset differences, the baseline regime and the component powers are in the JSON. The modal magnitude is a diagnostic; rate and full-state differences carry the convergence evidence. Nothing here is a causal fraction, a contraction proof or an equivalence test."]
    open(os.path.join(out_dir, f"ic_report{tag}.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L)); return out


def witness_main():
    """Saved-data witnesses, no trajectories, originals untouched. (a) Dependence indexing: the two fixture archives (state 4203 and the bypass)
    placed in the four state x path slots; the report must produce 32 dependence rows (4 observables x 2 windows x [2 states for the path
    contrast + 2 paths for the state contrast]) whose correlations equal independently computed Pearson correlations of the signed FC edges.
    (b) Admission through admit_production on temporary blocks: a consistent block is admitted; a changed release, a mutated archived
    initial-state specification, mutated archived windows, retention false, a failed startup check, a missing completion and a nonfinite
    coefficient are refused."""
    import shutil, tempfile
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z")); sd = ic.PATH_SEEDS[0]; tmp = tempfile.mkdtemp(prefix="icrep_witness_")
    try:
        recs = {}
        for tag in ("none", f"state{ic.STATE_SEEDS[0]}"):
            cid = f"s3b_{ic.PREFIX}{tag}_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms"; r = json.load(open(os.path.join(ic.FIX_DIR, "results", cid + ".json"))); recs[tag] = (os.path.relpath(os.path.join(ic.FIX_DIR, "records", cid + ".npz"), rc.ROOT), r["npz_sha256"])
        fr = os.path.join(ne.FIX_DIR, "records", f"s3b_q2enative_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms.npz"); frozen = (os.path.relpath(fr, rc.ROOT), json.load(open(fr[:-4] + ".json"))["npz_sha256"])
        A, B = recs[f"state{ic.STATE_SEEDS[0]}"], recs["none"]; src = {(4203, 4201): A, (4203, 4202): B, (4204, 4201): B, (4204, 4202): A}; natives = {4201: frozen, 4202: frozen}
        d = tempfile.mkdtemp(dir=tmp); rep = report(src, natives, dict(release="dependence-witness", declared=4, admitted=4, problems=[], partial=False, fixture=True), d, tag="_w")
        dep = rep["dependence"]; by_path = [r for r in dep if r["kind"] == "same state, two paths"]; by_state = [r for r in dep if r["kind"] == "same path, two states"]
        def edges(arc, o, w):
            with np.load(os.path.join(rc.ROOT, arc)) as a:
                cf = a["coef"][:, :, 0]; comp = a["bold_component_coef"]
            X = {"rate": cf[0], "drive": cf[1], "BOLD": cf[2], "BOLD_local_incoming": comp[0] + comp[1]}[o][w]
            return ner.fc_edges(ner.cov_of(X))
        err = 0.0
        for r in by_path:                                              # state fixed, paths 4201 vs 4202: A vs B (state 4203) or B vs A (state 4204) -> same pair
            e1 = edges(src[int(r["state"]), 4201][0], r["observable"], r["window"] - 1); e2 = edges(src[int(r["state"]), 4202][0], r["observable"], r["window"] - 1); err = max(err, abs(float(np.corrcoef(e1, e2)[0, 1]) - r["r"]))
        for r in by_state:                                             # path fixed, states 4203 vs 4204
            e1 = edges(src[4203, r["path_seed"]][0], r["observable"], r["window"] - 1); e2 = edges(src[4204, r["path_seed"]][0], r["observable"], r["window"] - 1); err = max(err, abs(float(np.corrcoef(e1, e2)[0, 1]) - r["r"]))
        out["dependence_2x2"] = dict(rows=len(dep), by_path_rows=len(by_path), by_state_rows=len(by_state), max_abs_corr_error_vs_independent=err, expected_rows=32, pass_=bool(len(dep) == 32 and len(by_path) == 16 and len(by_state) == 16 and err < 1e-12))
        # (b) admission witnesses on temporary blocks built from the fixture state record (release-bound copies)
        cases = [json.load(open(os.path.join(ic.FIX_DIR, "cases", f"s3b_{ic.PREFIX}state{ic.STATE_SEEDS[0]}_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms.json")))]
        def build(release="fixture", drop_done=None, mutate_case=None, bad_retention=None, bad_startup=None, nan_case=None):
            b = tempfile.mkdtemp(dir=tmp)
            for sub in ("results", "records", "cases"):
                os.makedirs(os.path.join(b, sub))
            rows = [dict(kind="block_open", release=release)]; declared = []; queue = []
            for c in cases:
                cid = c["id"]; r = json.load(open(os.path.join(ic.FIX_DIR, "results", cid + ".json"))); arc = os.path.join(ic.FIX_DIR, "records", cid + ".npz"); dst = os.path.join(b, "records", cid + ".npz")
                shutil.copy(arc, dst); side = json.load(open(arc[:-4] + ".json")); side["identity"]["release"] = release; side["meta"]["case"]["release"] = release
                sub_ = dict(c, release=release); queue.append(dict(c, release=None)); json.dump(sub_, open(os.path.join(b, "cases", cid + ".json"), "w"), indent=1, default=str)
                if mutate_case:
                    mutate_case(side["meta"]["case"])
                if nan_case:
                    with np.load(dst) as a:
                        arrs = {k: a[k] for k in a.files}
                    arrs["coef"][2, 0, 0, 0, 0] = np.nan; np.savez(dst, **arrs)
                h = rc.sha(dst); side["npz_sha256"] = h; json.dump(side, open(dst[:-4] + ".json", "w")); r["npz_sha256"] = h
                if bad_retention:
                    r["retention"] = dict(retired=False)
                if bad_startup:
                    r["startup"] = dict(r["startup"], witness_equal=False)
                json.dump(r, open(os.path.join(b, "results", cid + ".json"), "w")); declared.append(dict(id=cid, model="ping", seed=c["seed"], state_seed=c["initial_state"]["source_seed"], x_init_sha=c["initial_state"]["x_init_sha"]))
                if drop_done != cid:
                    rows.append(dict(kind="job_done", job=cid, release=release, archive=os.path.relpath(dst, rc.ROOT), npz_sha256=h, exit_code=0))
            rows.append(dict(kind="block_done", release=release, stopped=None)); json.dump(dict(rows=rows), open(os.path.join(b, "ledger.json"), "w"))
            qp = os.path.join(b, "queue.json"); json.dump(dict(queue=queue), open(qp, "w"), indent=1, default=str); json.dump(dict(declared=declared, block="fit_pingic", queue_sha256=rc.sha(qp)), open(os.path.join(b, "manifest.json"), "w")); return b
        def attempt(b, run_report=False):
            try:
                s_, n_, a_ = admit_production(b)
                if run_report:
                    report(s_, n_, a_, b, tag="_w")
                return dict(refused=False, admitted=a_["admitted"])
            except Exception as e:
                return dict(refused=True, error=str(e)[:300])
        cid0 = cases[0]["id"]
        def mut_state(mc):
            mc["initial_state"]["x_init_sha"] = "0" * 64
        def mut_source(mc):
            mc["initial_state"]["source_seed"] = ic.STATE_SEEDS[1]
        def mut_win(mc):
            mc["windows"] = [[0.0, 100.0], [100.0, 200.0]]
        tests = dict(consistent_block_admitted=(build(), False, False), changed_release_refused=(build(release="other-release"), True, False), mutated_archived_state_hash_refused=(build(mutate_case=mut_state), True, False),
                     mutated_archived_state_source_refused=(build(mutate_case=mut_source), True, False), mutated_archived_windows_refused=(build(mutate_case=mut_win), True, False), retention_false_refused=(build(bad_retention=True), True, False),
                     failed_startup_check_refused=(build(bad_startup=True), True, False), missing_completion_refused=(build(drop_done=cid0), True, False), nan_refused=(build(nan_case=True), True, True))
        for name, (b, expect_refusal, run_rep) in tests.items():
            if name == "changed_release_refused":                      # the ledger says release X while the submitted cases carry another release
                for fn in os.listdir(os.path.join(b, "cases")):
                    cc = json.load(open(os.path.join(b, "cases", fn))); cc["release"] = "fixture"; json.dump(cc, open(os.path.join(b, "cases", fn), "w"), indent=1, default=str)
            r = attempt(b, run_report=run_rep); r["pass_"] = bool(r["refused"] == expect_refusal and (expect_refusal or r.get("admitted") == 1)); out[name] = r
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    out["pass_all"] = bool(all(v["pass_"] for v in out.values() if isinstance(v, dict)))
    json.dump(out, open(os.path.join(ic.OUT, "report_witnesses.json"), "w"), indent=1, default=str); print(json.dumps(out, indent=1, default=str)); return out


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]; flags = [a for a in sys.argv[1:] if a.startswith("--")]
    if "--witness" in flags:
        witness_main()
    elif "--fixture" in flags:
        src, natives, adm = admit_fixture(); report(src, natives, adm, ic.OUT, tag="_fixture")
    else:
        out_dir = args[0] if args else ic.OUT; src, natives, adm = admit_production(out_dir, partial="--partial" in flags); report(src, natives, adm, out_dir)
