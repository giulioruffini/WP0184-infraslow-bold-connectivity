"""Score FC saved by R1 against the ENIGMA HCP target. Saved records only; no integration.

Two families, kept apart in the output:
  stationary linear predictions  Stage-2 transfer atlas (52 stable settings): band-integrated BOLD, drive and rate
                                 covariances under unit independent white input (0.01-0.1 Hz, 64-node quadrature).
  native records                 Stage-3 autonomous (48) and control (16) records at 0.25 ms, plus the fit-block records
                                 under notes/2026-10-18_klaus_fit: covariance of the Hann coefficients of the 0.01-0.1-Hz
                                 band per signal and window, native cadence.
FC is the correlation of each covariance; an FC with a nonfinite or nonpositive variance is undefined and stays
unassessed (no zero fill). Each replicate is transformed with the target-matching transform of network82_calib
(rectify, cap, arctanh; |r| beyond 1 + 1e-10 is an error, not clipped) before averaging. The primary pattern score is
the Pearson correlation of the target-matched z; the raw signed-edge Pearson is reported separately. For a setting the
replicates (ICs or noise seeds) of each window are averaged in z and scored, and the window scores are averaged;
windows are not pooled as pseudo-replicates. References: mean-only RMSE 0.192051, zero RMSE 0.311253, SC Pearson
0.262744 on the same 3,321 edges.

    ../.venv/bin/python r1_fc_score_saved.py ../../../notes/2026-10-17_klaus_R1/fc_saved [extra record dirs ...]
"""
import glob, hashlib, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, HERE)
import network82 as n82
import network82_calib as cal

R1 = os.path.join(ROOT, "notes", "2026-10-17_klaus_R1")
IU = np.triu_indices(82, 1)
SIGNALS = ("rate", "drive", "bold")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def fc_of(C):
    """Correlation matrix of a covariance, or None when any variance is nonfinite or nonpositive (undefined FC)."""
    C = np.asarray(C, float); d = np.diag(C)
    if not np.all(np.isfinite(C)) or np.any(d <= 0):
        return None
    s = np.sqrt(d); F = C / np.outer(s, s); F = 0.5 * (F + F.T); np.fill_diagonal(F, 1.0)
    return F


def score_edges(e, z):
    """(scores, target-matched z) of one FC's upper edges; (None, None) when undefined; raises on |r| > 1 + 1e-10."""
    if e is None:
        return None, None
    e = np.asarray(e, float)
    if not np.all(np.isfinite(e)):
        return None, None
    zbar, caps = cal.target_transform(e)
    s = cal.score(zbar, z)
    out = dict(z_pearson=s["pearson"], z_rmse=s["rmse"], z_spearman=s["spearman"], z_caps=caps,
               raw_pearson=float(np.corrcoef(e, z)[0, 1]) if np.std(e) > 0 else None,
               offdiag_mean=float(e.mean()), offdiag_abs_mean=float(np.abs(e).mean()), neg_fraction=float(np.mean(e < 0)))
    return out, zbar


def ensemble(zbars_by_window, z):
    """Per window: mean of the per-replicate z, then score; setting score = mean of the window scores (None if any window
    is undefined)."""
    per = {}
    for w, lst in zbars_by_window.items():
        if lst:
            s = cal.score(np.mean(lst, 0), z); per[str(w)] = dict(n=len(lst), **s)
    pe = [v["pearson"] for v in per.values()]; rm = [v["rmse"] for v in per.values()]
    ok = bool(per) and all(v is not None for v in pe)
    return dict(windows=per, mean_z_pearson=float(np.mean(pe)) if ok else None, mean_z_rmse=float(np.mean(rm)) if per else None, n_windows=len(per))


def native_record_scores(p, z):
    """Per-window scores of one native archive (all three signals) and the per-window BOLD z for ensembles."""
    side = json.load(open(p[:-4] + ".json"))
    if sha(p) != side["npz_sha256"]:
        raise RuntimeError(f"record hash changed: {os.path.basename(p)}")
    a = np.load(p); case = side["meta"]["case"]
    row = {k: case.get(k) for k in ("kind", "alpha", "beta_over_H", "ell", "G", "ic", "ic_set", "dt", "T", "noise", "mu", "variant", "map_id")}; row["windows"] = {}; zb = {}
    for w in range(a["coef"].shape[1]):
        rw = {}
        for s, sig in enumerate(SIGNALS):
            F = a["coef"][s, w, 0]; C = np.real(F @ F.conj().T)
            flagged = int(np.sum(a["flag"][s, w, 0]))
            try:
                sc, zz = score_edges(None if fc_of(C) is None else fc_of(C)[IU], z)
            except ValueError as e:
                sc, zz = dict(status="invalid", error=repr(e)), None
            if sc is None:
                sc = dict(status="unassessed", reason="undefined FC (nonfinite or nonpositive variance)")
            else:
                sc.setdefault("status", "ok")
            sc["flagged_nodes"] = flagged
            if sig == "bold":
                sc["bold_unassessed_nodes"] = int(np.sum(a["bold_status"] == 2))
            rw[sig] = sc
            if sig == "bold" and zz is not None:
                zb[w] = zz
        row["windows"][str(w)] = rw
    return row, zb


def setting_key(row):
    noise = row.get("noise") or {}
    T = row.get("T"); mu = row.get("mu")
    return (f"{row['kind']}_a{row['alpha']}_b{row['beta_over_H']}_ell{row['ell']}" + (f"_T{T:g}" if T else "") + (f"_c{noise.get('c')}" if noise else "")
            + (f"_mu{mu:g}" if mu is not None and mu != -4 else "") + (f"_{row['ic_set']}" if row.get("ic_set") else "") + (f"_{row['variant']}" if row.get("variant") else "") + (f"_{row['map_id']}" if row.get("map_id") else ""))


def main(out_dir, extra_dirs=()):
    t0 = time.time(); os.makedirs(out_dir, exist_ok=True)
    z = cal.load_target(); base = cal.baselines(z)
    W, labels, prov = n82.load_sc82(); sc_e = W[IU]
    base["sc_pearson"] = float(np.corrcoef(sc_e, z)[0, 1])
    res = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), target=cal.TARGET, target_sha256=sha(cal.TARGET), baselines=base,
               convention="FC = correlation of the saved covariance; undefined FC unassessed; per replicate atanh(min(max(r,0),1-1e-12)); "
                          "primary = Pearson of the target-matched z; windows scored separately then averaged",
               stationary_linear={}, native={}, native_setting={}, inputs={})

    atlas = json.load(open(os.path.join(R1, "stage2", "T04_transfer_atlas.json")))["atlas"]
    res["inputs"]["stage2_atlas_json"] = sha(os.path.join(R1, "stage2", "T04_transfer_atlas.json"))
    for key, ent in atlas.items():
        p = os.path.join(R1, "stage2", ent["archive"] + ".npz")
        if sha(p) != ent["npz_sha256"]:
            raise RuntimeError(f"atlas archive hash changed: {key}")
        a = np.load(p)
        row = dict(archive=ent["archive"], transfer_check_passed=ent.get("transfer_check_passed"), iso_valid=ent["iso_band"].get("valid"))
        for sig in SIGNALS:
            k = f"iso_I_{sig}_64"
            if k not in a.files or a[k].ndim != 2:
                row[sig] = dict(status="unassessed", reason="no band matrix"); continue
            F = fc_of(np.real(a[k]))
            try:
                s, _ = score_edges(None if F is None else F[IU], z)
            except ValueError as e:
                s = dict(status="invalid", error=repr(e))
            row[sig] = s if s is not None else dict(status="unassessed", reason="undefined FC")
            if s is not None:
                row[sig].setdefault("status", "ok")
        res["stationary_linear"][key] = row

    dirs = [os.path.join(R1, "stage3", "records")] + list(extra_dirs)
    recs = sorted(p for d in dirs for p in glob.glob(os.path.join(d, "*_dt0.25ms.npz")) if os.path.basename(p).startswith(("s3_auto_", "s3_ctrl_", "s3b_")))
    zbars = {}
    for p in recs:
        row, zb = native_record_scores(p, z); stem = os.path.basename(p)[:-4]; res["native"][stem] = row
        key = setting_key(row)
        for w, zz in zb.items():
            zbars.setdefault(key, {}).setdefault(w, []).append(zz)
    for key, byw in sorted(zbars.items()):
        res["native_setting"][key] = ensemble(byw, z)
    res["wall_s"] = time.time() - t0
    with open(os.path.join(out_dir, "fc_saved_scores.json"), "w") as fh:
        json.dump(res, fh, indent=1, allow_nan=True)

    f = lambda v, n=3: ("" if v is None else f"{v:.{n}f}")
    L = ["# FC already saved by R1, scored against the ENIGMA HCP target", "",
         f"Saved records only, no integration; {res['created']}; {res['wall_s']:.1f} s. Target `{os.path.relpath(cal.TARGET, ROOT)}` (Fisher z, 3,321 edges). "
         f"References: mean-only RMSE {base['mean_only_rmse']:.6f}, zero RMSE {base['zero_rmse']:.6f}, SC Pearson {base['sc_pearson']:.6f}.", "",
         "Primary pattern score: Pearson of the target-matched z (z-r). Raw signed-edge Pearson (r_raw) reported separately. z-RMSE beside. "
         "Undefined FC is unassessed, not zero-filled; nothing is clipped before the transform.", "",
         "## Stationary linear predictions (Stage-2 atlas, unit independent white input)", "",
         "| Setting | BOLD z-r | BOLD z-RMSE | BOLD r_raw | drive z-r | rate z-r | neg frac (BOLD) | offdiag mean (BOLD) | transfer check |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for key, row in res["stationary_linear"].items():
        b, d, r = row["bold"], row["drive"], row["rate"]
        if b.get("status") != "ok":
            L.append(f"| {key} | {b.get('status')} | | | | | | | {row['transfer_check_passed']} |"); continue
        L.append(f"| {key} | {f(b['z_pearson'])} | {f(b['z_rmse'])} | {f(b['raw_pearson'])} | {f(d.get('z_pearson'))} | {f(r.get('z_pearson'))} | {f(b['neg_fraction'],2)} | {f(b['offdiag_mean'])} | {row['transfer_check_passed']} |")
    L += ["", "## Native settings (0.25 ms): per-window ensembles over replicates, then the window mean", "",
          "| Setting | windows (n) | BOLD z-r per window | BOLD z-r mean | BOLD z-RMSE mean |", "|---|---|---|---:|---:|"]
    for key, e in res["native_setting"].items():
        ws = ", ".join(f"W{int(w)+1} n={v['n']} r={f(v['pearson'])} rmse={f(v['rmse'])}" for w, v in e["windows"].items())
        L.append(f"| {key} | {e['n_windows']} | {ws} | {f(e['mean_z_pearson'])} | {f(e['mean_z_rmse'])} |")
    L += ["", "## Native records, per record and window (BOLD)", "", "| Record | window | z-r | z-RMSE | r_raw | neg frac | flagged nodes | BOLD unassessed | status |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for stem, row in res["native"].items():
        for w, rw in row["windows"].items():
            b = rw["bold"]
            L.append(f"| {stem} | {w} | {f(b.get('z_pearson'))} | {f(b.get('z_rmse'))} | {f(b.get('raw_pearson'))} | {f(b.get('neg_fraction'),2)} | {b['flagged_nodes']} | {b.get('bold_unassessed_nodes')} | {b.get('status')} |")
    with open(os.path.join(out_dir, "fc_saved_scores.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")
    print("\n".join(L[:6]))
    print(f"... {len(res['stationary_linear'])} linear settings, {len(res['native'])} native records, {len(res['native_setting'])} native settings; wall {res['wall_s']:.1f} s")
    return res


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]), [os.path.abspath(d) for d in sys.argv[2:]])
