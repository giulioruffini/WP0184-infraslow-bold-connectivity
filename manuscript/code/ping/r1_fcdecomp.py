"""Drive and BOLD functional-connectivity decomposition from saved data (Kaiti's notes/2026-10-22_kaiti_fast_input/fc_decomposition_handoff.md,
b0c37e5). No trajectories.

Exact part (archive coefficients, closed 0.01-0.1-Hz primary band, 0.5-ms cadence): F_L = 270 F_r; noise-free T13: F_C = F_X - F_L (the
delivered incoming term); noisy PING-: F_C = G W F_r, F_N = F_X - F_L - F_C. K_ab = scale Re(F_a F_b^H); cross pairs grouped symmetrically.
Each grouped covariance term is divided by the TOTAL normalizer sqrt(K_ii K_jj), so the contribution matrices add to the total signed FC.

Approximate part (0.1-s exports, full retained history): zero-state linear BOLD of each normalized input component
(local (270 r + p)/mu - 1, incoming C/mu, noise xi/mu) via hemodynamics.linear_exact; accepted only if the reconstructed total matches the
archive's BOLD band covariance (relative Frobenius error <= 1%) and FC (max abs error <= 0.001) per window.

    ../.venv/bin/python r1_fcdecomp.py      # writes notes/2026-10-22_klaus_fcdecomp/{fcdecomp.json, report.md}
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_observe as ro, r1_stage3 as s3, hemodynamics as hd, r1_fc_score_saved as fs

OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_fcdecomp"); IU = np.triu_indices(82, 1)
T13 = [os.path.join(rc.NOTES, "2026-10-21_klaus_q2", "records", f"s3b_q2{arm}_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz") for ic in (1401, 1402) for arm in ("native", "sham", "atten")]
PMINUS = [os.path.join(rc.NOTES, "2026-10-18_klaus_fit", "block4", "records", f"s3b_noisy_a1_b0.5_ell0.6_c100_seed{s}_dt0.25ms.npz") for s in (4101, 4102)]
EXPORTS = {"s3b_q2native_a1_b-1.5_ell0.45_ic1401_dt0.25ms": ("t13", os.path.join(rc.NOTES, "2026-10-21_klaus_q2", "signals", "s3b_q2native_a1_b-1.5_ell0.45_ic1401_dt0.25ms")),
           "s3b_q2native_a1_b-1.5_ell0.45_ic1402_dt0.25ms": ("t13", os.path.join(rc.NOTES, "2026-10-21_klaus_q2", "signals", "s3b_q2native_a1_b-1.5_ell0.45_ic1402_dt0.25ms")),
           "s3b_q2sham_a1_b-1.5_ell0.45_ic1402_dt0.25ms": ("t13", os.path.join(rc.NOTES, "2026-10-21_klaus_q2", "signals", "s3b_q2sham_a1_b-1.5_ell0.45_ic1402_dt0.25ms")),
           "s3b_q2atten_a1_b-1.5_ell0.45_ic1402_dt0.25ms": ("t13", os.path.join(rc.NOTES, "2026-10-21_klaus_q2", "signals", "s3b_q2atten_a1_b-1.5_ell0.45_ic1402_dt0.25ms")),
           "s3b_noisy_a1_b0.5_ell0.6_c100_seed4101_dt0.25ms": ("noisy", os.path.join(rc.NOTES, "2026-10-19_klaus_signal_inspection", "s3b_noisy_a1_b0.5_ell0.6_c100_seed4101_dt0.25ms"))}


def cov(A, B, scale):
    return scale * np.real(A @ B.conj().T)


def fc_from_cov(K):
    d = np.sqrt(np.diag(K)); return K / np.outer(d, d)


def pear(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def decompose(parts, scale, refs):
    """parts: dict name -> coefficient matrix (N, nb). Returns grouped covariance terms, their additive FC contributions and summaries."""
    names = list(parts); K = {}
    for i, a in enumerate(names):
        for b in names[i:]:
            k = cov(parts[a], parts[b], scale)
            K[a + a if a == b else a + "+" + b] = k if a == b else k + k.T
    Kt = sum(K.values()); d = np.sqrt(np.diag(Kt)); den = np.outer(d, d); FCt = Kt / den
    contrib = {k: v / den for k, v in K.items()}; kt = FCt[IU]; out = dict(terms={})
    out["fc_closure_max_abs"] = float(np.max(np.abs(sum(contrib.values()) - FCt)))
    out["total_fc_offdiag_mean"] = float(kt.mean()); out["total_fc_norm"] = float(np.linalg.norm(kt))
    for k, v in contrib.items():
        e = v[IU]; t = dict(power_fraction_median=float(np.median(np.diag(K[k]) / np.diag(Kt))), power_fraction_q=[float(np.percentile(np.diag(K[k]) / np.diag(Kt), q)) for q in (25, 75)],
                            offdiag_mean=float(e.mean()), offdiag_norm=float(np.linalg.norm(e)), projection_weight=float(e @ kt / (kt @ kt)), pearson_vs_drive_fc=pear(e, kt))
        for rn, r in refs.items():
            t[f"pearson_vs_{rn}"] = pear(e, r)
        if "+" not in k:                                                    # a component's own correlation matrix (not additive)
            t["own_fc_pearson_vs_total"] = pear(fc_from_cov(K[k])[IU], kt)
        out["terms"][k] = t
    out["total_fc_vs"] = {rn: pear(kt, r) for rn, r in refs.items()}
    return out, FCt


def exact_part(path, W):
    side = json.load(open(path[:-4] + ".json")); c = side["meta"]["case"]
    if fs.sha(path) != side["npz_sha256"]:
        raise RuntimeError(f"archive hash changed: {path}")
    a = np.load(path); res = dict(id=c["id"], archive_sha256=side["npz_sha256"], noisy=bool(c.get("noise")), windows=[])
    for w in range(2):
        R = a["coef"][0, w, 0]; X = a["coef"][1, w, 0]; B = a["coef"][2, w, 0]; scale = float(a["scale"][1, w, 0]); L = 270.0 * R
        parts = dict(L=L, C=c["G"] * (W @ R)) if c.get("noise") else dict(L=L, C=X - L)
        if c.get("noise"):
            parts["N"] = X - L - parts["C"]
        bold_fc = fc_from_cov(cov(B, B, 1.0))[IU]; env_fc = fc_from_cov(cov(a["env_coef"][w], a["env_coef"][w], 1.0))[IU] if "env_coef" in a.files else None
        refs = dict(bold_fc=bold_fc, sc=W[IU], rate_fc=fc_from_cov(cov(R, R, 1.0))[IU])
        d, FCt = decompose(parts, scale, refs)
        Kx = cov(X, X, scale); d["covariance_closure_rel"] = float(np.linalg.norm(sum(cov(parts[p], parts[q], scale) for p in parts for q in parts) - Kx) / np.linalg.norm(Kx))
        d["drive_fc_vs_archive_max_abs"] = float(np.max(np.abs(FCt - fc_from_cov(Kx))))
        d["envelope_fc_descriptive"] = None if env_fc is None else dict(vs_rate_fc=pear(env_fc, refs["rate_fc"]), vs_bold_fc=pear(env_fc, bold_fc), vs_drive_fc=pear(env_fc, FCt[IU]), vs_sc=pear(env_fc, W[IU]), offdiag_mean=float(env_fc.mean()))
        d["bold_fc_offdiag_mean"] = float(bold_fc.mean()); d["bold_flagged"] = int(a["flag"][2, w, 0].sum()); d["window"] = c["windows"][w]
        res["windows"].append(d)
    return res, c, a


def coarse_part(kind, sig_dir, c, a, W, m):
    """Zero-state linear BOLD of each normalized input component from the 0.1-s export, full history; band covariance per window."""
    bo = np.load(os.path.join(sig_dir, "bold_0p1s.npz")); mu = np.asarray(bo["bold_mu"], float)
    if kind == "t13":
        s = np.load(os.path.join(sig_dir, "slow_0p1s.npz")); t = s["t_s"]; R = s["rate_filtered"]; C = s["delivered_c_filtered"]; X = s["drive"]; comps = dict(L=X - C, C=C)
    else:
        s = np.load(os.path.join(sig_dir, "drive_rate_0p1s.npz")); t = s["t_s"]; R = s["rate_filtered"]; X = s["drive"]; xi = s["xi"]
        mc = np.full(82, float(c["m"]))                                     # the selected case's reference rate (PING- parent), not the PING+ parent
        C = c["G"] * (W @ (R - mc[:, None])); comps = dict(L=X - C - xi, C=C, N=xi)
    dt = float(t[1] - t[0]); out = dict(export=os.path.relpath(sig_dir, rc.ROOT), dt_s=dt, windows=[])
    if not np.all(mu > 0):
        out["status"] = "unassessed: nonpositive bold_mu"; return out
    Bc = {}
    for k, v in comps.items():
        u = v / mu[:, None] - (1.0 if k == "L" else 0.0); Bc[k] = np.stack([hd.linear_exact(u[i], dt) for i in range(82)])
    Btot = sum(Bc.values()); Bref = np.load(os.path.join(sig_dir, "bold_0p1s.npz"))["bold"]
    out["total_vs_exported_bold_max_abs_rel"] = float(np.max(np.abs(Btot - Bref)) / np.max(np.abs(Bref)))
    for w, (lo, hi) in enumerate(c["windows"]):
        mk = ro.mask(t, lo, hi); F = {k: np.stack([ro.band(v[i, mk], dt)[0] for i in range(82)]) for k, v in Bc.items()}
        sc = ro.band(Btot[0, mk], dt)[1]; Ft = sum(F.values()); Kc = cov(Ft, Ft, sc)
        Fa = a["coef"][2, w, 0]; Ka = cov(Fa, Fa, float(a["scale"][2, w, 0]))
        cov_err = float(np.linalg.norm(Kc - Ka) / np.linalg.norm(Ka)); fc_err = float(np.max(np.abs(fc_from_cov(Kc) - fc_from_cov(Ka))))
        pw_err = float(np.max(np.abs(np.diag(Kc) / np.diag(Ka) - 1)))
        accepted = bool(cov_err <= 0.01 and fc_err <= 0.001)
        row = dict(window=[lo, hi], total_cov_rel_frobenius_err=cov_err, total_fc_max_abs_err=fc_err, power_max_rel_err=pw_err, accepted=accepted)
        refs = dict(bold_fc_archive=fc_from_cov(Ka)[IU], sc=W[IU])
        d, _ = decompose(F, sc, refs); row["decomposition"] = d; row["label"] = "accepted reconstruction" if accepted else "approximate / unresolved: reconstruction thresholds not met"
        out["windows"].append(row)
    return out


def main():
    t0 = time.time(); S = s3.setup(); W = np.asarray(S["net"]["W"], float); m = np.broadcast_to(np.asarray(S["parent"]["m"], float), (82,))
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec="b0c37e5", band="closed 0.01-0.1 Hz primary band (production coefficients)", records=[])
    for p in T13 + PMINUS:
        res, c, a = exact_part(p, W)
        if c["id"] in EXPORTS:
            kind, sd = EXPORTS[c["id"]]
            try:
                res["coarse_bold"] = coarse_part(kind, sd, c, a, W, m)
            except Exception as e:
                res["coarse_bold"] = dict(status=f"failed: {e!r}")
        out["records"].append(res); print(c["id"], "done", round(time.time() - t0))
    out["wall_s"] = time.time() - t0; os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "fcdecomp.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    report(out)


def report(out):
    L = ["# Drive and BOLD FC decomposition (saved data; 0.01–0.1 Hz primary band)", "",
         "Additive contributions to the total signed drive FC (common normalizer). `proj` is the signed projection weight ⟨k_a, k_total⟩/‖k_total‖² over off-diagonal entries (weights sum to one; not causal fractions). Pearson correlations are over the 3321 upper-triangle edges.", "",
         "| Record | Win | Term | Power fraction (median) | Off-diag mean | ‖·‖ | proj | r vs drive FC | r vs BOLD FC | r vs SC |", "|---|---|---|---|---|---|---|---|---|---|"]
    for r in out["records"]:
        for w, d in enumerate(r["windows"]):
            L.append(f"| {r['id'].replace('_dt0.25ms', '')} | {w + 1} | total | 1 | {d['total_fc_offdiag_mean']:+.3f} | {d['total_fc_norm']:.2f} | 1 | 1 | {d['total_fc_vs']['bold_fc']:.3f} | {d['total_fc_vs']['sc']:.3f} |")
            for k, t in d["terms"].items():
                L.append(f"| | | {k} | {t['power_fraction_median']:.3f} | {t['offdiag_mean']:+.3f} | {t['offdiag_norm']:.2f} | {t['projection_weight']:+.3f} | {pear_safe(t)} | {t['pearson_vs_bold_fc']:.3f} | {t['pearson_vs_sc']:.3f} |")
    L += ["", "## Coarse BOLD component reconstruction", ""]
    for r in out["records"]:
        cb = r.get("coarse_bold")
        if not cb:
            continue
        if "windows" not in cb:
            L.append(f"- {r['id']}: {cb.get('status')}"); continue
        for w, row in enumerate(cb["windows"]):
            L.append(f"- {r['id']} window {w + 1}: covariance error {row['total_cov_rel_frobenius_err']:.3%}, FC max error {row['total_fc_max_abs_err']:.4f}, power max error {row['power_max_rel_err']:.3%} — {row['label']}")
            if row["accepted"]:
                for k, t in row["decomposition"]["terms"].items():
                    L.append(f"  - {k}: proj {t['projection_weight']:+.3f}, off-diag mean {t['offdiag_mean']:+.3f}, r vs archive BOLD FC {t['pearson_vs_bold_fc_archive']:.3f}, r vs SC {t['pearson_vs_sc']:.3f}")
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


def pear_safe(t):
    return "—" if "pearson_vs_drive_fc" not in t else f"{t['pearson_vs_drive_fc']:.3f}"


if __name__ == "__main__":
    main()
