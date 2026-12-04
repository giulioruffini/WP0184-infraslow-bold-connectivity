"""Saved-data check for the next-comparison recommendation (19 Oct 2026): does the SC in-strength structure of the model
FC block the fit? Partials a linear fit on [1, k_i + k_j, k_i k_j] out of the replicate-window mean signed FC and rescores
against the target (a linear heuristic, not a prediction of the dynamics under a changed coupling normalization); also the
anatomical block means (cortex-cortex, cortex-subcortex, subcortex-subcortex), the in-strength of cortical and subcortical
nodes, and the target's correlation with a row-normalized SC. No integration.

    ../.venv/bin/python r1_fc_partial_k.py > ../../../notes/2026-10-18_klaus_fit/block5/fc_partial_k.txt
"""
import glob, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import network82_calib as cal, r1_fc_score_saved as fs, r1_stage3 as s3

FIT = os.path.join(fs.ROOT, "notes", "2026-10-18_klaus_fit")
SETTINGS = (("block7", "s3b_longp1_a1_b0_G81.0029"), ("block7", "s3b_longp1_a1_b-1.5_G81.0029"), ("block7", "s3b_longp1_a1_b0_G324.012"), ("block7", "s3b_longp1_a1_b-1.5_G324.012"),
            ("block6", "s3b_longrn_a1_b0_ell0.45"), ("block6", "s3b_longrn_a1_b-1.5_ell0.45"), ("block2", "s3b_long_a1_b0_ell0.45"), ("block3", "s3b_long_a1_b-0.5_ell0.45"), ("block4", "s3b_long_a1_b-1.5_ell0.45"), ("block5", "s3b_long_a1_b-2_ell0.45"),
            ("block5", "s3b_long_a1_b-1.5_ell0.525"), ("block2", "s3b_long_a1_b0_ell0.6"), ("block4", "s3b_long_a1_b-1_ell0.6"), ("block2", "s3b_long_a0_b0_ell0.6"),
            ("block1", "s3b_long_a0_b0_ell0.9"), ("block1", "s3b_noisy_a1_b0_ell0.6_c1_"), ("block3", "s3b_noisy_a1_b0_ell0.6_c100"))


def main():
    z = cal.load_target(); S = s3.setup(); net = S["net"]; W = net["W"]; k = net["k"]; rho = net["rho"]; IU = fs.IU; lab = list(net["labels"])
    c = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    sub = np.array([not (l.startswith("L_") or l.startswith("R_")) for l in lab]); sube = (sub[:, None] | sub[None, :])[IU]; ss = (sub[:, None] & sub[None, :])[IU]; cc = ~sube; cs = sube & ~ss
    print(f"subcortical nodes {int(sub.sum())} ({int(cc.sum())} cortex-cortex, {int(cs.sum())} cortex-subcortex, {int(ss.sum())} subcortex-subcortex edges)")
    print(f"in-strength k: cortical median {np.median(k[~sub]):.3f} mean {k[~sub].mean():.3f}; subcortical median {np.median(k[sub]):.3f} mean {k[sub].mean():.3f}; corr(k, subcortical) {c(k, sub.astype(float)):+.3f}; corr(rho, subcortical) {c(rho, sub.astype(float)):+.3f}")
    Wr = W / k[:, None]; Ws = 0.5 * (Wr + Wr.T); sce = W[IU]; kk = np.outer(k, k)[IU]; ks = (k[:, None] + k[None, :])[IU]
    print(f"row-normalized W: row sums {Wr.sum(1).min():.3f}..{Wr.sum(1).max():.3f}, spectral radius {np.max(np.abs(np.linalg.eigvals(Wr))):.4f}")
    print(f"target: corr with SC {c(z, sce):.3f}; with symmetrized row-normalized SC {c(z, Ws[IU]):.3f}; with k_i k_j {c(z, kk):.3f}; with k_i + k_j {c(z, ks):.3f}")
    zt = np.zeros((82, 82)); zt[IU] = z; zt += zt.T; st = zt.sum(1) / 81
    print(f"target block means (z): cortex-cortex {z[cc].mean():.3f}, cortex-subcortex {z[cs].mean():.3f}, subcortex-subcortex {z[ss].mean():.3f}; node strength cortical {st[~sub].mean():.3f}, subcortical {st[sub].mean():.3f}")
    X = np.column_stack([np.ones_like(sce), ks, kk])
    partial = lambda e: e - X @ np.linalg.lstsq(X, e, rcond=None)[0] + e.mean()
    print("\nmodel signed FC, replicate-window mean: target-matched Pearson before -> after partialling [1, k_i+k_j, k_i k_j]; block means in signed r; block means in")
    print("target-matched z (each replicate window transformed, then averaged; comparable with the target's z block means above); node strength vs the original in-strength k")
    for blk, stem in SETTINGS:
        F = np.zeros((82, 82)); n = 0; zb = []
        for p in sorted(glob.glob(os.path.join(FIT, blk, "records", stem + "*_dt0.25ms.npz"))):
            a = np.load(p)
            for w in range(a["coef"].shape[1]):
                Fw = fs.fc_of(np.real(a["coef"][2, w, 0] @ a["coef"][2, w, 0].conj().T))
                if Fw is not None:
                    F += Fw; n += 1; zb.append(cal.target_transform(Fw[IU])[0])
        if not n:
            continue
        F /= n; e = F[IU]; z0, _ = cal.target_transform(e); z1, _ = cal.target_transform(partial(e))
        zm = np.mean(zb, 0)
        print(f"  {stem[4:]:28s} {c(z0, z):.3f} -> {c(z1, z):.3f} | r: cc {e[cc].mean():+.3f} cs {e[cs].mean():+.3f} ss {e[ss].mean():+.3f} | z: cc {zm[cc].mean():.3f} cs {zm[cs].mean():.3f} ss {zm[ss].mean():.3f} | strength vs k {c((F - np.eye(82)).sum(1) / 81, k):+.2f} | n {n}")


if __name__ == "__main__":
    main()
