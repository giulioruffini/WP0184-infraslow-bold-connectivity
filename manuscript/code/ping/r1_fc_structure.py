"""Where the strong-coupling model FC pattern comes from, from saved records only (no integration).

Compares the empirical target z, the SC, the SC in-strength k_i and the receptor map rho_i at node and edge level, then
the replicate-window mean signed BOLD FC of the long native records against the same descriptors, including the residual
of each after a linear fit on SC. Written for the block-2 next-step recommendation (18 Oct 2026).

    ../.venv/bin/python r1_fc_structure.py > ../../../notes/2026-10-18_klaus_fit/block2/fc_structure.txt
"""
import glob, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import network82_calib as cal, r1_fc_score_saved as fs, r1_stage3 as s3

FIT = os.path.join(fs.ROOT, "notes", "2026-10-18_klaus_fit")
SETTINGS = (("block7", "s3b_longp1_a1_b0_G81.0029"), ("block7", "s3b_longp1_a1_b-1.5_G81.0029"), ("block7", "s3b_longp1_a1_b0_G324.012"), ("block7", "s3b_longp1_a1_b-1.5_G324.012"),
            ("block6", "s3b_longrn_a1_b0_ell0.45"), ("block6", "s3b_longrn_a1_b-1.5_ell0.45"),
            ("block5", "s3b_long_a1_b-2_ell0.45"), ("block5", "s3b_long_a1_b-1.5_ell0.525"), ("block5", "s3b_long_a1_b-2_ell0.525"), ("block5", "s3b_long_a1_b-1.5_ell0.45_ic140[34]"),
            ("block4", "s3b_long_a1_b-1.5_ell0.45"), ("block4", "s3b_long_a1_b-1_ell0.45"), ("block4", "s3b_long_a1_b-0.5_ell0.45_ic140[34]"), ("block4", "s3b_long_a1_b-1.5_ell0.6"), ("block4", "s3b_long_a1_b-1_ell0.6"),
            ("block4", "s3b_noisy_a1_b0.5_ell0.6_c100"),
            ("block3", "s3b_long_a1_b-0.5_ell0.45"), ("block3", "s3b_long_a1_b0.5_ell0.45"), ("block3", "s3b_long_a0_b-0.5_ell0.6"), ("block3", "s3b_long_a0_b0.5_ell0.6"),
            ("block3", "s3b_noisy_a1_b0_ell0.6_c100"), ("block3", "s3b_noisy_mu-1_a1_b0_G107.6_c100"),
            ("block2", "s3b_long_a1_b0_ell0.6"), ("block2", "s3b_long_a1_b0_ell0.45"), ("block2", "s3b_long_a0_b0_ell0.6"), ("block2", "s3b_long_a0_b0_ell0.45"),
            ("block1", "s3b_long_a0_b0_ell0.9"), ("block1", "s3b_long_a1_b0_ell0.3"), ("block1", "s3b_long_a0_b0_ell0.3"), ("block1", "s3b_long_a1_b0_ell0.1"),
            ("block1", "s3b_noisy_a1_b0_ell0.6_c1_"))


def main():
    z = cal.load_target(); S = s3.setup(); net = S["net"]; W = net["W"]; rho = net["rho"]; k = net["k"]; IU = fs.IU; P = S["parent"]
    c = lambda a, b: float(np.corrcoef(a, b)[0, 1]); resid = lambda y, x: y - np.polyval(np.polyfit(x, y, 1), x)
    Z = np.zeros((82, 82)); Z[IU] = z; Z += Z.T; s_t = Z.sum(1) / 81
    sce = W[IU]; ksum = (k[:, None] + k[None, :])[IU]; rsum = (rho[:, None] + rho[None, :])[IU]; res_t = resid(z, sce)
    print(f"target: mean z {z.mean():.6f}, mean tanh(z) {np.tanh(z).mean():.6f}; parent I {P['I']:.3f}, beta_H {P['beta_H']:.3f}; rho min {rho.min():.3f} max {rho.max():.3f}; k min {k.min():.3f} max {k.max():.3f}")
    print(f"node level: corr(target strength, k) {c(s_t, k):+.3f}; corr(target strength, rho) {c(s_t, rho):+.3f}; corr(k, rho) {c(k, rho):+.3f}")
    print(f"edge level: corr(target, SC) {c(z, sce):+.3f}; corr(target, k_i+k_j) {c(z, ksum):+.3f}; corr(target, rho_i+rho_j) {c(z, rsum):+.3f}; corr(SC, k_i+k_j) {c(sce, ksum):+.3f}")
    print(f"target residual after a linear fit on SC: corr with k_i+k_j {c(res_t, ksum):+.3f}, with rho_i+rho_j {c(res_t, rsum):+.3f}")
    print("\nmodel signed BOLD FC, mean over replicate windows:")
    print("pooled signed-FC diagnostics (apart from the per-window target-transformed objective). Two mean-z columns: 'pooled-raw z' transforms the")
    print("replicate-window mean of the signed FC (a diagnostic, not the objective); 'objective z' transforms each replicate window first and averages the")
    print("per-window means of the target-matched z (the objective's convention).")
    print("setting | corr(FC,SC) | corr(FC,k+k) | corr(FC,rho+rho) | node strength vs k | vs rho | vs target strength | corr(FC,target) | residuals after SC: model vs target | n windows | signed mean r | pooled-raw z | objective z")
    for blk, st in SETTINGS:
        F = np.zeros((82, 82)); n = 0; zobj = []
        for p in sorted(glob.glob(os.path.join(FIT, blk, "records", st + "*_dt0.25ms.npz"))):
            a = np.load(p)
            for w in range(a["coef"].shape[1]):
                Fw = fs.fc_of(np.real(a["coef"][2, w, 0] @ a["coef"][2, w, 0].conj().T))
                if Fw is not None:
                    F += Fw; n += 1; zobj.append(float(cal.target_transform(Fw[IU])[0].mean()))
        if not n:
            continue
        F /= n; e = F[IU]; s_m = (F - np.eye(82)).sum(1) / 81; res_m = resid(e, sce); zb, _ = cal.target_transform(e)
        print(f"{st[4:]} | {c(e, sce):+.3f} | {c(e, ksum):+.3f} | {c(e, rsum):+.3f} | {c(s_m, k):+.3f} | {c(s_m, rho):+.3f} | {c(s_m, s_t):+.3f} | {c(e, z):+.3f} | {c(res_m, res_t):+.3f} | {n} | {e.mean():+.3f} | {zb.mean():.3f} | {np.mean(zobj):.4f}")


if __name__ == "__main__":
    main()
