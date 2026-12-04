"""Below-Hopf (noisy fixed point) coupling calibration, linear theory only (no integration).

For NMM1 and NMM2 on ENIGMA82 at the frozen fixed-point operating point (network82.build82), sweep G as a fraction of
the first critical coupling of the compensated fixed-point reference and compute the predicted 0.01-0.1 Hz FC of the
full BOLD drive, X = (M I + G W) a*.y + d u, from the Jacobian transfer with independent white sources (common noise
scaling cancels in FC). Reports, per G: mean and SD of edge FC, the SD ratio to the 1000-s sampling SD 0.103,
Pearson FC-SC, and Pearson/Spearman fit to the HCP group FC (ENIGMA toolbox, Fisher z, same 82-region order).
The drive FC is reported, not BOLD: the hemodynamic transfer is common to all nodes and changes FC by < 1e-12 here
(Kaiti, cdfbd4b). Usage: ../.venv/bin/python calib_subcritical_linear.py <out.json>
"""
import json, os, sys, time
import numpy as np
from scipy.stats import spearmanr
import network82 as n82
import network_compare as nk
import network_fields as nfd
import noise_compare as nc
import synaptic_drive as sd

HERE = os.path.dirname(os.path.abspath(__file__))
FC_EMP = os.path.join(HERE, "..", "data", "fc_enigma_hcp", "funcMatrix_with_sctx.csv")
FRAC = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98, 0.99, 0.995)
F = np.linspace(0.01, 0.1, 31)
NULL_SD = 0.103


def predicted_fc(name, G):
    R, net, xs, eq, _, _ = n82.build82(name, G)
    N, n = 82, R["n"]
    Ls, _, _ = nk.physical_noise(R, eq["sigma_native"]); lhat = Ls / eq["sigma_native"]
    M, _, d = sd.drive_constants(dict(R["pt"], par=float(net["par"][0])))
    J = nfd.jac(net, xs); X = xs.reshape(N, n)
    A = np.zeros((N, N * n)); L = np.zeros((N * n, N))
    for i in range(N):
        A[i, i * n:(i + 1) * n] = nc.rate_gradient(name, X[i]); L[i * n:(i + 1) * n, i] = lhat
    Cd = (M * np.eye(N) + G * np.asarray(net["W"])) @ A
    I = np.eye(N * n); C = np.zeros((N, N)); Cn = np.zeros((N, N))
    w = np.full(F.size, F[1] - F[0]); w[[0, -1]] /= 2
    for fi, wi in zip(F, w):
        Tn = Cd @ np.linalg.solve(2j * np.pi * fi * I - J, L); T = Tn + d * np.eye(N)
        C += wi * np.real(T @ T.conj().T); Cn += wi * np.real(Tn @ Tn.conj().T)
    ev = np.array(eq["spectrum"]); lead = ev[np.argmax(ev[:, 0])]
    return C, Cn, np.asarray(net["W"]), dict(max_real_eig_per_s=float(lead[0]), lead_freq_hz=float(abs(lead[1]) / (2 * np.pi)))


def corr_mat(C):
    s = np.sqrt(np.diag(C)); return C / np.outer(s, s)


def main(path):
    if os.path.exists(path):
        raise SystemExit("refusing to overwrite")
    t0 = time.time(); iu = np.triu_indices(82, 1)
    emp = np.loadtxt(FC_EMP, delimiter=","); fe = emp[iu]; okE = np.isfinite(fe)   # all 3321 edges; the 11 zeros are data (negative subject FC set to 0 before Fisher z)
    audit = json.load(open(n82.AUDIT))["models"]
    out = dict(method=__doc__, null_sd=NULL_SD, models={})
    for name in ("NMM1", "NMM2"):
        gc = audit[name]["first_critical_G"]; rows = []
        for fr in FRAC:
            G = fr * gc
            try:
                C, Cn, W, sp = predicted_fc(name, G)
            except ValueError as e:
                rows.append(dict(frac=fr, G=G, rejected=str(e))); continue
            sc = W[iu]
            row = dict(frac=fr, G=G, **sp)
            for lab, M_ in (("full_drive", C), ("neural_only", Cn)):
                e = corr_mat(M_)[iu]
                row[lab] = dict(fc_mean=float(e.mean()), fc_sd=float(e.std()), sd_over_null=float(e.std() / NULL_SD),
                                fc_sc_r=float(np.corrcoef(e, sc)[0, 1]) if e.std() > 0 else None,
                                fit_emp_pearson=float(np.corrcoef(e[okE], fe[okE])[0, 1]) if e.std() > 0 else None,
                                fit_emp_spearman=float(spearmanr(e[okE], fe[okE])[0]) if e.std() > 0 else None)
            rows.append(row); print(name, f"{fr:5.3f}", json.dumps({k: row[k] for k in ("max_real_eig_per_s", "full_drive")}), flush=True)
        out["models"][name] = dict(first_critical_G=gc, rows=rows)
    sc = W[iu]
    out["empirical"] = dict(n_edges=int(okE.sum()), emp_fc_sc_r=float(np.corrcoef(fe[okE], sc[okE])[0, 1]),
                            emp_fc_sc_spearman=float(spearmanr(fe[okE], sc[okE])[0]), emp_mean_z=float(fe[okE].mean()))
    out["wall_s"] = time.time() - t0
    json.dump(out, open(path, "w"), indent=1); print(json.dumps(out["empirical"]), out["wall_s"])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
