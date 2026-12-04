"""T15b (Kaiti's notes/2026-10-22_kaiti_fast_input/t15_construction_decision.md, f6f084c): the quadratic graph reference over the full
coupled unstable subspace at the inherited PING+ point, its residuals, transformed-field defects, native-state probes, compression and
evaluation costs. Algebra only; no trajectories.

Coordinates. At the coupled equilibrium xbar, J = J_net (accelerated) has 82 unstable positive-frequency eigenpairs (lambda_a, v_a);
zeta in C^82 are the coupled modal coordinates (the real 164-dimensional coordinate a is (Re, Im) of zeta), with the retained basis
E = [V, conj V], its dual rows P (the corresponding rows of the inverse eigenvector matrix; P E = I, P J = Lambda P) and the complement
Q = I - E P, invariant under J. The native field near xbar is F(xbar + y) = J y + (1/2) B(y, y) + (1/6) C(y, y, y) + ..., with B, C the
full network derivatives including the transmitted P2-rate derivatives.

Quadratic graph. Phi(zeta) = xbar + 2 Re(V zeta) + H2(zeta), P H2 = 0, with
    H2(zeta) = 2 Re(sum_{a<=b} H_ab zeta_a zeta_b) + sum_{a,b} H_ab~ zeta_a conj(zeta_b),
    ((lambda_a + lambda_b) I - J) H_ab = Q beta_ab,   ((lambda_a + conj lambda_b) I - J) H_ab~ = Q B(v_a, conj v_b),
    beta_ab = B(v_a, v_b) (a < b), (1/2) B(v_a, v_a) (a = b);
reduced quadratic field g2(zeta) = P_c (1/2) B(y, y), y = 2 Re(V zeta) (P_c the 82 positive-frequency dual rows), so
    dzeta/dt = Lambda zeta + g2(zeta)   (quadratic reference; the cubic g3 = P_c [B(y, H2) + (1/6) C(y, y, y)] is evaluated as a size only).
Structure used: B(U, V) = M0 (L0 U o L0 V) + M1 (L1 U o L1 V), node-wise products of the two sigmoid arguments (P2: L0 x = x0 + x2 + x4;
PV: L1 x = x6 + x8), with M0 carrying the local P2 terms and the transmitted rate Hessian and M1 the local PV terms.

    ../.venv/bin/python r1_t15b.py      # writes notes/2026-10-22_klaus_t15/t15b.json
"""
import json, os, sys, time, resource
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nodes, network_compare as nk
import r1_core as rc, r1_stage3 as s3, r1_stage3b as s3b, r1_variants as rv, r1_q2 as q2, r1_t14 as t14, r1_fc_score_saved as fs

OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_t15"); NS = rc.N_STATE; L0 = nodes._NMM1_LV[0]; L1 = nodes._NMM1_LV[1]
CS = nodes.NMM1_a * nodes.NMM1_A * nodes.NMM1_C


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9          # bytes on macOS


def main():
    t0 = time.time(); S = s3.setup(); N = S["net"]["N"]; W = np.asarray(S["net"]["W"], float); P = S["parent"]; m = np.full(N, P["m"]); G = q2.G_Q2; n = N * NS
    S, ch, ics = s3b.setup_auto(q2.BOV_Q2, q2.ICS_Q2, S=S); p = rv.inputs_general(P["I"], 1, q2.BOV_Q2, G, P["m"], S["net"])["p"]; out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec="f6f084c", timing={})
    cnet = rc.coupled_net(S["net"], G, P["m"], p); xbar, Fres, _ = rc.coupled_equilibrium(cnet, ch["x_star"].ravel()); Xb = xbar.reshape(N, NS)
    Jl, A, rbar = rc.port_matrices(cnet, xbar); b = np.zeros(NS); b[rc.PORT] = rc.K * rc.B_GAIN
    J = np.zeros((n, n))
    for i in range(N):
        J[i * NS:(i + 1) * NS, i * NS:(i + 1) * NS] = Jl[i]
        for j in np.flatnonzero(W[i]):
            J[i * NS:(i + 1) * NS, j * NS:(j + 1) * NS] += G * W[i, j] * np.outer(b, A[j])
    # B and C structure: second and third sigmoid derivatives at xbar
    d2 = np.array([[nodes._sig_derivs(L0 @ Xb[i], nodes.V0_P2)[2], nodes._sig_derivs(L1 @ Xb[i], nodes.V0_PV)[2]] for i in range(N)])
    d3 = np.array([[nodes._sig_derivs(L0 @ Xb[i], nodes.V0_P2)[3], nodes._sig_derivs(L1 @ Xb[i], nodes.V0_PV)[3]] for i in range(N)])
    def Mmats(d):
        M0 = np.zeros((n, N)); M1 = np.zeros((n, N))
        for i in range(N):
            M0[i * NS + 1, i] = rc.K * CS[0] * d[i, 0]; M0[i * NS + 7, i] = rc.K * CS[3] * d[i, 0]
            M1[i * NS + 3, i] = rc.K * CS[1] * d[i, 1]; M1[i * NS + 9, i] = rc.K * CS[4] * d[i, 1]
            M0[i * NS + rc.PORT, :] += rc.K * rc.B_GAIN * G * W[i] * d[:, 0]
        return M0, M1
    M0, M1 = Mmats(d2); C0, C1 = Mmats(d3)
    l0 = lambda Y: Y.reshape(N, NS, *Y.shape[1:]) [:, [0, 2, 4]].sum(1) if Y.ndim > 1 else Y.reshape(N, NS)[:, [0, 2, 4]].sum(1)
    l1 = lambda Y: Y.reshape(N, NS, *Y.shape[1:])[:, [6, 8]].sum(1) if Y.ndim > 1 else Y.reshape(N, NS)[:, [6, 8]].sum(1)
    def Bnet(U, V_):
        return M0 @ (l0(U) * l0(V_)) + M1 @ (l1(U) * l1(V_))
    def Cnet(U, V_, Y):
        return C0 @ (l0(U) * l0(V_) * l0(Y)) + C1 @ (l1(U) * l1(V_) * l1(Y))
    # check the structured B and C against the node derivatives and the transmitted rate derivatives
    rng = np.random.default_rng(152); U = rng.standard_normal(n); V_ = rng.standard_normal(n); Y_ = rng.standard_normal(n)
    acc = rc.accelerated(); ref = np.zeros(n); refc = np.zeros(n); Uu = U.reshape(N, NS); Vv = V_.reshape(N, NS); Yy = Y_.reshape(N, NS)
    for i in range(N):
        ref[i * NS:(i + 1) * NS] = acc["B"](Xb[i], float(p[i]), Uu[i], Vv[i]); refc[i * NS:(i + 1) * NS] = acc["C3"](Xb[i], float(p[i]), Uu[i], Vv[i], Yy[i])
        ref[i * NS + rc.PORT] += rc.K * rc.B_GAIN * G * np.sum(W[i] * d2[:, 0] * (Uu[:, [0, 2, 4]].sum(1)) * (Vv[:, [0, 2, 4]].sum(1)))
        refc[i * NS + rc.PORT] += rc.K * rc.B_GAIN * G * np.sum(W[i] * d3[:, 0] * (Uu[:, [0, 2, 4]].sum(1)) * (Vv[:, [0, 2, 4]].sum(1)) * (Yy[:, [0, 2, 4]].sum(1)))
    # independent finite-difference check of B on the native drift
    h = 1e-3; Fp = t14.native_drift((xbar + h * U).reshape(N, NS), p, G, m, W).ravel(); Fm = t14.native_drift((xbar - h * U).reshape(N, NS), p, G, m, W).ravel(); F0 = t14.native_drift(Xb, p, G, m, W).ravel()
    fdB = (Fp - 2 * F0 + Fm) / h ** 2
    out["structure_checks"] = dict(B_vs_node_derivatives_rel=float(np.max(np.abs(Bnet(U, V_) - ref)) / np.max(np.abs(ref))), C_vs_node_derivatives_rel=float(np.max(np.abs(Cnet(U, V_, Y_) - refc)) / np.max(np.abs(refc))),
                                   B_vs_native_second_difference_rel=float(np.max(np.abs(Bnet(U, U) - fdB)) / np.max(np.abs(fdB))), equilibrium_residual=float(np.max(np.abs(F0))))
    # spectral basis, dual and projectors
    # retained right/left eigenvectors directly (the full eigenvector matrix is ill-conditioned through the clustered stable spectrum);
    # stable-complement solves through the complex Schur form (unitary, well conditioned)
    import scipy.linalg as sla
    t1 = time.time(); ev, Vf = np.linalg.eig(J); unst = np.flatnonzero(ev.real > 0); posi = unst[ev[unst].imag > 0]; V = Vf[:, posi]; lam = ev[posi]
    evl, Ul = np.linalg.eig(J.T); Pc = np.zeros((posi.size, n), complex)
    for k_, l_ in enumerate(lam):
        u_ = Ul[:, int(np.argmin(np.abs(evl - l_)))]; Pc[k_] = u_ / (u_ @ V[:, k_])          # row l with l J = lambda l is u^T, J^T u = lambda u
    Tsch, Zsch = sla.schur(J, output="complex"); dst = np.diag(Tsch)[np.diag(Tsch).real <= 0]; out["timing"]["eig_schur_s"] = time.time() - t1
    E = np.hstack([V, V.conj()]); Pd = np.vstack([Pc, Pc.conj()]); Qp = np.eye(n) - (E @ Pd).real; Vf = None
    out["basis"] = dict(n_unstable=int(unst.size), n_pos=int(posi.size), cond_retained_V=float(np.linalg.cond(V)), PE_minus_I=float(np.max(np.abs(Pd @ E - np.eye(2 * N)))),
                        JE_minus_ELam=float(np.max(np.abs(J @ V - V * lam)) / np.max(np.abs(J @ V))), PJ_minus_LamP=float(np.max(np.abs(Pc @ J - lam[:, None] * Pc)) / np.max(np.abs(Pc @ J))),
                        QJ_minus_JQ=float(np.max(np.abs(Qp @ J - J @ Qp)) / np.max(np.abs(J))), stable_max_real=float(dst.real.max()), stable_min_real=float(dst.real.min()),
                        lam_real=[float(lam.real.min()), float(lam.real.max())], lam_hz=[float(lam.imag.min() / 2 / np.pi), float(lam.imag.max() / 2 / np.pi)])
    # quadratic homological coefficients
    t1 = time.time(); l0V = l0(V); l1V = l1(V)                                  # (N nodes, 82 modes)
    ia, ib = np.triu_indices(N); npp = ia.size
    R_pp = M0 @ (l0V[:, ia] * l0V[:, ib]) + M1 @ (l1V[:, ia] * l1V[:, ib]); R_pp[:, ia == ib] *= 0.5
    ja, jb = np.meshgrid(np.arange(N), np.arange(N), indexing="ij"); ja = ja.ravel(); jb = jb.ravel()
    R_pm = M0 @ (l0V[:, ja] * l0V[:, jb].conj()) + M1 @ (l1V[:, ja] * l1V[:, jb].conj())
    mu_pp = lam[ia] + lam[ib]; mu_pm = lam[ja] + lam[jb].conj()
    ZQ = Zsch.conj().T @ Qp
    def solve(R, mu):
        Y = ZQ @ R; H = np.empty_like(Y)
        for c_ in range(Y.shape[1]):
            H[:, c_] = sla.solve_triangular(mu[c_] * np.eye(n) - Tsch, Y[:, c_], check_finite=False)
        return Zsch @ H
    H_pp = solve(R_pp, mu_pp); H_pm = solve(R_pm, mu_pm); out["timing"]["homological_s"] = time.time() - t1
    t1 = time.time()
    res_pp = (H_pp * mu_pp[None, :] - J @ H_pp) - Qp @ R_pp; res_pm = (H_pm * mu_pm[None, :] - J @ H_pm) - Qp @ R_pm
    out["homological"] = dict(n_pairs_zz=int(npp), n_pairs_zzbar=int(ja.size), residual_rel_zz_max=float(np.max(np.linalg.norm(res_pp, axis=0) / np.maximum(np.linalg.norm(Qp @ R_pp, axis=0), 1e-300))),
                              residual_rel_zzbar_max=float(np.max(np.linalg.norm(res_pm, axis=0) / np.maximum(np.linalg.norm(Qp @ R_pm, axis=0), 1e-300))),
                              PH_max_rel=float(max(np.max(np.abs(Pd @ H_pp)), np.max(np.abs(Pd @ H_pm))) / max(np.max(np.abs(H_pp)), np.max(np.abs(H_pm)))),
                              min_abs_denominator=float(min(np.min(np.abs(mu_pp[None, :] - dst[:, None])), np.min(np.abs(mu_pm[None, :] - dst[:, None])))),
                              storage_MB=float((H_pp.nbytes + H_pm.nbytes) / 1e6), residual_check_s=time.time() - t1)
    del res_pp, res_pm
    def H2(z):
        return 2 * np.real(H_pp @ (z[ia] * z[ib])) + np.real(H_pm @ (z[ja] * z[jb].conj()))
    def Phi(z):
        return xbar + 2 * np.real(V @ z) + H2(z)
    def g2(z):
        y = 2 * np.real(V @ z); return Pc @ (0.5 * Bnet(y, y))
    def gfull(z):
        return lam * z + g2(z)
    def defect(z, Hfun=H2, gfun=gfull):
        ph = lambda zz: xbar + 2 * np.real(V @ zz) + Hfun(zz); g = gfun(z); hh = 1e-3
        D = t14.native_drift(ph(z).reshape(N, NS), p, G, m, W).ravel() - (ph(z + hh * g) - ph(z - hh * g)) / (2 * hh); return D
    # transformed-field defect in several directions
    rows = []
    for k in range(3):
        u = rng.standard_normal(N) + 1j * rng.standard_normal(N); u /= np.abs(u).max(); r = []
        for eps in (1e-2, 1e-1, 1.0, 10.0):
            D = defect(eps * u); r.append(float(np.max(np.abs(D))))
        rd = dict(direction=k, defect_max=r, ratio_per_decade=[r[i + 1] / r[i] for i in range(len(r) - 1)])
        D1 = None
        rows.append(rd)
    lin_rows = []
    for k in range(1):
        u = rng.standard_normal(N) + 1j * rng.standard_normal(N); u /= np.abs(u).max(); r = []
        for eps in (1e-2, 1e-1, 1.0, 10.0):
            D = defect(eps * u, Hfun=lambda z: np.zeros(n), gfun=lambda z: lam * z); r.append(float(np.max(np.abs(D))))
        lin_rows.append(dict(defect_max=r, ratio_per_decade=[r[i + 1] / r[i] for i in range(len(r) - 1)]))
    out["transformed_field_defect"] = dict(quadratic_graph=rows, linear_chart_only=lin_rows, note="exact-by-construction central difference for D Phi (Phi is quadratic); ratio 1000 per decade = O(eps^3)")
    # compression: truncated SVD of the stacked chart coefficients; O(eps^2) prefactor and evaluation cost
    t1 = time.time(); Hs = np.hstack([H_pp, H_pm]); Uh, sv, Vh = np.linalg.svd(Hs, full_matrices=False); out["timing"]["svd_s"] = time.time() - t1
    comp = []; u = rng.standard_normal(N) + 1j * rng.standard_normal(N); u /= np.abs(u).max()
    for rank in (10, 40, 160, 400):
        Ur = Uh[:, :rank] * sv[:rank]; Vr = Vh[:rank]; Vpp = Vr[:, :npp]; Vpm = Vr[:, npp:]
        Hr = lambda z, Ur=Ur, Vpp=Vpp, Vpm=Vpm: 2 * np.real(Ur @ (Vpp @ (z[ia] * z[ib]))) + np.real(Ur @ (Vpm @ (z[ja] * z[jb].conj())))
        r = [float(np.max(np.abs(defect(eps * u, Hfun=Hr)))) for eps in (1e-2, 1e-1, 1.0)]
        tt = time.time(); zz = u * 1.0
        for _ in range(50):
            Hr(zz)
        comp.append(dict(rank=rank, relative_frobenius_error=float(np.sqrt(np.sum(sv[rank:] ** 2) / np.sum(sv ** 2))), defect_max=r, ratio_per_decade=[r[1] / r[0], r[2] / r[1]], eval_ms=(time.time() - tt) / 50 * 1e3))
    tt = time.time()
    for _ in range(20):
        H2(u)
    full_ms = (time.time() - tt) / 20 * 1e3; tt = time.time()
    for _ in range(200):
        g2(u)
    g2_ms = (time.time() - tt) / 200 * 1e3
    out["compression"] = dict(singular_values_head=[float(x) for x in sv[:10]], sv_ratio_10_40_160_400=[float(sv[k] / sv[0]) for k in (10, 40, 160, 400)], rows=comp, full_H2_eval_ms=full_ms, g2_eval_ms_numpy=g2_ms,
                              extrapolated_hours_per_2400s=dict(g2_4_stages=g2_ms * 4 * rc.steps(2400.0, s3b.DT) / 3.6e6, full_H2_every_1ms=full_ms * rc.steps(2400.0, 1e-3) / 3.6e6),
                              note="numpy timings on one core including Python overhead; a compiled kernel would be faster for g2 (two 82x164 and one 164x82 products plus node-wise products)")
    # rate-projected chart for the observation (only the 82 sender rates are needed): A_rows . H, and the mode-frequency spacing
    Arow = np.zeros((N, n))
    for i in range(N):
        Arow[i, i * NS:(i + 1) * NS] = A[i]
    Hr_pp = Arow @ H_pp; Hr_pm = Arow @ H_pm; tt = time.time()
    for _ in range(200):
        2 * np.real(Hr_pp @ (u[ia] * u[ib])) + np.real(Hr_pm @ (u[ja] * u[jb].conj()))
    rate_ms = (time.time() - tt) / 200 * 1e3
    out["compression"]["rate_projected_H2_eval_ms"] = rate_ms; out["compression"]["extrapolated_hours_per_2400s"]["rate_H2_every_0p5ms"] = rate_ms * rc.steps(2400.0, 5e-4) / 3.6e6
    fz = np.sort(lam.imag / 2 / np.pi); df = np.abs(fz[:, None] - fz[None, :])[np.triu_indices(N, 1)]
    out["mode_frequencies"] = dict(range_hz=[float(fz[0]), float(fz[-1])], mean_adjacent_spacing_hz=float(np.mean(np.diff(fz))), median_adjacent_spacing_hz=float(np.median(np.diff(fz))),
                                   pairs_with_difference_below_0p1hz=int(np.sum(df < 0.1)), pairs_0p01_to_0p1hz=int(np.sum((df >= 0.01) & (df < 0.1))), pairs_total=int(df.size),
                                   note="zeta_a conj(zeta_b) terms of H2 oscillate at f_a - f_b (linear-mode frequencies; nonlinear frequencies differ)")
    # native-state probes: T13 native initial states and final states (2400 s)
    probes = {}
    for ic in q2.ICS_Q2:
        nid = f"s3b_q2native_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms"; z = np.load(os.path.join(q2.OUT, "records", nid + ".npz"))
        for tag, X in (("initial", ics[ic][0]), ("final_2400s", np.asarray(z["final"], float))):
            y = X.ravel() - xbar; zeta = Pc @ y; lin = 2 * np.real(V @ zeta); stable = y - lin; h2 = H2(zeta)
            ylin = 2 * np.real(V @ zeta); g2v = g2(zeta); g3v = Pc @ (Bnet(ylin, h2) + Cnet(ylin, ylin, ylin) / 6.0)
            Fn = t14.native_drift(X, p, G, m, W).ravel(); g_red = lam * zeta + g2v
            probes[f"ic{ic}_{tag}"] = dict(zeta_abs_median=float(np.median(np.abs(zeta))), stable_part_rel=float(np.linalg.norm(stable) / np.linalg.norm(y)),
                                           graph_residual_rel=float(np.linalg.norm(stable - h2) / np.linalg.norm(y)), h2_rel=float(np.linalg.norm(h2) / np.linalg.norm(y)),
                                           lam_zeta_median=float(np.median(np.abs(lam * zeta))), g2_median=float(np.median(np.abs(g2v))), g3_median=float(np.median(np.abs(g3v))),
                                           Re_lam_zeta_median=float(np.median(np.abs(lam.real * zeta))),
                                           projected_native_drift_vs_reduced_rel=float(np.linalg.norm(Pc @ Fn - g_red) / np.linalg.norm(Pc @ Fn)),
                                           projected_native_drift_vs_linear_rel=float(np.linalg.norm(Pc @ Fn - lam * zeta) / np.linalg.norm(Pc @ Fn)))
    out["native_probes"] = dict(probes, note="zeta = P_c (x - xbar); stable_part_rel = |Q (x - xbar)| / |x - xbar|; graph_residual_rel = |Q (x - xbar) - H2(zeta)| / |x - xbar|; sizes are phase-retained actual values at the probe")
    # observation through the chart (second order): r_j = rbar_j + a_j . (E zeta + H2)_j + (1/2) s2_j (L0 E zeta)_j^2
    out["observation"] = "r_j(zeta) = rbar_j + a_j . [2 Re(V zeta) + H2(zeta)]_j + (1/2) S''_j (L0 [2 Re(V zeta)]_j)^2 + O(|zeta|^3); drive X_i = 270 r_i + p_i + G sum_j W_ij (r_j - m) to the same order"
    out["timing"]["total_s"] = time.time() - t0; out["peak_rss_gb"] = rss_gb()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "t15b.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
