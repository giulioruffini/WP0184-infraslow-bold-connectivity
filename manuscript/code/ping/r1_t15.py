"""T15 diagnostics (Kaiti's approval_and_reduction_handoff.md e18ae32; T14 construction review ef336d0): the quantities that decide
which reduction is consistent at the inherited PING+ point (alpha 1, beta/beta_H -1.5, G 324.0117481858343). Algebra and derivative
checks only; no trajectories.

    1. coupled equilibrium xbar of the native network and its residual; effective receiver inputs ubar_i = p_i + G sum_j W_ij (rbar_j - m)
    2. network Jacobian J_net = blockdiag(J_i) + G (W kron b a_j^T) at xbar: leading spectrum, the 82 oscillatory pairs, the spectral gap
    3. node-local critical modes at xbar and the projected linear coupling K_ij = p_i^H b G W_ij a_j q_j, Kt_ij = p_i^H b G W_ij a_j conj(q_j),
       compared with the local growth rates, frequencies and gaps; invariance defect of the node basis under J_net; principal angles between
       the node critical subspace and the leading network subspace
    4. local quadratic and cubic coefficients at xbar_i off Hopf (h11 = (2 Re lam - J)^-1 B(q, qbar), h20 = (2 lam - J)^-1 B(q, q),
       c1 = p^H [C3(q,q,qbar) + 2 B(q,h11) + B(qbar,h20)] / 2) against the Hopf-frozen values used by SL1
    5. term sizes in the receiver drift at the native amplitude
    6. transformed-field defect D(z) = F_net(Phi(z)) - D Phi(z)[g(z)] along z = eps u for: (A) SL1 as implemented (isolated equilibria,
       Hopf-frozen chart); (B) node basis at the coupled equilibrium with local off-Hopf chart, projected linear coupling (z and conj z),
       projected quadratic transmission and local cubic; (C) the linear network-eigenvector chart at xbar (exact linear invariance).

    ../.venv/bin/python r1_t15.py     # writes notes/2026-10-22_klaus_t15/diagnostics.json
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nodes, normal_form as nf, network_compare as nk, sampler_nb as sn
import r1_core as rc, r1_stage3 as s3, r1_stage3b as s3b, r1_variants as rv, r1_q2 as q2, r1_t14 as t14

OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_t15"); NS = rc.N_STATE; L2 = nodes._NMM1_LV[0]


def sender_derivs(x):
    s0, s1, s2, s3_ = nodes._sig_derivs(L2 @ x, nodes.V0_P2); return s0, s1 * L2, s2, s3_


def F_net(X, par, G, m, W):
    return t14.native_drift(X, par, G, m, W)


def main():
    t0 = time.time(); S = s3.setup(); N = S["net"]["N"]; W = np.asarray(S["net"]["W"], float); P = S["parent"]; hc = S["hc"]; m = np.full(N, P["m"]); G = q2.G_Q2
    S, ch, ics = s3b.setup_auto(q2.BOV_Q2, q2.ICS_Q2, S=S); p = rv.inputs_general(P["I"], 1, q2.BOV_Q2, G, P["m"], S["net"])["p"]; acc = rc.accelerated(); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec="ef336d0")
    b = np.zeros(NS); b[rc.PORT] = rc.K * rc.B_GAIN
    # 1. coupled equilibrium
    cnet = rc.coupled_net(S["net"], G, P["m"], p); xbar, Fres, its = rc.coupled_equilibrium(cnet, ch["x_star"].ravel()); Xb = xbar.reshape(N, NS)
    Jl, A, rbar = rc.port_matrices(cnet, xbar); ubar = p + G * (W @ (rbar - m)); rstar = np.array([sender_derivs(ch["x_star"][i])[0] for i in range(N)])
    out["coupled_equilibrium"] = dict(newton_iterations=int(its), residual_max=float(np.max(np.abs(Fres))), shift_from_isolated_max=float(np.max(np.abs(Xb - ch["x_star"]))),
                                      constant_residual_at_isolated=dict(min=float((G * (W @ (rstar - m))).min()), max=float((G * (W @ (rstar - m))).max()), median=float(np.median(G * (W @ (rstar - m))))),
                                      ubar_minus_p=dict(min=float((ubar - p).min()), max=float((ubar - p).max()), median=float(np.median(ubar - p))),
                                      native_T13_mean_incoming_median=-0.847, rbar_minus_rstar_max=float(np.max(np.abs(rbar - rstar))))
    # 2. network Jacobian and spectrum
    Jn = np.zeros((N * NS, N * NS))
    for i in range(N):
        Jn[i * NS:(i + 1) * NS, i * NS:(i + 1) * NS] = Jl[i]
        for j in np.flatnonzero(W[i]):
            Jn[i * NS:(i + 1) * NS, j * NS:(j + 1) * NS] += G * W[i, j] * np.outer(b, A[j])
    ev, V = np.linalg.eig(Jn); order = np.argsort(-ev.real); ev = ev[order]; V = V[:, order]
    pos = ev.imag > 0; lead = ev[pos][:N]; rest_after = np.sort(ev.real)[::-1][2 * N:]
    out["network_spectrum"] = dict(leading_real=[float(lead.real.min()), float(lead.real.max())], leading_hz=[float(lead.imag.min() / (2 * np.pi)), float(lead.imag.max() / (2 * np.pi))],
                                   n_unstable=int(np.sum(ev.real > 0)), n_unstable_pairs=int(np.sum((ev.real > 0) & (ev.imag > 0))), next_real_after_164=float(rest_after[0]) if rest_after.size else None,
                                   top_real_values=[float(v) for v in np.sort(ev.real)[::-1][:6]], real_at_rank_160_170=[float(v) for v in np.sort(ev.real)[::-1][158:170]],
                                   leading_are_82_pairs=bool(np.sum((ev[:2 * N].imag != 0)) == 2 * N))
    # 3. node-local modes at xbar, projected linear coupling, invariance defect, principal angles
    Q = np.zeros((N, NS), complex); Pl = np.zeros((N, NS), complex); lam = np.zeros(N, complex); rest = np.zeros(N)
    for i in range(N):
        md = nf.critical_modes(acc, float(ubar[i]), Xb[i]); Q[i] = md["q"]; Pl[i] = md["p"]; lam[i] = md["lam"]; rest[i] = md["rest"]
    pb = np.array([np.vdot(Pl[i], b) for i in range(N)]); g1 = np.array([A[i] @ Q[i] for i in range(N)])
    K = pb[:, None] * G * W * g1[None, :]; Kt = pb[:, None] * G * W * np.conj(g1)[None, :]
    out["node_basis"] = dict(lam_real=[float(lam.real.min()), float(lam.real.max())], lam_hz=[float(lam.imag.min() / (2 * np.pi)), float(lam.imag.max() / (2 * np.pi))], rest_max=float(rest.max()),
                             lam_isolated_real=[float(ch["lam"].real.min()), float(ch["lam"].real.max())], K_rowsum_abs=[float(np.abs(K).sum(1).min()), float(np.abs(K).sum(1).max()), float(np.median(np.abs(K).sum(1)))],
                             K_diag_free_spectral_radius=float(np.max(np.abs(np.linalg.eigvals(K)))), Kt_rowsum_abs_median=float(np.median(np.abs(Kt).sum(1))),
                             ratio_K_to_Re_lam_median=float(np.median(np.abs(K).sum(1) / lam.real)), ratio_K_to_gap_median=float(np.median(np.abs(K).sum(1) / (lam.real - rest))))
    Qb = np.zeros((N * NS, N), complex); Pb = np.zeros((N * NS, N), complex)
    for i in range(N):
        Qb[i * NS:(i + 1) * NS, i] = Q[i]; Pb[i * NS:(i + 1) * NS, i] = Pl[i]
    Bas = np.hstack([Qb, Qb.conj()]); Pi = Bas @ np.hstack([Pb, Pb.conj()]).conj().T
    E = (np.eye(N * NS) - Pi) @ Jn @ Qb
    out["node_basis"]["invariance_defect_rel"] = float(np.linalg.norm(E) / np.linalg.norm(Jn @ Qb))
    out["node_basis"]["invariance_defect_rel_per_column_median"] = float(np.median(np.linalg.norm(E, axis=0) / np.linalg.norm(Jn @ Qb, axis=0)))
    Vl = V[:, :2 * N]; Qo, _ = np.linalg.qr(Bas); Vo, _ = np.linalg.qr(Vl); sv = np.linalg.svd(Qo.conj().T @ Vo, compute_uv=False)
    out["node_basis"]["principal_angles_deg_vs_network"] = dict(max=float(np.degrees(np.arccos(np.clip(sv.min(), -1, 1)))), median=float(np.degrees(np.median(np.arccos(np.clip(sv, -1, 1))))))
    # 4. local off-Hopf coefficients at xbar_i
    h11 = np.zeros((N, NS)); h20 = np.zeros((N, NS), complex); c1 = np.zeros(N, complex); s11 = np.zeros(N); g20 = np.zeros(N, complex)
    for i in range(N):
        B_ = lambda u_, v_: acc["B"](Xb[i], float(ubar[i]), u_, v_); C_ = lambda u_, v_, w_: acc["C3"](Xb[i], float(ubar[i]), u_, v_, w_); J = Jl[i]; q = Q[i]; I_ = np.eye(NS)
        h11c = np.linalg.solve(2 * lam[i].real * I_ - J, B_(q, q.conj())); h11[i] = h11c.real; h20[i] = np.linalg.solve(2 * lam[i] * I_ - J, B_(q, q))
        c1[i] = 0.5 * np.vdot(Pl[i], C_(q, q, q.conj()) + 2 * B_(q, h11[i]) + B_(q.conj(), h20[i]))
        rcf = nf.rate_coefficients(nodes.NMM1, Xb[i], dict(q=q, h11=h11[i], h20=h20[i]))["P2"]; s11[i] = float(np.real(rcf["s11"])); g20[i] = rcf["g20"]
    out["local_coefficients"] = dict(c1_real=[float(c1.real.min()), float(c1.real.max())], c1_imag=[float(c1.imag.min()), float(c1.imag.max())], c1_hopf_frozen=[float(np.real(hc["c1"])), float(np.imag(hc["c1"]))],
                                     h11_rel_diff_vs_hopf_median=float(np.median(np.linalg.norm(h11 - np.real(hc["h11"])[None, :], axis=1) / np.linalg.norm(np.real(hc["h11"])))),
                                     h20_rel_diff_vs_hopf_median=float(np.median(np.linalg.norm(h20 - hc["h20"][None, :], axis=1) / np.linalg.norm(hc["h20"]))),
                                     predicted_isolated_radius=[float(np.sqrt(-lam.real.min() / c1.real.min())) if c1.real.max() < 0 else None, float(np.sqrt(lam.real.max() / -c1.real.max())) if c1.real.max() < 0 else None])
    # 4b. local chart invariance at each node's effective input (an isolated node at ubar_i has equilibrium xbar_i): the off-Hopf chart leaves an
    #     O(eps^3) defect (no cubic chart terms), the Hopf-frozen chart an O(eps^2) defect
    loc = {}
    for i in range(N):
        Fi = lambda x, i=i: acc["rhs"](x, float(ubar[i])); res_i = {}
        for name, a11, a20, cc in (("off_hopf", h11[i], h20[i], c1[i]), ("hopf_frozen", np.real(hc["h11"]), hc["h20"], complex(hc["c1"]))):
            d = []
            for eps in (1e-2, 1e-1, 1.0):
                zz = eps * np.exp(0.7j); ph = Xb[i] + 2 * np.real(Q[i] * zz) + a11 * abs(zz) ** 2 + np.real(a20 * zz ** 2); g = lam[i] * zz + cc * abs(zz) ** 2 * zz
                d.append(float(np.max(np.abs(Fi(ph) - (2 * np.real(Q[i] * g) + 2 * a11 * np.real(np.conj(zz) * g) + 2 * np.real(a20 * zz * g))))))
            res_i[name] = d
        loc[i] = res_i
    rat = lambda nm: np.array([[loc[i][nm][k + 1] / loc[i][nm][k] for k in range(2)] for i in range(N)])
    out["local_chart_invariance"] = dict(off_hopf_ratio_per_decade=[float(rat("off_hopf").min()), float(rat("off_hopf").max())], hopf_frozen_ratio_per_decade=[float(rat("hopf_frozen").min()), float(rat("hopf_frozen").max())],
                                         defect_at_eps1_off_hopf_median=float(np.median([loc[i]["off_hopf"][2] for i in range(N)])), defect_at_eps1_hopf_frozen_median=float(np.median([loc[i]["hopf_frozen"][2] for i in range(N)])),
                                         note="ratio ~1000 per decade = O(eps^3); ~100 = O(eps^2); the eps = 0.01 step can sit at the rounding floor")
    # 5. term sizes in the receiver drift at the native amplitude (|z| from the T13 initial draws)
    z0 = ics[1401][1]; amp = np.abs(z0)
    rate_lin = 2 * np.abs(g1) * amp; rate_quad = np.abs(s11) * amp ** 2 + np.abs(g20) * amp ** 2
    out["term_sizes_at_native_amplitude"] = dict(z_abs_median=float(np.median(amp)), lam_z=float(np.median(np.abs(lam) * amp)), Re_lam_z=float(np.median(lam.real * amp)), cubic=float(np.median(np.abs(c1) * amp ** 3)),
                                                 linear_coupling=float(np.median(np.abs(K) @ amp)), conj_coupling=float(np.median(np.abs(Kt) @ amp)),
                                                 quadratic_transmission=float(np.median(np.abs(pb) * G * (W @ rate_quad))), rate_quad_over_lin_median=float(np.median(rate_quad / rate_lin)),
                                                 constant_residual_isolated=float(np.median(np.abs(ch["p"] @ b) * np.abs(G * (W @ (rstar - m))))))
    # 6. transformed-field defects along z = eps u
    rng = np.random.default_rng(15); u = np.exp(1j * rng.uniform(0, 2 * np.pi, N)); rows = dict(A=[], B=[], C=[])
    C1 = t14.coefficients(S, ch)
    def phiA(z):
        return ch["x_star"] + 2 * np.real(ch["q"] * z[:, None]) + np.real(hc["h11"])[None, :] * (np.abs(z) ** 2)[:, None] + np.real(hc["h20"][None, :] * (z ** 2)[:, None])
    def dphiA(z, v):
        return 2 * np.real(ch["q"] * v[:, None]) + 2 * np.real(hc["h11"])[None, :] * np.real(np.conj(z) * v)[:, None] + 2 * np.real(hc["h20"][None, :] * (z * v)[:, None])
    def gA(z):
        return C1["lam"] * z + C1["c1"] * np.abs(z) ** 2 * z + C1["pb"] * G * (W @ (C1["rstar"] + 2 * np.real(C1["g1"] * z) - m))
    def phiB(z):
        return Xb + 2 * np.real(Q * z[:, None]) + h11 * (np.abs(z) ** 2)[:, None] + np.real(h20 * (z ** 2)[:, None])
    def dphiB(z, v):
        return 2 * np.real(Q * v[:, None]) + 2 * h11 * np.real(np.conj(z) * v)[:, None] + 2 * np.real(h20 * (z * v)[:, None])
    def gB(z):
        quad = s11 * np.abs(z) ** 2 + np.real(g20 * z ** 2)
        return lam * z + c1 * np.abs(z) ** 2 * z + K @ z + Kt @ np.conj(z) + pb * G * (W @ quad)
    Lv = V[:, :2 * N]; posi = np.flatnonzero(ev[:2 * N].imag > 0); Vp = V[:, posi]; Lp = ev[posi]
    def phiC(zeta):
        return (xbar + 2 * np.real(Vp @ zeta)).reshape(N, NS)
    for eps in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        z = eps * u
        DA = F_net(phiA(z), p, G, m, W) - dphiA(z, gA(z)); DB = F_net(phiB(z), p, G, m, W) - dphiB(z, gB(z))
        zc = eps * u; DC = F_net(phiC(zc), p, G, m, W).ravel() - 2 * np.real(Vp @ (Lp * zc))
        for k, D in (("A", DA), ("B", DB), ("C", DC.reshape(N, NS))):
            crit = np.array([np.vdot((ch["p"] if k == "A" else Pl)[i], D[i]) for i in range(N)])
            rows[k].append(dict(eps=eps, max_abs=float(np.max(np.abs(D))), critical_projection_max=float(np.max(np.abs(crit)))))
    for k in rows:
        r = rows[k]; rows[k] = dict(rows=r, ratio_per_decade=[r[i + 1]["max_abs"] / r[i]["max_abs"] if r[i]["max_abs"] > 0 else None for i in range(len(r) - 1)])
    out["transformed_field_defect"] = dict(rows, note="A: SL1 as implemented; B: node basis at the coupled equilibrium (off-Hopf local chart, projected linear and quadratic coupling, local cubic); C: linear network-eigenvector chart (82 leading pairs) at xbar. Ratio 10 per decade = O(eps) defect, 100 = O(eps^2), 1000 = O(eps^3). Native amplitude |z| ~ 170.")
    out["wall_s"] = time.time() - t0; os.makedirs(OUT, exist_ok=True)
    np.savez(os.path.join(OUT, "coefficients_t15.npz"), xbar=xbar, ubar=ubar, lam=lam, q=Q, p=Pl, pb=pb, g1=g1, h11=h11, h20=h20, c1=c1, s11=s11, g20=g20, K=K, Kt=Kt, net_eigs=ev)
    with open(os.path.join(OUT, "diagnostics.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
