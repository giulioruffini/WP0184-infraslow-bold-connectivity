"""TN0486 R1 Stage 2 (T03/T04; A1/A2): actual coupled equilibria, spectra, brackets, transfers and band power.

Specification "Stage 2" of R1_specification_draft.md (release 37d2cc7). Pinned predecessors: the immutable Stage-1
outputs (ee39fa6), Kaiti's Stage-1 results audit/review (8c7666b, de0934e) and the v2 acceptance. Repairs of Kaiti's
Stage-2 implementation review (7d8c387) are applied here. NOT launched by this file; `launch` requires Kaiti's recorded
Stage-2 acceptance and her pinned entry point. No trajectory is integrated here.

Frozen conventions
  Grid        six roots I_mu x beta/beta_H in {0, 0.5} x ell in {0, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 0.9}, G = ell / h0(I_mu),
              h0 = a^T (-J)^{-1} b (k cancels); alpha in {0, 1} for ell > 0, one shared case at ell = 0. 180 equilibria.
  m_mu        mu < 0: the isolated equilibrium rate; mu = +1, +4: the T05 complete-cycle mean (qualified); mu = +2: the
              post hoc complete-cycle mean of Kaiti's audit (provenance posthoc_complete_cycle_settling) beside the retained
              T05 flag native_qualified = False and its four missing probes. alpha = 0 equilibria do not depend on m.
  Inputs      p_i = I_mu + beta rho_i + (1 - alpha) G m k_i; effective input u_i = p_i + G sum_j W_ij (r_j - m);
              I_init,i = I_mu + beta rho_i. Domain: u_i in [I_H - 80, I_H + 80].
  Continuation natural-parameter continuation in G from the G = 0 equilibrium (per-node isolated equilibria at I_init),
              sub-steps sized from the linearized branch tangent so that no u_i moves more than 1 input unit (observed
              moves are checked); Newton corrector from the previous equilibrium, stopped at the release residual.
              Primary budget: 64 Jacobian solves per branch, every Newton iteration and rejected attempt counted; sub-steps
              counted separately. Exhaustion, Newton failure or leaving the domain ends the branch (later targets
              unassessed); a budget end is an accounting outcome, not a physical limit. Nonfinite algebra raises.
  Validity    equilibrium residual |F_i| <= 1e-10 x (sum of absolute equation terms; derivative rows a_s max(|u_s|, 1 mV));
              eigenpairs ||J v - lam v|| <= 1e-10 (||J||_inf + |lam|) ||v||; homogeneous rows also need the graph-mode
              spectrum within 1e-6. Only valid rows enter brackets and selection; invalid evaluations are unassessed.
  Spectrum    lam_net = k eig(J_net) at the actual equilibrium (dense). Mode groups: low-imaginary-frequency
              (|Im lam|/2pi < 1 Hz, which includes rapidly decaying real modes) and gamma (30-50 Hz); counts of all
              qualifying eigenvalues/pairs are kept apart from the ten displayed representatives.
  Brackets    subcritical branches: first valid unstable grid point after a valid stable one; at most 12 bisection
              evaluations from the stable end (each with its own 64-solve ceiling, all solves recorded), stop at relative
              width 1e-3; every evaluation saves the leading eigenvalue, its frequency and decay, the leading gamma pair and
              the ambiguity flags. Continuation or validity failure inside the bracket is recorded, not narrowed on.
  Transfers   on stable equilibria with d = -max Re lam_net >= max(0.1, 0.1 |mu|) (stable rows below the margin are labeled
              not_computed_below_candidate_margin): T_X = (I + D)(I - G W H)^{-1} against C (i Om - J_net)^{-1} L + D_xi at
              0, 0.01, 0.03, 0.1, 40 Hz (normalized and absolute discrepancies); C derived by finite differences.
  Components  with U = (I - G W H)^{-1}: direct I, local M H U, incoming G W H U; their sum is T_X. The integrated 3 x 3
              cross-spectral blocks are archived (ISO band) for the drive and for BOLD, with the closure identity tested.
  Power       unit independent two-sided input spectra; positive-half integrals and real band powers over 0.01-0.1 Hz and
              30-50 Hz; Gauss-Legendre 16/32/64 nodes per panel; panels split at poles narrower than the band width
              (frequencies closer than half the smaller half-width are merged) and at +-3 half-widths of poles narrower
              than 0.1 Hz; at most 400 panels. Acceptance between 32 and 64 nodes for every quantity, connected and
              disconnected: relative diagonal power change <= 1e-3 and absolute FC change <= 1e-3; ISO and gamma validity
              are kept separate. BOLD: |H_hemo|^2 |H_aa|^2 S / mu_X^2 with the equilibrium drive mean, for the connected
              system and the matched disconnected comparator alike.
  Comparator  disconnected system at the same local Jacobians and effective inputs: T_X^disc = I + D, T_r^disc = H. Its
              stability (every local Jacobian) is decided first; stationary disconnected power, FC and ratios are
              unassessed where it is unstable. Frequency-response diagnostics keep their algebraic scope.
  Schur       projected-input responses through the invariant subspaces of the two mode groups (complex Schur, sorted),
              with the invariance residual and the spectral separation recorded; not an additive attribution.
  Selection   per alpha, from mu = -4: valid algebra, connected margin, converged ISO quantities, stable disconnected
              comparator, largest admissible G, beta = 0 before 0.5 on a tie; otherwise the zero-coupling diagnostic.
"""
import csv, hashlib, json, os, time
import numpy as np
from scipy.linalg import schur
import nodes, normal_form as nf, network_fields as nfd, noise_compare as nc, hemodynamics as hd
import r1_core as rc, r1_queue as rq, r1_store as rs

OUT = os.path.join(rc.OUT, "stage2")
STAGE_CAP_S = 3600.0
DOMAIN_HALF_WIDTH = 80.0
STEP_INPUT_UNITS = 1.0
STEP_SAFETY = 1.2                          # sub-steps are sized from the linearized tangent with this margin
SOLVE_BUDGET = 64
NEWTON_MAX = 8
NEWTON_TOL = 1e-13
RESID_REL = 1e-10
EIG_RESID_REL = 1e-10
GRAPH_MODE_REL = 1e-6                      # two eigensolvers compared (dense vs graph-mode blocks), scaled by max |lam|
BUDGET_UNIT = "solves"                     # accepted: every Newton solve counts; sub-steps are recorded separately
TRANSFER_REL = 1e-9
DRIVE_GRAD_REL = 1e-7
TRANSFER_FREQS = (0.0, 0.01, 0.03, 0.1, 40.0)
ISO_BAND = (0.01, 0.1)
GAMMA_BAND = (30.0, 50.0)
QUAD_NODES = (16, 32, 64)
QUAD = dict(power_rel=1e-3, fc_abs=1e-3)
BISECT_MAX = 12
BISECT_REL_WIDTH = 1e-3
N_MODES = 10
SLOW_HZ = 1.0
COND_MAX = 1e10
MIN_MARGIN_FLOOR = 0.1
HOMOG_TOL = 1e-9
NEAR_DC_ELL_MAX = 0.03                     # the homogeneous small-coupling scope of the G h0 (W + W^T) benchmark
NARROW_HZ = 0.1
MAX_PANELS = 400
MAX_ATLASES = 180
MANIFEST_REL = 1e-12                       # independently recomputed floating-point manifest fields
COMPONENTS = ("direct", "local", "incoming")
PAIRS = tuple((a, b) for i, a in enumerate(COMPONENTS) for b in COMPONENTS[i:])
PRED = dict(t05="notes/2026-10-17_klaus_R1/stage1/T05_local_validity.json",
            launch="notes/2026-10-17_klaus_R1/stage1/stage1_launch_record.json",
            manifest="notes/2026-10-17_klaus_R1/stage1/stage1_manifest.json",
            ledger="notes/2026-10-17_klaus_R1/R1_processing_ledger.json",
            receipt="notes/2026-10-17_klaus_R1/stage1_wrapper_receipt.json",
            acceptance="notes/2026-10-17_kaiti_campaign_review/R1_stage1_acceptance_v2.json",
            review="notes/2026-10-17_kaiti_campaign_review/R1_stage1_results_review.md",
            audit="notes/2026-10-17_kaiti_campaign_review/R1_stage1_results_audit.json",
            audit_py="notes/2026-10-17_kaiti_campaign_review/R1_stage1_results_audit.py",
            s2_review="notes/2026-10-17_kaiti_campaign_review/R1_stage2_implementation_review.md",
            s2_witnesses="notes/2026-10-17_kaiti_campaign_review/R1_stage2_review_witnesses.json")
M_ACCEPTED = {-4.0: 0.47057436051246876, 4.0: 0.532879117091436, 2.0: 0.5146741808484323}   # Kaiti, 2026-10-18 12:31 CEST
PLUS2_TAG = "posthoc_complete_cycle_settling"
TICK = None                                # launch installs its cap check here; called between operations


def tick(where):
    if TICK is not None:
        TICK(where)


# ------------------------------------------------------------------ predecessors and setup -------
def predecessor_pins():
    return {k: rc.sha(os.path.join(rc.ROOT, p)) for k, p in PRED.items()}


def compensation(t05, audit):
    """m_mu with provenance from the pinned Stage-1 decision and Kaiti's audit; the +2 exception is explicit."""
    tab = t05["decision"]["table"]; post = audit["posthoc_complete_cycle_decision"]["table"]
    missing = sorted(r["id"] for r in t05["results"] if r.get("status") == "unavailable")
    out = {}
    for mu in rc.MU:
        row = tab[str(mu)]
        if mu < 0:
            out[mu] = dict(m=float(row["equilibrium_rate"]), provenance="T05 isolated equilibrium rate",
                           t05_native_qualified=row["native_qualified"])
        elif row["native_qualified"] is True and row.get("compensation_mean") is not None:
            out[mu] = dict(m=float(row["compensation_mean"]), provenance="T05 complete-cycle mean (qualified)",
                           t05_native_qualified=True, n_periods=row["compensation_mean_check"]["n_periods"])
        elif mu == 2.0:
            prow = post[str(mu)]
            if row["native_qualified"] is not False or not prow["compensation_mean_check"]["agree"]:
                raise RuntimeError("the +2 exception does not match the pinned records")
            out[mu] = dict(m=float(prow["compensation_mean"]), provenance=PLUS2_TAG,
                           t05_native_qualified=False, t05_compensation_mean=row.get("compensation_mean"),
                           missing_probes=[i for i in missing if "mu+2" in i], n_periods=prow["compensation_mean_check"]["n_periods"],
                           authority="Kaiti R1_stage1_results_review.md (de0934e): Stage-2 algebra only")
        else:
            out[mu] = dict(m=None, provenance="unassessed: no settled Stage-1 cycle mean", t05_native_qualified=row["native_qualified"])
    for mu, v in M_ACCEPTED.items():
        if out[mu]["m"] is None or abs(out[mu]["m"] - v) > 1e-12:
            raise RuntimeError(f"compensation at mu={mu} differs from the accepted value")
    return out


def setup():
    t05 = json.load(open(os.path.join(rc.ROOT, PRED["t05"])))
    audit = json.load(open(os.path.join(rc.ROOT, PRED["audit"])))
    hc = rc.hopf_coefficients(); lad = rc.ladder(); net = rc.network()
    pts, comp = {}, compensation(t05, audit)
    for mu in rc.MU:
        I = lad[mu]; lp = rc.local_point(I, hc["x_H"])
        if mu < 0 and abs(lp["r"] - comp[mu]["m"]) > 1e-12:
            raise RuntimeError("isolated equilibrium rate differs from the T05 record")
        pts[mu] = dict(I=I, x=lp["x"], lam=lp["lam"], rest=lp["rest"], r=lp["r"], a=lp["a"], h0=lp["h0"], J0=lp["J0"],
                       beta_H=rc.beta_H(I, net["rho"]), m=comp[mu]["m"], m_provenance=comp[mu])
    tested = np.array([lad[m] for m in rc.MU])
    return dict(hc=hc, pts=pts, net=net, tested_inputs=tested, span=(float(tested.min()), float(tested.max())),
                selected=dict(positive=t05["decision"]["selected_positive"], negative=t05["decision"]["selected_negative"]),
                predecessors=predecessor_pins())


def case_id(mu, alpha, bov, ell):
    a = "shared" if ell == 0 else str(alpha)
    return f"s2_mu{mu:+g}_a{a}_b{bov:g}_ell{ell:g}"


def manifest(S):
    """The 180 equilibrium cases with every G recorded numerically before any continuation."""
    cases = []
    for mu in rc.MU:
        P = S["pts"][mu]
        for bov in rq.BETAS:
            for ell in rq.ELL_S2:
                for alpha in ((None,) if ell == 0 else rq.ALPHAS):
                    cases.append(dict(stage=2, mu=mu, alpha=alpha, beta_over_H=bov, ell=ell, G=float(ell / P["h0"]), h0=P["h0"],
                                      I=P["I"], beta=float(bov * P["beta_H"]), beta_H=P["beta_H"], m=P["m"],
                                      m_provenance=P["m_provenance"]["provenance"], t05_native_qualified=P["m_provenance"]["t05_native_qualified"],
                                      parent_positive=S["selected"]["positive"], parent_negative=S["selected"]["negative"],
                                      id=case_id(mu, alpha, bov, ell)))
    if len({c["id"] for c in cases}) != len(cases) or len(cases) != rq.stage2_counts()["equilibria"]:
        raise RuntimeError("Stage-2 manifest is not the declared 180 distinct cases")
    return cases


def manifest_mismatches(accepted, cases):
    """Complete ordered binding: same length and order, no duplicates, every field equal (floats within MANIFEST_REL)."""
    bad = []
    if len(accepted) != len(cases):
        bad.append(f"count {len(accepted)} != {len(cases)}")
    if len({c["id"] for c in accepted}) != len(accepted):
        bad.append("duplicate ids in the accepted manifest")
    for i, (a, c) in enumerate(zip(accepted, cases)):
        if set(a) != set(c):
            bad.append(f"{c['id']}: fields {sorted(set(a) ^ set(c))}"); continue
        for k in c:
            va, vc = a[k], c[k]
            if isinstance(vc, float) or isinstance(va, float):
                if va is None or vc is None or not np.isfinite(va) or abs(va - vc) > MANIFEST_REL * max(1.0, abs(vc)):
                    bad.append(f"{c['id']}: {k} {va} != {vc}")
            elif va != vc:
                bad.append(f"{c['id']}: {k} {va!r} != {vc!r}")
    return bad


# ------------------------------------------------------------------ coupled equilibrium ---------
def branch_inputs(S, mu, alpha, bov, G):
    P = S["pts"][mu]; net = S["net"]
    return rc.inputs(P["I"], 0 if alpha is None else alpha, bov, G, P["m"] if P["m"] is not None else 0.0, net)


def make_cnet(S, mu, alpha, bov, G):
    P = S["pts"][mu]; net = S["net"]
    inp = branch_inputs(S, mu, alpha, bov, G)
    m = P["m"] if P["m"] is not None else 0.0
    return nfd.make_network("NMM1", net["W"], G, np.full(net["N"], m), inp["p"]), inp


def effective_input(cnet, x):
    X = x.reshape(cnet["N"], rc.N_STATE)
    return cnet["par"] + nfd.coupling_input(cnet, X), nfd.sender(cnet, X)


def term_scales(cnet, x):
    """Sum of absolute equation terms per state component (unaccelerated field, per second)."""
    X = x.reshape(cnet["N"], rc.N_STATE); N = cnet["N"]
    u, du = X[:, 0::2], X[:, 1::2]
    vP2, vPV = u[:, 0] + u[:, 1] + u[:, 2], u[:, 3] + u[:, 4]
    sP2, sPV = nodes.sigmoid(vP2, nodes.V0_P2), nodes.sigmoid(vPV, nodes.V0_PV)
    cin = nfd.coupling_input(cnet, X)
    phi = np.stack([sP2, sPV, cnet["par"], sP2, sPV], 1) * nodes.NMM1_C
    sc = np.zeros((N, rc.N_STATE))
    sc[:, 0::2] = nodes.NMM1_a * np.maximum(np.abs(u), 1.0)
    sc[:, 1::2] = np.abs(nodes.NMM1_a * nodes.NMM1_A * phi) + np.abs(2.0 * nodes.NMM1_a * du) + np.abs(nodes.NMM1_a ** 2 * u)
    sc[:, 5] += np.abs(cnet["port_gain"] * cin)
    return sc.ravel()


def scaled_residual(cnet, x):
    F = nfd.rhs(cnet, x)
    if not np.all(np.isfinite(F)):
        raise FloatingPointError("nonfinite coupled field")
    return float(np.max(np.abs(F) / term_scales(cnet, x))), F


def budget_left(counter):
    used = counter["solves"] if counter.get("unit", BUDGET_UNIT) == "solves" else counter["substeps"]
    return used < counter["budget"]


def newton(cnet, x0, counter, max_it=None):
    """Newton with the analytic coupled Jacobian; every linear solve is counted in counter['solves']. Converged when the
    scaled equilibrium residual is at or below RESID_REL (the release criterion) or the update is at roundoff. The
    iteration limit is resolved at call time (NEWTON_MAX unless given); the executed count is recorded."""
    max_it = NEWTON_MAX if max_it is None else max_it
    x = np.array(x0, float).copy(); it = 0
    counter["newton_calls"] = counter.get("newton_calls", 0) + 1
    for it in range(max_it):
        if counter.get("unit", BUDGET_UNIT) == "solves" and not budget_left(counter):
            counter["last_newton_iterations"] = it
            return x, "budget_exhausted", it
        F = nfd.rhs(cnet, x); J = nfd.jac(cnet, x)
        if not (np.all(np.isfinite(F)) and np.all(np.isfinite(J))):
            raise FloatingPointError("nonfinite field or Jacobian in Newton")
        dx = np.linalg.solve(J, -F); counter["solves"] += 1
        if not np.all(np.isfinite(dx)):
            raise FloatingPointError("nonfinite Newton update")
        x = x + dx
        res, _ = scaled_residual(cnet, x)
        if res <= RESID_REL or np.max(np.abs(dx)) <= NEWTON_TOL * (1.0 + np.max(np.abs(x))):
            counter["last_newton_iterations"] = it + 1; counter["max_newton_iterations"] = max(counter.get("max_newton_iterations", 0), it + 1)
            return x, ("ok" if res <= RESID_REL else "residual_too_large"), it + 1
    counter["last_newton_iterations"] = max_it; counter["max_newton_iterations"] = max(counter.get("max_newton_iterations", 0), max_it)
    return x, "newton_not_converged", max_it


def in_domain(u):
    return bool(np.all(u >= rc.I_H - DOMAIN_HALF_WIDTH) and np.all(u <= rc.I_H + DOMAIN_HALF_WIDTH))


def zero_coupling_equilibrium(S, mu, bov):
    """Per-node isolated equilibria at I_init,i = I_mu + beta rho_i (continued from the isolated root)."""
    P = S["pts"][mu]; inp = branch_inputs(S, mu, 1, bov, 0.0)
    X = np.array([nf.equilibrium(nodes.NMM1, inp["I_init"][i], P["x"]) for i in range(S["net"]["N"])])
    return X.ravel()


def branch_tangent(cnet, x, alpha):
    """du/dG along the equilibrium branch, linearized at the current equilibrium: (I - G W H0)^{-1} [W (r - m) +
    (1 - alpha) m k], with H0 the diagonal of the local static gains a_i (-J_i)^{-1} b at the actual states."""
    Jl, A, r = rc.port_matrices(cnet, x); N = cnet["N"]; W = cnet["W"]
    b = np.zeros(rc.N_STATE); b[rc.PORT] = rc.K * rc.B_GAIN
    h0 = np.array([A[i] @ np.linalg.solve(-Jl[i], b) for i in range(N)])
    rhs = W @ (r - cnet["m"]) + (0.0 if alpha == 1 else float(cnet["m"][0])) * W.sum(1)
    return np.linalg.solve(np.eye(N) - cnet["G"] * W * h0[None, :], rhs)


def continue_branch(S, mu, alpha, bov, ells, x_start=None, G_start=0.0, budget=SOLVE_BUDGET, budget_unit=BUDGET_UNIT):
    """Continue the coupled equilibrium through the increasing G targets of `ells` (ell > 0). Returns the per-target
    outcomes and the counter (solves incl. rejected attempts, substeps, halvings, Newton iteration statistics)."""
    P = S["pts"][mu]; counter = dict(solves=0, budget=budget, unit=budget_unit, substeps=0, halvings=0, max_move=0.0)
    x = zero_coupling_equilibrium(S, mu, bov) if x_start is None else np.array(x_start, float).copy()
    G = float(G_start); cnet, _ = make_cnet(S, mu, alpha, bov, G)
    u, r = effective_input(cnet, x); out = []; failed = None
    for ell in ells:
        Gt = float(ell / P["h0"])
        if failed is not None:
            out.append(dict(ell=ell, G=Gt, status="unassessed", reason=f"branch ended: {failed}")); continue
        while G < Gt - 1e-15 * max(1.0, Gt):
            if not budget_left(counter):
                failed = "budget_exhausted"; break
            dG = Gt - G
            pred = dG * branch_tangent(cnet, x, alpha)
            if not np.all(np.isfinite(pred)):
                failed = "tangent_singular"; break
            nsub = max(1, int(np.ceil(STEP_SAFETY * np.max(np.abs(pred)) / STEP_INPUT_UNITS)))
            step = dG / nsub
            while True:
                cn, _ = make_cnet(S, mu, alpha, bov, G + step)
                xn, st, _ = newton(cn, x, counter)
                if st != "ok":
                    failed = st; break
                un, rn = effective_input(cn, xn)
                move = float(np.max(np.abs(un - u)))
                if move > STEP_INPUT_UNITS * (1 + 1e-9):
                    counter["halvings"] += 1; step *= 0.5
                    if not budget_left(counter):
                        failed = "budget_exhausted"; break
                    continue
                counter["substeps"] += 1; counter["max_move"] = max(counter["max_move"], move)
                x, u, r, G, cnet = xn, un, rn, G + step, cn
                if not in_domain(u):
                    failed = "out_of_domain"
                break
            if failed is not None:
                break
        if failed is not None:
            out.append(dict(ell=ell, G=Gt, status=failed, G_reached=G, u_min=float(u.min()), u_max=float(u.max()),
                            solves=counter["solves"], substeps=counter["substeps"]))
            continue
        res, F = scaled_residual(cnet, x)
        out.append(dict(ell=ell, G=Gt, status="ok", x=x.copy(), u=u.copy(), r=r.copy(), p=cnet["par"].copy(), residual=res,
                        solves=counter["solves"], substeps=counter["substeps"]))
    return out, counter


# ------------------------------------------------------------------ spectrum ---------------------
def spectrum(cnet, x):
    """Accelerated coupled spectrum with right eigenvectors and the eigenpair residual check. Nonfinite raises."""
    J = rc.K * nfd.jac(cnet, x)
    if not np.all(np.isfinite(J)):
        raise FloatingPointError("nonfinite coupled Jacobian")
    w, V = np.linalg.eig(J)
    if not (np.all(np.isfinite(w)) and np.all(np.isfinite(V))):
        raise FloatingPointError("nonfinite eigendecomposition")
    Jn = float(np.max(np.sum(np.abs(J), 1)))
    res = np.linalg.norm(J @ V - V * w, axis=0) / ((Jn + np.abs(w)) * np.linalg.norm(V, axis=0))
    return dict(J=J, lam=w, V=V, eig_residual=float(np.max(res)), J_inf=Jn)


def is_low_imag(w):
    return abs(w.imag) / (2 * np.pi) < SLOW_HZ


def is_gamma(w):
    return GAMMA_BAND[0] <= abs(w.imag) / (2 * np.pi) <= GAMMA_BAND[1]


def leading_modes(lam, n=N_MODES):
    """Leading eigenvalues, group counts (all qualifying eigenvalues or conjugate pairs) and the displayed representatives."""
    order = np.argsort(-lam.real)
    lead = lam[order[:n]]
    scale = max(1.0, float(np.max(np.abs(lam))))
    upper = lam[lam.imag >= -1e-9 * scale]                 # one member of each conjugate pair plus the real eigenvalues
    up_order = np.argsort(-upper.real)
    flags = dict(leading_is_real=bool(abs(lam[order[0]].imag) <= 1e-9 * scale),
                 degenerate_leading_real_parts=bool(upper.size > 1 and upper[up_order[0]].real - upper[up_order[1]].real <= 1e-6 * scale),
                 near_degenerate_count=int(np.sum(upper[up_order[0]].real - upper.real <= 1e-6 * scale)))
    low_all = [i for i in order if is_low_imag(lam[i])]
    gamma_all = [i for i in order if is_gamma(lam[i]) and lam[i].imag > 0]
    gl = lam[gamma_all[0]] if gamma_all else None
    return dict(leading=lead, leading_idx=order[:n], low_imag_idx=np.array(low_all[:n], int), gamma_idx=np.array(gamma_all[:n], int),
                n_low_imag_total=len(low_all), n_gamma_pairs_total=len(gamma_all), displayed=n, flags=flags,
                max_re=float(lam[order[0]].real), damping=float(-lam[order[0]].real),
                leading_eigenvalue=[float(lam[order[0]].real), float(lam[order[0]].imag)],
                leading_freq_hz=float(abs(lam[order[0]].imag) / (2 * np.pi)),
                leading_gamma=[float(gl.real), float(gl.imag)] if gl is not None else None,
                leading_gamma_freq_hz=float(gl.imag / (2 * np.pi)) if gl is not None else None,
                low_imag_decay_range=[float(-lam[low_all[0]].real), float(-lam[low_all[-1]].real)] if low_all else None)


def homogeneous(S, mu, x):
    X = x.reshape(-1, rc.N_STATE)
    return bool(np.max(np.abs(X - S["pts"][mu]["x"])) <= HOMOG_TOL * (1 + np.max(np.abs(S["pts"][mu]["x"]))))


def graph_mode_spectrum(S, mu, G):
    """Union of the 82 block spectra J + G w_m k b a^T at the homogeneous equilibrium x* (accelerated)."""
    P = S["pts"][mu]; net = S["net"]
    w, _ = np.linalg.eigh(net["W"])
    J = rc.K * P["J0"]; b = np.zeros(rc.N_STATE); b[rc.PORT] = rc.K * rc.B_GAIN
    lam = np.concatenate([np.linalg.eigvals(J + G * wm * np.outer(b, P["a"])) for wm in w])
    return lam, w


def spectrum_distance(l1, l2):
    """Max matched distance between two spectra (sorted by real part then imaginary part), scaled by max |lam|."""
    k1 = np.lexsort((np.round(l1.imag, 9), np.round(l1.real, 9))); k2 = np.lexsort((np.round(l2.imag, 9), np.round(l2.real, 9)))
    return float(np.max(np.abs(l1[k1] - l2[k2]))) / max(1.0, float(np.max(np.abs(l1))))


def row_valid(row):
    """Valid algebra: converged equilibrium, residual and eigenpair criteria met, and the graph-mode check where applicable."""
    return bool(row.get("status") == "ok" and row.get("residual_ok") and (row.get("graph_mode_ok", True) if row.get("homogeneous") else True))


# ------------------------------------------------------------------ transfers and power ----------
def port_data(cnet, x):
    Jl, A, r = rc.port_matrices(cnet, x)
    u = cnet["par"] + nfd.coupling_input(cnet, x.reshape(cnet["N"], rc.N_STATE))
    muX = rc.M_LOCAL * r + u
    return dict(Jl=Jl, A=A, r=r, u=u, muX=muX, W=cnet["W"], G=cnet["G"], m=cnet["m"], p=cnet["par"].copy())


def local_h(pd, f_hz):
    Om = 2 * np.pi * f_hz; b = np.zeros(rc.N_STATE); b[rc.PORT] = rc.K * rc.B_GAIN
    return np.array([pd["A"][i] @ np.linalg.solve(1j * Om * np.eye(rc.N_STATE) - pd["Jl"][i], b) for i in range(pd["A"].shape[0])])


def transfers(pd, f_hz):
    """T_X (drive), T_r (rate), the three drive components (direct, local, incoming), the disconnected comparators and h."""
    N = pd["A"].shape[0]; h = local_h(pd, f_hz); Hm = np.diag(h); D = rc.M_LOCAL * Hm
    U = np.linalg.inv(np.eye(N) - pd["G"] * pd["W"] @ Hm)
    HU = Hm @ U
    comp = dict(direct=np.eye(N, dtype=complex), local=rc.M_LOCAL * HU, incoming=pd["G"] * pd["W"] @ HU)
    TX = comp["direct"] + comp["local"] + comp["incoming"]
    return dict(TX=TX, Tr=HU, comp=comp, TX_disc=np.eye(N) + D, Tr_disc=Hm, h=h)


def drive_gradient(pd):
    """Analytic C_i = 270 a_i e_i + G sum_j W_ij a_j."""
    N, n = pd["A"].shape[0], rc.N_STATE
    C = np.zeros((N, N * n))
    for i in range(N):
        for j in range(N):
            C[i, j * n:(j + 1) * n] += (rc.M_LOCAL * (i == j) + pd["G"] * pd["W"][i, j]) * pd["A"][j]
    return C


def drive_from_states(pd, X):
    r = nfd.sender(dict(name="NMM1"), X)
    return rc.M_LOCAL * r + pd["p"] + pd["G"] * (pd["W"] @ (r - pd["m"]))


def drive_gradient_fd(pd, x, eps=1e-6):
    N, n = pd["A"].shape[0], rc.N_STATE
    X = x.reshape(N, n); C = np.zeros((N, N * n))
    for j in range(N):
        for s in (0, 2, 4):                     # the rate depends on v_P2 = u_1 + u_2 + u_3 only
            Xp, Xm = X.copy(), X.copy(); Xp[j, s] += eps; Xm[j, s] -= eps
            C[:, j * n + s] = (drive_from_states(pd, Xp) - drive_from_states(pd, Xm)) / (2 * eps)
    return C


def input_matrix(N):
    n = rc.N_STATE; L = np.zeros((N * n, N))
    for i in range(N):
        L[i * n + rc.PORT, i] = rc.K * rc.B_GAIN
    return L


def full_transfer(pd, spec, C, f_hz):
    N = pd["A"].shape[0]
    R = np.linalg.solve(2j * np.pi * f_hz * np.eye(N * rc.N_STATE) - spec["J"], input_matrix(N))
    return C @ R + np.eye(N), R


def transfer_check(pd, spec, C):
    """Normalized and absolute compact-versus-full discrepancies at the five declared frequencies."""
    norm, absd = {}, {}
    for f in TRANSFER_FREQS:
        Tc = transfers(pd, f)["TX"]; Tf, _ = full_transfer(pd, spec, C, f)
        absd[str(f)] = float(np.max(np.abs(Tc - Tf)))
        norm[str(f)] = absd[str(f)] / (1.0 + float(np.max(np.abs(Tf - np.eye(Tf.shape[0])))))
    return dict(normalized=norm, absolute=absd, passed=bool(max(norm.values()) <= TRANSFER_REL))


def panels(lam, band, merge_rel=0.5):
    """Panel edges of the band: every pole narrower than the band width (half-width |Re lam|/2pi), with poles closer than
    merge_rel times the smaller half-width merged to their mean, plus f +- 3 half-widths for poles narrower than NARROW_HZ.
    At most MAX_PANELS panels."""
    fa, fb = band; width = fb - fa
    f = np.abs(lam.imag) / (2 * np.pi); hw = np.abs(lam.real) / (2 * np.pi)
    sel = (f > fa) & (f < fb) & (hw < width) & (lam.imag > 0)
    pts = sorted(zip(f[sel], hw[sel]))
    merged = []
    for fp, h in pts:
        if merged and fp - merged[-1][0] < merge_rel * min(h, merged[-1][1]):
            merged[-1] = (0.5 * (fp + merged[-1][0]), max(h, merged[-1][1]))
        else:
            merged.append((fp, h))
    edges = {fa, fb}
    for fp, h in merged:
        edges.add(fp)
        if h < NARROW_HZ:
            for e in (fp - 3 * h, fp + 3 * h):
                if fa < e < fb:
                    edges.add(e)
    edges = sorted(edges)
    if len(edges) - 1 > MAX_PANELS:
        raise RuntimeError(f"{len(edges) - 1} quadrature panels exceed the declared maximum {MAX_PANELS}")
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def gl_nodes(pan, n):
    xs, ws = np.polynomial.legendre.leggauss(n); out = []
    for a, b in pan:
        out.append((0.5 * (b - a) * xs + 0.5 * (a + b), 0.5 * (b - a) * ws))
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def aa_response(f_hz):
    """Continuous second-order Butterworth reference |H|^2 of the 5-Hz observation filter."""
    return 1.0 / (1.0 + (np.asarray(f_hz) / nc.AA_CUTOFF_HZ) ** 4)


def aa_discrete_gain2(f_hz, dt):
    return nc.butter2_gain2(nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt), f_hz, dt)


def bold_gain2(f_hz):
    return float(np.abs(hd.transfer(f_hz)[0]) ** 2) * float(aa_response(f_hz))


def local_spectrum(pd):
    """Eigenvalues of the matched disconnected system: the accelerated local Jacobians at the actual equilibrium."""
    return np.concatenate([np.linalg.eigvals(pd["Jl"][i]) for i in range(pd["A"].shape[0])])


def pole_union(pd, lam):
    """Coupled poles and local disconnected poles together: one grid assesses both the connected and the comparator spectra."""
    return np.concatenate([np.asarray(lam), local_spectrum(pd)])


def atlas_panels(pd, lam):
    """The declared panel construction of both bands from the pole union; shared by integration, expectation and verification."""
    u = pole_union(pd, lam)
    return panels(u, ISO_BAND), panels(u, GAMMA_BAND)


def band_integrals(pd, band, pan, n, bold=False):
    """Positive-half integrals int_band S df of the unit-input spectra: drive, rate, the 3 x 3 drive component cross
    blocks (ISO band, when bold is requested), the disconnected diagonals (drive, rate, BOLD) and BOLD with the equilibrium
    drive mean normalization. Integrates panel by panel with a cap check before each panel. A disconnected integral is an
    algebraic quantity; its stationary meaning is decided by the caller from the disconnected stability."""
    N = pd["A"].shape[0]
    IX = np.zeros((N, N), complex); Ir = np.zeros((N, N), complex); IXd = np.zeros(N); Ird = np.zeros(N); IBd = np.zeros(N)
    IB = np.zeros((N, N), complex) if bold else None
    cx = {p: np.zeros((N, N), complex) for p in PAIRS} if bold else None
    cb = {p: np.zeros((N, N), complex) for p in PAIRS} if bold else None
    inv_mu = 1.0 / pd["muX"]; fs, ws = [], []
    for k, p in enumerate(pan):
        tick(f"band {band} n={n} panel {k + 1}/{len(pan)}")
        f, w = gl_nodes([p], n); fs.append(f); ws.append(w)
        for fk, wk in zip(f, w):
            T = transfers(pd, fk)
            SX = T["TX"] @ T["TX"].conj().T; Sr = T["Tr"] @ T["Tr"].conj().T
            IX += wk * SX; Ir += wk * Sr
            dd = np.abs(np.diag(T["TX_disc"])) ** 2
            IXd += wk * dd; Ird += wk * np.abs(T["h"]) ** 2
            if bold:
                g = bold_gain2(fk)
                IB += wk * g * (inv_mu[:, None] * SX * inv_mu[None, :]); IBd += wk * g * dd * inv_mu ** 2
                for a, b in PAIRS:
                    Sab = T["comp"][a] @ T["comp"][b].conj().T
                    cx[(a, b)] += wk * Sab; cb[(a, b)] += wk * g * (inv_mu[:, None] * Sab * inv_mu[None, :])
    return dict(drive=IX, rate=Ir, drive_disc=IXd, rate_disc=Ird, bold=IB, bold_disc=IBd if bold else None, comp_drive=cx, comp_bold=cb,
                f=np.concatenate(fs), w=np.concatenate(ws))


def component_closure(I_total, comp):
    """Sum of the component blocks (cross terms counted twice as real parts) against the total; relative Frobenius error."""
    tot = np.zeros_like(I_total)
    for (a, b), M in comp.items():
        tot += M if a == b else (M + M.conj().T)
    return float(np.linalg.norm(tot - I_total) / max(np.linalg.norm(I_total), 1e-300))


def real_power(I):
    return 2.0 * np.real(I)


def fc_of(P):
    d = np.sqrt(np.diag(P))
    return P / np.outer(d, d)


def quadrature(pd, lam, band, bold):
    """16/32/64-node integrals on the declared panels of the pole union (coupled and local disconnected poles), with
    convergence for every quantity, connected and disconnected."""
    pan = panels(pole_union(pd, lam), band); res = {}
    for n in QUAD_NODES:
        res[n] = band_integrals(pd, band, pan, n, bold=bold)
    a, b = res[QUAD_NODES[-2]], res[QUAD_NODES[-1]]
    conv = {}
    for key in ("drive", "rate") + (("bold",) if bold else ()):
        Pa, Pb = real_power(a[key]), real_power(b[key])
        conv[key] = dict(power_rel=float(np.max(np.abs(np.diag(Pa) - np.diag(Pb)) / np.abs(np.diag(Pb)))),
                         fc_abs=float(np.max(np.abs(fc_of(Pa) - fc_of(Pb)))))
        conv[key]["converged"] = bool(conv[key]["power_rel"] <= QUAD["power_rel"] and conv[key]["fc_abs"] <= QUAD["fc_abs"])
    for key in ("drive_disc", "rate_disc") + (("bold_disc",) if bold else ()):
        Pa, Pb = 2 * a[key], 2 * b[key]
        conv[key] = dict(power_rel=float(np.max(np.abs(Pa - Pb) / np.abs(Pb))))
        conv[key]["converged"] = bool(conv[key]["power_rel"] <= QUAD["power_rel"])
    if bold:
        conv["closure_drive"] = component_closure(b["drive"], b["comp_drive"]); conv["closure_bold"] = component_closure(b["bold"], b["comp_bold"])
    conv["all_connected"] = all(conv[k]["converged"] for k in ("drive", "rate") + (("bold",) if bold else ()))
    conv["all_disconnected"] = all(conv[k]["converged"] for k in ("drive_disc", "rate_disc") + (("bold_disc",) if bold else ()))
    return dict(panels=pan, results=res, convergence=conv, nodes=list(QUAD_NODES))


def modal_contributions(pd, spec, C, idx, f_hz):
    """Rank-one eigenvector contributions to the neural part of T_X with their Gram matrix (only when well conditioned)."""
    N = pd["A"].shape[0]; L = input_matrix(N)
    V = spec["V"]; lam = spec["lam"]; Om = 2 * np.pi * f_hz
    Vinv_rows = np.linalg.solve(V, np.eye(V.shape[0]))[idx]
    CV = C @ V[:, idx]; WL = Vinv_rows @ L
    M = np.array([np.outer(CV[:, k], WL[k]) / (1j * Om - lam[idx[k]]) for k in range(len(idx))])
    Tf, _ = full_transfer(pd, spec, C, f_hz); neural = Tf - np.eye(N); total = M.sum(0)
    gram = np.array([[np.vdot(M[a].ravel(), M[b].ravel()) for b in range(len(idx))] for a in range(len(idx))])
    return dict(norms=np.linalg.norm(M.reshape(len(idx), -1), axis=1), set_norm=float(np.linalg.norm(total)),
                neural_norm=float(np.linalg.norm(neural)), omitted_norm=float(np.linalg.norm(neural - total)), gram=gram)


REGIONS = dict(low_imag=is_low_imag, gamma=is_gamma)


def schur_region(spec, region):
    """Orthonormal basis Z_s and block T_ss of the invariant subspace of one mode group (complex Schur, sorted), with the
    invariance residual ||J Z_s - Z_s T_ss|| / ||J||_inf and the spectral separation from the complementary group."""
    T, Z, sdim = schur(spec["J"], output="complex", sort=REGIONS[region])
    Zs, Ts = Z[:, :sdim], T[:sdim, :sdim]
    resid = float(np.linalg.norm(spec["J"] @ Zs - Zs @ Ts) / spec["J_inf"]) if sdim else 0.0
    inside = np.array([REGIONS[region](w) for w in spec["lam"]])
    sep = float(np.min(np.abs(spec["lam"][inside][:, None] - spec["lam"][~inside][None, :]))) if (inside.any() and (~inside).any()) else np.inf
    return Zs, Ts, int(sdim), resid, sep


def region_response(pd, C, Zs, Ts, f_hz):
    """C Z_s (i Om - T_ss)^{-1} Z_s^H L: the response to input projected orthogonally onto the invariant subspace."""
    N = pd["A"].shape[0]
    return C @ (Zs @ np.linalg.solve(2j * np.pi * f_hz * np.eye(Ts.shape[0]) - Ts, Zs.conj().T @ input_matrix(N)))


def transfer_atlas(S, mu, case, pd, spec, lead, homogeneous_row=False):
    """Everything the specification asks at one stable, margin-qualified, valid equilibrium."""
    N = pd["A"].shape[0]
    disc_re = [float(np.max(np.linalg.eigvals(pd["Jl"][i]).real)) for i in range(N)]
    disc_stable = bool(max(disc_re) < 0)
    C = drive_gradient(pd)
    out = dict(disconnected=dict(local_max_re=disc_re, stable=disc_stable, max_re=max(disc_re)))
    out["transfer"] = transfer_check(pd, spec, C); tick("transfer check")
    at = {}
    for f in TRANSFER_FREQS:
        T = transfers(pd, f)
        at[str(f)] = dict(TX=T["TX"], Tr=T["Tr"], h=T["h"], sv_TX=np.linalg.svd(T["TX"], compute_uv=False), sv_Tr=np.linalg.svd(T["Tr"], compute_uv=False),
                          offdiag_max=float(np.max(np.abs(T["TX"] - np.diag(np.diag(T["TX"]))))),
                          offdiag_fro=float(np.linalg.norm(T["TX"] - np.diag(np.diag(T["TX"])))),
                          diag_gain_rate=np.abs(np.diag(T["Tr"])), disc_gain_rate=np.abs(T["h"]),
                          diag_gain_drive=np.abs(np.diag(T["TX"])), disc_gain_drive=np.abs(np.diag(T["TX_disc"])))
    out["at_freq"] = at; tick("transfers at frequencies")
    out["iso"] = quadrature(pd, spec["lam"], ISO_BAND, bold=True)
    out["gamma"] = quadrature(pd, spec["lam"], GAMMA_BAND, bold=False)
    ell = case["ell"] if case else None
    applicable = bool(homogeneous_row and ell is not None and ell <= NEAR_DC_ELL_MAX)
    Pd = real_power(out["iso"]["results"][QUAD_NODES[-1]]["drive"])
    approx = pd["G"] * S["pts"][mu]["h0"] * (pd["W"] + pd["W"].T)
    out["near_dc"] = dict(applicable=applicable, scope="homogeneous equilibrium, ell <= 0.03; not an error of the full transfer elsewhere",
                          approx=approx, fc_offdiag_max_abs_diff=float(np.max(np.abs((fc_of(Pd) - np.eye(N)) - approx))) if applicable else None)
    cond = float(np.linalg.cond(spec["V"])); well = bool(cond <= COND_MAX)
    out["modal"] = dict(cond_V=cond, well_conditioned=well, n_low_imag_total=lead["n_low_imag_total"], n_gamma_pairs_total=lead["n_gamma_pairs_total"],
                        displayed=lead["displayed"], low_imag_decay_range=lead["low_imag_decay_range"],
                        leading_low_imag=[[spec["lam"][i].real, spec["lam"][i].imag] for i in lead["low_imag_idx"]],
                        leading_gamma=[[spec["lam"][i].real, spec["lam"][i].imag] for i in lead["gamma_idx"]],
                        attribution="eigenvector modal attribution with cross terms" if well else "unassessed: eigenvector matrix ill-conditioned; projected-input Schur-region responses only",
                        regions={}, by_freq={})
    neural = {f: full_transfer(pd, spec, C, f)[0] - np.eye(N) for f in TRANSFER_FREQS}
    for region in REGIONS:
        Zs, Ts, sdim, resid, sep = schur_region(spec, region)
        out["modal"]["regions"][region] = dict(dim=sdim, invariance_residual=resid, separation=sep, quantity="projected-input response, not an additive attribution",
                                              response_norm={str(f): float(np.linalg.norm(region_response(pd, C, Zs, Ts, f))) for f in TRANSFER_FREQS},
                                              neural_norm={str(f): float(np.linalg.norm(neural[f])) for f in TRANSFER_FREQS})
        tick(f"schur {region}")
    if well and (lead["low_imag_idx"].size or lead["gamma_idx"].size):
        idx = np.concatenate([lead["low_imag_idx"], lead["gamma_idx"]]).astype(int)
        for f in (0.03, 40.0):
            mc = modal_contributions(pd, spec, C, idx, f)
            out["modal"]["by_freq"][str(f)] = dict(norms=mc["norms"], set_norm=mc["set_norm"], omitted_norm=mc["omitted_norm"], gram=mc["gram"], neural_norm=mc["neural_norm"])
    out["filter"] = dict(continuous_gain2_at=[float(aa_response(f)) for f in (0.01, 0.03, 0.1, 40.0)],
                         discrete_gain2={str(dt): [float(aa_discrete_gain2(f, dt)) for f in (0.01, 0.03, 0.1, 40.0)] for dt in rq.S4_STEPS},
                         hemo_gain2_at=[float(np.abs(hd.transfer(f)[0]) ** 2) for f in (0.01, 0.03, 0.1)])
    return out


# ------------------------------------------------------------------ records ----------------------
def input_span_counts(S, u):
    tested = S["tested_inputs"]; lo, hi = S["span"]
    exact = np.array([np.min(np.abs(tested - ui)) <= 1e-9 for ui in u])
    inside = (u >= lo) & (u <= hi) & ~exact
    return dict(exact=int(exact.sum()), inside_span=int(inside.sum()), outside_span=int((~exact & ~inside).sum()))


def equilibrium_record(S, mu, alpha, bov, c, cnet):
    """Regime-map row and the archive arrays for one converged equilibrium."""
    spec = spectrum(cnet, c["x"]); lead = leading_modes(spec["lam"])
    hom = homogeneous(S, mu, c["x"]) and alpha in (1, None) and bov == 0
    row = dict(mu=mu, alpha=alpha, beta_over_H=bov, ell=c["ell"], G=c["G"], status="ok", residual=c["residual"],
               eig_residual=spec["eig_residual"], residual_ok=bool(c["residual"] <= RESID_REL and spec["eig_residual"] <= EIG_RESID_REL),
               max_re=lead["max_re"], damping=lead["damping"], stable=bool(lead["max_re"] < 0),
               margin_ok=bool(lead["damping"] >= max(MIN_MARGIN_FLOOR, MIN_MARGIN_FLOOR * abs(mu))),
               leading=[[z.real, z.imag] for z in lead["leading"]], leading_eigenvalue=lead["leading_eigenvalue"], leading_freq_hz=lead["leading_freq_hz"],
               leading_gamma=lead["leading_gamma"], leading_gamma_freq_hz=lead["leading_gamma_freq_hz"],
               n_low_imag_total=lead["n_low_imag_total"], n_gamma_pairs_total=lead["n_gamma_pairs_total"], displayed_modes=lead["displayed"],
               low_imag_decay_range=lead["low_imag_decay_range"], flags=lead["flags"], homogeneous=hom,
               u_min=float(c["u"].min()), u_max=float(c["u"].max()), u_mean=float(c["u"].mean()),
               r_min=float(c["r"].min()), r_max=float(c["r"].max()), muX_min=float((rc.M_LOCAL * c["r"] + c["u"]).min()),
               input_span=input_span_counts(S, c["u"]), solves=c["solves"], substeps=c["substeps"], supercritical_reference=bool(mu > 0))
    if hom:
        lg, _ = graph_mode_spectrum(S, mu, c["G"])
        row["graph_mode_distance"] = spectrum_distance(spec["lam"], lg)
        row["graph_mode_ok"] = bool(row["graph_mode_distance"] <= GRAPH_MODE_REL)
    row["valid"] = row_valid(row)
    row["atlas_status"] = ("eligible" if (row["valid"] and row["stable"] and row["margin_ok"]) else
                           "not_computed_below_candidate_margin" if (row["valid"] and row["stable"]) else
                           "not_computed_unstable" if row["valid"] else "not_computed_invalid_algebra")
    arrays = dict(x=c["x"], u=c["u"], r=c["r"], p=c["p"], lam=spec["lam"], leading_vectors=spec["V"][:, lead["leading_idx"]])
    return row, arrays, spec, lead


def atlas_arrays(atl):
    arr = {}
    for f, d in atl["at_freq"].items():
        arr[f"TX_{f}"] = d["TX"]; arr[f"Tr_{f}"] = d["Tr"]; arr[f"h_{f}"] = d["h"]; arr[f"svTX_{f}"] = d["sv_TX"]; arr[f"svTr_{f}"] = d["sv_Tr"]
    for band in ("iso", "gamma"):
        for n, r in atl[band]["results"].items():
            full = n == QUAD_NODES[-1]
            arr[f"{band}_I_drive_{n}"] = r["drive"] if full else np.diag(r["drive"])
            arr[f"{band}_I_rate_{n}"] = r["rate"] if full else np.diag(r["rate"])
            arr[f"{band}_drive_disc_{n}"] = r["drive_disc"]; arr[f"{band}_rate_disc_{n}"] = r["rate_disc"]
            if r["bold"] is not None:
                arr[f"{band}_I_bold_{n}"] = r["bold"] if full else np.diag(r["bold"]); arr[f"{band}_bold_disc_{n}"] = r["bold_disc"]
                if full:
                    for (a, b) in PAIRS:
                        arr[f"{band}_comp_drive_{a}_{b}"] = r["comp_drive"][(a, b)]; arr[f"{band}_comp_bold_{a}_{b}"] = r["comp_bold"][(a, b)]
        arr[f"{band}_nodes_{QUAD_NODES[-1]}"] = atl[band]["results"][QUAD_NODES[-1]]["f"]
        arr[f"{band}_panels"] = np.array(atl[band]["panels"], float)
    arr["near_dc_approx"] = atl["near_dc"]["approx"]
    for f, d in atl["modal"]["by_freq"].items():
        arr[f"modal_norms_{f}"] = d["norms"]; arr[f"modal_gram_{f}"] = d["gram"]
    return arr


def expected_schema_atlas(N, pan_iso, pan_gamma, modal_freqs=(), n_modal=0):
    """Independent expectation of the atlas archive from the region count and the declared panel construction."""
    n = QUAD_NODES[-1]; c = {"shape": [N, N], "dtype": "complex128"}; v = {"shape": [N], "dtype": "complex128"}; d = {"shape": [N], "dtype": "float64"}
    s = {}
    for f in TRANSFER_FREQS:
        s[f"TX_{f}"] = c; s[f"Tr_{f}"] = c; s[f"h_{f}"] = v; s[f"svTX_{f}"] = d; s[f"svTr_{f}"] = d
    for band, pan in (("iso", pan_iso), ("gamma", pan_gamma)):
        for k in QUAD_NODES:
            full = k == n
            s[f"{band}_I_drive_{k}"] = c if full else v; s[f"{band}_I_rate_{k}"] = c if full else v
            s[f"{band}_drive_disc_{k}"] = d; s[f"{band}_rate_disc_{k}"] = d
            if band == "iso":
                s[f"{band}_I_bold_{k}"] = c if full else v; s[f"{band}_bold_disc_{k}"] = d
                if full:
                    for (a, b) in PAIRS:
                        s[f"{band}_comp_drive_{a}_{b}"] = c; s[f"{band}_comp_bold_{a}_{b}"] = c
        s[f"{band}_nodes_{n}"] = {"shape": [len(pan) * n], "dtype": "float64"}
        s[f"{band}_panels"] = {"shape": [len(pan), 2], "dtype": "float64"}
    s["near_dc_approx"] = {"shape": [N, N], "dtype": "float64"}
    for f in modal_freqs:
        s[f"modal_norms_{f}"] = {"shape": [n_modal], "dtype": "float64"}; s[f"modal_gram_{f}"] = {"shape": [n_modal, n_modal], "dtype": "complex128"}
    return s


def atlas_summary(atl):
    disc_ok = atl["disconnected"]["stable"]
    s = dict(transfer=atl["transfer"], transfer_check_passed=atl["transfer"]["passed"],
             iso_convergence=atl["iso"]["convergence"], gamma_convergence=atl["gamma"]["convergence"],
             iso_panels=atl["iso"]["panels"], gamma_panels=atl["gamma"]["panels"], n_panels=dict(iso=len(atl["iso"]["panels"]), gamma=len(atl["gamma"]["panels"])),
             near_dc=dict(applicable=atl["near_dc"]["applicable"], scope=atl["near_dc"]["scope"], fc_offdiag_max_abs_diff=atl["near_dc"]["fc_offdiag_max_abs_diff"]),
             modal={k: v for k, v in atl["modal"].items() if k != "by_freq"} | dict(by_freq={f: {k: v for k, v in d.items() if k not in ("norms", "gram")} for f, d in atl["modal"]["by_freq"].items()}),
             disconnected=dict(stable=disc_ok, local_max_re=atl["disconnected"]["max_re"],
                               stationary="assessed" if disc_ok else "unassessed: disconnected comparator unstable; frequency responses retain algebraic scope"),
             filter=atl["filter"], at_freq={})
    for f, d in atl["at_freq"].items():
        s["at_freq"][f] = dict(offdiag_max=d["offdiag_max"], offdiag_fro=d["offdiag_fro"], sv_max=float(d["sv_TX"][0]), sv_min=float(d["sv_TX"][-1]),
                               rate_gain_median=float(np.median(d["diag_gain_rate"])), rate_gain_disc_median=float(np.median(d["disc_gain_rate"])),
                               drive_gain_median=float(np.median(d["diag_gain_drive"])), drive_gain_disc_median=float(np.median(d["disc_gain_drive"])))
    R = atl["iso"]["results"][QUAD_NODES[-1]]; Rg = atl["gamma"]["results"][QUAD_NODES[-1]]
    Pd, Pr, Pb = real_power(R["drive"]), real_power(R["rate"]), real_power(R["bold"]); Pg = real_power(Rg["rate"])
    off = ~np.eye(Pd.shape[0], dtype=bool); ci, cg = atl["iso"]["convergence"], atl["gamma"]["convergence"]
    offstat = (lambda M: (float(M[off].mean()), float(np.abs(M[off]).max()))) if off.any() else (lambda M: (None, None))
    s["iso_band"] = dict(valid=ci["all_connected"], drive_fc_offdiag_mean=offstat(fc_of(Pd))[0], drive_fc_offdiag_max=offstat(fc_of(Pd))[1],
                         bold_fc_offdiag_mean=offstat(fc_of(Pb))[0], bold_power_median=float(np.median(np.diag(Pb))),
                         drive_power_median=float(np.median(np.diag(Pd))), closure_drive=ci["closure_drive"], closure_bold=ci["closure_bold"])
    s["gamma_band"] = dict(valid=cg["all_connected"], rate_power_median=float(np.median(np.diag(Pg))))
    if disc_ok:
        comp_ok = ci["all_disconnected"] and ci["all_connected"]; gcomp_ok = cg["all_disconnected"] and cg["all_connected"]
        s["iso_band"].update(ratios_valid=comp_ok, drive_power_ratio_median=float(np.median(np.diag(Pd) / (2 * R["drive_disc"]))) if comp_ok else None,
                             rate_power_ratio_median=float(np.median(np.diag(Pr) / (2 * R["rate_disc"]))) if comp_ok else None,
                             bold_power_ratio_median=float(np.median(np.diag(Pb) / (2 * R["bold_disc"]))) if comp_ok else None)
        s["gamma_band"].update(ratios_valid=gcomp_ok, rate_power_ratio_median=float(np.median(np.diag(Pg) / (2 * Rg["rate_disc"]))) if gcomp_ok else None,
                               rate_power_ratio_max=float(np.max(np.diag(Pg) / (2 * Rg["rate_disc"]))) if gcomp_ok else None)
    else:
        s["iso_band"].update(ratios_valid=False, drive_power_ratio_median=None, rate_power_ratio_median=None, bold_power_ratio_median=None)
        s["gamma_band"].update(ratios_valid=False, rate_power_ratio_median=None, rate_power_ratio_max=None)
    return s


def summary_sha(summary):
    return hashlib.sha256(json.dumps(summary, sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)).encode()).hexdigest()


# ------------------------------------------------------------------ bracketing -------------------
def evaluate_point(S, mu, alpha, bov, G, x_lo, G_lo):
    """Continue from the stable bracket end to G; return a record with validity. Only a valid equilibrium and spectrum give
    a stability sign; invalid algebra is an unassessed evaluation. Nonfinite algebra raises (stop rule)."""
    res, counter = continue_branch(S, mu, alpha, bov, [G * S["pts"][mu]["h0"]], x_start=x_lo, G_start=G_lo)
    r = res[0]; rec = dict(G=G, solves=counter["solves"], substeps=counter["substeps"], continuation=r["status"])
    if r["status"] != "ok":
        rec["status"] = r["status"]; return rec
    cn, _ = make_cnet(S, mu, alpha, bov, G); spec = spectrum(cn, r["x"]); lead = leading_modes(spec["lam"])
    rec.update(residual=r["residual"], eig_residual=spec["eig_residual"], max_re=lead["max_re"], damping=lead["damping"],
               leading_eigenvalue=lead["leading_eigenvalue"], leading_freq_hz=lead["leading_freq_hz"], leading_gamma=lead["leading_gamma"],
               leading_gamma_freq_hz=lead["leading_gamma_freq_hz"], flags=lead["flags"])
    valid = r["residual"] <= RESID_REL and spec["eig_residual"] <= EIG_RESID_REL
    hom = homogeneous(S, mu, r["x"]) and alpha in (1, None) and bov == 0
    if hom:
        lg, _ = graph_mode_spectrum(S, mu, G); rec["graph_mode_distance"] = spectrum_distance(spec["lam"], lg)
        valid = valid and rec["graph_mode_distance"] <= GRAPH_MODE_REL
    rec["status"] = "ok" if valid else "invalid_algebra"; rec["x"] = r["x"] if valid else None
    return rec


def bracket(S, mu, alpha, bov, rows, eqs, evaluate=None):
    """First loss of coupled stability along the grid of one subcritical branch, bisected from the stable end. Only valid
    rows (row_valid) define endpoints; an invalid or failed evaluation is recorded and does not move the bracket.
    `evaluate(G, x_lo, G_lo)` returns the evaluate_point record; a synthetic evaluator exercises the same logic."""
    evaluate = evaluate or (lambda G, x_lo, G_lo: evaluate_point(S, mu, alpha, bov, G, x_lo, G_lo))
    rows = sorted(rows, key=lambda r: r["G"])
    valid = [r for r in rows if row_valid(r)]
    invalid = [r for r in rows if r["status"] == "ok" and not row_valid(r)]
    failed = next((r for r in rows if r["status"] not in ("ok", "unassessed")), None)
    first_unstable = next((r for r in valid if not r["stable"]), None)
    if first_unstable is None:
        if failed is not None:
            last = [r for r in valid if r["G"] < failed["G"]]
            return dict(status="continuation_failure", note="not an eigenvalue crossing", failure=failed["status"],
                        G_last_stable=last[-1]["G"] if last else None, G_failed_target=failed["G"], G_reached=failed.get("G_reached"),
                        invalid_rows=[r["G"] for r in invalid])
        if invalid:
            return dict(status="invalid_algebra_in_grid", note="unassessed rows prevent a bracket", G_last_valid_stable=valid[-1]["G"] if valid else None,
                        invalid_rows=[r["G"] for r in invalid])
        return dict(status="open_at_grid_boundary", G_last_stable=valid[-1]["G"] if valid else None, note="no extrapolation")
    prev = [r for r in valid if r["G"] < first_unstable["G"]]
    between = [r for r in rows if prev and prev[-1]["G"] < r["G"] < first_unstable["G"]]
    if not prev or not prev[-1]["stable"]:
        return dict(status="unstable_from_start", G_first_unstable=first_unstable["G"])
    if between:
        return dict(status="invalid_algebra_in_grid", note="an unassessed row lies between the last valid stable and the first valid unstable grid points",
                    G_lo=prev[-1]["G"], G_hi=first_unstable["G"], invalid_rows=[r["G"] for r in between])
    lo, hi = prev[-1]["G"], first_unstable["G"]; x_lo = eqs[prev[-1]["ell"]]["x"]
    trace = []; evals = 0; status = "bracketed"; extra_solves = 0
    while evals < BISECT_MAX and (hi - lo) / hi > BISECT_REL_WIDTH:
        mid = 0.5 * (lo + hi); tick(f"bisection {mu} {alpha} {bov} G={mid:.6g}")
        rec = evaluate(mid, x_lo, lo); evals += 1; extra_solves += int(rec.get("solves", 0))
        trace.append({k: v for k, v in rec.items() if k != "x"})
        if rec["status"] != "ok":
            status = "continuation_failure_inside_bracket" if rec["status"] != "invalid_algebra" else "invalid_evaluation_inside_bracket"; break
        if rec["max_re"] < 0:
            lo, x_lo = mid, rec["x"]
        else:
            hi = mid
    return dict(status=status, G_lo=lo, G_hi=hi, rel_width=(hi - lo) / hi, evaluations=evals, bisection_solves=extra_solves, trace=trace,
                converged=bool((hi - lo) / hi <= BISECT_REL_WIDTH and status == "bracketed"),
                last_valid_bracket=dict(G_lo=lo, G_hi=hi), invalid_rows=[r["G"] for r in invalid])


# ------------------------------------------------------------------ selection --------------------
def select(rows, atlas, mu_neg):
    """At most one T04 setting per alpha from the native-selected negative input: valid algebra, stability with margin,
    passed transfer check, converged ISO quantities (connected and disconnected), stable disconnected comparator."""
    out = {}
    for alpha in rq.ALPHAS:
        cands = []
        for r in rows:
            if r["mu"] != mu_neg or r["status"] != "ok" or r["ell"] == 0 or r["alpha"] != alpha:
                continue
            a = atlas.get(r["id"])
            ok = (row_valid(r) and r["stable"] and r["margin_ok"] and a is not None and a["transfer_check_passed"]
                  and a["iso_convergence"]["all_connected"] and a["iso_convergence"]["all_disconnected"] and a["disconnected"]["stable"])
            if ok:
                cands.append(r)
        if cands:
            best = sorted(cands, key=lambda r: (-r["G"], r["beta_over_H"]))[0]
            out[str(alpha)] = dict(id=best["id"], G=best["G"], ell=best["ell"], beta_over_H=best["beta_over_H"], damping=best["damping"],
                                   gamma_valid=atlas[best["id"]]["gamma_convergence"]["all_connected"])
        else:
            z = [r for r in rows if r["mu"] == mu_neg and r["ell"] == 0]
            out[str(alpha)] = dict(id=None, note="no coupled candidate; zero-coupling diagnostic retained", zero_coupling=[r["id"] for r in z])
    return out


# ------------------------------------------------------------------ ledger carry plan ------------
def carry_plan(stage0d_attempts, adhoc_reservation_s=180.0):
    """Rows that seed the Stage-2 cumulative ledger from the immutable Stage-1 ledger: its totals (duration-only), the
    two review charges and every Stage-0d attempt (measured where a record exists, reserved otherwise)."""
    L = rs.Ledger(os.path.join(rc.ROOT, PRED["ledger"]))
    rows = [dict(kind="job_done", job="stage1_ledger_carry", charged_s=L.processing_s(), output_bytes=L.output_bytes(),
                 provenance=dict(source=PRED["ledger"], sha256=rc.sha(os.path.join(rc.ROOT, PRED["ledger"])), elapsed_union_s=L.elapsed_s()),
                 convention="measured totals of the completed Stage-1 ledger, carried as one row"),
            dict(kind="stage_interval", stage="stage1_ledger_elapsed_carry", t0=0.0, t1=L.elapsed_s(), coordinate="duration_only"),
            dict(kind="job_done", job="stage1_results_audit_charge", charged_s=2.0, output_bytes=0, convention="conservative charge, Kaiti de0934e"),
            dict(kind="job_done", job="stage2_review_witnesses_charge", charged_s=2.0, output_bytes=0, convention="conservative charge, Kaiti 7d8c387")]
    for a in stage0d_attempts:
        rows.append(dict(kind="job_done" if a.get("status") == "ok" else "job_failed", job=a["job"], charged_s=a["charged_s"], output_bytes=a.get("output_bytes", 0),
                         convention=a["convention"], started=a.get("started"), error=a.get("error")))
    rows.append(dict(kind="job_done", job="stage2_adhoc_diagnostics_reservation", charged_s=adhoc_reservation_s, output_bytes=0,
                     convention="conservative reservation for unrecorded smoke tests and reach diagnostics during Stage-2 implementation"))
    total = sum(r.get("charged_s", 0.0) for r in rows if r["kind"] in ("job_done", "job_failed"))
    elapsed = L.elapsed_s() + sum(r.get("charged_s", 0.0) for r in rows if r["kind"] in ("job_done", "job_failed") and r["job"] != "stage1_ledger_carry")
    return dict(rows=rows, processing_s=total, elapsed_s=elapsed, output_bytes=sum(r.get("output_bytes", 0) for r in rows if r["kind"] in ("job_done", "job_failed")))


# ------------------------------------------------------------------ driver -----------------------
def run_branch(S, mu, alpha, bov):
    return continue_branch(S, mu, alpha, bov, [l for l in rq.ELL_S2 if l > 0])


def expected_schema_eq(N=82):
    n = rc.N_STATE
    return rs.schema(dict(x=np.zeros(N * n), u=np.zeros(N), r=np.zeros(N), p=np.zeros(N), lam=np.zeros(N * n, complex),
                          leading_vectors=np.zeros((N * n, N_MODES), complex)))


def write_csv(path, rows):
    keys = ["id", "mu", "alpha", "beta_over_H", "ell", "G", "status", "valid", "stable", "damping", "max_re", "leading_freq_hz", "margin_ok",
            "residual", "eig_residual", "residual_ok", "homogeneous", "graph_mode_distance", "graph_mode_ok", "u_min", "u_max",
            "n_low_imag_total", "n_gamma_pairs_total", "solves", "substeps", "atlas_status", "transfer_check_passed", "iso_valid", "gamma_valid",
            "disconnected_stable"]
    with open(path, "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k) for k in keys})


def launch(caps, ledger_path, accepted_manifest, pins_fn, acceptance, out_dir=OUT):
    """Serial guarded Stage-2 execution: pins before setup, before each branch and at completion; the complete ordered
    manifest must equal the accepted preflight manifest; caps checked between every equilibrium, atlas, bisection and
    quadrature grid; every second and every byte charged, including the closing record; Stage-2 cap one processing hour."""
    global TICK
    ledger = rs.Ledger(ledger_path); threads = rs.enforce_threads(); p0 = pins_fn()
    t_open = time.time(); ledger.add(kind="stage_open", stage=2, t0=t_open)
    st = dict(charged=0.0, alloc=0, recorded_output=0, owns_output=False, cur="setup", cur_t0=t_open, atlases=0)
    status, err, rows, brackets, atlas, selection = "failed", None, [], {}, {}, None
    base_proc = ledger.processing_s()

    def cap_check(proc_reserve, out_reserve, where):
        now = time.time()
        if (now - t_open) + proc_reserve > STAGE_CAP_S:
            raise RuntimeError(f"Stage-2 processing cap ({where})")
        if base_proc + (now - t_open) + proc_reserve + caps["summary_reserve_s"] > caps["processing_s"]:
            raise RuntimeError(f"R1 processing cap ({where})")
        if ledger.elapsed_s(now) + proc_reserve + caps["summary_reserve_s"] > caps["elapsed_s"]:
            raise RuntimeError(f"R1 elapsed cap ({where})")
        if ledger.output_bytes() + st["alloc"] + out_reserve > caps["output_bytes"]:
            raise RuntimeError(f"R1 output cap ({where})")
        if rs.rss_bytes() > caps["rss_bytes"]:
            raise RuntimeError(f"RSS cap ({where})")
        if st["atlases"] > MAX_ATLASES:
            raise RuntimeError(f"atlas operation cap ({where})")

    def close_row(kind, job, **extra):
        if st["owns_output"]:
            st["alloc"] = max(st["alloc"], rs.dir_bytes(out_dir) - st["recorded_output"])
        wall = time.time() - st["cur_t0"]; st["charged"] += wall
        ledger.add(kind=kind, job=job, charged_s=wall, wall_s=wall, output_bytes=st["alloc"], rss_bytes=rs.rss_bytes(), **extra)
        st["recorded_output"] += st["alloc"]; st["alloc"] = 0; st["cur_t0"] = time.time()

    TICK = lambda where: cap_check(0.0, 0.0, where)
    try:
        os.makedirs(out_dir, exist_ok=False); st["owns_output"] = True
        cap_check(2.0, 1e6, "setup"); rs.guard(p0, pins_fn())
        S = setup(); cases = manifest(S)
        bad = manifest_mismatches(accepted_manifest, cases)
        if bad:
            raise RuntimeError(f"manifest differs from the accepted preflight manifest: {bad[:3]} ({len(bad)} differences)")
        mpath = os.path.join(out_dir, "stage2_manifest.json")
        with open(mpath, "x") as fh:
            json.dump(dict(acceptance=acceptance, cases=cases, compensation={str(m): S["pts"][m]["m_provenance"] for m in rc.MU},
                           predecessors=S["predecessors"], selected_stage1=S["selected"], pins=p0, threads=threads,
                           budgets=dict(solves_per_branch=SOLVE_BUDGET, budget_unit=BUDGET_UNIT, step_input_units=STEP_INPUT_UNITS, domain_half_width=DOMAIN_HALF_WIDTH,
                                        bisect_max=BISECT_MAX, bisect_rel_width=BISECT_REL_WIDTH, quad_nodes=list(QUAD_NODES), max_panels=MAX_PANELS, max_atlases=MAX_ATLASES)),
                      fh, indent=1, default=str)
        st["alloc"] += os.path.getsize(mpath); close_row("job_done", "setup")
        by_id = {c["id"]: c for c in cases}
        for mu in rc.MU:
            for bov in rq.BETAS:
                st["cur"], st["cur_t0"] = case_id(mu, None, bov, 0.0), time.time()
                cap_check(5.0, 4e6, st["cur"]); rs.guard(p0, pins_fn())
                x0 = zero_coupling_equilibrium(S, mu, bov); cn, _ = make_cnet(S, mu, None, bov, 0.0)
                res, F = scaled_residual(cn, x0); u, r = effective_input(cn, x0)
                c0 = dict(ell=0.0, G=0.0, status="ok", x=x0, u=u, r=r, p=cn["par"].copy(), residual=res, solves=0, substeps=0)
                row, arrays, spec, lead = equilibrium_record(S, mu, None, bov, c0, cn); row["id"] = st["cur"]
                _save(out_dir, row, arrays, acceptance, p0, by_id, st); rows.append(row); cap_check(5.0, 4e6, "atlas " + st["cur"])
                _atlas(S, mu, row, cn, c0, spec, lead, atlas, out_dir, acceptance, p0, by_id, st)
                close_row("job_done", st["cur"])
                for alpha in rq.ALPHAS:
                    st["cur"], st["cur_t0"] = f"branch mu{mu:+g} a{alpha} b{bov:g}", time.time()
                    cap_check(60.0, 3e7, st["cur"]); rs.guard(p0, pins_fn())
                    res, counter = run_branch(S, mu, alpha, bov); eqs = {0.0: c0}
                    close_row("job_done", st["cur"] + " continuation", **{k: v for k, v in counter.items() if k != "unit"})
                    for c in res:
                        cid = case_id(mu, alpha, bov, c["ell"]); st["cur"], st["cur_t0"] = cid, time.time()
                        if c["status"] != "ok":
                            rows.append(dict(id=cid, mu=mu, alpha=alpha, beta_over_H=bov, ell=c["ell"], G=c["G"], status=c["status"], valid=False,
                                             reason=c.get("reason"), G_reached=c.get("G_reached"), u_min=c.get("u_min"), u_max=c.get("u_max"),
                                             solves=c.get("solves"), substeps=c.get("substeps"), atlas_status="not_computed_no_equilibrium"))
                            close_row("job_done", cid, note=c["status"]); continue
                        cap_check(5.0, 4e6, cid)
                        cn, _ = make_cnet(S, mu, alpha, bov, c["G"]); eqs[c["ell"]] = c
                        row, arrays, spec, lead = equilibrium_record(S, mu, alpha, bov, c, cn); row["id"] = cid
                        _save(out_dir, row, arrays, acceptance, p0, by_id, st); rows.append(row); cap_check(5.0, 4e6, "atlas " + cid)
                        _atlas(S, mu, row, cn, c, spec, lead, atlas, out_dir, acceptance, p0, by_id, st)
                        close_row("job_done", cid)
                    if mu < 0:
                        st["cur"], st["cur_t0"] = f"bracket mu{mu:+g} a{alpha} b{bov:g}", time.time()
                        cap_check(30.0, 1e6, st["cur"])
                        brow = [r for r in rows if r["mu"] == mu and r["beta_over_H"] == bov and (r["alpha"] == alpha or r["ell"] == 0)]
                        brackets[f"mu{mu:+g}_a{alpha}_b{bov:g}"] = dict(bracket(S, mu, alpha, bov, brow, eqs), primary_counter={k: v for k, v in counter.items() if k != "unit"})
                        close_row("job_done", st["cur"], bisection_solves=brackets[f"mu{mu:+g}_a{alpha}_b{bov:g}"].get("bisection_solves", 0))
                    rs.guard(p0, pins_fn()); cap_check(0.0, 0.0, f"after {st['cur']}")
        st["cur"], st["cur_t0"] = "decision", time.time()
        selection = select(rows, atlas, S["selected"]["negative"])
        for r in rows:
            a = atlas.get(r["id"])
            if a is not None:
                r["transfer_check_passed"] = a["transfer_check_passed"]; r["iso_valid"] = a["iso_convergence"]["all_connected"]
                r["gamma_valid"] = a["gamma_convergence"]["all_connected"]; r["disconnected_stable"] = a["disconnected"]["stable"]
        for name, obj in (("T03_regime_map.json", dict(rows=rows, brackets=brackets, acceptance=acceptance, pins=p0)),
                          ("T04_transfer_atlas.json", dict(atlas=atlas, acceptance=acceptance, pins=p0)),
                          ("T04_selection.json", dict(selection=selection, rule="largest admissible G per alpha from the native-selected negative input; beta = 0 before 0.5 on a tie; valid algebra, margin, converged ISO quantities and a stable disconnected comparator required", acceptance=acceptance))):
            p = os.path.join(out_dir, name)
            with open(p, "x") as fh:
                json.dump(obj, fh, indent=1, allow_nan=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
            st["alloc"] += os.path.getsize(p)
        write_csv(os.path.join(out_dir, "T03_regime_map.csv"), rows)
        rs.guard(p0, pins_fn()); close_row("job_done", "decision"); cap_check(0.0, 65536, "final record")
        status = "ok"
    except Exception as e:
        err = repr(e); close_row("job_failed", st["cur"], error=err)
    finally:
        TICK = None
        t_close = time.time()
        ledger.add(kind="job_done", job="stage2_overhead", charged_s=max(t_close - t_open - st["charged"], 0.0), wall_s=0.0, output_bytes=0)
        ledger.add(kind="stage_interval", stage=2, t0=t_open, t1=t_close, status=status, error=err)
        if st["owns_output"]:
            with open(os.path.join(out_dir, "stage2_launch_record.json"), "x") as fh:
                json.dump(dict(status=status, error=err, failed_case=st["cur"] if status != "ok" else None, acceptance=acceptance, threads=threads,
                               pins=p0, wall_s=t_close - t_open, charged_s=t_close - t_open, n_rows=len(rows), n_atlas=len(atlas), selection=selection), fh, indent=1, default=str)
            deficit = max(0, rs.dir_bytes(out_dir) - st["recorded_output"])
            ledger.add(kind="job_done", job="stage2_closure_bytes", charged_s=0.0, wall_s=0.0, output_bytes=deficit, note="closing record and any uncharged partial files")
    return dict(status=status, error=err, rows=rows, brackets=brackets, atlas=atlas, selection=selection)


def _save(out_dir, row, arrays, acceptance, p0, by_id, st):
    c = by_id[row["id"]]
    ident = dict(case=row["id"], release="37d2cc7", acceptance=acceptance, G=c["G"], m_provenance=c["m_provenance"])
    meta = dict(case=dict(c), pins=p0); emeta = dict(case=c, pins=p0)
    base = os.path.join(out_dir, "records", row["id"])
    rs.save_archive(base, ident, arrays, expected_schema_eq(), meta, emeta)
    rs.load_archive(base, ident, expected_schema_eq(), emeta)
    st["alloc"] += os.path.getsize(base + ".npz") + os.path.getsize(base + ".json")


def _atlas(S, mu, row, cn, c, spec, lead, atlas, out_dir, acceptance, p0, by_id, st):
    """Transfer atlas for an eligible row; the archive is validated against an expectation derived from the case, the
    saved spectrum and the declared panel construction, and the summary is bound to the archive hash and pins."""
    if row.get("atlas_status") != "eligible":
        return
    st["atlases"] += 1
    cc = by_id[row["id"]]; pd = port_data(cn, c["x"])
    atl = transfer_atlas(S, mu, cc, pd, spec, lead, homogeneous_row=bool(row.get("homogeneous")))
    arr = atlas_arrays(atl); summ = atlas_summary(atl)
    pan_iso, pan_gamma = atlas_panels(pd, spec["lam"])                 # the same pole union the integration used
    modal_freqs = tuple(atl["modal"]["by_freq"].keys()); n_modal = (lead["low_imag_idx"].size + lead["gamma_idx"].size) if modal_freqs else 0
    expected = expected_schema_atlas(S["net"]["N"], pan_iso, pan_gamma, modal_freqs, n_modal)
    ident = dict(case=row["id"] + "_atlas", release="37d2cc7", acceptance=acceptance, G=cc["G"])
    meta = dict(case=dict(cc), pins=p0, n_panels=dict(iso=len(pan_iso), gamma=len(pan_gamma)), summary=summ, summary_sha256=summary_sha(summ))
    emeta = dict(case=cc, pins=p0, n_panels=dict(iso=len(pan_iso), gamma=len(pan_gamma)))
    base = os.path.join(out_dir, "atlas", row["id"])
    rec = rs.save_archive(base, ident, arr, expected, meta, emeta)
    verify_atlas(base, ident, expected, emeta, summ, declared_grids(pan_iso, pan_gamma))
    st["alloc"] += os.path.getsize(base + ".npz") + os.path.getsize(base + ".json")
    atlas[row["id"]] = dict(summ, npz_sha256=rec["npz_sha256"], summary_sha256=meta["summary_sha256"], archive=os.path.relpath(base, out_dir))


def declared_grids(pan_iso, pan_gamma):
    """Panel endpoints and finest Gauss-Legendre nodes that an atlas archive must reproduce exactly."""
    n = QUAD_NODES[-1]
    return {"iso_panels": np.array(pan_iso, float), "gamma_panels": np.array(pan_gamma, float),
            f"iso_nodes_{n}": gl_nodes(pan_iso, n)[0], f"gamma_nodes_{n}": gl_nodes(pan_gamma, n)[0]}


GRID_ABS = 1e-12


def verify_atlas(base, ident, expected, emeta, summary, declared=None):
    """Reload against the independent expectation, recompute the archive hash, bind the sidecar summary and its hash to the
    summary in hand, and compare the saved panel endpoints and finest nodes with the declared grids by value."""
    rec, arrays = rs.load_archive(base, ident, expected, emeta)
    side = rec["meta"]
    if side.get("summary_sha256") != summary_sha(summary) or summary_sha(side.get("summary", {})) != side.get("summary_sha256"):
        raise ValueError("atlas summary differs from the archived summary or its recorded hash")
    for k, v in (declared or {}).items():
        if k not in arrays or arrays[k].shape != v.shape or np.max(np.abs(arrays[k] - v)) > GRID_ABS:
            raise ValueError(f"archived quadrature grid {k} differs from the declared panels or nodes")
    return rec
