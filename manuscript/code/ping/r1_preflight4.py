"""TN0486 R1 Stage 0d: bounded algebraic and synthetic preflight of the Stage-2 driver (r1_stage2.py).

No neural or reduced trajectory is integrated. Representative algebra only: four continuation branches, three transfer
atlases and one real bracket, plus synthetic quadrature, bisection, validity, comparator, manifest, archive, accounting
and selection fixtures (the gaps of Kaiti's review 7d8c387 are re-exercised in the repaired driver). The record carries
the exact Stage-2 manifest, the measured unit costs, the ledger carry plan and the complete-queue forecast.
Run once from manuscript/code/ping after committing this file and r1_stage2.py:
    ../.venv/bin/python r1_preflight4.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import copy, json, shutil, subprocess, sys, tempfile, time
from unittest.mock import patch
import numpy as np
import nodes, hemodynamics as hd, noise_compare as nc, network_fields as nfd
import r1_core as rc, r1_queue as rq, r1_store as rs, r1_stage2 as s2

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(rc.OUT, "stage0d_run6")        # runs 1-5 preserved in stage0d/ and stage0d_run2/ to stage0d_run5/
SOURCE_FILES = ("r1_core.py", "r1_observe.py", "r1_store.py", "r1_queue.py", "r1_stage1.py", "r1_preflight3.py", "r1_stage2.py",
                "r1_preflight4.py", "nodes.py", "normal_form.py", "network_fields.py", "network82.py", "network82_overnight.py",
                "network82_het.py", "network_compare.py", "noise_compare.py", "sampler_nb.py", "network_full.py", "network82_auto.py",
                "hemodynamics.py", "network82_calib.py", "receptor_crosswalk_scale033.csv")
TOL = dict(exact=0.0, residual=s2.RESID_REL, eig=s2.EIG_RESID_REL, graph=s2.GRAPH_MODE_REL, transfer=s2.TRANSFER_REL,
           drive_grad=s2.DRIVE_GRAD_REL, quad_exact=1e-9, filter=1e-6, near_dc=1e-4, step=s2.STEP_INPUT_UNITS * (1 + 1e-9), hemo=1e-12,
           m_independent=1e-12, closure=1e-12)
PREV = dict(stage3_s=4860.298362182617, stage4_s=4919.401868958283, stage34_elapsed_s=7891.6, summary_reserve_s=1800.0,
            source="stage0b forecast (4e0d2518) and Kaiti's acceptance v2 / results review")
STAGE0D_ATTEMPTS = [dict(job="stage0d_run1_preflight4", status="failed", charged_s=17.0, output_bytes=0, started="2026-10-18 12:59:48 CEST",
                         error="FileNotFoundError: python executable (record write)", convention="measured from the preserved log timestamps (12:59:48-13:00:05), rounded up"),
                    dict(job="stage0d_run2_preflight4", status="failed", charged_s=16.221962928771973, output_bytes=0, started="2026-10-18 13:00:40 CEST",
                         error="41/42: gamma-band quadrature unconverged on merged panels", convention="measured wall_s of the preserved record"),
                    dict(job="stage0d_run3_preflight4", status="ok", charged_s=21.888501167297363, output_bytes=0, started="2026-10-18 13:03:16 CEST",
                         convention="measured wall_s of the preserved record"),
                    dict(job="stage0d_run4_preflight4", status="failed", charged_s=23.0, output_bytes=0, started="2026-10-18 13:25:04 CEST",
                         error="ValueError: empty off-diagonal statistic in atlas_summary on the one-node comparator witness",
                         convention="measured from the preserved log timestamps (13:25:04-13:25:27), rounded up"),
                    dict(job="stage0d_run5_preflight4", status="failed", charged_s=31.9568350315094, output_bytes=0, started="2026-10-18 13:26:08 CEST",
                         error="66/67: fixture assumed exactly 82 coupled gamma pairs; the driver counted 85 correctly",
                         convention="measured wall_s of the preserved record")]
LEDGER = []
DIAG = []
COST = {}


def pins():
    p = {f"manuscript/code/ping/{f}": rc.sha(os.path.join(HERE, f)) for f in SOURCE_FILES}
    import network82_overnight as ov
    for path in (rc.RELEASE_MD, rc.RELEASE_JSON, rc.SPEC, rc.ATLAS, ov.PET, ov.LABELS,
                 os.path.join(HERE, "..", "data", "sc_enigma82", "strucMatrix_with_sctx.csv"),
                 os.path.join(HERE, "..", "data", "sc_enigma82", "strucLabels_with_sctx.csv")):
        p[os.path.relpath(os.path.realpath(path), rc.ROOT)] = rc.sha(path)
    for k, rel in s2.PRED.items():
        p[rel] = rc.sha(os.path.join(rc.ROOT, rel))
    return p


def check(cid, value, tol, formula, **extra):
    fin = bool(np.isfinite(value)); ok = bool(fin and value <= tol)
    LEDGER.append(dict(id=cid, formula=formula, value=float(value) if fin else None, tolerance=tol, passed=ok, **extra))
    return ok


def flag(cid, cond, formula, **extra):
    return check(cid, 0.0 if cond else 1.0, TOL["exact"], formula, **extra)


def timed(key, fn, *a, **k):
    t0 = time.time(); out = fn(*a, **k); COST[key] = COST.get(key, 0.0) + (time.time() - t0)
    return out


def raises(fn, exc):
    try:
        fn()
    except exc:
        return True
    except Exception:
        return False
    return False


# ------------------------------------------------------------------ equilibria -----------------
def equilibrium_checks(S):
    ells = [l for l in rq.ELL_S2 if l > 0]
    worst = 0.0; exact = 0.0
    for mu in (-4.0, 4.0):
        for bov in rq.BETAS:
            x0 = s2.zero_coupling_equilibrium(S, mu, bov); cn, _ = s2.make_cnet(S, mu, None, bov, 0.0)
            res, _ = s2.scaled_residual(cn, x0); worst = max(worst, res)
            if bov == 0:
                exact = max(exact, float(np.max(np.abs(x0.reshape(-1, 10) - S["pts"][mu]["x"]))))
    check("Q1a_zero_coupling_residual", worst, TOL["residual"], "scaled coupled residual of the per-node isolated equilibria at G = 0, mu = -4, +4, both beta")
    check("Q1b_zero_coupling_beta0_is_xstar", exact, 1e-12, "max |x_i - x*| at G = 0, beta = 0")
    res, counter = timed("branch_homogeneous", s2.continue_branch, S, -4.0, 1, 0.0, ells)
    last = [r for r in res if r["status"] == "ok"][-1]
    flag("Q2a_homogeneous_branch_complete", all(r["status"] == "ok" for r in res), "mu = -4, alpha = 1, beta = 0 reaches ell = 0.9", counter={k: v for k, v in counter.items()})
    check("Q2b_homogeneous_stays_xstar", float(np.max(np.abs(last["x"].reshape(-1, 10) - S["pts"][-4.0]["x"]))) / (1 + np.max(np.abs(S["pts"][-4.0]["x"]))), 1e-9, "relative |x_i - x*| at ell = 0.9")
    check("Q2c_homogeneous_residual", max(r["residual"] for r in res if r["status"] == "ok"), TOL["residual"], "max scaled residual along the branch")
    cn, _ = s2.make_cnet(S, -4.0, 1, 0.0, last["G"]); spec = timed("spectrum", s2.spectrum, cn, last["x"]); lead = s2.leading_modes(spec["lam"])
    lg, _ = s2.graph_mode_spectrum(S, -4.0, last["G"])
    check("Q3_graph_mode_vs_dense", s2.spectrum_distance(spec["lam"], lg), TOL["graph"], "matched spectral distance / max|lam| at ell = 0.9", max_re=lead["max_re"])
    check("Q4_eig_residual", spec["eig_residual"], TOL["eig"], "max ||J v - lam v|| / ((||J||_inf + |lam|) ||v||) over 820 eigenpairs")
    lam = spec["lam"]; n_gamma_ind = int(np.sum((lam.imag > 0) & (np.abs(lam.imag) / (2 * np.pi) >= 30.0) & (np.abs(lam.imag) / (2 * np.pi) <= 50.0)))
    n_low_ind = int(np.sum(np.abs(lam.imag) / (2 * np.pi) < 1.0))
    flag("Q4b_mode_counts_total_vs_displayed", lead["n_gamma_pairs_total"] == n_gamma_ind and lead["n_low_imag_total"] == n_low_ind and len(lead["gamma_idx"]) == 10 and len(lead["low_imag_idx"]) == 10,
         "group totals equal independent counts over the whole spectrum (the coupled 30-50 Hz group need not hold exactly 82 pairs; run 5 assumed 82 and found 85), apart from the ten displayed representatives",
         n_low_imag_total=lead["n_low_imag_total"], n_gamma_pairs_total=lead["n_gamma_pairs_total"], independent=dict(gamma=n_gamma_ind, low_imag=n_low_ind),
         low_imag_decay_range=lead["low_imag_decay_range"])
    lam20 = np.r_[-np.arange(1, 21) + 0j, -np.arange(1, 21) + 2j * np.pi * 40, -np.arange(1, 21) - 2j * np.pi * 40]
    l20 = s2.leading_modes(lam20)
    flag("Q4c_mode_counts_synthetic", l20["n_low_imag_total"] == 20 and l20["n_gamma_pairs_total"] == 20 and len(l20["low_imag_idx"]) == 10, "Kaiti's 20-mode witness: totals 20/20, displayed 10")
    reach = {}
    for unit in ("solves", "substeps"):
        r0, c0 = timed(f"branch_alpha0_{unit}", s2.continue_branch, S, -4.0, 0, 0.0, ells, budget_unit=unit)
        reach[unit] = dict(reached=[r["ell"] for r in r0 if r["status"] == "ok"], outcomes=[(r["ell"], r["status"]) for r in r0], counter={k: v for k, v in c0.items()})
        if unit == "solves":
            check("Q5_step_damping", c0["max_move"], TOL["step"], "largest observed move of any effective input per accepted sub-step (mu = -4, alpha = 0, beta = 0)")
            fails = [r for r in r0 if r["status"] not in ("ok", "unassessed")]
            flag("Q6_budget_exhaustion_declared", len(fails) == 1 and fails[0]["status"] == "budget_exhausted" and c0["solves"] == s2.SOLVE_BUDGET
                 and all(r["status"] == "unassessed" for r in r0 if r["ell"] > fails[0]["ell"]),
                 "the strict 64-solve budget ends the alpha = 0 branch with a declared status and unassessed later targets", outcomes=reach[unit]["outcomes"])
    saved = s2.DOMAIN_HALF_WIDTH; s2.DOMAIN_HALF_WIDTH = 10.0
    try:
        r7, c7 = s2.continue_branch(S, -1.0, 0, 0.0, ells)
    finally:
        s2.DOMAIN_HALF_WIDTH = saved
    f7 = [r for r in r7 if r["status"] == "out_of_domain"]
    flag("Q7_out_of_domain_declared", len(f7) == 1 and f7[0]["u_max"] > rc.I_H + 10.0 and all(r["status"] == "unassessed" for r in r7 if r["ell"] > f7[0]["ell"]),
         "a synthetic domain I_H +- 10 ends the mu = -1, alpha = 0 branch with status out_of_domain at the first crossing", outcomes=[(r["ell"], r["status"]) for r in r7])
    # Q8: the iteration limit is now resolved at call time; the executed count is recorded
    savedN = s2.NEWTON_MAX; s2.NEWTON_MAX = 2
    try:
        xbad = s2.zero_coupling_equilibrium(S, -4.0, 0.5) + 50.0
        r8, c8 = s2.continue_branch(S, -4.0, 1, 0.5, [0.003], x_start=xbad, G_start=0.0)
    finally:
        s2.NEWTON_MAX = savedN
    flag("Q8_newton_failure_declared_two_iterations", r8[0]["status"] in ("newton_not_converged", "residual_too_large") and c8.get("last_newton_iterations") == 2,
         "a 50-mV displaced start with the module limit patched to two iterations returns a declared failure after exactly two iterations "
         "(run 3's fixture exercised the eight-iteration default because the limit was bound at definition)", status=r8[0]["status"], iterations=c8.get("last_newton_iterations"))
    ra, _ = s2.continue_branch(S, 2.0, 0, 0.0, [0.003])
    savedm = S["pts"][2.0]["m"]; S["pts"][2.0]["m"] = 0.5
    try:
        rb, _ = s2.continue_branch(S, 2.0, 0, 0.0, [0.003])
    finally:
        S["pts"][2.0]["m"] = savedm
    check("Q18b_alpha0_independent_of_m", float(np.max(np.abs(ra[0]["x"] - rb[0]["x"]))) / (1 + np.max(np.abs(ra[0]["x"]))), TOL["m_independent"],
          "mu = +2, alpha = 0, ell = 0.003 equilibrium with m = 0.51467 versus m = 0.5")
    return reach


# ------------------------------------------------------------------ validity, brackets ----------
def validity_checks(S):
    with patch.object(s2, "continue_branch", return_value=([dict(status="ok", x=np.zeros(1), residual=1e-12)], dict(solves=1, substeps=1))), \
         patch.object(s2, "make_cnet", return_value=({}, {})), patch.object(s2, "homogeneous", return_value=False), \
         patch.object(s2, "spectrum", return_value=dict(lam=np.array([0.2 + 2j]), eig_residual=1e-2)):
        rec = s2.evaluate_point(S, -4.0, 1, 0.0, 1.0, np.zeros(1), 0.0)
    flag("Q22a_invalid_eigenpair_unassessed", rec["status"] == "invalid_algebra" and rec.get("x") is None, "an injected eigenpair residual of 0.01 makes the evaluation unassessed (Kaiti witness 1)", status=rec["status"])
    rows = [dict(status="ok", stable=True, G=1.0, ell=0.1, residual_ok=False), dict(status="ok", stable=False, G=2.0, ell=0.2, residual_ok=False)]
    b = s2.bracket(S, -4.0, 1, 0.0, rows, {0.1: dict(x=np.zeros(1))}, evaluate=lambda G, x, old: dict(status="ok", x=x, max_re=G - 1.5, solves=1))
    flag("Q22b_invalid_endpoints_no_bracket", b["status"] == "invalid_algebra_in_grid", "endpoints with residual_ok = False do not form a bracket (Kaiti witness 2)", status=b["status"])
    rows = [dict(status="ok", stable=True, G=1.0, ell=0.1, residual_ok=True), dict(status="ok", stable=False, G=2.0, ell=0.2, residual_ok=True)]
    calls = {"n": 0}
    def ev_invalid(G, x, old):
        calls["n"] += 1; return dict(status="invalid_algebra", solves=3, max_re=None)
    b2 = s2.bracket(S, -4.0, 1, 0.0, rows, {0.1: dict(x=np.zeros(1))}, evaluate=ev_invalid)
    flag("Q22c_invalid_midpoint_not_narrowed", b2["status"] == "invalid_evaluation_inside_bracket" and b2["G_lo"] == 1.0 and b2["G_hi"] == 2.0 and calls["n"] == 1
         and b2["bisection_solves"] == 3, "an invalid midpoint evaluation is recorded and leaves the last valid bracket unchanged, with its solves counted")
    rows3 = [dict(status="ok", stable=True, G=1.0, ell=0.1, residual_ok=True, homogeneous=True, graph_mode_ok=False), dict(status="ok", stable=False, G=2.0, ell=0.2, residual_ok=True)]
    b3 = s2.bracket(S, -4.0, 1, 0.0, rows3, {0.1: dict(x=np.zeros(1))}, evaluate=lambda G, x, old: dict(status="ok", x=x, max_re=G - 1.5, solves=1))
    flag("Q22d_graph_mode_failure_invalidates_row", b3["status"] in ("invalid_algebra_in_grid", "unstable_from_start") and not s2.row_valid(rows3[0]),
         "a homogeneous row with a failed graph-mode check is not valid algebra", status=b3["status"])
    with patch.object(s2.nfd, "jac", return_value=np.full((10, 10), np.nan)):
        cn, _ = s2.make_cnet(S, -4.0, 1, 0.0, 0.0)
        nonfinite = raises(lambda: s2.spectrum(cn, S["pts"][-4.0]["x"].repeat(82).reshape(10, 82).T.ravel()), FloatingPointError)
    flag("Q22e_nonfinite_raises", nonfinite, "a nonfinite coupled Jacobian raises FloatingPointError (the released stop rule), not a status")
    Gc = 123.456
    rows = [dict(status="ok", stable=True, G=100.0, ell=0.1, residual_ok=True), dict(status="ok", stable=False, G=200.0, ell=0.3, residual_ok=True)]
    ev = lambda G, x, old: dict(status="ok", x=np.zeros(1), max_re=G - Gc, solves=2, residual=1e-12, leading_freq_hz=40.0, damping=Gc - G)
    b = s2.bracket(S, -4.0, 1, 0.0, rows, {0.1: dict(x=np.zeros(1))}, evaluate=ev)
    flag("Q16a_bisection_brackets_root", b["status"] == "bracketed" and b["G_lo"] <= Gc <= b["G_hi"] and b["rel_width"] <= s2.BISECT_REL_WIDTH and b["evaluations"] <= s2.BISECT_MAX
         and b["bisection_solves"] == 2 * b["evaluations"] and all("leading_freq_hz" in t for t in b["trace"]),
         "synthetic max Re = G - Gc: the bracket contains Gc, width <= 1e-3 within 12 evaluations; solves and per-evaluation eigen descriptors recorded", result={k: v for k, v in b.items() if k != "trace"})
    b2 = s2.bracket(S, -4.0, 1, 0.0, rows, {0.1: dict(x=np.zeros(1))}, evaluate=lambda G, x, old: dict(status="budget_exhausted", solves=64))
    flag("Q16b_continuation_failure_not_a_crossing", b2["status"] == "continuation_failure_inside_bracket" and b2["evaluations"] == 1, "a failed evaluation inside the bracket is labeled, not treated as a crossing")
    rows3 = [dict(status="ok", stable=True, G=100.0, ell=0.1, residual_ok=True), dict(status="ok", stable=True, G=640.0, ell=0.9, residual_ok=True)]
    flag("Q16c_open_at_grid_boundary", s2.bracket(S, -4.0, 1, 0.0, rows3, {}, evaluate=ev)["status"] == "open_at_grid_boundary", "no unstable grid point leaves the bracket open")
    rows4 = [dict(status="ok", stable=True, G=100.0, ell=0.1, residual_ok=True), dict(status="budget_exhausted", G=200.0, ell=0.3, G_reached=150.0), dict(status="unassessed", G=600.0, ell=0.9)]
    b4 = s2.bracket(S, -4.0, 1, 0.0, rows4, {}, evaluate=ev)
    flag("Q16d_continuation_failure_on_grid", b4["status"] == "continuation_failure" and b4["G_last_stable"] == 100.0, "a continuation failure on the grid is reported with the last stable G")


# ------------------------------------------------------------------ transfers and comparator ----
def transfer_checks(S):
    ells = [l for l in rq.ELL_S2 if l > 0]
    out = {}; branches = {}
    for (mu, alpha, bov, ell, tag, gate) in ((-4.0, 1, 0.5, 0.3, "het_b05", True), (-4.0, 0, 0.0, 0.01, "alpha0_ell001", True), (-4.0, 0, 0.0, 0.03, "alpha0_ell003", False)):
        key = (mu, alpha, bov)
        if key not in branches:
            branches[key] = timed(f"branch_{tag}", s2.continue_branch, S, mu, alpha, bov, ells)
        res, counter = branches[key]
        c = [r for r in res if r["status"] == "ok" and r["ell"] == ell][0]
        cn, _ = s2.make_cnet(S, mu, alpha, bov, c["G"]); spec = timed("spectrum", s2.spectrum, cn, c["x"]); lead = s2.leading_modes(spec["lam"])
        margin_ok = bool(lead["damping"] >= max(s2.MIN_MARGIN_FLOOR, s2.MIN_MARGIN_FLOOR * abs(mu)))
        pd = s2.port_data(cn, c["x"]); C = s2.drive_gradient(pd); Cfd = s2.drive_gradient_fd(pd, c["x"])
        check(f"Q10_drive_gradient_fd_{tag}", float(np.max(np.abs(C - Cfd)) / np.max(np.abs(C))), TOL["drive_grad"], "analytic drive gradient C vs central finite differences")
        tc = timed("transfer_check", s2.transfer_check, pd, spec, C)
        check(f"Q9_compact_vs_full_{tag}", max(tc["normalized"].values()), TOL["transfer"], "max |T_X - T_X^full| / (1 + max |T_X^full - I|) at 0, 0.01, 0.03, 0.1, 40 Hz; absolute values saved", normalized=tc["normalized"], absolute=tc["absolute"])
        case = dict(ell=ell)
        atl = timed("atlas", s2.transfer_atlas, S, mu, case, pd, spec, lead, homogeneous_row=False); COST["atlas_n"] = COST.get("atlas_n", 0) + 1
        summ = s2.atlas_summary(atl); summ["damping"] = lead["damping"]; summ["margin_ok"] = margin_ok; out[tag] = summ
        conv = summ["iso_convergence"]["all_connected"] and summ["iso_convergence"]["all_disconnected"] and summ["gamma_convergence"]["all_connected"] and summ["gamma_convergence"]["all_disconnected"]
        if gate:
            flag(f"Q11b_quadrature_converged_{tag}", conv, "16/32/64-node band integrals converge for every connected and disconnected quantity (ISO and 30-50 Hz) at a margin-qualified equilibrium",
                 iso=summ["iso_convergence"], gamma=summ["gamma_convergence"], n_panels=summ["n_panels"], damping=lead["damping"], margin_ok=margin_ok)
            check(f"Q23c_component_closure_{tag}", max(summ["iso_band"]["closure_drive"], summ["iso_band"]["closure_bold"]), TOL["closure"],
                  "direct + local + incoming blocks (with cross terms) reproduce the integrated drive and BOLD spectra")
            flag(f"Q23d_disconnected_bold_present_{tag}", summ["iso_band"]["bold_power_ratio_median"] is not None and summ["disconnected"]["stable"],
                 "the matched disconnected BOLD band power exists through the same normalization, filter and hemodynamic transfer", ratio=summ["iso_band"]["bold_power_ratio_median"])
        else:
            DIAG.append(dict(id=f"D11_quadrature_{tag}", converged=conv, iso=summ["iso_convergence"], gamma=summ["gamma_convergence"], n_panels=summ["n_panels"],
                             damping=lead["damping"], margin_ok=margin_ok, note="not transfer-eligible in production (below the damping margin); quadrature behavior on near-critical resonances"))
        flag(f"Q15_bold_normalization_positive_{tag}", bool(np.all(pd["muX"] > 0)), "equilibrium drive means positive at every node", muX_min=float(pd["muX"].min()))
        arr = s2.atlas_arrays(atl); COST["atlas_bytes"] = max(COST.get("atlas_bytes", 0), int(sum(a.nbytes for a in arr.values())))
        if tag == "het_b05":
            pan_iso, pan_gamma = s2.atlas_panels(pd, spec["lam"])
            flag("Q25a_atlas_matches_independent_expectation", rs.schema(arr) == s2.expected_schema_atlas(82, pan_iso, pan_gamma), "the real atlas arrays match the expectation derived from the region count, the pole union (coupled and local poles) and the declared panel construction")
            out["_fixture"] = dict(S=S, mu=mu, row=dict(id="s2_mu-4_a1_b0.5_ell0.3", atlas_status="eligible", homogeneous=False), cn=cn, c=c, spec=spec, lead=lead)
    # near-DC benchmark within its scope
    res, _ = s2.continue_branch(S, -4.0, 1, 0.0, [0.003]); c = res[0]
    cn, _ = s2.make_cnet(S, -4.0, 1, 0.0, c["G"]); spec = s2.spectrum(cn, c["x"]); lead = s2.leading_modes(spec["lam"]); pd = s2.port_data(cn, c["x"])
    atl = s2.transfer_atlas(S, -4.0, dict(ell=0.003), pd, spec, lead, homogeneous_row=True)
    check("Q13_near_dc_fc_in_scope", atl["near_dc"]["fc_offdiag_max_abs_diff"], TOL["near_dc"], "max |FC_offdiag - G h0 (W + W^T)| at the homogeneous ell = 0.003 point (applicable scope)")
    atl2 = s2.transfer_atlas(S, -4.0, dict(ell=0.3), pd, spec, lead, homogeneous_row=False)
    flag("Q13b_near_dc_not_applicable_outside_scope", atl2["near_dc"]["applicable"] is False and atl2["near_dc"]["fc_offdiag_max_abs_diff"] is None, "outside the homogeneous small-coupling scope the benchmark is marked inapplicable")
    worst = 0.0
    for dt in rq.S4_STEPS:
        for f in (0.01, 0.03, 0.1):
            worst = max(worst, abs(s2.aa_discrete_gain2(f, dt) - s2.aa_response(f)) / s2.aa_response(f))
    check("Q14a_filter_discrete_vs_continuous", float(worst), TOL["filter"], "|H_aa|^2 discrete (0.25, 0.125 ms) vs continuous Butterworth at 0.01, 0.03, 0.1 Hz")
    A, B, Cc = hd.linear_matrices()
    check("Q14b_hemo_dc_gain", float(abs(hd.transfer(0.0)[0] - (-Cc @ np.linalg.solve(A, B)))), TOL["hemo"], "H_hemo(0) equals -C A^{-1} B")
    return out


def comparator_checks():
    # Kaiti's one-state witness: connected J = -1 stable, disconnected J = +1 unstable
    pd = dict(Jl=np.array([[[1.0]]]), A=np.array([[-2.0]]), r=np.ones(1), u=np.ones(1), muX=np.ones(1), W=np.ones((1, 1)), G=1.0, m=np.zeros(1), p=np.ones(1))
    spec = dict(J=np.array([[-1.0]]), lam=np.array([-1.0 + 0j]), V=np.ones((1, 1)), J_inf=1.0, eig_residual=0.0)
    with patch.multiple(s2.rc, N_STATE=1, PORT=0, K=1.0, B_GAIN=1.0, M_LOCAL=2.0):
        atl = s2.transfer_atlas({"pts": {-4.0: {"h0": 2.0}}}, -4.0, dict(ell=0.1), pd, spec, s2.leading_modes(spec["lam"]))
        summ = s2.atlas_summary(atl)
    flag("Q23a_unstable_disconnected_unassessed", (not summ["disconnected"]["stable"]) and summ["iso_band"]["drive_power_ratio_median"] is None and summ["iso_band"]["ratios_valid"] is False
         and summ["disconnected"]["stationary"].startswith("unassessed"), "an unstable disconnected comparator has no stationary power ratio or FC (Kaiti witness 6)", summary=summ["disconnected"])
    def inconsistent_disc(pd, band, pan, n, bold=False):
        N = 2; eye = np.eye(N, dtype=complex)
        return dict(drive=eye, rate=eye, drive_disc=np.full(N, float(n)), rate_disc=np.full(N, float(n)), bold=eye if bold else None, bold_disc=np.full(N, float(n)) if bold else None,
                    comp_drive={p: (eye if p[0] == p[1] else np.zeros((N, N), complex)) for p in s2.PAIRS} if bold else None,
                    comp_bold={p: (eye if p[0] == p[1] else np.zeros((N, N), complex)) for p in s2.PAIRS} if bold else None, f=np.zeros(1), w=np.zeros(1))
    with patch.object(s2, "band_integrals", side_effect=inconsistent_disc):
        q = s2.quadrature({}, np.array([-1.0 + 0j]), s2.ISO_BAND, True)
    flag("Q23b_disconnected_quadrature_assessed", q["convergence"]["all_connected"] and not q["convergence"]["all_disconnected"] and q["convergence"]["drive_disc"]["converged"] is False,
         "a doubling of the disconnected powers between 32 and 64 nodes is flagged while the connected quantities converge (Kaiti witness 7)", convergence={k: v for k, v in q["convergence"].items() if isinstance(v, dict)})


def synthetic_quadrature_checks():
    f0, hw = 0.04, 0.002
    lam = np.array([-2 * np.pi * hw + 1j * 2 * np.pi * f0, -2 * np.pi * hw - 1j * 2 * np.pi * f0, -124.0 + 0j])
    pan = s2.panels(lam, s2.ISO_BAND)
    exact = (np.arctan((0.1 - f0) / hw) - np.arctan((0.01 - f0) / hw)) / hw
    vals = {}
    for n in s2.QUAD_NODES:
        f, w = s2.gl_nodes(pan, n); vals[n] = float(np.sum(w / ((f - f0) ** 2 + hw ** 2)))
    f1, w1 = s2.gl_nodes([s2.ISO_BAND], 64); single = float(np.sum(w1 / ((f1 - f0) ** 2 + hw ** 2)))
    check("Q11a_quadrature_split_exact", abs(vals[64] - exact) / exact, TOL["quad_exact"], "64-node split Gauss-Legendre vs the arctan integral of a Lorentzian (pole at 0.04 Hz, half-width 2 mHz)",
          panels=pan, rel_errors={str(n): abs(v - exact) / exact for n, v in vals.items()}, single_panel_rel_error=abs(single - exact) / exact)
    flag("Q11c_split_improves_on_single_panel", abs(single - exact) > abs(vals[64] - exact), "the split grid beats a single panel on the same integrand")
    rng = np.random.default_rng(7)
    T = rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3)); I = T @ T.conj().T
    P = s2.real_power(I); FC = s2.fc_of(P)
    flag("Q12_real_power_and_fc", np.allclose(P, 2 * I.real) and np.allclose(FC, FC.T) and np.allclose(np.diag(FC), 1) and np.all(np.abs(FC) <= 1 + 1e-12) and np.max(np.abs(I.imag)) > 0,
         "P = 2 Re I, FC symmetric with unit diagonal and |FC| <= 1; the positive-half integral carries a nonzero imaginary part")
    many = np.array([-0.05 + 2j * np.pi * (30.5 + 0.01 * k) for k in range(600)])
    flag("Q11d_panel_cap_enforced", raises(lambda: s2.panels(many, s2.GAMMA_BAND), RuntimeError), "more than 400 required panels raises instead of integrating")


def selection_checks():
    rows5 = [dict(id="z", mu=-4.0, alpha=None, beta_over_H=0.0, ell=0.0, G=0.0, status="ok"),
             dict(id="a", mu=-4.0, alpha=1, beta_over_H=0.0, ell=0.3, G=214.0, status="ok", residual_ok=True, stable=True, margin_ok=True, damping=2.6),
             dict(id="b", mu=-4.0, alpha=1, beta_over_H=0.5, ell=0.3, G=214.0, status="ok", residual_ok=True, stable=True, margin_ok=True, damping=2.5),
             dict(id="c", mu=-4.0, alpha=1, beta_over_H=0.0, ell=0.6, G=428.0, status="ok", residual_ok=True, stable=True, margin_ok=True, damping=2.0),
             dict(id="e", mu=-4.0, alpha=1, beta_over_H=0.0, ell=0.9, G=642.0, status="ok", residual_ok=False, stable=True, margin_ok=True, damping=1.5),
             dict(id="d", mu=-4.0, alpha=0, beta_over_H=0.0, ell=0.01, G=7.1, status="ok", residual_ok=True, stable=True, margin_ok=False, damping=0.05)]
    atlas = {k: dict(transfer_check_passed=True, iso_convergence=dict(all_connected=True, all_disconnected=(k != "f")), gamma_convergence=dict(all_connected=True),
                     disconnected=dict(stable=(k != "c"))) for k in ("a", "b", "c", "d", "e")}
    sel = s2.select(rows5, atlas, -4.0)
    flag("Q17_selection_rule", sel["1"]["id"] == "a" and sel["0"]["id"] is None and "zero_coupling" in sel["0"],
         "largest admissible G with valid algebra and a stable, converged disconnected comparator; beta = 0 before 0.5; alpha = 0 keeps the zero-coupling diagnostic", selection=sel)


def manifest_checks(S):
    M = s2.manifest(S)
    comp = {mu: S["pts"][mu]["m_provenance"] for mu in rc.MU}
    flag("Q18a_manifest_180_distinct", len(M) == 180 and len({c["id"] for c in M}) == 180 and all(np.isfinite(c["G"]) for c in M), "180 distinct cases with numeric G")
    flag("Q18c_compensation_values", all(abs(comp[mu]["m"] - v) <= 1e-12 for mu, v in s2.M_ACCEPTED.items()) and abs(comp[1.0]["m"] - 0.5056537417222748) <= 1e-12,
         "m(-4), m(+4), m(+2) equal Kaiti's accepted values; m(+1) equals the T05 qualified mean", m={str(k): v["m"] for k, v in comp.items()})
    flag("Q18d_plus2_exception_explicit", comp[2.0]["provenance"] == s2.PLUS2_TAG and comp[2.0]["t05_native_qualified"] is False and len(comp[2.0]["missing_probes"]) == 4
         and all(c["m_provenance"] == s2.PLUS2_TAG and c["t05_native_qualified"] is False for c in M if c["mu"] == 2.0), "the +2 cases carry the post hoc tag beside the retained T05 flag and the four missing probes", plus2=comp[2.0])
    alt = copy.deepcopy(M); alt[0]["beta"] += 123.0
    dup = copy.deepcopy(M); dup[1] = copy.deepcopy(dup[0])
    short = copy.deepcopy(M)[:-1]
    extra = copy.deepcopy(M); extra[3]["extra_field"] = 1
    rounding = copy.deepcopy(M); rounding[7]["G"] *= (1 + 1e-14)
    flag("Q24_manifest_complete_binding", bool(s2.manifest_mismatches(alt, M)) and bool(s2.manifest_mismatches(dup, M)) and bool(s2.manifest_mismatches(short, M))
         and bool(s2.manifest_mismatches(extra, M)) and not s2.manifest_mismatches(copy.deepcopy(M), M) and not s2.manifest_mismatches(rounding, M),
         "beta +123, a duplicate, a missing case and an extra field are refused; an identical manifest and a 1e-14 float rounding pass (Kaiti witness 3)",
         beta_change=s2.manifest_mismatches(alt, M)[:1])
    return M


def store_and_guard_checks(S, fixture):
    tmp = tempfile.mkdtemp(prefix="r1_s2_")
    try:
        res, _ = s2.continue_branch(S, -4.0, 1, 0.0, [0.003]); c = res[0]; cn, _ = s2.make_cnet(S, -4.0, 1, 0.0, c["G"])
        row, arrays, spec, lead = s2.equilibrium_record(S, -4.0, 1, 0.0, c, cn)
        flag("Q19a_record_schema", rs.schema(arrays) == s2.expected_schema_eq() and row["valid"] and row["atlas_status"] == "eligible", "equilibrium archive arrays match the expected schema; the row is valid and eligible")
        base = os.path.join(tmp, "rec"); ident = dict(case="synthetic", G=c["G"]); meta = dict(case=dict(G=c["G"]), pins={})
        rs.save_archive(base, ident, arrays, s2.expected_schema_eq(), meta, meta)
        _, back = rs.load_archive(base, ident, s2.expected_schema_eq(), meta)
        flag("Q19b_roundtrip", all(np.array_equal(back[k], arrays[k]) for k in arrays), "reload returns identical arrays")
        flag("Q19c_overwrite_refused", raises(lambda: rs.save_archive(base, ident, arrays, s2.expected_schema_eq(), meta, meta), FileExistsError), "a second save to the same base is refused")
        # Q25: atlas contract end to end on a real eligible equilibrium, then corruptions
        fx = fixture; by_id = {fx["row"]["id"]: dict(G=fx["c"]["G"], ell=0.3, mu=-4.0, alpha=1, beta_over_H=0.5, id=fx["row"]["id"], m_provenance="x")}
        out_dir = os.path.join(tmp, "atl"); st = {"alloc": 0, "atlases": 0}; atlas = {}
        t0 = time.time(); s2._atlas(fx["S"], fx["mu"], fx["row"], fx["cn"], fx["c"], fx["spec"], fx["lead"], atlas, out_dir, "synthetic", {"p": "1"}, by_id, st); COST["atlas_end_to_end"] = time.time() - t0
        base = os.path.join(out_dir, "atlas", fx["row"]["id"]); rec = json.load(open(base + ".json")); summ = atlas[fx["row"]["id"]]
        pan_iso, pan_gamma = s2.atlas_panels(s2.port_data(fx["cn"], fx["c"]["x"]), fx["spec"]["lam"])
        expected = s2.expected_schema_atlas(82, pan_iso, pan_gamma); ident = dict(case=fx["row"]["id"] + "_atlas", release="37d2cc7", acceptance="synthetic", G=fx["c"]["G"])
        emeta = dict(case=by_id[fx["row"]["id"]], pins={"p": "1"}, n_panels=dict(iso=len(pan_iso), gamma=len(pan_gamma)))
        clean = {k: v for k, v in summ.items() if k not in ("npz_sha256", "summary_sha256", "archive")}
        ok_verify = s2.verify_atlas(base, ident, expected, emeta, clean) is not None
        wrong_shape = raises(lambda: rs.save_archive(os.path.join(tmp, "w1"), ident, {"TX_0.0": np.ones(1)}, expected, emeta, emeta), ValueError)
        arr = dict(np.load(base + ".npz")); missing = {k: v for k, v in arr.items() if k != "iso_comp_drive_direct_local"}
        missing_refused = raises(lambda: rs.save_archive(os.path.join(tmp, "w2"), ident, missing, expected, emeta, emeta), ValueError)
        grid_refused = raises(lambda: rs.save_archive(os.path.join(tmp, "w3"), ident, arr, s2.expected_schema_atlas(82, pan_iso + [(0.05, 0.06)], pan_gamma), emeta, emeta), ValueError)
        side = json.load(open(base + ".json")); side["meta"]["summary"]["transfer_check_passed"] = not side["meta"]["summary"]["transfer_check_passed"]
        alt_json = os.path.join(tmp, "alt"); shutil.copy(base + ".npz", alt_json + ".npz"); json.dump(side, open(alt_json + ".json", "w"), indent=1)
        summary_refused = raises(lambda: s2.verify_atlas(alt_json, ident, expected, emeta, clean), ValueError)
        cor = os.path.join(tmp, "cor"); shutil.copy(base + ".json", cor + ".json")
        data = bytearray(open(base + ".npz", "rb").read()); data[len(data) // 2] ^= 0xFF; open(cor + ".npz", "wb").write(bytes(data))
        corrupt_refused = raises(lambda: s2.verify_atlas(cor, ident, expected, emeta, clean), (ValueError, OSError, Exception))
        flag("Q25b_atlas_contract_refusals", ok_verify and wrong_shape and missing_refused and grid_refused and summary_refused and corrupt_refused,
             "the real atlas verifies; a one-element TX_0.0, a missing component block, a changed panel grid, an altered sidecar summary and a corrupted archive are refused (Kaiti witness 4)",
             verify=ok_verify, wrong_shape=wrong_shape, missing=missing_refused, grid=grid_refused, summary=summary_refused, corrupt=corrupt_refused,
             n_arrays=len(arr), bytes=os.path.getsize(base + ".npz"))
        COST["atlas_bytes_on_disk"] = os.path.getsize(base + ".npz") + os.path.getsize(base + ".json")
        # Q21/Q26: launch guards and closure accounting
        M = s2.manifest(S); bad = copy.deepcopy(M); bad[0]["beta"] += 123.0
        caps = dict(processing_s=21600, elapsed_s=14400, summary_reserve_s=1800, rss_bytes=36e9, output_bytes=8e9, scratch_bytes=24e9, workers=2)
        r = s2.launch(caps, os.path.join(tmp, "l1.json"), bad, lambda: {"a": "1"}, "synthetic", out_dir=os.path.join(tmp, "s2a"))
        L1 = rs.Ledger(os.path.join(tmp, "l1.json")); disk = rs.dir_bytes(os.path.join(tmp, "s2a"))
        flag("Q21a_manifest_mismatch_refused", r["status"] == "failed" and "manifest differs" in (r["error"] or "") and not os.path.exists(os.path.join(tmp, "s2a", "records")),
             "launch with a changed accepted beta fails before any record (Kaiti witness 3)", error=(r["error"] or "")[:160])
        flag("Q26a_closure_bytes_charged", L1.output_bytes() == disk and any(x.get("job") == "stage2_closure_bytes" for x in L1.rows),
             "the ledger charges every byte on disk including the closing launch record (Kaiti witness 5)", charged=L1.output_bytes(), on_disk=disk)
        state = {"p": {"a": "1"}}
        def pins_fn():
            state["p"] = {"a": "2"} if state.get("flip") else state["p"]; state["flip"] = True; return state["p"]
        r2 = s2.launch(caps, os.path.join(tmp, "l2.json"), M, pins_fn, "synthetic", out_dir=os.path.join(tmp, "s2b"))
        flag("Q21b_pin_change_refused", r2["status"] == "failed" and "pin mismatch" in (r2["error"] or ""), "a pin change between the first and second read stops the launch", error=(r2["error"] or "")[:120])
        L2 = rs.Ledger(os.path.join(tmp, "l2.json"))
        flag("Q21c_failure_accounted", any(x.get("kind") == "job_failed" for x in L2.rows) and any(x.get("kind") == "stage_interval" and x.get("stage") == 2 for x in L2.rows),
             "the failed launch charged a job_failed row and closed its stage interval")
        calls = []
        saved = s2.TICK; s2.TICK = lambda where: calls.append(where)
        try:
            s2.quadrature(fx_pd := s2.port_data(fx["cn"], fx["c"]["x"]), fx["spec"]["lam"], s2.ISO_BAND, bold=False)
        finally:
            s2.TICK = saved
        flag("Q26b_cap_hook_within_quadrature", len(calls) == 3, "the cap check hook fires after each quadrature grid (16, 32, 64)", calls=calls)
        tiny = dict(caps, processing_s=1.0)
        r3 = s2.launch(tiny, os.path.join(tmp, "l3.json"), M, lambda: {"a": "1"}, "synthetic", out_dir=os.path.join(tmp, "s2c"))
        flag("Q26c_cap_refusal_before_work", r3["status"] == "failed" and "cap" in (r3["error"] or ""), "a one-second processing cap stops the launch at its first prospective check", error=(r3["error"] or "")[:100])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def real_bracket(S):
    ells = [l for l in rq.ELL_S2 if l > 0]
    res, counter = s2.continue_branch(S, -1.0, 1, 0.0, ells); rows = []; eqs = {}
    x0 = s2.zero_coupling_equilibrium(S, -1.0, 0.0); cn0, _ = s2.make_cnet(S, -1.0, None, 0.0, 0.0)
    r0, _ = s2.scaled_residual(cn0, x0); u0, rr0 = s2.effective_input(cn0, x0)
    c0 = dict(ell=0.0, G=0.0, status="ok", x=x0, u=u0, r=rr0, p=cn0["par"].copy(), residual=r0, solves=0, substeps=0)
    row0, _, _, _ = s2.equilibrium_record(S, -1.0, None, 0.0, c0, cn0); rows.append(row0); eqs[0.0] = c0
    for c in res:
        if c["status"] != "ok":
            rows.append(dict(status=c["status"], G=c["G"], ell=c["ell"])); continue
        cn, _ = s2.make_cnet(S, -1.0, 1, 0.0, c["G"]); row, _, _, _ = s2.equilibrium_record(S, -1.0, 1, 0.0, c, cn); rows.append(row); eqs[c["ell"]] = c
    t0 = time.time(); b = s2.bracket(S, -1.0, 1, 0.0, rows, eqs); COST["bracket"] = time.time() - t0
    flag("Q16e_real_bracket_well_formed", b["status"] == "bracketed" and b["converged"] and b["evaluations"] <= s2.BISECT_MAX and all(r["valid"] for r in rows if r["status"] == "ok")
         and all(t.get("leading_gamma_freq_hz") is not None for t in b["trace"] if t["status"] == "ok"),
         "the real mu = -1 homogeneous branch (all rows valid) yields a converged bracket with eigen descriptors at every evaluation",
         stability=[(r.get("ell"), r.get("stable"), r.get("max_re"), r.get("leading_freq_hz")) for r in rows], result={k: v for k, v in b.items() if k != "trace"},
         trace_last=b["trace"][-1] if b["trace"] else None)
    return b, rows


# ------------------------------------------------------------------ forecast ----------------------
def forecast(S, reach, stage0d_s, carry):
    n_eq = 180
    per_mu_neg = len(rq.BETAS) * (1 + (len(rq.ELL_S2) - 1) + len(reach["solves"]["reached"]))
    n_atlas = 3 * per_mu_neg
    branch_s = max(COST.get("branch_homogeneous", 0), COST.get("branch_het_b05", 0), COST.get("branch_alpha0_solves", 0))
    spectrum_s = COST["spectrum"] / max(1, COST.get("spectrum_n", 1))
    atlas_s = max(COST["atlas"] / max(1, COST.get("atlas_n", 1)), COST.get("atlas_end_to_end", 0.0))
    panel_bound_s = s2.MAX_PANELS * 64 * 2 * 0.0015            # sensitivity estimate per atlas: 400 panels x 64 nodes x two bands x one transfer solve (finest grid only)
    bis = rq.stage2_counts()["bisections_max"] * (branch_s + spectrum_s)
    stage2 = 24 * branch_s + n_eq * (spectrum_s + 0.3) + n_atlas * atlas_s + bis + 90.0
    stage2 *= 1.2
    out_bytes = n_eq * 0.25e6 + n_atlas * COST["atlas_bytes_on_disk"] * 1.1 + 8e6
    carry_s = carry["processing_s"]; carry_el = carry["elapsed_s"]
    proc = carry_s + stage0d_s + stage2 + PREV["stage3_s"] + PREV["stage4_s"] + PREV["summary_reserve_s"]
    elapsed = carry_el + stage0d_s + stage2 + PREV["stage34_elapsed_s"]
    return dict(stage2_s=stage2, stage2_panel_sensitivity_400_s=n_atlas * panel_bound_s,
                stage2_panel_sensitivity_note="sensitivity estimate, not a worst-case bound: finest grid only (omits the 16/32 grids) and assumes all 66 atlases; admission is Kaiti's from measured costs",
                stage2_output_bytes=out_bytes, n_equilibria=n_eq, n_atlas_forecast=n_atlas,
                unit_costs=dict(branch_s=branch_s, spectrum_s=spectrum_s, atlas_s=atlas_s, bracket_measured_s=COST.get("bracket"), atlas_bytes=COST["atlas_bytes_on_disk"]),
                bisection_bound_s=bis, stage0d_run4_s=stage0d_s, carry_processing_s=carry_s, carry_elapsed_s=carry_el, carry_output_bytes=carry["output_bytes"],
                processing_total_s=proc, elapsed_total_s=elapsed, previous=PREV,
                fits=dict(stage2=stage2 <= s2.STAGE_CAP_S, processing=proc <= 21600, elapsed=elapsed <= 14400, output=out_bytes <= 8e9),
                stage2_with_panel_sensitivity_s=stage2 + n_atlas * panel_bound_s,
                assumptions="unit costs measured here (+20%); alpha = 0 reach from the strict budget; all reached, valid, stable subcritical equilibria assumed margin-qualified; "
                            "component arrays and comparator checks included in the measured atlas cost and bytes; worst-case panel bound reported separately; "
                            "Stage-3/4 estimates unchanged from stage0b; carry = Stage-1 ledger totals + 2 s audit + 2 s review + all Stage-0d attempts + 180 s ad hoc reservation")


# ------------------------------------------------------------------ main --------------------------
def main():
    t_start = time.time(); threads = rs.enforce_threads(); p0 = pins()
    os.makedirs(OUT, exist_ok=False)
    S = timed("setup", s2.setup)
    reach = equilibrium_checks(S); COST["spectrum_n"] = 4
    validity_checks(S)
    atlases = transfer_checks(S); fixture = atlases.pop("_fixture")
    comparator_checks()
    synthetic_quadrature_checks()
    selection_checks()
    M = manifest_checks(S)
    store_and_guard_checks(S, fixture)
    b, rows = real_bracket(S)
    carry = s2.carry_plan(STAGE0D_ATTEMPTS)
    flag("Q26d_carry_plan_complete", {r["job"] for r in carry["rows"] if r["kind"] in ("job_done", "job_failed")} >= {"stage1_ledger_carry", "stage1_results_audit_charge", "stage2_review_witnesses_charge",
         "stage0d_run1_preflight4", "stage0d_run2_preflight4", "stage0d_run3_preflight4", "stage2_adhoc_diagnostics_reservation"} and carry["processing_s"] > 611.5 + 4 + 55,
         "the Stage-2 ledger carry seeds the immutable Stage-1 totals, both review charges, every Stage-0d attempt and the ad hoc reservation", processing_s=carry["processing_s"], elapsed_s=carry["elapsed_s"])
    flag("P0_pins_unchanged", pins() == p0, "all source, input and predecessor hashes equal before and after")
    stage0d_s = time.time() - t_start
    fc = forecast(S, reach, stage0d_s, carry)
    rec = dict(release="37d2cc7", code_commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=rc.ROOT).stdout.strip(),
               code_dirty=bool(subprocess.run(["git", "status", "--porcelain", "manuscript/code/ping"], capture_output=True, text=True, cwd=rc.ROOT).stdout.strip()),
               threads=threads, tolerances=TOL, simulated=dict(native_82=0.0, linear_82=0.0, isolated=0.0), checks=LEDGER, n_checks=len(LEDGER),
               n_failed=sum(not c["passed"] for c in LEDGER), pass_all=all(c["passed"] for c in LEDGER), stage2_manifest=M,
               compensation={str(mu): S["pts"][mu]["m_provenance"] for mu in rc.MU}, predecessors=S["predecessors"], selected_stage1=S["selected"],
               budget_reach_diagnostic=reach, real_bracket={k: v for k, v in b.items()}, atlas_summaries=atlases, diagnostics=DIAG, costs=COST,
               ledger_carry_plan=carry, stage0d_attempts=STAGE0D_ATTEMPTS, forecast=fc, pins=p0,
               environment=dict(python=sys.version, numpy=np.__version__), cost=dict(wall_s=stage0d_s, rss_bytes=rs.rss_bytes()))
    with open(os.path.join(OUT, "stage0d_preflight.json"), "x") as fh:
        json.dump(rec, fh, indent=1, allow_nan=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps(dict(n_checks=rec["n_checks"], n_failed=rec["n_failed"], pass_all=rec["pass_all"], wall_s=stage0d_s, forecast=fc["fits"], stage2_s=fc["stage2_s"]), indent=1))
    for c in LEDGER:
        if not c["passed"]:
            print("FAILED", c["id"], c["value"], c["tolerance"], c["formula"])
    return 0 if rec["pass_all"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
