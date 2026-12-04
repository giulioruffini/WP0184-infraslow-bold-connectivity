"""TN0486 R1 Stage 3 (T03): brief paired native network trajectories, matched disconnected controls, subcritical returns.

Specification "Stage 3" of R1_specification_draft.md (release 37d2cc7), Klaus's design note stage3_design.md (64ac3fd),
Kaiti's clarification R1_stage3_design_clarification.md (b4bbf63) and the repairs of her implementation review
R1_stage3_implementation_review.md (4a6507f). Pinned predecessors: the Stage-1 and Stage-2 outputs and acceptances,
Kaiti's Stage-2 results review and audit. NOT launched by this file; `launch` requires Kaiti's recorded Stage-3
acceptance and her pinned entry point.

Frozen conventions
  Autonomous   at the Stage-1 positive parent I_+4: alpha in {0, 1} x beta/beta_H in {0, 0.5} x ell in {0.003, 0.01, 0.03}
               x IC keys {1401, 1402} x dt in {0.25, 0.125} ms; T = 300 s; windows [100, 200) and [200, 300);
               normalization [100, 300). 48 records. G = ell / h0(I_+4), m = m_+4 (T05 complete-cycle mean).
  Initial state per (beta, IC): I_init,i = I_+4 + beta rho_i; continued isolated equilibrium x*_i, critical modes (q_i, p_i,
               lam_i) at I_init,i; radius R_i^2 = -Re lam_i / Re c1_H (Hopf-frozen cubic coefficient); PCG64(key) draws
               in fixed node order, phases theta_i ~ U[0, 2 pi) first, radius factors a_i ~ U[0.8, 1.2] second;
               z_i = a_i R_i exp(i theta_i); x_i = x*_i + 2 Re(q_i z_i) + h11_H |z_i|^2 + Re(h20_H z_i^2) (quadratic map,
               Hopf-frozen h11, h20 labeled). The same physical state serves every G, alpha, step and matched control at that
               receptor condition. A failed continuation or nonpositive radius leaves the case unlaunched. The exact arrays
               (states, charts, inputs, subcritical vectors, perturbations) are archived in the setup record, bound to the
               manifest by their hashes.
  Projection   per node, the fixed chart (x*_i, p_i) of the initialization, the same across G, alpha, step and control; a
               diagnostic projection, not a normal-form coordinate; never recentered after a trajectory.
  Records      filtered physical rate (0.5 ms) and modal projection (1 ms) and the raw P2 rate at every step to scratch;
               delivered-input accumulators per window (their centered RMS is the centered RMS of the transmitted
               G sum_j W_ij r_j at native cadence, because the tonic and compensation terms are constant); range counters
               online. Permanent archives keep the sufficient statistics: band coefficients, total variances and inherited
               low-band flags (band power below 1e-8 of the variance or nonpositive; BOLD takes the drive flag or a
               nonpositive BOLD power, as network82_auto.stats_from_coeffs) of
               rate, drive and BOLD at both cadences, raw window statistics, interpolated crossing times, OLS residuals,
               both frequency estimates with their shared endpoints and endpoint phases, reasons for unassessed carriers,
               validity runs, PLV, Kuramoto, delivered-input statistics, mu_eff with span labels, states, filter states,
               counters, raw file sizes and hashes. Scratch is retired only after the archives of a step pair validate; it is
               kept after any failed observation or archive check.
  Numerics     per signal, window and node: timestep power status |P_c - P_f| / P_f <= 0.01 (fine denominator), cadence
               power status |P_0.5 - P_1| / P_0.5 <= 0.01 (native denominator), both unassessed when both arms are
               screened (low-band flag) and failed when the flags differ; FC per eligible edge |dFC| <= 0.01; S = sqrt(P)
               against 10 (E_step + E_cadence + E_const), unassessed when any component is missing; carrier step
               discrepancy <= 0.005 Hz; rate mean and RMS discrepancy <= 1 percent for regime and effect decisions.
               Physical eligibility: no negative or above-maximum rate counter in the record.
  Regime       a node passes a window when it is physically eligible, its unfiltered centered RMS >= 1e-4 s^-1 and above
               ten times its step discrepancy, and its crossing carrier (>= 100 periods, phase cross-check 0.005 Hz) lies
               in 30-50 Hz at both steps with step discrepancies within the limits; a setting passes with >= 78 nodes in
               both windows, both ICs and both steps.
  Controls     per alpha, passing settings ordered by G then beta; the first two with a resolved incoming fluctuation
               (native delivered-input centered RMS positive and above ten times its step discrepancy in >= 8 common
               nodes across windows, ICs and steps) receive matched disconnected controls: per record the mean delivered
               input over [100, 300) at that step is frozen as the constant total input of an uncoupled run with the same
               initial state, duration and step, in field and drive. Selection uses neural, raw-rate and incoming criteria
               only, never BOLD eligibility; identities and masks are persisted before any control runs.
  Effect       in >= 8 common regions, with the same effect type at both steps, both windows and both ICs: connected versus
               control centered raw-rate RMS differs by >= 5 percent of the connected value, or carrier frequency by
               >= 0.01 Hz, at each step, each arm numerically eligible there, and each effect above ten times the summed
               step discrepancies of the two arms. Raw effect size, resolution and eligibility are kept apart.
  Subcritical  at the two Stage-2 selected settings: per node the local critical vector q_i (normal_form.critical_modes
               convention, eigenpair residual recorded) at the actual coupled equilibrium x*_i and delivered input u_i;
               dx_i = 2 Re(q_i A exp(i theta_i)), theta_i the PCG64(key) phase draw, A = 0.001 R_+1 (1401) or 0.3 R_+1
               (1402); identical physical state in the connected and disconnected arms (constant total inputs u_i) at both
               steps; T = max(20, 20/d) capped at 200 s with d from the coupled spectrum. Return: per-node state deviation
               norm (original coordinates) normalized at t = 0, states on a common 1-ms grid over the last 10 percent plus
               t = 0 (sampled maxima); rate reference = max |r_i - r*_i| in the first 0.1 s at each step with the exact
               t = 0 deviation kept separately; pass when the tail maxima fall below 1 percent of the references at both
               steps and the threshold exceeds ten times the tail discrepancy; otherwise fail (resolved) or unassessed
               (unresolved). The tail discrepancy is the difference of sampled maxima between steps, not the sampled
               maximum of the aligned difference; the criterion is the frozen tail-maximum test, not a pathwise bound.
               Interaction: on the recorded timestamps t <= min(20, 5/d), RMS(r_conn - r_disc) / RMS(r_conn - r*) >= 0.05
               at both steps and above ten times the summed, time-aligned step discrepancies of the two arms with the
               same normalization, in >= 8 regions common to both perturbations. The Stage-2 coupled-Jacobian response of
               the setting is carried beside it with its provenance; the ratio is not that certificate.
"""
import csv, hashlib, json, os, time
import numpy as np
import nodes, normal_form as nf, noise_compare as nc, network82_auto as au
import r1_core as rc, r1_observe as ro, r1_queue as rq, r1_store as rs

OUT = os.path.join(rc.OUT, "stage3")
SCRATCH = os.path.join(rc.SCRATCH, "stage3")
T_AUTO = 300.0
WINDOWS = ((100.0, 200.0), (200.0, 300.0))
NORM = (100.0, 300.0)
SEGMENT_S = 10.0
TAIL_GRID_S = 1e-3
RMS_FLOOR = 1e-4
RESOLVE_FACTOR = 10.0
REGIME_NODES = 78
EFFECT_NODES = 8
EFFECT_RMS_REL = 0.05
EFFECT_FREQ_HZ = 0.01
CARRIER_BAND = (30.0, 50.0)
STEP_FREQ_HZ = 0.005
STEP_REL = 0.01
POWER_REL = 0.01
FC_ABS = 0.01
LOW_FRACTION = 1e-8                            # inherited screen: band power / total variance (network_checkpoint)
LOCK_PLV = 0.95
LOCK_FRACTION = 0.95
RETURN_FRACTION = 0.01
RETURN_RATE_WINDOW_S = 0.1
INTERACTION_REL = 0.05
DOMAIN_HALF_WIDTH = 80.0
MAX_CONTROLS_PER_ALPHA = 2
AMP = {1401: 0.001, 1402: 0.3}
SIGNALS = ("rate", "drive", "bold")
STATUS = {"pass": 0, "fail": 1, "unassessed": 2}
CARRIER_REASONS = {"ok": 0, "empty or nonfinite window": 1, "too few crossings": 2, "ambiguous crossing sequence": 3,
                   "modal phase not valid throughout the crossing interval": 4, "nonfinite phase cross-check": 5, "crossing and phase frequencies disagree": 6, "other": 7}
PRED = dict(t05="notes/2026-10-17_klaus_R1/stage1/T05_local_validity.json",
            s1_manifest="notes/2026-10-17_klaus_R1/stage1/stage1_manifest.json",
            s2_regime="notes/2026-10-17_klaus_R1/stage2/T03_regime_map.json",
            s2_selection="notes/2026-10-17_klaus_R1/stage2/T04_selection.json",
            s2_atlas="notes/2026-10-17_klaus_R1/stage2/T04_transfer_atlas.json",
            s2_launch="notes/2026-10-17_klaus_R1/stage2/stage2_launch_record.json",
            s2_ledger="notes/2026-10-17_klaus_R1/R1_stage2_processing_ledger.json",
            s2_receipt="notes/2026-10-17_klaus_R1/stage2_wrapper_receipt.json",
            s2_acceptance="notes/2026-10-17_kaiti_campaign_review/R1_stage2_acceptance.json",
            s2_review="notes/2026-10-17_kaiti_campaign_review/R1_stage2_results_review.md",
            s2_audit="notes/2026-10-17_kaiti_campaign_review/R1_stage2_results_audit.json",
            s3_clarification="notes/2026-10-17_kaiti_campaign_review/R1_stage3_design_clarification.md",
            s3_review="notes/2026-10-17_kaiti_campaign_review/R1_stage3_implementation_review.md",
            s3_witnesses="notes/2026-10-17_kaiti_campaign_review/R1_stage3_review_witnesses.json",
            s3_design="notes/2026-10-17_klaus_R1/stage3_design.md")
TICK = None


class ScientificFailure(Exception):
    """A finite scientific or observation failure of one case: recorded, the case excluded, other cases continue."""


def tick(where):
    if TICK is not None:
        TICK(where)


# ------------------------------------------------------------------ setup --------------------------
def predecessor_pins():
    p = {k: rc.sha(os.path.join(rc.ROOT, rel)) for k, rel in PRED.items()}
    sel = json.load(open(os.path.join(rc.ROOT, PRED["s2_selection"])))["selection"]
    for a, v in sel.items():
        if v.get("id"):
            for ext in (".npz", ".json"):
                p[f"s2_record_alpha{a}{ext}"] = rc.sha(os.path.join(rc.ROOT, f"notes/2026-10-17_klaus_R1/stage2/records/{v['id']}{ext}"))
    return p


def setup():
    """Parents, network, the Stage-2 selected equilibria and their Stage-2 transfer summaries (provenance carried)."""
    t05 = json.load(open(os.path.join(rc.ROOT, PRED["t05"])))
    sel = json.load(open(os.path.join(rc.ROOT, PRED["s2_selection"])))["selection"]
    regime = {r["id"]: r for r in json.load(open(os.path.join(rc.ROOT, PRED["s2_regime"])))["rows"]}
    atlas = json.load(open(os.path.join(rc.ROOT, PRED["s2_atlas"])))["atlas"]
    hc = rc.hopf_coefficients(); lad = rc.ladder(); net = rc.network()
    mu_pos = float(t05["decision"]["selected_positive"]); mu_neg = float(t05["decision"]["selected_negative"])
    row = t05["decision"]["table"][str(mu_pos)]
    if row["native_qualified"] is not True or row.get("compensation_mean") is None:
        raise RuntimeError("the positive parent is not a qualified Stage-1 cycle")
    I_pos = lad[mu_pos]; lp = rc.local_point(I_pos, hc["x_H"])
    parent = dict(mu=mu_pos, I=I_pos, m=float(row["compensation_mean"]), h0=lp["h0"], beta_H=rc.beta_H(I_pos, net["rho"]), m_provenance="T05 complete-cycle mean (qualified)")
    R1 = float(np.sqrt(-1.0 / hc["c1"].real))
    sub = {}
    for a in ("0", "1"):
        v = sel[a]
        if not v.get("id"):
            sub[a] = None; continue
        z = np.load(os.path.join(rc.ROOT, f"notes/2026-10-17_klaus_R1/stage2/records/{v['id']}.npz"))
        r2 = regime[v["id"]]; d = float(-np.max(z["lam"].real)); at = atlas.get(v["id"], {})
        sub[a] = dict(id=v["id"], alpha=int(a), beta_over_H=r2["beta_over_H"], ell=r2["ell"], G=float(r2["G"]), mu=mu_neg, I=lad[mu_neg], x=z["x"].copy(), u=z["u"].copy(),
                      r=z["r"].copy(), p=z["p"].copy(), lam=z["lam"].copy(), damping=d, T=float(min(max(20.0, 20.0 / d), 200.0)), early=float(min(20.0, 5.0 / d)),
                      m=float(t05["decision"]["table"][str(mu_neg)]["equilibrium_rate"]),
                      stage2_response=dict(source=PRED["s2_atlas"], at_freq={f: {k: at["at_freq"][f][k] for k in ("offdiag_max", "offdiag_fro", "sv_max")} for f in at.get("at_freq", {})},
                                           iso_fc_offdiag_mean=at.get("iso_band", {}).get("drive_fc_offdiag_mean"), transfer_check_passed=at.get("transfer_check_passed"),
                                           note="independently measured coupled-Jacobian interregional response of this setting (Stage 2); not derived from the interaction ratio"))
    return dict(hc=hc, net=net, parent=parent, R1=R1, sub=sub, tested_inputs=np.array([lad[m] for m in rc.MU]), predecessors=predecessor_pins())


def chart(S, bov):
    P = S["parent"]; net = S["net"]; hc = S["hc"]; N = net["N"]
    beta = bov * P["beta_H"]; I_init = P["I"] + beta * net["rho"]
    xs = np.zeros((N, 10)); q = np.zeros((N, 10), complex); p = np.zeros((N, 10), complex); lam = np.zeros(N, complex); R = np.zeros(N); bad = []
    for i in range(N):
        try:
            lp = rc.local_point(float(I_init[i]), hc["x_H"])
        except Exception as e:
            bad.append((i, repr(e))); continue
        xs[i] = lp["x"]; q[i] = lp["q"]; p[i] = lp["p"]; lam[i] = lp["lam"]
        R2 = -lp["lam"].real / hc["c1"].real
        if not (np.isfinite(R2) and R2 > 0):
            bad.append((i, f"nonpositive predicted radius {R2}")); continue
        R[i] = np.sqrt(R2)
    return dict(beta_over_H=bov, beta=float(beta), I_init=I_init, x_star=xs, q=q, p=p, lam=lam, R=R, unavailable=bad,
                coefficients="Hopf-frozen h11_H, h20_H, c1_H (accelerated); continued x*, q, p, lam at I_init")


def draws(key, N):
    rng = np.random.Generator(np.random.PCG64(int(key)))
    theta = rng.uniform(0.0, 2 * np.pi, N); fac = rng.uniform(0.8, 1.2, N)
    return theta, fac


def initial_state(S, ch, key):
    theta, fac = draws(key, S["net"]["N"]); hc = S["hc"]
    z = fac * ch["R"] * np.exp(1j * theta)
    x0 = ch["x_star"] + 2 * np.real(ch["q"] * z[:, None]) + np.real(hc["h11"])[None, :] * (np.abs(z) ** 2)[:, None] + np.real(hc["h20"][None, :] * (z ** 2)[:, None])
    return x0, z, theta, fac


def sha_arr(a):
    return rc.sha_bytes(np.ascontiguousarray(a).tobytes())


def chart_sha(ch):
    return sha_arr(np.concatenate([ch["x_star"].ravel(), ch["p"].view(float).ravel()]))


# ------------------------------------------------------------------ manifest -----------------------
def auto_id(alpha, bov, ell, ic, dt):
    return f"s3_auto_a{alpha}_b{bov:g}_ell{ell:g}_ic{ic}_dt{dt * 1e3:g}ms"


def control_id(alpha, bov, ell, ic, dt):
    return f"s3_ctrl_a{alpha}_b{bov:g}_ell{ell:g}_ic{ic}_dt{dt * 1e3:g}ms"


def sub_id(alpha, ic, arm, dt):
    return f"s3_sub_a{alpha}_ic{ic}_{arm}_dt{dt * 1e3:g}ms"


def perturbation(S, s):
    """Local critical vectors at the actual coupled equilibrium and delivered input; distributed displacement per IC key."""
    N = S["net"]["N"]; X = s["x"].reshape(N, 10); fast = rc.accelerated()
    q = np.zeros((N, 10), complex); lam = np.zeros(N, complex); p = np.zeros((N, 10), complex); res = np.zeros(N)
    for i in range(N):
        m = nf.critical_modes(fast, float(s["u"][i]), X[i])
        q[i], lam[i], p[i] = m["q"], m["lam"], m["p"]
        J = m["J"]; res[i] = np.linalg.norm(J @ m["q"] - m["lam"] * m["q"]) / ((np.max(np.sum(np.abs(J), 1)) + abs(m["lam"])) * np.linalg.norm(m["q"]))
    dx = {}; theta = {}
    for ic in rq.IC_S3:
        th, _ = draws(ic, N); A = AMP[ic] * S["R1"]; theta[ic] = th
        dx[ic] = 2 * np.real(q * (A * np.exp(1j * th))[:, None])
    return dict(q=q, lam=lam, p=p, eig_residual=res, eig_residual_max=float(res.max()), dx=dx, theta=theta, rate_star=s["r"], x_star=X)


def manifest(S):
    """Exact cases with pinned initial states and charts; control slots until the autonomous selection fills them. The
    private `_setup` entry holds the exact arrays for the setup archive."""
    P = S["parent"]; net = S["net"]; charts = {bov: chart(S, bov) for bov in rq.BETAS}
    auto, ics = [], {}
    for bov in rq.BETAS:
        ch = charts[bov]
        for ic in rq.IC_S3:
            if ch["unavailable"]:
                ics[(bov, ic)] = dict(status="unavailable", reason=ch["unavailable"][:3]); continue
            x0, z, theta, fac = initial_state(S, ch, ic)
            ics[(bov, ic)] = dict(status="ok", x0=x0, z=z, theta=theta, fac=fac, x0_sha=sha_arr(x0), chart_sha=chart_sha(ch))
    inputs = {}
    for a in rq.ALPHAS:
        for bov in rq.BETAS:
            for ell in rq.ELL_S3:
                G = float(ell / P["h0"]); inp = rc.inputs(P["I"], a, bov, G, P["m"], net); inputs[(a, bov, ell)] = inp
                for ic in rq.IC_S3:
                    for dt in rq.S3_STEPS:
                        c = dict(stage=3, kind="autonomous", alpha=a, beta_over_H=bov, beta=inp["beta"], ell=ell, G=G, ic=ic, dt=dt, T=T_AUTO, I=P["I"], m=P["m"],
                                 m_provenance=P["m_provenance"], windows=list(WINDOWS), norm=list(NORM), id=auto_id(a, bov, ell, ic, dt))
                        st = ics[(bov, ic)]
                        c["status"] = st["status"]; c["x0_sha"] = st.get("x0_sha"); c["chart_sha"] = st.get("chart_sha"); c["unavailable_nodes"] = st.get("reason")
                        c["p_sha"] = sha_arr(inp["p"]); c["I_phys_min"] = float(inp["I_phys"].min()); c["I_phys_max"] = float(inp["I_phys"].max()); c["I_phys_negative_nodes"] = int(np.sum(inp["I_phys"] < 0))
                        auto.append(c)
    ctrl = [dict(stage=3, kind="matched_control", slot=s, ic=ic, dt=dt, T=T_AUTO, status="slot", id=f"s3_ctrl_slot{s}_ic{ic}_dt{dt * 1e3:g}ms")
            for s in range(2 * MAX_CONTROLS_PER_ALPHA) for ic in rq.IC_S3 for dt in rq.S3_STEPS]
    sub = []; perts = {}
    for a in ("0", "1"):
        s = S["sub"][a]
        if s is None:
            for ic in rq.IC_S3:
                for arm in ("connected", "disconnected"):
                    for dt in rq.S3_STEPS:
                        sub.append(dict(stage=3, kind="subcritical_return", alpha=int(a), ic=ic, arm=arm, dt=dt, status="unavailable", reason="no Stage-2 candidate", id=sub_id(int(a), ic, arm, dt)))
            continue
        pert = perturbation(S, s); perts[a] = pert
        for ic in rq.IC_S3:
            x0 = s["x"].reshape(-1, 10) + pert["dx"][ic]
            for arm in ("connected", "disconnected"):
                for dt in rq.S3_STEPS:
                    sub.append(dict(stage=3, kind="subcritical_return", alpha=int(a), setting=s["id"], beta_over_H=s["beta_over_H"], ell=s["ell"], G=s["G"] if arm == "connected" else 0.0,
                                    ic=ic, arm=arm, dt=dt, T=s["T"], early=s["early"], damping=s["damping"], amplitude=AMP[ic] * S["R1"], R1=S["R1"], status="ok",
                                    x0_sha=sha_arr(x0), eig_residual_max=pert["eig_residual_max"], id=sub_id(int(a), ic, arm, dt)))
    M = dict(autonomous=auto, controls=ctrl, subcritical=sub,
             charts={str(b): dict(beta=c["beta"], unavailable=c["unavailable"], chart_sha=chart_sha(c), R_min=float(c["R"].min()), R_max=float(c["R"].max())) for b, c in charts.items()},
             initial_states={f"b{b:g}_ic{ic}": dict(status=v["status"], x0_sha=v.get("x0_sha")) for (b, ic), v in ics.items()},
             _setup=dict(charts=charts, ics=ics, inputs=inputs, perts=perts))
    return M


def setup_arrays(S, setup_data):
    """Exact arrays of the accepted setup: charts, initial states, input vectors, subcritical equilibria, vectors and perturbations."""
    st = setup_data; arr = {}
    for b, ch in st["charts"].items():
        for k in ("x_star", "q", "p", "lam", "R", "I_init"):
            arr[f"chart_b{b:g}_{k}"] = np.asarray(ch[k])
    for (b, ic), v in st["ics"].items():
        if v["status"] == "ok":
            for k in ("x0", "z", "theta", "fac"):
                arr[f"ic_b{b:g}_ic{ic}_{k}"] = np.asarray(v[k])
    for (a, b, l), inp in st["inputs"].items():
        arr[f"p_a{a}_b{b:g}_ell{l:g}"] = np.asarray(inp["p"]); arr[f"Iphys_a{a}_b{b:g}_ell{l:g}"] = np.asarray(inp["I_phys"])
    for a, pert in st["perts"].items():
        s = S["sub"][a]
        arr[f"sub_a{a}_x_star"] = s["x"].reshape(-1, 10); arr[f"sub_a{a}_u"] = s["u"]; arr[f"sub_a{a}_r_star"] = s["r"]; arr[f"sub_a{a}_lam_net"] = s["lam"]
        for k in ("q", "lam", "p", "eig_residual"):
            arr[f"sub_a{a}_{k}"] = np.asarray(pert[k])
        for ic in rq.IC_S3:
            arr[f"sub_a{a}_dx_{ic}"] = pert["dx"][ic]; arr[f"sub_a{a}_theta_{ic}"] = pert["theta"][ic]; arr[f"sub_a{a}_x0_{ic}"] = s["x"].reshape(-1, 10) + pert["dx"][ic]
    return arr


def expected_schema_setup(N, M):
    f = lambda *s: {"shape": list(s), "dtype": "float64"}; c = lambda *s: {"shape": list(s), "dtype": "complex128"}
    s = {}
    for b in M["charts"]:
        b = float(b); s[f"chart_b{b:g}_x_star"] = f(N, 10); s[f"chart_b{b:g}_q"] = c(N, 10); s[f"chart_b{b:g}_p"] = c(N, 10); s[f"chart_b{b:g}_lam"] = c(N); s[f"chart_b{b:g}_R"] = f(N); s[f"chart_b{b:g}_I_init"] = f(N)
    for k, v in M["initial_states"].items():
        if v["status"] == "ok":
            s[f"ic_{k}_x0"] = f(N, 10); s[f"ic_{k}_z"] = c(N); s[f"ic_{k}_theta"] = f(N); s[f"ic_{k}_fac"] = f(N)
    seen = set()
    for cse in M["autonomous"]:
        key = (cse["alpha"], cse["beta_over_H"], cse["ell"])
        if key not in seen:
            seen.add(key); s[f"p_a{key[0]}_b{key[1]:g}_ell{key[2]:g}"] = f(N); s[f"Iphys_a{key[0]}_b{key[1]:g}_ell{key[2]:g}"] = f(N)
    for a in ("0", "1"):
        if any(cse["alpha"] == int(a) and cse["status"] == "ok" for cse in M["subcritical"]):
            s[f"sub_a{a}_x_star"] = f(N, 10); s[f"sub_a{a}_u"] = f(N); s[f"sub_a{a}_r_star"] = f(N); s[f"sub_a{a}_lam_net"] = c(N * 10)
            s[f"sub_a{a}_q"] = c(N, 10); s[f"sub_a{a}_lam"] = c(N); s[f"sub_a{a}_p"] = c(N, 10); s[f"sub_a{a}_eig_residual"] = f(N)
            for ic in rq.IC_S3:
                s[f"sub_a{a}_dx_{ic}"] = f(N, 10); s[f"sub_a{a}_theta_{ic}"] = f(N); s[f"sub_a{a}_x0_{ic}"] = f(N, 10)
    return s


def setup_binding(M, arr):
    """Hashes in the manifest must equal the hashes of the exact setup arrays."""
    bad = []
    for k, v in M["initial_states"].items():
        if v["status"] == "ok" and sha_arr(arr[f"ic_{k}_x0"]) != v["x0_sha"]:
            bad.append(k)
    for b, ch in M["charts"].items():
        if sha_arr(np.concatenate([arr[f"chart_b{float(b):g}_x_star"].ravel(), arr[f"chart_b{float(b):g}_p"].view(float).ravel()])) != ch["chart_sha"]:
            bad.append(f"chart {b}")
    for c in M["subcritical"]:
        if c["status"] == "ok" and sha_arr(arr[f"sub_a{c['alpha']}_x0_{c['ic']}"]) != c["x0_sha"]:
            bad.append(c["id"])
    return bad


def _finite_fields(cases):
    bad = []
    for c in cases:
        for k, v in c.items():
            if isinstance(v, float) and not np.isfinite(v):
                bad.append(f"{c.get('id')}: {k} nonfinite")
    return bad


def manifest_mismatches(accepted, M):
    """Complete ordered binding of the three case lists and the pinned hashes; nonfinite numeric values are refused first."""
    bad = []
    for kind in ("autonomous", "controls", "subcritical"):
        bad += _finite_fields(accepted.get(kind, []))
    if bad:
        return bad
    for kind in ("autonomous", "controls", "subcritical"):
        A, C = [json.loads(json.dumps(x, default=str)) for x in (accepted.get(kind, []), M.get(kind, []))]
        if len(A) != len(C):
            bad.append(f"{kind}: count {len(A)} != {len(C)}"); continue
        for a, c in zip(A, C):
            if set(a) != set(c):
                bad.append(f"{c.get('id')}: fields {sorted(set(a) ^ set(c))}"); continue
            for k in c:
                va, vc = a[k], c[k]
                if isinstance(vc, float) or isinstance(va, float):
                    if va is None or vc is None or not np.isfinite(va) or abs(va - vc) > 1e-12 * max(1.0, abs(vc)):
                        bad.append(f"{c['id']}: {k} {va} != {vc}")
                elif va != vc:
                    bad.append(f"{c['id']}: {k} {va!r} != {vc!r}")
    for k in ("charts", "initial_states"):
        if json.loads(json.dumps(accepted.get(k), default=str)) != json.loads(json.dumps(M.get(k), default=str)):
            bad.append(f"{k} differ")
    return bad


# ------------------------------------------------------------------ integration ------------------
class Scratch:
    def __init__(self, root, cid, N, dt, T, store_raw=True):
        os.makedirs(root, exist_ok=True); self.paths = {}; self.maps = {}; self.pos = dict(r=0, zp=0, raw=0)
        n = rc.steps(T, dt)
        shapes = dict(r=(N, n // rc.steps(rc.STORE_R, dt)), zp=(N, n // rc.steps(rc.STORE_Z, dt)))
        if store_raw:
            shapes["raw"] = (N, n)
        for k, shp in shapes.items():
            self.paths[k] = os.path.join(root, f"{cid}_{k}.dat")
            if os.path.exists(self.paths[k]):
                raise FileExistsError(self.paths[k])
            self.maps[k] = np.memmap(self.paths[k], dtype=(complex if k == "zp" else float), mode="w+", shape=shp)

    def sink(self, kind, start, block):
        self.maps[kind][:, start:start + block.shape[1]] = block; self.pos[kind] = start + block.shape[1]

    def flush(self):
        for m in self.maps.values():
            m.flush()

    def bytes(self):
        return sum(os.path.getsize(p) for p in self.paths.values() if os.path.exists(p))

    def sources(self):
        self.flush()
        return [dict(path=os.path.realpath(p), bytes=os.path.getsize(p), sha256=rc.sha(p)) for p in self.paths.values()]


def run_record(S, c, x0, p, G, m, modal, scratch, tail_states=False):
    """Segmented native integration with continued state and filter; cap check between segments; optional 1-ms tail grid.
    Exact grid metadata derive from step indices; the accumulated float clock is reported beside them."""
    N = S["net"]["N"]; dt = c["dt"]; T = c["T"]; csr = S["net"]["csr"] if G > 0 else (np.zeros(N + 1, np.int64), np.zeros(0, np.int64), np.zeros(0))
    wins = [tuple(w) for w in c.get("windows", [])] + ([tuple(c["norm"])] if c.get("norm") else [])
    X = np.array(x0, float).copy(); fst = None; f_init = None; acc = None; offsets = dict(r=0, zp=0, raw=0)
    n_total = rc.steps(T, dt); n_seg = rc.steps(SEGMENT_S, dt); n_tail = rc.steps(TAIL_GRID_S, dt)
    tail_start = int(round(0.9 * n_total)) if tail_states else n_total
    step = 0; tails = []; tail_idx = []; segs = 0
    while step < n_total:
        if step < tail_start:
            n_this = min(n_seg, tail_start - step)
        else:
            n_this = min(n_tail, n_total - step)
        t0 = step * dt; seg_len = n_this * dt
        local_w = [(max(lo - t0, 0.0), max(hi - t0, 0.0)) for lo, hi in wins]; local_w = [(lo, hi) for lo, hi in local_w if hi > lo]
        o = rc.run_native(X, p, G, m, dt, seg_len, csr, modal, windows=local_w if local_w else (), store_raw=True, chunk=rc.steps(min(seg_len, 1.0), dt),
                          sink=lambda kind, start, block: scratch.sink(kind, offsets[kind] + start, block), filter_state=fst)
        if f_init is None:
            f_init = o["filter_init"]
        X, fst = o["final"], o["filter_final"]
        for k in offsets:
            offsets[k] += o["counts"][k]
        acc = _merge_acc(acc, o["acc"], wins, t0); step += n_this; segs += 1
        if step > tail_start:
            tails.append(X.copy()); tail_idx.append(step)
        tick(f"{c['id']} step {step}/{n_total}")
    return dict(final=X, filter_init=np.asarray(f_init, float), filter_final=np.asarray(fst, float), acc=acc, counts=offsets, segments=segs,
                tail_states=np.array(tails) if tails else None, tail_index=np.array(tail_idx, np.int64) if tail_idx else None,
                tail_times=np.array(tail_idx, float) * dt if tail_idx else None, n_steps=n_total)


def _merge_acc(acc, a, wins, t0):
    N = a["rmin"].size
    if acc is None:
        acc = dict(usum=np.zeros((len(wins), N)), usq=np.zeros((len(wins), N)), umin=np.full((len(wins), N), np.inf), umax=np.full((len(wins), N), -np.inf),
                   rmin=np.full(N, np.inf), rmax=np.full(N, -np.inf), pvmin=np.full(N, np.inf), pvmax=np.full(N, -np.inf), nneg=np.zeros(N, np.int64), nhigh=np.zeros(N, np.int64))
    k = 0
    for w, (lo, hi) in enumerate(wins):
        llo, lhi = max(lo - t0, 0.0), max(hi - t0, 0.0)
        if lhi > llo:
            acc["usum"][w] += a["usum"][k]; acc["usq"][w] += a["usq"][k]
            acc["umin"][w] = np.minimum(acc["umin"][w], a["umin"][k]); acc["umax"][w] = np.maximum(acc["umax"][w], a["umax"][k]); k += 1
    acc["rmin"] = np.minimum(acc["rmin"], a["rmin"]); acc["rmax"] = np.maximum(acc["rmax"], a["rmax"])
    acc["pvmin"] = np.minimum(acc["pvmin"], a["pvmin"]); acc["pvmax"] = np.maximum(acc["pvmax"], a["pvmax"])
    acc["nneg"] += a["nneg"]; acc["nhigh"] += a["nhigh"]
    return acc


# ------------------------------------------------------------------ analysis -----------------------
def n_band_bins(n, dt):
    return ro.band(np.zeros(n), dt)[0].size


def window_counts(wins, dt):
    return np.array([rc.steps(hi, dt) - rc.steps(lo, dt) for lo, hi in wins], float)


def delivered_stats(acc, wins, dt):
    n = window_counts(wins, dt)[:, None]
    mean = acc["usum"] / n; rms = np.sqrt(np.maximum(acc["usq"] / n - mean ** 2, 0.0))
    return dict(mean=mean, rms=rms, umin=acc["umin"], umax=acc["umax"], n=n[:, 0])


def crossing_record(raw, dt, lo, hi, zp):
    out = ro.carrier_frequency(raw, dt, lo, hi, zp, rc.STORE_Z, min_periods=100, xcheck_hz=STEP_FREQ_HZ)
    t = (np.arange(raw.size) + 1) * dt; sel = ro.mask(t, lo, hi); y = raw[sel]; tt = t[sel]
    reason = out.get("reason") or "ok"
    code = next((v for k, v in CARRIER_REASONS.items() if k != "ok" and reason.startswith(k.split(" ")[0]) and k in reason), CARRIER_REASONS["other"]) if out["status"] != "ok" else 0
    if out["status"] != "ok" and "crossings <" in reason:
        code = CARRIER_REASONS["too few crossings"]
    rec = dict(status=out["status"], reason=reason, reason_code=code, n_crossings=out.get("n_crossings"), f_cross_hz=out.get("f_cross_hz"), f_phase_hz=out.get("f_phase_hz"), period_s=out.get("period_s"),
               fit_resid_rms_s=out.get("fit_resid_rms_s"), fit_resid_max_s=out.get("fit_resid_max_s"), first_s=out.get("first_s"), last_s=out.get("last_s"),
               mean=float(y.mean()) if y.size else None, rms=float(np.sqrt(np.mean((y - y.mean()) ** 2))) if y.size else None, rmin=float(y.min()) if y.size else None, rmax=float(y.max()) if y.size else None,
               crossing_times=np.zeros(0), phase_endpoints=None)
    if y.size >= 3 and np.all(np.isfinite(y)):
        c = y - y.mean(); up = np.nonzero((c[:-1] < 0) & (c[1:] >= 0))[0]
        if up.size:
            tc = tt[up] - c[up] * (tt[up + 1] - tt[up]) / (c[up + 1] - c[up]); rec["crossing_times"] = tc
            if zp is not None and out.get("first_s") is not None:
                tz = (np.arange(zp.size) + 1) * rc.STORE_Z; sz = (tz >= tc[0] - rc.STORE_Z) & (tz <= tc[-1] + rc.STORE_Z); zz = zp[sz]
                (a0, a1), ok = ro.phase_valid_run(zz)
                if zz.size >= 2 and ok.all():
                    ph = np.unwrap(np.angle(zz)); p0, p1 = np.interp([tc[0], tc[-1]], tz[sz], ph); rec["phase_endpoints"] = [float(p0), float(p1)]
    return rec


def band_stats(y05, y1):
    """Hann band coefficients, scale, band power and total variance at both cadences; inherited low-band flag per cadence."""
    F05, sc05, P05 = ro.band(y05, rc.STORE_R); F1, sc1, P1 = ro.band(y1, rc.STORE_Z)
    v05, v1 = float(np.var(y05)), float(np.var(y1))
    flag05 = bool(P05 < LOW_FRACTION * v05 or P05 <= 0); flag1 = bool(P1 < LOW_FRACTION * v1 or P1 <= 0)
    return dict(F=(F05, F1), scale=(sc05, sc1), P=(P05, P1), var=(v05, v1), flag=(flag05, flag1))


def bold_flag(drive_flag, bold_power):
    """The inherited BOLD screen (network82_auto.stats_from_coeffs with flag=drive flag): the drive's low-band flag or a
    nonpositive BOLD band power. BOLD's own band fraction is not screened."""
    return np.asarray(drive_flag, bool) | (np.asarray(bold_power, float) <= 0)


def analyze_record(S, c, scratch, run, p, G, m, control_u=None):
    """Per-node, per-window statistics of one record. Unexpected nonfinite data raise; expected unassessed entries carry
    explicit statuses and reasons. A failed BOLD normalization is a finite observation outcome recorded per node."""
    N = S["net"]["N"]; W = S["net"]["W"]; dt = c["dt"]; wins = [tuple(w) for w in c["windows"]]; norm = tuple(c["norm"]); wn = len(wins)
    r = scratch.maps["r"]; zp = scratch.maps["zp"]; raw = scratch.maps["raw"]
    R = np.asarray(r)
    if not np.all(np.isfinite(R)):
        raise FloatingPointError("nonfinite filtered rate in the record")
    t05 = ro.times(R.shape[1], rc.STORE_R); t1 = ro.times(zp.shape[1], rc.STORE_Z); norm_mask = ro.mask(t05, *norm)
    X = ro.drive_control(R, control_u) if control_u is not None else ro.drive(R, p, W, G, m)
    nb = max(n_band_bins(int(ro.mask(t05, *wins[0]).sum()), rc.STORE_R), n_band_bins(int(ro.mask(t1, *wins[0]).sum()), rc.STORE_Z))
    out = dict(coef=np.zeros((3, wn, 2, N, nb), complex), scale=np.zeros((3, wn, 2)), power=np.zeros((3, wn, 2, N)), var=np.zeros((3, wn, 2, N)), flag=np.zeros((3, wn, 2, N), bool),
               e_cadence=np.zeros((3, wn, N)), e_const=np.zeros((3, wn, N)), e_const_status=np.full((3, wn, N), STATUS["pass"], np.int64),
               rate_window=np.zeros((wn, N, 4)), f_cross=np.full((wn, N), np.nan), f_phase=np.full((wn, N), np.nan), n_cross=np.zeros((wn, N), np.int64),
               resid=np.full((wn, N, 2), np.nan), endpoints=np.full((wn, N, 2), np.nan), phase_ends=np.full((wn, N, 2), np.nan), carrier_status=np.full((wn, N), STATUS["unassessed"], np.int64),
               carrier_reason=np.zeros((wn, N), np.int64), carrier_reason_text=[[None] * N for _ in range(wn)], crossing_times=[[None] * N for _ in range(wn)],
               bold_mu=np.zeros(N), bold_status=np.full(N, STATUS["pass"], np.int64), bold_reason=[None] * N,
               delivered=delivered_stats(run["acc"], wins + [norm], dt),
               counters=np.array([run["acc"]["rmin"], run["acc"]["rmax"], run["acc"]["pvmin"], run["acc"]["pvmax"], run["acc"]["nneg"], run["acc"]["nhigh"]], float).T)
    out["physical_ok"] = (out["counters"][:, 4] == 0) & (out["counters"][:, 5] == 0)
    const_r = np.array([ro.const_pipeline(float(R[i, norm_mask].mean()), run["filter_init"][i], dt, rc.STORE_R, R.shape[1]) for i in range(N)])
    const_X = ro.drive_control(const_r, control_u) if control_u is not None else ro.drive(const_r, p, W, G, m)
    for i in range(N):
        b, mu = ro.bold(X[i], norm_mask, rc.STORE_R); out["bold_mu"][i] = mu
        bc, _ = ro.bold(const_X[i], norm_mask, rc.STORE_R)
        if b is None:
            out["bold_status"][i] = STATUS["unassessed"]; out["bold_reason"][i] = f"normalization mean {mu} not positive and finite"
        series = (R[i], X[i], b); consts = (const_r[i], const_X[i], bc)
        for w, (lo, hi) in enumerate(wins):
            for s, (y, yc) in enumerate(zip(series, consts)):
                if y is None:
                    out["power"][s, w, :, i] = np.nan; out["var"][s, w, :, i] = np.nan; out["e_cadence"][s, w, i] = np.nan; out["e_const"][s, w, i] = np.nan
                    out["e_const_status"][s, w, i] = STATUS["unassessed"]; out["flag"][s, w, :, i] = True; continue
                y05, y1 = ro.windowed_pair(y, lo, hi); bs = band_stats(y05, y1)
                out["coef"][s, w, 0, i, :bs["F"][0].size] = bs["F"][0]; out["coef"][s, w, 1, i, :bs["F"][1].size] = bs["F"][1]
                out["scale"][s, w] = bs["scale"]; out["power"][s, w, :, i] = bs["P"]; out["var"][s, w, :, i] = bs["var"]
                out["flag"][s, w, :, i] = bold_flag(out["flag"][1, w, :, i], bs["P"]) if s == 2 else bs["flag"]
                out["e_cadence"][s, w, i] = ro.e_cadence(y05, y1)
                if yc is None:
                    out["e_const"][s, w, i] = np.nan; out["e_const_status"][s, w, i] = STATUS["unassessed"]
                else:
                    yc05, _ = ro.windowed_pair(yc, lo, hi); out["e_const"][s, w, i] = ro.e_step(yc05, np.zeros_like(yc05), rc.STORE_R)
            cr = crossing_record(np.asarray(raw[i]), dt, lo, hi, np.asarray(zp[i]))
            out["carrier_status"][w, i] = STATUS["pass"] if cr["status"] == "ok" else STATUS["unassessed"]; out["carrier_reason"][w, i] = cr["reason_code"]; out["carrier_reason_text"][w][i] = cr["reason"]
            out["crossing_times"][w][i] = cr["crossing_times"]
            out["rate_window"][w, i] = (cr["mean"], cr["rms"], cr["rmin"], cr["rmax"]) if cr["mean"] is not None else (np.nan,) * 4
            if cr["status"] == "ok":
                out["f_cross"][w, i] = cr["f_cross_hz"]; out["f_phase"][w, i] = cr["f_phase_hz"] if cr["f_phase_hz"] is not None else np.nan
                out["resid"][w, i] = (cr["fit_resid_rms_s"], cr["fit_resid_max_s"]); out["endpoints"][w, i] = (cr["first_s"], cr["last_s"])
            out["n_cross"][w, i] = cr["n_crossings"] or 0
            if cr["phase_endpoints"] is not None:
                out["phase_ends"][w, i] = cr["phase_endpoints"]
        tick(f"{c['id']} analysis node {i}")
    out["phase"] = [ro.phase_stats(np.asarray(zp[:, ro.mask(t1, lo, hi)])) for lo, hi in wins]
    out["mu_eff"] = mu_eff(S, out["delivered"]["mean"][:wn])
    out["incoming_rms"] = out["delivered"]["rms"][:wn].copy()           # centered RMS of G sum_j W_ij r_j at native cadence (constant terms drop out)
    out["incoming_rms_filtered_diag"] = incoming_rms(R, W, G, m, t05, wins) if G > 0 else np.zeros((wn, N))
    return out


def incoming_rms(R, W, G, m, t05, wins):
    """Centered RMS of G W (r - m) from a rate series (diagnostic on filtered rates; selection uses the native accumulators)."""
    out = np.zeros((len(wins), R.shape[0]))
    for w, (lo, hi) in enumerate(wins):
        sel = ro.mask(t05, lo, hi)
        for i in range(R.shape[0]):
            u = G * ro.incoming(R[:, sel], W, i, m); out[w, i] = float(np.sqrt(np.mean((u - u.mean()) ** 2)))
    return out


def mu_eff(S, mean_inputs):
    lo, hi = S["tested_inputs"].min(), S["tested_inputs"].max(); hc = S["hc"]; out = []
    for w in range(mean_inputs.shape[0]):
        row = []
        for u in mean_inputs[w]:
            u = float(u)
            if not (rc.I_H - DOMAIN_HALF_WIDTH <= u <= rc.I_H + DOMAIN_HALF_WIDTH):
                row.append(dict(status="out_of_domain", u=u, span="outside_domain")); continue
            try:
                lp = rc.local_point(u, hc["x_H"])
                lab = "exact" if np.min(np.abs(S["tested_inputs"] - u)) <= 1e-9 else ("inside_span" if lo <= u <= hi else "outside_span")
                row.append(dict(status="ok", u=u, mu_eff=float(lp["lam"].real), f_hz=float(lp["lam"].imag / (2 * np.pi)), span=lab))
            except Exception as e:
                row.append(dict(status="unassessed", u=u, reason=repr(e), span="unassessed"))
        out.append(row)
    return out


# ------------------------------------------------------------------ pair statistics and decisions --
def _rel(a, b):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(b > 0, np.abs(a - b) / b, np.nan)


COMPARE_REASONS = {"ok": 0, "changed low-band flag": 1, "relative difference above tolerance": 2, "both screened": 3, "missing observation": 4, "undefined relative difference": 5}


def compare_status(Pa, Pb, fa, fb, rel, tol):
    """Status (0 pass, 1 fail, 2 unassessed) and reason code of a band-power comparison between two finite observations
    a and b with low-band flags fa, fb. Missing observations and both-screened entries are unassessed; on finite
    observations a changed flag fails even when the relative difference is undefined (the number stays undefined and the
    reason records the flag); an undefined relative difference with unchanged flags is unassessed."""
    missing = ~(np.isfinite(np.asarray(Pa, float)) & np.isfinite(np.asarray(Pb, float))); fa = np.asarray(fa, bool); fb = np.asarray(fb, bool)
    with np.errstate(invalid="ignore"):
        above = np.asarray(rel, float) > tol
    reason = np.where(missing, COMPARE_REASONS["missing observation"], np.where(fa & fb, COMPARE_REASONS["both screened"], np.where(fa != fb, COMPARE_REASONS["changed low-band flag"],
             np.where(~np.isfinite(rel), COMPARE_REASONS["undefined relative difference"], np.where(above, COMPARE_REASONS["relative difference above tolerance"], COMPARE_REASONS["ok"])))))
    status = np.where(np.isin(reason, (3, 4, 5)), STATUS["unassessed"], np.where(reason == 0, STATUS["pass"], STATUS["fail"]))
    return status.astype(np.int64), reason.astype(np.int64)


def pair_stats(co, fi, wins_n):
    """Step discrepancies and statuses between the coarse and fine records of the same case (fine as reference).
    Status codes: 0 pass, 1 fail, 2 unassessed (screened or missing)."""
    N = co["power"].shape[3]; S = {}
    S["e_step"] = np.full((3, wins_n, N), np.nan)
    for s in range(3):
        for w in range(wins_n):
            for i in range(N):
                a, b = co["coef"][s, w, 0, i], fi["coef"][s, w, 0, i]
                if np.all(np.isfinite(a)) and np.all(np.isfinite(b)) and np.isfinite(co["power"][s, w, 0, i]) and np.isfinite(fi["power"][s, w, 0, i]):
                    S["e_step"][s, w, i] = float(np.sqrt(co["scale"][s, w, 0] * np.sum(np.abs(a - b) ** 2)))
    Pc, Pf = co["power"][:, :, 0, :], fi["power"][:, :, 0, :]
    S["power_rel"] = _rel(Pc, Pf)
    S["power_status"], S["power_reason"] = compare_status(Pc, Pf, co["flag"][:, :, 0, :], fi["flag"][:, :, 0, :], S["power_rel"], POWER_REL)
    S["changed_flag"] = co["flag"][:, :, 0, :] != fi["flag"][:, :, 0, :]; S["both_screened"] = co["flag"][:, :, 0, :] & fi["flag"][:, :, 0, :]
    # cadence: native 0.5-ms against 1-ms power, per record (fine record), native denominator
    P05, P1 = fi["power"][:, :, 0, :], fi["power"][:, :, 1, :]; S["cadence_rel"] = _rel(P1, P05)
    S["cadence_status"], S["cadence_reason"] = compare_status(P1, P05, fi["flag"][:, :, 1, :], fi["flag"][:, :, 0, :], S["cadence_rel"], POWER_REL)
    # FC per eligible edge
    S["fc_abs"] = np.full((3, wins_n, N, N), np.nan); S["fc_status"] = np.full((3, wins_n, N, N), STATUS["unassessed"], np.int64)
    for s in range(3):
        for w in range(wins_n):
            Fc, Ff = co["coef"][s, w, 0], fi["coef"][s, w, 0]
            Cc = np.real(Fc @ Fc.conj().T) * co["scale"][s, w, 0]; Cf = np.real(Ff @ Ff.conj().T) * fi["scale"][s, w, 0]
            dc, df = np.sqrt(np.maximum(np.diag(Cc), 0)), np.sqrt(np.maximum(np.diag(Cf), 0))
            elig = (~co["flag"][s, w, 0, :]) & (~fi["flag"][s, w, 0, :]) & (dc > 0) & (df > 0)
            E = np.outer(elig, elig) & ~np.eye(N, dtype=bool)
            with np.errstate(invalid="ignore", divide="ignore"):
                diff = np.abs(Cc / np.outer(dc, dc) - Cf / np.outer(df, df))
            S["fc_abs"][s, w][E] = diff[E]
            S["fc_status"][s, w][E] = np.where(diff[E] <= FC_ABS, STATUS["pass"], STATUS["fail"])
    S["rate_mean_rel"] = _rel(co["rate_window"][:, :, 0], np.abs(fi["rate_window"][:, :, 0]))
    S["rate_rms_rel"] = _rel(co["rate_window"][:, :, 1], fi["rate_window"][:, :, 1]); S["rate_rms_abs"] = np.abs(co["rate_window"][:, :, 1] - fi["rate_window"][:, :, 1])
    S["f_abs"] = np.abs(co["f_cross"] - fi["f_cross"])
    S["incoming_rms_abs"] = np.abs(co["incoming_rms"] - fi["incoming_rms"])
    S["rate_step_ok"] = np.isfinite(S["rate_mean_rel"]) & np.isfinite(S["rate_rms_rel"]) & (S["rate_mean_rel"] <= STEP_REL) & (S["rate_rms_rel"] <= STEP_REL)
    S["carrier_step_ok"] = np.isfinite(S["f_abs"]) & (S["f_abs"] <= STEP_FREQ_HZ)
    return S


def s_vs_e(co, fi, ps):
    """S = sqrt(P) against 10 (E_step + E_cadence + E_const) on the fine record; unassessed only when a required component
    is missing. The low-band screen is a separate measurement and does not enter this resolution status."""
    S = np.sqrt(np.maximum(fi["power"][:, :, 0, :], 0.0)); E = ps["e_step"] + fi["e_cadence"] + fi["e_const"]
    missing = ~(np.isfinite(S) & np.isfinite(E))
    status = np.where(missing, STATUS["unassessed"], np.where(S > RESOLVE_FACTOR * E, STATUS["pass"], STATUS["fail"]))
    return dict(S=S, E=E, status=status, eligible=status == STATUS["pass"], power_status=ps["power_status"], cadence_status=ps["cadence_status"], fc_status=ps["fc_status"])


def regime_masks(co, fi, ps):
    wins_n, N = co["f_cross"].shape
    rms_ok = np.zeros((wins_n, N), bool); carrier_ok = np.zeros((wins_n, N), bool)
    phys = co.get("physical_ok", np.ones(N, bool)) & fi.get("physical_ok", np.ones(N, bool))
    for w in range(wins_n):
        rc_, rf_ = co["rate_window"][w, :, 1], fi["rate_window"][w, :, 1]
        rms_ok[w] = np.isfinite(rf_) & np.isfinite(rc_) & (rf_ >= RMS_FLOOR) & (rc_ >= RMS_FLOOR) & (rf_ > RESOLVE_FACTOR * ps["rate_rms_abs"][w])
        fc, ff = co["f_cross"][w], fi["f_cross"][w]
        carrier_ok[w] = np.isfinite(fc) & np.isfinite(ff) & (ff >= CARRIER_BAND[0]) & (ff <= CARRIER_BAND[1]) & (fc >= CARRIER_BAND[0]) & (fc <= CARRIER_BAND[1])
    step_ok = ps["rate_step_ok"] & ps["carrier_step_ok"]
    node = rms_ok & carrier_ok & step_ok & phys[None, :]
    inc_ok = (fi["incoming_rms"] > 0) & (co["incoming_rms"] > 0) & (fi["incoming_rms"] > RESOLVE_FACTOR * ps["incoming_rms_abs"]) & (co["incoming_rms"] > RESOLVE_FACTOR * ps["incoming_rms_abs"])
    return dict(rms_ok=rms_ok, carrier_ok=carrier_ok, step_ok=step_ok, physical_ok=phys, node=node, incoming_ok=inc_ok)


def setting_decision(results, a, bov, ell):
    masks = []; inc = []; details = {}
    for ic in rq.IC_S3:
        key = (a, bov, ell, ic)
        if key not in results or results[key].get("status") != "ok":
            return dict(status="unassessed", reason=f"missing or failed pair for IC {ic}", regime_pass=None, incoming_resolved=None)
        m = results[key]["masks"]; masks.append(m["node"]); inc.append(m["incoming_ok"])
        details[str(ic)] = dict(nodes_per_window=m["node"].sum(1).tolist(), incoming_per_window=m["incoming_ok"].sum(1).tolist(), physical_fail=int((~m["physical_ok"]).sum()))
    inter = np.logical_and.reduce([mm.all(0) for mm in masks]); inter_inc = np.logical_and.reduce([ii.all(0) for ii in inc])
    return dict(status="ok", regime_pass=bool(inter.sum() >= REGIME_NODES), n_regime_nodes=int(inter.sum()), incoming_resolved=bool(inter_inc.sum() >= EFFECT_NODES),
                n_incoming_nodes=int(inter_inc.sum()), details=details, regime_mask=inter, incoming_mask=inter_inc)


def select_controls(decisions, G_of):
    out = {}
    for a in rq.ALPHAS:
        cands = [(G_of[(a, b, l)], b, (a, b, l)) for (aa, b, l), d in decisions.items() if aa == a and d.get("status") == "ok" and d["regime_pass"]]
        chosen = []
        for G, b, key in sorted(cands):
            if decisions[key]["incoming_resolved"]:
                chosen.append(key)
            if len(chosen) == MAX_CONTROLS_PER_ALPHA:
                break
        out[str(a)] = dict(selected=[dict(alpha=k[0], beta_over_H=k[1], ell=k[2]) for k in chosen],
                           considered=[dict(G=G, beta_over_H=b, ell=k[2], incoming_resolved=decisions[k]["incoming_resolved"]) for G, b, k in sorted(cands)],
                           rule="regime pass, then G, then beta; first two with resolved incoming fluctuation (native delivered-input RMS); no BOLD criterion")
    return out


def effect_masks(conn, ctrl, ps_conn, ps_ctrl):
    """Per window and node: RMS-type and frequency-type effects required at BOTH steps, with each arm numerically eligible
    there and each effect above ten times the summed step discrepancies of the two arms. `conn` and `ctrl` are dicts
    with the coarse and fine records ('co', 'fi')."""
    wins_n, N = conn["fi"]["f_cross"].shape
    out = dict(rms=np.zeros((wins_n, N), bool), freq=np.zeros((wins_n, N), bool), d_rms=np.zeros((2, wins_n, N)), d_freq=np.zeros((2, wins_n, N)),
               rms_size_ok=np.zeros((wins_n, N), bool), rms_resolved=np.zeros((wins_n, N), bool), eligible=np.zeros((wins_n, N), bool))
    phys = np.logical_and.reduce([d[arm].get("physical_ok", np.ones(N, bool)) for d in (conn, ctrl) for arm in ("co", "fi")])     # all four arm/step records
    elig = ps_conn["rate_step_ok"] & ps_ctrl["rate_step_ok"] & phys[None, :]
    elig_f = elig & ps_conn["carrier_step_ok"] & ps_ctrl["carrier_step_ok"]
    size = np.ones((wins_n, N), bool); res = np.ones((wins_n, N), bool); fsize = np.ones((wins_n, N), bool); fres = np.ones((wins_n, N), bool)
    for k, arm in enumerate(("co", "fi")):
        a, b = conn[arm]["rate_window"][:, :, 1], ctrl[arm]["rate_window"][:, :, 1]
        d = np.abs(a - b); out["d_rms"][k] = d
        size &= np.isfinite(a) & np.isfinite(b) & (d >= EFFECT_RMS_REL * np.abs(a)); res &= d > RESOLVE_FACTOR * (ps_conn["rate_rms_abs"] + ps_ctrl["rate_rms_abs"])
        fa, fb = conn[arm]["f_cross"], ctrl[arm]["f_cross"]; df = np.abs(fa - fb); out["d_freq"][k] = df
        fsize &= np.isfinite(fa) & np.isfinite(fb) & (df >= EFFECT_FREQ_HZ); fres &= df > RESOLVE_FACTOR * (ps_conn["f_abs"] + ps_ctrl["f_abs"])
    out["rms_size_ok"] = size; out["rms_resolved"] = res; out["eligible"] = elig
    out["rms"] = size & res & elig; out["freq"] = fsize & fres & elig_f
    return out


def effect_decision(masks_by_ic):
    rms = np.logical_and.reduce([m["rms"].all(0) for m in masks_by_ic]); fr = np.logical_and.reduce([m["freq"].all(0) for m in masks_by_ic])
    n = int((rms | fr).sum())
    return dict(n_rms_regions=int(rms.sum()), n_freq_regions=int(fr.sum()), n_regions=n, exploratory_effect=bool(n >= EFFECT_NODES), rms_mask=rms, freq_mask=fr,
                note="same effect type at both steps, both windows and both ICs; each arm numerically eligible; effect above ten times the summed step discrepancies")


def locking(res, wins):
    out = []
    for w, (lo, hi) in enumerate(wins):
        plv = res["phase"][w]["plv"]; f = res["f_cross"][w]; N = f.size; locked = 0; elig = 0
        for i in range(N):
            for j in range(i + 1, N):
                if plv[i][j] is None or not (np.isfinite(f[i]) and np.isfinite(f[j])):
                    continue
                elig += 1
                if plv[i][j] >= LOCK_PLV and abs(f[i] - f[j]) <= 1.0 / (hi - lo):
                    locked += 1
        all_el = elig == N * (N - 1) // 2
        out.append(dict(eligible_pairs=elig, locked_pairs=locked, global_locking=bool(all_el and elig > 0 and locked >= LOCK_FRACTION * elig), all_nodes_eligible=all_el,
                        kuramoto=res["phase"][w]["kuramoto_mean"], kuramoto_valid_subset=res["phase"][w]["kuramoto_valid_subset_mean"]))
    return out


# ------------------------------------------------------------------ subcritical returns -----------
def return_stats(S, s, c, run, scratch, x_star, r_star):
    N = S["net"]["N"]; dt = c["dt"]; raw = np.asarray(scratch.maps["raw"]); n = raw.shape[1]
    if not np.all(np.isfinite(raw)):
        raise FloatingPointError("nonfinite raw rate in the subcritical record")
    dev_rate = raw - r_star[:, None]
    n_ref = rc.steps(RETURN_RATE_WINDOW_S, dt); ref_rate = np.max(np.abs(dev_rate[:, :n_ref]), 1); exact0 = np.abs(c["r0"] - r_star)
    tail_start = int(round(0.9 * n)); tail_rate = np.max(np.abs(dev_rate[:, tail_start:]), 1)
    X0 = c["x0"].reshape(N, 10); n0 = np.linalg.norm(X0 - x_star, axis=1)
    tails = run["tail_states"]; dev_state = np.linalg.norm(tails - x_star[None], axis=2) / n0[None, :]
    comp_max = np.max(np.abs(tails - x_star[None]), axis=0)
    tail_raw = raw[:, tail_start:]; tail_rms = np.sqrt(np.mean((tail_raw - tail_raw.mean(1, keepdims=True)) ** 2, 1))
    f = np.fft.rfftfreq(tail_raw.shape[1], dt); Y = np.abs(np.fft.rfft(tail_raw - tail_raw.mean(1, keepdims=True), axis=1)) ** 2
    gsel = (f >= CARRIER_BAND[0]) & (f <= CARRIER_BAND[1]); gamma_frac = Y[:, gsel].sum(1) / np.maximum(Y[:, 1:].sum(1), 1e-300)
    return dict(ref_rate=ref_rate, exact_t0_rate=exact0, tail_rate_max=tail_rate, state_norm_t0=n0, tail_state_norm_max=np.max(dev_state, 0), tail_state_norm_last=dev_state[-1, :],
                component_max=comp_max, tail_rms=tail_rms, tail_gamma_fraction=gamma_frac, tail_grid=run["tail_times"], tail_index=run["tail_index"], n_tail=int(tails.shape[0]),
                x0=X0, tail_start_index=tail_start, n_steps=n)


def return_decision(co, fi):
    """Per node: pass, fail or unassessed; thresholds 1 percent of each step's reference, resolved when BOTH rate thresholds
    and the state threshold exceed ten times the tail discrepancy (difference of sampled maxima between steps). Aggregates
    kept apart."""
    N = co["ref_rate"].size; status = np.full(N, STATUS["unassessed"], np.int64); rows = []
    for i in range(N):
        thr_rc = RETURN_FRACTION * co["ref_rate"][i]; thr_rf = RETURN_FRACTION * fi["ref_rate"][i]; disc_r = abs(co["tail_rate_max"][i] - fi["tail_rate_max"][i])
        thr_s = RETURN_FRACTION; disc_s = abs(co["tail_state_norm_max"][i] - fi["tail_state_norm_max"][i])
        resolved = bool(thr_rc > RESOLVE_FACTOR * disc_r and thr_rf > RESOLVE_FACTOR * disc_r and thr_s > RESOLVE_FACTOR * disc_s)      # both rate thresholds and the state threshold
        r_ok = bool(fi["tail_rate_max"][i] < thr_rf and co["tail_rate_max"][i] < thr_rc); s_ok = bool(fi["tail_state_norm_max"][i] < thr_s and co["tail_state_norm_max"][i] < thr_s)
        status[i] = STATUS["unassessed"] if not resolved else (STATUS["pass"] if (r_ok and s_ok) else STATUS["fail"])
        rows.append(dict(threshold_rate=thr_rf, threshold_rate_coarse=thr_rc, threshold_rate_fine=thr_rf, tail_disc_rate=disc_r, tail_disc_state=disc_s,
                         resolved=resolved, resolved_rate_coarse=bool(thr_rc > RESOLVE_FACTOR * disc_r), resolved_rate_fine=bool(thr_rf > RESOLVE_FACTOR * disc_r), resolved_state=bool(thr_s > RESOLVE_FACTOR * disc_s),
                         rate_returned=r_ok, state_returned=s_ok, ref_rate_coarse=float(co["ref_rate"][i]), ref_rate_fine=float(fi["ref_rate"][i]), ref_rate_disc=float(abs(co["ref_rate"][i] - fi["ref_rate"][i]))))
    return dict(status=status, n_pass=int((status == 0).sum()), n_fail=int((status == 1).sum()), n_unassessed=int((status == 2).sum()), returned_all=bool((status == 0).all()),
                aggregate="pass" if (status == 0).all() else ("unassessed" if (status == 2).any() and not (status == 1).any() else "fail"), per_node=rows,
                estimator="frozen tail-maximum test; tail discrepancy = difference of sampled maxima between steps, not a pathwise bound")


def early_mask(n, dt, early_s):
    """Recorded timestamps t_k = (k + 1) dt within the declared physical interval [0, early_s]; no grid requirement."""
    t = (np.arange(n) + 1) * dt
    return t <= early_s + 1e-12, t


def interaction_stat(conn_raw, disc_raw, r_star, dt, early_s):
    sel, t = early_mask(conn_raw.shape[1], dt, early_s); n = int(sel.sum())
    a = conn_raw[:, sel] - disc_raw[:, sel]; b = conn_raw[:, sel] - r_star[:, None]
    num = np.sqrt(np.mean(a ** 2, 1)); den = np.sqrt(np.mean(b ** 2, 1))
    return dict(ratio=np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan), num=num, den=den, n_samples=n, first_s=float(t[sel][0]) if n else None, last_s=float(t[sel][-1]) if n else None)


def arm_step_discrepancy(raw_c, raw_f, dt_c, dt_f, early_s):
    """Time-aligned RMS of (coarse - fine) over the shared timestamps within the interval; coarse sample k sits at fine index
    (k + 1) dt_c / dt_f - 1."""
    ratio = int(round(dt_c / dt_f)); sel_c, t_c = early_mask(raw_c.shape[1], dt_c, early_s)
    idx_f = (np.arange(raw_c.shape[1]) + 1) * ratio - 1; ok = sel_c & (idx_f < raw_f.shape[1])
    d = raw_c[:, ok] - raw_f[:, idx_f[ok]]
    return np.sqrt(np.mean(d ** 2, 1)), int(ok.sum())


def interaction_decision(inter_c, inter_f, disc_conn, disc_disc):
    """Ratio >= 0.05 at both steps and the difference amplitude at EACH step above ten times the summed arm discrepancies,
    compared in rate units (equivalently, each step's ratio against the sum normalized by that step's RMS(r_conn - r*))."""
    Dsum = disc_conn + disc_disc
    with np.errstate(invalid="ignore", divide="ignore"):
        D_f = Dsum / np.where(inter_f["den"] > 0, inter_f["den"], np.nan); D_c = Dsum / np.where(inter_c["den"] > 0, inter_c["den"], np.nan)
    ok = (np.isfinite(inter_f["ratio"]) & np.isfinite(inter_c["ratio"]) & (inter_f["ratio"] >= INTERACTION_REL) & (inter_c["ratio"] >= INTERACTION_REL)
          & (inter_f["num"] > RESOLVE_FACTOR * Dsum) & (inter_c["num"] > RESOLVE_FACTOR * Dsum))
    return dict(mask=ok, summed_arm_discrepancy=Dsum, summed_arm_discrepancy_normalized=D_f, summed_arm_discrepancy_normalized_coarse=D_c, n=int(ok.sum()))


def interaction_record(idec, inter_c, inter_f, disc_conn, disc_disc, n_aligned):
    """Keep the inputs to both-step interaction decisions before raw retirement.

    Reporting only: the decision and its thresholds are unchanged. The original
    normalized-discrepancy field uses the fine connected-reference RMS.
    """
    return dict(status="ok", n_regions=idec["n"], mask=idec["mask"],
                ratio_fine=inter_f["ratio"], ratio_coarse=inter_c["ratio"],
                summed_arm_discrepancy_normalized=idec["summed_arm_discrepancy_normalized"],
                summed_arm_discrepancy_normalized_coarse=idec["summed_arm_discrepancy_normalized_coarse"],
                summed_arm_discrepancy=idec["summed_arm_discrepancy"],
                step_discrepancy_connected=disc_conn, step_discrepancy_disconnected=disc_disc,
                difference_rms_coarse=inter_c["num"], difference_rms_fine=inter_f["num"],
                reference_rms_coarse=inter_c["den"], reference_rms_fine=inter_f["den"],
                n_samples=inter_f["n_samples"], n_samples_coarse=inter_c["n_samples"], n_aligned=n_aligned,
                first_s=inter_f["first_s"], last_s=inter_f["last_s"],
                first_s_coarse=inter_c["first_s"], last_s_coarse=inter_c["last_s"])


# ------------------------------------------------------------------ archives -------------------------
MISSING = -1.0


def finite_expected(a, mask, sentinel=MISSING):
    """Replace entries that are expected to be unassessed (mask) by the sentinel; any other nonfinite value is an error."""
    a = np.array(a, float); bad = ~np.isfinite(a) & ~mask
    if bad.any():
        raise FloatingPointError("unexpected nonfinite value in a permanent array")
    a[mask] = sentinel
    return a


def archive_auto(res, run, scratch_sources):
    wins_n, N = res["f_cross"].shape
    ct = res["crossing_times"]; lengths = np.array([[ct[w][i].size for i in range(N)] for w in range(wins_n)], np.int64)
    flat = np.concatenate([ct[w][i] for w in range(wins_n) for i in range(N)]) if lengths.sum() else np.zeros(0)
    valid = np.array([[res["phase"][w]["phase_valid"][i] for i in range(N)] for w in range(wins_n)], bool)
    runs = np.array([[res["phase"][w]["runs"][i] for i in range(N)] for w in range(wins_n)], np.int64)
    plv = np.array([[[MISSING if v is None else v for v in row] for row in res["phase"][w]["plv"]] for w in range(wins_n)])
    kur = np.array([[MISSING if res["phase"][w]["kuramoto_mean"] is None else res["phase"][w]["kuramoto_mean"], MISSING if res["phase"][w]["kuramoto_valid_subset_mean"] is None else res["phase"][w]["kuramoto_valid_subset_mean"]] for w in range(wins_n)])
    unas = res["carrier_status"] == STATUS["unassessed"]
    bold_unas = (res["bold_status"] == STATUS["unassessed"])[None, None, :]
    sig_unas = np.zeros((3, wins_n, N), bool); sig_unas[2] = bold_unas[0]
    mu = np.array([[[r.get("mu_eff", 0.0) if r["status"] == "ok" else 0.0, r.get("f_hz", 0.0) if r["status"] == "ok" else 0.0, r["u"]] for r in row] for row in res["mu_eff"]])
    mu_status = np.array([[0 if r["status"] == "ok" else 1 if r["status"] == "out_of_domain" else 2 for r in row] for row in res["mu_eff"]], np.int64)
    mu_span = np.array([[{"exact": 0, "inside_span": 1, "outside_span": 2, "outside_domain": 3, "unassessed": 4}[r["span"]] for r in row] for row in res["mu_eff"]], np.int64)
    return dict(coef=res["coef"], scale=res["scale"], power=finite_expected(res["power"], np.broadcast_to(sig_unas[:, :, None, :], res["power"].shape)),
                var=finite_expected(res["var"], np.broadcast_to(sig_unas[:, :, None, :], res["var"].shape)), flag=res["flag"],
                e_cadence=finite_expected(res["e_cadence"], sig_unas), e_const=finite_expected(res["e_const"], res["e_const_status"] == STATUS["unassessed"]), e_const_status=res["e_const_status"],
                rate_window=finite_expected(res["rate_window"], np.zeros(res["rate_window"].shape, bool)), f_cross=finite_expected(res["f_cross"], unas), f_phase=finite_expected(res["f_phase"], unas | ~np.isfinite(res["f_phase"])),
                n_cross=res["n_cross"], resid=finite_expected(res["resid"], np.broadcast_to(unas[:, :, None], res["resid"].shape)), endpoints=finite_expected(res["endpoints"], np.broadcast_to(unas[:, :, None], res["endpoints"].shape)),
                phase_ends=finite_expected(res["phase_ends"], ~np.isfinite(res["phase_ends"]), 0.0), carrier_status=res["carrier_status"], carrier_reason=res["carrier_reason"],
                crossing_lengths=lengths, crossing_times=flat, phase_valid=valid, phase_runs=runs, plv=plv, kuramoto=kur,
                delivered_mean=res["delivered"]["mean"], delivered_rms=res["delivered"]["rms"], delivered_min=res["delivered"]["umin"], delivered_max=res["delivered"]["umax"],
                incoming_rms=res["incoming_rms"], incoming_rms_filtered_diag=res["incoming_rms_filtered_diag"], mu_eff=mu, mu_eff_status=mu_status, mu_eff_span=mu_span,
                bold_mu=finite_expected(res["bold_mu"], ~np.isfinite(res["bold_mu"]), 0.0), bold_status=res["bold_status"], physical_ok=res["physical_ok"], counters=res["counters"],
                final=run["final"], filter_init=run["filter_init"], filter_final=run["filter_final"], raw_sources=np.array([[s["bytes"]] for s in scratch_sources], float))


def expected_schema_auto(N, wins_n, nb, n_cross_total, with_control=False):
    c = lambda *s: {"shape": list(s), "dtype": "complex128"}; f = lambda *s: {"shape": list(s), "dtype": "float64"}; i = lambda *s: {"shape": list(s), "dtype": "int64"}; b = lambda *s: {"shape": list(s), "dtype": "bool"}
    s = dict(coef=c(3, wins_n, 2, N, nb), scale=f(3, wins_n, 2), power=f(3, wins_n, 2, N), var=f(3, wins_n, 2, N), flag=b(3, wins_n, 2, N), e_cadence=f(3, wins_n, N), e_const=f(3, wins_n, N),
             e_const_status=i(3, wins_n, N), rate_window=f(wins_n, N, 4), f_cross=f(wins_n, N), f_phase=f(wins_n, N), n_cross=i(wins_n, N), resid=f(wins_n, N, 2), endpoints=f(wins_n, N, 2),
             phase_ends=f(wins_n, N, 2), carrier_status=i(wins_n, N), carrier_reason=i(wins_n, N), crossing_lengths=i(wins_n, N), crossing_times=f(n_cross_total), phase_valid=b(wins_n, N),
             phase_runs=i(wins_n, N, 2), plv=f(wins_n, N, N), kuramoto=f(wins_n, 2), delivered_mean=f(wins_n + 1, N), delivered_rms=f(wins_n + 1, N), delivered_min=f(wins_n + 1, N),
             delivered_max=f(wins_n + 1, N), incoming_rms=f(wins_n, N), incoming_rms_filtered_diag=f(wins_n, N), mu_eff=f(wins_n, N, 3), mu_eff_status=i(wins_n, N), mu_eff_span=i(wins_n, N),
             bold_mu=f(N), bold_status=i(N), physical_ok=b(N), counters=f(N, 6), final=f(N, 10), filter_init=f(N), filter_final=f(N, 2), raw_sources=f(3, 1))
    if with_control:
        s["control_u"] = f(N)
    return s


def failed_observations(res):
    """Nodes whose required BOLD observation failed (normalization mean not positive and finite): a finite outcome that
    keeps the pair's raw evidence. Ordinary low-band screens and unresolved S-versus-E entries are not failures."""
    return [dict(node=int(i), reason=res["bold_reason"][i]) for i in np.flatnonzero(np.asarray(res["bold_status"]) == STATUS["unassessed"])]


def pair_record_arrays(ps, masks, sve):
    return dict(e_step=finite_expected(ps["e_step"], ~np.isfinite(ps["e_step"])), power_rel=finite_expected(ps["power_rel"], ~np.isfinite(ps["power_rel"])), power_status=ps["power_status"], power_reason=ps["power_reason"],
                cadence_rel=finite_expected(ps["cadence_rel"], ~np.isfinite(ps["cadence_rel"])), cadence_status=ps["cadence_status"], cadence_reason=ps["cadence_reason"], changed_flag=ps["changed_flag"], both_screened=ps["both_screened"],
                fc_abs=finite_expected(ps["fc_abs"], ~np.isfinite(ps["fc_abs"])), fc_status=ps["fc_status"],
                rate_mean_rel=finite_expected(ps["rate_mean_rel"], ~np.isfinite(ps["rate_mean_rel"])), rate_rms_rel=finite_expected(ps["rate_rms_rel"], ~np.isfinite(ps["rate_rms_rel"])),
                rate_rms_abs=finite_expected(ps["rate_rms_abs"], ~np.isfinite(ps["rate_rms_abs"])), f_abs=finite_expected(ps["f_abs"], ~np.isfinite(ps["f_abs"])),
                incoming_rms_abs=ps["incoming_rms_abs"], rate_step_ok=ps["rate_step_ok"], carrier_step_ok=ps["carrier_step_ok"],
                node_mask=masks["node"], rms_ok=masks["rms_ok"], carrier_ok=masks["carrier_ok"], step_ok=masks["step_ok"], physical_ok=masks["physical_ok"], incoming_ok=masks["incoming_ok"],
                S=finite_expected(sve["S"], ~np.isfinite(sve["S"])), E=finite_expected(sve["E"], ~np.isfinite(sve["E"])), s_vs_e_status=sve["status"])


def expected_schema_pair(N, wins_n, with_effect=False):
    f = lambda *s: {"shape": list(s), "dtype": "float64"}; i = lambda *s: {"shape": list(s), "dtype": "int64"}; b = lambda *s: {"shape": list(s), "dtype": "bool"}
    s = dict(e_step=f(3, wins_n, N), power_rel=f(3, wins_n, N), power_status=i(3, wins_n, N), power_reason=i(3, wins_n, N), cadence_rel=f(3, wins_n, N), cadence_status=i(3, wins_n, N), cadence_reason=i(3, wins_n, N), changed_flag=b(3, wins_n, N),
             both_screened=b(3, wins_n, N), fc_abs=f(3, wins_n, N, N), fc_status=i(3, wins_n, N, N), rate_mean_rel=f(wins_n, N), rate_rms_rel=f(wins_n, N), rate_rms_abs=f(wins_n, N), f_abs=f(wins_n, N),
             incoming_rms_abs=f(wins_n, N), rate_step_ok=b(wins_n, N), carrier_step_ok=b(wins_n, N), node_mask=b(wins_n, N), rms_ok=b(wins_n, N), carrier_ok=b(wins_n, N), step_ok=b(wins_n, N),
             physical_ok=b(N), incoming_ok=b(wins_n, N), S=f(3, wins_n, N), E=f(3, wins_n, N), s_vs_e_status=i(3, wins_n, N))
    if with_effect:
        s.update(effect_rms=b(wins_n, N), effect_freq=b(wins_n, N), d_rms=f(2, wins_n, N), d_freq=f(2, wins_n, N), effect_eligible=b(wins_n, N), rms_size_ok=b(wins_n, N), rms_resolved=b(wins_n, N))
    return s


def archive_sub(st, run, scratch_sources):
    return dict(ref_rate=st["ref_rate"], exact_t0_rate=st["exact_t0_rate"], tail_rate_max=st["tail_rate_max"], state_norm_t0=st["state_norm_t0"], tail_state_norm_max=st["tail_state_norm_max"],
                tail_state_norm_last=st["tail_state_norm_last"], component_max=st["component_max"], tail_rms=st["tail_rms"], tail_gamma_fraction=st["tail_gamma_fraction"], tail_grid=st["tail_grid"],
                tail_index=st["tail_index"], tail_states=run["tail_states"], x0=st["x0"], final=run["final"], filter_init=run["filter_init"], filter_final=run["filter_final"],
                counters=np.array([run["acc"]["rmin"], run["acc"]["rmax"], run["acc"]["pvmin"], run["acc"]["pvmax"], run["acc"]["nneg"], run["acc"]["nhigh"]], float).T,
                raw_sources=np.array([[s["bytes"]] for s in scratch_sources], float))


def expected_schema_sub(N, n_tail):
    f = lambda *s: {"shape": list(s), "dtype": "float64"}; i = lambda *s: {"shape": list(s), "dtype": "int64"}
    return dict(ref_rate=f(N), exact_t0_rate=f(N), tail_rate_max=f(N), state_norm_t0=f(N), tail_state_norm_max=f(N), tail_state_norm_last=f(N), component_max=f(N, 10), tail_rms=f(N),
                tail_gamma_fraction=f(N), tail_grid=f(n_tail), tail_index=i(n_tail), tail_states=f(n_tail, N, 10), x0=f(N, 10), final=f(N, 10), filter_init=f(N), filter_final=f(N, 2), counters=f(N, 6),
                raw_sources=f(3, 1), interaction_ratio=f(N))


def expected_bytes(schema):
    return int(sum(np.prod(v["shape"]) * (16 if v["dtype"] == "complex128" else 1 if v["dtype"] == "bool" else 8) for v in schema.values()) * 1.05 + 65536)


# ------------------------------------------------------------------ record execution -----------------
def execute(S, c, x0, p, G, m, modal, scratch_root, control_u=None, tail_states=False, r0=None):
    """Integrate one record into scratch and analyze it; returns scratch, run, results and timings. The scratch object
    is attached to the exception on failure so the controller can account for its files."""
    sc = Scratch(scratch_root, c["id"], S["net"]["N"], c["dt"], c["T"])
    try:
        t0 = time.time(); run = run_record(S, c, x0, p, G, m, modal, sc, tail_states=tail_states); sc.flush(); run_s = time.time() - t0
        t0 = time.time()
        if c["kind"] == "subcritical_return":
            s = S["sub"][str(c["alpha"])]; st = return_stats(S, s, dict(c, x0=x0, r0=r0), run, sc, s["x"].reshape(-1, 10), s["r"])
            return dict(run=run, scratch=sc, stats=st, raw=np.asarray(sc.maps["raw"]).copy(), run_s=run_s, analysis_s=time.time() - t0)
        res = analyze_record(S, c, sc, run, p, G, m, control_u=control_u)
        return dict(run=run, scratch=sc, res=res, run_s=run_s, analysis_s=time.time() - t0)
    except Exception as e:
        e.scratch = sc; raise


def save_record(out_dir, cid, arrays, expected, ident, meta, emeta, raw_sources, st):
    base = os.path.join(out_dir, "records", cid)
    rec = rs.save_archive(base, ident, arrays, expected, meta, emeta, raw_sources=[s["path"] for s in raw_sources])
    rs.load_archive(base, ident, expected, emeta)
    st["alloc"] += os.path.getsize(base + ".npz") + os.path.getsize(base + ".json")
    return base, rec


def _tolist(d):
    return {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in d.items()}


def _dump(out_dir, name, obj, st):
    p = os.path.join(out_dir, name)
    with open(p, "x") as fh:
        json.dump(obj, fh, indent=1, allow_nan=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    st["alloc"] += os.path.getsize(p)


def launch(caps, ledger_path, accepted, pins_fn, acceptance, costs, out_dir=OUT, scratch_root=SCRATCH):
    """Serial guarded Stage-3 execution. Explicit finite scientific failures (ScientificFailure) mark that case and its
    pair failed, keep their scratch, and let the other predeclared cases continue. Nonfinite state or observation data
    (FloatingPointError from the kernel or the observation checks), integrity, unexpected-exception and resource failures
    stop new submissions. A pair whose required BOLD observation failed at any node (a finite outcome recorded in
    bold_status) keeps its raw scratch with the reasons instead of retiring it; neural decisions are unaffected. Scratch
    is accounted from the files actually present, including after a failure; every second and byte is charged."""
    global TICK
    ledger = rs.Ledger(ledger_path); threads = rs.enforce_threads(); p0 = pins_fn()
    t_open = time.time(); ledger.add(kind="stage_open", stage=3, t0=t_open)
    st = dict(charged=0.0, alloc=0, recorded_output=0, owns_output=False, cur="setup", cur_t0=t_open, live_scratch=0)
    status, err, stop = "failed", None, None; results = {}; decisions = {}; selection = None; controls = {}; effects = {}; subs = {}; returns = {}; interactions = {}; failures = []; retained = []
    base_proc = ledger.processing_s()

    def live_scratch():
        return rs.dir_bytes(scratch_root) if os.path.isdir(scratch_root) else 0

    def cap_check(proc_reserve, out_reserve, scratch_reserve, where):
        now = time.time(); st["live_scratch"] = live_scratch()
        if base_proc + (now - t_open) + proc_reserve + caps["summary_reserve_s"] > caps["processing_s"]:
            raise RuntimeError(f"R1 processing cap ({where})")
        if ledger.elapsed_s(now) + proc_reserve + caps["summary_reserve_s"] > caps["elapsed_s"]:
            raise RuntimeError(f"R1 elapsed cap ({where})")
        if ledger.output_bytes() + st["alloc"] + out_reserve > caps["output_bytes"]:
            raise RuntimeError(f"R1 output cap ({where})")
        if st["live_scratch"] + scratch_reserve > caps["scratch_bytes"]:
            raise RuntimeError(f"scratch cap ({where})")
        if rs.rss_bytes() > caps["rss_bytes"]:
            raise RuntimeError(f"RSS cap ({where})")

    def close_row(kind, job, **extra):
        if st["owns_output"]:
            st["alloc"] = max(st["alloc"], rs.dir_bytes(out_dir) - st["recorded_output"])
        st["live_scratch"] = live_scratch(); wall = time.time() - st["cur_t0"]; st["charged"] += wall
        ledger.add(kind=kind, job=job, charged_s=wall, wall_s=wall, output_bytes=st["alloc"], rss_bytes=rs.rss_bytes(), live_scratch_bytes=st["live_scratch"], **extra)
        st["recorded_output"] += st["alloc"]; st["alloc"] = 0; st["cur_t0"] = time.time()

    def reserve(c):
        n = rc.steps(c["T"], c["dt"]); proc = n * costs["us_per_step"] * 1e-6 * 1.3 + costs["analysis_s_per_record"]
        scr = n * S["net"]["N"] * 8 + (n // rc.steps(rc.STORE_R, c["dt"])) * S["net"]["N"] * 8 + (n // rc.steps(rc.STORE_Z, c["dt"])) * S["net"]["N"] * 16
        return proc, costs["record_bytes"], scr

    def retire_entries(entries):
        for base, ident, expected, emeta, _, _ in entries:
            rs.retire(base, ident, expected, emeta, scratch_root=rc.SCRATCH)
        st["live_scratch"] = live_scratch()

    def settle_pair(entries, label, records):
        """Retire the pair's scratch after validation unless a required observation failed at any node of either record,
        in which case the raw evidence stays with its reasons (a finite outcome; decisions unaffected)."""
        reasons = {cid: failed_observations(res) for cid, res in records.items()}
        if not any(reasons.values()):
            retire_entries(entries); return False
        rec = dict(pair=label, reasons=reasons, archives=[e[0] for e in entries], scratch=[p for e in entries for p in e[5]], bytes=int(sum(e[4] for e in entries)))
        retained.append(rec); st["live_scratch"] = live_scratch()
        ledger.add(kind="job_done", job=f"{label} scratch retained", charged_s=0.0, wall_s=0.0, output_bytes=0, live_scratch_bytes=st["live_scratch"], retained_bytes=rec["bytes"],
                   n_failed_observations=sum(len(v) for v in reasons.values()), note="required BOLD observation failed at some node; raw evidence kept, not retired")
        return True

    def finite_failure(label, exc, scratch_objs):
        failures.append(dict(case=label, error=repr(exc), kind="finite_scientific", scratch_kept=[p for sc in scratch_objs for p in getattr(sc, "paths", {}).values()]))
        close_row("job_failed", label, error=repr(exc), failure_kind="finite_scientific")

    def run_pair(cases_by_dt, runner):
        """Execute the coarse and fine records; a finite failure of either marks the pair; other exceptions propagate."""
        done = {}
        for dt in rq.S3_STEPS:
            c = cases_by_dt[dt]; st["cur"], st["cur_t0"] = c["id"], time.time()
            proc, ob, scr = reserve(c); cap_check(proc, ob, scr, c["id"]); rs.guard(p0, pins_fn())
            try:
                ex = runner(c)
            except ScientificFailure as e:                      # explicit finite outcomes only; nonfinite data (FloatingPointError) stop submissions
                finite_failure(c["id"], e, [getattr(e, "scratch", None)]); return None
            done[dt] = (c, ex); close_row("job_done", c["id"], steps=rc.steps(c["T"], c["dt"]), run_s=ex.get("run_s"), analysis_s=ex.get("analysis_s"))
        return done

    TICK = lambda where: cap_check(0.0, 0.0, 0.0, where)
    try:
        os.makedirs(out_dir, exist_ok=False); st["owns_output"] = True; os.makedirs(scratch_root, exist_ok=True)
        cap_check(5.0, 1e6, 0, "setup"); rs.guard(p0, pins_fn())
        S = setup(); M = manifest(S); setup_data = M.pop("_setup"); charts = setup_data["charts"]; ics = setup_data["ics"]
        bad = manifest_mismatches(accepted, M)
        if bad:
            raise RuntimeError(f"manifest differs from the accepted preflight manifest: {bad[:3]} ({len(bad)} differences)")
        arr = setup_arrays(S, setup_data); bad = setup_binding(M, arr)
        if bad:
            raise RuntimeError(f"setup arrays do not reproduce the manifest hashes: {bad[:3]}")
        N = S["net"]["N"]; P = S["parent"]; net = S["net"]; wins_n = len(WINDOWS)
        save_record(out_dir, "stage3_setup", arr, expected_schema_setup(N, M), dict(case="stage3_setup", release="37d2cc7", acceptance=acceptance), dict(pins=p0, manifest_charts=M["charts"], manifest_initial_states=M["initial_states"]),
                    dict(pins=p0, manifest_charts=M["charts"], manifest_initial_states=M["initial_states"]), [], st)
        mpath = os.path.join(out_dir, "stage3_manifest.json")
        with open(mpath, "x") as fh:
            json.dump(dict(acceptance=acceptance, manifest=M, parent=S["parent"], R1=S["R1"], predecessors=S["predecessors"], pins=p0, threads=threads, costs=costs,
                           subcritical_settings={a: ({k: v for k, v in s.items() if k not in ("x", "u", "r", "p", "lam")} if s else None) for a, s in S["sub"].items()},
                           status_codes=STATUS, carrier_reason_codes=CARRIER_REASONS, compare_reason_codes=COMPARE_REASONS, mu_eff_span_codes={"exact": 0, "inside_span": 1, "outside_span": 2, "outside_domain": 3, "unassessed": 4}), fh, indent=1, default=str)
        st["alloc"] += os.path.getsize(mpath); close_row("job_done", "setup")
        G_of = {(c["alpha"], c["beta_over_H"], c["ell"]): c["G"] for c in M["autonomous"]}
        # autonomous records, pair by pair
        for a in rq.ALPHAS:
            for bov in rq.BETAS:
                for ell in rq.ELL_S3:
                    for ic in rq.IC_S3:
                        key = (a, bov, ell, ic); cases = {c["dt"]: c for c in M["autonomous"] if (c["alpha"], c["beta_over_H"], c["ell"], c["ic"]) == key}
                        if any(c["status"] != "ok" for c in cases.values()):
                            results[key] = dict(status="unlaunched", reason="initialization unavailable"); continue
                        ch = charts[bov]; x0 = ics[(bov, ic)]["x0"]; modal = (ch["x_star"], ch["p"]); inp = setup_data["inputs"][(a, bov, ell)]
                        done = run_pair(cases, lambda c: execute(S, c, x0, inp["p"], c["G"], P["m"], modal, scratch_root))
                        if done is None:
                            results[key] = dict(status="failed", reason="finite scientific failure in one record; scratch kept"); continue
                        st["cur"], st["cur_t0"] = f"pair a{a} b{bov:g} ell{ell:g} ic{ic}", time.time()
                        co, fi = done[rq.S3_STEPS[0]][1]["res"], done[rq.S3_STEPS[1]][1]["res"]
                        ps = pair_stats(co, fi, wins_n); masks = regime_masks(co, fi, ps); sve = s_vs_e(co, fi, ps); entries = []
                        for dt in rq.S3_STEPS:
                            c, ex = done[dt]; srcs = ex["scratch"].sources(); arrays = archive_auto(ex["res"], ex["run"], srcs)
                            expected = expected_schema_auto(N, wins_n, arrays["coef"].shape[4], int(arrays["crossing_times"].size))
                            ident = dict(case=c["id"], release="37d2cc7", acceptance=acceptance, x0_sha=c["x0_sha"], chart_sha=c["chart_sha"])
                            meta = dict(case=c, pins=p0, raw_sources=srcs, carrier_reasons=ex["res"]["carrier_reason_text"], bold_reasons=ex["res"]["bold_reason"], mu_eff=ex["res"]["mu_eff"]); emeta = dict(case=c, pins=p0)
                            base, rec = save_record(out_dir, c["id"], arrays, expected, ident, meta, emeta, srcs, st); entries.append((base, ident, expected, emeta, ex["scratch"].bytes(), list(ex["scratch"].paths.values())))
                        pid = f"s3_pair_a{a}_b{bov:g}_ell{ell:g}_ic{ic}"; parr = pair_record_arrays(ps, masks, sve)
                        save_record(out_dir, pid, parr, expected_schema_pair(N, wins_n), dict(case=pid, release="37d2cc7", acceptance=acceptance), dict(pair=[cases[d]["id"] for d in rq.S3_STEPS], pins=p0), dict(pair=[cases[d]["id"] for d in rq.S3_STEPS], pins=p0), [], st)
                        kept = settle_pair(entries, pid, {done[dt][0]["id"]: done[dt][1]["res"] for dt in rq.S3_STEPS})
                        results[key] = dict(status="ok", masks=masks, sve=sve, ps=ps, co=co, fi=fi, control_u={dt: done[dt][1]["res"]["delivered"]["mean"][wins_n] for dt in rq.S3_STEPS},
                                            locking={str(dt): locking(done[dt][1]["res"], [tuple(w) for w in WINDOWS]) for dt in rq.S3_STEPS}, x0=x0, modal=modal, scratch_retained=kept,
                                            failed_observations={done[dt][0]["id"]: failed_observations(done[dt][1]["res"]) for dt in rq.S3_STEPS})
                        close_row("job_done", st["cur"])
        # decisions and control selection, persisted before any control runs
        st["cur"], st["cur_t0"] = "decision_autonomous", time.time()
        for a in rq.ALPHAS:
            for bov in rq.BETAS:
                for ell in rq.ELL_S3:
                    decisions[(a, bov, ell)] = setting_decision(results, a, bov, ell)
        selection = select_controls(decisions, G_of)
        _dump(out_dir, "stage3_selection.json", dict(selection=selection, decisions={f"a{k[0]}_b{k[1]:g}_ell{k[2]:g}": _tolist(d) for k, d in decisions.items()}, acceptance=acceptance), st)
        close_row("job_done", "decision_autonomous")
        # matched controls
        slot = 0
        for a in rq.ALPHAS:
            for s in selection[str(a)]["selected"]:
                bov, ell = s["beta_over_H"], s["ell"]; ch = charts[bov]; modal = (ch["x_star"], ch["p"]); masks_by_ic = []
                for ic in rq.IC_S3:
                    key = (a, bov, ell, ic); conn = results[key]
                    cases = {dt: dict(stage=3, kind="matched_control", alpha=a, beta_over_H=bov, ell=ell, ic=ic, dt=dt, T=T_AUTO, windows=list(WINDOWS), norm=list(NORM), id=control_id(a, bov, ell, ic, dt),
                                      slot=slot, connected=auto_id(a, bov, ell, ic, dt), x0_sha=sha_arr(conn["x0"]), control_u_sha=sha_arr(conn["control_u"][dt])) for dt in rq.S3_STEPS}
                    done = run_pair(cases, lambda c: execute(S, c, conn["x0"], conn["control_u"][c["dt"]], 0.0, 0.0, modal, scratch_root, control_u=conn["control_u"][c["dt"]]))
                    if done is None:
                        controls[key] = dict(status="failed"); continue
                    st["cur"], st["cur_t0"] = f"control pair a{a} b{bov:g} ell{ell:g} ic{ic}", time.time()
                    co, fi = done[rq.S3_STEPS[0]][1]["res"], done[rq.S3_STEPS[1]][1]["res"]; ps = pair_stats(co, fi, wins_n); masks = regime_masks(co, fi, ps); sve = s_vs_e(co, fi, ps); entries = []
                    for dt in rq.S3_STEPS:
                        c, ex = done[dt]; srcs = ex["scratch"].sources(); arrays = archive_auto(ex["res"], ex["run"], srcs); arrays["control_u"] = np.asarray(conn["control_u"][dt], float)
                        expected = expected_schema_auto(N, wins_n, arrays["coef"].shape[4], int(arrays["crossing_times"].size), with_control=True)
                        ident = dict(case=c["id"], release="37d2cc7", acceptance=acceptance, x0_sha=c["x0_sha"], control_u_sha=c["control_u_sha"])
                        meta = dict(case=c, pins=p0, raw_sources=srcs, carrier_reasons=ex["res"]["carrier_reason_text"], bold_reasons=ex["res"]["bold_reason"], mu_eff=ex["res"]["mu_eff"]); emeta = dict(case=c, pins=p0)
                        base, rec = save_record(out_dir, c["id"], arrays, expected, ident, meta, emeta, srcs, st); entries.append((base, ident, expected, emeta, ex["scratch"].bytes(), list(ex["scratch"].paths.values())))
                    em = effect_masks(dict(co=conn["co"], fi=conn["fi"]), dict(co=co, fi=fi), conn["ps"], ps); masks_by_ic.append(em)
                    pid = f"s3_ctrlpair_a{a}_b{bov:g}_ell{ell:g}_ic{ic}"
                    parr = dict(pair_record_arrays(ps, masks, sve), effect_rms=em["rms"], effect_freq=em["freq"], d_rms=em["d_rms"], d_freq=em["d_freq"], effect_eligible=em["eligible"], rms_size_ok=em["rms_size_ok"], rms_resolved=em["rms_resolved"])
                    save_record(out_dir, pid, parr, expected_schema_pair(N, wins_n, with_effect=True), dict(case=pid, release="37d2cc7", acceptance=acceptance), dict(pins=p0), dict(pins=p0), [], st)
                    kept = settle_pair(entries, pid, {done[dt][0]["id"]: done[dt][1]["res"] for dt in rq.S3_STEPS})
                    controls[key] = dict(status="ok", masks=masks, ps=ps, effect=em, scratch_retained=kept, failed_observations={done[dt][0]["id"]: failed_observations(done[dt][1]["res"]) for dt in rq.S3_STEPS})
                    close_row("job_done", st["cur"])
                slot += 1
                if all(controls.get((a, bov, ell, ic), {}).get("status") == "ok" for ic in rq.IC_S3):
                    effects[(a, bov, ell)] = effect_decision(masks_by_ic)
                else:
                    effects[(a, bov, ell)] = dict(status="unassessed", reason="a control pair failed")
        # subcritical returns
        for a in ("0", "1"):
            s = S["sub"][a]
            if s is None:
                subs[a] = dict(status="unavailable"); continue
            pert = setup_data["perts"][a]; x_star = s["x"].reshape(N, 10); modal = (x_star, pert["p"]); ok_ic = {}
            for ic in rq.IC_S3:
                x0 = x_star + pert["dx"][ic]; r0 = nodes.sigmoid(x0[:, 0] + x0[:, 2] + x0[:, 4], nodes.V0_P2); done = {}; failed = False
                for arm in ("connected", "disconnected"):
                    cases = {dt: [cc for cc in M["subcritical"] if cc["id"] == sub_id(int(a), ic, arm, dt)][0] for dt in rq.S3_STEPS}
                    if arm == "connected":
                        inp = rc.inputs(s["I"], s["alpha"], s["beta_over_H"], s["G"], s["m"], net); p, G = inp["p"], s["G"]
                    else:
                        p, G = s["u"], 0.0
                    d2 = run_pair(cases, lambda c: execute(S, c, x0, p, G, s["m"], modal, scratch_root, tail_states=True, r0=r0))
                    if d2 is None:
                        failed = True; break
                    for dt in rq.S3_STEPS:
                        done[(arm, dt)] = d2[dt]
                if failed:
                    returns[(a, ic)] = dict(status="failed"); ok_ic[ic] = None; continue
                st["cur"], st["cur_t0"] = f"subcritical a{a} ic{ic}", time.time(); entries = []
                for arm in ("connected", "disconnected"):
                    co, fi = done[(arm, rq.S3_STEPS[0])][1]["stats"], done[(arm, rq.S3_STEPS[1])][1]["stats"]; returns[(a, ic, arm)] = return_decision(co, fi)
                inter = {dt: interaction_stat(done[("connected", dt)][1]["raw"], done[("disconnected", dt)][1]["raw"], s["r"], dt, s["early"]) for dt in rq.S3_STEPS}
                dc, nc_ = arm_step_discrepancy(done[("connected", rq.S3_STEPS[0])][1]["raw"], done[("connected", rq.S3_STEPS[1])][1]["raw"], rq.S3_STEPS[0], rq.S3_STEPS[1], s["early"])
                dd, _ = arm_step_discrepancy(done[("disconnected", rq.S3_STEPS[0])][1]["raw"], done[("disconnected", rq.S3_STEPS[1])][1]["raw"], rq.S3_STEPS[0], rq.S3_STEPS[1], s["early"])
                idec = interaction_decision(inter[rq.S3_STEPS[0]], inter[rq.S3_STEPS[1]], dc, dd); ok_ic[ic] = idec["mask"]
                interactions[(a, ic)] = interaction_record(idec, inter[rq.S3_STEPS[0]], inter[rq.S3_STEPS[1]], dc, dd, nc_)
                for (arm, dt), (c, ex) in done.items():
                    srcs = ex["scratch"].sources(); arrays = archive_sub(ex["stats"], ex["run"], srcs); arrays["interaction_ratio"] = np.asarray(inter[dt]["ratio"], float)
                    expected = expected_schema_sub(N, int(ex["run"]["tail_states"].shape[0]))
                    ident = dict(case=c["id"], release="37d2cc7", acceptance=acceptance, x0_sha=c["x0_sha"]); meta = dict(case=c, pins=p0, raw_sources=srcs); emeta = dict(case=c, pins=p0)
                    base, rec = save_record(out_dir, c["id"], arrays, expected, ident, meta, emeta, srcs, st); entries.append((base, ident, expected, emeta, ex["scratch"].bytes(), list(ex["scratch"].paths.values())))
                retire_entries(entries); close_row("job_done", st["cur"])
            common = [m for m in ok_ic.values() if m is not None]
            inter_common = np.logical_and.reduce(common) if len(common) == len(rq.IC_S3) else None
            subs[a] = dict(status="ok", setting=s["id"], damping=s["damping"], T=s["T"], early=s["early"], eig_residual_max=pert["eig_residual_max"],
                           interaction_common_regions=int(inter_common.sum()) if inter_common is not None else None, interaction_effect=bool(inter_common.sum() >= EFFECT_NODES) if inter_common is not None else None,
                           interaction_status="ok" if inter_common is not None else "unassessed", stage2_response=s["stage2_response"])
        st["cur"], st["cur_t0"] = "decision", time.time()
        _dump(out_dir, "T03_regime_map_native.json", dict(settings={f"a{k[0]}_b{k[1]:g}_ell{k[2]:g}": _tolist(d) for k, d in decisions.items()},
                                                          locking={f"a{k[0]}_b{k[1]:g}_ell{k[2]:g}_ic{k[3]}": v["locking"] for k, v in results.items() if v.get("status") == "ok"},
                                                          unlaunched_or_failed={f"a{k[0]}_b{k[1]:g}_ell{k[2]:g}_ic{k[3]}": v for k, v in results.items() if v.get("status") != "ok"}, failures=failures,
                                                          retained_scratch=retained, failed_observations={f"a{k[0]}_b{k[1]:g}_ell{k[2]:g}_ic{k[3]}": v["failed_observations"] for k, v in results.items() if v.get("status") == "ok"},
                                                          acceptance=acceptance), st)
        _dump(out_dir, "T03_controls.json", dict(selection=selection, effects={f"a{k[0]}_b{k[1]:g}_ell{k[2]:g}": _tolist(d) for k, d in effects.items()},
                                                 control_status={f"a{k[0]}_b{k[1]:g}_ell{k[2]:g}_ic{k[3]}": v.get("status") for k, v in controls.items()}, acceptance=acceptance), st)
        _dump(out_dir, "T03_subcritical.json", dict(settings=subs, returns={"_".join(str(x) for x in k): _tolist(d) for k, d in returns.items()},
                                                    interactions={f"a{k[0]}_ic{k[1]}": _tolist(d) for k, d in interactions.items()}, acceptance=acceptance), st)
        rs.guard(p0, pins_fn()); close_row("job_done", "decision"); cap_check(0.0, 65536, 0, "final record")
        status = "ok" if not failures else "ok_with_finite_failures"
    except Exception as e:
        err = repr(e); stop = "integrity_or_resource_or_unexpected"; close_row("job_failed", st["cur"], error=err, failure_kind=stop)
    finally:
        TICK = None; t_close = time.time(); st["live_scratch"] = live_scratch()
        ledger.add(kind="job_done", job="stage3_overhead", charged_s=max(t_close - t_open - st["charged"], 0.0), wall_s=0.0, output_bytes=0, live_scratch_bytes=st["live_scratch"])
        ledger.add(kind="stage_interval", stage=3, t0=t_open, t1=t_close, status=status, error=err)
        if st["owns_output"]:
            with open(os.path.join(out_dir, "stage3_launch_record.json"), "x") as fh:
                json.dump(dict(status=status, error=err, stop_kind=stop, failed_case=st["cur"] if status == "failed" else None, finite_failures=failures, retained_scratch=retained, acceptance=acceptance, threads=threads, pins=p0,
                               wall_s=t_close - t_open, n_results=len(results), n_controls=len(controls), n_subcritical=len(returns), live_scratch_bytes=st["live_scratch"],
                               scratch_files=sorted(os.listdir(scratch_root)) if os.path.isdir(scratch_root) else [], selection=selection), fh, indent=1, default=str)
            deficit = max(0, rs.dir_bytes(out_dir) - st["recorded_output"])
            ledger.add(kind="job_done", job="stage3_closure_bytes", charged_s=0.0, wall_s=0.0, output_bytes=deficit, live_scratch_bytes=st["live_scratch"], note="closing record and any uncharged partial files; live scratch measured from files present")
    return dict(status=status, error=err, results=results, decisions=decisions, selection=selection, controls=controls, effects=effects, returns=returns, interactions=interactions, failures=failures)
