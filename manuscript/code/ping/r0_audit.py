"""TN0486 R0 (campaign v3): T00 provenance, T01 observation contract, T02 algebraic family atlas.

Release: notes/2026-10-17_kaiti_campaign_review/R0_release.md (346ac33). Tier 0 only: no neural
integration, no noise path, no cycle shooting, no network search. Every check's formula, fixture,
scale and tolerance is fixed in this file and committed before the single released execution.

    OMP_NUM_THREADS=1 ../.venv/bin/python r0_audit.py      # writes notes/2026-10-17_klaus_campaign_review/R0/

Thin wrappers around the audited modules (nodes, normal_form, network_fields, network82_auto._obs/spec/
stats_from_coeffs, hemodynamics.linear_exact, noise_compare.butter2_*); no numerical kernel is copied.

Conventions
  Accelerated field  dx/dt = k F(x; I), k = 40 / f_H,old; original state coordinates; the odd components
                     are auxiliary (physical velocity = k * stored value); rate map and input units unchanged.
  Drive              X_i = 270 r_i + p_i + xi_i + G sum_j W_ij (r_j - m_j) = 270 r_i + I_i + xi_i + G sum_j W_ij r_j,
                     I_i = p_i - G sum_j W_ij m_j; X carries no factor k.
  Noise (declared)   dx = F dt + b sigma_old dW  ->  dx = k F dt + sqrt(k) b sigma_old dW; at the accelerated
                     port k b the input amplitude is sigma_old / sqrt(k). No noise is drawn in R0.
"""
import hashlib, json, os, platform, resource, sys, time

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import scipy
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
OUT = os.path.join(ROOT, "notes", "2026-10-17_klaus_campaign_review", "R0")
AUDIT_JSON = os.path.join(ROOT, "notes", "2026-10-17_kaiti_strategy", "shared_timescale_audit.json")

# ------------------------------------------------------------------ frozen constants and tolerances --
PIN = dict(I_H=354.2752733661519, f_H_old=32.25751290304376, k=1.2400212043695926)
MU_TARGETS = (-4.0, -2.0, -1.0, 1.0, 2.0, 4.0)          # s^-1, Re of the accelerated critical eigenvalue
N_GRID = 41
TOL = dict(
    reused_identity=1e-9,          # timescale-audit thresholds, unchanged
    algebra=1e-10,                 # new drive/observation identities and covariance closure (scale-normalized)
    growth_root_per_s=1e-8,        # |Re lambda - mu|
    hopf_freq_hz=1e-8,             # |k f_H,old - 40|
    residual_scaled=1e-10,         # equilibrium / eigenvector residuals against term norms
    continuation_overlap=0.95,     # |q_prev^H q| below this between neighbours = ambiguity (failure)
    lam_I_fd_rel=1e-6, lam_I_fd_step=0.1,    # central-FD cross-check of d lambda / dI; step 0.1 input units (truncation ~1e-8 rel)
    hemo_transfer_rel=1e-6,        # linear_exact vs analytic transfer at 0.05 Hz, relative to the sinusoid amplitude
    baseline_abs=5e-7,             # reproduction of the 6-decimal target baselines 0.192051 / 0.311253
)
BASELINES = dict(mean_only_rmse=0.192051, zero_rmse=0.311253)
STORE, BURN, WIN = 1e-3, 100.0, 1000.0                    # frozen observation grid (network82_auto)

# synthetic observation fixture (prescribed signals; not noise, not a neural integration)
FIX = dict(
    N=6, G=2.5, I0=354.0, m0=0.5, beta=-3.0,
    rho=[1.2, -0.4, 0.3, -1.1, 0.0, 0.0],
    W=[[0, 1.0, 0.5, 0, 0.2, 0.3],
       [0.8, 0, 0.2, 0.3, 0, 0.1],
       [0.5, 0.1, 0, 1.0, 0, 0.4],
       [0, 0.3, 0.9, 0, 0.2, 0],
       [0.1, 0, 0.3, 0.6, 0, 0.2],
       [0, 0, 0, 0, 0, 0]],                               # row 5 receives nothing (constant node)
    m=[0.45, 0.50, 0.55, 0.40, 0.48, 0.50],
    r0=[0.50, 0.45, 0.55, 0.40, 0.48, 0.50], a_slow=[0.02, 0.015, 0.01, 0.025, 0.02, 0.0],
    a_fast=[0.05, 0.04, 0.03, 0.06, 0.05, 0.0], a_own=[0.01, 0.02, 0.015, 0.005, 0.01, 0.0],
    ph_own=[0.0, 1.0, 2.0, 3.0, 4.0, 0.0],
    d_slow=[3.0, -2.0, 1.5, 2.5, 1.0, 0.0], d_fast=[5.0, 4.0, -3.0, 2.0, 1.0, 0.0],
    p=[354.0, 340.0, 360.0, 300.0, -500.0, 377.0],        # node 4: negative mean drive; node 5: X = 135 + 377 = 512 exactly
    f_slow=0.05, f_fast=1.0, f_own=0.03,
)
REGULAR = (0, 1, 2, 3)

sys.path.insert(0, HERE)
import nodes, normal_form as nf, network_fields as nfd, hemodynamics as hd, noise_compare as nc  # noqa: E402
import network82_auto as au, network82 as n82, network82_calib as cal, synaptic_drive as sd, ou_pilot as op  # noqa: E402

SOURCE_FILES = ["r0_audit.py", "nodes.py", "normal_form.py", "network_fields.py", "hemodynamics.py", "noise_compare.py",
                "network82_auto.py", "network82_het.py", "network82.py", "network82_calib.py", "synaptic_drive.py", "ou_pilot.py"]
DATA_FILES = ["../data/sc_enigma82/strucMatrix_with_sctx.csv", "../data/sc_enigma82/strucLabels_with_sctx.csv",
              "../data/fc_enigma_hcp/funcMatrix_with_sctx.csv", "../data/fc_enigma_hcp/funcLabels_with_sctx.csv"]
REFERENCE_FILES = ["notes/2026-10-17_kaiti_strategy/shared_timescale_audit.json",
                   "notes/2026-10-17_kaiti_strategy/audit_shared_timescale.py",
                   "notes/2026-10-17_kaiti_campaign_review/R0_release.md",
                   "notes/2026-10-17_kaiti_campaign_review/v3_agreement.md"] + \
                  [f"notes/2026-10-17_klaus_campaign_review/source_v3/{f}" for f in (
                      "CHANGES_v3.md", "TN0486_mechanism_matrix_v3.csv", "TN0486_release_brief_v3.md",
                      "TN0486_simulation_campaign_v3.pdf", "TN0486_simulation_campaign_v3.tex", "TN0486_task_tracker_v3.csv",
                      "sl_consistency_appendix.tex", "sl_consistency_original.tex")]


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def hashes():
    h = {f"manuscript/code/ping/{f}": sha(os.path.join(HERE, f)) for f in SOURCE_FILES}
    h.update({os.path.relpath(os.path.join(HERE, f), ROOT): sha(os.path.join(HERE, f)) for f in DATA_FILES})
    h.update({f: sha(os.path.join(ROOT, f)) for f in REFERENCE_FILES})
    return h


LEDGER = []


def check(task, cid, value, tol, formula, scale=None, absolute=None, extra=None, kind="max"):
    """Record one check; value <= tol passes (kind 'max') or value >= tol passes (kind 'min')."""
    fin = bool(np.isfinite(value))
    ok = bool(fin and (value <= tol if kind == "max" else value >= tol))
    LEDGER.append(dict(task=task, id=cid, formula=formula, value=float(value) if fin else None, tolerance=float(tol), comparison=kind,
                       scale=None if scale is None else float(scale), absolute=None if absolute is None else float(absolute),
                       passed=ok, **({} if extra is None else dict(extra=extra))))
    return ok


def cplx(z):
    z = np.asarray(z)
    return np.stack([z.real, z.imag], axis=-1).tolist()


# ------------------------------------------------------------------ T00 --------------------------------
def t00():
    node = nodes.NMM1
    audit = json.load(open(AUDIT_JSON))
    cited = audit["source_sha256"]
    match = {f: sha(os.path.join(ROOT, f)) == h for f, h in cited.items()}
    check("T00", "audit_source_hashes_match", 0.0 if all(match.values()) else 1.0, 0.0,
          "sha256 of each source cited by shared_timescale_audit.json equals its cited hash", extra=match)
    ih, xh, lam, rest, slope = nf.hopf(node, 353.0, 356.0)
    base = nf.normal_form(node, ih, xh)
    k = PIN["k"]
    rel = lambda a, b: float(abs(a - b) / abs(b))
    check("T00", "hopf_input_reproduced", rel(ih, audit["hopf_input"]), TOL["reused_identity"], "|I_H - I_H,audit| / I_H,audit")
    check("T00", "hopf_frequency_reproduced", rel(base["f_hz"], audit["old_hopf_frequency_hz"]), TOL["reused_identity"],
          "|f_H,old - audit| / audit")
    check("T00", "multiplier_reproduced", rel(40.0 / base["f_hz"], audit["kinetic_multiplier"]), TOL["reused_identity"],
          "|40/f_H,old - k_audit| / k_audit")
    c_new = k * base["c1"]
    check("T00", "cubic_reproduced", float(abs(c_new - complex(*audit["cubic_new"])) / abs(complex(*audit["cubic_new"]))),
          TOL["reused_identity"], "|k c1,old - c_new,audit| / |c_new,audit|")
    for v in ("I_H", "f_H_old", "k"):
        ref = {"I_H": audit["hopf_input"], "f_H_old": audit["old_hopf_frequency_hz"], "k": audit["kinetic_multiplier"]}[v]
        check("T00", f"release_pin_{v}_equals_audit", rel(PIN[v], ref), 0.0, "release pin equals audit value exactly")
    # ports and constants
    M, b_tonic, d_dir = sd.drive_constants(dict(name="NMM1", par=1.0))
    check("T00", "drive_M_is_270", abs(M - 270.0), 0.0, "M = C[P2<-P2] + C[PV<-P2] = 70 + 200")
    check("T00", "drive_direct_gain_is_1", abs(d_dir - 1.0), 0.0, "direct-input gain d = 1 (NMM1)")
    port = nfd.SPEC["NMM1"]
    b_vec = np.zeros(10); b_vec[5] = nodes.NMM1_a[2] * nodes.NMM1_A[2] * nodes.NMM1_C[2]
    x = xh + 0.01 * np.arange(10)
    dF = node["rhs"](x, ih + 1.0) - node["rhs"](x, ih)
    check("T00", "input_port_is_b", float(np.max(np.abs(dF - b_vec)) / b_vec[5]), TOL["algebra"],
          "F(x; I+1) - F(x; I) = b = 325 e_5 (scaled by 325)")
    check("T00", "coupling_port_equals_input_port", float(abs(port["port_gain"] - b_vec[5]) + abs(port["port"] - 5)), 0.0,
          "network_fields NMM1 port index 5 and gain a A C = 325")
    check("T00", "noise_port_equals_input_port", float(np.max(np.abs(op.noise_vector("NMM1", 10) - b_vec))), 0.0,
          "ou_pilot.noise_vector(NMM1) = b")
    # data
    W, labels, prov = n82.load_sc82()
    ev = np.linalg.eigvalsh(W)
    check("T00", "sc_spectral_radius_1", float(abs(np.max(np.abs(ev)) - 1.0)), TOL["algebra"], "rho(W / rho) = 1")
    z = cal.load_target()
    bl = cal.baselines(z)
    for kk, ref in BASELINES.items():
        check("T00", f"target_{kk}_reproduced", abs(bl[kk] - ref), TOL["baseline_abs"], f"|{kk} - {ref}|")
    check("T00", "target_edges_3321", float(abs(z.size - 3321)), 0.0, "upper-triangle edge count")
    sc_e = W[np.triu_indices(82, 1)]
    info = dict(hopf=dict(I_H=ih, f_H_old=base["f_hz"], slope_old=slope, c1_old=cplx(base["c1"]), c1_new=cplx(c_new),
                          rest_old=rest),
                sc=dict(prov, N=82, rho_after=float(np.max(np.abs(ev))), nonzero_edges=int(np.sum(sc_e > 0))),
                target=dict(edges=int(z.size), zero_edges=int(np.sum(z == 0)), **bl, transform="atanh(max(FC,0)), cap 1e-12",
                            sc_pearson_on_z=float(np.corrcoef(sc_e, z)[0, 1])),
                ports=dict(input_index=5, input_gain=float(b_vec[5]), M=M, direct_gain=d_dir,
                           sender="r_P2 = sigma(v_P2)", observed_local_rate="r_P2"),
                observation=dict(store_s=STORE, windows=dict(W1=[BURN, BURN + WIN], W2=[BURN + WIN, BURN + 2 * WIN]),
                                 normalization_interval=[BURN, BURN + 2 * WIN], time_meta=au.TIME_META,
                                 band_primary_hz=list(au.BAND), band_secondary_hz=list(au.BAND2),
                                 hemodynamics=hd.CONSTANTS, aa_cutoff_hz=nc.AA_CUTOFF_HZ))
    return info, (ih, xh, base)


# ------------------------------------------------------------------ T01 --------------------------------
def fixture_signals():
    F = FIX
    N = F["N"]
    T = int(round((BURN + 2 * WIN) / STORE))
    t = (np.arange(T) + 1) * STORE
    s, f = np.sin(2 * np.pi * F["f_slow"] * t), np.sin(2 * np.pi * F["f_fast"] * t)
    r = np.empty((N, T)); xi = np.empty((N, T))
    for i in range(N):
        r[i] = F["r0"][i] + F["a_slow"][i] * s + F["a_fast"][i] * f + F["a_own"][i] * np.cos(2 * np.pi * F["f_own"] * t + F["ph_own"][i])
        xi[i] = F["d_slow"][i] * s + F["d_fast"][i] * f
    W = np.array(F["W"], float)
    W = W / float(np.max(np.abs(np.linalg.eigvals(W))))
    return t, r, xi, W


def drive_comp(r, p, xi, W, G, m):
    return 270.0 * r + p[:, None] + xi + G * (W @ (r - m[:, None]))


def drive_phys(r, I, xi, W, G):
    return 270.0 * r + I[:, None] + xi + G * (W @ r)


def inverse_rate(r):
    return nodes.V0_P2 - np.log(nodes.R_MAX / r - 1.0) / nodes.R_SLOPE


def t01():
    F = FIX
    t, r, xi, W = fixture_signals()
    N, G = F["N"], F["G"]
    kdeg = W.sum(1)
    rec = {}
    # input conventions through the identity X_comp(p, m) = X_phys(I), I = p - G W m
    m_vec = np.array(F["m"])
    conv = {
        "fixed_shared_physical": dict(I=np.full(N, F["I0"]), m=m_vec),
        "global_recentered": dict(I=np.full(N, F["I0"] - G * F["m0"] * kdeg.mean()), m=np.full(N, F["m0"])),
        "per_region_compensated": dict(I=F["I0"] - G * F["m0"] * kdeg, m=np.full(N, F["m0"])),
        "receptor_shift": dict(I=F["I0"] + F["beta"] * np.array(F["rho"]) - G * (W @ m_vec), m=m_vec),
    }
    sl = slice(0, 200_000)
    for name, c in conv.items():
        p = c["I"] + G * (W @ c["m"])
        Xc, Xp = drive_comp(r[:, sl], p, xi[:, sl], W, G, c["m"]), drive_phys(r[:, sl], c["I"], xi[:, sl], W, G)
        scale = float(np.max(np.abs(270 * r[:, sl]) + np.abs(p)[:, None] + np.abs(xi[:, sl]) + G * (W @ np.abs(r[:, sl]))
                             + G * np.abs(W @ c["m"])[:, None]))
        d = float(np.max(np.abs(Xc - Xp)))
        check("T01", f"drive_forms_{name}", d / scale, TOL["algebra"], "max|X_comp(p,m) - X_phys(I)| / max component-sum",
              scale=scale, absolute=d)
        rec[name] = dict(I=c["I"].tolist(), p=p.tolist(), m=c["m"].tolist())
    # receptor shift is added once: X_phys(I + beta rho) - X_phys(I) = beta rho
    I0 = np.full(N, F["I0"]) - G * (W @ m_vec)
    br = F["beta"] * np.array(F["rho"])
    dX = drive_phys(r[:, sl], I0 + br, xi[:, sl], W, G) - drive_phys(r[:, sl], I0, xi[:, sl], W, G)
    d = float(np.max(np.abs(dX - br[:, None])))
    check("T01", "receptor_shift_added_once", d / F["I0"], TOL["algebra"], "max|dX - beta rho| / I0", scale=F["I0"], absolute=d)
    # the existing code paths compute the same drive: network_fields.deterministic_drive (states) and network82_auto._obs
    p = np.array(F["p"]); net = nfd.make_network("NMM1", W, G, m_vec, p)
    idx = np.arange(0, 2_000_000, 250_000)
    X = np.zeros((idx.size, N, 10)); X[:, :, 0] = inverse_rate(r[:, idx].T)
    Xd = nfd.deterministic_drive(net, X)                          # no direct fluctuation in this path
    Xc = drive_comp(r[:, idx], p, np.zeros((N, idx.size)), W, G, m_vec).T
    scale = float(np.max(np.abs(Xc)) + np.max(np.abs(p)))
    check("T01", "network_fields_drive_matches_contract", float(np.max(np.abs(Xd - Xc))) / scale, TOL["algebra"],
          "max|deterministic_drive - X_comp(xi=0)| / scale", scale=scale, absolute=float(np.max(np.abs(Xd - Xc))))
    # the input actually received by node i equals X_i - 270 r_i - xi_i = I_i + G (W r)_i
    errs = []
    for kk in range(idx.size):
        xs = X[kk].ravel()
        full = nfd.rhs(net, xs).reshape(N, 10)
        rr = nfd.sender(net, X[kk])
        I = p - G * (W @ m_vec)
        for i in range(N):
            ref = nodes.nmm1_rhs(X[kk, i], I[i] + G * (W @ rr)[i])
            sc_ = 325.0 * (abs(p[i]) + abs(I[i]) + G * float(W[i] @ (rr + m_vec)))
            errs.append(float(np.max(np.abs(full[i] - ref)) / sc_))
    check("T01", "received_input_equals_drive_minus_local", max(errs), TOL["algebra"],
          "network rhs row i = node rhs at input I_i + G (W r)_i; scale 325 (|p_i| + |I_i| + G sum_j W_ij (r_j + m_j))")
    # decomposition with cross terms and the frozen observation pipeline
    _, wins, norm = au.grid(r.shape[1], STORE, BURN, WIN)
    comps = {"local": 270.0 * r, "direct": p[:, None] + xi, "long_range": G * (W @ (r - m_vec[:, None]))}
    Xfull = comps["local"] + comps["direct"] + comps["long_range"]
    one = hd.linear_exact(np.ones(r.shape[1]), STORE)
    spectra, node_rows, diag = {}, {}, {}
    for i in range(N):
        lr_i = G * (W @ r)[i]
        obs, means = au._obs(r[i], lr_i, 270.0, p[i] + xi[i], -G * (W @ m_vec)[i], 1.0, norm, STORE)
        mu = float(Xfull[i][norm].mean())
        if i == 4:
            check("T01", "negative_mean_unassessed", 0.0 if (("drive", "full") not in obs and not mu > 0) else 1.0, 0.0,
                  "mean drive <= 0 -> no normalized drive or BOLD is produced", extra=dict(mean=mu))
            continue
        u = Xfull[i] / mu
        du = float(np.max(np.abs(obs[("drive", "full")] - u)))
        check("T01", f"pipeline_drive_node{i}", du / float(np.max(np.abs(u))), TOL["algebra"],
              "max|_obs full drive - X/mu| / max|X/mu|", absolute=du)
        Bc = {a: hd.linear_exact(comps[a][i] / mu, STORE) for a in comps}
        Bc["tonic_transient"] = -one
        Bsum = sum(Bc.values())
        Bo = obs[("bold", "full")]
        dB = float(np.max(np.abs(Bo - Bsum)))
        scB = float(sum(np.max(np.abs(v)) for v in Bc.values()))
        flB = float(np.std(Bo[norm]))
        check("T01", f"bold_component_sum_node{i}", dB / scB, TOL["algebra"],
              "max|BOLD(X/mu - 1) - [sum_a LE(X_a/mu) - LE(1)]| / sum_a max|LE(X_a/mu)|", scale=scB, absolute=dB,
              extra=dict(relative_to_fluctuation_std=dB / flB if flB > 0 else None))
        # band power closure with cross terms (raw drive and BOLD), both windows; the constant node 5 is unassessed
        for w, wm in (wins.items() if i in REGULAR else ()):
            for level, series, full in (("drive", {a: comps[a][i] for a in comps}, Xfull[i]), ("bold", Bc, Bo)):
                coef = {a: au.spec(v[wm], STORE) for a, v in series.items()}
                Ff, _, scale, _ = au.spec(full[wm], STORE)
                names = list(coef)
                C = np.array([[scale * float(np.real(np.sum(coef[a][0] * np.conj(coef[b][0])))) for b in names] for a in names])
                Pfull = scale * float(np.sum(np.abs(Ff) ** 2))
                total = float(C.sum()); diagsum = float(np.trace(C)); ab = float(np.sum(np.abs(C)))
                check("T01", f"cross_spectral_closure_{level}_node{i}_{w}", abs(Pfull - total) / ab, TOL["algebra"],
                      "|P_full - sum_ab Re C_ab| / sum_ab |Re C_ab| (band 0.01-0.1 Hz, Hann, mean removed)",
                      scale=ab, absolute=abs(Pfull - total))
                spectra[f"{level}|node{i}|{w}"] = dict(components=names, band_cov=C.tolist(), P_full=Pfull,
                                                       sum_auto=diagsum, cross_share=(Pfull - diagsum) / Pfull if Pfull > 0 else None)
        # diagnostics: local-only (incoming fluctuation removed, own normalization) and no-direct-input
        Xl = Xfull[i] - lr_i; Xn = Xfull[i] - xi[i]
        dl = float(np.max(np.abs(obs[("drive", "local")] * means["local"] - Xl)))
        check("T01", f"local_only_definition_node{i}", dl / float(np.max(np.abs(Xl))), TOL["algebra"],
              "_obs local = (270 r + p + xi - G W m) with its own mean", absolute=dl)
        mun = float(Xn[norm].mean())
        Bn = hd.linear_exact(Xn / mun - 1, STORE)
        ref = 270.0 * r[i] + p[i] + G * (W @ (r - m_vec[:, None]))[i]
        dn = float(np.max(np.abs(Xn - ref)))
        check("T01", f"no_direct_definition_node{i}", dn / float(np.max(np.abs(ref))), TOL["algebra"],
              "no-direct drive = X - xi = 270 r + p + G W (r - m), normalized by its own mean", absolute=dn)
        diag[i] = dict(mean_full=mu, mean_local=means["local"], mean_no_direct=mun,
                       bold_band_power=dict(full=float(au.spec(Bo[wins["W1"]], STORE)[2] * np.sum(np.abs(au.spec(Bo[wins["W1"]], STORE)[0]) ** 2)),
                                            local=float(au.spec(obs[("bold", "local")][wins["W1"]], STORE)[2] * np.sum(np.abs(au.spec(obs[("bold", "local")][wins["W1"]], STORE)[0]) ** 2)),
                                            no_direct=float(au.spec(Bn[wins["W1"]], STORE)[2] * np.sum(np.abs(au.spec(Bn[wins["W1"]], STORE)[0]) ** 2))))
    # zero band variance stays unassessed in FC
    coefs = []; tots = []
    for i in (0, 1, 5):
        Fi, _, scale, v = au.spec(Xfull[i][wins["W1"]], STORE); coefs.append(Fi); tots.append(v)
    st = au.stats_from_coeffs(np.array(coefs), scale, np.array(tots))
    check("T01", "zero_band_variance_fc_undefined",
          0.0 if (st["power"][2] == 0.0 and all(st["fc"][2][j] is None for j in range(3)) and st["fc"][0][1] is not None) else 1.0, 0.0,
          "constant node (X = 512 exactly): band power 0 and FC entries None; regular pair defined")
    # hemodynamic operator against its analytic transfer at 0.05 Hz (W1)
    f0, A0 = 0.05, 0.01
    y = hd.linear_exact(A0 * np.sin(2 * np.pi * f0 * t), STORE)
    Hh = hd.transfer(f0)[0]
    ya = A0 * np.abs(Hh) * np.sin(2 * np.pi * f0 * t + np.angle(Hh))
    e = float(np.max(np.abs(y - ya)[wins["W1"]]) / (A0 * np.abs(Hh)))
    check("T01", "hemodynamic_transfer_0p05Hz", e, TOL["hemo_transfer_rel"], "max_W1|LE(A sin) - A|H| sin(.+arg H)| / (A|H|)")
    # anti-alias filter: coefficients, steady-state initialization, gains
    filt = {}
    for dt in (1e-5, 5e-6):
        cf = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
        s0 = nc.filter_init(cf, 0.5)
        b0, b1, b2, a1, a2 = cf
        yv = b0 * 0.5 + s0[0]; s1 = b1 * 0.5 - a1 * yv + s0[1]; s2 = b2 * 0.5 - a2 * yv
        check("T01", f"filter_init_steady_dt{dt:g}", float(max(abs(yv - 0.5), abs(s1 - s0[0]), abs(s2 - s0[1]))) / 0.5,
              TOL["algebra"], "one DF2T step from filter_init(u0) returns u0 with unchanged states (scaled by u0 = 0.5)")
        filt[f"{dt:g}"] = dict(coef=cf.tolist(), gain=dict((f"{fh:g}", float(nc.butter2_gain2(cf, fh, dt) ** 0.5)) for fh in (0.1, 1.0, 5.0, 40.0, 80.0)))
    return dict(conventions=rec, spectra=spectra, diagnostics=diag, filter=filt,
                fixture=dict(FIX, W_normalized=W.tolist(), T=int(r.shape[1]), store_s=STORE),
                hemodynamic_transfer_0p05=cplx(Hh))


# ------------------------------------------------------------------ T02 --------------------------------
def accelerated(node, k):
    fast = dict(node)
    for key in ("rhs", "jac", "B", "C3"):
        fast[key] = (lambda fn: (lambda *a: k * fn(*a)))(node[key])
    return fast


def rate_derivs(x):
    s0, s1, s2, _ = nodes._sig_derivs(nodes._NMM1_LV[0] @ x, nodes.V0_P2)
    L = nodes._NMM1_LV[0]
    return s0, s1 * L, s2 * np.outer(L, L)


def t02(hopf):
    node, k = nodes.NMM1, PIN["k"]
    ih, xh, base = hopf
    fast = accelerated(node, k)
    b0 = np.zeros(10); b0[5] = nodes.NMM1_a[2] * nodes.NMM1_A[2] * nodes.NMM1_C[2]
    check("T02", "hopf_frequency_40Hz", abs(k * base["f_hz"] - 40.0), TOL["hopf_freq_hz"], "|k f_H,old - 40| (Hz)")
    h11, h20, c_new = base["h11"], base["h20"], k * base["c1"]
    # roots of the six growth targets
    roots = {}
    for mu in MU_TARGETS:
        def obj(inp):                                            # as the audit: equilibrium from the Hopf state
            x = nf.equilibrium(node, inp, xh)
            return k * nf.critical_modes(node, inp, x)["lam"].real - mu
        lo, hi = (ih - 40, ih) if mu < 0 else (ih, ih + 40)
        roots[mu] = brentq(obj, lo, hi, xtol=1e-12, rtol=4 * np.finfo(float).eps)
    grid = np.linspace(roots[-4.0], roots[4.0], N_GRID)
    pts = {float(v): "grid" for v in grid}
    for mu, v in roots.items():
        pts[float(v)] = f"root_mu{mu:+g}" if float(v) not in pts else pts[float(v)] + f"+root_mu{mu:+g}"
    pts[float(ih)] = "hopf" if float(ih) not in pts else pts[float(ih)] + "+hopf"
    order = sorted(pts)
    rows, x_prev, q_prev, failures = [], None, None, []
    x_guess = nf.equilibrium(node, order[0], xh)
    for inp in order:
        try:
            x = nf.equilibrium(node, inp, x_guess if x_prev is None else x_prev)
            m = nf.critical_modes(fast, inp, x)
        except Exception as e:                                   # recorded, never branch-switched
            failures.append(dict(input=inp, error=repr(e))); rows.append(dict(input=inp, label=pts[inp], failed=repr(e))); continue
        J, lam, q, p = m["J"], m["lam"], m["q"], m["p"]
        w = np.linalg.eigvals(J)
        overlap = None if q_prev is None else float(abs(np.vdot(q_prev, q)))
        # residuals against term norms
        u, du = x[0::2], x[1::2]
        phi = np.array([nodes.sigmoid(u[0] + u[1] + u[2], nodes.V0_P2), nodes.sigmoid(u[3] + u[4], nodes.V0_PV), inp,
                        nodes.sigmoid(u[0] + u[1] + u[2], nodes.V0_P2), nodes.sigmoid(u[3] + u[4], nodes.V0_PV)]) * nodes.NMM1_C
        terms = np.zeros(10); terms[0::2] = np.abs(du)
        terms[1::2] = np.abs(nodes.NMM1_a * nodes.NMM1_A * phi) + np.abs(2 * nodes.NMM1_a * du) + np.abs(nodes.NMM1_a ** 2 * u)
        Fx = fast["rhs"](x, inp)
        eq_abs = float(np.max(np.abs(Fx))); eq_scaled = eq_abs / float(k * np.max(terms))
        nJ = float(np.linalg.norm(J, 2))
        ev_abs = float(np.linalg.norm(J @ q - lam * q)); ev_scaled = ev_abs / (nJ + abs(lam))
        lv_abs = float(np.linalg.norm(J.T @ p - np.conj(lam) * p)); lv_scaled = lv_abs / ((nJ + abs(lam)) * float(np.linalg.norm(p)))
        r_star, a_grad, R_hess = rate_derivs(x)
        g1 = complex(a_grad @ q)
        kappa = float(np.real(a_grad @ h11 + np.conj(q) @ R_hess @ q))
        g20 = complex(a_grad @ h20 + q @ R_hess @ q)
        b = k * b0
        pin_gain = complex(np.vdot(p, b))
        x_I = -np.linalg.solve(node["jac"](x, inp), b0)              # unchanged by k
        lam_I = complex(k * np.vdot(p, node["B"](x, inp, q, x_I)))   # d lambda_new / dI, additive port
        h = TOL["lam_I_fd_step"]
        lp = k * nf.critical_modes(node, inp + h, nf.equilibrium(node, inp + h, x))["lam"]
        lm = k * nf.critical_modes(node, inp - h, nf.equilibrium(node, inp - h, x))["lam"]
        lam_I_fd = (lp - lm) / (2 * h)
        mu_now = float(lam.real)
        pred = None
        if mu_now > 0:
            rad2 = mu_now / (-c_new.real)
            pred = dict(radius=float(np.sqrt(rad2)), frequency_hz=float((lam.imag + c_new.imag * rad2) / (2 * np.pi)))
        rows.append(dict(
            input=inp, label=pts[inp], input_minus_hopf=inp - ih, mu_per_s=mu_now, frequency_linear_hz=float(lam.imag / (2 * np.pi)),
            lam=cplx(lam), spectrum=cplx(w[np.argsort(-w.real)]), rest_max_real_per_s=float(m["rest"]),
            equilibrium=x.tolist(), q=cplx(q), p=cplx(p), normalization="||q||_2 = 1, largest |q| component real positive; p^H q = 1",
            pHq=cplx(np.vdot(p, q)), r_star=float(r_star), rate_gradient=a_grad.tolist(), rate_hessian_nonzero=dict(
                indices=[0, 2, 4], value=float(R_hess[0, 0])),
            input_vector_accelerated=b.tolist(), projected_input_gain=cplx(pin_gain), g1=cplx(g1), kappa=kappa, g20=cplx(g20),
            d_lambda_dI=cplx(lam_I), d_lambda_dI_fd=cplx(lam_I_fd),
            d_lambda_dI_convention="k p^H B_old(q, x_I), x_I = -J_old^{-1} b_old; dJ/dI has no explicit I term (additive port)",
            continuation_overlap=overlap,
            residuals=dict(equilibrium_abs=eq_abs, equilibrium_scaled=eq_scaled, eigen_abs=ev_abs, eigen_scaled=ev_scaled,
                           left_abs=lv_abs, left_scaled=lv_scaled),
            coefficient_provenance=dict(q="continued", p="continued", a_R="continued", h11_h20="frozen at Hopf", c1="frozen at Hopf, times k"),
            cubic_sl_prediction=pred, cubic_sl_prediction_label=("prediction from frozen Hopf c1; not a measured PING cycle" if pred else None),
            equilibrium_rate_label=("zero-noise equilibrium rate; noise-shifted mean pending" if mu_now < 0 else "unstable equilibrium rate"),
            measured_cycle_frequency_hz=None, cycle_mean_compensation=None, reduction_validity="pending T05",
        ))
        x_prev, q_prev = x, q
        check("T02", f"equilibrium_residual_I{inp:.6f}", eq_scaled, TOL["residual_scaled"], "max|kF(x*)| / max term norm", absolute=eq_abs)
        check("T02", f"eigen_residual_I{inp:.6f}", max(ev_scaled, lv_scaled), TOL["residual_scaled"],
              "max(||Jq - lam q||, ||J^T p - conj(lam) p|| / ||p||) / (||J||_2 + |lam|)", absolute=max(ev_abs, lv_abs))
        check("T02", f"lambda_I_fd_I{inp:.6f}", float(abs(lam_I - lam_I_fd) / abs(lam_I)), TOL["lam_I_fd_rel"],
              "|analytic - central FD| / |analytic|, step 1e-3")
        if overlap is not None:
            check("T02", f"continuation_overlap_I{inp:.6f}", overlap, TOL["continuation_overlap"], "|q_prev^H q|", kind="min")
        if pts[inp] == "hopf" or "hopf" in pts[inp]:
            rc = nf.rate_coefficients(node, x, base)["P2"]
            check("T02", "kappa_matches_rate_coefficients_at_hopf", abs(kappa - rc["s11"]) / abs(rc["s11"]), TOL["algebra"],
                  "|kappa - normal_form.rate_coefficients s11(P2)| / |s11|")
            check("T02", "g20_matches_rate_coefficients_at_hopf", abs(g20 - rc["g20"]) / abs(rc["g20"]), TOL["algebra"],
                  "|g20 - rate_coefficients g20(P2)| / |g20|")
    check("T02", "no_continuation_failure", float(len(failures)), 0.0, "no equilibrium/critical-pair failure on the grid",
          extra=failures or None)
    for mu, v in roots.items():
        row = next(rw for rw in rows if rw["input"] == float(v))
        if "failed" in row:
            check("T02", f"growth_root_mu{mu:+g}", np.nan, TOL["growth_root_per_s"], "root row failed"); continue
        check("T02", f"growth_root_mu{mu:+g}", abs(row["mu_per_s"] - mu), TOL["growth_root_per_s"], "|Re lambda_new - mu| (1/s)")
    audit = json.load(open(AUDIT_JSON))
    for c in audit["input_candidates"]:
        v = roots[c["target_growth_per_s"]]
        row = next(rw for rw in rows if rw["input"] == float(v))
        if "failed" in row:
            check("T02", f"ladder_matches_audit_mu{c['target_growth_per_s']:+g}", np.nan, TOL["reused_identity"], "root row failed"); continue
        dpred = (abs(row["cubic_sl_prediction"]["frequency_hz"] - c["sl_cycle_frequency_prediction_hz"]) / 40.0
                 if c["sl_cycle_frequency_prediction_hz"] is not None else 0.0)
        check("T02", f"ladder_matches_audit_mu{c['target_growth_per_s']:+g}",
              max(abs(v - c["input"]) / c["input"], dpred), TOL["reused_identity"],
              "max(|I - I_audit| / I_audit, |f_SL - f_SL,audit| / 40)")
    meta = dict(k=k, I_H=ih, c1_new=cplx(c_new), h11_H=h11.tolist(), h20_H=cplx(h20), grid_points=N_GRID,
                total_points=len(rows), roots={f"{mu:+g}": v for mu, v in roots.items()},
                noise_convention=dict(identity="dx = F dt + b sigma_old dW -> dx = k F dt + sqrt(k) b sigma_old dW",
                                      accelerated_port="k b", input_amplitude_at_accelerated_port="sigma_old / sqrt(k)",
                                      sqrt_k=float(np.sqrt(k)), alternative="fixed physical input amplitude: diffusion k b sigma",
                                      selected=None),
                coordinate_note="odd state components are auxiliary; physical velocity = k * stored value",
                deferred=dict(measured_cycles="T05", cycle_mean_compensation="T05", reduction_validity_interval="T05"))
    return meta, rows


# ------------------------------------------------------------------ main -------------------------------
def write(name, obj):
    path = os.path.join(OUT, name)
    if os.path.exists(path):
        raise SystemExit(f"refusing to overwrite {path}")
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, allow_nan=False)
        fh.write("\n")


def write_csv(rows):
    path = os.path.join(OUT, "family_atlas.csv")
    if os.path.exists(path):
        raise SystemExit(f"refusing to overwrite {path}")
    cols = ["input", "label", "input_minus_hopf", "mu_per_s", "frequency_linear_hz", "rest_max_real_per_s", "r_star",
            "g1_re", "g1_im", "kappa", "g20_re", "g20_im", "pin_gain_re", "pin_gain_im", "dlam_dI_re", "dlam_dI_im",
            "sl_radius_pred", "sl_freq_pred_hz", "measured_cycle_frequency_hz", "reduction_validity"]
    with open(path, "w") as fh:
        fh.write(",".join(cols) + "\n")
        for r in rows:
            if "failed" in r:
                fh.write(f"{r['input']!r},{r['label']},FAILED\n"); continue
            pr = r["cubic_sl_prediction"] or {}
            vals = [r["input"], r["label"], r["input_minus_hopf"], r["mu_per_s"], r["frequency_linear_hz"], r["rest_max_real_per_s"],
                    r["r_star"], *r["g1"], r["kappa"], *r["g20"], *r["projected_input_gain"], *r["d_lambda_dI"],
                    pr.get("radius", ""), pr.get("frequency_hz", ""), "", r["reduction_validity"]]
            fh.write(",".join(repr(v) if isinstance(v, float) else str(v) for v in vals) + "\n")


def main():
    t0, c0 = time.perf_counter(), time.process_time()
    if os.path.exists(OUT) and os.listdir(OUT):
        raise SystemExit(f"refusing to run: {OUT} is not empty")
    os.makedirs(OUT, exist_ok=True)
    h_before = hashes()
    commit = os.popen(f"git -C '{ROOT}' rev-parse HEAD").read().strip()
    dirty = os.popen(f"git -C '{ROOT}' status --porcelain manuscript/code/ping/r0_audit.py").read().strip()
    info, hopf = t00()
    obs = t01()
    meta, rows = t02(hopf)
    h_after = hashes()
    check("T00", "hashes_unchanged_during_run", 0.0 if h_before == h_after else 1.0, 0.0, "all source/data/reference hashes equal before and after")
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1 if platform.system() == "Linux" else 1024) / 1024  # MB
    write("t00_provenance.json", info)
    write("t01_observation.json", obs)
    write("family_atlas.json", dict(meta=meta, rows=rows))
    write_csv(rows)
    passed = all(c["passed"] for c in LEDGER)
    write("check_ledger.json", dict(checks=LEDGER, n=len(LEDGER), n_failed=sum(not c["passed"] for c in LEDGER), pass_all=passed))
    out_bytes = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT))
    write("run_manifest.json", dict(
        release="notes/2026-10-17_kaiti_campaign_review/R0_release.md @ 346ac33", code_commit=commit, code_dirty=bool(dirty),
        command="OMP_NUM_THREADS=1 ../.venv/bin/python r0_audit.py", cwd="manuscript/code/ping",
        environment=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, platform=platform.platform(),
                         threads={v: os.environ.get(v) for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                                                                 "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS")}),
        hashes_before=h_before, hashes_unchanged=h_before == h_after,
        cost=dict(wall_s=wall, cpu_s=cpu, peak_rss_MB=rss, output_bytes_before_manifest=out_bytes, neural_integration_s=0,
                  noise_paths=0), tolerances=TOL, pass_all=passed))
    print(json.dumps(dict(pass_all=passed, n_checks=len(LEDGER), failed=[c["id"] for c in LEDGER if not c["passed"]],
                          wall_s=wall, cpu_s=cpu, peak_rss_MB=rss), indent=1))
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
