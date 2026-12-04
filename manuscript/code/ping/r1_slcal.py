"""Calibrated SL comparators for the two PING operating points (Kaiti's notes/2026-10-22_kaiti_sl/spec.md, 18105b0; K's approval
22 Oct 19:20). Prepared, not released. First-order physical-coupling SL network on the same SC and reference rate m,

    dz_i/dt = (mu_i + i omega_i) z_i + c_i |z_i|^2 z_i + pb_i [kappa G_ref sum_j W_ij (r1_j - m_j) + xi_i(t)],
    r1_i = rstar_i + 2 Re(g1_i z_i),

with branch-specific coefficient lineage:
  PING+  (alpha 1, beta/beta_H -1.5, G_ref 324.0117...): the T14 chart and coefficients (r1_t14.coefficients: r1_core.local_point at the
         compensated input p_i, Hopf-frozen c1, h11, h20; rate coefficients g1, s11, g20; pb = p^H k B_GAIN e5); omega_i from the Block-N
         native IC1402 window-1 carrier estimates with the declared cubic-shift correction omega_i = 2 pi f_i - Im(c1) R0_i^2,
         R0_i^2 = max(mu_i, 0)/(-Re c1) (unreliable targets keep the derived Im lambda_i); no noise; initial z from the T14 modal draws.
  PING-  (block-4 point, mu -4, beta/beta_H +0.5, G_ref 427.933...): r1_core.local_point at each parcel's tonic input p_i (Hopf-frozen
         c1, h11, h20 declared as approximations), derived frequencies Im lambda_i; native initial state projected z0 = p^H (x0 - x*);
         the original regional Wiener increments (PCG64 seeds 4101/4102 from absolute t = 0, w = sig dW/dt at all four RK4 stages)
         entering through pb_i and, 5-Hz filtered, the direct drive observation.
kappa is the only calibrated parameter (scalar grid, then at most two geometric midpoints; PING+ one optional common frequency offset).
Fast-regime targets only (window 1 of the native IC1402 / seed4101 record); never ISO, BOLD or FC targets.

Observations on one stored trajectory (readouts never feed back): X1 = 270 r1 + p + C1 + xi (full frozen analysis with xi);
E = |z|^2 (BOLD of E/mean - 1; light analysis); X2_local = 270 r2 + p + C1 + xi with r2 = r1 + s11 |z|^2 + Re(g20 z^2) (light);
X2_reconstructed = 270 r2 + p + C2 + xi, C2 = kappa G_ref W (r2 - m) (counterfactual, light). Physical-drive BOLD also under the native
record's normalization. Component BOLD (local, incoming, noise) with closure for X1.

    ../.venv/bin/python r1_slcal.py check | targets | fixture | calibrate <release> | plan_production | run <release>
"""
import glob, json, os, subprocess, sys, time, traceback
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nodes, normal_form as nf, network_compare as nk, noise_compare as nc, hemodynamics as hd
import r1_core as rc, r1_observe as ro, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_variants as rv, r1_fc_score_saved as fs
import r1_q2 as q2, r1_q2fast as fq, r1_t14 as t14, r1_q2isominus as qim, r1_q2natc as qn, r1_q2noisyf as qm

BLOCK = "slcal"; OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_slcal"); SCRATCH = os.path.join(rc.SCRATCH, "fit_slcal")
SPEC = "18105b0"; SPEC_NOTE = "notes/2026-10-22_kaiti_sl/spec.md"
KAPPAS = (0.0, 1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2, 1.0, 2.0); MAX_PILOTS = 12
PILOT_T = 600.0; PILOT_BURN = 200.0; PILOT_WINS = ((200.0, 400.0), (400.0, 600.0))
SCALE_F = 0.25; SCALE_K = 0.03; SCALE_RMS = np.log(1.25); SCALE_BF = 0.10
HOURS_CEILING = 2.0; RSS_CEILING_GB = 40.0
T_TOTAL = 3000.0; T_RET0 = 600.0; WIN_ABS = ((1000.0, 2000.0), (2000.0, 3000.0)); NORM_ABS = (1000.0, 3000.0)
N_NATIVE = lambda ic: os.path.join(rc.NOTES, "2026-10-22_klaus_natc", "records", f"s3b_q2nnative_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz")
N_DEMOD = lambda ic: os.path.join(rc.NOTES, "2026-10-22_klaus_natc", "demod", f"s3b_q2nnative_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz")
M_NATIVE = lambda sd: os.path.join(rc.NOTES, "2026-10-22_klaus_noisyf", "records", f"s3b_q2mnative_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms.npz")
MODEL_CLASS = "calibrated signed-amplitude SL surrogate"
ELIGIBILITY = ("selection eligibility = finite complex integration, finite diagnostics, valid fixed-mask carrier statistics and a finite objective (Kaiti 346d34e, option c); "
               "the [0, R_MAX] range of r1 and r2 is reported as separate physical flags, never used to select")
SPEC_AMENDMENT = "notes/2026-10-22_kaiti_sl/release_decision.md (346d34e)"
AMP_RULE = 0.01                                    # reliable carrier: fewer than 1% of window samples with |a| below 0.1 median |a| (declared quality rule;
                                                   # a min/median rule of 0.2 kept only 5 of 82 PING+ parcels because beat dips are brief: targets_plus_v1_rejected.json)


# ------------------------------------------------------------------ coefficients and branch setup ---------------------------------
def branch_setup(branch, S=None):
    """Coefficients, tonic input p, reference rate m, G_ref, initial z per realization, noise sigma (PING-) and lineage text."""
    S = s3.setup() if S is None else S; N = S["net"]["N"]; hc = S["hc"]
    if branch == "plus":
        cases, S, ch, ics, C = t14.t14_cases(S); C["h11"] = hc["h11"]; C["h20"] = hc["h20"]; P = S["parent"]
        p = np.asarray(rv.inputs_general(P["I"], 1, q2.BOV_Q2, q2.G_Q2, P["m"], S["net"])["p"], float)
        z0 = {ic: np.asarray(t14_ic(S, ch, ic), complex) for ic in (1402, 1401)}
        return dict(branch="plus", C=C, p=p, m=np.full(N, float(P["m"])), G_ref=float(q2.G_Q2), z0=z0, sig=0.0, realizations=(1402, 1401), S=S,
                    lineage="T14 chart/coefficients (r1_t14.coefficients, coeff_sha %s): local_point at compensated p_i, Hopf-frozen c1/h11/h20, P2 rate coefficients" % t14.coeff_sha(C))
    base = qim.native(4101)["case"]; st = qim.setting(S, base); X0 = st["x"].reshape(N, 10); p = np.asarray(st["p"], float); m = np.broadcast_to(np.asarray(st["m"], float), (N,)).copy()
    b = np.zeros(rc.N_STATE); b[rc.PORT] = rc.K * rc.B_GAIN
    C = dict(lam=np.zeros(N, complex), c1=np.full(N, complex(hc["c1"])), pb=np.zeros(N, complex), rstar=np.zeros(N), g1=np.zeros(N, complex), s11=np.zeros(N), g20=np.zeros(N, complex),
             x_star=np.zeros((N, 10)), q=np.zeros((N, 10), complex), p=np.zeros((N, 10), complex), h11=hc["h11"], h20=hc["h20"])
    for i in range(N):
        lp = rc.local_point(float(p[i]), X0[i]); rcf = nf.rate_coefficients(nodes.NMM1, lp["x"], dict(q=lp["q"], h11=hc["h11"], h20=hc["h20"]))["P2"]
        C["lam"][i] = lp["lam"]; C["pb"][i] = np.vdot(lp["p"], b); C["rstar"][i] = lp["r"]; C["g1"][i] = rcf["g1"]; C["s11"][i] = float(np.real(rcf["s11"])); C["g20"][i] = rcf["g20"]
        C["x_star"][i] = lp["x"]; C["q"][i] = lp["q"]; C["p"][i] = lp["p"]
    z0 = {sd: np.array([np.vdot(C["p"][i], X0[i] - C["x_star"][i]) for i in range(N)]) for sd in (4101, 4102)}
    return dict(branch="minus", C=C, p=p, m=m, G_ref=float(base["G"]), z0=z0, sig=float(base["noise"]["sigma_input"]), realizations=(4101, 4102), S=S,
                lineage="r1_core.local_point at each parcel's tonic input p_i (block-4 PING- setting); Hopf-frozen c1/h11/h20 (approximation); P2 rate coefficients; z0 = p^H (x0 - x*)")


def t14_ic(S, ch, ic):
    return s3.initial_state(S, ch, ic)[1]


def coeff_sha(C, lam):
    return s3.sha_arr(np.concatenate([np.asarray(v).view(float).ravel() if np.iscomplexobj(v) else np.asarray(v, float).ravel() for v in (lam, C["c1"], C["pb"], C["rstar"], C["g1"], C["s11"], C["g20"])]))


# ------------------------------------------------------------------ kernel ---------------------------------------------------------
@njit(cache=True)
def _drift(Z, lam, c1, pb, rstar, g1, rp, ci, wv, G, m, w, out, src):
    """r1_t14._sl_drift plus pb_i w_i (w = sig dW/dt, the step-average noise held over the four stages)."""
    N = Z.size
    for j in range(N):
        src[j] = rstar[j] + 2.0 * (g1[j] * Z[j]).real - m[j]
    for i in range(N):
        v = 0.0
        for q in range(rp[i], rp[i + 1]):
            v += wv[q] * src[ci[q]]
        zz = Z[i]
        out[i] = lam[i] * zz + c1[i] * (zz.real * zz.real + zz.imag * zz.imag) * zz + pb[i] * (G * v + w[i])


@njit(cache=True)
def sl_chunk_noisy(Z, lam, c1, pb, rstar, g1, rp, ci, wv, G, m, dt, nsteps, sig, dW, coef, fx, outz, outx, er, k0):
    """RK4 with the native noisy-kernel noise convention; post-step z in outz (N, nsteps); the 5-Hz filtered w into outx every er
    steps (the direct-drive observation); fx the noise biquad state. Returns (status, nx)."""
    N = Z.size; K1 = np.empty(N, np.complex128); K2 = np.empty(N, np.complex128); K3 = np.empty(N, np.complex128); K4 = np.empty(N, np.complex128)
    ZP = np.empty(N, np.complex128); src = np.empty(N); w = np.empty(N); h2 = 0.5 * dt; h6 = dt / 6.0; nx = 0
    for s in range(nsteps):
        for i in range(N):
            w[i] = sig * dW[s, i] / dt
        _drift(Z, lam, c1, pb, rstar, g1, rp, ci, wv, G, m, w, K1, src)
        for i in range(N):
            ZP[i] = Z[i] + h2 * K1[i]
        _drift(ZP, lam, c1, pb, rstar, g1, rp, ci, wv, G, m, w, K2, src)
        for i in range(N):
            ZP[i] = Z[i] + h2 * K2[i]
        _drift(ZP, lam, c1, pb, rstar, g1, rp, ci, wv, G, m, w, K3, src)
        for i in range(N):
            ZP[i] = Z[i] + dt * K3[i]
        _drift(ZP, lam, c1, pb, rstar, g1, rp, ci, wv, G, m, w, K4, src)
        for i in range(N):
            Z[i] = Z[i] + h6 * (K1[i] + 2.0 * K2[i] + 2.0 * K3[i] + K4[i])
            if not (np.isfinite(Z[i].real) and np.isfinite(Z[i].imag)):
                return 1, nx
            outz[i, s] = Z[i]
        for i in range(N):
            lxn = nk._biquad(coef, fx[i], w[i])
            if (k0 + s + 1) % er == 0:
                outx[i, nx] = lxn
        if (k0 + s + 1) % er == 0:
            nx += 1
    return 0, nx


def integrate(B, lam, kappa, z0, T, gen, sink, chunk=40_000, t0_abs=0.0, keep_from=0.0, dW_fixed=None, state=None):
    """Integrate T seconds from z0 with the branch's noise generator (consumed from absolute t0_abs); sink(kind, z_block or x_block,
    k_abs0) receives post-step z and filtered noise for steps at or after keep_from. Returns the final state dict."""
    C = B["C"]; N = z0.size; dt = s3b.DT; rp, ci, wv = B["S"]["net"]["csr"]; G = float(kappa * B["G_ref"]); coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt); er = rc.steps(rc.STORE_R, dt)
    Z = np.array(z0, complex).copy() if state is None else state["Z"].copy(); fx = np.zeros((N, 2)) if state is None else state["fx"].copy()
    n = rc.steps(T, dt); k_abs = rc.steps(t0_abs, dt) if state is None else state["k"]; k_keep = rc.steps(keep_from, dt)
    if chunk % er:
        raise ValueError("chunk must be a whole number of 0.5-ms stores")
    bz = np.empty((N, chunk), np.complex128); bx = np.empty((N, chunk // er)); s = 0
    while s < n:
        mm = min(chunk, n - s)
        dW = dW_fixed[s:s + mm] if dW_fixed is not None else (gen.standard_normal((mm, N)) * np.sqrt(dt) if gen is not None else np.zeros((mm, N)))
        st, nx = sl_chunk_noisy(Z, lam, C["c1"], C["pb"], C["rstar"], C["g1"], rp, ci, wv, G, B["m"], dt, mm, float(B["sig"]), np.ascontiguousarray(dW, float), coef, fx, bz, bx, er, k_abs)
        if st:
            raise FloatingPointError(f"nonfinite SL state at absolute step {k_abs}")
        if k_abs + mm > k_keep:
            sink(bz[:, :mm], bx[:, :nx], k_abs)
        k_abs += mm; s += mm
    return dict(Z=Z, fx=fx, k=k_abs)


def lam_of(B, f_target=None, offset_hz=0.0):
    """Linear coefficient mu_i + i omega_i: PING+ with the declared cubic-shift correction at reliable targets (others keep Im lambda),
    plus an optional common offset; PING- keeps its derived lambda."""
    C = B["C"]; lam = np.array(C["lam"], complex)
    if B["branch"] == "plus" and f_target is not None:
        mu = lam.real; c = C["c1"]; R02 = np.maximum(mu, 0.0) / (-c.real); om = np.where(np.isfinite(f_target), 2 * np.pi * f_target - c.imag * R02, lam.imag)
        lam = mu + 1j * (om + 2 * np.pi * offset_hz)
    return lam


def rate1(B, Z):
    return B["C"]["rstar"][:, None] + 2 * np.real(B["C"]["g1"][:, None] * Z)


def rate2(B, Z):
    C = B["C"]; return rate1(B, Z) + C["s11"][:, None] * np.abs(Z) ** 2 + np.real(C["g20"][:, None] * Z * Z)


# ------------------------------------------------------------------ targets and pilot diagnostics ---------------------------------
def carrier_stats(a, t, win, mask=None):
    """Regional effective carrier frequency (F0 + amplitude-weighted mean phase increment, angle of sum a_{k+1} conj(a_k)), an independent
    phase-slope diagnostic, the low-amplitude fraction (samples with |a| below 0.1 median |a|), reliability, and the time-averaged
    Kuramoto magnitude over the mask (all reliable nodes when mask is None). A node is valid only with finite samples and a positive finite
    median amplitude; invalid nodes get NaN frequencies and are never reliable. Kuramoto requires a nonempty mask whose nodes are all
    valid with nonzero amplitude at every sample; otherwise it is NaN with an explicit reason (the mask is never shrunk)."""
    mk = (t >= win[0]) & (t < win[1]); A = a[:, mk]; dtt = float(t[1] - t[0]); amp = np.abs(A)
    finite = np.all(np.isfinite(A), 1); med = np.array([np.median(amp[i]) if finite[i] else np.nan for i in range(A.shape[0])])
    valid = finite & np.isfinite(med) & (med > 0)
    low = np.full(A.shape[0], np.nan); f = np.full(A.shape[0], np.nan); fs_ = np.full(A.shape[0], np.nan)
    for i in np.flatnonzero(valid):
        low[i] = float(np.mean(amp[i] < 0.1 * med[i])); inc = np.sum(A[i, 1:] * np.conj(A[i, :-1]))
        if np.isfinite(inc) and abs(inc) > 0:
            f[i] = qn.F0_HZ + np.angle(inc) / (2 * np.pi * dtt)
        if np.all(amp[i] > 0):
            fs_[i] = qn.F0_HZ + float(np.mean(np.diff(np.unwrap(np.angle(A[i]))))) / (2 * np.pi * dtt)
    rel = valid & (low < AMP_RULE) & np.isfinite(f)
    msk = rel if mask is None else np.asarray(mask, bool); reason = None
    if not msk.any():
        kur = np.nan; reason = "empty mask"
    elif not np.all(valid[msk]) or np.any(amp[msk] == 0):
        kur = np.nan; reason = "a mask node is invalid or has zero amplitude"
    else:
        U = A[msk] / amp[msk]; kur = float(np.mean(np.abs(U.mean(0))))
    return dict(f=f, f_slope=fs_, reliable=rel, valid=valid, low_frac=low, kuramoto=kur, kuramoto_reason=reason, n_mask=int(msk.sum()))


def targets_plus():
    """Block-N native IC1402 window 1: regional carrier frequencies (reliable only), Kuramoto over the reliable mask from the retained
    local-carrier demodulates, regional raw-rate RMS (rate_window). Frozen to targets_plus.json with source hashes."""
    z = fs.sha(N_NATIVE(1402)); d = np.load(N_DEMOD(1402)); win = (1002.0, 1998.0)
    cs = carrier_stats(d["a"], d["t"], win); A = np.load(N_NATIVE(1402))
    f = np.where(cs["reliable"], cs["f"], np.nan)
    return dict(branch="plus", source=os.path.relpath(N_NATIVE(1402), rc.ROOT), source_sha256=z, demod=os.path.relpath(N_DEMOD(1402), rc.ROOT), demod_sha256=fs.sha(N_DEMOD(1402)), window=list(win),
                f_target=f.tolist(), reliable=cs["reliable"].tolist(), n_reliable=int(cs["reliable"].sum()), kuramoto=cs["kuramoto"], rate_rms=A["rate_window"][0, :, 1].tolist(),
                rule=f"carrier from the amplitude-weighted mean phase increment of the 40.8-Hz demodulate in the guarded window; reliable when fewer than {AMP_RULE:.0%} of samples have |a| < 0.1 median |a|; Kuramoto = time mean of |mean over reliable nodes of a/|a||")


def targets_minus():
    """Block-M native seed4101 window 1: regional raw-rate RMS and the fraction of raw-rate variance in 25-60 Hz (Welch)."""
    A = np.load(M_NATIVE(4101)); fb = A["fast_bandpow"][0, 0, 2] / A["fast_fullpow"][0, 0]
    return dict(branch="minus", source=os.path.relpath(M_NATIVE(4101), rc.ROOT), source_sha256=fs.sha(M_NATIVE(4101)), window=[1000.0, 2000.0],
                rate_rms=A["rate_window"][0, :, 1].tolist(), band_frac_25_60=fb.tolist(), rate_mean=A["rate_window"][0, :, 0].tolist(),
                rule="rate_window[0, :, 1] (RMS of the raw rate about its window mean); fast_bandpow[0, rate, 25-60 Hz] / fast_fullpow[0, rate]")


def pilot(B, kappa, tg, real, offset_hz=0.0):
    """One 600-s pilot: diagnostics in the two post-burn-in windows; eligibility from finite, physically valid first-order rates and
    finite, mask-complete diagnostics. Timing covers integration and diagnostics."""
    t_start = time.time(); dt = s3b.DT; N = B["C"]["lam"].size; lam = lam_of(B, np.asarray(tg["f_target"], float) if B["branch"] == "plus" else None, offset_hz)
    n_keep = rc.steps(PILOT_T - PILOT_BURN, dt); Zk = np.empty((N, n_keep), np.complex128); pos = dict(k=0); k_burn = rc.steps(PILOT_BURN, dt)
    def sink(zb, xb, k0):
        lo = max(0, k_burn - k0); seg = zb[:, lo:]; Zk[:, pos["k"]:pos["k"] + seg.shape[1]] = seg; pos["k"] += seg.shape[1]
    gen = rc.noise_stream(real, N) if B["sig"] > 0 else None; err = None
    try:
        integrate(B, lam, kappa, B["z0"][real], PILOT_T, gen, sink)
    except FloatingPointError as e:
        err = repr(e)
    base = dict(kappa=float(kappa), offset_hz=float(offset_hz), realization=real, lam_sha=s3.sha_arr(lam), integrate_s=time.time() - t_start)
    if err:
        return dict(base, eligible=False, reason=err, objective=None, wall_s=time.time() - t_start)
    r1 = rate1(B, Zk); ok_fin = bool(np.all(np.isfinite(r1)) and np.all(np.isfinite(Zk))); rmin = float(np.nanmin(r1)); rmax = float(np.nanmax(r1)); r2 = rate2(B, Zk); az = np.abs(Zk)
    out = dict(base, rate_min=rmin, rate_max=rmax, n_negative=int(np.sum(r1 < 0)), n_over=int(np.sum(r1 > nodes.R_MAX)), r2_min=float(np.nanmin(r2)), r2_max=float(np.nanmax(r2)), windows=[])
    out.update(physical_flags(out, n_r2_negative=int(np.sum(r2 < 0)), n_r2_over=int(np.sum(r2 > nodes.R_MAX))), z_abs_max=float(np.nanmax(az)), z_abs_cv_median=float(np.nanmedian(az.std(1) / az.mean(1))))
    reasons = []
    if not ok_fin:
        reasons.append("nonfinite modal state or first-order rate")
    t = PILOT_BURN + (np.arange(n_keep) + 1) * dt; terms = []
    for lo, hi in PILOT_WINS:
        mk = (t >= lo) & (t < hi); rr = r1[:, mk]; rms = rr.std(1); lr = np.log(rms / np.asarray(tg["rate_rms"], float)); row = dict(rate_rms_median=float(np.median(rms)), log_rms_rms=float(np.sqrt(np.mean(lr ** 2))))
        if B["branch"] == "plus":
            lp = qn.design_lp()
            D = qn.demod_stream(lambda i0, i1, R=rr: R[:, i0:i1], lambda i0, i1, R=rr: R[:, i0:i1], rr.shape[1], lambda k, lo=lo: lo + (np.asarray(k, float) + 1.0) * dt, lp["A"], lp["B"], N)
            rel = np.asarray(tg["reliable"], bool); cs = carrier_stats(D["a"], D["t"], (lo + 2.0, hi - 2.0), mask=rel)
            df = cs["f"][rel] - np.asarray(tg["f_target"], float)[rel]
            row.update(freq_rmse=float(np.sqrt(np.mean(df ** 2))), freq_median_diff=float(np.median(df)), f_spread_sl=[float(np.nanpercentile(cs["f"][rel], q)) for q in (5, 50, 95)],
                       f_spread_native=[float(np.nanpercentile(np.asarray(tg["f_target"], float), q)) for q in (5, 50, 95)], f_slope_vs_weighted_max=float(np.nanmax(np.abs(cs["f_slope"] - cs["f"]))),
                       kuramoto=cs["kuramoto"], kuramoto_reason=cs["kuramoto_reason"], kuramoto_target=tg["kuramoto"], low_frac_median=float(np.nanmedian(cs["low_frac"])), mask_invalid=int(np.sum(rel & ~cs["valid"])))
            if cs["kuramoto_reason"] or not np.all(np.isfinite(df)):
                reasons.append(f"carrier statistics invalid on the fixed target mask ({cs['kuramoto_reason'] or 'nonfinite frequency'})"); parts = [np.nan]
            else:
                parts = [(row["freq_rmse"] / SCALE_F) ** 2, ((row["kuramoto"] - tg["kuramoto"]) / SCALE_K) ** 2, (row["log_rms_rms"] / SCALE_RMS) ** 2]
        else:
            class _S:
                maps = dict(raw=rr)
            fsp = fq.fast_spectra(_S, dict(dt=dt, windows=[[0.0, (hi - lo) - dt]]), 1.0, np.eye(N), dict(rate=lambda i0, i1: rr[:, i0:i1]))
            bf = fsp["bandpow"][0, 0, 2] / fsp["fullpow"][0, 0]; dbf = bf - np.asarray(tg["band_frac_25_60"], float)
            row.update(band_frac_median=float(np.median(bf)), band_frac_rms_diff=float(np.sqrt(np.mean(dbf ** 2))), rate_mean_median=float(np.median(rr.mean(1))))
            parts = [(row["log_rms_rms"] / SCALE_RMS) ** 2, (row["band_frac_rms_diff"] / SCALE_BF) ** 2]
        row["parts"] = [float(x) for x in parts]; terms.append(float(np.mean(parts))); out["windows"].append(row)
    obj = float(np.mean(terms))
    if not np.isfinite(obj):
        reasons.append("nonfinite objective")
    out.update(objective=(obj if np.isfinite(obj) else None), eligible=not reasons, reason=("; ".join(reasons) or None), wall_s=time.time() - t_start, model_class=MODEL_CLASS, eligibility_rule=ELIGIBILITY)
    return out


def physical_flags(row, n_r2_negative=None, n_r2_over=None):
    """Physical-range flags of the reconstructed absolute rates after burn-in, kept separate from selection eligibility (Kaiti 346d34e):
    r1 is the signed first-order proxy that the coupling carries; r2 the second-order local observation. Neither enters the objective."""
    return dict(r1_range_ok=bool(row["rate_min"] >= 0.0 and row["rate_max"] <= nodes.R_MAX), r2_range_ok=bool(row["r2_min"] >= 0.0 and row["r2_max"] <= nodes.R_MAX),
                n_r2_negative=n_r2_negative, n_r2_over=n_r2_over)


def select(rows):
    """Smallest-kappa minimizer among eligible rows with a finite objective; None when there is none."""
    el = [r for r in rows if r.get("eligible") and r.get("objective") is not None and np.isfinite(r["objective"])]
    if not el:
        return None
    best = min(r["objective"] for r in el); tie = [r for r in el if r["objective"] <= best * (1 + 1e-9)]
    return min(tie, key=lambda r: r["kappa"])


def calibrate_branch(branch, tg, log=print, persist=None, cache=None):
    """Grid, then at most two geometric midpoints beside the best nonzero value (half the smallest positive value beside zero), then
    for PING+ at most one common frequency offset (bounded to +/-2 Hz). Rows are persisted after every pilot; a cached benchmark pilot
    with identical driver, targets, branch, realization, kappa and offset is reused (and counted) instead of rerun. Ties go to the
    smallest kappa; at most MAX_PILOTS rows per branch."""
    B = branch_setup(branch); real = B["realizations"][0]; rows = []; persist = persist or (lambda r: None); cache = cache or {}
    def run(k, off=0.0):
        if len(rows) >= MAX_PILOTS:
            raise RuntimeError("pilot ceiling reached")
        key = f"{branch}_r{real}_k{float(k)!r}_o{float(off)!r}"
        r = dict(cache[key], reused_benchmark=True) if key in cache else pilot(B, k, tg, real, off)
        rows.append(r); persist(rows); log(f"{branch} kappa {k} offset {off}: eligible {r['eligible']} J {r.get('objective')} {r.get('reason') or ''} ({r['wall_s']:.0f} s{' reused' if key in cache else ''})")
        return r
    for k in KAPPAS:
        run(k)
    best = select(rows)
    if best is not None:
        ks = sorted(set(r["kappa"] for r in rows)); kb = best["kappa"]; extra = []
        if kb > 0:
            i = ks.index(kb); lo = ks[i - 1] if i > 0 else None; hi = ks[i + 1] if i + 1 < len(ks) else None
            if lo is not None:
                extra.append(np.sqrt(lo * kb) if lo > 0 else kb / 2)
            if hi is not None:
                extra.append(np.sqrt(hi * kb))
        else:
            extra.append(min(k for k in ks if k > 0) / 2)
        for k in extra[:2]:
            run(float(k))
        best = select(rows)
        if branch == "plus" and best is not None:
            md = float(np.mean([w["freq_median_diff"] for w in best["windows"]]))
            if abs(md) > 1e-6:
                run(best["kappa"], float(np.clip(-md, -2.0, 2.0)) + best["offset_hz"]); best = select(rows)
    return dict(branch=branch, rows=rows, selected=best, n_pilots=len(rows), n_reused=sum(1 for r in rows if r.get("reused_benchmark")))


# ------------------------------------------------------------------ production observations ---------------------------------------
@njit(cache=True)
def obs_chunk(Zb, rstar, g1, s11, g20, rp, ci, wv, G, m, coef, f_r1, f_r2, f_c1, f_c2, f_e, er, k0, o_r1, o_r2, o_c1, o_c2, o_e, raw1, rmin, rmax, nneg, nhigh, rmax_bound,
              usum, usq, umin, umax, par, wlo, whi, wr1min, wr1max, wr1neg, wr1high, wr2min, wr2max, wr2neg, wr2high, r2min, r2max, r2neg, r2high):
    """Observation of a block of post-step z: r1, r2 = r1 + s11 |z|^2 + Re(g20 z^2), C1 = G W (r1 - m), C2 = G W (r2 - m), E = |z|^2;
    each 5-Hz biquad-filtered at the step and stored every er steps; raw r1 at every step; r1 and r2 extrema and negative/over-bound
    counts over the record and per window (wlo/whi rows, the last being the normalization interval); window input accumulators of
    p + C1 (r1_t14.observe_chunk conventions). The trajectory is read only."""
    N, nb = Zb.shape; r1 = np.empty(N); r2 = np.empty(N); nr = 0; nwin = wlo.size
    for s in range(nb):
        sloc = k0 + s
        for j in range(N):
            zz = Zb[j, s]; e = zz.real * zz.real + zz.imag * zz.imag; r1[j] = rstar[j] + 2.0 * (g1[j] * zz).real; r2[j] = r1[j] + s11[j] * e + (g20[j] * zz * zz).real
        for i in range(N):
            v1 = 0.0; v2 = 0.0
            for q in range(rp[i], rp[i + 1]):
                v1 += wv[q] * (r1[ci[q]] - m[ci[q]]); v2 += wv[q] * (r2[ci[q]] - m[ci[q]])
            zz = Zb[i, s]; e = zz.real * zz.real + zz.imag * zz.imag
            a1 = nk._biquad(coef, f_r1[i], r1[i]); a2 = nk._biquad(coef, f_r2[i], r2[i]); b1 = nk._biquad(coef, f_c1[i], G * v1); b2 = nk._biquad(coef, f_c2[i], G * v2); ee = nk._biquad(coef, f_e[i], e)
            if r1[i] < rmin[i]:
                rmin[i] = r1[i]
            if r1[i] > rmax[i]:
                rmax[i] = r1[i]
            if r1[i] < 0.0:
                nneg[i] += 1
            if r1[i] > rmax_bound:
                nhigh[i] += 1
            if r2[i] < r2min[i]:
                r2min[i] = r2[i]
            if r2[i] > r2max[i]:
                r2max[i] = r2[i]
            if r2[i] < 0.0:
                r2neg[i] += 1
            if r2[i] > rmax_bound:
                r2high[i] += 1
            uu = par[i] + G * v1
            for ww in range(nwin):
                if sloc >= wlo[ww] and sloc < whi[ww]:
                    usum[ww, i] += uu; usq[ww, i] += uu * uu
                    if uu < umin[ww, i]:
                        umin[ww, i] = uu
                    if uu > umax[ww, i]:
                        umax[ww, i] = uu
                    if r1[i] < wr1min[ww, i]:
                        wr1min[ww, i] = r1[i]
                    if r1[i] > wr1max[ww, i]:
                        wr1max[ww, i] = r1[i]
                    if r1[i] < 0.0:
                        wr1neg[ww, i] += 1
                    if r1[i] > rmax_bound:
                        wr1high[ww, i] += 1
                    if r2[i] < wr2min[ww, i]:
                        wr2min[ww, i] = r2[i]
                    if r2[i] > wr2max[ww, i]:
                        wr2max[ww, i] = r2[i]
                    if r2[i] < 0.0:
                        wr2neg[ww, i] += 1
                    if r2[i] > rmax_bound:
                        wr2high[ww, i] += 1
            raw1[i, s] = r1[i]
            if (sloc + 1) % er == 0:
                o_r1[i, nr] = a1; o_r2[i, nr] = a2; o_c1[i, nr] = b1; o_c2[i, nr] = b2; o_e[i, nr] = ee
        if (sloc + 1) % er == 0:
            nr += 1
    return nr


def light_analysis(R, Cm, Xi, p, wins, norm, mu_native=None, envelope=False):
    """Rate/drive/BOLD band coefficients per window (s3.band_stats on the 0.5-ms series; BOLD = hd.linear_exact at 0.5 ms before
    decimation) without carrier analysis. Physical: X = 270 R + p + C + xi; BOLD of X/mu - 1 (own mu over norm) and, when given, of
    X/mu_native - 1 (cn_status 0 where available, 2 otherwise; unavailable nodes keep zero coefficients and must be masked). Envelope:
    R is E_f; BOLD of E_f/mean(E_f over norm) - 1; the drive slot repeats E_f."""
    N, n = R.shape; t05 = ro.times(n, rc.STORE_R); nm = ro.mask(t05, *norm); wn = len(wins); nb = None; rows = []
    out = dict(coef=None, power=np.zeros((3, wn, N)), flag=np.zeros((3, wn, N), bool), bold_mu=np.zeros(N), bold_status=np.zeros(N, np.int64),
               cn_power=np.zeros((wn, N)), cn_coef=None, cn_status=np.full(N, 2, np.int64), cn_mu=np.full(N, np.nan))
    for i in range(N):
        r = np.asarray(R[i], float)
        X = r.copy() if envelope else rc.M_LOCAL * r + p[i] + np.asarray(Cm[i], float) + (np.asarray(Xi[i], float) if Xi is not None else 0.0)
        mu = float(X[nm].mean()); out["bold_mu"][i] = mu
        if not (np.isfinite(mu) and mu > 0):
            out["bold_status"][i] = 2; b = None
        else:
            b = hd.linear_exact(X / mu - 1.0, rc.STORE_R)
        bn = hd.linear_exact(X / float(mu_native[i]) - 1.0, rc.STORE_R) if (mu_native is not None and not envelope and np.isfinite(mu_native[i]) and mu_native[i] > 0) else None
        if bn is not None:
            out["cn_status"][i] = 0; out["cn_mu"][i] = float(mu_native[i])
        for w, (lo, hi) in enumerate(wins):
            for s_, y in enumerate((r, X, b)):
                if y is None:
                    out["flag"][s_, w, i] = True; out["power"][s_, w, i] = np.nan; continue
                y05, y1 = ro.windowed_pair(y, lo, hi); bs = s3.band_stats(y05, y1)
                if out["coef"] is None:
                    nb = bs["F"][0].size; out["coef"] = np.zeros((3, wn, N, nb), complex); out["cn_coef"] = np.zeros((wn, N, nb), complex)
                out["coef"][s_, w, i, :bs["F"][0].size] = bs["F"][0]; out["power"][s_, w, i] = bs["P"][0]; out["flag"][s_, w, i] = bs["flag"][0]
            if bn is not None:
                y05, y1 = ro.windowed_pair(bn, lo, hi); bs = s3.band_stats(y05, y1); out["cn_coef"][w, i, :bs["F"][0].size] = bs["F"][0]; out["cn_power"][w, i] = bs["P"][0]
    return out


# ------------------------------------------------------------------ production record ----------------------------------------------
class SLScratch:
    """Scratch files of one production record: z (retained, every step), filtered noise x, and the observation series. Each access to
    maps[key] opens a fresh memmap that is unmapped when the caller drops it (I/O repair, Kaiti 96395b9): chunk reads and writes no
    longer accumulate resident file pages, and an analysis holds only the maps it uses. resume_keys are preserved source files opened
    read-only and never recreated."""
    class _Maps:
        def __init__(self, owner):
            self.o = owner

        def __getitem__(self, k):
            shp, dt_ = self.o.spec[k]; return np.memmap(self.o.paths[k], dtype=dt_, mode=("r" if k in self.o.readonly else "r+"), shape=shp)

        def __contains__(self, k):
            return k in self.o.active

        def __iter__(self):
            return iter(list(self.o.active))

        def keys(self):
            return list(self.o.active)

        def __delitem__(self, k):
            self.o.active.discard(k)

    def __init__(self, root, cid, N, n, resume_keys=()):
        os.makedirs(root, exist_ok=True); er = rc.steps(rc.STORE_R, s3b.DT); ez = rc.steps(rc.STORE_Z, s3b.DT); self.paths = {}; self.readonly = set(resume_keys)
        self.spec = dict(z=((N, n), np.complex128), x=((N, n // er), float), r1=((N, n // er), float), r2=((N, n // er), float), c1=((N, n // er), float), c2=((N, n // er), float),
                         e=((N, n // er), float), raw=((N, n), float), zp=((N, n // ez), np.complex128))
        for k, (shp, dt_) in self.spec.items():
            pth = os.path.join(root, f"{cid}_{k}.dat"); self.paths[k] = pth
            if k in self.readonly:
                if not os.path.exists(pth) or os.path.getsize(pth) != int(np.prod(shp)) * np.dtype(dt_).itemsize:
                    raise RuntimeError(f"preserved source {pth} missing or of unexpected size")
                continue
            if os.path.exists(pth):
                raise FileExistsError(pth)
            mm = np.memmap(pth, dtype=dt_, mode="w+", shape=shp); mm.flush(); del mm
        self.active = set(self.spec); self.maps = SLScratch._Maps(self)

    class _Rows:
        """Read-only row proxy (I/O repair 2): each indexing opens a fresh map, copies the requested elements and unmaps, so the pages
        an analysis visits row by row are not held for its duration; np.asarray gives a full in-memory copy."""
        def __init__(self, path, dtype, shape):
            self.path, self.dtype, self.shape, self.ndim = path, np.dtype(dtype), tuple(shape), len(shape)

        def _mm(self):
            return np.memmap(self.path, dtype=self.dtype, mode="r", shape=self.shape)

        def __getitem__(self, idx):
            mm = self._mm(); out = np.array(mm[idx]); del mm; return out

        def __len__(self):
            return self.shape[0]

        def __array__(self, dtype=None, copy=None):
            mm = self._mm(); out = np.array(mm, dtype=dtype); del mm; return out

    def view(self, keys, rows=()):
        """A scratch-like object for the frozen analyses (maps r, c, zp, raw, x), holding its own maps until it is dropped; keys listed in
        rows are passed as row proxies instead of maps."""
        class _V:
            pass
        v = _V(); v.maps = {k: (SLScratch._Rows(self.paths[src], self.spec[src][1], self.spec[src][0]) if k in rows else self.maps[src]) for k, src in keys.items()}; v.paths = {k: self.paths[src] for k, src in keys.items()}
        v.sources = lambda: [dict(path=os.path.realpath(self.paths[s]), bytes=os.path.getsize(self.paths[s]), sha256=rc.sha(self.paths[s])) for s in keys.values()]
        return v


def observe_all(B, kappa, sc, n, wins, chunk=40_000):
    """One read-only pass over the stored z: the five filtered observation series, raw r1, the 1-ms z, accumulators."""
    C = B["C"]; N = C["lam"].size; dt = s3b.DT; rp, ci, wv = B["S"]["net"]["csr"]; G = float(kappa * B["G_ref"]); m = B["m"]; coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
    er = rc.steps(rc.STORE_R, dt); ez = rc.steps(rc.STORE_Z, dt); W = t14.net_csr_dense((rp, ci, wv), N); wlo, whi = rc.window_steps(wins, dt); nwn = len(wins)
    z0 = np.asarray(sc.maps["z"][:, 0]); r1_0 = C["rstar"] + 2 * np.real(C["g1"] * z0); r2_0 = r1_0 + C["s11"] * np.abs(z0) ** 2 + np.real(C["g20"] * z0 ** 2)
    fi = lambda v: np.array([nc.filter_init(coef, float(v[i])) for i in range(N)])
    F = dict(r1=fi(r1_0), r2=fi(r2_0), c1=fi(G * (W @ (r1_0 - m))), c2=fi(G * (W @ (r2_0 - m))), e=fi(np.abs(z0) ** 2)); f_init = r1_0.copy()
    acc = dict(usum=np.zeros((nwn, N)), usq=np.zeros((nwn, N)), umin=np.full((nwn, N), np.inf), umax=np.full((nwn, N), -np.inf), rmin=np.full(N, np.inf), rmax=np.full(N, -np.inf),
               nneg=np.zeros(N, np.int64), nhigh=np.zeros(N, np.int64))
    val = dict(wr1min=np.full((nwn, N), np.inf), wr1max=np.full((nwn, N), -np.inf), wr1neg=np.zeros((nwn, N), np.int64), wr1high=np.zeros((nwn, N), np.int64),
               wr2min=np.full((nwn, N), np.inf), wr2max=np.full((nwn, N), -np.inf), wr2neg=np.zeros((nwn, N), np.int64), wr2high=np.zeros((nwn, N), np.int64),
               r2min=np.full(N, np.inf), r2max=np.full(N, -np.inf), r2neg=np.zeros(N, np.int64), r2high=np.zeros(N, np.int64))
    bufs = {k: np.empty((N, chunk // er)) for k in ("r1", "r2", "c1", "c2", "e")}; braw = np.empty((N, chunk)); s = 0; nr_tot = 0
    while s < n:
        mm = min(chunk, n - s); Zb = np.ascontiguousarray(sc.maps["z"][:, s:s + mm])
        nr = obs_chunk(Zb, C["rstar"], C["g1"], C["s11"], C["g20"], rp, ci, wv, G, m, coef, F["r1"], F["r2"], F["c1"], F["c2"], F["e"], er, s, bufs["r1"], bufs["r2"], bufs["c1"], bufs["c2"], bufs["e"], braw,
                       acc["rmin"], acc["rmax"], acc["nneg"], acc["nhigh"], float(nodes.R_MAX), acc["usum"], acc["usq"], acc["umin"], acc["umax"], np.asarray(B["p"], float), wlo, whi,
                       val["wr1min"], val["wr1max"], val["wr1neg"], val["wr1high"], val["wr2min"], val["wr2max"], val["wr2neg"], val["wr2high"], val["r2min"], val["r2max"], val["r2neg"], val["r2high"])
        for k in bufs:
            sc.maps[k][:, nr_tot:nr_tot + nr] = bufs[k][:, :nr]
        sc.maps["raw"][:, s:s + mm] = braw[:, :mm]
        zp_idx = np.arange(s + ((ez - 1 - s) % ez), s + mm, ez); sc.maps["zp"][:, (zp_idx + 1) // ez - 1] = Zb[:, zp_idx - s]
        nr_tot += nr; s += mm
    acc["pvmin"] = acc["rmin"].copy(); acc["pvmax"] = acc["rmax"].copy()
    zf = np.asarray(sc.maps["z"][:, n - 1]); xf = C["x_star"] + 2 * np.real(C["q"] * zf[:, None]) + np.real(C["h11"])[None, :] * (np.abs(zf) ** 2)[:, None] + np.real(C["h20"][None, :] * (zf ** 2)[:, None])
    return dict(acc=acc, validity=val, filter_init=f_init, filter_final=F["r1"], fc_init=G * (W @ (r1_0 - m)), fc_final=F["c1"], final=xf, counts=dict(r=nr_tot, c=nr_tot, zp=n // ez, raw=n, x=nr_tot), n_steps=n, c_last=np.zeros(N))


def native_mu(case):
    path = N_NATIVE(case["realization"]) if case["branch"] == "plus" else M_NATIVE(case["realization"])
    z = np.load(path); return np.where(np.asarray(z["bold_status"]) == 0, np.asarray(z["bold_mu"], float), np.nan), os.path.relpath(path, rc.ROOT), fs.sha(path)


PEAK = dict(max=0)


def _sampler():
    """Background RSS sampler (1 s) for the per-phase peaks in the progress log."""
    import threading
    def run():
        while True:
            PEAK["max"] = max(PEAK["max"], rs.rss_bytes()); time.sleep(1.0)
    threading.Thread(target=run, daemon=True).start()


def record_main(case_path, out_dir=None, scratch_root=None):
    """One production trajectory and its observations. The 0.25-ms scratch (z, raw r1, five filtered series, filtered noise) is unmapped
    but kept until every acceptance check passes: X1 component closure, X1 light-versus-full closure, and the saved 1-ms z and noise
    records verified bitwise against the scratch. Only then are the archive's raw sources retired and the remaining scratch deleted, with
    a deletion log; otherwise everything is preserved and listed."""
    out_dir = out_dir or OUT; scratch_root = scratch_root or SCRATCH; threads = rs.enforce_threads(); c = json.load(open(case_path)); cid = c["id"]
    for d in ("results", "logs", "light", "zdata", "records"):
        os.makedirs(os.path.join(out_dir, d), exist_ok=True)
    res_path = os.path.join(out_dir, "results", cid + ".json"); t_all = time.time(); sc = None; rss = {}; disk = {}; _sampler()
    def log(msg):
        with open(os.path.join(out_dir, "logs", cid + ".progress"), "a") as fh:
            fh.write(time.strftime("%H:%M:%S ") + msg + "\n")
    try:
        B = branch_setup(c["branch"]); S = B["S"]; N = S["net"]["N"]; lam = np.load(os.path.join(rc.ROOT, c["lam_file"]))
        if s3.sha_arr(lam) != c["lam_sha"] or coeff_sha(B["C"], lam) != c["coeff_sha"] or s3.sha_arr(B["z0"][c["realization"]]) != c["z0_sha"] or s3.sha_arr(S["net"]["W"]) != c["W_sha"] or float(B["sig"]) != float(c["sigma_input"]) or c["dt"] != s3b.DT:
            raise RuntimeError("SL coefficients, initial state, network, noise or step differ from the case")
        kappa = float(c["kappa"]); G = kappa * B["G_ref"]; dt = s3b.DT; n = rc.steps(c["T"], dt); k_ret = rc.steps(c["t_retain0"], dt); p0 = s3b.pins(); er = rc.steps(rc.STORE_R, dt)
        for nm in ("r1_t14.py", "r1_q2noisyf.py", "r1_q2natc.py", "r1_slcal.py"):
            p0[f"manuscript/code/ping/{nm}"] = rc.sha(os.path.join(HERE, nm))
        disk["free_start_gb"] = s3b.free_gb(); resume = c.get("resume_from")
        if resume:                                                                                                # preserved integration of the stopped release
            for k in ("r1", "r2", "c1", "c2", "e", "raw", "zp"):
                pth = os.path.join(scratch_root, f"{cid}_{k}.dat")
                if os.path.exists(pth):
                    log(f"removing partial derived buffer {pth} ({os.path.getsize(pth)} bytes)"); os.remove(pth)
            sc = SLScratch(scratch_root, cid, N, n, resume_keys=("z", "x")); src_check = validate_source(B, lam, kappa, sc, n, c); log(f"source validation {src_check['pass']}")
            if not src_check["pass"]:
                raise RuntimeError(f"preserved source validation failed: {src_check}")
            ref_check = io_reference_test(B, kappa, sc, c, scratch_root); log(f"200-s reference observation bitwise {ref_check['pass']}")
            json.dump(dict(id=cid, source_validation=src_check, io_reference=ref_check, saved=time.strftime("%Y-%m-%d %H:%M:%S %Z")), open(os.path.join(out_dir, "results", cid + "_preanalysis.json"), "w"), indent=1, default=str)
            if not ref_check["pass"]:
                raise RuntimeError(f"I/O reference test failed: {ref_check}")
        else:
            src_check = ref_check = None
            sc = SLScratch(scratch_root, cid, N, n)
        pos = dict(z=0, x=0)
        def sink(zb, xb, k0):
            lo = max(0, k_ret - k0); seg = zb[:, lo:]; sc.maps["z"][:, pos["z"]:pos["z"] + seg.shape[1]] = seg; pos["z"] += seg.shape[1]
            lox = max(0, (k_ret - k0) // er); segx = xb[:, lox:]; sc.maps["x"][:, pos["x"]:pos["x"] + segx.shape[1]] = segx; pos["x"] += segx.shape[1]
        gen = rc.noise_stream(c["realization"], N) if B["sig"] > 0 else None; t0 = time.time()
        if resume:
            pos["z"] = n; run_s = 0.0; log("integration reused from the preserved release scratch")
        else:
            integrate(B, lam, kappa, B["z0"][c["realization"]], c["t_retain0"] + c["T"], gen, sink, keep_from=c["t_retain0"]); run_s = time.time() - t0
        rss["integration"] = rs.rss_bytes(); log(f"integration {run_s:.0f} s; peak {PEAK['max'] / 1e9:.1f} GB")
        if pos["z"] != n:
            raise RuntimeError("retained step count differs")
        wins = [tuple(w) for w in c["windows"]]; norm = tuple(c["norm"]); t0 = time.time(); run = observe_all(B, kappa, sc, n, wins + [norm]); obs_s = time.time() - t0; rss["observe"] = rs.rss_bytes(); log(f"observation pass {obs_s:.0f} s; peak {PEAK['max'] / 1e9:.1f} GB")
        z_last = np.asarray(sc.maps["z"][:, n - 1]).copy(); zpath = os.path.join(out_dir, "zdata", cid + "_z1ms.npy"); np.save(zpath, np.asarray(sc.maps["zp"])); xpath = None
        if B["sig"] > 0:
            xpath = os.path.join(out_dir, "zdata", cid + "_xi05ms.npy"); np.save(xpath, np.asarray(sc.maps["x"]))
        saved_ok = bool(np.array_equal(np.load(zpath, mmap_mode="r"), sc.maps["zp"]) and (xpath is None or np.array_equal(np.load(xpath, mmap_mode="r"), sc.maps["x"])))
        del sc.maps["z"]                                                                                          # kept on disk until acceptance; no map is held
        disk["scratch_gb"] = sum(os.path.getsize(p) for p in sc.paths.values() if os.path.exists(p)) / 1e9; disk["free_after_observe_gb"] = s3b.free_gb()
        # X1: full frozen analysis with xi, component BOLD gated by its closure, archive
        t0 = time.time(); v = sc.view(dict(r="r1", c="c1", zp="zp", raw="raw", x="x"), rows=("zp", "raw", "x")); mu_nat, mu_src, mu_sha = native_mu(c); rss["before_X1"] = rs.rss_bytes()
        res = qm.analyze_noisyf(S, c, v, run, B["p"], G, B["m"], v.maps["x"]); rss["X1_analyze"] = rs.rss_bytes(); log(f"X1 analyze done, RSS {rss['X1_analyze'] / 1e9:.1f} GB, peak {PEAK['max'] / 1e9:.1f} GB")
        sp = qm.slow_spectra_noisyf(S, c, v, B["p"], G, B["m"], v.maps["x"]); rss["X1_spectra"] = rs.rss_bytes(); log(f"X1 spectra done, peak {PEAK['max'] / 1e9:.1f} GB")
        srcs = v.sources(); arrays = s3.archive_auto(res, run, srcs); nb = arrays["coef"].shape[4]
        Fcomp, clos = qm.component_bold_m(v, c, B["p"], np.asarray(arrays["bold_mu"], float), np.asarray(arrays["bold_status"]), arrays["coef"])
        expected = s3.expected_schema_auto(N, len(wins), nb, int(arrays["crossing_times"].size)); expected["raw_sources"] = {"shape": [len(srcs), 1], "dtype": "float64"}
        val = run["validity"]
        extra = dict(bandpow=sp["bandpow"], xpow=sp["xpow"], env_bandpow=sp["env_bandpow"], env_coef=sp["env_coef"], env_power=sp["env_power"], env_mean=sp["env_mean"], bold_component_coef=Fcomp,
                     z_final=np.column_stack([z_last.real, z_last.imag]), lam=lam.view(float).reshape(N, 2).copy(), **{f"val_{k}": np.asarray(vv, float) for k, vv in val.items()})
        for kk, vv in extra.items():
            arrays[kk] = vv; expected[kk] = {"shape": list(vv.shape), "dtype": str(vv.dtype)}
        ident = dict(case=cid, release=c["release"], block=f"fit_{BLOCK}", x0_sha=c.get("z0_sha"), chart_sha=c["coeff_sha"], setting=None, variant=c.get("variant"), W_sha=c.get("W_sha"))
        meta = dict(case=c, pins=p0, threads=threads, raw_sources=srcs, carrier_reasons=res["carrier_reason_text"], bold_reasons=res["bold_reason"], mu_eff=res["mu_eff"], component_bold_closure=clos,
                    observation="X1 = 270 r1_f + p + C1_f + xi_f on the SL trajectory; zp is z at 1 ms; env_* from |zp| (the SL modal amplitude); the PV counters repeat the P2 rate and do not check a reconstructed inhibitory rate",
                    validity="val_* (window rows incl. normalization, node) and (node,): r1 and r2 extrema and negative/over-bound counts over the retained interval, from the observation pass",
                    zdata=dict(z_1ms=os.path.relpath(zpath, rc.ROOT), z_1ms_sha256=rc.sha(zpath), xi=(os.path.relpath(xpath, rc.ROOT) if xpath else None), xi_sha256=(rc.sha(xpath) if xpath else None), verified_against_scratch=saved_ok))
        emeta = dict(case=c, pins=p0); st = dict(alloc=0); base, rec = s3.save_record(out_dir, cid + "_X1", arrays, expected, ident, meta, emeta, srcs, st); full_s = time.time() - t0; rss["X1"] = rs.rss_bytes()
        del v, res, sp                                                                                            # release the X1 maps before the light analyses
        log(f"X1 full analysis {full_s:.0f} s; closure {clos['pass']}; peak {PEAK['max'] / 1e9:.1f} GB")
        # light observations, with component BOLD for the second-order observations gated by their own closure
        t0 = time.time(); light = {}
        spec_ = dict(X1_light=("r1", "c1", False), X2_local=("r2", "c1", False), X2_reconstructed=("r2", "c2", False), envelope=("e", None, True))
        for name, (rk, ck, env) in spec_.items():
            L = light_analysis(sc.maps[rk], sc.maps[ck] if ck else None, (sc.maps["x"] if (not env and B["sig"] > 0) else None), B["p"], wins, norm, mu_native=mu_nat, envelope=env); rss[f"light_{name}"] = rs.rss_bytes(); log(f"light {name}: RSS {rss[f'light_{name}'] / 1e9:.1f} GB, peak {PEAK['max'] / 1e9:.1f} GB")
            comp = None; cclos = None
            if name in ("X2_local", "X2_reconstructed"):
                vv_ = sc.view(dict(r=rk, c=ck, x="x")); comp, cclos = qm.component_bold_m(vv_, c, B["p"], L["bold_mu"], L["bold_status"], L["coef"][:, :, None]); del vv_
            pth = os.path.join(out_dir, "light", f"{cid}_{name}.npz")
            np.savez(pth, coef=L["coef"][:, :, None], power=L["power"], flag=L["flag"], bold_mu=L["bold_mu"], bold_status=L["bold_status"], cn_coef=L["cn_coef"], cn_power=L["cn_power"], cn_status=L["cn_status"],
                     cn_mu=L["cn_mu"], **({"bold_component_coef": comp} if comp is not None else {}))
            light[name] = dict(file=os.path.relpath(pth, rc.ROOT), sha256=rc.sha(pth), bold_power_median=[float(np.nanmedian(L["power"][2, w])) for w in range(len(wins))],
                               rate_power_median=[float(np.nanmedian(L["power"][0, w])) for w in range(len(wins))], unassessed=int(np.sum(L["bold_status"] == 2)), cn_available=int(np.sum(L["cn_status"] == 0)),
                               component_bold_closure=cclos, component_attribution=("available" if (cclos and cclos["pass"]) else ("unavailable: closure failed" if cclos else "not computed for this observation")))
            if name == "X1_light":
                full_c = arrays["coef"][:, :, 0]; dc = float(np.max(np.abs(L["coef"] - full_c[:, :, :, :L["coef"].shape[-1]])) / np.max(np.abs(full_c)))
                light_vs_full = dict(coef_max_rel=dc, power_max_rel=float(np.nanmax(np.abs(L["power"] - arrays["power"][:, :, 0]) / np.abs(arrays["power"][:, :, 0]))),
                                     bold_mu_equal=bool(np.array_equal(L["bold_mu"], arrays["bold_mu"])), status_equal=bool(np.array_equal(L["bold_status"], arrays["bold_status"])))
                light_vs_full["pass"] = bool(dc < 1e-12 and light_vs_full["power_max_rel"] < 1e-12 and light_vs_full["bold_mu_equal"] and light_vs_full["status_equal"])
        light_s = time.time() - t0; rss["light"] = rs.rss_bytes(); rss["peak_sampled"] = PEAK["max"]; log(f"light analyses {light_s:.0f} s; peak {PEAK['max'] / 1e9:.1f} GB")
        accept = dict(x1_component_closure=bool(clos["pass"]), x1_light_vs_full=light_vs_full["pass"], saved_zdata_verified=saved_ok); accept["pass"] = all(accept.values())
        deleted = []
        if accept["pass"]:
            rs.retire(base, ident, expected, emeta, scratch_root=rc.SCRATCH); deleted += [s_["path"] for s_ in srcs]
            for k, pth in sc.paths.items():
                if os.path.exists(pth):
                    os.remove(pth); deleted.append(pth)
        valid = dict(r1_negative=int(run["acc"]["nneg"].sum()), r1_over=int(run["acc"]["nhigh"].sum()), r1_min=float(run["acc"]["rmin"].min()), r1_max=float(run["acc"]["rmax"].max()),
                     r2_negative=int(val["r2neg"].sum()), r2_over=int(val["r2high"].sum()), r2_min=float(val["r2min"].min()), r2_max=float(val["r2max"].max()),
                     per_window_r1_negative=val["wr1neg"].sum(1).tolist(), per_window_r2_negative=val["wr2neg"].sum(1).tolist(), per_window_r2_min=val["wr2min"].min(1).tolist())
        out = dict(status="ok", id=cid, branch=c["branch"], kappa=kappa, model_class=MODEL_CLASS, physical_interpretation=dict(
                       X1=("mathematical surrogate observation: r1 negative in the retained interval" if valid["r1_negative"] else "r1 within [0, R_MAX]"),
                       X2=("r2 negative: physical-rate interpretation excluded" if valid["r2_negative"] else "r2 within [0, R_MAX]; the network input r1 is " + ("signed (negative samples)" if valid["r1_negative"] else "within range"))), run_s=run_s, observe_s=obs_s, full_s=full_s, light_s=light_s, wall_s=time.time() - t_all, rss_after_phase_bytes=rss, peak_rss_bytes=rs.rss_bytes(),
                   disk=disk, npz_sha256=rec["npz_sha256"], archive=os.path.relpath(base + ".npz", rc.ROOT), component_bold_closure=clos, light=light, light_vs_full=light_vs_full, physical=valid,
                   native_normalization=dict(source=mu_src, sha256=mu_sha), zdata=meta["zdata"], acceptance=accept, deleted=deleted,
                   scratch_kept=(None if accept["pass"] else sorted(p for p in sc.paths.values() if os.path.exists(p))), threads=threads, resumed_from=resume, source_validation=src_check, io_reference=ref_check)
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(),
                   scratch_kept=sorted(p for p in (sc.paths.values() if sc else []) if os.path.exists(p)))
    json.dump(out, open(res_path, "w"), indent=1, default=str); print(json.dumps({k: v for k, v in out.items() if k not in ("traceback", "deleted")}, default=str))
    return out


# ------------------------------------------------------------------ targets, cases, calibration and production runner -------------
def targets_main():
    """Freeze both target sets before any candidate is run; refuse to overwrite different content."""
    os.makedirs(os.path.join(OUT, "inputs"), exist_ok=True); out = {}
    for nm, fn in (("plus", targets_plus), ("minus", targets_minus)):
        tg = fn(); pth = os.path.join(OUT, "inputs", f"targets_{nm}.json")
        if os.path.exists(pth) and json.load(open(pth)) != json.loads(json.dumps(tg)):
            raise RuntimeError(f"existing targets differ: {pth}")
        json.dump(tg, open(pth, "w"), indent=1); out[nm] = dict(file=os.path.relpath(pth, rc.ROOT), sha256=rc.sha(pth))
    print(json.dumps(out, indent=1)); return out


def load_targets(branch):
    return json.load(open(os.path.join(OUT, "inputs", f"targets_{branch}.json")))


def production_cases(cal, t_total=T_TOTAL, t_ret=T_RET0, win_abs=WIN_ABS, norm_abs=NORM_ABS):
    """Four cases from the frozen calibration: the selected kappa (and PING+ offset) per branch, lambda vectors saved and hashed."""
    out = []
    for branch in ("plus", "minus"):
        sel = cal[branch]["selected"]
        if sel is None:
            continue
        B = branch_setup(branch); tg = load_targets(branch); lam = lam_of(B, np.asarray(tg["f_target"], float) if branch == "plus" else None, sel["offset_hz"])
        lp = os.path.join(OUT, "inputs", f"lam_{branch}.npy")
        if os.path.exists(lp) and not np.array_equal(np.load(lp), lam):
            raise RuntimeError(f"existing lambda differs: {lp}")
        np.save(lp, lam)
        for real in B["realizations"]:
            out.append(dict(id=f"slcal_{branch}_{'ic' if branch == 'plus' else 'seed'}{real}", branch=branch, realization=real, kappa=sel["kappa"], offset_hz=sel["offset_hz"], G_ref=B["G_ref"],
                            lam_file=os.path.relpath(lp, rc.ROOT), lam_sha=s3.sha_arr(lam), coeff_sha=coeff_sha(B["C"], lam), z0_sha=s3.sha_arr(B["z0"][real]), W_sha=s3.sha_arr(B["S"]["net"]["W"]),
                            dt=s3b.DT, T=t_total - t_ret, windows=[[lo - t_ret, hi - t_ret] for lo, hi in win_abs], norm=[norm_abs[0] - t_ret, norm_abs[1] - t_ret], t_retain0=t_ret,
                            calibration_realization=B["realizations"][0], held_out=(real != B["realizations"][0]), lineage=B["lineage"], sigma_input=B["sig"],
                            variant=f"slcal_{branch}", spec=SPEC, spec_note=SPEC_NOTE, spec_amendment=SPEC_AMENDMENT, model_class=MODEL_CLASS, release=None, status="ok"))
    return out


def verify_targets():
    """Target files equal their pinned hashes in the calibration manifest inputs, and each target's source archive (and PING+ demodulate)
    still has the hash recorded in the target. Returns problems."""
    bad = []; pins = os.path.join(rc.NOTES, "2026-10-22_kaiti_sl", "release_pins.json")
    if os.path.exists(pins) and OUT == os.path.join(rc.NOTES, "2026-10-22_klaus_slcal"):
        art = json.load(open(pins))["artifacts"]
        for b in ("plus", "minus"):
            k = f"notes/2026-10-22_klaus_slcal/inputs/targets_{b}.json"
            if rc.sha(os.path.join(rc.ROOT, k)) != art.get(k):
                bad.append(f"{b} target file differs from the release pin")
    for b in ("plus", "minus"):
        tg = load_targets(b)
        if fs.sha(os.path.join(rc.ROOT, tg["source"])) != tg["source_sha256"]:
            bad.append(f"{b} target source archive changed")
        if b == "plus" and fs.sha(os.path.join(rc.ROOT, tg["demod"])) != tg["demod_sha256"]:
            bad.append("plus target demodulate changed")
    return bad


def target_low_fractions():
    d = np.load(N_DEMOD(1402)); cs = carrier_stats(d["a"], d["t"], (1002.0, 1998.0)); return dict(median=float(np.nanmedian(cs["low_frac"])), max=float(np.nanmax(cs["low_frac"])))


def load_cache():
    """Benchmark pilots from the fixture, reusable only with the same driver and target hashes."""
    pth = os.path.join(OUT, "pilot_cache_migrated.json")
    if not os.path.exists(pth):
        return {}, 0.0
    d = json.load(open(pth))
    if d.get("driver_sha256") != rc.sha(os.path.abspath(__file__)) or d.get("targets") != {b: rc.sha(os.path.join(OUT, "inputs", f"targets_{b}.json")) for b in ("plus", "minus")}:
        return {}, 0.0
    return d["rows"], float(sum(r["wall_s"] for r in d["rows"].values()))


NUMERIC_FUNCTIONS = ("branch_setup", "t14_ic", "coeff_sha", "_drift", "sl_chunk_noisy", "integrate", "lam_of", "rate1", "rate2", "carrier_stats", "targets_plus", "targets_minus", "select",
                     "obs_chunk", "light_analysis", "SLScratch", "observe_all")


def reassess(row):
    """Selection eligibility of a stored pilot row under the surrogate rule: drop only the first-order range reason; numerical and
    statistical failures and a nonfinite objective stay disqualifying. Physical flags are added from the stored extrema."""
    old = [r.strip() for r in (row.get("reason") or "").split(";") if r.strip()]
    keep = [r for r in old if not r.startswith("first-order rate outside")]
    obj = row.get("objective"); ok = obj is not None and np.isfinite(obj)
    if not ok and not any("objective" in r for r in keep):
        keep.append("nonfinite objective")
    new = dict(row); new.update(physical_flags(row, n_r2_negative=row.get("n_r2_negative"), n_r2_over=row.get("n_r2_over")), eligible=not keep, reason=("; ".join(keep) or None),
                                model_class=MODEL_CLASS, eligibility_rule=ELIGIBILITY)
    return new


def _ast_hashes(src, names):
    import ast, hashlib
    t = ast.parse(src); nodes_ = {n.name: n for n in t.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}
    return {k: (hashlib.sha256(ast.dump(nodes_[k], include_attributes=False).encode()).hexdigest() if k in nodes_ else None) for k in names}


def migrate_cache():
    """Logged eligibility reassessment of the original benchmark pilots (pilot_cache.json is preserved): old and new status and reason,
    unchanged parameters/objective/diagnostics, old and new driver hashes, target hashes, and the AST comparison of the numerical functions
    between the driver that ran the pilots and the current one. Writes pilot_cache_migrated.json only when every numerical function is
    unchanged."""
    src_old = None; d = json.load(open(os.path.join(OUT, "pilot_cache.json"))); rel = os.path.relpath(os.path.abspath(__file__), rc.ROOT)
    for h in subprocess.check_output(["git", "log", "--format=%H", "--", rel], cwd=rc.ROOT, text=True).split():
        txt = subprocess.check_output(["git", "show", f"{h}:{rel}"], cwd=rc.ROOT)
        if rc.sha_bytes(txt) == d["driver_sha256"]:
            src_old = (h, txt.decode()); break
    if src_old is None:
        raise RuntimeError("the driver that ran the cached pilots is not in git history")
    new_src = open(os.path.abspath(__file__)).read(); a = _ast_hashes(src_old[1], NUMERIC_FUNCTIONS + ("pilot",)); b = _ast_hashes(new_src, NUMERIC_FUNCTIONS + ("pilot",))
    changed = [k for k in NUMERIC_FUNCTIONS if a[k] != b[k]]
    tg = {bb: rc.sha(os.path.join(OUT, "inputs", f"targets_{bb}.json")) for bb in ("plus", "minus")}
    if changed or tg != d["targets"]:
        raise RuntimeError(f"numerical functions or targets changed since the cached pilots: {changed}")
    rows = {}; log = []
    for k, r in d["rows"].items():
        n = reassess(r); rows[k] = n
        same = all(json.dumps(r.get(f), default=float) == json.dumps(n.get(f), default=float) for f in ("kappa", "offset_hz", "realization", "lam_sha", "objective", "windows", "rate_min", "rate_max", "r2_min", "r2_max", "wall_s"))
        log.append(dict(key=k, old_eligible=r["eligible"], old_reason=r.get("reason"), new_eligible=n["eligible"], new_reason=n["reason"], r1_range_ok=n["r1_range_ok"], r2_range_ok=n["r2_range_ok"], numerics_unchanged=same))
    out = dict(driver_sha256=rc.sha(os.path.abspath(__file__)), targets=tg, rows=rows, migration=dict(source="pilot_cache.json", source_sha256=rc.sha(os.path.join(OUT, "pilot_cache.json")),
               old_driver_sha256=d["driver_sha256"], old_driver_commit=src_old[0], numerical_functions_unchanged=list(NUMERIC_FUNCTIONS), pilot_function_changed=a["pilot"] != b["pilot"],
               rule=ELIGIBILITY, rows=log, created=time.strftime("%Y-%m-%d %H:%M:%S %Z")))
    if not all(l["numerics_unchanged"] for l in log):
        raise RuntimeError("a migrated row changed outside eligibility/metadata")
    json.dump(out, open(os.path.join(OUT, "pilot_cache_migrated.json"), "w"), indent=1, default=float); print(json.dumps(out["migration"], indent=1, default=float)); return out


def calibrate_main(release):
    """Both branches' bounded calibrations in one process; rows persisted to calibration.json after every pilot."""
    rs.enforce_threads(); bad = verify_targets()
    if bad:
        raise RuntimeError(f"target verification failed: {bad}")
    cache, cache_s = load_cache()
    out = dict(release=release, created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), driver_sha256=rc.sha(os.path.abspath(__file__)), target_low_fraction_plus=target_low_fractions(), reused_benchmark_s=cache_s,
               targets={b: dict(file=f"inputs/targets_{b}.json", sha256=rc.sha(os.path.join(OUT, "inputs", f"targets_{b}.json"))) for b in ("plus", "minus")}, complete=False)
    calp = os.path.join(OUT, "calibration.json"); lp = os.path.join(OUT, "logs", "calibration.progress"); os.makedirs(os.path.dirname(lp), exist_ok=True)
    def log(msg):
        open(lp, "a").write(time.strftime("%H:%M:%S ") + msg + "\n")
    for b in ("plus", "minus"):
        def persist(rows, b=b):
            out[b] = dict(branch=b, rows=rows, selected=None, partial=True); json.dump(out, open(calp, "w"), indent=1, default=float)
        out[b] = calibrate_branch(b, load_targets(b), log=log, persist=persist, cache=cache); json.dump(out, open(calp, "w"), indent=1, default=float)
    out["complete"] = True; json.dump(out, open(calp, "w"), indent=1, default=float)
    return out


def _monitored(cmd, deadline, logf):
    pr = subprocess.Popen(cmd, cwd=HERE, env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1"),
                          stdout=logf, stderr=subprocess.STDOUT); rss_max = 0.0; breach = None
    while pr.poll() is None:
        time.sleep(1); r = q2._rss_gb(pr.pid); rss_max = max(rss_max, r) if np.isfinite(r) else rss_max
        if np.isfinite(r) and r > RSS_CEILING_GB:
            breach = f"rss {r:.1f} GB above the ceiling"
        elif time.time() > deadline:
            breach = "shared deadline reached"
        if breach:
            pr.terminate()
            try:
                pr.wait(60)
            except subprocess.TimeoutExpired:
                pr.kill(); pr.wait()
            break
    return pr.returncode, rss_max, breach


def verify_cases(cases, cal):
    """Rebuild the production cases from the saved calibration and compare; reject conflicting existing case files."""
    fresh = production_cases(cal); bad = []
    if len(cases) != len(fresh) or any(json.dumps(a, sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(b, default=str)), sort_keys=True) for a, b in zip(cases, fresh)):
        bad.append("production cases differ from the rebuild")
    return bad


def run_main(release):
    """Calibration then the frozen production trajectories, one worker, one shared two-hour ceiling (reduced by reused benchmark pilot
    time), stop on failure; target, calibration, case, worker-result and archive identities verified."""
    if not json.load(open(os.path.join(OUT, "checks.json"))).get("pass_all"):
        raise RuntimeError("checks did not pass")
    bad = verify_targets()
    if bad:
        raise RuntimeError(f"target verification failed: {bad}")
    lp = os.path.join(OUT, "ledger.json")
    if os.path.exists(lp) and any(r.get("kind") == "block_open" and r.get("release") == release for r in json.load(open(lp))["rows"]):
        raise RuntimeError("duplicate launch refused")
    _, cache_s = load_cache(); ledger = rs.Ledger(lp); t0 = time.time(); deadline = t0 + HOURS_CEILING * 3600.0 - cache_s
    os.makedirs(os.path.join(OUT, "logs"), exist_ok=True); os.makedirs(os.path.join(OUT, "cases"), exist_ok=True)
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=release, spec=SPEC, t0=t0, t_end=deadline, reused_benchmark_s=cache_s, workers=1, rss_ceiling_gb=RSS_CEILING_GB,
               checks_sha=rc.sha(os.path.join(OUT, "checks.json")), targets={b: rc.sha(os.path.join(OUT, "inputs", f"targets_{b}.json")) for b in ("plus", "minus")}, driver_sha256=rc.sha(os.path.abspath(__file__)))
    logf = open(os.path.join(OUT, "logs", "calibration.log"), "w"); code, rss_max, breach = _monitored([sys.executable, os.path.abspath(__file__), "calibrate", release], deadline, logf); logf.close()
    calp = os.path.join(OUT, "calibration.json"); cal = json.load(open(calp)) if os.path.exists(calp) else None
    ok = bool(code == 0 and not breach and cal and cal.get("release") == release and cal.get("complete") and all(b in cal and "selected" in cal[b] and cal[b].get("n_pilots", 99) <= MAX_PILOTS for b in ("plus", "minus")))
    ledger.add(kind="calibration_done" if ok else "calibration_failed", exit_code=code, rss_monitor_max_gb=rss_max, error=breach, calibration_sha256=(rc.sha(calp) if cal else None),
               selected={b: ((cal[b]["selected"]["kappa"], cal[b]["selected"]["offset_hz"]) if cal and cal.get(b, {}).get("selected") else None) for b in ("plus", "minus")} if cal else None)
    stop = None if ok else "calibration failed"; cases = []
    if ok:
        cases = production_cases(cal); qp = os.path.join(OUT, "queue_production.json")
        if os.path.exists(qp) and json.load(open(qp)) != json.loads(json.dumps(dict(cases=cases), default=str)):
            raise RuntimeError("existing production queue differs")
        json.dump(dict(cases=cases), open(qp, "w"), indent=1, default=str); bad = verify_cases(cases, cal)
        ledger.add(kind="production_queue", sha256=rc.sha(qp), ids=[c["id"] for c in cases], problems=bad, branches_without_selection=[b for b in ("plus", "minus") if not cal[b]["selected"]])
        if bad:
            stop = "case verification failed"
    for c in cases:
        c = dict(c, release=release); cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if os.path.exists(cp) and json.dumps(json.load(open(cp)), sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(c, default=str)), sort_keys=True):
            raise RuntimeError(f"existing case file differs: {cp}")
        json.dump(c, open(cp, "w"), indent=1, default=str)
        if stop or time.time() > deadline or s3b.free_gb() < 60.0:
            ledger.add(kind="job_skipped", job=c["id"], reason=stop or ("deadline" if time.time() > deadline else "free disk below 60 GB")); stop = stop or "skipped"; continue
        logf = open(os.path.join(OUT, "logs", c["id"] + ".log"), "w"); ts = time.time(); ledger.add(kind="job_start", job=c["id"], t0=ts, free_gb=s3b.free_gb())
        code, rss_max, breach = _monitored([sys.executable, os.path.abspath(__file__), "record", cp], deadline, logf); logf.close()
        rp = os.path.join(OUT, "results", c["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"exit {code}")
        ap = os.path.join(rc.ROOT, res.get("archive", "missing"))
        okj = bool(res.get("status") == "ok" and not breach and code == 0 and res.get("id") == c["id"] and os.path.exists(ap) and rc.sha(ap) == res.get("npz_sha256")
                   and json.load(open(ap[:-4] + ".json")).get("npz_sha256", res.get("npz_sha256")) == res.get("npz_sha256") and res.get("acceptance", {}).get("pass"))
        ledger.add(kind="job_done" if okj else "job_failed", job=c["id"], wall_s=time.time() - ts, exit_code=code, rss_monitor_max_gb=rss_max, error=breach or res.get("error"),
                   acceptance=res.get("acceptance"), scratch_kept=res.get("scratch_kept"))
        if not okj:
            stop = f"stopped after {c['id']}"; ledger.add(kind="submissions_stopped", reason=stop)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", release=release, t1=time.time(), wall_s=time.time() - t0, stopped=stop)
    return 1 if stop else 0


# ------------------------------------------------------------------ I/O recovery (Kaiti 96395b9) ------------------------------------
def validate_source(B, lam, kappa, sc, n, c):
    """Preserved z and noise files: expected bytes (checked on opening), SHA256, complete finite data, nonzero tail, provenance of the
    stopped release, and one-step continuity at interior and tail steps against the unchanged noiseless integrator (bitwise)."""
    out = dict(z_sha256=rc.sha(sc.paths["z"]), x_sha256=rc.sha(sc.paths["x"]), z_bytes=os.path.getsize(sc.paths["z"]), x_bytes=os.path.getsize(sc.paths["x"]))
    fin = True
    for i0 in range(0, n, 200_000):
        zb = np.asarray(sc.maps["z"][:, i0:i0 + 200_000]); fin = fin and bool(np.all(np.isfinite(zb.real)) and np.all(np.isfinite(zb.imag)))
    out["z_finite"] = fin; out["x_finite"] = bool(np.all(np.isfinite(np.asarray(sc.maps["x"])))); out["tail_nonzero"] = bool(np.all(np.abs(np.asarray(sc.maps["z"][:, n - 1])) > 0))
    C = B["C"]; rp, ci, wv = B["S"]["net"]["csr"]; coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, s3b.DT); steps = []
    for k in (1, 1000, n // 3, n // 2, n - 1000, n - 2):
        Z = np.array(sc.maps["z"][:, k], complex); nxt = np.array(sc.maps["z"][:, k + 1], complex); oz = np.empty((Z.size, 1), complex); ox = np.empty((Z.size, 1))
        sl_chunk_noisy(Z, lam, C["c1"], C["pb"], C["rstar"], C["g1"], rp, ci, wv, float(kappa * B["G_ref"]), B["m"], s3b.DT, 1, 0.0, np.zeros((1, Z.size)), coef, np.zeros((Z.size, 2)), oz, ox, 2, 0)
        steps.append(dict(k=int(k), bitwise=bool(np.array_equal(oz[:, 0], nxt))))
    out["one_step"] = steps; out["noiseless"] = B["sig"] == 0
    ledger_rows = json.load(open(os.path.join(OUT, "ledger.json")))["rows"]; op = [r for r in ledger_rows if r.get("kind") == "block_open" and r.get("release") == c["resume_from"]["release"]]
    out["original_release_driver_sha256"] = op[0].get("driver_sha256") if op else None
    rel = os.path.relpath(os.path.abspath(__file__), rc.ROOT); old = subprocess.check_output(["git", "show", f"{c['resume_from']['release']}:{rel}"], cwd=rc.ROOT)
    out["release_source_matches_ledger"] = bool(op and rc.sha_bytes(old) == op[0].get("driver_sha256"))
    out["pass"] = bool(fin and out["x_finite"] and out["tail_nonzero"] and all(s_["bitwise"] for s_ in steps) and out["noiseless"] and out["release_source_matches_ledger"])
    return out


def io_reference_test(B, kappa, sc, c, scratch_root, seconds=200.0):
    """The first 200 s of the preserved z observed by the stopped release's observe_all (persistent maps, source from git) and by the
    repaired path; stored series, z-at-1-ms, filter states, counts and accumulators compared bitwise."""
    import importlib.util, tempfile
    rel = os.path.relpath(os.path.abspath(__file__), rc.ROOT); src = subprocess.check_output(["git", "show", f"{c['resume_from']['release']}:{rel}"], cwd=rc.ROOT)
    td = tempfile.mkdtemp(dir=scratch_root); mp = os.path.join(td, "r1_slcal_release.py"); open(mp, "wb").write(src)
    spec = importlib.util.spec_from_file_location("r1_slcal_release", mp); old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
    N = B["C"]["lam"].size; m = rc.steps(seconds, s3b.DT); wins = [(10.0, 100.0), (100.0, 190.0), (10.0, 190.0)]
    a = old.SLScratch(os.path.join(td, "old"), "ref", N, m); b = SLScratch(os.path.join(td, "new"), "ref", N, m)
    for i0 in range(0, m, 200_000):
        blk = np.asarray(sc.maps["z"][:, i0:min(m, i0 + 200_000)]); a.maps["z"][:, i0:i0 + blk.shape[1]] = blk; b.maps["z"][:, i0:i0 + blk.shape[1]] = blk
    ra = old.observe_all(B, kappa, a, m, wins); rb = observe_all(B, kappa, b, m, wins); eq = {}
    for k in ("r1", "r2", "c1", "c2", "e", "raw", "zp"):
        eq[k] = bool(np.array_equal(np.asarray(a.maps[k]), np.asarray(b.maps[k])))
    for k in ("filter_init", "filter_final", "fc_init", "fc_final", "final"):
        eq[k] = bool(np.array_equal(ra[k], rb[k]))
    eq["acc"] = all(bool(np.array_equal(ra["acc"][k], rb["acc"][k])) for k in ra["acc"]); eq["validity"] = all(bool(np.array_equal(ra["validity"][k], rb["validity"][k])) for k in ra["validity"])
    eq["counts"] = ra["counts"] == rb["counts"]; del a, b
    import shutil
    shutil.rmtree(td, ignore_errors=True)
    return dict(seconds=seconds, fields=eq, pass_=all(eq.values()), **{"pass": all(eq.values())})


def continuation_main(release, tag=""):
    """Continuation of release c8cf0b4 after the I/O repair: the frozen four-case queue, the stopped SL+ IC1402 record resumed from its
    preserved integration, then the other three serially; original absolute deadline; separate continuation ledger and cases."""
    orig = json.load(open(os.path.join(OUT, "ledger.json")))["rows"]; op = [r for r in orig if r.get("kind") == "block_open"][0]; deadline = float(op["t_end"])
    qp = os.path.join(OUT, "queue_production.json"); cases = json.load(open(qp))["cases"]
    pins = dict(calibration=rc.sha(os.path.join(OUT, "calibration.json")), queue=rc.sha(qp), lam_plus=rc.sha(os.path.join(OUT, "inputs", "lam_plus.npy")), lam_minus=rc.sha(os.path.join(OUT, "inputs", "lam_minus.npy")))
    expect = dict(calibration="ed9d434ad807e3af3c5411165045a099e0d7df014010d879049887a86e5ee1e8", queue="e87e82f8d2d56d170a12467b6b17976c4bb8974b10769744d71f8ef5be06be5a",
                  lam_plus="5dc2fda6ca5637b9dfe97e056ac736b642820a0504e123be1272a819c5809876", lam_minus="49ba6a36516741a62fc6b89450ecb6b18b9078d467defda13518ff559026a058")
    if pins != expect:
        raise RuntimeError(f"frozen calibration/queue/lambda hashes differ: {pins}")
    if verify_targets():
        raise RuntimeError("target verification failed")
    lp = os.path.join(OUT, f"ledger_continuation{tag}.json")
    if os.path.exists(lp) and any(r.get("kind") == "block_open" for r in json.load(open(lp))["rows"]):
        raise RuntimeError("continuation already opened: duplicate launch refused")
    ledger = rs.Ledger(lp); cd = os.path.join(OUT, f"cases_continuation{tag}"); os.makedirs(cd, exist_ok=True); t0 = time.time()
    ledger.add(kind="block_open", block=f"fit_{BLOCK}_continuation", release=release, original_release=op["release"], t0=t0, t_end=deadline, pins=pins, driver_sha256=rc.sha(os.path.abspath(__file__)), rss_ceiling_gb=RSS_CEILING_GB)
    stop = None
    for c in cases:
        c = dict(c, release=release, original_release=op["release"])
        if c["id"] == "slcal_plus_ic1402":
            c["resume_from"] = dict(release=op["release"], integration="preserved r1_scratch/fit_slcal z and x of the stopped worker", analysis_release=release)
        cp = os.path.join(cd, c["id"] + ".json")
        if os.path.exists(cp) and json.load(open(cp)) != json.loads(json.dumps(c, default=str)):
            raise RuntimeError(f"existing continuation case differs: {cp}")
        json.dump(c, open(cp, "w"), indent=1, default=str)
        if stop or time.time() > deadline or s3b.free_gb() < 60.0:
            ledger.add(kind="job_skipped", job=c["id"], reason=stop or ("deadline" if time.time() > deadline else "free disk")); stop = stop or "skipped"; continue
        logf = open(os.path.join(OUT, "logs", c["id"] + f"_continuation{tag}.log"), "w"); ts = time.time(); ledger.add(kind="job_start", job=c["id"], t0=ts, free_gb=s3b.free_gb(), resumed=bool(c.get("resume_from")))
        code, rss_max, breach = _monitored([sys.executable, os.path.abspath(__file__), "record", cp], deadline, logf); logf.close()
        rp = os.path.join(OUT, "results", c["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"exit {code}")
        ap = os.path.join(rc.ROOT, res.get("archive", "missing"))
        okj = bool(res.get("status") == "ok" and not breach and code == 0 and res.get("id") == c["id"] and os.path.exists(ap) and rc.sha(ap) == res.get("npz_sha256") and res.get("acceptance", {}).get("pass"))
        ledger.add(kind="job_done" if okj else "job_failed", job=c["id"], wall_s=time.time() - ts, exit_code=code, rss_monitor_max_gb=rss_max, error=breach or res.get("error"), acceptance=res.get("acceptance"),
                   source_validation=(res.get("source_validation") or {}).get("pass"), io_reference=(res.get("io_reference") or {}).get("pass"), scratch_kept=res.get("scratch_kept"))
        if not okj:
            stop = f"stopped after {c['id']}"; ledger.add(kind="submissions_stopped", reason=stop)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}_continuation", release=release, t1=time.time(), wall_s=time.time() - t0, stopped=stop, deadline_met=bool(time.time() <= deadline))
    return 1 if stop else 0


# ------------------------------------------------------------------ checks and fixture ----------------------------------------------
def _rk4_ref(B, lam, kappa, Z, w, dt):
    """Independent dense-matrix RK4 step of the SL network (numpy), noise held over the step."""
    C = B["C"]; W = np.asarray(B["S"]["net"]["W"], float); G = kappa * B["G_ref"]
    f = lambda z: lam * z + C["c1"] * np.abs(z) ** 2 * z + C["pb"] * (G * (W @ (C["rstar"] + 2 * np.real(C["g1"] * z) - B["m"])) + w)
    k1 = f(Z); k2 = f(Z + dt / 2 * k1); k3 = f(Z + dt / 2 * k2); k4 = f(Z + dt * k3); return Z + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)


def checks_main():
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, checks={}); dt = s3b.DT; rng = np.random.default_rng(3)
    Bp = branch_setup("plus"); Bm = branch_setup("minus"); N = Bp["C"]["lam"].size; rp, ci, wv = Bp["S"]["net"]["csr"]; coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
    # 1. one RK4 step against an independent dense implementation, both branches, with noise for PING-
    rows = {}
    for B in (Bp, Bm):
        lam = lam_of(B); Z = B["z0"][B["realizations"][0]].copy(); dW = rng.standard_normal((1, N)) * np.sqrt(dt); kappa = 0.25
        Zk = Z.copy(); oz = np.empty((N, 1), complex); ox = np.empty((N, 1)); sl_chunk_noisy(Zk, lam, B["C"]["c1"], B["C"]["pb"], B["C"]["rstar"], B["C"]["g1"], rp, ci, wv, kappa * B["G_ref"], B["m"], dt, 1, B["sig"], dW, coef, np.zeros((N, 2)), oz, ox, 2, 0)
        ref = _rk4_ref(B, lam, kappa, Z, B["sig"] * dW[0] / dt, dt); rows[B["branch"]] = float(np.max(np.abs(Zk - ref)) / np.max(np.abs(ref)))
    out["checks"]["rk4_step_vs_dense"] = dict(rows, pass_=all(v < 1e-12 for v in rows.values()))
    # 2. kappa = 1, no noise: bitwise r1_t14.sl_chunk (the inherited comparator kernel)
    lam = np.array(Bp["C"]["lam"]); Z1 = Bp["z0"][1402].copy(); Z2 = Z1.copy(); n = 4000; o1 = np.empty((N, n), complex); o2 = np.empty((N, n), complex); ox = np.empty((N, n // 2))
    t14.sl_chunk(Z1, lam, Bp["C"]["c1"], Bp["C"]["pb"], Bp["C"]["rstar"], Bp["C"]["g1"], rp, ci, wv, Bp["G_ref"], Bp["m"], dt, n, o1)
    sl_chunk_noisy(Z2, lam, Bp["C"]["c1"], Bp["C"]["pb"], Bp["C"]["rstar"], Bp["C"]["g1"], rp, ci, wv, Bp["G_ref"], Bp["m"], dt, n, 0.0, np.zeros((n, N)), coef, np.zeros((N, 2)), o2, ox, 2, 0)
    out["checks"]["kappa1_bitwise_t14_kernel"] = dict(pass_=bool(np.array_equal(o1, o2)))
    # 3. isolated analytic limits: PING+ node limit cycle (radius, frequency), PING- node damped mode (decay, frequency)
    e1 = (np.zeros(2, np.int64), np.zeros(0, np.int64), np.zeros(0))
    def single(B, i, z0, T):
        Z = np.array([z0], complex); n = rc.steps(T, dt); oz = np.empty((1, n), complex); ox = np.empty((1, n // 2))
        sl_chunk_noisy(Z, np.array([B["C"]["lam"][i]]), B["C"]["c1"][i:i + 1], B["C"]["pb"][i:i + 1], B["C"]["rstar"][i:i + 1], B["C"]["g1"][i:i + 1], *e1, 0.0, B["m"][i:i + 1], dt, n, 0.0, np.zeros((n, 1)), coef, np.zeros((1, 2)), oz, ox, 2, 0)
        return oz[0]
    lp = Bp["C"]["lam"][0]; c = Bp["C"]["c1"][0]; R0 = np.sqrt(lp.real / -c.real); zz = single(Bp, 0, R0 * 0.5, 10.0); tail = zz[-8000:]
    f_num = np.mean(np.diff(np.unwrap(np.angle(tail)))) / dt / (2 * np.pi); f_ana = (lp.imag + c.imag * R0 ** 2) / (2 * np.pi)
    lm = Bm["C"]["lam"][0]; zz2 = single(Bm, 0, 1e-3, 0.5); t = dt * np.arange(1, zz2.size + 1)
    dec = np.polyfit(t, np.log(np.abs(zz2)), 1)[0]; f2 = np.mean(np.diff(np.unwrap(np.angle(zz2)))) / dt / (2 * np.pi)
    out["checks"]["isolated_analytic"] = dict(plus_radius_rel_err=float(abs(np.abs(tail).mean() - R0) / R0), plus_freq_err_hz=float(abs(f_num - f_ana)), minus_decay_err=float(abs(dec - lm.real) / abs(lm.real)),
                                              minus_freq_err_hz=float(abs(f2 - lm.imag / (2 * np.pi))), pass_=bool(abs(np.abs(tail).mean() - R0) / R0 < 1e-6 and abs(f_num - f_ana) < 1e-4 and abs(dec - lm.real) / abs(lm.real) < 1e-5 and abs(f2 - lm.imag / (2 * np.pi)) < 1e-4))   # RK4 phase error at 0.25 ms is ~5e-6 Hz
    # 4. noise: the draws and the filtered direct-noise observation equal the native noisy kernel's; segmentation and chunking invariant
    base = qim.native(4101)["case"]; st_ = qim.setting(Bm["S"], base); a_ = s3b.run_native_noisy(st_["x"].reshape(N, 10), st_["p"], base["G"], st_["m"], dt, 1.0, Bm["S"]["net"]["csr"], st_["modal"], Bm["sig"], rc.noise_stream(4101, N), None, chunk=rc.steps(0.5, dt))
    xs = []; zs_ = []
    for ch in (rc.steps(0.25, dt), rc.steps(1.0, dt)):
        bx = []; bz = []
        integrate(Bm, lam_of(Bm), 0.25, Bm["z0"][4101], 1.0, rc.noise_stream(4101, N), lambda zb, xb, k0, bx=bx, bz=bz: (bx.append(xb.copy()), bz.append(zb.copy())), chunk=ch)
        xs.append(np.concatenate(bx, 1)); zs_.append(np.concatenate(bz, 1))
    s1 = integrate(Bm, lam_of(Bm), 0.25, Bm["z0"][4101], 0.5, g := rc.noise_stream(4101, N), lambda *a: None, chunk=rc.steps(0.25, dt))
    s2 = integrate(Bm, lam_of(Bm), 0.25, Bm["z0"][4101], 0.5, g, lambda *a: None, chunk=rc.steps(0.25, dt), state=s1)
    out["checks"]["noise_identity_and_segmentation"] = dict(x_equals_native_noisy_kernel=bool(np.array_equal(xs[0], a_["mem"]["x"])), chunking_bitwise=bool(np.array_equal(xs[0], xs[1]) and np.array_equal(zs_[0], zs_[1])),
                                                        restart_bitwise=bool(np.array_equal(s2["Z"], zs_[0][:, -1])), pass_=bool(np.array_equal(xs[0], a_["mem"]["x"]) and np.array_equal(xs[0], xs[1]) and np.array_equal(zs_[0], zs_[1]) and np.array_equal(s2["Z"], zs_[0][:, -1])))
    # 5. observation pass: C1 = G W (r1 - m) and C2 from the stored z; zero quadratic coefficients give r2 = r1 bitwise; z unchanged by the readout
    import tempfile
    rows = {}
    with tempfile.TemporaryDirectory() as td:
        for B in (Bp, Bm):
            n = rc.steps(2.0, dt); sc = SLScratch(td, B["branch"], N, n); pos = dict(z=0, x=0)
            def sink(zb, xb, k0):
                sc.maps["z"][:, pos["z"]:pos["z"] + zb.shape[1]] = zb; pos["z"] += zb.shape[1]
            integrate(B, lam_of(B), 0.25, B["z0"][B["realizations"][0]], 2.0, rc.noise_stream(B["realizations"][0], N) if B["sig"] else None, sink, chunk=rc.steps(0.5, dt))
            h0 = rc.sha_bytes(np.ascontiguousarray(sc.maps["z"]).tobytes()); run = observe_all(B, 0.25, sc, n, [(0.5, 1.5), (0.0, 2.0)], chunk=rc.steps(0.5, dt)); h1 = rc.sha_bytes(np.ascontiguousarray(sc.maps["z"]).tobytes())
            Zs = np.asarray(sc.maps["z"]); W = np.asarray(B["S"]["net"]["W"], float); r1 = rate1(B, Zs); r2 = rate2(B, Zs); G = 0.25 * B["G_ref"]
            raw_ok = float(np.max(np.abs(np.asarray(sc.maps["raw"]) - r1)))
            B0 = dict(B, C=dict(B["C"], s11=np.zeros(N), g20=np.zeros(N, complex))); sc0 = SLScratch(td, B["branch"] + "_0", N, n); sc0.maps["z"][:] = sc.maps["z"][:]
            observe_all(B0, 0.25, sc0, n, [(0.5, 1.5), (0.0, 2.0)], chunk=rc.steps(0.5, dt))
            # executable witnesses: stored filtered series against independent full-rate reconstructions through scipy lfilter
            from scipy.signal import lfilter
            er = rc.steps(rc.STORE_R, dt); b0_, b1_, b2_, a1_, a2_ = coef
            def filt(y):
                return np.stack([lfilter([b0_, b1_, b2_], [1.0, a1_, a2_], y[i], zi=nc.filter_init(coef, float(y[i, 0])))[0] for i in range(y.shape[0])])[:, er - 1::er]
            refs = dict(r1=r1, r2=r2, c1=G * (W @ (r1 - B["m"][:, None])), c2=G * (W @ (r2 - B["m"][:, None])), e=np.abs(Zs) ** 2)
            wit = {k: float(np.max(np.abs(np.asarray(sc.maps[k]) - filt(v))) / max(np.max(np.abs(filt(v))), 1e-300)) for k, v in refs.items()}
            # zero quadratic coefficients: the actual light analyses of X2_local and X2_reconstructed equal X1_light
            xi_ = (sc0.maps["x"] if B["sig"] else None); wl = [(0.25, 1.25), (0.75, 1.75)]; nm_ = (0.25, 1.75)
            La = light_analysis(sc0.maps["r1"], sc0.maps["c1"], xi_, B["p"], wl, nm_); Lb = light_analysis(sc0.maps["r2"], sc0.maps["c1"], xi_, B["p"], wl, nm_); Lc = light_analysis(sc0.maps["r2"], sc0.maps["c2"], xi_, B["p"], wl, nm_)
            zq = bool(np.array_equal(La["coef"], Lb["coef"]) and np.array_equal(La["coef"], Lc["coef"]) and np.array_equal(La["bold_mu"], Lc["bold_mu"]))
            # native-normalization witness: cn coefficients equal an independent BOLD of X / mu_native - 1 for one node
            mun = np.full(N, np.nan); mun[3] = float(La["bold_mu"][3]) * 1.01; Ln = light_analysis(sc0.maps["r1"], sc0.maps["c1"], xi_, B["p"], wl, nm_, mu_native=mun)
            X3 = rc.M_LOCAL * np.asarray(sc0.maps["r1"][3]) + B["p"][3] + np.asarray(sc0.maps["c1"][3]) + (np.asarray(xi_[3]) if xi_ is not None else 0.0)
            y05, y1 = ro.windowed_pair(hd.linear_exact(X3 / mun[3] - 1.0, rc.STORE_R), *wl[0]); bsn = s3.band_stats(y05, y1)
            cnw = dict(coef_equal=bool(np.array_equal(Ln["cn_coef"][0, 3, :bsn["F"][0].size], bsn["F"][0])), status_ok=bool(Ln["cn_status"][3] == 0 and np.all(Ln["cn_status"][np.arange(N) != 3] == 2)))
            rows[B["branch"]] = dict(z_unchanged=h0 == h1, raw_r1_max_abs=raw_ok, filtered_witness_max_rel=wit, zero_quadratic_light_equal=zq, native_normalization_witness=cnw, order2_zero_equals_order1=bool(np.array_equal(np.asarray(sc0.maps["r2"]), np.asarray(sc0.maps["r1"])) and np.array_equal(np.asarray(sc0.maps["c2"]), np.asarray(sc0.maps["c1"]))),
                                     zp_equals_z=bool(np.array_equal(np.asarray(sc.maps["zp"]), Zs[:, rc.steps(rc.STORE_Z, dt) - 1::rc.steps(rc.STORE_Z, dt)])),
                                     c_unfiltered_relation=float(np.max(np.abs(G * (W @ (r2[:, -1] - B["m"])) - G * (W @ (r1[:, -1] - B["m"])) - G * (W @ (r2[:, -1] - r1[:, -1]))))))
            rows[B["branch"]]["pass"] = bool(rows[B["branch"]]["z_unchanged"] and raw_ok < 1e-12 and rows[B["branch"]]["order2_zero_equals_order1"] and rows[B["branch"]]["zp_equals_z"]
                                             and max(wit.values()) < 1e-12 and zq and cnw["coef_equal"] and cnw["status_ok"])
    out["checks"]["observation_pass"] = dict(rows, pass_=all(r["pass"] for r in rows.values()))
    # 6. statistic guards: zero, nonfinite and vanishing carriers; Kuramoto on a fixed mask; selection with NaN or no eligible rows
    t_ = 0.05 * np.arange(1, 4001); a_ok = np.exp(2j * np.pi * 0.3 * t_)[None, :] * np.ones((3, 1)); A = np.vstack([a_ok, np.zeros((1, t_.size)), np.full((1, t_.size), np.nan + 0j), 1e-300 * a_ok[:1]])
    cs0 = carrier_stats(A, t_, (0.0, 1e9)); csm = carrier_stats(A, t_, (0.0, 1e9), mask=np.array([True, True, True, True, False, False]))
    sel_nan = select([dict(kappa=0.1, eligible=True, objective=float("nan")), dict(kappa=0.2, eligible=True, objective=1.0)]); sel_none = select([dict(kappa=0.1, eligible=True, objective=None), dict(kappa=0.2, eligible=False, objective=0.5)])
    gd = dict(vanishing_reliable=bool(cs0["reliable"][5]), zero_not_reliable=bool(not cs0["reliable"][3] and np.isnan(cs0["f"][3])), nan_not_reliable=bool(not cs0["reliable"][4] and np.isnan(cs0["f"][4])), vanishing_tone_frequency=float(abs(cs0["f"][5] - (qn.F0_HZ + 0.3))),
              tone_frequency_err=float(abs(cs0["f"][0] - (qn.F0_HZ + 0.3))), kuramoto_reliable_ok=bool(np.isfinite(cs0["kuramoto"])), kuramoto_bad_mask_reason=csm["kuramoto_reason"],
              select_skips_nan=bool(sel_nan is not None and sel_nan["kappa"] == 0.2), select_none=bool(sel_none is None))
    gd["pass"] = bool(gd["zero_not_reliable"] and gd["nan_not_reliable"] and gd["tone_frequency_err"] < 1e-9 and (gd["vanishing_tone_frequency"] < 1e-9 or (np.isnan(gd["vanishing_tone_frequency"]) and not cs0["reliable"][5])) and gd["kuramoto_reliable_ok"] and gd["kuramoto_bad_mask_reason"] and gd["select_skips_nan"] and gd["select_none"])
    out["checks"]["statistic_guards"] = gd
    # surrogate eligibility: finite negative-rate rows stay eligible with false physical flags; invalid statistics or objectives do not
    base_row = dict(kappa=0.1, objective=0.3, rate_min=-0.1, rate_max=1.2, r2_min=0.01, r2_max=1.3, reason="first-order rate outside [0, R_MAX] after burn-in", eligible=False)
    e1 = reassess(base_row); e2 = reassess(dict(base_row, reason="first-order rate outside [0, R_MAX] after burn-in; carrier statistics invalid on the fixed target mask (empty mask)"))
    e3 = reassess(dict(base_row, objective=None, reason="nonfinite objective")); e4 = reassess(dict(base_row, reason="nonfinite modal state or first-order rate", objective=None))
    sg = dict(negative_rates_eligible=bool(e1["eligible"] and not e1["r1_range_ok"] and e1["r2_range_ok"]), invalid_statistics_ineligible=bool(not e2["eligible"]), nonfinite_objective_ineligible=bool(not e3["eligible"]),
              blowup_ineligible=bool(not e4["eligible"]), negative_r2_flag=bool(not reassess(dict(base_row, r2_min=-0.01))["r2_range_ok"]))
    sg["pass"] = all(sg.values()); out["checks"]["surrogate_eligibility"] = sg
    # 7. targets frozen, hashed and their sources unchanged
    tg = {b: os.path.exists(os.path.join(OUT, "inputs", f"targets_{b}.json")) for b in ("plus", "minus")}; vb = verify_targets() if all(tg.values()) else ["missing"]
    out["checks"]["targets_frozen"] = dict(tg, source_problems=vb, sha256={b: rc.sha(os.path.join(OUT, "inputs", f"targets_{b}.json")) for b in tg if tg[b]}, pass_=bool(all(tg.values()) and not vb))
    out["pass_all"] = bool(all(v.get("pass", v.get("pass_", False)) for v in out["checks"].values()))
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(os.path.join(OUT, "checks.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v.get("pass", v.get("pass_")) for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"]); return out


def fixture_main():
    """Cost benchmark and end-to-end path: one 600-s pilot per branch at kappa 1/8 on the calibration realization, timed in full and saved
    to pilot_cache.json (reused and counted by the calibration only with identical driver and target hashes); then a compressed production
    record per branch (300 s total, retained 240 s, windows [100, 200) and [200, 300) s absolute) through record_main outside the project,
    with RSS and disk measured."""
    global OUT
    fix = os.path.join(rc.SCRATCH, "fixture_slcal"); os.makedirs(os.path.join(fix, "cases"), exist_ok=True); rows = []; cache = {}
    for b in ("plus", "minus"):
        B = branch_setup(b); tg = load_targets(b); real = B["realizations"][0]; pr = pilot(B, 1 / 8, tg, real); cache[f"{b}_r{real}_k{float(1 / 8)!r}_o{float(0.0)!r}"] = pr
        rows.append(dict(kind="pilot", branch=b, **{k: pr.get(k) for k in ("kappa", "eligible", "reason", "objective", "integrate_s", "wall_s", "rate_min", "rate_max", "r2_min", "r2_max")}))
    json.dump(dict(driver_sha256=rc.sha(os.path.abspath(__file__)), targets={b: rc.sha(os.path.join(OUT, "inputs", f"targets_{b}.json")) for b in ("plus", "minus")}, rows=cache),
              open(os.path.join(OUT, "pilot_cache.json"), "w"), indent=1, default=float)
    cal = {b: dict(selected=dict(kappa=1 / 8, offset_hz=0.0)) for b in ("plus", "minus")}
    out_save = OUT; OUT = fix
    try:
        os.makedirs(os.path.join(fix, "inputs"), exist_ok=True)
        for b in ("plus", "minus"):
            json.dump(json.load(open(os.path.join(out_save, "inputs", f"targets_{b}.json"))), open(os.path.join(fix, "inputs", f"targets_{b}.json"), "w"))
        cases = [c for c in production_cases(cal, t_total=300.0, t_ret=60.0, win_abs=((100.0, 200.0), (200.0, 300.0)), norm_abs=(100.0, 300.0)) if not c["held_out"]]
    finally:
        OUT = out_save
    env = dict(os.environ, NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    for c in cases:
        c["release"] = "fixture"; cp = os.path.join(fix, "cases", c["id"] + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str); t0 = time.time(); free0 = s3b.free_gb()
        pr_ = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record_fixture", cp, fix], cwd=HERE, env=env); rss = 0.0; free_min = free0
        while pr_.poll() is None:
            time.sleep(1); r = q2._rss_gb(pr_.pid); rss = max(rss, r) if np.isfinite(r) else rss; free_min = min(free_min, s3b.free_gb())
        res = json.load(open(os.path.join(fix, "results", c["id"] + ".json")))
        rows.append(dict(kind="record", branch=c["branch"], rss_monitor_max_gb=rss, monitor_wall_s=time.time() - t0, disk_used_peak_gb=free0 - free_min, exit_code=pr_.returncode,
                         **{k: res.get(k) for k in ("status", "error", "traceback", "run_s", "observe_s", "full_s", "light_s", "wall_s", "rss_after_phase_bytes", "disk", "component_bold_closure", "light", "light_vs_full", "physical", "acceptance")}))
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), note="cost benchmark and path test, not a calibration or result; the two pilots are cached for reuse by the calibration", rows=rows)
    json.dump(out, open(os.path.join(OUT, "fixture.json"), "w"), indent=1, default=float)
    for r in rows:
        print(r["kind"], r["branch"], {k: r.get(k) for k in ("eligible", "reason", "objective", "wall_s", "monitor_wall_s", "status", "error", "run_s", "observe_s", "full_s", "light_s", "rss_monitor_max_gb", "disk_used_peak_gb", "acceptance")})
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        checks_main()
    elif cmd == "targets":
        targets_main()
    elif cmd == "fixture":
        fixture_main()
    elif cmd == "continue":
        sys.exit(continuation_main(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else ""))
    elif cmd == "migrate_cache":
        migrate_cache()
    elif cmd == "calibrate":
        calibrate_main(sys.argv[2])
    elif cmd == "run":
        sys.exit(run_main(sys.argv[2]))
    elif cmd == "record":
        r = record_main(sys.argv[2]); sys.exit(0 if r["status"] == "ok" else 1)
    elif cmd == "record_fixture":
        r = record_main(sys.argv[2], out_dir=sys.argv[3], scratch_root=os.path.join(rc.SCRATCH, "fit_slcal_fixture")); sys.exit(0 if r["status"] == "ok" else 1)
    else:
        raise SystemExit(__doc__)
