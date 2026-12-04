"""Left-DLPFC somatic polarization and target-output high-pass in PING+ and PING- (Kaiti's plan notes/2026-11-27_kaiti_tdcs_plan,
aa5e8a5: README.md, implementation_handoff.md, field_review.md; K's go of 27 November 2026). Prepared, not released.

Target ENIGMA82 index 25 (L_rostralmiddlefrontal). Arms on the accepted native identities (PING+ IC 1402/1401, block N; PING- paths
4201/4202, noise ensemble): initial state, input, chart, coupling, normalized SC, noise path from absolute t = 0, 400-s shadow, 400-600-s
cosine ramp a(t), 3000-s record, windows [1000, 2000) and [2000, 3000), normalization [1000, 3000):

    native   u = 0, no filter: bitwise the accepted branch kernels
    pol005   pyramidal somatic offset u(t) = a(t) 0.05 mV inside the target's P2 sigmoid, r_t = S(x0 + x2 + x4 + u)
    pol010   the same with 0.10 mV
    thp      target-output high-pass, y_t = (1 - a) d_t + a (d_t - q4 + b_t - m_t), q4 the fourth 5-Hz low-pass state of d_t = r_t - m_t,
             b_t the pinned native mean rate of the target; every other sender y_j = d_j exactly; the target's local synapses keep r_t

The polarized rate enters the target's two local pyramidal-output synapses (state indices 1 and 7), its transmitted deviation, the recorded
rate and therefore the local BOLD term; the PV sigmoid has no offset and nothing is added to p, C or X. Observation X = 270 r_f + p + C_f
(+ xi_f in PING-). One numba kernel serves both branches (sig = 0 and dW = 0 in PING+, which leave the PING+ arithmetic unchanged). The
production analysis is the accepted one per branch (r1_delay, r1_q2 and the r1_q2natc components in PING+; r1_q2noisyf in PING-), with the
fixed native normalization taken from the matched, hash-verified native archive (a missing reference fails the record), per-window mean
drive and fixed-native BOLD means, and compact carrier diagnostics: the production 40.8-Hz demodulation of the raw rate and of the delivered
incoming signal, r1_slcal.carrier_stats per guarded window and per sub-block, target PLV, phase slips and a Welch gamma ridge. Scratch is
retired only after the archive identity, component closure, fixed-normalization, bypass and delivery witnesses pass.

    ../.venv/bin/python r1_tdcs.py check | fixture | plan | witness | run <release> <queue-sha256>
    ../.venv/bin/python r1_tdcs.py record <case> | record_fixture <case> <dir> | prod_fixture <branch> <case> <dir> | pilot_record <case> <dir> | pilot_summary

Execution split of 27 November, 11:30 (implementation_handoff.md): the six neural calibration pilots are launched by root on a single
worker; `pilot --coordinated [tag]` exists for that instruction only.
"""
import copy, difflib, glob, inspect, json, os, subprocess, sys, time, traceback
import numpy as np
from numba import njit
from scipy.signal import welch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nodes, network_compare as nk, noise_compare as nc, sampler_nb as sn, hemodynamics as hd
import r1_core as rc, r1_observe as ro, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_delay as rd, r1_variants as rv
import r1_q2 as q2, r1_q2fast as fq, r1_q2natc as qn, r1_q2noisyf as qm, r1_q2isominus as qim, r1_slcal as sl
from r1_q2 import _coupling
from r1_q2onset import _ramp

BLOCK = "tdcs"; OUT = os.path.join(rc.NOTES, "2026-11-27_klaus_tdcs"); SCRATCH = os.path.join(rc.SCRATCH, "fit_tdcs")
FIX_DIR = os.path.join(rc.SCRATCH, "fixture_tdcs"); FIX_SCRATCH = os.path.join(rc.SCRATCH, "fit_tdcs_fixture"); PILOT_SCRATCH = os.path.join(rc.SCRATCH, "fit_tdcs_pilot")
SPEC = "aa5e8a5"; SPEC_NOTES = ["notes/2026-11-27_kaiti_tdcs_plan/README.md", "notes/2026-11-27_kaiti_tdcs_plan/implementation_handoff.md", "notes/2026-11-27_kaiti_tdcs_plan/field_review.md"]
TARGET = 25; TARGET_LABEL = "L_rostralmiddlefrontal"; PREFIX = "tdcs"
ARMS = {"native": dict(u_mv=0.0, hp=False, desc="native: zero field, no filter (bitwise the accepted branch kernel)"),
        "pol005": dict(u_mv=0.05, hp=False, desc="target pyramidal somatic offset 0.05 mV inside the P2 sigmoid, gradual onset"),
        "pol010": dict(u_mv=0.10, hp=False, desc="target pyramidal somatic offset 0.10 mV inside the P2 sigmoid, gradual onset"),
        "thp": dict(u_mv=0.0, hp=True, desc="target-output high-pass H = 1 - L4 about the pinned native target mean b_t; other senders exact bypass; gradual onset")}
PRODUCTION_ARMS = ("pol005", "pol010", "thp"); PILOT_ARMS = ("native", "pol005", "pol010")
BRANCHES = {"plus": dict(folder="2026-10-22_klaus_natc", tmpl="s3b_q2nnative_a1_b-1.5_ell0.45_ic{r}_dt0.25ms", old="q2nnative", realizations=(1402, 1401), key="ic"),
            "minus": dict(folder="2026-10-23_klaus_noiseens", tmpl="s3b_q2enative_a1_b0.5_ell0.6_c100_seed{r}_dt0.25ms", old="q2enative", realizations=(4201, 4202), key="seed")}
RSS_CEILING_GB = 45.0; MIN_FREE_GB = 60.0; MARGIN_GB = 10.0
FIX_SCHED = dict(shadow_end=40.0, ramp_end=60.0, t_total=300.0, retain=240.0, win_abs=((100.0, 200.0), (200.0, 300.0)), norm_abs=(100.0, 300.0))
PILOT_SCHED = dict(shadow_end=400.0, ramp_end=600.0, t_total=1000.0, retain=400.0, win_abs=((600.0, 800.0), (800.0, 1000.0)), norm_abs=(600.0, 1000.0))
GUARD_S = 2.0; BLOCK_TARGET_S = 49.0; RIDGE_BAND = (30.0, 50.0); RIDGE_SEG_S = (20.0, 10.0)
TSPEC_BANDS = ((0.0, 0.01), (0.01, 0.1), (0.1, 1.0), (1.0, 10.0), (10.0, 25.0), (25.0, 60.0), (37.8, 43.8))
SCREEN_HZ = 0.01; RESOLVE_HZ = 0.005; LOCK_PLV = 0.9
ENCODED = ("car_f", "car_f_slope", "car_low", "car_amp", "car_amp_cv", "car_plv_t", "car_kur_rel", "inc_f", "inc_f_slope", "inc_low", "blk_f", "blk_f_slope", "blk_low", "blk_inc_f_t",
           "ridge_f", "ridge_p", "ridge_fwhm", "ridge_band", "target_b", "cn_mean", "beat_pa", "beat_pc", "beat_fa", "beat_fc", "beat_iso_rep", "beat_iso_imp", "beat_iso_ppos", "beat_iso_pneg",
           "beat_iso_s", "beat_coh_rep_s", "beat_coh_imp_s", "beat_iso_sC", "beat_iso_x", "beat_x_rep_s", "beat_x_imp_s")
ENCODE_RULE = ("each ENCODED field stores the finite sentinel -1.0 (0.0 for cn_mean) where its value is unavailable, and <field>_status holds 0 for an assessed finite value, 2 for unavailable; "
               "a status-2 entry is never an estimate. car_rel, inc_rel and blk_rel are the stricter carrier-reliability flags (production rule), false wherever the frequency is unavailable")
KERNELS = ("nodes.py", "network_compare.py", "noise_compare.py", "sampler_nb.py", "hemodynamics.py", "r1_core.py", "r1_observe.py", "r1_store.py", "r1_stage3.py", "r1_stage3b.py",
           "r1_delay.py", "r1_variants.py", "r1_q2.py", "r1_q2onset.py", "r1_q2fast.py", "r1_q2comp.py", "r1_q2natc.py", "r1_q2noisyf.py", "r1_q2isominus.py", "r1_slcal.py", "r1_noise_ens.py")
VARY = {"id", "variant", "variant_desc", "id_prefix", "block", "release", "spec", "spec_notes", "task", "filter", "field", "carrier", "native_reference", "branch", "demod", "fast_measurement"}
VARY_SCHED = {"T", "windows", "norm", "onset"}
_a1, _A1, _C1 = sn._a1, sn._A1, sn._C1


# ------------------------------------------------------------------ kernel (adapted from r1_q2noisyf / r1_q2fast / sampler_nb) --------
@njit(cache=True)
def _rhs1_field(x, p, uf, out):
    """sampler_nb.rhs1 with the P2 sigmoid argument shifted by uf (mV); uf = 0.0 leaves every operation unchanged."""
    vP2 = x[0] + x[2] + x[4]
    vPV = x[6] + x[8]
    sP2 = sn._sig(vP2 + uf, sn._V0P2)
    sPV = sn._sig(vPV, sn._V0PV)
    pre = (sP2, sPV, p, sP2, sPV)
    for s in range(5):
        out[2 * s] = x[2 * s + 1]
        out[2 * s + 1] = _a1[s] * _A1[s] * _C1[s] * pre[s] - 2.0 * _a1[s] * x[2 * s + 1] - _a1[s] ** 2 * x[2 * s]


@njit(cache=True)
def _rates(X, uf, out):
    """Sender rates S(x0 + x2 + x4 + uf) (network_compare._sender with the field term)."""
    for j in range(X.shape[0]):
        out[j] = sn._sig(X[j, 0] + X[j, 2] + X[j, 4] + uf[j], sn._V0P2)


@njit(cache=True)
def _tgt_hp(d, QS, w, bo_t, dQ):
    """r1_q2fast._fast_filter kind 3 for the target alone: four low-pass sections on d; returns d - q4 + bo_t and writes dQ (1, ns)."""
    v = d
    for k in range(QS.shape[1]):
        q = QS[0, k]; dQ[0, k] = w * (v - q); v = q
    return d - v + bo_t


@njit(cache=True)
def _stage_t(XS, QS, par, ts, G, port, gain, m, rp, ci, wv, U, tgt, hp, w, bo_t, a, u, uf, y, v, dQ, KX, f, al, smin, sneg):
    """r1_q2fast._stage_f with the field uf = a U in every P2 sigmoid (sender and local RHS) and the target-only high-pass; records the
    stage minimum and negative count of the delivered rate m + y."""
    N, n = XS.shape
    for j in range(N):
        uf[j] = al * U[j]
        a[j] = sn._sig(XS[j, 0] + XS[j, 2] + XS[j, 4] + uf[j], sn._V0P2); u[j] = a[j] - m[j]; y[j] = u[j]
    if hp:
        y[tgt] = (1.0 - al) * u[tgt] + al * _tgt_hp(u[tgt], QS, w, bo_t, dQ)
    for j in range(N):
        dv = m[j] + y[j]
        if dv < smin[j]:
            smin[j] = dv
        if dv < 0.0:
            sneg[j] += 1
    _coupling(y, rp, ci, wv, v)
    for i in range(N):
        _rhs1_field(XS[i], par[i], uf[i], f)
        for k in range(n):
            KX[i, k] = f[k] / ts
        KX[i, port] += gain * G * v[i] / ts


@njit(cache=True)
def chunk_tdcs(X, Q, par, ts, dt, nsteps, kw, tabs0, t0r, t1r, rp, ci, wv, G, m, port, gain, U, tgt, hp, w, bo_t, x0, pr, pim, coef, fst, fc,
               er, ez, out_r, out_zp, out_raw, out_c, out_y, out_clast, wlo, whi, usum, usq, umin, umax, rmin, rmax, pvmin, pvmax, nneg, nhigh, nnegdeliv, nnegtot, rmax_bound,
               sig, dW, fx, out_x, dmin, smin, sneg, ulast):
    """r1_q2noisyf.native_chunk_noisyf with the field and the target-only cascade (Q is (1, 4) for thp, (1, 0) otherwise)."""
    N, n = X.shape; ns = Q.shape[1]
    f = np.empty(n); pn = np.empty(N); wn_ = np.empty(N); lxn = np.empty(N); a = np.empty(N); u = np.empty(N); uf = np.empty(N); y = np.empty(N); v = np.empty(N); lx = np.empty(N); last = np.empty(N)
    K1 = np.empty((N, n)); K2 = np.empty((N, n)); K3 = np.empty((N, n)); K4 = np.empty((N, n)); XP = np.empty((N, n))
    D1 = np.empty((1, ns)); D2 = np.empty((1, ns)); D3 = np.empty((1, ns)); D4 = np.empty((1, ns)); QP = np.empty((1, ns))
    h2 = 0.5 * dt; h6 = dt / 6.0
    nr = 0; nz = 0; nw = 0; nwin = wlo.size
    for jstep in range(nsteps):
        sloc = kw + jstep; t = tabs0 + jstep * dt
        for i in range(N):
            wn_[i] = sig * dW[jstep, i] / dt
            pn[i] = par[i] + wn_[i]
        _stage_t(X, Q, pn, ts, G, port, gain, m, rp, ci, wv, U, tgt, hp, w, bo_t, a, u, uf, y, v, D1, K1, f, _ramp(t, t0r, t1r), smin, sneg)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K1[i, k]
        for s in range(ns):
            QP[0, s] = Q[0, s] + h2 * D1[0, s]
        _stage_t(XP, QP, pn, ts, G, port, gain, m, rp, ci, wv, U, tgt, hp, w, bo_t, a, u, uf, y, v, D2, K2, f, _ramp(t + h2, t0r, t1r), smin, sneg)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K2[i, k]
        for s in range(ns):
            QP[0, s] = Q[0, s] + h2 * D2[0, s]
        _stage_t(XP, QP, pn, ts, G, port, gain, m, rp, ci, wv, U, tgt, hp, w, bo_t, a, u, uf, y, v, D3, K3, f, _ramp(t + h2, t0r, t1r), smin, sneg)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + dt * K3[i, k]
        for s in range(ns):
            QP[0, s] = Q[0, s] + dt * D3[0, s]
        _stage_t(XP, QP, pn, ts, G, port, gain, m, rp, ci, wv, U, tgt, hp, w, bo_t, a, u, uf, y, v, D4, K4, f, _ramp(t + dt, t0r, t1r), smin, sneg)
        for i in range(N):
            for k in range(n):
                X[i, k] = X[i, k] + h6 * (K1[i, k] + 2.0 * K2[i, k] + 2.0 * K3[i, k] + K4[i, k])
                if not np.isfinite(X[i, k]):
                    return 1, nr, nz, nw
        for s in range(ns):
            Q[0, s] = Q[0, s] + h6 * (D1[0, s] + 2.0 * D2[0, s] + 2.0 * D3[0, s] + D4[0, s])
            if not np.isfinite(Q[0, s]):
                return 1, nr, nz, nw
        al = _ramp(t + dt, t0r, t1r)
        for j in range(N):
            uf[j] = al * U[j]
            a[j] = sn._sig(X[j, 0] + X[j, 2] + X[j, 4] + uf[j], sn._V0P2); u[j] = a[j] - m[j]; y[j] = u[j]
        if hp:
            y[tgt] = (1.0 - al) * u[tgt] + al * _tgt_hp(u[tgt], Q, w, bo_t, D1)
        _coupling(y, rp, ci, wv, v)
        for j in range(N):
            if m[j] + y[j] < dmin[j]:
                dmin[j] = m[j] + y[j]
            if m[j] + y[j] < 0.0:
                nnegtot[j] += 1
                for ww in range(nwin):
                    if sloc >= wlo[ww] and sloc < whi[ww]:
                        nnegdeliv[ww, j] += 1
        for i in range(N):
            c0 = a[i]
            pv = sn._sig(X[i, 6] + X[i, 8], sn._V0PV)
            last[i] = nk._biquad(coef, fst[i], c0)
            Ci = G * v[i]
            lx[i] = nk._biquad(coef, fc[i], Ci)
            lxn[i] = nk._biquad(coef, fx[i], wn_[i])
            if c0 < rmin[i]:
                rmin[i] = c0
            if c0 > rmax[i]:
                rmax[i] = c0
            if pv < pvmin[i]:
                pvmin[i] = pv
            if pv > pvmax[i]:
                pvmax[i] = pv
            if c0 < 0.0 or pv < 0.0:
                nneg[i] += 1
            if c0 > rmax_bound or pv > rmax_bound:
                nhigh[i] += 1
            if nwin > 0:
                uu = par[i] + Ci
                for ww in range(nwin):
                    if sloc >= wlo[ww] and sloc < whi[ww]:
                        usum[ww, i] += uu; usq[ww, i] += uu * uu
                        if uu < umin[ww, i]:
                            umin[ww, i] = uu
                        if uu > umax[ww, i]:
                            umax[ww, i] = uu
        if (sloc + 1) % er == 0:
            for i in range(N):
                out_r[i, nr] = last[i]; out_c[i, nr] = lx[i]; out_x[i, nr] = lxn[i]
            nr += 1
        if (sloc + 1) % ez == 0:
            for i in range(N):
                zr = 0.0; zi = 0.0
                for k in range(n):
                    dd = X[i, k] - x0[i, k]
                    zr += pr[i, k] * dd; zi -= pim[i, k] * dd
                out_zp[i, nz] = zr + 1j * zi
            nz += 1
        for i in range(N):
            out_raw[i, nw] = a[i]; out_y[i, nw] = y[i]
        nw += 1
        ulast[0] = uf[tgt]
        if jstep == nsteps - 1:
            for i in range(N):
                out_clast[i] = G * v[i]
    return 0, nr, nz, nw


@njit(cache=True)
def _tgt_filter_sine(A, f_hz, off, t_end, dt, ns, w, bo_t):
    """r1_q2fast._filter_sine_fast for the target cascade (_tgt_hp): RK4 at dt, input off + A sin(2 pi f t); post-step outputs."""
    n = int(round(t_end / dt)); out = np.empty(n); Q = np.full((1, ns), off); QP = np.empty((1, ns))
    d1 = np.empty((1, ns)); d2 = np.empty((1, ns)); d3 = np.empty((1, ns)); d4 = np.empty((1, ns))
    h2 = 0.5 * dt; h6 = dt / 6.0
    for k in range(n):
        t = k * dt
        u = off + A * np.sin(2.0 * np.pi * f_hz * t); _tgt_hp(u, Q, w, bo_t, d1)
        for s in range(ns):
            QP[0, s] = Q[0, s] + h2 * d1[0, s]
        u = off + A * np.sin(2.0 * np.pi * f_hz * (t + h2)); _tgt_hp(u, QP, w, bo_t, d2)
        for s in range(ns):
            QP[0, s] = Q[0, s] + h2 * d2[0, s]
        _tgt_hp(u, QP, w, bo_t, d3)
        for s in range(ns):
            QP[0, s] = Q[0, s] + dt * d3[0, s]
        u = off + A * np.sin(2.0 * np.pi * f_hz * (t + dt)); _tgt_hp(u, QP, w, bo_t, d4)
        for s in range(ns):
            Q[0, s] = Q[0, s] + h6 * (d1[0, s] + 2.0 * d2[0, s] + 2.0 * d3[0, s] + d4[0, s])
        out[k] = _tgt_hp(u, Q, w, bo_t, d1)
    return out


@njit(cache=True)
def _tgt_filter_const(dc, q0, t_end, dt, w, bo_t, al):
    """Target cascade from states q0 under a constant input dc; returns the delivered deviation (1 - al) dc + al (dc - q4 + bo_t)."""
    n = int(round(t_end / dt)); Q = np.full((1, 4), q0); QP = np.empty((1, 4)); d1 = np.empty((1, 4)); d2 = np.empty((1, 4)); d3 = np.empty((1, 4)); d4 = np.empty((1, 4))
    h2 = 0.5 * dt; h6 = dt / 6.0
    for k in range(n):
        _tgt_hp(dc, Q, w, bo_t, d1)
        for s in range(4):
            QP[0, s] = Q[0, s] + h2 * d1[0, s]
        _tgt_hp(dc, QP, w, bo_t, d2)
        for s in range(4):
            QP[0, s] = Q[0, s] + h2 * d2[0, s]
        _tgt_hp(dc, QP, w, bo_t, d3)
        for s in range(4):
            QP[0, s] = Q[0, s] + dt * d3[0, s]
        _tgt_hp(dc, QP, w, bo_t, d4)
        for s in range(4):
            Q[0, s] = Q[0, s] + h6 * (d1[0, s] + 2.0 * d2[0, s] + 2.0 * d3[0, s] + d4[0, s])
    return (1.0 - al) * dc + al * _tgt_hp(dc, Q, w, bo_t, d1)


# ------------------------------------------------------------------ integration ------------------------------------------------------
def q_init_t(x0, m, cfg, al0=0.0):
    """Target cascade states at d_t(0) (rate with the field at the start time); (1, 0) without the filter."""
    if not cfg["hp"]:
        return np.zeros((1, 0))
    X = np.asarray(x0, float); N = X.shape[0]; r = np.empty(N); _rates(X, al0 * np.asarray(cfg["U"], float), r)
    return np.full((1, 4), r[cfg["tgt"]] - np.broadcast_to(np.asarray(m, float), (N,))[cfg["tgt"]])


def run_tdcs(x_init, Q_init, par, G, m, dt, T, net_csr, cfg, modal, tabs0, t0r, t1r, sig=0.0, gen=None, fx_state=None, fst=None, fc=None, windows=(), chunk=100_000, k=rc.K, sink=None, dW_fixed=None):
    """r1_q2noisyf.run_native_noisyf with the tDCS kernel; cfg = dict(U (N,) mV, tgt, hp, bo_t). PING+: sig 0, gen None (dW = 0)."""
    X = np.array(x_init, float).copy(); Q = np.array(Q_init, float).copy(); N = X.shape[0]
    par = np.asarray(par, float).copy(); m = np.broadcast_to(np.asarray(m, float), (N,)).copy()
    U = np.ascontiguousarray(cfg["U"], float).copy(); tgt = int(cfg["tgt"]); hp = bool(cfg["hp"]); bo_t = float(cfg["bo_t"])
    if U.shape != (N,) or Q.shape != (1, 4 if hp else 0):
        raise ValueError("field vector or target filter state shape does not match the arm")
    nsteps = rc.steps(T, dt); er = rc.steps(rc.STORE_R, dt); ez = rc.steps(rc.STORE_Z, dt)
    if nsteps % ez or nsteps % er:
        raise ValueError("duration must be a whole number of storage intervals")
    rp, ci, wv = net_csr; x0 = np.asarray(modal[0], float); pc = np.asarray(modal[1], complex)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
    al0 = float(_ramp(tabs0, t0r, t1r)); r_init = np.empty(N); _rates(X, al0 * U, r_init)
    fst = (np.array([nc.filter_init(coef, r_init[i]) for i in range(N)]) if fst is None else np.array(fst, float).copy())
    if fc is None:
        u0 = r_init - m; y0 = u0.copy()
        if hp:
            y0[tgt] = (1.0 - al0) * u0[tgt] + al0 * _tgt_hp(u0[tgt], Q, float(fq.WC), bo_t, np.empty((1, 4)))
        v0 = np.empty(N); _coupling(y0, rp, ci, wv, v0); c_init = float(G) * v0
        fc = np.array([nc.filter_init(coef, c_init[i]) for i in range(N)])
    else:
        fc = np.array(fc, float).copy(); c_init = None
    wlo, whi = rc.window_steps(windows, dt); nwn = len(windows)
    acc = dict(usum=np.zeros((nwn, N)), usq=np.zeros((nwn, N)), umin=np.full((nwn, N), np.inf), umax=np.full((nwn, N), -np.inf),
               rmin=np.full(N, np.inf), rmax=np.full(N, -np.inf), pvmin=np.full(N, np.inf), pvmax=np.full(N, -np.inf), nneg=np.zeros(N, np.int64), nhigh=np.zeros(N, np.int64),
               nnegdeliv=np.zeros((nwn, N), np.int64), nnegtot=np.zeros(N, np.int64), dmin=np.full(N, np.inf), smin=np.full(N, np.inf), sneg=np.zeros(N, np.int64))
    mem = None
    if sink is None:
        mem = dict(r=np.empty((N, nsteps // er)), zp=np.empty((N, nsteps // ez), complex), raw=np.empty((N, nsteps)), c=np.empty((N, nsteps // er)), y=np.empty((N, nsteps)), x=np.empty((N, nsteps // er)))
        def sink(kind_, start, block):
            mem[kind_][:, start:start + block.shape[1]] = block
    cmax = max(chunk // ez, 1) * ez
    br = np.empty((N, cmax // er)); bz = np.empty((N, cmax // ez), complex); bw = np.empty((N, cmax)); bc = np.empty((N, cmax // er)); by = np.empty((N, cmax)); bx = np.empty((N, cmax // er))
    clast = np.zeros(N); fx = np.zeros((N, 2)) if fx_state is None else np.array(fx_state, float).copy(); ulast = np.zeros(1)
    pos = dict(r=0, zp=0, raw=0, c=0, y=0, x=0); s = 0
    while s < nsteps:
        mm = min(cmax, nsteps - s)
        dW = dW_fixed[s:s + mm] if dW_fixed is not None else (gen.standard_normal((mm, N)) * np.sqrt(dt) if gen is not None else np.zeros((mm, N)))
        st, nr, nz, nw = chunk_tdcs(X, Q, par, 1.0 / k, dt, mm, s, float(tabs0 + s * dt), float(t0r), float(t1r), rp, ci, wv, float(G), m, rc.PORT, rc.B_GAIN, U, tgt, hp, float(fq.WC), bo_t,
                                    x0, pc.real.copy(), pc.imag.copy(), coef, fst, fc, er, ez, br, bz, bw, bc, by, clast, wlo, whi,
                                    acc["usum"], acc["usq"], acc["umin"], acc["umax"], acc["rmin"], acc["rmax"], acc["pvmin"], acc["pvmax"],
                                    acc["nneg"], acc["nhigh"], acc["nnegdeliv"], acc["nnegtot"], float(nodes.R_MAX), float(sig), np.ascontiguousarray(dW, float), fx, bx, acc["dmin"], acc["smin"], acc["sneg"], ulast)
        if st:
            raise FloatingPointError(f"nonfinite state in chunk starting at absolute time {tabs0 + s * dt}")
        sink("r", pos["r"], br[:, :nr]); sink("zp", pos["zp"], bz[:, :nz]); sink("raw", pos["raw"], bw[:, :nw]); sink("c", pos["c"], bc[:, :nr]); sink("y", pos["y"], by[:, :nw]); sink("x", pos["x"], bx[:, :nr])
        pos["r"] += nr; pos["zp"] += nz; pos["raw"] += nw; pos["c"] += nr; pos["y"] += nw; pos["x"] += nr; s += mm
    return dict(mem=mem, counts=pos, acc=acc, final=X, fx_final=fx, Q_final=Q, filter_coef=coef, filter_init=r_init, filter_final=fst, fc_init=c_init, fc_final=fc, c_last=clast, u_last=float(ulast[0]), T=T, dt=dt)


def run_record_tdcs(S, c, x0, p, G, m, modal, scratch, cfg, sig=0.0, gen=None, log=None):
    """r1_q2noisyf.run_record_noisyf with the tDCS kernel: one generator consumed from absolute t = 0 (PING- only), the direct-noise filter
    continued across segments, x sunk only when the scratch has it; per-phase stage and post-step delivered minima and the field at
    every segment end."""
    N = S["net"]["N"]; dt = c["dt"]; csr = S["net"]["csr"]; on = c["onset"]; t_ret = on["t_retain0"]; has_x = "x" in scratch.maps
    wins = [tuple(w) for w in c["windows"]] + [tuple(c["norm"])]
    X = np.array(x0, float).copy(); Q = q_init_t(X, m, cfg); fx = None; fst = None; fc = None; f_init = None; c_init = None; acc = None
    offsets = dict(r=0, zp=0, raw=0, c=0, y=0, x=0); n_seg = rc.steps(s3.SEGMENT_S, dt); n_A = rc.steps(t_ret, dt); n_total = rc.steps(on["t_total"], dt)
    diag = dict(t_end=[], env_mean=[], rate_mean=[], a_end=[], neg=[], u_end=[], stage_neg=[]); nnegdeliv = np.zeros((len(wins), N), np.int64); neg_B = np.zeros(N, np.int64); neg_A = np.zeros(N, np.int64)
    dmin = dict(onset=np.full(N, np.inf), retained=np.full(N, np.inf)); smin = dict(onset=np.full(N, np.inf), retained=np.full(N, np.inf)); sneg = dict(onset=np.zeros(N, np.int64), retained=np.zeros(N, np.int64))
    c_idx = []; c_val = []; step = 0; t_start = time.time(); nseg_done = 0; o = None
    while step < n_total:
        n_this = min(n_seg, (n_A if step < n_A else n_total) - step); tabs = step * dt; seg_len = n_this * dt; retained = step >= n_A
        blk = dict(r=[], zp=[])
        if retained:
            t0_rel = tabs - t_ret
            local_w = [(max(lo - t0_rel, 0.0), max(hi - t0_rel, 0.0)) for lo, hi in wins]; local_w = [(lo, hi) for lo, hi in local_w if hi > lo]
            def sink(kind, start, block, blk=blk):
                if kind == "x" and not has_x:
                    return
                scratch.sink(kind, offsets[kind] + start, block)
                if kind == "zp":
                    blk["zp"].append(float(np.abs(block).mean()))
                elif kind == "r":
                    blk["r"].append(float(block.mean()))
        else:
            local_w = []
            def sink(kind, start, block, blk=blk):
                if kind == "zp":
                    blk["zp"].append(float(np.abs(block).mean()))
                elif kind == "r":
                    blk["r"].append(float(block.mean()))
        o = run_tdcs(X, Q, p, G, m, dt, seg_len, csr, cfg, modal, tabs, on["shadow_end"], on["ramp_end"], sig=sig, gen=gen, fx_state=fx, fst=fst, fc=fc,
                     windows=local_w if local_w else (), chunk=rc.steps(min(seg_len, 1.0), dt), sink=sink)
        if f_init is None:
            f_init = o["filter_init"]
        X, Q, fst, fc, fx = o["final"], o["Q_final"], o["filter_final"], o["fc_final"], o["fx_final"]
        diag["t_end"].append(tabs + seg_len); diag["env_mean"].append(float(np.mean(blk["zp"]))); diag["rate_mean"].append(float(np.mean(blk["r"])))
        diag["a_end"].append(float(_ramp(tabs + seg_len, on["shadow_end"], on["ramp_end"]))); diag["neg"].append(int(o["acc"]["nnegtot"].sum()))
        diag["u_end"].append(o["u_last"]); diag["stage_neg"].append(int(o["acc"]["sneg"].sum()))
        ph = "retained" if retained else "onset"; dmin[ph] = np.minimum(dmin[ph], o["acc"]["dmin"]); smin[ph] = np.minimum(smin[ph], o["acc"]["smin"]); sneg[ph] += o["acc"]["sneg"]
        if retained:
            if c_init is None:
                c_init = np.full(N, np.nan)
            neg_B += o["acc"]["nnegtot"]; kk_ = 0
            for w_, (lo, hi) in enumerate(wins):
                if max(hi - t0_rel, 0.0) > max(lo - t0_rel, 0.0):
                    nnegdeliv[w_] += o["acc"]["nnegdeliv"][kk_]; kk_ += 1
            for kk in o["counts"]:
                offsets[kk] += o["counts"][kk]
            c_idx.append(offsets["y"] - 1); c_val.append(o["c_last"].copy())
            acc = s3._merge_acc(acc, o["acc"], wins, t0_rel)
        else:
            neg_A += o["acc"]["nnegtot"]
        step += n_this; nseg_done += 1
        if log is not None and nseg_done % 30 == 0:
            log(f"{c['id']} {step * dt:.0f}/{on['t_total']:.0f} s, {time.time() - t_start:.0f} s wall")
    return dict(final=X, Q_final=Q, filter_init=np.asarray(f_init, float), filter_final=np.asarray(fst, float), fc_init=np.asarray(c_init, float), fc_final=np.asarray(fc, float),
                acc=acc, counts=offsets, n_steps=n_total, nnegdeliv=nnegdeliv, nnegtot=neg_A + neg_B, nneg_onset=neg_A, nneg_retained=neg_B, c_last=o["c_last"], diag=diag,
                c_samples_idx=np.array(c_idx, np.int64), c_samples=np.array(c_val), dmin_onset=dmin["onset"], dmin_retained=dmin["retained"], fx_final=np.asarray(fx, float),
                stage_min_onset=smin["onset"], stage_min_retained=smin["retained"], stage_neg_onset=sneg["onset"], stage_neg_retained=sneg["retained"])


# ------------------------------------------------------------------ references, means, cases -------------------------------------------
def reference(br, r):
    """The accepted native case, archive and result of a branch realization: result status ok, archive hash equal across file, result
    and sidecar, and the case file equal to the archived case."""
    B = BRANCHES[br]; cid = B["tmpl"].format(r=r); d = os.path.join(rc.NOTES, B["folder"])
    cp = os.path.join(d, "cases", cid + ".json"); ap = os.path.join(d, "records", cid + ".npz"); rp = os.path.join(d, "results", cid + ".json")
    res = json.load(open(rp)); side = json.load(open(ap[:-4] + ".json")); h = rc.sha(ap); case = json.load(open(cp))
    if res.get("status") != "ok" or h != res.get("npz_sha256") or h != side.get("npz_sha256", h):
        raise RuntimeError(f"reference archive not accepted or its hash differs: {cid}")
    if json.dumps(side["meta"]["case"], sort_keys=True) != json.dumps(case, sort_keys=True):
        raise RuntimeError(f"reference case file differs from its archived case: {cid}")
    return dict(id=cid, case=case, archive=os.path.relpath(ap, rc.ROOT), npz_sha256=h, case_sha256=rc.sha(cp), sidecar_sha256=rc.sha(ap[:-4] + ".json"), result=os.path.relpath(rp, rc.ROOT), path=ap)


def realizations(which=None):
    """Primary realizations first, branches alternating: (plus 1402), (minus 4201), (plus 1401), (minus 4202)."""
    return [tuple(x) for x in which] if which else [(br, BRANCHES[br]["realizations"][i]) for i in range(2) for br in ("plus", "minus")]


def mean_file(br, r, root=OUT):
    return os.path.join(root, "inputs", f"b_{br}_{BRANCHES[br]['key']}{r}.npy")


def freeze_mean(br, r, archive_path, archive_sha, root=OUT):
    """b = mean(rate_window[:, :, 0], axis=0) of the matched native archive (the r1_q2comp / r1_q2noisyf high-pass rule), saved and pinned;
    only b[25] enters the target filter. Refuses to overwrite a different existing file."""
    if rc.sha(archive_path) != archive_sha:
        raise RuntimeError(f"native archive hash changed: {archive_path}")
    b = np.asarray(np.load(archive_path)["rate_window"][:, :, 0], float).mean(axis=0)
    if b.shape != (82,) or not np.all(np.isfinite(b)):
        raise RuntimeError("native sender means are not finite")
    pth = mean_file(br, r, root); os.makedirs(os.path.dirname(pth), exist_ok=True)
    if os.path.exists(pth):
        if not np.array_equal(np.load(pth), b):
            raise RuntimeError(f"existing frozen mean differs: {pth}")
    else:
        np.save(pth, b)
    return dict(file=os.path.relpath(pth, rc.ROOT), sha=s3.sha_arr(b), b_t=float(b[TARGET]), source=os.path.relpath(archive_path, rc.ROOT), source_sha256=archive_sha,
                rule="mean(rate_window[:, :, 0], axis=0) over the two scored windows of the matched native archive (r1_q2comp / r1_q2noisyf high-pass rule); only b[25] is used")


def production_means():
    return {(br, r): freeze_mean(br, r, reference(br, r)["path"], reference(br, r)["npz_sha256"]) for br, r in realizations()}


def carrier_cfg(c):
    t_ret = c["onset"]["t_retain0"]; dw = [[lo + t_ret + GUARD_S, hi + t_ret - GUARD_S] for lo, hi in c["windows"]]; blocks = []
    for lo, hi in dw:
        nb = max(1, int(np.floor((hi - lo) / BLOCK_TARGET_S + 1e-9))); e = np.linspace(lo, hi, nb + 1); blocks.append([[float(e[k]), float(e[k + 1])] for k in range(nb)])
    return dict(f0_hz=qn.F0_HZ, rate_hz=qn.FS / (qn.D1 * qn.D2), pass_hz=qn.PASS_HZ, stop_hz=qn.STOP_HZ, att_design_db=qn.ATT_DB, att_required_db=qn.ATT_REQ_DB, decimation=[qn.D1, qn.D2],
                diag_windows_abs=dw, guard_s=GUARD_S, blocks_abs=blocks,
                signals="a = 2 LP[(r - <r>) e^{-i w0 t}] of the raw rate, c = 2 LP[(C - <C>) e^{-i w0 t}] of C = G W y, s, sC the real low-passes (r1_q2natc.demod_stream, production FIR)",
                estimator="r1_slcal.carrier_stats: F0 + amplitude-weighted mean phase increment (primary), unwrapped mean phase slope (independent), low-amplitude fraction; same estimator for every arm",
                reliability=f"fewer than {sl.AMP_RULE:.0%} of samples with |a| < 0.1 median |a| (production rule); a finite phase statistic alone does not establish a resolved carrier",
                ridge=dict(band_hz=list(RIDGE_BAND), window_segment_s=RIDGE_SEG_S[0], block_segment_s=RIDGE_SEG_S[1], estimator="Welch, Hann, 50% overlap, constant detrend; peak by parabolic interpolation of log power; FWHM by linear half-maximum crossings"))


def apply_sched(c, sched):
    t_ret = sched["t_total"] - sched["retain"]
    c["onset"] = dict(c["onset"], shadow_end=sched["shadow_end"], ramp_end=sched["ramp_end"], t_total=sched["t_total"], t_retain0=t_ret, windows_abs=[list(w) for w in sched["win_abs"]], norm_abs=list(sched["norm_abs"]))
    c["T"] = sched["retain"]; c["windows"] = [[lo - t_ret, hi - t_ret] for lo, hi in sched["win_abs"]]; c["norm"] = [sched["norm_abs"][0] - t_ret, sched["norm_abs"][1] - t_ret]


def tdcs_cases(sched=None, arms=PRODUCTION_ARMS, which=None, means=None, nrefs=None):
    """Cases cloned from the accepted native case of each realization; only the declared VARY keys (and the schedule keys for a compressed
    schedule) differ. means: {(branch, r): baseline dict} for thp (default: the pinned production means). nrefs: {(branch, r): native
    reference dict} overriding the production archive (fixture)."""
    out = []
    for br, r in realizations(which):
        ref = reference(br, r); base = ref["case"]; B = BRANCHES[br]
        for arm in arms:
            A = ARMS[arm]; c = copy.deepcopy(base); c.pop("demod", None)
            c.update(id=base["id"].replace(B["old"], f"{PREFIX}{arm}"), variant=f"{PREFIX}{arm}", variant_desc=A["desc"], id_prefix=PREFIX, block=f"fit_{BLOCK}", release=None, spec=SPEC, spec_notes=list(SPEC_NOTES),
                     task="left-DLPFC polarization and target-output ISO filter", branch=br)
            if sched is not None:
                apply_sched(c, sched)
            bl = None
            if A["hp"]:
                bl = (means or production_means())[(br, r)]
            c["filter"] = dict(arm=arm, hp=A["hp"], target=TARGET, kind=(3 if A["hp"] else 0), n_states=(4 if A["hp"] else 0), pole_hz=fq.POLE_HZ, wc_rad_s=float(fq.WC),
                               sections=("target only: four low-pass sections dq/dt = wc (v - q) on d_t = r_t - m_t; delivered deviation y_t = (1 - a) d_t + a (d_t - q4 + b_t - m_t); every other sender "
                                         "y_j = d_j exactly; the target's local synapses use r_t" if A["hp"] else "exact bypass y_j = d_j for every sender"),
                               initialization=("target cascade at d_t(0), integrated from absolute t = 0 through the shadow" if A["hp"] else None), clocks="physical seconds",
                               integration="joint RK4 with the neural states at all four stages", baseline=bl)
            c["field"] = dict(target=TARGET, label=TARGET_LABEL, u_mv=A["u_mv"], units="mV, model somatic voltage (no montage or current conversion)",
                              site="pyramidal (P2) somatic offset inside the target's sigmoid, r_t = S(x0 + x2 + x4 + u(t)), at all four RK4 stages and the post-step rate; PV offset 0",
                              ramp="u(t) = a(t) u_mv with the onset weight a(t)", routing="r_t drives the target's local pyramidal-output synapses (state indices 1, 7), its transmitted deviation d_t = r_t - m_t, the recorded rate and the local BOLD term 270 r_f",
                              observation="no direct term: u reaches X only through rates and delivered input")
            c["fast_measurement"] = dict(c["fast_measurement"], bands_hz=[list(b) for b in qn.BEAT_BANDS])
            c["carrier"] = carrier_cfg(c)
            if nrefs is not None and (br, r) in nrefs:
                c["native_reference"] = dict(nrefs[(br, r)])
            else:
                c["native_reference"] = dict(id=ref["id"], archive=ref["archive"], npz_sha256=ref["npz_sha256"], case_sha256=ref["case_sha256"], branch=br, realization=r, self=False,
                                             rule="cn_mu = bold_mu (bold_status 0) of this archive; windows, normalization, onset, initial state, input, SC, coupling and noise path must match; a missing or mismatched archive fails the record")
            out.append(c)
    return out


def case_problems(c, ref_case, sched=False):
    """Keys outside the declared variation that differ from the accepted native case."""
    vary = VARY | (VARY_SCHED if sched else set())
    return sorted(k for k in set(c) | set(ref_case) if k not in vary and json.dumps(c.get(k), sort_keys=True, default=str) != json.dumps(ref_case.get(k), sort_keys=True, default=str))


# ------------------------------------------------------------------ worker setup ------------------------------------------------------
def branch_setup(S, c):
    """Initial state, input, reference, chart and noise generator of the case, each verified against the case hashes."""
    N = S["net"]["N"]
    if c["branch"] == "plus":
        bov = float(c["beta_over_H"]); S, ch, ics = s3b.setup_auto(bov, (int(c["ic"]),), S=S); x0 = ics[c["ic"]][0]; P = S["parent"]
        inp = rv.inputs_general(P["I"], c["alpha"], bov, c["G"], P["m"], S["net"]); p = inp["p"]
        if s3.sha_arr(x0) != c["x0_sha"] or s3.chart_sha(ch) != c["chart_sha"] or s3.sha_arr(p) != c["p_sha"] or abs(inp["beta"] - c["beta"]) > 1e-9:
            raise RuntimeError("initial state, chart, input vector or physical beta differs from the case")
        return dict(S=S, x0=x0, p=np.asarray(p, float), m=P["m"], modal=(ch["x_star"], ch["p"]), G=c["G"], sig=0.0, gen=None, noisy=False)
    st_ = qim.setting(S, c)
    return dict(S=S, x0=st_["x"].reshape(N, 10), p=np.asarray(st_["p"], float), m=st_["m"], modal=st_["modal"], G=c["G"], sig=float(c["noise"]["sigma_input"]), gen=rc.noise_stream(c["seed"], N), noisy=True)


def intervention(c, m, N):
    arm = c["filter"]["arm"]; A = ARMS[arm]; fl = c["field"]; ft = c["filter"]
    if fl["target"] != TARGET or ft["target"] != TARGET or fl["u_mv"] != A["u_mv"] or bool(ft["hp"]) != A["hp"] or ft["kind"] != (3 if A["hp"] else 0) or abs(ft["wc_rad_s"] - fq.WC) > 1e-12:
        raise RuntimeError("field or filter differs from the arm")
    U = np.zeros(N); U[TARGET] = float(fl["u_mv"]); bo_t = 0.0; b_t = None
    if A["hp"]:
        bl = ft["baseline"]; b = np.load(os.path.join(rc.ROOT, bl["file"]))
        if s3.sha_arr(b) != bl["sha"] or b.shape != (N,) or float(b[TARGET]) != bl["b_t"]:
            raise RuntimeError("frozen target mean differs from the case")
        b_t = float(b[TARGET]); bo_t = b_t - float(np.broadcast_to(np.asarray(m, float), (N,))[TARGET])
    return dict(U=U, tgt=TARGET, hp=A["hp"], bo_t=bo_t, b_t=b_t)


def reference_mu(c):
    """The matched native archive: hash, branch, realization, windows, normalization, onset, initial state, input, SC, coupling, noise;
    returns the common normalization mu (bold_mu where bold_status == 0) and the evidence."""
    nr = c["native_reference"]; ap = os.path.join(rc.ROOT, nr["archive"])
    if not os.path.exists(ap):
        raise RuntimeError(f"native reference archive missing ({nr['archive']}): common normalization cannot be formed")
    if rc.sha(ap) != nr["npz_sha256"]:
        raise RuntimeError("native reference archive hash differs from the case")
    rcase = json.load(open(ap[:-4] + ".json"))["meta"]["case"]; bad = []
    for k in ("windows", "norm", "dt", "T", "x0_sha", "p_sha", "W_sha", "G", "alpha", "beta", "m"):
        if json.dumps(rcase.get(k), sort_keys=True) != json.dumps(c.get(k), sort_keys=True):
            bad.append(k)
    for k in ("shadow_end", "ramp_end", "t_total", "t_retain0", "windows_abs", "norm_abs"):
        if json.dumps(rcase["onset"].get(k)) != json.dumps(c["onset"].get(k)):
            bad.append(f"onset.{k}")
    if c["branch"] == "plus" and (rcase.get("ic") != c.get("ic") or rcase.get("chart_sha") != c.get("chart_sha")):
        bad.append("ic/chart")
    if c["branch"] == "minus" and (rcase.get("seed") != c.get("seed") or json.dumps(rcase.get("noise"), sort_keys=True) != json.dumps(c.get("noise"), sort_keys=True)):
        bad.append("seed/noise")
    if rcase.get("filter", {}).get("arm") != "native" or rcase.get("filter", {}).get("kind") != 0 or rcase.get("field", {}).get("u_mv", 0.0) != 0.0:
        bad.append("reference is not a native record")
    if bad:
        raise RuntimeError(f"native reference does not match the case in {bad}")
    z = np.load(ap); mu = np.where(np.asarray(z["bold_status"]) == 0, np.asarray(z["bold_mu"], float), np.nan)
    if not np.isfinite(mu).any():
        raise RuntimeError("native reference has no assessed BOLD normalization")
    return mu, dict(archive=nr["archive"], npz_sha256=nr["npz_sha256"], id=nr.get("id"), assessed_nodes=int(np.isfinite(mu).sum()))


def spec_pins():
    """Specification and independent-reference files: recorded beside every check, fixture and manifest, not launch-gating."""
    fs_ = SPEC_NOTES + ["notes/2026-11-27_kaiti_tdcs_plan/baseline_audit.json", "notes/2026-11-27_kaiti_tdcs_plan/polarization_calibration.json", "notes/2026-11-27_kaiti_tdcs_plan/field_reference.py"]
    return {f: rc.sha(os.path.join(rc.ROOT, f)) for f in fs_ if os.path.exists(os.path.join(rc.ROOT, f))}


def pins():
    """Launch-gating pins: every executed source and the matched baseline archives, cases and sidecars."""
    p = s3b.pins()
    for nm in KERNELS + ("r1_tdcs.py",):
        p[f"manuscript/code/ping/{nm}"] = rc.sha(os.path.join(HERE, nm))
    for br, r in realizations():
        ref = reference(br, r); p[ref["archive"]] = ref["npz_sha256"]; p[os.path.relpath(os.path.join(rc.NOTES, BRANCHES[br]["folder"], "cases", ref["id"] + ".json"), rc.ROOT)] = ref["case_sha256"]
        p[ref["archive"][:-4] + ".json"] = ref["sidecar_sha256"]
    return p


def current_rss_gb():
    return q2._rss_gb(os.getpid())


def other_workers():
    """Python processes that look like simulation workers (r1_*, network82*, run_all, slcal, noise drivers) or exceed 5 GB RSS."""
    me = {os.getpid()}; pid_ = os.getpid(); rows = []
    for _ in range(12):                                                         # this process and its ancestors (shell, caffeinate, launcher)
        try:
            pid_ = int(subprocess.run(["ps", "-o", "ppid=", "-p", str(pid_)], capture_output=True, text=True).stdout.strip() or 1)
        except ValueError:
            break
        me.add(pid_)
        if pid_ <= 1:
            break
    for ln in subprocess.run(["ps", "-axo", "pid=,rss=,etime=,command="], capture_output=True, text=True).stdout.splitlines():
        parts = ln.split(None, 3)
        if len(parts) < 4 or not parts[0].isdigit() or int(parts[0]) in me:
            continue
        pid, rss, et, cmd = int(parts[0]), int(parts[1]) * 1024 / 1e9, parts[2], parts[3]
        if cmd.startswith("caffeinate"):                                        # the power assertion holder; its Python child is listed on its own
            continue
        if "python" in cmd.lower() and (any(k in cmd for k in ("r1_", "network82", "run_all", "slcal", "noise_")) or rss > 5.0):
            rows.append(dict(pid=pid, rss_gb=round(rss, 2), etime=et, command=cmd[:160]))
    return rows


def monitored(cmd, deadline, logf, ceiling=RSS_CEILING_GB):
    """r1_slcal._monitored with this block's RSS ceiling selected for the call and restored afterwards."""
    prev = sl.RSS_CEILING_GB; sl.RSS_CEILING_GB = float(ceiling)
    try:
        code, rss_max, breach = sl._monitored(cmd, deadline, logf)
    finally:
        sl.RSS_CEILING_GB = prev
    return code, rss_max, breach


# ------------------------------------------------------------------ diagnostics ------------------------------------------------------
def bypass_witness(sc, m, cfg, chunk=400_000):
    """Over the retained record: every non-target delivered deviation equals its raw rate minus m bitwise; so does the target's unless
    the arm filters it. Also the target's delivered minimum."""
    raw = sc.maps["raw"]; y = sc.maps["y"]; N, n = raw.shape; mv = np.broadcast_to(np.asarray(m, float), (N,)); t = cfg["tgt"]; nt = np.arange(N) != t
    bad_nt = 0; bad_t = 0; ymin = np.inf
    for i0 in range(0, n, chunk):
        R = np.asarray(raw[:, i0:i0 + chunk], float); Y = np.asarray(y[:, i0:i0 + chunk], float); eq = (Y == (R - mv[:, None]))
        bad_nt += int((~eq[nt]).sum()); bad_t += int((~eq[t]).sum()); ymin = min(ymin, float(Y[t].min()) + float(mv[t]))
    return dict(samples=int(n), nontarget_mismatch=bad_nt, target_mismatch=bad_t, target_delivered_min=ymin, filtered=bool(cfg["hp"]),
                pass_=bool(bad_nt == 0 and (bad_t > 0 if cfg["hp"] else bad_t == 0)))


def carrier_diag(sc, c, G, W, keep_all=False):
    """Production 40.8-Hz demodulation of the raw rate and of C = G W y, then per guarded window: carrier_stats of a (rate) and c (incoming),
    phase slips (|increment| > pi/2), amplitude mean and CV, PLV of every node with the target, r1_q2natc.beat_stats; per sub-block:
    carrier_stats of a and of the target's c. Returns compact arrays, the full demodulates when keep_all, and provenance."""
    raw = sc.maps["raw"]; y = sc.maps["y"]; N, n = raw.shape; dt = c["dt"]; t_ret = c["onset"]["t_retain0"]; t_of = lambda k: t_ret + (np.asarray(k, float) + 1.0) * dt
    lp = qn.design_lp()
    D = qn.demod_stream(lambda i0, i1: np.asarray(raw[:, i0:i1], float), lambda i0, i1: G * (W @ np.asarray(y[:, i0:i1], np.float64)), n, t_of, lp["A"], lp["B"], N)
    D.pop("stageA", None); a, cc, t = D["a"], D["c"], D["t"]; cw = c["carrier"]
    wins = [tuple(w) for w in cw["diag_windows_abs"]]; blocks = [[tuple(b) for b in bw] for bw in cw["blocks_abs"]]; wn = len(wins); nbk = max(len(b) for b in blocks); tg = TARGET
    st = qn.beat_stats(a, cc, D["s"], t, wins, D["sC"])
    f2 = lambda: np.full((wn, N), np.nan); f3 = lambda: np.full((wn, nbk, N), np.nan)
    out = dict(car_f=f2(), car_f_slope=f2(), car_low=f2(), car_rel=np.zeros((wn, N), bool), car_valid=np.zeros((wn, N), bool), car_kur_rel=np.full(wn, np.nan), car_slips=np.zeros((wn, N), np.int64),
               car_amp=f2(), car_amp_cv=f2(), car_plv_t=f2(), inc_f=f2(), inc_f_slope=f2(), inc_low=f2(), inc_rel=np.zeros((wn, N), bool),
               blk_f=f3(), blk_f_slope=f3(), blk_low=f3(), blk_rel=np.zeros((wn, nbk, N), bool), blk_inc_f_t=np.full((wn, nbk), np.nan), blk_inc_rel_t=np.zeros((wn, nbk), bool))
    for w, win in enumerate(wins):
        cs = sl.carrier_stats(a, t, win); ci_ = sl.carrier_stats(cc, t, win)
        out["car_f"][w] = cs["f"]; out["car_f_slope"][w] = cs["f_slope"]; out["car_low"][w] = cs["low_frac"]; out["car_rel"][w] = cs["reliable"]; out["car_valid"][w] = cs["valid"]; out["car_kur_rel"][w] = cs["kuramoto"]
        out["inc_f"][w] = ci_["f"]; out["inc_f_slope"][w] = ci_["f_slope"]; out["inc_low"][w] = ci_["low_frac"]; out["inc_rel"][w] = ci_["reliable"]
        mk = (t >= win[0]) & (t < win[1]); A_ = a[:, mk]; amp = np.abs(A_)
        out["car_slips"][w] = np.sum(np.abs(np.angle(A_[:, 1:] * np.conj(A_[:, :-1]))) > np.pi / 2, axis=1); out["car_amp"][w] = amp.mean(1); out["car_amp_cv"][w] = amp.std(1) / amp.mean(1)
        if np.all(amp > 0):
            Uu = A_ / amp; out["car_plv_t"][w] = np.abs(np.mean(Uu[tg][None, :] * np.conj(Uu), axis=1))
        for b, blk in enumerate(blocks[w]):
            cb = sl.carrier_stats(a, t, blk); out["blk_f"][w, b] = cb["f"]; out["blk_f_slope"][w, b] = cb["f_slope"]; out["blk_low"][w, b] = cb["low_frac"]; out["blk_rel"][w, b] = cb["reliable"]
            ib = sl.carrier_stats(cc[tg:tg + 1], t, blk); out["blk_inc_f_t"][w, b] = ib["f"][0]; out["blk_inc_rel_t"][w, b] = ib["reliable"][0]
    for k in ("pa", "pc", "fa", "fc", "iso_rep", "iso_imp", "iso_ppos", "iso_pneg", "iso_s", "coh_rep_s", "coh_imp_s", "iso_sC", "iso_x", "x_rep_s", "x_imp_s"):
        out["beat_" + k] = np.asarray(st[k])
    out.update(tgt_demod_t=t.copy(), tgt_a=a[tg].copy(), tgt_c=cc[tg].copy())
    prov = dict(f0_hz=qn.F0_HZ, rate_hz=float(1.0 / (t[1] - t[0])), n=int(t.size), t0=float(t[0]), response=lp["response"], windows=[list(w) for w in wins], blocks=[[list(b) for b in bw] for bw in blocks],
                n_per_window=st["n"], s_imag_max=D["s_imag_max"])
    return out, (dict(a=a, c=cc, t=t, mean_r=D["mean_r"], mean_C=D["mean_C"]) if keep_all else None), prov


def ridge_stats(sc, c, intervals, seg_s, band=RIDGE_BAND):
    """Welch rate spectra of every node over each absolute interval: peak frequency (parabolic log interpolation), peak density, FWHM
    (linear half-maximum crossings, NaN when a crossing lies outside the band) and band power."""
    raw = sc.maps["raw"]; N, n = raw.shape; dt = c["dt"]; t_ret = c["onset"]["t_retain0"]; nper = rc.steps(seg_s, dt); K = len(intervals)
    out = dict(f_peak=np.full((K, N), np.nan), p_peak=np.full((K, N), np.nan), fwhm=np.full((K, N), np.nan), p_band=np.full((K, N), np.nan))
    for k_, (lo, hi) in enumerate(intervals):
        i0 = int(np.ceil((lo - t_ret) / dt - 1.0 - 1e-9)); i1 = int(np.ceil((hi - t_ret) / dt - 1.0 - 1e-9)); i0 = max(i0, 0); i1 = min(i1, n)
        if i1 - i0 < nper:
            continue
        for i in range(N):
            f, P = welch(np.asarray(raw[i, i0:i1], float), fs=1.0 / dt, window="hann", nperseg=nper, noverlap=nper // 2, detrend="constant", scaling="density")
            sel = np.flatnonzero((f >= band[0]) & (f <= band[1])); fb = f[sel]; Pb = P[sel]; j = int(np.argmax(Pb)); df = f[1] - f[0]
            out["p_band"][k_, i] = float(np.sum(Pb) * df)
            if 0 < j < Pb.size - 1 and np.all(Pb[j - 1:j + 2] > 0):
                l0, l1, l2 = np.log(Pb[j - 1:j + 2]); den = l0 - 2 * l1 + l2; dx = 0.5 * (l0 - l2) / den if den < 0 else 0.0
                out["f_peak"][k_, i] = float(fb[j] + dx * df); out["p_peak"][k_, i] = float(np.exp(l1 - 0.25 * (l0 - l2) * dx))
            else:
                out["f_peak"][k_, i] = float(fb[j]); out["p_peak"][k_, i] = float(Pb[j])
            h = 0.5 * Pb[j]; L = j
            while L > 0 and Pb[L] > h:
                L -= 1
            R = j
            while R < Pb.size - 1 and Pb[R] > h:
                R += 1
            if Pb[L] <= h and Pb[R] <= h:
                fl = fb[L] + (h - Pb[L]) / (Pb[L + 1] - Pb[L]) * df; fr = fb[R - 1] + (Pb[R - 1] - h) / (Pb[R - 1] - Pb[R]) * df; out["fwhm"][k_, i] = float(fr - fl)
    return out


def target_spectra(sc, c):
    """Hann-periodogram band powers of the target's raw rate and delivered deviation (0.25 ms, r1_q2 one-sided convention) per window
    over TSPEC_BANDS: ISO leakage, crossover and gamma transmission of the target output."""
    raw = sc.maps["raw"]; y = sc.maps["y"]; dt = c["dt"]; n = raw.shape[1]; t = ro.times(n, dt); out = np.zeros((len(c["windows"]), 2, len(TSPEC_BANDS)))
    for w, (lo, hi) in enumerate(c["windows"]):
        mk = ro.mask(t, lo, hi)
        for si, M in enumerate((raw, y)):
            Y, scale, nn = q2._hann_fft(np.asarray(M[TARGET, mk], float)); f = np.fft.rfftfreq(nn, dt); wgt = np.ones(f.size); wgt[0] = 0.5
            if nn % 2 == 0:
                wgt[-1] = 0.5
            for k, (blo, bhi) in enumerate(TSPEC_BANDS):
                sel = (f >= blo) & (f < bhi); out[w, si, k] = float(scale * np.sum(wgt[sel] * np.abs(Y[sel]) ** 2))
    return out


def rate_stats(sc, c, intervals):
    """Mean and RMS (about the interval mean) of every node's raw rate over absolute intervals."""
    raw = sc.maps["raw"]; N, n = raw.shape; dt = c["dt"]; t_ret = c["onset"]["t_retain0"]; mean = np.full((len(intervals), N), np.nan); rms = np.full((len(intervals), N), np.nan)
    for k, (lo, hi) in enumerate(intervals):
        i0 = max(int(np.ceil((lo - t_ret) / dt - 1.0 - 1e-9)), 0); i1 = min(int(np.ceil((hi - t_ret) / dt - 1.0 - 1e-9)), n); R = np.asarray(raw[:, i0:i1], float)
        mean[k] = R.mean(1); rms[k] = np.sqrt(np.mean((R - mean[k][:, None]) ** 2, 1))
    return mean, rms


def mean_drive(sc, c, p, mu_common, xi=None):
    """Per-window (and normalization-interval) mean drive X = 270 r_f + p + C_f (+ xi_f) and the per-window mean of the fixed-native BOLD
    linear_exact(X / mu_native - 1)."""
    R = sc.maps["r"]; C = sc.maps["c"]; N = R.shape[0]; t05 = ro.times(R.shape[1], rc.STORE_R); wins = [tuple(w) for w in c["windows"]] + [tuple(c["norm"])]
    masks = [ro.mask(t05, lo, hi) for lo, hi in wins]; md = np.zeros((len(wins), N)); cnm = np.full((len(wins) - 1, N), np.nan)
    for i in range(N):
        X = rc.M_LOCAL * np.asarray(R[i], float) + float(p[i]) + np.asarray(C[i], float)
        if xi is not None:
            X = X + np.asarray(xi[i], float)
        for w, mk in enumerate(masks):
            md[w, i] = float(X[mk].mean())
        if mu_common is not None and np.isfinite(mu_common[i]) and mu_common[i] > 0:
            b = hd.linear_exact(X / float(mu_common[i]) - 1.0, rc.STORE_R)
            for w, mk in enumerate(masks[:-1]):
                cnm[w, i] = float(b[mk].mean())
    return md, cnm


def encode_unavailable(extra):
    """r1_stage3.finite_expected convention for the diagnostics: sentinel plus explicit status for every ENCODED field (always present)."""
    for k in ENCODED:
        v = np.asarray(extra[k]); bad = ~np.isfinite(v); vv = v.copy(); vv[bad] = (0.0 if k == "cn_mean" else s3.MISSING)
        extra[k] = vv; extra[k + "_status"] = np.where(bad, 2, 0).astype(np.int64)
    return extra


def cn_witness(cf, mu_common, res, self_ref):
    """Fixed-normalization witness: cn_mu equals the reference mu and cn_status is 0 at every assessed node; with self normalization the
    cn BOLD reproduces the production BOLD powers and coefficients."""
    ok = np.isfinite(mu_common) & (mu_common > 0)
    w = dict(nodes=int(ok.sum()), unassessed_reference_nodes=int((~ok).sum()), cn_mu_equal=bool(np.array_equal(np.asarray(cf["cn_mu"])[ok], mu_common[ok])), cn_status_ok=bool(np.all(np.asarray(cf["cn_status"])[ok] == 0)))
    if self_ref:
        A = np.asarray(res["power"])[2][:, :, ok]; B_ = np.asarray(cf["cn_power"])[:, :, ok]; Ac = np.asarray(res["coef"])[2][:, :, ok]; Bc = np.asarray(cf["cn_coef"])[:, :, ok]
        w["self_power_max_rel"] = float(np.max(np.abs(B_ - A)) / np.max(np.abs(A))); w["self_coef_max_rel"] = float(np.max(np.abs(Bc - Ac)) / np.max(np.abs(Ac)))
    w["pass_"] = bool(w["nodes"] > 0 and w["cn_mu_equal"] and w["cn_status_ok"] and (not self_ref or max(w["self_power_max_rel"], w["self_coef_max_rel"]) < 1e-9))
    return w


# ------------------------------------------------------------------ production worker -----------------------------------------------
def record_tdcs(case_path, out_dir=None, scratch_root=None):
    """One record: verified setup, tDCS kernel, witnesses, carrier diagnostics, the accepted branch analysis, fixed native normalization,
    components, archive; scratch retired only when every witness passes (status witness_failed keeps it)."""
    out_dir = out_dir or OUT; scratch_root = scratch_root or SCRATCH
    threads = rs.enforce_threads(); c = json.load(open(case_path)); cid = c["id"]
    os.makedirs(os.path.join(out_dir, "results"), exist_ok=True); os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    res_path = os.path.join(out_dir, "results", cid + ".json"); log_path = os.path.join(out_dir, "logs", cid + ".progress")
    def log(msg):
        with open(log_path, "a") as fh:
            fh.write(time.strftime("%H:%M:%S ") + msg + "\n")
    t_all = time.time(); sc = None; rss_peak = {}; rss_now = {}; tim = {}
    def phase(nm, t0):
        tim[nm] = time.time() - t0; rss_peak[nm] = rs.rss_bytes(); rss_now[nm] = current_rss_gb(); log(f"{nm} done {tim[nm]:.0f} s, rss {rss_now[nm]:.1f} GB")
    try:
        S = s3.setup(); N = S["net"]["N"]; W = np.asarray(S["net"]["W"], float); p0 = pins()
        if s3.sha_arr(S["net"]["W"]) != c["W_sha"]:
            raise RuntimeError("worker network matrix differs from the case")
        Bs = branch_setup(S, c); S = Bs["S"]; x0, p, m, modal, G, noisy = Bs["x0"], Bs["p"], Bs["m"], Bs["modal"], Bs["G"], Bs["noisy"]
        cfg = intervention(c, m, N); arm = c["filter"]["arm"]; self_ref = bool(c["native_reference"].get("self"))
        mu_ref, ref_info = (None, dict(self=True)) if self_ref else reference_mu(c)
        os.makedirs(scratch_root, exist_ok=True); sc = qm.NoisyScratch(scratch_root, cid, N, c["dt"], c["T"]) if noisy else fq.FastScratch(scratch_root, cid, N, c["dt"], c["T"])
        t0 = time.time(); run = run_record_tdcs(S, c, x0, p, G, m, modal, sc, cfg, sig=Bs["sig"], gen=Bs["gen"], log=log); sc.flush(); phase("integration", t0)
        t0 = time.time(); byp = bypass_witness(sc, m, cfg); car, _, car_prov = carrier_diag(sc, c, G, W); tsp = target_spectra(sc, c)
        rdg = ridge_stats(sc, c, c["carrier"]["diag_windows_abs"], RIDGE_SEG_S[0]); phase("carrier", t0)
        t0 = time.time(); fsp = qn.beat_spectra(sc, c, G, W, fq.fast_signals(sc, G, W)); cw = fq.c_witness(sc, run, G, W)
        Ym = sc.maps["y"]; ymin = np.full(N, np.inf)
        for i0 in range(0, Ym.shape[1], 400_000):
            ymin = np.minimum(ymin, np.asarray(Ym[:, i0:i0 + 400_000], float).min(1))
        deliv_min = ymin + np.broadcast_to(np.asarray(m, float), (N,)); ty = ro.times(Ym.shape[1], c["dt"]); deliv_min_win = np.full((len(c["windows"]), N), np.inf)
        for w_, (lo, hi) in enumerate(c["windows"]):
            ix = np.flatnonzero(ro.mask(ty, lo, hi))
            for i0 in range(int(ix[0]), int(ix[-1]) + 1, 400_000):
                deliv_min_win[w_] = np.minimum(deliv_min_win[w_], np.asarray(Ym[:, i0:min(i0 + 400_000, int(ix[-1]) + 1)], float).min(1))
        deliv_min_win += np.broadcast_to(np.asarray(m, float), (N,))[None, :]
        sc.release(["y"]); phase("fast_spectra", t0)
        t0 = time.time(); xi = sc.maps["x"] if noisy else None
        res = qm.analyze_noisyf(S, c, sc, run, p, G, m, xi) if noisy else rd.analyze_record_fit_delay(S, c, sc, run, p, G, m)
        mu_common = np.where(np.asarray(res["bold_status"]) == 0, np.asarray(res["bold_mu"], float), np.nan) if self_ref else mu_ref
        nb = res["coef"].shape[4]
        cf = qm.counterfactual_noisyf(S, c, sc, p, G, m, nb, xi, mu_common=mu_common) if noisy else q2.counterfactual(S, c, sc, p, G, m, nb, mu_common=mu_common)
        cnw = cn_witness(cf, mu_common, res, self_ref); md, cnm = mean_drive(sc, c, p, mu_common, xi)
        sp = qm.slow_spectra_noisyf(S, c, sc, p, G, m, xi) if noisy else q2.slow_spectra(S, c, sc, p, G, m); phase("analysis", t0)
        srcs = sc.sources(); arrays = s3.archive_auto(res, run, srcs); wins_n = len(c["windows"])
        t0 = time.time(); Fcomp, clos = (qm.component_bold_m if noisy else qn.component_bold_n)(sc, c, p, np.asarray(arrays["bold_mu"], float), np.asarray(arrays["bold_status"]), arrays["coef"]); phase("component_bold", t0)
        expected = s3.expected_schema_auto(N, wins_n, nb, int(arrays["crossing_times"].size)); expected["raw_sources"] = {"shape": [len(srcs), 1], "dtype": "float64"}
        qf = np.zeros((N, 4)); Qf = run["Q_final"]; qf[TARGET, :Qf.shape[1]] = Qf[0]; dg = run["diag"]
        extra = dict(fc_final=run["fc_final"], q_final=qf, nnegdeliv=run["nnegdeliv"].astype(float), nnegdeliv_total=run["nnegtot"].astype(float), nneg_onset=run["nneg_onset"].astype(float), c_last=run["c_last"],
                     onset_t=np.array(dg["t_end"]), onset_env_mean=np.array(dg["env_mean"]), onset_rate_mean=np.array(dg["rate_mean"]), onset_a=np.array(dg["a_end"]), onset_neg=np.array(dg["neg"], float),
                     onset_u=np.array(dg["u_end"]), onset_stage_neg=np.array(dg["stage_neg"], float),
                     cf_coef=cf["cf_coef"], cf_power=cf["cf_power"], cf_flag=cf["cf_flag"], cf_mu=cf["cf_mu"], cf_status=cf["cf_status"], drive_cf_power=cf["drive_cf_power"],
                     cn_coef=cf["cn_coef"], cn_power=cf["cn_power"], cn_flag=cf["cn_flag"], cn_mu=cf["cn_mu"], cn_status=cf["cn_status"], cn_mean=cnm, mean_drive=md,
                     bandpow=sp["bandpow"], xpow=sp["xpow"], env_bandpow=sp["env_bandpow"], env_coef=sp["env_coef"], env_power=sp["env_power"], env_mean=sp["env_mean"],
                     sender_delivered_min=deliv_min, sender_delivered_min_window=deliv_min_win, fast_bandpow=fsp["bandpow"], fast_fullpow=fsp["fullpow"], fast_segvar=fsp["segvar"], fast_nseg=fsp["nseg"].astype(float),
                     y_quant_max=sc.qmax.copy(), c_samples_idx=run["c_samples_idx"].astype(float), c_samples=run["c_samples"], dmin_onset=run["dmin_onset"], dmin_retained=run["dmin_retained"],
                     stage_min_onset=run["stage_min_onset"], stage_min_retained=run["stage_min_retained"], stage_neg_onset=run["stage_neg_onset"].astype(float), stage_neg_retained=run["stage_neg_retained"].astype(float),
                     bold_component_coef=Fcomp, tgt_spec=tsp, ridge_f=rdg["f_peak"], ridge_p=rdg["p_peak"], ridge_fwhm=rdg["fwhm"], ridge_band=rdg["p_band"],
                     field_u_mv=np.array([cfg["U"][TARGET]]), target_b=np.array([np.nan if cfg["b_t"] is None else cfg["b_t"]]))
        if noisy:
            extra["fx_final"] = run["fx_final"]
        for k, v in car.items():
            extra[k] = v.astype(float) if v.dtype == bool else v
        encode_unavailable(extra)
        overlap = set(extra).intersection(arrays)
        if overlap:
            raise RuntimeError(f"extra diagnostics overwrite existing archive fields: {sorted(overlap)}")
        for kk, vv in extra.items():
            arrays[kk] = vv; expected[kk] = {"shape": list(vv.shape), "dtype": str(vv.dtype)}
        ident = dict(case=cid, release=c["release"], block=c.get("block", f"fit_{BLOCK}"), x0_sha=c["x0_sha"], chart_sha=c.get("chart_sha"), setting=None, variant=c.get("variant"), W_sha=c.get("W_sha"))
        neg = dict(total=int(run["nnegtot"].sum()), onset_phase=int(run["nneg_onset"].sum()), retained=int(run["nneg_retained"].sum()), per_window=run["nnegdeliv"].sum(1).tolist(),
                   stage_onset=int(run["stage_neg_onset"].sum()), stage_retained=int(run["stage_neg_retained"].sum()))
        meta = dict(case=c, pins=p0, threads=threads, raw_sources=srcs, scratch_provenance=sc.provenance, carrier_reasons=res["carrier_reason_text"], bold_reasons=res["bold_reason"], mu_eff=res["mu_eff"],
                    native_reference=ref_info, common_normalization=dict(source=("self (own normalization; witness)" if self_ref else c["native_reference"]["archive"]), witness=cnw),
                    negative_delivered_rate_samples=neg, c_witness=cw, bypass_witness=byp, component_bold_closure=clos, carrier=car_prov,
                    observation=("X = 270 r_f + p + C_f + xi_f" if noisy else "X = 270 r_f + p + C_f") + "; r_f the 5-Hz filtered polarized sender rate, C_f the filtered delivered incoming signal; no direct field term",
                    fields=dict(mean_drive="(window + normalization interval, node): mean of X", cn_mean="(window, node): mean of the fixed-native BOLD linear_exact(X / cn_mu - 1)",
                                cn_coef="production BOLD coefficients under the matched native normalization (cn_mu)", bold_component_coef="local, incoming (and noise) BOLD components under the record's own normalization; closure in meta",
                                car_="carrier_stats of the 40.8-Hz rate demodulate per guarded window (car_f primary, car_f_slope independent, car_low, car_rel); inc_ the same for the incoming demodulate; blk_ per sub-block; car_plv_t PLV with the target; car_slips phase increments above pi/2",
                                beat_="r1_q2natc.beat_stats over the guarded windows", ridge_="Welch gamma ridge of the raw rate per guarded window (20-s segments)",
                                tgt_spec="(window, [raw rate, delivered deviation], TSPEC_BANDS) target band powers", stage_="RK4-stage minima and negative counts of the delivered rate m + y",
                                onset_u="field at every segment end (post-step)", env_="modal projection of the unpolarized chart: labeled diagnostic, not a physical amplitude under a voltage shift",
                                target_b="pinned native target mean b_t (thp only)", unavailable=ENCODE_RULE, encoded=list(ENCODED)),
                    tspec_bands=[list(b) for b in TSPEC_BANDS], time_convention=c["onset"]["time_convention"])
        emeta = dict(case=c, pins=p0); st = dict(alloc=0); base, rec = s3.save_record(out_dir, cid, arrays, expected, ident, meta, emeta, srcs, st)
        scratch_bytes = sc.bytes(); rss_peak["export"] = rs.rss_bytes(); rss_now["export"] = current_rss_gb()
        wit = dict(archive_identity=True, component_closure=bool(clos["pass"]), fixed_normalization=bool(cnw["pass_"]), bypass=bool(byp["pass_"]), delivery=bool(cw["within_bound"]))
        if all(wit.values()):
            rs.retire(base, ident, expected, emeta, scratch_root=rc.SCRATCH); retention = dict(retired=True)
        else:
            retention = dict(retired=False, failed=[k for k, v in wit.items() if not v], scratch_kept=sorted(p_ for p_ in sc.paths.values() if os.path.exists(p_)))
        out = dict(status=("ok" if all(wit.values()) else "witness_failed"), id=cid, arm=arm, branch=c["branch"], witnesses=wit, retention=retention, timings_s=tim, wall_s=time.time() - t_all,
                   archive_bytes=st["alloc"], scratch_bytes=scratch_bytes, peak_rss_bytes=rs.rss_bytes(), rss_after_phase_bytes=rss_peak, rss_now_gb=rss_now, n_steps=run["n_steps"], npz_sha256=rec["npz_sha256"],
                   c_witness=cw, bypass_witness=byp, fixed_normalization=cnw, component_bold_closure=clos, native_reference=ref_info, negative_delivered_rate_samples=neg,
                   delivered_min=dict(min=float(deliv_min.min()), target=float(deliv_min[TARGET]), n_negative_nodes=int(np.sum(deliv_min < 0))), onset_delivered_min=float(run["dmin_onset"].min()),
                   stage_delivered_min=dict(onset=float(run["stage_min_onset"].min()), retained=float(run["stage_min_retained"].min())), bold_unassessed_nodes=int(np.sum(arrays["bold_status"] == 2)),
                   physical_ok_nodes=int(np.sum(arrays["physical_ok"])), threads=threads, raw_sources=[dict(path=os.path.basename(s_["path"]), bytes=s_["bytes"], sha256=s_["sha256"]) for s_ in srcs])
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(),
                   scratch_kept=[pth for pth in getattr(sc, "paths", {}).values() if os.path.exists(pth)] if sc is not None else [])
    with open(res_path, "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    print(json.dumps({k: v for k, v in out.items() if k not in ("traceback", "raw_sources")}, default=str)[:4000])
    return out


# ------------------------------------------------------------------ pilot worker (neural only) -------------------------------------------
def pilot_record(case_path, out_dir):
    """Neural-only coupled calibration record: kernel, bypass and delivery witnesses, carrier diagnostics with the full demodulates kept
    locally, Welch gamma ridge per window and sub-block, rate mean/RMS, fast band powers, physical counters; no BOLD or FC."""
    threads = rs.enforce_threads(); c = json.load(open(case_path)); cid = c["id"]; pdir = os.path.join(out_dir, "pilot"); os.makedirs(os.path.join(pdir, "demod"), exist_ok=True)
    t_all = time.time(); sc = None; tim = {}; rss_now = {}
    try:
        S = s3.setup(); N = S["net"]["N"]; W = np.asarray(S["net"]["W"], float)
        if s3.sha_arr(S["net"]["W"]) != c["W_sha"]:
            raise RuntimeError("worker network matrix differs from the case")
        Bs = branch_setup(S, c); S = Bs["S"]; cfg = intervention(c, Bs["m"], N); G = Bs["G"]
        sc = fq.FastScratch(PILOT_SCRATCH, cid, N, c["dt"], c["T"])
        t0 = time.time(); run = run_record_tdcs(S, c, Bs["x0"], Bs["p"], G, Bs["m"], Bs["modal"], sc, cfg, sig=Bs["sig"], gen=Bs["gen"]); sc.flush(); tim["integration"] = time.time() - t0; rss_now["integration"] = current_rss_gb()
        t0 = time.time(); byp = bypass_witness(sc, Bs["m"], cfg); cw = fq.c_witness(sc, run, G, W); car, full, prov = carrier_diag(sc, c, G, W, keep_all=True); tim["carrier"] = time.time() - t0
        t0 = time.time(); dwin = c["carrier"]["diag_windows_abs"]; blocks = [b for bw in c["carrier"]["blocks_abs"] for b in bw]
        rw = ridge_stats(sc, c, dwin, RIDGE_SEG_S[0]); rb = ridge_stats(sc, c, blocks, RIDGE_SEG_S[1]); rm, rr = rate_stats(sc, c, dwin); bm, brr = rate_stats(sc, c, blocks)
        fsp = qn.beat_spectra(sc, c, G, W, fq.fast_signals(sc, G, W)); tsp = target_spectra(sc, c); tim["spectra"] = time.time() - t0; rss_now["spectra"] = current_rss_gb()
        acc = run["acc"]; nb = len(c["carrier"]["blocks_abs"][0]); dp = os.path.join(pdir, "demod", cid + ".npz")
        np.savez(dp, **full); dsha = rc.sha(dp)
        arrays = dict(car, ridge_w_f=rw["f_peak"], ridge_w_p=rw["p_peak"], ridge_w_fwhm=rw["fwhm"], ridge_w_band=rw["p_band"], ridge_b_f=rb["f_peak"].reshape(len(dwin), nb, N), ridge_b_p=rb["p_peak"].reshape(len(dwin), nb, N),
                      ridge_b_fwhm=rb["fwhm"].reshape(len(dwin), nb, N), ridge_b_band=rb["p_band"].reshape(len(dwin), nb, N), rate_mean=rm, rate_rms=rr, blk_rate_mean=bm.reshape(len(dwin), nb, N), blk_rate_rms=brr.reshape(len(dwin), nb, N),
                      fast_bandpow=fsp["bandpow"], fast_fullpow=fsp["fullpow"], tgt_spec=tsp, rmin=acc["rmin"], rmax=acc["rmax"], pvmin=acc["pvmin"], pvmax=acc["pvmax"], nneg=acc["nneg"].astype(float), nhigh=acc["nhigh"].astype(float),
                      nnegtot=run["nnegtot"].astype(float), dmin_onset=run["dmin_onset"], dmin_retained=run["dmin_retained"], stage_min_onset=run["stage_min_onset"], stage_min_retained=run["stage_min_retained"],
                      stage_neg_onset=run["stage_neg_onset"].astype(float), stage_neg_retained=run["stage_neg_retained"].astype(float), onset_t=np.array(run["diag"]["t_end"]), onset_u=np.array(run["diag"]["u_end"]),
                      onset_a=np.array(run["diag"]["a_end"]), onset_rate_mean=np.array(run["diag"]["rate_mean"]), final=run["final"])
        arrays = {k: (v.astype(float) if isinstance(v, np.ndarray) and v.dtype == bool else v) for k, v in arrays.items()}
        ap = os.path.join(pdir, cid + ".npz"); np.savez(ap, **arrays); asha = rc.sha(ap)
        with np.load(ap) as z_:
            reread = all(np.array_equal(z_[k], arrays[k], equal_nan=True) for k in arrays)
        srcs = sc.sources(); kept = []
        if reread and byp["pass_"] and cw["within_bound"]:
            for p_ in sc.paths.values():
                os.remove(p_)
        else:
            kept = sorted(sc.paths.values())
        out = dict(status=("ok" if reread and byp["pass_"] and cw["within_bound"] else "witness_failed"), id=cid, branch=c["branch"], arm=c["filter"]["arm"], u_mv=c["field"]["u_mv"], archive=os.path.relpath(ap, rc.ROOT), archive_sha256=asha,
                   demod_local=os.path.relpath(dp, rc.ROOT), demod_sha256=dsha, demod_provenance=prov, bypass_witness=byp, c_witness=cw, timings_s=tim, rss_now_gb=rss_now, peak_rss_bytes=rs.rss_bytes(), wall_s=time.time() - t_all,
                   scratch_sources=[dict(path=os.path.basename(s_["path"]), bytes=s_["bytes"], sha256=s_["sha256"]) for s_ in srcs], scratch_kept=kept, threads=threads,
                   negative_delivered=int(run["nnegtot"].sum()), stage_negative=int(run["stage_neg_onset"].sum() + run["stage_neg_retained"].sum()), field_end_mv=float(run["diag"]["u_end"][-1]))
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(),
                   scratch_kept=[pth for pth in getattr(sc, "paths", {}).values() if os.path.exists(pth)] if sc is not None else [])
    json.dump(out, open(os.path.join(pdir, cid + ".json"), "w"), indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    print(json.dumps({k: v for k, v in out.items() if k not in ("traceback", "demod_provenance", "scratch_sources")}, default=str)[:3000])
    return out


# ------------------------------------------------------------------ executable checks ---------------------------------------------------
def stage_once(XS, QS, par, G, m, csr, U, tgt, hp, bo_t, al, k=rc.K):
    N, n = XS.shape; o = dict(a=np.empty(N), u=np.empty(N), uf=np.empty(N), y=np.empty(N), v=np.empty(N), dQ=np.zeros((1, QS.shape[1])), KX=np.empty((N, n)), smin=np.full(N, np.inf), sneg=np.zeros(N, np.int64))
    _stage_t(np.ascontiguousarray(XS, float), np.ascontiguousarray(QS, float), np.asarray(par, float), 1.0 / k, float(G), rc.PORT, rc.B_GAIN, np.broadcast_to(np.asarray(m, float), (N,)).copy(), csr[0], csr[1], csr[2],
             np.asarray(U, float), int(tgt), bool(hp), float(fq.WC), float(bo_t), o["a"], o["u"], o["uf"], o["y"], o["v"], o["dQ"], o["KX"], np.empty(n), float(al), o["smin"], o["sneg"])
    return o


def stage_prod(XS, par, G, m, csr, k=rc.K):
    """The production r1_q2fast._stage_f, native (kind 0)."""
    N, n = XS.shape; o = dict(a=np.empty(N), u=np.empty(N), yf=np.empty(N), y=np.empty(N), v=np.empty(N), KX=np.empty((N, n)))
    fq._stage_f(np.ascontiguousarray(XS, float), np.zeros((N, 0)), np.asarray(par, float), 1.0 / k, float(G), rc.PORT, rc.B_GAIN, np.broadcast_to(np.asarray(m, float), (N,)).copy(), csr[0], csr[1], csr[2],
                0, float(fq.WC), np.zeros(N), o["a"], o["u"], o["yf"], o["y"], o["v"], np.zeros((N, 0)), o["KX"], np.empty(n), 0.0)
    return o


def _cmp_runs(a, b, mem=("r", "zp", "raw", "c", "y"), acc=("usum", "usq", "umin", "umax", "rmin", "rmax", "pvmin", "pvmax", "nneg", "nhigh", "nnegdeliv", "nnegtot"), extra=()):
    r = {k: bool(np.array_equal(a[k], b[k])) for k in ("final", "filter_final", "fc_final", "c_last") + tuple(extra)}
    r.update({f"mem_{k}": bool(np.array_equal(a["mem"][k], b["mem"][k])) for k in mem}); r.update({f"acc_{k}": bool(np.array_equal(a["acc"][k], b["acc"][k])) for k in acc})
    r["pass"] = all(r.values()); return r


def kernel_diff():
    """Unified diffs of each adapted function against its frozen source, with the source file hashes."""
    pairs = [(qm.native_chunk_noisyf, chunk_tdcs, "r1_q2noisyf.py"), (fq._stage_f, _stage_t, "r1_q2fast.py"), (sn.rhs1, _rhs1_field, "sampler_nb.py"), (fq._fast_filter, _tgt_hp, "r1_q2fast.py"),
             (qm.run_native_noisyf, run_tdcs, "r1_q2noisyf.py"), (qm.run_record_noisyf, run_record_tdcs, "r1_q2noisyf.py"), (fq._filter_sine_fast, _tgt_filter_sine, "r1_q2fast.py")]
    lines = ["# Adapted kernel functions against their frozen sources", "", "Generated by `r1_tdcs.py check`. Frozen files are imported, never edited.", ""]
    rows = []
    for src, new, fn in pairs:
        sf = src.py_func if hasattr(src, "py_func") else src; nf_ = new.py_func if hasattr(new, "py_func") else new
        s_ = inspect.getsource(sf).splitlines(); n_ = inspect.getsource(nf_).splitlines()
        d = list(difflib.unified_diff(s_, n_, fromfile=f"{fn}:{sf.__name__}", tofile=f"r1_tdcs.py:{nf_.__name__}", lineterm="", n=1))
        rows.append(dict(source=f"manuscript/code/ping/{fn}:{sf.__name__}", source_sha256=rc.sha(os.path.join(HERE, fn)), adapted=f"r1_tdcs.py:{nf_.__name__}", diff_lines=len(d)))
        lines += [f"## {fn}:{sf.__name__} -> r1_tdcs.py:{nf_.__name__}", "", f"Source SHA-256 `{rows[-1]['source_sha256']}`.", "", "```diff"] + d + ["```", ""]
    os.makedirs(OUT, exist_ok=True); open(os.path.join(OUT, "kernel_diff.md"), "w").write("\n".join(lines) + "\n")
    return rows


def checks_main():
    S = s3.setup(); N = S["net"]["N"]; W = np.asarray(S["net"]["W"], float); csr = S["net"]["csr"]; out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, spec_notes=SPEC_NOTES, checks={})
    dt = s3b.DT; T = 1.0; wins = ((0.25, 0.75),); ck = rc.steps(0.5, dt); K_ = rc.K; t = TARGET
    # 0. references, pinned means, labels
    refs = {(br, r): reference(br, r) for br, r in realizations()}; means = production_means()
    comp = {}
    for r in (1402, 1401):
        cb = np.load(os.path.join(rc.NOTES, "2026-10-22_klaus_comp", "inputs", f"b_ic{r}.npy")); comp[str(r)] = dict(comp_b_t=float(cb[t]), tdcs_b_t=means[("plus", r)]["b_t"], equal=bool(cb[t] == means[("plus", r)]["b_t"]))
    out["checks"]["references"] = dict(archives={f"{br}{r}": dict(id=v["id"], npz_sha256=v["npz_sha256"]) for (br, r), v in refs.items()}, means={f"{br}{r}": v for (br, r), v in means.items()},
                                       comp_b_crosscheck=comp, label=S["net"]["labels"][t], pass_=bool(S["net"]["labels"][t] == TARGET_LABEL and len(refs) == 4))
    setups = {}
    for br, r in (("plus", 1402), ("minus", 4201)):
        setups[br] = branch_setup(S, dict(refs[(br, r)]["case"], branch=br)); setups[br]["case"] = refs[(br, r)]["case"]
    def cfg_(arm, bo=0.0):
        U = np.zeros(N); U[t] = ARMS[arm]["u_mv"]; return dict(U=U, tgt=t, hp=ARMS[arm]["hp"], bo_t=bo)
    # 1. native bitwise against the accepted kernels
    P = setups["plus"]; M = setups["minus"]
    nat_p = run_tdcs(P["x0"], q_init_t(P["x0"], P["m"], cfg_("native")), P["p"], P["G"], P["m"], dt, T, csr, cfg_("native"), P["modal"], 0.0, 400.0, 600.0, windows=wins, chunk=ck)
    pb = qn.run_native_beat(P["x0"], qn.q_init_beat(P["x0"], P["m"], "native"), P["p"], P["G"], P["m"], dt, T, csr, "native", P["modal"], 0.0, 400.0, 600.0, windows=wins, chunk=ck)
    pf = fq.run_native_fast(P["x0"], fq.q_init_fast(P["x0"], P["m"], "native"), P["p"], P["G"], P["m"], dt, T, csr, "native", P["modal"], 0.0, 400.0, 600.0, windows=wins, chunk=ck)
    r_beat = _cmp_runs(nat_p, pb, extra=()); r_beat["acc_dmin"] = bool(np.array_equal(nat_p["acc"]["dmin"], pb["acc"]["dmin"])); r_beat["pass"] = all(v for k, v in r_beat.items() if k != "pass")
    r_fast = _cmp_runs(nat_p, pf)
    nat_m = run_tdcs(M["x0"], q_init_t(M["x0"], M["m"], cfg_("native")), M["p"], M["G"], M["m"], dt, T, csr, cfg_("native"), M["modal"], 0.0, 400.0, 600.0, sig=M["sig"], gen=rc.noise_stream(4201, N), windows=wins, chunk=ck)
    mn = qm.run_native_noisyf(M["x0"], fq.q_init_fast(M["x0"], M["m"], "native"), M["p"], M["G"], M["m"], dt, T, csr, "native", M["modal"], 0.0, 400.0, 600.0, M["sig"], rc.noise_stream(4201, N), windows=wins, chunk=ck)
    r_noisy = _cmp_runs(nat_m, mn, mem=("r", "zp", "raw", "c", "y", "x"), acc=("usum", "usq", "umin", "umax", "rmin", "rmax", "pvmin", "pvmax", "nneg", "nhigh", "nnegdeliv", "nnegtot", "dmin"), extra=("fx_final",))
    out["checks"]["native_bitwise_accepted_kernels"] = dict(plus_vs_r1_q2natc=r_beat, plus_vs_r1_q2fast=r_fast, minus_vs_r1_q2noisyf=r_noisy, pass_=bool(r_beat["pass"] and r_fast["pass"] and r_noisy["pass"]))
    # 2. shadow: every arm bitwise native before shadow_end (plus and minus), the target cascade integrating
    rows = {}
    for br, Bx, nat in (("plus", P, nat_p), ("minus", M, nat_m)):
        for arm in ("pol005", "pol010", "thp"):
            cf_ = cfg_(arm, 0.0123); o = run_tdcs(Bx["x0"], q_init_t(Bx["x0"], Bx["m"], cf_), Bx["p"], Bx["G"], Bx["m"], dt, T, csr, cf_, Bx["modal"], 0.0, 400.0, 600.0, sig=Bx["sig"],
                                                    gen=(rc.noise_stream(4201, N) if br == "minus" else None), windows=wins, chunk=ck)
            rr = _cmp_runs(o, nat, mem=("r", "zp", "raw", "c", "y", "x")); rr["field_zero"] = bool(o["u_last"] == 0.0); rr["acc_dmin"] = bool(np.array_equal(o["acc"]["dmin"], nat["acc"]["dmin"]))
            if arm == "thp":
                rr["cascade_evolved"] = bool(np.any(o["Q_final"] != q_init_t(Bx["x0"], Bx["m"], cf_)))
            rr["pass"] = all(v for k, v in rr.items() if k != "pass"); rows[f"{br}_{arm}"] = rr
    out["checks"]["shadow_bitwise_native"] = dict(rows, pass_=all(r_["pass"] for r_ in rows.values()))
    # 3. field witness at fixed states: stage times, ramp boundaries, full onset; independent sigmoid; no direct observation term
    Xf = nat_p["final"]; par = P["p"]; mv = np.broadcast_to(np.asarray(P["m"], float), (N,)); rows = []; Wt = W[:, t]
    syn = [(1, 0), (7, 3)]
    for tt in (399.99975, 400.0, 400.000125, 450.0, 500.0, 599.999875, 600.0, 1000.0):
        al = float(_ramp(tt, 400.0, 600.0))
        for u0 in (0.05, 0.10):
            U = np.zeros(N); U[t] = u0; fo = stage_once(Xf, np.zeros((1, 0)), par, P["G"], P["m"], csr, U, t, False, 0.0, al); po = stage_prod(Xf, par, P["G"], P["m"], csr)
            v_t = Xf[t, 0] + Xf[t, 2] + Xf[t, 4]; dr = nodes.sigmoid(v_t + al * u0, nodes.V0_P2) - nodes.sigmoid(v_t, nodes.V0_P2)
            exp_ = np.zeros((N, 10))
            for idx, s_ in syn:
                exp_[t, idx] += K_ * nodes.NMM1_a[s_] * nodes.NMM1_A[s_] * nodes.NMM1_C[s_] * dr
            exp_[:, rc.PORT] += K_ * rc.B_GAIN * P["G"] * Wt * dr
            d = fo["KX"] - po["KX"]; changed = np.zeros((N, 10), bool); changed[t, 1] = changed[t, 7] = True; changed[Wt != 0, rc.PORT] = True
            err = float(np.max(np.abs(d - exp_))); scale = float(max(np.max(np.abs(exp_)), 1e-300))
            rows.append(dict(t=tt, a=al, u_mv=u0, dr=float(dr), max_abs_err=err, rel_err=err / scale if scale > 1e-300 else None, unchanged_bitwise=bool(np.all(fo["KX"][~changed] == po["KX"][~changed])),
                             y_nontarget_bitwise=bool(np.array_equal(np.delete(fo["y"], t), np.delete(po["y"], t))), y_target_err=float(abs((fo["y"][t] - po["y"][t]) - dr)),
                             rate_target=bool(fo["a"][t] == sn._sig(v_t + al * u0, sn._V0P2)), field_value=bool(fo["uf"][t] == al * u0),
                             ok=bool((al == 0.0 and np.array_equal(fo["KX"], po["KX"])) or (al > 0 and err <= 1e-9 * scale + 1e-12 * np.max(np.abs(po["KX"])))) ))
            rows[-1]["ok"] = bool(rows[-1]["ok"] and rows[-1]["unchanged_bitwise"] and rows[-1]["y_nontarget_bitwise"] and rows[-1]["y_target_err"] <= 1e-15 + 1e-12 * abs(dr) and rows[-1]["rate_target"] and rows[-1]["field_value"])
    # post-step observation: the stored raw rate and the observation-filter input are the polarized rate; no other change at a fixed state
    U = np.zeros(N); U[t] = 0.1; ob = run_tdcs(Xf, np.zeros((1, 0)), par, P["G"], P["m"], dt, 0.001, csr, dict(U=U, tgt=t, hp=False, bo_t=0.0), P["modal"], 999.0, 400.0, 600.0)
    rr_ = np.empty(N); _rates(ob["final"], U, rr_); obs = dict(raw_last_is_polarized=bool(np.array_equal(ob["mem"]["raw"][:, -1], rr_)), init_rate_polarized=bool(ob["filter_init"][t] == sn._sig(Xf[t, 0] + Xf[t, 2] + Xf[t, 4] + 0.1, sn._V0P2)))
    out["checks"]["field_fixed_state_witness"] = dict(rows=rows, observation=obs, pass_=bool(all(r_["ok"] for r_ in rows) and all(obs.values())))
    # 4. target filter locality at fixed states (production SC and a nonsymmetric small matrix); cascade bitwise the production section
    rows = []; Qs = (nat_p["final"][t, 0] * 0 + np.array([[0.031, -0.012, 0.0047, 0.0221]]))
    for al in (0.0, 0.37, 1.0):
        for bo in (0.0, 0.0173):
            fo = stage_once(Xf, Qs, par, P["G"], P["m"], csr, np.zeros(N), t, True, bo, al); po = stage_prod(Xf, par, P["G"], P["m"], csr)
            dt_ = po["u"][t]; yexp = (1.0 - al) * dt_ + al * (dt_ - Qs[0, 3] + bo); dy = fo["y"][t] - po["y"][t]
            dv = fo["v"] - po["v"]; colerr = float(np.max(np.abs(dv - Wt * dy))); notport = np.ones((N, 10), bool); notport[:, rc.PORT] = False
            dq = np.array([fq.WC * (dt_ - Qs[0, 0]), fq.WC * (Qs[0, 0] - Qs[0, 1]), fq.WC * (Qs[0, 1] - Qs[0, 2]), fq.WC * (Qs[0, 2] - Qs[0, 3])])
            rows.append(dict(a=al, bo=bo, y_nontarget_bitwise=bool(np.array_equal(np.delete(fo["y"], t), np.delete(po["y"], t))), y_target_err=float(abs(fo["y"][t] - yexp)), coupling_column_err=colerr,
                             untouched_receivers_bitwise=bool(np.array_equal(fo["v"][Wt == 0], po["v"][Wt == 0])), local_rhs_bitwise=bool(np.array_equal(fo["KX"][notport], po["KX"][notport])),
                             dq_err=float(np.max(np.abs(fo["dQ"][0] - dq)))))
            rows[-1]["ok"] = bool(rows[-1]["y_nontarget_bitwise"] and rows[-1]["y_target_err"] < 1e-15 and colerr < 1e-15 and rows[-1]["untouched_receivers_bitwise"] and rows[-1]["local_rhs_bitwise"] and rows[-1]["dq_err"] < 1e-12)
    rng = np.random.default_rng(486); Ns = 5; Wsm = rng.uniform(0.1, 1.0, (Ns, Ns)) * (rng.uniform(size=(Ns, Ns)) < 0.8); np.fill_diagonal(Wsm, 0.0); Wsm[1, 2] = 0.0; Wsm[2, 1] = 0.7; csr_s = rc.csr(Wsm); ts_ = 2
    Xs = Xf[[3, 10, 25, 40, 70]]; ps_ = par[[3, 10, 25, 40, 70]]; ms_ = mv[[3, 10, 25, 40, 70]]
    base = stage_once(Xs, np.zeros((1, 0)), ps_, P["G"], ms_, csr_s, np.zeros(Ns), ts_, False, 0.0, 1.0)
    hpS = stage_once(Xs, Qs, ps_, P["G"], ms_, csr_s, np.zeros(Ns), ts_, True, 0.0173, 1.0); dyS = hpS["y"][ts_] - base["y"][ts_]; dCS = P["G"] * (hpS["v"] - base["v"])
    Uf = np.zeros(Ns); Uf[ts_] = 0.1; flS = stage_once(Xs, np.zeros((1, 0)), ps_, P["G"], ms_, csr_s, Uf, ts_, False, 0.0, 1.0); drS = flS["y"][ts_] - base["y"][ts_]; dCF = P["G"] * (flS["v"] - base["v"])
    small = dict(W=Wsm.tolist(), target=ts_, hp_column_err=float(np.max(np.abs(dCS - P["G"] * Wsm[:, ts_] * dyS))), hp_row_would_err=float(np.max(np.abs(dCS - P["G"] * Wsm[ts_, :] * dyS))),
                 field_column_err=float(np.max(np.abs(dCF - P["G"] * Wsm[:, ts_] * drS))), field_row_would_err=float(np.max(np.abs(dCF - P["G"] * Wsm[ts_, :] * drS))),
                 nontarget_y_bitwise=bool(np.array_equal(np.delete(hpS["y"], ts_), np.delete(base["y"], ts_)) and np.array_equal(np.delete(flS["y"], ts_), np.delete(base["y"], ts_))))
    small["pass"] = bool(small["hp_column_err"] < 1e-12 and small["field_column_err"] < 1e-12 and small["hp_row_would_err"] > 1e-6 and small["field_row_would_err"] > 1e-6 and small["nontarget_y_bitwise"])
    yf1 = np.empty(1); dq1 = np.empty((1, 4)); dq2 = np.empty((1, 4)); bitw = []
    for dd in (-0.3, 0.0, 0.1234, 0.47):
        fq._fast_filter(np.array([dd]), Qs, 3, fq.WC, np.array([0.0173]), yf1, dq1); yt = _tgt_hp(dd, Qs, fq.WC, 0.0173, dq2); bitw.append(bool(yt == yf1[0] and np.array_equal(dq1, dq2)))
    out["checks"]["target_filter_locality"] = dict(rows=rows, small_nonsymmetric=small, cascade_bitwise_r1_q2fast_kind3=bitw, pass_=bool(all(r_["ok"] for r_ in rows) and small["pass"] and all(bitw)))
    # 4b. Kaiti's independent dense reference (notes/2026-11-27_kaiti_tdcs_plan/field_reference.py, NumPy and nodes.py only): small
    # nonsymmetric W with prescribed noise, and the production SC, for field and target-HP states at several onset weights
    sys.path.insert(0, os.path.join(rc.NOTES, "2026-11-27_kaiti_tdcs_plan")); import field_reference as fr
    orows = []; xi_s = np.random.default_rng(27).normal(size=Ns) * 3.0
    for lab, Xo, po_, mo_, Wo, csro, to_, xo in (("small_nonsymmetric", Xs, ps_, ms_, Wsm, csr_s, ts_, xi_s), ("production_sc", Xf, par, mv, W, csr, t, np.zeros(N))):
        No = Xo.shape[0]
        for al in (0.0, 0.43, 1.0):
            for kind_ in ("field", "hp"):
                hp_ = kind_ == "hp"; Uo = np.zeros(No)
                if not hp_:
                    Uo[to_] = 0.1
                bo = 0.0173; mine = stage_once(Xo, (Qs if hp_ else np.zeros((1, 0))), po_ + xo, P["G"], mo_, csro, Uo, to_, hp_, bo, al)
                ref = fr.reference_field(Xo, po_, Wo, P["G"], mo_, target=to_, acceleration=rc.K, field_mv=(0.0 if hp_ else al * 0.1), highpass=hp_, onset=al, q_target=(Qs[0] if hp_ else None),
                                         baseline_rate=(bo + mo_[to_] if hp_ else None), pole_rad_s=float(fq.WC), noise_rate=xo)
                e_rhs = float(np.max(np.abs(mine["KX"] - ref["rhs"])) / np.max(np.abs(ref["rhs"]))); e_y = float(np.max(np.abs(mine["y"] - ref["delivered"])))
                e_q = float(np.max(np.abs(mine["dQ"][0] - ref["qdot"]))) if hp_ else 0.0; e_r = float(np.max(np.abs(mine["a"] - ref["rate"])))
                orows.append(dict(matrix=lab, kind=kind_, a=al, rhs_rel=e_rhs, delivered_abs=e_y, qdot_abs=e_q, rate_abs=e_r, ok=bool(e_rhs < 1e-12 and e_y < 1e-14 and e_q < 1e-9 and e_r < 1e-14)))
    out["checks"]["independent_reference"] = dict(source="notes/2026-11-27_kaiti_tdcs_plan/field_reference.py", source_sha256=rc.sha(os.path.join(rc.NOTES, "2026-11-27_kaiti_tdcs_plan", "field_reference.py")),
                                                  rows=orows, pass_=bool(all(r_["ok"] for r_ in orows)))
    # 5. executable H response, crossover enhancement, DC preservation at b_t, clamp for c != b_t, midpoint onset
    rows = []; ff = np.logspace(-2.5, 2.5, 4001); Ha = np.abs(1.0 - fq.transfer(ff, "lfast")) ** 2
    for f in (0.01, 0.02, 0.05, 0.1, 1.0, 2.0, 5.0, 10.0, 20.0, 25.0, 40.8, 60.0):
        yv = _tgt_filter_sine(1.0, f, 0.0, 5.0 + max(3.0 / f, 1.0), dt, 4, fq.WC, 0.0); tv = dt * np.arange(1, yv.size + 1); sel = tv > 5.0
        Hc = complex(1.0 - fq.transfer(f, "lfast")); rows.append(dict(f_hz=f, abs_err=abs(q2.fit_sine(yv[sel], tv[sel], f) - Hc), power=abs(Hc) ** 2))
    ys_prod = fq._filter_sine_fast(1.0, 7.0, 0.2, 2.0, dt, 3, 4, fq.WC, 0.01); ys_new = _tgt_filter_sine(1.0, 7.0, 0.2, 2.0, dt, 4, fq.WC, 0.01)
    m_t = float(mv[t]); b_t = means[("plus", 1402)]["b_t"]; bo_t = b_t - m_t
    dc = dict(preserve=float(m_t + _tgt_filter_const(b_t - m_t, b_t - m_t - 0.1, 3.0, dt, fq.WC, bo_t, 1.0)), clamp=float(m_t + _tgt_filter_const(b_t + 0.05 - m_t, b_t - m_t + 0.2, 3.0, dt, fq.WC, bo_t, 1.0)),
              midpoint=float(m_t + _tgt_filter_const(b_t + 0.05 - m_t, b_t - m_t, 3.0, dt, fq.WC, bo_t, 0.5)), b_t=b_t, c_clamp=b_t + 0.05)
    dc.update(preserve_err=abs(dc["preserve"] - b_t), clamp_to_b_err=abs(dc["clamp"] - b_t), clamp_moved=abs(dc["clamp"] - (b_t + 0.05)), midpoint_err=abs(dc["midpoint"] - (0.5 * (b_t + 0.05) + 0.5 * b_t)))
    out["checks"]["target_filter_response"] = dict(rows=rows, max_abs_err=max(r_["abs_err"] for r_ in rows), crossover_max_power=float(Ha.max()), crossover_peak_hz=float(ff[np.argmax(Ha)]),
                                                   iso_power=dict((str(r_["f_hz"]), r_["power"]) for r_ in rows if r_["f_hz"] <= 0.1), sine_bitwise_r1_q2fast=bool(np.array_equal(ys_prod, ys_new)), dc=dc,
                                                   pass_=bool(max(r_["abs_err"] for r_ in rows) < 1e-6 and np.array_equal(ys_prod, ys_new) and dc["preserve_err"] < 1e-12 and dc["clamp_to_b_err"] < 1e-12 and dc["clamp_moved"] > 0.04 and dc["midpoint_err"] < 1e-12))
    # 6. noise path across arms, segmentation and generator progression, delivery at the final state, negative-delivery counters
    rows = {}; ox = {}
    for arm in ("native", "pol010", "thp"):
        cf_ = cfg_(arm, 0.0123); ox[arm] = run_tdcs(M["x0"], q_init_t(M["x0"], M["m"], cf_), M["p"], M["G"], M["m"], dt, T, csr, cf_, M["modal"], 1000.0, 400.0, 600.0, sig=M["sig"], gen=rc.noise_stream(4201, N), windows=wins, chunk=ck)
    rows["noise_obs_identical_across_arms"] = bool(np.array_equal(ox["native"]["mem"]["x"], ox["pol010"]["mem"]["x"]) and np.array_equal(ox["native"]["mem"]["x"], ox["thp"]["mem"]["x"]) and np.array_equal(ox["native"]["fx_final"], ox["thp"]["fx_final"]))
    rows["arms_differ_after_onset"] = bool(not np.array_equal(ox["native"]["final"], ox["pol010"]["final"]) and not np.array_equal(ox["native"]["final"], ox["thp"]["final"]))
    seg = {}
    for br, Bx in (("minus", M), ("plus", P)):
        for arm in ("pol010", "thp"):
            cf_ = cfg_(arm, 0.0123); Qi = q_init_t(Bx["x0"], Bx["m"], cf_); g1 = rc.noise_stream(4201, N) if br == "minus" else None; g2 = rc.noise_stream(4201, N) if br == "minus" else None; ck2 = rc.steps(0.25, dt)
            a1 = run_tdcs(Bx["x0"], Qi, Bx["p"], Bx["G"], Bx["m"], dt, 1.0, csr, cf_, Bx["modal"], 450.0, 400.0, 600.0, sig=Bx["sig"], gen=g1, chunk=ck2)
            s1 = run_tdcs(Bx["x0"], Qi, Bx["p"], Bx["G"], Bx["m"], dt, 0.5, csr, cf_, Bx["modal"], 450.0, 400.0, 600.0, sig=Bx["sig"], gen=g2, chunk=ck2)
            s2 = run_tdcs(s1["final"], s1["Q_final"], Bx["p"], Bx["G"], Bx["m"], dt, 0.5, csr, cf_, Bx["modal"], 450.5, 400.0, 600.0, sig=Bx["sig"], gen=g2, fx_state=s1["fx_final"], fst=s1["filter_final"], fc=s1["fc_final"], chunk=ck2)
            e = dict(final=bool(np.array_equal(a1["final"], s2["final"])), Q=bool(np.array_equal(a1["Q_final"], s2["Q_final"])), fst=bool(np.array_equal(a1["filter_final"], s2["filter_final"])), fc=bool(np.array_equal(a1["fc_final"], s2["fc_final"])),
                     fx=bool(np.array_equal(a1["fx_final"], s2["fx_final"])), **{f"mem_{k}": bool(np.array_equal(a1["mem"][k], np.concatenate([s1["mem"][k], s2["mem"][k]], 1))) for k in ("r", "zp", "raw", "c", "y", "x")})
            if g1 is not None:
                e["generator_state"] = bool(g1.bit_generator.state == g2.bit_generator.state)
            e["pass"] = all(e.values()); seg[f"{br}_{arm}"] = e
    rows["segmentation_mid_ramp"] = seg
    cf_ = cfg_("thp", 0.0123); o = ox["thp"]; rr_ = np.empty(N); _rates(o["final"], np.zeros(N), rr_); uu = rr_ - np.broadcast_to(np.asarray(M["m"], float), (N,)); yy = uu.copy(); yy[t] = uu[t] - o["Q_final"][0, 3] + 0.0123
    rows["delivery_final_state"] = dict(c_rel=float(np.max(np.abs(M["G"] * (W @ yy) - o["c_last"])) / np.max(np.abs(o["c_last"]))), y_last_equal=bool(np.array_equal(o["mem"]["y"][:, -1], yy)),
                                        dmin_matches_y=bool(np.array_equal(o["acc"]["dmin"], (np.broadcast_to(np.asarray(M["m"], float), (N,))[:, None] + o["mem"]["y"]).min(1))))
    cneg = dict(U=np.zeros(N), tgt=t, hp=True, bo_t=-1.0); on_ = run_tdcs(M["x0"], q_init_t(M["x0"], M["m"], cneg), M["p"], M["G"], M["m"], dt, 0.5, csr, cneg, M["modal"], 1000.0, 400.0, 600.0, sig=M["sig"], gen=rc.noise_stream(4201, N), chunk=ck)
    rows["negative_delivery_counted"] = dict(post_step_target=int(on_["acc"]["nnegtot"][t]), stage_target=int(on_["acc"]["sneg"][t]), others=int(np.delete(on_["acc"]["nnegtot"], t).sum() + np.delete(on_["acc"]["sneg"], t).sum()),
                                             dmin_target=float(on_["acc"]["dmin"][t]), negative_values_kept=bool(np.any(on_["mem"]["y"][t] + float(np.broadcast_to(np.asarray(M["m"], float), (N,))[t]) < 0)))
    ng = rows["negative_delivery_counted"]; dl = rows["delivery_final_state"]
    out["checks"]["noise_segmentation_delivery"] = dict(rows, pass_=bool(rows["noise_obs_identical_across_arms"] and rows["arms_differ_after_onset"] and all(e["pass"] for e in seg.values()) and dl["c_rel"] < 1e-12 and dl["y_last_equal"] and dl["dmin_matches_y"]
                                                              and ng["post_step_target"] > 0 and ng["stage_target"] > 0 and ng["others"] == 0 and ng["dmin_target"] < 0 and ng["negative_values_kept"]))
    # 7. cases: production queue rebuilds from the accepted cases, declared keys only, unique and unused identifiers, no combined arm
    cases = tdcs_cases(); probs = {c["id"]: case_problems(c, refs[(c["branch"], c["ic"] if c["branch"] == "plus" else c["seed"])]["case"]) for c in cases}
    ids = [c["id"] for c in cases]; used = []; own = tuple(os.path.abspath(p_) for p_ in (OUT, FIX_DIR, FIX_SCRATCH, PILOT_SCRATCH, SCRATCH))   # this block's own folders and preserved fixture attempts
    for root in (rc.NOTES, rc.SCRATCH):
        for dp, dn, fn in os.walk(root):
            if os.path.abspath(dp).startswith(own):
                continue
            used += [os.path.relpath(os.path.join(dp, f), rc.ROOT) for f in fn if any(i in f for i in ids)]
    combo = [c["id"] for c in cases if c["field"]["u_mv"] != 0 and c["filter"]["hp"]]
    out["checks"]["cases"] = dict(ids=ids, n=len(cases), problems=probs, unique=len(set(ids)) == len(ids), unused_elsewhere=used, combined_arms=combo,
                                  pass_=bool(len(cases) == 12 and all(not v for v in probs.values()) and len(set(ids)) == 12 and not used and not combo and sum(c["filter"]["hp"] for c in cases) == 4))
    out["kernel_diff"] = kernel_diff(); out["pins"] = pins(); out["spec_pins"] = spec_pins(); out["driver_sha256"] = rc.sha(os.path.abspath(__file__)); out["free_gb"] = s3b.free_gb(); out["other_workers"] = other_workers()
    out["pass_all"] = bool(all(v.get("pass_", v.get("pass", False)) for v in out["checks"].values()))
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(os.path.join(OUT, "checks.json"), "w"), indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    print(json.dumps({k: v.get("pass_", v.get("pass")) for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"])
    return out


# ------------------------------------------------------------------ fixture -------------------------------------------------------------
def prod_fixture_case(br, r, S):
    if br == "plus":
        cs = qn.beat_cases(S, FIX_SCHED["shadow_end"], FIX_SCHED["ramp_end"], FIX_SCHED["t_total"], FIX_SCHED["retain"], FIX_SCHED["win_abs"], FIX_SCHED["norm_abs"], ics=(r,))[0]
        return [c for c in cs if c["filter"]["arm"] == "native"][0]
    import r1_noise_ens as ne
    return ne.ping_cases(FIX_SCHED, seeds=(r,))[0][0]


def compare_archives(a_path, b_path, skip_prefix=("cn_",)):
    A = np.load(a_path); B_ = np.load(b_path); same = []; differ = []; shape = []
    for k in sorted(set(A.files) & set(B_.files)):
        if k.startswith(skip_prefix):
            continue
        x, y = A[k], B_[k]
        if x.shape != y.shape:
            if x.ndim == y.ndim and k.startswith("fast_") and x.shape[:2] == y.shape[:2]:
                nbd = min(x.shape[2], y.shape[2]); (same if np.array_equal(x[:, :, :nbd], y[:, :, :nbd], equal_nan=True) else differ).append(f"{k}[:,:,:{nbd}]")
            else:
                shape.append(f"{k} {x.shape} vs {y.shape}")
            continue
        eq = np.array_equal(x, y, equal_nan=True) if x.dtype.kind in "fc" else np.array_equal(x, y)
        (same if eq else differ).append(k)
    return dict(same=len(same), differ=differ, shape_differs=shape, only_production=sorted(set(A.files) - set(B_.files)), only_tdcs=sorted(set(B_.files) - set(A.files)), pass_=not differ)


def fixture_main():
    """Compressed records outside the project (shadow 40 s, ramp 40-60 s, 300 s, windows [100, 200), [200, 300)), one monitored process
    each, per branch at the primary realization: the production worker's native (r1_q2natc.record_beat / r1_q2noisyf.record_noisyf), this
    worker's native with self normalization, then pol010 and thp referenced to that native (b_t frozen from it)."""
    workers = other_workers()
    if workers:
        raise RuntimeError(f"other simulation workers are running: {workers}")
    if glob.glob(os.path.join(FIX_SCRATCH, "*")):
        raise RuntimeError(f"fixture scratch is not empty (a failed record keeps its scratch for diagnosis): {FIX_SCRATCH}")
    if os.path.isdir(FIX_DIR) and os.listdir(FIX_DIR):                       # an earlier attempt is preserved, never read: no stale result can pass
        os.rename(FIX_DIR, FIX_DIR + "_attempt" + time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(os.path.join(FIX_DIR, "cases"), exist_ok=True); S = s3.setup(); rows = []; wit = {}; pins_ = pins(); ok = True
    def go(c, cmd):
        cp = os.path.join(FIX_DIR, "cases", c["id"] + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str); t0 = time.time(); free0 = s3b.free_gb()
        logf = open(os.path.join(FIX_DIR, c["id"] + ".out"), "w"); code, rss, breach = monitored([sys.executable, os.path.abspath(__file__)] + cmd + [cp, FIX_DIR], time.time() + 3600.0, logf); logf.close()
        rp = os.path.join(FIX_DIR, "results", c["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"exit {code}")
        row = dict(id=c["id"], branch=c.get("branch"), arm=c["filter"]["arm"], cmd=cmd[0], exit_code=code, breach=breach, rss_monitor_max_gb=rss, monitor_wall_s=time.time() - t0, free_drop_gb=free0 - s3b.free_gb(),
                   **{k: res.get(k) for k in ("status", "error", "witnesses", "retention", "timings_s", "wall_s", "run_s", "analysis_s", "peak_rss_bytes", "rss_after_phase_bytes", "rss_now_gb", "component_bold_closure", "fixed_normalization",
                                              "bypass_witness", "c_witness", "negative_delivered_rate_samples", "delivered_min", "stage_delivered_min", "raw_sources", "npz_sha256")})
        row["scratch_left"] = sorted(glob.glob(os.path.join(FIX_SCRATCH, c["id"] + "_*"))); row["accepted"] = bool(res.get("status") == "ok" and code == 0 and breach is None)
        if not row["accepted"]:
            row["traceback"] = (res.get("traceback") or "")[-3000:]
        rows.append(row); return row["accepted"]
    for br, r in (("plus", 1402), ("minus", 4201)):
        if not ok:
            break
        pc = dict(prod_fixture_case(br, r, S), release="fixture"); ok = go(pc, ["prod_fixture", br])
        if not ok:
            break
        nc_ = tdcs_cases(FIX_SCHED, arms=("native",), which=[(br, r)], nrefs={(br, r): dict(self=True, rule="fixture: own normalization (cn witness)")})[0]; nc_["release"] = "fixture"; ok = go(nc_, ["record_fixture"])
        if not ok:
            break
        pa = os.path.join(FIX_DIR, "records", pc["id"] + ".npz"); na = os.path.join(FIX_DIR, "records", nc_["id"] + ".npz"); eqv = compare_archives(pa, na)
        nsha = rc.sha(na); means = {(br, r): freeze_mean(br, r, na, nsha, root=FIX_DIR)}
        nref = {(br, r): dict(id=nc_["id"], archive=os.path.relpath(na, rc.ROOT), npz_sha256=nsha, branch=br, realization=r, self=False, rule="fixture: the fixture native of this worker")}
        arm_res = {}
        for arm in ("pol010", "thp"):
            c = tdcs_cases(FIX_SCHED, arms=(arm,), which=[(br, r)], means=means, nrefs=nref)[0]; c["release"] = "fixture"; ok = go(c, ["record_fixture"])
            if not ok:
                break
            arm_res[arm] = os.path.join(FIX_DIR, "records", c["id"] + ".npz")
        if not ok:
            break
        Zn = np.load(na); Zf = np.load(arm_res["pol010"]); Zh = np.load(arm_res["thp"]); w_ = dict(native_equivalence=eqv)
        w_["field_changes_target_rate"] = bool(Zf["rate_window"][0, TARGET, 0] != Zn["rate_window"][0, TARGET, 0]); w_["target_rate_shift"] = float(Zf["rate_window"][:, TARGET, 0].mean() - Zn["rate_window"][:, TARGET, 0].mean())
        w_["field_end_mv"] = float(Zf["onset_u"][-1]); w_["hp_iso_delivered_over_rate"] = (Zh["tgt_spec"][:, 1, 1] / Zh["tgt_spec"][:, 0, 1]).tolist(); w_["hp_crossover_delivered_over_rate"] = (Zh["tgt_spec"][:, 1, 3] / Zh["tgt_spec"][:, 0, 3]).tolist()
        w_["hp_gamma_delivered_over_rate"] = (Zh["tgt_spec"][:, 1, 6] / Zh["tgt_spec"][:, 0, 6]).tolist(); w_["cn_mu_equals_native_bold_mu"] = bool(np.array_equal(Zf["cn_mu"][Zn["bold_status"] == 0], Zn["bold_mu"][Zn["bold_status"] == 0]))
        src = {row["arm"]: {os.path.basename(s_["path"]).split("_")[-1]: s_["sha256"] for s_ in (row.get("raw_sources") or [])} for row in rows if row.get("branch") == br and row["cmd"] == "record_fixture"}
        if br == "minus":
            w_["noise_observation_identical"] = bool(len({src[a_].get("x.dat") for a_ in src}) == 1 and None not in {src[a_].get("x.dat") for a_ in src})
        w_["pass_"] = bool(eqv["pass_"] and w_["field_changes_target_rate"] and w_["cn_mu_equals_native_bold_mu"] and max(w_["hp_iso_delivered_over_rate"]) < 1e-2 and w_.get("noise_observation_identical", True))
        wit[br] = w_
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, schedule=FIX_SCHED, fixture_dir=os.path.relpath(FIX_DIR, rc.ROOT), note="compressed implementation fixture outside the project, not a result",
               pins=pins_, spec_pins=spec_pins(), driver_sha256=rc.sha(os.path.abspath(__file__)), rows=rows, witnesses=wit, other_workers_at_start=workers,
               acceptance="each record: result status ok, monitored exit code 0 and no RSS or deadline breach; no scratch left; per-branch witnesses",
               pass_all=bool(ok and len(rows) == 8 and all(r_.get("status") == "ok" and r_["exit_code"] == 0 and r_["breach"] is None for r_ in rows) and all(not r_["scratch_left"] for r_ in rows)
                             and len(wit) == 2 and all(w_["pass_"] for w_ in wit.values())))
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(os.path.join(OUT, "fixture.json"), "w"), indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    for r_ in rows:
        print(r_["branch"], r_["arm"], r_["cmd"], r_.get("status"), "wall", round(r_.get("wall_s") or 0), "rss", round(r_["rss_monitor_max_gb"], 2), "witnesses", r_.get("witnesses"), "scratch left", len(r_["scratch_left"]))
    print(json.dumps(wit, indent=1, default=str)[:6000]); print("pass_all", out["pass_all"]); return out


# ------------------------------------------------------------------ pilot -------------------------------------------------------------
def pilot_main(tag="first", which=(("plus", 1402), ("minus", 4201)), arms=PILOT_ARMS):
    """Bounded neural-only coupled calibration: one worker, monitored, stop on the first failure."""
    workers = other_workers()
    if workers:
        raise RuntimeError(f"other simulation workers are running: {workers}")
    pdir = os.path.join(OUT, "pilot"); os.makedirs(os.path.join(pdir, "cases"), exist_ok=True); led = rs.Ledger(os.path.join(pdir, "ledger.json")); t0 = time.time()
    cases = tdcs_cases(PILOT_SCHED, arms=arms, which=which); led.add(kind="pilot_open", tag=tag, ids=[c["id"] for c in cases], driver_sha256=rc.sha(os.path.abspath(__file__)), free_gb=s3b.free_gb(), schedule=PILOT_SCHED)
    for c in cases:
        c["release"] = f"pilot-{tag}"; cp = os.path.join(pdir, "cases", c["id"] + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str)
        if s3b.free_gb() < MIN_FREE_GB:
            led.add(kind="pilot_stopped", reason="free disk below the gate"); break
        logf = open(os.path.join(pdir, c["id"] + ".out"), "w"); ts = time.time(); code, rss, breach = monitored([sys.executable, os.path.abspath(__file__), "pilot_record", cp, OUT], time.time() + 3600.0, logf); logf.close()
        res = json.load(open(os.path.join(pdir, c["id"] + ".json"))) if os.path.exists(os.path.join(pdir, c["id"] + ".json")) else dict(status="failed", error=breach)
        led.add(kind="pilot_record", id=c["id"], status=res.get("status"), exit_code=code, breach=breach, rss_monitor_max_gb=rss, wall_s=time.time() - ts, error=res.get("error"))
        if res.get("status") != "ok":
            led.add(kind="pilot_stopped", reason=f"{c['id']}: {res.get('error') or res.get('status')}"); break
    led.add(kind="pilot_done", tag=tag, wall_s=time.time() - t0)
    return pilot_summary()


def _wmean(x, w):
    k = np.isfinite(x) & (w > 0)
    return float(np.sum(x[k] * w[k]) / np.sum(w[k])) if k.any() else float("nan")


def pilot_summary():
    """Per branch and arm: target carrier, SC-neighbour difference frequencies on the baseline-qualified mask, paired changes against the
    native arm, estimator disagreement, block variation, locking, gamma ridge, mean/RMS and physical status, and the provisional screen."""
    pdir = os.path.join(OUT, "pilot"); S = s3.setup(); W = np.asarray(S["net"]["W"], float); N = W.shape[0]; t = TARGET; out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), branches={})
    for res_p in sorted(glob.glob(os.path.join(pdir, "s3b_*.json"))):
        res = json.load(open(res_p))
        if res.get("status") != "ok":
            continue
        out["branches"].setdefault(res["branch"] + "_" + res["id"].split("_")[-2], {})[res["arm"]] = res
    summ = {}
    for key, arms in out["branches"].items():
        if "native" not in arms:
            continue
        Z = {a_: dict(np.load(os.path.join(rc.ROOT, r_["archive"]))) for a_, r_ in arms.items()}; Dm = {a_: np.load(os.path.join(rc.ROOT, r_["demod_local"])) for a_, r_ in arms.items()}
        zn = Z["native"]; wn = zn["car_f"].shape[0]; nbr = (W[t] > 0) & (np.arange(N) != t)
        amp_mask = nbr & np.all(zn["car_rel"] > 0, axis=0)
        bsd = np.nanstd(zn["blk_f"], axis=1); dis = np.abs(zn["car_f"] - zn["car_f_slope"])
        res_mask = amp_mask & np.all(bsd < RESOLVE_HZ, axis=0) & np.all(dis < RESOLVE_HZ, axis=0); wt = W[t]
        rows = {}
        for a_, z in Z.items():
            r_ = dict(u_mv=arms[a_]["u_mv"], windows=[])
            for w in range(wn):
                f = z["car_f"][w]; ft = f[t]; dfj = ft - f; fn = zn["car_f"][w]; dfn = fn[t] - fn
                blk_t = z["blk_f"][w, :, t]; blk_d = np.array([_wmean(z["blk_f"][w, b, t] - z["blk_f"][w, b], wt * res_mask) for b in range(z["blk_f"].shape[1])])
                tw = Dm[a_]["t"]; mk = (tw >= arms[a_]["demod_provenance"]["windows"][w][0]) & (tw < arms[a_]["demod_provenance"]["windows"][w][1]); Aa = Dm[a_]["a"][:, mk]
                kur = float(np.mean(np.abs((Aa[res_mask] / np.abs(Aa[res_mask])).mean(0)))) if res_mask.any() and np.all(np.abs(Aa[res_mask]) > 0) else float("nan")
                row = dict(window=w + 1, target=dict(f=float(ft), f_slope=float(z["car_f_slope"][w, t]), disagreement=float(abs(ft - z["car_f_slope"][w, t])), low_frac=float(z["car_low"][w, t]), reliable=bool(z["car_rel"][w, t]),
                                                    slips=int(z["car_slips"][w, t]), amp=float(z["car_amp"][w, t]), amp_cv=float(z["car_amp_cv"][w, t]), block_sd=float(np.nanstd(blk_t)), mean_rate=float(z["rate_mean"][w, t]), rate_rms=float(z["rate_rms"][w, t]),
                                                    ridge_f=float(z["ridge_w_f"][w, t]), ridge_fwhm=float(z["ridge_w_fwhm"][w, t]), ridge_peak=float(z["ridge_w_p"][w, t]), ridge_block_sd=float(np.nanstd(z["ridge_b_f"][w, :, t])),
                                                    gamma_band_rate=float(z["fast_bandpow"][w, 0, 5, t]), band_25_60_rate=float(z["fast_bandpow"][w, 0, 2, t]), incoming_f=float(z["inc_f"][w, t]), incoming_reliable=bool(z["inc_rel"][w, t]),
                                                    incoming_low_frac=float(z["inc_low"][w, t]), incoming_block_sd=float(np.nanstd(z["blk_inc_f_t"][w]))),
                           neighbours=dict(n_sc=int(nbr.sum()), n_amp_mask=int(amp_mask.sum()), n_resolved_mask=int(res_mask.sum()), unassessable_in_arm=int(np.sum(res_mask & ~(z["car_rel"][w] > 0))),
                                           sc_mean_df=_wmean(dfj, wt * res_mask), sc_mean_abs_df=_wmean(np.abs(dfj), wt * res_mask), sc_iso_fraction=_wmean(((np.abs(dfj) >= .01) & (np.abs(dfj) < .1)).astype(float), wt * res_mask),
                                           sc_mean_disagreement=_wmean(np.abs(z["car_f"][w] - z["car_f_slope"][w]), wt * res_mask), block_sd_sc_mean_df=float(np.nanstd(blk_d)), neighbour_mean_shift=_wmean(f - fn, wt * res_mask),
                                           sc_mean_plv=_wmean(z["car_plv_t"][w], wt * res_mask), sc_locked_fraction=_wmean((z["car_plv_t"][w] > LOCK_PLV).astype(float), wt * res_mask), kuramoto_resolved_mask=kur),
                           paired=dict(target_shift=float(ft - fn[t]), sc_mean_change_df=_wmean(dfj - dfn, wt * res_mask), sc_mean_abs_change_df=_wmean(np.abs(dfj - dfn), wt * res_mask),
                                       mean_rate_change=float(z["rate_mean"][w, t] - zn["rate_mean"][w, t]), rms_change=float(z["rate_rms"][w, t] - zn["rate_rms"][w, t]), ridge_f_change=float(z["ridge_w_f"][w, t] - zn["ridge_w_f"][w, t]),
                                       ridge_fwhm_ratio=float(z["ridge_w_fwhm"][w, t] / zn["ridge_w_fwhm"][w, t]), ridge_peak_ratio=float(z["ridge_w_p"][w, t] / zn["ridge_w_p"][w, t]), gamma_band_ratio=float(z["fast_bandpow"][w, 0, 5, t] / zn["fast_bandpow"][w, 0, 5, t])))
                r_["windows"].append(row)
            r_["physical"] = dict(rmin_target=float(z["rmin"][t]), rmax_target=float(z["rmax"][t]), nneg=int(z["nneg"].sum()), nhigh=int(z["nhigh"].sum()), negative_delivered=int(z["nnegtot"].sum()), stage_negative=int(z["stage_neg_onset"].sum() + z["stage_neg_retained"].sum()),
                                  delivered_min=float(min(z["dmin_onset"].min(), z["dmin_retained"].min())), field_end_mv=arms[a_]["field_end_mv"])
            r_["costs"] = dict(wall_s=arms[a_]["wall_s"], timings_s=arms[a_]["timings_s"], peak_rss_gb=arms[a_]["peak_rss_bytes"] / 1e9, rss_now_gb=arms[a_]["rss_now_gb"])
            if a_ != "native":
                ws = r_["windows"]; nw_ = [rows_ for rows_ in []]
                thr = [max(SCREEN_HZ, ws[w]["target"]["disagreement"], ws[w]["neighbours"]["sc_mean_disagreement"], Z_bsd) for w, Z_bsd in enumerate([np.nan_to_num(rows_n["neighbours"]["block_sd_sc_mean_df"]) for rows_n in rows["native"]["windows"]])] if "native" in rows else [SCREEN_HZ] * wn
                ch = [abs(ws[w]["paired"]["sc_mean_change_df"]) for w in range(wn)]
                r_["screen"] = dict(change=ch, threshold=thr, same_sign=bool(np.all(np.sign([ws[w]["paired"]["sc_mean_change_df"] for w in range(wn)]) == np.sign(ws[0]["paired"]["sc_mean_change_df"]))),
                                    target_reliable=bool(all(ws[w]["target"]["reliable"] for w in range(wn))), resolved_mask=int(res_mask.sum()),
                                    locked_fraction=[ws[w]["neighbours"]["sc_locked_fraction"] for w in range(wn)], native_locked_fraction=[rows["native"]["windows"][w]["neighbours"]["sc_locked_fraction"] for w in range(wn)] if "native" in rows else None)
                sc_ = r_["screen"]; sc_["pass_"] = bool(res_mask.sum() > 0 and sc_["target_reliable"] and sc_["same_sign"] and all(c_ >= th for c_, th in zip(ch, thr)))
            rows[a_] = r_
        summ[key] = dict(neighbour_masks=dict(sc=int(nbr.sum()), amp_rule=int(amp_mask.sum()), resolved=int(res_mask.sum()), resolved_rule=f"AMP rule in both native windows, native sub-block SD < {RESOLVE_HZ} Hz and |f - f_slope| < {RESOLVE_HZ} Hz in both"),
                         arms=rows)
    out["summary"] = summ; out["screen_rule"] = f"|SC-weighted mean paired change of target-neighbour difference| >= max({SCREEN_HZ} Hz, target estimator disagreement, SC-mean neighbour disagreement, native block SD of the SC-mean difference) in both windows, same sign, target reliable, resolved mask nonempty; locking and state reported beside it"
    json.dump(out["summary"], open(os.path.join(pdir, "summary.json"), "w"), indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    for key, s_ in summ.items():
        print(key, s_["neighbour_masks"])
        for a_, r_ in s_["arms"].items():
            for wr in r_["windows"]:
                tg_ = wr["target"]; nb_ = wr["neighbours"]; pr_ = wr["paired"]
                print(f"  {a_:7s} w{wr['window']} f_t {tg_['f']:.4f} slope {tg_['f_slope']:.4f} dis {tg_['disagreement']:.4f} rel {tg_['reliable']} low {tg_['low_frac']:.4f} blkSD {tg_['block_sd']:.4f} | ridge {tg_['ridge_f']:.3f} fwhm {tg_['ridge_fwhm']:.3f} | "
                      f"SC<df> {nb_['sc_mean_df']:.4f} <|df|> {nb_['sc_mean_abs_df']:.4f} iso {nb_['sc_iso_fraction']:.2f} PLV {nb_['sc_mean_plv']:.3f} lock {nb_['sc_locked_fraction']:.2f} | shift {pr_['target_shift']:.4f} d<df> {pr_['sc_mean_change_df']:.4f} "
                      f"rate {tg_['mean_rate']:.4f} rms {tg_['rate_rms']:.4f}")
            if "screen" in r_:
                print("   screen", r_["screen"])
    return out


# ------------------------------------------------------------------ plan, provenance gates, run ------------------------------------------
def requirements(fix=None, pilot=None):
    """Per-record cost and resource proposal from the baseline production records scaled by the fixture/pilot measurements."""
    base = {}
    for br, r in (("plus", 1402), ("minus", 4201)):
        rr = json.load(open(os.path.join(rc.ROOT, reference(br, r)["result"]))); base[br] = dict(wall_s=rr["wall_s"], peak_rss_gb=rr["peak_rss_bytes"] / 1e9, scratch_gb=rr["scratch_bytes"] / 1e9)
    return base


def plan_main(release_note=None):
    means = production_means(); cases = tdcs_cases(means=means); qp = os.path.join(OUT, "queue.json")
    if os.path.exists(qp) and json.load(open(qp))["queue"] != json.loads(json.dumps(cases, default=str)):
        raise RuntimeError("existing queue differs from the rebuilt cases")
    json.dump(dict(queue=cases), open(qp, "w"), indent=1, default=str)
    base = requirements(); fix = json.load(open(os.path.join(OUT, "fixture.json"))) if os.path.exists(os.path.join(OUT, "fixture.json")) else None
    est = dict(record_s=EST_RECORD_S, block_ceiling_s=BLOCK_CEILING_S, basis=EST_BASIS)
    man = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, spec_notes=SPEC_NOTES, spec_pins=spec_pins(), driver="manuscript/code/ping/r1_tdcs.py", driver_sha256=rc.sha(os.path.abspath(__file__)), pins=pins(), queue_sha256=rc.sha(qp),
               ids=[c["id"] for c in cases], declared=[dict(id=c["id"], branch=c["branch"], realization=(c.get("ic") if c["branch"] == "plus" else c.get("seed")), arm=c["filter"]["arm"], u_mv=c["field"]["u_mv"], hp=c["filter"]["hp"]) for c in cases],
               means={f"{br}{r}": v for (br, r), v in means.items()}, native_references={c["id"]: c["native_reference"] for c in cases}, baseline_costs=base, estimate=est, block=f"fit_{BLOCK}",
               fixture_costs=([dict(id=r_["id"], branch=r_["branch"], arm=r_["arm"], worker=r_["cmd"], wall_s=r_.get("wall_s"), rss_monitor_max_gb=r_["rss_monitor_max_gb"], timings_s=r_.get("timings_s")) for r_ in fix["rows"]] if fix else None),
               rss_proposal="fixture peaks 4.4-5.9 GB at one tenth of the retained length; the accepted baselines peaked at 34.3 GB (natc) and 37.5 GB (noiseens) in analysis, so about 38 GB is expected against the 45-GB ceiling",
               gates=dict(release="Kaiti's technical pin: run <release> <queue-sha256> requires the given hash to equal this manifest's queue_sha256", provenance="current pins, driver and queue equal this manifest; checks.json and fixture.json pass on these pins",
                          workers="one worker; no other simulation worker at launch", rss=f"{RSS_CEILING_GB} GB monitored ceiling", disk=f"free disk >= max({MIN_FREE_GB} GB, measured scratch + {MARGIN_GB} GB) before each record",
                          time=f"shared ceiling {BLOCK_CEILING_S:.0f} s; a record is not started when {EST_RECORD_S:.0f} s exceeds the remaining time", acceptance="verify_record: status ok, every witness, retired scratch, archive identity and case",
                          failure="stop on the first failure; scratch preserved; baseline archives immutable", power="caffeinate -i for the launch"),
               launch="cd manuscript/code/ping && caffeinate -i ../.venv/bin/python r1_tdcs.py run <release-commit> <queue-sha256>")
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), indent=1, default=float)
    for c in cases:
        print(c["id"], c["filter"]["arm"], c["field"]["u_mv"])
    print("queue_sha256", man["queue_sha256"]); return man


EST_RECORD_S = 850.0; BLOCK_CEILING_S = 4.0 * 3600.0
EST_BASIS = ("fixture records at one tenth of the production length took 73-84 s (integration 28.5-33.3 s, carrier 7.9-9.2 s, fast spectra 2.4-2.7 s, analysis 24.8-28.8 s, "
             "components 3.8-5.9 s), so about 750-800 s at full length with archive hashing; the accepted baseline records took 590-656 s. 12 x 850 s = 2.8 h; the 4-h ceiling leaves a 1.4x margin")


def launch_problems(man, queue_path, pins_now=None):
    pins_now = pins() if pins_now is None else pins_now; bad = [f"pin changed: {k}" for k in man["pins"] if pins_now.get(k) != man["pins"][k]] + [f"unpinned source: {k}" for k in pins_now if k not in man["pins"]]
    if man["driver_sha256"] != rc.sha(os.path.abspath(__file__)):
        bad.append("driver differs from the manifest")
    if man["queue_sha256"] != rc.sha(queue_path):
        bad.append("queue file differs from the manifest")
    if json.load(open(queue_path))["queue"] != json.loads(json.dumps(tdcs_cases(), default=str)):
        bad.append("queue differs from the rebuilt cases")
    for nm in ("checks", "fixture"):
        pth = os.path.join(OUT, nm + ".json")
        if not os.path.exists(pth):
            bad.append(f"{nm}.json missing"); continue
        d = json.load(open(pth))
        if not d.get("pass_all"):
            bad.append(f"{nm} did not pass")
        if d.get("pins") != man["pins"]:
            bad.append(f"{nm} ran on sources that differ from the manifest pins")
    return bad


def verify_record(c, res, out_dir, code, breach):
    arc = os.path.join(out_dir, "records", c["id"] + ".npz"); pr = []
    if res.get("status") != "ok":
        pr.append(f"worker status {res.get('status')}: {res.get('error')}")
    if breach or code != 0:
        pr.append(f"breach {breach} / exit {code}")
    if res.get("id") != c["id"]:
        pr.append("result id differs from the submitted case")
    if not os.path.exists(arc):
        pr.append("archive missing")
    if pr:
        return False, pr
    side = json.load(open(arc[:-4] + ".json")); h = rc.sha(arc)
    if not (h == res.get("npz_sha256") == side.get("npz_sha256", h)):
        pr.append("archive hash differs between file, result and sidecar")
    exp = dict(case=c["id"], release=c["release"], block=f"fit_{BLOCK}", x0_sha=c["x0_sha"], chart_sha=c.get("chart_sha"), setting=None, variant=c["variant"], W_sha=c["W_sha"]); ident = side.get("identity", {})
    pr += [f"identity {k}: archived {ident.get(k)!r}, submitted {v!r}" for k, v in exp.items() if ident.get(k) != v]
    mc = side.get("meta", {}).get("case"); sub = json.loads(json.dumps(c, default=str))
    if mc != sub:
        pr.append("archived case differs from the submitted case in " + str(sorted(k for k in set(mc or {}) | set(sub) if (mc or {}).get(k) != sub.get(k))))
    if not all((res.get("witnesses") or {}).values()) or not res.get("witnesses"):
        pr.append(f"witnesses failed: {res.get('witnesses')}")
    if not (res.get("retention") or {}).get("retired"):
        pr.append("scratch not retired")
    return not pr, pr


def duplicate_launch(rows, release):
    return any(r.get("kind") == "block_open" and r.get("release") == release for r in rows)


def witness_main():
    """Refusal witnesses on saved data (no trajectory): changed pins, driver and unpinned sources; wrong release, id, realization, initial
    state and windows against a saved fixture record; a duplicate launch; a scratch sentinel; the RSS ceiling and deadline stops."""
    man = json.load(open(os.path.join(OUT, "manifest.json"))); qp = os.path.join(OUT, "queue.json"); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z")); pn = pins()
    clean = launch_problems(man, qp, pn); out["launch_state"] = dict(problems=clean, pass_=not clean)
    t_ = copy.deepcopy(man); k0 = "manuscript/code/ping/r1_q2noisyf.py"; t_["pins"][k0] = "0" * 64; b_ = launch_problems(t_, qp, pn); out["changed_pin"] = dict(problems=b_, pass_=any(p.startswith("pin changed") for p in b_))
    t_ = copy.deepcopy(man); t_["driver_sha256"] = "0" * 64; b_ = launch_problems(t_, qp, pn); out["changed_driver"] = dict(problems=b_, pass_="driver differs from the manifest" in b_)
    cur = dict(pn); cur["manuscript/code/ping/extra.py"] = "1" * 64; b_ = launch_problems(man, qp, cur); out["unpinned_source"] = dict(problems=b_, pass_=any(p.startswith("unpinned source") for p in b_))
    rec = {}
    for cp in sorted(glob.glob(os.path.join(FIX_DIR, "cases", f"s3b_{PREFIX}*.json"))):
        c = json.load(open(cp)); rp = os.path.join(FIX_DIR, "results", c["id"] + ".json")
        if not os.path.exists(rp):
            continue
        res = json.load(open(rp)); ok0, pr0 = verify_record(c, res, FIX_DIR, 0, None); key = "seed" if c["branch"] == "minus" else "ic"
        var = dict(wrong_release=dict(c, release="witness"), wrong_id=dict(c, id=c["id"] + "x"), wrong_realization=dict(c, **{key: 9999}), wrong_initial_state=dict(c, x0_sha="0" * 64), wrong_windows=dict(c, windows=[[0.0, 1.0], [1.0, 2.0]]))
        rows = {k: verify_record(v, res, FIX_DIR, 0, None) for k, v in var.items()}
        rec[c["id"]] = dict(saved_accepted=ok0, problems=pr0, refused={k: not v[0] for k, v in rows.items()}, pass_=bool(ok0 and all(not v[0] for v in rows.values())))
    out["record_identity"] = rec
    led = [dict(kind="block_open", release="w")]; out["duplicate_launch"] = dict(pass_=bool(duplicate_launch(led, "w") and not duplicate_launch(led, "v")))
    os.makedirs(SCRATCH, exist_ok=True); sent = os.path.join(SCRATCH, "witness_sentinel.dat"); open(sent, "wb").write(b"x"); seen = sorted(glob.glob(os.path.join(SCRATCH, "*"))); os.remove(sent)
    out["scratch_sentinel"] = dict(detected=[os.path.basename(p) for p in seen], pass_=bool(seen == [sent] and not glob.glob(os.path.join(SCRATCH, "*"))))
    logf = open(os.devnull, "w")
    code, rss, br_ = monitored([sys.executable, "-c", "import time; x = bytearray(400_000_000); time.sleep(20)"], time.time() + 60, logf, ceiling=0.05); lim = dict(breach=br_, code=code, pass_=bool(br_ and "ceiling" in br_ and code != 0))
    code, rss, br_ = monitored([sys.executable, "-c", "import time; time.sleep(20)"], time.time() + 2, logf); dl = dict(breach=br_, code=code, pass_=bool(br_ and "deadline" in br_ and code != 0)); logf.close()
    out["monitor"] = dict(limit_stop=lim, deadline_stop=dl, ceiling_restored=bool(sl.RSS_CEILING_GB == 40.0), pass_=bool(lim["pass_"] and dl["pass_"]))
    out["pass_all"] = bool(all(v["pass_"] for k, v in out.items() if isinstance(v, dict) and "pass_" in v) and rec and all(v["pass_"] for v in rec.values()))
    json.dump(out, open(os.path.join(OUT, "witnesses.json"), "w"), indent=1, default=str)
    print(json.dumps({k: (v.get("pass_") if isinstance(v, dict) and "pass_" in v else {kk: vv["pass_"] for kk, vv in v.items()} if k == "record_identity" else v) for k, v in out.items()}, indent=1)); print("pass_all", out["pass_all"]); return out


def run_main(release, queue_sha):
    """Production block after Kaiti's technical pin: the pinned queue hash, provenance gates, no duplicate launch, no other worker; one
    worker, monitored RSS, disk and time gates before each record; verify_record acceptance; stop on the first failure."""
    man = json.load(open(os.path.join(OUT, "manifest.json"))); qp = os.path.join(OUT, "queue.json"); cases = json.load(open(qp))["queue"]
    bad = launch_problems(man, qp) + ([] if queue_sha == man["queue_sha256"] == rc.sha(qp) else ["queue hash differs from the pinned hash"])
    workers = other_workers()
    if workers:
        bad.append(f"other simulation workers running: {workers}")
    lp = os.path.join(OUT, "ledger.json")
    if os.path.exists(lp) and duplicate_launch(json.load(open(lp))["rows"], release):
        bad.append("duplicate launch")
    if bad:
        raise RuntimeError("launch refused: " + "; ".join(bad))
    ledger = rs.Ledger(lp); t0 = time.time(); deadline = t0 + BLOCK_CEILING_S; need = max(MIN_FREE_GB, max(v["scratch_gb"] for v in man["baseline_costs"].values()) + MARGIN_GB)
    for d in ("cases", "logs"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=release, queue_sha=queue_sha, manifest_sha=rc.sha(os.path.join(OUT, "manifest.json")), pins=man["pins"], t0=t0, t_end=deadline, workers=1, rss_ceiling_gb=RSS_CEILING_GB,
               free_gb_required=need, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), free_gb=s3b.free_gb())
    stop = None
    for c in cases:
        c = dict(c, release=release); cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if os.path.exists(cp) and json.dumps(json.load(open(cp)), sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(c, default=str)), sort_keys=True):
            raise RuntimeError(f"existing case file differs: {cp}")
        json.dump(c, open(cp, "w"), indent=1, default=str); free = s3b.free_gb(); pn = pins(); pb = [k for k in man["pins"] if pn.get(k) != man["pins"][k]] + [k for k in pn if k not in man["pins"]]
        reason = stop or (f"sources changed: {pb}" if pb else None) or ("deadline" if time.time() + EST_RECORD_S > deadline else None) or (f"free disk {free:.1f} GB below {need:.1f} GB" if free < need else None)
        if reason:
            ledger.add(kind="job_skipped", job=c["id"], reason=reason); stop = stop or reason; continue
        logf = open(os.path.join(OUT, "logs", c["id"] + ".log"), "w"); ts = time.time(); ledger.add(kind="job_start", job=c["id"], t0=ts, free_gb=free, case_sha=rc.sha(cp))
        code, rss_max, breach = monitored([sys.executable, os.path.abspath(__file__), "record", cp], deadline, logf); logf.close()
        rp = os.path.join(OUT, "results", c["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"exit {code}")
        ok, pr = verify_record(c, res, OUT, code, breach)
        ledger.add(kind="job_done" if ok else "job_failed", job=c["id"], wall_s=time.time() - ts, exit_code=code, rss_monitor_max_gb=rss_max, problems=pr, npz_sha256=res.get("npz_sha256"), witnesses=res.get("witnesses"),
                   timings_s=res.get("timings_s"), rss_now_gb=res.get("rss_now_gb"), retention=res.get("retention"), free_gb_after=s3b.free_gb())
        if not ok:
            stop = f"stopped after {c['id']} (scratch preserved): " + "; ".join(pr); ledger.add(kind="submissions_stopped", reason=stop)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", release=release, wall_s=time.time() - t0, stopped=stop, free_gb=s3b.free_gb())
    return 1 if stop else 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "check":
        checks_main()
    elif cmd == "fixture":
        fixture_main()
    elif cmd == "pilot":
        if "--coordinated" not in sys.argv:
            raise SystemExit("execution split of 27 Nov 11:30 (implementation_handoff.md): root launches the calibration pilots; pass --coordinated only on that instruction")
        pilot_main(tag=next((a for a in sys.argv[2:] if not a.startswith("--")), "first"))
    elif cmd == "pilot_summary":
        pilot_summary()
    elif cmd == "plan":
        plan_main()
    elif cmd == "witness":
        witness_main()
    elif cmd == "run":
        sys.exit(run_main(sys.argv[2], sys.argv[3]))
    elif cmd == "record":
        r_ = record_tdcs(sys.argv[2]); sys.exit(0 if r_["status"] == "ok" else 1)
    elif cmd == "record_fixture":
        r_ = record_tdcs(sys.argv[2], out_dir=sys.argv[3], scratch_root=FIX_SCRATCH); sys.exit(0 if r_["status"] == "ok" else 1)
    elif cmd == "prod_fixture":
        r_ = (qn.record_beat if sys.argv[2] == "plus" else qm.record_noisyf)(sys.argv[3], out_dir=sys.argv[4], scratch_root=FIX_SCRATCH); sys.exit(0 if r_["status"] == "ok" else 1)
    elif cmd == "pilot_record":
        r_ = pilot_record(sys.argv[2], sys.argv[3]); sys.exit(0 if r_["status"] == "ok" else 1)
    else:
        raise SystemExit(__doc__)
