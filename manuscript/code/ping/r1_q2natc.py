"""Block N: carrier dependence at native PING+ (Kaiti's notes/2026-10-22_kaiti_beating/next_blocks.md, eddcdd0; K's go recorded in
STATUS.md). Prepared from the audited beating-block driver r1_q2beat.py (whose file stays frozen) with the L4 section removed and the
carrier sections recentered. Noise-free PING+ T13 point, complementary-block identities, onset 400/600/3000 s and windows. Production runs
native and nnotch at IC 1402 then 1401 (Kaiti's release decision c6c21f6); the nallp phase control is defined and checked but excluded
from production because its fixture locked at 43.26 Hz with negative delivery. Arms, on the sender deviation d = r - m, every filter state integrated jointly with the neural field at all four RK4
stages:

    native   F = 1 (exact bypass; replay of the complementary native record)
    nallp    A   = (s^2 - g s + w0^2)/D        phase control: one all-pass section
    nnotch   N^2,  N = (s^2 + w0^2)/D          carrier rejection: two notch sections
    D = s^2 + g s + w0^2,  w0 = 2 pi 40.8,  g = 2 pi 20 rad/s

Section for input u: q' = v, v' = w0^2 (u - q) - g v; notch output u - g v / w0^2, all-pass output u - 2 g v / w0^2; initialized at
q = d(0), v = 0. N^2/A = |N|^2 is real and nonnegative on the imaginary axis. Delivered rate m + F[d], incoming C = G W F[d], X = 270 r
+ p + C; the same delivered term enters field and observation. No clipping.

Measurement as in r1_q2beat (demodulation now centered at 40.8 Hz: complex a, c; real low-passes s, sC; guarded diagnostic windows;
beat cross terms; Welch bands with 37.8-43.8 Hz), plus native-cadence linear BOLD components of the local input (270 r_f + p)/mu - 1
and the incoming input C_f/mu under the total normalization mu, with waveform and band-covariance closure against the archived BOLD;
a closure failure is recorded, not raised, and the component coefficients are kept.

    ../.venv/bin/python r1_q2natc.py check | plan | fixture | run <release-commit> | record <case.json>
"""
import glob, json, os, subprocess, sys, time, traceback
import numpy as np
from numba import njit
from scipy.signal import firwin, kaiserord, freqz, get_window

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nodes, network_compare as nk, noise_compare as nc, sampler_nb as sn, hemodynamics as hd
import r1_core as rc, r1_observe as ro, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_delay as rd, r1_variants as rv, r1_signal_io as sio
import r1_q2 as q2, r1_q2fast as fq, r1_q2comp as qcomp
from r1_q2 import _coupling
from r1_q2onset import _ramp

BLOCK = "q2natc"; OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_natc"); SCRATCH = os.path.join(rc.SCRATCH, "fit_q2natc")
SPEC = "eddcdd0"; SPEC_NOTE = "notes/2026-10-22_kaiti_beating/next_blocks.md"; PREFIX = "q2n"
F0_HZ = 40.8; W0 = 2.0 * np.pi * F0_HZ; W0SQ = W0 * W0; GAM = 2.0 * np.pi * 20.0
ARMS = {"native": dict(kind=0, ns=0, desc="native transmission, F = 1 (exact bypass; replay of the complementary native record)"),
        "nallp": dict(kind=2, ns=2, desc="phase control A: one 40.8-Hz all-pass section (g = 2 pi 20)"),
        "nnotch": dict(kind=3, ns=4, desc="carrier rejection N^2: two 40.8-Hz notch sections (g = 2 pi 20)")}
ARM_ORDER = ("native", "nnotch")                 # production arms (Kaiti c6c21f6); nallp stays defined for checks only: its fixture locked at 43.26 Hz
HOURS_CEILING = 2.0; RSS_CEILING_GB = 40.0; RECORD_S_EST = 760.0
BEAT_BANDS = ((1.0, 10.0), (10.0, 25.0), (25.0, 60.0), (60.0, 120.0), (120.0, 200.0), (37.8, 43.8))
FS = 4000.0; D1 = 20; D2 = 10; ATT_DB = 184.0; ATT_REQ_DB = 180.0; PASS_HZ = 3.0; STOP_HZ = 8.0   # Kaiser design value; required measured composite stopband
ISO = (0.01, 0.1)


def transfer(f_hz, arm):
    s = 2j * np.pi * np.asarray(f_hz, float); D = s * s + GAM * s + W0SQ
    if arm == "native":
        return np.ones_like(s)
    if arm == "nallp":
        return (s * s - GAM * s + W0SQ) / D
    return ((s * s + W0SQ) / D) ** 2


# ------------------------------------------------------------------ kernel -----------------------------------------
@njit(cache=True)
def _beat_filter(u, Q, kind, w, w0sq, gam, yf, dQ):
    """Section cascade at one RK4 stage: u (N,) the input d, Q (N, ns) the stage states; writes yf (N,) and dQ. kind 0 bypass (the
    kernel delivers u exactly); kind 2 one all-pass section (states 0, 1), kind 3 two notch sections (states 0, 1 and 2, 3):
    q' = z, z' = w0^2 (v - q) - g z, output v - 2 g z / w0^2 (all-pass) or v - g z / w0^2 (notch). The argument w is unused."""
    N = u.size
    for j in range(N):
        v = u[j]
        if kind == 2:
            q = Q[j, 0]; z = Q[j, 1]; dQ[j, 0] = z; dQ[j, 1] = w0sq * (v - q) - gam * z; v = v - 2.0 * gam * z / w0sq
        elif kind == 3:
            for k in (0, 2):
                q = Q[j, k]; z = Q[j, k + 1]; dQ[j, k] = z; dQ[j, k + 1] = w0sq * (v - q) - gam * z; v = v - gam * z / w0sq
        yf[j] = v


@njit(cache=True)
def _filter_sine_beat(A, f_hz, off, t_end, dt, kind, ns, w, w0sq, gam):
    """The cascade alone, RK4 at dt, driven by off + A sin(2 pi f t) at the stage times; initial states at the constant input."""
    n = int(round(t_end / dt)); out = np.empty(n); Q = np.zeros((1, ns)); QP = np.empty((1, ns))
    for s in range(ns):
        Q[0, s] = off if s % 2 == 0 else 0.0
    d1 = np.empty((1, ns)); d2 = np.empty((1, ns)); d3 = np.empty((1, ns)); d4 = np.empty((1, ns)); u = np.empty(1); y = np.empty(1)
    h2 = 0.5 * dt; h6 = dt / 6.0
    for k in range(n):
        t = k * dt
        u[0] = off + A * np.sin(2.0 * np.pi * f_hz * t); _beat_filter(u, Q, kind, w, w0sq, gam, y, d1)
        for s in range(ns):
            QP[0, s] = Q[0, s] + h2 * d1[0, s]
        u[0] = off + A * np.sin(2.0 * np.pi * f_hz * (t + h2)); _beat_filter(u, QP, kind, w, w0sq, gam, y, d2)
        for s in range(ns):
            QP[0, s] = Q[0, s] + h2 * d2[0, s]
        _beat_filter(u, QP, kind, w, w0sq, gam, y, d3)
        for s in range(ns):
            QP[0, s] = Q[0, s] + dt * d3[0, s]
        u[0] = off + A * np.sin(2.0 * np.pi * f_hz * (t + dt)); _beat_filter(u, QP, kind, w, w0sq, gam, y, d4)
        for s in range(ns):
            Q[0, s] = Q[0, s] + h6 * (d1[0, s] + 2.0 * d2[0, s] + 2.0 * d3[0, s] + d4[0, s])
        _beat_filter(u, Q, kind, w, w0sq, gam, y, d1)
        out[k] = y[0]
    return out


def q_init_beat(x0, m, arm):
    """Each second-order section at q = d(0) (its constant input), v = 0."""
    N = x0.shape[0]; a0 = np.array([nk._sender(1, np.asarray(x0[i], float)) for i in range(N)]); d0 = a0 - np.broadcast_to(np.asarray(m, float), (N,))
    Q = np.zeros((N, ARMS[arm]["ns"]))
    for s in range(ARMS[arm]["ns"]):
        if s % 2 == 0:
            Q[:, s] = d0
    return Q


@njit(cache=True)
def _stage_b(XS, QS, par, ts, G, port, gain, m, rp, ci, wv, kind, w, w0sq, gam, a, u, yf, y, v, dQ, KX, f, al):
    N, n = XS.shape
    for j in range(N):
        a[j] = nk._sender(1, XS[j]); u[j] = a[j] - m[j]
    _beat_filter(u, QS, kind, w, w0sq, gam, yf, dQ)
    for j in range(N):
        y[j] = u[j] if kind == 0 else (1.0 - al) * u[j] + al * yf[j]
    _coupling(y, rp, ci, wv, v)
    for i in range(N):
        sn.rhs1(XS[i], par[i], f)
        for k in range(n):
            KX[i, k] = f[k] / ts
        KX[i, port] += gain * G * v[i] / ts


@njit(cache=True)
def native_chunk_beat(X, Q, par, ts, dt, nsteps, kw, tabs0, t0r, t1r, rp, ci, wv, G, m, port, gain, kind, w, w0sq, gam, x0, pr, pim, coef, fst, fc,
                      er, ez, out_r, out_zp, out_raw, out_c, out_y, out_clast, wlo, whi, usum, usq, umin, umax, rmin, rmax, pvmin, pvmax, nneg, nhigh, nnegdeliv, nnegtot, rmax_bound, dmin):
    """r1_q2fast.native_chunk_fast with the beat-block cascades (_beat_filter) and the minimum post-step delivered rate m + y in dmin."""
    N, n = X.shape; ns = Q.shape[1]
    f = np.empty(n); a = np.empty(N); u = np.empty(N); yf = np.empty(N); y = np.empty(N); v = np.empty(N); lx = np.empty(N); last = np.empty(N)
    K1 = np.empty((N, n)); K2 = np.empty((N, n)); K3 = np.empty((N, n)); K4 = np.empty((N, n)); XP = np.empty((N, n))
    D1 = np.empty((N, ns)); D2 = np.empty((N, ns)); D3 = np.empty((N, ns)); D4 = np.empty((N, ns)); QP = np.empty((N, ns))
    h2 = 0.5 * dt; h6 = dt / 6.0
    nr = 0; nz = 0; nw = 0; nwin = wlo.size
    for jstep in range(nsteps):
        sloc = kw + jstep; t = tabs0 + jstep * dt
        _stage_b(X, Q, par, ts, G, port, gain, m, rp, ci, wv, kind, w, w0sq, gam, a, u, yf, y, v, D1, K1, f, _ramp(t, t0r, t1r))
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K1[i, k]
            for s in range(ns):
                QP[i, s] = Q[i, s] + h2 * D1[i, s]
        _stage_b(XP, QP, par, ts, G, port, gain, m, rp, ci, wv, kind, w, w0sq, gam, a, u, yf, y, v, D2, K2, f, _ramp(t + h2, t0r, t1r))
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K2[i, k]
            for s in range(ns):
                QP[i, s] = Q[i, s] + h2 * D2[i, s]
        _stage_b(XP, QP, par, ts, G, port, gain, m, rp, ci, wv, kind, w, w0sq, gam, a, u, yf, y, v, D3, K3, f, _ramp(t + h2, t0r, t1r))
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + dt * K3[i, k]
            for s in range(ns):
                QP[i, s] = Q[i, s] + dt * D3[i, s]
        _stage_b(XP, QP, par, ts, G, port, gain, m, rp, ci, wv, kind, w, w0sq, gam, a, u, yf, y, v, D4, K4, f, _ramp(t + dt, t0r, t1r))
        for i in range(N):
            for k in range(n):
                X[i, k] = X[i, k] + h6 * (K1[i, k] + 2.0 * K2[i, k] + 2.0 * K3[i, k] + K4[i, k])
                if not np.isfinite(X[i, k]):
                    return 1, nr, nz, nw
            for s in range(ns):
                Q[i, s] = Q[i, s] + h6 * (D1[i, s] + 2.0 * D2[i, s] + 2.0 * D3[i, s] + D4[i, s])
                if not np.isfinite(Q[i, s]):
                    return 1, nr, nz, nw
        al = _ramp(t + dt, t0r, t1r)
        for j in range(N):
            a[j] = nk._sender(1, X[j]); u[j] = a[j] - m[j]
        _beat_filter(u, Q, kind, w, w0sq, gam, yf, D1)
        for j in range(N):
            y[j] = u[j] if kind == 0 else (1.0 - al) * u[j] + al * yf[j]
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
                out_r[i, nr] = last[i]; out_c[i, nr] = lx[i]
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
        if jstep == nsteps - 1:
            for i in range(N):
                out_clast[i] = G * v[i]
    return 0, nr, nz, nw


def run_native_beat(x_init, Q_init, par, G, m, dt, T, net_csr, arm, modal, tabs0, t0r, t1r, fst=None, fc=None, windows=(), chunk=100_000, k=rc.K, sink=None):
    """r1_q2fast.run_native_fast with the beat-block kernel; acc also carries dmin, the minimum post-step delivered rate."""
    X = np.array(x_init, float).copy(); Q = np.array(Q_init, float).copy(); N = X.shape[0]
    par = np.asarray(par, float).copy(); m = np.broadcast_to(np.asarray(m, float), (N,)).copy(); kind = ARMS[arm]["kind"]
    if Q.shape != (N, ARMS[arm]["ns"]):
        raise ValueError("filter state shape does not match the arm")
    nsteps = rc.steps(T, dt); er = rc.steps(rc.STORE_R, dt); ez = rc.steps(rc.STORE_Z, dt)
    if nsteps % ez or nsteps % er:
        raise ValueError("duration must be a whole number of storage intervals")
    rp, ci, wv = net_csr; x0 = np.asarray(modal[0], float); pc = np.asarray(modal[1], complex)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
    r_init = np.array([nk._sender(1, X[i]) for i in range(N)])
    fst = (np.array([nc.filter_init(coef, r_init[i]) for i in range(N)]) if fst is None else np.array(fst, float).copy())
    if fc is None:
        u0 = r_init - m; yf0 = np.empty(N); dq = np.empty((N, Q.shape[1])); _beat_filter(u0, Q, kind, fq.WC, W0SQ, GAM, yf0, dq); al0 = float(_ramp(tabs0, t0r, t1r))
        y0 = u0 if kind == 0 else (1.0 - al0) * u0 + al0 * yf0; v0 = np.empty(N); _coupling(y0, rp, ci, wv, v0); c_init = float(G) * v0
        fc = np.array([nc.filter_init(coef, c_init[i]) for i in range(N)])
    else:
        fc = np.array(fc, float).copy(); c_init = None
    wlo, whi = rc.window_steps(windows, dt); nwn = len(windows)
    acc = dict(usum=np.zeros((nwn, N)), usq=np.zeros((nwn, N)), umin=np.full((nwn, N), np.inf), umax=np.full((nwn, N), -np.inf),
               rmin=np.full(N, np.inf), rmax=np.full(N, -np.inf), pvmin=np.full(N, np.inf), pvmax=np.full(N, -np.inf), nneg=np.zeros(N, np.int64), nhigh=np.zeros(N, np.int64),
               nnegdeliv=np.zeros((nwn, N), np.int64), nnegtot=np.zeros(N, np.int64), dmin=np.full(N, np.inf))
    mem = None
    if sink is None:
        mem = dict(r=np.empty((N, nsteps // er)), zp=np.empty((N, nsteps // ez), complex), raw=np.empty((N, nsteps)), c=np.empty((N, nsteps // er)), y=np.empty((N, nsteps)))
        def sink(kind_, start, block):
            mem[kind_][:, start:start + block.shape[1]] = block
    cmax = max(chunk // ez, 1) * ez
    br = np.empty((N, cmax // er)); bz = np.empty((N, cmax // ez), complex); bw = np.empty((N, cmax)); bc = np.empty((N, cmax // er)); by = np.empty((N, cmax)); clast = np.zeros(N)
    pos = dict(r=0, zp=0, raw=0, c=0, y=0); s = 0
    while s < nsteps:
        mm = min(cmax, nsteps - s)
        st, nr, nz, nw = native_chunk_beat(X, Q, par, 1.0 / k, dt, mm, s, float(tabs0 + s * dt), float(t0r), float(t1r), rp, ci, wv, float(G), m, rc.PORT, rc.B_GAIN, kind, float(fq.WC), W0SQ, GAM,
                                           x0, pc.real.copy(), pc.imag.copy(), coef, fst, fc, er, ez, br, bz, bw, bc, by, clast, wlo, whi,
                                           acc["usum"], acc["usq"], acc["umin"], acc["umax"], acc["rmin"], acc["rmax"], acc["pvmin"], acc["pvmax"],
                                           acc["nneg"], acc["nhigh"], acc["nnegdeliv"], acc["nnegtot"], float(nodes.R_MAX), acc["dmin"])
        if st:
            raise FloatingPointError(f"nonfinite state in chunk starting at absolute time {tabs0 + s * dt}")
        sink("r", pos["r"], br[:, :nr]); sink("zp", pos["zp"], bz[:, :nz]); sink("raw", pos["raw"], bw[:, :nw]); sink("c", pos["c"], bc[:, :nr]); sink("y", pos["y"], by[:, :nw])
        pos["r"] += nr; pos["zp"] += nz; pos["raw"] += nw; pos["c"] += nr; pos["y"] += nw; s += mm
    return dict(mem=mem, counts=pos, acc=acc, final=X, Q_final=Q, filter_coef=coef, filter_init=r_init, filter_final=fst, fc_init=c_init, fc_final=fc, c_last=clast, T=T, dt=dt)


def run_record_beat(S, c, x0, p, G, m, modal, scratch, log=None):
    """r1_q2fast.run_record_fast with the beat-block kernel; also the minimum delivered rate over the onset (absolute 0 to t_retain0)."""
    N = S["net"]["N"]; dt = c["dt"]; arm = c["filter"]["arm"]; csr = S["net"]["csr"]; on = c["onset"]; t_ret = on["t_retain0"]
    wins = [tuple(w) for w in c["windows"]] + [tuple(c["norm"])]
    X = np.array(x0, float).copy(); Q = q_init_beat(X, m, arm); fst = None; fc = None; f_init = None; c_init = None; acc = None
    offsets = dict(r=0, zp=0, raw=0, c=0, y=0); n_seg = rc.steps(s3.SEGMENT_S, dt); n_A = rc.steps(t_ret, dt); n_total = rc.steps(on["t_total"], dt)
    diag = dict(t_end=[], env_mean=[], rate_mean=[], a_end=[], neg=[]); nnegdeliv = np.zeros((len(wins), N), np.int64); neg_B = np.zeros(N, np.int64); neg_A = np.zeros(N, np.int64); dmin_A = np.full(N, np.inf)
    c_idx = []; c_val = []; step = 0; t_start = time.time(); nseg_done = 0; o = None
    while step < n_total:
        n_this = min(n_seg, (n_A if step < n_A else n_total) - step); tabs = step * dt; seg_len = n_this * dt; retained = step >= n_A
        blk = dict(r=[], zp=[])
        if retained:
            t0_rel = tabs - t_ret
            local_w = [(max(lo - t0_rel, 0.0), max(hi - t0_rel, 0.0)) for lo, hi in wins]; local_w = [(lo, hi) for lo, hi in local_w if hi > lo]
            def sink(kind, start, block, blk=blk):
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
        o = run_native_beat(X, Q, p, G, m, dt, seg_len, csr, arm, modal, tabs, on["shadow_end"], on["ramp_end"], fst=fst, fc=fc,
                            windows=local_w if local_w else (), chunk=rc.steps(min(seg_len, 1.0), dt), sink=sink)
        if f_init is None:
            f_init = o["filter_init"]
        X, Q, fst, fc = o["final"], o["Q_final"], o["filter_final"], o["fc_final"]
        diag["t_end"].append(tabs + seg_len); diag["env_mean"].append(float(np.mean(blk["zp"]))); diag["rate_mean"].append(float(np.mean(blk["r"])))
        diag["a_end"].append(float(_ramp(tabs + seg_len, on["shadow_end"], on["ramp_end"]))); diag["neg"].append(int(o["acc"]["nnegtot"].sum()))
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
            neg_A += o["acc"]["nnegtot"]; dmin_A = np.minimum(dmin_A, o["acc"]["dmin"])
        step += n_this; nseg_done += 1
        if log is not None and nseg_done % 30 == 0:
            log(f"{c['id']} {step * dt:.0f}/{on['t_total']:.0f} s, {time.time() - t_start:.0f} s wall")
    return dict(final=X, Q_final=Q, filter_init=np.asarray(f_init, float), filter_final=np.asarray(fst, float), fc_init=np.asarray(c_init, float), fc_final=np.asarray(fc, float),
                acc=acc, counts=offsets, n_steps=n_total, nnegdeliv=nnegdeliv, nnegtot=neg_A + neg_B, nneg_onset=neg_A, nneg_retained=neg_B, c_last=o["c_last"], diag=diag,
                c_samples_idx=np.array(c_idx, np.int64), c_samples=np.array(c_val), dmin_onset=dmin_A)


# ------------------------------------------------------------------ fast spectra ------------------------------------


# ------------------------------------------------------------------ demodulation -------------------------------------
def design_lp(stop_hz=STOP_HZ, pass_hz=PASS_HZ, att_db=ATT_DB):
    """Two Kaiser-window FIR decimation stages, odd lengths (integer group delays): A at FS (pass_hz to FS/D1 - stop_hz), B at FS/D1
    (pass_hz to stop_hz). Returns the taps and the measured composite response (passband error, alias-aware stopband)."""
    fA = FS; fB = FS / D1; out = {}
    for nm, fs_, lo, hi in (("A", fA, pass_hz, fB - stop_hz), ("B", fB, pass_hz, stop_hz)):
        n, beta = kaiserord(att_db, (hi - lo) / (fs_ / 2.0)); n += 1 - n % 2
        out[nm] = firwin(n, (lo + hi) / 2.0, window=("kaiser", beta), fs=fs_)
    out["response"] = lp_response(out["A"], out["B"], stop_hz, pass_hz); return out


def lp_response(hA, hB, stop_hz=STOP_HZ, pass_hz=PASS_HZ):
    """Composite amplitude |H_A(f) H_B(f')| for the demodulated (two-sided) input frequency f, f' its alias at FS/D1; the final
    decimation to FS/(D1 D2) folds f' further, so the stopband is every |f| >= stop_hz."""
    fB = FS / D1; f = np.unique(np.r_[np.linspace(0.0, FS / 2, 400001), np.linspace(0, 12, 24001)])
    HA = np.abs(freqz(hA, worN=f, fs=FS)[1]); fp = np.abs(((f + fB / 2) % fB) - fB / 2); HB = np.abs(freqz(hB, worN=fp, fs=fB)[1]); H = HA * HB
    pb = f <= pass_hz; sb = f >= stop_hz
    return dict(pass_err_max=float(np.max(np.abs(H[pb] - 1.0))), stop_amp_max=float(H[sb].max()), stop_db=float(-20 * np.log10(H[sb].max())), len_A=int(hA.size), len_B=int(hB.size),
                half_support_s=float((hA.size - 1) / 2 / FS + (hB.size - 1) / 2 * D1 / FS), pass_hz=pass_hz, stop_hz=stop_hz)


def band_hmax(hA, hB, bands, stop_hz=STOP_HZ):
    """Maximum composite (alias-aware) amplitude |H_A(f) H_B(f')| over the part f >= stop_hz of each band: the leakage factor for
    out-of-band content of an undemodulated signal (s, sC)."""
    fB = FS / D1; out = []
    for lo, hi in bands:
        f = np.linspace(max(lo, stop_hz), hi, 20001); fp = np.abs(((f + fB / 2) % fB) - fB / 2)
        out.append(float(np.max(np.abs(freqz(hA, worN=f, fs=FS)[1]) * np.abs(freqz(hB, worN=fp, fs=fB)[1]))))
    return np.array(out)


@njit(cache=True)
def _fir_dec(X, h, D, start, K, out, ko):
    """out[:, ko + k] = sum_m h[m] X[:, start + D k - m], k < K (start: column of the newest sample of the first output)."""
    N = X.shape[0]; L = h.size
    for i in range(N):
        for k in range(K):
            b = start + D * k; acc = 0j
            for mm in range(L):
                acc += h[mm] * X[i, b - mm]
            out[i, ko + k] = acc


def demod_stream(get_r, get_C, n, t_of, hA, hB, N, chunk_out=20_000):
    """Streamed demodulation of r and C (callables returning float64 (N, i1 - i0) blocks for retained sample columns [i0, i1)). The
    record means are removed first. Returns a, c (complex), s (real), the final-sample center times, per-node record variances and
    the stage-A outputs' column count. Sample k has time t_of(k)."""
    mr = np.zeros(N); mc = np.zeros(N); vr = np.zeros(N); vc = np.zeros(N); blk = 400_000
    for i0 in range(0, n, blk):
        R = get_r(i0, min(n, i0 + blk)); Cc = get_C(i0, min(n, i0 + blk)); mr += R.sum(1); mc += Cc.sum(1)
    mr /= n; mc /= n
    LA = hA.size; KA = (n - LA) // D1 + 1; seen = 0; Ar = np.empty((N, KA), complex); Ac = np.empty((N, KA), complex); As = np.empty((N, KA), complex); Asc = np.empty((N, KA), complex)
    for k0 in range(0, KA, chunk_out):
        k1 = min(KA, k0 + chunk_out); j0 = D1 * k0; j1 = D1 * (k1 - 1) + LA
        R = get_r(j0, j1) - mr[:, None]; Cc = get_C(j0, j1) - mc[:, None]
        tt = t_of(np.arange(j0, j1)); ph = 2.0 * np.exp(-2j * np.pi * ((F0_HZ * tt) % 1.0))
        new = slice(max(0, seen - j0), None); seen = j1                   # samples first seen in this chunk (variance pass)
        vr += np.sum(R[:, new] ** 2, 1); vc += np.sum(Cc[:, new] ** 2, 1)
        _fir_dec(R * ph[None, :], hA, D1, LA - 1, k1 - k0, Ar, k0); _fir_dec(Cc * ph[None, :], hA, D1, LA - 1, k1 - k0, Ac, k0)
        _fir_dec(R.astype(complex), hA, D1, LA - 1, k1 - k0, As, k0); _fir_dec(Cc.astype(complex), hA, D1, LA - 1, k1 - k0, Asc, k0)
    vr /= seen; vc /= seen
    LB = hB.size; KB = (KA - LB) // D2 + 1; a = np.empty((N, KB), complex); c = np.empty((N, KB), complex); s = np.empty((N, KB), complex); sc_ = np.empty((N, KB), complex)
    for X, Y in ((Ar, a), (Ac, c), (As, s), (Asc, sc_)):
        _fir_dec(X, hB, D2, LB - 1, KB, Y, 0)
    center = D1 * (D2 * np.arange(KB) + (LB - 1) // 2) + (LA - 1) // 2; t = t_of(center)
    return dict(a=a, c=c, s=s.real.copy(), sC=sc_.real.copy(), s_imag_max=float(max(np.abs(s.imag).max(), np.abs(sc_.imag).max())), t=t, mean_r=mr, mean_C=mc, var_r=vr, var_C=vc, KA=KA,
                stageA=dict(r=Ar, c=Ac, s=As, sC=Asc))


def beat_stats(a, c, s, t, wins, sC=None):
    """Per diagnostic window and node: carrier powers mean|a|^2/2, mean|c|^2/2 and mean frequencies (phase slope + f0); ISO band powers
    of Re p, Im p (p = a conj c), of p on +ISO and -ISO (two-sided), of s; band cross terms Re p x s, Im p x s (complex); with sC, the
    ISO powers of sC = LP[C - <C>] and of the drive low-pass 270 s + sC."""
    N = a.shape[0]; wn = len(wins); dtt = float(t[1] - t[0]); out = {k: np.zeros((wn, N)) for k in ("pa", "pc", "fa", "fc", "iso_rep", "iso_imp", "iso_ppos", "iso_pneg", "iso_s", "coh_rep_s", "coh_imp_s", "iso_sC", "iso_x")}
    out["x_rep_s"] = np.zeros((wn, N), complex); out["x_imp_s"] = np.zeros((wn, N), complex); out["n"] = []
    for w, (lo, hi) in enumerate(wins):
        mk = (t >= lo) & (t < hi); out["n"].append(int(mk.sum()))
        for i in range(N):
            ai = a[i, mk]; ci = c[i, mk]; si = s[i, mk]; p = ai * np.conj(ci)
            out["pa"][w, i] = 0.5 * np.mean(np.abs(ai) ** 2); out["pc"][w, i] = 0.5 * np.mean(np.abs(ci) ** 2)
            out["fa"][w, i] = F0_HZ + np.mean(np.diff(np.unwrap(np.angle(ai)))) / (2 * np.pi * dtt); out["fc"][w, i] = F0_HZ + np.mean(np.diff(np.unwrap(np.angle(ci)))) / (2 * np.pi * dtt)
            Yr, sc_, nn = q2._hann_fft(p.real); Yi, _, _ = q2._hann_fft(p.imag); Ys, _, _ = q2._hann_fft(si); f = np.fft.rfftfreq(nn, dtt)
            brr = q2._band_sums(Yr, Yr, f, sc_, nn)[1].real; bii = q2._band_sums(Yi, Yi, f, sc_, nn)[1].real; bss = q2._band_sums(Ys, Ys, f, sc_, nn)[1].real
            xr = q2._band_sums(Yr, Ys, f, sc_, nn)[1]; xi = q2._band_sums(Yi, Ys, f, sc_, nn)[1]
            win = np.hanning(nn); P = np.fft.fft((p - p.mean()) * win); f2 = np.fft.fftfreq(nn, dtt); s2 = 1.0 / (np.sum(win ** 2) * nn)
            out["iso_ppos"][w, i] = float(np.sum(np.abs(P[(f2 >= ISO[0]) & (f2 < ISO[1])]) ** 2) * s2); out["iso_pneg"][w, i] = float(np.sum(np.abs(P[(f2 <= -ISO[0]) & (f2 > -ISO[1])]) ** 2) * s2)
            out["iso_rep"][w, i] = brr; out["iso_imp"][w, i] = bii; out["iso_s"][w, i] = bss; out["x_rep_s"][w, i] = xr; out["x_imp_s"][w, i] = xi
            out["coh_rep_s"][w, i] = abs(xr) / np.sqrt(brr * bss) if brr > 0 and bss > 0 else np.nan; out["coh_imp_s"][w, i] = abs(xi) / np.sqrt(bii * bss) if bii > 0 and bss > 0 else np.nan
            if sC is not None:
                Yc, _, _ = q2._hann_fft(sC[i, mk]); Yx, _, _ = q2._hann_fft(rc.M_LOCAL * si + sC[i, mk])
                out["iso_sC"][w, i] = q2._band_sums(Yc, Yc, f, sc_, nn)[1].real; out["iso_x"][w, i] = q2._band_sums(Yx, Yx, f, sc_, nn)[1].real
    return out


def beat_spectra(sc, c, G, W, signals, chunk_segments=16, bands=BEAT_BANDS):
    """r1_q2fast.fast_spectra with a band list (adds 37.8-43.8 Hz); identical arithmetic per band (checked against fq.fast_spectra)."""
    dt = c["dt"]; fs = 1.0 / dt; names = list(signals); N = W.shape[0]; nseg, starts = fq.welch_layout(c, sc.maps["raw"].shape[1])
    win = get_window("hann", nseg); scale = 1.0 / (fs * np.sum(win ** 2)); f = np.fft.rfftfreq(nseg, dt); df = f[1] - f[0]
    wgt = np.full(f.size, 2.0); wgt[0] = 1.0
    if nseg % 2 == 0:
        wgt[-1] = 1.0
    sel = [(f >= lo) & (f < hi) for lo, hi in bands]; wn = len(starts)
    out = dict(bandpow=np.zeros((wn, len(names), len(bands), N)), fullpow=np.zeros((wn, len(names), N)), segvar=np.zeros((wn, len(names), N)), nseg=np.array([s.size for s in starts]),
               f_res_hz=float(df), nperseg=int(nseg), noverlap=int(nseg // 2))
    for w, st in enumerate(starts):
        for b0 in range(0, st.size, chunk_segments):
            sb = st[b0:b0 + chunk_segments]; i0 = int(sb[0]); i1 = int(sb[-1]) + nseg
            for si, nm in enumerate(names):
                Y = signals[nm](i0, i1)
                for s0 in sb:
                    x = Y[:, s0 - i0:s0 - i0 + nseg]; x = x - x.mean(1, keepdims=True)
                    P = (np.abs(np.fft.rfft(x * win, axis=1)) ** 2) * (scale * wgt)
                    out["segvar"][w, si] += np.mean(x * x, axis=1); out["fullpow"][w, si] += P.sum(1) * df
                    for bi, mk in enumerate(sel):
                        out["bandpow"][w, si, bi] += P[:, mk].sum(1) * df
        out["bandpow"][w] /= st.size; out["fullpow"][w] /= st.size; out["segvar"][w] /= st.size
    out["signals"] = names
    return out


def demod_record(sc, c, G, W, out_dir, cid, lp):
    """Demodulate the retained scratch (raw rate, delivered y -> C = G W y), save demod/<cid>.npz, return diagnostics and its hash; also
    an alternative stage-B design (stop 7 Hz) on four representative nodes for filter sensitivity."""
    raw = sc.maps["raw"]; y = sc.maps["y"]; n = raw.shape[1]; N = raw.shape[0]; dt = c["dt"]; t_ret = c["onset"]["t_retain0"]
    t_of = lambda k: t_ret + (np.asarray(k, float) + 1.0) * dt
    D = demod_stream(lambda i0, i1: np.asarray(raw[:, i0:i1], float), lambda i0, i1: G * (W @ np.asarray(y[:, i0:i1], np.float64)), n, t_of, lp["A"], lp["B"], N)
    wins = [tuple(w) for w in c["demod"]["diag_windows_abs"]]; st = beat_stats(D["a"], D["c"], D["s"], D["t"], wins, D["sC"]); stop = lp["response"]["stop_amp_max"]
    floor_c = 2.0 * stop ** 2 * D["var_C"]; floor_a = 2.0 * stop ** 2 * D["var_r"]          # bounds on mean |c|^2, |a|^2 from out-of-band content
    floor_s = stop ** 2 * D["var_r"]; floor_sC = stop ** 2 * D["var_C"]                                  # bounds on the powers of s, sC from out-of-band content
    rep = [int(np.argmin(st["pc"][0])), int(np.argsort(st["pc"][0])[N // 2]), int(np.argmax(st["pc"][0])), 0]
    alt = design_lp(stop_hz=7.0); LB = alt["B"].size; KB = (D["KA"] - LB) // D2 + 1; sens = {}
    for nm, src in (("a", "r"), ("c", "c"), ("s", "s")):
        Y = np.empty((len(rep), KB), complex); _fir_dec(np.ascontiguousarray(D["stageA"][src][rep]), alt["B"], D2, LB - 1, KB, Y, 0); sens[nm] = Y
    ct = D1 * (D2 * np.arange(KB) + (LB - 1) // 2) + (lp["A"].size - 1) // 2; st_alt = beat_stats(sens["a"], sens["c"], sens["s"].real, t_of(ct), wins)
    rel = {k: float(np.nanmax(np.abs(st_alt[k] / st[k][:, rep] - 1))) for k in ("pa", "pc", "iso_rep", "iso_imp", "iso_s", "iso_ppos", "iso_pneg")}
    os.makedirs(os.path.join(out_dir, "demod"), exist_ok=True); path = os.path.join(out_dir, "demod", cid + ".npz")
    if os.path.exists(path):
        raise FileExistsError(path)
    np.savez(path, a=D["a"], c=D["c"], s=D["s"], sC=D["sC"], t=D["t"], hA=lp["A"], hB=lp["B"], mean_r=D["mean_r"], mean_C=D["mean_C"])
    prov = dict(f0_hz=F0_HZ, rate_hz=FS / (D1 * D2), t0=float(D["t"][0]), dt_s=float(D["t"][1] - D["t"][0]), n=int(D["t"].size), stages=[dict(fs=FS, decim=D1, taps=int(lp["A"].size)), dict(fs=FS / D1, decim=D2, taps=int(lp["B"].size))],
                window="kaiser, scipy.signal.firwin/kaiserord", response=lp["response"], time="center of the composite symmetric FIR support (integer group delays); absolute seconds",
                a="2 LP[(r - <r>) exp(-i 2 pi f0 t)], r the raw sender rate (0.25 ms)", c="2 LP[(C - <C>) exp(-i 2 pi f0 t)], C = G W y from the raw delivered deviation", s="LP[r - <r>] (real)", sC="LP[C - <C>] (real)",
                means="over the retained record", s_imag_max=D["s_imag_max"])
    return dict(stats=st, floor_c=floor_c, floor_a=floor_a, floor_s=floor_s, floor_sC=floor_sC, var_C=D["var_C"], var_r=D["var_r"], path=os.path.relpath(path, rc.ROOT), sha256=rc.sha(path), provenance=prov,
                sensitivity=dict(nodes=rep, alt_response=alt["response"], max_rel_change=rel))


# ------------------------------------------------------------------ component BOLD --------------------------------------
def component_bold_n(sc, c, p, mu, status, coef_total, tol=1e-9):
    """Native-cadence linear BOLD of the local input (270 r_f + p)/mu - 1 and of the incoming input C_f/mu over the full record (r_f and
    C_f the production 5-Hz filtered rate and incoming signal at 0.5 ms), per assessed node; window band coefficients of each and the
    waveform and band-covariance closure against the archived total. A failed closure is recorded (pass False), not raised."""
    R = sc.maps["r"]; Cm = sc.maps["c"]; N = R.shape[0]; wins = [tuple(w) for w in c["windows"]]; nb = coef_total.shape[-1]
    F = np.zeros((2, len(wins), N, nb), complex); wave_err = 0.0; ok = (np.asarray(status) == 0) & np.isfinite(mu) & (mu > 0)
    for i in np.flatnonzero(ok):
        r = np.asarray(R[i], float); ci = np.asarray(Cm[i], float)
        bl = hd.linear_exact((rc.M_LOCAL * r + p[i]) / mu[i] - 1.0, rc.STORE_R); bn = hd.linear_exact(ci / mu[i], rc.STORE_R)
        bt = hd.linear_exact((rc.M_LOCAL * r + p[i] + ci) / mu[i] - 1.0, rc.STORE_R); wave_err = max(wave_err, float(np.max(np.abs(bl + bn - bt)) / max(np.max(np.abs(bt)), 1e-300)))
        for w, (lo, hi) in enumerate(wins):
            for k, b in enumerate((bl, bn)):
                y05, y1 = ro.windowed_pair(b, lo, hi); bs = s3.band_stats(y05, y1); F[k, w, i, :bs["F"][0].size] = bs["F"][0]
    clos = []
    for w in range(len(wins)):
        Ft = (F[0, w] + F[1, w])[ok]; A = coef_total[2, w, 0][ok]; Kt = np.real(Ft @ Ft.conj().T); Ka = np.real(A @ A.conj().T)
        clos.append(dict(window=list(wins[w]), cov_rel_frobenius=float(np.linalg.norm(Kt - Ka) / np.linalg.norm(Ka)), coef_max_abs_rel=float(np.max(np.abs(Ft - A)) / np.max(np.abs(A)))))
    errs = [wave_err] + [x for d in clos for x in (d["cov_rel_frobenius"], d["coef_max_abs_rel"])]
    return F, dict(waveform_max_rel=wave_err, windows=clos, nodes=int(ok.sum()), tol=tol, pass_=bool(np.all(np.isfinite(errs)) and max(errs) <= tol), **{"pass": bool(np.all(np.isfinite(errs)) and max(errs) <= tol)})


# ------------------------------------------------------------------ worker ---------------------------------------------
def record_beat(case_path, out_dir=None, scratch_root=None):
    """r1_q2fast.record_main for the block-N arms: own kernel, demodulation before the fast spectra, 37.8-43.8-Hz Welch band, onset and
    per-window delivered minima, common normalization from the complementary native record of the IC, native-cadence component BOLD."""
    out_dir = out_dir or OUT; scratch_root = scratch_root or SCRATCH
    threads = rs.enforce_threads(); c = json.load(open(case_path)); cid = c["id"]
    os.makedirs(os.path.join(out_dir, "results"), exist_ok=True); os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    res_path = os.path.join(out_dir, "results", cid + ".json"); log_path = os.path.join(out_dir, "logs", cid + ".progress")
    def log(msg):
        with open(log_path, "a") as fh:
            fh.write(time.strftime("%H:%M:%S ") + msg + "\n")
    t_all = time.time(); sc = None; rss_phase = {}
    try:
        S = s3.setup(); N = S["net"]["N"]; W = np.asarray(S["net"]["W"], float); p0 = s3b.pins()
        for nm in ("r1_q2.py", "r1_q2onset.py", "r1_q2fast.py", "r1_q2comp.py", "r1_q2beat.py", "r1_q2natc.py"):
            p0[f"manuscript/code/ping/{nm}"] = rc.sha(os.path.join(HERE, nm))
        if s3.sha_arr(S["net"]["W"]) != c["W_sha"]:
            raise RuntimeError("worker network matrix differs from the case")
        bov = float(c["beta_over_H"]); S, ch, ics = s3b.setup_auto(bov, (int(c["ic"]),), S=S); x0 = ics[c["ic"]][0]; P = S["parent"]
        inp = rv.inputs_general(P["I"], c["alpha"], bov, c["G"], P["m"], S["net"]); p = inp["p"]; G = c["G"]; m = P["m"]; modal = (ch["x_star"], ch["p"])
        if s3.sha_arr(x0) != c["x0_sha"] or s3.chart_sha(ch) != c["chart_sha"] or s3.sha_arr(p) != c["p_sha"] or abs(inp["beta"] - c["beta"]) > 1e-9:
            raise RuntimeError("initial state, chart, input vector or physical beta differs from the case")
        arm = c["filter"]["arm"]
        if (arm not in ARMS or c["filter"]["kind"] != ARMS[arm]["kind"] or c["filter"]["n_states"] != ARMS[arm]["ns"] or abs(c["filter"]["wc_rad_s"] - fq.WC) > 1e-12
                or abs(c["filter"]["w0_rad_s"] - W0) > 1e-12 or abs(c["filter"]["gamma_rad_s"] - GAM) > 1e-12):
            raise RuntimeError("filter parameters differ from the case")
        os.makedirs(scratch_root, exist_ok=True); sc = fq.FastScratch(scratch_root, cid, N, c["dt"], c["T"])
        t0 = time.time(); run = run_record_beat(S, c, x0, p, G, m, modal, sc, log=log); sc.flush(); run_s = time.time() - t0; rss_phase["integration"] = rs.rss_bytes(); log(f"integration done {run_s:.0f} s")
        t0 = time.time(); dem = demod_record(sc, c, G, W, out_dir, cid, design_lp()); demod_s = time.time() - t0; rss_phase["demod"] = rs.rss_bytes(); log(f"demodulation done {demod_s:.0f} s")
        t0 = time.time(); fsp = beat_spectra(sc, c, G, W, fq.fast_signals(sc, G, W)); cw = fq.c_witness(sc, run, G, W); fast_s = time.time() - t0
        lp = design_lp(); hb = band_hmax(lp["A"], lp["B"], BEAT_BANDS[:5]); stop = lp["response"]["stop_amp_max"]; ib = (fsp["signals"].index("rate"), fsp["signals"].index("C"))
        Pb = fsp["bandpow"][:, :, :5]; rest = np.maximum(fsp["fullpow"] - Pb.sum(2), 0.0)                           # (window, signal, node) above 200 Hz
        floor_band = np.einsum("wsbn,b->wsn", Pb, hb ** 2) + rest * stop ** 2; floor_s_band = floor_band[:, ib[0]]; floor_sC_band = floor_band[:, ib[1]]
        Ym = sc.maps["y"]; ymin = np.full(N, np.inf)
        for i0 in range(0, Ym.shape[1], 400_000):
            ymin = np.minimum(ymin, np.asarray(Ym[:, i0:i0 + 400_000], float).min(1))
        deliv_min = ymin + np.broadcast_to(np.asarray(m, float), (N,))           # minimum delivered sender rate m + y over the retained interval
        ty = ro.times(Ym.shape[1], c["dt"]); deliv_min_win = np.full((len(c["windows"]), N), np.inf)
        for w_, (lo, hi) in enumerate(c["windows"]):
            ix = np.flatnonzero(ro.mask(ty, lo, hi))
            for i0 in range(int(ix[0]), int(ix[-1]) + 1, 400_000):
                deliv_min_win[w_] = np.minimum(deliv_min_win[w_], np.asarray(Ym[:, i0:min(i0 + 400_000, int(ix[-1]) + 1)], float).min(1))
        deliv_min_win += np.broadcast_to(np.asarray(m, float), (N,))[None, :]
        sc.release(["y", "y64"]); rss_phase["fast_spectra"] = rs.rss_bytes(); log(f"fast spectra done {fast_s:.0f} s")
        t0 = time.time(); res = rd.analyze_record_fit_delay(S, c, sc, run, p, G, m)
        mu_common = None; native_id = cid.replace(f"{PREFIX}{arm}", "q2cnative"); npath = os.path.join(qcomp.OUT, "records", native_id + ".npz")
        if arm != "native" and os.path.exists(npath):
            zn = np.load(npath); mu_common = np.where(np.asarray(zn["bold_status"]) == 0, np.asarray(zn["bold_mu"], float), np.nan)
        t05, gidx, ex_masks = q2.export_grid(c, sc.maps["r"].shape[1]); exn = [list(S["net"]["labels"]).index(l) for l in sio.EXCERPT_LABELS]
        cf = q2.counterfactual(S, c, sc, p, G, m, res["coef"].shape[4], mu_common=mu_common, grid_idx=gidx, exn=exn, ex_masks=ex_masks)
        sp = q2.slow_spectra(S, c, sc, p, G, m); analysis_s = time.time() - t0; rss_phase["analysis"] = rs.rss_bytes(); log(f"analysis done {analysis_s:.0f} s")
        srcs = sc.sources(); arrays = s3.archive_auto(res, run, srcs); wins_n = len(c["windows"]); nb = arrays["coef"].shape[4]
        t0 = time.time(); Fcomp, clos = component_bold_n(sc, c, p, np.asarray(arrays["bold_mu"], float), np.asarray(arrays["bold_status"]), arrays["coef"]); comp_s = time.time() - t0
        log(f"component BOLD done {comp_s:.0f} s, closure pass {clos['pass']}")
        expected = s3.expected_schema_auto(N, wins_n, nb, int(arrays["crossing_times"].size)); expected["raw_sources"] = {"shape": [len(srcs), 1], "dtype": "float64"}
        qf = np.zeros((N, 8)); Qf = run["Q_final"]; qf[:, :Qf.shape[1]] = Qf; dg = run["diag"]
        extra = dict(fc_final=run["fc_final"], q_final=qf, nnegdeliv=run["nnegdeliv"].astype(float), nnegdeliv_total=run["nnegtot"].astype(float), nneg_onset=run["nneg_onset"].astype(float), c_last=run["c_last"],
                     onset_t=np.array(dg["t_end"]), onset_env_mean=np.array(dg["env_mean"]), onset_rate_mean=np.array(dg["rate_mean"]), onset_a=np.array(dg["a_end"]), onset_neg=np.array(dg["neg"], float),
                     cf_coef=cf["cf_coef"], cf_power=cf["cf_power"], cf_flag=cf["cf_flag"], cf_mu=cf["cf_mu"], cf_status=cf["cf_status"], drive_cf_power=cf["drive_cf_power"],
                     cn_coef=cf["cn_coef"], cn_power=cf["cn_power"], cn_flag=cf["cn_flag"], cn_mu=cf["cn_mu"], cn_status=cf["cn_status"],
                     bandpow=sp["bandpow"], xpow=sp["xpow"], env_bandpow=sp["env_bandpow"], env_coef=sp["env_coef"], env_power=sp["env_power"], env_mean=sp["env_mean"],
                     sender_delivered_min=deliv_min, fast_bandpow=fsp["bandpow"], fast_fullpow=fsp["fullpow"], fast_segvar=fsp["segvar"], fast_nseg=fsp["nseg"].astype(float), y_quant_max=sc.qmax.copy(),
                     c_samples_idx=run["c_samples_idx"].astype(float), c_samples=run["c_samples"], dmin_onset=run["dmin_onset"], bold_component_coef=Fcomp, sender_delivered_min_window=deliv_min_win,
                     beat_pa=dem["stats"]["pa"], beat_pc=dem["stats"]["pc"], beat_fa=dem["stats"]["fa"], beat_fc=dem["stats"]["fc"], beat_iso_rep=dem["stats"]["iso_rep"], beat_iso_imp=dem["stats"]["iso_imp"],
                     beat_iso_ppos=dem["stats"]["iso_ppos"], beat_iso_pneg=dem["stats"]["iso_pneg"], beat_iso_s=dem["stats"]["iso_s"], beat_x_rep_s=dem["stats"]["x_rep_s"], beat_x_imp_s=dem["stats"]["x_imp_s"],
                     beat_coh_rep_s=dem["stats"]["coh_rep_s"], beat_coh_imp_s=dem["stats"]["coh_imp_s"], beat_floor_c=dem["floor_c"], beat_floor_a=dem["floor_a"], beat_floor_s=dem["floor_s"], beat_floor_sC=dem["floor_sC"], beat_floor_s_band=floor_s_band, beat_floor_sC_band=floor_sC_band, beat_hmax_band=hb, beat_iso_sC=dem["stats"]["iso_sC"], beat_iso_x=dem["stats"]["iso_x"], beat_var_C=dem["var_C"], beat_var_r=dem["var_r"])
        overlap = set(extra).intersection(arrays)
        if overlap:
            raise RuntimeError(f"extra diagnostics overwrite existing archive fields: {sorted(overlap)}")
        for kk, vv in extra.items():
            arrays[kk] = vv; expected[kk] = {"shape": list(vv.shape), "dtype": str(vv.dtype)}
        ident = dict(case=cid, release=c["release"], block=c.get("block", f"fit_{BLOCK}"), x0_sha=c["x0_sha"], chart_sha=c.get("chart_sha"), setting=None, variant=c.get("variant"), W_sha=c.get("W_sha"))
        neg = dict(total=int(run["nnegtot"].sum()), onset_phase=int(run["nneg_onset"].sum()), retained=int(run["nneg_retained"].sum()), per_window=run["nnegdeliv"].sum(1).tolist())
        meta = dict(case=c, pins=p0, threads=threads, raw_sources=srcs, scratch_provenance=sc.provenance, carrier_reasons=res["carrier_reason_text"], bold_reasons=res["bold_reason"], mu_eff=res["mu_eff"],
                    common_normalization_source=(native_id if mu_common is not None else None), negative_delivered_rate_samples=neg, c_witness=cw,
                    sender_delivered_min="(node,): minimum of the delivered sender rate m + y over the retained interval; sender_delivered_min_window (window, node); dmin_onset (node,): over absolute 0 to t_retain0 at every post-step; delivered_min retains the standard (window plus normalization, node) minimum total input p + C",
                    component_bold_closure=clos, bold_component_coef="(component, window, node, bin): production primary-band coefficients of the native-cadence linear BOLD of component 0, the local input (270 r_f + p)/mu - 1, and component 1, the incoming input C_f/mu, under the archived total normalization mu, full-record zero-state integration at 0.5 ms; they sum to coef[2, w, 0] when closure passes",
                    demod=dict(file=dem["path"], sha256=dem["sha256"], provenance=dem["provenance"], diagnostic_windows=c["demod"]["diag_windows_abs"], n_per_window=dem["stats"]["n"], sensitivity=dem["sensitivity"],
                               fields="beat_* (window, node): pa, pc mean |a|^2/2, |c|^2/2; fa, fc mean carrier frequency; iso_rep, iso_imp, iso_s ISO powers of Re p, Im p, s; iso_ppos, iso_pneg two-sided ISO powers of p; x_rep_s, x_imp_s band cross terms with s; coh_* |x| / sqrt(product); floor_c, floor_a (node,) = 2 stop^2 var bound on mean |c|^2, |a|^2 from out-of-band content; floor_s, floor_sC = stop^2 var bounds on the powers of s, sC; floor_s_band, floor_sC_band (window, node) = sum over the Welch bands of band power times the squared maximum composite leakage amplitude in the band's part above 8 Hz (beat_hmax_band) plus the power above 200 Hz times stop^2; iso_sC, iso_x ISO powers of sC and of the drive low-pass 270 s + sC (the resolution-safe ISO measures: the production long-window Hann estimate subtracts a rectangular window mean, whose carrier-induced error enters bins 0 and 1); var_C, var_r record variances"),
                    fast_spectra=dict(signals=fsp["signals"], bands_hz=[list(b) for b in BEAT_BANDS], nperseg=fsp["nperseg"], noverlap=fsp["noverlap"], f_res_hz=fsp["f_res_hz"],
                                      desc="fast_bandpow (window, signal, band, node) and fast_fullpow (window, signal, node): mean one-sided Welch density integrated over the band or the full range, variance units; fast_segvar: mean variance of the constant-detrended 4-s segments; 0.25-Hz resolution, not an estimator of 0.01-0.1-Hz power (use bandpow)"),
                    spectra=dict(bandpow="(window, signal, band, node): long-window Hann-periodogram power; signals rate r_f, local 270 r_f + p, incoming C_f, drive X at 0.5 ms; bands [0, 0.01), [0.01, 0.1), [0.1, 1), [1, 5) Hz",
                                 xpow="(window, pair, band, node): complex band integrals of conj(Y_a) Y_b; pairs " + str([(q2.SPEC_SIGNALS[a_], q2.SPEC_SIGNALS[b_]) for a_, b_ in q2.SPEC_PAIRS]),
                                 envelope="as in r1_q2onset"),
                    onset_diagnostics="as in r1_q2onset", c_samples="kernel float64 C at the last step of every retained 10-s segment (c_samples_idx: retained sample index)", time_convention=c["onset"]["time_convention"])
        emeta = dict(case=c, pins=p0); st = dict(alloc=0); base, rec = s3.save_record(out_dir, cid, arrays, expected, ident, meta, emeta, srcs, st)
        scratch_bytes = sc.bytes(); sig_checks = q2.export_signals_q2(os.path.join(out_dir, "signals", cid), c, S["net"], p, G, m, sc, arrays, cf, t05, gidx, ex_masks, exn, sp["env_slow_0p1s"])
        rss_phase["export"] = rs.rss_bytes()
        rs.retire(base, ident, expected, emeta, scratch_root=rc.SCRATCH)
        out = dict(status="ok", id=cid, arm=arm, run_s=run_s, demod_s=demod_s, fast_s=fast_s, component_bold_s=comp_s, component_bold_closure=clos, analysis_s=analysis_s, wall_s=time.time() - t_all, archive_bytes=st["alloc"], scratch_bytes=scratch_bytes, peak_rss_bytes=rs.rss_bytes(),
                   rss_after_phase_bytes=rss_phase, scratch_provenance=sc.provenance, n_steps=run["n_steps"], npz_sha256=rec["npz_sha256"], c_witness=cw,
                   bold_unassessed_nodes=int(np.sum(arrays["bold_status"] == 2)), physical_ok_nodes=int(np.sum(arrays["physical_ok"])), carrier_assessed=int(np.sum(arrays["carrier_status"] == 0)),
                   negative_delivered_rate_samples=neg, delivered_min=dict(min=float(deliv_min.min()), median=float(np.median(deliv_min)), n_negative_nodes=int(np.sum(deliv_min < 0))),
                   common_normalization=(mu_common is not None), threads=threads, signal_export=sig_checks, demod=dict(file=dem["path"], sha256=dem["sha256"], response=dem["provenance"]["response"], sensitivity=dem["sensitivity"]),
                   onset_delivered_min=float(run["dmin_onset"].min()), window_delivered_min=deliv_min_win.min(1).tolist(),
                   s_iso_over_slow_spectra_rate=dict(median=float(np.median(dem["stats"]["iso_s"] / sp["bandpow"][:, 0, 1])), min=float(np.min(dem["stats"]["iso_s"] / sp["bandpow"][:, 0, 1])),
                                                     max=float(np.max(dem["stats"]["iso_s"] / sp["bandpow"][:, 0, 1])), note="ISO power of s (20 Hz, guarded window) over the production 0.01-0.1-Hz rate power (5-Hz filtered rate, full window)"))
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(),
                   scratch_kept=[pth for pth in getattr(sc, "paths", {}).values() if os.path.exists(pth)] if sc is not None else [])
    with open(res_path, "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    print(json.dumps({k: v for k, v in out.items() if k != "traceback"}, default=str))
    return out


# ------------------------------------------------------------------ checks -------------------------------------------


# ------------------------------------------------------------------ cases ----------------------------------------------
def beat_cases(S=None, shadow_end=fq.SHADOW_END, ramp_end=fq.RAMP_END, t_total=fq.T_TOTAL, retain=fq.RETAIN, win_abs=fq.WIN_ABS, norm_abs=fq.NORM_ABS, ics=(1402, 1401), guard_s=2.0):        # IC 1402 (primary) first
    cases, S, ch, ics_ = qcomp.comp_cases(S, shadow_end, ramp_end, t_total, retain, win_abs, norm_abs, ics)        # complementary identities; native is the template
    tmpl = {(c["ic"], c["filter"]["arm"]): c for c in cases}; out = []
    for ic in ics:
        for arm in ARM_ORDER:
            c = json.loads(json.dumps(tmpl[(ic, "native")], default=str)); lp_id = c["id"]
            c["id"] = c["id"].replace("q2cnative", f"{PREFIX}{arm}"); c["variant"] = f"{PREFIX}{arm}"; c["id_prefix"] = PREFIX; c["block"] = f"fit_{BLOCK}"
            c.update(variant_desc=ARMS[arm]["desc"] + "; gradual onset", spec=SPEC, spec_notes=[SPEC_NOTE], task="block N: carrier dependence at native PING+", release=None)
            c["filter"] = dict(arm=arm, kind=ARMS[arm]["kind"], n_states=ARMS[arm]["ns"], pole_hz=fq.POLE_HZ, wc_rad_s=float(fq.WC), f0_hz=F0_HZ, w0_rad_s=float(W0), gamma_rad_s=float(GAM),
                               sections="kind 0 exact bypass; kind 2 one all-pass, kind 3 two notch second-order sections q' = z, z' = w0^2 (v - q) - g z, output v - 2 g z / w0^2 (all-pass) or v - g z / w0^2 (notch); no L4; wc_rad_s is carried for record validation only",
                               initialization="each second-order section at q = d(0), z = 0", clocks="physical seconds", integration="joint RK4 with the neural states at all four stages",
                               replay_of=(lp_id if arm == "native" else None))
            c["fast_measurement"] = dict(c["fast_measurement"], bands_hz=[list(b) for b in BEAT_BANDS])
            t_ret = c["onset"]["t_retain0"]; dw = [[lo + t_ret + guard_s, hi + t_ret - guard_s] for lo, hi in c["windows"]]
            c["demod"] = dict(f0_hz=F0_HZ, rate_hz=FS / (D1 * D2), pass_hz=PASS_HZ, stop_hz=STOP_HZ, att_design_db=ATT_DB, att_required_db=ATT_REQ_DB, decimation=[D1, D2], diag_windows_abs=dw, guard_s=guard_s,
                              signals="a = 2 LP[(r - <r>) e^{-i w0 t}], c = 2 LP[(C - <C>) e^{-i w0 t}], s = LP[r - <r>]; C = G W y from the raw delivered deviation before the observation filter")
            out.append(c)
    return out, S, ch, ics_


# ------------------------------------------------------------------ checks ---------------------------------------------
def _same(a, b, fields, mem=("r", "zp", "raw", "c", "y")):
    r = {f: bool(np.array_equal(a[f], b[f])) for f in fields}; r.update({f"mem_{k}": bool(np.array_equal(a["mem"][k], b["mem"][k])) for k in mem}); r["pass"] = all(r.values()); return r


def checks_main():
    S = s3.setup(); N = S["net"]["N"]; dt = s3b.DT; W = np.asarray(S["net"]["W"], float); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, checks={})
    _, S, ch, ics = q2.q2_cases(S); x0 = ics[1401][0]; P = S["parent"]; p = rv.inputs_general(P["I"], 1, q2.BOV_Q2, q2.G_Q2, P["m"], S["net"])["p"]; m = P["m"]
    mv = np.broadcast_to(np.asarray(m, float), (N,)); modal = (ch["x_star"], ch["p"]); csr = S["net"]["csr"]; G = q2.G_Q2; T = 1.0; wins = ((0.25, 0.75),); ck = rc.steps(0.5, dt)
    F = ("final", "Q_final", "filter_final", "fc_final", "c_last")
    # 1. native identity: the native arm in this kernel is bitwise the frozen r1_q2fast native path (shadow, mid-ramp, full) and r1_q2's native arm
    for tag, tabs in (("shadow", 0.0), ("mid_ramp", 450.0), ("full", 1000.0)):
        a_ = fq.run_native_fast(x0, fq.q_init_fast(x0, m, "native"), p, G, m, dt, T, csr, "native", modal, tabs, 400.0, 600.0, windows=wins, chunk=ck)
        b_ = run_native_beat(x0, q_init_beat(x0, m, "native"), p, G, m, dt, T, csr, "native", modal, tabs, 400.0, 600.0, windows=wins, chunk=ck)
        r_ = _same(a_, b_, F); r_["acc_equal"] = all(bool(np.array_equal(a_["acc"][k], b_["acc"][k])) for k in a_["acc"]); out["checks"][f"native_bitwise_frozen_fast_{tag}"] = dict(r_, pass_=r_["pass"] and r_["acc_equal"])
    # 2. shadow: every arm's neural trajectory bitwise native (r1_q2), filter states tracking
    nat = q2.run_native_q2(x0, q2.q_init(x0, m, 0), p, G, m, dt, T, csr, "native", modal, windows=wins, chunk=ck)
    for arm in ("nallp", "nnotch"):
        o0 = run_native_beat(x0, q_init_beat(x0, m, arm), p, G, m, dt, T, csr, arm, modal, 0.0, 400.0, 600.0, windows=wins, chunk=ck)
        sh = {k_: bool(np.array_equal(nat[k_], o0[k_])) for k_ in ("final", "filter_final", "fc_final", "c_last")}; sh.update({k_: bool(np.array_equal(nat["mem"][k_], o0["mem"][k_])) for k_ in ("r", "zp", "raw", "c")})
        sh["y_is_native_deviation"] = bool(np.array_equal(o0["mem"]["y"], o0["mem"]["raw"] - mv[:, None])); sh["states_track"] = bool(not np.array_equal(o0["Q_final"], q_init_beat(x0, m, arm)))
        sh["pass"] = all(sh.values()); out["checks"][f"{arm}_shadow_bitwise_native"] = sh
    # 3. executable section responses at dt against the analytic transfers; constants preserved bitwise; analytic phase match
    resp = {}
    for arm in ARM_ORDER:
        rows = []
        for f in (0.01, 0.05, 0.1, 1.0, 5.0, 10.0, 20.0, 30.0, 35.0, 40.041, 40.2, 40.8, 41.3, 45.0, 50.0, 60.0, 80.6, 81.6, 82.6, 120.0, 200.0):
            t_set = 5.0; t_fit = max(3.0 / f, 1.0); y = _filter_sine_beat(1.0, f, 0.0, t_set + t_fit, dt, ARMS[arm]["kind"], ARMS[arm]["ns"], fq.WC, W0SQ, GAM); t = dt * np.arange(1, y.size + 1); sel = t > t_set
            Hm = q2.fit_sine(y[sel], t[sel], f); Ha = complex(transfer(f, arm)); rows.append(dict(f_hz=f, measured=[Hm.real, Hm.imag], analytic=[Ha.real, Ha.imag], abs_err=abs(Hm - Ha), analytic_power=abs(Ha) ** 2))
        cst = bool(np.array_equal(_filter_sine_beat(0.0, 1.0, 0.3, 5.0, dt, ARMS[arm]["kind"], ARMS[arm]["ns"], fq.WC, W0SQ, GAM), np.full(rc.steps(5.0, dt), 0.3)))
        resp[arm] = dict(rows=rows, max_abs_err=max(r["abs_err"] for r in rows), constant_bitwise=cst)
    fx = np.unique(np.r_[np.geomspace(1e-3, 2000, 40001), 40.041, 40.2, 40.8, 41.3]); Rn = transfer(fx, "nnotch") / transfer(fx, "nallp")
    band = lambda lo, hi: (fx >= lo) & (fx <= hi); P2 = np.abs(transfer(fx, "nnotch")) ** 2
    resp["analytic"] = dict(ratio_imag_max=float(np.max(np.abs(Rn.imag))), ratio_real_min=float(Rn.real.min()), iso_retention_power_min=float(P2[band(0.01, 0.1)].min()),
                            iso_allpass_phase_deg_max=float(np.degrees(np.max(np.abs(np.angle(transfer(fx[band(0.01, 0.1)], "nallp")))))), iso_notch_phase_deg_max=float(np.degrees(np.max(np.abs(np.angle(transfer(fx[band(0.01, 0.1)], "nnotch")))))),
                            carrier_rejection_power_max_40p04_41p3=float(P2[band(40.04, 41.3)].max()), rejection_power_at=dict({f"{f:g}": float(np.abs(transfer(f, "nnotch")) ** 2) for f in (5.0, 10.0, 20.0, 25.0, 30.0, 35.0, 38.0, 43.0, 45.0, 50.0, 60.0, 80.6, 81.6, 82.6, 122.4)}),
                            band_power_min_max={f"{lo:g}-{hi:g}": [float(P2[band(lo, hi)].min()), float(P2[band(lo, hi)].max())] for lo, hi in ((1, 10), (10, 25), (25, 37.3), (44.3, 60), (60, 120), (120, 200))},
                            allpass_gain_err_max=float(np.max(np.abs(np.abs(transfer(fx, "nallp")) - 1))), extra_group_delay_dc_s=float(2 * GAM / W0SQ))
    an = resp["analytic"]
    # without the preceding L4 the 40.8-Hz sections run at unit gain near the carrier, so the RK4 discretization error at the
    # production step is visible (about 1.2e-6); its fourth-order convergence under step halving identifies it (tolerance 2e-6)
    conv = {}
    for arm in ("nallp", "nnotch"):
        e = []
        for h in (dt, dt / 2, dt / 4):
            ee = []
            for f in (40.8, 45.0, 200.0):
                y = _filter_sine_beat(1.0, f, 0.0, 6.0, h, ARMS[arm]["kind"], ARMS[arm]["ns"], fq.WC, W0SQ, GAM); t = h * np.arange(1, y.size + 1); sel = t > 5.0
                ee.append(abs(q2.fit_sine(y[sel], t[sel], f) - complex(transfer(f, arm))))
            e.append(max(ee))
        conv[arm] = dict(max_err_dt_dt2_dt4=e, ratios=[e[0] / e[1], e[1] / e[2]])
    resp["rk4_convergence"] = conv
    resp["pass_"] = bool(all(resp[a]["max_abs_err"] < 2e-6 and resp[a]["constant_bitwise"] for a in ARM_ORDER) and an["ratio_imag_max"] < 1e-12 and an["ratio_real_min"] >= 0
                         and an["iso_retention_power_min"] > 0.9999 and an["allpass_gain_err_max"] < 1e-12 and all(min(v["ratios"]) > 12 for v in conv.values()))
    out["checks"]["section_response_phase_constants"] = resp
    # 4. delivered witness, mid-ramp and full: field C equals G W y rebuilt from the final state; y record last column equals it; arms differ from native
    base_full = run_native_beat(x0, q_init_beat(x0, m, "native"), p, G, m, dt, T, csr, "native", modal, 1000.0, 400.0, 600.0, chunk=ck)
    for arm in ("nallp", "nnotch"):
        rows = {}
        for tag, tabs in (("mid_ramp", 500.0), ("full", 1000.0)):
            o = run_native_beat(x0, q_init_beat(x0, m, arm), p, G, m, dt, T, csr, arm, modal, tabs, 400.0, 600.0, chunk=ck)
            a_f = np.array([nk._sender(1, o["final"][i]) for i in range(N)]); u = a_f - mv; yf = np.empty(N); dq = np.empty((N, ARMS[arm]["ns"])); _beat_filter(u, o["Q_final"], ARMS[arm]["kind"], fq.WC, W0SQ, GAM, yf, dq)
            al = float(_ramp(tabs + T, 400.0, 600.0)); yy = (1 - al) * u + al * yf; cc = G * (W @ yy)
            rows[tag] = dict(a=al, c_rel=float(np.max(np.abs(cc - o["c_last"])) / np.max(np.abs(cc))), y_last_equal=bool(np.array_equal(o["mem"]["y"][:, -1], yy)), negative_delivered=int(o["acc"]["nnegtot"].sum()),
                             dmin=float(o["acc"]["dmin"].min()), dmin_matches_y_record=bool(np.array_equal(o["acc"]["dmin"], (mv[:, None] + o["mem"]["y"]).min(1))),
                             differs_from_native=(bool(not np.array_equal(o["final"], base_full["final"])) if tag == "full" else None))
        rows["pass_"] = bool(all(r["c_rel"] < 1e-12 and r["y_last_equal"] and r["dmin_matches_y_record"] for r in rows.values() if isinstance(r, dict)) and rows["full"]["differs_from_native"])
        out["checks"][f"{arm}_delivered_witness"] = rows
    # 5. segmentation bitwise mid-ramp (nnotch, the largest state)
    Qi = q_init_beat(x0, m, "nnotch"); ck2 = rc.steps(0.25, dt)
    a1 = run_native_beat(x0, Qi, p, G, m, dt, 1.0, csr, "nnotch", modal, 450.0, 400.0, 600.0, chunk=ck2)
    b1 = run_native_beat(x0, Qi, p, G, m, dt, 0.5, csr, "nnotch", modal, 450.0, 400.0, 600.0, chunk=ck2)
    b2 = run_native_beat(b1["final"], b1["Q_final"], p, G, m, dt, 0.5, csr, "nnotch", modal, 450.5, 400.0, 600.0, fst=b1["filter_final"], fc=b1["fc_final"], chunk=ck2)
    seg = dict(final=bool(np.array_equal(a1["final"], b2["final"])), Q=bool(np.array_equal(a1["Q_final"], b2["Q_final"])), y=bool(np.array_equal(a1["mem"]["y"], np.concatenate([b1["mem"]["y"], b2["mem"]["y"]], 1))),
               dmin=bool(np.array_equal(a1["acc"]["dmin"], np.minimum(b1["acc"]["dmin"], b2["acc"]["dmin"]))))
    seg["pass"] = all(seg.values()); out["checks"]["segmentation_bitwise_mid_ramp"] = seg
    # 6. Welch with the added band: the first five bands equal r1_q2fast.fast_spectra bitwise; the carrier band equals scipy.signal.welch
    from scipy.signal import welch
    rng = np.random.default_rng(7); n = rc.steps(30.0, dt); X = rng.standard_normal((3, n)) + np.sin(2 * np.pi * F0_HZ * dt * np.arange(n))[None, :]
    class _S:
        maps = dict(raw=X)
    cfx = dict(dt=dt, windows=[[1.0, 15.0], [15.0, 30.0]]); sig = dict(x=lambda i0, i1: X[:, i0:i1])
    mine = beat_spectra(_S, cfx, 1.0, np.eye(3), sig, chunk_segments=3); ref5 = fq.fast_spectra(_S, cfx, 1.0, np.eye(3), sig, chunk_segments=3); nseg, starts = fq.welch_layout(cfx, n); errs = []
    for w, st in enumerate(starts):
        f, Pw = welch(X[:, st[0]:st[-1] + nseg], fs=1 / dt, window="hann", nperseg=nseg, noverlap=nseg // 2, detrend="constant", scaling="density", axis=-1); df = f[1] - f[0]
        rr = Pw[:, (f >= BEAT_BANDS[5][0]) & (f < BEAT_BANDS[5][1])].sum(1) * df; errs.append(float(np.max(np.abs(mine["bandpow"][w, 0, 5] - rr) / rr)))
    out["checks"]["welch_bands"] = dict(first_five_bitwise=bool(np.array_equal(mine["bandpow"][:, :, :5], ref5["bandpow"])), carrier_band_rel_err=max(errs),
                                         pass_=bool(np.array_equal(mine["bandpow"][:, :, :5], ref5["bandpow"]) and max(errs) < 1e-12))
    # 7. demodulation: response, chunked = direct, two-tone witness, measurement floor
    out["checks"]["demodulation"] = demod_checks()
    # 8. cases: six, identities equal the complementary low-pass cases, guard covers the filter half-support
    cases, _, _, _ = beat_cases(S); comp = {(c["ic"], c["filter"]["arm"]): c for c in qcomp.comp_cases(S)[0]}; lp = design_lp()
    keys = ("x0_sha", "chart_sha", "p_sha", "W_sha", "G", "alpha", "beta", "dt", "T", "windows", "norm", "onset")
    same_id = [all(json.dumps(c[k], sort_keys=True, default=str) == json.dumps(comp[(c["ic"], "native")][k], sort_keys=True, default=str) for k in keys) for c in cases]
    out["checks"]["cases"] = dict(n=len(cases), ids=[c["id"] for c in cases], identities_equal_comp_native=same_id, guard_s=cases[0]["demod"]["guard_s"], half_support_s=lp["response"]["half_support_s"],
                                  diag_windows=cases[0]["demod"]["diag_windows_abs"], pass_=bool(len(cases) == 4 and all(same_id) and lp["response"]["half_support_s"] < cases[0]["demod"]["guard_s"]))
    out["pass_all"] = bool(all(v.get("pass", v.get("pass_", False)) for v in out["checks"].values()))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "checks.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps({k: v.get("pass", v.get("pass_")) for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"])
    return out


def demod_checks():
    lp = design_lp(); rsp = lp["response"]; dt = s3b.DT; n = rc.steps(120.0, dt); t_ret = 600.0; t_of = lambda k: t_ret + (np.asarray(k, float) + 1.0) * dt; tt = t_of(np.arange(n)); N = 2
    A1, A2, f1, f2, ph1, ph2 = 1.0, 0.5, F0_HZ + 0.05, F0_HZ, 0.7, -1.1          # shifted-center witness
    r = (1.0 + 5.0 * np.cos(2 * np.pi * 0.05 * tt) + A1 * np.cos(2 * np.pi * f1 * tt + ph1) + 3.0 * np.cos(2 * np.pi * 25.0 * tt) + 2.0 * np.cos(2 * np.pi * 80.6 * tt))
    C = (4.0 + 3.0 * np.cos(2 * np.pi * 0.075 * tt) + A2 * np.cos(2 * np.pi * f2 * tt + ph2) + np.cos(2 * np.pi * 60.0 * tt))
    Cfloor = 4.0 + 3.0 * np.cos(2 * np.pi * 0.075 * tt) + np.cos(2 * np.pi * 60.0 * tt) + 2.0 * np.cos(2 * np.pi * 25.0 * tt)       # no carrier: the floor witness
    R2 = np.stack([r, r]); C2 = np.stack([C, Cfloor])
    D = demod_stream(lambda i0, i1: R2[:, i0:i1], lambda i0, i1: C2[:, i0:i1], n, t_of, lp["A"], lp["B"], N, chunk_out=777)
    Dbig = demod_stream(lambda i0, i1: R2[:, i0:i1], lambda i0, i1: C2[:, i0:i1], n, t_of, lp["A"], lp["B"], N, chunk_out=10 ** 9)
    # direct: full convolution of the demodulated signal, then decimation, independent of the streaming indexing
    ph = 2.0 * np.exp(-2j * np.pi * ((F0_HZ * tt) % 1.0)); xr = (r - r.mean()) * ph
    yA = np.convolve(xr, lp["A"])[lp["A"].size - 1:n][::D1]; yB = np.convolve(yA, lp["B"])[lp["B"].size - 1:yA.size][::D2]
    chunk_err = float(np.max(np.abs(D["a"][0] - Dbig["a"][0]))); direct_err = float(np.max(np.abs(D["a"][0][:yB.size] - yB[:D["a"].shape[1]])))
    t = D["t"]; ok = (t > t[0] + 1.0) & (t < t[-1] - 1.0)
    ea = A1 * np.exp(1j * (2 * np.pi * (f1 - F0_HZ) * t + ph1)); ec = A2 * np.exp(1j * (2 * np.pi * (f2 - F0_HZ) * t + ph2))
    pp = D["a"][0] * np.conj(D["c"][0]); ep = ea * np.conj(ec); dtt = t[1] - t[0]
    fb = float(np.mean(np.diff(np.unwrap(np.angle(pp[ok])))) / (2 * np.pi * dtt))
    s_exp = 5.0 * np.cos(2 * np.pi * 0.05 * t) - (r.mean() - 1.0)
    floor_meas = float(np.mean(np.abs(D["c"][1][ok]) ** 2)); floor_bound = float(2.0 * rsp["stop_amp_max"] ** 2 * D["var_C"][1])
    out = dict(response=rsp, chunked_vs_single_max_abs=chunk_err, chunked_vs_direct_convolution_max_abs=direct_err,
               a_rel_err_max=float(np.max(np.abs(D["a"][0][ok] - ea[ok])) / A1), c_rel_err_max=float(np.max(np.abs(D["c"][0][ok] - ec[ok])) / A2), beat_rel_err_max=float(np.max(np.abs(pp[ok] - ep[ok])) / (A1 * A2)),
               beat_frequency_hz=fb, beat_frequency_expected_hz=f1 - f2, s_abs_err_max=float(np.max(np.abs(D["s"][0][ok] - s_exp[ok]))), s_imag_max=D["s_imag_max"],
               contamination_bound_rel=float(rsp["stop_amp_max"] * (5.0 + 3.0 + 2.0 + 1.0) / A1 + rsp["pass_err_max"]),
               floor_no_carrier_mean_abs_c2=floor_meas, floor_bound_2_stop2_var=floor_bound, floor_within_bound=bool(floor_meas <= floor_bound),
               floor_vs_carrier=float(floor_meas / (A2 ** 2)))
    out["pass_"] = bool(rsp["stop_db"] >= ATT_REQ_DB and rsp["pass_err_max"] < 1e-5 and chunk_err == 0.0 and direct_err < 1e-12 and out["a_rel_err_max"] < 2e-5 and out["c_rel_err_max"] < 2e-5
                        and out["beat_rel_err_max"] < 4e-5 and abs(fb - (f1 - f2)) < 1e-6 and out["s_abs_err_max"] < 1e-4 and out["floor_within_bound"])
    return out


# ------------------------------------------------------------------ plan, fixture, run ----------------------------------
def plan_main():
    qcomp.write_means(); cases, S, ch, ics = beat_cases(); os.makedirs(OUT, exist_ok=True)
    man = dict(spec=SPEC, note=SPEC_NOTE, task="beating block", release=None, onset=cases[0]["onset"], arms=ARMS, f0_hz=F0_HZ, w0_rad_s=W0, gamma_rad_s=GAM, demod=cases[0]["demod"],
               fast_measurement=cases[0]["fast_measurement"], y_record_dtype=np.dtype(fq.REC_DTYPE).name, workers=1, hours_ceiling=HOURS_CEILING, rss_ceiling_gb=RSS_CEILING_GB, record_s_estimate=RECORD_S_EST,
               common_normalization="bold_mu of the complementary native record of the IC (notes/2026-10-22_klaus_comp/records)",
               cases=[dict(id=c["id"], arm=c["filter"]["arm"], ic=c["ic"], x0_sha=c["x0_sha"], chart_sha=c["chart_sha"], p_sha=c["p_sha"], W_sha=c["W_sha"], replay_of=c["filter"]["replay_of"]) for c in cases])
    with open(os.path.join(OUT, "queue.json"), "w") as fh:
        json.dump(dict(manifest=man, queue=cases), fh, indent=1, default=str)
    verify_queue(cases); print(json.dumps(man["cases"], indent=1)); print("queue verified"); return cases


def verify_queue(cases):
    fresh, _, _, _ = beat_cases()
    if len(cases) != 4 or any(json.dumps(a, sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(b, default=str)), sort_keys=True) for a, b in zip(cases, fresh)):
        raise RuntimeError("queue differs from the rebuilt four cases")
    return True


def fixture_main():
    """Compressed three-arm fixture at both ICs outside the project (shadow 40 s, ramp 40-60 s, total 300 s, retained 240 s, windows
    [100, 200) and [200, 300) s absolute; diagnostic windows guarded by 2 s), full worker path including demodulation, one process per
    record under the RSS monitor."""
    fix = os.path.join(rc.SCRATCH, "fixture_q2natc"); os.makedirs(os.path.join(fix, "cases"), exist_ok=True)
    cases, _, _, _ = beat_cases(shadow_end=40.0, ramp_end=60.0, t_total=300.0, retain=240.0, win_abs=((100.0, 200.0), (200.0, 300.0)), norm_abs=(100.0, 300.0))
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1"); rows = []
    for c in cases:
        cp = os.path.join(fix, "cases", c["id"] + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str); t0 = time.time()
        pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record_fixture", cp, fix], cwd=HERE, env=env); rss = 0.0
        while pr.poll() is None:
            time.sleep(1); r = q2._rss_gb(pr.pid); rss = max(rss, r) if np.isfinite(r) else rss
        res = json.load(open(os.path.join(fix, "results", c["id"] + ".json")))
        row = {k: res.get(k) for k in ("id", "arm", "status", "error", "run_s", "demod_s", "fast_s", "analysis_s", "wall_s", "rss_after_phase_bytes", "scratch_bytes", "c_witness", "negative_delivered_rate_samples",
                                       "delivered_min", "onset_delivered_min", "window_delivered_min", "common_normalization", "demod", "component_bold_s", "component_bold_closure")}
        row.update(ic=c["ic"], rss_monitor_max_gb=rss, monitor_wall_s=time.time() - t0)
        if res["status"] != "ok":
            row["traceback"] = res.get("traceback", "")[-3000:]; rows.append(row); break
        z = np.load(os.path.join(fix, "records", c["id"] + ".npz")); st = []
        for w in range(2):
            cs = z["carrier_status"][w] == 0
            st.append(dict(rate_slow_median=float(np.median(z["bandpow"][w, 0, 1])), incoming_slow_median=float(np.median(z["bandpow"][w, 2, 1])), env_slow_median=float(np.median(z["env_bandpow"][w, 1])),
                           carrier_median=float(np.median(z["f_cross"][w][cs])) if cs.any() else None, carrier_assessed=int(cs.sum()), kuramoto_valid=float(z["kuramoto"][w][1]), phase_valid=int(z["phase_valid"][w].sum()),
                           rate_rms_median=float(np.median(z["rate_window"][w, :, 1])), fast_C_band_medians=np.median(z["fast_bandpow"][w, 2], axis=1).tolist(),
                           beat_pc_median=float(np.median(z["beat_pc"][w])), beat_pa_median=float(np.median(z["beat_pa"][w])), beat_floor_c_median=float(np.median(z["beat_floor_c"])),
                           beat_pc_over_floor_min=float(np.min(2 * z["beat_pc"][w] / z["beat_floor_c"])), beat_fa_range=[float(z["beat_fa"][w].min()), float(z["beat_fa"][w].max())],
                           beat_fc_range=[float(z["beat_fc"][w].min()), float(z["beat_fc"][w].max())], beat_iso_rep_median=float(np.median(z["beat_iso_rep"][w])), beat_iso_s_median=float(np.median(z["beat_iso_s"][w])),
                           beat_coh_rep_s_median=float(np.nanmedian(z["beat_coh_rep_s"][w])), beat_iso_s_over_floor_s_min=float(np.min(z["beat_iso_s"][w] / z["beat_floor_s"])), beat_iso_s_over_floor_s_band_min=float(np.min(z["beat_iso_s"][w] / z["beat_floor_s_band"][w])),
                           beat_iso_sC_over_floor_sC_band_min=float(np.min(z["beat_iso_sC"][w] / z["beat_floor_sC_band"][w])),
                           beat_iso_s_over_rate_slow_median=float(np.median(z["beat_iso_s"][w] / z["bandpow"][w, 0, 1])), beat_iso_x_over_drive_slow_median=float(np.median(z["beat_iso_x"][w] / z["bandpow"][w, 3, 1])),
                           beat_iso_x_median=float(np.median(z["beat_iso_x"][w])), neg_delivered=int(z["nnegdeliv"][w].sum())))
        row["windows"] = st; rows.append(row)
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, schedule="shadow 0-40 s, ramp 40-60 s, total 300 s, retained 240 s, windows [100, 200) and [200, 300) s absolute; ICs 1401 and 1402",
               note="compressed implementation fixture, not a result: short windows, early times after the onset", rows=rows)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "fixture.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    for r in rows:
        print(r["ic"], r["arm"], r["status"], "rss", round(r["rss_monitor_max_gb"], 2), "wall", round(r.get("wall_s") or 0), "demod", round(r.get("demod_s") or 0), "neg", r.get("negative_delivered_rate_samples"), "dmin", r.get("delivered_min"))
        for w in r.get("windows", []):
            print("   slow rate", f"{w['rate_slow_median']:.3g}", "carrier", w["carrier_median"], "kur", round(w["kuramoto_valid"], 3), "C fast", [f"{x:.3g}" for x in w["fast_C_band_medians"]],
                  "pc", f"{w['beat_pc_median']:.3g}", "pc/floor min", f"{w['beat_pc_over_floor_min']:.3g}", "fc", w["beat_fc_range"],
                  "s/floor min", f"{w['beat_iso_s_over_floor_s_min']:.3g}", "s/band floor min", f"{w['beat_iso_s_over_floor_s_band_min']:.3g}", "sC/band floor min", f"{w['beat_iso_sC_over_floor_sC_band_min']:.3g}", "s/rate slow", f"{w['beat_iso_s_over_rate_slow_median']:.3g}",
                  "iso s", f"{w['beat_iso_s_median']:.3g}", "iso x", f"{w['beat_iso_x_median']:.3g}", "x/drive slow", f"{w['beat_iso_x_over_drive_slow_median']:.3g}")
    return out


def run_main(release_commit):
    """One worker, queue verified, checks required, RSS/deadline monitor, stop on failure (as r1_q2comp.run_main)."""
    cases = json.load(open(os.path.join(OUT, "queue.json")))["queue"]; verify_queue(cases)
    if not json.load(open(os.path.join(OUT, "checks.json"))).get("pass_all"):
        raise RuntimeError("checks did not pass")
    ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time(); t_end = t_open + HOURS_CEILING * 3600.0; pins = s3b.pins()
    for nm in ("r1_q2.py", "r1_q2onset.py", "r1_q2fast.py", "r1_q2comp.py", "r1_q2iso.py", "r1_q2beat.py", "r1_q2natc.py"):
        pins[f"manuscript/code/ping/{nm}"] = rc.sha(os.path.join(HERE, nm))
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=release_commit, spec=SPEC, t0=t_open, t_end=t_end, workers=1, rss_ceiling_gb=RSS_CEILING_GB, pins=pins,
               git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), queue_sha=rc.sha(os.path.join(OUT, "queue.json")), checks_sha=rc.sha(os.path.join(OUT, "checks.json")))
    os.makedirs(os.path.join(OUT, "cases"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1"); stop = None
    for c in cases:
        c = dict(c, release=release_commit); cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if os.path.exists(cp) and json.dumps(json.load(open(cp)), sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(c, default=str)), sort_keys=True):
            raise RuntimeError(f"existing case file differs from the queue: {cp}")
        json.dump(c, open(cp, "w"), indent=1, default=str)
        if stop or time.time() + RECORD_S_EST > t_end or s3b.free_gb() < s3b.MIN_FREE_GB:
            ledger.add(kind="job_skipped", job=c["id"], reason=stop or "deadline or disk"); continue
        logf = open(os.path.join(OUT, "logs", c["id"] + ".log"), "w"); t0 = time.time()
        pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record", cp], cwd=HERE, env=env, stdout=logf, stderr=subprocess.STDOUT)
        ledger.add(kind="job_start", job=c["id"], pid=pr.pid, t0=t0); rss_max = 0.0; breach = None
        while pr.poll() is None:
            time.sleep(5); r = q2._rss_gb(pr.pid); rss_max = max(rss_max, r) if np.isfinite(r) else rss_max
            if np.isfinite(r) and r > RSS_CEILING_GB:
                breach = f"rss {r:.1f} GB above the {RSS_CEILING_GB} GB ceiling"
            elif time.time() > t_end:
                breach = "deadline reached during the record"
            if breach:
                pr.terminate()
                try:
                    pr.wait(60)
                except subprocess.TimeoutExpired:
                    pr.kill(); pr.wait()
                break
        logf.close(); wall = time.time() - t0; rp = os.path.join(OUT, "results", c["id"] + ".json")
        res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"no result file, exit code {pr.returncode}")
        if breach:
            res = dict(res, status="failed", error=breach, scratch_kept=sorted(glob.glob(os.path.join(SCRATCH, c["id"] + "_*.dat"))))
        ok = res.get("status") == "ok"
        ledger.add(kind="job_done" if ok else "job_failed", job=c["id"], charged_s=wall, wall_s=wall, exit_code=pr.returncode, run_s=res.get("run_s"), demod_s=res.get("demod_s"), fast_s=res.get("fast_s"),
                   analysis_s=res.get("analysis_s"), rss_monitor_max_gb=rss_max, error=res.get("error"), scratch_kept=res.get("scratch_kept"), delivered_min=res.get("delivered_min"),
                   negative_delivered=res.get("negative_delivered_rate_samples"))
        if not ok:
            stop = f"stopped after the failure of {c['id']} (scratch preserved)"; ledger.add(kind="submissions_stopped", reason=stop)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), stopped=stop)
    sys.exit(1 if stop else 0)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        checks_main()
    elif cmd == "plan":
        plan_main()
    elif cmd == "fixture":
        fixture_main()
    elif cmd == "run":
        run_main(sys.argv[2])
    elif cmd == "record":
        r = record_beat(sys.argv[2], out_dir=OUT, scratch_root=SCRATCH); sys.exit(0 if r["status"] == "ok" else 1)
    elif cmd == "record_fixture":
        r = record_beat(sys.argv[2], out_dir=sys.argv[3], scratch_root=os.path.join(rc.SCRATCH, "fit_q2natc_fixture")); sys.exit(0 if r["status"] == "ok" else 1)
    else:
        raise SystemExit(__doc__)
