"""Block M: transmission filtering in noisy PING- (Kaiti's notes/2026-10-22_kaiti_beating/next_blocks.md, eddcdd0; K's go recorded in
STATUS.md). Prepared, not released. The selected block-4 PING- point (mu -4, alpha 1, beta/beta_H +0.5, G 427.93305437402654, c 100)
with paired seeds 4101/4102, its initial equilibrium, local input, noise parameters, 0.25-ms step and the r1_stage3b noise convention
(dW ~ N(0, dt) per region and step from PCG64(seed), sequential rows; w = sig dW/dt added to the input at all four RK4 stages; the same
w through the 5-Hz filter as the direct-drive observation). Each parcel keeps the identical noise path across arms. Transmission arms
on the sender deviation, as in the complementary block (four 5-Hz poles, r1_q2fast kinds):

    native   F = 1 (exact bypass)
    lpass    L4 = [wc/(s + wc)]^4                  delivered m + L4[d]
    hpass    1 - L4 on the fluctuation about b     delivered b + (1 - L4)[r - b], b the frozen native sender mean of the seed

Onset: native shadow through 400 s, cosine ramp 400-600 s, total 3000 s, retained 600-3000 s, windows [1000, 2000) and [2000, 3000),
normalization [1000, 3000). Staged manifest: the native pair runs first; each seed's mean sender vector over the two scored windows is
then frozen and hash-pinned, and the four filtered cases are instantiated from it. Observation X = 270 r_f + p + C_f + xi_f. Archive
analysis, counterfactual and slow spectra are the frozen ones with xi_f added to the drive; native-cadence BOLD components of the
local input, the incoming input and the direct noise under one normalization, with closure recorded. No envelope projection is declared
for this branch; no signal exports.

    ../.venv/bin/python r1_q2noisyf.py check | plan | fixture | selftest_chain | chain <release-commit> [<N-driver-pid>]
"""
import glob, json, os, subprocess, sys, time, traceback
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nodes, network_compare as nk, noise_compare as nc, sampler_nb as sn, hemodynamics as hd
import r1_core as rc, r1_observe as ro, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_fc_score_saved as fs
import r1_q2 as q2, r1_q2fast as fq, r1_q2isominus as qim
from r1_q2 import _coupling
from r1_q2onset import _ramp
from r1_q2fast import _stage_f, _fast_filter

BLOCK = "q2noisyf"; OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_noisyf"); SCRATCH = os.path.join(rc.SCRATCH, "fit_q2noisyf")
SPEC = "eddcdd0"; SPEC_NOTE = "notes/2026-10-22_kaiti_beating/next_blocks.md"; PREFIX = "q2m"
SEEDS = (4101, 4102); FILTERED = ("hpass", "lpass")
HOURS_CEILING = 2.0; RSS_CEILING_GB = 40.0; RECORD_S_EST = 760.0
SHADOW_END = 400.0; RAMP_END = 600.0; T_TOTAL = 3000.0; RETAIN = 2400.0; WIN_ABS = ((1000.0, 2000.0), (2000.0, 3000.0)); NORM_ABS = (1000.0, 3000.0)


class NoisyScratch(fq.FastScratch):
    """FastScratch plus the 5-Hz filtered direct noise x at the 0.5-ms store (r1_stage3b.FitScratch convention)."""
    def __init__(self, root, cid, N, dt, T):
        super().__init__(root, cid, N, dt, T); n = rc.steps(T, dt); self.paths["x"] = os.path.join(root, f"{cid}_x.dat")
        if os.path.exists(self.paths["x"]):
            raise FileExistsError(self.paths["x"])
        self.maps["x"] = np.memmap(self.paths["x"], dtype=float, mode="w+", shape=(N, n // rc.steps(rc.STORE_R, dt))); self.pos["x"] = 0


# ------------------------------------------------------------------ kernel and runners (from r1_q2fast, noise added) --------------
@njit(cache=True)
def native_chunk_noisyf(X, Q, par, ts, dt, nsteps, kw, tabs0, t0r, t1r, rp, ci, wv, G, m, port, gain, kind, w, bo, x0, pr, pim, coef, fst, fc,
                      er, ez, out_r, out_zp, out_raw, out_c, out_y, out_clast, wlo, whi, usum, usq, umin, umax, rmin, rmax, pvmin, pvmax, nneg, nhigh, nnegdeliv, nnegtot, rmax_bound, sig, dW, fx, out_x, dmin):
    """r1_q2fast.native_chunk_fast with the r1_stage3b noisy-kernel convention: the step-average input w_i = sig dW_i/dt is added to the
    input of region i at all four RK4 stages, and the same w_i passes through the 5-Hz filter into out_x (direct-drive observation).
    The delivered-input accumulators keep p_i + C_i without the noise; dmin is the minimum post-step delivered rate m + y."""
    N, n = X.shape; ns = Q.shape[1]
    f = np.empty(n); pn = np.empty(N); wn_ = np.empty(N); lxn = np.empty(N); a = np.empty(N); u = np.empty(N); yf = np.empty(N); y = np.empty(N); v = np.empty(N); lx = np.empty(N); last = np.empty(N)
    K1 = np.empty((N, n)); K2 = np.empty((N, n)); K3 = np.empty((N, n)); K4 = np.empty((N, n)); XP = np.empty((N, n))
    D1 = np.empty((N, ns)); D2 = np.empty((N, ns)); D3 = np.empty((N, ns)); D4 = np.empty((N, ns)); QP = np.empty((N, ns))
    h2 = 0.5 * dt; h6 = dt / 6.0
    nr = 0; nz = 0; nw = 0; nwin = wlo.size
    for jstep in range(nsteps):
        sloc = kw + jstep; t = tabs0 + jstep * dt
        for i in range(N):
            wn_[i] = sig * dW[jstep, i] / dt
            pn[i] = par[i] + wn_[i]
        _stage_f(X, Q, pn, ts, G, port, gain, m, rp, ci, wv, kind, w, bo, a, u, yf, y, v, D1, K1, f, _ramp(t, t0r, t1r))
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K1[i, k]
            for s in range(ns):
                QP[i, s] = Q[i, s] + h2 * D1[i, s]
        _stage_f(XP, QP, pn, ts, G, port, gain, m, rp, ci, wv, kind, w, bo, a, u, yf, y, v, D2, K2, f, _ramp(t + h2, t0r, t1r))
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K2[i, k]
            for s in range(ns):
                QP[i, s] = Q[i, s] + h2 * D2[i, s]
        _stage_f(XP, QP, pn, ts, G, port, gain, m, rp, ci, wv, kind, w, bo, a, u, yf, y, v, D3, K3, f, _ramp(t + h2, t0r, t1r))
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + dt * K3[i, k]
            for s in range(ns):
                QP[i, s] = Q[i, s] + dt * D3[i, s]
        _stage_f(XP, QP, pn, ts, G, port, gain, m, rp, ci, wv, kind, w, bo, a, u, yf, y, v, D4, K4, f, _ramp(t + dt, t0r, t1r))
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
        _fast_filter(u, Q, kind, w, bo, yf, D1)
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
        if jstep == nsteps - 1:
            for i in range(N):
                out_clast[i] = G * v[i]
    return 0, nr, nz, nw


def run_native_noisyf(x_init, Q_init, par, G, m, dt, T, net_csr, arm, modal, tabs0, t0r, t1r, sig, gen, fx_state=None, fst=None, fc=None, windows=(), chunk=100_000, k=rc.K, sink=None, bo=None, dW_fixed=None):
    """r1_q2fast.run_native_fast with the noisy kernel: gen draws dW ~ N(0, dt) rows sequentially per chunk as r1_stage3b.run_native_noisy
    (dW_fixed overrides for checks); also sinks x, the 5-Hz filtered direct noise, and returns fx_final and acc["dmin"]."""
    X = np.array(x_init, float).copy(); Q = np.array(Q_init, float).copy(); N = X.shape[0]
    par = np.asarray(par, float).copy(); m = np.broadcast_to(np.asarray(m, float), (N,)).copy(); kind = fq.ARMS[arm]["kind"]
    bo = np.zeros(N) if bo is None else np.asarray(bo, float).copy()
    if kind == 3 and bo.shape != (N,):
        raise ValueError("the high-pass arm needs the baseline offset b - m")
    if Q.shape != (N, fq.ARMS[arm]["ns"]):
        raise ValueError("filter state shape does not match the arm")
    nsteps = rc.steps(T, dt); er = rc.steps(rc.STORE_R, dt); ez = rc.steps(rc.STORE_Z, dt)
    if nsteps % ez or nsteps % er:
        raise ValueError("duration must be a whole number of storage intervals")
    rp, ci, wv = net_csr; x0 = np.asarray(modal[0], float); pc = np.asarray(modal[1], complex)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
    r_init = np.array([nk._sender(1, X[i]) for i in range(N)])
    fst = (np.array([nc.filter_init(coef, r_init[i]) for i in range(N)]) if fst is None else np.array(fst, float).copy())
    if fc is None:
        u0 = r_init - m; yf0 = np.empty(N); dq = np.empty((N, Q.shape[1])); fq._fast_filter(u0, Q, kind, fq.WC, bo, yf0, dq); al0 = float(_ramp(tabs0, t0r, t1r))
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
        mem = dict(r=np.empty((N, nsteps // er)), zp=np.empty((N, nsteps // ez), complex), raw=np.empty((N, nsteps)), c=np.empty((N, nsteps // er)), y=np.empty((N, nsteps)), x=np.empty((N, nsteps // er)))
        def sink(kind_, start, block):
            mem[kind_][:, start:start + block.shape[1]] = block
    cmax = max(chunk // ez, 1) * ez
    br = np.empty((N, cmax // er)); bz = np.empty((N, cmax // ez), complex); bw = np.empty((N, cmax)); bc = np.empty((N, cmax // er)); by = np.empty((N, cmax)); bx = np.empty((N, cmax // er)); clast = np.zeros(N); fx = np.zeros((N, 2)) if fx_state is None else np.array(fx_state, float).copy()
    pos = dict(r=0, zp=0, raw=0, c=0, y=0, x=0); s = 0
    while s < nsteps:
        mm = min(cmax, nsteps - s)
        dW = dW_fixed[s:s + mm] if dW_fixed is not None else (gen.standard_normal((mm, N)) * np.sqrt(dt) if gen is not None else np.zeros((mm, N)))
        st, nr, nz, nw = native_chunk_noisyf(X, Q, par, 1.0 / k, dt, mm, s, float(tabs0 + s * dt), float(t0r), float(t1r), rp, ci, wv, float(G), m, rc.PORT, rc.B_GAIN, kind, float(fq.WC), bo,
                                           x0, pc.real.copy(), pc.imag.copy(), coef, fst, fc, er, ez, br, bz, bw, bc, by, clast, wlo, whi,
                                           acc["usum"], acc["usq"], acc["umin"], acc["umax"], acc["rmin"], acc["rmax"], acc["pvmin"], acc["pvmax"],
                                           acc["nneg"], acc["nhigh"], acc["nnegdeliv"], acc["nnegtot"], float(nodes.R_MAX), float(sig), np.ascontiguousarray(dW, float), fx, bx, acc["dmin"])
        if st:
            raise FloatingPointError(f"nonfinite state in chunk starting at absolute time {tabs0 + s * dt}")
        sink("r", pos["r"], br[:, :nr]); sink("zp", pos["zp"], bz[:, :nz]); sink("raw", pos["raw"], bw[:, :nw]); sink("c", pos["c"], bc[:, :nr]); sink("y", pos["y"], by[:, :nw]); sink("x", pos["x"], bx[:, :nr])
        pos["r"] += nr; pos["zp"] += nz; pos["raw"] += nw; pos["c"] += nr; pos["y"] += nw; pos["x"] += nr; s += mm
    return dict(mem=mem, counts=pos, acc=acc, final=X, fx_final=fx, Q_final=Q, filter_coef=coef, filter_init=r_init, filter_final=fst, fc_init=c_init, fc_final=fc, c_last=clast, T=T, dt=dt)


def run_record_noisyf(S, c, x0, p, G, m, modal, scratch, sig, gen, log=None, bo=None):
    """r1_q2fast.run_record_fast with the noisy kernel: one noise generator consumed sequentially from t = 0 (onset included), the
    direct-noise filter state continued across segments, x sunk with the retained signals, onset delivered minimum kept."""
    N = S["net"]["N"]; dt = c["dt"]; arm = c["filter"]["arm"]; csr = S["net"]["csr"]; on = c["onset"]; t_ret = on["t_retain0"]
    wins = [tuple(w) for w in c["windows"]] + [tuple(c["norm"])]
    X = np.array(x0, float).copy(); Q = fq.q_init_fast(X, m, arm); fx = None; fst = None; fc = None; f_init = None; c_init = None; acc = None
    offsets = dict(r=0, zp=0, raw=0, c=0, y=0, x=0); n_seg = rc.steps(s3.SEGMENT_S, dt); n_A = rc.steps(t_ret, dt); n_total = rc.steps(on["t_total"], dt)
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
        o = run_native_noisyf(X, Q, p, G, m, dt, seg_len, csr, arm, modal, tabs, on["shadow_end"], on["ramp_end"], sig, gen, fx_state=fx, fst=fst, fc=fc,
                            windows=local_w if local_w else (), chunk=rc.steps(min(seg_len, 1.0), dt), sink=sink, bo=bo)
        if f_init is None:
            f_init = o["filter_init"]
        X, Q, fst, fc, fx = o["final"], o["Q_final"], o["filter_final"], o["fc_final"], o["fx_final"]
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
                c_samples_idx=np.array(c_idx, np.int64), c_samples=np.array(c_val), dmin_onset=dmin_A, fx_final=np.asarray(fx, float))


# ------------------------------------------------------------------ fast spectra ------------------------------------


def analyze_noisyf(S, c, scratch, run, p, G, m, xi):
    """r1_delay.analyze_record_fit_delay with the filtered direct noise added to the drive: X = 270 r_f + p + C_f + xi_f (C_f the recorded
    delivered incoming signal); the constant control passes the mean only (the noise has zero mean)."""
    N = S["net"]["N"]; W = S["net"]["W"]; dt = c["dt"]; wins = [tuple(w) for w in c["windows"]]; norm = tuple(c["norm"]); wn = len(wins)
    r = scratch.maps["r"]; zp = scratch.maps["zp"]; raw = scratch.maps["raw"]; C = np.asarray(scratch.maps["c"])
    R = np.asarray(r)
    if not np.all(np.isfinite(R)) or not np.all(np.isfinite(C)):
        raise FloatingPointError("nonfinite filtered rate or incoming signal in the record")
    t05 = ro.times(R.shape[1], rc.STORE_R); t1 = ro.times(zp.shape[1], rc.STORE_Z); norm_mask = ro.mask(t05, *norm)
    X = rc.M_LOCAL * R + np.asarray(p, float)[:, None] + C
    X += np.asarray(xi)
    nb = max(s3.n_band_bins(int(ro.mask(t05, *wins[0]).sum()), rc.STORE_R), s3.n_band_bins(int(ro.mask(t1, *wins[0]).sum()), rc.STORE_Z))
    ST = s3.STATUS
    out = dict(coef=np.zeros((3, wn, 2, N, nb), complex), scale=np.zeros((3, wn, 2)), power=np.zeros((3, wn, 2, N)), var=np.zeros((3, wn, 2, N)), flag=np.zeros((3, wn, 2, N), bool),
               e_cadence=np.zeros((3, wn, N)), e_const=np.zeros((3, wn, N)), e_const_status=np.full((3, wn, N), ST["pass"], np.int64),
               rate_window=np.zeros((wn, N, 4)), f_cross=np.full((wn, N), np.nan), f_phase=np.full((wn, N), np.nan), n_cross=np.zeros((wn, N), np.int64),
               resid=np.full((wn, N, 2), np.nan), endpoints=np.full((wn, N, 2), np.nan), phase_ends=np.full((wn, N, 2), np.nan), carrier_status=np.full((wn, N), ST["unassessed"], np.int64),
               carrier_reason=np.zeros((wn, N), np.int64), carrier_reason_text=[[None] * N for _ in range(wn)], crossing_times=[[None] * N for _ in range(wn)],
               bold_mu=np.zeros(N), bold_status=np.full(N, ST["pass"], np.int64), bold_reason=[None] * N,
               delivered=s3.delivered_stats(run["acc"], wins + [norm], dt),
               counters=np.array([run["acc"]["rmin"], run["acc"]["rmax"], run["acc"]["pvmin"], run["acc"]["pvmax"], run["acc"]["nneg"], run["acc"]["nhigh"]], float).T)
    out["physical_ok"] = (out["counters"][:, 4] == 0) & (out["counters"][:, 5] == 0)
    const_r = np.array([ro.const_pipeline(float(R[i, norm_mask].mean()), run["filter_init"][i], dt, rc.STORE_R, R.shape[1]) for i in range(N)])
    const_X = ro.drive(const_r, p, W, G, m)                              # constant control: constant rates make the delay immaterial
    for i in range(N):
        b, mu = ro.bold(X[i], norm_mask, rc.STORE_R); out["bold_mu"][i] = mu
        bc, _ = ro.bold(const_X[i], norm_mask, rc.STORE_R)
        if b is None:
            out["bold_status"][i] = ST["unassessed"]; out["bold_reason"][i] = f"normalization mean {mu} not positive and finite"
        series = (R[i], X[i], b); consts = (const_r[i], const_X[i], bc)
        for w, (lo, hi) in enumerate(wins):
            for s, (y, yc) in enumerate(zip(series, consts)):
                if y is None:
                    out["power"][s, w, :, i] = np.nan; out["var"][s, w, :, i] = np.nan; out["e_cadence"][s, w, i] = np.nan; out["e_const"][s, w, i] = np.nan
                    out["e_const_status"][s, w, i] = ST["unassessed"]; out["flag"][s, w, :, i] = True; continue
                y05, y1 = ro.windowed_pair(y, lo, hi); bs = s3.band_stats(y05, y1)
                out["coef"][s, w, 0, i, :bs["F"][0].size] = bs["F"][0]; out["coef"][s, w, 1, i, :bs["F"][1].size] = bs["F"][1]
                out["scale"][s, w] = bs["scale"]; out["power"][s, w, :, i] = bs["P"]; out["var"][s, w, :, i] = bs["var"]
                out["flag"][s, w, :, i] = s3.bold_flag(out["flag"][1, w, :, i], bs["P"]) if s == 2 else bs["flag"]
                out["e_cadence"][s, w, i] = ro.e_cadence(y05, y1)
                if yc is None:
                    out["e_const"][s, w, i] = np.nan; out["e_const_status"][s, w, i] = ST["unassessed"]
                else:
                    yc05, _ = ro.windowed_pair(yc, lo, hi); out["e_const"][s, w, i] = ro.e_step(yc05, np.zeros_like(yc05), rc.STORE_R)
            cr = s3.crossing_record(np.asarray(raw[i]), dt, lo, hi, np.asarray(zp[i]))
            out["carrier_status"][w, i] = ST["pass"] if cr["status"] == "ok" else ST["unassessed"]; out["carrier_reason"][w, i] = cr["reason_code"]; out["carrier_reason_text"][w][i] = cr["reason"]
            out["crossing_times"][w][i] = cr["crossing_times"]
            out["rate_window"][w, i] = (cr["mean"], cr["rms"], cr["rmin"], cr["rmax"]) if cr["mean"] is not None else (np.nan,) * 4
            if cr["status"] == "ok":
                out["f_cross"][w, i] = cr["f_cross_hz"]; out["f_phase"][w, i] = cr["f_phase_hz"] if cr["f_phase_hz"] is not None else np.nan
                out["resid"][w, i] = (cr["fit_resid_rms_s"], cr["fit_resid_max_s"]); out["endpoints"][w, i] = (cr["first_s"], cr["last_s"])
            out["n_cross"][w, i] = cr["n_crossings"] or 0
            if cr["phase_endpoints"] is not None:
                out["phase_ends"][w, i] = cr["phase_endpoints"]
    out["phase"] = [ro.phase_stats(np.asarray(zp[:, ro.mask(t1, lo, hi)])) for lo, hi in wins]
    out["mu_eff"] = s3.mu_eff(S, out["delivered"]["mean"][:wn])
    out["incoming_rms"] = out["delivered"]["rms"][:wn].copy()
    diag = np.zeros((wn, N))                                              # centered RMS of the filtered delayed incoming signal per window
    for w, (lo, hi) in enumerate(wins):
        sel = ro.mask(t05, lo, hi); Cw = C[:, sel]; diag[w] = np.sqrt(np.mean((Cw - Cw.mean(1, keepdims=True)) ** 2, 1))
    out["incoming_rms_filtered_diag"] = diag
    return out


def counterfactual_noisyf(S, c, scratch, p, G, m, nb, xi, mu_common=None, grid_idx=None, exn=(), ex_masks=()):
    """BOLD observations beside the production one, node by node (no N x T temporaries): (cf) the unfiltered observation
    X = 270 r + p + G W (r - m) on this arm's own rates, with its own normalization; (cn) the delivered-input BOLD normalized by the
    native arm's constants (mu_common), when supplied. Also returns the cf BOLD on the export grid and the excerpt rows."""
    N = S["net"]["N"]; W = np.asarray(S["net"]["W"], float); wins = [tuple(w) for w in c["windows"]]; norm = tuple(c["norm"]); wn = len(wins)
    R = scratch.maps["r"]; C = scratch.maps["c"]; T_s = R.shape[1]; t05 = ro.times(T_s, rc.STORE_R); norm_mask = ro.mask(t05, *norm)
    mvec = np.broadcast_to(np.asarray(m, float), (N,)); pp = np.asarray(p, float)
    out = dict(cf_coef=np.zeros((wn, 2, N, nb), complex), cf_power=np.zeros((wn, 2, N)), cf_flag=np.zeros((wn, 2, N), bool), cf_mu=np.zeros(N), cf_status=np.zeros(N, np.int64),
               cn_coef=np.zeros((wn, 2, N, nb), complex), cn_power=np.zeros((wn, 2, N)), cn_flag=np.zeros((wn, 2, N), bool), cn_mu=np.zeros(N), cn_status=np.full(N, 2, np.int64),
               drive_cf_power=np.zeros((wn, 2, N)), cf_bold_grid=(np.full((N, len(grid_idx)), np.nan) if grid_idx is not None else None), cf_excerpts=[np.full((len(exn), int(mk.sum())), np.nan) for mk in ex_masks])
    Rm = None
    for i in range(N):
        Ri = np.asarray(R[i]); Ci = np.asarray(C[i]); XIi = np.asarray(xi[i])
        wi = W[i]; nz = np.flatnonzero(wi); inc = np.zeros(T_s)
        for j in nz:
            inc += wi[j] * (np.asarray(R[j]) - mvec[j])
        Xcf = rc.M_LOCAL * Ri + pp[i] + G * inc + XIi; Xd = rc.M_LOCAL * Ri + pp[i] + Ci + XIi
        b, mu = ro.bold(Xcf, norm_mask, rc.STORE_R); out["cf_mu"][i] = mu
        _, out["drive_cf_power"][:, :, i], _ = q2.band_series(Xcf, wins, nb)
        if b is None:
            out["cf_status"][i] = 2; out["cf_flag"][:, :, i] = True
        else:
            out["cf_coef"][:, :, i, :], out["cf_power"][:, :, i], out["cf_flag"][:, :, i] = q2.band_series(b, wins, nb)
            if grid_idx is not None:
                out["cf_bold_grid"][i] = b[grid_idx]
            if i in exn:
                for e, mk in enumerate(ex_masks):
                    out["cf_excerpts"][e][list(exn).index(i)] = b[mk]
        if mu_common is not None and np.isfinite(mu_common[i]) and mu_common[i] > 0:
            bn = hd.linear_exact(Xd / float(mu_common[i]) - 1.0, rc.STORE_R); out["cn_mu"][i] = float(mu_common[i]); out["cn_status"][i] = 0
            out["cn_coef"][:, :, i, :], out["cn_power"][:, :, i], out["cn_flag"][:, :, i] = q2.band_series(bn, wins, nb)
    return out


def slow_spectra_noisyf(S, c, scratch, p, G, m, xi):
    """From the 0.5-ms scratch (rate r_f, local 270 r_f + p, incoming C_f, drive X) and the 1-ms modal projection (gamma envelope
    |z|): per window and node, Hann-periodogram band powers below 0.01, 0.01-0.1, 0.1-1 and 1-5 Hz, the complex band cross
    terms of the signal pairs, the envelope's production primary-band coefficients and power, and the anti-aliased (5-Hz
    Butterworth at 1 ms, the production anti-alias filter) envelope at 0.1 s. Nothing is reconstructed from coarse exports."""
    from scipy.signal import lfilter
    N = S["net"]["N"]; wins = [tuple(w) for w in c["windows"]]; wn = len(wins); pp = np.asarray(p, float)
    R = scratch.maps["r"]; C = scratch.maps["c"]; zp = scratch.maps["zp"]; t05 = ro.times(R.shape[1], rc.STORE_R); t1 = ro.times(zp.shape[1], rc.STORE_Z)
    nb_env = ro.band(np.zeros(int(ro.mask(t1, *wins[0]).sum())) + 1e-3 * np.arange(int(ro.mask(t1, *wins[0]).sum())), rc.STORE_Z)[0].size
    out = dict(bandpow=np.zeros((wn, len(q2.SPEC_SIGNALS), len(q2.SPEC_BANDS), N)), xpow=np.zeros((wn, len(q2.SPEC_PAIRS), len(q2.SPEC_BANDS), N), complex),
               env_bandpow=np.zeros((wn, len(q2.SPEC_BANDS), N)), env_coef=np.zeros((wn, N, nb_env), complex), env_power=np.zeros((wn, N)), env_mean=np.zeros((wn, N)))
    coef = nc.butter2_lowpass(q2.ENV_AA_HZ, rc.STORE_Z); per = rc.steps(q2.GRID_S, rc.STORE_Z); nz = (zp.shape[1] // per) * per; env_slow = np.empty((N, nz // per))
    masks05 = [ro.mask(t05, lo, hi) for lo, hi in wins]; masks1 = [ro.mask(t1, lo, hi) for lo, hi in wins]
    for i in range(N):
        Ri = np.asarray(R[i]); Ci = np.asarray(C[i]); sig = (Ri, rc.M_LOCAL * Ri + pp[i], Ci, rc.M_LOCAL * Ri + pp[i] + Ci + np.asarray(xi[i]))
        E = np.abs(np.asarray(zp[i]))
        for w in range(wn):
            Ys = []; f = None; sc = None
            for si, y in enumerate(sig):
                Y, sc, n = q2._hann_fft(y[masks05[w]]); f = np.fft.rfftfreq(n, rc.STORE_R) if f is None else f; Ys.append(Y)
                out["bandpow"][w, si, :, i] = q2._band_sums(Y, Y, f, sc, n).real
            for pi, (a_, b_) in enumerate(q2.SPEC_PAIRS):
                out["xpow"][w, pi, :, i] = q2._band_sums(Ys[a_], Ys[b_], f, sc, n)
            Ew = E[masks1[w]]; Y, sc1, n1 = q2._hann_fft(Ew); f1 = np.fft.rfftfreq(n1, rc.STORE_Z); out["env_bandpow"][w, :, i] = q2._band_sums(Y, Y, f1, sc1, n1).real; out["env_mean"][w, i] = float(Ew.mean())
            F, scl, pw = ro.band(Ew, rc.STORE_Z); out["env_coef"][w, i, :F.size] = F; out["env_power"][w, i] = pw
        b0, b1, b2, a1, a2 = coef; Ef, _ = lfilter([b0, b1, b2], [1.0, a1, a2], E[:nz], zi=nc.filter_init(coef, float(E[0]))); env_slow[i] = Ef[per - 1::per]
    out["env_slow_0p1s"] = env_slow
    return out


# ------------------------------------------------------------------ worker -----------------------------------------------------------
def record_noisyf(case_path, out_dir=None, scratch_root=None):
    """r1_q2fast.record_main for the noisy PING- arms: PING- setting and noise generator, noisy kernel, drive and counterfactuals with the
    filtered direct noise, native-cadence local/incoming/noise BOLD components with recorded closure; no signal exports."""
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
        for nm in ("r1_q2.py", "r1_q2onset.py", "r1_q2fast.py", "r1_delay.py", "r1_q2isominus.py", "r1_q2noisyf.py"):
            p0[f"manuscript/code/ping/{nm}"] = rc.sha(os.path.join(HERE, nm))
        if s3.sha_arr(S["net"]["W"]) != c["W_sha"]:
            raise RuntimeError("worker network matrix differs from the case")
        st_ = qim.setting(S, c); x0 = st_["x"].reshape(N, 10); p = np.asarray(st_["p"], float); m = st_["m"]; modal = st_["modal"]; G = c["G"]
        sig = c["noise"]["sigma_input"]; gen = rc.noise_stream(c["seed"], N)
        arm = c["filter"]["arm"]
        if arm not in fq.ARMS or c["filter"]["kind"] != fq.ARMS[arm]["kind"] or c["filter"]["n_states"] != fq.ARMS[arm]["ns"] or abs(c["filter"]["wc_rad_s"] - fq.WC) > 1e-12:
            raise RuntimeError("filter parameters differ from the case")
        bo = fq.baseline_offset(c, m, N)
        os.makedirs(scratch_root, exist_ok=True); sc = NoisyScratch(scratch_root, cid, N, c["dt"], c["T"])
        t0 = time.time(); run = run_record_noisyf(S, c, x0, p, G, m, modal, sc, sig, gen, log=log, bo=bo); sc.flush(); run_s = time.time() - t0; rss_phase["integration"] = rs.rss_bytes(); log(f"integration done {run_s:.0f} s")
        t0 = time.time(); fsp = fq.fast_spectra(sc, c, G, W, fq.fast_signals(sc, G, W)); cw = fq.c_witness(sc, run, G, W); fast_s = time.time() - t0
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
        sc.release(["y"]); rss_phase["fast_spectra"] = rs.rss_bytes(); log(f"fast spectra done {fast_s:.0f} s")
        t0 = time.time(); res = analyze_noisyf(S, c, sc, run, p, G, m, sc.maps["x"])
        mu_common = None; pfx = c.get("id_prefix", "q2f"); native_id = cid.replace(f"{pfx}{arm}", f"{pfx}native"); npath = os.path.join(out_dir, "records", native_id + ".npz")
        if arm != "native" and os.path.exists(npath):
            zn = np.load(npath); mu_common = np.where(np.asarray(zn["bold_status"]) == 0, np.asarray(zn["bold_mu"], float), np.nan)
        cf = counterfactual_noisyf(S, c, sc, p, G, m, res["coef"].shape[4], sc.maps["x"], mu_common=mu_common)
        sp = slow_spectra_noisyf(S, c, sc, p, G, m, sc.maps["x"]); analysis_s = time.time() - t0; rss_phase["analysis"] = rs.rss_bytes(); log(f"analysis done {analysis_s:.0f} s")
        srcs = sc.sources(); arrays = s3.archive_auto(res, run, srcs); wins_n = len(c["windows"]); nb = arrays["coef"].shape[4]
        t0 = time.time(); Fcomp, clos = component_bold_m(sc, c, p, np.asarray(arrays["bold_mu"], float), np.asarray(arrays["bold_status"]), arrays["coef"]); comp_s = time.time() - t0
        log(f"component BOLD done {comp_s:.0f} s, closure pass {clos['pass']}")
        expected = s3.expected_schema_auto(N, wins_n, nb, int(arrays["crossing_times"].size)); expected["raw_sources"] = {"shape": [len(srcs), 1], "dtype": "float64"}
        qf = np.zeros((N, 4)); Qf = run["Q_final"]; qf[:, :Qf.shape[1]] = Qf; dg = run["diag"]
        extra = dict(fc_final=run["fc_final"], q_final=qf, nnegdeliv=run["nnegdeliv"].astype(float), nnegdeliv_total=run["nnegtot"].astype(float), nneg_onset=run["nneg_onset"].astype(float), c_last=run["c_last"],
                     onset_t=np.array(dg["t_end"]), onset_env_mean=np.array(dg["env_mean"]), onset_rate_mean=np.array(dg["rate_mean"]), onset_a=np.array(dg["a_end"]), onset_neg=np.array(dg["neg"], float),
                     cf_coef=cf["cf_coef"], cf_power=cf["cf_power"], cf_flag=cf["cf_flag"], cf_mu=cf["cf_mu"], cf_status=cf["cf_status"], drive_cf_power=cf["drive_cf_power"],
                     cn_coef=cf["cn_coef"], cn_power=cf["cn_power"], cn_flag=cf["cn_flag"], cn_mu=cf["cn_mu"], cn_status=cf["cn_status"],
                     bandpow=sp["bandpow"], xpow=sp["xpow"], env_bandpow=sp["env_bandpow"], env_coef=sp["env_coef"], env_power=sp["env_power"], env_mean=sp["env_mean"],
                     sender_delivered_min=deliv_min, fast_bandpow=fsp["bandpow"], fast_fullpow=fsp["fullpow"], fast_segvar=fsp["segvar"], fast_nseg=fsp["nseg"].astype(float), y_quant_max=sc.qmax.copy(),
                     c_samples_idx=run["c_samples_idx"].astype(float), c_samples=run["c_samples"], dmin_onset=run["dmin_onset"], sender_delivered_min_window=deliv_min_win,
                     fx_final=run["fx_final"], bold_component_coef=Fcomp)
        overlap = set(extra).intersection(arrays)
        if overlap:
            raise RuntimeError(f"extra diagnostics overwrite existing archive fields: {sorted(overlap)}")
        for kk, vv in extra.items():
            arrays[kk] = vv; expected[kk] = {"shape": list(vv.shape), "dtype": str(vv.dtype)}
        ident = dict(case=cid, release=c["release"], block=c.get("block", f"fit_{BLOCK}"), x0_sha=c["x0_sha"], chart_sha=c.get("chart_sha"), setting=None, variant=c.get("variant"), W_sha=c.get("W_sha"))
        neg = dict(total=int(run["nnegtot"].sum()), onset_phase=int(run["nneg_onset"].sum()), retained=int(run["nneg_retained"].sum()), per_window=run["nnegdeliv"].sum(1).tolist())
        meta = dict(case=c, pins=p0, threads=threads, raw_sources=srcs, scratch_provenance=sc.provenance, carrier_reasons=res["carrier_reason_text"], bold_reasons=res["bold_reason"], mu_eff=res["mu_eff"],
                    common_normalization_source=(native_id if mu_common is not None else None), negative_delivered_rate_samples=neg, c_witness=cw,
                    sender_delivered_min="(node,): minimum of the delivered sender rate m + y over the retained interval; delivered_min retains the standard (window plus normalization, node) minimum total input p + C",
                    fast_spectra=dict(signals=fsp["signals"], bands_hz=[list(b) for b in fq.FAST_BANDS], nperseg=fsp["nperseg"], noverlap=fsp["noverlap"], f_res_hz=fsp["f_res_hz"],
                                      desc="fast_bandpow (window, signal, band, node) and fast_fullpow (window, signal, node): mean one-sided Welch density integrated over the band or the full range, variance units; fast_segvar: mean variance of the constant-detrended 4-s segments; 0.25-Hz resolution, not an estimator of 0.01-0.1-Hz power (use bandpow)"),
                    spectra=dict(bandpow="(window, signal, band, node): long-window Hann-periodogram power; signals rate r_f, local 270 r_f + p, incoming C_f, drive X at 0.5 ms; bands [0, 0.01), [0.01, 0.1), [0.1, 1), [1, 5) Hz",
                                 xpow="(window, pair, band, node): complex band integrals of conj(Y_a) Y_b; pairs " + str([(q2.SPEC_SIGNALS[a_], q2.SPEC_SIGNALS[b_]) for a_, b_ in q2.SPEC_PAIRS]),
                                 envelope="as in r1_q2onset"),
                    onset_diagnostics="as in r1_q2onset", component_bold_closure=clos,
                    bold_component_coef="(component, window, node, bin): production primary-band coefficients of the native-cadence linear BOLD of the local input (270 r_f + p)/mu - 1, the incoming input C_f/mu and the filtered direct noise xi_f/mu under the archived total normalization mu; they sum to coef[2, w, 0] when closure passes",
                    envelope="env_* fields come from the modal projection of the PING- chart; no valid envelope projection is declared for this branch, so they are not reported",
                    observation="X = 270 r_f + p + C_f + xi_f; C_f the 5-Hz filtered delivered incoming signal, xi_f the 5-Hz filtered direct noise", c_samples="kernel float64 C at the last step of every retained 10-s segment (c_samples_idx: retained sample index)", time_convention=c["onset"]["time_convention"])
        emeta = dict(case=c, pins=p0); st = dict(alloc=0); base, rec = s3.save_record(out_dir, cid, arrays, expected, ident, meta, emeta, srcs, st)
        scratch_bytes = sc.bytes(); rss_phase["export"] = rs.rss_bytes()
        retention = retire_or_keep(clos, base, ident, expected, emeta, sc)
        out = dict(status="ok", id=cid, arm=arm, retention=retention, run_s=run_s, fast_s=fast_s, component_bold_s=comp_s, component_bold_closure=clos, onset_delivered_min=float(run["dmin_onset"].min()),
                   window_delivered_min=deliv_min_win.min(1).tolist(), analysis_s=analysis_s, wall_s=time.time() - t_all, archive_bytes=st["alloc"], scratch_bytes=scratch_bytes, peak_rss_bytes=rs.rss_bytes(),
                   rss_after_phase_bytes=rss_phase, scratch_provenance=sc.provenance, n_steps=run["n_steps"], npz_sha256=rec["npz_sha256"], c_witness=cw,
                   bold_unassessed_nodes=int(np.sum(arrays["bold_status"] == 2)), physical_ok_nodes=int(np.sum(arrays["physical_ok"])), carrier_assessed=int(np.sum(arrays["carrier_status"] == 0)),
                   negative_delivered_rate_samples=neg, delivered_min=dict(min=float(deliv_min.min()), median=float(np.median(deliv_min)), n_negative_nodes=int(np.sum(deliv_min < 0))),
                   common_normalization=(mu_common is not None), threads=threads)
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(),
                   scratch_kept=[pth for pth in getattr(sc, "paths", {}).values() if os.path.exists(pth)] if sc is not None else [])
    with open(res_path, "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    print(json.dumps({k: v for k, v in out.items() if k != "traceback"}, default=str))
    return out


# ------------------------------------------------------------------ component BOLD ---------------------------------------------------
def component_bold_m(sc, c, p, mu, status, coef_total, tol=1e-9):
    """Native-cadence linear BOLD of the local input (270 r_f + p)/mu - 1, the incoming input C_f/mu and the filtered direct noise
    xi_f/mu over the full record, per assessed node, with waveform and band-covariance closure against the archived total. A failed
    closure is recorded (pass False), not raised."""
    R = sc.maps["r"]; Cm = sc.maps["c"]; Xm = sc.maps["x"]; N = R.shape[0]; wins = [tuple(w) for w in c["windows"]]; nb = coef_total.shape[-1]
    F = np.zeros((3, len(wins), N, nb), complex); wave_err = 0.0; ok = (np.asarray(status) == 0) & np.isfinite(mu) & (mu > 0)
    for i in np.flatnonzero(ok):
        r = np.asarray(R[i], float); ci = np.asarray(Cm[i], float); xi = np.asarray(Xm[i], float)
        parts = (hd.linear_exact((rc.M_LOCAL * r + p[i]) / mu[i] - 1.0, rc.STORE_R), hd.linear_exact(ci / mu[i], rc.STORE_R), hd.linear_exact(xi / mu[i], rc.STORE_R))
        bt = hd.linear_exact((rc.M_LOCAL * r + p[i] + ci + xi) / mu[i] - 1.0, rc.STORE_R); wave_err = max(wave_err, float(np.max(np.abs(sum(parts) - bt)) / max(np.max(np.abs(bt)), 1e-300)))
        for w, (lo, hi) in enumerate(wins):
            for k, b in enumerate(parts):
                y05, y1 = ro.windowed_pair(b, lo, hi); bs = s3.band_stats(y05, y1); F[k, w, i, :bs["F"][0].size] = bs["F"][0]
    clos = []
    for w in range(len(wins)):
        Ft = F[:, w].sum(0)[ok]; A = coef_total[2, w, 0][ok]; Kt = np.real(Ft @ Ft.conj().T); Ka = np.real(A @ A.conj().T)
        clos.append(dict(window=list(wins[w]), cov_rel_frobenius=float(np.linalg.norm(Kt - Ka) / np.linalg.norm(Ka)), coef_max_abs_rel=float(np.max(np.abs(Ft - A)) / np.max(np.abs(A)))))
    errs = [wave_err] + [x for d in clos for x in (d["cov_rel_frobenius"], d["coef_max_abs_rel"])]; ok_ = bool(np.all(np.isfinite(errs)) and max(errs) <= tol)
    return F, {"waveform_max_rel": wave_err, "windows": clos, "nodes": int(ok.sum()), "tol": tol, "pass": ok_}


# ------------------------------------------------------------------ cases ------------------------------------------------------------
def noisy_cases(S=None, arms=("native",), means=None, shadow_end=SHADOW_END, ramp_end=RAMP_END, t_total=T_TOTAL, retain=RETAIN, win_abs=WIN_ABS, norm_abs=NORM_ABS, seeds=SEEDS):
    """Cases per seed and arm from the block-4 native case. means: {seed: dict(file, sha, source, source_sha256)} for hpass."""
    S = s3.setup() if S is None else S; t_ret = t_total - retain; out = []
    wrel = [[lo - t_ret, hi - t_ret] for lo, hi in win_abs]; nrel = [norm_abs[0] - t_ret, norm_abs[1] - t_ret]
    for seed in seeds:
        nv = qim.native(seed); base = nv["case"]; qim.setting(S, base)
        for arm in arms:
            c = json.loads(json.dumps(base)); cid = base["id"].replace("s3b_noisy", f"s3b_{PREFIX}{arm}")
            c.update(id=cid, variant=f"{PREFIX}{arm}", id_prefix=PREFIX, block=f"fit_{BLOCK}", T=retain, windows=wrel, norm=nrel, release=None, spec=SPEC, spec_notes=[SPEC_NOTE],
                     task="block M: transmission filtering in noisy PING-", block4_source=dict(id=base["id"], archive=nv["path"], npz_sha256=nv["sha"]), W_sha=s3.sha_arr(S["net"]["W"]),
                     filter=dict(arm=arm, kind=fq.ARMS[arm]["kind"], n_states=fq.ARMS[arm]["ns"], pole_hz=fq.POLE_HZ, wc_rad_s=float(fq.WC),
                                 sections="r1_q2fast kinds: 0 exact bypass; 1 four low-pass sections dq/dt = wc (v - q), output q4; 3 complement d - q4 + (b - m)",
                                 initialization="every state at d(0)", clocks="physical seconds", integration="joint RK4 with the neural states at all four stages"),
                     onset=dict(shadow_end=shadow_end, ramp_end=ramp_end, t_total=t_total, t_retain0=t_ret,
                                ramp="a(t) = (1 - cos(pi (t - shadow_end)/(ramp_end - shadow_end)))/2 at every RK4 stage; 0 before, 1 after",
                                delivered="(1 - a) d + a F[d], d = r - m; native: d exactly", windows_abs=[list(w) for w in win_abs], norm_abs=list(norm_abs),
                                time_convention="T, windows and norm in this case are relative to t_retain0; absolute time = relative + t_retain0; the noise generator runs from absolute t = 0"),
                     fast_measurement=dict(record=f"{np.dtype(fq.REC_DTYPE).name} post-step delivered deviation y over the retained interval", welch_s=fq.WELCH_S, bands_hz=[list(b) for b in fq.FAST_BANDS],
                                           signals=["rate (raw P2 sender rate)", "y", "C = G W y"]),
                     observation="X = 270 r_f + p + C_f + xi_f", status="ok")
            if arm == "hpass":
                c["filter"]["baseline"] = dict(means[seed], rule="mean(rate_window[:, :, 0], axis=0) over the two 1000-s windows of this block's native record of the seed")
            out.append(c)
    return out, S


def mean_path(seed):
    return os.path.join(OUT, "inputs", f"b_seed{seed}.npy")


def freeze_means(out_dir=OUT, prefix_dir=None):
    """Frozen native sender means from this block's native records (one per seed), saved and hash-pinned; refuses to overwrite."""
    info = {}
    for seed in SEEDS:
        nid = f"s3b_{PREFIX}native_a1_b0.5_ell0.6_c100_seed{seed}_dt0.25ms"; path = os.path.join(out_dir, "records", nid + ".npz")
        side = json.load(open(path[:-4] + ".json")); h = side.get("npz_sha256") or json.load(open(os.path.join(out_dir, "results", nid + ".json")))["npz_sha256"]
        if fs.sha(path) != h:
            raise RuntimeError(f"native archive hash changed: {path}")
        b = np.asarray(np.load(path)["rate_window"][:, :, 0], float).mean(axis=0); pth = os.path.join(out_dir, "inputs", f"b_seed{seed}.npy"); os.makedirs(os.path.dirname(pth), exist_ok=True)
        if os.path.exists(pth):
            if not np.array_equal(np.load(pth), b):
                raise RuntimeError(f"existing frozen mean differs: {pth}")
        else:
            np.save(pth, b)
        info[seed] = dict(file=os.path.relpath(pth, rc.ROOT), sha=s3.sha_arr(b), source=os.path.relpath(path, rc.ROOT), source_sha256=h)
    return info


# ------------------------------------------------------------------ checks -----------------------------------------------------------
def checks_main():
    S = s3.setup(); N = S["net"]["N"]; W = np.asarray(S["net"]["W"], float); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, checks={})
    base = qim.native(4101)["case"]; st_ = qim.setting(S, base); x0 = st_["x"].reshape(N, 10); p = np.asarray(st_["p"], float); m = st_["m"]; modal = st_["modal"]
    mv = np.broadcast_to(np.asarray(m, float), (N,)); G = base["G"]; sig = base["noise"]["sigma_input"]; dt = base["dt"]; csr = S["net"]["csr"]; T = 1.0; wins = ((0.25, 0.75),); ck = rc.steps(0.5, dt)
    gen = lambda: rc.noise_stream(4101, N)
    # 1. native replay: bitwise the frozen r1_stage3b noisy kernel on a common interval (same seed, same draws)
    a_ = s3b.run_native_noisy(x0, p, G, m, dt, T, csr, modal, sig, gen(), None, windows=wins, chunk=ck)
    b_ = run_native_noisyf(x0, fq.q_init_fast(x0, m, "native"), p, G, m, dt, T, csr, "native", modal, 1000.0, 400.0, 600.0, sig, gen(), windows=wins, chunk=ck)
    r1 = {k: bool(np.array_equal(a_[k], b_[k])) for k in ("final", "filter_final", "fx_final")}; r1.update({f"mem_{k}": bool(np.array_equal(a_["mem"][k], b_["mem"][k])) for k in ("r", "zp", "raw", "x")})
    r1.update({f"acc_{k}": bool(np.array_equal(a_["acc"][k], b_["acc"][k])) for k in ("usum", "usq", "umin", "umax", "rmin", "rmax", "pvmin", "pvmax", "nneg", "nhigh")})
    r1["pass"] = all(r1.values()); out["checks"]["native_bitwise_frozen_noisy_kernel"] = r1
    # 2. noise path: identical across arms (the filtered direct noise does not depend on the state), chunking invariant, shadow arms bitwise native
    rows = {}
    for arm in ("lpass", "hpass"):
        bo = (np.full(N, 0.003) if arm == "hpass" else None)
        o0 = run_native_noisyf(x0, fq.q_init_fast(x0, m, arm), p, G, m, dt, T, csr, arm, modal, 0.0, 400.0, 600.0, sig, gen(), windows=wins, chunk=ck, bo=bo)
        o1 = run_native_noisyf(x0, fq.q_init_fast(x0, m, arm), p, G, m, dt, T, csr, arm, modal, 1000.0, 400.0, 600.0, sig, gen(), windows=wins, chunk=rc.steps(0.25, dt), bo=bo)
        rows[arm] = dict(shadow_neural_bitwise_native=bool(np.array_equal(o0["final"], b_["final"]) and np.array_equal(o0["mem"]["r"], b_["mem"]["r"])), noise_obs_identical_shadow=bool(np.array_equal(o0["mem"]["x"], b_["mem"]["x"])),
                         noise_obs_identical_full_other_chunking=bool(np.array_equal(o1["mem"]["x"], b_["mem"]["x"])), full_differs=bool(not np.array_equal(o1["final"], b_["final"])))
        rows[arm]["pass"] = all(rows[arm].values())
    out["checks"]["noise_path_and_shadow"] = dict(rows, pass_=all(r["pass"] for r in rows.values()))
    # 3. stage delivery witness (full filtering): field C equals G W y from the final state, with the hpass baseline term
    rows = {}
    for arm in ("lpass", "hpass"):
        bo = (np.full(N, 0.003) if arm == "hpass" else np.zeros(N))
        o = run_native_noisyf(x0, fq.q_init_fast(x0, m, arm), p, G, m, dt, T, csr, arm, modal, 1000.0, 400.0, 600.0, sig, gen(), chunk=ck, bo=bo)
        u = np.array([nk._sender(1, o["final"][i]) for i in range(N)]) - mv; yf = np.empty(N); dq = np.empty((N, 4)); fq._fast_filter(u, o["Q_final"], fq.ARMS[arm]["kind"], fq.WC, bo, yf, dq); cc = G * (W @ yf)
        rows[arm] = dict(c_rel=float(np.max(np.abs(cc - o["c_last"])) / np.max(np.abs(cc))), y_last_equal=bool(np.array_equal(o["mem"]["y"][:, -1], yf)),
                         dmin_matches_y=bool(np.array_equal(o["acc"]["dmin"], (mv[:, None] + o["mem"]["y"]).min(1))), negative=int(o["acc"]["nnegtot"].sum()))
        rows[arm]["pass"] = bool(rows[arm]["c_rel"] < 1e-12 and rows[arm]["y_last_equal"] and rows[arm]["dmin_matches_y"])
    out["checks"]["delivered_witness"] = dict(rows, pass_=all(r["pass"] for r in rows.values()))
    # 4. segmentation bitwise mid-ramp (hpass) with one continuing generator
    Qi = fq.q_init_fast(x0, m, "hpass"); bo = np.full(N, 0.003); ck2 = rc.steps(0.25, dt); g1 = gen(); g2 = gen()
    a1 = run_native_noisyf(x0, Qi, p, G, m, dt, 1.0, csr, "hpass", modal, 450.0, 400.0, 600.0, sig, g1, chunk=ck2, bo=bo)
    s1 = run_native_noisyf(x0, Qi, p, G, m, dt, 0.5, csr, "hpass", modal, 450.0, 400.0, 600.0, sig, g2, chunk=ck2, bo=bo)
    s2 = run_native_noisyf(s1["final"], s1["Q_final"], p, G, m, dt, 0.5, csr, "hpass", modal, 450.5, 400.0, 600.0, sig, g2, fx_state=s1["fx_final"], fst=s1["filter_final"], fc=s1["fc_final"], chunk=ck2, bo=bo)
    seg = dict(final=bool(np.array_equal(a1["final"], s2["final"])), Q=bool(np.array_equal(a1["Q_final"], s2["Q_final"])), x=bool(np.array_equal(a1["mem"]["x"], np.concatenate([s1["mem"]["x"], s2["mem"]["x"]], 1))),
               y=bool(np.array_equal(a1["mem"]["y"], np.concatenate([s1["mem"]["y"], s2["mem"]["y"]], 1))))
    seg["pass"] = all(seg.values()); out["checks"]["segmentation_bitwise_mid_ramp"] = seg
    # 5. filter responses: the audited r1_q2fast sections (lpass L4, hpass 1 - L4) at the step, against the analytic transfers
    rows = []
    for arm, kind in (("lpass", 1), ("hpass", 3)):
        for f in (0.01, 0.05, 0.1, 1.0, 5.0, 33.8, 41.0):
            y = fq._filter_sine_fast(1.0, f, 0.0, 5.0 + max(3.0 / f, 1.0), dt, kind, 4, fq.WC); t = dt * np.arange(1, y.size + 1); sel = t > 5.0
            Ha = complex(fq.transfer(f, "lfast")) if kind == 1 else complex(1.0 - fq.transfer(f, "lfast")); rows.append(dict(arm=arm, f_hz=f, abs_err=abs(q2.fit_sine(y[sel], t[sel], f) - Ha), power=abs(Ha) ** 2))
    out["checks"]["filter_response"] = dict(rows=rows, max_abs_err=max(r["abs_err"] for r in rows), pass_=bool(max(r["abs_err"] for r in rows) < 1e-6))
    # 6. cases: natives rebuild; identities equal the block-4 case (equilibrium, input, noise, setting); filtered rebuild with a test mean
    cases, _ = noisy_cases(S); keys = ("x0_sha", "p_sha", "setting", "setting_npz_sha256", "noise", "seed", "G", "alpha", "beta", "dt", "m")
    same = [all(json.dumps(c[k], sort_keys=True) == json.dumps(qim.native(c["seed"])["case"][k], sort_keys=True) for k in keys) for c in cases]
    tm = {sd: dict(file="test", sha="0" * 64, source="test", source_sha256="0" * 64) for sd in SEEDS}; fc_, _ = noisy_cases(S, arms=FILTERED, means=tm)
    out["checks"]["cases"] = dict(native_ids=[c["id"] for c in cases], filtered_ids=[c["id"] for c in fc_], identities_equal_block4=same, pass_=bool(len(cases) == 2 and len(fc_) == 4 and all(same)))
    out["pass_all"] = bool(all(v.get("pass", v.get("pass_", False)) for v in out["checks"].values()))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "checks.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps({k: v.get("pass", v.get("pass_")) for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"])
    return out


# ------------------------------------------------------------------ plan, fixture, run -----------------------------------------------
def plan_main():
    cases, S = noisy_cases(); os.makedirs(OUT, exist_ok=True)
    man = dict(spec=SPEC, note=SPEC_NOTE, stage="native", release=None, onset=cases[0]["onset"], workers=1, hours_ceiling=HOURS_CEILING, rss_ceiling_gb=RSS_CEILING_GB, record_s_estimate=RECORD_S_EST,
               cases=[dict(id=c["id"], arm=c["filter"]["arm"], seed=c["seed"], x0_sha=c["x0_sha"], p_sha=c["p_sha"]) for c in cases])
    json.dump(dict(manifest=man, queue=cases), open(os.path.join(OUT, "queue_native.json"), "w"), indent=1, default=str)
    verify_queue(cases, "native"); print(json.dumps(man["cases"], indent=1)); print("queue verified"); return cases


def plan_filtered_main():
    means = freeze_means(); cases, S = noisy_cases(arms=FILTERED, means=means)
    man = dict(spec=SPEC, note=SPEC_NOTE, stage="filtered", release=None, frozen_means={str(k): v for k, v in means.items()}, onset=cases[0]["onset"], workers=1, hours_ceiling=HOURS_CEILING,
               rss_ceiling_gb=RSS_CEILING_GB, record_s_estimate=RECORD_S_EST, cases=[dict(id=c["id"], arm=c["filter"]["arm"], seed=c["seed"], baseline=c["filter"].get("baseline")) for c in cases])
    json.dump(dict(manifest=man, queue=cases), open(os.path.join(OUT, "queue_filtered.json"), "w"), indent=1, default=str)
    verify_queue(cases, "filtered"); print(json.dumps(man["cases"], indent=1)); print("queue verified"); return cases


def verify_queue(cases, stage):
    fresh = noisy_cases()[0] if stage == "native" else noisy_cases(arms=FILTERED, means=freeze_means())[0]
    if len(cases) != (2 if stage == "native" else 4) or any(json.dumps(a, sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(b, default=str)), sort_keys=True) for a, b in zip(cases, fresh)):
        raise RuntimeError(f"{stage} queue differs from the rebuilt cases")
    return True


def fixture_main():
    """Compressed staged fixture outside the project (shadow 40 s, ramp 40-60 s, total 300 s, retained 240 s, windows [100, 200) and
    [200, 300) s absolute): the native pair, frozen means from those records, then the four filtered records; one process per record
    under the RSS monitor."""
    fix = os.path.join(rc.SCRATCH, "fixture_q2noisyf"); os.makedirs(os.path.join(fix, "cases"), exist_ok=True)
    sched = dict(shadow_end=40.0, ramp_end=60.0, t_total=300.0, retain=240.0, win_abs=((100.0, 200.0), (200.0, 300.0)), norm_abs=(100.0, 300.0))
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1"); rows = []
    def go(cases):
        for c in cases:
            cp = os.path.join(fix, "cases", c["id"] + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str); t0 = time.time()
            pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record_fixture", cp, fix], cwd=HERE, env=env); rss = 0.0
            while pr.poll() is None:
                time.sleep(1); r = q2._rss_gb(pr.pid); rss = max(rss, r) if np.isfinite(r) else rss
            res = json.load(open(os.path.join(fix, "results", c["id"] + ".json")))
            row = {k: res.get(k) for k in ("id", "arm", "status", "error", "run_s", "fast_s", "analysis_s", "component_bold_s", "component_bold_closure", "wall_s", "rss_after_phase_bytes", "c_witness",
                                           "negative_delivered_rate_samples", "delivered_min", "onset_delivered_min", "window_delivered_min", "common_normalization")}
            row.update(seed=c["seed"], rss_monitor_max_gb=rss, monitor_wall_s=time.time() - t0)
            if res["status"] != "ok":
                row["traceback"] = res.get("traceback", "")[-3000:]; rows.append(row); return False
            z = np.load(os.path.join(fix, "records", c["id"] + ".npz"))
            row["windows"] = [dict(rate_slow=float(np.median(z["bandpow"][w, 0, 1])), incoming_slow=float(np.median(z["bandpow"][w, 2, 1])), drive_slow=float(np.median(z["bandpow"][w, 3, 1])),
                                   bold=float(np.median(z["power"][2, w, 0])), fast_C=np.median(z["fast_bandpow"][w, 2], axis=1).tolist(), rate_rms=float(np.median(z["rate_window"][w, :, 1])),
                                   neg=int(z["nnegdeliv"][w].sum())) for w in range(2)]
            rows.append(row)
        return True
    ok = go(noisy_cases(**sched)[0])
    if ok:
        means = freeze_means(out_dir=fix); ok = go(noisy_cases(arms=FILTERED, means=means, **sched)[0])
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, schedule="shadow 0-40 s, ramp 40-60 s, total 300 s, retained 240 s, windows [100, 200) and [200, 300) s absolute; seeds 4101, 4102; staged means from the fixture natives",
               note="compressed implementation fixture, not a result", rows=rows)
    json.dump(out, open(os.path.join(OUT, "fixture.json"), "w"), indent=1, default=float)
    for r in rows:
        print(r["seed"], r["arm"], r["status"], "rss", round(r["rss_monitor_max_gb"], 2), "wall", round(r.get("wall_s") or 0), "neg", r.get("negative_delivered_rate_samples"), "closure", (r.get("component_bold_closure") or {}).get("pass"))
        for w in r.get("windows", []):
            print("   ", {k: (f"{v:.3g}" if isinstance(v, float) else v) for k, v in w.items() if k != "fast_C"}, "fast C", [f"{x:.3g}" for x in w["fast_C"]])
    return out


def run_main(release_commit, stage, deadline):
    """One worker, staged queue verified, checks required, RSS monitor, stop on failure; deadline is the absolute M deadline shared by
    both stages (set once at the native launch by chain_main). Refuses a stage already opened for this release. Returns the stop reason."""
    qf = os.path.join(OUT, f"queue_{stage}.json"); cases = json.load(open(qf))["queue"]; verify_queue(cases, stage)
    if not json.load(open(os.path.join(OUT, "checks.json"))).get("pass_all"):
        raise RuntimeError("checks did not pass")
    lp = os.path.join(OUT, "ledger.json")
    if os.path.exists(lp) and any(r.get("kind") == "block_open" and r.get("block") == f"fit_{BLOCK}_{stage}" and r.get("release") == release_commit for r in json.load(open(lp))["rows"]):
        raise RuntimeError(f"stage {stage} already opened for release {release_commit}: duplicate launch refused")
    ledger = rs.Ledger(lp); t_open = time.time(); t_end = float(deadline); pins = s3b.pins()
    for nm in ("r1_q2.py", "r1_q2onset.py", "r1_q2fast.py", "r1_delay.py", "r1_q2isominus.py", "r1_q2noisyf.py"):
        pins[f"manuscript/code/ping/{nm}"] = rc.sha(os.path.join(HERE, nm))
    ledger.add(kind="block_open", block=f"fit_{BLOCK}_{stage}", release=release_commit, spec=SPEC, t0=t_open, t_end=t_end, shared_deadline=t_end, workers=1, rss_ceiling_gb=RSS_CEILING_GB, pins=pins,
               git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), queue_sha=rc.sha(qf), checks_sha=rc.sha(os.path.join(OUT, "checks.json")))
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
        ledger.add(kind="job_done" if ok else "job_failed", job=c["id"], wall_s=wall, exit_code=pr.returncode, run_s=res.get("run_s"), fast_s=res.get("fast_s"), analysis_s=res.get("analysis_s"),
                   rss_monitor_max_gb=rss_max, error=res.get("error"), scratch_kept=res.get("scratch_kept"), delivered_min=res.get("delivered_min"), negative_delivered=res.get("negative_delivered_rate_samples"))
        if not ok:
            stop = f"stopped after the failure of {c['id']} (scratch preserved)"; ledger.add(kind="submissions_stopped", reason=stop)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}_{stage}", release=release_commit, t0=t_open, t1=time.time(), wall_s=time.time() - t_open, stopped=stop)
    return stop


# ------------------------------------------------------------------ retention and the guarded N -> M chain (Kaiti fde6370) ---------
def retire_or_keep(clos, base, ident, expected, emeta, sc, retire=None):
    """Retire scratch only when component-BOLD closure passed; otherwise keep the remaining scratch (rate, delivered input, direct noise)
    and record the diagnostic failure and paths. The trajectory archive is valid either way."""
    retire = rs.retire if retire is None else retire
    if clos.get("pass"):
        retire(base, ident, expected, emeta, scratch_root=rc.SCRATCH); return dict(retired=True)
    kept = sorted(p for p in sc.paths.values() if os.path.exists(p))
    return dict(retired=False, component_closure="failed: scratch preserved for diagnosis; no component attribution for this record", scratch_kept=kept)


def verify_block(out_dir, release, block, ids, rows=None):
    """Completion evidence for one released block: after its block_open for this release, exactly the queued ids as job_done, no
    job_failed, job_skipped or submissions_stopped, one block_done without a stop, result files with status ok, and archive hashes
    equal to both the result and the archive sidecar. Returns a list of problems (empty on success)."""
    rows = json.load(open(os.path.join(out_dir, "ledger.json")))["rows"] if rows is None else rows; bad = []
    op = [i for i, r in enumerate(rows) if r.get("kind") == "block_open" and r.get("release") == release and r.get("block") == block]
    if len(op) != 1:
        return [f"block_open rows for {block} at {release}: {len(op)}"]
    rows = rows[op[0]:]
    bad += [f"{r['kind']} {r.get('job')}" for r in rows if r.get("kind") in ("job_failed", "job_skipped", "submissions_stopped")]
    done = [r for r in rows if r.get("kind") == "block_done"]
    if len(done) != 1 or done[0].get("stopped"):
        bad.append(f"block_done rows {len(done)}, stop {done[0].get('stopped') if done else None}")
    ok = [r["job"] for r in rows if r.get("kind") == "job_done"]
    if sorted(ok) != sorted(ids) or len(ok) != len(ids):
        bad.append(f"job_done {ok} != queue {ids}")
    for i in ids:
        rp = os.path.join(out_dir, "results", i + ".json"); ap = os.path.join(out_dir, "records", i + ".npz")
        if not os.path.exists(rp) or not os.path.exists(ap):
            bad.append(f"missing result or archive: {i}"); continue
        res = json.load(open(rp)); side = json.load(open(ap[:-4] + ".json")); h = rc.sha(ap)
        if res.get("status") != "ok":
            bad.append(f"result not ok: {i}")
        if h != res.get("npz_sha256") or h != side.get("npz_sha256", res.get("npz_sha256")):
            bad.append(f"archive hash mismatch: {i}")
        cf = os.path.join(out_dir, "cases", i + ".json")
        if os.path.exists(cf) and json.load(open(cf)).get("release") not in (release, None):
            bad.append(f"case release differs: {i}")
    return bad


def verify_pins():
    d = json.load(open(os.path.join(rc.NOTES, "2026-10-22_kaiti_beating", "noisyf_review_pins.json")))["frozen_files"]
    return [p for p, h in d.items() if rc.sha(os.path.join(rc.ROOT, p)) != h]


def native_means_ok(release, out_dir=OUT):
    """Per native archive: case/release identity, finite 82-element mean vector, positive finite BOLD normalizations."""
    bad = []
    for seed in SEEDS:
        nid = f"s3b_{PREFIX}native_a1_b0.5_ell0.6_c100_seed{seed}_dt0.25ms"; z = np.load(os.path.join(out_dir, "records", nid + ".npz"))
        c = json.load(open(os.path.join(out_dir, "cases", nid + ".json")))
        if c.get("release") != release or c.get("seed") != seed or c["filter"]["arm"] != "native":
            bad.append(f"case identity: {nid}")
        rw = np.asarray(z["rate_window"][:, :, 0], float); b = rw.mean(axis=0); mu = np.asarray(z["bold_mu"], float)
        if b.shape != (82,) or not np.all(np.isfinite(b)) or not np.all(np.isfinite(mu)) or not np.all(mu > 0) or rw.shape[0] != 2:
            bad.append(f"mean or normalization invalid: {nid}")
    return bad


def chain_main(release, n_release="d7f76db", log_path=None, run=None, n_dir=None, wait_pid=None, poll_s=30.0):
    """N -> M chain. Waits for the N driver to exit, verifies N's four-case completion and the frozen dependencies, opens one absolute
    two-hour M deadline, runs the native pair, verifies it and its means, freezes the means, rebuilds and verifies the four filtered
    cases, runs them under the same deadline. Every transition and its evidence goes to chain_log.json; a lock refuses duplicates."""
    run = run_main if run is None else run; n_dir = n_dir or os.path.join(rc.NOTES, "2026-10-22_klaus_natc"); log_path = log_path or os.path.join(OUT, "chain_log.json")
    lock = log_path + ".lock"
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY); os.write(fd, f"{os.getpid()} {release}".encode()); os.close(fd)
    log = dict(release=release, n_release=n_release, driver_sha256=rc.sha(os.path.abspath(__file__)), steps=[])
    def step(name, **kw):
        log["steps"].append(dict(step=name, time=time.strftime("%Y-%m-%d %H:%M:%S %Z"), **kw)); json.dump(log, open(log_path, "w"), indent=1, default=str)
    if wait_pid:
        while True:
            try:
                os.kill(int(wait_pid), 0); time.sleep(poll_s)
            except OSError:
                break
    n_ids = [c["id"] for c in json.load(open(os.path.join(n_dir, "queue.json")))["queue"]]
    bad = verify_block(n_dir, n_release, "fit_q2natc", n_ids) + [f"frozen pin changed: {p}" for p in verify_pins()]
    step("verify_N", ids=n_ids, problems=bad)
    if bad:
        return 1
    deadline = time.time() + HOURS_CEILING * 3600.0; step("open_M", deadline=deadline, queue_native_sha256=rc.sha(os.path.join(OUT, "queue_native.json")))
    stop = run(release, "native", deadline); m_ids = [c["id"] for c in json.load(open(os.path.join(OUT, "queue_native.json")))["queue"]]
    bad = ([f"stop: {stop}"] if stop else []) + verify_block(OUT, release, f"fit_{BLOCK}_native", m_ids) + native_means_ok(release)
    step("verify_M_native", ids=m_ids, problems=bad)
    if bad:
        return 1
    try:
        cases = plan_filtered_main(); qsha = rc.sha(os.path.join(OUT, "queue_filtered.json"))
        means = json.load(open(os.path.join(OUT, "queue_filtered.json")))["manifest"]["frozen_means"]
        for sd, v in means.items():
            b = np.load(os.path.join(rc.ROOT, v["file"])); src = os.path.join(rc.ROOT, v["source"])
            ref = np.asarray(np.load(src)["rate_window"][:, :, 0], float).mean(axis=0)
            if not np.array_equal(b, ref) or s3.sha_arr(b) != v["sha"] or rc.sha(src) != v["source_sha256"]:
                raise RuntimeError(f"frozen mean for seed {sd} differs from its source")
        order = [(c["seed"], c["filter"]["arm"]) for c in cases]
        if order != [(4101, "hpass"), (4101, "lpass"), (4102, "hpass"), (4102, "lpass")]:
            raise RuntimeError(f"filtered order {order}")
    except Exception as e:
        step("plan_filtered", problems=[repr(e)]); return 1
    step("plan_filtered", queue_filtered_sha256=qsha, frozen_means=means, order=order, problems=[])
    if time.time() > deadline:
        step("deadline", problems=["shared M deadline passed before the filtered stage"]); return 1
    stop = run(release, "filtered", deadline); f_ids = [c["id"] for c in cases]
    bad = ([f"stop: {stop}"] if stop else []) + verify_block(OUT, release, f"fit_{BLOCK}_filtered", f_ids)
    step("verify_M_filtered", ids=f_ids, problems=bad, final_driver_sha256=rc.sha(os.path.abspath(__file__)))
    return 1 if bad else 0


def selftest_chain():
    """Rejection paths of verify_block on synthetic ledgers/results (missing, failed, skipped, wrong release, wrong hash, stopped) and
    the success path; retire_or_keep both branches; the duplicate-launch lock. No production run."""
    import tempfile
    out = {}
    with tempfile.TemporaryDirectory() as td:
        for d in ("results", "records", "cases"):
            os.makedirs(os.path.join(td, d))
        ids = ["a", "b"]
        for i in ids:
            np.savez(os.path.join(td, "records", i + ".npz"), x=np.arange(3)); h = rc.sha(os.path.join(td, "records", i + ".npz"))
            json.dump(dict(npz_sha256=h), open(os.path.join(td, "records", i + ".json"), "w")); json.dump(dict(status="ok", npz_sha256=h), open(os.path.join(td, "results", i + ".json"), "w"))
            json.dump(dict(release="R1"), open(os.path.join(td, "cases", i + ".json"), "w"))
        good = [dict(kind="block_open", block="B", release="R1"), dict(kind="job_done", job="a"), dict(kind="job_done", job="b"), dict(kind="block_done", stopped=None)]
        out["success"] = verify_block(td, "R1", "B", ids, good) == []
        out["wrong_release"] = bool(verify_block(td, "R2", "B", ids, good))
        out["missing_job"] = bool(verify_block(td, "R1", "B", ids, good[:2] + good[3:]))
        out["failed_job"] = bool(verify_block(td, "R1", "B", ids, good[:2] + [dict(kind="job_failed", job="b")] + good[3:]))
        out["skipped_job"] = bool(verify_block(td, "R1", "B", ids, good[:2] + [dict(kind="job_skipped", job="b")] + good[3:]))
        out["stopped_block"] = bool(verify_block(td, "R1", "B", ids, good[:3] + [dict(kind="block_done", stopped="x")]))
        out["no_block_done"] = bool(verify_block(td, "R1", "B", ids, good[:3]))
        json.dump(dict(status="ok", npz_sha256="0" * 64), open(os.path.join(td, "results", "b.json"), "w")); out["wrong_hash"] = bool(verify_block(td, "R1", "B", ids, good))
        json.dump(dict(status="failed", npz_sha256=rc.sha(os.path.join(td, "records", "b.npz"))), open(os.path.join(td, "results", "b.json"), "w")); out["result_not_ok"] = bool(verify_block(td, "R1", "B", ids, good))
        os.remove(os.path.join(td, "records", "b.npz")); out["missing_archive"] = bool(verify_block(td, "R1", "B", ids, good))
        class _Sc:
            paths = dict(r=os.path.join(td, "cases", "a.json"))
        called = []
        r1 = retire_or_keep({"pass": True}, "base", {}, {}, {}, _Sc, retire=lambda *a, **k: called.append(1))
        r2 = retire_or_keep({"pass": False}, "base", {}, {}, {}, _Sc, retire=lambda *a, **k: called.append(2))
        out["retire_on_pass"] = bool(r1["retired"] and called == [1]); out["keep_on_fail"] = bool(not r2["retired"] and r2["scratch_kept"] and called == [1])
        lp = os.path.join(td, "chain_log.json"); open(lp + ".lock", "w").write("x")
        try:
            chain_main("R1", log_path=lp, run=lambda *a: None); out["duplicate_refused"] = False
        except FileExistsError:
            out["duplicate_refused"] = True
        os.remove(lp + ".lock"); nd = os.path.join(td, "n"); os.makedirs(os.path.join(nd, "results")); json.dump(dict(queue=[dict(id="q")]), open(os.path.join(nd, "queue.json"), "w"))
        json.dump(dict(rows=[dict(kind="block_open", block="fit_q2natc", release="d7f76db")]), open(os.path.join(nd, "ledger.json"), "w")); calls = []
        rcode = chain_main("R1", log_path=lp, run=lambda *a: calls.append(a), n_dir=nd); out["incomplete_N_blocks_M"] = bool(rcode == 1 and calls == [] and json.load(open(lp))["steps"][0]["problems"])
    out["pins_unchanged"] = verify_pins() == []
    out["pass_all"] = all(out.values()); json.dump(out, open(os.path.join(OUT, "chain_selftest.json"), "w"), indent=1); print(json.dumps(out, indent=1))
    return out


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        checks_main()
    elif cmd == "plan":
        plan_main()
    elif cmd == "plan_filtered":
        plan_filtered_main()
    elif cmd == "fixture":
        fixture_main()
    elif cmd == "chain":
        sys.exit(chain_main(sys.argv[2], wait_pid=(int(sys.argv[3]) if len(sys.argv) > 3 else None)))
    elif cmd == "selftest_chain":
        selftest_chain()
    elif cmd == "record":
        r = record_noisyf(sys.argv[2], out_dir=OUT, scratch_root=SCRATCH); sys.exit(0 if r["status"] == "ok" else 1)
    elif cmd == "record_fixture":
        r = record_noisyf(sys.argv[2], out_dir=sys.argv[3], scratch_root=os.path.join(rc.SCRATCH, "fit_q2noisyf_fixture")); sys.exit(0 if r["status"] == "ok" else 1)
    else:
        raise SystemExit(__doc__)
