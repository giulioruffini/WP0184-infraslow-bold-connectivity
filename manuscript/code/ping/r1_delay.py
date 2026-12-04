"""Delayed long-range transmission for the native NMM1 PING network (Kaiti's fiber_length_pilot.md, 560f7ac; K: tau_ij = D_ij / v
with real fiber lengths and one homogeneous velocity). A separate path beside the frozen kernels (r1_core.native_chunk,
r1_stage3b.native_chunk_noisy), which stay untouched.

Field: dX_i/dt = f(X_i, p_i) / ts + gain G C_i(t) / ts with C_i(t) = sum_j W_ij [a_j(t - tau_ij) - m_j], the sender rate
a_j = S(x0 + x2 + x4) read from a per-node history of grid-point rates and rate derivatives (ring buffer of L slots). Each RK4
stage at t_n + c h queries the senders at s = n + c - d_ij in step units (d_ij = tau_ij / h, fractional, never rounded): the
bracketing grid points q = floor(s), q + 1 and cubic Hermite interpolation with the stored derivatives (the derivative at a
grid point is S'(v) dv/dt from the K1 drift of that step, so the derivative stored at t = 0 is the right derivative there);
the prehistory is the constant x(0) (a = a_0, derivative 0) and any query with q + 1 <= 0 returns a_0. Edges with d == 0
exactly are evaluated on the current RK4 stage and reproduce the frozen arithmetic; positive delays shorter than one step
(0 < d < 1) have no representation in this scheme and are refused by validate_delays before any integration (no rounding,
no clamping, no bypass); invalid inputs (non-finite or non-positive velocity or step, shape mismatch, missing or non-positive
length on an active edge) are refused the same way. The same delayed arrival feeds the field, the delivered-input accumulators (u_i = p_i + C_i at t_{n+1}), the
incoming signal C_i and its 5-Hz filter, the analysis drive X = 270 r_f + p + C_f, the exported drive, and the retained
1-ms snapshots (raw rate, total P2 voltage x0 + x2 + x4, external-input synaptic voltage x4, actual C). Delays are physical
seconds; nothing multiplies them by the acceleration factor k.

    python r1_delay.py check                  # implementation checks (writes checks_delay.json beside this file's block output)
    python r1_delay.py record <case.json>     # one record (worker)
    python r1_delay.py run <queue.json>       # run a queue of cases with two workers, then score (R1_FIT_BLOCK selects the block)
"""
import glob, json, os, shutil, subprocess, sys, time, traceback
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nodes, network_compare as nk, noise_compare as nc, sampler_nb as sn
import r1_core as rc, r1_observe as ro, r1_store as rs, r1_stage3 as s3, r1_fc_score_saved as fs
import r1_stage3b as s3b
import r1_signal_io as sio

RMAX = float(nodes.R_MAX); RS = float(nodes.R_SLOPE)
SNAP_S = 1e-3                                         # retained snapshot cadence (Kaiti: 1 ms, snapshots, not anti-aliased estimates)
EXCERPT_S = 2.0                                       # native-cadence excerpts of the four quantities at the start of each scored window
OUT = s3b.OUT; SCRATCH = s3b.SCRATCH; WORKERS = s3b.WORKERS


# ------------------------------------------------------------------ kernel --------------------------------
@njit(cache=True)
def _hermite(p0, p1, d0, d1, th, dt):
    t2 = th * th; t3 = t2 * th
    return (2.0 * t3 - 3.0 * t2 + 1.0) * p0 + (t3 - 2.0 * t2 + th) * dt * d0 + (-2.0 * t3 + 3.0 * t2) * p1 + (t3 - t2) * dt * d1


@njit(cache=True)
def _coupling_delay(a_cur, rp, ci, wv, dq, m, hist_a, hist_d, L, step, c, dt, v):
    """v_i = sum_q wv_q (a_j(t_step + c h - tau_q) - m_j); a_cur holds the current-stage rates for zero-delay edges (d == 0 exactly).
    Positive delays below one step are not representable here (the history slot of the current step is written after stage 1) and
    are refused by validate_delays before any integration."""
    N = v.size
    for i in range(N):
        acc = 0.0
        for q in range(rp[i], rp[i + 1]):
            j = ci[q]; d = dq[q]
            if d == 0.0:
                aj = a_cur[j]
            else:
                s = step + c - d; qf = np.floor(s); qi = int(qf); th = s - qf
                if qi + 1 <= 0:
                    aj = hist_a[j, 0]
                elif th == 0.0:
                    aj = hist_a[j, qi % L]
                else:
                    aj = _hermite(hist_a[j, qi % L], hist_a[j, (qi + 1) % L], hist_d[j, qi % L], hist_d[j, (qi + 1) % L], th, dt)
            acc += wv[q] * (aj - m[j])
        v[i] = acc


@njit(cache=True)
def _drift_c(X, par, ts, G, port, gain, v, out, f):
    N, n = X.shape
    for i in range(N):
        sn.rhs1(X[i], par[i], f)
        for k in range(n):
            out[i, k] = f[k] / ts
        out[i, port] += gain * G * v[i] / ts


@njit(cache=True)
def native_chunk_delay(X, par, ts, dt, nsteps, k0, kw, rp, ci, wv, dq, G, m, port, gain, x0, pr, pim, coef, fst, fc, hist_a, hist_d, L,
                       er, ez, esnap, out_r, out_zp, out_raw, out_c, out_sr, out_sv, out_sx4, out_sc, exlo, exhi, out_exv, out_exx4, out_exc,
                       wlo, whi, usum, usq, umin, umax, rmin, rmax, pvmin, pvmax, nneg, nhigh, rmax_bound):
    """RK4 at the fixed step with delayed senders. k0: absolute step of the chunk start (history indexing); kw: the step offset
    for the window accumulators (segment-local). Returns (status, nr, nz, nraw, nsnap)."""
    N, n = X.shape
    f = np.empty(n); a = np.empty(N); v = np.empty(N); lx = np.empty(N); last = np.empty(N)
    K1 = np.empty((N, n)); K2 = np.empty((N, n)); K3 = np.empty((N, n)); K4 = np.empty((N, n)); XP = np.empty((N, n))
    h2 = 0.5 * dt; h6 = dt / 6.0
    nr = 0; nz = 0; nw = 0; ns = 0; nwin = wlo.size; nex = exlo.size
    for jstep in range(nsteps):
        step = k0 + jstep; sloc = kw + jstep
        for j in range(N):
            a[j] = nk._sender(1, X[j])
        _coupling_delay(a, rp, ci, wv, dq, m, hist_a, hist_d, L, step, 0.0, dt, v)
        _drift_c(X, par, ts, G, port, gain, v, K1, f)
        slot = step % L
        for j in range(N):
            sj = a[j]; hist_a[j, slot] = sj; hist_d[j, slot] = RS * sj * (1.0 - sj / RMAX) * (K1[j, 0] + K1[j, 2] + K1[j, 4])
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K1[i, k]
        for j in range(N):
            a[j] = nk._sender(1, XP[j])
        _coupling_delay(a, rp, ci, wv, dq, m, hist_a, hist_d, L, step, 0.5, dt, v)
        _drift_c(XP, par, ts, G, port, gain, v, K2, f)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K2[i, k]
        for j in range(N):
            a[j] = nk._sender(1, XP[j])
        _coupling_delay(a, rp, ci, wv, dq, m, hist_a, hist_d, L, step, 0.5, dt, v)
        _drift_c(XP, par, ts, G, port, gain, v, K3, f)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + dt * K3[i, k]
        for j in range(N):
            a[j] = nk._sender(1, XP[j])
        _coupling_delay(a, rp, ci, wv, dq, m, hist_a, hist_d, L, step, 1.0, dt, v)
        _drift_c(XP, par, ts, G, port, gain, v, K4, f)
        for i in range(N):
            for k in range(n):
                X[i, k] = X[i, k] + h6 * (K1[i, k] + 2.0 * K2[i, k] + 2.0 * K3[i, k] + K4[i, k])
                if not np.isfinite(X[i, k]):
                    return 1, nr, nz, nw, ns
        for j in range(N):
            a[j] = nk._sender(1, X[j])
        _coupling_delay(a, rp, ci, wv, dq, m, hist_a, hist_d, L, step + 1, 0.0, dt, v)      # delayed arrival at t_{n+1}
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
                u = par[i] + Ci
                for ww in range(nwin):
                    if sloc >= wlo[ww] and sloc < whi[ww]:
                        usum[ww, i] += u; usq[ww, i] += u * u
                        if u < umin[ww, i]:
                            umin[ww, i] = u
                        if u > umax[ww, i]:
                            umax[ww, i] = u
        if (step + 1) % er == 0:
            for i in range(N):
                out_r[i, nr] = last[i]; out_c[i, nr] = lx[i]
            nr += 1
        if (step + 1) % ez == 0:
            for i in range(N):
                zr = 0.0; zi = 0.0
                for k in range(n):
                    dd = X[i, k] - x0[i, k]
                    zr += pr[i, k] * dd; zi -= pim[i, k] * dd
                out_zp[i, nz] = zr + 1j * zi
            nz += 1
        for i in range(N):
            out_raw[i, nw] = a[i]
        nw += 1
        if esnap > 0 and (step + 1) % esnap == 0:
            for i in range(N):
                out_sr[i, ns] = a[i]; out_sv[i, ns] = X[i, 0] + X[i, 2] + X[i, 4]; out_sx4[i, ns] = X[i, 4]; out_sc[i, ns] = G * v[i]
            ns += 1
        for e in range(nex):
            if step + 1 >= exlo[e] and step + 1 < exhi[e]:
                idx = step + 1 - exlo[e]
                for i in range(N):
                    out_exv[e, i, idx] = X[i, 0] + X[i, 2] + X[i, 4]; out_exx4[e, i, idx] = X[i, 4]; out_exc[e, i, idx] = G * v[i]
    return 0, nr, nz, nw, ns


# ------------------------------------------------------------------ delays from lengths -------------------
def delays_from_lengths(L_mm, v_m_s, W, dt):
    """tau_ij = L_ij / v in seconds on the active edges of W (sender j to receiver i, SC orientation), d_ij = tau_ij / dt in
    step units aligned with rc.csr(W); the step delays stay fractional. Returns tau, dq and the edge statistics."""
    L_mm = np.asarray(L_mm, float); W = np.asarray(W, float); act = W > 0
    tau = np.where(act, L_mm / 1000.0 / float(v_m_s), 0.0)
    rp, ci, wv = rc.csr(W); dq = np.empty(ci.size)
    for i in range(W.shape[0]):
        for q in range(rp[i], rp[i + 1]):
            dq[q] = tau[i, ci[q]] / dt
    act_q = wv > 0
    stats = dict(velocity_m_s=float(v_m_s), dt=float(dt), n_active=int(act_q.sum()), n_zero=int(np.sum(dq[act_q] == 0.0)), n_substep=int(np.sum((dq[act_q] > 0.0) & (dq[act_q] < 1.0))),
                 d_min_steps=float(dq[act_q].min()) if act_q.any() else 0.0, d_max_steps=float(dq[act_q].max()) if act_q.any() else 0.0,
                 tau_min_s=float(tau[act].min()) if act.any() else 0.0, tau_max_s=float(tau[act].max()) if act.any() else 0.0, tau_mean_s=float(tau[act].mean()) if act.any() else 0.0,
                 length_min_mm=float(L_mm[act].min()) if act.any() else 0.0, length_max_mm=float(L_mm[act].max()) if act.any() else 0.0, missing_length_on_active_edge=int(np.sum(act & ~(L_mm > 0))))
    return tau, dq, stats


def validate_delays(dq, dt, W=None, L_mm=None, v=None):
    """Refuse what the kernel cannot represent or what a production edge must not carry: non-finite or non-positive step or
    velocity, shape mismatch, non-finite or negative delays, positive delays below one step, and (when the lengths and the
    network are given) active edges without a finite positive length. Returns the delay statistics on success."""
    dq = np.asarray(dq, float)
    if not (np.isfinite(dt) and dt > 0):
        raise ValueError(f"integration step must be finite and positive, got {dt}")
    if v is not None and not (np.isfinite(v) and v > 0):
        raise ValueError(f"conduction velocity must be finite and positive, got {v}")
    if not np.all(np.isfinite(dq)) or np.any(dq < 0):
        raise ValueError("delays must be finite and nonnegative")
    sub = (dq > 0.0) & (dq < 1.0)
    if sub.any():
        raise ValueError(f"{int(sub.sum())} edges have positive delays below one integration step ({dt} s); no sub-step method exists, refusing")
    if L_mm is not None and W is not None:
        L_mm = np.asarray(L_mm, float); W = np.asarray(W, float)
        if L_mm.shape != W.shape:
            raise ValueError(f"length matrix shape {L_mm.shape} differs from the network {W.shape}")
        act = W > 0; bad = act & ~(np.isfinite(L_mm) & (L_mm > 0))
        if bad.any():
            raise ValueError(f"{int(bad.sum())} active edges lack a finite positive length")
    return dict(n_edges=int(dq.size), n_zero=int(np.sum(dq == 0.0)), d_min_positive_steps=(float(dq[dq > 0].min()) if np.any(dq > 0) else None), d_max_steps=float(dq.max()) if dq.size else 0.0)


def history_length(dq):
    return int(np.ceil(float(np.max(dq)) if dq.size else 0.0)) + 2


def hist_init(x_init, L):
    """Constant prehistory x(t) = x(0): every slot holds a_0 with derivative 0."""
    X = np.asarray(x_init, float); N = X.shape[0]; a0 = np.array([nk._sender(1, X[i]) for i in range(N)])
    return np.repeat(a0[:, None], L, 1).copy(), np.zeros((N, L))


# ------------------------------------------------------------------ runners -------------------------------
def run_native_delay(x_init, par, G, m, dt, T, net_csr, dq, L, modal, hist, step0=0, fst=None, fc=None, windows=(), chunk=100_000, k=rc.K, sink=None, ex=None, snapshots=True):
    """Chunked integration of T seconds with delayed senders; hist = (hist_a, hist_d) is mutated and returned; step0 is the
    absolute step of x_init (history indexing); windows are relative to x_init. Sinks: r, zp, raw, c (scratch) and sr, sv,
    sx4, sc (retained snapshots). ex = dict(lo=absolute steps, hi=absolute steps, v, x4, c arrays) native-cadence excerpts."""
    X = np.array(x_init, float).copy(); N = X.shape[0]
    par = np.asarray(par, float).copy(); m = np.broadcast_to(np.asarray(m, float), (N,)).copy()
    nsteps = rc.steps(T, dt); er = rc.steps(rc.STORE_R, dt); ez = rc.steps(rc.STORE_Z, dt); esnap = rc.steps(SNAP_S, dt) if snapshots else 0
    if nsteps % ez or nsteps % er or (esnap and nsteps % esnap):
        raise ValueError("duration must be a whole number of storage intervals")
    rp, ci, wv = net_csr; dq = np.asarray(dq, float); validate_delays(dq, dt)
    if dq.size != ci.size:
        raise ValueError(f"delay vector has {dq.size} entries for {ci.size} network edges")
    if L < history_length(dq):
        raise ValueError(f"history buffer of {L} slots is shorter than the delays need ({history_length(dq)})")
    x0 = np.asarray(modal[0], float); pc = np.asarray(modal[1], complex)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
    hist_a, hist_d = hist
    r_init = np.array([nk._sender(1, X[i]) for i in range(N)])
    fst = (np.array([nc.filter_init(coef, r_init[i]) for i in range(N)]) if fst is None else np.array(fst, float).copy())
    if fc is None:                                                      # incoming filter at its constant-history value C(0)
        v0 = np.empty(N); _coupling_delay(r_init, rp, ci, wv, dq, m, hist_a, hist_d, L, step0, 0.0, dt, v0); c_init = float(G) * v0
        fc = np.array([nc.filter_init(coef, c_init[i]) for i in range(N)])
    else:
        fc = np.array(fc, float).copy(); c_init = None
    wlo, whi = rc.window_steps(windows, dt); nwn = len(windows)
    acc = dict(usum=np.zeros((nwn, N)), usq=np.zeros((nwn, N)), umin=np.full((nwn, N), np.inf), umax=np.full((nwn, N), -np.inf),
               rmin=np.full(N, np.inf), rmax=np.full(N, -np.inf), pvmin=np.full(N, np.inf), pvmax=np.full(N, -np.inf), nneg=np.zeros(N, np.int64), nhigh=np.zeros(N, np.int64))
    mem = None
    if sink is None:
        mem = dict(r=np.empty((N, nsteps // er)), zp=np.empty((N, nsteps // ez), complex), raw=np.empty((N, nsteps)), c=np.empty((N, nsteps // er)),
                   sr=np.empty((N, nsteps // esnap if esnap else 0)), sv=np.empty((N, nsteps // esnap if esnap else 0)), sx4=np.empty((N, nsteps // esnap if esnap else 0)), sc=np.empty((N, nsteps // esnap if esnap else 0)))
        def sink(kind, start, block):
            mem[kind][:, start:start + block.shape[1]] = block
    if ex is None:
        exlo = np.zeros(0, np.int64); exhi = np.zeros(0, np.int64); exv = np.zeros((0, N, 1)); exx4 = np.zeros((0, N, 1)); exc = np.zeros((0, N, 1))
    else:
        exlo = np.asarray(ex["lo"], np.int64); exhi = np.asarray(ex["hi"], np.int64); exv = ex["v"]; exx4 = ex["x4"]; exc = ex["c"]
    cmax = max(chunk // ez, 1) * ez
    if esnap:
        cmax = max(cmax // esnap, 1) * esnap
    br = np.empty((N, cmax // er)); bz = np.empty((N, cmax // ez), complex); bw = np.empty((N, cmax)); bc = np.empty((N, cmax // er))
    nsn = cmax // esnap if esnap else 1; bsr = np.empty((N, nsn)); bsv = np.empty((N, nsn)); bsx4 = np.empty((N, nsn)); bsc = np.empty((N, nsn))
    pos = dict(r=0, zp=0, raw=0, c=0, sr=0, sv=0, sx4=0, sc=0); s = 0
    while s < nsteps:
        mm = min(cmax, nsteps - s)
        st, nr, nz, nw, ns = native_chunk_delay(X, par, 1.0 / k, dt, mm, step0 + s, s, rp, ci, wv, dq, float(G), m, rc.PORT, rc.B_GAIN, x0, pc.real.copy(), pc.imag.copy(),
                                                coef, fst, fc, hist_a, hist_d, int(L), er, ez, esnap, br, bz, bw, bc, bsr, bsv, bsx4, bsc, exlo, exhi, exv, exx4, exc, wlo, whi,
                                                acc["usum"], acc["usq"], acc["umin"], acc["umax"], acc["rmin"], acc["rmax"], acc["pvmin"], acc["pvmax"], acc["nneg"], acc["nhigh"], float(nodes.R_MAX))
        if st:
            raise FloatingPointError(f"nonfinite state in chunk starting at absolute step {step0 + s}")
        sink("r", pos["r"], br[:, :nr]); sink("zp", pos["zp"], bz[:, :nz]); sink("raw", pos["raw"], bw[:, :nw]); sink("c", pos["c"], bc[:, :nr])
        if esnap:
            sink("sr", pos["sr"], bsr[:, :ns]); sink("sv", pos["sv"], bsv[:, :ns]); sink("sx4", pos["sx4"], bsx4[:, :ns]); sink("sc", pos["sc"], bsc[:, :ns])
        pos["r"] += nr; pos["zp"] += nz; pos["raw"] += nw; pos["c"] += nr; pos["sr"] += ns; pos["sv"] += ns; pos["sx4"] += ns; pos["sc"] += ns; s += mm
    return dict(mem=mem, counts=pos, acc=acc, final=X, filter_coef=coef, filter_init=r_init, filter_final=fst, fc_init=c_init, fc_final=fc, hist=(hist_a, hist_d), step_final=step0 + nsteps,
                window_steps=(whi - wlo).astype(float), dt=dt, T=T, G=float(G), k=k)


class DelayScratch(s3.Scratch):
    """Scratch memmaps r, zp, raw, c (deleted at retirement) and, when snapshots is True, retained 1-ms snapshot files in the signals folder."""
    def __init__(self, root, cid, N, dt, T, signal_dir, snapshots=True):
        super().__init__(root, cid, N, dt, T, store_raw=True)
        n = rc.steps(T, dt); er = rc.steps(rc.STORE_R, dt); esnap = rc.steps(SNAP_S, dt)
        self.paths["c"] = os.path.join(root, f"{cid}_c.dat")
        if os.path.exists(self.paths["c"]):
            raise FileExistsError(self.paths["c"])
        self.maps["c"] = np.memmap(self.paths["c"], dtype=float, mode="w+", shape=(N, n // er)); self.pos["c"] = 0
        os.makedirs(signal_dir, exist_ok=True); self.retained = {}; self.snapshots = bool(snapshots)
        for kind, name in ((("sr", "rate"), ("sv", "voltage_p2"), ("sx4", "voltage_x4"), ("sc", "incoming_c")) if self.snapshots else ()):
            p = os.path.join(signal_dir, f"snap_{name}_1ms.npy")
            if os.path.exists(p):
                raise FileExistsError(p)
            self.maps[kind] = np.lib.format.open_memmap(p, mode="w+", dtype=np.float64, shape=(N, n // esnap)); self.pos[kind] = 0; self.retained[kind] = p


def run_record_fit_delay(S, c, x0, p, G, m, modal, scratch, dq, L, ex, log=None):
    """Segmented delayed integration (10-s segments) with the history buffer, filters and absolute step carried across segments."""
    N = S["net"]["N"]; dt = c["dt"]; T = c["T"]; csr = S["net"]["csr"] if G > 0 else (np.zeros(N + 1, np.int64), np.zeros(0, np.int64), np.zeros(0))
    dq_run = dq if G > 0 else np.zeros(0)
    wins = [tuple(w) for w in c["windows"]] + [tuple(c["norm"])]
    X = np.array(x0, float).copy(); hist = hist_init(X, L); fst = None; fc = None; f_init = None; c_init = None; acc = None; offsets = dict(r=0, zp=0, raw=0, c=0, sr=0, sv=0, sx4=0, sc=0)
    n_total = rc.steps(T, dt); n_seg = rc.steps(s3.SEGMENT_S, dt); step = 0; segs = 0; t_start = time.time()
    while step < n_total:
        n_this = min(n_seg, n_total - step); t0 = step * dt; seg_len = n_this * dt
        local_w = [(max(lo - t0, 0.0), max(hi - t0, 0.0)) for lo, hi in wins]; local_w = [(lo, hi) for lo, hi in local_w if hi > lo]
        sink = lambda kind, start, block: scratch.sink(kind, offsets[kind] + start, block)
        o = run_native_delay(X, p, G, m, dt, seg_len, csr, dq_run, L, modal, hist, step0=step, fst=fst, fc=fc, windows=local_w if local_w else (), chunk=rc.steps(min(seg_len, 1.0), dt), sink=sink, ex=ex, snapshots=getattr(scratch, "snapshots", True))
        if f_init is None:
            f_init = o["filter_init"]; c_init = o["fc_init"]
        X, fst, fc, hist = o["final"], o["filter_final"], o["fc_final"], o["hist"]
        for k in o["counts"]:
            offsets[k] += o["counts"][k]
        acc = s3._merge_acc(acc, o["acc"], wins, t0); step += n_this; segs += 1
        if log is not None and segs % 30 == 0:
            log(f"{c['id']} {step * dt:.0f}/{T:.0f} s, {time.time() - t_start:.0f} s wall")
    return dict(final=X, filter_init=np.asarray(f_init, float), filter_final=np.asarray(fst, float), fc_init=np.asarray(c_init, float), fc_final=np.asarray(fc, float), hist_a_final=hist[0], hist_d_final=hist[1],
                step_final=step, acc=acc, counts=offsets, segments=segs, n_steps=n_total)


# ------------------------------------------------------------------ analysis and export with the delayed drive ---------
def analyze_record_fit_delay(S, c, scratch, run, p, G, m):
    """r1_stage3b.analyze_record_fit with the drive X = 270 r_f + p + C_f from the recorded delayed incoming signal (no ro.drive)."""
    N = S["net"]["N"]; W = S["net"]["W"]; dt = c["dt"]; wins = [tuple(w) for w in c["windows"]]; norm = tuple(c["norm"]); wn = len(wins)
    r = scratch.maps["r"]; zp = scratch.maps["zp"]; raw = scratch.maps["raw"]; C = np.asarray(scratch.maps["c"])
    R = np.asarray(r)
    if not np.all(np.isfinite(R)) or not np.all(np.isfinite(C)):
        raise FloatingPointError("nonfinite filtered rate or incoming signal in the record")
    t05 = ro.times(R.shape[1], rc.STORE_R); t1 = ro.times(zp.shape[1], rc.STORE_Z); norm_mask = ro.mask(t05, *norm)
    X = rc.M_LOCAL * R + np.asarray(p, float)[:, None] + C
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


def export_signals_delay(out_dir, c, net, p, G, m, scratch, arrays, ex, ex_lo_s):
    """r1_signal_io.export_signals with the delayed drive, native excerpts of rate, P2 voltage, x4 and C in both scored windows,
    and the retained 1-ms snapshot files described in signals.json."""
    os.makedirs(out_dir, exist_ok=True); N = net["N"]; labels = list(net["labels"]); maps = scratch.maps
    R = np.asarray(maps["r"]); C = np.asarray(maps["c"]); X = rc.M_LOCAL * R + np.asarray(p, float)[:, None] + C
    t05 = ro.times(R.shape[1], rc.STORE_R); norm_mask = ro.mask(t05, *c["norm"])
    per = rc.steps(sio.GRID_S, rc.STORE_R); idx = np.arange(per - 1, R.shape[1], per); t_out = t05[idx]
    if not np.allclose(t_out, sio.GRID_S * np.arange(1, idx.size + 1), rtol=0, atol=1e-9) or idx.size != rc.steps(c["T"], sio.GRID_S):
        raise RuntimeError("the 0.1-s grid does not land on the 0.5-ms samples")
    exn = [labels.index(l) for l in sio.EXCERPT_LABELS]
    B = np.full((N, idx.size), np.nan); mu = np.zeros(N); status = np.zeros(N, np.int64); bex = {}
    for i in range(N):
        bi, mu_i = ro.bold(X[i], norm_mask, rc.STORE_R); mu[i] = mu_i
        if bi is None:
            status[i] = s3.STATUS["unassessed"]; continue
        B[i] = bi[idx]
        if i in exn:
            bex[i] = bi
    ok = status == s3.STATUS["pass"]
    checks = dict(bold_mu_equals_archive=bool(np.array_equal(mu[ok], np.asarray(arrays["bold_mu"])[ok])), bold_status_equals_archive=bool(np.array_equal(status, np.asarray(arrays["bold_status"]))),
                  n_unassessed_nodes=int(np.sum(~ok)), excerpt_nodes={l: int(i) for l, i in zip(sio.EXCERPT_LABELS, exn)})
    sub = np.array(["_" not in l for l in labels]); lab = np.array(labels)
    np.savez(os.path.join(out_dir, "bold_0p1s.npz"), t_s=t_out, bold=B, bold_mu=mu, bold_status=status, labels=lab, subcortical=sub, windows=np.array(c["windows"], float), norm=np.array(c["norm"], float))
    raw = maps["raw"]; traw = ro.times(raw.shape[1], c["dt"]); exc = dict(nodes=np.array(exn, np.int64), labels=np.array(sio.EXCERPT_LABELS))
    for e, lo in enumerate(ex_lo_s):
        hi = lo + EXCERPT_S; mraw = ro.mask(traw, lo, hi); m05 = ro.mask(t05, lo, lo + 30.0); tag = f"w{e + 1}"
        exc[f"{tag}_t_raw_s"] = traw[mraw]; exc[f"{tag}_rate_raw_all82"] = np.stack([np.asarray(raw[i])[mraw] for i in range(N)])
        exc[f"{tag}_voltage_p2_all82"] = ex["v"][e]; exc[f"{tag}_voltage_x4_all82"] = ex["x4"][e]; exc[f"{tag}_incoming_c_all82"] = ex["c"][e]
        exc[f"{tag}_t05_s"] = t05[m05]; exc[f"{tag}_rate_filtered"] = R[exn][:, m05]; exc[f"{tag}_incoming_c_filtered"] = C[exn][:, m05]; exc[f"{tag}_drive"] = X[exn][:, m05]
        exc[f"{tag}_bold"] = np.stack([bex[i][m05] if i in bex else np.full(int(m05.sum()), np.nan) for i in exn])
    np.savez(os.path.join(out_dir, "excerpts_native.npz"), **exc)
    info = dict(case=c["id"], created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks=checks, delays=c.get("delays"),
                schema=dict(bold_0p1s="all 82 actual BOLD traces at t = 0.1 j s (every 200th sample of the 0.5-ms linear_exact BOLD of X / mu - 1 with X = 270 r_f + p + C_f, C the delayed incoming signal); bold_mu the normalization mean over the norm interval; bold_status 0 pass, 2 unassessed",
                            excerpts_native="per scored window w1/w2, 2 s from the window start at the 0.25-ms step for all 82 parcels: raw P2 rate, total P2 sigmoid voltage x0 + x2 + x4 (mV), external-input synaptic voltage x4 (mV), actual incoming rate input C = G sum_j W_ij (r_j(t - tau_ij) - m_j) (pulses/s); plus 30 s at 0.5 ms of the filtered rate, filtered C, drive and BOLD for six regions",
                            snapshots={k: dict(path=os.path.basename(v), cadence_s=SNAP_S, units={"sr": "1/s (raw P2 rate)", "sv": "mV (x0 + x2 + x4)", "sx4": "mV (x4)", "sc": "pulses/s (actual C, unfiltered)"}[k], note="instantaneous snapshots at t = j ms, not anti-alias-filtered; the production coefficients remain the spectral reference") for k, v in scratch.retained.items()},
                            not_exported="nothing reconstructed from band coefficients"))
    with open(os.path.join(out_dir, "signals.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    return checks


# ------------------------------------------------------------------ cases ---------------------------------
def delay_case(S, charts, alpha, bov, G, ic, tau_file, velocity_m_s, tag, snapshots=False, T=s3b.T_LONG, windows=s3b.WIN_LONG, norm=s3b.NORM_LONG):
    """A production case: the general-input autonomous case of r1_stage3b (state, chart and input hashes at (alpha, beta/beta_H,
    G, IC)) plus fiber-length delays tau = L / v read from tau_file (npz with lengths_mm, labels, provenance). The delayed setting
    is kept apart from its instantaneous twin by variant = 'delayv<v>' (scorer key and archive identity). Refuses positive sub-step delays."""
    ch, ics = charts[bov]; net = S["net"]; z = np.load(tau_file, allow_pickle=True)
    if list(z["labels"]) != list(net["labels"]):
        raise RuntimeError("length matrix labels differ from the network labels")
    c = s3b.general_case(S, ch, ics, alpha, bov, G, ic, T, windows, norm, tag)
    tau, dq, stats = delays_from_lengths(z["lengths_mm"], velocity_m_s, net["W"], c["dt"]); validate_delays(dq, c["dt"], W=net["W"], L_mm=z["lengths_mm"], v=velocity_m_s)
    vtag = f"delayv{velocity_m_s:g}"
    c.update(id=c["id"].replace(f"s3b_{tag}_", f"s3b_{tag}{vtag}_"), variant=vtag, variant_desc=f"fiber-length conduction delays tau_ij = L_ij / v at v = {velocity_m_s:g} m/s (r1_delay)",
             delays=dict(kind="fiber_length_over_velocity", tau_file=os.path.relpath(tau_file, rc.ROOT), tau_file_sha=rc.sha(tau_file), lengths_provenance=str(z["provenance"]),
                         history_slots=history_length(dq), interpolation="cubic Hermite on stored grid rates and rate derivatives; constant prehistory x(0); only exact zero delays use the current stage; positive sub-step delays refused", **stats),
             dq_sha=s3.sha_arr(dq), tau_sha=s3.sha_arr(tau), snapshots_1ms=bool(snapshots), status="ok")
    return c


# ------------------------------------------------------------------ worker -------------------------------
def record_main(case_path):
    threads = rs.enforce_threads(); c = json.load(open(case_path)); cid = c["id"]
    os.makedirs(os.path.join(OUT, "results"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True); res_path = os.path.join(OUT, "results", cid + ".json"); log_path = os.path.join(OUT, "logs", cid + ".progress")
    def log(msg):
        with open(log_path, "a") as fh:
            fh.write(time.strftime("%H:%M:%S ") + msg + "\n")
    t_all = time.time(); sc = None
    try:
        S = s3.setup(); N = S["net"]["N"]; p0 = s3b.pins()
        if s3.sha_arr(S["net"]["W"]) != c["W_sha"]:
            raise RuntimeError("worker network matrix differs from the case")
        import r1_variants as rv
        bov = float(c.get("beta_over_H", 0.0)); S, ch, ics = s3b.setup_auto(bov, (int(c["ic"]),), S=S); x0 = ics[c["ic"]][0]; P = S["parent"]
        inp = rv.inputs_general(P["I"], c["alpha"], bov, c["G"], P["m"], S["net"]); p = inp["p"]; G = c["G"]; m = P["m"]; modal = (ch["x_star"], ch["p"])
        if s3.sha_arr(x0) != c["x0_sha"] or s3.chart_sha(ch) != c["chart_sha"] or s3.sha_arr(p) != c["p_sha"] or abs(inp["beta"] - c["beta"]) > 1e-9:
            raise RuntimeError("initial state, chart, input vector or physical beta differs from the case")
        tf = os.path.join(rc.ROOT, c["delays"]["tau_file"])
        if rc.sha(tf) != c["delays"]["tau_file_sha"]:
            raise RuntimeError("length file differs from the case")
        z = np.load(tf, allow_pickle=True); tau, dq, stats = delays_from_lengths(z["lengths_mm"], c["delays"]["velocity_m_s"], S["net"]["W"], c["dt"])
        validate_delays(dq, c["dt"], W=S["net"]["W"], L_mm=z["lengths_mm"], v=c["delays"]["velocity_m_s"])
        if s3.sha_arr(dq) != c["dq_sha"] or stats["n_substep"] != 0 or c["delays"]["n_substep"] != 0:
            raise RuntimeError("delay vector differs from the case or carries sub-step delays")
        L = history_length(dq); dt = c["dt"]; n_ex = rc.steps(EXCERPT_S, dt); ex_lo_s = [float(w[0]) for w in c["windows"]]
        ex = dict(lo=np.array([rc.steps(lo, dt) for lo in ex_lo_s], np.int64), hi=np.array([rc.steps(lo, dt) + n_ex for lo in ex_lo_s], np.int64), v=np.zeros((len(ex_lo_s), N, n_ex)), x4=np.zeros((len(ex_lo_s), N, n_ex)), c=np.zeros((len(ex_lo_s), N, n_ex)))
        sig_dir = os.path.join(OUT, "signals", cid); os.makedirs(SCRATCH, exist_ok=True); sc = DelayScratch(SCRATCH, cid, N, dt, c["T"], sig_dir, snapshots=bool(c.get("snapshots_1ms", True)))
        t0 = time.time(); run = run_record_fit_delay(S, c, x0, p, G, m, modal, sc, dq, L, ex, log=log); sc.flush(); run_s = time.time() - t0; log(f"integration done {run_s:.0f} s")
        t0 = time.time(); res = analyze_record_fit_delay(S, c, sc, run, p, G, m); analysis_s = time.time() - t0; log(f"analysis done {analysis_s:.0f} s")
        srcs = sc.sources(); arrays = s3.archive_auto(res, run, srcs); wins_n = len(c["windows"])
        expected = s3.expected_schema_auto(N, wins_n, arrays["coef"].shape[4], int(arrays["crossing_times"].size)); expected["raw_sources"] = {"shape": [len(srcs), 1], "dtype": "float64"}
        arrays["fc_init"] = run["fc_init"]; arrays["fc_final"] = run["fc_final"]; arrays["hist_a_final"] = run["hist_a_final"]; arrays["hist_d_final"] = run["hist_d_final"]
        expected["fc_init"] = {"shape": [N], "dtype": "float64"}; expected["fc_final"] = {"shape": [N, 2], "dtype": "float64"}; expected["hist_a_final"] = {"shape": [N, L], "dtype": "float64"}; expected["hist_d_final"] = {"shape": [N, L], "dtype": "float64"}
        ident = dict(case=cid, release=c["release"], block=f"fit_{s3b.BLOCK}", x0_sha=c["x0_sha"], chart_sha=c.get("chart_sha"), setting=None, variant=c.get("variant"), W_sha=c.get("W_sha"))
        meta = dict(case=c, pins=p0, threads=threads, raw_sources=srcs, carrier_reasons=res["carrier_reason_text"], bold_reasons=res["bold_reason"], mu_eff=res["mu_eff"], delay_stats=stats, history_slots=L, step_final=run["step_final"]); emeta = dict(case=c, pins=p0)
        st = dict(alloc=0); base, rec = s3.save_record(OUT, cid, arrays, expected, ident, meta, emeta, srcs, st)
        scratch_bytes = sc.bytes(); sig_checks = export_signals_delay(sig_dir, c, S["net"], p, G, m, sc, arrays, ex, ex_lo_s); log("signals exported")
        for k in sc.retained:
            sc.maps[k].flush()
        rs.retire(base, ident, expected, emeta, scratch_root=rc.SCRATCH)
        out = dict(status="ok", id=cid, run_s=run_s, analysis_s=analysis_s, wall_s=time.time() - t_all, archive_bytes=st["alloc"], scratch_bytes=scratch_bytes, peak_rss_bytes=rs.rss_bytes(),
                   n_steps=run["n_steps"], npz_sha256=rec["npz_sha256"], flagged_bold_nodes=int(np.sum(arrays["flag"][2, :, 0, :])), bold_unassessed_nodes=int(np.sum(arrays["bold_status"] == 2)),
                   physical_ok_nodes=int(np.sum(arrays["physical_ok"])), carrier_assessed=int(np.sum(arrays["carrier_status"] == 0)), threads=threads, signal_export=sig_checks,
                   retained_snapshot_bytes=int(sum(os.path.getsize(pth) for pth in sc.retained.values())), delay_stats=stats)
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(),
                   scratch_kept=[pth for pth in getattr(sc, "paths", {}).values() if os.path.exists(pth)] if sc is not None else [])
    with open(res_path, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "traceback"}))
    sys.exit(0 if out["status"] == "ok" else 1)


def run_queue(cases, ledger, label):
    """r1_stage3b.run_queue with this file as the worker entry point."""
    os.makedirs(os.path.join(OUT, "cases"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1", R1_FIT_BLOCK=s3b.BLOCK)
    pending = []
    for c in cases:
        cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if not os.path.exists(cp):
            with open(cp, "w") as fh:
                json.dump(c, fh, indent=1, default=str)
        rp = os.path.join(OUT, "results", c["id"] + ".json")
        if os.path.exists(os.path.join(OUT, "records", c["id"] + ".npz")) and os.path.exists(rp) and json.load(open(rp)).get("status") == "ok":
            ledger.add(kind="job_skipped", job=c["id"], note="archive present from an earlier run of this block"); continue
        pending.append((c, cp))
    running = {}; done = {}; t_phase = time.time(); ledger.add(kind="phase_open", phase=label, n_cases=len(pending), t0=t_phase)
    while pending or running:
        while pending and len(running) < WORKERS:
            if s3b.free_gb() < s3b.MIN_FREE_GB:
                ledger.add(kind="wait_disk", free_gb=s3b.free_gb()); time.sleep(30)
                if s3b.free_gb() < s3b.MIN_FREE_GB and not running:
                    raise RuntimeError(f"free disk below {s3b.MIN_FREE_GB} GB with nothing running")
                break
            c, cp = pending.pop(0); logf = open(os.path.join(OUT, "logs", c["id"] + ".log"), "w")
            pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record", cp], cwd=HERE, env=env, stdout=logf, stderr=subprocess.STDOUT)
            running[c["id"]] = dict(proc=pr, log=logf, t0=time.time(), case=c); ledger.add(kind="job_start", job=c["id"], pid=pr.pid, t0=running[c["id"]]["t0"], free_gb=s3b.free_gb())
        time.sleep(5)
        for cid in list(running):
            r = running[cid]; rcode = r["proc"].poll()
            if rcode is None:
                continue
            r["log"].close(); wall = time.time() - r["t0"]; rp = os.path.join(OUT, "results", cid + ".json")
            res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=f"no result file, exit code {rcode}")
            ledger.add(kind="job_done" if res.get("status") == "ok" else "job_failed", job=cid, charged_s=wall, wall_s=wall, exit_code=rcode, run_s=res.get("run_s"), analysis_s=res.get("analysis_s"),
                       output_bytes=res.get("archive_bytes", 0), scratch_bytes=res.get("scratch_bytes"), rss_bytes=res.get("peak_rss_bytes"), error=res.get("error"), free_gb=s3b.free_gb())
            done[cid] = res; del running[cid]
    ledger.add(kind="phase_done", phase=label, t0=t_phase, t1=time.time(), n_ok=sum(1 for v in done.values() if v.get("status") == "ok"), n_failed=sum(1 for v in done.values() if v.get("status") != "ok"))
    return done


def run_main(queue_path):
    """Run the cases listed in queue_path (JSON list of case dicts) under the block of R1_FIT_BLOCK, then score with the production scorer."""
    cases = json.load(open(queue_path)); os.makedirs(OUT, exist_ok=True); ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time()
    ledger.add(kind="block_open", block=f"fit_{s3b.BLOCK}", release=s3b.RELEASE, t0=t_open, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), pins=s3b.pins(),
               free_gb=s3b.free_gb(), phys_mem_gb=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, workers=WORKERS, queue=os.path.relpath(queue_path, rc.ROOT), queue_sha=rc.sha(queue_path))
    run_queue(cases, ledger, f"{s3b.BLOCK}_delay")
    s3b.score_main(ledger)
    ledger.add(kind="block_done", block=f"fit_{s3b.BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), output_bytes=rs.dir_bytes(os.path.join(OUT, "records")))
    print("block done", time.time() - t_open)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "record":
        record_main(sys.argv[2])
    elif cmd == "run":
        run_main(sys.argv[2])
    elif cmd == "check":
        import r1_delay_checks
        r1_delay_checks.main()
    else:
        raise SystemExit(__doc__)
