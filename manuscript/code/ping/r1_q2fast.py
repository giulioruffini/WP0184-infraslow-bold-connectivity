"""Q2 test B (fast-transmission intervention): Kaiti's proposal notes/2026-10-22_kaiti_fast_input/proposal.md (82aff90) with the
four-pole revision in preparation_review.md (47f22a8). Prepared, not released.

Arms on the sender deviation d = r - m, wc = 2 pi 5 rad/s, every state integrated jointly with the neural field at all four RK4 stages:
    native   F = 1 (exact bypass, no blend arithmetic)
    sfast    S2(s) = [(wc - s)/(wc + s)]^2: two first-order all-pass sections, dq/dt = wc (v - q), output 2 q - v into the next section
    lfast    L4(s) = [wc/(s + wc)]^4: four first-order low-pass sections, dq/dt = wc (v - q), output q into the next section
L4/S2 is real and positive at every frequency (common phase, unwrapped -4 atan(f/5)); both preserve DC. All filter states start at
d(0). Gradual onset as in r1_q2onset.py (029892e, bfed1fb): shadow filtering 0-400 s, cosine blend (1 - a) d + a F[d] on 400-600 s
at every stage, full filtering afterwards; T = 3000 s, the last 2400 s retained at high rate, windows [1000, 2000) and [2000, 3000) s,
normalization [1000, 3000) s absolute.

Measurement (preparation_review.md): the post-step delivered deviation y_j of every sender is recorded at the 0.25-ms step (float64 since 460601b; float32 in the first fixture)
memmap over the retained interval (measurement only; the field, filters, coupling and observation stay float64). Before the production
analysis, per-window streamed Welch spectra (4-s periodic Hann segments, 50% overlap, constant detrending, one-sided density) of the raw
rate, y and C = G W y (bounded float64 time chunks) give band powers over [1, 10), [10, 25), [25, 60), [60, 120), [120, 200) Hz, the
integrated full-band power and the mean direct segment variance. The long-window slow spectra (r1_q2.slow_spectra) are retained
separately. Quantization witnesses: per-node max |y - float32(y)|, and C rebuilt from the float32 record against the kernel's float64 C
at the end of every retained 10-s segment, with the bound |dC_i| <= G sum_j |W_ij| |dy_j|.

    ../.venv/bin/python r1_q2fast.py check      # executable checks (checks.json), no production trajectories
    ../.venv/bin/python r1_q2fast.py plan       # the six-case queue (queue.json)
    ../.venv/bin/python r1_q2fast.py fixture    # compressed three-arm fixture outside the project, float32 vs float64 record (fixture.json)
    ../.venv/bin/python r1_q2fast.py run <release-commit>
    ../.venv/bin/python r1_q2fast.py record <case.json>
"""
import glob, json, os, subprocess, sys, time, traceback
import numpy as np
from numba import njit
from scipy.signal import get_window, welch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nodes, network_compare as nk, noise_compare as nc, sampler_nb as sn
import r1_core as rc, r1_observe as ro, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_delay as rd, r1_variants as rv, r1_signal_io as sio
import r1_q2 as q2
from r1_q2 import _coupling
from r1_q2onset import _ramp

BLOCK = "q2fast"; OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_fast"); SCRATCH = os.path.join(rc.SCRATCH, "fit_q2fast")
SPEC = "47f22a8"; SPEC_NOTES = ("notes/2026-10-22_kaiti_fast_input/proposal.md", "notes/2026-10-22_kaiti_fast_input/preparation_review.md")
POLE_HZ = 5.0; WC = 2.0 * np.pi * POLE_HZ
ARMS = {"native": dict(kind=0, ns=0, desc="native transmission, F = 1 (exact bypass)"),
        "sfast": dict(kind=2, ns=2, desc="phase control, F = S2 = [(wc - s)/(wc + s)]^2, two all-pass sections, unit gain, the phase of L4"),
        "lfast": dict(kind=1, ns=4, desc="fast attenuation, F = L4 = [wc/(s + wc)]^4, four 5-Hz poles: slow-band power >= 0.998402, 41-Hz power 4.61e-8"),
        "lpass": dict(kind=1, ns=4, desc="low-pass transmission (complementary experiment), F = L4: delivered b + L4[z] = m + L4[d]"),
        "hpass": dict(kind=3, ns=4, desc="high-pass transmission (complementary experiment), F = H = 1 - L4 on the fluctuation about the frozen native sender mean b: delivered b + H[z], deviation d - q4 + (b - m)")}
ARM_ORDER = ("native", "sfast", "lfast")
SHADOW_END = 400.0; RAMP_END = 600.0; T_TOTAL = 3000.0; RETAIN = 2400.0
WIN_ABS = ((1000.0, 2000.0), (2000.0, 3000.0)); NORM_ABS = (1000.0, 3000.0)
FAST_BANDS = ((1.0, 10.0), (10.0, 25.0), (25.0, 60.0), (60.0, 120.0), (120.0, 200.0)); WELCH_S = 4.0
HOURS_CEILING = 2.0; RSS_CEILING_GB = 40.0; RECORD_S_EST = 700.0
REC_DTYPE = np.float64      # delivered-y record: float64 per isolation_results_review.md (460601b); the float32 fixture (fixture.json, 5961557) is preserved


def transfer(f_hz, arm):
    s = 2j * np.pi * np.asarray(f_hz, float)
    if arm == "native":
        return np.ones_like(s)
    return ((WC - s) / (WC + s)) ** 2 if arm == "sfast" else (WC / (s + WC)) ** 4


# ------------------------------------------------------------------ kernel -----------------------------------------
@njit(cache=True)
def _fast_filter(u, Q, kind, w, bo, yf, dQ):
    """Section cascade at one RK4 stage: u (N,) the input d, Q (N, ns) the stage states; writes the output yf (N,) and dQ.
    kind 1: low-pass sections (output q); kind 2: all-pass sections (output 2 q - v); kind 3: the low-pass cascade's complement
    d - q4 + bo (bo = b - m, the frozen native sender mean in the deviation convention); ns = 0 passes u."""
    N = u.size; ns = Q.shape[1]
    for j in range(N):
        v = u[j]
        for k in range(ns):
            q = Q[j, k]; dQ[j, k] = w * (v - q)
            if kind == 1 or kind == 3:
                v = q
            else:
                v = 2.0 * q - v
        yf[j] = u[j] - v + bo[j] if kind == 3 else v


@njit(cache=True)
def _stage_f(XS, QS, par, ts, G, port, gain, m, rp, ci, wv, kind, w, bo, a, u, yf, y, v, dQ, KX, f, al):
    N, n = XS.shape
    for j in range(N):
        a[j] = nk._sender(1, XS[j]); u[j] = a[j] - m[j]
    _fast_filter(u, QS, kind, w, bo, yf, dQ)
    for j in range(N):
        y[j] = u[j] if kind == 0 else (1.0 - al) * u[j] + al * yf[j]
    _coupling(y, rp, ci, wv, v)
    for i in range(N):
        sn.rhs1(XS[i], par[i], f)
        for k in range(n):
            KX[i, k] = f[k] / ts
        KX[i, port] += gain * G * v[i] / ts


@njit(cache=True)
def native_chunk_fast(X, Q, par, ts, dt, nsteps, kw, tabs0, t0r, t1r, rp, ci, wv, G, m, port, gain, kind, w, bo, x0, pr, pim, coef, fst, fc,
                      er, ez, out_r, out_zp, out_raw, out_c, out_y, out_clast, wlo, whi, usum, usq, umin, umax, rmin, rmax, pvmin, pvmax, nneg, nhigh, nnegdeliv, nnegtot, rmax_bound):
    """r1_q2onset.native_chunk_onset with the first-order section cascades and the post-step delivered deviation y in out_y."""
    N, n = X.shape; ns = Q.shape[1]
    f = np.empty(n); a = np.empty(N); u = np.empty(N); yf = np.empty(N); y = np.empty(N); v = np.empty(N); lx = np.empty(N); last = np.empty(N)
    K1 = np.empty((N, n)); K2 = np.empty((N, n)); K3 = np.empty((N, n)); K4 = np.empty((N, n)); XP = np.empty((N, n))
    D1 = np.empty((N, ns)); D2 = np.empty((N, ns)); D3 = np.empty((N, ns)); D4 = np.empty((N, ns)); QP = np.empty((N, ns))
    h2 = 0.5 * dt; h6 = dt / 6.0
    nr = 0; nz = 0; nw = 0; nwin = wlo.size
    for jstep in range(nsteps):
        sloc = kw + jstep; t = tabs0 + jstep * dt
        _stage_f(X, Q, par, ts, G, port, gain, m, rp, ci, wv, kind, w, bo, a, u, yf, y, v, D1, K1, f, _ramp(t, t0r, t1r))
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K1[i, k]
            for s in range(ns):
                QP[i, s] = Q[i, s] + h2 * D1[i, s]
        _stage_f(XP, QP, par, ts, G, port, gain, m, rp, ci, wv, kind, w, bo, a, u, yf, y, v, D2, K2, f, _ramp(t + h2, t0r, t1r))
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K2[i, k]
            for s in range(ns):
                QP[i, s] = Q[i, s] + h2 * D2[i, s]
        _stage_f(XP, QP, par, ts, G, port, gain, m, rp, ci, wv, kind, w, bo, a, u, yf, y, v, D3, K3, f, _ramp(t + h2, t0r, t1r))
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + dt * K3[i, k]
            for s in range(ns):
                QP[i, s] = Q[i, s] + dt * D3[i, s]
        _stage_f(XP, QP, par, ts, G, port, gain, m, rp, ci, wv, kind, w, bo, a, u, yf, y, v, D4, K4, f, _ramp(t + dt, t0r, t1r))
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


@njit(cache=True)
def _filter_sine_fast(A, f_hz, off, t_end, dt, kind, ns, w, bo0=0.0):
    """The section cascade alone, RK4 at dt, driven by off + A sin(2 pi f t) at the stage times; returns the post-step outputs."""
    n = int(round(t_end / dt)); out = np.empty(n); Q = np.full((1, ns), off); QP = np.empty((1, ns))
    d1 = np.empty((1, ns)); d2 = np.empty((1, ns)); d3 = np.empty((1, ns)); d4 = np.empty((1, ns)); u = np.empty(1); y = np.empty(1); bo = np.full(1, bo0)
    h2 = 0.5 * dt; h6 = dt / 6.0
    for k in range(n):
        t = k * dt
        u[0] = off + A * np.sin(2.0 * np.pi * f_hz * t); _fast_filter(u, Q, kind, w, bo, y, d1)
        for s in range(ns):
            QP[0, s] = Q[0, s] + h2 * d1[0, s]
        u[0] = off + A * np.sin(2.0 * np.pi * f_hz * (t + h2)); _fast_filter(u, QP, kind, w, bo, y, d2)
        for s in range(ns):
            QP[0, s] = Q[0, s] + h2 * d2[0, s]
        _fast_filter(u, QP, kind, w, bo, y, d3)
        for s in range(ns):
            QP[0, s] = Q[0, s] + dt * d3[0, s]
        u[0] = off + A * np.sin(2.0 * np.pi * f_hz * (t + dt)); _fast_filter(u, QP, kind, w, bo, y, d4)
        for s in range(ns):
            Q[0, s] = Q[0, s] + h6 * (d1[0, s] + 2.0 * d2[0, s] + 2.0 * d3[0, s] + d4[0, s])
        _fast_filter(u, Q, kind, w, bo, y, d1)
        out[k] = y[0]
    return out


# ------------------------------------------------------------------ integration -------------------------------------
def q_init_fast(x0, m, arm):
    N = x0.shape[0]; a0 = np.array([nk._sender(1, np.asarray(x0[i], float)) for i in range(N)]); d0 = a0 - np.broadcast_to(np.asarray(m, float), (N,))
    return np.repeat(d0[:, None], ARMS[arm]["ns"], axis=1)


def run_native_fast(x_init, Q_init, par, G, m, dt, T, net_csr, arm, modal, tabs0, t0r, t1r, fst=None, fc=None, windows=(), chunk=100_000, k=rc.K, sink=None, bo=None):
    """r1_q2onset.run_native_onset with the fast-filter kernel; also returns/sinks y, the post-step delivered deviation."""
    X = np.array(x_init, float).copy(); Q = np.array(Q_init, float).copy(); N = X.shape[0]
    par = np.asarray(par, float).copy(); m = np.broadcast_to(np.asarray(m, float), (N,)).copy(); kind = ARMS[arm]["kind"]
    bo = np.zeros(N) if bo is None else np.asarray(bo, float).copy()
    if kind == 3 and bo.shape != (N,):
        raise ValueError("the high-pass arm needs the baseline offset b - m")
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
        u0 = r_init - m; yf0 = np.empty(N); dq = np.empty((N, Q.shape[1])); _fast_filter(u0, Q, kind, WC, bo, yf0, dq); al0 = float(_ramp(tabs0, t0r, t1r))
        y0 = u0 if kind == 0 else (1.0 - al0) * u0 + al0 * yf0; v0 = np.empty(N); _coupling(y0, rp, ci, wv, v0); c_init = float(G) * v0
        fc = np.array([nc.filter_init(coef, c_init[i]) for i in range(N)])
    else:
        fc = np.array(fc, float).copy(); c_init = None
    wlo, whi = rc.window_steps(windows, dt); nwn = len(windows)
    acc = dict(usum=np.zeros((nwn, N)), usq=np.zeros((nwn, N)), umin=np.full((nwn, N), np.inf), umax=np.full((nwn, N), -np.inf),
               rmin=np.full(N, np.inf), rmax=np.full(N, -np.inf), pvmin=np.full(N, np.inf), pvmax=np.full(N, -np.inf), nneg=np.zeros(N, np.int64), nhigh=np.zeros(N, np.int64),
               nnegdeliv=np.zeros((nwn, N), np.int64), nnegtot=np.zeros(N, np.int64))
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
        st, nr, nz, nw = native_chunk_fast(X, Q, par, 1.0 / k, dt, mm, s, float(tabs0 + s * dt), float(t0r), float(t1r), rp, ci, wv, float(G), m, rc.PORT, rc.B_GAIN, kind, float(WC), bo,
                                           x0, pc.real.copy(), pc.imag.copy(), coef, fst, fc, er, ez, br, bz, bw, bc, by, clast, wlo, whi,
                                           acc["usum"], acc["usq"], acc["umin"], acc["umax"], acc["rmin"], acc["rmax"], acc["pvmin"], acc["pvmax"],
                                           acc["nneg"], acc["nhigh"], acc["nnegdeliv"], acc["nnegtot"], float(nodes.R_MAX))
        if st:
            raise FloatingPointError(f"nonfinite state in chunk starting at absolute time {tabs0 + s * dt}")
        sink("r", pos["r"], br[:, :nr]); sink("zp", pos["zp"], bz[:, :nz]); sink("raw", pos["raw"], bw[:, :nw]); sink("c", pos["c"], bc[:, :nr]); sink("y", pos["y"], by[:, :nw])
        pos["r"] += nr; pos["zp"] += nz; pos["raw"] += nw; pos["c"] += nr; pos["y"] += nw; s += mm
    return dict(mem=mem, counts=pos, acc=acc, final=X, Q_final=Q, filter_coef=coef, filter_init=r_init, filter_final=fst, fc_init=c_init, fc_final=fc, c_last=clast, T=T, dt=dt)


class FastScratch(q2.Q2Scratch):
    """Q2Scratch plus the float32 record y of the post-step delivered deviation (N, n_steps), its quantization witness, and in the
    fixture a float64 twin y64. The field, filters and coupling never read these maps."""
    def __init__(self, root, cid, N, dt, T, twin64=False):
        super().__init__(root, cid, N, dt, T); n = rc.steps(T, dt); self.qmax = np.zeros(N); self.provenance = {}
        for key, dtype in (("y", REC_DTYPE),) + ((("y64", np.float64),) if twin64 else ()):
            self.paths[key] = os.path.join(root, f"{cid}_{key}.dat")
            if os.path.exists(self.paths[key]):
                raise FileExistsError(self.paths[key])
            self.maps[key] = np.memmap(self.paths[key], dtype=dtype, mode="w+", shape=(N, n)); self.pos[key] = 0
            self.provenance[key] = dict(dtype=np.dtype(dtype).name, shape=[N, n], clock=f"post-step values at the {dt * 1e3:g}-ms integration step, sample k at retained time (k + 1) dt",
                                        bytes=int(N * n * np.dtype(dtype).itemsize), content="delivered deviation y_j = (1 - a) d_j + a F[d_j] (native: d_j), measurement only")

    def sink(self, kind, start, block):
        if kind == "y":
            b32 = block.astype(REC_DTYPE); self.qmax = np.maximum(self.qmax, np.max(np.abs(block - b32.astype(np.float64)), axis=1)) if block.shape[1] else self.qmax
            self.maps["y"][:, start:start + block.shape[1]] = b32; self.pos["y"] = start + block.shape[1]
            if "y64" in self.maps:
                self.maps["y64"][:, start:start + block.shape[1]] = block; self.pos["y64"] = start + block.shape[1]
            return
        super().sink(kind, start, block)

    def release(self, keys):
        """Flush and unmap (the files stay for hashing and retirement)."""
        for k in keys:
            if k in self.maps:
                self.maps[k].flush(); mm = self.maps.pop(k); mm._mmap.close(); del mm


def run_record_fast(S, c, x0, p, G, m, modal, scratch, log=None, bo=None):
    """r1_q2onset.run_record_onset with the fast kernel; y sunk with the retained signals; the kernel's float64 C at the end of every
    retained 10-s segment is kept with its retained step index (quantization witness)."""
    N = S["net"]["N"]; dt = c["dt"]; arm = c["filter"]["arm"]; csr = S["net"]["csr"]; on = c["onset"]; t_ret = on["t_retain0"]
    wins = [tuple(w) for w in c["windows"]] + [tuple(c["norm"])]
    X = np.array(x0, float).copy(); Q = q_init_fast(X, m, arm); fst = None; fc = None; f_init = None; c_init = None; acc = None
    offsets = dict(r=0, zp=0, raw=0, c=0, y=0); n_seg = rc.steps(s3.SEGMENT_S, dt); n_A = rc.steps(t_ret, dt); n_total = rc.steps(on["t_total"], dt)
    diag = dict(t_end=[], env_mean=[], rate_mean=[], a_end=[], neg=[]); nnegdeliv = np.zeros((len(wins), N), np.int64); neg_B = np.zeros(N, np.int64); neg_A = np.zeros(N, np.int64)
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
        o = run_native_fast(X, Q, p, G, m, dt, seg_len, csr, arm, modal, tabs, on["shadow_end"], on["ramp_end"], fst=fst, fc=fc,
                            windows=local_w if local_w else (), chunk=rc.steps(min(seg_len, 1.0), dt), sink=sink, bo=bo)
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
            neg_A += o["acc"]["nnegtot"]
        step += n_this; nseg_done += 1
        if log is not None and nseg_done % 30 == 0:
            log(f"{c['id']} {step * dt:.0f}/{on['t_total']:.0f} s, {time.time() - t_start:.0f} s wall")
    return dict(final=X, Q_final=Q, filter_init=np.asarray(f_init, float), filter_final=np.asarray(fst, float), fc_init=np.asarray(c_init, float), fc_final=np.asarray(fc, float),
                acc=acc, counts=offsets, n_steps=n_total, nnegdeliv=nnegdeliv, nnegtot=neg_A + neg_B, nneg_onset=neg_A, nneg_retained=neg_B, c_last=o["c_last"], diag=diag,
                c_samples_idx=np.array(c_idx, np.int64), c_samples=np.array(c_val))


# ------------------------------------------------------------------ fast spectra ------------------------------------
def welch_layout(c, n_samples):
    """Per analysis window: the 4-s segment starts (sample indices of the retained record; sample k at time (k + 1) dt), 50% overlap."""
    dt = c["dt"]; nseg = rc.steps(WELCH_S, dt); hop = nseg // 2; t = ro.times(n_samples, dt); out = []
    for lo, hi in c["windows"]:
        idx = np.flatnonzero(ro.mask(t, lo, hi)); i0, i1 = int(idx[0]), int(idx[-1]) + 1
        out.append(np.arange(i0, i1 - nseg + 1, hop))
    return nseg, out


def fast_spectra(sc, c, G, W, signals, chunk_segments=16):
    """Streamed per-window Welch spectra. signals: dict name -> callable(i0, i1) returning the float64 (N, i1 - i0) block. Returns
    bandpow (window, signal, band, node), fullpow (window, signal, node), segvar (window, signal, node) and the segment counts."""
    dt = c["dt"]; fs = 1.0 / dt; names = list(signals); N = W.shape[0]; nseg, starts = welch_layout(c, sc.maps["raw"].shape[1])
    win = get_window("hann", nseg); scale = 1.0 / (fs * np.sum(win ** 2)); f = np.fft.rfftfreq(nseg, dt); df = f[1] - f[0]
    wgt = np.full(f.size, 2.0); wgt[0] = 1.0
    if nseg % 2 == 0:
        wgt[-1] = 1.0
    sel = [(f >= lo) & (f < hi) for lo, hi in FAST_BANDS]; wn = len(starts)
    out = dict(bandpow=np.zeros((wn, len(names), len(FAST_BANDS), N)), fullpow=np.zeros((wn, len(names), N)), segvar=np.zeros((wn, len(names), N)), nseg=np.array([s.size for s in starts]),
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


def fast_signals(sc, G, W, twin64=False):
    raw = sc.maps["raw"]; y = sc.maps["y"]; sig = dict(rate=lambda i0, i1: np.asarray(raw[:, i0:i1], float), y=lambda i0, i1: np.asarray(y[:, i0:i1], np.float64),
                                                       C=lambda i0, i1: G * (W @ np.asarray(y[:, i0:i1], np.float64)))
    if twin64:
        y64 = sc.maps["y64"]
        sig.update(y64=lambda i0, i1: np.asarray(y64[:, i0:i1], float), C64=lambda i0, i1: G * (W @ np.asarray(y64[:, i0:i1], float)),
                   dy=lambda i0, i1: np.asarray(y[:, i0:i1], np.float64) - np.asarray(y64[:, i0:i1], float),
                   dC=lambda i0, i1: G * (W @ (np.asarray(y[:, i0:i1], np.float64) - np.asarray(y64[:, i0:i1], float))))
    return sig


def c_witness(sc, run, G, W):
    """C rebuilt from the float32 record at the sampled steps against the kernel's float64 C, with the a-priori bound."""
    idx = run["c_samples_idx"]; Ck = run["c_samples"]; Y = np.stack([np.asarray(sc.maps["y"][:, k], np.float64) for k in idx], 1); Cr = G * (W @ Y)
    err = np.abs(Cr - Ck.T); bound = G * (np.abs(W) @ sc.qmax)
    out = dict(n_samples=int(idx.size), max_abs_err=float(err.max()), max_abs_C=float(np.abs(Ck).max()), bound_max=float(bound.max()), within_bound=bool(np.all(err <= bound[:, None] * (1 + 1e-9) + 1e-12)),
               y_quant_max=float(sc.qmax.max()), y_quant_median=float(np.median(sc.qmax)))
    if "y64" in sc.maps:
        Y64 = np.stack([np.asarray(sc.maps["y64"][:, k], float) for k in idx], 1); out["float64_record_max_abs_err"] = float(np.abs(G * (W @ Y64) - Ck.T).max())
    return out


# ------------------------------------------------------------------ cases, worker -------------------------------------
def fast_cases(S=None, shadow_end=SHADOW_END, ramp_end=RAMP_END, t_total=T_TOTAL, retain=RETAIN, win_abs=WIN_ABS, norm_abs=NORM_ABS, ics=q2.ICS_Q2):
    S = s3.setup() if S is None else S; S, ch, ics_ = s3b.setup_auto(q2.BOV_Q2, ics, S=S); t_ret = t_total - retain; cases = []
    wrel = tuple((lo - t_ret, hi - t_ret) for lo, hi in win_abs); nrel = (norm_abs[0] - t_ret, norm_abs[1] - t_ret)
    for ic in ics:
        for arm in ARM_ORDER:
            c = s3b.general_case(S, ch, ics_, q2.ALPHA_Q2, q2.BOV_Q2, q2.G_Q2, ic, retain, wrel, nrel, f"q2f{arm}")
            c.update(variant=f"q2f{arm}", variant_desc=ARMS[arm]["desc"] + "; gradual onset", release=None, spec=SPEC, spec_notes=list(SPEC_NOTES), task="Q2 test B",
                     filter=dict(arm=arm, kind=ARMS[arm]["kind"], n_states=ARMS[arm]["ns"], pole_hz=POLE_HZ, wc_rad_s=float(WC),
                                 sections="kind 1 low-pass dq/dt = wc (v - q), output q; kind 2 all-pass dq/dt = wc (v - q), output 2 q - v; kind 0 exact bypass",
                                 initialization="every state at d(0)", clocks="physical seconds", integration="joint RK4 with the neural states at all four stages"),
                     onset=dict(shadow_end=shadow_end, ramp_end=ramp_end, t_total=t_total, t_retain0=t_ret,
                                ramp="a(t) = (1 - cos(pi (t - shadow_end)/(ramp_end - shadow_end)))/2 at every RK4 stage; 0 before, 1 after",
                                delivered="(1 - a) d + a F[d], d = r - m; native: d exactly; filter states integrate with input d from t = 0",
                                windows_abs=[list(w) for w in win_abs], norm_abs=list(norm_abs),
                                time_convention="T, windows and norm in this case are relative to t_retain0 (the retained segment); absolute time = relative + t_retain0"),
                     fast_measurement=dict(record=f"{np.dtype(REC_DTYPE).name} post-step delivered deviation y over the retained interval (measurement only)", welch_s=WELCH_S, overlap=0.5, window="periodic Hann",
                                           detrend="constant", scaling="one-sided density (DC and Nyquist single weight)", bands_hz=[list(b) for b in FAST_BANDS],
                                           signals=["rate (raw P2 sender rate)", "y", "C = G W y"]), status="ok")
            cases.append(c)
    return cases, S, ch, ics_


def baseline_offset(c, m, N):
    """bo = b - m for the high-pass arm (b: the pinned frozen native sender mean, verified by hash); zeros otherwise."""
    bl = c["filter"].get("baseline")
    if not bl:
        return np.zeros(N)
    b = np.load(os.path.join(rc.ROOT, bl["file"]))
    if s3.sha_arr(b) != bl["sha"] or b.shape != (N,):
        raise RuntimeError("frozen sender mean differs from the case")
    return b - np.broadcast_to(np.asarray(m, float), (N,))


def record_main(case_path, out_dir=None, scratch_root=None, twin64=False):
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
        for nm in ("r1_q2.py", "r1_q2onset.py", "r1_q2fast.py"):
            p0[f"manuscript/code/ping/{nm}"] = rc.sha(os.path.join(HERE, nm))
        if s3.sha_arr(S["net"]["W"]) != c["W_sha"]:
            raise RuntimeError("worker network matrix differs from the case")
        bov = float(c["beta_over_H"]); S, ch, ics = s3b.setup_auto(bov, (int(c["ic"]),), S=S); x0 = ics[c["ic"]][0]; P = S["parent"]
        inp = rv.inputs_general(P["I"], c["alpha"], bov, c["G"], P["m"], S["net"]); p = inp["p"]; G = c["G"]; m = P["m"]; modal = (ch["x_star"], ch["p"])
        if s3.sha_arr(x0) != c["x0_sha"] or s3.chart_sha(ch) != c["chart_sha"] or s3.sha_arr(p) != c["p_sha"] or abs(inp["beta"] - c["beta"]) > 1e-9:
            raise RuntimeError("initial state, chart, input vector or physical beta differs from the case")
        arm = c["filter"]["arm"]
        if arm not in ARMS or c["filter"]["kind"] != ARMS[arm]["kind"] or c["filter"]["n_states"] != ARMS[arm]["ns"] or abs(c["filter"]["wc_rad_s"] - WC) > 1e-12:
            raise RuntimeError("filter parameters differ from the case")
        bo = baseline_offset(c, m, N)
        os.makedirs(scratch_root, exist_ok=True); sc = FastScratch(scratch_root, cid, N, c["dt"], c["T"], twin64=twin64)
        t0 = time.time(); run = run_record_fast(S, c, x0, p, G, m, modal, sc, log=log, bo=bo); sc.flush(); run_s = time.time() - t0; rss_phase["integration"] = rs.rss_bytes(); log(f"integration done {run_s:.0f} s")
        t0 = time.time(); fsp = fast_spectra(sc, c, G, W, fast_signals(sc, G, W, twin64)); cw = c_witness(sc, run, G, W); fast_s = time.time() - t0
        Ym = sc.maps["y"]; ymin = np.full(N, np.inf)
        for i0 in range(0, Ym.shape[1], 400_000):
            ymin = np.minimum(ymin, np.asarray(Ym[:, i0:i0 + 400_000], float).min(1))
        deliv_min = ymin + np.broadcast_to(np.asarray(m, float), (N,))           # minimum delivered sender rate m + y over the retained interval
        sc.release(["y", "y64"]); rss_phase["fast_spectra"] = rs.rss_bytes(); log(f"fast spectra done {fast_s:.0f} s")
        t0 = time.time(); res = rd.analyze_record_fit_delay(S, c, sc, run, p, G, m)
        mu_common = None; pfx = c.get("id_prefix", "q2f"); native_id = cid.replace(f"{pfx}{arm}", f"{pfx}native"); npath = os.path.join(out_dir, "records", native_id + ".npz")
        if arm != "native" and os.path.exists(npath):
            zn = np.load(npath); mu_common = np.where(np.asarray(zn["bold_status"]) == 0, np.asarray(zn["bold_mu"], float), np.nan)
        t05, gidx, ex_masks = q2.export_grid(c, sc.maps["r"].shape[1]); exn = [list(S["net"]["labels"]).index(l) for l in sio.EXCERPT_LABELS]
        cf = q2.counterfactual(S, c, sc, p, G, m, res["coef"].shape[4], mu_common=mu_common, grid_idx=gidx, exn=exn, ex_masks=ex_masks)
        sp = q2.slow_spectra(S, c, sc, p, G, m); analysis_s = time.time() - t0; rss_phase["analysis"] = rs.rss_bytes(); log(f"analysis done {analysis_s:.0f} s")
        srcs = sc.sources(); arrays = s3.archive_auto(res, run, srcs); wins_n = len(c["windows"]); nb = arrays["coef"].shape[4]
        expected = s3.expected_schema_auto(N, wins_n, nb, int(arrays["crossing_times"].size)); expected["raw_sources"] = {"shape": [len(srcs), 1], "dtype": "float64"}
        qf = np.zeros((N, 4)); Qf = run["Q_final"]; qf[:, :Qf.shape[1]] = Qf; dg = run["diag"]
        extra = dict(fc_final=run["fc_final"], q_final=qf, nnegdeliv=run["nnegdeliv"].astype(float), nnegdeliv_total=run["nnegtot"].astype(float), nneg_onset=run["nneg_onset"].astype(float), c_last=run["c_last"],
                     onset_t=np.array(dg["t_end"]), onset_env_mean=np.array(dg["env_mean"]), onset_rate_mean=np.array(dg["rate_mean"]), onset_a=np.array(dg["a_end"]), onset_neg=np.array(dg["neg"], float),
                     cf_coef=cf["cf_coef"], cf_power=cf["cf_power"], cf_flag=cf["cf_flag"], cf_mu=cf["cf_mu"], cf_status=cf["cf_status"], drive_cf_power=cf["drive_cf_power"],
                     cn_coef=cf["cn_coef"], cn_power=cf["cn_power"], cn_flag=cf["cn_flag"], cn_mu=cf["cn_mu"], cn_status=cf["cn_status"],
                     bandpow=sp["bandpow"], xpow=sp["xpow"], env_bandpow=sp["env_bandpow"], env_coef=sp["env_coef"], env_power=sp["env_power"], env_mean=sp["env_mean"],
                     sender_delivered_min=deliv_min, fast_bandpow=fsp["bandpow"], fast_fullpow=fsp["fullpow"], fast_segvar=fsp["segvar"], fast_nseg=fsp["nseg"].astype(float), y_quant_max=sc.qmax.copy(),
                     c_samples_idx=run["c_samples_idx"].astype(float), c_samples=run["c_samples"])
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
                    fast_spectra=dict(signals=fsp["signals"], bands_hz=[list(b) for b in FAST_BANDS], nperseg=fsp["nperseg"], noverlap=fsp["noverlap"], f_res_hz=fsp["f_res_hz"],
                                      desc="fast_bandpow (window, signal, band, node) and fast_fullpow (window, signal, node): mean one-sided Welch density integrated over the band or the full range, variance units; fast_segvar: mean variance of the constant-detrended 4-s segments; 0.25-Hz resolution, not an estimator of 0.01-0.1-Hz power (use bandpow)"),
                    spectra=dict(bandpow="(window, signal, band, node): long-window Hann-periodogram power; signals rate r_f, local 270 r_f + p, incoming C_f, drive X at 0.5 ms; bands [0, 0.01), [0.01, 0.1), [0.1, 1), [1, 5) Hz",
                                 xpow="(window, pair, band, node): complex band integrals of conj(Y_a) Y_b; pairs " + str([(q2.SPEC_SIGNALS[a_], q2.SPEC_SIGNALS[b_]) for a_, b_ in q2.SPEC_PAIRS]),
                                 envelope="as in r1_q2onset"),
                    onset_diagnostics="as in r1_q2onset", c_samples="kernel float64 C at the last step of every retained 10-s segment (c_samples_idx: retained sample index)", time_convention=c["onset"]["time_convention"])
        emeta = dict(case=c, pins=p0); st = dict(alloc=0); base, rec = s3.save_record(out_dir, cid, arrays, expected, ident, meta, emeta, srcs, st)
        scratch_bytes = sc.bytes(); sig_checks = q2.export_signals_q2(os.path.join(out_dir, "signals", cid), c, S["net"], p, G, m, sc, arrays, cf, t05, gidx, ex_masks, exn, sp["env_slow_0p1s"])
        rss_phase["export"] = rs.rss_bytes(); fixture_twin = None
        if twin64:
            fixture_twin = dict(bandpow=fsp["bandpow"].tolist(), fullpow=fsp["fullpow"].tolist(), signals=fsp["signals"])
        rs.retire(base, ident, expected, emeta, scratch_root=rc.SCRATCH)
        out = dict(status="ok", id=cid, arm=arm, run_s=run_s, fast_s=fast_s, analysis_s=analysis_s, wall_s=time.time() - t_all, archive_bytes=st["alloc"], scratch_bytes=scratch_bytes, peak_rss_bytes=rs.rss_bytes(),
                   rss_after_phase_bytes=rss_phase, scratch_provenance=sc.provenance, n_steps=run["n_steps"], npz_sha256=rec["npz_sha256"], c_witness=cw,
                   bold_unassessed_nodes=int(np.sum(arrays["bold_status"] == 2)), physical_ok_nodes=int(np.sum(arrays["physical_ok"])), carrier_assessed=int(np.sum(arrays["carrier_status"] == 0)),
                   negative_delivered_rate_samples=neg, delivered_min=dict(min=float(deliv_min.min()), median=float(np.median(deliv_min)), n_negative_nodes=int(np.sum(deliv_min < 0))),
                   common_normalization=(mu_common is not None), threads=threads, signal_export=sig_checks, fixture_twin=fixture_twin)
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(),
                   scratch_kept=[pth for pth in getattr(sc, "paths", {}).values() if os.path.exists(pth)] if sc is not None else [])
    with open(res_path, "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    print(json.dumps({k: v for k, v in out.items() if k not in ("traceback", "fixture_twin")}, default=str))
    return out


# ------------------------------------------------------------------ checks -------------------------------------------
def checks_main():
    import r1_q2onset as qo
    S = s3.setup(); N = S["net"]["N"]; dt = s3b.DT; W = np.asarray(S["net"]["W"], float); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, checks={})
    _, S, ch, ics = q2.q2_cases(S); x0 = ics[1401][0]; P = S["parent"]; p = rv.inputs_general(P["I"], 1, q2.BOV_Q2, q2.G_Q2, P["m"], S["net"])["p"]; m = P["m"]
    modal = (ch["x_star"], ch["p"]); csr = S["net"]["csr"]; G = q2.G_Q2; T = 1.0; wins = ((0.25, 0.75),); ck = rc.steps(0.5, dt)
    def same(a, b, fields):
        r = {f: bool(np.array_equal(a[f], b[f])) for f in fields}
        r.update(r_=bool(np.array_equal(a["mem"]["r"], b["mem"]["r"])), c_=bool(np.array_equal(a["mem"]["c"], b["mem"]["c"])), zp=bool(np.array_equal(a["mem"]["zp"], b["mem"]["zp"])),
                 raw=bool(np.array_equal(a["mem"]["raw"], b["mem"]["raw"])), usum=bool(np.array_equal(a["acc"]["usum"], b["acc"]["usum"])))
        r["pass"] = all(r.values()); return r
    # 1. native arm: bitwise the reviewed onset kernel's native arm (mid-ramp and after) and r1_q2's native arm
    for tag, tabs in (("mid_ramp", 450.0), ("after_ramp", 1000.0)):
        on = qo.run_native_onset(x0, q2.q_init(x0, m, 0), p, G, m, dt, T, csr, "native", modal, tabs, 400.0, 600.0, windows=wins, chunk=ck)
        fa = run_native_fast(x0, q_init_fast(x0, m, "native"), p, G, m, dt, T, csr, "native", modal, tabs, 400.0, 600.0, windows=wins, chunk=ck)
        out["checks"][f"native_{tag}_bitwise_vs_onset_kernel"] = same(on, fa, ("final", "filter_final", "fc_final", "c_last"))
    nat = q2.run_native_q2(x0, q2.q_init(x0, m, 0), p, G, m, dt, T, csr, "native", modal, windows=wins, chunk=ck)
    fa = run_native_fast(x0, q_init_fast(x0, m, "native"), p, G, m, dt, T, csr, "native", modal, 1000.0, 400.0, 600.0, windows=wins, chunk=ck)
    out["checks"]["native_bitwise_vs_r1_q2"] = same(nat, fa, ("final", "filter_final", "fc_final", "c_last"))
    out["checks"]["native_y_record_equals_r_minus_m"] = dict(pass_=bool(np.array_equal(fa["mem"]["y"], fa["mem"]["raw"] - np.broadcast_to(np.asarray(m, float), (N,))[:, None])))
    # 2. section cascades at dt against the analytic transfers, through 200 Hz; constants preserved bitwise
    resp = {}
    for arm in ("sfast", "lfast"):
        rows = []
        for f in (0.01, 0.1, 1.0, 5.0, 10.0, 30.0, 41.0, 82.0, 164.0, 200.0):
            t_set = 5.0; t_fit = max(3.0 / f, 1.0); y = _filter_sine_fast(1.0, f, 0.0, t_set + t_fit, dt, ARMS[arm]["kind"], ARMS[arm]["ns"], WC); t = dt * np.arange(1, y.size + 1); sel = t > t_set
            Hm = q2.fit_sine(y[sel], t[sel], f); Ha = complex(transfer(f, arm)); rows.append(dict(f_hz=f, measured=[Hm.real, Hm.imag], analytic=[Ha.real, Ha.imag], abs_err=abs(Hm - Ha)))
        resp[arm] = dict(rows=rows, max_abs_err=max(r["abs_err"] for r in rows))
    fx = np.geomspace(1e-3, 2000, 20001); R = transfer(fx, "lfast") / transfer(fx, "sfast")
    resp["phase_match"] = dict(max_rel_imag=float(np.max(np.abs(R.imag) / np.abs(R))), min_real=float(R.real.min()), slow_band_L4_power_min=float(np.min(np.abs(transfer(fx[(fx >= 0.01) & (fx <= 0.1)], "lfast")) ** 2)),
                               L4_power_41hz=float(abs(transfer(41.0, "lfast")) ** 2), composite_3db_hz=float(POLE_HZ * np.sqrt(2 ** 0.25 - 1)))
    cst = {arm: bool(np.array_equal(_filter_sine_fast(0.0, 1.0, 0.3, 5.0, dt, ARMS[arm]["kind"], ARMS[arm]["ns"], WC), np.full(rc.steps(5.0, dt), 0.3))) for arm in ("sfast", "lfast")}
    resp["constant_preserved_bitwise"] = cst
    resp["pass_"] = bool(max(resp[a]["max_abs_err"] for a in ("sfast", "lfast")) < 1e-6 and resp["phase_match"]["max_rel_imag"] < 1e-12 and resp["phase_match"]["min_real"] > 0 and all(cst.values()))
    out["checks"]["section_response_and_phase_match"] = resp
    # 3. shadow (a = 0): neural trajectories bitwise native, filter states track the native deviation
    for arm in ("sfast", "lfast"):
        on0 = run_native_fast(x0, q_init_fast(x0, m, arm), p, G, m, dt, T, csr, arm, modal, 0.0, 400.0, 600.0, windows=wins, chunk=ck)
        sh = same(nat, on0, ("final", "filter_final", "fc_final", "c_last")); sh["filter_states_track"] = bool(not np.array_equal(on0["Q_final"], q_init_fast(x0, m, arm)))
        sh["y_record_is_native_deviation"] = bool(np.array_equal(on0["mem"]["y"], on0["mem"]["raw"] - np.broadcast_to(np.asarray(m, float), (N,))[:, None]))
        sh["pass"] = sh["pass"] and sh["filter_states_track"] and sh["y_record_is_native_deviation"]; out["checks"][f"{arm}_shadow_neural_bitwise_vs_native"] = sh
    # 4. mid-ramp and full filtering: the delivered signal in the field equals G W y rebuilt from the final state; y record equals it; arms differ
    for arm in ("sfast", "lfast"):
        rows = {}
        for tag, tabs in (("mid_ramp", 500.0), ("full", 1000.0)):
            o = run_native_fast(x0, q_init_fast(x0, m, arm), p, G, m, dt, T, csr, arm, modal, tabs, 400.0, 600.0, chunk=ck)
            a_f = np.array([nk._sender(1, o["final"][i]) for i in range(N)]); u = a_f - m; yf = np.empty(N); dq = np.empty((N, ARMS[arm]["ns"])); _fast_filter(u, o["Q_final"], ARMS[arm]["kind"], WC, np.zeros(N), yf, dq)
            al = float(_ramp(tabs + T, 400.0, 600.0)); yy = (1 - al) * u + al * yf; cc = G * (W @ yy)
            rows[tag] = dict(c_rel=float(np.max(np.abs(cc - o["c_last"])) / np.max(np.abs(cc))), y_last_equal=bool(np.array_equal(o["mem"]["y"][:, -1], yy)), differs_from_native=bool(not np.array_equal(o["final"], nat["final"])),
                             negative_delivered=int(o["acc"]["nnegtot"].sum()))
        rows["pass_"] = bool(all(r["c_rel"] < 1e-12 and r["y_last_equal"] and r["differs_from_native"] for r in rows.values() if isinstance(r, dict)))
        out["checks"][f"{arm}_delivered_witness"] = rows
    # 5. segmentation bitwise mid-ramp (lfast)
    Qi = q_init_fast(x0, m, "lfast"); ck2 = rc.steps(0.25, dt)
    a1 = run_native_fast(x0, Qi, p, G, m, dt, 1.0, csr, "lfast", modal, 450.0, 400.0, 600.0, chunk=ck2)
    b1 = run_native_fast(x0, Qi, p, G, m, dt, 0.5, csr, "lfast", modal, 450.0, 400.0, 600.0, chunk=ck2)
    b2 = run_native_fast(b1["final"], b1["Q_final"], p, G, m, dt, 0.5, csr, "lfast", modal, 450.5, 400.0, 600.0, fst=b1["filter_final"], fc=b1["fc_final"], chunk=ck2)
    seg = dict(final=bool(np.array_equal(a1["final"], b2["final"])), Q=bool(np.array_equal(a1["Q_final"], b2["Q_final"])), y=bool(np.array_equal(a1["mem"]["y"], np.concatenate([b1["mem"]["y"], b2["mem"]["y"]], 1))))
    seg["pass"] = all(seg.values()); out["checks"]["segmentation_bitwise_mid_ramp"] = seg
    # 6. the streamed Welch estimator equals scipy.signal.welch on the same samples (random fixture, two windows)
    rng = np.random.default_rng(7); n = rc.steps(30.0, dt); X = rng.standard_normal((3, n)) + np.sin(2 * np.pi * 41.0 * dt * np.arange(n))[None, :]
    class _S:
        maps = dict(raw=X)
    cfx = dict(dt=dt, windows=[[1.0, 15.0], [15.0, 30.0]])
    mine = fast_spectra(_S, cfx, 1.0, np.eye(3), dict(x=lambda i0, i1: X[:, i0:i1]), chunk_segments=3); nseg, starts = welch_layout(cfx, n); errs = []
    for w, st in enumerate(starts):
        seg_ = X[:, st[0]:st[-1] + nseg]; f, Pw = welch(seg_, fs=1 / dt, window="hann", nperseg=nseg, noverlap=nseg // 2, detrend="constant", scaling="density", axis=-1); df = f[1] - f[0]
        ref = np.stack([Pw[:, (f >= lo) & (f < hi)].sum(1) * df for lo, hi in FAST_BANDS], 0); errs.append(float(np.max(np.abs(mine["bandpow"][w, 0] - ref) / np.abs(ref))))
        errs.append(float(np.max(np.abs(mine["fullpow"][w, 0] - Pw.sum(1) * df) / (Pw.sum(1) * df))))
    out["checks"]["welch_equals_scipy"] = dict(max_rel_err=max(errs), nseg=mine["nseg"].tolist(), pass_=bool(max(errs) < 1e-12))
    # 7. cases
    cases, _, _, _ = fast_cases(S); t13 = q2.q2_cases(S)[0]
    out["checks"]["cases"] = dict(n=len(cases), ids=[c["id"] for c in cases], x0_equal_t13=[c["x0_sha"] == t["x0_sha"] for c, t in zip(cases, t13)], windows_rel=cases[0]["windows"], norm_rel=cases[0]["norm"],
                                  T_retained=cases[0]["T"], pass_=bool(len(cases) == 6 and all(c["x0_sha"] == t["x0_sha"] for c, t in zip(cases, t13))))
    out["pass_all"] = bool(all(v.get("pass", v.get("pass_", False)) for v in out["checks"].values()))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "checks.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps({k: v.get("pass", v.get("pass_")) for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"])
    return out


# ------------------------------------------------------------------ fixture, plan, run --------------------------------
def fixture_main():
    """Compressed three-arm fixture at IC 1401 outside the project (shadow 40 s, ramp 40-60 s, total 300 s, retained 240 s, windows
    [100, 200) and [200, 300) s absolute) through the full worker path, with a float64 twin of the y record; each record runs in its
    own process under the RSS monitor."""
    fix = os.path.join(rc.SCRATCH, "fixture_q2fast"); os.makedirs(os.path.join(fix, "cases"), exist_ok=True)
    cases, _, _, _ = fast_cases(shadow_end=40.0, ramp_end=60.0, t_total=300.0, retain=240.0, win_abs=((100.0, 200.0), (200.0, 300.0)), norm_abs=(100.0, 300.0), ics=(1401,))
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1"); rows = []
    for c in cases:
        cp = os.path.join(fix, "cases", c["id"] + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str); t0 = time.time()
        pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record_fixture", cp, fix], cwd=HERE, env=env); rss = 0.0
        while pr.poll() is None:
            time.sleep(1); r = q2._rss_gb(pr.pid); rss = max(rss, r) if np.isfinite(r) else rss
        res = json.load(open(os.path.join(fix, "results", c["id"] + ".json"))); row = {k: res.get(k) for k in ("id", "arm", "status", "error", "run_s", "fast_s", "analysis_s", "wall_s", "peak_rss_bytes", "rss_after_phase_bytes", "scratch_bytes", "scratch_provenance", "c_witness", "negative_delivered_rate_samples", "common_normalization")}
        row["rss_monitor_max_gb"] = rss; row["monitor_wall_s"] = time.time() - t0
        if res["status"] != "ok":
            row["traceback"] = res.get("traceback", "")[-3000:]; rows.append(row); break
        tw = res["fixture_twin"]; nm = tw["signals"]; B = np.array(tw["bandpow"]); Fp = np.array(tw["fullpow"])
        def cmp(a, b):
            d = np.abs(B[:, nm.index(a)] - B[:, nm.index(b)]); ref = np.abs(B[:, nm.index(b)]); floor = B[:, nm.index("dy" if a == "y" else "dC")]
            rel = np.where(ref > 0, d / np.where(ref > 0, ref, 1), np.nan)
            return dict(max_abs_err_per_band=d.max(axis=(0, 2)).tolist(), max_rel_err_per_band=np.nanmax(rel, axis=(0, 2)).tolist(), median_rel_err_per_band=np.nanmedian(rel, axis=(0, 2)).tolist(),
                        min_power_per_band=ref.min(axis=(0, 2)).tolist(), quantization_floor_max_per_band=floor.max(axis=(0, 2)).tolist(),
                        min_ratio_power_to_floor_per_band=np.min(ref / np.where(floor > 0, floor, np.nan), axis=(0, 2)).tolist())
        row["float32_vs_float64"] = dict(y=cmp("y", "y64"), C=cmp("C", "C64"), bands_hz=[list(b) for b in FAST_BANDS])
        row["median_band_power"] = {s: np.median(B[:, nm.index(s)], axis=(0, 2)).tolist() for s in ("rate", "y", "C")}
        row["median_fullpow"] = {s: float(np.median(Fp[:, nm.index(s)])) for s in ("rate", "y", "C")}
        rows.append(row)
    nat = [r for r in rows if r.get("arm") == "native" and r["status"] == "ok"]
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, schedule="shadow 0-40 s, ramp 40-60 s, total 300 s, retained 240 s, windows [100, 200) and [200, 300) s absolute; IC 1401", rows=rows)
    for r in rows:
        if r["status"] == "ok" and r["arm"] != "native" and nat:
            r["C_band_ratio_to_native_median"] = (np.array(r["median_band_power"]["C"]) / np.array(nat[0]["median_band_power"]["C"])).tolist()
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "fixture.json" if REC_DTYPE == np.float32 else f"fixture_{np.dtype(REC_DTYPE).name}.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps([{k: v for k, v in r.items() if k not in ("scratch_provenance",)} for r in rows], indent=1, default=float))
    return out


def plan_main():
    cases, S, ch, ics = fast_cases(); os.makedirs(OUT, exist_ok=True)
    man = dict(spec=SPEC, notes=list(SPEC_NOTES), task="Q2 test B", release=None, onset=cases[0]["onset"], arms={a: ARMS[a] for a in ARM_ORDER}, fast_measurement=cases[0]["fast_measurement"], workers=1,
               hours_ceiling=HOURS_CEILING, rss_ceiling_gb=RSS_CEILING_GB, record_s_estimate=RECORD_S_EST,
               cases=[dict(id=c["id"], arm=c["filter"]["arm"], ic=c["ic"], x0_sha=c["x0_sha"], chart_sha=c["chart_sha"], p_sha=c["p_sha"], W_sha=c["W_sha"]) for c in cases])
    with open(os.path.join(OUT, "queue.json"), "w") as fh:
        json.dump(dict(manifest=man, queue=cases), fh, indent=1, default=str)
    verify_queue(cases); print(json.dumps(man["cases"], indent=1)); print("queue verified"); return cases


def verify_queue(cases):
    fresh, _, _, _ = fast_cases()
    if len(cases) != 6 or any(json.dumps(a, sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(b, default=str)), sort_keys=True) for a, b in zip(cases, fresh)):
        raise RuntimeError("queue differs from the rebuilt six cases")
    return True


def run_main(release_commit):
    """One worker, queue verified, RSS/deadline monitor, stop on failure (as r1_q2onset.run_main)."""
    cases = json.load(open(os.path.join(OUT, "queue.json")))["queue"]; verify_queue(cases)
    if not json.load(open(os.path.join(OUT, "checks.json"))).get("pass_all"):
        raise RuntimeError("checks did not pass")
    ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time(); t_end = t_open + HOURS_CEILING * 3600.0; pins = s3b.pins()
    for nm in ("r1_q2.py", "r1_q2onset.py", "r1_q2fast.py"):
        pins[f"manuscript/code/ping/{nm}"] = rc.sha(os.path.join(HERE, nm))
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=release_commit, spec=SPEC, t0=t_open, t_end=t_end, workers=1, rss_ceiling_gb=RSS_CEILING_GB, pins=pins,
               git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), queue_sha=rc.sha(os.path.join(OUT, "queue.json")), checks_sha=rc.sha(os.path.join(OUT, "checks.json")))
    os.makedirs(os.path.join(OUT, "cases"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1"); stop = None
    for c in cases:
        cp = os.path.join(OUT, "cases", c["id"] + ".json")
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
        ledger.add(kind="job_done" if ok else "job_failed", job=c["id"], charged_s=wall, wall_s=wall, exit_code=pr.returncode, run_s=res.get("run_s"), fast_s=res.get("fast_s"), analysis_s=res.get("analysis_s"),
                   rss_monitor_max_gb=rss_max, error=res.get("error"), scratch_kept=res.get("scratch_kept"))
        if not ok:
            stop = f"stopped after the failure of {c['id']} (scratch preserved)"; ledger.add(kind="submissions_stopped", reason=stop)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), stopped=stop)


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
        r = record_main(sys.argv[2]); sys.exit(0 if r["status"] == "ok" else 1)
    elif cmd == "record_fixture":
        r = record_main(sys.argv[2], out_dir=sys.argv[3], scratch_root=os.path.join(rc.SCRATCH, "fit_q2fast_fixture"), twin64=True); sys.exit(0 if r["status"] == "ok" else 1)
    else:
        raise SystemExit(__doc__)
