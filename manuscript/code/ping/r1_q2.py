"""Q2 / T13: slow-transmission intervention in the native NMM1 PING network (Kaiti's proposal notes/2026-10-21_kaiti_q2/proposal.md,
f0205ce; K's go 21 Oct 14:43). A separate path beside the frozen kernels (r1_core.native_chunk, r1_delay.native_chunk_delay).

Field: dX_i/dt = f(X_i, p_i)/ts + gain G v_i/ts with v_i = sum_j W_ij y_j, y_j = F[a_j - m_j] the arm's causal linear filter of the
sender's rate deviation (a_j = S(x0 + x2 + x4)). Arms: native F = 1; sham (phase control) F = S(s) = D(-s)/D(s); atten F = H(s) = N(s)^2,
N = (s^2 + w0^2)/D(s), D = s^2 + b s + w0^2, w0 = 2 pi sqrt(f_L f_H), b = 4 pi (f_H - f_L), f_L = 0.01, f_H = 0.1 Hz. Each section is
q1' = q2, q2' = u - b q2 - w0^2 q1, output u - c b q2 (c = 1 for N, c = 2 for S); two N sections cascade for H. Filter states are
integrated jointly with the neural states at all four RK4 stages (the stage input is the stage rate deviation); filter clocks are
physical seconds (no factor k). Initialization at the equilibrium of the initial constant input (q1 = u(0)/w0^2, q2 = 0). The same
delivered signal C_i = G v_i feeds the field, the delivered-input accumulators (u_i = p_i + C_i after each step), the incoming 5-Hz
filter and the analysis drive X = 270 r_f + p + C_f (r1_delay.analyze_record_fit_delay); the counterfactual observation replaces
F by 1 on the arm's own rates (ro.drive). Compensation vector, W, m, receptor map and step unchanged; no renormalization, no clipping.

    ../.venv/bin/python r1_q2.py check                  # routine executable checks (checks.json), no production trajectories
    ../.venv/bin/python r1_q2.py plan                   # the six-case manifest (queue.json), no execution
    ../.venv/bin/python r1_q2.py run <release-commit>   # one worker, four-hour ceiling; then the report
    ../.venv/bin/python r1_q2.py record <case.json>     # one record (worker)
    ../.venv/bin/python r1_q2.py report                 # paired results from the saved archives
"""
import glob, json, os, subprocess, sys, time, traceback
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nodes, network_compare as nk, noise_compare as nc, sampler_nb as sn, hemodynamics as hd
import r1_core as rc, r1_observe as ro, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_delay as rd, r1_fc_score_saved as fs
import r1_variants as rv, r1_signal_io as sio

BLOCK = "q2"; OUT = os.path.join(rc.NOTES, "2026-10-21_klaus_q2"); SCRATCH = os.path.join(rc.SCRATCH, "fit_q2")
RELEASE = "f0205ce"; RELEASE_NOTE = "notes/2026-10-21_kaiti_q2/proposal.md"
F_LO, F_HI = 0.01, 0.1; W0 = 2.0 * np.pi * np.sqrt(F_LO * F_HI); BQ = 4.0 * np.pi * (F_HI - F_LO)
ARMS = {"native": dict(nsec=0, cmul=0.0, desc="native transmission, F = 1"),
        "sham": dict(nsec=1, cmul=2.0, desc="phase control, F = S(s) = D(-s)/D(s): unit gain at every frequency, the phase of H"),
        "atten": dict(nsec=2, cmul=1.0, desc="slow attenuation, F = H(s) = N(s)^2: 4% power at 0.01 and 0.1 Hz, 0 at the center, 99.996% at 40 Hz")}
ARM_ORDER = ("native", "sham", "atten")
T_Q2 = 2400.0; WIN_Q2 = ((400.0, 1400.0), (1400.0, 2400.0)); NORM_Q2 = (400.0, 2400.0)
G_Q2 = s3b.BLOCK9_G; ALPHA_Q2 = 1; BOV_Q2 = -1.5; ICS_Q2 = (1401, 1402)
HOURS_CEILING = 4.0; RSS_CEILING_GB = 40.0; RECORD_S_EST = 700.0; WORKERS = 1
GRID_S = 0.1; EXCERPT_S = 2.0; EXCERPT_LONG_S = 30.0
REF_CASE = os.path.join(s3b.FIT_DIR, "block4", "cases", "s3b_long_a1_b-1.5_ell0.45_ic1401_dt0.25ms.json")


# ------------------------------------------------------------------ filter algebra ----------------------------------
def transfer(f_hz, arm):
    s = 2j * np.pi * np.asarray(f_hz, float); D = s * s + BQ * s + W0 ** 2
    if arm == "native":
        return np.ones_like(s)
    if arm == "sham":
        return (s * s - BQ * s + W0 ** 2) / D
    return ((s * s + W0 ** 2) / D) ** 2


def transfer_table():
    f = [0.0, 0.001, 0.005, 0.01, float(np.sqrt(F_LO * F_HI)), 0.1, 0.2, 1.0, 30.0, 40.0, 50.0]
    rows = []
    for ff in f:
        S = transfer(ff, "sham"); H = transfer(ff, "atten")
        rows.append(dict(f_hz=ff, sham_power=float(abs(S) ** 2), atten_power=float(abs(H) ** 2), phase_deg=float(np.degrees(np.angle(S)))))
    w = 2 * np.pi * np.geomspace(1e-4, 100, 20001); phi = np.unwrap(np.angle(transfer(w / (2 * np.pi), "sham"))); gd = -np.gradient(phi, w)
    gds = {str(ff): float(gd[np.argmin(abs(w / (2 * np.pi) - ff))]) for ff in (0.001, 0.005, 0.01, float(np.sqrt(F_LO * F_HI)), 0.1, 1.0)}
    return dict(f_lo=F_LO, f_hi=F_HI, w0_rad_s=float(W0), b_per_s=float(BQ), poles_per_s=np.roots([1, BQ, W0 ** 2]).real.tolist(), slowest_time_constant_s=float(1 / min(-np.roots([1, BQ, W0 ** 2]).real)),
                dc_group_delay_s=float(2 * BQ / W0 ** 2), group_delay_s=gds, response=rows)


# ------------------------------------------------------------------ kernel -----------------------------------------
@njit(cache=True)
def _filter_stage(u, Q, nsec, cmul, w0, b, y, dQ):
    """Section cascade at one RK4 stage: u (N,) the section-1 input, Q (N, nsec, 2) the stage filter state; writes y (N,) and dQ."""
    N = u.size
    for j in range(N):
        x = u[j]
        for s in range(nsec):
            q1 = Q[j, s, 0]; q2 = Q[j, s, 1]
            dQ[j, s, 0] = q2
            dQ[j, s, 1] = x - b * q2 - w0 * w0 * q1
            x = x - cmul * b * q2
        y[j] = x


@njit(cache=True)
def _coupling(y, rp, ci, wv, v):
    N = v.size
    for i in range(N):
        acc = 0.0
        for q in range(rp[i], rp[i + 1]):
            acc += wv[q] * y[ci[q]]
        v[i] = acc


@njit(cache=True)
def _stage(XS, QS, par, ts, G, port, gain, m, rp, ci, wv, nsec, cmul, w0, b, a, u, y, v, dQ, KX, f):
    N, n = XS.shape
    for j in range(N):
        a[j] = nk._sender(1, XS[j]); u[j] = a[j] - m[j]
    _filter_stage(u, QS, nsec, cmul, w0, b, y, dQ)
    _coupling(y, rp, ci, wv, v)
    for i in range(N):
        sn.rhs1(XS[i], par[i], f)
        for k in range(n):
            KX[i, k] = f[k] / ts
        KX[i, port] += gain * G * v[i] / ts


@njit(cache=True)
def native_chunk_q2(X, Q, par, ts, dt, nsteps, kw, rp, ci, wv, G, m, port, gain, nsec, cmul, w0, b, x0, pr, pim, coef, fst, fc,
                    er, ez, out_r, out_zp, out_raw, out_c, out_clast, wlo, whi, usum, usq, umin, umax, rmin, rmax, pvmin, pvmax, nneg, nhigh, nnegdeliv, nnegtot, rmax_bound):
    """Joint RK4 of neural and filter states at the fixed step. kw: step offset for the window accumulators (segment-local).
    Returns (status, nr, nz, nraw)."""
    N, n = X.shape; ns = Q.shape[1]
    f = np.empty(n); a = np.empty(N); u = np.empty(N); y = np.empty(N); v = np.empty(N); lx = np.empty(N); last = np.empty(N)
    K1 = np.empty((N, n)); K2 = np.empty((N, n)); K3 = np.empty((N, n)); K4 = np.empty((N, n)); XP = np.empty((N, n))
    D1 = np.empty((N, ns, 2)); D2 = np.empty((N, ns, 2)); D3 = np.empty((N, ns, 2)); D4 = np.empty((N, ns, 2)); QP = np.empty((N, ns, 2))
    h2 = 0.5 * dt; h6 = dt / 6.0
    nr = 0; nz = 0; nw = 0; nwin = wlo.size
    for jstep in range(nsteps):
        sloc = kw + jstep
        _stage(X, Q, par, ts, G, port, gain, m, rp, ci, wv, nsec, cmul, w0, b, a, u, y, v, D1, K1, f)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K1[i, k]
            for s in range(ns):
                QP[i, s, 0] = Q[i, s, 0] + h2 * D1[i, s, 0]; QP[i, s, 1] = Q[i, s, 1] + h2 * D1[i, s, 1]
        _stage(XP, QP, par, ts, G, port, gain, m, rp, ci, wv, nsec, cmul, w0, b, a, u, y, v, D2, K2, f)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K2[i, k]
            for s in range(ns):
                QP[i, s, 0] = Q[i, s, 0] + h2 * D2[i, s, 0]; QP[i, s, 1] = Q[i, s, 1] + h2 * D2[i, s, 1]
        _stage(XP, QP, par, ts, G, port, gain, m, rp, ci, wv, nsec, cmul, w0, b, a, u, y, v, D3, K3, f)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + dt * K3[i, k]
            for s in range(ns):
                QP[i, s, 0] = Q[i, s, 0] + dt * D3[i, s, 0]; QP[i, s, 1] = Q[i, s, 1] + dt * D3[i, s, 1]
        _stage(XP, QP, par, ts, G, port, gain, m, rp, ci, wv, nsec, cmul, w0, b, a, u, y, v, D4, K4, f)
        for i in range(N):
            for k in range(n):
                X[i, k] = X[i, k] + h6 * (K1[i, k] + 2.0 * K2[i, k] + 2.0 * K3[i, k] + K4[i, k])
                if not np.isfinite(X[i, k]):
                    return 1, nr, nz, nw
            for s in range(ns):
                Q[i, s, 0] = Q[i, s, 0] + h6 * (D1[i, s, 0] + 2.0 * D2[i, s, 0] + 2.0 * D3[i, s, 0] + D4[i, s, 0])
                Q[i, s, 1] = Q[i, s, 1] + h6 * (D1[i, s, 1] + 2.0 * D2[i, s, 1] + 2.0 * D3[i, s, 1] + D4[i, s, 1])
                if not (np.isfinite(Q[i, s, 0]) and np.isfinite(Q[i, s, 1])):
                    return 1, nr, nz, nw
        for j in range(N):
            a[j] = nk._sender(1, X[j]); u[j] = a[j] - m[j]
        _filter_stage(u, Q, nsec, cmul, w0, b, y, D1)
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
            out_raw[i, nw] = a[i]
        nw += 1
        if jstep == nsteps - 1:
            for i in range(N):
                out_clast[i] = G * v[i]
    return 0, nr, nz, nw


@njit(cache=True)
def _filter_sine(A, f_hz, off, t_end, dt, nsec, cmul, w0, b):
    """The filter sections alone, RK4 at dt, driven by off + A sin(2 pi f t) evaluated at the stage times; returns the post-step outputs."""
    n = int(round(t_end / dt)); out = np.empty(n); Q = np.empty((1, nsec, 2)); dQ1 = np.empty((1, nsec, 2)); dQ2 = np.empty((1, nsec, 2)); dQ3 = np.empty((1, nsec, 2)); dQ4 = np.empty((1, nsec, 2)); QP = np.empty((1, nsec, 2))
    u = np.empty(1); y = np.empty(1)
    for s in range(nsec):
        Q[0, s, 0] = off / (w0 * w0); Q[0, s, 1] = 0.0
    h2 = 0.5 * dt; h6 = dt / 6.0
    for k in range(n):
        t = k * dt
        u[0] = off + A * np.sin(2.0 * np.pi * f_hz * t); _filter_stage(u, Q, nsec, cmul, w0, b, y, dQ1)
        for s in range(nsec):
            QP[0, s, 0] = Q[0, s, 0] + h2 * dQ1[0, s, 0]; QP[0, s, 1] = Q[0, s, 1] + h2 * dQ1[0, s, 1]
        u[0] = off + A * np.sin(2.0 * np.pi * f_hz * (t + h2)); _filter_stage(u, QP, nsec, cmul, w0, b, y, dQ2)
        for s in range(nsec):
            QP[0, s, 0] = Q[0, s, 0] + h2 * dQ2[0, s, 0]; QP[0, s, 1] = Q[0, s, 1] + h2 * dQ2[0, s, 1]
        _filter_stage(u, QP, nsec, cmul, w0, b, y, dQ3)
        for s in range(nsec):
            QP[0, s, 0] = Q[0, s, 0] + dt * dQ3[0, s, 0]; QP[0, s, 1] = Q[0, s, 1] + dt * dQ3[0, s, 1]
        u[0] = off + A * np.sin(2.0 * np.pi * f_hz * (t + dt)); _filter_stage(u, QP, nsec, cmul, w0, b, y, dQ4)
        for s in range(nsec):
            Q[0, s, 0] = Q[0, s, 0] + h6 * (dQ1[0, s, 0] + 2.0 * dQ2[0, s, 0] + 2.0 * dQ3[0, s, 0] + dQ4[0, s, 0])
            Q[0, s, 1] = Q[0, s, 1] + h6 * (dQ1[0, s, 1] + 2.0 * dQ2[0, s, 1] + 2.0 * dQ3[0, s, 1] + dQ4[0, s, 1])
        _filter_stage(u, Q, nsec, cmul, w0, b, y, dQ1)
        out[k] = y[0]
    return out


# ------------------------------------------------------------------ integration -------------------------------------
def q_init(x0, m, nsec):
    N = x0.shape[0]; Q = np.zeros((N, nsec, 2))
    a0 = np.array([nk._sender(1, np.asarray(x0[i], float)) for i in range(N)]); u0 = a0 - np.broadcast_to(np.asarray(m, float), (N,))
    for s in range(nsec):
        Q[:, s, 0] = u0 / W0 ** 2
    return Q


def run_native_q2(x_init, Q_init, par, G, m, dt, T, net_csr, arm, modal, fst=None, fc=None, windows=(), chunk=100_000, k=rc.K, sink=None):
    X = np.array(x_init, float).copy(); Q = np.array(Q_init, float).copy(); N = X.shape[0]
    par = np.asarray(par, float).copy(); m = np.broadcast_to(np.asarray(m, float), (N,)).copy()
    nsec = ARMS[arm]["nsec"]; cmul = float(ARMS[arm]["cmul"])
    if Q.shape != (N, nsec, 2):
        raise ValueError("filter state shape does not match the arm")
    nsteps = rc.steps(T, dt); er = rc.steps(rc.STORE_R, dt); ez = rc.steps(rc.STORE_Z, dt)
    if nsteps % ez or nsteps % er:
        raise ValueError("duration must be a whole number of storage intervals")
    rp, ci, wv = net_csr; x0 = np.asarray(modal[0], float); pc = np.asarray(modal[1], complex)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
    r_init = np.array([nk._sender(1, X[i]) for i in range(N)])
    fst = (np.array([nc.filter_init(coef, r_init[i]) for i in range(N)]) if fst is None else np.array(fst, float).copy())
    if fc is None:
        u0 = r_init - m; y0 = np.empty(N); dq = np.empty((N, nsec, 2)); _filter_stage(u0, Q, nsec, cmul, W0, BQ, y0, dq); v0 = np.empty(N); _coupling(y0, rp, ci, wv, v0); c_init = float(G) * v0
        fc = np.array([nc.filter_init(coef, c_init[i]) for i in range(N)])
    else:
        fc = np.array(fc, float).copy(); c_init = None
    wlo, whi = rc.window_steps(windows, dt); nwn = len(windows)
    acc = dict(usum=np.zeros((nwn, N)), usq=np.zeros((nwn, N)), umin=np.full((nwn, N), np.inf), umax=np.full((nwn, N), -np.inf),
               rmin=np.full(N, np.inf), rmax=np.full(N, -np.inf), pvmin=np.full(N, np.inf), pvmax=np.full(N, -np.inf), nneg=np.zeros(N, np.int64), nhigh=np.zeros(N, np.int64), nnegdeliv=np.zeros((nwn, N), np.int64), nnegtot=np.zeros(N, np.int64))
    mem = None
    if sink is None:
        mem = dict(r=np.empty((N, nsteps // er)), zp=np.empty((N, nsteps // ez), complex), raw=np.empty((N, nsteps)), c=np.empty((N, nsteps // er)))
        def sink(kind, start, block):
            mem[kind][:, start:start + block.shape[1]] = block
    cmax = max(chunk // ez, 1) * ez
    br = np.empty((N, cmax // er)); bz = np.empty((N, cmax // ez), complex); bw = np.empty((N, cmax)); bc = np.empty((N, cmax // er)); clast = np.zeros(N)
    pos = dict(r=0, zp=0, raw=0, c=0); s = 0
    while s < nsteps:
        mm = min(cmax, nsteps - s)
        st, nr, nz, nw = native_chunk_q2(X, Q, par, 1.0 / k, dt, mm, s, rp, ci, wv, float(G), m, rc.PORT, rc.B_GAIN, nsec, cmul, float(W0), float(BQ), x0, pc.real.copy(), pc.imag.copy(),
                                         coef, fst, fc, er, ez, br, bz, bw, bc, clast, wlo, whi, acc["usum"], acc["usq"], acc["umin"], acc["umax"], acc["rmin"], acc["rmax"], acc["pvmin"], acc["pvmax"],
                                         acc["nneg"], acc["nhigh"], acc["nnegdeliv"], acc["nnegtot"], float(nodes.R_MAX))
        if st:
            raise FloatingPointError(f"nonfinite state in chunk starting at step {s}")
        sink("r", pos["r"], br[:, :nr]); sink("zp", pos["zp"], bz[:, :nz]); sink("raw", pos["raw"], bw[:, :nw]); sink("c", pos["c"], bc[:, :nr])
        pos["r"] += nr; pos["zp"] += nz; pos["raw"] += nw; pos["c"] += nr; s += mm
    return dict(mem=mem, counts=pos, acc=acc, final=X, Q_final=Q, filter_coef=coef, filter_init=r_init, filter_final=fst, fc_init=c_init, fc_final=fc, c_last=clast,
                window_steps=(whi - wlo).astype(float), dt=dt, T=T, G=float(G), k=k)


class Q2Scratch(s3.Scratch):
    """Scratch memmaps r, zp, raw and the filtered delivered signal c (all deleted at retirement)."""
    def __init__(self, root, cid, N, dt, T):
        super().__init__(root, cid, N, dt, T, store_raw=True)
        n = rc.steps(T, dt); er = rc.steps(rc.STORE_R, dt)
        self.paths["c"] = os.path.join(root, f"{cid}_c.dat")
        if os.path.exists(self.paths["c"]):
            raise FileExistsError(self.paths["c"])
        self.maps["c"] = np.memmap(self.paths["c"], dtype=float, mode="w+", shape=(N, n // er)); self.pos["c"] = 0


def run_record_fit_q2(S, c, x0, p, G, m, modal, scratch, log=None):
    """Segmented joint integration (10-s segments); neural state, filter states, rate and incoming filters carried across segments."""
    N = S["net"]["N"]; dt = c["dt"]; T = c["T"]; arm = c["filter"]["arm"]; csr = S["net"]["csr"]
    wins = [tuple(w) for w in c["windows"]] + [tuple(c["norm"])]
    X = np.array(x0, float).copy(); Q = q_init(X, m, ARMS[arm]["nsec"]); fst = None; fc = None; f_init = None; c_init = None; acc = None; offsets = dict(r=0, zp=0, raw=0, c=0)
    n_total = rc.steps(T, dt); n_seg = rc.steps(s3.SEGMENT_S, dt); step = 0; segs = 0; t_start = time.time(); nnegdeliv = np.zeros((len(wins), N), np.int64); nnegtot = np.zeros(N, np.int64)
    while step < n_total:
        n_this = min(n_seg, n_total - step); t0 = step * dt; seg_len = n_this * dt
        local_w = [(max(lo - t0, 0.0), max(hi - t0, 0.0)) for lo, hi in wins]; local_w = [(lo, hi) for lo, hi in local_w if hi > lo]
        sink = lambda kind, start, block: scratch.sink(kind, offsets[kind] + start, block)
        o = run_native_q2(X, Q, p, G, m, dt, seg_len, csr, arm, modal, fst=fst, fc=fc, windows=local_w if local_w else (), chunk=rc.steps(min(seg_len, 1.0), dt), sink=sink)
        if f_init is None:
            f_init = o["filter_init"]; c_init = o["fc_init"]
        X, Q, fst, fc = o["final"], o["Q_final"], o["filter_final"], o["fc_final"]; nnegtot += o["acc"]["nnegtot"]; kk_ = 0
        for w_, (lo, hi) in enumerate(wins):
            if max(hi - t0, 0.0) > max(lo - t0, 0.0):
                nnegdeliv[w_] += o["acc"]["nnegdeliv"][kk_]; kk_ += 1
        for kk in o["counts"]:
            offsets[kk] += o["counts"][kk]
        acc = s3._merge_acc(acc, o["acc"], wins, t0); step += n_this; segs += 1
        if log is not None and segs % 30 == 0:
            log(f"{c['id']} {step * dt:.0f}/{T:.0f} s, {time.time() - t_start:.0f} s wall")
    return dict(final=X, Q_final=Q, filter_init=np.asarray(f_init, float), filter_final=np.asarray(fst, float), fc_init=np.asarray(c_init, float), fc_final=np.asarray(fc, float),
                acc=acc, counts=offsets, segments=segs, n_steps=n_total, nnegdeliv=nnegdeliv, nnegtot=nnegtot, c_last=o["c_last"])


# ------------------------------------------------------------------ observations ------------------------------------
def band_series(y, wins, nb):
    """Hann band coefficients, power and flag of one series over the windows (the production band_stats at both cadences)."""
    wn = len(wins); coef = np.zeros((wn, 2, nb), complex); power = np.zeros((wn, 2)); flag = np.zeros((wn, 2), bool)
    for w, (lo, hi) in enumerate(wins):
        y05, y1 = ro.windowed_pair(y, lo, hi); bs = s3.band_stats(y05, y1)
        coef[w, 0, :bs["F"][0].size] = bs["F"][0]; coef[w, 1, :bs["F"][1].size] = bs["F"][1]; power[w] = bs["P"]; flag[w] = bs["flag"]
    return coef, power, flag


def counterfactual(S, c, scratch, p, G, m, nb, mu_common=None, grid_idx=None, exn=(), ex_masks=()):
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
        Ri = np.asarray(R[i]); Ci = np.asarray(C[i])
        wi = W[i]; nz = np.flatnonzero(wi); inc = np.zeros(T_s)
        for j in nz:
            inc += wi[j] * (np.asarray(R[j]) - mvec[j])
        Xcf = rc.M_LOCAL * Ri + pp[i] + G * inc; Xd = rc.M_LOCAL * Ri + pp[i] + Ci
        b, mu = ro.bold(Xcf, norm_mask, rc.STORE_R); out["cf_mu"][i] = mu
        _, out["drive_cf_power"][:, :, i], _ = band_series(Xcf, wins, nb)
        if b is None:
            out["cf_status"][i] = 2; out["cf_flag"][:, :, i] = True
        else:
            out["cf_coef"][:, :, i, :], out["cf_power"][:, :, i], out["cf_flag"][:, :, i] = band_series(b, wins, nb)
            if grid_idx is not None:
                out["cf_bold_grid"][i] = b[grid_idx]
            if i in exn:
                for e, mk in enumerate(ex_masks):
                    out["cf_excerpts"][e][list(exn).index(i)] = b[mk]
        if mu_common is not None and np.isfinite(mu_common[i]) and mu_common[i] > 0:
            bn = hd.linear_exact(Xd / float(mu_common[i]) - 1.0, rc.STORE_R); out["cn_mu"][i] = float(mu_common[i]); out["cn_status"][i] = 0
            out["cn_coef"][:, :, i, :], out["cn_power"][:, :, i], out["cn_flag"][:, :, i] = band_series(bn, wins, nb)
    return out


SPEC_BANDS = ((0.0, 0.01), (0.01, 0.1), (0.1, 1.0), (1.0, 5.0)); SPEC_SIGNALS = ("rate", "local", "incoming", "drive"); SPEC_PAIRS = ((0, 2), (1, 2), (0, 3), (2, 3), (1, 0))
ENV_AA_HZ = nc.AA_CUTOFF_HZ


def _hann_fft(y):
    y = np.asarray(y, float); y = y - y.mean(); n = y.size; w = np.hanning(n); Y = np.fft.rfft(y * w); return Y, float(2.0 / (np.sum(w ** 2) * n)), n


def _band_sums(Y1, Y2, f, scale, n):
    """Band integrals of conj(Y1) Y2 (variance units; Y1 = Y2 gives the band power) over SPEC_BANDS. One-sided scaling: the DC
    bin and, for even n, the Nyquist bin carry half weight (no mirror image), as in scipy.signal.periodogram."""
    wgt = np.ones(f.size); wgt[0] = 0.5
    if n % 2 == 0:
        wgt[-1] = 0.5
    out = np.zeros(len(SPEC_BANDS), complex)
    for k, (lo, hi) in enumerate(SPEC_BANDS):
        sel = (f >= lo) & (f < hi); out[k] = scale * np.sum(wgt[sel] * np.conj(Y1[sel]) * Y2[sel])
    return out


def slow_spectra(S, c, scratch, p, G, m):
    """From the 0.5-ms scratch (rate r_f, local 270 r_f + p, incoming C_f, drive X) and the 1-ms modal projection (gamma envelope
    |z|): per window and node, Hann-periodogram band powers below 0.01, 0.01-0.1, 0.1-1 and 1-5 Hz, the complex band cross
    terms of the signal pairs, the envelope's production primary-band coefficients and power, and the anti-aliased (5-Hz
    Butterworth at 1 ms, the production anti-alias filter) envelope at 0.1 s. Nothing is reconstructed from coarse exports."""
    from scipy.signal import lfilter
    N = S["net"]["N"]; wins = [tuple(w) for w in c["windows"]]; wn = len(wins); pp = np.asarray(p, float)
    R = scratch.maps["r"]; C = scratch.maps["c"]; zp = scratch.maps["zp"]; t05 = ro.times(R.shape[1], rc.STORE_R); t1 = ro.times(zp.shape[1], rc.STORE_Z)
    nb_env = ro.band(np.zeros(int(ro.mask(t1, *wins[0]).sum())) + 1e-3 * np.arange(int(ro.mask(t1, *wins[0]).sum())), rc.STORE_Z)[0].size
    out = dict(bandpow=np.zeros((wn, len(SPEC_SIGNALS), len(SPEC_BANDS), N)), xpow=np.zeros((wn, len(SPEC_PAIRS), len(SPEC_BANDS), N), complex),
               env_bandpow=np.zeros((wn, len(SPEC_BANDS), N)), env_coef=np.zeros((wn, N, nb_env), complex), env_power=np.zeros((wn, N)), env_mean=np.zeros((wn, N)))
    coef = nc.butter2_lowpass(ENV_AA_HZ, rc.STORE_Z); per = rc.steps(GRID_S, rc.STORE_Z); nz = (zp.shape[1] // per) * per; env_slow = np.empty((N, nz // per))
    masks05 = [ro.mask(t05, lo, hi) for lo, hi in wins]; masks1 = [ro.mask(t1, lo, hi) for lo, hi in wins]
    for i in range(N):
        Ri = np.asarray(R[i]); Ci = np.asarray(C[i]); sig = (Ri, rc.M_LOCAL * Ri + pp[i], Ci, rc.M_LOCAL * Ri + pp[i] + Ci)
        E = np.abs(np.asarray(zp[i]))
        for w in range(wn):
            Ys = []; f = None; sc = None
            for si, y in enumerate(sig):
                Y, sc, n = _hann_fft(y[masks05[w]]); f = np.fft.rfftfreq(n, rc.STORE_R) if f is None else f; Ys.append(Y)
                out["bandpow"][w, si, :, i] = _band_sums(Y, Y, f, sc, n).real
            for pi, (a_, b_) in enumerate(SPEC_PAIRS):
                out["xpow"][w, pi, :, i] = _band_sums(Ys[a_], Ys[b_], f, sc, n)
            Ew = E[masks1[w]]; Y, sc1, n1 = _hann_fft(Ew); f1 = np.fft.rfftfreq(n1, rc.STORE_Z); out["env_bandpow"][w, :, i] = _band_sums(Y, Y, f1, sc1, n1).real; out["env_mean"][w, i] = float(Ew.mean())
            F, scl, pw = ro.band(Ew, rc.STORE_Z); out["env_coef"][w, i, :F.size] = F; out["env_power"][w, i] = pw
        b0, b1, b2, a1, a2 = coef; Ef, _ = lfilter([b0, b1, b2], [1.0, a1, a2], E[:nz], zi=nc.filter_init(coef, float(E[0]))); env_slow[i] = Ef[per - 1::per]
    out["env_slow_0p1s"] = env_slow
    return out


def export_grid(c, N_samples):
    t05 = ro.times(N_samples, rc.STORE_R); per = rc.steps(GRID_S, rc.STORE_R); idx = np.arange(per - 1, N_samples, per)
    if idx.size != rc.steps(c["T"], GRID_S):
        raise RuntimeError("the 0.1-s grid does not land on the 0.5-ms samples")
    ex_masks = [ro.mask(t05, lo, lo + EXCERPT_LONG_S) for lo, _ in c["windows"]]
    return t05, idx, ex_masks


def export_signals_q2(out_dir, c, net, p, G, m, scratch, arrays, cf, t05, idx, ex_masks, exn, env_slow):
    """Delivered-input BOLD and counterfactual BOLD of all 82 regions at 0.1 s; filtered rate, delivered signal and drive at 0.1 s
    (5-Hz anti-aliased signals subsampled; the production band coefficients stay the spectral reference); native excerpts of six regions."""
    os.makedirs(out_dir, exist_ok=True); N = net["N"]; labels = list(net["labels"]); pp = np.asarray(p, float)
    R = scratch.maps["r"]; C = scratch.maps["c"]; norm_mask = ro.mask(t05, *c["norm"]); t_out = t05[idx]
    B = np.full((N, idx.size), np.nan); mu = np.zeros(N); status = np.zeros(N, np.int64); bex = {}; Rg = np.empty((N, idx.size)); Cg = np.empty((N, idx.size))
    Rex = [np.empty((len(exn), int(mk.sum()))) for mk in ex_masks]; Cex = [np.empty((len(exn), int(mk.sum()))) for mk in ex_masks]; Xex = [np.empty((len(exn), int(mk.sum()))) for mk in ex_masks]
    for i in range(N):
        Ri = np.asarray(R[i]); Ci = np.asarray(C[i]); Xi = rc.M_LOCAL * Ri + pp[i] + Ci; Rg[i] = Ri[idx]; Cg[i] = Ci[idx]
        bi, mu_i = ro.bold(Xi, norm_mask, rc.STORE_R); mu[i] = mu_i
        if bi is None:
            status[i] = s3.STATUS["unassessed"]
        else:
            B[i] = bi[idx]
        if i in exn:
            k = list(exn).index(i)
            for e, mk in enumerate(ex_masks):
                Rex[e][k] = Ri[mk]; Cex[e][k] = Ci[mk]; Xex[e][k] = Xi[mk]
            if bi is not None:
                bex[i] = [bi[mk] for mk in ex_masks]
    ok = status == s3.STATUS["pass"]
    checks = dict(bold_mu_equals_archive=bool(np.array_equal(mu[ok], np.asarray(arrays["bold_mu"])[ok])), bold_status_equals_archive=bool(np.array_equal(status, np.asarray(arrays["bold_status"]))), n_unassessed_nodes=int(np.sum(~ok)))
    sub = np.array(["_" not in l for l in labels]); lab = np.array(labels)
    np.savez(os.path.join(out_dir, "bold_0p1s.npz"), t_s=t_out, bold=B, bold_mu=mu, bold_status=status, labels=lab, subcortical=sub, windows=np.array(c["windows"], float), norm=np.array(c["norm"], float))
    np.savez(os.path.join(out_dir, "bold_cf_0p1s.npz"), t_s=t_out, bold=cf["cf_bold_grid"], bold_mu=cf["cf_mu"], bold_status=cf["cf_status"], labels=lab)
    np.savez(os.path.join(out_dir, "slow_0p1s.npz"), t_s=t_out, rate_filtered=Rg, delivered_c_filtered=Cg, drive=rc.M_LOCAL * Rg + pp[:, None] + Cg, labels=lab,
             note="5-Hz anti-aliased rate, delivered signal C = G sum_j W_ij F[r_j - m] and drive X = 270 r + p + C, subsampled to 0.1 s; residual 5-10 Hz content aliases; the band coefficients in the archive are the spectral reference")
    raw = scratch.maps["raw"]; traw = ro.times(raw.shape[1], c["dt"]); exc = dict(nodes=np.array(exn, np.int64), labels=np.array(sio.EXCERPT_LABELS))
    for e, (lo, _) in enumerate(c["windows"]):
        mraw = ro.mask(traw, lo, lo + EXCERPT_S); mk = ex_masks[e]; tag = f"w{e + 1}"
        exc[f"{tag}_t_raw_s"] = traw[mraw]; exc[f"{tag}_rate_raw_all82"] = np.stack([np.asarray(raw[i])[mraw] for i in range(N)])
        exc[f"{tag}_t05_s"] = t05[mk]; exc[f"{tag}_rate_filtered"] = Rex[e]; exc[f"{tag}_delivered_c_filtered"] = Cex[e]; exc[f"{tag}_drive"] = Xex[e]
        exc[f"{tag}_bold"] = np.stack([bex[i][e] if i in bex else np.full(int(mk.sum()), np.nan) for i in exn]); exc[f"{tag}_bold_cf"] = cf["cf_excerpts"][e]
    np.savez(os.path.join(out_dir, "excerpts_native.npz"), **exc)
    np.savez(os.path.join(out_dir, "envelope_0p1s.npz"), t_s=GRID_S * (np.arange(env_slow.shape[1]) + 1), envelope=env_slow, labels=lab,
             note="display export: gamma envelope |p^H (x - x0)| of the 1-ms modal projection, passed through the production 5-Hz second-order Butterworth anti-alias filter at 1 ms and sampled every 0.1 s; residual 5-10 Hz content aliases, as in slow_0p1s; the archive's env_coef/env_power/env_bandpow, computed from the unfiltered 1-ms envelope, are the spectral reference")
    info = dict(case=c["id"], created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks=checks, filter=c["filter"],
                schema=dict(bold_0p1s="all 82 delivered-input BOLD traces at 0.1 s (every 200th 0.5-ms sample of linear_exact(X / mu - 1), X = 270 r_f + p + C_f); bold_mu over the norm interval; bold_status 0 pass, 2 unassessed",
                            bold_cf_0p1s="counterfactual observation: the unfiltered drive 270 r + p + G W (r - m) on this arm's own rates, own normalization",
                            slow_0p1s="rate_filtered, delivered_c_filtered and drive at 0.1 s for all 82 regions (see note); the archive arrays bandpow/xpow/env_bandpow from the 0.5-ms and 1-ms scratch are the spectral reference", envelope_0p1s="display export of the modal gamma envelope at 0.1 s after the 5-Hz filter (residual aliasing; see its note); the archive's env arrays are the reference",
                            excerpts_native="per scored window: 2 s of raw P2 rate at 0.25 ms for all 82 regions from the window start; 30 s at 0.5 ms of filtered rate, delivered C, drive, BOLD and counterfactual BOLD for six regions"))
    with open(os.path.join(out_dir, "signals.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    return checks


# ------------------------------------------------------------------ cases --------------------------------------------
def q2_cases(S=None):
    S = s3.setup() if S is None else S; S, ch, ics = s3b.setup_auto(BOV_Q2, ICS_Q2, S=S); cases = []
    for ic in ICS_Q2:
        for arm in ARM_ORDER:
            c = s3b.general_case(S, ch, ics, ALPHA_Q2, BOV_Q2, G_Q2, ic, T_Q2, WIN_Q2, NORM_Q2, f"q2{arm}")
            c.update(variant=f"q2{arm}", variant_desc=ARMS[arm]["desc"], release=RELEASE, release_note=RELEASE_NOTE, task="T13",
                     filter=dict(arm=arm, nsec=ARMS[arm]["nsec"], cmul=ARMS[arm]["cmul"], f_lo=F_LO, f_hi=F_HI, w0_rad_s=float(W0), b_per_s=float(BQ),
                                 applied_to="the rate deviation r_j - m transmitted on every existing long-range connection; the local recurrent rate is not filtered; compensation vector, W, m, receptor map and step unchanged",
                                 initialization="each section at the equilibrium of its initial constant input: q1 = u(0)/w0^2, q2 = 0", clocks="physical seconds, no acceleration factor",
                                 integration="joint RK4 with the neural states at all four stages"), status="ok")
            cases.append(c)
    return cases, S, ch, ics


# ------------------------------------------------------------------ worker -------------------------------------------
def record_main(case_path):
    threads = rs.enforce_threads(); c = json.load(open(case_path)); cid = c["id"]
    os.makedirs(os.path.join(OUT, "results"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True); res_path = os.path.join(OUT, "results", cid + ".json"); log_path = os.path.join(OUT, "logs", cid + ".progress")
    def log(msg):
        with open(log_path, "a") as fh:
            fh.write(time.strftime("%H:%M:%S ") + msg + "\n")
    t_all = time.time(); sc = None
    try:
        S = s3.setup(); N = S["net"]["N"]; p0 = s3b.pins(); p0["manuscript/code/ping/r1_q2.py"] = rc.sha(os.path.abspath(__file__))
        if s3.sha_arr(S["net"]["W"]) != c["W_sha"]:
            raise RuntimeError("worker network matrix differs from the case")
        bov = float(c["beta_over_H"]); S, ch, ics = s3b.setup_auto(bov, (int(c["ic"]),), S=S); x0 = ics[c["ic"]][0]; P = S["parent"]
        inp = rv.inputs_general(P["I"], c["alpha"], bov, c["G"], P["m"], S["net"]); p = inp["p"]; G = c["G"]; m = P["m"]; modal = (ch["x_star"], ch["p"])
        if s3.sha_arr(x0) != c["x0_sha"] or s3.chart_sha(ch) != c["chart_sha"] or s3.sha_arr(p) != c["p_sha"] or abs(inp["beta"] - c["beta"]) > 1e-9:
            raise RuntimeError("initial state, chart, input vector or physical beta differs from the case")
        fl = c["filter"]; arm = fl["arm"]
        if arm not in ARMS or fl["nsec"] != ARMS[arm]["nsec"] or fl["cmul"] != ARMS[arm]["cmul"] or abs(fl["w0_rad_s"] - W0) > 1e-12 or abs(fl["b_per_s"] - BQ) > 1e-12:
            raise RuntimeError("filter parameters differ from the case")
        os.makedirs(SCRATCH, exist_ok=True); sc = Q2Scratch(SCRATCH, cid, N, c["dt"], c["T"])
        t0 = time.time(); run = run_record_fit_q2(S, c, x0, p, G, m, modal, sc, log=log); sc.flush(); run_s = time.time() - t0; log(f"integration done {run_s:.0f} s")
        t0 = time.time(); res = rd.analyze_record_fit_delay(S, c, sc, run, p, G, m); log(f"production analysis done {time.time() - t0:.0f} s")
        mu_common = None; native_id = cid.replace(f"q2{arm}", "q2native"); npath = os.path.join(OUT, "records", native_id + ".npz")
        if arm != "native" and os.path.exists(npath):
            zn = np.load(npath); mu_common = np.where(np.asarray(zn["bold_status"]) == 0, np.asarray(zn["bold_mu"], float), np.nan)
        t05, gidx, ex_masks = export_grid(c, sc.maps["r"].shape[1]); exn = [list(S["net"]["labels"]).index(l) for l in sio.EXCERPT_LABELS]
        cf = counterfactual(S, c, sc, p, G, m, res["coef"].shape[4], mu_common=mu_common, grid_idx=gidx, exn=exn, ex_masks=ex_masks); log(f"counterfactual done {time.time() - t0:.0f} s")
        sp = slow_spectra(S, c, sc, p, G, m); analysis_s = time.time() - t0; log(f"slow spectra done; analysis {analysis_s:.0f} s")
        srcs = sc.sources(); arrays = s3.archive_auto(res, run, srcs); wins_n = len(c["windows"]); nb = arrays["coef"].shape[4]
        expected = s3.expected_schema_auto(N, wins_n, nb, int(arrays["crossing_times"].size)); expected["raw_sources"] = {"shape": [len(srcs), 1], "dtype": "float64"}
        qf = np.zeros((N, 4)); Qf = run["Q_final"]
        if Qf.shape[1]:
            qf[:, :2 * Qf.shape[1]] = Qf.reshape(N, -1)
        extra = dict(fc_init=run["fc_init"], fc_final=run["fc_final"], q_final=qf, nnegdeliv=run["nnegdeliv"].astype(float), nnegdeliv_total=run["nnegtot"].astype(float), c_last=run["c_last"],
                     cf_coef=cf["cf_coef"], cf_power=cf["cf_power"], cf_flag=cf["cf_flag"], cf_mu=cf["cf_mu"], cf_status=cf["cf_status"], drive_cf_power=cf["drive_cf_power"],
                     cn_coef=cf["cn_coef"], cn_power=cf["cn_power"], cn_flag=cf["cn_flag"], cn_mu=cf["cn_mu"], cn_status=cf["cn_status"],
                     bandpow=sp["bandpow"], xpow=sp["xpow"], env_bandpow=sp["env_bandpow"], env_coef=sp["env_coef"], env_power=sp["env_power"], env_mean=sp["env_mean"])
        for kk, vv in extra.items():
            arrays[kk] = vv; expected[kk] = {"shape": list(vv.shape), "dtype": str(vv.dtype)}
        ident = dict(case=cid, release=c["release"], block=f"fit_{BLOCK}", x0_sha=c["x0_sha"], chart_sha=c.get("chart_sha"), setting=None, variant=c.get("variant"), W_sha=c.get("W_sha"))
        meta = dict(case=c, pins=p0, threads=threads, raw_sources=srcs, carrier_reasons=res["carrier_reason_text"], bold_reasons=res["bold_reason"], mu_eff=res["mu_eff"],
                    common_normalization_source=(native_id if mu_common is not None else None),
                    spectra=dict(bandpow="(window, signal, band, node): Hann-periodogram power in variance units of the 0.5-ms signals rate r_f, local 270 r_f + p, incoming C_f, drive X over the bands [0, 0.01), [0.01, 0.1), [0.1, 1), [1, 5) Hz",
                                 xpow="(window, pair, band, node): complex band integrals of conj(Y_a) Y_b for the pairs " + str([(SPEC_SIGNALS[a_], SPEC_SIGNALS[b_]) for a_, b_ in SPEC_PAIRS]) + "; band coherence = |xpow| / sqrt(bandpow_a bandpow_b)",
                                 envelope="|p^H (x - x0)| at 1 ms (the modal projection chart of the case); env_bandpow as bandpow; env_coef/env_power the production primary-band Hann coefficients and power (ro.band at 1 ms); env_mean the window mean; the exported envelope_0p1s is anti-aliased at 5 Hz before sampling"), negative_delivered_rate_samples=dict(total=int(run["nnegtot"].sum()), per_window=run["nnegdeliv"].sum(1).tolist(), intervals=[list(w) for w in c["windows"]] + [list(c["norm"])])); emeta = dict(case=c, pins=p0)
        st = dict(alloc=0); base, rec = s3.save_record(OUT, cid, arrays, expected, ident, meta, emeta, srcs, st)
        scratch_bytes = sc.bytes(); sig_checks = export_signals_q2(os.path.join(OUT, "signals", cid), c, S["net"], p, G, m, sc, arrays, cf, t05, gidx, ex_masks, exn, sp["env_slow_0p1s"]); log("signals exported")
        rs.retire(base, ident, expected, emeta, scratch_root=rc.SCRATCH)
        out = dict(status="ok", id=cid, arm=arm, run_s=run_s, analysis_s=analysis_s, wall_s=time.time() - t_all, archive_bytes=st["alloc"], scratch_bytes=scratch_bytes, peak_rss_bytes=rs.rss_bytes(),
                   n_steps=run["n_steps"], npz_sha256=rec["npz_sha256"], flagged_bold_nodes=int(np.sum(arrays["flag"][2, :, 0, :])), bold_unassessed_nodes=int(np.sum(arrays["bold_status"] == 2)),
                   physical_ok_nodes=int(np.sum(arrays["physical_ok"])), carrier_assessed=int(np.sum(arrays["carrier_status"] == 0)), negative_delivered_rate_samples=dict(total=int(run["nnegtot"].sum()), per_window=run["nnegdeliv"].sum(1).tolist()),
                   common_normalization=(mu_common is not None), threads=threads, signal_export=sig_checks)
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(),
                   scratch_kept=[pth for pth in getattr(sc, "paths", {}).values() if os.path.exists(pth)] if sc is not None else [])
    with open(res_path, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "traceback"}))
    sys.exit(0 if out["status"] == "ok" else 1)


# ------------------------------------------------------------------ checks -------------------------------------------
def fit_sine(y, t, f_hz):
    A = np.column_stack([np.sin(2 * np.pi * f_hz * t), np.cos(2 * np.pi * f_hz * t), np.ones_like(t)]); co = np.linalg.lstsq(A, y, rcond=None)[0]
    return complex(co[0], co[1])      # y = Re[(co0 - i co1) ... ] : sin component co0, cos component co1 -> transfer = co0 + i co1 relative to sin input


def checks_main():
    S = s3.setup(); N = S["net"]["N"]; dt = s3b.DT; out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks={}, transfer=transfer_table())
    cases, S, ch, ics = q2_cases(S); ref = json.load(open(REF_CASE)); cn = [c for c in cases if c["filter"]["arm"] == "native" and c["ic"] == 1401][0]
    out["checks"]["case_identity_with_block4"] = dict(x0_sha=cn["x0_sha"] == ref["x0_sha"], chart_sha=cn["chart_sha"] == ref["chart_sha"], p_sha=cn["p_sha"] == ref["p_sha"], G=cn["G"] == ref["G"], beta=abs(cn["beta"] - ref["beta"]) < 1e-12)
    # 1. native arm bitwise against the production kernel (2 s from the block-4 state)
    x0 = ics[1401][0]; P = S["parent"]; inp = rv.inputs_general(P["I"], 1, BOV_Q2, G_Q2, P["m"], S["net"]); p = inp["p"]; m = P["m"]; modal = (ch["x_star"], ch["p"]); csr = S["net"]["csr"]
    T = 2.0; wins = ((0.5, 1.5),)
    o_ref = rc.run_native(x0, p, G_Q2, m, dt, T, csr, modal, windows=wins, store_raw=True, chunk=rc.steps(1.0, dt))
    o_q2 = run_native_q2(x0, q_init(x0, m, 0), p, G_Q2, m, dt, T, csr, "native", modal, windows=wins, chunk=rc.steps(1.0, dt))
    same = dict(final=bool(np.array_equal(o_ref["final"], o_q2["final"])), r=bool(np.array_equal(o_ref["mem"]["r"], o_q2["mem"]["r"])), zp=bool(np.array_equal(o_ref["mem"]["zp"], o_q2["mem"]["zp"])),
                raw=bool(np.array_equal(o_ref["mem"]["raw"], o_q2["mem"]["raw"])), usum=bool(np.array_equal(o_ref["acc"]["usum"], o_q2["acc"]["usum"])), usq=bool(np.array_equal(o_ref["acc"]["usq"], o_q2["acc"]["usq"])),
                filter_final=bool(np.array_equal(o_ref["filter_final"], o_q2["filter_final"])))
    same["pass"] = all(same.values()); out["checks"]["native_bitwise_vs_production_kernel_2s"] = same
    # 2. executable filter response at dt against the analytic transfer (sinusoid-driven sections, the kernel's own stage function)
    resp = {}
    for arm in ("sham", "atten"):
        rows = []
        for f in (0.001, 0.01, float(np.sqrt(F_LO * F_HI)), 0.1, 1.0, 40.0):
            t_fit = 500.0; t_end = t_fit + (3.0 / f if f < 1 else 20.0)
            y = _filter_sine(1.0, f, 0.0, t_end, dt, ARMS[arm]["nsec"], ARMS[arm]["cmul"], W0, BQ); t = dt * np.arange(1, y.size + 1); sel = t > t_fit
            Hm = fit_sine(y[sel], t[sel], f); Ha = complex(transfer(f, arm)); rows.append(dict(f_hz=f, measured=[Hm.real, Hm.imag], analytic=[Ha.real, Ha.imag], abs_err=abs(Hm - Ha)))
        resp[arm] = dict(rows=rows, max_abs_err=max(r["abs_err"] for r in rows))
    out["checks"]["executable_filter_response"] = dict(resp, pass_=bool(max(v["max_abs_err"] for v in resp.values()) < 1e-6))
    # 3. constant-input preservation (both arms: a constant input is passed exactly)
    cst = {arm: bool(np.array_equal(_filter_sine(0.0, 1.0, 0.3, 5.0, dt, ARMS[arm]["nsec"], ARMS[arm]["cmul"], W0, BQ), np.full(rc.steps(5.0, dt), 0.3))) for arm in ("sham", "atten")}
    out["checks"]["constant_input_preserved_bitwise"] = dict(cst, pass_=all(cst.values()))
    # 4. the delivered signal in the field equals the recomputed G W F[r - m] at the end of a 1-s atten run; the arms differ from native
    o_at = run_native_q2(x0, q_init(x0, m, 2), p, G_Q2, m, dt, 1.0, csr, "atten", modal, chunk=rc.steps(1.0, dt))
    a_f = np.array([nk._sender(1, o_at["final"][i]) for i in range(N)]); y = np.empty(N); dq = np.empty((N, 2, 2)); _filter_stage(a_f - m, o_at["Q_final"], 2, 1.0, W0, BQ, y, dq)
    c_np = G_Q2 * (S["net"]["W"] @ y); err = float(np.max(np.abs(c_np - o_at["c_last"]))); scale = float(np.max(np.abs(c_np)))
    o_sh = run_native_q2(x0, q_init(x0, m, 1), p, G_Q2, m, dt, 1.0, csr, "sham", modal, chunk=rc.steps(1.0, dt))
    o_na = run_native_q2(x0, q_init(x0, m, 0), p, G_Q2, m, dt, 1.0, csr, "native", modal, chunk=rc.steps(1.0, dt))
    out["checks"]["delivered_signal_witness_1s"] = dict(max_abs_err=err, scale=scale, rel=err / scale, pass_=bool(err / scale < 1e-10),
                                                       sham_differs_from_native=bool(not np.array_equal(o_sh["final"], o_na["final"])),
                                                       atten_differs_from_sham=bool(not np.array_equal(o_at["final"], o_sh["final"])), native_negative_delivered_samples=int(o_q2["acc"]["nnegtot"].sum()),
                                                       atten_negative_delivered_samples_1s=int(o_at["acc"]["nnegtot"].sum()), sham_negative_delivered_samples_1s=int(o_sh["acc"]["nnegtot"].sum()))
    # 5. the analysis drive uses the stored delivered signal: for the native arm, C_f equals G W (r_f - m) up to filter rounding
    R = o_q2["mem"]["r"]; C = o_q2["mem"]["c"]; Cw = G_Q2 * (S["net"]["W"] @ (R - m)); dmax = float(np.max(np.abs(C - Cw))); out["checks"]["native_stored_c_equals_GW_rf_minus_m"] = dict(max_abs=dmax, scale=float(np.max(np.abs(Cw))), pass_=bool(dmax < 1e-9 * max(1.0, float(np.max(np.abs(Cw))))))
    out["pass_all"] = bool(all(out["checks"][k].get("pass", out["checks"][k].get("pass_", all(v for v in out["checks"][k].values() if isinstance(v, bool)))) for k in out["checks"]))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "checks.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if not isinstance(vv, (list, dict))}) for k, v in out["checks"].items()}, indent=1, default=float)); print("pass_all", out["pass_all"])
    return out


# ------------------------------------------------------------------ queue, run -------------------------------------
def plan_main():
    cases, S, ch, ics = q2_cases(); os.makedirs(OUT, exist_ok=True)
    man = dict(release=RELEASE, release_note=RELEASE_NOTE, task="T13", operating_point=dict(alpha=ALPHA_Q2, beta_over_H=BOV_Q2, G=G_Q2, ics=list(ICS_Q2), T=T_Q2, windows=[list(w) for w in WIN_Q2], norm=list(NORM_Q2), dt=s3b.DT),
               arms={a: ARMS[a] for a in ARM_ORDER}, filter=transfer_table(), workers=WORKERS, hours_ceiling=HOURS_CEILING, rss_ceiling_gb=RSS_CEILING_GB, record_s_estimate=RECORD_S_EST,
               cases=[dict(id=c["id"], arm=c["filter"]["arm"], ic=c["ic"], x0_sha=c["x0_sha"], chart_sha=c["chart_sha"], p_sha=c["p_sha"], W_sha=c["W_sha"]) for c in cases])
    with open(os.path.join(OUT, "queue.json"), "w") as fh:
        json.dump(dict(manifest=man, queue=cases), fh, indent=1, default=str)
    verify_queue(cases); print(json.dumps(man["cases"], indent=1)); print("queue verified against rebuilt cases"); return cases


def _rss_gb(pid):
    try:
        return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(pid)], text=True).strip() or 0) * 1024 / 1e9      # ps reports KiB; the ceiling is in decimal GB
    except Exception:
        return float("nan")


def verify_queue(cases):
    """The queue must be exactly the approved six cases, with the identities of freshly rebuilt cases."""
    fresh, S, ch, ics = q2_cases(); keys = ("id", "x0_sha", "chart_sha", "p_sha", "W_sha", "G", "alpha", "beta_over_H", "beta", "ic", "T", "windows", "norm", "dt", "variant", "release")
    want = [(a, ic) for ic in ICS_Q2 for a in ARM_ORDER]
    got = [(c["filter"]["arm"], int(c["ic"])) for c in cases]
    if got != want or len(cases) != 6:
        raise RuntimeError(f"queue is not the approved six cases: {got}")
    for c, f in zip(cases, fresh):
        for k in keys:
            if json.dumps(c.get(k), sort_keys=True, default=str) != json.dumps(f.get(k), sort_keys=True, default=str):
                raise RuntimeError(f"queue case {c['id']} differs from the rebuilt case in {k}")
        if json.dumps(c["filter"], sort_keys=True) != json.dumps(f["filter"], sort_keys=True):
            raise RuntimeError(f"queue case {c['id']} differs from the rebuilt case in filter")
    return True


def run_main(release_commit):
    cases = json.load(open(os.path.join(OUT, "queue.json")))["queue"]; os.makedirs(OUT, exist_ok=True); ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time(); t_end = t_open + HOURS_CEILING * 3600.0
    chk = json.load(open(os.path.join(OUT, "checks.json")))
    if not chk.get("pass_all"):
        raise RuntimeError("checks did not pass")
    verify_queue(cases)
    pins = s3b.pins(); pins["manuscript/code/ping/r1_q2.py"] = rc.sha(os.path.abspath(__file__)); pins["manuscript/code/ping/r1_q2_report.py"] = rc.sha(os.path.join(HERE, "r1_q2_report.py"))
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=RELEASE, release_commit=release_commit, note=RELEASE_NOTE, t0=t_open, t_end=t_end, hours=HOURS_CEILING, workers=WORKERS, rss_ceiling_gb=RSS_CEILING_GB,
               git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), pins=pins, checks_sha=rc.sha(os.path.join(OUT, "checks.json")), queue_sha=rc.sha(os.path.join(OUT, "queue.json")),
               queue_verified=True, free_gb=s3b.free_gb(), phys_mem_gb=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9)
    os.makedirs(os.path.join(OUT, "cases"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1")
    done = {}; stop = None
    for c in cases:
        cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if os.path.exists(cp):
            if json.dumps(json.load(open(cp)), sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(c, default=str)), sort_keys=True):
                raise RuntimeError(f"existing case file differs from the queue: {cp}")
        else:
            with open(cp, "w") as fh:
                json.dump(c, fh, indent=1, default=str)
        rp = os.path.join(OUT, "results", c["id"] + ".json")
        if os.path.exists(os.path.join(OUT, "records", c["id"] + ".npz")) and os.path.exists(rp) and json.load(open(rp)).get("status") == "ok":
            ledger.add(kind="job_skipped", job=c["id"], note="archive present"); continue
        if stop:
            ledger.add(kind="job_skipped", job=c["id"], reason=stop); continue
        if time.time() + RECORD_S_EST > t_end:
            ledger.add(kind="job_skipped", job=c["id"], reason="deadline"); continue
        if s3b.free_gb() < s3b.MIN_FREE_GB:
            ledger.add(kind="job_skipped", job=c["id"], reason="disk"); continue
        logf = open(os.path.join(OUT, "logs", c["id"] + ".log"), "w"); t0 = time.time()
        pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record", cp], cwd=HERE, env=env, stdout=logf, stderr=subprocess.STDOUT)
        ledger.add(kind="job_start", job=c["id"], pid=pr.pid, t0=t0, free_gb=s3b.free_gb()); rss_max = 0.0; breach = None
        while pr.poll() is None:
            time.sleep(5); r = _rss_gb(pr.pid); rss_max = max(rss_max, r) if np.isfinite(r) else rss_max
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
        rcode = pr.returncode; logf.close(); wall = time.time() - t0
        res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"no result file, exit code {rcode}")
        if breach:
            res = dict(res, status="failed", error=breach, scratch_kept=sorted(glob.glob(os.path.join(SCRATCH, c["id"] + "_*.dat"))))
        ok = res.get("status") == "ok"
        ledger.add(kind="job_done" if ok else "job_failed", job=c["id"], charged_s=wall, wall_s=wall, exit_code=rcode, run_s=res.get("run_s"), analysis_s=res.get("analysis_s"), rss_monitor_max_gb=rss_max,
                   output_bytes=res.get("archive_bytes", 0), scratch_bytes=res.get("scratch_bytes"), rss_bytes=res.get("peak_rss_bytes"), error=res.get("error"), scratch_kept=res.get("scratch_kept"), free_gb=s3b.free_gb())
        done[c["id"]] = res
        if not ok:
            stop = f"stopped after the failure of {c['id']} (scratch preserved); a native failure would leave the filtered arms of that IC without common normalization"
            ledger.add(kind="submissions_stopped", reason=stop)
    try:
        report_main()
    except Exception as e:
        ledger.add(kind="report_failed", error=repr(e))
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), output_bytes=rs.dir_bytes(os.path.join(OUT, "records")),
               n_ok=sum(1 for v in done.values() if v.get("status") == "ok"), n_failed=sum(1 for v in done.values() if v.get("status") != "ok"), stopped=stop)
    print("block done", time.time() - t_open)


# ------------------------------------------------------------------ report --------------------------------------------
def report_main():
    import r1_q2_report
    return r1_q2_report.main()


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        checks_main()
    elif cmd == "plan":
        plan_main()
    elif cmd == "run":
        run_main(sys.argv[2])
    elif cmd == "record":
        record_main(sys.argv[2])
    elif cmd == "report":
        report_main()
    else:
        raise SystemExit(__doc__)
