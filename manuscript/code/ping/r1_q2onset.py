"""T13 gradual-onset follow-up (Kaiti's result_review.md, 029892e): the same two ICs, three arms, filters and 0.25-ms step as
r1_q2.py (imported unchanged), with a gradual intervention onset. Neural trajectories evolve with native transmission for
SHADOW_END s while the filter states track the native signal without feeding back; from SHADOW_END to RAMP_END the delivered
deviation is (1 - a) d + a F[d], d = r - m, a(t) = (1 - cos(pi (t - SHADOW_END)/(RAMP_END - SHADOW_END)))/2, evaluated at every
RK4 stage; a = 1 afterwards. The native arm uses the identity throughout. The same delivered signal feeds the field, the
accumulators and the observation. Only the final RETAIN s are kept at the original high rates (absolute times in the case);
the onset is streamed into per-10-s diagnostics (mean modal envelope, mean rate, a(t), negative delivered-rate counts).
Analysis windows [1000, 2000) and [2000, 3000) s absolute, normalization [1000, 3000) s.

    ../.venv/bin/python r1_q2onset.py check     # routine checks (no production trajectories)
    ../.venv/bin/python r1_q2onset.py plan      # the six-case queue
    ../.venv/bin/python r1_q2onset.py fixture   # a compressed end-to-end fixture outside the project (memory measurement)
    ../.venv/bin/python r1_q2onset.py run <release-commit>
    ../.venv/bin/python r1_q2onset.py record <case.json>
"""
import glob, json, os, subprocess, sys, time, traceback
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nodes, network_compare as nk, noise_compare as nc, sampler_nb as sn
import r1_core as rc, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_delay as rd, r1_variants as rv, r1_signal_io as sio
import r1_q2 as q2
from r1_q2 import _filter_stage, _coupling, ARMS, ARM_ORDER, W0, BQ

BLOCK = "q2onset"; OUT = os.path.join(rc.NOTES, "2026-10-21_klaus_q2onset"); SCRATCH = os.path.join(rc.SCRATCH, "fit_q2onset")
RELEASE_NOTE = "notes/2026-10-21_kaiti_q2/result_review.md"; SPEC_COMMIT = "029892e"
SHADOW_END = 400.0; RAMP_END = 600.0; T_TOTAL = 3000.0; RETAIN = 2400.0
WIN_ABS = ((1000.0, 2000.0), (2000.0, 3000.0)); NORM_ABS = (1000.0, 3000.0)
HOURS_CEILING = 2.0; RSS_CEILING_GB = 40.0; RECORD_S_EST = 650.0


@njit(cache=True)
def _ramp(t, t0, t1):
    if t <= t0:
        return 0.0
    if t >= t1:
        return 1.0
    return 0.5 * (1.0 - np.cos(np.pi * (t - t0) / (t1 - t0)))


@njit(cache=True)
def _stage_r(XS, QS, par, ts, G, port, gain, m, rp, ci, wv, nsec, cmul, w0, b, a, u, yf, y, v, dQ, KX, f, al):
    N, n = XS.shape
    for j in range(N):
        a[j] = nk._sender(1, XS[j]); u[j] = a[j] - m[j]
    _filter_stage(u, QS, nsec, cmul, w0, b, yf, dQ)
    for j in range(N):
        y[j] = u[j] if nsec == 0 else (1.0 - al) * u[j] + al * yf[j]
    _coupling(y, rp, ci, wv, v)
    for i in range(N):
        sn.rhs1(XS[i], par[i], f)
        for k in range(n):
            KX[i, k] = f[k] / ts
        KX[i, port] += gain * G * v[i] / ts


@njit(cache=True)
def native_chunk_onset(X, Q, par, ts, dt, nsteps, kw, tabs0, t0r, t1r, rp, ci, wv, G, m, port, gain, nsec, cmul, w0, b, x0, pr, pim, coef, fst, fc,
                       er, ez, out_r, out_zp, out_raw, out_c, out_clast, wlo, whi, usum, usq, umin, umax, rmin, rmax, pvmin, pvmax, nneg, nhigh, nnegdeliv, nnegtot, rmax_bound):
    """r1_q2.native_chunk_q2 with the blended delivered deviation (1 - a) d + a F[d]; a = _ramp(t) at each stage time (absolute
    t = tabs0 + (jstep + c) dt). The filter states always integrate with input d (shadow filtering before the ramp)."""
    N, n = X.shape; ns = Q.shape[1]
    f = np.empty(n); a = np.empty(N); u = np.empty(N); yf = np.empty(N); y = np.empty(N); v = np.empty(N); lx = np.empty(N); last = np.empty(N)
    K1 = np.empty((N, n)); K2 = np.empty((N, n)); K3 = np.empty((N, n)); K4 = np.empty((N, n)); XP = np.empty((N, n))
    D1 = np.empty((N, ns, 2)); D2 = np.empty((N, ns, 2)); D3 = np.empty((N, ns, 2)); D4 = np.empty((N, ns, 2)); QP = np.empty((N, ns, 2))
    h2 = 0.5 * dt; h6 = dt / 6.0
    nr = 0; nz = 0; nw = 0; nwin = wlo.size
    for jstep in range(nsteps):
        sloc = kw + jstep; t = tabs0 + jstep * dt
        _stage_r(X, Q, par, ts, G, port, gain, m, rp, ci, wv, nsec, cmul, w0, b, a, u, yf, y, v, D1, K1, f, _ramp(t, t0r, t1r))
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K1[i, k]
            for s in range(ns):
                QP[i, s, 0] = Q[i, s, 0] + h2 * D1[i, s, 0]; QP[i, s, 1] = Q[i, s, 1] + h2 * D1[i, s, 1]
        _stage_r(XP, QP, par, ts, G, port, gain, m, rp, ci, wv, nsec, cmul, w0, b, a, u, yf, y, v, D2, K2, f, _ramp(t + h2, t0r, t1r))
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K2[i, k]
            for s in range(ns):
                QP[i, s, 0] = Q[i, s, 0] + h2 * D2[i, s, 0]; QP[i, s, 1] = Q[i, s, 1] + h2 * D2[i, s, 1]
        _stage_r(XP, QP, par, ts, G, port, gain, m, rp, ci, wv, nsec, cmul, w0, b, a, u, yf, y, v, D3, K3, f, _ramp(t + h2, t0r, t1r))
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + dt * K3[i, k]
            for s in range(ns):
                QP[i, s, 0] = Q[i, s, 0] + dt * D3[i, s, 0]; QP[i, s, 1] = Q[i, s, 1] + dt * D3[i, s, 1]
        _stage_r(XP, QP, par, ts, G, port, gain, m, rp, ci, wv, nsec, cmul, w0, b, a, u, yf, y, v, D4, K4, f, _ramp(t + dt, t0r, t1r))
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
        al = _ramp(t + dt, t0r, t1r)
        for j in range(N):
            a[j] = nk._sender(1, X[j]); u[j] = a[j] - m[j]
        _filter_stage(u, Q, nsec, cmul, w0, b, yf, D1)
        for j in range(N):
            y[j] = u[j] if nsec == 0 else (1.0 - al) * u[j] + al * yf[j]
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


def run_native_onset(x_init, Q_init, par, G, m, dt, T, net_csr, arm, modal, tabs0, t0r, t1r, fst=None, fc=None, windows=(), chunk=100_000, k=rc.K, sink=None):
    """r1_q2.run_native_q2 with the onset kernel; the incoming filter starts from the blended C(0) (= native C(0) when a(tabs0) = 0)."""
    X = np.array(x_init, float).copy(); Q = np.array(Q_init, float).copy(); N = X.shape[0]
    par = np.asarray(par, float).copy(); m = np.broadcast_to(np.asarray(m, float), (N,)).copy()
    nsec = ARMS[arm]["nsec"]; cmul = float(ARMS[arm]["cmul"])
    nsteps = rc.steps(T, dt); er = rc.steps(rc.STORE_R, dt); ez = rc.steps(rc.STORE_Z, dt)
    if nsteps % ez or nsteps % er:
        raise ValueError("duration must be a whole number of storage intervals")
    rp, ci, wv = net_csr; x0 = np.asarray(modal[0], float); pc = np.asarray(modal[1], complex)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
    r_init = np.array([nk._sender(1, X[i]) for i in range(N)])
    fst = (np.array([nc.filter_init(coef, r_init[i]) for i in range(N)]) if fst is None else np.array(fst, float).copy())
    if fc is None:
        u0 = r_init - m; yf0 = np.empty(N); dq = np.empty((N, nsec, 2)); _filter_stage(u0, Q, nsec, cmul, W0, BQ, yf0, dq); al0 = float(_ramp(tabs0, t0r, t1r))
        y0 = u0 if nsec == 0 else (1.0 - al0) * u0 + al0 * yf0; v0 = np.empty(N); _coupling(y0, rp, ci, wv, v0); c_init = float(G) * v0
        fc = np.array([nc.filter_init(coef, c_init[i]) for i in range(N)])
    else:
        fc = np.array(fc, float).copy(); c_init = None
    wlo, whi = rc.window_steps(windows, dt); nwn = len(windows)
    acc = dict(usum=np.zeros((nwn, N)), usq=np.zeros((nwn, N)), umin=np.full((nwn, N), np.inf), umax=np.full((nwn, N), -np.inf),
               rmin=np.full(N, np.inf), rmax=np.full(N, -np.inf), pvmin=np.full(N, np.inf), pvmax=np.full(N, -np.inf), nneg=np.zeros(N, np.int64), nhigh=np.zeros(N, np.int64),
               nnegdeliv=np.zeros((nwn, N), np.int64), nnegtot=np.zeros(N, np.int64))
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
        st, nr, nz, nw = native_chunk_onset(X, Q, par, 1.0 / k, dt, mm, s, float(tabs0 + s * dt), float(t0r), float(t1r), rp, ci, wv, float(G), m, rc.PORT, rc.B_GAIN, nsec, cmul,
                                            float(W0), float(BQ), x0, pc.real.copy(), pc.imag.copy(), coef, fst, fc, er, ez, br, bz, bw, bc, clast, wlo, whi,
                                            acc["usum"], acc["usq"], acc["umin"], acc["umax"], acc["rmin"], acc["rmax"], acc["pvmin"], acc["pvmax"],
                                            acc["nneg"], acc["nhigh"], acc["nnegdeliv"], acc["nnegtot"], float(nodes.R_MAX))
        if st:
            raise FloatingPointError(f"nonfinite state in chunk starting at absolute time {tabs0 + s * dt}")
        sink("r", pos["r"], br[:, :nr]); sink("zp", pos["zp"], bz[:, :nz]); sink("raw", pos["raw"], bw[:, :nw]); sink("c", pos["c"], bc[:, :nr])
        pos["r"] += nr; pos["zp"] += nz; pos["raw"] += nw; pos["c"] += nr; s += mm
    return dict(mem=mem, counts=pos, acc=acc, final=X, Q_final=Q, filter_coef=coef, filter_init=r_init, filter_final=fst, fc_init=c_init, fc_final=fc, c_last=clast, T=T, dt=dt)


def run_record_onset(S, c, x0, p, G, m, modal, scratch, log=None):
    """Phase A (0 to t_retain0, streamed diagnostics, no scratch) then phase B (t_retain0 to t_total, retained in scratch), in 10-s
    segments; neural and filter states, rate and incoming filters carried throughout."""
    N = S["net"]["N"]; dt = c["dt"]; arm = c["filter"]["arm"]; csr = S["net"]["csr"]; on = c["onset"]; t_ret = on["t_retain0"]
    wins = [tuple(w) for w in c["windows"]] + [tuple(c["norm"])]
    X = np.array(x0, float).copy(); Q = q2.q_init(X, m, ARMS[arm]["nsec"]); fst = None; fc = None; f_init = None; c_init = None; acc = None
    offsets = dict(r=0, zp=0, raw=0, c=0); n_seg = rc.steps(s3.SEGMENT_S, dt); n_A = rc.steps(t_ret, dt); n_total = rc.steps(on["t_total"], dt)
    diag = dict(t_end=[], env_mean=[], rate_mean=[], a_end=[], neg=[]); nnegdeliv = np.zeros((len(wins), N), np.int64); neg_B = np.zeros(N, np.int64); neg_A = np.zeros(N, np.int64)
    step = 0; t_start = time.time(); nseg_done = 0; o = None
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
        o = run_native_onset(X, Q, p, G, m, dt, seg_len, csr, arm, modal, tabs, on["shadow_end"], on["ramp_end"], fst=fst, fc=fc,
                             windows=local_w if local_w else (), chunk=rc.steps(min(seg_len, 1.0), dt), sink=sink)
        if f_init is None:
            f_init = o["filter_init"]
        X, Q, fst, fc = o["final"], o["Q_final"], o["filter_final"], o["fc_final"]
        diag["t_end"].append(tabs + seg_len); diag["env_mean"].append(float(np.mean(blk["zp"]))); diag["rate_mean"].append(float(np.mean(blk["r"])))
        diag["a_end"].append(float(_ramp(tabs + seg_len, on["shadow_end"], on["ramp_end"]))); diag["neg"].append(int(o["acc"]["nnegtot"].sum()))
        if retained:
            if c_init is None:
                c_init = np.full(N, np.nan)        # the incoming filter is carried from t = 0; no restart value at the retained start
            neg_B += o["acc"]["nnegtot"]; kk_ = 0
            for w_, (lo, hi) in enumerate(wins):
                if max(hi - t0_rel, 0.0) > max(lo - t0_rel, 0.0):
                    nnegdeliv[w_] += o["acc"]["nnegdeliv"][kk_]; kk_ += 1
            for kk in o["counts"]:
                offsets[kk] += o["counts"][kk]
            acc = s3._merge_acc(acc, o["acc"], wins, t0_rel)
        else:
            neg_A += o["acc"]["nnegtot"]
        step += n_this; nseg_done += 1
        if log is not None and nseg_done % 30 == 0:
            log(f"{c['id']} {step * dt:.0f}/{on['t_total']:.0f} s, {time.time() - t_start:.0f} s wall")
    return dict(final=X, Q_final=Q, filter_init=np.asarray(f_init, float), filter_final=np.asarray(fst, float), fc_init=np.asarray(c_init, float), fc_final=np.asarray(fc, float),
                acc=acc, counts=offsets, n_steps=n_total, nnegdeliv=nnegdeliv, nnegtot=neg_A + neg_B, nneg_onset=neg_A, nneg_retained=neg_B, c_last=o["c_last"], diag=diag)


def onset_cases(S=None, shadow_end=SHADOW_END, ramp_end=RAMP_END, t_total=T_TOTAL, retain=RETAIN, win_abs=WIN_ABS, norm_abs=NORM_ABS, ics=q2.ICS_Q2):
    S = s3.setup() if S is None else S; S, ch, ics_ = s3b.setup_auto(q2.BOV_Q2, ics, S=S); t_ret = t_total - retain; cases = []
    wrel = tuple((lo - t_ret, hi - t_ret) for lo, hi in win_abs); nrel = (norm_abs[0] - t_ret, norm_abs[1] - t_ret)
    for ic in ics:
        for arm in ARM_ORDER:
            c = s3b.general_case(S, ch, ics_, q2.ALPHA_Q2, q2.BOV_Q2, q2.G_Q2, ic, retain, wrel, nrel, f"q2o{arm}")
            c.update(variant=f"q2o{arm}", variant_desc=ARMS[arm]["desc"] + "; gradual onset", release=SPEC_COMMIT, release_note=RELEASE_NOTE, task="T13-onset",
                     filter=dict(arm=arm, nsec=ARMS[arm]["nsec"], cmul=ARMS[arm]["cmul"], f_lo=q2.F_LO, f_hi=q2.F_HI, w0_rad_s=float(W0), b_per_s=float(BQ)),
                     onset=dict(shadow_end=shadow_end, ramp_end=ramp_end, t_total=t_total, t_retain0=t_ret,
                                ramp="a(t) = (1 - cos(pi (t - shadow_end)/(ramp_end - shadow_end)))/2 at every RK4 stage; 0 before, 1 after",
                                delivered="(1 - a) d + a F[d], d = r - m; filter states integrate with input d from t = 0",
                                windows_abs=[list(w) for w in win_abs], norm_abs=list(norm_abs),
                                time_convention="T, windows and norm in this case are relative to t_retain0 (the retained segment); absolute time = relative + t_retain0"), status="ok")
            cases.append(c)
    return cases, S, ch, ics_


def record_main(case_path, out_dir=None, scratch_root=None):
    out_dir = out_dir or OUT; scratch_root = scratch_root or SCRATCH
    threads = rs.enforce_threads(); c = json.load(open(case_path)); cid = c["id"]
    os.makedirs(os.path.join(out_dir, "results"), exist_ok=True); os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    res_path = os.path.join(out_dir, "results", cid + ".json"); log_path = os.path.join(out_dir, "logs", cid + ".progress")
    def log(msg):
        with open(log_path, "a") as fh:
            fh.write(time.strftime("%H:%M:%S ") + msg + "\n")
    t_all = time.time(); sc = None
    try:
        S = s3.setup(); N = S["net"]["N"]; p0 = s3b.pins(); p0["manuscript/code/ping/r1_q2.py"] = rc.sha(q2.__file__); p0["manuscript/code/ping/r1_q2onset.py"] = rc.sha(os.path.abspath(__file__))
        if s3.sha_arr(S["net"]["W"]) != c["W_sha"]:
            raise RuntimeError("worker network matrix differs from the case")
        bov = float(c["beta_over_H"]); S, ch, ics = s3b.setup_auto(bov, (int(c["ic"]),), S=S); x0 = ics[c["ic"]][0]; P = S["parent"]
        inp = rv.inputs_general(P["I"], c["alpha"], bov, c["G"], P["m"], S["net"]); p = inp["p"]; G = c["G"]; m = P["m"]; modal = (ch["x_star"], ch["p"])
        if s3.sha_arr(x0) != c["x0_sha"] or s3.chart_sha(ch) != c["chart_sha"] or s3.sha_arr(p) != c["p_sha"] or abs(inp["beta"] - c["beta"]) > 1e-9:
            raise RuntimeError("initial state, chart, input vector or physical beta differs from the case")
        arm = c["filter"]["arm"]
        os.makedirs(scratch_root, exist_ok=True); sc = q2.Q2Scratch(scratch_root, cid, N, c["dt"], c["T"])
        t0 = time.time(); run = run_record_onset(S, c, x0, p, G, m, modal, sc, log=log); sc.flush(); run_s = time.time() - t0; log(f"integration done {run_s:.0f} s")
        t0 = time.time(); res = rd.analyze_record_fit_delay(S, c, sc, run, p, G, m)
        mu_common = None; native_id = cid.replace(f"q2o{arm}", "q2onative"); npath = os.path.join(out_dir, "records", native_id + ".npz")
        if arm != "native" and os.path.exists(npath):
            zn = np.load(npath); mu_common = np.where(np.asarray(zn["bold_status"]) == 0, np.asarray(zn["bold_mu"], float), np.nan)
        t05, gidx, ex_masks = q2.export_grid(c, sc.maps["r"].shape[1]); exn = [list(S["net"]["labels"]).index(l) for l in sio.EXCERPT_LABELS]
        cf = q2.counterfactual(S, c, sc, p, G, m, res["coef"].shape[4], mu_common=mu_common, grid_idx=gidx, exn=exn, ex_masks=ex_masks)
        sp = q2.slow_spectra(S, c, sc, p, G, m); analysis_s = time.time() - t0; log(f"analysis done {analysis_s:.0f} s")
        srcs = sc.sources(); arrays = s3.archive_auto(res, run, srcs); wins_n = len(c["windows"]); nb = arrays["coef"].shape[4]
        expected = s3.expected_schema_auto(N, wins_n, nb, int(arrays["crossing_times"].size)); expected["raw_sources"] = {"shape": [len(srcs), 1], "dtype": "float64"}
        qf = np.zeros((N, 4)); Qf = run["Q_final"]
        if Qf.shape[1]:
            qf[:, :2 * Qf.shape[1]] = Qf.reshape(N, -1)
        dg = run["diag"]
        extra = dict(fc_final=run["fc_final"], q_final=qf, nnegdeliv=run["nnegdeliv"].astype(float), nnegdeliv_total=run["nnegtot"].astype(float), nneg_onset=run["nneg_onset"].astype(float), c_last=run["c_last"],
                     onset_t=np.array(dg["t_end"]), onset_env_mean=np.array(dg["env_mean"]), onset_rate_mean=np.array(dg["rate_mean"]), onset_a=np.array(dg["a_end"]), onset_neg=np.array(dg["neg"], float),
                     cf_coef=cf["cf_coef"], cf_power=cf["cf_power"], cf_flag=cf["cf_flag"], cf_mu=cf["cf_mu"], cf_status=cf["cf_status"], drive_cf_power=cf["drive_cf_power"],
                     cn_coef=cf["cn_coef"], cn_power=cf["cn_power"], cn_flag=cf["cn_flag"], cn_mu=cf["cn_mu"], cn_status=cf["cn_status"],
                     bandpow=sp["bandpow"], xpow=sp["xpow"], env_bandpow=sp["env_bandpow"], env_coef=sp["env_coef"], env_power=sp["env_power"], env_mean=sp["env_mean"])
        for kk, vv in extra.items():
            arrays[kk] = vv; expected[kk] = {"shape": list(vv.shape), "dtype": str(vv.dtype)}
        ident = dict(case=cid, release=c["release"], block=f"fit_{BLOCK}", x0_sha=c["x0_sha"], chart_sha=c.get("chart_sha"), setting=None, variant=c.get("variant"), W_sha=c.get("W_sha"))
        neg = dict(total=int(run["nnegtot"].sum()), onset_phase=int(run["nneg_onset"].sum()), retained=int(run["nneg_retained"].sum()), per_window=run["nnegdeliv"].sum(1).tolist())
        meta = dict(case=c, pins=p0, threads=threads, raw_sources=srcs, carrier_reasons=res["carrier_reason_text"], bold_reasons=res["bold_reason"], mu_eff=res["mu_eff"],
                    common_normalization_source=(native_id if mu_common is not None else None), negative_delivered_rate_samples=neg,
                    spectra=dict(bandpow="(window, signal, band, node): Hann-periodogram power in variance units; signals rate r_f, local 270 r_f + p, incoming C_f, drive X at 0.5 ms; bands [0, 0.01), [0.01, 0.1), [0.1, 1), [1, 5) Hz",
                                 xpow="(window, pair, band, node): complex band integrals of conj(Y_a) Y_b; pairs " + str([(q2.SPEC_SIGNALS[a_], q2.SPEC_SIGNALS[b_]) for a_, b_ in q2.SPEC_PAIRS]) + "; normalized band cross magnitude = |xpow| / sqrt(bandpow_a bandpow_b), not frequency-resolved magnitude-squared coherence",
                                 envelope="|p^H (x - x0)| at 1 ms; env_bandpow uses the same bands; env_coef/env_power use the production primary-band estimator; env_mean is the window mean. The 0.1-s display export has a 5-Hz low-pass filter and residual aliasing; archive arrays are the reference."),
                    onset_diagnostics="onset_t: absolute end time of each 10-s segment; onset_env_mean: mean |p^H(x - x0)| over regions and segment (1-ms samples); onset_rate_mean: mean 5-Hz filtered rate; onset_a: a(t) at segment end; onset_neg: negative delivered-rate samples per segment",
                    time_convention=c["onset"]["time_convention"]); emeta = dict(case=c, pins=p0)
        st = dict(alloc=0); base, rec = s3.save_record(out_dir, cid, arrays, expected, ident, meta, emeta, srcs, st)
        scratch_bytes = sc.bytes(); sig_checks = q2.export_signals_q2(os.path.join(out_dir, "signals", cid), c, S["net"], p, G, m, sc, arrays, cf, t05, gidx, ex_masks, exn, sp["env_slow_0p1s"])
        rs.retire(base, ident, expected, emeta, scratch_root=rc.SCRATCH)
        out = dict(status="ok", id=cid, arm=arm, run_s=run_s, analysis_s=analysis_s, wall_s=time.time() - t_all, archive_bytes=st["alloc"], scratch_bytes=scratch_bytes, peak_rss_bytes=rs.rss_bytes(),
                   n_steps=run["n_steps"], npz_sha256=rec["npz_sha256"], flagged_bold_nodes=int(np.sum(arrays["flag"][2, :, 0, :])), bold_unassessed_nodes=int(np.sum(arrays["bold_status"] == 2)),
                   physical_ok_nodes=int(np.sum(arrays["physical_ok"])), carrier_assessed=int(np.sum(arrays["carrier_status"] == 0)), negative_delivered_rate_samples=neg,
                   common_normalization=(mu_common is not None), threads=threads, signal_export=sig_checks)
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(),
                   scratch_kept=[pth for pth in getattr(sc, "paths", {}).values() if os.path.exists(pth)] if sc is not None else [])
    with open(res_path, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "traceback"}))
    return out


def checks_main():
    S = s3.setup(); N = S["net"]["N"]; dt = s3b.DT; out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks={})
    _, S, ch, ics = q2.q2_cases(S); x0 = ics[1401][0]; P = S["parent"]; inp = rv.inputs_general(P["I"], 1, q2.BOV_Q2, q2.G_Q2, P["m"], S["net"]); p = inp["p"]; m = P["m"]
    modal = (ch["x_star"], ch["p"]); csr = S["net"]["csr"]; G = q2.G_Q2; T = 1.0; wins = ((0.25, 0.75),); ck = rc.steps(0.5, dt)
    def same(a, b, fields):
        r = {f: bool(np.array_equal(a[f], b[f])) for f in fields}
        r.update(r_=bool(np.array_equal(a["mem"]["r"], b["mem"]["r"])), c_=bool(np.array_equal(a["mem"]["c"], b["mem"]["c"])), zp=bool(np.array_equal(a["mem"]["zp"], b["mem"]["zp"])),
                 usum=bool(np.array_equal(a["acc"]["usum"], b["acc"]["usum"])))
        r["pass"] = all(r.values()); return r
    nat = q2.run_native_q2(x0, q2.q_init(x0, m, 0), p, G, m, dt, T, csr, "native", modal, windows=wins, chunk=ck)
    native_mid = run_native_onset(x0, q2.q_init(x0, m, 0), p, G, m, dt, T, csr, "native", modal, 450.0, 400.0, 600.0, windows=wins, chunk=ck)
    out["checks"]["native_mid_ramp_bitwise_vs_native"] = same(nat, native_mid, ("final", "Q_final", "filter_final", "fc_final", "c_last"))
    for arm in ARM_ORDER:
        Qi = q2.q_init(x0, m, ARMS[arm]["nsec"])
        ref = q2.run_native_q2(x0, Qi, p, G, m, dt, T, csr, arm, modal, windows=wins, chunk=ck)
        on1 = run_native_onset(x0, Qi, p, G, m, dt, T, csr, arm, modal, 1000.0, -2.0, -1.0, windows=wins, chunk=ck)          # a = 1 throughout
        out["checks"][f"{arm}_a1_bitwise_vs_r1_q2"] = same(ref, on1, ("final", "Q_final", "filter_final", "fc_final", "c_last"))
        on0 = run_native_onset(x0, Qi, p, G, m, dt, T, csr, arm, modal, 0.0, 400.0, 600.0, windows=wins, chunk=ck)             # a = 0 throughout (shadow)
        sh = same(nat, on0, ("final", "filter_final", "fc_final", "c_last")); sh["filter_states_track"] = bool(arm == "native" or not np.array_equal(on0["Q_final"], Qi))
        sh["pass"] = sh["pass"] and sh["filter_states_track"]; out["checks"][f"{arm}_shadow_neural_bitwise_vs_native"] = sh
    ts_ = [399.0, 400.0, 450.0, 500.0, 550.0, 600.0, 601.0]; av = [float(_ramp(t, 400.0, 600.0)) for t in ts_]
    exp_ = [0.0, 0.0, (1 - np.cos(np.pi / 4)) / 2, 0.5, (1 - np.cos(3 * np.pi / 4)) / 2, 1.0, 1.0]
    Q2i = q2.q_init(x0, m, 2)
    mid = run_native_onset(x0, Q2i, p, G, m, dt, T, csr, "atten", modal, 500.0, 400.0, 600.0, chunk=ck)
    a0r = run_native_onset(x0, Q2i, p, G, m, dt, T, csr, "atten", modal, 0.0, 400.0, 600.0, chunk=ck)
    a1r = run_native_onset(x0, Q2i, p, G, m, dt, T, csr, "atten", modal, 1000.0, 400.0, 600.0, chunk=ck)
    a_f = np.array([nk._sender(1, mid["final"][i]) for i in range(N)]); u = a_f - m; yf = np.empty(N); dq = np.empty((N, 2, 2)); _filter_stage(u, mid["Q_final"], 2, 1.0, W0, BQ, yf, dq)
    al = float(_ramp(501.0, 400.0, 600.0)); cmid = G * (S["net"]["W"] @ ((1 - al) * u + al * yf))
    rp_ = dict(values=av, expected=exp_, values_ok=bool(np.allclose(av, exp_, atol=1e-15)), mid_ramp_differs_from_a0=bool(not np.array_equal(mid["final"], a0r["final"])),
               mid_ramp_differs_from_a1=bool(not np.array_equal(mid["final"], a1r["final"])), delivered_witness_rel=float(np.max(np.abs(cmid - mid["c_last"])) / np.max(np.abs(cmid))))
    rp_["pass"] = bool(rp_["values_ok"] and rp_["mid_ramp_differs_from_a0"] and rp_["mid_ramp_differs_from_a1"] and rp_["delivered_witness_rel"] < 1e-12); out["checks"]["ramp"] = rp_
    Q1i = q2.q_init(x0, m, 1); ck2 = rc.steps(0.25, dt)
    a1 = run_native_onset(x0, Q1i, p, G, m, dt, 1.0, csr, "sham", modal, 450.0, 400.0, 600.0, chunk=ck2)
    b1 = run_native_onset(x0, Q1i, p, G, m, dt, 0.5, csr, "sham", modal, 450.0, 400.0, 600.0, chunk=ck2)
    b2 = run_native_onset(b1["final"], b1["Q_final"], p, G, m, dt, 0.5, csr, "sham", modal, 450.5, 400.0, 600.0, fst=b1["filter_final"], fc=b1["fc_final"], chunk=ck2)
    seg = dict(final=bool(np.array_equal(a1["final"], b2["final"])), Q=bool(np.array_equal(a1["Q_final"], b2["Q_final"])), fc=bool(np.array_equal(a1["fc_final"], b2["fc_final"])),
               r=bool(np.array_equal(a1["mem"]["r"], np.concatenate([b1["mem"]["r"], b2["mem"]["r"]], 1))))
    seg["pass"] = all(seg.values()); out["checks"]["segmentation_bitwise_mid_ramp"] = seg
    cases, _, _, _ = onset_cases(S); t13 = q2.q2_cases(S)[0]
    out["checks"]["cases"] = dict(n=len(cases), ids=[c["id"] for c in cases], x0_equal_t13=[c["x0_sha"] == t["x0_sha"] for c, t in zip(cases, t13)], windows_rel=cases[0]["windows"],
                                  norm_rel=cases[0]["norm"], T_retained=cases[0]["T"], pass_=bool(len(cases) == 6 and all(c["x0_sha"] == t["x0_sha"] for c, t in zip(cases, t13))))
    out["pass_all"] = bool(all(v.get("pass", v.get("pass_", False)) for v in out["checks"].values()))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "checks.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps({k: v.get("pass", v.get("pass_")) for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"])
    return out


def fixture_main():
    """Compressed end-to-end fixture outside the project: shadow 40 s, ramp 40-60 s, total 300 s, retained 240 s, windows
    [100, 200) and [200, 300) absolute; the three arms at IC 1401 through the full worker."""
    fix = os.path.join(os.environ.get("Q2O_FIXTURE", "/tmp"), "q2onset_fixture"); os.makedirs(os.path.join(fix, "cases"), exist_ok=True)
    cases, _, _, _ = onset_cases(shadow_end=40.0, ramp_end=60.0, t_total=300.0, retain=240.0, win_abs=((100.0, 200.0), (200.0, 300.0)), norm_abs=(100.0, 300.0), ics=(1401,))
    rows = []
    for c in cases:
        cp = os.path.join(fix, "cases", c["id"] + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str)
        r = record_main(cp, out_dir=fix, scratch_root=os.path.join(rc.SCRATCH, "fit_q2onset_fixture"))
        rows.append({k: r.get(k) for k in ("id", "status", "error", "run_s", "analysis_s", "wall_s", "peak_rss_bytes", "negative_delivered_rate_samples", "common_normalization")})
        if r["status"] != "ok":
            print(r.get("traceback", "")[-2500:]); break
    print(json.dumps(rows, indent=1)); return rows


def plan_main():
    cases, S, ch, ics = onset_cases(); os.makedirs(OUT, exist_ok=True)
    man = dict(spec=SPEC_COMMIT, note=RELEASE_NOTE, task="T13-onset", onset=cases[0]["onset"], workers=1, hours_ceiling=HOURS_CEILING, rss_ceiling_gb=RSS_CEILING_GB, record_s_estimate=RECORD_S_EST,
               cases=[dict(id=c["id"], arm=c["filter"]["arm"], ic=c["ic"], x0_sha=c["x0_sha"], chart_sha=c["chart_sha"], p_sha=c["p_sha"], W_sha=c["W_sha"]) for c in cases])
    with open(os.path.join(OUT, "queue.json"), "w") as fh:
        json.dump(dict(manifest=man, queue=cases), fh, indent=1, default=str)
    print(json.dumps(man["cases"], indent=1)); return cases


def run_main(release_commit):
    """One worker, queue verified against rebuilt cases, RSS/deadline monitor, stop on failure (as r1_q2.run_main)."""
    cases = json.load(open(os.path.join(OUT, "queue.json")))["queue"]; fresh, _, _, _ = onset_cases()
    if any(json.dumps(a, sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(b, default=str)), sort_keys=True) for a, b in zip(cases, fresh)) or len(cases) != len(fresh):
        raise RuntimeError("queue differs from the rebuilt cases")
    if not json.load(open(os.path.join(OUT, "checks.json"))).get("pass_all"):
        raise RuntimeError("checks did not pass")
    ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time(); t_end = t_open + HOURS_CEILING * 3600.0
    pins = s3b.pins(); pins["manuscript/code/ping/r1_q2.py"] = rc.sha(q2.__file__); pins["manuscript/code/ping/r1_q2onset.py"] = rc.sha(os.path.abspath(__file__))
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=release_commit, spec=SPEC_COMMIT, t0=t_open, t_end=t_end, workers=1, rss_ceiling_gb=RSS_CEILING_GB, pins=pins,
               git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), queue_sha=rc.sha(os.path.join(OUT, "queue.json")), checks_sha=rc.sha(os.path.join(OUT, "checks.json")))
    os.makedirs(os.path.join(OUT, "cases"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1"); stop = None
    for c in cases:
        cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if os.path.exists(cp) and json.dumps(json.load(open(cp)), sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(c, default=str)), sort_keys=True):
            raise RuntimeError(f"existing case file differs from the queue: {cp}")
        json.dump(c, open(cp, "w"), indent=1, default=str)
        if stop or time.time() + RECORD_S_EST > t_end:
            ledger.add(kind="job_skipped", job=c["id"], reason=stop or "deadline"); continue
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
        ledger.add(kind="job_done" if ok else "job_failed", job=c["id"], charged_s=wall, wall_s=wall, exit_code=pr.returncode, run_s=res.get("run_s"), analysis_s=res.get("analysis_s"),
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
    else:
        raise SystemExit(__doc__)
