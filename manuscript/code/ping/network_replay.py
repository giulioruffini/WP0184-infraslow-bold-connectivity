"""Receiver response to filtered interregional input (specification notes/2026-10-13_kaiti_replay/release.md,
frozen in 505a53a).

The accepted noisy chain (NMM1/NMM2, osc_noise, G*, path and initial condition 401, frozen calibration) is
regenerated at both release A steps. Alongside it, four open-loop copies of node 0 receive m + T[d] from node 1,
with d = a_1 - m the centered native transmitted signal and T one of

    I identity, S all-pass sham [(s - alpha)/(s + alpha)]^2, H 4th-order Butterworth high-pass at 0.2 Hz, 0 zero.

Copies share node 0's initial state and Brownian increments and send nothing back. Physical coupling per copy:
NMM1 325 G W_01 T[d] in state derivative 5; NMM2 G W_01 T[d] / 0.001 in the v_E derivative (state 1). Source and
filter outputs are evaluated at both Heun stages; filters are real state-space systems integrated by the same Heun
step, started at equilibrium for the initial centered input. For the BOLD drive the same T acts on the outgoing
rate observation (NMM1 r_P2, the transmitted signal itself; NMM2 r_E, separate filter states, same m).

    ../.venv/bin/python network_replay.py timing
    ../.venv/bin/python network_replay.py run [--workers 2]
"""
import argparse, json, os, resource, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numba import njit
from scipy.signal import butter, tf2ss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nodes, noise_compare as nc, noise_ensemble as ne, network_fields as nfd, network_compare as nk
import network_checkpoint as ck, network_refine as nr, network_full as nf_, hemodynamics as hd, synaptic_drive as sd
import sampler_nb as sn
from noise_refine import sha, SOURCES, acf

OUT = os.path.join(HERE, "..", "..", "..", "notes", "2026-10-13_klaus_replay")
COPIES = ("I", "S", "H", "0")
HP_CUTOFF_HZ = 0.2
DIAG_S = 1e-4
SPECTRAL_BANDS = ((0.0, 0.01), (0.01, 0.1), (0.1, 0.5), (0.5, 2.0), (2.0, 25.0), (25.0, 500.0))
SOURCE, RECEIVER = 1, 0
BURN, RET = nf_.A_BURN, nf_.A_RET
STREAMS = {"NMM1": ("a",), "NMM2": ("a", "r")}          # filtered native streams: transmitted a, observed r


# ------------------------------------------------------------------ filters -------------------
def filters():
    """Real state-space (A, B, C, D) of H and S in seconds; alpha = a3/4 of the monic HP denominator."""
    num, den = butter(4, 2 * np.pi * HP_CUTOFF_HZ, btype="highpass", analog=True)
    Ah, Bh, Ch, Dh = tf2ss(num, den)
    alpha = den[1] / 4
    As = np.array([[-alpha, 0.0], [-2 * alpha, -alpha]]); Bs = np.array([[alpha], [alpha]])
    Cs = np.array([[-2.0, -2.0]]); Ds = np.array([[1.0]])
    pack = lambda A, B, C, D: (np.ascontiguousarray(A, float), np.ascontiguousarray(B[:, 0], float),
                               np.ascontiguousarray(C[0], float), float(D[0, 0]))
    return dict(H=pack(Ah, Bh, Ch, Dh), S=pack(As, Bs, Cs, Ds), alpha=float(alpha), hp_num=num.tolist(), hp_den=den.tolist())


def filter_equilibrium(A, B, u0):
    """State at rest for the constant input u0: A q + B u0 = 0."""
    return -np.linalg.solve(A, B * u0)


def analog_response(A, B, C, D, f_hz):
    s = 2j * np.pi * f_hz
    return complex(C @ np.linalg.solve(s * np.eye(len(A)) - A, B) + D)


@njit(cache=True)
def _fout(C, D, q, u):
    y = D * u
    for k in range(q.size):
        y += C[k] * q[k]
    return y


@njit(cache=True)
def _fderiv(A, B, q, u, g):
    for r in range(q.size):
        acc = B[r] * u
        for c in range(q.size):
            acc += A[r, c] * q[c]
        g[r] = acc


@njit(cache=True)
def filter_heun(A, B, C, D, q, u, dt):
    """Heun with input samples u[n], u[n+1]; returns outputs at every sample (testing helper)."""
    y = np.empty(u.size); g0 = np.empty(q.size); g1 = np.empty(q.size); qp = np.empty(q.size)
    y[0] = _fout(C, D, q, u[0])
    for n in range(u.size - 1):
        _fderiv(A, B, q, u[n], g0)
        for k in range(q.size):
            qp[k] = q[k] + g0[k] * dt
        _fderiv(A, B, qp, u[n + 1], g1)
        for k in range(q.size):
            q[k] += 0.5 * (g0[k] + g1[k]) * dt
        y[n + 1] = _fout(C, D, q, u[n + 1])
    return y


# ------------------------------------------------------------------ kernel --------------------
@njit(cache=True)
def _copy_drift(model, xs, par, ts, w01, G, port, gain, tval, out, f):
    if model == 1:
        sn.rhs1(xs, par, f)
    else:
        sn.rhs2(xs, par, f)
    v = w01 * tval
    for k in range(xs.size):
        out[k] = f[k] / ts
    out[port] += gain * G * v / ts


@njit(cache=True)
def replay_chunk(model, X, XS, QA, QR, par, ts, dt, dW, W, G, m, port, gain, Ls,
                 Ah, Bh, Ch, Dh, As, Bs, Cs, Ds, x0, pr, pim, dcoef, coef, fstP, fstS, fstT,
                 k0, every, every_d, out_p, out_zp, out_s, out_zs, out_t, out_d, nst, nd,
                 k_ret0, k_ret1, sums, ext, nneg, ident):
    """Advance parent chain, four copies and the source filters over dW.shape[0] steps from global step k0.
    QA/QR: filter states for the transmitted stream a and (NMM2) the observed stream r, rows (H 4, S 2).
    Stores at 1 ms (every): parent rate and direct-input channels, parent modal coordinates, copy rates and
    modal coordinates, AA-filtered T(r_1 - m) for I, S, H. Stores every_d steps the native diagnostic streams
    a_1 and its S/H outputs (NMM2 also r_E,1 and its outputs). Over retained steps accumulates the sums of
    m + T outputs and their extrema/negative counts (rows aI, aS, aH, rI, rS, rH), and copy-rate extrema.
    ident[0]: running max |XS_I - X_0|. Returns (status, nst, nd): 0 ok, 1 non-finite, 2 nonpositive MPR rate."""
    N, n = X.shape; nh = Ah.shape[0]; nsm = As.shape[0]; ncp = XS.shape[0]
    f = np.empty(n); a = np.empty(N)
    F0 = np.empty((N, n)); F1 = np.empty((N, n)); XP = np.empty((N, n))
    S0 = np.empty((ncp, n)); S1 = np.empty((ncp, n)); SP = np.empty((ncp, n))
    nstr = 2 if model == 2 else 1
    gh0 = np.empty((2, nh)); gh1 = np.empty((2, nh)); gs0 = np.empty((2, nsm)); gs1 = np.empty((2, nsm))
    qhP = np.empty((2, nh)); qsP = np.empty((2, nsm))
    tv0 = np.empty(ncp); tv1 = np.empty(ncp)
    lastP = np.empty((2, N)); lastS = np.empty(ncp); lastT = np.empty(3)
    w01 = W[0, 1]; m1 = m[1]; vals = np.empty(6)
    for jstep in range(dW.shape[0]):
        step = k0 + jstep
        # stage 0: parent drift (fills a with a(X)), source inputs, filter outputs and derivatives
        nk._ping_drift(model, X, par, ts, W, G, m, port, gain, F0, f, a)
        for s in range(nstr):
            u = (a[1] if s == 0 else X[1, 0]) - m1
            qh = QA[0] if s == 0 else QR[0]
            qs = QA[1] if s == 0 else QR[1]
            _fderiv(Ah, Bh, qh[:nh], u, gh0[s]); _fderiv(As, Bs, qs[:nsm], u, gs0[s])
            if s == 0:
                tv0[0] = u; tv0[1] = _fout(Cs, Ds, qs[:nsm], u); tv0[2] = _fout(Ch, Dh, qh[:nh], u); tv0[3] = 0.0
        for c in range(ncp):
            _copy_drift(model, XS[c], par, ts, w01, G, port, gain, tv0[c], S0[c], f)
        # predictors
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + F0[i, k] * dt + Ls[k] * dW[jstep, i]
        for c in range(ncp):
            for k in range(n):
                SP[c, k] = XS[c, k] + S0[c, k] * dt + Ls[k] * dW[jstep, 0]
        for s in range(nstr):
            qh = QA[0] if s == 0 else QR[0]
            qs = QA[1] if s == 0 else QR[1]
            for k in range(nh):
                qhP[s, k] = qh[k] + gh0[s, k] * dt
            for k in range(nsm):
                qsP[s, k] = qs[k] + gs0[s, k] * dt
        # stage 1 at the predicted states
        nk._ping_drift(model, XP, par, ts, W, G, m, port, gain, F1, f, a)
        for s in range(nstr):
            u = (a[1] if s == 0 else XP[1, 0]) - m1
            _fderiv(Ah, Bh, qhP[s], u, gh1[s]); _fderiv(As, Bs, qsP[s], u, gs1[s])
            if s == 0:
                tv1[0] = u; tv1[1] = _fout(Cs, Ds, qsP[s], u); tv1[2] = _fout(Ch, Dh, qhP[s], u); tv1[3] = 0.0
        for c in range(ncp):
            _copy_drift(model, SP[c], par, ts, w01, G, port, gain, tv1[c], S1[c], f)
        # correctors
        for i in range(N):
            for k in range(n):
                X[i, k] = X[i, k] + 0.5 * (F0[i, k] + F1[i, k]) * dt + Ls[k] * dW[jstep, i]
                if not np.isfinite(X[i, k]):
                    return 1, nst, nd
            if model == 2 and (X[i, 0] <= 0.0 or X[i, 2] <= 0.0):
                return 2, nst, nd
        for c in range(ncp):
            for k in range(n):
                XS[c, k] = XS[c, k] + 0.5 * (S0[c, k] + S1[c, k]) * dt + Ls[k] * dW[jstep, 0]
                if not np.isfinite(XS[c, k]):
                    return 1, nst, nd
            if model == 2 and (XS[c, 0] <= 0.0 or XS[c, 2] <= 0.0):
                return 2, nst, nd
        for s in range(nstr):
            qh = QA[0] if s == 0 else QR[0]
            qs = QA[1] if s == 0 else QR[1]
            for k in range(nh):
                qh[k] += 0.5 * (gh0[s, k] + gh1[s, k]) * dt
                if not np.isfinite(qh[k]):
                    return 1, nst, nd
            for k in range(nsm):
                qs[k] += 0.5 * (gs0[s, k] + gs1[s, k]) * dt
                if not np.isfinite(qs[k]):
                    return 1, nst, nd
        for k in range(n):
            dd = abs(XS[0, k] - X[0, k])
            if dd > ident[0]:
                ident[0] = dd
        # observations at the accepted state
        for i in range(N):
            lastP[0, i] = nk._biquad(coef, fstP[0, i], nk._rate(model, X[i]))
            lastP[1, i] = nk._biquad(coef, fstP[1, i], dcoef * dW[jstep, i] / dt)
        for c in range(ncp):
            rc = nk._rate(model, XS[c])
            lastS[c] = nk._biquad(coef, fstS[c], rc)
            if step >= k_ret0 and step < k_ret1:
                if rc < ext[6 + c, 0]:
                    ext[6 + c, 0] = rc
                if rc > ext[6 + c, 1]:
                    ext[6 + c, 1] = rc
                if rc < 0.0:
                    nneg[6 + c] += 1
        # transformed outgoing streams at the accepted state: rows aI aS aH (rI rS rH)
        ua = nk._sender(model, X[1]) - m1
        ur = (X[1, 0] - m1) if model == 2 else ua
        vals[0] = ua; vals[1] = _fout(Cs, Ds, QA[1][:nsm], ua); vals[2] = _fout(Ch, Dh, QA[0][:nh], ua)
        if model == 2:
            vals[3] = ur; vals[4] = _fout(Cs, Ds, QR[1][:nsm], ur); vals[5] = _fout(Ch, Dh, QR[0][:nh], ur)
        else:
            vals[3] = vals[0]; vals[4] = vals[1]; vals[5] = vals[2]
        for c in range(3):
            lastT[c] = nk._biquad(coef, fstT[c], vals[3 + c])
        if step >= k_ret0 and step < k_ret1:
            for r in range(6):
                v = m1 + vals[r]
                sums[r] += v
                if v < ext[r, 0]:
                    ext[r, 0] = v
                if v > ext[r, 1]:
                    ext[r, 1] = v
                if v < 0.0:
                    nneg[r] += 1
        if (step + 1) % every_d == 0:
            out_d[0, nd] = m1 + vals[0]; out_d[1, nd] = vals[1]; out_d[2, nd] = vals[2]
            if model == 2:
                out_d[3, nd] = m1 + vals[3]; out_d[4, nd] = vals[4]; out_d[5, nd] = vals[5]
            nd += 1
        if (step + 1) % every == 0:
            for i in range(N):
                out_p[0, i, nst] = lastP[0, i]; out_p[1, i, nst] = lastP[1, i]
                zr = 0.0; zi = 0.0
                for k in range(n):
                    dd = X[i, k] - x0[k]
                    zr += pr[k] * dd; zi -= pim[k] * dd
                out_zp[i, nst] = zr + 1j * zi
            for c in range(ncp):
                out_s[c, nst] = lastS[c]
                zr = 0.0; zi = 0.0
                for k in range(n):
                    dd = XS[c, k] - x0[k]
                    zr += pr[k] * dd; zi -= pim[k] * dd
                out_zs[c, nst] = zr + 1j * zi
            for c in range(3):
                out_t[c, nst] = lastT[c]
            nst += 1
    return 0, nst, nd


# ------------------------------------------------------------------ runner --------------------
def initial_filter_states(name, X, m1, F):
    """Filter states at rest for the initial centered inputs of a and (NMM2) r."""
    a0 = _sender_np(name, X[1])
    r0 = float(X[1, 0]) if name == "NMM2" else a0
    Ah, Bh, _, _ = F["H"]
    def pair(u):
        q = np.zeros((2, 4)); q[0] = filter_equilibrium(Ah, Bh, u - m1); q[1, :2] = (u - m1, -(u - m1))
        return q
    return pair(a0), pair(r0), dict(a0_centered=a0 - m1, r0_centered=r0 - m1)


def _sender_np(name, xi):
    if name == "NMM1":
        return float(nodes.sigmoid(xi[0] + xi[2] + xi[4], nodes.V0_P2))
    return float(xi[4])


def run_replay(R, net, sigma_native, dt_s, burn_s, T_s, incs, init, chunk=500_000, store_s=nk.STORE_S, diag_s=DIAG_S):
    """Integrate the parent chain and the four copies on the same increments (incs(m, 1) -> m x N)."""
    name, N, n = R["name"], net["N"], R["n"]
    if net["name"] != name or N != 3 or not np.allclose(net["W"], nk.MOTIFS["chain"]):
        raise ValueError("the receiver experiment uses the three-node chain")
    for nm, v in (("dt_s", dt_s), ("burn_s", burn_s), ("T_s", T_s)):
        if not (np.isfinite(v) and v > 0):
            raise ValueError(f"{nm} must be finite and positive")
    def steps(x):
        k = x / dt_s
        if abs(k - round(k)) > 1e-6:
            raise ValueError(f"{x} s is not a whole number of steps")
        return int(round(k))
    nburn, nret, every, every_d = steps(burn_s), steps(T_s), steps(store_s), steps(diag_s)
    if nburn % every or nret % every or every % every_d:
        raise ValueError("burn-in and retention must be whole storage intervals")
    nsteps = nburn + nret; nout = nsteps // every; ndg = nsteps // every_d
    W = np.ascontiguousarray(net["W"]); m = np.array(net["m"], float)
    Ls, _, _ = nk.physical_noise(R, sigma_native)
    _, _, dphys = sd.drive_constants(dict(R["pt"], par=float(net["par"][0])))
    dcoef = dphys * sigma_native * np.sqrt(R["ts"])
    X = np.array(init["x"], float).reshape(N, n).copy()
    XS = np.repeat(X[RECEIVER][None, :], len(COPIES), 0).copy()
    F = filters()
    QA, QR, q0info = initial_filter_states(name, X, m[SOURCE], F)
    QA0, QR0 = QA.copy(), QR.copy()
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt_s)
    r_init = nfd.rate_observation(net, X)
    fstP = np.zeros((2, N, 2)); fstS = np.zeros((len(COPIES), 2)); fstT = np.zeros((3, 2))
    for i in range(N):
        fstP[0, i] = nc.filter_init(coef, r_init[i])                   # as run_network: rate initialized, direct at 0
    for c in range(len(COPIES)):
        fstS[c] = nc.filter_init(coef, r_init[RECEIVER])
    u0 = q0info["r0_centered"]
    for c, v in enumerate((u0, u0, 0.0)):                               # I and S start at the input, H at rest
        fstT[c] = nc.filter_init(coef, v)
    out_p = np.empty((2, N, nout)); out_zp = np.empty((N, nout), complex)
    out_s = np.empty((len(COPIES), nout)); out_zs = np.empty((len(COPIES), nout), complex)
    out_t = np.empty((3, nout)); out_d = np.empty((6 if name == "NMM2" else 3, ndg))
    sums = np.zeros(6); ext = np.empty((6 + len(COPIES), 2)); ext[:, 0] = np.inf; ext[:, 1] = -np.inf
    nneg = np.zeros(6 + len(COPIES), np.int64); ident = np.zeros(1)
    Ah, Bh, Ch, Dh = F["H"]; As, Bs, Cs, Ds = F["S"]
    model = nc.MODEL_ID[name]; nst = 0; nd = 0; k = 0
    while k < nsteps:
        mm = min(chunk, nsteps - k)
        dW = np.ascontiguousarray(incs(mm, 1), dtype=float)
        if dW.shape != (mm, N) or not np.all(np.isfinite(dW)):
            raise ValueError(f"increments must be finite with shape ({mm}, {N})")
        st, nst, nd = replay_chunk(model, X, XS, QA, QR, float(net["par"][0]), R["ts"], dt_s, dW, W, net["G"], m,
                                   nfd.SPEC[name]["port"], nfd.SPEC[name]["port_gain"], Ls, Ah, Bh, Ch, Dh, As, Bs, Cs, Ds,
                                   R["x0"], np.ascontiguousarray(R["p"].real), np.ascontiguousarray(R["p"].imag), dcoef, coef,
                                   fstP, fstS, fstT, k, every, every_d, out_p, out_zp, out_s, out_zs, out_t, out_d, nst, nd,
                                   nburn, nburn + nret, sums, ext, nneg, ident)
        if st:
            raise FloatingPointError(f"{name}: guard failed ({st}) in chunk at step {k}")
        k += mm
    if nst != nout or nd != ndg:
        raise RuntimeError(f"stored {nst}/{nd}, expected {nout}/{ndg}")
    t = (np.arange(nout) + 1) * store_s; td = (np.arange(ndg) + 1) * diag_s
    rows = ("aI", "aS", "aH", "rI", "rS", "rH") + tuple(f"copy_{c}_rate" for c in COPIES)
    return dict(t=t, f=out_p, zp=out_zp, rs=out_s, zs=out_zs, tobs=out_t, td=td, diag=out_d,
                retained=(t >= burn_s - 1e-12) & (t < burn_s + T_s - 1e-12),
                retained_d=(td >= burn_s - 1e-12) & (td < burn_s + T_s - 1e-12),
                input_mean=dict(zip(rows[:6], (sums / nret).tolist())),
                extrema={r: dict(min=float(ext[j, 0]), max=float(ext[j, 1]), negative_steps=int(nneg[j])) for j, r in enumerate(rows)},
                identity_max_abs=float(ident[0]), n_retained_steps=nret, dcoef=dcoef, filter_coef=coef.tolist(),
                filter_states_initial=dict(a=QA0.tolist(), r=QR0.tolist(), **q0info),
                filter_states_final=dict(a=QA.tolist(), r=QR.tolist()),
                final=dict(x=X.copy(), xs=XS.copy()))


# ------------------------------------------------------------------ plain reference -----------
def reference_steps(R, net, sigma_native, dt_s, dW, init):
    """Plain NumPy Heun for the parent, the copies and the source filters (tests only). Returns final states
    and the transmitted values (I, S, H, 0) at both stages of the last step."""
    name, N, n = R["name"], net["N"], R["n"]
    Ls, _, _ = nk.physical_noise(R, sigma_native)
    F = filters(); m1 = net["m"][SOURCE]; w01 = net["W"][0, 1]
    port, gain, ts = nfd.SPEC[name]["port"], nfd.SPEC[name]["port_gain"], R["ts"]
    X = np.array(init["x"], float).ravel().copy()
    XS = [X.reshape(N, n)[0].copy() for _ in COPIES]
    QA, QR, _ = initial_filter_states(name, X.reshape(N, n), m1, F)
    qa = dict(H=QA[0].copy(), S=QA[1, :2].copy()); qr = dict(H=QR[0].copy(), S=QR[1, :2].copy())
    def outs(q, u):
        return [u, F["S"][2] @ q["S"] + F["S"][3] * u, F["H"][2] @ q["H"] + F["H"][3] * u, 0.0]
    def der(q, u):
        return {k: F[k][0] @ q[k] + F[k][1] * u for k in ("H", "S")}
    def copy_rhs(x, tv):
        g = nfd.SPEC[name]["node"]["rhs"](x, net["par"][0]) / ts
        g[port] += gain * net["G"] * (w01 * tv) / ts
        return g
    tvs = None
    for d in dW:
        Xm = X.reshape(N, n)
        u0 = _sender_np(name, Xm[1]) - m1
        tv0 = outs(qa, u0); ga0 = der(qa, u0)
        ur0 = (Xm[1, 0] - m1) if name == "NMM2" else u0; gr0 = der(qr, ur0)
        f0 = nfd.rhs(net, X); xp = X + f0 * dt_s + np.kron(d, Ls)
        s0 = [copy_rhs(XS[c], tv0[c]) for c in range(4)]
        sp = [XS[c] + s0[c] * dt_s + Ls * d[0] for c in range(4)]
        qap = {k: qa[k] + ga0[k] * dt_s for k in qa}; qrp = {k: qr[k] + gr0[k] * dt_s for k in qr}
        XPm = xp.reshape(N, n)
        u1 = _sender_np(name, XPm[1]) - m1
        tv1 = outs(qap, u1); ga1 = der(qap, u1)
        ur1 = (XPm[1, 0] - m1) if name == "NMM2" else u1; gr1 = der(qrp, ur1)
        X = X + 0.5 * (f0 + nfd.rhs(net, xp)) * dt_s + np.kron(d, Ls)
        XS = [XS[c] + 0.5 * (s0[c] + copy_rhs(sp[c], tv1[c])) * dt_s + Ls * d[0] for c in range(4)]
        qa = {k: qa[k] + 0.5 * (ga0[k] + ga1[k]) * dt_s for k in qa}
        qr = {k: qr[k] + 0.5 * (gr0[k] + gr1[k]) * dt_s for k in qr}
        tvs = (tv0, tv1)
    return dict(x=X.reshape(N, n), xs=np.array(XS), qa=qa, qr=qr, stages=tvs)


# ------------------------------------------------------------------ analysis ------------------
def band_powers_wide(y, dt):
    """Hann periodogram of the mean-subtracted series summed over SPECTRAL_BANDS (half-open, DC excluded)."""
    y = np.asarray(y, float); n = y.size; mu = float(y.mean())
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    Y = np.fft.rfft((y - mu) * w); f = np.fft.rfftfreq(n, dt)
    dens = 2 * np.abs(Y) ** 2 * dt / np.sum(w ** 2)
    out = {}
    for lo, hi in SPECTRAL_BANDS:
        sel = (f > 0) & (f >= lo) & ((f < hi) if hi < 500 else (f <= hi))
        out[f"{lo}-{hi}Hz"] = float(np.sum(dens[sel]) * (f[1] - f[0]))
    return dict(mean=mu, band_power=out, total_variance=float(np.var(y)))


def analyze_replay(R, net, o, sig, dt, wall):
    name, ts = R["name"], R["ts"]; keep = o["retained"]; G, m = net["G"], np.array(net["m"]); w01 = net["W"][0, 1]
    M, _, _ = sd.drive_constants(dict(R["pt"], par=float(R["pt"]["par"])))
    tonic = float(nfd.tonic(net)[0]); Nd = o["f"][1, RECEIVER]
    rates = {c: o["rs"][j] / ts for j, c in enumerate(COPIES)}           # per second
    C, f = ne.band_cov([rates[c][keep] for c in COPIES], nk.STORE_S)
    P = {c: float(C[j, j]) for j, c in enumerate(COPIES)}
    iS, iH = COPIES.index("S"), COPIES.index("H")
    dr = (rates["H"] - rates["S"])[keep]
    p_dr = nc.band_variance(dr, nk.STORE_S)
    tot = {c: float(np.var(rates[c][keep])) for c in COPIES}
    flag = {c: bool(P[c] < ck.LOW_FRACTION * tot[c] or P[c] <= 0) for c in COPIES}
    rate = dict(mean_per_s={c: float(rates[c][keep].mean()) for c in COPIES}, band_power=P,
                low_band_fraction=flag, band_cov=C.tolist(),
                signed_PH_minus_PS=P["H"] - P["S"], signed_PS_minus_PI=P["S"] - P["I"],
                power_of_rH_minus_rS=p_dr, band_rms_dr=float(np.sqrt(max(p_dr, 0))),
                cov_identity_rel=abs(P["H"] + P["S"] - 2 * C[iH, iS] - p_dr) / p_dr if p_dr > 0 else None,
                power_of_rS_minus_rI=nc.band_variance((rates["S"] - rates["I"])[keep], nk.STORE_S),
                parent_receiver_band_power=nc.band_variance(o["f"][0, RECEIVER][keep] / ts, nk.STORE_S))
    modal, series = {}, {}
    for j, c in enumerate(COPIES):
        ms = ck.modal_stats(o["zs"][j:j + 1, keep])
        series[c] = ms.pop("_acf")[0]
        modal[c] = dict(mean=ms["mean"][0], var=ms["var"][0], freq_hz=ms["freq_hz"][0], min_radius=ms["min_radius"][0])
    # BOLD drive of the receiver per copy; T acts on the outgoing rate observation
    tob = {"I": o["tobs"][0], "S": o["tobs"][1], "H": o["tobs"][2], "0": np.zeros_like(o["tobs"][0])}
    drive, bold, acc, Xfull = {}, {}, {}, {}
    for c in COPIES:
        r = o["rs"][COPIES.index(c)]
        local = (M * r + tonic - G * w01 * m[SOURCE]) / ts
        lr = G * w01 * (m[SOURCE] + tob[c]) / ts
        variants = dict(full=local + lr + Nd, no_long_range=local + Nd)
        Xfull[c] = variants["full"]
        drive[c], bold[c] = {}, {}
        for v, Xv in variants.items():
            mu = float(Xv[keep].mean())
            if not (np.isfinite(mu) and mu > 0):
                drive[c][v] = dict(failure="nonpositive or nonfinite mean; not computed"); continue
            u = Xv / mu
            yb = hd.linear_exact(u - 1, nk.STORE_S)
            drive[c][v] = dict(mean_per_s=mu, band_power=nc.band_variance(u[keep], nk.STORE_S))
            bold[c][v] = dict(band_power=nc.band_variance(yb[keep], nk.STORE_S))
        Cc, _ = ne.band_cov([local[keep], lr[keep], Nd[keep]], nk.STORE_S)
        vX = nc.band_variance(Xfull[c][keep], nk.STORE_S)
        acc[c] = dict(cov_local_longrange_direct=Cc.tolist(), var_X=vX, identity_rel=abs(Cc.sum() - vX) / vX if vX > 0 else None)
    dX = (Xfull["H"] - Xfull["S"])[keep]
    loc_d = (M * (o["rs"][iH] - o["rs"][iS]) / ts)[keep]; lr_d = (G * w01 * (tob["H"] - tob["S"]) / ts)[keep]
    Cd, _ = ne.band_cov([loc_d, lr_d], nk.STORE_S)
    drive_diff = dict(unnormalized_power_XH_minus_XS=nc.band_variance(dX, nk.STORE_S), cov_local_longrange=Cd.tolist(),
                      note="the shared direct term cancels in this unnormalized difference")
    # actual input spectra (0.1-ms diagnostic streams, retained window)
    kd = o["retained_d"]; D = o["diag"]
    spec = dict(a=dict(H_minus_S=band_powers_wide((D[2] - D[1])[kd], DIAG_S),
                       S_minus_I=band_powers_wide((D[1] - (D[0] - m[SOURCE]))[kd], DIAG_S),
                       native=band_powers_wide(D[0][kd], DIAG_S)))
    if name == "NMM2":
        spec["r"] = dict(H_minus_S=band_powers_wide((D[5] - D[4])[kd], DIAG_S),
                         S_minus_I=band_powers_wide((D[4] - (D[3] - m[SOURCE]))[kd], DIAG_S),
                         native=band_powers_wide(D[3][kd], DIAG_S))
    # operating-point shift implied by the achieved transmitted means
    shift = {}
    for c, row in (("I", "aI"), ("S", "aS"), ("H", "aH")):
        delta = G * w01 * (o["input_mean"][row] - m[SOURCE]) * (1.0 if name == "NMM1" else nodes.TAU_E)
        s_ = ck.lam_shift(name, float(R["pt"]["par"]), R["x0"], float(delta))
        shift[c] = dict(delta_native=float(delta), lambda_shift_per_s=[s_.real, s_.imag])
    shift["0"] = dict(delta_native=0.0, lambda_shift_per_s=[0.0, 0.0])
    res = dict(model=name, dt_s=dt, G=G, m=m.tolist(), sigma_native=sig, wall_s=wall, rate=rate, modal=modal,
               drive=drive, bold=bold, accounting=acc, drive_difference_H_minus_S=drive_diff, input_spectra=spec,
               input_mean=o["input_mean"], extrema=o["extrema"], operating_point_shift=shift,
               identity_max_abs=o["identity_max_abs"], filter_states_initial=o["filter_states_initial"])
    return res, series


def compare_levels(c, f, sc, sf, oc, of_):
    """Step checks per copy (1% power/mean, 0.01 ACF, where resolved) and the paired-response separation rule."""
    out = {}
    for cp in COPIES:
        chk = dict(rate_power_rel=None, modal_mean_rel=abs(c["modal"][cp]["mean"] - f["modal"][cp]["mean"]) / abs(f["modal"][cp]["mean"]),
                   acf_abs=float(np.max(np.abs(np.array(sc[cp]) - np.array(sf[cp])))), drive_power_rel={}, bold_power_rel={})
        resolved = not (c["rate"]["low_band_fraction"][cp] or f["rate"]["low_band_fraction"][cp])
        if resolved:
            chk["rate_power_rel"] = abs(c["rate"]["band_power"][cp] - f["rate"]["band_power"][cp]) / f["rate"]["band_power"][cp]
        for v in ("full", "no_long_range"):
            if "failure" in c["drive"][cp][v] or "failure" in f["drive"][cp][v]:
                continue
            a, b = c["drive"][cp][v]["band_power"], f["drive"][cp][v]["band_power"]
            chk["drive_power_rel"][v] = abs(a - b) / b if b > 0 else None
            a, b = c["bold"][cp][v]["band_power"], f["bold"][cp][v]["band_power"]
            chk["bold_power_rel"][v] = abs(a - b) / b if b > 0 else None
        vals = [chk["rate_power_rel"], chk["modal_mean_rel"]] + list(chk["drive_power_rel"].values()) + list(chk["bold_power_rel"].values())
        chk["pass"] = bool(resolved and all(x is not None and x < 0.01 for x in vals) and chk["acf_abs"] < 0.01)
        chk["rate_resolved"] = resolved
        out[cp] = chk
    keep = oc["retained"]
    assert np.allclose(oc["t"], of_["t"])
    ts = 1.0 if c["model"] == "NMM1" else 1e-3
    iS, iH = COPIES.index("S"), COPIES.index("H")
    drc = (oc["rs"][iH] - oc["rs"][iS])[keep] / ts; drf = (of_["rs"][iH] - of_["rs"][iS])[keep] / ts
    rms_f = float(np.sqrt(max(nc.band_variance(drf, nk.STORE_S), 0)))
    err = float(np.sqrt(max(nc.band_variance(drc - drf, nk.STORE_S), 0)))
    indiv = out["S"]["pass"] and out["H"]["pass"]
    sep = dict(band_rms_dr_fine=rms_f, band_rms_dr_coarse_minus_fine=err, ratio=rms_f / err if err > 0 else None,
               individual_checks_pass=indiv, numerically_separated=bool(indiv and err > 0 and rms_f > 10 * err),
               signed_PH_minus_PS=dict(coarse=c["rate"]["signed_PH_minus_PS"], fine=f["rate"]["signed_PH_minus_PS"]))
    if out["S"]["pass"]:
        sep["relative_PH_minus_PS"] = dict(coarse=c["rate"]["signed_PH_minus_PS"] / c["rate"]["band_power"]["S"],
                                           fine=f["rate"]["signed_PH_minus_PS"] / f["rate"]["band_power"]["S"])
    return dict(copies=out, paired_response=sep)


# ------------------------------------------------------------------ jobs ----------------------
def sources():
    return {fn: sha(os.path.join(HERE, fn)) for fn in SOURCES + ("network_fields.py", "network_compare.py", "network_checkpoint.py",
            "network_refine.py", "network_full.py", "network_replay.py", "noise_bridge_dt4.py", "hemodynamics.py", "synaptic_drive.py")}


def setup(name, level):
    m_pooled = nf_.calibration("osc_noise")[name]
    R, net, xs, _ = ck.build(name, "osc_noise", "chain", True, dict(m_pooled=m_pooled))
    h = nk.DT_S[name] / 2; depth = nr.LEVELS[level]; dt = h / 2 ** depth
    incs, srcs = nr.node_increments(name, net["N"], h, depth=depth)
    init = nk.initial_conditions(R, net, nr.REPLICA, x_star=xs)
    return R, net, dt, incs, srcs, init, m_pooled, ck.sigma_of(name, "osc_noise")


def parent_reproduction(o, name, level, n=None):
    """Parent rate/direct channels and modal coordinates against the accepted release A cache (first n samples)."""
    old = np.load(os.path.join(ne.CACHE, f"network_full_A_{name}_{level}.npz"))
    n = o["t"].size if n is None else n
    return {"t": bool(np.array_equal(o["t"][:n], old["t"][:n])),
            "f_rate": bool(np.array_equal(o["f"][0][:, :n], old["f"][0][:, :n])),
            "f_direct": bool(np.array_equal(o["f"][1][:, :n], old["f"][7][:, :n])),
            "zp": bool(np.array_equal(o["zp"][:, :n], old["zp"][:, :n]))}


def timing_one(args):
    name, level = args
    R, net, dt, incs, srcs, init, m_pooled, sig = setup(name, level)
    t0 = time.time()
    run_replay(R, net, sig, dt, 0.001, 0.001, nr.node_increments(name, 3, nk.DT_S[name] / 2, depth=nr.LEVELS[level])[0], init)
    compile_s = time.time() - t0                                    # includes the first (cached) compilation
    t0 = time.time()
    o = run_replay(R, net, sig, dt, 0.5, 0.5, incs, init)
    wall = time.time() - t0
    rep = parent_reproduction(o, name, level)
    steps = int(round(1.0 / dt))
    full_steps = int(round((BURN + RET) / dt))
    bytes_run = sum(o[k].nbytes for k in ("t", "f", "zp", "rs", "zs", "tobs", "td", "diag")) * (BURN + RET)
    return args, dict(dt_s=dt, compile_plus_2ms_s=compile_s, integration_1s_wall_s=wall, us_per_step=wall / steps * 1e6,
                      est_full_wall_min=wall / steps * full_steps / 60, est_cache_GB=bytes_run / 1e9,
                      parent_reproduces_A_cache_first_1s=rep, identity_max_abs=o["identity_max_abs"],
                      extrema_copy_rates={c: o["extrema"][f"copy_{c}_rate"] for c in COPIES})


def main_timing():
    os.makedirs(OUT, exist_ok=True)
    jobs = [(n, lv) for n in ("NMM1", "NMM2") for lv in nf_.A_LEVELS[n]]
    out = {}
    for j in jobs:                                                  # serial, so timings are not contended
        a, r = timing_one(j); out[f"{a[0]}/{a[1]}"] = r
        print(a, {k: r[k] for k in ("integration_1s_wall_s", "est_full_wall_min", "identity_max_abs")}, r["parent_reproduces_A_cache_first_1s"], flush=True)
    tot = sum(r["est_full_wall_min"] for r in out.values())
    res = dict(meta=dict(nf_.env(), sources=sources(), release="505a53a", command="../.venv/bin/python network_replay.py timing"),
               runs=out, est_total_serial_h=tot / 60, est_total_cache_GB=sum(r["est_cache_GB"] for r in out.values()))
    json.dump(ck._clean(res), open(os.path.join(OUT, "preflight_timing.json"), "w"), indent=1, allow_nan=False)
    print("total serial h", tot / 60, "cache GB", res["est_total_cache_GB"])


def run_one(args):
    name, level = args
    R, net, dt, incs, srcs, init, m_pooled, sig = setup(name, level)
    t0 = time.time()
    o = run_replay(R, net, sig, dt, BURN, RET, incs, init)
    wall = time.time() - t0
    rep = parent_reproduction(o, name, level)
    if not all(rep.values()):
        raise RuntimeError(f"{name} {level}: parent chain does not reproduce the accepted A cache: {rep}")
    os.makedirs(ne.CACHE, exist_ok=True)
    path = os.path.join(ne.CACHE, f"network_replay_{name}_{level}.npz")
    if os.path.exists(path):
        raise RuntimeError(f"refusing to overwrite {path}")
    meta = dict(name=name, level=level, dt_s=dt, m=m_pooled, G=net["G"], sigma_native=sig, burn_s=BURN, retained_s=RET,
                streams=nr.parent_streams(name, 3), bridge_suffixes=nr.BRIDGE_SUFFIXES[:nr.LEVELS[level]],
                initial=dict(x=np.asarray(init["x"]).tolist(), phases=init["phases"], radii_over_R=init["radii_over_R"]),
                filters={k: v for k, v in filters().items() if k in ("alpha", "hp_num", "hp_den")},
                filter_states_initial=o["filter_states_initial"], store_s=nk.STORE_S, diag_s=DIAG_S, sources=sources())
    np.savez(path, t=o["t"], f=o["f"], zp=o["zp"], rs=o["rs"], zs=o["zs"], tobs=o["tobs"], td=o["td"], diag=o["diag"],
             retained=o["retained"], retained_d=o["retained_d"], meta=json.dumps(meta))
    cache = dict(path=os.path.relpath(path, HERE), sha256=sha(path), bytes=os.path.getsize(path))
    t1 = time.time()
    res, series = analyze_replay(R, net, o, sig, dt, wall)
    res.update(cache=cache, parent_reproduces_A_cache=rep, analysis_s=time.time() - t1, launch=meta,
               bridge_checks=[s_.summary() for s_ in srcs] if nr.LEVELS[level] else None,
               peak_rss_MB_worker=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    json.dump(ck._clean(res), open(os.path.join(OUT, f"run_{name}_{level}.json"), "w"), indent=1, allow_nan=False)
    return args, res, series


def load_run(name, level):
    o = dict(np.load(os.path.join(ne.CACHE, f"network_replay_{name}_{level}.npz")))
    return o


def main_run(workers):
    os.makedirs(OUT, exist_ok=True)
    jobs = [(n, lv) for n in ("NMM1", "NMM2") for lv in nf_.A_LEVELS[n]]
    t0 = time.time(); out = {}
    with ProcessPoolExecutor(workers) as ex:
        for a, r, s in ex.map(run_one, jobs):
            out[f"{a[0]}/{a[1]}"] = (r, s)
            print(a, "done", r["wall_s"], r["parent_reproduces_A_cache"], r["identity_max_abs"], flush=True)
    res = dict(meta=dict(nf_.env(), sources=sources(), release="505a53a", wall_s=time.time() - t0,
                         command="../.venv/bin/python network_replay.py run --workers 2"), comparisons={})
    for n in ("NMM1", "NMM2"):
        lc, lf = nf_.A_LEVELS[n]
        (c, sc), (f, sf) = out[f"{n}/{lc}"], out[f"{n}/{lf}"]
        res["comparisons"][n] = compare_levels(c, f, sc, sf, load_run(n, lc), load_run(n, lf))
        print(n, json.dumps(ck._clean(res["comparisons"][n]["paired_response"])), flush=True)
    json.dump(ck._clean(res), open(os.path.join(OUT, "replay_comparison.json"), "w"), indent=1, allow_nan=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=("timing", "run")); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    main_timing() if a.mode == "timing" else main_run(a.workers)
