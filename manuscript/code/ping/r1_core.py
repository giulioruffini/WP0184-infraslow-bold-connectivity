"""TN0486 R1 core: accelerated NMM1 network, inputs, native and linear RK4 kernels, transfers.

Release: notes/2026-10-17_kaiti_campaign_review/R1_release.md (37d2cc7) with the executable contract
R1_specification_draft.md. Klaus implements; Kaiti specifies and audits.

Conventions
  Field        dx/dt = k F(x; input), k = 1.2400212043695926, original state coordinates, ts = 1. The
               audited compiled drift network82_het._ping_drift is called with ts = 1/k, which returns
               k [F_i(x_i; p_i) + b G sum_j W_ij (r_j - m_j)] exactly (the whole field and its port times k).
  Inputs       p_i = I_mu + beta rho_i + (1 - alpha) G m k_i;  I_phys,i = I_mu + beta rho_i - alpha G m k_i;
               neural input p_i + G sum_j W_ij (r_j - m) (+ xi_i);  k_i = sum_j W_ij.
  Observation  physical rates and drive X_i = 270 r_i + p_i + xi_i + G sum_j W_ij (r_j - m), no factor k;
               5-Hz anti-alias filter at the integration cadence; samples at t_s = s * store, s = 1, 2, ...
  Steps        the state after integration step s (0-based) is at time (s + 1) dt; a window [t0, t1) holds the
               post-update states with (s + 1) dt in [t0, t1), i.e. s in [t0/dt - 1, t1/dt - 1).
  Linear       y' = J_net y + L w, w = dW/h held over all four RK4 stages (step-average input), L = k b sigma per
               region at the input port; this is RK4 with step-average forcing, not a fourth-order SDE scheme.
               The direct observation of step n is sigma dW_n/h, filtered with the post-update state y_{n+1}.
"""
import hashlib, json, os
import numpy as np
from numba import njit
import nodes, normal_form as nf, network_fields as nfd, network82 as n82, network82_overnight as ov
import network82_het as het, network_compare as nk, noise_compare as nc, sampler_nb as sn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
NOTES = os.path.join(ROOT, "notes")
RELEASE_MD = os.path.join(NOTES, "2026-10-17_kaiti_campaign_review", "R1_release.md")
RELEASE_JSON = os.path.join(NOTES, "2026-10-17_kaiti_campaign_review", "R1_release.json")
SPEC = os.path.join(NOTES, "2026-10-17_kaiti_campaign_review", "R1_specification_draft.md")
ATLAS = os.path.join(NOTES, "2026-10-17_klaus_campaign_review", "R0", "family_atlas.json")
OUT = os.path.join(NOTES, "2026-10-17_klaus_R1")
SCRATCH = os.path.join(HERE, "cache_noise_ensemble", "r1_scratch")

K = 1.2400212043695926
I_H = 354.2752733661519
MU = (-4.0, -2.0, -1.0, 1.0, 2.0, 4.0)
M_LOCAL = float(nodes.NMM1_C[0] + nodes.NMM1_C[3])          # 270
B_GAIN = float(nodes.NMM1_a[2] * nodes.NMM1_A[2] * nodes.NMM1_C[2])   # 325, port index 5
PORT = 5
STORE_R, STORE_Z = 5e-4, 1e-3
N_STATE = 10


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def steps(x, dt):
    k = int(round(x / dt))
    if abs(k * dt - x) > 1e-9 * max(1.0, abs(x)):
        raise ValueError(f"{x} is not a whole number of steps {dt}")
    return k


# ------------------------------------------------------------------ family, network, inputs -----
def ladder():
    """The six accepted roots (R0 atlas) keyed by mu."""
    meta = json.load(open(ATLAS))["meta"]
    if meta["k"] != K or meta["I_H"] != I_H:
        raise RuntimeError("R0 atlas constants differ from the release")
    return {float(m): float(v) for m, v in meta["roots"].items()}


def accelerated(node=nodes.NMM1, k=K):
    fast = dict(node)
    for key in ("rhs", "jac", "B", "C3"):
        fast[key] = (lambda fn: (lambda *a: k * fn(*a)))(node[key])
    return fast


def hopf_coefficients():
    """Hopf-frozen h11, h20, c1 (c1 accelerated) at I_H, as in R0."""
    ih, xh, _, _, _ = nf.hopf(nodes.NMM1, 353.0, 356.0)
    base = nf.normal_form(nodes.NMM1, ih, xh)
    return dict(I_H=ih, x_H=xh, h11=base["h11"], h20=base["h20"], c1=K * base["c1"])


def local_point(inp, x_guess):
    """Continued isolated equilibrium and critical modes at one input (accelerated spectrum)."""
    x = nf.equilibrium(nodes.NMM1, inp, x_guess)
    m = nf.critical_modes(accelerated(), inp, x)
    L = nodes._NMM1_LV[0]
    s0, s1, s2, _ = nodes._sig_derivs(L @ x, nodes.V0_P2)
    a = s1 * L
    b = np.zeros(N_STATE); b[PORT] = B_GAIN
    J0 = nodes.NMM1["jac"](x, inp)
    h0 = float(a @ np.linalg.solve(-J0, b))                    # k cancels
    return dict(x=x, lam=m["lam"], q=m["q"], p=m["p"], rest=m["rest"], r=float(s0), a=a, R2=float(s2), h0=h0, J0=J0)


def network():
    W, labels, prov = n82.load_sc82()
    rho = ov.receptor_map()
    rp, ci, wv = csr(W)
    return dict(W=W, labels=labels, prov=prov, k=W.sum(1), rho=rho, csr=(rp, ci, wv), N=W.shape[0],
                map_pins=ov.map_pins())


def csr(W):
    rp = np.zeros(W.shape[0] + 1, np.int64); ci = []; wv = []
    for i in range(W.shape[0]):
        nzj = np.nonzero(W[i])[0]
        ci.extend(nzj.tolist()); wv.extend(W[i, nzj].tolist()); rp[i + 1] = rp[i] + nzj.size
    return rp, np.array(ci, np.int64), np.array(wv, float)


def beta_H(I_mu, rho):
    return (I_H - I_mu) / float(np.max(rho)) if I_mu < I_H else (I_mu - I_H) / float(-np.min(rho))


def inputs(I_mu, alpha, beta_over_H, G, m_mu, net):
    if alpha not in (0, 1):
        raise ValueError("alpha must be 0 or 1")
    bet = beta_over_H * beta_H(I_mu, net["rho"]) if beta_over_H else 0.0
    p = I_mu + bet * net["rho"] + (1 - alpha) * G * m_mu * net["k"]
    I_phys = I_mu + bet * net["rho"] - alpha * G * m_mu * net["k"]
    return dict(beta=float(bet), p=p, I_phys=I_phys, I_init=I_mu + bet * net["rho"])


# ------------------------------------------------------------------ native kernel ---------------
@njit(cache=True)
def native_chunk(X, par, ts, dt, nsteps, k0, rp, ci, wv, G, m, port, gain, x0, pr, pim, coef, fst,
                 er, ez, eraw, out_r, out_zp, out_raw, wlo, whi, usum, usq, umin, umax,
                 rmin, rmax, pvmin, pvmax, nneg, nhigh, rmax_bound):
    """Accelerated native RK4 (drift = audited _ping_drift with ts = 1/k, coupling at every stage). After each step:
    raw P2/PV range counters, 5-Hz filtered P2 rate, delivered-input window accumulators; stores filtered rate every er,
    modal projection every ez, raw P2 rate every eraw steps (eraw = 0 disables). Returns (status, nr, nz, nraw)."""
    N, n = X.shape
    f = np.empty(n); a = np.empty(N)
    K1 = np.empty((N, n)); K2 = np.empty((N, n)); K3 = np.empty((N, n)); K4 = np.empty((N, n)); XP = np.empty((N, n))
    last = np.empty(N)
    h2 = 0.5 * dt; h6 = dt / 6.0
    nr = 0; nz = 0; nw = 0; nwin = wlo.size
    for jstep in range(nsteps):
        step = k0 + jstep
        het._ping_drift(X, par, ts, rp, ci, wv, G, m, port, gain, K1, f, a)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K1[i, k]
        het._ping_drift(XP, par, ts, rp, ci, wv, G, m, port, gain, K2, f, a)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K2[i, k]
        het._ping_drift(XP, par, ts, rp, ci, wv, G, m, port, gain, K3, f, a)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + dt * K3[i, k]
        het._ping_drift(XP, par, ts, rp, ci, wv, G, m, port, gain, K4, f, a)
        for i in range(N):
            for k in range(n):
                X[i, k] = X[i, k] + h6 * (K1[i, k] + 2.0 * K2[i, k] + 2.0 * K3[i, k] + K4[i, k])
                if not np.isfinite(X[i, k]):
                    return 1, nr, nz, nw
        for j in range(N):
            a[j] = nk._sender(1, X[j])
        for i in range(N):
            c0 = a[i]
            pv = sn._sig(X[i, 6] + X[i, 8], sn._V0PV)
            last[i] = nk._biquad(coef, fst[i], c0)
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
                v = 0.0
                for q in range(rp[i], rp[i + 1]):
                    v += wv[q] * (a[ci[q]] - m[ci[q]])
                u = par[i] + G * v
                for w in range(nwin):
                    if step >= wlo[w] and step < whi[w]:
                        usum[w, i] += u; usq[w, i] += u * u
                        if u < umin[w, i]:
                            umin[w, i] = u
                        if u > umax[w, i]:
                            umax[w, i] = u
        if (step + 1) % er == 0:
            for i in range(N):
                out_r[i, nr] = last[i]
            nr += 1
        if (step + 1) % ez == 0:
            for i in range(N):
                zr = 0.0; zi = 0.0
                for k in range(n):
                    dd = X[i, k] - x0[i, k]
                    zr += pr[i, k] * dd; zi -= pim[i, k] * dd
                out_zp[i, nz] = zr + 1j * zi
            nz += 1
        if eraw > 0 and (step + 1) % eraw == 0:
            for i in range(N):
                out_raw[i, nw] = a[i]
            nw += 1
    return 0, nr, nz, nw


def window_steps(windows, dt):
    lo = np.array([steps(w[0], dt) - 1 for w in windows], np.int64)
    hi = np.array([steps(w[1], dt) - 1 for w in windows], np.int64)
    return lo, hi


def run_native(x_init, par, G, m, dt, T, net_csr, modal, windows=(), store_raw=True, chunk=100_000, k=K, sink=None,
               filter_state=None):
    """Integrate T seconds from x_init (N x 10). modal = (x0, p) per node (N x 10 each) for the diagnostic projection
    p^H (x - x0). Returns arrays (in memory unless a sink is given), accumulators and the final state."""
    X = np.array(x_init, float).copy(); N = X.shape[0]
    par = np.asarray(par, float).copy(); m = np.broadcast_to(np.asarray(m, float), (N,)).copy()
    nsteps = steps(T, dt); er = steps(STORE_R, dt); ez = steps(STORE_Z, dt); eraw = 1 if store_raw else 0
    if nsteps % ez or nsteps % er:
        raise ValueError("duration must be a whole number of storage intervals")
    rp, ci, wv = net_csr
    x0 = np.asarray(modal[0], float); pc = np.asarray(modal[1], complex)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
    r_init = np.array([nk._sender(1, X[i]) for i in range(N)])
    fst = (np.array([nc.filter_init(coef, r_init[i]) for i in range(N)]) if filter_state is None
           else np.array(filter_state, float).copy())             # continuation of a segmented record
    wlo, whi = window_steps(windows, dt); nwn = len(windows)
    acc = dict(usum=np.zeros((nwn, N)), usq=np.zeros((nwn, N)), umin=np.full((nwn, N), np.inf), umax=np.full((nwn, N), -np.inf),
               rmin=np.full(N, np.inf), rmax=np.full(N, -np.inf), pvmin=np.full(N, np.inf), pvmax=np.full(N, -np.inf),
               nneg=np.zeros(N, np.int64), nhigh=np.zeros(N, np.int64))
    tot = dict(r=nsteps // er, zp=nsteps // ez, raw=nsteps if store_raw else 0)
    mem = None
    if sink is None:
        mem = dict(r=np.empty((N, tot["r"])), zp=np.empty((N, tot["zp"]), complex), raw=np.empty((N, tot["raw"])))
        def sink(kind, start, block):
            mem[kind][:, start:start + block.shape[1]] = block
    cmax = max(chunk // ez, 1) * ez
    br = np.empty((N, cmax // er)); bz = np.empty((N, cmax // ez), complex); bw = np.empty((N, cmax if store_raw else 1))
    pos = dict(r=0, zp=0, raw=0); s = 0
    while s < nsteps:
        mm = min(cmax, nsteps - s)
        st, nr, nz, nw = native_chunk(X, par, 1.0 / k, dt, mm, s, rp, ci, wv, float(G), m, PORT, B_GAIN, x0, pc.real.copy(),
                                      pc.imag.copy(), coef, fst, er, ez, eraw, br, bz, bw, wlo, whi, acc["usum"], acc["usq"],
                                      acc["umin"], acc["umax"], acc["rmin"], acc["rmax"], acc["pvmin"], acc["pvmax"],
                                      acc["nneg"], acc["nhigh"], float(nodes.R_MAX))
        if st:
            raise FloatingPointError(f"nonfinite state in chunk starting at step {s}")
        sink("r", pos["r"], br[:, :nr]); sink("zp", pos["zp"], bz[:, :nz])
        if store_raw:
            sink("raw", pos["raw"], bw[:, :nw])
        pos["r"] += nr; pos["zp"] += nz; pos["raw"] += nw; s += mm
    nwin_steps = (whi - wlo).astype(float)
    return dict(mem=mem, counts=pos, acc=acc, final=X, filter_coef=coef, filter_init=r_init, filter_final=fst,
                window_steps=nwin_steps, dt=dt, T=T, G=float(G), k=k)


def numpy_rk4_reference(x_init, par, G, m, W, dt, nsteps, k=K):
    """Independent NumPy RK4 (nodes.nmm1_rhs, dense W, coupling at every stage)."""
    X = np.array(x_init, float).copy(); N = X.shape[0]; m = np.broadcast_to(np.asarray(m, float), (N,))
    def field(Y):
        r = np.array([nodes.nmm1_rate_P2(Y[i]) for i in range(N)])
        inp = np.asarray(par, float) + G * (W @ (r - m))
        return k * np.array([nodes.nmm1_rhs(Y[i], inp[i]) for i in range(N)])
    for _ in range(nsteps):
        k1 = field(X); k2 = field(X + 0.5 * dt * k1); k3 = field(X + 0.5 * dt * k2); k4 = field(X + dt * k3)
        X = X + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return X


# ------------------------------------------------------------------ linear kernel ---------------
@njit(cache=True)
def _lin_drift(Y, Jk, A, bk, port, rp, ci, wv, G, sig, w, out, s):
    N, n = Y.shape
    for j in range(N):
        acc = 0.0
        for k in range(n):
            acc += A[j, k] * Y[j, k]
        s[j] = acc
    for i in range(N):
        for r in range(n):
            acc = 0.0
            for c in range(n):
                acc += Jk[i, r, c] * Y[i, c]
            out[i, r] = acc
        v = 0.0
        if G != 0.0:
            for q in range(rp[i], rp[i + 1]):
                v += wv[q] * s[ci[q]]
        out[i, port] += bk * (G * v + sig * w[i])


@njit(cache=True)
def linear_chunk(Yc, Yd, Jk, Jkd, A, Ad, bk, port, rp, ci, wv, G, sig, dt, dW, rstar, rstar_d, coef, fc, fd, fx, er, k0,
                 out_c, out_d, out_x):
    """Connected (Yc, Jk, A, G) and disconnected (Yd, Jkd, Ad, no coupling) linear arms with the same step-average
    input w = dW/dt at all RK4 stages. Post-update: filtered linear rates r* + a.y per arm and the shared filtered direct
    input sig*w. Stores every er steps. Returns (status, nstored)."""
    N, n = Yc.shape
    m = dW.shape[0]
    w = np.empty(N); s = np.empty(N)
    K1 = np.empty((N, n)); K2 = np.empty((N, n)); K3 = np.empty((N, n)); K4 = np.empty((N, n)); YP = np.empty((N, n))
    lc = np.empty(N); ld = np.empty(N); lx = np.empty(N)
    h2 = 0.5 * dt; h6 = dt / 6.0
    ns = 0
    for js in range(m):
        step = k0 + js
        for i in range(N):
            w[i] = dW[js, i] / dt
        for arm in range(2):
            Y = Yc if arm == 0 else Yd
            JJ = Jk if arm == 0 else Jkd
            AA = A if arm == 0 else Ad
            GG = G if arm == 0 else 0.0
            _lin_drift(Y, JJ, AA, bk, port, rp, ci, wv, GG, sig, w, K1, s)
            for i in range(N):
                for k in range(n):
                    YP[i, k] = Y[i, k] + h2 * K1[i, k]
            _lin_drift(YP, JJ, AA, bk, port, rp, ci, wv, GG, sig, w, K2, s)
            for i in range(N):
                for k in range(n):
                    YP[i, k] = Y[i, k] + h2 * K2[i, k]
            _lin_drift(YP, JJ, AA, bk, port, rp, ci, wv, GG, sig, w, K3, s)
            for i in range(N):
                for k in range(n):
                    YP[i, k] = Y[i, k] + dt * K3[i, k]
            _lin_drift(YP, JJ, AA, bk, port, rp, ci, wv, GG, sig, w, K4, s)
            for i in range(N):
                for k in range(n):
                    Y[i, k] = Y[i, k] + h6 * (K1[i, k] + 2.0 * K2[i, k] + 2.0 * K3[i, k] + K4[i, k])
                    if not np.isfinite(Y[i, k]):
                        return 1, ns
        for i in range(N):
            rc = rstar[i]; rd = rstar_d[i]
            for k in range(n):
                rc += A[i, k] * Yc[i, k]; rd += Ad[i, k] * Yd[i, k]
            lc[i] = nk._biquad(coef, fc[i], rc)
            ld[i] = nk._biquad(coef, fd[i], rd)
            lx[i] = nk._biquad(coef, fx[i], sig * w[i])
        if (step + 1) % er == 0:
            for i in range(N):
                out_c[i, ns] = lc[i]; out_d[i, ns] = ld[i]; out_x[i, ns] = lx[i]
            ns += 1
    return 0, ns


def noise_stream(key, N):
    return np.random.Generator(np.random.PCG64(int(key)))


def draw_increments(gen, nfine, N, h_fine, coarse):
    """nfine fine increments (rows) with covariance h_fine I; coarse sums consecutive pairs. Sequential draws are
    chunk invariant (one row per fine step)."""
    d = gen.standard_normal((nfine, N)) * np.sqrt(h_fine)
    if coarse:
        if nfine % 2:
            raise ValueError("coarse chunks need an even number of fine steps")
        d = d[0::2] + d[1::2]
    return d


def run_linear(lin, sig, dt, T, key, h_fine, chunk_fine=200_000, sink=None):
    """lin: dict(Jk (N,10,10) accelerated connected local blocks, Jkd disconnected blocks, A, Ad rate gradients, rstar, rstar_d,
    G, csr). dt equals h_fine (fine) or 2 h_fine (coarse). Starts at zero deviation, rate filters at r*, zero direct filter."""
    N = lin["A"].shape[0]; coarse = abs(dt - 2 * h_fine) < 1e-15
    if not coarse and abs(dt - h_fine) > 1e-15:
        raise ValueError("dt must be h_fine or 2 h_fine")
    nsteps = steps(T, dt); er = steps(STORE_R, dt)
    Yc = np.zeros((N, N_STATE)); Yd = np.zeros((N, N_STATE))
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
    fc = np.array([nc.filter_init(coef, v) for v in lin["rstar"]]); fd = np.array([nc.filter_init(coef, v) for v in lin["rstar_d"]])
    fx = np.zeros((N, 2))
    gen = noise_stream(key, N)
    tot = nsteps // er
    mem = None
    if sink is None:
        mem = dict(rc=np.empty((N, tot)), rd=np.empty((N, tot)), x=np.empty((N, tot)))
        def sink(kind, start, block):
            mem[kind][:, start:start + block.shape[1]] = block
    per = chunk_fine // (2 * er) * (2 * er) if coarse else chunk_fine // er * er
    per = max(per, 2 * er)
    rp, ci, wv = lin["csr"]
    bc = np.empty((N, per // er)); bd = np.empty((N, per // er)); bx = np.empty((N, per // er))
    s = 0; pos = 0
    while s < nsteps:
        mm = min(per, nsteps - s)
        dW = draw_increments(gen, mm * (2 if coarse else 1), N, h_fine, coarse)
        st, ns = linear_chunk(Yc, Yd, lin["Jk"], lin["Jkd"], lin["A"], lin["Ad"], K * B_GAIN, PORT, rp, ci, wv, float(lin["G"]),
                              float(sig), dt, dW, lin["rstar"], lin["rstar_d"], coef, fc, fd, fx, er, s, bc, bd, bx)
        if st:
            raise FloatingPointError(f"nonfinite linear state in chunk starting at step {s}")
        sink("rc", pos, bc[:, :ns]); sink("rd", pos, bd[:, :ns]); sink("x", pos, bx[:, :ns])
        pos += ns; s += mm
    return dict(mem=mem, n=pos, final_c=Yc, final_d=Yd, filter_coef=coef, dt=dt, T=T, key=key, coarse=coarse)


def dense_linear(lin):
    """J_net (accelerated, connected) and per-region diffusion columns (unit sigma) for the recurrence check."""
    N = lin["A"].shape[0]; n = N_STATE
    J = np.zeros((N * n, N * n))
    W = lin["W"]
    for i in range(N):
        J[i * n:(i + 1) * n, i * n:(i + 1) * n] = lin["Jk"][i]
        for j in range(N):
            if W[i, j]:
                J[i * n + PORT, j * n:(j + 1) * n] += K * B_GAIN * lin["G"] * W[i, j] * lin["A"][j]
    L = np.zeros((N * n, N))
    for i in range(N):
        L[i * n + PORT, i] = K * B_GAIN
    return J, L


def rk4_recurrence(J, L, h):
    I = np.eye(J.shape[0]); hJ = h * J; hJ2 = hJ @ hJ; hJ3 = hJ2 @ hJ
    A = I + hJ + hJ2 / 2 + hJ3 / 6 + hJ3 @ hJ / 24
    B = (I + hJ / 2 + hJ2 / 6 + hJ3 / 24) @ L
    return A, B


# ------------------------------------------------------------------ coupled equilibrium, transfers --
def coupled_net(net, G, m, p):
    return nfd.make_network("NMM1", net["W"], G, np.full(net["N"], m) if np.ndim(m) == 0 else m, p)


def coupled_equilibrium(cnet, x_guess, tol=1e-13, maxit=30):
    """Newton on the network field (k cancels at an equilibrium) with the analytic Jacobian."""
    x = np.array(x_guess, float).ravel().copy()
    for it in range(maxit):
        F = nfd.rhs(cnet, x)
        Jn = nfd.jac(cnet, x)
        dx = np.linalg.solve(Jn, -F)
        x += dx
        if np.max(np.abs(dx)) < tol * (1 + np.max(np.abs(x))):
            break
    F = nfd.rhs(cnet, x)
    return x, F, it + 1


def port_matrices(cnet, x):
    """Per-region local blocks (accelerated), rate gradients and equilibrium rates at a coupled equilibrium."""
    N = cnet["N"]; X = x.reshape(N, N_STATE)
    Jl = np.array([K * nodes.NMM1["jac"](X[i], cnet["par"][i]) for i in range(N)])
    A = np.array([nfd._dsender(cnet, X[i]) for i in range(N)])
    r = nfd.sender(cnet, X)
    return Jl, A, r


def compact_transfer(Jl, A, W, G, f_hz):
    """T_X = (I + D)(I - G W H)^{-1}, H = diag(a_i^T (i Omega - Jl_i)^{-1} k b), D = 270 H, and H itself."""
    N = A.shape[0]; Om = 2 * np.pi * f_hz
    b = np.zeros(N_STATE); b[PORT] = K * B_GAIN
    h = np.array([A[i] @ np.linalg.solve(1j * Om * np.eye(N_STATE) - Jl[i], b) for i in range(N)])
    Hm = np.diag(h); D = M_LOCAL * Hm
    T = np.linalg.solve((np.eye(N) - G * W @ Hm).T, (np.eye(N) + D).T).T
    return T, h


def full_transfer(Jl, A, W, G, f_hz):
    """T_X^full = C (i Omega - J_net)^{-1} L + D_xi with C_i = 270 a_i e_i + G sum_j W_ij a_j, L = k b per region, D_xi = I."""
    N = A.shape[0]; n = N_STATE; Om = 2 * np.pi * f_hz
    Jn = np.zeros((N * n, N * n)); L = np.zeros((N * n, N)); C = np.zeros((N, N * n))
    for i in range(N):
        Jn[i * n:(i + 1) * n, i * n:(i + 1) * n] = Jl[i]
        L[i * n + PORT, i] = K * B_GAIN
        for j in range(N):
            if W[i, j]:
                Jn[i * n + PORT, j * n:(j + 1) * n] += K * B_GAIN * G * W[i, j] * A[j]
            C[i, j * n:(j + 1) * n] += (M_LOCAL * (i == j) + G * W[i, j]) * A[j]
    return C @ np.linalg.solve(1j * Om * np.eye(N * n) - Jn, L) + np.eye(N), Jn
