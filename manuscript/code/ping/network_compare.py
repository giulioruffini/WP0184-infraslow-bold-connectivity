"""Small PING networks against their projected SL approximation (specification
notes/2026-10-12_kaiti_network, fc2458b): paired sampler, independent mean calibration, setup.

Physical seconds throughout. Per node i (native state coordinates, t_s = 1 or 0.001):
  PING      dx_i = [F_n(x_i)/t_s + b_s v_i] dt + L_s dW_i,     v_i = G sum_j W_ij (a(x_j) - m_j)
  SLc       dz_i = [lam z_i + c1 |z_i|^2 z_i + (p^H b_s) v^c_i] dt + p^H L_s dW_i,
            v^c_i = G sum_j W_ij (a0 + 2 Re(d.q z_j) - m_j)                  (critical only)
  SLa       the same with v^a_i = G sum_j W_ij (a0 + 2 Re(d.q z_j) + d.U w_j - m_j), and
            dw_i = [A_s w_i + U^T Q_s b_s v^a_i] dt + U^T Q_s L_s dW_i      (augmented diagnostic)
  Jacobian  dy = J_net(x*) y dt + L dW at the solved coupled equilibrium x* (fixed point only)
Stochastic Heun; coupling recomputed at predictor and corrector stages; identical real increments
in all arms; independent Brownian motion per node. lam, p, q, d, a0, rate gradient at the current
reference equilibrium x0; c1, s11, g20 at the Hopf. Rate observations: PING r_P2 / r_E; SL first
order r0 + 2 Re(g1 z) (+ a.U w for SLa), second order + s11 |z|^2 + Re(g20 z^2); Jacobian r* + a*.y
(linearized) and r(x* + y) (original). After every step each rate and the direct input
d sigma_s dW/dt pass the 5-Hz anti-alias filter; samples every `every` steps from t = 0.
"""
import os, sys
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nodes, normal_form as nf, noise_compare as nc, sampler_nb as sn, network_fields as nfd, sl_compare as sc
import ou_pilot as op, synaptic_drive as sd

MOTIFS = {"pair": np.array([[0.0, 1.0], [1.0, 0.0]]),
          "chain": np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]]) / np.sqrt(2)}
G_NONZERO = {"NMM1": 0.3827969767812924, "NMM2": 0.08377737293996083}
CONDITIONS = ("fixed_noise", "osc_noise", "osc_nonoise")
CONDITION_ID = {c: k for k, c in enumerate(CONDITIONS)}
REGIME = {"fixed_noise": ("fixed", 0.3), "osc_noise": ("osc", 0.1), "osc_nonoise": ("osc", 0.1)}
DT_S = {"NMM1": 1e-5, "NMM2": 5e-6}
STORE_S = 1e-3
ARMS_RATE = ("PING", "SLc1", "SLc2", "SLa1", "SLa2", "Jlin", "Jnl")      # filtered channels 0-6; 7 = direct input
NCH = 8


# ------------------------------------------------------------------ setup ---------------------
def reduced_setup(name, condition):
    """Local reference point and the physical-second maps of the projected approximation."""
    regime, val = REGIME[condition]
    pt = nc.setup_point(name, regime, val)
    ts = pt["ts"]; n = pt["x_eq"].size
    spec = nfd.SPEC[name]
    b_s = np.zeros(n); b_s[spec["port"]] = spec["port_gain"] / ts
    x0 = pt["x_eq"]
    d = nc.rate_gradient(name, x0) if name == "NMM1" else np.eye(n)[4]       # transmitted-signal gradient
    a0 = float(nodes.nmm1_rate_P2(x0)) if name == "NMM1" else float(x0[4])
    q, p, U, Qs = pt["m"]["q"], pt["m"]["p"], pt["U"], pt["Qs"]
    agrad = nc.rate_gradient(name, x0)                                       # rate observation gradient
    r0 = float(nodes.nmm1_rate_P2(x0)) if name == "NMM1" else float(x0[0])
    rc = pt["rc"]
    return dict(pt=pt, name=name, condition=condition, ts=ts, n=n, ns=n - 2, x0=x0, b_s=b_s,
                d=d, a0=a0, dq=complex(d @ q), dU=d @ U, lam=complex(pt["lam"] / ts), c1=complex(pt["c1"] / ts),
                pb=complex(np.vdot(p, b_s)), q=q, p=p, U=U, Qs=Qs, A_s=pt["A_s"] / ts, Bw=U.T @ (Qs @ b_s),
                r0=r0, g1=complex(agrad @ q), aU=agrad @ U, s11=float(np.real(rc["s11"])), g20=complex(rc["g20"]),
                h11=pt["h11"], h20=pt["h20"])


def coupled_equilibrium(net, x_guess):
    """Solve the deterministic coupled equilibrium; returns x*, residual and the spectrum of J_net."""
    xs = np.array(x_guess, float).copy(); ok = False
    for _ in range(60):                                   # Newton with the analytic Jacobian
        step = np.linalg.solve(nfd.jac(net, xs), nfd.rhs(net, xs))
        xs -= step
        if np.linalg.norm(step) <= 1e-13 * max(1.0, np.linalg.norm(xs)):
            ok = True
            break
    J = nfd.jac(net, xs)
    return xs, float(np.max(np.abs(nfd.rhs(net, xs)))), np.linalg.eigvals(J), ok


def quad_reconstruct(R, z):
    """x0 + 2 Re(q z) + h11 |z|^2 + Re(h20 z^2) for an array of complex z."""
    z = np.atleast_1d(z)
    return (R["x0"][None, :] + 2 * np.real(z[:, None] * R["q"][None, :]) + np.abs(z)[:, None] ** 2 * R["h11"][None, :]
            + np.real(z[:, None] ** 2 * R["h20"][None, :]))


def initial_conditions(R, net, replica, x_star=None):
    """Oscillatory: phases U[0, 2 pi), radii U[0.8 R, 1.2 R] from [20261012, 0, N, replica, 41]; PING at the
    quadratic reconstruction, SL at z, w = 0. Fixed: x*, z = p^H (x* - x0), w = U^T Q_s (x* - x0)."""
    N, n = net["N"], R["n"]
    rng = np.random.default_rng([20261012, 0, N, replica, 41])
    phases = rng.uniform(0, 2 * np.pi, N); radii = rng.uniform(0.8, 1.2, N)
    if REGIME[R["condition"]][0] == "osc":
        Rc = float(np.sqrt(R["lam"].real / -R["c1"].real))
        z = radii * Rc * np.exp(1j * phases)
        x = quad_reconstruct(R, z)
        return dict(x=x, z=z.copy(), za=z.copy(), w=np.zeros((N, R["ns"])), phases=phases.tolist(),
                    radii_over_R=radii.tolist(), R_cycle=Rc, mismatch=None)
    X = x_star.reshape(N, n)
    dx = X - R["x0"][None, :]
    z = dx @ np.conj(R["p"])
    w = dx @ (R["Qs"].T @ R["U"])
    rec = quad_reconstruct(R, z) + w @ R["U"].T
    return dict(x=X.copy(), z=z.copy(), za=z.copy(), w=w, phases=phases.tolist(), radii_over_R=radii.tolist(),
                R_cycle=None, mismatch=float(np.max(np.abs(rec - X))))


# ------------------------------------------------------------------ kernel --------------------
@njit(cache=True)
def _sender(model, xi):
    if model == 1:
        return sn._sig(xi[0] + xi[2] + xi[4], sn._V0P2)
    return xi[4]


@njit(cache=True)
def _rate(model, xi):
    if model == 1:
        return sn._sig(xi[0] + xi[2] + xi[4], sn._V0P2)
    return xi[0]


@njit(cache=True)
def _ping_drift(model, X, par, ts, W, G, m, port, gain, out, f, a):
    N, n = X.shape
    for j in range(N):
        a[j] = _sender(model, X[j])
    for i in range(N):
        if model == 1:
            sn.rhs1(X[i], par, f)
        else:
            sn.rhs2(X[i], par, f)
        v = 0.0
        for j in range(N):
            v += W[i, j] * (a[j] - m[j])
        for k in range(n):
            out[i, k] = f[k] / ts
        out[i, port] += gain * G * v / ts


@njit(cache=True)
def _sl_drift(Z, Wst, use_w, lam, c1, pb, a0, dq, dU, W, G, m, A_s, Bw, outz, outw, src):
    N = Z.size; ns = A_s.shape[0]
    for j in range(N):
        s = a0 + 2.0 * (dq * Z[j]).real - m[j]
        if use_w:
            for k in range(ns):
                s += dU[k] * Wst[j, k]
        src[j] = s
    for i in range(N):
        v = 0.0
        for j in range(N):
            v += W[i, j] * src[j]
        v *= G
        zz = Z[i]
        outz[i] = lam * zz + c1 * (zz.real * zz.real + zz.imag * zz.imag) * zz + pb * v
        if use_w:
            for k in range(ns):
                acc = Bw[k] * v
                for l in range(ns):
                    acc += A_s[k, l] * Wst[i, l]
                outw[i, k] = acc


@njit(cache=True)
def _biquad(coef, st, u):
    y = coef[0] * u + st[0]
    st[0] = coef[1] * u - coef[3] * y + st[1]
    st[1] = coef[2] * u - coef[4] * y
    return y


@njit(cache=True)
def network_chunk(model, with_full, ping_only, X, Z, ZA, WS, Y, par, ts, dt, dW, W, G, m, port, gain, Ls,
                  lam, c1, pb, pL, a0, dq, dU, A_s, Bw, Lw, Jn, x0, pr, pim, rmap, aU, xstar, astar, rstar,
                  dcoef, coef, fst, k0, every, out_f, out_zp, out_zc, out_za, out_zj, nstored,
                  k_ret0, k_ret1, asum, lo, hi, sstar, dstar, rmin, rmax, nneg):
    """Advance all arms over dW.shape[0] steps (dW: steps x N, physical increments) from global step k0.
    Store when (step + 1) is a multiple of `every`. Over retained steps [k_ret0, k_ret1) accumulate the
    transmitted-signal sums (rows PING, SLc, SLa, Jacobian linearized source a(x*) + Da(x*) y, Jacobian
    nonlinear source a(x* + y) as an observation diagnostic) and the raw (unfiltered) extrema and negative
    counts of the seven rate observations. Returns (status, nstored): 0 ok, 1 non-finite, 2 non-positive
    MPR rate."""
    N, n = X.shape; ns = A_s.shape[0]
    f = np.empty(n); a = np.empty(N); src = np.empty(N)
    F0 = np.empty((N, n)); F1 = np.empty((N, n)); XP = np.empty((N, n))
    z0 = np.empty(N, np.complex128); z1 = np.empty(N, np.complex128); ZP = np.empty(N, np.complex128)
    w0 = np.empty((N, ns)); w1 = np.empty((N, ns)); WP = np.empty((N, ns))
    za0 = np.empty(N, np.complex128); za1 = np.empty(N, np.complex128); ZAP = np.empty(N, np.complex128)
    nN = N * n
    y0 = np.empty(nN); y1 = np.empty(nN); YP = np.empty(nN)
    comp = np.empty(NCH); last = np.empty((NCH, N))
    r_eq = rmap[0].real; g1 = rmap[1]; s11 = rmap[2].real; g20 = rmap[3]
    for jstep in range(dW.shape[0]):
        step = k0 + jstep
        # PING
        _ping_drift(model, X, par, ts, W, G, m, port, gain, F0, f, a)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + F0[i, k] * dt + Ls[k] * dW[jstep, i]
        _ping_drift(model, XP, par, ts, W, G, m, port, gain, F1, f, a)
        for i in range(N):
            for k in range(n):
                X[i, k] = X[i, k] + 0.5 * (F0[i, k] + F1[i, k]) * dt + Ls[k] * dW[jstep, i]
                if not np.isfinite(X[i, k]):
                    return 1, nstored
            if model == 2 and (X[i, 0] <= 0.0 or X[i, 2] <= 0.0):
                return 2, nstored
        if not ping_only:
            # SL critical only
            _sl_drift(Z, WS, False, lam, c1, pb, a0, dq, dU, W, G, m, A_s, Bw, z0, w0, src)
            for i in range(N):
                ZP[i] = Z[i] + z0[i] * dt + pL * dW[jstep, i]
            _sl_drift(ZP, WS, False, lam, c1, pb, a0, dq, dU, W, G, m, A_s, Bw, z1, w1, src)
            for i in range(N):
                Z[i] = Z[i] + 0.5 * (z0[i] + z1[i]) * dt + pL * dW[jstep, i]
                if not (np.isfinite(Z[i].real) and np.isfinite(Z[i].imag)):
                    return 1, nstored
            # SL augmented (z and w coupled)
            _sl_drift(ZA, WS, True, lam, c1, pb, a0, dq, dU, W, G, m, A_s, Bw, za0, w0, src)
            for i in range(N):
                ZAP[i] = ZA[i] + za0[i] * dt + pL * dW[jstep, i]
                for k in range(ns):
                    WP[i, k] = WS[i, k] + w0[i, k] * dt + Lw[k] * dW[jstep, i]
            _sl_drift(ZAP, WP, True, lam, c1, pb, a0, dq, dU, W, G, m, A_s, Bw, za1, w1, src)
            for i in range(N):
                ZA[i] = ZA[i] + 0.5 * (za0[i] + za1[i]) * dt + pL * dW[jstep, i]
                if not (np.isfinite(ZA[i].real) and np.isfinite(ZA[i].imag)):
                    return 1, nstored
                for k in range(ns):
                    WS[i, k] = WS[i, k] + 0.5 * (w0[i, k] + w1[i, k]) * dt + Lw[k] * dW[jstep, i]
                    if not np.isfinite(WS[i, k]):
                        return 1, nstored
            if with_full:
                for r in range(nN):
                    acc = 0.0
                    for c in range(nN):
                        acc += Jn[r, c] * Y[c]
                    y0[r] = acc
                for i in range(N):
                    for k in range(n):
                        YP[i * n + k] = Y[i * n + k] + y0[i * n + k] * dt + Ls[k] * dW[jstep, i]
                for r in range(nN):
                    acc = 0.0
                    for c in range(nN):
                        acc += Jn[r, c] * YP[c]
                    y1[r] = acc
                for i in range(N):
                    for k in range(n):
                        Y[i * n + k] = Y[i * n + k] + 0.5 * (y0[i * n + k] + y1[i * n + k]) * dt + Ls[k] * dW[jstep, i]
                        if not np.isfinite(Y[i * n + k]):
                            return 1, nstored
        # observations, filters, transmitted-signal sums
        retained = step >= k_ret0 and step < k_ret1
        for i in range(N):
            rp = _rate(model, X[i])
            if rp < lo[i]:
                lo[i] = rp
            if rp > hi[i]:
                hi[i] = rp
            comp[0] = rp
            comp[7] = dcoef * dW[jstep, i] / dt
            if not ping_only:
                zz = Z[i]; za = ZA[i]
                comp[1] = r_eq + 2.0 * (g1 * zz).real
                comp[2] = comp[1] + s11 * (zz.real * zz.real + zz.imag * zz.imag) + (g20 * zz * zz).real
                aw = 0.0
                for k in range(ns):
                    aw += aU[k] * WS[i, k]
                comp[3] = r_eq + 2.0 * (g1 * za).real + aw
                comp[4] = comp[3] + s11 * (za.real * za.real + za.imag * za.imag) + (g20 * za * za).real
                if with_full:
                    rl = rstar[i]
                    for k in range(n):
                        rl += astar[i, k] * Y[i * n + k]
                    comp[5] = rl
                    if model == 1:
                        comp[6] = sn._sig(xstar[i, 0] + Y[i * n] + xstar[i, 2] + Y[i * n + 2] + xstar[i, 4] + Y[i * n + 4], sn._V0P2)
                    else:
                        comp[6] = xstar[i, 0] + Y[i * n]
                else:
                    comp[5] = 0.0; comp[6] = 0.0
            else:
                for c in range(1, 7):
                    comp[c] = 0.0
            for c in range(NCH):
                last[c, i] = _biquad(coef, fst[c, i], comp[c])
            if retained:
                nc_ = 1 if ping_only else (7 if with_full else 5)
                for c in range(nc_):
                    if comp[c] < rmin[c, i]:
                        rmin[c, i] = comp[c]
                    if comp[c] > rmax[c, i]:
                        rmax[c, i] = comp[c]
                    if comp[c] < 0.0:
                        nneg[c, i] += 1
                asum[0, i] += _sender(model, X[i])
                if not ping_only:
                    asum[1, i] += a0 + 2.0 * (dq * Z[i]).real
                    s = a0 + 2.0 * (dq * ZA[i]).real
                    for k in range(ns):
                        s += dU[k] * WS[i, k]
                    asum[2, i] += s
                    if with_full:
                        s = sstar[i]
                        for k in range(n):
                            s += dstar[i, k] * Y[i * n + k]
                        asum[3, i] += s
                        if model == 1:
                            s = sn._sig(xstar[i, 0] + Y[i * n] + xstar[i, 2] + Y[i * n + 2] + xstar[i, 4] + Y[i * n + 4], sn._V0P2)
                        else:
                            s = xstar[i, 4] + Y[i * n + 4]
                        asum[4, i] += s
        if (step + 1) % every == 0:
            for i in range(N):
                for c in range(NCH):
                    out_f[c, i, nstored] = last[c, i]
                zr = 0.0; zi = 0.0
                for k in range(n):
                    dd = X[i, k] - x0[k]
                    zr += pr[k] * dd; zi -= pim[k] * dd
                out_zp[i, nstored] = zr + 1j * zi
                out_zc[i, nstored] = Z[i]; out_za[i, nstored] = ZA[i]
                if with_full:
                    zr = 0.0; zi = 0.0
                    for k in range(n):
                        dd = xstar[i, k] + Y[i * n + k] - x0[k]
                        zr += pr[k] * dd; zi -= pim[k] * dd
                    out_zj[i, nstored] = zr + 1j * zi
            nstored += 1
    return 0, nstored


# ------------------------------------------------------------------ runner --------------------
def physical_noise(R, sigma_native):
    Ls = op.noise_vector(R["name"], R["n"]) * sigma_native / np.sqrt(R["ts"])
    return Ls, complex(np.vdot(R["p"], Ls)), R["U"].T @ (R["Qs"] @ Ls)


def increment_source(name, condition, replica, N, dt_fine, suffix=73, zero=False):
    """Per-node generators [20261012, model_id, condition_id, node, replica, suffix] drawing fine increments
    of variance dt_fine; f(m, agg) returns m x N increments, each the sum of `agg` fine ones."""
    if zero:
        return lambda m, agg: np.zeros((m, N))
    gens = [np.random.default_rng([20261012, nc.MODEL_ID[name], CONDITION_ID[condition], i, replica, suffix])
            for i in range(N)]
    sq = np.sqrt(dt_fine)
    def f(m, agg):
        return np.column_stack([g.standard_normal(m * agg).reshape(m, agg).sum(1) * sq for g in gens])
    return f


def run_network(R, net, sigma_native, dt_s, burn_s, T_s, incs, agg, init, x_star=None, ping_only=False,
                blocks_s=None, chunk=500_000, store_s=STORE_S):
    """Integrate every arm on the same increments. incs(m, agg) -> m x N increments of variance dt_s.
    Samples every store_s (default STORE_S = 1 ms) from t = store_s; returns filtered channels (NCH x N x samples), raw modal
    coordinates, retained transmitted-signal means (and per-block means if blocks_s), rate extrema."""
    name, N, n = R["name"], net["N"], R["n"]
    for nm, v in (("dt_s", dt_s), ("burn_s", burn_s), ("T_s", T_s)):
        if not (np.isfinite(v) and v > 0):
            raise ValueError(f"{nm} must be finite and positive")
    if net["name"] != name:
        raise ValueError("network and reduced setup are for different models")
    if np.ptp(net["par"]) != 0 or net["par"][0] != R["pt"]["par"]:
        raise ValueError("this homogeneous checkpoint requires every node at the setup's parameter")
    if not (np.isfinite(sigma_native) and sigma_native >= 0):
        raise ValueError("sigma_native must be finite and nonnegative")
    if isinstance(agg, (bool, np.bool_)) or not isinstance(agg, (int, np.integer)) or agg < 1:
        raise ValueError("agg must be a positive integer")
    shapes = dict(x=(N, n), z=(N,), za=(N,), w=(N, R["ns"]))
    for k, shp in shapes.items():
        v = np.asarray(init[k])
        if v.size != int(np.prod(shp)) or not np.all(np.isfinite(v)):
            raise ValueError(f"initial {k} must be finite with {int(np.prod(shp))} entries")
    for b in (blocks_s or []):
        if not (np.isfinite(b) and 0 < b < T_s):
            raise ValueError("block bounds must lie strictly inside the retained window")
    if not isinstance(chunk, (int, np.integer)) or chunk <= 0:
        raise ValueError("chunk must be a positive integer")
    def steps(x):
        k = x / dt_s
        if abs(k - round(k)) > 1e-6:
            raise ValueError(f"{x} s is not a whole number of steps")
        return int(round(k))
    if not (np.isfinite(store_s) and store_s > 0):
        raise ValueError("store_s must be finite and positive")
    nburn, nret, every = steps(burn_s), steps(T_s), steps(store_s)
    if nburn % every or nret % every:
        raise ValueError("burn-in and retention must be whole storage intervals")
    nsteps = nburn + nret; nout = nsteps // every
    with_full = (REGIME[R["condition"]][0] == "fixed") and not ping_only
    if with_full and x_star is None:
        raise ValueError("fixed condition needs the coupled equilibrium x_star")
    W = np.ascontiguousarray(net["W"]); m = np.array(net["m"], float)        # private copies
    Ls, pL, Lw = physical_noise(R, sigma_native)
    M_, b_, dphys = sd.drive_constants(dict(R["pt"], par=float(net["par"][0])))
    dcoef = dphys * sigma_native * np.sqrt(R["ts"])
    X = np.array(init["x"], float).reshape(N, n).copy()
    Z = np.array(init["z"], complex).copy(); ZA = np.array(init["za"], complex).copy()
    WS = np.array(init["w"], float).reshape(N, R["ns"]).copy()
    Y = np.zeros(N * n)
    if with_full:
        Jn = nfd.jac(net, x_star); xs = x_star.reshape(N, n)
        astar = np.array([nc.rate_gradient(name, xs[i]) for i in range(N)])
        rstar = nfd.rate_observation(net, xs).astype(float)
        sstar = nfd.sender(net, xs).astype(float)
        dstar = np.array([nfd._dsender(net, xs[i]) for i in range(N)])
    else:
        Jn = np.zeros((1, 1)); xs = np.zeros((N, n)); astar = np.zeros((N, n)); rstar = np.zeros(N)
        sstar = np.zeros(N); dstar = np.zeros((N, n))
    rmap = np.array([R["r0"], R["g1"], R["s11"], R["g20"]], dtype=complex)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt_s)
    init_rate = nfd.rate_observation(net, X)
    init_vals = np.zeros((NCH, N))
    init_vals[0] = init_rate
    init_vals[1:5] = R["r0"]
    init_vals[5:7] = rstar
    fst = np.zeros((NCH, N, 2))
    for c in range(NCH - 1):
        for i in range(N):
            fst[c, i] = nc.filter_init(coef, init_vals[c, i])
    out_f = np.empty((NCH, N, nout)); out_zp = np.empty((N, nout), complex); out_zc = np.empty((N, nout), complex)
    out_za = np.empty((N, nout), complex); out_zj = np.zeros((N, nout), complex)
    asum = np.zeros((5, N)); lo = np.full(N, np.inf); hi = np.full(N, -np.inf)
    rmin = np.full((7, N), np.inf); rmax = np.full((7, N), -np.inf); nneg = np.zeros((7, N), np.int64)
    bounds = sorted({nburn + steps(b) for b in (blocks_s or [])} | {nburn + nret})
    block_means = []; prev = np.zeros((5, N)); nst = 0; k = 0
    model = nc.MODEL_ID[name]
    while k < nsteps:
        nxt = min([b for b in bounds if b > k] + [nsteps]) if k >= nburn else nburn
        mm = min(chunk, nsteps - k, nxt - k)
        dW = np.ascontiguousarray(incs(mm, agg), dtype=float)
        if dW.shape != (mm, N) or not np.all(np.isfinite(dW)):
            raise ValueError(f"increments must be finite with shape ({mm}, {N})")
        st, nst = network_chunk(model, with_full, ping_only, X, Z, ZA, WS, Y, float(net["par"][0]), R["ts"], dt_s, dW,
                                W, net["G"], m, nfd.SPEC[name]["port"], nfd.SPEC[name]["port_gain"], Ls,
                                R["lam"], R["c1"], R["pb"], pL, R["a0"], R["dq"], R["dU"], R["A_s"], R["Bw"], Lw,
                                Jn, R["x0"], np.ascontiguousarray(R["p"].real), np.ascontiguousarray(R["p"].imag),
                                rmap, R["aU"], xs, astar, rstar, dcoef, coef, fst, k, every,
                                out_f, out_zp, out_zc, out_za, out_zj, nst, nburn, nburn + nret, asum, lo, hi,
                                sstar, dstar, rmin, rmax, nneg)
        if st:
            raise FloatingPointError(f"{name}: guard failed ({st}) in chunk at step {k}")
        k += mm
        if blocks_s and k > nburn and k in bounds:
            block_means.append(((asum - prev) / (k - (bounds[bounds.index(k) - 1] if bounds.index(k) else nburn))).tolist())
            prev = asum.copy()
    if nst != nout:
        raise RuntimeError(f"stored {nst}, expected {nout}")
    t = (np.arange(nout) + 1) * store_s
    return dict(t=t, f=out_f, zp=out_zp, zc=out_zc, za=out_za, zj=out_zj if with_full else None,
                a_mean=(asum / nret), block_means=block_means, rate_min=lo, rate_max=hi,
                raw_rate_min=rmin, raw_rate_max=rmax, raw_negative_count=nneg, n_retained_steps=nret,
                retained=(t >= burn_s - 1e-12) & (t < burn_s + T_s - 1e-12), filter_coef=coef.tolist(),
                filter_init=init_vals.tolist(), dcoef=dcoef, with_full=with_full,
                final=dict(x=X.copy(), z=Z.copy(), za=ZA.copy(), w=WS.copy(), y=Y.copy()))


# ------------------------------------------------------------------ plain reference stepper ----
def reference_steps(R, net, sigma_native, dt_s, dW, init, x_star=None, trace_y=False):
    """Plain NumPy Heun for all arms on supplied increments (steps x N); returns final states. Used only
    by tests to validate the compiled kernel."""
    name, N, n = R["name"], net["N"], R["n"]
    Ls, pL, Lw = physical_noise(R, sigma_native)
    X = np.array(init["x"], float).ravel().copy(); Z = np.array(init["z"], complex).copy()
    ZA = np.array(init["za"], complex).copy(); WS = np.array(init["w"], float).copy()
    Y = np.zeros(N * n); with_full = x_star is not None
    Jn = nfd.jac(net, x_star) if with_full else None
    LsN = lambda d: np.kron(d, Ls)
    ys = []
    def sl(Zv, Wv, use_w):
        src = R["a0"] + 2 * np.real(R["dq"] * Zv) - net["m"] + (Wv @ R["dU"] if use_w else 0.0)
        v = net["G"] * (net["W"] @ src)
        dz = R["lam"] * Zv + R["c1"] * np.abs(Zv) ** 2 * Zv + R["pb"] * v
        dw = Wv @ R["A_s"].T + np.outer(v, R["Bw"])
        return dz, dw
    for d in dW:
        f0 = nfd.rhs(net, X); xp = X + f0 * dt_s + LsN(d)
        X = X + 0.5 * (f0 + nfd.rhs(net, xp)) * dt_s + LsN(d)
        a, _ = sl(Z, WS, False); zp = Z + a * dt_s + pL * d
        Z = Z + 0.5 * (a + sl(zp, WS, False)[0]) * dt_s + pL * d
        a, b = sl(ZA, WS, True); zap = ZA + a * dt_s + pL * d; wp = WS + b * dt_s + np.outer(d, Lw)
        a2, b2 = sl(zap, wp, True)
        ZA = ZA + 0.5 * (a + a2) * dt_s + pL * d; WS = WS + 0.5 * (b + b2) * dt_s + np.outer(d, Lw)
        if with_full:
            g0 = Jn @ Y; yp = Y + g0 * dt_s + LsN(d); Y = Y + 0.5 * (g0 + Jn @ yp) * dt_s + LsN(d)
            if trace_y:
                ys.append(Y.copy())
    return dict(x=X.reshape(N, n), z=Z, za=ZA, w=WS, y=Y, y_trace=np.array(ys) if trace_y else None)
