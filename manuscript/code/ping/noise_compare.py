"""Noisy single node: PING against its derived SL on the same physical noise
(TN0486 plan, Part I step 1; protocol notes/2026-10-10_kaiti_noise_compare/README.md).

Native units, one real scalar Brownian motion W shared by every system in a pair:
  PING             dx   = F(x) dt + sigma L dW                       (Heun)
  SL (declared)    dz   = (lambda z + c1 |z|^2 z) dt + sigma p^H L dW (Heun)
  full Jacobian    dy   = J y dt + sigma L dW               (below Hopf only; Heun)
  stable subspace  dw   = A_s w dt + sigma B_s dW,  y_s = U w   (both regimes; Heun)
with lambda, p, q, J, U at the simulated parameter and c1, h11, h20, g1, s11, g20 at the Hopf. U is an
orthonormal basis of the range of Q_s = I - P_c, P_c = q p^H + conj(q) p^T, A_s = U^T J U,
B_s = U^T Q_s L, so roundoff cannot excite the unstable pair above the Hopf. The SL reduction is a
declared leading-order approximation (no Ito drift or state-dependent diffusion from the coordinate
change, no nonlinear interaction with forced stable modes).

Stored at times burn + k * store (k = 0, 1, ...): PING rate, zeta_P = p^H (x - x_eq), SL z, the linear
rate observation of y (below Hopf) and a^T y_s; a is the rate gradient at x_eq.
"""
import hashlib, json, os, sys, time
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nodes, normal_form as nf, sampler_nb as sn, ou_pilot as op, sl_compare as sc

OUT = os.path.join(HERE, "..", "..", "..", "notes", "2026-10-10_klaus_noise_compare")
DT = {"NMM1": 1e-5, "NMM2": 5e-3}                 # native (s, ms)
MODEL_ID = {"NMM1": 1, "NMM2": 2}
REGIME_ID = {"fixed": 0, "osc": 1}
SIGMA0 = {"NMM1": 0.0286458157512, "NMM2": 0.0315199713012}    # native


# ------------------------------------------------------------------ setup ---------------------
def rate_gradient(name, x):
    if name == "NMM1":
        lv = nodes._NMM1_LV[0]
        return nodes._sig_derivs(lv @ x, nodes.V0_P2)[1] * lv
    a = np.zeros(8); a[0] = 1.0
    return a


def setup_point(name, regime, value_per_s):
    """regime 'fixed': Re(lambda) = -value; 'osc': Re(lambda) = +value (1/s)."""
    if name not in DT:
        raise ValueError(f"unknown model {name!r}")
    if regime not in REGIME_ID:
        raise ValueError(f"unknown regime {regime!r}")
    node = getattr(nodes, name)
    ts = node["to_seconds"]
    par_h, x_h, *_ = nf.hopf(node, *sc.HOPF_BRACKET[name])
    nfh = nf.normal_form(node, par_h, x_h)
    rc = nf.rate_coefficients(node, x_h, nfh)[sc.RATE[name]]
    target = (-1 if regime == "fixed" else 1) * value_per_s * ts
    lo, hi = (sc.HOPF_BRACKET[name][0], par_h) if regime == "fixed" else (par_h, sc.UPPER[name])
    state = {"x": x_h}
    from scipy.optimize import brentq
    def f(par):
        x = nf.equilibrium(node, par, state["x"]); state["x"] = x
        return nf.critical_pair(node["jac"](x, par))[0].real - target
    par = brentq(f, lo, hi, xtol=1e-13)
    x_eq = nf.equilibrium(node, par, x_h)
    m = nf.critical_modes(node, par, x_eq)
    if not m["rest"] < 0:
        raise RuntimeError("remaining spectrum not stable")
    q, p = m["q"], m["p"]
    Pc = (np.outer(q, np.conj(p)) + np.outer(np.conj(q), p)).real
    Qs = np.eye(x_eq.size) - Pc
    U, sv, _ = np.linalg.svd(Qs)
    U = U[:, :x_eq.size - 2]
    J = m["J"]
    A_s = U.T @ J @ U
    if not (sv[:x_eq.size - 2].min() > 0.5 and sv[x_eq.size - 2:].max() < 1e-8):
        raise RuntimeError("stable-subspace basis does not have rank n - 2")
    if not np.max(np.linalg.eigvals(A_s).real) < 0:
        raise RuntimeError("stable-subspace dynamics not stable")
    return dict(name=name, regime=regime, node=node, ts=ts, par=par, x_eq=x_eq, m=m, J=J, c1=nfh["c1"],
                h11=nfh["h11"], h20=nfh["h20"], rc=rc, r_eq=float(sc.rate_of(node, x_eq)[0]),
                a=rate_gradient(name, x_eq), Pc=Pc, Qs=Qs, U=U, A_s=A_s,
                lam=m["lam"], R=float(np.sqrt(max(m["lam"].real, 0.0) / -nfh["c1"].real)),
                checks=dict(equilibrium_residual=float(np.max(np.abs(node["rhs"](x_eq, par)))),
                            lambda_per_s=[float(m["lam"].real / ts), float(m["lam"].imag / ts)],
                            rest_max_real_per_s=float(m["rest"] / ts),
                            projector_idempotence=float(np.max(np.abs(Pc @ Pc - Pc))),
                            projector_commutation=float(np.max(np.abs(Pc @ J - J @ Pc))),
                            stable_basis_singular_values=sv.tolist(),
                            stable_subspace_max_real_per_s=float(np.max(np.linalg.eigvals(A_s).real) / ts)))


def initial_states(pt):
    """Below Hopf: equilibria. Above Hopf: z0 = R, PING at the quadratic reconstruction H(z0)."""
    if pt["regime"] == "fixed":
        return pt["x_eq"].copy(), 0.0 + 0.0j
    z0 = complex(pt["R"])
    return H(pt, np.array([z0]))[0], z0


def H(pt, z):
    """Quadratic state map x = x_eq + 2 Re(q z) + h11 |z|^2 + Re(h20 z^2) (continued q, Hopf h11, h20)."""
    q = pt["m"]["q"]
    return (pt["x_eq"][None, :] + 2 * np.real(z[:, None] * q[None, :])
            + np.abs(z)[:, None] ** 2 * pt["h11"][None, :] + np.real(z[:, None] ** 2 * pt["h20"][None, :]))


# ------------------------------------------------------------------ anti-alias filter ---------
AA_CUTOFF_HZ = 5.0
FILTERED = ("PING", "SL1", "SL2", "stable", "linear", "linear_nlobs")


def butter2_lowpass(fc_hz, dt_s):
    """Two-pole Butterworth low-pass, bilinear transform with prewarping at the integration step
    (physical time). Returns (b0, b1, b2, a1, a2) for y = b0 x + s1, s1' = b1 x - a1 y + s2,
    s2' = b2 x - a2 y (direct form II transposed)."""
    K = np.tan(np.pi * fc_hz * dt_s)
    q = np.sqrt(2.0)
    norm = 1.0 / (1.0 + q * K + K * K)
    b0 = K * K * norm
    return np.array([b0, 2 * b0, b0, 2 * (K * K - 1) * norm, (1 - q * K + K * K) * norm])


def butter2_response(coef, f_hz, dt_s):
    """Complex response H(exp(i 2 pi f dt)) of the digital filter."""
    b0, b1, b2, a1, a2 = coef
    e = np.exp(-2j * np.pi * np.asarray(f_hz) * dt_s)
    return (b0 + b1 * e + b2 * e ** 2) / (1 + a1 * e + a2 * e ** 2)


def butter2_gain2(coef, f_hz, dt_s):
    """|H(exp(i 2 pi f dt))|^2 of the digital filter."""
    return np.abs(butter2_response(coef, f_hz, dt_s)) ** 2


def filter_init(coef, u0):
    """Steady-state DF2T states for a constant input u0 (output u0)."""
    b0, b1, b2, a1, a2 = coef
    return np.array([u0 * (1 - b0), u0 * (b2 - a2)])


# ------------------------------------------------------------------ kernel --------------------
@njit(cache=True)
def _slf(z, lam, c1):
    return lam * z + c1 * (z.real * z.real + z.imag * z.imag) * z


@njit(cache=True)
def _biquad(coef, st, u):
    y = coef[0] * u + st[0]
    st[0] = coef[1] * u - coef[3] * y + st[1]
    st[1] = coef[2] * u - coef[4] * y
    return y


@njit(cache=True)
def paired_chunk(model, with_full, x, z, y, w, par, Lc, dt, dW, x_eq, pr, pim, lam, c1, b,
                 J, A_s, Bc, a, aU, rmap, coef, fst, k0, nburn, every,
                 out_r, out_zeta, out_z, out_f, nstored, lo, hi):
    """Advance PING x, SL z (1-element complex array), full-Jacobian y (if with_full) and stable w over
    len(dW) steps from global step k0. After every step the six rate components (PING, SL1, SL2,
    stable, linear, linear_nlobs) pass through the anti-alias biquad (states fst[6, 2]). Sample when
    (step + 1 - nburn) is a non-negative multiple of `every` (time burn + k*store).
    rmap = (r_eq, g1, s11, g20) as complex. Returns (status, nstored): 0 ok, 1 non-finite,
    2 non-positive MPR rate."""
    n = x.size; ns = w.size
    f0 = np.empty(n); f1 = np.empty(n); xp = np.empty(n)
    g0 = np.empty(n); g1v = np.empty(n); yp = np.empty(n)
    v0 = np.empty(ns); v1 = np.empty(ns); wp = np.empty(ns)
    comp = np.empty(6)
    r_eq = rmap[0].real; g1 = rmap[1]; s11 = rmap[2].real; g20 = rmap[3]
    for j in range(dW.size):
        dw = dW[j]
        if model == 1:
            sn.rhs1(x, par, f0)
        else:
            sn.rhs2(x, par, f0)
        for i in range(n):
            xp[i] = x[i] + f0[i] * dt + Lc[i] * dw
        if model == 1:
            sn.rhs1(xp, par, f1)
        else:
            sn.rhs2(xp, par, f1)
        for i in range(n):
            x[i] = x[i] + 0.5 * (f0[i] + f1[i]) * dt + Lc[i] * dw
            if not np.isfinite(x[i]):
                return 1, nstored
        if model == 2 and (x[0] <= 0.0 or x[2] <= 0.0):
            return 2, nstored
        h0 = _slf(z[0], lam, c1)
        zp = z[0] + h0 * dt + b * dw
        z[0] = z[0] + 0.5 * (h0 + _slf(zp, lam, c1)) * dt + b * dw
        if not (np.isfinite(z[0].real) and np.isfinite(z[0].imag)):
            return 1, nstored
        if with_full:
            for i in range(n):
                s = 0.0
                for k in range(n):
                    s += J[i, k] * y[k]
                g0[i] = s
            for i in range(n):
                yp[i] = y[i] + g0[i] * dt + Lc[i] * dw
            for i in range(n):
                s = 0.0
                for k in range(n):
                    s += J[i, k] * yp[k]
                g1v[i] = s
            for i in range(n):
                y[i] = y[i] + 0.5 * (g0[i] + g1v[i]) * dt + Lc[i] * dw
                if not np.isfinite(y[i]):
                    return 1, nstored
        for i in range(ns):
            s = 0.0
            for k in range(ns):
                s += A_s[i, k] * w[k]
            v0[i] = s
        for i in range(ns):
            wp[i] = w[i] + v0[i] * dt + Bc[i] * dw
        for i in range(ns):
            s = 0.0
            for k in range(ns):
                s += A_s[i, k] * wp[k]
            v1[i] = s
        for i in range(ns):
            w[i] = w[i] + 0.5 * (v0[i] + v1[i]) * dt + Bc[i] * dw
            if not np.isfinite(w[i]):
                return 1, nstored
        # instantaneous rate components
        if model == 1:
            rnow = sn._sig(x[0] + x[2] + x[4], sn._V0P2)
        else:
            rnow = x[0]
        zz = z[0]
        r1 = r_eq + 2.0 * (g1 * zz).real
        r2 = r1 + s11 * (zz.real * zz.real + zz.imag * zz.imag) + (g20 * zz * zz).real
        rs = 0.0
        for i in range(ns):
            rs += aU[i] * w[i]
        ry = 0.0
        if with_full:
            for i in range(n):
                ry += a[i] * y[i]
        if model == 1:
            rynl = sn._sig(x_eq[0] + y[0] + x_eq[2] + y[2] + x_eq[4] + y[4], sn._V0P2)
        else:
            rynl = x_eq[0] + y[0]
        comp[0] = rnow; comp[1] = r1; comp[2] = r2; comp[3] = rs; comp[4] = ry; comp[5] = rynl
        for c in range(6):
            comp[c] = _biquad(coef, fst[c], comp[c])
        if rnow < lo[0]:
            lo[0] = rnow
        if rnow > hi[0]:
            hi[0] = rnow
        s1 = k0 + j + 1 - nburn
        if s1 >= 0 and s1 % every == 0:
            out_r[nstored] = rnow
            zr = 0.0; zi = 0.0
            for i in range(n):
                d = x[i] - x_eq[i]
                zr += pr[i] * d
                zi -= pim[i] * d
            out_zeta[nstored] = zr + 1j * zi
            out_z[nstored] = z[0]
            for c in range(6):
                out_f[c, nstored] = comp[c]
            nstored += 1
    return 0, nstored


def run_pair(pt, sigma, dt, burn_s, T_s, store_s, increments=None, rng=None, x0=None, z0=None,
             chunk=1_000_000):
    """Integrate one pair. Exactly one of `increments(m)` (returns m finite increments of variance dt)
    or `rng` must be given. Time grids must be commensurate (no silent rounding).
    Returns raw PING rate, zeta_P and z, and the anti-alias-filtered rate components (FILTERED)."""
    ts = pt["ts"]
    for nm, v in (("dt", dt), ("burn_s", burn_s), ("T_s", T_s), ("store_s", store_s), ("sigma", sigma)):
        if not np.isfinite(v) or v < 0 or (nm in ("dt", "store_s") and v <= 0):
            raise ValueError(f"{nm} must be finite and positive")
    if not isinstance(chunk, (int, np.integer)) or chunk <= 0:
        raise ValueError("chunk must be a positive integer")
    def steps(x_s):
        k = x_s / ts / dt
        if abs(k - round(k)) > 1e-6:
            raise ValueError(f"{x_s} s is not a whole number of steps of {dt} native")
        return int(round(k))
    nburn, nret, every = steps(burn_s), steps(T_s), steps(store_s)
    if nburn < 1:
        raise ValueError("burn-in must be at least one integration step (sample 0 is taken at time burn)")
    if nret % every:
        raise ValueError("retained duration is not a whole number of storage intervals")
    if (increments is None) == (rng is None):
        raise ValueError("give exactly one of increments or rng")
    if increments is None:
        sq = np.sqrt(dt)
        increments = lambda mm: rng.standard_normal(mm) * sq
    nsteps = nburn + nret
    nout = nret // every + 1
    x_def, z_def = initial_states(pt)
    x = (x_def if x0 is None else np.asarray(x0, float)).copy()
    z = np.array([z_def if z0 is None else complex(z0)])
    if x.shape != pt["x_eq"].shape or not np.all(np.isfinite(x)):
        raise ValueError("x0 must be a finite state vector")
    if not (np.isfinite(z[0].real) and np.isfinite(z[0].imag)):
        raise ValueError("z0 must be finite")
    x_init, z_init = x.copy(), complex(z[0])
    n = x.size
    L = op.noise_vector(pt["name"], n)
    p = pt["m"]["p"]
    b = complex(np.vdot(p, L * sigma))
    with_full = pt["regime"] == "fixed"
    y = np.zeros(n); w = np.zeros(n - 2)
    out_r = np.empty(nout); out_zeta = np.empty(nout, complex); out_z = np.empty(nout, complex)
    out_f = np.empty((6, nout))
    lo = np.full(1, np.inf); hi = np.full(1, -np.inf)
    Bc = pt["U"].T @ (pt["Qs"] @ (L * sigma))
    aU = pt["U"].T @ pt["a"]
    rc = pt["rc"]
    rmap = np.array([pt["r_eq"], rc["g1"], rc["s11"], rc["g20"]], dtype=complex)
    coef = butter2_lowpass(AA_CUTOFF_HZ, dt * ts)
    init_vals = (pt["r_eq"], pt["r_eq"], pt["r_eq"], 0.0, 0.0, pt["r_eq"])
    fst = np.array([filter_init(coef, u) for u in init_vals])
    nst, k = 0, 0
    while k < nsteps:
        mm = min(chunk, nsteps - k)
        dW = np.ascontiguousarray(increments(mm), dtype=float)
        if dW.shape != (mm,) or not np.all(np.isfinite(dW)):
            raise ValueError(f"increments({mm}) must return {mm} finite values")
        st, nst = paired_chunk(MODEL_ID[pt["name"]], with_full, x, z, y, w, float(pt["par"]), L * sigma, float(dt),
                               dW, pt["x_eq"], np.ascontiguousarray(p.real), np.ascontiguousarray(p.imag),
                               complex(pt["lam"]), complex(pt["c1"]), b, pt["J"], pt["A_s"], Bc, pt["a"], aU,
                               rmap, coef, fst, k, nburn, every, out_r, out_zeta, out_z, out_f, nst, lo, hi)
        if st:
            raise FloatingPointError(f"{pt['name']}: guard failed ({st}) in chunk at step {k}")
        k += mm
    if nst != nout:
        raise RuntimeError(f"stored {nst}, expected {nout}")
    filt = {name: out_f[c] for c, name in enumerate(FILTERED)}
    if not with_full:
        filt.pop("linear"); filt.pop("linear_nlobs")
    return dict(t=burn_s + np.arange(nout) * store_s, r=out_r, zeta=out_zeta, z=out_z, filtered=filt,
                rate_min=float(lo[0]), rate_max=float(hi[0]), x_init=x_init.tolist(),
                z_init=[z_init.real, z_init.imag],
                filter=dict(type="2-pole Butterworth low-pass, bilinear with prewarping", cutoff_hz=AA_CUTOFF_HZ,
                            dt_s=dt * ts, coefficients=coef.tolist(),
                            initial_inputs=dict(zip(FILTERED, init_vals))))


# ------------------------------------------------------------------ observations --------------
def sl_rates(pt, z):
    rc = pt["rc"]
    r1 = pt["r_eq"] + 2 * (rc["g1"] * z).real
    r2 = r1 + rc["s11"] * np.abs(z) ** 2 + (rc["g20"] * z ** 2).real
    return r1, r2


def zeta_S(pt, z):
    return (H(pt, z) - pt["x_eq"][None, :]) @ np.conj(pt["m"]["p"])


def band_variance(y, dt_s, band=(0.01, 0.1), window="hann"):
    """One-sided periodogram density of the mean-subtracted series with a periodic Hann (or boxcar)
    window, summed over bins centered in the band times the bin spacing (window power normalized)."""
    y = np.asarray(y, float) - np.mean(y)
    n = y.size
    wnd = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)) if window == "hann" else np.ones(n)
    Y = np.fft.rfft(y * wnd)
    f = np.fft.rfftfreq(n, dt_s)
    S = 2 * np.abs(Y) ** 2 * dt_s / np.sum(wnd ** 2)
    S[0] /= 2
    if n % 2 == 0:
        S[-1] /= 2
    sel = band_bins(f, band)
    return float(S[sel].sum() * (f[1] - f[0]))


def band_bins(f, band=(0.01, 0.1)):
    """Bins whose centers lie in the closed band, with a 1e-6-bin tolerance against rounding in f."""
    tol = 1e-6 * (f[1] - f[0])
    return (f >= band[0] - tol) & (f <= band[1] + tol)


def band_correlation(y1, y2, dt_s, band=(0.01, 0.1)):
    """Integrated real cross periodogram over the band (Hann) / sqrt of the two band variances."""
    n = y1.size
    wnd = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    Y1 = np.fft.rfft((y1 - y1.mean()) * wnd); Y2 = np.fft.rfft((y2 - y2.mean()) * wnd)
    f = np.fft.rfftfreq(n, dt_s)
    sel = band_bins(f, band)
    c = np.real(Y1[sel] * np.conj(Y2[sel])).sum()
    return float(c / np.sqrt((np.abs(Y1[sel]) ** 2).sum() * (np.abs(Y2[sel]) ** 2).sum()))


def transfer_split(pt, f_hz, aa_dt_s=None):
    """Rate transfer functions (native time) for full J, critical part, and stable-basis part. With
    aa_dt_s, each includes the anti-alias filter as designed for integration step aa_dt_s (seconds),
    so analytic references carry the same observation gain as the simulated series."""
    ts = pt["ts"]; J = pt["J"]; L = op.noise_vector(pt["name"], J.shape[0]); I = np.eye(J.shape[0])
    U, A_s = pt["U"], pt["A_s"]; Is = np.eye(A_s.shape[0])
    full, crit, stab = [], [], []
    for f in f_hz:
        s = 2j * np.pi * f * ts
        full.append(pt["a"] @ np.linalg.solve(s * I - J, L))
        crit.append(pt["a"] @ np.linalg.solve(s * I - J, pt["Pc"] @ L))
        stab.append((pt["a"] @ U) @ np.linalg.solve(s * Is - A_s, U.T @ (pt["Qs"] @ L)))
    full, crit, stab = np.array(full), np.array(crit), np.array(stab)
    if aa_dt_s is not None:
        h = butter2_response(butter2_lowpass(AA_CUTOFF_HZ, aa_dt_s), f_hz, aa_dt_s)
        full, crit, stab = full * h, crit * h, stab * h
    return full, crit, stab
