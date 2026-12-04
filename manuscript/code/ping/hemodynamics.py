"""Balloon-Windkessel hemodynamics for the single-node checkpoint (specification
notes/2026-10-12_kaiti_hemodynamics, released in adce113).

Equations and constants of the pinned NE neurotwin calculate_bold (references/neurotwin_bold_2026-10-08),
written out independently. Physical seconds; states (s, f, v, q), rest (0, 1, 1, 1); input u = X / mu_X
enters as chi (u - 1) with chi = 1 /s^2; y is dimensionless relative BOLD.

  nonlinear_rk4   RK4 on a piecewise-linear input, `sub` steps per input interval; stops on non-finite
                  states or non-positive f, v, q at any stage (status code, never NaN output).
  linear_exact    exact solution of the linearized state + observation for the same interpolant
                  (augmented-matrix exponential per interval).
  neurotwin_seq   compatibility: sequential in-place forward Euler of the source, with clamp counter.
"""
import numpy as np
from numba import njit
from scipy.linalg import expm

KAPPA, GAMMA, TAU, ALPHA, E0, V0, CHI = 0.65, 0.41, 0.98, 0.32, 0.4, 0.04, 1.0
K1, K2, K3 = 4.3 * 40.3 * 0.4 * 0.04, 1.43 * 25 * 0.4 * 0.04, 1.43 - 1.0
REST = np.array([0.0, 1.0, 1.0, 1.0])
CONSTANTS = dict(kappa_per_s=KAPPA, gamma_per_s2=GAMMA, tau_s=TAU, alpha=ALPHA, E0=E0, V0=V0, chi_per_s2=CHI,
                 K1=K1, K2=K2, K3=K3)
STATUS = {0: "ok", 1: "non-finite state", 2: "non-positive f, v or q"}


def linear_matrices():
    """A_H, B_H, C_H for h = (s, f-1, v-1, q-1) and y_L = C_H h."""
    eta = 1 + (1 - E0) * np.log(1 - E0) / E0                     # d[f E(f)/E0]/df at f = 1
    A = np.array([[-KAPPA, -GAMMA, 0, 0],
                  [1, 0, 0, 0],
                  [0, 1 / TAU, -1 / (ALPHA * TAU), 0],
                  [0, eta / TAU, -(1 / ALPHA - 1) / TAU, -1 / TAU]], float)
    B = np.array([CHI, 0, 0, 0], float)
    C = V0 * np.array([0, 0, K2 - K3, -(K1 + K2)], float)
    return A, B, C


def transfer(f_hz):
    A, B, C = linear_matrices()
    I = np.eye(4)
    return np.array([C @ np.linalg.solve(2j * np.pi * f * I - A, B) for f in np.atleast_1d(f_hz)])


def E(f):
    return 1 - (1 - E0) ** (1 / f)


def equilibrium(u0):
    """Constant-input equilibrium for input u0 (s = 0, f = 1 + chi (u0 - 1)/gamma)."""
    f0 = 1 + CHI * (u0 - 1) / GAMMA
    if not f0 > 0:
        raise ValueError("constant-input equilibrium has non-positive inflow")
    v0 = f0 ** ALPHA
    return np.array([0.0, f0, v0, v0 * E(f0) / E0])


def linear_equilibrium(u0):
    A, B, _ = linear_matrices()
    return -np.linalg.solve(A, B * (u0 - 1))


@njit(cache=True)
def _rhs(y, u, out):
    s, f, v, q = y[0], y[1], y[2], y[3]
    vp = v ** (1 / ALPHA)
    out[0] = CHI * (u - 1) - KAPPA * s - GAMMA * (f - 1)
    out[1] = s
    out[2] = (f - vp) / TAU
    out[3] = (f * (1 - (1 - E0) ** (1 / f)) / E0 - vp * q / v) / TAU


@njit(cache=True)
def _bold(y):
    return V0 * (K1 * (1 - y[3]) + K2 * (1 - y[3] / y[2]) + K3 * (1 - y[2]))


@njit(cache=True)
def _ok(y):
    for i in range(4):
        if not np.isfinite(y[i]):
            return 1
    if y[1] <= 0 or y[2] <= 0 or y[3] <= 0:
        return 2
    return 0


@njit(cache=True)
def _rk4(u, dt_in, sub, y0, out, ext):
    y = y0.copy(); k1 = np.empty(4); k2 = np.empty(4); k3 = np.empty(4); k4 = np.empty(4); tmp = np.empty(4)
    h = dt_in / sub
    out[0] = _bold(y)
    for j in range(4):
        ext[0, j] = y[j]; ext[1, j] = y[j]
    for i in range(u.size - 1):
        slope = (u[i + 1] - u[i]) / dt_in
        for m in range(sub):
            t0 = m * h
            ua = u[i] + slope * t0; um = ua + slope * h / 2; ub = ua + slope * h
            _rhs(y, ua, k1)
            for j in range(4):
                tmp[j] = y[j] + h / 2 * k1[j]
            st = _ok(tmp)
            if st:
                return st, i
            _rhs(tmp, um, k2)
            for j in range(4):
                tmp[j] = y[j] + h / 2 * k2[j]
            st = _ok(tmp)
            if st:
                return st, i
            _rhs(tmp, um, k3)
            for j in range(4):
                tmp[j] = y[j] + h * k3[j]
            st = _ok(tmp)
            if st:
                return st, i
            _rhs(tmp, ub, k4)
            for j in range(4):
                y[j] += h / 6 * (k1[j] + 2 * k2[j] + 2 * k3[j] + k4[j])
            st = _ok(y)
            if st:
                return st, i
        out[i + 1] = _bold(y)
        for j in range(4):
            ext[0, j] = min(ext[0, j], y[j]); ext[1, j] = max(ext[1, j], y[j])
    return 0, u.size - 1


def nonlinear_rk4(u, dt_in, sub=1, y0=None):
    """Nonlinear BOLD at every input sample time (sample 0 = initial state). Returns dict with y (None on
    failure), status, failed interval index, state extrema."""
    u = np.ascontiguousarray(u, float)
    if u.ndim != 1 or u.size < 2 or not np.all(np.isfinite(u)):
        raise ValueError("input must be a finite 1-D array of at least two samples")
    if not (np.isfinite(dt_in) and dt_in > 0) or not isinstance(sub, (int, np.integer)) or sub < 1:
        raise ValueError("dt_in must be finite and positive and sub a positive integer")
    y0 = REST.copy() if y0 is None else np.asarray(y0, float).copy()
    if y0.shape != (4,) or not np.all(np.isfinite(y0)) or min(y0[1:]) <= 0:
        raise ValueError("initial state must be finite with positive f, v, q")
    out = np.empty(u.size); ext = np.empty((2, 4))
    st, i = _rk4(u, float(dt_in), int(sub), y0, out, ext)
    return dict(y=out if st == 0 else None, status=STATUS[int(st)], failed_interval=None if st == 0 else int(i),
                state_min=ext[0].tolist(), state_max=ext[1].tolist())


def _interval_maps(h):
    A, B, _ = linear_matrices()
    G = np.zeros((6, 6)); G[:4, :4] = A; G[:4, 4] = B; G[4, 5] = 1.0
    P = expm(G * h)
    return P[:4, :4], P[:4, 4], P[:4, 5]


@njit(cache=True)
def _lin(w, Phi, Pa, Pb, C, x0, dt_in, out):
    x = x0.copy(); xn = np.empty(4)
    out[0] = C[0] * x[0] + C[1] * x[1] + C[2] * x[2] + C[3] * x[3]
    for i in range(w.size - 1):
        a = w[i]; b = (w[i + 1] - w[i]) / dt_in
        for r in range(4):
            acc = Pa[r] * a + Pb[r] * b
            for c in range(4):
                acc += Phi[r, c] * x[c]
            xn[r] = acc
        for r in range(4):
            x[r] = xn[r]
        out[i + 1] = C[0] * x[0] + C[1] * x[1] + C[2] * x[2] + C[3] * x[3]


def linear_exact(w, dt_in, x0=None):
    """Exact linear BOLD for the piecewise-linear deviation input w = u - 1 (or any component of it)."""
    w = np.ascontiguousarray(w, float)
    if w.ndim != 1 or w.size < 2 or not np.all(np.isfinite(w)):
        raise ValueError("input must be a finite 1-D array of at least two samples")
    Phi, Pa, Pb = _interval_maps(dt_in)
    _, _, C = linear_matrices()
    x0 = np.zeros(4) if x0 is None else np.asarray(x0, float)
    out = np.empty(w.size)
    _lin(w, np.ascontiguousarray(Phi), Pa.copy(), Pb.copy(), C, x0.copy(), float(dt_in), out)
    return out


@njit(cache=True)
def _seq(u, dt, out):
    vds, f, v, q = 1.0, 1.0, 1.0, 1.0; clamps = 0
    for k in range(u.size):
        vds += (u[k] - 1 - KAPPA * (vds - 1) - GAMMA * (f - 1)) * dt
        f += (vds - 1) * dt
        if f < 1e-50:
            f = 1e-50; clamps += 1
        v += (f - v ** (1 / ALPHA)) / TAU * dt
        q += (f * (1 - (1 - E0) ** (1 / f)) / E0 - v ** (1 / ALPHA) * q / v) / TAU * dt
        out[k] = V0 * (K1 * (1 - q) + K2 * (1 - q / v) + K3 * (1 - v))
    return clamps


def neurotwin_seq(u, dt):
    """Compatibility: the source's sequential update. Convention: out[k] is the state after the update
    that consumes u[k], i.e. it belongs to time t_k + dt (one sample later than u[k])."""
    u = np.ascontiguousarray(u, float)
    out = np.empty(u.size)
    clamps = _seq(u, float(dt), out)
    return out, int(clamps)
