"""Stationary linear Gaussian reference for the single-node PING pilot.

The real state satisfies dx = A x dt + L dW, where W is standard Brownian
motion. L is a diffusion intensity, not the standard deviation of sampled
input values. All times must use the same unit. Colored input and linear
filters can be included as additional state variables before using this API.

For z = p^H x, the centered POWER |z|^2 has lagged covariance
    |K(tau)|^2 + |P(tau)|^2,
where K(tau) = E[z(t+tau) conj(z(t))] and P(tau) = E[z(t+tau) z(t)].
P is needed for an improper complex Gaussian mode, including one driven by
a single real input. This is not the covariance of the modulus |z|, nor of
an unspecified Hilbert or band-filtered envelope.

If p^H A = lambda p^H, normalized power covariance is exp(2 Re(lambda) tau)
for white forcing, whether or not P vanishes. A general projection or an
augmented colored-input system need not have this single exponential form.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov


def _real_matrix(value, name):
    array = np.asarray(value)
    if np.iscomplexobj(array) or array.ndim != 2:
        raise ValueError(f"{name} must be a real matrix")
    array = np.asarray(array, dtype=float)
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must be finite")
    return array


def _drift(value):
    A = _real_matrix(value, "drift")
    if not A.shape[0] or A.shape[0] != A.shape[1]:
        raise ValueError("drift must be a nonempty square matrix")
    return A


def _system(drift, diffusion):
    A = _drift(drift)
    L = np.asarray(diffusion)
    if L.ndim == 1:
        L = L[:, None]
    L = _real_matrix(L, "diffusion")
    if L.shape[0] != A.shape[0]:
        raise ValueError("diffusion must have one row per state")
    return A, L


def _require_stable(A):
    if np.max(np.linalg.eigvals(A).real) >= 0:
        raise ValueError("stationary reference requires a strictly stable drift")


def stationary_covariance(drift, diffusion):
    """Solve A S + S A^T + L L^T = 0; reject marginal or unstable A.

    No eigenvalues are shifted and no covariance eigenvalues are clipped.
    The returned matrix is symmetrized to remove roundoff asymmetry.
    """
    A, L = _system(drift, diffusion)
    _require_stable(A)
    S = solve_continuous_lyapunov(A, -(L @ L.T))
    return (S + S.T) / 2


@dataclass(frozen=True)
class PowerCovariance:
    """Gaussian modal-power statistics at the requested nonnegative lags.

    mean_power is E|z|^2. covariance is centered; correlation is normalized
    by its value at zero, even if zero is absent from the requested lags.
    Zero power variance gives NaN correlation rather than a defined FC.
    """

    mean_power: float
    K: np.ndarray
    P: np.ndarray
    covariance: np.ndarray
    correlation: np.ndarray


def projected_power_covariance(drift, covariance, projection, lags):
    """Compute the Wick reference for z=p^H x, with p=projection.

    covariance must be the stationary state covariance for this drift and
    its forcing. lags is a one-dimensional array in the drift's time unit.
    Linear filtering of x belongs in the state model. Filtering |z|^2
    instead requires filtering this lagged covariance separately.
    """
    A = _drift(drift)
    _require_stable(A)
    S = _real_matrix(covariance, "covariance")
    if S.shape != A.shape or not np.allclose(S, S.T, rtol=1e-10, atol=0):
        raise ValueError("covariance must be symmetric and match the drift")
    p = np.asarray(projection, dtype=complex)
    if p.shape != (A.shape[0],) or not np.all(np.isfinite(p)):
        raise ValueError("projection must be a finite vector with one entry per state")
    tau = np.asarray(lags, dtype=float)
    if tau.ndim != 1 or not np.all(np.isfinite(tau)) or np.any(tau < 0):
        raise ValueError("lags must be a finite, nonnegative one-dimensional array")
    K = np.empty(tau.size, dtype=complex)
    P = np.empty(tau.size, dtype=complex)
    for k, lag in enumerate(tau):
        state_lag = expm(A * lag) @ S
        K[k] = np.vdot(p, state_lag @ p)
        P[k] = np.vdot(p, state_lag @ p.conj())
    K0 = np.vdot(p, S @ p)
    P0 = np.vdot(p, S @ p.conj())
    variance = float(abs(K0) ** 2 + abs(P0) ** 2)
    power_covariance = abs(K) ** 2 + abs(P) ** 2
    correlation = (power_covariance / variance if variance > 0
                   else np.full(tau.shape, np.nan))
    return PowerCovariance(float(K0.real), K, P, power_covariance, correlation)


def discrete_transition(drift, diffusion, dt):
    """Exact finite-step linear SDE transition (F, Qdt).

    x(t+dt) = F x(t) + epsilon, Cov(epsilon) = Qdt, independently each
    step. The block exponential evaluates the noise integral without
    subtracting nearly equal stationary covariances at small dt. This is
    intended for integration steps, not long burn-in intervals, since its
    auxiliary block evolves with -A^T. Stable A is not required here.
    """
    A, L = _system(drift, diffusion)
    if not np.isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    n = A.shape[0]
    block = np.zeros((2 * n, 2 * n))
    block[:n, :n] = A
    block[:n, n:] = L @ L.T
    block[n:, n:] = -A.T
    transition = expm(block * dt)
    F = transition[:n, :n]
    Qdt = transition[:n, n:] @ F.T
    return F, (Qdt + Qdt.T) / 2


def in_seconds(drift, diffusion, seconds_per_native_unit):
    """Change time units only: A_s=A_native/s, L_s=L_native/sqrt(s).

    For native milliseconds s=0.001. State coordinates, including a rate
    stored per millisecond, remain unchanged. Converting state units would
    require a separate coordinate transformation of both matrices.
    """
    A, L = _system(drift, diffusion)
    s = seconds_per_native_unit
    if not np.isfinite(s) or s <= 0:
        raise ValueError("seconds_per_native_unit must be finite and positive")
    return A / s, L / np.sqrt(s)
