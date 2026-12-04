"""Compiled (numba) stochastic Heun sampler for the single-node pilot, equivalent to the canonical
Python implementation in ou_pilot.py. Validated on identical supplied Brownian increments by
tests/test_sampler_nb.py; dt, noise port, observables and guards are unchanged.

Per trajectory: dx = F(x) dt + L sigma dW (native time units), Heun predictor-corrector, states
checked finite (and MPR rates positive for NMM2) after every accepted step, running extrema of the
four observables of ou_pilot.observables, and |z|^2 (z = p^H (x - x*)) stored every `store_every`
steps after `nburn` steps. Increments are supplied in chunks so a run never holds all of them.
"""
import numpy as np
from numba import njit

import nodes

# NMM1 constants
_C1, _A1, _a1 = nodes.NMM1_C.copy(), nodes.NMM1_A.copy(), nodes.NMM1_a.copy()
_RMAX, _RS, _V0P2, _V0PV = nodes.R_MAX, nodes.R_SLOPE, nodes.V0_P2, nodes.V0_PV
# NMM2 constants
_TE, _TA, _TI, _TG = nodes.TAU_E, nodes.TAU_A, nodes.TAU_I, nodes.TAU_G
_AEE, _AEI, _AIE, _AII = nodes.A_EE, nodes.A_EI, nodes.A_IE, nodes.A_II
_CL, _DEL = nodes.C_LOC, nodes.DELTA


@njit(cache=True)
def _sig(v, v0):
    return _RMAX / (1.0 + np.exp(_RS * (v0 - v)))


@njit(cache=True)
def rhs1(x, p, out):
    vP2 = x[0] + x[2] + x[4]
    vPV = x[6] + x[8]
    sP2 = _sig(vP2, _V0P2)
    sPV = _sig(vPV, _V0PV)
    pre = (sP2, sPV, p, sP2, sPV)
    for s in range(5):
        out[2 * s] = x[2 * s + 1]
        out[2 * s + 1] = _a1[s] * _A1[s] * _C1[s] * pre[s] - 2.0 * _a1[s] * x[2 * s + 1] - _a1[s] ** 2 * x[2 * s]


@njit(cache=True)
def rhs2(x, eta, out):
    pi = np.pi
    out[0] = (_DEL / (pi * _TE) + 2 * x[0] * x[1]) / _TE
    out[1] = (eta - (pi * _TE * x[0]) ** 2 + x[1] ** 2) / _TE + _CL * (_AEE * x[4] - _AEI * x[6])
    out[2] = (_DEL / (pi * _TI) + 2 * x[2] * x[3]) / _TI
    out[3] = (eta - (pi * _TI * x[2]) ** 2 + x[3] ** 2) / _TI + _CL * (_AIE * x[4] - _AII * x[6])
    out[4] = x[5] / _TA
    out[5] = (x[0] - 2 * x[5] - x[4]) / _TA
    out[6] = x[7] / _TG
    out[7] = (x[2] - 2 * x[7] - x[6]) / _TG


@njit(cache=True)
def _obs(model, x, o):
    if model == 1:
        vP2 = x[0] + x[2] + x[4]
        vPV = x[6] + x[8]
        o[0] = vP2; o[1] = vPV; o[2] = _sig(vP2, _V0P2); o[3] = _sig(vPV, _V0PV)
    else:
        o[0] = x[0]; o[1] = x[1]; o[2] = x[2]; o[3] = x[3]


@njit(cache=True)
def run_chunk(model, x, par, Lc, dt, dW, x0, pr, pi_, k0, nburn, store_every, power, nstored, lo, hi):
    """Advance trajectory x in place over len(dW) steps starting at global step k0.
    pr, pi_: real and imaginary parts of p (z = sum conj(p) (x - x0)). Returns (status, nstored):
    status 0 ok, 1 non-finite state, 2 non-positive MPR rate."""
    n = x.size
    f0 = np.empty(n); f1 = np.empty(n); xp = np.empty(n); o = np.empty(4)
    for j in range(dW.size):
        if model == 1:
            rhs1(x, par, f0)
        else:
            rhs2(x, par, f0)
        for i in range(n):
            xp[i] = x[i] + f0[i] * dt + Lc[i] * dW[j]
        if model == 1:
            rhs1(xp, par, f1)
        else:
            rhs2(xp, par, f1)
        for i in range(n):
            x[i] = x[i] + 0.5 * (f0[i] + f1[i]) * dt + Lc[i] * dW[j]
        for i in range(n):
            if not np.isfinite(x[i]):
                return 1, nstored
        _obs(model, x, o)
        if model == 2 and (o[0] <= 0.0 or o[2] <= 0.0):
            return 2, nstored
        for m in range(4):
            if o[m] < lo[m]:
                lo[m] = o[m]
            if o[m] > hi[m]:
                hi[m] = o[m]
        k = k0 + j
        if k >= nburn and (k - nburn) % store_every == 0:
            zr = 0.0; zi = 0.0
            for i in range(n):
                d = x[i] - x0[i]
                zr += pr[i] * d
                zi -= pi_[i] * d
            power[nstored] = zr * zr + zi * zi
            nstored += 1
    return 0, nstored


def run(model, x0, par, p, L, sigma, dt, nsteps, nburn, store_every, increments, chunk=1_000_000):
    """Full trajectory. `increments(m)` must return exactly m finite Brownian increments
    (variance dt each). Returns (power series, lo, hi). Inputs are validated; nothing is coerced."""
    if model not in ("NMM1", "NMM2"):
        raise ValueError(f"unknown model {model!r}")
    n = 10 if model == "NMM1" else 8
    mid = 1 if model == "NMM1" else 2
    x0 = np.asarray(x0, float); L = np.asarray(L, float); p = np.asarray(p, complex)
    for name_, v in (("x0", x0), ("L", L), ("p", p)):
        if v.shape != (n,) or not np.all(np.isfinite(v)):
            raise ValueError(f"{name_} must be a finite vector of length {n}")
    for name_, v in (("par", par), ("sigma", sigma), ("dt", dt)):
        if not np.isfinite(v):
            raise ValueError(f"{name_} must be finite")
    if not dt > 0:
        raise ValueError("dt must be positive")
    for name_, v in (("nsteps", nsteps), ("nburn", nburn), ("store_every", store_every), ("chunk", chunk)):
        if not isinstance(v, (int, np.integer)):
            raise TypeError(f"{name_} must be an integer")
    if not (store_every > 0 and chunk > 0 and 0 <= nburn <= nsteps):
        raise ValueError("need store_every > 0, chunk > 0 and 0 <= nburn <= nsteps")
    x = x0.copy()
    Lc = L * float(sigma)
    nout = (nsteps - nburn + store_every - 1) // store_every
    power = np.empty(nout)
    lo = np.full(4, np.inf); hi = np.full(4, -np.inf)
    pr, pim = np.ascontiguousarray(p.real), np.ascontiguousarray(p.imag)
    nstored, k = 0, 0
    while k < nsteps:
        m = min(chunk, nsteps - k)
        dW = np.ascontiguousarray(increments(m), dtype=float)
        if dW.shape != (m,) or not np.all(np.isfinite(dW)):
            raise ValueError(f"increments({m}) must return {m} finite values, got shape {dW.shape}")
        status, nstored = run_chunk(mid, x, float(par), Lc, float(dt), dW, x0, pr, pim,
                                    k, nburn, store_every, power, nstored, lo, hi)
        if status == 1:
            raise FloatingPointError(f"{model}: non-finite state in chunk at step {k}")
        if status == 2:
            raise FloatingPointError(f"{model}: non-positive MPR rate in chunk at step {k}")
        k += m
    if nstored != nout:
        raise RuntimeError(f"stored {nstored} samples, expected {nout}")
    return power, lo, hi
