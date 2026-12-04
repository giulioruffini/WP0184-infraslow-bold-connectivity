"""Q7 analytic/linear-filter preflight (overnight_release.md 4ee5e0b, last stage; Kaiti's filtered-noise proposal
7280bc4). No nonlinear or stochastic integration. NMM1 on ENIGMA82 at the stable G_hi with the frozen network82
setup, sigma = 10 sigma0, path 401 named for the later pair (not drawn here).

Forcing. Each node's physical source is u_i = sigma * HP(xi_i), xi_i unit white noise, HP the causal 4th-order analog
Butterworth high-pass (cutoff fc = 1 Hz; 2-Hz analytic sensitivity) in state-space form
    ds_i = A_f s_i dt + B_f dW_i,   u_i = sigma (C_f s_i + D_f xi_i),   D_f = 1 (instantaneous feedthrough).
The same u_i enters the neural port exactly as the unfiltered noise did (gain Ls = noise_vector * sigma / sigma, i.e.
325 at state 5 per unit u) and the direct BOLD-drive term (gain d = 1), so neural and direct inputs share one source.
Linear arm: dy = J y dt + Lhat u dt with Lhat = kron(I, Ls / sigma). Drive observation of the linear arm
    X = (M I + G W) (a* . y) + d u           (first-order rate in the local and long-range terms, as Jlin).
Checks:
  1. analog filter: |H(i 2 pi f)|^2 against 1 / (1 + (fc / f)^8) and D_f = 1;
  2. transfer T(f) = [C (i 2 pi f I - J)^(-1) Lhat + d I] sigma H(f) of the drive and of the rate, band powers
     (0.01-0.1 Hz) with the neural/direct/cross split and the covariance identity, filtered vs unfiltered;
  3. discrete stochastic Heun transfer of the augmented system (z = [y; s], step dt) against the analog transfer at
     band frequencies, including the feedthrough timing (observation at step k uses dW_k / dt);
  4. stationary covariance of the augmented linear system (continuous Lyapunov) and of its Heun recursion (discrete
     Lyapunov): linear-rate SDs against r* (range admissibility of the linear arm);
  5. relaxation times (slowest augmented eigenvalue) and the burn-in that brings an initial transient below the
     filtered band level;
  6. measured cost of the existing compiled fixed82 kernel and of a compiled filter-state update, and a forecast
     for one compiled stochastic pair (10 and 5 us, 1100 s).

    ../.venv/bin/python q7_highpass_preflight.py <out.json>
"""
import json, os, resource, sys, time
import numpy as np
import scipy.linalg as sla, scipy.signal as ss
from numba import njit
import network82 as n82, network_compare as nk, network_fields as nfd, noise_compare as nc, synaptic_drive as sd
from network82_auto import sha

BAND = (0.01, 0.1)
NF = 40
SIGMA_FACTOR = 10.0
CUTOFFS = (1.0, 2.0)
DT = 1e-5
PATH = 401


def butter_hp(fc):
    A, B, C, D = ss.zpk2ss(*ss.butter(4, 2 * np.pi * fc, btype="high", analog=True, output="zpk"))
    return A, B.ravel(), C.ravel(), float(D.ravel()[0])


def H_of(f, filt):
    if filt is None:
        return np.ones_like(f, dtype=complex)
    A, B, C, D = filt
    return np.array([C @ np.linalg.solve(2j * np.pi * fi * np.eye(4) - A, B) + D for fi in f])


def setup():
    G = n82.couplings("NMM1")["G_hi"]
    R, net, xs, eq, _, _ = n82.build82("NMM1", G)
    N, n = 82, R["n"]
    sigma = SIGMA_FACTOR * eq["sigma_native"]
    Ls, _, _ = nk.physical_noise(R, eq["sigma_native"])
    lhat = Ls / eq["sigma_native"]                                   # port gain per unit physical source
    M, _, d = sd.drive_constants(dict(R["pt"], par=float(net["par"][0])))
    J = nfd.jac(net, xs)
    X = xs.reshape(N, n)
    astar = np.array([nc.rate_gradient("NMM1", X[i]) for i in range(N)])
    rstar = nfd.rate_observation(net, X).astype(float)
    Arate = np.zeros((N, N * n))
    for i in range(N):
        Arate[i, i * n:(i + 1) * n] = astar[i]
    Cdrive = (M * np.eye(N) + G * np.asarray(net["W"])) @ Arate
    Lhat = np.zeros((N * n, N))
    for i in range(N):
        Lhat[i * n:(i + 1) * n, i] = lhat
    return dict(G=G, R=R, net=net, xs=xs, eq=eq, N=N, n=n, sigma=sigma, lhat=lhat, M=M, d=d, J=J, Arate=Arate,
                Cdrive=Cdrive, Lhat=Lhat, rstar=rstar)


def transfer(S, f, filt):
    """Per-node band PSD (one-sided per Hz) of drive (total, neural, direct, cross) and linear rate, diagonal only
    (the 82 sources are independent unit white noises)."""
    N = S["N"]; h = H_of(f, filt); sig = S["sigma"]
    out = dict(drive=np.zeros((len(f), N)), neural=np.zeros((len(f), N)), direct=np.zeros((len(f), N)), cross=np.zeros((len(f), N)), rate=np.zeros((len(f), N)))
    I = np.eye(S["J"].shape[0])
    for k, fi in enumerate(f):
        Gy = np.linalg.solve(2j * np.pi * fi * I - S["J"], S["Lhat"])           # (Nn, N): y response per unit source
        Tn = S["Cdrive"] @ Gy * sig * h[k]; Td = S["d"] * sig * h[k] * np.eye(N); Tr = S["Arate"] @ Gy * sig * h[k]
        T = Tn + Td
        out["drive"][k] = 2 * np.sum(np.abs(T) ** 2, 1); out["neural"][k] = 2 * np.sum(np.abs(Tn) ** 2, 1)
        out["direct"][k] = 2 * np.sum(np.abs(Td) ** 2, 1); out["cross"][k] = 2 * 2 * np.sum(np.real(Tn * np.conj(Td)), 1)
        out["rate"][k] = 2 * np.sum(np.abs(Tr) ** 2, 1)
    return out


def band_int(f, P):
    return np.trapezoid(P, f, axis=0)


def augmented(S, filt):
    """z = [y (Nn); s (4N)]: dz = A z dt + B dW; observation X = Cz z + Dz dW/dt; rate = Cr z."""
    N, n = S["N"], S["n"]; Af, Bf, Cf, Df = filt; sig = S["sigma"]
    Nn = N * n
    A = np.zeros((Nn + 4 * N, Nn + 4 * N)); B = np.zeros((Nn + 4 * N, N))
    A[:Nn, :Nn] = S["J"]
    for i in range(N):
        sl = slice(Nn + 4 * i, Nn + 4 * (i + 1))
        A[sl, sl] = Af; B[sl, i] = Bf
        A[i * n:(i + 1) * n, sl] = sig * np.outer(S["lhat"], Cf)               # neural input from filter state
        B[i * n:(i + 1) * n, i] = sig * S["lhat"] * Df                         # neural input from feedthrough
    Cz = np.zeros((N, Nn + 4 * N)); Cz[:, :Nn] = S["Cdrive"]
    for i in range(N):
        Cz[i, Nn + 4 * i:Nn + 4 * (i + 1)] += S["d"] * sig * Cf
    Dz = S["d"] * sig * Df * np.eye(N)
    Cr = np.zeros((N, Nn + 4 * N)); Cr[:, :Nn] = S["Arate"]
    return A, B, Cz, Dz, Cr


def heun_matrices(A, B, dt):
    I = np.eye(A.shape[0]); Ad = A * dt
    return I + Ad + Ad @ Ad / 2, (I + Ad / 2) @ B


def discrete_drive_psd(A, B, Cz, Dz, dt, f):
    """One-sided per-Hz PSD of the step-k observation Cz z_k + Dz dW_k/dt under the Heun recursion."""
    Md, Nd = heun_matrices(A, B, dt); I = np.eye(A.shape[0]); out = []
    for fi in f:
        zf = np.exp(2j * np.pi * fi * dt)
        Gd = Cz @ np.linalg.solve(zf * I - Md, Nd) + Dz / dt
        out.append(2 * np.sum(np.abs(dt * Gd) ** 2, 1))
    return np.array(out)


def continuous_drive_psd(A, B, Cz, Dz, f):
    I = np.eye(A.shape[0]); out = []
    for fi in f:
        Gc = Cz @ np.linalg.solve(2j * np.pi * fi * I - A, B) + Dz
        out.append(2 * np.sum(np.abs(Gc) ** 2, 1))
    return np.array(out)


@njit(cache=True)
def _filter_steps(S_, A, B, dW, dt, out):
    """Heun update of 4-state filters for N nodes over dW (timing only)."""
    N = S_.shape[0]; f0 = np.empty(4); sp = np.empty(4)
    for k in range(dW.shape[0]):
        for i in range(N):
            for r in range(4):
                acc = 0.0
                for c in range(4):
                    acc += A[r, c] * S_[i, c]
                f0[r] = acc
            for r in range(4):
                sp[r] = S_[i, r] + f0[r] * dt + B[r] * dW[k, i]
            for r in range(4):
                acc = 0.0
                for c in range(4):
                    acc += A[r, c] * sp[c]
                S_[i, r] = S_[i, r] + 0.5 * (f0[r] + acc) * dt + B[r] * dW[k, i]
            out[i] = S_[i, 0]
    return 0


def timing(S, filt, nsteps=20_000):
    """Measured per-step cost of the existing compiled fixed82 kernel (both arms, unfiltered, zero increments) and of
    the compiled filter update; compile excluded by a warm-up call."""
    R, net = S["R"], S["net"]
    zero = lambda m, agg: np.zeros((m, 82))
    n82.run82(R, net, S["eq"]["sigma_native"], DT, 0.01, 0.01, zero, 1, S["xs"], chunk=2000, store_s=1e-3)   # warm-up/compile
    t0 = time.perf_counter(); n82.run82(R, net, S["eq"]["sigma_native"], DT, nsteps * DT / 2, nsteps * DT / 2, zero, 1, S["xs"], chunk=nsteps, store_s=1e-3)
    kern = (time.perf_counter() - t0) / nsteps
    Af, Bf, _, _ = filt; st = np.zeros((82, 4)); o = np.empty(82); dW = np.zeros((nsteps, 82))
    _filter_steps(st, Af, Bf, dW[:10], DT, o)
    t0 = time.perf_counter(); _filter_steps(st, Af, Bf, dW, DT, o); filt_s = (time.perf_counter() - t0) / nsteps
    return dict(kernel_s_per_step=kern, filter_s_per_step=filt_s, nsteps=nsteps)


def main(path):
    if os.path.exists(path):
        raise SystemExit("refusing to overwrite")
    t0 = time.time(); S = setup(); out = dict(setting=dict(G_hi=S["G"], sigma=S["sigma"], sigma0=S["eq"]["sigma_native"], factor=SIGMA_FACTOR,
                                                           path=PATH, dt_s=DT, max_real_eig_J=S["eq"]["max_real_eig_per_s"], M=S["M"], d=S["d"],
                                                           port_gain_per_unit_source=float(S["lhat"][5]), band=BAND))
    f = np.geomspace(BAND[0], BAND[1], NF)
    out["filters"] = {}
    for fc in CUTOFFS:
        A, B, C, D = butter_hp(fc)
        ft = np.array([0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 32.0])
        g2 = np.abs(H_of(ft, (A, B, C, D))) ** 2; ideal = 1 / (1 + (fc / ft) ** 8)
        out["filters"][f"{fc:g}Hz"] = dict(A=A.tolist(), B=B.tolist(), C=C.tolist(), D=D, poles=[[z.real, z.imag] for z in np.linalg.eigvals(A)],
                                          gain2_at=dict(zip([f"{x:g}" for x in ft], g2.tolist())), max_rel_err_vs_ideal=float(np.max(np.abs(g2 - ideal) / ideal)))
    # transfer and band powers
    base = transfer(S, f, None); bp0 = {k: band_int(f, v) for k, v in base.items()}
    out["unfiltered_band"] = {k: dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max())) for k, v in bp0.items()}
    out["unfiltered_band"]["covariance_identity_max_rel"] = float(np.max(np.abs(bp0["drive"] - bp0["neural"] - bp0["direct"] - bp0["cross"]) / bp0["drive"]))
    out["filtered"] = {}
    for fc in CUTOFFS:
        filt = butter_hp(fc); tr = transfer(S, f, filt); bp = {k: band_int(f, v) for k, v in tr.items()}
        o = {k: dict(median=float(np.median(v)), min=float(v.min()), max=float(v.max())) for k, v in bp.items()}
        o["ratio_to_unfiltered"] = {k: dict(median=float(np.median(bp[k] / bp0[k])), max=float(np.max(bp[k] / bp0[k]))) for k in ("drive", "rate", "direct")}
        o["fractions_median"] = {k: float(np.median(bp[k] / bp["drive"])) for k in ("neural", "direct", "cross")}
        o["covariance_identity_max_rel"] = float(np.max(np.abs(bp["drive"] - bp["neural"] - bp["direct"] - bp["cross"]) / bp["drive"]))
        out["filtered"][f"{fc:g}Hz"] = o
    # augmented system, discrete Heun transfer and covariances (1 Hz)
    filt = butter_hp(1.0); A, B, Cz, Dz, Cr = augmented(S, filt)
    ev = np.linalg.eigvals(A)
    fchk = np.array([0.01, 0.0316, 0.1, 1.0, 32.0])
    Pc = continuous_drive_psd(A, B, Cz, Dz, fchk); Pd = discrete_drive_psd(A, B, Cz, Dz, DT, fchk)
    Pt = np.array([transfer(S, np.array([x]), filt)["drive"][0] for x in fchk])
    out["augmented"] = dict(dim=int(A.shape[0]), max_real_eig=float(ev.real.max()), slowest_tau_s=float(-1 / ev.real.max()),
                            discrete_vs_continuous_psd_max_rel={f"{x:g}": float(np.max(np.abs(Pd[k] - Pc[k]) / Pc[k])) for k, x in enumerate(fchk)},
                            augmented_vs_block_transfer_max_rel={f"{x:g}": float(np.max(np.abs(Pc[k] - Pt[k]) / Pt[k])) for k, x in enumerate(fchk)})
    Pcov = sla.solve_continuous_lyapunov(A, -B @ B.T)
    Md, Nd = heun_matrices(A, B, DT); Pdis = sla.solve_discrete_lyapunov(Md, Nd @ Nd.T * DT)
    sd_c = np.sqrt(np.diag(Cr @ Pcov @ Cr.T)); sd_d = np.sqrt(np.diag(Cr @ Pdis @ Cr.T))
    out["linear_rate"] = dict(r_star_min=float(S["rstar"].min()), r_star_max=float(S["rstar"].max()), sd_continuous_max=float(sd_c.max()),
                              sd_heun_max=float(sd_d.max()), sd_rel_diff_max=float(np.max(np.abs(sd_d - sd_c) / sd_c)),
                              min_r_star_minus_5sd=float(np.min(S["rstar"] - 5 * sd_c)))
    tau = -1 / ev.real.max(); fil_band = out["filtered"]["1Hz"]["ratio_to_unfiltered"]["drive"]["median"]
    out["burn_in"] = dict(slowest_tau_s=float(tau), burn_for_transient_power_below_filtered_ratio_s=float(tau * 0.5 * np.log(1 / fil_band)) if fil_band > 0 else None,
                          note="initial-transient power decays as exp(-2 t / tau); proposed: draw the linear/filter initial state from the stationary covariance, and burn at least this long for the full arm")
    tm = timing(S, filt)
    steps_pair = 1100 / DT + 1100 / (DT / 2)
    out["cost"] = dict(tm, forecast_pair_integration_h=float(steps_pair * (tm["kernel_s_per_step"] + 2 * tm["filter_s_per_step"]) / 3600),
                       historical_pair_integration_s=[3310, 6499], note="kernel timed on zero increments; forecast excludes BOLD extraction and analysis")
    out["usage"] = dict(wall_s=time.time() - t0, peak_rss_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)
    out["source"] = dict(path=os.path.relpath(os.path.abspath(__file__), n82.HERE), sha256=sha(os.path.abspath(__file__)))
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("filtered", "augmented", "linear_rate", "burn_in", "cost", "usage")}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
