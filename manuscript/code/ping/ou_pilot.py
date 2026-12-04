"""Weak-noise single-node pilot (TN0486 plan, Part I step 1; protocol agreed with Kaiti 2026-10-09).

For each node (NMM1, NMM2) at three operating points below the Hopf with critical decay
kappa = -Re(lambda) = 0.3, 1, 3 /s (points from notes/2026-10-09_kaiti_step1/linear_reference_audit.json),
integrate dx = F(x) dt + L sigma dW with additive white noise on one physical input
(NMM1: the external input rate to P2; NMM2: the E membrane equation only, the common eta being the
bifurcation parameter), record the modal power |z|^2 with z = p^H (x - x*), and compare its normalized
autocorrelation with the stationary linear Gaussian reference (linear_reference.py, Kaiti), which for
a single mode with white forcing is exp(-2 kappa |tau|).

Noise intensity: one value per model, fixed across the three points, chosen at kappa = 0.3 /s so that
|c1| E|z|^2 / kappa = 0.01 (weak-noise numerical criterion, not an empirical calibration).

Integrator: stochastic Heun (additive noise). Time-step refinement shares the Brownian path: the coarse
run uses sums of consecutive fine increments.
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nodes, normal_form as nf, linear_reference as lr

AUDIT = os.path.join(HERE, "..", "..", "..", "notes", "2026-10-09_kaiti_step1", "linear_reference_audit.json")


# ------------------------------------------------------------------ batch right-hand sides ----
def nmm1_rhs_batch(X, p):
    u, du = X[0::2], X[1::2]
    vP2, vPV = u[0] + u[1] + u[2], u[3] + u[4]
    sP2, sPV = nodes.sigmoid(vP2, nodes.V0_P2), nodes.sigmoid(vPV, nodes.V0_PV)
    phi = np.stack([sP2, sPV, np.broadcast_to(p, sP2.shape), sP2, sPV]) * nodes.NMM1_C[:, None]
    out = np.empty_like(X)
    out[0::2] = du
    out[1::2] = (nodes.NMM1_a * nodes.NMM1_A)[:, None] * phi - 2 * nodes.NMM1_a[:, None] * du \
        - (nodes.NMM1_a ** 2)[:, None] * u
    return out


def nmm2_rhs_batch(X, eta):
    return nodes.nmm2_rhs(X, eta)          # written with elementwise operations: broadcasts over columns


BATCH = {"NMM1": nmm1_rhs_batch, "NMM2": nmm2_rhs_batch}
NOISE_PORT = {"NMM1": (5, nodes.NMM1_a[2] * nodes.NMM1_A[2] * nodes.NMM1_C[2]),   # d(du_ext)/dt per unit rate
              "NMM2": (1, 1.0 / nodes.TAU_E)}                                       # d v_E/dt per unit eta


def observables(name, X):
    """Physical observables whose extrema are tracked: NMM1 (v_P2, v_PV, r_P2, r_PV);
    NMM2 (r_E, v_E, r_I, v_I). X has states along axis 0."""
    if name == "NMM1":
        vP2, vPV = X[0] + X[2] + X[4], X[6] + X[8]
        return np.stack([vP2, vPV, nodes.sigmoid(vP2, nodes.V0_P2), nodes.sigmoid(vPV, nodes.V0_PV)])
    return X[:4]


OBS_NAMES = {"NMM1": ("v_P2_mV", "v_PV_mV", "r_P2_per_s", "r_PV_per_s"),
             "NMM2": ("r_E_per_ms", "v_E", "r_I_per_ms", "v_I")}


class Tracker:
    """Running extrema of the observables and a finiteness/positivity guard, checked every step."""
    def __init__(self, name, ncol):
        self.name = name
        self.lo = np.full((4, ncol), np.inf); self.hi = np.full((4, ncol), -np.inf)

    def update(self, X, step):
        if not np.all(np.isfinite(X)):
            raise FloatingPointError(f"{self.name}: non-finite state at step {step}")
        o = observables(self.name, X)
        self.lo = np.minimum(self.lo, o); self.hi = np.maximum(self.hi, o)
        if self.name == "NMM2" and np.any(o[[0, 2]] <= 0):
            raise FloatingPointError(f"NMM2: non-positive MPR rate at step {step}")

    def report(self):
        return {n: dict(min=self.lo[k].tolist(), max=self.hi[k].tolist())
                for k, n in enumerate(OBS_NAMES[self.name])}


def noise_vector(name, n):
    k, g = NOISE_PORT[name]
    L = np.zeros(n); L[k] = g
    return L


def operating_points(name):
    recs = [r for r in json.load(open(AUDIT))["records"] if r["node"] == name]
    return sorted(recs, key=lambda r: r["decay_per_s"])


def setup(name):
    node = getattr(nodes, name)
    pts = []
    xg = node["x0"]
    for r in operating_points(name):
        x = nf.equilibrium(node, r["parameter"], xg); xg = x
        m = nf.critical_modes(node, r["parameter"], x)
        pts.append(dict(par=r["parameter"], kappa=r["decay_per_s"], x=x, **m))
    lo = {"NMM1": (300.0, 400.0), "NMM2": (1.0, 1.2)}[name]
    par_h, x_h, *_ = nf.hopf(node, *lo)
    c1 = nf.normal_form(node, par_h, x_h)["c1"]
    L = noise_vector(name, node["n"])
    p0 = pts[0]                                         # kappa = 0.3 /s sets sigma
    S = lr.stationary_covariance(p0["J"], L[:, None])
    Ez = float(np.real(np.vdot(p0["p"], S @ p0["p"])))
    sigma = np.sqrt(0.01 * abs(p0["lam"].real) / (abs(c1) * Ez))
    return node, pts, L, sigma, c1


def sigma_physical(name, sigma_native):
    """Noise intensity in input units x sqrt(s): sigma_native times sqrt(native seconds per unit)
    (NMM1 native = s; NMM2 native = ms, so sigma_s = sigma_ms * sqrt(0.001))."""
    return sigma_native * np.sqrt(getattr(nodes, name)["to_seconds"])


def simulate(name, pt, L, sigma, dt, T, burn, store_every, seed, refine=False):
    """Heun integration from x*; returns |z|^2 sampled every store_every steps (after burn-in),
    and, if refine, the same for dt/2 driven by the same Brownian path; plus the extrema tracker.
    Every step is checked for finite states (and positive MPR rates in NMM2)."""
    rhs = BATCH[name]
    par, x0, p = pt["par"], pt["x"], pt["p"]
    rng = np.random.default_rng(seed)
    dts = [dt, dt / 2] if refine else [dt]
    X = np.repeat(x0[:, None], len(dts), axis=1)
    nsteps = int(round((burn + T) / dt)); nburn = int(round(burn / dt))
    out = [[] for _ in dts]
    Lc = L[:, None] * sigma
    sub = [Tracker(name, 1) for _ in dts]
    for k in range(nsteps):
        dWf = rng.standard_normal(2) * np.sqrt(dt / 2)          # two fine increments
        for j, h in enumerate(dts):
            if j == 0:
                incs = [dWf.sum()]
            else:
                incs = list(dWf)
            x = X[:, j:j + 1]
            for dW in incs:
                f0 = rhs(x, par)
                xp = x + f0 * h + Lc * dW
                x = x + 0.5 * (f0 + rhs(xp, par)) * h + Lc * dW
                sub[j].update(x, k)                     # every accepted (sub)step
            X[:, j:j + 1] = x
        if k >= nburn and (k - nburn) % store_every == 0:
            z = np.conj(p) @ (X - x0[:, None])
            for j in range(len(dts)):
                out[j].append(abs(z[j]) ** 2)
    tr = Tracker(name, len(dts))
    tr.lo = np.concatenate([t.lo for t in sub], axis=1); tr.hi = np.concatenate([t.hi for t in sub], axis=1)
    return [np.array(o) for o in out], tr


def band_power_variance(y, dt_s, band=(0.01, 0.1)):
    """Variance of the centered series y within the frequency band (Hz), from its periodogram."""
    y = y - y.mean()
    f = np.fft.rfftfreq(y.size, dt_s)
    P = np.abs(np.fft.rfft(y)) ** 2 / y.size ** 2
    if y.size % 2 == 0:
        P[1:-1] *= 2              # last bin is Nyquist for even length
    else:
        P[1:] *= 2                # no Nyquist bin for odd length
    sel = (f >= band[0]) & (f <= band[1])
    return float(P[sel].sum())


def autocorr(y, maxlag):
    """Sample autocorrelation: subtract the sample mean, sum lagged products by FFT, divide each lag
    by its number of pairs (n - lag), then by the zero-lag value. Not unbiased: mean subtraction and
    normalization by the estimated variance leave a finite-record bias (captured by the Gaussian
    sampling audit in notes/2026-10-09_kaiti_step1)."""
    y = y - y.mean()
    n = y.size
    f = np.fft.rfft(y, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:maxlag + 1] / np.arange(n, n - maxlag - 1, -1)
    return ac / ac[0]


if __name__ == "__main__":
    # smoke test: timing and sanity at kappa = 0.3 /s
    for name, dt in (("NMM1", 1e-4), ("NMM2", 1e-2)):
        node, pts, L, sigma, c1 = setup(name)
        lam_max = max(abs(np.linalg.eigvals(pts[0]["J"])))
        t0 = time.time()
        T_native = 2.0 / node["to_seconds"]                  # 2 s simulated
        res, _ = simulate(name, pts[0], L, sigma, dt, T_native, burn=0.0, store_every=10, seed=1, refine=True)
        el = time.time() - t0
        print(f"{name}: sigma={sigma:.4g}, dt={dt} native (dt*|lam|max={dt*lam_max:.3f}), "
              f"{el:.1f} s wall per 2 s simulated with refinement (2 resolutions)")


# ------------------------------------------------------------------ batched pilot -------------
def simulate_batch(name, pts, L, sigma, dt, T, burn, store_every, seeds):
    """All operating points x seeds in one vectorized Heun integration (native units).
    Every column uses the LONGEST burn-in in `burn` (safe for all points). Returns
    {(point, seed): |z|^2 series}, the final state and the extrema tracker."""
    rhs = BATCH[name]
    cols = [(i, s) for i in range(len(pts)) for s in seeds]
    par = np.array([pts[i]["par"] for i, _ in cols])
    X0 = np.stack([pts[i]["x"] for i, _ in cols], axis=1)
    P = np.stack([np.conj(pts[i]["p"]) for i, _ in cols], axis=0)        # rows p^H
    nburn = max(int(round(b / dt)) for b in burn)
    nsteps = nburn + int(round(T / dt))
    rngs = [np.random.default_rng([s, i]) for i, s in cols]               # one stream per column
    Lc = L[:, None] * sigma
    X = X0.copy()
    store = []
    sq = np.sqrt(dt)
    tr = Tracker(name, len(cols))
    for k in range(nsteps):
        dW = np.array([g.standard_normal() for g in rngs]) * sq
        f0 = rhs(X, par)
        Xp = X + f0 * dt + Lc * dW
        X = X + 0.5 * (f0 + rhs(Xp, par)) * dt + Lc * dW
        tr.update(X, k)
        if k >= nburn and (k - nburn) % store_every == 0:
            z = np.einsum("bn,nb->b", P, X - X0)
            store.append(np.abs(z) ** 2)
    S = np.array(store)                                                   # (time, column)
    return {cols[c]: S[:, c] for c in range(len(cols))}, X, tr


def reference(pt, L, sigma, lags):
    S = lr.stationary_covariance(pt["J"], (L * sigma)[:, None])
    return lr.projected_power_covariance(pt["J"], S, pt["p"], lags), S
