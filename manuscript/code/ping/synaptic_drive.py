"""Single-node synaptic-drive budget (protocol notes/2026-10-10_kaiti_synaptic_drive, released in 0d991b0).

Physical seconds. X = M r + b + d sigma_s dW_s/dt_s, as the increment form dA_X = (M r + b) dt + d sigma_s dW.
The rate arms are the cached, already filtered rates of four seed-202, 2 sigma0 trajectories; no neural
integration is repeated. Only the external input is replayed: the original Brownian increments are
regenerated (nested bridges for the NMM1 oscillatory dt/8 run), converted to step averages
d sigma_native dW_native / dt_native, passed through the same 5-Hz filter at the integration cadence
(zero initial state) and stored on the cached 1-ms grid. Results in
notes/2026-10-10_klaus_synaptic_drive/budget.json.

    ../.venv/bin/python synaptic_drive.py
"""
import json, os, platform, resource, time
import numpy as np
import numba, scipy
from scipy.signal import lfilter
import nodes, noise_compare as nc, noise_ensemble as ne, noise_bridge_refine as nb, noise_bridge_dt4 as nd, noise_bridge_dt8 as n8
import ou_pilot as op
from noise_refine import sha, SOURCES

OUT = os.path.join(nc.HERE, "..", "..", "..", "notes", "2026-10-10_klaus_synaptic_drive")
SEED, MULT = 202, 2
CASES = (("NMM1", "fixed"), ("NMM1", "osc"), ("NMM2", "fixed"), ("NMM2", "osc"))
CHUNK = 4_000_000


def drive_constants(pt):
    """M (rate gain), b (tonic, per s) and d (direct gain) in the physical drive convention."""
    if pt["name"] == "NMM1":
        return float(nodes.NMM1_C[0] + nodes.NMM1_C[3]), float(pt["par"]), 1.0
    ts = pt["ts"]
    tau_e, tau_i = nodes.TAU_E * ts, nodes.TAU_I * ts                    # 0.015 s, 0.0075 s
    return float(nodes.C_LOC * (nodes.A_EE + nodes.A_IE)), float(pt["par"] * (1 / tau_e + 1 / tau_i)), 1 / tau_e


def step_average_native(d, sigma_native, dW_native, dt_native):
    return d * sigma_native * dW_native / dt_native


def step_average_physical(d, sigma_native, dW_native, dt_native, ts):
    sigma_s, dW_s, dt_s = sigma_native * np.sqrt(ts), dW_native * np.sqrt(ts), dt_native * ts
    return d * sigma_s * dW_s / dt_s


def increment_source(name, regime, dt_coarse):
    """Increments exactly as the cached neural run used them, and that run's native step."""
    stream = [20261010, nc.MODEL_ID[name], nc.REGIME_ID[regime], SEED]
    if (name, regime) == ("NMM1", "osc"):
        s_coarse, s_bridge = nb.streams(name, regime)
        src = nd.SplitIncrements(n8.level2(s_coarse, s_bridge, dt_coarse),
                                 np.random.default_rng(s_bridge + [nd.LEVEL2_TAG, n8.LEVEL3_TAG]), dt_coarse / 4)
        return src, dt_coarse / 8, dict(coarse=s_coarse, bridge=s_bridge, level2=s_bridge + [nd.LEVEL2_TAG],
                                        level3=s_bridge + [nd.LEVEL2_TAG, n8.LEVEL3_TAG])
    rng = np.random.default_rng(stream); sq = np.sqrt(dt_coarse)
    return (lambda m: rng.standard_normal(m) * sq), dt_coarse, dict(coarse=stream)


def _posint(v, name, allow_zero=False):
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < (0 if allow_zero else 1):
        raise ValueError(f"{name} must be a {'non-negative' if allow_zero else 'positive'} integer, got {v!r}")
    return int(v)


def filtered_direct(incs, dt_native, ts, d, sigma_native, nburn, nret, every, aggregate=1, chunk=CHUNK):
    """Filter the step-average direct input at the integration cadence and store it on the run's grid
    (after step s when s + 1 - nburn is a non-negative multiple of `every`). With aggregate = 2 the
    increments are summed in adjacent pairs first (shared path at twice the step)."""
    for nm, v in (("dt_native", dt_native), ("ts", ts)):
        if not np.isfinite(v) or v <= 0:
            raise ValueError(f"{nm} must be finite and positive")
    for nm, v in (("d", d), ("sigma_native", sigma_native)):
        if not np.isfinite(v):
            raise ValueError(f"{nm} must be finite")
    nburn, nret, every = _posint(nburn, "nburn"), _posint(nret, "nret"), _posint(every, "every")
    aggregate, chunk = _posint(aggregate, "aggregate"), _posint(chunk, "chunk")
    if nret % every:
        raise ValueError("retained steps are not a whole number of storage intervals")
    if nburn % aggregate or nret % aggregate or every % aggregate:
        raise ValueError("burn-in, retention and storage counts must be divisible by aggregate")
    if nburn // aggregate < 1:
        raise ValueError("burn-in must contain at least one (aggregated) step")
    dtn = dt_native * aggregate
    nb_, nr_, ev_ = nburn // aggregate, nret // aggregate, every // aggregate
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dtn * ts)
    bcoef, acoef = coef[:3], np.r_[1.0, coef[3:]]
    zi = np.zeros(2)
    total = nb_ + nr_
    out = np.empty(nr_ // ev_ + 1); k = 0; s0 = 0
    while s0 < total:
        m = min(chunk, total - s0)
        dW = np.asarray(incs(m * aggregate), dtype=float)
        if dW.shape != (m * aggregate,) or not np.all(np.isfinite(dW)):
            raise ValueError(f"increments({m * aggregate}) must return {m * aggregate} finite values")
        if aggregate > 1:
            dW = dW.reshape(m, aggregate).sum(1)
        y, zi = lfilter(bcoef, acoef, step_average_native(d, sigma_native, dW, dtn), zi=zi)
        steps = s0 + np.arange(m) + 1 - nb_
        sel = (steps >= 0) & (steps % ev_ == 0)
        n = int(sel.sum()); out[k:k + n] = y[sel]; k += n
        s0 += m
    assert k == out.size
    return out, coef


def load_cache(meta, n_expect, t_expect, here=None, fixed=True):
    """Load a cached trajectory, failing before any replay on SHA-256 or size mismatch, missing,
    wrong-shape or non-finite channels, or timestamps that differ from the replay grid."""
    path = os.path.join(here or nc.HERE, meta["path"])
    if os.path.getsize(path) != meta["bytes"]:
        raise ValueError(f"cache size mismatch: {path}")
    if sha(path) != meta["sha256"]:
        raise ValueError(f"cache SHA-256 mismatch: {path}")
    C = np.load(path)
    filt = nc.FILTERED if fixed else tuple(k for k in nc.FILTERED if k not in ("linear", "linear_nlobs"))
    need = ("t", "r", "zeta", "z") + tuple("f_" + k for k in filt)          # full-Jacobian arms below Hopf only
    out = {}
    for k in need:
        if k not in C.files:
            raise ValueError(f"cache channel missing: {k}")
        v = C[k]
        if v.shape != (n_expect,):
            raise ValueError(f"cache channel {k} has shape {v.shape}, expected ({n_expect},)")
        if not (np.all(np.isfinite(v.real)) and np.all(np.isfinite(v.imag)) if np.iscomplexobj(v) else np.all(np.isfinite(v))):
            raise ValueError(f"cache channel {k} is not finite")
        out[k] = v
    dt_max = float(np.max(np.abs(out["t"] - t_expect)))
    if dt_max > 1e-9:
        raise ValueError(f"cache timestamps differ from the replay grid by {dt_max} s")
    return out, dt_max


def mean_ok(x):
    m = float(np.mean(x))
    return m if (np.isfinite(m) and m > 0) else None


def band_cov(series):
    C, f = ne.band_cov(series, ne.STORE_S)
    return C, f


def pair_metrics(XP, XA):
    """Paired PING-versus-arm band metrics: ratio, correlation, residual e = XP - XA and its cross term."""
    C, _ = band_cov([XA, XP - XA])
    vP = nc.band_variance(XP, ne.STORE_S)
    return dict(ratio=nc.band_variance(XA, ne.STORE_S) / vP, corr=nc.band_correlation(XP, XA, ne.STORE_S),
                residual_over_PING=float(C[1, 1] / vP), residual_cross_over_PING=float(2 * C[0, 1] / vP))


def linear_reference(pt, M, d, sigma_native, f, dt_s):
    """Full-Jacobian population band variances (neural, direct, cross) on the record's band bins, with the
    implemented digital filter response at the cache's step (fixed point only)."""
    ts = pt["ts"]
    J, a = pt["J"] / ts, pt["a"] / ts
    B = op.noise_vector(pt["name"], J.shape[0]) * sigma_native / np.sqrt(ts)
    beta = d * sigma_native * np.sqrt(ts)
    I = np.eye(J.shape[0])
    T = np.array([M * a @ np.linalg.solve(2j * np.pi * x * I - J, B) for x in f])
    H2 = nc.butter2_gain2(nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt_s), f, dt_s)
    df = f[1] - f[0]
    v = dict(neural=float(2 * np.sum(H2 * np.abs(T) ** 2) * df), direct=float(2 * np.sum(H2 * beta ** 2) * df),
             cross=float(2 * np.sum(H2 * 2 * np.real(T * beta)) * df))
    v["total"] = float(2 * np.sum(H2 * np.abs(T + beta) ** 2) * df)
    return dict(variance_per_s2=v, fractions={k: v[k] / v["total"] for k in ("neural", "direct", "cross")})


def run_case(name, regime):
    pt = nc.setup_point(name, regime, ne.PAR[regime])
    ts = pt["ts"]; per_s = 1.0 / ts
    sigma_native = MULT * nc.SIGMA0[name]
    M, b, d = drive_constants(pt)
    incs, dtn, streams = increment_source(name, regime, nc.DT[name])
    tag = f"{name}_{regime}_s{MULT}_seed{SEED}"
    if (name, regime) == ("NMM1", "osc"):
        meta = json.load(open(os.path.join(nc.OUT, "bridge_dt8.json")))["runs"]["dt_eighth"]["cache"]
    else:
        meta = json.load(open(os.path.join(nc.OUT, "ensemble.json")))["runs"][tag]["cache"]
    def steps(x_s):
        k = x_s / ts / dtn
        if abs(k - round(k)) > 1e-6:
            raise ValueError(f"{x_s} s is not a whole number of steps")
        return int(round(k))
    nburn, nret, every = steps(ne.BURN_S), steps(ne.T_S), steps(ne.STORE_S)
    if nret % every:
        raise ValueError("retained duration is not a whole number of storage intervals")
    t_expect = (nburn + every * np.arange(nret // every + 1)) * dtn * ts
    C, t_check = load_cache(meta, nret // every + 1, t_expect, fixed=(regime == "fixed"))              # fails before any replay
    cache_ok = True
    t0 = time.time()
    N, coef = filtered_direct(incs, dtn, ts, d, sigma_native, nburn, nret, every)
    wall = time.time() - t0
    incs2, _, _ = increment_source(name, regime, nc.DT[name])
    N2, _ = filtered_direct(incs2, dtn, ts, d, sigma_native, nburn, nret, every, aggregate=2)
    N, N2 = N[:-1], N2[:-1]                                              # half-open record
    F = {k[2:]: C[k][:-1] for k in C if k.startswith("f_")}
    req = pt["r_eq"]
    rates = {"PING": F["PING"], "SL1": F["SL1"], "SL2": F["SL2"], "SL1+stable": F["SL1"] + F["stable"],
             "SL2+stable": F["SL2"] + F["stable"]}
    if regime == "fixed":
        rates["linear"] = req + F["linear"]; rates["linear_nlobs"] = F["linear_nlobs"]
    R = {k: M * v * per_s for k, v in rates.items()}                       # neural drive, per s
    X = {k: v + b + N for k, v in R.items()}
    X0 = M * req * per_s + b
    X0_ok = bool(np.isfinite(X0) and X0 > 0)
    means = {k: mean_ok(v) for k, v in X.items()}
    fail = "FAILED: nonpositive or nonfinite mean; not computed"
    arms = {}
    for k in R:
        Cm, fb = band_cov([R[k], N])
        vX = nc.band_variance(X[k], ne.STORE_S)
        mean = float(X[k].mean())
        arms[k] = dict(mean_drive_per_s=mean, mean_minus_X0_per_s=mean - X0, mean_positive_finite=means[k] is not None,
                       band_cov_R_N_per_s2=Cm.tolist(), V_R=float(Cm[0, 0]), V_N=float(Cm[1, 1]), cross_2cov=float(2 * Cm[0, 1]),
                       band_var_X_per_s2=vX, identity_rel=abs(Cm.sum() - vX) / vX,
                       fractions=dict(neural=float(Cm[0, 0] / vX), direct=float(Cm[1, 1] / vX), cross=float(2 * Cm[0, 1] / vX)),
                       band_var_X_over_mean=nc.band_variance(X[k] / means[k], ne.STORE_S) if means[k] is not None else fail,
                       band_var_X_over_X0=nc.band_variance(X[k] / X0, ne.STORE_S) if X0_ok else fail,
                       band_var_rate_only_per_s2=float(Cm[0, 0]))
    paired = {k: dict(full_drive=pair_metrics(X["PING"], X[k]), rate_only=pair_metrics(R["PING"], R[k]),
                      full_drive_normalized=(pair_metrics(X["PING"] / means["PING"], X[k] / means[k])
                                             if means["PING"] is not None and means[k] is not None else fail))
              for k in R if k != "PING"}
    vN, vN2 = nc.band_variance(N, ne.STORE_S), nc.band_variance(N2, ne.STORE_S)
    _, fbins = band_cov([N, N])
    H2 = nc.butter2_gain2(coef, fbins, dtn * ts)
    res = dict(model=name, regime=regime, parameter=pt["par"], seed=SEED, sigma_mult=MULT, sigma_native=sigma_native,
               sigma_s=sigma_native * np.sqrt(ts), units=dict(native_time_s=ts, rate_native_to_per_s=per_s),
               M=M, b_per_s=b, d=d, X0_per_s=X0, r_eq_per_s=req * per_s,
               cache=dict(meta, hash_verified=cache_ok), dt_native=dtn, dt_s=dtn * ts, streams=streams,
               filter=dict(type="2-pole Butterworth low-pass, bilinear with prewarping, scipy lfilter (DF2T)", cutoff_hz=nc.AA_CUTOFF_HZ,
                           dt_s=dtn * ts, coefficients=coef.tolist(), initial_state="zero",
                           digital_power_gain_band=[float(H2.min()), float(H2.max())]),
               grid=dict(nburn=nburn, nret=nret, every=every, n=int(N.size), max_abs_time_vs_cache_s=t_check),
               direct=dict(band_var_per_s2=vN, band_var_at_2dt_shared_path=vN2, shared_path_rel=nb.rel(vN2, vN),
                           population_band_var_digital=float(2 * np.sum(H2) * (fbins[1] - fbins[0]) * (d * sigma_native * np.sqrt(ts)) ** 2),
                           wall_s=wall),
               arms=arms, paired_vs_PING=paired)
    if regime == "fixed":
        res["linear_reference_digital"] = linear_reference(pt, M, d, sigma_native, fbins, dtn * ts)
    return tag, res


def main():
    os.makedirs(OUT, exist_ok=True)
    res = dict(meta=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__,
                         command="../.venv/bin/python synaptic_drive.py (from manuscript/code/ping)",
                         protocol="notes/2026-10-10_kaiti_synaptic_drive (0d991b0)",
                         sources={f: sha(os.path.join(nc.HERE, f)) for f in SOURCES + ("noise_ensemble.py", "noise_bridge_refine.py",
                                  "noise_bridge_dt4.py", "noise_bridge_dt8.py", "synaptic_drive.py")},
                         estimator="periodic Hann, sample-mean subtraction, one-sided periodogram, bins 0.01-0.1 Hz, half-open 1000-s record"),
               cases={})
    for name, regime in CASES:
        tag, r = run_case(name, regime)
        res["cases"][tag] = r
        P = r["arms"]["PING"]
        print(tag, "hash", r["cache"]["hash_verified"], "t %.1e" % r["grid"]["max_abs_time_vs_cache_s"],
              "X0 %.3f mean %.3f" % (r["X0_per_s"], P["mean_drive_per_s"]),
              "frac n/d/c %.4f/%.4f/%.4f" % tuple(P["fractions"].values()), "id %.1e" % P["identity_rel"],
              "N 2dt %.2e" % r["direct"]["shared_path_rel"],
              "ref", r.get("linear_reference_digital", {}).get("fractions"),
              "SL2+st ratio %.3f corr %.3f" % (r["paired_vs_PING"]["SL2+stable"]["full_drive"]["ratio"], r["paired_vs_PING"]["SL2+stable"]["full_drive"]["corr"]),
              "wall %.0f s" % r["direct"]["wall_s"], flush=True)
    res["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    json.dump(res, open(os.path.join(OUT, "budget.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
