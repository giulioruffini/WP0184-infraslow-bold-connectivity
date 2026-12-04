"""Frozen noisy single-node ensemble (protocol notes/2026-10-10_kaiti_noise_compare, released in
cdd4380): NMM1 and NMM2, fixed (Re lambda = -0.3 /s) and oscillatory (+0.1 /s), sigma0 and 2 sigma0,
seeds 201-203; 100 s burn-in, 1000 s retained, physical dt of noise_refine, anti-alias filter before
storage, 1 ms storage. Each stream default_rng([20261010, model_id, regime_id, seed]) is reused across
the two noise intensities. 24 paired PING-SL trajectories, no other settings.

Trajectories are cached locally (cache_noise_ensemble/, ignored by Git; SHA-256 recorded);
summaries go to notes/2026-10-10_klaus_noise_compare/ensemble.json.

    ../.venv/bin/python noise_ensemble.py [--workers 6]
"""
import argparse, hashlib, json, os, platform, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import numba, scipy
import noise_compare as nc
from noise_refine import acf, sha, SOURCES

CACHE = os.path.join(nc.HERE, "cache_noise_ensemble")
BURN_S, T_S, STORE_S, BLOCK_S, ACF_S = 100.0, 1000.0, 1e-3, 250.0, 25.0
PAR = {"fixed": 0.3, "osc": 0.1}
SEEDS = (201, 202, 203)
SIGMA_MULT = (1, 2)
MU_PASS_PER_S = {"NMM1": 3.0, "NMM2": 0.3}          # largest passing deterministic point (sl_compare)
QUANTILES = (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99, 1.0)


def band_cov(Ys, dt_s, band=(0.01, 0.1)):
    """Integrated real Hann cross periodogram over the band, normalized as nc.band_variance: entry ij is
    the band covariance of series i and j (mean-subtracted, half-open record)."""
    n = Ys[0].size
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    f = np.fft.rfftfreq(n, dt_s); sel = nc.band_bins(f)
    F = np.array([np.fft.rfft((y - y.mean()) * w)[sel] for y in Ys])
    return 2 * np.real(F @ F.conj().T) * dt_s / np.sum(w ** 2) * (f[1] - f[0]), f[sel]


def one(name, regime, mult, seed, save=True):
    pt = nc.setup_point(name, regime, PAR[regime])
    ts, dt = pt["ts"], nc.DT[name]
    sigma = mult * nc.SIGMA0[name]
    stream = [20261010, nc.MODEL_ID[name], nc.REGIME_ID[regime], seed]
    t0 = time.time()
    o = nc.run_pair(pt, sigma, dt, BURN_S, T_S, STORE_S, rng=np.random.default_rng(stream))
    wall = time.time() - t0
    tag = f"{name}_{regime}_s{mult}_seed{seed}"
    cache = None
    if save:
        os.makedirs(CACHE, exist_ok=True)
        path = os.path.join(CACHE, tag + ".npz")
        np.savez(path, t=o["t"], r=o["r"], zeta=o["zeta"], z=o["z"], **{"f_" + k: v for k, v in o["filtered"].items()})
        cache = dict(path=os.path.relpath(path, nc.HERE), sha256=sha(path), bytes=os.path.getsize(path))
    # half-open retained interval [burn, burn + T)
    F = {k: v[:-1] for k, v in o["filtered"].items()}
    r_raw, zeta, z = o["r"][:-1], o["zeta"][:-1], o["z"][:-1]
    per_s, req = 1.0 / ts, pt["r_eq"]
    zS = nc.zeta_S(pt, z)
    series = {"PING": F["PING"], "SL1": F["SL1"], "SL2": F["SL2"], "SL1+stable": F["SL1"] + F["stable"],
              "SL2+stable": F["SL2"] + F["stable"]}
    if regime == "fixed":
        series["linear"] = req + F["linear"]; series["linear_nlobs"] = F["linear_nlobs"]
    S = {k: v * per_s for k, v in series.items()}                       # rates in 1/s
    bv = {k: nc.band_variance(v, STORE_S) for k, v in S.items()}
    bv_box = {k: nc.band_variance(v, STORE_S, window="box") for k, v in S.items()}
    shift = {k: float((v.mean() - req) * per_s) for k, v in series.items()}
    # reconstruction accounting: u1 = SL1 - r_eq, u2 = SL2 - SL1 (s11 and g20 terms), us = stable
    u1, u2, us = (F["SL1"] - req) * per_s, (F["SL2"] - F["SL1"]) * per_s, F["stable"] * per_s
    e = S["PING"] - (u1 + u2 + us)                                        # residual PING - (SL2 + stable), up to r_eq
    C, fb = band_cov([u1, u2, us, e], STORE_S)
    usum_var = nc.band_variance(u1 + u2 + us, STORE_S)
    acct = dict(components=["u1_linear", "u2_quadratic", "u_stable", "residual"], band_cov_per_s2=C.tolist(),
                var_sum_components_direct=usum_var, var_sum_components_from_matrix=float(C[:3, :3].sum()),
                sum_check_rel=abs(usum_var - C[:3, :3].sum()) / usum_var,
                residual_var=float(C[3, 3]), residual_cross_2cov=float(2 * C[3, :3].sum()),
                PING_var=bv["PING"], PING_var_check_rel=abs(C.sum() - bv["PING"]) / bv["PING"])
    corr = {k: nc.band_correlation(S["PING"], v, STORE_S) for k, v in S.items() if k != "PING"}
    P = {"zeta_P": np.abs(zeta) ** 2, "zeta_S": np.abs(zS) ** 2, "z": np.abs(z) ** 2}
    maxlag = int(round(ACF_S / STORE_S)); stride = int(round(0.1 / STORE_S))
    A = {k: acf(v, maxlag) for k, v in P.items()}
    nb = int(round(T_S / BLOCK_S)); L = r_raw.size // nb
    blocks = dict(
        mean_rate_shift_per_s={k: [float((v[i * L:(i + 1) * L].mean() - req) * per_s) for i in range(nb)] for k, v in series.items()},
        band_var_hann_per_s2={k: [nc.band_variance(v[i * L:(i + 1) * L], STORE_S) for i in range(nb)] for k, v in S.items()},
        modal_power_mean={k: [float(v[i * L:(i + 1) * L].mean()) for i in range(nb)] for k, v in P.items()})
    Rp = float(np.sqrt(MU_PASS_PER_S[name] * ts / -pt["c1"].real))
    rad = {"z": np.abs(z), "zeta_P": np.abs(zeta)}
    r1, r2 = nc.sl_rates(pt, z)
    return tag, dict(
        model=name, regime=regime, sigma_mult=mult, seed=seed, stream=stream, sigma_native=sigma,
        parameter=pt["par"], checks=pt["checks"], dt_native=dt, wall_s=wall,
        x_init=o["x_init"], z_init=o["z_init"], filter=o["filter"], cache=cache,
        grid=dict(n=int(r_raw.size), store_s=STORE_S, duration_s=r_raw.size * STORE_S, band_bins_hz=fb.tolist(),
                  block_s=BLOCK_S),
        r_eq_per_s=req * per_s, mean_rate_shift_per_s=shift,
        mean_shift_minus_PING_per_s={k: v - shift["PING"] for k, v in shift.items() if k != "PING"},
        band_var_hann_per_s2=bv, band_var_box_per_s2=bv_box,
        band_var_ratio_to_PING={k: v / bv["PING"] for k, v in bv.items() if k != "PING"},
        band_corr_with_PING=corr, accounting=acct,
        modal_power_mean={k: float(v.mean()) for k, v in P.items()},
        modal_power_var={k: float(v.var()) for k, v in P.items()},
        modal_acf_0_25s_every_0p1s={k: v[::stride].tolist() for k, v in A.items()},
        modal_acf_max_abs_diff={"zeta_P_vs_zeta_S": float(np.max(np.abs(A["zeta_P"] - A["zeta_S"]))),
                                "zeta_P_vs_z": float(np.max(np.abs(A["zeta_P"] - A["z"])))},
        blocks=blocks,
        radius=dict(R_pass_native=Rp, mu_pass_per_s=MU_PASS_PER_S[name], R_cycle_native=pt["R"],
                    quantiles={k: dict(zip([str(q) for q in QUANTILES], np.quantile(v, QUANTILES).tolist())) for k, v in rad.items()},
                    fraction_above_R_pass={k: float(np.mean(v > Rp)) for k, v in rad.items()}),
        rate_extrema_per_s=[o["rate_min"] * per_s, o["rate_max"] * per_s],
        negative_reconstructed_rate_fraction={"SL1": float(np.mean(r1 < 0)), "SL2": float(np.mean(r2 < 0))},
        peak_rss_MB_worker=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)


def spread(vals):
    a = np.asarray(vals, float)
    return dict(values=a.tolist(), mean=float(a.mean()), sd=float(a.std(ddof=1)), min=float(a.min()), max=float(a.max()))


def summarize(runs):
    out = {}
    for name in ("NMM1", "NMM2"):
        for regime in PAR:
            for mult in SIGMA_MULT:
                rs = [runs[f"{name}_{regime}_s{mult}_seed{s}"] for s in SEEDS]
                g = {}
                for key in ("band_var_hann_per_s2", "band_var_ratio_to_PING", "band_corr_with_PING",
                            "mean_rate_shift_per_s", "mean_shift_minus_PING_per_s", "modal_power_mean", "modal_power_var",
                            "modal_acf_max_abs_diff"):
                    g[key] = {k: spread([r[key][k] for r in rs]) for k in rs[0][key]}
                g["residual_var_over_PING"] = spread([r["accounting"]["residual_var"] / r["accounting"]["PING_var"] for r in rs])
                g["residual_cross_over_PING"] = spread([r["accounting"]["residual_cross_2cov"] / r["accounting"]["PING_var"] for r in rs])
                g["fraction_above_R_pass"] = {k: spread([r["radius"]["fraction_above_R_pass"][k] for r in rs]) for k in ("z", "zeta_P")}
                out[f"{name}_{regime}_s{mult}"] = g
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--no-cache", action="store_true"); a = ap.parse_args()
    jobs = [(n, r, m, s) for n in ("NMM1", "NMM2") for r in PAR for m in SIGMA_MULT for s in SEEDS]
    t0 = time.time(); runs = {}
    with ProcessPoolExecutor(a.workers) as ex:
        for tag, res in ex.map(_one, [(j, not a.no_cache) for j in jobs]):
            runs[tag] = res
            print(tag, "PING %.3e SL2+st %.3e corr %.3f resid %.3f wall %.0f s" % (
                res["band_var_hann_per_s2"]["PING"], res["band_var_hann_per_s2"]["SL2+stable"],
                res["band_corr_with_PING"]["SL2+stable"], res["accounting"]["residual_var"] / res["accounting"]["PING_var"],
                res["wall_s"]), flush=True)
    res = dict(meta=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                         numba=numba.__version__, platform=platform.platform(), protocol="notes/2026-10-10_kaiti_noise_compare (cdd4380)",
                         command="../.venv/bin/python noise_ensemble.py (from manuscript/code/ping)",
                         sources={f: sha(os.path.join(nc.HERE, f)) for f in SOURCES + ("noise_ensemble.py",)},
                         settings=dict(burn_s=BURN_S, T_s=T_S, store_s=STORE_S, block_s=BLOCK_S, par_per_s=PAR, seeds=SEEDS,
                                       sigma_mult=SIGMA_MULT, sigma0_native=nc.SIGMA0, dt_native=nc.DT,
                                       aa_cutoff_hz=nc.AA_CUTOFF_HZ, mu_pass_per_s=MU_PASS_PER_S),
                         cache_dir=os.path.relpath(CACHE, nc.HERE) + " (local, ignored by Git)",
                         total_wall_s=time.time() - t0),
               summary=summarize(runs), runs=runs)
    json.dump(res, open(os.path.join(nc.OUT, "ensemble.json"), "w"), indent=1)


def _one(arg):
    j, save = arg
    return one(*j, save=save)


if __name__ == "__main__":
    main()
