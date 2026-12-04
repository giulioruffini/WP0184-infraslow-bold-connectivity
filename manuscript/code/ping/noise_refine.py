"""Bounded timestep refinement for the noisy single-node comparison (protocol
notes/2026-10-10_kaiti_noise_compare): 2 sigma0, seed 201, all four model/regime pairs, 100 s burn-in
then 100 s retained, Heun at dt and dt/2 on the same Brownian path (coarse increments = sums of
adjacent fine ones), samples every 0.5 ms (1 ms series = every other sample). Also a zero-noise
Heun cycle frequency check against the RK4 reference of sl_compare at mu = 0.1 /s.

    ../.venv/bin/python noise_refine.py
"""
import hashlib, json, os, platform, resource, sys, time
import numpy as np
import numba, scipy
import noise_compare as nc, sl_compare as sc

OUT = nc.OUT
SOURCES = ("nodes.py", "normal_form.py", "sampler_nb.py", "ou_pilot.py", "sl_compare.py", "noise_compare.py", "noise_refine.py")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def acf(y, maxlag):
    y = y - y.mean(); n = y.size
    f = np.fft.rfft(y, 2 * n)
    ac = np.fft.irfft(f * np.conj(f))[:maxlag + 1] / np.arange(n, n - maxlag - 1, -1)
    return ac / ac[0]


def half_open(o):
    """Drop the final endpoint: FFT statistics use the half-open retained interval [burn, burn + T)."""
    return dict(o, t=o["t"][:-1], r=o["r"][:-1], zeta=o["zeta"][:-1], z=o["z"][:-1],
                filtered={k: v[:-1] for k, v in o["filtered"].items()})


def metrics(pt, o, store_s):
    o = half_open(o)
    F = o["filtered"]                                    # anti-alias filtered at integration cadence
    zS = nc.zeta_S(pt, o["z"])
    series = {"PING": F["PING"], "SL1": F["SL1"], "SL2": F["SL2"], "SL1+stable": F["SL1"] + F["stable"],
              "SL2+stable": F["SL2"] + F["stable"]}
    if "linear" in F:
        series["linear"] = pt["r_eq"] + F["linear"]; series["linear_nlobs"] = F["linear_nlobs"]
    ts_per = 1.0 / pt["ts"]                                    # rates in 1/s
    out = {"band_var_hann_per_s2": {k: nc.band_variance(v * ts_per, store_s) for k, v in series.items()},
           "band_var_box_per_s2": {k: nc.band_variance(v * ts_per, store_s, window="box") for k, v in series.items()},
           "mean_rate_shift_per_s": {k: float((v.mean() - pt["r_eq"]) * ts_per) for k, v in series.items()},
           "modal_power_mean": {"zeta_P": float(np.mean(np.abs(o["zeta"]) ** 2)), "zeta_S": float(np.mean(np.abs(zS) ** 2)),
                                "z": float(np.mean(np.abs(o["z"]) ** 2))},
           "modal_power_var": {"zeta_P": float(np.var(np.abs(o["zeta"]) ** 2)), "zeta_S": float(np.var(np.abs(zS) ** 2))},
           "rate_extrema_per_s": [o["rate_min"] * ts_per, o["rate_max"] * ts_per],
           "negative_reconstructed_rate_fraction": {k: float(np.mean(v < 0)) for k, v in
                                                    zip(("SL1", "SL2"), nc.sl_rates(pt, o["z"]))}}
    maxlag = int(round(25.0 / store_s))
    out["_acf_zeta_P"] = acf(np.abs(o["zeta"]) ** 2, maxlag)
    out["_acf_zeta_S"] = acf(np.abs(zS) ** 2, maxlag)
    f = np.fft.rfftfreq(o["r"].size, store_s)
    out["fft"] = dict(n=int(o["r"].size), duration_s=o["r"].size * store_s,
                      band_bins_hz=[float(x) for x in f[nc.band_bins(f)]])
    blocks = np.array_split(np.abs(o["zeta"]) ** 2, 4)
    out["modal_power_block_means"] = [float(b.mean()) for b in blocks]
    return out


def zero_noise_frequency(name):
    """Heun, zero noise, mu = 0.1 /s, from H(R): cycle frequency correction vs RK4 (sl_compare)."""
    pt = nc.setup_point(name, "osc", 0.1)
    dt = nc.DT[name]; ts = pt["ts"]
    o = nc.run_pair(pt, 0.0, dt, 60.0, 20.0, 1e-4, increments=lambda m: np.zeros(m))
    zeta = o["zeta"]; t = o["t"]
    y = zeta.real
    idx = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    tc = t[idx] - y[idx] * (t[idx + 1] - t[idx]) / (y[idx + 1] - y[idx])
    om_heun = 2 * np.pi / np.diff(tc).mean()                          # rad/s
    rk = sc.compare_point(name, 0.1)
    om_rk4 = rk["f_total_sim_hz"] * 2 * np.pi
    corr_pred = rk["corr"]["pred"] * 2 * np.pi                        # rad/s
    return dict(heun_rad_s=om_heun, rk4_rad_s=om_rk4, diff_over_predicted_correction=abs(om_heun - om_rk4) / abs(corr_pred))


def main():
    os.makedirs(OUT, exist_ok=True)
    res = dict(meta=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                         numba=numba.__version__, command="../.venv/bin/python noise_refine.py (from manuscript/code/ping)",
                         sources={f: sha(os.path.join(nc.HERE, f)) for f in SOURCES}), pairs={})
    store_s = 5e-4
    for name in ("NMM1", "NMM2"):
        for regime in ("fixed", "osc"):
            pt = nc.setup_point(name, regime, 0.3 if regime == "fixed" else 0.1)
            dt = nc.DT[name]; ts = pt["ts"]; sigma = 2 * nc.SIGMA0[name]
            seed = [20261010, nc.MODEL_ID[name], nc.REGIME_ID[regime], 201]
            runs = {}
            for lab, d, agg in (("dt", dt, 2), ("dt_half", dt / 2, 1)):
                rng = np.random.default_rng(seed)               # streamed fine path; coarse = sums of pairs
                sqf = np.sqrt(dt / 2)
                def increments(m, rng=rng, agg=agg, sqf=sqf):
                    fine = rng.standard_normal(m * agg) * sqf
                    return fine.reshape(m, agg).sum(1)
                t0 = time.time()
                o = nc.run_pair(pt, sigma, d, 100.0, 100.0, store_s, increments=increments)
                o["filtered"] = dict(o["filtered"])
                runs[lab] = dict(wall_s=time.time() - t0, m05=metrics(pt, o, store_s),
                                 m1=metrics(pt, dict(o, r=o["r"][::2], zeta=o["zeta"][::2], z=o["z"][::2],
                                                     filtered={k: v[::2] for k, v in o["filtered"].items()}), 2 * store_s),
                                 filter=o["filter"],
                                 x_init=o["x_init"], z_init=o["z_init"])
            a, b = runs["dt"]["m1"], runs["dt_half"]["m1"]
            rel = lambda u, v: abs(u - v) / abs(v) if v != 0 else float("nan")
            summary = dict(
                band_var_rel_change={k: rel(a["band_var_hann_per_s2"][k], b["band_var_hann_per_s2"][k]) for k in a["band_var_hann_per_s2"]},
                modal_power_mean_rel_change={k: rel(a["modal_power_mean"][k], b["modal_power_mean"][k]) for k in a["modal_power_mean"]},
                acf_max_abs_change_0_25s=float(max(np.max(np.abs(a[k] - b[k])) for k in ("_acf_zeta_P", "_acf_zeta_S"))),
                acf_max_abs_change_by_mode={k[5:]: float(np.max(np.abs(a[k] - b[k]))) for k in ("_acf_zeta_P", "_acf_zeta_S")},
                sampling_0p5_vs_1ms_band_var_rel={k: rel(runs["dt_half"]["m1"]["band_var_hann_per_s2"][k], runs["dt_half"]["m05"]["band_var_hann_per_s2"][k]) for k in a["band_var_hann_per_s2"]})
            summary["dt_passes"] = bool(max(summary["band_var_rel_change"].values()) < 0.01 and
                                        max(summary["modal_power_mean_rel_change"].values()) < 0.01 and
                                        summary["acf_max_abs_change_0_25s"] < 0.01)
            summary["cadence_passes"] = bool(max(summary["sampling_0p5_vs_1ms_band_var_rel"].values()) < 0.01)
            summary["passes"] = summary["dt_passes"] and summary["cadence_passes"]
            for r_ in runs.values():
                for mm in ("m05", "m1"):
                    r_[mm].pop("_acf_zeta_P"); r_[mm].pop("_acf_zeta_S")
            res["pairs"][f"{name}_{regime}"] = dict(parameter=pt["par"], sigma_native=sigma, checks=pt["checks"],
                                                    runs=runs, summary=summary)
            print(name, regime, "pass" if summary["passes"] else "FAIL",
                  "max band dvar %.4f" % max(summary["band_var_rel_change"].values()),
                  "max modal dmean %.4f" % max(summary["modal_power_mean_rel_change"].values()),
                  "acf %.4f" % summary["acf_max_abs_change_0_25s"],
                  "cadence %.4f" % max(summary["sampling_0p5_vs_1ms_band_var_rel"].values()),
                  "wall %.1f/%.1f s" % (runs["dt"]["wall_s"], runs["dt_half"]["wall_s"]), flush=True)
    res["zero_noise_frequency"] = {n: zero_noise_frequency(n) for n in ("NMM1", "NMM2")}
    print("zero-noise Heun vs RK4:", json.dumps(res["zero_noise_frequency"]))
    res["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    json.dump(res, open(os.path.join(OUT, "refinement.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
