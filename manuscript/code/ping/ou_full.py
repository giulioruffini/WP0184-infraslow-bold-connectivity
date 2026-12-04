"""Frozen weak-noise single-node pilot (TN0486 plan, Part I step 1; protocol approved by Kaiti
2026-10-09): 2 models x 3 operating points (kappa = 0.3, 1, 3 /s) x 3 seeds, 1000 s retained after
34 s burn-in, dt NMM1 1e-4 s / NMM2 0.05 ms, sigma fixed per model (ou_pilot.setup), |z|^2 every
2 ms, increments from np.random.default_rng([seed, point_index]), compiled sampler (sampler_nb).

    ../.venv/bin/python ou_full.py

Writes notes/2026-10-09_klaus_ou_pilot/full/: summary.json (per trajectory and per point), acf.npz
(sample ACFs and references), and an ignored cache/ with the full power series and their SHA-256.
"""
import hashlib, json, os, platform, sys, time
import numpy as np
import numba, scipy
import ou_pilot as op, sampler_nb as sn

OUT = os.path.join(op.HERE, "..", "..", "..", "notes", "2026-10-09_klaus_ou_pilot", "full")
CACHE = os.path.join(OUT, "cache")
DT = {"NMM1": 1e-4, "NMM2": 5e-2}
SEEDS = (101, 102, 103)
T_S, BURN_S, STORE_S = 1000.0, 34.0, 2e-3
SOURCES = ("nodes.py", "normal_form.py", "linear_reference.py", "ou_pilot.py", "sampler_nb.py", "ou_full.py")


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def main():
    os.makedirs(CACHE, exist_ok=True)
    open(os.path.join(CACHE, ".gitignore"), "w").write("*\n")
    meta = dict(protocol=__doc__.split("\n\n")[0], seeds=SEEDS, T_s=T_S, burn_s=BURN_S, store_s=STORE_S,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                numba=numba.__version__, command="../.venv/bin/python ou_full.py (from manuscript/code/ping)",
                sources={f: sha(os.path.join(op.HERE, f)) for f in SOURCES})
    records, acfs = [], {}
    t_all = time.time()
    for name in ("NMM1", "NMM2"):
        node, pts, L, sigma, c1 = op.setup(name)
        ts, dt = node["to_seconds"], DT[name]
        nsteps = int(round((BURN_S + T_S) / ts / dt)); nburn = int(round(BURN_S / ts / dt))
        store_every = int(round(STORE_S / ts / dt))
        for ip, pt in enumerate(pts):
            maxlag = int(round(5 / (2 * pt["kappa"]) / STORE_S))
            ref, _ = op.reference(pt, L, sigma, np.arange(maxlag + 1) * STORE_S / ts)
            for seed in SEEDS:
                rng = np.random.default_rng([seed, ip]); sq = np.sqrt(dt)
                t0 = time.time()
                pw, lo, hi = sn.run(name, pt["x"], pt["par"], pt["p"], L, sigma, dt, nsteps, nburn,
                                    store_every, lambda m: rng.standard_normal(m) * sq)
                wall = time.time() - t0
                ac = op.autocorr(pw, maxlag)
                f = os.path.join(CACHE, f"power_{name}_k{pt['kappa']:.1f}_s{seed}.npy")
                np.save(f, pw)
                acfs[f"{name}_k{pt['kappa']:.1f}_s{seed}"] = ac
                acfs[f"{name}_k{pt['kappa']:.1f}_ref"] = ref.correlation
                records.append(dict(model=name, point_index=ip, kappa_per_s=pt["kappa"], parameter=pt["par"],
                                    seed=seed, sigma_native=sigma, sigma_input_sqrt_s=float(op.sigma_physical(name, sigma)),
                                    dt_native=dt, n_samples=int(pw.size), wall_s=wall,
                                    mean_power=float(pw.mean()), mean_power_ref=ref.mean_power,
                                    mean_ratio=float(pw.mean() / ref.mean_power),
                                    band_var_0p01_0p1Hz=op.band_power_variance(pw, STORE_S),
                                    max_abs_acf_err=float(np.max(np.abs(ac - ref.correlation))),
                                    extrema={n: [float(lo[k]), float(hi[k])] for k, n in enumerate(op.OBS_NAMES[name])},
                                    cache_file=os.path.basename(f), cache_sha256=sha(f)))
                print(f"{name} kappa={pt['kappa']:.1f} seed={seed}: ratio {records[-1]['mean_ratio']:.3f}, "
                      f"max ACF err {records[-1]['max_abs_acf_err']:.3f}, {wall:.1f} s", flush=True)
    per_point = []
    for name in ("NMM1", "NMM2"):
        for k in sorted({r["kappa_per_s"] for r in records if r["model"] == name}):
            rs = [r for r in records if r["model"] == name and r["kappa_per_s"] == k]
            ratios = np.array([r["mean_ratio"] for r in rs]); errs = np.array([r["max_abs_acf_err"] for r in rs])
            per_point.append(dict(model=name, kappa_per_s=k, mean_ratio_mean=float(ratios.mean()),
                                  mean_ratio_sd_across_seeds=float(ratios.std(ddof=1)),
                                  max_acf_err_mean=float(errs.mean()), max_acf_err_max=float(errs.max())))
    meta["total_wall_s"] = time.time() - t_all
    json.dump(dict(meta=meta, per_point=per_point, trajectories=records),
              open(os.path.join(OUT, "summary.json"), "w"), indent=1)
    np.savez_compressed(os.path.join(OUT, "acf.npz"), **acfs)
    print(json.dumps(per_point, indent=1))


if __name__ == "__main__":
    main()
