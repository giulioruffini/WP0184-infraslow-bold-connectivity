"""dt refinement at kappa = 0.3 /s with a shared Brownian path (ou_pilot.simulate, refine=True).
Writes notes/2026-10-09_klaus_ou_pilot/refine_<model>.npz and a JSON summary."""
import json, os, sys, time
import numpy as np
import ou_pilot as op

OUT = os.path.join(op.HERE, "..", "..", "..", "notes", "2026-10-09_klaus_ou_pilot")
os.makedirs(OUT, exist_ok=True)
DT = {"NMM1": 1e-4, "NMM2": 5e-2}          # native: s, ms
name = sys.argv[1]
T_s, burn_s = float(sys.argv[2]), float(sys.argv[3])
node, pts, L, sigma, c1 = op.setup(name)
ts = node["to_seconds"]
store_every = int(round(2e-3 / ts / DT[name]))   # power every 2 ms
t0 = time.time()
SEED = 11
(coarse, fine), tr = op.simulate(name, pts[0], L, sigma, DT[name], T_s / ts, burn_s / ts, store_every, seed=SEED, refine=True)
wall = time.time() - t0
dts_store = store_every * DT[name] * ts
lags = np.arange(0, int(round(5 / (2 * pts[0]["kappa"]) / dts_store)) + 1)
ref, _ = op.reference(pts[0], L, sigma, lags * dts_store / ts)
ac_c, ac_f = op.autocorr(coarse, lags[-1]), op.autocorr(fine, lags[-1])
np.savez_compressed(os.path.join(OUT, f"refine_{name}.npz"), coarse=coarse, fine=fine, lags_s=lags * dts_store,
                    ac_coarse=ac_c, ac_fine=ac_f, ref=ref.correlation)
bp_c, bp_f = op.band_power_variance(coarse, dts_store), op.band_power_variance(fine, dts_store)
summ = dict(model=name, scope="neural single-node pilot; total modal power |z|^2 and its 0.01-0.1 Hz band variance; not BOLD",
            seed=SEED, kappa_per_s=pts[0]["kappa"], parameter=pts[0]["par"],
            sigma_native=sigma, sigma_input_sqrt_s=float(op.sigma_physical(name, sigma)),
            dt_native=DT[name], dt_s=DT[name] * ts, dt_fine_s=DT[name] * ts / 2, store_dt_s=dts_store,
            T_s=T_s, burn_s=burn_s, extrema=tr.report(),
            band_power_variance_0p01_0p1Hz_coarse=bp_c, band_power_variance_0p01_0p1Hz_fine=bp_f,
            band_power_rel_diff=abs(bp_c - bp_f) / bp_f,
            wall_s=wall, mean_power_coarse=float(coarse.mean()), mean_power_fine=float(fine.mean()),
            mean_power_ref=ref.mean_power, max_abs_ac_diff_coarse_fine=float(np.max(np.abs(ac_c - ac_f))),
            max_abs_ac_diff_fine_ref=float(np.max(np.abs(ac_f - ref.correlation))),
            rel_power_diff_coarse_fine=float(abs(coarse.mean() - fine.mean()) / fine.mean()),
            rms_power_diff_over_rms=float(np.sqrt(np.mean((coarse - fine) ** 2)) / np.std(fine)))
json.dump(summ, open(os.path.join(OUT, f"refine_{name}.json"), "w"), indent=1)
print(json.dumps(summ, indent=1))
