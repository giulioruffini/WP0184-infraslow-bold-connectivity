"""Eighth-step check for NMM1, oscillatory mu = 0.1 /s, 2 sigma0, seed 202 (Kaiti's review of cc3122e):
dt/4 against dt/8 = 1.25e-6 s on the same nested Brownian path. Level 3 splits each level-2 (dt/4)
increment with noise_bridge_dt4.SplitIncrements, stream [20261010, 1, 1, 202, 314159, 271828, 161803].
The quarter-step run is repeated and must equal the cached, hashed trajectory before the comparison.

    ../.venv/bin/python noise_bridge_dt8.py
"""
import json, os, platform, resource, time
import numpy as np
import numba, scipy
import noise_compare as nc
import noise_ensemble as ne
import noise_bridge_refine as nb
import noise_bridge_dt4 as nd
from noise_refine import sha, SOURCES

LEVEL3_TAG = 161803


def level2(s_coarse, s_bridge, dt):
    return nd.SplitIncrements(nd.level1(s_coarse, s_bridge, dt), np.random.default_rng(s_bridge + [nd.LEVEL2_TAG]), dt / 2)


def main():
    name, regime = nd.NAME, nd.REGIME
    pt = nc.setup_point(name, regime, ne.PAR[regime])
    dt, sigma = nc.DT[name], nb.MULT * nc.SIGMA0[name]
    s_coarse, s_bridge = nb.streams(name, regime)
    s_l3 = s_bridge + [nd.LEVEL2_TAG, LEVEL3_TAG]
    tag = f"{name}_{regime}_s{nb.MULT}_seed{nb.SEED}"
    prior = json.load(open(os.path.join(nc.OUT, "bridge_dt4.json")))
    qpath = os.path.join(nc.HERE, prior["runs"]["dt_quarter"]["cache"]["path"])
    cache_hash_ok = sha(qpath) == prior["runs"]["dt_quarter"]["cache"]["sha256"]
    cached = np.load(qpath)
    t0 = time.time()
    oq = nc.run_pair(pt, sigma, dt / 4, ne.BURN_S, ne.T_S, ne.STORE_S, increments=level2(s_coarse, s_bridge, dt))
    wq = time.time() - t0
    repro = {k: float(np.max(np.abs(oq[k] - cached[k]))) for k in ("r", "zeta", "z")}
    repro.update({"f_" + k: float(np.max(np.abs(v - cached["f_" + k]))) for k, v in oq["filtered"].items()})
    l3 = nd.SplitIncrements(level2(s_coarse, s_bridge, dt), np.random.default_rng(s_l3), dt / 4,
                            check_parent=level2(s_coarse, s_bridge, dt))
    t0 = time.time()
    oe = nc.run_pair(pt, sigma, dt / 8, ne.BURN_S, ne.T_S, ne.STORE_S, increments=l3)
    we = time.time() - t0
    runs = dict(dt_quarter=dict(wall_s=wq, cached_hash_verified=cache_hash_ok, max_abs_diff_vs_cache=repro),
                dt_eighth=dict(wall_s=we, cache=nd.cache(oe, tag + "_dt_eighth")))
    mq, me = nb.metrics(pt, oq), nb.metrics(pt, oe)
    Aq, Ae = mq.pop("_acf"), me.pop("_acf")
    change = dict(
        band_var_rel={k: nb.rel(mq["band_var_hann_per_s2"][k], me["band_var_hann_per_s2"][k]) for k in mq["band_var_hann_per_s2"]},
        modal_mean_rel={k: nb.rel(mq["modal_power_mean"][k], me["modal_power_mean"][k]) for k in mq["modal_power_mean"]},
        modal_var_rel={k: nb.rel(mq["modal_power_var"][k], me["modal_power_var"][k]) for k in mq["modal_power_var"]},
        acf_max_abs={k: float(np.max(np.abs(Aq[k] - Ae[k]))) for k in Aq},
        ratio_to_PING_abs={k: abs(mq["ratio_to_PING"][k] - me["ratio_to_PING"][k]) for k in mq["ratio_to_PING"]},
        corr_with_PING_abs={k: abs(mq["corr_with_PING"][k] - me["corr_with_PING"][k]) for k in mq["corr_with_PING"]},
        residual_over_PING_abs=abs(mq["residual_over_PING"] - me["residual_over_PING"]))
    ping_pass = dict(band_var=change["band_var_rel"]["PING"] < 0.01, modal_mean=change["modal_mean_rel"]["zeta_P"] < 0.01,
                     acf=change["acf_max_abs"]["zeta_P"] < 0.01)
    sl_keys = ("SL1", "SL2", "stable", "SL1+stable", "SL2+stable")
    sl_pass = dict(band_var=max(change["band_var_rel"][k] for k in sl_keys) < 0.01,
                   modal_mean=max(change["modal_mean_rel"][k] for k in ("z", "zeta_S")) < 0.01,
                   acf=max(change["acf_max_abs"][k] for k in ("z", "zeta_S")) < 0.01)
    res = dict(meta=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__,
                         command="../.venv/bin/python noise_bridge_dt8.py (from manuscript/code/ping)",
                         review="Kaiti on cc3122e (deebcc0), 2026-10-10 20:57",
                         sources={f: sha(os.path.join(nc.HERE, f)) for f in SOURCES + ("noise_ensemble.py", "noise_bridge_refine.py",
                                                                                         "noise_bridge_dt4.py", "noise_bridge_dt8.py")},
                         bounds="<1% band variances and modal power means, <0.01 modal-power ACF over 0-25 s (unchanged)"),
               case=tag, streams=dict(coarse=s_coarse, bridge=s_bridge, level2=s_bridge + [nd.LEVEL2_TAG], level3=s_l3),
               dt_native=dict(quarter=dt / 4, eighth=dt / 8), x_init=oe["x_init"], z_init=oe["z_init"],
               filter=dict(dt_quarter=oq["filter"], dt_eighth=oe["filter"]), runs=runs, level3_path_checks=l3.summary(),
               dt_quarter=mq, dt_eighth=me, change=change,
               passes_existing_bounds=dict(PING={k: bool(v) for k, v in ping_pass.items()}, SL={k: bool(v) for k, v in sl_pass.items()},
                                           all=bool(all(ping_pass.values()) and all(sl_pass.values()))),
               radius_phase=dict(dt_quarter=nd.radius_phase(pt, oq), dt_eighth=nd.radius_phase(pt, oe)),
               peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    json.dump(res, open(os.path.join(nc.OUT, "bridge_dt8.json"), "w"), indent=1)
    print("hash ok", cache_hash_ok, "repro", max(repro.values()), "checks", l3.summary())
    print("band", {k: "%.4f" % v for k, v in change["band_var_rel"].items()}, "modal", {k: "%.4f" % v for k, v in change["modal_mean_rel"].items()},
          "var", {k: "%.4f" % v for k, v in change["modal_var_rel"].items()},
          "acf", {k: "%.4f" % v for k, v in change["acf_max_abs"].items()}, res["passes_existing_bounds"])
    print("blocks", {lab: {k: [round(x, 1) for x in m["modal_block_means"][k]] for k in ("zeta_P", "z")} for lab, m in (("quarter", mq), ("eighth", me))})
    for lab, m in (("quarter", mq), ("eighth", me)):
        print(lab, "ratio", {k: round(v, 4) for k, v in m["ratio_to_PING"].items()}, "corr", {k: round(v, 4) for k, v in m["corr_with_PING"].items()},
              "resid %.4f cross %.4f" % (m["residual_over_PING"], m["residual_cross_over_PING"]))
    print("phase", {lab: v["phase_lag_zetaP_minus_zetaS_cycles_at_block_ends"] for lab, v in res["radius_phase"].items()},
          {lab: v["fraction_below_5pct_R"] for lab, v in res["radius_phase"].items()}, "wall", wq, we)


if __name__ == "__main__":
    main()
