"""One further timestep level for NMM1, oscillatory mu = 0.1 /s, 2 sigma0, seed 202 (Kaiti's review of
0327df5): dt/2 against dt/4 = 2.5e-6 s on the SAME nested Brownian path. Level 1 (dt/2) is regenerated
exactly as in noise_bridge_refine (frozen stream + bridge 314159); level 2 splits each level-1
increment W directly as W/2 +- sqrt(dt/8) V2, V2 from stream [20261010, 1, 1, 202, 314159, 271828].
The dt/2 repetition must reproduce bridge_refinement.json before the comparison. Retained trajectories
are cached locally (cache_noise_ensemble/, ignored) and hashed.

    ../.venv/bin/python noise_bridge_dt4.py
"""
import json, os, platform, resource, time
import numpy as np
import numba, scipy
import noise_compare as nc
import noise_ensemble as ne
import noise_bridge_refine as nb
from noise_refine import sha, SOURCES

NAME, REGIME = "NMM1", "osc"
LEVEL2_TAG = 271828


class SplitIncrements:
    """Splits each increment W of a parent source (step h) into W/2 +- sqrt(h/4) V. The parent's own
    increments are used directly. An odd request keeps the second half for the next call, so the
    sequence does not depend on request sizes. With check_parent (an independent copy of the parent
    source), the pair sums are compared with it as they are generated."""

    def __init__(self, parent, rng, h_parent, check_parent=None):
        self.parent, self.rng, self.h, self.chk = parent, rng, h_parent, check_parent
        self.pending = None
        self.st = dict(n=0, max_abs_pair_sum_minus_parent=0.0, max_abs_parent_minus_copy=0.0,
                       s1=0.0, s2=0.0, s11=0.0, s22=0.0, s12=0.0)

    def __call__(self, m):
        out = np.empty(m); k = 0
        if self.pending is not None and m > 0:
            out[0] = self.pending; self.pending = None; k = 1
        npairs = (m - k + 1) // 2
        if npairs:
            W = self.parent(npairs)
            half = np.sqrt(self.h / 4) * self.rng.standard_normal(npairs)
            a, b = W / 2 + half, W / 2 - half
            st = self.st
            st["max_abs_pair_sum_minus_parent"] = max(st["max_abs_pair_sum_minus_parent"], float(np.max(np.abs(a + b - W))))
            if self.chk is not None:
                st["max_abs_parent_minus_copy"] = max(st["max_abs_parent_minus_copy"], float(np.max(np.abs(W - self.chk(npairs)))))
            st["n"] += npairs
            for key, v in (("s1", a.sum()), ("s2", b.sum()), ("s11", a @ a), ("s22", b @ b), ("s12", a @ b)):
                st[key] += float(v)
            fine = np.empty(2 * npairs); fine[0::2] = a; fine[1::2] = b
            take = m - k
            out[k:] = fine[:take]
            if take < fine.size:
                self.pending = fine[take]
        return out

    def summary(self):
        st = self.st; n = st["n"]
        cov = lambda sa, sb, sab: sab / n - (sa / n) * (sb / n)
        v1, v2 = cov(st["s1"], st["s1"], st["s11"]), cov(st["s2"], st["s2"], st["s22"])
        return dict(n_parent=n, max_abs_pair_sum_minus_parent=st["max_abs_pair_sum_minus_parent"],
                    max_abs_parent_minus_copy=st["max_abs_parent_minus_copy"],
                    fine_var_over_half_h=[v1 / (self.h / 2), v2 / (self.h / 2)],
                    fine_pair_corr=cov(st["s1"], st["s2"], st["s12"]) / np.sqrt(v1 * v2),
                    pending_left=self.pending is not None)


def level1(s_coarse, s_bridge, dt):
    return nb.BridgeIncrements(np.random.default_rng(s_coarse), np.random.default_rng(s_bridge), dt)


def radius_phase(pt, o):
    """Radius minima/quantiles of z, zeta_S and zeta_P; per-block rotation in cycles from unwrapped phases
    (diagnostic only; phase near zero radius is undefined, so the fraction below 5% of R is reported)."""
    z, zeta = o["z"][:-1], o["zeta"][:-1]
    zS = nc.zeta_S(pt, z)
    R = pt["R"]
    q = (0.0, 0.001, 0.01, 0.05, 0.5)
    rad = {k: dict(zip([str(x) for x in q], np.quantile(np.abs(v), q).tolist())) for k, v in
           (("z", z), ("zeta_S", zS), ("zeta_P", zeta))}
    low = {k: float(np.mean(np.abs(v) < 0.05 * R)) for k, v in (("z", z), ("zeta_S", zS), ("zeta_P", zeta))}
    L = z.size // 4
    rot = {}
    for k, v in (("z", z), ("zeta_S", zS), ("zeta_P", zeta)):
        ph = np.unwrap(np.angle(v))
        rot[k] = [float((ph[min((i + 1) * L, ph.size - 1)] - ph[i * L]) / (2 * np.pi)) for i in range(4)]
    lag = np.unwrap(np.angle(zeta)) - np.unwrap(np.angle(zS))
    return dict(R_cycle_native=R, radius_quantiles=rad, fraction_below_5pct_R=low, block_rotation_cycles=rot,
                phase_lag_zetaP_minus_zetaS_cycles_at_block_ends=[float(lag[min((i + 1) * L, lag.size - 1)] / (2 * np.pi)) for i in range(4)])


def cache(o, tag):
    os.makedirs(ne.CACHE, exist_ok=True)
    path = os.path.join(ne.CACHE, tag + ".npz")
    np.savez(path, t=o["t"], r=o["r"], zeta=o["zeta"], z=o["z"], **{"f_" + k: v for k, v in o["filtered"].items()})
    return dict(path=os.path.relpath(path, nc.HERE), sha256=sha(path), bytes=os.path.getsize(path))


def main():
    pt = nc.setup_point(NAME, REGIME, ne.PAR[REGIME])
    dt, sigma = nc.DT[NAME], nb.MULT * nc.SIGMA0[NAME]
    s_coarse, s_bridge = nb.streams(NAME, REGIME)
    s_l2 = s_bridge + [LEVEL2_TAG]
    tag = f"{NAME}_{REGIME}_s{nb.MULT}_seed{nb.SEED}"
    prior = json.load(open(os.path.join(nc.OUT, "bridge_refinement.json")))["cases"][tag]
    runs = {}
    t0 = time.time()
    l1 = level1(s_coarse, s_bridge, dt)
    oh = nc.run_pair(pt, sigma, dt / 2, ne.BURN_S, ne.T_S, ne.STORE_S, increments=l1)
    runs["dt_half"] = dict(wall_s=time.time() - t0, cache=cache(oh, tag + "_dt_half"))
    t0 = time.time()
    l2 = SplitIncrements(level1(s_coarse, s_bridge, dt), np.random.default_rng(s_l2), dt / 2,
                         check_parent=level1(s_coarse, s_bridge, dt))
    oq = nc.run_pair(pt, sigma, dt / 4, ne.BURN_S, ne.T_S, ne.STORE_S, increments=l2)
    runs["dt_quarter"] = dict(wall_s=time.time() - t0, cache=cache(oq, tag + "_dt_quarter"))
    mh, mq = nb.metrics(pt, oh), nb.metrics(pt, oq)
    Ah, Aq = mh.pop("_acf"), mq.pop("_acf")
    prior_h = prior["dt_half"]
    repro = dict(max_abs_metric_diff_vs_bridge_refinement=max(
        abs(mh[k][x] - prior_h[k][x]) / max(abs(prior_h[k][x]), 1e-300)
        for k in ("band_var_hann_per_s2", "modal_power_mean", "modal_power_var", "ratio_to_PING", "corr_with_PING")
        for x in prior_h[k]))
    change = dict(
        band_var_rel={k: nb.rel(mh["band_var_hann_per_s2"][k], mq["band_var_hann_per_s2"][k]) for k in mh["band_var_hann_per_s2"]},
        modal_mean_rel={k: nb.rel(mh["modal_power_mean"][k], mq["modal_power_mean"][k]) for k in mh["modal_power_mean"]},
        modal_var_rel={k: nb.rel(mh["modal_power_var"][k], mq["modal_power_var"][k]) for k in mh["modal_power_var"]},
        acf_max_abs={k: float(np.max(np.abs(Ah[k] - Aq[k]))) for k in Ah},
        ratio_to_PING_abs={k: abs(mh["ratio_to_PING"][k] - mq["ratio_to_PING"][k]) for k in mh["ratio_to_PING"]},
        corr_with_PING_abs={k: abs(mh["corr_with_PING"][k] - mq["corr_with_PING"][k]) for k in mh["corr_with_PING"]},
        residual_over_PING_abs=abs(mh["residual_over_PING"] - mq["residual_over_PING"]))
    passes = dict(band_var=bool(max(change["band_var_rel"].values()) < 0.01),
                  modal_mean=bool(max(change["modal_mean_rel"].values()) < 0.01),
                  acf=bool(max(change["acf_max_abs"].values()) < 0.01))
    res = dict(meta=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__,
                         command="../.venv/bin/python noise_bridge_dt4.py (from manuscript/code/ping)",
                         review="Kaiti on 0327df5, 2026-10-10 20:49",
                         sources={f: sha(os.path.join(nc.HERE, f)) for f in SOURCES + ("noise_ensemble.py", "noise_bridge_refine.py", "noise_bridge_dt4.py")},
                         bounds="<1% band variances and modal power means, <0.01 modal-power ACF over 0-25 s (unchanged)"),
               case=tag, streams=dict(coarse=s_coarse, bridge=s_bridge, level2=s_l2), dt_native=dict(half=dt / 2, quarter=dt / 4),
               x_init=oq["x_init"], z_init=oq["z_init"], filter=dict(dt_half=oh["filter"], dt_quarter=oq["filter"]),
               runs=runs, level2_path_checks=l2.summary(), dt_half_reproduction=repro,
               dt_half=mh, dt_quarter=mq, change=change, passes_existing_bounds=passes,
               radius_phase=dict(dt_half=radius_phase(pt, oh), dt_quarter=radius_phase(pt, oq)),
               peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    json.dump(res, open(os.path.join(nc.OUT, "bridge_dt4.json"), "w"), indent=1)
    print("repro", repro, "checks", l2.summary())
    print("band", {k: "%.4f" % v for k, v in change["band_var_rel"].items()}, "modal", {k: "%.4f" % v for k, v in change["modal_mean_rel"].items()},
          "acf", {k: "%.4f" % v for k, v in change["acf_max_abs"].items()}, passes)
    print("blocks", {lab: {k: [round(x, 1) for x in m["modal_block_means"][k]] for k in ("zeta_P", "z")} for lab, m in (("half", mh), ("quarter", mq))})
    print("corr", mh["corr_with_PING"]["SL2+stable"], mq["corr_with_PING"]["SL2+stable"], "ratio", mh["ratio_to_PING"]["SL2+stable"], mq["ratio_to_PING"]["SL2+stable"],
          "resid", mh["residual_over_PING"], mq["residual_over_PING"])


if __name__ == "__main__":
    main()
