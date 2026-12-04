"""Full-record paired timestep refinement for two frozen-ensemble runs (Kaiti's review of 03733ef):
NMM1 and NMM2, oscillatory mu = 0.1 /s, 2 sigma0, seed 202; 100 s burn-in, 1000 s retained, 1 ms
storage, same initial states and filter. The dt run regenerates the ORIGINAL ensemble path
(D = sqrt(dt) N from the frozen stream) and must reproduce the cached trajectory. The dt/2 run splits
each D with an independent bridge normal V from stream [20261010, model_id, regime_id, 202, 314159]:
dW1 = D/2 + sqrt(dt/4) V, dW2 = D/2 - sqrt(dt/4) V. The ensemble itself is not changed.

    ../.venv/bin/python noise_bridge_refine.py
"""
import json, os, platform, resource, time
import numpy as np
import numba, scipy
import noise_compare as nc
import noise_ensemble as ne
from noise_refine import acf, sha, SOURCES

SEED, MULT, BRIDGE_TAG = 202, 2, 314159
CASES = (("NMM1", "osc"), ("NMM2", "osc"))


class BridgeIncrements:
    """Fine increments at dt/2 whose adjacent pairs sum to the coarse increments D of the frozen stream.
    Coarse and bridge normals are drawn one per coarse step; an odd request keeps the second half of the
    last pair for the next call, so the fine sequence does not depend on the request sizes."""

    def __init__(self, coarse_rng, bridge_rng, dt, check_rng=None):
        self.c, self.b, self.dt, self.chk = coarse_rng, bridge_rng, dt, check_rng
        self.pending = None
        self.stats = dict(n=0, max_abs_D_minus_frozen=0.0, max_abs_pair_sum_minus_D=0.0,
                          s1=0.0, s2=0.0, s11=0.0, s22=0.0, s12=0.0, sD=0.0, sV=0.0, sDD=0.0, sVV=0.0, sDV=0.0)

    def _accumulate(self, D, V, w1, w2):
        st = self.stats
        if self.chk is not None:                              # an independent copy of the frozen stream
            st["max_abs_D_minus_frozen"] = max(st["max_abs_D_minus_frozen"],
                                               float(np.max(np.abs(D - self.chk.standard_normal(D.size) * np.sqrt(self.dt)))))
        st["max_abs_pair_sum_minus_D"] = max(st["max_abs_pair_sum_minus_D"], float(np.max(np.abs(w1 + w2 - D))))
        st["n"] += D.size
        for k, v in (("s1", w1.sum()), ("s2", w2.sum()), ("s11", w1 @ w1), ("s22", w2 @ w2), ("s12", w1 @ w2),
                     ("sD", D.sum()), ("sV", V.sum()), ("sDD", D @ D), ("sVV", V @ V), ("sDV", D @ V)):
            st[k] += float(v)

    def summary(self):
        st = self.stats; n = st["n"]
        cov = lambda sa, sb, sab: sab / n - (sa / n) * (sb / n)
        v1, v2 = cov(st["s1"], st["s1"], st["s11"]), cov(st["s2"], st["s2"], st["s22"])
        vD, vV = cov(st["sD"], st["sD"], st["sDD"]), cov(st["sV"], st["sV"], st["sVV"])
        return dict(n_coarse=n, max_abs_D_minus_frozen=st["max_abs_D_minus_frozen"],
                    max_abs_pair_sum_minus_D=st["max_abs_pair_sum_minus_D"],
                    fine_var_over_half_dt=[v1 / (self.dt / 2), v2 / (self.dt / 2)],
                    fine_pair_corr=cov(st["s1"], st["s2"], st["s12"]) / np.sqrt(v1 * v2),
                    coarse_var_over_dt=vD / self.dt, bridge_var=vV,
                    coarse_bridge_corr=cov(st["sD"], st["sV"], st["sDV"]) / np.sqrt(vD * vV),
                    pending_left=self.pending is not None)

    def __call__(self, m):
        out = np.empty(m)
        k = 0
        if self.pending is not None and m > 0:
            out[0] = self.pending; self.pending = None; k = 1
        npairs = (m - k + 1) // 2
        if npairs:
            D = self.c.standard_normal(npairs) * np.sqrt(self.dt)
            V = self.b.standard_normal(npairs)
            half = np.sqrt(self.dt / 4) * V
            fine = np.empty(2 * npairs)
            fine[0::2] = D / 2 + half; fine[1::2] = D / 2 - half
            self._accumulate(D, V, fine[0::2], fine[1::2])
            take = m - k
            out[k:] = fine[:take]
            if take < fine.size:
                self.pending = fine[take]
        return out


def streams(name, regime):
    base = [20261010, nc.MODEL_ID[name], nc.REGIME_ID[regime], SEED]
    return base, base + [BRIDGE_TAG]


def metrics(pt, o):
    """Rate band powers for PING and SL separately, reconstruction ratios/correlations/residual
    accounting, modal power moments and ACFs; half-open record, as noise_ensemble."""
    F = {k: v[:-1] for k, v in o["filtered"].items()}
    zeta, z = o["zeta"][:-1], o["z"][:-1]
    per_s, req = 1.0 / pt["ts"], pt["r_eq"]
    S = {"PING": F["PING"], "SL1": F["SL1"], "SL2": F["SL2"], "stable": F["stable"] + req,
         "SL1+stable": F["SL1"] + F["stable"], "SL2+stable": F["SL2"] + F["stable"]}
    S = {k: v * per_s for k, v in S.items()}
    bv = {k: nc.band_variance(v, ne.STORE_S) for k, v in S.items()}
    u1, u2, us = (F["SL1"] - req) * per_s, (F["SL2"] - F["SL1"]) * per_s, F["stable"] * per_s
    e = S["PING"] - (u1 + u2 + us)
    C, _ = ne.band_cov([u1, u2, us, e], ne.STORE_S)
    P = {"zeta_P": np.abs(zeta) ** 2, "zeta_S": np.abs(nc.zeta_S(pt, z)) ** 2, "z": np.abs(z) ** 2}
    maxlag = int(round(ne.ACF_S / ne.STORE_S))
    A = {k: acf(v, maxlag) for k, v in P.items()}
    L = zeta.size // 4
    return dict(
        band_var_hann_per_s2=bv,
        mean_rate_shift_per_s={k: float(v.mean() - req * per_s) for k, v in S.items()},
        ratio_to_PING={k: bv[k] / bv["PING"] for k in ("SL1", "SL2", "SL1+stable", "SL2+stable")},
        corr_with_PING={k: nc.band_correlation(S["PING"], S[k], ne.STORE_S) for k in ("SL1", "SL2", "SL1+stable", "SL2+stable")},
        residual_over_PING=float(C[3, 3] / bv["PING"]), residual_cross_over_PING=float(2 * C[3, :3].sum() / bv["PING"]),
        band_cov_per_s2=C.tolist(),
        modal_power_mean={k: float(v.mean()) for k, v in P.items()},
        modal_power_var={k: float(v.var()) for k, v in P.items()},
        modal_block_means={k: [float(v[i * L:(i + 1) * L].mean()) for i in range(4)] for k, v in P.items()},
        _acf=A)


def rel(a, b):
    return abs(a - b) / abs(b) if b != 0 else float("nan")


def run_case(name, regime):
    pt = nc.setup_point(name, regime, ne.PAR[regime])
    dt, sigma = nc.DT[name], MULT * nc.SIGMA0[name]
    s_coarse, s_bridge = streams(name, regime)
    tag = f"{name}_{regime}_s{MULT}_seed{SEED}"
    cached = np.load(os.path.join(ne.CACHE, tag + ".npz"))
    t0 = time.time()
    oc = nc.run_pair(pt, sigma, dt, ne.BURN_S, ne.T_S, ne.STORE_S, rng=np.random.default_rng(s_coarse))
    wc = time.time() - t0
    repro = {k: float(np.max(np.abs(oc[k] - cached[k]))) for k in ("r", "zeta", "z")}
    repro.update({"f_" + k: float(np.max(np.abs(v - cached["f_" + k]))) for k, v in oc["filtered"].items()})
    inc = BridgeIncrements(np.random.default_rng(s_coarse), np.random.default_rng(s_bridge), dt,
                           check_rng=np.random.default_rng(s_coarse))
    t0 = time.time()
    of = nc.run_pair(pt, sigma, dt / 2, ne.BURN_S, ne.T_S, ne.STORE_S, increments=inc)
    wf = time.time() - t0
    checks = inc.summary()
    mc, mf = metrics(pt, oc), metrics(pt, of)
    Ac, Af = mc.pop("_acf"), mf.pop("_acf")
    change = dict(
        band_var_rel={k: rel(mc["band_var_hann_per_s2"][k], mf["band_var_hann_per_s2"][k]) for k in mc["band_var_hann_per_s2"]},
        modal_mean_rel={k: rel(mc["modal_power_mean"][k], mf["modal_power_mean"][k]) for k in mc["modal_power_mean"]},
        modal_var_rel={k: rel(mc["modal_power_var"][k], mf["modal_power_var"][k]) for k in mc["modal_power_var"]},
        acf_max_abs={k: float(np.max(np.abs(Ac[k] - Af[k]))) for k in Ac},
        ratio_to_PING_abs={k: abs(mc["ratio_to_PING"][k] - mf["ratio_to_PING"][k]) for k in mc["ratio_to_PING"]},
        corr_with_PING_abs={k: abs(mc["corr_with_PING"][k] - mf["corr_with_PING"][k]) for k in mc["corr_with_PING"]},
        residual_over_PING_abs=abs(mc["residual_over_PING"] - mf["residual_over_PING"]))
    passes = dict(band_var=bool(max(change["band_var_rel"].values()) < 0.01),
                  modal_mean=bool(max(change["modal_mean_rel"].values()) < 0.01),
                  acf=bool(max(change["acf_max_abs"].values()) < 0.01))
    return tag, dict(parameter=pt["par"], sigma_native=sigma, dt_native=dt, streams=dict(coarse=s_coarse, bridge=s_bridge),
                     wall_s=dict(dt=wc, dt_half=wf), reproduction_max_abs_vs_cache=repro, path_checks=checks,
                     x_init=oc["x_init"], z_init=oc["z_init"], filter=dict(dt=oc["filter"], dt_half=of["filter"]),
                     dt=mc, dt_half=mf, change=change, passes_existing_bounds=passes)


def main():
    res = dict(meta=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                         numba=numba.__version__, command="../.venv/bin/python noise_bridge_refine.py (from manuscript/code/ping)",
                         review="Kaiti on 03733ef, 2026-10-10 20:44",
                         sources={f: sha(os.path.join(nc.HERE, f)) for f in SOURCES + ("noise_ensemble.py", "noise_bridge_refine.py")},
                         bounds="<1% band variances and modal power means, <0.01 modal-power ACF over 0-25 s (unchanged)"),
               cases={})
    for name, regime in CASES:
        tag, r = run_case(name, regime)
        res["cases"][tag] = r
        c = r["change"]
        print(tag, "repro", max(r["reproduction_max_abs_vs_cache"].values()), "D-frozen", r["path_checks"]["max_abs_D_minus_frozen"],
              "band", {k: "%.4f" % v for k, v in c["band_var_rel"].items()},
              "modal", {k: "%.4f" % v for k, v in c["modal_mean_rel"].items()},
              "acf", {k: "%.4f" % v for k, v in c["acf_max_abs"].items()},
              "corr dt/dt2 %.3f/%.3f" % (r["dt"]["corr_with_PING"]["SL2+stable"], r["dt_half"]["corr_with_PING"]["SL2+stable"]),
              r["passes_existing_bounds"], flush=True)
    res["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    json.dump(res, open(os.path.join(nc.OUT, "bridge_refinement.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
