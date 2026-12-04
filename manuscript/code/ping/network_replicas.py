"""Bounded replication follow-up (release notes/2026-10-13_kaiti_replay/release.md, 505a53a; proposal
notes/2026-10-13_klaus_replicas/proposal.md, d165b51).

Noisy: new joint noise/initial-condition keys 402 and 403, both PINGs, chain at G*, sigma0, frozen calibration,
100 s + 1000 s, at both release A levels (NMM1 2.5 / 1.25 microseconds, NMM2 0.625 / 0.3125 microseconds). The
increments follow replica 401's construction: base path [20261012, model, 1, node, r, 73] at half the bounded-run
step, nested Brownian bridges with the existing suffixes down to the level. Each path is compared with its own
half step under the unchanged release A bounds; replica 401 stays the separately labeled calibration path.

Autonomous: initial conditions 402 and 403 at G*, noise zero, two 1000-s windows at both release B steps, with
each path's own B error budget (network_full.run_B with replica).

Each completed integration is cached with a sidecar of its run-level accumulators before any analysis.

    ../.venv/bin/python network_replicas.py noisy [--workers 2]
    ../.venv/bin/python network_replicas.py autonomous [--workers 2]
"""
import argparse, json, os, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import noise_compare as nc, noise_ensemble as ne, network_compare as nk, network_checkpoint as ck
import network_refine as nr, network_full as nf_, noise_bridge_dt4 as nd
from noise_refine import sha

REPLICAS = (402, 403)
OUT = os.path.join(nc.HERE, "..", "..", "..", "notes", "2026-10-13_klaus_replicas")


def parent_streams(name, N, replica):
    return [[20261012, nc.MODEL_ID[name], nk.CONDITION_ID["osc_noise"], i, replica, 73] for i in range(N)]


def node_increments(name, N, h, depth, replica):
    """network_refine.node_increments for any replica (identical construction; equal to it for 401)."""
    if not (isinstance(depth, int) and 0 <= depth <= len(nr.BRIDGE_SUFFIXES)):
        raise ValueError("depth must be an integer in 0..3")
    srcs = []
    for st in parent_streams(name, N, replica):
        g = np.random.default_rng(st); sq = np.sqrt(h)
        src = (lambda gg, s_: (lambda m: gg.standard_normal(m) * s_))(g, sq)
        for lev in range(depth):
            src = nd.SplitIncrements(src, np.random.default_rng(st + nr.BRIDGE_SUFFIXES[lev]), h / 2 ** lev)
        srcs.append(src)
    def incs(m, agg):
        if agg != 1:
            raise ValueError("increments are supplied at the run step (agg = 1)")
        return np.column_stack([s_(m) for s_ in srcs])
    return incs, srcs


def sources():
    return nf_.sources() | {"network_replicas.py": sha(os.path.join(nc.HERE, "network_replicas.py"))}


def run_noisy(args):
    name, level, replica, m_pooled, src = args
    R, net, xs, eq = ck.build(name, "osc_noise", "chain", True, dict(m_pooled=m_pooled))
    h = nk.DT_S[name] / 2; depth = nr.LEVELS[level]; dt = h / 2 ** depth
    incs, srcs = node_increments(name, net["N"], h, depth, replica)
    sig = ck.sigma_of(name, "osc_noise")
    init = nk.initial_conditions(R, net, replica, x_star=xs)
    blk_s = nf_.A_RET / 4
    t0 = time.time()
    o = nk.run_network(R, net, sig, dt, nf_.A_BURN, nf_.A_RET, incs, 1, init, x_star=xs, blocks_s=[blk_s, 2 * blk_s, 3 * blk_s])
    wall = time.time() - t0
    tag = f"A_{name}_{level}_r{replica}"
    ident = dict(model=name, level=level, replica=replica, dt_s=dt, G=net["G"], m=m_pooled, par=float(R["pt"]["par"]),
                 sigma_native=sig, burn_s=nf_.A_BURN, retained_s=nf_.A_RET, store_s=nk.STORE_S,
                 streams=parent_streams(name, net["N"], replica), bridge_suffixes=nr.BRIDGE_SUFFIXES[:depth],
                 initial_stream=[20261012, 0, net["N"], replica, 41])
    cache = nf_.cache_run(o, tag, ident)
    side = dict(tag=tag, identity=ident, wall_s=wall, cache=cache, launch_sources=src,
                init=dict(x=np.asarray(init["x"]).tolist(), phases=init["phases"], radii_over_R=init["radii_over_R"], R_cycle=init["R_cycle"]),
                filter_coefficients=o["filter_coef"], filter_init=np.array(o["filter_init"]).tolist(),
                raw_rate_min=o["raw_rate_min"].tolist(), raw_rate_max=o["raw_rate_max"].tolist(),
                raw_negative_count=o["raw_negative_count"].tolist(), rate_min=o["rate_min"].tolist(), rate_max=o["rate_max"].tolist(),
                sender_means=o["a_mean"].tolist(), sender_block_means=o["block_means"], n_samples=int(o["t"].size),
                n_retained_steps=o["n_retained_steps"], final_state={k: (np.stack([np.real(v), np.imag(v)], -1) if np.iscomplexobj(v) else np.asarray(v)).tolist()
                                                for k, v in o["final"].items() if k != "y"},
                bridge_checks=[s_.summary() for s_ in srcs] if depth else None)
    os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
    json.dump(ck._clean(side), open(os.path.join(OUT, "runs", f"{tag}.json"), "w"), indent=1, allow_nan=False)
    t1 = time.time()
    full = ck.analyze(R, net, o, xs, eq, init, sig, dt, wall)
    blocks = []
    for b in range(4):
        mask = (o["t"] >= nf_.A_BURN + blk_s * b - 1e-9) & (o["t"] < nf_.A_BURN + blk_s * (b + 1) - 1e-9)
        blk = ck.analyze(R, net, o, xs, eq, init, sig, dt, wall, stat_mask=mask, residuals=False)
        blk["window_s"] = [nf_.A_BURN + blk_s * b, nf_.A_BURN + blk_s * (b + 1)]
        f = np.fft.rfftfreq(int(mask.sum()), nk.STORE_S)
        blk["band_bins_hz"] = f[nc.band_bins(f, nf_.BAND)].tolist()
        blocks.append(blk)
    res = dict(full, blocks=blocks, cache=cache, identity=ident, analysis_s=time.time() - t1,
               sender_block_means=o["block_means"], n_samples=int(o["t"].size),
               peak_rss_MB_worker=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    return args[:3], res


def main_noisy(workers):
    cal = nf_.calibration("osc_noise"); src = sources()
    jobs = [(n, lv, r, cal[n], src) for r in REPLICAS for n in ("NMM1", "NMM2") for lv in nf_.A_LEVELS[n]]
    t0 = time.time(); out = {}
    with ProcessPoolExecutor(workers) as ex:
        for a, r in ex.map(run_noisy, jobs):
            out[a] = r
            print("noisy", a, "wall", round(r["wall_s"]), flush=True)
    res = dict(meta=dict(nf_.env(), release="505a53a", proposal="d165b51", launch_sources=src, wall_s=time.time() - t0,
                         command="../.venv/bin/python network_replicas.py noisy --workers 2 (from manuscript/code/ping)",
                         calibration_path="replica 401 (full_duration_A.json), reported separately"),
               runs={}, step_checks={}, block_diagnostics={})
    for r in REPLICAS:
        for n in ("NMM1", "NMM2"):
            lc, lf = nf_.A_LEVELS[n]
            c, f = out[(n, lc, r)], out[(n, lf, r)]
            key = f"{n}/r{r}"
            res["runs"][f"{key}/{lc}"] = c; res["runs"][f"{key}/{lf}"] = f
            res["step_checks"][key] = ck.compare_steps(c, f)
            res["block_diagnostics"][key] = [ck.compare_steps(bc, bf) for bc, bf in zip(c["blocks"], f["blocks"])]
            print("noisy", key, res["step_checks"][key]["overall"], flush=True)
    json.dump(ck._clean(res), open(os.path.join(OUT, "replicas_noisy.json"), "w"), indent=1, allow_nan=False)


def main_autonomous(workers):
    cal = nf_.calibration("osc_nonoise"); src = sources()
    jobs = [(n, True, cal[n], src, r) for r in REPLICAS for n in ("NMM1", "NMM2")]
    t0 = time.time()
    res = dict(meta=dict(nf_.env(), release="505a53a", proposal="d165b51", launch_sources=src, band_hz=nf_.BAND,
                         injection_factors=nf_.INJ_FACTORS,
                         command="../.venv/bin/python network_replicas.py autonomous --workers 2 (from manuscript/code/ping)"),
               cases={})
    with ProcessPoolExecutor(workers) as ex:
        for (n, g, _, _, r), out in ex.map(nf_.run_B, jobs):
            tag = f"{n}/G/r{r}"
            res["cases"][tag] = out
            sep = sum(v["status"] == "separated" for v in out["budget"].values())
            print("B", tag, "separated", sep, "of", len(out["budget"]), "step W1/W2",
                  out["step_comparison"]["W1"]["overall"], out["step_comparison"]["W2"]["overall"], flush=True)
    res["meta"]["wall_s"] = time.time() - t0
    json.dump(ck._clean(res), open(os.path.join(OUT, "replicas_autonomous.json"), "w"), indent=1, allow_nan=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("block", choices=("noisy", "autonomous")); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.workers > 2:
        raise SystemExit("the release caps concurrency at two workers")
    main_noisy(a.workers) if a.block == "noisy" else main_autonomous(a.workers)
