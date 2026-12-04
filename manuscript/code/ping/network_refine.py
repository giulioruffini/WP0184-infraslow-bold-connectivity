"""Original-path refinement of the two failing noisy oscillatory chains (Kaiti's review of b7178ac):
NMM1 and NMM2, osc_noise, chain, G*, replica 401, frozen calibration from checkpoint.json, at dt/2 and dt/4.
The dt/2 run uses the original fine increments (variance h = original dt/2) and must reproduce the
original half-step statistics; the dt/4 run splits each parent D as D/2 +- sqrt(h/4) V with V from
[20261012, model_id, 1, node, 401, 73, 271828] (noise_bridge_dt4.SplitIncrements, pending halves kept).
Filtered channels, modal arrays, timestamps and metadata are cached locally with hashes.

    ../.venv/bin/python network_refine.py [--workers 2]
"""
import argparse, json, os, platform, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import numba, scipy
import noise_compare as nc, noise_ensemble as ne, network_compare as nk, network_checkpoint as ck
import noise_bridge_dt4 as nd
from noise_refine import sha, SOURCES

BRIDGE_TAG = 271828
BRIDGE_SUFFIXES = ([271828], [271828, 314159], [271828, 314159, 161803])   # level 1 (dt/4), 2 (dt/8), 3 (dt/16)
LEVELS = {"dt_half": 0, "dt_quarter": 1, "dt_eighth": 2, "dt_sixteenth": 3}
CONDITION, MOTIF, REPLICA = "osc_noise", "chain", 401


def parent_streams(name, N):
    return [[20261012, nc.MODEL_ID[name], nk.CONDITION_ID[CONDITION], i, REPLICA, 73] for i in range(N)]


def node_increments(name, N, h, split=False, depth=None):
    """incs(m, agg=1): m x N increments at step h / 2^depth on the nested original path: level 0 is the
    original fine path (variance h); each further level splits its parent directly with
    nd.SplitIncrements and the bridge stream base + BRIDGE_SUFFIXES[level - 1]. split=True means depth 1."""
    depth = (1 if split else 0) if depth is None else depth
    if not (isinstance(depth, int) and 0 <= depth <= len(BRIDGE_SUFFIXES)):
        raise ValueError("depth must be an integer in 0..3")
    srcs = []
    for i, st in enumerate(parent_streams(name, N)):
        g = np.random.default_rng(st); sq = np.sqrt(h)
        src = (lambda gg, s_: (lambda m: gg.standard_normal(m) * s_))(g, sq)
        for lev in range(depth):
            src = nd.SplitIncrements(src, np.random.default_rng(st + BRIDGE_SUFFIXES[lev]), h / 2 ** lev)
        srcs.append(src)
    def incs(m, agg):
        if agg != 1:
            raise ValueError("refinement increments are supplied at the run step (agg = 1)")
        return np.column_stack([s_(m) for s_ in srcs])
    return incs, srcs


def run_one(args):
    name, level, m_pooled = args
    R, net, xs, eq = ck.build(name, CONDITION, MOTIF, True, dict(m_pooled=m_pooled))
    h = nk.DT_S[name] / 2
    depth = LEVELS[level]
    dt = h / 2 ** depth
    incs, srcs = node_increments(name, net["N"], h, depth=depth)
    sig = ck.sigma_of(name, CONDITION)
    init = nk.initial_conditions(R, net, REPLICA, x_star=xs)
    t0 = time.time()
    o = nk.run_network(R, net, sig, dt, ck.BURN, ck.RET, incs, 1, init, x_star=xs)
    wall = time.time() - t0
    res = ck.analyze(R, net, o, xs, eq, init, sig, dt, wall)
    os.makedirs(ne.CACHE, exist_ok=True)
    path = os.path.join(ne.CACHE, f"network_{name}_{CONDITION}_{MOTIF}_G_{level}.npz")
    if os.path.exists(path):                                   # a previous record is never overwritten
        prev = np.load(path)
        same = all(np.array_equal(prev[k], v) for k, v in (("t", o["t"]), ("f", o["f"]), ("zp", o["zp"]), ("zc", o["zc"]), ("za", o["za"])))
        res["cache"] = dict(path=os.path.relpath(path, nc.HERE), sha256=sha(path), reproduced_exactly=bool(same))
        if not same:
            raise RuntimeError(f"rerun of {level} does not reproduce its cached trajectory")
    else:
        np.savez(path, t=o["t"], f=o["f"], zp=o["zp"], zc=o["zc"], za=o["za"], retained=o["retained"], a_mean=o["a_mean"],
                 meta=json.dumps(dict(name=name, level=level, dt_s=dt, h_parent_s=h, m=m_pooled, G=net["G"],
                                      streams=parent_streams(name, net["N"]), bridge_suffixes=BRIDGE_SUFFIXES[:depth])))
        res["cache"] = dict(path=os.path.relpath(path, nc.HERE), sha256=sha(path), bytes=os.path.getsize(path))
    if depth:
        res["bridge_checks"] = [s_.summary() for s_ in srcs]
    res["streams"] = dict(parent=parent_streams(name, net["N"]), bridge_suffixes=BRIDGE_SUFFIXES[:depth])
    return args, res


def reproduction(new, old):
    """Original dt/2 statistics: rate powers of every arm and modal mean/var/frequency of PING, SLc, SLa."""
    d = 0.0
    for a, v in old["arms"].items():
        for x, y in zip(new["arms"][a]["rate"]["power"], v["rate"]["power"]):
            d = max(d, abs(x - y) / abs(y))
    for k in ("PING", "SLc", "SLa"):
        for stat in ("mean", "var", "freq_hz"):
            for x, y in zip(new["modal"][k][stat], old["modal"][k][stat]):
                d = max(d, abs(x - y) / max(abs(y), 1e-300))
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=2); a = ap.parse_args()
    cp = json.load(open(os.path.join(ck.OUT, "checkpoint.json")))
    jobs = [(n, lv, cp["calibration"][f"{n}/{CONDITION}"]["m_pooled"]) for n in ("NMM1", "NMM2") for lv in ("dt_half", "dt_quarter")]
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        out = {f"{n}/{lv}": r for (n, lv, _), r in ex.map(run_one, jobs)}
    res = dict(meta=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__,
                         command="../.venv/bin/python network_refine.py --workers 2 (from manuscript/code/ping)",
                         review="Kaiti on b7178ac, 2026-10-12 18:01",
                         sources={f: sha(os.path.join(nc.HERE, f)) for f in SOURCES + ("network_fields.py", "network_compare.py",
                                  "network_checkpoint.py", "network_refine.py", "noise_bridge_dt4.py", "hemodynamics.py", "synaptic_drive.py")},
                         checkpoint_json_sha256=sha(os.path.join(ck.OUT, "checkpoint.json")),
                         calibration="frozen, from checkpoint.json", wall_s=None),
               runs={}, reproduction={}, step_checks={})
    for n in ("NMM1", "NMM2"):
        tag = f"{n}/{CONDITION}/{MOTIF}/G"
        half, quarter = out[f"{n}/dt_half"], out[f"{n}/dt_quarter"]
        res["reproduction"][n] = dict(max_rel_diff_vs_original_half_step=reproduction(half, cp["refinement_runs"][tag]))
        res["step_checks"][n] = ck.compare_steps(half, quarter)
        res["runs"][f"{n}/dt_half"] = half; res["runs"][f"{n}/dt_quarter"] = quarter
        s = res["step_checks"][n]
        print(n, "repro", res["reproduction"][n], s["overall"], {k: (v["max"], v["n_assessed"], v["status"]) for k, v in s.items() if isinstance(v, dict)},
              "flag changes", len(s["flag_changed_unresolved"]), flush=True)
    res["meta"]["wall_s"] = time.time() - t0
    res["meta"]["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    json.dump(ck._clean(res), open(os.path.join(ck.OUT, "refinement_dt4.json"), "w"), indent=1, allow_nan=False)


def _model_chain(args):
    """quarter (must reproduce its cache) -> eighth; sixteenth only if eighth fails; stop after sixteenth."""
    name, m_pooled = args
    out = {}; steps = {}
    for lv in ("dt_quarter", "dt_eighth"):
        out[lv] = run_one((name, lv, m_pooled))[1]
    steps["quarter_to_eighth"] = ck.compare_steps(out["dt_quarter"], out["dt_eighth"])
    if steps["quarter_to_eighth"]["overall"] == "FAIL":
        out["dt_sixteenth"] = run_one((name, "dt_sixteenth", m_pooled))[1]
        steps["eighth_to_sixteenth"] = ck.compare_steps(out["dt_eighth"], out["dt_sixteenth"])
    return name, out, steps


def main_deep():
    ap = argparse.ArgumentParser(); ap.add_argument("--deep", action="store_true"); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    cp = json.load(open(os.path.join(ck.OUT, "checkpoint.json")))
    q = json.load(open(os.path.join(ck.OUT, "refinement_dt4.json")))
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(_model_chain, [(n, cp["calibration"][f"{n}/{CONDITION}"]["m_pooled"]) for n in ("NMM1", "NMM2")]))
    res = dict(meta=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__,
                         command="../.venv/bin/python network_refine.py --deep --workers 2 (from manuscript/code/ping)",
                         review="Kaiti on 3545226/7bb82d9, 2026-10-12 18:14",
                         sources={f: sha(os.path.join(nc.HERE, f)) for f in SOURCES + ("network_fields.py", "network_compare.py",
                                  "network_checkpoint.py", "network_refine.py", "noise_bridge_dt4.py", "hemodynamics.py", "synaptic_drive.py")},
                         previous_records=dict(checkpoint_json_sha256=sha(os.path.join(ck.OUT, "checkpoint.json")),
                                               refinement_dt4_json_sha256=sha(os.path.join(ck.OUT, "refinement_dt4.json"))),
                         bridge_suffixes=BRIDGE_SUFFIXES),
               runs={}, step_checks={}, quarter_reproduction={})
    for name, out, steps in results:
        for lv, r in out.items():
            res["runs"][f"{name}/{lv}"] = r
        res["step_checks"][name] = steps
        res["quarter_reproduction"][name] = dict(cache_reproduced_exactly=out["dt_quarter"]["cache"].get("reproduced_exactly"),
                                                 cached_sha256=out["dt_quarter"]["cache"]["sha256"],
                                                 recorded_sha256=q["runs"][f"{name}/dt_quarter"]["cache"]["sha256"])
        for st, sc in steps.items():
            print(name, st, sc["overall"], {k: (v["max"], v["n_assessed"], v["status"]) for k, v in sc.items() if isinstance(v, dict)}, flush=True)
    res["meta"]["wall_s"] = time.time() - t0
    res["meta"]["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    json.dump(ck._clean(res), open(os.path.join(ck.OUT, "refinement_dt16.json"), "w"), indent=1, allow_nan=False)


if __name__ == "__main__":
    import sys
    main_deep() if "--deep" in sys.argv else main()
