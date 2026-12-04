"""One 12.5-us RK4 trajectory (alpha = 0, 3G*, IC 401) compared with the saved 25-us RK4 record (rk4_refinement_protocol.md).

Integration: network82_rk4.run_rk4 unchanged at 12.5 us, rates at 0.5 ms, modal coordinates at 1 ms, accepted-step 5-Hz
filter with 12.5-us coefficients. Reference: the completed 25-us record, validated by network82_rk4_run.load('fine')
(original launch pins, identity, hashes, initial and filter states) and pinned here by sidecar and cache hashes. Analysis:
network82_het.analyze_arrays and pair_outcome unchanged, with roles
    coarse input = 25-us reference rates decimated [..., 1::2] to the 1-ms grid, its 1-ms modal coordinates;
    fine input   = 12.5-us rates at 0.5 ms, its 1-ms modal coordinates, its 12.5-us filter metadata.
The old sidecar is read, never rewritten or relabeled. Frozen modules are imported, never modified or patched.
Directories are explicit arguments, so tests run end to end in temporary folders.
    ../.venv/bin/python network82_rk4_refine_launch.py "<authorization text>"
"""
import json, os, time, resource
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import network82_het as h
import network82_rk4 as rk
import network82_rk4_run as rr
import network82_auto as au
from network82_auto import ck, sha, _steps, STORE_Z, BURN, WIN, ARMS, NAME

HERE = au.HERE
LEVEL = "fine12p5us"
NEW = dict(dt_s=1.25e-5, store_r=5e-4)
REF_LEVEL = "fine"                                   # the 25-us record of the completed RK4 pair
DIRS = dict(out=os.path.join(rk.OUT, "refine"), cache=os.path.join(au.ne.CACHE, "rk4_82_refine"))
REF_DIRS = rr.DIRS
RELEASE = os.path.join(au.NOTES, "2026-10-15_kaiti_autonomous82", "rk4_refinement_protocol.md")
LOAD_FACTOR = 1.35
ANALYSIS_RESERVE_H = 1.0
CAPS = dict(workers=1, project_workers=2, storage_GB=18.0, integration_hours=2.25, elapsed_hours=3.25,
            finish_by="2026-10-16 07:15 CEST")
ALPHA, GTAG, IC = rr.ALPHA, rr.GTAG, rr.IC
ROLES = dict(coarse=dict(record="25-us RK4 fine record of the completed pair", rate_input="r[..., 1::2] (0.5 ms -> 1 ms)",
                         modal_input="zp, zc at 1 ms"),
             fine=dict(record="new 12.5-us RK4 record", rate_input="r at 0.5 ms", modal_input="zp, zc at 1 ms",
                       metadata="12.5-us filter cadence, filter initialization and sender means"))


# ------------------------------------------------------------------ identity and pins ---------
def tag():
    return f"rk4_82_{NAME}_a{ALPHA:g}_{GTAG}_ic{IC}_dt12p5us"


def paths(dirs=DIRS):
    tg = tag()
    return {k: os.path.join(dirs["cache"], f"{tg}_{k}.npy") for k in ("r", "zp", "zc")}, os.path.join(dirs["out"], tg + ".json")


def reference_pin(ref_dirs=REF_DIRS):
    """Hashes of the reference sidecar (bytes) and the cache hashes it records."""
    side = rr.paths(REF_LEVEL, ref_dirs)[1]
    m = json.load(open(side))
    return dict(tag=m["tag"], sidecar=os.path.relpath(side, HERE), sidecar_sha256=sha(side),
                caches={k: c["sha256"] for k, c in m["caches"].items()})


def sources():
    s = rr.sources()
    s["network82_rk4_refine.py"] = sha(os.path.join(HERE, "network82_rk4_refine.py"))
    return s


def pins(ref_dirs=REF_DIRS):
    p = rr.pins()
    p["sources"] = sources()
    p["inputs"]["rk4_refinement_protocol"] = sha(RELEASE) if os.path.exists(RELEASE) else None
    p["reference"] = reference_pin(ref_dirs)
    return p


def check_pins(launch, ref_dirs=REF_DIRS):
    """Sources, inputs, setup, the reference record and the launch wrapper's bytes must equal the launch pins."""
    now = pins(ref_dirs)
    bad = [f"{g}/{k}" for g in ("sources", "inputs", "setup") for k in sorted(set(now[g]) | set(launch.get(g, {})))
           if now[g].get(k) != launch.get(g, {}).get(k)]
    if now["reference"] != launch.get("reference"):
        bad.append("reference")
    wr = launch.get("wrapper") or {}
    wp = os.path.join(HERE, wr.get("path", ""))
    if not wr.get("path") or not os.path.isfile(wp) or sha(wp) != wr.get("sha256"):
        bad.append(f"wrapper/{wr.get('path')}")
    if bad:
        raise RuntimeError(f"pinned sources, inputs, setup or reference changed since launch: {bad}")


def identity(burn=BURN, win=WIN):
    return dict(model=NAME, alpha=ALPHA, coupling=GTAG, G=au.GS[GTAG], p0=au.PAR, m=au.M_POOLED, ic=IC, level=LEVEL, solver=rr.SOLVER,
                dt_s=NEW["dt_s"], filter_cadence_s=NEW["dt_s"], store_rate_s=NEW["store_r"], store_modal_s=STORE_Z, burn_s=burn,
                window_s=win, arms=list(ARMS), time_axis=au.TIME_META, sc_sha256=au.n82.SC_SHA256, labels_sha256=au.n82.LABELS_SHA256,
                role="fine input of the refinement comparison against the 25-us record")


def expected_arrays(burn=BURN, win=WIN, N=82):
    T = burn + 2 * win
    return dict(r=([2, N, _steps(T, NEW["store_r"])], "float64"), zp=([N, _steps(T, STORE_Z)], "complex128"),
                zc=([N, _steps(T, STORE_Z)], "complex128"))


def run_bytes(burn=BURN, win=WIN, N=82):
    return sum(int(np.prod(s)) * (8 if d == "float64" else 16) for s, d in expected_arrays(burn, win, N).values())


# ------------------------------------------------------------------ integration ---------------
def integrate(launch, dirs=DIRS, ref_dirs=REF_DIRS, burn=BURN, win=WIN):
    os.makedirs(dirs["cache"], exist_ok=True); os.makedirs(dirs["out"], exist_ok=True)
    arr, side = paths(dirs)
    if any(os.path.exists(p) for p in list(arr.values()) + [side]):
        raise RuntimeError(f"refusing to overwrite {tag()}")
    check_pins(launch, ref_dirs)
    R, Rs, net, rcsr, prov = h.setup(au.GS[GTAG], ALPHA)
    init = h.initial_conditions(R, Rs, net, IC)
    N = net["N"]; ident = identity(burn, win)
    shapes = {k: v[0] for k, v in expected_arrays(burn, win, N).items()}
    t0 = time.time()
    try:
        mm = dict(r=np.lib.format.open_memmap(arr["r"], "w+", np.float64, tuple(shapes["r"])),
                  zp=np.lib.format.open_memmap(arr["zp"], "w+", np.complex128, tuple(shapes["zp"])),
                  zc=np.lib.format.open_memmap(arr["zc"], "w+", np.complex128, tuple(shapes["zc"])))
        def sink(kind, start, block):
            mm[kind][..., start:start + block.shape[-1]] = block
        o = rk.run_rk4(R, Rs, net, rcsr, NEW["dt_s"], burn, win, init, NEW["store_r"], STORE_Z, sink)
        for v in mm.values():
            v.flush()
        del mm
    except Exception as e:
        json.dump(ck._clean(dict(tag=tag(), status="failed", error=repr(e), identity=ident, launch=launch, elapsed_s=time.time() - t0,
                                 allocated_bytes=sum(os.path.getsize(p) for p in arr.values() if os.path.exists(p)),
                                 note="partial arrays are not valid data; no automatic restart")), open(side, "w"), indent=1)
        raise
    caches = {k: dict(path=os.path.relpath(p, HERE), sha256=sha(p), bytes=os.path.getsize(p)) for k, p in arr.items()}
    meta = dict(tag=tag(), status="complete", identity=ident, launch=launch, structure=prov, wall_s=time.time() - t0, caches=caches,
                reduction=h.reduction_record(R, Rs, net), shapes=shapes, filter_coefficients=np.asarray(o["filter_coef"]).tolist(),
                initial=dict(x=np.asarray(init["x"]).tolist(), z=[[c.real, c.imag] for c in init["z"]], phases=init["phases"],
                             radii_over_R=init["radii_over_R"], R_cycle=init["R_cycle"]),
                window_sender_means=dict(PING=o["window_sender_means"][:, 0].tolist(), SL=o["window_sender_means"][:, 1].tolist()),
                raw_rate_min=o["raw_rate_min"].tolist(), raw_rate_max=o["raw_rate_max"].tolist(),
                raw_negative_count=o["raw_negative_count"].tolist(), raw_above_max_count=o["raw_above_max_count"].tolist(),
                rate_max_bound=o["rate_max_bound"], filter_initialization=o["filter_init"],
                final_state=dict(x=o["final"]["x"].tolist(), z=[[c.real, c.imag] for c in o["final"]["z"]]),
                peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    json.dump(ck._clean(meta), open(side, "w"), indent=1, allow_nan=False)
    return meta


def load(dirs=DIRS, ref_dirs=REF_DIRS, burn=BURN, win=WIN, block=1_000_000):
    """The new record: status, pins, identity, filter coefficients for 12.5 us, reduction, initial state, exact filter
    initialization, shapes, dtypes, path, size, hash and a chunked finiteness scan."""
    arr, side = paths(dirs)
    meta = json.load(open(side))
    if meta.get("status") != "complete":
        raise RuntimeError(f"{meta['tag']}: status {meta.get('status')!r}")
    check_pins(meta["launch"], ref_dirs)
    if not au._same(meta["identity"], identity(burn, win)):
        raise RuntimeError(f"{meta['tag']}: identity differs from the specified setting")
    if not np.array_equal(np.array(meta["filter_coefficients"]), au.nc.butter2_lowpass(au.nc.AA_CUTOFF_HZ, NEW["dt_s"])):
        raise RuntimeError(f"{meta['tag']}: filter coefficients do not match the recorded step")
    R, Rs, net, _, _ = h.setup(au.GS[GTAG], ALPHA)
    if not au._same(meta["reduction"], h.reduction_record(R, Rs, net)):
        raise RuntimeError(f"{meta['tag']}: reduction differs from the intended setup")
    init = h.initial_conditions(R, Rs, net, IC)
    if not (np.array_equal(np.array(meta["initial"]["x"]), init["x"]) and np.array_equal(np.array([complex(*c) for c in meta["initial"]["z"]]), init["z"])):
        raise RuntimeError(f"{meta['tag']}: initial state differs")
    fi = meta["filter_initialization"]
    if not (np.array_equal(np.array(fi["PING"]), au.nfd.rate_observation(net, np.array(init["x"]))) and
            np.array_equal(np.array(fi["SL"]), np.array([S["r0"] for S in Rs]))):
        raise RuntimeError(f"{meta['tag']}: filter initialization differs from the initial PING rate and per-node r0")
    out = {}
    for k, (shape, dtype) in expected_arrays(burn, win, net["N"]).items():
        p = arr[k]; c = meta["caches"][k]
        if meta["shapes"][k] != shape or os.path.relpath(p, HERE) != c["path"] or os.path.getsize(p) != c["bytes"] or sha(p) != c["sha256"]:
            raise RuntimeError(f"{meta['tag']}: {k} shape, path, size or hash mismatch")
        a = np.load(p, mmap_mode="r")
        if list(a.shape) != shape or str(a.dtype) != dtype:
            raise RuntimeError(f"{meta['tag']}: {k} array {a.shape} {a.dtype}, expected {shape} {dtype}")
        for s0 in range(0, a.shape[-1], block):
            if not np.all(np.isfinite(a[..., s0:s0 + block])):
                raise RuntimeError(f"{meta['tag']}: {k} not finite near sample {s0}")
        out[k] = a
    return out, meta


def load_reference(launch, ref_dirs=REF_DIRS, burn=BURN, win=WIN):
    """rr.load('fine') with its original launch pins, then the reference pin of this launch; the coarse 1-ms rate input
    is the reference 0.5-ms rate array decimated [..., 1::2] (t = 1, 2, ... ms)."""
    a, m = rr.load(REF_LEVEL, ref_dirs, burn, win)
    if reference_pin(ref_dirs) != launch["reference"]:
        raise RuntimeError("reference record differs from the launch pin")
    if m["identity"]["dt_s"] != 2 * NEW["dt_s"] or m["identity"]["store_rate_s"] != NEW["store_r"]:
        raise RuntimeError("reference is not the 25-us record with 0.5-ms rates")
    r1 = a["r"][..., 1::2]
    if r1.shape[-1] != _steps(burn + 2 * win, 1e-3) or a["zp"].shape[-1] != r1.shape[-1]:
        raise RuntimeError(f"decimated reference grid {r1.shape} does not match the 1-ms grid")
    return dict(r=r1, zp=a["zp"], zc=a["zc"]), m


# ------------------------------------------------------------------ analysis ------------------
def analyze(dirs=DIRS, ref_dirs=REF_DIRS, burn=BURN, win=WIN, inj=True, label=None):
    (af, mf) = load(dirs, ref_dirs, burn, win)
    ac, mc = load_reference(mf["launch"], ref_dirs, burn, win)
    R, Rs, net, _, _ = h.setup(au.GS[GTAG], ALPHA)
    t0 = time.time()
    fm = dict(dt_s=mf["identity"]["filter_cadence_s"], filter_initialization=mf["filter_initialization"],
              window_sender_means=mf["window_sender_means"])
    res = h.analyze_arrays(R, Rs, net, ac["r"], af["r"], dict(PING=ac["zp"], SL=ac["zc"]), dict(PING=af["zp"], SL=af["zc"]), fm, burn, win, inj)
    rng_ = {lv: dict(negative=np.array(m_["raw_negative_count"]).sum(1).tolist(), above_max=np.array(m_["raw_above_max_count"]).sum(1).tolist(),
                     min=np.array(m_["raw_rate_min"]).min(1).tolist(), max=np.array(m_["raw_rate_max"]).max(1).tolist()) for lv, m_ in (("coarse", mc), ("fine", mf))}
    res["physical"] = dict(arms=list(ARMS), raw_range=rng_, bound_per_s=[0.0, mf["rate_max_bound"]],
                           range_failure_count=int(sum(sum(v["negative"]) + sum(v["above_max"]) for v in rng_.values())))
    res.update(alpha=ALPHA, coupling=GTAG, ic=IC, solver=rr.SOLVER, roles=ROLES,
               dt_s=dict(coarse=mc["identity"]["dt_s"], fine=mf["identity"]["dt_s"]),
               filter_cadence_s=dict(coarse=mc["identity"]["filter_cadence_s"], fine=fm["dt_s"]), reference=mf["launch"]["reference"],
               reduction=mf["reduction"], analysis_sources=sources(), runs=dict(coarse=mc["tag"], fine=mf["tag"]),
               analysis_s=time.time() - t0, peak_rss_MB_analysis=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    if label:
        res["label"] = label
    json.dump(ck._clean(res), open(os.path.join(dirs["out"], f"analysis_rk4_refine_a{ALPHA:g}_{GTAG}_ic{IC}.json"), "w"), indent=1, allow_nan=False)
    return res


# ------------------------------------------------------------------ one run -------------------
def _job(args):
    launch, dirs, ref_dirs, burn, win = args
    return integrate(launch, dirs, ref_dirs, burn, win)["wall_s"]


def _analysis_job(args):
    dirs, ref_dirs, burn, win, inj, label = args
    res = analyze(dirs, ref_dirs, burn, win, inj, label)
    return dict(overall={w: s["overall"] for w, s in res["step_comparison"].items()}, stop_reasons=h.pair_outcome(res))


def forecast(ref_wall_s, analysis_h=ANALYSIS_RESERVE_H, now=None, burn=BURN, win=WIN, caps=CAPS, load=LOAD_FACTOR):
    """Twice the completed 25-us integration time times the declared load factor, plus the analysis reserve."""
    now = time.time() if now is None else now
    integ = load * 2 * ref_wall_s / 3600
    el = integ + analysis_h; finish = now + el * 3600
    limit = time.mktime(time.strptime(caps["finish_by"].rsplit(" ", 1)[0], "%Y-%m-%d %H:%M"))
    ok = integ <= caps["integration_hours"] and el <= caps["elapsed_hours"] and finish <= limit and run_bytes(burn, win) <= caps["storage_GB"] * 1e9
    return dict(reference_wall_s=ref_wall_s, load_factor=load, integration_h=integ, analysis_reserve_h=analysis_h,
                storage_GB=run_bytes(burn, win) / 1e9, elapsed_h=el, finish=time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(finish)), ok=bool(ok))


def main(authorization, wrapper, dirs=DIRS, ref_dirs=REF_DIRS, burn=BURN, win=WIN, inj=True, caps=CAPS, require_release=True, label=None):
    """The 12.5-us integration on one spawned worker, then the analysis on the same worker. Refuses an existing log, a
    dirty tree or missing release note (production), or a forecast that breaks a cap; enforces caps before the analysis."""
    os.makedirs(dirs["out"], exist_ok=True)
    logp = os.path.join(dirs["out"], f"{tag()}_log.json")
    if os.path.exists(logp):
        raise SystemExit("refusing to overwrite the refinement log")
    if require_release and not os.path.exists(RELEASE):
        raise SystemExit(f"no release note at {RELEASE}")
    ref_wall = json.load(open(rr.paths(REF_LEVEL, ref_dirs)[1]))["wall_s"]
    fc = forecast(ref_wall, burn=burn, win=win, caps=caps)
    launch = dict(au.launch_record(), **pins(ref_dirs), workers=caps["workers"], caps=caps, forecast=fc, worker_authorization=authorization,
                  pair=dict(alpha=ALPHA, coupling=GTAG, ic=IC), solver=rr.SOLVER, roles=ROLES, new_level=dict(NEW, level=LEVEL), wrapper=wrapper)
    launch.pop("order", None)
    if require_release and not launch["ping_tree_clean"]:
        raise SystemExit("launch requires a clean committed ping tree")
    if not fc["ok"]:
        json.dump(dict(launch=launch, log=[dict(t=time.strftime("%H:%M:%S"), event="forecast breaks a cap; not launched")]), open(logp, "w"), indent=1, default=str)
        raise SystemExit(f"forecast breaks a cap: {fc}")
    log = [dict(t=time.strftime("%H:%M:%S"), event="launched refinement", alpha=ALPHA, coupling=GTAG, ic=IC, dt_s=NEW["dt_s"])]
    totals = dict(integration_seconds=0.0, bytes=0, completed=0, failed=0)
    def save():
        json.dump(dict(launch=launch, log=log, totals=dict(totals, integration_hours=totals["integration_seconds"] / 3600,
                                                          storage_GB=totals["bytes"] / 1e9)), open(logp, "w"), indent=1, default=str)
    t_launch = time.time()
    save()
    with ProcessPoolExecutor(caps["workers"], mp_context=mp.get_context("spawn")) as ex:
        ok = True
        try:
            sec = ex.submit(_job, (launch, dirs, ref_dirs, burn, win)).result()
            log.append(dict(t=time.strftime("%H:%M:%S"), event="completed", level=LEVEL, seconds=sec)); totals["completed"] += 1
        except Exception as e:
            ok = False; totals["failed"] += 1; log.append(dict(t=time.strftime("%H:%M:%S"), event="failed", level=LEVEL, error=repr(e)))
        side = paths(dirs)[1]
        if os.path.exists(side):
            m_ = json.load(open(side))
            totals["integration_seconds"] += m_.get("wall_s", m_.get("elapsed_s", 0.0))
            totals["bytes"] += sum(c["bytes"] for c in m_["caches"].values()) if "caches" in m_ else m_.get("allocated_bytes", 0)
        save()
        el = (time.time() - t_launch) / 3600
        if ok and (totals["bytes"] > caps["storage_GB"] * 1e9 or totals["integration_seconds"] > caps["integration_hours"] * 3600
                   or el > caps["elapsed_hours"]):
            ok = False; log.append(dict(t=time.strftime("%H:%M:%S"), event="cap exceeded after integration; analysis not run",
                                        totals=dict(totals), elapsed_hours=el))
        if ok:
            try:
                out = ex.submit(_analysis_job, (dirs, ref_dirs, burn, win, inj, label)).result()
                log.append(dict(t=time.strftime("%H:%M:%S"), event="refinement checks", **out))
            except Exception as e:
                log.append(dict(t=time.strftime("%H:%M:%S"), event="analysis failed", error=repr(e)))
        log.append(dict(t=time.strftime("%H:%M:%S"), event="finished", elapsed_hours=(time.time() - t_launch) / 3600))
        save()
    return logp
