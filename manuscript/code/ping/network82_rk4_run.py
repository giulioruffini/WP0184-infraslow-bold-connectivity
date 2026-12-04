"""Production driver for one RK4 pair (alpha = 0, 3G*, IC 401) of the partial-compensation 82-region comparison.

Integration: network82_rk4.run_rk4 (classical RK4, coupling recomputed at all four stages) at 50 us (coarse, rates at
1 ms) and 25 us (fine, rates at 0.5 ms), modal coordinates at 1 ms. Analysis: network82_het.analyze_arrays unchanged,
with the fine run's recorded 25-us filter cadence and filter initialization; stop criteria network82_het.pair_outcome.
Frozen modules are imported, never modified or patched. RK4 runs have their own tags, cache folder, output folder and
explicit solver metadata; no Heun record is read for analysis, overwritten or relabeled.

Directories are explicit arguments (dict out=..., cache=...), so tests run end to end in temporary folders.
    ../.venv/bin/python network82_rk4_launch.py "<authorization text>"
"""
import json, os, time, resource, hashlib
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
import network82_het as h
import network82_rk4 as rk
import network82_auto as au
from network82_auto import ck, sha, _steps, STORE_Z, BURN, WIN, ARMS, NAME

HERE = au.HERE
DIRS = dict(out=rk.OUT, cache=os.path.join(au.ne.CACHE, "rk4_82"))
LEVELS = rk.LEVELS
SOLVER = dict(scheme="classical RK4 (Butcher 1/6, 1/3, 1/3, 1/6)", stages=4, coupling_recomputed_at_stages=4,
              fastmath=False, kernel="network82_rk4.rk4_chunk",
              filter="two-pole 5-Hz Butterworth after every accepted step, coefficients for the integration step")
PREFLIGHT_PROTOCOL = rk.PROTOCOL
# Kaiti's one-pair specification (rk4_pair_protocol.md, 48acb68); pinned, and the launch refuses without it.
RELEASE = os.path.join(au.NOTES, "2026-10-15_kaiti_autonomous82", "rk4_pair_protocol.md")
LOAD_FACTOR = 1.35          # declared prelaunch multiplier on measured integration cost (protocol)
ANALYSIS_RESERVE_H = 1.0
CAPS = dict(workers=2, storage_GB=30.0, integration_hours=3.0, elapsed_hours=3.0, finish_by="2026-10-16 08:15 CEST")
ALPHA, GTAG, IC = rk.ALPHA, rk.GTAG, rk.IC


# ------------------------------------------------------------------ identity and pins ---------
def tag(level, alpha=ALPHA, gtag=GTAG, ic=IC):
    return f"rk4_82_{NAME}_a{alpha:g}_{gtag}_ic{ic}_{level}"


def paths(level, dirs=DIRS, alpha=ALPHA, gtag=GTAG, ic=IC):
    tg = tag(level, alpha, gtag, ic)
    return {k: os.path.join(dirs["cache"], f"{tg}_{k}.npy") for k in ("r", "zp", "zc")}, os.path.join(dirs["out"], tg + ".json")


def sources():
    s = h.sources()
    for f in ("network82_rk4.py", "network82_rk4_run.py"):
        s[f] = sha(os.path.join(HERE, f))
    return s


def inputs():
    inp = h.pins()["inputs"]
    inp["rk4_preflight_protocol"] = sha(PREFLIGHT_PROTOCOL)
    inp["rk4_pair_protocol"] = sha(RELEASE) if os.path.exists(RELEASE) else None
    return inp


def pins(alpha=ALPHA, gtag=GTAG, ic=IC):
    return dict(sources=sources(), inputs=inputs(), setup={f"a{alpha:g}/{gtag}/ic{ic}": h.setup_pin(alpha, gtag, ic)})


def check_pins(launch, alpha=ALPHA, gtag=GTAG, ic=IC):
    """Sources, inputs, setup and the launch wrapper's bytes (path relative to HERE) must equal the launch pins."""
    now = pins(alpha, gtag, ic)
    bad = [f"{g}/{k}" for g in ("sources", "inputs", "setup") for k in sorted(set(now[g]) | set(launch.get(g, {})))
           if now[g].get(k) != launch.get(g, {}).get(k)]
    wr = launch.get("wrapper") or {}
    wp = os.path.join(HERE, wr.get("path", ""))
    if not wr.get("path") or not os.path.isfile(wp) or sha(wp) != wr.get("sha256"):
        bad.append(f"wrapper/{wr.get('path')}")
    if bad:
        raise RuntimeError(f"pinned sources, inputs or setup changed since launch: {bad}")


def identity(level, burn=BURN, win=WIN, alpha=ALPHA, gtag=GTAG, ic=IC):
    lv = LEVELS[level]
    return dict(model=NAME, alpha=alpha, coupling=gtag, G=au.GS[gtag], p0=au.PAR, m=au.M_POOLED, ic=ic, level=level, solver=SOLVER,
                dt_s=lv["dt_s"], filter_cadence_s=lv["dt_s"], store_rate_s=lv["store_r"], store_modal_s=STORE_Z, burn_s=burn,
                window_s=win, arms=list(ARMS), time_axis=au.TIME_META, sc_sha256=au.n82.SC_SHA256, labels_sha256=au.n82.LABELS_SHA256)


def expected_arrays(level, burn=BURN, win=WIN, N=82):
    T = burn + 2 * win
    return dict(r=([2, N, _steps(T, LEVELS[level]["store_r"])], "float64"), zp=([N, _steps(T, STORE_Z)], "complex128"),
                zc=([N, _steps(T, STORE_Z)], "complex128"))


def run_bytes(burn=BURN, win=WIN, N=82):
    return {lv: sum(int(np.prod(s)) * (8 if d == "float64" else 16) for s, d in expected_arrays(lv, burn, win, N).values()) for lv in LEVELS}


# ------------------------------------------------------------------ integration ---------------
def integrate(level, launch, dirs=DIRS, burn=BURN, win=WIN):
    os.makedirs(dirs["cache"], exist_ok=True); os.makedirs(dirs["out"], exist_ok=True)
    arr, side = paths(level, dirs)
    if any(os.path.exists(p) for p in list(arr.values()) + [side]):
        raise RuntimeError(f"refusing to overwrite {tag(level)}")
    check_pins(launch)
    lv = LEVELS[level]
    R, Rs, net, rcsr, prov = h.setup(au.GS[GTAG], ALPHA)
    init = h.initial_conditions(R, Rs, net, IC)
    N = net["N"]; ident = identity(level, burn, win)
    shapes = {k: v[0] for k, v in expected_arrays(level, burn, win, N).items()}
    t0 = time.time()
    try:
        mm = dict(r=np.lib.format.open_memmap(arr["r"], "w+", np.float64, tuple(shapes["r"])),
                  zp=np.lib.format.open_memmap(arr["zp"], "w+", np.complex128, tuple(shapes["zp"])),
                  zc=np.lib.format.open_memmap(arr["zc"], "w+", np.complex128, tuple(shapes["zc"])))
        def sink(kind, start, block):
            mm[kind][..., start:start + block.shape[-1]] = block
        o = rk.run_rk4(R, Rs, net, rcsr, lv["dt_s"], burn, win, init, lv["store_r"], STORE_Z, sink)
        for v in mm.values():
            v.flush()
        del mm
    except Exception as e:
        json.dump(ck._clean(dict(tag=tag(level), status="failed", error=repr(e), identity=ident, launch=launch, elapsed_s=time.time() - t0,
                                 allocated_bytes=sum(os.path.getsize(p) for p in arr.values() if os.path.exists(p)),
                                 note="partial arrays are not valid data; no automatic restart")), open(side, "w"), indent=1)
        raise
    caches = {k: dict(path=os.path.relpath(p, HERE), sha256=sha(p), bytes=os.path.getsize(p)) for k, p in arr.items()}
    meta = dict(tag=tag(level), status="complete", identity=ident, launch=launch, structure=prov, wall_s=time.time() - t0, caches=caches,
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


def load(level, dirs=DIRS, burn=BURN, win=WIN, block=1_000_000):
    """Status, pins, identity (including solver), reduction, initial state, filter coefficients for the recorded step,
    expected shapes and dtypes, path, size, hash and a chunked finiteness scan."""
    arr, side = paths(level, dirs)
    meta = json.load(open(side))
    if meta.get("status") != "complete":
        raise RuntimeError(f"{meta['tag']}: status {meta.get('status')!r}")
    check_pins(meta["launch"])
    if not au._same(meta["identity"], identity(level, burn, win)):
        raise RuntimeError(f"{meta['tag']}: identity differs from the specified setting")
    if not np.array_equal(np.array(meta["filter_coefficients"]), au.nc.butter2_lowpass(au.nc.AA_CUTOFF_HZ, LEVELS[level]["dt_s"])):
        raise RuntimeError(f"{meta['tag']}: filter coefficients do not match the recorded step")
    R, Rs, net, _, _ = h.setup(au.GS[GTAG], ALPHA)
    if not au._same(meta["reduction"], h.reduction_record(R, Rs, net)):
        raise RuntimeError(f"{meta['tag']}: reduction differs from the intended setup")
    init = h.initial_conditions(R, Rs, net, IC)
    if not (np.array_equal(np.array(meta["initial"]["x"]), init["x"]) and np.array_equal(np.array([complex(*c) for c in meta["initial"]["z"]]), init["z"])):
        raise RuntimeError(f"{meta['tag']}: initial state differs")
    fi = meta["filter_initialization"]                    # feeds the processed-constant control (E_const)
    if not (np.array_equal(np.array(fi["PING"]), au.nfd.rate_observation(net, np.array(init["x"]))) and
            np.array_equal(np.array(fi["SL"]), np.array([S["r0"] for S in Rs]))):
        raise RuntimeError(f"{meta['tag']}: filter initialization differs from the initial PING rate and per-node r0")
    out = {}
    for k, (shape, dtype) in expected_arrays(level, burn, win, net["N"]).items():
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


# ------------------------------------------------------------------ analysis ------------------
def analyze_pair(dirs=DIRS, burn=BURN, win=WIN, inj=True):
    (ac, mc), (af, mf) = load("coarse", dirs, burn, win), load("fine", dirs, burn, win)
    check_pins(mc["launch"]); check_pins(mf["launch"])
    R, Rs, net, _, _ = h.setup(au.GS[GTAG], ALPHA)
    t0 = time.time()
    fm = dict(dt_s=mf["identity"]["filter_cadence_s"], filter_initialization=mf["filter_initialization"],
              window_sender_means=mf["window_sender_means"])
    res = h.analyze_arrays(R, Rs, net, ac["r"], af["r"], dict(PING=ac["zp"], SL=ac["zc"]), dict(PING=af["zp"], SL=af["zc"]), fm, burn, win, inj)
    rng_ = {lv: dict(negative=np.array(m_["raw_negative_count"]).sum(1).tolist(), above_max=np.array(m_["raw_above_max_count"]).sum(1).tolist(),
                     min=np.array(m_["raw_rate_min"]).min(1).tolist(), max=np.array(m_["raw_rate_max"]).max(1).tolist()) for lv, m_ in (("coarse", mc), ("fine", mf))}
    res["physical"] = dict(arms=list(ARMS), raw_range=rng_, bound_per_s=[0.0, mf["rate_max_bound"]],
                           range_failure_count=int(sum(sum(v["negative"]) + sum(v["above_max"]) for v in rng_.values())))
    res.update(alpha=ALPHA, coupling=GTAG, ic=IC, solver=SOLVER, filter_cadence_s=dict(coarse=mc["identity"]["filter_cadence_s"], fine=fm["dt_s"]),
               reduction=mc["reduction"], analysis_sources=sources(), runs=dict(coarse=mc["tag"], fine=mf["tag"]),
               analysis_s=time.time() - t0, peak_rss_MB_analysis=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    json.dump(ck._clean(res), open(os.path.join(dirs["out"], f"analysis_rk4_a{ALPHA:g}_{GTAG}_ic{IC}.json"), "w"), indent=1, allow_nan=False)
    return res


# ------------------------------------------------------------------ one pair ------------------
def _job(args):
    level, launch, dirs, burn, win = args
    return integrate(level, launch, dirs, burn, win)["wall_s"]


def _analysis_job(args):
    dirs, burn, win, inj = args
    res = analyze_pair(dirs, burn, win, inj)
    return dict(overall={w: s["overall"] for w, s in res["step_comparison"].items()}, stop_reasons=h.pair_outcome(res))


def forecast(us_per_step, analysis_h=ANALYSIS_RESERVE_H, now=None, burn=BURN, win=WIN, caps=CAPS, load=LOAD_FACTOR):
    """Measured cost per step times the declared load factor; elapsed = slower run + analysis reserve."""
    T = burn + 2 * win; now = time.time() if now is None else now
    meas = {lv: us_per_step[lv] * 1e-6 * _steps(T, LEVELS[lv]["dt_s"]) / 3600 for lv in LEVELS}
    est = {lv: load * v for lv, v in meas.items()}
    el = max(est.values()) + analysis_h
    finish = now + el * 3600
    limit = time.mktime(time.strptime(caps["finish_by"].rsplit(" ", 1)[0], "%Y-%m-%d %H:%M"))
    ok = sum(est.values()) <= caps["integration_hours"] and el <= caps["elapsed_hours"] and finish <= limit \
        and sum(run_bytes(burn, win).values()) <= caps["storage_GB"] * 1e9
    return dict(measured_integration_h=meas, load_factor=load, integration_h=sum(est.values()), analysis_reserve_h=analysis_h,
                storage_GB=sum(run_bytes(burn, win).values()) / 1e9, elapsed_h=el, finish=time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(finish)), ok=bool(ok))


def main_pair(us_per_step, authorization, wrapper, dirs=DIRS, burn=BURN, win=WIN, inj=True, caps=CAPS, require_release=True):
    """Coarse and fine concurrently in a spawn pool of caps['workers'], then the analysis and the stop criteria. Each
    event's time is taken after the event has happened. Refuses an existing log, a dirty tree, a missing release
    note, or a forecast that breaks a cap; enforces the elapsed cap before the analysis."""
    os.makedirs(dirs["out"], exist_ok=True)
    logp = os.path.join(dirs["out"], f"rk4_82_a{ALPHA:g}_{GTAG}_ic{IC}_log.json")
    if os.path.exists(logp):
        raise SystemExit("refusing to overwrite the pair log")
    if require_release and not os.path.exists(RELEASE):
        raise SystemExit(f"no production release note at {RELEASE}")
    fc = forecast(us_per_step, burn=burn, win=win, caps=caps)
    launch = dict(au.launch_record(), **pins(), workers=caps["workers"], caps=caps, forecast=fc, worker_authorization=authorization,
                  pair=dict(alpha=ALPHA, coupling=GTAG, ic=IC), solver=SOLVER, wrapper=wrapper)
    launch.pop("order", None)
    if require_release and not launch["ping_tree_clean"]:
        raise SystemExit("launch requires a clean committed ping tree")
    if not fc["ok"]:
        json.dump(dict(launch=launch, log=[dict(t=time.strftime("%H:%M:%S"), event="forecast breaks a cap; not launched")]), open(logp, "w"), indent=1, default=str)
        raise SystemExit(f"forecast breaks a cap: {fc}")
    log = [dict(t=time.strftime("%H:%M:%S"), event="launched pair", alpha=ALPHA, coupling=GTAG, ic=IC)]
    totals = dict(integration_seconds=0.0, bytes=0, completed=0, failed=0)
    def save():
        json.dump(dict(launch=launch, log=log, totals=dict(totals, integration_hours=totals["integration_seconds"] / 3600,
                                                          storage_GB=totals["bytes"] / 1e9)), open(logp, "w"), indent=1, default=str)
    def account(lv):
        side = paths(lv, dirs)[1]
        if os.path.exists(side):
            m_ = json.load(open(side))
            totals["integration_seconds"] += m_.get("wall_s", m_.get("elapsed_s", 0.0))
            totals["bytes"] += sum(c["bytes"] for c in m_["caches"].values()) if "caches" in m_ else m_.get("allocated_bytes", 0)
    t_launch = time.time()
    save()
    with ProcessPoolExecutor(caps["workers"], mp_context=mp.get_context("spawn")) as ex:
        futs = {lv: ex.submit(_job, (lv, launch, dirs, burn, win)) for lv in LEVELS}
        ok = True
        for lv, fu in futs.items():
            try:
                sec = fu.result()
                log.append(dict(t=time.strftime("%H:%M:%S"), event="completed", level=lv, seconds=sec)); totals["completed"] += 1
            except Exception as e:
                ok = False; totals["failed"] += 1; log.append(dict(t=time.strftime("%H:%M:%S"), event="failed", level=lv, error=repr(e)))
            account(lv)
            save()
        el = (time.time() - t_launch) / 3600
        if ok and (totals["bytes"] > caps["storage_GB"] * 1e9 or totals["integration_seconds"] > caps["integration_hours"] * 3600
                   or el > caps["elapsed_hours"]):
            ok = False; log.append(dict(t=time.strftime("%H:%M:%S"), event="cap exceeded after integration; analysis not run",
                                        totals=dict(totals), elapsed_hours=el))
        if ok:
            try:
                out = ex.submit(_analysis_job, (dirs, burn, win, inj)).result()
                log.append(dict(t=time.strftime("%H:%M:%S"), event="pair checks", **out))
            except Exception as e:
                log.append(dict(t=time.strftime("%H:%M:%S"), event="analysis failed", error=repr(e)))
        log.append(dict(t=time.strftime("%H:%M:%S"), event="finished", elapsed_hours=(time.time() - t_launch) / 3600))
        save()
    return logp
