"""82-region fixed point with noise, full-duration batch (release notes/2026-10-13_kaiti_replay/pilot82_run_release.md,
19aa0e8).

Eight integrations: NMM1 and NMM2, G* and G_hi = 0.8 G_crit (network82.couplings), each at its coarse and fine step
(NMM1 10 / 5 microseconds, NMM2 5 / 2.5), 100 s burn-in + 1000 s retained, replica 401 node-wise streams
[20261012, model_id, 0, node, 401, 73] drawn at the fine step and summed in adjacent pairs for the coarse run, the same
streams at both couplings. PING and the coupled Jacobian arm share every increment. Four filtered channels at 1 ms:
PING rate, Jacobian rate through the first-order map (Jlin) and the original map (Jnl), direct input.

Each run writes its cache (.npy, memory-mappable, refuses overwrite) and a hashed sidecar with the accumulators before
analysis; the analysis reloads the cache read-only, validates identity and hash, and processes one arm at a time from
band Fourier coefficients. Caps: two workers, 24 GB of new caches, 18 summed integration wall-hours, 10 elapsed hours.

    ../.venv/bin/python network82_run.py run
"""
import argparse, json, os, platform, resource, subprocess, time
from concurrent.futures import ProcessPoolExecutor, FIRST_COMPLETED, wait
import numpy as np
import numba, scipy
import nodes, noise_compare as nc, noise_ensemble as ne, network_fields as nfd, network_compare as nk
import network_checkpoint as ck, network82 as n82, hemodynamics as hd, synaptic_drive as sd
from noise_refine import sha, SOURCES

OUT = n82.OUT
RUNS = os.path.join(OUT, "runs")
BURN, RET = 100.0, 1000.0
BAND = (0.01, 0.1)
ARMS = ("PING", "Jlin", "Jnl")
REPLICA = 401
LEVELS = ("coarse", "fine")
CAPS = dict(workers=2, cache_GB=24.0, integration_hours=18.0, elapsed_hours=10.0)


def jobs():
    """High-coupling pairs first."""
    out = []
    for gname in ("G_hi", "G*"):
        for name in ("NMM1", "NMM2"):
            for level in LEVELS:
                out.append((name, gname, level))
    return out


def tag(name, gname, level):
    return f"network82_{name}_{'Ghi' if gname == 'G_hi' else 'Gstar'}_{level}"


def sources():
    return n82.sources() | {"network82_run.py": sha(os.path.join(n82.HERE, "network82_run.py"))}


def identity(name, gname, level, burn=BURN, ret=RET):
    G = n82.couplings(name)[gname]
    dt_c, dt_f = n82.STEPS[name]
    return dict(model=name, coupling=gname, G=G, level=level, dt_s=dt_c if level == "coarse" else dt_f, burn_s=burn,
                retained_s=ret, store_s=nk.STORE_S, condition=n82.CONDITION, replica=REPLICA,
                streams=f"[20261012, {nc.MODEL_ID[name]}, 0, node, {REPLICA}, 73], node = 0..81",
                increment_variance_s=dt_f, agg=2 if level == "coarse" else 1)


EST_HOURS_1100 = {("NMM1", "coarse"): 0.91, ("NMM1", "fine"): 1.78, ("NMM2", "coarse"): 1.33, ("NMM2", "fine"): 2.52}   # timing82


def check_pins(launch):
    """Current sources and setup inputs must equal those pinned at launch."""
    now, hs = sources(), n82.setup_hashes()
    bad = sorted(k for k in set(now) | set(launch["sources"]) if now.get(k) != launch["sources"].get(k))
    bad += sorted(f"setup:{k}" for k in set(hs) | set(launch["setup_hashes"]) if hs.get(k) != launch["setup_hashes"].get(k))
    if bad:
        raise RuntimeError(f"pinned sources or inputs changed since launch: {bad}")


def increments(name, ident):
    return nk.increment_source(name, n82.CONDITION, REPLICA, 82, ident["increment_variance_s"])


# ------------------------------------------------------------------ integration ---------------
def integrate(name, gname, level, launch, burn=BURN, ret=RET):
    """One integration; cache + sidecar before any analysis. Refuses to overwrite."""
    os.makedirs(ne.CACHE, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
    tg = tag(name, gname, level)
    path = os.path.join(ne.CACHE, tg + ".npy"); side = os.path.join(RUNS, tg + ".json")
    if os.path.exists(path) or os.path.exists(side):
        raise RuntimeError(f"refusing to overwrite {tg}")
    check_pins(launch)
    ident = identity(name, gname, level, burn, ret)
    R, net, xs, eq, prov, labels = n82.build82(name, ident["G"])
    sig = ck.sigma_of(name, n82.CONDITION)
    t0 = time.time()
    o = n82.run82(R, net, sig, ident["dt_s"], burn, ret, increments(name, ident), ident["agg"], xs)
    wall = time.time() - t0
    np.save(path, o["f"])
    cache = dict(path=os.path.relpath(path, n82.HERE), sha256=sha(path), bytes=os.path.getsize(path), shape=list(o["f"].shape))
    meta = dict(tag=tg, identity=ident, launch=launch, structure=prov, setup=eq, wall_s=wall, cache=cache,
                n_samples=int(o["t"].size), t_first=float(o["t"][0]), t_last=float(o["t"][-1]),
                n_retained_samples=int(o["retained"].sum()), n_retained_steps=o["n_retained_steps"],
                sender_means=dict(PING=o["a_mean"][0].tolist(), Jacobian_linear=o["a_mean"][1].tolist()),
                sender_mean_convention="right-endpoint quadrature over steps ending in (burn, burn + T]",
                raw_rate_min=o["raw_rate_min"].tolist(), raw_rate_max=o["raw_rate_max"].tolist(),
                raw_negative_count=o["raw_negative_count"].tolist(), raw_rows=list(ARMS), dcoef=o["dcoef"],
                filter_coefficients=o["filter_coef"],
                filter_initialization=dict(rate_channels="steady state at the equilibrium rate r*(x*_i) per node (PING, Jlin, Jnl)",
                                           r_star_native=nfd.rate_observation(net, xs.reshape(82, -1)).tolist(), direct_channel=0.0),
                final_state=dict(x=o["final"]["x"].tolist(), y=o["final"]["y"].tolist()),
                peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    json.dump(ck._clean(meta), open(side, "w"), indent=1, allow_nan=False)
    return meta


def load_validated(name, gname, level, burn=BURN, ret=RET):
    """Memory-mapped cache after identity, hash, shape and finiteness checks."""
    tg = tag(name, gname, level)
    meta = json.load(open(os.path.join(RUNS, tg + ".json")))
    path = os.path.join(n82.HERE, meta["cache"]["path"])
    if json.dumps(meta["identity"], sort_keys=True) != json.dumps(ck._clean(identity(name, gname, level, burn, ret)), sort_keys=True):
        raise RuntimeError(f"{tg}: identity differs from the released setting")
    if sha(path) != meta["cache"]["sha256"] or os.path.getsize(path) != meta["cache"]["bytes"]:
        raise RuntimeError(f"{tg}: cache hash or size mismatch")
    f = np.load(path, mmap_mode="r")
    T = int(round((burn + ret) / nk.STORE_S))
    if list(f.shape) != [4, 82, T] or list(f.shape) != meta["cache"]["shape"]:
        raise RuntimeError(f"{tg}: cache shape {f.shape}")
    for c in range(4):
        if not np.all(np.isfinite(f[c])):
            raise RuntimeError(f"{tg}: channel {c} not finite")
    return f, meta


# ------------------------------------------------------------------ analysis ------------------
def coeffs(Y, dt=nk.STORE_S, band=BAND):
    """Periodic-Hann band coefficients of mean-subtracted rows and the scale with cov = scale Re(F F^H)."""
    n = Y.shape[1]
    w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    f = np.fft.rfftfreq(n, dt); sel = nc.band_bins(f, band)
    F = np.fft.rfft((Y - Y.mean(1, keepdims=True)) * w, axis=1)[:, sel]
    return F, f[sel], 2 * dt / np.sum(w ** 2) * (f[1] - f[0])


def cov_of(Fa, Fb, scale):
    return scale * np.real(Fa @ Fb.conj().T)


def fc_of(C):
    d = np.sqrt(np.clip(np.diag(C), 0, None))
    with np.errstate(divide="ignore", invalid="ignore"):
        R = C / np.outer(d, d)
    R[~np.isfinite(R)] = np.nan
    return R


def stats(Y, keep, tot_flag=True, band=BAND):
    F, bins, sc = coeffs(Y[:, keep], band=band)
    if bins.size < 2:
        raise ValueError(f"record has {bins.size} Fourier bins in {band} Hz")
    C = cov_of(F, F, sc); p = np.diag(C)
    low = (p < ck.LOW_FRACTION * Y[:, keep].var(1)) | (p <= 0)
    return dict(mean=Y[:, keep].mean(1), power=p, cov=C, fc=fc_of(C), low=low,
                spectrum=(np.abs(F) ** 2 * sc / (bins[1] - bins[0])) if tot_flag else None), F, bins, sc


def upper(M):
    return M[np.triu_indices(M.shape[0], 1)]


def summarize(s):
    return dict(mean=s["mean"].tolist(), power=s["power"].tolist(), low_band_fraction=s["low"].tolist(),
                cov=s["cov"].tolist(), fc=np.where(np.isfinite(s["fc"]), s["fc"], None).tolist())


def analyze(name, gname, level, burn=BURN, ret=RET, band=BAND):
    f, meta = load_validated(name, gname, level, burn, ret)
    check_pins(meta["launch"])
    R, net, xs, eq, prov, labels = n82.build82(name, meta["identity"]["G"])
    if json.dumps(ck._clean(eq), sort_keys=True) != json.dumps(meta["setup"], sort_keys=True):
        raise RuntimeError("setup rebuilt for analysis differs from the saved integration setup")
    ts = R["ts"]; T = f.shape[2]
    t = (np.arange(T) + 1) * nk.STORE_S
    keep = (t >= burn - 1e-12) & (t < burn + ret - 1e-12)
    halves = [(t >= burn + k * ret / 2 - 1e-12) & (t < burn + (k + 1) * ret / 2 - 1e-12) for k in range(2)]
    M, _, _ = sd.drive_constants(dict(R["pt"], par=float(R["pt"]["par"])))
    tonic = float(nfd.tonic(net)[0]); W, G, m = net["W"], net["G"], np.array(net["m"])
    Nd = np.array(f[3])
    out = dict(model=name, coupling=gname, G=G, level=level, dt_s=meta["identity"]["dt_s"], labels=labels,
               grid=dict(window_s=[burn, burn + ret], n_samples=int(keep.sum()), store_s=nk.STORE_S, band_hz=list(band)), arms={}, paired={},
               halves={}, residuals={})
    Fr = {}
    for c, arm in enumerate(ARMS):
        r = np.array(f[c]) / ts
        s, F, bins, sc = stats(r, keep, band=band)
        Fr[arm] = (F, s)
        A = dict(rate=dict(summarize(s), spectrum=s["spectrum"].tolist()), drive={}, bold={})
        out["grid"]["bins_hz"] = bins.tolist(); out["grid"]["n_bins"] = int(bins.size)
        hv = []
        for hm in halves:
            sh, _, bh, _ = stats(r, hm, tot_flag=False, band=band)
            hv.append(dict(power=sh["power"].tolist(), fc_upper_mean=float(np.nanmean(upper(sh["fc"]))), n_bins=int(bh.size),
                           bins_first_last=[float(bh[0]), float(bh[-1])]))
        out["halves"][arm] = hv
        del s, F
        # drive variants, one at a time; BOLD on the whole stored record, then the primary window
        comp = -G * (W @ m); lr = G * (W @ (r * ts))                       # native rate in the drive formula
        loc = (M * r * ts + tonic + comp[:, None]) / ts
        acc_F = {}
        for vname in ("full", "no_direct", "no_long_range"):
            X = loc + (lr / ts if vname != "no_long_range" else 0.0) + (Nd if vname != "no_direct" else 0.0)
            if vname == "full":
                Ffull, _, scX = coeffs(X[:, keep], band=band)
                p_full = np.diag(cov_of(Ffull, Ffull, scX))
            mu = X[:, keep].mean(1)
            if not np.all(np.isfinite(mu)) or np.any(mu <= 0):
                A["drive"][vname] = dict(failure="nonpositive or nonfinite mean; observation not computed",
                                         mean_per_s=np.where(np.isfinite(mu), mu, None).tolist()); continue
            u = X / mu[:, None]
            sdv, _, _, _ = stats(u, keep, tot_flag=False, band=band)
            A["drive"][vname] = dict(mean_per_s=mu.tolist(), **summarize(sdv))
            yb = np.array([hd.linear_exact(ui - 1, nk.STORE_S) for ui in u])
            sb, _, _, _ = stats(yb, keep, tot_flag=False, band=band)
            sb["low"] = sdv["low"] | (sb["power"] <= 0)                     # BOLD inherits the drive's flag
            A["bold"][vname] = summarize(sb)
            del X, u, yb
        for k_, Y in (("local", loc), ("long_range", lr / ts), ("direct", Nd)):
            acc_F[k_], _, scA = coeffs(Y[:, keep], band=band)
        terms = ("local", "long_range", "direct")
        A["accounting"] = []
        for i in range(82):
            Cn = [[float(cov_of(acc_F[a][i:i + 1], acc_F[b][i:i + 1], scA)[0, 0]) for b in terms] for a in terms]
            tot = float(np.sum(Cn))
            A["accounting"].append(dict(cov=Cn, unnormalized_full_drive_power=float(p_full[i]),
                                        identity_rel=abs(tot - p_full[i]) / p_full[i] if p_full[i] > 0 else None))
        A["accounting_identity_max_rel"] = max((x["identity_rel"] for x in A["accounting"] if x["identity_rel"] is not None), default=None)
        out["arms"][arm] = A
        del r, loc, lr, acc_F
    # paired PING vs Jacobian observations (from coefficients)
    FP, sP = Fr["PING"]
    for arm in ("Jlin", "Jnl"):
        FJ, sJ = Fr[arm]
        Cpj = cov_of(FP, FJ, sc)
        pd = sP["power"] + sJ["power"] - 2 * np.diag(Cpj)
        Fd = FP - FJ; pd_direct = np.diag(cov_of(Fd, Fd, sc))
        dfc = np.abs(upper(sP["fc"]) - upper(sJ["fc"]))
        out["paired"][f"PING_vs_{arm}"] = dict(
            power_ratio=(sP["power"] / sJ["power"]).tolist(), signed_power_difference=(sP["power"] - sJ["power"]).tolist(),
            band_power_of_difference=pd_direct.tolist(),
            covariance_identity_max_abs=float(np.max(np.abs(pd - pd_direct))),
            covariance_identity_max_rel_to_sum=float(np.max(np.abs(pd - pd_direct) / np.maximum(sP["power"] + sJ["power"], np.finfo(float).tiny))),
            paired_band_correlation=(np.diag(Cpj) / np.sqrt(sP["power"] * sJ["power"])).tolist(),
            fc_abs_difference=dict(max=float(np.nanmax(dfc)), median=float(np.nanmedian(dfc))),
            fc_edge_correlation=float(np.corrcoef(upper(sP["fc"]), upper(sJ["fc"]))[0, 1]))
    # achieved sender means, compensation residuals, local operating-point shifts
    mu_ref = abs(nk.reduced_setup(name, n82.CONDITION)["lam"].real)
    for arm, am in meta["sender_means"].items():
        am = np.array(am); delta = G * (W @ (am - m)) * (1.0 if name == "NMM1" else nodes.TAU_E)
        sh = [ck.lam_shift(name, float(R["pt"]["par"]), R["x0"], float(d)) for d in delta]
        out["residuals"][arm] = dict(sender_mean=am.tolist(), delta_native=delta.tolist(),
                                     lambda_shift_per_s=[[x.real, x.imag] for x in sh],
                                     max_abs_real_shift_over_decay=float(max(abs(x.real) for x in sh) / mu_ref))
    out["setup"] = {k: v for k, v in meta["setup"].items() if k not in ("spectrum", "x_star")}
    out["cache"] = meta["cache"]; out["wall_s"] = meta["wall_s"]
    out["peak_rss_MB_analysis"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    json.dump(ck._clean(out), open(os.path.join(RUNS, tag(name, gname, level) + "_analysis.json"), "w"), allow_nan=False)
    return out


def step_check(c, f):
    """Coarse vs fine on the same path, per model/coupling: |Pc/Pf - 1| < 1%, max |dFC| < 0.01, rate mean < 1%."""
    ch = dict(power_rel=[], fc_abs=[], rate_mean_rel=[]); flagged, changed, failures = [], [], []
    for arm in ARMS:
        a, b = c["arms"][arm], f["arms"][arm]
        miss = dict(failure="missing")
        dv = sorted(set(a["drive"]) | set(b["drive"]))
        ok_v = [v for v in dv if "failure" not in a["drive"].get(v, miss) and "failure" not in b["drive"].get(v, miss)]
        blocks = [("rate", a["rate"], b["rate"])] + [(f"drive_{v}", a["drive"][v], b["drive"][v]) for v in ok_v] + \
                 [(f"bold_{v}", a["bold"][v], b["bold"][v]) for v in ok_v if v in a["bold"] and v in b["bold"]]
        failures += [f"{arm}/drive_{v}" for v in dv if v not in ok_v]
        for lab, s1, s2 in blocks:
            f1, f2 = s1["low_band_fraction"], s2["low_band_fraction"]
            for i, (p1, p2) in enumerate(zip(s1["power"], s2["power"])):
                if f1[i] != f2[i]:
                    changed.append(f"{arm}/{lab}/node{i}")
                elif f1[i]:
                    flagged.append(f"{arm}/{lab}/node{i}")
                else:
                    ch["power_rel"].append(abs(p1 / p2 - 1))
            ok = [i for i in range(82) if not (f1[i] or f2[i])]
            for ii, i in enumerate(ok):
                for j in ok[ii + 1:]:
                    x1, x2 = s1["fc"][i][j], s2["fc"][i][j]
                    if x1 is not None and x2 is not None:
                        ch["fc_abs"].append(abs(x1 - x2))
        for i, (m1, m2) in enumerate(zip(a["rate"]["mean"], b["rate"]["mean"])):
            if m2 != 0:
                ch["rate_mean_rel"].append(abs(m1 / m2 - 1))
    bound = dict(power_rel=0.01, fc_abs=0.01, rate_mean_rel=0.01)
    res = {k: dict(max=max(v) if v else None, n_assessed=len(v),
                   status="UNASSESSED" if not v else ("pass" if max(v) < bound[k] else "FAIL")) for k, v in ch.items()}
    res.update(low_band_fraction_series=flagged, flag_changed_failed=changed, drive_normalization_failures=failures)
    st = [res[k]["status"] for k in bound]
    unassessed = [k for k in bound if res[k]["status"] == "UNASSESSED"]
    if "FAIL" in st or changed:
        res["overall"] = "FAIL"
    elif len(unassessed) == len(bound):
        res["overall"] = "UNASSESSED"
    elif unassessed or flagged or failures:
        res["overall"] = "pass on assessed channels"
        res["scope"] = dict(unassessed_criteria=unassessed, n_flagged_series=len(flagged), n_normalization_failures=len(failures))
    else:
        res["overall"] = "pass"
    return res


# ------------------------------------------------------------------ batch ---------------------
def launch_record():
    head = subprocess.run(["git", "-C", n82.HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", n82.HERE, "status", "--porcelain", "--", "."], capture_output=True, text=True).stdout
    return dict(started=time.strftime("%Y-%m-%d %H:%M:%S %Z"), git_head=head, ping_tree_clean=not dirty.strip(), sources=sources(),
                setup_hashes=n82.setup_hashes(), caps=CAPS, release="19aa0e8",
                env=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__))


def job(args):
    name, gname, level, launch, burn, ret = args[:6]
    band = args[6] if len(args) > 6 else BAND
    meta = integrate(name, gname, level, launch, burn, ret)
    out = analyze(name, gname, level, burn, ret, band)
    return (name, gname, level), meta["wall_s"], meta["cache"]["bytes"], out["peak_rss_MB_analysis"]


def sidecar_account(j):
    """Integration wall and cache bytes from a saved sidecar (None if the integration did not save one)."""
    p = os.path.join(RUNS, tag(*j) + ".json")
    if not os.path.exists(p):
        return None
    m = json.load(open(p))
    return m["wall_s"], m["cache"]["bytes"]


def main_run(burn=BURN, ret=RET, out_name="pilot82_batch.json"):
    os.makedirs(RUNS, exist_ok=True)
    for suffix in ("_launch.json", "_log.json", ".json"):
        if os.path.exists(os.path.join(OUT, out_name.replace(".json", suffix))):
            raise SystemExit(f"refusing to overwrite batch output {out_name.replace('.json', suffix)}")
    launch = launch_record()
    if not launch["ping_tree_clean"]:
        raise SystemExit("launch requires a clean committed ping tree")
    check_pins(launch)
    json.dump(launch, open(os.path.join(OUT, out_name.replace(".json", "_launch.json")), "w"), indent=1)
    queue = jobs(); t0 = time.time(); done = {}; walls = 0.0; bytes_ = 0; log = []; stop = False
    T = int(round((burn + ret) / nk.STORE_S)); est_bytes = 4 * 82 * T * 8 + 128
    est_wall = lambda j: EST_HOURS_1100[(j[0], j[2])] * 3600 * (burn + ret) / 1100.0
    with ProcessPoolExecutor(CAPS["workers"]) as ex:
        running = {}
        while (queue and not stop) or running:
            while queue and not stop and len(running) < CAPS["workers"]:
                j = queue[0]
                res_b = bytes_ + est_bytes * (len(running) + 1)
                res_w = walls + sum(est_wall(r) for r in running.values()) + est_wall(j)
                elapsed_h = (time.time() - t0) / 3600
                finish_h = elapsed_h + est_wall(j) / 3600                # candidate's projected end (integration estimate)
                if res_b > CAPS["cache_GB"] * 1e9 or res_w > CAPS["integration_hours"] * 3600 or finish_h > CAPS["elapsed_hours"]:
                    log.append(dict(t=time.strftime("%H:%M:%S"), event="cap would be exceeded; remaining jobs not launched",
                                    reserved_GB=res_b / 1e9, reserved_hours=res_w / 3600, elapsed_h=elapsed_h,
                                    projected_finish_h=finish_h, remaining=queue))
                    stop = True; break
                if res_b > 0.9 * CAPS["cache_GB"] * 1e9 or res_w > 0.9 * CAPS["integration_hours"] * 3600 \
                        or finish_h > 0.9 * CAPS["elapsed_hours"]:
                    log.append(dict(t=time.strftime("%H:%M:%S"), event="approaching a cap", job=j, reserved_GB=res_b / 1e9,
                                    reserved_hours=res_w / 3600, projected_finish_h=finish_h))
                queue.pop(0)
                running[ex.submit(job, (*j, launch, burn, ret))] = j
                log.append(dict(t=time.strftime("%H:%M:%S"), event="launched", job=j))
            if not running:
                break
            fin, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for fu in fin:
                j = running.pop(fu)
                acct = sidecar_account(j)
                if acct is not None:
                    walls += acct[0]; bytes_ += acct[1]
                try:
                    k, wall, nb, rss = fu.result()
                    done[j] = dict(wall_s=wall, bytes=nb, peak_rss_MB=rss)
                    log.append(dict(t=time.strftime("%H:%M:%S"), event="completed", job=j, wall_s=wall))
                except Exception as e:                                   # preserve partial failures
                    done[j] = dict(error=repr(e), integration_saved=acct is not None)
                    log.append(dict(t=time.strftime("%H:%M:%S"), event="failed", job=j, error=repr(e), integration_saved=acct is not None))
                    if acct is None:
                        stop = True
                        log.append(dict(t=time.strftime("%H:%M:%S"), event="unaccounted failure; no further launches"))
                print(log[-1], flush=True)
                json.dump(dict(launch=launch, log=log, totals=dict(integration_hours=walls / 3600, cache_GB=bytes_ / 1e9)),
                          open(os.path.join(OUT, out_name.replace(".json", "_log.json")), "w"), indent=1, default=str)
    res = dict(launch=launch, log=log, runs={"/".join(k): v for k, v in done.items()}, step_checks={}, not_launched=queue,
               totals=dict(integration_hours=walls / 3600, cache_GB=bytes_ / 1e9, elapsed_hours=(time.time() - t0) / 3600))
    for name in ("NMM1", "NMM2"):
        for gname in ("G_hi", "G*"):
            pa = [os.path.join(RUNS, tag(name, gname, lv) + "_analysis.json") for lv in LEVELS]
            if all(os.path.exists(p) for p in pa):
                c, f = (json.load(open(p)) for p in pa)
                res["step_checks"][f"{name}/{gname}"] = step_check(c, f)
    json.dump(ck._clean(res), open(os.path.join(OUT, out_name), "w"), indent=1, allow_nan=False, default=str)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=("run",)); ap.parse_args()
    main_run()
