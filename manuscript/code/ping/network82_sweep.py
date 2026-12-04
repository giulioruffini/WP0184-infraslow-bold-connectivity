"""82-region NMM1 noise-amplitude sweep at G_hi (specification notes/2026-10-13_kaiti_replay/noise_amplitude_sweep.md,
ea3e8de; not released until K approves the launch).

Full PING only, at noise c sigma0 for c = 3, 10, 30, 100 (c = 1 is the accepted G_hi pair), coarse and fine step
(10 / 5 microseconds) on the baseline node-wise streams [20261012, 1, 0, node, 401, 73]. p, m, x* and the Jacobian stay
fixed. The linearized control is the accepted baseline scaled exactly: y_c = c y_1, so the filtered first-order rate is
r* + c (r_lin,1 - r*) and the direct input c N_1 (run82 starts y at zero and initializes the rate filters at r*).

The kernel advances PING with the arithmetic of network82.fixed82_chunk for the stored rate channel and adds raw
P2/PV voltage accumulators over retained steps (moments about v*, extrema, Taylor-ratio and sigmoid-range time
fractions, exact remainder e = S(v) - S(v*) - S'(v*)(v - v*) with its linear and quadratic companions) and raw voltage
traces of three regions chosen by weighted in-strength (rank 0, 40, 81) every 0.2 ms over the whole record.

    ../.venv/bin/python network82_sweep.py timing      # short measured preflight (free worker slot only)
    ../.venv/bin/python network82_sweep.py run         # after K's launch approval
"""
import argparse, json, os, platform, resource, subprocess, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import numba, scipy
from numba import njit
from scipy.signal import welch
import nodes, noise_compare as nc, noise_ensemble as ne, network_fields as nfd, network_compare as nk
import network_checkpoint as ck, network82 as n82, network82_run as br, hemodynamics as hd, synaptic_drive as sd
import sampler_nb as sn
from noise_refine import sha

NAME, GNAME, MODEL = "NMM1", "G_hi", 1
MULTS = (3, 10, 30, 100)
LEVELS = br.LEVELS
BURN, RET, BAND = br.BURN, br.RET, br.BAND
OUT = os.path.join(n82.HERE, "..", "..", "..", "notes", "2026-10-13_klaus_sweep82")
RUNS = os.path.join(OUT, "runs")
SPEC = os.path.join(n82.HERE, "..", "..", "..", "notes", "2026-10-13_kaiti_replay", "noise_amplitude_sweep.md")
DIAG_S = 2e-4
DIAG_RANKS = (0, 40, 81)
TAYLOR = np.array([0.1, 0.3, 1.0])
RANGE = (0.01, 0.99)
POPS = ("P2", "PV")
ACC = ("sum_dv", "sum_dv2", "sum_e", "sum_e2", "sum_lin", "sum_lin2", "sum_quad", "sum_quad2")
CAPS = dict(workers=2, cache_GB=12.0, integration_hours=14.0, elapsed_hours=9.0)
EST_HOURS_1100 = {"coarse": 0.48, "fine": 0.89}       # measured preflight, timing_sweep82.json (15.5 / 14.4 us per step)


def tag(c, level):
    return f"sweep82_NMM1_Ghi_c{int(c):03d}_{level}"


def sources():
    return br.sources() | {"network82_sweep.py": sha(os.path.join(n82.HERE, "network82_sweep.py"))}


def identity(c, level, burn=BURN, ret=RET):
    base = br.identity(NAME, GNAME, level, burn, ret)
    return dict(base, multiplier=float(c), sigma_native=float(c) * nc.SIGMA0[NAME], arm="PING only",
                diag_store_s=DIAG_S, diag_ranks=list(DIAG_RANKS))


def diag_nodes():
    """Rank 0, 40, 81 of raw weighted in-strength, ties broken by label index."""
    W = np.loadtxt(os.path.join(n82.DATA, "strucMatrix_with_sctx.csv"), delimiter=",")
    s = W.sum(1); order = np.lexsort((np.arange(82), s))
    return [int(order[k]) for k in DIAG_RANKS], s


def baseline_record(level):
    """Recorded identity and hashes of the accepted c = 1 run (no rehash here)."""
    meta = json.load(open(os.path.join(br.RUNS, br.tag(NAME, GNAME, level) + ".json")))
    return dict(sidecar=os.path.relpath(os.path.join(br.RUNS, br.tag(NAME, GNAME, level) + ".json"), n82.HERE),
                sidecar_sha256=sha(os.path.join(br.RUNS, br.tag(NAME, GNAME, level) + ".json")),
                cache=meta["cache"], launch_git_head=meta["launch"]["git_head"])


def equilibrium_sigmoid(xs):
    """v*, S(v*), S'(v*), S''(v*) and kappa = (a/2)|1 - 2g| per population (rows P2, PV) and node."""
    X = xs.reshape(82, -1)
    v = np.vstack([X[:, 0] + X[:, 2] + X[:, 4], X[:, 6] + X[:, 8]])
    v0 = np.array([nodes.V0_P2, nodes.V0_PV])[:, None]
    s0 = np.array([[sn._sig(v[p, i], v0[p, 0]) for i in range(82)] for p in range(2)])
    d = nodes._sig_derivs(v, v0)
    s1, s2 = d[1], d[2]
    kap = np.where(s1 > 0, 0.5 * np.abs(s2 / s1), 0.0)
    return v, s0, s1, s2, kap


# ------------------------------------------------------------------ kernel --------------------
@njit(cache=True)
def _wupd(w, x, n):
    """Welford update of w = (mean, M2) with the n-th sample x."""
    d = x - w[0]
    w[0] += d / n
    w[1] += d * (x - w[0])


@njit(cache=True)
def full82_chunk(X, par, ts, dt, dW, W, G, m, port, gain, Ls, coef, fst, k0, every, out_f, nst, k_ret0, k_ret1,
                 asum, rmin, rmax, nneg, vstar, s0, s1, s2, kap, thr, acc, wel, cnt, vmin, vmax, ntay, nrng, rlo, rhi,
                 dnodes, devery, out_v, ndst):
    """Advance full PING over dW.shape[0] steps from global step k0. The stored rate channel follows fixed82_chunk;
    the P2 rate also supplies the sender sum (identical definition in NMM1). Over retained steps (states ending in
    (burn, burn + T]) accumulate plain sums (acc) and Welford mean / M2 (wel) of dv, e, lin, quad.
    Returns (status, nst, ndst): 0 ok, 1 non-finite state, 3 non-finite or out-of-range rate."""
    N, n = X.shape
    f = np.empty(n); a = np.empty(N)
    F0 = np.empty((N, n)); F1 = np.empty((N, n)); XP = np.empty((N, n))
    last = np.empty(N); nd = dnodes.shape[0]
    for jstep in range(dW.shape[0]):
        step = k0 + jstep
        nk._ping_drift(1, X, par, ts, W, G, m, port, gain, F0, f, a)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + F0[i, k] * dt + Ls[k] * dW[jstep, i]
        nk._ping_drift(1, XP, par, ts, W, G, m, port, gain, F1, f, a)
        for i in range(N):
            for k in range(n):
                X[i, k] = X[i, k] + 0.5 * (F0[i, k] + F1[i, k]) * dt + Ls[k] * dW[jstep, i]
                if not np.isfinite(X[i, k]):
                    return 1, nst, ndst
        retained = step >= k_ret0 and step < k_ret1
        if retained:
            cnt[0] += 1
        nW = cnt[0]
        for i in range(N):
            r = nk._rate(1, X[i])
            if not (np.isfinite(r) and r >= 0.0 and r <= sn._RMAX):
                return 3, nst, ndst
            last[i] = nk._biquad(coef, fst[i], r)
            if retained:
                if r < rmin[i]:
                    rmin[i] = r
                if r > rmax[i]:
                    rmax[i] = r
                if r < 0.0:
                    nneg[i] += 1
                asum[i] += r
                for p in range(2):
                    if p == 0:
                        v = X[i, 0] + X[i, 2] + X[i, 4]
                        S = r
                    else:
                        v = X[i, 6] + X[i, 8]
                        S = sn._sig(v, sn._V0PV)
                    dv = v - vstar[p, i]
                    lin = s1[p, i] * dv
                    quad = 0.5 * s2[p, i] * dv * dv
                    e = S - s0[p, i] - lin
                    acc[p, i, 0] += dv
                    acc[p, i, 1] += dv * dv
                    acc[p, i, 2] += e
                    acc[p, i, 3] += e * e
                    acc[p, i, 4] += lin
                    acc[p, i, 5] += lin * lin
                    acc[p, i, 6] += quad
                    acc[p, i, 7] += quad * quad
                    _wupd(wel[p, i, 0], dv, nW)
                    _wupd(wel[p, i, 1], e, nW)
                    _wupd(wel[p, i, 2], lin, nW)
                    _wupd(wel[p, i, 3], quad, nW)
                    if v < vmin[p, i]:
                        vmin[p, i] = v
                    if v > vmax[p, i]:
                        vmax[p, i] = v
                    tr = kap[p, i] * abs(dv)
                    for q in range(thr.shape[0]):
                        if tr > thr[q]:
                            ntay[p, i, q] += 1
                    if S < rlo:
                        nrng[p, i, 0] += 1
                    if S > rhi:
                        nrng[p, i, 1] += 1
        if (step + 1) % every == 0:
            for i in range(N):
                out_f[i, nst] = last[i]
            nst += 1
        if (step + 1) % devery == 0:
            for j in range(nd):
                i = dnodes[j]
                out_v[j, 0, ndst] = X[i, 0] + X[i, 2] + X[i, 4]
                out_v[j, 1, ndst] = X[i, 6] + X[i, 8]
            ndst += 1
    return 0, nst, ndst


def _steps(x, dt_s):
    k = x / dt_s
    if abs(k - round(k)) > 1e-6:
        raise ValueError(f"{x} s is not a whole number of steps")
    return int(round(k))


def run_full(R, net, sigma_native, dt_s, burn_s, T_s, incs, agg, x_star, dnodes, chunk=200_000, store_s=nk.STORE_S,
             diag_s=DIAG_S):
    """Full PING from the solved equilibrium on increments incs(m, agg); same conventions as network82.run82."""
    N, n = net["N"], R["n"]
    for nm, v in (("agg", agg), ("chunk", chunk)):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 1:
            raise ValueError(f"{nm} must be a positive integer")
    xs_chk = np.asarray(x_star, float)
    if R["name"] != NAME or xs_chk.size != N * n or not np.all(np.isfinite(xs_chk)):
        raise ValueError(f"NMM1 with a finite x_star of {N * n} entries required")
    for nm, v in (("dt_s", dt_s), ("burn_s", burn_s), ("T_s", T_s), ("store_s", store_s), ("diag_s", diag_s)):
        if not (np.isfinite(v) and v > 0):
            raise ValueError(f"{nm} must be finite and positive")
    if not (np.isfinite(sigma_native) and sigma_native >= 0):
        raise ValueError("sigma_native must be finite and nonnegative")
    if np.ptp(net["par"]) != 0 or net["par"][0] != R["pt"]["par"]:
        raise ValueError("homogeneous network at the setup's parameter required")
    nburn, nret, every, devery = (_steps(x, dt_s) for x in (burn_s, T_s, store_s, diag_s))
    if min(nburn, nret, every, devery) < 1:
        raise ValueError("burn-in, retention and storage intervals must each be at least one step")
    if nburn % every or nret % every or (nburn + nret) % devery:
        raise ValueError("burn-in and retention must be whole storage intervals")
    nsteps = nburn + nret; nout = nsteps // every; nvout = nsteps // devery
    W = np.ascontiguousarray(net["W"]); m = np.array(net["m"], float)
    Ls, _, _ = nk.physical_noise(R, sigma_native)
    xs = xs_chk.reshape(N, n)
    rstar = nfd.rate_observation(net, xs).astype(float)
    vstar, s0, s1, s2, kap = equilibrium_sigmoid(xs)
    X = xs.copy()
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt_s)
    fst = np.array([nc.filter_init(coef, rstar[i]) for i in range(N)])
    out_f = np.empty((N, nout)); dn = np.asarray(dnodes, np.int64); out_v = np.empty((dn.size, 2, nvout))
    asum = np.zeros(N); rmin = np.full(N, np.inf); rmax = np.full(N, -np.inf); nneg = np.zeros(N, np.int64)
    acc = np.zeros((2, N, len(ACC))); wel = np.zeros((2, N, 4, 2)); cnt = np.zeros(1, np.int64); vmin = np.full((2, N), np.inf); vmax = np.full((2, N), -np.inf)
    ntay = np.zeros((2, N, TAYLOR.size), np.int64); nrng = np.zeros((2, N, 2), np.int64)
    nst = ndst = 0; k = 0
    while k < nsteps:
        mm = min(chunk, nsteps - k)
        dW = np.ascontiguousarray(incs(mm, agg), dtype=float)
        if dW.shape != (mm, N) or not np.all(np.isfinite(dW)):
            raise ValueError(f"increments must be finite with shape ({mm}, {N})")
        st, nst, ndst = full82_chunk(X, float(net["par"][0]), R["ts"], dt_s, dW, W, net["G"], m, nfd.SPEC[NAME]["port"],
                                     nfd.SPEC[NAME]["port_gain"], Ls, coef, fst, k, every, out_f, nst, nburn, nburn + nret,
                                     asum, rmin, rmax, nneg, vstar, s0, s1, s2, kap, TAYLOR, acc, wel, cnt, vmin, vmax, ntay, nrng,
                                     RANGE[0] * sn._RMAX, RANGE[1] * sn._RMAX, dn, devery, out_v, ndst)
        if st:
            raise FloatingPointError(f"{NAME}: guard failed ({st}) in chunk at step {k}")
        k += mm
    if nst != nout or ndst != nvout or cnt[0] != nret:
        raise RuntimeError(f"stored {nst}/{ndst}, expected {nout}/{nvout}")
    t = (np.arange(nout) + 1) * store_s
    return dict(t=t, f=out_f, tv=(np.arange(nvout) + 1) * diag_s, v=out_v, retained=(t >= burn_s - 1e-12) & (t < burn_s + T_s - 1e-12),
                a_mean=asum / nret, raw_rate_min=rmin, raw_rate_max=rmax, raw_negative_count=nneg, n_retained_steps=nret,
                filter_coef=coef.tolist(), final=dict(x=X.copy()),
                voltage=dict(v_star=vstar, S_star=s0, S1_star=s1, S2_star=s2, kappa_per_mV=kap, acc=acc, welford=wel, v_min=vmin,
                             v_max=vmax, n_taylor_exceed=ntay, n_range=nrng))


def voltage_summary(vd, nret):
    """Per-population, per-node moments over retained steps. Centered standard deviations come from the Welford
    accumulators; the plain-sum variance E[x^2] - E[x]^2 is reported unclipped beside them, with its negative count
    and its largest discrepancy from Welford."""
    out = {}
    for p, pop in enumerate(POPS):
        A = np.asarray(vd["acc"])[p] / nret
        Wf = np.asarray(vd["welford"])[p]                                 # nodes x (dv, e, lin, quad) x (mean, M2)
        def rms(k):
            return np.sqrt(A[:, k])
        def ratio(a, b):
            return np.where(b > 0, a / np.where(b > 0, b, 1.0), np.nan)
        def moments(q, k):
            raw_var = A[:, k] - A[:, k - 1] ** 2; wvar = Wf[:, q, 1] / nret
            disc = np.abs(raw_var - wvar) / np.where(wvar > 0, wvar, np.nan)
            return dict(mean=A[:, k - 1].tolist(), welford_mean=Wf[:, q, 0].tolist(), rms=rms(k).tolist(),
                        centered_sd=np.sqrt(np.maximum(wvar, 0.0)).tolist(), plain_sum_variance=raw_var.tolist(),
                        plain_sum_variance_negative=int(np.sum(raw_var < 0)),
                        plain_vs_welford_variance_max_rel=float(np.nanmax(disc)) if np.any(np.isfinite(disc)) else None)
        dvm, em, lm, qm = moments(0, 1), moments(1, 3), moments(2, 5), moments(3, 7)
        lin_rms, lin_csd = np.array(lm["rms"]), np.array(lm["centered_sd"])
        out[pop] = dict(v_star=np.asarray(vd["v_star"])[p].tolist(), mean_v=(np.asarray(vd["v_star"])[p] + A[:, 0]).tolist(),
                        dv=dvm, mean_dv=dvm["mean"], rms_dv=dvm["rms"], centered_sd_v=dvm["centered_sd"],
                        v_min=np.asarray(vd["v_min"])[p].tolist(), v_max=np.asarray(vd["v_max"])[p].tolist(),
                        kappa_per_mV=np.asarray(vd["kappa_per_mV"])[p].tolist(),
                        taylor_fraction={str(t): (np.asarray(vd["n_taylor_exceed"])[p][:, q] / nret).tolist() for q, t in enumerate(TAYLOR)},
                        range_fraction={"below_1pct": (np.asarray(vd["n_range"])[p][:, 0] / nret).tolist(),
                                        "above_99pct": (np.asarray(vd["n_range"])[p][:, 1] / nret).tolist()},
                        remainder=dict(em, rms_over_linear_rms=ratio(np.array(em["rms"]), lin_rms).tolist(),
                                       centered_sd_over_linear_centered_sd=ratio(np.array(em["centered_sd"]), lin_csd).tolist()),
                        linear=lm, quadratic=dict(qm, rms_over_linear_rms=ratio(np.array(qm["rms"]), lin_rms).tolist()),
                        note="zero kappa (sigmoid inflection) means a zero quadratic coefficient, not vanishing higher orders")
    return out


# ------------------------------------------------------------------ integration ---------------
def increments(level):
    return br.increments(NAME, br.identity(NAME, GNAME, level))


def check_pins(launch):
    now = sources(); hs = n82.setup_hashes()
    bad = sorted(k for k in set(now) | set(launch["sources"]) if now.get(k) != launch["sources"].get(k))
    bad += sorted(f"setup:{k}" for k in set(hs) | set(launch["setup_hashes"]) if hs.get(k) != launch["setup_hashes"].get(k))
    if sha(SPEC) != launch["spec_sha256"]:
        bad.append("specification")
    for lv in LEVELS:
        if baseline_record(lv)["sidecar_sha256"] != launch["baseline"][lv]["sidecar_sha256"]:
            bad.append(f"baseline sidecar {lv}")
    if bad:
        raise RuntimeError(f"pinned sources or inputs changed since launch: {bad}")


def integrate(c, level, launch, burn=BURN, ret=RET):
    """One full-PING integration; caches + sidecar before any analysis. Refuses to overwrite."""
    os.makedirs(ne.CACHE, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
    tg = tag(c, level)
    path = os.path.join(ne.CACHE, tg + ".npy"); vpath = os.path.join(ne.CACHE, tg + "_voltage.npy")
    side = os.path.join(RUNS, tg + ".json")
    if any(os.path.exists(p) for p in (path, vpath, side)):
        raise RuntimeError(f"refusing to overwrite {tg}")
    check_pins(launch)
    ident = identity(c, level, burn, ret)
    R, net, xs, eq, prov, labels = n82.build82(NAME, ident["G"])
    dn, _ = diag_nodes()
    t0 = time.time()
    o = run_full(R, net, ident["sigma_native"], ident["dt_s"], burn, ret, increments(level), ident["agg"], xs, dn)
    wall = time.time() - t0
    np.save(path, o["f"]); np.save(vpath, o["v"])
    cache = dict(path=os.path.relpath(path, n82.HERE), sha256=sha(path), bytes=os.path.getsize(path), shape=list(o["f"].shape))
    vcache = dict(path=os.path.relpath(vpath, n82.HERE), sha256=sha(vpath), bytes=os.path.getsize(vpath), shape=list(o["v"].shape),
                  layout="[diagnostic node, (P2, PV), sample]; raw unfiltered voltage (mV) at accepted endpoints t = k diag_store_s, k >= 1, through 1100 s "
                         "including burn-in; 2.5 kHz is the Nyquist frequency of the sampling, not an anti-alias guarantee",
                  nodes=dn, labels=[labels[i] for i in dn])
    vd = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in o["voltage"].items()}
    meta = dict(tag=tg, identity=ident, launch=launch, structure=prov, setup=eq, wall_s=wall, cache=cache, voltage_cache=vcache,
                n_samples=int(o["t"].size), t_first=float(o["t"][0]), t_last=float(o["t"][-1]),
                n_retained_samples=int(o["retained"].sum()), n_retained_steps=o["n_retained_steps"],
                sender_means=dict(PING=o["a_mean"].tolist()),
                sender_mean_convention="right-endpoint quadrature over steps ending in (burn, burn + T]",
                raw_rate_min=o["raw_rate_min"].tolist(), raw_rate_max=o["raw_rate_max"].tolist(),
                raw_negative_count=o["raw_negative_count"].tolist(), filter_coefficients=o["filter_coef"],
                moment_convention="online voltage moments over accepted states ending in (burn, burn + T] (right endpoint, "
                                  "as the baseline sender sums); spectral records use samples with t in [burn, burn + T)",
                filter_initialization=dict(rate_channel="steady state at r*(x*_i) per node",
                                           r_star_native=nfd.rate_observation(net, xs.reshape(82, -1)).tolist()),
                voltage_accumulators=dict(vd, columns=list(ACC), taylor_thresholds=TAYLOR.tolist(), range_fractions=list(RANGE)),
                voltage=voltage_summary(o["voltage"], o["n_retained_steps"]),
                final_state=dict(x=o["final"]["x"].tolist()),
                peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    json.dump(ck._clean(meta), open(side, "w"), indent=1, allow_nan=False)
    return meta


def load_validated(c, level, burn=BURN, ret=RET):
    tg = tag(c, level)
    meta = json.load(open(os.path.join(RUNS, tg + ".json")))
    if json.dumps(meta["identity"], sort_keys=True) != json.dumps(ck._clean(identity(c, level, burn, ret)), sort_keys=True):
        raise RuntimeError(f"{tg}: identity differs from the specified setting")
    out = []
    for key in ("cache", "voltage_cache"):
        path = os.path.join(n82.HERE, meta[key]["path"])
        if sha(path) != meta[key]["sha256"] or os.path.getsize(path) != meta[key]["bytes"]:
            raise RuntimeError(f"{tg}: {key} hash or size mismatch")
        a = np.load(path, mmap_mode="r")
        if list(a.shape) != meta[key]["shape"] or not np.all(np.isfinite(a)):
            raise RuntimeError(f"{tg}: {key} shape or finiteness")
        out.append(a)
    T = int(round((burn + ret) / nk.STORE_S))
    if list(out[0].shape) != [82, T]:
        raise RuntimeError(f"{tg}: rate cache shape {out[0].shape}")
    return out[0], out[1], meta


# ------------------------------------------------------------------ analysis ------------------
def arm_analysis(r, Nd, keep, halves, M, tonic, comp, W, G, ts, rstar, band):
    """Rate, drive variants (retained-mean and equilibrium-drive normalization), BOLD and covariance accounting for
    one arm; r in per second, Nd the direct-input drive per second."""
    s, F, bins, sc = br.stats(r, keep, band=band)
    obs = {}                                                             # (observation, variant) -> (coefficients, stats)
    A = dict(rate=dict(br.summarize(s), spectrum=s["spectrum"].tolist()), drive={}, bold={}, bold_eqnorm={}, halves=[])
    for hm in halves:
        sh, _, bh, _ = br.stats(r, hm, tot_flag=False, band=band)
        A["halves"].append(dict(mean=sh["mean"].tolist(), power=sh["power"].tolist(), fc_upper_mean=float(np.nanmean(br.upper(sh["fc"]))),
                                n_bins=int(bh.size), bins_first_last=[float(bh[0]), float(bh[-1])]))
    lr = G * (W @ (r * ts)); loc = (M * r * ts + tonic + comp[:, None]) / ts
    lr_star = G * (W @ (rstar * ts)); loc_star = (M * rstar * ts + tonic + comp) / ts
    for vname in ("full", "no_direct", "no_long_range"):
        X = loc + (lr / ts if vname != "no_long_range" else 0.0) + (Nd if vname != "no_direct" else 0.0)
        Xs = loc_star + (lr_star / ts if vname != "no_long_range" else 0.0)
        if vname == "full":
            Ffull, _, scX = br.coeffs(X[:, keep], band=band)
            p_full = np.diag(br.cov_of(Ffull, Ffull, scX))
        for key, norm, dkey in (("bold", X[:, keep].mean(1), "drive"), ("bold_eqnorm", Xs, None)):
            if not np.all(np.isfinite(norm)) or np.any(norm <= 0):
                A[key][vname] = dict(failure="nonpositive or nonfinite normalization; observation not computed",
                                     normalization_per_s=np.where(np.isfinite(norm), norm, None).tolist())
                if dkey:
                    A[dkey][vname] = A[key][vname]
                continue
            u = X / norm[:, None]
            sdv, Fdv, _, _ = br.stats(u, keep, tot_flag=False, band=band)
            if dkey:
                A[dkey][vname] = dict(mean_per_s=norm.tolist(), equilibrium_drive_per_s=Xs.tolist(), **br.summarize(sdv))
                obs[(dkey, vname)] = (Fdv, sdv)
            yb = np.array([hd.linear_exact(ui - 1, nk.STORE_S) for ui in u])
            sb, Fb, _, _ = br.stats(yb, keep, tot_flag=False, band=band)
            obs[(key, vname)] = (Fb, sb)
            sb["low"] = sdv["low"] | (sb["power"] <= 0)
            A[key][vname] = dict(br.summarize(sb), normalization_per_s=norm.tolist())
            del u, yb
        del X
    acc_F = {}
    for k_, Y in (("local", loc), ("long_range", lr / ts), ("direct", Nd)):
        acc_F[k_], _, scA = br.coeffs(Y[:, keep], band=band)
    terms = ("local", "long_range", "direct"); A["accounting"] = []
    for i in range(82):
        Cn = [[float(br.cov_of(acc_F[a][i:i + 1], acc_F[b][i:i + 1], scA)[0, 0]) for b in terms] for a in terms]
        tot = float(np.sum(Cn))
        A["accounting"].append(dict(cov=Cn, unnormalized_full_drive_power=float(p_full[i]),
                                    identity_rel=abs(tot - p_full[i]) / p_full[i] if p_full[i] > 0 else None))
    A["accounting_identity_max_rel"] = max((x["identity_rel"] for x in A["accounting"] if x["identity_rel"] is not None), default=None)
    return A, F, s, sc, obs


def paired(FP, sP, FJ, sJ, sc):
    Cpj = br.cov_of(FP, FJ, sc)
    pd = sP["power"] + sJ["power"] - 2 * np.diag(Cpj)
    Fd = FP - FJ; pd_direct = np.diag(br.cov_of(Fd, Fd, sc))
    sfc = br.upper(sP["fc"]) - br.upper(sJ["fc"]); dfc = np.abs(sfc)
    return dict(power_ratio=(sP["power"] / sJ["power"]).tolist(), signed_power_difference=(sP["power"] - sJ["power"]).tolist(),
                band_power_of_difference=pd_direct.tolist(),
                band_power_of_difference_over_full=(pd_direct / sP["power"]).tolist(),
                covariance_identity_max_abs=float(np.max(np.abs(pd - pd_direct))),
                covariance_identity_max_rel_to_sum=float(np.max(np.abs(pd - pd_direct) / np.maximum(sP["power"] + sJ["power"], np.finfo(float).tiny))),
                paired_band_correlation=(np.diag(Cpj) / np.sqrt(sP["power"] * sJ["power"])).tolist(),
                fc_signed_difference=dict(mean=float(np.nanmean(sfc)), median=float(np.nanmedian(sfc))),
                fc_abs_difference=dict(max=float(np.nanmax(dfc)), median=float(np.nanmedian(dfc))),
                fc_edge_correlation=float(np.corrcoef(br.upper(sP["fc"]), br.upper(sJ["fc"]))[0, 1]))


def analyze(c, level, burn=BURN, ret=RET, band=BAND):
    fP, fV, meta = load_validated(c, level, burn, ret)
    check_pins(meta["launch"])
    fB, bmeta = br.load_validated(NAME, GNAME, level, burn, ret)
    if bmeta["cache"]["sha256"] != meta["launch"]["baseline"][level]["cache"]["sha256"]:
        raise RuntimeError("baseline cache differs from the pinned baseline")
    R, net, xs, eq, prov, labels = n82.build82(NAME, meta["identity"]["G"])
    for m_ in (meta, bmeta):
        if json.dumps(ck._clean(eq), sort_keys=True) != json.dumps(m_["setup"], sort_keys=True):
            raise RuntimeError("rebuilt setup differs from a saved integration setup")
    ts = R["ts"]; T = fP.shape[1]
    rstar = np.array(bmeta["filter_initialization"]["r_star_native"])
    if not np.array_equal(rstar, nfd.rate_observation(net, xs.reshape(82, -1))):
        raise RuntimeError("baseline r* differs from the rebuilt equilibrium")
    t = (np.arange(T) + 1) * nk.STORE_S
    keep = (t >= burn - 1e-12) & (t < burn + ret - 1e-12)
    halves = [(t >= burn + k * ret / 2 - 1e-12) & (t < burn + (k + 1) * ret / 2 - 1e-12) for k in range(2)]
    M, _, _ = sd.drive_constants(dict(R["pt"], par=float(R["pt"]["par"])))
    tonic = float(nfd.tonic(net)[0]); W, G, m = net["W"], net["G"], np.array(net["m"])
    comp = -G * (W @ m)
    Nd = c * np.array(fB[3])
    out = dict(model=NAME, coupling=GNAME, G=G, multiplier=c, level=level, dt_s=meta["identity"]["dt_s"], labels=labels,
               grid=dict(window_s=[burn, burn + ret], n_samples=int(keep.sum()), store_s=nk.STORE_S, band_hz=list(band)),
               arms={}, paired={}, residuals={}, scaling_checks={})
    rP = np.array(fP) / ts
    A, FP, sP, sc, oP = arm_analysis(rP, Nd, keep, halves, M, tonic, comp, W, G, ts, rstar / ts, band)
    out["arms"]["PING"] = A
    del rP
    rL = (rstar[:, None] + c * (np.array(fB[1]) - rstar[:, None])) / ts
    A, FJ, sJ, _, oJ = arm_analysis(rL, Nd, keep, halves, M, tonic, comp, W, G, ts, rstar / ts, band)
    out["arms"]["Jlin"] = A
    s1, _, _, _ = br.stats(np.array(fB[1]) / ts, keep, tot_flag=False, band=band)
    out["scaling_checks"] = dict(
        rate_power_over_c2_baseline_max_rel=float(np.max(np.abs(sJ["power"] / (c * c * s1["power"]) - 1))),
        rate_fc_max_abs_change=float(np.nanmax(np.abs(br.upper(sJ["fc"]) - br.upper(s1["fc"])))))
    del rL, s1
    out["grid"]["n_bins"] = int(np.sum(nc.band_bins(np.fft.rfftfreq(int(keep.sum()), nk.STORE_S), band)))
    out["paired"]["PING_vs_Jlin"] = paired(FP, sP, FJ, sJ, sc)              # neural rate
    for key in sorted(set(oP) & set(oJ)):                                 # time-paired drive and BOLD observations
        out["paired"][f"PING_vs_Jlin/{key[0]}_{key[1]}"] = paired(oP[key][0], oP[key][1], oJ[key][0], oJ[key][1], sc)
    expected = {(o, v) for o in ("drive", "bold", "bold_eqnorm") for v in ("full", "no_direct", "no_long_range")}
    out["paired_not_computed"] = {f"{k[0]}_{k[1]}": {arm: out["arms"][arm][k[0]].get(k[1], {}).get("failure", "computed")
                                                     for arm in ("PING", "Jlin")}
                                  for k in sorted(expected - (set(oP) & set(oJ)))}
    mu_ref = abs(nk.reduced_setup(NAME, n82.CONDITION)["lam"].real)
    sstar = nfd.sender(net, xs.reshape(82, -1)).astype(float)
    a1 = np.array(bmeta["sender_means"]["Jacobian_linear"])
    for arm, am in (("PING", np.array(meta["sender_means"]["PING"])), ("Jlin", sstar + c * (a1 - sstar))):
        delta = G * (W @ (am - m))
        sh, fails = [], {}
        for i, d in enumerate(delta):
            try:
                x = ck.lam_shift(NAME, float(R["pt"]["par"]), R["x0"], float(d))
                if not np.isfinite(x):
                    raise FloatingPointError("non-finite critical pair")
                sh.append([x.real, x.imag])
            except Exception as e:                                       # optional diagnostic; never fails the sweep
                sh.append(None); fails[i] = repr(e)
        ok = [abs(x[0]) for x in sh if x is not None]
        out["residuals"][arm] = dict(sender_mean=am.tolist(), residual_mean_input_native=delta.tolist(),
                                     shifted_isolated_equilibrium=dict(
                                         description="isolated NMM1 node re-solved at p + residual mean input; shift of its "
                                                     "critical pair (per s). Not the coupled Jacobian and not a diagnosis of "
                                                     "the noisy trajectory.",
                                         lambda_shift_per_s=sh, failures=fails,
                                         max_abs_real_shift_over_decay=float(max(ok) / mu_ref) if ok else None))
    lo1, hi1 = np.array(bmeta["raw_rate_min"][1]), np.array(bmeta["raw_rate_max"][1])
    lo, hi = rstar + c * (lo1 - rstar), rstar + c * (hi1 - rstar)
    outside = (lo < 0) | (hi > sn._RMAX)
    out["linearized_range"] = dict(raw_min_per_s=(lo / ts).tolist(), raw_max_per_s=(hi / ts).tolist(),
                                   below_zero_nodes=int(np.sum(lo < 0)), above_rmax_nodes=int(np.sum(hi > sn._RMAX)),
                                   time_fraction_outside=[0.0 if not o_ else None for o_ in outside],
                                   convention="affine map of the baseline raw extrema; a node within range has zero violation "
                                              "fraction, a node outside has known occurrence and an unavailable raw fraction "
                                              "(not inferred from filtered caches)")
    out["voltage"] = meta["voltage"]
    keepv = (np.asarray(meta["voltage_cache"]["shape"])[-1])
    tv = (np.arange(keepv) + 1) * DIAG_S
    kv = (tv >= burn - 1e-12) & (tv < burn + ret - 1e-12)
    spec = {}
    for j, node in enumerate(meta["voltage_cache"]["nodes"]):
        for p, pop in enumerate(POPS):
            fw, pw = welch(np.asarray(fV[j, p][kv]), fs=1 / DIAG_S, nperseg=int(round(10.0 / DIAG_S)))
            sel = fw <= 200.0
            spec[f"{node}/{pop}"] = dict(peak_hz=float(fw[sel][1:][np.argmax(pw[sel][1:])]), psd_mV2_per_Hz=pw[sel].tolist())
    out["voltage_traces"] = dict(nodes=meta["voltage_cache"]["nodes"], labels=meta["voltage_cache"]["labels"],
                                 welch_hz=fw[sel].tolist(), welch_segment_s=10.0, spectra=spec)
    out["setup"] = {k: v for k, v in meta["setup"].items() if k not in ("spectrum", "x_star")}
    out["cache"] = meta["cache"]; out["voltage_cache"] = meta["voltage_cache"]; out["wall_s"] = meta["wall_s"]
    out["baseline"] = meta["launch"]["baseline"][level]
    out["peak_rss_MB_analysis"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    json.dump(ck._clean(out), open(os.path.join(RUNS, tag(c, level) + "_analysis.json"), "w"), allow_nan=False)
    return out


def step_check(c, f, arms=("PING", "Jlin")):
    """Released bounds per amplitude (power < 1%, max |dFC| < 0.01, rate mean < 1%) on all assessed rate, drive and
    BOLD channels of both arms, plus voltage RMS and exact-remainder RMS (< 1% relative when nonzero)."""
    ch = dict(power_rel=[], fc_abs=[], rate_mean_rel=[], voltage_rms_rel=[], remainder_rms_rel=[])
    flagged, changed, failures = [], [], []
    for arm in arms:
        a, b = c["arms"][arm], f["arms"][arm]
        blocks = [("rate", a["rate"], b["rate"])]
        for key in ("drive", "bold", "bold_eqnorm"):
            for v in sorted(set(a[key]) | set(b[key])):
                x, y = a[key].get(v, dict(failure="missing")), b[key].get(v, dict(failure="missing"))
                if "failure" in x or "failure" in y:
                    failures.append(f"{arm}/{key}_{v}")
                else:
                    blocks.append((f"{key}_{v}", x, y))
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
        for m1, m2 in zip(a["rate"]["mean"], b["rate"]["mean"]):
            if m2 != 0:
                ch["rate_mean_rel"].append(abs(m1 / m2 - 1))
    for pop in POPS:
        vc, vf = c["voltage"][pop], f["voltage"][pop]
        for k_, x1, x2 in (("voltage_rms_rel", vc["rms_dv"], vf["rms_dv"]), ("remainder_rms_rel", vc["remainder"]["rms"], vf["remainder"]["rms"])):
            ch[k_] += [abs(p / q - 1) for p, q in zip(x1, x2) if q != 0]
    res = {k: dict(max=max(v) if v else None, n_assessed=len(v),
                   status="UNASSESSED" if not v else ("pass" if max(v) < (0.01) else "FAIL")) for k, v in ch.items()}
    res.update(low_band_fraction_series=flagged, flag_changed_failed=changed, normalization_failures=failures)
    st = [res[k]["status"] for k in ch]; un = [k for k in ch if res[k]["status"] == "UNASSESSED"]
    if "FAIL" in st or changed:
        res["overall"] = "FAIL"
    elif len(un) == len(ch):
        res["overall"] = "UNASSESSED"
    elif un or flagged or failures:
        res["overall"] = "pass on assessed channels"
        res["scope"] = dict(unassessed_criteria=un, n_flagged_series=len(flagged), n_normalization_failures=len(failures))
    else:
        res["overall"] = "pass"
    return res


# ------------------------------------------------------------------ batch ---------------------
def launch_record():
    head = subprocess.run(["git", "-C", n82.HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", n82.HERE, "status", "--porcelain", "--", "."], capture_output=True, text=True).stdout
    dn, s = diag_nodes()
    return dict(started=time.strftime("%Y-%m-%d %H:%M:%S %Z"), git_head=head, ping_tree_clean=not dirty.strip(), sources=sources(),
                setup_hashes=n82.setup_hashes(), spec_sha256=sha(SPEC), caps=CAPS, multipliers=list(MULTS),
                sigma0_native=nc.SIGMA0[NAME], baseline={lv: baseline_record(lv) for lv in LEVELS},
                diagnostic_nodes=dn, diagnostic_in_strength=[float(s[i]) for i in dn],
                env=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__))


def jobs():
    return [(c, lv) for c in MULTS for lv in LEVELS]


def job(args):
    c, level, launch, burn, ret = args[:5]
    band = args[5] if len(args) > 5 else BAND
    meta = integrate(c, level, launch, burn, ret)
    out = analyze(c, level, burn, ret, band)
    return (c, level), meta["wall_s"], meta["cache"]["bytes"] + meta["voltage_cache"]["bytes"], out["peak_rss_MB_analysis"]


def sidecar_account(j):
    p = os.path.join(RUNS, tag(*j) + ".json")
    if not os.path.exists(p):
        return None
    m = json.load(open(p))
    return m["wall_s"], m["cache"]["bytes"] + m["voltage_cache"]["bytes"]


ANALYSIS_H = 0.1                                      # per-pair analysis allowance in the elapsed projection


def main_run(burn=BURN, ret=RET, out_name="sweep82_batch.json", executor=None):
    """Pair-synchronous: for each c in ascending order run coarse and fine concurrently, finish both analyses,
    evaluate and save that pair's step check, then submit the next c. Stop before the next pair after a failed run,
    a failed step check or a projected cap breach. A drive-normalization failure is an observation failure only."""
    os.makedirs(RUNS, exist_ok=True)
    for suffix in ("_launch.json", "_log.json", ".json"):
        if os.path.exists(os.path.join(OUT, out_name.replace(".json", suffix))):
            raise SystemExit(f"refusing to overwrite batch output {out_name.replace('.json', suffix)}")
    launch = launch_record()
    if not launch["ping_tree_clean"]:
        raise SystemExit("launch requires a clean committed ping tree")
    check_pins(launch)
    json.dump(launch, open(os.path.join(OUT, out_name.replace(".json", "_launch.json")), "w"), indent=1)
    t0 = time.time(); done = {}; walls = 0.0; bytes_ = 0; log = []; checks = {}; not_launched = list(MULTS)
    T = int(round((burn + ret) / nk.STORE_S)); Tv = int(round((burn + ret) / DIAG_S))
    est_bytes = 82 * T * 8 + 6 * Tv * 8 + 256
    est_wall = lambda lv: EST_HOURS_1100[lv] * 3600 * (burn + ret) / 1100.0
    def save():
        json.dump(dict(launch=launch, log=log, step_checks=checks, totals=dict(integration_hours=walls / 3600, cache_GB=bytes_ / 1e9)),
                  open(os.path.join(OUT, out_name.replace(".json", "_log.json")), "w"), indent=1, default=str)
    ex = executor if executor is not None else ProcessPoolExecutor(CAPS["workers"])
    try:
        for c in MULTS:
            res_b = bytes_ + 2 * est_bytes; res_w = walls + sum(est_wall(lv) for lv in LEVELS)
            finish_h = (time.time() - t0) / 3600 + max(est_wall(lv) for lv in LEVELS) / 3600 + ANALYSIS_H
            if res_b > CAPS["cache_GB"] * 1e9 or res_w > CAPS["integration_hours"] * 3600 or finish_h > CAPS["elapsed_hours"]:
                log.append(dict(t=time.strftime("%H:%M:%S"), event="cap would be exceeded; remaining amplitudes not launched",
                                multiplier=c, reserved_GB=res_b / 1e9, reserved_hours=res_w / 3600, projected_finish_h=finish_h))
                break
            futs = {ex.submit(job, (c, lv, launch, burn, ret)): (c, lv) for lv in LEVELS}
            not_launched.remove(c)
            log.append(dict(t=time.strftime("%H:%M:%S"), event="launched pair", multiplier=c)); save()
            failed = False
            for fu in as_completed(futs):
                j = futs[fu]
                acct = sidecar_account(j)
                if acct is not None:
                    walls += acct[0]; bytes_ += acct[1]
                try:
                    k, wall, nb, rss = fu.result()
                    done[j] = dict(wall_s=wall, bytes=nb, peak_rss_MB=rss)
                    log.append(dict(t=time.strftime("%H:%M:%S"), event="completed", job=j, wall_s=wall))
                except Exception as e:
                    failed = True
                    done[j] = dict(error=repr(e), integration_saved=acct is not None)
                    log.append(dict(t=time.strftime("%H:%M:%S"), event="failed", job=j, error=repr(e), integration_saved=acct is not None))
                print(log[-1], flush=True); save()
            if not failed:
                a, b = (json.load(open(os.path.join(RUNS, tag(c, lv) + "_analysis.json"))) for lv in LEVELS)
                checks[str(c)] = step_check(a, b)
                log.append(dict(t=time.strftime("%H:%M:%S"), event="step check", multiplier=c, overall=checks[str(c)]["overall"]))
                print(log[-1], flush=True); save()
                failed = checks[str(c)]["overall"] == "FAIL"
            if failed:
                log.append(dict(t=time.strftime("%H:%M:%S"), event="pair failed; no further amplitudes", multiplier=c)); save()
                break
    finally:
        if executor is None:
            ex.shutdown()
    res = dict(launch=launch, log=log, runs={f"{k[0]}/{k[1]}": v for k, v in done.items()}, step_checks=checks,
               not_launched=not_launched,
               totals=dict(integration_hours=walls / 3600, cache_GB=bytes_ / 1e9, elapsed_hours=(time.time() - t0) / 3600))
    save()
    json.dump(ck._clean(res), open(os.path.join(OUT, out_name), "w"), indent=1, allow_nan=False, default=str)
    return res


# ------------------------------------------------------------------ preflight -----------------
def main_timing(seconds=2.0, mults=(1, 100), out_name="timing_sweep82_final.json"):
    """Measured cost of the full-only kernel with diagnostics on the real streams (one process)."""
    os.makedirs(OUT, exist_ok=True)
    pre = dict(sources=sources(), git_head=subprocess.run(["git", "-C", n82.HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               ping_tree_clean=not subprocess.run(["git", "-C", n82.HERE, "status", "--porcelain", "--", "."], capture_output=True, text=True).stdout.strip())
    R, net, xs, eq, prov, labels = n82.build82(NAME, n82.couplings(NAME)[GNAME])
    dn, _ = diag_nodes(); rows = []
    for level in LEVELS:
        ident = br.identity(NAME, GNAME, level)
        run_full(R, net, nc.SIGMA0[NAME], ident["dt_s"], 0.01, 0.01, increments(level), ident["agg"], xs, dn)   # compile
        for c in mults:
            t0 = time.time()
            o = run_full(R, net, c * nc.SIGMA0[NAME], ident["dt_s"], seconds / 2, seconds / 2, increments(level), ident["agg"], xs, dn)
            wall = time.time() - t0; nsteps = int(round(seconds / ident["dt_s"]))
            rows.append(dict(level=level, multiplier=c, dt_s=ident["dt_s"], seconds=seconds, wall_s=wall, us_per_step=wall / nsteps * 1e6,
                             projected_1100s_h=wall / nsteps * int(round(1100 / ident["dt_s"])) / 3600,
                             finite=bool(np.all(np.isfinite(o["f"]))), peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6))
            print(rows[-1], flush=True)
    head = subprocess.run(["git", "-C", n82.HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    proj = {lv: max(r["projected_1100s_h"] for r in rows if r["level"] == lv) for lv in LEVELS}
    res = dict(rows=rows, projected_hours_per_run=proj, summed_hours_8_runs=len(MULTS) * sum(proj.values()),
               pre_run=pre, git_head_after=head, sources_after=sources(), cache_bytes_per_run=82 * 1_100_000 * 8 + 6 * 5_500_000 * 8,
               env=dict(python=platform.python_version(), numpy=np.__version__, numba=numba.__version__))
    json.dump(res, open(os.path.join(OUT, out_name), "w"), indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=("timing", "run")); a = ap.parse_args()
    main_timing() if a.mode == "timing" else main_run()
