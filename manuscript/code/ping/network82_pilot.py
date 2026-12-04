"""Stage B compact pilot driver (stage_B_preflight_request.md, Kaiti, 56614cc): NMM1, alpha = 0, 3G*, zero noise,
RK4 at 1, 0.5 and 0.25 ms, IC keys 402-409, 2100 s, windows [100,1100) and [1100,2100). PRODUCTION IS NOT RELEASED;
this module is exercised by its preflight only.

Each job integrates one (level, IC) record into newly designated disposable scratch with the unchanged kernel
(network82_rk4.run_rk4), writes its permanent sidecar, extracts a compact archive, validates the archive by reloading
it, and only then deletes the raw arrays, recording their hash, size and deletion status. A failed extraction or
validation keeps the raw arrays and stops new submissions.

The extraction reproduces the frozen Stage A reduction (network82_coarse_screen.reduce_record) with the same
network82_auto / network_full estimators and additionally keeps: secondary-band Hann coefficients, the native 0.5-ms
band coefficients behind E_cadence, normalization means, total variances and low-band masks, modal statistics with
full PLV matrices and ACFs, binned per-node rate spectra (declared grid), 1-s demodulated phase/envelope traces, and
phase statistics under the repaired no-gap convention (phase_stats_v2). Frozen modules are imported, never modified.
"""
import json, os, time, resource, hashlib, shutil
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import multiprocessing as mp
import numpy as np
import network82_het as h
import network82_rk4 as rk
import network82_rk4_run as rr
import network82_coarse_screen as cs
import network82_auto as au
from network82_auto import ck, nc, nfu, sha, _steps, STORE_Z, BURN, WIN, ARMS, NAME, BAND, BAND2

HERE = au.HERE
LEVELS = cs.LEVELS
ICS = tuple(range(402, 410))
OUT = os.path.join(rk.OUT, "pilot")
DIRS = dict(out=OUT, archive=os.path.join(OUT, "archive"), scratch=os.path.join(au.ne.CACHE, "rk4_82_pilot_scratch"))
RELEASE = os.path.join(au.NOTES, "2026-10-16_kaiti_statistical_steps", "stage_B_preflight_request.md")
ALPHA, GTAG = rr.ALPHA, rr.GTAG
SPEC_LOG_EDGES = np.logspace(-3, np.log10(500.0), 241)          # 240 log bins, 1 mHz to 500 Hz
SPEC_CARRIER_EDGES = np.round(np.arange(30.0, 35.0 + 1e-9, 0.01), 6)   # 500 bins of 10 mHz around the carrier
TRACE_S = 1.0
CAPS = dict(workers=2, compute_hours=4.5, elapsed_hours=3.0, output_GB=5.0, scratch_GB=24.0, rss_GB=40.0)   # proposed, not released
NOT_RECONSTRUCTABLE = ["raw rates at 1 ms / 0.5 ms", "raw modal coordinates at 1 ms", "time-domain drive and BOLD series",
                       "Hann coefficients outside the primary and secondary bands", "spectra finer than the declared grids",
                       "demodulated phase/envelope finer than 1 s", "carrier-template and injection controls (not computed)"]


# ------------------------------------------------------------------ identity ------------------
def tag(level, ic):
    return f"pilot82_{NAME}_a{ALPHA:g}_{GTAG}_ic{ic}_{level}"


def raw_paths(level, ic, dirs=DIRS):
    return {k: os.path.join(dirs["scratch"], f"{tag(level, ic)}_{k}.npy") for k in ("r", "zp", "zc")}


def sidecar_path(level, ic, dirs=DIRS):
    return os.path.join(dirs["archive"], tag(level, ic) + "_sidecar.json")


def archive_paths(level, ic, dirs=DIRS):
    b = os.path.join(dirs["archive"], tag(level, ic))
    return b + "_archive.npz", b + "_archive.json", b + "_retention.json"


def sources():
    s = cs.sources()
    s["network82_pilot.py"] = sha(os.path.join(HERE, "network82_pilot.py"))
    return s


def pins():
    p = rr.pins()
    p["sources"] = sources()
    p["inputs"]["stage_B_preflight_request"] = sha(RELEASE) if os.path.exists(RELEASE) else None
    return p


def check_pins(launch):
    now = pins()
    bad = [f"{g}/{k}" for g in ("sources", "inputs", "setup") for k in sorted(set(now[g]) | set(launch.get(g, {})))
           if now[g].get(k) != launch.get(g, {}).get(k)]
    if bad:
        raise RuntimeError(f"pinned sources, inputs or setup changed since launch: {bad}")


def identity(level, ic, burn=BURN, win=WIN):
    d = cs.identity(level, burn, win); d.update(ic=ic, role="Stage B pilot record (compact archive)")
    return d


def expected_arrays(level, burn=BURN, win=WIN, N=82):
    return cs.expected_arrays(level, burn, win, N)


# ------------------------------------------------------------------ integration ---------------
def integrate(level, ic, launch, dirs=DIRS, burn=BURN, win=WIN, kernel=None):
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    arr, side = raw_paths(level, ic, dirs), sidecar_path(level, ic, dirs)
    if any(os.path.exists(p) for p in list(arr.values()) + [side] + list(archive_paths(level, ic, dirs))):
        raise RuntimeError(f"refusing to overwrite {tag(level, ic)}")
    check_pins(launch)
    L = LEVELS[level]
    R, Rs, net, rcsr, prov = h.setup(au.GS[GTAG], ALPHA)
    init = h.initial_conditions(R, Rs, net, ic)
    N = net["N"]; ident = identity(level, ic, burn, win)
    shapes = {k: v[0] for k, v in expected_arrays(level, burn, win, N).items()}
    t0 = time.time()
    try:
        mm = {k: np.lib.format.open_memmap(arr[k], "w+", np.float64 if k == "r" else np.complex128, tuple(shapes[k])) for k in arr}
        def sink(kind, start, block):
            mm[kind][..., start:start + block.shape[-1]] = block
        o = rk.run_rk4(R, Rs, net, rcsr, L["dt_s"], burn, win, init, L["store_r"], STORE_Z, sink, kernel=kernel)
        for v in mm.values():
            v.flush()
        del mm
    except Exception as e:
        json.dump(ck._clean(dict(tag=tag(level, ic), status="failed", error=repr(e), identity=ident, launch=launch, elapsed_s=time.time() - t0,
                                 allocated_bytes=sum(os.path.getsize(p) for p in arr.values() if os.path.exists(p)),
                                 note="partial arrays kept in scratch; not valid data; no automatic restart")), open(side, "w"), indent=1)
        raise
    caches = {k: dict(path=os.path.relpath(p, HERE), sha256=sha(p), bytes=os.path.getsize(p)) for k, p in arr.items()}
    meta = dict(tag=tag(level, ic), status="complete", identity=ident, launch=launch, structure=prov, wall_s=time.time() - t0, caches=caches,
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


def load_raw(level, ic, dirs=DIRS, burn=BURN, win=WIN, block=1_000_000):
    """Raw scratch record with the Stage A validation: status, pins, identity, filter coefficients, reduction, initial
    state, filter initialization, shapes, dtypes, path, size, hash, finiteness."""
    arr, side = raw_paths(level, ic, dirs), sidecar_path(level, ic, dirs)
    meta = json.load(open(side))
    if meta.get("status") != "complete":
        raise RuntimeError(f"{meta['tag']}: status {meta.get('status')!r}")
    check_pins(meta["launch"])
    if not au._same(meta["identity"], identity(level, ic, burn, win)):
        raise RuntimeError(f"{meta['tag']}: identity differs from the specified setting")
    if not np.array_equal(np.array(meta["filter_coefficients"]), nc.butter2_lowpass(nc.AA_CUTOFF_HZ, LEVELS[level]["dt_s"])):
        raise RuntimeError(f"{meta['tag']}: filter coefficients do not match the recorded step")
    R, Rs, net, _, _ = h.setup(au.GS[GTAG], ALPHA)
    if not au._same(meta["reduction"], h.reduction_record(R, Rs, net)):
        raise RuntimeError(f"{meta['tag']}: reduction differs from the intended setup")
    init = h.initial_conditions(R, Rs, net, ic)
    if not (np.array_equal(np.array(meta["initial"]["x"]), init["x"]) and np.array_equal(np.array([complex(*c) for c in meta["initial"]["z"]]), init["z"])):
        raise RuntimeError(f"{meta['tag']}: initial state differs")
    fi = meta["filter_initialization"]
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


# ------------------------------------------------------------------ phase, repaired -----------
def phase_stats_v2(z, R0, w0, W1, t1, block_s=100.0, store=1e-3):
    """network82_coarse_screen.phase_stats under the declared no-gap convention: a node's whole-window phase,
    frequency and locking are assessed only if its demodulated amplitude exceeds 0.05 R0 at every sample (coverage 1);
    otherwise they are None (unassessed). Invalid nodes and pairs are excluded, not counted as unlocked; the global
    locking label exists only when every node is valid. Also returns 1-s block means of the demodulated signal."""
    u = np.empty(z.shape, complex)
    for i in range(z.shape[0]):
        u[i] = cs._lowpass(np.asarray(z[i]) * np.exp(-1j * w0 * t1), cs.LP_HZ, store)
    nt = int(round(TRACE_S / store)); ntr = u.shape[1] // nt
    trace = u[:, :ntr * nt].reshape(u.shape[0], ntr, nt).mean(2)
    env_trace = np.abs(u[:, :ntr * nt]).reshape(u.shape[0], ntr, nt).mean(2)
    out = {}; plvs = {}
    N = len(R0); iu = np.triu_indices(N, 1)
    for w, wm in W1.items():
        uw = u[:, wm]; tw = t1[wm]; amp = np.abs(uw)
        above = amp > cs.COVER_FRAC * R0[:, None]
        cover = above.mean(1); valid = above.all(1)
        nb = int(round(block_s / store)); nblk = uw.shape[1] // nb
        blk_rms = np.sqrt((amp[:, :nblk * nb].reshape(N, nblk, nb) ** 2).mean(2))
        f_hz = np.full(N, np.nan); disp = np.full(N, np.nan)
        tc = tw - tw.mean()
        if valid.any():
            ph = np.unwrap(np.angle(uw[valid]), axis=1)
            slope = (ph - ph.mean(1, keepdims=True)) @ tc / (tc @ tc)
            f_hz[valid] = (w0 + slope) / (2 * np.pi)
            rel = ph - ph.mean(0, keepdims=True)
            disp[valid] = rel[:, -1] - rel[:, 0]
        E = uw / np.where(amp > 0, amp, 1.0)
        plv = np.abs(E @ E.conj().T) / uw.shape[1]
        plv[~valid, :] = np.nan; plv[:, ~valid] = np.nan
        df = np.abs(f_hz[:, None] - f_hz[None, :])
        vp = valid[iu[0]] & valid[iu[1]]
        locked = (plv[iu] >= cs.LOCK_PLV) & (df[iu] <= cs.LOCK_DF_HZ) & vp
        kur = np.abs(E.mean(0)) if valid.all() else None
        kur_sub = np.abs(E[valid].mean(0)) if valid.any() else None
        osc = (blk_rms > cs.OSC_FRAC * R0[:, None]).all(1) & np.where(valid, (f_hz >= 20) & (f_hz <= 50), False)
        out[w] = dict(envelope_rms_over_R0=(np.sqrt((amp ** 2).mean(1)) / R0).tolist(), envelope_min_over_R0=(amp.min(1) / R0).tolist(),
                      phase_coverage=cover.tolist(), phase_valid=valid.tolist(), freq_hz=[None if not v else float(x) for x, v in zip(f_hz, valid)],
                      freq_spread_hz=dict(sd=float(np.std(f_hz[valid])) if valid.any() else None, range=float(np.ptp(f_hz[valid])) if valid.any() else None),
                      net_relative_phase_displacement_rad=[None if not v else float(x) for x, v in zip(disp, valid)],
                      plv_mean=float(np.nanmean(plv[iu][vp])) if vp.any() else None,
                      plv_quantiles=np.quantile(plv[iu][vp], [0, .1, .5, .9, 1]).tolist() if vp.any() else None,
                      locked_pair_fraction=float(locked.sum() / vp.sum()) if vp.any() else None, n_valid_pairs=int(vp.sum()),
                      kuramoto_mean=None if kur is None else float(kur.mean()), kuramoto_sd=None if kur is None else float(kur.std()),
                      kuramoto_valid_subset=None if kur_sub is None or kur is not None else dict(mean=float(kur_sub.mean()), sd=float(kur_sub.std()), node_mask=valid.tolist()),
                      oscillatory=[None if not v else bool(o) for o, v in zip(osc, valid)], n_oscillatory=int(osc.sum()), n_phase_valid=int(valid.sum()),
                      global_locking_label=None if not valid.all() else bool(locked.all()),
                      relative_phase_convention="unwrapped only for nodes without a gap; differences not formed across a gap")
        plvs[w] = plv
    return out, dict(plv=plvs, trace=trace, env_trace=env_trace)


# ------------------------------------------------------------------ extraction ----------------
def _bins(f, P, edges):
    idx = np.digitize(f, edges) - 1
    ok = (idx >= 0) & (idx < len(edges) - 1)
    s = np.bincount(idx[ok], weights=P[ok], minlength=len(edges) - 1); c = np.bincount(idx[ok], minlength=len(edges) - 1)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def extract(r, zp, zc, dt_int, store_r, filter_init, R, Rs, net, burn=BURN, win=WIN):
    """Compact extraction. Arrays (dict of numpy arrays, archive) and summaries (JSON-able dict). The primary-band
    coefficients, masks, powers, FC and E rows are computed with the same expressions as the frozen reduction."""
    W, G, m, N, ts = net["W"], net["G"], np.array(net["m"]), net["N"], R["ts"]
    M, _, _ = au.sd.drive_constants(dict(R["pt"], par=float(R["pt"]["par"])))
    tonic = np.array(au.nfd.tonic(net), float); comp = -G * (W @ m)
    half = abs(store_r - 5e-4) < 1e-15
    T1 = r.shape[2] // 2 if half else r.shape[2]
    t1, W1, norm1 = au.grid(T1, 1e-3, burn, win)
    if half:
        t05, W05, norm05 = au.grid(r.shape[2], 5e-4, burn, win)
        if not np.array_equal(t05[1::2], t1):
            raise RuntimeError("0.5-ms grid does not decimate onto the 1-ms grid")
    A = {}; S = dict(windows={w: [float(t1[wm][0]), float(t1[wm][-1])] for w, wm in W1.items()}, bands=dict(primary=list(BAND), secondary=list(BAND2)),
                     norm_means={}, rows={}, failures=[], half_ms_channel=bool(half))
    coeffs, tot = {}, {}
    scale = None
    for ai, a in enumerate(ARMS):
        r1 = np.array(r[ai][:, 1::2]) if half else np.array(r[ai])
        lr1 = au.lr_blocks(W, G, r1)
        if half:
            rh = np.array(r[ai]); lrh = au.lr_blocks(W, G, rh)
        kr = np.array([nfu.const_rate_series(float(r1[i][norm1].mean()), float(filter_init[a][i]), dt_int, 1e-3, T1) for i in range(N)])
        lrk = au.lr_blocks(W, G, kr)
        for i in range(N):
            s1, mu = au._obs(r1[i], lr1[i], M, tonic[i], comp[i], ts, norm1, 1e-3)
            S["norm_means"][f"{a}/node{i}"] = mu
            for v, m_ in mu.items():
                if not (np.isfinite(m_) and m_ > 0):
                    S["failures"].append(dict(arm=a, node=i, variant=v, mean=m_ if np.isfinite(m_) else None))
            sh = au._obs(rh[i], lrh[i], M, tonic[i], comp[i], ts, norm05, 5e-4)[0] if half else None
            sk = au._obs(kr[i], lrk[i], M, tonic[i], comp[i], ts, norm1, 1e-3)[0]
            for key, y in s1.items():
                for w, wm in W1.items():
                    yw = y[wm]; n = yw.size
                    wnd = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
                    Y = np.fft.rfft((yw - yw.mean()) * wnd); f = np.fft.rfftfreq(n, 1e-3)
                    tol = 1e-6 * (f[1] - f[0])
                    s_1 = nc.band_bins(f, BAND); s_2 = (f >= BAND2[0] - tol) & (f < BAND2[1] - tol)
                    scale = 2 * 1e-3 / np.sum(wnd ** 2) * (f[1] - f[0])
                    F = Y[s_1]; v_ = float(np.var(yw))
                    lab = f"{a}|{key[0]}|{key[1]}|{w}"
                    coeffs.setdefault((a, key, w), [None] * N)[i] = F; tot.setdefault((a, key, w), np.zeros(N))[i] = v_
                    A.setdefault(f"F1|{lab}", np.zeros((N, int(s_1.sum())), complex))[i] = F
                    A.setdefault(f"F2|{lab}", np.zeros((N, int(s_2.sum())), complex))[i] = Y[s_2]
                    A.setdefault(f"var|{lab}", np.zeros(N))[i] = v_
                    if half and key in sh:
                        c05 = nfu.hann_coeffs(sh[key][W05[w]], 5e-4)[0]
                        A.setdefault(f"C05|{lab}", np.zeros((N, c05.size), complex))[i] = c05
                    if key == ("rate", "-"):
                        Pf = scale / (f[1] - f[0]) * np.abs(Y) ** 2
                        A.setdefault(f"speclog|{a}|{w}", np.zeros((N, len(SPEC_LOG_EDGES) - 1)))[i] = _bins(f, Pf, SPEC_LOG_EDGES)
                        A.setdefault(f"speccar|{a}|{w}", np.zeros((N, len(SPEC_CARRIER_EDGES) - 1)))[i] = _bins(f, Pf, SPEC_CARRIER_EDGES)
                    if "freq1" not in A:
                        A["freq1"] = f[s_1]; A["freq2"] = f[s_2]
                    S["rows"][f"{key[0]}/{a}/{key[1]}/{w}/node{i}"] = dict(
                        S=float(np.sqrt(max(scale * np.sum(np.abs(F) ** 2), 0.0))),
                        E_const=nfu.band_amp(sk[key][wm], 1e-3) if key in sk else None,
                        E_cadence=nfu.e_cadence(sh[key][W05[w]], yw) if (half and key in sh) else None)
        del lr1, lrk, kr
        if half:
            del rh, lrh
    S["scale"] = scale
    stats = {}
    for w in W1:
        arms = {}
        for a in ARMS:
            B_ = dict(drive={}, bold={})
            B_["rate"] = au.stats_from_coeffs(np.array(coeffs[(a, ("rate", "-"), w)]), scale, tot[(a, ("rate", "-"), w)])
            for v in ("full", "local"):
                kd, kb = (a, ("drive", v), w), (a, ("bold", v), w)
                if kd not in coeffs or any(x is None for x in coeffs[kd]):
                    B_["drive"][v] = dict(failure="nonpositive or nonfinite mean; not computed"); continue
                B_["drive"][v] = au.stats_from_coeffs(np.array(coeffs[kd]), scale, tot[kd])
                B_["bold"][v] = au.stats_from_coeffs(np.array(coeffs[kb]), scale, tot[kb], flag=B_["drive"][v]["low_band_fraction"])
            arms[a] = B_
        modal = {}
        for a, zz in (("PING", zp), ("SL", zc)):
            ms = au.modal_window(np.asarray(zz)[:, W1[w]])
            A[f"acf|{a}|{w}"] = np.array(ms.pop("_acf")); A[f"modalplv|{a}|{w}"] = np.array(ms.pop("plv"))
            modal[a] = ms
        stats[w] = dict(arms={a: {q: ({v_: {kk: vv for kk, vv in d.items() if kk in ("power", "low_band_fraction", "failure")} for v_, d in B_[q].items()}
                                      if q in ("drive", "bold") else {kk: vv for kk, vv in B_[q].items() if kk in ("power", "low_band_fraction")})
                                  for q in B_} for a, B_ in arms.items()}, modal=modal)
    S["stats"] = stats
    R0 = np.array([h.r_iso(Sx) for Sx in Rs]); w0 = cs.omega0(R)
    S["omega0"] = w0; S["R0"] = R0.tolist(); S["phases"] = {}
    for a, zz in (("PING", zp), ("SL", zc)):
        ps, arrs = phase_stats_v2(np.asarray(zz), R0, w0, W1, t1)
        S["phases"][a] = ps
        for w, p_ in arrs["plv"].items():
            A[f"phaseplv|{a}|{w}"] = p_
        A[f"trace|{a}"] = arrs["trace"]; A[f"envtrace|{a}"] = arrs["env_trace"]
    A["spec_log_edges"] = SPEC_LOG_EDGES; A["spec_carrier_edges"] = SPEC_CARRIER_EDGES
    S["T1"] = T1
    return A, S


def stats_from_archive(A, S, a, key, w):
    """Power, FC and low-band mask for one arm/quantity/window from the archive alone (same expressions as the frozen code)."""
    lab = f"{a}|{key[0]}|{key[1]}|{w}"
    flag = None
    if key[0] == "bold":
        flag = S["stats"][w]["arms"][a]["drive"][key[1]]["low_band_fraction"]
    return au.stats_from_coeffs(A[f"F1|{lab}"], S["scale"], A[f"var|{lab}"], flag=flag)


# ------------------------------------------------------------------ archive ---------------------
SCHEMA_NOTE = dict(
    F1="primary-band (0.01-0.1 Hz) Hann rfft coefficients of the mean-subtracted window, unnormalized as in network82_auto.spec; power = scale * sum |F|^2",
    F2="secondary-band (0.001-0.01 Hz) coefficients, same convention as F1",
    var="total variance of each windowed series (low-band screen denominator)",
    C05="native 0.5-ms band coefficients, network_full.hann_coeffs normalization (divided by sample count); present only for 0.5-ms storage",
    acf="modal |z|^2 autocorrelation (network82_auto.modal_window), lags 0-25 s at 1 ms", modalplv="modal_window PLV matrix (all samples)",
    phaseplv="phase_stats_v2 PLV matrix; NaN rows/columns exactly at phase-invalid nodes",
    speclog="binned rate periodogram density on SPEC_LOG_EDGES; NaN exactly at bins containing no frequency",
    speccar="binned rate periodogram density on SPEC_CARRIER_EDGES; NaN exactly at bins containing no frequency",
    trace="1-s block means of the complex demodulated signal (not instantaneous phase samples); block k averages accepted-state samples at times in (k, k+1] s (first block: 0.001-1.000 s)",
    envtrace="1-s block means of the demodulated modulus")


def expected_keys(level, burn=BURN, win=WIN):
    half = abs(LEVELS[level]["store_r"] - 5e-4) < 1e-15
    keys = {"freq1", "freq2", "spec_log_edges", "spec_carrier_edges"}
    for a in ARMS:
        for w in ("W1", "W2"):
            for q in (("rate", "-"), ("drive", "full"), ("drive", "local"), ("bold", "full"), ("bold", "local")):
                lab = f"{a}|{q[0]}|{q[1]}|{w}"
                keys |= {f"F1|{lab}", f"F2|{lab}", f"var|{lab}"} | ({f"C05|{lab}"} if half else set())
            keys |= {f"speclog|{a}|{w}", f"speccar|{a}|{w}", f"acf|{a}|{w}", f"modalplv|{a}|{w}", f"phaseplv|{a}|{w}"}
        keys |= {f"trace|{a}", f"envtrace|{a}"}
    return keys


def expected_shapes(level, burn=BURN, win=WIN, N=82):
    """Dimensions, dtypes and coordinate grids from the protocol (82 nodes, duration, bands, cadences), independent of
    any manifest."""
    n1 = int(round(win / 1e-3)); f = np.fft.rfftfreq(n1, 1e-3); tol = 1e-6 * (f[1] - f[0])
    s1 = nc.band_bins(f, BAND); s2 = (f >= BAND2[0] - tol) & (f < BAND2[1] - tol)
    n05 = int(round(win / 5e-4)); f05 = np.fft.rfftfreq(n05, 5e-4); nb05 = int(nc.band_bins(f05, BAND).sum())
    maxlag = min(int(round(25.0 / STORE_Z)), n1 // 2)
    ntr = int(round((burn + 2 * win) / 1e-3)) // int(round(TRACE_S / 1e-3))
    half = abs(LEVELS[level]["store_r"] - 5e-4) < 1e-15
    out = {"freq1": ((int(s1.sum()),), "float64"), "freq2": ((int(s2.sum()),), "float64"),
           "spec_log_edges": ((len(SPEC_LOG_EDGES),), "float64"), "spec_carrier_edges": ((len(SPEC_CARRIER_EDGES),), "float64")}
    for k in expected_keys(level, burn, win):
        kind = k.split("|")[0]
        if kind in ("F1", "F2", "C05"):
            out[k] = ((N, int(s1.sum()) if kind == "F1" else int(s2.sum()) if kind == "F2" else nb05), "complex128")
        elif kind == "var":
            out[k] = ((N,), "float64")
        elif kind == "acf":
            out[k] = ((N, maxlag + 1), "float64")
        elif kind in ("modalplv", "phaseplv"):
            out[k] = ((N, N), "float64")
        elif kind == "speclog":
            out[k] = ((N, len(SPEC_LOG_EDGES) - 1), "float64")
        elif kind == "speccar":
            out[k] = ((N, len(SPEC_CARRIER_EDGES) - 1), "float64")
        elif kind == "trace":
            out[k] = ((N, ntr), "complex128")
        elif kind == "envtrace":
            out[k] = ((N, ntr), "float64")
    grids = dict(freq1=f[s1], freq2=f[s2], spec_log_edges=SPEC_LOG_EDGES, spec_carrier_edges=SPEC_CARRIER_EDGES)
    return out, grids


def _empty_bins(edges, n=None, dt=1e-3, win=WIN):
    f = np.fft.rfftfreq(int(round(win / dt)), dt)
    idx = np.digitize(f, edges) - 1
    c = np.bincount(idx[(idx >= 0) & (idx < len(edges) - 1)], minlength=len(edges) - 1)
    return c == 0


def _summaries_sha(S):
    return hashlib.sha256(json.dumps(S, sort_keys=True).encode()).hexdigest()


def write_archive(level, ic, A, S, meta, dirs=DIRS):
    npz, js, _ = archive_paths(level, ic, dirs)
    if os.path.exists(npz) or os.path.exists(js):
        raise RuntimeError(f"refusing to overwrite archive {tag(level, ic)}")
    np.savez(npz, **A)
    Sc = json.loads(json.dumps(ck._clean(S), allow_nan=False))
    man = dict(tag=tag(level, ic), level=level, ic=ic, identity=identity(level, ic, *meta.get("_burn_win", (BURN, WIN))), summaries=Sc, summaries_sha256=_summaries_sha(Sc),
               sidecar=dict(path=os.path.relpath(sidecar_path(level, ic, dirs), HERE), sha256=sha(sidecar_path(level, ic, dirs))),
               raw=meta["caches"], arrays={k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in A.items()},
               npz_sha256=sha(npz), schema=SCHEMA_NOTE, not_reconstructable=NOT_RECONSTRUCTABLE, sources=sources())
    json.dump(man, open(js, "w"), indent=1, allow_nan=False)
    return man


def load_archive(level, ic, dirs=DIRS, burn=BURN, win=WIN, check_launch=True):
    """Reload bound to the expected study, level and IC: tag, identity, permanent sidecar (hash, status, identity,
    launch pins), manifest summary hash, NPZ hash, complete key schema with declared shapes, finiteness with NaN only
    at the declared unavailable entries."""
    npz, js, _ = archive_paths(level, ic, dirs)
    man = json.load(open(js))
    want = tag(level, ic)
    if man.get("tag") != want or man.get("level") != level or man.get("ic") != ic:
        raise RuntimeError(f"archive identity {man.get('tag')} is not {want}")
    if not au._same(man["identity"], identity(level, ic, burn, win)):
        raise RuntimeError(f"{want}: archive identity differs from the specified setting")
    sp = sidecar_path(level, ic, dirs)
    if man["sidecar"]["path"] != os.path.relpath(sp, HERE) or not os.path.exists(sp) or sha(sp) != man["sidecar"]["sha256"]:
        raise RuntimeError(f"{want}: sidecar changed or missing")
    side = json.load(open(sp))
    if side.get("status") != "complete" or side.get("tag") != want or not au._same(side["identity"], man["identity"]):
        raise RuntimeError(f"{want}: sidecar status or identity mismatch")
    if check_launch:
        check_pins(side["launch"])
    if _summaries_sha(man["summaries"]) != man["summaries_sha256"]:
        raise RuntimeError(f"{want}: manifest summaries changed")
    if sha(npz) != man["npz_sha256"]:
        raise RuntimeError(f"{want}: archive hash mismatch")
    A = dict(np.load(npz))
    exp = expected_keys(level, burn, win)
    if set(A) != exp or set(man["arrays"]) != exp:
        raise RuntimeError(f"{want}: archive schema mismatch (missing {sorted(exp - set(A))[:5]}, extra {sorted(set(A) - exp)[:5]})")
    for k, d in man["arrays"].items():
        if list(A[k].shape) != d["shape"] or str(A[k].dtype) != d["dtype"]:
            raise RuntimeError(f"{want}: archive array {k} malformed")
    shp, grids = expected_shapes(level, burn, win)
    for k, (sh_, dt_) in shp.items():
        if tuple(A[k].shape) != sh_ or str(A[k].dtype) != dt_:
            raise RuntimeError(f"{want}: {k} has {A[k].shape} {A[k].dtype}, protocol expects {sh_} {dt_}")
    for k, g in grids.items():
        if not np.array_equal(A[k], g):
            raise RuntimeError(f"{want}: {k} differs from the protocol grid")
    S = man["summaries"]
    for k, v in A.items():
        kind = k.split("|")[0]
        if kind == "phaseplv":
            a, w = k.split("|")[1:]
            inv = ~np.array(S["phases"][a][w]["phase_valid"], bool)
            nanm = np.isnan(v); allowed = inv[:, None] | inv[None, :]
            if not np.array_equal(nanm, allowed) or not np.all(np.isfinite(v[~allowed])):
                raise RuntimeError(f"{want}: {k} NaN pattern differs from the phase-invalid mask or has non-finite valid entries")
        elif kind in ("speclog", "speccar"):
            emp = _empty_bins(A["spec_log_edges"] if kind == "speclog" else A["spec_carrier_edges"], win=win)
            em = np.broadcast_to(emp, v.shape)
            if not np.array_equal(np.isnan(v), em) or not np.all(np.isfinite(v[~em])):
                raise RuntimeError(f"{want}: {k} NaN pattern differs from the empty-bin mask or has non-finite populated bins")
        elif not np.all(np.isfinite(v)):
            raise RuntimeError(f"{want}: {k} not finite")
    return A, man


def validate_archive(level, ic, A, S, dirs=DIRS, burn=BURN, win=WIN):
    A2, man = load_archive(level, ic, dirs, burn, win)
    bad = [k for k in A if not np.array_equal(A[k], A2[k], equal_nan=True)]
    S2 = json.loads(json.dumps(ck._clean(S)))
    if bad or man["summaries"] != S2:
        raise RuntimeError(f"archive validation failed: arrays {bad}, summaries equal {man['summaries'] == S2}")
    return True


def retire_raw(level, ic, meta, dirs=DIRS):
    """Verify every expected raw file and hash first; write the retention record; then delete file by file, updating it.
    A missing or mismatched file raises before any deletion."""
    _, _, ret = archive_paths(level, ic, dirs)
    paths_ = raw_paths(level, ic, dirs)
    for k, p in paths_.items():
        if not os.path.exists(p) or os.path.getsize(p) != meta["caches"][k]["bytes"] or sha(p) != meta["caches"][k]["sha256"]:
            raise RuntimeError(f"{tag(level, ic)}: raw {k} missing or hash mismatch; nothing deleted")
    rec = dict(tag=tag(level, ic), raw={k: dict(c, deleted=False) for k, c in meta["caches"].items()}, archive_validated=True,
               t=time.strftime("%Y-%m-%d %H:%M:%S %Z"), status="deleting")
    json.dump(rec, open(ret, "w"), indent=1)
    for k, p in paths_.items():
        os.remove(p); rec["raw"][k]["deleted"] = True
        json.dump(rec, open(ret, "w"), indent=1)
    rec["status"] = "retired"; json.dump(rec, open(ret, "w"), indent=1)
    return rec


def dir_bytes(d):
    return sum(os.path.getsize(os.path.join(r_, f)) for r_, _, fs in os.walk(d) for f in fs) if os.path.isdir(d) else 0


# ------------------------------------------------------------------ one job -------------------
def _peak_rss_gb():
    """Lifetime maximum resident set of this (possibly reused) worker process, in GB (macOS ru_maxrss is bytes)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def job(args):
    """Integrate, check physical range, extract, archive, validate, retire raw. Every stage's time is recorded as it
    ends; a failure at any stage keeps the raw scratch and returns the costs known so far."""
    level, ic, launch, dirs, burn, win = args[:6]
    rss_cap = args[6] if len(args) > 6 else CAPS["rss_GB"]
    acc = dict(level=level, ic=ic, status="ok", integration_s=None, extraction_s=None, archive_s=None, retire_s=None,
               rss_note="peak_rss_GB is the worker's lifetime maximum (ru_maxrss)")
    t0 = time.time()
    def done(**kw):
        acc.update(kw); acc["job_wall_s"] = time.time() - t0
        acc["peak_rss_GB"] = _peak_rss_gb()
        return acc
    try:
        meta = integrate(level, ic, launch, dirs, burn, win)
    except Exception as e:
        side = sidecar_path(level, ic, dirs)
        el = json.load(open(side)).get("elapsed_s") if os.path.exists(side) else None
        return done(status="integration_failed", error=repr(e), integration_s=el)
    acc.update(integration_s=meta["wall_s"], raw_bytes=sum(c["bytes"] for c in meta["caches"].values()))
    if int(np.sum(meta["raw_negative_count"]) + np.sum(meta["raw_above_max_count"])):
        return done(status="physical_range_failure")
    t1 = time.time()
    try:
        R, Rs, net, _, _ = h.setup(au.GS[GTAG], ALPHA)
        a, m = load_raw(level, ic, dirs, burn, win)
        A, S = extract(a["r"], a["zp"], a["zc"], LEVELS[level]["dt_s"], LEVELS[level]["store_r"], m["filter_initialization"], R, Rs, net, burn, win)
        del a
    except Exception as e:
        return done(status="extraction_failed", error=repr(e), extraction_s=time.time() - t1)
    acc["extraction_s"] = time.time() - t1
    if _peak_rss_gb() > rss_cap:
        return done(status="rss_cap_exceeded", note="checked in worker after extraction; raw kept")
    if S["failures"]:
        return done(status="normalization_failure")
    t2 = time.time()
    try:
        write_archive(level, ic, A, S, dict(meta, _burn_win=(burn, win)), dirs); validate_archive(level, ic, A, S, dirs, burn, win)
    except Exception as e:
        return done(status="archive_failed", error=repr(e), archive_s=time.time() - t2)
    acc["archive_s"] = time.time() - t2
    acc["archive_bytes"] = sum(os.path.getsize(p) for p in archive_paths(level, ic, dirs)[:2])
    if _peak_rss_gb() > rss_cap:
        return done(status="rss_cap_exceeded", note="checked in worker after archive validation; raw kept")
    t3 = time.time()
    try:
        retire_raw(level, ic, meta, dirs)
    except Exception as e:
        return done(status="retirement_failed", error=repr(e), retire_s=time.time() - t3)
    return done(retire_s=time.time() - t3)


# ------------------------------------------------------------------ scheduler -----------------
COST_KEYS = ("integration_s", "extraction_s", "archive_s", "retire_s")


def run_queue(jobs, job_fn, executor, caps, dirs, log, t_start=None, forecast_job=None, allocated=None, measure=None):
    """Submit at most caps['workers'] jobs at a time. Before each submission, check the caps with measured totals plus
    the unallocated part of each running job's reservation plus the candidate's forecast; after each completion, check
    measured totals. compute = integration + extraction + archive + retirement seconds. After a failure, an unknown cost,
    or a cap event no further job is submitted; running jobs are awaited and accounted.
    allocated(j) -> bytes already on disk for job j (scratch, output); measure() -> (output_bytes, scratch_bytes)."""
    t_start = time.time() if t_start is None else t_start
    allocated = allocated or (lambda j: (0, sum(os.path.getsize(p) for p in raw_paths(j[0], j[1], dirs).values() if os.path.exists(p))))
    measure = measure or (lambda: (dir_bytes(dirs["out"]), dir_bytes(dirs["scratch"])))
    pending = list(jobs); running = {}; tot = dict(compute_s=0.0, completed=0, failed=0, submitted=0, unknown_cost_jobs=0)
    stop = None
    def totals_ok(extra=None):
        e = extra or {}
        out_b, scr_b = measure()
        chk = dict(compute=(tot["compute_s"] + e.get("compute_s", 0) + caps.get("summary_reserve_s", 0)) / 3600 <= caps["compute_hours"],
                   elapsed=(time.time() - t_start) / 3600 <= caps["elapsed_hours"],
                   output=(out_b + e.get("output_bytes", 0)) / 1e9 <= caps["output_GB"],
                   scratch=(scr_b + e.get("scratch_bytes", 0)) / 1e9 <= caps["scratch_GB"])
        return all(chk.values()), chk
    while pending or running:
        while stop is None and pending and len(running) < caps["workers"]:
            extra = {}
            if forecast_job:
                for jj, is_run in [(pending[0], False)] + [(r_, True) for r_ in running.values()]:
                    fc = forecast_job(jj)
                    al_out, al_scr = allocated(jj) if is_run else (0, 0)
                    extra["compute_s"] = extra.get("compute_s", 0) + fc.get("compute_s", 0)
                    extra["output_bytes"] = extra.get("output_bytes", 0) + max(fc.get("output_bytes", 0) - al_out, 0)
                    extra["scratch_bytes"] = extra.get("scratch_bytes", 0) + max(fc.get("scratch_bytes", 0) - al_scr, 0)
            ok, chk = totals_ok(extra)
            if forecast_job:
                # conservative prospective elapsed: the candidate starts now and the batch cannot end before the longest
                # of its own forecast and the full forecasts of the running jobs, plus the final-summary reserve
                proj = time.time() - t_start + max([forecast_job(pending[0]).get("elapsed_s", 0)] + [forecast_job(r_).get("elapsed_s", 0) for r_ in running.values()]) \
                    + caps.get("summary_reserve_s", 0)
                chk["elapsed_prospective"] = proj / 3600 <= caps["elapsed_hours"]; ok = ok and chk["elapsed_prospective"]
            if not ok:
                stop = dict(reason="cap forecast before submission", checks=chk); log.append(dict(t=time.strftime("%H:%M:%S"), event="stop", **stop)); break
            j = pending.pop(0); running[executor.submit(job_fn, j)] = j; tot["submitted"] += 1
            log.append(dict(t=time.strftime("%H:%M:%S"), event="submitted", job=list(j[:2])))
        if not running:
            break
        done, _ = wait(list(running), return_when=FIRST_COMPLETED)
        for f in done:
            j = running.pop(f)
            try:
                acc = f.result()
            except Exception as e:
                acc = dict(level=j[0], ic=j[1], status="worker_exception", error=repr(e))
                side = sidecar_path(j[0], j[1], dirs) if len(j) > 3 and isinstance(j[3], dict) else None
                if side and os.path.exists(side):
                    s_ = json.load(open(side)); acc["integration_s"] = s_.get("wall_s", s_.get("elapsed_s"))
                acc["cost_note"] = "work after integration interrupted; its duration is unknown"
            known = [acc.get(k) for k in COST_KEYS if acc.get(k) is not None]
            tot["compute_s"] += sum(known)
            if acc.get("status") == "worker_exception":
                tot["unknown_cost_jobs"] += 1
            if acc.get("peak_rss_GB", 0) > caps["rss_GB"] and acc.get("status") == "ok":
                acc["status"] = "rss_cap_exceeded"
            ok_job = acc.get("status") == "ok"
            tot["completed" if ok_job else "failed"] += 1
            log.append(dict(t=time.strftime("%H:%M:%S"), event="job finished", **acc))
            ok, chk = totals_ok()
            if stop is None and (not ok_job or not ok):
                stop = dict(reason=acc.get("status") if not ok_job else "cap exceeded after completion", checks=chk, job=list(j[:2]))
                log.append(dict(t=time.strftime("%H:%M:%S"), event="stop", **stop))
    return dict(totals=tot, stop=stop, not_submitted=[list(j[:2]) for j in pending])


# ------------------------------------------------------------------ ensemble summary ----------
QUANTITIES = (("rate", "-"), ("bold", "full"), ("bold", "local"))
PAIRS = (("h1ms", "h0p5ms"), ("h0p5ms", "h0p25ms"))


def _msd(x):
    x = x[np.isfinite(x)]; n = x.size
    return n, (float(x.mean()) if n else None), (float(x.std(ddof=1)) if n > 1 else None)


def paired_stats(a, b, sd_ref=None, margin_rel=0.01):
    """One region (or edge): a, b are per-IC values at the coarser / finer step (NaN = missing or excluded). Raw paired
    difference D = a - b: mean, SD (ddof 1), SE, raw covariance, variance identity on the same pairs; Student precision
    scenarios with t(0.9875, n-1) for D and for a - 0.99 b, a - 1.01 b; half-width relative to 1% of the finer mean;
    standardized mean difference against sd_ref. Undefined values carry a reason."""
    from scipy.stats import t as tdist
    v = np.isfinite(a) & np.isfinite(b); n = int(v.sum()); a_, b_ = a[v], b[v]
    out = dict(n_pairs=n)
    if n < 2:
        out.update(reason="fewer than two paired ICs"); return out
    D = a_ - b_; sD = float(D.std(ddof=1)); se = sD / np.sqrt(n); cov = float(np.cov(a_, b_, ddof=1)[0, 1])
    tq = float(tdist.ppf(0.9875, n - 1))
    out.update(diff_mean=float(D.mean()), diff_sd=sD, diff_se=float(se), cov=cov,
               variance_identity_residual=float(D.var(ddof=1) - (a_.var(ddof=1) + b_.var(ddof=1) - 2 * cov)),
               t_factor=tq, halfwidth_diff=tq * se,
               halfwidth_lower_contrast=tq * float((a_ - (1 - margin_rel) * b_).std(ddof=1)) / np.sqrt(n),
               halfwidth_upper_contrast=tq * float((a_ - (1 + margin_rel) * b_).std(ddof=1)) / np.sqrt(n))
    mb = float(b_.mean())
    out["halfwidth_over_1pct_finer_mean"] = (tq * se / (margin_rel * mb)) if mb > 0 else None
    if mb <= 0:
        out["halfwidth_reason"] = "finer mean not positive"
    if sd_ref is not None and np.isfinite(sd_ref) and sd_ref > 0:
        out["standardized_mean_difference_vs_0p25ms_pilot_sd"] = float(D.mean()) / sd_ref
    else:
        out["standardized_mean_difference_vs_0p25ms_pilot_sd"] = None; out["smd_reason"] = "0.25-ms pilot SD zero, undefined or unavailable"
    return out


def pilot_stats(P, FC, flags=None, levels=tuple(LEVELS), pairs=PAIRS, sc=None):
    """P[lv]: (n_ic, N) powers, NaN where missing or excluded; FC[lv]: (n_ic, E) edge vectors; flags[lv]: (n_ic, N)
    low-band flags (counted, not removed here). Returns per-level and per-pair statistics with counts."""
    out = dict(per_level={}, pairs={})
    ref = "h0p25ms" if "h0p25ms" in levels else levels[-1]
    sd_ref = np.array([_msd(P[ref][:, i])[2] if _msd(P[ref][:, i])[2] is not None else np.nan for i in range(P[ref].shape[1])])
    for lv in levels:
        st = [_msd(P[lv][:, i]) for i in range(P[lv].shape[1])]
        fe = [_msd(FC[lv][:, e]) for e in range(FC[lv].shape[1])]
        fcsc = []
        for f in FC[lv]:
            m = np.isfinite(f)
            fcsc.append(float(np.corrcoef(f[m], sc[m])[0, 1]) if (sc is not None and m.sum() > 2) else None)
        mean_edges = np.array([x[1] if x[1] is not None else np.nan for x in fe])
        out["per_level"][lv] = dict(power_n=[x[0] for x in st], power_mean=[x[1] for x in st], power_sd=[x[2] for x in st],
                                    low_band_flag_count=(np.sum(flags[lv], 0).tolist() if flags is not None else None),
                                    fc_mean_edge_vector=[x[1] for x in fe], fc_edge_sd=[x[2] for x in fe], fc_edge_n=[x[0] for x in fe],
                                    fc_sc_corr_per_ic=fcsc, fc_mean_per_ic=[float(np.nanmean(f)) if np.isfinite(f).any() else None for f in FC[lv]],
                                    fc_spread_per_ic=[float(np.nanstd(f)) if np.isfinite(f).any() else None for f in FC[lv]])
        out["per_level"][lv]["_mean_edges"] = mean_edges
    for a_, b_ in pairs:
        if a_ not in levels or b_ not in levels:
            continue
        reg = [paired_stats(P[a_][:, i], P[b_][:, i], sd_ref[i]) for i in range(P[a_].shape[1])]
        ratio = np.where(P[b_] > 0, P[a_] / np.where(P[b_] > 0, P[b_], 1), np.nan)
        la, lb = np.log(np.where(P[a_] > 0, P[a_], np.nan)), np.log(np.where(P[b_] > 0, P[b_], np.nan))
        lcov = []
        for i in range(P[a_].shape[1]):
            v = np.isfinite(la[:, i]) & np.isfinite(lb[:, i])
            lcov.append(float(np.cov(la[v, i], lb[v, i], ddof=1)[0, 1]) if v.sum() > 1 else None)
        edges = [paired_stats(FC[a_][:, e], FC[b_][:, e], None) for e in range(FC[a_].shape[1])]
        for e in edges:
            if "halfwidth_diff" in e:
                e["halfwidth_over_0p01"] = e["halfwidth_diff"] / 0.01
            for k in ("halfwidth_lower_contrast", "halfwidth_upper_contrast", "halfwidth_over_1pct_finer_mean", "standardized_mean_difference_vs_0p25ms_pilot_sd", "smd_reason", "halfwidth_reason"):
                e.pop(k, None)
        ma, mb = out["per_level"][a_]["_mean_edges"], out["per_level"][b_]["_mean_edges"]; m = np.isfinite(ma) & np.isfinite(mb)
        out["pairs"][f"{a_}_vs_{b_}"] = dict(power=reg, power_ratio_mean=[_msd(ratio[:, i])[1] for i in range(ratio.shape[1])],
                                             power_ratio_sd=[_msd(ratio[:, i])[2] for i in range(ratio.shape[1])], log_power_cov=lcov,
                                             fc_edges=edges, fc_ensemble_mean_rms_distance=float(np.sqrt(np.mean((ma[m] - mb[m]) ** 2))) if m.any() else None,
                                             note="pilot precision scenarios; not equivalence decisions or simultaneous guarantees")
    for lv in levels:
        out["per_level"][lv].pop("_mean_edges")
    return out


def summarize(ics=ICS, levels=tuple(LEVELS), dirs=DIRS, burn=BURN, win=WIN, W=None, check_launch=True):
    """Pilot summary from the archives. Missing records make it a partial pilot (identities and counts listed; no
    complete-case substitution). PING powers/FC for rate, full and local BOLD; SL absolute power and amplitude with flags
    (SL FC not interpreted); phase descriptors per record. Windows separate; ICs are the units."""
    if W is None:
        _, _, net, _, _ = h.setup(au.GS[GTAG], ALPHA); W = net["W"]
    N = W.shape[0]; iu = np.triu_indices(N, 1); sc = W[iu]
    data, missing = {}, []
    for lv in levels:
        for ic in ics:
            try:
                data[(lv, ic)] = load_archive(lv, ic, dirs, burn, win, check_launch)
            except (FileNotFoundError, RuntimeError) as e:
                missing.append(dict(level=lv, ic=ic, reason=repr(e)))
    out = dict(ics=list(ics), levels=list(levels), present=[[lv, ic] for (lv, ic) in data], missing=missing, partial=bool(missing),
               edge_vector_order="upper triangle of the 82 x 82 matrix, row-major: pairs (i, j) with i < j", n_regions=N, n_edges=len(sc),
               scope="variability/precision pilot; IC 401 excluded; not a timestep certificate", windows={})
    for w in ("W1", "W2"):
        ow = {}
        for q in QUANTITIES:
            P, FC, FL, SLp, SLf = {}, {}, {}, {}, {}
            for lv in levels:
                Pl, Fl, Ll, Sp, Sf = [], [], [], [], []
                for ic in ics:
                    if (lv, ic) not in data:
                        Pl.append(np.full(N, np.nan)); Fl.append(np.full(len(sc), np.nan)); Ll.append(np.zeros(N, bool)); Sp.append(np.full(N, np.nan)); Sf.append(np.zeros(N, bool)); continue
                    A, man = data[(lv, ic)]
                    st = stats_from_archive(A, man["summaries"], "PING", q, w)
                    Pl.append(np.array(st["power"], float)); Ll.append(np.array(st["low_band_fraction"], bool))
                    Fl.append(np.array([[np.nan if x is None else x for x in row] for row in st["fc"]], float)[iu])
                    ss = stats_from_archive(A, man["summaries"], "SL", q, w)
                    Sp.append(np.array(ss["power"], float)); Sf.append(np.array(ss["low_band_fraction"], bool))
                P[lv] = np.array(Pl); FC[lv] = np.array(Fl); FL[lv] = np.array(Ll); SLp[lv] = np.array(Sp); SLf[lv] = np.array(Sf)
            r = pilot_stats(P, FC, FL, levels, PAIRS, sc)
            r["SL_absolute"] = {lv: dict(power_mean=[_msd(SLp[lv][:, i])[1] for i in range(N)], power_sd=[_msd(SLp[lv][:, i])[2] for i in range(N)],
                                         amplitude_mean=[_msd(np.sqrt(SLp[lv][:, i]))[1] for i in range(N)], low_band_flag_count=np.sum(SLf[lv], 0).tolist(),
                                         note="absolute levels only; SL FC not interpreted at its numerical floor") for lv in levels}
            ow[f"{q[0]}|{q[1]}"] = r
        ph = {}
        for (lv, ic), (A, man) in data.items():
            for a in ARMS:
                r_ = man["summaries"]["phases"][a][w]
                ph[f"{a}|{lv}|ic{ic}"] = dict(freq_spread_sd_hz=r_["freq_spread_hz"]["sd"], plv_mean=r_["plv_mean"], locked_pair_fraction=r_["locked_pair_fraction"],
                                             kuramoto_mean=r_["kuramoto_mean"], n_phase_valid=r_["n_phase_valid"], n_oscillatory=r_["n_oscillatory"])
        ow["phases"] = ph
        out["windows"][w] = ow
    return ck._clean(out)


def _smoke_job(args):
    """Picklable stand-in for the wrapper smoke test (no integration)."""
    level, ic = args[0], args[1]
    time.sleep(0.2)
    return dict(level=level, ic=ic, status="ok", integration_s=0.1, extraction_s=0.1, archive_s=0.01, retire_s=0.01, peak_rss_GB=0.1)
