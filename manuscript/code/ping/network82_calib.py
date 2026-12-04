"""G-first native PING calibration search (Kaiti, notes/2026-10-17_kaiti_fc_calibration/calibration_protocol.md, 5262738).

NMM1 PING on ENIGMA82, zero noise, static alpha = 1 reference compensation (network82_overnight.setup: total external
input p_ref,i + G sum_j W_ij (r_j - m), p_ref,i = p0 + beta rho_i), RK4 at 0.5 ms with coupling at all four stages,
100 s discarded plus one 1000-s window W1. New records: G/G* in {10, 30, 100} x beta/beta_H in {0, 0.8} x IC 402-404;
the matching 0.5-ms overnight archives at G* and 3G* are reused for W1.

Kernel: the PING part of network82_overnight.rk4_chunk4, unchanged in arithmetic (same drift, same RK4 stages, same
5-Hz Butterworth at the integration cadence, same range counters and sender sums for the PING channel, same modal
projection); the SL and quadratic channels are not integrated. Extraction: network82_pilot.extract restricted to the
PING arm and W1. The drive normalization mean is taken over W1 (the overnight records used W1 and W2); the linear BOLD
operator makes band FC invariant to that constant apart from its transient, which ends before W1.

    ../.venv/bin/python network82_calib.py preflight2            # non-neural checks -> search/preflight_calib_v2.json
    ../.venv/bin/python network82_calib.py launch "<authorization>"
    ../.venv/bin/python network82_calib.py summarize

Preflight run 1 (f04fcae, search/preflight_calib.json) is kept as FAIL; its integration timing feeds the forecast.
"""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import hashlib, json, resource, sys, time
import numpy as np
from numba import njit
from scipy.stats import spearmanr
import network82_overnight as ov
import network82_pilot as pl
import network82_het as h
import network82_coarse_screen as cs
import network82_auto as au
from network82_auto import nk, nfd, nc, ck, sn, nfu, sha, _steps, STORE_Z, NAME, BAND, BAND2

HERE = au.HERE
ROOT = ov.ROOT
BURN, WIN = 100.0, 1000.0
LEVEL = "h0p5ms"; DT = 5e-4; STORE_R = 5e-4
NOTES = os.path.join(au.NOTES, "2026-10-17_klaus_calibration", "search")
DIRS = dict(out=NOTES, archive=os.path.join(NOTES, "archive"), scratch=os.path.join(au.ne.CACHE, "cal82_scratch"))
PROTOCOL = os.path.join(au.NOTES, "2026-10-17_kaiti_fc_calibration", "calibration_protocol.md")
TARGET = os.path.join(ROOT, "manuscript", "code", "data", "fc_enigma_hcp", "funcMatrix_with_sctx.csv")
TARGET_LABELS = os.path.join(ROOT, "manuscript", "code", "data", "fc_enigma_hcp", "funcLabels_with_sctx.csv")
TARGET_SHA = "623b719ee4de65e2eed119e31ed400b4d21187978c5655a2d02ce21a72c75058"
GFACS_NEW = (10.0, 30.0, 100.0)
GFACS_REUSED = (1.0, 3.0)
BFACS = (0.0, 0.8)
ICS = (402, 403, 404)
CAP_EPS = 1e-12
CAPS = dict(workers=2, compute_hours=6.0, elapsed_hours=4.0, output_GB=6.0, scratch_GB=24.0, rss_GB=36.0)


def campaign_order():
    return [(g, b, ic) for g in GFACS_NEW for b in BFACS for ic in ICS]


# ------------------------------------------------------------------ kernel --------------------
@njit(cache=True)
def rk4_ping_chunk(X, par, ts, dt, nsteps, k0, rp, ci, wv, G, m, port, gain, x0, pr, pim, coef, fst, er, ez, out_r, out_zp,
                   kb, ke, wsum, rmin, rmax, nneg, rhi, nhigh):
    """PING part of network82_overnight.rk4_chunk4 (channel 0 only; one window [kb, ke))."""
    N, n = X.shape
    f = np.empty(n); a = np.empty(N)
    K1 = np.empty((N, n)); K2 = np.empty((N, n)); K3 = np.empty((N, n)); K4 = np.empty((N, n)); XP = np.empty((N, n))
    last = np.empty(N)
    h2 = 0.5 * dt; h6 = dt / 6.0
    nr = 0; nz = 0
    for jstep in range(nsteps):
        step = k0 + jstep
        h._ping_drift(X, par, ts, rp, ci, wv, G, m, port, gain, K1, f, a)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K1[i, k]
        h._ping_drift(XP, par, ts, rp, ci, wv, G, m, port, gain, K2, f, a)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K2[i, k]
        h._ping_drift(XP, par, ts, rp, ci, wv, G, m, port, gain, K3, f, a)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + dt * K3[i, k]
        h._ping_drift(XP, par, ts, rp, ci, wv, G, m, port, gain, K4, f, a)
        for i in range(N):
            for k in range(n):
                X[i, k] = X[i, k] + h6 * (K1[i, k] + 2.0 * K2[i, k] + 2.0 * K3[i, k] + K4[i, k])
                if not np.isfinite(X[i, k]):
                    return 1, nr, nz
        retained = step >= kb and step < ke
        for i in range(N):
            c0 = nk._rate(1, X[i])
            last[i] = nk._biquad(coef, fst[i], c0)
            if retained:
                if c0 < rmin[i]:
                    rmin[i] = c0
                if c0 > rmax[i]:
                    rmax[i] = c0
                if c0 < 0.0:
                    nneg[i] += 1
                if c0 > rhi:
                    nhigh[i] += 1
                wsum[i] += nk._sender(1, X[i])
        if (step + 1) % er == 0:
            for i in range(N):
                out_r[i, nr] = last[i]
            nr += 1
        if (step + 1) % ez == 0:
            for i in range(N):
                zr = 0.0; zi = 0.0
                for k in range(n):
                    dd = X[i, k] - x0[i, k]
                    zr += pr[i, k] * dd; zi -= pim[i, k] * dd
                out_zp[i, nz] = zr + 1j * zi
            nz += 1
    return 0, nr, nz


def run_ping(R, Rs, net, rcsr, dt_s, burn_s, win_s, init, store_r=STORE_R, store_z=STORE_Z, sink=None, chunk=200_000):
    """network82_overnight.run4 restricted to PING and one window."""
    N, n = net["N"], R["n"]
    nburn, nwin, er, ez = (_steps(x, dt_s) for x in (burn_s, win_s, store_r, store_z))
    nsteps = nburn + nwin
    if nburn % er or nwin % er or nburn % ez or nwin % ez:
        raise ValueError("burn-in and window must be whole storage intervals")
    X = np.array(init["x"], float).reshape(N, n).copy()
    rp, ci, wv = rcsr
    m = np.array(net["m"], float); par = np.array(net["par"], float); A = h.arrays(Rs)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt_s)
    init_rate = nfd.rate_observation(net, X)
    fst = np.zeros((N, 2))
    for i in range(N):
        fst[i] = nc.filter_init(coef, init_rate[i])
    nr_tot, nz_tot = nsteps // er, nsteps // ez
    mem = None
    if sink is None:
        mem = dict(r=np.empty((N, nr_tot)), zp=np.empty((N, nz_tot), complex))
        def sink(kind, start, block):
            mem[kind][..., start:start + block.shape[-1]] = block
    cmax = max(chunk // er, 1) * er
    cmax = (cmax // ez) * ez if cmax >= ez else ez
    br_ = np.empty((N, cmax // er)); bzp = np.empty((N, cmax // ez), complex)
    wsum = np.zeros(N); rmin = np.full(N, np.inf); rmax = np.full(N, -np.inf); nneg = np.zeros(N, np.int64); nhigh = np.zeros(N, np.int64)
    k = 0; ir = 0; iz = 0
    while k < nsteps:
        mm = min(cmax, nsteps - k)
        st, nr, nz = rk4_ping_chunk(X, par, R["ts"], dt_s, mm, k, rp, ci, wv, net["G"], m, nfd.SPEC[h.NAME]["port"], nfd.SPEC[h.NAME]["port_gain"],
                                    A["x0"], A["pr"], A["pim"], coef, fst, er, ez, br_, bzp, nburn, nsteps, wsum, rmin, rmax, nneg,
                                    float(sn._RMAX), nhigh)
        if st:
            raise FloatingPointError(f"guard failed ({st}) in chunk at step {k}")
        sink("r", ir, br_[:, :nr]); sink("zp", iz, bzp[:, :nz])
        ir += nr; iz += nz; k += mm
    return dict(mem=mem, n_rate=ir, n_modal=iz, window_sender_means=wsum / nwin, raw_rate_min=rmin, raw_rate_max=rmax,
                raw_negative_count=nneg, raw_above_max_count=nhigh, rate_max_bound=float(sn._RMAX), n_window_steps=nwin,
                filter_coef=coef, filter_init=init_rate.tolist(), final=dict(x=X.copy()))


# ------------------------------------------------------------------ identity, pins ------------
def tag(gfac, bfac, ic):
    return f"cal82_{NAME}_a1_{ov.cond_tag(gfac, bfac)}_ic{ic}_{LEVEL}"


def raw_paths(gfac, bfac, ic, dirs=DIRS):
    return {k: os.path.join(dirs["scratch"], f"{tag(gfac, bfac, ic)}_{k}.npy") for k in ("r", "zp")}


def sidecar_path(gfac, bfac, ic, dirs=DIRS):
    return os.path.join(dirs["archive"], tag(gfac, bfac, ic) + "_sidecar.json")


def archive_paths(gfac, bfac, ic, dirs=DIRS):
    b = os.path.join(dirs["archive"], tag(gfac, bfac, ic))
    return b + "_archive.npz", b + "_archive.json", b + "_retention.json"


def sources():
    s = ov.sources(); s["network82_calib.py"] = sha(os.path.join(HERE, "network82_calib.py"))
    return s


def pins():
    p = ov.pins(); p["sources"] = sources()
    p["inputs"].update(calibration_protocol=sha(PROTOCOL), target=sha(TARGET), target_labels=sha(TARGET_LABELS))
    return p


def check_pins(launch):
    now = pins()
    bad = [f"{g}/{k}" for g in ("sources", "inputs", "setup") for k in sorted(set(now[g]) | set(launch.get(g, {}))) if now[g].get(k) != launch.get(g, {}).get(k)]
    if bad:
        raise RuntimeError(f"pinned sources, inputs or setup changed since launch: {bad}")


def identity(gfac, bfac, ic):
    return dict(model=NAME, alpha=1.0, G_over_Gstar=gfac, beta_over_beta_H=bfac, beta_H=ov.BETA_H, G=gfac * ov.GSTAR, p0=au.PAR, m=au.M_POOLED,
                ic=ic, level=LEVEL, dt_s=DT, filter_cadence_s=DT, store_rate_s=STORE_R, store_modal_s=STORE_Z, burn_s=BURN, window_s=WIN,
                windows=["W1"], channels=["PING"], noise=0.0, sc_sha256=au.n82.SC_SHA256, labels_sha256=au.n82.LABELS_SHA256,
                map=ov.map_pins() if bfac else None)


def expected_arrays(N=82):
    T = BURN + WIN
    return dict(r=([N, _steps(T, STORE_R)], "float64"), zp=([N, _steps(T, STORE_Z)], "complex128"))


def raw_bytes():
    return sum(int(np.prod(s)) * (8 if d == "float64" else 16) for s, d in expected_arrays().values())


def operating_record(net, R):
    W = np.asarray(net["W"]); m = np.array(net["m"], float); par = np.array(net["par"], float)
    tonic = par - net["G"] * (W @ m)
    return dict(p_ref=par.tolist(), tonic=tonic.tolist(), tonic_min=float(tonic.min()), tonic_negative_nodes=int((tonic <= 0).sum()),
                in_strength=W.sum(1).tolist())


# ------------------------------------------------------------------ integration ---------------
def integrate(gfac, bfac, ic, launch, dirs=DIRS, burn=BURN, win=WIN):
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    arr, side = raw_paths(gfac, bfac, ic, dirs), sidecar_path(gfac, bfac, ic, dirs)
    if any(os.path.exists(p) for p in list(arr.values()) + [side] + list(archive_paths(gfac, bfac, ic, dirs))):
        raise RuntimeError(f"refusing to overwrite {tag(gfac, bfac, ic)}")
    check_pins(launch)
    R, Rs, net, rcsr, prov, info = ov.setup(gfac, bfac)
    init = ov.initial_conditions(R, Rs, net, ic)
    ident = identity(gfac, bfac, ic)
    shapes = {k: v[0] for k, v in expected_arrays(net["N"]).items()}
    t0 = time.time()
    try:
        mm = {k: np.lib.format.open_memmap(arr[k], "w+", np.float64 if k == "r" else np.complex128, tuple(shapes[k])) for k in arr}
        def sink(kind, start, block):
            mm[kind][..., start:start + block.shape[-1]] = block
        o = run_ping(R, Rs, net, rcsr, DT, burn, win, init, STORE_R, STORE_Z, sink)
        for v in mm.values():
            v.flush()
        del mm
    except Exception as e:
        json.dump(ck._clean(dict(tag=tag(gfac, bfac, ic), status="failed", error=repr(e), identity=ident, launch=launch, elapsed_s=time.time() - t0,
                                 allocated_bytes=sum(os.path.getsize(p) for p in arr.values() if os.path.exists(p)), note="partial arrays kept; not valid data")),
                  open(side, "w"), indent=1)
        raise
    caches = {k: dict(path=os.path.relpath(p, HERE), sha256=sha(p), bytes=os.path.getsize(p)) for k, p in arr.items()}
    meta = dict(tag=tag(gfac, bfac, ic), status="complete", identity=ident, launch=launch, structure=prov,
                setup=dict(G=info["G"], gfac=gfac, bfac=bfac, beta=info["beta"], below_hopf=info["below_hopf"]), operating=operating_record(net, R),
                wall_s=time.time() - t0, caches=caches, shapes=shapes, filter_coefficients=np.asarray(o["filter_coef"]).tolist(),
                initial=dict(x=np.asarray(init["x"]).tolist(), phases=init["phases"], radii_over_R=init["radii_over_R"], R0_baseline=init["R0_baseline"]),
                window_sender_means=o["window_sender_means"].tolist(), raw_rate_min=o["raw_rate_min"].tolist(), raw_rate_max=o["raw_rate_max"].tolist(),
                raw_negative_count=o["raw_negative_count"].tolist(), raw_above_max_count=o["raw_above_max_count"].tolist(), rate_max_bound=o["rate_max_bound"],
                filter_initialization=o["filter_init"], final_state=dict(x=o["final"]["x"].tolist()),
                peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    json.dump(ck._clean(meta), open(side, "w"), indent=1, allow_nan=False)
    return meta


def open_raw(gfac, bfac, ic, dirs=DIRS, block=1_000_000, check_hash=True):
    arr, side = raw_paths(gfac, bfac, ic, dirs), sidecar_path(gfac, bfac, ic, dirs)
    meta = json.load(open(side))
    if meta.get("status") != "complete":
        raise RuntimeError(f"{meta['tag']}: status {meta.get('status')!r}")
    check_pins(meta["launch"])
    if not au._same(meta["identity"], identity(gfac, bfac, ic)):
        raise RuntimeError(f"{meta['tag']}: identity differs")
    if not np.array_equal(np.array(meta["filter_coefficients"]), nc.butter2_lowpass(nc.AA_CUTOFF_HZ, DT)):
        raise RuntimeError(f"{meta['tag']}: filter coefficients differ")
    R, Rs, net, _, _, _ = ov.setup(gfac, bfac)
    init = ov.initial_conditions(R, Rs, net, ic)
    if not np.array_equal(np.array(meta["initial"]["x"]), init["x"]):
        raise RuntimeError(f"{meta['tag']}: initial state differs")
    if not np.array_equal(np.array(meta["filter_initialization"], float), nfd.rate_observation(net, np.array(init["x"], float).reshape(net["N"], -1))):
        raise RuntimeError(f"{meta['tag']}: filter initialization differs from the rate of the initial state")
    out = {}
    for k, (shape, dtype) in expected_arrays(net["N"]).items():
        p = arr[k]; c = meta["caches"][k]
        if meta["shapes"][k] != shape or os.path.getsize(p) != c["bytes"] or (check_hash and sha(p) != c["sha256"]):
            raise RuntimeError(f"{meta['tag']}: {k} shape, size or hash mismatch")
        a = np.load(p, mmap_mode="r")
        if list(a.shape) != shape or str(a.dtype) != dtype:
            raise RuntimeError(f"{meta['tag']}: {k} malformed")
        for s0 in range(0, a.shape[-1], block):
            if not np.all(np.isfinite(a[..., s0:s0 + block])):
                raise RuntimeError(f"{meta['tag']}: {k} not finite near sample {s0}")
        out[k] = a
    return out, meta, (R, Rs, net)


# ------------------------------------------------------------------ extraction ----------------
def extract_w1(r, zp, dt_int, filter_init, R, Rs, net, burn=BURN, win=WIN):
    """network82_pilot.extract for the PING arm and W1 only (same expressions; normalization mean over W1)."""
    W, G, m, N, ts = net["W"], net["G"], np.array(net["m"]), net["N"], R["ts"]
    M, _, _ = au.sd.drive_constants(dict(R["pt"], par=float(R["pt"]["par"])))
    tonic = np.array(au.nfd.tonic(net), float); comp = -G * (W @ m)
    T1 = r.shape[1] // 2
    t1, Wall, _ = au.grid(T1, 1e-3, burn, win); W1 = {"W1": Wall["W1"]}; norm1 = W1["W1"]
    t05, W05all, _ = au.grid(r.shape[1], 5e-4, burn, win); W05 = {"W1": W05all["W1"]}; norm05 = W05["W1"]
    if not np.array_equal(t05[1::2], t1):
        raise RuntimeError("0.5-ms grid does not decimate onto the 1-ms grid")
    if int(norm1.sum()) != int(round(win / 1e-3)):
        raise RuntimeError("W1 sample count")
    A = {}; S = dict(windows={"W1": [float(t1[norm1][0]), float(t1[norm1][-1])]}, bands=dict(primary=list(BAND), secondary=list(BAND2)),
                     norm_means={}, rows={}, failures=[], half_ms_channel=True, normalization_window="W1")
    coeffs, tot = {}, {}; scale = None; a = "PING"
    r1 = np.array(r[:, 1::2]); lr1 = au.lr_blocks(W, G, r1)
    rh = np.array(r); lrh = au.lr_blocks(W, G, rh)
    kr = np.array([nfu.const_rate_series(float(r1[i][norm1].mean()), float(filter_init[i]), dt_int, 1e-3, T1) for i in range(N)])
    lrk = au.lr_blocks(W, G, kr)
    for i in range(N):
        s1, mu = au._obs(r1[i], lr1[i], M, tonic[i], comp[i], ts, norm1, 1e-3)
        S["norm_means"][f"{a}/node{i}"] = mu
        for v, m_ in mu.items():
            if not (np.isfinite(m_) and m_ > 0):
                S["failures"].append(dict(arm=a, node=i, variant=v, mean=m_ if np.isfinite(m_) else None))
        sh = au._obs(rh[i], lrh[i], M, tonic[i], comp[i], ts, norm05, 5e-4)[0]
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
                if key in sh:
                    c05 = nfu.hann_coeffs(sh[key][W05[w]], 5e-4)[0]
                    A.setdefault(f"C05|{lab}", np.zeros((N, c05.size), complex))[i] = c05
                if key == ("rate", "-"):
                    Pf = scale / (f[1] - f[0]) * np.abs(Y) ** 2
                    A.setdefault(f"speclog|{a}|{w}", np.zeros((N, len(pl.SPEC_LOG_EDGES) - 1)))[i] = pl._bins(f, Pf, pl.SPEC_LOG_EDGES)
                    A.setdefault(f"speccar|{a}|{w}", np.zeros((N, len(pl.SPEC_CARRIER_EDGES) - 1)))[i] = pl._bins(f, Pf, pl.SPEC_CARRIER_EDGES)
                if "freq1" not in A:
                    A["freq1"] = f[s_1]; A["freq2"] = f[s_2]
                S["rows"][f"{key[0]}/{a}/{key[1]}/{w}/node{i}"] = dict(
                    S=float(np.sqrt(max(scale * np.sum(np.abs(F) ** 2), 0.0))),
                    E_const=nfu.band_amp(sk[key][wm], 1e-3) if key in sk else None,
                    E_cadence=nfu.e_cadence(sh[key][W05[w]], yw) if key in sh else None)
    del lr1, lrk, kr, rh, lrh
    S["scale"] = scale
    w = "W1"; B_ = dict(drive={}, bold={})
    B_["rate"] = au.stats_from_coeffs(np.array(coeffs[(a, ("rate", "-"), w)]), scale, tot[(a, ("rate", "-"), w)])
    for v in ("full", "local"):
        kd, kb = (a, ("drive", v), w), (a, ("bold", v), w)
        if kd not in coeffs or any(x is None for x in coeffs[kd]):
            B_["drive"][v] = dict(failure="nonpositive or nonfinite mean; not computed"); continue
        B_["drive"][v] = au.stats_from_coeffs(np.array(coeffs[kd]), scale, tot[kd])
        B_["bold"][v] = au.stats_from_coeffs(np.array(coeffs[kb]), scale, tot[kb], flag=B_["drive"][v]["low_band_fraction"])
    ms = au.modal_window(np.asarray(zp)[:, W1[w]])
    A[f"acf|{a}|{w}"] = np.array(ms.pop("_acf")); A[f"modalplv|{a}|{w}"] = np.array(ms.pop("plv"))
    S["stats"] = {w: dict(arms={a: {q: ({v_: {kk: vv for kk, vv in d.items() if kk in ("power", "low_band_fraction", "failure")} for v_, d in B_[q].items()}
                                        if q in ("drive", "bold") else {kk: vv for kk, vv in B_[q].items() if kk in ("power", "low_band_fraction")})
                                    for q in B_}}, modal={a: ms})}
    R0 = np.full(N, h.r_iso(R)); w0 = cs.omega0(R)          # common baseline radius, as network82_overnight.extract_record ([R] * N)
    S["omega0"] = w0; S["R0"] = R0.tolist()
    ps, arrs = pl.phase_stats_v2(np.asarray(zp), R0, w0, W1, t1)
    S["phases"] = {a: ps}
    A[f"phaseplv|{a}|{w}"] = arrs["plv"][w]; A[f"trace|{a}"] = arrs["trace"]; A[f"envtrace|{a}"] = arrs["env_trace"]
    A["spec_log_edges"] = pl.SPEC_LOG_EDGES; A["spec_carrier_edges"] = pl.SPEC_CARRIER_EDGES
    S["T1"] = T1
    return A, S


def expected_keys():
    keys = {"freq1", "freq2", "spec_log_edges", "spec_carrier_edges", "trace|PING", "envtrace|PING"}
    for q in (("rate", "-"), ("drive", "full"), ("drive", "local"), ("bold", "full"), ("bold", "local")):
        lab = f"PING|{q[0]}|{q[1]}|W1"
        keys |= {f"F1|{lab}", f"F2|{lab}", f"var|{lab}", f"C05|{lab}"}
    return keys | {"speclog|PING|W1", "speccar|PING|W1", "acf|PING|W1", "modalplv|PING|W1", "phaseplv|PING|W1"}


# ------------------------------------------------------------------ archive ---------------------
def write_archive(gfac, bfac, ic, A, S, meta, dirs=DIRS):
    npz, js, _ = archive_paths(gfac, bfac, ic, dirs)
    if os.path.exists(npz) or os.path.exists(js):
        raise RuntimeError("refusing to overwrite archive")
    np.savez(npz, **A)
    Sc = json.loads(json.dumps(ck._clean(S), allow_nan=False))
    man = dict(tag=tag(gfac, bfac, ic), identity=meta["identity"], summaries=Sc, summaries_sha256=hashlib.sha256(json.dumps(Sc, sort_keys=True).encode()).hexdigest(),
               sidecar=dict(path=os.path.relpath(sidecar_path(gfac, bfac, ic, dirs), HERE), sha256=sha(sidecar_path(gfac, bfac, ic, dirs))),
               raw=meta["caches"], arrays={k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in A.items()}, npz_sha256=sha(npz),
               schema="network82_pilot SCHEMA_NOTE; PING arm and W1 only", not_reconstructable=pl.NOT_RECONSTRUCTABLE, sources=sources())
    json.dump(man, open(js, "w"), indent=1, allow_nan=False)
    return man


def expected_shapes(N=82):
    """Independent PING/W1 production shapes, dtypes and grids (network82_pilot.expected_shapes with one window and a
    trace over burn + one window)."""
    shp, grids = pl.expected_shapes(LEVEL, BURN, WIN, N)
    ntr = int(round((BURN + WIN) / 1e-3)) // int(round(pl.TRACE_S / 1e-3))
    out = {}
    for k in expected_keys():
        if k.startswith(("trace|", "envtrace|")):
            out[k] = ((N, ntr), "complex128" if k.startswith("trace|") else "float64")
        else:
            out[k] = shp[k]
    return out, grids


def expected_states(gfac, bfac, ic):
    R, Rs, net, _, _, _ = ov.setup(gfac, bfac)
    init = ov.initial_conditions(R, Rs, net, ic)
    x = np.array(init["x"], float)
    return x, nfd.rate_observation(net, x.reshape(net["N"], -1))


def load_archive(gfac, bfac, ic, dirs=DIRS, check_launch=True, check_states=True):
    """network82_pilot.load_archive adapted to the PING/W1 schema: tag, identity, sidecar (hash, complete status, tag,
    identity, launch pins, initial and filter states), summaries and NPZ hashes, key schema, independent shapes, dtypes
    and grids, finiteness with NaN only in empty spectral bins and phase-invalid PLV rows/columns."""
    npz, js, _ = archive_paths(gfac, bfac, ic, dirs)
    man = json.load(open(js)); want = tag(gfac, bfac, ic)
    if man.get("tag") != want or not au._same(man["identity"], identity(gfac, bfac, ic)):
        raise RuntimeError(f"archive identity {man.get('tag')} is not {want}")
    sp = sidecar_path(gfac, bfac, ic, dirs)
    if man["sidecar"]["path"] != os.path.relpath(sp, HERE) or not os.path.exists(sp) or sha(sp) != man["sidecar"]["sha256"]:
        raise RuntimeError(f"{want}: sidecar changed or missing")
    side = json.load(open(sp))
    if side.get("status") != "complete" or side.get("tag") != want or not au._same(side["identity"], man["identity"]):
        raise RuntimeError(f"{want}: sidecar status or identity mismatch")
    if check_launch:
        check_pins(side["launch"])
    if check_states:
        x, fi = expected_states(gfac, bfac, ic)
        if not (np.array_equal(np.array(side["initial"]["x"], float), x) and np.array_equal(np.array(side["filter_initialization"], float), fi)):
            raise RuntimeError(f"{want}: sidecar initial or filter state differs")
    if hashlib.sha256(json.dumps(man["summaries"], sort_keys=True).encode()).hexdigest() != man["summaries_sha256"]:
        raise RuntimeError(f"{want}: manifest summaries changed")
    if sha(npz) != man["npz_sha256"]:
        raise RuntimeError(f"{want}: archive hash mismatch")
    A = dict(np.load(npz)); exp = expected_keys()
    if set(A) != exp or set(man["arrays"]) != exp:
        raise RuntimeError(f"{want}: archive schema mismatch (missing {sorted(exp - set(A))[:5]}, extra {sorted(set(A) - exp)[:5]})")
    shp, grids = expected_shapes()
    for k, (sh_, dt_) in shp.items():
        if tuple(A[k].shape) != tuple(sh_) or str(A[k].dtype) != dt_:
            raise RuntimeError(f"{want}: {k} has {A[k].shape} {A[k].dtype}, protocol expects {sh_} {dt_}")
    for k, g in grids.items():
        if not np.array_equal(A[k], g):
            raise RuntimeError(f"{want}: {k} differs from the protocol grid")
    S = man["summaries"]
    if S.get("normalization_window") != "W1" or not np.isfinite(S.get("scale", np.nan)):
        raise RuntimeError(f"{want}: scale or normalization metadata")
    for k, v in A.items():
        kind = k.split("|")[0]
        if kind == "phaseplv":
            inv = ~np.array(S["phases"]["PING"]["W1"]["phase_valid"], bool); allowed = inv[:, None] | inv[None, :]
            if not np.array_equal(np.isnan(v), allowed) or not np.all(np.isfinite(v[~allowed])):
                raise RuntimeError(f"{want}: {k} NaN pattern differs from the phase-invalid mask or has non-finite valid entries")
        elif kind in ("speclog", "speccar"):
            em = np.broadcast_to(pl._empty_bins(A["spec_log_edges"] if kind == "speclog" else A["spec_carrier_edges"], win=WIN), v.shape)
            if not np.array_equal(np.isnan(v), em) or not np.all(np.isfinite(v[~em])):
                raise RuntimeError(f"{want}: {k} NaN pattern differs from the empty-bin mask or has non-finite populated bins")
        elif not np.all(np.isfinite(v)):
            raise RuntimeError(f"{want}: {k} not finite")
    return A, man


def retire_raw(gfac, bfac, ic, meta, dirs=DIRS):
    _, _, ret = archive_paths(gfac, bfac, ic, dirs); paths_ = raw_paths(gfac, bfac, ic, dirs)
    for k, p in paths_.items():
        if not os.path.exists(p) or os.path.getsize(p) != meta["caches"][k]["bytes"] or sha(p) != meta["caches"][k]["sha256"]:
            raise RuntimeError(f"raw {k} missing or hash mismatch; nothing deleted")
    rec = dict(tag=tag(gfac, bfac, ic), raw={k: dict(c, deleted=False) for k, c in meta["caches"].items()}, archive_validated=True, status="deleting",
               t=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    json.dump(rec, open(ret, "w"), indent=1)
    for k, p in paths_.items():
        os.remove(p); rec["raw"][k]["deleted"] = True; json.dump(rec, open(ret, "w"), indent=1)
    rec["status"] = "retired"; json.dump(rec, open(ret, "w"), indent=1)
    return rec


def _rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def record_job(args):
    gfac, bfac, ic, launch, dirs, rss_cap = args[:6]
    acc = dict(cond=ov.cond_tag(gfac, bfac), ic=ic, status="ok", integration_s=None, extraction_s=None, archive_s=None, retire_s=None)
    def done(**kw):
        acc.update(kw); acc["peak_rss_GB"] = _rss(); return acc
    try:
        meta = integrate(gfac, bfac, ic, launch, dirs)
    except Exception as e:
        side = sidecar_path(gfac, bfac, ic, dirs)
        return done(status="integration_failed", error=repr(e), integration_s=json.load(open(side)).get("elapsed_s") if os.path.exists(side) else None)
    acc["integration_s"] = meta["wall_s"]
    if int(np.sum(meta["raw_negative_count"]) + np.sum(meta["raw_above_max_count"])):
        return done(status="physical_range_failure")
    t1 = time.time()
    try:
        a, m, (R, Rs, net) = open_raw(gfac, bfac, ic, dirs)
        A, S = extract_w1(a["r"], a["zp"], DT, m["filter_initialization"], R, Rs, net)
        del a
    except Exception as e:
        return done(status="extraction_failed", error=repr(e), extraction_s=time.time() - t1)
    acc["extraction_s"] = time.time() - t1
    if _rss() > rss_cap:
        return done(status="rss_cap_exceeded")
    if S["failures"]:
        return done(status="normalization_failure", failures=S["failures"][:5])
    t2 = time.time()
    try:
        write_archive(gfac, bfac, ic, A, S, meta, dirs); load_archive(gfac, bfac, ic, dirs)
    except Exception as e:
        return done(status="archive_failed", error=repr(e), archive_s=time.time() - t2)
    acc["archive_s"] = time.time() - t2
    if _rss() > rss_cap:
        return done(status="rss_cap_exceeded")
    t3 = time.time()
    try:
        retire_raw(gfac, bfac, ic, meta, dirs)
    except Exception as e:
        return done(status="retirement_failed", error=repr(e), retire_s=time.time() - t3)
    return done(retire_s=time.time() - t3)


# ------------------------------------------------------------------ target and score ----------
def load_target():
    if sha(TARGET) != TARGET_SHA:
        raise RuntimeError("target hash changed")
    Z = np.loadtxt(TARGET, delimiter=",")
    lab = open(TARGET_LABELS).read().strip().split(","); lab_sc = open(ov.LABELS).read().strip().split(",")
    iu = np.triu_indices(82, 1); z = Z[iu]
    if lab != lab_sc or Z.shape != (82, 82) or not np.array_equal(Z, Z.T) or not np.all(np.isfinite(z)) or z.size != 3321:
        raise RuntimeError("target malformed")
    return z


def target_transform(C, eps=CAP_EPS, tol=1e-10):
    """Signed correlation edges -> Fisher z of the rectified correlation (target convention), with cap count."""
    C = np.asarray(C, float)
    if not np.all(np.isfinite(C)):
        raise ValueError("nonfinite FC")
    if np.any(np.abs(C) > 1 + tol):
        raise ValueError("correlation outside [-1, 1] beyond 1e-10")
    rc = np.minimum(np.maximum(C, 0.0), 1.0 - eps)
    return np.arctanh(rc), int(np.sum(np.maximum(C, 0.0) > 1.0 - eps))


def score(zbar, z):
    d = zbar - z
    return dict(rmse=float(np.sqrt(np.mean(d * d))), pearson=float(np.corrcoef(zbar, z)[0, 1]) if np.std(zbar) > 0 else None,
                spearman=float(spearmanr(zbar, z).statistic) if np.std(zbar) > 0 else None)


def baselines(z):
    return dict(mean_only_rmse=float(np.std(z)), zero_rmse=float(np.sqrt(np.mean(z * z))))


def fc_from_archive(A, S, key=("bold", "full")):
    """Signed FC matrix, powers and eligibility from W1 PING coefficients (same expressions as the frozen code)."""
    lab = f"PING|{key[0]}|{key[1]}|W1"
    flag = S["stats"]["W1"]["arms"]["PING"]["drive"][key[1]]["low_band_fraction"] if key[0] == "bold" else None
    st = au.stats_from_coeffs(A[f"F1|{lab}"], S["scale"], A[f"var|{lab}"], flag=flag)
    P = np.array(st["power"], float); low = np.array(st["low_band_fraction"], bool)
    F = np.array([[np.nan if x is None else x for x in row] for row in st["fc"]], float)
    iu = np.triu_indices(82, 1); e = F[iu]
    elig = dict(finite_fc=bool(np.all(np.isfinite(e))), positive_power=bool(np.all(P > 0)), no_low_band=bool(not low.any()),
                n_low_band=int(low.sum()), n_nonpositive_power=int((P <= 0).sum()), normalization_failures=len(S.get("failures", [])))
    elig["eligible"] = bool(elig["finite_fc"] and elig["positive_power"] and elig["no_low_band"] and elig["normalization_failures"] == 0)
    return e, P, elig


# ------------------------------------------------------------------ production wrapper --------
CAMPAIGN_START = "2026-10-17 11:45:09"          # preflight start; 4-h elapsed cap (decision 8bb7436)
DECISION = os.path.join(au.NOTES, "2026-10-17_kaiti_fc_calibration", "preflight_decision.md")
REVIEW_CHECKS = os.path.join(au.NOTES, "2026-10-17_kaiti_fc_calibration", "preflight_review_checks.json")
PREFLIGHT1 = os.path.join(NOTES, "preflight_calib.json")
PREFLIGHT2 = os.path.join(NOTES, "preflight_calib_v2.json")
LOAD = 1.35
SUMMARY_RESERVE_S = 1800.0
LOGP = os.path.join(NOTES, "calib_batch_log.json")


def _epoch(s):
    return time.mktime(time.strptime(s, "%Y-%m-%d %H:%M:%S"))


def reused_inputs():
    out = {}
    for g in GFACS_REUSED:
        for b in BFACS:
            for ic in ICS:
                npz, js, _ = ov.archive_paths(g, b, LEVEL, ic)
                out[ov.tag(g, b, LEVEL, ic)] = dict(npz=sha(npz), manifest=sha(js), sidecar=sha(ov.sidecar_path(g, b, LEVEL, ic)))
    return out


def forecast_job_factory(meas):
    def fj(j):
        c = LOAD * (meas["integration_s"] + meas["extraction_s"] + meas["io_s"])
        return dict(compute_s=c, elapsed_s=c, scratch_bytes=raw_bytes(), output_bytes=meas["output_bytes_per_record"])
    return fj


def batch_forecast(meas, used_processing_h, now=None, caps=CAPS):
    now = time.time() if now is None else now
    fj = forecast_job_factory(meas); n = len(campaign_order()); job = fj(None)
    comp_h = used_processing_h + (n * job["compute_s"] + SUMMARY_RESERVE_S) / 3600
    el_h = (now - _epoch(CAMPAIGN_START)) / 3600 + (np.ceil(n / caps["workers"]) * job["elapsed_s"] + SUMMARY_RESERVE_S) / 3600
    scr = caps["workers"] * raw_bytes() / 1e9; outg = n * meas["output_bytes_per_record"] / 1e9
    return dict(n_records=n, job_s=job["compute_s"], used_processing_h=used_processing_h, compute_h_total=comp_h, elapsed_h_from_campaign_start=el_h,
                peak_scratch_GB=scr, output_GB=outg, load_factor=LOAD, summary_reserve_s=SUMMARY_RESERVE_S, measured=meas,
                fits=bool(comp_h <= caps["compute_hours"] and el_h <= caps["elapsed_hours"] and scr <= caps["scratch_GB"] and outg <= caps["output_GB"]))


def other_runs():
    import subprocess
    p = subprocess.run(["pgrep", "-f", r"network82_calib.py launch|network82_.*_launch.py"], capture_output=True, text=True)
    if p.returncode == 1:
        return []
    if p.returncode != 0:
        raise RuntimeError(f"pgrep failed with exit code {p.returncode}; not launching")
    return [int(x) for x in p.stdout.split() if int(x) != os.getpid()]


def allocated_factory(dirs):
    def al(j):
        return 0, sum(os.path.getsize(p) for p in raw_paths(j[0], j[1], j[2], dirs).values() if os.path.exists(p))
    return al


def preconditions(dirs=DIRS, preflight=None, require_clean=True, require_committed=True):
    preflight = preflight or os.path.join(NOTES, "preflight_calib_v3.json")
    import network82_pilot_launch as pwl
    bad = []
    for p_, name in ((PROTOCOL, "protocol"), (DECISION, "decision")):
        if not os.path.exists(p_):
            bad.append(f"no {name}")
    if not os.path.exists(preflight) or json.load(open(preflight)).get("overall") != "pass":
        bad.append("preflight missing or not passing")
    elif require_committed and not pwl.committed(preflight):
        bad.append("preflight not committed")
    if os.path.exists(os.path.join(dirs["out"], "calib_batch_log.json")):
        bad.append("refusing to overwrite the batch log")
    for g, b, ic in campaign_order():
        if any(os.path.exists(x) for x in list(raw_paths(g, b, ic, dirs).values()) + [sidecar_path(g, b, ic, dirs)] + list(archive_paths(g, b, ic, dirs))):
            bad.append(f"refusing to overwrite {tag(g, b, ic)}")
    lr = au.launch_record()
    if require_clean and not lr["ping_tree_clean"]:
        bad.append("ping tree not clean")
    if other_runs():
        bad.append("other network82 launches running")
    return bad, lr


def launch(authorization, dirs=DIRS, dry_run=False, executor=None, job_fn=None, require_clean=True, require_committed=True, preflight=None):
    preflight = preflight or os.path.join(NOTES, "preflight_calib_v3.json")
    import network82_pilot_launch as pwl
    from concurrent.futures import ProcessPoolExecutor
    import multiprocessing as mp
    bad, lr = preconditions(dirs, preflight, require_clean, require_committed)
    if bad:
        raise SystemExit("not launching: " + "; ".join(bad))
    pf = json.load(open(preflight)); meas = pf["forecast_inputs"]; used = pf["used_processing_h"]
    fc = batch_forecast(meas, used)
    if not fc["fits"]:
        raise SystemExit(f"not launching: forecast does not fit the caps {fc}")
    caps = dict(CAPS, compute_hours=CAPS["compute_hours"] - used, summary_reserve_s=SUMMARY_RESERVE_S)
    me = os.path.abspath(__file__)
    launch_rec = dict(lr, **pins(), caps=caps, forecast=fc, worker_authorization=authorization, wrapper=dict(path=os.path.relpath(me, HERE), sha256=sha(me)),
                      protocol=dict(path=os.path.relpath(PROTOCOL, HERE), sha256=sha(PROTOCOL)), decision=dict(path=os.path.relpath(DECISION, HERE), sha256=sha(DECISION)),
                      review_checks=dict(path=os.path.relpath(REVIEW_CHECKS, HERE), sha256=sha(REVIEW_CHECKS)) if os.path.exists(REVIEW_CHECKS) else None,
                      preflights={os.path.basename(p_): sha(p_) for p_ in (PREFLIGHT1, PREFLIGHT2, preflight)}, reused_inputs=reused_inputs(),
                      order=[list(o) for o in campaign_order()], campaign_start=CAMPAIGN_START, blas_threads=os.environ.get("VECLIB_MAXIMUM_THREADS"))
    launch_rec.pop("order_auto", None)
    if dry_run:
        return dict(launch=launch_rec)
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    log = pwl.DurableLog(os.path.join(dirs["out"], "calib_batch_log.json"), dict(launch=launch_rec))
    log.append(dict(t=time.strftime("%H:%M:%S"), event="launched calibration search", n_records=len(campaign_order()), forecast_fits=fc["fits"]))
    js = [(g, b, ic, launch_rec, dirs, CAPS["rss_GB"]) for g, b, ic in campaign_order()]
    base_out = pl.dir_bytes(dirs["out"])
    ex = executor or ProcessPoolExecutor(CAPS["workers"], mp_context=mp.get_context("spawn"))
    with ex:
        q = pl.run_queue(js, job_fn or record_job, ex, caps, dirs, log, t_start=_epoch(CAMPAIGN_START), forecast_job=forecast_job_factory(meas),
                         allocated=allocated_factory(dirs), measure=lambda: (pl.dir_bytes(dirs["out"]) - base_out, pl.dir_bytes(dirs["scratch"])))
    log.save(queue=q)
    log.append(dict(t=time.strftime("%H:%M:%S"), event="finished", compute_h=q["totals"]["compute_s"] / 3600, stop=q["stop"], not_submitted=q["not_submitted"]))
    return log.path


# ------------------------------------------------------------------ summary -------------------
def ensemble(per_ic, z):
    """per_ic: {ic: dict(edges=signed FC vector or None, eligible=bool)} for the three declared ICs. Transforms each
    record, averages over ALL declared ICs; a condition with a missing, nonfinite or ineligible IC is descriptive only."""
    zs = []; caps_ = {}; complete = True
    for ic in ICS:
        r = per_ic.get(ic)
        if r is None or r.get("edges") is None or not np.all(np.isfinite(r["edges"])):
            complete = False; continue
        zt, nc_ = target_transform(r["edges"]); zs.append(zt); caps_[ic] = nc_
    out = dict(n_transformed=len(zs), n_declared=len(ICS), capped_entries=caps_)
    if complete and len(zs) == len(ICS):
        zbar = np.mean(zs, 0); out["score"] = score(zbar, z); out["zbar_mean"] = float(zbar.mean())
    else:
        out["score"] = None
    out["nominable"] = bool(out["score"] is not None and all(per_ic[ic].get("eligible") for ic in ICS))
    return out


def nominate(conds):
    """Lowest-RMSE nominable condition per beta; ties by smaller G. conds: {(g, b): ensemble dict}."""
    out = {}
    for b in BFACS:
        c = sorted(((v["score"]["rmse"], g) for (g, bb), v in conds.items() if bb == b and v["nominable"]))
        if not c:
            out[f"b{b:g}"] = None; continue
        rm, g = c[0]; gs = sorted(g_ for (g_, bb) in conds if bb == b)
        out[f"b{b:g}"] = dict(G_over_Gstar=g, rmse=rm, at_boundary=bool(g in (gs[0], gs[-1])), status="preliminary nomination; not a calibrated coupling")
    return out


def _desc(e, P, S, sc, kind):
    ph = S["phases"]["PING"]["W1"]; rows = S["rows"]
    Sv = [rows.get(f"bold/PING/full/W1/node{i}", {}).get("S") for i in range(82)]
    Ec = [rows.get(f"bold/PING/full/W1/node{i}", {}).get("E_cadence") for i in range(82)]
    Ek = [rows.get(f"bold/PING/full/W1/node{i}", {}).get("E_const") for i in range(82)]
    fin = np.isfinite(e)
    return dict(source=kind, fc_mean=float(np.nanmean(e)) if fin.any() else None, fc_sd=float(np.nanstd(e)) if fin.any() else None,
                fc_min=float(np.nanmin(e)) if fin.any() else None, fc_max=float(np.nanmax(e)) if fin.any() else None,
                negative_fraction=float(np.mean(e[fin] < 0)) if fin.any() else None, n_finite_edges=int(fin.sum()),
                fc_sc_pearson=float(np.corrcoef(e[fin], sc[fin])[0, 1]) if fin.sum() > 2 and np.std(e[fin]) > 0 else None,
                S_bold_median=float(np.median([x for x in Sv if x is not None])) if any(x is not None for x in Sv) else None,
                E_cadence_median=float(np.median([x for x in Ec if x is not None])) if any(x is not None for x in Ec) else None,
                E_const_median=float(np.median([x for x in Ek if x is not None])) if any(x is not None for x in Ek) else None,
                E_step="UNASSESSED", kuramoto_mean=ph.get("kuramoto_mean"), kuramoto_sd=ph.get("kuramoto_sd"), plv_mean=ph.get("plv_mean"),
                locked_pair_fraction=ph.get("locked_pair_fraction"), freq_spread_sd_hz=ph.get("freq_spread_hz", {}).get("sd"),
                n_phase_valid=ph.get("n_phase_valid"), n_oscillatory=ph.get("n_oscillatory"), global_locking_label=ph.get("global_locking_label"))


def summarize(dirs=DIRS, out_path=os.path.join(NOTES, "calib_summary.json")):
    if os.path.exists(out_path):
        raise SystemExit("refusing to overwrite the summary")
    t0 = time.time(); z = load_target()
    _, _, net, _, _, _ = ov.setup(1.0, 0.0); sc = np.asarray(net["W"])[np.triu_indices(82, 1)]
    conds, table = {}, {}
    for g in GFACS_REUSED + GFACS_NEW:
        for b in BFACS:
            per_ic, desc = {}, {}
            for ic in ICS:
                try:
                    if g in GFACS_REUSED:
                        A, man = ov.load_archive(g, b, LEVEL, ic); e, P, el = fc_from_archive_overnight(A, man["summaries"]); kind = "reused overnight (W1+W2 normalization)"
                    else:
                        A, man = load_archive(g, b, ic, dirs); e, P, el = fc_from_archive(A, man["summaries"]); kind = "new (W1 normalization)"
                except Exception as ex_:
                    per_ic[ic] = dict(edges=None, eligible=False); desc[ic] = dict(missing=repr(ex_)); continue
                per_ic[ic] = dict(edges=e, eligible=el["eligible"])
                d = _desc(e, P, man["summaries"], sc, kind); d["eligibility"] = el
                if np.all(np.isfinite(e)):
                    zt, ncap = target_transform(e); d["score"] = score(zt, z); d["capped_entries"] = ncap
                desc[ic] = d
            ens = ensemble(per_ic, z); conds[(g, b)] = ens
            table[ov.cond_tag(g, b)] = dict(G_over_Gstar=g, beta_over_beta_H=b, per_ic=desc, ensemble=ens)
    out = dict(target=dict(path=os.path.relpath(TARGET, HERE), sha256=sha(TARGET), n_edges=int(z.size), **baselines(z)), conditions=table,
               nomination=nominate(conds), scope="exploratory single-step (0.5 ms) search; E_step UNASSESSED; preliminary nomination only; not a calibrated coupling",
               summary_s=time.time() - t0)
    json.dump(ck._clean(out), open(out_path, "w"), indent=1, allow_nan=False)
    plot_summary(out, out_path.replace(".json", ".png"))
    return out


def plot_summary(out, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    base = out["target"]["mean_only_rmse"]
    for ax, b in zip(axs, BFACS):
        gs = sorted({v["G_over_Gstar"] for v in out["conditions"].values()})
        for ic, mk in zip(ICS, ("o", "s", "^")):
            ys = [out["conditions"][ov.cond_tag(g, b)]["per_ic"][ic].get("score", {}).get("rmse") if isinstance(out["conditions"][ov.cond_tag(g, b)]["per_ic"].get(ic), dict) else None for g in gs]
            ax.plot([g for g, y in zip(gs, ys) if y is not None], [y for y in ys if y is not None], mk, mfc="none", label=f"IC {ic}")
        ye = [(g, out["conditions"][ov.cond_tag(g, b)]["ensemble"]["score"]) for g in gs]
        ax.plot([g for g, s_ in ye if s_], [s_["rmse"] for g, s_ in ye if s_], "k-", label="3-IC ensemble")
        ax.axhline(base, color="gray", ls="--", label="mean-only baseline")
        ax.set_xscale("log"); ax.set_xlabel("G / G*"); ax.set_title(f"beta = {b:g} beta_H")
    axs[0].set_ylabel("z-space RMSE vs HCP FC"); axs[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=130)


# ------------------------------------------------------------------ preflight v2 (no neural integration)
SYN = dict(g=100.0, b=0.8, ic=402)
SYN_FREQS = (0.02, 0.035, 0.05, 0.07)


def _hann_band(y, dt):
    """Independent Hann rfft of a mean-subtracted series: primary-band coefficients (0.01-0.1 Hz inclusive) and scale."""
    n = y.size; w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    Y = np.fft.rfft((y - y.mean()) * w); df = 1.0 / (n * dt)
    k = np.arange(Y.size); sel = (k >= int(round(0.01 / df))) & (k <= int(round(0.1 / df)))
    return Y[sel], 2 * dt / np.sum(w ** 2) * df


def _synthetic_worker(root):
    """Spawned: production-shaped synthetic raw record at (100 G*, 0.8 beta_H, IC 402) with prescribed in-band signals;
    extract with extract_w1 from memory maps; compare with an independent per-node calculation; affine normalization;
    near-threshold phase validity; archive bytes, time and RSS. No neural integration."""
    import hemodynamics as hd
    g, b, ic = SYN["g"], SYN["b"], SYN["ic"]
    R, Rs, net, _, _, _ = ov.setup(g, b); N = net["N"]
    T05 = _steps(BURN + WIN, STORE_R); T1z = _steps(BURN + WIN, STORE_Z)
    os.makedirs(root, exist_ok=True)
    paths_ = {k: os.path.join(root, f"syn_{k}.npy") for k in ("r", "zp")}
    r = np.lib.format.open_memmap(paths_["r"], "w+", np.float64, (N, T05)); zp = np.lib.format.open_memmap(paths_["zp"], "w+", np.complex128, (N, T1z))
    rng = np.random.default_rng(17); B = 2e-3 * rng.standard_normal((N, len(SYN_FREQS))); ph0 = rng.uniform(0, 2 * np.pi, len(SYN_FREQS))
    base = 0.5 + 0.02 * rng.uniform(-1, 1, (N, 1))
    for s0 in range(0, T05, 400_000):
        t = (np.arange(s0, min(s0 + 400_000, T05)) + 1) * STORE_R
        sig = np.stack([np.sin(2 * np.pi * f * t + p) for f, p in zip(SYN_FREQS, ph0)])
        r[:, s0:s0 + t.size] = base + B @ sig + 1e-3 * np.sin(2 * np.pi * 32.27 * t)[None, :]
    Rb = h.r_iso(R); Rreg = np.array([h.r_iso(S) for S in Rs]); k_thr = int(np.argmax(np.abs(Rreg - Rb)))
    amp_thr = 0.5 * cs.COVER_FRAC * (Rb + Rreg[k_thr])           # between the baseline and regional thresholds
    for s0 in range(0, T1z, 200_000):
        t = (np.arange(s0, min(s0 + 200_000, T1z)) + 1) * STORE_Z
        z = Rb * (1 + 0.05 * np.sin(2 * np.pi * 0.03 * t)) * np.exp(1j * 2 * np.pi * (32.27 + 1e-3 * np.arange(N)[:, None] / N) * t)
        z[k_thr] = amp_thr * np.exp(1j * 2 * np.pi * 32.27 * t)
        zp[:, s0:s0 + t.size] = z
    r.flush(); zp.flush(); del r, zp
    fi = list(base[:, 0])
    a = {k: np.load(p, mmap_mode="r") for k, p in paths_.items()}
    t0 = time.time(); A, S = extract_w1(a["r"], a["zp"], DT, fi, R, Rs, net); t_ext = time.time() - t0
    rss_ext = _rss()
    # independent per-node calculation
    rr_ = np.load(paths_["r"]); r1 = rr_[:, 1::2]; W = np.asarray(net["W"]); G = net["G"]; m = np.array(net["m"]); ts = R["ts"]
    M, _, _ = au.sd.drive_constants(dict(R["pt"], par=float(R["pt"]["par"]))); tonic = np.array(au.nfd.tonic(net), float); comp = -G * (W @ m)
    t1 = (np.arange(r1.shape[1]) + 1) * 1e-3; w1 = (t1 >= BURN - 1e-12) & (t1 < BURN + WIN - 1e-12)
    lr = G * (W @ r1)
    dmax = {}; Find = {}; mus = []
    for v in ("full", "local"):
        Fb = []; Fd = []
        for i in range(N):
            X = (M * r1[i] + tonic[i] + comp[i] + (lr[i] if v == "full" else 0.0)) / ts
            mu = X[w1].mean(); mus.append((v, i, mu, S["norm_means"][f"PING/node{i}"][v]))
            u = X / mu; y = hd.linear_exact(u - 1, 1e-3)
            Fd.append(_hann_band(u[w1], 1e-3)[0]); Fb.append(_hann_band(y[w1], 1e-3)[0])
        Find[("drive", v)] = np.array(Fd); Find[("bold", v)] = np.array(Fb)
    Fr = np.array([_hann_band(r1[i][w1] / ts, 1e-3)[0] for i in range(N)]); Find[("rate", "-")] = Fr
    sc_ind = _hann_band(r1[0][w1], 1e-3)[1]
    for key, F in Find.items():
        Fa = A[f"F1|PING|{key[0]}|{key[1]}|W1"]
        dmax[f"{key[0]}_{key[1]}_F1_rel"] = float(np.max(np.abs(Fa - F)) / np.max(np.abs(F)))
        Ca = np.real(Fa @ Fa.conj().T); Ci = np.real(F @ F.conj().T)
        fa = Ca / np.sqrt(np.outer(np.diag(Ca), np.diag(Ca))); fi_ = Ci / np.sqrt(np.outer(np.diag(Ci), np.diag(Ci)))
        dmax[f"{key[0]}_{key[1]}_FC_abs"] = float(np.max(np.abs(fa - fi_)))
        dmax[f"{key[0]}_{key[1]}_power_rel"] = float(np.max(np.abs(np.diag(Ca) - np.diag(Ci)) / np.diag(Ci)))
    dmax["scale_rel"] = abs(S["scale"] - sc_ind) / sc_ind
    dmax["norm_mean_rel"] = max(abs(x - y) / abs(x) for _, _, x, y in mus)
    # cadence and constant terms recomputed from the independently built series with the frozen helpers
    t05 = (np.arange(rr_.shape[1]) + 1) * STORE_R; w05 = (t05 >= BURN - 1e-12) & (t05 < BURN + WIN - 1e-12)
    ec = []; ek = []
    for i in (0, 41, 81):
        X05 = (M * rr_[i] + tonic[i] + comp[i] + G * (W[i] @ rr_)) / ts; X1 = (M * r1[i] + tonic[i] + comp[i] + lr[i]) / ts
        mu1 = X1[w1].mean(); mu05 = X05[w05].mean()
        y05 = hd.linear_exact(X05 / mu05 - 1, 5e-4); y1 = hd.linear_exact(X1 / mu1 - 1, 1e-3)
        ec.append(abs(nfu.e_cadence(y05[w05], y1[w1]) - S["rows"][f"bold/PING/full/W1/node{i}"]["E_cadence"]) / max(S["rows"][f"bold/PING/full/W1/node{i}"]["E_cadence"], 1e-300))
        kr = nfu.const_rate_series(float(r1[i][w1].mean()), float(fi[i]), DT, 1e-3, r1.shape[1])
        Xk = (M * kr + tonic[i] + comp[i] + G * (W[i] @ np.array([nfu.const_rate_series(float(r1[j][w1].mean()), float(fi[j]), DT, 1e-3, r1.shape[1]) for j in range(N)]))) / ts
        yk = hd.linear_exact(Xk / Xk[w1].mean() - 1, 1e-3)
        ref = S["rows"][f"bold/PING/full/W1/node{i}"]["E_const"]
        ek.append(abs(nfu.band_amp(yk[w1], 1e-3) - ref) / max(abs(ref), 1e-300) if ref else abs(nfu.band_amp(yk[w1], 1e-3)))
    dmax["E_cadence_rel_max_3nodes"] = float(max(ec)); dmax["E_const_rel_max_3nodes"] = float(max(ek))
    # affine normalization: mu2 = 1.1 mu gives y2 = a y1 + (a - 1) y_step with a = mu / mu2; FC unchanged
    i = 5; X = (M * r1[i] + tonic[i] + comp[i] + lr[i]) / ts; mu = X[w1].mean(); mu2 = 1.1 * mu; a_ = mu / mu2
    y1 = hd.linear_exact(X / mu - 1, 1e-3); y2 = hd.linear_exact(X / mu2 - 1, 1e-3); ys = hd.linear_exact(np.ones_like(X), 1e-3)
    aff = float(np.max(np.abs(y2 - (a_ * y1 + (a_ - 1) * ys))) / np.max(np.abs(y1)))
    Fb2 = Find[("bold", "full")].copy(); Fb2[i] = _hann_band(y2[w1], 1e-3)[0]
    C1 = np.real(Find[("bold", "full")] @ Find[("bold", "full")].conj().T); C2 = np.real(Fb2 @ Fb2.conj().T)
    fc_aff = float(np.max(np.abs(C1 / np.sqrt(np.outer(np.diag(C1), np.diag(C1))) - C2 / np.sqrt(np.outer(np.diag(C2), np.diag(C2))))))
    ystep_ptp_W1 = float(np.ptp(ys[w1])); ystep_band = nfu.band_amp(ys[w1], 1e-3)
    # near-threshold phase validity (common baseline radius)
    pv = S["phases"]["PING"]["W1"]["phase_valid"]
    thr = dict(node=k_thr, baseline_R0=float(Rb), regional_R0=float(Rreg[k_thr]), amplitude=float(amp_thr), valid_under_baseline=bool(amp_thr > cs.COVER_FRAC * Rb),
               valid_under_regional=bool(amp_thr > cs.COVER_FRAC * Rreg[k_thr]), extracted_valid=pv[k_thr])
    npz = os.path.join(root, "syn_archive.npz"); np.savez(npz, **A); nbytes = os.path.getsize(npz)
    payload = sum(v.nbytes for v in A.values())
    e, P, el = fc_from_archive(A, S)
    del a, rr_, r1, lr
    return dict(extraction_s=t_ext, rss_after_extraction_GB=rss_ext, peak_rss_GB=_rss(), archive_file_bytes=nbytes, archive_payload_bytes=payload,
                keys_ok=set(A) == expected_keys(), discrepancies=dmax, affine=dict(rel_max=aff, fc_abs_max=fc_aff, y_step_ptp_W1=ystep_ptp_W1, y_step_band_amp_W1=ystep_band),
                threshold=thr, eligibility=el, n_primary_bins=int(A["F1|PING|bold|full|W1"].shape[1]), paths=paths_, S=json.loads(json.dumps(ck._clean(S))), npz=npz)


def preflight2(path=PREFLIGHT2):
    """Non-neural preflight after Kaiti's decision (8bb7436). Run 1 (preflight_calib.json, FAIL) is kept. A check that
    raises is recorded as a failed record (status 'error') before re-raising."""
    if os.path.exists(path):
        raise SystemExit("refusing to overwrite the preflight")
    holder = {}
    try:
        return _preflight2(path, holder)
    except Exception as e_:
        r = holder.get("res", {}); r.update(overall="fail", status="error", error=repr(e_))
        json.dump(ck._clean(r), open(path, "w"), indent=1, default=str)
        raise


def _preflight2(path, holder):
    from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
    import multiprocessing as mp, shutil
    T0 = time.time(); res = dict(checks={}, started=time.strftime("%Y-%m-%d %H:%M:%S %Z"), neural_simulated_seconds=0.0)
    holder["res"] = res
    def check(name, ok, **kw):
        res["checks"][name] = dict(pass_=bool(ok), **kw)
    def refuses(fn, word):
        try:
            fn()
        except (RuntimeError, SystemExit, ValueError) as e_:
            return word in str(e_)
        return False
    root = os.path.join(au.ne.CACHE, "cal82_preflight2"); shutil.rmtree(root, ignore_errors=True); os.makedirs(root)
    # 1. target and score fixtures
    z = load_target()
    zc, _ = target_transform(np.zeros(3321)); zn, _ = target_transform(-0.5 * np.ones(3321)); zu, ncap = target_transform(np.ones(3321))
    za, _ = target_transform(np.full(3, 0.6)); zb, _ = target_transform(np.full(3, -0.6))
    check("target_and_score", z.size == 3321 and (z == 0).sum() == 11 and abs(score(zc, z)["rmse"] - 0.3112532) < 1e-6 and np.all(zn == 0) and ncap == 3321
          and abs(score(np.full(3321, z.mean()), z)["rmse"] - 0.192051) < 1e-6 and abs(((za + zb) / 2)[0] - np.arctanh(0.6) / 2) < 1e-15
          and refuses(lambda: target_transform(np.array([1 + 1e-9])), "outside"), mean_only=baselines(z))
    # 2. production-shaped synthetic extraction (spawned worker for clean RSS)
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        fx = ex.submit(_synthetic_worker, os.path.join(root, "syn")).result()
    d = fx["discrepancies"]
    tol = dict(F1_rel=1e-12, FC_abs=1e-12, power_rel=1e-12, scale_rel=1e-14, norm_mean_rel=1e-14, E_rel=1e-9)
    ok = (fx["keys_ok"] and fx["n_primary_bins"] == 91 and all(d[k] <= tol["F1_rel"] for k in d if k.endswith("F1_rel")) and all(d[k] <= tol["FC_abs"] for k in d if k.endswith("FC_abs"))
          and all(d[k] <= tol["power_rel"] for k in d if k.endswith("power_rel")) and d["scale_rel"] <= tol["scale_rel"] and d["norm_mean_rel"] <= tol["norm_mean_rel"]
          and d["E_cadence_rel_max_3nodes"] <= tol["E_rel"] and d["E_const_rel_max_3nodes"] <= tol["E_rel"] and fx["eligibility"]["eligible"] and fx["peak_rss_GB"] < CAPS["rss_GB"])
    check("synthetic_production_extraction", ok, tolerances=tol, **{k: v for k, v in fx.items() if k not in ("paths", "S", "npz")})
    check("affine_normalization", fx["affine"]["rel_max"] < 1e-12 and fx["affine"]["fc_abs_max"] < 1e-12, **fx["affine"])
    t_ = fx["threshold"]
    check("phase_threshold_uses_baseline_radius", t_["valid_under_baseline"] != t_["valid_under_regional"] and t_["extracted_valid"] == t_["valid_under_baseline"], **t_)
    # 3. archive validator: synthetic production archive at (100 G*, 0.8 beta_H, IC 402) in test dirs, then targeted rejections
    dirs = dict(out=os.path.join(root, "out"), archive=os.path.join(root, "out", "archive"), scratch=os.path.join(root, "syn"))
    os.makedirs(dirs["archive"], exist_ok=True)
    g, b, ic = SYN["g"], SYN["b"], SYN["ic"]
    for k, p_ in fx["paths"].items():
        os.replace(p_, raw_paths(g, b, ic, dirs)[k])
    x0, fi0 = expected_states(g, b, ic)
    R, Rs, net, _, prov, _ = ov.setup(g, b)
    caches = {k: dict(path=os.path.relpath(p_, HERE), sha256=sha(p_), bytes=os.path.getsize(p_)) for k, p_ in raw_paths(g, b, ic, dirs).items()}
    side = dict(tag=tag(g, b, ic), status="complete", identity=identity(g, b, ic), launch=pins(), caches=caches, shapes={k: v[0] for k, v in expected_arrays().items()},
                filter_coefficients=nc.butter2_lowpass(nc.AA_CUTOFF_HZ, DT).tolist(), initial=dict(x=x0.tolist()), filter_initialization=fi0.tolist())
    json.dump(side, open(sidecar_path(g, b, ic, dirs), "w"))
    check("open_raw_accepts_consistent_states", not refuses(lambda: open_raw(g, b, ic, dirs), ""))
    bad = dict(side, filter_initialization=list(np.array(fi0) + 1e-9)); json.dump(bad, open(sidecar_path(g, b, ic, dirs), "w"))
    check("open_raw_rejects_filter_initialization", refuses(lambda: open_raw(g, b, ic, dirs), "filter initialization"))
    json.dump(side, open(sidecar_path(g, b, ic, dirs), "w"))
    A = dict(np.load(fx["npz"])); S = fx["S"]
    write_archive(g, b, ic, A, S, side, dirs)
    check("archive_reload_production_shapes", not refuses(lambda: load_archive(g, b, ic, dirs), ""))
    npz, js, _ = archive_paths(g, b, ic, dirs); spath = sidecar_path(g, b, ic, dirs)
    bak = {x: open(x, "rb").read() for x in (npz, js, spath)}
    def restore():
        for x, bb in bak.items():
            open(x, "wb").write(bb)
    def resave(A2, man_edit=None):
        np.savez(npz, **A2); m_ = json.load(open(js)); m_["npz_sha256"] = sha(npz)
        m_["arrays"] = {k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in A2.items()}
        if man_edit:
            man_edit(m_)
        json.dump(m_, open(js, "w"))
    A2 = dict(A); A2["F1|PING|bold|full|W1"] = A2["F1|PING|bold|full|W1"][:, :90]; resave(A2)
    check("rejects_finite_wrong_shape_with_consistent_hashes", refuses(lambda: load_archive(g, b, ic, dirs), "protocol expects")); restore()
    A2 = dict(A); pv = np.array(S["phases"]["PING"]["W1"]["phase_valid"], bool); vi = int(np.where(pv)[0][0]); vj = int(np.where(pv)[0][1])
    P_ = A2["phaseplv|PING|W1"].copy(); P_[vi, vj] = np.nan; A2["phaseplv|PING|W1"] = P_; resave(A2)
    check("rejects_nan_in_valid_phase_entry", refuses(lambda: load_archive(g, b, ic, dirs), "phase-invalid")); restore()
    A2 = dict(A); Sp = A2["speclog|PING|W1"].copy(); em = np.isnan(Sp[0]); Sp[0, int(np.where(~em)[0][0])] = np.nan; A2["speclog|PING|W1"] = Sp; resave(A2)
    check("rejects_nan_in_populated_spectral_bin", refuses(lambda: load_archive(g, b, ic, dirs), "empty-bin")); restore()
    A2 = dict(A); A2["freq1"] = A2["freq1"] + 1e-9; resave(A2)
    check("rejects_wrong_frequency_grid", refuses(lambda: load_archive(g, b, ic, dirs), "grid")); restore()
    A2 = dict(A); A2.pop("C05|PING|rate|-|W1"); resave(A2)
    check("rejects_missing_key", refuses(lambda: load_archive(g, b, ic, dirs), "schema")); restore()
    def resign_side(d_):
        json.dump(d_, open(spath, "w")); m_ = json.load(open(js)); m_["sidecar"]["sha256"] = sha(spath); json.dump(m_, open(js, "w"))
    resign_side(dict(side, status="failed"))
    check("rejects_incomplete_sidecar_even_if_rehashed", refuses(lambda: load_archive(g, b, ic, dirs), "status")); restore()
    resign_side(dict(side, initial=dict(x=(x0 + 1e-12).tolist())))
    check("rejects_changed_initial_state_even_if_rehashed", refuses(lambda: load_archive(g, b, ic, dirs), "initial or filter")); restore()
    with open(npz, "r+b") as fh:
        fh.seek(300); c_ = fh.read(1); fh.seek(300); fh.write(bytes([c_[0] ^ 1]))
    check("rejects_corrupted_archive", refuses(lambda: load_archive(g, b, ic, dirs), "hash")); restore()
    check("archive_overwrite_refused", refuses(lambda: write_archive(g, b, ic, A, S, side, dirs), "overwrite"))
    check("integrate_overwrite_refused", refuses(lambda: integrate(g, b, ic, pins(), dirs), "overwrite"))
    ret = retire_raw(g, b, ic, side, dirs)
    check("retire_after_validation", ret["status"] == "retired" and not any(os.path.exists(p_) for p_ in raw_paths(g, b, ic, dirs).values()))
    # 4. scheduler (fake jobs; no integration)
    import network82_pilot_launch as pwl
    meas_f = dict(integration_s=100.0, extraction_s=200.0, io_s=60.0, output_bytes_per_record=2.5e7)
    alloc = {"s": 0.0}
    def job_(j):
        alloc["s"] += raw_bytes(); time.sleep(0.3); alloc["s"] -= raw_bytes()
        return dict(cond="x", ic=j[2], status="ok", integration_s=1.0, extraction_s=1.0, archive_s=0.0, retire_s=0.0, peak_rss_GB=1.0)
    class Slow:
        def __init__(self): self.ex = ThreadPoolExecutor(2)
        def submit(self, fn, *a_):
            f = self.ex.submit(fn, *a_); time.sleep(0.1); return f
    tdirs = dict(out=os.path.join(root, "q"), archive=os.path.join(root, "q", "a"), scratch=os.path.join(root, "q", "s"))
    for d_ in tdirs.values():
        os.makedirs(d_, exist_ok=True)
    for name, cap, want in (("admits_two_under_scratch_cap", 6.0, 2), ("refuses_second_when_reservation_exceeds", 4.0, 1)):
        log = []; alloc["s"] = 0.0
        pl.run_queue([(10.0, 0.0, 402), (10.0, 0.0, 403)], job_, Slow(), dict(CAPS, scratch_GB=cap, summary_reserve_s=SUMMARY_RESERVE_S), tdirs, log,
                     forecast_job=forecast_job_factory(meas_f), allocated=lambda j: (0, raw_bytes() if alloc["s"] > 0 else 0), measure=lambda: (0, alloc["s"]))
        check(f"sched_{name}", sum(e_["event"] == "submitted" for e_ in log[:4]) == want)
    log = []
    q = pl.run_queue([(10.0, 0.0, 402)], job_, ThreadPoolExecutor(1), dict(CAPS, elapsed_hours=0.5, summary_reserve_s=SUMMARY_RESERVE_S), tdirs, log, forecast_job=forecast_job_factory(meas_f))
    check("sched_elapsed_admission_includes_summary_reserve", q["totals"]["submitted"] == 0)
    def job_fail(j):
        return dict(cond="x", ic=j[2], status="extraction_failed", integration_s=5.0, extraction_s=None, archive_s=None, retire_s=None, peak_rss_GB=1.0)
    log = []
    q = pl.run_queue([(10.0, 0.0, 402), (10.0, 0.0, 403), (10.0, 0.0, 404)], job_fail, ThreadPoolExecutor(1), dict(CAPS, workers=1, summary_reserve_s=SUMMARY_RESERVE_S), tdirs, log,
                     forecast_job=forecast_job_factory(meas_f))
    check("sched_stops_after_failure_with_partial_accounting", q["totals"]["submitted"] == 1 and len(q["not_submitted"]) == 2 and q["totals"]["compute_s"] == 5.0 and q["stop"]["reason"] == "extraction_failed")
    def job_exc(j):
        raise RuntimeError("boom")
    log = []
    q = pl.run_queue([(10.0, 0.0, 402), (10.0, 0.0, 403)], job_exc, ThreadPoolExecutor(1), dict(CAPS, workers=1, summary_reserve_s=SUMMARY_RESERVE_S), tdirs, log)
    check("sched_exception_accounted_and_stops", q["totals"]["unknown_cost_jobs"] == 1 and len(q["not_submitted"]) == 1)
    order = campaign_order()
    check("order_18_ascending_G_beta_IC", len(order) == 18 and order == sorted(order) and set(g_ for g_, _, _ in order) == set(GFACS_NEW))
    fake_side = sidecar_path(10.0, 0.0, 402, tdirs); os.makedirs(os.path.dirname(fake_side), exist_ok=True); open(fake_side, "w").write("{}")
    bad_, _ = preconditions(tdirs, preflight=PREFLIGHT1, require_clean=False, require_committed=False)
    check("launch_refuses_existing_output_and_failed_preflight", any("overwrite" in x for x in bad_) and any("preflight" in x for x in bad_), reasons=bad_)
    src = open(os.path.abspath(__file__)).read()
    check("spawn_import_guard", 'if __name__ == "__main__":' in src)
    # 5. summary logic: all-three-IC averaging, no eligible-subset nomination, ties, boundary
    zr = np.random.default_rng(5); e0 = np.tanh(z) + 0.01 * zr.standard_normal(3321)
    full = {ic: dict(edges=e0, eligible=True) for ic in ICS}
    part = dict(full); part[404] = dict(edges=e0, eligible=False)
    miss = dict(full); miss[403] = dict(edges=None, eligible=False)
    E_full, E_part, E_miss = ensemble(full, z), ensemble(part, z), ensemble(miss, z)
    zz = [target_transform(np.tanh(z) * s_)[0] for s_ in (0.4, 0.7, 1.0)]
    E3 = ensemble({ic: dict(edges=np.tanh(z) * s_, eligible=True) for ic, s_ in zip(ICS, (0.4, 0.7, 1.0))}, z)
    nom = nominate({(1.0, 0.0): E_full, (3.0, 0.0): E_full, (10.0, 0.0): E_part, (1.0, 0.8): E_miss, (3.0, 0.8): E_part})
    check("summary_logic", E_full["nominable"] and not E_part["nominable"] and E_miss["score"] is None and not E_miss["nominable"]
          and abs(E3["score"]["rmse"] - score(np.mean(zz, 0), z)["rmse"]) < 1e-15 and nom["b0"]["G_over_Gstar"] == 1.0 and nom["b0"]["at_boundary"] and nom["b0.8"] is None)
    # 6. forecast: integration from run 1 (measured at 100 G*), extraction/RSS/bytes from the synthetic production fixture
    p1 = json.load(open(PREFLIGHT1))
    integ = p1["forecast"]["per_record"]["integration_s"]
    meas = dict(integration_s=integ, extraction_s=fx["extraction_s"], io_s=120.0, output_bytes_per_record=int(fx["archive_file_bytes"] * 1.10 + 2e6),
                extraction_peak_rss_GB=fx["peak_rss_GB"], schema_payload_bytes_review=20421456, archive_payload_bytes_measured=fx["archive_payload_bytes"],
                integration_source="preflight run 1 (100 G*, 4-s records; 0.0719 s per simulated s)", io_note="archive write, reload, hashing and retirement allowance")
    res["forecast_inputs"] = meas
    pf_s = time.time() - T0
    res["used_processing_h"] = (p1["preflight_s"] + pf_s + 1800.0) / 3600       # both preflights plus a 30-min development/analysis allowance
    res["forecast"] = batch_forecast(meas, res["used_processing_h"])
    check("forecast_fits_caps", res["forecast"]["fits"], **{k: v for k, v in res["forecast"].items() if k != "measured"})
    check("payload_matches_review_schema", abs(fx["archive_payload_bytes"] - 20421456) <= 0.01 * 20421456, measured=fx["archive_payload_bytes"])
    res["preflight_s"] = time.time() - T0; res["peak_rss_GB_main"] = _rss(); res["pins"] = pins()
    res["overall"] = "pass" if all(v["pass_"] for v in res["checks"].values()) else "fail"
    shutil.rmtree(root, ignore_errors=True)
    json.dump(ck._clean(res), open(path, "w"), indent=1, allow_nan=False)
    print(json.dumps(dict(overall=res["overall"], failed=[k for k, v in res["checks"].items() if not v["pass_"]], forecast=res["forecast"]), indent=1, default=str))
    return res


def fc_from_archive_overnight(A, S, key=("bold", "full")):
    """Same as fc_from_archive for an overnight (four-channel) archive."""
    lab = f"PING|{key[0]}|{key[1]}|W1"
    flag = S["stats"]["W1"]["arms"]["PING"]["drive"][key[1]]["low_band_fraction"]
    st = au.stats_from_coeffs(A[f"F1|{lab}"], S["scale"], A[f"var|{lab}"], flag=flag)
    P = np.array(st["power"], float); low = np.array(st["low_band_fraction"], bool)
    F = np.array([[np.nan if x is None else x for x in row] for row in st["fc"]], float)
    e = F[np.triu_indices(82, 1)]
    nf_ = sum(1 for f in S.get("failures", []) if f.get("arm") == "PING")
    elig = dict(finite_fc=bool(np.all(np.isfinite(e))), positive_power=bool(np.all(P > 0)), no_low_band=bool(not low.any()),
                n_low_band=int(low.sum()), n_nonpositive_power=int((P <= 0).sum()), normalization_failures=nf_)
    elig["eligible"] = bool(elig["finite_fc"] and elig["positive_power"] and elig["no_low_band"] and nf_ == 0)
    return e, P, elig



# ------------------------------------------------------------------ preflight v3 (affected checks only)
PREFLIGHT2_SOURCE_COMMIT = "94bc0b9"
PREFLIGHT3 = os.path.join(NOTES, "preflight_calib_v3.json")
AFFINE_TOL = 1e-10          # Kaiti 12:02: affine-series regression only; FC and extraction tolerances unchanged
BOUND_FUNCTIONS = ("extract_w1", "_synthetic_worker", "_hann_band", "load_archive", "expected_shapes", "expected_keys", "open_raw", "write_archive",
                   "retire_raw", "record_job", "integrate", "run_ping", "rk4_ping_chunk", "fc_from_archive", "target_transform", "score", "ensemble", "nominate",
                   "forecast_job_factory", "preconditions", "launch")


def _function_sources(text):
    import ast
    tree = ast.parse(text); out = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in BOUND_FUNCTIONS:
            out[node.name] = hashlib.sha256(ast.get_source_segment(text, node).encode()).hexdigest()
    return out


def preflight3(path=PREFLIGHT3):
    """Reruns only the checks affected after preflight v2 run 2 (search/preflight_calib_v2.json, FAIL, kept): the affine
    BOLD-series regression with the accepted 1e-10 tolerance (denominator max|y1|, the small fluctuation; FC tolerance
    unchanged at 1e-12) and the repaired summary-logic fixture. The full-size extraction and every other v2 check are
    bound to their actual source: the committed file at 94bc0b9, under which run 2 executed, with per-function hashes
    compared to the current file. No neural integration."""
    import subprocess, hemodynamics as hd
    if os.path.exists(path):
        raise SystemExit("refusing to overwrite the preflight")
    T0 = time.time(); res = dict(checks={}, started=time.strftime("%Y-%m-%d %H:%M:%S %Z"), neural_simulated_seconds=0.0)
    def check(name, ok, **kw):
        res["checks"][name] = dict(pass_=bool(ok), **kw)
    v2 = json.load(open(PREFLIGHT2))
    old = subprocess.run(["git", "-C", HERE, "show", f"{PREFLIGHT2_SOURCE_COMMIT}:manuscript/code/ping/network82_calib.py"], capture_output=True, text=True, check=True).stdout
    cur = open(os.path.abspath(__file__)).read()
    fo, fn_ = _function_sources(old), _function_sources(cur)
    changed = sorted(k for k in set(fo) | set(fn_) if fo.get(k) != fn_.get(k))
    v2_pass = {k: v["pass_"] for k, v in v2["checks"].items()}
    retained = [k for k in v2_pass if k != "affine_normalization"]
    check("v2_evidence_bound_to_source", set(changed) <= {"launch", "preconditions"} and all(v2_pass[k] for k in retained),
          v2_record_sha256=sha(PREFLIGHT2), v2_source_commit=PREFLIGHT2_SOURCE_COMMIT, v2_source_sha256=hashlib.sha256(old.encode()).hexdigest(),
          v2_started=v2.get("started"), v2_status=v2.get("status"), v2_error=v2.get("error"), functions_changed_since=changed,
          retained_checks=retained, note="run 2 executed at 11:57:07 on the committed tree at 94bc0b9; v2 synthetic-extraction measurements reused")
    # affine series regression at production length (1100 s, 1 ms), same operator and normalization change as v2
    t = (np.arange(_steps(BURN + WIN, 1e-3)) + 1) * 1e-3; w1 = (t >= BURN - 1e-12) & (t < BURN + WIN - 1e-12)
    rng = np.random.default_rng(17); amps = 2e-3 * rng.standard_normal(4); phs = rng.uniform(0, 2 * np.pi, 4)
    X = 300.0 * (1 + sum(a0 * np.sin(2 * np.pi * f * t + p0) for a0, f, p0 in zip(amps, SYN_FREQS, phs)))
    mu = X[w1].mean(); mu2 = 1.1 * mu; a_ = mu / mu2
    y1 = hd.linear_exact(X / mu - 1, 1e-3); y2 = hd.linear_exact(X / mu2 - 1, 1e-3); ys = hd.linear_exact(np.ones_like(X), 1e-3)
    resid = float(np.max(np.abs(y2 - (a_ * y1 + (a_ - 1) * ys))))
    F1 = _hann_band(y1[w1], 1e-3)[0]; F2 = _hann_band(y2[w1], 1e-3)[0]
    other = _hann_band(hd.linear_exact(X * (1 + 1e-3 * np.cos(2 * np.pi * 0.05 * t)) / mu - 1, 1e-3)[w1], 1e-3)[0]
    def fc2(Fa, Fb):
        M_ = np.array([Fa, Fb]); C = np.real(M_ @ M_.conj().T); return C[0, 1] / np.sqrt(C[0, 0] * C[1, 1])
    fcd = abs(fc2(F1, other) - fc2(F2, other))
    check("affine_normalization", resid / np.max(np.abs(y1)) <= AFFINE_TOL and fcd <= 1e-12, residual_abs=resid, rel_to_y1=resid / float(np.max(np.abs(y1))),
          rel_to_step_term=resid / float(np.max(np.abs((a_ - 1) * ys))), fc_abs=fcd, tolerance_series=AFFINE_TOL, tolerance_fc=1e-12,
          v2_values=v2["checks"]["affine_normalization"], rationale="series residual is rounding of the O(1) step response; the denominator max|y1| is the small fluctuation")
    # summary logic (repaired fixture inside [-1, 1])
    z = load_target(); zr = np.random.default_rng(5); e0 = np.clip(np.tanh(z) + 0.01 * zr.standard_normal(3321), -1, 1)
    full = {ic: dict(edges=e0, eligible=True) for ic in ICS}
    part = dict(full); part[404] = dict(edges=e0, eligible=False)
    miss = dict(full); miss[403] = dict(edges=None, eligible=False)
    E_full, E_part, E_miss = ensemble(full, z), ensemble(part, z), ensemble(miss, z)
    sc_ = (0.4, 0.7, 1.0); zz = [target_transform(np.tanh(z) * s_)[0] for s_ in sc_]
    E3 = ensemble({ic: dict(edges=np.tanh(z) * s_, eligible=True) for ic, s_ in zip(ICS, sc_)}, z)
    nom = nominate({(1.0, 0.0): E_full, (3.0, 0.0): E_full, (10.0, 0.0): E_part, (1.0, 0.8): E_miss, (3.0, 0.8): E_part})
    tie = nominate({(1.0, 0.0): E_full, (3.0, 0.0): E_full, (10.0, 0.0): E_full})
    check("summary_logic", E_full["nominable"] and not E_part["nominable"] and E_miss["score"] is None and not E_miss["nominable"]
          and abs(E3["score"]["rmse"] - score(np.mean(zz, 0), z)["rmse"]) < 1e-15 and nom["b0"]["G_over_Gstar"] == 1.0 and nom["b0"]["at_boundary"]
          and nom["b0.8"] is None and tie["b0"]["G_over_Gstar"] == 1.0 and float(np.max(np.abs(e0))) <= 1.0, fixture_scales=sc_, max_abs_fixture=float(np.max(np.abs(np.tanh(z)))))
    # forecast from measured costs (v1 integration at 100 G*, v2 full-size extraction, schema bytes)
    p1 = json.load(open(PREFLIGHT1)); sx = v2["checks"]["synthetic_production_extraction"]
    meas = dict(integration_s=p1["forecast"]["per_record"]["integration_s"], extraction_s=sx["extraction_s"], io_s=120.0,
                output_bytes_per_record=int(sx["archive_file_bytes"] * 1.10 + 2e6), extraction_peak_rss_GB=sx["peak_rss_GB"],
                archive_payload_bytes_measured=sx["archive_payload_bytes"], schema_payload_bytes_review=20421456,
                integration_source="preflight run 1 (100 G*, 4-s records)", extraction_source="preflight v2 run 2 synthetic production fixture (94bc0b9)")
    res["forecast_inputs"] = meas
    res["used_processing_h"] = (p1["preflight_s"] + 2 * 95.0 + (time.time() - T0) + 1800.0) / 3600     # v1, two v2 runs (~95 s each), v3, 30-min allowance
    res["forecast"] = batch_forecast(meas, res["used_processing_h"])
    check("forecast_fits_caps", res["forecast"]["fits"] and sx["peak_rss_GB"] <= CAPS["rss_GB"], **{k: v for k, v in res["forecast"].items() if k != "measured"})
    res["preflight_s"] = time.time() - T0; res["pins"] = pins()
    res["overall"] = "pass" if all(v["pass_"] for v in res["checks"].values()) else "fail"
    json.dump(ck._clean(res), open(path, "w"), indent=1, allow_nan=False)
    print(json.dumps(dict(overall=res["overall"], failed=[k for k, v in res["checks"].items() if not v["pass_"]], forecast=res["forecast"]), indent=1, default=str))
    return res


if __name__ == "__main__":     # spawned pool workers re-import this module; only the parent acts
    args = sys.argv[1:]
    if args == ["preflight2"]:
        preflight2()
    elif args == ["preflight3"]:
        preflight3()
    elif len(args) == 2 and args[0] == "launch" and args[1].strip():
        print(launch(args[1]))
    elif len(args) == 2 and args[0] == "dry-run":
        print(json.dumps(launch(args[1], dry_run=True)["launch"]["forecast"], indent=1, default=str))
    elif args == ["summarize"]:
        o = summarize(); print(json.dumps(dict(nomination=o["nomination"]), indent=1))
    else:
        raise SystemExit(__doc__)
