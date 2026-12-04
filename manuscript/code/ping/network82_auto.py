"""Noise-free NMM1 PING versus its derived cubic SL on the 82-region connectome above Hopf
(specification notes/2026-10-15_kaiti_autonomous82/protocol.md, 474f62a).

Per region i (physical seconds, NMM1 native states, t_s = 1):
  PING  dx_i/dt = F(x_i; p) + b G sum_j W_ij [r(x_j) - m],                   r = sigma(v_P2)
  SL    dz_i/dt = lam z_i + c1 |z_i|^2 z_i + (p_L^H b) G sum_j W_ij [r_SL,j - m],  r_SL = r0 + 2 Re(g1 z)
Deterministic Heun with the coupling recomputed at both stages; no noise. The first-order SL rate is the
transmitted signal and the primary BOLD rate (a0 = r0 and d.q = g1 exactly for NMM1; checked in setup()).
The coupling sums run over the nonzeros of W in ascending column order (CSR).

Stored per run: the two rates after the 5-Hz anti-alias filter (coarse every 1 ms, fine every 0.5 ms) and the
raw modal coordinates p^H (x - x0) and z every 1 ms, at sample times t_k = k * store for k = 1, 2, ...; windows
[100, 1100) and [1100, 2100) s are half-open. Window sender sums, raw retained rate extrema and negative counts
and the final state are streaming accumulators. Arrays are written through memory maps in bounded chunks;
analysis streams per arm and node.

    ../.venv/bin/python network82_auto.py timing      # four bounded one-second timings (released)
    ../.venv/bin/python network82_auto.py run         # production (NOT released)
"""
import argparse, json, os, platform, resource, subprocess, time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import numba, scipy
from numba import njit
import nodes, noise_compare as nc, noise_ensemble as ne, network_fields as nfd, network_compare as nk
import network_checkpoint as ck, network82 as n82, network_full as nfu, hemodynamics as hd, synaptic_drive as sd
import sampler_nb as sn
from noise_refine import acf, sha, SOURCES

NAME, CONDITION, MODEL = "NMM1", "osc_nonoise", 1
HERE = n82.HERE
NOTES = os.path.join(HERE, "..", "..", "..", "notes")
PROTOCOL = os.path.join(NOTES, "2026-10-15_kaiti_autonomous82", "protocol.md")
OUT = os.path.join(NOTES, "2026-10-15_klaus_autonomous82")
RUNS = os.path.join(OUT, "runs")
CACHE = os.path.join(ne.CACHE, "auto82")
PAR = 354.86482439316916
M_POOLED = 0.49779648762702605
GS = {"Gstar": nk.G_NONZERO[NAME], "G3star": 3 * nk.G_NONZERO[NAME]}
ICS = (401, 402)
LEVELS = {"coarse": dict(dt_s=1e-5, store_r=1e-3), "fine": dict(dt_s=5e-6, store_r=5e-4)}
STORE_Z = 1e-3
BURN, WIN = 100.0, 1000.0
BAND, BAND2 = (0.01, 0.1), (0.001, 0.01)                 # primary closed; secondary 0.001 <= f < 0.01
ORDER = (("Gstar", 401), ("G3star", 401), ("Gstar", 402), ("G3star", 402))
ARMS = ("PING", "SL")
CAPS = dict(workers=2, storage_GB=120.0, integration_hours=24.0, elapsed_hours=16.0)
TIME_META = dict(origin="t_k = k * store_s, k = 1, 2, ...: first sample one storage interval after t = 0",
                 windows="half-open [burn, burn + win) and [burn + win, burn + 2 win); normalization over [burn, burn + 2 win)",
                 decimation="fine 0.5-ms rate samples with odd index (t = 1, 2, ... ms) form the 1-ms grid exactly")


# ------------------------------------------------------------------ setup ---------------------
def csr(W):
    """Row-wise nonzeros of W in ascending column order."""
    rp = [0]; ci = []; wv = []
    for i in range(W.shape[0]):
        js = np.nonzero(W[i])[0]
        ci += js.tolist(); wv += W[i, js].tolist(); rp.append(len(ci))
    return np.array(rp, np.int64), np.array(ci, np.int64), np.array(wv, float)


def setup(G, W=None):
    """Reduced setup, network and CSR at the frozen point; checks the protocol constants exactly."""
    R = nk.reduced_setup(NAME, CONDITION)
    cal = json.load(open(os.path.join(ck.OUT, "checkpoint.json")))["calibration"][f"{NAME}/{CONDITION}"]
    bad = []
    if float(R["pt"]["par"]) != PAR:
        bad.append(f"par {R['pt']['par']!r}")
    if cal["m_pooled"] != M_POOLED or cal["sigma_native"] != 0.0:
        bad.append("noise-free calibration mean")
    if R["a0"] != R["r0"] or R["dq"] != R["g1"]:
        bad.append("transmitted first-order source differs from the first-order rate")
    if not R["lam"].real > 0:
        bad.append("operating point not above Hopf")
    if bad:
        raise ValueError("setup rejected: " + "; ".join(bad))
    prov = None
    if W is None:
        W, labels, prov = n82.load_sc82()
    net = nfd.make_network(NAME, W, G, np.full(W.shape[0], M_POOLED), PAR)
    return R, net, csr(net["W"]), prov


def identity(gtag, ic, level, burn=BURN, win=WIN):
    lv = LEVELS[level]
    return dict(model=NAME, condition=CONDITION, coupling=gtag, G=GS[gtag], par=PAR, m=M_POOLED, sigma_native=0.0,
                ic=ic, level=level, dt_s=lv["dt_s"], store_rate_s=lv["store_r"], store_modal_s=STORE_Z, burn_s=burn,
                window_s=win, retained_s=2 * win, arms=list(ARMS), sc_sha256=n82.SC_SHA256, labels_sha256=n82.LABELS_SHA256,
                protocol_sha256=sha(PROTOCOL), time_axis=TIME_META)


def sources():
    files = SOURCES + ("network_fields.py", "network_compare.py", "network_checkpoint.py", "network_full.py", "network82.py",
                       "noise_ensemble.py", "hemodynamics.py", "synaptic_drive.py", "network82_auto.py")
    return {f: sha(os.path.join(HERE, f)) for f in files}


# ------------------------------------------------------------------ kernel --------------------
@njit(cache=True)
def _ping_drift(X, par, ts, rp, ci, wv, G, m, port, gain, out, f, a):
    N, n = X.shape
    for j in range(N):
        a[j] = nk._sender(1, X[j])
    for i in range(N):
        sn.rhs1(X[i], par, f)
        v = 0.0
        for q in range(rp[i], rp[i + 1]):
            j = ci[q]
            v += wv[q] * (a[j] - m[j])
        for k in range(n):
            out[i, k] = f[k] / ts
        out[i, port] += gain * G * v / ts


@njit(cache=True)
def _sl_drift(Z, lam, c1, pb, a0, dq, rp, ci, wv, G, m, outz, src):
    N = Z.size
    for j in range(N):
        src[j] = a0 + 2.0 * (dq * Z[j]).real - m[j]
    for i in range(N):
        v = 0.0
        for q in range(rp[i], rp[i + 1]):
            v += wv[q] * src[ci[q]]
        v *= G
        zz = Z[i]
        outz[i] = lam * zz + c1 * (zz.real * zz.real + zz.imag * zz.imag) * zz + pb * v


@njit(cache=True)
def auto82_chunk(X, Z, par, ts, dt, nsteps, k0, rp, ci, wv, G, m, port, gain, lam, c1, pb, a0, dq, r0, g1,
                 x0, pr, pim, coef, fst, er, ez, out_r, out_zp, out_zc, kb, kw, ke, wsum, rmin, rmax, nneg, rhi, nhigh):
    """Advance PING and the critical SL by nsteps from global step k0. Rates (PING, SL) pass the anti-alias filter
    after every step; a rate sample is written when (step + 1) % er == 0, a modal sample when (step + 1) % ez == 0,
    into out_* from index 0. Over retained steps [kb, ke) accumulate per-window sender sums (window 0: [kb, kw),
    window 1: [kw, ke)), raw rate extrema, and counts below zero and above rhi. Step k ends at t = (k + 1) dt, so a
    window of step indices [ka, kz) samples the states at t in (ka dt, kz dt]: right-endpoint quadrature. Returns (status, n_rate, n_modal): status 0 ok,
    1 non-finite state."""
    N, n = X.shape
    f = np.empty(n); a = np.empty(N); src = np.empty(N)
    F0 = np.empty((N, n)); F1 = np.empty((N, n)); XP = np.empty((N, n))
    z0 = np.empty(N, np.complex128); z1 = np.empty(N, np.complex128); ZP = np.empty(N, np.complex128)
    comp = np.empty(2); last = np.empty((2, N))
    nr = 0; nz = 0
    for jstep in range(nsteps):
        step = k0 + jstep
        _ping_drift(X, par, ts, rp, ci, wv, G, m, port, gain, F0, f, a)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + F0[i, k] * dt
        _ping_drift(XP, par, ts, rp, ci, wv, G, m, port, gain, F1, f, a)
        for i in range(N):
            for k in range(n):
                X[i, k] = X[i, k] + 0.5 * (F0[i, k] + F1[i, k]) * dt
                if not np.isfinite(X[i, k]):
                    return 1, nr, nz
        _sl_drift(Z, lam, c1, pb, a0, dq, rp, ci, wv, G, m, z0, src)
        for i in range(N):
            ZP[i] = Z[i] + z0[i] * dt
        _sl_drift(ZP, lam, c1, pb, a0, dq, rp, ci, wv, G, m, z1, src)
        for i in range(N):
            Z[i] = Z[i] + 0.5 * (z0[i] + z1[i]) * dt
            if not (np.isfinite(Z[i].real) and np.isfinite(Z[i].imag)):
                return 1, nr, nz
        retained = step >= kb and step < ke
        w = 0 if step < kw else 1
        for i in range(N):
            comp[0] = nk._rate(1, X[i])
            comp[1] = r0 + 2.0 * (g1 * Z[i]).real
            for c in range(2):
                last[c, i] = nk._biquad(coef, fst[c, i], comp[c])
            if retained:
                for c in range(2):
                    if comp[c] < rmin[c, i]:
                        rmin[c, i] = comp[c]
                    if comp[c] > rmax[c, i]:
                        rmax[c, i] = comp[c]
                    if comp[c] < 0.0:
                        nneg[c, i] += 1
                    if comp[c] > rhi:
                        nhigh[c, i] += 1
                wsum[w, 0, i] += nk._sender(1, X[i])
                wsum[w, 1, i] += a0 + 2.0 * (dq * Z[i]).real
        if (step + 1) % er == 0:
            for i in range(N):
                out_r[0, i, nr] = last[0, i]
                out_r[1, i, nr] = last[1, i]
            nr += 1
        if (step + 1) % ez == 0:
            for i in range(N):
                zr = 0.0; zi = 0.0
                for k in range(n):
                    dd = X[i, k] - x0[k]
                    zr += pr[k] * dd; zi -= pim[k] * dd
                out_zp[i, nz] = zr + 1j * zi
                out_zc[i, nz] = Z[i]
            nz += 1
    return 0, nr, nz


def _steps(x, dt_s):
    k = x / dt_s
    if not np.isfinite(k) or abs(k - round(k)) > 1e-6:
        raise ValueError(f"{x} s is not a whole number of steps")
    return int(round(k))


def run_auto(R, net, rcsr, dt_s, burn_s, win_s, init, store_r, store_z=STORE_Z, sink=None, chunk=200_000):
    """Integrate both arms from init (x, z). sink(kind, start, block) receives stored blocks: kind 'r' gives
    (2, N, m) rate samples, 'zp' and 'zc' give (N, m) modal samples, start being the sample index. Without a sink
    the arrays are returned in memory. Returns accumulators and the final state."""
    N, n = net["N"], R["n"]
    if R["name"] != NAME or net["name"] != NAME:
        raise ValueError("NMM1 only")
    if np.ptp(net["par"]) != 0 or net["par"][0] != R["pt"]["par"]:
        raise ValueError("homogeneous network at the setup's parameter required")
    if isinstance(chunk, (bool, np.bool_)) or not isinstance(chunk, (int, np.integer)) or chunk < 1:
        raise ValueError("chunk must be a positive integer")
    for nm, v in (("dt_s", dt_s), ("burn_s", burn_s), ("win_s", win_s), ("store_r", store_r), ("store_z", store_z)):
        if not (np.isfinite(v) and v > 0):
            raise ValueError(f"{nm} must be finite and positive")
    nburn, nwin, er, ez = (_steps(x, dt_s) for x in (burn_s, win_s, store_r, store_z))
    nsteps = nburn + 2 * nwin
    if nburn % er or nwin % er or nburn % ez or nwin % ez:
        raise ValueError("burn-in and windows must be whole storage intervals")
    X = np.array(init["x"], float).reshape(N, n).copy(); Z = np.array(init["z"], complex).reshape(N).copy()
    if not (np.all(np.isfinite(X)) and np.all(np.isfinite(Z))):
        raise ValueError("initial state must be finite")
    rp, ci, wv = rcsr
    m = np.array(net["m"], float)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt_s)
    init_rate = nfd.rate_observation(net, X)
    fst = np.zeros((2, N, 2))
    for i in range(N):
        fst[0, i] = nc.filter_init(coef, init_rate[i]); fst[1, i] = nc.filter_init(coef, R["r0"])
    nr_tot, nz_tot = nsteps // er, nsteps // ez
    mem = None
    if sink is None:
        mem = dict(r=np.empty((2, N, nr_tot)), zp=np.empty((N, nz_tot), complex), zc=np.empty((N, nz_tot), complex))
        def sink(kind, start, block):
            mem[kind][..., start:start + block.shape[-1]] = block
    cmax = max(chunk // er, 1) * er
    cmax = (cmax // ez) * ez if cmax >= ez else ez
    br_ = np.empty((2, N, cmax // er)); bzp = np.empty((N, cmax // ez), complex); bzc = np.empty((N, cmax // ez), complex)
    wsum = np.zeros((2, 2, N)); rmin = np.full((2, N), np.inf); rmax = np.full((2, N), -np.inf); nneg = np.zeros((2, N), np.int64)
    nhigh = np.zeros((2, N), np.int64)
    k = 0; ir = 0; iz = 0
    while k < nsteps:
        mm = min(cmax, nsteps - k)
        st, nr, nz = auto82_chunk(X, Z, float(net["par"][0]), R["ts"], dt_s, mm, k, rp, ci, wv, net["G"], m,
                                  nfd.SPEC[NAME]["port"], nfd.SPEC[NAME]["port_gain"], R["lam"], R["c1"], R["pb"], R["a0"],
                                  R["dq"], R["r0"], R["g1"], R["x0"], np.ascontiguousarray(R["p"].real),
                                  np.ascontiguousarray(R["p"].imag), coef, fst, er, ez, br_, bzp, bzc, nburn, nburn + nwin,
                                  nsteps, wsum, rmin, rmax, nneg, float(sn._RMAX), nhigh)
        if st:
            raise FloatingPointError(f"guard failed ({st}) in chunk at step {k}")
        sink("r", ir, br_[:, :, :nr]); sink("zp", iz, bzp[:, :nz]); sink("zc", iz, bzc[:, :nz])
        ir += nr; iz += nz; k += mm
    if ir != nr_tot or iz != nz_tot:
        raise RuntimeError(f"stored {ir}/{iz}, expected {nr_tot}/{nz_tot}")
    return dict(mem=mem, n_rate=ir, n_modal=iz, window_sender_means=(wsum / nwin), raw_rate_min=rmin, raw_rate_max=rmax,
                raw_negative_count=nneg, raw_above_max_count=nhigh, rate_max_bound=float(sn._RMAX), n_window_steps=nwin, filter_coef=coef, filter_init=dict(PING=init_rate.tolist(), SL=R["r0"]),
                final=dict(x=X.copy(), z=Z.copy()))


# ------------------------------------------------------------------ cached runs ---------------
def tag(gtag, ic, level):
    return f"auto82_{NAME}_{gtag}_ic{ic}_{level}"


def paths(gtag, ic, level):
    tg = tag(gtag, ic, level)
    return {k: os.path.join(CACHE, f"{tg}_{k}.npy") for k in ("r", "zp", "zc")}, os.path.join(RUNS, tg + ".json")


def input_hashes():
    return dict(protocol=sha(PROTOCOL), calibration_checkpoint=sha(os.path.join(ck.OUT, "checkpoint.json")),
                sc=sha(os.path.join(n82.DATA, "strucMatrix_with_sctx.csv")), labels=sha(os.path.join(n82.DATA, "strucLabels_with_sctx.csv")))


def pins():
    return dict(sources=sources(), inputs=input_hashes())


def check_pins(launch):
    now = pins()
    bad = [k for g in ("sources", "inputs") for k in sorted(set(now[g]) | set(launch[g])) if now[g].get(k) != launch[g].get(k)]
    if bad:
        raise RuntimeError(f"pinned sources or inputs changed since launch: {bad}")


def _c(z):
    return [float(np.real(z)), float(np.imag(z))]


def setup_record(R, init, dt_s):
    """Exact reduced-setup constants, initial states and filter of a run; compared on reload."""
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt_s)
    return dict(lam=_c(R["lam"]), c1=_c(R["c1"]), pb=_c(R["pb"]), a0=R["a0"], dq=_c(R["dq"]), r0=R["r0"], g1=_c(R["g1"]),
                x0=np.asarray(R["x0"]).tolist(), p=[_c(v) for v in R["p"]], q=[_c(v) for v in R["q"]], ts=R["ts"],
                filter_coefficients=coef.tolist(), initial_x=np.asarray(init["x"]).tolist(), initial_z=[_c(v) for v in init["z"]],
                filter_initialization=dict(PING="rate of the initial PING state per region", SL=R["r0"]))


def expected_arrays(level, burn=BURN, win=WIN, N=82):
    T = burn + 2 * win
    return dict(r=([2, N, _steps(T, LEVELS[level]["store_r"])], "float64"), zp=([N, _steps(T, STORE_Z)], "complex128"),
                zc=([N, _steps(T, STORE_Z)], "complex128"))


def integrate(gtag, ic, level, launch, burn=BURN, win=WIN):
    """One integration into memory-mapped .npy files; sidecar (identity, hashes, accumulators, final state) written
    before any analysis. Refuses to overwrite."""
    os.makedirs(CACHE, exist_ok=True); os.makedirs(RUNS, exist_ok=True)
    arr, side = paths(gtag, ic, level)
    if any(os.path.exists(p) for p in list(arr.values()) + [side]):
        raise RuntimeError(f"refusing to overwrite {tag(gtag, ic, level)}")
    check_pins(launch)
    ident = identity(gtag, ic, level, burn, win)
    R, net, rcsr, prov = setup(ident["G"])
    init = nk.initial_conditions(R, net, ic)
    N = net["N"]; T = burn + 2 * win
    nr, nz = _steps(T, ident["store_rate_s"]), _steps(T, STORE_Z)
    t0 = time.time()
    try:
        mm = dict(r=np.lib.format.open_memmap(arr["r"], "w+", np.float64, (2, N, nr)),
                  zp=np.lib.format.open_memmap(arr["zp"], "w+", np.complex128, (N, nz)),
                  zc=np.lib.format.open_memmap(arr["zc"], "w+", np.complex128, (N, nz)))
        def sink(kind, start, block):
            mm[kind][..., start:start + block.shape[-1]] = block
        o = run_auto(R, net, rcsr, ident["dt_s"], burn, win, init, ident["store_rate_s"], STORE_Z, sink)
        for v in mm.values():
            v.flush()
        del mm
    except Exception as e:
        fail = dict(tag=tag(gtag, ic, level), status="failed", error=repr(e), identity=ident, launch=launch, elapsed_s=time.time() - t0,
                    allocated_bytes=sum(os.path.getsize(p) for p in arr.values() if os.path.exists(p)),
                    note="partial arrays are not valid data; no automatic restart")
        json.dump(ck._clean(fail), open(side, "w"), indent=1, allow_nan=False)
        raise
    wall = time.time() - t0
    caches = {k: dict(path=os.path.relpath(p, HERE), sha256=sha(p), bytes=os.path.getsize(p)) for k, p in arr.items()}
    meta = dict(tag=tag(gtag, ic, level), status="complete", identity=ident, launch=launch, structure=prov, wall_s=wall, caches=caches,
                setup_record=setup_record(R, init, ident["dt_s"]),
                shapes=dict(r=[2, N, nr], zp=[N, nz], zc=[N, nz]), layout="r[arm (PING, SL), node, sample]",
                initial=dict(x=np.asarray(init["x"]).tolist(), z=[[c.real, c.imag] for c in init["z"]], phases=init["phases"],
                             radii_over_R=init["radii_over_R"], R_cycle=init["R_cycle"]),
                window_sender_means=dict(PING=o["window_sender_means"][:, 0].tolist(), SL=o["window_sender_means"][:, 1].tolist()),
                sender_mean_convention="per window [a, b): mean over the states at the right endpoints of its steps, t = (k + 1) dt for "
                                       "k dt in [a, b), i.e. right-endpoint quadrature sampling t in (a, b]; raw extrema and range "
                                       "counts use the same states",
                raw_rate_min=o["raw_rate_min"].tolist(), raw_rate_max=o["raw_rate_max"].tolist(),
                raw_negative_count=o["raw_negative_count"].tolist(), raw_above_max_count=o["raw_above_max_count"].tolist(),
                rate_max_bound=o["rate_max_bound"], n_window_steps=o["n_window_steps"],
                filter_coefficients=o["filter_coef"].tolist(), filter_initialization=o["filter_init"],
                final_state=dict(x=o["final"]["x"].tolist(), z=[[c.real, c.imag] for c in o["final"]["z"]]),
                peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    json.dump(ck._clean(meta), open(side, "w"), indent=1, allow_nan=False)
    return meta


def _same(a, b):
    return json.dumps(ck._clean(a), sort_keys=True) == json.dumps(ck._clean(b), sort_keys=True)


def load_validated(gtag, ic, level, burn=BURN, win=WIN, block=1_000_000):
    """Reload a completed run: status, identity, exact setup record against a fresh setup, expected shapes and dtypes
    from N, duration and cadence, path, size and hash, and a chunked finiteness scan of every array."""
    arr, side = paths(gtag, ic, level)
    meta = json.load(open(side))
    if meta.get("status") != "complete":
        raise RuntimeError(f"{meta['tag']}: run status {meta.get('status')!r}")
    ident = identity(gtag, ic, level, burn, win)
    if not _same(meta["identity"], ident):
        raise RuntimeError(f"{meta['tag']}: identity differs from the specified setting")
    R, net, _, _ = setup(ident["G"])
    if not _same(meta["setup_record"], setup_record(R, nk.initial_conditions(R, net, ic), ident["dt_s"])):
        raise RuntimeError(f"{meta['tag']}: setup record or initial state differs from the intended setup")
    out = {}
    for k, (shape, dtype) in expected_arrays(level, burn, win, net["N"]).items():
        p = arr[k]; c = meta["caches"][k]
        if meta["shapes"][k] != shape:
            raise RuntimeError(f"{meta['tag']}: recorded {k} shape {meta['shapes'][k]}, expected {shape}")
        if os.path.relpath(p, HERE) != c["path"] or os.path.getsize(p) != c["bytes"] or sha(p) != c["sha256"]:
            raise RuntimeError(f"{meta['tag']}: {k} path, size or hash mismatch")
        a = np.load(p, mmap_mode="r")
        if list(a.shape) != shape or str(a.dtype) != dtype:
            raise RuntimeError(f"{meta['tag']}: {k} array {a.shape} {a.dtype}, expected {shape} {dtype}")
        for s0 in range(0, a.shape[-1], block):
            if not np.all(np.isfinite(a[..., s0:s0 + block])):
                raise RuntimeError(f"{meta['tag']}: {k} not finite near sample {s0}")
        out[k] = a
    return out, meta


# ------------------------------------------------------------------ streamed analysis ---------
def grid(T, store, burn, win):
    t = (np.arange(T) + 1) * store
    w = {"W1": (t >= burn - 1e-12) & (t < burn + win - 1e-12), "W2": (t >= burn + win - 1e-12) & (t < burn + 2 * win - 1e-12)}
    return t, w, (t >= burn - 1e-12) & (t < burn + 2 * win - 1e-12)


def spec(y, dt):
    """Hann rfft of the mean-subtracted series with the band selections and the ne.band_cov normalization."""
    n = y.size; w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    Y = np.fft.rfft((y - y.mean()) * w); f = np.fft.rfftfreq(n, dt)
    tol = 1e-6 * (f[1] - f[0])
    s1 = nc.band_bins(f, BAND); s2 = (f >= BAND2[0] - tol) & (f < BAND2[1] - tol)
    scale = 2 * dt / np.sum(w ** 2) * (f[1] - f[0])
    return Y[s1], float(scale * np.sum(np.abs(Y[s2]) ** 2)), scale, float(np.var(y))


def stats_from_coeffs(F, scale, tot, flag=None):
    """Band covariance, power, FC and low-band flag from per-node Hann coefficients (as ck.band_stats)."""
    C = np.real(F @ F.conj().T) * scale
    pw = np.diag(C)
    low = ((pw < ck.LOW_FRACTION * tot) | (pw <= 0)) if flag is None else (np.array(flag, bool) | (pw <= 0))
    N = len(pw)
    fc = [[float(C[i, j] / np.sqrt(pw[i] * pw[j])) if (pw[i] > 0 and pw[j] > 0) else None for j in range(N)] for i in range(N)]
    return dict(cov=C.tolist(), power=pw.tolist(), low_band_fraction=[bool(x) for x in low], fc=fc)


def modal_window(Zr, every_s=STORE_Z):
    """ck.modal_stats with the phase-locking matrix as one product of unit phasors."""
    P = np.abs(Zr) ** 2
    maxlag = min(int(round(25.0 / every_s)), Zr.shape[1] // 2)
    ph = np.unwrap(np.angle(Zr), axis=1)
    freq = (ph[:, -1] - ph[:, 0]) / (2 * np.pi * (Zr.shape[1] - 1) * every_s)
    E = np.exp(1j * ph)
    plv = np.abs(E @ E.conj().T) / Zr.shape[1]
    Pc = P - P[:, :1]
    return dict(mean=P.mean(1).tolist(), var=P.var(1).tolist(), var_centered_first=Pc.var(1).tolist(), freq_hz=freq.tolist(),
                plv=plv.tolist(), min_radius=np.abs(Zr).min(1).tolist(), mean_radius=np.abs(Zr).mean(1).tolist(),
                _acf=[acf(p, maxlag) for p in P])


def occupation(Z, V, store, block_s=100.0):
    """Fraction of sum_k |c_k|^2 in each SC eigenvector (columns of V, ascending eigenvalue), per block of block_s."""
    L = _steps(block_s, store); nb = Z.shape[1] // L; out = []
    for b in range(nb):
        c = V.T @ np.asarray(Z[:, b * L:(b + 1) * L])
        e = np.mean(np.abs(c) ** 2, axis=1)
        out.append((e / e.sum()).tolist())
    return dict(block_s=block_s, blocks=nb, fractions=out)


def _obs(r, lr_i, M, tonic, comp_i, ts, norm, store, mu=None):
    """Rate and both drive variants with BOLD for one node; mu fixes the normalization means (else computed)."""
    Xf = (M * r + tonic + comp_i + lr_i) / ts
    Xl = Xf - lr_i / ts
    out = {("rate", "-"): r / ts}; means = {}
    for v, Xv in (("full", Xf), ("local", Xl)):
        m_ = float(Xv[norm].mean()) if mu is None else mu[v]
        means[v] = m_
        if not (np.isfinite(m_) and m_ > 0):
            continue
        u = Xv / m_
        out[("drive", v)] = u
        out[("bold", v)] = hd.linear_exact(u - 1, store)
    return out, means


def lr_blocks(W, G, r, block=200_000):
    """G W r computed in time blocks (r may be a memory map)."""
    out = np.empty(r.shape)
    for s in range(0, r.shape[1], block):
        out[:, s:s + block] = G * (W @ np.asarray(r[:, s:s + block]))
    return out


def analyze_arrays(R, net, rc, rh, zc_mod, zf_mod, fine_meta, burn=BURN, win=WIN, inj=True):
    """Streamed analysis of one (G, IC) pair. rc: coarse rates (2, N, T1) at 1 ms; rh: fine rates (2, N, T05) at 0.5 ms;
    zc_mod / zf_mod: dicts PING/SL -> (N, T1) modal coordinates of the coarse / fine run at 1 ms. fine_meta carries
    dt_s, filter_initialization and window_sender_means of the fine run. Arrays may be memory maps."""
    W, G, m, N, ts = net["W"], net["G"], np.array(net["m"]), net["N"], R["ts"]
    M, _, _ = sd.drive_constants(dict(R["pt"], par=float(R["pt"]["par"])))
    tonic = float(nfd.tonic(net)[0]); comp = -G * (W @ m)
    T1, T05 = rc.shape[2], rh.shape[2]
    t1, W1, norm1 = grid(T1, 1e-3, burn, win); t05, W05, norm05 = grid(T05, 5e-4, burn, win)
    if not np.array_equal(t05[1::2], t1):
        raise RuntimeError("fine grid does not decimate onto the 1-ms grid")
    dt_f = fine_meta["dt_s"]
    R_iso = float(np.sqrt(R["lam"].real / -R["c1"].real))
    s1 = np.sin(2 * np.pi * 0.05 * t1); sb = hd.linear_exact(s1, 1e-3)
    incoming = [[i] + [j for j in range(N) if W[i, j] != 0 and G > 0] for i in range(N)]
    coeffs = {g: {} for g in ("c", "d")}; tot = {g: {} for g in ("c", "d")}; sec = {}; budget = {}; templ = {}
    norm_means = {}; failures = []; scale = None
    for ai, a in enumerate(ARMS):
        r_c = np.array(rc[ai]); r_d = np.array(rh[ai][:, 1::2])
        lr = {"c": lr_blocks(W, G, r_c), "d": lr_blocks(W, G, r_d), "h": lr_blocks(W, G, rh[ai])}
        rows = {}
        for i in range(N):
            series = {}
            for g, r_, store, nm in (("c", r_c[i], 1e-3, norm1), ("d", r_d[i], 1e-3, norm1), ("h", np.asarray(rh[ai, i]), 5e-4, norm05)):
                series[g], mu = _obs(r_, lr[g][i], M, tonic, comp[i], ts, nm, store)
                norm_means[(a, g, i)] = mu
            for key in series["d"]:
                if not all(key in series[g] for g in ("c", "h")):
                    continue
                for w, wm in W1.items():
                    yd = series["d"][key][wm]; yc = series["c"][key][wm]
                    Fd, p2, scale, vd = spec(yd, 1e-3); Fc, _, _, vc = spec(yc, 1e-3)
                    coeffs["d"].setdefault((a, key, w), [None] * N)[i] = Fd; tot["d"].setdefault((a, key, w), np.zeros(N))[i] = vd
                    coeffs["c"].setdefault((a, key, w), [None] * N)[i] = Fc; tot["c"].setdefault((a, key, w), np.zeros(N))[i] = vc
                    sec[(a, key, w, i)] = p2
                    rows[(key, w, i)] = dict(S=float(np.sqrt(max(scale * np.sum(np.abs(Fd) ** 2), 0.0))),
                                             E_step=nfu.band_amp(yc - yd, 1e-3), E_cadence=nfu.e_cadence(series["h"][key][W05[w]], yd))
            del series
        del lr
        # carrier and constant controls through the same drive/BOLD arithmetic
        fitm = norm1
        cr, kr, info = np.empty((N, T1)), np.empty((N, T1)), []
        zeta = np.asarray(zf_mod[a])
        for i in range(N):
            c_, inf_ = nfu.carrier_control(t1, zeta[i], r_d[i], fitm, W1, R_iso, dt_f, 1e-3)
            cr[i] = c_; info.append(inf_)
            kr[i] = nfu.const_rate_series(float(r_d[i][fitm].mean()), float(fine_meta["filter_initialization"][a][i]
                                          if a == "PING" else fine_meta["filter_initialization"][a]), dt_f, 1e-3, T1)
        templ[a] = info
        lcs = {"carrier": lr_blocks(W, G, cr), "const": lr_blocks(W, G, kr)}
        ctl = {}; ctl_node = -1
        for (key, w, i), row in rows.items():                    # rows are ordered by node: one node's controls at a time
            if i != ctl_node:
                ctl = {cn: _obs(C_[i], lcs[cn][i], M, tonic, comp[i], ts, norm1, 1e-3)[0] for cn, C_ in (("carrier", cr), ("const", kr))}
                ctl_node = i
            wm = W1[w]
            kind, v = key
            if key not in ctl["carrier"] or key not in ctl["const"]:
                row.update(status="incomplete", reasons=["control normalization failed"]); budget[f"{kind}/{a}/{v}/{w}/node{i}"] = row
                continue
            Ek = nfu.band_amp(ctl["const"][key][wm], 1e-3)
            ctrl = ctl["carrier"][key][wm]; Ecar = nfu.band_amp(ctrl, 1e-3)
            deps = [i] if (kind == "rate" or v == "local") else incoming[i]
            app = all(templ[a][j]["applicability"][w]["applicable"] for j in deps)
            Enum = row["E_step"] + row["E_cadence"] + Ek
            Esum = Enum + Ecar
            injr = nfu.injection(ctrl, s1[wm], Esum, row["S"], 1e-3, rhs_s_w=sb[wm] if kind == "bold" else None) if inj else None
            inj_ok = bool(injr is not None and injr["recovered_at_or_below_signal"])
            sep = bool(app and row["S"] > 10 * Esum and inj_ok)
            row.update(E_const=Ek, E_carrier=Ecar, E_numerical=Enum, E_sum=Esum, numerical_separated=bool(row["S"] > 10 * Enum),
                       carrier_applicable=app, carrier_dependencies=deps, injection=injr,
                       status="separated" if sep else "incomplete",
                       reasons=[r_ for r_, c_ in (("carrier control inapplicable", not app), ("S <= 10 x error sum", not row["S"] > 10 * Esum),
                                                  ("injection not recovered at signal level", not inj_ok)) if c_])
            budget[f"{kind}/{a}/{v}/{w}/node{i}"] = row
        del ctl, lcs, cr, kr, r_c, r_d
    # normalization failures: a variant failed at any node is not computed for that arm and grid
    for (a, g, i), mu in norm_means.items():
        for v, m_ in mu.items():
            if not (np.isfinite(m_) and m_ > 0):
                failures.append(dict(arm=a, grid=g, node=i, variant=v, mean=m_ if np.isfinite(m_) else None))
    # window statistics on the coarse (c) and decimated fine (d) grids, step comparison per window
    stats = {}
    for g in ("c", "d"):
        stats[g] = {}
        for w in W1:
            arms = {}
            for a in ARMS:
                A = dict(drive={}, bold={})
                k_ = (a, ("rate", "-"), w)
                A["rate"] = stats_from_coeffs(np.array(coeffs[g][k_]), scale, tot[g][k_])
                for v in ("full", "local"):
                    kd, kb = (a, ("drive", v), w), (a, ("bold", v), w)
                    if kd not in coeffs[g] or any(x is None for x in coeffs[g][kd]):
                        A["drive"][v] = dict(failure="nonpositive or nonfinite mean; not computed"); continue
                    A["drive"][v] = stats_from_coeffs(np.array(coeffs[g][kd]), scale, tot[g][kd])
                    A["bold"][v] = stats_from_coeffs(np.array(coeffs[g][kb]), scale, tot[g][kb], flag=A["drive"][v]["low_band_fraction"])
                arms[a] = A
            zz = zc_mod if g == "c" else zf_mod
            modal, series = {}, {}
            for a in ARMS:
                ms = modal_window(np.asarray(zz[a])[:, W1[w]])
                series[("modal", a)] = ms.pop("_acf"); modal[a] = ms
            stats[g][w] = dict(arms=arms, modal=modal, _series=series)
    step = {w: ck.compare_steps(stats["c"][w], stats["d"][w]) for w in W1}
    # paired PING - SL, secondary band and persistence on the decimated fine grid
    paired, secondary, persistence = {}, {}, {}
    for (a, key, w), F in coeffs["d"].items():
        if a != "PING" or ("SL", key, w) not in coeffs["d"]:
            continue
        FS = coeffs["d"][("SL", key, w)]
        for i in range(N):
            if F[i] is None or FS[i] is None:
                continue
            PP = scale * np.sum(np.abs(F[i]) ** 2); PS = scale * np.sum(np.abs(FS[i]) ** 2)
            Pd = scale * np.sum(np.abs(F[i] - FS[i]) ** 2); Cps = scale * np.sum(np.real(F[i] * np.conj(FS[i])))
            paired[f"{key[0]}/{key[1]}/{w}/node{i}"] = dict(P_PING=PP, P_SL=PS, signed_difference=PP - PS, P_paired_difference=Pd,
                                                            covariance=Cps, identity_residual=abs(Pd - (PP + PS - 2 * Cps)) / max(PP + PS, 1e-300))
    for (a, key, w, i), p2 in sec.items():
        secondary[f"{key[0]}/{a}/{key[1]}/{w}/node{i}"] = p2
    for (a, key, w), F in coeffs["d"].items():
        if w != "W1" or (a, key, "W2") not in coeffs["d"]:
            continue
        for i in range(N):
            if F[i] is None or coeffs["d"][(a, key, "W2")][i] is None:
                continue
            p1 = scale * np.sum(np.abs(F[i]) ** 2); p2_ = scale * np.sum(np.abs(coeffs["d"][(a, key, "W2")][i]) ** 2)
            persistence[f"{key[0]}/{a}/{key[1]}/node{i}"] = dict(P_W1=p1, P_W2=p2_, ratio_W2_W1=p2_ / p1 if p1 > 0 else None)
    # collective description: SC eigenspace occupation in 100-s blocks (fine run, 1 ms)
    ev, V = np.linalg.eigh(W)
    occ = {a: occupation(zf_mod[a], V, 1e-3) for a in ARMS}
    # compensation residuals per window from the fine run's sender means
    mu_ = abs(R["lam"].real); resid = {}
    for wi, w in enumerate(W1):
        for a in ARMS:
            sm = np.array(fine_meta["window_sender_means"][a][wi])
            delta = G * (W @ (sm - m))
            sh = [ck.lam_shift(NAME, float(R["pt"]["par"]), R["x0"], float(d)) for d in delta]
            resid[f"{a}/{w}"] = dict(sender_mean=sm.tolist(), delta_p_native=delta.tolist(), lambda_shift_per_s=[[x.real, x.imag] for x in sh],
                                     passes_1pct=bool(all(abs(x.real) < 0.01 * mu_ and abs(x.imag) < 0.01 * mu_ for x in sh)))
    return dict(window_stats={g: {w: ck._clean(s) for w, s in v.items()} for g, v in stats.items()}, step_comparison=step,
                budget=budget, templates=templ, paired=paired, secondary_band=secondary, persistence=persistence,
                sc_eigenvalues=ev.tolist(), occupation=occ, residuals=resid, normalization_failures=failures,
                normalization_means={f"{a}/{g}/node{i}": v for (a, g, i), v in norm_means.items()}, time_axis=TIME_META,
                bands=dict(primary=list(BAND), secondary=list(BAND2)), windows=window_record(T1, T05, burn, win))


def window_record(T1, T05, burn, win):
    """Per-window sample counts, first and last sample times and the selected band frequencies on both grids."""
    out = {}
    for g, T, store in (("1ms", T1, 1e-3), ("0.5ms", T05, 5e-4)):
        t, Wm, _ = grid(T, store, burn, win)
        for w, wm in Wm.items():
            n = int(wm.sum()); f = np.fft.rfftfreq(n, store); tol = 1e-6 * (f[1] - f[0])
            out[f"{g}/{w}"] = dict(n=n, t_first=float(t[wm][0]), t_last=float(t[wm][-1]),
                                   primary_hz=f[nc.band_bins(f, BAND)].tolist(),
                                   secondary_hz=f[(f >= BAND2[0] - tol) & (f < BAND2[1] - tol)].tolist())
    return out


def analyze_pair(gtag, ic, burn=BURN, win=WIN):
    (ac, mc), (af, mf) = load_validated(gtag, ic, "coarse", burn, win), load_validated(gtag, ic, "fine", burn, win)
    check_pins(mc["launch"]); check_pins(mf["launch"])
    R, net, _, _ = setup(GS[gtag])
    t0 = time.time()
    fm = dict(dt_s=mf["identity"]["dt_s"], filter_initialization=mf["filter_initialization"], window_sender_means=mf["window_sender_means"])
    res = analyze_arrays(R, net, ac["r"], af["r"], dict(PING=ac["zp"], SL=ac["zc"]), dict(PING=af["zp"], SL=af["zc"]), fm, burn, win)
    rng_ = {lv: dict(negative=np.array(m_["raw_negative_count"]).sum(1).tolist(), above_max=np.array(m_["raw_above_max_count"]).sum(1).tolist(),
                     min=np.array(m_["raw_rate_min"]).min(1).tolist(), max=np.array(m_["raw_rate_max"]).max(1).tolist()) for lv, m_ in (("coarse", mc), ("fine", mf))}
    res["physical"] = dict(arms=list(ARMS), raw_range=rng_, bound_per_s=[0.0, mf["rate_max_bound"]],
                           range_failure_count=int(sum(sum(v["negative"]) + sum(v["above_max"]) for v in rng_.values())))
    res.update(coupling=gtag, ic=ic, analysis_sources=sources(), runs=dict(coarse=mc["tag"], fine=mf["tag"]), analysis_s=time.time() - t0,
               peak_rss_MB_analysis=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    json.dump(ck._clean(res), open(os.path.join(RUNS, f"analysis_{gtag}_ic{ic}.json"), "w"), indent=1, allow_nan=False)
    return res


# ------------------------------------------------------------------ production (not released) --
def launch_record():
    head = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", HERE, "status", "--porcelain", "--", "."], capture_output=True, text=True).stdout
    return dict(started=time.strftime("%Y-%m-%d %H:%M:%S %Z"), git_head=head, ping_tree_clean=not dirty.strip(), **pins(), caps=CAPS, order=[list(o) for o in ORDER],
                env=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__))


def job(args):
    gtag, ic, level, launch, burn, win = args
    meta = integrate(gtag, ic, level, launch, burn, win)
    return meta["wall_s"], sum(c["bytes"] for c in meta["caches"].values())


def sidecar_account(gtag, ic, level):
    """(seconds, bytes, status) from a completed or failed sidecar; None if no sidecar was written."""
    _, side = paths(gtag, ic, level)
    if not os.path.exists(side):
        return None
    m = json.load(open(side))
    if m.get("status") == "complete":
        return m["wall_s"], sum(c["bytes"] for c in m["caches"].values()), "complete"
    return m.get("elapsed_s", 0.0), m.get("allocated_bytes", 0), m.get("status", "unknown")


def output_bytes():
    """All new output and scratch files of this block: caches, sidecars and analyses."""
    tot = 0
    for d in (CACHE, RUNS):
        if os.path.isdir(d):
            tot += sum(os.path.getsize(os.path.join(d, f)) for f in os.listdir(d) if os.path.isfile(os.path.join(d, f)))
    return tot


def pair_outcome(res):
    """Stop-rule outcome of an analysed pair: step FAIL, failed matching, normalization failure or raw rate-range
    failure stop the batch; incomplete carrier assessments do not."""
    reasons = []
    if any(s["overall"] == "FAIL" for s in res["step_comparison"].values()):
        reasons.append("step comparison FAIL")
    if not all(r["passes_1pct"] for r in res["residuals"].values()):
        reasons.append("matching diagnostic failed")
    if res.get("normalization_failures"):
        reasons.append(f"{len(res['normalization_failures'])} normalization failures")
    if res.get("physical", {}).get("range_failure_count", 0):
        reasons.append(f"{res['physical']['range_failure_count']} raw rate-range violations")
    return reasons


def run_bytes(burn=BURN, win=WIN, N=82):
    T = burn + 2 * win
    return {lv: 2 * N * _steps(T, LEVELS[lv]["store_r"]) * 8 + 2 * N * _steps(T, STORE_Z) * 16 for lv in LEVELS}


def main_run(us_per_step, burn=BURN, win=WIN, analysis_h=1.0, out_name="auto82_batch.json", executor=None, order=ORDER):
    """Pair barriers in the frozen order: both steps of one (G, IC) concurrently, then the pair's analysis and step check,
    then the next pair. Stop after a failed run, a failed step check (FAIL), a failed physical or matching check, or a
    projected cap breach. us_per_step: measured cost per level (dict)."""
    os.makedirs(RUNS, exist_ok=True)
    for sfx in ("_launch.json", "_log.json", ".json"):
        if os.path.exists(os.path.join(OUT, out_name.replace(".json", sfx))):
            raise SystemExit(f"refusing to overwrite batch output {out_name.replace('.json', sfx)}")
    launch = launch_record()
    if not launch["ping_tree_clean"]:
        raise SystemExit("launch requires a clean committed ping tree")
    check_pins(launch)
    json.dump(launch, open(os.path.join(OUT, out_name.replace(".json", "_launch.json")), "w"), indent=1)
    nb = run_bytes(burn, win); T = burn + 2 * win
    est = {lv: us_per_step[lv] * 1e-6 * _steps(T, LEVELS[lv]["dt_s"]) for lv in LEVELS}
    t0 = time.time(); walls = 0.0; bytes_ = 0; log = []; checks = {}; done = {}; pending = [list(o) for o in order]
    def save():
        json.dump(dict(launch=launch, log=log, step_checks=checks, totals=dict(integration_hours=walls / 3600, storage_GB=bytes_ / 1e9,
                                                                             output_GB_measured=output_bytes() / 1e9)),
                  open(os.path.join(OUT, out_name.replace(".json", "_log.json")), "w"), indent=1, default=str)
    ex = executor if executor is not None else ProcessPoolExecutor(CAPS["workers"])
    try:
        for gtag, ic in order:
            fin = (time.time() - t0) / 3600 + max(est.values()) / 3600 + analysis_h
            if max(bytes_, output_bytes()) + sum(nb.values()) > CAPS["storage_GB"] * 1e9 or walls + sum(est.values()) > CAPS["integration_hours"] * 3600 \
                    or fin > CAPS["elapsed_hours"]:
                log.append(dict(t=time.strftime("%H:%M:%S"), event="cap would be exceeded; remaining pairs not launched", pair=[gtag, ic]))
                break
            futs = {ex.submit(job, (gtag, ic, lv, launch, burn, win)): lv for lv in LEVELS}
            pending.remove([gtag, ic]); failed = False
            log.append(dict(t=time.strftime("%H:%M:%S"), event="launched pair", pair=[gtag, ic])); save()
            for fu in as_completed(futs):
                lv = futs[fu]
                try:
                    w_, b_ = fu.result(); err = None
                except Exception as e:
                    failed = True; err = repr(e)
                acct = sidecar_account(gtag, ic, lv)
                if acct is not None:
                    w_, b_ = acct[0], acct[1]
                elif err is not None:
                    w_, b_ = 0.0, 0
                walls += w_; bytes_ += b_
                done[f"{gtag}/{ic}/{lv}"] = dict(seconds=w_, bytes=b_, error=err, sidecar=acct is not None)
                log.append(dict(t=time.strftime("%H:%M:%S"), event="failed" if err else "completed", run=[gtag, ic, lv], seconds=w_, error=err))
                save()
            if not failed:
                try:
                    res = ex.submit(analyze_pair, gtag, ic, burn, win).result()
                    checks[f"{gtag}/{ic}"] = {w: s["overall"] for w, s in res["step_comparison"].items()}
                    reasons = pair_outcome(res); failed = bool(reasons)
                    log.append(dict(t=time.strftime("%H:%M:%S"), event="pair checks", pair=[gtag, ic], overall=checks[f"{gtag}/{ic}"],
                                    stop_reasons=reasons))
                except Exception as e:
                    failed = True
                    log.append(dict(t=time.strftime("%H:%M:%S"), event="analysis failed", pair=[gtag, ic], error=repr(e)))
                save()
            if failed:
                log.append(dict(t=time.strftime("%H:%M:%S"), event="pair failed; no further pairs", pair=[gtag, ic])); save()
                break
    finally:
        if executor is None:
            ex.shutdown()
    res = dict(launch=launch, log=log, runs=done, step_checks=checks, not_launched=pending,
               totals=dict(integration_hours=walls / 3600, storage_GB=bytes_ / 1e9, output_GB_measured=output_bytes() / 1e9,
                           elapsed_hours=(time.time() - t0) / 3600))
    save()
    json.dump(ck._clean(res), open(os.path.join(OUT, out_name), "w"), indent=1, allow_nan=False, default=str)
    return res


# ------------------------------------------------------------------ preflight timing ----------
def _timing_one(args):
    gtag, level, seconds = args
    R, net, rcsr, _ = setup(GS[gtag])
    init = nk.initial_conditions(R, net, 401)
    lv = LEVELS[level]
    t0 = time.time()
    run_auto(R, net, rcsr, lv["dt_s"], 0.002, 0.001, init, lv["store_r"])          # compile and warm (4 ms)
    comp_s = time.time() - t0
    t0 = time.time()
    o = run_auto(R, net, rcsr, lv["dt_s"], seconds / 2, seconds / 4, init, lv["store_r"])
    wall = time.time() - t0; nsteps = _steps(seconds, lv["dt_s"])
    T = BURN + 2 * WIN
    return dict(coupling=gtag, level=level, dt_s=lv["dt_s"], seconds=seconds, compile_and_warm_s=comp_s, wall_s=wall,
                us_per_step=wall / nsteps * 1e6, projected_full_run_h=wall / nsteps * _steps(T, lv["dt_s"]) / 3600,
                finite=bool(np.all(np.isfinite(o["mem"]["r"])) and np.all(np.isfinite(o["mem"]["zc"]))),
                stored_bytes=int(o["mem"]["r"].nbytes + o["mem"]["zp"].nbytes + o["mem"]["zc"].nbytes),
                peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                raw_rate_min=o["raw_rate_min"].min(1).tolist(), raw_rate_max=o["raw_rate_max"].max(1).tolist())


def main_timing(seconds=1.0, out_name="timing_auto82.json"):
    """Four bounded one-second timings (G*, 3G* x coarse, fine; IC 401), two worker processes."""
    os.makedirs(OUT, exist_ok=True)
    pre = dict(**pins(),
               git_head=subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
               ping_tree_clean=not subprocess.run(["git", "-C", HERE, "status", "--porcelain", "--", "."], capture_output=True, text=True).stdout.strip())
    t0 = time.time()
    with ProcessPoolExecutor(2) as ex:
        rows = list(ex.map(_timing_one, [(g, lv, seconds) for g in GS for lv in LEVELS]))
    sigs = {k: [str(s) for s in f.nopython_signatures] for k, f in (("auto82_chunk", auto82_chunk), ("_ping_drift", _ping_drift),
                                                                      ("_sl_drift", _sl_drift))}
    if not all(sigs.values()):                                      # signatures live in the worker processes; compile here too
        R, net, rcsr, _ = setup(GS["Gstar"]); run_auto(R, net, rcsr, 1e-5, 0.002, 0.001, nk.initial_conditions(R, net, 401), 1e-3)
        sigs = {k: [str(s) for s in f.nopython_signatures] for k, f in (("auto82_chunk", auto82_chunk), ("_ping_drift", _ping_drift),
                                                                          ("_sl_drift", _sl_drift))}
    T = BURN + 2 * WIN
    us = {lv: max(r["us_per_step"] for r in rows if r["level"] == lv) for lv in LEVELS}
    per_run = {lv: us[lv] * 1e-6 * _steps(T, LEVELS[lv]["dt_s"]) / 3600 for lv in LEVELS}
    nb = run_bytes()
    budget = dict(us_per_step_max=us, hours_per_run=per_run, integration_hours_8_runs=len(ORDER) * sum(per_run.values()),
                  elapsed_hours_integration_pair_barriers=len(ORDER) * max(per_run.values()),
                  storage_GB_8_runs=len(ORDER) * sum(nb.values()) / 1e9, bytes_per_run=nb, caps=CAPS)
    res = dict(rows=rows, budget=budget, nopython_signatures=sigs, preflight_wall_s=time.time() - t0, pre_run=pre,
               sources_after=sources(), env=dict(python=platform.python_version(), numpy=np.__version__, numba=numba.__version__,
                                                 fastmath=False, cpu_count=os.cpu_count()))
    json.dump(res, open(os.path.join(OUT, out_name), "w"), indent=1)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=("timing", "run")); a = ap.parse_args()
    if a.mode == "timing":
        print(json.dumps(main_timing()["budget"], indent=1))
    else:
        raise SystemExit("production is not released; it requires Kaiti's review of the preflight checkpoint")
