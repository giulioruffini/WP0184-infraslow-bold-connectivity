"""Noise-free NMM1 PING versus its derived SL on 82 regions with partial compensation (connectivity-dependent
operating points). Extends network82_auto (frozen, imported unchanged) to node-specific parameters.

The external subtraction is o_i(alpha) = G m [alpha k_i + (1 - alpha) kbar] (Kaiti, post_batch_operating_points.md,
9b9d77e), k_i = sum_j W_ij, kbar its regional mean. Because d rhs / d p = port_gain at the port of NMM1, this equals
the released network with a node-specific parameter

    p_i = p0 + (1 - alpha) G m (k_i - kbar)

and the released coupling term G sum_j W_ij (r_j - m) unchanged; alpha = 1 is the released design.

Per region the SL is the reduction at p_i: equilibrium x_i*, continued critical pair (lambda_i, q_i, p_i), first-order
rate r0_i + 2 Re(g1_i z) (= the transmitted signal, a0_i = r0_i, d.q_i = g1_i), projected input gain pb_i, and the cubic
coefficient c1 and quadratic h11, h20 of the Hopf normal form as in the released reduction. Nodes at p_i == p0 use the
released reduction itself. Same storage, windows, filter, readouts, error budget and step check as network82_auto.

    ../.venv/bin/python network82_het.py run ALPHA GTAG IC     # one pair, coarse and fine on two workers, then analysis
"""
import json, os, sys, time, resource
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numba import njit
import network82_auto as au
from network82_auto import nk, nfd, nc, ne, sd, hd, ck, n82, nfu, sn, sha, _steps, _c, LEVELS, STORE_Z, BURN, WIN, ARMS, NAME

HERE = au.HERE
OUT = os.path.join(au.OUT, "het")
CACHE = os.path.join(ne.CACHE, "het82")
NOTE = os.path.join(au.NOTES, "2026-10-15_kaiti_autonomous82", "post_batch_operating_points.md")
PROTOCOL = os.path.join(au.NOTES, "2026-10-15_kaiti_autonomous82", "overnight_common_offset_protocol.md")
CAPS = dict(workers=2, storage_GB=30.0, integration_hours=5.0, elapsed_hours=5.0, finish_by="2026-10-16 08:15 CEST")


# ------------------------------------------------------------------ setup ---------------------
def node_reduction(R, par):
    """Released reduction R at a node parameter par (copy of R when par == R's parameter)."""
    if par == float(R["pt"]["par"]):
        S = dict(R); S.update(par=par, rest_per_s=float(R["pt"]["checks"]["rest_max_real_per_s"])); return S
    node = R["pt"]["node"]; ts = R["ts"]
    x = nk.nf.equilibrium(node, par, R["x0"])
    md = nk.nf.critical_modes(node, par, x)
    if not md["rest"] < 0:
        raise RuntimeError(f"remaining spectrum not stable at p = {par}")
    q, p = md["q"], md["p"]
    d = nc.rate_gradient(NAME, x); r0 = float(nk.nodes.nmm1_rate_P2(x))
    S = dict(R); S.update(x0=x, q=q, p=p, lam=complex(md["lam"] / ts), pb=complex(np.vdot(p, R["b_s"])), a0=r0, r0=r0,
                          dq=complex(d @ q), g1=complex(d @ q), rest_per_s=float(md["rest"] / ts), par=par)
    return S


def setup(G, alpha, W=None):
    """Released setup plus node parameters and per-node reductions. Every node must stay above Hopf."""
    R, net0, rcsr, prov = au.setup(G, W)
    W = net0["W"]; k = W.sum(1); kbar = float(k.mean())
    par = au.PAR + (1.0 - alpha) * G * au.M_POOLED * (k - kbar)
    if alpha == 1.0:
        par = np.full(W.shape[0], au.PAR)
    net = nfd.make_network(NAME, W, G, np.full(W.shape[0], au.M_POOLED), par)
    Rs = [node_reduction(R, float(p_)) for p_ in par]
    bad = [i for i, S in enumerate(Rs) if not S["lam"].real > 0]
    if bad:
        raise ValueError(f"nodes below Hopf: {bad}")
    return R, Rs, net, rcsr, prov


def arrays(Rs):
    """Per-node coefficient arrays for the kernel."""
    A = dict(lam=np.array([S["lam"] for S in Rs]), c1=np.array([S["c1"] for S in Rs], complex), pb=np.array([S["pb"] for S in Rs]),
             a0=np.array([S["a0"] for S in Rs]), dq=np.array([S["dq"] for S in Rs]), r0=np.array([S["r0"] for S in Rs]),
             g1=np.array([S["g1"] for S in Rs]), x0=np.array([S["x0"] for S in Rs]),
             pr=np.ascontiguousarray(np.array([S["p"].real for S in Rs])), pim=np.ascontiguousarray(np.array([S["p"].imag for S in Rs])))
    return A


def r_iso(S):
    return float(np.sqrt(S["lam"].real / -S["c1"].real))


def initial_conditions(R, Rs, net, ic):
    """Released draw (phases, radii / R from [20261012, 0, N, ic, 41]); node i at radius_i R_iso,i, PING at the quadratic
    reconstruction of node i's reduction."""
    base = nk.initial_conditions(R, net, ic)
    N = net["N"]; ph = np.array(base["phases"]); rad = np.array(base["radii_over_R"])
    z = np.array([rad[i] * r_iso(Rs[i]) * np.exp(1j * ph[i]) for i in range(N)])
    x = np.array([nk.quad_reconstruct(Rs[i], z[i:i + 1])[0] for i in range(N)])
    return dict(x=x, z=z.copy(), phases=base["phases"], radii_over_R=base["radii_over_R"], R_cycle=[r_iso(S) for S in Rs])


# ------------------------------------------------------------------ kernel --------------------
@njit(cache=True)
def _ping_drift(X, par, ts, rp, ci, wv, G, m, port, gain, out, f, a):
    N, n = X.shape
    for j in range(N):
        a[j] = nk._sender(1, X[j])
    for i in range(N):
        sn.rhs1(X[i], par[i], f)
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
        src[j] = a0[j] + 2.0 * (dq[j] * Z[j]).real - m[j]
    for i in range(N):
        v = 0.0
        for q in range(rp[i], rp[i + 1]):
            v += wv[q] * src[ci[q]]
        v *= G
        zz = Z[i]
        outz[i] = lam[i] * zz + c1[i] * (zz.real * zz.real + zz.imag * zz.imag) * zz + pb[i] * v


@njit(cache=True)
def het_chunk(X, Z, par, ts, dt, nsteps, k0, rp, ci, wv, G, m, port, gain, lam, c1, pb, a0, dq, r0, g1,
              x0, pr, pim, coef, fst, er, ez, out_r, out_zp, out_zc, kb, kw, ke, wsum, rmin, rmax, nneg, rhi, nhigh):
    """network82_auto.auto82_chunk with node-specific par, SL coefficients, x0 and left vectors (rows of x0, pr, pim)."""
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
            comp[1] = r0[i] + 2.0 * (g1[i] * Z[i]).real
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
                wsum[w, 1, i] += a0[i] + 2.0 * (dq[i] * Z[i]).real
        if (step + 1) % er == 0:
            for i in range(N):
                out_r[0, i, nr] = last[0, i]
                out_r[1, i, nr] = last[1, i]
            nr += 1
        if (step + 1) % ez == 0:
            for i in range(N):
                zr = 0.0; zi = 0.0
                for k in range(n):
                    dd = X[i, k] - x0[i, k]
                    zr += pr[i, k] * dd; zi -= pim[i, k] * dd
                out_zp[i, nz] = zr + 1j * zi
                out_zc[i, nz] = Z[i]
            nz += 1
    return 0, nr, nz


def run_het(R, Rs, net, rcsr, dt_s, burn_s, win_s, init, store_r, store_z=STORE_Z, sink=None, chunk=200_000):
    """network82_auto.run_auto with node-specific parameters and reductions."""
    N, n = net["N"], R["n"]
    nburn, nwin, er, ez = (_steps(x, dt_s) for x in (burn_s, win_s, store_r, store_z))
    nsteps = nburn + 2 * nwin
    if nburn % er or nwin % er or nburn % ez or nwin % ez:
        raise ValueError("burn-in and windows must be whole storage intervals")
    X = np.array(init["x"], float).reshape(N, n).copy(); Z = np.array(init["z"], complex).reshape(N).copy()
    rp, ci, wv = rcsr
    m = np.array(net["m"], float); par = np.array(net["par"], float); A = arrays(Rs)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt_s)
    init_rate = nfd.rate_observation(net, X)
    fst = np.zeros((2, N, 2))
    for i in range(N):
        fst[0, i] = nc.filter_init(coef, init_rate[i]); fst[1, i] = nc.filter_init(coef, A["r0"][i])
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
        st, nr, nz = het_chunk(X, Z, par, R["ts"], dt_s, mm, k, rp, ci, wv, net["G"], m, nfd.SPEC[NAME]["port"],
                               nfd.SPEC[NAME]["port_gain"], A["lam"], A["c1"], A["pb"], A["a0"], A["dq"], A["r0"], A["g1"],
                               A["x0"], A["pr"], A["pim"], coef, fst, er, ez, br_, bzp, bzc, nburn, nburn + nwin, nsteps,
                               wsum, rmin, rmax, nneg, float(sn._RMAX), nhigh)
        if st:
            raise FloatingPointError(f"guard failed ({st}) in chunk at step {k}")
        sink("r", ir, br_[:, :, :nr]); sink("zp", iz, bzp[:, :nz]); sink("zc", iz, bzc[:, :nz])
        ir += nr; iz += nz; k += mm
    return dict(mem=mem, n_rate=ir, n_modal=iz, window_sender_means=(wsum / nwin), raw_rate_min=rmin, raw_rate_max=rmax,
                raw_negative_count=nneg, raw_above_max_count=nhigh, rate_max_bound=float(sn._RMAX), n_window_steps=nwin,
                filter_coef=coef, filter_init=dict(PING=init_rate.tolist(), SL=A["r0"].tolist()), final=dict(x=X.copy(), z=Z.copy()))


# ------------------------------------------------------------------ runs ----------------------
def tag(alpha, gtag, ic, level):
    return f"het82_{NAME}_a{alpha:g}_{gtag}_ic{ic}_{level}"


def paths(alpha, gtag, ic, level):
    tg = tag(alpha, gtag, ic, level)
    return {k: os.path.join(CACHE, f"{tg}_{k}.npy") for k in ("r", "zp", "zc")}, os.path.join(OUT, tg + ".json")


def sources():
    s = au.sources(); s["network82_het.py"] = sha(os.path.join(HERE, "network82_het.py")); return s


def setup_pin(alpha, gtag, ic):
    """Hash of the exact per-node reduction record and initial state of one (alpha, G, IC)."""
    R, Rs, net, _, _ = setup(au.GS[gtag], alpha)
    init = initial_conditions(R, Rs, net, ic)
    blob = json.dumps(ck._clean(dict(reduction=reduction_record(R, Rs, net), x=np.asarray(init["x"]).tolist(),
                                     z=[[c.real, c.imag] for c in init["z"]])), sort_keys=True)
    import hashlib
    return hashlib.sha256(blob.encode()).hexdigest()


def pins(alpha=None, gtag=None, ic=None):
    p = dict(sources=sources(), inputs=dict(au.input_hashes(), het_protocol=sha(PROTOCOL), het_note=sha(NOTE)))
    if alpha is not None:
        p["setup"] = {f"a{alpha:g}/{gtag}/ic{ic}": setup_pin(alpha, gtag, ic)}
    return p


def check_pins(launch, alpha=None, gtag=None, ic=None):
    """Sources, inputs (including both het protocol files) and, when given, the per-node setup and IC must equal the launch pins."""
    now = pins(alpha, gtag, ic)
    groups = ("sources", "inputs") + (("setup",) if alpha is not None else ())
    bad = [f"{g}/{k}" for g in groups for k in sorted(set(now[g]) | set(launch.get(g, {}))) if now[g].get(k) != launch.get(g, {}).get(k)]
    if bad:
        raise RuntimeError(f"pinned sources, inputs or setup changed since launch: {bad}")


def reduction_record(R, Rs, net):
    return dict(par=np.array(net["par"]).tolist(), k=net["W"].sum(1).tolist(),
                lam_per_s=[_c(S["lam"]) for S in Rs], R_iso=[r_iso(S) for S in Rs], r0=[S["r0"] for S in Rs], g1=[_c(S["g1"]) for S in Rs],
                linear_freq_hz=[S["lam"].imag / (2 * np.pi) for S in Rs],
                cycle_freq_hz=[(S["lam"].imag + R["c1"].imag * r_iso(S) ** 2) / (2 * np.pi) for S in Rs],
                pb=[_c(S["pb"]) for S in Rs], rest_max_real_per_s=[S["rest_per_s"] for S in Rs],
                equilibrium_residual=[float(np.max(np.abs(R["pt"]["node"]["rhs"](S["x0"], S["par"])))) for S in Rs],
                eigen_residual=[float(np.linalg.norm(R["pt"]["node"]["jac"](S["x0"], S["par"]) @ S["q"] - S["lam"] * R["ts"] * S["q"])) for S in Rs],
                x0=[np.asarray(S["x0"]).tolist() for S in Rs], q=[[_c(v) for v in S["q"]] for S in Rs], pL=[[_c(v) for v in S["p"]] for S in Rs],
                c1=_c(R["c1"]), hopf_offset_note="c1, h11, h20 from the Hopf normal form (released reduction)")


def integrate(alpha, gtag, ic, level, launch, burn=BURN, win=WIN):
    os.makedirs(CACHE, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    arr, side = paths(alpha, gtag, ic, level)
    if any(os.path.exists(p) for p in list(arr.values()) + [side]):
        raise RuntimeError(f"refusing to overwrite {tag(alpha, gtag, ic, level)}")
    check_pins(launch, alpha, gtag, ic)
    G = au.GS[gtag]; lv = LEVELS[level]
    R, Rs, net, rcsr, prov = setup(G, alpha)
    init = initial_conditions(R, Rs, net, ic)
    N = net["N"]; T = burn + 2 * win
    nr, nz = _steps(T, lv["store_r"]), _steps(T, STORE_Z)
    t0 = time.time()
    ident = identity(alpha, gtag, ic, level, burn, win)
    try:
        mm = dict(r=np.lib.format.open_memmap(arr["r"], "w+", np.float64, (2, N, nr)),
                  zp=np.lib.format.open_memmap(arr["zp"], "w+", np.complex128, (N, nz)),
                  zc=np.lib.format.open_memmap(arr["zc"], "w+", np.complex128, (N, nz)))
        def sink(kind, start, block):
            mm[kind][..., start:start + block.shape[-1]] = block
        o = run_het(R, Rs, net, rcsr, lv["dt_s"], burn, win, init, lv["store_r"], STORE_Z, sink)
        for v in mm.values():
            v.flush()
        del mm
    except Exception as e:
        json.dump(ck._clean(dict(tag=tag(alpha, gtag, ic, level), status="failed", error=repr(e), identity=ident, launch=launch,
                                 elapsed_s=time.time() - t0, allocated_bytes=sum(os.path.getsize(p) for p in arr.values() if os.path.exists(p)),
                                 note="partial arrays are not valid data; no automatic restart")), open(side, "w"), indent=1)
        raise
    caches = {k: dict(path=os.path.relpath(p, HERE), sha256=sha(p), bytes=os.path.getsize(p)) for k, p in arr.items()}
    meta = dict(tag=tag(alpha, gtag, ic, level), status="complete", identity=ident, launch=launch, structure=prov, wall_s=time.time() - t0,
                caches=caches, reduction=reduction_record(R, Rs, net), shapes=dict(r=[2, N, nr], zp=[N, nz], zc=[N, nz]),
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


def identity(alpha, gtag, ic, level, burn=BURN, win=WIN):
    lv = LEVELS[level]
    return dict(model=NAME, alpha=alpha, coupling=gtag, G=au.GS[gtag], p0=au.PAR, m=au.M_POOLED, ic=ic, level=level, dt_s=lv["dt_s"],
                store_rate_s=lv["store_r"], store_modal_s=STORE_Z, burn_s=burn, window_s=win, arms=list(ARMS), time_axis=au.TIME_META,
                sc_sha256=n82.SC_SHA256, labels_sha256=n82.LABELS_SHA256, protocol_sha256=sha(PROTOCOL))


def load(alpha, gtag, ic, level, burn=BURN, win=WIN, block=1_000_000):
    """Reload a completed run: status, identity, reduction record against a fresh setup, expected shapes and dtypes,
    path, size and hash, and a chunked finiteness scan."""
    arr, side = paths(alpha, gtag, ic, level)
    meta = json.load(open(side))
    if meta.get("status") != "complete":
        raise RuntimeError(f"{meta['tag']}: status {meta.get('status')!r}")
    check_pins(meta["launch"], alpha, gtag, ic)
    if not au._same(meta["identity"], identity(alpha, gtag, ic, level, burn, win)):
        raise RuntimeError(f"{meta['tag']}: identity differs from the specified setting")
    R, Rs, net, _, _ = setup(au.GS[gtag], alpha)
    if not au._same(meta["reduction"], reduction_record(R, Rs, net)):
        raise RuntimeError(f"{meta['tag']}: reduction differs from the intended setup")
    init = initial_conditions(R, Rs, net, ic)
    if not (np.array_equal(np.array(meta["initial"]["x"]), init["x"]) and np.array_equal(np.array([complex(*c) for c in meta["initial"]["z"]]), init["z"])):
        raise RuntimeError(f"{meta['tag']}: initial state differs")
    out = {}
    for k, (shape, dtype) in au.expected_arrays(level, burn, win, net["N"]).items():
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
BAND, BAND2 = au.BAND, au.BAND2
TIME_META = au.TIME_META


def analyze_arrays(R, Rs, net, rc, rh, zc_mod, zf_mod, fine_meta, burn=BURN, win=WIN, inj=True):
    """network82_auto.analyze_arrays with node-specific terms: tonic p_i in the drive X_i = (M r_i + p_i - G (W m)_i + G (W r)_i) / ts,
    the isolated radius R_iso,i in the carrier radius condition, the SL filter initialization r0_i in the constant control,
    and the operating-point check against each node's own p_i and lambda_i. Streamed analysis of one (G, IC) pair. rc: coarse rates (2, N, T1) at 1 ms; rh: fine rates (2, N, T05) at 0.5 ms;
    zc_mod / zf_mod: dicts PING/SL -> (N, T1) modal coordinates of the coarse / fine run at 1 ms. fine_meta carries
    dt_s, filter_initialization and window_sender_means of the fine run. Arrays may be memory maps."""
    W, G, m, N, ts = net["W"], net["G"], np.array(net["m"]), net["N"], R["ts"]
    M, _, _ = sd.drive_constants(dict(R["pt"], par=float(R["pt"]["par"])))
    tonic = np.array(nfd.tonic(net), float); comp = -G * (W @ m)
    T1, T05 = rc.shape[2], rh.shape[2]
    t1, W1, norm1 = au.grid(T1, 1e-3, burn, win); t05, W05, norm05 = au.grid(T05, 5e-4, burn, win)
    if not np.array_equal(t05[1::2], t1):
        raise RuntimeError("fine grid does not decimate onto the 1-ms grid")
    dt_f = fine_meta["dt_s"]
    R_iso = np.array([r_iso(S) for S in Rs])
    s1 = np.sin(2 * np.pi * 0.05 * t1); sb = hd.linear_exact(s1, 1e-3)
    incoming = [[i] + [j for j in range(N) if W[i, j] != 0 and G > 0] for i in range(N)]
    coeffs = {g: {} for g in ("c", "d")}; tot = {g: {} for g in ("c", "d")}; sec = {}; budget = {}; templ = {}
    norm_means = {}; failures = []; scale = None
    for ai, a in enumerate(ARMS):
        r_c = np.array(rc[ai]); r_d = np.array(rh[ai][:, 1::2])
        lr = {"c": au.lr_blocks(W, G, r_c), "d": au.lr_blocks(W, G, r_d), "h": au.lr_blocks(W, G, rh[ai])}
        rows = {}
        for i in range(N):
            series = {}
            for g, r_, store, nm in (("c", r_c[i], 1e-3, norm1), ("d", r_d[i], 1e-3, norm1), ("h", np.asarray(rh[ai, i]), 5e-4, norm05)):
                series[g], mu = au._obs(r_, lr[g][i], M, tonic[i], comp[i], ts, nm, store)
                norm_means[(a, g, i)] = mu
            for key in series["d"]:
                if not all(key in series[g] for g in ("c", "h")):
                    continue
                for w, wm in W1.items():
                    yd = series["d"][key][wm]; yc = series["c"][key][wm]
                    Fd, p2, scale, vd = au.spec(yd, 1e-3); Fc, _, _, vc = au.spec(yc, 1e-3)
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
            c_, inf_ = nfu.carrier_control(t1, zeta[i], r_d[i], fitm, W1, float(R_iso[i]), dt_f, 1e-3)
            cr[i] = c_; info.append(inf_)
            kr[i] = nfu.const_rate_series(float(r_d[i][fitm].mean()), float(fine_meta["filter_initialization"][a][i]), dt_f, 1e-3, T1)
        templ[a] = info
        lcs = {"carrier": au.lr_blocks(W, G, cr), "const": au.lr_blocks(W, G, kr)}
        ctl = {}; ctl_node = -1
        for (key, w, i), row in rows.items():                    # rows are ordered by node: one node's controls at a time
            if i != ctl_node:
                ctl = {cn: au._obs(C_[i], lcs[cn][i], M, tonic[i], comp[i], ts, norm1, 1e-3)[0] for cn, C_ in (("carrier", cr), ("const", kr))}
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
                A["rate"] = au.stats_from_coeffs(np.array(coeffs[g][k_]), scale, tot[g][k_])
                for v in ("full", "local"):
                    kd, kb = (a, ("drive", v), w), (a, ("bold", v), w)
                    if kd not in coeffs[g] or any(x is None for x in coeffs[g][kd]):
                        A["drive"][v] = dict(failure="nonpositive or nonfinite mean; not computed"); continue
                    A["drive"][v] = au.stats_from_coeffs(np.array(coeffs[g][kd]), scale, tot[g][kd])
                    A["bold"][v] = au.stats_from_coeffs(np.array(coeffs[g][kb]), scale, tot[g][kb], flag=A["drive"][v]["low_band_fraction"])
                arms[a] = A
            zz = zc_mod if g == "c" else zf_mod
            modal, series = {}, {}
            for a in ARMS:
                ms = au.modal_window(np.asarray(zz[a])[:, W1[w]])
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
    occ = {a: au.occupation(zf_mod[a], V, 1e-3) for a in ARMS}
    # compensation residuals per window from the fine run's sender means
    resid = {}
    for wi, w in enumerate(W1):
        for a in ARMS:
            sm = np.array(fine_meta["window_sender_means"][a][wi])
            delta = G * (W @ (sm - m))
            sh = [ck.lam_shift(NAME, float(Rs[i]["par"]), Rs[i]["x0"], float(d)) for i, d in enumerate(delta)]
            mu_i = [abs(S["lam"].real) for S in Rs]
            within = [bool(abs(x.real) < 0.01 * u and abs(x.imag) < 0.01 * u) for x, u in zip(sh, mu_i)]
            resid[f"{a}/{w}"] = dict(sender_mean=sm.tolist(), delta_p_native=delta.tolist(), lambda_shift_per_s=[[x.real, x.imag] for x in sh],
                                     check="achieved mean input versus each node's intended p_i (lambda shift < 1% of its own growth rate)",
                                     within_1pct_per_node=within, n_within_1pct=int(sum(within)))
    return dict(window_stats={g: {w: ck._clean(s) for w, s in v.items()} for g, v in stats.items()}, step_comparison=step,
                budget=budget, templates=templ, paired=paired, secondary_band=secondary, persistence=persistence,
                sc_eigenvalues=ev.tolist(), occupation=occ, residuals=resid, normalization_failures=failures,
                normalization_means={f"{a}/{g}/node{i}": v for (a, g, i), v in norm_means.items()}, time_axis=TIME_META,
                bands=dict(primary=list(BAND), secondary=list(BAND2)), windows=au.window_record(T1, T05, burn, win))



def analyze_pair(alpha, gtag, ic, burn=BURN, win=WIN):
    (ac, mc), (af, mf) = load(alpha, gtag, ic, "coarse", burn, win), load(alpha, gtag, ic, "fine", burn, win)
    check_pins(mc["launch"], alpha, gtag, ic); check_pins(mf["launch"], alpha, gtag, ic)
    R, Rs, net, _, _ = setup(au.GS[gtag], alpha)
    t0 = time.time()
    fm = dict(dt_s=mf["identity"]["dt_s"], filter_initialization=dict(PING=mf["filter_initialization"]["PING"], SL=mf["filter_initialization"]["SL"]),
              window_sender_means=mf["window_sender_means"])
    res = analyze_arrays(R, Rs, net, ac["r"], af["r"], dict(PING=ac["zp"], SL=ac["zc"]), dict(PING=af["zp"], SL=af["zc"]), fm, burn, win)
    rng_ = {lv: dict(negative=np.array(m_["raw_negative_count"]).sum(1).tolist(), above_max=np.array(m_["raw_above_max_count"]).sum(1).tolist(),
                     min=np.array(m_["raw_rate_min"]).min(1).tolist(), max=np.array(m_["raw_rate_max"]).max(1).tolist()) for lv, m_ in (("coarse", mc), ("fine", mf))}
    res["physical"] = dict(arms=list(ARMS), raw_range=rng_, bound_per_s=[0.0, mf["rate_max_bound"]],
                           range_failure_count=int(sum(sum(v["negative"]) + sum(v["above_max"]) for v in rng_.values())))
    res.update(alpha=alpha, coupling=gtag, ic=ic, reduction=mc["reduction"], analysis_sources=sources(), runs=dict(coarse=mc["tag"], fine=mf["tag"]),
               analysis_s=time.time() - t0, peak_rss_MB_analysis=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    json.dump(ck._clean(res), open(os.path.join(OUT, f"analysis_a{alpha:g}_{gtag}_ic{ic}.json"), "w"), indent=1, allow_nan=False)
    return res


# ------------------------------------------------------------------ one pair ------------------
def pair_outcome(res):
    """Stop criteria: step FAIL, a failed per-node operating-point matching check (lambda shift from the achieved mean input
    at least 1% of the node's own growth rate, against its own p_i), normalization failure or raw rate-range failure."""
    reasons = []
    bad = {k: len(v["within_1pct_per_node"]) - v["n_within_1pct"] for k, v in res["residuals"].items()}
    if any(bad.values()):
        reasons.append(f"operating-point matching failed: {bad}")
    if any(s["overall"] == "FAIL" for s in res["step_comparison"].values()):
        reasons.append("step comparison FAIL")
    if res.get("normalization_failures"):
        reasons.append(f"{len(res['normalization_failures'])} normalization failures")
    if res.get("physical", {}).get("range_failure_count", 0):
        reasons.append(f"{res['physical']['range_failure_count']} raw rate-range violations")
    return reasons


def _job(args):
    alpha, gtag, ic, level, launch = args
    return integrate(alpha, gtag, ic, level, launch)["wall_s"]


def forecast(us_per_step, analysis_h=1.0, now=None, burn=BURN, win=WIN):
    """Projected integration hours, elapsed hours and finish time of one pair on two workers; None if a cap fails."""
    T = burn + 2 * win; now = time.time() if now is None else now
    est = {lv: us_per_step[lv] * 1e-6 * _steps(T, LEVELS[lv]["dt_s"]) / 3600 for lv in LEVELS}
    el = max(est.values()) + analysis_h
    finish = now + el * 3600
    limit = time.mktime(time.strptime("2026-10-16 08:15", "%Y-%m-%d %H:%M"))
    ok = sum(est.values()) <= CAPS["integration_hours"] and el <= CAPS["elapsed_hours"] and finish <= limit \
        and sum(au.run_bytes(burn, win).values()) <= CAPS["storage_GB"] * 1e9
    return dict(integration_h=sum(est.values()), elapsed_h=el, finish=time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(finish)), ok=bool(ok))


def main_pair(alpha, gtag, ic, us_per_step, workers=2, authorization=None, wrapper=None):
    """Coarse and fine concurrently, then the analysis and the stop criteria (pair_outcome). Refuses to launch when the
    forecast breaks a cap or the 08:15 limit, and records the worker authorization."""
    if workers not in (1, 2):
        raise SystemExit("workers must be 1 or 2")
    os.makedirs(OUT, exist_ok=True)
    logp = os.path.join(OUT, f"het82_a{alpha:g}_{gtag}_ic{ic}_log.json")
    if os.path.exists(logp):
        raise SystemExit("refusing to overwrite the pair log")
    fc = forecast(us_per_step)
    launch = dict(au.launch_record(), **pins(alpha, gtag, ic), workers=workers, caps=CAPS, forecast=fc, worker_authorization=authorization,
                  pair=dict(alpha=alpha, coupling=gtag, ic=ic), wrapper=wrapper)
    if not launch["ping_tree_clean"]:
        raise SystemExit("launch requires a clean committed ping tree")
    if not fc["ok"]:
        json.dump(dict(launch=launch, log=[dict(t=time.strftime("%H:%M:%S"), event="forecast breaks a cap; not launched")]), open(logp, "w"), indent=1, default=str)
        raise SystemExit(f"forecast breaks a cap: {fc}")
    log = [dict(t=time.strftime("%H:%M:%S"), event="launched pair", alpha=alpha, coupling=gtag, ic=ic)]
    totals = dict(integration_seconds=0.0, bytes=0, completed=0, failed=0)
    def save():
        json.dump(dict(launch=launch, log=log, totals=dict(totals, integration_hours=totals["integration_seconds"] / 3600,
                                                          storage_GB=totals["bytes"] / 1e9)), open(logp, "w"), indent=1, default=str)
    def account(lv):
        side = paths(alpha, gtag, ic, lv)[1]
        if os.path.exists(side):
            m_ = json.load(open(side))
            totals["integration_seconds"] += m_.get("wall_s", m_.get("elapsed_s", 0.0))
            totals["bytes"] += sum(c["bytes"] for c in m_["caches"].values()) if "caches" in m_ else m_.get("allocated_bytes", 0)
    t_launch = time.time()
    save()
    with ProcessPoolExecutor(workers) as ex:
        futs = {lv: ex.submit(_job, (alpha, gtag, ic, lv, launch)) for lv in LEVELS}
        ok = True
        for lv, fu in futs.items():
            try:
                log.append(dict(t=time.strftime("%H:%M:%S"), event="completed", level=lv, seconds=fu.result())); totals["completed"] += 1
            except Exception as e:
                ok = False; totals["failed"] += 1; log.append(dict(t=time.strftime("%H:%M:%S"), event="failed", level=lv, error=repr(e)))
            account(lv)
            save()
        if ok and (totals["bytes"] > CAPS["storage_GB"] * 1e9 or totals["integration_seconds"] > CAPS["integration_hours"] * 3600):
            ok = False; log.append(dict(t=time.strftime("%H:%M:%S"), event="cap exceeded after integration; analysis not run", totals=dict(totals)))
        if ok:
            try:
                res = ex.submit(analyze_pair, alpha, gtag, ic).result()
                log.append(dict(t=time.strftime("%H:%M:%S"), event="pair checks", overall={w: s["overall"] for w, s in res["step_comparison"].items()},
                                stop_reasons=pair_outcome(res)))
            except Exception as e:
                log.append(dict(t=time.strftime("%H:%M:%S"), event="analysis failed", error=repr(e)))
            log.append(dict(t=time.strftime("%H:%M:%S"), event="finished", elapsed_hours=(time.time() - t_launch) / 3600))
            save()


def main_timing(seconds=1.0, alpha=0.0, gtag="G3star"):
    """One-second timing per step level, sequential in one worker, compilation timed separately; setup and source
    hashes recorded first."""
    os.makedirs(OUT, exist_ok=True)
    R, Rs, net, rcsr, _ = setup(au.GS[gtag], alpha)
    rec = dict(sources=sources(), protocol_sha256=sha(PROTOCOL), inputs=au.input_hashes(), reduction=reduction_record(R, Rs, net))
    json.dump(ck._clean(rec), open(os.path.join(OUT, "preflight_setup_het82.json"), "w"), indent=1)
    init = initial_conditions(R, Rs, net, 401); out = dict(us_per_step={}, runs=[])
    for lv in ("coarse", "fine"):
        L = LEVELS[lv]
        t0 = time.time(); run_het(R, Rs, net, rcsr, L["dt_s"], 0.002, 0.001, init, L["store_r"]); comp = time.time() - t0
        t0 = time.time(); o = run_het(R, Rs, net, rcsr, L["dt_s"], seconds / 2, seconds / 4, init, L["store_r"]); wall = time.time() - t0
        us = wall / _steps(seconds, L["dt_s"]) * 1e6; out["us_per_step"][lv] = us
        out["runs"].append(dict(level=lv, compile_and_warm_s=comp, wall_s=wall, us_per_step=us,
                                projected_full_run_h=us * 1e-6 * _steps(BURN + 2 * WIN, L["dt_s"]) / 3600,
                                finite=bool(np.all(np.isfinite(o["mem"]["r"]))), raw_rate_min=o["raw_rate_min"].min(1).tolist(),
                                raw_rate_max=o["raw_rate_max"].max(1).tolist()))
    out["forecast_if_launched_now"] = forecast(out["us_per_step"])
    out["git_head"] = au.launch_record()["git_head"]
    json.dump(ck._clean(out), open(os.path.join(OUT, "timing_het82.json"), "w"), indent=1)
    return out


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "timing":
        main_timing()
    elif len(sys.argv) >= 6 and sys.argv[1] == "run":
        us = json.load(open(os.path.join(OUT, "timing_het82.json")))["us_per_step"]
        main_pair(float(sys.argv[2]), sys.argv[3], int(sys.argv[4]), us, int(sys.argv[5]), sys.argv[6] if len(sys.argv) > 6 else None)
    else:
        raise SystemExit(__doc__)
