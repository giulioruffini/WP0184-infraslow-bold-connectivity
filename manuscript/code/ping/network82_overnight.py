"""Overnight exploratory ensembles (overnight_release.md, Kaiti 4ee5e0b): NMM1 ENIGMA82, zero noise, compensation
alpha = 1 (homogeneous reference p0 - G m0 k_i), optional 5-HT2A input shift p_ref,i = p0 + beta rho_i, RK4 at 0.5 and
0.25 ms, 2100 s, windows [100,1100) and [1100,2100) s.

Kernel: a copy of network82_rk4.rk4_chunk (classical RK4, coupling at all four stages, identical PING/SL fields via the
frozen network82_het drifts) that additionally computes, at every accepted step, the derived quadratic SL rate
r1 + kappa_i |z|^2 + Re(g20_i z^2) and the sigmoid-curvature sensitivity, and filters all four rates with the existing
5-Hz Butterworth at the integration cadence. The added channels never feed back. Quadratic-channel filters start at
r0_i + correction(z_i(0)) (the first-order channel's r0_i convention plus the correction at the exact initial z).
Coefficients follow quadratic_recovery_protocol.md at each region's own equilibrium and critical vectors with the
declared Hopf quadratic state vectors (network82_quad_recovery.coefficients).

Setup: node reductions at p_ref,i (network82_het.node_reduction, frozen); below-Hopf reference nodes are allowed (no
radius square root); the initial state uses the baseline isolated radius R0 and the released phase/radius draw at every
beta, reconstructed about each regional equilibrium; beta = 0 reproduces network82_het.setup/initial_conditions(alpha=1).
Frozen modules are imported, never modified.
"""
import csv, json, os, time, resource, hashlib
import numpy as np
from numba import njit
import network82_het as h
import network82_rk4 as rk
import network82_rk4_run as rr
import network82_auto as au
import network82_pilot as pl
import network82_quad_recovery as qr
from network82_auto import nk, nfd, nc, ck, sn, sha, _steps, STORE_Z, BURN, WIN, NAME

HERE = au.HERE
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(HERE)))
LEVELS = {"h0p5ms": dict(dt_s=5e-4, store_r=5e-4), "h0p25ms": dict(dt_s=2.5e-4, store_r=5e-4)}
CHANNELS = ("PING", "SL1", "SLq", "SLsig")
OUT = os.path.join(au.NOTES, "2026-10-15_klaus_autonomous82", "rk4", "overnight")
DIRS = dict(out=OUT, archive=os.path.join(OUT, "archive"), scratch=os.path.join(au.ne.CACHE, "rk4_82_overnight_scratch"))
RELEASE = os.path.join(au.NOTES, "2026-10-16_kaiti_recovery_plan", "overnight_release.md")
SEQUENCE = os.path.join(au.NOTES, "2026-10-16_kaiti_recovery_plan", "sequence.md")
PET = os.path.join(ROOT, "references", "receptor_maps_hansen2022", "5HT2a_cimbi_hc29_beliveau.csv")
CROSSWALK = os.path.join(HERE, "receptor_crosswalk_scale033.csv")
LABELS = os.path.join(ROOT, "manuscript", "code", "data", "sc_enigma82", "strucLabels_with_sctx.csv")
BETA_H = 0.19455155693743184
GSTAR = au.GS["Gstar"]
HOMOG_ICS = tuple(range(402, 410))
GRID = dict(G=(0.0, 1.0, 3.0), beta=(0.0, 0.8, 1.6), ics=(402, 403, 404))


# ------------------------------------------------------------------ receptor map --------------
def receptor_map():
    """Standardized 5-HT2A map on the 68 cortical ENIGMA82 regions (population SD), zero on the 14 subcortical."""
    raw = np.loadtxt(PET, delimiter=",")
    rows = list(csv.DictReader(open(CROSSWALK)))
    names = open(LABELS).read().strip().split(",")
    if raw.shape != (83,) or not np.all(np.isfinite(raw)) or len(rows) != 82 or [r["enigma_label"] for r in rows] != names:
        raise RuntimeError("receptor map inputs malformed")
    idx = np.array([int(r["scale033_index"]) for r in rows]); mask = np.array([r["structure"] == "cortex" for r in rows])
    if len(set(idx)) != 82 or mask.sum() != 68:
        raise RuntimeError("crosswalk malformed")
    mapped = raw[idx]; rho = np.zeros(82)
    rho[mask] = (mapped[mask] - mapped[mask].mean()) / mapped[mask].std(ddof=0)
    return rho


def map_pins():
    return dict(pet=sha(PET), crosswalk=sha(CROSSWALK), labels=sha(LABELS))


# ------------------------------------------------------------------ setup ---------------------
def setup(gfac, bfac):
    """alpha = 1 compensation at G = gfac G*, reference inputs p0 + beta rho_i with beta = bfac beta_H."""
    G = gfac * GSTAR
    R, net0, rcsr, prov = au.setup(G)
    W = net0["W"]
    rho = receptor_map() if bfac != 0 else np.zeros(W.shape[0])
    par = au.PAR + bfac * BETA_H * rho
    if bfac == 0:
        par = np.full(W.shape[0], au.PAR)
    net = nfd.make_network(NAME, W, G, np.full(W.shape[0], au.M_POOLED), par)
    Rs = [h.node_reduction(R, float(p_)) for p_ in par]
    for S in Rs:
        if not (np.all(np.isfinite(S["x0"])) and S["rest_per_s"] < 0):
            raise RuntimeError("nonfinite equilibrium or unstable remaining spectrum")
    return R, Rs, net, rcsr, prov, dict(G=G, gfac=gfac, bfac=bfac, beta=bfac * BETA_H, par=par.tolist(),
                                        growth_per_s=[S["lam"].real for S in Rs], below_hopf=[i for i, S in enumerate(Rs) if not S["lam"].real > 0])


def initial_conditions(R, Rs, net, ic):
    """Baseline radius R0 = r_iso(R) and the released draw at every beta; PING at the quadratic reconstruction of each
    regional reduction (equals network82_het.initial_conditions when every Rs[i] is the baseline reduction)."""
    base = nk.initial_conditions(R, net, ic)
    N = net["N"]; ph = np.array(base["phases"]); rad = np.array(base["radii_over_R"]); R0 = h.r_iso(R)
    z = np.array([rad[i] * R0 * np.exp(1j * ph[i]) for i in range(N)])
    x = np.array([nk.quad_reconstruct(Rs[i], z[i:i + 1])[0] for i in range(N)])
    return dict(x=x, z=z.copy(), phases=base["phases"], radii_over_R=base["radii_over_R"], R_cycle=[R0] * N, R0_baseline=R0)


# ------------------------------------------------------------------ kernel --------------------
@njit(cache=True)
def rk4_chunk4(X, Z, par, ts, dt, nsteps, k0, rp, ci, wv, G, m, port, gain, lam, c1, pb, a0, dq, r0, g1, kq, gq, ks, gs,
               x0, pr, pim, coef, fst, er, ez, out_r, out_zp, out_zc, kb, kw, ke, wsum, rmin, rmax, nneg, rhi, nhigh):
    """network82_rk4.rk4_chunk with two added observation channels (quadratic SL and sigmoid-only sensitivity)."""
    N, n = X.shape
    f = np.empty(n); a = np.empty(N); src = np.empty(N)
    K1 = np.empty((N, n)); K2 = np.empty((N, n)); K3 = np.empty((N, n)); K4 = np.empty((N, n)); XP = np.empty((N, n))
    z1 = np.empty(N, np.complex128); z2 = np.empty(N, np.complex128); z3 = np.empty(N, np.complex128)
    z4 = np.empty(N, np.complex128); ZP = np.empty(N, np.complex128)
    comp = np.empty(4); last = np.empty((4, N))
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
        h._sl_drift(Z, lam, c1, pb, a0, dq, rp, ci, wv, G, m, z1, src)
        for i in range(N):
            ZP[i] = Z[i] + h2 * z1[i]
        h._sl_drift(ZP, lam, c1, pb, a0, dq, rp, ci, wv, G, m, z2, src)
        for i in range(N):
            ZP[i] = Z[i] + h2 * z2[i]
        h._sl_drift(ZP, lam, c1, pb, a0, dq, rp, ci, wv, G, m, z3, src)
        for i in range(N):
            ZP[i] = Z[i] + dt * z3[i]
        h._sl_drift(ZP, lam, c1, pb, a0, dq, rp, ci, wv, G, m, z4, src)
        for i in range(N):
            Z[i] = Z[i] + h6 * (z1[i] + 2.0 * z2[i] + 2.0 * z3[i] + z4[i])
            if not (np.isfinite(Z[i].real) and np.isfinite(Z[i].imag)):
                return 1, nr, nz
        retained = step >= kb and step < ke
        w = 0 if step < kw else 1
        for i in range(N):
            zz = Z[i]; az = zz.real * zz.real + zz.imag * zz.imag; z2r = (zz * zz)
            comp[0] = nk._rate(1, X[i])
            comp[1] = r0[i] + 2.0 * (g1[i] * zz).real
            comp[2] = comp[1] + kq[i] * az + (gq[i] * z2r).real
            comp[3] = comp[1] + ks[i] * az + (gs[i] * z2r).real
            for c in range(4):
                last[c, i] = nk._biquad(coef, fst[c, i], comp[c])
            if retained:
                for c in range(4):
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
                for c in range(4):
                    out_r[c, i, nr] = last[c, i]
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


def run4(R, Rs, net, rcsr, dt_s, burn_s, win_s, init, store_r, store_z=STORE_Z, sink=None, chunk=200_000):
    """network82_rk4.run_rk4 with four filtered rate channels."""
    N, n = net["N"], R["n"]
    nburn, nwin, er, ez = (_steps(x, dt_s) for x in (burn_s, win_s, store_r, store_z))
    nsteps = nburn + 2 * nwin
    if nburn % er or nwin % er or nburn % ez or nwin % ez:
        raise ValueError("burn-in and windows must be whole storage intervals")
    X = np.array(init["x"], float).reshape(N, n).copy(); Z = np.array(init["z"], complex).reshape(N).copy()
    rp, ci, wv = rcsr
    m = np.array(net["m"], float); par = np.array(net["par"], float); A = h.arrays(Rs)
    co = qr.coefficients(R, Rs)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt_s)
    init_rate = nfd.rate_observation(net, X)
    z0 = Z.copy()
    cq = co["kappa"] * np.abs(z0) ** 2 + np.real(co["g20"] * z0 ** 2)
    cs_ = co["kappa_sig"] * np.abs(z0) ** 2 + np.real(co["g20_sig"] * z0 ** 2)
    finit = np.stack([init_rate, A["r0"], A["r0"] + cq, A["r0"] + cs_])
    fst = np.zeros((4, N, 2))
    for c in range(4):
        for i in range(N):
            fst[c, i] = nc.filter_init(coef, finit[c, i])
    nr_tot, nz_tot = nsteps // er, nsteps // ez
    mem = None
    if sink is None:
        mem = dict(r=np.empty((4, N, nr_tot)), zp=np.empty((N, nz_tot), complex), zc=np.empty((N, nz_tot), complex))
        def sink(kind, start, block):
            mem[kind][..., start:start + block.shape[-1]] = block
    cmax = max(chunk // er, 1) * er
    cmax = (cmax // ez) * ez if cmax >= ez else ez
    br_ = np.empty((4, N, cmax // er)); bzp = np.empty((N, cmax // ez), complex); bzc = np.empty((N, cmax // ez), complex)
    wsum = np.zeros((2, 2, N)); rmin = np.full((4, N), np.inf); rmax = np.full((4, N), -np.inf); nneg = np.zeros((4, N), np.int64)
    nhigh = np.zeros((4, N), np.int64)
    k = 0; ir = 0; iz = 0
    while k < nsteps:
        mm = min(cmax, nsteps - k)
        st, nr, nz = rk4_chunk4(X, Z, par, R["ts"], dt_s, mm, k, rp, ci, wv, net["G"], m, nfd.SPEC[h.NAME]["port"],
                                nfd.SPEC[h.NAME]["port_gain"], A["lam"], A["c1"], A["pb"], A["a0"], A["dq"], A["r0"], A["g1"],
                                co["kappa"], co["g20"], co["kappa_sig"], co["g20_sig"],
                                A["x0"], A["pr"], A["pim"], coef, fst, er, ez, br_, bzp, bzc, nburn, nburn + nwin, nsteps,
                                wsum, rmin, rmax, nneg, float(sn._RMAX), nhigh)
        if st:
            raise FloatingPointError(f"guard failed ({st}) in chunk at step {k}")
        sink("r", ir, br_[:, :, :nr]); sink("zp", iz, bzp[:, :nz]); sink("zc", iz, bzc[:, :nz])
        ir += nr; iz += nz; k += mm
    return dict(mem=mem, n_rate=ir, n_modal=iz, window_sender_means=(wsum / nwin), raw_rate_min=rmin, raw_rate_max=rmax,
                raw_negative_count=nneg, raw_above_max_count=nhigh, rate_max_bound=float(sn._RMAX), n_window_steps=nwin,
                filter_coef=coef, filter_init={c: finit[j].tolist() for j, c in enumerate(CHANNELS)}, final=dict(x=X.copy(), z=Z.copy()),
                coefficients=co)


# ------------------------------------------------------------------ identity, pins ------------
def cond_tag(gfac, bfac):
    return f"G{gfac:g}_b{bfac:g}".replace(".", "p")


def tag(gfac, bfac, level, ic):
    return f"ovn82_{NAME}_a1_{cond_tag(gfac, bfac)}_ic{ic}_{level}"


def raw_paths(gfac, bfac, level, ic, dirs=DIRS):
    return {k: os.path.join(dirs["scratch"], f"{tag(gfac, bfac, level, ic)}_{k}.npy") for k in ("r", "zp", "zc")}


def sidecar_path(gfac, bfac, level, ic, dirs=DIRS):
    return os.path.join(dirs["archive"], tag(gfac, bfac, level, ic) + "_sidecar.json")


def archive_paths(gfac, bfac, level, ic, dirs=DIRS):
    b = os.path.join(dirs["archive"], tag(gfac, bfac, level, ic))
    return b + "_archive.npz", b + "_archive.json", b + "_retention.json"


def sources():
    s = pl.sources()
    for f in ("network82_overnight.py", "network82_quad_recovery.py"):
        s[f] = sha(os.path.join(HERE, f))
    return s


def pins():
    p = rr.pins(); p["sources"] = sources()
    p["inputs"].update(overnight_release=sha(RELEASE) if os.path.exists(RELEASE) else None, sequence=sha(SEQUENCE), **{f"map_{k}": v for k, v in map_pins().items()})
    return p


def check_pins(launch):
    now = pins()
    bad = [f"{g}/{k}" for g in ("sources", "inputs", "setup") for k in sorted(set(now[g]) | set(launch.get(g, {}))) if now[g].get(k) != launch.get(g, {}).get(k)]
    if bad:
        raise RuntimeError(f"pinned sources, inputs or setup changed since launch: {bad}")


def identity(gfac, bfac, level, ic, burn=BURN, win=WIN):
    L = LEVELS[level]
    return dict(model=NAME, alpha=1.0, G_over_Gstar=gfac, beta_over_beta_H=bfac, beta_H=BETA_H, G=gfac * GSTAR, p0=au.PAR, m=au.M_POOLED, ic=ic, level=level,
                dt_s=L["dt_s"], filter_cadence_s=L["dt_s"], store_rate_s=L["store_r"], store_modal_s=STORE_Z, burn_s=burn, window_s=win,
                channels=list(CHANNELS), sc_sha256=au.n82.SC_SHA256, labels_sha256=au.n82.LABELS_SHA256, map=map_pins() if bfac else None)


def expected_arrays(level, burn=BURN, win=WIN, N=82):
    T = burn + 2 * win
    return dict(r=([4, N, _steps(T, LEVELS[level]["store_r"])], "float64"), zp=([N, _steps(T, STORE_Z)], "complex128"), zc=([N, _steps(T, STORE_Z)], "complex128"))


def raw_bytes(level, burn=BURN, win=WIN):
    return sum(int(np.prod(s)) * (8 if d == "float64" else 16) for s, d in expected_arrays(level, burn, win).values())


# ------------------------------------------------------------------ integration ---------------
def integrate(gfac, bfac, level, ic, launch, dirs=DIRS, burn=BURN, win=WIN):
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    arr, side = raw_paths(gfac, bfac, level, ic, dirs), sidecar_path(gfac, bfac, level, ic, dirs)
    if any(os.path.exists(p) for p in list(arr.values()) + [side] + list(archive_paths(gfac, bfac, level, ic, dirs))):
        raise RuntimeError(f"refusing to overwrite {tag(gfac, bfac, level, ic)}")
    check_pins(launch)
    L = LEVELS[level]
    R, Rs, net, rcsr, prov, info = setup(gfac, bfac)
    init = initial_conditions(R, Rs, net, ic)
    ident = identity(gfac, bfac, level, ic, burn, win)
    shapes = {k: v[0] for k, v in expected_arrays(level, burn, win, net["N"]).items()}
    t0 = time.time()
    try:
        mm = {k: np.lib.format.open_memmap(arr[k], "w+", np.float64 if k == "r" else np.complex128, tuple(shapes[k])) for k in arr}
        def sink(kind, start, block):
            mm[kind][..., start:start + block.shape[-1]] = block
        o = run4(R, Rs, net, rcsr, L["dt_s"], burn, win, init, L["store_r"], STORE_Z, sink)
        for v in mm.values():
            v.flush()
        del mm
    except Exception as e:
        json.dump(ck._clean(dict(tag=tag(gfac, bfac, level, ic), status="failed", error=repr(e), identity=ident, launch=launch, elapsed_s=time.time() - t0,
                                 allocated_bytes=sum(os.path.getsize(p) for p in arr.values() if os.path.exists(p)), note="partial arrays kept; not valid data")), open(side, "w"), indent=1)
        raise
    co = o["coefficients"]
    caches = {k: dict(path=os.path.relpath(p, HERE), sha256=sha(p), bytes=os.path.getsize(p)) for k, p in arr.items()}
    meta = dict(tag=tag(gfac, bfac, level, ic), status="complete", identity=ident, launch=launch, structure=prov, setup=info, wall_s=time.time() - t0, caches=caches,
                reduction=h.reduction_record(R, Rs, net), shapes=shapes, filter_coefficients=np.asarray(o["filter_coef"]).tolist(),
                coefficients=dict(kappa=co["kappa"].tolist(), kappa_sig=co["kappa_sig"].tolist(), g20=[[c.real, c.imag] for c in co["g20"]], g20_sig=[[c.real, c.imag] for c in co["g20_sig"]]),
                initial=dict(x=np.asarray(init["x"]).tolist(), z=[[c.real, c.imag] for c in init["z"]], phases=init["phases"], radii_over_R=init["radii_over_R"], R0_baseline=init["R0_baseline"]),
                window_sender_means=dict(PING=o["window_sender_means"][:, 0].tolist(), SL=o["window_sender_means"][:, 1].tolist()),
                raw_rate_min=o["raw_rate_min"].tolist(), raw_rate_max=o["raw_rate_max"].tolist(), raw_negative_count=o["raw_negative_count"].tolist(),
                raw_above_max_count=o["raw_above_max_count"].tolist(), rate_max_bound=o["rate_max_bound"], filter_initialization=o["filter_init"],
                final_state=dict(x=o["final"]["x"].tolist(), z=[[c.real, c.imag] for c in o["final"]["z"]]), peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    json.dump(ck._clean(meta), open(side, "w"), indent=1, allow_nan=False)
    return meta


def open_raw(gfac, bfac, level, ic, dirs=DIRS, burn=BURN, win=WIN, block=1_000_000, check_hash=True):
    arr, side = raw_paths(gfac, bfac, level, ic, dirs), sidecar_path(gfac, bfac, level, ic, dirs)
    meta = json.load(open(side))
    if meta.get("status") != "complete":
        raise RuntimeError(f"{meta['tag']}: status {meta.get('status')!r}")
    check_pins(meta["launch"])
    if not au._same(meta["identity"], identity(gfac, bfac, level, ic, burn, win)):
        raise RuntimeError(f"{meta['tag']}: identity differs")
    if not np.array_equal(np.array(meta["filter_coefficients"]), nc.butter2_lowpass(nc.AA_CUTOFF_HZ, LEVELS[level]["dt_s"])):
        raise RuntimeError(f"{meta['tag']}: filter coefficients differ")
    R, Rs, net, _, _, _ = setup(gfac, bfac)
    init = initial_conditions(R, Rs, net, ic)
    if not (np.array_equal(np.array(meta["initial"]["x"]), init["x"]) and np.array_equal(np.array([complex(*c) for c in meta["initial"]["z"]]), init["z"])):
        raise RuntimeError(f"{meta['tag']}: initial state differs")
    out = {}
    for k, (shape, dtype) in expected_arrays(level, burn, win, net["N"]).items():
        p = arr[k]; c = meta["caches"][k]
        if meta["shapes"][k] != shape or os.path.getsize(p) != c["bytes"] or (check_hash and sha(p) != c["sha256"]):
            raise RuntimeError(f"{meta['tag']}: {k} shape, size or hash mismatch")
        a = np.load(p, mmap_mode="r")
        if list(a.shape) != shape or str(a.dtype) != dtype:
            raise RuntimeError(f"{meta['tag']}: {k} malformed")
        if check_hash:
            for s0 in range(0, a.shape[-1], block):
                if not np.all(np.isfinite(a[..., s0:s0 + block])):
                    raise RuntimeError(f"{meta['tag']}: {k} not finite near sample {s0}")
        out[k] = a
    return out, meta, (R, Rs, net)


# ------------------------------------------------------------------ extraction ----------------
SECOND_KEEP = ("F1|", "F2|", "var|", "C05|", "speclog|", "speccar|")


def extract_record(paths_, meta, R, Rs, net, burn=BURN, win=WIN):
    """Two calls of the frozen-equivalent network82_pilot.extract: (PING, SL1) with both modal coordinates, then
    (SLq, SLsig) as rate channels only (their keys renamed; modal and phase outputs of the second call dropped). The
    memory maps are reopened per call so pages touched by the first call are unmapped. Baseline R0 for phases."""
    N = net["N"]; Rb = [R] * N
    fi = meta["filter_initialization"]
    def mmaps():
        return {k: np.load(p, mmap_mode="r") for k, p in paths_.items()}
    a = mmaps()
    A1, S1 = pl.extract(a["r"][0:2], a["zp"], a["zc"], LEVELS[meta["identity"]["level"]]["dt_s"], LEVELS[meta["identity"]["level"]]["store_r"],
                        dict(PING=fi["PING"], SL=fi["SL1"]), R, Rb, net, burn, win)
    del a
    a = mmaps()
    A2, S2 = pl.extract(a["r"][2:4], a["zc"], a["zc"], LEVELS[meta["identity"]["level"]]["dt_s"], LEVELS[meta["identity"]["level"]]["store_r"],
                        dict(PING=fi["SLq"], SL=fi["SLsig"]), R, Rb, net, burn, win)
    del a
    ren = lambda k: k.replace("|PING|", "|SLq|").replace("|SL|", "|SLsig|") if (k.startswith(SECOND_KEEP)) else None
    A = {k.replace("|SL|", "|SL1|"): v for k, v in A1.items()}
    for k, v in A2.items():
        if k.startswith(SECOND_KEEP):
            A[ren(k)] = v
    def rk_(d, old, new):
        return {k.replace(f"/{old}/", f"/{new}/"): v for k, v in d.items()}
    S = dict(S1)
    S["rows"] = {**rk_(S1["rows"], "SL", "SL1"), **rk_(rk_(S2["rows"], "SL", "SLsig"), "PING", "SLq")}
    S["norm_means"] = {**{k.replace("SL/", "SL1/"): v for k, v in S1["norm_means"].items()}, **{k.replace("PING/", "SLq/").replace("SL/", "SLsig/"): v for k, v in S2["norm_means"].items()}}
    S["failures"] = S1["failures"] + [dict(f, arm={"PING": "SLq", "SL": "SLsig"}[f["arm"]]) for f in S2["failures"]]
    for w in S["stats"]:
        arms = S1["stats"][w]["arms"]
        S["stats"][w] = dict(S1["stats"][w], arms=dict(PING=arms["PING"], SL1=arms["SL"], SLq=S2["stats"][w]["arms"]["PING"], SLsig=S2["stats"][w]["arms"]["SL"]))
    S["phases"] = dict(PING=S1["phases"]["PING"], SL=S1["phases"]["SL"])
    return A, S


def recipe_check(paths_, meta, R, Rs, net, burn=BURN, win=WIN):
    """Saved-grid recovery recipe (1-ms z, 1-ms correction filter, native SL1) against the native-filtered quadratic and
    sigmoid-only channels of this record: band discrepancy amplitude per region and window (rate)."""
    co = qr.coefficients(R, Rs); a = {k: np.load(p, mmap_mode="r") for k, p in paths_.items()}
    z0 = np.array([complex(*c) for c in meta["initial"]["z"]])
    T1 = a["zc"].shape[1]; t, Wn, _ = au.grid(T1, 1e-3, burn, win)
    out = {}
    for name, ch in (("full", 2), ("sigmoid_only", 3)):
        k_, g_ = qr.variant(co, name)
        recon = np.asarray(a["r"][1, :, 1::2]) + qr.correction(np.asarray(a["zc"]), z0, k_, g_, 1e-3)
        native = np.asarray(a["r"][ch, :, 1::2])
        out[name] = {w: dict(discrepancy_amp=[nfu_band(recon[i][wm] - native[i][wm]) for i in range(net["N"])],
                             native_amp=[nfu_band(native[i][wm]) for i in range(net["N"])]) for w, wm in Wn.items()}
    del a
    out["note"] = "check of the saved-grid recipe in this condition; not a retroactive certificate for the common-input record"
    return out


def nfu_band(y):
    return float(au.nfu.band_amp(y, 1e-3))


# ------------------------------------------------------------------ archive ---------------------
def write_archive(gfac, bfac, level, ic, A, S, meta, dirs=DIRS, extra=None):
    npz, js, _ = archive_paths(gfac, bfac, level, ic, dirs)
    if os.path.exists(npz) or os.path.exists(js):
        raise RuntimeError("refusing to overwrite archive")
    np.savez(npz, **A)
    Sc = json.loads(json.dumps(ck._clean(S), allow_nan=False))
    man = dict(tag=tag(gfac, bfac, level, ic), identity=meta["identity"], summaries=Sc, summaries_sha256=hashlib.sha256(json.dumps(Sc, sort_keys=True).encode()).hexdigest(),
               sidecar=dict(path=os.path.relpath(sidecar_path(gfac, bfac, level, ic, dirs), HERE), sha256=sha(sidecar_path(gfac, bfac, level, ic, dirs))),
               raw=meta["caches"], arrays={k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in A.items()}, npz_sha256=sha(npz),
               schema="network82_pilot SCHEMA_NOTE; arms PING, SL1 (with modal/phase), SLq, SLsig (rate channels)", extra=ck._clean(extra) if extra else None,
               not_reconstructable=pl.NOT_RECONSTRUCTABLE, sources=sources())
    json.dump(man, open(js, "w"), indent=1, allow_nan=False)
    return man


def expected_keys(level, burn=BURN, win=WIN):
    k1 = {k.replace("|SL|", "|SL1|") for k in pl.expected_keys(level, burn, win)}
    k2 = {k.replace("|PING|", "|SLq|").replace("|SL|", "|SLsig|") for k in pl.expected_keys(level, burn, win) if k.startswith(SECOND_KEEP)}
    return k1 | k2


def load_archive(gfac, bfac, level, ic, dirs=DIRS, burn=BURN, win=WIN, check_launch=True):
    npz, js, _ = archive_paths(gfac, bfac, level, ic, dirs)
    man = json.load(open(js)); want = tag(gfac, bfac, level, ic)
    if man.get("tag") != want or not au._same(man["identity"], identity(gfac, bfac, level, ic, burn, win)):
        raise RuntimeError(f"archive identity {man.get('tag')} is not {want}")
    sp = sidecar_path(gfac, bfac, level, ic, dirs)
    if not os.path.exists(sp) or sha(sp) != man["sidecar"]["sha256"]:
        raise RuntimeError(f"{want}: sidecar changed or missing")
    side = json.load(open(sp))
    if check_launch:
        check_pins(side["launch"])
    if hashlib.sha256(json.dumps(man["summaries"], sort_keys=True).encode()).hexdigest() != man["summaries_sha256"] or sha(npz) != man["npz_sha256"]:
        raise RuntimeError(f"{want}: manifest or archive hash mismatch")
    A = dict(np.load(npz)); exp = expected_keys(level, burn, win)
    if set(A) != exp:
        raise RuntimeError(f"{want}: schema mismatch (missing {sorted(exp - set(A))[:4]}, extra {sorted(set(A) - exp)[:4]})")
    shp, grids = pl.expected_shapes(level, burn, win)
    for k, v in A.items():
        base = k.replace("|SL1|", "|SL|").replace("|SLq|", "|PING|").replace("|SLsig|", "|SL|")
        sh_, dt_ = shp[base]
        if tuple(v.shape) != sh_ or str(v.dtype) != dt_:
            raise RuntimeError(f"{want}: {k} has {v.shape} {v.dtype}, protocol expects {sh_} {dt_}")
        kind = k.split("|")[0]
        if kind == "phaseplv":
            a_, w = k.split("|")[1:]
            inv = ~np.array(man["summaries"]["phases"][{"SL1": "SL"}.get(a_, a_)][w]["phase_valid"], bool); allowed = inv[:, None] | inv[None, :]
            if not np.array_equal(np.isnan(v), allowed) or not np.all(np.isfinite(v[~allowed])):
                raise RuntimeError(f"{want}: {k} NaN pattern or non-finite entries")
        elif kind in ("speclog", "speccar"):
            em = np.broadcast_to(pl._empty_bins(A["spec_log_edges"] if kind == "speclog" else A["spec_carrier_edges"], win=win), v.shape)
            if not np.array_equal(np.isnan(v), em) or not np.all(np.isfinite(v[~em])):
                raise RuntimeError(f"{want}: {k} NaN pattern or non-finite bins")
        elif not np.all(np.isfinite(v)):
            raise RuntimeError(f"{want}: {k} not finite")
    for k, g in grids.items():
        if not np.array_equal(A[k], g):
            raise RuntimeError(f"{want}: {k} differs from the protocol grid")
    return A, man


def retire_raw(gfac, bfac, level, ic, meta, dirs=DIRS):
    _, _, ret = archive_paths(gfac, bfac, level, ic, dirs); paths_ = raw_paths(gfac, bfac, level, ic, dirs)
    for k, p in paths_.items():
        if not os.path.exists(p) or os.path.getsize(p) != meta["caches"][k]["bytes"] or sha(p) != meta["caches"][k]["sha256"]:
            raise RuntimeError(f"raw {k} missing or hash mismatch; nothing deleted")
    rec = dict(tag=tag(gfac, bfac, level, ic), raw={k: dict(c, deleted=False) for k, c in meta["caches"].items()}, archive_validated=True, status="deleting", t=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    json.dump(rec, open(ret, "w"), indent=1)
    for k, p in paths_.items():
        os.remove(p); rec["raw"][k]["deleted"] = True; json.dump(rec, open(ret, "w"), indent=1)
    rec["status"] = "retired"; json.dump(rec, open(ret, "w"), indent=1)
    return rec


# ------------------------------------------------------------------ one record, one pair -----
def _rss():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def record_job(gfac, bfac, level, ic, launch, dirs, burn, win, rss_cap, recipe=False):
    acc = dict(cond=cond_tag(gfac, bfac), level=level, ic=ic, status="ok", integration_s=None, extraction_s=None, archive_s=None, retire_s=None)
    def done(**kw):
        acc.update(kw); acc["peak_rss_GB"] = _rss(); return acc
    try:
        meta = integrate(gfac, bfac, level, ic, launch, dirs, burn, win)
    except Exception as e:
        side = sidecar_path(gfac, bfac, level, ic, dirs)
        return done(status="integration_failed", error=repr(e), integration_s=json.load(open(side)).get("elapsed_s") if os.path.exists(side) else None)
    acc["integration_s"] = meta["wall_s"]
    if int(np.sum(meta["raw_negative_count"]) + np.sum(meta["raw_above_max_count"])):
        return done(status="physical_range_failure")
    t1 = time.time()
    try:
        _, m, (R, Rs, net) = open_raw(gfac, bfac, level, ic, dirs, burn, win)
        A, S = extract_record(raw_paths(gfac, bfac, level, ic, dirs), m, R, Rs, net, burn, win)
        extra = dict(recipe_check=recipe_check(raw_paths(gfac, bfac, level, ic, dirs), m, R, Rs, net, burn, win)) if recipe else None
    except Exception as e:
        return done(status="extraction_failed", error=repr(e), extraction_s=time.time() - t1)
    acc["extraction_s"] = time.time() - t1
    if _rss() > rss_cap:
        return done(status="rss_cap_exceeded")
    if S["failures"]:
        return done(status="normalization_failure", failures=S["failures"][:5])
    t2 = time.time()
    try:
        write_archive(gfac, bfac, level, ic, A, S, meta, dirs, extra); load_archive(gfac, bfac, level, ic, dirs, burn, win)
    except Exception as e:
        return done(status="archive_failed", error=repr(e), archive_s=time.time() - t2)
    acc["archive_s"] = time.time() - t2
    if _rss() > rss_cap:
        return done(status="rss_cap_exceeded")
    t3 = time.time()
    try:
        retire_raw(gfac, bfac, level, ic, meta, dirs)
    except Exception as e:
        return done(status="retirement_failed", error=repr(e), retire_s=time.time() - t3)
    return done(retire_s=time.time() - t3)


def pair_job(args):
    """Both steps of one (condition, IC): 0.5 ms then 0.25 ms; the second is skipped if the first fails.
    Returns accounting compatible with network82_pilot.run_queue (summed stage times)."""
    gfac, bfac, ic, launch, dirs, burn, win, rss_cap = args[:8]
    recipe = (gfac, bfac, ic) == (3.0, 0.0, 402)
    recs = []
    for level in ("h0p5ms", "h0p25ms"):
        a = record_job(gfac, bfac, level, ic, launch, dirs, burn, win, rss_cap, recipe=recipe and level == "h0p5ms")
        recs.append(a)
        if a["status"] != "ok":
            break
    out = dict(level=cond_tag(gfac, bfac), ic=ic, status="ok" if all(r_["status"] == "ok" for r_ in recs) and len(recs) == 2 else next(r_["status"] for r_ in recs if r_["status"] != "ok"),
               records=recs, peak_rss_GB=max(r_["peak_rss_GB"] for r_ in recs))
    for k in pl.COST_KEYS:
        vals = [r_.get(k) for r_ in recs]
        out[k] = sum(v for v in vals if v is not None)
    return out


def campaign_order():
    js = [(3.0, 0.0, ic) for ic in HOMOG_ICS]
    for g in GRID["G"]:
        for b in GRID["beta"]:
            if (g, b) == (3.0, 0.0):
                continue
            for ic in GRID["ics"]:
                js.append((g, b, ic))
    return js
