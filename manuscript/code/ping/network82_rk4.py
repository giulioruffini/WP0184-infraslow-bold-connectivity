"""Classical RK4 preflight for the partial-compensation 82-region PING versus derived SL comparison.

Specification: notes/2026-10-15_kaiti_autonomous82/rk4_preflight_protocol.md (901611d). Only the integration scheme
changes: the fields, per-node parameters and reductions, coupling, first-order SL rate, initial conditions, 5-Hz
filter (coefficients recomputed for the step), storage grids, sender quadrature and accumulators are those of
network82_het (frozen, imported unchanged). PING and SL recompute their transmitted signal and coupling at all four
stages. No production launch is implemented here; the preflight writes only to notes/.../rk4/.

    ../.venv/bin/python network82_rk4.py preflight      # DOP853 and isolated-SL checks, then 82-region timing
"""
import json, os, sys, time, hashlib, resource
import numpy as np
from numba import njit
import network82_het as h
import network82_auto as au
from network82_auto import nk, nfd, nc, ck, sn, sha, _steps, STORE_Z, BURN, WIN

HERE = au.HERE
OUT = os.path.join(au.NOTES, "2026-10-15_klaus_autonomous82", "rk4")
PROTOCOL = os.path.join(au.NOTES, "2026-10-15_kaiti_autonomous82", "rk4_preflight_protocol.md")
LEVELS = {"coarse": dict(dt_s=5e-5, store_r=1e-3), "fine": dict(dt_s=2.5e-5, store_r=5e-4)}
ALPHA, GTAG, IC = 0.0, "G3star", 401


# ------------------------------------------------------------------ kernel --------------------
@njit(cache=True)
def rk4_chunk(X, Z, par, ts, dt, nsteps, k0, rp, ci, wv, G, m, port, gain, lam, c1, pb, a0, dq, r0, g1,
              x0, pr, pim, coef, fst, er, ez, out_r, out_zp, out_zc, kb, kw, ke, wsum, rmin, rmax, nneg, rhi, nhigh):
    """network82_het.het_chunk with classical RK4 in place of Heun; observation code identical."""
    N, n = X.shape
    f = np.empty(n); a = np.empty(N); src = np.empty(N)
    K1 = np.empty((N, n)); K2 = np.empty((N, n)); K3 = np.empty((N, n)); K4 = np.empty((N, n)); XP = np.empty((N, n))
    z1 = np.empty(N, np.complex128); z2 = np.empty(N, np.complex128); z3 = np.empty(N, np.complex128)
    z4 = np.empty(N, np.complex128); ZP = np.empty(N, np.complex128)
    comp = np.empty(2); last = np.empty((2, N))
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


def run_rk4(R, Rs, net, rcsr, dt_s, burn_s, win_s, init, store_r, store_z=STORE_Z, sink=None, chunk=200_000, kernel=None):
    """network82_het.run_het with the RK4 kernel (or a given kernel with the same signature)."""
    kernel = kernel or rk4_chunk
    N, n = net["N"], R["n"]
    nburn, nwin, er, ez = (_steps(x, dt_s) for x in (burn_s, win_s, store_r, store_z))
    nsteps = nburn + 2 * nwin
    if nburn % er or nwin % er or nburn % ez or nwin % ez:
        raise ValueError("burn-in and windows must be whole storage intervals")
    X = np.array(init["x"], float).reshape(N, n).copy(); Z = np.array(init["z"], complex).reshape(N).copy()
    rp, ci, wv = rcsr
    m = np.array(net["m"], float); par = np.array(net["par"], float); A = h.arrays(Rs)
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
        st, nr, nz = kernel(X, Z, par, R["ts"], dt_s, mm, k, rp, ci, wv, net["G"], m, nfd.SPEC[h.NAME]["port"],
                            nfd.SPEC[h.NAME]["port_gain"], A["lam"], A["c1"], A["pb"], A["a0"], A["dq"], A["r0"], A["g1"],
                            A["x0"], A["pr"], A["pim"], coef, fst, er, ez, br_, bzp, bzc, nburn, nburn + nwin, nsteps,
                            wsum, rmin, rmax, nneg, float(sn._RMAX), nhigh)
        if st:
            raise FloatingPointError(f"guard failed ({st}) in chunk at step {k}")
        sink("r", ir, br_[:, :, :nr]); sink("zp", iz, bzp[:, :nz]); sink("zc", iz, bzc[:, :nz])
        ir += nr; iz += nz; k += mm
    return dict(mem=mem, n_rate=ir, n_modal=iz, window_sender_means=(wsum / nwin), raw_rate_min=rmin, raw_rate_max=rmax,
                raw_negative_count=nneg, raw_above_max_count=nhigh, rate_max_bound=float(sn._RMAX), n_window_steps=nwin,
                filter_coef=coef, filter_init=dict(PING=init_rate.tolist(), SL=A["r0"].tolist()), final=dict(x=X.copy(), z=Z.copy()))


# ------------------------------------------------------------------ scales and subnetwork ----
DEGENERATE = 1e-8


def state_scales(R, Rs, ntheta=256):
    """Fixed component scales declared before any DOP853 error is observed: PING component k of node i,
    max(|x*_ik|, max over the reconstructed isolated orbit of |x_ik(theta) - x*_ik|); SL, R_iso,i for Re and Im.
    A PING component whose scale is below DEGENERATE times the node's largest scale vanishes at x* and on the isolated
    orbit (the input port, driven only by coupling); it is excluded from normalized errors and reported in absolute
    terms beside the largest magnitude it reaches."""
    th = np.linspace(0, 2 * np.pi, ntheta, endpoint=False)
    sx = []
    for S in Rs:
        orb = nk.quad_reconstruct(S, h.r_iso(S) * np.exp(1j * th))
        sx.append(np.maximum(np.abs(S["x0"]), np.max(np.abs(orb - S["x0"][None, :]), axis=0)))
    return np.array(sx), np.array([h.r_iso(S) for S in Rs])


def three_nodes(net):
    """Declared subnetwork: the region of largest degree k_i and its two largest-weight neighbors."""
    W = net["W"]; i0 = int(np.argmax(W.sum(1)))
    nb = [int(j) for j in np.argsort(-W[i0]) if j != i0][:2]
    return [i0] + nb


def subnetwork(R, Rs, net, init, idx):
    W = net["W"][np.ix_(idx, idx)]
    sub = nfd.make_network(h.NAME, W, net["G"], np.array(net["m"])[idx], np.array(net["par"])[idx])
    return sub, [Rs[i] for i in idx], au.csr(W), dict(x=np.array(init["x"])[idx], z=np.array(init["z"])[idx])


# ------------------------------------------------------------------ checks --------------------
def isolated_sl_check(R, Rs, net, rcsr, init, dt_s, T=10.0):
    """G = 0, every SL on its exact cycle: z(t) = R_i exp(i (phi_i + w_i t)), w_i = Im lam_i + Im c1_i R_i^2.
    Errors over the 1-ms modal record."""
    net0 = dict(net, G=0.0)
    R_i = np.array([h.r_iso(S) for S in Rs]); ph = np.angle(np.array(init["z"]))
    w = np.array([S["lam"].imag + S["c1"].imag * h.r_iso(S) ** 2 for S in Rs])
    z0 = R_i * np.exp(1j * ph)
    o = run_rk4(R, Rs, net0, rcsr, dt_s, T / 2, T / 4, dict(x=init["x"], z=z0), 1e-3)
    zc = o["mem"]["zc"]; t = 1e-3 * np.arange(1, zc.shape[1] + 1)
    exact = R_i[:, None] * np.exp(1j * (ph[:, None] + w[:, None] * t[None, :]))
    rad = np.abs(np.abs(zc) / R_i[:, None] - 1); phe = np.abs(np.angle(zc * np.conj(exact)))
    return dict(dt_s=dt_s, T_s=T, max_rel_radius_error=float(rad.max()), max_phase_error_rad=float(phe.max()),
                end_rel_radius_error=float(rad[:, -1].max()), end_phase_error_rad=float(phe[:, -1].max()),
                pass_radius=bool(rad.max() < 1e-6), pass_phase=bool(phe.max() < 1e-6))


def _states_rk4(R, Rs, net, rcsr, init, dt_s, T, every_s=1e-3):
    """Full states at every_s by repeated whole-chunk kernel calls (chunk invariance makes this the same path)."""
    N, n = net["N"], R["n"]; A = h.arrays(Rs); rp, ci, wv = rcsr
    X = np.array(init["x"], float).copy(); Z = np.array(init["z"], complex).copy()
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt_s); fst = np.zeros((2, N, 2)); big = 10**12
    k = _steps(every_s, dt_s); nout = _steps(T, every_s); xs = np.empty((nout, N, n)); zs = np.empty((nout, N), complex)
    for j in range(nout):
        st = rk4_chunk(X, Z, np.array(net["par"], float), R["ts"], dt_s, k, j * k, rp, ci, wv, net["G"], np.array(net["m"], float),
                       5, 325.0, A["lam"], A["c1"], A["pb"], A["a0"], A["dq"], A["r0"], A["g1"], A["x0"], A["pr"], A["pim"], coef, fst,
                       big, big, np.empty((2, N, 1)), np.empty((N, 1), complex), np.empty((N, 1), complex), big, big, big,
                       np.zeros((2, 2, N)), np.full((2, N), np.inf), np.full((2, N), -np.inf), np.zeros((2, N), np.int64), 5.0,
                       np.zeros((2, N), np.int64))
        if st[0]:
            raise FloatingPointError("guard")
        xs[j] = X; zs[j] = Z
    return xs, zs


def dop853_check(R, Rs, net, rcsr, init, T=10.0, rtol=1e-11):
    """Three-node coupled PING and SL over T s: RK4 at both steps against DOP853 (rtol, atol = rtol x declared scale)."""
    from scipy.integrate import solve_ivp
    idx = three_nodes(net)
    sub, Rs3, rc3, ini = subnetwork(R, Rs, net, init, idx)
    N, n = sub["N"], R["n"]; A = h.arrays(Rs3); rp, ci, wv = rc3
    par = np.array(sub["par"], float); m = np.array(sub["m"], float)
    sx, sz = state_scales(R, Rs3)
    scale = np.concatenate([sx.ravel(), sz, sz])
    degen = np.concatenate([(sx < DEGENERATE * sx.max(1, keepdims=True)).ravel(), np.zeros(2 * N, bool)])
    atol = rtol * np.where(degen, 1.0, scale)            # degenerate components: absolute tolerance rtol
    f = np.empty(n); a = np.empty(N); src = np.empty(N); FX = np.empty((N, n)); FZ = np.empty(N, complex)
    def fun(t, y):
        X = y[:N * n].reshape(N, n); Z = y[N * n:N * n + N] + 1j * y[N * n + N:]
        h._ping_drift(X, par, R["ts"], rp, ci, wv, sub["G"], m, 5, 325.0, FX, f, a)
        h._sl_drift(Z, A["lam"], A["c1"], A["pb"], A["a0"], A["dq"], rp, ci, wv, sub["G"], m, FZ, src)
        return np.concatenate([FX.ravel(), FZ.real, FZ.imag])
    y0 = np.concatenate([np.ravel(ini["x"]), np.real(ini["z"]), np.imag(ini["z"])])
    te = 1e-3 * np.arange(1, _steps(T, 1e-3) + 1)
    t0 = time.time()
    sol = solve_ivp(fun, (0, T), y0, method="DOP853", rtol=rtol, atol=atol, t_eval=te)
    ref_s = time.time() - t0
    if not sol.success:
        raise RuntimeError(sol.message)
    ref = sol.y.T
    out = dict(nodes=idx, labels_index_note="indices into the 82-region SC order", T_s=T, rtol=rtol,
               scales=dict(ping=sx.tolist(), sl=sz.tolist(), rule=state_scales.__doc__.split("\n", 1)[1].strip(),
                           degenerate_components=[[int(i // n), int(i % n)] for i in np.flatnonzero(degen[:N * n])], atol=atol.tolist()),
               dop853=dict(nfev=int(sol.nfev), wall_s=ref_s), rk4={})
    for lv, L in LEVELS.items():
        xs, zs = _states_rk4(R, Rs3, sub, rc3, ini, L["dt_s"], T)
        y = np.concatenate([xs.reshape(len(te), -1), zs.real, zs.imag], axis=1)
        ea = y - ref; e = (ea / scale[None, :])[:, ~degen]
        nx = int((~degen[:N * n]).sum())
        out["rk4"][lv] = dict(dt_s=L["dt_s"], rms_normalized=float(np.sqrt(np.mean(e ** 2))), max_normalized=float(np.max(np.abs(e))),
                              rms_normalized_ping=float(np.sqrt(np.mean(e[:, :nx] ** 2))), rms_normalized_sl=float(np.sqrt(np.mean(e[:, nx:] ** 2))),
                              max_normalized_ping=float(np.max(np.abs(e[:, :nx]))), max_normalized_sl=float(np.max(np.abs(e[:, nx:]))),
                              max_abs_ping=float(np.max(np.abs(ea[:, :N * n]))), max_abs_sl=float(np.max(np.abs(ea[:, N * n:]))),
                              degenerate_max_abs_error=float(np.max(np.abs(ea[:, degen]))) if degen.any() else None,
                              degenerate_max_abs_reference=float(np.max(np.abs(ref[:, degen]))) if degen.any() else None,
                              rms_normalized_at_1s=[float(np.sqrt(np.mean(e[j - 1] ** 2))) for j in range(1000, len(te) + 1, 1000)],
                              review_required=bool(np.sqrt(np.mean(e ** 2)) > 1e-5))
    return out


def stability_margin(R, Rs):
    """Largest |eigenvalue| of each node's isolated Jacobian at x*_i (per second) times each step; RK4 real-axis bound 2.785."""
    node = R["pt"]["node"]
    mx = max(float(np.max(np.abs(np.linalg.eigvals(node["jac"](S["x0"], S["par"]) / R["ts"])))) for S in Rs)
    return dict(max_abs_eig_per_s=mx, **{f"h_lambda_{lv}": mx * L["dt_s"] for lv, L in LEVELS.items()})


def timing(R, Rs, net, rcsr, init, seconds=1.0):
    out = {}
    for lv, L in LEVELS.items():
        t0 = time.time(); run_rk4(R, Rs, net, rcsr, L["dt_s"], 0.002, 0.001, init, L["store_r"]); comp = time.time() - t0
        t0 = time.time(); o = run_rk4(R, Rs, net, rcsr, L["dt_s"], seconds / 2, seconds / 4, init, L["store_r"]); wall = time.time() - t0
        us = wall / _steps(seconds, L["dt_s"]) * 1e6
        nfull = _steps(BURN + 2 * WIN, L["dt_s"])
        out[lv] = dict(dt_s=L["dt_s"], compile_and_warm_s=comp, wall_s=wall, us_per_step=us, projected_full_run_h=us * 1e-6 * nfull / 3600,
                       finite=bool(np.all(np.isfinite(o["mem"]["r"]))), raw_rate_min=float(o["raw_rate_min"].min()),
                       raw_rate_max=float(o["raw_rate_max"].max()),
                       array_GB=(2 * 82 * _steps(BURN + 2 * WIN, L["store_r"]) * 8 + 2 * 82 * _steps(BURN + 2 * WIN, STORE_Z) * 16) / 1e9)
    return out


def pins():
    s = h.sources(); s["network82_rk4.py"] = sha(os.path.join(HERE, "network82_rk4.py"))
    return dict(sources=s, rk4_protocol=sha(PROTOCOL), setup={f"a{ALPHA:g}/{GTAG}/ic{IC}": h.setup_pin(ALPHA, GTAG, IC)})


def preflight():
    os.makedirs(OUT, exist_ok=True)
    t_all = time.time()
    p0 = pins(); json.dump(p0, open(os.path.join(OUT, "pins_before.json"), "w"), indent=1)
    R, Rs, net, rcsr, _ = h.setup(au.GS[GTAG], ALPHA)
    init = h.initial_conditions(R, Rs, net, IC)
    rec = dict(protocol=os.path.relpath(PROTOCOL, HERE), pins=p0, levels=LEVELS, stability=stability_margin(R, Rs))
    sx, sz = state_scales(R, Rs)
    rec["scales_82"] = dict(ping=sx.tolist(), sl=sz.tolist())
    t0 = time.time(); rec["isolated_sl"] = [isolated_sl_check(R, Rs, net, rcsr, init, L["dt_s"]) for L in LEVELS.values()]
    rec["isolated_sl_wall_s"] = time.time() - t0
    t0 = time.time(); rec["dop853_three_node"] = dop853_check(R, Rs, net, rcsr, init); rec["dop853_wall_s"] = time.time() - t0
    t0 = time.time(); rec["timing_82"] = timing(R, Rs, net, rcsr, init); rec["timing_wall_s"] = time.time() - t0
    p1 = pins(); rec["pins_unchanged"] = p1 == p0
    rec["computation_wall_s"] = time.time() - t_all
    rec["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    rec["git_head"] = au.launch_record()["git_head"]
    json.dump(ck._clean(rec), open(os.path.join(OUT, "preflight_rk4.json"), "w"), indent=1)
    return rec


if __name__ == "__main__":
    if len(sys.argv) == 2 and sys.argv[1] == "preflight":
        r = preflight()
        print(json.dumps(ck._clean({k: r[k] for k in ("stability", "isolated_sl", "timing_82", "pins_unchanged", "computation_wall_s")}), indent=1))
        print(json.dumps(ck._clean({k: v for k, v in r["dop853_three_node"].items() if k != "scales"}), indent=1))
    else:
        raise SystemExit(__doc__)
