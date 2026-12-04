"""T14 (Kaiti's notes/2026-10-21_kaiti_q2/approval_and_reduction_handoff.md, e18ae32): the first-order Stuart-Landau network at the
inherited PING+ point (alpha 1, beta/beta_H -1.5, G 324.0117481858343, no noise, no delay, 0.25-ms RK4) and its first- and second-order
physical rate/drive observations on the SAME reduced trajectory. Prepared, not released.

Expansion point and coordinates (declared). Each region i is expanded about its isolated equilibrium x*_i at its compensated input
p_i = I + beta rho_i (alpha = 1; the r1_stage3 chart). With the accelerated field F_i(x) = k f(x, p_i) and the accelerated port
b = k B_GAIN e_5, the native network is dx_i/dt = F_i(x_i) + b G sum_j W_ij (S(x_j) - m). In the modal chart
x_i = x*_i + q_i z_i + conj(q_i z_i) + h11 |z_i|^2 + Re(h20 z_i^2) + ..., with q_i, p_i the continued critical right/left vectors at p_i
(|q| = 1, the largest component real positive, p^H q = 1) and h11, h20, c1 the Hopf-frozen normal-form coefficients (r1_core.hopf_coefficients),
the first-order SL network is

    dz_i/dt = lambda_i z_i + c1 |z_i|^2 z_i + pb_i G sum_j W_ij (r*_j + 2 Re(g1_j z_j) - m),   pb_i = p_i^H b,  g1_j = a_j . q_j

(first order in the transmitted physical rate; the constant G sum_j W_ij (r*_j - m) is retained; the local cubic term is the Hopf-frozen
c1). Observations on one trajectory z(t):

    order 1:  r_j = r*_j + 2 Re(g1_j z_j)
    order 2:  r_j = r*_j + 2 Re(g1_j z_j) + s11_j |z_j|^2 + Re(g20_j z_j^2)       (normal_form.rate_coefficients at x*_j with h11, h20)

and, for each order, the delivered incoming C_i = G sum_j W_ij (r_j - m), drive X_i = 270 r_i + p_i + C_i, the 5-Hz filtered rate
and incoming signal at 0.5 ms, the modal envelope |z_i| at 1 ms, and the T13 analysis (r1_delay.analyze_record_fit_delay, r1_q2.slow_spectra).
Initial state: the z of the native T13 initial state (r1_stage3.initial_state draws), whose quadratic reconstruction IS the native x0.

    ../.venv/bin/python r1_t14.py check     # coefficient, projection, kernel and observation checks (checks.json)
    ../.venv/bin/python r1_t14.py plan      # the two-trajectory queue (queue.json)
    ../.venv/bin/python r1_t14.py fixture   # short end-to-end trajectory with both observations (fixture.json)
    ../.venv/bin/python r1_t14.py run <release-commit>
    ../.venv/bin/python r1_t14.py record <case.json>
"""
import glob, json, os, subprocess, sys, time, traceback
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nodes, normal_form as nf, network_compare as nk, noise_compare as nc
import r1_core as rc, r1_observe as ro, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_delay as rd, r1_variants as rv, r1_fc_score_saved as fs
import r1_q2 as q2

BLOCK = "t14"; OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_t14"); SCRATCH = os.path.join(rc.SCRATCH, "fit_t14")
SPEC = "e18ae32"; SPEC_NOTE = "notes/2026-10-21_kaiti_q2/approval_and_reduction_handoff.md"
HOURS_CEILING = 2.0; RSS_CEILING_GB = 40.0; RECORD_S_EST = 1500.0; ORDERS = (1, 2)
FIXTURE = os.environ.get("T14_FIXTURE")
if FIXTURE:
    OUT = FIXTURE; SCRATCH = os.path.join(FIXTURE, "scratch")


# ------------------------------------------------------------------ coefficients ---------------------------------------
def coefficients(S, ch):
    """Per-region SL coefficients and observation coefficients at the chart's expansion points, with provenance residuals."""
    P = S["parent"]; net = S["net"]; hc = S["hc"]; N = net["N"]; I_init = ch["I_init"]; b = np.zeros(rc.N_STATE); b[rc.PORT] = rc.K * rc.B_GAIN
    out = dict(lam=np.zeros(N, complex), c1=np.full(N, complex(hc["c1"])), pb=np.zeros(N, complex), rstar=np.zeros(N), g1=np.zeros(N, complex), s11=np.zeros(N), g20=np.zeros(N, complex),
               x_star=ch["x_star"].copy(), q=ch["q"].copy(), p=ch["p"].copy(), a=np.zeros((N, rc.N_STATE)), rest=np.zeros(N))
    res = dict(eig=0.0, left=0.0, pq=0.0, chart_identity=True)
    acc = rc.accelerated()
    for i in range(N):
        lp = rc.local_point(float(I_init[i]), hc["x_H"])
        if not (np.array_equal(lp["x"], ch["x_star"][i]) and np.array_equal(lp["q"], ch["q"][i]) and np.array_equal(lp["p"], ch["p"][i]) and lp["lam"] == ch["lam"][i]):
            res["chart_identity"] = False
        J = acc["jac"](lp["x"], float(I_init[i])); q = lp["q"]; p = lp["p"]
        res["eig"] = max(res["eig"], float(np.linalg.norm(J @ q - lp["lam"] * q))); res["left"] = max(res["left"], float(np.linalg.norm(J.T @ p - np.conj(lp["lam"]) * p)))
        res["pq"] = max(res["pq"], float(abs(np.vdot(p, q) - 1)))
        rcf = nf.rate_coefficients(nodes.NMM1, lp["x"], dict(q=q, h11=hc["h11"], h20=hc["h20"]))["P2"]
        out["lam"][i] = lp["lam"]; out["pb"][i] = np.vdot(p, b); out["rstar"][i] = lp["r"]; out["g1"][i] = rcf["g1"]; out["s11"][i] = float(np.real(rcf["s11"])); out["g20"][i] = rcf["g20"]
        out["a"][i] = lp["a"]; out["rest"][i] = lp["rest"]
        if abs(rcf["r"] - lp["r"]) > 1e-15 or abs(rcf["g1"] - lp["a"] @ q) > 1e-12:
            raise RuntimeError("rate coefficients disagree with the local point")
    out["residuals"] = res
    out["provenance"] = ("x*, q, p, lambda: r1_core.local_point at p_i = I + beta rho_i (the r1_stage3 chart, accelerated spectrum); h11, h20, c1: r1_core.hopf_coefficients "
                         "(Hopf-frozen, c1 accelerated); g1, s11, g20: normal_form.rate_coefficients(P2) at x*_i with those h11, h20; pb = p^H (k B_GAIN e_5)")
    return out


def coeff_sha(C):
    return s3.sha_arr(np.concatenate([np.asarray(C[k]).view(float).ravel() if np.iscomplexobj(C[k]) else np.asarray(C[k], float).ravel() for k in ("lam", "c1", "pb", "rstar", "g1", "s11", "g20")]))


# ------------------------------------------------------------------ kernel -------------------------------------------
@njit(cache=True)
def _sl_drift(Z, lam, c1, pb, rstar, g1, rp, ci, wv, G, m, out, src):
    N = Z.size
    for j in range(N):
        src[j] = rstar[j] + 2.0 * (g1[j] * Z[j]).real - m[j]
    for i in range(N):
        v = 0.0
        for q in range(rp[i], rp[i + 1]):
            v += wv[q] * src[ci[q]]
        zz = Z[i]
        out[i] = lam[i] * zz + c1[i] * (zz.real * zz.real + zz.imag * zz.imag) * zz + pb[i] * (G * v)


@njit(cache=True)
def sl_chunk(Z, lam, c1, pb, rstar, g1, rp, ci, wv, G, m, dt, nsteps, outz):
    """RK4 of the first-order SL network; the post-step z of every step in outz (N, nsteps). Returns 1 on a nonfinite state."""
    N = Z.size; K1 = np.empty(N, np.complex128); K2 = np.empty(N, np.complex128); K3 = np.empty(N, np.complex128); K4 = np.empty(N, np.complex128)
    ZP = np.empty(N, np.complex128); src = np.empty(N); h2 = 0.5 * dt; h6 = dt / 6.0
    for s in range(nsteps):
        _sl_drift(Z, lam, c1, pb, rstar, g1, rp, ci, wv, G, m, K1, src)
        for i in range(N):
            ZP[i] = Z[i] + h2 * K1[i]
        _sl_drift(ZP, lam, c1, pb, rstar, g1, rp, ci, wv, G, m, K2, src)
        for i in range(N):
            ZP[i] = Z[i] + h2 * K2[i]
        _sl_drift(ZP, lam, c1, pb, rstar, g1, rp, ci, wv, G, m, K3, src)
        for i in range(N):
            ZP[i] = Z[i] + dt * K3[i]
        _sl_drift(ZP, lam, c1, pb, rstar, g1, rp, ci, wv, G, m, K4, src)
        for i in range(N):
            Z[i] = Z[i] + h6 * (K1[i] + 2.0 * K2[i] + 2.0 * K3[i] + K4[i])
            if not (np.isfinite(Z[i].real) and np.isfinite(Z[i].imag)):
                return 1
            outz[i, s] = Z[i]
    return 0


@njit(cache=True)
def observe_chunk(Zb, order, rstar, g1, s11, g20, rp, ci, wv, G, m, par, coef, fst, fc, er, ez, k0, wlo, whi,
                  out_r, out_c, out_zp, out_raw, usum, usq, umin, umax, rmin, rmax, nneg, nhigh, rmax_bound):
    """Observation of one order on a block of post-step z (N, nb), sample k0 + s of the record; same storage and accumulators as the
    native kernels (5-Hz biquad of the rate and of C = G W (r - m), 0.5-ms and 1-ms decimation, window input sums, extrema)."""
    N, nb = Zb.shape; r = np.empty(N); nr = 0; nz = 0; nwin = wlo.size
    for s in range(nb):
        sloc = k0 + s
        for j in range(N):
            zz = Zb[j, s]; r[j] = rstar[j] + 2.0 * (g1[j] * zz).real
            if order == 2:
                r[j] += s11[j] * (zz.real * zz.real + zz.imag * zz.imag) + (g20[j] * zz * zz).real
        for i in range(N):
            v = 0.0
            for q in range(rp[i], rp[i + 1]):
                v += wv[q] * (r[ci[q]] - m[ci[q]])
            Ci = G * v; lr = nk._biquad(coef, fst[i], r[i]); lc = nk._biquad(coef, fc[i], Ci)
            if r[i] < rmin[i]:
                rmin[i] = r[i]
            if r[i] > rmax[i]:
                rmax[i] = r[i]
            if r[i] < 0.0:
                nneg[i] += 1
            if r[i] > rmax_bound:
                nhigh[i] += 1
            uu = par[i] + Ci
            for ww in range(nwin):
                if sloc >= wlo[ww] and sloc < whi[ww]:
                    usum[ww, i] += uu; usq[ww, i] += uu * uu
                    if uu < umin[ww, i]:
                        umin[ww, i] = uu
                    if uu > umax[ww, i]:
                        umax[ww, i] = uu
            out_raw[i, s] = r[i]
            if (sloc + 1) % er == 0:
                out_r[i, nr] = lr; out_c[i, nr] = lc
            if (sloc + 1) % ez == 0:
                out_zp[i, nz] = Zb[i, s]
        if (sloc + 1) % er == 0:
            nr += 1
        if (sloc + 1) % ez == 0:
            nz += 1
    return nr, nz


# ------------------------------------------------------------------ driver ---------------------------------------------
class ZScratch:
    def __init__(self, root, cid, N, n):
        os.makedirs(root, exist_ok=True); self.path = os.path.join(root, f"{cid}_z.dat")
        if os.path.exists(self.path):
            raise FileExistsError(self.path)
        self.map = np.memmap(self.path, dtype=np.complex128, mode="w+", shape=(N, n))


def integrate(C, z0, G, m, net_csr, dt, n_total, zs, chunk=40_000, log=None):
    Z = np.array(z0, complex).copy(); rp, ci, wv = net_csr; mv = np.broadcast_to(np.asarray(m, float), Z.shape).copy(); buf = np.empty((Z.size, chunk), np.complex128); s = 0; t0 = time.time()
    while s < n_total:
        mm = min(chunk, n_total - s)
        if sl_chunk(Z, C["lam"], C["c1"], C["pb"], C["rstar"], C["g1"], rp, ci, wv, float(G), mv, dt, mm, buf):
            raise FloatingPointError(f"nonfinite SL state in the chunk starting at step {s}")
        zs.map[:, s:s + mm] = buf[:, :mm]; s += mm
        if log is not None and (s // chunk) % 1000 == 0:
            log(f"integration {s * dt:.0f} s, {time.time() - t0:.0f} s wall")
    zs.map.flush()
    return Z


def observe(C, zmap, order, p, G, m, net_csr, dt, windows, sc, chunk=40_000):
    """Fill one Q2Scratch (r, zp, raw, c) with the order-`order` observation of the stored trajectory; return the run dict the T13
    analysis expects."""
    N, n = zmap.shape; rp, ci, wv = net_csr; mv = np.broadcast_to(np.asarray(m, float), (N,)).copy(); coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
    z0 = np.asarray(zmap[:, 0]); r_init = C["rstar"] + 2 * np.real(C["g1"] * z0) + ((C["s11"] * np.abs(z0) ** 2 + np.real(C["g20"] * z0 ** 2)) if order == 2 else 0.0)
    fst = np.array([nc.filter_init(coef, r_init[i]) for i in range(N)]); c_init = G * (np.asarray(net_csr_dense(net_csr, N)) @ (r_init - mv)); fc = np.array([nc.filter_init(coef, c_init[i]) for i in range(N)])
    er = rc.steps(rc.STORE_R, dt); ez = rc.steps(rc.STORE_Z, dt); wlo, whi = rc.window_steps(windows, dt); nwn = len(windows)
    acc = dict(usum=np.zeros((nwn, N)), usq=np.zeros((nwn, N)), umin=np.full((nwn, N), np.inf), umax=np.full((nwn, N), -np.inf), rmin=np.full(N, np.inf), rmax=np.full(N, -np.inf),
               nneg=np.zeros(N, np.int64), nhigh=np.zeros(N, np.int64))
    br = np.empty((N, chunk // er)); bc = np.empty((N, chunk // er)); bz = np.empty((N, chunk // ez), complex); bw = np.empty((N, chunk)); pos = dict(r=0, zp=0, raw=0, c=0); s = 0
    if chunk % ez or chunk % er:
        raise ValueError("chunk must be a whole number of storage intervals")
    while s < n:
        mm = min(chunk, n - s); Zb = np.ascontiguousarray(zmap[:, s:s + mm])
        nr, nz = observe_chunk(Zb, order, C["rstar"], C["g1"], C["s11"], C["g20"], rp, ci, wv, float(G), mv, np.asarray(p, float), coef, fst, fc, er, ez, s, wlo, whi,
                               br, bc, bz, bw, acc["usum"], acc["usq"], acc["umin"], acc["umax"], acc["rmin"], acc["rmax"], acc["nneg"], acc["nhigh"], float(nodes.R_MAX))
        sc.sink("r", pos["r"], br[:, :nr]); sc.sink("c", pos["c"], bc[:, :nr]); sc.sink("zp", pos["zp"], bz[:, :nz]); sc.sink("raw", pos["raw"], bw[:, :mm])
        pos["r"] += nr; pos["c"] += nr; pos["zp"] += nz; pos["raw"] += mm; s += mm
    acc["pvmin"] = acc["rmin"].copy(); acc["pvmax"] = acc["rmax"].copy()          # the SL has no PV population: the PV counters repeat the P2 rate
    sc.flush()
    zf = np.asarray(zmap[:, n - 1]); hc_h11, hc_h20 = C["h11"], C["h20"]
    xf = C["x_star"] + 2 * np.real(C["q"] * zf[:, None]) + np.real(hc_h11)[None, :] * (np.abs(zf) ** 2)[:, None] + np.real(hc_h20[None, :] * (zf ** 2)[:, None])
    return dict(acc=acc, filter_init=r_init, filter_final=fst, fc_init=c_init, fc_final=fc, final=xf, counts=pos, n_steps=n)


def net_csr_dense(net_csr, N):
    rp, ci, wv = net_csr; W = np.zeros((N, N))
    for i in range(N):
        W[i, ci[rp[i]:rp[i + 1]]] = wv[rp[i]:rp[i + 1]]
    return W


def t14_cases(S=None):
    S = s3.setup() if S is None else S; cases, S, ch, ics = q2.q2_cases(S); C = coefficients(S, ch); out = []
    for c in [c for c in cases if c["filter"]["arm"] == "native"]:
        cc = json.loads(json.dumps(c, default=str)); cc["id"] = c["id"].replace("q2native", "t14sl1"); cc.update(variant="t14sl1", variant_desc="first-order SL network (two physical observation orders on one trajectory)",
                                                                                                   release=None, spec=SPEC, spec_note=SPEC_NOTE, task="T14", filter=None, coeff_sha=coeff_sha(C),
                                                                                                   native_comparator=dict(id=c["id"], archive=os.path.relpath(os.path.join(q2.OUT, "records", c["id"] + ".npz"), rc.ROOT)),
                                                                                                   observation_orders=list(ORDERS), status="ok")
        out.append(cc)
    return out, S, ch, ics, C


def record_main(case_path):
    threads = rs.enforce_threads(); c = json.load(open(case_path)); cid = c["id"]
    os.makedirs(os.path.join(OUT, "results"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True); res_path = os.path.join(OUT, "results", cid + ".json")
    def log(msg):
        with open(os.path.join(OUT, "logs", cid + ".progress"), "a") as fh:
            fh.write(time.strftime("%H:%M:%S ") + msg + "\n")
    t_all = time.time(); zs = None; out = dict(status="failed", id=cid)
    try:
        S = s3.setup(); N = S["net"]["N"]; p0 = s3b.pins(); p0["manuscript/code/ping/r1_t14.py"] = rc.sha(os.path.abspath(__file__))
        S, ch, ics = s3b.setup_auto(float(c["beta_over_H"]), (int(c["ic"]),), S=S); x0, z0, _, _ = ics[c["ic"]]; P = S["parent"]
        p = rv.inputs_general(P["I"], c["alpha"], float(c["beta_over_H"]), c["G"], P["m"], S["net"])["p"]; G = c["G"]; m = P["m"]
        if s3.sha_arr(x0) != c["x0_sha"] or s3.chart_sha(ch) != c["chart_sha"] or s3.sha_arr(p) != c["p_sha"]:
            raise RuntimeError("initial state, chart or input differs from the case")
        C = coefficients(S, ch); C["h11"] = S["hc"]["h11"]; C["h20"] = S["hc"]["h20"]
        if coeff_sha(C) != c["coeff_sha"] or not C["residuals"]["chart_identity"]:
            raise RuntimeError("SL coefficients differ from the case")
        dt = c["dt"]; n = rc.steps(c["T"], dt); csr = S["net"]["csr"]
        zs = ZScratch(SCRATCH, cid, N, n); t0 = time.time(); zf = integrate(C, z0, G, m, csr, dt, n, zs, log=log); run_s = time.time() - t0; log(f"integration done {run_s:.0f} s")
        zs.map._mmap.close(); del zs.map                                      # unmapped between phases; reopened read-only for each observation order
        rows = {}
        for order in ORDERS:
            oid = f"{cid}_o{order}"; sc = q2.Q2Scratch(SCRATCH, oid, N, dt, c["T"]); t0 = time.time()
            zmap = np.memmap(zs.path, dtype=np.complex128, mode="r", shape=(N, n))
            run = observe(C, zmap, order, p, G, m, csr, dt, [tuple(w) for w in c["windows"]] + [tuple(c["norm"])], sc); run["c_last"] = np.zeros(N)
            zmap._mmap.close(); del zmap
            co = dict(c, id=oid, observation_order=order)
            res = rd.analyze_record_fit_delay(S, co, sc, run, p, G, m); sp = q2.slow_spectra(S, co, sc, p, G, m)
            srcs = sc.sources(); arrays = s3.archive_auto(res, run, srcs); nb = arrays["coef"].shape[4]
            expected = s3.expected_schema_auto(N, len(c["windows"]), nb, int(arrays["crossing_times"].size)); expected["raw_sources"] = {"shape": [len(srcs), 1], "dtype": "float64"}
            extra = dict(bandpow=sp["bandpow"], xpow=sp["xpow"], env_bandpow=sp["env_bandpow"], env_coef=sp["env_coef"], env_power=sp["env_power"], env_mean=sp["env_mean"], z_final=zf.view(float).reshape(N, 2).copy())
            for kk, vv in extra.items():
                arrays[kk] = vv; expected[kk] = {"shape": list(vv.shape), "dtype": str(vv.dtype)}
            ident = dict(case=oid, release=c["release"], block=f"fit_{BLOCK}", x0_sha=c["x0_sha"], chart_sha=c.get("chart_sha"), setting=None, variant=c.get("variant"), W_sha=c.get("W_sha"))
            meta = dict(case=co, pins=p0, threads=threads, raw_sources=srcs, carrier_reasons=res["carrier_reason_text"], bold_reasons=res["bold_reason"], mu_eff=res["mu_eff"],
                        coefficients=dict(provenance=C["provenance"], residuals=C["residuals"], coeff_sha=c["coeff_sha"]),
                        note="SL trajectory observed at physical order %d; zp is z itself; the PV counters repeat the P2 rate; 'final' is the quadratic chart reconstruction of the final z" % order)
            emeta = dict(case=co, pins=p0); st = dict(alloc=0); base, rec = s3.save_record(OUT, oid, arrays, expected, ident, meta, emeta, srcs, st)
            rs.retire(base, ident, expected, emeta, scratch_root=rc.SCRATCH)
            rows[order] = dict(analysis_s=time.time() - t0, npz_sha256=rec["npz_sha256"], archive_bytes=st["alloc"], physical_ok=int(np.sum(arrays["physical_ok"])), bold_unassessed=int(np.sum(arrays["bold_status"] == 2)),
                               negative_rate_samples=int(run["acc"]["nneg"].sum())); log(f"order {order} done {rows[order]['analysis_s']:.0f} s")
        os.remove(zs.path)
        out = dict(status="ok", id=cid, run_s=run_s, orders=rows, wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(), z_final_abs_median=float(np.median(np.abs(zf))), threads=threads)
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(),
                   scratch_kept=sorted(glob.glob(os.path.join(SCRATCH, cid + "*.dat"))))
    with open(res_path, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "traceback"}, default=str))
    sys.exit(0 if out["status"] == "ok" else 1)


# ------------------------------------------------------------------ checks ---------------------------------------------
def native_drift(X, par, G, m, W):
    """Accelerated native network drift (r1_core convention): k f(x_i, p_i) + k B_GAIN G sum_j W_ij (S(x_j) - m) at the port."""
    import sampler_nb as sn
    N = X.shape[0]; a = np.array([nk._sender(1, X[j]) for j in range(N)]); out = np.empty_like(X); f = np.empty(X.shape[1])
    for i in range(N):
        sn.rhs1(X[i], par[i], f); out[i] = rc.K * f
    out[:, rc.PORT] += rc.K * rc.B_GAIN * G * (W @ (a - m))
    return out


def checks_main():
    cases, S, ch, ics, C = t14_cases(); C["h11"] = S["hc"]["h11"]; C["h20"] = S["hc"]["h20"]; N = S["net"]["N"]; W = np.asarray(S["net"]["W"], float); P = S["parent"]; m = np.full(N, P["m"])
    G = q2.G_Q2; p = rv.inputs_general(P["I"], 1, q2.BOV_Q2, G, P["m"], S["net"])["p"]; dt = s3b.DT; out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, checks={})
    # 1. coefficient provenance
    out["checks"]["coefficients"] = dict(residuals=C["residuals"], p_equals_chart_input_bitwise=bool(np.array_equal(p, ch["I_init"])), lam_real_min=float(C["lam"].real.min()), lam_real_max=float(C["lam"].real.max()),
                                         f_hz_min=float(C["lam"].imag.min() / (2 * np.pi)), f_hz_max=float(C["lam"].imag.max() / (2 * np.pi)), c1=[float(C["c1"][0].real), float(C["c1"][0].imag)],
                                         pb_abs_min=float(np.abs(C["pb"]).min()), pb_abs_max=float(np.abs(C["pb"]).max()), rest_max=float(C["rest"].max()),
                                         pass_=bool(C["residuals"]["chart_identity"] and C["residuals"]["eig"] < 1e-8 and C["residuals"]["left"] < 1e-8 and C["residuals"]["pq"] < 1e-12 and np.array_equal(p, ch["I_init"])))
    # 2. projected native drift: at x = x* + 2 Re(q eps u), p^H F_net(x) - SL drift(eps u) = O(eps^2) for every region (the constant network term is exact at eps = 0)
    rng = np.random.default_rng(14); u = (rng.standard_normal(N) + 1j * rng.standard_normal(N)) / np.sqrt(2); rows = []
    for eps in (0.0, 1e-4, 1e-3, 1e-2):
        z = eps * u; X = C["x_star"] + 2 * np.real(C["q"] * z[:, None]); Fn = native_drift(X, p, G, m, W); proj = np.array([np.vdot(C["p"][i], Fn[i]) for i in range(N)])
        src = C["rstar"] + 2 * np.real(C["g1"] * z) - m; sl = C["lam"] * z + C["c1"] * np.abs(z) ** 2 * z + C["pb"] * G * (W @ src)
        rows.append(dict(eps=eps, max_abs_diff=float(np.max(np.abs(proj - sl))), max_abs_sl=float(np.max(np.abs(sl)))))
    ratios = [rows[k + 1]["max_abs_diff"] / rows[k]["max_abs_diff"] for k in (1, 2)]
    out["checks"]["projected_native_drift"] = dict(rows=rows, diff_ratio_per_decade=ratios, pass_=bool(rows[0]["max_abs_diff"] < 1e-9 * max(1, rows[0]["max_abs_sl"]) and all(80 < r < 120 for r in ratios)))
    # 3. initial states: the native x0 is the quadratic chart reconstruction of the case z0 (bitwise), and p^H (x0 - x*) - z0 is the quadratic residual
    ic_rows = {}
    for c in cases:
        x0, z0, _, _ = ics[c["ic"]]; xr = C["x_star"] + 2 * np.real(C["q"] * z0[:, None]) + np.real(S["hc"]["h11"])[None, :] * (np.abs(z0) ** 2)[:, None] + np.real(S["hc"]["h20"][None, :] * (z0 ** 2)[:, None])
        zp = np.array([np.vdot(C["p"][i], x0[i] - C["x_star"][i]) for i in range(N)])
        ic_rows[f"ic{c['ic']}"] = dict(x0_sha_equals_t13=s3.sha_arr(x0) == c["x0_sha"], reconstruction_bitwise=bool(np.array_equal(xr, x0)), projection_minus_z0_max=float(np.max(np.abs(zp - z0))), z0_abs_median=float(np.median(np.abs(z0))),
                                       projection_rel_median=float(np.median(np.abs(zp - z0) / np.abs(z0))))
    out["checks"]["initial_states"] = dict(ic_rows, pass_=bool(all(v["x0_sha_equals_t13"] and v["reconstruction_bitwise"] for v in ic_rows.values())))
    # 4. kernel against a NumPy RK4 reference (200 steps) and chunking invariance
    x0, z0, _, _ = ics[1401]; csr = S["net"]["csr"]; nst = 200; zb = np.empty((N, nst), complex); Zk = z0.copy()
    sl_chunk(Zk, C["lam"], C["c1"], C["pb"], C["rstar"], C["g1"], *csr, G, m, dt, nst, zb)
    def f(Z):
        return C["lam"] * Z + C["c1"] * np.abs(Z) ** 2 * Z + C["pb"] * G * (W @ (C["rstar"] + 2 * np.real(C["g1"] * Z) - m))
    Zr = z0.copy()
    for _ in range(nst):
        k1 = f(Zr); k2 = f(Zr + 0.5 * dt * k1); k3 = f(Zr + 0.5 * dt * k2); k4 = f(Zr + dt * k3); Zr = Zr + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    Za = z0.copy(); za = np.empty((N, 120), complex); Zb_ = z0.copy(); zbb = np.empty((N, 80), complex)
    sl_chunk(Za, C["lam"], C["c1"], C["pb"], C["rstar"], C["g1"], *csr, G, m, dt, 120, za); sl_chunk(Za, C["lam"], C["c1"], C["pb"], C["rstar"], C["g1"], *csr, G, m, dt, 80, zbb)
    out["checks"]["kernel"] = dict(numpy_rk4_max_rel=float(np.max(np.abs(Zk - Zr)) / np.max(np.abs(Zr))), chunking_bitwise=bool(np.array_equal(Za, Zk) and np.array_equal(np.concatenate([za, zbb], 1), zb)),
                                   pass_=bool(np.max(np.abs(Zk - Zr)) / np.max(np.abs(Zr)) < 1e-12 and np.array_equal(Za, Zk)))
    # 5. observations: order 1 with s11 = g20 = 0 equals order 2; the stored incoming filter equals the filtered G W (r - m); window accumulators close
    class _Sc:
        def __init__(self, N, n):
            er = rc.steps(rc.STORE_R, dt); ez = rc.steps(rc.STORE_Z, dt); self.maps = dict(r=np.zeros((N, n // er)), c=np.zeros((N, n // er)), zp=np.zeros((N, n // ez), complex), raw=np.zeros((N, n)))
        def sink(self, k, s0, b):
            self.maps[k][:, s0:s0 + b.shape[1]] = b
        def flush(self):
            pass
    n = 4000; zt = np.empty((N, n), complex); Zt = z0.copy(); sl_chunk(Zt, C["lam"], C["c1"], C["pb"], C["rstar"], C["g1"], *csr, G, m, dt, n, zt)
    s1 = _Sc(N, n); s2 = _Sc(N, n); C0 = dict(C, s11=np.zeros(N), g20=np.zeros(N, complex)); s20 = _Sc(N, n)
    r1 = observe(C, zt, 1, p, G, m, csr, dt, [(0.25, 0.75)], s1, chunk=2000); r2 = observe(C, zt, 2, p, G, m, csr, dt, [(0.25, 0.75)], s2, chunk=2000); r20 = observe(C0, zt, 2, p, G, m, csr, dt, [(0.25, 0.75)], s20, chunk=1000)
    raw1 = C["rstar"][:, None] + 2 * np.real(C["g1"][:, None] * zt); raw2 = raw1 + C["s11"][:, None] * np.abs(zt) ** 2 + np.real(C["g20"][:, None] * zt ** 2)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt); from scipy.signal import lfilter
    cw = G * (W @ (raw2 - m[:, None])); cf = np.stack([lfilter(coef[:3], [1, coef[3], coef[4]], cw[i], zi=nc.filter_init(coef, cw[i, 0]))[0] for i in range(N)])[:, rc.steps(rc.STORE_R, dt) - 1::rc.steps(rc.STORE_R, dt)]
    out["checks"]["observations"] = dict(raw_order1_max_abs=float(np.max(np.abs(s1.maps["raw"] - raw1))), raw_order2_max_abs=float(np.max(np.abs(s2.maps["raw"] - raw2))),
                                         order2_with_zero_quadratic_equals_order1_bitwise=bool(np.array_equal(s20.maps["raw"], s1.maps["raw"]) and np.array_equal(s20.maps["r"], s1.maps["r"])),
                                         chunking_invariant_bitwise=bool(np.array_equal(s20.maps["c"], s1.maps["c"])), incoming_filter_vs_scipy_max_rel=float(np.max(np.abs(s2.maps["c"] - cf)) / np.max(np.abs(cf))),
                                         zp_is_z=bool(np.array_equal(s1.maps["zp"], zt[:, rc.steps(rc.STORE_Z, dt) - 1::rc.steps(rc.STORE_Z, dt)])),
                                         quadratic_term_rel_size_median=float(np.median(np.abs(raw2 - raw1) / np.maximum(np.abs(raw1 - C["rstar"][:, None]), 1e-300))),
                                         accumulator_mean_order2=float(np.median(r2["acc"]["usum"][0] / rc.steps(0.5, dt) - p)))
    ob = out["checks"]["observations"]
    ob["pass_"] = bool(ob["raw_order1_max_abs"] < 1e-12 and ob["raw_order2_max_abs"] < 1e-12 and ob["order2_with_zero_quadratic_equals_order1_bitwise"] and ob["chunking_invariant_bitwise"] and ob["incoming_filter_vs_scipy_max_rel"] < 1e-9 and ob["zp_is_z"])
    out["checks"]["cases"] = dict(ids=[c["id"] for c in cases], coeff_sha=cases[0]["coeff_sha"], pass_=bool(len(cases) == 2))
    out["pass_all"] = bool(all(v.get("pass_", False) for v in out["checks"].values()))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "checks.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (bool(o) if isinstance(o, np.bool_) else float(o)))
    print(json.dumps(out["checks"], indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else (bool(o) if isinstance(o, np.bool_) else float(o)))[:6000]); print("pass_all", out["pass_all"])


def plan_main():
    cases, S, ch, ics, C = t14_cases(); os.makedirs(OUT, exist_ok=True)
    man = dict(spec=SPEC, note=SPEC_NOTE, task="T14", release=None, coeff_sha=cases[0]["coeff_sha"], provenance=C["provenance"], residuals=C["residuals"], orders=list(ORDERS), workers=1, hours_ceiling=HOURS_CEILING,
               rss_ceiling_gb=RSS_CEILING_GB, record_s_estimate=RECORD_S_EST, cases=[dict(id=c["id"], ic=c["ic"], x0_sha=c["x0_sha"], chart_sha=c["chart_sha"], p_sha=c["p_sha"], native=c["native_comparator"]) for c in cases])
    with open(os.path.join(OUT, "queue.json"), "w") as fh:
        json.dump(dict(manifest=man, queue=cases), fh, indent=1, default=str)
    print(json.dumps(man["cases"], indent=1)); print("queue written")


def fixture_main():
    root = os.path.join(rc.SCRATCH, "fixture_t14_" + time.strftime("%H%M%S")); os.makedirs(root, exist_ok=True)
    cases, S, ch, ics, C = t14_cases(); c = dict(cases[0]); c.update(id=c["id"] + "_fixture60s", T=60.0, windows=[[10.0, 35.0], [35.0, 60.0]], norm=[10.0, 60.0]); cp = os.path.join(root, "case.json"); json.dump(c, open(cp, "w"), indent=1, default=str)
    env = dict(os.environ, T14_FIXTURE=root, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1")
    t0 = time.time(); pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record", cp], cwd=HERE, env=env); rss = 0.0
    while pr.poll() is None:
        time.sleep(1); r = q2._rss_gb(pr.pid); rss = max(rss, r) if np.isfinite(r) else rss
    res = json.load(open(os.path.join(root, "results", c["id"] + ".json"))); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), root=root, case=c["id"], result={k: v for k, v in res.items() if k != "traceback"}, rss_monitor_max_gb=rss, wall_s=time.time() - t0)
    if res["status"] == "ok":
        for o in ORDERS:
            z = np.load(os.path.join(root, "records", f"{c['id']}_o{o}.npz")); w = 1; cs = z["carrier_status"][w] == 0
            out[f"order{o}"] = dict(rate_slow_median=float(np.median(z["bandpow"][w, 0, 1])), drive_slow_median=float(np.median(z["bandpow"][w, 3, 1])), env_slow_median=float(np.median(z["env_bandpow"][w, 1])),
                                    carrier_median=float(np.median(z["f_cross"][w][cs])) if cs.any() else None, carrier_assessed=int(cs.sum()), rate_rms_median=float(np.median(z["rate_window"][w, :, 1])),
                                    kuramoto_valid=float(z["kuramoto"][w][1]), bold_flagged=int(z["flag"][2, w, 0].sum()))
    else:
        out["traceback"] = res.get("traceback", "")[-3000:]
    os.makedirs(os.path.join(rc.NOTES, "2026-10-22_klaus_t14"), exist_ok=True)
    with open(os.path.join(rc.NOTES, "2026-10-22_klaus_t14", "fixture.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float)[:4000])


def run_main(release_commit):
    cases = json.load(open(os.path.join(OUT, "queue.json")))["queue"]; fresh, _, _, _, _ = t14_cases()
    if [json.dumps(c, sort_keys=True, default=str) for c in cases] != [json.dumps(json.loads(json.dumps(c, default=str)), sort_keys=True) for c in fresh]:
        raise RuntimeError("queue differs from the rebuilt cases")
    if not json.load(open(os.path.join(OUT, "checks.json"))).get("pass_all"):
        raise RuntimeError("checks did not pass")
    ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time(); t_end = t_open + HOURS_CEILING * 3600.0; pins = s3b.pins(); pins["manuscript/code/ping/r1_t14.py"] = rc.sha(os.path.abspath(__file__))
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=release_commit, spec=SPEC, t0=t_open, t_end=t_end, workers=1, rss_ceiling_gb=RSS_CEILING_GB, pins=pins,
               git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), queue_sha=rc.sha(os.path.join(OUT, "queue.json")), checks_sha=rc.sha(os.path.join(OUT, "checks.json")))
    os.makedirs(os.path.join(OUT, "cases"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1"); env.pop("T14_FIXTURE", None); stop = None
    for c in cases:
        cp = os.path.join(OUT, "cases", c["id"] + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str)
        if stop or time.time() + RECORD_S_EST > t_end or s3b.free_gb() < s3b.MIN_FREE_GB:
            ledger.add(kind="job_skipped", job=c["id"], reason=stop or "deadline or disk"); continue
        logf = open(os.path.join(OUT, "logs", c["id"] + ".log"), "w"); t0 = time.time()
        pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record", cp], cwd=HERE, env=env, stdout=logf, stderr=subprocess.STDOUT)
        ledger.add(kind="job_start", job=c["id"], pid=pr.pid, t0=t0); rss_max = 0.0; breach = None
        while pr.poll() is None:
            time.sleep(5); r = q2._rss_gb(pr.pid); rss_max = max(rss_max, r) if np.isfinite(r) else rss_max
            if np.isfinite(r) and r > RSS_CEILING_GB:
                breach = f"rss {r:.1f} GB above the {RSS_CEILING_GB} GB ceiling"
            elif time.time() > t_end:
                breach = "deadline reached during the record"
            if breach:
                pr.terminate()
                try:
                    pr.wait(60)
                except subprocess.TimeoutExpired:
                    pr.kill(); pr.wait()
                break
        logf.close(); rp = os.path.join(OUT, "results", c["id"] + ".json")
        res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"no result file, exit code {pr.returncode}")
        ok = res.get("status") == "ok" and not breach
        ledger.add(kind="job_done" if ok else "job_failed", job=c["id"], wall_s=time.time() - t0, rss_monitor_max_gb=rss_max, error=res.get("error") or breach)
        if not ok:
            stop = f"stopped after the failure of {c['id']}"; ledger.add(kind="submissions_stopped", reason=stop)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, stopped=stop)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        checks_main()
    elif cmd == "plan":
        plan_main()
    elif cmd == "fixture":
        fixture_main()
    elif cmd == "run":
        run_main(sys.argv[2])
    elif cmd == "record":
        record_main(sys.argv[2])
    else:
        raise SystemExit(__doc__)
