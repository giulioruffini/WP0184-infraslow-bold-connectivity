"""Implementation checks of the delayed path (Kaiti's fiber_length_pilot.md list): zero-delay identity with the frozen native
kernel, zero-coupling independence from the delays, constant-history equilibrium, Hermite half-stage accuracy, directed
two-node routing with an integer and a fractional delay, buffer wrap and chunk/segment invariance, field/statistics/export
drive identity, a stable scalar delayed-linear fixture against its analytic transfer, the sub-step flag, and timing.
Refusals (sub-step delays, invalid velocity or step, missing active lengths, shape mismatch, short buffer) are checked apart from the
zero-delay identity. Writes notes/2026-10-19_klaus_delay/checks_delay.json. Fixed step 0.25 ms throughout; no timestep campaign.

    OMP_NUM_THREADS=1 ../.venv/bin/python r1_delay.py check
"""
import json, os, sys, time
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nodes, network_compare as nk, noise_compare as nc
import r1_core as rc, r1_observe as ro, r1_stage3 as s3, r1_stage3b as s3b, r1_delay as rd

OUT_DIR = os.path.join(rc.NOTES, "2026-10-19_klaus_delay")
DT = 2.5e-4


def setting():
    S = s3.setup(); S, ch, ics = s3b.setup_auto(-1.5, (1401,), S=S); P = S["parent"]; G = 324.0117481858343
    inp = rc.inputs(P["I"], 1, -1.5, G, P["m"], S["net"]); x0 = ics[1401][0]; modal = (ch["x_star"], ch["p"])
    return S, x0, inp["p"], G, P["m"], modal


def synthetic_lengths(W, rng, lo=10.0, hi=200.0):
    N = W.shape[0]; L = rng.uniform(lo, hi, (N, N)); L = 0.5 * (L + L.T); np.fill_diagonal(L, 0.0); L[W <= 0] = 0.0
    return L


def run_frozen(x0, p, G, m, T, csr, modal, chunk):
    return rc.run_native(x0, p, G, m, DT, T, csr, modal, windows=((0.0, T),), store_raw=True, chunk=chunk)


def run_delay(x0, p, G, m, T, csr, dq, modal, chunk, step0=0, hist=None, fst=None, fc=None, windows=None):
    L = rd.history_length(dq); hist = rd.hist_init(x0, L) if hist is None else hist
    return rd.run_native_delay(x0, p, G, m, DT, T, csr, dq, L, modal, hist, step0=step0, fst=fst, fc=fc, windows=((0.0, T),) if windows is None else windows, chunk=chunk)


@njit(cache=True)
def _dde_scalar(lam, g, tau_steps, A, omega, dt, nsteps, L):
    """x' = -lam x + g x(t - tau) + A cos(omega t), RK4 with the same Hermite history scheme (grid values and derivatives)."""
    hist_x = np.zeros(L); hist_d = np.zeros(L); x = 0.0; out = np.empty(nsteps)
    for n in range(nsteps):
        t = n * dt
        # stage values of the delayed term at s = n + c - tau_steps
        def_vals = np.empty(3)
        for ic in range(3):
            c = 0.0 if ic == 0 else (0.5 if ic == 1 else 1.0)
            s = n + c - tau_steps; qf = np.floor(s); qi = int(qf); th = s - qf
            if qi + 1 <= 0:
                def_vals[ic] = 0.0
            elif th == 0.0:
                def_vals[ic] = hist_x[qi % L]
            else:
                def_vals[ic] = rd._hermite(hist_x[qi % L], hist_x[(qi + 1) % L], hist_d[qi % L], hist_d[(qi + 1) % L], th, dt)
        k1 = -lam * x + g * def_vals[0] + A * np.cos(omega * t)
        hist_x[n % L] = x; hist_d[n % L] = k1
        k2 = -lam * (x + 0.5 * dt * k1) + g * def_vals[1] + A * np.cos(omega * (t + 0.5 * dt))
        k3 = -lam * (x + 0.5 * dt * k2) + g * def_vals[1] + A * np.cos(omega * (t + 0.5 * dt))
        k4 = -lam * (x + dt * k3) + g * def_vals[2] + A * np.cos(omega * (t + dt))
        x = x + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        out[n] = x
    return out


def main():
    os.makedirs(OUT_DIR, exist_ok=True); R = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), dt=DT, checks={}); t_all = time.time()
    S, x0, p, G, m, modal = setting(); net = S["net"]; W = net["W"]; csr = net["csr"]; N = net["N"]; rng = np.random.default_rng(7)
    T = 1.0; chunk = rc.steps(T, DT)
    # 1. zero-delay identity with the frozen kernel (bitwise), and the analysis drive against ro.drive
    dq0 = np.zeros(csr[2].size)
    o_f = run_frozen(x0, p, G, m, T, csr, modal, chunk); t0 = time.time(); o_d = run_delay(x0, p, G, m, T, csr, dq0, modal, chunk); t_d0 = time.time() - t0
    ident = dict(r=bool(np.array_equal(o_f["mem"]["r"], o_d["mem"]["r"])), zp=bool(np.array_equal(o_f["mem"]["zp"], o_d["mem"]["zp"])), raw=bool(np.array_equal(o_f["mem"]["raw"], o_d["mem"]["raw"])), final=bool(np.array_equal(o_f["final"], o_d["final"])),
                 filter_final=bool(np.array_equal(o_f["filter_final"], o_d["filter_final"])), acc_usum=bool(np.array_equal(o_f["acc"]["usum"], o_d["acc"]["usum"])), acc_umin=bool(np.array_equal(o_f["acc"]["umin"], o_d["acc"]["umin"])))
    Xd = rc.M_LOCAL * o_d["mem"]["r"] + p[:, None] + o_d["mem"]["c"]; Xf = ro.drive(o_f["mem"]["r"], p, W, G, m); ident["drive_max_abs_diff"] = float(np.max(np.abs(Xd - Xf))); ident["drive_scale"] = float(np.max(np.abs(Xf)))
    R["checks"]["zero_delay_identity"] = dict(pass_=bool(all(v for k, v in ident.items() if isinstance(v, bool)) and ident["drive_max_abs_diff"] < 1e-9 * ident["drive_scale"]), **ident)
    # 2. zero coupling: delays immaterial
    Lmm = synthetic_lengths(W, rng); tau, dq, st = rd.delays_from_lengths(Lmm, 5.0, W, DT)
    o_a = run_delay(x0, p, 0.0, m, 0.5, csr, dq0, modal, chunk); o_b = run_delay(x0, p, 0.0, m, 0.5, csr, dq, modal, chunk); o_c = rc.run_native(x0, p, 0.0, m, DT, 0.5, csr, modal, windows=((0.0, 0.5),), store_raw=True, chunk=chunk)
    R["checks"]["zero_coupling_independence"] = dict(pass_=bool(np.array_equal(o_a["final"], o_b["final"]) and np.array_equal(o_a["mem"]["raw"], o_b["mem"]["raw"]) and np.array_equal(o_c["final"], o_b["final"])), synthetic_delay_stats=st)
    # 3. constant history at a stable coupled equilibrium (mu -4 parent, ell 0.6, saved Stage-2 record) with fractional delays
    s_eq = s3b.setup_sub(S, 1, 0.6, 0.0); xeq = s_eq["x"].reshape(N, 10); Geq = s_eq["G"]; peq = s_eq["p"]; meq = s_eq["m"]
    tau_e, dq_e, st_e = rd.delays_from_lengths(Lmm, 8.0, W, DT); o_e = run_delay(xeq, peq, Geq, meq, 0.5, csr, dq_e, s_eq["modal"], chunk)
    dev = float(np.max(np.abs(o_e["final"] - xeq))); R["checks"]["constant_history_equilibrium"] = dict(pass_=bool(dev < 1e-8), max_abs_state_deviation=dev, G=float(Geq), damping=float(s_eq["damping"]), d_max_steps=st_e["d_max_steps"])
    # 4. Hermite half-stage accuracy on a 40-Hz sinusoid with exact endpoint derivatives
    w = 2 * np.pi * 40.0; tt = np.arange(0, 0.1, DT); f = np.sin(w * tt); d = w * np.cos(w * tt); th = rng.uniform(0, 1, tt.size - 1)
    est = np.array([rd._hermite(f[i], f[i + 1], d[i], d[i + 1], th[i], DT) for i in range(tt.size - 1)]); ex = np.sin(w * (tt[:-1] + th * DT)); herr = float(np.max(np.abs(est - ex)))
    R["checks"]["hermite_accuracy"] = dict(pass_=bool(herr < 1e-6), max_abs_error=herr, bound_estimate=float((w * DT) ** 4 / 384))
    # 5. directed two-node routing: node 1 receives node 0 with an integer and a fractional delay; C_1(t) = G (a_0(t - tau) - m)
    W2 = np.array([[0.0, 0.0], [1.0, 0.0]]); csr2 = rc.csr(W2); x2 = x0[:2].copy(); p2 = p[:2].copy(); modal2 = (modal[0][:2], modal[1][:2]); G2 = 50.0; m2 = np.broadcast_to(np.asarray(m, float), (N,))[:2].copy()
    route = {}
    for name, d_edge in (("integer_20", 20.0), ("fractional_7p3", 7.3), ("fractional_33p75", 33.75)):
        o2 = run_delay(x2, p2, G2, m2, 0.5, csr2, np.array([d_edge]), modal2, chunk)
        raw0 = o2["mem"]["raw"][0]; a0 = nk._sender(1, x2[0]); n_s = raw0.size; esnap = rc.steps(rd.SNAP_S, DT); Csnap = o2["mem"]["sc"][1]
        steps_snap = (np.arange(Csnap.size) + 1) * esnap; q = steps_snap - d_edge
        if float(d_edge).is_integer():
            ref = np.where(q >= 1, raw0[np.clip(q.astype(int) - 1, 0, n_s - 1)], a0); err = float(np.max(np.abs(Csnap - G2 * (ref - m2[0])))); tol = 0.0
        else:
            from scipy.interpolate import CubicSpline
            tgrid = np.arange(1, n_s + 1) * DT; cs = CubicSpline(np.concatenate([[0.0], tgrid]), np.concatenate([[a0], raw0])); tq = q * DT
            ref = np.where(tq >= 0, cs(np.clip(tq, 0, tgrid[-1])), a0); err = float(np.max(np.abs(Csnap - G2 * (ref - m2[0])))); tol = 1e-5 * float(np.max(np.abs(Csnap)))
        route[name] = dict(max_abs_error=err, tolerance=tol, pass_=bool(err <= tol), C0_is_zero=bool(np.all(o2["mem"]["sc"][0] == 0.0)))
    R["checks"]["directed_two_node_routing"] = dict(pass_=bool(all(v["pass_"] for v in route.values())), **route)
    # 6. buffer wrap and chunk/segment invariance (82 nodes, fractional delays, d_max about 60 steps so the ring buffer wraps many times)
    tau_w, dq_w, st_w = rd.delays_from_lengths(synthetic_lengths(W, rng, 10.0, 75.0), 5.0, W, DT)
    oa = run_delay(x0, p, G, m, T, csr, dq_w, modal, chunk); ob = run_delay(x0, p, G, m, T, csr, dq_w, modal, 400)
    L = rd.history_length(dq_w); hist = rd.hist_init(x0, L); o1 = rd.run_native_delay(x0, p, G, m, DT, 0.5, csr, dq_w, L, modal, hist, step0=0, windows=((0.0, 0.5),), chunk=400)
    o2s = rd.run_native_delay(o1["final"], p, G, m, DT, 0.5, csr, dq_w, L, modal, o1["hist"], step0=o1["step_final"], fst=o1["filter_final"], fc=o1["fc_final"], windows=((0.0, 0.5),), chunk=1000)
    seg_raw = np.concatenate([o1["mem"]["raw"], o2s["mem"]["raw"]], 1); seg_c = np.concatenate([o1["mem"]["c"], o2s["mem"]["c"]], 1)
    R["checks"]["wrap_chunk_segment_invariance"] = dict(pass_=bool(np.array_equal(oa["final"], ob["final"]) and np.array_equal(oa["mem"]["raw"], ob["mem"]["raw"]) and np.array_equal(oa["mem"]["c"], ob["mem"]["c"])
                                                               and np.array_equal(oa["final"], o2s["final"]) and np.array_equal(oa["mem"]["raw"], seg_raw) and np.array_equal(oa["mem"]["c"], seg_c)),
                                                        history_slots=int(L), d_max_steps=st_w["d_max_steps"], n_substep=st_w["n_substep"])
    # 7. field / statistics / export drive identity on an integer-delay run: C_f recomputed offline from the raw rates
    tau_i, dq_i, st_i = rd.delays_from_lengths(np.where(W > 0, 25.0, 0.0), 5.0, W, DT)          # 5 ms = 20 steps on every active edge
    oi = run_delay(x0, p, G, m, T, csr, dq_i, modal, chunk); raw = oi["mem"]["raw"]; a0v = np.array([nk._sender(1, x0[i]) for i in range(N)]); nsteps = raw.shape[1]; D = 20
    A_del = np.concatenate([np.repeat(a0v[:, None], D, 1), raw[:, :nsteps - D]], 1)                 # a(t_{n+1} - 20 steps) for n = 0..nsteps-1
    Cexact = G * (W @ (A_del - np.broadcast_to(np.asarray(m, float), (N,))[:, None]))
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, DT); mvec = np.broadcast_to(np.asarray(m, float), (N,)); c_init = G * (W @ (a0v - mvec)); Cf = np.empty_like(Cexact)
    for i in range(N):
        stt = nc.filter_init(coef, c_init[i])
        for n in range(nsteps):
            Cf[i, n] = nk._biquad(coef, stt, Cexact[i, n])
    er = rc.steps(rc.STORE_R, DT); diff_c = float(np.max(np.abs(Cf[:, er - 1::er] - oi["mem"]["c"]))); scale_c = float(np.max(np.abs(oi["mem"]["c"])))
    wlo, whi = rc.window_steps(((0.0, T),), DT); lo_i = max(int(wlo[0]), 0); hi_i = min(int(whi[0]), nsteps); nwin_steps = hi_i - lo_i   # the frozen window convention: steps(lo) - 1 <= n < steps(hi) - 1 on the post-update index n
    u_sum = (p[:, None] + Cexact)[:, lo_i:hi_i].sum(1); diff_u = float(np.max(np.abs(u_sum - oi["acc"]["usum"][0]))); snap_diff = float(np.max(np.abs(oi["mem"]["sc"] - Cexact[:, rc.steps(rd.SNAP_S, DT) - 1::rc.steps(rd.SNAP_S, DT)])))
    R["checks"]["field_statistics_export_identity"] = dict(pass_=bool(diff_c < 1e-9 * scale_c and diff_u < 1e-9 * float(np.max(np.abs(u_sum))) and snap_diff < 1e-12 * scale_c), filtered_c_max_abs_diff=diff_c, c_scale=scale_c,
                                                           delivered_sum_max_abs_diff=diff_u, delivered_sum_scale=float(np.max(np.abs(u_sum))), window_steps=[int(wlo[0]), int(whi[0])], n_window_steps=nwin_steps, snapshot_c_max_abs_diff=snap_diff,
                                                           note="window steps follow rc.window_steps as in the frozen kernels (the delayed kernel reproduces the frozen accumulators bitwise at zero delay); C from the post-update delayed arrival at t_{n+1}")
    # 8. stable scalar delayed-linear fixture against its analytic transfer (phase and gain, half stages included)
    fix = {}
    for name, tau_s in (("tau_1p825ms", 7.3 * DT), ("tau_16ms", 16e-3), ("tau_0p75ms_3steps", 0.75e-3)):
        lam, g, A, om = 200.0, 100.0, 1.0, 2 * np.pi * 40.0; nst = rc.steps(1.5, DT); Lh = int(np.ceil(tau_s / DT)) + 2
        x = _dde_scalar(lam, g, tau_s / DT, A, om, DT, nst, Lh); tt = (np.arange(nst) + 1) * DT; sel = tt > 1.0
        M = np.stack([np.cos(om * tt[sel]), np.sin(om * tt[sel])], 1); cc, ss = np.linalg.lstsq(M, x[sel], rcond=None)[0]; amp = np.hypot(cc, ss); ph = np.arctan2(-ss, cc)
        H = 1.0 / (1j * om + lam - g * np.exp(-1j * om * tau_s)); fix[name] = dict(amp_rel_error=float(abs(amp - abs(H)) / abs(H)), phase_error_rad=float(abs((ph - np.angle(H) + np.pi) % (2 * np.pi) - np.pi)), tau_steps=tau_s / DT)
        fix[name]["pass_"] = bool(fix[name]["amp_rel_error"] < 1e-4 and fix[name]["phase_error_rad"] < 1e-4)
    R["checks"]["delayed_linear_fixture"] = dict(pass_=bool(all(v["pass_"] for v in fix.values())), **fix)
    # 9. refusals before integration: sub-step delays, invalid velocity, missing lengths on active edges, short history buffer; zero delays stay allowed
    tau_s2, dq_s2, st_s2 = rd.delays_from_lengths(np.where(W > 0, 0.5, 0.0), 5.0, W, DT); ref = {}
    def refuses(name, fn):
        try:
            fn(); ref[name] = False
        except ValueError:
            ref[name] = True
    refuses("substep_validate", lambda: rd.validate_delays(dq_s2, DT)); refuses("substep_runner", lambda: run_delay(x0, p, G, m, 0.002, csr, dq_s2, modal, chunk))
    refuses("velocity_zero", lambda: rd.validate_delays(dq0, DT, v=0.0)); refuses("velocity_nan", lambda: rd.validate_delays(dq0, DT, v=float("nan")))
    Lbad = synthetic_lengths(W, rng); i_, j_ = np.argwhere(W > 0)[0]; Lbad[i_, j_] = 0.0
    refuses("missing_active_length", lambda: rd.validate_delays(dq0, DT, W=W, L_mm=Lbad, v=5.0)); refuses("shape_mismatch", lambda: rd.validate_delays(dq0, DT, W=W, L_mm=np.zeros((80, 80)), v=5.0))
    refuses("negative_delay", lambda: rd.validate_delays(-dq_w, DT)); refuses("short_history", lambda: rd.run_native_delay(x0, p, G, m, DT, 0.002, csr, dq_w, 2, modal, rd.hist_init(x0, 2), windows=((0.0, 0.002),), chunk=8))
    zero_ok = True
    try:
        rd.validate_delays(dq0, DT, W=W, L_mm=synthetic_lengths(W, rng), v=5.0)
    except ValueError:
        zero_ok = False
    R["checks"]["refusals"] = dict(pass_=bool(all(ref.values()) and zero_ok and st_s2["n_substep"] == st_s2["n_active"]), zero_delay_accepted=zero_ok, substep_stats=st_s2, **ref)
    # 10. timing (JIT warm): frozen vs delayed, 82 nodes, 1 s
    t0 = time.time(); run_frozen(x0, p, G, m, T, csr, modal, chunk); t_f = time.time() - t0; t0 = time.time(); run_delay(x0, p, G, m, T, csr, dq_w, modal, chunk); t_dw = time.time() - t0
    R["timing"] = dict(frozen_s_per_sim_s=t_f / T, delayed_zero_s_per_sim_s=t_d0 / T, delayed_fractional_s_per_sim_s=t_dw / T, ratio_fractional_over_frozen=t_dw / t_f, note="single process, one thread; includes no snapshot IO")
    R["pass_all"] = bool(all(v["pass_"] for v in R["checks"].values())); R["wall_s"] = time.time() - t_all
    with open(os.path.join(OUT_DIR, "checks_delay.json"), "w") as fh:
        json.dump(R, fh, indent=1, default=str)
    print(json.dumps({k: (v["pass_"] if isinstance(v, dict) and "pass_" in v else v) for k, v in R["checks"].items()}, indent=1)); print("timing", R["timing"]); print("pass_all", R["pass_all"], "wall", round(R["wall_s"], 1))


if __name__ == "__main__":
    main()
