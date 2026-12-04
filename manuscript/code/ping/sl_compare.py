"""Single-node PING against its derived Stuart-Landau model: deterministic limit cycle
(TN0486 plan, Part I step 1; measurement protocol agreed with Kaiti 2026-10-10).

For growth rates mu = Re(lambda) above the Hopf (lambda, q, p continued at the parameter with the
conventions of normal_form.py; c1, h11, h20 and the rate-map coefficients g1, s11, g20 taken at the
Hopf as a leading-order approximation), integrate PING to its limit cycle and compare, over complete
cycles, with the SL cycle z = R exp(i theta), R = sqrt(mu / -Re c1):
  - fundamental amplitude: |p^H X_1| against R, with X_1 the fundamental Fourier coefficient of x(t)
    (the raw projection zeta = p^H (x - x*) is not the normal-form z beyond first order);
  - frequency: total, and its nonlinear correction against Im(lambda), predicted Im(c1) R^2;
  - firing rate (P2 for NMM1, E for NMM2): cycle mean shift from the equilibrium rate at the same
    parameter against s11 R^2, fundamental against |g1| R, second harmonic against |g20| R^2 / 2.
Settling is checked with two initial amplitudes (0.5 R, 1.5 R) and consecutive cycle blocks; the
step is checked against dt/2. Every accepted step is guarded (finite state; MPR rates positive).
Operational tolerance 5% on amplitude, cycle-mean rate shift and nonlinear frequency correction,
numerical errors required below 0.5%. This tests reduction accuracy only, not a mechanism or BOLD.

    ../.venv/bin/python sl_compare.py
"""
import hashlib, json, os, platform, sys, time
import numpy as np
import numba, scipy
from numba import njit
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nodes, normal_form as nf, sampler_nb as sn

OUT = os.path.join(HERE, "..", "..", "..", "notes", "2026-10-10_klaus_sl_compare")
HOPF_BRACKET = {"NMM1": (300.0, 400.0), "NMM2": (1.0, 1.2)}
UPPER = {"NMM1": 600.0, "NMM2": 2.0}
RATE = {"NMM1": "P2", "NMM2": "E"}
DT = {"NMM1": 5e-5, "NMM2": 2.5e-2}                 # native
MUS_PRIMARY = [0.03, 0.1, 0.3, 1.0, 3.0]
MUS_EXPLORATORY = [10.0]
TOL, NUM_TOL = 0.05, 0.005


@njit(cache=True)
def rk4_record(model, x, par, dt, nsteps, every):
    """Deterministic RK4 with a guard after every step. Records the initial state (t = 0) and then
    the state after every `every` steps, so sample k is at time k * every * dt exactly.
    Returns (states, status): status 0 ok, 1 non-finite, 2 non-positive MPR rate."""
    n = x.size
    k1 = np.empty(n); k2 = np.empty(n); k3 = np.empty(n); k4 = np.empty(n); y = np.empty(n)
    out = np.empty((nsteps // every + 1, n))
    out[0] = x
    m = 1
    for s in range(nsteps):
        if model == 1:
            sn.rhs1(x, par, k1)
        else:
            sn.rhs2(x, par, k1)
        for i in range(n):
            y[i] = x[i] + 0.5 * dt * k1[i]
        if model == 1:
            sn.rhs1(y, par, k2)
        else:
            sn.rhs2(y, par, k2)
        for i in range(n):
            y[i] = x[i] + 0.5 * dt * k2[i]
        if model == 1:
            sn.rhs1(y, par, k3)
        else:
            sn.rhs2(y, par, k3)
        for i in range(n):
            y[i] = x[i] + dt * k3[i]
        if model == 1:
            sn.rhs1(y, par, k4)
        else:
            sn.rhs2(y, par, k4)
        for i in range(n):
            x[i] += dt * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6.0
            if not np.isfinite(x[i]):
                return out[:m], 1
        if model == 2 and (x[0] <= 0.0 or x[2] <= 0.0):
            return out[:m], 2
        if (s + 1) % every == 0:
            out[m] = x
            m += 1
    return out[:m], 0


def param_for_growth(node, mu_native, x_h, par_h):
    state = {"x": x_h}
    def f(par):
        x = nf.equilibrium(node, par, state["x"]); state["x"] = x
        return nf.critical_pair(node["jac"](x, par))[0].real - mu_native
    return brentq(f, par_h, UPPER[node["name"]], xtol=1e-13)


def rate_of(node, X):
    X = np.atleast_2d(X)
    if node["name"] == "NMM1":
        return nodes.sigmoid(X[:, 0] + X[:, 2] + X[:, 4], nodes.V0_P2)
    return X[:, 0]


def cycles(t, X, x_eq, p):
    """Upward zero crossings of Re(zeta) (linear interpolation) -> cycle boundaries."""
    zeta = (np.conj(p)[None, :] * (X - x_eq)).sum(1)
    y = zeta.real
    idx = np.where((y[:-1] < 0) & (y[1:] >= 0))[0]
    tc = t[idx] - y[idx] * (t[idx + 1] - t[idx]) / (y[idx + 1] - y[idx])
    return tc


def _cycle_mean(t, f, ta, tb):
    """Mean of samples f(t) over [ta, tb], from the cumulative trapezoid integral interpolated at
    the (non-grid) cycle boundaries, so a fraction of a sample interval does not bias tiny means."""
    F = np.concatenate([[0.0], np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(t))])
    return (np.interp(tb, t, F.real) - np.interp(ta, t, F.real)
            + 1j * (np.interp(tb, t, F.imag) - np.interp(ta, t, F.imag))) / (tb - ta)


def cycle_stats(node, t, X, x_eq, p, r_eq, tc):
    """Statistics over the complete cycles between tc[0] and tc[-1], with theta = omega (t - tc[0]):
    complex fundamental of zeta (its phase is the single alignment phase), complex rate harmonics,
    and the cycle-mean rate shift."""
    T = np.diff(tc).mean()
    w = 2 * np.pi / T
    e1 = np.exp(-1j * w * (t - tc[0]))
    zeta = (X - x_eq) @ np.conj(p)
    r = rate_of(node, X)
    Z1 = _cycle_mean(t, zeta * e1, tc[0], tc[-1])
    c1r = _cycle_mean(t, r * e1, tc[0], tc[-1])
    c2r = _cycle_mean(t, r * e1 ** 2, tc[0], tc[-1])
    return dict(omega=w, period=T, period_sd=float(np.diff(tc).std()), n_cycles=len(tc) - 1,
                amp=float(abs(Z1)), phase=float(np.angle(Z1)),
                rate_dc=float(_cycle_mean(t, r + 0j, tc[0], tc[-1]).real - r_eq),
                rate_h1=float(abs(c1r)), rate_h2=float(abs(c2r)), c1r=c1r, c2r=c2r)


def run_point(name, mu_s, ic_scale, dt_factor, T_settle_s, n_blocks, block_s, sample_s, ref):
    node = getattr(nodes, name)
    ts = node["to_seconds"]
    par, x_eq, m, R, g1, g20, s11, c1 = (ref[k] for k in ("par", "x_eq", "m", "R", "g1", "g20", "s11", "c1"))
    dt = DT[name] * dt_factor
    every = max(1, int(round(sample_s / ts / dt)))
    x0 = x_eq + 2 * (m["q"] * (ic_scale * R)).real
    nsteps = int(round((T_settle_s + n_blocks * block_s) / ts / dt))
    X, status = rk4_record(1 if name == "NMM1" else 2, x0.copy(), float(par), float(dt), nsteps, every)
    if status:
        raise FloatingPointError(f"{name} mu={mu_s}: guard failed ({status})")
    t = np.arange(len(X)) * every * dt                   # exact sample times (sample 0 = initial state)
    r_eq = rate_of(node, x_eq)[0]
    blocks = []
    for b in range(n_blocks):
        t0 = (T_settle_s + b * block_s) / ts
        sel = (t >= t0) & (t < t0 + block_s / ts)
        tc = cycles(t[sel], X[sel], x_eq, m["p"])
        blocks.append(cycle_stats(node, t[sel], X[sel], x_eq, m["p"], r_eq, tc))
    return blocks, x0


def compare_point(name, mu_s, T_settle_s=None, n_blocks=4, block_s=2.5, sample_s=1e-4):
    node = getattr(nodes, name)
    ts = node["to_seconds"]
    par_h, x_h, *_ = nf.hopf(node, *HOPF_BRACKET[name])
    nfh = nf.normal_form(node, par_h, x_h)
    rc = nf.rate_coefficients(node, x_h, nfh)[RATE[name]]
    c1 = nfh["c1"]
    mu = mu_s * ts
    par = param_for_growth(node, mu, x_h, par_h)
    x_eq = nf.equilibrium(node, par, x_h)
    m = nf.critical_modes(node, par, x_eq)
    R = np.sqrt(mu / -c1.real)
    ref = dict(par=par, x_eq=x_eq, m=m, R=R, g1=rc["g1"], g20=rc["g20"], s11=rc["s11"], c1=c1)
    if T_settle_s is None:
        T_settle_s = max(30.0, 12.0 / (2 * mu_s))
    runs = {}
    for label, ic, dtf in (("ic0.5", 0.5, 1.0), ("ic1.5", 1.5, 1.0), ("ic1.5_dt2", 1.5, 0.5)):
        t0 = time.time()
        runs[label], runs[label + "_x0"] = run_point(name, mu_s, ic, dtf, T_settle_s, n_blocks, block_s, sample_s, ref)
        runs[label + "_wall_s"] = time.time() - t0
    main = runs["ic1.5"][-1]
    lin_om = m["lam"].imag
    pred = dict(amp=R, corr=c1.imag * R ** 2, rate_dc=rc["s11"] * R ** 2,
                rate_h1=abs(rc["g1"]) * R, rate_h2=0.5 * abs(rc["g20"]) * R ** 2)
    sim = dict(amp=main["amp"], corr=main["omega"] - lin_om, rate_dc=main["rate_dc"],
               rate_h1=main["rate_h1"], rate_h2=main["rate_h2"])
    def spread(key, fn=lambda b: b):
        vals = [fn(runs[l][-1])[key] if key != "corr" else runs[l][-1]["omega"] - lin_om
                for l in ("ic0.5", "ic1.5", "ic1.5_dt2")]
        blk = [b[key] if key != "corr" else b["omega"] - lin_om for b in runs["ic1.5"]]
        ref_v = sim[key]
        return dict(ic_and_dt=float(max(abs(v - ref_v) for v in vals) / abs(ref_v)),
                    blocks=float((max(blk) - min(blk)) / abs(ref_v)))
    row = dict(model=name, mu_per_s=mu_s, parameter=par, R=R, T_settle_s=T_settle_s,
               f_total_sim_hz=main["omega"] / ts / (2 * np.pi),
               f_total_pred_hz=(lin_om + pred["corr"]) / ts / (2 * np.pi),
               f_linear_hz=lin_om / ts / (2 * np.pi), wall_s={k: v for k, v in runs.items() if k.endswith("wall_s")},
               checks=dict(lambda_per_s=[float(m["lam"].real / ts), float(m["lam"].imag / ts)],
                           rest_max_real_per_s=float(m["rest"] / ts),
                           equilibrium_residual_native=float(np.max(np.abs(node["rhs"](x_eq, par)))),
                           initial_states={k[:-3]: runs[k].tolist() for k in runs if k.endswith("_x0")},
                           sample_s=sample_s, n_blocks=n_blocks, block_s=block_s,
                           n_cycles_per_block=[b["n_cycles"] for b in runs["ic1.5"]],
                           rate_units="1/s" if name == "NMM1" else "1/ms"))
    if not m["rest"] < 0:
        raise RuntimeError(f"{name} mu={mu_s}: remaining spectrum not stable")
    # reconstruction diagnostic: one phase from the modal fundamental, carried into both harmonics
    phi = main["phase"]
    c1_pred = rc["g1"] * R * np.exp(1j * phi)
    c2_pred = 0.5 * rc["g20"] * R ** 2 * np.exp(2j * phi)
    row["rate_h1_complex_rel_err"] = float(abs(main["c1r"] - c1_pred) / abs(c1_pred))
    row["rate_h2_complex_rel_err"] = float(abs(main["c2r"] - c2_pred) / abs(c2_pred))
    th = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    def wave(c0, c1c, c2c):
        return c0 + 2 * (c1c * np.exp(1j * th)).real + 2 * (c2c * np.exp(2j * th)).real
    sim_w = wave(main["rate_dc"], main["c1r"], main["c2r"])
    first = wave(0.0, c1_pred, 0.0)
    second = wave(pred["rate_dc"], c1_pred, c2_pred)
    scale = np.sqrt(np.mean((sim_w - sim_w.mean()) ** 2))
    row["two_harmonic_waveform_rms_err_first_order"] = float(np.sqrt(np.mean((sim_w - first) ** 2)) / scale)
    row["two_harmonic_waveform_rms_err_second_order"] = float(np.sqrt(np.mean((sim_w - second) ** 2)) / scale)
    ok = True
    for k in ("amp", "corr", "rate_dc", "rate_h1", "rate_h2"):  # magnitudes; complex check below
        conv = (lambda v: v / ts / (2 * np.pi)) if k == "corr" else (lambda v: v)
        rel = sim[k] / pred[k] - 1
        num = spread(k)
        row[k] = dict(sim=float(conv(sim[k])), pred=float(conv(pred[k])), abs_err=float(conv(sim[k] - pred[k])),
                      rel_err=float(rel), numerical=num)
        if k in ("amp", "corr", "rate_dc"):
            ok &= abs(rel) <= TOL and max(num.values()) <= NUM_TOL
    row["within_5pct"] = bool(ok)
    return row


def dop853_check(name, mu_s, block_s=2.5, sample_s=1e-4):
    """Re-integrate one settled block with scipy DOP853 (rtol 1e-11) from the RK4 state at the end of
    settling and compare the cycle statistics with the RK4 block."""
    from scipy.integrate import solve_ivp
    node = getattr(nodes, name)
    ts = node["to_seconds"]
    par_h, x_h, *_ = nf.hopf(node, *HOPF_BRACKET[name])
    c1 = nf.normal_form(node, par_h, x_h)["c1"]
    par = param_for_growth(node, mu_s * ts, x_h, par_h)
    x_eq = nf.equilibrium(node, par, x_h)
    m = nf.critical_modes(node, par, x_eq)
    R = np.sqrt(mu_s * ts / -c1.real)
    T_settle_s = max(30.0, 12.0 / (2 * mu_s))
    dt = DT[name]
    every = max(1, int(round(sample_s / ts / dt)))
    X, st = rk4_record(1 if name == "NMM1" else 2, (x_eq + 2 * (m["q"] * 1.5 * R).real).copy(), float(par),
                       float(dt), int(round(T_settle_s / ts / dt)), every)
    if st:
        raise FloatingPointError(f"{name}: settling guard failed ({st})")
    x_start = X[-1]
    t_eval = np.arange(0, block_s / ts, every * dt)
    sol = solve_ivp(lambda t, x: node["rhs"](x, par), (0, t_eval[-1]), x_start, method="DOP853",
                    rtol=1e-11, atol=1e-12, t_eval=t_eval)
    if not sol.success:
        raise RuntimeError(f"DOP853 failed: {sol.message}")
    Xd = sol.y.T
    Xr, st2 = rk4_record(1 if name == "NMM1" else 2, x_start.copy(), float(par), float(dt), len(t_eval) * every, every)
    if st2:
        raise FloatingPointError(f"{name}: RK4 guard failed ({st2})")
    Xr = Xr[:len(t_eval)]
    r_eq = rate_of(node, x_eq)[0]
    out = {}
    for lab, XX in (("dop853", Xd), ("rk4", Xr)):
        tc = cycles(t_eval, XX, x_eq, m["p"])
        out[lab] = cycle_stats(node, t_eval, XX, x_eq, m["p"], r_eq, tc)
    rel = {k: float(abs(out["rk4"][k] - out["dop853"][k]) / abs(out["dop853"][k])) for k in ("amp", "rate_dc", "rate_h1", "rate_h2")}
    rel["corr"] = float(abs(out["rk4"]["omega"] - out["dop853"]["omega"]) / abs(out["dop853"]["omega"] - m["lam"].imag))
    return rel


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    res = dict(meta=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                         numba=numba.__version__, dt_native=DT, tolerance=TOL, numerical_tolerance=NUM_TOL,
                         command="../.venv/bin/python sl_compare.py (from manuscript/code/ping)",
                         sources={f: sha(os.path.join(HERE, f)) for f in
                                  ("nodes.py", "normal_form.py", "sampler_nb.py", "sl_compare.py")}),
               primary=[], exploratory=[])
    for name in ("NMM1", "NMM2"):
        for mu in MUS_PRIMARY + MUS_EXPLORATORY:
            row = compare_point(name, mu)
            (res["primary"] if mu in MUS_PRIMARY else res["exploratory"]).append(row)
            print(name, mu, "ok" if row["within_5pct"] else "OUT",
                  {k: round(row[k]["rel_err"], 4) for k in ("amp", "corr", "rate_dc", "rate_h1", "rate_h2")},
                  {k: round(max(row[k]["numerical"].values()), 5) for k in ("amp", "corr", "rate_dc")},
                  "complex h1/h2 %.4f/%.4f, two-harmonic waveform rms 1st/2nd %.4f/%.4f" % (
                      row["rate_h1_complex_rel_err"], row["rate_h2_complex_rel_err"],
                      row["two_harmonic_waveform_rms_err_first_order"], row["two_harmonic_waveform_rms_err_second_order"]), flush=True)
    res["dop853_check"] = {f"{n}_mu{mu}": dop853_check(n, mu) for n in ("NMM1", "NMM2") for mu in (0.3, 3.0)}
    print("DOP853 vs RK4 (relative):", json.dumps(res["dop853_check"]), flush=True)
    json.dump(res, open(os.path.join(OUT, "deterministic_cycle.json"), "w"), indent=1)
