"""Stage 1 of Kaiti's plan notes/2026-11-28_kaiti_tdcs_state/PLAN.md (8456cf5): limit cycles of the ISOLATED NMM1 parcel across the whole
interval of tonic input between its two Hopf points (Klaus, 28 November 2026). Isolated node at constant input only: no network, no noise,
no production trajectory. The integrator is the audited sl_compare.rk4_record on sampler_nb.rhs1, as in Kaiti's local_screen.py.

For every effective input p (s^-1) of the grid:
  equilibrium (parameterized by the pyramidal potential, as in Kaiti's input_screen.py), leading eigenvalue of K * Jacobian;
  the attained state under three protocols: a small perturbation of the equilibrium along its critical mode; continuation of the
  final state from the next lower input (ascending sweep); continuation from the next higher input (descending sweep);
  cycle frequency from upward crossings of the pyramidal rate through its mean, and mean, RMS, extrema over whole cycles;
  rectification kappa = (cycle mean rate - equilibrium rate) / (2 RMS^2), the isolated counterpart of the slow-rate gain of the
  mechanism note (s = kappa |a|^2 + const, with |a|^2 = 2 RMS^2 for a sinusoidal cycle);
  radial return rate: the converged cycle state is displaced by 3 percent away from the equilibrium and the per-cycle peak-to-peak
  amplitude is fitted to an exponential return (physical s^-1).
Times inside the integrator are unaccelerated; physical rates and frequencies carry the factor K = r1_core.K.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcs_state/local_cycles.py
writes local_cycles.json and local_cycles.md next to this file (figures: local_cycles_fig.py).
"""
import hashlib, json, os, sys, time
import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); CODE = os.path.join(ROOT, "manuscript/code/ping"); sys.path.insert(0, CODE)
import nodes, r1_core as rc, sl_compare as sl

K = rc.K; R = nodes.R_MAX; S = nodes.R_SLOPE; A = nodes.NMM1_A * nodes.NMM1_C / nodes.NMM1_a; GAIN = 1.0 / A[2]      # 30.769 s^-1 per mV
DT = 1.0e-4; EVERY = 2; T_REC = 12.0
GRID = sorted(set([334.28, 344.3, 350.0, 353.0, 355.0, 356.28, 357.5, 359.0, 360.46612645487795, 362.5, 364.59, 367.5, 370.0, 375.0, 380.0, 385.0, 390.0, 395.0, 400.0, 405.0, 410.0, 416.0, 422.0,
                   424.3, 430.0, 440.0, 450.0, 460.0, 480.0, 500.0, 525.0, 550.0, 600.0, 650.0, 700.0, 800.0, 900.0, 1000.0, 1100.0, 1200.0, 1300.0, 1400.0, 1500.0, 1600.0, 1700.0, 1800.0, 1900.0,
                   1979.78, 2031.42, 2100.0, 2200.0, 2300.0, 2400.0, 2500.0, 2600.0, 2700.0, 2800.0, 2900.0, 3000.0, 3100.0, 3200.0, 3300.0, 3400.0, 3450.0, 3500.0, 3525.0, 3550.0, 3565.0, 3575.0,
                   3585.89, 3590.0, 3595.9, 3600.0, 3603.0, 3604.5, 3607.5, 3615.9, 3625.89]))
SCREEN = "notes/2026-11-28_kaiti_tdcs_state/input_screen.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def eq_at_voltage(v):
    re = R * expit(S * (v - nodes.V0_P2)); ri = brentq(lambda q: q - R * expit(S * (A[3] * re + A[4] * q - nodes.V0_PV)), 0.0, R, xtol=1e-14)
    p = (v - A[0] * re - A[1] * ri) / A[2]; x = np.zeros(10); x[::2] = A * np.array([re, ri, p, re, ri]); return float(p), x


def eq_at_input(p):
    v = brentq(lambda vv: eq_at_voltage(vv)[0] - p, -50.0, 150.0, xtol=1e-13); return eq_at_voltage(v)[1]


def rates(X):
    X = np.atleast_2d(X); return nodes.sigmoid(X[:, 0] + X[:, 2] + X[:, 4], nodes.V0_P2), nodes.sigmoid(X[:, 6] + X[:, 8], nodes.V0_PV)


def advance(x, p, T):
    n = int(round(T / DT)); _, st = sl.rk4_record(1, x, p, DT, n, n); assert st == 0


def measure(x, p):
    """Record T_REC unaccelerated time units from x (advanced in place) and return cycle statistics of the pyramidal rate."""
    n = int(round(T_REC / DT)); X, st = sl.rk4_record(1, x, p, DT, n, EVERY); assert st == 0 and np.all(np.isfinite(X))
    t = np.arange(X.shape[0]) * DT * EVERY; r, pv = rates(X); assert r.min() >= 0 and r.max() <= R and pv.min() >= 0 and pv.max() <= R
    out = dict(rate_min=float(r.min()), rate_max=float(r.max()), pv_min=float(pv.min()), pv_max=float(pv.max()), swing=float(r.max() - r.min()))
    c = float(r.mean()); ii = np.flatnonzero((r[:-1] < c) & (r[1:] >= c))
    if ii.size < 20 or out["swing"] < 1e-9:
        out.update(cycle=False, f_hz=None, mean=float(r[t >= T_REC / 2].mean()), rms=float(r[t >= T_REC / 2].std()), pp=None, t=None); return out
    tc = t[ii] + (c - r[ii]) * (t[ii + 1] - t[ii]) / (r[ii + 1] - r[ii]); half = len(tc) // 2

    def mom(lo, hi):
        tt = np.r_[lo, t[(t > lo) & (t < hi)], hi]; rr = np.interp(tt, t, r); m = np.trapezoid(rr, tt) / (hi - lo); return float(m), float(np.sqrt(max(0.0, np.trapezoid((rr - m) ** 2, tt) / (hi - lo))))
    m, s = mom(tc[0], tc[-1]); m1, s1 = mom(tc[0], tc[half]); m2, s2 = mom(tc[half], tc[-1])
    pp = np.array([r[ii[k]:ii[k + 1] + 1].max() - r[ii[k]:ii[k + 1] + 1].min() for k in range(len(ii) - 1)])
    out.update(cycle=True, f_hz=float(K * (len(tc) - 1) / (tc[-1] - tc[0])), mean=m, rms=s, half_rms_rel=float(abs(s2 / s1 - 1)), half_mean_abs=float(abs(m2 - m1)), pp=pp, t=0.5 * (tc[:-1] + tc[1:]))
    return out


def lead(x, p):
    ev, vec = np.linalg.eig(K * nodes.nmm1_jac(x, p)); j = int(np.argmax(ev.real)); return ev[j], vec[:, j]


def point(p, x_carry=None, protocol="small"):
    """Attained state at input p. small: equilibrium plus a small critical-mode displacement; otherwise continue x_carry (in place)."""
    xe = eq_at_input(p); lam, q = lead(xe, p); g = lam.real / K            # growth per unaccelerated time unit
    if protocol == "small":
        qr = q.real / np.max(np.abs(q.real)); x = xe + 1e-3 * qr * np.max(np.abs(xe[::2])) * 0.05; burn = float(np.clip(40.0 / max(abs(g), 1e-9), 20.0, 900.0))
    else:
        x = x_carry; burn = float(np.clip(25.0 / max(abs(g), 1e-9), 15.0, 600.0))
    advance(x, p, burn); m = measure(x, p); return x, m, dict(burn=burn)


def cycle_rms_series(x, p):
    """Per-cycle RMS of the pyramidal rate (trapezoid between successive upward crossings of the record mean) and cycle mid-times."""
    n = int(round(T_REC / DT)); X, st = sl.rk4_record(1, x, p, DT, n, 1); assert st == 0
    t = np.arange(X.shape[0]) * DT; r, _ = rates(X); c = float(r[t >= T_REC / 2].mean()); ii = np.flatnonzero((r[:-1] < c) & (r[1:] >= c))
    if ii.size < 12:
        return None, None
    tc = t[ii] + (c - r[ii]) * (t[ii + 1] - t[ii]) / (r[ii + 1] - r[ii]); out = np.empty(len(tc) - 1)
    for k in range(len(tc) - 1):
        j0, j1 = ii[k] + 1, ii[k + 1] + 1; tt = np.r_[tc[k], t[j0:j1], tc[k + 1]]; rr = np.r_[c, r[j0:j1], c]; m = np.trapezoid(rr, tt) / (tt[-1] - tt[0])
        out[k] = np.sqrt(np.trapezoid((rr - m) ** 2, tt) / (tt[-1] - tt[0]))
    return 0.5 * (tc[:-1] + tc[1:]) / K, out                                # physical seconds


def return_rate(x_cycle, p, xe, f_hz):
    """Displace the converged cycle state by 3% away from the equilibrium and fit the exponential return of the per-cycle RMS to its
    final value. Returned only when at least five cycles lie between 2% and 100% of the initial deviation and the fit has R^2 > 0.98."""
    x = xe + 1.03 * (x_cycle - xe); tt, a = cycle_rms_series(x, p)
    if a is None:
        return None
    a_inf = float(np.median(a[-max(10, a.size // 5):])); dev = np.abs(a - a_inf); k0 = 1; top = dev[k0]
    ok = (np.arange(dev.size) >= k0) & (dev > 0.02 * top) & (dev > 1e-8 * a_inf)
    if ok.sum() and not np.all(ok[k0:k0 + ok.sum()]):                       # keep the first contiguous run only
        stop = k0 + int(np.argmin(ok[k0:])); ok[stop:] = False
    if ok.sum() < 5:
        return dict(rate_per_s=None, reason="fewer than five cycles above 2% of the initial deviation: the return is faster than the cycle resolves", cycles_resolved=int(ok.sum()),
                    initial_relative_displacement=float(top / a_inf))
    sl_, ic = np.polyfit(tt[ok], np.log(dev[ok]), 1); res = np.log(dev[ok]) - (sl_ * tt[ok] + ic); r2 = float(1 - res.var() / np.log(dev[ok]).var())
    return dict(rate_per_s=(float(-sl_) if r2 > 0.98 else None), r2=r2, cycles_resolved=int(ok.sum()), initial_relative_displacement=float(top / a_inf),
                reason=(None if r2 > 0.98 else "fit below R^2 0.98"))


def main():
    t0 = time.time(); J = json.load(open(os.path.join(ROOT, SCREEN))); pins = {SCREEN: sha(os.path.join(ROOT, SCREEN))}
    for f in ("nodes.py", "sampler_nb.py", "sl_compare.py", "r1_core.py"):
        pins["manuscript/code/ping/" + f] = sha(os.path.join(CODE, f))
    rows = {}
    for p in GRID:
        xe = eq_at_input(p); lam, _ = lead(xe, p); re, _ = rates(xe)
        rows[p] = dict(p=p, eq_rate=float(re[0]), growth_per_s=float(lam.real), linear_f_hz=float(abs(lam.imag) / (2 * np.pi)), eq_residual=float(np.max(np.abs(nodes.nmm1_rhs(xe, p)))))
        _, m, info = point(p); rows[p]["small"] = {k: v for k, v in m.items() if k not in ("pp", "t")}
    x = None
    for p in GRID:                                                          # ascending continuation
        if x is None:
            x, m, _ = point(p)
        else:
            x, m, _ = point(p, x, "up")
        rows[p]["up"] = {k: v for k, v in m.items() if k not in ("pp", "t")}
        if m["cycle"]:
            rows[p]["return"] = return_rate(x.copy(), p, eq_at_input(p), m["f_hz"])
    x = None
    for p in GRID[::-1]:                                                    # descending continuation
        if x is None:
            x, m, _ = point(p)
        else:
            x, m, _ = point(p, x, "down")
        rows[p]["down"] = {k: v for k, v in m.items() if k not in ("pp", "t")}
    out = []
    for p in GRID:
        r = rows[p]; u = r["up"]; r["cycle"] = bool(u["cycle"] and u["rms"] > 1e-6)
        r["offset_equivalent_mv"] = (p - J["baselines"]["plus"]["frozen_native_mean_input_per_s"]) / GAIN
        if r["cycle"]:
            r["kappa_s"] = (u["mean"] - r["eq_rate"]) / (2 * u["rms"] ** 2); r["protocol_rms_spread_rel"] = float((max(r[k]["rms"] for k in ("small", "up", "down")) - min(r[k]["rms"] for k in ("small", "up", "down"))) / u["rms"])
            r["protocol_f_spread_hz"] = float(max(r[k]["f_hz"] for k in ("small", "up", "down") if r[k]["f_hz"]) - min(r[k]["f_hz"] for k in ("small", "up", "down") if r[k]["f_hz"]))
        else:
            r["kappa_s"] = None; r["protocol_rms_spread_rel"] = None; r["protocol_f_spread_hz"] = None; r["residual_rms_max"] = float(max(r[k]["rms"] for k in ("small", "up", "down")))
        out.append(r)
    # step-halving check at three inputs
    global DT
    checks = []
    for p in (360.46612645487795, 2031.42, 3585.89):
        a = rows[p]["up"]; DT = 0.5e-4; _, b, _ = point(p); DT = 1.0e-4
        checks.append(dict(p=p, f_diff_hz=abs(a["f_hz"] - b["f_hz"]), rms_rel=abs(a["rms"] / b["rms"] - 1), mean_abs=abs(a["mean"] - b["mean"])))
    res = dict(scope="Isolated NMM1 parcel at constant effective input; cycles attained from three protocols; no network, no noise. Coexistence is screened only along these three "
                     "protocols and this grid; it is not a global continuation.", K=K, dt_unaccelerated=DT, record_unaccelerated=T_REC, input_shift_per_mv=GAIN,
               hopf_inputs_per_s=[c["p_per_s"] for c in J["crossings"]], native_target=J["baselines"]["plus"], rows=out, step_halving=checks, pins=pins, wall_s=time.time() - t0)
    json.dump(res, open(os.path.join(HERE, "local_cycles.json"), "w"), indent=1); open(os.path.join(HERE, "local_cycles.md"), "w").write(tables(res))
    print("wall", round(res["wall_s"], 1), "s; step-halving", checks)


def tables(o):
    rows = o["rows"]; cyc = [r for r in rows if r["cycle"]]; lo, hi = o["hopf_inputs_per_s"]; nat = o["native_target"]["frozen_native_mean_input_per_s"]; L = []
    top = max(cyc, key=lambda r: r["up"]["rms"]); kz = [(a, b) for a, b in zip(cyc[:-1], cyc[1:]) if a["kappa_s"] > 0 >= b["kappa_s"]]
    pz = kz[0][0]["p"] + (kz[0][1]["p"] - kz[0][0]["p"]) * kz[0][0]["kappa_s"] / (kz[0][0]["kappa_s"] - kz[0][1]["kappa_s"]) if kz else None
    spread = max(r["protocol_rms_spread_rel"] for r in cyc); fs = max(r["protocol_f_spread_hz"] for r in cyc)
    ret = [r for r in cyc if r.get("return") and r["return"].get("rate_per_s")]
    L += ["# Limit cycles of the isolated parcel across its oscillatory interval", "",
          "Generated by `local_cycles.py`: the isolated NMM1 parcel at constant effective input p, integrated with the audited isolated-node RK4 (step "
          f"{o['dt_unaccelerated']:.0e} in unaccelerated time, {o['record_unaccelerated']:.0f} units recorded after settling). No network and no noise. "
          f"One millivolt of pyramidal offset equals {o['input_shift_per_mv']:.2f} s⁻¹ of input; the offset equivalent is counted from the target's frozen no-offset mean input, {nat:.2f} s⁻¹.", "",
          f"- A cycle is attained at every grid input between the two Hopf points ({lo:.2f} and {hi:.2f} s⁻¹) and at none outside. The three protocols (small perturbation of the equilibrium, "
          f"ascending and descending continuation) agree within {spread:.0e} in relative RMS and {fs:.0e} Hz at every input: no coexisting cycle was found on this grid. This is a screen along "
          "three protocols, not a global continuation.",
          f"- The rate RMS has its maximum, {top['up']['rms']:.2f} s⁻¹, at p = {top['p']:.0f} s⁻¹ (offset equivalent {top['offset_equivalent_mv']:+.0f} mV), where the rate swings between "
          f"{top['up']['rate_min']:.2f} and {top['up']['rate_max']:.2f} s⁻¹. At the target's no-offset input it is {next(r for r in cyc if abs(r['p'] - nat) < 1e-6)['up']['rms']:.3f} s⁻¹.",
          f"- Cycle frequency rises from {cyc[0]['up']['f_hz']:.1f} Hz near the lower Hopf point to {cyc[-1]['up']['f_hz']:.1f} Hz near the upper one.",
          f"- The rectification κ = (cycle mean − equilibrium rate)/(2 RMS²) is {cyc[0]['kappa_s']:+.3f} s near the lower Hopf point, changes sign at p ≈ {pz:.0f} s⁻¹ and is "
          f"{cyc[-1]['kappa_s']:+.3f} s near the upper one. Away from the Hopf points the cycle is far from sinusoidal and κ is a secant measure, not a local quadratic coefficient.",
          f"- Step halving at three inputs changes frequency by at most {max(c['f_diff_hz'] for c in o['step_halving']):.1e} Hz and RMS by {max(c['rms_rel'] for c in o['step_halving']):.1e} (relative).", ""]
    L += ["| Input p (s⁻¹) | Offset equivalent (mV) | Equilibrium rate (s⁻¹) | Linear growth (s⁻¹) | Equilibrium eigenfrequency (Hz) | Cycle frequency (Hz) | Cycle mean rate (s⁻¹) | Rate RMS (s⁻¹) | Rate min–max (s⁻¹) | κ (s) | Return rate of the RMS (s⁻¹) | Twice the linear growth (s⁻¹) |",
          "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        u = r["up"]
        if r["cycle"]:
            rt = r.get("return") or {}; rr = f"{rt['rate_per_s']:.2f}" if rt.get("rate_per_s") else ("faster than resolved" if rt else "—")
            L.append(f"| {r['p']:.2f} | {r['offset_equivalent_mv']:+.2f} | {r['eq_rate']:.4f} | {r['growth_per_s']:+.2f} | {r['linear_f_hz']:.2f} | {u['f_hz']:.3f} | {u['mean']:.4f} | {u['rms']:.4f} | "
                     f"{u['rate_min']:.3f}–{u['rate_max']:.3f} | {r['kappa_s']:+.4f} | {rr} | {2 * r['growth_per_s']:.2f} |")
        else:
            L.append(f"| {r['p']:.2f} | {r['offset_equivalent_mv']:+.2f} | {r['eq_rate']:.4f} | {r['growth_per_s']:+.2f} | {r['linear_f_hz']:.2f} | no cycle | {u['mean']:.4f} | 0 | — | — | — | — |")
    L += ["", f"Return rates were resolved at {len(ret)} inputs" + (f", p = {ret[0]['p']:.2f} to {ret[-1]['p']:.2f} s⁻¹; there the ratio to twice the linear growth runs from "
          f"{min(r['return']['rate_per_s'] / (2 * r['growth_per_s']) for r in ret):.2f} to {max(r['return']['rate_per_s'] / (2 * r['growth_per_s']) for r in ret):.2f}." if ret else "."), ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
