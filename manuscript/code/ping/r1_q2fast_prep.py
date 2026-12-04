"""Test B preparation (Kaiti's fast-input specification notes/2026-10-22_kaiti_fast_input/proposal.md, 82aff90): an independent
check of the fast-transmission filter pair and a demonstration of the high-rate delivered-signal measurement on retained T13 data.
No neural trajectories are integrated and nothing is released.

Filters (pole angular frequency wc = 2 pi 5 rad/s, sender deviation d = r - m):
    L(s) = wc^2 / (s + wc)^2          dq1/dt = wc (d - q1), dq2/dt = wc (q1 - q2), deliver q2
    S_fast(s) = (wc - s) / (wc + s)   deliver 2 q1 - d  (S_fast = 2 wc / (s + wc) - 1)

(1) analytic: L / S_fast real and positive at every frequency, unit |S_fast|, DC gain 1, the composite -3-dB frequency;
(2) executable: the real-state equations integrated by RK4 at 0.25 ms (written here, not imported from filter_check.py), sinusoid
    fits against the analytic transfer at 0.01-200 Hz, and bitwise constant-input preservation;
(3) measurement: the 2-s raw P2 sender rates of all 82 regions at 0.25 ms retained in the T13 native exports give the native raw
    delivered deviation d and incoming term C = G W d; L and S_fast are applied to d by the same RK4 (inputs linearly interpolated at
    the half steps), and Welch band powers over [1, 10), [10, 25), [25, 60), [60, 120), [120, 200) Hz are compared. The excerpts are
    open-loop: they show what the measurement resolves and how much fast power the delivered signal carries, not the closed-loop B result.

    ../.venv/bin/python r1_q2fast_prep.py     # writes notes/2026-10-22_klaus_fast_prep/prep.json
"""
import json, os, sys, time
import numpy as np
from scipy.signal import welch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_stage3 as s3, r1_q2 as q2

OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_fast_prep"); DT = 2.5e-4; FC = 5.0; WC = 2 * np.pi * FC
FAST_BANDS = ((1.0, 10.0), (10.0, 25.0), (25.0, 60.0), (60.0, 120.0), (120.0, 200.0))


def L_tf(f):
    s = 2j * np.pi * np.asarray(f, float); return WC ** 2 / (s + WC) ** 2


def S_tf(f):
    s = 2j * np.pi * np.asarray(f, float); return (WC - s) / (WC + s)


def rk4_filter(d_at, n, dt, d0):
    """RK4 of q' = A q + B d(t) for the two-pole cascade; d_at(k, frac) gives the input at step k plus frac*dt. Returns the post-step
    L and S_fast outputs (shape (2, n)), with q initialized at the equilibrium of d0."""
    q1 = np.full_like(np.atleast_1d(d0), d0, dtype=float); q2_ = q1.copy(); outL = np.empty((n,) + q1.shape); outS = np.empty((n,) + q1.shape)
    def f(a, b, u):
        return WC * (u - a), WC * (a - b)
    for k in range(n):
        u0 = d_at(k, 0.0); uh = d_at(k, 0.5); u1 = d_at(k, 1.0)
        k1 = f(q1, q2_, u0); k2 = f(q1 + 0.5 * dt * k1[0], q2_ + 0.5 * dt * k1[1], uh); k3 = f(q1 + 0.5 * dt * k2[0], q2_ + 0.5 * dt * k2[1], uh); k4 = f(q1 + dt * k3[0], q2_ + dt * k3[1], u1)
        q1 = q1 + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); q2_ = q2_ + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        outL[k] = q2_; outS[k] = 2 * q1 - u1
    return outL, outS


def analytic():
    f = np.array([0.0, 0.01, 0.1, 1.0, 3.2179712645279137, 5.0, 10.0, 30.0, 41.0, 82.0, 200.0]); L = L_tf(f); S = S_tf(f); R = L / S
    w = 2 * np.pi * np.geomspace(1e-3, 2000, 200001); ph = np.unwrap(np.angle(S_tf(w / (2 * np.pi)))); gd = -np.gradient(ph, w)
    rows = [dict(f_hz=float(ff), L_power=float(abs(l) ** 2), S_power=float(abs(s_) ** 2), shared_phase_deg=float(np.degrees(np.angle(s_))), L_over_S_real=float(r.real), L_over_S_imag=float(r.imag),
                 group_delay_s=float(gd[np.argmin(abs(w / (2 * np.pi) - ff))]) if ff > 0 else float(2 / WC)) for ff, l, s_, r in zip(f, L, S, R)]
    fx = np.geomspace(1e-3, 2000, 100001); Rx = L_tf(fx) / S_tf(fx); Lx = abs(L_tf(fx)) ** 2
    f3 = fx[np.argmin(abs(Lx - 0.5))]
    return dict(rows=rows, max_abs_imag_L_over_S=float(np.max(abs(Rx.imag) / abs(Rx))), min_real_L_over_S=float(Rx.real.min()), max_abs_S_minus_1=float(np.max(abs(abs(S_tf(fx)) - 1))),
                composite_3db_hz_grid=float(f3), composite_3db_hz_exact=float(FC * np.sqrt(np.sqrt(2) - 1)), slow_band_L_power_min=float(Lx[(fx >= 0.01) & (fx <= 0.1)].min()))


def executable():
    rows = []
    for f in (0.01, 0.1, 1.0, 5.0, 10.0, 30.0, 41.0, 82.0, 200.0):
        n_per = 1.0 / f; t_set = 2.0; t_fit = max(3 * n_per, 0.5); n = int(round((t_set + t_fit) / DT))
        outL, outS = rk4_filter(lambda k, fr: np.sin(2 * np.pi * f * (k + fr) * DT), n, DT, 0.0); t = DT * np.arange(1, n + 1); sel = t > t_set
        mL = q2.fit_sine(outL[sel, 0], t[sel], f); mS = q2.fit_sine(outS[sel, 0], t[sel], f); aL = complex(L_tf(f)); aS = complex(S_tf(f))
        rows.append(dict(f_hz=f, L_abs_err=abs(mL - aL), S_abs_err=abs(mS - aS), L_measured=[mL.real, mL.imag], L_analytic=[aL.real, aL.imag], S_measured=[mS.real, mS.imag], S_analytic=[aS.real, aS.imag]))
    cL, cS = rk4_filter(lambda k, fr: 0.3, int(round(5.0 / DT)), DT, 0.3)
    return dict(rows=rows, max_L_abs_err=max(r["L_abs_err"] for r in rows), max_S_abs_err=max(r["S_abs_err"] for r in rows),
                constant_preserved_bitwise=dict(L=bool(np.all(cL == 0.3)), S=bool(np.all(cS == 0.3))))


def bandpow(y, fs):
    f, P = welch(y, fs=fs, window="hann", nperseg=int(0.5 * fs), noverlap=int(0.25 * fs), detrend="constant", axis=-1)
    df = f[1] - f[0]; return np.stack([P[..., (f >= lo) & (f < hi)].sum(-1) * df for lo, hi in FAST_BANDS], -1), float(P.sum(-1).mean() * df)


def measurement():
    S = s3.setup(); W = np.asarray(S["net"]["W"], float); G = q2.G_Q2; m = np.broadcast_to(np.asarray(S["parent"]["m"], float), (S["net"]["N"],)); out = {}
    for ic in q2.ICS_Q2:
        nid = f"s3b_q2native_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms"; z = np.load(os.path.join(q2.OUT, "signals", nid, "excerpts_native.npz")); res = {}
        for w in (1, 2):
            a = np.asarray(z[f"w{w}_rate_raw_all82"], float); t = np.asarray(z[f"w{w}_t_raw_s"], float); d = a - m[:, None]; n = d.shape[1]
            if not np.allclose(np.diff(t), DT, rtol=0, atol=1e-9):
                raise RuntimeError("raw excerpt is not on the 0.25-ms grid")
            def d_at(k, fr, d=d):
                k0 = min(k, n - 1); k1 = min(k + 1, n - 1); return d[:, k0] * (1 - fr) + d[:, k1] * fr
            outL, outS = rk4_filter(d_at, n, DT, d[:, 0]); yL = outL.T; yS = outS.T
            skip = int(round(0.5 / DT)); sl = slice(skip, None)            # the 0.5-s start covers the 64-ms DC group delay several times
            sig = dict(d_native=d, d_L=yL, d_S=yS, C_native=G * W @ d, C_L=G * W @ yL, C_S=G * W @ yS)
            bp = {k: bandpow(v[:, sl], 1 / DT) for k, v in sig.items()}
            ratio = lambda num, den: np.median(bp[num][0] / bp[den][0], axis=0).tolist()
            res[f"w{w}"] = dict(t_start_s=float(t[0]), seconds_analyzed=float((n - skip) * DT), bands_hz=[list(b) for b in FAST_BANDS],
                                median_band_power=dict((k, np.median(v[0], axis=0).tolist()) for k, v in bp.items()),
                                median_total_variance=dict((k, float(np.median(np.var(v[:, sl], axis=1)))) for k, v in sig.items()),
                                fast_fraction_of_C_native_variance=float(np.median(bp["C_native"][0].sum(-1) / np.var(sig["C_native"][:, sl], axis=1))),
                                L_over_native_C=ratio("C_L", "C_native"), S_over_native_C=ratio("C_S", "C_native"), L_over_S_C=ratio("C_L", "C_S"))
        out[f"ic{ic}"] = res
    return out


def main():
    os.makedirs(OUT, exist_ok=True); t0 = time.time()
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec="82aff90", pole_hz=FC, dt_s=DT, analytic=analytic(), executable=executable(), measurement_open_loop=measurement())
    ex = out["executable"]; an = out["analytic"]
    out["pass_all"] = bool(an["max_abs_imag_L_over_S"] < 1e-12 and an["min_real_L_over_S"] > 0 and an["max_abs_S_minus_1"] < 1e-12 and ex["max_L_abs_err"] < 1e-6 and ex["max_S_abs_err"] < 1e-6
                           and all(ex["constant_preserved_bitwise"].values()))
    out["wall_s"] = time.time() - t0
    with open(os.path.join(OUT, "prep.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(dict(analytic={k: v for k, v in an.items() if k != "rows"}, executable={k: v for k, v in ex.items() if k != "rows"}, pass_all=out["pass_all"]), indent=1, default=float))
    for ic, r in out["measurement_open_loop"].items():
        for w, v in r.items():
            print(ic, w, "fast frac C", round(v["fast_fraction_of_C_native_variance"], 4), "L/native", [f"{x:.2e}" for x in v["L_over_native_C"]], "S/native", [f"{x:.3f}" for x in v["S_over_native_C"]])
            print("   median band power C_native", [f"{x:.3g}" for x in v["median_band_power"]["C_native"]], "var", f"{v['median_total_variance']['C_native']:.3g}")


if __name__ == "__main__":
    main()
