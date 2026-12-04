"""Feasibility of the positive fast-transmission pair in Kaiti's isolation_results_review.md (460601b): four cascaded causal 100-ms
uniform averages B(s) = [(1 - exp(-s tau))/(s tau)]^4 against the matched pure delay D(s) = exp(-2 tau s). No neural integration.

Proposed discrete transfer at the fixed step dt = 0.25 ms (M = tau/dt = 400 samples, d_n = r_n - m the post-step sender deviation):
    box 1:      b1_n = (1/M) sum_{k=2}^{M+1} d_{n-k}          (lag starts at 2 samples)
    boxes 2-4:  bj_n = (1/M) sum_{k=0}^{M-1} b(j-1)_{n-k}
    delay:      y^D_n = d_{n - L},  L = 2 + 4 (M - 1)/2 = 800 samples = 0.2 s = 2 tau
so that y^B/y^D = [sin(M w dt/2) / (M sin(w dt/2))]^4 >= 0 exactly (Dirichlet kernel to the fourth power), both with unit DC gain and the
same 800-sample delay. The 2-sample lead lets both outputs at step n + 1 and n + 2 be known before step n is integrated: the delivered
signal at the RK4 stage times t_n + theta dt is the linear interpolation (1 - theta) y_n + theta y_{n+1} (theta = 0, 1/2, 1), identical
in both arms, so the phase match is unaffected; the interpolation weights are convex, so positivity is kept (m + y >= 0 whenever
r >= 0 in the history). Prehistory: d_k = d_0 for k < 0. History: one ring buffer of length 2 + M per box stage plus one of length
L + 2 for the delay, per parcel; running sums are recomputed exactly every M samples to bound accumulated rounding.

    ../.venv/bin/python r1_q2box_prep.py     # writes notes/2026-10-22_klaus_fast_prep/box_prep.json
"""
import json, os, sys, time
import numpy as np
from numba import njit
from scipy.signal import welch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_stage3 as s3, r1_q2 as q2

OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_fast_prep"); DT = 2.5e-4; TAU = 0.1; M = int(round(TAU / DT)); LEAD = 2; L = LEAD + 4 * (M - 1) // 2
FAST_BANDS = ((1.0, 10.0), (10.0, 25.0), (25.0, 60.0), (60.0, 120.0), (120.0, 200.0))


def B_analytic(f):
    x = np.pi * np.asarray(f, float) * TAU; return np.sinc(np.asarray(f, float) * TAU) ** 4 * np.exp(-1j * 4 * x)      # [(1 - e^{-s tau})/(s tau)]^4 = sinc^4 e^{-2 i w tau}


def D_analytic(f):
    return np.exp(-2j * np.pi * np.asarray(f, float) * 2 * TAU)


def B_discrete(f):
    w = 2 * np.pi * np.asarray(f, float) * DT; z1 = np.exp(-1j * w)
    with np.errstate(invalid="ignore", divide="ignore"):
        box = np.where(np.abs(w) < 1e-15, 1.0 + 0j, (1 - z1 ** M) / (M * (1 - z1)))
    return z1 ** LEAD * box ** 4


def D_discrete(f):
    return np.exp(-1j * 2 * np.pi * np.asarray(f, float) * DT * L)


@njit(cache=True)
def stream(d, d0, kind):
    """The proposed streaming implementation on one channel: kind 0 box cascade, kind 1 delay. Returns y_n for n = 0..len(d)-1, with
    prehistory d0. Box stage j keeps a ring of its last M inputs and their running sum (recomputed exactly every M samples)."""
    n = d.size; out = np.empty(n)
    if kind == 1:
        ring = np.full(L + 1, d0); p = 0
        for i in range(n):
            ring[p] = d[i]; p = (p + 1) % (L + 1); out[i] = ring[p]              # ring[p] now holds d_{i - L}
        return out
    lead = np.full(LEAD + 1, d0); pl = 0
    rings = np.full((4, M), d0); sums = np.full(4, d0 * M); pos = 0
    for st in range(4):
        acc = 0.0
        for k in range(M):
            acc += rings[st, k]
        sums[st] = acc
    for i in range(n):
        lead[pl] = d[i]; pl = (pl + 1) % (LEAD + 1); x = lead[pl]                # d_{i - LEAD}
        for st in range(4):
            old = rings[st, pos]; rings[st, pos] = x; sums[st] += x - old
            x = sums[st] / M
        pos += 1
        if pos == M:
            pos = 0
            for st in range(4):
                acc = 0.0
                for k in range(M):
                    acc += rings[st, k]
                sums[st] = acc
        out[i] = x
    return out


def direct(d, d0, kind):
    """Reference by explicit convolution with the prehistory padded."""
    n0 = 4 * M + L + 10; pad = np.concatenate([np.full(n0, d0), d])         # prehistory longer than the cascade support
    if kind == 1:
        return pad[n0 - L:n0 - L + d.size]
    x = np.concatenate([np.full(LEAD, d0), pad[:-LEAD]])
    k = np.ones(M) / M
    for _ in range(4):
        x = np.convolve(x, k)[:x.size]
    return x[n0:]


def fit_gain(y, n0, f):
    t = DT * np.arange(y.size); sel = slice(n0, None); return q2.fit_sine(y[sel], t[sel], f)


def main():
    t_all = time.time(); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec="460601b", tau_s=TAU, dt_s=DT, M=M, lead_samples=LEAD, delay_samples=L, delay_s=L * DT)
    # 1. transfer table: analytic vs proposed discrete, phase match, interpolation factor at the half-step stages
    fs_ = np.array([0.0, 0.01, 0.1, 1.0, 5.0, 10.0, 25.0, 30.0, 41.0, 60.0, 82.0, 120.0, 200.0]); rows = []
    for f in fs_:
        Ba = B_analytic(f); Bd = B_discrete(f); Da = D_analytic(f); Dd = D_discrete(f); R = Bd / Dd
        rows.append(dict(f_hz=float(f), B_power_analytic=float(abs(Ba) ** 2), B_power_discrete=float(abs(Bd) ** 2), B_rel_power_err=(float(abs(abs(Bd) ** 2 / abs(Ba) ** 2 - 1)) if abs(Ba) ** 2 > 1e-30 else None),
                         ratio_real=float(R.real), ratio_imag=float(R.imag), half_step_interp_factor=float(np.cos(np.pi * f * DT)),
                         delay_phase_err_rad=float(np.angle(Dd / Da))))
    fx = np.linspace(0, 2000, 400001); Rx = B_discrete(fx) / D_discrete(fx); band = (fx >= 25) & (fx <= 60)
    out["transfer"] = dict(rows=rows, max_abs_imag_ratio=float(np.max(np.abs(Rx.imag))), min_real_ratio=float(Rx.real.min()),
                           slow_band_power_min_discrete=float(np.min(np.abs(B_discrete(fx[(fx >= 0.01) & (fx <= 0.1)])) ** 2)) if np.any((fx >= 0.01) & (fx <= 0.1)) else None,
                           slow_power_0p1hz_discrete=float(abs(B_discrete(0.1)) ** 2), slow_power_0p1hz_analytic=float(abs(B_analytic(0.1)) ** 2),
                           band_25_60_power_max_discrete=float(np.max(np.abs(B_discrete(fx[band])) ** 2)), band_25_60_power_max_analytic=float(np.max(np.abs(B_analytic(fx[band])) ** 2)),
                           delay_mismatch_note="the discrete delay is 800 samples = 0.2 s exactly; the box cascade's group delay equals it exactly (ratio real)")
    # 2. streaming implementation against direct convolution, constants, sinusoid gains at the step points
    rng = np.random.default_rng(3); d = rng.standard_normal(200_000); d0 = 0.37
    out["streaming_vs_direct"] = {k: float(np.max(np.abs(stream(d, d0, i) - direct(d, d0, i)))) for k, i in (("box", 0), ("delay", 1))}
    for c in (0.3, -0.85, 412.0):
        yb = stream(np.full(50_000, c), c, 0); yd = stream(np.full(50_000, c), c, 1)
        out.setdefault("constant", {})[str(c)] = dict(box_max_abs_dev=float(np.max(np.abs(yb - c))), box_bitwise=bool(np.all(yb == c)), delay_bitwise=bool(np.all(yd == c)))
    sg = []
    for f in (0.1, 1.0, 10.0, 41.0, 82.0):
        n = int(round((1.0 + max(3.0 / f, 2.0)) / DT)); t = DT * np.arange(n); x = np.sin(2 * np.pi * f * t); n0 = int(round(1.0 / DT))
        gb = fit_gain(stream(x, 0.0, 0), n0, f); gd = fit_gain(stream(x, 0.0, 1), n0, f)
        sg.append(dict(f_hz=f, box_abs_err=float(abs(gb - complex(B_discrete(f)))), delay_abs_err=float(abs(gd - complex(D_discrete(f)))), box_gain=float(abs(gb)), box_gain_formula=float(abs(B_discrete(f)))))
    out["sinusoid_gains"] = sg
    # 3. positivity and open-loop leakage on the T13 native raw excerpts (all 82 regions, 2 s, 0.25 ms)
    S = s3.setup(); W = np.asarray(S["net"]["W"], float); G = q2.G_Q2; m = np.broadcast_to(np.asarray(S["parent"]["m"], float), (82,)); ex = {}
    for ic in q2.ICS_Q2:
        z = np.load(os.path.join(q2.OUT, "signals", f"s3b_q2native_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms", "excerpts_native.npz"))
        for w in (1, 2):
            a = np.asarray(z[f"w{w}_rate_raw_all82"], float); dd = a - m[:, None]
            yb = np.stack([stream(dd[j], dd[j, 0], 0) for j in range(82)]); yd = np.stack([stream(dd[j], dd[j, 0], 1) for j in range(82)])
            mid_b = 0.5 * (yb[:, :-1] + yb[:, 1:]); mid_d = 0.5 * (yd[:, :-1] + yd[:, 1:]); sk = int(round(0.5 / DT))
            def bp(x):
                f, P = welch(x[:, sk:], fs=1 / DT, window="hann", nperseg=int(0.5 / DT), noverlap=int(0.25 / DT), detrend="constant", axis=-1); df = f[1] - f[0]
                return np.stack([P[:, (f >= lo) & (f < hi)].sum(1) * df for lo, hi in FAST_BANDS], 1)
            Cn = G * W @ dd; Cb = G * W @ yb; Cd = G * W @ yd; pn = bp(Cn); pb = bp(Cb); pd = bp(Cd)
            ex[f"ic{ic}_w{w}"] = dict(raw_rate_min=float(a.min()), delivered_min_box=float((m[:, None] + yb).min()), delivered_min_delay=float((m[:, None] + yd).min()),
                                      delivered_min_box_halfstep=float((m[:, None] + mid_b).min()), delivered_min_delay_halfstep=float((m[:, None] + mid_d).min()),
                                      C_box_over_native=np.median(pb / pn, axis=0).tolist(), C_delay_over_native=np.median(pd / pn, axis=0).tolist(), C_box_over_delay=np.median(pb / pd, axis=0).tolist(),
                                      note="open loop on 2-s native excerpts, first 0.5 s discarded (the delay is 0.2 s); not a closed-loop result")
    out["open_loop_excerpts"] = ex
    # 4. memory and cost
    out["memory"] = dict(ring_values_per_parcel=4 * M + LEAD + 1 + L + 1, bytes_82_parcels=int(82 * (4 * M + LEAD + 1 + L + 1) * 8), y_record_float64_bytes_2400s=int(82 * rc.steps(2400.0, DT) * 8),
                         note="history rings are carried across segments with the neural state; the delivered y at the two future samples is computed once per step and reused by all four RK4 stages")
    out["pass_all"] = bool(out["transfer"]["max_abs_imag_ratio"] < 1e-12 and out["transfer"]["min_real_ratio"] >= -1e-15 and max(out["streaming_vs_direct"].values()) < 1e-12
                           and all(v["delay_bitwise"] and v["box_max_abs_dev"] < 1e-12 * max(1.0, abs(float(k))) for k, v in out["constant"].items())
                           and all(min(v["delivered_min_box"], v["delivered_min_delay"], v["delivered_min_box_halfstep"], v["delivered_min_delay_halfstep"]) >= 0 for v in ex.values()))
    out["wall_s"] = time.time() - t_all
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "box_prep.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps({k: v for k, v in out.items() if k not in ("open_loop_excerpts",)}, indent=1, default=float)[:6000])
    for k, v in ex.items():
        print(k, "min deliv box/delay", round(v["delivered_min_box"], 4), round(v["delivered_min_delay"], 4), "C box/native", [f"{x:.2e}" for x in v["C_box_over_native"]], "C delay/native", [f"{x:.3f}" for x in v["C_delay_over_native"]])


if __name__ == "__main__":
    main()
