"""TN0486 R1 Stage 1 (T05, deferred T02 measurements): isolated accelerated NMM1 at the six accepted inputs.

Specification "Stage 1" of R1_specification_draft.md (release 37d2cc7); construction of
notes/2026-10-17_kaiti_strategy/isolated_validation_release.md; corrections of Kaiti's Stage-1 review (83ed962).
NOT launched by this file; `launch` requires Kaiti's recorded Stage-1 acceptance.

Frozen conventions
  Cycle starts (mu > 0): z0 = amp * R (phase 0), R^2 = -mu / Re c1 (accelerated Hopf c1);
      x0 = x* + 2 Re(q z0) + h11_H |z0|^2 + Re(h20_H z0^2) (continued x*, q; Hopf-frozen h11, h20).
  Ringdown starts (mu < 0): x0 = x* + 2 Re(q d), d = amp * R_+1 (phase 0), R_+1^2 = -1 / Re c1.
  Probes: mu < 0 start at the continued equilibrium; mu > 0 start at the final state (60 s) of the 0.0625-ms 2R cycle run,
      only if that run is a numerically accepted, settled cycle (otherwise the probe is recorded as unavailable). Input
      I0 on [0,5), I0 + s * 0.01 |I0 - I_H| on [5,10), I0 on [10,20); state and 5-Hz filter continue across segments.
  Records: raw P2 rate at every step on the analyzed intervals (cycles [40,60), probes and ringdowns whole record),
      projection zeta = p^H (x - x*) every 1 ms, full states every 10 ms (segmented integration with continued state and
      filter, E8), initial and final filter states, raw range counters.
  Stable-mode residual: |x - x* - 2 Re(q zeta)| (Euclidean, state units) on the 10-ms state samples.
  Cycle estimators on [40,60): four 5-s blocks (settling diagnostic: mean, centered RMS, peak-to-peak, crossing frequency,
      projected mean and centered RMS); compensation mean = complete-cycle average of the raw rate between the first and
      last interpolated upward crossings, cross-checked against the constant term of a 12-harmonic fit.
  Waveform comparison: one common phase alignment of the SL orbit to the native 12-harmonic waveform, determined from the
      first-order map's first harmonic and applied to both first-order and quadratic maps; no amplitude/offset fit.
  Forced probe comparator above Hopf (fixed chart at I0): z' = lambda(I0) z + c1_H |z|^2 z + p(I0)^H k b dI(t), rate
      r1(z) or r2(z) with baseline coefficients; lambda_I is reported separately; input-dependent coordinate terms are
      omitted (labeled). z(0) from the actual t=0 state by second-order inversion of the projection, residual recorded.
  Below Hopf: exact zero-order-hold responses of the full local Jacobian and the leading critical projection.
"""
import json, os, time
import numpy as np
from numba import njit
from scipy.linalg import expm
import nodes, noise_compare as nc
import r1_core as rc, r1_observe as ro, r1_queue as rq, r1_store as rs

OUT = os.path.join(rc.OUT, "stage1")
BLOCKS = ((40.0, 45.0), (45.0, 50.0), (50.0, 55.0), (55.0, 60.0))
FLOOR_ZETA = 1e-9
ACC = dict(rel=1e-3, freq_hz=0.005)
SETTLE = dict(rel=1e-3, freq_hz=0.005)
RED = dict(rms_rel=0.10, freq_hz=0.05, ringdown_rel=0.01)
CARRIER = (39.0, 41.0)
EMPTY_CSR = (np.zeros(2, np.int64), np.zeros(0, np.int64), np.zeros(0))
NTHETA = 2048
NHARM = 12
STATE_EVERY = 0.01
STAGE_CAP_S = 600.0
MEAN_XCHECK_REL = 1e-4


def setup():
    hc = rc.hopf_coefficients(); lad = rc.ladder()
    pts = {}
    for mu in rc.MU:
        I = lad[mu]; lp = rc.local_point(I, hc["x_H"])
        q, p, a, s2 = lp["q"], lp["p"], lp["a"], lp["R2"]
        L = nodes._NMM1_LV[0]; Rh = s2 * np.outer(L, L)
        b = np.zeros(10); b[rc.PORT] = rc.B_GAIN
        xI = np.linalg.solve(-lp["J0"], b)
        lamI = rc.K * np.vdot(p, nodes.NMM1["B"](lp["x"], I, q, xI))
        pts[mu] = dict(I=I, x=lp["x"], q=q, p=p, lam=lp["lam"], rest=lp["rest"], r=lp["r"], a=a, Rh=Rh, h0=lp["h0"], J0=lp["J0"],
                       g1=complex(a @ q), kappa=float(np.real(a @ hc["h11"] + np.conj(q) @ Rh @ q)),
                       g20=complex(a @ hc["h20"] + q @ Rh @ q), lamI=complex(lamI), pkb=complex(np.vdot(p, rc.K * b)))
    return dict(hc=hc, pts=pts, R={mu: float(np.sqrt(-mu / hc["c1"].real)) for mu in rc.MU if mu > 0},
                R1=float(np.sqrt(-1.0 / hc["c1"].real)))


def case_id(c):
    if c["kind"] == "cycle":
        return f"s1_cycle_mu{c['mu']:+g}_amp{c['amp_over_R']:g}R_dt{c['dt'] * 1e3:g}ms"
    if c["kind"] == "ringdown":
        return f"s1_ring_mu{c['mu']:+g}_amp{c['amp_over_Rplus1']:g}R1_dt{c['dt'] * 1e3:g}ms"
    return f"s1_probe_mu{c['mu']:+g}_s{c['sign']:+d}_dt{c['dt'] * 1e3:g}ms"


def PRED(mu):
    return case_id(dict(kind="cycle", mu=mu, amp_over_R=2.0, dt=6.25e-5))


def manifest(S):
    cases = []
    for c in rq.stage1():
        P = S["pts"][c["mu"]]; c = dict(c)
        if c["kind"] == "cycle":
            z0 = c["amp_over_R"] * S["R"][c["mu"]]
            c["x0"] = (P["x"] + 2 * np.real(P["q"] * z0) + S["hc"]["h11"] * abs(z0) ** 2 + np.real(S["hc"]["h20"] * z0 ** 2)).tolist()
        elif c["kind"] == "ringdown":
            d = c["amp_over_Rplus1"] * S["R1"]                       # operation order fixed by the accepted manifest (stage0b)
            c["x0"] = (P["x"] + 2 * np.real(P["q"] * d)).tolist()
        else:
            c["x0"] = P["x"].tolist() if c["mu"] < 0 else dict(from_case=PRED(c["mu"]))
            c["delta_I"] = c["sign"] * 0.01 * abs(P["I"] - rc.I_H)
        c["I"] = P["I"]; c["id"] = case_id(c)
        cases.append(c)
    if len({c["id"] for c in cases}) != 60:
        raise RuntimeError("case identities are not unique")
    return cases


def x0_hash(c):
    return c["x0"] if isinstance(c["x0"], dict) else rc.sha_bytes(np.asarray(c["x0"], float).tobytes())


# ------------------------------------------------------------------ integration ------------------
def raw_t0(c):
    """Raw sample k of a record is at raw_t0 + (k + 1) dt: cycles keep [40, 60) (first kept sample at 40.000 s), other
    cases keep every step from dt to T."""
    return 40.0 - c["dt"] if c["kind"] == "cycle" else 0.0


def raw_count(c):
    return rc.steps(20.0, c["dt"]) if c["kind"] == "cycle" else rc.steps(c["T"], c["dt"])


def _segments(c):
    if c["kind"] != "probe":
        return [(c["T"], c["I"])]
    return [(5.0, c["I"]), (5.0, c["I"] + c["delta_I"]), (10.0, c["I"])]


def run_case(c, S, x0):
    """Integrate in 10-ms segments (state and filter continued) to retain states every 10 ms."""
    P = S["pts"][c["mu"]]; modal = (P["x"][None, :], P["p"][None, :])
    X = np.asarray(x0, float)[None, :]; fst = None; f_init = None
    r, zp, raw, states = [], [], [], [np.asarray(x0, float)]
    acc = dict(rmin=np.inf, rmax=-np.inf, pvmin=np.inf, pvmax=-np.inf, nneg=0, nhigh=0)
    seg_t0 = 0.0
    for T, I in _segments(c):
        for kseg in range(rc.steps(T, STATE_EVERY)):
            o = rc.run_native(X, np.array([I]), 0.0, P["r"], c["dt"], STATE_EVERY, EMPTY_CSR, modal, store_raw=True, filter_state=fst,
                              chunk=rc.steps(STATE_EVERY, c["dt"]))
            if f_init is None:
                f_init = nc.filter_init(o["filter_coef"], o["filter_init"][0])
            X, fst = o["final"], o["filter_final"]
            r.append(o["mem"]["r"][0]); zp.append(o["mem"]["zp"][0]); states.append(X[0].copy())
            t0 = seg_t0 + kseg * STATE_EVERY
            ts = t0 + (np.arange(o["mem"]["raw"].shape[1]) + 1) * c["dt"]
            raw.append(o["mem"]["raw"][0][(ts >= 40.0 - 1e-9) & (ts < 60.0 - 1e-9)] if c["kind"] == "cycle" else o["mem"]["raw"][0])
            a = o["acc"]
            acc = dict(rmin=min(acc["rmin"], a["rmin"][0]), rmax=max(acc["rmax"], a["rmax"][0]), pvmin=min(acc["pvmin"], a["pvmin"][0]),
                       pvmax=max(acc["pvmax"], a["pvmax"][0]), nneg=acc["nneg"] + int(a["nneg"][0]), nhigh=acc["nhigh"] + int(a["nhigh"][0]))
        seg_t0 += T
    return dict(r=np.concatenate(r), zp=np.concatenate(zp), raw=np.concatenate(raw), raw_t0=raw_t0(c), states=np.array(states),
                final=X[0], x0=np.asarray(x0, float), filter_init=np.asarray(f_init, float), filter_final=np.asarray(fst[0], float), **acc)


def expected_schema(c):
    n = rc.steps(c["T"], c["dt"])
    return dict(r=dict(shape=[n // rc.steps(rc.STORE_R, c["dt"])], dtype="float64"),
                zp=dict(shape=[rc.steps(c["T"], 1e-3)], dtype="complex128"),
                raw=dict(shape=[raw_count(c)], dtype="float64"),
                states=dict(shape=[rc.steps(c["T"], STATE_EVERY) + 1, 10], dtype="float64"),
                x0=dict(shape=[10], dtype="float64"), final=dict(shape=[10], dtype="float64"),
                filter_init=dict(shape=[2], dtype="float64"), filter_final=dict(shape=[2], dtype="float64"),
                range=dict(shape=[6], dtype="float64"))


def expected_filter_init(x0, dt):
    """Independent: steady state of the 5-Hz biquad at the physical P2 rate of x0 (nodes.nmm1_rate_P2)."""
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
    return nc.filter_init(coef, nodes.nmm1_rate_P2(np.asarray(x0, float)))


def archive_arrays(res):
    return dict(r=res["r"], zp=res["zp"], raw=res["raw"], states=res["states"], x0=res["x0"], final=res["final"],
                filter_init=np.asarray(res["filter_init"], float), filter_final=np.asarray(res["filter_final"], float),
                range=np.array([res["rmin"], res["rmax"], res["pvmin"], res["pvmax"], res["nneg"], res["nhigh"]], float))


def expected_bytes(c):
    return int(sum(np.prod(v["shape"]) * (16 if v["dtype"] == "complex128" else 8) for v in expected_schema(c).values()) * 1.05 + 8192)


# ------------------------------------------------------------------ estimators -------------------
def rel(a, b):
    return abs(a - b) / abs(b) if b != 0 else np.inf


def _carrier(raw, raw_t0, dt, lo, hi, zp):
    """carrier_frequency on a raw record that starts at raw_t0 (sample k at raw_t0 + (k+1) dt)."""
    off = int(round(raw_t0 / dt))
    full = np.full(off + raw.size, np.nan); full[off:] = raw
    return ro.carrier_frequency(full, dt, lo, hi, zp, 1e-3)


def block_stats(raw, raw_t0, zp, dt, lo, hi):
    t = raw_t0 + (np.arange(raw.size) + 1) * dt; y = raw[ro.mask(t, lo, hi)]
    z = zp[ro.mask(ro.times(zp.size, 1e-3), lo, hi)]
    return dict(mean=float(y.mean()), rms=float(np.sqrt(np.mean((y - y.mean()) ** 2))), ptp=float(y.max() - y.min()),
                zeta_mean_re=float(z.mean().real), zeta_mean_im=float(z.mean().imag),
                zeta_rms=float(np.sqrt(np.mean(np.abs(z - z.mean()) ** 2))), freq=_carrier(raw, raw_t0, dt, lo, hi, zp))


def settled(bs):
    a, b = bs[-2], bs[-1]
    return bool(rel(a["mean"], b["mean"]) <= SETTLE["rel"] and rel(a["rms"], b["rms"]) <= SETTLE["rel"]
                and a["freq"]["status"] == "ok" and b["freq"]["status"] == "ok"
                and abs(a["freq"]["f_cross_hz"] - b["freq"]["f_cross_hz"]) <= SETTLE["freq_hz"])


def cycle_mean(raw, raw_t0, dt, cf):
    """Complete-cycle average of the raw rate between the first and last interpolated upward crossings (trapezoid with
    interpolated endpoints)."""
    t = raw_t0 + (np.arange(raw.size) + 1) * dt
    a, b = cf["first_s"], cf["last_s"]
    inside = (t > a) & (t < b)
    tt = np.concatenate([[a], t[inside], [b]]); yy = np.concatenate([[np.interp(a, t, raw)], raw[inside], [np.interp(b, t, raw)]])
    return float(np.trapezoid(yy, tt) / (b - a))


def harmonic_fit(raw, raw_t0, dt, lo, hi, period, t_ref):
    """12-harmonic least-squares waveform on bin-center phases; constant term; fit residual RMS; raw fluctuation RMS."""
    t = raw_t0 + (np.arange(raw.size) + 1) * dt; m = ro.mask(t, lo, hi)
    th = 2 * np.pi * (t[m] - t_ref) / period
    A = np.vstack([np.ones(th.size)] + [f(k * th) for k in range(1, NHARM + 1) for f in (np.cos, np.sin)]).T
    coef, *_ = np.linalg.lstsq(A, raw[m], rcond=None)
    resid = raw[m] - A @ coef
    thb = 2 * np.pi * (np.arange(NTHETA) + 0.5) / NTHETA
    B = np.vstack([np.ones(NTHETA)] + [f(k * thb) for k in range(1, NHARM + 1) for f in (np.cos, np.sin)]).T
    return B @ coef, float(coef[0]), float(np.sqrt(np.mean(resid ** 2))), float(np.std(raw[m]))


def phase_shift(w_ref, w):
    """phi such that w(theta) ~ w_ref(theta + phi) at the first harmonic: angle(F1(w)) - angle(F1(w_ref))."""
    return float(np.angle(np.fft.fft(w)[1]) - np.angle(np.fft.fft(w_ref)[1]))


def shift(w, phi):
    """Samples of w(theta - phi) on the same uniform grid (exact for band-limited samples)."""
    k = np.fft.fftfreq(w.size, 1.0 / w.size)
    return np.real(np.fft.ifft(np.fft.fft(w) * np.exp(-1j * k * phi)))


def sl_orbit(S, mu):
    P = S["pts"][mu]; R = S["R"][mu]; hc = S["hc"]
    th = 2 * np.pi * (np.arange(NTHETA) + 0.5) / NTHETA; z = R * np.exp(1j * th)
    x1 = P["x"][None, :] + 2 * np.real(z[:, None] * P["q"][None, :])
    x2 = x1 + R ** 2 * hc["h11"][None, :] + np.real(z[:, None] ** 2 * hc["h20"][None, :])
    zeta1 = (x1 - P["x"]) @ np.conj(P["p"]); zeta2 = (x2 - P["x"]) @ np.conj(P["p"])
    r1 = P["r"] + 2 * np.real(P["g1"] * z); r2 = r1 + P["kappa"] * R ** 2 + np.real(P["g20"] * z ** 2)
    f = (P["lam"].imag + hc["c1"].imag * R ** 2) / (2 * np.pi)
    st = lambda v: (complex(v.mean()), float(np.sqrt(np.mean(np.abs(v - v.mean()) ** 2))))
    return dict(f_hz=float(f), zeta1=st(zeta1), zeta2=st(zeta2), r1=r1, r2=r2, R=R)


def ringdown_fit(zp, mu):
    t = ro.times(zp.size, 1e-3); m = ro.mask(t, 1 / abs(mu), 6 / abs(mu))
    z = zp[m]; tt = t[m]
    if z.size < 10 or not np.all(np.isfinite(z)):
        return dict(status="unassessed", reason="empty or nonfinite")
    if abs(z[-1]) < FLOOR_ZETA:
        return dict(status="unassessed", reason="numerical floor reached")
    A = np.vstack([np.ones_like(tt), tt]).T
    c1, *_ = np.linalg.lstsq(A, np.log(np.abs(z)), rcond=None)
    ph = np.unwrap(np.angle(z)); c2, *_ = np.linalg.lstsq(A, ph, rcond=None)
    return dict(status="ok", decay=float(-c1[1]), omega=float(c2[1]), f_hz=float(abs(c2[1]) / (2 * np.pi)),
                resid_log_rms=float(np.sqrt(np.mean((np.log(np.abs(z)) - A @ c1) ** 2))),
                resid_phase_rms=float(np.sqrt(np.mean((ph - A @ c2) ** 2))))


def stable_residual(states, S, mu):
    """|x - x* - 2 Re(q zeta)| with zeta = p^H (x - x*) of the same state sample."""
    P = S["pts"][mu]; d0 = states - P["x"][None, :]
    zeta = d0 @ np.conj(P["p"])
    return np.linalg.norm(d0 - 2 * np.real(zeta[:, None] * P["q"][None, :]), axis=1)


@njit(cache=True)
def _zoh_loop(Phi, gam, el, gl, a, r0, g1, u, out_full, out_crit):
    n = Phi.shape[0]; y = np.zeros(n); yn = np.empty(n); z = 0j
    for k in range(u.size):
        for i in range(n):
            acc = gam[i] * u[k]
            for j in range(n):
                acc += Phi[i, j] * y[j]
            yn[i] = acc
        for i in range(n):
            y[i] = yn[i]
        z = el * z + gl * u[k]
        acc = r0
        for i in range(n):
            acc += a[i] * y[i]
        out_full[k] = acc
        out_crit[k] = r0 + 2.0 * (g1 * z).real


def pulse(t_left, dI):
    """Input over [t_left, t_left + dt): dI when the left endpoint lies in [5, 10)."""
    t_left = np.asarray(t_left, float)
    return np.where((t_left >= 5.0 - 1e-12) & (t_left < 10.0 - 1e-12), dI, 0.0)


def probe_linear_prediction(S, c, dt_out=1e-3, T=20.0):
    P = S["pts"][c["mu"]]; Jk = rc.K * P["J0"]; b = np.zeros(10); b[rc.PORT] = rc.K * rc.B_GAIN
    Mx = np.zeros((11, 11)); Mx[:10, :10] = Jk; Mx[:10, 10] = b
    E = expm(Mx * dt_out)
    lam = P["lam"]; el = np.exp(lam * dt_out); gl = (el - 1) / lam * P["pkb"]
    t = ro.times(rc.steps(T, dt_out), dt_out); u = pulse(t - dt_out, c["delta_I"])
    rf = np.empty(t.size); rcr = np.empty(t.size)
    _zoh_loop(E[:10, :10].copy(), E[:10, 10].copy(), complex(el), complex(gl), P["a"].copy(), float(P["r"]), complex(P["g1"]), u, rf, rcr)
    return t, rf, rcr


@njit(cache=True)
def _sl_rk4(z, lam, c1, pkb, u, dt, every, r0, g1, kappa, g20, out1, out2):
    k = 0
    for s in range(u.size):
        f1 = lam * z + c1 * (z.real * z.real + z.imag * z.imag) * z + pkb * u[s]
        zz = z + 0.5 * dt * f1
        f2 = lam * zz + c1 * (zz.real * zz.real + zz.imag * zz.imag) * zz + pkb * u[s]
        zz = z + 0.5 * dt * f2
        f3 = lam * zz + c1 * (zz.real * zz.real + zz.imag * zz.imag) * zz + pkb * u[s]
        zz = z + dt * f3
        f4 = lam * zz + c1 * (zz.real * zz.real + zz.imag * zz.imag) * zz + pkb * u[s]
        z = z + dt / 6.0 * (f1 + 2.0 * f2 + 2.0 * f3 + f4)
        if (s + 1) % every == 0:
            r1 = r0 + 2.0 * (g1 * z).real
            out1[k] = r1
            out2[k] = r1 + kappa * (z.real * z.real + z.imag * z.imag) + (g20 * z * z).real
            k += 1
    return z


def invert_projection(S, mu, x):
    """z0 from the physical state by second-order inversion of zeta = z + (p^H h11)|z|^2 + (p^H h20) z^2/2 +
    (p^H conj h20) conj(z)^2/2; returns z0 and |x2(z0) - x| / |x - x*|."""
    P = S["pts"][mu]; hc = S["hc"]; p = P["p"]
    zeta = complex(np.vdot(p, x - P["x"]))
    a11 = np.vdot(p, hc["h11"]); a20 = np.vdot(p, hc["h20"]); a02 = np.vdot(p, np.conj(hc["h20"]))
    z0 = zeta - a11 * abs(zeta) ** 2 - a20 * zeta ** 2 / 2 - a02 * np.conj(zeta) ** 2 / 2
    x2 = P["x"] + 2 * np.real(P["q"] * z0) + hc["h11"] * abs(z0) ** 2 + np.real(hc["h20"] * z0 ** 2)
    return complex(z0), float(np.linalg.norm(x2 - x) / np.linalg.norm(x - P["x"]))


def probe_sl_prediction(S, c, x_start, dt=1e-4, T=20.0, z0=None):
    """Fixed chart at I0: z' = lambda(I0) z + c1_H |z|^2 z + p(I0)^H k b dI(t); rates r1(z), r2(z) every 1 ms."""
    P = S["pts"][c["mu"]]
    resid = None
    if z0 is None:
        z0, resid = invert_projection(S, c["mu"], np.asarray(x_start, float))
    n = rc.steps(T, dt); u = pulse(np.arange(n) * dt, c["delta_I"]); every = rc.steps(1e-3, dt)
    o1 = np.empty(n // every); o2 = np.empty(n // every)
    zf = _sl_rk4(complex(z0), complex(P["lam"]), complex(S["hc"]["c1"]), complex(P["pkb"]), u, dt, every, float(P["r"]), complex(P["g1"]),
                 float(P["kappa"]), complex(P["g20"]), o1, o2)
    probe_sl_prediction.last_final_z = complex(zf)
    return o1, o2, complex(z0), resid


def analyze(c, res, S):
    P = S["pts"][c["mu"]]
    out = dict(id=c["id"], kind=c["kind"], mu=c["mu"], dt=c["dt"],
               range=dict(rmin=res["rmin"], rmax=res["rmax"], pvmin=res["pvmin"], pvmax=res["pvmax"], nneg=res["nneg"], nhigh=res["nhigh"],
                          ok=bool(res["nneg"] == 0 and res["nhigh"] == 0)),
               filter_init=np.asarray(res["filter_init"]).tolist(), filter_final=np.asarray(res["filter_final"]).tolist())
    sr = stable_residual(res["states"], S, c["mu"])
    out["stable_mode_residual"] = dict(max=float(sr.max()), last=float(sr[-1]), median=float(np.median(sr)))
    if c["kind"] == "cycle":
        bs = [block_stats(res["raw"], res["raw_t0"], res["zp"], c["dt"], lo, hi) for lo, hi in BLOCKS]
        whole = _carrier(res["raw"], res["raw_t0"], c["dt"], 40.0, 60.0, res["zp"])
        out.update(blocks=bs, settled=settled(bs), freq_40_60=whole)
        out["carrier_ok"] = bool(whole["status"] == "ok" and CARRIER[0] <= whole["f_cross_hz"] <= CARRIER[1])
        if whole["status"] == "ok":
            cm = cycle_mean(res["raw"], res["raw_t0"], c["dt"], whole)
            wf, const, fres, fstd = harmonic_fit(res["raw"], res["raw_t0"], c["dt"], 40.0, 60.0, whole["period_s"], whole["first_s"])
            out["cycle_mean"] = dict(value=cm, harmonic_constant=const, agree=bool(rel(cm, const) <= MEAN_XCHECK_REL),
                                     n_periods=whole["n_crossings"] - 1)
            out["waveform"] = dict(values=wf.tolist(), fit_resid_rms=fres, raw_fluct_rms=fstd, resid_over_fluct=fres / fstd if fstd > 0 else None)
            sl = sl_orbit(S, c["mu"])
            phi = phase_shift(wf, sl["r1"])
            w1 = shift(sl["r1"], phi); w2 = shift(sl["r2"], phi)
            rms = lambda v: float(np.sqrt(np.mean((v - v.mean()) ** 2)))
            nat = bs[-1]["zeta_rms"]
            out["reduction"] = dict(
                common_phase_shift=phi, f_sl_hz=sl["f_hz"], f_err_hz=sl["f_hz"] - whole["f_cross_hz"],
                zeta_rms_native=nat, zeta_rms_err_first=rel(sl["zeta1"][1], nat), zeta_rms_err_quad=rel(sl["zeta2"][1], nat),
                rate_rms_native=rms(wf), rate_rms_err_first=rel(rms(w1), rms(wf)), rate_rms_err_quad=rel(rms(w2), rms(wf)),
                rate_mean_err_first_rel_mean=rel(w1.mean(), wf.mean()), rate_mean_err_quad_rel_mean=rel(w2.mean(), wf.mean()),
                rate_mean_err_first_rel_fluct=abs(w1.mean() - wf.mean()) / rms(wf), rate_mean_err_quad_rel_fluct=abs(w2.mean() - wf.mean()) / rms(wf),
                waveform_rms_err_first=float(np.sqrt(np.mean((w1 - wf) ** 2))), waveform_rms_err_quad=float(np.sqrt(np.mean((w2 - wf) ** 2))),
                labels=dict(rms_ok_quad=bool(rel(sl["zeta2"][1], nat) <= RED["rms_rel"] and rel(rms(w2), rms(wf)) <= RED["rms_rel"]),
                            rms_ok_first=bool(rel(sl["zeta1"][1], nat) <= RED["rms_rel"] and rel(rms(w1), rms(wf)) <= RED["rms_rel"]),
                            freq_ok=bool(abs(sl["f_hz"] - whole["f_cross_hz"]) <= RED["freq_hz"])))
    elif c["kind"] == "ringdown":
        fit = ringdown_fit(res["zp"], c["mu"]); out["fit"] = fit
        if fit["status"] == "ok":
            ok = rel(fit["decay"], -P["lam"].real) <= RED["ringdown_rel"] and rel(fit["f_hz"], P["lam"].imag / (2 * np.pi)) <= RED["ringdown_rel"]
            out["vs_eigenvalue"] = dict(decay_rel_err=rel(fit["decay"], -P["lam"].real), f_rel_err=rel(fit["f_hz"], P["lam"].imag / (2 * np.pi)), ok=bool(ok))
            out["carrier_ok"] = bool(CARRIER[0] <= fit["f_hz"] <= CARRIER[1])
        out["returned"] = bool(np.all(np.abs(res["zp"][-10:]) < 0.01 * abs(res["zp"][0])))
    else:
        t = res["raw_t0"] + (np.arange(res["raw"].size) + 1) * c["dt"]
        seg = lambda lo, hi: res["raw"][ro.mask(t, lo, hi)]
        base, step, ret = seg(2.0, 5.0), seg(7.0, 10.0), seg(17.0, 20.0)
        out["native"] = dict(base_mean=float(base.mean()), step_mean=float(step.mean()), return_mean=float(ret.mean()),
                             base_rms=float(np.std(base)), step_rms=float(np.std(step)), return_rms=float(np.std(ret)))
        every = rc.steps(1e-3, c["dt"]); native_1ms = res["raw"][every - 1::every]
        tl = ro.times(native_1ms.size, 1e-3); m = ro.mask(tl, 5.0, 20.0)
        if c["mu"] < 0:
            _, rf, rcr = probe_linear_prediction(S, c)
            resp = native_1ms - P["r"]; nrm = float(np.sqrt(np.mean(resp[m] ** 2)))
            out["linear"] = dict(err_full_rel=float(np.sqrt(np.mean((rf[m] - native_1ms[m]) ** 2)) / nrm),
                                 err_critical_rel=float(np.sqrt(np.mean((rcr[m] - native_1ms[m]) ** 2)) / nrm), response_rms=nrm)
        else:
            o1, o2, z0, resid = probe_sl_prediction(S, c, res["x0"])
            g = lambda o, lo, hi: o[ro.mask(ro.times(o.size, 1e-3), lo, hi)]
            nat = out["native"]
            out["sl_fixed_chart"] = dict(
                z0=[z0.real, z0.imag], inversion_residual_rel=resid, lambda_I=[P["lamI"].real, P["lamI"].imag],
                d_mean_native=nat["step_mean"] - nat["base_mean"], d_rms_native=nat["step_rms"] - nat["base_rms"],
                d_mean_r1=float(g(o1, 7, 10).mean() - g(o1, 2, 5).mean()), d_rms_r1=float(np.std(g(o1, 7, 10)) - np.std(g(o1, 2, 5))),
                d_mean_r2=float(g(o2, 7, 10).mean() - g(o2, 2, 5).mean()), d_rms_r2=float(np.std(g(o2, 7, 10)) - np.std(g(o2, 2, 5))),
                label="fixed chart at I0; lambda_I reported, not added; input-dependent coordinate terms omitted")
    return out


# ------------------------------------------------------------------ decision -----------------------
def _status(v):
    return "unassessed" if v is None else ("pass" if v else "fail")


def _verdict(crit):
    stat = [v["status"] if isinstance(v, dict) else v for k, v in crit.items() if not k.startswith("diagnostic")]
    if "fail" in stat:
        return False
    return None if "unassessed" in stat else True


def decide(results):
    """Native eligibility at 0.25 ms (selection step) and 0.0625 ms (reference): numerical acceptance of 0.25 against
    0.0625, physical ranges, settledness and two-start agreement or ringdown resolution and large return, carrier 39-41 Hz.
    0.5-ms comparisons are diagnostic. Reduction labels do not enter eligibility. Verdicts: True, False (some assessed
    criterion failed) or None (no failure but something unassessed)."""
    by = {r["id"]: r for r in results}; table = {}
    for mu in rc.MU:
        crit = {}
        if mu > 0:
            rec = {(a, d): by.get(f"s1_cycle_mu{mu:+g}_amp{a:g}R_dt{d}ms") for a in (0.01, 2.0) for d in ("0.5", "0.25", "0.0625")}
            if any(rec[(a, d)] is None for a in (0.01, 2.0) for d in ("0.25", "0.0625")):
                table[mu] = dict(criteria={}, native_qualified=None, reason="missing record"); continue
            for a in (0.01, 2.0):
                crit[f"accuracy_amp{a:g}"] = _cycle_acc(rec[(a, "0.25")], rec[(a, "0.0625")])
                for d in ("0.25", "0.0625"):
                    r = rec[(a, d)]
                    crit[f"range_amp{a:g}_dt{d}"] = _status(r["range"]["ok"])
                    crit[f"settled_amp{a:g}_dt{d}"] = _status(r["settled"])
                    crit[f"carrier_amp{a:g}_dt{d}"] = _status(r["carrier_ok"] if r["freq_40_60"]["status"] == "ok" else None)
                if rec[(a, "0.5")] is not None:
                    crit[f"diagnostic_accuracy_amp{a:g}_dt0.5"] = _cycle_acc(rec[(a, "0.5")], rec[(a, "0.0625")])
            for d in ("0.25", "0.0625"):
                A, B = rec[(0.01, d)], rec[(2.0, d)]
                crit[f"starts_agree_dt{d}"] = _status(settled([A["blocks"][-1], B["blocks"][-1]]) if (A["settled"] and B["settled"]) else None)
            q = _verdict(crit)
            cm = rec[(2.0, "0.0625")].get("cycle_mean") or {}
            table[mu] = dict(criteria=crit, native_qualified=q, compensation_mean=cm.get("value") if (q and cm.get("agree")) else None,
                             compensation_mean_check=cm or None)
        else:
            rec = {(a, d): by.get(f"s1_ring_mu{mu:+g}_amp{a:g}R1_dt{d}ms") for a in (0.001, 0.3) for d in ("0.5", "0.25", "0.0625")}
            if any(rec[(a, d)] is None for a in (0.001, 0.3) for d in ("0.25", "0.0625")):
                table[mu] = dict(criteria={}, native_qualified=None, reason="missing record"); continue
            crit["accuracy_small"] = _ring_acc(rec[(0.001, "0.25")], rec[(0.001, "0.0625")])
            if rec[(0.001, "0.5")] is not None:
                crit["diagnostic_accuracy_small_dt0.5"] = _ring_acc(rec[(0.001, "0.5")], rec[(0.001, "0.0625")])
            for d in ("0.25", "0.0625"):
                for a in (0.001, 0.3):
                    crit[f"range_amp{a:g}_dt{d}"] = _status(rec[(a, d)]["range"]["ok"])
                crit[f"returned_large_dt{d}"] = _status(rec[(0.3, d)]["returned"])
                fs = rec[(0.001, d)]["fit"]["status"]
                crit[f"fit_small_dt{d}"] = _status(None if fs == "unassessed" else fs == "ok")
                crit[f"carrier_small_dt{d}"] = _status(rec[(0.001, d)].get("carrier_ok") if fs == "ok" else None)
            table[mu] = dict(criteria=crit, native_qualified=_verdict(crit))
    pos = [mu for mu in rc.MU if mu > 0 and table[mu]["native_qualified"] is True]
    neg = [mu for mu in rc.MU if mu < 0 and table[mu]["native_qualified"] is True]
    return dict(table={str(k): v for k, v in table.items()}, selected_positive=max(pos) if pos else None,
                selected_negative=min(neg) if neg else None)


def _cycle_acc(co, fine):
    if co["freq_40_60"]["status"] != "ok" or fine["freq_40_60"]["status"] != "ok":
        return dict(status="unassessed", reason="frequency unassessed")
    b, f = co["blocks"][-1], fine["blocks"][-1]
    d = dict(period=rel(co["freq_40_60"]["period_s"], fine["freq_40_60"]["period_s"]), mean=rel(b["mean"], f["mean"]),
             ptp=rel(b["ptp"], f["ptp"]), zeta_rms=rel(b["zeta_rms"], f["zeta_rms"]),
             freq_abs_hz=abs(co["freq_40_60"]["f_cross_hz"] - fine["freq_40_60"]["f_cross_hz"]))
    ok = all(d[k] <= ACC["rel"] for k in ("period", "mean", "ptp", "zeta_rms")) and d["freq_abs_hz"] <= ACC["freq_hz"]
    d["status"] = "pass" if ok else "fail"
    return d


def _ring_acc(co, fine):
    if co["fit"]["status"] != "ok" or fine["fit"]["status"] != "ok":
        return dict(status="unassessed", reason="fit unassessed")
    d = dict(decay=rel(co["fit"]["decay"], fine["fit"]["decay"]), freq_abs_hz=abs(co["fit"]["f_hz"] - fine["fit"]["f_hz"]))
    d["status"] = "pass" if (d["decay"] <= ACC["rel"] and d["freq_abs_hz"] <= ACC["freq_hz"]) else "fail"
    return d


def cycle_accepted(results, mu):
    """Predecessor rule for positive probes: the 0.0625-ms 2R run is settled, in range and carrier-qualified, and the
    0.25-ms 2R run passes numerical acceptance against it."""
    by = {r["id"]: r for r in results}
    f = by.get(PRED(mu)); co = by.get(f"s1_cycle_mu{mu:+g}_amp2R_dt0.25ms")
    if f is None or co is None:
        return False
    return bool(f["settled"] and f["range"]["ok"] and f.get("carrier_ok") and _cycle_acc(co, f)["status"] == "pass")


# ------------------------------------------------------------------ guarded launcher ---------------
def launch(caps, ledger_path, accepted_manifest, pins_fn, acceptance, out_dir=OUT, run_fn=run_case, analyze_fn=analyze, only=None,
           case_reserve_s=None):
    """Serial guarded Stage-1 execution (one worker).
    - pins checked before setup, before each case's integration and before its analysis, and at completion;
    - the manifest and setup summary are persisted before cases; case x0 hashes must equal the accepted preflight manifest;
    - prospective checks per case: Stage-1 cap (600 s), cumulative processing and active elapsed (with the summary
      reserve), cumulative output (with the case's expected archive bytes); actual checks after each case, incl. RSS;
    - every second of the stage is charged (per-case rows plus a closing overhead row); any exception records the error,
      the case, its charged time and allocated bytes; the active interval and the launch record are closed on every exit."""
    ledger = rs.Ledger(ledger_path)
    threads = rs.enforce_threads(); p0 = pins_fn()
    t_open = time.time(); ledger.add(kind="stage_open", stage=1, t0=t_open)
    st = dict(charged=0.0, alloc=0, recorded_output=0, owns_output=False, cur="setup", cur_t0=t_open)
    status, err, results, decision = "failed", None, [], None
    base_proc = ledger.processing_s()

    def cap_check(proc_reserve, out_reserve, where):
        now = time.time()
        if (now - t_open) + proc_reserve > STAGE_CAP_S:
            raise RuntimeError(f"Stage-1 processing cap ({where})")
        if base_proc + (now - t_open) + proc_reserve + caps["summary_reserve_s"] > caps["processing_s"]:
            raise RuntimeError(f"R1 processing cap ({where})")
        if ledger.elapsed_s(now) + proc_reserve + caps["summary_reserve_s"] > caps["elapsed_s"]:
            raise RuntimeError(f"R1 elapsed cap ({where})")
        if ledger.output_bytes() + st["alloc"] + out_reserve > caps["output_bytes"]:
            raise RuntimeError(f"R1 output cap ({where})")
        if rs.rss_bytes() > caps["rss_bytes"]:
            raise RuntimeError(f"RSS cap ({where})")

    def close_row(kind, job, **extra):
        # A write can fail before save_archive returns. Count partial files as well.
        if st["owns_output"]:
            st["alloc"] = max(st["alloc"], rs.dir_bytes(out_dir) - st["recorded_output"])
        wall = time.time() - st["cur_t0"]; st["charged"] += wall
        ledger.add(kind=kind, job=job, charged_s=wall, wall_s=wall, output_bytes=st["alloc"], rss_bytes=rs.rss_bytes(), **extra)
        st["recorded_output"] += st["alloc"]
        st["alloc"] = 0
        st["cur_t0"] = time.time()

    try:
        os.makedirs(out_dir, exist_ok=False)
        st["owns_output"] = True
        cap_check(1.0, 1e6, "setup")
        rs.guard(p0, pins_fn())
        S = setup(); cases = manifest(S)
        acc = {c["id"]: c["x0"] for c in accepted_manifest}
        bad = [c["id"] for c in cases if c["id"] not in acc or acc[c["id"]] != x0_hash(c)]
        if bad or len(acc) != len(cases):
            raise RuntimeError(f"manifest differs from the accepted preflight manifest: {bad[:3]}")
        mpath = os.path.join(out_dir, "stage1_manifest.json")
        with open(mpath, "x") as fh:
            json.dump(dict(acceptance=acceptance, cases=[{k: (v if k != "x0" else x0_hash(c)) for k, v in c.items()} for c in cases],
                           setup=dict(R=S["R"], R1=S["R1"], c1=[S["hc"]["c1"].real, S["hc"]["c1"].imag],
                                      lam={str(m): [P["lam"].real, P["lam"].imag] for m, P in S["pts"].items()},
                                      lamI={str(m): [P["lamI"].real, P["lamI"].imag] for m, P in S["pts"].items()}),
                           pins=p0, threads=threads), fh, indent=1, default=str)
        st["alloc"] += os.path.getsize(mpath)
        close_row("job_done", "setup")
        order = [c for c in cases if c["kind"] != "probe"] + [c for c in cases if c["kind"] == "probe"]
        if only is not None:
            order = [c for c in order if c["id"] in only]
        finals = {}
        for c in order:
            st["cur"], st["cur_t0"] = c["id"], time.time()
            if c["kind"] == "probe" and isinstance(c["x0"], dict):
                if not cycle_accepted(results, c["mu"]) or c["x0"]["from_case"] not in finals:
                    results.append(dict(id=c["id"], kind="probe", mu=c["mu"], dt=c["dt"], status="unavailable",
                                        reason="predecessor cycle not accepted"))
                    close_row("job_done", c["id"], note="unavailable")
                    continue
                x0 = finals[c["x0"]["from_case"]]
            else:
                x0 = np.array(c["x0"], float)
            reserve = case_reserve_s(c) if case_reserve_s else 2.0 + 3e-6 * rc.steps(c["T"], c["dt"])
            cap_check(reserve, expected_bytes(c), c["id"])
            rs.guard(p0, pins_fn())
            res = run_fn(c, S, x0)
            if c["kind"] == "cycle" and c["id"] == PRED(c["mu"]):
                finals[c["id"]] = np.asarray(res["final"], float).copy()
            ident = dict(case=c["id"], release="37d2cc7", acceptance=acceptance, x0_sha=rc.sha_bytes(np.asarray(x0, float).tobytes()))
            emeta = dict(filter_init=expected_filter_init(x0, c["dt"]).tolist(), pins=p0)
            meta = dict(case={k: v for k, v in c.items() if k != "x0"}, filter_init=np.asarray(res["filter_init"], float).tolist(), pins=p0)
            base = os.path.join(out_dir, "records", c["id"])
            rs.save_archive(base, ident, archive_arrays(res), expected_schema(c), meta, emeta)
            st["alloc"] += os.path.getsize(base + ".npz") + os.path.getsize(base + ".json")
            rs.load_archive(base, ident, expected_schema(c), emeta)
            rs.guard(p0, pins_fn())
            results.append(analyze_fn(c, res, S))
            close_row("job_done", c["id"])
            cap_check(0.0, 0.0, f"after {c['id']}")
        st["cur"], st["cur_t0"] = "decision", time.time()
        decision = decide([r for r in results if r.get("status") != "unavailable"])
        for mu in rc.MU:
            if mu < 0:
                decision["table"][str(mu)]["equilibrium_rate"] = S["pts"][mu]["r"]
        p = os.path.join(out_dir, "T05_local_validity.json")
        with open(p, "x") as fh:
            json.dump(dict(results=results, decision=decision, acceptance=acceptance), fh, indent=1, allow_nan=False,
                      default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
        st["alloc"] += os.path.getsize(p)
        rs.guard(p0, pins_fn())
        close_row("job_done", "decision")
        cap_check(0.0, 65536, "final record")
        status = "ok"
    except Exception as e:
        err = repr(e)
        close_row("job_failed", st["cur"], error=err)
    finally:
        t_close = time.time()
        ledger.add(kind="job_done", job="stage1_overhead", charged_s=max(t_close - t_open - st["charged"], 0.0), wall_s=0.0, output_bytes=0)
        ledger.add(kind="stage_interval", stage=1, t0=t_open, t1=t_close, status=status, error=err)
        if st["owns_output"]:
            with open(os.path.join(out_dir, "stage1_launch_record.json"), "x") as fh:
                json.dump(dict(status=status, error=err, failed_case=st["cur"] if status != "ok" else None, acceptance=acceptance,
                               threads=threads, pins=p0, wall_s=t_close - t_open, charged_s=t_close - t_open, n_results=len(results),
                               selected_positive=(decision or {}).get("selected_positive"),
                               selected_negative=(decision or {}).get("selected_negative")), fh, indent=1, default=str)
    return dict(status=status, error=err, results=results, decision=decision)
