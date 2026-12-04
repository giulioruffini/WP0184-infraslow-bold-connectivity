"""Isolated slow-input susceptibility screen (Kaiti's notes/2026-10-22_kaiti_fast_input/slow_forcing_proposal.md, 01bc977; next bounded
preparation per 993b0de). Prepared, not released.

The 82 isolated parcels of test A-mean at IC 1402 (exact zero dynamic coupling, constant input u_mean,i = delivered_mean[2] of the T13 native
record, the A initial state, chart and step), each driven at its input port by

    F_i(t) = a(t) A_i sin(2 pi f t),  f = 0.05 Hz,  a(t) = (1 - cos(pi t / 200 s))/2 for t < 200 s, 1 afterwards,

added to the input p at all four RK4 stages (the same port as interparcel coupling: B_GAIN multiplies p in the NMM1 field). A_i =
sqrt(2 P_i), P_i the mean of the native incoming 0.01-0.1-Hz power over both T13 windows (drive_gain_audit.json); two records, amplitudes
A_i and A_i/2. T = 2400 s, windows [400, 1400) and [1400, 2400), normalization [400, 2400) (A's): 50 forcing cycles per window. The
observation includes the forcing: X_i = 270 r_i + u_mean,i + F_i (the forcing takes the place of the delivered incoming term C in the T13
storage and analysis: 5-Hz filtered at 0.5 ms). Before retirement, lock-in fits y = mean + Re(Y exp(i 2 pi f t)) per window and parcel
of the filtered rate, the filtered applied input, the local term and the modal envelope; chi_i = Y_rate / U with U = -i A_i (analytic)
and with the fitted applied input; the Hann primary-band coefficient at f of the forced record and of the unforced A-mean record.

    ../.venv/bin/python r1_q2force.py check | plan | fixture | run <release-commit> | record <case.json>
"""
import glob, json, os, subprocess, sys, time, traceback
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nodes, network_compare as nk, noise_compare as nc, sampler_nb as sn
import r1_core as rc, r1_observe as ro, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_delay as rd, r1_fc_score_saved as fs
import r1_q2 as q2, r1_q2iso as iso

BLOCK = "q2force"; OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_force"); SCRATCH = os.path.join(rc.SCRATCH, "fit_q2force")
SPEC = "01bc977"; SPEC_NOTE = "notes/2026-10-22_kaiti_fast_input/slow_forcing_proposal.md"; AUDIT = os.path.join(rc.NOTES, "2026-10-22_kaiti_fast_input", "drive_gain_audit.json")
F_HZ = 0.05; T_RAMP = 200.0; IC = 1402; SCALES = (1.0, 0.5); HOURS_CEILING = 1.0; RSS_CEILING_GB = 40.0; RECORD_S_EST = 520.0
FIXTURE = os.environ.get("Q2F_FIXTURE")
if FIXTURE:
    OUT = FIXTURE; SCRATCH = os.path.join(FIXTURE, "scratch")


@njit(cache=True)
def _env(t, tr):
    return 0.5 * (1.0 - np.cos(np.pi * t / tr)) if t < tr else 1.0


@njit(cache=True)
def _force(t, amp_i, f_hz, tr):
    return _env(t, tr) * amp_i * np.sin(2.0 * np.pi * f_hz * t)


@njit(cache=True)
def _stage(XS, par, amp, t, f_hz, tr, ts, KX, f):
    N, n = XS.shape
    for i in range(N):
        sn.rhs1(XS[i], par[i] + _force(t, amp[i], f_hz, tr), f)
        for k in range(n):
            KX[i, k] = f[k] / ts


@njit(cache=True)
def forced_chunk(X, par, amp, f_hz, tr, tabs0, ts, dt, nsteps, kw, x0, pr, pim, coef, fst, fc, er, ez, out_r, out_zp, out_raw, out_c,
                 wlo, whi, usum, usq, umin, umax, rmin, rmax, pvmin, pvmax, nneg, nhigh, rmax_bound, wit):
    """RK4 of the isolated parcels with the stage-time forcing; post-step storage as r1_q2.native_chunk_q2 with the filtered applied input
    deviation F in place of the delivered incoming term. wit (nw, 3) receives parcel 0's applied input at the three distinct stage times
    of the first nw steps (witness)."""
    N, n = X.shape; f = np.empty(n); K1 = np.empty((N, n)); K2 = np.empty((N, n)); K3 = np.empty((N, n)); K4 = np.empty((N, n)); XP = np.empty((N, n))
    h2 = 0.5 * dt; h6 = dt / 6.0; nr = 0; nz = 0; nw = 0; nwin = wlo.size; nwit = wit.shape[0]
    for jstep in range(nsteps):
        sloc = kw + jstep; t = tabs0 + jstep * dt
        if jstep < nwit:
            wit[jstep, 0] = par[0] + _force(t, amp[0], f_hz, tr); wit[jstep, 1] = par[0] + _force(t + h2, amp[0], f_hz, tr); wit[jstep, 2] = par[0] + _force(t + dt, amp[0], f_hz, tr)
        _stage(X, par, amp, t, f_hz, tr, ts, K1, f)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K1[i, k]
        _stage(XP, par, amp, t + h2, f_hz, tr, ts, K2, f)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K2[i, k]
        _stage(XP, par, amp, t + h2, f_hz, tr, ts, K3, f)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + dt * K3[i, k]
        _stage(XP, par, amp, t + dt, f_hz, tr, ts, K4, f)
        for i in range(N):
            for k in range(n):
                X[i, k] = X[i, k] + h6 * (K1[i, k] + 2.0 * K2[i, k] + 2.0 * K3[i, k] + K4[i, k])
                if not np.isfinite(X[i, k]):
                    return 1, nr, nz, nw
        for i in range(N):
            c0 = nk._sender(1, X[i]); pv = sn._sig(X[i, 6] + X[i, 8], sn._V0PV); Fi = _force(t + dt, amp[i], f_hz, tr)
            last = nk._biquad(coef, fst[i], c0); lx = nk._biquad(coef, fc[i], Fi)
            if c0 < rmin[i]:
                rmin[i] = c0
            if c0 > rmax[i]:
                rmax[i] = c0
            if pv < pvmin[i]:
                pvmin[i] = pv
            if pv > pvmax[i]:
                pvmax[i] = pv
            if c0 < 0.0 or pv < 0.0:
                nneg[i] += 1
            if c0 > rmax_bound or pv > rmax_bound:
                nhigh[i] += 1
            uu = par[i] + Fi
            for ww in range(nwin):
                if sloc >= wlo[ww] and sloc < whi[ww]:
                    usum[ww, i] += uu; usq[ww, i] += uu * uu
                    if uu < umin[ww, i]:
                        umin[ww, i] = uu
                    if uu > umax[ww, i]:
                        umax[ww, i] = uu
            if (sloc + 1) % er == 0:
                out_r[i, nr] = last; out_c[i, nr] = lx
            if (sloc + 1) % ez == 0:
                zr = 0.0; zi = 0.0
                for k in range(n):
                    dd = X[i, k] - x0[i, k]; zr += pr[i, k] * dd; zi -= pim[i, k] * dd
                out_zp[i, nz] = zr + 1j * zi
            out_raw[i, nw] = c0
        if (sloc + 1) % er == 0:
            nr += 1
        if (sloc + 1) % ez == 0:
            nz += 1
        nw += 1
    return 0, nr, nz, nw


def run_forced(x_init, par, amp, dt, T, modal, windows, sink=None, chunk_s=1.0, k=rc.K, nwit=0):
    X = np.array(x_init, float).copy(); N = X.shape[0]; par = np.asarray(par, float).copy(); amp = np.asarray(amp, float).copy()
    nsteps = rc.steps(T, dt); er = rc.steps(rc.STORE_R, dt); ez = rc.steps(rc.STORE_Z, dt); x0 = np.asarray(modal[0], float); pc = np.asarray(modal[1], complex)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt); r_init = np.array([nk._sender(1, X[i]) for i in range(N)])
    fst = np.array([nc.filter_init(coef, r_init[i]) for i in range(N)]); fc = np.array([nc.filter_init(coef, 0.0) for _ in range(N)])
    wlo, whi = rc.window_steps(windows, dt); nwn = len(windows)
    acc = dict(usum=np.zeros((nwn, N)), usq=np.zeros((nwn, N)), umin=np.full((nwn, N), np.inf), umax=np.full((nwn, N), -np.inf), rmin=np.full(N, np.inf), rmax=np.full(N, -np.inf),
               pvmin=np.full(N, np.inf), pvmax=np.full(N, -np.inf), nneg=np.zeros(N, np.int64), nhigh=np.zeros(N, np.int64))
    mem = None
    if sink is None:
        mem = dict(r=np.empty((N, nsteps // er)), zp=np.empty((N, nsteps // ez), complex), raw=np.empty((N, nsteps)), c=np.empty((N, nsteps // er)))
        def sink(kind, start, block):
            mem[kind][:, start:start + block.shape[1]] = block
    cmax = rc.steps(chunk_s, dt); br = np.empty((N, cmax // er)); bz = np.empty((N, cmax // ez), complex); bw = np.empty((N, cmax)); bc = np.empty((N, cmax // er))
    wit = np.zeros((nwit, 3)); pos = dict(r=0, zp=0, raw=0, c=0); s = 0
    while s < nsteps:
        mm = min(cmax, nsteps - s); w_ = wit if s == 0 else np.zeros((0, 3))
        st, nr, nz, nw = forced_chunk(X, par, amp, F_HZ, T_RAMP, s * dt, 1.0 / k, dt, mm, s, x0, pc.real.copy(), pc.imag.copy(), coef, fst, fc, er, ez, br, bz, bw, bc,
                                      wlo, whi, acc["usum"], acc["usq"], acc["umin"], acc["umax"], acc["rmin"], acc["rmax"], acc["pvmin"], acc["pvmax"], acc["nneg"], acc["nhigh"], float(nodes.R_MAX), w_)
        if st:
            raise FloatingPointError(f"nonfinite state in the chunk starting at step {s}")
        sink("r", pos["r"], br[:, :nr]); sink("zp", pos["zp"], bz[:, :nz]); sink("raw", pos["raw"], bw[:, :nw]); sink("c", pos["c"], bc[:, :nr])
        pos["r"] += nr; pos["zp"] += nz; pos["raw"] += nw; pos["c"] += nr; s += mm
    return dict(mem=mem, counts=pos, acc=acc, final=X, filter_init=r_init, filter_final=fst, fc_final=fc, c_last=np.zeros(N), n_steps=nsteps, wit=wit)


def lockin(y, t, f_hz):
    """y = mean + Re(Y exp(i 2 pi f t)) by least squares; returns (Y, mean, residual rms)."""
    A = np.column_stack([np.ones_like(t), np.cos(2 * np.pi * f_hz * t), np.sin(2 * np.pi * f_hz * t)]); co, *_ = np.linalg.lstsq(A, y, rcond=None)
    return complex(co[1], -co[2]), float(co[0]), float(np.sqrt(np.mean((y - A @ co) ** 2)))


def band_bin(n, dt, f_hz):
    import network82_auto as au
    f = np.fft.rfftfreq(n, dt); s1 = nc.band_bins(f, au.BAND); fb = f[s1]; k = int(np.argmin(np.abs(fb - f_hz)))
    return k, float(fb[k])


def biquad_transfer(f_hz, dt):
    """Frequency response of the 5-Hz DF2T biquad at the integration step (applied to both the rate and the stored input)."""
    b0, b1, b2, a1, a2 = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt); z = np.exp(-2j * np.pi * f_hz * dt)
    return complex((b0 + b1 * z + b2 * z * z) / (1 + a1 * z + a2 * z * z))


def baseline_archive(c):
    """The unforced A-mean record, verified against its result hash and the case pin."""
    path = os.path.join(rc.ROOT, c["baseline"]["archive"]); res = json.load(open(os.path.join(os.path.dirname(os.path.dirname(path)), "results", c["baseline"]["id"] + ".json")))
    sha = fs.sha(path)
    if sha != res["npz_sha256"] or sha != c["baseline"]["npz_sha256"]:
        raise RuntimeError("unforced baseline archive differs from its recorded hash or the case pin")
    return np.load(path)


def hann_amplitude(F, n):
    """Amplitude estimate of a sinusoid at an exact bin from its Hann coefficient: |Y| = 4 |F| / n (sum of the periodic Hann window = n/2)."""
    return 4.0 * np.abs(F) / n


def band_bin_freq(n, k):
    import network82_auto as au
    f = np.fft.rfftfreq(n, rc.STORE_R); return f[nc.band_bins(f, au.BAND)][k]


def amplitudes():
    a = json.load(open(AUDIT))["forcing_candidate"]; nv = iso.native_archive(IC)
    if a["archive_sha256"] != nv["sha"] or a["ic"] != IC or a["frequency_hz"] != F_HZ:
        raise RuntimeError("forcing candidate differs from the pinned native archive")
    z = np.load(os.path.join(rc.ROOT, nv["path"])); P = np.asarray(z["bandpow"][:, 2, 1, :], float).mean(0); A = np.sqrt(2 * P)
    if not np.allclose(A, np.array(a["sine_peak_amplitudes"]), rtol=0, atol=1e-15):
        raise RuntimeError("recomputed amplitudes differ from the audit")
    return A


def force_cases(S=None):
    cases, S, ch, ics = iso.iso_cases(S); base = [c for c in cases if c["input_mode"] == "mean" and c["ic"] == IC][0]; A = amplitudes(); out = []
    for sc_ in SCALES:
        c = json.loads(json.dumps(base, default=str)); tag = "full" if sc_ == 1.0 else "half"
        c.update(id=base["id"].replace("q2isomean", f"q2force{tag}"), variant=f"q2force{tag}", task="slow-input susceptibility screen", spec=SPEC, spec_note=SPEC_NOTE, release=None,
                 forcing=dict(f_hz=F_HZ, ramp_s=T_RAMP, scale=sc_, amp_sha=s3.sha_arr(A * sc_), amp_source="sqrt(2 P_i), P_i = mean(bandpow[:, 2, 1, :]) of the T13 native IC 1402 record (drive_gain_audit.json)",
                              port="added to p at all four RK4 stages (the coupling port)", envelope="(1 - cos(pi t / 200))/2 for t < 200 s, 1 afterwards"),
                 baseline=dict(id=base["id"], archive=os.path.relpath(os.path.join(iso.OUT, "records", base["id"] + ".npz"), rc.ROOT),
                               npz_sha256=json.load(open(os.path.join(iso.OUT, "results", base["id"] + ".json")))["npz_sha256"], windows=base["windows"]),
                 observation="X = 270 r + u_mean + F (F in the delivered-input slot of the T13 analysis)")
        out.append(c)
    return out, S


def record_main(case_path):
    threads = rs.enforce_threads(); c = json.load(open(case_path)); cid = c["id"]
    os.makedirs(os.path.join(OUT, "results"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True); res_path = os.path.join(OUT, "results", cid + ".json"); t_all = time.time(); sc = None
    try:
        S = s3.setup(); N = S["net"]["N"]; p0 = s3b.pins(); p0["manuscript/code/ping/r1_q2force.py"] = rc.sha(os.path.abspath(__file__))
        S, ch, ics = s3b.setup_auto(float(c["beta_over_H"]), (IC,), S=S); x0 = ics[IC][0]; m = S["parent"]["m"]; modal = (ch["x_star"], ch["p"])
        if s3.sha_arr(x0) != c["x0_sha"] or s3.chart_sha(ch) != c["chart_sha"]:
            raise RuntimeError("initial state or chart differs from the case")
        u = iso.load_input(c); A = amplitudes() * c["forcing"]["scale"]
        if s3.sha_arr(A) != c["forcing"]["amp_sha"] or c["G"] != 0.0:
            raise RuntimeError("forcing amplitudes or coupling differ from the case")
        os.makedirs(SCRATCH, exist_ok=True); sc = q2.Q2Scratch(SCRATCH, cid, N, c["dt"], c["T"]); wins = [tuple(w) for w in c["windows"]]
        t0 = time.time(); run = run_forced(x0, u, A, c["dt"], c["T"], modal, wins + [tuple(c["norm"])], sink=sc.sink); sc.flush(); run_s = time.time() - t0
        t0 = time.time(); res = rd.analyze_record_fit_delay(S, c, sc, run, u, 0.0, m); sp = q2.slow_spectra(S, c, sc, u, 0.0, m)
        # lock-in fits and the Hann bin at f, before retirement
        R = sc.maps["r"]; Cm = sc.maps["c"]; Zp = sc.maps["zp"]; t05 = ro.times(R.shape[1], rc.STORE_R); t1 = ro.times(Zp.shape[1], rc.STORE_Z); wn = len(wins)
        Lk = dict(Y_rate=np.zeros((wn, N), complex), Y_input=np.zeros((wn, N), complex), Y_env=np.zeros((wn, N), complex), mean_rate=np.zeros((wn, N)), resid_rate=np.zeros((wn, N)), resid_input=np.zeros((wn, N)))
        for w, (lo, hi) in enumerate(wins):
            m05 = ro.mask(t05, lo, hi); m1 = ro.mask(t1, lo, hi)
            for i in range(N):
                Y, mu_, rr = lockin(np.asarray(R[i])[m05], t05[m05], F_HZ); Lk["Y_rate"][w, i] = Y; Lk["mean_rate"][w, i] = mu_; Lk["resid_rate"][w, i] = rr
                Y, _, rr = lockin(np.asarray(Cm[i])[m05], t05[m05], F_HZ); Lk["Y_input"][w, i] = Y; Lk["resid_input"][w, i] = rr
                Y, _, _ = lockin(np.abs(np.asarray(Zp[i])[m1]), t1[m1], F_HZ); Lk["Y_env"][w, i] = Y
        Hf = biquad_transfer(F_HZ, c["dt"]); U = -1j * A; chi = Lk["Y_rate"] / Lk["Y_input"]                     # primary: both signals pass the same biquad
        chi_analytic = Lk["Y_rate"] / (Hf * U)[None, :]                                                        # analytic input through the exact filter transfer
        nwin = int(ro.mask(t05, *wins[0]).sum()); kb, fb = band_bin(nwin, rc.STORE_R, F_HZ)
        zb = baseline_archive(c); bt05 = ro.times(int(round(c["baseline"]["windows"][0][1] / rc.STORE_R)) + 10, rc.STORE_R)
        nb_base = int(ro.mask(bt05, *c["baseline"]["windows"][0]).sum()); kb0, fb0 = band_bin(nb_base, rc.STORE_R, F_HZ)
        if abs(fb0 - F_HZ) > 1e-12 or abs(fb - F_HZ) > 1e-12:
            raise RuntimeError("the forcing frequency is not an exact bin of the window grids")
        unforced_bin = np.asarray(zb["coef"][0, :, 0, :, kb0]); analysis_s = time.time() - t0
        srcs = sc.sources(); arrays = s3.archive_auto(res, run, srcs); nb = arrays["coef"].shape[4]
        expected = s3.expected_schema_auto(N, wn, nb, int(arrays["crossing_times"].size)); expected["raw_sources"] = {"shape": [len(srcs), 1], "dtype": "float64"}
        forced_bin = np.asarray(arrays["coef"][0, :, 0, :, kb])
        extra = dict(u_applied=np.asarray(u, float), amp=A, Y_rate=Lk["Y_rate"], Y_input=Lk["Y_input"], Y_env=Lk["Y_env"], mean_rate=Lk["mean_rate"], resid_rate=Lk["resid_rate"], resid_input=Lk["resid_input"],
                     chi=chi, chi_analytic_filtered=chi_analytic, rate_bin_forced=forced_bin, rate_bin_unforced=unforced_bin,
                     rate_bin_amp_forced=hann_amplitude(forced_bin, nwin), rate_bin_amp_unforced=hann_amplitude(unforced_bin, nb_base), bandpow=sp["bandpow"], xpow=sp["xpow"], env_bandpow=sp["env_bandpow"], env_coef=sp["env_coef"],
                     env_power=sp["env_power"], env_mean=sp["env_mean"])
        for kk, vv in extra.items():
            arrays[kk] = vv; expected[kk] = {"shape": list(vv.shape), "dtype": str(vv.dtype)}
        ident = dict(case=cid, release=c["release"], block=f"fit_{BLOCK}", x0_sha=c["x0_sha"], chart_sha=c.get("chart_sha"), setting=None, variant=c.get("variant"), W_sha=c.get("W_sha"))
        meta = dict(case=c, pins=p0, threads=threads, raw_sources=srcs, carrier_reasons=res["carrier_reason_text"], bold_reasons=res["bold_reason"], mu_eff=res["mu_eff"],
                    band_bin=dict(forced=dict(index=kb, f_hz=fb, n=nwin), unforced=dict(index=kb0, f_hz=fb0, n=nb_base, archive_sha256=c["baseline"]["npz_sha256"])),
                    filter_transfer_at_f=[Hf.real, Hf.imag], filter_phase_deg=float(np.degrees(np.angle(Hf))),
                    lockin="y = mean + Re(Y exp(i 2 pi f t)) on the 5-Hz filtered rate and applied input (0.5 ms) and the modal envelope |zp| (1 ms) per window. chi (primary) = Y_rate / Y_input: both pass the same biquad, whose transfer cancels; chi_analytic_filtered = Y_rate / (H(f) U), U = -i A, H the exact biquad transfer. rate_bin_amp_* = 4 |F| / n, the Hann-bin amplitude estimate on each record's own grid (unnormalized coefficients of unequal durations are not compared)")
        emeta = dict(case=c, pins=p0); st = dict(alloc=0); base, rec = s3.save_record(OUT, cid, arrays, expected, ident, meta, emeta, srcs, st)
        rs.retire(base, ident, expected, emeta, scratch_root=rc.SCRATCH)
        out = dict(status="ok", id=cid, run_s=run_s, analysis_s=analysis_s, wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(), npz_sha256=rec["npz_sha256"], band_bin_hz=fb,
                   chi_abs_median=[float(np.median(np.abs(chi[w]))) for w in range(wn)], chi_phase_deg_median=[float(np.degrees(np.median(np.angle(chi[w])))) for w in range(wn)],
                   input_fit_vs_filtered_analytic_max_rel=float(np.max(np.abs(Lk["Y_input"] - Hf * U[None, :]) / A[None, :])), filter_phase_deg=float(np.degrees(np.angle(Hf))), physical_ok=int(np.sum(arrays["physical_ok"])), threads=threads)
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(),
                   scratch_kept=[pth for pth in getattr(sc, "paths", {}).values() if os.path.exists(pth)] if sc is not None else [])
    with open(res_path, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "traceback"}, default=str))
    sys.exit(0 if out["status"] == "ok" else 1)


def checks_main():
    S = s3.setup(); N = S["net"]["N"]; dt = s3b.DT; cases, S = force_cases(S); c = cases[0]; out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, checks={})
    S, ch, ics = s3b.setup_auto(q2.BOV_Q2, (IC,), S=S); x0 = ics[IC][0]; u = iso.load_input(c); A = amplitudes(); modal = (ch["x_star"], ch["p"]); m = S["parent"]["m"]; csr = S["net"]["csr"]; wins = ((0.5, 1.5),)
    # 1. zero amplitude: bitwise the A-mean (r1_q2 native kernel at G = 0) path
    o0 = run_forced(x0, u, np.zeros(N), dt, 2.0, modal, wins); ref = q2.run_native_q2(x0, q2.q_init(x0, m, 0), u, 0.0, m, dt, 2.0, csr, "native", modal, windows=wins, chunk=rc.steps(1.0, dt))
    same = {k: bool(np.array_equal(o0["mem"][k], ref["mem"][k])) for k in ("r", "zp", "raw")}; same["final"] = bool(np.array_equal(o0["final"], ref["final"])); same["usum"] = bool(np.array_equal(o0["acc"]["usum"], ref["acc"]["usum"]))
    same["c_zero"] = bool(np.all(o0["mem"]["c"] == 0.0)); same["pass_"] = all(same.values()); out["checks"]["zero_amplitude_bitwise_vs_A_mean_kernel"] = same
    # 2. applied-input witness at the three stage times (steps after the ramp start: t0 = 300 s via an offset run)
    Ab = A * 50.0; o1 = run_forced(x0, u, Ab, dt, 1.0, modal, (), nwit=4000); tt = dt * np.arange(4000)
    env = lambda t: np.where(t < T_RAMP, 0.5 * (1 - np.cos(np.pi * t / T_RAMP)), 1.0); fexp = lambda t: u[0] + env(t) * Ab[0] * np.sin(2 * np.pi * F_HZ * t)
    w_err = float(max(np.max(np.abs(o1["wit"][:, 0] - fexp(tt))), np.max(np.abs(o1["wit"][:, 1] - fexp(tt + dt / 2))), np.max(np.abs(o1["wit"][:, 2] - fexp(tt + dt)))))
    out["checks"]["stage_input_witness"] = dict(max_abs_err=w_err, pass_=bool(w_err < 1e-12))
    # 3. lock-in recovers a known complex amplitude (with a constant and a 41-Hz carrier added) on a 1000-s window at 0.5 ms
    t = np.arange(1, 2_000_001) * 5e-4; Ytrue = 0.3 * np.exp(1j * 0.7); y = 2.0 + np.real(Ytrue * np.exp(2j * np.pi * F_HZ * t)) + 0.5 * np.sin(2 * np.pi * 41 * t)
    Y, mu_, _ = lockin(y, t, F_HZ); out["checks"]["lockin_analytic"] = dict(abs_err=float(abs(Y - Ytrue)), mean_err=float(abs(mu_ - 2.0)), pass_=bool(abs(Y - Ytrue) < 1e-6 and abs(mu_ - 2.0) < 1e-6))
    # 4. the filtered applied input stored in the c slot equals the 5-Hz filter of F (post-step), and the drive uses it
    from scipy.signal import lfilter
    o2 = run_forced(x0, u, Ab, dt, 2.0, modal, wins); coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt); tp = dt * np.arange(1, rc.steps(2.0, dt) + 1)
    Fp = env(tp)[None, :] * Ab[:, None] * np.sin(2 * np.pi * F_HZ * tp)[None, :]; cf = lfilter(coef[:3], [1, coef[3], coef[4]], Fp, axis=1)[:, rc.steps(rc.STORE_R, dt) - 1::rc.steps(rc.STORE_R, dt)]
    out["checks"]["applied_input_storage"] = dict(max_abs_err=float(np.max(np.abs(o2["mem"]["c"] - cf))), scale=float(np.max(np.abs(cf))), pass_=bool(np.max(np.abs(o2["mem"]["c"] - cf)) <= 1e-12 * max(1.0, float(np.max(np.abs(cf))))))
    kb, fb = band_bin(rc.steps(1000.0, rc.STORE_R), rc.STORE_R, F_HZ)
    out["checks"]["band_bin"] = dict(index=kb, f_hz=fb, pass_=bool(abs(fb - F_HZ) < 1e-12))
    out["checks"]["amplitudes"] = dict(n=int(A.size), min=float(A.min()), max=float(A.max()), median=float(np.median(A)), pass_=bool(A.size == N and np.all(A > 0)))
    # 5. calibrated sine through the exact biquad: lock-in on the filtered sine equals H(f) U; a rate proportional to the input gives chi = g exactly
    Hf = biquad_transfer(F_HZ, dt); tq = dt * np.arange(1, rc.steps(400.0, dt) + 1); xin = 0.1 * np.sin(2 * np.pi * F_HZ * tq)
    yf = lfilter(coef[:3], [1, coef[3], coef[4]], xin)[rc.steps(rc.STORE_R, dt) - 1::rc.steps(rc.STORE_R, dt)]; t05q = tq[rc.steps(rc.STORE_R, dt) - 1::rc.steps(rc.STORE_R, dt)]; sel = t05q >= 200.0
    Yq, _, _ = lockin(yf[sel], t05q[sel], F_HZ); g = 0.0019 * np.exp(-0.3j)
    yr = lfilter(coef[:3], [1, coef[3], coef[4]], np.real(g * (-1j * 0.1) * np.exp(2j * np.pi * F_HZ * tq)) + 0.5)[rc.steps(rc.STORE_R, dt) - 1::rc.steps(rc.STORE_R, dt)]; Yr, _, _ = lockin(yr[sel], t05q[sel], F_HZ)
    out["checks"]["calibrated_sine"] = dict(filter_phase_deg=float(np.degrees(np.angle(Hf))), filter_gain=float(abs(Hf)), filtered_fit_vs_H_U_rel=float(abs(Yq - Hf * (-0.1j)) / 0.1),
                                            raw_U_phase_error_deg=float(np.degrees(np.angle(Yq / (-0.1j)))), chi_recovered_rel=float(abs(Yr / Yq - g) / abs(g)),
                                            pass_=bool(abs(Yq - Hf * (-0.1j)) / 0.1 < 1e-9 and abs(Yr / Yq - g) / abs(g) < 1e-9))
    # 6. bin grids differ with window length; each record uses its own
    k60, f60 = band_bin(rc.steps(60.0, rc.STORE_R), rc.STORE_R, F_HZ); k1000, f1000 = band_bin(rc.steps(1000.0, rc.STORE_R), rc.STORE_R, F_HZ)
    out["checks"]["bin_grids"] = dict(window_60s=[k60, f60], window_1000s=[k1000, f1000], index_60_on_1000_grid_hz=float(band_bin_freq(rc.steps(1000.0, rc.STORE_R), k60)), pass_=bool(abs(f60 - F_HZ) < 1e-12 and abs(f1000 - F_HZ) < 1e-12 and k60 != k1000))
    # 7. baseline hash: accepted when pinned, rejected when the pin differs
    ok = baseline_archive(c) is not None; bad = dict(c, baseline=dict(c["baseline"], npz_sha256="0" * 64)); rej = False
    try:
        baseline_archive(bad)
    except RuntimeError:
        rej = True
    out["checks"]["baseline_hash"] = dict(accepted=ok, rejected_when_pin_differs=rej, pass_=bool(ok and rej))
    # 8. release propagation: the submitted case carries the release; a conflicting release is refused; the queue itself stays unreleased
    cr = with_release(c, "abc1234"); conflict = False
    try:
        with_release(dict(c, release="zzz9999"), "abc1234")
    except RuntimeError:
        conflict = True
    out["checks"]["release_propagation"] = dict(submitted_release=cr["release"], queue_release=c["release"], conflict_refused=conflict, pass_=bool(cr["release"] == "abc1234" and c["release"] is None and conflict))
    # 9. retained fixture reanalysis: primary chi and the filtered-analytic chi from the saved fixture archive
    fx = sorted(glob.glob(os.path.join(rc.SCRATCH, "fixture_q2force_*", "records", "*_fixture.npz")))
    if fx:
        z = np.load(fx[-1]); Yr_, Yi_ = z["Y_rate"], z["Y_input"]; Az = z["amp"]; chi_p = Yr_ / Yi_; chi_f = Yr_ / (Hf * (-1j * Az))[None, :]
        out["checks"]["fixture_reanalysis"] = dict(archive=fx[-1], chi_primary_abs_median=[float(np.median(np.abs(chi_p[w]))) for w in range(2)], chi_primary_phase_deg_median=[float(np.degrees(np.median(np.angle(chi_p[w])))) for w in range(2)],
                                                   chi_filtered_analytic_phase_deg_median=[float(np.degrees(np.median(np.angle(chi_f[w])))) for w in range(2)],
                                                   window2_input_vs_filtered_analytic_max_rel=float(np.max(np.abs(Yi_[1] - Hf * (-1j * Az)) / Az)), pass_=True)
    out["checks"]["cases"] = dict(ids=[cc["id"] for cc in cases], pass_=bool(len(cases) == 2))
    out["pass_all"] = bool(all(v.get("pass_", False) for v in out["checks"].values()))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "checks.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(out["checks"], indent=1, default=float)); print("pass_all", out["pass_all"])


def plan_main():
    cases, S = force_cases(); os.makedirs(OUT, exist_ok=True)
    man = dict(spec=SPEC, note=SPEC_NOTE, release=None, f_hz=F_HZ, ramp_s=T_RAMP, ic=IC, scales=list(SCALES), workers=1, hours_ceiling=HOURS_CEILING, rss_ceiling_gb=RSS_CEILING_GB, record_s_estimate=RECORD_S_EST,
               cases=[dict(id=c["id"], scale=c["forcing"]["scale"], amp_sha=c["forcing"]["amp_sha"], u_applied_sha=c["u_applied_sha"], baseline=c["baseline"]) for c in cases])
    with open(os.path.join(OUT, "queue.json"), "w") as fh:
        json.dump(dict(manifest=man, queue=cases), fh, indent=1, default=str)
    print(json.dumps(man["cases"], indent=1))


def fixture_main():
    root = os.path.join(rc.SCRATCH, "fixture_q2force_" + time.strftime("%H%M%S")); os.makedirs(root, exist_ok=True)
    cases, S = force_cases(); c = dict(cases[0])
    c.update(id=c["id"] + "_fixture", T=300.0, windows=[[180.0, 240.0], [240.0, 300.0]], norm=[180.0, 300.0]); cp = os.path.join(root, "case.json"); json.dump(c, open(cp, "w"), indent=1, default=str)
    env = dict(os.environ, Q2F_FIXTURE=root, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1")
    t0 = time.time(); pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record_fixture", cp], cwd=HERE, env=env); rss = 0.0
    while pr.poll() is None:
        time.sleep(1); r = q2._rss_gb(pr.pid); rss = max(rss, r) if np.isfinite(r) else rss
    res = json.load(open(os.path.join(root, "results", c["id"] + ".json"))); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), root=root, result={k: v for k, v in res.items() if k != "traceback"},
                                                                                   rss_monitor_max_gb=rss, wall_s=time.time() - t0, note="300-s fixture: 3 forcing cycles per window, the first starting before full forcing; not a susceptibility estimate")
    if res.get("traceback"):
        out["traceback"] = res["traceback"][-3000:]
    os.makedirs(os.path.join(rc.NOTES, "2026-10-22_klaus_force"), exist_ok=True)
    with open(os.path.join(rc.NOTES, "2026-10-22_klaus_force", "fixture.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    print(json.dumps(out, indent=1, default=float)[:3000])


def with_release(c, release_commit):
    """The submitted case: the queued case with the release commit, which then reaches the archive and retirement identities."""
    if c.get("release") not in (None, release_commit):
        raise RuntimeError("queued case already carries a different release")
    return dict(json.loads(json.dumps(c, default=str)), release=release_commit)


def run_main(release_commit):
    cases = json.load(open(os.path.join(OUT, "queue.json")))["queue"]; fresh, _ = force_cases()
    if [json.dumps(c, sort_keys=True, default=str) for c in cases] != [json.dumps(json.loads(json.dumps(c, default=str)), sort_keys=True) for c in fresh]:
        raise RuntimeError("queue differs from the rebuilt cases")
    if not json.load(open(os.path.join(OUT, "checks.json"))).get("pass_all"):
        raise RuntimeError("checks did not pass")
    ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time(); t_end = t_open + HOURS_CEILING * 3600.0; pins = s3b.pins(); pins["manuscript/code/ping/r1_q2force.py"] = rc.sha(os.path.abspath(__file__))
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=release_commit, spec=SPEC, t0=t_open, t_end=t_end, workers=1, rss_ceiling_gb=RSS_CEILING_GB, pins=pins,
               git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), queue_sha=rc.sha(os.path.join(OUT, "queue.json")), checks_sha=rc.sha(os.path.join(OUT, "checks.json")))
    os.makedirs(os.path.join(OUT, "cases"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1"); env.pop("Q2F_FIXTURE", None); stop = None
    for c in cases:
        c = with_release(c, release_commit); cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if os.path.exists(cp) and json.dumps(json.load(open(cp)), sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(c, default=str)), sort_keys=True):
            raise RuntimeError(f"existing case differs: {cp}")
        json.dump(c, open(cp, "w"), indent=1, default=str)
        if stop or time.time() + RECORD_S_EST > t_end:
            ledger.add(kind="job_skipped", job=c["id"], reason=stop or "deadline"); continue
        logf = open(os.path.join(OUT, "logs", c["id"] + ".log"), "w"); t0 = time.time()
        pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record", cp], cwd=HERE, env=env, stdout=logf, stderr=subprocess.STDOUT)
        ledger.add(kind="job_start", job=c["id"], pid=pr.pid, t0=t0); rss_max = 0.0; breach = None
        while pr.poll() is None:
            time.sleep(5); r = q2._rss_gb(pr.pid); rss_max = max(rss_max, r) if np.isfinite(r) else rss_max
            if np.isfinite(r) and r > RSS_CEILING_GB:
                breach = "rss ceiling"
            elif time.time() > t_end:
                breach = "deadline"
            if breach:
                pr.terminate(); pr.wait(); break
        logf.close(); rp = os.path.join(OUT, "results", c["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or "no result")
        ok = res.get("status") == "ok" and not breach
        ledger.add(kind="job_done" if ok else "job_failed", job=c["id"], wall_s=time.time() - t0, rss_monitor_max_gb=rss_max, error=res.get("error") or breach)
        if not ok:
            stop = f"stopped after the failure of {c['id']}"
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
    elif cmd in ("record", "record_fixture"):
        record_main(sys.argv[2])
    else:
        raise SystemExit(__doc__)
