"""Block S: external-noise spectrum test at the current PING- point (Kaiti's notes/2026-10-23_kaiti_synthesis/noise_spectrum_handoff.md,
f4a0fe8; K's approval of the bounded follow-up recorded there). Prepared, not released.

Four records at the accepted native PING- setting of the independent-noise ensemble (seeds 4201 and 4202, release 496fdb6, accepted in
noise_results_review.md): the external noise of every parcel is passed through a causal fourth-order digital Butterworth filter at 1 Hz,
high-pass (hpnoise: ISO-depleted input) or low-pass (lpnoise: ISO-retaining input), before it enters the kernel. The latent PCG64(seed)
unit-normal sequence is drawn exactly as in the native record, from absolute time zero, in the same chunk order (sequential rows, chunk
invariant); the filter state starts at zero and is carried across chunks and segments. The frozen kernel receives the filtered sequence
in place of the white one, so the filtered input w_k = sigma dW_k/dt (piecewise constant per step) enters the input port at all four RK4
stages and, through the 5-Hz anti-alias filter, the direct observation xi_f, exactly as the native input did; incoming transmission is
native; the filtered input is not rescaled. Everything else (equilibrium x0, parameters, coupling, onset, 3000 s total, retained
600-3000 s, windows [1000, 2000) and [2000, 3000) s, normalization [1000, 3000) s) is the accepted native case.

Implementation. The frozen modules are imported, never edited. r1_q2noisyf.run_native_noisyf draws its increments by calling
gen.standard_normal((steps, N)) chunk by chunk; FilteredStream wraps the frozen generator, returns the same latent normals (kind none,
bitwise) or their filtering (scipy sosfilt, second-order sections, state carried), and sinks every returned row into a native-cadence
input scratch. record_filtered is a copy of r1_q2noisyf.record_noisyf with declared insertions (filtered generator, input scratch,
input spectra and observation witness after integration, extra archive fields and metadata; diff in the block README). The native
bypass (kind none) therefore matches the frozen record path bitwise, which the fixture demonstrates against the frozen fixture record.

Retained before scratch retirement: per node, Hann-periodogram band powers of the delivered input at native cadence (0.25 ms) over the
production windows and over onset intervals, the input's primary-band Hann coefficients at the production bins (the measured filtered
input spectrum for the linear-transfer comparison), 1-s variances of the first 20 s (filter warm-up from time zero), and the witness
that the archived direct observation xi_f equals the 5-Hz anti-alias filtering of the stored input (the kernel received this input in
the observation path; the field path is witnessed in the checks by running the kernel on the stored sequence as fixed increments).

Gates (as the ensemble block): manifest pins, driver and queue equal at launch and before each submission; checks and fixture on the
same pins; archive identity and archived case equal the submitted case; hashes agree across worker result, ledger and sidecar; closure,
retention, witness and latent identity; one worker, 45-GB RSS monitor, free disk above max(60 GB, transient + 10 GB), two-hour block
ceiling from launch, stop on the first failure with scratch preserved; a release already opened is refused.

    ../.venv/bin/python r1_noise_spectrum.py check | plan | fixture | witness | run <release-commit> | record <case> | record_fixture <case> <out_dir>
"""
import copy, csv, glob, json, os, re, subprocess, sys, time, traceback
import numpy as np
from numba import njit
from scipy.signal import butter, sosfilt, sosfreqz

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import network_compare as nk, noise_compare as nc, hemodynamics as hd
import r1_core as rc, r1_observe as ro, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_stage2 as s2
import r1_q2 as q2, r1_q2fast as fq, r1_q2isominus as qim, r1_q2noisyf as qm, r1_slcal as sl, r1_noise_ens as ne

BLOCK = "noisespectrum"; OUT = os.path.join(rc.NOTES, "2026-10-23_klaus_noisespectrum"); SCRATCH = os.path.join(rc.SCRATCH, "fit_noisespectrum")
FIX_DIR = os.path.join(rc.SCRATCH, "fixture_noisespectrum"); FIX_SCRATCH = os.path.join(rc.SCRATCH, "fit_noisespectrum_fixture")
SPEC = "f4a0fe8"; SPEC_NOTE = "notes/2026-10-23_kaiti_synthesis/noise_spectrum_handoff.md"
BASE_DIR = os.path.join(rc.NOTES, "2026-10-23_klaus_noiseens"); BASE_RELEASE = "496fdb6"; BASE_ACCEPT = "notes/2026-10-23_kaiti_synthesis/noise_results_review.md"
SEEDS = (4201, 4202); PREFIX = "q2s"; ARMS = ("hpnoise", "lpnoise"); DT = s3b.DT; FS = 1.0 / DT
FC_HZ = 1.0; ORDER = 4; REF_F = (0.01, 0.0316, 0.1, 0.316, 1.0, 3.16, 10.0, 30.0, 40.0, 60.0, 100.0, 1000.0)
INPUT_BANDS = ((0.0, 0.01), (0.01, 0.1), (0.1, 1.0), (1.0, 5.0), (5.0, 30.0), (30.0, 60.0), (60.0, 200.0), (200.0, 2000.0))
ONSET_ABS = ((0.0, 10.0), (0.0, 100.0), (0.0, 400.0), (400.0, 1000.0)); WARMUP_S = 20; REF_VAR_ABS = (100.0, 400.0)
HOURS_CEILING = 2.0; RSS_CEILING_GB = 45.0; MIN_FREE_GB = 60.0; MARGIN_GB = 10.0; EST_S = 720.0
KERNELS = ne.KERNELS; FIX_SCHED = ne.FIX_SCHED
VARY = {"id", "variant", "id_prefix", "block", "task", "spec", "spec_notes", "release", "frozen_from", "independent_factor", "noise_filter", "observation"}
ATLAS = os.path.join(rc.NOTES, "2026-10-17_klaus_R1", "stage2", "atlas", "s2_mu-4_a1_b0.5_ell0.6.npz")
SETTING = os.path.join(rc.NOTES, "2026-10-17_klaus_R1", "stage2", "records", "s2_mu-4_a1_b0.5_ell0.6.npz")
HANN = {}


# ------------------------------------------------------------------ filter --------------------------------------------------------------
def design(kind):
    """Second-order sections of the fourth-order Butterworth at FC_HZ for the integration rate (bilinear transform); None for the bypass."""
    if kind == "none":
        return None
    if kind not in ARMS:
        raise ValueError(kind)
    return butter(ORDER, FC_HZ, "highpass" if kind == "hpnoise" else "lowpass", fs=FS, output="sos")


def response(sos, f_hz):
    """H(exp(i 2 pi f dt)) of the digital filter (1 for the bypass)."""
    f = np.atleast_1d(np.asarray(f_hz, float))
    if sos is None:
        return np.ones(f.size, complex)
    return sosfreqz(sos, worN=2.0 * np.pi * f * DT)[1]


def analytic_gain2(kind, f_hz):
    f = np.atleast_1d(np.asarray(f_hz, float))
    if kind == "none":
        return np.ones(f.size)
    return 1.0 / (1.0 + (FC_HZ / f) ** (2 * ORDER)) if kind == "hpnoise" else 1.0 / (1.0 + (f / FC_HZ) ** (2 * ORDER))


def band_fractions(sos, bands=INPUT_BANDS, n=20000):
    """Expected fraction of the white per-step variance sigma^2/dt passed into each band: the digital |H|^2 integrated over the band
    (trapezoid on a dense grid), divided by the Nyquist frequency; the white reference is the band width over the Nyquist frequency."""
    out = []
    for lo, hi in bands:
        f = np.linspace(max(lo, 1e-6), hi, n); g = np.abs(response(sos, f)) ** 2
        out.append(float(np.trapezoid(g, f) / (FS / 2.0)))
    return np.array(out)


class FilteredStream:
    """Wraps the frozen PCG64 generator. The frozen runner calls standard_normal((steps, N)) chunk by chunk in time order; this returns
    the same latent unit normals (sos None: bitwise) or their causal filtering with the state carried across calls from absolute time
    zero (zero initial state, no ramp), and sinks every returned row (time, node) into the input scratch. zero=True returns zeros (limit
    witness). The latent draws are never altered: the first returned chunk's raw draws are hashed for the identity check."""
    def __init__(self, gen, sos, N, sink=None, zero=False):
        self.gen = gen; self.sos = sos; self.N = N; self.sink = sink; self.zero = zero
        self.zi = None if sos is None else np.zeros((sos.shape[0], 2, N)); self.pos = 0; self.first_sha = None; self.first_n = 0; self.calls = 0

    def standard_normal(self, size):
        z = self.gen.standard_normal(size)
        if z.ndim != 2 or z.shape[1] != self.N:
            raise ValueError(f"unexpected draw shape {z.shape}")
        if self.pos == 0:
            self.first_sha = s3.sha_arr(np.ascontiguousarray(z)); self.first_n = int(z.shape[0])
        if self.zero:
            y = np.zeros_like(z)
        elif self.sos is None:
            y = z
        else:
            y, self.zi = sosfilt(self.sos, z, axis=0, zi=self.zi)
        if self.sink is not None:
            self.sink(self.pos, y)
        self.pos += z.shape[0]; self.calls += 1
        return y


def latent_first_sha(seed, n, N=82):
    return s3.sha_arr(np.ascontiguousarray(rc.noise_stream(seed, N).standard_normal((n, N))))


# ------------------------------------------------------------------ scratch, input spectra, witness ---------------------------------------
class SpectrumScratch(qm.NoisyScratch):
    """NoisyScratch plus the unit filtered latent sequence w (N, n_total) at native cadence from absolute time zero (retired with the rest)."""
    def __init__(self, root, cid, N, dt, T, T_total):
        super().__init__(root, cid, N, dt, T); n = rc.steps(T_total, dt); self.paths["w"] = os.path.join(root, f"{cid}_w.dat")
        if os.path.exists(self.paths["w"]):
            raise FileExistsError(self.paths["w"])
        self.maps["w"] = np.memmap(self.paths["w"], dtype=float, mode="w+", shape=(N, n)); self.pos["w"] = 0
        self.provenance["w"] = dict(dtype="float64", shape=[N, n], clock=f"one value per {dt * 1e3:g}-ms integration step from absolute t = 0 (step k drives the state update from k dt to (k + 1) dt)",
                                    bytes=int(N * n * 8), content="unit filtered latent sequence y_k as returned to the frozen runner; the kernel input of step k is sigma (sqrt(dt) y_k)/dt")

    def sink_w(self, start, block):
        self.maps["w"][:, start:start + block.shape[0]] = block.T; self.pos["w"] = start + block.shape[0]


def _hann(n):
    if n not in HANN:
        HANN[n] = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n)                                       # network82_auto.spec convention
    return HANN[n]


def band_powers(y, dt, bands):
    """Hann-periodogram band powers (variance units) of the mean-subtracted series: the network82_auto.spec scale 2 dt df / sum w^2 with
    half weight on the DC and Nyquist bins (r1_q2._band_sums convention); bands half-open [lo, hi)."""
    y = np.asarray(y, float); n = y.size; w = _hann(n); Y = np.fft.rfft((y - y.mean()) * w); f = np.fft.rfftfreq(n, dt)
    P2 = np.abs(Y) ** 2; scale = 2.0 * dt / np.sum(w ** 2) * (f[1] - f[0]); wgt = np.ones(f.size); wgt[0] = 0.5
    if n % 2 == 0:
        wgt[-1] = 0.5
    tol = 1e-6 * (f[1] - f[0])
    return np.array([scale * np.sum((wgt * P2)[(f >= lo - tol) & (f < hi - tol)]) for lo, hi in bands])


@njit(cache=True)
def _aa_replay(coef, dW, sig, dt, er, n_A, out):
    """The frozen kernel's direct-observation path on the stored increments: w_k = sig dW_k / dt through the 5-Hz biquad from zero state,
    sampled at the 0.5-ms store over the retained steps (k >= n_A)."""
    st = np.zeros(2); j = 0
    for k in range(dW.shape[0]):
        w = sig * dW[k] / dt
        x = nk._biquad(coef, st, w)
        if k >= n_A and (k + 1) % er == 0:
            out[j] = x; j += 1
    return j


def input_analysis(sc, c, sig, log=None):
    """From the input scratch w: per node and production window the input's primary-band Hann coefficients at the production bins, band
    power, Hann band powers over INPUT_BANDS and variance; the same band powers over the onset intervals; 1-s variances of the first
    WARMUP_S seconds and the reference variance over REF_VAR_ABS; the observation witness against the archived xi_f."""
    W = sc.maps["w"]; X = sc.maps["x"]; N, n = W.shape; dt = c["dt"]; sqdt = np.sqrt(dt); on = c["onset"]; t_ret = on["t_retain0"]
    er = rc.steps(rc.STORE_R, dt); n_A = rc.steps(t_ret, dt); t = ro.times(n, dt); coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
    wins = [tuple(w) for w in on["windows_abs"]]; wn = len(wins); nb = s3.n_band_bins(int(ro.mask(t, *wins[0]).sum()), dt)
    T_tot = on["t_total"]; onset = [(lo, min(hi, T_tot)) for lo, hi in ONSET_ABS if lo < T_tot]; ref = (REF_VAR_ABS[0], min(REF_VAR_ABS[1], T_tot))      # clipped to the record (fixture)
    sl_w = [np.flatnonzero(ro.mask(t, lo, hi)) for lo, hi in wins]; sl_o = [np.flatnonzero(ro.mask(t, lo, hi)) for lo, hi in onset]; sl_ref = np.flatnonzero(ro.mask(t, *ref))
    if any(ix.size == 0 for ix in sl_w + sl_o) or sl_ref.size == 0:
        raise RuntimeError("empty analysis interval")
    sl_w = [(int(ix[0]), int(ix[-1]) + 1) for ix in sl_w]; sl_o = [(int(ix[0]), int(ix[-1]) + 1) for ix in sl_o]; sl_ref = (int(sl_ref[0]), int(sl_ref[-1]) + 1)
    nbi = len(INPUT_BANDS); per = rc.steps(1.0, dt)
    out = dict(input_iso_coef=np.zeros((wn, N, nb), complex), input_iso_power=np.zeros((wn, N)), input_iso_scale=np.zeros(wn), input_bandpow=np.zeros((wn, nbi, N)), input_var=np.zeros((wn, N)),
               input_onset_bandpow=np.zeros((len(onset), nbi, N)), input_onset_var=np.zeros((len(onset), N)), input_var_1s=np.zeros((N, WARMUP_S)), input_var_ref=np.zeros(N),
               input_witness_maxabs=np.zeros(N), input_witness_equal=np.zeros(N, bool), input_mean=np.zeros((wn, N)))
    out["_onset_used"] = [list(o) for o in onset]; out["_ref_used"] = list(ref)
    xw = np.empty(X.shape[1]); t0 = time.time()
    for i in range(N):
        y = np.asarray(W[i], float)
        if not np.all(np.isfinite(y)):
            raise FloatingPointError("nonfinite stored input")
        dW = y * sqdt; wphys = sig * dW / dt
        j = _aa_replay(coef, dW, float(sig), float(dt), er, n_A, xw)
        if j != X.shape[1]:
            raise RuntimeError(f"witness sample count {j} differs from the x store {X.shape[1]}")
        xi = np.asarray(X[i], float); out["input_witness_maxabs"][i] = float(np.max(np.abs(xw - xi))); out["input_witness_equal"][i] = bool(np.array_equal(xw, xi))
        for w, (a, b) in enumerate(sl_w):
            seg = wphys[a:b]; F, scl, P = ro.band(seg, dt); out["input_iso_coef"][w, i, :F.size] = F; out["input_iso_power"][w, i] = P; out["input_iso_scale"][w] = scl
            out["input_bandpow"][w, :, i] = band_powers(seg, dt, INPUT_BANDS); out["input_var"][w, i] = float(np.var(seg)); out["input_mean"][w, i] = float(seg.mean())
        for o, (a, b) in enumerate(sl_o):
            seg = wphys[a:b]; out["input_onset_bandpow"][o, :, i] = band_powers(seg, dt, INPUT_BANDS); out["input_onset_var"][o, i] = float(np.var(seg))
        out["input_var_1s"][i] = wphys[:WARMUP_S * per].reshape(WARMUP_S, per).var(axis=1); out["input_var_ref"][i] = float(np.var(wphys[sl_ref[0]:sl_ref[1]]))
        if log is not None and (i + 1) % 20 == 0:
            log(f"input spectra {i + 1}/{N} nodes, {time.time() - t0:.0f} s")
    out["input_white_var"] = float(sig ** 2 / dt)
    return out


class WitnessFailure(RuntimeError):
    """An acceptance witness (observation or latent identity) failed: raised before the archive is written and before retirement."""
    def __init__(self, msg, witness, latent, kept):
        super().__init__(msg); self.witness = witness; self.latent = latent; self.kept = kept


# ------------------------------------------------------------------ worker (copy of r1_q2noisyf.record_noisyf with declared insertions) -------
def record_filtered(case_path, out_dir=None, scratch_root=None):
    """r1_q2noisyf.record_noisyf with the external noise filtered: the frozen generator wrapped by FilteredStream (declared filter of the
    case, state from zero at absolute t = 0), the unit filtered sequence kept in the input scratch at native cadence, input spectra and
    the observation witness computed after integration and the input scratch released before the frozen analysis; everything else is
    the frozen record path (fast spectra, analysis, counterfactuals, slow spectra, component BOLD with closure, archive, retention)."""
    out_dir = out_dir or OUT; scratch_root = scratch_root or SCRATCH
    threads = rs.enforce_threads(); c = json.load(open(case_path)); cid = c["id"]
    os.makedirs(os.path.join(out_dir, "results"), exist_ok=True); os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    res_path = os.path.join(out_dir, "results", cid + ".json"); log_path = os.path.join(out_dir, "logs", cid + ".progress")
    def log(msg):
        with open(log_path, "a") as fh:
            fh.write(time.strftime("%H:%M:%S ") + msg + "\n")
    t_all = time.time(); sc = None; rss_phase = {}
    try:
        S = s3.setup(); N = S["net"]["N"]; W = np.asarray(S["net"]["W"], float); p0 = s3b.pins()
        for nm in ("r1_q2.py", "r1_q2onset.py", "r1_q2fast.py", "r1_delay.py", "r1_q2isominus.py", "r1_q2noisyf.py", "r1_noise_ens.py", "r1_noise_spectrum.py"):
            p0[f"manuscript/code/ping/{nm}"] = rc.sha(os.path.join(HERE, nm))
        if s3.sha_arr(S["net"]["W"]) != c["W_sha"]:
            raise RuntimeError("worker network matrix differs from the case")
        st_ = qim.setting(S, c); x0 = st_["x"].reshape(N, 10); p = np.asarray(st_["p"], float); m = st_["m"]; modal = st_["modal"]; G = c["G"]
        sig = c["noise"]["sigma_input"]; gen0 = rc.noise_stream(c["seed"], N)
        arm = c["filter"]["arm"]
        if arm not in fq.ARMS or c["filter"]["kind"] != fq.ARMS[arm]["kind"] or c["filter"]["n_states"] != fq.ARMS[arm]["ns"] or abs(c["filter"]["wc_rad_s"] - fq.WC) > 1e-12:
            raise RuntimeError("filter parameters differ from the case")
        if arm != "native":
            raise RuntimeError("this block keeps the incoming transmission native")
        nf = c["noise_filter"]; sos = design(nf["kind"])                                                              # INSERTION: declared external-noise filter
        if (sos is None) != (nf["sos"] is None) or (sos is not None and not np.array_equal(np.asarray(nf["sos"], float), sos)) or nf["fs_hz"] != FS or nf["cutoff_hz"] != FC_HZ or nf["order"] != ORDER:
            raise RuntimeError("external-noise filter differs from the case")
        bo = fq.baseline_offset(c, m, N)
        os.makedirs(scratch_root, exist_ok=True); sc = SpectrumScratch(scratch_root, cid, N, c["dt"], c["T"], c["onset"]["t_total"])   # INSERTION: input scratch
        gen = FilteredStream(gen0, sos, N, sink=sc.sink_w)                                                                                # INSERTION: filtered latent stream
        t0 = time.time(); run = qm.run_record_noisyf(S, c, x0, p, G, m, modal, sc, sig, gen, log=log, bo=bo); sc.flush(); run_s = time.time() - t0; rss_phase["integration"] = rs.rss_bytes(); log(f"integration done {run_s:.0f} s")
        if gen.pos != run["n_steps"] or sc.pos["w"] != run["n_steps"]:                                                                     # INSERTION: every step drawn and stored
            raise RuntimeError(f"stored input steps {sc.pos['w']} / drawn {gen.pos} differ from the integration steps {run['n_steps']}")
        t0 = time.time(); inp = input_analysis(sc, c, sig, log=log); sc.release(["w"]); input_s = time.time() - t0; rss_phase["input_spectra"] = rs.rss_bytes()   # INSERTION
        log(f"input spectra and witness done {input_s:.0f} s, witness equal {int(inp['input_witness_equal'].sum())}/{N}, max abs {inp['input_witness_maxabs'].max():.3e}")
        witness = dict(nodes_equal=int(inp["input_witness_equal"].sum()), nodes=N, max_abs=float(inp["input_witness_maxabs"].max()), pass_=bool(inp["input_witness_equal"].all()),       # INSERTION: acceptance witnesses gate
                       statement="the archived direct observation xi_f equals, per node, the 5-Hz anti-alias filtering (zero state at t = 0) of sigma sqrt(dt) y_k / dt on the stored unit filtered sequence y, sampled at the 0.5-ms store over the retained interval")
        latent = dict(first_chunk_sha256=gen.first_sha, first_chunk_steps=gen.first_n, expected_first_chunk_sha256=latent_first_sha(c["seed"], gen.first_n, N), calls=gen.calls, steps=gen.pos)
        latent["pass_"] = bool(latent["first_chunk_sha256"] == latent["expected_first_chunk_sha256"] and latent["steps"] == run["n_steps"])
        if not (witness["pass_"] and latent["pass_"]):
            kept = sorted(pth for pth in sc.paths.values() if os.path.exists(pth))
            raise WitnessFailure(f"acceptance witness failed before archive and retirement (observation witness pass {witness['pass_']}, {witness['nodes_equal']}/{N} nodes, max abs {witness['max_abs']:.3e}; latent identity pass {latent['pass_']}); scratch preserved: {kept}", witness, latent, kept)
        t0 = time.time(); fsp = fq.fast_spectra(sc, c, G, W, fq.fast_signals(sc, G, W)); cw = fq.c_witness(sc, run, G, W); fast_s = time.time() - t0
        Ym = sc.maps["y"]; ymin = np.full(N, np.inf)
        for i0 in range(0, Ym.shape[1], 400_000):
            ymin = np.minimum(ymin, np.asarray(Ym[:, i0:i0 + 400_000], float).min(1))
        deliv_min = ymin + np.broadcast_to(np.asarray(m, float), (N,))
        ty = ro.times(Ym.shape[1], c["dt"]); deliv_min_win = np.full((len(c["windows"]), N), np.inf)
        for w_, (lo, hi) in enumerate(c["windows"]):
            ix = np.flatnonzero(ro.mask(ty, lo, hi))
            for i0 in range(int(ix[0]), int(ix[-1]) + 1, 400_000):
                deliv_min_win[w_] = np.minimum(deliv_min_win[w_], np.asarray(Ym[:, i0:min(i0 + 400_000, int(ix[-1]) + 1)], float).min(1))
        deliv_min_win += np.broadcast_to(np.asarray(m, float), (N,))[None, :]
        sc.release(["y"]); rss_phase["fast_spectra"] = rs.rss_bytes(); log(f"fast spectra done {fast_s:.0f} s")
        t0 = time.time(); res = qm.analyze_noisyf(S, c, sc, run, p, G, m, sc.maps["x"])
        mu_common = None
        cf = qm.counterfactual_noisyf(S, c, sc, p, G, m, res["coef"].shape[4], sc.maps["x"], mu_common=mu_common)
        sp = qm.slow_spectra_noisyf(S, c, sc, p, G, m, sc.maps["x"]); analysis_s = time.time() - t0; rss_phase["analysis"] = rs.rss_bytes(); log(f"analysis done {analysis_s:.0f} s")
        srcs = sc.sources(); arrays = s3.archive_auto(res, run, srcs); wins_n = len(c["windows"]); nb = arrays["coef"].shape[4]
        t0 = time.time(); Fcomp, clos = qm.component_bold_m(sc, c, p, np.asarray(arrays["bold_mu"], float), np.asarray(arrays["bold_status"]), arrays["coef"]); comp_s = time.time() - t0
        log(f"component BOLD done {comp_s:.0f} s, closure pass {clos['pass']}")
        expected = s3.expected_schema_auto(N, wins_n, nb, int(arrays["crossing_times"].size)); expected["raw_sources"] = {"shape": [len(srcs), 1], "dtype": "float64"}
        qf = np.zeros((N, 4)); Qf = run["Q_final"]; qf[:, :Qf.shape[1]] = Qf; dg = run["diag"]
        extra = dict(fc_final=run["fc_final"], q_final=qf, nnegdeliv=run["nnegdeliv"].astype(float), nnegdeliv_total=run["nnegtot"].astype(float), nneg_onset=run["nneg_onset"].astype(float), c_last=run["c_last"],
                     onset_t=np.array(dg["t_end"]), onset_env_mean=np.array(dg["env_mean"]), onset_rate_mean=np.array(dg["rate_mean"]), onset_a=np.array(dg["a_end"]), onset_neg=np.array(dg["neg"], float),
                     cf_coef=cf["cf_coef"], cf_power=cf["cf_power"], cf_flag=cf["cf_flag"], cf_mu=cf["cf_mu"], cf_status=cf["cf_status"], drive_cf_power=cf["drive_cf_power"],
                     cn_coef=cf["cn_coef"], cn_power=cf["cn_power"], cn_flag=cf["cn_flag"], cn_mu=cf["cn_mu"], cn_status=cf["cn_status"],
                     bandpow=sp["bandpow"], xpow=sp["xpow"], env_bandpow=sp["env_bandpow"], env_coef=sp["env_coef"], env_power=sp["env_power"], env_mean=sp["env_mean"],
                     sender_delivered_min=deliv_min, fast_bandpow=fsp["bandpow"], fast_fullpow=fsp["fullpow"], fast_segvar=fsp["segvar"], fast_nseg=fsp["nseg"].astype(float), y_quant_max=sc.qmax.copy(),
                     c_samples_idx=run["c_samples_idx"].astype(float), c_samples=run["c_samples"], dmin_onset=run["dmin_onset"], sender_delivered_min_window=deliv_min_win,
                     fx_final=run["fx_final"], bold_component_coef=Fcomp)
        extra.update({k: (v.astype(float) if v.dtype == bool else v) for k, v in inp.items() if isinstance(v, np.ndarray)})                 # INSERTION: input spectra and witness arrays
        overlap = set(extra).intersection(arrays)
        if overlap:
            raise RuntimeError(f"extra diagnostics overwrite existing archive fields: {sorted(overlap)}")
        for kk, vv in extra.items():
            arrays[kk] = vv; expected[kk] = {"shape": list(vv.shape), "dtype": str(vv.dtype)}
        ident = dict(case=cid, release=c["release"], block=c.get("block", f"fit_{BLOCK}"), x0_sha=c["x0_sha"], chart_sha=c.get("chart_sha"), setting=None, variant=c.get("variant"), W_sha=c.get("W_sha"))
        neg = dict(total=int(run["nnegtot"].sum()), onset_phase=int(run["nneg_onset"].sum()), retained=int(run["nneg_retained"].sum()), per_window=run["nnegdeliv"].sum(1).tolist())
        meta = dict(case=c, pins=p0, threads=threads, raw_sources=srcs, scratch_provenance=sc.provenance, carrier_reasons=res["carrier_reason_text"], bold_reasons=res["bold_reason"], mu_eff=res["mu_eff"],
                    common_normalization_source=None, negative_delivered_rate_samples=neg, c_witness=cw,
                    sender_delivered_min="(node,): minimum of the delivered sender rate m + y over the retained interval; delivered_min retains the standard (window plus normalization, node) minimum total input p + C",
                    fast_spectra=dict(signals=fsp["signals"], bands_hz=[list(b) for b in fq.FAST_BANDS], nperseg=fsp["nperseg"], noverlap=fsp["noverlap"], f_res_hz=fsp["f_res_hz"],
                                      desc="fast_bandpow (window, signal, band, node) and fast_fullpow (window, signal, node): mean one-sided Welch density integrated over the band or the full range, variance units; fast_segvar: mean variance of the constant-detrended 4-s segments; 0.25-Hz resolution, not an estimator of 0.01-0.1-Hz power (use bandpow)"),
                    spectra=dict(bandpow="(window, signal, band, node): long-window Hann-periodogram power; signals rate r_f, local 270 r_f + p, incoming C_f, drive X at 0.5 ms; bands [0, 0.01), [0.01, 0.1), [0.1, 1), [1, 5) Hz",
                                 xpow="(window, pair, band, node): complex band integrals of conj(Y_a) Y_b; pairs " + str([(q2.SPEC_SIGNALS[a_], q2.SPEC_SIGNALS[b_]) for a_, b_ in q2.SPEC_PAIRS]),
                                 envelope="as in r1_q2onset"),
                    onset_diagnostics="as in r1_q2onset", component_bold_closure=clos,
                    bold_component_coef="(component, window, node, bin): production primary-band coefficients of the native-cadence linear BOLD of the local input (270 r_f + p)/mu - 1, the incoming input C_f/mu and the filtered direct noise xi_f/mu under the archived total normalization mu; they sum to coef[2, w, 0] when closure passes",
                    envelope="env_* fields come from the modal projection of the PING- chart; no valid envelope projection is declared for this branch, so they are not reported",
                    observation="X = 270 r_f + p + C_f + xi_f; C_f the 5-Hz filtered delivered incoming signal, xi_f the 5-Hz filtered direct noise; the external noise w entering the port and xi is the filtered sequence of noise_filter",
                    c_samples="kernel float64 C at the last step of every retained 10-s segment (c_samples_idx: retained sample index)", time_convention=c["onset"]["time_convention"],
                    noise_filter=dict(nf, delivered_gain2_at_hz={f"{f:g}": float(abs(h) ** 2) for f, h in zip(REF_F, response(sos, REF_F))}, expected_band_fraction=dict(bands_hz=[list(b) for b in INPUT_BANDS], filtered=band_fractions(sos).tolist(), white=[(hi - lo) / (FS / 2.0) for lo, hi in INPUT_BANDS])),
                    input_spectra=dict(cadence_s=c["dt"], white_var=inp["input_white_var"], windows_abs=[list(w) for w in c["onset"]["windows_abs"]], onset_abs=[list(o) for o in ONSET_ABS], onset_abs_used=inp["_onset_used"], bands_hz=[list(b) for b in INPUT_BANDS], warmup_s=WARMUP_S, ref_var_abs=list(REF_VAR_ABS), ref_var_abs_used=inp["_ref_used"],
                                       desc="input_iso_coef (window, node, bin): Hann coefficients of the delivered input sigma dW/dt at native cadence over the production windows at the production primary-band bins (r1_observe.band at dt), input_iso_power/_scale its band power and scale; input_bandpow (window, band, node) and input_onset_bandpow (interval, band, node): Hann-periodogram band powers; input_var, input_onset_var, input_mean; input_var_1s (node, second): 1-s variances from t = 0 (filter warm-up); input_var_ref over ref_var_abs; input_witness_maxabs/_equal per node"),
                    input_witness=witness, latent=latent, worker="r1_noise_spectrum.record_filtered: r1_q2noisyf.record_noisyf with the declared insertions; frozen modules unmodified")
        emeta = dict(case=c, pins=p0); st = dict(alloc=0); base, rec = s3.save_record(out_dir, cid, arrays, expected, ident, meta, emeta, srcs, st)
        scratch_bytes = sc.bytes(); rss_phase["export"] = rs.rss_bytes()
        retention = qm.retire_or_keep(clos, base, ident, expected, emeta, sc)
        out = dict(status="ok", id=cid, arm=arm, noise_filter_kind=nf["kind"], retention=retention, run_s=run_s, input_s=input_s, fast_s=fast_s, component_bold_s=comp_s, component_bold_closure=clos, onset_delivered_min=float(run["dmin_onset"].min()),
                   window_delivered_min=deliv_min_win.min(1).tolist(), analysis_s=analysis_s, wall_s=time.time() - t_all, archive_bytes=st["alloc"], scratch_bytes=scratch_bytes, peak_rss_bytes=rs.rss_bytes(),
                   rss_after_phase_bytes=rss_phase, scratch_provenance=sc.provenance, n_steps=run["n_steps"], npz_sha256=rec["npz_sha256"], c_witness=cw, input_witness=witness, latent=latent,
                   input_iso_power_median=np.median(inp["input_iso_power"], axis=1).tolist(), input_var_median=np.median(inp["input_var"], axis=1).tolist(), input_white_var=inp["input_white_var"],
                   bold_unassessed_nodes=int(np.sum(arrays["bold_status"] == 2)), physical_ok_nodes=int(np.sum(arrays["physical_ok"])), carrier_assessed=int(np.sum(arrays["carrier_status"] == 0)),
                   negative_delivered_rate_samples=neg, delivered_min=dict(min=float(deliv_min.min()), median=float(np.median(deliv_min)), n_negative_nodes=int(np.sum(deliv_min < 0))),
                   common_normalization=False, threads=threads)
    except WitnessFailure as e:
        out = dict(status="failed", id=cid, error=repr(e), reason="acceptance witness failed; raised before archive and retirement", input_witness=e.witness, latent=e.latent, retention=dict(retired=False, reason="not reached: witness failure raised before archive and retirement"),
                   traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(), scratch_kept=e.kept)
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(),
                   scratch_kept=[pth for pth in getattr(sc, "paths", {}).values() if os.path.exists(pth)] if sc is not None else [])
    with open(res_path, "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    print(json.dumps({k: v for k, v in out.items() if k != "traceback"}, default=str))
    return out


# ------------------------------------------------------------------ baseline and cases -------------------------------------------------------
def baseline(seed):
    """The accepted native record of the seed (ensemble block, release 496fdb6): case, result, sidecar, ledger row; archive hash verified."""
    cid = f"s3b_q2enative_a1_b0.5_ell0.6_c100_seed{seed}_dt0.25ms"; cp = os.path.join(BASE_DIR, "cases", cid + ".json"); arc = os.path.join(BASE_DIR, "records", cid + ".npz")
    case = json.load(open(cp)); res = json.load(open(os.path.join(BASE_DIR, "results", cid + ".json"))); side = json.load(open(arc[:-4] + ".json"))
    led = json.load(open(os.path.join(BASE_DIR, "ledger.json")))["rows"]; row = [r for r in led if r.get("kind") == "job_done" and r.get("job") == cid and r.get("release") == BASE_RELEASE]
    h = rc.sha(arc)
    if not row or not (h == res["npz_sha256"] == side["npz_sha256"] == row[-1]["npz_sha256"]) or case.get("release") != BASE_RELEASE or side["identity"]["case"] != cid:
        raise RuntimeError(f"accepted baseline record of seed {seed} is not consistent (ledger, result, sidecar, archive)")
    return dict(case=case, case_sha256=rc.sha(cp), case_path=os.path.relpath(cp, rc.ROOT), result=res, sidecar=side, archive=os.path.relpath(arc, rc.ROOT), npz_sha256=h, ledger_row=row[-1])


def filter_spec(kind):
    sos = design(kind); H = response(sos, REF_F)
    return dict(kind=kind, family="Butterworth", order=ORDER, cutoff_hz=FC_HZ, fs_hz=FS, design="scipy.signal.butter(order, cutoff_hz, 'highpass' | 'lowpass', fs=1/dt, output='sos'): bilinear transform; kind none: exact bypass (no filter object)",
                sos=(None if sos is None else sos.tolist()), n_sections=(0 if sos is None else int(sos.shape[0])), initial_state="zero (quiescent filter at absolute t = 0; no ramp)", feedthrough_b0=(1.0 if sos is None else float(np.prod(sos[:, 0]))),
                applied_to="the unit latent normal sequence z_k of PCG64(seed) (dW_k = sqrt(dt) z_k), in time order, state carried across chunks and segments; the latent draws are unchanged",
                delivered="w_k = sigma dW_k/dt, piecewise constant per step, at all four RK4 stages of the input port and through the 5-Hz anti-alias filter into the direct observation xi_f, as in the native kernel; incoming transmission native; no rescaling",
                gain2_at_hz={f"{f:g}": float(abs(h) ** 2) for f, h in zip(REF_F, H)}, analytic_gain2_at_hz={f"{f:g}": float(g) for f, g in zip(REF_F, analytic_gain2(kind, REF_F))},
                retained_input="unit filtered sequence y_k at native cadence in the scratch file w (N x n_total) for the input spectra and the observation witness; retired with the scratch")


def spectrum_cases(sched=None, seeds=SEEDS, arms=ARMS, S=None):
    """The accepted native case of each seed (rebuilt through the frozen block-M builder as in the ensemble block), cloned per filter arm;
    only the declared keys change. sched None: production schedule; FIX_SCHED: the compressed fixture."""
    base, S = ne.ping_cases(sched, seeds=seeds, S=S); out = []
    for c0 in base:
        sd = c0["seed"]; b = baseline(sd)
        for arm in arms:
            c = copy.deepcopy(c0); c["id"] = c0["id"].replace("q2enative", f"{PREFIX}{arm}")
            c.update(model="ping", variant=f"{PREFIX}{arm}", id_prefix=PREFIX, block=f"fit_{BLOCK}", spec=SPEC, spec_notes=[SPEC_NOTE], release=None,
                     task="external-noise spectrum test at the current PING- point: the accepted native record's latent noise path passed through a 1-Hz fourth-order Butterworth " + ("high-pass (ISO-depleted input)" if arm == "hpnoise" else "low-pass (ISO-retaining input)" if arm == "lpnoise" else "exact bypass (fixture witness)"),
                     frozen_from=dict(model="ping", case=b["case"]["id"], case_sha256=b["case_sha256"], archive=b["archive"], npz_sha256=b["npz_sha256"], release=BASE_RELEASE, block="fit_noiseens", acceptance=BASE_ACCEPT),
                     independent_factor="external-noise spectrum only: the latent PCG64(seed) unit-normal sequence of the accepted native record is drawn unchanged from absolute t = 0 and passed through the declared causal digital filter before the kernel; equilibrium x0, parameters, coupling, onset, windows and normalization interval are the accepted native case",
                     noise_filter=filter_spec(arm), observation=c0["observation"] + "; the external noise w entering the port and xi is the filtered sequence of noise_filter")
            out.append(c)
    return out, S


def all_cases(sched=None):
    return spectrum_cases(sched)[0]


# ------------------------------------------------------------------ provenance ----------------------------------------------------------------
def _pins():
    p = s3b.pins()
    for nm in KERNELS + ("r1_noise_ens.py", "r1_noise_ens_report.py", "r1_noise_spectrum.py", "r1_noise_spectrum_report.py"):
        p[f"manuscript/code/ping/{nm}"] = rc.sha(os.path.join(HERE, nm))
    for sd in SEEDS:
        cid = f"s3b_q2enative_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms"
        for sub, ext in (("cases", ".json"), ("records", ".npz"), ("results", ".json")):
            pth = os.path.join(BASE_DIR, sub, cid + ext); p[os.path.relpath(pth, rc.ROOT)] = rc.sha(pth)
    for pth in (os.path.join(BASE_DIR, "ledger.json"), ATLAS, ATLAS[:-4] + ".json", SETTING, os.path.join(rc.ROOT, SPEC_NOTE), os.path.join(rc.ROOT, BASE_ACCEPT)):
        p[os.path.relpath(pth, rc.ROOT)] = rc.sha(pth)
    return p


def pin_problems(expected, current=None):
    current = _pins() if current is None else current
    return [f"pin changed: {k}" for k in expected if current.get(k) != expected[k]] + [f"unpinned source: {k}" for k in current if k not in expected]


def launch_problems(man, cases, queue_path, pins_now=None):
    bad = pin_problems(man["pins"], pins_now)
    if man["driver_sha256"] != rc.sha(os.path.abspath(__file__)):
        bad.append("driver differs from the manifest")
    if man["queue_sha256"] != rc.sha(queue_path):
        bad.append("queue file differs from the manifest")
    if cases != json.loads(json.dumps(all_cases(), default=str)):
        bad.append("queue differs from the rebuilt cases")
    for nm in ("checks", "fixture"):
        pth = os.path.join(OUT, nm + ".json")
        if not os.path.exists(pth):
            bad.append(f"{nm}.json missing"); continue
        d = json.load(open(pth))
        if not d.get("pass_all"):
            bad.append(f"{nm} did not pass")
        if d.get("pins") != man["pins"]:
            bad.append(f"{nm} ran on sources that differ from the manifest pins")
    return bad


def verify_record(c, res, out_dir, code, breach):
    """Acceptance of one record: worker status and ceilings, hashes equal across worker result and sidecar, archive identity and the archived
    case equal the submitted case (including the external-noise filter), native transmission arm, closure, retention, observation witness
    and latent identity."""
    arc = os.path.join(out_dir, "records", c["id"] + ".npz"); pr = []
    if res.get("status") != "ok":
        pr.append(f"worker status {res.get('status')}: {res.get('error')}")
    if breach or code != 0:
        pr.append(f"breach {breach} / exit {code}")
    if res.get("id") != c["id"]:
        pr.append("result id differs from the submitted case")
    if not os.path.exists(arc):
        pr.append("archive missing")
    if pr:
        return False, os.path.relpath(arc, rc.ROOT), pr
    side = json.load(open(arc[:-4] + ".json")); h = rc.sha(arc)
    if not (h == res.get("npz_sha256") == side.get("npz_sha256")):
        pr.append("archive hash differs between file, worker result and sidecar")
    exp = dict(case=c["id"], release=c["release"], block=f"fit_{BLOCK}", x0_sha=c["x0_sha"], chart_sha=None, setting=None, variant=c["variant"], W_sha=c["W_sha"])
    ident = side.get("identity", {}); pr += [f"identity {k}: archived {ident.get(k)!r}, submitted {v!r}" for k, v in exp.items() if ident.get(k) != v]
    mc = side.get("meta", {}).get("case"); sub = json.loads(json.dumps(c, default=str))
    if mc != sub:
        pr.append("archived case differs from the submitted case in " + str(sorted(k for k in set(mc or {}) | set(sub) if (mc or {}).get(k) != sub.get(k))))
    kind = c["noise_filter"]["kind"]
    if not (mc and mc.get("seed") == c["seed"] == mc.get("noise", {}).get("seed") and mc.get("filter", {}).get("arm") == "native" and mc.get("variant") == f"{PREFIX}{kind}" and mc.get("noise_filter") == sub["noise_filter"]):
        pr.append("PING model, seed, transmission arm or external-noise filter differs")
    if kind not in ARMS and out_dir == OUT:
        pr.append(f"filter kind {kind} is not a production arm")
    if not res.get("component_bold_closure", {}).get("pass"):
        pr.append("component BOLD closure failed")
    if not res.get("retention", {}).get("retired"):
        pr.append("scratch not retired")
    if not res.get("input_witness", {}).get("pass_"):
        pr.append("observation witness failed")
    lat = res.get("latent", {})
    if not (lat.get("pass_") and lat.get("first_chunk_sha256") == latent_first_sha(c["seed"], int(lat.get("first_chunk_steps") or 0))):
        pr.append("latent noise identity failed")
    return not pr, os.path.relpath(arc, rc.ROOT), pr


def requirements():
    """From the accepted native record of seed 4201 (measured) plus the input scratch of this block (sized exactly)."""
    r = baseline(SEEDS[0])["result"]; N = 82; n = rc.steps(qm.T_TOTAL, DT); w_gb = N * n * 8 / 1e9
    ping = dict(native_scratch_gb=r["scratch_bytes"] / 1e9, input_scratch_gb=w_gb, scratch_gb=r["scratch_bytes"] / 1e9 + w_gb, transient_gb=r["scratch_bytes"] / 1e9 + w_gb, archive_gb=r["archive_bytes"] / 1e9,
                native_rss_gb=r["peak_rss_bytes"] / 1e9, native_rss_after_integration_gb=r["rss_after_phase_bytes"]["integration"] / 1e9, rss_estimate_gb=max(r["peak_rss_bytes"] / 1e9, r["rss_after_phase_bytes"]["integration"] / 1e9 + w_gb + 0.5),
                native_wall_s=r["wall_s"], est_s=EST_S, rss_ceiling_gb=RSS_CEILING_GB)
    ping["free_gb_required"] = max(MIN_FREE_GB, ping["transient_gb"] + MARGIN_GB)
    return dict(ping=ping, block_est_s=4 * EST_S, block_ceiling_s=HOURS_CEILING * 3600.0, rss_ceiling_gb=RSS_CEILING_GB,
                note="the input scratch is read node by node and released before the frozen analysis, so the analysis peak is the native one; the estimate is not a measured guarantee")


def identifiers_unused():
    """The new case ids, variants, block name and prefix appear in no run-registry row, record, case, result or scratch file name."""
    cases = all_cases(); toks = [c["id"] for c in cases] + [f"{PREFIX}{a}" for a in ARMS] + [f"fit_{BLOCK}", f"{PREFIX}none"]; hits = []
    for csvp in glob.glob(os.path.join(rc.NOTES, "2026-10-19_klaus_registry", "*.csv")):
        for row in csv.DictReader(open(csvp)):
            hits += [f"{os.path.basename(csvp)}: {k}={v}" for k, v in row.items() if v and any(t in v for t in toks)]
    own = tuple(os.path.abspath(p) for p in (OUT, FIX_DIR, FIX_SCRATCH, SCRATCH))
    for root in (rc.NOTES, rc.SCRATCH):
        for dp, dn, fn in os.walk(root):
            if os.path.abspath(dp).startswith(own):
                continue
            hits += [os.path.relpath(os.path.join(dp, f), rc.ROOT) for f in fn if any(t in f for t in toks)]
    return dict(tokens=toks, hits=hits, excluded_own=[os.path.relpath(p, rc.ROOT) for p in own], pass_=not hits)


# ------------------------------------------------------------------ checks -----------------------------------------------------------------------
def filter_checks():
    """Executable filter response against the discrete transfer, limits, complement, feedthrough, warm-up, chunk continuity and zero state."""
    out = {}; N = 4; fgrid = np.geomspace(1e-3, FS / 2.0 * 0.999, 400)
    for kind in ARMS:
        sos = design(kind); H = response(sos, REF_F); g2 = np.abs(H) ** 2; an = analytic_gain2(kind, REF_F)
        d = dict(n_sections=int(sos.shape[0]), gain2_at_hz={f"{f:g}": float(g) for f, g in zip(REF_F, g2)}, analytic_gain2_at_hz={f"{f:g}": float(a) for f, a in zip(REF_F, an)},
                 rel_dev_from_analytic={f"{f:g}": float(abs(g - a) / a) for f, g, a in zip(REF_F, g2, an)}, feedthrough_b0=float(np.prod(sos[:, 0])))
        d["dc_gain2"] = float(np.abs(response(sos, 0.0)[0]) ** 2); d["nyquist_gain2"] = float(np.abs(sosfreqz(sos, worN=[np.pi])[1][0]) ** 2)
        # impulse response through the production chunking (4000-sample chunks, state carried): decay times and DFT against the discrete transfer
        T_imp = 60.0; n_imp = rc.steps(T_imp, DT); x = np.zeros((n_imp, N)); x[0, 0] = 1.0; st = FilteredStream(_FixedDraws(x), sos, N); hs = np.vstack([st.standard_normal((4000, N)) for _ in range(n_imp // 4000)])[:, 0]
        hmax = float(np.max(np.abs(hs))); dec = {}
        for thr in (1e-6, 1e-9, 1e-12):
            idx = np.flatnonzero(np.abs(hs) > thr * hmax); dec[f"{thr:g}"] = float((idx[-1] + 1) * DT) if idx.size else 0.0
        d["impulse"] = dict(first_sample=float(hs[0]), first_sample_equals_b0=bool(abs(hs[0] - d["feedthrough_b0"]) <= 1e-15), decay_s_below=dec, duration_s=T_imp)
        Hdft = np.array([np.sum(hs * np.exp(-2j * np.pi * f * DT * np.arange(n_imp))) for f in REF_F]); d["impulse_dft_vs_transfer_rel"] = {f"{f:g}": float(abs(a - b) / max(abs(b), 1e-300)) for f, a, b in zip(REF_F, Hdft, H)}
        d["impulse_dft_vs_transfer_abs"] = {f"{f:g}": float(abs(a - b)) for f, a, b in zip(REF_F, Hdft, H)}
        # executable sinusoid response (chunked, state carried) fitted on the stationary part
        sine = {}
        for f in REF_F:
            T_s = float(max(30, int(np.ceil(3.0 / f)))) if f < 1.0 else 30.0; n_s = (rc.steps(T_s, DT) // 4000) * 4000; tt = np.arange(n_s) * DT; xs = np.zeros((n_s, N)); xs[:, 0] = np.cos(2 * np.pi * f * tt)
            st = FilteredStream(_FixedDraws(xs), sos, N); ys = np.vstack([st.standard_normal((4000, N)) for _ in range(n_s // 4000)])[:, 0]
            k0 = n_s // 2 if f >= 0.1 else int(n_s - (int(round(1.0 / f / DT)) // 4000) * 4000); seg = slice(k0, n_s); A = np.stack([np.cos(2 * np.pi * f * tt[seg]), -np.sin(2 * np.pi * f * tt[seg])], 1)
            cf, *_ = np.linalg.lstsq(A, ys[seg], rcond=None); Hm = cf[0] + 1j * cf[1]; Hx = response(sos, f)[0]
            sine[f"{f:g}"] = dict(measured_gain2=float(abs(Hm) ** 2), transfer_gain2=float(abs(Hx) ** 2), rel_amp_err=float(abs(abs(Hm) - abs(Hx)) / abs(Hx)), abs_amp_err=float(abs(abs(Hm) - abs(Hx))), phase_err_rad=float(abs(np.angle(Hm / Hx))), duration_s=T_s)
        d["sinusoid"] = sine
        d["complement"] = None; d["band_fraction"] = dict(bands_hz=[list(b) for b in INPUT_BANDS], filtered=band_fractions(sos).tolist(), white=[(hi - lo) / (FS / 2.0) for lo, hi in INPUT_BANDS])
        d["criteria"] = dict(impulse_dft="relative error below 1e-6, or absolute below 1e-9 where the response itself is tiny", sinusoid="amplitude relative error below 1e-6 or absolute below 1e-9; phase error below 1e-6 rad where |H| exceeds 1e-6",
                             analytic="digital |H|^2 within 1e-3 of the analog prototype for f <= 10 Hz (bilinear warping grows toward the Nyquist frequency and is reported, not failed)", limits="HP: zero DC gain, unit Nyquist gain; LP: unit DC gain, zero Nyquist gain")
        d["pass_"] = bool(all(d["impulse_dft_vs_transfer_rel"][f] < 1e-6 or d["impulse_dft_vs_transfer_abs"][f] < 1e-9 for f in d["impulse_dft_vs_transfer_rel"])
                          and all((s_["rel_amp_err"] < 1e-6 or s_["abs_amp_err"] < 1e-9) and (s_["phase_err_rad"] < 1e-6 or s_["transfer_gain2"] < 1e-12) for s_ in sine.values()) and d["impulse"]["first_sample_equals_b0"]
                          and all(v < 1e-3 for f, v in d["rel_dev_from_analytic"].items() if float(f) <= 10.0) and (d["dc_gain2"] < 1e-28 if kind == "hpnoise" else abs(d["dc_gain2"] - 1.0) < 1e-10)
                          and (d["nyquist_gain2"] < 1e-20 if kind == "lpnoise" else abs(d["nyquist_gain2"] - 1.0) < 1e-12))
        out[kind] = d
    g_hp = np.abs(response(design("hpnoise"), fgrid)) ** 2; g_lp = np.abs(response(design("lpnoise"), fgrid)) ** 2
    out["complement"] = dict(max_abs_dev_from_one=float(np.max(np.abs(g_hp + g_lp - 1.0))), grid_hz=[float(fgrid[0]), float(fgrid[-1]), int(fgrid.size)], statement="|HP|^2 + |LP|^2 = 1 holds for the magnitude response only; the two outputs are not an additive signal complement", pass_=bool(np.max(np.abs(g_hp + g_lp - 1.0)) < 1e-8))
    z = rc.noise_stream(SEEDS[0], 82).standard_normal((40000, 82)); cont = {}
    for kind in ARMS:
        sos = design(kind); y1 = sosfilt(sos, z, axis=0, zi=np.zeros((sos.shape[0], 2, 82)))[0]; st = FilteredStream(_FixedDraws(z), sos, 82); y2 = np.vstack([st.standard_normal((4000, 82)) for _ in range(10)])
        cont[kind] = dict(chunked_equals_whole_bitwise=bool(np.array_equal(y1, y2)), zero_state_first_sample_equals_b0_z0=bool(np.allclose(y2[0], np.prod(sos[:, 0]) * z[0], rtol=0, atol=1e-15)))
    out["chunk_continuity"] = dict(cont, pass_=all(v["chunked_equals_whole_bitwise"] and v["zero_state_first_sample_equals_b0_z0"] for v in cont.values()))
    out["pass_"] = bool(all(out[k]["pass_"] for k in ARMS) and out["complement"]["pass_"] and out["chunk_continuity"]["pass_"])
    return out


class _Spy:
    """Records the raw draws a wrapper requests from the frozen generator."""
    def __init__(self, g):
        self.g = g; self.got = []

    def standard_normal(self, size):
        z = self.g.standard_normal(size); self.got.append(z); return z


class _FixedDraws:
    """Stands in for the generator in checks: hands out the rows of a fixed array in order."""
    def __init__(self, arr):
        self.arr = np.asarray(arr, float); self.k = 0

    def standard_normal(self, size):
        n = size[0]; out = self.arr[self.k:self.k + n]; self.k += n
        if out.shape[0] != n:
            raise ValueError("fixed draws exhausted")
        return out.copy()


def latent_checks():
    """The latent stream is unchanged: chunk-invariant draws (bitwise), the bypass wrapper returns the raw draws (bitwise), the filtered
    wrapper's underlying draws equal the frozen stream, and the per-seed first-chunk hashes are distinct across seeds."""
    N = 82; out = {}
    for sd in SEEDS:
        g1 = rc.noise_stream(sd, N).standard_normal((40000, N)); g2 = rc.noise_stream(sd, N); parts = [g2.standard_normal((4000, N)) for _ in range(10)]
        st = FilteredStream(rc.noise_stream(sd, N), None, N); y = np.vstack([st.standard_normal((4000, N)) for _ in range(10)])
        spy = _Spy(rc.noise_stream(sd, N)); sth = FilteredStream(spy, design("hpnoise"), N)
        for _ in range(10):
            sth.standard_normal((4000, N))
        out[str(sd)] = dict(chunk_invariant_bitwise=bool(np.array_equal(g1, np.vstack(parts))), bypass_returns_raw_bitwise=bool(np.array_equal(y, g1)), filtered_wrapper_draws_equal_frozen_bitwise=bool(np.array_equal(np.vstack(spy.got), g1)),
                            first_chunk_sha256=st.first_sha, first_chunk_steps=st.first_n, expected=latent_first_sha(sd, 4000, N))
        out[str(sd)]["pass_"] = bool(all(out[str(sd)][k] for k in ("chunk_invariant_bitwise", "bypass_returns_raw_bitwise", "filtered_wrapper_draws_equal_frozen_bitwise")) and st.first_sha == out[str(sd)]["expected"] == sth.first_sha)
    out["seeds_distinct"] = bool(out[str(SEEDS[0])]["first_chunk_sha256"] != out[str(SEEDS[1])]["first_chunk_sha256"])
    out["pass_"] = bool(all(out[str(sd)]["pass_"] for sd in SEEDS) and out["seeds_distinct"])
    return out


def kernel_witnesses(S, c, T=2.0):
    """Short runs of the frozen kernel at the production setting (no onset ramp active, native transmission): (a) frozen generator against the
    bypass wrapper (bitwise state, rate, raw and xi); (b) the high-pass wrapper against the kernel fed the stored filtered sequence as fixed
    increments (field and observation receive the stored input: bitwise); (c) the zero wrapper against the noiseless kernel (bitwise); (d) the
    archived-observation replay equals the kernel's xi (bitwise) for both arms."""
    N = S["net"]["N"]; st_ = qim.setting(S, c); x0 = st_["x"].reshape(N, 10); p = np.asarray(st_["p"], float); m = st_["m"]; modal = st_["modal"]; G = c["G"]; sig = c["noise"]["sigma_input"]; dt = c["dt"]
    csr = S["net"]["csr"]; on = c["onset"]; bo = fq.baseline_offset(c, m, N); Q0 = fq.q_init_fast(np.array(x0, float), m, "native")
    def run(gen, dW_fixed=None):
        return qm.run_native_noisyf(np.array(x0, float), Q0, p, G, m, dt, T, csr, "native", modal, 0.0, on["shadow_end"], on["ramp_end"], sig, gen, windows=(), chunk=rc.steps(1.0, dt), bo=bo, dW_fixed=dW_fixed)
    def same(a, b):
        return bool(np.array_equal(a["final"], b["final"]) and np.array_equal(a["mem"]["r"], b["mem"]["r"]) and np.array_equal(a["mem"]["raw"], b["mem"]["raw"]) and np.array_equal(a["mem"]["x"], b["mem"]["x"]) and np.array_equal(a["mem"]["c"], b["mem"]["c"]))
    out = {}; seed = c["seed"]
    A = run(rc.noise_stream(seed, N)); B = run(FilteredStream(rc.noise_stream(seed, N), None, N)); out["bypass_equals_frozen_bitwise"] = same(A, B)
    Z = run(FilteredStream(rc.noise_stream(seed, N), None, N, zero=True)); D = run(None); out["zero_filter_equals_noiseless_bitwise"] = same(Z, D)
    out["noise_changes_state"] = bool(not np.array_equal(A["final"], D["final"]))
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt); er = rc.steps(rc.STORE_R, dt); n = rc.steps(T, dt)
    for kind in ARMS:
        store = {}
        def sink(start, block, _s=store):
            _s.setdefault("rows", []).append((start, block.copy()))
        F = run(FilteredStream(rc.noise_stream(seed, N), design(kind), N, sink=sink)); y = np.vstack([b for _, b in sorted(store["rows"], key=lambda t: t[0])])
        E = run(None, dW_fixed=np.ascontiguousarray(y * np.sqrt(dt))); xw = np.empty(n // er); rep = []
        for i in range(N):
            j = _aa_replay(coef, np.ascontiguousarray(y[:, i] * np.sqrt(dt)), float(sig), float(dt), er, 0, xw); rep.append(bool(j == xw.size and np.array_equal(xw, F["mem"]["x"][i])))
        out[kind] = dict(stored_sequence_as_fixed_increments_equals_wrapper_bitwise=same(F, E), observation_replay_equals_kernel_xi_bitwise=bool(all(rep)), differs_from_native=bool(not np.array_equal(F["final"], A["final"])), steps=int(y.shape[0]))
    out["pass_"] = bool(out["bypass_equals_frozen_bitwise"] and out["zero_filter_equals_noiseless_bitwise"] and out["noise_changes_state"] and all(out[k]["stored_sequence_as_fixed_increments_equals_wrapper_bitwise"] and out[k]["observation_replay_equals_kernel_xi_bitwise"] and out[k]["differs_from_native"] for k in ARMS))
    return out


def linear_reference_check(S, c):
    """The pinned Stage-2 atlas is reproduced from the pinned setting at its five frequencies (transfer matrices TX, Tr and h), the atlas and
    setting hashes equal their records, and the primary-band bins at native cadence equal the production bins."""
    N = S["net"]["N"]; meta = json.load(open(ATLAS[:-4] + ".json")); st_ = qim.setting(S, c)
    S2 = s2.setup(); cnet, _ = s2.make_cnet(S2, c["mu"], c["alpha"], c["beta_over_H"], c["G"]); pd = s2.port_data(cnet, st_["x"])
    out = dict(atlas=os.path.relpath(ATLAS, rc.ROOT), atlas_sha256=rc.sha(ATLAS), atlas_json_npz_sha256=meta.get("npz_sha256"), setting_sha256=rc.sha(SETTING), case_setting_npz_sha256=c["setting_npz_sha256"], atlas_G=meta.get("identity", {}).get("G"), case_G=c["G"], rel={})
    with np.load(ATLAS) as a:
        for f in (0.0, 0.01, 0.03, 0.1, 40.0):
            T = s2.transfers(pd, f); out["rel"][str(f)] = {k: float(np.max(np.abs(T[kk] - a[f"{k}_{f}"])) / np.max(np.abs(a[f"{k}_{f}"]))) for k, kk in (("TX", "TX"), ("Tr", "Tr"), ("h", "h"))}
    n05 = rc.steps(1000.0, rc.STORE_R); n025 = rc.steps(1000.0, DT); f05 = np.fft.rfftfreq(n05, rc.STORE_R); f025 = np.fft.rfftfreq(n025, DT)
    b05 = f05[nc.band_bins(f05, ro.BAND)]; b025 = f025[nc.band_bins(f025, ro.BAND)]
    out["bins"] = dict(n_05ms=int(b05.size), n_025ms=int(b025.size), equal=bool(b05.size == b025.size and np.allclose(b05, b025, rtol=0, atol=1e-12)), f_first=float(b05[0]), f_last=float(b05[-1]))
    out["p_equals_case_input_vector"] = bool(np.allclose(pd["p"], st_["p"], rtol=0, atol=1e-12))
    out["pass_"] = bool(out["atlas_sha256"] == out["atlas_json_npz_sha256"] and out["setting_sha256"] == out["case_setting_npz_sha256"] and out["atlas_G"] == out["case_G"] and all(v < 1e-12 for d in out["rel"].values() for v in d.values()) and out["bins"]["equal"] and out["p_equals_case_input_vector"])
    return out


def checks_main():
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, spec_note=SPEC_NOTE, checks={})
    out["checks"]["identifiers_unused"] = identifiers_unused()
    cur = _pins(); rows = {}
    for sd in SEEDS:
        b = baseline(sd); pins = b["sidecar"]["meta"]["pins"]; diff = sorted(k for k in pins if k in cur and cur[k] != pins[k]); rows[str(sd)] = dict(compared=len([k for k in pins if k in cur]), differ=diff, archive=b["archive"], npz_sha256=b["npz_sha256"], ledger_release=b["ledger_row"]["release"])
    out["checks"]["frozen_kernels_and_baselines"] = dict(rows, acceptance_note=BASE_ACCEPT, pass_=all(not r["differ"] for r in rows.values()))
    cases, S = spectrum_cases(); same = []
    for c in cases:
        b = baseline(c["seed"])["case"]; diff = sorted(k for k in (set(c) | set(b)) - VARY if json.dumps(c.get(k), sort_keys=True, default=str) != json.dumps(b.get(k), sort_keys=True, default=str))
        same.append(dict(id=c["id"], differs_outside_declared_keys=diff, noise_equal=c["noise"] == b["noise"], transmission_native=c["filter"]["arm"] == "native", filter_kind=c["noise_filter"]["kind"]))
    out["checks"]["cases_frozen"] = dict(rows=same, declared_keys=sorted(VARY), pass_=bool(len(cases) == 4 and all(not r["differs_outside_declared_keys"] and r["noise_equal"] and r["transmission_native"] for r in same)))
    out["checks"]["filter"] = filter_checks()
    out["checks"]["latent"] = latent_checks()
    out["checks"]["kernel_witnesses"] = kernel_witnesses(S, cases[0])
    out["checks"]["linear_reference"] = linear_reference_check(S, cases[0])
    out["requirements"] = requirements(); out["free_gb_now"] = s3b.free_gb(); out["pins"] = cur; out["driver_sha256"] = rc.sha(os.path.abspath(__file__))
    out["pass_all"] = bool(all(v.get("pass_", v.get("pass", False)) for v in out["checks"].values()))
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(os.path.join(OUT, "checks.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v.get("pass_", v.get("pass")) for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"]); print("requirements", json.dumps(out["requirements"], indent=1, default=float)); print("free_gb_now", round(out["free_gb_now"], 1))
    return out


def plan_main():
    cases = all_cases(); os.makedirs(OUT, exist_ok=True); qp = os.path.join(OUT, "queue.json")
    if os.path.exists(qp) and json.load(open(qp))["queue"] != json.loads(json.dumps(cases, default=str)):
        raise RuntimeError("existing queue differs from the rebuilt cases")
    json.dump(dict(queue=cases), open(qp, "w"), indent=1, default=str)
    man = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, spec_note=SPEC_NOTE, driver="manuscript/code/ping/r1_noise_spectrum.py", driver_sha256=rc.sha(os.path.abspath(__file__)), pins=_pins(),
               queue_sha256=rc.sha(qp), ids=[c["id"] for c in cases], declared=[dict(id=c["id"], model="ping", seed=c["seed"], arm=c["noise_filter"]["kind"]) for c in cases], block=f"fit_{BLOCK}",
               baselines={str(sd): {k: v for k, v in baseline(sd).items() if k in ("case_path", "case_sha256", "archive", "npz_sha256")} | dict(release=BASE_RELEASE, acceptance=BASE_ACCEPT) for sd in SEEDS},
               filters={a: filter_spec(a) for a in ARMS}, requirements=requirements(),
               runtime_adaptations="none to frozen modules: record_filtered is a copy of r1_q2noisyf.record_noisyf with declared insertions (FilteredStream around the frozen generator, SpectrumScratch input file, input spectra and witness after integration, extra fields and metadata); diff in the block README",
               gates=dict(provenance="current pins, driver and queue equal this manifest, checks and fixture ran on these pins (checked at launch and before each submission)", checks="checks.json pass_all", fixture="fixture.json pass_all",
                          acceptance="archive identity and archived case (including noise_filter) equal the submitted case; hashes agree across worker result, ledger and sidecar; closure, retention, observation witness, latent identity",
                          free_disk=f"above max({MIN_FREE_GB} GB, measured transient + {MARGIN_GB} GB) before each record", rss=f"one worker; monitor ceiling {RSS_CEILING_GB} GB (r1_noise_ens.monitored, model ping)",
                          block=f"{HOURS_CEILING} h from launch; a record is not started when its estimate exceeds the remaining time", duplicate="a release already opened in the ledger is refused", failure="stops submissions, scratch preserved"))
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), indent=1, default=float)
    for c in cases:
        print(c["id"], c["seed"], c["noise_filter"]["kind"])
    print("manifest", os.path.relpath(os.path.join(OUT, "manifest.json"), rc.ROOT), "pins", len(man["pins"])); return man


def _run_record(cp, out_dir, deadline, logf):
    fixture = out_dir != OUT
    if ne.RSS_CEILING_GB["ping"] != RSS_CEILING_GB:
        raise RuntimeError("monitor ceiling differs from the block constant")
    return ne.monitored([sys.executable, os.path.abspath(__file__), "record_fixture" if fixture else "record", cp] + ([out_dir] if fixture else []), deadline, logf, "ping")


def fixture_main():
    """Compressed records outside the project (FIX_SCHED: 300 s total, retained 240 s, windows [100, 200) and [200, 300) s) for seed 4201: the
    bypass (kind none), hpnoise and lpnoise, one process each under the RSS monitor, through the production acceptance. Witnesses: the bypass
    record equals the frozen fixture record of the ensemble block bitwise in every array except the raw-source list and the new input fields;
    the three arms share the latent first-chunk hash; the filtered arms' input band powers follow the filter (ISO band and gamma band against
    the white reference); the scratch root holds nothing afterwards."""
    os.makedirs(os.path.join(FIX_DIR, "cases"), exist_ok=True); rows = []; recs = {}; pins = _pins()
    cases, _ = spectrum_cases(FIX_SCHED, seeds=(SEEDS[0],), arms=("none",) + ARMS)
    for c in cases:
        c["release"] = "fixture"; cp = os.path.join(FIX_DIR, "cases", c["id"] + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str); t0 = time.time(); free0 = s3b.free_gb()
        logf = open(os.path.join(FIX_DIR, c["id"] + ".out"), "w"); code, rss, breach, ceil = _run_record(cp, FIX_DIR, time.time() + 3600.0, logf); logf.close()
        rp = os.path.join(FIX_DIR, "results", c["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"exit {code}")
        ok, arc, pr = verify_record(c, res, FIX_DIR, code, breach); left = ne.scratch_left(c["id"], FIX_SCRATCH); ok = ok and not left; recs[c["noise_filter"]["kind"]] = (os.path.join(rc.ROOT, arc) if ok else None)
        rows.append(dict(id=c["id"], kind=c["noise_filter"]["kind"], seed=c["seed"], ok=ok, problems=pr, exit_code=code, breach=breach, rss_monitor_max_gb=rss, rss_ceiling_gb=ceil, monitor_wall_s=time.time() - t0, free_drop_gb=free0 - s3b.free_gb(),
                         scratch_root=FIX_SCRATCH, scratch_left=left, **{k: res.get(k) for k in ("status", "error", "wall_s", "run_s", "input_s", "peak_rss_bytes", "rss_after_phase_bytes", "component_bold_closure", "retention", "input_witness", "latent", "input_iso_power_median", "input_var_median", "input_white_var", "scratch_bytes")}))
        if not ok:
            rows[-1]["traceback"] = (res.get("traceback") or "")[-3000:]; break
    wit = {}
    frozen = os.path.join(ne.FIX_DIR, "records", f"s3b_q2enative_a1_b0.5_ell0.6_c100_seed{SEEDS[0]}_dt0.25ms.npz")
    if recs.get("none") and os.path.exists(frozen):
        A, B_ = np.load(recs["none"]), np.load(frozen); jb = json.load(open(frozen[:-4] + ".json")); skip = {"raw_sources"}; new = {k for k in A.files if k.startswith("input_")}
        diff = sorted(k for k in B_.files if k not in skip and (k not in A.files or not np.array_equal(A[k], B_[k]))); missing = sorted(k for k in A.files if k not in B_.files and k not in new)
        wit["bypass_vs_frozen_fixture"] = dict(frozen_archive=os.path.relpath(frozen, rc.ROOT), frozen_sha256=jb["npz_sha256"], frozen_block=jb["identity"]["block"], arrays_compared=len([k for k in B_.files if k not in skip]), arrays_differ=diff, arrays_only_in_bypass_not_input=missing, new_input_arrays=sorted(new),
                                               pass_=bool(not diff and not missing))
    if all(recs.get(k) for k in ("none",) + ARMS):
        R = {k: np.load(recs[k]) for k in ("none",) + ARMS}; J = {k: json.load(open(recs[k][:-4] + ".json")) for k in R}; iso = INPUT_BANDS.index((0.01, 0.1)); gam = INPUT_BANDS.index((30.0, 60.0)); white = R["none"]["input_white_var"] if "input_white_var" in R["none"].files else None
        wv = float(J["none"]["meta"]["input_spectra"]["white_var"]); fr = {k: dict(zip([str(b) for b in INPUT_BANDS], J[k]["meta"]["noise_filter"]["expected_band_fraction"]["filtered"])) for k in R}
        meas = {k: dict(iso=float(np.median(R[k]["input_bandpow"][:, iso, :])), gamma=float(np.median(R[k]["input_bandpow"][:, gam, :])), var=float(np.median(R[k]["input_var"]))) for k in R}
        exp = {k: dict(iso=wv * fr[k][str(INPUT_BANDS[iso])], gamma=wv * fr[k][str(INPUT_BANDS[gam])], var=wv * sum(fr[k].values())) for k in R}
        wit["input_bands"] = dict(measured_median=meas, expected_from_filter=exp, ratio_measured_over_expected={k: {q: meas[k][q] / exp[k][q] for q in meas[k]} for k in R},
                                  hp_iso_over_native=meas["hpnoise"]["iso"] / meas["none"]["iso"], lp_gamma_over_native=meas["lpnoise"]["gamma"] / meas["none"]["gamma"], lp_iso_over_native=meas["lpnoise"]["iso"] / meas["none"]["iso"], hp_gamma_over_native=meas["hpnoise"]["gamma"] / meas["none"]["gamma"])
        wit["input_bands"]["note"] = ("the high-pass ISO-band input power in the fixture's 100-s windows sits far above the analytic expectation because the 0.01-Hz-resolution Hann estimator receives leakage from the passed band just above 0.1 Hz; "
                                      "the production windows (1000 s, 1-mHz bins) have a leakage floor smaller by orders of magnitude, which the report estimates per record (leakage_estimate); the criterion here is depletion by four decades")
        wit["input_bands"]["pass_"] = bool(wit["input_bands"]["hp_iso_over_native"] < 1e-4 and wit["input_bands"]["lp_gamma_over_native"] < 1e-9 and 0.9 < wit["input_bands"]["lp_iso_over_native"] < 1.1 and 0.9 < wit["input_bands"]["hp_gamma_over_native"] < 1.1
                                           and all(0.7 < wit["input_bands"]["ratio_measured_over_expected"][k][q] < 1.3 for k in R for q in ("var",)))
        lat = {k: J[k]["meta"]["latent"]["first_chunk_sha256"] for k in R}
        wit["latent_shared"] = dict(first_chunk_sha256=lat, pass_=bool(len(set(lat.values())) == 1 and all(J[k]["meta"]["latent"]["pass_"] for k in R)))
        wit["outputs_differ"] = dict(coef={k: bool(not np.array_equal(R[k]["coef"], R["none"]["coef"])) for k in ARMS}, direct_component={k: bool(not np.array_equal(R[k]["bold_component_coef"][2], R["none"]["bold_component_coef"][2])) for k in ARMS},
                                     initial_state_equal=bool(len({J[k]["meta"]["case"]["x0_sha"] for k in R}) == 1), closure={k: J[k]["meta"]["component_bold_closure"]["pass"] for k in R}, witness={k: J[k]["meta"]["input_witness"]["pass_"] for k in R})
        wit["outputs_differ"]["pass_"] = bool(all(wit["outputs_differ"]["coef"].values()) and all(wit["outputs_differ"]["direct_component"].values()) and wit["outputs_differ"]["initial_state_equal"] and all(wit["outputs_differ"]["closure"].values()) and all(wit["outputs_differ"]["witness"].values()))
        warm = {k: dict(first_second_over_ref=float(np.median(R[k]["input_var_1s"][:, 0] / R[k]["input_var_ref"])), fifth_second_over_ref=float(np.median(R[k]["input_var_1s"][:, 4] / R[k]["input_var_ref"]))) for k in R}
        wit["warmup"] = dict(warm, statement="1-s input variance in the first and fifth second over the reference variance ([100, 400) s in production; the fixture reference interval follows REF_VAR_ABS clipped to its duration)")
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, schedule=FIX_SCHED, fixture_dir=os.path.relpath(FIX_DIR, rc.ROOT), scratch_root=os.path.relpath(FIX_SCRATCH, rc.ROOT), note="compressed implementation fixture outside the project, not a result",
               pins=pins, driver_sha256=rc.sha(os.path.abspath(__file__)), rows=rows, witnesses=wit,
               pass_all=bool(all(r["ok"] for r in rows) and len(rows) == 3 and all(w.get("pass_", True) for w in wit.values()) and all(k in wit for k in ("bypass_vs_frozen_fixture", "input_bands", "latent_shared", "outputs_differ"))))
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(os.path.join(OUT, "fixture.json"), "w"), indent=1, default=float)
    for r in rows:
        print(r["kind"], r["ok"], r["problems"], "rss", round(r["rss_monitor_max_gb"] or 0, 2), "wall", round(r.get("wall_s") or 0), "input_s", round(r.get("input_s") or 0), "closure", (r.get("component_bold_closure") or {}).get("pass"), "witness", (r.get("input_witness") or {}).get("pass_"), "scratch left", r["scratch_left"])
    print("witnesses", json.dumps(wit, indent=1, default=str)); print("pass_all", out["pass_all"]); return out


def witness_main():
    """Refusal witnesses on saved data: launch gates (changed pin, driver, queue), record identity (wrong release, id, seed, initial state,
    windows, filter kind or coefficients on the saved fixture records), duplicate launch, scratch sentinel, monitor limit and deadline stops."""
    man = json.load(open(os.path.join(OUT, "manifest.json"))); qp = os.path.join(OUT, "queue.json"); cases = json.load(open(qp))["queue"]; out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    pins_now = _pins(); clean = launch_problems(man, cases, qp, pins_now); out["launch_state"] = dict(problems=clean, pass_=not clean)
    tam = copy.deepcopy(man); tam["pins"]["manuscript/code/ping/r1_q2noisyf.py"] = "0" * 64; bad = launch_problems(tam, cases, qp, pins_now); out["changed_source_pin"] = dict(problems=bad, pass_=any(p.startswith("pin changed") for p in bad))
    tam = copy.deepcopy(man); tam["driver_sha256"] = "0" * 64; bad = launch_problems(tam, cases, qp, pins_now); out["changed_driver"] = dict(problems=bad, pass_="driver differs from the manifest" in bad)
    cur = dict(pins_now); cur["manuscript/code/ping/extra_source.py"] = "1" * 64; bad = launch_problems(man, cases, qp, cur); out["unpinned_source"] = dict(problems=bad, pass_=any(p.startswith("unpinned source") for p in bad))
    alt = copy.deepcopy(cases); alt[0]["noise_filter"]["cutoff_hz"] = 2.0; bad = launch_problems(man, alt, qp, pins_now); out["changed_queue_case"] = dict(problems=bad, pass_="queue differs from the rebuilt cases" in bad)
    rec = {}
    for kind in ARMS:
        cid = f"s3b_{PREFIX}{kind}_a1_b0.5_ell0.6_c100_seed{SEEDS[0]}_dt0.25ms"; c = json.load(open(os.path.join(FIX_DIR, "cases", cid + ".json"))); res = json.load(open(os.path.join(FIX_DIR, "results", cid + ".json")))
        ok0, _, pr0 = verify_record(c, res, FIX_DIR, 0, None); other = ARMS[1 - ARMS.index(kind)]
        variants = {"wrong_release": dict(c, release="incorrect-release-witness"), "wrong_case_id": dict(c, id=cid.replace(str(SEEDS[0]), "9999")), "wrong_seed": dict(c, seed=9999, noise=dict(c["noise"], seed=9999)),
                    "wrong_initial_state": dict(c, x0_sha="0" * 64), "wrong_block_settings": dict(c, windows=[[0.0, 1.0], [1.0, 2.0]]), "wrong_filter_kind": dict(c, noise_filter=dict(c["noise_filter"], kind=other)),
                    "wrong_filter_coefficients": dict(c, noise_filter=dict(c["noise_filter"], sos=(np.asarray(c["noise_filter"]["sos"]) * (1 + 1e-9)).tolist())), "wrong_cutoff": dict(c, noise_filter=dict(c["noise_filter"], cutoff_hz=2.0))}
        rows = {k: verify_record(v, res, FIX_DIR, 0, None) for k, v in variants.items()}
        bad_res = dict(res, input_witness=dict(res["input_witness"], pass_=False)); rw = verify_record(c, bad_res, FIX_DIR, 0, None); bad_lat = dict(res, latent=dict(res["latent"], first_chunk_sha256="0" * 64)); rl = verify_record(c, bad_lat, FIX_DIR, 0, None)
        rec[cid] = dict(saved_record_accepted=ok0, problems=pr0, refusals={k: dict(refused=not r[0], problems=r[2]) for k, r in rows.items()}, failed_witness_refused=not rw[0], failed_latent_refused=not rl[0],
                        pass_=bool(ok0 and all(not r[0] for r in rows.values()) and not rw[0] and not rl[0]))
    out["record_identity"] = rec
    led = [dict(kind="block_open", release="witness-release")]; out["duplicate_launch"] = dict(same_release_refused=ne.duplicate_launch(led, "witness-release"), other_release_allowed=not ne.duplicate_launch(led, "other-release"))
    out["duplicate_launch"]["pass_"] = bool(out["duplicate_launch"]["same_release_refused"] and out["duplicate_launch"]["other_release_allowed"])
    os.makedirs(FIX_SCRATCH, exist_ok=True); cid = f"s3b_{PREFIX}hpnoise_a1_b0.5_ell0.6_c100_seed{SEEDS[0]}_dt0.25ms"; sent = os.path.join(FIX_SCRATCH, cid + "_sentinel.dat"); before = ne.scratch_left(cid, FIX_SCRATCH)
    open(sent, "wb").write(b"sentinel"); during = ne.scratch_left(cid, FIX_SCRATCH); os.remove(sent); after = ne.scratch_left(cid, FIX_SCRATCH)
    out["scratch_sentinel"] = dict(root=os.path.relpath(FIX_SCRATCH, rc.ROOT), before=before, detected=[os.path.relpath(p, rc.ROOT) for p in during], after=after, pass_=bool(not before and during == [sent] and not after))
    prev = sl.RSS_CEILING_GB; logf = open(os.devnull, "w")
    try:
        ne.RSS_CEILING_GB["probe"] = 0.05
        code, rss, breach, ceil = ne.monitored([sys.executable, "-c", "import time; x = bytearray(400_000_000); time.sleep(20)"], time.time() + 60, logf, "probe"); lim = dict(breach=breach, rss_gb=rss, ceiling_gb=ceil, code=code, pass_=bool(breach and "above the ceiling" in breach and code != 0))
        ne.RSS_CEILING_GB["probe"] = 40.0
        code, rss, breach, ceil = ne.monitored([sys.executable, "-c", "import time; time.sleep(20)"], time.time() + 2, logf, "probe"); dl = dict(breach=breach, code=code, pass_=bool(breach and "deadline" in breach and code != 0))
    finally:
        ne.RSS_CEILING_GB.pop("probe", None); sl.RSS_CEILING_GB = prev; logf.close()
    out["monitor"] = dict(limit_stop=lim, deadline_stop=dl, ceiling_restored=bool(sl.RSS_CEILING_GB == prev), production_ceiling_gb=ne.RSS_CEILING_GB["ping"], pass_=bool(lim["pass_"] and dl["pass_"] and sl.RSS_CEILING_GB == prev and ne.RSS_CEILING_GB["ping"] == RSS_CEILING_GB))
    out["forced_failures"] = forced_failure_witnesses()
    out["pass_all"] = bool(all(v.get("pass_") for v in out.values() if isinstance(v, dict) and "pass_" in v) and all(v["pass_"] for v in rec.values()))
    json.dump(out, open(os.path.join(OUT, "witnesses.json"), "w"), indent=1, default=str)
    print(json.dumps({k: (v.get("pass_") if isinstance(v, dict) and "pass_" in v else ({kk: vv["pass_"] for kk, vv in v.items()} if k == "record_identity" else v)) for k, v in out.items() if k != "created"}, indent=1)); print("pass_all", out["pass_all"]); return out


def forced_failure_witnesses():
    """Stubbed-worker witnesses on a compressed high-pass case (FIX_SCHED, seed 4201): the observation witness is forced to fail (every node
    marked unequal) and, separately, the latent identity is forced to fail (expected hash replaced); the worker must fail before the archive
    and before retirement, must not call qm.retire_or_keep, and must leave every scratch file in place. Frozen modules are not modified;
    the stubs are in-process on this driver's own functions and restored afterwards. The witness scratch directories are kept."""
    global input_analysis, latent_first_sha
    cases, _ = spectrum_cases(FIX_SCHED, seeds=(SEEDS[0],), arms=("hpnoise",)); c = cases[0]; c["release"] = "forced-failure-witness"; out = {}
    orig_ia, orig_lfs, orig_rk = input_analysis, latent_first_sha, qm.retire_or_keep
    for kind in ("observation_witness", "latent_identity"):
        wdir = os.path.join(rc.SCRATCH, f"witness_noisespectrum_{kind}"); wsc = os.path.join(rc.SCRATCH, f"fit_noisespectrum_witness_{kind}")
        if os.path.exists(wdir) or os.path.exists(wsc):
            out[kind] = dict(pass_=False, problem=f"witness directories exist: {wdir}, {wsc}"); continue
        os.makedirs(os.path.join(wdir, "cases")); cp = os.path.join(wdir, "cases", c["id"] + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str); calls = []
        def rk(*a, **k):
            calls.append(1); return orig_rk(*a, **k)
        def ia_forced(sc, c_, sig, log=None):
            r = orig_ia(sc, c_, sig, log=log); r["input_witness_equal"][:] = False; r["input_witness_maxabs"][:] = 1.0; return r
        qm.retire_or_keep = rk
        if kind == "observation_witness":
            input_analysis = ia_forced
        else:
            latent_first_sha = lambda seed, n, N=82: "0" * 64
        try:
            res = record_filtered(cp, out_dir=wdir, scratch_root=wsc)
        finally:
            input_analysis, latent_first_sha, qm.retire_or_keep = orig_ia, orig_lfs, orig_rk
        kept = sorted(glob.glob(os.path.join(wsc, c["id"] + "_*"))); arc = os.path.join(wdir, "records", c["id"] + ".npz")
        ok, _, pr = verify_record(c, res, wdir, 1, None)
        out[kind] = dict(status=res.get("status"), error=str(res.get("error"))[:300], retire_calls=len(calls), archive_written=os.path.exists(arc), scratch_files_kept=len(kept), scratch_bytes_kept=sum(os.path.getsize(p) for p in kept),
                         scratch_kept_recorded=len(res.get("scratch_kept") or []), retention=res.get("retention"), witness_pass=(res.get("input_witness") or {}).get("pass_"), latent_pass=(res.get("latent") or {}).get("pass_"),
                         verifier_refuses=not ok, verifier_problems=pr, witness_dirs=[os.path.relpath(wdir, rc.ROOT), os.path.relpath(wsc, rc.ROOT)],
                         pass_=bool(res.get("status") == "failed" and len(calls) == 0 and not os.path.exists(arc) and len(kept) >= 7 and res.get("scratch_kept") and not ok
                                    and ((res.get("input_witness") or {}).get("pass_") is False if kind == "observation_witness" else (res.get("latent") or {}).get("pass_") is False)))
    out["pass_"] = bool(all(v.get("pass_") for v in out.values() if isinstance(v, dict)))
    return out


def run_main(release):
    """Provenance gates, duplicate launch refused; one worker, per-record disk and time gates, RSS monitor, pins rechecked before each submission;
    acceptance by verify_record; stop on the first failure with scratch preserved."""
    man = json.load(open(os.path.join(OUT, "manifest.json"))); qp = os.path.join(OUT, "queue.json"); cases = json.load(open(qp))["queue"]
    bad = launch_problems(man, cases, qp)
    if bad:
        raise RuntimeError("launch refused: " + "; ".join(bad))
    lp = os.path.join(OUT, "ledger.json")
    if os.path.exists(lp) and ne.duplicate_launch(json.load(open(lp))["rows"], release):
        raise RuntimeError("duplicate launch refused")
    req = man["requirements"]; ledger = rs.Ledger(lp); t0 = time.time(); deadline = t0 + HOURS_CEILING * 3600.0
    for d in ("cases", "logs"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=release, spec=SPEC, t0=t0, t_end=deadline, workers=1, rss_ceiling_gb=RSS_CEILING_GB, manifest_sha=rc.sha(os.path.join(OUT, "manifest.json")), pins=man["pins"],
               queue_sha=rc.sha(qp), checks_sha=rc.sha(os.path.join(OUT, "checks.json")), fixture_sha=rc.sha(os.path.join(OUT, "fixture.json")), witnesses_sha=(rc.sha(os.path.join(OUT, "witnesses.json")) if os.path.exists(os.path.join(OUT, "witnesses.json")) else None),
               git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), free_gb=s3b.free_gb(), requirements=req)
    stop = None
    for c in cases:
        c = dict(c, release=release); cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if os.path.exists(cp) and json.dumps(json.load(open(cp)), sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(c, default=str)), sort_keys=True):
            raise RuntimeError(f"existing case file differs: {cp}")
        json.dump(c, open(cp, "w"), indent=1, default=str); need = req["ping"]["free_gb_required"]; free = s3b.free_gb(); pins_bad = pin_problems(man["pins"])
        reason = stop or (("sources changed during the block: " + "; ".join(pins_bad)) if pins_bad else None) or ("deadline: estimate exceeds the remaining time" if time.time() + EST_S > deadline else None) or (f"free disk {free:.1f} GB below the {need:.1f} GB gate" if free < need else None)
        if reason:
            ledger.add(kind="job_skipped", job=c["id"], reason=reason); stop = stop or reason; continue
        logf = open(os.path.join(OUT, "logs", c["id"] + ".log"), "w"); ts = time.time(); ledger.add(kind="job_start", job=c["id"], model="ping", seed=c["seed"], arm=c["noise_filter"]["kind"], t0=ts, free_gb=free, case_sha=rc.sha(cp), rss_ceiling_gb=RSS_CEILING_GB)
        code, rss_max, breach, ceil = _run_record(cp, OUT, deadline, logf); logf.close()
        rp = os.path.join(OUT, "results", c["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"exit {code}")
        ok, arc, pr = verify_record(c, res, OUT, code, breach)
        ledger.add(kind="job_done" if ok else "job_failed", job=c["id"], model="ping", seed=c["seed"], arm=c["noise_filter"]["kind"], release=release, wall_s=time.time() - ts, exit_code=code, rss_monitor_max_gb=rss_max, rss_ceiling_gb=ceil, error=breach or res.get("error"), problems=pr,
                   archive=arc, npz_sha256=res.get("npz_sha256"), closure=(res.get("component_bold_closure") or {}).get("pass"), retention=res.get("retention"), input_witness=res.get("input_witness"), latent=res.get("latent"),
                   rss_after_phase_bytes=res.get("rss_after_phase_bytes"), scratch_kept=res.get("scratch_kept"), free_gb_after=s3b.free_gb())
        if not ok:
            stop = f"stopped after {c['id']} (scratch preserved): " + "; ".join(pr); ledger.add(kind="submissions_stopped", reason=stop)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", release=release, t1=time.time(), wall_s=time.time() - t0, stopped=stop, free_gb=s3b.free_gb())
    return 1 if stop else 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        checks_main()
    elif cmd == "plan":
        plan_main()
    elif cmd == "fixture":
        fixture_main()
    elif cmd == "witness":
        witness_main()
    elif cmd == "run":
        sys.exit(run_main(sys.argv[2]))
    elif cmd == "record":
        r = record_filtered(sys.argv[2]); sys.exit(0 if r["status"] == "ok" else 1)
    elif cmd == "record_fixture":
        r = record_filtered(sys.argv[2], out_dir=sys.argv[3], scratch_root=FIX_SCRATCH); sys.exit(0 if r["status"] == "ok" else 1)
    else:
        raise SystemExit(__doc__)
