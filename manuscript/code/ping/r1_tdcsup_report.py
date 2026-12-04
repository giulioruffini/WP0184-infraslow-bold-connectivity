"""Analysis-only report for the PING+ upper tonic state U at target 25, the closing-edge control (r1_tdcsup.py): the tonic baseline U of
both initial conditions (phase base) and its -1.00 mV and +1.00 mV arms (phases neg and pos). No simulation driver is imported or
executed; the model constants come from nodes.py and the tonic rule from the pinned isolated-parcel reference. This file is derived from
r1_tdcsdeep_report.py (c321532d...), whose form it keeps; the export admission and the covariance terms are those of
r1_tdcsbrk_report.py (c6cf569e...), textually.

Admission and scoring reuse r1_tdcsdose_report.py (0ad6efe8...) and r1_tdcs_report.py (7c5efece...) unchanged, under three declared
assignments to r1_tdcsdose_report module globals (configure(phase)): BLOCK = "fit_tdcsup", REPORT_FILES = this script and the two
frozen report scripts, DOSES = the arms of the phase (base: "native", no field; neg: "neg100", -1.00 mV; pos: "pos100", +1.00 mV).
admit_dose then admits a complete closed block only, with the reference of the phase passed as its matched native: the block-N native
of the initial condition in the base phase, the admitted U baseline of the initial condition in an arm phase (for scoring, the arm's
reference object is the admitted baseline record of the same archive, because the frozen reference loader omits the status arrays that
the frozen comparison reads from a reference of this record format). The frozen scorer therefore compares U with the record without
tonic state and without field, and each arm with U, and the fixed normalization of each record is the mean drive of that reference:
the original native mean drive for U, the mean drive of U for its arms.

Added here, each an implementation independent of the worker's:
    tonic state      the case declares it; p_U = I_H,upper - g x 2.2 mV - C_ref is recomputed from nodes.py and the pinned reference;
                     the result records the native target input, the increment and their sum, the input and initial vector the
                     kernel integrated, and the ledger repeats the integrated input; the reference of a baseline declares no tonic
                     state, that of an arm the same one
    export           export_admission of the bracket report (the all-parcel demodulation against the archive)
    spectra          one SHA-256 in file, result, sidecar and ledger, bound to the archive; the frozen bands and rules in the case and
                     the sidecar; keys, shapes, the frequency grid, the segment counts, the time vector of the export; the worker's tie
                     of the upper-carrier function to the production demodulation; every line statistic of the sidecar recomputed from
                     the file by the declared rules; the validity of both demodulates by the rule of the frozen carrier estimator
                     (finite samples, positive median amplitude, nonzero summed increment), written independently; the applicability
                     of the rate phase and, separately, of the input phase of each window by the frozen rules; the upper-carrier
                     statistics compared only where applicable, with the same availability on both sides and without a division where
                     a value is zero; the locking of rate to input only where both phases are applicable. An absent upper line and an
                     unavailable carrier are outcomes: the record is admitted and the statistics are marked unavailable. The band
                     powers of the stored densities are listed beside the archived Welch band powers, a consistency check of the
                     density scale without a threshold
    stage inputs     (baselines) one SHA-256 in file, result, sidecar and ledger, bound to the archive; keys, shapes, a complete chunk
                     list; final target state and filter states bitwise equal to the archive; the mean delivered input of the archive
                     equal to tonic input plus the mean retained post-step input in each window; the mean retained post-step input
                     equal to the exported mean incoming signal; every retained post-step input bitwise equal to the first-stage
                     input of the next step; and every chunk replayed in plain Python floats from the state at its start, which
                     must reproduce the recorded state at its end bitwise
    shadow           (arms) the worker's state chain equal to that of the baseline in results and ledgers, and the archived onset
                     diagnostics of the two records bitwise equal through the shadow interval

Report, per record and never pooled over the two initial conditions: the frozen scorer against the reference of the phase (rate ISO
power, complete-drive ISO power, BOLD fluctuation power in 0.01-0.1 Hz under both normalizations, target-row and whole-network FC) and
the component covariance; the mean drive of the target with its direct tonic term apart; the mean rate and mean input of every parcel
against the reference; the achieved isolated-reference distance under the measured mean input; the lines of the rate and input
spectra, the applicability of the upper-carrier statistics and, where applicable, those statistics; the physical range of the rates;
the delivered-input identity with the tonic term; settling as block statistics over time; for an arm the paired shadow identity.
The BOLD endpoint is named BOLD fluctuation power in 0.01-0.1 Hz and every table names its normalization. An unresolved power is never
floored into a ratio; a regime-review screen keeps its frozen thresholds and no pooled mean is formed where it is set. The 40.8-Hz
carrier quantities of the frozen scorer are legacy quantities in this state: they describe the response near 41 Hz and cannot
diagnose the loss of the upper cycle. A line of the target at the frequency of an incoming line may be forced; agreement of frequencies
does not establish forcing, and it does not establish autonomy.

Witnesses (--witness --phase P): the frozen admission rules under this script's assignments; pure-function tests of the carrier rule
on zero, weak and invalid demodulates against the frozen estimator r1_slcal.carrier_stats, which is executed from its source text at
its pinned hash and not imported; with --fixture-dir, the frozen record
admission, the frozen physical check and this script's tonic, export, spectral, stage and shadow checks on the saved fixture records,
the frozen scorer and the report path of every phase on them, the admission of copies whose upper carrier is unavailable, and
refusals of altered spectral files, stage files and tonic records;
with --block-dir, the frozen admission on the real manifest, queue, checks and fixture of the phase with a ledger of the launcher's
shape and no records. The launch gate requires the fixture and the block witnesses.

    ../.venv/bin/python r1_tdcsup_report.py --witness --phase base|neg|pos [--fixture-dir FIXTURE_DIR] [--block-dir BLOCK_DIR] [--output evidence.json]
    ../.venv/bin/python r1_tdcsup_report.py --report base|neg|pos --release RELEASE --output report.json
"""
from __future__ import annotations
import argparse, ast, copy, inspect, json, math, shutil, tempfile, time, types
from pathlib import Path
import numpy as np
import nodes                                                                    # model constants only
import r1_tdcsdose_report as dr
import r1_tdcs_report as tr

ROOT = tr.ROOT; TARGET = tr.TARGET; sha = tr.sha; require = tr.require; read_json = tr.read_json; clean = tr.clean
BLOCK = "fit_tdcsup"; ICS = (1402, 1401); PHASE_ARMS = dict(base=(("native", 0.0),), neg=(("neg100", -1.0),), pos=(("pos100", 1.0),)); PHASES = tuple(PHASE_ARMS); RETAIN_STAGE = ("base",)
STATES = (("U", "base", "native"), ("U_minus1", "neg", "neg100"), ("U_plus1", "pos", "pos100")); NAME = dict(base="U (tonic baseline)", neg="U−1 (−1.00 mV from U)", pos="U+1 (+1.00 mV from U)")
BLOCK_DIR = {p_: f"notes/2026-11-28_klaus_tdcsup/{p_}" for p_ in PHASES}
REPORT_FILES = ("manuscript/code/ping/r1_tdcsup_report.py", "manuscript/code/ping/r1_tdcsdose_report.py", "manuscript/code/ping/r1_tdcs_report.py")
FROZEN = {"manuscript/code/ping/r1_tdcsdose_report.py": "0ad6efe834a101885caa246a34a74116a194ce15ad1364051b4a00b2ed96c9c1", "manuscript/code/ping/r1_tdcs_report.py": "7c5efece4a5b44bf1e604210242c18e43d220f50dc9c37f16726bbfb725ea51a"}
REFERENCE = dict(file="notes/2026-11-28_klaus_tdcs_state/local_cycles.json", sha256="3f75a4da2bdf6b2eec22e9b4e0f46696d1f7e6a2c72709279ef83d97196853d9"); DISTANCE_MV = 2.2   # the isolated-parcel reference of the tonic rule
BRACKET_REPORT = ("manuscript/code/ping/r1_tdcsbrk_report.py", "c6cf569eb70b65ec0ad3f1b9c5754ba73dd8efecc5f203aa4a55a4f8c7191cb0"); KEPT = ("band_power", "export_stats", "export_admission", "covariance_terms", "covariance_contrast")
DEEP_REPORT = ("manuscript/code/ping/r1_tdcsdeep_report.py", "c321532dda29fbb96b5bf2628ae73f02147afeec68e80bbee2182a1755452f87")
KEPT_DEEP = ("retained_mask", "python_chunk", "stage_admission", "shadow_admission", "delivered_identity", "block_means", "settling")
EXPORT_KEYS = ("a", "c", "s", "sC", "t", "hA", "hB", "mean_r", "mean_C"); ISO = (0.01, 0.1); STAT_RTOL = 1e-9
SPEC_KEYS = ("f", "psd_r", "psd_C", "nseg", "t", "aU", "cU", "mean_r", "mean_C"); F0_HZ = 40.8; F_UPPER_HZ = 74.0; UPPER_PASS_HZ = (71.0, 77.0); SPEC_SEG_S = 8.0; SPEC_STORE_HZ = (10.0, 130.0)
LINE_BANDS = dict(lower=(35.0, 48.0), upper=(65.0, 80.0)); LINE_HALF_HZ = 0.5; PROM_EXCLUDE_HZ = 1.0; PROM_MIN = 10.0; TIE_RTOL = 1e-12   # the frozen bands and rules, as the worker driver declares them in every case
INPUT_PASS_HZ = (71.0, 77.0); INPUT_PROM_MIN = 10.0; AMP_RULE = 0.01                                                # applicability of the phase of the incoming input; low-amplitude rule of the production carrier estimator
F_ATOL_HZ = 1e-9; LOW_ATOL = 1e-12; PLV_ATOL = 1e-9; LAG_ATOL = 1e-9                                               # absolute tolerances of the recomputation: frequency (Hz), low-amplitude fraction, locking magnitude, locking lag (rad)
SLCAL = ("manuscript/code/ping/r1_slcal.py", "4cb2e2d2552fb2c0b4634bf1c8053da23fa368d581b063c1d7eed8b3e13e74ac"); QNATC = ("manuscript/code/ping/r1_q2natc.py", "12c7b12f94689b4758b0b5fb3a7e64cb614986193041be47c2c8255c9180de8d")
ARCHIVED_BANDS = ((10.0, 25.0), (25.0, 60.0), (60.0, 120.0))                                                       # archived Welch bands inside the stored range: consistency check of the density scale, without a threshold
STAGE_KEYS = ("v", "v_init", "chunks", "x_init", "fst_init", "fc_init", "x_end", "fst_end", "fc_end", "par_t", "u_t", "coef", "consts")
LABELS = dict(rate_iso="target neural rate ISO power, 0.01-0.1 Hz", bold_fixed_iso="target BOLD fluctuation power in 0.01-0.1 Hz, mean-drive normalization of the reference record",
              bold_own_iso="target BOLD fluctuation power in 0.01-0.1 Hz, own mean-drive normalization", drive_iso="target excitatory-drive ISO power, 0.01-0.1 Hz",
              reference=dict(base="the matched block-N native (no tonic state, no field): the original native mean-drive normalization", neg="the admitted U baseline of the same initial condition: the mean-drive normalization of U",
                             pos="the admitted U baseline of the same initial condition: the mean-drive normalization of U"))


def configure(phase):
    """The three declared assignments under which the frozen dose report admits and scores a phase."""
    require(phase in PHASES, "Unknown phase"); dr.BLOCK = BLOCK; dr.REPORT_FILES = REPORT_FILES; dr.DOSES = tuple(PHASE_ARMS[phase])


def tonic_state(root=ROOT):
    """The tonic state U recomputed from nodes.py and the pinned isolated-parcel reference, which must have its pinned hash:
    g = a3 / (A3 J3), p_U = I_H,upper - g x 2.2 mV - C_ref, dp = p_U - p_native, mv_equivalent = dp / g."""
    p = Path(root) / REFERENCE["file"]; require(sha(p) == REFERENCE["sha256"], "Isolated-parcel reference of the tonic rule differs from its pinned hash"); L = read_json(p)
    a3, A3, J3 = float(nodes.NMM1_a[2]), float(nodes.NMM1_A[2]), float(nodes.NMM1_C[2]); g = a3 / (A3 * J3); ih = float(L["hopf_inputs_per_s"][1]); cref = float(L["native_target"]["mean_incoming_per_s"])
    pn = float(L["native_target"]["tonic_input_per_s"]); pu = ih - g * DISTANCE_MV - cref
    return dict(g_per_mv=g, I_H_upper_per_s=ih, C_ref_per_s=cref, p_native_per_s=pn, distance_mv=DISTANCE_MV, p_u_per_s=pu, dp_per_s=pu - pn, mv_equivalent=(pu - pn) / g, constants=dict(a3=a3, A3=A3, J3=J3))


def tonic_dp():
    return tonic_state()["dp_per_s"]


def retained_mask(n, dt, lo, hi):
    """Samples of a retained series inside [lo, hi): sample k lies at (k + 1) dt (the production convention)."""
    t = (np.arange(n) + 1) * dt; return (t >= lo - 1e-12) & (t < hi - 1e-12)


# ------------------------------------------------------------------ diagnostic export (r1_tdcsbrk_report.py, textually) ----------------
def band_power(y, dt, lo, hi):
    """Mean-removed Hann periodogram band power in variance units, one-sided, half weight at DC and Nyquist (the production convention)."""
    y = np.asarray(y, float); y = y - y.mean(); n = y.size; w = np.hanning(n); Y = np.fft.rfft(y * w); f = np.fft.rfftfreq(n, dt); wg = np.ones(f.size); wg[0] = 0.5
    if n % 2 == 0:
        wg[-1] = 0.5
    sel = (f >= lo) & (f < hi); return float(2.0 / (np.sum(w ** 2) * n) * np.sum(wg[sel] * np.abs(Y[sel]) ** 2))


def export_stats(E, wins):
    """All-parcel statistics of the guarded windows from exported arrays, written independently of the worker."""
    t = E["t"]; dt = float(t[1] - t[0]); out = {k: [] for k in ("car_amp", "car_amp_cv", "car_slips", "beat_pa", "beat_pc", "beat_iso_s", "beat_iso_sC")}
    for lo, hi in wins:
        mk = (t >= lo) & (t < hi); A = E["a"][:, mk]; C = E["c"][:, mk]; amp = np.abs(A)
        out["car_amp"].append(amp.mean(1)); out["car_amp_cv"].append(amp.std(1) / amp.mean(1)); out["car_slips"].append(np.sum(np.abs(np.angle(A[:, 1:] * np.conj(A[:, :-1]))) > np.pi / 2, axis=1))
        out["beat_pa"].append(0.5 * np.mean(amp ** 2, axis=1)); out["beat_pc"].append(0.5 * np.mean(np.abs(C) ** 2, axis=1))
        out["beat_iso_s"].append(np.array([band_power(E["s"][i, mk], dt, *ISO) for i in range(A.shape[0])])); out["beat_iso_sC"].append(np.array([band_power(E["sC"][i, mk], dt, *ISO) for i in range(A.shape[0])]))
    return {k: np.array(v) for k, v in out.items()}


def export_admission(block, c, res, done, record_npz):
    """Independent read-only admission of a record's diagnostic export (module docstring); returns the measured facts."""
    cid = c["id"]; path = Path(block) / "demod" / (cid + ".npz"); side = Path(block) / "demod" / (cid + ".json"); N = 82; on = c["onset"]
    require((c.get("demod") or {}).get("export") is True, "Case does not declare the diagnostic export")
    info = res.get("diagnostic_export"); require(isinstance(info, dict), "Result carries no diagnostic export")
    require(path.is_file() and side.is_file(), "Diagnostic export or its sidecar is missing")
    sd = read_json(side); h = sha(path)
    require(h == info.get("sha256") == sd.get("sha256") == done.get("diagnostic_export_sha256"), "Diagnostic export hash differs between file, result, sidecar and ledger")
    require(sha(side) == info.get("sidecar_sha256") == done.get("diagnostic_export_sidecar_sha256"), "Diagnostic export sidecar differs from the result or the ledger")
    require(info.get("record_npz_sha256") == sd.get("record_npz_sha256") == res.get("npz_sha256") == sha(record_npz), "Diagnostic export is bound to another archive")
    require(path.stat().st_size == info.get("bytes") == sd.get("bytes"), "Diagnostic export size differs")
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == set(EXPORT_KEYS), "Diagnostic export keys differ"); E = {k: z[k] for k in EXPORT_KEYS}
    n = E["t"].size; want = dict(a=((N, n), "complex128"), c=((N, n), "complex128"), s=((N, n), "float64"), sC=((N, n), "float64"), t=((n,), "float64"), mean_r=((N,), "float64"), mean_C=((N,), "float64"))
    require(all(E[k].shape == sh and str(E[k].dtype) == dty for k, (sh, dty) in want.items()) and all(E[k].ndim == 1 and str(E[k].dtype) == "float64" for k in ("hA", "hB")), "Diagnostic export shapes or dtypes differ")
    require(all(np.all(np.isfinite(E[k])) for k in EXPORT_KEYS), "Diagnostic export holds nonfinite values")
    step = 1.0 / float(c["demod"]["rate_hz"]); require(n >= 2 and float(np.max(np.abs(np.diff(E["t"]) - step))) <= 1e-9, "Diagnostic export time vector is not the uniform production grid")
    require(on["t_retain0"] <= E["t"][0] and E["t"][-1] <= on["t_total"], "Diagnostic export time vector leaves the retained record")
    keys = ("car_amp", "car_amp_cv", "car_slips", "beat_pa", "beat_pc", "beat_iso_s", "beat_iso_sC")
    with np.load(record_npz, allow_pickle=False) as z:
        require(all(k in z.files for k in ("tgt_demod_t", "tgt_a", "tgt_c") + keys), "Record archive lacks the compact carrier diagnostics"); A = {k: z[k] for k in ("tgt_demod_t", "tgt_a", "tgt_c") + keys}
        A.update({k + "_status": z[k + "_status"] for k in keys if k + "_status" in z.files})
    require(np.array_equal(A["tgt_demod_t"], E["t"]) and np.array_equal(A["tgt_a"], E["a"][TARGET]) and np.array_equal(A["tgt_c"], E["c"][TARGET]), "Target traces or time vector differ from the record archive")
    wins = [tuple(w) for w in c["carrier"]["diag_windows_abs"]]; mine = export_stats(E, wins); dev = {}
    for k in keys:
        ok = (A[k + "_status"] == 0) if (k + "_status") in A else np.ones(A[k].shape, bool)
        require(mine[k].shape == A[k].shape and bool(ok.any()), f"Recomputed {k} has another shape or no assessed entry")
        if k == "car_slips":
            dev[k] = int(np.max(np.abs(mine[k][ok] - A[k][ok]))); require(dev[k] == 0, "Phase-slip counts recomputed from the export differ from the record archive")
        else:
            dev[k] = float(np.max(np.abs(mine[k][ok] / A[k][ok] - 1.0))); require(dev[k] <= STAT_RTOL, f"{k} recomputed from the export differs from the record archive")
    return dict(file=str(path), sha256=h, bytes=path.stat().st_size, sidecar_sha256=sha(side), n_samples=int(n), t0=float(E["t"][0]), t1=float(E["t"][-1]), target_traces_bitwise=True,
                all_parcel_statistics_max_dev=dev, statistics_rtol=STAT_RTOL, diag_windows_abs=[list(w) for w in wins],
                scope="independent of the worker's check; the all-parcel statistics cover the guarded diagnostic windows, the target traces the whole retained record")


# ------------------------------------------------------------------ spectra and upper-carrier demodulation -------------------------------
def spectral_rules():
    """The frozen spectral bands, applicability rules and tolerances of this report, as recorded in its outputs."""
    return dict(f_upper_hz=F_UPPER_HZ, passband_hz=list(UPPER_PASS_HZ), line_bands_hz={k: list(v) for k, v in LINE_BANDS.items()}, line_half_width_hz=LINE_HALF_HZ, prominence_exclusion_hz=PROM_EXCLUDE_HZ, prominence_min=PROM_MIN,
                segment_s=SPEC_SEG_S, stored_hz=list(SPEC_STORE_HZ), tie_rtol=TIE_RTOL, input_passband_hz=list(INPUT_PASS_HZ), input_prominence_min=INPUT_PROM_MIN, low_amplitude_fraction_max=AMP_RULE,
                tolerances=dict(statistics_rtol=STAT_RTOL, frequency_hz=F_ATOL_HZ, low_amplitude_fraction=LOW_ATOL, locking_magnitude=PLV_ATOL, locking_lag_rad=LAG_ATOL),
                rate_rule="the upper-carrier statistics of the rate in a window are read only where the largest line of the target's rate spectrum in the upper band lies inside the passband with at least the minimum prominence",
                input_rule="the phase of the incoming input is read only where the largest line of the target's incoming-input spectrum in the upper band lies inside its passband with at least its minimum prominence and its "
                           "demodulate is reliable by the production carrier rule",
                locking_rule="the locking of rate to input is reported only where both rules hold; otherwise it is unassessed; it does not establish forcing",
                validity_rule="finite samples, a positive finite median amplitude and a finite nonzero summed increment; otherwise the frequency and the low-amplitude fraction are unavailable and the demodulate is not reliable")


def carrier_rule(a, dtt, f0=F_UPPER_HZ):
    """The validity rule of the frozen estimator r1_slcal.carrier_stats for one demodulate, written independently. The demodulate is valid
    only with finite samples and a positive finite median amplitude. For a valid one: the fraction of samples below a tenth of the
    median amplitude and, when the summed increment sum a[k+1] conj(a[k]) is finite and nonzero, the frequency f0 + its angle over
    2 pi dt. It is reliable when it is valid, that fraction is below AMP_RULE and the frequency is finite. Otherwise the frequency
    and the fraction are NaN and it is not reliable."""
    amp = np.abs(a); f = float("nan"); low = float("nan"); valid = bool(a.size > 0 and np.all(np.isfinite(a))); med = float(np.median(amp)) if valid else float("nan"); valid = bool(valid and np.isfinite(med) and med > 0)
    if valid:
        low = float(np.mean(amp < 0.1 * med)); inc = np.sum(a[1:] * np.conj(a[:-1]))
        if np.isfinite(inc) and abs(inc) > 0:
            f = f0 + float(np.angle(inc)) / (2.0 * np.pi * dtt)
    return dict(f_hz=f, low_fraction=low, valid=valid, reliable=bool(valid and low < AMP_RULE and np.isfinite(f)))


def agree(x, y, what, atol=None):
    """A sidecar value (None where unavailable) against its recomputation (NaN where unavailable). The availability must be the same on
    both sides. Two available values must agree within the absolute tolerance atol, in the units of the statistic, or, without one,
    within STAT_RTOL of the larger magnitude; equal values pass without a division. Returns the deviation, None where unavailable."""
    ya = bool(y is not None and np.isfinite(y)); require((x is not None) == ya, f"Availability of the {what} differs between the sidecar and the recomputation")
    if not ya:
        return None
    d = 0.0 if x == y else (abs(x - y) if atol is not None else abs(x - y) / max(abs(x), abs(y)))
    require(bool(d <= (STAT_RTOL if atol is None else atol)), f"The {what} recomputed from the spectral file differs from the sidecar"); return float(d)


def agree_arr(xs, y, what):
    """agree over parcels: the same availability on both sides, and the available values within STAT_RTOL of the larger magnitude, with
    no division where both are zero. Returns the largest deviation."""
    x = np.array([np.nan if v is None else v for v in xs], float); ax = np.isfinite(x); require(x.shape == y.shape and bool(np.array_equal(ax, np.isfinite(y))), f"Availability of the {what} differs between the sidecar and the recomputation")
    d = np.abs(x[ax] - y[ax]); s_ = np.maximum(np.abs(x[ax]), np.abs(y[ax])); dv = float(np.max(d[s_ > 0] / s_[s_ > 0])) if np.any(s_ > 0) else 0.0
    require(dv <= STAT_RTOL, f"The {what} recomputed from the spectral file differs from the sidecar"); return dv


def spectra_stats(A, wins):
    """Statistics of a spectral file, written from the declared rules without the worker's code. For every signal, band, scoring window
    and parcel: the largest line of the band (frequency by parabolic interpolation of the log density at the largest bin, power within
    LINE_HALF_HZ of that bin, band power, prominence of that bin over the median density of the band outside PROM_EXCLUDE_HZ, and
    whether the largest bin is an edge of the band); a zero density has zero powers and no prominence. For the upper-carrier
    demodulates of the target, per guarded window: the validity, low-amplitude fraction, reliability and frequency of the rate and of
    the incoming input by carrier_rule, the envelope means, the coefficient of variation and the phase slips of the rate, and the
    locking of rate to incoming input, which is undefined unless every sample of both demodulates is nonzero."""
    f = A["f"]; df = float(f[1] - f[0]); hw = int(round(LINE_HALF_HZ / df)); lines = {}; nan = float("nan")
    for sig, key in (("rate", "psd_r"), ("incoming", "psd_C")):
        lines[sig] = {}
        for b, (lo, hi) in LINE_BANDS.items():
            sel = np.flatnonzero((f >= lo - 1e-9) & (f <= hi + 1e-9)); fs_ = f[sel]; per = []
            for w in range(A[key].shape[0]):
                P = A[key][w]; Q = P[:, sel]; j = np.argmax(Q, axis=1); k = sel[j]; R = Q.shape[0]; fl = f[k].astype(float).copy(); edge = (j == 0) | (j == sel.size - 1); lp = np.empty(R); pm = np.full(R, np.nan)
                for i in range(R):
                    if not edge[i] and min(Q[i, j[i] - 1], Q[i, j[i]], Q[i, j[i] + 1]) > 0:
                        a_, b_, c_ = math.log(Q[i, j[i] - 1]), math.log(Q[i, j[i]]), math.log(Q[i, j[i] + 1]); den = a_ - 2.0 * b_ + c_
                        if den < 0:
                            fl[i] = f[k[i]] + 0.5 * (a_ - c_) / den * df
                    lp[i] = float(P[i, max(k[i] - hw, 0):k[i] + hw + 1].sum() * df); rest = Q[i, np.abs(fs_ - f[k[i]]) > PROM_EXCLUDE_HZ + 1e-9]; med = float(np.median(rest)) if rest.size else nan
                    if med > 0:
                        pm[i] = Q[i, j[i]] / med
                per.append(dict(f_hz=fl, line_power=lp, band_power=Q.sum(1) * df, prominence=pm, at_band_edge=edge))
            lines[sig][b] = per
    t = A["t"]; dtt = float(t[1] - t[0]); up = []
    for lo, hi in wins:
        mk = (t >= lo) & (t < hi); a = A["aU"][0, mk]; c = A["cU"][0, mk]; amp = np.abs(a); ampc = np.abs(c); ra = carrier_rule(a, dtt); ri = carrier_rule(c, dtt); am = float(amp.mean()) if a.size else nan
        ok = bool(a.size > 0 and np.all(amp > 0) and np.all(ampc > 0)); z = np.mean((a / amp) * np.conj(c / ampc)) if ok else complex(nan, nan)
        up.append(dict(n=int(mk.sum()), valid=ra["valid"], rate_f_hz=ra["f_hz"], low_fraction=ra["low_fraction"], reliable=ra["reliable"], envelope_mean=am, envelope_cv=(float(amp.std() / am) if am > 0 else nan),
                       slips=int(np.sum(np.abs(np.angle(a[1:] * np.conj(a[:-1]))) > np.pi / 2)), incoming_valid=ri["valid"], incoming_f_hz=ri["f_hz"], incoming_low_fraction=ri["low_fraction"], incoming_reliable=ri["reliable"],
                       incoming_envelope_mean=(float(ampc.mean()) if c.size else nan), locking_plv=float(abs(z)), locking_lag_rad=float(np.angle(z))))
    return dict(lines=lines, upper=up)


def spectra_admission(block, c, res, done, record_npz):
    """Independent read-only admission of a record's spectral file (module docstring); returns the measured facts and, per scoring
    window, the rows the report tabulates. An absent upper line and an unavailable carrier are outcomes of the record: it is admitted,
    and the statistics that the frozen rules do not make applicable are marked unavailable or unassessed and are not compared."""
    cid = c["id"]; path = Path(block) / "spec" / (cid + ".npz"); side = Path(block) / "spec" / (cid + ".json"); N = 82; dt = float(c["dt"]); decl = (c.get("demod") or {}).get("spectra") or {}
    uc = decl.get("upper_carrier") or {}; ps = decl.get("psd") or {}; ln = decl.get("lines") or {}; ap = decl.get("applicability") or {}; ai = ap.get("input") or {}
    require(decl.get("retain") is True and uc.get("f0_hz") == F_UPPER_HZ and uc.get("passband_hz") == list(UPPER_PASS_HZ) and uc.get("nodes") == [TARGET] and ap.get("prominence_min") == PROM_MIN and ap.get("passband_hz") == list(UPPER_PASS_HZ)
            and ai.get("prominence_min") == INPUT_PROM_MIN and ai.get("passband_hz") == list(INPUT_PASS_HZ) and ai.get("low_amplitude_fraction_max") == AMP_RULE and ln.get("bands_hz") == {k: list(v) for k, v in LINE_BANDS.items()}
            and ln.get("line_power_half_width_hz") == LINE_HALF_HZ and ps.get("segment_s") == SPEC_SEG_S and ps.get("stored_hz") == list(SPEC_STORE_HZ) and ps.get("overlap") == 0.5, "Case does not declare the frozen spectral bands and rules")
    info = res.get("spectral_export"); require(isinstance(info, dict), "Result carries no spectral export")
    require(path.is_file() and side.is_file(), "Spectral file or its sidecar is missing")
    sd = read_json(side); h = sha(path)
    require(h == info.get("sha256") == sd.get("sha256") == done.get("spectral_export_sha256"), "Spectral file hash differs between file, result, sidecar and ledger")
    require(sha(side) == info.get("sidecar_sha256") == done.get("spectral_export_sidecar_sha256"), "Spectral sidecar differs from the result or the ledger")
    require(info.get("record_npz_sha256") == sd.get("record_npz_sha256") == res.get("npz_sha256") == sha(record_npz), "Spectral file is bound to another archive")
    require(path.stat().st_size == info.get("bytes") == sd.get("bytes"), "Spectral file size differs")
    require(sd.get("declaration") == decl, "Spectral declaration of the sidecar differs from the case")
    tie = sd.get("tie") or {}; tdev = [tie.get("a_max_rel"), tie.get("c_max_rel")]
    require(tie.get("pass_") is True and tie == info.get("tie") and tie.get("t_bitwise") is True and tie.get("f0_hz") == F0_HZ and tie.get("nodes") == [TARGET] and all(isinstance(x, float) and 0.0 <= x <= TIE_RTOL for x in tdev),
            "Tie of the upper-carrier function to the production demodulation is absent or failed")
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == set(SPEC_KEYS), "Spectral file keys differ"); A = {k: z[k] for k in SPEC_KEYS}
    nw = len(c["windows"]); nf = int(round((SPEC_STORE_HZ[1] - SPEC_STORE_HZ[0]) * SPEC_SEG_S)) + 1; n = A["t"].size
    want = dict(f=((nf,), "float64"), psd_r=((nw, N, nf), "float64"), psd_C=((nw, N, nf), "float64"), nseg=((nw,), "float64"), t=((n,), "float64"), aU=((1, n), "complex128"), cU=((1, n), "complex128"), mean_r=((1,), "float64"), mean_C=((1,), "float64"))
    require(all(A[k].shape == sh and str(A[k].dtype) == dty for k, (sh, dty) in want.items()), "Spectral file shapes or dtypes differ")
    require(all(np.all(np.isfinite(A[k])) for k in SPEC_KEYS), "Spectral file holds nonfinite values")
    require(float(np.max(np.abs(A["f"] - (SPEC_STORE_HZ[0] + np.arange(nf) / SPEC_SEG_S)))) <= 1e-9 and bool(np.all(A["psd_r"] >= 0)) and bool(np.all(A["psd_C"] >= 0)), "Spectral frequency grid or densities differ from the declaration")
    nper = int(round(SPEC_SEG_S / dt)); segs = [float((int(round((hi - lo) / dt)) - nper) // (nper // 2) + 1) for lo, hi in c["windows"]]; require(A["nseg"].tolist() == segs, "Segment counts differ from the scoring windows of the case")
    with np.load(Path(block) / "demod" / (cid + ".npz"), allow_pickle=False) as z:
        require(np.array_equal(z["t"], A["t"]), "Time vector of the upper-carrier demodulation differs from the export"); em = (float(z["mean_r"][TARGET]), float(z["mean_C"][TARGET]))
    require(abs(float(A["mean_r"][0]) - em[0]) <= TIE_RTOL * max(1.0, abs(em[0])) and abs(float(A["mean_C"][0]) - em[1]) <= TIE_RTOL * max(1.0, abs(em[1])), "Record means of the upper-carrier demodulation differ from the export")
    bands = [list(b) for b in c["fast_measurement"]["bands_hz"]]; cons = {}
    with np.load(record_npz, allow_pickle=False) as z:
        fb = np.asarray(z["fast_bandpow"], float)
    for sig, key, si in (("rate", "psd_r", 0), ("incoming", "psd_C", 2)):
        for lo, hi in ARCHIVED_BANDS:                                           # listed, not gated: an archived power of zero leaves the entry unavailable
            mk = (A["f"] >= lo - 1e-9) & (A["f"] < hi - 1e-9); mine = A[key][:, :, mk].sum(2) / SPEC_SEG_S; arch = fb[:, si, bands.index([lo, hi]), :]; rel = np.full(mine.shape, np.nan); pos = arch > 0
            rel[pos] = np.abs(mine[pos] / arch[pos] - 1.0); fin = rel[np.isfinite(rel)]
            cons[f"{sig} {lo:g}-{hi:g} Hz"] = dict(target=[float(x) for x in rel[:, TARGET]], all_parcels_median=(float(np.median(fin)) if fin.size else None), all_parcels_max=(float(np.max(fin)) if fin.size else None))
    wins = [tuple(w) for w in c["carrier"]["diag_windows_abs"]]; mine = spectra_stats(A, wins); S = sd.get("summary") or {}; dev = {}; t = TARGET
    def note(k, d):
        if d is not None:
            dev[k] = max(dev.get(k, 0.0), d)
    for sig in ("rate", "incoming"):                                            # the line statistics of every parcel: always read, compared with the same availability and without a division at zero
        for b in LINE_BANDS:
            for w in range(nw):
                L = S["lines"][sig][b][w]; M = mine["lines"][sig][b][w]
                for k in ("f_hz", "line_power", "band_power", "prominence"):
                    note(k, agree_arr(L[k], M[k], f"{k} of the {b} line of the {sig} spectrum"))
                require([bool(x) for x in L["at_band_edge"]] == [bool(x) for x in M["at_band_edge"]], "Band-edge flags differ between the sidecar and the recomputation")
    app = []; in_app = []; lock = []; compared = []; rows = []; oth = [i for i in range(N) if i != t]
    for w in range(nw):
        Mu = mine["lines"]["rate"]["upper"][w]; fl = float(Mu["f_hz"][t]); pm = float(Mu["prominence"][t]); ok = bool(UPPER_PASS_HZ[0] <= fl <= UPPER_PASS_HZ[1] and np.isfinite(pm) and pm >= PROM_MIN)
        label = "upper line in the passband" if ok else "no upper line in the passband"; sa = S["applicability"][w]; ra = info["target"][w]["applicability"]
        require(sa.get("applicable") is ok and ra.get("applicable") is ok and sa.get("label") == ra.get("label") == label, "Applicability of the upper-carrier statistics differs from the frozen rule")
        Mi = mine["lines"]["incoming"]["upper"][w]; fi = float(Mi["f_hz"][t]); pi_ = float(Mi["prominence"][t]); in_line = bool(INPUT_PASS_HZ[0] <= fi <= INPUT_PASS_HZ[1] and np.isfinite(pi_) and pi_ >= INPUT_PROM_MIN)
        U = mine["upper"][w]; Su = S["upper_carrier"][w]; in_ok = bool(in_line and U["incoming_reliable"]); both = bool(ok and in_ok)
        require(Su["n"] == U["n"] and bool(Su["rate_reliable"][0]) is U["reliable"] and bool(Su["incoming_reliable"][0]) is U["incoming_reliable"], "Reliability of an upper-carrier demodulate differs from the production carrier rule")
        note("low_fraction", agree(Su["rate_low_fraction"][0], U["low_fraction"], "low-amplitude fraction of the rate demodulate", LOW_ATOL))
        note("low_fraction", agree(Su["incoming_low_fraction"][0], U["incoming_low_fraction"], "low-amplitude fraction of the incoming demodulate", LOW_ATOL))
        if ok:                                                                  # the statistics of the rate phase are compared only where the frozen rule makes them applicable
            require(Su["slips"][0] == U["slips"], "Phase-slip count of the upper carrier differs from the sidecar"); note("rate_f_hz", agree(Su["rate_f_hz"][0], U["rate_f_hz"], "upper-carrier frequency of the rate", F_ATOL_HZ))
            note("envelope_mean", agree(Su["envelope_mean"][0], U["envelope_mean"], "upper-carrier envelope mean")); note("envelope_cv", agree(Su["envelope_cv"][0], U["envelope_cv"], "coefficient of variation of the upper-carrier envelope"))
        if in_ok:                                                               # likewise the statistics of the input phase
            note("incoming_f_hz", agree(Su["incoming_f_hz"][0], U["incoming_f_hz"], "upper-carrier frequency of the incoming input", F_ATOL_HZ))
            note("incoming_envelope_mean", agree(Su["incoming_envelope_mean"][0], U["incoming_envelope_mean"], "upper-carrier envelope mean of the incoming input"))
        if both:                                                                # and the locking only where both phases are applicable
            note("locking_plv", agree(Su["locking_plv"][0], U["locking_plv"], "locking of rate to incoming input", PLV_ATOL)); xl = Su["locking_lag_rad"][0]; yl = U["locking_lag_rad"]
            require((xl is not None) == bool(np.isfinite(yl)), "Availability of the locking lag differs between the sidecar and the recomputation")
            if xl is not None:
                dl = abs((xl - yl + math.pi) % (2.0 * math.pi) - math.pi); require(dl <= LAG_ATOL, "The locking lag recomputed from the spectral file differs from the sidecar"); note("locking_lag_rad", dl)
        app.append(ok); in_app.append(in_ok); lock.append(bool(both and np.isfinite(U["locking_plv"]))); compared.append(dict(rate=ok, input=in_ok, locking=both))
        row = dict(window=w + 1, applicable=ok, label=label,
                   upper_carrier=(dict(valid=U["valid"], f_hz=U["rate_f_hz"], envelope_mean=U["envelope_mean"], envelope_cv=U["envelope_cv"], slips=U["slips"], low_fraction=U["low_fraction"], reliable=U["reliable"]) if ok else None),
                   upper_carrier_status=(("read" if U["valid"] else "unavailable: the demodulate of the rate is undefined by the production carrier rule") if ok else "unavailable: no upper line of the rate in the passband"),
                   input=dict(applicable=in_ok, line_in_passband=in_line, valid=U["incoming_valid"], reliable=U["incoming_reliable"], low_fraction=U["incoming_low_fraction"], f_hz=(U["incoming_f_hz"] if in_ok else None),
                              envelope_mean=(U["incoming_envelope_mean"] if in_ok else None),
                              status=("read" if in_ok else ("unassessed: no upper line of the incoming input in its passband" if not in_line else "unassessed: the demodulate of the incoming input is not reliable by the production carrier rule"))),
                   locking=dict(assessed=lock[-1], plv=(U["locking_plv"] if both else None), lag_rad=(U["locking_lag_rad"] if both else None),
                                status=("assessed" if lock[-1] else "unassessed: " + ("the rate has no upper line in the passband" if not ok else ("the phase of the incoming input is not applicable" if not in_ok else "a demodulate has a zero sample"))),
                                note="phase consistency of the two demodulates; it does not establish forcing"))
        for sig in ("rate", "incoming"):
            for b in LINE_BANDS:
                M = mine["lines"][sig][b][w]; row[f"{sig}_{b}"] = dict(f_hz=float(M["f_hz"][t]), line_power=float(M["line_power"][t]), band_power=float(M["band_power"][t]), prominence=float(M["prominence"][t]), at_band_edge=bool(M["at_band_edge"][t]))
        Ml = mine["lines"]["rate"]["lower"][w]
        row["other_parcels"] = dict(with_an_upper_line_in_the_passband=int(sum(1 for i in oth if UPPER_PASS_HZ[0] <= Mu["f_hz"][i] <= UPPER_PASS_HZ[1] and np.isfinite(Mu["prominence"][i]) and Mu["prominence"][i] >= PROM_MIN)),
                                    upper_line_prominence=tr.distribution(Mu["prominence"][oth]), upper_line_power=tr.distribution(Mu["line_power"][oth]), lower_line_hz=tr.distribution(Ml["f_hz"][oth]),
                                    lower_line_prominence=tr.distribution(Ml["prominence"][oth]), lower_line_power=tr.distribution(Ml["line_power"][oth]))
        row["per_parcel"] = dict(rate_lower_hz=Ml["f_hz"], rate_lower_prominence=Ml["prominence"], rate_lower_line_power=Ml["line_power"], rate_upper_hz=Mu["f_hz"], rate_upper_prominence=Mu["prominence"], rate_upper_line_power=Mu["line_power"],
                                 incoming_lower_hz=mine["lines"]["incoming"]["lower"][w]["f_hz"], incoming_lower_line_power=mine["lines"]["incoming"]["lower"][w]["line_power"],
                                 incoming_upper_hz=Mi["f_hz"], incoming_upper_prominence=Mi["prominence"], incoming_upper_line_power=Mi["line_power"])
        rows.append(row)
    require(done.get("upper_line_applicable") == app, "Ledger applicability differs from the frozen rule")
    return dict(file=str(path), sha256=h, bytes=path.stat().st_size, sidecar_sha256=sha(side), bins=int(nf), stored_hz=list(SPEC_STORE_HZ), segments=[int(x) for x in segs], samples=int(n), tie=tie, summary_max_rel_dev=dev, statistics_rtol=STAT_RTOL,
                archived_band_consistency=cons, applicability=app, input_applicability=in_app, locking_assessed=lock, upper_carrier_compared=compared, windows=rows, guarded_windows_abs=[list(w) for w in wins],
                scope="independent of the worker's code: the line statistics and the carrier statistics are recomputed from the file by the declared rules and compared with the sidecar, with the same availability on both sides, "
                      "and the statistics of a phase only where its frozen rule makes them applicable. The demodulation cannot be repeated once scratch is retired; it rests on the worker's tie of the upper-carrier function "
                      "to the production demodulation. The band powers of the densities (8-s segments) are listed beside the archived Welch band powers (4-s segments) as a consistency check of the density scale; it "
                      "carries no threshold, because the two estimates weight a modulated signal differently")


def frozen_carrier_stats(root=ROOT):
    """The frozen estimator r1_slcal.carrier_stats as a function, executed from its source text at its pinned hash in a namespace that
    holds numpy, its amplitude rule and the 40.8-Hz constant of r1_q2natc.py, both read from the source texts. The driver modules are
    not imported."""
    ps_, pq = Path(root) / SLCAL[0], Path(root) / QNATC[0]; require(sha(ps_) == SLCAL[1] and sha(pq) == QNATC[1], "Source of the frozen carrier estimator or of its carrier constant differs from its pinned hash")
    def const(tree, name):
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(x, ast.Name) and x.id == name for x in node.targets):
                return ast.literal_eval(node.value)
        raise ValueError(f"Constant {name} not found")
    ts_ = ast.parse(ps_.read_text()); node = next(x for x in ts_.body if isinstance(x, ast.FunctionDef) and x.name == "carrier_stats")
    ns = dict(np=np, AMP_RULE=const(ts_, "AMP_RULE"), qn=types.SimpleNamespace(F0_HZ=const(ast.parse(pq.read_text()), "F0_HZ"))); exec(compile(ast.Module([node], type_ignores=[]), str(ps_), "exec"), ns)
    require(ns["AMP_RULE"] == AMP_RULE and ns["qn"].F0_HZ == F0_HZ, "Constants of the frozen carrier estimator differ from those of this report"); return ns["carrier_stats"]


def worker_form_upper(aU, cU, t, wins, cs):
    """The upper-carrier rows of a sidecar as the worker's rule gives them for given demodulates: the frozen carrier estimator referred to
    F_UPPER_HZ, the envelope statistics, the slips and the locking, with unavailable values as nulls. Used by the witnesses only: it
    must reproduce the rows of every saved sidecar, and it supplies the rows of the altered copies that must be admitted."""
    sh = F_UPPER_HZ - F0_HZ; rows = []
    with np.errstate(all="ignore"):
        for win in wins:
            a = cs(aU, t, win); c = cs(cU, t, win); mk = (t >= win[0]) & (t < win[1]); A_ = aU[:, mk]; C_ = cU[:, mk]; amp = np.abs(A_); ampc = np.abs(C_); ok = np.all(amp > 0, 1) & np.all(ampc > 0, 1)
            z = np.array([np.mean((A_[i] / amp[i]) * np.conj(C_[i] / ampc[i])) if ok[i] else complex(float("nan"), float("nan")) for i in range(A_.shape[0])])
            rows.append(clean(dict(window=[float(win[0]), float(win[1])], n=int(mk.sum()), rate_f_hz=a["f"] + sh, rate_f_slope_hz=a["f_slope"] + sh, rate_low_fraction=a["low_frac"], rate_reliable=a["reliable"], envelope_mean=amp.mean(1),
                                   envelope_cv=amp.std(1) / amp.mean(1), slips=np.sum(np.abs(np.angle(A_[:, 1:] * np.conj(A_[:, :-1]))) > np.pi / 2, axis=1), incoming_f_hz=c["f"] + sh, incoming_low_fraction=c["low_frac"],
                                   incoming_reliable=c["reliable"], incoming_envelope_mean=ampc.mean(1), locking_plv=np.abs(z), locking_lag_rad=np.angle(z))))
    return rows


def carrier_rule_witness():
    """Pure-function tests, without any model trajectory: spectra_stats on zero, weak and invalid demodulates against the frozen estimator
    r1_slcal.carrier_stats (validity, low-amplitude fraction, reliability and frequency of both the rate and the incoming role), its
    line statistics on zero and weak densities, and the availability-aware comparisons at zero and at unavailable values."""
    cs = frozen_carrier_stats(); n = 400; dtt = 0.05; t = np.arange(n) * dtt; win = (0.975, 19.025); idx = np.arange(n); tone = 0.3 * np.exp(2j * np.pi * 0.5 * t); f = SPEC_STORE_HZ[0] + np.arange(int(round((SPEC_STORE_HZ[1] - SPEC_STORE_HZ[0]) * SPEC_SEG_S)) + 1) / SPEC_SEG_S
    nanv = tone.copy(); nanv[100] = complex(float("nan"), 0.0); infv = tone.copy(); infv[100] = complex(float("inf"), 0.0)
    cases = dict(tone=tone, zero=np.zeros(n, complex), weak_tone=1e-12 * tone, increment_underflows=1e-200 * tone, deep_amplitude_nulls=np.abs(np.cos(2 * np.pi * 0.05 * t)) * tone, zero_increment=np.where(idx % 2 == 0, 1.0 + 0j, 1j),
                 zero_in_most_samples=np.where(idx % 5 < 3, 0j, tone), zero_in_one_sample=np.where(idx == 100, 0j, tone), nonfinite_nan=nanv, nonfinite_inf=infv)
    psd = np.zeros((1, 4, f.size)); psd[0, 1] = 1e-300; psd[0, 2] = 1e-6 + np.exp(-0.5 * ((f - 74.5) / 0.2) ** 2); psd[0, 3] = 1e-6 + np.exp(-0.5 * ((f - 80.0) / 0.5) ** 2); rows = {}; sh = F_UPPER_HZ - F0_HZ
    same = lambda x, y, tol: bool((not np.isfinite(x) and not np.isfinite(y)) or (np.isfinite(x) and np.isfinite(y) and abs(x - y) <= tol))
    with np.errstate(all="ignore"):
        for name, a in cases.items():
            for wname, wn in (("window", win), ("empty_window", (100.0, 110.0))):
                A = dict(t=t, aU=a[None, :], cU=a[None, :], f=f, psd_r=psd, psd_C=psd); M = spectra_stats(A, [wn])["upper"][0]; F = cs(a[None, :], t, wn)
                fz = dict(f_hz=float(F["f"][0] + sh), low_fraction=float(F["low_frac"][0]), reliable=bool(F["reliable"][0]), valid=bool(F["valid"][0]))
                ok = bool(same(M["rate_f_hz"], fz["f_hz"], F_ATOL_HZ) and same(M["low_fraction"], fz["low_fraction"], 0.0) and M["reliable"] is fz["reliable"] and M["valid"] is fz["valid"]
                          and same(M["incoming_f_hz"], fz["f_hz"], F_ATOL_HZ) and same(M["incoming_low_fraction"], fz["low_fraction"], 0.0) and M["incoming_reliable"] is fz["reliable"] and M["incoming_valid"] is fz["valid"])
                if wname == "window" or name == "tone":
                    rows[name if wname == "window" else "tone_in_an_empty_window"] = dict(frozen=clean(fz), report=clean({k: M[k] for k in ("rate_f_hz", "low_fraction", "reliable", "valid", "envelope_mean", "envelope_cv", "slips", "locking_plv", "locking_lag_rad")}),
                                                                                          incoming_role_equal=bool(same(M["incoming_f_hz"], M["rate_f_hz"], 0.0) and M["incoming_reliable"] is M["reliable"]), equal=ok)
        L = spectra_stats(dict(t=t, aU=tone[None, :], cU=tone[None, :], f=f, psd_r=psd, psd_C=psd), [win])["lines"]["rate"]["upper"][0]
    dens = dict(zero=dict(band_power=float(L["band_power"][0]), line_power=float(L["line_power"][0]), prominence_available=bool(np.isfinite(L["prominence"][0])), at_band_edge=bool(L["at_band_edge"][0])),
                weak_flat=dict(band_power=float(L["band_power"][1]), line_power=float(L["line_power"][1]), prominence=float(L["prominence"][1]), at_band_edge=bool(L["at_band_edge"][1])),
                line_at_74p5=dict(f_hz=float(L["f_hz"][2]), prominence=float(L["prominence"][2]), at_band_edge=bool(L["at_band_edge"][2])), largest_bin_at_the_band_edge=dict(f_hz=float(L["f_hz"][3]), at_band_edge=bool(L["at_band_edge"][3])))
    dens_ok = bool(dens["zero"]["band_power"] == 0.0 and dens["zero"]["line_power"] == 0.0 and not dens["zero"]["prominence_available"] and dens["zero"]["at_band_edge"] and dens["weak_flat"]["prominence"] == 1.0
                   and abs(dens["line_at_74p5"]["f_hz"] - 74.5) <= 1.0 / SPEC_SEG_S and dens["line_at_74p5"]["prominence"] >= PROM_MIN and not dens["line_at_74p5"]["at_band_edge"] and dens["largest_bin_at_the_band_edge"]["at_band_edge"])
    def refused(fn):
        try:
            fn()
        except ValueError as e:
            return str(e)[:90]
        return None
    cmp_ = dict(equal_zeros=agree(0.0, 0.0, "witness value"), unavailable_on_both_sides=agree(None, float("nan"), "witness value"), equal_zeros_absolute=agree(0.0, 0.0, "witness value", PLV_ATOL),
                arrays_of_zeros_and_unavailable=agree_arr([0.0, None, 1.0], np.array([0.0, np.nan, 1.0]), "witness array"), sidecar_unavailable_only=refused(lambda: agree(None, 1.0, "witness value")),
                recomputation_unavailable_only=refused(lambda: agree(1.0, float("nan"), "witness value")), values_differ=refused(lambda: agree(1.0, 1.0 + 1e-6, "witness value")),
                zero_against_nonzero=refused(lambda: agree(0.0, 1e-30, "witness value")), array_availability_differs=refused(lambda: agree_arr([0.0, None], np.array([0.0, 0.0]), "witness array")))
    cmp_ok = bool(cmp_["equal_zeros"] == 0.0 and cmp_["unavailable_on_both_sides"] is None and cmp_["equal_zeros_absolute"] == 0.0 and cmp_["arrays_of_zeros_and_unavailable"] == 0.0
                  and all(cmp_[k] for k in ("sidecar_unavailable_only", "recomputation_unavailable_only", "values_differ", "zero_against_nonzero", "array_availability_differs")))
    require(all(r["equal"] for r in rows.values()) and dens_ok and cmp_ok, "Carrier rule of this report differs from the frozen estimator, or a zero or unavailable value is mishandled")
    return dict(frozen_estimator=dict(source=SLCAL[0], sha256=SLCAL[1], carrier_constant_source=QNATC[0], carrier_constant_sha256=QNATC[1], amp_rule=AMP_RULE, f0_hz=F0_HZ, executed="from its source text; the driver module is not imported"),
                demodulates=rows, densities=dens, comparisons=cmp_, cases=len(rows), all_equal=True,
                scope="pure functions on synthetic arrays; no model trajectory. Each demodulate is given to the rate role and to the incoming role")


# ------------------------------------------------------------------ tonic state, stage inputs, shadow ---------------------------------
def tonic_admission(c, res, done, ref_case, phase):
    """Independent admission of the tonic state of a record (module docstring); returns the measured facts."""
    ton = (c.get("field") or {}).get("tonic"); ts = tonic_state(); dp = ts["dp_per_s"]
    require(isinstance(ton, dict) and ton.get("target") == TARGET and ton.get("p_u_per_s") == ts["p_u_per_s"] and ton.get("dp_per_s") == dp and ton.get("mv_equivalent") == ts["mv_equivalent"] and ton.get("distance_mv") == DISTANCE_MV
            and ton.get("constants") == ts["constants"] and (ton.get("reference") or {}).get("sha256") == REFERENCE["sha256"], "Case does not declare the tonic state U")
    rt = res.get("tonic"); kb = res.get("kernel_boundary"); require(isinstance(rt, dict) and isinstance(kb, dict), "Result carries no tonic record")
    require(rt.get("target") == TARGET and rt.get("dp_per_s") == dp and isinstance(rt.get("p_target_native"), float) and rt["p_target_native"] == ts["p_native_per_s"] and rt.get("p_target") == rt["p_target_native"] + dp == ts["p_u_per_s"]
            and rt.get("others_unchanged") is True, "Worker did not add the declared increment at the target alone")
    require(rt.get("native_p_sha") == rt.get("case_p_sha") == c.get("p_sha") and rt.get("x0_sha") == rt.get("case_x0_sha") == c.get("x0_sha"), "Native input or initial vector of the worker differs from the case hashes")
    require(kb.get("par_target") == rt["p_target"] and kb.get("x0_sha") == c.get("x0_sha") and kb.get("field_target_mv") == c["field"]["u_mv"] and kb.get("filter_init_expected") is True,
            "Kernel did not integrate the declared tonic input, field and accepted initial vector")
    require(done.get("tonic_input_target") == kb["par_target"], "Ledger tonic input differs from the result")
    rton = ((ref_case or {}).get("field") or {}).get("tonic"); require(rton == (None if phase == "base" else ton), "Tonic state of the reference differs from the design of the phase")
    return dict(target=TARGET, p_target_native=rt["p_target_native"], dp_per_s=dp, p_target=rt["p_target"], p_u_per_s=ts["p_u_per_s"], mv_equivalent=ts["mv_equivalent"], kernel_par_target=kb["par_target"], x0_sha=kb["x0_sha"],
                reference_tonic=(None if rton is None else rton["dp_per_s"]))


def python_chunk(x, par, ts, dt, G, port, gain, v):
    """One chunk of the target in plain Python floats: classical RK4 of the NMM1 node without field, with the retained row sum added at the
    port in each stage. Written from the model equations and nodes.py, in the operation order of the kernel; no worker code."""
    a = [float(z) for z in nodes.NMM1_a]; A = [float(z) for z in nodes.NMM1_A]; C = [float(z) for z in nodes.NMM1_C]; rmax, rs, v2, vv = float(nodes.R_MAX), float(nodes.R_SLOPE), float(nodes.V0_P2), float(nodes.V0_PV)
    h2 = 0.5 * dt; h6 = dt / 6.0; x = [float(z) for z in x]; n = 10; exp = math.exp
    def rhs(y, vin):
        sp = rmax / (1.0 + exp(rs * (v2 - (y[0] + y[2] + y[4] + 0.0)))); sv = rmax / (1.0 + exp(rs * (vv - (y[6] + y[8])))); pre = (sp, sv, par, sp, sv); k = [0.0] * n
        for s in range(5):
            k[2 * s] = y[2 * s + 1] / ts; k[2 * s + 1] = (a[s] * A[s] * C[s] * pre[s] - 2.0 * a[s] * y[2 * s + 1] - a[s] ** 2 * y[2 * s]) / ts
        k[port] += gain * G * vin / ts; return k
    for v0, v1, v2_, v3 in v:
        k1 = rhs(x, v0); k2 = rhs([x[i] + h2 * k1[i] for i in range(n)], v1); k3 = rhs([x[i] + h2 * k2[i] for i in range(n)], v2_); k4 = rhs([x[i] + dt * k3[i] for i in range(n)], v3)
        x = [x[i] + h6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i]) for i in range(n)]
    return np.array(x)


def stage_admission(block, c, res, done, record_npz, all_chunks=True):
    """Independent read-only admission of a baseline's stage inputs (module docstring); returns the measured facts. Every chunk is
    replayed in plain Python; all_chunks=False replays seven chosen chunks (the first two, those at the two ends of the ramp, the
    middle one and the last), for the refusal witnesses."""
    cid = c["id"]; path = Path(block) / "stage" / (cid + ".npz"); side = Path(block) / "stage" / (cid + ".json"); on = c["onset"]; dt = float(c["dt"]); n_total = int(round(on["t_total"] / dt))
    require(((c.get("demod") or {}).get("stage_inputs") or {}).get("retain") is True, "Case does not declare the retention of stage inputs")
    info = res.get("stage_inputs"); require(isinstance(info, dict), "Result carries no stage inputs")
    require(path.is_file() and side.is_file(), "Stage file or its sidecar is missing")
    sd = read_json(side); h = sha(path)
    require(h == info.get("sha256") == sd.get("sha256") == done.get("stage_inputs_sha256"), "Stage file hash differs between file, result, sidecar and ledger")
    require(sha(side) == info.get("sidecar_sha256") == done.get("stage_inputs_sidecar_sha256"), "Stage sidecar differs from the result or the ledger")
    require(info.get("record_npz_sha256") == sd.get("record_npz_sha256") == res.get("npz_sha256") == sha(record_npz), "Stage file is bound to another archive")
    require(path.stat().st_size == info.get("bytes") == sd.get("bytes"), "Stage file size differs")
    require(sd.get("closed_loop_series_sha256") == info.get("closed_loop_series_sha256") and all((sd.get("checks") or {}).get("replay_bitwise", {}).get(k) is True for k in ("raw", "r", "c", "x_end", "fst_end", "fc_end")),
            "Worker self-replay identity absent or failed")
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == set(STAGE_KEYS), "Stage file keys differ"); A = {k: z[k] for k in STAGE_KEYS}
    require(A["v"].shape == (n_total, 5) and str(A["v"].dtype) == "float64" and all(np.all(np.isfinite(A[k])) for k in STAGE_KEYS), "Stage inputs have another shape, type or nonfinite values")
    ch = A["chunks"]; starts = np.round(ch[:, 0] / dt).astype(np.int64); ns = ch[:, 1].astype(np.int64)
    require(starts[0] == 0 and bool(np.all(starts[1:] == np.cumsum(ns)[:-1])) and int(ns.sum()) == n_total and A["x_end"].shape == (ch.shape[0], 10), "Chunk list is not complete and contiguous from t = 0")
    ts, dt_, G, port, gain, t0r, t1r, er = [float(x) for x in A["consts"]]; g3 = float(nodes.NMM1_a[2] * nodes.NMM1_A[2] * nodes.NMM1_C[2])
    require(dt_ == dt and G == float(c["G"]) and int(port) == 5 and gain == g3 and t0r == float(on["shadow_end"]) and t1r == float(on["ramp_end"]), "Kernel constants of the stage file differ from the case")
    par_t = float(A["par_t"][0]); require(par_t == (res.get("tonic") or {}).get("p_target") and float(A["u_t"][0]) == float(c["field"]["u_mv"]) == 0.0, "Tonic input or field of the stage file differs from the record")
    k_ret = int(round(on["t_retain0"] / dt)); post = G * A["v"][k_ret:, 4]; wins = [tuple(w) for w in c["windows"]] + [tuple(c["norm"])]
    with np.load(record_npz, allow_pickle=False) as z:
        require(np.array_equal(z["final"][TARGET], A["x_end"][-1]) and np.array_equal(z["filter_final"][TARGET], A["fst_end"]) and np.array_equal(z["fc_final"][TARGET], A["fc_end"]), "Final target state of the stage file differs from the archive")
        dm = np.asarray(z["delivered_mean"], float)[:, TARGET]
    ddev = [float(abs((par_t + float(post[retained_mask(post.size, dt, lo, hi)].mean())) / float(dm[w]) - 1.0)) for w, (lo, hi) in enumerate(wins)]
    require(max(ddev) <= 1e-9, "Mean delivered input of the archive differs from tonic input plus retained post-step input")
    ep = Path(block) / "demod" / (cid + ".npz")
    with np.load(ep, allow_pickle=False) as z:
        mc = float(z["mean_C"][TARGET])
    cdev = float(abs(float(post.mean()) - mc) / max(1.0, abs(mc))); require(cdev <= 1e-5, "Mean retained post-step input differs from the exported mean incoming signal")
    step_chain = int(np.sum(A["v"][:-1, 4] != A["v"][1:, 0]))                  # both are formed from the same state, and the target's own rate does not enter its row (zero diagonal)
    require(step_chain == 0, "Retained post-step input differs from the first-stage input of the next step")
    n_ch = ch.shape[0]; pick = sorted({0, 1, int(np.searchsorted(ch[:, 0], t0r)) - 1, int(np.searchsorted(ch[:, 0], t0r)), int(np.searchsorted(ch[:, 0], t1r)), n_ch // 2, n_ch - 1} & set(range(n_ch))); rows = []
    pick = list(range(n_ch)) if all_chunks else pick; t_replay = time.time()
    for i in pick:
        k0 = int(starts[i]); x0 = A["x_init"] if i == 0 else A["x_end"][i - 1]; xe = python_chunk(x0, par_t, ts, dt, G, int(port), gain, A["v"][k0:k0 + int(ns[i]), :4].tolist())
        rows.append(dict(chunk=int(i), t_start=float(ch[i, 0]), steps=int(ns[i]), bitwise=bool(np.array_equal(xe, A["x_end"][i])), max_abs=float(np.max(np.abs(xe - A["x_end"][i])))))
    require(all(r["bitwise"] for r in rows), "Independent replay of a chunk differs from the recorded state at its end"); t_replay = time.time() - t_replay
    return dict(file=str(path), sha256=h, bytes=path.stat().st_size, sidecar_sha256=sha(side), steps=int(n_total), chunks=int(n_ch), par_t=par_t, delivered_mean_max_rel_dev=max(ddev), exported_mean_incoming_rel_dev=cdev,
                independent_chunk_replay=(rows if not all_chunks else dict(chunks=len(rows), steps=int(sum(r["steps"] for r in rows)), all_bitwise=True, max_abs=max(r["max_abs"] for r in rows), whole_record=bool(len(rows) == n_ch), seconds=t_replay)),
                independent_chunks_replayed=len(rows), post_step_equals_next_first_stage_at_every_step=True, final_state_bitwise=True, worker_self_replay=sd["checks"]["replay_bitwise"], settling=sd.get("settling"), initial_state=sd.get("initial_state"),
                scope="independent of the worker's check: plain Python floats written from the model equations, chunk by chunk from each recorded chunk-start state; the worker and the runner replay the record in one pass")


def shadow_admission(record_npz, base_npz, res, base_res, done, base_done, shadow_end):
    """Independent admission of the paired shadow identity of an arm with its baseline (module docstring); returns the measured facts."""
    ss = res.get("shadow_state") or {}; bs = base_res.get("shadow_state") or {}
    require(bool(ss.get("chain_sha256")) and ss.get("chain_sha256") == bs.get("chain_sha256") and ss.get("state_sha256") == bs.get("state_sha256") and ss.get("links") == bs.get("links") and ss.get("t") == bs.get("t") == shadow_end,
            "Shadow-state chain of the arm differs from that of its baseline")
    require(done.get("shadow_chain_sha256") == ss["chain_sha256"] == base_done.get("shadow_chain_sha256"), "Ledger shadow chains differ from the results")
    with np.load(record_npz, allow_pickle=False) as a, np.load(base_npz, allow_pickle=False) as b:
        k = int(np.sum(a["onset_t"] <= shadow_end + 1e-9)); eq = {key: bool(np.array_equal(a[key][:k], b[key][:k])) for key in ("onset_t", "onset_rate_mean", "onset_env_mean", "onset_neg", "onset_stage_neg")}
        zero = bool(np.all(a["onset_u"][:k] == 0.0) and np.all(b["onset_u"] == 0.0)); init = bool(np.array_equal(a["filter_init"], b["filter_init"])); after = bool(not np.array_equal(a["onset_rate_mean"][k:], b["onset_rate_mean"][k:]))
    require(k > 0 and all(eq.values()) and zero and init and after, "Archived onset diagnostics of the arm and its baseline differ in the shadow interval, or agree after it")
    return dict(chain_sha256=ss["chain_sha256"], links=ss["links"], t=ss["t"], segments=k, onset_diagnostics_bitwise=eq, field_zero_in_shadow=zero, initial_rates_equal=init, differs_after_onset=after)


def admit_up(phase, block=None, release=None, root=ROOT):
    """r1_tdcsdose_report.admit_dose under the declared assignments with the reference of the phase, then the tonic state, the export, the
    spectral file and the stage inputs (phases of RETAIN_STAGE) or the shadow identity (arm phases) of every admitted record and of
    nothing else. An arm phase first admits the base block under the release of its ledger; its admitted archives are the references."""
    root = Path(root); block = Path(block) if block else root / BLOCK_DIR[phase]; base_adm = None
    if phase != "base":
        bb = root / BLOCK_DIR["base"]; brel = read_json(bb / "ledger.json")["rows"][0].get("release"); base_adm, base_ev = admit_up("base", bb, brel, root)
        natives = {rec["case"]["ic"]: (str(Path(rec["provenance"]["archive"]).resolve().relative_to(root.resolve())), rec["provenance"]["sha256"]) for rec, _ in base_adm}
    else:
        natives = dr.NATIVES
    configure(phase); declared = [(ic, a, u) for ic in ICS for a, u in PHASE_ARMS[phase]]; require(isinstance(release, str) and bool(release.strip()), "Explicit reviewed release required")
    admitted, ev = dr.admit_dose(block, release, root, declared=declared, natives=natives); block = Path(block).resolve(); man = read_json(block / "manifest.json"); require(man.get("phase") == phase, "Manifest belongs to another phase")
    if phase != "base":                                                         # the frozen comparison reads decoded carrier diagnostics from a reference of this record format, which the frozen
        by = {rec["provenance"]["sha256"]: rec for rec, _ in base_adm}           # reference loader does not load; the admitted baseline record of the same archive carries them
        require(all(native["provenance"]["sha256"] in by for _, native in admitted), "Reference of an arm is not an admitted baseline"); admitted = [(record, by[native["provenance"]["sha256"]]) for record, native in admitted]
    done = {r["job"]: r for r in read_json(block / "ledger.json")["rows"] if r.get("kind") == "job_done"}; ids = [rec["case"]["id"] for rec, _ in admitted]
    for folder in ("demod", "spec") + (("stage",) if phase in RETAIN_STAGE else ()):
        for suffix in (".npz", ".json"):
            require({p.stem for p in (block / folder).glob("*" + suffix)} == set(ids), f"Undeclared or missing files in {folder}")
    exports = {}; spectra = {}; tonic = {}; stage = {}; shadow = {}
    for record, native in admitted:
        c = record["case"]; cid = c["id"]; res = read_json(block / "results" / (cid + ".json")); npz = block / "records" / (cid + ".npz")
        tonic[cid] = tonic_admission(c, res, done[cid], native["case"], phase); exports[cid] = export_admission(block, c, res, done[cid], npz); spectra[cid] = spectra_admission(block, c, res, done[cid], npz)
        if phase in RETAIN_STAGE:
            stage[cid] = stage_admission(block, c, res, done[cid], npz)
        if phase != "base":
            bb = root / BLOCK_DIR["base"]; bid = c["native_reference"]["id"]; bdone = {r["job"]: r for r in read_json(bb / "ledger.json")["rows"] if r.get("kind") == "job_done"}[bid]
            shadow[cid] = shadow_admission(npz, bb / "records" / (bid + ".npz"), res, read_json(bb / "results" / (bid + ".json")), done[cid], bdone, c["onset"]["shadow_end"])
    ev = dict(ev, phase=phase, script_sha256=sha(__file__), frozen_report_scripts={f: sha(ROOT / f) for f in FROZEN}, tonic=tonic, diagnostic_exports=exports, spectral_exports=spectra, stage_inputs=stage, paired_shadow_identity=shadow,
              reference=LABELS["reference"][phase], references={k: list(v) for k, v in natives.items()})
    require(ev["frozen_report_scripts"] == FROZEN, "Frozen report scripts differ from their reviewed hashes")
    return admitted, ev


# ------------------------------------------------------------------ covariance terms (r1_tdcsbrk_report.py, textually) -----------------
def covariance_terms(record_npz, native_npz):
    """Exact ISO-band covariance terms of the target's BOLD under the matched native normalization (local component: response to
    270 r_f + p; incoming component: response to C_f), and the split of its FC with the other 81 parcels into the two component terms."""
    with np.load(native_npz, allow_pickle=False) as z:
        nm = z["bold_mu"].copy(); require(bool(np.all(z["bold_status"] == 0)), "Native BOLD normalization unassessed at some parcel")
    with np.load(record_npz, allow_pickle=False) as z:
        require(bool(np.all(z["bold_status"] == 0)), "Record BOLD normalization unassessed at some parcel")
        C = z["bold_component_coef"].copy(); B = z["coef"][2, :, 0].copy(); sc = z["scale"][2, :, 0].copy(); mult = z["bold_mu"] / nm
    require(float(np.linalg.norm(C.sum(0) - B) / np.linalg.norm(B)) < 1e-9, "Component closure failed"); C *= mult[None, None, :, None]
    peers = np.array([i for i in range(C.shape[2]) if i != TARGET]); out = []
    for w in range(C.shape[1]):
        L, I = C[:, w]; LL = sc[w] * np.real(L @ L.conj().T); LC = sc[w] * np.real(L @ I.conj().T); CC = sc[w] * np.real(I @ I.conj().T); K = LL + LC + LC.T + CC
        v = np.diag(K); den = np.sqrt(v[TARGET] * v[peers]); F = K[TARGET, peers] / den; Fl = (LL[TARGET, peers] + LC[TARGET, peers]) / den; Fi = (LC.T[TARGET, peers] + CC[TARGET, peers]) / den
        out.append(dict(window=w + 1, variance=dict(total=float(v[TARGET]), local=float(LL[TARGET, TARGET]), incoming=float(CC[TARGET, TARGET]), local_incoming_cross=float(2 * LC[TARGET, TARGET])),
                        fc=F, fc_local_term=Fl, fc_incoming_term=Fi, fc_mean=float(F.mean()), fc_local_term_mean=float(Fl.mean()), fc_incoming_term_mean=float(Fi.mean())))
    return out


def covariance_contrast(rec, nat):
    return [dict(window=a["window"], variance=a["variance"], native_variance=b["variance"], variance_ratio={k: (a["variance"][k] / b["variance"][k]) if b["variance"][k] > 0 else None for k in ("total", "local", "incoming")},
                 fc_mean=a["fc_mean"], native_fc_mean=b["fc_mean"], fc_mean_change=a["fc_mean"] - b["fc_mean"], fc_local_term_mean_change=a["fc_local_term_mean"] - b["fc_local_term_mean"],
                 fc_incoming_term_mean_change=a["fc_incoming_term_mean"] - b["fc_incoming_term_mean"], fc_r_native=tr.correlation(a["fc"], b["fc"]),
                 scope="same-trajectory algebra under the matched native normalization; exact, not a causal allocation") for a, b in zip(rec, nat)]


# ------------------------------------------------------------------ mean drive, all-parcel means, reference distance, delivered input, settling
def _lr(a, b):
    return float(np.log(a / b)) if (np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0) else None


def mean_drive_terms(record_npz, ref_npz, dp):
    """Mean drive X = 270 r_f + p + C_f of the target against its reference, per window and for the normalization interval, with the
    direct tonic term apart: dp enters p directly (zero for an arm, whose reference carries the same tonic input); the rest is split
    into the local rate term and the mean incoming input. Beside it, a descriptive mean-gain ratio on archived means: the window-mean
    fixed-normalization BOLD over the normalized mean-drive offset (the window-mean drive over the fixed normalization, minus one)."""
    t = TARGET; rows = []; gains = []
    with np.load(record_npz, allow_pickle=False) as z, np.load(ref_npz, allow_pickle=False) as zr:
        mu = float(z["cn_mu"][t]); fixed = bool(zr["bold_status"][t] == 0 and mu == float(zr["bold_mu"][t]))
        for w in range(z["mean_drive"].shape[0]):
            md, mr = float(z["mean_drive"][w, t]), float(zr["mean_drive"][w, t]); dl, dlr = float(z["delivered_mean"][w, t]), float(zr["delivered_mean"][w, t]); row = dict(interval=(f"window {w + 1}" if w < 2 else "normalization interval"))
            row.update(record=md, reference=mr, difference=md - mr, direct_tonic_term=dp, difference_without_tonic_term=md - mr - dp, incoming_mean_change=(dl - dp) - dlr, log_ratio=_lr(md, mr))
            if w < 2:
                dr_ = float(z["rate_window"][w, t, 0]) - float(zr["rate_window"][w, t, 0]); x = md / mu - 1.0; g_ = (float(z["cn_mean"][w, t]) / x) if abs(x) > 1e-12 else None
                row.update(local_rate_term_270_dr=270.0 * dr_, remainder=md - mr - dp - 270.0 * dr_ - ((dl - dp) - dlr), normalized_mean_offset=x, fixed_bold_window_mean=float(z["cn_mean"][w, t]), mean_gain_ratio=g_); gains += [g_] if g_ is not None else []
            rows.append(row)
    return dict(rows=rows, fixed_normalization=mu, fixed_normalization_is_the_reference_mean_drive=fixed, mean_gain_ratios=gains,
                mean_gain_relative_spread=(float((max(gains) - min(gains)) / abs(np.mean(gains))) if len(gains) > 1 else None),
                note="X = 270 r_f + p + C_f: the tonic increment enters the drive directly and is listed apart. local_rate_term_270_dr uses the raw-rate means and incoming_mean_change the mean delivered input less "
                     "the tonic input; remainder is the difference between raw and filtered means. The mean-gain ratio is descriptive: under a fixed normalization the normalized drive has a nonzero mean, which the "
                     "hemodynamic filter meets as a step at the start of the retained record; equal ratios in the two windows bound neither a residual transient nor contamination of the 0.01-0.1 Hz band")


def all_parcel_means(record_npz, ref_npz, p_record, p_reference):
    """Mean rate and mean input of every parcel against the reference, per window: the target's values with its mean incoming input
    (mean delivered input less its tonic input), and the changes of all parcels as per-region arrays with their distribution over the
    other 81 parcels."""
    t = TARGET; rows = []
    with np.load(record_npz, allow_pickle=False) as z, np.load(ref_npz, allow_pickle=False) as zr:
        for w in range(2):
            r, rr = z["rate_window"][w, :, 0], zr["rate_window"][w, :, 0]; d, dref = z["delivered_mean"][w], zr["delivered_mean"][w]; dr_ = r - rr; di = d - dref; io = int(np.argmax(np.abs(np.delete(dr_, t)))); io += int(io >= t)
            rows.append(dict(window=w + 1, target=dict(mean_rate=float(r[t]), reference_mean_rate=float(rr[t]), mean_rate_change=float(dr_[t]), rate_rms=float(z["rate_window"][w, t, 1]), reference_rate_rms=float(zr["rate_window"][w, t, 1]),
                                                       rate_min_max=[float(z["rate_window"][w, t, 2]), float(z["rate_window"][w, t, 3])], mean_input=float(d[t]), reference_mean_input=float(dref[t]), mean_input_change=float(di[t]),
                                                       mean_incoming=float(d[t] - p_record), reference_mean_incoming=float(dref[t] - p_reference)),
                             other_parcels=dict(mean_rate_change=tr.distribution(np.delete(dr_, t)), mean_rate_relative_change=tr.distribution(np.delete(dr_ / rr, t)), mean_input_change=tr.distribution(np.delete(di, t)),
                                                largest_rate_change=dict(parcel=io, change=float(dr_[io]), relative=float(dr_[io] / rr[io]))),
                             per_region=dict(mean_rate=r, reference_mean_rate=rr, mean_rate_change=dr_, mean_input=d, reference_mean_input=dref, mean_input_change=di)))
    return rows


def reference_distance(record_npz, c, ts):
    """Achieved isolated-reference distance of the target per window, in mV-equivalent: (I_H,upper - p_U - C) / g with C the measured mean
    incoming input of the window (mean delivered input less the tonic input), and the same less the applied offset u, which the neural
    plateau identity adds to the effective input as g u. The nominal distance uses the frozen native mean input C_ref."""
    t = TARGET; u = float(c["field"]["u_mv"]); rows = []
    with np.load(record_npz, allow_pickle=False) as z:
        for w in range(2):
            cm = float(z["delivered_mean"][w, t]) - ts["p_u_per_s"]; d = (ts["I_H_upper_per_s"] - ts["p_u_per_s"] - cm) / ts["g_per_mv"]
            rows.append(dict(window=w + 1, mean_incoming_per_s=cm, reference_mean_incoming_per_s=ts["C_ref_per_s"], distance_mv=d, offset_mv=u, distance_with_offset_mv=d - u))
    return dict(rows=rows, nominal_distance_mv=DISTANCE_MV, nominal_distance_with_offset_mv=DISTANCE_MV - u,
                note="distance of the isolated target below its upper Hopf point under the mean input measured in the coupled record; neither the nominal nor the achieved value locates a bifurcation of the coupled network")


def physical_facts(record_npz):
    """Range of the rates against the sigmoid range, read from the archive. The frozen physical gate requires finite states, rates
    inside the sigmoid range, no negative delivered rate and positive delivered minima; the sigmoid bounds the rates by construction,
    so the distance of the target from saturation is reported here and is not gated."""
    t = TARGET; rmax = float(nodes.R_MAX)
    with np.load(record_npz, allow_pickle=False) as z:
        rw = z["rate_window"]
        return dict(sigmoid_range=[0.0, rmax], target_rate_min=float(rw[:, t, 2].min()), target_rate_max=float(rw[:, t, 3].max()), target_rate_max_over_range=float(rw[:, t, 3].max() / rmax), target_mean_rate_over_range=[float(x / rmax) for x in rw[:, t, 0]],
                    all_parcels_rate_min=float(rw[:, :, 2].min()), all_parcels_rate_max=float(rw[:, :, 3].max()), physical_nodes=int(np.sum(z["physical_ok"])), bold_status_nonzero_nodes=int(np.sum(z["bold_status"] != 0)),
                    crossing_carrier_status_target=[int(x) for x in z["carrier_status"][:, t]])


def delivered_identity(record_npz, ref_npz, c, W, dp):
    """Mean delivered input p + C of the record against its reference per window, with the transmitted change G W dr and the tonic term."""
    t = TARGET; G = float(c["G"]); rows = []
    with np.load(record_npz, allow_pickle=False) as z, np.load(ref_npz, allow_pickle=False) as zr:
        for w in range(2):
            d = z["delivered_mean"][w] - zr["delivered_mean"][w]; cross = G * (W @ (z["rate_window"][w, :, 0] - zr["rate_window"][w, :, 0])); e = np.zeros(d.size); e[t] = dp
            rows.append(dict(window=w + 1, target_change=float(d[t]), tonic_term=dp, target_incoming_change=float(d[t] - dp), transmitted_change_target=float(cross[t]), identity_without_tonic_term_max_abs=float(np.max(np.abs(d - cross))),
                             identity_with_tonic_term_max_abs=float(np.max(np.abs(d - cross - e)))))
    return rows


def block_means(t_end, y, width):
    """Means of a per-segment series over consecutive blocks of the given width in seconds."""
    t_end = np.asarray(t_end, float); y = np.asarray(y, float); edges = np.arange(0.0, t_end[-1] + 1e-9, width); out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        mk = (t_end > lo + 1e-9) & (t_end <= hi + 1e-9); out.append(dict(t0=float(lo), t1=float(hi), mean=float(y[mk].mean()) if mk.any() else None))
    return out


def settling(record_npz, c, block, stage_sidecar=None):
    """Block statistics over time, for the assessment of settling: all-parcel means of the filtered rate and of the modal envelope from the
    archived segment diagnostics; the target's gamma envelope and slow rate from the export; and, on a baseline, the target's rate and
    incoming input from the retained inputs over the whole record. Descriptive: no equivalence margin is applied."""
    on = c["onset"]; total = float(on["t_total"]); width = 100.0 if total >= 1000.0 else 20.0; out = dict(block_s=width, shadow_end=on["shadow_end"], ramp_end=on["ramp_end"], windows_abs=on["windows_abs"])
    with np.load(record_npz, allow_pickle=False) as z:
        out["all_parcel_filtered_rate"] = block_means(z["onset_t"], z["onset_rate_mean"], width); out["all_parcel_modal_envelope"] = block_means(z["onset_t"], z["onset_env_mean"], width)
    ep = Path(block) / "demod" / (c["id"] + ".npz")
    if ep.is_file():
        with np.load(ep, allow_pickle=False) as z:
            te = z["t"]; amp = np.abs(z["a"][TARGET]); s = z["s"][TARGET] + float(z["mean_r"][TARGET]); rows = []
            for lo in np.arange(on["t_retain0"], total - 1e-9, width):
                mk = (te >= lo) & (te < lo + width)
                if mk.sum() > 2:
                    rows.append(dict(t0=float(lo), t1=float(lo + width), envelope_mean=float(amp[mk].mean()), envelope_cv=float(amp[mk].std() / amp[mk].mean()), slow_rate_mean=float(s[mk].mean()), slow_rate_sd=float(s[mk].std())))
            out["target_export"] = rows
    if stage_sidecar is not None:
        st = stage_sidecar.get("settling") or {}; out["target_stage_inputs"] = st
        if st.get("t_end"):
            te = np.array(st["t_end"]); rm = np.array(st["rate_mean"]); cm = np.array(st["incoming_mean"]); sh = te <= on["shadow_end"] + 1e-9; late = te > on["windows_abs"][0][0] + 1e-9; half = sh & (te > 0.5 * on["shadow_end"] + 1e-9)
            fit = lambda m, y: (float(np.polyfit(te[m], y[m], 1)[0]) if m.sum() > 2 else None)
            out["target_summary"] = dict(last_shadow_block=dict(t_end=float(te[sh][-1]), rate_mean=float(rm[sh][-1]), incoming_mean=float(cm[sh][-1])) if sh.any() else None,
                                         scored_blocks=dict(rate_mean_min=float(rm[late].min()), rate_mean_max=float(rm[late].max()), incoming_mean_min=float(cm[late].min()), incoming_mean_max=float(cm[late].max())) if late.any() else None,
                                         last_shadow_block_inside_scored_range=(bool(rm[late].min() <= rm[sh][-1] <= rm[late].max()) if (sh.any() and late.any()) else None),
                                         rate_slope_per_s=dict(second_half_of_shadow=fit(half, rm), scored_windows=fit(late, rm)), incoming_slope_per_s=dict(second_half_of_shadow=fit(half, cm), scored_windows=fit(late, cm)),
                                         note="block means of the target's raw rate and incoming input; the range of the scored blocks is descriptive context and not an equivalence margin")
    return out


# ------------------------------------------------------------------ report ------------------------------------------------------------
def build_report(phase, admitted, ev, root=ROOT):
    """The report of an admitted phase: frozen scorer, covariance terms, and the comparisons of the phase (module docstring). Nothing is
    averaged over the two initial conditions here; the frozen dose summary forms an equal-IC mean only under its frozen rule."""
    configure(phase); W = dr.sc_matrix(); out = dict(admission=clean(ev), phase=phase, **dr.score(admitted, W, earlier=False, root=root)); block = Path(ev["block"]); ts = tonic_state(root); dp = ts["dp_per_s"]; extra = {}
    for record, native in admitted:
        c = record["case"]; cid = c["id"]; ra, na = record["provenance"]["archive"], native["provenance"]["archive"]; e = {}
        try:
            e["covariance"] = covariance_contrast(covariance_terms(ra, na), covariance_terms(na, na))
        except ValueError as err:                                               # an unassessed BOLD normalization is an outcome of the record, reported and not floored
            e["covariance"] = []; e["covariance_unavailable"] = str(err)
        e["delivered_input"] = delivered_identity(ra, na, c, W, dp if phase == "base" else 0.0); e["mean_drive"] = mean_drive_terms(ra, na, dp if phase == "base" else 0.0)
        e["all_parcels"] = all_parcel_means(ra, na, ts["p_u_per_s"], ts["p_native_per_s"] if phase == "base" else ts["p_u_per_s"]); e["reference_distance"] = reference_distance(ra, c, ts); e["physical"] = physical_facts(ra)
        e["spectra"] = {k: ev["spectral_exports"][cid][k] for k in ("windows", "tie", "archived_band_consistency", "applicability", "input_applicability", "locking_assessed")}
        sp = block / "stage" / (cid + ".json"); e["settling"] = settling(ra, c, block, read_json(sp) if sp.is_file() else None)
        if phase != "base":
            e["paired_shadow_identity"] = ev["paired_shadow_identity"][cid]
        extra[cid] = e
    for r in out["records"]:
        r.update(extra[r["id"]])
    out["labels"] = LABELS; out["tonic"] = dict(ts, rule="p_U = I_H,upper - g x 2.2 mV - C_ref from nodes.py and the pinned isolated-parcel reference; dp = p_U - p_native", records=ev["tonic"])
    out["spectral_rules"] = spectral_rules()
    out["scope"] = (out["scope"] + " The BOLD endpoint is BOLD fluctuation power in 0.01-0.1 Hz; ISO names the neural band. Reference of this phase: " + LABELS["reference"][phase] + ". "
                    + ("The frozen scorer's incoming rows state the paired difference of p + C with p fixed; here the target's tonic input differs by the increment, which delivered_input and mean_drive report separately. "
                       if phase == "base" else "The arm and its reference share the tonic input. ")
                    + "The tonic state is a high-drive model operating point, not a stimulation dose. The 40.8-Hz carrier quantities and the 25-60 Hz screen of the frozen scorer are legacy quantities in this state: they describe "
                      "the response near 41 Hz and cannot diagnose the loss of the upper cycle. A line of the target at the frequency of an incoming line may be forced; agreement of frequencies does not establish forcing, and "
                      "it does not establish autonomy. "
                    + "The dose summary keeps the frozen rule: an equal-IC mean only when both IC estimates are complete and no regime-review screen is set; the screen keeps its frozen thresholds.")
    return clean(out)


def report_phase(phase, release, block=None, root=ROOT):
    admitted, ev = admit_up(phase, block, release, root); return build_report(phase, admitted, ev, root)


def markdown_report(report):
    def f(x, fmt="+.3f"):
        return "—" if x is None else format(x, fmt)
    def pair(vals, fmt="+.3f"):
        return " / ".join(f(v, fmt) for v in vals)
    ph = report["phase"]; ad = report["admission"]; ref = LABELS["reference"][ph]; name = NAME[ph]; ton = report["tonic"]; recs = sorted(report["records"], key=lambda x: ICS.index(x["ic"]))
    L = [f"# PING+ upper tonic state at target 25: {name}", "", f"Release `{ad['release']}`: {ad['admitted']} of {ad['declared']} declared records admitted; at most {ad['max_concurrent']} concurrent workers. "
         f"Tonic input of the target p_U = {ton['p_u_per_s']:.6f} s⁻¹, an increment of {ton['dp_per_s']:.6f} s⁻¹ over the native input, from p_U = I_H,upper − g × {ton['distance_mv']:g} mV − C_ref.", "", report["scope"], "",
         f"Every entry is window 1 / window 2 of one trajectory against its reference: {ref}. Each row is one initial condition; no value is averaged over the two. Log ratios are natural logarithms; — marks an unresolved "
         "power, never a floored ratio. The regime-review screen is a screen, not a demonstrated transition; its thresholds are the frozen ones.", "",
         "| IC | Record | Neural rate ISO power, log ratio | Complete-drive ISO power, log ratio | BOLD fluctuation power in 0.01–0.1 Hz, mean-drive normalization of the reference, log ratio | the same, own mean-drive normalization | "
         "Rate RMS, log ratio | Mean rate change (%) | 25–60 Hz power ratio (legacy) | 40.8-Hz carrier (Hz, legacy) | Screen |", "|---:|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        w = r["metrics"]["windows"]
        L.append(f"| {r['ic']} | {name} | {pair([v['endpoints']['rate_iso']['log_ratio'] for v in w])} | {pair([v['endpoints']['drive_iso']['log_ratio'] for v in w])} | {pair([v['endpoints']['bold_fixed_iso']['log_ratio'] for v in w])} | "
                 f"{pair([v['endpoints']['bold_own_iso']['log_ratio'] for v in w])} | {pair([v['rate']['target_rms_log_ratio'] for v in w])} | {pair([100 * v['rate']['target_mean_rel'] for v in w], '+.2f')} | "
                 f"{pair([v['regime']['target_gamma_ratio'] for v in w], '.3g')} | {pair([v['regime']['compact_target_f_hz'] for v in w], '.3f')} | {' / '.join('screened' if v['regime']['regime_review_screen'] else 'clear' for v in w)} |")
    L += ["", "Target rate and mean drive X = 270 r_f + p + C_f against the reference, window 1 / window 2. The direct tonic term is the increment that enters p; the difference without it is the change of 270 r_f + C_f.", "",
          "| IC | Mean rate (s⁻¹) | of the reference (s⁻¹) | Largest rate over the sigmoid range | Mean drive (s⁻¹) | of the reference (s⁻¹) | Direct tonic term (s⁻¹) | Difference without it (s⁻¹) | "
          "Mean incoming input (s⁻¹) | Achieved isolated-reference distance (mV) | the same less the offset (mV) |", "|---:|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        a = r["all_parcels"]; m = r["mean_drive"]["rows"][:2]; d = r["reference_distance"]["rows"]
        L.append(f"| {r['ic']} | {pair([x['target']['mean_rate'] for x in a], '.4f')} | {pair([x['target']['reference_mean_rate'] for x in a], '.4f')} | {f(r['physical']['target_rate_max_over_range'], '.3f')} | {pair([x['record'] for x in m], '.2f')} | "
                 f"{pair([x['reference'] for x in m], '.2f')} | {pair([x['direct_tonic_term'] for x in m], '.3f')} | {pair([x['difference_without_tonic_term'] for x in m], '+.2f')} | {pair([x['target']['mean_incoming'] for x in a], '+.3f')} | "
                 f"{pair([x['distance_mv'] for x in d], '.3f')} | {pair([x['distance_with_offset_mv'] for x in d], '.3f')} |")
    L += ["", f"Spectral lines of the target, window 1 / window 2: the largest line of the raw-rate density and of the incoming-input density in the lower band ({LINE_BANDS['lower'][0]:g}–{LINE_BANDS['lower'][1]:g} Hz) and in the upper "
          f"band ({LINE_BANDS['upper'][0]:g}–{LINE_BANDS['upper'][1]:g} Hz). The upper-carrier statistics of the rate ({F_UPPER_HZ:g} Hz, passband {UPPER_PASS_HZ[0]:g}–{UPPER_PASS_HZ[1]:g} Hz) are given only where the upper line of the rate "
          f"lies inside the passband with prominence at least {PROM_MIN:g}; elsewhere they are unavailable. The phase of the incoming input is read only where its own upper line lies inside {INPUT_PASS_HZ[0]:g}–{INPUT_PASS_HZ[1]:g} Hz with "
          f"prominence at least {INPUT_PROM_MIN:g} and its demodulate is reliable by the production carrier rule; the locking of rate to input is given only where both rules hold and is unassessed elsewhere. A line of the target at the "
          "frequency of an incoming line may be forced; agreement of frequencies does not establish forcing, and it does not establish autonomy. The locking value is a phase-consistency statistic and does not establish forcing.", "",
          "| IC | Rate, upper line (Hz) | its prominence | its power (s⁻²) | Rate, lower line (Hz) | its power (s⁻²) | Input, upper line (Hz) | its prominence | its power (s⁻²) | Input, lower line (Hz) | its power (s⁻²) | Rate rule | "
          "Upper carrier of the rate (Hz) | Envelope mean (s⁻¹) | Envelope CV | Phase slips | Input rule | Upper carrier of the input (Hz) | Rate–input locking | Other parcels with an upper line in the passband |",
          "|---:|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        w = r["spectra"]["windows"]; uc = [x["upper_carrier"] for x in w]; g = lambda k, fmt: " / ".join("unavailable" if (u is None or u[k] is None) else f(u[k], fmt) for u in uc)
        L.append(f"| {r['ic']} | {pair([x['rate_upper']['f_hz'] for x in w], '.3f')} | {pair([x['rate_upper']['prominence'] for x in w], '.3g')} | {pair([x['rate_upper']['line_power'] for x in w], '.3g')} | {pair([x['rate_lower']['f_hz'] for x in w], '.3f')} | "
                 f"{pair([x['rate_lower']['line_power'] for x in w], '.3g')} | {pair([x['incoming_upper']['f_hz'] for x in w], '.3f')} | {pair([x['incoming_upper']['prominence'] for x in w], '.3g')} | {pair([x['incoming_upper']['line_power'] for x in w], '.3g')} | "
                 f"{pair([x['incoming_lower']['f_hz'] for x in w], '.3f')} | {pair([x['incoming_lower']['line_power'] for x in w], '.3g')} | {' / '.join(x['label'] for x in w)} | {g('f_hz', '.3f')} | {g('envelope_mean', '.4f')} | {g('envelope_cv', '.3f')} | "
                 f"{g('slips', 'd')} | {' / '.join('applicable' if x['input']['applicable'] else 'not applicable' for x in w)} | {' / '.join(f(x['input']['f_hz'], '.3f') if x['input']['applicable'] else 'unassessed' for x in w)} | "
                 f"{' / '.join(f(x['locking']['plv'], '.3f') if x['locking']['assessed'] else 'unassessed' for x in w)} | {' / '.join(str(x['other_parcels']['with_an_upper_line_in_the_passband']) for x in w)} |")
    L += ["", "Mean rate and mean input of the other 81 parcels against the reference, window 1 / window 2: median and range of the change over those parcels.", "",
          "| IC | Mean rate change, median (s⁻¹) | smallest to largest (s⁻¹) | relative change, median (%) | Mean input change, median (s⁻¹) | smallest to largest (s⁻¹) |", "|---:|---|---|---|---|---|"]
    for r in recs:
        o = [x["other_parcels"] for x in r["all_parcels"]]
        L.append(f"| {r['ic']} | {pair([x['mean_rate_change']['median'] for x in o], '+.5f')} | {' / '.join(f(x['mean_rate_change']['min'], '+.5f') + ' to ' + f(x['mean_rate_change']['max'], '+.5f') for x in o)} | "
                 f"{pair([100 * x['mean_rate_relative_change']['median'] for x in o], '+.3f')} | {pair([x['mean_input_change']['median'] for x in o], '+.4f')} | {' / '.join(f(x['mean_input_change']['min'], '+.4f') + ' to ' + f(x['mean_input_change']['max'], '+.4f') for x in o)} |")
    L += ["", "Settling, as block means over time of the all-parcel filtered rate (archived segment diagnostics): the last block of the shadow interval, the block before the first scored window, and the two scored windows.", "",
          "| IC | Last shadow block | Block before window 1 | Window 1 mean | Window 2 mean |", "|---:|---|---|---|---|"]
    for r in recs:
        s = r["settling"]; b = s["all_parcel_filtered_rate"]; w1, w2 = s["windows_abs"]; pick = lambda t1: next((x["mean"] for x in b if abs(x["t1"] - t1) < 1e-6), None)
        mean_in = lambda lo, hi: (float(np.mean([x["mean"] for x in b if x["t0"] >= lo - 1e-6 and x["t1"] <= hi + 1e-6])) if any(x["t0"] >= lo - 1e-6 and x["t1"] <= hi + 1e-6 for x in b) else None)
        L.append(f"| {r['ic']} | {f(pick(s['shadow_end']), '.5f')} | {f(pick(w1[0]), '.5f')} | {f(mean_in(*w1), '.5f')} | {f(mean_in(*w2), '.5f')} |")
    L += ["", "The JSON retains, for every record and window, the frozen scorer's powers, FC and regime evidence, the covariance terms, the delivered-input identity with the tonic term, the mean drive with its terms, the mean rate "
          "and mean input of every parcel, the spectral lines of every parcel, the block statistics of the target (gamma envelope, slow rate and, on a baseline, raw rate and incoming input from the retained stage inputs over the "
          "whole record), and the identity and checks of every export, spectral file and stage file.", ""]
    return "\n".join(L)


# ------------------------------------------------------------------ witnesses ---------------------------------------------------------
def fixture_records(fix_dir, phase):
    """The frozen record admission, the frozen physical check and this script's tonic, export, spectral, stage and shadow checks on the
    saved fixture records of the worker (real archives, results, exports, spectral files and stage files on the compressed schedule,
    read only, under the pins of fixture.json, which must equal the current sources); the scratch streams of each record with adapters
    against those of its replay through the plain worker, by the hashes the two workers recorded; then the frozen scorer on U against
    the untreated native and on each arm against U, the production report path (build_report and markdown_report) on the admitted
    fixture records of every phase, and refusals of altered copies. The fixture ledger carries exit code and hashes; the other ledger
    fields that the admissions read are taken from the result."""
    fix = Path(fix_dir).resolve(); led = read_json(fix / "ledger.json")["rows"]; fxj = read_json(ROOT / BLOCK_DIR[phase] / "fixture.json"); pins = fxj.get("pins") or {}; ids = fxj["ids"]; recs = []; loaded = {}
    require(fxj.get("pass_all") is True and pins and all(sha(tr.repo_path(k, ROOT)) == v for k, v in pins.items()), "Fixture did not pass or its pins differ from the current sources")
    def row_of(cid):
        row = [r for r in led if r.get("kind") == "job_done" and r.get("job") == cid and r.get("dir") == "."]; require(len(row) == 1, f"Fixture record {cid} is not one accepted record"); return row[0]
    def done_of(cid, res):
        row = row_of(cid); de = res.get("diagnostic_export") or {}; sx = res.get("spectral_export") or {}; sg = res.get("stage_inputs") or {}
        return dict(job=cid, exit_code=row.get("exit_code"), problems=[], npz_sha256=res.get("npz_sha256"), witnesses=res.get("witnesses"), retention=res.get("retention"), diagnostic_export_sha256=row.get("diagnostic_export_sha256"),
                    diagnostic_export_sidecar_sha256=de.get("sidecar_sha256"), spectral_export_sha256=row.get("spectral_export_sha256"), spectral_export_sidecar_sha256=sx.get("sidecar_sha256"),
                    upper_line_applicable=[r_["applicability"]["applicable"] for r_ in (sx.get("target") or [])], stage_inputs_sha256=row.get("stage_inputs_sha256"), stage_inputs_sidecar_sha256=sg.get("sidecar_sha256"),
                    shadow_chain_sha256=row.get("shadow_chain_sha256"), tonic_input_target=(res.get("kernel_boundary") or {}).get("par_target"))
    kinds = [k for k, _, _ in STATES]; ph_of = {k: ph for k, ph, _ in STATES}; spec_ev = {}
    for kind in ["untreated_native"] + kinds:
        for ic in ICS:
            cid = ids[kind][str(ic)]; cp = fix / "cases" / (cid + ".json"); c = read_json(cp); res = read_json(fix / "results" / (cid + ".json")); npz = fix / "records" / (cid + ".npz"); require(res.get("status") == "ok", f"Fixture record {cid} failed")
            dn = done_of(cid, res); rec = tr.load_admitted_record(fix, c, res, dn, dict(job=cid, case_sha=sha(cp)), pins); pp = dr.physical_problems(npz, c, res)
            require(not pp, "Physical or delivery acceptance failed on a fixture record: " + "; ".join(pp)); loaded[(kind, ic)] = (rec, c, res, dn, npz)
            row = dict(id=cid, kind=kind, ic=ic, arm=c["filter"]["arm"], u_mv=c["field"]["u_mv"], tonic=bool((c.get("field") or {}).get("tonic")), frozen_record_admission=True, frozen_physical_check=True, npz_sha256=res.get("npz_sha256"))
            if kind != "untreated_native":
                refkind = "untreated_native" if kind == "U" else "U"; rc_ = loaded[(refkind, ic)][1]
                row["tonic_admission"] = tonic_admission(c, res, dn, rc_, ph_of[kind]); e = export_admission(fix, c, res, dn, npz)
                row.update(export_sha256=e["sha256"], export_bytes=e["bytes"], export_max_dev=e["all_parcel_statistics_max_dev"], target_traces_bitwise=e["target_traces_bitwise"])
                x = spectra_admission(fix, c, res, dn, npz); spec_ev[cid] = x
                row.update(spectra_sha256=x["sha256"], spectra_bytes=x["bytes"], spectra_admission=dict(tie=x["tie"], summary_max_rel_dev=x["summary_max_rel_dev"], archived_band_consistency=x["archived_band_consistency"], applicability=x["applicability"],
                                                                                                      input_applicability=x["input_applicability"], locking_assessed=x["locking_assessed"], upper_carrier_compared=x["upper_carrier_compared"],
                                                                                                      segments=x["segments"], bins=x["bins"], windows=[{k: v for k, v in w_.items() if k != "per_parcel"} for w_ in x["windows"]]))
                if kind == "U":
                    s = stage_admission(fix, c, res, dn, npz)                 # every chunk of the baseline in plain Python
                    row.update(stage_sha256=s["sha256"], stage_bytes=s["bytes"], stage_admission={k: s[k] for k in ("steps", "chunks", "par_t", "delivered_mean_max_rel_dev", "exported_mean_incoming_rel_dev", "independent_chunk_replay", "independent_chunks_replayed", "post_step_equals_next_first_stage_at_every_step", "worker_self_replay")})
                else:
                    b = loaded[("U", ic)]; row["shadow_admission"] = shadow_admission(npz, b[4], res, b[2], dn, b[3], c["onset"]["shadow_end"])
            recs.append(row)
    streams = {}                                                                # every scratch stream of a record with adapters against its replay through the plain worker, by the hashes of the two results
    for kind in kinds:
        for ic in ICS:
            cid = ids[kind][str(ic)]; res = loaded[(kind, ic)][2]; plain = read_json(fix / "plain" / "results" / (cid + ".json")); name = lambda s_: Path(s_["path"]).name.replace(cid + "_", "")
            a = {name(s_): (s_["bytes"], s_["sha256"]) for s_ in res["raw_sources"]}; b = {name(s_): (s_["bytes"], s_["sha256"]) for s_ in plain["raw_sources"]}
            require(plain.get("status") == "ok" and a == b and len(a) >= 5 and res["npz_sha256"] != "" and sha(fix / "plain" / "records" / (cid + ".npz")) == plain["npz_sha256"], f"Scratch streams of {cid} differ between the record with adapters and its plain replay")
            streams[cid] = dict(kind=kind, ic=ic, streams=sorted(a), bytes=sum(v[0] for v in a.values()), equal_with_and_without_adapters=True)
    W = dr.sc_matrix(); scored = []; ts = tonic_state()                          # the frozen scorer on real worker outputs: U against the untreated native, each arm against U
    for kind in kinds:
        refkind = "untreated_native" if kind == "U" else "U"
        for ic in ICS:
            rec, c, res, dn, npz = loaded[(kind, ic)]; refrec = loaded[(refkind, ic)]; native = refrec[0]; tr.fixed_native_view(rec, native)   # the admitted reference record, as in an arm phase
            cr = tr.compare(rec, native, W); m = clean(dr.record_metrics(rec, native, cr, W, float(c["G"]))); di = delivered_identity(npz, refrec[4], c, W, ts["dp_per_s"] if kind == "U" else 0.0)
            st = settling(npz, c, fix, read_json(fix / "stage" / (c["id"] + ".json")) if kind == "U" else None)
            scored.append(dict(kind=kind, ic=ic, reference=refkind, bold_fixed_iso_log_ratio=[w["endpoints"]["bold_fixed_iso"]["log_ratio"] for w in m["windows"]], bold_own_iso_log_ratio=[w["endpoints"]["bold_own_iso"]["log_ratio"] for w in m["windows"]],
                               rate_iso_log_ratio=[w["endpoints"]["rate_iso"]["log_ratio"] for w in m["windows"]], drive_iso_log_ratio=[w["endpoints"]["drive_iso"]["log_ratio"] for w in m["windows"]],
                               target_mean_rel=[w["rate"]["target_mean_rel"] for w in m["windows"]], target_rms_log_ratio=[w["rate"]["target_rms_log_ratio"] for w in m["windows"]], target_gamma_ratio=[w["regime"]["target_gamma_ratio"] for w in m["windows"]],
                               regime_review_screen=[w["regime"]["regime_review_screen"] for w in m["windows"]], compact_target_f_hz=[w["regime"]["compact_target_f_hz"] for w in m["windows"]],
                               frozen_transmission_identity_max_abs=[w["incoming"]["window"]["transmission_identity_max_abs"] for w in m["windows"]], delivered_input=di,
                               mean_drive_log_ratio=m["mean_drive_normalization_interval"]["log_ratio"], settling_blocks=dict(all_parcel=len(st["all_parcel_filtered_rate"]), target_export=len(st.get("target_export") or []), target_summary=st.get("target_summary"))))
            require(max(r_["identity_with_tonic_term_max_abs"] for r_ in di) < 1e-6, "Delivered-input identity with the tonic term failed on a fixture record")
    path = {}                                                                   # the production report path (build_report, markdown_report) on the admitted fixture records of each phase
    for kind, ph, arm in STATES:
        refkind = "untreated_native" if kind == "U" else "U"; adm = [(loaded[(kind, ic)][0], loaded[(refkind, ic)][0]) for ic in ICS]; byid = {r_["id"]: r_ for r_ in recs}
        evl = dict(block=str(fix), release="fixture", admitted=len(adm), declared=len(adm), max_concurrent=2, tonic={rec["case"]["id"]: byid[rec["case"]["id"]]["tonic_admission"] for rec, _ in adm},
                   spectral_exports={rec["case"]["id"]: spec_ev[rec["case"]["id"]] for rec, _ in adm}, paired_shadow_identity={rec["case"]["id"]: byid[rec["case"]["id"]].get("shadow_admission") for rec, _ in adm})
        rp_ = build_report(ph, adm, evl, ROOT); md = markdown_report(rp_); name = NAME[ph]
        require(len(rp_["records"]) == len(ICS) and all(all(k in r_ for k in ("metrics", "comparison", "covariance", "delivered_input", "mean_drive", "all_parcels", "reference_distance", "physical", "spectra", "settling")) for r_ in rp_["records"])
                and [d["arm"] for d in rp_["doses"]] == [arm] and md.count(f"| {name} |") == len(ICS) and "BOLD fluctuation power in 0.01–0.1 Hz" in md and "BOLD ISO" not in md and "Settling" in md and "Spectral lines of the target" in md
                and (ph == "base" or all(r_.get("paired_shadow_identity") for r_ in rp_["records"])), "Report path on the fixture records is incomplete or mislabeled")
        ds = rp_["doses"][0]
        path[ph] = dict(records=[r_["id"] for r_ in rp_["records"]], dose_entry=ds["arm"], regime_screens=ds["regime_screens"], equal_ic_mean={k: v["value"] for k, v in ds["equal_ic_mean"].items()},
                        equal_ic_mean_withheld={k: v["reason"] for k, v in ds["equal_ic_mean"].items() if v["value"] is None}, markdown_lines=len(md.split("\n")), covariance_unavailable=[r_.get("covariance_unavailable") for r_ in rp_["records"]],
                        covariance_total_variance_ratio=[[w["variance_ratio"]["total"] for w in r_["covariance"]] for r_ in rp_["records"]], fc_mean_change=[[w["fc_mean_change"] for w in r_["covariance"]] for r_ in rp_["records"]],
                        records_summary=[dict(ic=r_["ic"], target_mean_rate=[x["target"]["mean_rate"] for x in r_["all_parcels"]], reference_target_mean_rate=[x["target"]["reference_mean_rate"] for x in r_["all_parcels"]],
                                              target_mean_incoming=[x["target"]["mean_incoming"] for x in r_["all_parcels"]], other_parcels_mean_rate_change=[x["other_parcels"]["mean_rate_change"] for x in r_["all_parcels"]],
                                              other_parcels_mean_input_change=[x["other_parcels"]["mean_input_change"] for x in r_["all_parcels"]], mean_drive=r_["mean_drive"]["rows"], mean_gain_ratios=r_["mean_drive"]["mean_gain_ratios"],
                                              reference_distance=r_["reference_distance"], physical=r_["physical"]) for r_ in rp_["records"]])
    configure(phase)
    refused = {}                                                                # refusals of this script's own checks on altered copies of the IC-1402 fixture baseline and arms
    def refuse(name, fn):
        try:
            fn()
        except (ValueError, KeyError, FileNotFoundError) as e:
            refused[name] = f"{type(e).__name__}: {e}"[:200]
        else:
            raise AssertionError(f"Admission accepted: {name}")
    rec, c, res, dn, npz = loaded[("U", 1402)]; cid = c["id"]; nat_c = loaded[("untreated_native", 1402)][1]
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcsup_report_") as tmp:
        t = Path(tmp)
        for d in ("stage", "demod", "spec"):
            (t / d).mkdir()
            for suffix in (".npz", ".json"):
                shutil.copyfile(fix / d / (cid + suffix), t / d / (cid + suffix))
        sp, ss = t / "stage" / (cid + ".npz"), t / "stage" / (cid + ".json"); keep = (sp.read_bytes(), ss.read_bytes())
        with np.load(sp, allow_pickle=False) as z:
            S_ = {k: z[k] for k in z.files}
        def rehash(A):
            np.savez(sp, **A); sd = read_json(ss); sd.update(sha256=sha(sp), bytes=sp.stat().st_size); ss.write_text(json.dumps(sd, indent=1)); r2 = copy.deepcopy(res); r2["stage_inputs"].update(sha256=sd["sha256"], bytes=sd["bytes"], sidecar_sha256=sha(ss))
            return r2, dict(dn, stage_inputs_sha256=sd["sha256"], stage_inputs_sidecar_sha256=sha(ss))
        def altered(name, mut):
            A = {k: v.copy() for k, v in S_.items()}; mut(A); r2, d2 = rehash(A)
            try:
                refuse(name, lambda: stage_admission(t, c, r2, d2, npz, all_chunks=False))
            finally:
                sp.write_bytes(keep[0]); ss.write_bytes(keep[1])
        stage_admission(t, c, res, dn, npz, all_chunks=False); km = S_["v"].shape[0] // 2; i_mid = int(np.searchsorted(np.cumsum(S_["chunks"][:, 1]), km + 1))
        altered("rehashed_stage_input_in_a_replayed_chunk", lambda A: A["v"].__setitem__((km, 2), A["v"][km, 2] * (1 + 1e-6)))
        altered("rehashed_post_step_input", lambda A: A["v"].__setitem__((km, 4), A["v"][km, 4] * (1 + 1e-3)))
        altered("rehashed_tonic_input", lambda A: A.__setitem__("par_t", A["par_t"] * (1 + 1e-9)))
        altered("rehashed_final_state", lambda A: A["x_end"].__setitem__((-1, 0), A["x_end"][-1, 0] + 1e-12))
        altered("rehashed_truncated", lambda A: A.__setitem__("v", A["v"][:-4]))
        altered("rehashed_missing_key", lambda A: A.pop("fc_end"))
        refuse("stage_ledger_hash_differs", lambda: stage_admission(t, c, res, dict(dn, stage_inputs_sha256="0" * 64), npz))
        refuse("result_without_stage_inputs", lambda: stage_admission(t, c, {k: v for k, v in res.items() if k != "stage_inputs"}, dn, npz))
        xp, xs = t / "spec" / (cid + ".npz"), t / "spec" / (cid + ".json"); keepx = (xp.read_bytes(), xs.read_bytes())
        with np.load(xp, allow_pickle=False) as z:
            X_ = {k: z[k] for k in z.files}
        def altered_spec(name, mut=None, side=None, result=None, ledger=None):
            A = {k: v.copy() for k, v in X_.items()}; sd = read_json(xs); r2 = copy.deepcopy(res); d2 = dict(dn)
            try:
                if mut is not None:
                    mut(A); np.savez(xp, **A); sd.update(sha256=sha(xp), bytes=xp.stat().st_size); r2["spectral_export"].update(sha256=sd["sha256"], bytes=sd["bytes"]); d2.update(spectral_export_sha256=sd["sha256"])
                if side is not None:
                    side(sd)
                if mut is not None or side is not None:
                    xs.write_text(json.dumps(sd, indent=1)); r2["spectral_export"]["sidecar_sha256"] = sha(xs); d2["spectral_export_sidecar_sha256"] = sha(xs)
                if result is not None:
                    result(r2)
                if ledger is not None:
                    ledger(d2)
                refuse(name, lambda: spectra_admission(t, c, r2, d2, npz))
            finally:
                xp.write_bytes(keepx[0]); xs.write_bytes(keepx[1])
        spectra_admission(t, c, res, dn, npz); iu = np.flatnonzero((X_["f"] >= LINE_BANDS["upper"][0]) & (X_["f"] <= LINE_BANDS["upper"][1])); il = np.flatnonzero((X_["f"] >= LINE_BANDS["lower"][0]) & (X_["f"] <= LINE_BANDS["lower"][1]))
        kx = int(iu[np.argmax(X_["psd_r"][0, TARGET, iu])]); ky = int(il[np.argmax(X_["psd_C"][1, 3, il])]); k1 = int(np.searchsorted(X_["t"], c["carrier"]["diag_windows_abs"][0][0] + 20.0))
        altered_spec("rehashed_density_at_the_largest_line", mut=lambda A: A["psd_r"].__setitem__((0, TARGET, kx), A["psd_r"][0, TARGET, kx] * 1.001))
        altered_spec("rehashed_density_scaled", mut=lambda A: A.__setitem__("psd_r", A["psd_r"] * (1.0 + 1e-6)))
        altered_spec("rehashed_incoming_density_of_another_parcel", mut=lambda A: A["psd_C"].__setitem__((1, 3, ky), A["psd_C"][1, 3, ky] * 1.001))
        altered_spec("rehashed_upper_demodulate", mut=lambda A: A["aU"].__setitem__((0, k1), A["aU"][0, k1] * 1.001))
        altered_spec("rehashed_time_vector", mut=lambda A: A["t"].__setitem__(5, A["t"][5] + 1e-9))
        altered_spec("rehashed_frequency_grid", mut=lambda A: A.__setitem__("f", A["f"] + 0.01))
        altered_spec("rehashed_missing_key", mut=lambda A: A.pop("cU"))
        altered_spec("sidecar_failed_tie", side=lambda sd: sd["tie"].update(pass_=False), result=lambda r: r["spectral_export"]["tie"].update(pass_=False))
        altered_spec("sidecar_other_declaration", side=lambda sd: sd["declaration"]["applicability"].update(prominence_min=2.0))
        altered_spec("spectra_ledger_hash_differs", ledger=lambda d: d.update(spectral_export_sha256="0" * 64))
        altered_spec("ledger_other_applicability", ledger=lambda d: d.update(upper_line_applicable=[not x for x in dn["upper_line_applicable"]]))
        altered_spec("result_without_spectra", result=lambda r: r.pop("spectral_export"))
        cs = frozen_carrier_stats(); unav = dict(saved_sidecars_reproduced={}, admitted_copies={})   # unavailable carriers: an absent upper line and an undefined demodulate must be admitted and marked, never refused
        unav["saved_records_with_a_window_without_an_upper_line"] = [dict(id=r_["id"], kind=r_["kind"], ic=r_["ic"], applicability=r_["spectra_admission"]["applicability"], input_applicability=r_["spectra_admission"]["input_applicability"],
                                                                         upper_carrier_status=[w_["upper_carrier_status"] for w_ in r_["spectra_admission"]["windows"]], locking_status=[w_["locking"]["status"] for w_ in r_["spectra_admission"]["windows"]],
                                                                         upper_carrier_marked_unavailable=bool(all((w_["upper_carrier"] is None) == (not w_["applicable"]) for w_ in r_["spectra_admission"]["windows"])), admitted=True)
                                                                    for r_ in recs if r_.get("spectra_admission") and not all(r_["spectra_admission"]["applicability"])]
        def spec_of(kind_, ic_):
            c_ = loaded[(kind_, ic_)][1]
            with np.load(fix / "spec" / (c_["id"] + ".npz"), allow_pickle=False) as z:
                return c_, {k: z[k] for k in z.files}, read_json(fix / "spec" / (c_["id"] + ".json"))
        for kind_ in kinds:                                                     # the witness form of the worker's upper-carrier rows must reproduce every saved sidecar
            for ic_ in ICS:
                c_, A_, sd_ = spec_of(kind_, ic_); unav["saved_sidecars_reproduced"][c_["id"]] = bool(worker_form_upper(A_["aU"], A_["cU"], A_["t"], [tuple(w_) for w_ in c_["carrier"]["diag_windows_abs"]], cs) == sd_["summary"]["upper_carrier"])
        require(all(unav["saved_sidecars_reproduced"].values()), "Witness form of the worker's upper-carrier rows differs from a saved sidecar")
        def admitted_copy(name, kind_, mut, lines_of=None):
            """An altered copy of the IC-1402 record of a state, with the sidecar rows that the worker's rule gives for the altered arrays and every hash consistent: it must be admitted."""
            rec_, c_, res_, dn_, npz_ = loaded[(kind_, 1402)]; _, A_, sd_ = spec_of(kind_, 1402); d_ = t / ("copy_" + name); wins_ = [tuple(w_) for w_ in c_["carrier"]["diag_windows_abs"]]
            for sub in ("spec", "demod"):
                (d_ / sub).mkdir(parents=True)
            shutil.copyfile(fix / "demod" / (c_["id"] + ".npz"), d_ / "demod" / (c_["id"] + ".npz")); mut(A_); np.savez(d_ / "spec" / (c_["id"] + ".npz"), **A_); sd_["summary"]["upper_carrier"] = worker_form_upper(A_["aU"], A_["cU"], A_["t"], wins_, cs)
            if lines_of is not None:
                lines_of(sd_["summary"], A_)
            sd_.update(sha256=sha(d_ / "spec" / (c_["id"] + ".npz")), bytes=(d_ / "spec" / (c_["id"] + ".npz")).stat().st_size); (d_ / "spec" / (c_["id"] + ".json")).write_text(json.dumps(sd_, indent=1))
            r2 = copy.deepcopy(res_); r2["spectral_export"].update(sha256=sd_["sha256"], bytes=sd_["bytes"], sidecar_sha256=sha(d_ / "spec" / (c_["id"] + ".json")))
            x_ = spectra_admission(d_, c_, r2, dict(dn_, spectral_export_sha256=sd_["sha256"], spectral_export_sidecar_sha256=r2["spectral_export"]["sidecar_sha256"]), npz_)
            return dict(record=c_["id"], state=kind_, admitted=True, applicability=x_["applicability"], input_applicability=x_["input_applicability"], locking_assessed=x_["locking_assessed"], upper_carrier=[w_["upper_carrier"] for w_ in x_["windows"]],
                        upper_carrier_status=[w_["upper_carrier_status"] for w_ in x_["windows"]], input_status=[w_["input"]["status"] for w_ in x_["windows"]], locking_status=[w_["locking"]["status"] for w_ in x_["windows"]],
                        summary_max_rel_dev=x_["summary_max_rel_dev"], compared=x_["upper_carrier_compared"])
        def zero_demodulates(A_):
            A_["aU"] = np.zeros_like(A_["aU"]); A_["cU"] = np.zeros_like(A_["cU"])
        def zero_densities(A_):
            A_["psd_r"][:, 3, :] = 0.0; A_["psd_C"][:, 3, :] = 0.0
        def zero_lines(S_, A_):                                                 # the line rows of parcel 3 as the worker's rule gives them for a zero density
            for sig_ in ("rate", "incoming"):
                for b_, (lo_, hi_) in LINE_BANDS.items():
                    for L_ in S_["lines"][sig_][b_]:
                        L_["f_hz"][3] = float(A_["f"][np.flatnonzero((A_["f"] >= lo_ - 1e-9) & (A_["f"] <= hi_ + 1e-9))[0]]); L_["peak_density"][3] = 0.0; L_["line_power"][3] = 0.0; L_["band_power"][3] = 0.0; L_["prominence"][3] = None; L_["at_band_edge"][3] = True
        for name, kind_, mut, lf in [(f"zero_demodulates_{k_}", k_, zero_demodulates, None) for k_ in kinds] + [("zero_densities_of_another_parcel_U", "U", zero_densities, zero_lines)]:
            unav["admitted_copies"][name] = clean(admitted_copy(name, kind_, mut, lf))
        zc = [v for k_, v in unav["admitted_copies"].items() if k_.startswith("zero_demodulates")]
        require(all(all(s_.startswith("unavailable") for s_ in v["upper_carrier_status"]) and not any(v["locking_assessed"]) and not any(v["input_applicability"])
                    and all(u is None or (u["valid"] is False and u["f_hz"] is None and u["low_fraction"] is None and u["reliable"] is False) for u in v["upper_carrier"]) for v in zc),
                "A copy with an unavailable carrier was admitted without its upper-carrier diagnostics marked unavailable")
        refuse("case_other_carrier_center", lambda: spectra_admission(t, dict(c, demod=dict(c["demod"], spectra=dict(c["demod"]["spectra"], upper_carrier=dict(c["demod"]["spectra"]["upper_carrier"], f0_hz=70.0)))), res, dn, npz))
    refuse("tonic_other_declared_increment", lambda: tonic_admission(dict(c, field=dict(c["field"], tonic=dict(c["field"]["tonic"], dp_per_s=c["field"]["tonic"]["dp_per_s"] + 1.0))), res, dn, nat_c, "base"))
    refuse("tonic_other_declared_tonic_input", lambda: tonic_admission(dict(c, field=dict(c["field"], tonic=dict(c["field"]["tonic"], p_u_per_s=c["field"]["tonic"]["p_u_per_s"] * (1 + 1e-12)))), res, dn, nat_c, "base"))
    refuse("tonic_result_native_input", lambda: tonic_admission(c, dict(res, kernel_boundary=dict(res["kernel_boundary"], par_target=res["tonic"]["p_target_native"])), dn, nat_c, "base"))
    refuse("tonic_reference_with_tonic_state", lambda: tonic_admission(c, res, dn, c, "base"))
    refuse("tonic_ledger_differs", lambda: tonic_admission(c, res, dict(dn, tonic_input_target=0.0), nat_c, "base"))
    b = loaded[("U", 1402)]
    for kind in kinds[1:]:
        a = loaded[(kind, 1402)]; se = a[1]["onset"]["shadow_end"]
        refuse(f"{kind}_reference_without_tonic_state", lambda: tonic_admission(a[1], a[2], a[3], nat_c, ph_of[kind]))
        refuse(f"{kind}_shadow_chain_differs", lambda: shadow_admission(a[4], b[4], dict(a[2], shadow_state=dict(a[2]["shadow_state"], chain_sha256="0" * 64)), b[2], a[3], b[3], se))
        refuse(f"{kind}_shadow_against_the_untreated_native", lambda: shadow_admission(a[4], loaded[("untreated_native", 1402)][4], a[2], b[2], a[3], b[3], se))
        refuse(f"{kind}_shadow_arm_against_itself", lambda: shadow_admission(a[4], a[4], a[2], b[2], a[3], b[3], se))
    try:
        where = str(fix.relative_to(ROOT))
    except ValueError:
        where = str(fix)
    return dict(status="pass", folder=where, fixture_pins_equal_current_sources=True, records=recs, scratch_streams=streams, frozen_scorer_on_fixture=scored, report_path_on_fixture=path, refusals=refused, unavailable_carriers=unav,
                scope="saved compressed fixture records of the worker, read only; evidence on the report's read path and checks, not on the tonic state: the fixture is one tenth of the production length and its "
                      "numbers are implementation values")


def manifest_admission(block_dir, phase, release="witness-release"):
    """The frozen admission (r1_tdcsdose_report.admit_dose under this script's assignments, the declared table and the references of the
    phase) on copies of the phase's real manifest, queue, checks and fixture, with a ledger of the launcher's shape (opening bound to the
    queue, manifest, pins, report pins and worker count; two starts in queue order; two completions; closing) and no records. Every
    manifest- and ledger-level requirement must pass: the first refusal must be the absent case files, and, once the queued cases are
    written as the launcher writes them, the absent results. No record-level requirement is exercised here."""
    configure(phase); src = Path(block_dir).resolve(); firsts = []; declared = [(ic, a, u) for ic in ICS for a, u in PHASE_ARMS[phase]]
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcsup_manifest_") as tmp:
        b = Path(tmp) / "block"; b.mkdir()
        for n in ("manifest.json", "queue.json", "checks.json", "fixture.json"):
            (b / n).write_bytes((src / n).read_bytes())
        man = read_json(b / "manifest.json"); ids = man["ids"]; qsha = sha(b / "queue.json"); msha = sha(b / "manifest.json"); require(len(ids) == len(declared) and man.get("phase") == phase, "Manifest does not declare the two records of the phase")
        natives = dr.NATIVES if phase == "base" else {c["ic"]: (c["native_reference"]["archive"], c["native_reference"]["npz_sha256"]) for c in read_json(b / "queue.json")["queue"]}
        op = dict(kind="block_open", block=man["block"], release=release, queue_sha=qsha, manifest_sha=msha, pins=man["pins"], report_pins=man["report_pins"], workers=man["runtime"]["workers"])
        st = lambda i: dict(kind="job_start", job=ids[i]); dn = lambda i: dict(kind="job_done", job=ids[i])
        (b / "ledger.json").write_text(json.dumps(dict(rows=[op, st(0), st(1), dn(0), dn(1), dict(kind="block_done", block=man["block"], release=release, stopped=None)])))
        for f in ("cases", "results", "records"):
            (b / f).mkdir()
        for step in ("no case files", "queued cases bound to the release"):
            if step != "no case files":
                for c in read_json(b / "queue.json")["queue"]:
                    (b / "cases" / (c["id"] + ".json")).write_text(json.dumps(dict(c, release=release), indent=1))
            try:
                dr.admit_dose(b, release, ROOT, declared=declared, natives=natives)
            except (ValueError, KeyError, FileNotFoundError) as e:
                firsts.append(f"{type(e).__name__}: {e}")
            else:
                raise AssertionError("Admission accepted a block without records")
    want = ["ValueError: Undeclared or missing cases", "ValueError: Undeclared or missing results"]
    require(firsts == want, f"Frozen admission refused the real manifest, queue or ledger shape: {firsts}")
    try:
        where = str(src.relative_to(ROOT))
    except ValueError:
        where = str(src)
    return dict(status="pass", folder=where, phase=phase, manifest_sha256=msha, queue_sha256=qsha, first_refusals=firsts, workers=man["runtime"]["workers"], ids=ids,
                scope="the phase's real manifest, queue, checks and fixture with a synthetic ledger of the launcher's shape; manifest- and ledger-level requirements only")


def kept_functions():
    """The functions kept from the bracket report and from the deep-tonic report against those sources, read as text and not imported."""
    out = []
    for (rel, h), names in ((BRACKET_REPORT, KEPT), (DEEP_REPORT, KEPT_DEEP)):
        path = ROOT / rel; src = path.read_text(); tree = ast.parse(src); rows = {}
        for nm in names:
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == nm); rows[nm] = bool(ast.get_source_segment(src, node) == inspect.getsource(globals()[nm]).rstrip("\n"))
        require(all(rows.values()) and sha(path) == h, f"A function kept from {rel} differs from its source, or that source changed"); out.append(dict(source=rel, sha256=h, textually_equal=rows))
    return out


def witnesses(phase, fixture_dir=None, block_dir=None):
    """The frozen admission witnesses of r1_tdcsdose_report under this script's assignments, the tonic state recomputed from nodes.py and
    the pinned reference, the functions kept from earlier reports, the pure-function tests of the carrier rule against the frozen
    estimator and, when the folders are given, the admission of the real fixture records and of the phase's real manifest; no simulation."""
    configure(phase)
    out = dict(phase=phase, script_sha256=sha(__file__), frozen_report_scripts={f: sha(ROOT / f) for f in FROZEN}, assignments=dict(BLOCK=dr.BLOCK, REPORT_FILES=list(dr.REPORT_FILES), DOSES=[list(d) for d in dr.DOSES]))
    require(out["frozen_report_scripts"] == FROZEN and dr.BLOCK == BLOCK and tuple(dr.REPORT_FILES) == REPORT_FILES and tuple(dr.DOSES) == tuple(PHASE_ARMS[phase]), "Frozen report scripts or assignments differ")
    out["kept_functions"] = kept_functions()
    out["tonic_state"] = dict(tonic_state(), rule="p_U = I_H,upper - g x 2.2 mV - C_ref with g = a3 / (A3 J3) from nodes.py and I_H,upper, C_ref from the pinned isolated-parcel reference; dp = p_U - p_native",
                              reference=REFERENCE, spectral_rules=spectral_rules())
    out["carrier_rule"] = carrier_rule_witness(); out["frozen_admission_rules"] = dr.admission_witnesses()
    aw = ROOT / "notes/2026-11-27_klaus_tdcsdose" / "report_witness.json"; awd = read_json(aw)
    out["summary_rules_reused"] = dict(file=str(aw.relative_to(ROOT)), sha256=sha(aw), script_sha256=awd.get("script_sha256"), status=awd.get("status"),
                                       note="the IC-estimate, regime-label and cross-IC rules of r1_tdcsdose_report are dose-independent code of the frozen script; its own witnesses name the dose-sweep arms and are not rerun here")
    require(awd.get("status") == "pass" and awd.get("script_sha256") == FROZEN[REPORT_FILES[1]], "Accepted report witnesses missing or run on another script")
    out["fixture_records"] = fixture_records(fixture_dir, phase) if fixture_dir else dict(status="not run", note="pass --fixture-dir to admit the saved fixture records; the launch gate requires it")
    out["manifest_admission"] = manifest_admission(block_dir, phase) if block_dir else dict(status="not run", note="pass --block-dir after the plan is written; the launch gate requires it")
    out["status"] = "pass"; out["scope"] = "Saved accepted records, the saved fixture records of the worker and temporary copies only; no simulations and no evidence on the tonic state."
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--witness", action="store_true"); mode.add_argument("--report", choices=PHASES, metavar="PHASE")
    ap.add_argument("--phase", choices=PHASES); ap.add_argument("--release"); ap.add_argument("--output", type=Path); ap.add_argument("--fixture-dir", type=Path); ap.add_argument("--block-dir", type=Path); args = ap.parse_args()
    if args.report and not args.release:
        ap.error("--report requires an explicit --release")
    if args.witness and not args.phase:
        ap.error("--witness requires --phase")
    result = report_phase(args.report, args.release) if args.report else witnesses(args.phase, args.fixture_dir, args.block_dir)
    text = json.dumps(clean(result), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text)
        if args.report:
            args.output.with_suffix(".md").write_text(markdown_report(result))
    print(text[:3000])
