"""Analysis-only report for the PING+ tonic sweep of target 25 across the gamma cycle of the isolated target (r1_tdcssweep.py): twenty
records without field, ten prescribed coordinates v from both accepted initial conditions. No simulation driver is imported or
executed; the model constants come from nodes.py, the tonic rule from the pinned isolated-parcel reference, and the accepted linear
observer from hemodynamics.py. This file is derived from r1_tdcsup_report.py (1fa94cc1...), whose form it keeps; the export admission
and the covariance terms are those of r1_tdcsbrk_report.py (c6cf569e...), textually.

Admission reuses r1_tdcsdose_report.py (0ad6efe8...) and r1_tdcs_report.py (7c5efece...) unchanged, under three declared assignments
to r1_tdcsdose_report module globals (configure(phase)): BLOCK = "fit_tdcssweep", REPORT_FILES = this script and the two frozen report
scripts, DOSES = the accepted arm "native" without field. admit_dose then admits a complete closed block only, with the declared table
of twenty records in the order of the queue (increasing level, initial condition 1402 then 1401 at each) and the block-N native of
each initial condition as its matched native. Scoring reuses r1_tdcs_report.compare and r1_tdcsdose_report.record_metrics unchanged,
record by record. The frozen dose summary is not called: it is keyed by arm and forms a mean over the two initial conditions, and this
report pools nothing over initial conditions or windows.

Added here, each an implementation independent of the worker's:
    tonic state      the case declares its level v; p_target = p_native + g v is recomputed from nodes.py and the pinned reference; the
                     result records the level, the native target input, the increment and their sum, the input and initial vector the
                     kernel integrated, and the ledger repeats the level and the integrated input; the reference declares no tonic state
    export           export_admission of the bracket report (the all-parcel demodulation against the archive)
    spectra          the admission of the closing-edge report, and for the declared band [25, 90) Hz of every parcel, window and signal:
                     band power, largest bin, frequency of the largest peak, local peak power, prominence, band-edge flag and the
                     availability of the frequency with its reason, recomputed from the stored densities by the declared rule and
                     compared with the sidecar, with the same availability on both sides. A weak, missing or shifted line and a
                     position outside the isolated cycle are outcomes: the record is admitted and the frequency is marked unavailable
    stage inputs     stage_admission of the closing-edge report: every chunk replayed in plain Python floats

Report, per record and window, never pooled over the two initial conditions or the two windows: the prescribed v and p_target, the
measured mean incoming input and the achieved position d = (p_target + C - I_H,lower) / g with the upper reference
(I_H,upper - I_H,lower) / g; mean rate and total rate SD about its mean; the diagnostics of the declared band and of the secondary
line bands for the target, with compact summaries for all parcels; neural-rate and observation-drive power in 0.01-0.1 Hz and BOLD
fluctuation power in 0.01-0.1 Hz under the fixed mean-drive normalization of the matched native and under the record's own, with the
normalization means, the absolute powers and the ratios to native, an unavailable ratio marked and never zero-filled; the
deterministic response of the accepted linear observer to the constant part of the normalized drive on the retained schedule, with
every affected window flagged; the mean drive with its direct tonic term apart, the reference's window means marked unavailable where
the reference archive predates the array mean_drive; settling as block statistics of the target's rate and incoming input from t = 0;
the frozen comparison of each record with its native, which holds the compact FC rows with their validity flags. No FC test is made.
The 40.8-Hz and 74-Hz demodulates, the secondary line bands and the 25-60 Hz screen are kept as the worker and the frozen scorer
produce them; none supplies the primary amplitude or frequency across the sweep and none rejects a record.

Witnesses (--witness --phase sweep): the frozen admission rules under this script's assignments; pure-function tests of the carrier
rule against the frozen estimator r1_slcal.carrier_stats, of the rule of the declared band on synthetic densities, and of the band
power of this report against the accepted estimator network82_auto.spec, each frozen function executed from its source text at its
pinned hash and not imported; the record-level path through the actual older reference files, on the two accepted baselines of the
closing-edge control as stand-ins; with --fixture-dir, the frozen record admission, the frozen physical check and this script's tonic,
export, spectral and stage checks on the saved fixture records, the frozen scorer and the report path on them, the admission of
copies whose carrier or density is zero, and refusals of altered spectral files, stage files and tonic records; with --block-dir,
the frozen admission on the real manifest, queue, checks and fixture with a ledger of the launcher's shape and no records. The launch
gate requires the fixture and the block witnesses.

    ../.venv/bin/python r1_tdcssweep_report.py --witness --phase sweep [--fixture-dir FIXTURE_DIR] [--block-dir BLOCK_DIR] [--output evidence.json] [--fixture-report report.json]
    ../.venv/bin/python r1_tdcssweep_report.py --report sweep --release RELEASE --output report.json
"""
from __future__ import annotations
import argparse, ast, copy, inspect, json, math, shutil, tempfile, time, types
from pathlib import Path
import numpy as np
import nodes                                                                    # model constants only
import hemodynamics as hd                                                       # the accepted linear observer (a pinned kernel source); no simulation driver
import r1_tdcsdose_report as dr
import r1_tdcs_report as tr

ROOT = tr.ROOT; TARGET = tr.TARGET; sha = tr.sha; require = tr.require; read_json = tr.read_json; clean = tr.clean
BLOCK = "fit_tdcssweep"; ICS = (1402, 1401); PHASE_ARMS = dict(sweep=(("native", 0.0),)); PHASES = tuple(PHASE_ARMS); RETAIN_STAGE = ("sweep",)
LEVELS_MV = (-5.0, -2.0, 5.0, 10.0, 20.0, 35.0, 50.0, 65.0, 80.0, 95.0); FIXTURE_LEVELS_MV = (0.0, -5.0, 95.0, 50.0); ALL_LEVELS_MV = tuple(sorted(set(LEVELS_MV) | set(FIXTURE_LEVELS_MV)))   # the levels, as the worker driver declares them
NAME = dict(sweep="tonic sweep across the gamma cycle of the isolated target")
BLOCK_DIR = {p_: f"notes/2026-12-01_klaus_gamma_sweep/{p_}" for p_ in PHASES}
REPORT_FILES = ("manuscript/code/ping/r1_tdcssweep_report.py", "manuscript/code/ping/r1_tdcsdose_report.py", "manuscript/code/ping/r1_tdcs_report.py")
FROZEN = {"manuscript/code/ping/r1_tdcsdose_report.py": "0ad6efe834a101885caa246a34a74116a194ce15ad1364051b4a00b2ed96c9c1", "manuscript/code/ping/r1_tdcs_report.py": "7c5efece4a5b44bf1e604210242c18e43d220f50dc9c37f16726bbfb725ea51a"}
REFERENCE = dict(file="notes/2026-11-28_klaus_tdcs_state/local_cycles.json", sha256="3f75a4da2bdf6b2eec22e9b4e0f46696d1f7e6a2c72709279ef83d97196853d9")   # the isolated-parcel reference of the tonic rule
BRACKET_REPORT = ("manuscript/code/ping/r1_tdcsbrk_report.py", "c6cf569eb70b65ec0ad3f1b9c5754ba73dd8efecc5f203aa4a55a4f8c7191cb0"); KEPT = ("band_power", "export_stats", "export_admission", "covariance_terms", "covariance_contrast")
DEEP_REPORT = ("manuscript/code/ping/r1_tdcsdeep_report.py", "c321532dda29fbb96b5bf2628ae73f02147afeec68e80bbee2182a1755452f87")
KEPT_DEEP = ("retained_mask", "python_chunk", "stage_admission", "delivered_identity", "block_means", "settling")
UP_REPORT = ("manuscript/code/ping/r1_tdcsup_report.py", "1fa94cc15bb519756994dffb54b688d69474c54099cd6b6c3c915ce2f9c14442")
KEPT_UP = ("configure", "retained_mask", "band_power", "export_stats", "export_admission", "carrier_rule", "agree", "agree_arr", "frozen_carrier_stats", "worker_form_upper", "carrier_rule_witness", "python_chunk", "stage_admission", "covariance_terms", "covariance_contrast", "_lr", "all_parcel_means", "physical_facts", "delivered_identity", "block_means", "settling")
EXPORT_KEYS = ("a", "c", "s", "sC", "t", "hA", "hB", "mean_r", "mean_C"); ISO = (0.01, 0.1); STAT_RTOL = 1e-9
SPEC_KEYS = ("f", "psd_r", "psd_C", "nseg", "t", "aU", "cU", "mean_r", "mean_C"); F0_HZ = 40.8; F_UPPER_HZ = 74.0; UPPER_PASS_HZ = (71.0, 77.0); SPEC_SEG_S = 8.0; SPEC_STORE_HZ = (10.0, 130.0)
LINE_BANDS = dict(lower=(35.0, 48.0), upper=(65.0, 80.0)); LINE_HALF_HZ = 0.5; PROM_EXCLUDE_HZ = 1.0; PROM_MIN = 10.0; TIE_RTOL = 1e-12   # the frozen bands and rules, as the worker driver declares them in every case
INPUT_PASS_HZ = (71.0, 77.0); INPUT_PROM_MIN = 10.0; AMP_RULE = 0.01                                                # applicability of the phase of the incoming input; low-amplitude rule of the production carrier estimator
F_ATOL_HZ = 1e-9; LOW_ATOL = 1e-12; PLV_ATOL = 1e-9; LAG_ATOL = 1e-9                                               # absolute tolerances of the recomputation: frequency (Hz), low-amplitude fraction, locking magnitude, locking lag (rad)
SLCAL = ("manuscript/code/ping/r1_slcal.py", "4cb2e2d2552fb2c0b4634bf1c8053da23fa368d581b063c1d7eed8b3e13e74ac"); QNATC = ("manuscript/code/ping/r1_q2natc.py", "12c7b12f94689b4758b0b5fb3a7e64cb614986193041be47c2c8255c9180de8d")
ARCHIVED_BANDS = ((10.0, 25.0), (25.0, 60.0), (60.0, 120.0))                                                       # archived Welch bands inside the stored range: consistency check of the density scale, without a threshold
STAGE_KEYS = ("v", "v_init", "chunks", "x_init", "fst_init", "fc_init", "x_end", "fst_end", "fc_end", "par_t", "u_t", "coef", "consts")
GAMMA_BAND = (25.0, 90.0); GAMMA_PROM_MIN = 10.0; SIGNAL_SCALE = dict(rate=float(nodes.R_MAX), incoming=1.0e4); ZERO_POWER = {k_: (float(np.finfo(float).eps) * v_) ** 2 for k_, v_ in SIGNAL_SCALE.items()}   # the declared band and its numerically zero level, as the worker driver declares them in every case
GAMMA_REASON = dict(nonfinite="nonfinite density", zero="numerically zero: the band power does not exceed the double-precision resolution of the signal", edge="largest bin at an edge of the band",
                    median="prominence unavailable: the median density of the band outside the peak is zero", low=f"prominence below {GAMMA_PROM_MIN:g}")   # the reasons of an unavailable frequency, as the worker driver writes them
OBS_DT = 5e-4; TRANSIENT_FRACTION_MAX = 1e-3                                                                         # storage interval of the observation series (r1_core.STORE_R); a window is flagged where the deterministic transient holds more than this fraction of its BOLD fluctuation power
AUTO = ("manuscript/code/ping/network82_auto.py", "7d81c57a9384ec2a4cc1b5d2468aa4a978ae2d4d4e11acbec0ad9a7f5b14a9c8"); NOISE = ("manuscript/code/ping/noise_compare.py", "2852140d27edf147571254ff3e719382c6f7c9757ce36b4908116b49680716f0")
HEMO = ("manuscript/code/ping/hemodynamics.py", "3a03f07daf80200dd2f0dae240856d4293a50b4273ef71e07d8390179be9ca0a")   # the accepted linear observer, imported; AUTO and NOISE hold the accepted band estimator, executed from source text
UP_BASE = "notes/2026-11-28_klaus_tdcsup/base"                                                                       # the accepted closing-edge baselines: production-schedule records referenced to the block-N natives (witness of the older reference files)
LABELS = dict(rate_iso="target neural rate ISO power, 0.01-0.1 Hz", bold_fixed_iso="target BOLD fluctuation power in 0.01-0.1 Hz, fixed mean-drive normalization of the matched native record",
              bold_own_iso="target BOLD fluctuation power in 0.01-0.1 Hz, own mean-drive normalization", drive_iso="target observation-drive ISO power, 0.01-0.1 Hz",
              reference=dict(sweep="the matched block-N native (no tonic increment, no field): the original native mean-drive normalization"))


def configure(phase):
    """The three declared assignments under which the frozen dose report admits and scores a phase."""
    require(phase in PHASES, "Unknown phase"); dr.BLOCK = BLOCK; dr.REPORT_FILES = REPORT_FILES; dr.DOSES = tuple(PHASE_ARMS[phase])


def level_label(v_mv):
    """Label of a prescribed coordinate, as in the record ids: m or p for its sign and two digits of whole mV-equivalent."""
    v = float(v_mv); require(v == round(v) and abs(v) <= 99.0, "Level has no label"); return ("m" if v < 0 else "p") + f"{abs(int(round(v))):02d}"


def tonic_state(v_mv, root=ROOT):
    """The tonic state of one prescribed coordinate v recomputed from nodes.py and the pinned isolated-parcel reference, which must
    have its pinned hash: g = a3 / (A3 J3), dp = g v, p_target = p_native + dp, the nominal position (p_target + C_ref - I_H,lower) / g
    and the upper reference (I_H,upper - I_H,lower) / g."""
    p = Path(root) / REFERENCE["file"]; require(sha(p) == REFERENCE["sha256"], "Isolated-parcel reference of the tonic rule differs from its pinned hash"); L = read_json(p)
    a3, A3, J3 = float(nodes.NMM1_a[2]), float(nodes.NMM1_A[2]), float(nodes.NMM1_C[2]); g = a3 / (A3 * J3); il, ih = float(L["hopf_inputs_per_s"][0]), float(L["hopf_inputs_per_s"][1]); cref = float(L["native_target"]["mean_incoming_per_s"])
    pn = float(L["native_target"]["tonic_input_per_s"]); v = float(v_mv); dp = g * v; pt = pn + dp
    return dict(g_per_mv=g, I_H_lower_per_s=il, I_H_upper_per_s=ih, C_ref_per_s=cref, p_native_per_s=pn, v_mv=v, dp_per_s=dp, p_target_per_s=pt, nominal_d_mv=(pt + cref - il) / g, upper_reference_mv=(ih - il) / g, constants=dict(a3=a3, A3=A3, J3=J3))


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
                gamma_band_hz=list(GAMMA_BAND), gamma_prominence_min=GAMMA_PROM_MIN, zero_power=dict(ZERO_POWER), signal_scale_per_s=dict(SIGNAL_SCALE),
                gamma_rule="the frequency of the largest peak of the half-open band is assessed only where the band power exceeds the numerically zero level of its signal, the largest bin is interior to the band and its "
                           "prominence is at least the minimum; otherwise the powers are kept and the frequency is unavailable with its reason",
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


def band_rows(f, P, band, zero_power):
    """The declared half-open band of every row of a density, written from the declared rule without the worker's code: band power;
    the largest bin and its centre frequency; the frequency of the largest peak by parabolic interpolation of the log density at that
    bin; the local peak power within LINE_HALF_HZ of it; the prominence of that bin over the median density of the band outside
    PROM_EXCLUDE_HZ; whether it is an edge bin of the band; and the availability of the frequency with the key of its reason
    (GAMMA_REASON), None where the frequency is assessed."""
    df = float(f[1] - f[0]); sel = np.flatnonzero((f >= band[0] - 1e-9) & (f < band[1] - 1e-9)); fs_ = f[sel]; Q = P[:, sel]; R = Q.shape[0]; hw = int(round(LINE_HALF_HZ / df)); nan = float("nan")
    out = dict(band_power=np.full(R, nan), largest_bin_hz=np.full(R, nan), f_hz=np.full(R, nan), peak_power=np.full(R, nan), prominence=np.full(R, nan), at_band_edge=np.zeros(R, bool), assessed=np.zeros(R, bool), reason=[None] * R)
    for i in range(R):
        q = Q[i]
        if not bool(np.all(np.isfinite(q))):
            out["reason"][i] = "nonfinite"; continue
        j = int(np.argmax(q)); k = int(sel[j]); edge = bool(j == 0 or j == q.size - 1); bp = float(q.sum() * df); fi = float(f[k])
        if not edge and min(q[j - 1], q[j], q[j + 1]) > 0:
            a_, b_, c_ = math.log(q[j - 1]), math.log(q[j]), math.log(q[j + 1]); den = a_ - 2.0 * b_ + c_
            if den < 0:
                fi = float(f[k]) + 0.5 * (a_ - c_) / den * df
        rest = q[np.abs(fs_ - f[k]) > PROM_EXCLUDE_HZ + 1e-9]; med = float(np.median(rest)) if rest.size else nan; pm = float(q[j] / med) if med > 0 else nan
        why = "zero" if bp <= zero_power else ("edge" if edge else ("median" if not math.isfinite(pm) else ("low" if pm < GAMMA_PROM_MIN else None)))
        out["band_power"][i] = bp; out["largest_bin_hz"][i] = float(f[k]); out["peak_power"][i] = float(P[i, max(k - hw, 0):k + hw + 1].sum() * df); out["prominence"][i] = pm; out["at_band_edge"][i] = edge
        out["assessed"][i] = why is None; out["reason"][i] = why; out["f_hz"][i] = fi if why is None else nan
    return out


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
    gam = {sig: [band_rows(f, A[key][w], GAMMA_BAND, ZERO_POWER[sig]) for w in range(A[key].shape[0])] for sig, key in (("rate", "psd_r"), ("incoming", "psd_C"))}
    return dict(lines=lines, upper=up, gamma=gam)


def spectra_admission(block, c, res, done, record_npz):
    """Independent read-only admission of a record's spectral file (module docstring); returns the measured facts and, per scoring
    window, the rows the report tabulates. An absent upper line and an unavailable carrier are outcomes of the record: it is admitted,
    and the statistics that the frozen rules do not make applicable are marked unavailable or unassessed and are not compared."""
    cid = c["id"]; path = Path(block) / "spec" / (cid + ".npz"); side = Path(block) / "spec" / (cid + ".json"); N = 82; dt = float(c["dt"]); decl = (c.get("demod") or {}).get("spectra") or {}
    uc = decl.get("upper_carrier") or {}; ps = decl.get("psd") or {}; ln = decl.get("lines") or {}; ap = decl.get("applicability") or {}; ai = ap.get("input") or {}
    require(decl.get("retain") is True and uc.get("f0_hz") == F_UPPER_HZ and uc.get("passband_hz") == list(UPPER_PASS_HZ) and uc.get("nodes") == [TARGET] and ap.get("prominence_min") == PROM_MIN and ap.get("passband_hz") == list(UPPER_PASS_HZ)
            and ai.get("prominence_min") == INPUT_PROM_MIN and ai.get("passband_hz") == list(INPUT_PASS_HZ) and ai.get("low_amplitude_fraction_max") == AMP_RULE and ln.get("bands_hz") == {k: list(v) for k, v in LINE_BANDS.items()}
            and ln.get("line_power_half_width_hz") == LINE_HALF_HZ and ps.get("segment_s") == SPEC_SEG_S and ps.get("stored_hz") == list(SPEC_STORE_HZ) and ps.get("overlap") == 0.5, "Case does not declare the frozen spectral bands and rules")
    gb = decl.get("gamma_band") or {}
    require(gb.get("band_hz") == list(GAMMA_BAND) and gb.get("prominence_min") == GAMMA_PROM_MIN and gb.get("zero_power") == ZERO_POWER and gb.get("signal_scale_per_s") == SIGNAL_SCALE, "Case does not declare the band [25, 90) Hz with its availability rule")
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
    gam = mine["gamma"]; SG = S.get("gamma_band") or {}
    for sig in ("rate", "incoming"):                                            # the diagnostics of the declared band of every parcel: the same availability and the same reason on both sides
        require(len(SG.get(sig) or []) == nw, "Sidecar carries no diagnostics of the declared band")
        for w in range(nw):
            L = SG[sig][w]; M = gam[sig][w]
            for k in ("band_power", "largest_bin_hz", "f_hz", "peak_power", "prominence"):
                note("gamma_" + k, agree_arr(L[k], M[k], f"{k} of the declared band of the {sig} spectrum"))
            require([bool(x) for x in L["at_band_edge"]] == [bool(x) for x in M["at_band_edge"]] and [bool(x) for x in L["assessed"]] == [bool(x) for x in M["assessed"]],
                    "Band-edge or availability flags of the declared band differ between the sidecar and the recomputation")
            require(list(L["reason"]) == [None if r_ is None else GAMMA_REASON[r_] for r_ in M["reason"]], "Reasons of an unavailable frequency of the declared band differ between the sidecar and the recomputation")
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
        for sig in ("rate", "incoming"):
            M = gam[sig][w]; row[f"{sig}_gamma"] = dict(band_power=float(M["band_power"][t]), largest_bin_hz=float(M["largest_bin_hz"][t]), f_hz=(float(M["f_hz"][t]) if M["assessed"][t] else None), peak_power=float(M["peak_power"][t]),
                                                        prominence=float(M["prominence"][t]), at_band_edge=bool(M["at_band_edge"][t]), assessed=bool(M["assessed"][t]), reason=(None if M["reason"][t] is None else GAMMA_REASON[M["reason"][t]]))
        Ml = mine["lines"]["rate"]["lower"][w]
        row["other_parcels"] = dict(with_an_upper_line_in_the_passband=int(sum(1 for i in oth if UPPER_PASS_HZ[0] <= Mu["f_hz"][i] <= UPPER_PASS_HZ[1] and np.isfinite(Mu["prominence"][i]) and Mu["prominence"][i] >= PROM_MIN)),
                                    upper_line_prominence=tr.distribution(Mu["prominence"][oth]), upper_line_power=tr.distribution(Mu["line_power"][oth]), lower_line_hz=tr.distribution(Ml["f_hz"][oth]),
                                    lower_line_prominence=tr.distribution(Ml["prominence"][oth]), lower_line_power=tr.distribution(Ml["line_power"][oth]))
        row["per_parcel"] = dict(rate_lower_hz=Ml["f_hz"], rate_lower_prominence=Ml["prominence"], rate_lower_line_power=Ml["line_power"], rate_upper_hz=Mu["f_hz"], rate_upper_prominence=Mu["prominence"], rate_upper_line_power=Mu["line_power"],
                                 incoming_lower_hz=mine["lines"]["incoming"]["lower"][w]["f_hz"], incoming_lower_line_power=mine["lines"]["incoming"]["lower"][w]["line_power"],
                                 incoming_upper_hz=Mi["f_hz"], incoming_upper_prominence=Mi["prominence"], incoming_upper_line_power=Mi["line_power"])
        Gr = gam["rate"][w]; Gi = gam["incoming"][w]; ga = np.array([i for i in oth if Gr["assessed"][i]], int)
        row["other_parcels"].update(with_an_assessed_frequency_in_the_declared_band=int(ga.size), declared_band_frequency_hz=(tr.distribution(Gr["f_hz"][ga]) if ga.size else None), declared_band_power=tr.distribution(Gr["band_power"][oth]),
                                    reasons_of_unavailable_frequencies=sorted({GAMMA_REASON[Gr["reason"][i]] for i in oth if Gr["reason"][i] is not None}))
        row["per_parcel"].update(rate_gamma_hz=Gr["f_hz"], rate_gamma_band_power=Gr["band_power"], rate_gamma_peak_power=Gr["peak_power"], rate_gamma_prominence=Gr["prominence"], rate_gamma_assessed=Gr["assessed"],
                                 incoming_gamma_hz=Gi["f_hz"], incoming_gamma_band_power=Gi["band_power"], incoming_gamma_peak_power=Gi["peak_power"], incoming_gamma_assessed=Gi["assessed"])
        rows.append(row)
    require(done.get("upper_line_applicable") == app, "Ledger applicability differs from the frozen rule")
    gass = [bool(gam["rate"][w]["assessed"][t]) for w in range(nw)]; require(done.get("gamma_frequency_assessed") == gass, "Ledger availability of the frequency of the declared band differs from the declared rule")
    return dict(file=str(path), sha256=h, bytes=path.stat().st_size, sidecar_sha256=sha(side), bins=int(nf), stored_hz=list(SPEC_STORE_HZ), segments=[int(x) for x in segs], samples=int(n), tie=tie, summary_max_rel_dev=dev, statistics_rtol=STAT_RTOL,
                archived_band_consistency=cons, applicability=app, gamma_assessed=gass, input_applicability=in_app, locking_assessed=lock, upper_carrier_compared=compared, windows=rows, guarded_windows_abs=[list(w) for w in wins],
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


def band_rule_witness():
    """Pure-function tests of band_rows on synthetic densities, without any model trajectory: zero and numerically zero densities, a
    flat one, a weak bump, lines inside the band (at 52 and 61.3 Hz, in the interval that neither fixed passband covers), two lines,
    a line at each edge bin, a line above the band with a tail into it, a line on a floor of exact zeros and a nonfinite density."""
    f = SPEC_STORE_HZ[0] + np.arange(int(round((SPEC_STORE_HZ[1] - SPEC_STORE_HZ[0]) * SPEC_SEG_S)) + 1) / SPEC_SEG_S; df = 1.0 / SPEC_SEG_S; g = lambda f0, a=1.0, s=0.2: a * np.exp(-0.5 * ((f - f0) / s) ** 2); fl = 1e-9
    bad = fl + g(52.0); bad = bad.copy(); bad[int(np.argmin(np.abs(f - 40.0)))] = float("inf")
    cases = dict(zero=(np.zeros(f.size), "zero", None), below_the_zero_level=(np.full(f.size, 1e-40), "zero", None), flat=(np.full(f.size, 1e-6), "edge", None), weak_bump=(1e-6 * (1.0 + 2.0 * g(52.0, 1.0, 0.5)), "low", None),
                 line_52=(fl + g(52.0), None, 52.0), line_61=(fl + g(61.3), None, 61.3), two_lines=(fl + g(48.5, 0.2) + g(64.5), None, 64.5), line_at_the_first_bin=(fl + g(GAMMA_BAND[0]), "edge", None),
                 line_at_the_last_bin=(fl + g(GAMMA_BAND[1] - df), "edge", None), line_above_the_band=(fl + g(95.0, 1.0, 2.0), "edge", None), line_on_exact_zeros=(g(52.0, 1.0, 0.05), "median", None), nonfinite=(bad, "nonfinite", None))
    rows = {}
    with np.errstate(all="ignore"):
        for name, (P, why, f0) in cases.items():
            for sig in ("rate", "incoming"):
                B = band_rows(f, P[None, :], GAMMA_BAND, ZERO_POWER[sig]); sel = (f >= GAMMA_BAND[0] - 1e-9) & (f < GAMMA_BAND[1] - 1e-9); want_bp = float(P[sel].sum() * df) if why != "nonfinite" else float("nan")
                ok = bool(B["reason"][0] == why and bool(B["assessed"][0]) is (why is None) and (math.isfinite(B["f_hz"][0]) is (why is None)) and (why == "nonfinite" or B["band_power"][0] == want_bp)
                          and (f0 is None or abs(B["f_hz"][0] - f0) <= df) and (why is not None or B["prominence"][0] >= GAMMA_PROM_MIN))
                if sig == "rate" or not ok:
                    rows[name if sig == "rate" else name + "_incoming"] = clean(dict(reason=B["reason"][0], assessed=bool(B["assessed"][0]), f_hz=float(B["f_hz"][0]), band_power=float(B["band_power"][0]), peak_power=float(B["peak_power"][0]),
                                                                                    prominence=float(B["prominence"][0]), at_band_edge=bool(B["at_band_edge"][0]), expected_reason=why, expected_hz=f0, ok=ok))
    require(all(r["ok"] for r in rows.values()), "Rule of the declared band is not reproduced on a synthetic density")
    return dict(band_hz=list(GAMMA_BAND), prominence_min=GAMMA_PROM_MIN, zero_power=dict(ZERO_POWER), reasons=dict(GAMMA_REASON), densities=rows, cases=len(rows), all_as_expected=True,
                scope="pure functions on synthetic densities; no model trajectory. The time-domain exercise of the rule on zero, constant, single-tone and two-tone signals is the worker's check gamma_band_rules")


# ------------------------------------------------------------------ tonic state and stage inputs --------------------------------------
def tonic_admission(c, res, done, ref_case, levels=LEVELS_MV):
    """Independent admission of the tonic state of a record (module docstring); returns the measured facts. levels: the list the
    declared level must belong to (the ten production levels; the witnesses on fixture records pass the fixture levels as well)."""
    ton = (c.get("field") or {}).get("tonic"); require(isinstance(ton, dict) and isinstance(ton.get("v_mv"), float) and ton["v_mv"] in levels, "Case does not declare a level of the sweep"); ts = tonic_state(ton["v_mv"]); dp = ts["dp_per_s"]
    require(ton.get("target") == TARGET and ton.get("level") == level_label(ts["v_mv"]) and ton.get("p_target_per_s") == ts["p_target_per_s"] and ton.get("dp_per_s") == dp and ton.get("nominal_d_mv") == ts["nominal_d_mv"]
            and ton.get("upper_reference_mv") == ts["upper_reference_mv"] and ton.get("constants") == ts["constants"] and (ton.get("reference") or {}).get("sha256") == REFERENCE["sha256"], "Case does not declare the tonic state of its level")
    rt = res.get("tonic"); kb = res.get("kernel_boundary"); require(isinstance(rt, dict) and isinstance(kb, dict), "Result carries no tonic record")
    require(rt.get("target") == TARGET and rt.get("v_mv") == ts["v_mv"] and rt.get("dp_per_s") == dp and isinstance(rt.get("p_target_native"), float) and rt["p_target_native"] == ts["p_native_per_s"]
            and rt.get("p_target") == rt["p_target_native"] + dp == ts["p_target_per_s"] and rt.get("others_unchanged") is True, "Worker did not add the increment of the declared level at the target alone")
    require(rt.get("native_p_sha") == rt.get("case_p_sha") == c.get("p_sha") and rt.get("x0_sha") == rt.get("case_x0_sha") == c.get("x0_sha"), "Native input or initial vector of the worker differs from the case hashes")
    require(kb.get("par_target") == rt["p_target"] and kb.get("x0_sha") == c.get("x0_sha") and kb.get("field_target_mv") == c["field"]["u_mv"] == 0.0 and kb.get("filter_init_expected") is True,
            "Kernel did not integrate the declared tonic input, zero field and accepted initial vector")
    require(done.get("tonic_input_target") == kb["par_target"] and done.get("tonic_level_mv") == ts["v_mv"], "Ledger tonic input or level differs from the result")
    require(((ref_case or {}).get("field") or {}).get("tonic") is None, "Reference of a sweep record declares a tonic state")
    return dict(target=TARGET, level=ton["level"], v_mv=ts["v_mv"], p_target_native=rt["p_target_native"], dp_per_s=dp, p_target=rt["p_target"], p_target_per_s=ts["p_target_per_s"], nominal_d_mv=ts["nominal_d_mv"],
                upper_reference_mv=ts["upper_reference_mv"], kernel_par_target=kb["par_target"], x0_sha=kb["x0_sha"])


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


def admit_sweep(phase, block=None, release=None, root=ROOT):
    """r1_tdcsdose_report.admit_dose under the declared assignments, with the declared table of twenty records in the order of the
    queue and the block-N natives as references; then the level, the tonic state, the export, the spectral file and the stage inputs
    of every admitted record and of nothing else."""
    root = Path(root); block = Path(block) if block else root / BLOCK_DIR[phase]; natives = dr.NATIVES
    configure(phase); declared = [(ic, a, u) for _ in LEVELS_MV for ic in ICS for a, u in PHASE_ARMS[phase]]; require(isinstance(release, str) and bool(release.strip()), "Explicit reviewed release required")
    admitted, ev = dr.admit_dose(block, release, root, declared=declared, natives=natives); block = Path(block).resolve(); man = read_json(block / "manifest.json"); require(man.get("phase") == phase, "Manifest belongs to another phase")
    require([(((rec["case"].get("field") or {}).get("tonic") or {}).get("v_mv"), rec["case"]["ic"]) for rec, _ in admitted] == [(v, ic) for v in LEVELS_MV for ic in ICS], "Queued levels differ from the declared levels in increasing order")
    done = {r["job"]: r for r in read_json(block / "ledger.json")["rows"] if r.get("kind") == "job_done"}; ids = [rec["case"]["id"] for rec, _ in admitted]
    for folder in ("demod", "spec") + (("stage",) if phase in RETAIN_STAGE else ()):
        for suffix in (".npz", ".json"):
            require({p.stem for p in (block / folder).glob("*" + suffix)} == set(ids), f"Undeclared or missing files in {folder}")
    exports = {}; spectra = {}; tonic = {}; stage = {}
    for record, native in admitted:
        c = record["case"]; cid = c["id"]; res = read_json(block / "results" / (cid + ".json")); npz = block / "records" / (cid + ".npz")
        tonic[cid] = tonic_admission(c, res, done[cid], native["case"]); exports[cid] = export_admission(block, c, res, done[cid], npz); spectra[cid] = spectra_admission(block, c, res, done[cid], npz)
        if phase in RETAIN_STAGE:
            stage[cid] = stage_admission(block, c, res, done[cid], npz)
    ev = dict(ev, phase=phase, script_sha256=sha(__file__), frozen_report_scripts={f: sha(ROOT / f) for f in FROZEN}, tonic=tonic, diagnostic_exports=exports, spectral_exports=spectra, stage_inputs=stage,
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
    direct tonic term apart: dp enters p directly; the rest is split into the local rate term and the mean incoming input. Beside it,
    a descriptive mean-gain ratio on archived means: the window-mean fixed-normalization BOLD over the normalized mean-drive offset.
    The accepted block-N native archives predate the array mean_drive. Where the reference archive lacks it, every entry that needs
    the reference's mean drive of a scoring window is None and is never inferred; the reference of the normalization interval is then
    its bold_mu, which is that mean by construction, and it is used only where the record's own bold_mu equals the record's mean drive
    of that interval bitwise."""
    t = TARGET; rows = []; gains = []
    with np.load(record_npz, allow_pickle=False) as z, np.load(ref_npz, allow_pickle=False) as zr:
        has = "mean_drive" in zr.files; mu = float(z["cn_mu"][t]); ref_ok = bool(zr["bold_status"][t] == 0); fixed = bool(ref_ok and mu == float(zr["bold_mu"][t])); n = z["mean_drive"].shape[0]
        own = bool(z["bold_status"][t] == 0 and float(z["bold_mu"][t]) == float(z["mean_drive"][n - 1, t]))
        for w in range(n):
            md = float(z["mean_drive"][w, t]); dl, dlr = float(z["delivered_mean"][w, t]), float(zr["delivered_mean"][w, t])
            mr = float(zr["mean_drive"][w, t]) if has else (float(zr["bold_mu"][t]) if (w == n - 1 and ref_ok and own) else None)
            row = dict(interval=(f"window {w + 1}" if w < n - 1 else "normalization interval"), record=md, reference=mr, difference=(None if mr is None else md - mr), direct_tonic_term=dp,
                       difference_without_tonic_term=(None if mr is None else md - mr - dp), incoming_mean_change=(dl - dp) - dlr, log_ratio=(None if mr is None else _lr(md, mr)))
            if w < n - 1:
                dr_ = float(z["rate_window"][w, t, 0]) - float(zr["rate_window"][w, t, 0]); x = md / mu - 1.0; g_ = (float(z["cn_mean"][w, t]) / x) if abs(x) > 1e-12 else None
                row.update(local_rate_term_270_dr=270.0 * dr_, remainder=(None if mr is None else md - mr - dp - 270.0 * dr_ - ((dl - dp) - dlr)), normalized_mean_offset=x, fixed_bold_window_mean=float(z["cn_mean"][w, t]), mean_gain_ratio=g_)
                gains += [g_] if g_ is not None else []
            rows.append(row)
    return dict(rows=rows, fixed_normalization=mu, fixed_normalization_is_the_reference_mean_drive=fixed, reference_archive_has_window_mean_drive=has, record_bold_mu_equals_its_mean_drive_of_the_normalization_interval=own,
                mean_gain_ratios=gains, mean_gain_relative_spread=(float((max(gains) - min(gains)) / abs(np.mean(gains))) if len(gains) > 1 else None),
                reference_window_mean_drive=(None if has else "unavailable: the reference archive predates the array mean_drive; the reference of the normalization interval is its bold_mu"),
                note="X = 270 r_f + p + C_f: the tonic increment enters the drive directly and is listed apart. local_rate_term_270_dr uses the raw-rate means and incoming_mean_change the mean delivered input less "
                     "the tonic input; remainder is the difference between raw and filtered means. Where the reference archive carries no window-mean drive, the reference, the difference, the difference without the "
                     "tonic term, the log ratio and the remainder of a scoring window are unavailable. The mean-gain ratio is descriptive: under a fixed normalization the normalized drive has a nonzero mean, which "
                     "the hemodynamic filter meets as a step at the start of the retained record; equal ratios in the two windows bound neither a residual transient nor contamination of the 0.01-0.1 Hz band, which "
                     "hemodynamic_transient quantifies")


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


def position(record_npz, ts):
    """Achieved position of the target on the isolated reference per window, in mV-equivalent: d = (p_target + C - I_H,lower) / g with
    C the mean incoming input measured in the window (mean delivered input of the archive less the tonic input). The nominal position
    uses the frozen native mean input C_ref; the upper reference is (I_H,upper - I_H,lower) / g."""
    t = TARGET; rows = []
    with np.load(record_npz, allow_pickle=False) as z:
        for w in range(2):
            cm = float(z["delivered_mean"][w, t]) - ts["p_target_per_s"]; d = (ts["p_target_per_s"] + cm - ts["I_H_lower_per_s"]) / ts["g_per_mv"]
            rows.append(dict(window=w + 1, mean_incoming_per_s=cm, reference_mean_incoming_per_s=ts["C_ref_per_s"], d_mv=d, d_minus_nominal_mv=d - ts["nominal_d_mv"], between_the_isolated_hopf_inputs=bool(0.0 < d < ts["upper_reference_mv"])))
    return dict(rows=rows, v_mv=ts["v_mv"], p_target_per_s=ts["p_target_per_s"], nominal_d_mv=ts["nominal_d_mv"], upper_reference_mv=ts["upper_reference_mv"],
                note="position of the isolated target above its lower Hopf input under the mean input measured in the coupled record; a position outside the interval of the two isolated Hopf inputs is an outcome and "
                     "rejects no record; neither the nominal nor the achieved value locates a bifurcation of the coupled network")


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


def slow_powers(m, record, native):
    """The slow powers of the target per window from the frozen scorer's endpoints (r1_tdcsdose_report.record_metrics): absolute power
    of the record, of the matched native and their ratio for the neural rate, the observation drive, the BOLD under the fixed
    normalization of the native and the BOLD under the record's own; and the two normalization means. A ratio is formed only where
    both powers are resolved by the frozen rule; otherwise it is None with its reason and is never zero-filled."""
    t = TARGET; rows = []
    for w in m["windows"]:
        row = dict(window=w["window"])
        for k in dr.ENDPOINTS:
            x = w["endpoints"][k]; ok = x["log_ratio"] is not None
            row[k] = dict(label=LABELS[k], power=x["target"], native_power=x["native_target"], resolved=x["resolved"], native_resolved=x["native_resolved"], log_ratio=x["log_ratio"], ratio_to_native=(math.exp(x["log_ratio"]) if ok else None),
                          status=("assessed" if ok else "unavailable: " + ("the power of the record is unresolved by the frozen rule" if not x["resolved"] else "the power of the matched native is unresolved by the frozen rule")))
        rows.append(row)
    ok_o = bool(record["bold_status"][t] == 0); ok_n = bool(native["bold_status"][t] == 0); mo = float(record["mu"][t]) if ok_o else None; mn = float(native["mu"][t]) if ok_n else None
    return dict(rows=rows, normalization=dict(fixed_native_mean_drive_per_s=mn, own_mean_drive_per_s=mo, own_over_fixed=((mo / mn) if (ok_o and ok_n) else None),
                                              note="the fixed normalization divides the drive by the mean drive of the matched native over the normalization interval, the own normalization by the record's; a change of "
                                                   "tonic drive changes the observation mean, so the own-normalized BOLD power alone does not describe the change of the neural fluctuation"))


def iso_power(y, dt, band=ISO):
    """Band power of a series in the closed band, written from the rule of the accepted estimator (network82_auto.spec through
    r1_observe.band): the Hann taper 0.5 - 0.5 cos(2 pi k / n) on the mean-removed series, the bins whose centres lie in
    [band[0], band[1]] with a tolerance of 1e-6 bin, and the scale 2 dt / sum(w^2) times the bin width."""
    y = np.asarray(y, float); n = y.size; w = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(n) / n); Y = np.fft.rfft((y - y.mean()) * w); f = np.fft.rfftfreq(n, dt); tol = 1e-6 * (f[1] - f[0])
    sel = (f >= band[0] - tol) & (f <= band[1] + tol); return float(2.0 * dt / np.sum(w ** 2) * (f[1] - f[0]) * np.sum(np.abs(Y[sel]) ** 2))


def frozen_spec(root=ROOT):
    """The accepted estimator network82_auto.spec as a function, executed from its source text at its pinned hash with
    noise_compare.band_bins and the two band constants read from the source texts. Neither module is imported."""
    pa, pn = Path(root) / AUTO[0], Path(root) / NOISE[0]; require(sha(pa) == AUTO[1] and sha(pn) == NOISE[1], "Source of the accepted band estimator differs from its pinned hash")
    ta = ast.parse(pa.read_text()); tn = ast.parse(pn.read_text()); fn = lambda tree, name: next(x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == name)
    bands = next(ast.literal_eval(x.value) for x in ta.body if isinstance(x, ast.Assign) and isinstance(x.targets[0], ast.Tuple) and [getattr(e, "id", None) for e in x.targets[0].elts] == ["BAND", "BAND2"])
    nsn = dict(np=np); exec(compile(ast.Module([fn(tn, "band_bins")], type_ignores=[]), str(pn), "exec"), nsn)
    ns = dict(np=np, BAND=bands[0], BAND2=bands[1], nc=types.SimpleNamespace(band_bins=nsn["band_bins"])); exec(compile(ast.Module([fn(ta, "spec")], type_ignores=[]), str(pa), "exec"), ns)
    require(tuple(bands[0]) == ISO, "Primary band of the accepted estimator differs from the band of this report"); return ns["spec"]


def unit_step(c, cache):
    """Response of the accepted linear observer (hemodynamics.linear_exact, from rest) to a unit step of the normalized drive at the
    start of the retained record, on the storage grid of the observation; per scoring window its band power by iso_power, its largest
    departure from the final value and its departure at the window start. Computed once per schedule."""
    key = (float(c["T"]), tuple(tuple(w) for w in c["windows"]))
    if key not in cache:
        n = int(round(float(c["T"]) / OBS_DT)); y = hd.linear_exact(np.ones(n), OBS_DT); A, B, C = hd.linear_matrices(); gain = float(-C @ np.linalg.solve(A, B)); rows = []
        for lo, hi in c["windows"]:
            yw = y[retained_mask(n, OBS_DT, lo, hi)]; rows.append(dict(seconds_after_the_step=float(lo), power=iso_power(yw, OBS_DT), max_abs_departure=float(np.max(np.abs(yw - gain))), departure_at_window_start=float(yw[0] - gain)))
        cache[key] = dict(dc_gain=gain, slowest_decay_per_s=float(-np.max(np.linalg.eigvals(A).real)), samples=n, storage_interval_s=OBS_DT, rows=rows)
    return cache[key]


def hemodynamic_transient(record_npz, c, sp, cache):
    """The deterministic hemodynamic transient of the changed constant drive on the retained schedule. The observation is the accepted
    linear observer applied from rest to the normalized drive X / mu - 1 of the retained record, so the constant part of that input,
    X_mean / mu - 1 with X_mean the mean drive of the normalization interval, is met as a step at the start of the retained record.
    Under the fixed normalization of the native the step is the relative change of the mean drive; under the record's own it vanishes
    by construction. Per window: the band power of the response to that step (the step squared times the unit-step power), its
    fraction of the BOLD fluctuation power of the record in the same window and normalization, and a flag where the fraction exceeds
    TRANSIENT_FRACTION_MAX. The last entry is the departure of the fixed-normalization power from the own-normalization power rescaled
    by the squared ratio of the two means; the two are exact rescalings of one another only without the transient."""
    t = TARGET; U = unit_step(c, cache); rows = []; nw = len(c["windows"])
    with np.load(record_npz, allow_pickle=False) as z:
        md = float(z["mean_drive"][nw, t]); ok_f = bool(z["cn_status"][t] == 0); ok_o = bool(z["bold_status"][t] == 0); mu_f = float(z["cn_mu"][t]) if ok_f else None; mu_o = float(z["bold_mu"][t]) if ok_o else None
    steps = dict(fixed=((md / mu_f - 1.0) if ok_f else None), own=((md / mu_o - 1.0) if ok_o else None))
    for w, u in enumerate(U["rows"]):
        row = dict(window=w + 1, seconds_after_the_step=u["seconds_after_the_step"]); pw = dict(fixed=sp["rows"][w]["bold_fixed_iso"]["power"], own=sp["rows"][w]["bold_own_iso"]["power"])
        for k in ("fixed", "own"):
            s_ = steps[k]; tp = (s_ ** 2 * u["power"]) if s_ is not None else None; fr = (tp / pw[k]) if (tp is not None and pw[k] is not None and pw[k] > 0) else None
            row[k] = dict(step=s_, transient_power=tp, record_power=pw[k], fraction=fr, largest_departure=(abs(s_) * u["max_abs_departure"] if s_ is not None else None), affected=(None if fr is None else bool(fr > TRANSIENT_FRACTION_MAX)),
                          status=("assessed" if fr is not None else "unassessed: the BOLD fluctuation power of the window is unavailable under this normalization"))
        row["fixed_over_rescaled_own_minus_one"] = (pw["fixed"] / (pw["own"] * (mu_o / mu_f) ** 2) - 1.0) if (pw["fixed"] is not None and pw["own"] is not None and pw["own"] > 0 and ok_f and ok_o) else None
        rows.append(row)
    return dict(rows=rows, unit_step=U, mean_drive_of_the_normalization_interval_per_s=md, fixed_normalization_per_s=mu_f, own_normalization_per_s=mu_o, fraction_max=TRANSIENT_FRACTION_MAX,
                affected_windows=[r_["window"] for r_ in rows if r_["fixed"]["affected"] or r_["own"]["affected"]], unassessed_windows=[r_["window"] for r_ in rows if r_["fixed"]["affected"] is None or r_["own"]["affected"] is None],
                note="mean subtraction and the analysis band remove the constant level of the response, not its decay; equal window means do not show its absence. The transient power is that of the step response alone; "
                     "its cross term with the fluctuation is not bounded by it and is seen in fixed_over_rescaled_own_minus_one")


def estimator_witness():
    """iso_power against the accepted estimator executed from its source text, on synthetic series at the storage interval of the
    observation; and the unit-step response of the accepted linear observer against the gain and the decay rates of its matrices."""
    spec = frozen_spec(); rng = np.random.default_rng(486); n = 400_000; t = (np.arange(n) + 1) * OBS_DT; rows = {}; two = 2.0 * np.pi
    sigs = dict(tone_in_band=np.cos(two * 0.05 * t), tones_at_the_band_limits=np.cos(two * 0.01 * t) + 0.5 * np.cos(two * 0.1 * t + 0.4), tone_above_the_band=np.cos(two * 0.105 * t), white_noise=rng.standard_normal(n), decaying_step=1.0 - np.exp(-t / 3.0))
    for k, y in sigs.items():
        F, _, scale, _ = spec(y, OBS_DT); ref = float(scale * np.sum(np.abs(F) ** 2)); mine = iso_power(y, OBS_DT); rows[k] = dict(accepted=ref, report=mine, relative_difference=(abs(mine / ref - 1.0) if ref > 0 else abs(mine)))
    require(all(r["relative_difference"] <= 1e-12 for r in rows.values()), "Band power of this report differs from the accepted estimator")
    require(sha(ROOT / HEMO[0]) == HEMO[1] and Path(hd.__file__).resolve() == (ROOT / HEMO[0]).resolve(), "The linear observer of this report is not the accepted source at its pinned hash")
    c = dict(T=240.0, windows=[[40.0, 140.0], [140.0, 240.0]]); U = unit_step(c, {}); A, B, C = hd.linear_matrices(); ev = np.linalg.eigvals(A); y = hd.linear_exact(np.ones(int(round(240.0 / OBS_DT))), OBS_DT)
    require(abs(float(y[-1]) - U["dc_gain"]) <= 1e-12 and float(y[0]) == 0.0 and bool(np.all(ev.real < 0)), "Unit-step response of the linear observer does not settle at its gain")
    return dict(band_power=rows, band_hz=list(ISO), accepted_estimator=dict(source=AUTO[0], sha256=AUTO[1], band_rule_source=NOISE[0], band_rule_sha256=NOISE[1], executed="from the source texts; the modules are not imported"),
                linear_observer=dict(source=HEMO[0], sha256=HEMO[1], imported=True, dc_gain=U["dc_gain"], eigenvalues_per_s=[[float(e.real), float(e.imag)] for e in ev], slowest_decay_per_s=U["slowest_decay_per_s"],
                                     unit_step_on_the_fixture_schedule=U, value_at_the_end_minus_gain=float(y[-1]) - U["dc_gain"]),
                scope="pure functions on synthetic series; no model trajectory")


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
    """The report of an admitted block: the frozen comparison and metrics of every record against its matched native
    (r1_tdcs_report.compare, r1_tdcsdose_report.record_metrics) and the comparisons of this block (module docstring). Nothing is
    averaged over the two initial conditions or the two windows and no dose summary is formed."""
    configure(phase); W = dr.sc_matrix(); block = Path(ev["block"]); recs = []; cache = {}
    for record, native in admitted:
        c = record["case"]; cid = c["id"]; ra, na = record["provenance"]["archive"], native["provenance"]["archive"]; ts = tonic_state(c["field"]["tonic"]["v_mv"], root); dp = ts["dp_per_s"]
        cr = tr.compare(record, native, W); m = clean(dr.record_metrics(record, native, cr, W, float(c["G"]))); e = dict(id=cid, arm=c["filter"]["arm"], u_mv=c["field"]["u_mv"], ic=c["ic"], level=c["field"]["tonic"]["level"], v_mv=ts["v_mv"], metrics=m, comparison=cr)
        try:
            e["covariance"] = covariance_contrast(covariance_terms(ra, na), covariance_terms(na, na))
        except ValueError as err:                                               # an unassessed BOLD normalization is an outcome of the record, reported and not floored
            e["covariance"] = []; e["covariance_unavailable"] = str(err)
        e["delivered_input"] = delivered_identity(ra, na, c, W, dp); e["mean_drive"] = mean_drive_terms(ra, na, dp); e["all_parcels"] = all_parcel_means(ra, na, ts["p_target_per_s"], ts["p_native_per_s"])
        e["position"] = position(ra, ts); e["physical"] = physical_facts(ra); e["slow_powers"] = slow_powers(m, record, native); e["transient"] = hemodynamic_transient(ra, c, e["slow_powers"], cache)
        e["spectra"] = {k: ev["spectral_exports"][cid][k] for k in ("windows", "tie", "archived_band_consistency", "applicability", "input_applicability", "locking_assessed", "gamma_assessed")}
        sp = block / "stage" / (cid + ".json"); e["settling"] = settling(ra, c, block, read_json(sp) if sp.is_file() else None); recs.append(e)
    ts0 = tonic_state(0.0, root)
    out = dict(admission=clean(ev), phase=phase, records=recs, labels=LABELS, levels_mv=[r_["v_mv"] for r_ in recs],
               tonic=dict({k: ts0[k] for k in ("g_per_mv", "I_H_lower_per_s", "I_H_upper_per_s", "C_ref_per_s", "p_native_per_s", "upper_reference_mv", "constants")},
                          rule="p_target = p_native + g v with g = a3 / (A3 J3) from nodes.py and p_native from the pinned isolated-parcel reference; d = (p_target + C - I_H,lower) / g with C the mean incoming input of the window",
                          records=ev["tonic"]),
               spectral_rules=spectral_rules(), transient_rule=dict(fraction_max=TRANSIENT_FRACTION_MAX, storage_interval_s=OBS_DT, observer=HEMO[0], observer_sha256=HEMO[1]),
               scope="Each record is compared with the matched block-N native of its initial condition. The two windows are repeated measurements within one trajectory, regions are not independent replicates, and the two "
                     "initial conditions are exploratory consistency checks, not samples for population inference: values are given per initial condition and window, nothing is pooled and no interval is formed. "
                     "The BOLD endpoint is BOLD fluctuation power in 0.01-0.1 Hz; ISO names the neural band. The prescribed coordinate v and the achieved position d describe model operating states, not stimulation "
                     "doses; d places the isolated target above its lower Hopf input under the measured mean input and does not locate a bifurcation of the coupled network. The largest peak of the band [25, 90) Hz is "
                     "not automatically an autonomous carrier or the fundamental frequency, and agreement of mean frequencies establishes neither beating nor locking. The 40.8-Hz and 74-Hz demodulates, the secondary "
                     "line bands and the 25-60 Hz screen are compatibility quantities: none supplies the primary amplitude or frequency across the sweep and none rejects a record. The frozen scorer's incoming rows "
                     "state the paired difference of p + C with p fixed; here the target's tonic input differs by the increment, which delivered_input and mean_drive report separately. The FC rows are those of the "
                     "frozen comparison with their validity flags; no FC test is made.")
    return clean(out)


def report_phase(phase, release, block=None, root=ROOT):
    admitted, ev = admit_sweep(phase, block, release, root); return build_report(phase, admitted, ev, root)


def markdown_report(report):
    def f(x, fmt="+.3f"):
        return "—" if x is None else format(x, fmt)
    def pair(vals, fmt="+.3f"):
        return " / ".join(f(v, fmt) for v in vals)
    def freq(g_):
        return f(g_["f_hz"], ".3f") if g_["assessed"] else "unavailable (" + str(g_["reason"]).split(":")[0] + ")"
    ad = report["admission"]; ton = report["tonic"]; recs = sorted(report["records"], key=lambda x: (x["v_mv"], ICS.index(x["ic"]))); up = ton["upper_reference_mv"]
    L = ["# PING+ tonic sweep of target 25 across the gamma cycle of the isolated target", "", f"Release `{ad['release']}`: {ad['admitted']} of {ad['declared']} declared records admitted; at most {ad['max_concurrent']} concurrent workers. "
         f"Tonic input of the target p_target = p_native + g v with p_native = {ton['p_native_per_s']:.6f} s⁻¹ and g = {ton['g_per_mv']:.6f} s⁻¹ per mV; achieved position d = (p_target + C̄ − I_H,lower)/g with C̄ the mean incoming input of the "
         f"window; the isolated target oscillates between d = 0 and d = {up:.3f} mV-equivalent.", "", report["scope"], "",
         "Every entry is window 1 / window 2 of one trajectory; each row is one level and one initial condition (IC). — marks an unavailable value, never a floored or zero-filled one.", "",
         "Operating state and fast outputs of the target. The frequency is that of the largest peak of the rate spectrum in [25, 90) Hz and is given only where the band power is not numerically zero, the largest bin is interior to "
         f"the band and its prominence is at least {GAMMA_PROM_MIN:g}; the rate SD is the total fluctuation of the rate about its window mean, not a gamma amplitude.", "",
         "| v (mV-eq.) | IC | p_target (s⁻¹) | Mean incoming input C̄ (s⁻¹) | Achieved position d (mV-eq.) | Mean rate (s⁻¹) | Total rate SD (s⁻¹) | Largest rate over the sigmoid range | Rate power in [25, 90) Hz (s⁻²) | Largest peak (Hz) | "
         "its prominence | its local power (s⁻²) |", "|---:|---:|---:|---|---|---|---|---:|---|---|---|---|"]
    for r in recs:
        p = r["position"]; a = r["all_parcels"]; g_ = [x["rate_gamma"] for x in r["spectra"]["windows"]]
        L.append(f"| {r['v_mv']:+g} | {r['ic']} | {p['p_target_per_s']:.3f} | {pair([x['mean_incoming_per_s'] for x in p['rows']], '+.3f')} | {pair([x['d_mv'] for x in p['rows']], '+.3f')} | {pair([x['target']['mean_rate'] for x in a], '.4f')} | "
                 f"{pair([x['target']['rate_rms'] for x in a], '.4f')} | {f(r['physical']['target_rate_max_over_range'], '.3f')} | {pair([x['band_power'] for x in g_], '.3g')} | {' / '.join(freq(x) for x in g_)} | "
                 f"{pair([x['prominence'] for x in g_], '.3g')} | {pair([x['peak_power'] for x in g_], '.3g')} |")
    L += ["", "Incoming input of the target and compatibility quantities, window 1 / window 2: the same diagnostics of [25, 90) Hz for the incoming input C = G W y; the largest line of the rate in the secondary bands "
          f"{LINE_BANDS['lower'][0]:g}–{LINE_BANDS['lower'][1]:g} Hz and {LINE_BANDS['upper'][0]:g}–{LINE_BANDS['upper'][1]:g} Hz; whether the fixed {F_UPPER_HZ:g}-Hz demodulate is applicable; the legacy {F0_HZ:g}-Hz carrier estimate "
          "and the legacy 25–60 Hz power ratio to native with its screen, which labels a window and rejects nothing.", "",
          "| v (mV-eq.) | IC | Input power in [25, 90) Hz (s⁻²) | Input, largest peak (Hz) | its prominence | Rate, 35–48 Hz line (Hz) | its power (s⁻²) | Rate, 65–80 Hz line (Hz) | its power (s⁻²) | 74-Hz demodulate | "
          "40.8-Hz carrier (Hz, legacy) | 25–60 Hz power ratio (legacy) | Screen |", "|---:|---:|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        w = r["spectra"]["windows"]; gi = [x["incoming_gamma"] for x in w]; mw = r["metrics"]["windows"]
        L.append(f"| {r['v_mv']:+g} | {r['ic']} | {pair([x['band_power'] for x in gi], '.3g')} | {' / '.join(freq(x) for x in gi)} | {pair([x['prominence'] for x in gi], '.3g')} | {pair([x['rate_lower']['f_hz'] for x in w], '.3f')} | "
                 f"{pair([x['rate_lower']['line_power'] for x in w], '.3g')} | {pair([x['rate_upper']['f_hz'] for x in w], '.3f')} | {pair([x['rate_upper']['line_power'] for x in w], '.3g')} | "
                 f"{' / '.join('applicable' if x['applicable'] else 'not applicable' for x in w)} | {pair([v['regime']['compact_target_f_hz'] for v in mw], '.3f')} | {pair([v['regime']['target_gamma_ratio'] for v in mw], '.3g')} | "
                 f"{' / '.join('screened' if v['regime']['regime_review_screen'] else 'clear' for v in mw)} |")
    L += ["", "Slow powers of the target in 0.01–0.1 Hz, window 1 / window 2: absolute power and ratio to the matched native for the neural rate, the observation drive X = 270 r_f + p + C_f, the BOLD fluctuation power in 0.01–0.1 Hz "
          "under the fixed mean-drive normalization of the native and the same under the record's own normalization. The transient column is the share of the fixed-normalization BOLD power that the deterministic response of the "
          f"linear observer to the changed constant drive holds in the window; a window is flagged where it exceeds {TRANSIENT_FRACTION_MAX:g}.", "",
          "| v (mV-eq.) | IC | Rate power (s⁻²) | ratio to native | Drive power (s⁻²) | ratio to native | BOLD fluctuation power in 0.01–0.1 Hz, fixed normalization | ratio to native | BOLD fluctuation power in 0.01–0.1 Hz, own normalization | "
          "ratio to native | Normalization mean, fixed; own (s⁻¹) | Transient share of the fixed-normalization power | Flagged windows |", "|---:|---:|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in recs:
        s = r["slow_powers"]; rw = s["rows"]; nm = s["normalization"]; tx = r["transient"]; col = lambda k, q, fmt: pair([x[k][q] for x in rw], fmt)
        L.append(f"| {r['v_mv']:+g} | {r['ic']} | {col('rate_iso', 'power', '.3g')} | {col('rate_iso', 'ratio_to_native', '.3g')} | {col('drive_iso', 'power', '.3g')} | {col('drive_iso', 'ratio_to_native', '.3g')} | {col('bold_fixed_iso', 'power', '.3g')} | "
                 f"{col('bold_fixed_iso', 'ratio_to_native', '.3g')} | {col('bold_own_iso', 'power', '.3g')} | {col('bold_own_iso', 'ratio_to_native', '.3g')} | {f(nm['fixed_native_mean_drive_per_s'], '.2f')}; {f(nm['own_mean_drive_per_s'], '.2f')} | "
                 f"{pair([x['fixed']['fraction'] for x in tx['rows']], '.2e')} | {', '.join(str(x) for x in tx['affected_windows']) or 'none'}{'; unassessed: ' + ', '.join(str(x) for x in tx['unassessed_windows']) if tx['unassessed_windows'] else ''} |")
    L += ["", "Settling of the target before scoring, as block means of its raw rate and of its incoming input from the retained stage inputs over the whole record from t = 0: the first block, the last block before the first scored "
          "window, and the smallest to largest block mean inside the scored windows. Descriptive; no equivalence margin is applied.", "",
          "| v (mV-eq.) | IC | Block (s) | Rate, first block (s⁻¹) | last block before scoring | scored blocks | Incoming input, first block (s⁻¹) | last block before scoring | scored blocks |", "|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    for r in recs:
        s = r["settling"]; st = s.get("target_stage_inputs") or {}
        if not st.get("t_end"):
            L.append(f"| {r['v_mv']:+g} | {r['ic']} | — | — | — | — | — | — | — |"); continue
        te = np.array(st["t_end"]); rm = np.array(st["rate_mean"]); cm = np.array(st["incoming_mean"]); t0 = s["windows_abs"][0][0]; pre = np.flatnonzero(np.abs(te - t0) < 1e-6); late = te > t0 + 1e-6
        L.append(f"| {r['v_mv']:+g} | {r['ic']} | {st['block_s']:g} | {rm[0]:.4f} | {f(float(rm[pre[0]]) if pre.size else None, '.4f')} | {rm[late].min():.4f} to {rm[late].max():.4f} | {cm[0]:+.3f} | {f(float(cm[pre[0]]) if pre.size else None, '+.3f')} | "
                 f"{cm[late].min():+.3f} to {cm[late].max():+.3f} |")
    L += ["", "The other 81 parcels against the native, window 1 / window 2: median and range of the change of their mean rate, and how many of them have an assessed frequency in [25, 90) Hz with the median of those frequencies.", "",
          "| v (mV-eq.) | IC | Mean rate change, median (s⁻¹) | smallest to largest (s⁻¹) | Parcels with an assessed frequency | their median frequency (Hz) |", "|---:|---:|---|---|---|---|"]
    for r in recs:
        o = [x["other_parcels"] for x in r["all_parcels"]]; w = [x["other_parcels"] for x in r["spectra"]["windows"]]
        L.append(f"| {r['v_mv']:+g} | {r['ic']} | {pair([x['mean_rate_change']['median'] for x in o], '+.5f')} | {' / '.join(f(x['mean_rate_change']['min'], '+.5f') + ' to ' + f(x['mean_rate_change']['max'], '+.5f') for x in o)} | "
                 f"{' / '.join(str(x['with_an_assessed_frequency_in_the_declared_band']) for x in w)} | {pair([(x['declared_band_frequency_hz'] or {}).get('median') for x in w], '.3f')} |")
    L += ["", "The JSON retains, for every record and window, the frozen comparison with its FC rows and validity flags, the covariance terms, the delivered-input identity with the tonic term, the mean drive with its terms "
          "(the reference's window means are unavailable where the reference archive predates the array mean_drive), the mean rate and mean input of every parcel, the diagnostics of [25, 90) Hz and of the secondary bands for "
          "every parcel, the deterministic transient under both normalizations, the block statistics of the target, and the identity and checks of every export, spectral file and stage file.", ""]
    return "\n".join(L)


# ------------------------------------------------------------------ witnesses ---------------------------------------------------------
def fixture_records(fix_dir, phase, report_path=None):
    """The frozen record admission, the frozen physical check and this script's tonic, export, spectral and stage checks on the saved
    fixture records of the worker (real archives, results, exports, spectral files and stage files on the compressed schedule, read
    only, under the pins of fixture.json, which must equal the current sources); the scratch streams of each record with adapters
    against those of its replay through the plain worker, by the hashes the two workers recorded; then the frozen scorer on each level
    against the untreated native, the production report path (build_report and markdown_report) on the admitted fixture records, and
    refusals of altered copies. The fixture ledger carries exit code and hashes; the other ledger fields that the admissions read are
    taken from the result. report_path: where the report of the fixture records is written, for the figure generator."""
    fix = Path(fix_dir).resolve(); led = read_json(fix / "ledger.json")["rows"]; fxj = read_json(ROOT / BLOCK_DIR[phase] / "fixture.json"); pins = fxj.get("pins") or {}; ids = fxj["ids"]; recs = []; loaded = {}
    require(fxj.get("pass_all") is True and pins and all(sha(tr.repo_path(k, ROOT)) == v for k, v in pins.items()), "Fixture did not pass or its pins differ from the current sources")
    def row_of(cid):
        row = [r for r in led if r.get("kind") == "job_done" and r.get("job") == cid and r.get("dir") == "."]; require(len(row) == 1, f"Fixture record {cid} is not one accepted record"); return row[0]
    def done_of(cid, res):
        row = row_of(cid); de = res.get("diagnostic_export") or {}; sx = res.get("spectral_export") or {}; sg = res.get("stage_inputs") or {}
        return dict(job=cid, exit_code=row.get("exit_code"), problems=[], npz_sha256=res.get("npz_sha256"), witnesses=res.get("witnesses"), retention=res.get("retention"), diagnostic_export_sha256=row.get("diagnostic_export_sha256"),
                    diagnostic_export_sidecar_sha256=de.get("sidecar_sha256"), spectral_export_sha256=row.get("spectral_export_sha256"), spectral_export_sidecar_sha256=sx.get("sidecar_sha256"),
                    upper_line_applicable=[r_["applicability"]["applicable"] for r_ in (sx.get("target") or [])], gamma_frequency_assessed=[r_["rate_gamma"]["assessed"] for r_ in (sx.get("target") or [])],
                    stage_inputs_sha256=row.get("stage_inputs_sha256"), stage_inputs_sidecar_sha256=sg.get("sidecar_sha256"), tonic_input_target=(res.get("kernel_boundary") or {}).get("par_target"), tonic_level_mv=(res.get("tonic") or {}).get("v_mv"))
    kinds = [level_label(v) for v in FIXTURE_LEVELS_MV]; spec_ev = {}
    for kind in ["untreated_native"] + kinds:
        for ic in ICS:
            cid = ids[kind][str(ic)]; cp = fix / "cases" / (cid + ".json"); c = read_json(cp); res = read_json(fix / "results" / (cid + ".json")); npz = fix / "records" / (cid + ".npz"); require(res.get("status") == "ok", f"Fixture record {cid} failed")
            dn = done_of(cid, res); rec = tr.load_admitted_record(fix, c, res, dn, dict(job=cid, case_sha=sha(cp)), pins); pp = dr.physical_problems(npz, c, res)
            require(not pp, "Physical or delivery acceptance failed on a fixture record: " + "; ".join(pp)); loaded[(kind, ic)] = (rec, c, res, dn, npz)
            row = dict(id=cid, kind=kind, ic=ic, arm=c["filter"]["arm"], u_mv=c["field"]["u_mv"], v_mv=((c.get("field") or {}).get("tonic") or {}).get("v_mv"), tonic=bool((c.get("field") or {}).get("tonic")), frozen_record_admission=True, frozen_physical_check=True,
                       npz_sha256=res.get("npz_sha256"))
            if kind != "untreated_native":
                row["tonic_admission"] = tonic_admission(c, res, dn, loaded[("untreated_native", ic)][1], ALL_LEVELS_MV); e = export_admission(fix, c, res, dn, npz)
                row.update(export_sha256=e["sha256"], export_bytes=e["bytes"], export_max_dev=e["all_parcel_statistics_max_dev"], target_traces_bitwise=e["target_traces_bitwise"])
                x = spectra_admission(fix, c, res, dn, npz); spec_ev[cid] = x
                row.update(spectra_sha256=x["sha256"], spectra_bytes=x["bytes"], spectra_admission=dict(tie=x["tie"], summary_max_rel_dev=x["summary_max_rel_dev"], archived_band_consistency=x["archived_band_consistency"], applicability=x["applicability"],
                                                                                                      gamma_assessed=x["gamma_assessed"], input_applicability=x["input_applicability"], locking_assessed=x["locking_assessed"], upper_carrier_compared=x["upper_carrier_compared"],
                                                                                                      segments=x["segments"], bins=x["bins"], windows=[{k: v for k, v in w_.items() if k != "per_parcel"} for w_ in x["windows"]]))
                s = stage_admission(fix, c, res, dn, npz)                     # every chunk of the record in plain Python
                row.update(stage_sha256=s["sha256"], stage_bytes=s["bytes"], stage_admission={k: s[k] for k in ("steps", "chunks", "par_t", "delivered_mean_max_rel_dev", "exported_mean_incoming_rel_dev", "independent_chunk_replay", "independent_chunks_replayed", "post_step_equals_next_first_stage_at_every_step", "worker_self_replay")})
            recs.append(row)
    streams = {}                                                                # every scratch stream of a record with adapters against its replay through the plain worker, by the hashes of the two results
    for kind in kinds:
        for ic in ICS:
            cid = ids[kind][str(ic)]; res = loaded[(kind, ic)][2]; plain = read_json(fix / "plain" / "results" / (cid + ".json")); name = lambda s_: Path(s_["path"]).name.replace(cid + "_", "")
            a = {name(s_): (s_["bytes"], s_["sha256"]) for s_ in res["raw_sources"]}; b = {name(s_): (s_["bytes"], s_["sha256"]) for s_ in plain["raw_sources"]}
            require(plain.get("status") == "ok" and a == b and len(a) >= 5 and res["npz_sha256"] != "" and sha(fix / "plain" / "records" / (cid + ".npz")) == plain["npz_sha256"], f"Scratch streams of {cid} differ between the record with adapters and its plain replay")
            streams[cid] = dict(kind=kind, ic=ic, streams=sorted(a), bytes=sum(v[0] for v in a.values()), equal_with_and_without_adapters=True)
    W = dr.sc_matrix(); scored = []                                              # the frozen scorer on real worker outputs: each level against the untreated native of its initial condition
    for kind in kinds:
        for ic in ICS:
            rec, c, res, dn, npz = loaded[(kind, ic)]; refrec = loaded[("untreated_native", ic)]; native = refrec[0]; tr.fixed_native_view(rec, native); ts = tonic_state(c["field"]["tonic"]["v_mv"])
            cr = tr.compare(rec, native, W); m = clean(dr.record_metrics(rec, native, cr, W, float(c["G"]))); di = delivered_identity(npz, refrec[4], c, W, ts["dp_per_s"])
            st = settling(npz, c, fix, read_json(fix / "stage" / (c["id"] + ".json")))
            scored.append(dict(kind=kind, ic=ic, v_mv=ts["v_mv"], reference="untreated_native", **{k + "_log_ratio": [w["endpoints"][k]["log_ratio"] for w in m["windows"]] for k in dr.ENDPOINTS},
                               target_mean_rel=[w["rate"]["target_mean_rel"] for w in m["windows"]], target_rms_log_ratio=[w["rate"]["target_rms_log_ratio"] for w in m["windows"]], target_gamma_ratio=[w["regime"]["target_gamma_ratio"] for w in m["windows"]],
                               regime_review_screen=[w["regime"]["regime_review_screen"] for w in m["windows"]], compact_target_f_hz=[w["regime"]["compact_target_f_hz"] for w in m["windows"]],
                               frozen_transmission_identity_max_abs=[w["incoming"]["window"]["transmission_identity_max_abs"] for w in m["windows"]], delivered_input=di,
                               mean_drive_log_ratio=m["mean_drive_normalization_interval"]["log_ratio"], settling_blocks=dict(all_parcel=len(st["all_parcel_filtered_rate"]), target_export=len(st.get("target_export") or []), target_summary=st.get("target_summary"))))
            require(max(r_["identity_with_tonic_term_max_abs"] for r_ in di) < 1e-6, "Delivered-input identity with the tonic term failed on a fixture record")
    zero = [s_ for s_ in scored if s_["v_mv"] == 0.0]
    require(len(zero) == len(ICS) and all(all(x == 0.0 for k in dr.ENDPOINTS for x in s_[k + "_log_ratio"]) and all(x == 0.0 for x in s_["target_mean_rel"]) for s_ in zero), "A record with zero increment differs from the untreated native in a scored power")
    adm = [(loaded[(kind, ic)][0], loaded[("untreated_native", ic)][0]) for kind in kinds for ic in ICS]; byid = {r_["id"]: r_ for r_ in recs}     # the production report path on the admitted fixture records
    evl = dict(block=str(fix), release="fixture", admitted=len(adm), declared=len(adm), max_concurrent=2, tonic={rec["case"]["id"]: byid[rec["case"]["id"]]["tonic_admission"] for rec, _ in adm},
               spectral_exports={rec["case"]["id"]: spec_ev[rec["case"]["id"]] for rec, _ in adm})
    rp_ = build_report(phase, adm, evl, ROOT); md = markdown_report(rp_); need = ("metrics", "comparison", "covariance", "delivered_input", "mean_drive", "all_parcels", "position", "physical", "slow_powers", "transient", "spectra", "settling")
    require(len(rp_["records"]) == len(adm) and all(all(k in r_ for k in need) for r_ in rp_["records"]) and "BOLD fluctuation power in 0.01–0.1 Hz" in md and "BOLD ISO" not in md and "Settling" in md and "[25, 90) Hz" in md
            and "doses" not in rp_ and sum(1 for ln in md.split("\n") if ln.startswith("| +") or ln.startswith("| -") or ln.startswith("| 0")) == 5 * len(adm), "Report path on the fixture records is incomplete or mislabeled")
    if report_path:
        Path(report_path).write_text(json.dumps(rp_, indent=1, allow_nan=False) + "\n"); Path(report_path).with_suffix(".md").write_text(md)
    def brief_row(r_):
        w_ = r_["spectra"]["windows"]; tx = r_["transient"]; st_ = (r_["settling"].get("target_summary") or {})
        return dict(id=r_["id"], ic=r_["ic"], v_mv=r_["v_mv"], level=r_["level"], position=r_["position"], target_mean_rate=[x["target"]["mean_rate"] for x in r_["all_parcels"]], target_rate_sd=[x["target"]["rate_rms"] for x in r_["all_parcels"]],
                    reference_target_mean_rate=[x["target"]["reference_mean_rate"] for x in r_["all_parcels"]], rate_gamma=[x["rate_gamma"] for x in w_], incoming_gamma=[x["incoming_gamma"] for x in w_],
                    rate_lower=[x["rate_lower"] for x in w_], rate_upper=[x["rate_upper"] for x in w_], upper_demodulate_applicable=[x["applicable"] for x in w_], other_parcels_spectra=[x["other_parcels"] for x in w_],
                    slow_powers=r_["slow_powers"], transient=dict(rows=tx["rows"], affected_windows=tx["affected_windows"], unassessed_windows=tx["unassessed_windows"], unit_step=tx["unit_step"]), physical=r_["physical"],
                    mean_drive=r_["mean_drive"]["rows"], mean_gain_ratios=r_["mean_drive"]["mean_gain_ratios"], reference_archive_has_window_mean_drive=r_["mean_drive"]["reference_archive_has_window_mean_drive"],
                    other_parcels_mean_rate_change=[x["other_parcels"]["mean_rate_change"] for x in r_["all_parcels"]], other_parcels_mean_input_change=[x["other_parcels"]["mean_input_change"] for x in r_["all_parcels"]],
                    regime_review_screen=[w["regime"]["regime_review_screen"] for w in r_["metrics"]["windows"]], target_gamma_ratio=[w["regime"]["target_gamma_ratio"] for w in r_["metrics"]["windows"]],
                    compact_target_f_hz=[w["regime"]["compact_target_f_hz"] for w in r_["metrics"]["windows"]], covariance_unavailable=r_.get("covariance_unavailable"), settling_summary=st_,
                    settling_first_block=dict(rate_mean=(r_["settling"].get("target_stage_inputs") or {}).get("rate_mean", [None])[0], incoming_mean=(r_["settling"].get("target_stage_inputs") or {}).get("incoming_mean", [None])[0]))
    path = dict(records=[r_["id"] for r_ in rp_["records"]], markdown_lines=len(md.split("\n")), report_file=(str(report_path) if report_path else None), report_sha256=(sha(report_path) if report_path else None), no_dose_summary=True,
                records_summary=[brief_row(r_) for r_ in rp_["records"]])
    configure(phase)
    refused = {}                                                                # refusals of this script's own checks on altered copies of the fixture record of the highest level, IC 1402
    def refuse(name, fn):
        try:
            fn()
        except (ValueError, KeyError, FileNotFoundError) as e:
            refused[name] = f"{type(e).__name__}: {e}"[:200]
        else:
            raise AssertionError(f"Admission accepted: {name}")
    top = level_label(max(FIXTURE_LEVELS_MV)); rec, c, res, dn, npz = loaded[(top, 1402)]; cid = c["id"]; nat_c = loaded[("untreated_native", 1402)][1]
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcssweep_report_") as tmp:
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
        stage_admission(t, c, res, dn, npz, all_chunks=False); km = S_["v"].shape[0] // 2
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
        def altered_spec(name, mut=None, side=None, result=None, ledger=None, case=None, unread=False):
            """An altered copy that the admission must refuse. unread: an alteration of a quantity that the frozen rules do not make this
            report read in this record; the copy must then be admitted, and it is recorded as not read here."""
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
                if unread:
                    spectra_admission(t, c, r2, d2, npz); not_read[name] = "admitted: no window of this record has an applicable 74-Hz line of the rate, so the report does not read the upper-carrier demodulate; the runner's acceptance refuses the same copy by its recomputed summary"
                else:
                    refuse(name, lambda: spectra_admission(t, (case(copy.deepcopy(c)) if case is not None else c), r2, d2, npz))
            finally:
                xp.write_bytes(keepx[0]); xs.write_bytes(keepx[1])
        x0 = spectra_admission(t, c, res, dn, npz); not_read = {}; gsel = np.flatnonzero((X_["f"] >= GAMMA_BAND[0] - 1e-9) & (X_["f"] < GAMMA_BAND[1] - 1e-9)); il = np.flatnonzero((X_["f"] >= LINE_BANDS["lower"][0]) & (X_["f"] <= LINE_BANDS["lower"][1]))
        kx = int(gsel[np.argmax(X_["psd_r"][0, TARGET, gsel])]); ky = int(il[np.argmax(X_["psd_C"][1, 3, il])]); k1 = int(np.searchsorted(X_["t"], c["carrier"]["diag_windows_abs"][0][0] + 20.0)); ko = int(np.flatnonzero(X_["f"] >= 100.0)[0])
        def other_reason(sd):
            G_ = sd["summary"]["gamma_band"]["rate"][0]; G_["reason"][TARGET] = GAMMA_REASON["low"] if G_["reason"][TARGET] != GAMMA_REASON["low"] else GAMMA_REASON["edge"]
        def other_band(c_):
            c_["demod"]["spectra"]["gamma_band"]["band_hz"] = [30.0, 90.0]; return c_
        altered_spec("rehashed_density_at_the_largest_peak_of_the_declared_band", mut=lambda A: A["psd_r"].__setitem__((0, TARGET, kx), A["psd_r"][0, TARGET, kx] * 1.001))
        altered_spec("rehashed_density_scaled", mut=lambda A: A.__setitem__("psd_r", A["psd_r"] * (1.0 + 1e-6)))
        altered_spec("rehashed_incoming_density_of_another_parcel", mut=lambda A: A["psd_C"].__setitem__((1, 3, ky), A["psd_C"][1, 3, ky] * 1.001))
        altered_spec("rehashed_upper_demodulate", mut=lambda A: A["aU"].__setitem__((0, k1), A["aU"][0, k1] * 1.001), unread=not x0["applicability"][0])   # the sample lies in the first guarded window
        altered_spec("rehashed_time_vector", mut=lambda A: A["t"].__setitem__(5, A["t"][5] + 1e-9))
        altered_spec("rehashed_frequency_grid", mut=lambda A: A.__setitem__("f", A["f"] + 0.01))
        altered_spec("rehashed_missing_key", mut=lambda A: A.pop("cU"))
        altered_spec("sidecar_failed_tie", side=lambda sd: sd["tie"].update(pass_=False), result=lambda r: r["spectral_export"]["tie"].update(pass_=False))
        altered_spec("sidecar_other_declaration", side=lambda sd: sd["declaration"]["applicability"].update(prominence_min=2.0))
        altered_spec("sidecar_other_reason_of_the_declared_band", side=other_reason)
        altered_spec("sidecar_other_availability_of_the_declared_band", side=lambda sd: sd["summary"]["gamma_band"]["incoming"][1]["assessed"].__setitem__(3, not sd["summary"]["gamma_band"]["incoming"][1]["assessed"][3]))
        altered_spec("sidecar_without_the_declared_band", side=lambda sd: sd["summary"].pop("gamma_band"))
        altered_spec("case_other_declared_band", case=other_band)
        altered_spec("spectra_ledger_hash_differs", ledger=lambda d: d.update(spectral_export_sha256="0" * 64))
        altered_spec("ledger_other_applicability", ledger=lambda d: d.update(upper_line_applicable=[not x for x in dn["upper_line_applicable"]]))
        altered_spec("ledger_other_availability_of_the_declared_band", ledger=lambda d: d.update(gamma_frequency_assessed=[not x for x in dn["gamma_frequency_assessed"]]))
        altered_spec("result_without_spectra", result=lambda r: r.pop("spectral_export"))
        cs = frozen_carrier_stats(); unav = dict(saved_sidecars_reproduced={}, admitted_copies={})   # unavailable carriers and frequencies: an absent line and an undefined demodulate must be admitted and marked, never refused
        unav["saved_records_with_a_window_without_an_upper_line"] = [dict(id=r_["id"], kind=r_["kind"], ic=r_["ic"], applicability=r_["spectra_admission"]["applicability"], input_applicability=r_["spectra_admission"]["input_applicability"],
                                                                         upper_carrier_status=[w_["upper_carrier_status"] for w_ in r_["spectra_admission"]["windows"]], locking_status=[w_["locking"]["status"] for w_ in r_["spectra_admission"]["windows"]],
                                                                         upper_carrier_marked_unavailable=bool(all((w_["upper_carrier"] is None) == (not w_["applicable"]) for w_ in r_["spectra_admission"]["windows"])), admitted=True)
                                                                    for r_ in recs if r_.get("spectra_admission") and not all(r_["spectra_admission"]["applicability"])]
        unav["saved_records_with_an_unavailable_frequency_of_the_declared_band"] = [dict(id=r_["id"], kind=r_["kind"], ic=r_["ic"], gamma_assessed=r_["spectra_admission"]["gamma_assessed"],
                                                                                        reasons=[w_["rate_gamma"]["reason"] for w_ in r_["spectra_admission"]["windows"]], admitted=True)
                                                                                   for r_ in recs if r_.get("spectra_admission") and not all(r_["spectra_admission"]["gamma_assessed"])]
        def spec_of(kind_, ic_):
            c_ = loaded[(kind_, ic_)][1]
            with np.load(fix / "spec" / (c_["id"] + ".npz"), allow_pickle=False) as z:
                return c_, {k: z[k] for k in z.files}, read_json(fix / "spec" / (c_["id"] + ".json"))
        for kind_ in kinds:                                                     # the witness form of the worker's upper-carrier rows must reproduce every saved sidecar
            for ic_ in ICS:
                c_, A_, sd_ = spec_of(kind_, ic_); unav["saved_sidecars_reproduced"][c_["id"]] = bool(worker_form_upper(A_["aU"], A_["cU"], A_["t"], [tuple(w_) for w_ in c_["carrier"]["diag_windows_abs"]], cs) == sd_["summary"]["upper_carrier"])
        require(all(unav["saved_sidecars_reproduced"].values()), "Witness form of the worker's upper-carrier rows differs from a saved sidecar")
        def admitted_copy(name, kind_, mut, lines_of=None):
            """An altered copy of the IC-1402 record of a level, with the sidecar rows that the worker's rule gives for the altered arrays and every hash consistent: it must be admitted."""
            rec_, c_, res_, dn_, npz_ = loaded[(kind_, 1402)]; _, A_, sd_ = spec_of(kind_, 1402); d_ = t / ("copy_" + name); wins_ = [tuple(w_) for w_ in c_["carrier"]["diag_windows_abs"]]
            for sub in ("spec", "demod"):
                (d_ / sub).mkdir(parents=True)
            shutil.copyfile(fix / "demod" / (c_["id"] + ".npz"), d_ / "demod" / (c_["id"] + ".npz")); mut(A_); np.savez(d_ / "spec" / (c_["id"] + ".npz"), **A_); sd_["summary"]["upper_carrier"] = worker_form_upper(A_["aU"], A_["cU"], A_["t"], wins_, cs)
            if lines_of is not None:
                lines_of(sd_["summary"], A_)
            sd_.update(sha256=sha(d_ / "spec" / (c_["id"] + ".npz")), bytes=(d_ / "spec" / (c_["id"] + ".npz")).stat().st_size); (d_ / "spec" / (c_["id"] + ".json")).write_text(json.dumps(sd_, indent=1))
            r2 = copy.deepcopy(res_); r2["spectral_export"].update(sha256=sd_["sha256"], bytes=sd_["bytes"], sidecar_sha256=sha(d_ / "spec" / (c_["id"] + ".json")))
            x_ = spectra_admission(d_, c_, r2, dict(dn_, spectral_export_sha256=sd_["sha256"], spectral_export_sidecar_sha256=r2["spectral_export"]["sidecar_sha256"]), npz_)
            return dict(record=c_["id"], level=kind_, admitted=True, applicability=x_["applicability"], gamma_assessed=x_["gamma_assessed"], input_applicability=x_["input_applicability"], locking_assessed=x_["locking_assessed"], upper_carrier=[w_["upper_carrier"] for w_ in x_["windows"]],
                        upper_carrier_status=[w_["upper_carrier_status"] for w_ in x_["windows"]], input_status=[w_["input"]["status"] for w_ in x_["windows"]], locking_status=[w_["locking"]["status"] for w_ in x_["windows"]],
                        parcel_3=[dict(assessed=bool(w_["per_parcel"]["rate_gamma_assessed"][3]), band_power=float(w_["per_parcel"]["rate_gamma_band_power"][3])) for w_ in x_["windows"]], summary_max_rel_dev=x_["summary_max_rel_dev"], compared=x_["upper_carrier_compared"])
        def zero_demodulates(A_):
            A_["aU"] = np.zeros_like(A_["aU"]); A_["cU"] = np.zeros_like(A_["cU"])
        def zero_densities(A_):
            A_["psd_r"][:, 3, :] = 0.0; A_["psd_C"][:, 3, :] = 0.0
        def zero_lines(S_, A_):                                                 # the line rows and the rows of the declared band of parcel 3 as the worker's rule gives them for a zero density
            first = lambda lo_, hi_, closed: float(A_["f"][np.flatnonzero((A_["f"] >= lo_ - 1e-9) & ((A_["f"] <= hi_ + 1e-9) if closed else (A_["f"] < hi_ - 1e-9)))[0]])
            for sig_ in ("rate", "incoming"):
                for b_, (lo_, hi_) in LINE_BANDS.items():
                    for L_ in S_["lines"][sig_][b_]:
                        L_["f_hz"][3] = first(lo_, hi_, True); L_["peak_density"][3] = 0.0; L_["line_power"][3] = 0.0; L_["band_power"][3] = 0.0; L_["prominence"][3] = None; L_["at_band_edge"][3] = True
                for G_ in S_["gamma_band"][sig_]:
                    G_["band_power"][3] = 0.0; G_["largest_bin_hz"][3] = first(GAMMA_BAND[0], GAMMA_BAND[1], False); G_["f_hz"][3] = None; G_["peak_density"][3] = 0.0; G_["peak_power"][3] = 0.0; G_["prominence"][3] = None; G_["at_band_edge"][3] = True
                    G_["assessed"][3] = False; G_["reason"][3] = GAMMA_REASON["zero"]
                for wb in S_["archived_bands"][sig_]:
                    for bb in wb:
                        bb[3] = 0.0
        for name, kind_, mut, lf in [(f"zero_demodulates_{k_}", k_, zero_demodulates, None) for k_ in kinds] + [("zero_densities_of_another_parcel_" + top, top, zero_densities, zero_lines)]:
            unav["admitted_copies"][name] = clean(admitted_copy(name, kind_, mut, lf))
        zc = [v for k_, v in unav["admitted_copies"].items() if k_.startswith("zero_demodulates")]; zd = unav["admitted_copies"]["zero_densities_of_another_parcel_" + top]
        require(all(all(s_.startswith("unavailable") for s_ in v["upper_carrier_status"]) and not any(v["locking_assessed"]) and not any(v["input_applicability"])
                    and all(u is None or (u["valid"] is False and u["f_hz"] is None and u["low_fraction"] is None and u["reliable"] is False) for u in v["upper_carrier"]) for v in zc)
                and all(p_["assessed"] is False and p_["band_power"] == 0.0 for p_ in zd["parcel_3"]), "A copy with an unavailable carrier or a zero density was admitted without its diagnostics marked unavailable")
        refuse("case_other_carrier_center", lambda: spectra_admission(t, dict(c, demod=dict(c["demod"], spectra=dict(c["demod"]["spectra"], upper_carrier=dict(c["demod"]["spectra"]["upper_carrier"], f0_hz=70.0)))), res, dn, npz))
    ton = c["field"]["tonic"]; z0 = loaded[(level_label(0.0), 1402)]; mid = loaded[(level_label(50.0), 1402)][1]["field"]["tonic"]; adm_ = lambda c_=c, res_=res, dn_=dn, ref_=nat_c, lv_=ALL_LEVELS_MV: tonic_admission(c_, res_, dn_, ref_, lv_)
    refuse("tonic_other_declared_increment", lambda: adm_(dict(c, field=dict(c["field"], tonic=dict(ton, dp_per_s=ton["dp_per_s"] + 1.0)))))
    refuse("tonic_other_declared_tonic_input", lambda: adm_(dict(c, field=dict(c["field"], tonic=dict(ton, p_target_per_s=ton["p_target_per_s"] * (1 + 1e-12))))))
    refuse("tonic_undeclared_level", lambda: adm_(dict(c, field=dict(c["field"], tonic=dict(ton, v_mv=ton["v_mv"] + 1.0)))))
    refuse("tonic_declaration_of_another_level", lambda: adm_(dict(c, field=dict(c["field"], tonic=mid))))
    refuse("tonic_fixture_level_in_production", lambda: tonic_admission(z0[1], z0[2], z0[3], nat_c))
    refuse("tonic_result_native_input", lambda: adm_(res_=dict(res, kernel_boundary=dict(res["kernel_boundary"], par_target=res["tonic"]["p_target_native"]))))
    refuse("tonic_result_other_level", lambda: adm_(res_=dict(res, tonic=dict(res["tonic"], v_mv=50.0))))
    refuse("tonic_reference_with_tonic_state", lambda: adm_(ref_=c))
    refuse("tonic_ledger_differs", lambda: adm_(dn_=dict(dn, tonic_input_target=0.0)))
    refuse("tonic_ledger_other_level", lambda: adm_(dn_=dict(dn, tonic_level_mv=50.0)))
    try:
        where = str(fix.relative_to(ROOT))
    except ValueError:
        where = str(fix)
    return dict(status="pass", folder=where, fixture_pins_equal_current_sources=True, records=recs, scratch_streams=streams, frozen_scorer_on_fixture=scored, zero_increment_scores_equal_native=True, report_path_on_fixture=path, refusals=refused,
                alterations_not_read_by_this_report=not_read, unavailable_carriers=unav,
                scope="saved compressed fixture records of the worker, read only; evidence on the report's read path and checks, not on the sweep: the fixture is one tenth of the production length, its windows begin 100 s "
                      "after the change of tonic input, and its numbers are implementation values")


def older_reference_witness(root=ROOT):
    """The record-level path of this report through the actual older reference files. The accepted block-N natives predate the array
    mean_drive, and no fixture record can be referenced to them, because their schedule is the production one. The two accepted
    baselines of the closing-edge control are production-schedule records of the same worker family with a tonic increment at the
    target, referenced to those natives. They are read here, unchanged, as stand-ins for a sweep record: the frozen record admission
    and the frozen reference admission on their closed block, then the frozen scorer and every descriptive function of this report
    that reads the reference archive. They are not records of this block, their increment is not one of its levels, and the tonic,
    export, spectral and stage admissions of this report are not exercised on them."""
    root = Path(root); block = (root / UP_BASE).resolve(); man = read_json(block / "manifest.json"); pins = man["pins"]; rows_ = read_json(block / "ledger.json")["rows"]; W = dr.sc_matrix(root); out = []; cache = {}
    done = {r["job"]: r for r in rows_ if r.get("kind") == "job_done"}; start = {r["job"]: r for r in rows_ if r.get("kind") == "job_start"}
    for cid in man["ids"]:
        c = read_json(block / "cases" / (cid + ".json")); res = read_json(block / "results" / (cid + ".json")); rec = tr.load_admitted_record(block, c, res, done[cid], start[cid], pins); native = tr.load_matched_reference(c, pins, root); tr.fixed_native_view(rec, native)
        ra, na = rec["provenance"]["archive"], native["provenance"]["archive"]; ton = c["field"]["tonic"]; dp = float(ton["dp_per_s"]); pu = float(ton["p_u_per_s"])
        with np.load(na, allow_pickle=False) as zn:
            has = "mean_drive" in zn.files
        cr = tr.compare(rec, native, W); m = clean(dr.record_metrics(rec, native, cr, W, float(c["G"]))); md = mean_drive_terms(ra, na, dp); sp = slow_powers(m, rec, native); tx = hemodynamic_transient(ra, c, sp, cache)
        ap = all_parcel_means(ra, na, pu, pu - dp); di = delivered_identity(ra, na, c, W, dp); ph = physical_facts(ra)
        try:
            cov = covariance_contrast(covariance_terms(ra, na), covariance_terms(na, na)); cov_note = None
        except ValueError as err:
            cov = []; cov_note = str(err)
        require(not has and all(r["reference"] is None and r["difference"] is None and r["difference_without_tonic_term"] is None and r["log_ratio"] is None and r["remainder"] is None for r in md["rows"][:2])
                and md["rows"][2]["reference"] is not None and md["record_bold_mu_equals_its_mean_drive_of_the_normalization_interval"] and md["fixed_normalization_is_the_reference_mean_drive"],
                "Mean drive of an older reference archive is not handled as unavailable in the scoring windows and as its bold_mu in the normalization interval")
        require(all(r[k]["ratio_to_native"] is not None or r[k]["status"].startswith("unavailable") for r in sp["rows"] for k in dr.ENDPOINTS) and max(r["identity_with_tonic_term_max_abs"] for r in di) < 1e-6, "Slow powers or delivered-input identity failed through an older reference archive")
        out.append(clean(dict(id=cid, ic=c["ic"], release=rows_[0].get("release"), reference=c["native_reference"]["id"], npz_sha256=rec["provenance"]["sha256"], reference_sha256=native["provenance"]["sha256"], reference_archive_has_window_mean_drive=has,
                              increment_per_s=dp, mean_drive=md, slow_powers=sp, transient=tx, target_mean_rate=[x["target"]["mean_rate"] for x in ap], target_rate_sd=[x["target"]["rate_rms"] for x in ap], physical=ph,
                              delivered_identity_with_tonic_term_max_abs=[r["identity_with_tonic_term_max_abs"] for r in di], covariance_windows=len(cov), covariance_unavailable=cov_note)))
    require(len(out) == len(ICS), "The two accepted closing-edge baselines were not both read")
    return dict(status="pass", folder=UP_BASE, manifest_sha256=sha(block / "manifest.json"), ledger_sha256=sha(block / "ledger.json"), records=out,
                scope="read-only use of two accepted production records of an earlier block as stand-ins; evidence that the record-level path of this report runs through the block-N native archives, which carry no window "
                      "mean drive, and on the size of the deterministic transient on the production schedule at a large change of mean drive; no evidence on the sweep")


def manifest_admission(block_dir, phase, release="witness-release"):
    """The frozen admission (r1_tdcsdose_report.admit_dose under this script's assignments, the declared table and the references of the
    phase) on copies of the phase's real manifest, queue, checks and fixture, with a ledger of the launcher's shape (opening bound to the
    queue, manifest, pins, report pins and worker count; twenty starts in queue order with at most two records running; twenty
    completions; closing) and no records. Every
    manifest- and ledger-level requirement must pass: the first refusal must be the absent case files, and, once the queued cases are
    written as the launcher writes them, the absent results. No record-level requirement is exercised here."""
    configure(phase); src = Path(block_dir).resolve(); firsts = []; declared = [(ic, a, u) for _ in LEVELS_MV for ic in ICS for a, u in PHASE_ARMS[phase]]
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcssweep_manifest_") as tmp:
        b = Path(tmp) / "block"; b.mkdir()
        for n in ("manifest.json", "queue.json", "checks.json", "fixture.json"):
            (b / n).write_bytes((src / n).read_bytes())
        man = read_json(b / "manifest.json"); ids = man["ids"]; qsha = sha(b / "queue.json"); msha = sha(b / "manifest.json"); require(len(ids) == len(declared) and man.get("phase") == phase, "Manifest does not declare the twenty records of the block")
        natives = dr.NATIVES
        op = dict(kind="block_open", block=man["block"], release=release, queue_sha=qsha, manifest_sha=msha, pins=man["pins"], report_pins=man["report_pins"], workers=man["runtime"]["workers"])
        st = lambda i: dict(kind="job_start", job=ids[i]); dn = lambda i: dict(kind="job_done", job=ids[i])
        rows = [op, st(0)]
        for i in range(1, len(ids)):                                            # the second chain starts while the first record runs; afterwards a record starts when one completes
            rows += [st(i), dn(i - 1)]
        rows += [dn(len(ids) - 1), dict(kind="block_done", block=man["block"], release=release, stopped=None)]; (b / "ledger.json").write_text(json.dumps(dict(rows=rows)))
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
    """The functions kept from the bracket report, from the deep-tonic report and from the closing-edge report against those sources, read as text and not imported."""
    out = []
    for (rel, h), names in ((BRACKET_REPORT, KEPT), (DEEP_REPORT, KEPT_DEEP), (UP_REPORT, KEPT_UP)):
        path = ROOT / rel; src = path.read_text(); tree = ast.parse(src); rows = {}
        for nm in names:
            node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == nm); rows[nm] = bool(ast.get_source_segment(src, node) == inspect.getsource(globals()[nm]).rstrip("\n"))
        require(all(rows.values()) and sha(path) == h, f"A function kept from {rel} differs from its source, or that source changed"); out.append(dict(source=rel, sha256=h, textually_equal=rows))
    return out


def witnesses(phase, fixture_dir=None, block_dir=None, fixture_report=None):
    """The frozen admission witnesses of r1_tdcsdose_report under this script's assignments, the tonic rule recomputed from nodes.py and
    the pinned reference, the functions kept from earlier reports, the pure-function tests of the carrier rule, of the rule of the
    declared band and of the band power, the record-level path through the older reference files and, when the folders are given, the
    admission of the real fixture records and of the block's real manifest; no simulation."""
    configure(phase)
    out = dict(phase=phase, script_sha256=sha(__file__), frozen_report_scripts={f: sha(ROOT / f) for f in FROZEN}, assignments=dict(BLOCK=dr.BLOCK, REPORT_FILES=list(dr.REPORT_FILES), DOSES=[list(d) for d in dr.DOSES]))
    require(out["frozen_report_scripts"] == FROZEN and dr.BLOCK == BLOCK and tuple(dr.REPORT_FILES) == REPORT_FILES and tuple(dr.DOSES) == tuple(PHASE_ARMS[phase]), "Frozen report scripts or assignments differ")
    out["kept_functions"] = kept_functions()
    out["tonic_levels"] = dict(levels={level_label(v): tonic_state(v) for v in ALL_LEVELS_MV}, production_levels_mv=list(LEVELS_MV), fixture_levels_mv=list(FIXTURE_LEVELS_MV),
                               rule="p_target = p_native + g v with g = a3 / (A3 J3) from nodes.py and p_native, I_H,lower, I_H,upper, C_ref from the pinned isolated-parcel reference", reference=REFERENCE, spectral_rules=spectral_rules())
    out["carrier_rule"] = carrier_rule_witness(); out["band_rule"] = band_rule_witness(); out["band_power_and_observer"] = estimator_witness(); out["frozen_admission_rules"] = dr.admission_witnesses()
    aw = ROOT / "notes/2026-11-27_klaus_tdcsdose" / "report_witness.json"; awd = read_json(aw)
    out["summary_rules_reused"] = dict(file=str(aw.relative_to(ROOT)), sha256=sha(aw), script_sha256=awd.get("script_sha256"), status=awd.get("status"),
                                       note="the frozen scorer's record metrics are dose-independent code of the frozen script; its own witnesses name the dose-sweep arms and are not rerun here. Its dose summary is not used by this report")
    require(awd.get("status") == "pass" and awd.get("script_sha256") == FROZEN[REPORT_FILES[1]], "Accepted report witnesses missing or run on another script")
    out["older_references"] = older_reference_witness()
    out["fixture_records"] = fixture_records(fixture_dir, phase, fixture_report) if fixture_dir else dict(status="not run", note="pass --fixture-dir to admit the saved fixture records; the launch gate requires it")
    out["manifest_admission"] = manifest_admission(block_dir, phase) if block_dir else dict(status="not run", note="pass --block-dir after the plan is written; the launch gate requires it")
    out["status"] = "pass"; out["scope"] = "Saved accepted records, the saved fixture records of the worker and temporary copies only; no simulations and no evidence on the sweep."
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--witness", action="store_true"); mode.add_argument("--report", choices=PHASES, metavar="PHASE")
    ap.add_argument("--phase", choices=PHASES); ap.add_argument("--release"); ap.add_argument("--output", type=Path); ap.add_argument("--fixture-dir", type=Path); ap.add_argument("--block-dir", type=Path); ap.add_argument("--fixture-report", type=Path)
    args = ap.parse_args()
    if args.report and not args.release:
        ap.error("--report requires an explicit --release")
    if args.witness and not args.phase:
        ap.error("--witness requires --phase")
    result = report_phase(args.report, args.release) if args.report else witnesses(args.phase, args.fixture_dir, args.block_dir, args.fixture_report)
    text = json.dumps(clean(result), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text)
        if args.report:
            args.output.with_suffix(".md").write_text(markdown_report(result))
    print(text[:3000])
