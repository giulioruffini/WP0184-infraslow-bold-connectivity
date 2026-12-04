"""Analysis-only report for the PING+ deep tonic state at target 25 (r1_tdcsdeep.py): the tonic baseline D of both initial conditions
(phase base) and its -1.00 mV arm (phase arm). No simulation driver is imported or executed; the model constants come from nodes.py.
The form is that of r1_tdcsbrk_report.py (c6cf569e...), whose export admission and covariance terms are kept textually.

Admission and scoring reuse r1_tdcsdose_report.py (0ad6efe8...) and r1_tdcs_report.py (7c5efece...) unchanged, under three declared
assignments to r1_tdcsdose_report module globals (configure(phase)): BLOCK = "fit_tdcsdeep", REPORT_FILES = this script and the two
frozen report scripts, DOSES = the one arm of the phase (base: "native", no field; arm: "neg100", -1.00 mV). admit_dose then admits a
complete closed block only, with the reference of the phase passed as its matched native: the block-N native of the initial condition
in the base phase, the admitted D baseline of the initial condition in the arm phase (for scoring, the arm's reference object is the
admitted baseline record of the same archive, because the frozen reference loader omits the status arrays that the frozen comparison
reads from a reference of this record format). The frozen scorer therefore compares D with the
record without tonic state and without field, and D-1 with D, and the fixed normalization of each record is the mean drive of that
reference: the original native mean drive for D, the mean drive of D for D-1.

Added here, each an implementation independent of the worker's:
    tonic state      the case declares it; the increment is recomputed from nodes.py as 2 a3 / (A3 J3); the result records the native
                     target input, the increment and their sum, the input and initial vector the kernel integrated, and the ledger
                     repeats the integrated input; the reference of a baseline declares no tonic state, that of an arm the same one
    export           export_admission of the bracket report (the all-parcel demodulation against the archive)
    stage inputs     (baselines) one SHA-256 in file, result, sidecar and ledger, bound to the archive; keys, shapes, a complete chunk
                     list; final target state and filter states bitwise equal to the archive; the mean delivered input of the archive
                     equal to tonic input plus the mean retained post-step input in each window; the mean retained post-step input
                     equal to the exported mean incoming signal; every retained post-step input bitwise equal to the first-stage
                     input of the next step; and every chunk replayed in plain Python floats from the state at its start, which
                     must reproduce the recorded state at its end bitwise
    shadow           (arms) the worker's state chain equal to that of the baseline in results and ledgers, and the archived onset
                     diagnostics of the two records bitwise equal through the shadow interval

Report. Base: the frozen scorer of D against the matched native; the history comparison of D with the ramped +2.00 mV record of 0cbd518
of the same initial condition, both under the mean-drive normalization of the matched native record, with the mean-drive difference and
its direct tonic term reported separately and a descriptive mean-gain consistency check on archived means (the ratio of the window-mean
fixed-normalization BOLD to the normalized mean-drive offset, compared across windows and records; equal ratios bound neither a residual
transient nor contamination of the 0.01-0.1 Hz band); the delivered-input identity with the tonic term; settling as block statistics
over time. Arm: the frozen scorer of D-1 against D, the paired shadow identity, settling.
The BOLD endpoint is named BOLD fluctuation power in 0.01-0.1 Hz and every table names its normalization. An unresolved power is never
floored into a ratio; a regime-review screen keeps its frozen thresholds and no pooled mean is formed where it is set.

Witnesses (--witness --phase P): the frozen admission rules under this script's assignments; with --fixture-dir, the frozen record
admission, the frozen physical check and this script's tonic, export, stage and shadow checks on the saved fixture records, the frozen
scorer and the report path of both phases on them, and refusals of altered stage files and tonic records; with --block-dir, the frozen admission on the real manifest,
queue, checks and fixture of the phase with a ledger of the launcher's shape and no records; the history comparison on the accepted
+2.00 mV records against themselves. The launch gate requires the fixture and the block witnesses.

    ../.venv/bin/python r1_tdcsdeep_report.py --witness --phase base|arm [--fixture-dir FIXTURE_DIR] [--block-dir BLOCK_DIR] [--output evidence.json]
    ../.venv/bin/python r1_tdcsdeep_report.py --report base|arm --release RELEASE --output report.json
"""
from __future__ import annotations
import argparse, ast, copy, inspect, json, math, shutil, tempfile, time
from pathlib import Path
import numpy as np
import nodes                                                                    # model constants only
import r1_tdcsdose_report as dr
import r1_tdcs_report as tr

ROOT = tr.ROOT; TARGET = tr.TARGET; sha = tr.sha; require = tr.require; read_json = tr.read_json; clean = tr.clean
BLOCK = "fit_tdcsdeep"; ICS = (1402, 1401); PHASES = ("base", "arm"); ARM = dict(base=("native", 0.0), arm=("neg100", -1.0)); MV_EQUIVALENT = 2.0
BLOCK_DIR = dict(base="notes/2026-11-28_klaus_tdcsdeep/base", arm="notes/2026-11-28_klaus_tdcsdeep/arm")
REPORT_FILES = ("manuscript/code/ping/r1_tdcsdeep_report.py", "manuscript/code/ping/r1_tdcsdose_report.py", "manuscript/code/ping/r1_tdcs_report.py")
FROZEN = {"manuscript/code/ping/r1_tdcsdose_report.py": "0ad6efe834a101885caa246a34a74116a194ce15ad1364051b4a00b2ed96c9c1", "manuscript/code/ping/r1_tdcs_report.py": "7c5efece4a5b44bf1e604210242c18e43d220f50dc9c37f16726bbfb725ea51a"}
HISTORY = dict(report="notes/2026-11-28_klaus_tdcsext/analysis_report.json", sha256="d580b0be8058f0ec73788acc8180c941ef53d08b332ee97cf95e0c950ea70ef9", release="0cbd518", folder="notes/2026-11-28_klaus_tdcsext", u_mv=2.0)
BRACKET_REPORT = ("manuscript/code/ping/r1_tdcsbrk_report.py", "c6cf569eb70b65ec0ad3f1b9c5754ba73dd8efecc5f203aa4a55a4f8c7191cb0"); KEPT = ("band_power", "export_stats", "export_admission", "covariance_terms", "covariance_contrast")
EXPORT_KEYS = ("a", "c", "s", "sC", "t", "hA", "hB", "mean_r", "mean_C"); ISO = (0.01, 0.1); STAT_RTOL = 1e-9
STAGE_KEYS = ("v", "v_init", "chunks", "x_init", "fst_init", "fc_init", "x_end", "fst_end", "fc_end", "par_t", "u_t", "coef", "consts")
LABELS = dict(rate_iso="target neural rate ISO power, 0.01-0.1 Hz", bold_fixed_iso="target BOLD fluctuation power in 0.01-0.1 Hz, mean-drive normalization of the reference record",
              bold_own_iso="target BOLD fluctuation power in 0.01-0.1 Hz, own mean-drive normalization", drive_iso="target excitatory-drive ISO power, 0.01-0.1 Hz",
              reference=dict(base="the matched block-N native (no tonic state, no field): the original native mean-drive normalization", arm="the admitted D baseline of the same initial condition: the mean-drive normalization of D"))


def configure(phase):
    """The three declared assignments under which the frozen dose report admits and scores a phase."""
    require(phase in PHASES, "Unknown phase"); dr.BLOCK = BLOCK; dr.REPORT_FILES = REPORT_FILES; dr.DOSES = (ARM[phase],)


def tonic_dp():
    return MV_EQUIVALENT * float(nodes.NMM1_a[2]) / (float(nodes.NMM1_A[2]) * float(nodes.NMM1_C[2]))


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


# ------------------------------------------------------------------ tonic state, stage inputs, shadow ---------------------------------
def tonic_admission(c, res, done, ref_case, phase):
    """Independent admission of the tonic state of a record (module docstring); returns the measured facts."""
    ton = (c.get("field") or {}).get("tonic"); dp = tonic_dp(); k3 = dict(a3=float(nodes.NMM1_a[2]), A3=float(nodes.NMM1_A[2]), J3=float(nodes.NMM1_C[2]))
    require(isinstance(ton, dict) and ton.get("target") == TARGET and ton.get("mv_equivalent") == MV_EQUIVALENT and ton.get("dp_per_s") == dp and ton.get("constants") == k3, "Case does not declare the tonic state D")
    rt = res.get("tonic"); kb = res.get("kernel_boundary"); require(isinstance(rt, dict) and isinstance(kb, dict), "Result carries no tonic record")
    require(rt.get("target") == TARGET and rt.get("dp_per_s") == dp and isinstance(rt.get("p_target_native"), float) and rt.get("p_target") == rt["p_target_native"] + dp and rt.get("others_unchanged") is True,
            "Worker did not add the declared increment at the target alone")
    require(rt.get("native_p_sha") == rt.get("case_p_sha") == c.get("p_sha") and rt.get("x0_sha") == rt.get("case_x0_sha") == c.get("x0_sha"), "Native input or initial vector of the worker differs from the case hashes")
    require(kb.get("par_target") == rt["p_target"] and kb.get("x0_sha") == c.get("x0_sha") and kb.get("field_target_mv") == c["field"]["u_mv"] and kb.get("filter_init_expected") is True,
            "Kernel did not integrate the declared tonic input, field and accepted initial vector")
    require(done.get("tonic_input_target") == kb["par_target"], "Ledger tonic input differs from the result")
    rton = ((ref_case or {}).get("field") or {}).get("tonic"); require(rton == (None if phase == "base" else ton), "Tonic state of the reference differs from the design of the phase")
    return dict(target=TARGET, p_target_native=rt["p_target_native"], dp_per_s=dp, p_target=rt["p_target"], kernel_par_target=kb["par_target"], x0_sha=kb["x0_sha"], reference_tonic=(None if rton is None else rton["dp_per_s"]))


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


def admit_deep(phase, block=None, release=None, root=ROOT):
    """r1_tdcsdose_report.admit_dose under the declared assignments with the reference of the phase, then the tonic state, the export and
    the stage inputs (base) or the shadow identity (arm) of every admitted record and of nothing else. The arm phase first admits the base
    block under the release of its ledger; its admitted archives are the references."""
    root = Path(root); block = Path(block) if block else root / BLOCK_DIR[phase]; base_adm = None
    if phase == "arm":
        bb = root / BLOCK_DIR["base"]; brel = read_json(bb / "ledger.json")["rows"][0].get("release"); base_adm, base_ev = admit_deep("base", bb, brel, root)
        natives = {rec["case"]["ic"]: (str(Path(rec["provenance"]["archive"]).resolve().relative_to(root.resolve())), rec["provenance"]["sha256"]) for rec, _ in base_adm}
    else:
        natives = dr.NATIVES
    configure(phase); declared = [(ic, *ARM[phase]) for ic in ICS]; require(isinstance(release, str) and bool(release.strip()), "Explicit reviewed release required")
    admitted, ev = dr.admit_dose(block, release, root, declared=declared, natives=natives); block = Path(block).resolve(); man = read_json(block / "manifest.json"); require(man.get("phase") == phase, "Manifest belongs to another phase")
    if phase == "arm":                                                          # the frozen comparison reads decoded carrier diagnostics from a reference of this record format, which the frozen
        by = {rec["provenance"]["sha256"]: rec for rec, _ in base_adm}           # reference loader does not load; the admitted baseline record of the same archive carries them
        require(all(native["provenance"]["sha256"] in by for _, native in admitted), "Reference of an arm is not an admitted baseline"); admitted = [(record, by[native["provenance"]["sha256"]]) for record, native in admitted]
    done = {r["job"]: r for r in read_json(block / "ledger.json")["rows"] if r.get("kind") == "job_done"}; ids = [rec["case"]["id"] for rec, _ in admitted]
    for folder in ("demod",) + (("stage",) if phase == "base" else ()):
        for suffix in (".npz", ".json"):
            require({p.stem for p in (block / folder).glob("*" + suffix)} == set(ids), f"Undeclared or missing files in {folder}")
    exports = {}; tonic = {}; stage = {}; shadow = {}
    for record, native in admitted:
        c = record["case"]; cid = c["id"]; res = read_json(block / "results" / (cid + ".json")); npz = block / "records" / (cid + ".npz")
        tonic[cid] = tonic_admission(c, res, done[cid], native["case"], phase); exports[cid] = export_admission(block, c, res, done[cid], npz)
        if phase == "base":
            stage[cid] = stage_admission(block, c, res, done[cid], npz)
        else:
            bb = root / BLOCK_DIR["base"]; bid = c["native_reference"]["id"]; bdone = {r["job"]: r for r in read_json(bb / "ledger.json")["rows"] if r.get("kind") == "job_done"}[bid]
            shadow[cid] = shadow_admission(npz, bb / "records" / (bid + ".npz"), res, read_json(bb / "results" / (bid + ".json")), done[cid], bdone, c["onset"]["shadow_end"])
    ev = dict(ev, phase=phase, script_sha256=sha(__file__), frozen_report_scripts={f: sha(ROOT / f) for f in FROZEN}, tonic=tonic, diagnostic_exports=exports, stage_inputs=stage, paired_shadow_identity=shadow,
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


# ------------------------------------------------------------------ history comparison, delivered input, settling --------------------
def _lr(a, b):
    return float(np.log(a / b)) if (np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0) else None


def history_record(ic, root=ROOT):
    """The accepted ramped +2.00 mV record of 0cbd518 of an initial condition, verified against its admitted report."""
    root = Path(root); p = root / HISTORY["report"]; require(sha(p) == HISTORY["sha256"], "Admitted report of 0cbd518 differs from its pinned hash"); rep = read_json(p)
    rows = [r for r in rep["records"] if r["ic"] == ic and abs(r["u_mv"] - HISTORY["u_mv"]) < 1e-12]; require(len(rows) == 1, "Ramped +2.00 mV record of 0cbd518 missing"); r = rows[0]
    ap = root / HISTORY["folder"] / "records" / (r["id"] + ".npz"); src = r["comparison"]["sources"]; nat = dr.NATIVES[ic]
    require(sha(ap) == src["test"]["sha256"] and sha(root / nat[0]) == nat[1] == src["native"]["sha256"], "Ramped +2.00 mV archive or its native differs from the admitted report")
    return dict(id=r["id"], archive=ap, sha256=src["test"]["sha256"], native=root / nat[0], native_sha256=nat[1], release=HISTORY["release"])


def history_comparison(d_npz, d_case, ic, root=ROOT, hist=None, dp=None):
    """D against the ramped +2.00 mV record of the same initial condition, both under the mean-drive normalization of the matched native
    record (the archived fixed-normalization arrays of both records, which must carry the native mean drive bitwise). The mean-drive
    difference and its direct tonic term are reported separately; the own-normalization ratio is given only to show what it would mix in."""
    H = hist or history_record(ic, root); t = TARGET; dp = tonic_dp() if dp is None else dp; out = dict(history_record=dict(id=H["id"], sha256=H["sha256"], release=H["release"]), windows=[])
    with np.load(d_npz, allow_pickle=False) as zd, np.load(H["archive"], allow_pickle=False) as zh, np.load(H["native"], allow_pickle=False) as zn:
        ok = zn["bold_status"] == 0; require(bool(np.array_equal(zd["cn_mu"][ok], zn["bold_mu"][ok]) and np.array_equal(zh["cn_mu"][ok], zn["bold_mu"][ok]) and ok[t]), "D or the ramped record is not under the native mean-drive normalization")
        cnp = lambda z: (z["cn_power"][:, 0] if z["cn_power"].ndim == 3 else z["cn_power"]); mu = float(zn["bold_mu"][t]); bands = d_case.get("fast_measurement", {}).get("bands_hz") or []
        gi = [i for i, b in enumerate(bands) if list(b) == [25.0, 60.0]]; gi = gi[0] if len(gi) == 1 else None
        for w in range(2):
            row = dict(window=w + 1, normalization="mean drive of the matched native record, for both records", native_mean_drive_normalization=mu)
            for name, fd, fh, fn in (("bold_fluctuation_power_native_normalization", cnp(zd)[w, t], cnp(zh)[w, t], zn["power"][2, w, 0, t]), ("rate_iso_power", zd["power"][0, w, 0, t], zh["power"][0, w, 0, t], zn["power"][0, w, 0, t]),
                                     ("drive_iso_power", zd["power"][1, w, 0, t], zh["power"][1, w, 0, t], zn["power"][1, w, 0, t]), ("rate_rms", zd["rate_window"][w, t, 1], zh["rate_window"][w, t, 1], zn["rate_window"][w, t, 1]),
                                     ("rate_mean", zd["rate_window"][w, t, 0], zh["rate_window"][w, t, 0], zn["rate_window"][w, t, 0])):
                row[name] = dict(D=float(fd), ramped_plus2=float(fh), native=float(fn), log_ratio_D_over_ramped=_lr(float(fd), float(fh)), log_ratio_D_over_native=_lr(float(fd), float(fn)), log_ratio_ramped_over_native=_lr(float(fh), float(fn)))
            if gi is not None:
                row["gamma_25_60_power"] = dict(D=float(zd["fast_bandpow"][w, 0, gi, t]), ramped_plus2=float(zh["fast_bandpow"][w, 0, gi, t]), native=float(zn["fast_bandpow"][w, 0, gi, t]) if "fast_bandpow" in zn.files else None,
                                                log_ratio_D_over_ramped=_lr(float(zd["fast_bandpow"][w, 0, gi, t]), float(zh["fast_bandpow"][w, 0, gi, t])))
            row["carrier"] = dict(D_f_hz=float(zd["car_f"][w, t]), ramped_f_hz=float(zh["car_f"][w, t]), D_amplitude=float(zd["car_amp"][w, t]), ramped_amplitude=float(zh["car_amp"][w, t]), D_amplitude_cv=float(zd["car_amp_cv"][w, t]),
                                  ramped_amplitude_cv=float(zh["car_amp_cv"][w, t]), D_slips=int(zd["car_slips"][w, t]), ramped_slips=int(zh["car_slips"][w, t]), D_status=int(zd["car_f_status"][w, t]), ramped_status=int(zh["car_f_status"][w, t]))
            md, mh, mn = float(zd["mean_drive"][w, t]), float(zh["mean_drive"][w, t]), float(zn["mean_drive"][w, t]) if "mean_drive" in zn.files else None
            dd_, dh_ = float(zd["delivered_mean"][w, t]), float(zh["delivered_mean"][w, t]); rd, rh = float(zd["rate_window"][w, t, 0]), float(zh["rate_window"][w, t, 0])
            row["mean_drive"] = dict(D=md, ramped_plus2=mh, native=mn, difference_D_minus_ramped=md - mh, direct_tonic_term=dp, difference_without_tonic_term=md - mh - dp,
                                     parts=dict(local_rate_term_270_dr=270.0 * (rd - rh), incoming_mean=(dd_ - dp) - dh_, tonic=dp,
                                                note="270 times the difference of the raw-rate means and the difference of the mean incoming input (mean delivered input less the tonic input); their sum with the tonic term "
                                                     "reproduces the mean-drive difference up to the difference between raw and filtered rate means"),
                                     note="the drive of D contains the tonic increment directly, X = 270 r_f + p + C_f; the ramped record has no direct field term in X")
            own = (float(zd["power"][2, w, 0, t]), float(zh["power"][2, w, 0, t]))
            row["own_normalization_for_reference"] = dict(D=own[0], ramped_plus2=own[1], log_ratio_D_over_ramped=_lr(*own), mean_drive_factor_log=2.0 * float(np.log(float(zh["bold_mu"][t]) / float(zd["bold_mu"][t]))),
                                                          note="not the history comparison: the own-normalization ratio is the native-normalization ratio times the squared ratio of the two records' mean drives")
            tr_ = {}
            for nm, z in (("D", zd), ("ramped_plus2", zh)):
                x = float(z["mean_drive"][w, t]) / mu - 1.0; tr_[nm] = dict(normalized_mean_offset=x, fixed_bold_window_mean=float(z["cn_mean"][w, t]), ratio=(float(z["cn_mean"][w, t]) / x if abs(x) > 1e-12 else None))
            row["observation_transient"] = tr_; out["windows"].append(row)
        rr = [w["observation_transient"][nm]["ratio"] for w in out["windows"] for nm in ("D", "ramped_plus2") if w["observation_transient"][nm]["ratio"] is not None]
        out["observation_transient"] = dict(ratios=rr, relative_spread=(float((max(rr) - min(rr)) / abs(np.mean(rr))) if len(rr) > 1 else None), filter_start_s=float(d_case["onset"]["t_retain0"]), first_window_start_s=float(d_case["onset"]["windows_abs"][0][0]),
                                            note="descriptive mean-gain consistency check: the ratio of the window-mean fixed-normalization BOLD to the normalized mean-drive offset (the window-mean drive over "
                                                 "the fixed normalization, minus one), compared across the two windows and the two records. Under a fixed normalization the normalized drive has a nonzero mean, which "
                                                 "the hemodynamic filter meets as a step at the start of the retained record. Equal ratios do not bound a residual transient and do not bound contamination of the "
                                                 "0.01-0.1 Hz band")
    out["scope"] = ("history comparison: the tonic state held from initialization against the field ramped from the native state, same initial condition, same windows; two initial conditions, two repeated windows each; "
                    "the two records share the same matched native normalization and differ in onset history and in the direct tonic term of the drive")
    return out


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
def build_report(phase, admitted, ev, root=ROOT, history=True):
    """The report of an admitted phase: frozen scorer, covariance terms, and the comparisons of the phase (module docstring). history is
    switched off only by the fixture witness, whose baselines are not under the block-N normalization."""
    configure(phase); W = dr.sc_matrix(); out = dict(admission=clean(ev), phase=phase, **dr.score(admitted, W, earlier=False, root=root)); block = Path(ev["block"]); dp = tonic_dp(); extra = {}
    for record, native in admitted:
        c = record["case"]; cid = c["id"]; ra, na = record["provenance"]["archive"], native["provenance"]["archive"]; e = dict(covariance=covariance_contrast(covariance_terms(ra, na), covariance_terms(na, na)))
        e["delivered_input"] = delivered_identity(ra, na, c, W, dp if phase == "base" else 0.0)
        sp = block / "stage" / (cid + ".json"); e["settling"] = settling(ra, c, block, read_json(sp) if sp.is_file() else None)
        if phase == "base":
            if history:
                e["history_comparison"] = history_comparison(ra, c, c["ic"], root)
        else:
            e["paired_shadow_identity"] = ev["paired_shadow_identity"][cid]
        extra[cid] = e
    for r in out["records"]:
        r.update(extra[r["id"]])
    out["labels"] = LABELS; out["tonic"] = dict(dp_per_s=dp, mv_equivalent=MV_EQUIVALENT, rule="2 a3 / (A3 J3) from nodes.py", records=ev["tonic"])
    out["scope"] = (out["scope"] + " The BOLD endpoint is BOLD fluctuation power in 0.01-0.1 Hz; ISO names the neural band. Reference of this phase: " + LABELS["reference"][phase] + ". "
                    + ("The frozen scorer's incoming rows state the paired difference of p + C with p fixed; here the target's tonic input differs by the increment, which delivered_input reports separately. "
                       "The history comparison uses the original matched native mean-drive normalization for both records. " if phase == "base" else "The arm and its reference share the tonic input. ")
                    + "The dose summary keeps the frozen rule: an equal-IC mean only when both IC estimates are complete and no regime-review screen is set; the screen keeps its frozen thresholds.")
    return clean(out)


def report_phase(phase, release, block=None, root=ROOT):
    admitted, ev = admit_deep(phase, block, release, root); return build_report(phase, admitted, ev, root)


def markdown_report(report):
    def f(x, fmt="+.3f"):
        return "—" if x is None else format(x, fmt)
    def pair(vals, fmt="+.3f"):
        return " / ".join(f(v, fmt) for v in vals)
    ph = report["phase"]; ad = report["admission"]; ref = LABELS["reference"][ph]; name = "D (tonic baseline)" if ph == "base" else "D−1 (−1.00 mV from D)"
    L = [f"# PING+ deep tonic state at target 25: {name}", "", f"Release `{ad['release']}`: {ad['admitted']} of {ad['declared']} declared records admitted; at most {ad['max_concurrent']} concurrent workers. "
         f"Tonic increment {report['tonic']['dp_per_s']:.6f} s⁻¹ at the target, from 2 a₃/(A₃J₃).", "", report["scope"], "",
         f"Every entry is window 1 / window 2 of one trajectory against its reference: {ref}. Log ratios are natural logarithms; — marks an unresolved power, never a floored ratio. "
         "The regime-review screen is a screen, not a demonstrated transition; its thresholds are the frozen ones.", "",
         "| IC | Record | Neural rate ISO power, log ratio | BOLD fluctuation power in 0.01–0.1 Hz, mean-drive normalization of the reference, log ratio | the same, own mean-drive normalization | "
         "Rate RMS, log ratio | Mean rate change (%) | 25–60 Hz power ratio | Carrier (Hz) | Screen |", "|---:|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(report["records"], key=lambda x: ICS.index(x["ic"])):
        w = r["metrics"]["windows"]
        L.append(f"| {r['ic']} | {name} | {pair([v['endpoints']['rate_iso']['log_ratio'] for v in w])} | {pair([v['endpoints']['bold_fixed_iso']['log_ratio'] for v in w])} | {pair([v['endpoints']['bold_own_iso']['log_ratio'] for v in w])} | "
                 f"{pair([v['rate']['target_rms_log_ratio'] for v in w])} | {pair([100 * v['rate']['target_mean_rel'] for v in w], '+.2f')} | {pair([v['regime']['target_gamma_ratio'] for v in w], '.3f')} | "
                 f"{pair([v['regime']['compact_target_f_hz'] for v in w], '.3f')} | {' / '.join('screened' if v['regime']['regime_review_screen'] else 'clear' for v in w)} |")
    if ph == "base" and all("history_comparison" in r for r in report["records"]):
        L += ["", "History comparison: D against the ramped +2.00 mV record of release 0cbd518 of the same initial condition, both under the mean-drive normalization of the matched native record. "
              "Log ratios are D over the ramped record, window 1 / window 2. The mean-drive difference is given with its direct tonic term apart.", "",
              "| IC | BOLD fluctuation power in 0.01–0.1 Hz, native mean-drive normalization, log ratio | Neural rate ISO power, log ratio | Rate RMS, log ratio | Mean rate, log ratio | Mean drive D − ramped (s⁻¹) | "
              "direct tonic term (s⁻¹) | difference without it (s⁻¹) | BOLD power, own normalization, log ratio (not the comparison) |", "|---:|---|---|---|---|---|---|---|---|"]
        for r in sorted(report["records"], key=lambda x: ICS.index(x["ic"])):
            w = r["history_comparison"]["windows"]
            L.append(f"| {r['ic']} | {pair([v['bold_fluctuation_power_native_normalization']['log_ratio_D_over_ramped'] for v in w])} | {pair([v['rate_iso_power']['log_ratio_D_over_ramped'] for v in w])} | "
                     f"{pair([v['rate_rms']['log_ratio_D_over_ramped'] for v in w])} | {pair([v['rate_mean']['log_ratio_D_over_ramped'] for v in w], '+.4f')} | {pair([v['mean_drive']['difference_D_minus_ramped'] for v in w], '+.3f')} | "
                     f"{pair([v['mean_drive']['direct_tonic_term'] for v in w], '.3f')} | {pair([v['mean_drive']['difference_without_tonic_term'] for v in w], '+.3f')} | {pair([v['own_normalization_for_reference']['log_ratio_D_over_ramped'] for v in w])} |")
    L += ["", "Settling, as block means over time of the all-parcel filtered rate (archived segment diagnostics): the last block of the shadow interval, the block before the first scored window, and the two scored windows.", "",
          "| IC | Last shadow block | Block before window 1 | Window 1 mean | Window 2 mean |", "|---:|---|---|---|---|"]
    for r in sorted(report["records"], key=lambda x: ICS.index(x["ic"])):
        s = r["settling"]; b = s["all_parcel_filtered_rate"]; w1, w2 = s["windows_abs"]; pick = lambda t1: next((x["mean"] for x in b if abs(x["t1"] - t1) < 1e-6), None)
        mean_in = lambda lo, hi: (float(np.mean([x["mean"] for x in b if x["t0"] >= lo - 1e-6 and x["t1"] <= hi + 1e-6])) if any(x["t0"] >= lo - 1e-6 and x["t1"] <= hi + 1e-6 for x in b) else None)
        L.append(f"| {r['ic']} | {f(pick(s['shadow_end']), '.5f')} | {f(pick(w1[0]), '.5f')} | {f(mean_in(*w1), '.5f')} | {f(mean_in(*w2), '.5f')} |")
    L += ["", "The JSON retains, for every record and window, the frozen scorer's powers and regime evidence, the covariance terms, the delivered-input identity with the tonic term, the block statistics of the target "
          "(gamma envelope, slow rate and, on a baseline, raw rate and incoming input from the retained stage inputs over the whole record), and the identity and checks of every export and stage file.", ""]
    return "\n".join(L)


# ------------------------------------------------------------------ witnesses ---------------------------------------------------------
def fixture_records(fix_dir, phase):
    """The frozen record admission, the frozen physical check and this script's tonic, export, stage and shadow checks on the saved fixture
    records of the worker (real archives, results, exports and stage files on the compressed schedule, read only, under the pins of
    fixture.json, which must equal the current sources); the scratch streams of each record with adapters against those of its replay
    through the plain worker, by the hashes the two workers recorded; then the frozen scorer on D against the untreated native and on
    D-1 against D, the production report path (build_report and markdown_report, without the history comparison) on the admitted
    fixture records of both phases, and refusals of altered copies. The fixture ledger carries exit code and hashes; the other ledger fields that the admissions read are
    taken from the result."""
    fix = Path(fix_dir).resolve(); led = read_json(fix / "ledger.json")["rows"]; fxj = read_json(ROOT / BLOCK_DIR[phase] / "fixture.json"); pins = fxj.get("pins") or {}; ids = fxj["ids"]; recs = []; loaded = {}
    require(fxj.get("pass_all") is True and pins and all(sha(tr.repo_path(k, ROOT)) == v for k, v in pins.items()), "Fixture did not pass or its pins differ from the current sources")
    def row_of(cid):
        row = [r for r in led if r.get("kind") == "job_done" and r.get("job") == cid and r.get("dir") == "."]; require(len(row) == 1, f"Fixture record {cid} is not one accepted record"); return row[0]
    def done_of(cid, res):
        row = row_of(cid); de = res.get("diagnostic_export") or {}; sg = res.get("stage_inputs") or {}
        return dict(job=cid, exit_code=row.get("exit_code"), problems=[], npz_sha256=res.get("npz_sha256"), witnesses=res.get("witnesses"), retention=res.get("retention"), diagnostic_export_sha256=row.get("diagnostic_export_sha256"),
                    diagnostic_export_sidecar_sha256=de.get("sidecar_sha256"), stage_inputs_sha256=row.get("stage_inputs_sha256"), stage_inputs_sidecar_sha256=sg.get("sidecar_sha256"), shadow_chain_sha256=row.get("shadow_chain_sha256"),
                    tonic_input_target=(res.get("kernel_boundary") or {}).get("par_target"))
    for kind in ("untreated_native", "D", "D_minus1"):
        for ic in ICS:
            cid = ids[kind][str(ic)]; cp = fix / "cases" / (cid + ".json"); c = read_json(cp); res = read_json(fix / "results" / (cid + ".json")); npz = fix / "records" / (cid + ".npz"); require(res.get("status") == "ok", f"Fixture record {cid} failed")
            dn = done_of(cid, res); rec = tr.load_admitted_record(fix, c, res, dn, dict(job=cid, case_sha=sha(cp)), pins); pp = dr.physical_problems(npz, c, res)
            require(not pp, "Physical or delivery acceptance failed on a fixture record: " + "; ".join(pp)); loaded[(kind, ic)] = (rec, c, res, dn, npz)
            row = dict(id=cid, kind=kind, ic=ic, arm=c["filter"]["arm"], u_mv=c["field"]["u_mv"], tonic=bool((c.get("field") or {}).get("tonic")), frozen_record_admission=True, frozen_physical_check=True, npz_sha256=res.get("npz_sha256"))
            if kind != "untreated_native":
                refkind = "untreated_native" if kind == "D" else "D"; rc_ = loaded[(refkind, ic)][1]
                row["tonic_admission"] = tonic_admission(c, res, dn, rc_, "base" if kind == "D" else "arm"); e = export_admission(fix, c, res, dn, npz)
                row.update(export_sha256=e["sha256"], export_bytes=e["bytes"], export_max_dev=e["all_parcel_statistics_max_dev"], target_traces_bitwise=e["target_traces_bitwise"])
                if kind == "D":
                    s = stage_admission(fix, c, res, dn, npz)                 # every chunk of the baseline in plain Python
                    row.update(stage_sha256=s["sha256"], stage_bytes=s["bytes"], stage_admission={k: s[k] for k in ("steps", "chunks", "par_t", "delivered_mean_max_rel_dev", "exported_mean_incoming_rel_dev", "independent_chunk_replay", "independent_chunks_replayed", "post_step_equals_next_first_stage_at_every_step", "worker_self_replay")})
                else:
                    b = loaded[("D", ic)]; row["shadow_admission"] = shadow_admission(npz, b[4], res, b[2], dn, b[3], c["onset"]["shadow_end"])
            recs.append(row)
    streams = {}                                                                # every scratch stream of a record with adapters against its replay through the plain worker, by the hashes of the two results
    for kind in ("D", "D_minus1"):
        for ic in ICS:
            cid = ids[kind][str(ic)]; res = loaded[(kind, ic)][2]; plain = read_json(fix / "plain" / "results" / (cid + ".json")); name = lambda s_: Path(s_["path"]).name.replace(cid + "_", "")
            a = {name(s_): (s_["bytes"], s_["sha256"]) for s_ in res["raw_sources"]}; b = {name(s_): (s_["bytes"], s_["sha256"]) for s_ in plain["raw_sources"]}
            require(plain.get("status") == "ok" and a == b and len(a) >= 5 and res["npz_sha256"] != "" and sha(fix / "plain" / "records" / (cid + ".npz")) == plain["npz_sha256"], f"Scratch streams of {cid} differ between the record with adapters and its plain replay")
            streams[cid] = dict(kind=kind, ic=ic, streams=sorted(a), bytes=sum(v[0] for v in a.values()), equal_with_and_without_adapters=True)
    W = dr.sc_matrix(); scored = []                                              # the frozen scorer on real worker outputs: D against the untreated native, D-1 against D
    for kind, refkind in (("D", "untreated_native"), ("D_minus1", "D")):
        for ic in ICS:
            rec, c, res, dn, npz = loaded[(kind, ic)]; refrec = loaded[(refkind, ic)]; native = refrec[0]; tr.fixed_native_view(rec, native)   # the admitted reference record, as in the arm phase
            cr = tr.compare(rec, native, W); m = clean(dr.record_metrics(rec, native, cr, W, float(c["G"]))); di = delivered_identity(npz, refrec[4], c, W, tonic_dp() if kind == "D" else 0.0)
            st = settling(npz, c, fix, read_json(fix / "stage" / (c["id"] + ".json")) if kind == "D" else None)
            scored.append(dict(kind=kind, ic=ic, reference=refkind, bold_fixed_iso_log_ratio=[w["endpoints"]["bold_fixed_iso"]["log_ratio"] for w in m["windows"]], rate_iso_log_ratio=[w["endpoints"]["rate_iso"]["log_ratio"] for w in m["windows"]],
                               target_mean_rel=[w["rate"]["target_mean_rel"] for w in m["windows"]], target_gamma_ratio=[w["regime"]["target_gamma_ratio"] for w in m["windows"]],
                               regime_review_screen=[w["regime"]["regime_review_screen"] for w in m["windows"]], compact_target_f_hz=[w["regime"]["compact_target_f_hz"] for w in m["windows"]],
                               frozen_transmission_identity_max_abs=[w["incoming"]["window"]["transmission_identity_max_abs"] for w in m["windows"]], delivered_input=di,
                               mean_drive_log_ratio=m["mean_drive_normalization_interval"]["log_ratio"], settling_blocks=dict(all_parcel=len(st["all_parcel_filtered_rate"]), target_export=len(st.get("target_export") or []), target_summary=st.get("target_summary"))))
            require(max(r_["identity_with_tonic_term_max_abs"] for r_ in di) < 1e-6, "Delivered-input identity with the tonic term failed on a fixture record")
    path = {}                                                                   # the production report path (build_report, markdown_report) on the admitted fixture records of each phase
    for ph, kind, refkind in (("base", "D", "untreated_native"), ("arm", "D_minus1", "D")):
        adm = [(loaded[(kind, ic)][0], loaded[(refkind, ic)][0]) for ic in ICS]; byid = {r_["id"]: r_ for r_ in recs}
        evl = dict(block=str(fix), release="fixture", admitted=len(adm), declared=len(adm), max_concurrent=2, tonic={rec["case"]["id"]: byid[rec["case"]["id"]]["tonic_admission"] for rec, _ in adm},
                   paired_shadow_identity={rec["case"]["id"]: byid[rec["case"]["id"]].get("shadow_admission") for rec, _ in adm})
        rp_ = build_report(ph, adm, evl, ROOT, history=False); md = markdown_report(rp_); name = "D (tonic baseline)" if ph == "base" else "D−1 (−1.00 mV from D)"
        require(len(rp_["records"]) == len(ICS) and all(all(k in r_ for k in ("metrics", "comparison", "covariance", "delivered_input", "settling")) for r_ in rp_["records"]) and [d["arm"] for d in rp_["doses"]] == [ARM[ph][0]]
                and md.count(f"| {name} |") == len(ICS) and "BOLD fluctuation power in 0.01–0.1 Hz" in md and "BOLD ISO" not in md and "Settling" in md and (ph == "base" or all(r_.get("paired_shadow_identity") for r_ in rp_["records"])),
                "Report path on the fixture records is incomplete or mislabeled")
        ds = rp_["doses"][0]
        path[ph] = dict(records=[r_["id"] for r_ in rp_["records"]], dose_entry=ds["arm"], regime_screens=ds["regime_screens"], equal_ic_mean={k: v["value"] for k, v in ds["equal_ic_mean"].items()},
                        equal_ic_mean_withheld={k: v["reason"] for k, v in ds["equal_ic_mean"].items() if v["value"] is None}, markdown_lines=len(md.split("\n")),
                        covariance_total_variance_ratio=[[w["variance_ratio"]["total"] for w in r_["covariance"]] for r_ in rp_["records"]], fc_mean_change=[[w["fc_mean_change"] for w in r_["covariance"]] for r_ in rp_["records"]])
    configure(phase)
    refused = {}                                                                # refusals of this script's own checks on altered copies of the IC-1402 fixture baseline and arm
    def refuse(name, fn):
        try:
            fn()
        except (ValueError, KeyError, FileNotFoundError) as e:
            refused[name] = f"{type(e).__name__}: {e}"[:200]
        else:
            raise AssertionError(f"Admission accepted: {name}")
    rec, c, res, dn, npz = loaded[("D", 1402)]; cid = c["id"]; nat_c = loaded[("untreated_native", 1402)][1]
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcsdeep_report_") as tmp:
        t = Path(tmp)
        for d in ("stage", "demod"):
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
    refuse("tonic_other_declared_increment", lambda: tonic_admission(dict(c, field=dict(c["field"], tonic=dict(c["field"]["tonic"], dp_per_s=61.54))), res, dn, nat_c, "base"))
    refuse("tonic_result_native_input", lambda: tonic_admission(c, dict(res, kernel_boundary=dict(res["kernel_boundary"], par_target=res["tonic"]["p_target_native"])), dn, nat_c, "base"))
    refuse("tonic_reference_with_tonic_state", lambda: tonic_admission(c, res, dn, c, "base"))
    refuse("tonic_ledger_differs", lambda: tonic_admission(c, res, dict(dn, tonic_input_target=0.0), nat_c, "base"))
    a = loaded[("D_minus1", 1402)]; b = loaded[("D", 1402)]; se = a[1]["onset"]["shadow_end"]
    refuse("arm_reference_without_tonic_state", lambda: tonic_admission(a[1], a[2], a[3], nat_c, "arm"))
    refuse("shadow_chain_differs", lambda: shadow_admission(a[4], b[4], dict(a[2], shadow_state=dict(a[2]["shadow_state"], chain_sha256="0" * 64)), b[2], a[3], b[3], se))
    refuse("shadow_against_the_untreated_native", lambda: shadow_admission(a[4], loaded[("untreated_native", 1402)][4], a[2], b[2], a[3], b[3], se))
    refuse("shadow_arm_against_itself", lambda: shadow_admission(a[4], a[4], a[2], b[2], a[3], b[3], se))
    try:
        where = str(fix.relative_to(ROOT))
    except ValueError:
        where = str(fix)
    return dict(status="pass", folder=where, fixture_pins_equal_current_sources=True, records=recs, scratch_streams=streams, frozen_scorer_on_fixture=scored, report_path_on_fixture=path, refusals=refused,
                scope="saved compressed fixture records of the worker, read only; evidence on the report's read path and checks, not on the tonic state: the fixture is one tenth of the production length and its "
                      "numbers are implementation values")


def manifest_admission(block_dir, phase, release="witness-release"):
    """The frozen admission (r1_tdcsdose_report.admit_dose under this script's assignments, the declared table and the references of the
    phase) on copies of the phase's real manifest, queue, checks and fixture, with a ledger of the launcher's shape (opening bound to the
    queue, manifest, pins, report pins and worker count; two starts in queue order; two completions; closing) and no records. Every
    manifest- and ledger-level requirement must pass: the first refusal must be the absent case files, and, once the queued cases are
    written as the launcher writes them, the absent results. No record-level requirement is exercised here."""
    configure(phase); src = Path(block_dir).resolve(); firsts = []; declared = [(ic, *ARM[phase]) for ic in ICS]
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcsdeep_manifest_") as tmp:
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
    """The functions kept from the bracket report against that source, read as text and not imported."""
    path = ROOT / BRACKET_REPORT[0]; src = path.read_text(); tree = ast.parse(src); rows = {}
    for nm in KEPT:
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == nm); rows[nm] = bool(ast.get_source_segment(src, node) == inspect.getsource(globals()[nm]).rstrip("\n"))
    require(all(rows.values()) and sha(path) == BRACKET_REPORT[1], "A function kept from the bracket report differs from its source, or that source changed")
    return dict(source=BRACKET_REPORT[0], sha256=BRACKET_REPORT[1], textually_equal=rows)


def witnesses(phase, fixture_dir=None, block_dir=None):
    """The frozen admission witnesses of r1_tdcsdose_report under this script's assignments, the history comparison on the accepted records,
    the plain-Python chunk against the model equations and, when the folders are given, the admission of the real fixture records and of
    the phase's real manifest; no simulation."""
    configure(phase)
    out = dict(phase=phase, script_sha256=sha(__file__), frozen_report_scripts={f: sha(ROOT / f) for f in FROZEN}, assignments=dict(BLOCK=dr.BLOCK, REPORT_FILES=list(dr.REPORT_FILES), DOSES=[list(d) for d in dr.DOSES]))
    require(out["frozen_report_scripts"] == FROZEN and dr.BLOCK == BLOCK and tuple(dr.REPORT_FILES) == REPORT_FILES and tuple(dr.DOSES) == (ARM[phase],), "Frozen report scripts or assignments differ")
    out["kept_functions"] = kept_functions()
    out["tonic_increment"] = dict(dp_per_s=tonic_dp(), a3=float(nodes.NMM1_a[2]), A3=float(nodes.NMM1_A[2]), J3=float(nodes.NMM1_C[2]), rule="2 a3 / (A3 J3) from nodes.py")
    out["frozen_admission_rules"] = dr.admission_witnesses()
    aw = ROOT / "notes/2026-11-27_klaus_tdcsdose" / "report_witness.json"; awd = read_json(aw)
    out["summary_rules_reused"] = dict(file=str(aw.relative_to(ROOT)), sha256=sha(aw), script_sha256=awd.get("script_sha256"), status=awd.get("status"),
                                       note="the IC-estimate, regime-label and cross-IC rules of r1_tdcsdose_report are dose-independent code of the frozen script; its own witnesses name the dose-sweep arms and are not rerun here")
    require(awd.get("status") == "pass" and awd.get("script_sha256") == FROZEN[REPORT_FILES[1]], "Accepted report witnesses missing or run on another script")
    hist = {}                                                                   # the history comparison on accepted records: each ramped +2.00 mV record against itself must be null
    for ic in ICS:
        H = history_record(ic); cs = read_json(ROOT / HISTORY["folder"] / "cases" / (H["id"] + ".json")); hc = history_comparison(H["archive"], cs, ic, hist=H, dp=0.0)
        null = all(w[k]["log_ratio_D_over_ramped"] == 0.0 for w in hc["windows"] for k in ("bold_fluctuation_power_native_normalization", "rate_iso_power", "rate_rms", "rate_mean")) and all(w["mean_drive"]["difference_D_minus_ramped"] == 0.0 for w in hc["windows"])
        require(null and hc["observation_transient"]["relative_spread"] is not None, "History comparison of a record with itself is not null")
        hist[str(ic)] = dict(id=H["id"], sha256=H["sha256"], self_comparison_null=True, bold_native_normalization_log_ratio_ramped_over_native=[w["bold_fluctuation_power_native_normalization"]["log_ratio_ramped_over_native"] for w in hc["windows"]],
                             observation_transient_ratios=hc["observation_transient"]["ratios"], observation_transient_relative_spread=hc["observation_transient"]["relative_spread"])
    out["history_comparison"] = dict(source=HISTORY, records=hist, scope="rule test on the accepted ramped +2.00 mV records of 0cbd518: each against itself gives null ratios and a null mean-drive difference; the listed ratios to the "
                                                                              "native are values of those accepted records, recomputed from their archives, and no evidence on the tonic state")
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
