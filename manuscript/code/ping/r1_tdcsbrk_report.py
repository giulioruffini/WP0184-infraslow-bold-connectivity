"""Analysis-only report for the PING+ polarization bracket (r1_tdcsbrk.py: +1.50 and +2.50 mV at target 25, both initial conditions);
no simulation driver is imported or executed. This file is r1_tdcsext_report.py (635fe24e...) of release 0cbd518 with the dose table and
the names of the block changed, two accepted comparison sources instead of one, and the BOLD normalization named in the tables; the
unified diff is saved in the block folder.

Admission and scoring reuse r1_tdcsdose_report.py (0ad6efe8...) and r1_tdcs_report.py (7c5efece...) unchanged, under three declared
assignments to r1_tdcsdose_report module globals (configure()): BLOCK = "fit_tdcsbrk", REPORT_FILES = this script and the two frozen
report scripts, DOSES = the two offsets of this block. admit_dose then admits a complete closed block only: pinned queue, manifest and
ledger; every queued case's IC, arm and dose against the declared table in the declared order; target 25, no filter; windows,
normalization, length and onset of the accepted PING+ protocol; the matched block-N native of its IC; the explicit release; worker and
report pins; checks and fixture passing on the pins; one opening and one completion, starts in queue order, at most the declared number
of concurrent jobs, no failed, skipped or stopped job; 82 physical nodes and no negative delivered sample, read from each archive.

Added here: the diagnostic export of every record (export_admission, an implementation independent of the worker's). The case declares
it; file, result, sidecar and ledger carry one SHA-256; the sidecar and the result name the archive hash; keys, shapes, dtypes and finite
values; the uniform 20-Hz grid inside the retained record; time vector and target traces bitwise equal to the archived tgt_demod_t, tgt_a
and tgt_c; and, in the guarded diagnostic windows, the archived all-parcel statistics car_amp, car_amp_cv, car_slips, beat_pa, beat_pc,
beat_iso_s and beat_iso_sC recomputed from the exported a, c, s and sC. A missing, undeclared, altered or mismatched export refuses the block.

Report: the frozen scorer (r1_tdcsdose_report.score) per record and window against the matched native; the exact local/incoming BOLD
covariance terms of the target under the native normalization (the convention of Kaiti's covariance_followup.py) with the split of its FC
into the two target-component terms (her fc_design_review.py); and the accepted +1.00 mV records of release 3b3cfe4 and +2.00 mV records
of release 0cbd518 beside the new ones, read from their admitted reports by hash, their covariance terms recomputed from the
hash-verified archives. The tables show every window of every initial condition separately. The JSON also keeps the frozen dose summary
(r1_tdcsdose_report.dose_summary), whose equal-IC mean exists only when both IC estimates are complete and no regime-review screen is set
in any window. The BOLD endpoint is named BOLD fluctuation power in 0.01-0.1 Hz; ISO is kept for neural signals. The tables name its
normalization, the mean drive of the matched native record, and give the log ratio under each record's own mean drive beside it. An
unresolved power is never floored into a ratio. A regime-review screen set at +2.50 mV (the 25-60 Hz power ratio of the target may exceed
the frozen bound of 10) is an outcome to report: no threshold is revised, and no pooled mean is formed where the screen is set.

Witnesses (--witness): the admission rules on temporary synthetic blocks, and, with --fixture-dir, the frozen record admission
(r1_tdcs_report.load_admitted_record), the frozen physical check and export_admission on the saved fixture records of the worker, whose
archives, results and exports r1_tdcs.record_tdcs and the retention adapter wrote; and, with --block-dir, the frozen admission on the
real manifest, queue, checks and fixture of the block with a ledger of the launcher's shape and no records, which must pass every
manifest- and ledger-level requirement and refuse first at the absent case and result files. The launch gate requires both.

    ../.venv/bin/python r1_tdcsbrk_report.py --witness [--fixture-dir FIXTURE_DIR] [--block-dir BLOCK_DIR] [--output evidence.json]
    ../.venv/bin/python r1_tdcsbrk_report.py --report BLOCK_DIR --release RELEASE --output report.json
"""
from __future__ import annotations
import argparse, copy, json, tempfile
from pathlib import Path
import numpy as np
import r1_tdcsdose_report as dr
import r1_tdcs_report as tr

ROOT = tr.ROOT; TARGET = tr.TARGET; sha = tr.sha; require = tr.require; read_json = tr.read_json; clean = tr.clean
BLOCK = "fit_tdcsbrk"; DOSES = (("pol150", 1.50), ("pol250", 2.50)); ICS = (1402, 1401); DECLARED = [(ic, a, u) for ic in ICS for a, u in DOSES]
REPORT_FILES = ("manuscript/code/ping/r1_tdcsbrk_report.py", "manuscript/code/ping/r1_tdcsdose_report.py", "manuscript/code/ping/r1_tdcs_report.py")
FROZEN = {"manuscript/code/ping/r1_tdcsdose_report.py": "0ad6efe834a101885caa246a34a74116a194ce15ad1364051b4a00b2ed96c9c1", "manuscript/code/ping/r1_tdcs_report.py": "7c5efece4a5b44bf1e604210242c18e43d220f50dc9c37f16726bbfb725ea51a"}
ACCEPTED = (dict(report="notes/2026-11-27_klaus_tdcsdose/analysis_report.json", sha256="5dee41088073aefb48b7cc698cac842f7f30a1caf6617a89a6bc93124049fd40", release="3b3cfe4", folder="notes/2026-11-27_klaus_tdcsdose", doses=(1.0,)),
            dict(report="notes/2026-11-28_klaus_tdcsext/analysis_report.json", sha256="d580b0be8058f0ec73788acc8180c941ef53d08b332ee97cf95e0c950ea70ef9", release="0cbd518", folder="notes/2026-11-28_klaus_tdcsext", doses=(2.0,)))
EXPORT_KEYS = ("a", "c", "s", "sC", "t", "hA", "hB", "mean_r", "mean_C"); ISO = (0.01, 0.1); STAT_RTOL = 1e-9; BLOCK_DIR = "notes/2026-11-28_klaus_tdcsbrk"
LABELS = dict(rate_iso="target neural rate ISO power, 0.01-0.1 Hz", bold_fixed_iso="target BOLD fluctuation power in 0.01-0.1 Hz, matched native normalization",
              bold_own_iso="target BOLD fluctuation power in 0.01-0.1 Hz, own normalization", drive_iso="target excitatory-drive ISO power, 0.01-0.1 Hz")


def configure():
    """The three declared assignments under which the frozen dose report admits and scores this block."""
    dr.BLOCK = BLOCK; dr.REPORT_FILES = REPORT_FILES; dr.DOSES = DOSES


configure()


# ------------------------------------------------------------------ diagnostic export -------------------------------------------------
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


def admit_ext(block, release, root=ROOT, declared=DECLARED, natives=dr.NATIVES):
    """r1_tdcsdose_report.admit_dose under the declared assignments, then the diagnostic export of every admitted record and of nothing else."""
    admitted, ev = dr.admit_dose(block, release, root, declared=declared, natives=natives); block = Path(block).resolve()
    done = {r["job"]: r for r in read_json(block / "ledger.json")["rows"] if r.get("kind") == "job_done"}; ids = [rec["case"]["id"] for rec, _ in admitted]
    for suffix in (".npz", ".json"):
        require({p.stem for p in (block / "demod").glob("*" + suffix)} == set(ids), "Undeclared or missing diagnostic export")
    exports = {}
    for record, _ in admitted:
        c = record["case"]; cid = c["id"]; exports[cid] = export_admission(block, c, read_json(block / "results" / (cid + ".json")), done[cid], block / "records" / (cid + ".npz"))
    ev = dict(ev, script_sha256=sha(__file__), frozen_report_scripts={f: sha(ROOT / f) for f in FROZEN}, diagnostic_exports=exports)
    require(ev["frozen_report_scripts"] == FROZEN, "Frozen report scripts differ from their reviewed hashes")
    return admitted, ev


# ------------------------------------------------------------------ covariance terms and the accepted comparison ---------------------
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


def accepted_comparison(root=ROOT):
    """The accepted +1.00 mV records of 3b3cfe4 and +2.00 mV records of 0cbd518: scored rows from their admitted reports (hash-checked),
    covariance terms recomputed from their hash-verified archives. Not rerun."""
    root = Path(root); rows = []
    for acc in ACCEPTED:
        p = root / acc["report"]; require(sha(p) == acc["sha256"], f"Accepted report of {acc['release']} differs from its pinned hash"); rep = read_json(p); n0 = len(rows)
        for r in rep["records"]:
            if not any(abs(r["u_mv"] - u) < 1e-12 for u in acc["doses"]):
                continue
            src = r["comparison"]["sources"]; ap = root / acc["folder"] / "records" / (r["id"] + ".npz"); nat = dr.NATIVES[r["ic"]]; npth = root / nat[0]
            require(sha(ap) == src["test"]["sha256"] and sha(npth) == nat[1] == src["native"]["sha256"], "Accepted archive or its native differs from the admitted report")
            rows.append(dict(id=r["id"], arm=r["arm"], u_mv=r["u_mv"], ic=r["ic"], release=acc["release"], metrics=r["metrics"],
                             target_seed=[w["observables"]["BOLD_fixed_native"]["target_seed"] for w in r["comparison"]["windows"]],
                             covariance=covariance_contrast(covariance_terms(ap, npth), covariance_terms(npth, npth)), archive_sha256=src["test"]["sha256"]))
        require(len(rows) - n0 == len(acc["doses"]) * len(ICS), f"Accepted comparison records of {acc['release']} missing")
    return dict(sources=[dict(report=a["report"], sha256=a["sha256"], release=a["release"], doses=list(a["doses"])) for a in ACCEPTED], rows=rows,
                scope="accepted records of 3b3cfe4 and 0cbd518, not rerun; same scorer, same matched natives")


def build_report(admitted, ev, root=ROOT):
    """The report of an admitted block: frozen scorer, covariance terms, labels and the accepted comparison rows."""
    out = dict(admission=clean(ev), **dr.score(admitted, dr.sc_matrix(), earlier=False, root=root)); cov = {}
    for record, native in admitted:
        cov[record["case"]["id"]] = covariance_contrast(covariance_terms(record["provenance"]["archive"], native["provenance"]["archive"]), covariance_terms(native["provenance"]["archive"], native["provenance"]["archive"]))
    for r in out["records"]:
        r["covariance"] = cov[r["id"]]
    out["labels"] = LABELS; out["accepted_comparison"] = accepted_comparison()
    out["scope"] = (out["scope"] + " The BOLD endpoint is BOLD fluctuation power in 0.01-0.1 Hz; ISO names the neural band. Each new record is shown beside its matched native, the accepted +1.00 mV record "
                    "of 3b3cfe4 and the accepted +2.00 mV record of 0cbd518 of the same initial condition, window by window. The dose summary keeps the frozen rule: an equal-IC mean only when both IC estimates "
                    "are complete and no regime-review screen is set; the screen keeps its frozen thresholds.")
    return clean(out)


def report_block(block, release, root=ROOT):
    admitted, ev = admit_ext(block, release, root); return build_report(admitted, ev, root)


def markdown_report(report):
    def f(x, fmt="+.3f"):
        return "—" if x is None else format(x, fmt)
    def pair(vals, fmt="+.3f"):
        return " / ".join(f(v, fmt) for v in vals)
    rows = []
    for r in report["records"]:
        rows.append(dict(u=r["u_mv"], ic=r["ic"], src="this block", m=r["metrics"], seed=[w["observables"]["BOLD_fixed_native"]["target_seed"] for w in r["comparison"]["windows"]], cov=r["covariance"]))
    for r in report["accepted_comparison"]["rows"]:
        rows.append(dict(u=r["u_mv"], ic=r["ic"], src=f"accepted {r['release']}", m=r["metrics"], seed=r["target_seed"], cov=r["covariance"]))
    rows.sort(key=lambda x: (ICS.index(x["ic"]), x["u"])); ad = report["admission"]
    L = ["# PING+ polarization bracket at target 25: +1.50 and +2.50 mV", "", f"Release `{ad['release']}`: {ad['admitted']} of {ad['declared']} declared records admitted with their all-parcel diagnostic exports; "
         f"at most {ad['max_concurrent']} concurrent workers.", "", report["scope"], "",
         "Every entry is window 1 / window 2 of one trajectory against its matched native (no offset, same initial condition). Log ratios are natural logarithms; — marks an unresolved power, never a floored ratio. "
         "The regime-review screen is a screen, not a demonstrated transition; its thresholds are the frozen ones. The BOLD columns name their normalization: the mean drive of the matched native record, "
         "which is the primary convention, and each record's own mean drive.", "",
         "| IC | Offset (mV) | Source | Neural rate ISO power, log ratio | BOLD fluctuation power in 0.01–0.1 Hz, matched native mean-drive normalization, log ratio | the same, own mean-drive normalization | "
         "Rate RMS, log ratio | Mean rate change (%) | 25–60 Hz power ratio | Carrier (Hz) | Screen |",
         "|---:|---:|---|---|---|---|---|---|---|---|---|"]
    for x in rows:
        w = x["m"]["windows"]
        L.append(f"| {x['ic']} | {x['u']:+.2f} | {x['src']} | {pair([v['endpoints']['rate_iso']['log_ratio'] for v in w])} | {pair([v['endpoints']['bold_fixed_iso']['log_ratio'] for v in w])} | "
                 f"{pair([v['endpoints']['bold_own_iso']['log_ratio'] for v in w])} | "
                 f"{pair([v['rate']['target_rms_log_ratio'] for v in w])} | {pair([100 * v['rate']['target_mean_rel'] for v in w], '+.2f')} | {pair([v['regime']['target_gamma_ratio'] for v in w], '.3f')} | "
                 f"{pair([v['regime']['compact_target_f_hz'] for v in w], '.3f')} | {' / '.join('screened' if v['regime']['regime_review_screen'] else 'clear' for v in w)} |")
    L += ["", "Target BOLD variance by component under the matched native normalization, and the mean FC of the target with the other 81 parcels, each as window 1 / window 2. The component terms are exact "
          "same-trajectory algebra, not causal fractions.", "",
          "| IC | Offset (mV) | Source | Total variance / native | Local component / native | Incoming component / native | Mean FC change | through the local component | through the incoming component | FC map r with native |",
          "|---:|---:|---|---|---|---|---|---|---|---|"]
    for x in rows:
        c = x["cov"]
        L.append(f"| {x['ic']} | {x['u']:+.2f} | {x['src']} | {pair([v['variance_ratio']['total'] for v in c], '.2f')} | {pair([v['variance_ratio']['local'] for v in c], '.2f')} | {pair([v['variance_ratio']['incoming'] for v in c], '.2f')} | "
                 f"{pair([v['fc_mean_change'] for v in c])} | {pair([v['fc_local_term_mean_change'] for v in c])} | {pair([v['fc_incoming_term_mean_change'] for v in c])} | {pair([v['fc_r_native'] for v in c], '.2f')} |")
    L += ["", "The JSON retains, for every new record and window, the absolute and relative powers (neural rate, drive, own- and native-normalized BOLD), the archived half-open bands, mean incoming-input changes with their "
          "transmission cross-check, carrier and gamma-power regime evidence, signed target and global FC comparisons, the 81-edge FC vectors with their two component terms, the cross-IC correlations of target-edge changes "
          "per dose, the non-target distributions, and the identity and checks of each diagnostic export.", ""]
    return "\n".join(L)


# ------------------------------------------------------------------ witnesses ---------------------------------------------------------
def _synthetic_export(n=2400, seed=11):
    rng = np.random.default_rng(seed); t = 600.5 + 0.05 * np.arange(n); N = 82; ph = rng.uniform(0, 2 * np.pi, (N, 1)) + 2 * np.pi * rng.normal(0, 0.05, (N, 1)) * (t - t[0])[None, :]
    env = 0.25 * (1 + 0.3 * np.sin(2 * np.pi * rng.uniform(0.02, 0.3, (N, 1)) * t[None, :] + rng.uniform(0, 6, (N, 1))))
    a = env * np.exp(1j * ph); c = 12.0 * (0.8 * a * np.exp(-2.9j) + 0.1 * (rng.normal(size=(N, n)) + 1j * rng.normal(size=(N, n))))
    s = 0.065 * (np.abs(a) ** 2 - (np.abs(a) ** 2).mean(1, keepdims=True)); sC = np.cumsum(rng.normal(size=(N, n)), axis=1) * 1e-3; sC -= sC.mean(1, keepdims=True)
    return dict(a=a, c=c, s=s, sC=sC, t=t, hA=np.hanning(21), hB=np.hanning(33), mean_r=rng.uniform(0.4, 0.6, N), mean_C=rng.uniform(-5, 5, N))


WIT_WINS = [[610.0, 660.0], [670.0, 715.0]]


def _build_with_exports(root, decl, **kw):
    """r1_tdcsdose_report._build (a consistent synthetic block around the saved IC-1402 native arrays) whose cases declare the export and
    whose archives carry compact diagnostics computed from one synthetic export; then the export files, sidecars, result fields and
    ledger fields are written consistently."""
    E = _synthetic_export(); st = export_stats(E, WIT_WINS)
    def mutate(c):
        c["carrier"] = dict(c.get("carrier") or {}, diag_windows_abs=WIT_WINS, guard_s=2.0); c["demod"] = dict(export=True, rate_hz=20.0)
        if kw.get("mutate"):
            kw["mutate"](c)
    def arrays_mutate(a):
        a.update(tgt_demod_t=E["t"].copy(), tgt_a=E["a"][TARGET].copy(), tgt_c=E["c"][TARGET].copy(), **{k: v.copy() for k, v in st.items()}, **{k + "_status": np.zeros(v.shape, np.int64) for k, v in st.items() if k != "car_slips"})
        if kw.get("arrays_mutate"):
            kw["arrays_mutate"](a)
    block, release, natives, files, cases = dr._build(root, decl, mutate=mutate, arrays_mutate=arrays_mutate, **{k: v for k, v in kw.items() if k not in ("mutate", "arrays_mutate")})
    (block / "demod").mkdir(); led = read_json(block / "ledger.json")
    for c in cases:
        cid = c["id"]; cp, rp, ap, retp = files[cid]; p = block / "demod" / (cid + ".npz"); np.savez(p, **E); sd = dict(id=cid, sha256=sha(p), bytes=p.stat().st_size, record_npz_sha256=sha(ap))
        sp = block / "demod" / (cid + ".json"); sp.write_text(json.dumps(sd, indent=1)); res = read_json(rp)
        res["diagnostic_export"] = dict(file=f"demod/{cid}.npz", sha256=sd["sha256"], bytes=sd["bytes"], record_npz_sha256=sd["record_npz_sha256"], sidecar_sha256=sha(sp)); rp.write_text(json.dumps(res, indent=2))
        for r in led["rows"]:
            if r.get("kind") == "job_done" and r.get("job") == cid:
                r.update(diagnostic_export_sha256=sd["sha256"], diagnostic_export_sidecar_sha256=sha(sp))
    (block / "ledger.json").write_text(json.dumps(led, indent=2)); return block, release, natives, files, cases, E


def export_witnesses():
    """A consistent synthetic two-record block with exports is admitted; each refusal changes one property. Variants marked rehashed keep
    file, sidecar, result and ledger hashes consistent, so that the content rule (not a stale hash) refuses them."""
    decl = [(1402, "pol150", 1.50), (1402, "pol250", 2.50)]; names = {}
    def refused(name, fn):
        try:
            fn()
        except (ValueError, KeyError, FileNotFoundError) as e:
            names[name] = f"{type(e).__name__}: {e}"
        else:
            raise AssertionError(f"Admission accepted: {name}")
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcsbrk_report_") as tmp:
        root = Path(tmp); block, release, natives, files, cases, E = _build_with_exports(root, decl); go = lambda: admit_ext(block, release, root, declared=decl, natives=natives)
        adm, ev = go(); require(len(adm) == 2 and len(ev["diagnostic_exports"]) == 2 and all(v["target_traces_bitwise"] for v in ev["diagnostic_exports"].values()), "Consistent synthetic block with exports refused")
        rep_ = build_report(adm, ev, root); md = markdown_report(rep_)                # the production report path on the synthetic block: null contrasts, labels, both sources in both tables
        require(all(w["endpoints"]["rate_iso"]["log_ratio"] == 0.0 for r in rep_["records"] for w in r["metrics"]["windows"]) and all(c_["fc_mean_change"] == 0.0 and c_["variance_ratio"]["local"] == 1.0 for r in rep_["records"] for c_ in r["covariance"])
                and len(rep_["doses"]) == 2 and md.count("| this block |") == 4 and md.count("| accepted ") == 8 and "BOLD fluctuation power in 0.01–0.1 Hz" in md and "BOLD ISO" not in md, "Report path on the synthetic block is not null or mislabeled")
        cid = cases[0]["id"]; cp, rp, ap, retp = files[cid]; ep = block / "demod" / (cid + ".npz"); es = block / "demod" / (cid + ".json"); lp = block / "ledger.json"
        def with_files(name, edit):
            keep = {p: p.read_bytes() for p in (ep, es, rp, lp)}
            try:
                edit(); refused(name, go)
            finally:
                for p, b in keep.items():
                    p.write_bytes(b)
                for p in (block / "demod").iterdir():
                    if p not in (ep, es) and cid in p.name and p.suffix in (".npz", ".json") and p.stem != cid:
                        p.unlink()
        def rehash(A):
            np.savez(ep, **A); sd = read_json(es); sd.update(sha256=sha(ep), bytes=ep.stat().st_size); es.write_text(json.dumps(sd, indent=1)); res = read_json(rp)
            res["diagnostic_export"].update(sha256=sd["sha256"], bytes=sd["bytes"], sidecar_sha256=sha(es)); rp.write_text(json.dumps(res, indent=2)); led = read_json(lp)
            for r in led["rows"]:
                if r.get("kind") == "job_done" and r.get("job") == cid:
                    r.update(diagnostic_export_sha256=sd["sha256"], diagnostic_export_sidecar_sha256=sha(es))
            lp.write_text(json.dumps(led, indent=2))
        def altered(key, idx, fn):
            A = {k: v.copy() for k, v in E.items()}; A[key][idx] = fn(A[key][idx]); rehash(A)
        k1 = int(np.searchsorted(E["t"], WIT_WINS[0][0] + 20.0))
        with_files("export_missing", lambda: ep.unlink())
        with_files("sidecar_missing", lambda: es.unlink())
        with_files("export_corrupt_byte", lambda: ep.write_bytes(ep.read_bytes()[:-9] + bytes([ep.read_bytes()[-9] ^ 1]) + ep.read_bytes()[-8:]))
        with_files("result_without_export", lambda: rp.write_text(json.dumps({k: v for k, v in read_json(rp).items() if k != "diagnostic_export"}, indent=2)))
        def led_edit(**kv):
            led = read_json(lp)
            for r in led["rows"]:
                if r.get("kind") == "job_done" and r.get("job") == cid:
                    r.update(**kv)
            lp.write_text(json.dumps(led, indent=2))
        with_files("ledger_hash_differs", lambda: led_edit(diagnostic_export_sha256="0" * 64))
        def other_archive():
            sd = read_json(es); sd["record_npz_sha256"] = "0" * 64; es.write_text(json.dumps(sd, indent=1)); res = read_json(rp); res["diagnostic_export"].update(record_npz_sha256="0" * 64, sidecar_sha256=sha(es))
            rp.write_text(json.dumps(res, indent=2)); led_edit(diagnostic_export_sidecar_sha256=sha(es))
        with_files("bound_to_another_archive", other_archive)
        with_files("rehashed_envelope_of_another_parcel", lambda: altered("a", (3, k1), lambda x: x * 1.001))
        with_files("rehashed_incoming_envelope", lambda: altered("c", (40, k1 + 7), lambda x: x * 1.001))
        with_files("rehashed_slow_rate", lambda: altered("s", (7, k1 + 13), lambda x: x * 1.001 + 1e-6))
        with_files("rehashed_slow_incoming", lambda: altered("sC", (60, k1 + 19), lambda x: x * 1.001 + 1e-6))
        with_files("rehashed_target_trace_outside_windows", lambda: altered("a", (TARGET, 5), lambda x: x * (1 + 1e-12)))
        with_files("rehashed_shifted_time", lambda: rehash(dict(E, t=E["t"] + 0.05)))
        with_files("rehashed_nonfinite", lambda: altered("sC", (0, 0), lambda x: np.inf))
        with_files("rehashed_wrong_dtype", lambda: rehash(dict(E, s=E["s"].astype(np.float32))))
        with_files("rehashed_missing_key", lambda: rehash({k: v for k, v in E.items() if k != "mean_C"}))
        with_files("undeclared_export_file", lambda: (block / "demod" / (cid + "_extra.npz")).write_bytes(ep.read_bytes()))
        with_files("failed_closure_witness", lambda: (rp.write_text(json.dumps(dict(read_json(rp), witnesses=dict(read_json(rp)["witnesses"], component_closure=False)), indent=2))))
        with_files("wrong_release", lambda: lp.write_text(json.dumps(dict(rows=[dict(read_json(lp)["rows"][0], release="wrong")] + read_json(lp)["rows"][1:]), indent=2)))
        go()
    for name, kw in (("no_declared_export", dict(mutate=lambda c: c["demod"].update(export=False))), ("consistent_wrong_target", dict(mutate=lambda c: (c["field"].update(target=24), c["filter"].update(target=24)))),
                     ("consistent_wrong_windows", dict(mutate=lambda c: c.update(windows=[[0.0, 1000.0], [1000.0, 2000.0]]))), ("nonphysical_node_in_archive", dict(arrays_mutate=lambda a: a["physical_ok"].__setitem__(0, False))),
                     ("negative_delivery_in_archive", dict(arrays_mutate=lambda a: a["stage_neg_retained"].__setitem__(3, 1.0))), ("archived_dose_differs", dict(arrays_mutate=lambda a: a["field_u_mv"].__setitem__(0, 0.3)))):
        with tempfile.TemporaryDirectory(prefix="tn0486_tdcsbrk_report_") as tmp:
            root = Path(tmp); block, release, natives, files, cases, E = _build_with_exports(root, decl, **kw); refused(name, lambda: admit_ext(block, release, root, declared=decl, natives=natives))
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcsbrk_report_") as tmp:
        root = Path(tmp); block, release, natives, files, cases, E = _build_with_exports(root, decl)
        refused("dose_not_in_table", lambda: admit_ext(block, release, root, declared=[(1402, "pol150", 1.50), (1402, "pol250", 1.00)], natives=natives))
        refused("native_not_block_n", lambda: admit_ext(block, release, root, declared=decl, natives={1402: ("notes/other.npz", "1" * 64)}))
    return dict(status="pass", consistent_block_with_exports_admitted=True, refusal_witnesses=names, scope="Temporary metadata and one synthetic export around saved native arrays; no simulations, no intervention evidence")


def fixture_exports(fix_dir):
    """The frozen record admission, the frozen physical check and export_admission on the saved fixture records of the worker: real
    archives, results and exports on the compressed fixture schedule, read only, under the pins of fixture.json, which must equal the
    current sources. The fixture ledger carries the exit code and the export hash; the other ledger fields that the admission reads
    (archive hash, witnesses, retention, sidecar hash) are taken from the result. This is the read path of the report on outputs of
    r1_tdcs.record_tdcs and of the retention adapter, which the synthetic witnesses cannot show."""
    fix = Path(fix_dir).resolve(); led = read_json(fix / "ledger.json")["rows"]; recs = []; fxj = read_json(ROOT / BLOCK_DIR / "fixture.json"); pins = fxj.get("pins") or {}
    require(fxj.get("pass_all") is True and pins and all(sha(tr.repo_path(k, ROOT)) == v for k, v in pins.items()), "Fixture did not pass or its pins differ from the current sources")
    for cp in sorted((fix / "cases").glob("s3b_tdcsbrk*.json")):
        c = read_json(cp); cid = c["id"]; res = read_json(fix / "results" / (cid + ".json"))
        row = [r for r in led if r.get("kind") == "job_done" and r.get("job") == cid and r.get("dir") == "."]
        require(len(row) == 1 and res.get("status") == "ok", f"Fixture record {cid} is not one accepted record")
        done = dict(diagnostic_export_sha256=row[0].get("diagnostic_export_sha256"), diagnostic_export_sidecar_sha256=(res.get("diagnostic_export") or {}).get("sidecar_sha256"))
        dn = dict(job=cid, exit_code=row[0].get("exit_code"), problems=[], npz_sha256=res.get("npz_sha256"), witnesses=res.get("witnesses"), retention=res.get("retention"))
        tr.load_admitted_record(fix, c, res, dn, dict(job=cid, case_sha=sha(cp)), pins); pp = dr.physical_problems(fix / "records" / (cid + ".npz"), c, res)
        require(not pp, "Physical or delivery acceptance failed on a fixture record: " + "; ".join(pp))
        f = export_admission(fix, c, res, done, fix / "records" / (cid + ".npz"))
        recs.append(dict(id=cid, ic=c.get("ic"), arm=c["filter"]["arm"], u_mv=(c.get("field") or {}).get("u_mv"), frozen_record_admission=True, frozen_physical_check=True, npz_sha256=res.get("npz_sha256"),
                         sha256=f["sha256"], bytes=f["bytes"], n_samples=f["n_samples"], target_traces_bitwise=f["target_traces_bitwise"],
                         all_parcel_statistics_max_dev=f["all_parcel_statistics_max_dev"], statistics_rtol=f["statistics_rtol"], diag_windows_abs=f["diag_windows_abs"]))
    arms = dict(DOSES); n = sum(r["arm"] in arms for r in recs); require(n == len(ICS) * len(DOSES) and all(r["u_mv"] == arms[r["arm"]] for r in recs if r["arm"] in arms), "Fixture dose records missing or at another offset")
    try:
        where = str(fix.relative_to(ROOT))
    except ValueError:
        where = str(fix)
    return dict(status="pass", folder=where, dose_records=n, fixture_pins_equal_current_sources=True, records=recs,
                scope="saved compressed fixture records of the worker, read only; evidence on the report's read path and export check, not on the offsets")


def manifest_admission(block_dir, release="witness-release"):
    """The frozen admission (r1_tdcsdose_report.admit_dose under this script's assignments, the declared table and the block-N natives)
    on copies of the block's real manifest, queue, checks and fixture, with a ledger of the launcher's shape (opening bound to the queue,
    manifest, pins, report pins and worker count; four starts in queue order, two at a time; four completions; closing) and no records.
    Every manifest- and ledger-level requirement must pass: the first refusal must be the absent case files, and, once the queued cases
    are written as the launcher writes them, the absent results. No record-level requirement is exercised here."""
    src = Path(block_dir).resolve(); firsts = []
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcsbrk_manifest_") as tmp:
        b = Path(tmp) / "block"; b.mkdir()
        for n in ("manifest.json", "queue.json", "checks.json", "fixture.json"):
            (b / n).write_bytes((src / n).read_bytes())
        man = read_json(b / "manifest.json"); ids = man["ids"]; qsha = sha(b / "queue.json"); msha = sha(b / "manifest.json"); require(len(ids) == len(DECLARED), "Manifest does not declare the four records")
        op = dict(kind="block_open", block=man["block"], release=release, queue_sha=qsha, manifest_sha=msha, pins=man["pins"], report_pins=man["report_pins"], workers=man["runtime"]["workers"])
        st = lambda i: dict(kind="job_start", job=ids[i]); dn = lambda i: dict(kind="job_done", job=ids[i])
        (b / "ledger.json").write_text(json.dumps(dict(rows=[op, st(0), st(1), dn(0), st(2), dn(1), st(3), dn(2), dn(3), dict(kind="block_done", block=man["block"], release=release, stopped=None)])))
        for f in ("cases", "results", "records"):
            (b / f).mkdir()
        for step in ("no case files", "queued cases bound to the release"):
            if step != "no case files":
                for c in read_json(b / "queue.json")["queue"]:
                    (b / "cases" / (c["id"] + ".json")).write_text(json.dumps(dict(c, release=release), indent=1))
            try:
                dr.admit_dose(b, release, ROOT, declared=DECLARED, natives=dr.NATIVES)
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
    return dict(status="pass", folder=where, manifest_sha256=msha, queue_sha256=qsha, first_refusals=firsts, workers=man["runtime"]["workers"], ids=ids,
                scope="the block's real manifest, queue, checks and fixture with a synthetic ledger of the launcher's shape; manifest- and ledger-level requirements only")


def witnesses(fixture_dir=None, block_dir=None):
    """The frozen admission witnesses of r1_tdcsdose_report under this script's assignments, the export admission witnesses, the covariance
    identities on a saved native, the accepted comparison rows and, when the folders are given, the admission of the real fixture records
    and of the block's real manifest; no simulation."""
    out = dict(script_sha256=sha(__file__), frozen_report_scripts={f: sha(ROOT / f) for f in FROZEN}, assignments=dict(BLOCK=dr.BLOCK, REPORT_FILES=list(dr.REPORT_FILES), DOSES=[list(d) for d in dr.DOSES]))
    require(out["frozen_report_scripts"] == FROZEN and dr.BLOCK == BLOCK and tuple(dr.REPORT_FILES) == REPORT_FILES and tuple(dr.DOSES) == DOSES, "Frozen report scripts or assignments differ")
    out["frozen_admission_rules"] = dr.admission_witnesses()
    aw = ROOT / ACCEPTED[0]["folder"] / "report_witness.json"; awd = read_json(aw)
    out["summary_rules_reused"] = dict(file=str(aw.relative_to(ROOT)), sha256=sha(aw), script_sha256=awd.get("script_sha256"), status=awd.get("status"),
                                       note="the IC-estimate, regime-label and cross-IC rules of r1_tdcsdose_report are dose-independent code of the frozen script; its own witnesses name the dose-sweep arms and are not rerun here")
    require(awd.get("status") == "pass" and awd.get("script_sha256") == FROZEN[REPORT_FILES[1]], "Accepted report witnesses missing or run on another script")
    out["export_admission"] = export_witnesses()
    out["fixture_exports"] = fixture_exports(fixture_dir) if fixture_dir else dict(status="not run", note="pass --fixture-dir to admit the saved fixture exports; the launch gate requires it")
    out["manifest_admission"] = manifest_admission(block_dir) if block_dir else dict(status="not run", note="pass --block-dir after the plan is written; the launch gate requires it")
    nat = ROOT / dr.NATIVES[1402][0]; require(sha(nat) == dr.NATIVES[1402][1], "Native hash changed"); cv = covariance_terms(nat, nat); ct = covariance_contrast(cv, cv)
    with np.load(nat, allow_pickle=False) as z:
        P = z["power"][2, :, 0, TARGET]; A = z["coef"][2, :, 0]; sc = z["scale"][2, :, 0]
    worst = 0.0
    for w, row in enumerate(cv):
        K = sc[w] * np.real(A[w] @ A[w].conj().T); peers = [i for i in range(82) if i != TARGET]; F = K[TARGET, peers] / np.sqrt(K[TARGET, TARGET] * np.diag(K)[peers])
        worst = max(worst, abs(row["variance"]["total"] / P[w] - 1), abs(sum(row["variance"][k] for k in ("local", "incoming", "local_incoming_cross")) / row["variance"]["total"] - 1),
                    float(np.max(np.abs(row["fc"] - F))), float(np.max(np.abs(row["fc_local_term"] + row["fc_incoming_term"] - row["fc"]))))
    require(worst < 1e-9 and all(r["fc_mean_change"] == 0.0 and r["variance_ratio"]["total"] == 1.0 for r in ct), "Covariance identities failed on the saved native")
    out["covariance_identities"] = dict(native="IC 1402", max_abs_or_rel_error=worst, self_contrast_null=True)
    acc = accepted_comparison(); out["accepted_comparison"] = dict(sources=acc["sources"], rows=[dict(id=r["id"], u_mv=r["u_mv"], ic=r["ic"], release=r["release"], archive_sha256=r["archive_sha256"]) for r in acc["rows"]])
    rep0 = read_json(ROOT / ACCEPTED[0]["report"]); relabel = {-0.5: DOSES[0], 1.0: DOSES[1]}; src = {DOSES[0][0]: "neg050", DOSES[1][0]: "pol100"}; ref = {d["arm"]: d for d in rep0["doses"]}
    scored = [dict(id=r["id"], arm=relabel[r["u_mv"]][0], u_mv=relabel[r["u_mv"]][1], ic=r["ic"], compare=r["comparison"], metrics=r["metrics"]) for r in rep0["records"] if r["u_mv"] in relabel]
    ds = clean(dr.dose_summary(scored)); keys = ("ics", "equal_ic_mean", "cross_ic_target_edge_change", "regime_screens")
    require(len(scored) == len(ICS) * len(DOSES) and [d["arm"] for d in ds] == [a for a, _ in DOSES] and all(set(d["ics"]) == {str(i) for i in ICS} and set(d["cross_ic_target_edge_change"]) == {"rate", "BOLD", "BOLD_fixed_native"} for d in ds)
            and all(d[k] == ref[src[d["arm"]]][k] for d in ds for k in keys), "Frozen dose summary differs under this script's dose table")
    out["summary_under_assignment"] = dict(entries=[d["arm"] for d in ds], ics=[sorted(d["ics"]) for d in ds], equal_to_accepted_entries=[src[d["arm"]] for d in ds], compared=list(keys),
                                           scope="rule test: the accepted -0.50 and +1.00 mV scored records, relabeled with this block's arms, through the frozen dose_summary under this script's dose table reproduce the "
                                                 "accepted report's entries; the values belong to the accepted records and are no evidence on the new offsets")
    fake = dict(admission=dict(release="w", admitted=1, declared=1, max_concurrent=1), scope="s", accepted_comparison=dict(rows=acc["rows"][:1]),
                records=[dict(u_mv=-1.0, ic=1402, metrics=acc["rows"][0]["metrics"], comparison=dict(windows=[dict(observables=dict(BOLD_fixed_native=dict(target_seed=s_))) for s_ in acc["rows"][0]["target_seed"]]), covariance=acc["rows"][0]["covariance"])])
    md = markdown_report(clean(fake)); require("BOLD fluctuation power in 0.01–0.1 Hz" in md and "BOLD ISO" not in md and md.count("| this block |") == 2 and md.count("| accepted ") == 2, "Markdown labels or rows differ")
    out["markdown_labels"] = True; out["status"] = "pass"; out["scope"] = "Saved native coefficients, the two admitted reports and temporary synthetic metadata only; no simulations and no evidence on the new offsets."
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--witness", action="store_true"); mode.add_argument("--report", type=Path, metavar="BLOCK_DIR")
    ap.add_argument("--release"); ap.add_argument("--output", type=Path); ap.add_argument("--fixture-dir", type=Path); ap.add_argument("--block-dir", type=Path); args = ap.parse_args()
    if args.report and not args.release:
        ap.error("--report requires an explicit --release")
    result = report_block(args.report, args.release) if args.report else witnesses(args.fixture_dir, args.block_dir)
    text = json.dumps(clean(result), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text)
        if args.report:
            args.output.with_suffix(".md").write_text(markdown_report(result))
    print(text[:3000])
