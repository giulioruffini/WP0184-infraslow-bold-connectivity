"""Report of the baseline phase of the upper-state control U through the pinned report script, with one descriptive function replaced.

    cd manuscript/code/ping
    ../.venv/bin/python ../../../notes/2026-11-28_klaus_tdcsup/base_report_wrapper.py <release>

Why this file exists. The pinned script r1_tdcsup_report.py is a report pin of the base manifest. Run on the closed baseline block it
admits both records and then stops in build_report: its function mean_drive_terms reads the array mean_drive from the reference
archive, and the accepted block-N native archives (notes/2026-10-22_klaus_natc/records/) predate that array. The fixture did not meet
this case, because its reference is a native of the new worker, which archives mean_drive. The script cannot be repaired in place:
the frozen admission requires the report pins of the manifest to equal the files on disk, so a changed script could not admit the
closed block, and the reports of the arm phases admit the baseline block again.

What this file does. It imports the pinned module unchanged, refuses to run unless its SHA-256 equals the report pin of the manifest,
and replaces one module attribute, mean_drive_terms, for the duration of the run. The replacement calls the pinned function whenever
the reference archive carries mean_drive (the arm phases, whose reference is a U baseline). Otherwise it returns the same structure
with the entries that need the reference's mean drive of a scoring window set to None, and it takes the reference's mean drive of the
normalization interval from the reference's bold_mu, which is that mean by construction (checked here on the record: bold_mu equals
mean_drive of the normalization interval bitwise). The record-side entries, the incoming-mean change, the local rate term and the
mean-gain ratios use only arrays that both archives carry and are computed as in the pinned function. The admission (admit_up), the
frozen scorer and every other function of the report run as pinned. The output records this replacement under the key "wrapper".

The outputs are base/analysis_report.json and base/analysis_report.md, written by the pinned markdown function. They are a report
through this wrapper, not the output of the pinned command; whether that closes the phase is Kaiti's decision.
"""
import hashlib, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); PING = os.path.join(ROOT, "manuscript", "code", "ping")
sys.path.insert(0, PING)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
PHASE = "base"; SCRIPT = "manuscript/code/ping/r1_tdcsup_report.py"


def main():
    release = sys.argv[1]; man = json.load(open(os.path.join(HERE, PHASE, "manifest.json"))); pin = man["report_pins"][SCRIPT]
    assert sha(os.path.join(ROOT, SCRIPT)) == pin, "the report script on disk is not the report pin of the manifest"
    import r1_tdcsup_report as R
    assert os.path.abspath(R.__file__) == os.path.join(ROOT, SCRIPT)
    pinned = R.mean_drive_terms; used = []

    def mean_drive_terms(record_npz, ref_npz, dp):
        t = R.TARGET; rows = []; gains = []
        with np.load(ref_npz, allow_pickle=False) as zr:
            has = "mean_drive" in zr.files
        if has:
            used.append(dict(reference=str(ref_npz), function="pinned")); return pinned(record_npz, ref_npz, dp)
        with np.load(record_npz, allow_pickle=False) as z, np.load(ref_npz, allow_pickle=False) as zr:
            mu = float(z["cn_mu"][t]); ref_ok = bool(zr["bold_status"][t] == 0); fixed = bool(ref_ok and mu == float(zr["bold_mu"][t])); n = z["mean_drive"].shape[0]
            own = bool(z["bold_status"][t] == 0 and float(z["bold_mu"][t]) == float(z["mean_drive"][n - 1, t]))    # bold_mu is the mean drive of the normalization interval
            for w in range(n):
                md = float(z["mean_drive"][w, t]); dl, dlr = float(z["delivered_mean"][w, t]), float(zr["delivered_mean"][w, t]); mr = float(zr["bold_mu"][t]) if (w == n - 1 and ref_ok and own) else None
                row = dict(interval=(f"window {w + 1}" if w < 2 else "normalization interval"), record=md, reference=mr, difference=(None if mr is None else md - mr), direct_tonic_term=dp,
                           difference_without_tonic_term=(None if mr is None else md - mr - dp), incoming_mean_change=(dl - dp) - dlr, log_ratio=(None if mr is None else R._lr(md, mr)))
                if w < 2:
                    dr_ = float(z["rate_window"][w, t, 0]) - float(zr["rate_window"][w, t, 0]); x = md / mu - 1.0; g_ = (float(z["cn_mean"][w, t]) / x) if abs(x) > 1e-12 else None
                    row.update(local_rate_term_270_dr=270.0 * dr_, remainder=None, normalized_mean_offset=x, fixed_bold_window_mean=float(z["cn_mean"][w, t]), mean_gain_ratio=g_); gains += [g_] if g_ is not None else []
                rows.append(row)
        used.append(dict(reference=str(ref_npz), function="replacement", record_bold_mu_equals_its_mean_drive_of_the_normalization_interval=own))
        return dict(rows=rows, fixed_normalization=mu, fixed_normalization_is_the_reference_mean_drive=fixed, mean_gain_ratios=gains,
                    mean_gain_relative_spread=(float((max(gains) - min(gains)) / abs(np.mean(gains))) if len(gains) > 1 else None),
                    reference_window_mean_drive="unavailable: the reference archive predates the array mean_drive; the reference of the normalization interval is its bold_mu",
                    note="X = 270 r_f + p + C_f: the tonic increment enters the drive directly and is listed apart. The reference archive carries no window-mean drive, so the reference, the difference, the difference without "
                         "the tonic term, the log ratio and the remainder of a scoring window are unavailable; for the normalization interval the reference is its bold_mu. local_rate_term_270_dr uses the raw-rate means "
                         "and incoming_mean_change the mean delivered input less the tonic input. The mean-gain ratio is descriptive: under a fixed normalization the normalized drive has a nonzero mean, which the "
                         "hemodynamic filter meets as a step at the start of the retained record; equal ratios in the two windows bound neither a residual transient nor contamination of the 0.01-0.1 Hz band")

    R.mean_drive_terms = mean_drive_terms; t0 = time.time()
    try:
        result = R.report_phase(PHASE, release)
    finally:
        R.mean_drive_terms = pinned
    result = dict(result, wrapper=dict(file="notes/2026-11-28_klaus_tdcsup/base_report_wrapper.py", sha256=sha(os.path.abspath(__file__)), pinned_script=SCRIPT, pinned_script_sha256=pin, replaced_function="mean_drive_terms",
                                       reason="the accepted block-N native archives predate the array mean_drive, which the pinned function reads from the reference archive",
                                       calls=used, everything_else="admit_up, the frozen scorer and every other function of the pinned script run unchanged", seconds=time.time() - t0,
                                       status="report through a wrapper; not the output of the pinned command"))
    out = os.path.join(HERE, PHASE, "analysis_report.json"); text = json.dumps(R.clean(result), indent=2, allow_nan=False) + "\n"
    open(out, "w").write(text); open(out[:-5] + ".md", "w").write(R.markdown_report(result) + "\nThis report was written through `notes/2026-11-28_klaus_tdcsup/base_report_wrapper.py`: the pinned script admits the block and stops in "
                                                                  "`mean_drive_terms`, because the block-N native archives carry no `mean_drive`. The wrapper replaces that one function; where the table shows — for the mean drive of the "
                                                                  "reference or for the difference without the tonic term, the reference's window-mean drive is not archived.\n")
    A = result["admission"]; print(json.dumps(dict(admitted=A["admitted"], declared=A["declared"], partial=A["partial"], release=A["release"], report_sha256=sha(out), seconds=round(time.time() - t0, 1), calls=used)))


if __name__ == "__main__":
    main()
