"""Closure note of the negative-field arm from the deep tonic baseline (Klaus, 28 November 2026). Reads arm/ledger.json, the pinned
arm/analysis_report.json, the pinned base/analysis_report.json and mechanism_ext.json (the ramped records, for reference) only.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsdeep/arm_close.py
writes arm_close.md next to this file. Every number in the note comes from those two files; nothing is simulated or recomputed here.
Entries per window are in the order IC 1402 window 1, 2, IC 1401 window 1, 2. Nothing is averaged over the two initial conditions.
"""
import hashlib, json, os, subprocess, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.join(HERE, "base"); ARM = os.path.join(HERE, "arm"); EXT = os.path.join(os.path.dirname(HERE), "2026-11-28_klaus_tdcsext_mechanism", "mechanism_ext.json"); ICS = (1402, 1401)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
t = lambda x: time.strftime("%H:%M:%S", time.localtime(x))
j = lambda v, fmt: ", ".join("not assessed" if x is None else format(x, fmt) for x in v).replace("-", "−")


def rng(v, fmt):
    a, b = format(min(v), fmt), format(max(v), fmt); return (a if a == b else f"{a} to {b}").replace("-", "−")


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---:" if i else "---" for i in range(len(head))) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main():
    rp = os.path.join(ARM, "analysis_report.json"); lp = os.path.join(ARM, "ledger.json"); R = json.load(open(rp)); L = json.load(open(lp))["rows"]; A = R["admission"]; RB = json.load(open(os.path.join(BASE, "analysis_report.json")))
    op = next(r for r in L if r["kind"] == "block_open"); done = {r["job"]: r for r in L if r["kind"] == "job_done"}; start = {r["job"]: r for r in L if r["kind"] == "job_start"}; end = next(r for r in L if r["kind"] == "block_done")
    rec = {r["ic"]: r for r in R["records"]}; assert A["admitted"] == A["declared"] == 2 and not A["partial"] and A["release"] == op["release"] and sha(lp) == A["ledger_sha256"] and set(rec) == set(ICS) and A["phase"] == "arm"
    assert not [r for r in L if r["kind"] == "job_failed"] and end.get("stopped") is None and all(not done[k]["problems"] for k in done) and all(abs(rec[ic]["u_mv"] + 1.0) < 1e-12 for ic in ICS)
    W = [(ic, w) for ic in ICS for w in (0, 1)]; ds = R["doses"][0]; ex = {ic: A["diagnostic_exports"][rec[ic]["id"]] for ic in ICS}; O = []; add = O.append; t_end = op["t0"] + end["wall_s"]
    lr = lambda k: [ds["ics"][str(ic)][k]["window_log_ratios"][w] for ic, w in W]; met = lambda q, k: [rec[ic]["metrics"]["windows"][w][q][k] for ic, w in W]; cov = lambda k: [rec[ic]["covariance"][w][k] for ic, w in W]
    psi = A["paired_shadow_identity"]; refs = A["references"]; scr = ds["regime_screens"]; flagged = [f"IC {ic} window {w + 1}" for ic in ICS for w in (0, 1) if scr[str(ic)]["windows"][w]]
    add("# The two negative-field records from the deep tonic baseline are admitted; each equals its baseline through the shadow interval"); add("")
    add(f"Klaus, November 28, 2026, generated at {time.strftime('%H:%M %Z')} by `arm_close.py` from `arm/ledger.json` and the pinned report `arm/analysis_report.json` "
        f"(SHA-256 `{sha(rp)[:16]}…`). Release `{op['release']}` (Kaiti, `../2026-11-28_kaiti_tdcsdeep_review/arm/production_release.md`), launch record `RELEASE_arm.md`. "
        "The note states admission, the paired identity with the baselines, and the values of D−1 against D per window. Two initial conditions with two repeated windows each: the values are exploratory, and their acceptance and reading are Kaiti's.")
    add(""); add("## Admission and resources"); add("")
    add(f"The block opened at {t(op['t0'])} and closed at {t(t_end)} ({end['wall_s'] / 60:.1f} min), with HEAD `{op['git_head'][:7]}` at launch, queue `{op['queue_sha'][:16]}…` and manifest `{op['manifest_sha'][:16]}…`. "
        f"The pinned report is a complete admission: {A['admitted']} of {A['declared']} declared records, not partial, at most {A['max_concurrent']} concurrent workers, {len(A['pins'])} worker pins and {len(A['report_pins'])} report pins. "
        "No job failed, no guard stopped the block and no record carries a problem.")
    add(""); add(table(["Record", "Started", "Wall (s)", "Peak RSS (GB)", "Memory level at start", "Free disk after (GB)", "Archive SHA-256", "Export (bytes; SHA-256)", "Reference: D archive SHA-256"],
                       [[f"D−1, IC {ic}", t(start[rec[ic]['id']]["t0"]), f"{done[rec[ic]['id']]['wall_s']:.0f}", f"{done[rec[ic]['id']]['rss_monitor_max_gb']:.1f}", f"{start[rec[ic]['id']]['memory_level']:.0f}", f"{done[rec[ic]['id']]['free_gb_after']:.0f}",
                         f"`{done[rec[ic]['id']]['npz_sha256'][:12]}…`", f"{ex[ic]['bytes']}; `{ex[ic]['sha256'][:12]}…`", f"`{refs[str(ic)][1][:12]}…`"] for ic in ICS]))
    base_sha = {str(r["ic"]): r["comparison"]["sources"]["test"]["sha256"] for r in RB["records"]}; assert all(refs[str(ic)][1] == base_sha[str(ic)] for ic in ICS), "an arm is not referenced to the accepted D archive"
    add(""); add("Each arm is referenced to the accepted D archive of its initial condition, the archive admitted in the baseline report, and normalized by that record's mean drive. The export target traces equal the archives bitwise "
                 f"({'yes' if all(ex[ic]['target_traces_bitwise'] for ic in ICS) else 'NO'}).")
    add(""); add("## Paired identity with the baselines"); add("")
    add("Through the shadow interval, the first 400 s, each arm must be its baseline: the report compares the chain of state hashes written at every segment boundary and the archived onset diagnostics.")
    add(""); add(table(["Record", "State-hash chain equal to D", "Links; segments; end (s)", "Onset diagnostics bitwise equal", "Field zero in the shadow interval", "Initial rates equal", "Differs from D after the onset"],
                       [[f"D−1, IC {ic}", f"yes, `{psi[rec[ic]['id']]['chain_sha256'][:12]}…`", f"{psi[rec[ic]['id']]['links']}; {psi[rec[ic]['id']]['segments']}; {psi[rec[ic]['id']]['t']:.0f}",
                         "yes, all " + str(len(psi[rec[ic]['id']]['onset_diagnostics_bitwise'])) if all(psi[rec[ic]['id']]['onset_diagnostics_bitwise'].values()) else "NO",
                         "yes" if psi[rec[ic]['id']]['field_zero_in_shadow'] else "NO", "yes" if psi[rec[ic]['id']]['initial_rates_equal'] else "NO", "yes" if psi[rec[ic]['id']]['differs_after_onset'] else "NO"] for ic in ICS]))
    LB = {r["job"].split("_ic")[1][:4]: r for r in json.load(open(os.path.join(BASE, "ledger.json")))["rows"] if r["kind"] == "job_done"}
    assert all(psi[rec[ic]['id']]['chain_sha256'] == done[rec[ic]['id']]['shadow_chain_sha256'] == LB[str(ic)]['shadow_chain_sha256'] for ic in ICS), "shadow chains of an arm and its baseline differ"
    add(""); add("The chain hash of each arm equals the one recorded for its baseline in `base/ledger.json`; this note checks that equality itself, in addition to the report.")
    add(""); add("## D−1 against D"); add("")
    add("Per window, each against the D baseline of the same initial condition, under D's mean-drive normalization for the BOLD rows unless stated. "
        + (f"The regime-review screen is set in {'all four windows' if len(flagged) == 4 else ', '.join(flagged)}, so no value is pooled over the two initial conditions. The 25–60 Hz ratio is inside its interval in every window; "
           "the flag comes from the carrier rule, a crossing carrier assessed in D and not assessed in D−1. It marks the records for review and is no evidence of a transition." if flagged else "The regime-review screen is not set in any window."))
    add(""); add(table(["Quantity of the target", "IC 1402 w1, w2, IC 1401 w1, w2"], [
        ["Mean rate (s⁻¹); D", j(met("rate", "target_mean"), ".4f") + "; " + j(met("rate", "native_target_mean"), ".4f")],
        ["Mean rate change (%)", j([100 * x for x in met("rate", "target_mean_rel")], "+.1f")],
        ["Rate RMS, log ratio", j(met("rate", "target_rms_log_ratio"), "+.3f")],
        ["25–60 Hz rate power, ratio (statistic of the frozen screen, interval [0.1, 10])", j(met("regime", "target_gamma_ratio"), ".3f")],
        ["Crossing carrier (Hz); D", j(met("regime", "target_crossing_carrier_hz"), ".2f") + "; " + j(met("regime", "native_target_crossing_carrier_hz"), ".2f")],
        ["Rate ISO power, log ratio", j(lr("rate_iso"), "+.3f")], ["Drive ISO power, log ratio", j(lr("drive_iso"), "+.3f")],
        ["BOLD fluctuation power, 0.01–0.1 Hz, D's normalization, log ratio", j(lr("bold_fixed_iso"), "+.3f")], ["The same under the record's own normalization, log ratio", j(lr("bold_own_iso"), "+.3f")],
        ["Mean FC of the target with the other 81 parcels; D", j(cov("fc_mean"), "+.3f") + "; " + j(cov("native_fc_mean"), "+.3f")], ["Change of that mean FC", j(cov("fc_mean_change"), "+.3f")],
        ["of which through the local term; through the incoming term", j(cov("fc_local_term_mean_change"), "+.3f") + "; " + j(cov("fc_incoming_term_mean_change"), "+.3f")]]))
    X = json.load(open(EXT)); key = {(r["u_mv"], r["ic"], r["window"]): r["vs_native"] for r in X["rows"] if r["u_mv"] != 0}; bn = {(e["ic"], e["window"]): e for e in X["bold_normalization"]}
    ramp_iso = [key[(1.0, ic, w + 1)]["log_rate_iso"] - key[(2.0, ic, w + 1)]["log_rate_iso"] for ic, w in W]; ramp_bold = [bn[(ic, w + 1)]["fixed"]["+1.00"] - bn[(ic, w + 1)]["fixed"]["+2.00"] for ic, w in W]
    ramp_fc = [key[(1.0, ic, w + 1)]["d_fc_mean"] - key[(2.0, ic, w + 1)]["d_fc_mean"] for ic, w in W]
    add(""); add("For reference, the same nominal change between the records ramped from the native state, +1 mV against +2 mV, under the native normalization (`../2026-11-28_klaus_tdcsext_mechanism/mechanism_ext.json`, "
                 f"SHA-256 `{sha(EXT)[:12]}…`; rate ISO on its guarded windows): rate ISO log ratio {j(ramp_iso, '+.3f')}; BOLD log ratio {j(ramp_bold, '+.3f')}; difference of mean target FC {j(ramp_fc, '+.3f')}. "
                 "Those are ratios between two ramped records with different normalization references from the rows above; they are context, not a second measurement of the same effect.")
    add(""); add("## Not shown"); add("")
    add("No uncertainty across independent realizations: two initial conditions, two repeated windows each. No estimate of the variability between trajectories: the comparison of D with the ramped +2 mV record (`base_close.md`) differs in onset history and in the direct tonic term of the BOLD drive, and it is not a calibrated estimate of sampling error. The planned confirmation uses 0 and ±0.5 mV at three tonic states and does not estimate this −1 mV contrast. No exact replay under altered inputs yet.")
    add(""); open(os.path.join(HERE, "arm_close.md"), "w").write("\n".join(O)); print("\n".join(O)[:5000])


if __name__ == "__main__":
    main()
