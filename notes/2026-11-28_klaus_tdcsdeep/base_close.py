"""Closure note of the deep tonic baseline phase (Klaus, 28 November 2026). Reads base/ledger.json and the pinned base/analysis_report.json only.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsdeep/base_close.py
writes base_close.md next to this file. Every number in the note comes from those two files; nothing is simulated or recomputed here.
Entries per window are in the order IC 1402 window 1, 2, IC 1401 window 1, 2. Nothing is averaged over the two initial conditions.
"""
import hashlib, json, os, subprocess, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.join(HERE, "base"); ICS = (1402, 1401)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
t = lambda x: time.strftime("%H:%M:%S", time.localtime(x))
j = lambda v, fmt: ", ".join("not assessed" if x is None else format(x, fmt) for x in v).replace("-", "−")


def rng(v, fmt):
    a, b = format(min(v), fmt), format(max(v), fmt); return (a if a == b else f"{a} to {b}").replace("-", "−")


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---:" if i else "---" for i in range(len(head))) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main():
    rp = os.path.join(BASE, "analysis_report.json"); lp = os.path.join(BASE, "ledger.json"); R = json.load(open(rp)); L = json.load(open(lp))["rows"]; A = R["admission"]
    op = next(r for r in L if r["kind"] == "block_open"); done = {r["job"]: r for r in L if r["kind"] == "job_done"}; start = {r["job"]: r for r in L if r["kind"] == "job_start"}; end = next(r for r in L if r["kind"] == "block_done")
    rec = {r["ic"]: r for r in R["records"]}; assert A["admitted"] == A["declared"] == 2 and not A["partial"] and A["release"] == op["release"] and sha(lp) == A["ledger_sha256"] and set(rec) == set(ICS)
    assert not [r for r in L if r["kind"] == "job_failed"] and end.get("stopped") is None and all(not done[k]["problems"] for k in done)
    W = [(ic, w) for ic in ICS for w in (0, 1)]; ds = R["doses"][0]; hc = {ic: rec[ic]["history_comparison"] for ic in ICS}; st = {ic: A["stage_inputs"][rec[ic]["id"]] for ic in ICS}; ex = {ic: A["diagnostic_exports"][rec[ic]["id"]] for ic in ICS}
    tn = {ic: A["tonic"][rec[ic]["id"]] for ic in ICS}; O = []; add = O.append
    lr = lambda k: [ds["ics"][str(ic)][k]["window_log_ratios"][w] for ic, w in W]; h = lambda q, k: [hc[ic]["windows"][w][q][k] for ic, w in W]
    met = lambda q, k: [rec[ic]["metrics"]["windows"][w][q][k] for ic, w in W]; cov = lambda k: [rec[ic]["covariance"][w][k] for ic, w in W]; t_end = op["t0"] + end["wall_s"]
    add("# The two deep tonic baselines are admitted, and their exact target inputs replay bitwise over the whole record"); add("")
    add(f"Klaus, November 28, 2026, generated at {time.strftime('%H:%M %Z')} by `base_close.py` from `base/ledger.json` and the pinned report `base/analysis_report.json` "
        f"(SHA-256 `{sha(rp)[:16]}…`). Release `{op['release']}` (Kaiti, `../2026-11-28_kaiti_tdcsdeep_review/production_release.md`), launch record `RELEASE_base.md`. "
        "This note states admission, the verification of the retained inputs and exports, and descriptive settling and comparison values for Kaiti's settling review. It makes no claim about the response to a field: the −1 mV arm has not been released.")
    add(""); add("## Admission and resources"); add("")
    add(f"The block opened at {t(op['t0'])} and closed at {t(t_end)} ({end['wall_s'] / 60:.1f} min), with HEAD `{op['git_head'][:7]}` at launch, queue `{op['queue_sha'][:16]}…` and manifest `{op['manifest_sha'][:16]}…`. "
        f"The pinned report is a complete admission: {A['admitted']} of {A['declared']} declared records, not partial, at most {A['max_concurrent']} concurrent workers, {len(A['pins'])} worker pins and {len(A['report_pins'])} report pins. "
        "No job failed, no guard stopped the block and no record carries a problem.")
    add(""); add(table(["Record", "Started", "Wall (s)", "Peak RSS (GB)", "Memory level at start", "Free disk after (GB)", "Archive SHA-256", "Export (bytes; SHA-256)", "Stage inputs (bytes; SHA-256)"],
                       [[f"D, IC {ic}", t(start[rec[ic]['id']]["t0"]), f"{done[rec[ic]['id']]['wall_s']:.0f}", f"{done[rec[ic]['id']]['rss_monitor_max_gb']:.1f}", f"{start[rec[ic]['id']]['memory_level']:.0f}", f"{done[rec[ic]['id']]['free_gb_after']:.0f}",
                         f"`{done[rec[ic]['id']]['npz_sha256'][:12]}…`", f"{ex[ic]['bytes']}; `{ex[ic]['sha256'][:12]}…`", f"{st[ic]['bytes']}; `{st[ic]['sha256'][:12]}…`"] for ic in ICS]))
    add(""); add("## The tonic state is the declared one"); add("")
    add(f"The target's tonic input is {tn[1402]['p_target']:.10f} s⁻¹ in both records: the native {tn[1402]['p_target_native']:.10f} s⁻¹ plus {tn[1402]['dp_per_s']:.11f} s⁻¹ ({R['tonic']['rule']}, the equivalent of {R['tonic']['mv_equivalent']:+.0f} mV). "
        f"The value read at the kernel boundary equals it ({'yes' if all(tn[ic]['kernel_par_target'] == tn[ic]['p_target'] for ic in ICS) else 'NO'}), and the initial vectors are the accepted ones "
        f"(SHA-256 `{tn[1402]['x0_sha'][:12]}…` for IC 1402 and `{tn[1401]['x0_sha'][:12]}…` for IC 1401, equal to the case in both). No field was applied.")
    add(""); add("## The retained inputs and the exports are verified"); add("")
    rows = []
    for ic in ICS:
        s = st[ic]; ir = s["independent_chunk_replay"]; ws = s["worker_self_replay"]
        rows.append([f"D, IC {ic}", s["steps"], s["chunks"], f"{ir['chunks']} of {s['chunks']}, {'all bitwise' if ir['all_bitwise'] and ir['whole_record'] else 'NOT bitwise'}, largest difference {ir['max_abs']:.1g}", f"{ir['seconds']:.1f}",
                     "yes" if s["post_step_equals_next_first_stage_at_every_step"] else "NO", "yes" if s["final_state_bitwise"] else "NO", "yes" if all(ws.values()) else "NO", f"{s['delivered_mean_max_rel_dev']:.1e}", f"{s['exported_mean_incoming_rel_dev']:.1e}",
                     "yes" if ex[ic]["target_traces_bitwise"] else "NO"])
    add(table(["Record", "Steps", "Chunks", "Independent plain-Python replay of every chunk", "Replay time (s)", "Post-step input equals the next first-stage input at every step", "Final state bitwise", "Worker's own replay, all six streams",
               "Delivered mean input, largest relative deviation", "Exported mean incoming input, relative deviation", "Export target traces equal the archive bitwise"], rows))
    add(""); add("The independent replay integrates the target from each recorded chunk-start state with the retained four-stage inputs, in plain Python floats written from the model equations, and reproduces every recorded chunk-end state. "
                 "It is an identity for unchanged inputs; it is no error bound for a replay under altered inputs. Its time is report time, separate from the integration.")
    add(""); add("## D against the matched record without tonic shift"); add("")
    add("Descriptive values per window, each against the matched native record of the same initial condition. The regime-review screen is not set in any window "
        f"({'; '.join(f'IC {ic}: ' + ds['regime_screens'][str(ic)]['status'] for ic in ICS)}). These are baselines, not responses to a field.")
    add(""); add(table(["Quantity of the target", "IC 1402 w1, w2, IC 1401 w1, w2"], [
        ["Mean rate (s⁻¹); native", j(met("rate", "target_mean"), ".4f") + "; " + j(met("rate", "native_target_mean"), ".4f")],
        ["Mean rate change (%)", j([100 * x for x in met("rate", "target_mean_rel")], "+.1f")],
        ["Rate RMS, log ratio", j(met("rate", "target_rms_log_ratio"), "+.3f")],
        ["25–60 Hz rate power, ratio (statistic of the frozen screen, bound 10)", j(met("regime", "target_gamma_ratio"), ".2f")],
        ["Crossing carrier (Hz); native", j(met("regime", "target_crossing_carrier_hz"), ".2f") + "; " + j(met("regime", "native_target_crossing_carrier_hz"), ".2f")],
        ["Rate ISO power, log ratio", j(lr("rate_iso"), "+.3f")], ["Drive ISO power, log ratio", j(lr("drive_iso"), "+.3f")],
        ["BOLD fluctuation power, 0.01–0.1 Hz, native normalization, log ratio", j(lr("bold_fixed_iso"), "+.3f")], ["The same under the record's own normalization, log ratio", j(lr("bold_own_iso"), "+.3f")],
        ["Mean FC of the target with the other 81 parcels; native", j(cov("fc_mean"), "+.3f") + "; " + j(cov("native_fc_mean"), "+.3f")], ["Change of that mean FC", j(cov("fc_mean_change"), "+.3f")],
        ["of which through the local term; through the incoming term", j(cov("fc_local_term_mean_change"), "+.3f") + "; " + j(cov("fc_incoming_term_mean_change"), "+.3f")]]))
    di = [rec[ic]["delivered_input"][w] for ic, w in W]
    add(""); add(f"The mean delivered input of the target rises by {rng([d['target_change'] for d in di], '.2f')} s⁻¹: the tonic term of {di[0]['tonic_term']:.2f} s⁻¹ and a change of its mean incoming input of {rng([d['target_incoming_change'] for d in di], '+.2f')} s⁻¹. "
                 f"The identity with the tonic term closes within {max(d['identity_with_tonic_term_max_abs'] for d in di):.1e} s⁻¹.")
    add(""); add("## D against the record ramped to +2 mV (release 0cbd518), same native normalization"); add("")
    add("The two records share the initial condition, the windows and the matched native mean-drive normalization. They differ in onset history (tonic state held from initialization against a field ramped from the native state) and in the direct tonic term of the drive. "
        "The entries are log ratios D over ramped, per window. The two records have the same neural plateau state under the plateau identity. A difference in one window does not separate an effect of onset history from the divergence of trajectories or from the direct tonic term, and it is not a calibrated estimate of sampling error.")
    add(""); add(table(["Quantity of the target", "IC 1402 w1, w2, IC 1401 w1, w2"], [
        ["Mean rate", j(h("rate_mean", "log_ratio_D_over_ramped"), "+.5f")], ["Rate RMS", j(h("rate_rms", "log_ratio_D_over_ramped"), "+.4f")], ["25–60 Hz rate power", j(h("gamma_25_60_power", "log_ratio_D_over_ramped"), "+.4f")],
        ["Rate ISO power", j(h("rate_iso_power", "log_ratio_D_over_ramped"), "+.3f")], ["Drive ISO power", j(h("drive_iso_power", "log_ratio_D_over_ramped"), "+.3f")],
        ["BOLD fluctuation power, native normalization", j(h("bold_fluctuation_power_native_normalization", "log_ratio_D_over_ramped"), "+.3f")],
        ["For reference, ramped over native: rate ISO; BOLD", j(h("rate_iso_power", "log_ratio_ramped_over_native"), "+.3f") + "; " + j(h("bold_fluctuation_power_native_normalization", "log_ratio_ramped_over_native"), "+.3f")]]))
    ot = [hc[ic]["observation_transient"] for ic in ICS]
    add(""); add(f"Mean-gain consistency check (descriptive): the ratio of the window-mean fixed-normalization BOLD to the normalized mean-drive offset is {rng([x for o in ot for x in o['ratios']], '.5f')} over both windows and both records, "
                 f"relative spread {rng([o['relative_spread'] for o in ot], '.1e')}. Equal ratios bound neither a residual transient nor contamination of the 0.01–0.1 Hz band.")
    add(""); add("## Settling, descriptive"); add("")
    add("Block means of the target's raw rate and incoming input from the retained stage inputs (50-s blocks from initialization), of the all-parcel filtered rate and modal envelope (100-s blocks), and of the exported target envelope and slow rate (100-s blocks from 600 s). "
        "The windows are [1000, 2000) and [2000, 3000) s; the interval before 400 s is the shadow interval of the planned arm. The range of the scored blocks is context, not an equivalence margin.")
    rows = []
    for ic in ICS:
        S = rec[ic]["settling"]; ts = S["target_stage_inputs"]; te = np.array(ts["t_end"]); rm = np.array(ts["rate_mean"]); im = np.array(ts["incoming_mean"]); sm = S["target_summary"]; sh_ = te <= S["shadow_end"]; sc = te > S["windows_abs"][0][0]
        fr = np.array([b["mean"] for b in S["all_parcel_filtered_rate"]]); me = np.array([b["mean"] for b in S["all_parcel_modal_envelope"]]); xe = S["target_export"]; pre = [b for b in xe if b["t1"] <= S["windows_abs"][0][0]]; post = [b for b in xe if b["t0"] >= S["windows_abs"][0][0]]
        rows.append([f"D, IC {ic}", f"{rm[0]:.4f}", f"{rm[sh_].min():.4f} to {rm[sh_].max():.4f}", f"{sm['last_shadow_block']['rate_mean']:.4f}", f"{sm['scored_blocks']['rate_mean_min']:.4f} to {sm['scored_blocks']['rate_mean_max']:.4f}",
                     f"{sm['rate_slope_per_s']['second_half_of_shadow']:+.1e}; {sm['rate_slope_per_s']['scored_windows']:+.1e}".replace("-", "−"),
                     f"{sm['last_shadow_block']['incoming_mean']:+.3f}".replace("-", "−"), f"{sm['scored_blocks']['incoming_mean_min']:+.3f} to {sm['scored_blocks']['incoming_mean_max']:+.3f}".replace("-", "−"),
                     f"{fr.min():.5f} to {fr.max():.5f}", f"{me.min():.1f} to {me.max():.1f}",
                     f"{rng([b['envelope_mean'] for b in pre], '.3f')}; {rng([b['envelope_mean'] for b in post], '.3f')}", f"{rng([100 * b['envelope_cv'] for b in pre], '.1f')}; {rng([100 * b['envelope_cv'] for b in post], '.1f')}",
                     f"{rng([1e3 * b['slow_rate_sd'] for b in pre], '.2f')}; {rng([1e3 * b['slow_rate_sd'] for b in post], '.2f')}"])
    add(""); add(table(["Record", "Target rate, first 50-s block (s⁻¹)", "over the shadow interval", "last shadow block", "range of the scored blocks", "Rate slope, second half of shadow; scored windows (s⁻¹ per s)", "Incoming mean, last shadow block (s⁻¹)", "range of the scored blocks",
                        "All-parcel filtered rate, 30 blocks (s⁻¹)", "All-parcel modal envelope, 30 blocks", "Target envelope mean, [600, 1000) s; scored", "Envelope modulation depth (%), [600, 1000) s; scored", "SD of the slow rate (10⁻³ s⁻¹), [600, 1000) s; scored"], rows))
    ins = [rec[ic]["settling"]["target_summary"]["last_shadow_block_inside_scored_range"] for ic in ICS]
    add(""); add(f"The last shadow block of the target's rate lies {'inside' if all(ins) else 'outside'} the range of the scored blocks in {'both records' if len(set(ins)) == 1 else 'one record'}; "
                 "the differences are in the fourth decimal of a rate near 0.62 s⁻¹. Whether this is settled enough for the arm is Kaiti's review.")
    add(""); add("## Not shown"); add("")
    add("No response to a field from the deep state: that is the −1 mV arm, which needs its own release after the settling review. No equivalence of histories: the comparison with the ramped record is between two realizations. "
        "Two initial conditions with two repeated windows each; windows of a trajectory are repeated measurements.")
    add(""); open(os.path.join(HERE, "base_close.md"), "w").write("\n".join(O)); print("\n".join(O)[:6000])


if __name__ == "__main__":
    main()
