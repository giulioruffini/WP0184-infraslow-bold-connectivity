"""Closure note of the baseline phase of the upper-state control U (Klaus, 28 November 2026).

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsup/base_close.py
writes base_close.md next to this file from base/ledger.json and the pinned base/analysis_report.json. One quantity is computed here and
is marked as such: the 100-s block means of the target's 74-Hz envelope, read from the admitted spectral files base/spec/<id>.npz, whose
hashes the report binds. Nothing is simulated. Entries per window are in the order IC 1402 window 1, 2, IC 1401 window 1, 2, and nothing
is averaged over the two initial conditions. A dash marks a quantity that the frozen rules leave unavailable or unassessed.
"""
import hashlib, json, os, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.join(HERE, "base"); ICS = (1402, 1401)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
t = lambda x: time.strftime("%H:%M:%S", time.localtime(x))
one = lambda x, fmt: "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else format(x, fmt).replace("-", "−")
j = lambda v, fmt: ", ".join(one(x, fmt) for x in v)


def rng(v, fmt):
    v = [x for x in v if x is not None]
    if not v:
        return "—"
    a, b = format(min(v), fmt), format(max(v), fmt); return (a if a == b else f"{a} to {b}").replace("-", "−")


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---:" if i else "---" for i in range(len(head))) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def envelope_blocks(cid, width=100.0):
    """Block means and coefficients of variation of |a_U| of the target from the admitted spectral file (computed here)."""
    with np.load(os.path.join(BASE, "spec", cid + ".npz"), allow_pickle=False) as z:
        tt = z["t"]; amp = np.abs(z["aU"][0])
    rows = []
    for lo in np.arange(np.floor(tt[0] / width) * width, tt[-1], width):
        mk = (tt >= lo) & (tt < lo + width)
        if mk.sum() > 2:
            rows.append(dict(t0=float(lo), t1=float(lo + width), mean=float(amp[mk].mean()), cv=float(amp[mk].std() / amp[mk].mean()) if amp[mk].mean() > 0 else None))
    return rows


def main():
    rp = os.path.join(BASE, "analysis_report.json"); lp = os.path.join(BASE, "ledger.json"); R = json.load(open(rp)); L = json.load(open(lp))["rows"]; A = R["admission"]
    op = next(r for r in L if r["kind"] == "block_open"); done = {r["job"]: r for r in L if r["kind"] == "job_done"}; start = {r["job"]: r for r in L if r["kind"] == "job_start"}; end = next(r for r in L if r["kind"] == "block_done")
    rec = {r["ic"]: r for r in R["records"]}; assert A["admitted"] == A["declared"] == 2 and not A["partial"] and A["release"] == op["release"] and sha(lp) == A["ledger_sha256"] and set(rec) == set(ICS)
    assert not [r for r in L if r["kind"] == "job_failed"] and end.get("stopped") is None and all(not done[k]["problems"] for k in done)
    W = [(ic, w) for ic in ICS for w in (0, 1)]; ds = R["doses"][0]; cid = {ic: rec[ic]["id"] for ic in ICS}; st = {ic: A["stage_inputs"][cid[ic]] for ic in ICS}; ex = {ic: A["diagnostic_exports"][cid[ic]] for ic in ICS}
    sx = {ic: A["spectral_exports"][cid[ic]] for ic in ICS}; tn = {ic: A["tonic"][cid[ic]] for ic in ICS}; ts = R["tonic"]; SR = R["spectral_rules"]; O = []; add = O.append; t_end = op["t0"] + end["wall_s"]
    lr = lambda k: [ds["ics"][str(ic)][k]["window_log_ratios"][w] for ic, w in W]; met = lambda q, k: [rec[ic]["metrics"]["windows"][w][q][k] for ic, w in W]
    ap = lambda k: [rec[ic]["all_parcels"][w]["target"][k] for ic, w in W]; oth = lambda q, k: [rec[ic]["all_parcels"][w]["other_parcels"][q][k] for ic, w in W]
    rd = lambda k: [rec[ic]["reference_distance"]["rows"][w][k] for ic, w in W]; md = lambda k: [rec[ic]["mean_drive"]["rows"][w][k] for ic, w in W]; WR = R.get("wrapper")
    mdn = lambda k: [rec[ic]["mean_drive"]["rows"][2][k] for ic in ICS]                 # normalization interval, one value per record
    sw = [rec[ic]["spectra"]["windows"][w] for ic, w in W]; line = lambda s, k: [x[s][k] for x in sw]; uc = lambda k: [None if x["upper_carrier"] is None else x["upper_carrier"][k] for x in sw]
    dist = rd("distance_mv"); n_rate = sum(bool(x["applicable"]) for x in sw); n_in = sum(bool(x["input"]["applicable"]) for x in sw); n_lock = sum(bool(x["locking"]["assessed"]) for x in sw); fl = [x["rate_upper"]["f_hz"] for x in sw if x["applicable"]]
    add(f"# The two upper-state baselines are admitted; under the measured mean input the isolated reference of the target lies {rng(dist, '.2f')} mV-equivalent inside its upper Hopf point"
        + (f", and the target's rate has a line at {rng(fl, '.2f')} Hz in {n_rate} of 4 windows" if fl else ", and the rule finds no upper line of the target's rate in any window")); add("")
    add(f"Klaus, November 28, 2026, generated at {time.strftime('%H:%M %Z')} by `base_close.py` from `base/ledger.json` and the report `base/analysis_report.json` "
        f"(SHA-256 `{sha(rp)[:16]}…`){', written through `base_report_wrapper.py`' if WR else ''}. Release `{op['release']}` (Kaiti, `../2026-11-28_kaiti_tdcsup_review/production_release.md`), launch record `RELEASE_base.md`. "
        "This note states admission, the verification of the retained inputs, exports and spectral files, the achieved state of the target, its spectral lines and descriptive settling values, for Kaiti's review before any arm release. "
        "It makes no claim about the response to a field: neither arm has been released. The tonic state is a high-drive operating point of the model, not a stimulation dose.")
    add(""); add("## Admission and resources"); add("")
    add(f"The block opened at {t(op['t0'])} and closed at {t(t_end)} ({end['wall_s'] / 60:.1f} min), with HEAD `{op['git_head'][:7]}` at launch, queue `{op['queue_sha'][:16]}…` and manifest `{op['manifest_sha'][:16]}…`. "
        f"The admission by the pinned function `admit_up` is complete: {A['admitted']} of {A['declared']} declared records, not partial, at most {A['max_concurrent']} concurrent workers, {len(A['pins'])} worker pins and {len(A['report_pins'])} report pins. "
        "No job failed, no guard stopped the block and no record carries a problem.")
    if WR:
        add(""); add(f"The pinned command `r1_tdcsup_report.py --report base` admitted both records and then stopped in its function `{WR['replaced_function']}`: {WR['reason']}. The fixture did not meet this case, because its reference is a "
                     f"native of the new worker. The pinned script (SHA-256 `{WR['pinned_script_sha256'][:12]}…`) is unchanged, since the frozen admission binds the block to it. The report was written through `base_report_wrapper.py` "
                     f"(SHA-256 `{WR['sha256'][:12]}…`), which imports the pinned module and replaces that one function: the reference's mean drive of a scoring window is marked unavailable, and for the normalization interval it is the "
                     "reference's normalization mean. The admission, the frozen scorer and every other function run as pinned. Whether a report through this wrapper closes the phase is Kaiti's decision.")
    add(""); add(table(["Record", "Started", "Wall (s)", "Peak RSS (GB)", "Memory level at start", "Free disk after (GB)", "Archive SHA-256", "Export (bytes; SHA-256)", "Spectral file (bytes; SHA-256)", "Stage inputs (bytes; SHA-256)"],
                       [[f"U, IC {ic}", t(start[cid[ic]]["t0"]), f"{done[cid[ic]]['wall_s']:.0f}", f"{done[cid[ic]]['rss_monitor_max_gb']:.1f}", f"{start[cid[ic]]['memory_level']:.0f}", f"{done[cid[ic]]['free_gb_after']:.0f}",
                         f"`{done[cid[ic]]['npz_sha256'][:12]}…`", f"{ex[ic]['bytes']}; `{ex[ic]['sha256'][:12]}…`", f"{sx[ic]['bytes']}; `{sx[ic]['sha256'][:12]}…`", f"{st[ic]['bytes']}; `{st[ic]['sha256'][:12]}…`"] for ic in ICS]))
    add(""); add("## The tonic state is the declared one"); add("")
    add(f"The target's tonic input is {tn[1402]['p_target']!r} s⁻¹ in both records: the native {tn[1402]['p_target_native']!r} s⁻¹ plus {tn[1402]['dp_per_s']!r} s⁻¹, the equivalent of an offset of {ts['mv_equivalent']:.3f} mV "
        f"(p_U = I_H,upper − g × {ts['distance_mv']:g} mV − C_ref, with I_H,upper = {ts['I_H_upper_per_s']!r} s⁻¹, g = {ts['g_per_mv']:.5f} s⁻¹ per mV and C_ref = {ts['C_ref_per_s']:.4f} s⁻¹). "
        f"The value read at the kernel boundary equals it ({'yes' if all(tn[ic]['kernel_par_target'] == tn[ic]['p_target'] == ts['p_u_per_s'] for ic in ICS) else 'NO'}), and the initial vectors are the accepted ones "
        f"(SHA-256 `{tn[1402]['x0_sha'][:12]}…` for IC 1402 and `{tn[1401]['x0_sha'][:12]}…` for IC 1401, equal to the case in both). No field was applied.")
    add(""); add("## The retained inputs, the exports and the spectral files are verified"); add("")
    rows = []
    for ic in ICS:
        s = st[ic]; ir = s["independent_chunk_replay"]; ws = s["worker_self_replay"]; x = sx[ic]; dv = x["summary_max_rel_dev"]
        rows.append([f"U, IC {ic}", s["steps"], s["chunks"], f"{ir['chunks']} of {s['chunks']}, {'all bitwise' if ir['all_bitwise'] and ir['whole_record'] else 'NOT bitwise'}, largest difference {ir['max_abs']:.1g}", f"{ir['seconds']:.1f}",
                     "yes" if s["post_step_equals_next_first_stage_at_every_step"] else "NO", "yes" if s["final_state_bitwise"] else "NO", "yes" if all(ws.values()) else "NO", f"{s['delivered_mean_max_rel_dev']:.1e}", f"{s['exported_mean_incoming_rel_dev']:.1e}",
                     "yes" if ex[ic]["target_traces_bitwise"] else "NO", f"{'passes' if x['tie']['pass_'] else 'FAILS'}, {max(x['tie']['a_max_rel'], x['tie']['c_max_rel']):.1g}",
                     f"{max(dv.values()):.1e}" if dv else "—", f"{x['bins']}; {', '.join(str(n) for n in x['segments'])}"])
    add(table(["Record", "Steps", "Chunks", "Independent plain-Python replay of every chunk", "Replay time (s)", "Post-step input equals the next first-stage input at every step", "Final state bitwise", "Worker's own replay, all six streams",
               "Delivered mean input, largest relative deviation", "Exported mean incoming input, relative deviation", "Export target traces equal the archive bitwise",
               "Tie of the new demodulation at 40.8 Hz to the production one, largest relative deviation", "Spectral statistics recomputed from the file, largest relative deviation from the sidecar", "Spectral bins; segments per window"], rows))
    add(""); add("The independent replay integrates the target from each recorded chunk-start state with the retained four-stage inputs, in plain Python floats written from the model equations, and reproduces every recorded chunk-end state. "
                 "It is an identity for unchanged inputs; it is no error bound for a replay under altered inputs. The spectral statistics are recomputed from the stored densities and demodulates by the declared rules, with the same availability "
                 "required on both sides; the demodulation itself cannot be repeated once scratch is retired and rests on the worker's tie.")
    add(""); add("## Achieved state of the target"); add("")
    add(f"The rule fixed p_U so that the isolated reference would lie {ts['distance_mv']:g} mV-equivalent inside its upper Hopf point at the native mean incoming input of {ts['C_ref_per_s']:+.3f} s⁻¹. "
        f"In the coupled records the target's mean incoming input is {rng(ap('mean_incoming'), '+.2f')} s⁻¹, which leaves {rng(dist, '.3f')} mV-equivalent. "
        f"By the plateau identity an offset of u mV changes that distance by −u: {rng([d + 1 for d in dist], '.2f')} mV for −1 mV and {rng([d - 1 for d in dist], '+.2f')} mV for +1 mV. "
        "These distances refer to the isolated target under the mean input measured here; neither the nominal nor the achieved value locates a bifurcation of the coupled network, and the mean incoming input of an arm is its own outcome.")
    add(""); add(table(["Quantity", "IC 1402 w1, w2, IC 1401 w1, w2"], [
        ["Mean rate of the target (s⁻¹); native", j(ap("mean_rate"), ".4f") + "; " + j(ap("reference_mean_rate"), ".4f")],
        ["Rate RMS of the target (s⁻¹); native", j(ap("rate_rms"), ".4f") + "; " + j(ap("reference_rate_rms"), ".4f")],
        ["Smallest and largest rate of the target (s⁻¹)", "; ".join(f"{one(a, '.3f')} to {one(b, '.3f')}" for a, b in ap("rate_min_max"))],
        ["Largest rate of the target over the sigmoid range, per record", ", ".join(one(rec[ic]["physical"]["target_rate_max_over_range"], ".3f") for ic in ICS)],
        ["Mean incoming input of the target (s⁻¹); native", j(ap("mean_incoming"), "+.3f") + "; " + j(ap("reference_mean_incoming"), "+.3f")],
        ["Achieved isolated-reference distance (mV-equivalent); nominal", j(dist, ".3f") + f"; {ts['distance_mv']:g}"],
        ["Mean drive X = 270 r_f + p + C_f (s⁻¹)", j(md("record"), ".2f")],
        ["over the normalization interval, per record; native", j(mdn("record"), ".2f") + "; " + j(mdn("reference"), ".2f")],
        ["of that difference: direct tonic term; the rest (s⁻¹), per record", j(mdn("direct_tonic_term"), ".2f") + "; " + j(mdn("difference_without_tonic_term"), "+.2f")],
        ["Local rate term 270 Δr; change of the mean incoming input (s⁻¹)", j(md("local_rate_term_270_dr"), "+.2f") + "; " + j(md("incoming_mean_change"), "+.2f")],
        ["Mean rate change of the other 81 parcels, median (s⁻¹)", j(oth("mean_rate_change", "median"), "+.4f")],
        ["smallest to largest (s⁻¹)", "; ".join(f"{one(a, '+.4f')} to {one(b, '+.4f')}" for a, b in zip(oth("mean_rate_change", "min"), oth("mean_rate_change", "max")))],
        ["relative change, median (%)", j([100 * x for x in oth("mean_rate_relative_change", "median")], "+.2f")]]))
    add(""); add("## Spectral lines and the upper carrier"); add("")
    add(f"Largest line of the Welch density (Hann segments of {SR['segment_s']:g} s) in the lower band {SR['line_bands_hz']['lower'][0]:g}–{SR['line_bands_hz']['lower'][1]:g} Hz and in the upper band "
        f"{SR['line_bands_hz']['upper'][0]:g}–{SR['line_bands_hz']['upper'][1]:g} Hz, for the target's raw rate and for its incoming input. The upper-carrier statistics of the rate (demodulation at {SR['f_upper_hz']:g} Hz, passband "
        f"{SR['passband_hz'][0]:g}–{SR['passband_hz'][1]:g} Hz) are read only where the upper line of the rate lies inside the passband with prominence at least {SR['prominence_min']:g}: {n_rate} of 4 windows. "
        f"The phase of the incoming input is read only where its own upper line passes the same test and its demodulate is reliable by the production carrier rule: {n_in} of 4 windows. The locking of rate to input is given only where both hold: {n_lock} of 4 windows. "
        "A line of the target at the frequency of an incoming line may be forced; agreement of frequencies does not establish forcing, and it does not establish autonomy. The locking value is a phase-consistency statistic.")
    add(""); add(table(["Quantity of the target", "IC 1402 w1, w2, IC 1401 w1, w2"], [
        ["Rate, upper line (Hz); prominence", j(line("rate_upper", "f_hz"), ".3f") + "; " + j(line("rate_upper", "prominence"), ".3g")],
        ["its line power; power of the upper band (s⁻²)", j(line("rate_upper", "line_power"), ".3g") + "; " + j(line("rate_upper", "band_power"), ".3g")],
        ["Rate, lower line (Hz); prominence", j(line("rate_lower", "f_hz"), ".3f") + "; " + j(line("rate_lower", "prominence"), ".3g")],
        ["its line power; power of the lower band (s⁻²)", j(line("rate_lower", "line_power"), ".3g") + "; " + j(line("rate_lower", "band_power"), ".3g")],
        ["Incoming input, upper line (Hz); prominence", j(line("incoming_upper", "f_hz"), ".3f") + "; " + j(line("incoming_upper", "prominence"), ".3g")],
        ["its line power (s⁻²)", j(line("incoming_upper", "line_power"), ".3g")],
        ["Incoming input, lower line (Hz); prominence", j(line("incoming_lower", "f_hz"), ".3f") + "; " + j(line("incoming_lower", "prominence"), ".3g")],
        ["its line power (s⁻²)", j(line("incoming_lower", "line_power"), ".3g")],
        ["Rule of the rate phase", ", ".join("holds" if x["applicable"] else "does not hold" for x in sw)],
        ["Upper carrier of the rate (Hz)", j(uc("f_hz"), ".3f")], ["Envelope mean (s⁻¹); coefficient of variation", j(uc("envelope_mean"), ".4f") + "; " + j(uc("envelope_cv"), ".3f")],
        ["Phase slips; fraction of samples below a tenth of the median amplitude", j(uc("slips"), "d") + "; " + j(uc("low_fraction"), ".3f")],
        ["Rule of the input phase", ", ".join("holds" if x["input"]["applicable"] else "does not hold" for x in sw)],
        ["Upper carrier of the incoming input (Hz); envelope mean (s⁻¹)", j([x["input"]["f_hz"] for x in sw], ".3f") + "; " + j([x["input"]["envelope_mean"] for x in sw], ".4f")],
        ["Rate–input locking; lag (rad)", j([x["locking"]["plv"] for x in sw], ".3f") + "; " + j([x["locking"]["lag_rad"] for x in sw], "+.2f")],
        ["Other parcels with an upper line in the passband, of 81", j([x["other_parcels"]["with_an_upper_line_in_the_passband"] for x in sw], "d")],
        ["Lower line of the other parcels, median (Hz)", j([x["other_parcels"]["lower_line_hz"]["median"] for x in sw], ".3f")]]))
    add(""); add("## Against the matched native record: slow endpoints and legacy quantities"); add("")
    add("Per window, each against the matched native record of the same initial condition. The 40.8-Hz carrier quantities and the 25–60 Hz screen of the frozen scorer are legacy quantities in this state: they describe the response near 41 Hz "
        f"and cannot diagnose the loss of the upper cycle. Screen status: {'; '.join(f'IC {ic}: ' + ds['regime_screens'][str(ic)]['status'] for ic in ICS)}. These are baselines, not responses to a field.")
    cv = {ic: rec[ic].get("covariance") or [] for ic in ICS}; cov = lambda k: [cv[ic][w][k] if cv[ic] else None for ic, w in W]
    add(""); add(table(["Quantity of the target", "IC 1402 w1, w2, IC 1401 w1, w2"], [
        ["Mean rate change (%)", j([100 * x for x in met("rate", "target_mean_rel")], "+.0f")],
        ["Rate RMS, log ratio", j(met("rate", "target_rms_log_ratio"), "+.3f")],
        ["25–60 Hz rate power, ratio (legacy screen statistic, bounds 0.1 and 10)", j(met("regime", "target_gamma_ratio"), ".3g")],
        ["Crossing carrier near 41 Hz (Hz, legacy); native", j(met("regime", "target_crossing_carrier_hz"), ".2f") + "; " + j(met("regime", "native_target_crossing_carrier_hz"), ".2f")],
        ["Rate ISO power, log ratio", j(lr("rate_iso"), "+.3f")], ["Drive ISO power, log ratio", j(lr("drive_iso"), "+.3f")],
        ["BOLD fluctuation power, 0.01–0.1 Hz, native normalization, log ratio", j(lr("bold_fixed_iso"), "+.3f")], ["The same under the record's own normalization, log ratio", j(lr("bold_own_iso"), "+.3f")],
        ["Mean FC of the target with the other 81 parcels; native", j(cov("fc_mean"), "+.3f") + "; " + j(cov("native_fc_mean"), "+.3f")], ["Change of that mean FC", j(cov("fc_mean_change"), "+.3f")],
        ["of which through the local term; through the incoming term", j(cov("fc_local_term_mean_change"), "+.3f") + "; " + j(cov("fc_incoming_term_mean_change"), "+.3f")]]))
    un = [f"IC {ic}: {rec[ic]['covariance_unavailable']}" for ic in ICS if rec[ic].get("covariance_unavailable")]
    if un:
        add(""); add("Covariance terms unavailable: " + "; ".join(un) + ".")
    mg = [rec[ic]["mean_drive"] for ic in ICS]
    add(""); add(f"The own normalization divides by a mean drive {rng([a / b for a, b in zip(mdn('record'), mdn('reference'))], '.2f')} times the native one, of which the direct tonic term is the larger part, so the two BOLD rows differ by a fixed factor per record. "
                 f"Mean-gain consistency check (descriptive): the ratio of the window-mean fixed-normalization BOLD to the normalized mean-drive offset is {rng([x for m in mg for x in m['mean_gain_ratios']], '.5f')} over both windows and both records, "
                 f"relative spread {rng([m['mean_gain_relative_spread'] for m in mg], '.1e')}. Equal ratios bound neither a residual transient nor contamination of the 0.01–0.1 Hz band.")
    add(""); add("## Settling, descriptive"); add("")
    add("Block means of the target's raw rate and incoming input from the retained stage inputs (50-s blocks from initialization), of the all-parcel filtered rate (100-s blocks), and of the target's 74-Hz envelope (100-s blocks, computed here from the admitted "
        "spectral files). The windows are [1000, 2000) and [2000, 3000) s; the interval before 400 s is the shadow interval of the planned arms. The range of the scored blocks is context, not an equivalence margin.")
    rows = []; ins = []
    for ic in ICS:
        S = rec[ic]["settling"]; tsi = S["target_stage_inputs"]; te = np.array(tsi["t_end"]); rm = np.array(tsi["rate_mean"]); sm = S["target_summary"]; sh_ = te <= S["shadow_end"]; w0 = S["windows_abs"][0][0]
        fr = np.array([b["mean"] for b in S["all_parcel_filtered_rate"]]); eb = envelope_blocks(cid[ic]); pre = [b for b in eb if b["t1"] <= w0]; post = [b for b in eb if b["t0"] >= w0]; ins.append(sm["last_shadow_block_inside_scored_range"])
        rows.append([f"U, IC {ic}", f"{rm[0]:.4f}", f"{rm[sh_].min():.4f} to {rm[sh_].max():.4f}", f"{sm['last_shadow_block']['rate_mean']:.4f}", f"{sm['scored_blocks']['rate_mean_min']:.4f} to {sm['scored_blocks']['rate_mean_max']:.4f}",
                     f"{sm['rate_slope_per_s']['second_half_of_shadow']:+.1e}; {sm['rate_slope_per_s']['scored_windows']:+.1e}".replace("-", "−"),
                     f"{sm['last_shadow_block']['incoming_mean']:+.3f}".replace("-", "−"), f"{sm['scored_blocks']['incoming_mean_min']:+.3f} to {sm['scored_blocks']['incoming_mean_max']:+.3f}".replace("-", "−"),
                     f"{sm['incoming_slope_per_s']['second_half_of_shadow']:+.1e}; {sm['incoming_slope_per_s']['scored_windows']:+.1e}".replace("-", "−"),
                     f"{fr.min():.5f} to {fr.max():.5f}", f"{rng([b['mean'] for b in pre], '.4f')}; {rng([b['mean'] for b in post], '.4f')}", f"{rng([100 * b['cv'] for b in pre if b['cv'] is not None], '.1f')}; {rng([100 * b['cv'] for b in post if b['cv'] is not None], '.1f')}"])
    add(""); add(table(["Record", "Target rate, first 50-s block (s⁻¹)", "over the shadow interval", "last shadow block", "range of the scored blocks", "Rate slope, second half of shadow; scored windows (s⁻¹ per s)", "Incoming mean, last shadow block (s⁻¹)",
                        "range of the scored blocks", "Incoming slope, second half of shadow; scored windows (s⁻¹ per s)", "All-parcel filtered rate, 30 blocks (s⁻¹)", "74-Hz envelope mean of the target, blocks before 1000 s; scored blocks (s⁻¹)",
                        "its modulation depth per block (%), before 1000 s; scored"], rows))
    add(""); add(f"The last shadow block of the target's rate lies {'inside' if all(ins) else ('outside' if not any(ins) else 'inside in one record and outside in the other, relative to')} the range of the scored blocks"
                 f"{' in both records' if len(set(ins)) == 1 else ''}. Whether this is settled enough for the arms is Kaiti's review.")
    add(""); add("## Not shown"); add("")
    add("No response to a field from the upper state: that is the two arms, each with its own release after this review. No bifurcation of the coupled network: the distances above refer to the isolated target under a measured mean input. "
        "No attribution of the target's lines to its own cycle or to forcing by its input. Two initial conditions with two repeated windows each; windows of a trajectory are repeated measurements.")
    add(""); open(os.path.join(HERE, "base_close.md"), "w").write("\n".join(O)); print("\n".join(O)[:7000])


if __name__ == "__main__":
    main()
