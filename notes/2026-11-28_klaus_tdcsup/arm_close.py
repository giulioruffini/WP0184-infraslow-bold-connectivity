"""Closure note of one arm phase of the upper-state control U (Klaus, 28 November 2026).

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsup/arm_close.py neg|pos
writes arm_close_<phase>.md next to this file from <phase>/ledger.json, the pinned report <phase>/analysis_report.json and the report of
the baseline phase, base/analysis_report.json. Nothing is simulated or recomputed here. Entries per window are in the order IC 1402
window 1, 2, IC 1401 window 1, 2, and nothing is averaged over the two initial conditions. A dash marks a quantity that the frozen
rules leave unavailable or unassessed.
"""
import hashlib, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); BASE = os.path.join(HERE, "base"); ICS = (1402, 1401); NAME = dict(neg="U−1", pos="U+1"); FIELD = dict(neg=-1.0, pos=1.0)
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


def ratio(a, b):
    return None if (a is None or b is None or not b) else a / b


def main():
    ph = sys.argv[1]; nm = NAME[ph]; ARM = os.path.join(HERE, ph); rp = os.path.join(ARM, "analysis_report.json"); lp = os.path.join(ARM, "ledger.json"); R = json.load(open(rp)); L = json.load(open(lp))["rows"]; A = R["admission"]
    RB = json.load(open(os.path.join(BASE, "analysis_report.json"))); LB = {r["job"]: r for r in json.load(open(os.path.join(BASE, "ledger.json")))["rows"] if r["kind"] == "job_done"}
    op = next(r for r in L if r["kind"] == "block_open"); done = {r["job"]: r for r in L if r["kind"] == "job_done"}; start = {r["job"]: r for r in L if r["kind"] == "job_start"}; end = next(r for r in L if r["kind"] == "block_done")
    rec = {r["ic"]: r for r in R["records"]}; recb = {r["ic"]: r for r in RB["records"]}
    assert A["admitted"] == A["declared"] == 2 and not A["partial"] and A["release"] == op["release"] and sha(lp) == A["ledger_sha256"] and set(rec) == set(ICS) and A["phase"] == ph and not R.get("wrapper")
    assert not [r for r in L if r["kind"] == "job_failed"] and end.get("stopped") is None and all(not done[k]["problems"] for k in done) and all(abs(rec[ic]["u_mv"] - FIELD[ph]) < 1e-12 for ic in ICS)
    W = [(ic, w) for ic in ICS for w in (0, 1)]; ds = R["doses"][0]; cid = {ic: rec[ic]["id"] for ic in ICS}; ex = {ic: A["diagnostic_exports"][cid[ic]] for ic in ICS}; sx = {ic: A["spectral_exports"][cid[ic]] for ic in ICS}
    psi = A["paired_shadow_identity"]; refs = A["references"]; SR = R["spectral_rules"]; ts = R["tonic"]; O = []; add = O.append; t_end = op["t0"] + end["wall_s"]
    lr = lambda k: [ds["ics"][str(ic)][k]["window_log_ratios"][w] for ic, w in W]; met = lambda q, k: [rec[ic]["metrics"]["windows"][w][q][k] for ic, w in W]
    ap = lambda k: [rec[ic]["all_parcels"][w]["target"][k] for ic, w in W]; oth = lambda q, k: [rec[ic]["all_parcels"][w]["other_parcels"][q][k] for ic, w in W]
    rd = lambda k: [rec[ic]["reference_distance"]["rows"][w][k] for ic, w in W]; rdb = [recb[ic]["reference_distance"]["rows"][w]["distance_mv"] for ic, w in W]
    sw = [rec[ic]["spectra"]["windows"][w] for ic, w in W]; swb = [recb[ic]["spectra"]["windows"][w] for ic, w in W]; line = lambda s, k: [x[s][k] for x in sw]; lineb = lambda s, k: [x[s][k] for x in swb]
    uc = lambda k: [None if x["upper_carrier"] is None else x["upper_carrier"][k] for x in sw]; ucb = lambda k: [None if x["upper_carrier"] is None else x["upper_carrier"][k] for x in swb]
    n_rate = sum(bool(x["applicable"]) for x in sw); n_in = sum(bool(x["input"]["applicable"]) for x in sw); n_lock = sum(bool(x["locking"]["assessed"]) for x in sw)
    bp = [ratio(a, b) for a, b in zip(line("rate_upper", "band_power"), lineb("rate_upper", "band_power"))]; scr = ds["regime_screens"]
    base_sha = {str(r["ic"]): r["comparison"]["sources"]["test"]["sha256"] for r in RB["records"]}; assert all(refs[str(ic)][1] == base_sha[str(ic)] == LB[recb[ic]["id"]]["npz_sha256"] for ic in ICS), "an arm is not referenced to the admitted U archive"
    assert all(psi[cid[ic]]["chain_sha256"] == done[cid[ic]]["shadow_chain_sha256"] == LB[recb[ic]["id"]]["shadow_chain_sha256"] for ic in ICS), "shadow chains of an arm and its baseline differ"
    add(f"# The two {nm} records are admitted and equal their U baselines through the shadow interval; the rule finds an upper line of the target's rate in {n_rate} of 4 windows, "
        f"and the power of its rate in the upper band is {rng(bp, '.3g')} times that of U"); add("")
    add(f"Klaus, November 28, 2026, generated at {time.strftime('%H:%M %Z')} by `arm_close.py` from `{ph}/ledger.json`, the pinned report `{ph}/analysis_report.json` (SHA-256 `{sha(rp)[:16]}…`) and the report of the baseline phase "
        f"(SHA-256 `{sha(os.path.join(BASE, 'analysis_report.json'))[:16]}…`). Release `{op['release']}`, launch record `RELEASE_{ph}.md`. The note states admission, the paired identity with the baselines, the achieved state, the spectral lines "
        f"and the values of {nm} against U per window. Two initial conditions with two repeated windows each: the values are exploratory, and their acceptance and reading are Kaiti's. The tonic state is a high-drive operating point of the model, "
        "and the field is a voltage offset at one parcel; neither is a stimulation dose or a montage.")
    add(""); add("## Admission and resources"); add("")
    add(f"The block opened at {t(op['t0'])} and closed at {t(t_end)} ({end['wall_s'] / 60:.1f} min), with HEAD `{op['git_head'][:7]}` at launch, queue `{op['queue_sha'][:16]}…` and manifest `{op['manifest_sha'][:16]}…`. "
        f"The pinned report is a complete admission: {A['admitted']} of {A['declared']} declared records, not partial, at most {A['max_concurrent']} concurrent workers, {len(A['pins'])} worker pins and {len(A['report_pins'])} report pins. "
        "No job failed, no guard stopped the block and no record carries a problem.")
    add(""); add(table(["Record", "Started", "Wall (s)", "Peak RSS (GB)", "Memory level at start", "Free disk after (GB)", "Archive SHA-256", "Export (bytes; SHA-256)", "Spectral file (bytes; SHA-256)", "Reference: U archive SHA-256"],
                       [[f"{nm}, IC {ic}", t(start[cid[ic]]["t0"]), f"{done[cid[ic]]['wall_s']:.0f}", f"{done[cid[ic]]['rss_monitor_max_gb']:.1f}", f"{start[cid[ic]]['memory_level']:.0f}", f"{done[cid[ic]]['free_gb_after']:.0f}",
                         f"`{done[cid[ic]]['npz_sha256'][:12]}…`", f"{ex[ic]['bytes']}; `{ex[ic]['sha256'][:12]}…`", f"{sx[ic]['bytes']}; `{sx[ic]['sha256'][:12]}…`", f"`{refs[str(ic)][1][:12]}…`"] for ic in ICS]))
    add(""); add("Each arm is referenced to the U archive of its initial condition, the archive admitted in the baseline report and recorded in `base/ledger.json`, and normalized by that record's mean drive. The export target traces equal the archives bitwise "
                 f"({'yes' if all(ex[ic]['target_traces_bitwise'] for ic in ICS) else 'NO'}); the tie of the new demodulation at 40.8 Hz to the production one passes in both records ({'yes' if all(sx[ic]['tie']['pass_'] for ic in ICS) else 'NO'}).")
    add(""); add("## Paired identity with the baselines"); add("")
    add("Through the shadow interval, the first 400 s, each arm must be its baseline: the report compares the chain of state hashes written at every segment boundary and the archived onset diagnostics, and this note checks that the chain hash of each arm equals the one in `base/ledger.json`.")
    add(""); add(table(["Record", "State-hash chain equal to U", "Links; segments; end (s)", "Onset diagnostics bitwise equal", "Field zero in the shadow interval", "Initial rates equal", "Differs from U after the onset"],
                       [[f"{nm}, IC {ic}", f"yes, `{psi[cid[ic]]['chain_sha256'][:12]}…`", f"{psi[cid[ic]]['links']}; {psi[cid[ic]]['segments']}; {psi[cid[ic]]['t']:.0f}",
                         "yes, all " + str(len(psi[cid[ic]]['onset_diagnostics_bitwise'])) if all(psi[cid[ic]]['onset_diagnostics_bitwise'].values()) else "NO",
                         "yes" if psi[cid[ic]]['field_zero_in_shadow'] else "NO", "yes" if psi[cid[ic]]['initial_rates_equal'] else "NO", "yes" if psi[cid[ic]]['differs_after_onset'] else "NO"] for ic in ICS]))
    add(""); add("## Achieved state of the target"); add("")
    add(f"With the field of {format(FIELD[ph], '+.2f').replace('-', '−')} mV the isolated reference of the target lies {rng(rd('distance_with_offset_mv'), '+.3f')} mV-equivalent inside its upper Hopf point under the mean incoming input measured in these records "
        f"({rng(ap('mean_incoming'), '+.2f')} s⁻¹); a negative value is beyond that point. For U the distance was {rng(rdb, '.3f')} mV. The distance refers to the isolated target under a measured mean input and does not locate a bifurcation of the coupled network.")
    add(""); add(table(["Quantity", "IC 1402 w1, w2, IC 1401 w1, w2"], [
        [f"Mean rate of the target (s⁻¹); U", j(ap("mean_rate"), ".4f") + "; " + j(ap("reference_mean_rate"), ".4f")],
        [f"Rate RMS of the target (s⁻¹); U", j(ap("rate_rms"), ".4f") + "; " + j(ap("reference_rate_rms"), ".4f")],
        ["Smallest and largest rate of the target (s⁻¹)", "; ".join(f"{one(a, '.3f')} to {one(b, '.3f')}" for a, b in ap("rate_min_max"))],
        ["Mean incoming input of the target (s⁻¹); U", j(ap("mean_incoming"), "+.3f") + "; " + j(ap("reference_mean_incoming"), "+.3f")],
        ["Isolated-reference distance with the offset (mV-equivalent); U", j(rd("distance_with_offset_mv"), "+.3f") + "; " + j(rdb, "+.3f")],
        ["Largest rate of the target over the sigmoid range; nodes passing the physical check, of 82; nodes with an unassessed BOLD normalization, per record",
         "; ".join(f"{one(rec[ic]['physical']['target_rate_max_over_range'], '.3f')}, {rec[ic]['physical']['physical_nodes']}, {rec[ic]['physical']['bold_status_nonzero_nodes']}" for ic in ICS)],
        ["Mean rate change of the other 81 parcels, median (s⁻¹)", j(oth("mean_rate_change", "median"), "+.5f")],
        ["smallest to largest (s⁻¹)", "; ".join(f"{one(a, '+.5f')} to {one(b, '+.5f')}" for a, b in zip(oth("mean_rate_change", "min"), oth("mean_rate_change", "max")))]]))
    add(""); add("## Spectral lines and the upper carrier"); add("")
    add(f"Largest line of the Welch density in the lower band {SR['line_bands_hz']['lower'][0]:g}–{SR['line_bands_hz']['lower'][1]:g} Hz and in the upper band {SR['line_bands_hz']['upper'][0]:g}–{SR['line_bands_hz']['upper'][1]:g} Hz, "
        f"for the target's raw rate and for its incoming input, with the values of U after the semicolon where they are given. The rule of the rate phase (upper line inside {SR['passband_hz'][0]:g}–{SR['passband_hz'][1]:g} Hz with prominence at least "
        f"{SR['prominence_min']:g}) holds in {n_rate} of 4 windows, that of the input phase in {n_in} of 4, and the locking is assessed in {n_lock} of 4. Where a rule does not hold, the statistics of that phase are unavailable; the band powers are given in every window. "
        "A line of the target at the frequency of an incoming line may be forced; agreement of frequencies does not establish forcing, and it does not establish autonomy. The locking value is a phase-consistency statistic.")
    add(""); add(table(["Quantity of the target", "IC 1402 w1, w2, IC 1401 w1, w2"], [
        ["Rate, upper line (Hz); U", j(line("rate_upper", "f_hz"), ".3f") + "; " + j(lineb("rate_upper", "f_hz"), ".3f")],
        ["its prominence; U", j(line("rate_upper", "prominence"), ".3g") + "; " + j(lineb("rate_upper", "prominence"), ".3g")],
        ["Power of the rate in the upper band (s⁻²); U", j(line("rate_upper", "band_power"), ".3g") + "; " + j(lineb("rate_upper", "band_power"), ".3g")],
        ["ratio to U", j(bp, ".3g")],
        ["Rate, lower line (Hz); its line power (s⁻²); U", j(line("rate_lower", "f_hz"), ".3f") + "; " + j(line("rate_lower", "line_power"), ".3g") + "; " + j(lineb("rate_lower", "line_power"), ".3g")],
        ["Incoming input, upper line (Hz); its line power (s⁻²); U", j(line("incoming_upper", "f_hz"), ".3f") + "; " + j(line("incoming_upper", "line_power"), ".3g") + "; " + j(lineb("incoming_upper", "line_power"), ".3g")],
        ["Incoming input, lower line (Hz); its line power (s⁻²); U", j(line("incoming_lower", "f_hz"), ".3f") + "; " + j(line("incoming_lower", "line_power"), ".3g") + "; " + j(lineb("incoming_lower", "line_power"), ".3g")],
        ["Rule of the rate phase", ", ".join("holds" if x["applicable"] else "does not hold" for x in sw)],
        ["Upper carrier of the rate (Hz); U", j(uc("f_hz"), ".3f") + "; " + j(ucb("f_hz"), ".3f")],
        ["Envelope mean (s⁻¹); U", j(uc("envelope_mean"), ".4f") + "; " + j(ucb("envelope_mean"), ".4f")],
        ["Envelope coefficient of variation; U", j(uc("envelope_cv"), ".3f") + "; " + j(ucb("envelope_cv"), ".3f")],
        ["Phase slips", j(uc("slips"), "d")],
        ["Rule of the input phase", ", ".join("holds" if x["input"]["applicable"] else "does not hold" for x in sw)],
        ["Rate–input locking; lag (rad)", j([x["locking"]["plv"] for x in sw], ".3f") + "; " + j([x["locking"]["lag_rad"] for x in sw], "+.2f")],
        ["Other parcels with an upper line in the passband, of 81; U", j([x["other_parcels"]["with_an_upper_line_in_the_passband"] for x in sw], "d") + "; " + j([x["other_parcels"]["with_an_upper_line_in_the_passband"] for x in swb], "d")]]))
    add(""); add(f"## {nm} against U: slow endpoints and legacy quantities"); add("")
    flagged = [f"IC {ic} window {w + 1}" for ic in ICS for w in (0, 1) if scr[str(ic)]["windows"][w]]
    add(f"Per window, each against the U baseline of the same initial condition, under U's mean-drive normalization for the BOLD rows unless stated. The 40.8-Hz carrier quantities and the 25–60 Hz screen of the frozen scorer are legacy quantities in this state. "
        + (f"The regime-review screen is set in {'all four windows' if len(flagged) == 4 else ', '.join(flagged)}, so no value is pooled over the two initial conditions; it marks the records for review and is no evidence of a transition."
           if flagged else "The regime-review screen is not set in any window; nothing is pooled over the two initial conditions here in any case."))
    cv = {ic: rec[ic].get("covariance") or [] for ic in ICS}; cov = lambda k: [cv[ic][w][k] if cv[ic] else None for ic, w in W]
    add(""); add(table(["Quantity of the target", "IC 1402 w1, w2, IC 1401 w1, w2"], [
        ["Mean rate change (%)", j([100 * x for x in met("rate", "target_mean_rel")], "+.2f")],
        ["Rate RMS, log ratio", j(met("rate", "target_rms_log_ratio"), "+.3f")],
        ["25–60 Hz rate power, ratio (legacy screen statistic, interval [0.1, 10])", j(met("regime", "target_gamma_ratio"), ".3g")],
        ["Rate ISO power, log ratio", j(lr("rate_iso"), "+.3f")], ["Drive ISO power, log ratio", j(lr("drive_iso"), "+.3f")],
        ["BOLD fluctuation power, 0.01–0.1 Hz, U's normalization, log ratio", j(lr("bold_fixed_iso"), "+.3f")], ["The same under the record's own normalization, log ratio", j(lr("bold_own_iso"), "+.3f")],
        ["Mean FC of the target with the other 81 parcels; U", j(cov("fc_mean"), "+.3f") + "; " + j(cov("native_fc_mean"), "+.3f")], ["Change of that mean FC", j(cov("fc_mean_change"), "+.3f")],
        ["of which through the local term; through the incoming term", j(cov("fc_local_term_mean_change"), "+.3f") + "; " + j(cov("fc_incoming_term_mean_change"), "+.3f")]]))
    un = [f"IC {ic}: {rec[ic]['covariance_unavailable']}" for ic in ICS if rec[ic].get("covariance_unavailable")]
    if un:
        add(""); add("Covariance terms unavailable: " + "; ".join(un) + ".")
    add(""); add("## Not shown"); add("")
    add("No uncertainty across independent realizations: two initial conditions, two repeated windows each. No bifurcation of the coupled network, and no attribution of a line of the target to its own cycle or to forcing by its input. "
        "No exact replay of the target under the arm's inputs: the stage inputs are retained on the baselines only.")
    add(""); open(os.path.join(HERE, f"arm_close_{ph}.md"), "w").write("\n".join(O)); print("\n".join(O)[:6000])


if __name__ == "__main__":
    main()
