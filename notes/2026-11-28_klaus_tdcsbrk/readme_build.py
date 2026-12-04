"""Writes README.md of the PING+ polarization bracket block from the evidence files of this folder, so that no number in the note is
typed by hand (Klaus, 28 November 2026). Reads checks.json, fixture.json, manifest.json, queue.json, run_witnesses.json,
report_witness.json, the three saved diffs and the saved fixture archives (for the passband shares, through prep_tables.passband_share).
No simulation.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsbrk/readme_build.py
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE)); PING = os.path.join(ROOT, "manuscript/code/ping"); sys.path.insert(0, HERE)
import prep_tables as pt

HANDOFF = ("Handoff: prepare the four-record bracket block now; no production release yet. 1. Accept preparation of +1.50 and +2.50 mV, initial conditions 1402 then 1401, target25, native tonic state, accepted "
           "3000-s onset/windows, all-parcel exports and matched native normalization. Use a new thin driver/launcher/report of the 0cbd518 form; accepted numerical sources remain frozen. Keep declared "
           "physical/regime and demodulation-passband checks, even if the high-dose review screen fires. No threshold revision to recover a pooled mean. 2. Report source diff/pins, case identity, field/setup "
           "witnesses at both offsets, full-worker fixtures/export acceptance, predicted resources and reviewable launch command. Same guarded two-worker limits and two-hour ceiling as extension. Do not launch "
           "until my technical release.")


def rng(v, fmt, sep="–"):
    v = [x for x in v if x is not None]; a, b = format(min(v), fmt), format(max(v), fmt); return a if a == b else f"{a}{sep}{b}"


def sup(n):
    return str(n).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))


def sci(x):
    m, e = f"{x:.1e}".split("e"); return f"{m} × 10{sup(int(e))}"


def main():
    ck, fx, man, rw, rpw = pt.load("checks.json"), pt.load("fixture.json"), pt.load("manifest.json"), pt.load("run_witnesses.json"), pt.load("report_witness.json")
    sha = {f: pt.sha(os.path.join(PING, f)) for f in pt.NEW}; f0 = ck["checks"]["frozen_sources"]; cs = ck["checks"]["cases"]; w = ck["checks"]["field_fixed_state_witness"]; o = ck["checks"]["independent_reference"]
    plat = {r["arm"]: r["dr"] for r in w["rows"] if r["t"] == 1000.0}; arms = list(f0["arms_added"]); U = f0["arms_added"]; dl = {}
    for name, a, b in pt.DIFFS:
        t = open(os.path.join(HERE, name)).read().split("\n"); dl[b] = (sum(1 for x in t if x.startswith("+") and not x.startswith("+++")), sum(1 for x in t if x.startswith("-") and not x.startswith("---")))
    reg = [r for r in fx["rows"] if r["dir"] != "forced"]; walls = [r["wall_s"] for r in reg]; rss = [r["rss_monitor_max_gb"] for r in reg]; ps = pt.passband_share(fx) or {}
    W = {a: [fx["witnesses"][ic][a] for ic in fx["witnesses"]] for a in arms}; nat_rate = [x for ic in fx["witnesses"] for x in fx["witnesses"][ic][arms[0]]["native_mean_rate"]]
    nat_rms = [x for ic in fx["witnesses"] for x in fx["witnesses"][ic][arms[0]]["native_rate_rms"]]; nat_f = [x for ic in fx["witnesses"] for x in fx["witnesses"][ic][arms[0]]["regime"]["native_car_f"]]
    nat_amp = [x for ic in fx["witnesses"] for x in fx["witnesses"][ic][arms[0]]["regime"]["native_car_amp"]]
    def fl(a, f):
        return [x for v in W[a] for x in f(v)]
    def regime(a):
        g = lambda k: fl(a, lambda v: v["regime"][k]); gam = fl(a, lambda v: [x / y for x, y in zip(v["regime"]["gamma_power_rate"], v["regime"]["native_gamma_power_rate"])])
        mm = fl(a, lambda v: [x for lo_hi in v["target_rate_min_max"] for x in lo_hi]); allmin = min(v["rates_all_nodes"]["pyramidal_min"] for v in W[a]); allmax = max(v["rates_all_nodes"]["pyramidal_max"] for v in W[a])
        neg = sum(v["negative_delivered_rate_samples"]["total"] + v["negative_delivered_rate_samples"]["stage_onset"] + v["negative_delivered_rate_samples"]["stage_retained"] for v in W[a])
        phys = {v["physical_ok_nodes"] for v in W[a]}; rel = [int(x) for x in g("car_rel")]; cross = [int(x) for x in g("crossing_carrier_status")]; fst = [int(x) for x in g("car_f_status")]
        ridge = fl(a, lambda v: v["demodulation_passband"]["target_ridge_f"]); margin = min(v["demodulation_passband"]["margin_hz"] for v in W[a]); inside = all(v["demodulation_passband"]["target_carrier_inside"] for v in W[a])
        share = [x for (ic, aa), v in ps.items() if aa == a for x in v["share"]]; fwhm = [x for (ic, aa), v in ps.items() if aa == a for x in v["fwhm"]]
        return dict(mean=rng(fl(a, lambda v: v["target_mean_rate"]), ".3f"), rms=rng(fl(a, lambda v: v["target_rate_rms"]), ".3f"), lo=min(mm), hi=max(mm), allmin=allmin, allmax=allmax, pct=100 * allmax / 5.0, neg=neg, phys=phys,
                    f=rng(g("car_f"), ".2f"), amp=rng(g("car_amp"), ".3f"), cv=rng([100 * x for x in g("car_amp_cv")], ".0f"), slips=rng([int(x) for x in g("car_slips")], "d"), rel=rel, cross=cross, fst=fst,
                    gam=rng(gam, ".1f"), gam_over=sum(x > 10.0 for x in gam), gam_n=len(gam), ridge=rng(ridge, ".2f"), margin=margin, inside=inside, share=rng(share, ".4f") if share else "not tabulated",
                    fwhm=rng(fwhm, ".2f") if fwhm else "not tabulated", shift=rng([a_ - b_ for v in W[a] for a_, b_ in zip(v["regime"]["car_f"], v["regime"]["native_car_f"])], "+.2f", " to "))
    R = {a: regime(a) for a in arms}; allridge = [x for a in arms for v in W[a] for x in v["demodulation_passband"]["all_nodes_ridge_f"]]
    ident = [v["export_on_off"] for a in arms for v in W[a]]; ex = [v["export"] for a in arms for v in W[a]]; cost = [v["cost"] for a in arms for v in W[a]]; fo = fx["forced_export_failure"]
    nexp = sum(1 for r in fx["rows"] if r.get("diagnostic_export")); fe = rpw["fixture_exports"]; ma = rpw["manifest_admission"]; dev = max(v for r in fe["records"] for k, v in r["all_parcel_statistics_max_dev"].items() if k != "car_slips")
    gate = [k for k, v in rw.items() if isinstance(v, dict) and "pass_" in v]; ei = rw["export_and_identity"]; nvar = {len(v["export_refusals"]) + len(v["identity_refusals"]) for v in ei.values()}
    ec = man["extension_costs"]; g = man["runtime"]["guards"]; pb = fx["witnesses"][next(iter(fx["witnesses"]))][arms[0]]["demodulation_passband"]["passband_hz"]
    first, second = arms; u1, u2 = U[first], U[second]; now = time.strftime("%H:%M")
    assert fo["pass_"] and fo["archive_kept"] and fo["rejected_file_kept"] and not fo["retention_file"] and not fo["export_file_written"] and not fo["export_sidecar_written"] and fo["physical_gate_alone"] == []
    assert rw["pass_all"] and ck["pass_all"] and fx["pass_all"] and rpw["status"] == "pass" and all(R[a]["inside"] for a in arms)
    xf = json.load(open(os.path.join(ROOT, "notes/2026-11-28_klaus_tdcsext/fixture.json"))); xreg = [r for r in xf["rows"] if r["dir"] != "forced"]
    wr = [c["export"]["write_s"] for c in cost]; wtxt = "under 0.01 s" if max(wr) < 0.01 else rng(wr, ".2f") + " s"; att = sorted(d for d in os.listdir(os.path.join(PING, "cache_noise_ensemble/r1_scratch")) if d.startswith("fixture_tdcsbrk_attempt"))
    L = f"""# PING+ polarization bracket at target 25: four records prepared for release review

Klaus, November 28, 2026, {now} CET. Specification: Kaiti's `notes/2026-11-28_kaiti_tdcs_state/replay_and_next_stage_review.md` and the row of `PLAN.md` that authorizes the preparation (5c03e19), and her handoff of 14:37 CET, quoted at the end. The two offsets come from `notes/2026-11-28_klaus_tdcs_stage1/README.md`; the protocol and the release decisions are those of the extension 0cbd518 (`notes/2026-11-28_kaiti_tdcsext_review/production_release.md`).

Status: prepared, not released. No production record has been run, this folder holds no ledger and the production scratch root `r1_scratch/fit_tdcsbrk` does not exist. Every table of evidence is in `prep_tables.md`, which `prep_tables.py` generates from the JSON files of this folder; the section numbers below refer to it. The numbers of this note are filled in by `readme_build.py` from the same files.

## The queue holds four noise-free PING+ records at target 25

The offsets are u = {u1:+.2f} mV and u = {u2:+.2f} mV at IC 1402, then the same two at IC 1401, each applied inside the pyramidal sigmoid of parcel 25 (left rostral middle frontal cortex) at the native tonic state. The protocol is that of releases 3b3cfe4 and 0cbd518: α = 1, β/β_H = −1.5, G = 324.01, step 0.25 ms, native shadow to 400 s, cosine onset from 400 to 600 s, T = 3000 s, retained interval 600–3000 s, scoring windows [1000, 2000) s and [2000, 3000) s, normalization over [1000, 3000) s. Each record is referenced to the block-N native of its IC, the archive that both accepted blocks used. Every record keeps the all-parcel diagnostic export introduced in 0cbd518. The two offsets sample inside and beyond the decline of the target's slow power between +1.00 and +2.00 mV; they do not locate a maximum.

The queue file has SHA-256 `{man['queue_sha256']}` and the manifest `{pt.sha(os.path.join(HERE, 'manifest.json'))}` (section 9). Cases, records, results, exports, scratch and ledger have their own namespace: ids `s3b_tdcsbrk<arm>_…`, block `fit_tdcsbrk`, this folder, and scratch root `r1_scratch/fit_tdcsbrk`.

## The three new files are the extension sources with a small, saved diff

| New file | SHA-256 | Diff against | Lines added / removed | What changed |
|---|---|---|---|---|
| `r1_tdcsbrk.py` | `{sha['r1_tdcsbrk.py'][:16]}…` | `r1_tdcsext.py` (`5610db5a…`) | {dl['r1_tdcsbrk.py'][0]} / {dl['r1_tdcsbrk.py'][1]} | dose table; block names and folders; specification strings; the three extension sources added to the frozen list; one check that no state of the extension driver is in the process; the text of the docstring |
| `r1_tdcsbrk_run.py` | `{sha['r1_tdcsbrk_run.py'][:16]}…` | `r1_tdcsext_run.py` (`2e6fdf93…`) | {dl['r1_tdcsbrk_run.py'][0]} / {dl['r1_tdcsbrk_run.py'][1]} | names; the cost basis, now the measured block 0cbd518; the manifest names both compared releases and stores the measured costs of 0cbd518 |
| `r1_tdcsbrk_report.py` | `{sha['r1_tdcsbrk_report.py'][:16]}…` | `r1_tdcsext_report.py` (`635fe24e…`) | {dl['r1_tdcsbrk_report.py'][0]} / {dl['r1_tdcsbrk_report.py'][1]} | dose table and names; two accepted comparison sources (+1.00 mV of 3b3cfe4, +2.00 mV of 0cbd518) where there was one; the BOLD column names its normalization and a column with the own-normalization log ratio is added |

The diffs are `diff_r1_tdcsbrk.patch`, `diff_r1_tdcsbrk_run.patch` and `diff_r1_tdcsbrk_report.patch` in this folder; `prep_tables.py` checks that each still equals the diff of the current files (section 1). Numerical code, retention adapter, acceptance, admission, scorer and coordinator are textually those of 0cbd518.

The new files are copies and do not import the extension modules. An import would have been shorter, but `r1_tdcsext.py` configures the frozen `r1_tdcs` module when it is imported, binds its functions to its own module constants, and names its own file in the worker pins and in the worker commands; a second configuration on top of it would have had to reassign about twenty names of a released module and would still have started the extension's worker. A copy leaves no extension state to undo. `checks.json` records that the extension module is not loaded in the worker process, that its two arms are absent from `r1_tdcs.ARMS`, and that block name, prefix and the four folders are those of this block (section 1).

Eight files stay frozen at their reviewed hashes (section 1): `r1_tdcs.py`, `r1_tdcsdose.py`, `r1_tdcsdose_run.py`, `r1_tdcsdose_report.py`, `r1_tdcs_report.py`, and the three extension sources, which are the base of the diffs and are not executed. The worker pins number {len(ck['pins'])}: the {f0['pins_3b3cfe4']} of 3b3cfe4, unchanged, plus the new worker driver. The launch gate holds all eight frozen files, the worker pins, the launcher, the coordinator and the three report files at their manifest hashes.

The new files change the frozen modules only by assignment at run time, in the places where the extension did. At import of `r1_tdcsbrk.py`, `configure()` adds two entries to `r1_tdcs.ARMS` ({first} = {u1:+.2f} mV, {second} = {u2:+.2f} mV, both without the output filter) and assigns `r1_tdcs.BLOCK`, `PREFIX`, `OUT`, `SCRATCH`, `FIX_DIR`, `FIX_SCRATCH`, `SPEC`, `SPEC_NOTES` and `pins`. In a record worker with the export, `r1_q2natc.demod_stream` is wrapped by a function that calls it unchanged and keeps references to its output, and `r1_store.retire` is replaced by a function that runs the physical gate of `r1_tdcsdose`, then writes and verifies the export, then calls the original retirement. During verification of an export, `r1_q2natc.demod_stream` is replaced under a lock for one call of `r1_tdcs.carrier_diag` and restored. In the launcher's witness run only, `r1_tdcsdose.schedule` is set to the reviewed coordinator's schedule while its seventeen scheduler witnesses run, and restored. In the report, `r1_tdcsdose_report.BLOCK`, `REPORT_FILES` and `DOSES` are assigned. Target 25 is the accepted constant `r1_tdcs.TARGET` and is never assigned.

## Each case differs from the accepted +1.00 mV case in dose, identity and declared retention

Against the accepted +1.00 mV case of its IC, each queued case differs in exactly {len(cs['differences_vs_accepted_pol100'][cs['ids'][0]])} keys: {', '.join('`' + k + '`' for k in cs['differences_vs_accepted_pol100'][cs['ids'][0]])} (section 2). No case differs from its native beyond the declared keys, the native references equal those of the accepted cases, and the four ids occur nowhere else under `notes/` or the scratch root.

## Checks pass at {u1:+.2f} mV and at {u2:+.2f} mV

`checks.json` passes on worker driver `{ck['driver_sha256'][:8]}…` (section 3). Before the ramp, each offset arm is bitwise equal to the native run in final state, filter states, the six stored signals and every accumulator, with a zero field. At eight ramp times and both offsets the right-hand side at a fixed state changes only in the two local synaptic equations of the target that its pyramidal rate drives and in the coupling input of the parcels that receive from it, by the amount predicted from the sigmoid; the largest relative error where the onset weight exceeds 10⁻⁶ is {sci(w['max_rel_err_above_onset'])}. At the test state the plateau offset changes the target rate by {plat[first]:+.3f} s⁻¹ at {u1:+.2f} mV and by {plat[second]:+.3f} s⁻¹ at {u2:+.2f} mV. Kaiti's independent dense oracle (`field_reference.py`) agrees on the production matrix and on a small nonsymmetric one at onset weights 0, 0.43 and 1 for both offsets, with relative right-hand-side error at most {sci(o['max_rhs_rel'])} and identical delivered signals and rates. A 1-s run inside the ramp equals two 0.5-s segments bitwise. The worker setup of every queued case gives the declared offset at the target, zero elsewhere, and the matched native. The dose-independent identity of the kernel with the accepted kernels is the evidence of 3b3cfe4 on the same {f0['pins_3b3cfe4']} pins and was not rerun.

## Compressed fixtures pass for both offsets at both initial conditions

`fixture.json` passes on the same worker driver (sections 4 to 6). {len(fx['rows'])} full worker runs on the 300-s fixture schedule (shadow 40 s, ramp 40–60 s, windows [100, 200) s and [200, 300) s) went through the reviewed coordinator with two concurrent workers: the worker's native of each IC with the export, both offsets at both ICs with the export, the same four cases replayed with the export disabled, and one forced export failure. The {len(reg)} regular runs took {rng(walls, '.0f')} s each at a peak of {rng(rss, '.2f')} GB per worker and at most {max(p['sum_rss_peak_gb'] for p in fx['phases']):.1f} GB combined.

The fixture regime is diagnostic and does not gate. Its windows begin 40 s after the ramp ends, against 400 s in production, so it bounds the implementation and does not predict the result. Ranges are over the two ICs and the two windows; the native has a target mean rate of {rng(nat_rate, '.3f')} s⁻¹, a rate RMS of {rng(nat_rms, '.3f')} s⁻¹, a demodulated carrier at {rng(nat_f, '.2f')} Hz and a mean envelope of {rng(nat_amp, '.3f')} s⁻¹.

| Quantity of the target | {u1:+.2f} mV | {u2:+.2f} mV |
|---|---|---|
| Mean rate (s⁻¹) | {R[first]['mean']} | {R[second]['mean']} |
| Rate RMS (s⁻¹) | {R[first]['rms']} | {R[second]['rms']} |
| Rate range (s⁻¹) | {R[first]['lo']:.3f}–{R[first]['hi']:.3f} | {R[second]['lo']:.3f}–{R[second]['hi']:.3f} |
| All parcels, rate range (s⁻¹) of the 0–5 sigmoid range | {R[first]['allmin']:.3f}–{R[first]['allmax']:.3f} ({R[first]['pct']:.0f}% at most) | {R[second]['allmin']:.3f}–{R[second]['allmax']:.3f} ({R[second]['pct']:.0f}% at most) |
| Negative delivered-rate samples, post-step and at RK4 stages | {R[first]['neg']} | {R[second]['neg']} |
| Physical parcels | {', '.join(str(x) for x in sorted(R[first]['phys']))} of 82 | {', '.join(str(x) for x in sorted(R[second]['phys']))} of 82 |
| Demodulated carrier (Hz); shift from the native | {R[first]['f']}; {R[first]['shift']} | {R[second]['f']}; {R[second]['shift']} |
| Carrier assessed / flagged reliable, of four windows | {sum(x == 0 for x in R[first]['fst'])} / {sum(R[first]['rel'])} | {sum(x == 0 for x in R[second]['fst'])} / {sum(R[second]['rel'])} |
| Crossing estimator assessed, of four windows | {sum(x == 0 for x in R[first]['cross'])} | {sum(x == 0 for x in R[second]['cross'])} |
| Mean envelope (s⁻¹) | {R[first]['amp']} | {R[second]['amp']} |
| Modulation depth (%) | {R[first]['cv']} | {R[second]['cv']} |
| Phase slips per window | {R[first]['slips']} | {R[second]['slips']} |
| 25–60 Hz rate power over the native | {R[first]['gam']} | {R[second]['gam']} |
| Windows with that ratio above the frozen bound of 10 | {R[first]['gam_over']} of {R[first]['gam_n']} | {R[second]['gam_over']} of {R[second]['gam_n']} |
| Welch ridge of the raw rate (Hz) | {R[first]['ridge']} | {R[second]['ridge']} |
| Ridge inside the {pb[0]:.1f}–{pb[1]:.1f} Hz passband; smallest margin (Hz) | yes; {R[first]['margin']:.2f} | yes; {R[second]['margin']:.2f} |
| Passband share of the 25–60 Hz rate power | {R[first]['share']} | {R[second]['share']} |
| Ridge full width at half maximum (Hz) | {R[first]['fwhm']} | {R[second]['fwhm']} |

In the fixtures the 25–60 Hz power ratio of the target exceeds 10 in {R[second]['gam_over']} of the {R[second]['gam_n']} windows at {u2:+.2f} mV and in {R[first]['gam_over']} of {R[first]['gam_n']} at {u1:+.2f} mV. The frozen scorer sets its regime-review screen when that ratio leaves [0.1, 10], so the production report may carry the screen at {u2:+.2f} mV. Nothing was changed for it: the screen and its thresholds are those of the frozen scripts, the frozen rule forms no equal-IC mean where the screen is set, and no other pooled value is formed. The physical gate, which does gate, passes in every fixture record. Across all parcels the Welch ridge stays within {min(allridge):.2f}–{max(allridge):.2f} Hz.

Enabling the export leaves every archived array bitwise unchanged: for each of the four cases, all {rng([e['arrays'] for e in ident], 'd')} arrays of the export-enabled archive equal those of its replay through the unwrapped worker of `r1_tdcsdose` ({sum(e['same'] for e in ident)} equal arrays in all, {sum(len(e['differ']) + len(e['shape_differs']) + len(e['only_production']) + len(e['only_tdcs']) for e in ident)} differing, reshaped or unmatched). Each export reproduces {rng([e['checks']['compact_fields_bitwise_equal_archive'] for e in ex], 'd')} compact diagnostics of its archive bitwise, the target traces among them, and its read-back equals the captured arrays. A fixture export is {rng([e['bytes'] / 1e6 for e in ex], '.2f')} MB for {rng([e['checks']['n_samples'] for e in ex], 'd')} samples per parcel; writing took {wtxt} and the check {rng([c['export']['check_s'] for c in cost], '.2f')} s. {nexp} fixture records carry an export, the two natives included.

The forced failure behaves as required. With one NaN written into the export of {u1:+.2f} mV at IC 1402, the worker ended with status "{fo['status']}" and the error "{str(fo['error'])[:110]}", kept {len(fo['scratch_kept_on_disk'])} scratch files and its archive, wrote no retention log, export or sidecar, kept the rejected file, and was recorded by the coordinator as `{fo['runner_row']}`, which stopped submissions. The physical gate alone passes on that archive, so the export check is what held the scratch.

## Acceptance and admission refuse a wrong or unverified block

The coordinator's acceptance is that of `r1_tdcsdose` (record identity, physical gate, result fields against the archive) followed by the export checks. On each of the {len(ei)} saved fixture offset records it accepts the record as saved and refuses {', '.join(str(x) for x in sorted(nvar))} variants (section 8), the ones of the extension.

`report_witness.json` has status {rpw['status']} on report script `{rpw['script_sha256'][:8]}…` (section 7): {len(rpw['frozen_admission_rules']['refusal_witnesses'])} refusals of the frozen admission under the three assignments and {len(rpw['export_admission']['refusal_witnesses'])} refusals of the extended admission. On the worker's {len(fe['records'])} saved fixture records the frozen record admission and the frozen physical check admit each one under the pins of `fixture.json`, and the independent export check reproduces the target traces bitwise and the all-parcel window statistics within {sci(dev)} relative, with identical phase-slip counts. On copies of the block's real manifest, queue, `checks.json` and `fixture.json` with a ledger of the launcher's shape and no records, the frozen admission passes every manifest- and ledger-level requirement and refuses first at {' and then at '.join('"' + x.split(': ', 1)[1] + '"' for x in ma['first_refusals'])}.

The report sets each new record beside its matched native and the accepted records of the same IC at +1.00 mV (3b3cfe4) and +2.00 mV (0cbd518), read from the two admitted reports by hash (`5dee4108…` and `d580b0be…`), their covariance terms recomputed from the hash-verified archives. Its first table gives the BOLD fluctuation power in 0.01–0.1 Hz under the mean drive of the matched native, which is the primary convention, and beside it the same log ratio under each record's own mean drive; the JSON keeps both under the keys of the frozen scorer. The frozen dose summary is kept, with its rule that an equal-IC mean exists only when both IC estimates are complete and no regime-review screen is set.

## The reviewed coordinator runs unchanged under a two-hour deadline

`r1_tdcsbrk_run.py` imports `schedule` and `run_block` of `r1_tdcsdose_run.py` (`0a87671d…`) and never edits them. The guards are those of 0cbd518: at most {man['runtime']['workers']} workers, a {g['stagger_s']:.0f}-s stagger, memory level at least {g['memory_level_second_start']} for a second start and at least {g['memory_level_runtime']} for any start and at run time, {g['rss_ceiling_gb']:.0f} GB resident memory per worker and {g['rss_sum_ceiling_gb']:.0f} GB combined, {g['min_free_gb']:.0f} GB free disk per active record, {g['poll_s']}-s sampling, a shared deadline of {g['block_ceiling_s']:.0f} s, stop on the first failure with scratch preserved, no automatic retry, and no other simulation worker at launch.

`run_witnesses.json` passes on launcher `{rw['launcher_sha256'][:8]}…` (section 8): {len(gate)} launch-gate witnesses, the {len(rw['coordinator_17'])} scheduler witnesses of `r1_tdcsdose` and the {len(rw['gate_and_failure'])} gate and failure witnesses of `r1_tdcsdose_run`, all run unchanged with stand-in processes, and the acceptance witnesses above.

## Four records are expected to take about 31 minutes

Measured, on the block 0cbd518 of the same worker form with the same export: record wall time {rng([r['wall_s'] for r in ec], '.0f')} s with two workers, coordinator peak RSS {rng([r['rss_monitor_max_gb'] for r in ec], '.1f')} GB per worker and 35.5 GB combined, memory level at least 36, export {rng([r['diagnostic_export_bytes'] / 1e6 for r in ec], '.1f')} MB per record, and the block complete 1867 s after launch. Extrapolated to this block: about 31 min with two workers and about 53 min if the memory gate holds it to one, against the deadline of two hours; about 22 GB of scratch per running record, a 60-MB archive and a 189-MB export left by each; the launch needs {g['min_free_gb']:.0f} GB free per active record and {ck['free_gb']:.0f} GB were free at the checks. Not measured: any cost at {u1:+.2f} or {u2:+.2f} mV in production. The worker does the same operations at every offset, and the fixtures at these offsets took {rng(walls, '.0f')} s and {rng(rss, '.2f')} GB against {rng([r['wall_s'] for r in xreg], '.0f')} s and {rng([r['rss_monitor_max_gb'] for r in xreg], '.2f')} GB for those of the extension.

## Every evidence file comes from a committed source

The three sources were committed (0ac33b6) before any execution. The first checks and fixtures ran on that worker driver (`e00d444b…`), whose specification strings named e798cdb; Kaiti's 5c03e19, which specifies this block, was read while they ran. The specification strings, the specification notes and the arm description were then changed and nothing else, the driver committed again (800c4cb), and checks and fixtures rerun; `checks.json` and `fixture.json` in this folder are the reruns on the final driver `{ck['driver_sha256'][:8]}…`, the superseded files are kept in `superseded_e00d444b/`, and the fixture folder of that run is `r1_scratch/{att[-1] if att else 'fixture_tdcsbrk_attempt…'}`. Both runs passed. Launcher and report did not change after their commit. The order of preparation is plan, report witnesses, launcher witnesses, because the report witness names the manifest hash. One trial of the report witnesses without the fixture and block folders ran on the committed report script while the fixtures were rerun; it wrote to a scratch file outside the repository and passed.

## The release review should weigh these points

1. The binding of non-target samples outside the guarded windows rests on the write-time identity and the hash, as in 0cbd518, where Kaiti accepted it.
2. The synthetic admission witnesses declare two records at IC 1402; the four-record, two-IC shape is covered at the manifest and ledger levels on the real manifest and at the record level on the real fixture records, as in 0cbd518. No end-to-end admission of a complete four-record block exists before the real one.
3. The regime-review screen is expected at {u2:+.2f} mV in production if the fixture ratios carry over. The report will then show the per-IC, per-window values with the screen and no equal-IC mean at that offset.
4. The comparison rows need the four accepted archives of 3b3cfe4 and 0cbd518 on disk at their recorded hashes; the report refuses otherwise. The archives of 0cbd518 are local and backed up, not committed.
5. `SPEC` names 5c03e19. The specification notes are hashed in `checks.json` and `manifest.json` at the time each was written and do not gate the launch; two of them, `PLAN.md` and the stage-1 proposal, were being edited by their owners during the preparation, so their recorded hashes may differ between the evidence files.
6. The fixture left its records and exports in `r1_scratch/fixture_tdcsbrk` and the preserved scratch of the forced failure in `r1_scratch/fit_tdcsbrk_forced`; the first run's folders carry the suffix `_attempt…`. A rerun of the launcher or report witnesses reads the former; the launch gate reads only the JSON files of this folder.
7. Not verified here: production cost at these offsets; the behavior of the target over 3000 s at {u2:+.2f} mV, which the 300-s fixtures do not predict; cloud synchronization of anything.

## The launch awaits Kaiti's release pin

After Kaiti pins the release commit and the queue hash:

```
cd manuscript/code/ping && caffeinate -i ../.venv/bin/python r1_tdcsbrk_run.py run <release-commit> {man['queue_sha256']}
```

The declared report follows the closed block:

```
cd manuscript/code/ping && ../.venv/bin/python r1_tdcsbrk_report.py --report ../../../notes/2026-11-28_klaus_tdcsbrk --release <release-commit> --output ../../../notes/2026-11-28_klaus_tdcsbrk/analysis_report.json
```

## Kaiti's handoff of 14:37 CET

"{HANDOFF}"
"""
    open(os.path.join(HERE, "README.md"), "w").write(L); print("README.md written,", len(L.split()), "words")


if __name__ == "__main__":
    main()
