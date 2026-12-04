"""Writes DESIGN.md of the long-record continuation worker. Every number of the note is computed here from the constants of the
frozen sources (imported, never edited), from the schedule of Kaiti's protocol declared in DECLARED below, and from the ledgers of the
accepted 3000-s blocks. The time of writing is the first argument and comes from `date` in the same command; an optional second
argument is the time of the correction that followed Kaiti's review of the preparation, and adds the notice of that correction:

    cd manuscript/code/ping && ../.venv/bin/python ../../../notes/2026-11-28_klaus_tdcslong/design_build.py "$(date '+%Y-%m-%d %H:%M:%S %Z')"
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); sys.path.insert(0, os.path.join(ROOT, "manuscript", "code", "ping"))
import r1_core as rc, r1_stage3 as s3, r1_stage3b as s3b, r1_q2natc as qn, r1_tdcsdose as dd, r1_tdcsdose_run as dr

DECLARED = dict(shadow_end=400.0, ramp_end=600.0, t_total=11000.0, retain=10400.0, n_windows=10, window_s=1000.0, score_start=1000.0, checkpoint_s=100.0, witness_checkpoint_s=10.0,
                witness=dict(shadow_end=20.0, ramp_end=40.0, score_start=60.0, window_s=20.0, n_windows=10), draws=8, states=3, arms=3, cumulative_windows=(2, 5, 10), resamples=20000)
LEDGERS = ("notes/2026-11-27_klaus_tdcsdose/ledger.json", "notes/2026-11-28_klaus_tdcsext/ledger.json", "notes/2026-11-28_klaus_tdcsbrk/ledger.json", "notes/2026-11-28_klaus_tdcsdeep/base/ledger.json")
GB = 1e9; MB = 1e6
CORRECTION = ("Corrected {when} after Kaiti's review of the preparation (`notes/2026-11-28_kaiti_tdcslong_review/REVIEW.md`): the statement on a quarantined partial manifest, in the section on checkpoints, is narrow"
              'ed to the check that the worker performs. Nothing else of this note is changed.')          # written when the time of the correction is given as the second argument


def measured():
    rows = []
    for f in LEDGERS:
        rows += [r for r in json.load(open(os.path.join(ROOT, f)))["rows"] if r.get("kind") == "job_done" and r.get("timings_s")]
    integ = np.array([r["timings_s"]["integration"] for r in rows]); ana = np.array([sum(v for k, v in r["timings_s"].items() if k != "integration") for r in rows])
    return dict(n=len(rows), integ=integ, ana=ana, wall=np.array([r["wall_s"] for r in rows]), rss=np.array([r["rss_monitor_max_gb"] for r in rows]))


def main(now, corrected=None):
    correction = ("\n" + CORRECTION.format(when=corrected) + "\n") if corrected else ""
    D = DECLARED; N = 82; dt = s3b.DT; er = rc.steps(rc.STORE_R, dt); ez = rc.steps(rc.STORE_Z, dt); seg = s3.SEGMENT_S
    n_total = rc.steps(D["t_total"], dt); n_ret = rc.steps(D["retain"], dt); t_ret = D["t_total"] - D["retain"]
    b_r = N * (n_ret // er) * 8; b_raw = N * n_ret * 8; b_zp = N * (n_ret // ez) * 16
    ck = D["checkpoint_s"]; nck = rc.steps(ck, dt); ck_r = N * (nck // er) * 8; ck_raw = N * nck * 8; ck_zp = N * (nck // ez) * 16; ck_all = 2 * ck_r + 2 * ck_raw + ck_zp
    nw = rc.steps(D["window_s"], dt); w_fast = 2 * N * nw * 8 + N * (nw // ez) * 16; n_ckpt = int(round(D["t_total"] / ck)); n_seg = int(round(D["t_total"] / seg))
    lp = qn.design_lp(); LA, LB = lp["A"].size, lp["B"].size; KA = (n_ret - LA) // qn.D1 + 1; KB = (KA - LB) // qn.D2 + 1; b_dem = N * KB * (16 + 16 + 8 + 8)
    tailA = LA - 1 + qn.D1 - 1; tailB = LB - 1 + qn.D2 - 1; b_tail = 2 * N * tailA * 8 + 4 * N * tailB * 16
    M = measured(); r_int = M["integ"] / 3000.0; r_ana = M["ana"] / 2400.0
    t_int = (r_int.min() * D["t_total"], r_int.max() * D["t_total"]); t_ana = (r_ana.min() * D["retain"], r_ana.max() * D["retain"])
    node_series = (n_ret // er) * 8; wit = D["witness"]; wit_total = wit["score_start"] + wit["n_windows"] * wit["window_s"]
    wit_disk = N * rc.steps(wit_total - wit["ramp_end"], dt) * (8 + 8 + 16 / ez + 2 * 8 / er)
    G = dr.GUARDS
    f = lambda x, d=1: f"{x:.{d}f}"
    txt = f"""# The long-record worker continues one trajectory through committed checkpoints and observes it as one record

Klaus, {now}. Design note for Kaiti's review, written before the implementation. Specification: `notes/2026-11-28_kaiti_tdcs_state/CONTINUATION_PROTOCOL.md`, with `PLAN.md` and `execution_and_paper.md` of the same folder. Status: nothing has been run and no source has been written. Every number below is computed by `design_build.py` from the constants of the frozen sources, from the declared schedule and from the ledgers of the {M['n']} accepted 3000-s records; none is typed.
{correction}
New sources, to be added and never to replace an existing file: `manuscript/code/ping/r1_tdcslong.py` (worker), `r1_tdcslong_run.py` (launcher on the reviewed coordinator), `r1_tdcslong_report.py` (admission and report). Block name `tdcslong`, scratch root `r1_scratch/fit_tdcslong`, evidence in this folder.

## The reference record has {n_total:,} steps and {D['n_windows']} scored windows

The schedule is a case parameter with the default of the protocol: no field to {D['shadow_end']:.0f} s, cosine ramp to {D['ramp_end']:.0f} s, {D['t_total']:.0f} s in total, retained interval and observation origin at {t_ret:.0f} s, {D['n_windows']} scoring windows of {D['window_s']:.0f} s from {D['score_start']:.0f} s, normalization interval equal to their union. The worker refuses a schedule whose windows are not consecutive and equal, whose union is not the normalization interval, or whose boundaries are not checkpoint boundaries. A later scoring start (additional settling) changes only these case values. A record is primary only with all {D['n_windows']} windows complete.

At a step of {dt * 1e3:g} ms the retained interval holds {n_ret:,} raw samples, {n_ret // er:,} samples at the {rc.STORE_R * 1e3:g}-ms cadence and {n_ret // ez:,} at {rc.STORE_Z * 1e3:g} ms. Filtered rate and filtered incoming signal of all {N} parcels occupy {f(2 * b_r / GB)} GB; with the filtered direct noise of the noise-driven model {f(3 * b_r / GB)} GB. Raw rate, delivered deviation and modal projection of one {D['window_s']:.0f}-s window occupy {f(w_fast / GB, 2)} GB.

## Integration calls the accepted function in the accepted order

The trajectory is produced by `r1_tdcs.run_tdcs`, imported and unchanged, called once per {seg:.0f}-s segment with the arguments that the accepted record loop `r1_tdcs.run_record_tdcs` computes: the absolute start time as step times step size, the local window list, the {rc.steps(1.0, dt):,}-step kernel chunk, and the neural state, target cascade, rate filter, incoming filter and direct-noise filter of the previous segment. The segment partition is the accepted one, {seg:.0f} s from t = 0 with a boundary at the retention start; it is not a parameter. A record has {n_seg:,} such segments. The new code around the call is bookkeeping: it repeats the accumulation statements of the accepted loop and writes checkpoints.

What is guaranteed by reuse: the arithmetic of every step, of the observation filters and of the stored samples, because the compiled kernel and its caller are the accepted ones and receive bit-identical inputs. What is only checked: that the new loop passes the same arguments and merges the accumulators as the accepted loop does. The witness runs the accepted loop and the new one on one compressed schedule and compares final states, every stream and every accumulator bitwise.

## A checkpoint is a directory committed by one rename

A checkpoint interval is a whole number of accepted segments, {ck:.0f} s in production ({n_ckpt} checkpoints per record, {int(ck / seg)} segments each) and {D['witness_checkpoint_s']:.0f} s in the witnesses. Its content is written into `work/<k0>_<k1>.partial/`, every file is flushed to disk, the manifest is written last, and the directory is renamed to `chain/<k0>_<k1>/`. The rename is the commit of data and state together: before it nothing of the interval exists for a reader, after it everything does. No file of a committed directory is rewritten.

| File | Content |
|---|---|
| `segment.json` | format, record id, absolute steps k0 and k1, SHA-256 and size of every file of the directory, SHA-256 of the canonical case, of the worker pins, of the reference set and of the genesis file, name and manifest hash of the predecessor, stream offsets after the interval, decimation phases, onset diagnostics of its segments, shadow chain, generator state where a generator exists |
| `state.npz` | the state at step k1 (next section) |
| `r.npy`, `c.npy`, `x.npy` | filtered rate, filtered incoming signal and, in the noise-driven model, filtered direct noise at {rc.STORE_R * 1e3:g} ms; absent before the retention start |
| `raw.npy`, `y.npy`, `zp.npy` | raw rate and delivered deviation at {dt * 1e3:g} ms, modal projection at {rc.STORE_Z * 1e3:g} ms; retired once consumed |
| `demod.npz` | the 20-Hz demodulation samples completed in this interval |

One {ck:.0f}-s interval holds {f(ck_all / MB, 0)} MB: {f(ck_r / MB, 0)} MB for each 0.5-ms signal, {f(ck_raw / MB, 0)} MB for each raw trace and {f(ck_zp / MB, 0)} MB for the modal projection. `record.json`, the genesis file, is written before the first step and holds the case, the pins, the reference hashes, the checkpoint plan and the initial-state checks.

At every start, and again before the final analysis, the worker verifies the whole set and refuses to proceed unless all of the following hold. The directories of `chain/` are exactly the planned intervals from step 0 to the head, without gap, overlap or extra directory. Each manifest names the hash of its predecessor's manifest and the case, pin, reference and genesis hashes of this run. Every listed file exists with its size and SHA-256, or is recorded as retired under the rule of the section on fast traces. The state file of the head loads, has the expected arrays and shapes and is finite. A refusal writes a report beside the record and changes nothing: no file is deleted, truncated or overwritten, and the worker exits failed. There is no automatic return to an earlier checkpoint. A directory left in `work/` by an interrupted write is moved to `quarantine/` with a ledger line and is never read as a checkpoint; the interval is then integrated again from the head. Where the quarantined manifest is readable, the ledger line records its file hashes. The worker does not compare them with the recomputed interval: a recomputed interval is compared only with the hashes that retained window diagnostics name for it, which happens after a repair, and the interruption witness compares the quarantined hashes with the recomputed interval afterwards.

## The state file holds every quantity that a later step reads

| Group | Arrays |
|---|---|
| Neural | state of all parcels ({N} x 10) |
| Transmission filter | target cascade state (empty for an arm without target filter) |
| Observation filters | rate filter, incoming filter and direct-noise filter states ({N} x 2 each) |
| Clock | absolute integer step; step modulo the two storage intervals; samples committed in each stream |
| Accumulators | per window and for the normalization interval: sum, sum of squares, minimum and maximum of the delivered input, negative-delivery counts; per parcel: rate extrema, counters, delivered minima and RK4-stage minima of the onset and of the retained phase |
| Record so far | initial rates, per-segment onset diagnostics, the kernel's incoming input at the end of every retained segment, the field value at the last step |
| Shadow chain | number of links and current digest; the digest at the end of the shadow interval once reached |
| Demodulation | the last raw columns of rate and delivered deviation not yet consumed by the first filter stage (at most {tailA}), the last first-stage outputs not yet consumed by the second (at most {tailB} for each of four series and the two unit responses), the next output indices, the per-interval sums for the record means |
| In-step witnesses | bypass mismatch counts, the largest difference between the rebuilt and the kernel's incoming input, delivered minima per window |

The demodulation context is about {f(b_tail / MB)} MB. The shadow chain is a link chain, digest(k+1) = SHA-256(digest(k) | state bytes), over the neural state, the cascade and the three filter states at the initial state and at every accepted segment end up to the end of the shadow interval; a digest and a count carry it across a restart, which a streaming hash object cannot do. An arm must carry the digest of its baseline.

## Fast traces stay for one window, the 0.5-ms signals to the end

Raw rate, delivered deviation and modal projection are needed by the window diagnostics of the window they belong to and, for one sample, by the next window, whose first sample is the last step before its start. After the diagnostics of a window are committed, the fast traces of every interval that ends before the last interval of that window are retired; each retirement is logged with the file hash and is admissible at verification only against a committed diagnostics manifest that lists the file. Fast traces therefore never exceed one window and one interval, {f((w_fast + 2 * ck_raw + ck_zp) / GB, 2)} GB. The 0.5-ms signals stay until the archive is saved and verified, as scratch does in the accepted worker. Peak disk of one worker is predicted at {f((2 * b_r + w_fast + 2 * ck_raw + ck_zp + b_dem) / GB)} GB plus the archive: {f(2 * b_r / GB)} GB of 0.5-ms signals, {f((w_fast + 2 * ck_raw + ck_zp) / GB, 2)} GB of fast traces and {f(b_dem / GB, 2)} GB of demodulation samples. This is arithmetic on array sizes, not a measurement.

## Observation is two passes through the segment files

Pass 1, per parcel. The drive X = {rc.M_LOCAL:.0f} r_f + p + C_f is formed from the segment files with the accepted expression, and its samples in the normalization interval are assembled in time order into one array. The mean is `float(np.mean(...))` of that array, the expression of `r1_observe.bold`. Its summation order is numpy's pairwise order on {rc.steps(D['n_windows'] * D['window_s'], rc.STORE_R):,} consecutive samples; it depends on the samples and their number, not on checkpoint interval or restarts. The exactly rounded sum of the same samples (`math.fsum`) is stored beside it with the relative difference. The window sample sets are those of the accepted mask `r1_observe.mask` on the retained time grid, evaluated once per record and required to equal the integer ranges [lo/store - 1, hi/store - 1). The baseline means are written to `norm/<id>.json` and pinned by hash; an arm reads them from that file and from nowhere else.

Pass 2, per parcel. One new compiled function, `lin_block`, repeats the statements of `hemodynamics._lin` for one block of a longer input. It takes the four-state vector and the last input sample of the previous block, advances the state through the bridging interval from that sample to the first sample of the block with the same piecewise-linear step, and writes one output per input sample of the block, so that no boundary output is produced twice. At the first block it writes the output of the initial state, zero, at the first retained sample, as the accepted observer does. State and last sample are carried from the first retained sample to the end of the record and are never reset. Total, local and incoming component, and the noise component where present, each carry their own state and last sample, with the inputs of `r1_q2natc.component_bold_n`: X/mu - 1, ({rc.M_LOCAL:.0f} r_f + p)/mu - 1 and C_f/mu. The -1 belongs to the local component.

What is guaranteed and what is checked. The mean is the accepted expression on the same samples. The waveform comes from new code, so its equality with the accepted observer is checked, in two places. In the witnesses, block sizes from one sample upward, constant and step inputs and real drives are compared bitwise with `hemodynamics.linear_exact`. In production, the accepted functions `r1_observe.bold` and `hemodynamics.linear_exact` are also applied to the whole series of each parcel, {f(node_series / MB, 0)} MB per signal, which fits in memory one parcel at a time, and the record fails unless mean and waveform of total, local and incoming component agree bitwise with the two-pass result. The long record then carries, for every parcel, the identity of its observer with the accepted short-record observer on the same samples.

The intervention normalization of an arm is the pinned mean of the same-state, same-draw zero-field record, applied in a second two-pass run with that mean (accepted expression of `r1_q2.counterfactual`). The record's own normalization is kept as the secondary observation. The affine relation B(mu2) = a B(mu1) + (a - 1) B_step is not used to produce any stored coefficient. The band coefficients of B_step, the response to a unit constant from the observation origin, are stored per window, and each arm reports the difference between the affine reconstruction and its two-pass coefficients as a consistency check.

## Demodulation is streamed with its filter context in the checkpoint

The two FIR stages of `r1_q2natc.demod_stream` have {LA} and {LB} taps at decimations {qn.D1} and {qn.D2}; the composite half support is {lp['response']['half_support_s']:.4f} s. The streaming form calls the accepted kernel `r1_q2natc._fir_dec` with the accepted products and phases, computed from the absolute sample time, on the columns that have become complete, and keeps the unconsumed columns of each stage in the checkpoint. Output k of the record lies at the lattice position of the accepted function, anchored at the first retained sample. No segment is padded or filtered alone, and each output is produced once. A record yields {KB:,} samples per parcel and series, {f(b_dem / GB, 2)} GB for the four series of all parcels.

The accepted function removes the mean of the retained record before filtering, which a stream does not know. The stream filters the unreferenced signals and, at the end, subtracts the record mean times the response of the same two stages to the unit carrier (for the complex envelopes) and to the unit constant (for the real low-passes); both responses are streamed beside the data. This equals the accepted definition up to rounding. The witness gives two comparisons with `demod_stream` on one continuous record: bitwise, when the stream is given the accepted means as reference, and the largest relative difference of the corrected production form.

The incoming signal of the diagnostics is C = G W y. The accepted diagnostics form it with a BLAS product, whose rounding on this machine depends on the column block (measured: block-dependent). The new worker forms it in the row order of the kernel's own coupling loop, so that it does not depend on blocks or restarts and equals the kernel's incoming input bitwise at the sampled steps. Rate-based outputs can be compared bitwise with the accepted functions; incoming-based ones only to rounding.

## Window diagnostics are functions of committed files

When the interval that ends a scoring window is committed, the diagnostics of that window are computed from the committed files and committed in turn as `derived/win_<w>/`. Uninterrupted and resumed runs execute the same function on the same bytes. The accepted functions are applied to a view of the window: `r1_tdcs.target_spectra`, `r1_tdcs.ridge_stats` on the guarded window, `r1_q2natc.beat_spectra`, `r1_q2.slow_spectra`, and per parcel the crossing estimator. The crossing estimator `r1_stage3.crossing_record` builds its time axis from the start of the retained record; the window form repeats its statements with the absolute sample index and is compared bitwise with it on short records. The carrier statistics of the guarded windows are computed at the end by `r1_tdcs.carrier_diag` itself from the streamed demodulation, through the stand-in of `r1_tdcsdeep.recompute_compact`.

## The FC estimand averages the window covariances, then normalizes

For window w the covariance of a signal is C_w = scale_w Re(F_w F_w^H), with F_w the accepted Hann coefficients of the closed 0.01-0.1 Hz band at the 0.5-ms cadence (mean removed per window, `r1_stage3.band_stats`). The trajectory covariance is the arithmetic mean of the {D['n_windows']} matrices and the trajectory FC is that mean divided by the square roots of its diagonal. Trajectory power is the arithmetic mean of the {D['n_windows']} window powers. The mean of the {D['n_windows']} window FC matrices is stored as a separate secondary quantity. The archive holds, for rate, drive, BOLD under the record's own normalization and BOLD under the reference normalization: window covariances, window powers, flags, the trajectory covariance and FC, and both sets of normalization means. A parcel with nonpositive or nonfinite trajectory variance has undefined FC, stored with a status and never as zero. Cumulative estimates over the first {D['cumulative_windows'][0]}, {D['cumulative_windows'][1]} and {D['cumulative_windows'][2]} windows use the same full-record normalization and are formed by the report from the stored window covariances. The report forms the paired contrasts of the protocol, resamples whole draws ({D['resamples']:,} resamples, recorded seed, percentile intervals), shows every draw, and states the number and causes of undefined contrasts.

## Tonic state and field arm are case parameters

The case declares the tonic state under `field.tonic` as an equivalent offset in mV and the increment in s^-1; the worker computes the increment with `r1_tdcsdeep.tonic_dp` from the kernel constants and refuses another declared value. The increment is added to the target's entry of the verified native tonic vector; dynamics and observation receive that one vector. The field arm is the accepted declaration `field.u_mv` with its arm name, verified by `r1_tdcs.intervention`. The initial vector is that of `r1_stage3.initial_state` on the native chart for the declared key, whatever the tonic state, verified against the case hash by `r1_tdcs.branch_setup`; the genesis file records that the vector is finite and that the initial rates lie strictly inside the sigmoid range. For a key without accepted native record the case is derived from the accepted native case of key 1402 with the key, its state hash and the identifier replaced, and every other difference is checked against the declared variation.

## The noise-driven comparator needs the generator state and a noise component

The accepted integration function already takes the generator, the noise amplitude and the direct-noise filter state. A noisy continuation additionally needs: the complete PCG64 state in every checkpoint (the bit-generator state dictionary, integers written as decimal strings); checkpoints only at kernel-chunk ends, where every drawn normal has been consumed and nothing is prefetched, with this asserted; the stored filtered direct noise; the drive with the noise term; a fourth observer state for the noise component; and the noisy branch setup and analysis of `r1_q2noisyf`. The checkpoint format carries the generator state and the direct-noise filter and stream. The implementation order is the noise-free worker first; the noisy path is added at the integration and observer level only if it leaves the noise-free statements untouched, and is reported as not prepared for production otherwise.

## Reused unchanged, and new

| Reused unchanged (imported) | New |
|---|---|
| `r1_tdcs.run_tdcs` and its kernel, `branch_setup`, `intervention`, `tdcs_cases`, `apply_sched`, `carrier_diag`, `target_spectra`, `ridge_stats` | record loop with checkpoints (bookkeeping of the accepted loop) |
| `r1_observe.bold`, `mask`, `times`, `hemodynamics.linear_exact` | `lin_block`, the block form of the linear observer |
| `r1_stage3.band_stats`, `bold_flag`, `_merge_acc`, `delivered_stats`, `mu_eff` | segment store, chain, verification, refusal, retirement |
| `r1_q2natc._fir_dec`, `design_lp`, `beat_spectra`; `r1_q2.slow_spectra` | streaming driver of the two FIR stages and the mean correction |
| `r1_tdcsdeep.tonic_dp`, `recompute_compact` | window form of the crossing estimator; coupling in kernel order for the diagnostics |
| `r1_store.save_archive`, `load_archive`, `Ledger` | covariance average, FC and its status |
| `r1_tdcsdose_run.schedule`, `run_block` and their witnesses | launcher entries, gates, continuation launches |

Not computed for long records, each a decision below: the constant-rate control `e_const`, the unfiltered-observation counterfactual `cf_*`, the list of all crossing times (kept for the target), and the phase-locking matrix of the modal projection (optional, off).

## Witnesses run in process below 2 GB; the fixture is gated

In process, on the production network, with a compressed schedule (no field to {wit['shadow_end']:.0f} s, ramp to {wit['ramp_end']:.0f} s, {wit['n_windows']} windows of {wit['window_s']:.0f} s from {wit['score_start']:.0f} s, checkpoints every {D['witness_checkpoint_s']:.0f} s, about {f(wit_disk / GB)} GB of scratch before retirement):

1. Accepted loop against new loop: final states, streams and accumulators bitwise.
2. Uninterrupted against reloaded at every checkpoint: boundaries inside the shadow interval, at its end, inside the ramp, at the retention start, in the retained interval before scoring, at window boundaries and inside windows; neural, cascade and filter states, every stored stream, accumulators, shadow chain, demodulation samples and context, window diagnostics and the archive, bitwise.
3. Interruptions injected before a commit, between a commit and its window diagnostics, and between diagnostics and retirement: the continuation reproduces the uninterrupted record bitwise and the interrupted write is in quarantine.
4. Observer: `lin_block` against `hemodynamics.linear_exact` for a nonzero constant, a step at, before and after a block boundary, and real drives, with block sizes from one sample; against a dense matrix-exponential reference; three wrong variants (bridging interval skipped, boundary sample duplicated, state reset) must fail on the constant and on the step. Means, component closure, coefficients, covariance and FC of resumed against uninterrupted, bitwise. The affine relation against the two-pass result, and the size of the error of plain rescaling.
5. Demodulation: stream against `demod_stream` as described; window diagnostics against the accepted functions on a whole short record.
6. Accepted worker against long worker on one two-window schedule: every common archive array.
7. Refusals: a flipped byte in a state file, in a data file and in a manifest; a truncated state file; a missing interval; a duplicated interval; an interval of another case, of other sources and of other references; a missing file not recorded as retired; an unfinished directory alone. Each is refused with its reason and the tree is unchanged.
8. Noisy integration, if added: state, streams, generator state and the next draws after a reload, bitwise.
9. The coordinator witnesses of `r1_tdcsdose` and `r1_tdcsdose_run`, unchanged, on dummy processes; launch-gate refusals.

Gated by `FIXTURES_ALLOWED` and an idle machine: compressed full-worker records through the coordinator with two workers, a record terminated by signal and resumed by a second launch, and resource measurements.

## The launcher keeps the reviewed coordinator and its guards

`r1_tdcsdose_run.schedule` and `run_block` run unchanged with their reviewed defaults: at most {dr.WORKERS} workers, {G['stagger_s']:.0f}-s stagger, memory level {G['memory_level_second_start']} for a second start and {G['memory_level_runtime']} at runtime, {G['rss_ceiling_gb']:.0f} GB per worker and {G['rss_sum_ceiling_gb']:.0f} GB combined. The free-disk requirement per worker, the block deadline and the per-record time estimate are read from `gates.json` in this folder, which names the benchmark evidence it was derived from and is pinned by hash in the manifest; without that file the launcher refuses to plan or run. A baseline phase and an arm phase are separate queues, because an arm case names the hash of its baseline means. A continuation launch reuses release and queue hash, requires the earlier block closed in the ledger and every partial record verified, and opens a new block row with an attempt number.

## The benchmark is one full record, uninterrupted and resumed

Not run. Plan: the zero-field record at the native state from key 1402, which is no confirmation draw, integrated twice under the coordinator with the {G['stagger_s']:.0f}-s stagger, so that two-worker overlap is measured: once uninterrupted, once terminated by the benchmark driver at three declared times (in the ramp, inside a scoring window during integration, during the final analysis) and resumed each time. Measured: wall time per phase, peak resident memory per worker and combined from the coordinator samples, peak scratch bytes sampled every second, bytes of every product, and array-by-array equality of the two archives and of every committed stream hash. Predicted from the accepted ledgers ({M['n']} records, integration {f(r_int.min(), 3)}-{f(r_int.max(), 3)} s and analysis {f(r_ana.min(), 3)}-{f(r_ana.max(), 3)} s per simulated and per retained second): integration {f(t_int[0] / 60, 0)}-{f(t_int[1] / 60, 0)} min, diagnostics and analysis {f(t_ana[0] / 60, 0)}-{f(t_ana[1] / 60, 0)} min if they scale with the retained length, {f((t_int[0] + t_ana[0]) / 60, 0)}-{f((t_int[1] + t_ana[1]) / 60, 0)} min per record before the cost of checkpoints and of the identity checks; disk as above; resident memory bounded by one checkpoint interval of streams ({f(ck_all / GB, 2)} GB) during integration and by about a dozen whole-parcel series ({f(12 * node_series / GB, 1)} GB) in the final analysis. The memory figures are array arithmetic; the accepted 3000-s worker peaked at {f(M['rss'].min(), 1)}-{f(M['rss'].max(), 1)} GB.

## Decisions that are Kaiti's, with a recommendation

1. Checkpoint interval. Recommended: {ck:.0f} s. A restart then repeats at most {ck:.0f} simulated seconds.
2. Summation order of the normalization mean. Recommended: the accepted `np.mean` on the assembled interval as the mean of record, the exactly rounded sum stored as a cross-check. The alternative, the exactly rounded sum as the mean of record, gives up bitwise identity with the accepted observer.
3. The production identity check against the accepted observer on every parcel. Recommended: keep it; its cost is measured in the benchmark.
4. Order of phases. Recommended: baselines first, arms planned against the pinned baseline means, as in the deep block. A single queue would need the affine relation as the source of the primary coefficients.
5. Retention of the all-parcel 20-Hz demodulation, {f(b_dem / GB, 2)} GB per record and {f(D['draws'] * D['states'] * D['arms'] * b_dem / GB, 0)} GB for {D['draws'] * D['states'] * D['arms']} records. Recommended: retain for every record; decide again from the measured disk.
6. Quantities of the accepted archive not computed for long records (list above). Recommended: as listed; `e_const` needs constant series of all parcels at once and measures a filter-start transient, and `cf_*` equals the production observation to rounding for arms without target filter.
7. Incoming signal of the diagnostics in the kernel's row order. Recommended, for independence of blocks and restarts.
8. Mean handling of the demodulation. Recommended: the linear correction to the record mean; the alternative is a declared difference of the order of the stopband amplitude {lp['response']['stop_amp_max']:.1e} times the mean.
9. Shadow chain at the {seg:.0f}-s segment ends in link form. Recommended; a chain at kernel-chunk ends would need a wrapper around the frozen kernel.
10. No automatic rollback after a refusal; an explicit repair command that moves the damaged tail to quarantine and integrates it again. Recommended.
11. Continuation launches under the same release and queue hash with an attempt number. Recommended.
12. The three tonic states as equivalent offsets from the pinned isolated-node reference, their labels, the eight unused keys and the benchmark identity. Hers to freeze; the case builder takes them as arguments.
13. Whether field arms start from the baseline's checkpoint at the end of the shadow interval. Recommended: no; each record integrates from t = 0 and proves the shared shadow by its chain.
14. Scope of the noisy comparator in this preparation, as described above.

## Deviations from the protocol known at design time

1. The observer is checked against the accepted function on whole-parcel series in production, which the protocol does not ask for.
2. Demodulation means are removed after filtering by a linear correction, not before.
3. Welch overlap and crossing histories are not carried across windows: every such estimator of the accepted chain is confined to one window, so its context is the committed files of that window.
4. Four quantities of the accepted archive are not computed (decision 6).
"""
    open(os.path.join(HERE, "DESIGN.md"), "w").write(txt)
    json.dump(dict(written=now, declared=D, computed=dict(n_total=n_total, n_retained=n_ret, bytes_r=b_r, bytes_raw=b_raw, bytes_zp=b_zp, bytes_checkpoint=ck_all, bytes_window_fast=w_fast, taps=[int(LA), int(LB)], demod_samples=int(KB),
                                                           bytes_demod=b_dem, tails=[tailA, tailB], bytes_tails=b_tail, records=M["n"], integration_s_per_s=[float(r_int.min()), float(r_int.max())],
                                                           analysis_s_per_retained_s=[float(r_ana.min()), float(r_ana.max())]), ledgers=list(LEDGERS)), open(os.path.join(HERE, "design_numbers.json"), "w"), indent=1)
    print("DESIGN.md written", len(txt.split()), "words")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
