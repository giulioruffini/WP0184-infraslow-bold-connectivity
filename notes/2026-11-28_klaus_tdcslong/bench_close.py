"""Closure note of the long-record benchmark (Klaus, 29 November 2026).

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcslong/bench_close.py
writes bench_close.md next to this file from bench/ledger.json, bench/benchmark.json (written by the pinned command
`r1_tdcslong_run.py bench-report`), gates.json (written by the pinned command `r1_tdcslong_run.py gates`) and the two result files.
Nothing is simulated or recomputed here; every number of the note is read from those files.
"""
import hashlib, json, os, time

HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "bench"); DT = 0.25e-3
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
t = lambda x: time.strftime("%H:%M:%S", time.localtime(x))
num = lambda x: f"{x:,.0f}".replace(",", " ")


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "|".join("---:" if i else "---" for i in range(len(head))) + "|"] + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def main():
    bp = os.path.join(B, "benchmark.json"); lp = os.path.join(B, "ledger.json"); gp = os.path.join(HERE, "gates.json"); R = json.load(open(bp)); L = json.load(open(lp))["rows"]; G = json.load(open(gp)); A = R["admission"]
    op = next(r for r in L if r["kind"] == "block_open"); end = next(r for r in L if r["kind"] == "block_done"); done = {r["job"]: r for r in L if r["kind"] == "job_done"}; start = {r["job"]: r for r in L if r["kind"] == "job_start"}
    ids = R["ids"]; tw = R["twins"]; ch = R["chains_on_disk"]; tg = R["target_diagnostic"]; M = R["measured"]; res = {i: json.load(open(os.path.join(B, "results", i + ".json"))) for i in ids}
    assert R["pass_all"] and R["pass_trajectories"] and R["pass_resources"] and not A["problems"] and A["release"] == op["release"] and A["ledger_sha256"] == sha(lp) and G["basis"]["sha256"] == sha(bp) and len(ids) == 2
    assert end.get("stopped") is None and not [r for r in L if r["kind"] == "job_failed"] and all(done[i]["exit_code"] == 0 and not done[i]["problems"] for i in ids) and tw["first"] == ids[0] and tw["second"] == ids[1]
    def starts(i):
        ev = json.load(open(os.path.join(B, "continuation", i + ".json")))["events"]; rows = ev if isinstance(ev, list) else ev.get("rows", [])
        return [(r["head_step"], r["pid"]) for r in rows if isinstance(r, dict) and r.get("kind") == "start"]
    ex = {i: starts(i) for i in ids}; assert [len(ex[i]) for i in ids] == tw["attempts"] and [h for h, _ in ex[ids[1]]] == tw["attempt_head_steps"][1]
    pids = {i: sorted({p_ for _, p_ in ex[i]}) for i in ids}; npz = {i: os.path.getsize(os.path.join(B, "records", i + ".npz")) for i in ids}; side = {i: os.path.getsize(os.path.join(B, "records", i + ".json")) for i in ids}
    assert all(npz[i] + side[i] == M["archive_bytes"][i] for i in ids), "archive_bytes is not the NPZ plus its sidecar"
    name = {ids[0]: "uninterrupted", ids[1]: "restarted"}; heads = tw["attempt_head_steps"]; wall = [M["record_wall_s"][i] for i in ids]; sim = res[ids[0]]["n_steps"] * DT; O = []; add = O.append; t_end = op["t0"] + end["wall_s"]
    add(f"# The two full-length benchmark records are admitted and equal in all {tw['archive_arrays']} archive arrays, {tw['intervals']} checkpoint intervals and ten windows; one record of {num(sim)} s took {min(wall) / 60:.0f} to {max(wall) / 60:.0f} min")
    add(""); add(f"Klaus, November 29, 2026, generated at {time.strftime('%H:%M %Z')} by `bench_close.py` from `bench/ledger.json`, `bench/benchmark.json` (SHA-256 `{sha(bp)[:16]}…`, written by the pinned `bench-report`) and `gates.json` "
                 f"(SHA-256 `{sha(gp)[:16]}…`, written by the pinned `gates`). Release `{op['release']}` (Kaiti, `../2026-11-29_kaiti_tdcslong_review/RELEASE_REVIEW.md`), launch record `RELEASE_bench.md`. "
                 "These are validation records at the native state on an existing initialization; they are not confirmation draws and carry no scientific result.")
    add(""); add("## Admission and cost"); add("")
    add(f"The block opened at {t(op['t0'])} and closed at {t(t_end)} ({end['wall_s'] / 60:.1f} min of a budget of {op['budget_s'] / 60:.1f} min) as attempt {op['attempt']} of the release, with {end['max_concurrent']} workers at a time. "
        f"`bench-report` admits the block with no problem (queue, source-bound manifest, submitted cases, closed ledger of one release, every artifact rehashed, {len(A['pins'])} worker pins) and reports "
        f"pass_trajectories {R['pass_trajectories']}, pass_resources {R['pass_resources']}, pass_all {R['pass_all']}. No job failed and no guard stopped the block.")
    add(""); add(table(["Record", "Started", "Wall (s)", "Interpreter executions of the record", "Peak RSS (GB)", "SHA-256 of the archive NPZ", "Numerical SHA-256", "Archive NPZ plus JSON sidecar (bytes)", "All-parcel export (bytes)", "Target traces (bytes)"],
                       [[f"{name[i]}, `{i.split('_')[1]}`", t(start[i]["t0"]), f"{M['record_wall_s'][i]:.0f}", done[i]["record_attempts"], f"{M['rss_monitor_max_gb'][i]:.1f}", f"`{done[i]['npz_sha256'][:12]}…`", f"`{done[i]['numeric_sha256'][:12]}…`",
                         M["archive_bytes"][i], M["demod_bytes"][i], M["target_bytes"][i]] for i in ids]))
    add(""); add(f"The archive figure is the NPZ plus its JSON sidecar. Both NPZ files have {npz[ids[0]]} bytes and the same SHA-256; the sidecars have {side[ids[0]]} and {side[ids[1]]} bytes, "
                 f"{abs(side[ids[1]] - side[ids[0]])} bytes apart, because the identifiers and the restart histories of the two records differ.")
    add(""); add("## The restarted record equals the uninterrupted one"); add("")
    add(f"The restarted record ran as {tw['attempts'][1]} executions of the interpreter, which began at {', '.join(num(s * DT) + ' s' for s in heads[1])} of the record (the last one before the final stage): "
        f"{tw['attempts'][1] - 1} of them are re-executions of the worker under {'the same process identifier' if len(pids[ids[1]]) == 1 else str(len(pids[ids[1]])) + ' process identifiers'}, read from the start events of its "
        f"continuation record, and not separate workers of the coordinator. The uninterrupted record ran as {tw['attempts'][0]} execution. "
        + f"Between the two: {tw['intervals_equal']} of {tw['intervals']} checkpoint intervals have equal states and files, the window diagnostics are equal ({'yes' if tw['windows_equal'] else 'NO'}), "
        f"{tw['archive_arrays'] - len(tw['archive_arrays_differing'])} of {tw['archive_arrays']} archive arrays are bitwise equal, the numerical fingerprints are the same (`{tw['numeric_sha256'][0][:12]}…`), "
        f"and the chains of state hashes of the shadow interval agree ({'yes' if tw['shadow_equal'] else 'NO'}). The two kept chains, read again from disk, agree in {ch['intervals_with_equal_files']} intervals "
        f"and in the window diagnostics ({'yes' if ch['windows_equal'] else 'NO'}). The record identifiers differ, as declared ({'yes' if tw['identities_differ'] else 'NO'}).")
    add(""); add("## The streamed diagnostics equal the whole-record reference"); add("")
    add(f"The target's demodulates and slow signals of the diagnostic export, computed in step with the integration, against the same quantities computed once from the retained raw traces of the whole record. Tolerance {R['target_tolerance']:.0e} relative.")
    add(""); add(table(["Record", "Samples", "Raw samples", "Carrier of the rate", "Carrier of the input", "Slow rate", "Slow incoming input", "Slow drive", "Guarded windows compared", "Largest"],
                       [[name[i], tg[i]["samples"], tg[i]["raw_samples"], f"{tg[i]['a_max_rel']:.1e}", f"{tg[i]['c_max_rel']:.1e}", f"{tg[i]['s_max_rel']:.1e}", f"{tg[i]['sC_max_rel']:.1e}", f"{tg[i]['drive_max_rel']:.1e}",
                         f"{tg[i]['windows_compared']} of {tg[i]['windows_declared']}", f"{tg[i]['largest']:.1e}"] for i in ids]))
    oi = {i: res[i]["observer_identity"] for i in ids}
    add(""); add(f"The block observer was checked against the accepted whole-record observer in both records: {', '.join(str(oi[i]['total']) + ' of ' + str(oi[i]['nodes']) for i in ids)} parcels bitwise for the total drive, "
                 f"with the local and incoming components and the means equal as well ({'yes' if all(oi[i]['local'] == oi[i]['incoming'] == oi[i]['mean_equal'] == oi[i]['nodes'] and oi[i]['checked'] for i in ids) else 'NO'}); "
                 f"the check took {max(oi[i]['accepted_s'] for i in ids):.0f} s per record. The row-ordered incoming signal differs from the matrix product by at most {max(M['incoming_blas_max_abs_diff'].values()):.1e} s⁻¹.")
    add(""); add("## Where the time goes"); add("")
    tm = M["timings_s"][ids[0]]; tot = sum(tm.values())
    add(f"Stages of the uninterrupted record, as its last process reports them (the restarted record reports only the stages of its last process): "
        + "; ".join(f"{k.replace('_', ' ')} {v:.0f} s" for k, v in tm.items()) + f". Their sum is {tot:.0f} s of the {M['record_wall_s'][ids[0]]:.0f} s measured by the coordinator. "
        f"Integration with in-step demodulation costs {tm['integration'] / sim:.3f} s per simulated second with two workers.")
    add(""); add("## Resources"); add("")
    add(table(["Quantity", "Measured", "Limit of this block"], [
        ["Wall time of one record (s)", f"{min(wall):.0f} to {max(wall):.0f}", f"provisional estimate {op['runtime'].get('est_record_s', json.load(open(os.path.join(B, 'manifest.json')))['gates']['est_record_s']):.0f}"],
        ["Wall time of the block (s)", f"{end['wall_s']:.0f}", f"{op['budget_s']:.0f}"],
        ["Peak RSS of a worker (GB)", f"{max(M['rss_monitor_max_gb'].values()):.1f}", "45"], ["Peak combined RSS (GB)", f"{M['sum_rss_peak_gb']:.1f}", "70"],
        ["Lowest memory level", f"{M['memory_level_min']:.0f}", "15 (runtime floor)"],
        ["Peak scratch of one worker (GB)", f"{M['peak_scratch_gb_per_worker']:.1f}", f"{op['free_gb_required_per_record']:.1f} free per running record"],
        ["Peak scratch of both (GB)", f"{M['peak_scratch_gb_combined']:.1f}", "—"], ["Lowest free disk (GB)", f"{M['free_gb_min']:.0f}", "—"],
        ["Coordinator monitor: samples; largest gap (s)", f"{M['monitor_samples']}; {M['monitor_max_gap_s']:.2f}", f"gap at most {R['coverage']['max_gap_s']:.0f}"],
        ["Scratch sampler: samples; largest gap (s)", f"{M['disk_samples']}; {M['disk_max_gap_s']:.2f}", f"gap at most {R['coverage']['max_gap_s']:.0f}"]]))
    add(""); add(f"The resource evidence has no problem ({len(R['resources']['problems'])} listed) and comes from {len(R['resources']['scratch_sampler_attempts'].get('attempts', R['resources']['scratch_sampler_attempts']) if isinstance(R['resources']['scratch_sampler_attempts'], dict) else R['resources']['scratch_sampler_attempts'])} sampler attempt.")
    add(""); add("## Proposed limits for the confirmation"); add("")
    pb = G["phase_budget_s"]; pr = G.get("phase_records", {})
    add(f"`gates.json` is derived from the admitted benchmark by the pinned command and grants no authority to simulate. {G['rule'][0].upper() + G['rule'][1:]}.")
    add(""); add(table(["Quantity", "Value"], [["Estimate of one record (s)", f"{G['est_record_s']:.0f}"], ["Free disk per running record (GB)", f"{G['min_free_gb']:.1f}"]]
                       + [[f"Elapsed budget of phase `{k}`" + (f", {pr[k]} records" if k in pr else "") + " (s; h)", f"{v:.0f}; {v / 3600:.1f}"] for k, v in sorted(pb.items())]))
    add(""); add("## Kept on disk"); add("")
    add("Both checkpoint chains stay in the scratch folder until an explicit decision: " + "; ".join(f"`{k['folder'].split('r1_scratch/')[-1]}` {k['bytes'] / 1e9:.1f} GB" for k in R["chains_kept"]["records"])
        + ". The outputs of the block are in `bench/` (records, sidecars, continuation records, pinned normalization, all-parcel exports, target traces, results, cases, ledger, disk samples, report).")
    add(""); add("## Not shown"); add("")
    add("No confirmation record and no field: both records are the native state. No resume by the coordinator, which this release excluded; the restarts are the worker's own. No interruption by power loss. "
        "Cost with other loads on the machine, and the cost of a record with a field, are not measured here.")
    add(""); open(os.path.join(HERE, "bench_close.md"), "w").write("\n".join(O)); print("\n".join(O)[:5000])


if __name__ == "__main__":
    main()
