"""Closure of a block of the lower-tonic extension of the confirmation: both admissions, the evidence of every record, the costs, and a
generated note. Derived file: phase_close.py of the completed study (notes/2026-11-28_klaus_tdcslong, SHA-256 093e43c9...) with the
declared diff patches/phase_close.patch: the launcher is r1_tdcslow_run, the pinned report admits under the block name of the extension,
and the backup inventory is that of this block. Written for the closure of phase base; it has not run, since no block of the extension
exists. The benchmark mode of the source file has no block here.

    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_low_tonic/phase_close.py base            # after the block has closed
    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_low_tonic/phase_close.py base --partial --out <folder>    # a look at a running block
    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_low_tonic/phase_close.py bench --out <folder>             # test on the benchmark block

It reads and writes nothing of a record: no archive, ledger, case, result or scratch file is changed, and no simulation is run. It imports
the launcher (for admit_block and the rebuilt cases) and the pinned report script (for admit_phase and admit_record), unchanged.

For a closed block of phase base it writes base/admission.json and base_close.md beside this script and exits 0 only if the block
closed without a stop, every record of the queue is accepted in the ledger, and both admissions pass:
    admit_block of the launcher: manifest, queue, sources, ledger lineage, submitted cases and every artifact of every record by hash;
    admit_phase of the report script: the same bindings read by the analysis, the queue against the configuration, and every record as
    one complete accepted trajectory (admit_record: witnesses, continuation record, numerical fingerprint, tonic increment, pinned
    means, physical validity).
A refusal of either admission is recorded with its message and is the verdict; nothing is repaired here. With --partial, or for the
benchmark block, nothing is written outside --out: the records already accepted are admitted one by one with admit_record and the
phase-level verdicts are reported as they stand. A second run after the backup adds the backup inventory to the note.

Every number of the note is computed here from the ledger, the results, the archives through the admitted views, and the backup
inventory. The sentences are typed below.
"""
import glob, hashlib, importlib.util, json, os, statistics, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); PING = os.path.join(ROOT, "manuscript", "code", "ping"); TARGET = 25
BACKUP = os.path.join(ROOT, "notes", "2026-10-23_klaus_backup"); sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); hm = lambda t: time.strftime("%H:%M:%S", time.localtime(t))
day = lambda t: time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(t)); rng = lambda v: [float(min(v)), float(max(v))] if len(v) else None


def record_evidence(D, cid, view, res, done, start):
    """The evidence of one admitted record: identity, lineage, cost, publication, normalization, validity, resolution, export and the
    regime diagnostics at the target, from its admitted view, its result and its ledger rows."""
    rg = view["regime"]; un = view["unresolved"]; ret_p = os.path.join(D, "records", cid + "_retention.json"); ret = json.load(open(ret_p)) if os.path.isfile(ret_p) else {}; ex = res.get("diagnostic_export") or {}; nz = res.get("normalization") or {}
    size = lambda rel: (os.path.getsize(os.path.join(D, rel)) if rel and os.path.isfile(os.path.join(D, rel)) else None); co = res.get("continuation") or {}
    return dict(id=cid, key=view["key"], state=view["state"], arm=view["arm"], u_mv=view["u_mv"], dp_per_s=view["dp_per_s"], accepted_in_attempt=done.get("attempt"), started=start.get("t0"), wall_s=done.get("wall_s"),
                rss_monitor_max_gb=done.get("rss_monitor_max_gb"), exit_code=done.get("exit_code"), breach=done.get("breach"), timings_s=res.get("timings_s"), worker_attempts=view["lineage"]["attempts"], attempt_head_steps=view["lineage"]["attempt_head_steps"],
                intervals=view["lineage"]["intervals"], quarantined=view["lineage"]["quarantined"], repairs=len(view["lineage"]["repairs"]), numeric_sha256=view["lineage"]["numeric_sha256"], npz_sha256=view["npz_sha256"],
                normalization_sha256=view["normalization_sha256"], normalization_assessed_nodes=nz.get("assessed_nodes"), continuation_sha256=co.get("sha256"), shadow_chain_sha256=view["shadow_chain"],
                export=dict(file=ex.get("file"), sha256=ex.get("sha256"), bytes=ex.get("bytes"), samples=ex.get("samples"), read_back=ex.get("read_back")),
                bytes=dict(archive=size(os.path.join("records", cid + ".npz")), sidecar=size(os.path.join("records", cid + ".json")), export=size(ex.get("file")), means=size(nz.get("file")), continuation=size(co.get("file"))),
                witnesses_all=bool(res.get("witnesses")) and all(res["witnesses"].values()), witnesses=len(res.get("witnesses") or {}), retired=(res.get("retention") or {}).get("retired"), chain_kept=(res.get("retention") or {}).get("chain_kept"),
                scratch_removed=ret.get("scratch_removed"), retention_completed=ret.get("completed"), physical_ok_nodes=res.get("physical_ok_nodes"),
                negative_delivered_rate_samples=((res.get("negative_delivered_rate_samples") or {}).get("total") if isinstance(res.get("negative_delivered_rate_samples"), dict) else res.get("negative_delivered_rate_samples")),
                delivered_min=res.get("delivered_min"), observer_identity=(res.get("observer_identity") or {}).get("pass_"), windows=view["windows"], resolved_parcels=int(np.sum(view["resolved"])), target_resolved=bool(view["resolved"][TARGET]),
                resolved_own=int(np.sum(view["resolved_own"])), resolved_rate=int(np.sum(view["resolved_rate"])), resolved_drive=int(np.sum(view["resolved_drive"])), normalization_unassessed=un["normalization_unassessed"],
                low_band_flag=un["low_band_flag"], windows_flagged_at_target=un["windows_flagged_at_target"],
                target=dict(mean_rate=rng(rg["mean_rate"]), mean_rate_mean=float(np.mean(rg["mean_rate"])), mean_drive_mean=float(np.mean(rg["mean_drive"])), carrier_hz=rng(rg["carrier_hz"]), carrier_reliable_windows=int(sum(rg["carrier_reliable"])),
                            crossing_assessed_windows=int(sum(rg["crossing_assessed"])), band_25_60=(rng(rg["band_25_60"]) if rg["band_25_60"] is not None else None)))


def gather(name, partial):
    """Admissions and evidence of a block. name: base, arm or bench (the benchmark block, as a test of this script)."""
    sys.path.insert(0, PING)
    import r1_tdcslow_run as R
    spec = importlib.util.spec_from_file_location("r1_tdcslong_report", os.path.join(PING, "r1_tdcslong_report.py")); RP = importlib.util.module_from_spec(spec); spec.loader.exec_module(RP)
    RP.BLOCK = f"fit_{R.lg.BLOCK}"                                               # the pinned report admits a phase of the block whose name it holds: here the extension
    kind = "benchmark" if name == "bench" else "production"; D = R.BENCH_DIR if name == "bench" else R.PHASE_DIR[name]; cfg = json.load(open(R.CONFIG)); cfg_sha = sha(R.CONFIG); man = json.load(open(os.path.join(D, "manifest.json")))
    queue = json.load(open(os.path.join(D, "queue.json")))["queue"]; ids = [c["id"] for c in queue]; rows = json.load(open(os.path.join(D, "ledger.json")))["rows"]; opens = [r for r in rows if r["kind"] == "block_open"]; closes = [r for r in rows if r["kind"] == "block_done"]
    closed = len(opens) == len(closes) >= 1; done = {r["job"]: r for r in rows if r["kind"] == "job_done"}; start = {r["job"]: r for r in rows if r["kind"] == "job_start"}; failed = [r for r in rows if r["kind"] == "job_failed"]
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), block=name, kind=kind, folder=os.path.relpath(D, ROOT), partial=bool(partial), closed=closed, release=(opens[0].get("release") if opens else None), attempts=len(opens), queue_records=len(ids),
               accepted_in_ledger=sum(1 for i in ids if i in done), failed_rows=[dict(job=r.get("job"), exit_code=r.get("exit_code"), breach=r.get("breach"), problems=r.get("problems")) for r in failed],
               stops=[c.get("stopped") for c in closes], manifest_sha256=sha(os.path.join(D, "manifest.json")), queue_sha256=sha(os.path.join(D, "queue.json")), ledger_sha256=sha(os.path.join(D, "ledger.json")), configuration_sha256=cfg_sha,
               sources=R.source_hashes(), report_sha256=sha(os.path.join(PING, "r1_tdcslong_report.py")), script_sha256=sha(os.path.abspath(__file__)))
    # ---- admission by the launcher
    try:
        cases_now = R.bench_cases() if name == "bench" else R.phase_cases(name, cfg); a = R.admit_block(D, kind, name, cases_now)
        out["admit_block"] = dict(problems=a.get("problems"), release=a.get("release"), attempts=a.get("attempts"), records=len(a.get("records") or {}), pins_sha256=a.get("pins_sha256"), ledger_sha256=a.get("ledger_sha256"),
                                  accepted_in_attempt={k: v.get("accepted_in_attempt") for k, v in (a.get("records") or {}).items()}, pass_=bool(a.get("problems") == [] and len(a.get("records") or {}) == len(ids)))
    except Exception as e:
        out["admit_block"] = dict(problems=[f"admit_block raised {type(e).__name__}: {e}"], pass_=False)
    # ---- admission by the report script
    views = {}
    if name != "bench" and not partial:
        try:
            base = None
            if name == "arm":
                _, base = RP.admit_phase(R.PHASE_DIR["base"], "base", cfg, cfg_sha)
            vs, facts = RP.admit_phase(D, name, cfg, cfg_sha, base=base); views = {v["id"]: v for v in vs}
            out["admit_phase"] = dict(refusal=None, release=facts["release"], attempts=facts["attempts"], records=facts["records"], pins_sha256=facts["pins_sha256"], ledger_sha256=facts["ledger_sha256"], manifest_sha256=facts["manifest_sha256"],
                                      queue_sha256=facts["queue_sha256"], report_sha256=facts["report_sha256"], accepted_in_attempt=facts["accepted_in_attempt"], pass_=bool(facts["records"] == len(ids)))
        except ValueError as e:
            out["admit_phase"] = dict(refusal=str(e), pass_=False)
    else:
        out["admit_phase"] = dict(refusal=None, pass_=None, note="not called: " + ("the benchmark block is no confirmation phase" if name == "bench" else "the block is read while it runs"))
    # ---- record by record: the accepted records that the phase admission did not return (a partial look, the benchmark, or after a refusal)
    refused = {}
    for i in ids:
        if i in views or i not in done:
            continue
        try:
            views[i] = RP.admit_record(D, json.load(open(os.path.join(D, "cases", i + ".json"))), done[i], windows=cfg["analysis"]["windows"], pins=man["pins"])
        except Exception as e:
            refused[i] = f"{type(e).__name__}: {e}"
    out["admit_record_refusals"] = refused
    out["records"] = [record_evidence(D, i, views[i], json.load(open(os.path.join(D, "results", i + ".json"))), done[i], start.get(i, {})) for i in ids if i in views]
    out["not_admitted"] = [i for i in ids if i not in views]
    # ---- the block: time, budget and resource peaks as the coordinator recorded them
    op = opens[0] if opens else {}; cl = closes[-1] if closes else {}; frees = [r.get("free_gb") for r in rows if r.get("free_gb") is not None] + [r.get("free_gb_after") for r in rows if r.get("free_gb_after") is not None]
    out["cost"] = dict(opened=op.get("t0"), deadline=op.get("t_end"), budget_s=op.get("budget_s"), wall_s=[c.get("wall_s") for c in closes], wall_total_s=(float(sum(c.get("wall_s") or 0 for c in closes)) if closes else None),
                       max_concurrent=cl.get("max_concurrent"), sum_rss_peak_gb=cl.get("sum_rss_peak_gb"), memory_level_min=cl.get("memory_level_min"), deferred_by_memory=cl.get("deferred_by_memory"), monitor_samples=cl.get("samples"),
                       monitor_max_gap_s=cl.get("max_sample_gap_s"), resource_stop=cl.get("resource_stop"), coordinator_error=cl.get("coordinator_error"), ledger_errors=cl.get("ledger_errors"), free_gb_min=(min(frees) if frees else None),
                       est_record_s=(man.get("gates") or {}).get("est_record_s"), guards=(man.get("runtime") or {}).get("guards"), workers=(man.get("runtime") or {}).get("workers"))
    inv = sorted(glob.glob(os.path.join(BACKUP, f"incremental_*_{R.lg.BLOCK}_{name}_{out['release']}_inventory.json")))
    out["backup"] = None
    if inv:
        b = json.load(open(inv[-1])); out["backup"] = dict(inventory=os.path.relpath(inv[-1], ROOT), sha256=sha(inv[-1]), created=b.get("created"), files=b.get("files"), bytes=b.get("bytes"), verified_ok=b.get("verified_ok"), verified_failed=b.get("verified_failed"),
                                                         status=b.get("status"), increment=os.path.basename(b.get("increment", "")))
    complete = bool(closed and out["accepted_in_ledger"] == len(ids) and not any(s is not None for s in out["stops"]) and len(out["records"]) == len(ids) and not refused)
    out["pass_all"] = bool(complete and out["admit_block"]["pass_"] is True and (out["admit_phase"]["pass_"] is True or name == "bench")) and not partial
    return out


def note(A):
    """The lines of the closure note from the admission record A."""
    R_ = A["records"]; n = len(R_); q = A["queue_records"]; c = A["cost"]; ab = A["admit_block"]; ap = A["admit_phase"]; states = sorted({r["state"] for r in R_}); h = lambda s: f"{s / 3600:.2f} h"; wall = c["wall_total_s"]
    by = lambda st: [r for r in R_ if r["state"] == st]; med = statistics.median; walls = [r["wall_s"] for r in R_]; f1 = lambda v: f"{v:.1f}"; pair = lambda v, fmt="{:.3f}": (fmt.format(v[0]) + " to " + fmt.format(v[1])) if v else "n/a"
    stopped = [s for s in A["stops"] if s is not None]; num = lambda v: f"{v:,}".replace(",", " "); plural = lambda k, one, many: f"{k} {one if k == 1 else many}"
    verdict = "admitted by both admissions" if (ab["pass_"] is True and ap["pass_"] is True) else ("admitted by `admit_block`, `admit_phase` not called" if (ab["pass_"] is True and ap["pass_"] is None) else "not admitted")
    title = (f"# Phase {A['block']} closed: {n} of {q} records {verdict}" + (f" in {h(wall)}" if wall else "")) if A["closed"] else f"# Phase {A['block']} is running: {A['accepted_in_ledger']} of {q} records accepted so far"
    out = [title, "",
           f"Klaus, {A['created']}. Closure of the block of release {A['release']} in `{A['folder']}`, generated by `phase_close.py` ({A['script_sha256'][:12]}…) from the ledger, the results, the archives as the pinned report script admits them, and the backup "
           f"inventory. The machine-readable record is `{A['block']}/admission.json`." + (" This is a partial look at a running block and no closure." if A["partial"] else ""), "",
           "## The block and its two admissions", "",
           f"The ledger holds {plural(A['attempts'], 'attempt', 'attempts')} of release {A['release']}; " + ("the block is closed" if A["closed"] else "the block is not closed") + (f", stopped: {stopped[0]}" if stopped else (" without a stop" if A["closed"] else ""))
           + f". {A['accepted_in_ledger']} of {q} records are accepted in the ledger and {len(A['failed_rows'])} failure rows are present. Manifest `{A['manifest_sha256'][:16]}…`, queue `{A['queue_sha256'][:16]}…`, ledger `{A['ledger_sha256'][:16]}…`, "
           f"configuration `{A['configuration_sha256'][:16]}…`.", "",
           f"- `admit_block` of the launcher: " + (f"passes, {ab['records']} records bound to their artifacts by hash, {plural(ab['attempts'], 'attempt', 'attempts')}, no problem." if ab["pass_"] else f"does not pass: {'; '.join(str(x) for x in (ab['problems'] or [])[:4])}"),
           f"- `admit_phase` of the report script (`{A['report_sha256'][:12]}…`): " + (f"passes, {ap['records']} records admitted as complete accepted trajectories." if ap["pass_"] is True else (ap.get("note") if ap["pass_"] is None else f"refuses: {ap['refusal']}")),
           f"- Records refused one by one by `admit_record`: {len(A['admit_record_refusals'])}" + ("." if not A["admit_record_refusals"] else ": " + "; ".join(f"`{k}`: {v}" for k, v in A["admit_record_refusals"].items())),
           f"- Verdict of this closure: pass_all {A['pass_all']}.", ""]
    if n:
        t = lambda key: [r["timings_s"][key] for r in R_ if r.get("timings_s") and key in r["timings_s"]]
        out += ["## Costs", "",
                (f"The block took {wall:.0f} s ({h(wall)}) of a budget of {c['budget_s']:.0f} s ({h(c['budget_s'])}); it opened at {day(c['opened'])}. " if wall else f"The block opened at {day(c['opened'])} with a budget of {c['budget_s']:.0f} s. ")
                + f"Wall time of a record: {min(walls):.0f} to {max(walls):.0f} s, median {med(walls):.0f} s, against the scheduling estimate of {c['est_record_s']:.0f} s. By state: "
                + "; ".join(f"{st} median {med([r['wall_s'] for r in by(st)]):.0f} s over {len(by(st))} records" for st in states) + ". "
                + (f"Integration took {min(t('integration')):.0f} to {max(t('integration')):.0f} s of a record and the window and final analyses {min(a + b for a, b in zip(t('windows'), t('analysis'))):.0f} to "
                   f"{max(a + b for a, b in zip(t('windows'), t('analysis'))):.0f} s. " if t("integration") and len(t("windows")) == len(t("analysis")) == len(t("integration")) else "")
                + f"Resident memory of a worker, largest monitor reading: {min(r['rss_monitor_max_gb'] for r in R_):.1f} to {max(r['rss_monitor_max_gb'] for r in R_):.1f} GB (ceiling {c['guards']['rss_ceiling_gb']:.0f} GB). "
                + (f"Concurrent peaks recorded by the coordinator: {c['max_concurrent']} workers, {c['sum_rss_peak_gb']:.1f} GB combined (ceiling {c['guards']['rss_sum_ceiling_gb']:.0f} GB), smallest memory level {c['memory_level_min']:.0f} "
                   f"(limit {c['guards']['memory_level_runtime']}), {c['deferred_by_memory']} starts deferred by memory, {c['monitor_samples']} monitor samples with a largest gap of {c['monitor_max_gap_s']:.2f} s. " if c["max_concurrent"] is not None else "")
                + (f"Smallest free disk in the ledger rows: {c['free_gb_min']:.0f} GB." if c["free_gb_min"] is not None else ""), "",
                "## Lineage, publication and validity of the records", "",
                f"Worker attempts per record: " + ", ".join(f"{plural(k, 'attempt', 'attempts')} in {plural(v, 'record', 'records')}" for k, v in sorted({a: sum(1 for r in R_ if r["worker_attempts"] == a) for a in {r["worker_attempts"] for r in R_}}.items()))
                + f"; quarantined intervals {sum(r['quarantined'] for r in R_)}; repairs {sum(r['repairs'] for r in R_)}. Every admitted record holds {R_[0]['intervals']} checkpoint intervals to its end and {R_[0]['windows']} scored windows"
                + ("" if all(r["intervals"] == R_[0]["intervals"] and r["windows"] == R_[0]["windows"] for r in R_) else " (NOT equal in every record)") + f". Witnesses of the worker: all true in {sum(r['witnesses_all'] for r in R_)} of {n} records "
                f"({R_[0]['witnesses']} witnesses each); observer identity passed in {sum(r['observer_identity'] is True for r in R_)}. Scratch retired in {sum(r['retired'] is True for r in R_)} records and removed in "
                f"{sum(r['scratch_removed'] is True for r in R_)}; chains kept: {sum(bool(r['chain_kept']) for r in R_)}. Physical validity: {sum(r['physical_ok_nodes'] == 82 for r in R_)} records with all 82 parcels valid in every window and "
                f"{sum(r['negative_delivered_rate_samples'] == 0 for r in R_)} without a negative delivered rate sample; the admission requires both of every record.", "",
                "## Normalization and resolution", "",
                f"Each baseline pins its own means over the complete scoring interval; the pinned means file equals the archive in every admitted record (a condition of `admit_record`). Parcels with an assessed reference normalization: "
                f"{min(r['normalization_assessed_nodes'] for r in R_)} to {max(r['normalization_assessed_nodes'] for r in R_)} of 82. Parcels resolved for the primary power and FC (normalization assessed and no low-band flag in any window): "
                f"{min(r['resolved_parcels'] for r in R_)} to {max(r['resolved_parcels'] for r in R_)} of 82; the target is resolved in {sum(r['target_resolved'] for r in R_)} of {n} records. Under the record's own normalization "
                f"{min(r['resolved_own'] for r in R_)} to {max(r['resolved_own'] for r in R_)} parcels are resolved, for the rate power {min(r['resolved_rate'] for r in R_)} to {max(r['resolved_rate'] for r in R_)} and for the drive power "
                f"{min(r['resolved_drive'] for r in R_)} to {max(r['resolved_drive'] for r in R_)}. Records with a parcel that is not resolved: {sum(r['resolved_parcels'] < 82 for r in R_)}.", "",
                "## Regime diagnostics at the target, by state", "",
                "These are reported beside the records and exclude nothing. Mean rate and mean drive are window means at the target; the carrier is the assessed fast line.", "",
                "| State | Records | Mean rate (1/s), range over records and windows | Mean drive (1/s), mean over records | Carrier (Hz), range | Rate power in 25 to 60 Hz, range | Windows with assessed crossing | Windows with a reliable carrier |",
                "|---|---:|---|---:|---|---|---:|---:|"]
        for st in states:
            rs = by(st); mr = [x for r in rs for x in r["target"]["mean_rate"]]; cf = [x for r in rs for x in r["target"]["carrier_hz"]]; bp = [x for r in rs if r["target"]["band_25_60"] for x in r["target"]["band_25_60"]]
            out.append(f"| {st} | {len(rs)} | {min(mr):.4f} to {max(mr):.4f} | {np.mean([r['target']['mean_drive_mean'] for r in rs]):.3f} | {np.nanmin(cf):.2f} to {np.nanmax(cf):.2f} | " + (f"{min(bp):.3g} to {max(bp):.3g}" if bp else "n/a") + " | "
                       f"{sum(r['target']['crossing_assessed_windows'] for r in rs)} of {sum(r['windows'] for r in rs)} | {sum(r['target']['carrier_reliable_windows'] for r in rs)} of {sum(r['windows'] for r in rs)} |")
        tot = lambda k: sum((r["bytes"][k] or 0) for r in R_)
        out += ["", "## Retained outputs", "",
                f"Per record: archive {min(r['bytes']['archive'] for r in R_) / 1e6:.1f} to {max(r['bytes']['archive'] for r in R_) / 1e6:.1f} MB, all-parcel diagnostic export "
                + (f"{min(r['bytes']['export'] for r in R_) / 1e6:.1f} to {max(r['bytes']['export'] for r in R_) / 1e6:.1f} MB (read back by the worker in {sum(r['export']['read_back'] is True for r in R_)} of {n})" if all(r["bytes"]["export"] for r in R_) else "absent in some records")
                + f", pinned means, continuation record and sidecar. Together {(tot('archive') + tot('export') + tot('means') + tot('continuation') + tot('sidecar')) / 1e9:.2f} GB for {n} records.", "",
                "## The records", "", "| Key | State | Start | Wall (s) | RSS (GB) | Worker attempts | Resolved parcels | Target rate (1/s) | Carrier (Hz) | Archive SHA-256 |", "|---:|---|---|---:|---:|---:|---:|---:|---|---|"]
        out += [f"| {r['key']} | {r['state']} | {hm(r['started']) if r['started'] else ''} | {r['wall_s']:.0f} | {r['rss_monitor_max_gb']:.1f} | {r['worker_attempts']} | {r['resolved_parcels']} | {r['target']['mean_rate_mean']:.4f} | {pair(r['target']['carrier_hz'], '{:.2f}')} | "
                f"`{r['npz_sha256'][:12]}…` |" for r in R_]
    b = A["backup"]
    out += ["", "## Backup", "", (f"Increment `{b['increment']}`: {num(b['files'])} files, {num(b['bytes'])} bytes, {num(b['verified_ok'])} verified by size and SHA-256 at source and destination and {b['verified_failed']} failed ({b['created']}; inventory "
                                  f"`{b['inventory']}`, status {b['status']}). It is a local copy in the Dropbox-synced backup folder; cloud synchronization is not claimed." if b else "No backup inventory of this block exists yet."), "",
            "## Not established here", "",
            "The estimands of the extension need its field records, the original-tonic archives of the completed study and the report of the extension; this closure reports no effect. The costs are those of this run on this machine. Records not admitted: "
            + (", ".join(f"`{x}`" for x in A["not_admitted"]) if A["not_admitted"] else "none") + ".", ""]
    return out


def main():
    argv = sys.argv[1:]; partial = "--partial" in argv; outdir = argv[argv.index("--out") + 1] if "--out" in argv else None; name = argv[0] if argv and argv[0] in ("base", "arm", "bench") else None
    if name is None or ((partial or name == "bench") and not outdir):
        print(__doc__); sys.exit(2)
    A = gather(name, partial)
    if not A["closed"] and not partial:
        print(f"refused: the block of phase {name} is not closed; use --partial --out <folder> for a look at a running block"); sys.exit(1)
    jp = os.path.join(outdir, f"{name}_admission.json") if outdir else os.path.join(HERE, name, "admission.json"); np_ = os.path.join(outdir, f"{name}_close.md") if outdir else os.path.join(HERE, f"{name}_close.md")
    json.dump(A, open(jp, "w"), indent=1, default=float); lines = note(A); open(np_, "w").write("\n".join(lines))
    print(json.dumps(dict(block=name, closed=A["closed"], partial=A["partial"], accepted=A["accepted_in_ledger"], admitted=len(A["records"]), queue=A["queue_records"], admit_block=A["admit_block"]["pass_"], admit_phase=A["admit_phase"]["pass_"],
                          pass_all=A["pass_all"], wrote=[os.path.relpath(jp, ROOT) if not outdir else jp, os.path.relpath(np_, ROOT) if not outdir else np_], words=sum(len(x.split()) for x in lines))))
    sys.exit(0 if (A["pass_all"] or partial or name == "bench") else 1)


if __name__ == "__main__":
    main()
