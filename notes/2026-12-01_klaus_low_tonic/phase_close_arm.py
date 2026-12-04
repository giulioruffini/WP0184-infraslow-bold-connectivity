"""Closure of phase arm of the lower-tonic extension: both admissions, the evidence of every field record against its admitted
baseline, the costs, the system sleep inside the block, and a generated note. Derived file: phase_close_arm.py of the completed study
(notes/2026-11-28_klaus_tdcslong, SHA-256 213f535e...) with the declared diff patches/phase_close_arm.patch: the configuration and the block name
are those of the extension, the closure script used as a module is the derived phase_close.py of this folder, the account of system sleep is
that of notes/2026-12-01_klaus_night_chain/suspensions.py, a closed block is not closed here without such an account, and the folder of the
data is a named constant, so that the script can be exercised on a stand-in. Two fields of the account of system sleep are stated
differently, changed on December 2, 2026 before the first run on a block (the field block of release f91b3d5, which held no system sleep):
excerpt_on_disk says that the excerpt of the power log is on disk at its recorded SHA-256 (the script of the completed study took it from
the presence of Sleep lines in the excerpt, which a block without system sleep lacks), and spanning_accepted_clean is null when no record
spans a closed-lid interval (there it was false). Before that day the script had run on a stand-in only, with --partial.

    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_low_tonic/phase_close_arm.py                           # after the block has closed, its account of system sleep is written and its backup is made
    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_low_tonic/phase_close_arm.py --partial --out <folder>  # a look at the running block

phase_close.py is pinned by the release of phase arm and is used here unchanged, as a module. For a closed block its gather() runs both
admissions (admit_block of the launcher; admit_phase of the pinned report script, the arms after the baselines) and its
record_evidence() reads every record. Its note is written for a block of baselines. A field record pins no means of its own: its
normalization is the pinned means of the baseline of its state and key. This file adds what a field block needs and writes its note:
    for every field record, from its admitted view and the admitted view of its baseline: the reference that the record names is that
    baseline (same key and state, zero field; identifier, archive hash and means hash), the 82 reference means stored in the archive
    of the field record equal the baseline's own means bit for bit, the shadow chain equals the baseline's, and the number of
    assessed reference means;
    the costs by state and by arm;
    the regime diagnostics at the target by state and arm, beside those of the admitted baselines (read from base/admission.json);
    the system sleep inside the block, from the newest account arm_suspensions_*.json of notes/2026-12-01_klaus_night_chain/suspensions.py
    that was computed from the ledger as it stands, with the wall times of the records outside the closed-lid intervals.
For a closed block it writes arm/admission.json and arm_close.md beside this script and exits 0 only if the closure of phase_close.py
passes (the block closed without a stop, every record accepted, both admissions) and every field record is bound to its admitted
baseline. It refuses a closed block for which no such account of system sleep exists, and then writes nothing. Run it after the backup: the
note then carries the backup inventory and the backup holds the block as the launcher left it.

With --partial it imports no simulation module and writes only into --out: the records accepted so far are admitted one by one with
admit_record of the report script, the baselines with its admit_phase, and admit_block is not called, since it needs the launcher.
A partial look is no closure.

Every number of the note is computed here from the ledger, the results, the admitted views and the backup inventory; the sentences
are typed below. Nothing of a record is changed and no simulation is run. This closure reports no effect: the estimands are those of
the report of the extension, r1_tdcslow_report.py.
"""
import glob, hashlib, importlib.util, json, os, re, statistics, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); PING = os.path.join(ROOT, "manuscript", "code", "ping"); TARGET = 25; N = 82
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); hm = lambda t: time.strftime("%H:%M:%S", time.localtime(t)); day = lambda t: time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(t)); med = statistics.median
ARMS = ("native", "pol050", "neg050")
DATA = HERE                                                                     # the folder that holds base/, arm/, the configuration and the accounts of system sleep
BLOCK = "fit_tdcslow"; CONFIG = "low_tonic_config.json"                         # the block name under which the pinned report admits, and the configuration of the extension
SUSPENSIONS = os.path.join(ROOT, "notes", "2026-12-01_klaus_night_chain", "suspensions.py"); sys.dont_write_bytecode = True     # no cache file beside a module of another folder


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def binding(v, b):
    """A field record (admitted view v) against the admitted view b of the baseline that it names."""
    if b is None:
        return dict(reference=v.get("reference"), bound=False, problem="the reference is no admitted baseline")
    c = dict(same_cell=bool(b["key"] == v["key"] and b["state"] == v["state"] and b["u_mv"] == 0.0 and b["reference"] is None), archive=bool(v["reference_npz_sha256"] == b["npz_sha256"]),
             means_file=bool(b["normalization_sha256"] is not None and v["reference_means_sha256"] == b["normalization_sha256"]), means_bitwise=bool(np.array_equal(np.asarray(v["cn_mu"]), np.asarray(b["bold_mu"]), equal_nan=True)),
             shadow=bool(v["shadow_chain"] is not None and v["shadow_chain"] == b["shadow_chain"]))
    return dict(reference=v["reference"], **c, assessed_reference_means=N - len(v["unresolved"]["normalization_unassessed"]), bound=all(c.values()))


def gather(partial):
    sys.path.insert(0, PING); PC = module("phase_close", os.path.join(HERE, "phase_close.py")); RP = module("r1_tdcslong_report", os.path.join(PING, "r1_tdcslong_report.py")); RP.BLOCK = BLOCK
    D = os.path.join(DATA, "arm"); B = os.path.join(DATA, "base"); cfgp = os.path.join(DATA, CONFIG); cfg = json.load(open(cfgp)); cfg_sha = sha(cfgp); man = json.load(open(os.path.join(D, "manifest.json")))
    ids = [c["id"] for c in json.load(open(os.path.join(D, "queue.json")))["queue"]]; rows = json.load(open(os.path.join(D, "ledger.json")))["rows"]; done = {r["job"]: r for r in rows if r["kind"] == "job_done"}; start = {r["job"]: r for r in rows if r["kind"] == "job_start"}
    bviews = {}; views = {}; base = None; baselines = dict(refusal=None)
    try:                                                                       # the admitted baselines: the reference of every field record
        bv, base = RP.admit_phase(B, "base", cfg, cfg_sha); bviews = {v["id"]: v for v in bv}; baselines.update(records=base["records"], release=base["release"], ledger_sha256=base["ledger_sha256"])
    except ValueError as e:
        baselines["refusal"] = str(e)
    if partial:                                                                # no launcher: the block is read while it runs
        opens = [r for r in rows if r["kind"] == "block_open"]; closes = [r for r in rows if r["kind"] == "block_done"]; failed = [r for r in rows if r["kind"] == "job_failed"]; refused = {}
        A = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), block="arm", kind="production", folder=os.path.relpath(D, ROOT), partial=True, closed=len(opens) == len(closes) >= 1, release=(opens[0].get("release") if opens else None), attempts=len(opens),
                 queue_records=len(ids), accepted_in_ledger=sum(1 for i in ids if i in done), failed_rows=[dict(job=r.get("job"), exit_code=r.get("exit_code"), breach=r.get("breach"), problems=r.get("problems")) for r in failed],
                 stops=[c.get("stopped") for c in closes], manifest_sha256=sha(os.path.join(D, "manifest.json")), queue_sha256=sha(os.path.join(D, "queue.json")), ledger_sha256=sha(os.path.join(D, "ledger.json")), configuration_sha256=cfg_sha,
                 report_sha256=sha(os.path.join(PING, "r1_tdcslong_report.py")), script_sha256=sha(os.path.join(HERE, "phase_close.py")),
                 admit_block=dict(problems=None, pass_=None, note="not called: it needs the launcher, which imports the simulation modules, and the block is running"),
                 admit_phase=dict(refusal=None, pass_=None, note="not called: the block is read while it runs"))
        for i in ids:
            if i in done:
                try:
                    views[i] = RP.admit_record(D, json.load(open(os.path.join(D, "cases", i + ".json"))), done[i], windows=cfg["analysis"]["windows"], pins=man["pins"])
                except Exception as e:
                    refused[i] = f"{type(e).__name__}: {e}"
        A["admit_record_refusals"] = refused; A["records"] = [PC.record_evidence(D, i, views[i], json.load(open(os.path.join(D, "results", i + ".json"))), done[i], start.get(i, {})) for i in ids if i in views]
        A["not_admitted"] = [i for i in ids if i in done and i not in views]; op = opens[0] if opens else {}; frees = [r.get("free_gb") for r in rows if r.get("free_gb") is not None] + [r.get("free_gb_after") for r in rows if r.get("free_gb_after") is not None]
        A["cost"] = dict(opened=op.get("t0"), deadline=op.get("t_end"), budget_s=op.get("budget_s"), wall_s=[c.get("wall_s") for c in closes], wall_total_s=None, max_concurrent=None, sum_rss_peak_gb=None, memory_level_min=None, deferred_by_memory=None,
                         monitor_samples=None, monitor_max_gap_s=None, resource_stop=None, coordinator_error=None, ledger_errors=None, free_gb_min=(min(frees) if frees else None), est_record_s=(man.get("gates") or {}).get("est_record_s"),
                         guards=(man.get("runtime") or {}).get("guards"), workers=(man.get("runtime") or {}).get("workers"))
        A["backup"] = None; A["pass_all"] = False
    else:                                                                      # the closed block: both admissions by the pinned closure script
        A = PC.gather("arm", False)
        if base is not None and A["admit_phase"]["pass_"] is True:
            av, _ = RP.admit_phase(D, "arm", cfg, cfg_sha, base=base); views = {v["id"]: v for v in av}
        else:
            for i in ids:
                if i in done:
                    try:
                        views[i] = RP.admit_record(D, json.load(open(os.path.join(D, "cases", i + ".json"))), done[i], windows=cfg["analysis"]["windows"], pins=man["pins"])
                    except Exception:
                        pass
    A["baselines"] = baselines; A["closure_script_sha256"] = sha(os.path.abspath(__file__)); A["phase_close_sha256"] = sha(os.path.join(HERE, "phase_close.py"))
    for r in A["records"]:
        v = views.get(r["id"]); r["reference_binding"] = binding(v, bviews.get(v.get("reference"))) if v is not None else dict(bound=False, problem="the record has no admitted view")
    bound = [r["id"] for r in A["records"] if r["reference_binding"]["bound"]]; A["reference_binding"] = dict(records=len(A["records"]), bound=len(bound), not_bound=[r["id"] for r in A["records"] if not r["reference_binding"]["bound"]])
    A["closure_pass_all"] = bool(not partial and A["pass_all"] is True and len(bound) == len(ids) == len(A["records"]))
    ba = os.path.join(B, "admission.json"); A["baseline_regime"] = [dict(key=r["key"], state=r["state"], arm=r["arm"], windows=r["windows"], target=r["target"]) for r in json.load(open(ba))["records"]] if os.path.isfile(ba) else []
    A["suspensions"] = None if partial else suspensions(A, len(done), sha(os.path.join(D, "ledger.json")))
    return A


def suspensions(A, accepted, ledger_sha):
    """The newest account of system sleep (suspensions.py of the night-chain folder) that was computed from the ledger as it stands, with every
    accepted record in it, or None."""
    for p in sorted(glob.glob(os.path.join(DATA, "arm_suspensions_*.json")), reverse=True):
        s = json.load(open(p))
        if s.get("phase") != "arm" or s.get("release") != A["release"] or s.get("records_accepted") != accepted or s.get("ledger_sha256") != ledger_sha:
            continue
        ex = os.path.join(DATA, s["excerpt"]); AS = module("suspensions", SUSPENSIONS); entries = []; held = bool(os.path.isfile(ex) and sha(ex) == s["excerpt_sha256"])
        if held:
            for line in open(ex):
                m = AS.LINE.match(line.rstrip("\n")); d = re.search(r"(\d+) secs\s*$", m.group(4)) if m and m.group(3) == "Sleep" else None
                if d:
                    entries.append(int(d.group(1)))
        rec = [r for c in s["closed_lid_intervals"] for r in c["records"]]
        return dict(file=os.path.relpath(p, ROOT), sha256=sha(p), created=s["created"], statement=s["statement"], lines_inside_the_block=s["lines_inside_the_block"], asleep_inside_the_block_s=s["asleep_inside_the_block_s"],
                    sleep_reasons=s["sleep_reasons"], tool_sha256=s["script_sha256"], excerpt=os.path.relpath(ex, ROOT), excerpt_sha256=s["excerpt_sha256"], excerpt_on_disk=held,
                    intervals=[{k: c[k] for k in ("start", "end", "length_s", "asleep_s", "dark_wake_s", "sleep_entries")} for c in s["closed_lid_intervals"]], closed_lid_total_s=s["closed_lid_total_s"], asleep_total_s=s["asleep_total_s"],
                    interval_still_open=s["interval_still_open"], longest_sleep_entry_s=max(entries) if entries else None, on_battery_intervals=s["on_battery_intervals"], on_battery_since=s["on_battery_since"],
                    records_spanning=[r["job"] for r in rec], spanning_accepted_clean=(all(bool(r["exit_code"] == 0 and r["problems"] == [] and r["witnesses"] and r["witnesses_true"] == r["witnesses"]) for r in rec) if rec else None),
                    wall_s_not_spanning=s["wall_s_not_spanning"], wall_less_asleep_s=sorted(r["wall_less_asleep_s"] for r in rec if r["wall_less_asleep_s"] is not None))
    return None


def note(A):
    """The lines of the note of phase arm from the admission record A."""
    R_ = A["records"]; n = len(R_); q = A["queue_records"]; c = A["cost"]; ab = A["admit_block"]; ap = A["admit_phase"]; rb = A["reference_binding"]; h = lambda s: f"{s / 3600:.2f} h"; wall = c["wall_total_s"]; stopped = [s for s in A["stops"] if s is not None]
    num = lambda v: f"{v:,}".replace(",", " "); plural = lambda k, one, many: f"{k} {one if k == 1 else many}"; span = lambda v, fmt="{:.0f}": fmt.format(min(v)) if min(v) == max(v) else fmt.format(min(v)) + " to " + fmt.format(max(v))
    pair = lambda v, fmt="{:.2f}": (fmt.format(v[0]) + " to " + fmt.format(v[1])) if v else "n/a"; count = lambda key: sum(1 for r in R_ if r["reference_binding"].get(key) is True)
    states = sorted({r["state"] for r in R_}); arms = [a for a in ARMS if any(r["arm"] == a for r in R_)]; by = lambda **kw: [r for r in R_ if all(r[k] == v for k, v in kw.items())]
    if A["closed"]:
        verdict = "admitted by both admissions and bound to their baselines" if A["closure_pass_all"] else ("admitted by both admissions" if (ab["pass_"] is True and ap["pass_"] is True) else "not admitted")
        title = f"# Phase arm closed: {n} of {q} field records {verdict}" + (f" in {h(wall)}" if wall else "")
    else:
        title = f"# Phase arm is running: {A['accepted_in_ledger']} of {q} field records accepted so far"
    out = [title, "",
           f"Klaus, {A['created']}. Closure of the block of release {A['release']} in `{A['folder']}`, generated by `phase_close_arm.py` ({A['closure_script_sha256'][:12]}…) with the pinned `phase_close.py` ({A['phase_close_sha256'][:12]}…) as a module, from the "
           f"ledger, the results, the archives as the pinned report script admits them, and the backup inventory. The machine-readable record is `arm/admission.json`." + (" This is a partial look at a running block and no closure." if A["partial"] else ""), "",
           "## The block and its two admissions", "",
           f"The ledger holds {plural(A['attempts'], 'attempt', 'attempts')} of release {A['release']}; " + ("the block is closed" if A["closed"] else "the block is not closed") + (f", stopped: {stopped[0]}" if stopped else (" without a stop" if A["closed"] else ""))
           + f". {A['accepted_in_ledger']} of {q} records are accepted in the ledger and {len(A['failed_rows'])} failure rows are present. Manifest `{A['manifest_sha256'][:16]}…`, queue `{A['queue_sha256'][:16]}…`, ledger `{A['ledger_sha256'][:16]}…`, "
           f"configuration `{A['configuration_sha256'][:16]}…`.", "",
           "- `admit_block` of the launcher: " + (f"passes, {ab['records']} records bound to their artifacts by hash, {plural(ab['attempts'], 'attempt', 'attempts')}, no problem." if ab["pass_"] is True else (ab.get("note") if ab["pass_"] is None else f"does not pass: {'; '.join(str(x) for x in (ab['problems'] or [])[:4])}")),
           f"- `admit_phase` of the report script (`{A['report_sha256'][:12]}…`): " + (f"passes, {ap['records']} field records admitted as complete accepted trajectories, after the baselines." if ap["pass_"] is True else (ap.get("note") if ap["pass_"] is None else f"refuses: {ap['refusal']}")),
           "- Baselines as the report script admits them: " + (f"{A['baselines']['records']} records of release {A['baselines']['release']}, ledger `{A['baselines']['ledger_sha256'][:16]}…`." if A["baselines"]["refusal"] is None else f"refused: {A['baselines']['refusal']}"),
           f"- Records refused one by one by `admit_record`: {len(A['admit_record_refusals'])}" + ("." if not A["admit_record_refusals"] else ": " + "; ".join(f"`{k}`: {v}" for k, v in A["admit_record_refusals"].items())),
           f"- Field records bound to their admitted baseline: {rb['bound']} of {rb['records']}" + ("." if not rb["not_bound"] else "; not bound: " + ", ".join(f"`{x}`" for x in rb["not_bound"][:6]) + "."),
           f"- Verdict of this closure: pass_all {A['closure_pass_all']}.", ""]
    if n:
        walls = [r["wall_s"] for r in R_]; t = lambda key: [r["timings_s"][key] for r in R_ if r.get("timings_s") and key in r["timings_s"]]; post = [a + b for a, b in zip(t("windows"), t("analysis"))]
        S = A.get("suspensions"); susp = []
        if S and S["intervals"]:
            one_day = len({x[:10] for i in S["intervals"] for x in (i["start"], i["end"])} | {x[:10] for b in S["on_battery_intervals"] for x in (b["start"], b["end"])}) == 1; tm = (lambda x: x[11:19]) if one_day else (lambda x: x[:19].replace("T", " "))
            name = {r["id"]: f"{r['state']} {r['arm']} {r['key']}" for r in R_}; quiet = c["resource_stop"] is None and c["coordinator_error"] is None and not c["ledger_errors"]; ws = S["wall_s_not_spanning"]
            susp = [f"The machine slept with its lid closed in {plural(len(S['intervals']), 'interval', 'intervals')} while the block ran" + (f", on {S['intervals'][0]['start'][:10]}" if one_day and S["intervals"] else "") + ": "
                    + "; ".join(f"{tm(i['start'])} to {tm(i['end'])}, {i['length_s']} s of which {i['asleep_s']} s asleep" for i in S["intervals"]) + f". Together that is {S['closed_lid_total_s']} s ({h(S['closed_lid_total_s'])}), of which "
                    f"{S['asleep_total_s']} s asleep. The wall times and stage times above include it: {plural(len(S['records_spanning']), 'record spans', 'records span')} an interval ({', '.join(name.get(j, j) for j in S['records_spanning'])}), with wall "
                    f"times less the time asleep of {span(S['wall_less_asleep_s'])} s, and the {ws['n']} records outside the intervals took {ws['min']:.0f} to {ws['max']:.0f} s, median {ws['median']:.0f} s. "
                    + (f"The largest gap between samples of the coordinator's monitor is {c['monitor_max_gap_s']:.0f} s; the longest single sleep entry of the power log is {S['longest_sleep_entry_s']} s. " if S["longest_sleep_entry_s"] is not None and c["monitor_max_gap_s"] is not None else "")
                    + ("The machine ran on battery from " + "; ".join(f"{tm(b['start'])} to {tm(b['end'])}" for b in S["on_battery_intervals"]) + ("" if S["on_battery_since"] is None else f"; and from {tm(S['on_battery_since'])} to the capture") + ". " if S["on_battery_intervals"] or S["on_battery_since"] else "")
                    + "The gate of the phase requires an open lid on mains power at the launch (`phase_gate.py`, conditions `lid_open` and `mains`); these intervals depart from that condition. "
                    + ("The ledger records no resource stop, no coordinator error and no ledger error" if quiet else "The ledger records a resource stop, a coordinator error or a ledger error (see the admission record)")
                    + (", and the records that span an interval were accepted with exit code 0, no problem and every witness true, like the others." if S["spanning_accepted_clean"] else "; the records that span an interval are not all accepted without a problem (see the account)."), ""]
        if S:
            susp += [f"System sleep inside the block, from its ledger and the power log: {S['statement']} Power log `{S['excerpt']}` (`{S['excerpt_sha256'][:12]}…`), account `{S['file']}` (`{S['sha256'][:12]}…`), both written by "
                     "`notes/2026-12-01_klaus_night_chain/suspensions.py`.", ""]
        out += ["## Costs", "",
                (f"The block took {wall:.0f} s ({h(wall)}) of a budget of {c['budget_s']:.0f} s ({h(c['budget_s'])}); it opened at {day(c['opened'])}. " if wall else f"The block opened at {day(c['opened'])} with a budget of {c['budget_s']:.0f} s ({h(c['budget_s'])}). ")
                + f"Wall time of a record: {span(walls)} s, median {med(walls):.0f} s, against the scheduling estimate of {c['est_record_s']:.0f} s. By state: "
                + "; ".join(f"{st} median {med([r['wall_s'] for r in by(state=st)]):.0f} s over {plural(len(by(state=st)), 'record', 'records')}" for st in states) + ". By arm: "
                + "; ".join(f"{a} median {med([r['wall_s'] for r in by(arm=a)]):.0f} s over {plural(len(by(arm=a)), 'record', 'records')}" for a in arms) + ". "
                + (f"Integration took {span(t('integration'))} s of a record and the window and final analyses {span(post)} s. " if t("integration") and len(post) == len(t("integration")) else "")
                + f"Resident memory of a worker, largest monitor reading: {span([r['rss_monitor_max_gb'] for r in R_], '{:.1f}')} GB (ceiling {c['guards']['rss_ceiling_gb']:.0f} GB). "
                + (f"Concurrent peaks recorded by the coordinator: {c['max_concurrent']} workers, {c['sum_rss_peak_gb']:.1f} GB combined (ceiling {c['guards']['rss_sum_ceiling_gb']:.0f} GB), smallest memory level {c['memory_level_min']:.0f} "
                   f"(limit {c['guards']['memory_level_runtime']}), {c['deferred_by_memory']} starts deferred by memory, {c['monitor_samples']} monitor samples with a largest gap of {c['monitor_max_gap_s']:.2f} s. " if c["max_concurrent"] is not None else "")
                + (f"Smallest free disk in the ledger rows: {c['free_gb_min']:.0f} GB." if c["free_gb_min"] is not None else ""), "", *susp,
                "## Lineage, publication and validity of the records", "",
                "Worker attempts per record: " + ", ".join(f"{plural(k, 'attempt', 'attempts')} in {plural(v, 'record', 'records')}" for k, v in sorted({a: sum(1 for r in R_ if r["worker_attempts"] == a) for a in {r["worker_attempts"] for r in R_}}.items()))
                + f"; quarantined intervals {sum(r['quarantined'] for r in R_)}; repairs {sum(r['repairs'] for r in R_)}. Checkpoint intervals held to the end: {span([r['intervals'] for r in R_])}; scored windows: {span([r['windows'] for r in R_])}. "
                f"Witnesses of the worker: all true in {sum(r['witnesses_all'] for r in R_)} of {n} records ({span([r['witnesses'] for r in R_])} witnesses each); observer identity passed in {sum(r['observer_identity'] is True for r in R_)}. "
                f"Scratch retired in {sum(r['retired'] is True for r in R_)} records and removed in {sum(r['scratch_removed'] is True for r in R_)}; chains kept: {sum(bool(r['chain_kept']) for r in R_)}. Physical validity: "
                f"{sum(r['physical_ok_nodes'] == N for r in R_)} records with all {N} parcels valid in every window and {sum(r['negative_delivered_rate_samples'] == 0 for r in R_)} without a negative delivered rate sample; the admission requires both of every record.", "",
                "## Reference normalization, shadow and resolution", "",
                f"A field record is normalized by the pinned means of the baseline of its tonic state and key, over the complete scoring interval. Compared here through the admitted views of both: in {count('same_cell')} of {n} records the reference is the "
                f"zero-field record of the same state and key; in {count('archive')} the archive hash that the record names is that of the admitted baseline and in {count('means_file')} the means hash; in {count('means_bitwise')} the {N} reference means "
                f"stored in the archive of the field record equal the baseline's own means bit for bit; in {count('shadow')} the shadow chain, which ends at 400 s before the field ramps, equals the baseline's. Assessed reference means: "
                f"{span([r['reference_binding'].get('assessed_reference_means', 0) for r in R_])} of {N}. Parcels resolved for the primary power and FC (reference normalization assessed and no low-band flag in any window): "
                f"{span([r['resolved_parcels'] for r in R_])} of {N}; the target is resolved in {sum(r['target_resolved'] for r in R_)} of {n} records. Under the record's own normalization {span([r['resolved_own'] for r in R_])} parcels are resolved, for the "
                f"rate power {span([r['resolved_rate'] for r in R_])} and for the drive power {span([r['resolved_drive'] for r in R_])}. Records with a parcel that is not resolved: {sum(r['resolved_parcels'] < N for r in R_)}; windows flagged at the target: "
                f"{sum(r['windows_flagged_at_target'] for r in R_)}.", "",
                "## Regime diagnostics at the target, by state and arm", "",
                "These are descriptive diagnostics of the regime, reported beside the records; they exclude nothing and are no estimand. The rows of the arm native are the admitted baselines. Mean rate and mean drive are window means at the "
                "target; the carrier is the assessed fast line.", "",
                "| State | Arm | Records | Mean rate (1/s), range over records and windows | Mean drive (1/s), mean over records | Carrier (Hz), range | Rate power in 25 to 60 Hz, range | Windows with assessed crossing | Windows with a reliable carrier |",
                "|---|---|---:|---|---:|---|---|---:|---:|"]
        groups = [(st, a, ([x for x in A["baseline_regime"] if x["state"] == st] if a == "native" else [dict(windows=r["windows"], target=r["target"]) for r in by(state=st, arm=a)])) for st in sorted(set(states) | {x["state"] for x in A["baseline_regime"]}) for a in ARMS]
        for st, a, rs in groups:
            if not rs:
                continue
            mr = [x for r in rs for x in r["target"]["mean_rate"]]; cf = [x for r in rs for x in r["target"]["carrier_hz"]]; bp = [x for r in rs if r["target"]["band_25_60"] for x in r["target"]["band_25_60"]]; w = sum(r["windows"] for r in rs)
            out.append(f"| {st} | {a} | {len(rs)} | {min(mr):.4f} to {max(mr):.4f} | {np.mean([r['target']['mean_drive_mean'] for r in rs]):.3f} | {np.nanmin(cf):.2f} to {np.nanmax(cf):.2f} | " + (f"{min(bp):.3g} to {max(bp):.3g}" if bp else "n/a")
                       + f" | {sum(r['target']['crossing_assessed_windows'] for r in rs)} of {w} | {sum(r['target']['carrier_reliable_windows'] for r in rs)} of {w} |")
        tot = lambda k: sum((r["bytes"][k] or 0) for r in R_)
        out += ["", "## Retained outputs", "",
                f"Per record: archive {span([r['bytes']['archive'] / 1e6 for r in R_], '{:.1f}')} MB, all-parcel diagnostic export "
                + (f"{span([r['bytes']['export'] / 1e6 for r in R_], '{:.1f}')} MB (read back by the worker in {sum(r['export']['read_back'] is True for r in R_)} of {n})" if all(r["bytes"]["export"] for r in R_) else "absent in some records")
                + f", continuation record and sidecar; a field record has no means file of its own. Together {(tot('archive') + tot('export') + tot('continuation') + tot('sidecar')) / 1e9:.2f} GB for {plural(n, 'record', 'records')}.", "",
                "## The records", "", "| Key | State | Arm | Start | Wall (s) | RSS (GB) | Worker attempts | Resolved parcels | Target rate (1/s) | Carrier (Hz) | Bound to its baseline | Archive SHA-256 |", "|---:|---|---|---|---:|---:|---:|---:|---:|---|---|---|"]
        out += [f"| {r['key']} | {r['state']} | {r['arm']} | {hm(r['started']) if r['started'] else ''} | {r['wall_s']:.0f} | {r['rss_monitor_max_gb']:.1f} | {r['worker_attempts']} | {r['resolved_parcels']} | {r['target']['mean_rate_mean']:.4f} | "
                f"{pair(r['target']['carrier_hz'])} | {'yes' if r['reference_binding']['bound'] else 'no'} | `{r['npz_sha256'][:12]}…` |" for r in R_]
    b = A["backup"]
    out += ["", "## Backup", "", (f"Increment `{b['increment']}`: {num(b['files'])} files, {num(b['bytes'])} bytes, {num(b['verified_ok'])} verified by size and SHA-256 at source and destination and {b['verified_failed']} failed ({b['created']}; inventory "
                                  f"`{b['inventory']}`, status {b['status']}). It holds the block as the launcher left it; the admission record was written after it. It is a local copy in the Dropbox-synced backup folder; cloud "
                                  "synchronization is not claimed." if b else "No backup inventory of this block exists yet."), "",
            "## Not established here", "",
            "This closure reports no effect. The estimands of the extension are those of `r1_tdcslow_report.py` on the records of both phases and the original-tonic records of the completed study; that report follows the admission of both phases. "
            "The costs are those of this run on this machine. Records accepted "
            "in the ledger and not admitted: " + (", ".join(f"`{x}`" for x in A["not_admitted"]) if A["not_admitted"] else "none") + ".", ""]
    return out


def main():
    argv = sys.argv[1:]; partial = "--partial" in argv; outdir = argv[argv.index("--out") + 1] if "--out" in argv else None
    if partial and not outdir:
        print(__doc__); sys.exit(2)
    A = gather(partial)
    if not A["closed"] and not partial:
        print("refused: the block of phase arm is not closed; use --partial --out <folder> for a look at a running block"); sys.exit(1)
    if not partial and A["suspensions"] is None:
        print("refused: no account of system sleep was computed from the ledger of phase arm as it stands; run notes/2026-12-01_klaus_night_chain/suspensions.py both <this folder>/arm <this folder>, then close again"); sys.exit(1)
    jp = os.path.join(outdir, "arm_admission.json") if outdir else os.path.join(DATA, "arm", "admission.json"); mp = os.path.join(outdir, "arm_close.md") if outdir else os.path.join(DATA, "arm_close.md")
    json.dump(A, open(jp, "w"), indent=1, default=float); lines = note(A); open(mp, "w").write("\n".join(lines))
    print(json.dumps(dict(block="arm", closed=A["closed"], partial=A["partial"], accepted=A["accepted_in_ledger"], admitted=len(A["records"]), queue=A["queue_records"], admit_block=A["admit_block"]["pass_"], admit_phase=A["admit_phase"]["pass_"],
                          bound=A["reference_binding"]["bound"], pass_all=A["closure_pass_all"], wrote=[jp if outdir else os.path.relpath(jp, ROOT), mp if outdir else os.path.relpath(mp, ROOT)], words=sum(len(x.split()) for x in lines))))
    sys.exit(0 if (A["closure_pass_all"] or partial) else 1)


if __name__ == "__main__":
    main()
