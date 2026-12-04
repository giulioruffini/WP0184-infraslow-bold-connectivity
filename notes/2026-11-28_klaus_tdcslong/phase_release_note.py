"""Write the launch record RELEASE_<phase>_attempt<n>.md of an attempt of a confirmation phase from its gate record and the ledger.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcslong/phase_release_note.py <base|arm> <attempt>

Every hash, time, count and measured value of the note is read from the gate record of the attempt (the newest passing
phase_gate_<phase>_attempt<n>_*.json written before the block opened) and from the block_open row of that attempt and the first
job_start row after it in <phase>/ledger.json. The sentences on authorization, scope and what follows the closure are typed below.
The note is written once the ledger holds the block_open row; it is refused when the gate record and the row do not name the same
release, queue, manifest and attempt.
"""
import glob, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); hm = lambda t: time.strftime("%H:%M:%S", time.localtime(t)); short = lambda h: f"`{h[:12]}…`"
WHAT = dict(base="the zero-field record of every tonic state (T0, T1, T2) and initialization key (1405 to 1412)", arm="the +0.5 mV and -0.5 mV records of every tonic state and initialization key, each referenced to its admitted baseline")


def gate_record(folder, phase, attempt, t_open):
    """The newest passing gate record of the attempt that was written before the block opened, with its file name."""
    best = None
    for p in sorted(glob.glob(os.path.join(folder, f"phase_gate_{phase}_attempt{attempt}_*.json"))):
        G = json.load(open(p))
        if G.get("pass_all") is True and not G.get("rehearsal") and G.get("attempt") == attempt and G.get("t") < t_open and (best is None or G["t"] > best[0]["t"]):
            best = (G, os.path.basename(p))
    if best is None:
        raise SystemExit(f"no passing gate record of phase {phase}, attempt {attempt}, precedes the block_open row")
    return best


def build(G, name, rows, phase, attempt):
    """The lines of the note from a gate record G (file name) and the rows of the ledger."""
    i = next(k for k, r in enumerate(rows) if r.get("kind") == "block_open" and r.get("attempt") == attempt); op = rows[i]; js = next((r for r in rows[i + 1:] if r.get("kind") == "job_start"), None); lt = time.localtime(op["t0"])
    assert G["mode"] == ("run" if attempt == 1 else "resume") and G["phase"] == phase == op["phase"] and op["release"] == G["release"] and op["queue_sha"] == G["queue_sha256"] and op["manifest_sha"] == G["manifest_sha256"] and op["t0"] > G["t"]
    assert G["audit"]["bound_to"] == ("authorization" if attempt > 1 else "release") and (G["authorization_commit"] is not None) == (attempt > 1) and G["audit"]["blob_in_bound_commit"] == G["audit"]["blob_on_disk"]
    rt = G["runtime"]; gd = rt["guards"]; g = G["gates"]; led = G["ledger"]; ch = G["pinned_changed_since_release"]; kc = G["kept_chains"]; at = G["time"][11:19]; resume = attempt > 1
    plural = lambda k, one, many: f"{k} {one if k == 1 else many}"; chains = "; ".join(f"`{k}` " + (f"{c['files']} of {c['inventory_files']} files of its backup inventory" if c["present"] else "absent") for k, c in kc.items())
    extra = [e["name"] for e in G["scratch_entries"] if e["name"] not in kc]
    out = [f"# Phase {phase} of the confirmation, attempt {attempt}, launched under release {G['release']}", "",
           f"Klaus, {time.strftime('%B', lt)} {lt.tm_mday}, {time.strftime('%Y, %H:%M %Z', lt)}. Authorization: K's instruction of November 28 to execute the whole plan, and Kaiti's technical release of this "
           + ("continuation attempt" if resume else "phase") + f" (audit `{G['audit']['path']}`, SHA-256 {short(G['audit']['sha256'])}, {G['release_pins']['n']} release pins, pass_all {G['audit']['pass_all']}"
           + (f", resume_attempt {G['audit']['resume_attempt']}" if resume else "") + f"). The release covers the {G['queue_records']} records of this queue: {WHAT[phase]}. It covers no record of the other phase.", "",
           f"**Release identity.** Release commit `{G['release_commit']}`, " + ("which is HEAD at launch." if G["git_head"] == G["release_commit"] else f"which is not HEAD at launch (`{G['git_head'][:7]}`); the pinned files are bound by their hashes.")
           + (f" Authorization commit of this attempt `{G['authorization_commit']}`, a later commit that has the release commit as an ancestor; the release, the queue and the manifest are those of the first launch." if resume else "")
           + f" Queue `{G['queue_sha256']}`; manifest `{G['manifest_sha256']}`; {G['worker_pins']} worker pins; sources " + ", ".join(f"`{os.path.basename(k)}` {short(v)}" for k, v in sorted(G["sources"].items()))
           + f"; gate `phase_gate.py` {short(G['gate_sha256'])} with the helpers of `bench_gate.py` {short(G['helpers_sha256'])}.", "",
           f"**Pins and reads at {at}.** All {G['release_pins']['n']} release pins of the audit equal the files on disk, this gate and the manifest among them. The audit file in the tree of the " + ("authorization" if resume else "release") + " commit is the file on disk "
           f"(blob `{G['audit']['blob_in_bound_commit'][:12]}`). The required reads succeeded ({', '.join(k for k, v in G['reads'].items() if v['ok'])}), and no read of the launcher raised. No tracked pinned file has uncommitted "
           f"modifications; {len(G['pinned_untracked'])} pinned files are untracked archives and sidecars, bound by their hashes alone; "
           + ("the read of the difference between the release commit and HEAD failed and is recorded." if ch is None else "no pinned file differs between the release commit and HEAD in git." if not ch
              else f"{len(ch)} pinned files differ between the release commit and HEAD in git, with the audited content on disk.")
           + f" The launcher's own gate, `launch_problems` on this manifest and queue, returned no problem. The record of this check is `{name}`, written by the gate in the command that then started the launcher.", "",
           f"**Measured gates at {at}.** The checked process listing contained this process and no simulation worker, and the frozen worker query agreed; both fixture permissions withdrawn; "
           + (f"the ledger held {plural(led['attempts_of_this_release'], 'closed attempt', 'closed attempts')} of this release without a problem of the preflight, {len(led['accepted'])} records accepted and {led['unaccepted']} left to run, every earlier block opened "
              f"under the current manifest; the audit authorizes attempt {G['audit']['resume_attempt']} on the ledger {short(led['sha256'])}; " if resume else "no ledger in the phase folder; ")
           + f"budget {G['budget']['budget_s']:.0f} s, spent {G['budget']['spent_s']:.0f} s; the scratch root `{os.path.basename(G['production_scratch'])}` held the kept chains of the benchmark ({chains})"
           + (f" and {plural(len(extra), 'folder of a record not yet accepted', 'folders of records not yet accepted or entries named in the audit')}" if extra else " and no other entry")
           + f"; memory level {G['memory_level']} (a second start needs {G['memory_level_required']}); free disk {G['free_gb']} GB against {G['free_gb_required']:.0f} GB for {G['workers']} workers; mains power.", "",
           f"**Scope and controls.** Noise-free PING+ records of 11,000 s, each scoring ten 1000-s windows, under the reviewed coordinator and its guards, unchanged: at most {rt['workers']} workers with a {gd['stagger_s']:.0f}-s stagger; "
           f"{gd['rss_ceiling_gb']:.0f} GB per worker and {gd['rss_sum_ceiling_gb']:.0f} GB combined RSS; memory level {gd['memory_level_second_start']} for a second start and {gd['memory_level_runtime']} at run time; "
           f"{g['min_free_gb']:.0f} GB of free disk per running record; {g['est_record_s']:.0f} s as the estimate of one record; an elapsed budget of {gd['block_ceiling_s']:.0f} s for the queue, cumulative over the attempts of the release. "
           "The estimate and the budget are scheduling limits derived from the native-state benchmark measurements. A stop is reported and is not resumed without Kaiti's review; a resume does not renew the budget.", "",
           f"**Launch.** From `manuscript/code/ping`: `caffeinate -i ../.venv/bin/python r1_tdcslong_run.py {G['mode']} {phase} {G['release']} {G['queue_sha256']}`, chained after the gate, output in `{phase}/logs/run_{G['release']}_attempt{attempt}.stdout`. "
           f"The ledger opened at {hm(op['t0'])} as attempt {op['attempt']} with memory level {op.get('memory_level')} and {len(op.get('already_accepted') or [])} records already accepted; "
           + (f"the first record, `{js['job']}`, started at {hm(js['t0'])}. " if js else "no record had started when this note was written. ") + (f"The deadline of the attempt is {time.strftime('%H:%M:%S on %B %d', time.localtime(op['t_end']))}. " if "t_end" in op else "")
           + f"Ledger: `{phase}/ledger.json`.", "",
           "**After the closure.** The admission of the block by `admit_block` of the launcher and by `admit_phase` of the pinned report, a closure note with the lineage and the cost of every record, a verified backup, and one report to Kaiti. "
           + ("The arms are planned only after the baselines are accepted." if phase == "base" else "The pinned report on the 72 records follows the admission of both phases."), ""]
    return out


def main():
    phase, attempt = sys.argv[1], int(sys.argv[2]); rows = json.load(open(os.path.join(HERE, phase, "ledger.json")))["rows"]; op = next(r for r in rows if r.get("kind") == "block_open" and r.get("attempt") == attempt)
    G, name = gate_record(HERE, phase, attempt, op["t0"]); out = build(G, name, rows, phase, attempt); path = os.path.join(HERE, f"RELEASE_{phase}_attempt{attempt}.md")
    open(path, "w").write("\n".join(out)); print(f"wrote {os.path.basename(path)} from {name}, {sum(len(x.split()) for x in out)} words")


if __name__ == "__main__":
    main()
