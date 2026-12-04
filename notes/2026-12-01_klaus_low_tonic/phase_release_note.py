"""Write the launch record RELEASE_<phase>_attempt<n>.md of an attempt of a phase of the lower-tonic extension from its gate record and the
ledger. Derived file: phase_release_note.py of the completed study (notes/2026-11-28_klaus_tdcslong, SHA-256 1bb8a67a...) with the declared diff
patches/phase_release_note.patch: the launcher, the gate record and the configuration are those of the extension; the gate of the extension keeps
no chains of a benchmark and reads the lid; for phase base the note states the readings of the handoff from the sweep; the scope of a phase and
the schedule are read from the configuration. It has not run on a block of the extension, since none exists.

    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_low_tonic/phase_release_note.py <base|arm> <attempt>

Every hash, time, count and measured value of the note is read from the gate record of the attempt (the newest passing
phase_gate_<phase>_attempt<n>_*.json written before the block opened) and from the block_open row of that attempt and the first
job_start row after it in <phase>/ledger.json. The sentences on authorization, scope and what follows the closure are typed below.
The note is written once the ledger holds the block_open row; it is refused when the gate record and the row do not name the same
release, queue, manifest and attempt.
"""
import glob, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); hm = lambda t: time.strftime("%H:%M:%S", time.localtime(t)); short = lambda h: f"`{h[:12]}…`"
CONFIG = os.path.join(HERE, "low_tonic_config.json")


def what(phase, cfg):
    """The scope of a phase in words, from the configuration: the tonic state, the keys and the field arms."""
    st = cfg["states"][0]; keys = [k["key"] for k in cfg["keys"]]; field = sorted((a["u_mv"] for a in cfg["arms"] if a["u_mv"] != 0.0), reverse=True)
    state = f"the tonic state {st['label']} ({st['prose']}) on every initialization key ({min(keys)} to {max(keys)})"
    return f"the zero-field record of {state}" if phase == "base" else "the " + " and ".join(f"{u:+.1f} mV" for u in field) + f" records of {state}, each referenced to its admitted baseline"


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


def build(G, name, rows, phase, attempt, cfg):
    """The lines of the note from a gate record G (file name), the rows of the ledger and the configuration cfg."""
    i = next(k for k, r in enumerate(rows) if r.get("kind") == "block_open" and r.get("attempt") == attempt); op = rows[i]; js = next((r for r in rows[i + 1:] if r.get("kind") == "job_start"), None); lt = time.localtime(op["t0"])
    assert G["mode"] == ("run" if attempt == 1 else "resume") and G["phase"] == phase == op["phase"] and op["release"] == G["release"] and op["queue_sha"] == G["queue_sha256"] and op["manifest_sha"] == G["manifest_sha256"] and op["t0"] > G["t"]
    assert G["audit"]["bound_to"] == ("authorization" if attempt > 1 else "release") and (G["authorization_commit"] is not None) == (attempt > 1) and G["audit"]["blob_in_bound_commit"] == G["audit"]["blob_on_disk"]
    rt = G["runtime"]; gd = rt["guards"]; g = G["gates"]; led = G["ledger"]; ch = G["pinned_changed_since_release"]; at = G["time"][11:19]; resume = attempt > 1
    plural = lambda k, one, many: f"{k} {one if k == 1 else many}"; sch = cfg["schedule"]; spec = cfg["specification"]; sw = G.get("sweep") or {}; sl = sw.get("ledger") or {}; sa = sw.get("admission") or {}
    extra = [e["name"] for e in G["scratch_entries"]]
    out = [f"# Phase {phase} of the lower-tonic extension, attempt {attempt}, launched under release {G['release']}", "",
           f"Klaus, {time.strftime('%B', lt)} {lt.tm_mday}, {time.strftime('%Y, %H:%M %Z', lt)}. Authorization: K's authorization of a tonic level at {cfg['states'][0]['mv_equivalent']:+.0f} mV-equivalent, as Kaiti's specification records it "
           f"(`{spec['file']}`, SHA-256 {short(spec['sha256'])}), and Kaiti's technical release of this "
           + ("continuation attempt" if resume else "phase") + f" (audit `{G['audit']['path']}`, SHA-256 {short(G['audit']['sha256'])}, {G['release_pins']['n']} release pins, pass_all {G['audit']['pass_all']}"
           + (f", resume_attempt {G['audit']['resume_attempt']}" if resume else "") + f"). The release covers the {G['queue_records']} records of this queue: {what(phase, cfg)}. It covers no record of the other phase.", "",
           f"**Release identity.** Release commit `{G['release_commit']}`, " + ("which is HEAD at launch." if G["git_head"] == G["release_commit"] else f"which is not HEAD at launch (`{G['git_head'][:7]}`); the pinned files are bound by their hashes.")
           + (f" Authorization commit of this attempt `{G['authorization_commit']}`, a later commit that has the release commit as an ancestor; the release, the queue and the manifest are those of the first launch." if resume else "")
           + f" Queue `{G['queue_sha256']}`; manifest `{G['manifest_sha256']}`; {G['worker_pins']} worker pins; sources " + ", ".join(f"`{os.path.basename(k)}` {short(v)}" for k, v in sorted(G["sources"].items()))
           + f"; gate `phase_gate.py` {short(G['gate_sha256'])} with the helpers of `bench_gate.py` of the completed study {short(G['helpers_sha256'])}.", "",
           f"**Pins and reads at {at}.** All {G['release_pins']['n']} release pins of the audit equal the files on disk, this gate and the manifest among them. The audit file in the tree of the " + ("authorization" if resume else "release") + " commit is the file on disk "
           f"(blob `{G['audit']['blob_in_bound_commit'][:12]}`). The required reads succeeded ({', '.join(k for k, v in G['reads'].items() if v['ok'])}), and no read of the launcher raised. No tracked pinned file has uncommitted "
           f"modifications; {len(G['pinned_untracked'])} pinned files are untracked archives and sidecars, bound by their hashes alone; "
           + ("the read of the difference between the release commit and HEAD failed and is recorded." if ch is None else "no pinned file differs between the release commit and HEAD in git." if not ch
              else f"{len(ch)} pinned files differ between the release commit and HEAD in git, with the audited content on disk.")
           + f" The launcher's own gate, `launch_problems` on this manifest and queue, returned no problem. The record of this check is `{name}`, written by the gate in the command that then started the launcher.", "",
           f"**Measured gates at {at}.** The checked process listing contained this process and no simulation worker of any block, and the frozen worker query agreed; all {len(G['fixture_flags'])} fixture permissions withdrawn; "
           + (f"the ledger held {plural(led['attempts_of_this_release'], 'closed attempt', 'closed attempts')} of this release without a problem of the preflight, {len(led['accepted'])} records accepted and {led['unaccepted']} left to run, every earlier block opened "
              f"under the current manifest; the audit authorizes attempt {G['audit']['resume_attempt']} on the ledger {short(led['sha256'])}; " if resume else "no ledger in the phase folder; ")
           + f"budget {G['budget']['budget_s']:.0f} s, spent {G['budget']['spent_s']:.0f} s; the production scratch root `{os.path.basename(G['production_scratch'])}` held "
           + (f"{plural(len(extra), 'folder of a record not yet accepted', 'folders of records not yet accepted or entries named in the audit')}" if extra else "no entry")
           + f"; memory level {G['memory_level']} (a second start needs {G['memory_level_required']}); free disk {G['free_gb']} GB against {G['free_gb_required']:.0f} GB for {G['workers']} workers; mains power; lid open (clamshell state {', '.join(str(x) for x in G['lid_states'])}).", "",
           *([f"**Handoff from the sweep at {at}.** Sweep block `{sw['block']}` of release {sw['release']} (commit `{str(G['sweep_release_commit'])[:12]}`): its ledger ({short(sl['sha256'])}) holds {plural(sl['blocks_opened'], 'block', 'blocks')} of that one release, "
              f"every one closed and none stopped; {sl['accepted_records']} of the {sl['queue_records']} records of its queue have a completion row and no record failed. Its admission command, run once by the gate (`{sw['admission_template']}`), ended with exit "
              f"status {sa['code']} after {sa['wall_s']:.0f} s; its output file, {sa['output']['bytes']} bytes with SHA-256 {short(sa['output']['sha256'])}, was removed, and the gate kept no value of the sweep.", ""] if phase == "base" else []),
           f"**Scope and controls.** Noise-free PING+ records of {sch['t_total']:,.0f} s, each scoring {len(sch['windows_abs'])} windows of {(sch['norm_abs'][1] - sch['norm_abs'][0]) / len(sch['windows_abs']):.0f} s, under the reviewed coordinator and its guards, unchanged: "
           f"at most {rt['workers']} workers with a {gd['stagger_s']:.0f}-s stagger; "
           f"{gd['rss_ceiling_gb']:.0f} GB per worker and {gd['rss_sum_ceiling_gb']:.0f} GB combined RSS; memory level {gd['memory_level_second_start']} for a second start and {gd['memory_level_runtime']} at run time; "
           f"{g['min_free_gb']:.0f} GB of free disk per running record; {g['est_record_s']:.0f} s as the estimate of one record; an elapsed budget of {gd['block_ceiling_s']:.0f} s for the queue, cumulative over the attempts of the release. "
           "The estimate is the scheduling limit of the accepted gates of the completed study, measured on its native-state benchmark; the budget is the ceiling that the specification declares. A stop is reported and is not resumed without Kaiti's review; "
           "a resume does not renew the budget.", "",
           f"**Launch.** From `manuscript/code/ping`: `caffeinate -i ../.venv/bin/python r1_tdcslow_run.py {G['mode']} {phase} {G['release']} {G['queue_sha256']}`, chained after the gate, output in `{phase}/logs/run_{G['release']}_attempt{attempt}.stdout`. "
           f"The ledger opened at {hm(op['t0'])} as attempt {op['attempt']} with memory level {op.get('memory_level')} and {len(op.get('already_accepted') or [])} records already accepted; "
           + (f"the first record, `{js['job']}`, started at {hm(js['t0'])}. " if js else "no record had started when this note was written. ") + (f"The deadline of the attempt is {time.strftime('%H:%M:%S on %B %d', time.localtime(op['t_end']))}. " if "t_end" in op else "")
           + f"Ledger: `{phase}/ledger.json`.", "",
           "**After the closure.** The account of system sleep inside the block (`notes/2026-12-01_klaus_night_chain/suspensions.py`), the admission of the block by `admit_block` of the launcher and by `admit_phase` of the pinned report, a closure note with the lineage "
           "and the cost of every record, a verified backup, and one report to Kaiti. "
           + ("The arms are planned only after the baselines are accepted." if phase == "base"
              else f"The report of the extension on its {cfg['trajectories']} records and the {cfg['reference']['archives']} original-tonic records of the completed study follows the admission of both phases."), ""]
    return out


def main():
    phase, attempt = sys.argv[1], int(sys.argv[2]); rows = json.load(open(os.path.join(HERE, phase, "ledger.json")))["rows"]; op = next(r for r in rows if r.get("kind") == "block_open" and r.get("attempt") == attempt)
    G, name = gate_record(HERE, phase, attempt, op["t0"]); out = build(G, name, rows, phase, attempt, json.load(open(CONFIG))); path = os.path.join(HERE, f"RELEASE_{phase}_attempt{attempt}.md")
    open(path, "w").write("\n".join(out)); print(f"wrote {os.path.basename(path)} from {name}, {sum(len(x.split()) for x in out)} words")


if __name__ == "__main__":
    main()
