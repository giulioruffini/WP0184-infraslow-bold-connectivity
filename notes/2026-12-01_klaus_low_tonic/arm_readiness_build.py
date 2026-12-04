"""Write READINESS_arm.md, the readiness report of phase arm of the lower-tonic extension for Kaiti's release decision. Derived file:
arm_readiness_build.py of the completed study (notes/2026-11-28_klaus_tdcslong, SHA-256 63643608...) with the declared diff
patches/arm_readiness_build.patch: the launcher and the gate record are those of the extension, whose gate keeps no chains of a benchmark and
reads the lid; the budget is the declared ceiling; the note carries the account of system sleep of phase base, which the closure of that phase
does not read, and is refused without it. It has not run, since no baseline of the extension exists.

    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_low_tonic/arm_readiness_build.py

Every hash, count, time and measured value of the report is read here from the files that the report names, from git, or from the
system clock; the sentences are typed below. The script imports no simulation module and writes only the report. It refuses to write
when the plan check or the gate rehearsal is not of the files as they stand.
"""
import glob, hashlib, json, os, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); D = os.path.relpath(HERE, ROOT)
sha = lambda p: hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest(); J = lambda p: json.load(open(os.path.join(ROOT, p)))
git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def main():
    pc = J(f"{D}/arm_plan_check.json"); rh = J(f"{D}/phase_gate_arm_run_rehearsal.json"); adm = J(f"{D}/base/admission.json"); man = J(f"{D}/arm/manifest.json"); mb = J(f"{D}/base/manifest.json"); q = J(f"{D}/arm/queue.json")["queue"]
    qs = sha(f"{D}/arm/queue.json"); ms = sha(f"{D}/arm/manifest.json"); ls = sha(f"{D}/base/ledger.json"); bs = sha(f"{D}/base/manifest.json"); gs = sha(f"{D}/phase_gate.py"); short = lambda h: f"`{h[:16]}…`"; n = lambda v: f"{v:,}".replace(",", " ")
    # the plan check and the rehearsal are of the files as they stand
    assert pc["pass_all"] is True and pc["script_sha256"] == sha(f"{D}/arm_plan_check.py") and pc["arm_queue_sha256"] == qs and pc["arm_manifest_sha256"] == ms and pc["base_ledger_sha256"] == ls and pc["base_manifest_sha256"] == bs
    assert pc["base_admission_sha256"] == sha(f"{D}/base/admission.json") and adm["pass_all"] is True and adm["ledger_sha256"] == ls
    c = rh["conditions"]; failing = sorted(k for k, v in c.items() if v is not True); bl = rh["baselines"]
    assert rh["rehearsal"] is True and rh["mode"] == "run" and rh["phase"] == "arm" and rh["gate_sha256"] == gs and rh["queue_sha256"] == qs == man["queue_sha256"] and rh["manifest_sha256"] == ms and rh["launch_problems"] == [] and rh["launcher_read_errors"] == []
    assert failing == ["audit_usable", "baseline_block_pinned", "manifest_pinned"] and bl["problems"] == [] and bl["records"] == bl["ids"] == len(mb["ids"]) and bl["ledger_sha256"] == ls and bl["manifest_sha256"] == bs
    assert rh["ledger"]["exists"] is False and rh["scratch_unexpected"] == [] and not any(rh["fixture_flags"].values()) and "AC Power" in rh["power"] and rh["release_pins"]["mismatches"] == {}
    need = pc["pins_the_gate_requires_of_the_release_audit"]; assert need["queue_sha256"] == qs and need["release_pins"] == {f"{D}/arm/manifest.json": ms, f"{D}/phase_gate.py": gs, f"{D}/base/ledger.json": ls, f"{D}/base/manifest.json": bs}
    ev = pc["evidence"]; fc = ev["forecast"]; bg = ev["budget"]; g = man["runtime"]["guards"]; R = adm["records"]; out_gb = sum(sum(v or 0 for v in r["bytes"].values()) for r in R) / 1e9; per = out_gb / len(R)
    untracked = [ln[3:] for ln in git("status", "--short", "--", f"{D}/arm").splitlines() if ln.startswith("??")]; head = git("rev-parse", "--short", "HEAD")
    # the account of system sleep of phase base, computed from its ledger as it stands: the closure of phase base does not read it
    sp = [p for p in sorted(glob.glob(os.path.join(HERE, "base_suspensions_*.json"))) if json.load(open(p)).get("phase") == "base" and json.load(open(p)).get("ledger_sha256") == ls]
    assert sp, f"no account of system sleep was computed from the ledger of phase base as it stands: run notes/2026-12-01_klaus_night_chain/suspensions.py both {D}/base {D}"
    su = json.load(open(sp[-1])); study = "notes/2026-11-28_klaus_tdcslong"; assert man["pins"] == J(f"{study}/arm/manifest.json")["pins"]     # the worker pins under which the field records of the completed study ran
    am = ev["assessed_means_per_baseline"]; assessed = f"{am[0]}" if am[0] == am[1] else f"{am[0]} to {am[1]}"
    cmd = (f"cd manuscript/code/ping && ../.venv/bin/python ../../../{D}/phase_gate.py run arm <release> {qs} <release audit> && mkdir -p ../../../{D}/arm/logs && caffeinate -i ../.venv/bin/python r1_tdcslow_run.py run arm <release> {qs} "
           f"> ../../../{D}/arm/logs/run_<release>_attempt1.stdout 2>&1")
    out = [f"# Phase arm is planned against the {len(R)} admitted baselines: {sum(v is True for v in c.values())} of {len(c)} gate conditions hold and the other {len(failing)} wait for the release audit", "",
           f"Klaus, {time.strftime('%Y-%m-%d %H:%M:%S %Z')}, at commit {head}. Readiness of the {len(q)} field records for Kaiti's release review. Nothing is released or started by this note; the block of phase base and every pinned file are unchanged. "
           f"The closure of phase base is `{D}/base_close.md`.", "",
           "## The plan", "",
           f"`r1_tdcslow_run.py plan arm` wrote `arm/queue.json` ({short(qs)}, {len(q)} records) and `arm/manifest.json` ({short(ms)}, {man['created']}) from the pinned configuration ({short(pc['configuration_sha256'])}) and the block of phase base "
           f"as it was admitted (ledger {short(ls)}). The manifest equals that of phase base outside {', '.join('`' + k + '`' for k in ev['manifest_keys_that_differ_from_phase_base'])}; the sources, the worker pins, the gates and the "
           f"coordinator are those of the baselines. The elapsed budget is {bg['budget_s']:.0f} s ({bg['budget_s'] / 3600:.2f} h), the ceiling that the specification declares; the rule of the accepted gates, {len(q)} / {bg['workers']} × {bg['est_record_s']:.1f} s + {bg['stagger_s']:.0f} s, "
           f"gives {bg['by_the_rule_s']:.0f} s. "
           "The plan must not be written again: a second `plan arm` gives the manifest a new time and another hash.", "",
           "## Every field record is bound to its baseline by hash", "",
           f"`arm_plan_check.py` ({short(pc['script_sha256'])}, record `arm_plan_check.json`, {pc['created']}) imports no simulation module. {sum(v is True for v in pc['checks'].values())} of {len(pc['checks'])} checks hold. The queue has one record for each of "
           f"{len(ev['keys'])} keys, {len(ev['states'])} tonic {'state' if len(ev['states']) == 1 else 'states'} and {len(ev['field_arms'])} field arms ({', '.join(f'{a} {u:+.1f} mV'.replace('-', '−') for a, u in ev['field_arms'].items())}). The reference of each record is the baseline of its state and key; "
           "its archive hash and its means hash are equal in the case, in the file on disk, in the completion row of the base ledger and in the admission record of the closure, and its case hash is that of the submitted baseline case. "
           f"The baseline case stored in each means file equals the field case in the {len(ev['worker_rule']['MATCH'])} keys and {len(ev['worker_rule']['MATCH_ON'])} schedule entries that the worker compares before it forms the intervention "
           f"normalization, and each means file holds {assessed} assessed means of 82. A field case differs from its submitted baseline in "
           f"{len(ev['difference_paths'])} paths, all under the field value, the arm, the identifier, the variant, the reference and the release. Each baseline is the reference of both field arms. "
           f"{sum(x['pass_'] for x in pc['controls'])} of {len(pc['controls'])} controls, each one change of the plan held in memory, are refused by the check named for them.", "",
           "## System sleep during phase base", "",
           su["statement"] + f" The account is `{os.path.basename(sp[-1])}` ({short(sha(f'{D}/' + os.path.basename(sp[-1])))}), written by `notes/2026-12-01_klaus_night_chain/suspensions.py` from the ledger of phase base ({short(ls)}) and the "
           f"excerpt `{su['excerpt']}` of the power log. The closure note of phase base, which `phase_close.py` writes, does not carry this reading.", "",
           "## The gate rehearsal on the real folders", "",
           f"`phase_gate.py run arm … --rehearsal` ({rh['time']}, record `phase_gate_arm_run_rehearsal.json`, gate {short(gs)}) was given the release and the audit of phase base as a stand-in, since no audit of phase arm exists. "
           f"{sum(v is True for v in c.values())} of {len(c)} conditions hold. The {len(failing)} that fail are those that only the release audit can supply: " + ", ".join(f"`{k}`" for k in failing) + ". "
           f"Among the conditions that hold: the launcher's own gate reports no problem; `admit_block` admits {bl['records']} of {bl['ids']} baselines, hashing every artifact; phase arm has no ledger; the elapsed budget is unspent; "
           f"the production scratch root holds no entry that the gate does not allow ({len(rh['scratch_entries'])} entries); all {len(rh['fixture_flags'])} fixture permissions are withdrawn; no simulation worker of any block runs; the lid is open; "
           f"memory level {rh['memory_level']} against "
           f"{rh['memory_level_required']}; {rh['free_gb']:.0f} GB free against {rh['free_gb_required']:.0f} GB; mains power. All {rh['release_pins']['n']} pins of the audit of phase base still equal the files.", "",
           "## What the gate requires of the release audit", "",
           f"`pass_all` true, `queue_sha256` `{qs}`, no `resume_attempt` and no `ledger_sha256`, and `release_pins` that equal the files and hold at least:", "",
           "| Path | SHA-256 |", "|---|---|"] + [f"| `{p}` | `{h}` |" for p, h in need["release_pins"].items()] + ["",
           "The audit must lie in the tree of the release commit with the content it has on disk, and the release is named by seven or more hexadecimal digits of that commit. "
           + (f"Untracked now: {', '.join('`' + u + '`' for u in untracked)}; the two plan files are in the commit of this note." if untracked else "The two plan files of `arm/` are tracked.")
           + " The archives and means files of the baselines stay untracked, as in the benchmark; the queue binds each by hash and the gate hashes them again through `admit_block`.", "",
           "## Launch, forecast and disk", "",
           "The launch has the form used for phase base, as one background task of this session:", "", "```", cmd, "```", "",
           f"Two workers and the guards of the manifest: stagger {g['stagger_s']:.0f} s, {g['rss_ceiling_gb']:.0f} GB per worker, {g['rss_sum_ceiling_gb']:.0f} GB combined, memory level {g['memory_level_second_start']} for the second start and "
           f"{g['memory_level_runtime']} at run time, {g['min_free_gb']:.0f} GB free per running record. The base block took {fc['base_block_wall_s']:.0f} s for {fc['base_records']} records (record wall time {fc['base_record_wall_s'][0]:.0f} to "
           f"{fc['base_record_wall_s'][2]:.0f} s, median {fc['base_record_wall_s'][1]:.0f} s). Twice its time after the stagger, plus one stagger, is {fc['forecast_s']:.0f} s ({fc['forecast_h']:.1f} h), {100 * fc['share_of_budget']:.0f}% of the budget; "
           f"{fc['budget_h'] - fc['forecast_h']:.1f} h remain. The baselines retained {per:.3f} GB per record, so {len(q)} field records are expected to retain {per * len(q):.1f} GB and their backup as much again.", "",
           "## Not verified", "",
           f"No field record of full length has run at the lowered tonic state: the {J(f'{study}/arm/admission.json')['queue_records']} field records of the completed study ran at its own tonic states under the same worker pins, and phase base of the extension is "
           "zero-field. The cost of a field record at this state, its physical validity and its resolution under the reference normalization are therefore not "
           "measured; a record that fails its acceptance stops new submissions, and the coordinator closes the block as stopped. The rehearsal used the audit of phase base, so the three audit conditions can hold only at the launch, with the "
           "audit of the release. "
           f"The launch holds an idle-sleep assertion only: the gate requires an open lid at the launch, and a lid closed afterwards suspends the block while the elapsed budget runs; the closure states the sleep entries inside the block. "
           f"The laptop has to stay open on mains power "
           f"for about {fc['forecast_h']:.0f} h. The controls of the plan check are the {len(pc['controls'])} changes listed in its record and no survey of all others. This note reports no effect; the estimands need the {len(q)} field records, "
           f"the {len(R)} baselines, the original-tonic records of the completed study and the report of the extension.", ""]
    open(os.path.join(HERE, "READINESS_arm.md"), "w").write("\n".join(out)); print(f"wrote READINESS_arm.md, {sum(len(x.split()) for x in out)} words; conditions {sum(v is True for v in c.values())}/{len(c)}; untracked {untracked}")


if __name__ == "__main__":
    main()
