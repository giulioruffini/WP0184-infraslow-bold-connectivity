"""Write READINESS.md, the readiness report of the baseline phase of the lower-tonic extension for Kaiti's review.

    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_low_tonic/readiness_build.py
    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_low_tonic/readiness_build.py --draft <file outside the block folder>

Every hash, count, time and measured value of the report is read here from the files that the report names, from git, from the power
log of the machine or from the system clock; the sentences are typed below. The script imports no simulation module and writes only
the report. It refuses to write when a file of the freeze record no longer has its hash.
"""
import hashlib, json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); D = os.path.relpath(HERE, ROOT); PING = "manuscript/code/ping"; STUDY = "notes/2026-11-28_klaus_tdcslong"
sha = lambda p: hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest(); J = lambda p: json.load(open(os.path.join(ROOT, p))); E = lambda name: J(f"{D}/{name}")
git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
short = lambda h: f"`{h[:16]}…`"; code = lambda s: f"`{s}`"; rows_ok = lambda d: [v for v in d.values() if isinstance(v, dict) and ("ok" in v or "pass_" in v)]
good = lambda v: (v.get("ok") if "ok" in v else v.get("pass_")) is True


def timed(name):
    """Wall time, peak resident memory and the interval of a run from its /usr/bin/time record: the record is written when the run ends."""
    p = os.path.join(HERE, name); txt = open(p).read(); real = float(re.search(r"([0-9.]+) real", txt).group(1)); rss = int(re.search(r"(\d+)\s+maximum resident set size", txt).group(1)) / 1e9; end = os.path.getmtime(p)
    return dict(real_s=real, peak_rss_gb=rss, start=end - real, end=end)


def power_events(t0, t1, log):
    """Sleep and wake events of the power log between two times."""
    out = []
    for ln in log:
        m = re.match(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d) [+-]\d{4} (Sleep|Wake|DarkWake)\s", ln)
        if m and t0 <= time.mktime(time.strptime(m.group(1), "%Y-%m-%d %H:%M:%S")) <= t1:
            out.append(ln[:60].strip())
    return out


def draft_record():
    """The hashes of the files as they stand, in the form of the freeze record, for a draft of the note before the freeze."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("freeze", os.path.join(HERE, "freeze.py")); F = importlib.util.module_from_spec(spec); spec.loader.exec_module(F); h = lambda ps: {p: sha(p) for p in ps if os.path.isfile(os.path.join(ROOT, p))}
    return dict(sources=h(F.SOURCES), frozen_sources=h(F.FROZEN), patches=h(F.PATCHES), launch_files=h(F.LAUNCH), declared=h(F.DECLARED), scripts=h(F.SCRIPTS), evidence=h(F.EVIDENCE), timings=h(F.TIMINGS), commit="not frozen", head=git("rev-parse", "--short", "HEAD"), time="draft, not frozen")


def main(draft=False):
    fz = draft_record() if draft else E("freeze.json"); changed = [p for grp in ("sources", "frozen_sources", "patches", "launch_files", "declared", "evidence", "timings") for p, h in fz[grp].items() if sha(p) != h]
    changed += [p for p, h in fz["scripts"].items() if not p.endswith("readiness_build.py") and sha(p) != h]
    if changed:
        sys.exit(f"refused: files changed since the freeze record: {changed}")
    cfg = E("low_tonic_config.json"); g = E("gates.json"); man = E("base/manifest.json"); q = E("base/queue.json")["queue"]; ck = E("checks.json"); fx = E("fixture.json"); rw = E("run_witnesses.json"); wr = E("report_witness.json"); rs = E("report_static.json")
    iw = E("identity_witness.json"); ic = E("identity_check.json"); gw = E("phase_gate_witness.json"); rr = E("reference_recompute.json"); rh = E("phase_gate_base_run_rehearsal.json"); head = git("rev-parse", "--short", "HEAD"); qa = E("base_queue_admission_check.json")
    assert qa["pass_all"] is True and qa["queue_sha256"] == man["queue_sha256"] and qa["manifest_sha256"] == sha(f"{D}/base/manifest.json") and qa["configuration_sha256"] == sha(f"{D}/low_tonic_config.json")
    log = subprocess.run(["pmset", "-g", "log"], capture_output=True, text=True).stdout.splitlines(); st = cfg["states"][0]; an = cfg["analysis"]; ref = cfg["reference"]; bud = cfg["budgets"]; W = iw["witnesses"]; C = ic["checks"]
    T = {k: timed(f"time_{k}.txt") for k in ("check", "fixture", "witness", "report_witness", "report_static", "identity", "plan_base", "identity_check")}
    for v in T.values():
        v["events"] = power_events(v["start"], v["end"], log)
    clean = lambda k: "none" if not T[k]["events"] else f"{len(T[k]['events'])}: not a clean cost"
    assert all(E(n).get("pass_all") is True for n in ("checks.json", "fixture.json", "run_witnesses.json", "report_witness.json", "report_static.json", "identity_witness.json", "identity_check.json", "phase_gate_witness.json", "reference_recompute.json"))
    assert gw["gate_sha256"] == fz["launch_files"][f"{D}/phase_gate.py"] and all(x["configuration_sha256"] == fz["declared"][f"{D}/low_tonic_config.json"] for x in (rr, rs, wr, iw))          # witness of the gate as it stands; evidence under this configuration
    assert rr["script_sha256"] == fz["scripts"][f"{D}/extension_recompute.py"] and ic["script_sha256"] == fz["scripts"][f"{D}/identity_check.py"] and qa["script_sha256"] == fz["scripts"][f"{D}/queue_admission_check.py"]          # records of the scripts as they stand
    assert rh["rehearsal"] is True and rh["mode"] == "run" and rh["phase"] == "base" and rh["gate_sha256"] == fz["launch_files"][f"{D}/phase_gate.py"] and rh["queue_sha256"] == fz["declared"][f"{D}/base/queue.json"] == man["queue_sha256"] and rh["manifest_sha256"] == fz["declared"][f"{D}/base/manifest.json"]
    assert rh["ledger"]["exists"] is False and not os.path.exists(os.path.join(HERE, "base", "ledger.json")) and not os.path.exists(os.path.join(ROOT, rh["production_scratch"])) and not os.path.exists(os.path.join(HERE, "FIXTURES_ALLOWED"))     # the lead says so
    cond = rh["conditions"]; held = sorted(k for k, v in cond.items() if v is True); failing = sorted(k for k, v in cond.items() if v is not True); n = lambda v: f"{v:,}".replace(",", " ")
    assert sorted(k for k in failing if not k.startswith("sweep_")) == ["audit_usable", "gate_pinned", "manifest_pinned", "no_pinned_tracked_file_modified", "pins_match"], failing          # the sentence on the rehearsal names these as waiting for the release audit
    qs = man["queue_sha256"]; ms = sha(f"{D}/base/manifest.json"); cs = sha(f"{D}/low_tonic_config.json"); der = C["derivation"]; num = C["numerical"]; fro = C["frozen"]; reuse = W["declared_reuse_admitted"]; files_in = sum(reuse["files_inside_the_completed_study"].values())
    refusal_rows = sum(len(rows_ok(W[k])) for k in ("reuse_that_is_not_the_declared_one", "record_identifier_collisions", "folder_and_block_collisions")); assert all(good(v) for k in ("reuse_that_is_not_the_declared_one", "record_identifier_collisions", "folder_and_block_collisions") for v in rows_ok(W[k]))
    sc = rs["checks"]; acc = sc["original_tonic_operands_from_the_accepted_archives"]; dev = acc["largest_abs_difference_from_the_completed_report"]; syn = [k for k in sc if "largest_abs_difference" in sc[k]]; syn_max = max(sc[k]["largest_abs_difference"] for k in syn)
    alt = rows_ok(acc["altered_configurations"]); refs = rows_ok(sc["refusals"]); wc = wr["checks"]; fp = wc["fixture_phases"]; tonic = fx["witnesses"]["tonic"]; lowered = [v for v in tonic.values() if v["mv_equivalent"] == st["mv_equivalent"]]; origin = [v for v in tonic.values() if v["mv_equivalent"] == 0.0]
    accepted = [r for r in fx["rows"] if r["accepted"]]; rsm = fx["coordinator_resume"]; tw = fx["witnesses"]["twin_restarted_three_times"]; tc = fx["witnesses"]["terminated_and_continued"]; arms = fx["witnesses"]["arms"]
    assert all(v["pass_"] for v in tonic.values()) and {v["p_target"] for v in lowered} == {st["tonic_input_per_s"]} and {v["p_target"] for v in origin} == {st["native_tonic_input_per_s"]}
    groups = ck["groups"]; wit_entries = [k for k, v in rw.items() if isinstance(v, dict) and "pass_" in v]; c17 = rw["coordinator_17"]; gf = rw["gate_and_failure"]; rp_ = rw["resume_preflight"]
    gh = gw["checks"]; gate_rows = sum(len(rows_ok(gh[k])) for k in ("handoff_conditions", "ordinary_conditions", "phase_arm", "admission_command")); sw = rh.get("sweep") or {}; sl = sw.get("ledger") or {}; sa = sw.get("admission") or {}
    spec = cfg["specification"]; sched_p = "notes/2026-12-01_kaiti_gamma_sweep/SCHEDULE.md"; cmdq = lambda s: f"`{s}`"
    gate_cmd = (f"cd manuscript/code/ping && caffeinate -i ../.venv/bin/python ../../../{D}/phase_gate.py run base <release> {qs} <release audit> --sweep-block <sweep block folder> --sweep-release <sweep release> --sweep-admission \"<admission command of the sweep with {{release}} and {{output}}>\" "
                f"&& mkdir -p ../../../{D}/base/logs && caffeinate -i ../.venv/bin/python r1_tdcslow_run.py run base <release> {qs} > ../../../{D}/base/logs/run_<release>_attempt1.stdout 2>&1")
    out = []; A = out.append; kc = q[0]["field"]["tonic"]["constants"]; scfg = J(f"{STUDY}/confirmation_config.json"); assert all(k_["used_elsewhere"] == [] for k_ in scfg["keys"])
    assert cfg["states"][0]["nominal_reference_distance_mv"] < 0 < scfg["states"][0]["nominal_reference_distance_mv"]          # the sixth observation says below and above
    A(f"# The lower-tonic extension is prepared: phase base is planned for {len(q)} zero-field records and {len(held)} of {len(cond)} gate conditions hold in rehearsal; nothing is released"); A("")
    A(f"Preparation agent of the Klaus session, {time.strftime('%B %-d, %Y, %H:%M %Z')}, at commit {head}; sources and plan frozen at commit {fz['commit']} ({fz['time']}, `freeze.json`). Readiness of the baseline phase of the lower-tonic extension for Kaiti's review. "
      f"Specification: `{spec['file']}` (SHA-256 {short(spec['sha256'])}), with the scheduling note `{sched_p}` (SHA-256 {short(sha(sched_p))}). Nothing is released or started by this note. No production ledger and no production scratch root of the extension exist, "
      f"and no file of the completed study changed, as far as it was read: {fro['tracked_files_of_the_completed_study']} tracked files without a difference from the commit of the brief or in the work tree; {fro['archives_at_the_hash_of_their_ledger_row']} of {fro['archives_of_the_completed_study']} archives, "
      f"{fro['continuation_records_at_the_hash_of_their_ledger_row'][0]} of {fro['continuation_records_at_the_hash_of_their_ledger_row'][1]} continuation records and {fro['pinned_means_at_the_hash_of_their_ledger_row'][0]} of {fro['pinned_means_at_the_hash_of_their_ledger_row'][1]} pinned means "
      "at the hash of their ledger row; " + (f"{fro['exports_at_the_hash_of_their_ledger_row'][0]} of {fro['exports_at_the_hash_of_their_ledger_row'][1]} all-parcel exports as well" if fro.get("exports_at_the_hash_of_their_ledger_row") else "its all-parcel exports were not hashed")
      + f"; and none of its {fro['files_of_the_completed_study']} files, tracked or not, has a modification time after that of the brief ({fro['files_modified_after_the_brief']}). "
      "Every number of this note is read by `readiness_build.py` from the files it names, from git, from the power log or from the system clock; the sentences are typed in that script."); A("")
    A("Status. Done and verified by running: the derivation of the sources with their patches; the configuration, the gates and the plan of phase base; the identity checks and witnesses; the worker witnesses and the fixture at the lowered tonic state; "
      "the launcher witnesses; the report tests on synthetic data, on the accepted archives and on the fixture records; the witness of the phase gate and one rehearsal of it. Written and not run: `run` and `resume` on the queue of phase base; the report on records of the extension; "
      "the closure script of a phase and the check of the arm plan; the handoff conditions of the gate on a closed sweep block. Not done: any record of the extension, its release, and the items listed under \"What is not done\" below."); A("")
    # ---- answer 1
    A("## The unchanged worker accepts the lowered state"); A("")
    A(f"A tonic state is declared in the configuration by a label, an equivalent offset in mV and the increment of the target's tonic input, and in every case under `field.tonic`. The worker `r1_tdcslong.py` computes the increment itself, "
      f"dp = mv a3 / (A3 J3) with the kernel constants (a3 = {kc['a3']:g} per second, A3 = {kc['A3']:g} mV, J3 = {kc['J3']:g}), refuses a case whose declared increment or constants differ (`tonic_problems`), and adds the increment to the target's entry of the verified native input "
      f"(`tonic_vector`). Neither function has a condition on the sign, and the state label enters the identifier and no number. For the offset {st['mv_equivalent']:+g} mV the rule gives dp = {st['dp_per_s']!r} per second, equal as a floating-point number to {st['dp_fraction']}, "
      f"and the tonic input {st['tonic_input_per_s']!r} per second from the native {st['native_tonic_input_per_s']!r}; the value of the specification is {st['tonic_input_of_the_specification_per_s']!r}, and the two are the same floating-point number "
      f"({st['tonic_input_equals_the_specification']}; the configuration is refused otherwise). The nominal position is {st['nominal_reference_distance_mv']:+.3f} mV-equivalent relative to the isolated lower Hopf input; the achieved position is reported from each record."); A("")
    A(f"The worker file is the frozen one (SHA-256 {short(num['worker']['sha256'])}) and the coordinator is the reviewed one ({short(num['coordinator']['sha256'])}). The {num['worker_pins']} worker pins of the plan equal those of the two manifests of the completed study "
      f"({num['equal_to_the_base_manifest_of_the_completed_study']}, {num['equal_to_the_arm_manifest_of_the_completed_study']}) and of the admitted benchmark ({num['equal_to_the_admitted_benchmark']}). By syntax tree, the "
      f"{len(num['launcher_functions_identical_to_the_source']['identical'])} launcher functions that start, accept, admit and compare records are identical to those of the frozen launcher. No new long benchmark was run: the gates are carried forward under equal worker pins "
      f"(`gates_provenance`: carried forward {num['gates_carried_forward']}, sources changed since the benchmark {len(num['gates_sources_changed_since_the_benchmark'])}, all of them files of the extension)."); A("")
    A(f"Run at the lowered state: the {len(ck['checks'])} in-process witnesses of the worker with the tonic offset {ck['witness_schedule']['tonic_mv']:+g} mV-equivalent in place of +2 (`checks.json`, all pass), and the fixture through the coordinator "
      f"(`fixture.json`): {len(accepted)} accepted compressed records, {len(lowered)} of them at the lowered state with the tonic input {st['tonic_input_per_s']!r} per second at the target in every result and every other input unchanged, "
      f"and {len(origin)} at the original tonic input."); A("")
    # ---- answer 2
    A("## The eight keys are reused as declared, and every collision is refused"); A("")
    A("The frozen launcher searches, for every key, the file names under `notes/` and under the scratch folder that carry `ic<key>` outside the folders of its block, and the sources that name the number (`key_use`); the completed configuration records the result per key "
      "(`used_elsewhere`, empty), and `config` and `plan` refuse a key in use. The derived launcher keeps that search and classifies its hits (`declared_reuse`): a key is admitted when the completed configuration, at the SHA-256 named in the launcher "
      f"({short(ref['configuration']['sha256'])}), declares it with the same SHA-256 of the initial vector, and every hit lies in a folder of the completed study. "
      f"On the files as they stand, the {len(reuse['keys'])} keys carry {files_in} file names, all inside the folders of the completed study, and no use elsewhere ({sum(len(v) for v in reuse['undeclared'].values())}). The vectors are those of the brief ({C['cases']['records']} of {C['cases']['records']} baseline cases)."); A("")
    A(f"Because the keys no longer separate the blocks, the collisions are checked by themselves (`identity_problems`), at `config`, at `plan` and in the launch gate of every attempt: a record identifier of the extension that is a record of the completed study "
      f"({reuse['records_of_the_completed_study']} identifiers of its two phases and its benchmark) or stands in a file or folder name outside the folders of the extension; a folder of the extension that is, lies inside or contains a folder of the completed study; "
      "the block name of the completed study; a production scratch root that holds an entry that is no record of the configuration; a phase folder with the manifest or ledger rows of another block. "
      f"`identity_witness.json`: the declared reuse is admitted with no problem, and {refusal_rows} changed cases are each refused for the reason named "
      f"({len(rows_ok(W['reuse_that_is_not_the_declared_one']))} of the reuse, {len(rows_ok(W['record_identifier_collisions']))} of identifiers, {len(rows_ok(W['folder_and_block_collisions']))} of folders and block name). "
      f"The {C['identifiers']['declared']} declared identifiers carry the prefix {', '.join(code(p) for p in C['identifiers']['prefix'])} and share none with the completed study ({len(C['identifiers']['in_common'])})."); A("")
    # ---- answer 3
    A("## The report holds one state and takes the original-tonic operands from the accepted archives"); A("")
    A(f"`r1_tdcslow_report.py` imports the pinned report (SHA-256 {short(rs['pinned_report_sha256'])}) and calls its admission and its design unchanged. It holds two one-state designs and never one array of several states: the design of the extension "
      f"({len(cfg['keys'])} keys, the state {st['label']}, {len(cfg['arms'])} arms), and the {ref['archives']} cells of the original tonic input, which are selected from the completed study after both of its phases are admitted by the pinned report under its own block name and configuration. "
      "The configuration names each of these archives with its submitted case, its result and, for a baseline, its pinned means, and the manifest, queue, ledger and admission record of both phases, all by SHA-256; the report refuses when one differs. "
      "The estimands of the specification are computed across the two designs with the sign lowered minus original; `estimands()` of the pinned report, which needs three state labels, is not called. "
      "A cell of the extension and the original-tonic cell of its key and arm must be one case outside the identity and the declared tonic state."); A("")
    A(f"On the accepted archives (`report_static.json`): {acc['admitted']['records_admitted']} records of the completed study admitted, {acc['admitted']['records_selected']} selected. The negative-arm and positive-arm log effects at the original tonic input for each key, "
      f"the polarity contrast of the target row, the rate and drive effects, the trajectory powers and the trajectory FC equal the values of the completed report (SHA-256 {short(ref['report']['sha256'])}): largest absolute difference {max(dev.values()):g} over {len(dev)} compared arrays "
      f"(exactly equal: {acc['exactly_equal']}). {len(alt)} altered configurations are each refused. The second route, written apart from the report code (`extension_recompute.py`, on the {rr['archives_read']} archives directly), gives the same constituents within "
      f"{max(rr['largest_abs_difference_from_the_completed_report'].values()):.1e}."); A("")
    A(f"On synthetic covariances at the planned dimensions: a resolved case and {len(syn) - 1} cases with an unresolved operand in either tonic state agree with Kaiti's reference calculator of the completed study (given the two states as a two-state array in which every cell is itself) "
      f"and with the separate recomputation, largest absolute difference {syn_max:.1e}; an unresolved operand leaves its endpoint without mean and interval, with the key and the operand named, and nothing is zero-filled. "
      f"{sum(1 for v in refs if 'refused' in v)} designs that are no paired comparison of two one-state designs are refused, among them two states stacked into one design, and the pairing rule is evaluated on "
      f"{sum(1 for v in sc['refusals']['pairing'].values() if isinstance(v, list))} changed cases. On the fixture records (`report_witness.json`): both tonic states admitted on two keys, the whole report run, "
      f"its endpoints equal to the separate recomputation within {max(fp['admitted']['largest_abs_difference_from_the_separate_recomputation'].values()):.1e}, and {len(rows_ok(fp['altered']))} alterations refused. The fixture numbers are compressed records and no result."); A("")
    # ---- derived files
    copies = [v for v in der.values() if isinstance(v, dict) and "derived" in v]
    assert all(sha(v["derived"]) == v["derived_sha256"] and sha(v["patch"]) == v["patch_sha256"] and sha(v["source"]) == v["source_sha256"] for v in copies) and all(sha(p_) == h_ for p_, h_ in der["new_files"].items())     # the identity check is of the files as they stand
    A(f"## {len(copies)} derived files are copies with declared diffs, and {len(der['new_files'])} files are new"); A("")
    A("| File | Role | SHA-256 | Source | Patch | Hunks | Lines removed, added | Functions identical, changed, added, removed |"); A("|---|---|---|---|---|---:|---:|---:|")
    role = {"r1_tdcslow_run.py": "launcher: configuration, gates, plan, launch and resume, admission, witnesses, fixture", "r1_tdcslow_check.py": "in-process witnesses of the worker", "phase_gate.py": "pre-launch gate of a phase, with the handoff from the sweep",
            "phase_close.py": "closure of a phase: both admissions and a generated note; written, not run", "arm_plan_check.py": "check of the arm plan against the admitted baselines; written, not run",
            "queue_admission_check.py": "rules of the pinned report on the manifest and the queue of a phase, before a record exists; run for phase base"}
    for name, v in der.items():
        if isinstance(v, dict) and "derived" in v:
            A(f"| `{name}` | {role[name]} | {short(v['derived_sha256'])} | `{os.path.basename(v['source'])}` {short(v['source_sha256'])} | `{os.path.relpath(v['patch'], D)}` {short(v['patch_sha256'])} | {v['patch_hunks']} | {v['lines_removed']}, {v['lines_added']} | "
              f"{v['identical']}, {len(v['changed'])}, {len(v['added'])}, {len(v['removed'])} |")
    for p, h in der["new_files"].items():
        A(f"| `{os.path.basename(p)}` | {'block identity: assigns block name, folders and specification to the worker module; no worker' if p.endswith('r1_tdcslow.py') else 'report of the extension; imports the pinned report'} | {short(h)} | none | none | | | |")
    A("")
    runv = der["r1_tdcslow_run.py"]; chkv = der["r1_tdcslow_check.py"]
    A(f"Each patch applied to its source reproduces the derived file byte for byte ({sum(1 for v in der.values() if isinstance(v, dict) and v.get('patch_reproduces_the_derived_file'))} of {sum(1 for v in der.values() if isinstance(v, dict) and 'derived' in v)}). The worker is not derived: a worker process is the frozen `r1_tdcslong.py`, started with the block folder and the scratch root of the extension as arguments. "
      f"In the launcher the changed functions are {', '.join(code(x) for x in runv['changed'])}; the added ones {', '.join(code(x) for x in runv['added'])}. In the witness script the changed functions are {', '.join(code(x) for x in chkv['changed'])}. "
      f"The manifest binds six sources: the worker, the derived witness script, the derived launcher, the pinned report, the report of the extension and the identity module."); A("")
    # ---- configuration
    A("## The configuration is declared late and frozen by its hash"); A("")
    A(f"`low_tonic_config.json` has SHA-256 `{cs}`. It names the specification by hash and states: \"{cfg['late_declaration']['statement']}\". It declares {cfg['trajectories']} trajectories: the state {st['label']} (\"{st['prose']}\"), "
      f"the arms {', '.join(f'{a_['u_mv']:+g}' for a_ in cfg['arms'])} mV, the {len(cfg['keys'])} keys with their vector hashes and their source, and the schedule of the completed study ({cfg['schedule']['t_total']:.0f} s at 0.25 ms, field zero to {cfg['schedule']['shadow_end']:.0f} s, ramp to "
      f"{cfg['schedule']['ramp_end']:.0f} s, {len(cfg['schedule']['windows_abs'])} windows over {cfg['schedule']['norm_abs'][0]:.0f} to {cfg['schedule']['norm_abs'][1]:.0f} s). Unchanged from the completed configuration, and refused otherwise: {', '.join(cfg['unchanged_from_the_completed_configuration'])}. "
      f"Analysis: the estimands above, the bootstrap ({an['bootstrap']['resamples']} resamples, seed {an['bootstrap']['seed']}, one index matrix), the resolution rules of the completed study, cumulative estimates over {an['cumulative_windows']} windows, first against second half, "
      f"and the targets {an['precision_targets']['mean_target_fc_contrast_half_width']} and {an['precision_targets']['rms_edge_standard_error']} as descriptive goals. Budgets: {bud['record_estimate_s']:.1f} s per record and {bud['min_free_gb']:.0f} GB of free disk per running record, both from the accepted gates "
      f"({short(bud['accepted_gates']['sha256'])}); {bud['phase_ceiling_s']['base'] / 3600:.0f} h for the baselines and {bud['phase_ceiling_s']['arm'] / 3600:.0f} h for the field records, counted from the opening of each block; {bud['workers']} workers, stagger {bud['guards']['stagger_s']:.0f} s."); A("")
    # ---- plan
    A(f"## Phase base is planned: {len(q)} zero-field records"); A("")
    A(f"`plan base` wrote `base/queue.json` (SHA-256 `{qs}`) and `base/manifest.json` (SHA-256 `{ms}`, created {man['created']}). The folder holds {len(C['plan']['files_of_the_phase_folder'])} files, {' and '.join(code(x) for x in C['plan']['files_of_the_phase_folder'])}, and nothing else. The queue holds the identifiers "
      f"`{q[0]['id'].replace('ic' + str(q[0]['ic']), 'ic<key>')}` for the keys {q[0]['ic']} to {q[-1]['ic']}. Each case differs from the submitted original-tonic baseline of its key in the identity ({', '.join(C['cases']['allowed_difference']['case'])}) and in the tonic declaration "
      f"({', '.join(C['cases']['allowed_difference']['tonic'])}), and in nothing else ({sum(1 for r in C['cases']['rows'] if r['ok'])} of {C['cases']['records']}). The manifest carries the gates of `gates.json` ({short(sha(f'{D}/gates.json'))}): the record estimate {g['est_record_s']:.1f} s, "
      f"{g['min_free_gb']:.0f} GB of free disk per running record, and an elapsed budget of {man['runtime']['guards']['block_ceiling_s']:.0f} s for the phase, cumulative over the attempts of a release; the rule of the accepted gates would give {g['declared_budgets']['rule_of_the_accepted_gates_s']['base']:.0f} s. "
      "The plan must not be written again after the review: a second `plan base` gives the manifest a new time and another hash."); A("")
    A(f"The launcher compares a queue with the cases that it rebuilds; the rules of the closure are those of the pinned report. `queue_admission_check.py base` takes the {qa['statements']} statements that `admit_phase` applies to the manifest and the queue "
      f"(lines {qa['source_lines'][0]} to {qa['source_lines'][1]} of the pinned report, by its syntax tree) and runs them on the plan before any record exists: admitted ({qa['live']['admitted']}), {qa['queue_records']} records of {qa['declared_records']} declared, "
      f"and {sum(1 for c_ in qa['controls'] if c_['pass_'])} of {len(qa['controls'])} changed queues refused with the message of their rule (`base_queue_admission_check.json`). A queue that failed these rules could run and never be admitted."); A("")
    ab_ = J(f"{STUDY}/base/admission.json"); aa_ = J(f"{STUDY}/arm/admission.json"); sg_ = man["runtime"]["guards"]["stagger_s"]; fc = lambda adm, k: (adm["cost"]["wall_total_s"] - adm["cost"]["guards"]["stagger_s"]) * k / adm["queue_records"] + sg_
    fb, fa = fc(ab_, len(q)), fc(aa_, len(cfg["arms_planned"]))
    A(f"Forecast, as arithmetic on the admission records of the completed study and no measurement at the lowered state: its {ab_['queue_records']} baselines took {ab_['cost']['wall_total_s']:.0f} s and its {aa_['queue_records']} field records {aa_['cost']['wall_total_s']:.0f} s under {ab_['cost']['workers']} workers, "
      f"so that {len(q)} baselines would take about {fb:.0f} s ({fb / 3600:.1f} h of the {bud['phase_ceiling_s']['base'] / 3600:.0f} h) and {len(cfg['arms_planned'])} field records about {fa:.0f} s ({fa / 3600:.1f} h of the {bud['phase_ceiling_s']['arm'] / 3600:.0f} h), "
      f"if a record of the extension costs what a record of the completed study cost: the elapsed time of a phase less the stagger of {sg_:.0f} s is scaled by the number of records, and the stagger is added once."); A("")
    A("The launch entry after a release, with the gate chained before it. The gate holds a power assertion of its own, because the admission command of the sweep runs inside it:"); A(""); A("```"); A(gate_cmd); A("```"); A("")
    # ---- evidence
    A("## The evidence of the launch gate was produced on the frozen sources"); A("")
    A("| File | Command | Result | Wall (s) | Peak resident memory (GB) | Sleep or wake events inside the run | SHA-256 |"); A("|---|---|---|---:|---:|---|---|")
    table = (("checks.json", "r1_tdcslow_check.py check", "check"), ("fixture.json", "r1_tdcslow_run.py fixture", "fixture"), ("run_witnesses.json", "r1_tdcslow_run.py witness", "witness"), ("report_witness.json", "r1_tdcslow_report.py --witness", "report_witness"),
             ("report_static.json", "r1_tdcslow_report.py --static", "report_static"), ("identity_witness.json", "r1_tdcslow_run.py identity", "identity"), ("base/manifest.json", "r1_tdcslow_run.py plan base <configuration SHA-256>", "plan_base"), ("identity_check.json", "identity_check.py", "identity_check"))
    for f, cmd, k in table:
        A(f"| `{f}` | `{cmd}` | {'written' if f.startswith('base/') else 'passes'} | {T[k]['real_s']:.1f} | {T[k]['peak_rss_gb']:.2f} | {clean(k)} | {short(sha(f'{D}/{f}'))} |")
    A("")
    A("The wall times are those of a machine on which the static checks of this preparation ran beside the worker witnesses and the fixture; they are no benchmark, and no gate of the extension is derived from them. "
      "An earlier round of the worker witnesses and of the fixture ran on sources that a later commit changed (the launcher and the report of the extension); its evidence is superseded by the files of this table, and its first fixture folders are kept in the scratch under an attempt suffix."); A("")
    A(f"The worker witnesses ran in {len(groups)} processes, all passing: " + "; ".join(f"{', '.join(g_['names'])} ({g_['wall_s']:.0f} s, {g_['process_peak_rss_gb']:.2f} GB)" for g_ in groups) + "."); A("")
    A(f"The fixture ran {len(fx['phases'])} phases through the coordinator with at most {max(p_['max_concurrent'] for p_ in fx['phases'])} workers, on existing keys and never on the keys of the extension: " + "; ".join(f"{p_['phase']} ({len(p_['jobs'])})" for p_ in fx['phases'])
      + f". A field record carries the pinned means of its baseline in {sum(1 for a_ in arms.values() if a_['cn_mu_equals_baseline'])} of {len(arms)} cases, and the launcher's acceptance requires its shadow chain to equal that of its baseline. The twin restarted as a new process at three points equals the uninterrupted record "
      f"({tw['pass_']}; attempts {tw['attempts']}); the record terminated by signal after {fx['witnesses']['signal']['intervals_kept']} committed intervals and continued equals its uninterrupted counterpart ({tc['pass_']}; attempts {tc['attempts']}). "
      f"A block of two further baselines launched by `run_main` was interrupted in the coordinator, refused twice in altered copies, resumed and admitted with {rsm['admitted']['attempts']} attempts ({rsm['pass_']}). The fixture's own clock gives {fx['wall_s']:.0f} s."); A("")
    A(f"The launcher witness holds {len(wit_entries)} entries besides the {len(c17)} scheduler witnesses and the {len(gf)} gate and failure witnesses of the coordinator, all passing; among them the preflight of a resume "
      f"({len(rows_ok(rp_['resumable_histories']))} resumable histories, {len(rows_ok(rp_['refused_ledgers']))} refused ledgers, {len(rows_ok(rp_['refused_histories_of_the_lineage']))} refused histories of the lineage), the ledger of the benchmark of the completed study read where it lies, "
      "and the identity witnesses. No trajectory is run by it."); A("")
    # ---- gate
    A("## The phase gate carries the handoff from the sweep, read as status only"); A("")
    A(f"`phase_gate.py` (SHA-256 {short(fz['launch_files'][f'{D}/phase_gate.py'])}) is the gate of the completed study with the declared diff `patches/phase_gate.patch`. It keeps the recheck of the release pins, the binding of the audit to the release commit, the ledger rules, the scratch rule, "
      f"the resource gates and the fail-closed reads. For phase base it adds {len(gh['passing_readings']['sweep_conditions'])} conditions of the handoff (Kaiti's scheduling note): the sweep block, its release and its admission command are arguments; the ledger of the sweep must exist, every block of it must be closed, no block may carry a stop, "
      "its one release must be the commit given, every record of its queue must have a completion row and no record may have failed; and the admission command of the sweep, run once with its output in a temporary folder outside the repository, must exit with status 0. "
      "The gate keeps the exit status, the error text of a refusal, the wall time and the size and hash of the output file; it does not open that file and does not keep the standard output. No case of the extension depends on a result of the sweep: the queue is bound by its hash now. "
      "The process listing must hold no simulation worker of any block, the fixture permissions of the extension and of the sweep must be withdrawn, and the lid must be open, as the timed launch of the sweep requires it."); A("")
    A(f"`phase_gate_witness.json`: with stand-in readings under which all {gh['passing_readings']['conditions']} conditions of a first launch of phase base hold, {gate_rows} changed readings each fail the conditions named for them and no other "
      f"({len(rows_ok(gh['handoff_conditions']))} of the handoff, {len(rows_ok(gh['ordinary_conditions']))} of the ordinary conditions, {len(rows_ok(gh['phase_arm']))} of phase arm, {len(rows_ok(gh['admission_command']))} of the admission command with real and stand-in runners). "
      f"The reader of the sweep ledger was also applied, read-only, to the {len(rows_ok(gh['production_ledgers']))} closed production ledgers that the same coordinator wrote in this repository (the blocks of the closing-edge control, from whose launcher "
      f"the launcher of the sweep derives, and the phases and the benchmark of the long-record study): {sum(1 for v in rows_ok(gh['production_ledgers']) if v['ok'])} of them read as closed, of one release, without a stop and complete, "
      f"{sum(v['queue_records'] for v in rows_ok(gh['production_ledgers']))} records in all, and pass every condition in the place of the sweep ledger. That is no reading of the sweep."); A("")
    A(f"Rehearsal on the repository and the machine as they were at {rh['time']} (`phase_gate_base_run_rehearsal.json`; a rehearsal exits with status 1 and can start nothing): {len(held)} of {len(cond)} conditions hold. The other {len(failing)} are {', '.join(code(k) for k in failing)}. "
      f"They wait for the release audit, without whose pins no pinned file can be compared or queried ({', '.join(code(k) for k in failing if not k.startswith('sweep_'))}), and for the sweep, which has not run: its block folder `{sw.get('block')}` holds "
      f"{'a' if sl.get('exists') else 'no'} ledger, and its admission command ended with exit status {sa.get('code')} after {sa.get('wall_s', 0):.1f} s. The stand-in audit of the rehearsal was `{rh['audit']['path']}`, a committed file that is no audit. "
      f"Launcher's own gate: {len(rh['launch_problems'])} problems; other workers: {len(rh['workers_in_checked_listing'] or [])}; ledger of phase base: {'present' if rh['ledger']['exists'] else 'absent'}; production scratch root: {len(rh['scratch_entries'])} entries; "
      f"memory level {rh['memory_level']} against {rh['memory_level_required']}; free disk {rh['free_gb']} GB against {rh['free_gb_required']:.0f} GB; {rh['power']}."); A("")
    need = {f"{D}/base/manifest.json": ms, f"{D}/phase_gate.py": fz["launch_files"][f"{D}/phase_gate.py"]}
    A(f"What the gate requires of the release audit: `pass_all` true, `queue_sha256` equal to the queue hash above, and `release_pins` that hold at least these {len(need)} files at these hashes, with every other pinned file at its hash on disk:"); A("")
    for p, h in need.items():
        A(f"- `{p}` `{h}`")
    A("")
    A("The audit must lie in the tree of the release commit with the content it has on disk, and the release is named by seven or more hexadecimal digits of that commit. `freeze.json` lists the hash of every source, patch, launch file, declared file, script, "
      "evidence file and timing record of this package."); A("")
    # ---- arm
    A("## The field phase is one plan command after the baselines are admitted"); A("")
    A(f"`r1_tdcslow_run.py plan arm {cs}` writes `arm/queue.json` and `arm/manifest.json` once the {len(q)} baselines are accepted: `phase_cases` reads each submitted baseline case, refuses one that differs from the configuration, and binds each field case to the archive, "
      "the pinned means and the case of its baseline by hash (`reference_entry`, which refuses a baseline that is not accepted). These functions are those of the frozen launcher and were not run for the extension, since no baseline exists. "
      f"The gate of phase arm takes no sweep option and requires the admission of the baselines by the launcher (`admit_block`) and the ledger and manifest of phase base among the release pins. The {len(cfg['arms_planned'])} field identifiers are declared in the configuration."); A("")
    A("The commands in their order, none of which has run for the extension except where the sections above say so:"); A(""); A("```")
    for ln in (f"manuscript/code/.venv/bin/python {D}/phase_close.py base                                  # after the block of phase base has closed: both admissions, base/admission.json, base_close.md",
               f"cd manuscript/code/ping && ../.venv/bin/python r1_tdcslow_run.py plan arm {cs}",
               f"manuscript/code/.venv/bin/python {D}/queue_admission_check.py arm                         # the rules of the pinned report on the arm plan",
               f"manuscript/code/.venv/bin/python {D}/arm_plan_check.py                                    # every field case against its admitted baseline",
               f"cd manuscript/code/ping && ../.venv/bin/python ../../../{D}/phase_gate.py run arm <release> <arm queue SHA-256> <release audit> --rehearsal",
               f"cd manuscript/code/ping && ../.venv/bin/python r1_tdcslow_report.py --report {cs} --output ../../../{D}/extension_report.json    # after phase arm has closed",
               f"manuscript/code/.venv/bin/python {D}/extension_recompute.py report {D}/extension_report.json"):
        A(ln)
    A("```"); A("")
    # ---- not done
    gate_src = open(os.path.join(HERE, "phase_gate.py")).read(); adm_h = eval(re.search(r"^ADMISSION_TIMEOUT_S = ([0-9. *]+)", gate_src, re.M).group(1)) / 3600.0; run_patch = open(os.path.join(HERE, "patches", "r1_tdcslow_run.patch")).read().splitlines()
    messages = sum(1 for ln in run_patch if ln.startswith("+") and ("check first" in ln or "fixture first" in ln)); fix_keys = sorted({int(re.search(r"_ic(\d+)_", r_["id"]).group(1)) for r_ in fx["rows"]}, reverse=True)
    spec_text = open(os.path.join(ROOT, spec["file"])).read(); assert "3744 s" in spec_text and not set(fix_keys) & {k_["key"] for k_ in cfg["keys"]}
    closure = [f for f in ("phase_close.py", "arm_plan_check.py", "queue_admission_check.py") if os.path.isfile(os.path.join(HERE, f))]; lc = J("notes/2026-11-28_klaus_tdcs_state/local_cycles.json"); rule = g["declared_budgets"]["rule_of_the_accepted_gates_s"]
    A("## What is not done, and what is written and not verified"); A("")
    A("1. No record of the extension exists and nothing is released. `run` and `resume` have not run on the queue of phase base. The launch gate, the preflight of a resume and the admission are witnessed on stand-in blocks, on the ledger of the benchmark of the completed study "
      "and on one compressed block of two records that was interrupted and resumed.")
    A("2. The report has run on fixture records and on the accepted archives of the completed study. `--report` on records of the extension, the diagnostics table on full-length archives and `extension_recompute.py report` are written and not run.")
    A("3. The conditions of the handoff are exercised on stand-in ledgers and on harmless commands. The admission command of the sweep has not run on a production block (its readiness note says so), so its duration is not measured; the gate allows it "
      f"{adm_h:g} h (`ADMISSION_TIMEOUT_S`). In report mode that command takes no block folder: the gate reads the ledger of the folder given as `--sweep-block`, and it cannot tell whether the command admitted that same folder.")
    missing = [f for f in ("arm_readiness_build.py", "phase_close_arm.py", "phase_release_note.py", "confirmation_estimates.py") if not os.path.isfile(os.path.join(HERE, f))]
    A("4. For the time after the baselines have run: " + (", ".join(code(f) for f in closure) + " are the scripts of the completed study with declared diffs; the first two are written and have not run, since no baseline of the extension exists, and the third has run for phase base and not for phase arm. " if closure else "")
      + "Not written for the extension, by the names of the completed study: " + ", ".join(code(f) for f in missing) + " (the readiness note of phase arm, the closure of phase arm, the launch record of an attempt, and the note of the estimates).")
    A("5. No handoff wrapper is written. The gate is one command; chained with `&&` after the background command of the sweep, it runs when the sweep launcher has exited with status 0, and it starts nothing when a condition fails. "
      "Such a chain has not run, and arming it is not part of this preparation.")
    A("6. Verified backups of the outputs, which the specification asks for, are not prepared for the extension. Figures are not prepared.")
    A("7. No release audit exists, so the gate has run as a rehearsal with a stand-in audit. Its functions that are unchanged from the gate of the completed study (`git_reads`, `ledger_facts`, `scratch_entries`) were witnessed there and not again.")
    A("8. The cost of a record at the lowered state is not measured: the record estimate comes from two native records of the benchmark, as it did for the other tonic states of the completed study.")
    A("9. What the note of the completed study lists as not verified for the launcher stands: an interrupt with two workers running, a termination of the launcher by SIGTERM or SIGKILL, which closes no block, and a loss of power.")
    A("10. `todo.md`, `STATUS.md` and the root `README.md` of the repository are not updated, and nothing is written into a folder of Kaiti or of an earlier block: the brief reserves them."); A("")
    # ---- decisions
    A("## Decisions taken where the specification and the brief are silent, each with a recommendation"); A("")
    A(f"1. Block name. The extension has its own block name, `tdcslow` (constant `BLOCK` of `r1_tdcslow.py`): cases carry `block: fit_tdcslow` and identifiers of the form `{q[0]['id']}`. Alternative: the block name of the completed study with the new state label. "
      "Recommended: keep the new name. The pinned report then refuses a phase of the extension presented as a phase of the completed study, and conversely.")
    A("2. Form of the derivation. The launcher and the witness script are copies with patches, and the worker is not derived. The frozen launcher cannot be reconfigured by assignment alone: it writes its own file name into the launch command of the manifest, "
      "takes its own file hash as the launcher hash, and holds the tonic offset of the fixture as a literal. Recommended: accept; the identity check shows the unchanged functions by syntax tree.")
    A(f"3. {len(man['sources'])} bound sources (`SOURCES`), and `report_pins` naming the pinned report alone, because its `admit_phase` requires exactly that map. The report of the extension is bound through the sources of the manifest and requires that binding itself. Recommended: accept.")
    A(f"4. Specification notes of a case (`SPEC_NOTES`): the {len(man['spec_notes']) - 1} notes of the long-record block and `{spec['file']}`. Recommended: keep.")
    A(f"5. Gates. The record estimate ({g['est_record_s']:.3f} s) and the free disk per running record are carried from the accepted gates; the elapsed budgets are the declared {bud['phase_ceiling_s']['base']:.0f} s and {bud['phase_ceiling_s']['arm']:.0f} s (`PHASE_CEILING_S`), "
      f"above the rule of the accepted gates ({rule['base']:.0f} s and {rule['arm']:.0f} s). No record starts when less than one record estimate of the budget remains. Recommended: accept.")
    A(f"6. Evidence rerun on the derived sources, with the tonic offset of the witness cases at {ck['witness_schedule']['tonic_mv']:+g} mV-equivalent (`MV` of `r1_tdcslow_check.py`). Alternative: carry the evidence of the completed study forward under equal worker pins. "
      "Recommended: as done, following the completed study, which reran its evidence when only its launcher changed.")
    A(f"7. Fixture keys {fix_keys[0]} and {fix_keys[1]}, as in the completed study, and none of the {len(cfg['keys'])} keys: compressed records on those keys would show the lowered state on those initial vectors before a release. Recommended: keep.")
    A("8. Endpoints. The mean-window FC and whole-network FC interactions of the completed report are not endpoints of the extension, because the specification's list of secondary outputs does not name them. Recommended: leave them out; they can be added from the same archives without a new record.")
    A("9. Secondary outputs. \"Incoming activity\" is read as the delivered input of the target (archive field `delivered_mean`), its difference from the tonic input of the result (the incoming mean) and the position relative to the isolated lower Hopf input; "
      "\"both archived effective-frequency estimators\" as `car_f` and `car_f_slope` of the target and `inc_f` and `inc_f_slope` of its input, each where its status is 0. Recommended: confirm or correct the reading.")
    A("10. One worker for both operands. The report refuses when the worker pins of the extension differ from those of the completed study (`require_paired`). Recommended: keep.")
    A("11. Collisions at launch. The launch gate of the launcher checks identifiers and folders at every attempt (`identity_problems` in `launch_problems`); the reuse of the keys is checked at `config` and `plan`, where the completed study checked key use. Recommended: accept.")
    A("12. A stop in the sweep. The gate refuses when any block of the sweep ledger carries a stop, also when a later attempt completed the sweep. Alternative: the last block alone, as the admission rule. Recommended: the strict rule for a handoff without a person present.")
    A("13. The handoff conditions are required for every gate call of phase base and cannot be waived by an option. If the baselines are to launch without a sweep, the gate changes under review. Recommended: keep.")
    A("14. `plan` can still be written again after a ledger exists, as in the completed study (its open decision 2). The gate binds the manifest hash. Recommended: no second `plan base` after the review.")
    A("15. The functions of the benchmark and of the production gates from a benchmark remain in the derived launcher, used by its witnesses on stand-in folders; their commands are removed. Recommended: accept.")
    A("16. Open lid. The gate refuses with a closed lid or an unreadable lid state, which the gate of the completed study did not read; the timed launch of the sweep does. Alternative: record the state without a condition. Recommended: keep the condition for launches without a person present.")
    A(f"17. Time allowed to the admission command of the sweep: {adm_h:g} h (`ADMISSION_TIMEOUT_S` of the gate), a bound without a measurement behind it; the gate fails closed when the command has not ended by then. Recommended: replace it by a measured value once the admission "
      "of the sweep has run on its fixture or its production block.")
    A("18. Output of the admission command. The gate gives the command an output file in a temporary folder outside the repository, keeps its size and hash and removes it, so that no value of the sweep enters a file of this block. A record of the admission of the sweep "
      "is written when the sweep block runs the same command for itself; this gate writes none. Recommended: keep.")
    A(f"19. Original-tonic records in the fixture. The fixture runs {len(origin)} records at the original tonic input beside the {len(lowered)} at the lowered state, on its two keys, so that the report of the extension is witnessed on both operands from records of one worker. "
      "Recommended: keep."); A("")
    # ---- observations
    A("## Observations on the completed study, the brief and the specification"); A("")
    A(f"1. Two values of the conversion factor. `notes/2026-11-28_klaus_tdcs_state/local_cycles.json` holds `input_shift_per_mv` = {lc['input_shift_per_mv']!r}, which the brief quotes; the worker's rule gives {abs(st['dp_per_s'])!r}, one unit in the last place above it, "
      f"and the specification writes the worker's value. The worker's value governs every case. The tonic input {st['tonic_input_per_s']!r} is the same floating-point number under both.")
    A("2. The frozen witness script forms the identifier of its accepted-worker record from the literal block name of the completed study. Under another block name the two records of that witness would share one identifier; the derived script forms it from the block name of the module.")
    A(f"3. {messages} messages of the frozen launcher tell the operator to run the witness script or the fixture of the completed study, which rebuild its witness scratch. In the derived launcher they name the derived commands.")
    A("4. `key_use` decides whether a folder belongs to the block by a string prefix, so that a folder whose name extends the name of an own folder counts as own. The function is unchanged in the derived launcher; `identity_problems` uses path containment.")
    A(f"5. The specification gives the record allowance as 3744 s; the accepted gates hold {g['est_record_s']!r} s, which is the value carried.")
    A(f"6. The lowered state lies nominally {abs(st['nominal_reference_distance_mv']):.3f} mV-equivalent below the isolated lower Hopf input, where the original state lay {scfg['states'][0]['nominal_reference_distance_mv']:.3f} mV-equivalent above it. "
      f"All {len(ck['checks'])} witnesses of the worker pass at the lowered state on their compressed schedules.")
    plan_src = {}
    for f_ in ("r1_tdcslong_run.py", "r1_tdcslow_run.py"):                    # the order of two statements of plan_main, read from both launchers
        t_ = open(os.path.join(ROOT, PING, f_)).read(); b_ = t_[t_.index("\ndef plan_main("):]; b_ = b_[:b_.index("\ndef ", 1)]; plan_src[f_] = (b_.index("os.makedirs(D, exist_ok=True)"), b_.index("phase_cases(phase"))
    assert all(a_ < c_ for a_, c_ in plan_src.values())
    A("7. `plan` creates the folder of its phase before it rebuilds the cases (`plan_main`, by the order of its statements in the frozen launcher and in the derived one), and `phase_cases` refuses phase arm while a baseline is not accepted. "
      "`plan arm` before the baselines are admitted would therefore leave an empty folder `arm/` and no plan; it belongs after `phase_close.py base`. It has not run."); A("")
    return out, dict(cfg=cfg, fz=fz, T=T, rh=rh, failing=failing, held=held)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--draft"] and len(sys.argv) == 3:                     # a draft before the freeze, written where the argument says and never beside this script
        lines, ctx = main(draft=True); open(sys.argv[2], "w").write("DRAFT, NOT FROZEN\n\n" + "\n".join(lines) + "\n"); print("written draft", sys.argv[2], len(lines), "lines"); sys.exit(0)
    lines, ctx = main(); open(os.path.join(HERE, "READINESS.md"), "w").write("\n".join(lines) + "\n"); print("written READINESS.md", len(lines), "lines")
