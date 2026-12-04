"""Write READINESS_confirmation.md, the readiness report of phase base for Kaiti's release decision.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcslong/readiness_build.py

Every hash, count, time and measured value of the report is read here from the files that the report names, from git, or from the
system clock; the sentences are typed below. The script imports no simulation module and writes only the report.
"""
import ast, hashlib, json, os, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); BASE = "5e5220b"; FROZEN_AT = "ea6cfc5"; REVIEWED = "1b58610"; REVIEW = "notes/2026-11-29_kaiti_tdcs_confirmation"
sha = lambda p: hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest(); J = lambda p: json.load(open(os.path.join(ROOT, p)))
git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout
D = "notes/2026-11-28_klaus_tdcslong"; P = "manuscript/code/ping"; SOURCES = [f"{P}/r1_tdcslong.py", f"{P}/r1_tdcslong_check.py", f"{P}/r1_tdcslong_run.py", f"{P}/r1_tdcslong_report.py"]; LAUNCHER = SOURCES[2]
FROZEN = [f"{D}/{x}" for x in ("bench", "gates.json", "bench_gate.py", "bench_gate_witness.py", "bench_gate_witness.json", "bench_gate.json", "bench_close.py", "bench_close.md", "bench_release_note.py", "RELEASE_bench.md",
                                "superseded_fe87584", "superseded_655ded6")]
INV = "notes/2026-10-23_klaus_backup/incremental_2026-11-29_tdcslong_bench_{}ef92f93_inventory.json"


def top_level(src):
    return {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.ClassDef))}


def main():
    head = git("rev-parse", "--short", "HEAD").strip(); now = time.strftime("%Y-%m-%d %H:%M:%S %Z"); short = lambda h: f"`{h[:12]}…`"; n = lambda v: f"{v:,}".replace(",", " ")
    stat = [ln.strip() for ln in git("diff", "--stat", f"{BASE}..HEAD", "--", *SOURCES).splitlines() if ln.strip()]; under = git("diff", "--name-only", f"{BASE}..HEAD", "--", "manuscript").split()
    old = top_level(git("show", f"{BASE}:{LAUNCHER}")); new = top_level(open(os.path.join(ROOT, LAUNCHER)).read()); changed = sorted(k for k in old if k in new and old[k] != new[k]); added = sorted(set(new) - set(old)); removed = sorted(set(old) - set(new))
    same = [k for k in old if k in new and old[k] == new[k]]; core = ("run_main", "attempt_lineage", "admit_block", "launch_problems", "accept", "attempt_budget"); assert all(k in same for k in core) and under == [LAUNCHER]
    same_file = {f: git("rev-parse", f"{BASE}:{f}").strip() == git("rev-parse", f"HEAD:{f}").strip() for f in SOURCES}; assert [f for f, v in same_file.items() if not v] == [LAUNCHER]
    frozen_committed = git("diff", "--stat", f"{FROZEN_AT}..HEAD", "--", *FROZEN).strip(); frozen_tree = git("diff", "--stat", FROZEN_AT, "--", *FROZEN).strip(); fc = J(f"{D}/frozen_check.json")
    assert not frozen_committed and not frozen_tree
    man = J(f"{D}/base/manifest.json"); g = J(f"{D}/gates.json"); b = J(f"{D}/bench/benchmark.json"); m = b["measured"]; pv = man["gates_provenance"]; src_now = {f: sha(f) for f in SOURCES}
    ev = {nm: J(f"{D}/{nm}.json") for nm in ("checks", "run_witnesses", "report_witness", "fixture")}; ev_ok = {nm: bool(d.get("pass_all") is True and d.get("sources") == src_now) for nm, d in ev.items()}
    assert man["sources"] == src_now and man["queue_sha256"] == sha(f"{D}/base/queue.json") and man["gates_sha256"] == sha(f"{D}/gates.json") and g["basis"]["sha256"] == sha(f"{D}/bench/benchmark.json") and all(ev_ok.values())
    wall = max(m["record_wall_s"].values()); recs = len(man["ids"]); workers = man["runtime"]["workers"]; guards = man["runtime"]["guards"]; forecast = recs / workers * wall + guards["stagger_s"]; budget = guards["block_ceiling_s"]
    out_gb = (max(m["archive_bytes"].values()) + max(m["demod_bytes"].values())) / 1e9; ch = J(INV.format("chains_")); bo = J(INV.format(""))
    w = J(f"{D}/phase_gate_witness.json"); assert w["pass_all"] and w["gate_sha256"] == sha(f"{D}/phase_gate.py") and w["helpers_sha256"] == sha(f"{D}/bench_gate.py")
    rh = {k: J(f"{D}/phase_gate_{k}_rehearsal.json") for k in ("base_run", "base_resume", "arm_run")}; r = rh["base_run"]; fails = lambda x: [k for k, v in x["conditions"].items() if v is not True]
    assert all(x["rehearsal"] and x["gate_sha256"] == sha(f"{D}/phase_gate.py") for x in rh.values()) and r["launch_problems"] == [] and r["queue_sha256"] == man["queue_sha256"] and r["manifest_sha256"] == sha(f"{D}/base/manifest.json")
    assert "AC Power" in r["power"]; ks = J(f"{D}/key_search.json"); rw = J(f"{D}/run_witnesses.json")["resume_preflight"]; ow = J(f"{D}/superseded_5e5220b/new_witnesses_on_5e5220b.json"); cr = J(f"{D}/fixture.json")["coordinator_resume"]
    assert ks["pass_"] and ks["uses"] == 0 and not ks["use"] and not ks["history"]["paths_with_ic_key"] and not any(ks["launcher"]["used_elsewhere"].values()) and rw["pass_"] and cr["pass_"] and ow["pass_on_the_current_launcher"]
    assert sha(f"{D}/confirmation_config.json") == sha(f"{D}/superseded_5e5220b/confirmation_config.json") == man["confirmation_config_sha256"] and cr["admitted"]["problems"] == [] and cr["resume"]["exit_code"] == 0
    kc = r["kept_chains"]; assert sum(c["files"] for c in kc.values()) == ch["files"] and sum(c["bytes"] for c in kc.values()) == ch["bytes"] and all(c["n_missing"] == c["n_additional"] == c["n_other_size"] == 0 for c in kc.values())
    lf = open(os.path.join(HERE, "launch_form_check.txt")).read().splitlines(); pid, ppid, pgid, _, tty = lf[0].split()[:5]; par = lf[2].split(); assert tty == "??" and pid == pgid and par[0] == ppid and par[-1] == "claude"
    gate_commit = git("log", "-1", "--format=%h", "--", f"{D}/phase_gate.py").strip(); prep_commit = git("log", "-1", "--format=%h", "--", f"{D}/README.md").strip()
    old_gate = f"{D}/superseded_gate_33a4339"; repair = [ln.split("\t") for ln in git("diff", "--name-status", f"{REVIEWED}..HEAD", "--", D, "manuscript").splitlines() if ln.strip()]
    kept = [f"{P}", f"{D}/base", f"{D}/bench", f"{D}/confirmation_config.json", f"{D}/gates.json", f"{D}/gates_benchmark.json", f"{D}/bench_gate.py", f"{D}/checks.json", f"{D}/run_witnesses.json", f"{D}/report_witness.json", f"{D}/fixture.json",
            f"{D}/README.md", f"{D}/key_search.json", f"{D}/base_gate_check.json", f"{D}/frozen_check.json"]
    assert not git("diff", "--stat", REVIEWED, "--", *kept).strip() and not [x for x in git("status", "--short", "--", *kept).splitlines() if x.strip() and "bench/" not in x]
    changed_here = sorted(x[-1][len(D) + 1:] for x in repair if not x[-1].startswith(old_gate) and x[-1] not in (f"{D}/READINESS_confirmation.md", f"{D}/readiness_build.py")); copies = sorted(x[-1] for x in repair if x[-1].startswith(old_gate))
    assert all(x[-1].startswith(D) for x in repair) and all(x[0] == "A" for x in repair if x[-1].startswith(old_gate)) and sha(f"{old_gate}/phase_gate.py") == J(f"{REVIEW}/gate_checks.json")["sources"][f"{D}/phase_gate.py"]
    k = w["kinds"]; gh = w["git_history"]; hist = [x for x in w["rows"] if x["group"] == "git history"]; assert all(x["pass_"] for x in hist) and gh["preflight_source_sha256"] == src_now[LAUNCHER] and sum(k.values()) == w["n"]
    refusals = [x["name"][len("refuses: "):] for x in hist if x["name"].startswith("refuses: ")]; passing = [x["name"][len("passes: "):] for x in hist if x["name"].startswith("passes: ")]
    rr = rh["base_resume"]; assert rr["conditions"]["authorization_is_a_commit"] and rr["conditions"]["authorization_follows_the_release"] and rr["conditions"]["audit_is_in_the_authorization_commit"] and rr["authorization_commit"]
    review_commit = git("log", "-1", "--format=%h", "--", f"{REVIEW}/gate_review.md").strip(); decision_commit = git("log", "-1", "--format=%h", "--", f"{REVIEW}/DECISION.md").strip()
    rows = [(f, sha(f)) for f in SOURCES + [f"{P}/r1_tdcsdose_run.py", f"{D}/confirmation_config.json", f"{D}/base/queue.json", f"{D}/base/manifest.json", f"{D}/gates.json", f"{D}/bench/benchmark.json", f"{D}/phase_gate.py",
                                           f"{D}/bench_gate.py", f"{D}/phase_gate_witness.py", f"{D}/phase_gate_witness.json", INV.format("chains_")]]
    held = [k for k, v in r["conditions"].items() if v is True]
    out = [
        "# Phase base is prepared for a release: the gate binds a resume to a separate authorization commit, and the launcher, the queue, the configuration and the evidence of the reviewed state are unchanged", "",
        f"Klaus, {now}, on the tree of commit {head}. Readiness report for Kaiti's release decision on phase `base`, the {recs} zero-field records of the confirmation. It replaces the report of {REVIEWED}, which is kept with the first "
        f"gate in `superseded_gate_33a4339/`, after her gate review ({review_commit}) and decision ({decision_commit}). The launcher change, its witnesses, the key search and the plan were made by a delegated agent of this session and are "
        f"described in `README.md` of this folder (commit {prep_commit}); the gate and its repair are mine. Nothing is released and nothing has been launched. Every number here is read by `readiness_build.py` from the files named.", "",
        "## The audit of a resume is bound to its own commit, and a Git history shows that the sequence can occur", "",
        "The first gate required every audit to lie in the release commit. An audit that names the SHA-256 of a stopped ledger cannot, because the ledger did not exist when the release was committed; my mocked rows gave a matching blob "
        "for such an audit and so tested the conditions without showing that the history was possible. The repaired gate keeps a first launch bound to the release commit and gives a continuation attempt a second commit: "
        "`resume <phase> <release> <queue-sha256> <audit> --authorization-commit <commit>`. It resolves that commit, requires the release commit to be its ancestor and another commit, requires the audit on disk to be the blob of its "
        "path in that commit, and records both commits. The release, the queue, the manifest, the sources, the reviewed ledger hash, the next attempt and the cumulative budget are bound as before, and the authorization commit is not "
        "written into its audit. A first launch with an authorization commit and a resume without one are refused as unusable calls.", "",
        f"The witness now builds a real history with Git in a temporary repository: release commit `{gh['release_commit'][:12]}` with the audit of the first launch, a synthetic ledger of attempt 1 under that release with one record accepted "
        f"and one stopped, and authorization commit `{gh['authorization_commit'][:12]}` with a second audit that names attempt 2 and that ledger. The gate's own `git_reads` and `ledger_facts` run on it, with "
        + ", ".join(f"`{x}`" for x in gh["preflight_functions"]) + f" of the launcher (`{gh['preflight_source_sha256'][:12]}…`) taken from its source and executed without importing a simulation module. {len(passing)} rows pass: "
        + "; ".join(passing) + f". {len(refusals)} rows refuse: " + "; ".join(refusals) + ". The ledgers are synthetic and no record is computed. One behavior to note: a later commit that still carries the same audit unchanged also "
        "binds it, since the binding is to content in a commit; the recorded authorization commit is then the one I pass, which will be the commit of her review.", "",
        f"Confined diff, `git diff --name-status {REVIEWED}..HEAD` over this folder and `manuscript/`: changed or added outside the preserved copies: " + ", ".join(f"`{x}`" for x in changed_here) + f"; added as preserved copies: {len(copies)} files "
        f"in `superseded_gate_33a4339/`, each equal to its blob at 33a4339 or {REVIEWED}; this report and its builder are regenerated in the commit that follows. Unchanged since {REVIEWED}, in the commits and in the work tree: everything under "
        "`manuscript/`, `base/`, `bench/`, the configuration, both gates files, `bench_gate.py`, the four evidence files of the launch gate, the preparation note and its key search. `phase_release_note.py` is the generator of the launch "
        "record, not part of the gate; it follows the new record and names both commits.", "",
        "## The change since 5e5220b is confined to the launcher", "",
        f"`git diff --stat {BASE}..HEAD` over the four sources gives `{stat[0]}`, `{stat[-1]}`. Under `manuscript/` the only file that differs is `{under[0]}`. The worker, the check script and the report are the blobs of {BASE}. "
        f"By syntax tree, {len(same)} of the {len(old)} top-level functions and classes that the launcher had at {BASE} are identical now, among them " + ", ".join(f"`{k}`" for k in core) + f". Changed: " + ", ".join(f"`{k}`" for k in changed)
        + f". Added: " + ", ".join(f"`{k}`" for k in added) + f". Removed: {len(removed)}. The note of the preparation counts methods and nested functions as well and so gives other totals.", "",
        "## The files that a release would bind have these hashes", "", "| File | SHA-256 |", "|---|---|"] + [f"| `{f}` | `{h}` |" for f, h in rows] + ["",
        "## The launch evidence names the current sources, and the benchmark evidence is untouched", "",
        "`checks.json`, `run_witnesses.json`, `report_witness.json` and `fixture.json` each carry pass_all true and the four current source hashes, read here from the four files. The launcher's own gate, "
        f"`launch_problems` on the manifest and queue of phase base, returned {r['launch_problems']} in the rehearsal of {r['time']}. `git diff --stat {FROZEN_AT}` over the benchmark folder, `gates.json`, the benchmark gate with its witnesses and "
        f"notes, and the two older superseded folders is empty both up to HEAD and up to the work tree. The agent's `frozen_check.json` "
        f"({fc['created']}) reports pass_all {fc['pass_all']} over {fc['frozen_files_on_disk']} frozen files. I did not run the fixture, the check script or the launcher and report witnesses again; I read their verdicts and bindings.", "",
        "## The preparation records a witnessed resume preflight, unused keys and an unchanged configuration", "",
        f"These are results of the agent that I read from its files and did not run again. Resume preflight (`run_witnesses.json`, entry `resume_preflight`): {ow['rows_of_the_current_run']} rows pass on the current launcher, and "
        f"{len(ow['rows_failing'])} of the same {ow['rows']} rows fail on the launcher of {ow['commit']} (`superseded_5e5220b/new_witnesses_on_5e5220b.json`). Interrupted block (`fixture.json`, entry `coordinator_resume`): the first "
        f"attempt was interrupted with {cr['first_attempt']['intervals_committed_at_the_interrupt']} intervals of the second record committed and closed by the coordinator; the resume ran as attempt {cr['resume']['attempt']} and "
        f"returned {cr['resume']['exit_code']}; `admit_block` admits the block with {cr['admitted']['attempts']} attempts and no problem. Keys {ks['keys'][0]} to {ks['keys'][-1]} (`key_search.json`, {ks['created']}): "
        f"{n(ks['files']['walked'])} files of the work tree searched, {ks['uses']} uses, {len(ks['history']['paths_with_ic_key'])} paths in the history, and an empty `key_use` of the launcher for each key. Configuration: "
        f"`confirmation_config.json` equals the file of 5e5220b byte for byte and is the one that the manifest names.", "",
        "## The gates are measurements of the benchmark, carried forward under equal worker pins", "",
        f"The manifest of phase base carries the gates of `gates.json`: {g['est_record_s']:.0f} s as the estimate of one record, which is {g['margins']['time']} times the larger measured wall time of {wall:.0f} s; {g['min_free_gb']:.0f} GB of free "
        f"disk per running record; and an elapsed budget of {budget:.0f} s ({budget / 3600:.1f} h) for the {recs} records, cumulative over the attempts of a release. Guards: {workers} workers, {guards['stagger_s']:.0f}-s stagger, "
        f"{guards['rss_ceiling_gb']:.0f} GB per worker and {guards['rss_sum_ceiling_gb']:.0f} GB combined, memory level {guards['memory_level_second_start']} for a second start and {guards['memory_level_runtime']} at run time. "
        f"The benchmark of release {pv['benchmark_release']} ran under the launcher {short(pv['benchmark_sources'][LAUNCHER])}; the plan was written under {short(src_now[LAUNCHER])}; worker pins equal: {pv['worker_pins_equal']} "
        f"({len(man['pins'])} pins); carried_forward: {pv['carried_forward']}. No benchmark has run under the current launcher. A linear forecast from the two native records is {recs // workers} x {wall:.0f} s plus the stagger, "
        f"{forecast:.0f} s ({forecast / 3600:.1f} h). The cost of a record at T1 and T2 is not measured. One record published {out_gb:.2f} GB (archive and all-parcel export), so the phase adds about {out_gb * recs:.0f} GB of outputs.", "",
        "## Both kept chains are backed up and verified, and they are unchanged in the scratch root", "",
        f"Chains: {n(ch['files'])} files, {n(ch['bytes'])} bytes, {n(ch['verified_ok'])} verified and {ch['verified_failed']} failed ({ch['created']}). Benchmark outputs: {bo['files']} files, {n(bo['bytes'])} bytes, {bo['verified_ok']} "
        f"verified and {bo['verified_failed']} failed ({bo['created']}). Both are local copies in the Dropbox-synced backup folder; cloud synchronization is not claimed. The rehearsal compared the two chain folders with the inventory by "
        "path and size: " + ", ".join(f"{c['files']} of {c['inventory_files']} files" for c in kc.values()) + ", none missing, additional or of another size. They were not hashed again.", "",
        "## The pre-launch gate serves a first launch and a continuation attempt of both phases", "",
        f"`phase_gate.py` ({short(sha(f'{D}/phase_gate.py'))}, commit {gate_commit}) imports the helpers of the benchmark gate unchanged and binds that file by its SHA-256. A first launch of phase base has {len(r['conditions'])} conditions "
        f"and a continuation attempt {len(rr['conditions'])}. Beyond the benchmark gate a first launch requires that the audit file lies in the tree of the release commit as it stands on disk and that no authorization commit is given; "
        "that the pins hold this gate and the manifest; that the phase folder holds no ledger; that every entry of the scratch root is a kept chain of the benchmark, equal to its backup inventory by path and size, or is named in the "
        "audit; and that the release is named by an abbreviation of its commit. A continuation attempt requires the authorization commit as described above, a ledger without a problem of the preflight, every earlier `block_open` row "
        "opened under the current manifest, queue hash, phase, pins, sources and coordinator, and an audit that names the attempt and the SHA-256 of the reviewed ledger; the folder of a record not yet accepted is then allowed in the "
        "scratch root. Phase arm further requires the admission of the baseline block by `admit_block` and the pins of its ledger and manifest.", "",
        f"Witnesses (`phase_gate_witness.json`): {w['n']} rows, {w['passed']} pass. Mocked: {k['valid']} valid cases, {k['faults']} faults that each refuse on exactly the conditions listed for them, {k['controls']} controls and "
        f"{k['helper_rows']} rows of the helpers. Git history: {k['git_history_passes']} passing, {k['git_history_refusals']} refusing and {k['git_history_facts']} facts. Rehearsals on the real folders, with the benchmark audit as a stand-in "
        f"and an exit status that forbids a chained launch: a first launch of phase base ({r['time']}) fails on " + ", ".join(f"`{x}`" for x in fails(r)) + f" and holds the other {len(held)} conditions; a continuation attempt of phase "
        f"base with HEAD as the authorization commit holds the three conditions of the authorization and fails on {len(fails(rr))} others, among them `ledger_resumable` and `resume_authorized`, since no ledger exists; a first launch of phase arm, which is not planned, fails on {len(fails(rh['arm_run']))} conditions and records {len(rh['arm_run']['launcher_read_errors'])} failed reads without "
        f"raising. Machine at the rehearsal: memory level {r['memory_level']} (required {r['memory_level_required']}), {r['free_gb']} GB free (required {r['free_gb_required']:.0f}), mains power.", "",
        "## What the release audit must carry for the gate to pass", "",
        f"- `pass_all` exactly true, `queue_sha256` equal to `{man['queue_sha256']}`, and `release_pins` that equal the files on disk.",
        f"- Among the pins: `{D}/base/manifest.json` and `{D}/phase_gate.py`, with the hashes of the table.",
        "- For the first launch: the audit file committed in the release commit, unchanged on disk since, without `resume_attempt` and `ledger_sha256`. The release is passed to the gate and the launcher as the abbreviated commit name.",
        "- For a continuation attempt: a later commit that carries the audit of the review, passed as `--authorization-commit`; in that audit `resume_attempt` equal to the attempts in the ledger plus one and `ledger_sha256` of the ledger "
        "as reviewed; pins that equal the files on disk at that time. The release argument stays the release of the first launch.",
        "- Optional `scratch_exceptions`: a list of names in the scratch root that the review accepts.",
        "- I will not edit, regenerate or commit over a pinned file between the audit and the launch; this report and the rehearsal records are committed before I ask for the release.", "",
        "## Launch after a release", "",
        f"I move the fixture permission of this folder to my scratch folder, wait for the checked process listing to show no worker, and run from `manuscript/code/ping`, as one background command: "
        f"`../.venv/bin/python ../../../{D}/phase_gate.py run base <release> {man['queue_sha256'][:12]}… <audit> && caffeinate -i ../.venv/bin/python r1_tdcslong_run.py run base <release> {man['queue_sha256'][:12]}…`, "
        "with the launcher's output in `base/logs/`. The launch record is generated from the gate record and the ledger. At the closure of phase base: the admission of the block by `admit_block` of the launcher and by `admit_phase` of the "
        "pinned report script, a closure note, a verified backup and one report; the pinned report itself needs all 72 records and follows phase arm. A stop is reported and is not resumed without her review; a resume passes the same "
        "gate under the same release, with the commit of her review as the authorization commit, and does not renew the budget.", "",
        "## The operating choices are decided", "",
        f"Kaiti's `DECISION.md` ({decision_commit}) accepts the five points of the earlier report: both kept chains stay in the scratch root and the gate compares them with their inventory by path and size; attempts are numbered from 1; the "
        "gates and their provenance stay in the pinned manifest and the labeled stand-in evidence of the resume witnesses is accepted; the audit pins the gate and the manifest, and a resume audit binds the stopped ledger and the next "
        "attempt under the authorization commit; the launch form is the background command under `caffeinate`. A block left open by an unclean end is preserved and reported and is neither closed nor resumed; I may draft a recovery "
        "procedure with mocked witnesses while production runs, for her review before any use. One point is open: whether the authorization commit must be the commit that last changed the audit, and not any later commit that carries "
        "it. Recommended: keep the binding to content, as she specified it.", "",
        "## Not verified", "",
        "A passing call of this gate, which needs a release. `run` and `resume` on the queue of phase base. A continuation attempt on a real stopped block of the confirmation: the Git history uses synthetic ledgers, and the live reads "
        "of a resume have run only as a rehearsal without a ledger. The gate of phase arm on admitted baselines; I rehearse it on the real folders before I ask for the arm release. An interrupt with two workers running. The cost of a record at T1 and T2. The report on the 72-record design. Cloud synchronization of the backups.", ""]
    open(os.path.join(HERE, "READINESS_confirmation.md"), "w").write("\n".join(out)); print(f"wrote READINESS_confirmation.md at {now} on {head}: {sum(len(x.split()) for x in out)} words")


if __name__ == "__main__":
    main()
