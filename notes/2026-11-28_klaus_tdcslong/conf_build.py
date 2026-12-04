"""Writes README.md of the confirmation preparation from the files of this folder, after verifying the freeze: the four sources, the four
evidence files of the launch gate and the plan of phase base must name one set of source hashes and worker pins; the plan must carry
the configuration, the gates and their provenance; the key search, the witnesses on the launcher of commit 5e5220b, the array
comparison, the read-only evaluation of the launch gate and the check of the frozen benchmark evidence must have passed on these
files; and a superseded hash of a source may stand, outside the superseded folders, only in the unchanged evidence of the benchmark,
in the provenance of the gates, and in the files of the preparation at 5e5220b that were left as they are. No simulation module is
imported. Every number of the note is read or computed here; the time is the argument:

    cd manuscript/code/ping && ../.venv/bin/python ../../../notes/2026-11-28_klaus_tdcslong/conf_build.py "$(date '+%Y-%m-%d %H:%M:%S %Z')" [draft]
With the second argument draft the note is printed with its freeze problems and nothing is written.
"""
import ast, hashlib, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); CODE = os.path.join(ROOT, "manuscript", "code", "ping"); FOLDER = os.path.relpath(HERE, ROOT); COMMIT = "5e5220b"; BASE = "ea6cfc5"
SOURCES = ("r1_tdcslong.py", "r1_tdcslong_check.py", "r1_tdcslong_run.py", "r1_tdcslong_report.py"); P = "manuscript/code/ping/"; WORKER, CHECKS, LAUNCHER, REPORT = (P + f for f in SOURCES); OLD = "superseded_5e5220b"; KEPT = "superseded_"
ACCEPTANCE = "notes/2026-11-29_kaiti_tdcslong_results/ACCEPTANCE.md"; RELEASE_REVIEW = "notes/2026-11-29_kaiti_tdcslong_review/RELEASE_REVIEW.md"; NUMERICAL = "notes/2026-11-28_kaiti_tdcslong_review/repair/numerical_checks.py"
FROZEN_DIRS = ("bench", "superseded_fe87584", "superseded_655ded6"); FROZEN_FILES = ("gates.json", "bench_gate.py", "bench_gate_witness.py", "bench_gate_witness.json", "bench_gate.json", "bench_close.py", "bench_close.md", "bench_release_note.py", "RELEASE_bench.md")
PROVENANCE = ("base/manifest.json", "base_gate_check.json", "run_witnesses.json")      # files that carry the sources of the benchmark as the provenance of the gates
SCRIPT = "notes/2026-11-28_kaiti_tdcslong_review/repair/admission_checks.py"; PROSE_FILES = ("notes/2026-11-28_kaiti_tdcslong_review/REVIEW.md", "notes/2026-11-28_klaus_tdcs_design/README.md", "notes/2026-11-29_kaiti_tdcslong_results/ACCEPTANCE.md")   # the files outside this folder that name the keys without using them
LEFT = ("arrays_vs_655ded6.json",)                                              # evidence of the preparation at 5e5220b that this preparation left as it is; its copy lies in the superseded folder
ROLE = {"r1_tdcslong.py": "worker", "r1_tdcslong_check.py": "in-process witnesses", "r1_tdcslong_run.py": "launcher: configuration, plan, gates, launch and resume, admission, fixture", "r1_tdcslong_report.py": "analysis-only admission and report"}
UNCHANGED_NAMED = ("run_main", "attempt_lineage", "admit_block", "record_binding", "launch_problems", "evidence_problems", "accept", "attempt_budget", "budget_spent", "production_gates", "load_gates", "manifest", "phase_cases", "build_config", "key_use", "start_row", "done_row",
                   "target_reference", "compare_twins", "compare_chains", "bench_resources", "bench_report_main")
EVIDENCE = (("fixture.json", "time_fixture.txt", "`r1_tdcslong_run.py fixture`"), ("checks.json", "time_check.txt", "`r1_tdcslong_check.py check`"), ("report_witness.json", "time_report_witness.txt", "`r1_tdcslong_report.py --witness`"),
            ("run_witnesses.json", "time_run_witness.txt", "`r1_tdcslong_run.py witness`, second pass"), (OLD + "/new_witnesses_on_5e5220b.json", "time_old_behavior_5e5220b.txt", "`old_behavior_5e5220b.py`"), ("arrays_vs_5e5220b.json", "time_arrays_vs_5e5220b.txt", "`arrays_vs_5e5220b.py`"),
            ("key_search.json", "time_key_search.txt", "`key_search.py`"), ("base/manifest.json", "time_plan_base.txt", "`r1_tdcslong_run.py plan base <configuration SHA-256>`"), ("base_gate_check.json", "time_base_gate_check.txt", "`base_gate_check.py`"),
            ("frozen_check.json", "time_frozen_check.txt", "`frozen_check.py`"))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def J(name):
    return json.load(open(os.path.join(HERE, name)))


def git(*a):
    return subprocess.run(["git"] + list(a), cwd=ROOT, capture_output=True, text=True, check=True).stdout


def timefile(name):
    """Wall seconds and peak resident bytes from a saved `/usr/bin/time -l` summary."""
    t = open(os.path.join(HERE, name)).read(); return float(re.search(r"([0-9.]+) real", t).group(1)), int(re.search(r"(\d+)\s+maximum resident set size", t).group(1))


def functions(text):
    """{name: (syntax tree with docstring, syntax tree without docstring)} of the functions and methods of a source text."""
    out = {}
    for n in ast.parse(text).body:
        for name, f in ([(n.name, n)] if isinstance(n, ast.FunctionDef) else [(n.name + "." + m.name, m) for m in n.body if isinstance(m, ast.FunctionDef)] if isinstance(n, ast.ClassDef) else []):
            doc = bool(f.body and isinstance(f.body[0], ast.Expr) and isinstance(getattr(f.body[0], "value", None), ast.Constant) and isinstance(f.body[0].value.value, str))
            out[name] = (ast.dump(f), ast.dump(f.args) + "".join(ast.dump(x) for x in (f.body[1:] if doc else f.body)))
    return out


def function_changes(commit):
    """The four sources against their versions at a commit: per source, the functions whose statements changed, those whose docstring alone
    changed, those added and removed, and the source lines of the changed and added functions in the current file."""
    out = {}
    for f in SOURCES:
        new_text = open(os.path.join(CODE, f)).read(); old = functions(git("show", f"{commit}:{P}{f}")); new = functions(new_text); span = {}
        for n in ast.parse(new_text).body:
            for name, g in ([(n.name, n)] if isinstance(n, ast.FunctionDef) else [(n.name + "." + m.name, m) for m in n.body if isinstance(m, ast.FunctionDef)] if isinstance(n, ast.ClassDef) else []):
                span[name] = (g.lineno, g.end_lineno)
        out[f] = dict(statements=sorted(k for k in old.keys() & new.keys() if old[k][1] != new[k][1]), docstring=sorted(k for k in old.keys() & new.keys() if old[k][1] == new[k][1] and old[k][0] != new[k][0]), added=sorted(new.keys() - old.keys()),
                      removed=sorted(old.keys() - new.keys()), functions=len(new), identical=sorted(k for k in old.keys() & new.keys() if old[k][0] == new[k][0]), lines=span)
    return out


def numerical_functions():
    """The worker functions that Kaiti's numerical review lists, read from her script, and how many are identical, docstring included, in the worker of the commit and now."""
    tree = ast.parse(open(os.path.join(ROOT, NUMERICAL)).read()); names = next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "numerical")
    old = functions(git("show", f"{COMMIT}:{WORKER}")); new = functions(open(os.path.join(ROOT, WORKER)).read()); return names, sum(1 for k in names if k in old and k in new and old[k][0] == new[k][0])


def superseded_sources():
    """SHA-256 of every committed version of the four sources that differs from the current file, with the commits of the launcher
    version of COMMIT marked, and the hashes of the lists of versions that were never committed (never_committed_versions.txt of the superseded folders)."""
    cur = {sha(os.path.join(CODE, f)) for f in SOURCES}; out = {}
    for f in SOURCES:
        for cm in git("log", "--format=%h", "--", P + f).split():
            b = subprocess.run(["git", "show", f"{cm}:{P}{f}"], cwd=ROOT, capture_output=True)
            if b.returncode == 0:
                h = hashlib.sha256(b.stdout).hexdigest()
                if h not in cur:
                    out.setdefault(h, f)
    lists = sorted(os.path.join(HERE, d, "never_committed_versions.txt") for d in os.listdir(HERE) if d.startswith(KEPT) and os.path.exists(os.path.join(HERE, d, "never_committed_versions.txt")))
    for l in lists:
        for line in open(l).read().splitlines():
            if line.strip() and not line.startswith("#") and "r1_tdcslong" in line and line.split()[0] not in cur:
                out.setdefault(line.split()[0], "never committed")
    return out, [os.path.relpath(l, HERE) for l in lists]


def folder_files():
    """Relative paths of the files of this folder outside the superseded folders, without the allocation flag and compiled files."""
    return sorted(os.path.relpath(os.path.join(dp, f), HERE) for dp, _, fs in os.walk(HERE) for f in fs if f != "FIXTURES_ALLOWED" and "__pycache__" not in dp and not os.path.relpath(os.path.join(dp, f), HERE).split(os.sep)[0].startswith(KEPT))


def is_frozen(rel):
    return rel in FROZEN_FILES or rel.split(os.sep)[0] in FROZEN_DIRS


def rows(d, prefix=""):
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            sub = rows(v, prefix + k + " / ")
            if sub:
                out.update(sub)
            elif "ok" in v:
                out[prefix + k] = bool(v["ok"])
    return out


def main(now, draft=False):
    src = {P + f: sha(os.path.join(CODE, f)) for f in SOURCES}; ck = J("checks.json"); rw = J("report_witness.json"); ru = J("run_witnesses.json"); fx = J("fixture.json"); cfg = J("confirmation_config.json"); man = J("base/manifest.json"); queue = J("base/queue.json")["queue"]
    ks = J("key_search.json"); ow = J(OLD + "/new_witnesses_on_5e5220b.json"); ar = J("arrays_vs_5e5220b.json"); bg = J("base_gate_check.json"); fz = J("frozen_check.json"); gates = J("gates.json"); bench = J("bench/benchmark.json"); gbm = J("gates_benchmark.json"); problems = []
    old_src = J(OLD + "/checks.json")["sources"]; cfg_sha = sha(os.path.join(HERE, "confirmation_config.json")); q_sha = sha(os.path.join(HERE, "base", "queue.json")); m_sha = sha(os.path.join(HERE, "base", "manifest.json")); g_sha = sha(os.path.join(HERE, "gates.json"))
    # ---- freeze
    named = [("checks.json", ck), ("report_witness.json", rw), ("run_witnesses.json", ru), ("fixture.json", fx)]
    problems += [f"{n} names other source hashes" for n, d in named if d.get("sources") != src] + [f"{n} did not pass" for n, d in named if d.get("pass_all") is not True]
    if not (ck["pins"] == fx["pins"] == man["pins"]) or ck["pins"].get(WORKER) != src[WORKER]:
        problems.append("the worker pins of the evidence, of the fixture and of the plan differ from one another or from the worker")
    if ru.get("launcher_sha256") != src[LAUNCHER] or rw.get("script_sha256") != src[REPORT] or rw.get("configuration_sha256") != cfg_sha:
        problems.append("the launcher, report or configuration hash named by a witness file differs from the file")
    if not (man["sources"] == src and man["kind"] == "production" and man["phase"] == "base" and man["queue_sha256"] == q_sha and man["ids"] == [c["id"] for c in queue] and man["confirmation_config_sha256"] == cfg_sha and man["gates_sha256"] == g_sha
            and man["gates"] == gates and man["report_pins"] == {REPORT: src[REPORT]} and man["launcher_sha256"] == src[LAUNCHER] and man["driver_sha256"] == src[WORKER]):
        problems.append("the plan of phase base does not name the current sources, queue, configuration or gates")
    prov = man.get("gates_provenance") or {}; changed_since = sorted(k for k in src if bench["sources"].get(k) != src[k])
    if not (prov.get("evidence") == gates["basis"] and gates["basis"]["sha256"] == sha(os.path.join(HERE, "bench", "benchmark.json")) and prov.get("benchmark_sources") == bench["sources"] and prov.get("sources_changed_since_the_benchmark") == changed_since
            and prov.get("carried_forward") == bool(changed_since) and prov.get("worker_pins_equal") is True and prov.get("benchmark_release") == bench["admission"]["release"] and bench["admission"]["pins"] == man["pins"]):
        problems.append("the provenance of the gates in the plan does not agree with gates.json, the benchmark evidence and the current sources")
    base_entries = sorted(os.listdir(os.path.join(HERE, "base")))
    if base_entries != ["manifest.json", "queue.json"] or os.path.exists(os.path.join(HERE, "arm")):
        problems.append(f"the folder base holds {base_entries}: only the queue and the manifest are expected, and no folder arm")
    if not (ks.get("pass_") and ks["launcher"]["configuration_sha256"] == cfg_sha and ks["uses"] == 0 and not ks["plan"]):
        problems.append("the key search did not pass on this configuration, or it ran after the plan was written")
    if not (ow.get("pass_all") and ow.get("witness_sources") == src and ow.get("sources_of_the_commit") == old_src):
        problems.append("the witnesses on the launcher of 5e5220b are absent, did not pass, or ran on other sources")
    if not (ar.get("pass_all") and ar.get("sources") == src):
        problems.append("the array comparison did not pass or names other sources")
    if not (bg.get("pass_gate") and bg.get("sources") == src and bg.get("manifest_sha256") == m_sha and bg.get("queue_sha256") == q_sha and bg["block_folder"]["files_unchanged_by_this_evaluation"] and bg["ledger"]["exists"] is False):
        problems.append("the read-only evaluation of the launch gate did not pass on this plan")
    if not (fz.get("pass_all") and fz.get("base_commit") == BASE):
        problems.append("the check of the frozen benchmark evidence did not pass")
    if cfg_sha != sha(os.path.join(HERE, OLD, "confirmation_config.json")):
        problems.append("the configuration differs from that of commit 5e5220b")
    ms = dict(l.split(None, 1) for l in open(os.path.join(HERE, "machine_state.txt")).read().splitlines() if l.strip())
    if "exit_codes 0 0 0" not in ms.get("finished", ""):
        problems.append("machine_state.txt does not record three witness commands that ended with exit code 0")
    fc = function_changes(COMMIT); num_names, num_same = numerical_functions(); L = fc["r1_tdcslong_run.py"]
    if any(fc[f]["statements"] or fc[f]["docstring"] or fc[f]["added"] or fc[f]["removed"] for f in SOURCES if f != "r1_tdcslong_run.py") or num_same != len(num_names) or L["removed"] or [n for n in UNCHANGED_NAMED if n not in L["identical"]]:
        problems.append("a function changed outside the launcher, a numerical function changed, or a launcher function named as unchanged is not identical to its version at 5e5220b")
    if old_src[WORKER] != src[WORKER] or old_src[CHECKS] != src[CHECKS] or old_src[REPORT] != src[REPORT] or old_src[LAUNCHER] == src[LAUNCHER]:
        problems.append("the sources that changed since 5e5220b are not the launcher alone")
    ru0 = J(OLD + "/run_witnesses.json"); rw0 = J(OLD + "/report_witness.json"); ck0 = J(OLD + "/checks.json"); entries0 = sorted(k for k, v in ru0.items() if isinstance(v, dict) and "pass_" in v)
    lost = [k for k in entries0 if not (isinstance(ru.get(k), dict) and ru[k].get("pass_") is True)] + [f"{g} / {k}" for g in ("coordinator_17", "gate_and_failure") for k in ru0[g] if not (ru[g].get(k) or {}).get("pass_")]
    rows0 = {g: rows(ru0[g]) for g in ("repairs", "attempt_lineage")}; rows1 = {g: rows(ru[g]) for g in rows0}; lost += [f"{g} / {r}" for g in rows0 for r in rows0[g] if rows1[g].get(r) is not True]
    lost += [f"report / {k}" for k in rw0["checks"] if not (rw["checks"].get(k) or {}).get("pass_")] + [f"check / {k}" for k in ck0["checks"] if not (ck["checks"].get(k) or {}).get("pass_")]
    if lost:
        problems.append(f"earlier witnesses that no longer pass: {lost[:6]}")
    sha_obj = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if [sha_obj(c) for c in queue] != [b["case_sha256_before_release"] for b in cfg["baselines"]] or [c["id"] for c in queue] != [b["id"] for b in cfg["baselines"]]:
        problems.append("a case of the queue does not have the hash that the configuration declares for it")
    hist_classes = sorted({("declaration" if (f == LAUNCHER or (f.startswith(FOLDER + "/") and f[len(FOLDER) + 1:].split("/")[0] not in ("base", "arm"))) else "other") for fs in ks["history"]["files_with_a_key_prefix_in_those_commits"].values() for f in fs})
    if hist_classes not in ([], ["declaration"]):
        problems.append("a commit that adds or removes ic<key> carries it in a file outside the declarations")
    sup, lists = superseded_sources(); hits = {}
    for f in folder_files():
        if f == "README.md":
            continue
        t = open(os.path.join(HERE, f), errors="replace").read(); hs = sorted(h for h in sup if h in t)
        if hs:
            hits[f] = hs
    cls = lambda f: "benchmark evidence, unchanged" if is_frozen(f) else "provenance of the gates" if f in PROVENANCE else "left from the preparation at 5e5220b" if f in LEFT else "unexpected"
    problems += [f"superseded source hash in {f}" for f in hits if cls(f) == "unexpected"] + [f"{f} holds a superseded source hash other than that of the launcher of 5e5220b" for f, hs in hits.items() if set(hs) != {old_src[LAUNCHER]}]
    if draft:
        print("DRAFT, not a note; freeze problems:", problems)
    elif problems:
        raise SystemExit("freeze refused: " + "; ".join(problems))
    # ---- numbers
    head = git("rev-parse", "--short", "HEAD").strip(); e16 = lambda h: f"`{h[:16]}...`"; full = lambda h: f"`{h}`"; rp = ru["resume_preflight"]; gp = ru["gates_provenance"]; cr = fx["coordinator_resume"]; cnt = lambda d: len([k for k, v in d.items() if isinstance(v, dict)])
    oks = lambda d: sum(1 for v in d.values() if isinstance(v, dict) and v.get("ok")); ro = set(ow["rows_failing"]); pre = lambda p: sorted(r for r in ro if r.startswith(p + " / ")); allr = sorted(ow["rows_failing"] + ow["rows_passing"])
    groups = (("resumable_histories", "Resumable histories: closed attempts with some records accepted, and a first launch without a ledger. The coordinator must be called once, with the records not yet accepted and the next attempt number."),
              ("refused_ledgers", "Refused ledgers: one row added, moved or relabeled in a stopped attempt, a submitted case changed after its start, an attempt that is not closed, a block of another release, an attempt under another number, a resume without a ledger, and a first launch on a ledger that holds an attempt."),
              ("refused_histories_of_the_lineage", "The refused histories of the attempt lineage (`lineage_histories` of the report), each as the ledger of a resume."),
              ("identifiers_returned", "The identifiers that `ledger_state` returns: those of a stopped attempt, and none from a ledger with a forged completion or with an attempt that is not closed."),
              ("benchmark_ledger", "The ledger that `run_main` and the coordinator wrote for the benchmark: one attempt and both records are returned; alterations of a copy are refused."),
              ("interrupted_block_of_the_fixture", "The block of the fixture that the coordinator closed after an interrupt: a copy with the ledger as the interrupt left it is resumed with the accepted record left out, alterations of that ledger are refused, and the complete block is admitted."))
    nrow = lambda g: len([r for r in allr if r.startswith(g + " / ") or r == g]); table = "\n".join(f"| {txt} | {nrow(g)} | {'pass' if rp[g]['ok'] else 'FAIL'} | {len([r for r in ro if r.startswith(g + ' / ') or r == g])} |" for g, txt in groups)
    n_fail = len(ow["rows_failing"]); n_pass = len(ow["rows_passing"]); passing_groups = {g: len([r for r in ow["rows_passing"] if r.startswith(g + " / ") or r == g]) for g, _ in groups}
    old_rules = [r.split(" / ", 1)[1] for r in ow["rows_passing"] if r.startswith(("refused_ledgers / ", "refused_histories_of_the_lineage / "))]
    via_run = [r for r in ow["rows_failing"] if "coordinator_calls" in ow["failing"].get(r, {})]; direct = [r for r in ow["rows_failing"] if r not in via_run]
    if not draft and (any(ow["failing"][r].get("refused") is not False or ow["failing"][r].get("coordinator_calls") != 1 for r in via_run) or not all(r == "identifiers_returned" or r.startswith("benchmark_ledger / ") for r in direct)
                      or sorted(ks["script"]) != [SCRIPT] or sorted(ks["prose"]) != sorted(PROSE_FILES)):
        raise SystemExit("freeze refused: a sentence of the note about the rows on the launcher of 5e5220b, or about the script and prose files of the key search, does not describe the evidence")
    ex1 = ow["failing"]["refused_ledgers / completion of an unfinished record after the close of the attempt"]["submitted_instead"]; ex1_exp = rp["resumable_histories"]["a stopped attempt that accepted one record"]["submitted"]
    ex2 = ow["failing"]["interrupted_block_of_the_fixture / altered / completion of the interrupted record forged after the close"]["submitted_instead"]
    ew = ow["earlier_witness"]; fa = cr["first_attempt"]; rs_ = cr["resume"]; adm = cr["admitted"]; eq = cr["equal_to_the_uninterrupted_records"]; ids2 = cr["ids"]; tw = [eq[i] for i in ids2]; rb = cr["refused_between_the_attempts"]
    srct = "\n".join(f"| `{f}` | {ROLE[f]} | `{src[P + f]}` | `{old_src[P + f][:12]}...` | {'changed' if src[P + f] != old_src[P + f] else 'same file'} |" for f in SOURCES)
    stmts = ", ".join(f"`{n}` (lines {L['lines'][n][0]}-{L['lines'][n][1]})" for n in L["statements"]); added = ", ".join(f"`{n}` ({L['lines'][n][0]}-{L['lines'][n][1]})" for n in L["added"]); doc_only = ", ".join(f"`{n}`" for n in L["docstring"]) or "none"
    g_ = man["runtime"]["guards"]; states = cfg["states"]; keys = [k["key"] for k in cfg["keys"]]; an = cfg["analysis"]; pat = [f"s3b_tdcslong{s['label']}native_a1_b-1.5_ell0.45_ic{k}_dt0.25ms" for k in keys for s in states]
    if man["ids"] != pat and not draft:
        raise SystemExit("freeze refused: the identifiers of the queue are not the declared baselines key by key and state by state")
    opt = queue[0]["continuation"]["options"]; same_opt = all(c["continuation"]["options"] == opt and "keep_chain" not in c["continuation"] and "reexec_at" not in c["continuation"] for c in queue); u0 = all(c["field"]["u_mv"] == 0.0 and c["native_reference"].get("self") is True for c in queue)
    statet = "\n".join(f"| {s['label']} | {s['dp_fraction']} | {s['mv_equivalent']:+.0f} | {s['nominal_reference_distance_mv']:.2f} |" for s in states); budget = g_["block_ceiling_s"]
    evt = []
    for name, tf, cmd in EVIDENCE:
        d = J(name); ok = d.get("pass_all", d.get("pass_", d.get("pass_gate"))) if name != "base/manifest.json" else None; w, r = timefile(tf)
        evt.append(f"| `{name}` | {cmd} | {'written' if ok is None else 'passes' if ok else 'FAILS'} | {w:.1f} | {r / 1e9:.2f} | {e16(sha(os.path.join(HERE, name)))} |")
    evt = "\n".join(evt); groups_ck = "\n".join(f"| {', '.join(g['names'])} | {'passes' if g['pass_all'] else 'FAILS'} | {g['wall_s']:.1f} | {g['process_peak_rss_gb']:.2f} |" for g in ck["groups"]); n_wit = sum(len(g["names"]) for g in ck["groups"])
    hitt = "\n".join(f"| `{f}` | {cls(f)} | {len(hs)} |" for f, hs in sorted(hits.items())); mc = bg["machine"]; tr = fz["tracked"]; bk = fz["backup_review"]; sn = fz["snapshot"]; ch = fz["chains"]; arf = ar["fixture"]; arw = ar["witnesses"]
    kc = ks["files"]; occ = ks["occurrences_by_class"]; rw_checks = rw["checks"]; n_other = int(ms["other_r1_tdcs_processes"]); load = ms["load_average"].split()
    left = [f for f in ("gates_benchmark.json", "arrays_vs_655ded6.json", "arrays_vs_655ded6.py", "old_behavior_655ded6.py", "old_behavior.py", "prep_build.py", "design_build.py", "design_numbers.json", "DESIGN.md", "run_witnesses.sh", "time_arrays_vs_655ded6.txt", "time_old_behavior_655ded6.txt")
            if os.path.exists(os.path.join(HERE, f)) and git("status", "--short", "--", f"{FOLDER}/{f}").strip() == "" and git("diff", "--stat", BASE, "--", f"{FOLDER}/{f}").strip() == ""]
    gbm_old = bool(gbm["basis"]["sha256"] == sha(os.path.join(HERE, OLD, "fixture.json")) and gbm["basis"]["sha256"] != sha(os.path.join(HERE, "fixture.json")))
    note = f"""# The resume preflight follows the attempt lineage, the eight keys are unused, and phase base is planned for {len(queue)} baselines; nothing is released

Klaus, {now}. Note of the preparation of the confirmation study up to the plan of phase `base`, for Kaiti's review. It answers the section "Confirmation preparation may proceed; its production release remains separate" of her acceptance of the benchmark, `{ACCEPTANCE}` (SHA-256 {e16(sha(os.path.join(ROOT, ACCEPTANCE)))}), and items 3 and 5 of her release review `{RELEASE_REVIEW}` (SHA-256 {e16(sha(os.path.join(ROOT, RELEASE_REVIEW)))}). It supersedes the note of commit {COMMIT}, which is kept with its evidence, byte for byte, in `{OLD}/`; that note describes the worker and its witnesses, which are unchanged. Written on the tree of commit {head}. Every number of this note is read or computed by `conf_build.py` from the files of this folder; none is typed.

Status. Done and verified: the change of the resume preflight in the launcher, with its refusal witnesses and with a block that the coordinator closed after an interrupt and that `run_main` resumed; the recheck of the eight initialization keys; the configuration, which `config` rebuilt to the same bytes; the plan of phase `base`, queue and manifest; the four evidence files of the launch gate on the final sources; and the comparison of the refreshed arrays with those written under the sources of {COMMIT}. Done and not verified: `run` and `resume` on the queue of phase `base`, which have not run. Not done: any confirmation record; the release of phase `base`; the plan of phase `arm`, which needs the accepted baselines; a pre-launch gate of the phase with the pins of her release; and a new benchmark, which her acceptance does not require for a change confined to the resume preflight and the case planning.

## One source changed, in {len(L['statements'])} functions; the worker, the check script and the report are the same files

| Source | Role | SHA-256 | At {COMMIT} | |
|---|---|---|---|---|
{srct}

Against commit {COMMIT}, by syntax tree: in `r1_tdcslong_run.py` the statements of {stmts} changed; {len(L['added'])} functions were added, witnesses and their helpers except `gates_provenance`: {added}; none was removed; docstring alone: {doc_only}. The module docstring describes the preflight and the provenance. In the other three sources no function changed, and the files are the same. The {len(num_names)} worker functions that her numerical review lists (`{NUMERICAL}`) are identical, docstring included, at {COMMIT} and now: {num_same} of {len(num_names)}. Of the {L['functions']} functions and methods of the launcher, {len(L['identical'])} are identical to their versions at {COMMIT}, among them {', '.join(f'`{n}`' for n in UNCHANGED_NAMED)}.

The coordinator `{man['runtime']['coordinator']}` has SHA-256 {e16(man['runtime']['coordinator_sha256'])}, the reviewed one; `run_main` calls its `run_block` without arguments of its own, as before. The plan carries its guards unchanged: {man['runtime']['workers']} workers, a stagger of {g_['stagger_s']:.0f} s, {g_['rss_ceiling_gb']:.0f} GB per worker and {g_['rss_sum_ceiling_gb']:.0f} GB combined, a memory level of at least {g_['memory_level_second_start']} for a second start and {g_['memory_level_runtime']} at any time. The {len(man['pins'])} worker pins of the plan equal those of the admitted benchmark.

## A resume reads the ledger by the rule of the admission before it skips a record

`ledger_state`, which `run_main` calls before it opens a block, read the ledger of a resume by counting opened and closed blocks and returned every `job_done` identifier. It now applies `attempt_lineage`, the function of `admit_block`, to the rows in order, with the records of `queue.json` and the hashes of the submitted cases beside the ledger. A record counts as accepted, and is not submitted again, only by a `job_start` and a `job_done` inside one attempt, both naming its number, the `job_start` with the hash of the submitted case. A completion row outside every attempt, under another number, without its start, after a failure of the record or for a record outside the queue refuses the launch, and so do attempts that are not numbered from 1 without gap; the earlier refusals of an attempt that is not closed and of a block of another release stay. No identifier is returned from a ledger that has a problem. A closed attempt that was stopped with records unfinished is no problem. `run_main` itself is unchanged: it refuses on the problems and skips exactly the identifiers that `ledger_state` returns.

Entry `resume_preflight` of `run_witnesses.json` calls `run_main` with the block function of the coordinator replaced by a recorder and the worker inventory by a stand-in; the launch gate reads four stand-in evidence files, labeled as such. No process is started. The last column counts the rows that fail when the same witness calls the launcher of commit {COMMIT} (`{OLD}/new_witnesses_on_5e5220b.json`).

| Group | Rows | On the final sources | Rows that fail on the launcher of {COMMIT} |
|---|---:|---|---:|
{table}

On the launcher of {COMMIT}, {n_fail} of the {n_fail + n_pass} rows fail. In the {len(via_run)} failing rows that call `run_main`, the old launcher is not refused and calls the coordinator once; each row records the records that it would have submitted. With a completion of an unfinished record forged after the close of the stopped attempt, it would have submitted {len(ex1)} of the {len(ex1_exp)} unfinished records ({', '.join(ex1)}); with a forged completion of the interrupted record of the fixture block, it would have submitted {len(ex2)} records and so left that record unfinished. The other {len(direct)} failing rows call `ledger_state` directly: the old function returns the records of an altered ledger of the benchmark as accepted without a problem, and returns identifiers from a ledger with a forged completion and from one that it refuses as not closed. The {n_pass} rows that pass there do not distinguish the two launchers: {passing_groups['resumable_histories']} resumable histories, the copy of the interrupted block resumed from the ledger of the interrupt and the admission of the complete block ({passing_groups['interrupted_block_of_the_fixture']} rows), and {len(old_rules)} refusals by rules that the old preflight already had ({'; '.join(old_rules)}). Both runs hold the same rows, and none fails on the final sources.

The witness `continuation_attempts` of {COMMIT} does not pass on the repaired launcher. Its statements, run unchanged on both launchers, give `{ew['on_the_launcher_of_the_commit']['closed_block']}` for the closed block at {COMMIT} and `{ew['on_the_current_launcher']['closed_block']}` now; its assertion holds at {COMMIT} ({ew['on_the_launcher_of_the_commit']['assertion_holds']}) and fails now ({ew['on_the_current_launcher']['assertion_holds']}). The reason is the defect itself: {ew['reason']}. The witness now writes the accepted record of its stand-in ledger through `start_row` and with its attempt number, keeps its four earlier assertions, and holds the earlier stand-in row as a refusal (`completion_without_start_and_attempt`). The other {len(entries0) - 1} entries of the earlier launcher witness, the rows of its coordinator witnesses, the {sum(len(v) for v in rows0.values())} rows of `repairs` and `attempt_lineage`, the {len(rw0['checks'])} checks of the report witness and the {len(ck0['checks'])} witnesses of the check script pass as before.

## A block interrupted in the coordinator was resumed by `run_main` and admitted

The gated fixture now ends with a production block of two compressed baselines that `run_main` launched under labeled nonproduction gates, with the reviewed coordinator and its reviewed defaults, in the fixture folders (`{cr['folder']}`; scratch root `{cr['scratch_root']}`). In the first attempt the first record was accepted; with {fa['intervals_committed_at_the_interrupt']} checkpoint intervals of the second record committed, SIGINT was sent to the launcher process. The coordinator terminated the worker (exit code {fa['failure_row_of_the_interrupted_record']['exit_code']}), wrote its failure row without an attempt number and closed the block as stopped (`{fa['stopped']}`); `run_main` returned {fa['exit_code']}. The rows of that attempt are {', '.join(fa['rows'])}. Two altered copies of the folder, with a forged completion of the interrupted record after the close and with the completion of the accepted record under attempt 99, were then given to `run_main` as a resume with its real gate: both were refused and the coordinator was not called ({oks(rb)} of {cnt(rb)}).

The resume returned {rs_['exit_code']}. Its block is attempt {rs_['attempt']}, with {len(rs_['already_accepted'])} record already accepted and {rs_['budget_spent_s']:.1f} s of the budget spent, which is the wall time of the first block ({rs_['wall_s_of_the_first_block']:.1f} s). The coordinator received {len(rs_['coordinator_calls'][0]['submitted'])} records in the first attempt and {len(rs_['coordinator_calls'][1]['submitted'])} in the second. The interrupted record restarted from {rs_['committed_intervals_at_the_restart']} committed intervals and was accepted with {rs_['worker_attempts_of_the_resumed_record']} worker attempts; the files of the accepted record and the submitted cases kept their hashes (`accepted_record_unchanged` {rs_['accepted_record_unchanged']}, `submitted_cases_unchanged` {rs_['submitted_cases_unchanged']}). `admit_block` admits the block as a production block with {adm['attempts']} attempts and the records bound to attempts {' and '.join(str(adm['accepted_in_attempt'][i]) for i in ids2)}. Each record equals the uninterrupted fixture record of the same numbers in {tw[0]['intervals_equal']} of {tw[0]['intervals']} and {tw[1]['intervals_equal']} of {tw[1]['intervals']} intervals, in the window diagnostics and in all {tw[0]['archive_arrays']} archive arrays. The production scratch root kept its entries and its modification time ({cr['production_folders']['scratch_root_entries_and_time_unchanged']}). These records enter neither the rows nor the measured rates of the fixture.

## The eight keys {keys[0]}-{keys[-1]} are unused

`key_search.py` walked {kc['walked']} files in {kc['folders']} folders of the working tree, ignored and untracked files included, without `.git` and the virtual environment: {kc['text']} text files were read whole ({kc['bytes_of_text_read'] / 1e6:.0f} MB), {kc['json_parsed']} JSON files and {kc['tables_parsed']} tables were parsed, and {kc['binary']} binary files entered by name. Paths that carry `ic<key>` for one of the eight keys: {len(ks['names']['with_ic_key'])}. The numbers occur {sum(occ.values())} times without a further digit beside them: {', '.join(f'{v} as {k}' for k, v in occ.items())}. {ks['files_with_a_key_hit']} files hold a key hit: {', '.join(f'{v} of the class {k}' for k, v in ks['files_by_class'].items())}. No file is of the class use: no record, ledger, queue, manifest, case, result, table, log or archive outside this folder, and no source under `manuscript/` other than the launcher, carries one of the keys. The one script is `{SCRIPT}`, a check of her review of 28 November whose synthetic case and configuration, written into a temporary folder, carry the key {keys[0]}. The prose files are {', '.join(f'`{f}`' for f in sorted(ks['prose']))}: two of her reviews and a design note of 28 November, which name the planned keys. In the history, {len(ks['history']['paths_with_ic_key'])} of {ks['history']['objects']} object paths carry `ic<key>`, and the {len(ks['history']['commits_that_add_or_remove_ic_key'])} commits that add or remove such a string carry it only in files of the declarations ({len(ks['history']['files_of_the_class_use'])} files of the class use). The launcher's own check, `key_use`, lists no use for any key. The search ran before the plan was written, at {ks['created']}.

## The configuration is unchanged and is frozen by its hash

`config` rebuilt `confirmation_config.json` and wrote the same bytes: SHA-256 {full(cfg_sha)}, equal to the file of commit {COMMIT} in `{OLD}/`. It declares {cfg['trajectories']} trajectories: {len(states)} tonic states, {len(cfg['arms'])} field arms ({', '.join(f"{a['u_mv']:+.1f}" if a['u_mv'] else '0' for a in cfg['arms'])} mV), {len(keys)} keys and a record of {cfg['schedule']['t_total']:.0f} s with {an['windows']} scored windows over [{cfg['schedule']['norm_abs'][0]:.0f}, {cfg['schedule']['norm_abs'][1]:.0f}) s. Estimands, masks of the secondary powers, normalization, bootstrap ({an['bootstrap']['resamples']} resamples, seed {an['bootstrap']['seed']}) and retention are those of the file and were not touched.

| State | Increment of the target's tonic input (per second) | Equivalent offset (mV) | Nominal distance from the isolated reference (mV) |
|---|---:|---:|---:|
{statet}

## Phase base is planned: {len(queue)} zero-field records

`plan base` wrote `base/queue.json` (SHA-256 {full(q_sha)}) and `base/manifest.json` (SHA-256 {full(m_sha)}, created {man['created']}). The folder holds these two files and nothing else: no ledger, no case, no record. The queue holds the identifiers `s3b_tdcslong<state>native_a1_b-1.5_ell0.45_ic<key>_dt0.25ms` for the keys {keys[0]} to {keys[-1]} and, within each key, the states {', '.join(s['label'] for s in states)}: {len(man['ids'])} cases, key by key. Every case has zero field and is its own reference ({u0}); all carry the same options ({same_opt}): {', '.join(f'{k} {v}' for k, v in opt.items())}; no kept chain and no declared restart. The hash of each complete case is the one that the configuration declares.

The manifest carries the gates of `gates.json` (SHA-256 {e16(g_sha)}): {gates['est_record_s']:.0f} s as the estimate of one record, {gates['min_free_gb']:.0f} GB of free disk per running record, and an elapsed budget of {budget:.0f} s ({budget / 3600:.1f} h) for the {gates['phase_records']['base']} records of the phase, cumulative over the attempts of a release. The launch entry after a release is `{man['launch']}`.

## The gates are those of the benchmark, carried forward under equal worker pins

`gates.json` is unchanged; it was derived by the pinned `gates` from `{gates['basis']['file']}` (SHA-256 {e16(gates['basis']['sha256'])}), the evidence of the benchmark of release `{prov['benchmark_release']}` on the records {', '.join(f'`{i}`' for i in prov['benchmark_records'])}. `load_gates` binds the gates to the worker pins of that benchmark, which equal the current ones ({prov['worker_pins_equal']}; {len(man['pins'])} pins), and not to the launcher. The plan states this in `gates_provenance`: the benchmark ran under the launcher {e16(bench['sources'][LAUNCHER])}, the plan was written under {e16(src[LAUNCHER])}, the sources that differ are {', '.join(f'`{f}`' for f in prov['sources_changed_since_the_benchmark'])}, and `carried_forward` is {prov['carried_forward']}. No benchmark has run under the current launcher, and none of the benchmark evidence was written again.

`gates_benchmark.json`, the provisional gates of the completed benchmark, is unchanged as well. It names the fixture evidence of {COMMIT}, now `{OLD}/fixture.json` ({gbm_old}), so `bench-plan` and `bench` refuse on the current fixture; no benchmark is planned.

## The evidence of the launch gate was written again on the final sources

| File | Command | Result | Wall (s) | Peak resident memory (GB) | SHA-256 |
|---|---|---|---:|---:|---|
{evt}

The fixture ran {len([r for r in fx['rows'] if r['accepted']])} accepted records through the coordinator and the interrupted block above; its own clock gives {fx['wall_s']:.0f} s. The check script ran {n_wit} witnesses in {len(ck['groups'])} processes, all passing, in {ck['wall_s']:.0f} s by its own clock:

| Witnesses | Result | Wall (s) | Peak resident memory (GB) |
|---|---|---:|---:|
{groups_ck}

The report witness passes its {len(rw_checks)} checks. The witness commands started at {ms['started']} with {n_other} other `r1_tdcs` process{'es' if n_other != 1 else ''} and a load average of {load[0]}; the launcher witness ran twice, and the second pass is the timed one. The peak of `/usr/bin/time -l` for the fixture covers the launcher and the workers it waited for.

The refreshed arrays equal those written under the sources of {COMMIT}: in the fixture, {arf['files_compared']} files and {arf['arrays_compared']} arrays, and the numerical fingerprints of {arf['numerical_fingerprints_equal']} of {arf['records']} records (old folder `{arf['old_folder']}`); in the witness scratch, {arw['files_compared']} files and {arw['arrays_compared']} arrays (old folder `{arw['old_folder']}`). The {arf['files_of_the_resumed_block_on_the_new_side']} files of the resumed block have no counterpart on the old side.

Left as they are: {', '.join(f'`{f}`' for f in left)}. `prep_build.py` is the generator of the superseded note; it requires the benchmark manifest to name the current sources and was not run on this tree.

## The evidence of the benchmark is unchanged

`frozen_check.py` compares the frozen files with commit {BASE}: {tr['present_with_equal_content']} of {tr['files_in_the_commit']} tracked files have the content of the commit, and git reports no modification. The {bk['files_recorded']} output files of the benchmark that her backup review recorded at {bk['review_created']} have the recorded SHA-256 ({bk['files_equal']} of {bk['files_recorded']}; {bk['bytes_now']} bytes). The SHA-256 of all {sn['files_then']} frozen files, taken at the start of this preparation ({re.search(r'written (\S+ \S+ \S+)', sn['taken'][0]).group(1)}, `frozen_before_task.sha256`), equal those of the {sn['files_now']} files now. The two kept chains hold the {ch['files_in_the_inventory']} files and {ch['bytes_now']} bytes of the inventory of their verified backup ({ch['inventory_created']}; {ch['inventory_verified_ok']} files verified, {ch['inventory_verified_failed']} failed), nothing in the production scratch root was modified after that inventory (newest modification {ch['newest_modification']}), and the root holds no other entry. The chains were not hashed again.

## The launcher's gate passes for a first launch of phase base, evaluated read only

`base_gate_check.py` takes the statements of `run_main` before its refusal (lines {bg['gate']['source_lines'][0]}-{bg['gate']['source_lines'][1]}, {bg['gate']['statements']} statements) from the launcher by its syntax tree and executes them with the arguments of a first launch of the phase and the placeholder `{bg['release']}` for the release. At {bg['created']}: {len(bg['launch_problems'])} problems; {len(bg['other_workers'])} other simulation workers; no ledger ({bg['ledger']['attempts_of_this_release']} attempts); budget {bg['budget']['budget_s']:.0f} s with {bg['budget']['spent_s']:.0f} s spent; the queue of {bg['queue_records']} records equals the rebuilt cases ({bg['queue_equals_the_rebuilt_cases']}); the files of `base/` are unchanged by the evaluation ({bg['block_folder']['files_unchanged_by_this_evaluation']}). This is no release. State of the machine at that time, outside the launcher's gate: {mc['free_gb']:.0f} GB free against {mc['free_gb_required_for_two_workers']:.0f} GB for two workers; memory level {mc['memory_level']}; {mc['power']}; the fixture permission is present ({mc['fixture_permission_present']}) and has to be withdrawn before a launch; the production scratch root holds the {len(mc['production_scratch_entries'])} kept chains of the benchmark and no record of this queue ({len(mc['production_scratch_entries_of_this_queue'])}).

## Superseded source hashes stand only in the benchmark evidence, in the provenance of the gates and in one file left from {COMMIT}

The scan looks for the SHA-256 of every committed version of the four sources that differs from the current file ({len(sup)} hashes, with the lists {', '.join(f'`{l}`' for l in lists)}) in every file of this folder outside the superseded folders, this note excepted. Every hit is the launcher of {COMMIT}.

| File | Reason | Hashes |
|---|---|---:|
{hitt}

## A launch, a resume of the real queue and a production record are not verified

`run` and `resume` on the queue of phase `base`: the preflight and the resume are witnessed on stand-in blocks, on the ledger of the benchmark and on one compressed block of two records, and no ledger of a confirmation block exists. An interrupt of the coordinator by SIGINT with one worker running: witnessed once; an interrupt with two workers running, a termination of the launcher by SIGTERM or SIGKILL, which closes no block, and a loss of power are not. The cost of a record at the tonic states T1 and T2 and with a field: the gates come from two native records. Whether the artifacts of the records that a resume skips are still those of their completion rows: the preflight reads the ledger, the queue and the submitted cases, and `admit_block` rehashes the artifacts at the closure. The report on the {cfg['trajectories']}-record design. Everything that the note of {COMMIT} lists as not verified for the worker stands, apart from the benchmark, which has run.

## Open decisions, each with a recommendation

1. Attempt numbers in the preflight. `ledger_state` now also refuses a ledger whose attempts are not numbered from 1 without gap, because it numbers the next attempt by their count and `admit_block` refuses such a ledger at the closure. This goes one rule beyond the attempt lineage. Alternative: leave the rule to the admission. Recommended: keep it.
2. The manifest of earlier attempts. The preflight does not compare the `block_open` rows of earlier attempts with the current manifest, queue hash, pins and sources, which `admit_block` does. `plan` writes the manifest again with a new time when it is called again, so a second `plan base` between two attempts would make the block inadmissible at its closure. Alternative: refuse in `ledger_state`, or refuse `plan` for a phase that has a ledger. Recommended: bind the manifest hash in the pre-launch gate of the phase, which a resume passes as well, and decide about the launcher at the review of that gate.
3. A pre-launch gate of the phase. `bench_gate.py` is written for the benchmark and requires an empty production scratch root. None is written for phase `base`; `base_gate_check.py` evaluates the launcher's gate only. Recommended: a gate of the same form with the pins of her release, written and witnessed before the release.
4. The kept chains of the benchmark. They lie in the scratch root that the confirmation records use, in folders of their own identifiers. Their backup is verified as a local copy; cloud synchronization is not claimed. Recommended: decide their retirement before the release, or let the gate of the phase accept exactly these two folders.
5. The provenance block of the plan. `gates_provenance` is written by `plan` and is not compared again at launch; the launch gate compares the sources, the gates file and the manifest fields it did before. Alternative: recompute and compare it in `launch_problems`. Recommended: as implemented, since the three inputs of the block are each bound at launch.
6. Stand-in evidence in the resume witnesses. The witnesses that call `run_main` give its launch gate four labeled stand-in evidence files, because the gate otherwise requires the evidence that these witnesses are part of. Recommended: accept; the real evidence files are checked by the launch gate of the phase, as `base_gate_check.json` shows.
7. `gates_benchmark.json`. It stays bound to the fixture evidence of {COMMIT}. Recommended: leave it; write it again only if a new benchmark is decided.
8. A launcher that ends without closing its block. `schedule` of the coordinator catches an exception, among them the KeyboardInterrupt of SIGINT, and `run_block` then writes `block_done`. A launcher process ended by SIGHUP, SIGTERM or SIGKILL, for instance when its terminal closes, writes no `block_done`; its workers share its process group. The ledger then holds an open block, `ledger_state` refuses a resume, and no reviewed procedure closes such a block. This is read from the frozen coordinator and is not witnessed. Recommended: start the phase detached from a terminal, and decide the procedure for an open block before the release; no change of the coordinator is proposed here.
"""
    return note, problems


if __name__ == "__main__":
    draft = len(sys.argv) > 2 and sys.argv[2] == "draft"; note, problems = main(sys.argv[1], draft)
    if draft:
        print(note)
    else:
        open(os.path.join(HERE, "README.md"), "w").write(note); print("README.md written,", len(note.splitlines()), "lines")
