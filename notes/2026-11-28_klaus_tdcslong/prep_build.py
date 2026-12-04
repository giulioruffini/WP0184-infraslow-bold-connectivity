"""Writes README.md of the long-record preparation from the evidence files of this folder, after verifying the freeze: the four sources
and every evidence file must name one set of source hashes and one another, and no file of the folder may hold the SHA-256 of an
earlier committed version of a source or of a file of this folder (taken from git), nor a hash of a version that was never committed
(the lists never_committed_versions.txt of the superseded folders, and the file of the optional second argument). The folders
superseded_fe87584/ and superseded_655ded6/ hold, byte for byte, the evidence of the two preparations that Kaiti's reviews held, and
the results of the later witnesses on their sources; they are the places where superseded hashes stay, and they are not scanned.
The files of the pre-launch gate of the benchmark (bench_gate.py, its witness and their records) lie in this folder and are no evidence
of the worker: they are scanned like every other file, and their own earlier versions define no superseded hash.
Every number of the note is read or computed here; the time is the first argument:

    cd manuscript/code/ping && ../.venv/bin/python ../../../notes/2026-11-28_klaus_tdcslong/prep_build.py "$(date '+%Y-%m-%d %H:%M:%S %Z')" [<file of further superseded hashes>]
"""
import ast, hashlib, json, os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); CODE = os.path.join(ROOT, "manuscript", "code", "ping"); FOLDER = os.path.relpath(HERE, ROOT)
SOURCES = ("r1_tdcslong.py", "r1_tdcslong_check.py", "r1_tdcslong_run.py", "r1_tdcslong_report.py"); EVIDENCE = ("checks.json", "report_witness.json", "run_witnesses.json"); GATED = ("fixture.json", "time_fixture.txt", "gates_benchmark.json", "bench/queue.json", "bench/manifest.json")
TIMES = ("time_check.txt", "time_report_witness.txt", "time_run_witness.txt"); STATE = "machine_state.txt"; OLD = "superseded_fe87584"; OLD_RUN = "repair_witnesses_on_fe87584.json"
OLD2 = "superseded_655ded6"; OLD2_RUN = "new_witnesses_on_655ded6.json"; KEPT = "superseded_"; LISTS = "never_committed_versions.txt"; ARRAYS = "arrays_vs_655ded6.json"
TIMES2 = ("time_old_behavior_655ded6.txt", "time_arrays_vs_655ded6.txt")      # /usr/bin/time -l summaries of the two commands that run after the witness script
PRELAUNCH = ("bench_gate.py", "bench_gate_witness.py", "bench_gate_witness.json", "bench_gate.json")   # the pre-launch gate of the benchmark and its records: kept in this folder, no evidence of the worker; their own earlier versions define no superseded hash
REVIEW = "notes/2026-11-28_kaiti_tdcslong_review/REVIEW.md"; DECISION = "notes/2026-11-28_kaiti_tdcslong_review/repair/DECISION.md"
RESOURCE_ROWS = ("scratch_sampler_without_samples", "scratch_sampler_failed", "scratch_sampler_gap", "scratch_sampler_of_another_attempt", "no_scratch_sampler_file", "combined_memory_not_finite", "monitor_gap", "one_worker_at_a_time")
ROLE = {"r1_tdcslong.py": "worker: cases, committed checkpoints, verification, refusal and repair, in-step demodulation, window diagnostics and their release rule, two-pass observer, FC, staged final stage with its publication journal",
        "r1_tdcslong_check.py": "in-process witnesses, each group in its own process", "r1_tdcslong_run.py": "declared configuration, gates and budgets, launch and continuation entries on the reviewed coordinator, admission of a block, benchmark, gated fixture",
        "r1_tdcslong_report.py": "analysis-only admission of phases and records, estimands, witnesses against the independent calculator and on saved records"}
SETTLED = ("Masks of the secondary powers", "Resource coverage", "Spent budget", "Report pins", "Changed identity of a published record", "Compatibility of a benchmark with the gates", "Deletion after a repair", "Arms against their baseline", "Slow comparison")   # the rows of the table of her decision, in its order
SERIES_HELD = 12                                                               # whole-parcel 0.5-ms series assumed in memory at once in the final stage; an assumption of this script, not a measurement
DESC = dict(index="production schedule: indices of every window on the three grids against the accepted mask", store="stream reader across more interval files than it keeps mapped",
            geometry="release rule of the window diagnostics on a stand-in set: altered manifests under legitimate hashes; no trajectory", publication="publication journal against the call, interruptions of the retention, a published record under another call, and the journal and its result against the files that the case requires; no trajectory", observer="block observer against `hemodynamics.linear_exact` and a dense reference; wrong boundary treatments",
            loop="new record loop against `r1_tdcs.run_record_tdcs`", demodulation="streamed demodulation against `r1_q2natc.demod_stream`; BLAS against row order; synthetic inputs",
            continuation="uninterrupted against reloaded at every checkpoint, distinct identities", interruptions="one record with interrupted writes, diagnostics and final stage", arm="field arm on the pinned baseline means",
            refusals="altered, missing, foreign, overlapping and unfinished sets", repair="repair command on refused sets, completion, comparison with the uninterrupted record",
            accepted="accepted worker against long worker on one schedule", options="one case with default options and with every switch at its other value", process="worker as a process: uninterrupted, declared restarts, a signal")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def J(name):
    return json.load(open(os.path.join(HERE, name)))


def timefile(name):
    """Wall seconds and peak resident bytes from a saved `/usr/bin/time -l` summary."""
    t = open(os.path.join(HERE, name)).read(); return float(re.search(r"([0-9.]+) real", t).group(1)), int(re.search(r"(\d+)\s+maximum resident set size", t).group(1))


def e(x, d=1):
    return f"{x:.{d}e}".replace("e-0", "e-").replace("e+0", "e+")


def folder_files():
    """Relative paths of the files of this folder and its subfolders, without the allocation flag."""
    return sorted(os.path.relpath(os.path.join(dp, f), HERE) for dp, _, fs in os.walk(HERE) for f in fs if f != "FIXTURES_ALLOWED" and "__pycache__" not in dp and not os.path.relpath(os.path.join(dp, f), HERE).split(os.sep)[0].startswith(KEPT))


def superseded(extra=None):
    """SHA-256 of every committed version of the four sources and of the files of this folder, the note excepted, that differs from the current file, and the
    hashes of the lists of versions that were never committed: never_committed_versions.txt of each superseded folder and the optional
    file. Returns (hashes, number taken from git, number taken from the lists, the list files read)."""
    here = [n for n in folder_files() if n not in PRELAUNCH and n != "README.md"]; cur = {sha(os.path.join(CODE, f)) for f in SOURCES} | {sha(os.path.join(HERE, n)) for n in here}
    rels = [f"manuscript/code/ping/{f}" for f in SOURCES] + [f"{FOLDER}/{n}" for n in here]; git = set()
    for r in rels:
        for cm in subprocess.run(["git", "log", "--format=%H", "--", r], cwd=ROOT, capture_output=True, text=True).stdout.split():
            b = subprocess.run(["git", "show", f"{cm}:{r}"], cwd=ROOT, capture_output=True)
            if b.returncode == 0:
                git.add(hashlib.sha256(b.stdout).hexdigest())
    lists = sorted(os.path.join(HERE, d, LISTS) for d in os.listdir(HERE) if d.startswith(KEPT) and os.path.exists(os.path.join(HERE, d, LISTS))) + ([extra] if extra else [])
    more = {l.split()[0] for f in lists for l in open(f).read().splitlines() if l.strip() and not l.startswith("#")}
    return sorted((git | more) - cur), len(git - cur), len(more - cur - git), [os.path.relpath(f, HERE) for f in lists]


def functions(text):
    """{name: (statements with docstring, statements without docstring)} of the functions and methods of a source text, as syntax-tree dumps."""
    out = {}
    for n in ast.parse(text).body:
        for name, f in ([(n.name, n)] if isinstance(n, ast.FunctionDef) else [(n.name + "." + m.name, m) for m in n.body if isinstance(m, ast.FunctionDef)] if isinstance(n, ast.ClassDef) else []):
            doc = bool(f.body and isinstance(f.body[0], ast.Expr) and isinstance(getattr(f.body[0], "value", None), ast.Constant) and isinstance(f.body[0].value.value, str))
            out[name] = (ast.dump(f), ast.dump(f.args) + "".join(ast.dump(x) for x in (f.body[1:] if doc else f.body)))
    return out


def function_changes(commit):
    """The four sources against their versions at a commit: per source, the functions whose statements changed, those whose docstring alone
    changed, and those added or removed."""
    out = {}
    for f in SOURCES:
        old = functions(subprocess.check_output(["git", "show", f"{commit}:manuscript/code/ping/{f}"], cwd=ROOT, text=True)); new = functions(open(os.path.join(CODE, f)).read())
        out[f] = dict(statements=sorted(k for k in old.keys() & new.keys() if old[k][1] != new[k][1]), docstring=sorted(k for k in old.keys() & new.keys() if old[k][1] == new[k][1] and old[k][0] != new[k][0]),
                      added=sorted(new.keys() - old.keys()), removed=sorted(old.keys() - new.keys()))
    return out


def numerical_functions():
    """The worker functions that numerical_checks.py of Kaiti's second review lists as numerical, read from that script, and how many of them
    are identical, docstring included, in the worker of commit fe87584 and in the current worker."""
    tree = ast.parse(open(os.path.join(ROOT, os.path.dirname(DECISION), "numerical_checks.py")).read()); names = next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "numerical")
    old = functions(subprocess.check_output(["git", "show", "fe87584:manuscript/code/ping/r1_tdcslong.py"], cwd=ROOT, text=True)); new = functions(open(os.path.join(CODE, "r1_tdcslong.py")).read())
    return names, sum(1 for k in names if k in old and k in new and old[k][0] == new[k][0])


def old_counts(old_run):
    """Rows of the new witnesses on the superseded sources, by defect: {defect: (rows that fail, rows)}, and the failing rows that belong
    to no defect (they test an output that the old sources did not have). A row is one scenario of a witness."""
    f = old_run["rows_failing"]; allr = {k: old_run["rows_failing"][k] + old_run["rows_passing"][k] for k in old_run["rows_failing"]}; res = tuple("altered_blocks / " + x for x in RESOURCE_ROWS)
    preds = dict(B1=[("publication", lambda r: r.startswith(("identity / ", "staged_evidence / ")))], B2=[("publication", lambda r: r.startswith(("interruptions / ", "published_record / ")))], B3=[("geometry", lambda r: True)],
                 B4=[("launcher", lambda r: r.startswith("altered_blocks / ") and r not in res)], B5=[("launcher", lambda r: r == "slow_signals")], B6=[("launcher", lambda r: r in res), ("launcher_sampler", lambda r: True)],
                 C=[("report_phases", lambda r: r.startswith("altered / ")), ("report_record_pins", lambda r: True)])
    out = {d: (sum(1 for k, pred in ps for r in f.get(k, []) if pred(r)), sum(1 for k, pred in ps for r in allr.get(k, []) if pred(r))) for d, ps in preds.items()}
    other = sorted(f"{k}: {r}" for k in f for r in f[k] if not any(k == k2 and pred(r) for ps in preds.values() for k2, pred in ps))
    return out, other


def main(now, extra=None, draft=None):
    src = {f"manuscript/code/ping/{f}": sha(os.path.join(CODE, f)) for f in SOURCES}; ck = J("checks.json"); rw = J("report_witness.json"); ru = J("run_witnesses.json"); cfg = J("confirmation_config.json"); dn = J("design_numbers.json"); c = ck["checks"]; cost = ck["cost"]
    # ---- freeze
    fx = J("fixture.json") if os.path.exists(os.path.join(HERE, "fixture.json")) else None; gb = J("gates_benchmark.json") if os.path.exists(os.path.join(HERE, "gates_benchmark.json")) else None
    named = [("checks.json", ck), ("report_witness.json", rw), ("run_witnesses.json", ru)] + ([("fixture.json", fx)] if fx else [])
    problems = [f"{n} names other source hashes" for n, d in named if d.get("sources") != src] + [f"{n} did not pass" for n, d in named if not d.get("pass_all")]
    if ck["pins"].get("manuscript/code/ping/r1_tdcslong.py") != src["manuscript/code/ping/r1_tdcslong.py"] or (fx and fx["pins"] != ck["pins"]):
        problems.append("worker pins of the evidence differ from the worker or from one another")
    if ru.get("launcher_sha256") != src["manuscript/code/ping/r1_tdcslong_run.py"] or rw.get("script_sha256") != src["manuscript/code/ping/r1_tdcslong_report.py"]:
        problems.append("the launcher or report hash named by its witness file differs from the source")
    if rw.get("configuration_sha256") != sha(os.path.join(HERE, "confirmation_config.json")):
        problems.append("report witness ran on another configuration")
    if gb and gb["basis"]["sha256"] != sha(os.path.join(HERE, "fixture.json")):
        problems.append("benchmark gates are bound to another fixture file")
    bm = J("bench/manifest.json") if os.path.exists(os.path.join(HERE, "bench", "manifest.json")) else None
    if bm and not (bm["sources"] == src and bm["pins"] == ck["pins"] and gb and bm["gates_sha256"] == sha(os.path.join(HERE, "gates_benchmark.json")) and bm["queue_sha256"] == sha(os.path.join(HERE, "bench", "queue.json")) and bm["kind"] == "benchmark"):
        problems.append("the benchmark manifest names other sources, pins, gates or another queue")
    if fx and (fx.get("resources") or {}).get("problems") != []:
        problems.append("the resource measurement of the fixture has problems")
    old = json.load(open(os.path.join(HERE, OLD, "checks.json")))["sources"]; old_run = json.load(open(os.path.join(HERE, OLD, OLD_RUN))) if os.path.exists(os.path.join(HERE, OLD, OLD_RUN)) else None
    old2 = json.load(open(os.path.join(HERE, OLD2, "checks.json")))["sources"]; o2 = json.load(open(os.path.join(HERE, OLD2, OLD2_RUN))) if os.path.exists(os.path.join(HERE, OLD2, OLD2_RUN)) else None
    if any(o[k] == src[k] for o in (old, old2) for k in src):
        problems.append("a source is still at the hash of a superseded preparation")
    sup, n_git, n_list, lists = superseded(extra)
    if not (set(old.values()) | set(old2.values())) <= set(sup):
        problems.append("the hashes of the superseded sources are not among the hashes that the scan looks for")
    if o2 is None or o2.get("witness_sources") != src or o2.get("sources_of_the_commit") != old2 or not o2.get("earlier_publication_witness_on_the_current_worker") or not o2.get("earlier_phase_witness_on_the_current_report"):
        problems.append(f"{OLD2}/{OLD2_RUN} is absent, or was not produced by the current witnesses on the sources of commit 655ded6")
    arrs = J(ARRAYS) if os.path.exists(os.path.join(HERE, ARRAYS)) else None
    if arrs is None or arrs.get("sources") != src or not arrs.get("pass_all"):
        problems.append(f"{ARRAYS} is absent, names other sources or did not pass")
    if "attempt_lineage" not in ru or "attempt_lineage" not in rw.get("checks", {}) or "completeness" not in c.get("publication", {}):
        problems.append("an evidence file lacks the witnesses of the two further repairs")
    for f in folder_files():
        if f != "README.md":
            t = open(os.path.join(HERE, f), errors="replace").read(); problems += [f"superseded hash {h[:12]} present in {f}" for h in sup if h in t]
    if problems and not draft:
        raise SystemExit("freeze refused: " + "; ".join(problems))
    if draft:
        print("DRAFT, not a note; freeze problems:", problems)
    git1 = lambda *a: subprocess.check_output(["git"] + list(a), cwd=ROOT, text=True).strip(); head = git1("rev-parse", "--short", "HEAD"); c_design = git1("log", "-1", "--format=%h", "--", f"{FOLDER}/DESIGN.md")
    spec = {p: sha(os.path.join(ROOT, p)) for p in ("notes/2026-11-28_kaiti_tdcs_state/CONTINUATION_PROTOCOL.md", "notes/2026-11-28_kaiti_tdcs_state/long_design_review.md")}; seg_s = cfg["schedule"]["segment_s"]; ck_s = cfg["schedule"]["checkpoint_s"]; n_frozen = len(ck["frozen"]); ws = ck["witness_schedule"]
    # ---- numbers
    ix = c["index"]; ob = c["observer"]; lo = c["loop"]; co = c["continuation"]; it = c["interruptions"]; rf = c["refusals"]; rp = c["repair"]; ar = c["arm"]; dm = c["demodulation"]; ac = c["accepted"]; pr = c["process"]
    sch = co["schedule"]; tU = co["timings_s"]["U"]; t_tot = sch["t_total"]; ret = t_tot - sch["ramp_end"]; scored = sch["windows"] * sch["window_s"]; LONG = cfg["schedule"]; T = LONG["t_total"]; RET = T - LONG["retained_from"]; SC = LONG["norm_abs"][1] - LONG["norm_abs"][0]
    rate = dict(integration=tU["integration"] / t_tot, commit=tU["commit"] / t_tot, windows=tU["windows"] / scored, analysis=(tU["analysis"] + tU["carrier"] + tU["verify_final"] + tU["archive"]) / ret)
    pred_wit = rate["integration"] * T + rate["commit"] * T + rate["windows"] * SC + rate["analysis"] * RET; comp = dn["computed"]; li, la = comp["integration_s_per_s"], comp["analysis_s_per_retained_s"]; pred_led = (li[0] * T + la[0] * RET, li[1] * T + la[1] * RET)
    node = (comp["n_retained"] // 2) * 8; disk = (2 * comp["bytes_r"] + comp["bytes_window_fast"] + comp["bytes_checkpoint"] - 2 * (comp["bytes_r"] // int(RET / LONG["checkpoint_s"])) + comp["bytes_demod"]) / 1e9
    tgt_gb = 2 * comp["n_retained"] * 8 / 1e9; mem_final = SERIES_HELD * node / 1e9; mem_demod = 2 * comp["bytes_demod"] / 1e9; mask_peak = cost["index"]["process_peak_rss_gb"]
    wrong = {m: (ob["inputs"]["constant"]["wrong"][m], ob["inputs"]["step"]["wrong"][m]) for m in ob["wrong_treatments_exposed"]}; dense = max(v["accepted_vs_dense_max_rel"] for v in ob["inputs"].values()); ncuts = sum(len(v["cuts"]) for v in ob["inputs"].values())
    pf = dm["production_form_against_accepted"]; ib = dm["incoming_row_order_against_blas"]; syn = dm["synthetic"]; bw = dm["bitwise_with_accepted_means"]
    wv = co["window_verification"]; wv_max = max(max(v for k, v in w.items() if k != "rate_extrema_equal") for w in wv); tg = co["target_diagnostic_against_continuous_reference"]
    n_ref = len(rf["refusals"]); gates = [k for k in ru if k.startswith(("changed_", "unpinned", "manifest_of", "queue_differs", "gates_"))]; acc = ru["acceptance"]; n_acc = sum(len(v["refusals"]) for k, v in acc.items() if isinstance(v, dict) and "refusals" in v)
    f1 = rw["checks"]["reference_full_design"]; rec = rw["checks"]["records"]; rec_dev = max(max(v for v in r["deviations"].values()) for k, r in rec.items() if isinstance(r, dict) and "deviations" in r)
    n_alt = sum(len(r["altered"]) for k, r in rec.items() if isinstance(r, dict) and "altered" in r); t_ck = timefile(TIMES[0]); t_rw = timefile(TIMES[1]); t_ru = timefile(TIMES[2])
    st = cfg["states"]; keys = [k["key"] for k in cfg["keys"]]; an = cfg["analysis"]; acts = [x["action"] for x in it["interruptions"]]; words = {1: "once", 2: "twice", 3: "three times"}; nact = lambda a: words[acts.count(a)]
    odd = int(re.search(r"\d+", [k for k in bw if k.startswith("blocks_of")][0]).group()); env = syn["large_mean_weak_carrier"]["per_window"]["window_1"]["envelope_mean"][0]; w0 = ix["rows"][0]["absolute_s"]
    bd = ru["benchmark_declared"]; rxs = bd["restart_points_s"]; arms_txt = ", ".join(f"{a['u_mv']:+.1f}" if a["u_mv"] else "0" for a in cfg["arms"])
    ms = dict(l.split(None, 1) for l in open(os.path.join(HERE, STATE)).read().splitlines() if l.strip()); n_other = int(ms["other_r1_tdcs_processes"]); load = ms["load_average"].split()
    if "exit_codes 0 0 0" not in ms.get("finished", ""):
        raise SystemExit("freeze refused: machine_state.txt does not record three witness commands that ended with exit code 0")
    pcd = pr["restarted_as_new_process"]["chains_on_disk"]; kept_gb = (2 * comp["bytes_r"] + comp["bytes_demod"]) / 1e9 + tgt_gb
    op = c["options"]
    geo = c["geometry"]; pub = c["publication"]; rep = ru["repairs"]; smp = rep["scratch_sampler"]; slow = rep["slow_signals"]; ab = rep["altered_blocks"]; adm_rows = [k for k, v in ab.items() if isinstance(v, dict) and k not in RESOURCE_ROWS]; res_rows = [k for k in ab if k in RESOURCE_ROWS]
    blk = rep["admitted_block"]; pg = rep["production_gates"]; cb = ru["cumulative_budget"]; ph = rw["checks"]["phases"]; sec = rw["checks"]["reference_secondary_powers"]; oc, old_other = old_counts(old_run) if old_run else (None, []); cov_tol = smp["tolerance"]["max_gap_s"]
    n_id = len(pub["identity"]["refusals"]); n_int = len([k for k, v in pub["interruptions"].items() if isinstance(v, dict)]); n_pubrec = len([k for k, v in pub["published_record"].items() if isinstance(v, dict)]); n_geo = len(geo["altered"])
    rel_real = [k for k in rf["refusals"] if k.startswith("release_of_")]; n_cov = len(smp["coverage_refusals"]); n_val = len(smp["values"]["refused"]); n_ph_alt = len([k for k, v in ph["altered"].items() if isinstance(v, dict)])
    sec_dev = max(v for nm in ("rate", "drive") for k, v in sec[nm].items() if k not in ("unassessed_keys_equal", "pass_")); n_gref = len([k for k, v in pg.items() if isinstance(v, list)]); rv = sha(os.path.join(ROOT, REVIEW))
    of = (lambda k: f"{oc[k][0]} of {oc[k][1]}") if oc else (lambda k: "not run")
    # ---- the two further repairs: rows of the witnesses, and their verdicts on the sources of 655ded6
    isrow = lambda v: isinstance(v, dict); cnt = lambda d, pred=(lambda k: True): len([k for k, v in d.items() if isrow(v) and pred(k)]); dv = sha(os.path.join(ROOT, DECISION))
    cm = pub["completeness"]; sf = pub["set_follows_the_case"]; rb = pub["result_binding"]; pp = pub["partial_publication"]; cpl = pub["completed_publication"]; roles = cm["the required set is published"]["roles"]; n_roles = len(roles)
    n_omit = cnt(cm, lambda k: k.startswith("entry omitted")); n_twice = cnt(cm, lambda k: k.startswith("entry repeated")); n_listf = cnt(cm) - n_omit - n_twice - 1; own = lambda k: k.endswith("its own set is published"); n_set_ctrl = cnt(sf, own); n_set_ref = cnt(sf) - n_set_ctrl
    n_res = cnt(rb); stopped_rows = [k for k, v in pp.items() if isrow(v) and k.startswith("interrupted after")]; n_pp_ctrl = len(stopped_rows); n_pp_ref = cnt(pp) - n_pp_ctrl; n_comp = cnt(cpl)
    n_pub_ref = n_omit + n_twice + n_listf + n_set_ref + n_res + n_pp_ref + n_comp; n_pub_ctrl = 1 + n_set_ctrl + n_pp_ctrl
    moves = sorted({k.split("interrupted after ")[1].split(",")[0] for k in stopped_rows}, key=lambda x: (not x[0].isdigit(), int(x.split()[0]) if x[0].isdigit() else 0)); pp_at = sorted({k.split(":")[0] for k, v in pp.items() if isrow(v) and k.startswith("after ")})
    al = ru["attempt_lineage"]; alr = rw["checks"]["attempt_lineage"]; abn = rep["attempt_binding"]; rsb = rep["resumed_block"]; dwn = rep["declared_windows"]; pab = ph["attempt_binding"]; prs = ph["resumed"]
    lin_valid = [k for k, v in al["valid_histories_admitted"].items() if isrow(v)]; n_bound = cnt(al["records_bound_to_their_attempt"]); n_lref = cnt(al["refused"]); n_rvalid = cnt(alr["valid_histories_admitted"]); n_rref = cnt(alr["refused"])
    racc = rsb["records_bound_to_their_attempt"]["accepted_in_attempt"]; rwk = rsb["admitted"]["worker_attempts_of_the_records"]; pacc = prs["records_bound_to_their_attempt"]["accepted_in_attempt"]
    w2 = o2["witnesses"] if o2 else {}; grp = dict(P=[("publication", lambda r: True)], A=[("lineage", lambda r: True), ("report_lineage", lambda r: True), ("launcher", lambda r: r.startswith(("attempt_binding / ", "resumed_block / "))),
                                                                                         ("report_phases", lambda r: r.startswith(("attempt_binding / ", "resumed / ")))])
    control = lambda k, r: bool((k == "publication" and (r.startswith(("completeness / the required set", "partial_publication / interrupted after")) or own(r))) or (k in ("lineage", "report_lineage") and r.startswith("valid_histories_admitted / "))
                                or (k == "launcher" and r == "resumed_block / admitted") or (k == "report_phases" and r == "resumed / admitted"))
    new_fail = {g: [(k, r) for k, pred in ps for r in w2.get(k, {}).get("new_rows_failing", []) if pred(r)] for g, ps in grp.items()}; new_pass = {g: [(k, r) for k, pred in ps for r in w2.get(k, {}).get("new_rows_passing", []) if pred(r)] for g, ps in grp.items()}
    ctrl_pass = {g: [x for x in v if control(*x)] for g, v in new_pass.items()}; rule_pass = {g: [x for x in v if not control(*x)] for g, v in new_pass.items()}; grouped = {x for g in grp for x in new_fail[g] + new_pass[g]}
    other_new = sorted(f"{k}: {r}" + (" (fails)" if r in v.get("new_rows_failing", []) else " (passes)") for k, v in w2.items() for r in v.get("new_rows_failing", []) + v.get("new_rows_passing", []) if (k, r) not in grouped)
    ear_fail = sorted(f"{k}: {r}" for k, v in w2.items() for r in v.get("earlier_rows_failing", [])); ear_all = sum(v.get("earlier_rows", 0) for v in w2.values()); rows2_all = sum(v.get("rows", 0) for v in w2.values()); new2_all = sum(v.get("new_rows", 0) for v in w2.values())
    ctrl_fail = sorted(f"{k}: {r}" for g in grp for k, r in new_fail[g] if control(k, r)); bad2 = sorted(k for k, v in w2.items() if v.get("raised") or v.get("problem") or v.get("earlier_rows_absent"))
    of2 = lambda g: f"{len(new_fail[g])} of {len(new_fail[g]) + len(new_pass[g])}" + ((f"; the other {len(new_pass[g])} are {len(ctrl_pass[g])} controls and {len(rule_pass[g])} rules that those sources already had" if rule_pass[g] else f"; the other {len(new_pass[g])} are controls") if new_pass[g] else "")
    andj = lambda xs: (", ".join(str(x) for x in xs[:-1]) + " and " + str(xs[-1])) if len(xs) > 1 else str(xs[0]); n_rbound = cnt(alr["records_bound_to_their_attempt"]); n_bench = cnt(al["valid_histories_admitted"], lambda k: k.endswith("as a benchmark"))
    epw = (o2 or {}).get("earlier_publication_witness_on_the_current_worker") or {}; arf = (arrs or {}).get("fixture") or {}; arw = (arrs or {}).get("witnesses") or {}
    g655 = json.load(open(os.path.join(HERE, OLD2, "gates_benchmark.json"))); cfg_changed = sha(os.path.join(HERE, "confirmation_config.json")) != sha(os.path.join(HERE, OLD2, "confirmation_config.json")); masks = an.get("secondary_power_masks")
    if draft is None and (bad2 or ctrl_fail or ear_fail):
        raise SystemExit(f"freeze refused: the run on the sources of 655ded6 has a part that did not run ({bad2}), a control that fails there ({ctrl_fail}) or an earlier row that fails there ({ear_fail})")
    repairs2 = "\n".join(f"| {i} | {a} | {b} | {of2(k)} |" for i, k, a, b in (
        ("Publication completeness", "P", "`required_artifacts` derives the files of a completed final stage from the case: archive, sidecar, continuation record and result; the pinned means of a record that is its own reference; the all-parcel demodulation and the target traces when the case declares them. "
         "`transaction_problems` refuses a journal, and the transaction of a completed publication, that omits one of these names, repeats one, lists another file, names another result file or does not list the result last. It then reads the result where it lies with the size and hash of its entry, published or staged, and requires it to be the "
         "accepted result of the record and to name the listed files under their hashes and sizes (`result_problems`). Both checks run before `publish_final` moves or removes a file.",
         f"`check publication`, on stand-in files without a trajectory: {n_omit} single omissions and {n_twice} single repetitions of the {n_roles} entries, each with and without a kept chain; {n_listf} other faults of the list (an unrelated file, the genesis file of the record under a path outside the staged folder, another file named as the result, the result listed before the other "
         f"files); {n_set_ref} files or references that a case does not declare, on a baseline without exports and on an arm; {n_res} results that do not match the transaction; {n_pp_ref} such faults in a publication of which some or all files are already in the output folder; {n_comp} completed publications "
         f"with an incomplete transaction or an unbound result. Each of these {n_pub_ref} record commands is refused, and every file of the record folder and of the output folder is compared before and after it: none changes, apart from the refusal report and the refused status that the command writes. "
         f"{n_pub_ctrl} controls pass: the set of a benchmark record and the smaller sets of a baseline without exports and of an arm are published, and a publication interrupted after {', '.join(moves[:-1])} or {moves[-1]} completes at the next call, with and without a kept chain."),
        ("Attempt binding", "A", "`attempt_lineage` reads the ledger in order. Every row other than `block_open` and `block_done` must lie inside an attempt. A `job_start` or `job_done` row must name the number of the attempt that encloses it. A record is accepted by one `job_start`, which carries the hash of its "
         "submitted case, and one `job_done` after it inside the same attempt. `admit_block` and `admit_phase` hold the same statements and record, for every record, the attempt that accepted it. The launcher writes the start row through `start_row`, which the witnesses call as well.",
         f"`run witness`, entry `attempt_lineage`, and `report --witness`, check `attempt_lineage`, on stand-in folders without a record: the block admission admits {len(lin_valid)} valid histories, {n_bench} of them as a benchmark, and the phase admission {n_rvalid}, among them a stopped attempt followed by a resume; in the {n_bound} and {n_rbound} "
         f"histories of a production block or phase every record is bound to the attempt that holds its rows; {n_lref} and {n_rref} other histories are refused, among them a completion after the close of its attempt, between two attempts, in a later attempt under the number of the earlier one and under attempt 99, and a start that names another attempt. On saved records: in the assembled benchmark block "
         f"{cnt(abn)} moved or relabeled rows are refused before any comparison runs; a block around the fixture's twin and its terminated record, accepted in two attempts as the fixture ran them, is admitted with its {len(racc)} records bound to attempts {andj(list(racc.values()))}; {cnt(rsb['altered'])} alterations "
         f"of it are refused; in the phases of the report {cnt(pab)} moved or relabeled rows are refused, the arm phase rewritten as a stopped attempt and a resume is admitted and reported with its {len(pacc)} records bound to attempts {andj(list(pacc.values()))}; {cnt(prs['altered'])} alterations of it are refused.")))
    sec_txt = "equal those of the reference calculator in every compared value" if sec_dev == 0 else f"agree with the reference calculator to {e(sec_dev)}"; tol_txt = e(slow["tolerance"]); n_def = 6; n_dec = 11; wa_ = ws["A"]["win_abs"]; ws_ = ws["S"]["win_abs"]   # n_def, n_dec: the defects B1 to B6 and the choices of the table of her review; the lists below must have these lengths
    by6 = [k.split("_by_")[1] for k in slow if "_by_" in k]; chg = by6[0] if by6 and len(set(by6)) == 1 else "the size named in the rows"
    gap_led = [r["max_sample_gap_s"] for f_ in dn["ledgers"] for r in json.load(open(os.path.join(ROOT, f_)))["rows"] if r.get("kind") == "block_done" and isinstance(r.get("max_sample_gap_s"), (int, float))]
    old_pass = sorted(f"{k}: {r}" for k in (old_run["rows_passing"] if old_run else {}) for r in old_run["rows_passing"][k]); old_all = sum(len(old_run["rows_failing"][k]) + len(old_run["rows_passing"][k]) for k in old_run["rows_failing"]) if old_run else 0
    repairs = "\n".join(f"| {i} | {a} | {b} | {of(k)} |" for i, k, a, b in (
        ("B1", "B1", "The publication journal carries the record, the release and the hashes of the complete case, of the worker pins, of the references and of the genesis. `publish_final` compares them with the case and sources of the call and finds every staged file before it moves one.",
         f"`check publication`: {n_id} calls that are not the journal's own are refused with the staged files and the journal unchanged (another release, another case under the same identifier, other pins, other references, a frozen source off its reviewed hash, a genesis file of other pins); the own call then publishes. An altered staged file and a journal without identity are refused."),
        ("B2", "B2", "The retention log in the output folder carries the transaction and is completed before the journal is removed. A further call on a published record verifies the completed transaction and returns the accepted result.",
         f"`check publication`: {n_int} interruptions, with and without a kept chain (while the scratch is removed, before the retention log is completed, after it, after the journal is removed). Each next call returns the accepted result with the published files at the hashes of the journal, and a further call changes no file. {n_pubrec} calls on a published record, under another release or without retention log, are refused and change nothing."),
        ("B3", "B3", "The files that the diagnostics of a window read and release are computed from the layout (`window_files`). A manifest with another list is refused before any absence is accepted and releases nothing; a file is deleted only when every interval that the releasing diagnostics read is committed.",
         f"`check geometry`: {n_geo} altered manifests, each naming its file under the legitimate hash, are refused, and no file they name is released or deleted; with one read interval uncommitted, {len(geo['pending_recomputation']['deleted_once_committed'])} files stay until it is committed. `check refusals`: {len(rel_real)} such releases on a committed set are refused."),
        ("B4", "B4", "`bench-report` admits the block before it compares: queue, source-bound manifest, submitted cases, closed ledger of one release, every artifact rehashed against result and ledger, and the current worker pins. Its evidence names the sources of the admitted manifest. `gates` and `load_gates` require that evidence, those pins and the declared pair.",
         f"`run witness`, entry `repairs`: a block assembled around the saved pair of the process witness is admitted and passes after {blk['comparator_calls']} comparator calls; {len(adm_rows)} alterations are refused before any comparison runs, among them the facts of her reproducer under comparisons that pass. `production_gates` refuses {n_gref} kinds of evidence: the records of another pair, another worker, a failed resource measurement, evidence that did not pass, a wall time that is not finite, and a scratch peak that is not positive."),
        ("B5", "B5", "The target comparison includes the slow rate s, the slow incoming signal s_C and the slow drive 270 s + s_C of the diagnostic export: waveform, and band coefficients and band power per guarded window.",
         f"`run witness`: on the saved record the largest deviation, slow signals included, is {e(slow['unaltered']['largest'])}. A relative change of {chg} in the slow rate or in the slow incoming signal gives {e(slow['slow_rate_scaled_by_' + chg]['largest'])} and {e(slow['slow_incoming_signal_shifted_by_' + chg]['largest'])} and fails the comparison at its tolerance of {tol_txt}; an absent export fails it."),
        ("B6", "B6", f"A scratch-sampler attempt records its start, its first and last sample, its stop, its largest gap and any exception. Attempts are appended, never merged. The tolerance is {cov_tol:g} s (`COVERAGE`). A resource value that is absent, not finite or not positive is refused.",
         f"`run witness`: an injected read error leaves an attempt marked failed, with its error, after {smp['failed_attempt']['samples']} sample; the retry is attempt {smp['attempts_in_file_after_retry']} of the file with its own peak. {n_cov} coverage alterations and {n_val} value alterations are refused. {len(res_rows)} resource alterations of the block leave the trajectory evidence passing and the resource evidence failing."),
        ("Report", "C", "`admit_phase` binds each phase to its manifest, configuration, queue, submitted cases and closed ledger of one release; `admit_record` binds the worker pins; `design` holds exactly the declared cells with their declared values; `estimands` computes the secondary rate and drive powers.",
         f"`report --witness`: the secondary powers {sec_txt}; the {ph['admitted']['records']} saved fixture records, as a design of {len(ph['admitted']['keys'])} keys, {len(ph['admitted']['states'])} state and {len(ph['admitted']['arms'])} arms under a witness configuration, are admitted and reported, and {n_ph_alt} altered phases are refused.")))
    sc = rp["scenarios"]; done = {k: v for k, v in sc.items() if v.get("second_call") == "ok"}; stay = {k: v for k, v in sc.items() if v.get("repair") == "repair_refused"}; again = sc["recomputed_interval_differs_from_kept_diagnostics"]
    rpt = "\n".join(f"| {k.replace('_', ' ')} | {v['intervals_kept']} | {v['windows_kept']} | {len(v['moved'])} | {v['archive_vs_uninterrupted']['arrays']} | {'yes' if v['no_file_lost'] else 'NO'} |" for k, v in done.items())
    table = "\n".join(f"| {n} | {DESC[n]} | {'passes' if c[n]['pass_'] else 'FAILS'} | {cost[n]['wall_s']:.1f} | {g['process_peak_rss_gb']:.2f} | `r1_tdcslong_check.py check {' '.join(g['names'])}` |" for g in ck["groups"] for n in g["names"])
    srct = "\n".join(f"| `{f}` | `{src['manuscript/code/ping/' + f]}` | {ROLE[f]} |" for f in SOURCES)
    evt = "\n".join(f"| `{n}` | `{sha(os.path.join(HERE, n))}` |" for n in EVIDENCE + ("confirmation_config.json",) + TIMES + (STATE,) + tuple(g for g in GATED + (ARRAYS,) + TIMES2 if os.path.exists(os.path.join(HERE, g))))
    statet = "\n".join(f"| {s['label']} | {s['dp_fraction']} | {s['dp_per_s']:.14f} | {s['mv_equivalent']:+.0f} | {s['nominal_reference_distance_mv']:.2f} | {s['nominal_effective_input_per_s']:.1f} |" for s in st)
    bk = "\n".join(f"| {k} | {v['checkpoints']} | {v['state_bitwise']} | {v['files_bitwise']} |" for k, v in co["boundaries"].items()); rnd = ", ".join(f"`{k}`" for k in sorted(ac["rounding"]))
    if fx:
        good = [r for r in fx["rows"] if r["accepted"]]; one = [r for r in good if r["attempts"] == 1]; fw = fx["witnesses"]; tw = fw["twin_restarted_three_times"]; tk = fw["terminated_and_continued"]; fm = fx["measured"]; fs = fx["schedule"]
        ftg = max(v["largest"] for v in fw["target_diagnostic"].values()); conc = [p["max_concurrent"] for p in fx["phases"]]; sums = max(p["sum_rss_peak_gb"] for p in fx["phases"])
        tf_txt = (f" by its own clock and {timefile('time_fixture.txt')[0]:.0f} s by `/usr/bin/time -l`, which reports a largest resident set of {timefile('time_fixture.txt')[1] / 1e9:.2f} GB over the launcher and the workers it waited for"
                  if os.path.exists(os.path.join(HERE, "time_fixture.txt")) else "")
        title = "The long-record worker with complete publication and attempt-bound admission passes its witnesses and its fixture; the benchmark has not run"
        status = (f"Done and verified: the 2 repairs that her second review requires, publication completeness and attempt binding, each with witnesses that fail on the sources of commit 655ded6; the {n_def} repairs of her first review (B1 to B{n_def}), "
                  f"whose witnesses pass on the final sources; her decisions on the {len(SETTLED)} choices that the note of 655ded6 left open; the in-process witnesses; the fixture of {len(good)} compressed records through the reviewed coordinator; the "
                  f"launcher and report witnesses; and the comparison of the refreshed arrays with those of the worker of 655ded6. All evidence files name the four final sources. Done and not verified: `bench`, `bench-report` on a benchmark block and "
                  f"`gates`, which are written and have not run on a benchmark. Not done: the benchmark, any production or confirmation record, the noise-driven branch, the retention of the target's exact stage inputs, and a way to extend a spent budget.")
        if gb:
            status += " The provisional benchmark gates" + (" and the benchmark queue and manifest" if bm else "") + " are written again from the fixture of the final sources; the benchmark waits for her release."
        fixture_txt = f"""## The fixture ran {len(good)} accepted records through the coordinator with two workers

Compressed records of {fs['t_total']:.0f} s ({len(fs['win_abs'])} windows of {fs['win_abs'][0][1] - fs['win_abs'][0][0]:.0f} s, checkpoints every {fs['checkpoint_s']:.0f} s) ran as worker processes under `r1_tdcsdose_run.schedule` with its runtime guards at their production values, a {fx['stagger_s']:.0f}-s stagger and an open second-start gate: the baselines of two initialization keys, their two arms each, a baseline twin that restarted itself as a new process in the ramp, inside the first scoring window and before the final stage, and a baseline that was terminated by SIGTERM with {fw['signal']['intervals_kept']} intervals committed and continued by a second block. The {len(fx['phases'])} phases reached {max(conc)} concurrent workers ({', '.join(str(x) for x in conc)} by phase). The {len(one)} single-attempt records took {min(r['wall_s'] for r in one):.0f}-{max(r['wall_s'] for r in one):.0f} s each; over the {len(good)} accepted records the coordinator measured peaks of {min(r['rss_monitor_max_gb'] for r in good):.2f}-{max(r['rss_monitor_max_gb'] for r in good):.2f} GB per worker and at most {sums:.2f} GB combined; the whole fixture took {fx['wall_s']:.0f} s{tf_txt}.

The restarted twin has {tw['attempts'][1]} attempts and equals the uninterrupted baseline in all {tw['intervals']} intervals, in the window diagnostics and in all {tw['archive_arrays']} archive arrays, under a different identity. The terminated record has {tk['attempts'][1]} attempts and equals its uninterrupted counterpart in the same sense. The kept chains of the baseline and of its restarted twin verify from disk ({fw['chains_on_disk']['records'][0]['files_hashed']} and {fw['chains_on_disk']['records'][1]['files_hashed']} files hashed again) and agree in the file hashes of all {fw['chains_on_disk']['intervals_with_equal_files']} intervals. The complete target diagnostic from the retained target traces, with the slow rate, the slow incoming signal and their drive from the diagnostic export, agrees with the continuous reference to {e(ftg)}. Every arm carries the pinned means of its baseline as reference normalization. Each of the {len(fx['resources']['scratch_sampler'])} phases has its own scratch-sampler attempt, all healthy: {min(a['samples'] for a in fx['resources']['scratch_sampler'])}-{max(a['samples'] for a in fx['resources']['scratch_sampler'])} samples, and a largest gap of {max(max(a['max_gap_s'], a['start_to_first_sample_s'], a['last_sample_to_stop_s']) for a in fx['resources']['scratch_sampler']):.2f} s between samples or at either end, against the tolerance of {fx['resources']['coverage']['max_gap_s']:g} s.

Measured, largest over the single-attempt records: {fm['integration_s_per_simulated_s']:.3f} s of integration per simulated second, {fm['post_integration_s_per_retained_s']:.3f} s of diagnostics and final stage per retained second, {fm['peak_scratch_bytes_per_retained_s'] / 1e6:.1f} MB of peak scratch per retained second, {fm['peak_rss_gb']:.2f} GB peak resident memory.

"""
        if gb:
            fixture_txt += f"""The provisional gates of the benchmark, `gates_benchmark.json`, scale these rates linearly to the reference record with a time margin of {gb['margins']['time']:.1f} and a disk margin of {gb['margins']['disk']:.1f}: {gb['extrapolation']['record_s'] / 60:.0f} min and {gb['extrapolation']['peak_disk_gb']:.1f} GB of scratch per record by extrapolation, hence a per-record estimate of {gb['est_record_s'] / 60:.0f} min, a block deadline of {gb['block_ceiling_s'] / 3600:.1f} h for the two benchmark records and {gb['min_free_gb']:.0f} GB of free disk required per worker. The memory ceilings, levels and stagger are the reviewed ones. These gates are an extrapolation from {fs['t_total']:.0f}-s records and are replaced by `gates.json` after the benchmark.

"""
        notver = (f"Anything at production scale: time, memory, disk, the {ck_s:.0f}-s checkpoint interval, a full window stage and the full final stage. The benchmark; `bench`, and `bench-report` and `gates` on a real benchmark block, whose admission and "
                  f"resource acceptance are witnessed only on a block assembled around two saved {ws['A']['t_total']:.0f}-s records with stand-in resource figures. `plan`, `run` and `resume` on a real queue, and with them the cumulative budget in a launch, which is witnessed "
                  f"on ledgers only. A ledger that `run_main` and the coordinator wrote for long records: the attempt lineage is witnessed on stand-in ledgers and on two assembled blocks whose start and completion rows come from `start_row` and `done_row`, the functions that "
                  f"`run_main` calls, and no ledger of a benchmark or production block exists; the changed line of `run_main` that writes the start row has not run in a launch. The publication of a full-length record: its completeness is witnessed on stand-in files and on the compressed records of the witnesses and "
                  f"of the fixture. The report on the {cfg['trajectories']}-record design; its phase admission is witnessed on {ph['admitted']['records']} fixture records under a witness configuration. The scratch sampler over a long block. Behavior under power loss, where a flush to the "
                  "device is not forced: the publication is interrupted in the witnesses by exceptions, not by loss of power. A repair at production scale. The noise-driven branch, which the worker refuses.")
        nv_head = "Production scale, the benchmark and a real queue are not verified"
    else:
        title = "The long-record worker passes its in-process witnesses; the fixture and the benchmark have not run"
        status = ("Done and verified in process: the worker, its witnesses, the repair command, the launcher's gate and coordinator witnesses, the report's estimands against the independent calculator, and the declared confirmation "
                  "configuration. Done and not verified: the gated fixture, the benchmark entries and the two gate generators, which are written and have not run. Not done: any production record, any confirmation record, the benchmark, the "
                  "noise-driven branch, and the retention of the target's exact stage inputs. No fixture has run; it waits for an allocation of the machine, and the benchmark gates are derived from it.")
        fixture_txt = ""
        notver = ("The fixture through the coordinator with two workers, and with it the launcher functions `fixture`, `gates-benchmark`, `bench-plan`, `bench`, `bench-report` and `gates`. Anything at production scale: time, memory, disk, the "
                  f"{ck_s:.0f}-s checkpoint interval, a full window stage and the full final stage. `plan`, `run` and `resume` on a real queue. The report on a complete design. Behavior under power loss, where a flush to the device is not forced. "
                  "A repair at production scale. The noise-driven branch, which the worker refuses.")
        nv_head = "The fixture, production scale, the benchmark and a real queue are not verified"
    plan_txt = (f"The plan is written and waits for her pin: `bench/queue.json` has SHA-256 `{bm['queue_sha256']}`, and the launch entry after the pin is `{bm['launch']}`. " if bm else
                "The plan itself is not written, because `bench-plan` requires the benchmark gates, which require the fixture. ")
    fix_pred = (f" The fixture, with two workers at a time, gives {gb['extrapolation']['record_s'] / 60:.0f} min and {gb['extrapolation']['peak_disk_gb']:.1f} GB of peak scratch per record by linear scaling, and its workers peaked at {gb['extrapolation']['fixture_peak_rss_gb']:.2f} GB at {fx['schedule']['t_total']:.0f} s of record."
                if gb and fx else "")
    pr_ = pg["the_assembled_block_under_its_own_cases"]["phase_records"]
    decided = [
        f"Resolution. The declared rule is kept: a parcel of a trajectory is resolved when its reference normalization is assessed and none of its {an['windows']} windows carries the low-band flag. The report now lists every trajectory with an unresolved parcel and the cause (`resolution` in its output), besides the counts.",
        f"State names and initialization keys. {', '.join(s['label'] for s in st)} and {keys[0]}-{keys[-1]} are kept provisionally; the states and keys of `confirmation_config.json` are unchanged. The check of identifier use (`key_use`) runs with `config` and is to be repeated at the freeze.",
        f"Primary deeper state. {an['deeper_state']} for the interaction with {an['current_state']}; {an['intermediate_state']} is secondary.",
        f"Batching and deadlines. No batch is planned. `gates` computes one elapsed budget for each phase from its number of records ({pr_['base']} baselines, {pr_['arm']} arms), not one figure for both. The budget is cumulative over the attempts of a release: an attempt receives what the closed blocks of the release left, and a release whose remainder is below one record estimate is refused.",
        "Exact stage inputs. Deferred to a separately reviewed donor record; not implemented.",
        (f"Provisional benchmark budget. Refreshed on the fixture of the repaired sources: {gb['block_ceiling_s'] / 3600:.1f} h for the two records together, {gb['est_record_s'] / 60:.0f} min as the per-record estimate, {gb['min_free_gb']:.0f} GB of free disk per worker. "
         f"The memory ceilings of {gb['ceilings']['rss_ceiling_gb']:.0f} and {gb['ceilings']['rss_sum_ceiling_gb']:.0f} GB and the reviewed coordinator are retained.") if gb else "Provisional benchmark budget. Not yet derived: no fixture.",
        f"Restart points. {rxs[0]:.0f} s, {rxs[1]:.0f} s and before the final stage, as declared in `bench_cases`.",
        f"Benchmark-chain removal. `bench-report` removes nothing and names the kept chains in its evidence; on the witness block the {blk['kept_chain_files']} files of the two kept chains are untouched by the report. An earlier `benchmark.json` is renamed, not overwritten.",
        "All-parcel export. On in both benchmark cases (`demod_export`).",
        "Observer identity check. On in both benchmark cases (`identity_check`).",
        "Repair evidence. A repaired record keeps its quarantine and its refusal and repair reports after publication. The same now holds for a record that was refused and later published without a repair."]
    if len(decided) != n_dec or len(repairs.split("\n")) != n_def + 1:
        raise SystemExit("the note lists another number of decisions or repairs than the review")
    cfg_old = json.load(open(os.path.join(HERE, OLD2, "confirmation_config.json"))); cfg_wo = json.loads(json.dumps(cfg)); cfg_wo["analysis"].pop("secondary_power_masks", None); cfg_only_masks = bool(cfg_changed and masks and cfg_wo == cfg_old)
    if draft is None and not cfg_only_masks:
        raise SystemExit("freeze refused: the confirmation configuration differs from that of commit 655ded6 in something other than the recorded masks of the secondary powers")
    fx_win = sorted({v.get("windows_compared") for v in fw["target_diagnostic"].values()}) if fx else []
    settled = [
        f"Masks of the secondary powers. The report resolves a trajectory for the rate power, and for the drive power, by that signal's own low-band flags over all {an['windows']} windows, and an unresolved value stays unassessed (check `reference_secondary_powers` of the report witness). "
        f"The configuration now records the rule under `analysis.secondary_power_masks`. This added declaration is the only difference of `confirmation_config.json` from the file of commit 655ded6, which is kept in `{OLD2}/`; its SHA-256 is the one in the table above.",
        f"Resource coverage. The tolerance of {cov_tol:g} s holds for the scratch sampler and for the coordinator's monitor (`COVERAGE`). A failed or incomplete coverage fails the resource evidence, and `production_gates` refuses evidence whose resource measurement has a problem ({n_cov} coverage alterations and {len(res_rows)} resource alterations of the block in the launcher witness). No change.",
        f"Spent budget. The elapsed budget is cumulative over the attempts of a release, and an attempt is refused when less than one record estimate remains (witness ledger with a budget of {cb['budget_s']:.0f} s: the third attempt is refused). An extension needs a separate technical release; none is implemented. No change.",
        "Report pins. The phase manifest pins the report script, and `admit_phase` refuses a phase whose manifest names another report source. A correction of the report after a run therefore needs a new pin that she reviews. No change.",
        f"Changed identity of a published record. The record command refuses and neither replaces the published record nor deletes evidence ({n_pubrec} rows of the first repair). The check of the artifact set now covers the transaction of a completed publication as well: {n_comp} completed publications with an omitted or repeated entry or an unbound result are refused, and no file changes.",
        "Compatibility of a benchmark with the gates. `production_gates` requires equal worker pins, the reviewed coordinator and the declared pair, and does not require equal launcher, check and report sources. No change in the code. As decided, a later change of the launcher, of the check script or of the report requires her review before the benchmark evidence is used again, and a changed measurement or comparison path needs renewed evidence; the launch gate refuses a launch whose four evidence files do not name the current sources. `gates` writes a file and releases nothing: a confirmation launch needs her release and the hash of its queue.",
        f"Deletion after a repair. `retire_fast` deletes a fast trace only when every interval that the releasing diagnostics read is committed again under the hashes they read; until then the recomputed files stay (geometry witness: {len(geo['pending_recomputation']['deleted_once_committed'])} files stay until the read interval is committed). No change.",
        "Arms against their baseline. `case_core` leaves out `continuation.keep_chain` and `reexec_at`, which do not enter the numbers, and nothing else outside the arm; every scientific setting and the identity of the initial vector must be equal. No change.",
        f"Slow comparison. The tolerance stays {tol_txt} relative. `target_reference` now passes only when the number of guarded windows that it compared is that of the scoring windows of the case and is not zero, and `bench-report` and the fixture require its verdict. Entry `declared_windows` of the launcher witness: with all {dwn['every_declared_window']['windows_of_the_case']} windows of the saved record the comparison passes; with one window left out and with none it fails. A window without a coefficient of the band, an absent export and a deviation that is not finite fail as before. The fixture compares {' and '.join(str(x) for x in fx_win)} windows per record and measures {e(ftg) if fx else 'no value yet'}."]
    if len(settled) != len(SETTLED):
        raise SystemExit("the note lists another number of settled choices than her decision")
    decisions = [
        "Depth of the result binding. Implemented: the transaction must list exactly the files of the case, and its result must be the accepted result of the record and name those files by path, hash and size. `transaction_problems` does not open the sidecar or the continuation record to compare their own identity fields (release, case hash, genesis hash) with the journal; the admission of the launcher and of the report compares the pins of the sidecar and the case hash and pins of the continuation record after the publication. Alternative: read both files before any move as well. Recommended: as implemented, which is what her decision names.",
        "A staged folder with a file that is no output. `write_journal` lists what the final stage wrote, and the publication requires that list to equal what the case requires. A file that the final stage wrote and the rule does not know is therefore refused and not dropped. The price is that any other file in the staged folder at that moment gives a journal that the publication refuses, with nothing moved, until a person removes the file and its entry. Alternative: derive the journal from `required_artifacts` as well, which tolerates such a file and loses the independent comparison. Recommended: as implemented.",
        "The same rule at a resume. `ledger_state`, which a resume reads, still takes the accepted records from every `job_done` row of the ledger. A ledger with a misplaced completion can therefore be resumed, and its block is refused later by the admission. `bench_gate.py` calls `ledger_state`, so it was left as it is. Recommended: apply `attempt_lineage` at a resume in the confirmation preparation; the benchmark has one attempt and no resume.",
        "Start rows in the admission. A record is admitted only with a `job_start` row that carries the hash of its submitted case and precedes its `job_done` in the same attempt. The launcher writes this row for every started record; no ledger of this block exists yet. Recommended: as implemented.",
        "The changed configuration file. Recording the masks changed the SHA-256 of `confirmation_config.json`; states, arms, keys, cases, schedule and every other declaration equal those of commit 655ded6. Recommended: review the added key now, and repeat the check of identifier use at the freeze as planned.",
        (f"Provisional limits of the benchmark. Derived again from the fixture of the final sources: {gb['block_ceiling_s'] / 3600:.2f} h for the two records together, {gb['est_record_s'] / 60:.1f} min per record and {gb['min_free_gb']:.1f} GB of free disk per worker. The gates of commit 655ded6 gave {g655['block_ceiling_s'] / 3600:.2f} h, {g655['est_record_s'] / 60:.1f} min and {g655['min_free_gb']:.1f} GB. "
         "The memory ceilings, the stagger and the coordinator are unchanged. Recommended: accept the new figures as the provisional limits, since the gates must name the fixture of the final sources." if gb else "Provisional limits of the benchmark. Not derived: no fixture.")]
    deviations = [
        "Demodulation means are removed after filtering by a linear correction, because the record mean is not known while the stream is filtered and the raw traces are retired before the record ends; the numbers are above.",
        "The incoming signal of the diagnostics is formed in the kernel's row order, not by the BLAS product, whose rounding depends on the shape of the block and therefore on the position of a restart.",
        "`e_const`, the `cf_*` observation, the crossing times of parcels other than the target, and the modal phase-locking matrix are not computed, as the review allows; they need whole-record series of every parcel at once. The archive names them absent with a reason and asserts no identity.",
        "The observer is also checked against the accepted functions on whole-parcel series in every record, not only in the benchmark; the option is on by default and its cost is reported in each result.",
        "Welch overlap and crossing histories are not carried across windows, because every such estimator of the accepted chain is confined to one window; its context is the committed files of that window.",
        "The final stage is staged and published through a journal, which the design did not have, so that an interrupted final stage leaves no partial output and is repeated from the committed set.",
        "Restart points of a benchmark or fixture record are declared in its case (`continuation.reexec_at`), so that they are fixed by the case hash; no production case has them.",
        "The repair command and the verification of the window diagnostics at every opening were added after the design, following the review.",
        "The benchmark pair and the fixture pair keep their committed chains after publication, so that the comparison verifies every interim checkpoint from disk, as the review asks; every other record removes its scratch as designed, except that a refused or repaired record keeps its quarantine and its reports.",
        "The noise-driven comparator is not implemented. It needs the bit-generator state of PCG64 (state, increment, and the cached 32-bit half) and any prefetched normals in the state file at every checkpoint, checkpoints at consumption boundaries, and a fixture that compares the draws after a reload with an uninterrupted stream. The worker refuses a noisy case.",
        f"During development of the first preparation two draft witnesses, of the demodulation and of the accepted worker, exceeded the memory limit set for in-process checks before they were reduced; their peaks are in no evidence file and support no resource figure. The largest process of this evidence peaks at {ck['largest_process_peak_rss_gb']:.2f} GB.",
        "The repair witness of the first preparation required that a further record command on a published record fail without replacing the result. It now requires that the command return the published result and change no file, as the repair of the publication asks.",
        f"The process witness uses {len(wa_)} windows of {wa_[0][1] - wa_[0][0]:.0f} s and keeps target traces, so that the admission witness of the launcher can compare its pair in full; with windows of {ws_[0][1] - ws_[0][0]:.0f} s the guarded window holds no coefficient of the band.",
        "The publication witness stages the files that its case requires, formed by role in the witness and not by the worker's function, with a result that names them. The set that the witness of commit 655ded6 staged lacked the all-parcel demodulation of its case, and the repaired worker refuses it."]
    old_txt = ((f"{len(old_pass)} of them pass there as well and therefore do not distinguish the old behavior from the new: " + "; ".join(f"`{r}`" for r in old_pass) + ".") if old_pass else "Every row fails there.") if old_run else "It has not run."
    if old_run and old_other:
        old_txt += f" {len(old_other)} rows fail there without being a refusal that a defect lacked, because they read an output that the old sources did not write: " + "; ".join(f"`{r}`" for r in old_other) + "."
    num = lambda xs: "\n".join(f"{i + 1}. {x}" for i, x in enumerate(xs)); tick = lambda xs: ", ".join(f"`{x}`" for x in xs)
    nf2 = sum(len(v) for v in new_fail.values()); np2 = sum(len(v) for v in new_pass.values()); nc2 = sum(len(v) for v in ctrl_pass.values()); rules2 = [f"{k}: {r}" for g in grp for k, r in rule_pass[g]]
    old2_txt = (f"The last column comes from `old_behavior_655ded6.py`, which runs the witnesses that integrate nothing on the {len(SOURCES)} sources of commit 655ded6 ({rows2_all} rows, {new2_all} of them new; `{OLD2}/{OLD2_RUN}`). A row is new when the evidence of that commit "
                f"does not hold it. The script and its output list the {len(o2['adaptations'])} adaptations that make the current witnesses callable on the old launcher and report modules. Of the new rows of the two repairs, {nf2} fail there and {np2} pass. Those that pass are {nc2} controls, "
                "which must pass on both sources (required sets that are published, interrupted publications that complete, valid histories that are admitted)" + (f", and {len(rules2)} rules that the sources of 655ded6 already had: " + "; ".join(f"`{x}`" for x in rules2) if rules2 else "") + ". "
                + (f"{len(other_new)} further new {'row belongs' if len(other_new) == 1 else 'rows belong'} to her decision on the slow comparison and not to the two repairs: " + "; ".join(f"`{x}`" for x in other_new) + ". " if other_new else "")
                + f"The {ear_all} rows that the evidence of 655ded6 already held pass on its sources.") if o2 else "The witnesses have not run on the sources of 655ded6."
    standin_txt = (f"The publication witness of commit 655ded6 staged a set of files without the all-parcel demodulation that its case declares. Run unchanged on the final worker, it has {epw['refused']} of its {epw['record_commands']} record commands refused, {epw['refused_for_the_missing_demodulation']} of them "
                   f"because the journal does not list that file, and it {'ends' if epw['witness_ended'] else 'stops at a file that it expects to be published'}. The witness therefore stages the files that the case requires, formed by role in the witness itself and not by the worker's function, with a result that "
                   f"names them. Its {w2['publication']['earlier_rows']} earlier rows pass on the final worker and on that of 655ded6.") if epw else ""
    eph = (o2 or {}).get("earlier_phase_witness_on_the_current_report") or {}
    ledger_txt = (f"The ledgers that the witnesses of commit 655ded6 wrote do not satisfy the repaired admission. The phase witness of its report, run unchanged on the final report, is {'admitted' if eph.get('admitted') else 'refused'}"
                  + (" because a completion has no start row" if eph.get("refused_for_a_missing_start_row") else "") + f", and {eph.get('rows_failing')} of its {eph.get('rows')} rows fail; its ledgers have the form of the refused history `completion without a start`, and the start rows of its launcher "
                  "witness carried no case hash, the form of the refused history `start without a case hash`. The current witnesses write the start row with the attempt and the case hash, as the launcher does.") if eph else ""
    repro_txt = ("Her reproducers `checkpoint_repair.py` and `admission_checks.py` show the two defects on the sources of 655ded6 and are unchanged. They are not inputs of the repaired sources: the first asserts the worker hash of 655ded6 and stages a set without a continuation record, and the second writes ledgers "
                 "without `job_start` rows and extracts the admission functions without `attempt_lineage`.")
    at655 = lambda n: (lambda b: b.stdout if b.returncode == 0 else None)(subprocess.run(["git", "show", f"655ded6:{FOLDER}/{n}"], cwd=ROOT, capture_output=True)); mine = [n for n in folder_files() if n not in PRELAUNCH and n != "README.md"]
    f_same = sorted(n for n in mine if at655(n) is not None and at655(n) == open(os.path.join(HERE, n), "rb").read()); f_changed = sorted(n for n in mine if at655(n) is not None and n not in f_same); f_new = sorted(n for n in mine if at655(n) is None)
    files_txt = f"Of the files that this folder held at commit 655ded6, {tick(f_same)} are unchanged byte for byte; {tick(f_changed)} changed or were written again, as was this note. New in this folder: {tick(f_new)}."
    fc = function_changes("655ded6"); numf, num_same = numerical_functions(); short = lambda f: f.replace("r1_tdcslong", "").replace(".py", "").strip("_") or "worker"
    fc_txt = " ".join(f"`{f}`: statements changed in {tick(v['statements']) or 'no function'}" + (f", docstring alone in {tick(v['docstring'])}" if v["docstring"] else "") + (f", added {tick(v['added'])}" if v["added"] else "") + (f", removed {tick(v['removed'])}" if v["removed"] else "") + "." for f, v in fc.items())
    arr_txt = ((f"`arrays_vs_655ded6.py` compares the arrays that the final worker wrote with those that the worker of commit 655ded6 wrote for the same cases. The old arrays are kept in the scratch root (`{arf['old_folder']}`, `{arw['old_folder']}`) and are identified by the worker pin in their sidecars, not by the "
                f"name of their folder. Fixture: the {arf['records']} records carry the numerical fingerprints of the superseded evidence in {arf['numerical_fingerprints_equal']} of {arf['records']} cases, and {arf['files_compared']} files ({arf['by_kind']['records']} archives, {arf['by_kind']['demod']} all-parcel "
                f"demodulations, {arf['by_kind']['target']} target traces) with {arf['arrays_compared']:,} arrays are bitwise equal on both sides, with {len(arf['arrays_differing'])} arrays differing. In-process witnesses: {arw['files_compared']} files with {arw['arrays_compared']:,} arrays under the same path on "
                f"both sides, {len(arw['arrays_differing'])} arrays differing" + (f"; {len(arw['only_old'])} files exist only on the old side and {len(arw['only_new'])} only on the new one and are not compared" if arw["only_old"] or arw["only_new"] else "")
                + ". The old arrays remain evidence of the old worker: they are the other side of this comparison, and no evidence file of the final sources reads them.") if arf and arw else "The comparison has not run.")
    txt = f"""# {title}

Klaus, {now}. Note of the preparation of the continuation worker after its two further repairs, for Kaiti's review. It answers her decision `{DECISION}` (SHA-256 `{dv[:16]}...`) on the preparation at commit 655ded6 and supersedes the note of that commit, which is kept with its evidence, byte for byte, in `{OLD2}/`. Her first review `{REVIEW}` (SHA-256 `{rv[:16]}...`) held the preparation at commit fe87584, whose evidence stays in `{OLD}/`. Specification: `notes/2026-11-28_kaiti_tdcs_state/CONTINUATION_PROTOCOL.md` (SHA-256 `{spec['notes/2026-11-28_kaiti_tdcs_state/CONTINUATION_PROTOCOL.md'][:16]}...`); design `DESIGN.md` of this folder (commit {c_design}); her review of the design, `notes/2026-11-28_kaiti_tdcs_state/long_design_review.md` (SHA-256 `{spec['notes/2026-11-28_kaiti_tdcs_state/long_design_review.md'][:16]}...`), which governs where it differs. Written on the tree of commit {head}. Every number of this note is read or computed by `prep_build.py` from the evidence files of this folder; none is typed.

Status. {status}

## The 2 defects of the second review are repaired, each with witnesses that fail on the sources of 655ded6

| Defect | Repair | Witness on the final sources | New rows that fail on the sources of 655ded6 |
|---|---|---|---|
{repairs2}

{old2_txt}

{standin_txt}

{ledger_txt}

{repro_txt}

## The {n_def} defects of the first review remain repaired

| Defect | Repair | Witness on the final sources | Rows that failed on the sources of fe87584 |
|---|---|---|---|
{repairs}

The last column is that of the note of commit 655ded6: `old_behavior.py` ran the witnesses of that commit on the {len(SOURCES)} sources of commit fe87584{f" ({old_all} rows; `{OLD}/{OLD_RUN}`)" if old_run else ""}, and the folder of that evidence is left as it is. The script and its output list the adaptations that made those witnesses callable on the old modules. {old_txt}

The design note said that a recomputed interval is compared with a readable quarantined manifest. The worker records the hashes of such a manifest in its event row and compares a recomputed interval only with the hashes that kept window diagnostics name for it, after a repair. `DESIGN.md` now says so: the statement was narrowed, and the broader comparison was not implemented.

## {len(SOURCES)} sources changed; the {n_frozen} reviewed files and the numerical functions are unchanged

| Source | SHA-256 | Role |
|---|---|---|
{srct}

| Evidence | SHA-256 |
|---|---|
{evt}

`checks.json`, `report_witness.json` and `run_witnesses.json` each name these four source hashes{', as do `fixture.json` and `' + ARRAYS + '`' if fx else ''}. `prep_build.py` writes this note only if they do, if the worker, launcher and report hashes inside them agree with the sources, and if no file of the folder outside `{OLD}/` and `{OLD2}/` holds the SHA-256 of an earlier version: {n_git} hashes of earlier committed versions of the sources and of the files of this folder, this note excepted, were taken from git, among them the four source hashes of commits fe87584 and 655ded6, and {n_list} from the lists of versions that were never committed ({tick(lists)}), and none occurs. The files of the pre-launch gate of the benchmark that lie in this folder ({tick(n for n in PRELAUNCH if os.path.exists(os.path.join(HERE, n)))}) are no evidence of the worker: they are scanned as well, and their own earlier versions are not among these hashes. The worker pins number {len(ck['pins'])}: those of the deep block and the worker. The {n_frozen} files of `release_pins` in `notes/2026-11-28_kaiti_tdcsdeep_review/release_audit.json` are at their hashes (`frozen_ok` in `checks.json`).

{files_txt}

Against commit 655ded6, by syntax tree, the sources differ as follows. {fc_txt} Of the {len(numf)} worker functions that the numerical check of her second review lists (`numerical_checks.py`), {num_same} are identical, docstring included, to those of commit fe87584.

## The refreshed arrays equal those of the worker of 655ded6

{arr_txt}

## Arithmetic order is the accepted one inside the kernel calls and is checked around them

Reused unchanged: `r1_tdcs.run_tdcs` with `branch_setup`, `intervention` and the case builder, the accumulator merge and window statistics of `r1_stage3`, the spectral and ridge functions of `r1_tdcs`, `r1_q2` and `r1_q2natc`, `r1_observe` and `hemodynamics.linear_exact`, the compact carrier diagnostics through `r1_tdcsdeep.recompute_compact`, the archive writer, and the coordinator `r1_tdcsdose_run` with the acceptance of `r1_tdcsdose`. New: the checkpoint chain with its verification, refusal and repair, the block observer `lin_block`, the streamed demodulation, the window stage with its verification and the retirement of fast traces, the FC estimand, the staged final stage, the launcher entries and the report. The order of arithmetic is that of the accepted chain by construction where an accepted function is called on the same arrays: every integration step, the storage filters, the accumulators, the band statistics and the normalization mean `float(np.mean(.))` on the samples assembled in time order. It is checked, not guaranteed, in these places: the bookkeeping around the kernel call (loop witness); the crossing estimator, whose statements are repeated per window with time axes built from the absolute sample index (bitwise against the accepted worker on one schedule); the window views with a moved origin that the accepted spectral and ridge functions receive (same witness, and the column ranges of the production schedule in the index witness); the block form of the observer (bitwise in the witnesses, and against the accepted functions in every record); the streamed demodulation (bitwise when given the accepted means, to rounding in its production form); and the incoming signal of the diagnostics (row order against BLAS, to rounding).

## Integration is the accepted function in the accepted order

`r1_tdcs.run_tdcs` is called once per {seg_s:.0f}-s segment with the arguments of `r1_tdcs.run_record_tdcs`. On one case of {lo['steps']:,} steps and {lo['segments']} segments the new loop and the accepted loop give bitwise equal streams (filtered rate, modal projection, raw rate, filtered incoming signal, delivered deviation), final states, accumulators and onset diagnostics.

## A reloaded record equals an uninterrupted one at every checkpoint

One case of {int(t_tot)} s with {sch['windows']} windows of {sch['window_s']:.0f} s and checkpoints every {sch['checkpoint_s']:.0f} s was integrated twice under distinct identities: once in one object, once with a new object, which reads only committed files, for every interval ({co['objects']['R']} objects, {co['attempts']['R']} attempts in its lineage). The two case hashes and all manifests differ; the numerical content does not.

| Checkpoint | Number | State file bitwise | Every file bitwise |
|---|---:|---:|---:|
{bk}

All {len(co['window_diagnostics_bitwise'])} window diagnostics, the waveforms and final observer states of {len(co['waveforms'])} parcels, and all {co['archives']['arrays']} archive arrays are bitwise equal, and the numerical fingerprints of the two continuation records are equal. A third record of the same numerical case ended after {it['attempts']} attempts: an unfinished write without manifest ({nact('unfinished_write')}), a finished but unpublished interval ({nact('unpublished')}; each time the recomputed interval reproduced the hashes of the quarantined manifest), a published interval without its window diagnostics, diagnostics committed without retirement, an unfinished diagnostics directory, and {len(it['final_stage'])} interruptions of the final stage (before the archive, after the journal, during publication). {len(it['quarantined'])} directories went to quarantine, {it['retired_log']} fast-trace files were retired and every one was released by a verified diagnostics manifest. The last call completed by publishing the staged outputs in {it['last_call']['wall_s']:.2f} s without integration, and the archive equals the uninterrupted one in every array.

As a process, the worker ran one record uninterrupted, restarted itself as a new process at {pr['restarted_as_new_process']['attempts'] - 2} declared steps and before the final stage ({pr['restarted_as_new_process']['attempts']} attempts, one process id), and was terminated by SIGTERM with {pr['terminated_and_continued']['intervals_kept']} intervals committed and continued by a second process ({pr['terminated_and_continued']['attempts']} attempts); the three records are equal under the comparison that the benchmark report uses. The first two keep their committed chains after publication (`continuation.keep_chain`): read from disk, both chains verify against their genesis with {pcd['records'][0]['files_hashed']} and {pcd['records'][1]['files_hashed']} files hashed again, and the file hashes of all {pcd['intervals_with_equal_files']} intervals and of the window diagnostics are equal between them. The largest worker process of this witness peaked at {pr['largest_child_peak_rss_gb']:.2f} GB.

## {n_ref} altered sets are refused and nothing in them changes

A committed set of {len(rf['set']['intervals'])} intervals with one window, its diagnostics and {rf['set']['retired']} retired files was copied and altered {n_ref} times: flipped bytes in a state file, a data file and a manifest; a truncated state file; a missing, a duplicated and a foreign interval; other sources, other references, another format; a missing file not released; a retirement log without release; a release by unverified diagnostics; an unlisted file; another case; rejected diagnostics; altered window diagnostics and diagnostics that name other input files; {len(rel_real)} releases added to the diagnostics manifest under the legitimate hash of the file they name (a slow stream, a fast trace of the boundary interval, a state file); and an unfinished directory alone, which is moved to quarantine unread while the record starts at step 0. Each copy is refused with its reason; apart from the refusal report that is added, no file of a copy changes.

## A refused tail is repaired by one explicit command that deletes nothing

`r1_tdcslong.py repair <case> <out_dir> <scratch_root> <SHA-256 of the newest refusal report>` answers one named refusal. It requires the genesis on disk to equal the genesis of the case under the current sources, keeps the leading intervals and window diagnostics that verify, moves every other entry of the chain and of the diagnostics to the quarantine folder, and writes a report and an event row. The record command then recomputes the tail; an interval that kept diagnostics had read must be reproduced with the same file hashes. A set of {len(rp['set']['intervals'])} intervals with {len(rp['set']['windows_committed'])} windows, {len(rp['set']['intervals_with_retired_traces'])} of them with retired fast traces, was copied and altered:

| Alteration | Intervals kept | Window diagnostics kept | Entries moved to quarantine | Archive arrays equal to the uninterrupted record | No file lost by the repair |
|---|---:|---:|---:|---:|---|
{rpt}

Each of these {len(done)} copies was refused without change, repaired, and completed with one repair in its lineage and the numerical fingerprint of the uninterrupted record; each keeps its quarantine and reports after publication, and a further record command returns the published result and changes no file. {len(stay)} copies stay as they are, because the repair is refused: a record of other sources, a hash that is not that of the newest refusal report, and a record without refusal. In one further copy the kept diagnostics were made to name another hash for an interval to be recomputed: the record command is {again['second_call']} before that interval is committed.

## The block observer is bitwise the accepted observer

`lin_block` equals `hemodynamics.linear_exact` bitwise for a nonzero constant, a step and a drive-like input under {ncuts} block partitions, down to single-sample blocks at, before and after the step, with equal final states; the accepted function and a dense matrix-exponential reference agree to {e(dense)}. The {len(ob['wrong_treatments_exposed'])} wrong boundary treatments are exposed on the constant and on the step: a state reset by {e(wrong['state_reset'][0])} and {e(wrong['state_reset'][1])}, a skipped bridging interval by {e(wrong['bridging_skipped'][0])} and {e(wrong['bridging_skipped'][1])}, a duplicated boundary sample by {e(wrong['boundary_duplicated'][0])} and {e(wrong['boundary_duplicated'][1])}, relative to the largest output. In the records the accepted functions `r1_observe.bold` and `hemodynamics.linear_exact` were applied to the whole series of every parcel: mean, total, local and incoming waveform agree bitwise in {co['observer_identity']['U']['total']} of {co['observer_identity']['U']['nodes']} parcels. The normalization mean of a record is the accepted expression `float(np.mean(.))` on the assembled interval; the exactly rounded sum differs from it by at most {e(co['mean_exact_max_rel'])} in relative terms. Component closure passes at the accepted tolerance (waveform {e(co['closure']['U']['waveform_max_rel'])}).

For the arm ({ar['field_end_mv']:+.1f} mV on the pinned means of its baseline) the reference normalization equals the baseline means bitwise, the shadow chain equals the baseline's over {ar['shadow']['links']} links, and the own mean of the target is {ar['normalization']['target_own_over_reference']:.4f} times the reference mean. The affine relation reproduces the two-pass coefficients to {e(ar['affine']['affine_max_rel'])}; plain rescaling misses them by {e(ar['affine']['plain_rescaling_max_rel'])}. Both are consistency checks on stored coefficients, which come from the two-pass run.

## Window indices carry the retained origin

With the retained origin at {ix['convention']['retained_origin_s']:.0f} s the first retained sample lies at {ix['convention']['first_retained_sample_abs_s']} s, window [{w0[0]:.0f}, {w0[1]:.0f}) s selects the 0.5-ms indices [{ix['rows'][0]['filtered_0p5ms'][0]}, {ix['rows'][0]['filtered_0p5ms'][1]}), its first sample lies at {ix['rows'][0]['first_sample_abs_s']} s, and the sample at {w0[1]:.0f} s opens the next window. For all {len(ix['rows']) - 1} windows and the normalization interval the accepted mask selects exactly the integer ranges on the three grids of the production schedule ({ix['steps']:,} steps, {ix['checkpoints']} checkpoints). The worker repeats this check when it opens a record. The accepted ridge function reads the guarded interval of each of the {len(ix['guarded_intervals'])} windows at the same columns on the whole record and on the window view that the worker passes to it, {ix['guard_columns'][0]} columns inside either end of the window.

## The stream reader keeps at most {c['store']['maps_limit']} files mapped

A row and a block assembled across {c['store']['interval_files']} interval files equal the reference arrays while at most {c['store']['maps_limit']} files stay mapped; the process gains {max(c['store']['descriptors_added'])} descriptors. A full record has {RET / ck_s:.0f} retained intervals with several stream files each, so the final stage does not depend on the limit of open files of the launching shell.

## Streamed demodulation equals the accepted one bitwise when given its means

Given the record means of the accepted function, the stream reproduces `r1_q2natc.demod_stream` bitwise in all four series and in the time vector, for the committed segments, with the context reloaded through the state container, for blocks of {odd:,} columns and for one block ({bw['committed_segments']['samples']} samples). The production form removes the record mean after filtering. Against the accepted function its largest relative difference is {e(pf['waveform_max_rel']['a'])} in the rate envelope and {e(pf['waveform_max_rel']['s'])} in the slow rate; per guarded window the envelope and slow-rate powers and band coefficients differ by at most {e(pf['largest'])}, and the compact carrier diagnostics by at most {e(max(pf['compact_diagnostics_max_rel'].values()))}, with equal status fields. For a mean of {syn['large_mean_weak_carrier']['mean']:.1f} under a carrier whose envelope is {env:.5f} the largest difference on the input scale is {e(syn['large_mean_weak_carrier']['largest'])}, where the stream without the correction would be off by {e(syn['large_mean_weak_carrier']['without_correction_on_input_scale']['a'])}; for two tones it is {e(syn['two_tones']['largest'])}. On the witness record the complete target diagnostic from the retained target traces agrees with the continuous reference to {e(tg['largest'])}, the comparison the benchmark report applies to the full record.

The incoming signal in the kernel's row order equals the kernel's own value bitwise at every sampled step. The BLAS product of the accepted diagnostics differs from it by at most {e(ib['max_abs'])} on values up to {ib['max_abs_C']:.1f} ({e(ib['max_rel'])} relative) over every retained sample of {ib['parcels_compared']} parcels, and the incoming demodulate by {e(ib['demodulate_max_rel']['c'])}; rate-based outputs are bitwise unaffected. Each record reports this difference (`incoming_blas_max_abs_diff`).

## On one schedule the long worker reproduces the accepted worker

The accepted worker `r1_tdcs.record_tdcs` and the long worker ran one case of {len(ws['B']['win_abs'])} windows. Of {ac['shared_arrays']} shared arrays {ac['bitwise']} are bitwise equal, among them all {ac['primary_arrays']} arrays of coefficients, powers, flags, normalization, window statistics, crossing estimator, slow spectra, ridge, delivered-input statistics and states. The other {len(ac['rounding'])} differ by at most {e(ac['rounding_largest'])}: {rnd}. They are the demodulation fields (mean removed after filtering), the Welch powers that involve the incoming signal (row order against BLAS) and one centered RMS that the accepted worker reduces on the all-parcel matrix. Arrays only in the accepted archive are the quantities named absent in `meta.absent` of the long archive, and two bookkeeping arrays.

## The case options change only the outputs they govern

One case ran with the default options and with the identity check and the all-parcel demodulation export off, the modal phase statistics on and the target's crossing times not stored. All {op['intervals_equal']} committed intervals are equal. The {op['shared_arrays']} shared archive arrays are equal except {', '.join('`' + x + '`' for x in op['arrays_differing'])}, which the option leaves empty, and the second archive adds {', '.join('`' + x + '`' for x in op['arrays_only_in_variant'])}. Both records pass the launcher's acceptance.

## Window diagnostics are verified before a fast trace is released

Each window's diagnostics are read back and checked against statistics recomputed from the committed traces without the diagnostic functions (rate mean, RMS and extrema of every parcel, two band powers of the target); the largest relative difference over the {len(wv)} windows of the witness record is {e(wv_max)} and the extrema are equal. Only a manifest with a passing verification releases files, and the last interval of a window is kept for the boundary sample of the next. At every opening the diagnostics are verified again: manifest, file hash, the lists of the files they read and release, which must be those that the layout gives for the window, and the hashes of those files.

## The report reproduces the independent calculator to rounding

`r1_tdcslong_report.py` holds its own estimand code. Fed the same window covariances, powers and resolution masks as `confirmation_estimands.py` (`{rw['reference']['sha256'][:16]}`) at dimensions {' x '.join(str(x) for x in f1['dimensions'])}, it agrees to {e(f1['largest_abs_difference'])} in every value per initialization key, mean, interval and standard error, with the same bootstrap index array. An unresolved parcel leaves its edge unassessed in both and the other {rw['checks']['reference_unresolved_edge']['edges_assessed']} edges assessed; an unresolved baseline target leaves the paired power effect of its initialization key unassessed in both while absolute powers stay. Fewer than {an['draws']} initialization keys, a nonfinite covariance, two records of one cell, an incomplete design, an arm of another baseline and a differing shadow chain are refused. The two saved witness records are admitted; the worker's trajectory covariance, FC, power and mean-window FC agree with the report and with the calculator to {e(rec_dev)}, and {n_alt} altered copies are refused. The secondary rate and drive powers, each under the low-band flags of its own signal, {sec_txt} (its `power_effects` and `summarize_paired`); an unresolved rate at the target leaves the rate interaction of its key unassessed and the drive and primary interactions assessed.

The report admits a phase before it reads a record of it (`admit_phase`). On the {ph['admitted']['records']} saved fixture records, taken as a design of {len(ph['admitted']['keys'])} keys, {len(ph['admitted']['states'])} tonic state and {len(ph['admitted']['arms'])} arms under a witness configuration, both phases are admitted and the report runs to its end; {n_ph_alt} altered phases are refused: a manifest of another configuration, kind or report script, a queue that is not the declared one, a case of another release, a ledger that is not closed, holds two releases or ends in a stop, a ledger row of another archive, and a zeroed worker pin. The three contrast states of that configuration coincide, so its state interactions are zero by construction, and it is no confirmation result. The report's path on the {cfg['trajectories']}-record design has not run, since no such design exists.

## The launcher keeps the reviewed coordinator and refuses a launch without measured gates

The coordinator `r1_tdcsdose_run.py` is at its reviewed hash and its {len(ru['coordinator_17'])} and {len(ru['gate_and_failure'])} witnesses pass unchanged on dummy processes; its defaults are {ru['guards']['workers']} workers, {ru['guards']['stagger_s']:.0f}-s stagger, memory levels {ru['guards']['mem_start2']} and {ru['guards']['mem_run']}, {ru['guards']['worker_ceiling_gb']:.0f} GB per worker and {ru['guards']['sum_ceiling_gb']:.0f} GB combined. {len(gates)} refusals of the launch gate and of the gates files pass on a manifest under labeled nonproduction gates: with no gates file a plan is refused, and gates that name failed, changed or foreign evidence are refused. The acceptance admits the saved baseline and arm and refuses {n_acc} altered results, cases and files. `gates_benchmark.json` is derived from the fixture and `gates.json` only from the completed, admitted benchmark; {'the first exists and the second does not' if gb else 'neither exists'}. Gates are refused when their evidence was measured on other worker pins or when a value is absent, not finite or not positive.

The elapsed budget belongs to the queue of a manifest and is cumulative over the attempts of a release. On a witness ledger with a budget of {cb['budget_s']:.0f} s and a record estimate of {cb['record_estimate_s']:.0f} s, closed blocks of {cb['spent_after_attempts'][1]:.0f} s and {cb['spent_after_attempts'][2] - cb['spent_after_attempts'][1]:.0f} s leave {cb['remaining_after_attempts'][1]:.0f} s and then {cb['remaining_after_attempts'][2]:.0f} s; the third attempt is refused, blocks of another release do not count, and a closed block without elapsed time refuses the attempt. The production gates hold one budget for each phase, for {pg['the_assembled_block_under_its_own_cases']['phase_records']['base']} baselines and {pg['the_assembled_block_under_its_own_cases']['phase_records']['arm']} arms.

{fixture_txt}## The confirmation configuration is declared and hashed

`confirmation_config.json` (SHA-256 above) declares {cfg['trajectories']} trajectories: {len(st)} tonic states, {len(cfg['arms'])} field arms ({arms_txt} mV) and the {len(keys)} initialization keys {keys[0]}-{keys[-1]}, none of which occurs in a file name under `notes/` or the scratch root or in a frozen source, with the hashes of their state vectors. The worker's check of an initial vector passes for all {sum(k['initial']['finite'] and k['initial']['rates_strictly_inside'] and k['initial']['sha_equal'] for k in cfg['keys'])} of them: the states are finite, and the initial rates lie strictly inside the sigmoid range (0 to {cfg['keys'][0]['initial']['sigmoid_range'][1]:g}, the kernel's `R_MAX`), between {min(k['initial']['pyramidal_rate'][0] for k in cfg['keys']):.2f} and {max(k['initial']['pyramidal_rate'][1] for k in cfg['keys']):.2f} for the pyramidal population and between {min(k['initial']['pv_rate'][0] for k in cfg['keys']):.2f} and {max(k['initial']['pv_rate'][1] for k in cfg['keys']):.2f} for the PV population, without clipping.

| State | Increment (s^-1) | Value | Equivalent offset (mV) | Nominal reference distance (mV) | Nominal effective input (s^-1) |
|---|---|---:|---:|---:|---:|
{statet}

The primary contrasts take {an['deeper_state']} as the deeper state and {an['current_state']} as the current one, with {an['intermediate_state']} secondary; resampling uses seed {an['bootstrap']['seed']} and {an['bootstrap']['resamples']:,} resamples. The benchmark uses initialization key {cfg['benchmark']['key']} and is no confirmation draw. No confirmation case file, queue or record has been written.

## Every witness reruns with one command and stays below {ck['largest_process_peak_rss_gb']:.2f} GB per process

`sh notes/2026-11-28_klaus_tdcslong/run_witnesses.sh` runs the three commands from `manuscript/code/ping` with one thread, after the gated fixture, whose saved records the report witness reads. `../.venv/bin/python r1_tdcslong_check.py check` runs the groups below in separate processes: {t_ck[0]:.0f} s in all, largest process {ck['largest_process_peak_rss_gb']:.2f} GB. `../.venv/bin/python r1_tdcslong_report.py --witness`: {t_rw[0]:.1f} s, {t_rw[1] / 1e9:.2f} GB. `../.venv/bin/python r1_tdcslong_run.py witness`: {t_ru[0]:.0f} s, {t_ru[1] / 1e9:.2f} GB; the script runs it twice and times the second pass, whose entry `evidence_now` reads the evidence files that the launch gate requires, its own file of the first pass among them, and lists {len(ru['evidence_now']['problems'])} problems. The wall times, and the peaks of the report and launcher witnesses, are those of `/usr/bin/time -l`, saved in the `time_*.txt` files; its largest resident set covers the process and the children it waited for. The run started with {n_other} processes of other `r1_tdcs` programs on the machine and a one-minute load average of {load[0]} (`machine_state.txt`), so the wall times were measured {'beside other jobs' if n_other else 'on a machine without other simulation jobs'}. After the script, each under `/usr/bin/time -l`, `old_behavior_655ded6.py` runs the witnesses on the sources of commit 655ded6 ({timefile(TIMES2[0])[0]:.0f} s, {timefile(TIMES2[0])[1] / 1e9:.2f} GB) and `arrays_vs_655ded6.py` compares the arrays ({timefile(TIMES2[1])[0]:.0f} s, {timefile(TIMES2[1])[1] / 1e9:.2f} GB); neither integrates a trajectory.

| Witness | Content | Result | Wall (s) | Peak RSS of its process (GB) | Command |
|---|---|---|---:|---:|---|
{table}

## The benchmark is planned for one full record and its restarted twin

Not run. {plan_txt}`bench-plan` writes two cases on initialization key {bd['key']} at the native state without field ({bd['t_total_s']:.0f} s, {bd['checkpoints']} checkpoints each), both retaining the target's raw rate and incoming input: one uninterrupted, one that restarts itself as a new process at {rxs[0]:.0f} s ({bd['restart_point_kinds'][0]}), at {rxs[1]:.0f} s ({bd['restart_point_kinds'][1]}) and before the final stage. `bench` runs both under the coordinator with the {ru['guards']['stagger_s']:.0f}-s stagger and samples the scratch size beside it; `bench-report` first admits the block (queue, manifest, submitted cases, closed ledger with every job row inside its single attempt, artifacts, worker pins); it then requires equal numerical content of every interval and archive array, verifies the two kept chains from disk and compares the file hashes of every interval and window, compares the complete target diagnostic and the slow signals with the continuous reference, and accepts the resource measurement only from healthy monitors within the coverage tolerance; `gates` writes the production gates from that evidence. Both records keep their committed chains after publication, about {kept_gb:.0f} GB each by array arithmetic. No command removes them: they stay until the benchmark is accepted and backed up, and their retirement is a separate decision. A termination by signal with a continuation block is exercised by the fixture, not by the benchmark.

Predicted for one record, {T:.0f} simulated and {RET:.0f} retained seconds. Time: {pred_wit / 60:.0f} min from the rates of the witness record ({rate['integration']:.3f} s per simulated second of integration with in-step demodulation, {rate['windows']:.3f} s per scored second of window diagnostics, {rate['analysis']:.3f} s per retained second of final stage), and {pred_led[0] / 60:.0f}-{pred_led[1] / 60:.0f} min from the rates in the {len(dn['ledgers'])} ledgers of the accepted short-record blocks ({comp['records']} records).{fix_pred} Disk: {disk:.1f} GB of scratch per worker, of which {2 * comp['bytes_r'] / 1e9:.1f} GB are the 0.5-ms signals, plus {tgt_gb:.2f} GB for the target traces of the benchmark. Memory: the mask check of the production grid peaks at {mask_peak:.2f} GB (measured); the final stage is assumed to hold {SERIES_HELD} whole-parcel series ({mem_final:.1f} GB) and the demodulation twice ({mem_demod:.1f} GB). The disk and the last two memory figures are array arithmetic, not measurements, and the times are extrapolations from {int(t_tot)}-s records.

## Her decisions on the {len(decided)} choices of the first review are applied

{num(decided)}

## Her decisions on the {len(settled)} choices that the note of 655ded6 left open are applied

{num(settled)}

## {len(decisions)} decisions are open, each with a recommendation

{num(decisions)}

## The implementation departs from the protocol and the design in {len(deviations)} points

{num(deviations)}

## {nv_head}

{notver}
"""
    bad = [h[:12] for h in sup if h in txt]
    if draft:
        open(draft, "w").write("DRAFT, not a note\n\n" + txt); print("draft written to", draft, "| superseded hashes in the text:", bad); return
    if bad:
        raise SystemExit(f"freeze refused: the note would hold superseded hashes {bad}")
    open(os.path.join(HERE, "README.md"), "w").write(txt); print("README.md written,", len(txt.split()), "words; sources", {k.split("/")[-1]: v[:12] for k, v in src.items()}, "| superseded hashes checked:", n_git, "from git,", n_list, "from the list")


if __name__ == "__main__":                                                      # a third argument writes a draft to that path and refuses nothing: for the development of this script, never for the note
    main(sys.argv[1], (sys.argv[2] or None) if len(sys.argv) > 2 else None, sys.argv[3] if len(sys.argv) > 3 else None)
