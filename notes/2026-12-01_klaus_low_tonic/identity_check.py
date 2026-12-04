"""Identity checks of the preparation of the lower-tonic extension, read only; writes identity_check.json.

    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_low_tonic/identity_check.py [--exports]

It imports no simulation module, starts nothing and writes only its record (a temporary folder outside the repository holds the files
that `patch` writes). Every count and hash is read here from the files, from git or from the syntax trees.

    frozen        the five frozen sources at the SHA-256 of the brief, each equal to its blob at HEAD; no path of the completed study,
                  of a frozen source or of another r1_* source differs between the commit of the brief and HEAD or is modified in
                  the work tree; the 72 archives of the completed study, their continuation records and the 24 pinned means at the
                  hashes of their ledger rows; with --exports also its 72 all-parcel exports, which takes minutes; no file of that
                  folder, tracked or not, with a modification time after that of the brief
    derivation    each derived file is its source with its patch: `patch` applied to the source gives the derived file byte for byte;
                  by syntax tree, which functions are identical to the source (docstring included), which changed, which were added
                  and which removed
    numerical     the worker and the coordinator are the frozen files; the worker pins of the plan are those of the two manifests of
                  the completed study and of the admitted benchmark; the function that starts a worker (run_main) and the acceptance
                  are identical to the source, so that the differences lie in configuration, identity, queue and analysis selection
    cases         every planned baseline case against the submitted original-tonic baseline case of the same key: the differences are
                  the identity and the declared tonic state, and nothing else; the initial vectors are those of the brief
    plan          the queue and the manifest of phase base: block name, phase, configuration, gates, budget, sources, launch command;
                  the phase folder holds the queue and the manifest and nothing else
    identifiers   the declared identifiers of the extension against those of the completed study
"""
import ast, hashlib, json, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); D = os.path.relpath(HERE, ROOT); PING = "manuscript/code/ping"; STUDY = "notes/2026-11-28_klaus_tdcslong"; BRIEF_COMMIT = "e931017"
FROZEN = {f"{PING}/r1_tdcslong.py": "9a97f18138c5ad7e7851d6dd5b58d056e1de290965b60671ba4b0a0b74f34e4a", f"{PING}/r1_tdcslong_check.py": "12b4bfc4bcde397bd0356d71f0d33aac1c1db90acc6e50a5ce2e893f8cfbb8d6",
          f"{PING}/r1_tdcslong_run.py": "4b5d5d41f6daefffcd0f509a02af1e4c19e6ea478940a2e49c4de49db9392afc", f"{PING}/r1_tdcslong_report.py": "3364d6feb0633def1e3c9eb62dcc5c7127d94116289b83d8b3c56c8de9e4b6e1",
          f"{PING}/r1_tdcsdose_run.py": "0a87671de5de906761c4761273c43d6afcd6411739e2351b08d21836d383fcff"}
STUDY_CONFIG = f"{STUDY}/confirmation_config.json"; STUDY_CONFIG_SHA = "e6321338b5154f01998bfb1b1298afb6d76e0fbf36a1cbf9a713084a780a5b05"; SPEC = "notes/2026-12-01_kaiti_low_tonic_extension/SPEC.md"; SPEC_SHA = "c7f47aab0335ae9545246242a820e8e058e56ee9a831dde93d27f369d262400b"
VECTORS = {1405: "45d850e5db702975f9862a1b82f3cccf9b0ae6cd1f85fde479dee12c1cf941ff", 1406: "3c5110472c306131d9378fa5aa253c2f296ce3a5cd7601be697dd8387c84af3b", 1407: "dee7219543d562af9ec3e09d2a7c19098eb62e67183fc464e918ca2ce147bc94",
           1408: "920e33591b95d9699e85718acd15cd9a4a1689b7a7d36693946595553ef39396", 1409: "fc28cfaf1dd75b62a80e9ee86a402905fe01f1e5b77f2d9c0ed5c2ef58551c09", 1410: "efc0f726d453335ac5aac100cf3ec6f5250d504c2b90ae4904fb7819c81885c9",
           1411: "ab4de3b49ef0921778de9aa6e7e191e6d30c0725e7fa38d7f04ea25d24f8b60b", 1412: "842f1d6e3609d1c41ce46cb5dc1f5d736fff9be350f998e13cd62c070aa0d424"}       # the eight keys and the SHA-256 of their initial vectors, from the brief
DERIVED = ((f"{PING}/r1_tdcslow_run.py", f"{PING}/r1_tdcslong_run.py", f"{D}/patches/r1_tdcslow_run.patch"), (f"{PING}/r1_tdcslow_check.py", f"{PING}/r1_tdcslong_check.py", f"{D}/patches/r1_tdcslow_check.patch"),
           (f"{D}/phase_gate.py", f"{STUDY}/phase_gate.py", f"{D}/patches/phase_gate.patch"), (f"{D}/phase_close.py", f"{STUDY}/phase_close.py", f"{D}/patches/phase_close.patch"),
           (f"{D}/arm_plan_check.py", f"{STUDY}/arm_plan_check.py", f"{D}/patches/arm_plan_check.patch"), (f"{D}/queue_admission_check.py", f"{STUDY}/arm_queue_admission_check.py", f"{D}/patches/queue_admission_check.patch"))
NEW = (f"{PING}/r1_tdcslow.py", f"{PING}/r1_tdcslow_report.py")                 # new files without a source file: the identity module, and the report, which imports the pinned report
CASE_IDENTITY = ("block", "id", "id_prefix", "release", "spec_notes", "variant"); TONIC_STATE = ("dp_per_s", "mv_equivalent", "state")
NUMERICAL = ("run_main", "accept", "record_binding", "admit_block", "attempt_lineage", "ledger_state", "phase_cases", "start_row", "done_row", "attempt_budget", "budget_spent", "load_gates", "runtime", "gates_provenance", "evidence_problems",
             "compare_twins", "compare_chains", "target_reference")     # launcher functions that start, accept, admit and compare records: required identical to the source


def sha(p):
    h = hashlib.sha256()
    with open(os.path.join(ROOT, p), "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


J = lambda p: json.load(open(os.path.join(ROOT, p)))
git = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True)


def functions(path):
    """Every function and class of a source file by qualified name, with the dump of its syntax tree (docstring included)."""
    out = {}
    def walk(body, prefix):
        for x in body:
            if isinstance(x, (ast.FunctionDef, ast.ClassDef)):
                out[prefix + x.name] = ast.dump(x)
                if isinstance(x, ast.ClassDef):
                    walk(x.body, prefix + x.name + ".")
    walk(ast.parse(open(os.path.join(ROOT, path)).read()).body, ""); return out


def derivation(derived, source, patch, tmp):
    """One derived file against its source and its patch."""
    target = os.path.join(tmp, os.path.basename(derived)); r = subprocess.run(["patch", "-s", "-o", target, os.path.join(ROOT, source)], stdin=open(os.path.join(ROOT, patch)), capture_output=True, text=True, cwd=tmp)
    same = bool(r.returncode == 0 and os.path.isfile(target) and open(target, "rb").read() == open(os.path.join(ROOT, derived), "rb").read()); a = functions(source); b = functions(derived); txt = open(os.path.join(ROOT, patch)).read().splitlines()
    ident = sorted(k for k in a if k in b and a[k] == b[k]); changed = sorted(k for k in a if k in b and a[k] != b[k])
    return dict(derived=derived, derived_sha256=sha(derived), source=source, source_sha256=sha(source), patch=patch, patch_sha256=sha(patch), patch_reproduces_the_derived_file=same, patch_hunks=sum(1 for ln in txt if ln.startswith("@@")),
                lines_removed=sum(1 for ln in txt if ln.startswith("-") and not ln.startswith("---")), lines_added=sum(1 for ln in txt if ln.startswith("+") and not ln.startswith("+++")), functions_of_the_source=len(a), identical=len(ident), changed=changed,
                added=sorted(k for k in b if k not in a), removed=sorted(k for k in a if k not in b), identical_names=ident)


def case_difference(new, ref):
    """Where a planned case differs from a submitted case of the completed study: top-level keys, keys of field, keys of field.tonic."""
    top = sorted(k for k in set(new) | set(ref) if k != "field" and new.get(k) != ref.get(k)); fn, fr = new["field"], ref["field"]; fld = sorted(k for k in set(fn) | set(fr) if k != "tonic" and fn.get(k) != fr.get(k))
    ton = sorted(k for k in set(fn["tonic"]) | set(fr["tonic"]) if fn["tonic"].get(k) != fr["tonic"].get(k)); return dict(case=top, field=fld, tonic=ton)


def main():
    t0 = time.time(); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), script_sha256=sha(f"{D}/identity_check.py"), git_head=git("rev-parse", "--short", "HEAD").stdout.strip(), brief_commit=BRIEF_COMMIT, checks={})
    # ---- frozen
    blob = lambda p: git("rev-parse", f"HEAD:{p}").stdout.strip(); disk = lambda p: git("hash-object", "--", p).stdout.strip(); fr = {p: dict(sha256=sha(p), expected=h, blob_at_head_equals_disk=bool(blob(p) and blob(p) == disk(p))) for p, h in FROZEN.items()}
    others = sorted(p for p in git("ls-files", "--", f"{PING}/r1_*.py", f"{PING}/sampler_nb.py", f"{PING}/nodes.py").stdout.split() if not os.path.basename(p).startswith(("r1_tdcslow", "r1_tdcssweep")))
    guarded = [STUDY] + others; changed = [p for p in git("diff", "--name-only", BRIEF_COMMIT, "HEAD", "--", *guarded).stdout.split() if p]; dirty = [ln for ln in git("status", "--short", "--", *guarded).stdout.splitlines() if ln.strip() and not ln.startswith("??")]
    t_brief = os.path.getmtime(os.path.join(HERE, "PREP_BRIEF.md")); every = [os.path.join(dp, f) for dp, _, fs in os.walk(os.path.join(ROOT, STUDY)) for f in fs]; newer = sorted(os.path.relpath(x, ROOT) for x in every if os.path.getmtime(x) > t_brief)
    arch = {}; cont = {}; means = {}; exports = {}; with_exports = "--exports" in sys.argv[1:]
    for ph in ("base", "arm"):
        for r in J(f"{STUDY}/{ph}/ledger.json")["rows"]:
            if r.get("kind") == "job_done":
                arch[r["job"]] = bool(sha(f"{STUDY}/{ph}/records/{r['job']}.npz") == r["npz_sha256"]); cont[r["job"]] = bool(sha(f"{STUDY}/{ph}/continuation/{r['job']}.json") == r["continuation_sha256"])
                if r.get("normalization_sha256"):
                    means[r["job"]] = bool(sha(f"{STUDY}/{ph}/norm/{r['job']}.json") == r["normalization_sha256"])
                if with_exports:
                    exports[r["job"]] = bool(sha(f"{STUDY}/{ph}/demod/{r['job']}.npz") == r["diagnostic_export_sha256"])
    out["checks"]["frozen"] = dict(sources=fr, other_sources_guarded=len(others), tracked_files_of_the_completed_study=len(git("ls-files", "--", STUDY).stdout.split()), paths_changed_since_the_brief=changed, tracked_paths_modified_in_the_work_tree=dirty,
                                   configuration_of_the_completed_study=dict(sha256=sha(STUDY_CONFIG), expected=STUDY_CONFIG_SHA), specification=dict(sha256=sha(SPEC), expected=SPEC_SHA), archives_of_the_completed_study=len(arch), archives_at_the_hash_of_their_ledger_row=sum(arch.values()),
                                   files_of_the_completed_study=len(every), files_modified_after_the_brief_was_written=newer[:5], files_modified_after_the_brief=len(newer), brief_written=time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(t_brief)),
                                   exports_at_the_hash_of_their_ledger_row=([sum(exports.values()), len(exports)] if with_exports else None),
                                   continuation_records_at_the_hash_of_their_ledger_row=[sum(cont.values()), len(cont)], pinned_means_at_the_hash_of_their_ledger_row=[sum(means.values()), len(means)],
                                   pass_=bool(all(v["sha256"] == v["expected"] and v["blob_at_head_equals_disk"] for v in fr.values()) and not changed and not dirty and sha(STUDY_CONFIG) == STUDY_CONFIG_SHA and sha(SPEC) == SPEC_SHA and len(arch) == 72 and all(arch.values()) and all(cont.values()) and len(means) == 24 and all(means.values()) and not newer and all(exports.values())))
    # ---- derivation
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcslow_idc_") as tmp:
        der = {os.path.basename(d): derivation(d, s, p, tmp) for d, s, p in DERIVED}
    run = der["r1_tdcslow_run.py"]; num_ok = [f for f in NUMERICAL if f in run["identical_names"]]
    out["checks"]["derivation"] = dict(der, new_files={p: sha(p) for p in NEW}, pass_=bool(all(v["patch_reproduces_the_derived_file"] for v in der.values())))
    # ---- numerical path
    cfg = J(f"{D}/low_tonic_config.json"); man = J(f"{D}/base/manifest.json"); queue = J(f"{D}/base/queue.json")["queue"]; mb = J(f"{STUDY}/base/manifest.json"); ma = J(f"{STUDY}/arm/manifest.json"); bench = J(f"{STUDY}/bench/benchmark.json")
    pins = man["pins"]; psha = hashlib.sha256(json.dumps(pins, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    out["checks"]["numerical"] = dict(worker=dict(file=man["driver"], sha256=man["driver_sha256"], frozen=FROZEN[f"{PING}/r1_tdcslong.py"]), coordinator=dict(file=man["runtime"]["coordinator"], sha256=man["runtime"]["coordinator_sha256"], frozen=FROZEN[f"{PING}/r1_tdcsdose_run.py"]),
                                      worker_pins=len(pins), worker_pins_sha256=psha, equal_to_the_base_manifest_of_the_completed_study=bool(pins == mb["pins"]), equal_to_the_arm_manifest_of_the_completed_study=bool(pins == ma["pins"]),
                                      equal_to_the_admitted_benchmark=bool(pins == (bench.get("admission") or {}).get("pins")), frozen_map_equal=bool(man["frozen"] == mb["frozen"]), gates_carried_forward=man["gates_provenance"]["carried_forward"],
                                      gates_sources_changed_since_the_benchmark=man["gates_provenance"]["sources_changed_since_the_benchmark"], gates_worker_pins_equal=man["gates_provenance"]["worker_pins_equal"],
                                      launcher_functions_identical_to_the_source=dict(required=list(NUMERICAL), identical=num_ok), worker_command_in_the_launcher=sum(1 for ln in open(os.path.join(ROOT, f"{PING}/r1_tdcslow_run.py")) if 'os.path.join(HERE, "r1_tdcslong.py"), "record"' in ln))
    n_ = out["checks"]["numerical"]; n_["pass_"] = bool(n_["worker"]["sha256"] == n_["worker"]["frozen"] == pins.get(man["driver"]) and n_["coordinator"]["sha256"] == n_["coordinator"]["frozen"] and n_["equal_to_the_base_manifest_of_the_completed_study"]
                                                        and n_["equal_to_the_arm_manifest_of_the_completed_study"] and n_["equal_to_the_admitted_benchmark"] and n_["frozen_map_equal"] and n_["gates_worker_pins_equal"] is True and num_ok == list(NUMERICAL) and n_["worker_command_in_the_launcher"] == 2)
    # ---- cases
    scfg = J(STUDY_CONFIG); base0 = {b["key"]: b["id"] for b in scfg["baselines"] if b["state"] == cfg["reference"]["state"]}; rows = []
    for c in queue:
        ref = J(f"{STUDY}/base/cases/{base0[c['ic']]}.json"); d_ = case_difference(c, ref)
        rows.append(dict(id=c["id"], key=c["ic"], original_tonic_case=ref["id"], differs=d_, x0_sha=c["x0_sha"], x0_sha_of_the_brief=VECTORS.get(c["ic"]), dp_per_s=c["field"]["tonic"]["dp_per_s"], mv_equivalent=c["field"]["tonic"]["mv_equivalent"], u_mv=c["field"]["u_mv"],
                         self_reference=c["native_reference"].get("self"), ok=bool(d_ == dict(case=list(CASE_IDENTITY), field=[], tonic=list(TONIC_STATE)) and c["x0_sha"] == VECTORS.get(c["ic"]) == ref["x0_sha"])))
    st = cfg["states"][0]
    out["checks"]["cases"] = dict(records=len(rows), rows=rows, allowed_difference=dict(case=list(CASE_IDENTITY), field=[], tonic=list(TONIC_STATE)), keys=[r["key"] for r in rows], state=dict(label=st["label"], mv_equivalent=st["mv_equivalent"], dp_per_s=st["dp_per_s"], dp_fraction=st["dp_fraction"],
                                  tonic_input_per_s=st["tonic_input_per_s"], tonic_input_of_the_specification_per_s=st["tonic_input_of_the_specification_per_s"], native_tonic_input_per_s=st["native_tonic_input_per_s"]),
                                  pass_=bool(len(rows) == 8 and all(r["ok"] for r in rows) and [r["key"] for r in rows] == sorted(VECTORS) and len({r["dp_per_s"] for r in rows}) == 1 and rows[0]["dp_per_s"] == st["dp_per_s"] and st["tonic_input_per_s"] == st["tonic_input_of_the_specification_per_s"]
                                             and st["tonic_input_per_s"] == st["native_tonic_input_per_s"] + st["dp_per_s"] and all(r["u_mv"] == 0.0 and r["self_reference"] is True for r in rows)))
    # ---- plan
    files = sorted(os.listdir(os.path.join(HERE, "base"))); g = man["gates"]; rt = man["runtime"]
    out["checks"]["plan"] = dict(queue_sha256=sha(f"{D}/base/queue.json"), manifest_sha256=sha(f"{D}/base/manifest.json"), manifest_created=man["created"], block=man["block"], phase=man["phase"], kind=man["kind"], records=len(queue), ids=[c["id"] for c in queue],
                                 configuration_sha256=sha(f"{D}/low_tonic_config.json"), manifest_configuration_sha256=man["confirmation_config_sha256"], gates_sha256=sha(f"{D}/gates.json"), manifest_gates_sha256=man["gates_sha256"], est_record_s=g["est_record_s"],
                                 min_free_gb=g["min_free_gb"], budget_s=rt["guards"]["block_ceiling_s"], workers=rt["workers"], stagger_s=rt["guards"]["stagger_s"], sources=man["sources"], sources_on_disk={p: sha(p) for p in man["sources"]}, launch=man["launch"],
                                 specification_pinned=bool(man["spec_pins"].get(SPEC) == SPEC_SHA), files_of_the_phase_folder=files)
    p_ = out["checks"]["plan"]; p_["pass_"] = bool(p_["block"] == "fit_tdcslow" and p_["phase"] == "base" and p_["kind"] == "production" and p_["records"] == 8 and man["queue_sha256"] == p_["queue_sha256"] and man["ids"] == p_["ids"] and p_["configuration_sha256"] == p_["manifest_configuration_sha256"]
                                            and p_["gates_sha256"] == p_["manifest_gates_sha256"] and p_["budget_s"] == cfg["budgets"]["phase_ceiling_s"]["base"] == 18000.0 and p_["sources"] == p_["sources_on_disk"] and len(p_["sources"]) == 6 and "r1_tdcslow_run.py run base" in p_["launch"]
                                            and p_["specification_pinned"] and files == ["manifest.json", "queue.json"] and [b["id"] for b in cfg["baselines"]] == p_["ids"])
    # ---- identifiers
    declared = [b["id"] for b in cfg["baselines"]] + [a["id"] for a in cfg["arms_planned"]]; known = [c["id"] for sub in ("base", "arm", "bench") for c in J(f"{STUDY}/{sub}/queue.json")["queue"]]
    out["checks"]["identifiers"] = dict(declared=len(declared), distinct=len(set(declared)), records_of_the_completed_study=len(known), in_common=sorted(set(declared) & set(known)), prefix=sorted({i.split("native")[0].split("pol050")[0].split("neg050")[0] for i in declared}),
                                        pass_=bool(len(declared) == len(set(declared)) == 24 and not set(declared) & set(known)))
    out["wall_s"] = time.time() - t0; out["pass_all"] = bool(all(v["pass_"] for v in out["checks"].values()))
    json.dump(out, open(os.path.join(HERE, "identity_check.json"), "w"), indent=1); print(json.dumps({k: v["pass_"] for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"]); return out


if __name__ == "__main__":
    sys.exit(0 if main()["pass_all"] else 1)
