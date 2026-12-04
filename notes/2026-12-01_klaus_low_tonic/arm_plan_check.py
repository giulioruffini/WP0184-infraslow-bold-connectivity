"""Checks the plan of phase arm (arm/queue.json, arm/manifest.json) of the lower-tonic extension against the accepted baselines of phase
base, read only, and writes arm_plan_check.json. Derived file: arm_plan_check.py of the completed study (notes/2026-11-28_klaus_tdcslong,
SHA-256 6449c81a...) with the declared diff patches/arm_plan_check.patch: the configuration is low_tonic_config.json, the elapsed budget
is the one the specification declares and is not below the rule of the gates, and the control that needs the increment of another
tonic state takes that of the original state. It has not run, since no baseline of the extension exists.

    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_low_tonic/arm_plan_check.py

It imports no simulation module, starts nothing and writes only its record. The launcher rebuilds the 16 cases from the configuration
and the block of phase base when it plans and again when it launches; this script reads the same bindings by another route: the
files hashed here, the completion rows of the base ledger, and the admission record of the closure (base/admission.json).

Design. The queue holds one record for every key, tonic state and field arm of the configuration, with the field value of the arm and
the tonic increment of the state.

Binding. The reference of every field record is the baseline of its state and key. Its archive hash and its means hash are equal in
four places: the case, the file on disk, the completion row of the base ledger and the admission record. Its case hash is the hash
of the submitted baseline case in the canonical form of the worker (sorted keys, separators "," and ":"). The baseline case stored
in the means file equals the field case in every key that the worker compares before it forms the intervention normalization (MATCH
and MATCH_ON, read from the source of the worker by its syntax tree, and the tonic declaration), so that the refusals of
reference_means are evaluated before a launch. A field case differs from its submitted baseline case in the field value, the arm,
the identifier, the variant, the reference and the release, and in nothing else.

Manifest. It names the queue and its records, equals the manifest of phase base outside the keys of the phase, and its elapsed
budget is the one that the configuration declares for the phase, not below the rule of the gates (records / workers x record
estimate + stagger).

Controls. Each check that reads the plan is run again on a copy of the plan, held in memory, with one change that the check must
refuse: the record names the change, the check and what was refused. pass_all needs every check on the plan as it stands and every
refusal of a control. The controls show that the named checks can fail; they are the changes listed and no survey of all others.

The forecast is arithmetic on the base ledger: the field block has twice the records, so it is taken as twice the elapsed time of the
base block after its stagger, plus one stagger. No field record of full length has run under this worker; the forecast assumes that a
field record costs what a baseline cost.
"""
import ast, collections, functools, hashlib, itertools, json, os, statistics, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); D = os.path.relpath(HERE, ROOT); WORKER = "manuscript/code/ping/r1_tdcslong.py"
sha = functools.lru_cache(maxsize=None)(lambda p: hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()); J = lambda p: json.load(open(os.path.join(ROOT, p)))
canon_sha = lambda o: hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest(); same = lambda a, b: json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
VARIATION = ("/field/u_mv", "/filter/arm", "/id", "/native_reference", "/release", "/variant", "/variant_desc")     # where a field case may differ from its submitted baseline case
PHASE_KEYS = {"created", "declared", "ids", "launch", "phase", "queue_sha256", "runtime"}                              # where the manifest of phase arm differs from that of phase base
PER_RECORD = ("reference_is_an_accepted_baseline", "reference_is_the_baseline_of_the_state_and_key", "reference_paths_are_the_files_of_the_block", "means_hash_equal_in_case_file_ledger_and_admission",
              "archive_hash_equal_in_case_file_ledger_and_admission", "case_hash_is_that_of_the_submitted_baseline", "means_file_matches_the_case_by_the_rule_of_the_worker", "means_well_formed",
              "field_case_differs_from_its_baseline_only_in_the_declared_variation")


def diff(a, b, path=""):
    """Paths at which two JSON values differ; dictionaries are descended, every other value is compared whole."""
    if isinstance(a, dict) and isinstance(b, dict):
        return [p for k in sorted(set(a) | set(b)) for p in diff(a.get(k, "<absent>"), b.get(k, "<absent>"), path + "/" + k)]
    return [] if a == b else [path]


def worker_tuples(names):
    """Module-level tuples of the worker, read from its source without importing it."""
    tree = ast.parse(open(os.path.join(ROOT, WORKER)).read()); out = {}
    for n in tree.body:
        if isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name) and n.targets[0].id in names:
            out[n.targets[0].id] = tuple(ast.literal_eval(n.value))
    return out


def evaluate(cfg, q, man, mb, bq, rows, adm, T):
    """The checks of a plan (queue q, manifest man) against the configuration cfg, the manifest mb, the queue bq and the ledger rows of
    phase base, the admission record adm and the rule T of the worker. Returns (checks, evidence). Reads the files of the baselines."""
    done = {r["job"]: r for r in rows if r["kind"] == "job_done"}; admitted = {r["id"]: r for r in adm["records"]}; base_ids = [c["id"] for c in bq]; ids = [c["id"] for c in q]
    keys = [k["key"] for k in cfg["keys"]]; states = {s["label"]: s for s in cfg["states"]}; arms = {a["arm"]: a["u_mv"] for a in cfg["arms"] if a["arm"] != cfg["analysis"]["baseline_arm"]}
    ok = {}; bad = collections.defaultdict(list); paths = collections.Counter(); assessed = []; cell = lambda c: (c["ic"], c["field"]["tonic"]["state"], c["filter"]["arm"]); state = lambda c: states.get(c["field"]["tonic"]["state"], {})
    ok["records_unique_and_as_many_as_the_design"] = len(q) == len(set(ids)) == len(keys) * len(states) * len(arms)
    ok["one_record_for_every_key_state_and_field_arm"] = sorted(cell(c) for c in q) == sorted(itertools.product(keys, states, arms))
    ok["field_value_of_the_arm"] = all(c["field"]["u_mv"] == arms.get(c["filter"]["arm"]) and c["field"]["u_mv"] != 0.0 for c in q)
    ok["tonic_increment_of_the_state"] = all(c["field"]["tonic"]["dp_per_s"] == state(c).get("dp_per_s") and c["field"]["tonic"]["mv_equivalent"] == state(c).get("mv_equivalent") for c in q)
    for c in q:                                                                # every field record against its accepted baseline
        nr = c["native_reference"]; b = nr.get("id"); cp = f"{D}/base/cases/{b}.json"; mp = f"{D}/base/norm/{b}.json"; ap = f"{D}/base/records/{b}.npz"
        if b not in base_ids or b not in done or b not in admitted or not all(os.path.isfile(os.path.join(ROOT, p)) for p in (cp, mp, ap)):
            bad["reference_is_an_accepted_baseline"].append(c["id"]); continue
        sub = J(cp); nj = J(mp); bc = nj["case"]
        if not (sub["ic"] == c["ic"] == nr.get("realization") and sub["field"]["tonic"] == c["field"]["tonic"] and sub["field"]["u_mv"] == 0.0 and sub["filter"]["arm"] == cfg["analysis"]["baseline_arm"] and nr.get("self") is False):
            bad["reference_is_the_baseline_of_the_state_and_key"].append(c["id"])
        if not (nr.get("means") == mp and nr.get("archive") == ap):
            bad["reference_paths_are_the_files_of_the_block"].append(c["id"])
        if not (nr.get("means_sha256") == sha(mp) == done[b].get("normalization_sha256") == admitted[b].get("normalization_sha256")):
            bad["means_hash_equal_in_case_file_ledger_and_admission"].append(c["id"])
        if not (nr.get("npz_sha256") == sha(ap) == done[b].get("npz_sha256") == admitted[b].get("npz_sha256") == nj.get("npz_sha256")):
            bad["archive_hash_equal_in_case_file_ledger_and_admission"].append(c["id"])
        if not (nr.get("case_sha256") == canon_sha(sub) == canon_sha(bc) and nj.get("id") == b):
            bad["case_hash_is_that_of_the_submitted_baseline"].append(c["id"])
        miss = [k for k in T["MATCH"] if not same(bc.get(k), c.get(k))] + [f"onset.{k}" for k in T["MATCH_ON"] if not same(bc["onset"].get(k), c["onset"].get(k))] + (["field.tonic"] if bc["field"].get("tonic") != c["field"].get("tonic") else [])
        if miss or bc["field"].get("u_mv") != 0.0 or bc["filter"].get("arm") != "native" or not bc["native_reference"].get("self"):
            bad["means_file_matches_the_case_by_the_rule_of_the_worker"].append(dict(id=c["id"], keys=miss))
        status = nj.get("status") or []; assessed.append(sum(1 for s in status if s == 0))
        if len(status) != 82 or len(nj.get("mu_hex") or []) != 82 or [float.fromhex(x) for x in nj["mu_hex"]] != [float(x) for x in nj["mu"]]:
            bad["means_well_formed"].append(c["id"])
        dp = diff(c, sub); paths.update(dp)
        if any(not p.startswith(VARIATION) for p in dp) or not {"/field/u_mv", "/filter/arm", "/id"} <= set(dp):
            bad["field_case_differs_from_its_baseline_only_in_the_declared_variation"].append(dict(id=c["id"], paths=[p for p in dp if not p.startswith(VARIATION)]))
    ok.update({name: not bad[name] for name in PER_RECORD}); uses = collections.defaultdict(set)
    for c in q:
        uses[c["native_reference"].get("id")].add(c["filter"]["arm"])
    ok["every_baseline_is_the_reference_of_both_field_arms"] = sorted(uses) == sorted(base_ids) and all(v == set(arms) for v in uses.values()) and len(q) == len(arms) * len(base_ids)
    ok["worker_rule_read_from_source"] = len(T.get("MATCH", ())) > 0 and len(T.get("MATCH_ON", ())) > 0
    decl = lambda c: dict(id=c["id"], key=c["ic"], state=c["field"]["tonic"]["state"], mv_equivalent=c["field"]["tonic"]["mv_equivalent"], dp_per_s=c["field"]["tonic"]["dp_per_s"], arm=c["filter"]["arm"], u_mv=c["field"]["u_mv"], reference=c["native_reference"].get("id"))
    rt = man["runtime"]; g = rt["guards"]; rule = len(q) / rt["workers"] * rt["est_record_s"] + g["stagger_s"]; differ = {k for k in set(man) | set(mb) if man.get(k) != mb.get(k)}
    ok["manifest_names_the_queue_and_its_records"] = man["queue_sha256"] == sha(f"{D}/arm/queue.json") and man["ids"] == ids and man["phase"] == "arm" and man["kind"] == "production" and man["declared"] == [decl(c) for c in q]
    ok["manifest_equals_that_of_phase_base_outside_the_phase"] = differ == PHASE_KEYS and diff(rt, mb["runtime"]) == ["/guards/block_ceiling_s"]
    ok["budget_is_the_declared_one_and_not_below_the_rule"] = g["block_ceiling_s"] == cfg["budgets"]["phase_ceiling_s"]["arm"] >= rule
    ok["configuration_and_sources_as_on_disk"] = man["confirmation_config_sha256"] == sha(f"{D}/low_tonic_config.json") and all(sha(f) == h for f, h in man["sources"].items()) and man["launcher_sha256"] == sha(man["launcher"])
    ok["base_admission_record_is_of_the_block_as_it_stands"] = bool(adm["pass_all"] is True and adm["admit_block"]["pass_"] is True and adm["admit_phase"]["pass_"] is True and len(adm["records"]) == len(base_ids)
                                                                    and adm["ledger_sha256"] == sha(f"{D}/base/ledger.json") and adm["manifest_sha256"] == sha(f"{D}/base/manifest.json") and adm["queue_sha256"] == sha(f"{D}/base/queue.json"))
    ok["arm_folder_holds_the_plan_alone"] = sorted(os.listdir(os.path.join(HERE, "arm"))) == ["manifest.json", "queue.json"]
    ev = dict(records=len(q), keys=keys, states=sorted(states), field_arms=arms, difference_paths={p: n for p, n in sorted(paths.items())}, assessed_means_per_baseline=[min(assessed), max(assessed)] if assessed else None, worker_rule=T,
              manifest_keys_that_differ_from_phase_base=sorted(differ), failures={k: v for k, v in bad.items() if v}, budget=dict(budget_s=g["block_ceiling_s"], by_the_rule_s=rule, est_record_s=rt["est_record_s"], workers=rt["workers"], stagger_s=g["stagger_s"]))
    return ok, ev


def controls(cfg, q, man, mb, bq, rows, adm, T):
    """One change of the plan per control, on copies held in memory, with the check that must refuse it."""
    copy = lambda o: json.loads(json.dumps(o)); flip = lambda h: ("1" if h[0] == "0" else "0") + h[1:]; out = []; first = q[0]["native_reference"]["id"]; other_state = dict(dp_per_s=0.0)      # the extension declares one tonic state; the control takes the increment of the original state

    def run(name, want, change):
        q2, man2, rows2 = copy(q), copy(man), copy(rows); change(q2, man2, rows2); ok, _ = evaluate(cfg, q2, man2, mb, bq, rows2, adm, T)
        out.append(dict(control=name, must_refuse=want, refused=sorted(k for k, v in ok.items() if v is not True), pass_=ok.get(want) is False))

    def setter(path, value):                                                   # the change "set q[0] at path to value(old)"
        def change(q2, man2, rows2):
            o = q2[0]
            for k in path[:-1]:
                o = o[k]
            o[path[-1]] = value(o[path[-1]])
        return change
    run("a record removed from the queue", "records_unique_and_as_many_as_the_design", lambda q2, m2, r2: q2.pop(5))
    run("a record with another field value", "field_value_of_the_arm", setter(("field", "u_mv"), lambda v: v / 2))
    run("a record with the tonic increment of another state", "tonic_increment_of_the_state", setter(("field", "tonic", "dp_per_s"), lambda v: other_state["dp_per_s"]))
    run("a record that refers to the baseline of another key", "reference_is_the_baseline_of_the_state_and_key", lambda q2, m2, r2: q2[0].__setitem__("native_reference", copy(q2[2 * len(cfg["states"])]["native_reference"])))
    run("a record that refers to a file outside the block", "reference_paths_are_the_files_of_the_block", setter(("native_reference", "means"), lambda v: v.replace("/base/", "/bench/")))
    run("a means hash changed in a case", "means_hash_equal_in_case_file_ledger_and_admission", setter(("native_reference", "means_sha256"), flip))
    run("an archive hash changed in a case", "archive_hash_equal_in_case_file_ledger_and_admission", setter(("native_reference", "npz_sha256"), flip))
    run("an archive hash changed in the completion row of the base ledger", "archive_hash_equal_in_case_file_ledger_and_admission",
        lambda q2, m2, r2: [r.__setitem__("npz_sha256", flip(r["npz_sha256"])) for r in r2 if r["kind"] == "job_done" and r["job"] == first])
    run("a case hash changed in a case", "case_hash_is_that_of_the_submitted_baseline", setter(("native_reference", "case_sha256"), flip))
    run("a record with another time step", "means_file_matches_the_case_by_the_rule_of_the_worker", setter(("dt",), lambda v: v * 2))
    run("a record with another key outside the declared variation", "field_case_differs_from_its_baseline_only_in_the_declared_variation", setter(("ell",), lambda v: v + 0.05))
    run("both records of a baseline on one arm", "every_baseline_is_the_reference_of_both_field_arms", lambda q2, m2, r2: q2[1]["filter"].__setitem__("arm", q2[0]["filter"]["arm"]))
    run("a manifest that names another queue", "manifest_names_the_queue_and_its_records", lambda q2, m2, r2: m2.__setitem__("queue_sha256", flip(m2["queue_sha256"])))
    run("a manifest with another worker pin", "manifest_equals_that_of_phase_base_outside_the_phase", lambda q2, m2, r2: m2["pins"].__setitem__(sorted(m2["pins"])[0], flip(m2["pins"][sorted(m2["pins"])[0]])))
    run("a manifest with another budget", "budget_is_the_declared_one_and_not_below_the_rule", lambda q2, m2, r2: m2["runtime"]["guards"].__setitem__("block_ceiling_s", 2 * m2["runtime"]["guards"]["block_ceiling_s"]))
    run("a manifest of another configuration", "configuration_and_sources_as_on_disk", lambda q2, m2, r2: m2.__setitem__("confirmation_config_sha256", flip(m2["confirmation_config_sha256"])))
    return out


def main():
    cfg = J(f"{D}/low_tonic_config.json"); q = J(f"{D}/arm/queue.json")["queue"]; man = J(f"{D}/arm/manifest.json"); mb = J(f"{D}/base/manifest.json"); bq = J(f"{D}/base/queue.json")["queue"]; rows = J(f"{D}/base/ledger.json")["rows"]
    adm = J(f"{D}/base/admission.json"); T = worker_tuples(("MATCH", "MATCH_ON")); args = (cfg, q, man, mb, bq, rows, adm, T); ok, ev = evaluate(*args); ctl = controls(*args); g = man["runtime"]["guards"]
    done = {r["job"]: r for r in rows if r["kind"] == "job_done"}; walls = [done[c["id"]]["wall_s"] for c in bq]; base_wall = sum(r["wall_s"] for r in rows if r["kind"] == "block_done")
    forecast = (base_wall - mb["runtime"]["guards"]["stagger_s"]) * len(q) / len(bq) + g["stagger_s"]
    ev["forecast"] = dict(base_block_wall_s=base_wall, base_records=len(bq), base_record_wall_s=[min(walls), statistics.median(walls), max(walls)], forecast_s=forecast, forecast_h=forecast / 3600, budget_h=g["block_ceiling_s"] / 3600,
                          share_of_budget=forecast / g["block_ceiling_s"], assumption="a field record costs what a baseline cost in phase base; no field record of full length has run under this worker")
    pins = {f"{D}/arm/manifest.json": sha(f"{D}/arm/manifest.json"), f"{D}/phase_gate.py": sha(f"{D}/phase_gate.py"), f"{D}/base/ledger.json": sha(f"{D}/base/ledger.json"), f"{D}/base/manifest.json": sha(f"{D}/base/manifest.json")}
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), script_sha256=sha(os.path.relpath(os.path.abspath(__file__), ROOT)), arm_queue_sha256=sha(f"{D}/arm/queue.json"), arm_manifest_sha256=sha(f"{D}/arm/manifest.json"),
               base_ledger_sha256=sha(f"{D}/base/ledger.json"), base_manifest_sha256=sha(f"{D}/base/manifest.json"), base_queue_sha256=sha(f"{D}/base/queue.json"), base_admission_sha256=sha(f"{D}/base/admission.json"),
               configuration_sha256=sha(f"{D}/low_tonic_config.json"), worker_sha256=sha(WORKER), checks=ok, controls=ctl, checks_pass=all(v is True for v in ok.values()), controls_refused=all(c["pass_"] for c in ctl),
               pass_all=bool(all(v is True for v in ok.values()) and ctl and all(c["pass_"] for c in ctl)), evidence=ev,
               pins_the_gate_requires_of_the_release_audit=dict(queue_sha256=sha(f"{D}/arm/queue.json"), release_pins=pins, note="besides pass_all true and pins that equal the files; phase_gate.py states the rule"))
    json.dump(out, open(os.path.join(HERE, "arm_plan_check.json"), "w"), indent=1)
    print(json.dumps(dict(created=out["created"], pass_all=out["pass_all"], checks=len(ok), failed=[k for k, v in ok.items() if v is not True], controls=len(ctl), controls_not_refused=[c["control"] for c in ctl if not c["pass_"]], records=len(q),
                          assessed=ev["assessed_means_per_baseline"], forecast_h=round(forecast / 3600, 2), budget_h=round(g["block_ceiling_s"] / 3600, 2)))); sys.exit(0 if out["pass_all"] else 1)


if __name__ == "__main__":
    main()
