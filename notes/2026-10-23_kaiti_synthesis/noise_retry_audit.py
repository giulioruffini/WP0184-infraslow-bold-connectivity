"""Review attempt-2 resource changes and saved evidence; no neural trajectories."""
from pathlib import Path
import ast
import copy
import hashlib
import json
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "manuscript/code/ping"))
import r1_noise_ens as ne


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    folder = Path(ne.OUT)
    driver = ROOT / "manuscript/code/ping/r1_noise_ens.py"
    old = subprocess.check_output(["git", "show", "bc7ec20:manuscript/code/ping/r1_noise_ens.py"], cwd=ROOT, text=True)
    functions = lambda src: {n.name: ast.dump(n, include_attributes=False) for n in ast.parse(src).body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    before, after = functions(old), functions(driver.read_text())
    changed = sorted(k for k in before if before[k] != after.get(k))
    added = sorted(set(after) - set(before))
    assert changed == sorted(["requirements", "identifiers_unused", "plan_main", "_run_record", "fixture_main", "witness_main", "run_main"]), changed
    assert added == ["monitored"]
    man = json.loads((folder / "manifest.json").read_text())
    old_man = json.loads(subprocess.check_output(["git", "show", "bc7ec20:notes/2026-10-23_klaus_noiseens/manifest.json"], cwd=ROOT, text=True))
    pins = ne._pins()
    changed_pins = [k for k in set(old_man["pins"]) | set(pins) if old_man["pins"].get(k) != pins.get(k)]
    assert changed_pins == ["manuscript/code/ping/r1_noise_ens.py"], changed_pins
    assert len(pins) == 108
    qp = folder / "queue.json"
    cases = json.loads(qp.read_text())["queue"]
    assert sha(qp) == old_man["queue_sha256"] and man["declared"] == old_man["declared"]
    problems = ne.launch_problems(man, cases, str(qp), pins)
    assert not problems, problems
    assert ne.RSS_CEILING_GB == {"ping": 45.0, "sl": 40.0}
    assert man["requirements"]["rss_ceiling_gb"] == ne.RSS_CEILING_GB
    for model in ne.RSS_CEILING_GB:
        assert man["requirements"][model]["rss_ceiling_gb"] == ne.RSS_CEILING_GB[model]
    evidence = {nm: json.loads((folder / (nm + ".json")).read_text()) for nm in ("checks", "fixture", "witnesses", "report_witnesses")}
    assert all(v["pass_all"] for v in evidence.values())
    assert all(evidence[nm]["pins"] == pins for nm in ("checks", "fixture"))
    fixtures = []
    for row in evidence["fixture"]["rows"]:
        cid = row["id"]
        c = json.loads((Path(ne.FIX_DIR) / "cases" / (cid + ".json")).read_text())
        res = json.loads((Path(ne.FIX_DIR) / "results" / (cid + ".json")).read_text())
        ok, arc, reasons = ne.verify_record(c, res, ne.FIX_DIR, row["exit_code"], row["breach"])
        assert ok and not reasons and not ne.scratch_left(cid, ne.FIX_SCRATCH)
        assert row["rss_ceiling_gb"] == ne.RSS_CEILING_GB[c["model"]]
        bad = copy.deepcopy(c)
        bad["release"] = "wrong-release-audit"
        assert not ne.verify_record(bad, res, ne.FIX_DIR, 0, None)[0]
        fixtures.append(dict(id=cid, accepted=ok, archive=arc, rss_gb=row["rss_monitor_max_gb"], ceiling_gb=row["rss_ceiling_gb"]))
    assert len(fixtures) == 4
    original_monitor, previous_limit = ne.sl._monitored, ne.sl.RSS_CEILING_GB
    seen = []
    try:
        def mock(cmd, deadline, logf):
            seen.append(ne.sl.RSS_CEILING_GB)
            return 0, 0.0, None
        ne.sl._monitored = mock
        for model in ("ping", "sl"):
            assert ne.monitored([], 0, None, model)[3] == ne.RSS_CEILING_GB[model]
            assert ne.sl.RSS_CEILING_GB == previous_limit
        def raises(cmd, deadline, logf):
            raise RuntimeError("audit monitor exception")
        ne.sl._monitored = raises
        try:
            ne.monitored([], 0, None, "ping")
        except RuntimeError as exc:
            assert str(exc) == "audit monitor exception"
        else:
            raise AssertionError("exception swallowed")
        assert ne.sl.RSS_CEILING_GB == previous_limit
    finally:
        ne.sl._monitored = original_monitor
        ne.sl.RSS_CEILING_GB = previous_limit
    assert seen == [45.0, 40.0]
    inventory = json.loads((folder / "attempt1_6c2b2a1/scratch_inventory.json").read_text())
    preserved = []
    for f in inventory["files"]:
        path = ROOT / f["path"]
        assert path.stat().st_size == f["bytes"] and sha(path) == f["sha256"], path
        preserved.append(f)
    assert len(preserved) == 6 and sum(f["bytes"] for f in preserved) == inventory["total_bytes"]
    assert not list(Path(ne.SCRATCH).glob("*")), "active scratch not empty"
    assert not (folder / "ledger.json").exists(), "retry ledger already exists"
    assert not list((folder / "cases").glob("*")), "active submitted cases not empty"
    files = [driver, ROOT / "manuscript/code/ping/r1_noise_ens_report.py"] + [folder / nm for nm in (
        "manifest.json", "queue.json", "checks.json", "fixture.json", "witnesses.json", "report_witnesses.json",
        "wait_and_run.sh", "attempt1_6c2b2a1/scratch_inventory.json", "attempt1_6c2b2a1/ledger.json")]
    out = dict(reviewed_commit="1040ad9", changed_functions=changed, added_functions=added,
        source_pin_count=len(pins), changed_source_pins=changed_pins, queue_and_declared_cases_unchanged=True,
        launch_problems=problems, fixtures=fixtures, monitor_selection=seen, monitor_restoration_pass=True,
        monitor_termination_witnesses=evidence["witnesses"]["monitor"], preserved_scratch=preserved,
        preserved_scratch_bytes=inventory["total_bytes"], active_scratch_and_cases_empty=True,
        free_gb=ne.s3b.free_gb(), new_neural_trajectories=0,
        release_pins={str(p.relative_to(ROOT)): sha(p) for p in files})
    Path(__file__).with_suffix(".json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps({k: out[k] for k in ("source_pin_count", "changed_source_pins", "launch_problems", "monitor_selection", "preserved_scratch_bytes", "free_gb", "new_neural_trajectories")}, indent=2))


if __name__ == "__main__":
    main()
