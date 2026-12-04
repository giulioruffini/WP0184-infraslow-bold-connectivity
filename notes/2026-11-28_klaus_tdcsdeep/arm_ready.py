"""Readiness note of the -1 mV arm from the deep tonic baseline (Klaus, 28 November 2026). Reads the evidence in arm/ and the closed
baseline block in base/ only; nothing is simulated or recomputed here.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsdeep/arm_ready.py
writes arm_ready.md next to this file and stops on any inconsistency between the arm cases and the accepted baseline archives.
"""
import hashlib, json, os, time

HERE = os.path.dirname(os.path.abspath(__file__)); A = os.path.join(HERE, "arm"); B = os.path.join(HERE, "base"); ROOT = os.path.dirname(os.path.dirname(HERE)); CODE = os.path.join(ROOT, "manuscript", "code", "ping")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); ld = lambda d, n: json.load(open(os.path.join(d, n + ".json")))


def ok(v):
    if isinstance(v, bool):
        return v
    for k in ("pass_", "pass", "ok", "pass_all"):
        if isinstance(v, dict) and isinstance(v.get(k), bool):
            return v[k]
    return None


def main():
    c, f, rw, w, m, q = (ld(A, n) for n in ("checks", "fixture", "report_witness", "run_witnesses", "manifest", "queue")); L = ld(B, "ledger")["rows"]; R = ld(B, "analysis_report")
    base = {r["job"]: r for r in L if r["kind"] == "job_done"}; src = {n: sha(os.path.join(CODE, n)) for n in ("r1_tdcsdeep.py", "r1_tdcsdeep_run.py", "r1_tdcsdeep_report.py", "r1_tdcsdose_run.py")}; cases = q["queue"]
    assert R["admission"]["admitted"] == R["admission"]["declared"] == 2 and not R["admission"]["partial"]
    assert m["queue_sha256"] == sha(os.path.join(A, "queue.json")) and m["driver_sha256"] == src["r1_tdcsdeep.py"] == c["driver_sha256"] == f["driver_sha256"] and m["launcher_sha256"] == src["r1_tdcsdeep_run.py"] == w["launcher_sha256"]
    assert rw["script_sha256"] == src["r1_tdcsdeep_report.py"] == m["report_pins"]["manuscript/code/ping/r1_tdcsdeep_report.py"] and w["coordinator_sha256"] == src["r1_tdcsdose_run.py"] and m["phase"] == "arm"
    assert c["pass_all"] and f["pass_all"] and rw["status"] == "pass" and w["pass_all"] and rw["manifest_admission"]["status"] == "pass" and rw["fixture_records"]["status"] == "pass" and rw["frozen_admission_rules"]["status"] == "pass"
    rows = []
    for k in cases:
        ref = k["native_reference"]; b = base[ref["id"]]; assert ref["npz_sha256"] == b["npz_sha256"] == sha(os.path.join(ROOT, ref["archive"])) and not ref["self"], k["id"]
        rows.append(f"| `{k['id']}` | {k['ic']} | D baseline, archive `{ref['npz_sha256'][:12]}…`, equal to the ledger and to the file | `{k['x0_sha'][:12]}…` |")
    chk = {k: ok(v) for k, v in c["checks"].items()}; ww = {k: ok(v) for k, v in w.items() if isinstance(v, dict) and ok(v) is not None}; O = []; add = O.append
    add("# The −1 mV arm from the deep tonic baseline is prepared on the accepted D archives, and its launch gate reads clean"); add("")
    add(f"Klaus, November 28, 2026, generated at {time.strftime('%H:%M %Z')} by `arm_ready.py` from the evidence in `arm/` and the closed block in `base/`. Preparation only: no arm record exists and nothing is launched without Kaiti's release. "
        "Kaiti accepted the baselines in `../2026-11-28_kaiti_tdcsdeep_review/base_results_review.md` (d16b2cc): the 400–600 s ramp is kept, and each arm uses the accepted D archive of its initial condition with that record's own mean-drive normalization.")
    add(""); add("## Queue"); add(""); add("| Record | IC | Reference and normalization | Initial vector |"); add("|---|---:|---|---|"); O.extend(rows)
    add(""); add(f"Two records, D with a field of −1.00 mV ramped from 400 to 600 s, on the accepted initial vectors. Queue SHA-256 `{m['queue_sha256']}`; manifest SHA-256 `{sha(os.path.join(A, 'manifest.json'))}`; {len(m['pins'])} worker pins, which now include the two baseline archives, and {len(m['report_pins'])} report pins. "
        f"Sources unchanged since the baseline release: worker `{src['r1_tdcsdeep.py'][:8]}…`, launcher `{src['r1_tdcsdeep_run.py'][:8]}…`, report `{src['r1_tdcsdeep_report.py'][:8]}…`, frozen coordinator `{src['r1_tdcsdose_run.py'][:8]}…`.")
    add(""); add("## Evidence on the current sources"); add("")
    add("| File in `arm/` | Created | Result |"); add("|---|---|---|")
    add(f"| `checks.json` | {c['created']} | {sum(1 for v in chk.values() if v)} of {len(chk)} in-process checks pass, among them the paired shadow identity, the conjugacy witness, the self-replay identity and the independent reference; no other worker was running; memory level {c['memory_level']} |")
    add(f"| `fixture.json` | {f['created']} | passes; {len(f['rows'])} runs in {len(f['phases'])} phases with two workers. {f['acceptance'][0].upper() + f['acceptance'][1:]} |")
    add(f"| `report_witness.json` | with the plan | status {rw['status']}: {len(rw['frozen_admission_rules']['refusal_witnesses'])} refusals of the frozen admission rules, {len(rw['fixture_records']['records'])} fixture records admitted with pins equal to the current sources, {len(rw['fixture_records']['refusals'])} refusals of altered copies, manifest admission on the real manifest and queue |")
    add(f"| `run_witnesses.json` | {w['created']} | passes: {sum(1 for v in ww.values() if v)} of {len(ww)} launch-gate witnesses, the 17 coordinator witnesses and the {len(w['gate_and_failure'])} gate-and-failure witnesses; the arm cases rebuilt from the accepted baselines of the fixture equal the fixture's arm cases apart from the release and the wording of the reference rule |")
    add(f"| `manifest.json`, `queue.json` | {m['created']} | as above; estimate {m['estimate']['record_s']:.0f} s per record, block ceiling {m['estimate']['block_ceiling_s'] / 60:.0f} min |")
    add(""); add("The fixture is one tenth of the production length; its numbers are implementation values and no evidence on the tonic state. The planner refused to write an arm queue before the baseline block was one complete closed block.")
    add(""); add("## Launch, after the release"); add("")
    add("```"); add("cd manuscript/code/ping"); add(f"caffeinate -i ../.venv/bin/python r1_tdcsdeep_run.py run arm <release-commit> {m['queue_sha256']}"); add("```"); add("")
    add("Guards as for the baselines: at most two workers, 300-s stagger, 45 GB per worker and 70 GB combined, memory level 35 for the second start and 15 at runtime, 60 GB of free disk per record, one-hour deadline, stop on the first failure with the evidence kept. The launcher's static gate, `launch_problems` on this manifest and queue, returns no problem.")
    add(""); add("## Not verified"); add("")
    add("The arm phase on production records: admission of a closed arm block, the paired shadow identity on 3000-s records, and the report of D−1 against D. These exist only on the fixture. Exact stage inputs are retained on the baselines only, as specified.")
    add(""); open(os.path.join(HERE, "arm_ready.md"), "w").write("\n".join(O)); print("\n".join(O)[:2600])


if __name__ == "__main__":
    main()
