"""Readiness note of the arm phases of the upper-state control U (Klaus, 28 November 2026). Reads the evidence in neg/ and pos/, the
closed baseline block in base/ and the timelines of arm_prepare.sh; nothing is simulated or recomputed here.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsup/arms_ready.py [neg] [pos]
writes arms_ready.md next to this file for the named phases (default: those whose evidence is complete) and stops on any inconsistency
between the arm cases and the baseline archives, or between the evidence and the sources on disk.
"""
import hashlib, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); B = os.path.join(HERE, "base"); ROOT = os.path.dirname(os.path.dirname(HERE)); CODE = os.path.join(ROOT, "manuscript", "code", "ping")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest(); ld = lambda d, n: json.load(open(os.path.join(d, n + ".json")))
EVID = ("checks", "fixture", "report_witness", "run_witnesses", "manifest", "queue"); FIELD = dict(neg="−1.00", pos="+1.00"); NAME = dict(neg="U−1", pos="U+1")
SRC = ("r1_tdcsup.py", "r1_tdcsup_run.py", "r1_tdcsup_report.py", "r1_tdcsdose_run.py")


def ok(v):
    if isinstance(v, bool):
        return v
    for k in ("pass_", "pass", "ok", "pass_all"):
        if isinstance(v, dict) and isinstance(v.get(k), bool):
            return v[k]
    return None


def timeline(ph):
    """Wall time and peak resident set size of each step, from the lines that arm_prepare.sh wrote."""
    out = {}
    for ln in open(os.path.join(HERE, "arm_prep_logs", ph + ".timeline")):
        p = ln.split()
        if len(p) > 6 and p[3] == "end":
            out[p[5]] = dict(ended=p[1], exit=int(p[7]), wall_s=int(p[9]), rss_gb=(int(p[12]) / 1e9 if p[12].isdigit() else None))
    return out


def main():
    phases = [a for a in sys.argv[1:] if a in FIELD] or [ph for ph in ("neg", "pos") if all(os.path.exists(os.path.join(HERE, ph, n + ".json")) for n in EVID)]
    L = ld(B, "ledger")["rows"]; base = {r["job"]: r for r in L if r["kind"] == "job_done"}; assert any(r["kind"] == "block_done" and r.get("stopped") is None for r in L) and len(base) == 2
    src = {n: sha(os.path.join(CODE, n)) for n in SRC}; bman = ld(B, "manifest"); O = []; add = O.append; rep = os.path.join(B, "analysis_report.json")
    assert bman["driver_sha256"] == src["r1_tdcsup.py"] and bman["launcher_sha256"] == src["r1_tdcsup_run.py"] and bman["report_pins"]["manuscript/code/ping/r1_tdcsup_report.py"] == src["r1_tdcsup_report.py"], "sources differ from the baseline manifest"
    import importlib; sys.path.insert(0, CODE); R = importlib.import_module("r1_tdcsup_run")
    add(f"# The arm phase{'s' if len(phases) > 1 else ''} {' and '.join(NAME[p] for p in phases)} of the upper-state control {'are' if len(phases) > 1 else 'is'} prepared on the two accepted U archives, and {'their launch gates read' if len(phases) > 1 else 'its launch gate reads'} clean"); add("")
    add(f"Klaus, November 28, 2026, generated at {time.strftime('%H:%M %Z')} by `arms_ready.py` from the evidence in {' and '.join('`' + p + '/`' for p in phases)}, the closed block in `base/` (release `{L[0]['release']}`) and the timelines of "
        "`arm_prepare.sh`. Preparation only: no arm record exists, and nothing is launched without Kaiti's release of each phase. She accepted the baselines and kept both arms in `../2026-11-28_kaiti_tdcsup_review/base_results/results_review.md` (commit `49d309e`). "
        f"The sources are those of the baseline release, byte for byte: worker `{src['r1_tdcsup.py'][:8]}…`, launcher `{src['r1_tdcsup_run.py'][:8]}…`, report `{src['r1_tdcsup_report.py'][:8]}…`, frozen coordinator `{src['r1_tdcsdose_run.py'][:8]}…`.")
    for ph in phases:
        A = os.path.join(HERE, ph); c, f, rw, w, m, q = (ld(A, n) for n in EVID); cases = q["queue"]; tl = timeline(ph); qp = os.path.join(A, "queue.json")
        assert m["queue_sha256"] == sha(qp) and m["driver_sha256"] == src["r1_tdcsup.py"] == c["driver_sha256"] == f["driver_sha256"] and m["launcher_sha256"] == src["r1_tdcsup_run.py"] == w["launcher_sha256"], ph
        assert rw["script_sha256"] == src["r1_tdcsup_report.py"] == m["report_pins"]["manuscript/code/ping/r1_tdcsup_report.py"] and w["coordinator_sha256"] == src["r1_tdcsdose_run.py"] and m["phase"] == ph == c["phase"] == f["phase"] == rw["phase"] == w["phase"], ph
        assert c["pass_all"] and f["pass_all"] and rw["status"] == "pass" and w["pass_all"] and rw["manifest_admission"]["status"] == "pass" and rw["fixture_records"]["status"] == "pass" and rw["frozen_admission_rules"]["status"] == "pass", ph
        assert c["pins"] == m["pins"] == f["pins"], ph
        R.ex.configure(ph); problems = R.launch_problems(ph, m, qp); assert problems == [], (ph, problems)
        add(""); add(f"## Phase `{ph}`: {NAME[ph]}, a field of {FIELD[ph]} mV from the upper tonic state"); add("")
        add("| Record | IC | Field (mV) | Reference and normalization | Initial vector |"); add("|---|---:|---:|---|---|")
        for k in cases:
            ref = k["native_reference"]; b = base[ref["id"]]; assert ref["npz_sha256"] == b["npz_sha256"] == sha(os.path.join(ROOT, ref["archive"])) and not ref["self"], k["id"]
            assert abs(float(k["field"]["u_mv"]) - float(FIELD[ph].replace("−", "-"))) < 1e-12 and k["field"]["tonic"]["p_u_per_s"] == bman["tonic"]["p_u_per_s"], k["id"]
            add(f"| `{k['id']}` | {k['ic']} | {format(k['field']['u_mv'], '+.2f').replace('-', '−')} | U baseline, archive `{ref['npz_sha256'][:12]}…`, equal to the ledger and to the file | `{k['x0_sha'][:12]}…` |")
        chk = {k: ok(v) for k, v in c["checks"].items()}; ww = {k: ok(v) for k, v in w.items() if isinstance(v, dict) and ok(v) is not None}
        add(""); add(f"Two records at the tonic input p_U = {bman['tonic']['p_u_per_s']!r} s⁻¹ of the baselines with a field of {FIELD[ph]} mV ramped from 400 to 600 s, on the accepted initial vectors; the first 400 s repeat the baseline (paired shadow identity). "
                     f"Queue SHA-256 `{m['queue_sha256']}`; manifest SHA-256 `{sha(os.path.join(A, 'manifest.json'))}`; {len(m['pins'])} worker pins, which include the two baseline archives, and {len(m['report_pins'])} report pins. "
                     "The launcher's static gate, `launch_problems` on this manifest and queue, returns no problem.")
        add(""); add("| Step | Ended | Wall (s) | Peak RSS of the largest process of the step (GB) | Result |"); add("|---|---|---:|---:|---|")
        row = lambda s, txt: add(f"| {s} | {tl[s]['ended']} | {tl[s]['wall_s']} | {tl[s]['rss_gb']:.2f} | {txt} |")
        row("check", f"`checks.json`: {sum(1 for v in chk.values() if v)} of {len(chk)} in-process checks pass on the worker pins of this phase; other workers at the check: {len(c['other_workers'])}; memory level {c['memory_level']}")
        row("fixture", f"`fixture.json`: passes; {len(f['rows'])} runs in {len(f['phases'])} phases with two workers; other workers at its start: {len(f['other_workers_at_start'])}")
        row("plan", f"`manifest.json`, `queue.json`: written; the planner requires the baseline block to be one complete closed block")
        row("report_witness", f"`report_witness.json`: status {rw['status']}; {len(rw['frozen_admission_rules']['refusal_witnesses'])} refusals of the frozen admission rules, {len(rw['fixture_records']['records'])} fixture records admitted, "
                              f"{len(rw['fixture_records']['refusals'])} refusals of altered copies, manifest admission on the real manifest and queue")
        row("run_witness", f"`run_witnesses.json`: pass_all {w['pass_all']}; {sum(1 for v in ww.values() if v)} of {len(ww)} launch-gate witnesses, the coordinator witnesses and the {len(w['gate_and_failure'])} gate-and-failure witnesses")
        fx = [r for r in f["rows"] if r.get("rss_monitor_max_gb")]
        add(""); add(f"Fixture workers: peak RSS {min(r['rss_monitor_max_gb'] for r in fx):.2f} to {max(r['rss_monitor_max_gb'] for r in fx):.2f} GB per worker over {len(fx)} runs. The fixture is one tenth of the production length; its numbers are implementation values and no evidence on the tonic state.")
        add(""); add("```"); add("cd manuscript/code/ping"); add(f"caffeinate -i ../.venv/bin/python r1_tdcsup_run.py run {ph} <release-commit> {m['queue_sha256']}"); add("```")
    add(""); add("## Guards and order"); add("")
    add("Guards as for the baselines: at most two workers, 300-s stagger, 45 GB per worker and 70 GB combined, memory level 35 for the second start and 15 at runtime, 60 GB of free disk per record, one-hour deadline, stop on the first failure with the evidence kept. "
        "The two arm blocks run one after the other, each on its own release, with the fixture permissions withdrawn and no other simulation worker on the machine.")
    add(""); add("## Not verified"); add("")
    add("The arm phases on production records: admission of a closed arm block, the paired shadow identity on 3000-s records, and the report of an arm against its U baseline. These exist only on the fixture. Exact stage inputs are retained on the baselines only, as specified. "
        + ("The base report was written through `base_report_wrapper.py`; the arm reports use the pinned command, whose function `mean_drive_terms` finds the array it needs in the U baselines. That path has run on the fixture only."
           if (os.path.exists(rep) and json.load(open(rep)).get("wrapper")) else ""))
    add(""); open(os.path.join(HERE, "arms_ready.md"), "w").write("\n".join(O)); print("\n".join(O)[:3000])


if __name__ == "__main__":
    main()
