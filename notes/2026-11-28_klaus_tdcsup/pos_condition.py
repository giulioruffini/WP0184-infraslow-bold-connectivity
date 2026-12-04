"""Condition check before the launch of the positive arm of the upper-state control U (Klaus, 28 November 2026).

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsup/pos_condition.py <neg-release> <neg-queue-sha256>

Kaiti's prospective release of the positive arm (notes/2026-11-28_kaiti_tdcsup_review/arm_release/release_pos.md) authorizes its launch
only after the negative phase is complete and clean and its original pinned report has admitted it. This script checks those
conditions on neg/ledger.json, neg_report_run.json (written by arm_report.py, which ran the pinned command) and
neg/analysis_report.json, writes pos_condition_check.json and pos_condition_check.md next to this file, and exits 0 only if every
condition holds. It reads; it starts nothing. Neither the sign nor the size of any response of the negative arm is a condition, and a
missing upper carrier under the declared applicability rules is not a failure.
"""
import hashlib, json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); NEG = os.path.join(HERE, "neg"); BASE = os.path.join(HERE, "base")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def main():
    release, queue_sha = sys.argv[1:3]; lp = os.path.join(NEG, "ledger.json"); L = json.load(open(lp))["rows"]; run = json.load(open(os.path.join(HERE, "neg_report_run.json"))); rp = os.path.join(NEG, "analysis_report.json")
    man = json.load(open(os.path.join(NEG, "manifest.json"))); opens = [r for r in L if r["kind"] == "block_open"]; done = [r for r in L if r["kind"] == "job_done"]; ends = [r for r in L if r["kind"] == "block_done"]
    other = sorted({r["kind"] for r in L} - {"block_open", "job_start", "job_done", "block_done"}); C = {}; D = {}
    C["one complete ledger for the negative release"] = len(opens) == 1 and opens[0]["release"] == release and opens[0]["queue_sha"] == queue_sha == sha(os.path.join(NEG, "queue.json")) and opens[0]["manifest_sha"] == sha(os.path.join(NEG, "manifest.json")) and len(ends) == 1
    C["exactly two accepted job_done records, exit 0, no acceptance problem, no breach"] = len(done) == 2 and sorted(r["job"] for r in done) == sorted(man["ids"]) and all(r["exit_code"] == 0 and r["problems"] == [] and r["breach"] is None for r in done)
    C["no failed or skipped job and no other ledger row kind"] = other == [] and len([r for r in L if r["kind"] == "job_start"]) == 2
    C["block_done with no stop, resource stop, coordinator error or ledger error"] = len(ends) == 1 and all(ends[0].get(k) is None for k in ("stopped", "resource_stop", "coordinator_error", "ledger_errors")) and ends[0].get("release") == release
    C["worker witnesses and retention accepted in both records"] = all(r.get("witnesses") and all(r["witnesses"].values()) and (r.get("retention") or {}).get("retired") is True for r in done)
    C["the original pinned report command exited 0 and wrote the report"] = run["exit_code"] == 0 and run["phase"] == "neg" and run["release"] == release and os.path.exists(rp) and run["report_sha256"] == sha(rp) and run["report_script_sha256"] == run["report_script_sha256_after"] == man["report_pins"]["manuscript/code/ping/r1_tdcsup_report.py"]
    D["ledger"] = dict(sha256=sha(lp), rows=len(L), kinds=sorted({r["kind"] for r in L}), block_done={k: ends[0].get(k) for k in ("stopped", "resource_stop", "coordinator_error", "ledger_errors", "wall_s", "max_concurrent", "memory_level_min", "sum_rss_peak_gb")} if ends else None,
                       jobs=[{k: r.get(k) for k in ("job", "exit_code", "problems", "breach", "wall_s", "rss_monitor_max_gb", "npz_sha256", "upper_line_applicable", "shadow_chain_sha256", "witnesses", "retention")} for r in done])
    D["report_run"] = run
    if os.path.exists(rp):
        R = json.load(open(rp)); A = R["admission"]; RB = json.load(open(os.path.join(BASE, "analysis_report.json"))); dn = {r["job"]: r for r in done}; ids = [r["id"] for r in R["records"]]
        LB = {r["job"]: r for r in json.load(open(os.path.join(BASE, "ledger.json")))["rows"] if r["kind"] == "job_done"}; bsha = {str(r["ic"]): LB[r["id"]]["npz_sha256"] for r in RB["records"]}; psi = A.get("paired_shadow_identity") or {}
        C["the report is the output of the pinned command, not of a wrapper"] = not R.get("wrapper")
        C["the report admits 2 of 2 declared records, not partial"] = A["admitted"] == A["declared"] == 2 and A["partial"] is False and A["phase"] == "neg" and sorted(ids) == sorted(man["ids"])
        C["release, queue, manifest and ledger hashes of the admission match"] = A["release"] == release and A["queue_sha256"] == queue_sha and A["manifest_sha256"] == sha(os.path.join(NEG, "manifest.json")) and A["ledger_sha256"] == sha(lp)
        C["paired shadow identity accepted in both records"] = sorted(psi) == sorted(ids) and all(p["chain_sha256"] == dn[i]["shadow_chain_sha256"] and all(p["onset_diagnostics_bitwise"].values()) and p["field_zero_in_shadow"] and p["initial_rates_equal"] and p["differs_after_onset"] for i, p in psi.items())
        C["each arm is referenced to the admitted U archive of its initial condition"] = all(A["references"][str(r["ic"])][1] == bsha[str(r["ic"])] == r["comparison"]["sources"]["native"]["sha256"] for r in R["records"]) if all("native" in r["comparison"]["sources"] for r in R["records"]) \
            else all(A["references"][str(r["ic"])][1] == bsha[str(r["ic"])] for r in R["records"])
        C["physical and observation acceptance in both records"] = all(r["physical"]["physical_nodes"] == 82 and r["physical"]["bold_status_nonzero_nodes"] == 0 for r in R["records"])
        C["required exports admitted with the hashes of the ledger"] = all(A["diagnostic_exports"][i]["sha256"] == dn[i]["diagnostic_export_sha256"] and A["diagnostic_exports"][i]["target_traces_bitwise"] and A["spectral_exports"][i]["sha256"] == dn[i]["spectral_export_sha256"]
                                                                          and A["spectral_exports"][i]["tie"]["pass_"] for i in ids)
        D["admission"] = {k: A[k] for k in ("admitted", "declared", "partial", "release", "phase", "max_concurrent", "queue_sha256", "manifest_sha256", "ledger_sha256")}; D["references"] = A["references"]
        D["upper_line_applicable"] = {i: A["spectral_exports"][i]["applicability"] for i in ids}; D["physical"] = {r["id"]: {k: r["physical"][k] for k in ("physical_nodes", "bold_status_nonzero_nodes", "target_rate_max_over_range")} for r in R["records"]}
    ok = all(C.values()); now = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    json.dump(dict(time=now, negative_release=release, negative_queue_sha256=queue_sha, conditions=C, pass_all=ok, details=D, not_a_condition="the sign or size of any response of the negative arm; a missing upper carrier under the declared applicability rules"),
              open(os.path.join(HERE, "pos_condition_check.json"), "w"), indent=1)
    O = [f"# The conditions for the launch of the positive arm {'hold' if ok else 'do NOT hold'}: the negative block is complete and {'its pinned report admits it' if ok else 'a condition failed'}", "",
         f"Klaus, {now}, written by `pos_condition.py` from `neg/ledger.json` (SHA-256 `{sha(lp)[:16]}…`), `neg_report_run.json` and `neg/analysis_report.json`"
         + (f" (SHA-256 `{sha(rp)[:16]}…`)" if os.path.exists(rp) else "") + f". Negative release `{release}`. The conditions are those of Kaiti's `../2026-11-28_kaiti_tdcsup_review/arm_release/release_pos.md`. "
         "Neither the sign nor the size of a response of the negative arm is a condition, and a missing upper carrier under the declared applicability rules is not a failure.", "", "| Condition | Holds |", "|---|---|"]
    O += [f"| {k[0].upper() + k[1:]} | {'yes' if v else 'NO'} |" for k, v in C.items()]
    O += ["", f"The pinned command ran from {run['started']} to {run['ended']} ({run['seconds']} s) and exited with code {run['exit_code']}; its output is in `{run['log'].split('klaus_tdcsup/')[-1]}`. "
              + ("The positive launch follows through fresh live gates with its own release, queue hash and audit file." if ok else "No positive launch follows; the evidence is kept and reported to Kaiti."), ""]
    open(os.path.join(HERE, "pos_condition_check.md"), "w").write("\n".join(O)); print("\n".join(O)); sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
