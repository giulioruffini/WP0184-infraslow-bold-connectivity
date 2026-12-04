"""Synthetic checks of network82_overnight_analysis_v2 (no archives, no integration). Writes a test record JSON that
the analysis requires (pass, and hashes of this file and of the analysis source).

    ../.venv/bin/python tests/test_overnight_analysis_v2.py <record.json>
"""
import json, os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
import network82_overnight as ov
import network82_overnight_analysis_v2 as v2
from network82_auto import sha

N, K = 82, 91
N1 = int(round(ov.WIN / 1e-3))


def fake(chans, flag=None, missing_const=None, no_cadence=None):
    """chans: {channel: amplitude factor}; flag: {channel: [nodes]} flagged low band (huge total variance);
    missing_const: (channel, node) with E_const absent; no_cadence: channel without native coefficients."""
    g = np.random.default_rng(42); A = {}; rows = {}
    base = {w: g.standard_normal((N, K)) + 1j * g.standard_normal((N, K)) for w in ("W1", "W2")}
    for ch, a in chans.items():
        for key in v2.KEYS:
            for w in ("W1", "W2"):
                lab = v2._lab(ch, key, w); F = a * base[w]
                var = np.full(N, 1e-30)
                for i in (flag or {}).get(ch, []):
                    var[i] = 1e30
                A[f"F1|{lab}"] = F; A[f"var|{lab}"] = var
                if no_cadence != ch:
                    A[f"C05|{lab}"] = F / N1
                for i in range(N):
                    rows[f"{key[0]}/{ch}/{key[1]}/{w}/node{i}"] = dict(E_const=None if missing_const == (ch, i) else 0.0)
    return A, dict(scale=1.0, rows=rows)


RES = []


def check(name, ok, **info):
    RES.append(dict(name=name, status="pass" if ok else "FAIL", **info)); print(name, "pass" if ok else "FAIL", info if info else "")


def run():
    A05, S05 = fake(dict(PING=1.0, SLq=1.0)); A25, S25 = fake(dict(PING=1.0, SLq=1.0))
    pa = v2.pair_analysis(A05, S05, A25, S25, ("PING", "SLq"))
    c = pa["counts"]["SLq"]["bold/full/W1"]
    check("identical_channel_full_level_and_paired_recovery", c["level_recovery"] == N and c["paired_recovery"] == N and c["verified_paired_recovery"] == N)
    fa_ = pa["fc_vs_PING"]["SLq"]["bold/full/W1"]["assessed"]
    check("identical_channel_fc_r_one", abs(fa_["r"] - 1) < 1e-12 and fa_["max_abs_diff"] < 1e-12)
    check("covariance_identity", c["covariance_identity_residual_max"] < 1e-12)
    check("intersection_counts", pa["intersections"]["SLq"]["bold/full"]["level_recovery"]["both_windows"] == N)
    check("channel_pass_needs_all_three", pa["nodes"]["rate/-/W1"]["PING"]["channel_status"] == "pass")

    A05h, S05h = fake(dict(PING=1.0, SLq=0.5)); A25h, S25h = fake(dict(PING=1.0, SLq=0.5))
    c = v2.pair_analysis(A05h, S05h, A25h, S25h, ("PING", "SLq"))["counts"]["SLq"]["rate/-/W2"]
    check("half_amplitude_no_recovery", c["level_recovery"] == 0 and c["raw_within_10pct"] == 0 and abs(c["raw_amp_ratio_median"] - 0.5) < 1e-12)

    # denominator boundary: P_0.5 = 1.01005 P_0.25 fails |P05 - P25| / P25 (0.01005) though it passes / P05 (0.00995)
    A05b, S05b = fake(dict(PING=np.sqrt(1.01005), SLq=np.sqrt(1.01005)))
    t = v2.node_table(A05b, S05b, A25, S25, "PING", ("rate", "-"), "W1")
    check("power_denominator_is_P025", t["power_status"]["status"] == "FAIL" and abs(t["power_status"]["max"] - 0.01005) < 1e-9, max=t["power_status"]["max"])
    A25r, S25r = fake(dict(PING=np.sqrt(1.01005), SLq=1.0))
    t = v2.node_table(A05, S05, A25r, S25r, "PING", ("rate", "-"), "W1")
    check("power_denominator_reverse_passes", t["power_status"]["status"] == "pass" and abs(t["power_status"]["max"] - 0.01005 / 1.01005) < 1e-9, max=t["power_status"]["max"])

    # 0.25-ms record 20% different: both unresolved; raw count stays, recovery labels unclassified (None), not False
    A25c, S25c = fake(dict(PING=1.2, SLq=1.2))
    pa = v2.pair_analysis(A05, S05, A25c, S25c, ("PING", "SLq"))
    cc = pa["counts"]["SLq"]["rate/-/W1"]; rr = pa["recovery"]["SLq"]["rate/-/W1"]
    check("raw_count_separate_and_unresolved_unclassified", cc["raw_within_10pct"] == N and cc["recovery_eligible"] == 0 and cc["level_recovery"] == 0
          and all(x is None for x in rr["level_recovery"]) and all(x is None for x in rr["verified_paired_recovery"]))

    # changed low-band flag at node 3 (flagged only at 0.5 ms) and node 5 screened at both steps
    A05f, S05f = fake(dict(PING=1.0, SLq=1.0), flag=dict(PING=[3, 5])); A25f, S25f = fake(dict(PING=1.0, SLq=1.0), flag=dict(PING=[5]))
    pa = v2.pair_analysis(A05f, S05f, A25f, S25f, ("PING", "SLq"))
    n = pa["nodes"]["rate/-/W1"]["PING"]; fv = pa["fc_vs_PING"]["SLq"]["rate/-/W1"]
    expected = (N - 2) * (N - 3) // 2
    check("changed_flag_fails_channel", n["flag_changed_step"] == [3] and n["power_status"]["status"] == "FAIL" and n["channel_status"] == "FAIL")
    check("flagged_endpoints_excluded_from_fc_assessment", fv["assessed"]["n_edges"] == expected and fv["assessed"]["n_excluded_by_screen"] == fv["both_resolved"]["n_edges"] - expected,
          n_edges=fv["assessed"]["n_edges"], expected=expected)
    check("changed_flag_blocks_verification", pa["counts"]["SLq"]["rate/-/W1"]["verified_level_recovery"] == 0)

    # missing cadence: cadence UNASSESSED, channel not pass, numerical UNASSESSED, verified labels unclassified
    A05n, S05n = fake(dict(PING=1.0, SLq=1.0), no_cadence="PING")
    pa = v2.pair_analysis(A05n, S05n, A25, S25, ("PING", "SLq"))
    n = pa["nodes"]["rate/-/W1"]["PING"]
    check("missing_cadence_not_pass", n["cadence_status"]["status"] == "UNASSESSED" and n["channel_status"] != "pass"
          and all(s == "UNASSESSED" for s in n["numerical_status"]) and all(x is None for x in pa["recovery"]["SLq"]["rate/-/W1"]["verified_level_recovery"]))

    # missing E_const at one node -> unassessed separation and unclassified recovery there
    A05m, S05m = fake(dict(PING=1.0, SLq=1.0), missing_const=("PING", 7))
    pa = v2.pair_analysis(A05m, S05m, A25, S25, ("PING", "SLq"))
    n = pa["nodes"]["rate/-/W1"]["PING"]
    check("missing_E_const_unassessed", n["separated"][7] is None and n["numerical_status"][7] == "UNASSESSED"
          and pa["recovery"]["SLq"]["rate/-/W1"]["level_recovery"][7] is None and pa["counts"]["SLq"]["rate/-/W1"]["level_recovery"] == N - 1)

    A05s, S05s = fake(dict(PING=1.0, SL1=1e-6)); A25s, S25s = fake(dict(PING=1.0, SL1=1e-6))
    pa = v2.pair_analysis(A05s, S05s, A25s, S25s, ("PING", "SL1"))
    check("SL1_fc_not_interpreted", pa["fc_vs_PING"]["SL1"]["bold/full/W1"]["interpretation"].startswith("not interpreted"))

    # integrity versus unlaunched
    def raise_(e):
        def f(lv):
            raise e
        return f
    def outcome(fn):
        try:
            return ("value", fn())
        except v2.IntegrityFailure as e:
            return ("integrity", str(e))
    check("runtime_error_is_integrity_failure", outcome(lambda: v2._load_pair(raise_(RuntimeError("hash mismatch")), False))[0] == "integrity")
    check("missing_file_of_finished_pair_is_failure", outcome(lambda: v2._load_pair(raise_(FileNotFoundError("x")), True))[0] == "integrity")
    check("missing_file_of_unfinished_pair_is_absent", outcome(lambda: v2._load_pair(raise_(FileNotFoundError("x")), False)) == ("value", None))

    # ledger reconciliation (order-preserving queue; unlaunched = order suffix named by not_submitted)
    order = [[3.0, 0.0, 402], [3.0, 0.0, 403], [1.0, 0.8, 402], [1.0, 0.8, 403]]
    def log(done, ns, status="ok", extra=()):
        ev = [dict(event="job finished", level=ov.cond_tag(g, b), ic=ic, status=status) for g, b, ic in done] + list(extra)
        return dict(launch=dict(order=order), log=ev + [dict(event="finished", not_submitted=ns)])
    r = outcome(lambda: v2.reconcile(log(order, [])))
    check("ledger_all_successful", r[0] == "value" and r[1]["all_successful"] and len(r[1]["completed"]) == 4)
    r = outcome(lambda: v2.reconcile(log(order[:2], [[1.0, 0.8], [1.0, 0.8]])))
    check("ledger_prefix_with_matching_suffix", r[0] == "value" and r[1]["unlaunched"] == [(1.0, 0.8, 402), (1.0, 0.8, 403)])
    check("ledger_suffix_mismatch_fails", outcome(lambda: v2.reconcile(log(order[:2], [[3.0, 0.0], [1.0, 0.8]])))[0] == "integrity")
    check("ledger_submitted_without_completion_fails", outcome(lambda: v2.reconcile(log(order[:1], [[1.0, 0.8], [1.0, 0.8]])))[0] == "integrity")
    check("ledger_failed_status_fails", outcome(lambda: v2.reconcile(log(order, [], status="failed")))[0] == "integrity")
    check("ledger_duplicate_completion_fails", outcome(lambda: v2.reconcile(log(order, [], extra=[dict(event="job finished", level="G3_b0", ic=402, status="ok")])))[0] == "integrity")
    check("ledger_unfinished_batch_fails", outcome(lambda: v2.reconcile(dict(launch=dict(order=order), log=[])))[0] == "integrity")
    check("ledger_order_mismatch_fails", outcome(lambda: v2.reconcile(log(order, []), order[::-1]))[0] == "integrity")

    # output refusals up front and test-record pins
    with tempfile.TemporaryDirectory() as d:
        paths = v2.outputs(os.path.join(d, "a.json")); rec = os.path.join(d, "rec.json")
        json.dump(dict(overall="pass", test_sha256=sha(v2.TEST), analysis_sha256=sha(v2.__file__)), open(rec, "w"))
        ok0 = v2.preconditions(rec, paths) == []
        open(paths["compact"], "w").write("{}"); ok1 = any("compact" in b for b in v2.preconditions(rec, paths)); os.remove(paths["compact"])
        open(paths["hashes"], "w").write("{}"); ok2 = any("hashes" in b for b in v2.preconditions(rec, paths)); os.remove(paths["hashes"])
        json.dump(dict(overall="pass", test_sha256="0", analysis_sha256=sha(v2.__file__)), open(rec, "w"))
        ok3 = any("test record" in b for b in v2.preconditions(rec, paths))
        check("refuses_output_collisions_and_stale_test_record", ok0 and ok1 and ok2 and ok3, detail=[ok0, ok1, ok2, ok3])
        try:
            v2.main([os.path.join(d, "none.json")], path=os.path.join(d, "b.json")); ok4 = False
        except SystemExit as e:
            ok4 = "no test record" in str(e)
        check("main_refuses_without_test_record", ok4 and not any(os.path.exists(p) for p in v2.outputs(os.path.join(d, "b.json")).values()))


def main(record):
    if os.path.exists(record):
        raise SystemExit("refusing to overwrite the test record")
    run()
    overall = "pass" if all(r["status"] == "pass" for r in RES) else "FAIL"
    json.dump(dict(overall=overall, checks=RES, test_sha256=sha(os.path.abspath(__file__)), analysis_sha256=sha(os.path.abspath(v2.__file__))), open(record, "w"), indent=1)
    print("overall", overall)
    return overall == "pass"


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    sys.exit(0 if main(sys.argv[1]) else 1)
