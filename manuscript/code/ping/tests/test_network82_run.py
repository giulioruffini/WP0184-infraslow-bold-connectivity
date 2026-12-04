"""82-region batch driver (network82_run.py): increment aggregation, short end-to-end job, reload validation and the
per-condition step check."""
import json, os, shutil, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import network82_run as br, network82 as n82, noise_ensemble as ne, network_compare as nk


def test_increment_aggregation():
    """Coarse increments are sums of adjacent fine increments of the same node streams, across chunk boundaries."""
    for name in ("NMM1", "NMM2"):
        ic, iff = br.identity(name, "G_hi", "coarse"), br.identity(name, "G*", "fine")
        assert ic["increment_variance_s"] == iff["increment_variance_s"] == n82.STEPS[name][1] and ic["agg"] == 2
        a = br.increments(name, ic); b = br.increments(name, iff)
        coarse = np.vstack([a(7, 2), a(5, 2)]); fine = np.vstack([b(10, 1), b(14, 1)])
        assert coarse.shape == (12, 82) and np.allclose(coarse, fine[0::2] + fine[1::2], rtol=0, atol=1e-15)


def test_short_end_to_end():
    old = (br.RUNS, br.OUT, ne.CACHE)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            br.RUNS = os.path.join(tmp, "runs"); br.OUT = tmp; ne.CACHE = os.path.join(tmp, "cache")
            launch = br.launch_record()
            res = {}
            for level in br.LEVELS:                                     # test-only band: 0.4-s records need bins
                k, wall, nb, rss = br.job(("NMM2", "G_hi", level, launch, 0.2, 0.4, (2.0, 20.0)))
                res[level] = json.load(open(os.path.join(br.RUNS, br.tag("NMM2", "G_hi", level) + "_analysis.json")))
                side = json.load(open(os.path.join(br.RUNS, br.tag("NMM2", "G_hi", level) + ".json")))
                assert side["identity"]["level"] == level and side["n_retained_samples"] == 400 and len(side["setup"]["spectrum"]) == 656
                assert br.sidecar_account(("NMM2", "G_hi", level)) == (side["wall_s"], side["cache"]["bytes"])
                assert res[level]["grid"]["band_hz"] == [2.0, 20.0] and res[level]["grid"]["n_bins"] >= 2
            for level in br.LEVELS:
                for arm in br.ARMS:
                    assert res[level]["arms"][arm]["accounting_identity_max_rel"] < 1e-10
                for pr in ("PING_vs_Jlin", "PING_vs_Jnl"):
                    assert np.isfinite(res[level]["paired"][pr]["covariance_identity_max_rel_to_sum"])
                assert len(side["filter_initialization"]["r_star_native"]) == 82
            assert res["fine"]["paired"]["PING_vs_Jnl"]["covariance_identity_max_rel_to_sum"] < 1e-10
            sc = br.step_check(res["coarse"], res["fine"])
            assert "overall" in sc and set(res["fine"]["arms"]) == set(br.ARMS) and "PING_vs_Jnl" in res["fine"]["paired"]
            orig = br.sources                                           # changed source pin refused
            try:
                br.sources = lambda: dict(orig(), **{"network82.py": "0" * 64})
                try:
                    br.analyze("NMM2", "G_hi", "coarse", 0.2, 0.4, (2.0, 20.0)); raise AssertionError("changed pin accepted")
                except RuntimeError:
                    pass
            finally:
                br.sources = orig
            try:                                                        # overwrite refused
                br.integrate("NMM2", "G_hi", "fine", launch, 0.2, 0.4); raise AssertionError("overwrite accepted")
            except RuntimeError:
                pass
            path = os.path.join(ne.CACHE, br.tag("NMM2", "G_hi", "fine") + ".npy")    # corrupted cache rejected
            arr = np.load(path); arr[0, 0, 0] += 1.0; np.save(path, arr)
            try:
                br.load_validated("NMM2", "G_hi", "fine", 0.2, 0.4); raise AssertionError("corrupted cache accepted")
            except RuntimeError:
                pass
            try:                                                        # identity mismatch rejected
                br.load_validated("NMM2", "G_hi", "coarse", 0.2, 0.5); raise AssertionError("identity mismatch accepted")
            except RuntimeError:
                pass
            for out_name in ("x.json",):                                # batch outputs refuse overwrite
                open(os.path.join(tmp, "x_launch.json"), "w").write("{}")
                try:
                    br.main_run(0.2, 0.4, out_name); raise AssertionError("batch overwrite accepted")
                except SystemExit as e:
                    assert "refusing to overwrite" in str(e)
        finally:
            br.RUNS, br.OUT, ne.CACHE = old


def test_jobs_and_step_rule():
    j = br.jobs()
    assert len(j) == 8 and all(g == "G_hi" for _, g, _ in j[:4])
    def mk(p, flag=False, mean=1.0, fc=0.5, failure=None):
        drive = {"full": dict(failure="x")} if failure else {}
        return dict(arms={a: dict(rate=dict(power=[p] * 82, low_band_fraction=[flag] * 82, fc=[[fc] * 82] * 82, mean=[mean] * 82),
                                  drive=drive if a == failure else {}, bold={}) for a in br.ARMS})
    assert br.step_check(mk(1.005), mk(1.0))["overall"] == "pass"
    r = br.step_check(mk(1.0, fc=None), mk(1.0, fc=None))
    assert r["fc_abs"]["status"] == "UNASSESSED" and r["overall"] == "pass on assessed channels"
    r = br.step_check(mk(1.0, failure="PING"), mk(1.0, failure="Jnl"))            # failures accumulate across arms
    assert r["drive_normalization_failures"] == ["PING/drive_full", "Jnl/drive_full"] and r["overall"] == "pass on assessed channels"
    assert br.step_check(mk(1.0, True, fc=None, mean=0.0), mk(1.0, True, fc=None, mean=0.0))["overall"] == "UNASSESSED"
    assert br.step_check(mk(1.02), mk(1.0))["overall"] == "FAIL"
    assert br.step_check(mk(1.0, True), mk(1.0, False))["overall"] == "FAIL"          # changed flag fails
    assert br.step_check(mk(1.0, True), mk(1.0, True))["power_rel"]["status"] == "UNASSESSED"


if __name__ == "__main__":
    for f in (test_increment_aggregation, test_jobs_and_step_rule, test_short_end_to_end):
        f(); print(f.__name__, "ok", flush=True)
