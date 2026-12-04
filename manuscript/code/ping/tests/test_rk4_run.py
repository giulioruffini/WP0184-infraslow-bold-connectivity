"""Spawned end-to-end smoke of the RK4 production driver (network82_rk4_run.main_pair) in temporary folders:
a 201-s pair (burn 1 s, windows 100 s) through the spawn pool, sidecars, reload validation and the unchanged
heterogeneous analysis; then refusal of overwrite, a corrupted cache, a changed pin and a changed identity.
Exits nonzero on any failure. Writes the record to the path given as the first argument."""
import json, os, sys, tempfile, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import network82_rk4_run as rr

BURN, WIN = 1.0, 100.0


def main(record):
    d = tempfile.mkdtemp(prefix="rk4_smoke_"); dirs = dict(out=os.path.join(d, "out"), cache=os.path.join(d, "cache"))
    us = {lv: v["us_per_step"] for lv, v in json.load(open(os.path.join(rr.rk.OUT, "preflight_rk4.json")))["timing_82"].items()}
    res = dict(dirs=dirs, burn_s=BURN, win_s=WIN, checks={})
    def check(name, ok, **kw):
        res["checks"][name] = dict(status="pass" if ok else "FAIL", **kw); print(name, res["checks"][name], flush=True)
    t0 = time.time()
    logp = rr.main_pair(us, "smoke test (not production)", dict(path="tests/test_rk4_run.py", sha256=rr.sha(os.path.abspath(__file__))),
                        dirs=dirs, burn=BURN, win=WIN, inj=True)
    res["wall_s"] = time.time() - t0
    log = json.load(open(logp)); res["log"] = log["log"]; res["totals"] = log["totals"]; res["forecast"] = log["launch"]["forecast"]
    ev = [e["event"] for e in log["log"]]
    check("events", ev == ["launched pair", "completed", "completed", "pair checks", "finished"], events=ev)
    t_launch = time.mktime(time.strptime(time.strftime("%Y-%m-%d ") + log["log"][0]["t"], "%Y-%m-%d %H:%M:%S"))
    comp = [e for e in log["log"] if e["event"] == "completed"]
    late = all(time.mktime(time.strptime(time.strftime("%Y-%m-%d ") + e["t"], "%Y-%m-%d %H:%M:%S")) >= t_launch + e["seconds"] - 2 for e in comp)
    check("completion_time_after_result", late, completed=comp)
    check("launch_pins_solver", log["launch"]["solver"] == rr.SOLVER and "network82_rk4_run.py" in log["launch"]["sources"]
          and log["launch"]["inputs"].get("rk4_pair_protocol") is not None and log["launch"]["ping_tree_clean"], )
    an = json.load(open(os.path.join(dirs["out"], f"analysis_rk4_a0_G3star_ic401.json")))
    check("analysis_ran", "step_comparison" in an and an["filter_cadence_s"] == dict(coarse=5e-5, fine=2.5e-5),
          overall={w: s["overall"] for w, s in an["step_comparison"].items()}, analysis_s=an["analysis_s"])
    for lv in rr.LEVELS:
        m = json.load(open(rr.paths(lv, dirs)[1]))
        check(f"sidecar_{lv}", m["status"] == "complete" and m["identity"]["solver"]["scheme"].startswith("classical RK4")
              and m["identity"]["dt_s"] == rr.LEVELS[lv]["dt_s"] and m["tag"].startswith("rk4_82_"), wall_s=m["wall_s"])
    # overwrite refusal
    try:
        rr.integrate("coarse", log["launch"], dirs, BURN, WIN); ok = False
    except RuntimeError as e:
        ok = "overwrite" in str(e)
    check("overwrite_refused", ok)
    # changed pin refusal
    bad = dict(log["launch"], inputs=dict(log["launch"]["inputs"], sc="0" * 64))
    try:
        rr.check_pins(bad); ok = False
    except RuntimeError as e:
        ok = "pinned" in str(e)
    check("changed_pin_refused", ok)
    # changed identity refusal (different window)
    try:
        rr.load("coarse", dirs, BURN, WIN / 2); ok = False
    except RuntimeError as e:
        ok = "identity" in str(e)
    check("changed_identity_refused", ok)
    # corrupted cache refusal
    arr = rr.paths("fine", dirs)[0]
    z = np.load(arr["zc"], mmap_mode="r+"); z[3, 7] += 1e-12; z.flush(); del z
    try:
        rr.load("fine", dirs, BURN, WIN); ok = False
    except RuntimeError as e:
        ok = "hash" in str(e)
    check("corrupted_cache_refused", ok)
    res["all_pass"] = all(c["status"] == "pass" for c in res["checks"].values())
    json.dump(res, open(record, "w"), indent=1, default=str)
    return res["all_pass"]


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
