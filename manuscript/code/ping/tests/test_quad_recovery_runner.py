"""Repair preflight of the quadratic-recovery runner (Kaiti e344302). Synthetic records only, no neural integration,
one worker, BLAS threads 1: verdicts with numerical status (a 1.06-amplitude coarse record fails the timestep power
criterion while amplitude recovery holds, and is not verified), labeled normalization failures (one node, all nodes),
zero-power region, missing control (unassessed, never zero), saved-reference mismatch, changed pins, malformed input,
overwrite and resource refusals; measured runner cost and memory. Writes the record to the path given."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import json, shutil, sys, tempfile, time, resource
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import network82_quad_recovery as qr, network82_het as h, network82_auto as au

BURN, WIN = 10.0, 100.0


def synth(R, Rs3, net3, coarse_amp=1.0 + 1e-7, zero_node=None):
    T1 = int(round((BURN + 2 * WIN) / 1e-3)); t1 = (np.arange(T1) + 1) * 1e-3; rng = np.random.default_rng(11)
    R0 = np.array([h.r_iso(S) for S in Rs3])
    env = 1 + 0.08 * np.sin(2 * np.pi * np.array([[0.03], [0.045], [0.06]]) * t1 + rng.uniform(0, 6, (3, 1)))
    if zero_node is not None:
        env[zero_node] = 1.0
    z = R0[:, None] * env * np.exp(1j * (2 * np.pi * 32.27 * t1 + rng.uniform(0, 6, (3, 1))))
    z0 = R0 * np.exp(1j * np.angle(z[:, 0]))
    r1 = 0.5 + 1e-6 * np.sin(2 * np.pi * 0.02 * t1)[None, :] * np.array([[1.0], [0.5], [2.0]])
    if zero_node is not None:
        r1[zero_node] = 0.5
    co = qr.coefficients(R, Rs3)
    def rec(zz, scale):
        arr = dict(zc=zz * scale, zp=zz * scale, r=np.zeros((2, 3, 2 * T1)))
        arr["r"][1] = np.repeat(r1, 2, axis=1)
        return arr
    meta = dict(initial=dict(z=[[c.real, c.imag] for c in z0]), filter_initialization=dict(SL=[0.5, 0.5, 0.5], PING=[0.5] * 3), identity=dict(dt_s=1.25e-5), tag="synthetic")
    a12 = rec(z, 1.0); ping = qr.recovered_rates(a12, meta, co, "full"); a12["r"][0] = np.repeat(ping, 2, axis=1)
    a25 = rec(z, coarse_amp); a25["r"][0] = a12["r"][0]
    return dict(us12p5=(a12, meta), us25=(a25, dict(meta, identity=dict(dt_s=2.5e-5)))), co


def saved_from(R, net3, inputs, path):
    a12, _ = inputs["us12p5"]
    op = qr.observe_record(np.asarray(a12["r"][0, :, 1::2]), R, net3, 1e-3, BURN, WIN)
    ws = {}
    for w in op["windows"]:
        arm = dict(rate={}, drive={}, bold={})
        for k in qr.KEYS:
            st = au.stats_from_coeffs(op["coeffs"][k][w], op["scale"], op["var"][k][w])
            (arm.__setitem__("rate", st) if k[0] == "rate" else arm[k[0]].__setitem__(k[1], st))
        ws[w] = dict(arms=dict(PING=arm))
    budget = {f"{k[0]}/PING/{k[1]}/{w}/node{i}": dict(numerical_separated=True) for k in qr.KEYS for w in ("W1", "W2") for i in range(3)}
    nm = {f"PING/d/node{i}": mu for i, mu in enumerate(op["means"])}
    sc = {w: dict(modal_mean_rel=dict(max=0.0, status="pass"), acf_abs=dict(max=0.0, status="pass")) for w in ("W1", "W2")}
    json.dump(au.ck._clean(dict(window_stats=dict(d=ws), budget=budget, normalization_means=nm, step_comparison=sc)), open(path, "w"))


def main(record):
    t_all = time.time(); src0 = qr.sources()
    root = tempfile.mkdtemp(prefix="quad_runner_")
    res = dict(checks={}, timing={}, sources_before=src0)
    def check(name, ok, **kw):
        res["checks"][name] = dict(status="pass" if ok else "FAIL", **kw); print(name, res["checks"][name]["status"], kw if kw else "", flush=True)
    def refuses(fn, word):
        try:
            fn(); return False
        except RuntimeError as e:
            return word in str(e)
    R, Rs, net, _, _ = h.setup(au.GS[qr.GTAG], qr.ALPHA)
    Rs3 = Rs[:3]
    W3 = np.array([[0, .5, .2], [.3, 0, .1], [.4, .6, 0]])
    net3 = dict(W=W3, G=0.8, m=np.array([0.5] * 3), N=3, par=np.array([354.4, 354.6, 354.9]), name="NMM1")
    side = {k: os.path.join(root, f"{k}.json") for k in ("us25", "us12p5")}
    for k, p in side.items():
        json.dump(dict(tag=k), open(p, "w"))
    caps = dict(qr.CAPS, elapsed_hours=0.5, rss_GB=40.0)

    # ---------------- passing amplitude, failing timestep
    # revised after run 2: a 1.06 z amplitude scales the correction by 1.12 and its band amplitude error to 12%, so the
    # region is unresolved (10 E > S) and no amplitude label exists; sqrt(1.03) gives a 3% amplitude (6% power) step
    # difference: resolved, amplitude recovery true, timestep power criterion FAIL
    inputs, co = synth(R, Rs3, net3, coarse_amp=np.sqrt(1.03))
    sp = os.path.join(root, "saved.json"); saved_from(R, net3, inputs, sp)
    t0 = time.time()
    res_ = qr.run(inputs, R, Rs3, net3, sp, side, out=os.path.join(root, "o1"), caps=caps, burn=BURN, win=WIN, label="synthetic sqrt(1.03) amplitude")
    res["timing"]["runner_synthetic_s"] = time.time() - t0; res["peak_rss_GB_after_runner"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    v = res_["variants"]["full"]; rows = v["rows"]; num = v["numerical"]
    rr0 = rows["rate/-/W1/node0"]
    check("step_failure_visible", num["rate/-/W1"]["power"]["status"] == "FAIL" and abs(num["rate/-/W1"]["power"]["max"] - (1.03 ** 2 - 1)) < 0.01,
          power_max=num["rate/-/W1"]["power"]["max"])
    check("amplitude_recovery_kept_but_not_verified", rr0.get("level_recovery") is True and rr0.get("paired_recovery") is True and rr0["verified_level_recovery"] is False
          and rr0["numerical_status"] == "FAIL", row={k: rr0.get(k) for k in ("separated", "ratio", "paired_ratio", "numerical_status")})
    check("counts_and_intersection_present", "intersection_verified_level_recovery" in "".join(v["counts"].keys()) and v["counts"]["rate/-/W1"]["level_recovery"] >= 1)
    check("saved_ping_reproduced", max(res_["ping_reproduction"].values()) < 1e-12, worst=res_["ping_reproduction"])
    check("covariance_identity_rows", max(r_["covariance_identity_residual"] for r_ in rows.values() if "covariance_identity_residual" in r_) < 1e-10)
    check("modal_checks_carried", res_["modal_checks"]["W1"]["modal_mean_rel"]["status"] == "pass")
    check("coefficients_npz_saved", os.path.exists(os.path.join(root, "o1", "coeffs_quad_recovery_ic401.npz")))

    # ---------------- passing amplitude, passing timestep -> verification depends on cadence and resolution only
    inputs2, _ = synth(R, Rs3, net3, coarse_amp=1.0 + 1e-7)
    res2 = qr.run(inputs2, R, Rs3, net3, sp, side, out=os.path.join(root, "o2"), caps=caps, burn=BURN, win=WIN)
    n2 = res2["variants"]["full"]["numerical"]["rate/-/W1"]; r2 = res2["variants"]["full"]["rows"]["rate/-/W1/node0"]
    consistent = all((r_.get("verified_level_recovery") is True) == (bool(r_.get("level_recovery")) and r_.get("numerical_status") == "pass")
                     for r_ in res2["variants"]["full"]["rows"].values() if "level_recovery" in r_)
    check("verification_rule_consistent", consistent and n2["power"]["status"] == "pass", cadence=n2["cadence_power"], row_status=r2.get("numerical_status"))

    # ---------------- normalization failures
    for name, par in (("one", np.array([354.4, -1e5, 354.9])), ("all", np.array([-1e5, -1e5, -1e5]))):
        netb = dict(net3, par=par)
        o = qr.observe_record(np.asarray(inputs2["us12p5"][0]["r"][1, :, 1::2]), R, netb, 1e-3, BURN, WIN, "test")
        nfail = len({f["node"] for f in o["failures"]})
        ok = nfail == (1 if name == "one" else 3) and o["valid"][("rate", "-")].all() and (o["valid"][("bold", "full")].sum() == (2 if name == "one" else 0))
        ok &= all(np.isnan(o["coeffs"][("bold", "full")]["W1"][f["node"]]).all() for f in o["failures"])
        check(f"normalization_failure_{name}_labeled", bool(ok), failures=o["failures"][:2])
    # observe helper no longer leaves an unassigned row
    ser, mus, _ = qr.observe(np.asarray(inputs2["us12p5"][0]["r"][1, :, 1::2]), R, dict(net3, par=np.array([354.4, -1e5, 354.9])), 1e-3, BURN, WIN)
    check("observe_failed_row_is_nan", np.isnan(ser[("bold", "full")][1]).all())

    # ---------------- zero power and missing control
    inputs3, _ = synth(R, Rs3, net3, zero_node=2)
    o12 = qr.observe_record(qr.recovered_rates(inputs3["us12p5"][0], inputs3["us12p5"][1], co, "full"), R, net3, 1e-3, BURN, WIN)
    o2 = qr.observe_record(qr.recovered_rates(inputs3["us12p5"][0], inputs3["us12p5"][1], co, "full", every=2), R, net3, 2e-3, BURN, WIN)
    op = qr.observe_record(np.asarray(inputs3["us12p5"][0]["r"][0, :, 1::2]), R, net3, 1e-3, BURN, WIN)
    rows3 = qr.recovery_rows(o12, o12, o2, None, op, {f"rate/-/W1/node{i}": True for i in range(3)}, "full")
    r_ = rows3["rate/-/W1/node2"]
    check("missing_control_unassessed_not_zero", r_["E_const"] is None and r_["E_numerical"] is None and r_["separated"] is None and "constant" in r_["E_status"])
    check("zero_power_region_handled", r_["S"] < 1e-12 and r_.get("ratio") is None, S=r_["S"])

    # ---------------- refusals
    bad_saved = os.path.join(root, "saved_bad.json"); d = json.load(open(sp)); d["window_stats"]["d"]["W1"]["arms"]["PING"]["rate"]["power"][0] *= 1.001; json.dump(d, open(bad_saved, "w"))
    check("refuses_saved_reference_mismatch", refuses(lambda: qr.run(inputs2, R, Rs3, net3, bad_saved, side, out=os.path.join(root, "o3"), caps=caps, burn=BURN, win=WIN), "PING reproduction"))
    check("failure_record_written", any(e["event"] == "failed" for e in json.load(open(os.path.join(root, "o3", "quad_recovery_log.json")))["events"]))
    p0 = qr.analysis_pins(sp, side, co); pbad = dict(p0, coefficients_sha256="0" * 64)
    check("refuses_changed_pins", refuses(lambda: qr.run(inputs2, R, Rs3, net3, sp, side, out=os.path.join(root, "o4"), caps=caps, burn=BURN, win=WIN, expected=pbad), "pins differ"))
    mal = {k: (dict(a, zc=a["zc"][:, :-5]), m) for k, (a, m) in inputs2.items()}
    check("refuses_malformed_input", refuses(lambda: qr.run(mal, R, Rs3, net3, sp, side, out=os.path.join(root, "o5"), caps=caps, burn=BURN, win=WIN), "malformed input"))
    check("refuses_overwrite", refuses(lambda: qr.run(inputs2, R, Rs3, net3, sp, side, out=os.path.join(root, "o2"), caps=caps, burn=BURN, win=WIN), "overwrite"))
    check("refuses_resource_cap", refuses(lambda: qr.run(inputs2, R, Rs3, net3, sp, side, out=os.path.join(root, "o6"), caps=dict(caps, rss_GB=0.001), burn=BURN, win=WIN), "cap exceeded"))

    # ---------------- forecast
    scale = (82 / 3) * (2_100_000 / 210_000)
    res["forecast_full_analysis"] = dict(runner_synthetic_s=res["timing"]["runner_synthetic_s"], scale_factor_nodes_times_samples=scale,
                                         forecast_s=res["timing"]["runner_synthetic_s"] * scale, forecast_h=res["timing"]["runner_synthetic_s"] * scale / 3600,
                                         memory=("working arrays per observation <= 82 x 2.1e6 x (rates 8 + long-range 8 + correction 8 + z 16) bytes ~ 7 GB; "
                                                 "validation scan of read-only caches touched ~22 GB of mapped pages (preflight RSS 27.7 GB); reopen() unmaps them "
                                                 "before analysis; forecast peak 25-35 GB RSS against the 40-GB RSS cap; new output < 0.1 GB against the 16-GB output/scratch cap"))
    res["timing"]["total_s"] = time.time() - t_all
    res["peak_rss_GB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    res["sources_after"] = qr.sources(); check("sources_unchanged", res["sources_after"] == src0)
    res["all_pass"] = all(c["status"] == "pass" for c in res["checks"].values()); res["overall"] = "pass" if res["all_pass"] else "FAIL"
    json.dump(au.ck._clean(res), open(record, "w"), indent=1, default=str)
    shutil.rmtree(root)
    return res["all_pass"]


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
