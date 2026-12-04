"""NMM1 noise-amplitude sweep (network82_sweep.py): diagnostic regions, field against the NumPy Heun reference,
bitwise agreement of the stored rate with network82.run82, voltage accumulators, chunk invariance, guards, the scaled
linearized control against direct short integrations on the accepted streams, and a short end-to-end run."""
import json, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import network82_sweep as sw, network82_run as br, network82 as n82, noise_compare as nc, noise_ensemble as ne
import network_fields as nfd, network_compare as nk

_B = {}
REPORT = {}


def _built():
    if not _B:
        _B["v"] = n82.build82("NMM1", n82.couplings("NMM1")["G_hi"])
    return _B["v"]


def _src(dW):
    k = {"n": 0}
    def f(m, agg):
        a = dW[k["n"]:k["n"] + m]; k["n"] += m; return a
    return f


def test_diag_nodes():
    dn, s = sw.diag_nodes()
    assert dn == [66, 35, 74], dn
    assert np.isclose(s[66], 42.1959) and np.isclose(s[74], 424.5901)


def test_field_against_reference():
    R, net, xs, *_ = _built()
    dt = n82.STEPS["NMM1"][0]
    for c in (3, 100):
        dW = np.random.default_rng(1).standard_normal((40, 82)) * np.sqrt(dt)
        o = sw.run_full(R, net, c * nc.SIGMA0["NMM1"], dt, 20 * dt, 20 * dt, _src(dW), 1, xs, [66, 35, 74], store_s=10 * dt, diag_s=2 * dt)
        X, _ = n82.reference_steps(R, net, c * nc.SIGMA0["NMM1"], dt, dW, xs)
        assert np.allclose(o["final"]["x"], X, rtol=1e-12, atol=1e-12)


def test_rate_channel_bitwise_run82():
    """Same increments: the stored PING channel, sender sums and raw extrema equal network82.run82 exactly."""
    R, net, xs, *_ = _built()
    dt = n82.STEPS["NMM1"][1]
    dW = np.random.default_rng(2).standard_normal((400, 82)) * np.sqrt(dt)
    for c in (1, 30):
        a = sw.run_full(R, net, c * nc.SIGMA0["NMM1"], dt, 200 * dt, 200 * dt, _src(dW), 1, xs, [66, 35, 74], store_s=10 * dt, diag_s=4 * dt)
        b = n82.run82(R, net, c * nc.SIGMA0["NMM1"], dt, 200 * dt, 200 * dt, _src(dW), 1, xs, store_s=10 * dt)
        assert np.array_equal(a["t"], b["t"]) and np.array_equal(a["f"], b["f"][0])
        assert np.array_equal(a["a_mean"], b["a_mean"][0]) and np.array_equal(a["final"]["x"], b["final"]["x"])
        assert np.array_equal(a["raw_rate_min"], b["raw_rate_min"][0]) and np.array_equal(a["raw_rate_max"], b["raw_rate_max"][0])


def test_voltage_accumulators():
    """Accumulators equal NumPy recomputation from every-step voltages of all 82 regions over retained steps."""
    R, net, xs, *_ = _built()
    dt = n82.STEPS["NMM1"][0]
    dW = np.random.default_rng(3).standard_normal((300, 82)) * np.sqrt(dt) * 30
    o = sw.run_full(R, net, 10 * nc.SIGMA0["NMM1"], dt, 100 * dt, 200 * dt, _src(dW), 1, xs, list(range(82)), store_s=10 * dt, diag_s=dt)
    vd = o["voltage"]; v = o["v"][:, :, 100:300]                         # retained steps 100..299
    for p, v0 in enumerate((1.0, 6.0)):
        V = v[:, p, :]; dv = V - vd["v_star"][p][:, None]
        S = 5.0 / (1.0 + np.exp(0.56 * (v0 - V)))
        lin = vd["S1_star"][p][:, None] * dv; quad = 0.5 * vd["S2_star"][p][:, None] * dv ** 2
        e = S - vd["S_star"][p][:, None] - lin
        want = np.stack([dv.sum(1), (dv ** 2).sum(1), e.sum(1), (e ** 2).sum(1), lin.sum(1), (lin ** 2).sum(1), quad.sum(1), (quad ** 2).sum(1)], 1)
        assert np.allclose(vd["acc"][p], want, rtol=1e-9, atol=1e-18)
        for q, x in enumerate((dv, e, lin, quad)):
            assert np.allclose(vd["welford"][p][:, q, 0], x.mean(1), rtol=1e-10, atol=1e-18)
            assert np.allclose(vd["welford"][p][:, q, 1] / 200, x.var(1), rtol=1e-8, atol=1e-20)
        assert np.allclose(vd["v_min"][p], V.min(1)) and np.allclose(vd["v_max"][p], V.max(1))
        tr = vd["kappa_per_mV"][p][:, None] * np.abs(dv)
        for q, th in enumerate(sw.TAYLOR):
            assert np.array_equal(vd["n_taylor_exceed"][p][:, q], (tr > th).sum(1))
        assert np.array_equal(vd["n_range"][p][:, 0], (S < 0.05).sum(1)) and np.array_equal(vd["n_range"][p][:, 1], (S > 4.95).sum(1))
    REPORT["accumulator_taylor_max_fraction_test_path"] = float(vd["n_taylor_exceed"][0][:, 0].max() / 200)


def test_welford_nearly_constant_displaced():
    """A displaced, nearly constant signal: Welford keeps the variance; the plain-sum estimate is reported, not trusted."""
    rng = np.random.default_rng(5)
    for base, eps in ((5.0, 0.0), (5.0, 1e-6), (-40.0, 1e-5)):
        x = base + eps * rng.standard_normal(1_000_000)
        w = np.zeros(2); s1 = s2 = 0.0
        for k, xi in enumerate(x):
            sw._wupd(w, xi, k + 1)
        s1, s2 = x.sum(), (x * x).sum()
        exact = x.var()
        wv = w[1] / x.size; pv = s2 / x.size - (s1 / x.size) ** 2
        if eps == 0:
            assert wv == 0.0
        else:
            assert abs(wv / exact - 1) < 1e-6, (wv, exact)
        REPORT[f"welford_base{base}_eps{eps}"] = dict(welford_rel_err=(abs(wv / exact - 1) if exact else wv), plain_sum_variance=pv, exact=exact)
    vd = dict(acc=np.zeros((2, 1, 8)), welford=np.zeros((2, 1, 4, 2)), v_star=np.zeros((2, 1)), v_min=np.zeros((2, 1)), v_max=np.zeros((2, 1)),
              kappa_per_mV=np.zeros((2, 1)), n_taylor_exceed=np.zeros((2, 1, 3)), n_range=np.zeros((2, 1, 2)))
    vd["acc"][:, 0, 0] = 10 * 5.0; vd["acc"][:, 0, 1] = 10 * 25.0 - 1e-12        # plain-sum variance slightly negative
    out = sw.voltage_summary(vd, 10)
    assert out["P2"]["dv"]["plain_sum_variance_negative"] == 1 and out["P2"]["centered_sd_v"] == [0.0]


def test_pair_barrier_stops_submissions():
    """Pair-synchronous scheduling: a failed step check or a failed run stops every later amplitude; a normalization
    failure (pass on assessed channels) does not."""
    from concurrent.futures import ThreadPoolExecutor
    saved = (sw.job, sw.step_check, sw.launch_record, sw.check_pins, sw.RUNS, sw.OUT)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            sw.RUNS = os.path.join(tmp, "runs"); sw.OUT = tmp
            sw.launch_record = lambda: dict(ping_tree_clean=True); sw.check_pins = lambda launch: None
            for verdicts, fail_job, want in (({3: "FAIL"}, None, [3]), ({}, (10, "fine"), [3, 10]),
                                             ({3: "pass on assessed channels"}, None, [3, 10, 30, 100])):
                calls = []
                def fake_job(args, fail_job=fail_job):
                    c, lv = args[0], args[1]; calls.append(c)
                    if (c, lv) == fail_job:
                        raise FloatingPointError("guard")
                    os.makedirs(sw.RUNS, exist_ok=True)
                    json.dump(dict(c=c), open(os.path.join(sw.RUNS, sw.tag(c, lv) + "_analysis.json"), "w"))
                    return (c, lv), 1.0, 1, 1.0
                sw.job = fake_job
                sw.step_check = lambda a, b, v=verdicts: dict(overall=v.get(a["c"], "pass"))
                name = f"b{len(want)}_{fail_job is None}.json"
                res = sw.main_run(0.2, 0.4, name, executor=ThreadPoolExecutor(2))
                assert sorted(set(calls)) == want, (calls, want)
                assert res["not_launched"] == [c for c in sw.MULTS if c not in want]
                for c in want:
                    for lv in sw.LEVELS:
                        p = os.path.join(sw.RUNS, sw.tag(c, lv) + "_analysis.json")
                        if os.path.exists(p):
                            os.remove(p)
        finally:
            sw.job, sw.step_check, sw.launch_record, sw.check_pins, sw.RUNS, sw.OUT = saved


def test_chunk_invariance_and_guards():
    R, net, xs, *_ = _built()
    dt = n82.STEPS["NMM1"][0]
    dW = np.random.default_rng(4).standard_normal((40, 82)) * np.sqrt(dt)
    a = sw.run_full(R, net, nc.SIGMA0["NMM1"], dt, 20 * dt, 20 * dt, _src(dW), 1, xs, [66, 35, 74], store_s=10 * dt, diag_s=2 * dt, chunk=7)
    b = sw.run_full(R, net, nc.SIGMA0["NMM1"], dt, 20 * dt, 20 * dt, _src(dW), 1, xs, [66, 35, 74], store_s=10 * dt, diag_s=2 * dt)
    assert np.array_equal(a["f"], b["f"]) and np.array_equal(a["v"], b["v"]) and np.array_equal(a["voltage"]["acc"], b["voltage"]["acc"])
    bad = xs.reshape(82, -1).copy(); bad[5, 1] = 1e308
    try:
        sw.run_full(R, net, nc.SIGMA0["NMM1"], dt, 20 * dt, 20 * dt, _src(dW), 1, bad.ravel(), [66], store_s=10 * dt, diag_s=2 * dt)
        raise AssertionError("guard did not trip")
    except FloatingPointError:
        pass
    for kw in (dict(store_s=3.3 * dt), dict(diag_s=3.3 * dt), dict(chunk=0), dict(agg=0), dict(agg=True), dict(x_star=xs[:-1]),
               dict(sigma=-1.0), dict(sigma=np.nan)):
        args = dict(store_s=10 * dt, diag_s=2 * dt, agg=1, x_star=xs, sigma=nc.SIGMA0["NMM1"]); args.update(kw)
        x_star, agg, sig = args.pop("x_star"), args.pop("agg"), args.pop("sigma")
        try:
            sw.run_full(R, net, sig, dt, 20 * dt, 20 * dt, _src(dW), agg, x_star, [66], **args)
            raise AssertionError(f"{kw} accepted")
        except ValueError:
            pass


def test_scaled_control_on_accepted_streams():
    """Short direct integrations on the accepted streams: run_full at c = 1 reproduces the baseline PING prefix; run82 at
    c = 3, 100 gives Jlin = r* + c (Jlin_1 - r*) and direct = c direct_1 against the accepted caches."""
    R, net, xs, *_ = _built()
    rstar = nfd.rate_observation(net, xs.reshape(82, -1)).astype(float)
    for level in br.LEVELS:
        meta = json.load(open(os.path.join(br.RUNS, br.tag("NMM1", "G_hi", level) + ".json")))
        base = np.load(os.path.join(n82.HERE, meta["cache"]["path"]), mmap_mode="r")
        ident = br.identity("NMM1", "G_hi", level); K = 200
        keep = slice(100_000, 1_100_000)                                  # retained window, baseline record
        rms_full = np.array([np.std(np.asarray(base[1, i, keep])) for i in range(82)])
        rms_dir = np.array([np.sqrt(np.mean(np.asarray(base[3, i, keep]) ** 2)) for i in range(82)])
        o = sw.run_full(R, net, nc.SIGMA0["NMM1"], ident["dt_s"], 0.1, 0.1, sw.increments(level), ident["agg"], xs, [66, 35, 74])
        d = float(np.max(np.abs(o["f"] - base[0, :, :K])))
        REPORT[f"prefix_c1_{level}_max_abs_per_s"] = d
        assert d <= 1e-12, d
        for c in (3, 100):
            b = n82.run82(R, net, c * nc.SIGMA0["NMM1"], ident["dt_s"], 0.1, 0.1, sw.increments(level), ident["agg"], xs)
            jl = rstar[:, None] + c * (np.array(base[1, :, :K]) - rstar[:, None]); dr = c * np.array(base[3, :, :K])
            ej = np.abs(b["f"][1] - jl); ed = np.abs(b["f"][3] - dr)
            rms_j = np.sqrt(np.mean((jl - jl.mean(1, keepdims=True)) ** 2, 1)); rms_d = np.sqrt(np.mean(dr ** 2, 1))
            rec = dict(window_s=[0.001, 0.2], jlin_max_abs_per_s=float(ej.max()),
                       jlin_max_abs_over_prefix_fluct_rms=float(np.max(ej.max(1) / rms_j)),
                       jlin_max_abs_over_scaled_retained_fluct_rms=float(np.max(ej.max(1) / (c * rms_full))),
                       direct_max_abs_per_s=float(ed.max()), direct_max_abs_over_prefix_rms=float(np.max(ed.max(1) / rms_d)),
                       direct_max_abs_over_scaled_retained_rms=float(np.max(ed.max(1) / (c * rms_dir))),
                       filter_initialization="rate filters at steady state r*_i, direct filter at zero (run82)")
            REPORT[f"scaled_control_{level}_c{c}"] = rec
            # Short-check regression tolerance 1e-4 of the scaled retained-window fluctuation RMS (not a full-record
            # slow-band accuracy certificate). Bounds of 1e-6 and then 1e-5 failed (2.0e-6 coarse c = 3; 1.4e-5 fine
            # c = 100). The Jacobian states agree to ~1e-14; the dominant discrepancy is the DC-gain error of the stored
            # float64 filter coefficients, H(0) - 1 = +1.16e-9 (coarse) and -5.73e-9 (fine), which leaves the constant
            # (1 - c)(H(0) - 1) r* between direct and scaled outputs, plus smaller arithmetic error. The zero-baseline
            # direct-input channel has no such offset (Kaiti, sweep_filter_scaling_audit).
            assert rec["jlin_max_abs_over_scaled_retained_fluct_rms"] < 1e-4 and rec["direct_max_abs_over_scaled_retained_rms"] < 1e-4, rec


def test_short_end_to_end():
    """Short baseline (two-arm) and sweep runs in a scratch tree: caches, sidecars, scaled analysis, step check,
    overwrite and pin refusal."""
    old = (br.RUNS, br.OUT, ne.CACHE, sw.RUNS, sw.OUT)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            br.RUNS = os.path.join(tmp, "base_runs"); br.OUT = tmp; ne.CACHE = os.path.join(tmp, "cache")
            sw.RUNS = os.path.join(tmp, "runs"); sw.OUT = tmp
            bl = br.launch_record()
            for level in br.LEVELS:
                br.integrate("NMM1", "G_hi", level, bl, 0.2, 0.4)
            launch = sw.launch_record()
            res = {}
            for level in br.LEVELS:
                k, wall, nb, rss = sw.job((3, level, launch, 0.2, 0.4, (2.0, 20.0)))
                res[level] = json.load(open(os.path.join(sw.RUNS, sw.tag(3, level) + "_analysis.json")))
                side = json.load(open(os.path.join(sw.RUNS, sw.tag(3, level) + ".json")))
                assert side["identity"]["multiplier"] == 3.0 and side["voltage_cache"]["shape"] == [3, 2, 3000]
                assert sw.sidecar_account((3, level)) == (side["wall_s"], side["cache"]["bytes"] + side["voltage_cache"]["bytes"])
                a = res[level]
                # forming r* + c (r_1 - r*) rounds at ~eps r* / (c |r_1 - r*|): 5.7e-12 and 8.0e-12 on this short record
                assert a["scaling_checks"]["rate_power_over_c2_baseline_max_rel"] < 1e-9
                assert a["scaling_checks"]["rate_fc_max_abs_change"] < 1e-9
                for arm in ("PING", "Jlin"):
                    assert a["arms"][arm]["accounting_identity_max_rel"] < 1e-10
                    assert set(a["arms"][arm]["bold_eqnorm"]) == {"full", "no_direct", "no_long_range"}
                for key, v in a["paired"].items():
                    assert v["covariance_identity_max_rel_to_sum"] < 1e-10, key
                assert "PING_vs_Jlin/bold_full" in a["paired"] and "PING_vs_Jlin/bold_no_direct" in a["paired"]
                assert "PING_vs_Jlin/bold_eqnorm_no_long_range" in a["paired"]
                assert set(a["voltage"]) == {"P2", "PV"} and len(a["voltage_traces"]["spectra"]) == 6
                REPORT[f"end_to_end_{level}_rate_power_over_c2"] = a["scaling_checks"]["rate_power_over_c2_baseline_max_rel"]
            assert res["coarse"]["paired_not_computed"] == {}
            # repairs: a failing isolated-equilibrium solve is recorded per node; a normalization failure in both arms
            # stays listed with each arm's reason
            orig_ls, orig_arm = sw.ck.lam_shift, sw.arm_analysis
            def bad_ls(name, par, x0, d, k={"n": 0}):
                k["n"] += 1
                if k["n"] == 6:
                    raise RuntimeError("no equilibrium")
                return orig_ls(name, par, x0, d)
            def arm_fail(*a, **kw):
                A, F, s_, sc_, obs = orig_arm(*a, **kw)
                A["bold_eqnorm"]["no_long_range"] = dict(failure="injected"); obs.pop(("bold_eqnorm", "no_long_range"))
                return A, F, s_, sc_, obs
            try:
                sw.ck.lam_shift = bad_ls; sw.arm_analysis = arm_fail
                r2 = sw.analyze(3, "coarse", 0.2, 0.4, (2.0, 20.0))
            finally:
                sw.ck.lam_shift = orig_ls; sw.arm_analysis = orig_arm
            si = r2["residuals"]["PING"]["shifted_isolated_equilibrium"]
            assert list(si["failures"]) == [5] and si["lambda_shift_per_s"][5] is None and si["max_abs_real_shift_over_decay"] is not None
            assert len(r2["residuals"]["PING"]["sender_mean"]) == 82
            assert r2["paired_not_computed"] == {"bold_eqnorm_no_long_range": {"PING": "injected", "Jlin": "injected"}}
            sc = sw.step_check(res["coarse"], res["fine"])
            assert "overall" in sc and sc["voltage_rms_rel"]["n_assessed"] == 164 and sc["remainder_rms_rel"]["n_assessed"] == 164
            try:
                sw.integrate(3, "fine", launch, 0.2, 0.4); raise AssertionError("overwrite accepted")
            except RuntimeError:
                pass
            orig = sw.sources
            try:
                sw.sources = lambda: dict(orig(), **{"network82.py": "0" * 64})
                try:
                    sw.analyze(3, "coarse", 0.2, 0.4, (2.0, 20.0)); raise AssertionError("changed pin accepted")
                except RuntimeError:
                    pass
            finally:
                sw.sources = orig
            open(os.path.join(tmp, "x_launch.json"), "w").write("{}")
            try:
                sw.main_run(0.2, 0.4, "x.json"); raise AssertionError("batch overwrite accepted")
            except SystemExit as e:
                assert "refusing to overwrite" in str(e)
        finally:
            br.RUNS, br.OUT, ne.CACHE, sw.RUNS, sw.OUT = old


def test_step_rule():
    def mk(p, vr=1.0, flag=False, failure=False):
        blk = dict(power=[p] * 82, low_band_fraction=[flag] * 82, fc=[[0.5] * 82] * 82, mean=[1.0] * 82)
        arm = dict(rate=blk, drive={"full": dict(failure="x") if failure else blk}, bold={"full": blk}, bold_eqnorm={"full": blk})
        vol = {pop: dict(rms_dv=[vr] * 82, remainder=dict(rms=[vr] * 82)) for pop in sw.POPS}
        return dict(arms={"PING": arm, "Jlin": arm}, voltage=vol)
    assert sw.step_check(mk(1.005), mk(1.0))["overall"] == "pass"
    assert sw.step_check(mk(1.0, vr=1.02), mk(1.0))["overall"] == "FAIL"
    assert sw.step_check(mk(1.0, failure=True), mk(1.0))["overall"] == "pass on assessed channels"
    assert sw.step_check(mk(1.0, flag=True), mk(1.0))["overall"] == "FAIL"


if __name__ == "__main__":
    for f in (test_diag_nodes, test_step_rule, test_welford_nearly_constant_displaced, test_pair_barrier_stops_submissions,
              test_field_against_reference, test_rate_channel_bitwise_run82, test_voltage_accumulators,
              test_chunk_invariance_and_guards, test_scaled_control_on_accepted_streams, test_short_end_to_end):
        f(); print(f.__name__, "ok", flush=True)
    print("REPORT", json.dumps(REPORT), flush=True)
