"""Noise-free 82-region PING versus derived SL (network82_auto.py): pinned setup constants, CSR coupling against the
dense sum on both Heun stages, the field against an independent NumPy Heun step, G = 0 decoupling, bitwise agreement
with the existing three-node zero-noise kernel, chunk invariance, decimation, initial states, guards, cache refusal and
identity checks, normalization failure, the pair-barrier stop rule, and streamed analysis against an in-memory reference."""
import json, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import network82_auto as au, network82 as n82, network_compare as nk, network_fields as nfd, network_checkpoint as ck
import noise_compare as nc, noise_ensemble as ne, network_full as nfu, hemodynamics as hd, synaptic_drive as sd
import nodes

DT = 1e-5
_S = {}


def _setup(g="Gstar"):
    if g not in _S:
        _S[g] = au.setup(au.GS[g])
    return _S[g]


def test_setup_constants():
    R, net, (rp, ci, wv), prov = _setup()
    assert R["a0"] == R["r0"] == 0.49751061386386153 and R["dq"] == R["g1"]
    assert float(R["pt"]["par"]) == au.PAR == 354.86482439316916 and au.M_POOLED == 0.49779648762702605
    assert au.GS["G3star"] == 1.148390930343877 and au.GS["Gstar"] == 0.3827969767812924
    assert R["lam"].real > 0 and net["N"] == 82 and np.all(net["m"] == au.M_POOLED) and prov["sc_sha256"] == n82.SC_SHA256
    D = np.zeros((82, 82))
    for i in range(82):
        assert np.all(np.diff(ci[rp[i]:rp[i + 1]]) > 0)
        D[i, ci[rp[i]:rp[i + 1]]] = wv[rp[i]:rp[i + 1]]
    assert np.array_equal(D, net["W"])


def _dense_ping(X, net, R):
    """Dense-sum PING field with the existing compiled node field (nk._ping_drift)."""
    N, n = X.shape
    out = np.empty((N, n)); f = np.empty(n); a = np.empty(N)
    nk._ping_drift(1, X, float(net["par"][0]), R["ts"], np.ascontiguousarray(net["W"]), net["G"], np.array(net["m"]),
                   nfd.SPEC["NMM1"]["port"], nfd.SPEC["NMM1"]["port_gain"], out, f, a)
    return out


def _dense_sl(Z, net, R):
    outz = np.empty(Z.size, complex); outw = np.empty((Z.size, R["ns"])); src = np.empty(Z.size)
    nk._sl_drift(Z, np.zeros((Z.size, R["ns"])), False, R["lam"], R["c1"], R["pb"], R["a0"], R["dq"], R["dU"],
                 np.ascontiguousarray(net["W"]), net["G"], np.array(net["m"]), R["A_s"], R["Bw"], outz, outw, src)
    return outz


def test_csr_equals_dense_on_both_stages():
    """Bitwise CSR = dense drift at the initial states and at both Heun stages of the first steps, both couplings."""
    for g in au.GS:
        R, net, (rp, ci, wv), _ = _setup(g)
        init = nk.initial_conditions(R, net, 401)
        X = np.array(init["x"]).reshape(82, -1).copy(); Z = np.array(init["z"]).copy()
        f = np.empty(R["n"]); a = np.empty(82); src = np.empty(82); m = np.array(net["m"])
        for _ in range(3):
            F0 = np.empty_like(X); au._ping_drift(X, float(net["par"][0]), R["ts"], rp, ci, wv, net["G"], m, 5, 325.0, F0, f, a)
            assert np.array_equal(F0, _dense_ping(X, net, R))
            XP = X + F0 * DT
            F1 = np.empty_like(X); au._ping_drift(XP, float(net["par"][0]), R["ts"], rp, ci, wv, net["G"], m, 5, 325.0, F1, f, a)
            assert np.array_equal(F1, _dense_ping(XP, net, R))
            z0 = np.empty(82, complex); au._sl_drift(Z, R["lam"], R["c1"], R["pb"], R["a0"], R["dq"], rp, ci, wv, net["G"], m, z0, src)
            assert np.array_equal(z0, _dense_sl(Z, net, R))
            ZP = Z + z0 * DT
            z1 = np.empty(82, complex); au._sl_drift(ZP, R["lam"], R["c1"], R["pb"], R["a0"], R["dq"], rp, ci, wv, net["G"], m, z1, src)
            assert np.array_equal(z1, _dense_sl(ZP, net, R))
            X = X + 0.5 * (F0 + F1) * DT; Z = Z + 0.5 * (z0 + z1) * DT


def test_field_against_numpy_heun():
    """Independent NumPy Heun (network_fields.rhs for PING, the SL formula written out) over 30 steps at N = 82."""
    for g in au.GS:
        R, net, rcsr, _ = _setup(g)
        init = nk.initial_conditions(R, net, 402)
        o = au.run_auto(R, net, rcsr, DT, 10 * DT, 10 * DT, init, 10 * DT, 10 * DT)
        x = np.array(init["x"], float).ravel().copy(); z = np.array(init["z"]).copy()
        W, G, m = net["W"], net["G"], np.array(net["m"])
        def slf(z):
            r = R["r0"] + 2 * np.real(R["g1"] * z)
            return R["lam"] * z + R["c1"] * np.abs(z) ** 2 * z + R["pb"] * G * (W @ (r - m))
        for _ in range(30):
            k0 = nfd.rhs(net, x); k1 = nfd.rhs(net, x + k0 * DT); x = x + 0.5 * (k0 + k1) * DT
            s0 = slf(z); s1 = slf(z + s0 * DT); z = z + 0.5 * (s0 + s1) * DT
        assert np.allclose(o["final"]["x"].ravel(), x, rtol=1e-12, atol=1e-12)
        assert np.allclose(o["final"]["z"], z, rtol=1e-12, atol=1e-12)


def test_uncoupled_nodes_decouple():
    """At G = 0 each region of the 82-region run equals a one-region run from the same state, bitwise."""
    R, _, _, _ = _setup()
    R, net, rcsr, _ = au.setup(0.0)
    init = nk.initial_conditions(R, net, 401)
    o = au.run_auto(R, net, rcsr, DT, 20 * DT, 20 * DT, init, 10 * DT, 10 * DT)
    for i in (0, 41, 81):
        net1 = nfd.make_network("NMM1", np.zeros((1, 1)), 0.0, [au.M_POOLED], au.PAR)
        x1 = np.array(init["x"]).reshape(82, -1)[i:i + 1]
        o1 = au.run_auto(R, net1, au.csr(np.zeros((1, 1))), DT, 20 * DT, 20 * DT, dict(x=x1, z=init["z"][i:i + 1]), 10 * DT, 10 * DT)
        assert np.array_equal(o["mem"]["r"][:, i], o1["mem"]["r"][:, 0]) and np.array_equal(o["mem"]["zc"][i], o1["mem"]["zc"][0])
        assert np.array_equal(o["final"]["x"][i], o1["final"]["x"][0])


def test_three_node_bitwise_against_existing_kernel():
    """Chain at G*: PING and SLc states, both filtered first-order rate channels, both modal coordinates and the
    final states equal network_compare.run_network at zero noise bitwise; window sender sums agree with its retained
    means to rounding."""
    R = nk.reduced_setup("NMM1", "osc_nonoise")
    net = nfd.make_network("NMM1", nk.MOTIFS["chain"], au.GS["Gstar"], np.full(3, au.M_POOLED), au.PAR)
    init = nk.initial_conditions(R, net, 401)
    zero = lambda mm, agg: np.zeros((mm, 3))
    ref = nk.run_network(R, net, 0.0, DT, 50 * DT, 100 * DT, zero, 1, init, store_s=10 * DT, chunk=37)
    o = au.run_auto(R, net, au.csr(net["W"]), DT, 50 * DT, 50 * DT, init, 10 * DT, 10 * DT)
    assert np.array_equal(o["mem"]["r"][0], ref["f"][0]) and np.array_equal(o["mem"]["r"][1], ref["f"][1])
    assert np.array_equal(o["mem"]["zp"], ref["zp"]) and np.array_equal(o["mem"]["zc"], ref["zc"])
    assert np.array_equal(o["final"]["x"], ref["final"]["x"]) and np.array_equal(o["final"]["z"], ref["final"]["z"])
    both = o["window_sender_means"].mean(0)
    assert np.allclose(both[0], ref["a_mean"][0], rtol=1e-15, atol=0) and np.allclose(both[1], ref["a_mean"][1], rtol=1e-15, atol=0)
    assert np.array_equal(o["raw_rate_min"], ref["raw_rate_min"][:2]) and np.array_equal(o["raw_negative_count"], ref["raw_negative_count"][:2])


def test_chunk_invariance_decimation_and_guards():
    R, net, rcsr, _ = _setup()
    init = nk.initial_conditions(R, net, 401)
    h = DT / 2
    a = au.run_auto(R, net, rcsr, h, 40 * h, 40 * h, init, 4 * h, 8 * h, chunk=8)
    b = au.run_auto(R, net, rcsr, h, 40 * h, 40 * h, init, 4 * h, 8 * h)
    for k in ("r", "zp", "zc"):
        assert np.array_equal(a["mem"][k], b["mem"][k])
    assert np.array_equal(a["window_sender_means"], b["window_sender_means"]) and np.array_equal(a["final"]["x"], b["final"]["x"])
    c = au.run_auto(R, net, rcsr, h, 40 * h, 40 * h, init, 8 * h, 8 * h)          # rates stored at the modal cadence
    assert np.array_equal(b["mem"]["r"][:, :, 1::2], c["mem"]["r"])
    t05, _, _ = au.grid(b["mem"]["r"].shape[2], 4 * h, 40 * h, 40 * h); t1, _, _ = au.grid(c["mem"]["r"].shape[2], 8 * h, 40 * h, 40 * h)
    assert np.array_equal(t05[1::2], t1)
    bad = dict(init, x=np.array(init["x"]).copy()); bad["x"][3, 1] = 1e308
    try:
        au.run_auto(R, net, rcsr, h, 40 * h, 40 * h, bad, 4 * h, 8 * h); raise AssertionError("guard did not trip")
    except FloatingPointError:
        pass
    for kw in (dict(store_r=3.3 * h), dict(store_z=3.3 * h), dict(chunk=0), dict(chunk=True), dict(dt_s=-h), dict(burn_s=np.nan)):
        args = dict(dt_s=h, burn_s=40 * h, win_s=40 * h, store_r=4 * h, store_z=8 * h); args.update(kw)
        ch = args.pop("chunk", 200_000)
        try:
            au.run_auto(R, net, rcsr, args["dt_s"], args["burn_s"], args["win_s"], init, args["store_r"], args["store_z"], chunk=ch)
            raise AssertionError(f"{kw} accepted")
        except ValueError:
            pass


def test_initial_states_matched():
    R, net, _, _ = _setup()
    for ic in au.ICS:
        init = nk.initial_conditions(R, net, ic)
        assert np.array_equal(init["x"], nk.quad_reconstruct(R, init["z"])) and np.array_equal(init["z"], init["za"])
        rng = np.random.default_rng([20261012, 0, 82, ic, 41])
        assert np.array_equal(init["phases"], rng.uniform(0, 2 * np.pi, 82).tolist())
    assert not np.array_equal(nk.initial_conditions(R, net, 401)["z"], nk.initial_conditions(R, net, 402)["z"])


B0, W0 = 0.002, 0.001                                                   # 4-ms runs for cache tests


def _tmpdirs(tmp):
    au.CACHE = os.path.join(tmp, "cache"); au.RUNS = os.path.join(tmp, "runs")


def _rewrite(meta_path, key, arr):
    """Replace one cached array and make the sidecar self-consistent with it (hash, size, recorded shape)."""
    meta = json.load(open(meta_path)); p = os.path.join(au.HERE, meta["caches"][key]["path"])
    np.save(p, arr)
    meta["caches"][key].update(sha256=au.sha(p), bytes=os.path.getsize(p)); meta["shapes"][key] = list(arr.shape)
    json.dump(meta, open(meta_path, "w"))


def _expect_refusal(fn, what):
    try:
        fn(); raise AssertionError(f"{what} accepted")
    except RuntimeError:
        pass


def test_cache_refusal_identity_and_pins():
    saved = (au.CACHE, au.RUNS, au.sources, au.input_hashes)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            _tmpdirs(tmp)
            launch = au.pins()
            meta = au.integrate("Gstar", 401, "coarse", launch, burn=B0, win=W0)
            assert meta["status"] == "complete" and meta["setup_record"]["initial_z"]
            arr, mt = au.load_validated("Gstar", 401, "coarse", burn=B0, win=W0)
            assert arr["r"].shape == (2, 82, 4) and arr["zc"].dtype == np.complex128 and mt["identity"]["time_axis"] == au.TIME_META
            _expect_refusal(lambda: au.integrate("Gstar", 401, "coarse", launch, burn=B0, win=W0), "overwrite")
            _expect_refusal(lambda: au.load_validated("Gstar", 401, "coarse", burn=0.003, win=W0), "identity mismatch")
            side = au.paths("Gstar", 401, "coarse")[1]
            good = open(side).read()
            # initial-state mismatch, self-consistent wrong shape, NaN with a consistent hash, modified bytes
            m = json.loads(good); m["setup_record"]["initial_z"][0][0] += 1e-12; json.dump(m, open(side, "w"))
            _expect_refusal(lambda: au.load_validated("Gstar", 401, "coarse", burn=B0, win=W0), "initial-state mismatch")
            open(side, "w").write(good)
            zc = np.load(os.path.join(au.HERE, json.loads(good)["caches"]["zc"]["path"]))
            _rewrite(side, "zc", zc[:, :3])
            _expect_refusal(lambda: au.load_validated("Gstar", 401, "coarse", burn=B0, win=W0), "wrong shape")
            bad = zc.copy(); bad[5, 2] = complex(np.nan, 0.0); open(side, "w").write(good); _rewrite(side, "zc", bad)
            _expect_refusal(lambda: au.load_validated("Gstar", 401, "coarse", burn=B0, win=W0), "NaN")
            open(side, "w").write(good); _rewrite(side, "zc", zc.astype(np.complex64).astype(np.complex128) + 0)
            m = json.load(open(side)); m["caches"]["zc"]["sha256"] = "0" * 64; json.dump(m, open(side, "w"))
            _expect_refusal(lambda: au.load_validated("Gstar", 401, "coarse", burn=B0, win=W0), "hash mismatch")
            # changed source, calibration and protocol pins refuse integration and analysis
            for grp, key in (("sources", "network82_auto.py"), ("inputs", "calibration_checkpoint"), ("inputs", "protocol")):
                changed = dict(launch, **{grp: dict(launch[grp], **{key: "0"})})
                _expect_refusal(lambda: au.integrate("G3star", 402, "coarse", changed, burn=B0, win=W0), f"changed {key}")
                _expect_refusal(lambda: au.check_pins(changed), f"changed {key} before analysis")
            au.sources = lambda: dict(saved[2](), **{"network_full.py": "edited"})
            _expect_refusal(lambda: au.check_pins(launch), "edited source")
            au.sources = saved[2]
            au.input_hashes = lambda: dict(saved[3](), calibration_checkpoint="edited")
            _expect_refusal(lambda: au.check_pins(launch), "edited calibration")
        finally:
            au.CACHE, au.RUNS, au.sources, au.input_hashes = saved


def test_failure_after_allocation_is_accounted():
    """A run failing after its arrays are allocated leaves a failure sidecar with elapsed time and allocated bytes; the
    partial arrays are refused; the batch counts them and launches nothing further."""
    from concurrent.futures import ThreadPoolExecutor
    saved = (au.CACHE, au.RUNS, au.OUT, au.run_auto, au.launch_record)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            _tmpdirs(tmp); au.OUT = tmp
            def boom(*a, **k):
                raise FloatingPointError("guard failed (1) in chunk at step 0")
            au.run_auto = boom
            try:
                au.integrate("Gstar", 401, "fine", au.pins(), burn=B0, win=W0); raise AssertionError("failure not propagated")
            except FloatingPointError:
                pass
            side = au.paths("Gstar", 401, "fine")[1]; m = json.load(open(side))
            assert m["status"] == "failed" and m["allocated_bytes"] > 0 and m["elapsed_s"] >= 0
            assert m["allocated_bytes"] == sum(os.path.getsize(p) for p in au.paths("Gstar", 401, "fine")[0].values())
            _expect_refusal(lambda: au.load_validated("Gstar", 401, "fine", burn=B0, win=W0), "failed run")
            assert au.sidecar_account("Gstar", 401, "fine")[1:] == (m["allocated_bytes"], "failed")
            for f in os.listdir(au.CACHE):
                os.remove(os.path.join(au.CACHE, f))
            os.remove(side)
            au.launch_record = lambda: dict(ping_tree_clean=True, **au.pins())
            res = au.main_run({"coarse": 1e-3, "fine": 1e-3}, B0, W0, analysis_h=0.0, out_name="fail.json", executor=ThreadPoolExecutor(2))
            assert res["not_launched"] == [list(o) for o in au.ORDER[1:]]
            assert all(v["error"] and v["sidecar"] for v in res["runs"].values()) and res["totals"]["storage_GB"] > 0
            assert res["totals"]["output_GB_measured"] >= res["totals"]["storage_GB"]
        finally:
            au.CACHE, au.RUNS, au.OUT, au.run_auto, au.launch_record = saved


def test_range_counts_and_sender_quadrature():
    """Above-5/s and negative SL rates are counted without clipping; window sender means are right-endpoint quadrature."""
    R, net, rcsr, _ = _setup()
    init = nk.initial_conditions(R, net, 401)
    big = dict(x=init["x"], z=np.asarray(init["z"]) * 100.0)
    o = au.run_auto(R, net, rcsr, DT, 4 * DT, 3 * DT, big, DT, DT)
    r = R["r0"] + 2 * np.real(R["g1"] * o["mem"]["zc"])                 # SL rate at every state t = (k + 1) dt
    keep = slice(4, 10)                                                  # step indices [4, 10): states t in (4 dt, 10 dt]
    assert np.array_equal(o["raw_above_max_count"][1], (r[:, keep] > 5.0).sum(1)) and o["raw_above_max_count"][1].sum() > 0
    assert np.array_equal(o["raw_negative_count"][1], (r[:, keep] < 0).sum(1)) and o["raw_negative_count"][1].sum() > 0
    assert np.allclose(o["raw_rate_max"][1], r[:, keep].max(1), rtol=1e-14, atol=0) and o["raw_above_max_count"][0].sum() == 0
    src = R["a0"] + 2 * np.real(R["dq"] * o["mem"]["zc"])
    assert np.allclose(o["window_sender_means"][0, 1], src[:, 4:7].mean(1), rtol=1e-14, atol=0)
    assert np.allclose(o["window_sender_means"][1, 1], src[:, 7:10].mean(1), rtol=1e-14, atol=0)


def test_pair_barrier_stops():
    """Frozen order; a FAIL step check or a failed run stops every later pair; 'pass on assessed channels' does not."""
    from concurrent.futures import ThreadPoolExecutor
    saved = (au.job, au.analyze_pair, au.launch_record, au.check_pins, au.RUNS, au.OUT)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            au.RUNS = os.path.join(tmp, "runs"); au.OUT = tmp
            au.launch_record = lambda: dict(ping_tree_clean=True); au.check_pins = lambda launch: None
            us = {"coarse": 1e-3, "fine": 1e-3}
            for verdict, fail_run, want in (("FAIL", None, 1), ("pass", ("Gstar", 402, "fine"), 3), ("pass on assessed channels", None, 4)):
                calls = []
                def fake_job(args, fail_run=fail_run):
                    calls.append(tuple(args[:2]))
                    if tuple(args[:3]) == fail_run:
                        raise FloatingPointError("guard")
                    return 1.0, 1
                au.job = fake_job
                au.analyze_pair = lambda g, ic, b, w, v=verdict: dict(step_comparison={"W1": dict(overall=v), "W2": dict(overall="pass")},
                                                                       residuals={"x": dict(passes_1pct=True)}, normalization_failures=[],
                                                                       physical=dict(range_failure_count=0))
                res = au.main_run(us, 0.2, 0.4, analysis_h=0.0, out_name=f"b{want}.json", executor=ThreadPoolExecutor(2))
                assert sorted(set(calls)) == sorted(set(au.ORDER[:want])), calls
                assert res["not_launched"] == [list(o) for o in au.ORDER[want:]]
        finally:
            au.job, au.analyze_pair, au.launch_record, au.check_pins, au.RUNS, au.OUT = saved
    big = dict(coarse=1e6, fine=1e6)                                 # projected cap breach launches nothing
    with tempfile.TemporaryDirectory() as tmp:
        try:
            au.RUNS = os.path.join(tmp, "runs"); au.OUT = tmp
            au.launch_record = lambda: dict(ping_tree_clean=True); au.check_pins = lambda launch: None
            res = au.main_run(big, executor=ThreadPoolExecutor(2))
            assert res["not_launched"] == [list(o) for o in au.ORDER] and "cap" in res["log"][0]["event"]
        finally:
            au.job, au.analyze_pair, au.launch_record, au.check_pins, au.RUNS, au.OUT = saved


def test_physical_and_observation_failures_stop():
    """With passing step checks, a failed matching diagnostic, a normalization failure or a raw range violation stops
    every later pair; incomplete carrier assessments alone do not."""
    from concurrent.futures import ThreadPoolExecutor
    saved = (au.job, au.analyze_pair, au.launch_record, au.check_pins, au.RUNS, au.OUT)
    ok = dict(step_comparison={"W1": dict(overall="pass on assessed channels"), "W2": dict(overall="pass")},
              residuals={"PING/W1": dict(passes_1pct=True)}, normalization_failures=[], physical=dict(range_failure_count=0),
              budget={"rate/PING/-/W1/node0": dict(status="incomplete", reasons=["carrier control inapplicable"])})
    cases = (("matching", dict(ok, residuals={"PING/W1": dict(passes_1pct=False)}), 1),
             ("normalization", dict(ok, normalization_failures=[dict(arm="SL", node=3)]), 1),
             ("range", dict(ok, physical=dict(range_failure_count=2)), 1), ("carrier incomplete only", ok, 4))
    with tempfile.TemporaryDirectory() as tmp:
        try:
            au.RUNS = os.path.join(tmp, "runs"); au.OUT = tmp
            au.launch_record = lambda: dict(ping_tree_clean=True); au.check_pins = lambda launch: None
            au.job = lambda args: (1.0, 1)
            for name, res_, want in cases:
                au.analyze_pair = lambda g, ic, b, w, r=res_: r
                res = au.main_run({"coarse": 1e-3, "fine": 1e-3}, 0.2, 0.4, analysis_h=0.0, out_name=f"s_{name.split()[0]}.json",
                                  executor=ThreadPoolExecutor(2))
                assert res["not_launched"] == [list(o) for o in au.ORDER[want:]], (name, res["not_launched"])
                assert bool(au.pair_outcome(res_)) == (want == 1)
        finally:
            au.job, au.analyze_pair, au.launch_record, au.check_pins, au.RUNS, au.OUT = saved


# ------------------------------------------------------------------ streamed analysis ---------
def _synthetic(N=4, burn=10.0, win=200.0, seed=3, negative=False):
    """Fabricated stored records on a 4-region network: carrier at the SL frequency, slow tones and small noise."""
    rng = np.random.default_rng(seed)
    W = np.array([[0, 1, 0, 0.5], [1, 0, 1, 0], [0, 1, 0, 1], [0.5, 0, 1, 0]], float); W /= np.max(np.abs(np.linalg.eigvalsh(W)))
    R, net, _, _ = au.setup(au.GS["Gstar"], W=W)
    T = burn + 2 * win; T1 = int(round(T / 1e-3)); T05 = 2 * T1
    t05 = (np.arange(T05) + 1) * 5e-4; t1 = t05[1::2]
    om = R["lam"].imag + R["c1"].imag * (R["lam"].real / -R["c1"].real)
    Riso = np.sqrt(R["lam"].real / -R["c1"].real)
    def rates(t, a, i):
        slow = 1e-3 * (1 + a) * np.sin(2 * np.pi * (0.02 + 0.01 * i) * t) + 5e-4 * np.sin(2 * np.pi * 0.004 * t)
        car = 0.05 * np.cos(om * t + i)
        return R["r0"] + slow + 1e-3 * car + 1e-6 * rng.standard_normal(t.size)
    rh = np.array([[rates(t05, a, i) for i in range(N)] for a in range(2)])
    if negative:
        rh[1, 2] -= 2000.0
    rc = rh[:, :, 1::2] + 1e-7 * rng.standard_normal((2, N, T1))
    zf = {a: np.array([Riso * (1 + 1e-3 * np.sin(2 * np.pi * 0.03 * t1)) * np.exp(1j * (om * t1 + i)) for i in range(N)]) for a in au.ARMS}
    zc = {a: v * (1 + 1e-9) for a, v in zf.items()}
    fm = dict(dt_s=5e-6, filter_initialization=dict(PING=[R["r0"]] * N, SL=R["r0"]),
              window_sender_means=dict(PING=[[au.M_POOLED] * N] * 2, SL=[[R["r0"]] * N] * 2))
    return R, net, rc, rh, zc, zf, fm, burn, win


def _reference(R, net, r, burn, win, store=1e-3):
    """In-memory reference: ck.drive_variants, once-normalized drive, continuous BOLD and ck.band_stats per window."""
    M, _, _ = sd.drive_constants(dict(R["pt"], par=float(R["pt"]["par"])))
    V, _, _ = ck.drive_variants(M, float(nfd.tonic(net)[0]), net["G"], net["W"], np.array(net["m"]), r, np.zeros_like(r), R["ts"])
    t, Wm, norm = au.grid(r.shape[1], store, burn, win)
    out = {}
    for w, wm in Wm.items():
        out[(("rate", "-"), w)] = ck.band_stats(r[:, wm] / R["ts"], store_s=store)
        for v, vk in (("full", "full"), ("local", "no_long_range")):
            u = V[vk] / V[vk][:, norm].mean(1)[:, None]
            d = ck.band_stats(u[:, wm], store_s=store)
            out[(("drive", v), w)] = d
            yb = np.array([hd.linear_exact(ui - 1, store) for ui in u])
            out[(("bold", v), w)] = ck.band_stats(yb[:, wm], flag=d["low_band_fraction"], store_s=store)
    return out


def test_streamed_analysis_against_reference():
    R, net, rc, rh, zc, zf, fm, burn, win = _synthetic()
    res = au.analyze_arrays(R, net, rc, rh, zc, zf, fm, burn, win, inj=False)
    for ai, a in enumerate(au.ARMS):
        ref = _reference(R, net, rh[ai][:, 1::2], burn, win)
        for (key, w), st in ref.items():
            kind, v = key
            got = res["window_stats"]["d"][w]["arms"][a]
            got = got["rate"] if kind == "rate" else got[kind][v]
            assert np.allclose(got["power"], st["power"], rtol=1e-9, atol=0), (a, key, w)
            assert got["low_band_fraction"] == st["low_band_fraction"]
            for i in range(4):
                for j in range(4):
                    assert (got["fc"][i][j] is None) == (st["fc"][i][j] is None)
                    if st["fc"][i][j] is not None:
                        assert abs(got["fc"][i][j] - st["fc"][i][j]) < 1e-9
        refc = _reference(R, net, rc[ai], burn, win)
        assert np.allclose(res["window_stats"]["c"]["W2"]["arms"][a]["bold"]["full"]["power"], refc[(("bold", "full"), "W2")]["power"], rtol=1e-9)
    for k, p in res["paired"].items():
        assert p["identity_residual"] < 1e-10
    _, Wm, _ = au.grid(rc.shape[2], 1e-3, burn, win)
    row = res["budget"]["rate/SL/-/W1/node2"]
    assert np.isclose(row["E_step"], nfu.band_amp(rc[1, 2][Wm["W1"]] - rh[1, 2, 1::2][Wm["W1"]], 1e-3), rtol=1e-12)
    assert row["status"] in ("separated", "incomplete") and "numerical_separated" in row and "carrier_applicable" in row
    assert len(res["occupation"]["SL"]["fractions"]) == int((burn + 2 * win) // 100)
    assert all(abs(sum(f) - 1) < 1e-12 for f in res["occupation"]["PING"]["fractions"])
    assert len(res["secondary_band"]) == 2 * 5 * 2 * 4 and res["step_comparison"]["W1"]["overall"] in ("pass", "pass on assessed channels", "FAIL")
    assert res["residuals"]["PING/W1"]["passes_1pct"] and res["residuals"]["SL/W2"]["passes_1pct"]
    wr = res["windows"]["1ms/W2"]
    assert wr["n"] == 200_000 and np.isclose(wr["t_first"], burn + win) and len(wr["primary_hz"]) == 19
    full = au.window_record(2_100_000, 4_200_000, au.BURN, au.WIN)
    for g, n in (("1ms", 1_000_000), ("0.5ms", 2_000_000)):
        for w, a in (("W1", 100.0), ("W2", 1100.0)):
            r_ = full[f"{g}/{w}"]
            assert r_["n"] == n and np.isclose(r_["t_first"], a) and np.isclose(r_["t_last"], a + 1000.0 - 1000.0 / n)
            assert len(r_["primary_hz"]) == 91 and np.isclose(r_["primary_hz"][0], 0.01) and np.isclose(r_["primary_hz"][-1], 0.1)
            assert len(r_["secondary_hz"]) == 9 and np.isclose(r_["secondary_hz"][-1], 0.009)
    # the injection check runs on one small record (all entries) without error
    small = _synthetic(win=100.0)
    res2 = au.analyze_arrays(*small[:7], small[7], small[8], inj=True)
    assert all(r["injection"] is not None for r in res2["budget"].values())


def test_normalization_failure_is_recorded():
    R, net, rc, rh, zc, zf, fm, burn, win = _synthetic(win=100.0, negative=True)
    res = au.analyze_arrays(R, net, rc, rh, zc, zf, fm, burn, win, inj=False)
    assert any(f["arm"] == "SL" and f["node"] == 2 for f in res["normalization_failures"])
    assert "failure" in res["window_stats"]["d"]["W1"]["arms"]["SL"]["drive"]["local"]
    assert "failure" not in res["window_stats"]["d"]["W1"]["arms"]["PING"]["drive"]["full"]


if __name__ == "__main__":
    import time
    only = sys.argv[1:]
    for f in (test_setup_constants, test_csr_equals_dense_on_both_stages, test_field_against_numpy_heun, test_uncoupled_nodes_decouple,
              test_three_node_bitwise_against_existing_kernel, test_chunk_invariance_decimation_and_guards, test_initial_states_matched,
              test_cache_refusal_identity_and_pins, test_failure_after_allocation_is_accounted,
              test_range_counts_and_sender_quadrature, test_pair_barrier_stops, test_physical_and_observation_failures_stop, test_streamed_analysis_against_reference,
              test_normalization_failure_is_recorded):
        if only and f.__name__ not in only:
            continue
        t0 = time.time(); f(); print(f.__name__, "ok", f"{time.time() - t0:.1f} s", flush=True)
