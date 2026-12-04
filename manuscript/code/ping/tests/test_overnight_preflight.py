"""Preflight of the overnight runner (network82_overnight.py, overnight_release.md 4ee5e0b). At most 20 simulated
seconds of neural integration (compilation reported separately); full-length extraction measured on a synthetic record.
  kernel   - beta = 0 setup and initial states equal network82_het (alpha = 1); PING/SL1 channels, modal coordinates,
             final states and sender sums equal network82_rk4.run_rk4 at both steps; chunk invariance;
  quad     - native quadratic and sigmoid-only channels equal an offline biquad of the stepwise observation;
  setup    - G = 0 decoupling; parameter/drive identity p_ref - G m k = p0 - G m k + beta rho; four below-Hopf
             reference nodes at 1.6 beta_H run finite with baseline R0; nonfinite initial state rejected;
  extract  - synthetic 4-channel record: compact extraction keys, equality with direct network82_pilot.extract on the
             channel pairs, phase-gap masking; archive write/reload; refusals (corrupted NPZ, changed sidecar, missing key,
             overwrite); job path on a 0.5-s record (archive, validation, retirement);
  sched    - admission of two 16.5-GB pairs under 40 GB; refusal under 30 GB; elapsed reservation;
  timing   - 1 s at each step; full-length synthetic extraction time and peak RSS in a spawned worker.
Writes the record to the path given; exits nonzero on any failure."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import json, shutil, sys, tempfile, time, resource
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import network82_overnight as ov, network82_het as h, network82_rk4 as rk, network82_auto as au, network82_pilot as pl
from network82_auto import nk, nc

SIM = {"s": 0.0}


def _full_synth_extract(root):
    """Spawned worker: write a full-length synthetic 4-channel raw record (16.5 GB) and extract it; time and RSS."""
    burn, win = ov.BURN, ov.WIN; N = 82
    R, Rs, net, _, _, _ = ov.setup(3.0, 0.0)
    T1 = int(round((burn + 2 * win) / 1e-3)); T05 = 2 * T1
    paths_ = {k: os.path.join(root, f"full_{k}.npy") for k in ("r", "zp", "zc")}
    r = np.lib.format.open_memmap(paths_["r"], "w+", np.float64, (4, N, T05))
    zp = np.lib.format.open_memmap(paths_["zp"], "w+", np.complex128, (N, T1)); zc = np.lib.format.open_memmap(paths_["zc"], "w+", np.complex128, (N, T1))
    rng = np.random.default_rng(3); R0 = h.r_iso(R)
    for s0 in range(0, T1, 200_000):
        t = (np.arange(s0, min(s0 + 200_000, T1)) + 1) * 1e-3
        ph = 2 * np.pi * (32.27 + 1e-3 * rng.standard_normal((N, 1))) * t
        z = R0 * (1 + 0.05 * np.sin(2 * np.pi * 0.03 * t)) * np.exp(1j * ph)
        zp[:, s0:s0 + t.size] = z; zc[:, s0:s0 + t.size] = z
    for s0 in range(0, T05, 400_000):
        t = (np.arange(s0, min(s0 + 400_000, T05)) + 1) * 5e-4
        for c in range(4):
            r[c, :, s0:s0 + t.size] = 0.5 + 1e-6 * (c + 1) * np.sin(2 * np.pi * 0.04 * t)[None, :] * np.ones((N, 1))
    r.flush(); zp.flush(); zc.flush(); del r, zp, zc
    meta = dict(identity=dict(level="h0p5ms"), filter_initialization={c: [0.5] * N for c in ov.CHANNELS}, initial=dict(z=[[R0, 0.0]] * N))
    t0 = time.time()
    A, S = ov.extract_record(paths_, meta, R, Rs, net, burn, win)
    t_ext = time.time() - t0
    t1 = time.time(); rc = ov.recipe_check(paths_, meta, R, Rs, net, burn, win); t_rec = time.time() - t1
    nbytes = sum(v.nbytes for v in A.values())
    for p in paths_.values():
        os.remove(p)
    return dict(extraction_s=t_ext, recipe_s=t_rec, archive_array_bytes=nbytes, peak_rss_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
                n_keys=len(A), keys_ok=set(A) == ov.expected_keys("h0p5ms", burn, win))


def main(record):
    t_all = time.time(); src0 = ov.sources()
    root = tempfile.mkdtemp(prefix="overnight_preflight_", dir=os.path.dirname(ov.DIRS["scratch"]))
    res = dict(checks={}, timing={}, sources_before=src0, tmp=root)
    def check(name, ok, **kw):
        res["checks"][name] = dict(status="pass" if ok else "FAIL", **kw); print(name, res["checks"][name]["status"], kw if kw else "", flush=True)
    def refuses(fn, word):
        try:
            fn(); return False
        except RuntimeError as e:
            return word in str(e)
    def sim(T):
        SIM["s"] += T

    # ---------------- kernel identity
    R, Rs, net, rcsr, prov, info = ov.setup(3.0, 0.0)
    R2, Rs2, net2, rcsr2, _ = h.setup(au.GS["G3star"], 1.0)
    init = ov.initial_conditions(R, Rs, net, 402); init2 = h.initial_conditions(R2, Rs2, net2, 402)
    check("beta0_setup_and_initial_equal_het_alpha1", np.array_equal(init["x"], init2["x"]) and np.array_equal(init["z"], init2["z"])
          and np.array_equal(net["par"], net2["par"]) and au._same(h.reduction_record(R, Rs, net), h.reduction_record(R2, Rs2, net2)))
    t0 = time.time(); ov.run4(R, Rs, net, rcsr, 5e-4, 0.004, 0.002, init, 5e-4); sim(0.008); res["timing"]["compile_s"] = time.time() - t0
    for lv, L in ov.LEVELS.items():
        o = ov.run4(R, Rs, net, rcsr, L["dt_s"], 0.004, 0.002, init, 5e-4); o2 = rk.run_rk4(R2, Rs2, net2, rcsr2, L["dt_s"], 0.004, 0.002, init2, 5e-4); sim(0.016)
        same = (np.array_equal(o["mem"]["r"][:2], o2["mem"]["r"]) and np.array_equal(o["mem"]["zc"], o2["mem"]["zc"]) and np.array_equal(o["mem"]["zp"], o2["mem"]["zp"])
                and np.array_equal(o["final"]["x"], o2["final"]["x"]) and np.array_equal(o["final"]["z"], o2["final"]["z"]) and np.array_equal(o["window_sender_means"], o2["window_sender_means"]))
        check(f"ping_sl1_equal_frozen_kernel_{lv}", bool(same))
    a = ov.run4(R, Rs, net, rcsr, 5e-4, 0.1, 0.05, init, 5e-4); b = ov.run4(R, Rs, net, rcsr, 5e-4, 0.1, 0.05, init, 5e-4, chunk=37); sim(0.4)
    check("chunk_invariance", all(np.array_equal(a["mem"][k], b["mem"][k]) for k in ("r", "zp", "zc")))

    # ---------------- native quadratic channels vs offline biquad of the stepwise observation
    dt = 5e-4
    o = ov.run4(R, Rs, net, rcsr, dt, 0.01, 0.005, init, dt, store_z=dt); sim(0.02)
    co = o["coefficients"]; A_ = h.arrays(Rs); z = o["mem"]["zc"]; z0 = np.array(init["z"])
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt); worst = 0.0
    for c, (kk, gg) in ((2, (co["kappa"], co["g20"])), (3, (co["kappa_sig"], co["g20_sig"]))):
        for i in (0, 40, 81):
            raw = A_["r0"][i] + 2 * np.real(A_["g1"][i] * z[i]) + kk[i] * np.abs(z[i]) ** 2 + np.real(gg[i] * z[i] ** 2)
            st = nc.filter_init(coef, A_["r0"][i] + kk[i] * abs(z0[i]) ** 2 + np.real(gg[i] * z0[i] ** 2)).copy()
            y = np.array([nk._biquad(coef, st, x) for x in raw])
            worst = max(worst, float(np.max(np.abs(y - o["mem"]["r"][c, i]))))
    check("native_quadratic_channels_equal_offline_biquad", worst < 1e-13, max_abs=worst)

    # ---------------- setup checks
    Rg, Rsg, netg, rcsrg, _, infog = ov.setup(0.0, 0.8); ig = ov.initial_conditions(Rg, Rsg, netg, 402)
    o1 = ov.run4(Rg, Rsg, netg, rcsrg, 5e-4, 0.01, 0.005, ig, 5e-4)
    ig2 = dict(ig, x=ig["x"].copy()); ig2["x"][5] = ig2["x"][5] * 1.01
    o2 = ov.run4(Rg, Rsg, netg, rcsrg, 5e-4, 0.01, 0.005, ig2, 5e-4); sim(0.04)
    others = [i for i in range(82) if i != 5]
    check("G0_decoupling", np.array_equal(o1["mem"]["r"][:, others], o2["mem"]["r"][:, others]) and not np.array_equal(o1["mem"]["r"][:, 5], o2["mem"]["r"][:, 5]))
    Rb, Rsb, netb, rcsrb, _, infob = ov.setup(3.0, 1.6); rho = ov.receptor_map(); k = netb["W"].sum(1)
    tonic = np.array(au.nfd.tonic(netb)); comp = -netb["G"] * (netb["W"] @ np.array(netb["m"]))
    check("parameter_drive_identity", np.allclose(tonic + comp, au.PAR - netb["G"] * au.M_POOLED * k + 1.6 * ov.BETA_H * rho, rtol=0, atol=1e-10)
          and np.allclose(tonic, au.PAR + 1.6 * ov.BETA_H * rho, rtol=0, atol=1e-12))
    ib = ov.initial_conditions(Rb, Rsb, netb, 402)
    ob = ov.run4(Rb, Rsb, netb, rcsrb, 5e-4, 0.02, 0.01, ib, 5e-4); sim(0.04)
    check("below_hopf_reference_nodes_run_finite", infob["below_hopf"] == [4, 14, 38, 48] and np.all(np.isfinite(ob["mem"]["r"])) and ib["R0_baseline"] == h.r_iso(R),
          below_hopf=infob["below_hopf"])
    bad = dict(init, x=init["x"].copy()); bad["x"][0][0] = np.nan
    try:
        ov.run4(R, Rs, net, rcsr, 5e-4, 0.004, 0.002, bad, 5e-4); check("nonfinite_rejected", False)
    except FloatingPointError:
        check("nonfinite_rejected", True)

    # ---------------- synthetic extraction, archive, refusals
    burn, win = 10.0, 100.0; T1 = int(round((burn + 2 * win) / 1e-3))
    dirs = dict(out=os.path.join(root, "out"), archive=os.path.join(root, "out", "archive"), scratch=os.path.join(root, "scratch"))
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    t = (np.arange(T1) + 1) * 1e-3; t05 = (np.arange(2 * T1) + 1) * 5e-4; R0 = h.r_iso(R); rng = np.random.default_rng(1)
    z = R0 * (1 + 0.05 * np.sin(2 * np.pi * 0.03 * t)) * np.exp(1j * (2 * np.pi * (32.27 + 1e-3 * rng.standard_normal((82, 1))) * t))
    z[0, 120_000:121_500] = 0.0
    r = np.stack([0.5 + 1e-6 * (c + 1) * np.sin(2 * np.pi * 0.04 * t05 + c)[None, :] * np.ones((82, 1)) for c in range(4)])
    paths_ = ov.raw_paths(3.0, 0.0, "h0p5ms", 499, dirs)
    np.save(paths_["r"], r); np.save(paths_["zp"], z); np.save(paths_["zc"], z)
    meta = dict(identity=ov.identity(3.0, 0.0, "h0p5ms", 499, burn, win), filter_initialization={c: [0.5] * 82 for c in ov.CHANNELS},
                initial=dict(z=[[R0, 0.0]] * 82), caches={k: dict(path=os.path.relpath(p, ov.HERE), sha256=ov.sha(p), bytes=os.path.getsize(p)) for k, p in paths_.items()})
    A, S = ov.extract_record(paths_, meta, R, Rs, net, burn, win)
    A1, _ = pl.extract(r[0:2], z, z, 5e-4, 5e-4, dict(PING=[0.5] * 82, SL=[0.5] * 82), R, [R] * 82, net, burn, win)
    A2, _ = pl.extract(r[2:4], z, z, 5e-4, 5e-4, dict(PING=[0.5] * 82, SL=[0.5] * 82), R, [R] * 82, net, burn, win)
    eq = (set(A) == ov.expected_keys("h0p5ms", burn, win) and np.array_equal(A["F1|SL1|bold|full|W1"], A1["F1|SL|bold|full|W1"])
          and np.array_equal(A["F1|SLq|bold|full|W1"], A2["F1|PING|bold|full|W1"]) and np.array_equal(A["C05|SLsig|rate|-|W2"], A2["C05|SL|rate|-|W2"]))
    check("extraction_keys_and_equality_with_direct_extract", bool(eq), n_keys=len(A))
    # revised after run 1: the dropout at 120-121.5 s lies in W2 = [110, 210) s of this synthetic record, not W1
    check("phase_gap_masked", S["phases"]["PING"]["W2"]["phase_valid"][0] is False and S["phases"]["PING"]["W2"]["kuramoto_mean"] is None
          and S["phases"]["PING"]["W1"]["phase_valid"][0] is True)
    json.dump(dict(tag=ov.tag(3.0, 0.0, "h0p5ms", 499), status="complete", identity=meta["identity"], launch=ov.pins()), open(ov.sidecar_path(3.0, 0.0, "h0p5ms", 499, dirs), "w"))
    ov.write_archive(3.0, 0.0, "h0p5ms", 499, A, S, meta, dirs)
    ov.load_archive(3.0, 0.0, "h0p5ms", 499, dirs, burn, win); check("archive_reload", True)
    npz, js, _ = ov.archive_paths(3.0, 0.0, "h0p5ms", 499, dirs); bak = {x: open(x, "rb").read() for x in (npz, js, ov.sidecar_path(3.0, 0.0, "h0p5ms", 499, dirs))}
    def restore():
        for x, bb in bak.items():
            open(x, "wb").write(bb)
    with open(npz, "r+b") as fh:
        fh.seek(300); c_ = fh.read(1); fh.seek(300); fh.write(bytes([c_[0] ^ 1]))
    check("archive_corrupted_refused", refuses(lambda: ov.load_archive(3.0, 0.0, "h0p5ms", 499, dirs, burn, win), "hash")); restore()
    sp = ov.sidecar_path(3.0, 0.0, "h0p5ms", 499, dirs); d = json.load(open(sp)); d["x"] = 1; json.dump(d, open(sp, "w"))
    check("archive_changed_sidecar_refused", refuses(lambda: ov.load_archive(3.0, 0.0, "h0p5ms", 499, dirs, burn, win), "sidecar")); restore()
    A3 = dict(np.load(npz)); A3.pop("F2|SLq|rate|-|W1"); np.savez(npz, **A3); m_ = json.load(open(js)); m_["npz_sha256"] = ov.sha(npz); json.dump(m_, open(js, "w"))
    check("archive_missing_key_refused", refuses(lambda: ov.load_archive(3.0, 0.0, "h0p5ms", 499, dirs, burn, win), "schema")); restore()
    check("archive_overwrite_refused", refuses(lambda: ov.write_archive(3.0, 0.0, "h0p5ms", 499, A, S, meta, dirs), "overwrite"))
    launch = ov.pins()
    acc = ov.record_job(3.0, 0.0, "h0p5ms", 405, launch, dirs, 0.25, 0.125, 36.0); sim(0.5)
    ret = json.load(open(ov.archive_paths(3.0, 0.0, "h0p5ms", 405, dirs)[2]))
    check("record_job_archives_and_retires", acc["status"] == "ok" and ret["status"] == "retired" and not any(os.path.exists(p) for p in ov.raw_paths(3.0, 0.0, "h0p5ms", 405, dirs).values()),
          job_status=acc["status"], costs={k: acc[k] for k in ("integration_s", "extraction_s", "archive_s", "retire_s")})

    # ---------------- scheduler admission
    import network82_overnight_launch as wl
    meas = dict(integration_s=dict(h0p5ms=200.0, h0p25ms=350.0), extraction_s=600.0, io_s=60.0, archive_bytes=1.2e8)
    alloc = {"s": 0.0}
    def job_(j):
        alloc["s"] += 16.5e9; time.sleep(0.3); alloc["s"] -= 16.5e9
        return dict(level="x", ic=j[2], status="ok", integration_s=1.0, extraction_s=1.0, archive_s=0.0, retire_s=0.0, peak_rss_GB=1.0)
    class Slow:
        def __init__(self): self.ex = ThreadPoolExecutor(2)
        def submit(self, fn, *a_):
            f = self.ex.submit(fn, *a_); time.sleep(0.1); return f
    for name, cap, want in (("admits_two_pairs_under_40GB", 40.0, 2), ("refuses_second_pair_under_30GB", 30.0, 1)):
        log = []; alloc["s"] = 0.0
        out = pl.run_queue([(3.0, 0.0, 402), (3.0, 0.0, 403)], job_, Slow(), dict(workers=2, compute_hours=24, elapsed_hours=12, output_GB=16, scratch_GB=cap, rss_GB=36, summary_reserve_s=1800),
                           dirs, log, forecast_job=wl.forecast_job_factory(meas), allocated=lambda j: (0, 16.5e9 if alloc["s"] > 0 else 0), measure=lambda: (0, alloc["s"]))
        check(f"sched_{name}", sum(e["event"] == "submitted" for e in log[:4]) == want, submitted=out["totals"]["submitted"])
    log = []
    out = pl.run_queue([(3.0, 0.0, 402)], job_, ThreadPoolExecutor(1), dict(workers=2, compute_hours=24, elapsed_hours=0.5, output_GB=16, scratch_GB=40, rss_GB=36, summary_reserve_s=1800),
                       dirs, log, forecast_job=wl.forecast_job_factory(meas))
    check("sched_elapsed_reservation_refuses", out["totals"]["submitted"] == 0)

    # ---------------- timing (2 simulated seconds) and full-length synthetic extraction
    tm = {}
    for lv, L in ov.LEVELS.items():
        t0 = time.time(); ov.run4(R, Rs, net, rcsr, L["dt_s"], 0.5, 0.25, init, 5e-4); tm[lv] = time.time() - t0; sim(1.0)
    with ProcessPoolExecutor(1, mp_context=mp.get_context("spawn")) as ex:
        fx = ex.submit(_full_synth_extract, root).result()
    check("full_length_synthetic_extraction", fx["keys_ok"] and fx["peak_rss_GB"] < 36.0, **fx)
    res["forecast_inputs"] = dict(integration_s={lv: tm[lv] * 2100 for lv in tm}, extraction_s=fx["extraction_s"], recipe_s=fx["recipe_s"],
                                  io_s=60.0, archive_bytes=fx["archive_array_bytes"] * 1.05, extraction_peak_rss_GB=fx["peak_rss_GB"])
    res["simulated_seconds"] = SIM["s"]
    check("simulated_seconds_within_20", SIM["s"] <= 20.0, simulated_s=SIM["s"])
    res["timing"]["total_s"] = time.time() - t_all
    res["peak_rss_GB_main"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    res["sources_after"] = ov.sources(); check("sources_unchanged", res["sources_after"] == src0)
    res["all_pass"] = all(c["status"] == "pass" for c in res["checks"].values()); res["overall"] = "pass" if res["all_pass"] else "FAIL"
    json.dump(au.ck._clean(res), open(record, "w"), indent=1, default=str)
    shutil.rmtree(root)
    return res["all_pass"]


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
