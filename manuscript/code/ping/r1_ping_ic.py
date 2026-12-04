"""Block I: initial-condition sensitivity of the noisy PING- regime (Kaiti's notes/2026-10-23_kaiti_synthesis/ping_minus_ic_handoff.md,
2230393; K's request for additional initial conditions). Prepared, not released.

Four records at the accepted native PING- setting of the independent-noise ensemble: the noise paths of seeds 4201 and 4202 (drawn from
absolute time zero exactly as in their accepted equilibrium-start records, which are the baselines) crossed with two replacement neural
initial states, the full 82 x 10 final states of the accepted native seed-4203 and seed-4204 archives (physically realized network states,
independent of the test paths; labeled by their source, not new noise seeds). Everything else (operating point, native incoming
transmission, unfiltered noise scale, step, coupling, parameters, 3000-s duration, 600-s retention start, 1000-s production windows,
normalization interval) is the accepted native case. The observation and filter memories follow the baseline initialization protocol
applied to the replacement state (the frozen runner initializes the rate anti-alias filters at the initial rates, the delivered-input
filter at the initial coupling and the direct-noise filter at zero); the changed factor is the neural initial state only. The setting
check keeps verifying the equilibrium and input-vector hashes (x0_sha, p_sha, setting_npz_sha256); the replacement state carries its own
pinned source archive, array hash, rates and physical checks under initial_state, verified again by the worker before integration.

Implementation. Frozen modules are imported, never edited. record_ic is a copy of r1_q2noisyf.record_noisyf with declared insertions
(the pinned replacement state in place of the equilibrium as the integration's initial state; compact startup diagnostics: a replay of
the record's first STARTUP_S seconds and of the equilibrium start under the same noise path at 1-s resolution, with the first 10-s mean
witnessed against the archived onset diagnostic; extra archive fields and metadata). The bypass (kind equilibrium) reproduces the frozen
record path bitwise, demonstrated at the kernel level and against the frozen fixture record of the ensemble block.

    ../.venv/bin/python r1_ping_ic.py check | plan | fixture | witness | run <release-commit> | record <case> | record_fixture <case> <out_dir>
"""
import copy, csv, glob, json, os, subprocess, sys, time, traceback
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import network_compare as nk
import r1_core as rc, r1_observe as ro, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b
import r1_q2 as q2, r1_q2fast as fq, r1_q2isominus as qim, r1_q2noisyf as qm, r1_slcal as sl, r1_noise_ens as ne

BLOCK = "pingic"; OUT = os.path.join(rc.NOTES, "2026-10-23_klaus_pingic"); SCRATCH = os.path.join(rc.SCRATCH, "fit_pingic")
FIX_DIR = os.path.join(rc.SCRATCH, "fixture_pingic"); FIX_SCRATCH = os.path.join(rc.SCRATCH, "fit_pingic_fixture")
SPEC = "2230393"; SPEC_NOTE = "notes/2026-10-23_kaiti_synthesis/ping_minus_ic_handoff.md"
BASE_DIR = os.path.join(rc.NOTES, "2026-10-23_klaus_noiseens"); BASE_RELEASE = "496fdb6"; BASE_ACCEPT = "notes/2026-10-23_kaiti_synthesis/noise_results_review.md"
PATH_SEEDS = (4201, 4202); STATE_SEEDS = (4203, 4204); PREFIX = "q2i"; DT = s3b.DT; STARTUP_S = 60
HOURS_CEILING = 2.0; RSS_CEILING_GB = 45.0; MIN_FREE_GB = 60.0; MARGIN_GB = 10.0; EST_S = 660.0
KERNELS = ne.KERNELS; FIX_SCHED = ne.FIX_SCHED
VARY = {"id", "variant", "id_prefix", "block", "task", "spec", "spec_notes", "release", "frozen_from", "independent_factor", "initial_state", "model"}


# ------------------------------------------------------------------ baselines, states, cases ------------------------------------------------
def accepted(seed):
    """An accepted native record of the ensemble block (release 496fdb6): case, result, sidecar, ledger row; archive hash verified."""
    cid = f"s3b_q2enative_a1_b0.5_ell0.6_c100_seed{seed}_dt0.25ms"; cp = os.path.join(BASE_DIR, "cases", cid + ".json"); arc = os.path.join(BASE_DIR, "records", cid + ".npz")
    case = json.load(open(cp)); res = json.load(open(os.path.join(BASE_DIR, "results", cid + ".json"))); side = json.load(open(arc[:-4] + ".json"))
    led = json.load(open(os.path.join(BASE_DIR, "ledger.json")))["rows"]; row = [r for r in led if r.get("kind") == "job_done" and r.get("job") == cid and r.get("release") == BASE_RELEASE]
    h = rc.sha(arc)
    if not row or not (h == res["npz_sha256"] == side["npz_sha256"] == row[-1]["npz_sha256"]) or case.get("release") != BASE_RELEASE or side["identity"]["case"] != cid:
        raise RuntimeError(f"accepted record of seed {seed} is not consistent (ledger, result, sidecar, archive)")
    return dict(id=cid, case=case, case_sha256=rc.sha(cp), case_path=os.path.relpath(cp, rc.ROOT), result=res, sidecar=side, archive=os.path.relpath(arc, rc.ROOT), archive_abs=arc, npz_sha256=h, ledger_row=row[-1])


def state_spec(state_seed, x_eq):
    """The pinned replacement initial state: the final 82 x 10 state of the accepted native record of state_seed."""
    a = accepted(state_seed)
    with np.load(a["archive_abs"]) as z:
        x = np.ascontiguousarray(z["final"], float); phys = int(np.sum(z["physical_ok"])); rw = z["rate_window"]
    r = np.array([nk._sender(1, x[i]) for i in range(x.shape[0])])
    return dict(kind="final_state", source_seed=state_seed, source_case=a["id"], source_case_sha256=a["case_sha256"], source_archive=a["archive"], source_npz_sha256=a["npz_sha256"], source_release=BASE_RELEASE, source_acceptance=BASE_ACCEPT,
                array="final", array_time_s=3000.0, shape=list(x.shape), x_init_sha=s3.sha_arr(x), rates=dict(min=float(r.min()), median=float(np.median(r)), max=float(r.max())), source_physical_ok_nodes=phys,
                source_rate_window_mean_median=float(np.median(rw[1, :, 0])), abs_dev_from_equilibrium=dict(max=float(np.abs(x - x_eq).max()), rms=float(np.sqrt(np.mean((x - x_eq) ** 2)))),
                equilibrium_x0_sha=s3.sha_arr(np.ascontiguousarray(x_eq)), label=f"physically realized network state at t = 3000 s of the accepted native seed-{state_seed} record; a replacement neural initial state, not a new noise seed")


def equilibrium_spec(x_eq):
    return dict(kind="equilibrium", x_init_sha=s3.sha_arr(np.ascontiguousarray(x_eq)), equilibrium_x0_sha=s3.sha_arr(np.ascontiguousarray(x_eq)), shape=list(x_eq.shape), label="the reviewed equilibrium (bypass; the frozen record path)")


def ic_cases(sched=None, path_seeds=PATH_SEEDS, state_seeds=STATE_SEEDS, with_bypass=False, S=None):
    """The accepted native case of each path seed (rebuilt through the frozen builder as in the ensemble block), cloned per replacement
    state; only the declared keys change."""
    base, S = ne.ping_cases(sched, seeds=path_seeds, S=S); out = []
    for c0 in base:
        sd = c0["seed"]; b = accepted(sd); x_eq = qim.setting(S, c0)["x"].reshape(S["net"]["N"], 10)
        kinds = ([("none", equilibrium_spec(x_eq))] if with_bypass else []) + [(f"state{ss}", state_spec(ss, x_eq)) for ss in state_seeds]
        for tag, ist in kinds:
            c = copy.deepcopy(c0); c["id"] = c0["id"].replace("q2enative", f"{PREFIX}{tag}")
            c.update(model="ping", variant=f"{PREFIX}{tag}", id_prefix=PREFIX, block=f"fit_{BLOCK}", spec=SPEC, spec_notes=[SPEC_NOTE], release=None,
                     task=("initial-condition sensitivity of the noisy PING- regime: the accepted native noise path started from " + (f"the final state of the accepted seed-{ist['source_seed']} record" if tag != "none" else "the reviewed equilibrium (bypass witness)")),
                     frozen_from=dict(model="ping", case=b["id"], case_sha256=b["case_sha256"], archive=b["archive"], npz_sha256=b["npz_sha256"], release=BASE_RELEASE, block="fit_noiseens", acceptance=BASE_ACCEPT, role="equilibrium-start baseline under the same noise path"),
                     independent_factor="neural initial state only: the PCG64(seed) latent noise path, the equilibrium and input-vector checks, parameters, coupling, onset, windows, normalization interval and the observation initialization protocol are the accepted native case; the observation and filter memories are initialized from the replacement state by the frozen runner",
                     initial_state=ist)
            out.append(c)
    return out, S


def all_cases(sched=None):
    return ic_cases(sched)[0]


# ------------------------------------------------------------------ startup diagnostics -----------------------------------------------------------
def startup_replay(S, c, x_init, p, m, modal, sig, bo, T=float(STARTUP_S)):
    """The record's first T seconds (same initial state, generator and chunking) with the rate and envelope stores kept in memory: per node,
    1-s means of the filtered rate r_f and of the modal envelope |z|. The first 10-s mean of the chunk means of r_f is returned for the
    witness against the archived onset diagnostic."""
    N = S["net"]["N"]; dt = c["dt"]; on = c["onset"]; csr = S["net"]["csr"]; gen = rc.noise_stream(c["seed"], N); X = np.array(x_init, float).copy(); Q = fq.q_init_fast(X, m, "native")
    per_r = rc.steps(1.0, rc.STORE_R); per_z = rc.steps(1.0, rc.STORE_Z); n_seg = int(round(T / s3.SEGMENT_S)); rate = []; env = []; r_first10 = []; fst = fc = fx = None
    for k in range(n_seg):
        o = qm.run_native_noisyf(X, Q, p, c["G"], m, dt, s3.SEGMENT_S, csr, "native", modal, k * s3.SEGMENT_S, on["shadow_end"], on["ramp_end"], sig, gen, fx_state=fx, fst=fst, fc=fc, windows=(), chunk=rc.steps(1.0, dt), bo=bo)
        X, Q, fst, fc, fx = o["final"], o["Q_final"], o["filter_final"], o["fc_final"], o["fx_final"]; R = o["mem"]["r"]; Z = np.abs(o["mem"]["zp"])
        rate.append(R.reshape(N, -1, per_r).mean(2)); env.append(Z.reshape(N, -1, per_z).mean(2))
        if k == 0:
            r_first10 = [float(R[:, j:j + per_r].mean()) for j in range(0, R.shape[1], per_r)]
    return np.concatenate(rate, 1), np.concatenate(env, 1), float(np.mean(r_first10)), X


# ------------------------------------------------------------------ worker (copy of r1_q2noisyf.record_noisyf with declared insertions) --------------
class StateFailure(RuntimeError):
    pass


class StartupWitnessFailure(RuntimeError):
    """The startup replay witness failed (or was nonfinite): raised before the archive is written and before retirement."""
    def __init__(self, msg, startup, kept):
        super().__init__(msg); self.startup = startup; self.kept = kept


def record_ic(case_path, out_dir=None, scratch_root=None):
    """r1_q2noisyf.record_noisyf with the pinned replacement initial state (kind final_state) or the equilibrium (kind equilibrium, bypass)
    as the integration's initial state, verified by hash before integration, plus compact startup diagnostics; everything else is the frozen
    record path (generator, scratch, fast spectra, analysis, counterfactuals, slow spectra, component BOLD with closure, archive, retention)."""
    out_dir = out_dir or OUT; scratch_root = scratch_root or SCRATCH
    threads = rs.enforce_threads(); c = json.load(open(case_path)); cid = c["id"]
    os.makedirs(os.path.join(out_dir, "results"), exist_ok=True); os.makedirs(os.path.join(out_dir, "logs"), exist_ok=True)
    res_path = os.path.join(out_dir, "results", cid + ".json"); log_path = os.path.join(out_dir, "logs", cid + ".progress")
    def log(msg):
        with open(log_path, "a") as fh:
            fh.write(time.strftime("%H:%M:%S ") + msg + "\n")
    t_all = time.time(); sc = None; rss_phase = {}
    try:
        S = s3.setup(); N = S["net"]["N"]; W = np.asarray(S["net"]["W"], float); p0 = s3b.pins()
        for nm in ("r1_q2.py", "r1_q2onset.py", "r1_q2fast.py", "r1_delay.py", "r1_q2isominus.py", "r1_q2noisyf.py", "r1_noise_ens.py", "r1_ping_ic.py"):
            p0[f"manuscript/code/ping/{nm}"] = rc.sha(os.path.join(HERE, nm))
        if s3.sha_arr(S["net"]["W"]) != c["W_sha"]:
            raise RuntimeError("worker network matrix differs from the case")
        st_ = qim.setting(S, c); x_eq = st_["x"].reshape(N, 10); p = np.asarray(st_["p"], float); m = st_["m"]; modal = st_["modal"]; G = c["G"]    # the setting check (x0_sha, p_sha, setting) is unchanged
        sig = c["noise"]["sigma_input"]; gen = rc.noise_stream(c["seed"], N)
        arm = c["filter"]["arm"]
        if arm not in fq.ARMS or c["filter"]["kind"] != fq.ARMS[arm]["kind"] or c["filter"]["n_states"] != fq.ARMS[arm]["ns"] or abs(c["filter"]["wc_rad_s"] - fq.WC) > 1e-12:
            raise RuntimeError("filter parameters differ from the case")
        if arm != "native":
            raise RuntimeError("this block keeps the incoming transmission native")
        ist = c["initial_state"]                                                                                                   # INSERTION: pinned replacement initial state
        if ist["kind"] == "equilibrium":
            x_init = x_eq.copy(); src_sha = None
        elif ist["kind"] == "final_state":
            arc = os.path.join(rc.ROOT, ist["source_archive"]); src_sha = rc.sha(arc)
            if src_sha != ist["source_npz_sha256"]:
                raise StateFailure(f"replacement-state source archive hash differs: {ist['source_archive']}")
            with np.load(arc) as z:
                x_init = np.ascontiguousarray(z[ist["array"]], float)
        else:
            raise StateFailure(f"unknown initial-state kind {ist['kind']}")
        if x_init.shape != (N, 10) or s3.sha_arr(x_init) != ist["x_init_sha"] or s3.sha_arr(np.ascontiguousarray(x_eq)) != ist["equilibrium_x0_sha"] or ist["equilibrium_x0_sha"] != c["x0_sha"]:
            raise StateFailure("replacement initial state differs from its pinned hash, or the equilibrium hash differs from the case")
        state_check = dict(kind=ist["kind"], x_init_sha=s3.sha_arr(x_init), source_npz_sha256=src_sha, equals_equilibrium=bool(np.array_equal(x_init, x_eq)), pass_=True)
        bo = fq.baseline_offset(c, m, N)
        os.makedirs(scratch_root, exist_ok=True); sc = qm.NoisyScratch(scratch_root, cid, N, c["dt"], c["T"])
        t0 = time.time(); run = qm.run_record_noisyf(S, c, x_init, p, G, m, modal, sc, sig, gen, log=log, bo=bo); sc.flush(); run_s = time.time() - t0; rss_phase["integration"] = rs.rss_bytes(); log(f"integration done {run_s:.0f} s")
        t0 = time.time()                                                                                                           # INSERTION: compact startup diagnostics
        su_rate, su_env, su_first10, _ = startup_replay(S, c, x_init, p, m, modal, sig, bo); eq_rate, eq_env, eq_first10, _ = startup_replay(S, c, x_eq, p, m, modal, sig, bo)
        arch0 = float(run["diag"]["rate_mean"][0]); wdiff = float(abs(su_first10 - arch0))                                                 # the two means sum the same chunk means in a different order: tolerance 1e-12
        startup = dict(seconds=STARTUP_S, replay_first10_rate_mean=su_first10, archived_onset_rate_mean_first=arch0, witness_abs_diff=wdiff, witness_tolerance=1e-12, witness_finite=bool(np.isfinite(su_first10) and np.isfinite(arch0) and np.isfinite(wdiff)),
                       witness_equal=bool(np.isfinite(wdiff) and wdiff <= 1e-12), equilibrium_replay_first10_rate_mean=eq_first10); startup_s = time.time() - t0; log(f"startup replays done {startup_s:.0f} s, witness within tolerance {startup['witness_equal']} (abs diff {wdiff:.2e})")
        if not startup["witness_equal"]:                                                                                                   # INSERTION: acceptance gate before archive and retirement
            kept = sorted(pth for pth in sc.paths.values() if os.path.exists(pth))
            raise StartupWitnessFailure(f"startup replay witness failed before archive and retirement (abs diff {wdiff!r}, finite {startup['witness_finite']}); scratch preserved: {kept}", startup, kept)
        t0 = time.time(); fsp = fq.fast_spectra(sc, c, G, W, fq.fast_signals(sc, G, W)); cw = fq.c_witness(sc, run, G, W); fast_s = time.time() - t0
        Ym = sc.maps["y"]; ymin = np.full(N, np.inf)
        for i0 in range(0, Ym.shape[1], 400_000):
            ymin = np.minimum(ymin, np.asarray(Ym[:, i0:i0 + 400_000], float).min(1))
        deliv_min = ymin + np.broadcast_to(np.asarray(m, float), (N,))
        ty = ro.times(Ym.shape[1], c["dt"]); deliv_min_win = np.full((len(c["windows"]), N), np.inf)
        for w_, (lo, hi) in enumerate(c["windows"]):
            ix = np.flatnonzero(ro.mask(ty, lo, hi))
            for i0 in range(int(ix[0]), int(ix[-1]) + 1, 400_000):
                deliv_min_win[w_] = np.minimum(deliv_min_win[w_], np.asarray(Ym[:, i0:min(i0 + 400_000, int(ix[-1]) + 1)], float).min(1))
        deliv_min_win += np.broadcast_to(np.asarray(m, float), (N,))[None, :]
        sc.release(["y"]); rss_phase["fast_spectra"] = rs.rss_bytes(); log(f"fast spectra done {fast_s:.0f} s")
        t0 = time.time(); res = qm.analyze_noisyf(S, c, sc, run, p, G, m, sc.maps["x"])
        mu_common = None
        cf = qm.counterfactual_noisyf(S, c, sc, p, G, m, res["coef"].shape[4], sc.maps["x"], mu_common=mu_common)
        sp = qm.slow_spectra_noisyf(S, c, sc, p, G, m, sc.maps["x"]); analysis_s = time.time() - t0; rss_phase["analysis"] = rs.rss_bytes(); log(f"analysis done {analysis_s:.0f} s")
        srcs = sc.sources(); arrays = s3.archive_auto(res, run, srcs); wins_n = len(c["windows"]); nb = arrays["coef"].shape[4]
        t0 = time.time(); Fcomp, clos = qm.component_bold_m(sc, c, p, np.asarray(arrays["bold_mu"], float), np.asarray(arrays["bold_status"]), arrays["coef"]); comp_s = time.time() - t0
        log(f"component BOLD done {comp_s:.0f} s, closure pass {clos['pass']}")
        expected = s3.expected_schema_auto(N, wins_n, nb, int(arrays["crossing_times"].size)); expected["raw_sources"] = {"shape": [len(srcs), 1], "dtype": "float64"}
        qf = np.zeros((N, 4)); Qf = run["Q_final"]; qf[:, :Qf.shape[1]] = Qf; dg = run["diag"]
        extra = dict(fc_final=run["fc_final"], q_final=qf, nnegdeliv=run["nnegdeliv"].astype(float), nnegdeliv_total=run["nnegtot"].astype(float), nneg_onset=run["nneg_onset"].astype(float), c_last=run["c_last"],
                     onset_t=np.array(dg["t_end"]), onset_env_mean=np.array(dg["env_mean"]), onset_rate_mean=np.array(dg["rate_mean"]), onset_a=np.array(dg["a_end"]), onset_neg=np.array(dg["neg"], float),
                     cf_coef=cf["cf_coef"], cf_power=cf["cf_power"], cf_flag=cf["cf_flag"], cf_mu=cf["cf_mu"], cf_status=cf["cf_status"], drive_cf_power=cf["drive_cf_power"],
                     cn_coef=cf["cn_coef"], cn_power=cf["cn_power"], cn_flag=cf["cn_flag"], cn_mu=cf["cn_mu"], cn_status=cf["cn_status"],
                     bandpow=sp["bandpow"], xpow=sp["xpow"], env_bandpow=sp["env_bandpow"], env_coef=sp["env_coef"], env_power=sp["env_power"], env_mean=sp["env_mean"],
                     sender_delivered_min=deliv_min, fast_bandpow=fsp["bandpow"], fast_fullpow=fsp["fullpow"], fast_segvar=fsp["segvar"], fast_nseg=fsp["nseg"].astype(float), y_quant_max=sc.qmax.copy(),
                     c_samples_idx=run["c_samples_idx"].astype(float), c_samples=run["c_samples"], dmin_onset=run["dmin_onset"], sender_delivered_min_window=deliv_min_win,
                     fx_final=run["fx_final"], bold_component_coef=Fcomp,
                     x_init=x_init, x_init_minus_equilibrium=x_init - x_eq, startup_rate_1s=su_rate, startup_env_1s=su_env, startup_rate_1s_equilibrium=eq_rate, startup_env_1s_equilibrium=eq_env)   # INSERTION
        overlap = set(extra).intersection(arrays)
        if overlap:
            raise RuntimeError(f"extra diagnostics overwrite existing archive fields: {sorted(overlap)}")
        for kk, vv in extra.items():
            arrays[kk] = vv; expected[kk] = {"shape": list(vv.shape), "dtype": str(vv.dtype)}
        ident = dict(case=cid, release=c["release"], block=c.get("block", f"fit_{BLOCK}"), x0_sha=c["x0_sha"], chart_sha=c.get("chart_sha"), setting=None, variant=c.get("variant"), W_sha=c.get("W_sha"), initial_state_sha=ist["x_init_sha"])
        neg = dict(total=int(run["nnegtot"].sum()), onset_phase=int(run["nneg_onset"].sum()), retained=int(run["nneg_retained"].sum()), per_window=run["nnegdeliv"].sum(1).tolist())
        meta = dict(case=c, pins=p0, threads=threads, raw_sources=srcs, scratch_provenance=sc.provenance, carrier_reasons=res["carrier_reason_text"], bold_reasons=res["bold_reason"], mu_eff=res["mu_eff"],
                    common_normalization_source=None, negative_delivered_rate_samples=neg, c_witness=cw,
                    sender_delivered_min="(node,): minimum of the delivered sender rate m + y over the retained interval; delivered_min retains the standard (window plus normalization, node) minimum total input p + C",
                    fast_spectra=dict(signals=fsp["signals"], bands_hz=[list(b) for b in fq.FAST_BANDS], nperseg=fsp["nperseg"], noverlap=fsp["noverlap"], f_res_hz=fsp["f_res_hz"],
                                      desc="fast_bandpow (window, signal, band, node) and fast_fullpow (window, signal, node): mean one-sided Welch density integrated over the band or the full range, variance units; fast_segvar: mean variance of the constant-detrended 4-s segments; 0.25-Hz resolution, not an estimator of 0.01-0.1-Hz power (use bandpow)"),
                    spectra=dict(bandpow="(window, signal, band, node): long-window Hann-periodogram power; signals rate r_f, local 270 r_f + p, incoming C_f, drive X at 0.5 ms; bands [0, 0.01), [0.01, 0.1), [0.1, 1), [1, 5) Hz",
                                 xpow="(window, pair, band, node): complex band integrals of conj(Y_a) Y_b; pairs " + str([(q2.SPEC_SIGNALS[a_], q2.SPEC_SIGNALS[b_]) for a_, b_ in q2.SPEC_PAIRS]),
                                 envelope="as in r1_q2onset"),
                    onset_diagnostics="as in r1_q2onset", component_bold_closure=clos,
                    bold_component_coef="(component, window, node, bin): production primary-band coefficients of the native-cadence linear BOLD of the local input (270 r_f + p)/mu - 1, the incoming input C_f/mu and the filtered direct noise xi_f/mu under the archived total normalization mu; they sum to coef[2, w, 0] when closure passes",
                    envelope="env_* fields come from the modal projection of the PING- chart; no valid envelope projection is declared for this branch, so they are not reported",
                    observation="X = 270 r_f + p + C_f + xi_f; C_f the 5-Hz filtered delivered incoming signal, xi_f the 5-Hz filtered direct noise", c_samples="kernel float64 C at the last step of every retained 10-s segment (c_samples_idx: retained sample index)", time_convention=c["onset"]["time_convention"],
                    initial_state=dict(ist, check=state_check, protocol="the frozen runner initializes the rate anti-alias filters at the initial rates, the delivered-input filter at the initial coupling, the transmission state at the initial deviation and the direct-noise filter at zero; the modal projection stays centered on the equilibrium"),
                    startup=dict(startup, desc="startup_rate_1s / startup_env_1s (node, second): 1-s means of the filtered rate r_f and the modal envelope |z| over the record's first seconds, replayed with the same initial state, generator and chunking; *_equilibrium: the same under the equilibrium start (the baseline's start) and the same noise path; x_init and x_init_minus_equilibrium archived"),
                    worker="r1_ping_ic.record_ic: r1_q2noisyf.record_noisyf with the declared insertions; frozen modules unmodified")
        emeta = dict(case=c, pins=p0); st = dict(alloc=0); base, rec = s3.save_record(out_dir, cid, arrays, expected, ident, meta, emeta, srcs, st)
        scratch_bytes = sc.bytes(); rss_phase["export"] = rs.rss_bytes()
        retention = qm.retire_or_keep(clos, base, ident, expected, emeta, sc)
        out = dict(status="ok", id=cid, arm=arm, initial_state_kind=ist["kind"], initial_state_check=state_check, startup=startup, retention=retention, run_s=run_s, startup_s=startup_s, fast_s=fast_s, component_bold_s=comp_s, component_bold_closure=clos,
                   onset_delivered_min=float(run["dmin_onset"].min()), window_delivered_min=deliv_min_win.min(1).tolist(), analysis_s=analysis_s, wall_s=time.time() - t_all, archive_bytes=st["alloc"], scratch_bytes=scratch_bytes, peak_rss_bytes=rs.rss_bytes(),
                   rss_after_phase_bytes=rss_phase, scratch_provenance=sc.provenance, n_steps=run["n_steps"], npz_sha256=rec["npz_sha256"], c_witness=cw,
                   bold_unassessed_nodes=int(np.sum(arrays["bold_status"] == 2)), physical_ok_nodes=int(np.sum(arrays["physical_ok"])), carrier_assessed=int(np.sum(arrays["carrier_status"] == 0)),
                   negative_delivered_rate_samples=neg, delivered_min=dict(min=float(deliv_min.min()), median=float(np.median(deliv_min)), n_negative_nodes=int(np.sum(deliv_min < 0))),
                   common_normalization=False, threads=threads)
    except StartupWitnessFailure as e:
        out = dict(status="failed", id=cid, error=repr(e), reason="startup replay witness failed; raised before archive and retirement", startup=e.startup, retention=dict(retired=False, reason="not reached: startup witness failure raised before archive and retirement"),
                   traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(), scratch_kept=e.kept, before_integration=False)
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(),
                   scratch_kept=[pth for pth in getattr(sc, "paths", {}).values() if os.path.exists(pth)] if sc is not None else [], before_integration=sc is None)
    with open(res_path, "w") as fh:
        json.dump(out, fh, indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    print(json.dumps({k: v for k, v in out.items() if k != "traceback"}, default=str))
    return out


# ------------------------------------------------------------------ provenance, acceptance -----------------------------------------------------------
def _pins():
    p = s3b.pins()
    for nm in KERNELS + ("r1_noise_ens.py", "r1_ping_ic.py", "r1_ping_ic_report.py"):
        p[f"manuscript/code/ping/{nm}"] = rc.sha(os.path.join(HERE, nm))
    for sd in PATH_SEEDS + STATE_SEEDS:
        cid = f"s3b_q2enative_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms"
        for sub, ext in (("cases", ".json"), ("records", ".npz"), ("results", ".json")):
            pth = os.path.join(BASE_DIR, sub, cid + ext); p[os.path.relpath(pth, rc.ROOT)] = rc.sha(pth)
    for pth in (os.path.join(BASE_DIR, "ledger.json"), os.path.join(rc.ROOT, SPEC_NOTE), os.path.join(rc.ROOT, BASE_ACCEPT)):
        p[os.path.relpath(pth, rc.ROOT)] = rc.sha(pth)
    return p


def pin_problems(expected, current=None):
    current = _pins() if current is None else current
    return [f"pin changed: {k}" for k in expected if current.get(k) != expected[k]] + [f"unpinned source: {k}" for k in current if k not in expected]


def launch_problems(man, cases, queue_path, pins_now=None):
    bad = pin_problems(man["pins"], pins_now)
    if man["driver_sha256"] != rc.sha(os.path.abspath(__file__)):
        bad.append("driver differs from the manifest")
    if man["queue_sha256"] != rc.sha(queue_path):
        bad.append("queue file differs from the manifest")
    if cases != json.loads(json.dumps(all_cases(), default=str)):
        bad.append("queue differs from the rebuilt cases")
    for nm in ("checks", "fixture"):
        pth = os.path.join(OUT, nm + ".json")
        if not os.path.exists(pth):
            bad.append(f"{nm}.json missing"); continue
        d = json.load(open(pth))
        if not d.get("pass_all"):
            bad.append(f"{nm} did not pass")
        if d.get("pins") != man["pins"]:
            bad.append(f"{nm} ran on sources that differ from the manifest pins")
    return bad


def verify_record(c, res, out_dir, code, breach):
    """Acceptance of one record: worker status and ceilings, hashes equal across worker result and sidecar, archive identity (including the
    initial-state hash) and the complete archived case equal the submitted case, native transmission, the archived x_init array hashes to
    the pinned value, the worker's state check, startup witness, closure and retention."""
    arc = os.path.join(out_dir, "records", c["id"] + ".npz"); pr = []
    if res.get("status") != "ok":
        pr.append(f"worker status {res.get('status')}: {res.get('error')}")
    if breach or code != 0:
        pr.append(f"breach {breach} / exit {code}")
    if res.get("id") != c["id"]:
        pr.append("result id differs from the submitted case")
    if not os.path.exists(arc):
        pr.append("archive missing")
    if pr:
        return False, os.path.relpath(arc, rc.ROOT), pr
    side = json.load(open(arc[:-4] + ".json")); h = rc.sha(arc)
    if not (h == res.get("npz_sha256") == side.get("npz_sha256")):
        pr.append("archive hash differs between file, worker result and sidecar")
    ist = c["initial_state"]
    exp = dict(case=c["id"], release=c["release"], block=f"fit_{BLOCK}", x0_sha=c["x0_sha"], chart_sha=None, setting=None, variant=c["variant"], W_sha=c["W_sha"], initial_state_sha=ist["x_init_sha"])
    ident = side.get("identity", {}); pr += [f"identity {k}: archived {ident.get(k)!r}, submitted {v!r}" for k, v in exp.items() if ident.get(k) != v]
    mc = side.get("meta", {}).get("case"); sub = json.loads(json.dumps(c, default=str))
    if mc != sub:
        pr.append("archived case differs from the submitted case in " + str(sorted(k for k in set(mc or {}) | set(sub) if (mc or {}).get(k) != sub.get(k))))
    if not (mc and mc.get("seed") == c["seed"] == mc.get("noise", {}).get("seed") and mc.get("filter", {}).get("arm") == "native" and mc.get("variant") == c["variant"] and mc.get("initial_state") == sub["initial_state"]):
        pr.append("PING model, seed, transmission arm or initial state differs")
    if ist["kind"] not in ("final_state",) and out_dir == OUT:
        pr.append(f"initial-state kind {ist['kind']} is not a production arm")
    with np.load(arc) as z:
        if "x_init" not in z.files or s3.sha_arr(np.ascontiguousarray(z["x_init"])) != ist["x_init_sha"]:
            pr.append("archived x_init does not hash to the pinned initial state")
    if not (res.get("initial_state_check") or {}).get("pass_"):
        pr.append("worker initial-state check not passed")
    if not (res.get("startup") or {}).get("witness_equal"):
        pr.append("startup replay witness failed")
    if not res.get("component_bold_closure", {}).get("pass"):
        pr.append("component BOLD closure failed")
    if not res.get("retention", {}).get("retired"):
        pr.append("scratch not retired")
    return not pr, os.path.relpath(arc, rc.ROOT), pr


def requirements():
    r = accepted(PATH_SEEDS[0])["result"]
    ping = dict(scratch_gb=r["scratch_bytes"] / 1e9, transient_gb=r["scratch_bytes"] / 1e9, archive_gb=r["archive_bytes"] / 1e9, rss_gb=r["peak_rss_bytes"] / 1e9, native_wall_s=r["wall_s"], est_s=EST_S, rss_ceiling_gb=RSS_CEILING_GB,
                startup_replays_s="two replays of the first 60 s, about 12 s")
    ping["free_gb_required"] = max(MIN_FREE_GB, ping["transient_gb"] + MARGIN_GB)
    return dict(ping=ping, block_est_s=4 * EST_S, block_ceiling_s=HOURS_CEILING * 3600.0, rss_ceiling_gb=RSS_CEILING_GB, note="the record path is the frozen native one plus two 60-s replays; not a measured guarantee")


def identifiers_unused():
    cases = all_cases(); toks = [c["id"] for c in cases] + [f"{PREFIX}state{s}" for s in STATE_SEEDS] + [f"fit_{BLOCK}", f"{PREFIX}none"]; hits = []
    for csvp in glob.glob(os.path.join(rc.NOTES, "2026-10-19_klaus_registry", "*.csv")):
        for row in csv.DictReader(open(csvp)):
            hits += [f"{os.path.basename(csvp)}: {k}={v}" for k, v in row.items() if v and any(t in v for t in toks)]
    own = tuple(os.path.abspath(p) for p in (OUT, FIX_DIR, FIX_SCRATCH, SCRATCH))
    for root in (rc.NOTES, rc.SCRATCH):
        for dp, dn, fn in os.walk(root):
            if os.path.abspath(dp).startswith(own):
                continue
            hits += [os.path.relpath(os.path.join(dp, f), rc.ROOT) for f in fn if any(t in f for t in toks)]
    return dict(tokens=toks, hits=hits, excluded_own=[os.path.relpath(p, rc.ROOT) for p in own], pass_=not hits)


# ------------------------------------------------------------------ checks -------------------------------------------------------------------------------
def kernel_witnesses(S, cases, T=2.0):
    """Short runs at the production setting: the equilibrium start through this driver's path equals the frozen generator path bitwise (the
    initial state is the only argument that changes); each replacement state changes the trajectory; the latent first draws are identical
    across starts (same generator); the startup replay of the first 10 s equals the segment path's first 10 s bitwise."""
    c = cases[0]; N = S["net"]["N"]; st_ = qim.setting(S, c); x_eq = st_["x"].reshape(N, 10); p = np.asarray(st_["p"], float); m = st_["m"]; modal = st_["modal"]; G = c["G"]; sig = c["noise"]["sigma_input"]; dt = c["dt"]
    csr = S["net"]["csr"]; on = c["onset"]; bo = fq.baseline_offset(c, m, N)
    def run(x0, gen):
        return qm.run_native_noisyf(np.array(x0, float), fq.q_init_fast(np.array(x0, float), m, "native"), p, G, m, dt, T, csr, "native", modal, 0.0, on["shadow_end"], on["ramp_end"], sig, gen, windows=(), chunk=rc.steps(1.0, dt), bo=bo)
    A = run(x_eq, rc.noise_stream(c["seed"], N)); B = run(x_eq.copy(), rc.noise_stream(c["seed"], N)); out = dict(equilibrium_start_bitwise_repeatable=bool(np.array_equal(A["final"], B["final"]) and np.array_equal(A["mem"]["r"], B["mem"]["r"])))
    states = {}
    for cc in cases:
        if cc["initial_state"]["kind"] != "final_state":
            continue
        ss = cc["initial_state"]["source_seed"]
        with np.load(os.path.join(rc.ROOT, cc["initial_state"]["source_archive"])) as z:
            x = np.ascontiguousarray(z["final"], float)
        if ss in states:
            continue
        F = run(x, rc.noise_stream(c["seed"], N)); g1 = rc.noise_stream(c["seed"], N).standard_normal((4000, N)); g2 = rc.noise_stream(c["seed"], N).standard_normal((4000, N))
        states[str(ss)] = dict(hash_equals_case=bool(s3.sha_arr(x) == cc["initial_state"]["x_init_sha"]), differs_from_equilibrium_start=bool(not np.array_equal(F["final"], A["final"])), rate_initial_median=float(np.median([nk._sender(1, x[i]) for i in range(N)])),
                               latent_first_draws_identical=bool(np.array_equal(g1, g2)))
    out["states"] = states
    # startup replay path equals the record path for the first 10 s (segment call vs replay call on the same state and generator)
    seg = qm.run_native_noisyf(x_eq.copy(), fq.q_init_fast(x_eq.copy(), m, "native"), p, G, m, dt, s3.SEGMENT_S, csr, "native", modal, 0.0, on["shadow_end"], on["ramp_end"], sig, rc.noise_stream(c["seed"], N), windows=(), chunk=rc.steps(1.0, dt), bo=bo)
    su_rate, su_env, first10, Xr = startup_replay(S, c, x_eq, p, m, modal, sig, bo, T=float(s3.SEGMENT_S))
    out["startup_replay_equals_segment_path_bitwise"] = bool(np.array_equal(Xr, seg["final"]) and abs(first10 - float(np.mean([float(seg["mem"]["r"][:, j:j + rc.steps(1.0, rc.STORE_R)].mean()) for j in range(0, seg["mem"]["r"].shape[1], rc.steps(1.0, rc.STORE_R))]))) == 0.0)
    out["pass_"] = bool(out["equilibrium_start_bitwise_repeatable"] and out["startup_replay_equals_segment_path_bitwise"] and len(states) == len(STATE_SEEDS) and all(v["hash_equals_case"] and v["differs_from_equilibrium_start"] and v["latent_first_draws_identical"] for v in states.values()))
    return out


def state_refusal_witness(S, cases):
    """The worker refuses a case whose pinned state hash does not match the array, and a case whose source archive hash is wrong, before
    integration (no scratch created); on a temporary case copy."""
    import tempfile
    out = {}; tmp = tempfile.mkdtemp(prefix="pingic_state_witness_")
    try:
        for name, mut in (("wrong_state_hash", lambda ist: ist.update(x_init_sha="0" * 64)), ("wrong_source_archive_hash", lambda ist: ist.update(source_npz_sha256="0" * 64))):
            c = copy.deepcopy(cases[0]); c["release"] = "state-witness"; mut(c["initial_state"]); cp = os.path.join(tmp, name + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str)
            res = record_ic(cp, out_dir=os.path.join(tmp, name), scratch_root=os.path.join(tmp, name, "scratch"))
            out[name] = dict(status=res.get("status"), error=str(res.get("error"))[:200], before_integration=res.get("before_integration"), scratch_kept=res.get("scratch_kept"),
                             pass_=bool(res.get("status") == "failed" and "StateFailure" in str(res.get("error")) and res.get("before_integration") is True and not res.get("scratch_kept")))
    finally:
        import shutil; shutil.rmtree(tmp, ignore_errors=True)
    out["pass_"] = bool(all(v["pass_"] for v in out.values() if isinstance(v, dict)))
    return out


def checks_main():
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, spec_note=SPEC_NOTE, checks={})
    out["checks"]["identifiers_unused"] = identifiers_unused()
    cur = _pins(); rows = {}
    for sd in PATH_SEEDS + STATE_SEEDS:
        b = accepted(sd); pins = b["sidecar"]["meta"]["pins"]; diff = sorted(k for k in pins if k in cur and cur[k] != pins[k]); rows[str(sd)] = dict(compared=len([k for k in pins if k in cur]), differ=diff, archive=b["archive"], npz_sha256=b["npz_sha256"], ledger_release=b["ledger_row"]["release"], role=("path" if sd in PATH_SEEDS else "state source"))
    out["checks"]["frozen_kernels_and_baselines"] = dict(rows, acceptance_note=BASE_ACCEPT, pass_=all(not r["differ"] for r in rows.values()))
    cases, S = ic_cases(); same = []
    for c in cases:
        b = accepted(c["seed"])["case"]; diff = sorted(k for k in (set(c) | set(b)) - VARY if json.dumps(c.get(k), sort_keys=True, default=str) != json.dumps(b.get(k), sort_keys=True, default=str))
        same.append(dict(id=c["id"], differs_outside_declared_keys=diff, noise_equal=c["noise"] == b["noise"], transmission_native=c["filter"]["arm"] == "native", x0_sha_is_equilibrium=c["x0_sha"] == b["x0_sha"] == c["initial_state"]["equilibrium_x0_sha"], state=c["initial_state"]["source_seed"]))
    out["checks"]["cases_frozen"] = dict(rows=same, declared_keys=sorted(VARY), pass_=bool(len(cases) == 4 and all(not r["differs_outside_declared_keys"] and r["noise_equal"] and r["transmission_native"] and r["x0_sha_is_equilibrium"] for r in same)))
    st = {}
    for c in cases:
        ist = c["initial_state"]; st.setdefault(str(ist["source_seed"]), dict(x_init_sha=ist["x_init_sha"], source=ist["source_archive"], source_sha=ist["source_npz_sha256"], rates=ist["rates"], physical_ok_nodes=ist["source_physical_ok_nodes"], abs_dev=ist["abs_dev_from_equilibrium"]))
    st["distinct_states"] = bool(len({v["x_init_sha"] for k, v in st.items() if k != "distinct_states"}) == len(STATE_SEEDS)); st["physical"] = all(v["physical_ok_nodes"] == 82 and v["rates"]["min"] > 0 for k, v in st.items() if k not in ("distinct_states",))
    st["pass_"] = bool(st["distinct_states"] and st["physical"]); out["checks"]["initial_states"] = st
    out["checks"]["kernel_witnesses"] = kernel_witnesses(S, cases)
    out["checks"]["state_refusals"] = state_refusal_witness(S, cases)
    out["requirements"] = requirements(); out["free_gb_now"] = s3b.free_gb(); out["pins"] = cur; out["driver_sha256"] = rc.sha(os.path.abspath(__file__))
    out["pass_all"] = bool(all(v.get("pass_", v.get("pass", False)) for v in out["checks"].values()))
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(os.path.join(OUT, "checks.json"), "w"), indent=1, default=float)
    print(json.dumps({k: v.get("pass_", v.get("pass")) for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"]); print("requirements", json.dumps(out["requirements"], indent=1, default=float)); print("free_gb_now", round(out["free_gb_now"], 1))
    return out


def plan_main():
    cases = all_cases(); os.makedirs(OUT, exist_ok=True); qp = os.path.join(OUT, "queue.json")
    if os.path.exists(qp) and json.load(open(qp))["queue"] != json.loads(json.dumps(cases, default=str)):
        raise RuntimeError("existing queue differs from the rebuilt cases")
    json.dump(dict(queue=cases), open(qp, "w"), indent=1, default=str)
    man = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, spec_note=SPEC_NOTE, driver="manuscript/code/ping/r1_ping_ic.py", driver_sha256=rc.sha(os.path.abspath(__file__)), pins=_pins(),
               queue_sha256=rc.sha(qp), ids=[c["id"] for c in cases], declared=[dict(id=c["id"], model="ping", seed=c["seed"], state_seed=c["initial_state"]["source_seed"], x_init_sha=c["initial_state"]["x_init_sha"]) for c in cases], block=f"fit_{BLOCK}",
               baselines={str(sd): {k: v for k, v in accepted(sd).items() if k in ("case_path", "case_sha256", "archive", "npz_sha256")} | dict(release=BASE_RELEASE, acceptance=BASE_ACCEPT, role="equilibrium-start baseline (path seed)") for sd in PATH_SEEDS},
               state_sources={str(sd): {k: v for k, v in accepted(sd).items() if k in ("case_path", "case_sha256", "archive", "npz_sha256")} | dict(release=BASE_RELEASE, role="final-state source") for sd in STATE_SEEDS}, requirements=requirements(),
               runtime_adaptations="none to frozen modules: record_ic is a copy of r1_q2noisyf.record_noisyf with declared insertions (pinned replacement initial state verified by hash before integration, startup replays, extra fields and metadata); diff in the block README",
               gates=dict(provenance="current pins, driver and queue equal this manifest, checks and fixture ran on these pins (checked at launch and before each submission)", checks="checks.json pass_all", fixture="fixture.json pass_all",
                          acceptance="archive identity (incl. initial_state_sha) and complete archived case equal the submitted case; archived x_init hashes to the pin; worker state check; startup witness; closure; retention; hashes agree across worker result, ledger and sidecar",
                          free_disk=f"above max({MIN_FREE_GB} GB, measured transient + {MARGIN_GB} GB) before each record", rss=f"one worker; monitor ceiling {RSS_CEILING_GB} GB (r1_noise_ens.monitored, model ping)",
                          block=f"{HOURS_CEILING} h from launch; a record is not started when its estimate exceeds the remaining time", duplicate="a release already opened in the ledger is refused", failure="stops submissions, scratch preserved", concurrency="not concurrent with the spectrum block"))
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), indent=1, default=float)
    for c in cases:
        print(c["id"], "path", c["seed"], "state", c["initial_state"]["source_seed"])
    print("manifest", os.path.relpath(os.path.join(OUT, "manifest.json"), rc.ROOT), "pins", len(man["pins"])); return man


def _run_record(cp, out_dir, deadline, logf):
    fixture = out_dir != OUT
    if ne.RSS_CEILING_GB["ping"] != RSS_CEILING_GB:
        raise RuntimeError("monitor ceiling differs from the block constant")
    return ne.monitored([sys.executable, os.path.abspath(__file__), "record_fixture" if fixture else "record", cp] + ([out_dir] if fixture else []), deadline, logf, "ping")


def fixture_main():
    """Compressed records outside the project (FIX_SCHED) for path seed 4201: the bypass (equilibrium start) and the seed-4203 final state,
    through the production worker and acceptance. Witnesses: the bypass equals the frozen fixture record of the ensemble block bitwise in
    every array except the raw-source list and the new fields; the replacement-state record differs; both pass; the scratch root is empty."""
    os.makedirs(os.path.join(FIX_DIR, "cases"), exist_ok=True); rows = []; recs = {}; pins = _pins()
    cases, _ = ic_cases(FIX_SCHED, path_seeds=(PATH_SEEDS[0],), state_seeds=(STATE_SEEDS[0],), with_bypass=True)
    for c in cases:
        c["release"] = "fixture"; cp = os.path.join(FIX_DIR, "cases", c["id"] + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str); t0 = time.time(); free0 = s3b.free_gb()
        logf = open(os.path.join(FIX_DIR, c["id"] + ".out"), "w"); code, rss, breach, ceil = _run_record(cp, FIX_DIR, time.time() + 3600.0, logf); logf.close()
        rp = os.path.join(FIX_DIR, "results", c["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"exit {code}")
        ok, arc, pr = verify_record(c, res, FIX_DIR, code, breach); left = ne.scratch_left(c["id"], FIX_SCRATCH); ok = ok and not left; recs[c["initial_state"]["kind"]] = (os.path.join(rc.ROOT, arc) if ok else None)
        rows.append(dict(id=c["id"], kind=c["initial_state"]["kind"], seed=c["seed"], ok=ok, problems=pr, exit_code=code, breach=breach, rss_monitor_max_gb=rss, rss_ceiling_gb=ceil, monitor_wall_s=time.time() - t0, free_drop_gb=free0 - s3b.free_gb(),
                         scratch_root=FIX_SCRATCH, scratch_left=left, **{k: res.get(k) for k in ("status", "error", "wall_s", "run_s", "startup_s", "peak_rss_bytes", "rss_after_phase_bytes", "component_bold_closure", "retention", "initial_state_check", "startup", "scratch_bytes")}))
        if not ok:
            rows[-1]["traceback"] = (res.get("traceback") or "")[-3000:]; break
    wit = {}
    frozen = os.path.join(ne.FIX_DIR, "records", f"s3b_q2enative_a1_b0.5_ell0.6_c100_seed{PATH_SEEDS[0]}_dt0.25ms.npz")
    if recs.get("equilibrium") and os.path.exists(frozen):
        A, B_ = np.load(recs["equilibrium"]), np.load(frozen); jb = json.load(open(frozen[:-4] + ".json")); skip = {"raw_sources"}; new = {"x_init", "x_init_minus_equilibrium", "startup_rate_1s", "startup_env_1s", "startup_rate_1s_equilibrium", "startup_env_1s_equilibrium"}
        diff = sorted(k for k in B_.files if k not in skip and (k not in A.files or not np.array_equal(A[k], B_[k]))); missing = sorted(k for k in A.files if k not in B_.files and k not in new)
        wit["bypass_vs_frozen_fixture"] = dict(frozen_archive=os.path.relpath(frozen, rc.ROOT), frozen_sha256=jb["npz_sha256"], arrays_compared=len([k for k in B_.files if k not in skip]), arrays_differ=diff, arrays_only_in_bypass_not_new=missing, new_arrays=sorted(new), pass_=bool(not diff and not missing))
    if recs.get("equilibrium") and recs.get("final_state"):
        A, F = np.load(recs["equilibrium"]), np.load(recs["final_state"]); ja, jf = json.load(open(recs["equilibrium"][:-4] + ".json")), json.load(open(recs["final_state"][:-4] + ".json"))
        wit["state_vs_bypass"] = dict(coef_differs=bool(not np.array_equal(A["coef"], F["coef"])), final_differs=bool(not np.array_equal(A["final"], F["final"])), x_init_equals_source_final=bool(jf["meta"]["initial_state"]["x_init_sha"] == jf["identity"]["initial_state_sha"]),
                                      bypass_x_init_equals_equilibrium=bool(np.array_equal(A["x_init"], A["x_init_minus_equilibrium"] * 0 + A["x_init"]) and np.all(A["x_init_minus_equilibrium"] == 0)), startup_equilibrium_replay_equal_across_records=bool(np.array_equal(A["startup_rate_1s_equilibrium"], F["startup_rate_1s_equilibrium"])),
                                      bypass_startup_equals_its_equilibrium_replay=bool(np.array_equal(A["startup_rate_1s"], A["startup_rate_1s_equilibrium"])), state_startup_differs=bool(not np.array_equal(F["startup_rate_1s"], F["startup_rate_1s_equilibrium"])),
                                      closure={k: j["meta"]["component_bold_closure"]["pass"] for k, j in (("equilibrium", ja), ("final_state", jf))}, startup_witness={k: j["meta"]["startup"]["witness_equal"] for k, j in (("equilibrium", ja), ("final_state", jf))},
                                      startup_first_second_rate_median=dict(state=float(np.median(F["startup_rate_1s"][:, 0])), equilibrium=float(np.median(F["startup_rate_1s_equilibrium"][:, 0]))), startup_last_second_abs_diff_median=float(np.median(np.abs(F["startup_rate_1s"][:, -1] - F["startup_rate_1s_equilibrium"][:, -1]))))
        w = wit["state_vs_bypass"]; w["pass_"] = bool(w["coef_differs"] and w["final_differs"] and w["x_init_equals_source_final"] and w["bypass_x_init_equals_equilibrium"] and w["startup_equilibrium_replay_equal_across_records"] and w["bypass_startup_equals_its_equilibrium_replay"] and w["state_startup_differs"] and all(w["closure"].values()) and all(w["startup_witness"].values()))
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, schedule=FIX_SCHED, fixture_dir=os.path.relpath(FIX_DIR, rc.ROOT), scratch_root=os.path.relpath(FIX_SCRATCH, rc.ROOT), note="compressed implementation fixture outside the project, not a result",
               pins=pins, driver_sha256=rc.sha(os.path.abspath(__file__)), rows=rows, witnesses=wit, pass_all=bool(all(r["ok"] for r in rows) and len(rows) == 2 and all(w.get("pass_") for w in wit.values()) and len(wit) == 2))
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(os.path.join(OUT, "fixture.json"), "w"), indent=1, default=float)
    for r in rows:
        print(r["kind"], r["ok"], r["problems"], "rss", round(r["rss_monitor_max_gb"] or 0, 2), "wall", round(r.get("wall_s") or 0), "startup_s", round(r.get("startup_s") or 0), "closure", (r.get("component_bold_closure") or {}).get("pass"), "scratch left", r["scratch_left"])
    print("witnesses", json.dumps(wit, indent=1, default=str)); print("pass_all", out["pass_all"]); return out


def forced_failure_witnesses():
    """Stubbed-worker witnesses on a compressed replacement-state case (FIX_SCHED, path 4201, state 4203): the startup replay is forced to
    disagree with the archived onset diagnostic, and separately to return a nonfinite mean; the worker must fail before the archive and
    before retirement, must not call qm.retire_or_keep, and must leave every scratch file in place. In-process stubs on this driver's own
    startup_replay and a counting wrapper on qm.retire_or_keep, restored afterwards; frozen modules untouched. Witness scratch kept."""
    global startup_replay
    cases, _ = ic_cases(FIX_SCHED, path_seeds=(PATH_SEEDS[0],), state_seeds=(STATE_SEEDS[0],)); c = cases[0]; c["release"] = "forced-failure-witness"; out = {}
    orig_sr, orig_rk = startup_replay, qm.retire_or_keep
    for kind, bad in (("startup_mismatch", 1.0), ("startup_nonfinite", float("nan"))):
        wdir = os.path.join(rc.SCRATCH, f"witness_pingic_{kind}"); wsc = os.path.join(rc.SCRATCH, f"fit_pingic_witness_{kind}")
        if os.path.exists(wdir) or os.path.exists(wsc):
            out[kind] = dict(pass_=False, problem=f"witness directories exist: {wdir}, {wsc}"); continue
        os.makedirs(os.path.join(wdir, "cases")); cp = os.path.join(wdir, "cases", c["id"] + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str); calls = []
        def rk(*a, **k):
            calls.append(1); return orig_rk(*a, **k)
        def sr_forced(S, c_, x_init, p, m, modal, sig, bo, T=float(STARTUP_S), _bad=bad):
            r, e, first10, X = orig_sr(S, c_, x_init, p, m, modal, sig, bo, T); return r, e, (first10 + _bad if np.isfinite(_bad) else _bad), X
        qm.retire_or_keep = rk; startup_replay = sr_forced
        try:
            res = record_ic(cp, out_dir=wdir, scratch_root=wsc)
        finally:
            startup_replay, qm.retire_or_keep = orig_sr, orig_rk
        kept = sorted(glob.glob(os.path.join(wsc, c["id"] + "_*"))); arc = os.path.join(wdir, "records", c["id"] + ".npz"); ok, _, pr = verify_record(c, res, wdir, 1, None)
        out[kind] = dict(status=res.get("status"), error=str(res.get("error"))[:300], retire_calls=len(calls), archive_written=os.path.exists(arc), scratch_files_kept=len(kept), scratch_bytes_kept=sum(os.path.getsize(p) for p in kept),
                         scratch_kept_recorded=len(res.get("scratch_kept") or []), retention=res.get("retention"), startup=res.get("startup"), verifier_refuses=not ok, verifier_problems=pr, witness_dirs=[os.path.relpath(wdir, rc.ROOT), os.path.relpath(wsc, rc.ROOT)],
                         pass_=bool(res.get("status") == "failed" and len(calls) == 0 and not os.path.exists(arc) and len(kept) >= 6 and res.get("scratch_kept") and not ok and (res.get("startup") or {}).get("witness_equal") is False))
    out["pass_"] = bool(all(v.get("pass_") for v in out.values() if isinstance(v, dict)))
    return out


def witness_main():
    """Refusal witnesses on saved data: launch gates, record identity (wrong release, id, seed, equilibrium hash, windows, initial-state hash,
    state source, state kind on the saved fixture records), failed startup witness or state check, duplicate launch, scratch sentinel, monitor,
    and the forced-failure witnesses (integration; run only when no production worker is active)."""
    man = json.load(open(os.path.join(OUT, "manifest.json"))); qp = os.path.join(OUT, "queue.json"); cases = json.load(open(qp))["queue"]; out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    pins_now = _pins(); clean = launch_problems(man, cases, qp, pins_now); out["launch_state"] = dict(problems=clean, pass_=not clean)
    tam = copy.deepcopy(man); tam["pins"]["manuscript/code/ping/r1_q2noisyf.py"] = "0" * 64; bad = launch_problems(tam, cases, qp, pins_now); out["changed_source_pin"] = dict(problems=bad, pass_=any(p.startswith("pin changed") for p in bad))
    tam = copy.deepcopy(man); tam["driver_sha256"] = "0" * 64; bad = launch_problems(tam, cases, qp, pins_now); out["changed_driver"] = dict(problems=bad, pass_="driver differs from the manifest" in bad)
    alt = copy.deepcopy(cases); alt[0]["initial_state"]["x_init_sha"] = "0" * 64; bad = launch_problems(man, alt, qp, pins_now); out["changed_queue_case"] = dict(problems=bad, pass_="queue differs from the rebuilt cases" in bad)
    cid = f"s3b_{PREFIX}state{STATE_SEEDS[0]}_a1_b0.5_ell0.6_c100_seed{PATH_SEEDS[0]}_dt0.25ms"; c = json.load(open(os.path.join(FIX_DIR, "cases", cid + ".json"))); res = json.load(open(os.path.join(FIX_DIR, "results", cid + ".json")))
    ok0, _, pr0 = verify_record(c, res, FIX_DIR, 0, None)
    variants = {"wrong_release": dict(c, release="incorrect-release-witness"), "wrong_case_id": dict(c, id=cid.replace(str(PATH_SEEDS[0]), "9999")), "wrong_seed": dict(c, seed=9999, noise=dict(c["noise"], seed=9999)),
                "wrong_equilibrium_hash": dict(c, x0_sha="0" * 64), "wrong_block_settings": dict(c, windows=[[0.0, 1.0], [1.0, 2.0]]), "wrong_state_hash": dict(c, initial_state=dict(c["initial_state"], x_init_sha="0" * 64)),
                "wrong_state_source": dict(c, initial_state=dict(c["initial_state"], source_seed=STATE_SEEDS[1])), "wrong_state_kind": dict(c, initial_state=dict(c["initial_state"], kind="equilibrium"))}
    rows = {k: verify_record(v, res, FIX_DIR, 0, None) for k, v in variants.items()}
    rw = verify_record(c, dict(res, startup=dict(res["startup"], witness_equal=False)), FIX_DIR, 0, None); rs_ = verify_record(c, dict(res, initial_state_check=dict(res["initial_state_check"], pass_=False)), FIX_DIR, 0, None); rr = verify_record(c, dict(res, retention=dict(retired=False)), FIX_DIR, 0, None)
    out["record_identity"] = dict(saved_record_accepted=ok0, problems=pr0, refusals={k: dict(refused=not r[0], problems=r[2]) for k, r in rows.items()}, failed_startup_witness_refused=not rw[0], failed_state_check_refused=not rs_[0], retention_false_refused=not rr[0],
                                  pass_=bool(ok0 and all(not r[0] for r in rows.values()) and not rw[0] and not rs_[0] and not rr[0]))
    led = [dict(kind="block_open", release="witness-release")]; out["duplicate_launch"] = dict(same_release_refused=ne.duplicate_launch(led, "witness-release"), other_release_allowed=not ne.duplicate_launch(led, "other-release"))
    out["duplicate_launch"]["pass_"] = bool(out["duplicate_launch"]["same_release_refused"] and out["duplicate_launch"]["other_release_allowed"])
    os.makedirs(FIX_SCRATCH, exist_ok=True); sent = os.path.join(FIX_SCRATCH, cid + "_sentinel.dat"); before = ne.scratch_left(cid, FIX_SCRATCH)
    open(sent, "wb").write(b"sentinel"); during = ne.scratch_left(cid, FIX_SCRATCH); os.remove(sent); after = ne.scratch_left(cid, FIX_SCRATCH)
    out["scratch_sentinel"] = dict(root=os.path.relpath(FIX_SCRATCH, rc.ROOT), before=before, detected=[os.path.relpath(p, rc.ROOT) for p in during], after=after, pass_=bool(not before and during == [sent] and not after))
    prev = sl.RSS_CEILING_GB; logf = open(os.devnull, "w")
    try:
        ne.RSS_CEILING_GB["probe"] = 0.05
        code, rss, breach, ceil = ne.monitored([sys.executable, "-c", "import time; x = bytearray(400_000_000); time.sleep(20)"], time.time() + 60, logf, "probe"); lim = dict(breach=breach, rss_gb=rss, ceiling_gb=ceil, code=code, pass_=bool(breach and "above the ceiling" in breach and code != 0))
        ne.RSS_CEILING_GB["probe"] = 40.0
        code, rss, breach, ceil = ne.monitored([sys.executable, "-c", "import time; time.sleep(20)"], time.time() + 2, logf, "probe"); dl = dict(breach=breach, code=code, pass_=bool(breach and "deadline" in breach and code != 0))
    finally:
        ne.RSS_CEILING_GB.pop("probe", None); sl.RSS_CEILING_GB = prev; logf.close()
    out["monitor"] = dict(limit_stop=lim, deadline_stop=dl, ceiling_restored=bool(sl.RSS_CEILING_GB == prev), production_ceiling_gb=ne.RSS_CEILING_GB["ping"], pass_=bool(lim["pass_"] and dl["pass_"] and sl.RSS_CEILING_GB == prev and ne.RSS_CEILING_GB["ping"] == RSS_CEILING_GB))
    out["forced_failures"] = forced_failure_witnesses()
    out["pass_all"] = bool(all(v.get("pass_") for v in out.values() if isinstance(v, dict) and "pass_" in v))
    json.dump(out, open(os.path.join(OUT, "witnesses.json"), "w"), indent=1, default=str)
    print(json.dumps({k: (v.get("pass_") if isinstance(v, dict) and "pass_" in v else v) for k, v in out.items() if k != "created"}, indent=1, default=str)); print("pass_all", out["pass_all"]); return out


def run_main(release):
    man = json.load(open(os.path.join(OUT, "manifest.json"))); qp = os.path.join(OUT, "queue.json"); cases = json.load(open(qp))["queue"]
    bad = launch_problems(man, cases, qp)
    if bad:
        raise RuntimeError("launch refused: " + "; ".join(bad))
    lp = os.path.join(OUT, "ledger.json")
    if os.path.exists(lp) and ne.duplicate_launch(json.load(open(lp))["rows"], release):
        raise RuntimeError("duplicate launch refused")
    req = man["requirements"]; ledger = rs.Ledger(lp); t0 = time.time(); deadline = t0 + HOURS_CEILING * 3600.0
    for d in ("cases", "logs"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=release, spec=SPEC, t0=t0, t_end=deadline, workers=1, rss_ceiling_gb=RSS_CEILING_GB, manifest_sha=rc.sha(os.path.join(OUT, "manifest.json")), pins=man["pins"],
               queue_sha=rc.sha(qp), checks_sha=rc.sha(os.path.join(OUT, "checks.json")), fixture_sha=rc.sha(os.path.join(OUT, "fixture.json")), witnesses_sha=(rc.sha(os.path.join(OUT, "witnesses.json")) if os.path.exists(os.path.join(OUT, "witnesses.json")) else None),
               git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), free_gb=s3b.free_gb(), requirements=req)
    stop = None
    for c in cases:
        c = dict(c, release=release); cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if os.path.exists(cp) and json.dumps(json.load(open(cp)), sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(c, default=str)), sort_keys=True):
            raise RuntimeError(f"existing case file differs: {cp}")
        json.dump(c, open(cp, "w"), indent=1, default=str); need = req["ping"]["free_gb_required"]; free = s3b.free_gb(); pins_bad = pin_problems(man["pins"])
        reason = stop or (("sources changed during the block: " + "; ".join(pins_bad)) if pins_bad else None) or ("deadline: estimate exceeds the remaining time" if time.time() + EST_S > deadline else None) or (f"free disk {free:.1f} GB below the {need:.1f} GB gate" if free < need else None)
        if reason:
            ledger.add(kind="job_skipped", job=c["id"], reason=reason); stop = stop or reason; continue
        logf = open(os.path.join(OUT, "logs", c["id"] + ".log"), "w"); ts = time.time(); ledger.add(kind="job_start", job=c["id"], model="ping", seed=c["seed"], state_seed=c["initial_state"]["source_seed"], t0=ts, free_gb=free, case_sha=rc.sha(cp), rss_ceiling_gb=RSS_CEILING_GB)
        code, rss_max, breach, ceil = _run_record(cp, OUT, deadline, logf); logf.close()
        rp = os.path.join(OUT, "results", c["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"exit {code}")
        ok, arc, pr = verify_record(c, res, OUT, code, breach)
        ledger.add(kind="job_done" if ok else "job_failed", job=c["id"], model="ping", seed=c["seed"], state_seed=c["initial_state"]["source_seed"], release=release, wall_s=time.time() - ts, exit_code=code, rss_monitor_max_gb=rss_max, rss_ceiling_gb=ceil, error=breach or res.get("error"), problems=pr,
                   archive=arc, npz_sha256=res.get("npz_sha256"), closure=(res.get("component_bold_closure") or {}).get("pass"), retention=res.get("retention"), initial_state_check=res.get("initial_state_check"), startup=res.get("startup"), rss_after_phase_bytes=res.get("rss_after_phase_bytes"),
                   scratch_kept=res.get("scratch_kept"), free_gb_after=s3b.free_gb())
        if not ok:
            stop = f"stopped after {c['id']} (scratch preserved): " + "; ".join(pr); ledger.add(kind="submissions_stopped", reason=stop)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", release=release, t1=time.time(), wall_s=time.time() - t0, stopped=stop, free_gb=s3b.free_gb())
    return 1 if stop else 0


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        checks_main()
    elif cmd == "plan":
        plan_main()
    elif cmd == "fixture":
        fixture_main()
    elif cmd == "witness":
        witness_main()
    elif cmd == "run":
        sys.exit(run_main(sys.argv[2]))
    elif cmd == "record":
        r = record_ic(sys.argv[2]); sys.exit(0 if r["status"] == "ok" else 1)
    elif cmd == "record_fixture":
        r = record_ic(sys.argv[2], out_dir=sys.argv[3], scratch_root=FIX_SCRATCH); sys.exit(0 if r["status"] == "ok" else 1)
    else:
        raise SystemExit(__doc__)
