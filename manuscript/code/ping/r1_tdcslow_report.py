"""Analysis-only admission and report of the lower-tonic extension of the long-record confirmation. Specification: Kaiti's
notes/2026-12-01_kaiti_low_tonic_extension/SPEC.md; the declared configuration is notes/2026-12-01_klaus_low_tonic/low_tonic_config.json,
identified by its SHA-256. No simulation driver is imported or executed. Prepared; no record of the extension exists.

One state, not three. The design of the extension holds one tonic state (the target's tonic input lowered by 1 mV-equivalent, machine
label Tm1) with its three arms and eight keys: 24 records. The original-tonic operands of its contrasts are not simulated again and
are not copied into its design. They are the 24 accepted archives of the completed study that the configuration names (for every key
the T0 baseline and the two T0 field records), read only after the two phases of the completed study are admitted, by the pinned
report and under its own block name and configuration, against their manifest, queue, submitted cases and closed ledger, and after
every named archive, case, result and means file is found at the SHA-256 of the configuration. The two states are held as two
one-state designs; no three-state array is formed, no cell is duplicated and no label is changed.

Pinned report. r1_tdcslong_report.py (SHA-256 PINNED_SHA256) is imported and called unchanged: admit_phase and admit_record for both
blocks, design for each one-state design, trajectory_fc, mean_window_fc and summarize for the numbers, regime_table and
resolution_table for the flags. Its block name is assigned for the duration of an admission (pinned_block) and restored. Its
estimands() is not called: it requires three state labels.

Admission of the extension (admit_extension). Each phase is admitted by the pinned admit_phase under the block name of the extension:
production manifest of this block and phase, planned under the configuration of the given SHA-256, pinning the pinned report; queue
of the declared cases; submitted cases; closed ledger of one release read in order. In addition the manifests must name this file
among their sources at its current SHA-256, both phases must carry the same worker pins, and these must be the worker pins of the
completed study, so that both operands of every contrast come from one worker.

Pairing (pairing_problems). A record of the extension and the original-tonic record of its key and arm must be one case in everything
but the identity (identifier, prefix, variant, block name, specification notes, release, reference) and the declared tonic state:
same initial vector, schedule, windows, model, coupling, field and options. The declarations of the continuation that keep a chain on
disk or restart a process, which do not enter the numbers, are left out of the comparison, as in the pinned report.

Estimands (extension_estimands), with s = -1 the lowered and s = 0 the original tonic state, u the polarization in mV, k the key:
    Pbar(s, u, k)       arithmetic mean of the ten window powers of the target's BOLD fluctuation in 0.01-0.1 Hz, under the pinned means
                        of the zero-field baseline of the same state and key
    L(s, u, k)          ln[Pbar(s, u, k) / Pbar(s, 0, k)]
    primary power       D_P(k) = L(-1, -0.5, k) - L(0, -0.5, k); the eight values, their equal-key mean and interval, both constituents
    declared secondary  L(-1, +0.5, k), and L(-1, +0.5, k) - L(0, +0.5, k)
    R(s, u, k)          correlation matrix of the mean of the ten window covariances of a trajectory
    primary FC          D_R(k) = [R(-1, +0.5, k) - R(-1, -0.5, k)] - [R(0, +0.5, k) - R(0, -0.5, k)] on the 81 edges of the target row: mean
                        map, pointwise interval of every edge, row mean, and the polarity maps of the two states
    sign                always lowered tonic state minus original tonic state
    uncertainty         20,000 resamples of whole keys with the declared seed and one index matrix for every cell and endpoint; 95%
                        percentile interval; standard deviation of the resampled means
    resolution          a parcel of a trajectory is resolved when its reference normalization is assessed and none of its ten windows is
                        flagged; an unresolved operand in either state makes the value of its key unassessed (NaN) and leaves the
                        endpoint without mean and interval, with the count and the evidence of every key; nothing is zero-filled, no
                        key is dropped, the target is not replaced and the band is not redefined
    secondary           own-normalized BOLD, rate and drive powers under their own masks; cumulative estimates over the first 2, 5 and
                        10 windows and first half against second half, all under the full-record normalization; by record and
                        window at the target: mean rate, rate SD, rate power in 25-60 Hz, both archived effective-frequency
                        estimators, delivered input and incoming mean, physical and regime flags
Flags are reported beside every key's effect and exclude nothing. The mean-window FC and whole-network FC interactions of the completed
report are not among the endpoints of the extension.

    ../.venv/bin/python r1_tdcslow_report.py --static [--output evidence.json]     tests that need no record of the extension
    ../.venv/bin/python r1_tdcslow_report.py --witness [--output evidence.json]    the same, and the saved witness and fixture records
    ../.venv/bin/python r1_tdcslow_report.py --report <config-sha256> --output report.json
"""
from __future__ import annotations
import argparse, contextlib, copy, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import r1_tdcslong_report as rp                                                 # the pinned report of the completed study, imported and called unchanged; analysis-only

ROOT = rp.ROOT; NOTES = ROOT / "notes" / "2026-12-01_klaus_low_tonic"; CONFIG = NOTES / "low_tonic_config.json"; BLOCK = "fit_tdcslow"; TARGET = rp.TARGET; N_NODES = rp.N_NODES; PHASES = rp.PHASES; AGREE = rp.AGREE
PINNED = "manuscript/code/ping/r1_tdcslong_report.py"; PINNED_SHA256 = "3364d6feb0633def1e3c9eb62dcc5c7127d94116289b83d8b3c56c8de9e4b6e1"; EXT_REPORT = "manuscript/code/ping/r1_tdcslow_report.py"; WORKER = rp.WORKER
RECOMPUTE = NOTES / "extension_recompute.py"; FIXTURE = HERE / "cache_noise_ensemble" / "r1_scratch" / "fixture_tdcslow"; WITNESS = HERE / "cache_noise_ensemble" / "r1_scratch" / "witness_tdcslow"
SOURCES = ("manuscript/code/ping/r1_tdcslong.py", "manuscript/code/ping/r1_tdcslow_check.py", "manuscript/code/ping/r1_tdcslow_run.py", PINNED, EXT_REPORT, "manuscript/code/ping/r1_tdcslow.py")   # the six bound sources of the launcher
PAIR_TOP = ("id", "id_prefix", "variant", "block", "spec_notes", "release", "native_reference")      # top-level case fields in which a record of the extension differs from the original-tonic record of its key and arm
PAIR_TONIC = ("state", "mv_equivalent", "dp_per_s")                                                  # and the fields of its tonic declaration that differ
RETENTION = ("keep_chain", "reexec_at")                                                              # retention and restart declarations of the continuation, which do not enter the numbers (case_core of the pinned report)
POWER_SIGNALS = (("bold", "power", "resolved"), ("own", "power_own", "resolved_own"), ("rate", "power_rate", "resolved_rate"), ("drive", "power_drive", "resolved_drive"))
PRIMARY = ("power_interaction", "fc_row_interaction"); DECLARED_SECONDARY = ("positive_log_power_lowered", "positive_power_interaction")
CONVERGENCE = ("power_interaction", "negative_log_power_lowered", "positive_log_power_lowered", "fc_row_mean_interaction", "fc_row_mean_lowered")
sha = rp.sha; sha_obj = rp.sha_obj; require = rp.require; clean = rp.clean
if sha(rp.__file__) != PINNED_SHA256 or Path(rp.__file__).resolve() != (ROOT / PINNED):
    raise RuntimeError("r1_tdcslong_report.py is not the pinned report: the extension is admitted by the unchanged admission or not at all")


@contextlib.contextmanager
def pinned_block(name):
    """The pinned report with the block name `name` for the duration of an admission; its own name is restored on exit."""
    keep = rp.BLOCK; rp.BLOCK = name
    try:
        yield
    finally:
        rp.BLOCK = keep


# ------------------------------------------------------------------ admission -----------------------------------------------------------
_ADMITTED = {}


def admitted_study(S, scfg, csha, block):
    """Both phases of a completed study admitted by the pinned report; remembered while its two ledgers and manifests keep their hashes."""
    key = (str(S), csha, block) + tuple(sha(S / ph / n) for ph in PHASES for n in ("manifest.json", "ledger.json"))
    if key not in _ADMITTED:
        with pinned_block(block):
            vb, fb = rp.admit_phase(S / "base", "base", scfg, csha); va, fa = rp.admit_phase(S / "arm", "arm", scfg, csha, base=fb)
        require(fa["pins"] == fb["pins"], "Original-tonic operands: the two phases of the completed study were produced under different worker pins"); _ADMITTED[key] = (vb, fb, va, fa)
    return _ADMITTED[key]


def admit_reference(cfg):
    """The original-tonic operands (module docstring). Returns (one-state design of the original tonic input in the order of the keys of
    the extension, facts, facts of the two admitted phases of the completed study)."""
    ref = cfg["reference"]; S = ROOT / ref["folder"]; cp = ROOT / ref["configuration"]["file"]; what = "Original-tonic operands"; an = cfg["analysis"]; arms = [a["arm"] for a in cfg["arms"]]; csha = ref["configuration"]["sha256"]
    require(cp.is_file() and sha(cp) == csha, what + ": the configuration of the completed study is absent or of another SHA-256")
    for ph in PHASES:
        for n, h in ref["phases"][ph].items():
            require((S / ph / (n + ".json")).is_file() and sha(S / ph / (n + ".json")) == h, f"{what}: {n}.json of phase {ph} of the completed study is absent or of another SHA-256")
    require(all(set(ref["phases"][ph]) >= {"manifest", "queue", "ledger"} for ph in PHASES), what + ": the configuration does not name the manifest, the queue and the ledger of both phases of the completed study")
    scfg = json.loads(cp.read_text()); vb, fb, va, fa = admitted_study(S, scfg, csha, ref["block"]); views = {v["id"]: v for v in vb + va}; sel = []
    require([r["key"] for r in ref["records"]] == [k["key"] for k in cfg["keys"]] and ref["archives"] == len(ref["records"]) * len(arms), what + ": the configuration does not name one cell for every key and arm, in the order of its keys")
    for row, kk in zip(ref["records"], cfg["keys"]):
        b = row[an["baseline_arm"]]
        for a in arms:
            e = row[a]; v = views.get(e["id"]); require(v is not None, f"{what}: {e['id']} is no admitted record of the completed study")
            require(v["npz_sha256"] == e["npz_sha256"] and v["key"] == row["key"] and v["state"] == ref["state"] and v["arm"] == a and v["mv_equivalent"] == ref["mv_equivalent"] and v["x0_sha"] == kk["x0_sha256"],
                    f"{what}: {e['id']} is not the archive, key, state, arm and initial vector that the configuration names")
            require(sha(ROOT / e["case"]) == e["case_file_sha256"] and sha(ROOT / e["result"]) == e["result_sha256"], f"{what}: the submitted case or the result of {e['id']} is of another SHA-256")
            if a == an["baseline_arm"]:
                require(v["normalization_sha256"] == e["means_sha256"] == sha(ROOT / e["means"]), f"{what}: the pinned means of {e['id']} are of another SHA-256")
            else:
                require(v["reference"] == b["id"] and v["reference_npz_sha256"] == b["npz_sha256"] and v["reference_means_sha256"] == b["means_sha256"], f"{what}: {e['id']} is not referenced to the named baseline of its key")
            sel.append(v)
    sub = dict(scfg, states=[s for s in scfg["states"] if s["label"] == ref["state"]]); require(len(sub["states"]) == 1, what + ": the completed configuration does not declare the original tonic state once")
    require([k["key"] for k in scfg["keys"]] == [k["key"] for k in cfg["keys"]] and [a["arm"] for a in scfg["arms"]] == arms, what + ": keys or arms of the completed configuration differ from those of the extension")
    D0 = rp.design(sel, sub, expected_draws=len(cfg["keys"]))                   # the T0 cells of the completed study, each under its own label: a selection, no copy and no relabeling
    facts = dict(folder=ref["folder"], block=ref["block"], state=ref["state"], configuration_sha256=csha, records_admitted=len(views), records_selected=len(sel), releases=dict(base=fb["release"], arm=fa["release"]),
                 manifest_sha256=dict(base=fb["manifest_sha256"], arm=fa["manifest_sha256"]), ledger_sha256=dict(base=fb["ledger_sha256"], arm=fa["ledger_sha256"]), worker_pins_sha256=fb["pins_sha256"], pinned_report_sha256=fb["report_sha256"],
                 archives={v["id"]: v["npz_sha256"] for v in sel})
    return D0, facts, dict(base=fb, arm=fa)


def admit_extension(cfg, cfg_sha, folder=None):
    """Both phases of the extension (module docstring). Returns (one-state design, facts of the two phases)."""
    folder = NOTES if folder is None else Path(folder); me = sha(__file__)
    with pinned_block(BLOCK):
        vb, fb = rp.admit_phase(folder / "base", "base", cfg, cfg_sha); va, fa = rp.admit_phase(folder / "arm", "arm", cfg, cfg_sha, base=fb)
    require(fa["pins"] == fb["pins"], "The two phases of the extension were produced under different worker pins")
    require(fb["sources"].get(EXT_REPORT) == me == fa["sources"].get(EXT_REPORT), "The manifests of the extension do not name this report at its current SHA-256")
    require(len(cfg["states"]) == 1 and cfg["states"][0]["label"] == cfg["analysis"]["extension_state"], "The configuration of the extension declares more than its one tonic state")
    return rp.design(vb + va, cfg), dict(base=fb, arm=fa)


def pairing_problems(new_case, ref_case):
    """Where a case of the extension differs from the original-tonic case of its key and arm outside the identity, the declared tonic state
    and the retention and restart declarations of the continuation."""
    cont = lambda c: {k: v for k, v in (c.get("continuation") or {}).items() if k not in RETENTION}; fn, fr = new_case["field"], ref_case["field"]
    pr = [k for k in sorted(set(new_case) | set(ref_case)) if k not in PAIR_TOP + ("field", "continuation") and new_case.get(k) != ref_case.get(k)] + (["continuation"] if cont(new_case) != cont(ref_case) else [])
    pr += [f"field.{k}" for k in sorted(set(fn) | set(fr)) if k != "tonic" and fn.get(k) != fr.get(k)]; tn, tr = fn["tonic"], fr["tonic"]
    return pr + [f"field.tonic.{k}" for k in sorted(set(tn) | set(tr)) if k not in PAIR_TONIC and tn.get(k) != tr.get(k)]


def require_paired(cfg, new, fx, ref, fr, rfacts):
    """The two one-state designs as one paired comparison: same keys in the same order, same arms and window count, one worker, and every
    cell of the extension paired with the original-tonic cell of its key and arm (pairing_problems)."""
    require(new["keys"] == ref["keys"] == [k["key"] for k in cfg["keys"]] and new["arms"] == ref["arms"], "The two tonic states do not hold the same keys and arms in the same order")
    require(np.asarray(new["cov"]).shape == np.asarray(ref["cov"]).shape, "The two tonic states do not hold the same number of windows and parcels")
    require(fx["base"]["pins"] == fr["base"]["pins"], "The extension and the original-tonic operands were produced under different worker pins")
    qn = dict(fx["base"]["queue"], **fx["arm"]["queue"]); qr = dict(fr["base"]["queue"], **fr["arm"]["queue"]); n = 0
    for d in range(len(new["keys"])):
        for a in range(len(new["arms"])):
            pr = pairing_problems(qn[new["ids"][d][0][a]], qr[ref["ids"][d][0][a]]); n += 1
            require(not pr, f"Record {new['ids'][d][0][a]} is not paired with {ref['ids'][d][0][a]}: the cases differ in {pr[:4]}")
    return dict(cells=n, worker_pins_equal=True, allowed_differences=dict(case=list(PAIR_TOP), tonic=list(PAIR_TONIC)))


# ------------------------------------------------------------------ estimands -----------------------------------------------------------
def state_cells(Dg, an, windows=None):
    """One tonic state as arrays over (key, arm): trajectory FC and trajectory powers of each signal with the paired log effect of every
    arm against the baseline of the same state and key, under the mask of that signal. Dg: a design of the pinned report with exactly
    one state. windows: indices of the windows used (default all)."""
    require(len(Dg["states"]) == 1 and np.asarray(Dg["cov"]).shape[1] == 1, "A one-state design is required: the two tonic states are never stacked into one design")
    cov = np.asarray(Dg["cov"], float)[:, 0]; D, A_, W, N, _ = cov.shape; ws = list(range(W)) if windows is None else list(windows); ab = Dg["arms"].index(an["baseline_arm"]); res = np.asarray(Dg["resolved"], bool)[:, 0]
    require(np.all(np.isfinite(cov)) and res.shape == (D, A_, N), "Nonfinite covariance or a resolution mask of another shape: an undefined value is never replaced")
    out = dict(keys=list(Dg["keys"]), arms=list(Dg["arms"]), state=Dg["states"][0], windows_used=ws, resolved=res); fc = np.full((D, A_, N, N), np.nan)
    for d in range(D):
        for a in range(A_):
            fc[d, a], _ = rp.trajectory_fc(cov[d, a, ws], res[d, a])
    out["fc"] = fc
    for nm, pk, rk in POWER_SIGNALS:
        P = np.asarray(Dg[pk], float)[:, 0]; R = np.asarray(Dg[rk], bool)[:, 0]; require(P.shape == (D, A_, W, N) and R.shape == (D, A_, N) and np.all(np.isfinite(P)) and np.all(P >= 0), f"Window powers of signal {nm} do not match the design, or are nonfinite or negative")
        tp = np.full((D, A_, N), np.nan); E = np.full((D, A_, N), np.nan)
        for d in range(D):
            for a in range(A_):
                tp[d, a] = P[d, a, ws].mean(axis=0)
        for a in range(A_):
            ok = R[:, a] & R[:, ab] & (tp[:, a] > 0) & (tp[:, ab] > 0); E[:, a][ok] = np.log(tp[:, a][ok]) - np.log(tp[:, ab][ok])
        out[nm] = dict(trajectory_power=tp, log_effect=E, resolved=R)
    return out


def assessment(L, O, ep, an, target, edges):
    """Which keys leave a primary or declared secondary endpoint unassessed, and by which operand: stated, not only counted."""
    ab, ap, am = (L["arms"].index(an[k]) for k in ("baseline_arm", "positive_arm", "negative_arm")); keys = L["keys"]; out = {}
    def operands(arm):
        return {"lowered " + nm: L["bold"]["resolved"][:, a, target] for nm, a in (("field arm", arm), ("baseline", ab))} | {"original " + nm: O["bold"]["resolved"][:, a, target] for nm, a in (("field arm", arm), ("baseline", ab))}
    for name, arm in (("power_interaction", am), ("positive_log_power_lowered", ap), ("positive_power_interaction", ap)):
        v = np.asarray(ep[name], float); bad = np.flatnonzero(~np.isfinite(v)); ops = operands(arm)
        out[name] = dict(assessed=bool(bad.size == 0), unassessed_keys=[keys[i] for i in bad], unresolved_target_by_key={str(keys[i]): [k for k, m in ops.items() if not m[i] and (name != "positive_log_power_lowered" or k.startswith("lowered"))] for i in bad})
    row = np.asarray(ep["fc_row_interaction"], float); miss = ~np.isfinite(row); per = {}
    for i in np.flatnonzero(miss.any(axis=1)):
        per[str(keys[i])] = dict(edges_unassessed=int(miss[i].sum()), unresolved_parcels={f"{st} {an[arm]}": np.flatnonzero(~C["resolved"][i, a]).tolist() for st, C in (("lowered", L), ("original", O)) for arm, a in (("positive_arm", ap), ("negative_arm", am))})
    out["fc_row_interaction"] = dict(assessed=bool(not miss.any()), edges=int(row.shape[1]), edges_with_an_unassessed_key=int(miss.any(axis=0).sum()), unassessed_keys=[keys[i] for i in np.flatnonzero(miss.any(axis=1))], by_key=per)
    return out


def extension_estimands(new, ref, an, target=TARGET, windows=None, expected_draws=None):
    """The estimands of the specification (module docstring) from two one-state designs of the pinned report: new, the lowered tonic state;
    ref, the original tonic state from the accepted archives. windows: indices of the windows used in both states (default all)."""
    L = state_cells(new, an, windows); O = state_cells(ref, an, windows); D = len(L["keys"]); nd = an["draws"] if expected_draws is None else expected_draws
    require(D == nd, f"All {nd} complete keys are required; {D} supplied"); require(L["keys"] == O["keys"] and L["arms"] == O["arms"] and L["fc"].shape == O["fc"].shape, "The two tonic states do not hold the same keys, arms and parcels in the same order")
    require(L["state"] != O["state"], "The two designs carry one state label: an operand is never compared with itself"); N = L["fc"].shape[-1]
    ab, ap, am = (L["arms"].index(an[k]) for k in ("baseline_arm", "positive_arm", "negative_arm")); edges = np.array([j for j in range(N) if j != target])
    idx = np.random.default_rng(an["bootstrap"]["seed"]).integers(0, D, size=(an["bootstrap"]["resamples"], D)); pol = lambda C: C["fc"][:, ap, target][:, edges] - C["fc"][:, am, target][:, edges]; rowL = pol(L); rowO = pol(O); ep = {}
    for nm, pre in (("bold", ""), ("own", "secondary_own_"), ("rate", "secondary_rate_"), ("drive", "secondary_drive_")):
        eL = L[nm]["log_effect"]; eO = O[nm]["log_effect"]
        ep[pre + "negative_log_power_lowered"] = eL[:, am, target]; ep[pre + "negative_log_power_original"] = eO[:, am, target]; ep[pre + "power_interaction"] = eL[:, am, target] - eO[:, am, target]
        ep[pre + "positive_log_power_lowered"] = eL[:, ap, target]; ep[pre + "positive_log_power_original"] = eO[:, ap, target]; ep[pre + "positive_power_interaction"] = eL[:, ap, target] - eO[:, ap, target]
    ep.update(fc_polarity_lowered=rowL, fc_polarity_original=rowO, fc_row_interaction=rowL - rowO, fc_row_mean_interaction=(rowL - rowO).mean(axis=-1), fc_row_mean_lowered=rowL.mean(axis=-1), fc_row_mean_original=rowO.mean(axis=-1))
    cells = lambda C: dict(state=C["state"], trajectory_fc=C["fc"], trajectory_power=C["bold"]["trajectory_power"], log_effect=C["bold"]["log_effect"], unresolved_parcels=int(np.sum(~C["resolved"])), trajectories_with_unresolved_target=int(np.sum(~C["resolved"][..., target])),
                           secondary={nm: dict(trajectory_power=C[nm]["trajectory_power"], log_effect=C[nm]["log_effect"], unresolved_trajectories_at_target=int(np.sum(~C[nm]["resolved"][..., target]))) for nm in ("own", "rate", "drive")})
    out = dict(endpoints={k: rp.summarize(v, idx) for k, v in ep.items()}, primary=list(PRIMARY), declared_secondary=list(DECLARED_SECONDARY), reference_sign=an["reference_sign"], lowered=cells(L), original=cells(O), keys=L["keys"], arms=L["arms"],
               edges=edges, windows_used=L["windows_used"], draws=D, bootstrap=dict(seed=an["bootstrap"]["seed"], resamples=an["bootstrap"]["resamples"], index_sha256=hashlib.sha256(idx.tobytes()).hexdigest()),
               assessment=assessment(L, O, ep, an, target, edges), fc_edges_unassessed_keys=rp.out_counts(rowL - rowO),
               masks=dict(primary="reference normalization assessed and no window with the low-band flag of the reference-normalized BOLD", own="own normalization assessed and no window with the low-band flag of the own-normalized BOLD",
                          rate="no window with the low-band flag of the filtered rate", drive="no window with the low-band flag of the drive"))
    se = out["endpoints"]["fc_row_interaction"]["standard_error"]; out["rms_edge_standard_error"] = float(np.sqrt(np.mean(se ** 2))); hw = out["endpoints"]["fc_row_mean_interaction"]["ci95"]
    out["precision"] = dict(mean_contrast_half_width=float((hw[1] - hw[0]) / 2), rms_edge_standard_error=out["rms_edge_standard_error"], targets=an["precision_targets"], note="pointwise percentile intervals from the declared keys; no simultaneous coverage; descriptive goals, no stopping rule and no retrospective pass")
    return out


def convergence(new, ref, an, **kw):
    """Cumulative estimates over the first 2, 5 and 10 windows of both states, and the first against the second half; all under the full-record normalization."""
    out = {}; W = np.asarray(new["cov"]).shape[3]; pick = lambda e: {k: dict(mean=e[k]["mean"], ci95=e[k]["ci95"], per_key=e[k]["per_key"]) for k in CONVERGENCE}
    for n in an["cumulative_windows"]:
        out[f"first_{n}_windows"] = pick(extension_estimands(new, ref, an, windows=range(min(n, W)), **kw)["endpoints"])
    h = W // 2; a = extension_estimands(new, ref, an, windows=range(h), **kw)["endpoints"]; b = extension_estimands(new, ref, an, windows=range(h, W), **kw)["endpoints"]
    out["first_half"] = pick(a); out["second_half"] = pick(b); out["first_minus_second_half_per_key"] = {k: a[k]["per_key"] - b[k]["per_key"] for k in CONVERGENCE}; return out


def target_diagnostics(folder, facts, Dg, cfg, target=TARGET):
    """Secondary outputs of every admitted record of one state at the target, by window, read from its archive at the admitted hash: mean
    rate and rate SD (rate_window), rate power in 25-60 Hz (fast_bandpow), the two archived effective-frequency estimators of the
    target's demodulate and of its input (car_f, car_f_slope, inc_f, inc_f_slope; a value enters only where its status is 0), the
    delivered input (delivered_mean; the last row is the normalization interval) with the tonic input of the result, their difference
    (the incoming mean) and the position of the delivered input relative to the isolated lower Hopf input in mV-equivalent, and the
    flags. The position is calculated from the record's own incoming mean and establishes no network bifurcation."""
    rows = []; g = rp.tonic_dp(1.0); h0 = cfg["local_reference"]["lower_hopf_input_per_s"]; queue = dict(facts["base"]["queue"], **facts["arm"]["queue"]); done = {}
    for ph in PHASES:
        done.update({r["job"]: (ph, r["npz_sha256"]) for r in rp.read_json(Path(folder) / ph / "ledger.json", "ledger")["rows"] if r.get("kind") == "job_done"})
    val = lambda z, name: [float(x) if s == 0 else None for x, s in zip(z[name][:, target], z[name + "_status"][:, target])]
    for d, k in enumerate(Dg["keys"]):
        for a, arm in enumerate(Dg["arms"]):
            cid = Dg["ids"][d][0][a]; ph, want = done[cid]; ap = Path(folder) / ph / "records" / (cid + ".npz"); require(rp.sha_now(ap) == want, f"Archive of {cid} is not at the hash its ledger names"); case = queue[cid]
            jb = [i for i, b in enumerate(case["fast_measurement"]["bands_hz"]) if list(b) == [25.0, 60.0]]; res = rp.read_json(Path(folder) / ph / "results" / (cid + ".json"), "result"); p_t = res["tonic"]["p_target"]
            with np.load(ap, allow_pickle=False) as z:
                dm = z["delivered_mean"][:, target].astype(float)
                rows.append(dict(key=k, state=Dg["states"][0], arm=arm, id=cid, mean_rate=z["rate_window"][:, target, 0].tolist(), rate_sd=z["rate_window"][:, target, 1].tolist(), rate_power_25_60=(z["fast_bandpow"][:, 0, jb[0], target].tolist() if len(jb) == 1 else None),
                                 carrier_hz_weighted=val(z, "car_f"), carrier_hz_phase_slope=val(z, "car_f_slope"), input_carrier_hz_weighted=val(z, "inc_f"), input_carrier_hz_phase_slope=val(z, "inc_f_slope"), tonic_input_per_s=p_t,
                                 delivered_input_per_s=dm[:-1].tolist(), delivered_input_normalization_interval_per_s=float(dm[-1]), incoming_mean_per_s=float(dm[-1] - p_t), position_above_isolated_lower_hopf_mv=float((dm[-1] - h0) / g),
                                 crossing_assessed_windows=int(np.sum(z["carrier_status"][:, target] == 0)), carrier_reliable_windows=int(np.sum(z["car_rel"][:, target] > 0)), physical_ok_target=bool(z["physical_ok"][target]), physical_ok_parcels=int(np.sum(z["physical_ok"]))))
    return rows


def report_main(cfg_sha, output):
    """The report of the extension from the admitted records of its two phases and the admitted original-tonic operands. Refuses unless the
    configuration has the given SHA-256, the completed study and the extension are admitted, and every cell is paired."""
    require(CONFIG.is_file() and sha(CONFIG) == cfg_sha, "Configuration of the extension absent or of another SHA-256"); cfg = json.loads(CONFIG.read_text()); an = cfg["analysis"]
    D0, rfacts, fr = admit_reference(cfg); D1, fx = admit_extension(cfg, cfg_sha); pair = require_paired(cfg, D1, fx, D0, fr, rfacts); E = extension_estimands(D1, D0, an)
    public = lambda f: {k: v for k, v in f.items() if k not in ("queue", "pins")}; S = ROOT / cfg["reference"]["folder"]
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), script_sha256=sha(__file__), pinned_report_sha256=sha(rp.__file__), configuration_sha256=cfg_sha, configuration=str(Path(CONFIG)), specification=cfg["specification"], late_declaration=cfg["late_declaration"],
               records=dict(extension=int(np.prod(np.asarray(D1["cov"]).shape[:3])), original_tonic=int(np.prod(np.asarray(D0["cov"]).shape[:3]))), admission=dict(base=public(fx["base"]), arm=public(fx["arm"]), worker_pins_sha256=fx["base"]["pins_sha256"], original_tonic=rfacts), pairing=pair,
               design=dict(keys=D1["keys"], arms=D1["arms"], lowered=dict(state=D1["states"][0], ids=[r[0] for r in D1["ids"]]), original=dict(state=D0["states"][0], ids=[r[0] for r in D0["ids"]])), estimands=E, convergence=convergence(D1, D0, an),
               regime=dict(lowered=rp.regime_table(D1, an), original=rp.regime_table(D0, an)), resolution=dict(lowered=rp.resolution_table(D1, an), original=rp.resolution_table(D0, an)),
               diagnostics=dict(lowered=target_diagnostics(NOTES, fx, D1, cfg), original=target_diagnostics(S, fr, D0, cfg)), lineage=dict(lowered=[r[0] for r in D1["lineage"]], original=[r[0] for r in D0["lineage"]]),
               scope="paired initialization ensemble of the declared keys, reused across tonic states and not independent of the completed study; the tonic state and its contrasts were declared after the results of that study; pointwise 95% percentile "
                     "intervals; flags reported beside effects and excluding nothing; unassessed endpoints are stated with their counts and operands; a difference of effects alone is no sign reversal")
    Path(output).write_text(json.dumps(clean(out), indent=1)); return out


# ------------------------------------------------------------------ tests without a record of the extension -----------------------------
def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod, sha(path)


def one_state(label, keys, arms, cov, power, resolved, own=None, rate=None, drive=None, resolved_rate=None):
    """A one-state design in the form of the pinned design(), from arrays over (key, arm, ...)."""
    up = lambda x: np.asarray(x)[:, None]; return dict(cov=up(cov), power=up(power), power_own=up(power if own is None else own), power_rate=up(power if rate is None else rate), power_drive=up(power if drive is None else drive), resolved=up(resolved),
                                                     resolved_own=up(resolved), resolved_rate=up(resolved if resolved_rate is None else resolved_rate), resolved_drive=up(resolved), keys=list(keys), states=[label], arms=list(arms))


def compare(mine, kaiti, recompute, covO, covL, resO, resL, an, arms):
    """This script's endpoints against two calculators on the same arrays. Kaiti's reference calculator of the completed study
    (confirmation_estimands.py) receives the two states as a two-state array [original, lowered] in which every cell is itself, with
    the original state as its current and the lowered state as its deeper index; its negative-arm and FC summaries are compared, and
    its power_effects with summarize_paired for the positive arm. The separate recomputation of the block folder receives the two
    states apart. Largest absolute difference per endpoint, with equal patterns of unassessed values required."""
    ab, ap, am = (arms.index(an[k]) for k in ("baseline_arm", "positive_arm", "negative_arm")); cov2 = np.stack([covO, covL], axis=1); res2 = np.stack([resO, resL], axis=1); E = mine["endpoints"]; D = cov2.shape[0]
    t = kaiti.analyze_confirmation(cov2, target=TARGET, current_state=0, deeper_state=1, baseline_arm=ab, negative_arm=am, positive_arm=ap, resolved_nodes=res2, expected_draws=D, resamples=an["bootstrap"]["resamples"], seed=an["bootstrap"]["seed"]); S_ = t["summaries"]
    def row(m, per, mean, ci, se, cnt):
        return dict(per_key=rp._agree(m["per_key"], per), mean=rp._agree(m["mean"], mean), ci95=rp._agree(m["ci95"], ci), standard_error=rp._agree(m["standard_error"], se), unassessed_keys_equal=bool(np.array_equal(m["unassessed_keys"], cnt)))
    whole = lambda m, q: row(m, q["per_draw"], q["mean"], q["ci95_percentile"], q["bootstrap_standard_error"], q["unresolved_draw_count"])
    col = lambda m, q, j: row(m, np.asarray(q["per_draw"])[:, j], np.asarray(q["mean"])[j], np.asarray(q["ci95_percentile"])[:, j], np.asarray(q["bootstrap_standard_error"])[j], np.asarray(q["unresolved_draw_count"])[j])
    kd = dict(power_interaction=whole(E["power_interaction"], S_["negative_log_power_state_interaction"]), negative_log_power_lowered=col(E["negative_log_power_lowered"], S_["negative_log_power_by_state"], 1),
              negative_log_power_original=col(E["negative_log_power_original"], S_["negative_log_power_by_state"], 0), fc_polarity_lowered=col(E["fc_polarity_lowered"], S_["positive_minus_negative_fc_by_state"], 1),
              fc_polarity_original=col(E["fc_polarity_original"], S_["positive_minus_negative_fc_by_state"], 0), fc_row_interaction=whole(E["fc_row_interaction"], S_["target_row_fc_state_interaction"]),
              fc_row_mean_interaction=whole(E["fc_row_mean_interaction"], S_["target_row_mean_fc_state_interaction"]))
    pe = kaiti.power_effects(np.diagonal(cov2, axis1=-2, axis2=-1), ab, expected_windows=cov2.shape[3], resolved_nodes=res2)["log_effect"][:, :, ap, TARGET]; idx = kaiti.bootstrap_indices(D, an["bootstrap"]["resamples"], an["bootstrap"]["seed"])
    kd["positive_log_power_lowered"] = whole(E["positive_log_power_lowered"], kaiti.summarize_paired(pe[:, 1], idx)); kd["positive_power_interaction"] = whole(E["positive_power_interaction"], kaiti.summarize_paired(pe[:, 1] - pe[:, 0], idx))
    agg = dict(trajectory_fc_lowered=rp._agree(mine["lowered"]["trajectory_fc"], t["aggregation"]["fc"][:, 1]), trajectory_fc_original=rp._agree(mine["original"]["trajectory_fc"], t["aggregation"]["fc"][:, 0]),
               bootstrap_indices_equal=bool(mine["bootstrap"]["index_sha256"] == hashlib.sha256(t["bootstrap_indices"].tobytes()).hexdigest()),
               rms_edge_standard_error=(abs(mine["rms_edge_standard_error"] - t["rms_edge_standard_error"]) if np.isfinite(mine["rms_edge_standard_error"]) and np.isfinite(t["rms_edge_standard_error"]) else
                                        (0.0 if not np.isfinite(mine["rms_edge_standard_error"]) and not np.isfinite(t["rms_edge_standard_error"]) else float("inf"))))
    pw = lambda c: np.diagonal(c, axis1=-2, axis2=-1); r = recompute.estimands(dict(cov=covL, power=pw(covL), resolved=resL), dict(cov=covO, power=pw(covO), resolved=resO), an["bootstrap"]["seed"], an["bootstrap"]["resamples"], arms=tuple(arms),
                                                                              baseline=an["baseline_arm"], positive=an["positive_arm"], negative=an["negative_arm"])
    rd = {k: row(E[k], v["per_key"], v["mean"], v["ci95"], v["standard_error"], v["unassessed_keys"]) for k, v in r["endpoints"].items()}
    rd_ok = bool(r["bootstrap_index_sha256"] == mine["bootstrap"]["index_sha256"] and (abs(r["rms_edge_standard_error"] - mine["rms_edge_standard_error"]) <= AGREE if np.isfinite(mine["rms_edge_standard_error"]) else not np.isfinite(r["rms_edge_standard_error"])))
    num = lambda dd: max(v[q] for v in dd.values() for q in ("per_key", "mean", "ci95", "standard_error")); largest = max(num(kd), num(rd), agg["trajectory_fc_lowered"], agg["trajectory_fc_original"], agg["rms_edge_standard_error"])
    return dict(against_the_reference_calculator=kd, aggregation=agg, against_the_separate_recomputation=rd, endpoints_compared=dict(reference_calculator=len(kd), separate_recomputation=len(rd)), largest_abs_difference=largest,
                pass_=bool(largest <= AGREE and agg["bootstrap_indices_equal"] and rd_ok and all(v["unassessed_keys_equal"] for v in list(kd.values()) + list(rd.values()))))


def synthetic_checks(cfg, kaiti, recompute):
    """The estimands on synthetic window covariances at the planned dimensions (eight keys, three arms, ten windows, 82 parcels), resolved
    and with unresolved operands in either tonic state, each against both calculators; the definitions that the protocol separates;
    and the refusals of designs that are no paired comparison of two one-state designs. No neural data."""
    an = cfg["analysis"]; arms = [a["arm"] for a in cfg["arms"]]; keys = [k["key"] for k in cfg["keys"]]; ab, ap, am = (arms.index(an[k]) for k in ("baseline_arm", "positive_arm", "negative_arm")); rng = np.random.default_rng(486)
    cov, power = rp.synthetic_design(rng, D=len(keys), S=2, A_=len(arms), W=an["windows"]); covO, covL = cov[:, 0], cov[:, 1]; pwO, pwL = power[:, 0], power[:, 1]; full = np.ones((len(keys), len(arms), N_NODES), bool); out = {}
    lab_L, lab_O = an["extension_state"], an["reference_state"]
    def run(resL, resO):
        mine = extension_estimands(one_state(lab_L, keys, arms, covL, pwL, resL), one_state(lab_O, keys, arms, covO, pwO, resO), an); return mine, compare(mine, kaiti, recompute, covO, covL, resO, resL, an, arms)
    m1, c1 = run(full, full); e1 = m1["endpoints"]
    out["resolved"] = dict(c1, dimensions=dict(lowered=list(covL.shape), original=list(covO.shape)), power_interaction=dict(mean=float(e1["power_interaction"]["mean"]), ci95=e1["power_interaction"]["ci95"].tolist()),
                           fc_row_mean_interaction=dict(mean=float(e1["fc_row_mean_interaction"]["mean"]), ci95=e1["fc_row_mean_interaction"]["ci95"].tolist()), rms_edge_standard_error=m1["rms_edge_standard_error"], assessment=m1["assessment"],
                           pass_=bool(c1["pass_"] and all(v["assessed"] for v in m1["assessment"].values()) and all(np.all(np.isfinite(e1[k]["mean"])) for k in e1)))
    fin = lambda e, k: bool(np.all(np.isfinite(e[k]["mean"]))); nan = lambda e, k: bool(np.all(np.isnan(e[k]["mean"])) and np.all(np.isnan(e[k]["ci95"])))
    # an unresolved parcel other than the target in one negative-arm trajectory of the lowered state: its edge is unassessed, the other 80 and both power endpoints are assessed
    r = full.copy(); r[0, am, 7] = False; m2, c2 = run(r, full); e2 = m2["endpoints"]; a2 = m2["assessment"]["fc_row_interaction"]
    f2 = dict(power_interaction_assessed=fin(e2, "power_interaction"), row_mean_unassessed=nan(e2, "fc_row_mean_interaction"), edges_assessed=int(np.sum(np.isfinite(e2["fc_row_interaction"]["mean"]))), edges_unassessed=int(np.sum(~np.isfinite(e2["fc_row_interaction"]["mean"]))),
              unassessed_keys_of_that_edge=int(e2["fc_row_interaction"]["unassessed_keys"].max()), original_polarity_map_assessed=fin(e2, "fc_polarity_original"), rms_edge_standard_error_unassessed=bool(not np.isfinite(m2["rms_edge_standard_error"])), assessment=a2)
    out["unresolved_edge_in_the_lowered_state"] = dict(c2, **f2, pass_=bool(c2["pass_"] and f2["power_interaction_assessed"] and f2["row_mean_unassessed"] and f2["edges_assessed"] == N_NODES - 2 and f2["edges_unassessed"] == 1 and f2["unassessed_keys_of_that_edge"] == 1
                                                                          and f2["original_polarity_map_assessed"] and f2["rms_edge_standard_error_unassessed"] and a2["unassessed_keys"] == [keys[0]] and a2["by_key"][str(keys[0])]["unresolved_parcels"][f"lowered {an['negative_arm']}"] == [7]))
    # an unresolved target in one baseline of the original state, an operand taken from the completed study: the interaction of that key is unassessed, the lowered responses and the FC stay assessed
    r = full.copy(); r[3, ab, TARGET] = False; m3, c3 = run(full, r); e3 = m3["endpoints"]; a3 = m3["assessment"]["power_interaction"]
    f3 = dict(power_interaction_unassessed=nan(e3, "power_interaction"), unassessed_keys=int(e3["power_interaction"]["unassessed_keys"]), value_of_that_key_is_nan=bool(np.isnan(e3["power_interaction"]["per_key"][3])), other_keys_kept=int(np.sum(np.isfinite(e3["power_interaction"]["per_key"]))),
              lowered_negative_response_assessed=fin(e3, "negative_log_power_lowered"), lowered_positive_response_assessed=fin(e3, "positive_log_power_lowered"), positive_interaction_unassessed=nan(e3, "positive_power_interaction"),
              absolute_powers_kept=bool(np.array_equal(m3["original"]["trajectory_power"], m1["original"]["trajectory_power"]) and np.all(np.isfinite(m3["original"]["trajectory_power"]))), fc_edges_assessed=int(np.sum(np.isfinite(e3["fc_row_interaction"]["mean"]))), assessment=a3)
    out["unresolved_baseline_of_the_original_state"] = dict(c3, **f3, pass_=bool(c3["pass_"] and f3["power_interaction_unassessed"] and f3["unassessed_keys"] == 1 and f3["value_of_that_key_is_nan"] and f3["other_keys_kept"] == len(keys) - 1 and f3["lowered_negative_response_assessed"]
                                                                               and f3["lowered_positive_response_assessed"] and f3["positive_interaction_unassessed"] and f3["absolute_powers_kept"] and f3["fc_edges_assessed"] == N_NODES - 1 and a3["unassessed_keys"] == [keys[3]]
                                                                               and a3["unresolved_target_by_key"][str(keys[3])] == ["original baseline"]))
    # an unresolved target in one positive-arm trajectory of the lowered state: the declared positive response of that key and its whole target row are unassessed; the primary power interaction is assessed
    r = full.copy(); r[5, ap, TARGET] = False; m4, c4 = run(r, full); e4 = m4["endpoints"]
    f4 = dict(positive_response_unassessed=nan(e4, "positive_log_power_lowered"), power_interaction_assessed=fin(e4, "power_interaction"), edges_unassessed=int(np.sum(~np.isfinite(e4["fc_row_interaction"]["mean"]))), keys_unassessed_per_edge=int(e4["fc_row_interaction"]["unassessed_keys"].max()),
              original_polarity_map_assessed=fin(e4, "fc_polarity_original"), assessment=m4["assessment"]["positive_log_power_lowered"])
    out["unresolved_target_in_a_positive_arm_of_the_lowered_state"] = dict(c4, **f4, pass_=bool(c4["pass_"] and f4["positive_response_unassessed"] and f4["power_interaction_assessed"] and f4["edges_unassessed"] == N_NODES - 1 and f4["keys_unassessed_per_edge"] == 1 and f4["original_polarity_map_assessed"]
                                                                                              and f4["assessment"]["unresolved_target_by_key"][str(keys[5])] == ["lowered field arm"]))
    # an unresolved target in one negative-arm trajectory of the original state: both primary endpoints are unassessed for that key; the responses of the lowered state are assessed
    r = full.copy(); r[2, am, TARGET] = False; m5, c5 = run(full, r); e5 = m5["endpoints"]
    f5 = dict(power_interaction_unassessed=nan(e5, "power_interaction"), fc_row_unassessed_edges=int(np.sum(~np.isfinite(e5["fc_row_interaction"]["mean"]))), lowered_negative_response_assessed=fin(e5, "negative_log_power_lowered"), lowered_polarity_map_assessed=fin(e5, "fc_polarity_lowered"),
              positive_interaction_assessed=fin(e5, "positive_power_interaction"), assessment=m5["assessment"]["power_interaction"])
    out["unresolved_target_in_a_negative_arm_of_the_original_state"] = dict(c5, **f5, pass_=bool(c5["pass_"] and f5["power_interaction_unassessed"] and f5["fc_row_unassessed_edges"] == N_NODES - 1 and f5["lowered_negative_response_assessed"] and f5["lowered_polarity_map_assessed"]
                                                                                               and f5["positive_interaction_assessed"] and f5["assessment"]["unresolved_target_by_key"][str(keys[2])] == ["original field arm"]))
    # the secondary rate power under its own mask: an unresolved target of the rate in one negative-arm trajectory of the lowered state leaves the rate interaction of that key unassessed and every BOLD endpoint as it was
    pr_ = pwL * (1.0 + 0.3 * rng.uniform(size=pwL.shape)); rr = full.copy(); rr[6, am, TARGET] = False
    m6 = extension_estimands(one_state(lab_L, keys, arms, covL, pwL, full, rate=pr_, resolved_rate=rr), one_state(lab_O, keys, arms, covO, pwO, full), an); e6 = m6["endpoints"]
    f6 = dict(rate_interaction_unassessed=nan(e6, "secondary_rate_power_interaction"), rate_unassessed_keys=int(e6["secondary_rate_power_interaction"]["unassessed_keys"]), drive_interaction_assessed=fin(e6, "secondary_drive_power_interaction"),
              bold_endpoints_unchanged=bool(all(np.array_equal(e6[k]["per_key"], e1[k]["per_key"], equal_nan=True) for k in e1 if not k.startswith("secondary_rate"))), secondary_endpoints=sorted(k for k in e6 if k.startswith("secondary_")))
    out["secondary_rate_power_under_its_own_mask"] = dict(f6, pass_=bool(f6["rate_interaction_unassessed"] and f6["rate_unassessed_keys"] == 1 and f6["drive_interaction_assessed"] and f6["bold_endpoints_unchanged"] and len(f6["secondary_endpoints"]) == 18))
    # definitions that the protocol separates
    F, C = rp.trajectory_fc(covL[0, 0], full[0, 0]); mwf = rp.mean_window_fc(covL[0, 0], full[0, 0]); lm = np.log(pwL[0, 1].mean(0) / pwL[0, 0].mean(0)); ml = np.log(pwL[0, 1] / pwL[0, 0]).mean(0)
    out["definitions"] = dict(covariance_average_minus_mean_window_fc_max=float(np.max(np.abs(F - mwf))), log_of_means_minus_mean_of_logs_max=float(np.max(np.abs(lm - ml))), fc_diagonal_is_one=bool(np.allclose(np.diag(F), 1.0, atol=1e-12)),
                              sign=dict(rule=an["reference_sign"], power_interaction_is_lowered_minus_original=bool(np.array_equal(e1["power_interaction"]["per_key"], e1["negative_log_power_lowered"]["per_key"] - e1["negative_log_power_original"]["per_key"])),
                                        fc_interaction_is_lowered_minus_original=bool(np.array_equal(e1["fc_row_interaction"]["per_key"], e1["fc_polarity_lowered"]["per_key"] - e1["fc_polarity_original"]["per_key"]))))
    d_ = out["definitions"]; d_["pass_"] = bool(d_["covariance_average_minus_mean_window_fc_max"] > 1e-6 and d_["log_of_means_minus_mean_of_logs_max"] > 1e-6 and d_["fc_diagonal_is_one"] and all(v for k, v in d_["sign"].items() if k != "rule"))
    # refusals
    refs = {}; L1 = one_state(lab_L, keys, arms, covL, pwL, full); O1 = one_state(lab_O, keys, arms, covO, pwO, full)
    def refuses(name, fn, expect):
        try:
            fn(); refs[name] = dict(refused=False, ok=False)
        except ValueError as e:
            refs[name] = dict(refused=True, reason=str(e)[:200], ok=bool(expect in str(e)))
    two = dict(L1, cov=np.concatenate([L1["cov"], O1["cov"]], axis=1), states=[lab_L, lab_O])
    refuses("two_states_stacked_into_one_design", lambda: extension_estimands(two, O1, an), "never stacked into one design")
    refuses("one_state_as_both_operands", lambda: extension_estimands(L1, L1, an), "never compared with itself")
    refuses("seven_keys", lambda: extension_estimands(one_state(lab_L, keys[:7], arms, covL[:7], pwL[:7], full[:7]), one_state(lab_O, keys[:7], arms, covO[:7], pwO[:7], full[:7]), an), "complete keys are required")
    refuses("keys_in_another_order_in_the_original_state", lambda: extension_estimands(L1, dict(O1, keys=keys[1:] + keys[:1]), an), "same keys, arms and parcels in the same order")
    refuses("arms_in_another_order_in_the_original_state", lambda: extension_estimands(L1, dict(O1, arms=arms[::-1]), an), "same keys, arms and parcels in the same order")
    bad = covL.copy(); bad[0, 0, 0, 0, 0] = np.nan; refuses("nonfinite_covariance", lambda: extension_estimands(one_state(lab_L, keys, arms, bad, pwL, full), O1, an), "Nonfinite covariance")
    refuses("nine_windows_of_power", lambda: extension_estimands(one_state(lab_L, keys, arms, covL, pwL[:, :, :9], full), O1, an), "do not match the design")
    case = dict(id="a", id_prefix="p", variant="v", block="b", spec_notes=[], release=None, native_reference=dict(self=True), x0_sha="x", onset=dict(t_total=11000.0), dt=0.25e-3, continuation=dict(checkpoint_s=100.0, options=dict(identity_check=True)), field=dict(u_mv=0.0, target=TARGET, tonic=dict(state="T0", mv_equivalent=0.0, dp_per_s=0.0, target=TARGET)))
    twin = dict(case, id="b", id_prefix="q", variant="w", block="c", spec_notes=["s"], release="r", field=dict(case["field"], tonic=dict(case["field"]["tonic"], state="Tm1", mv_equivalent=-1.0, dp_per_s=-30.0)))
    pp = dict(identity_and_tonic_state_only=pairing_problems(twin, case), another_initial_vector=pairing_problems(dict(twin, x0_sha="y"), case), another_schedule=pairing_problems(dict(twin, onset=dict(t_total=3000.0)), case),
              another_field=pairing_problems(dict(twin, field=dict(twin["field"], u_mv=0.5)), case), a_kept_chain_alone=pairing_problems(dict(twin, continuation=dict(case["continuation"], keep_chain=True)), case),
              another_checkpoint_interval=pairing_problems(dict(twin, continuation=dict(case["continuation"], checkpoint_s=50.0)), case), another_tonic_target=pairing_problems(dict(twin, field=dict(twin["field"], tonic=dict(twin["field"]["tonic"], target=3))), case))
    refs["pairing"] = dict(pp, ok=bool(pp["identity_and_tonic_state_only"] == [] and pp["another_initial_vector"] == ["x0_sha"] and pp["another_schedule"] == ["onset"] and pp["another_field"] == ["field.u_mv"] and pp["a_kept_chain_alone"] == [] and pp["another_checkpoint_interval"] == ["continuation"] and pp["another_tonic_target"] == ["field.tonic.target"]))
    out["refusals"] = dict(refs, pass_=bool(all(v["ok"] for v in refs.values()))); return out


def numbers(v):
    """A nested list read from JSON as a float array: null stands for an unassessed value."""
    f = lambda x: [f(y) for y in x] if isinstance(x, list) else (np.nan if x is None else x)
    return np.asarray(f(v), float)


def accepted_archive_checks(cfg):
    """The original-tonic operands from the accepted archives. The two phases of the completed study are admitted and the 24 T0 cells
    selected (admit_reference); their constituents are compared with the values of the completed report at the SHA-256 that the
    configuration names; altered copies of the configuration, held in memory, must be refused. No file is written."""
    an = cfg["analysis"]; ref = cfg["reference"]; t0 = time.time(); D0, facts, fr = admit_reference(cfg); O = state_cells(D0, an); arms = O["arms"]; ab, ap, am = (arms.index(an[k]) for k in ("baseline_arm", "positive_arm", "negative_arm"))
    rp_ = ROOT / ref["report"]["file"]; require(sha(rp_) == ref["report"]["sha256"], "The completed report is not the file that the configuration names"); R = json.loads(rp_.read_text()); E = R["estimands"]["endpoints"]; s0 = R["design"]["states"].index(ref["state"])
    require(R["design"]["keys"] == O["keys"] and R["design"]["arms"] == arms and [[R["design"]["ids"][d][s0][a] for a in range(len(arms))] for d in range(len(O["keys"]))] == [r[0] for r in D0["ids"]], "The completed report does not hold the selected cells in this order")
    col = lambda name: numbers([r[s0] for r in E[name]["per_key"]]); edges = np.array([j for j in range(N_NODES) if j != TARGET]); pol = O["fc"][:, ap, TARGET][:, edges] - O["fc"][:, am, TARGET][:, edges]
    tfc = numbers([[R["estimands"]["trajectory_fc"][d][s0][a] for a in range(len(arms))] for d in range(len(O["keys"]))])
    dev = dict(negative_log_power=rp._agree(O["bold"]["log_effect"][:, am, TARGET], col("negative_log_power_by_state")), positive_log_power=rp._agree(O["bold"]["log_effect"][:, ap, TARGET], col("positive_log_power_by_state")),
               polarity_row=rp._agree(pol, col("fc_contrast_by_state")), polarity_row_mean=rp._agree(pol.mean(axis=-1), col("fc_row_mean_by_state")),
               rate_negative_log_power=rp._agree(O["rate"]["log_effect"][:, am, TARGET], col("secondary_rate_negative_log_power_by_state")), rate_positive_log_power=rp._agree(O["rate"]["log_effect"][:, ap, TARGET], col("secondary_rate_positive_log_power_by_state")),
               drive_negative_log_power=rp._agree(O["drive"]["log_effect"][:, am, TARGET], col("secondary_drive_negative_log_power_by_state")), drive_positive_log_power=rp._agree(O["drive"]["log_effect"][:, ap, TARGET], col("secondary_drive_positive_log_power_by_state")),
               trajectory_power=rp._agree(O["bold"]["trajectory_power"], numbers([[R["estimands"]["trajectory_power"][d][s0][a] for a in range(len(arms))] for d in range(len(O["keys"]))])), trajectory_fc=rp._agree(O["fc"], tfc))
    out = dict(admitted=dict(facts, archives=len(facts["archives"]), wall_s=time.time() - t0), completed_report=dict(ref["report"], state=ref["state"], script_sha256=R.get("script_sha256")),
               values=dict(keys=O["keys"], negative_log_power=O["bold"]["log_effect"][:, am, TARGET].tolist(), positive_log_power=O["bold"]["log_effect"][:, ap, TARGET].tolist(), polarity_row_mean=pol.mean(axis=-1).tolist(), polarity_row_edges=int(pol.shape[1]),
                           unresolved_trajectories_at_target=int(np.sum(~O["resolved"][..., TARGET])), unresolved_parcels=int(np.sum(~O["resolved"]))),
               largest_abs_difference_from_the_completed_report=dev, exactly_equal=bool(max(dev.values()) == 0.0), tolerance=AGREE)
    alt = {}
    def refused(name, change, expect):
        c = copy.deepcopy(cfg); change(c)
        try:
            admit_reference(c); alt[name] = dict(refused=False, ok=False)
        except (ValueError, KeyError) as e:
            alt[name] = dict(refused=True, reason=str(e)[:220], ok=bool(expect in str(e)))
    r0 = lambda c: c["reference"]["records"][0]
    refused("another_hash_of_a_field_archive", lambda c: r0(c)[an["negative_arm"]].update(npz_sha256="0" * 64), "is not the archive, key, state, arm and initial vector")
    refused("another_hash_of_a_baseline_archive", lambda c: r0(c)[an["baseline_arm"]].update(npz_sha256="0" * 64), "is not the archive, key, state, arm and initial vector")
    refused("another_hash_of_the_pinned_means", lambda c: r0(c)[an["baseline_arm"]].update(means_sha256="0" * 64), "pinned means")
    refused("another_hash_of_a_submitted_case", lambda c: r0(c)[an["positive_arm"]].update(case_file_sha256="0" * 64), "submitted case or the result")
    refused("another_hash_of_the_base_ledger", lambda c: c["reference"]["phases"]["base"].update(ledger="0" * 64), "ledger.json of phase base")
    refused("another_hash_of_the_arm_manifest", lambda c: c["reference"]["phases"]["arm"].update(manifest="0" * 64), "manifest.json of phase arm")
    refused("another_hash_of_the_completed_configuration", lambda c: c["reference"]["configuration"].update(sha256="0" * 64), "configuration of the completed study")
    refused("a_cell_of_another_tonic_state", lambda c: r0(c)[an["negative_arm"]].update(id=r0(c)[an["negative_arm"]]["id"].replace(ref["state"], "T1")), "is not the archive, key, state, arm and initial vector")
    refused("another_reference_state", lambda c: c["reference"].update(state="T1"), "is not the archive, key, state, arm and initial vector")
    refused("another_block_name_for_the_completed_study", lambda c: c["reference"].update(block=BLOCK), "another kind, block or phase")
    refused("keys_in_another_order", lambda c: c["reference"].update(records=c["reference"]["records"][1:] + c["reference"]["records"][:1]), "does not name one cell for every key and arm")
    refused("another_initial_vector_for_a_key", lambda c: c["keys"][0].update(x0_sha256="0" * 64), "is not the archive, key, state, arm and initial vector")
    out["altered_configurations"] = dict(alt, ok=bool(all(v["ok"] for v in alt.values())))
    out["pass_"] = bool(max(dev.values()) <= AGREE and facts["records_selected"] == len(cfg["keys"]) * len(arms) and out["altered_configurations"]["ok"]); return out


def static_checks(cfg):
    kaiti, ksha = load_module(rp.REFERENCE, "confirmation_estimands_reference"); recompute, rsha = load_module(RECOMPUTE, "extension_recompute")
    checks = dict(synthetic_checks(cfg, kaiti, recompute)); checks["original_tonic_operands_from_the_accepted_archives"] = accepted_archive_checks(cfg)
    return checks, dict(reference_calculator=dict(file=str(Path(rp.REFERENCE).relative_to(ROOT)), sha256=ksha, role="Kaiti's calculator of the completed study, called for comparison only, on a two-state array in which every cell is itself"),
                        separate_recomputation=dict(file=str(RECOMPUTE.relative_to(ROOT)), sha256=rsha, role="second route written apart from this script, by the same author; called for comparison only"))


def header():
    return dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), script_sha256=sha(__file__), pinned_report_sha256=sha(rp.__file__), sources={f: (sha(ROOT / f) if (ROOT / f).is_file() else None) for f in SOURCES}, configuration_sha256=sha(CONFIG), agreement_tolerance=AGREE)


def static_main(output):
    """The tests that need no record of the extension: synthetic cases, both calculators, and the accepted archives of the completed study."""
    cfg = json.loads(CONFIG.read_text()); t0 = time.time(); out = header(); out["checks"], out["calculators"] = static_checks(cfg); out["scope"] = "no record of the extension is read; the witnesses on saved witness and fixture records are in --witness"
    out["wall_s"] = time.time() - t0; out["pass_all"] = bool(all(v["pass_"] for v in out["checks"].values()))
    Path(output).write_text(json.dumps(clean(out), indent=1)); print(json.dumps({k: v["pass_"] for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"]); return out


# ------------------------------------------------------------------ witnesses on saved records ------------------------------------------
def saved_records():
    """Admission, by the pinned admit_record, of the saved baseline and field record of the in-process witnesses (r1_tdcslow_check.py), which
    carry the tonic state of the extension, and the worker's trajectory arrays against this script."""
    rec = {}
    for lab, d in (("baseline", WITNESS / "continuation" / "out_U"), ("arm", WITNESS / "arm" / "out")):
        rps = sorted((d / "results").glob("*.json")) if (d / "results").is_dir() else []
        if not rps:
            rec[lab] = dict(pass_=False, problem="saved record of the in-process witnesses absent: run r1_tdcslow_check.py check first"); continue
        cid = json.loads(rps[0].read_text())["id"]; case = json.loads((d / "continuation" / (cid + ".json")).read_text())["genesis"]["case"]; v = rp.admit_record(d, case, windows=len(case["windows"])); s_ = rp.SIGNALS.index("bold_ref"); ok = v["worker"]["fc_status"][s_] == 0
        F, C = rp.trajectory_fc(v["cov"], ok); wf = np.where(ok[:, None], v["worker"]["traj_fc"][s_], np.nan); wf = np.where(ok[None, :], wf, np.nan)
        dev = dict(trajectory_covariance=rp._agree(C, v["worker"]["traj_cov"][s_]), trajectory_fc=rp._agree(F, wf), trajectory_power=rp._agree(v["power"].mean(0), v["worker"]["traj_power"][s_]))
        rec[lab] = dict(id=cid, admitted=True, state=v["state"], arm=v["arm"], mv_equivalent=v["mv_equivalent"], dp_per_s=v["dp_per_s"], dp_recomputed_from_nodes=rp.tonic_dp(v["mv_equivalent"]), reference=v["reference"], resolved_parcels=int(v["resolved"].sum()), windows=v["windows"],
                        deviations=dev, pass_=bool(max(dev.values()) <= AGREE and v["dp_per_s"] == rp.tonic_dp(v["mv_equivalent"])))
    return dict(rec, pass_=bool(all(v.get("pass_") for v in rec.values())))


def fixture_phases():
    """The admission of both tonic states and the whole report of the extension on the saved records of the fixture of r1_tdcslow_run.py,
    without a trajectory. The fixture leaves, on two keys, three arms at the tonic state of the extension (label F) and three at the
    original tonic input (label E). The E records are written into a stand-in completed study and the F records into a stand-in
    extension, each with two phase folders in a temporary folder outside the repository; queue, manifest, submitted cases and ledger
    rows are written here in the form in which the launcher writes them, and two witness configurations declare exactly these cases,
    the second naming the first by hash as its original-tonic operands. The report must run to its end, its endpoints must equal the
    separate recomputation from the twelve archives, and each alteration, of one file or of one hash, must be refused."""
    import shutil, tempfile
    F = FIXTURE; me = sha(__file__); pin = sha(rp.__file__); cfg0 = json.loads(CONFIG.read_text()); an0 = cfg0["analysis"]; arms0 = [a["arm"] for a in cfg0["arms"]]; ba = an0["baseline_arm"]
    cases = [json.loads(p.read_text()) for p in sorted((F / "cases").glob("*.json"))] if (F / "cases").is_dir() else []
    def cells(label):
        bq = sorted([c for c in cases if c["field"]["tonic"]["state"] == label and c["filter"]["arm"] == ba], key=lambda c: c["id"]); kord = [c["ic"] for c in bq]
        return bq, sorted([c for c in cases if c["field"]["tonic"]["state"] == label and c["filter"]["arm"] != ba], key=lambda c: (kord.index(c["ic"]) if c["ic"] in kord else 99, arms0.index(c["filter"]["arm"])))
    (bF, aF), (bE, aE) = cells("F"), cells("E")
    if not (len(bF) == len(bE) == 2 and len(aF) == len(aE) == 4 and [c["ic"] for c in bF] == [c["ic"] for c in bE] and all((F / "results" / (c["id"] + ".json")).is_file() for c in bF + aF + bE + aE)):
        return dict(pass_=False, problem="the saved records of the fixture are absent or do not form two keys with three arms at each tonic state: run r1_tdcslow_run.py fixture first")
    tmp = Path(tempfile.mkdtemp(prefix="tn0486_tdcslow_ph_")); keep = dict(NOTES=NOTES, CONFIG=CONFIG); rel = lambda p: os.path.relpath(p, ROOT); recompute, _ = load_module(RECOMPUTE, "extension_recompute"); g = globals()
    try:
        def study(root, label, bq, aq, extra):
            """A block of two phase folders around the saved records of one tonic state, with its witness configuration. Returns the SHA-256 of that configuration."""
            ton = bq[0]["field"]["tonic"]; st = dict(label=label, mv_equivalent=ton["mv_equivalent"], dp_per_s=ton["dp_per_s"])
            cfgw = dict(nonproduction_witness=f"the six records of the fixture at tonic state {label} as a design of two keys and three arms", states=[st], arms=cfg0["arms"], keys=[dict(key=c["ic"], x0_sha256=c["x0_sha"]) for c in bq],
                        baselines=[dict(id=c["id"], key=c["ic"], state=label, case_sha256_before_release=sha_obj(dict(c, release=None))) for c in bq],
                        arms_planned=[dict(id=c["id"], key=c["ic"], state=label, arm=c["filter"]["arm"], u_mv=c["field"]["u_mv"], reference=c["native_reference"]["id"]) for c in aq], trajectories=6, local_reference=cfg0["local_reference"], **extra)
            root.mkdir(parents=True); (root / "config.json").write_text(json.dumps(cfgw, sort_keys=True, separators=(",", ":"))); csha = sha(root / "config.json")
            for name, qc in (("base", bq), ("arm", aq)):
                B = root / name; release = qc[0]["release"]; pins = json.loads((F / "records" / (qc[0]["id"] + ".json")).read_text())["meta"]["pins"]
                for sub in ("results", "records", "continuation", "norm", "cases"):
                    (B / sub).mkdir(parents=True)
                for c in qc:
                    for r_ in (f"results/{c['id']}.json", f"records/{c['id']}.npz", f"records/{c['id']}.json", f"continuation/{c['id']}.json", f"norm/{c['id']}.json"):
                        if (F / r_).is_file():
                            shutil.copyfile(F / r_, B / r_)
                    (B / "cases" / (c["id"] + ".json")).write_text(json.dumps(c, indent=1))
                (B / "queue.json").write_text(json.dumps(dict(queue=[dict(c, release=None) for c in qc]), indent=1)); src = {WORKER: pins[WORKER], PINNED: pin, EXT_REPORT: me}
                man = dict(kind="production", block=BLOCK, phase=name, sources=src, driver_sha256=pins[WORKER], pins=pins, report_pins={PINNED: pin}, queue_sha256=sha(B / "queue.json"), ids=[c["id"] for c in qc], confirmation_config_sha256=csha,
                           stand_in="manifest of the report witness, with the fields of the launcher's manifest that the report reads")
                (B / "manifest.json").write_text(json.dumps(man, indent=1)); rows = [dict(kind="block_open", block=BLOCK, phase=name, release=release, attempt=1, manifest_sha=sha(B / "manifest.json"), queue_sha=man["queue_sha256"], pins=pins, sources=src)]
                for c in qc:
                    r = json.loads((B / "results" / (c["id"] + ".json")).read_text()); co = r["continuation"]; rows.append(dict(kind="job_start", job=c["id"], attempt=1, case_sha=sha(B / "cases" / (c["id"] + ".json"))))
                    rows.append(dict(kind="job_done", job=c["id"], attempt=1, exit_code=0, breach=None, problems=[], npz_sha256=r["npz_sha256"], numeric_sha256=co["numeric_sha256"], continuation_sha256=co["sha256"], record_attempts=co["attempts"],
                                     normalization_sha256=(r.get("normalization") or {}).get("sha256"), diagnostic_export_sha256=(r.get("diagnostic_export") or {}).get("sha256")))
                rows.append(dict(kind="block_done", block=BLOCK, release=release, wall_s=100.0, stopped=None)); (B / "ledger.json").write_text(json.dumps(dict(rows=rows), indent=1))
            return csha
        def build(root):
            """The stand-in completed study and the stand-in extension under root, the second naming the files of the first by hash."""
            S = root / "study"; anE = dict(an0, draws=2, extension_state="F", reference_state="E"); shaE = study(S, "E", bE, aE, dict(analysis=anE)); recs = []
            for b in bE:
                e = lambda ph, c: dict(id=c["id"], phase=ph, archive=rel(S / ph / "records" / (c["id"] + ".npz")), npz_sha256=sha(S / ph / "records" / (c["id"] + ".npz")), case=rel(S / ph / "cases" / (c["id"] + ".json")), case_file_sha256=sha(S / ph / "cases" / (c["id"] + ".json")),
                                       case_sha256=sha_obj(c), result=rel(S / ph / "results" / (c["id"] + ".json")), result_sha256=sha(S / ph / "results" / (c["id"] + ".json")))
                row = {"key": b["ic"], ba: dict(e("base", b), means=rel(S / "base" / "norm" / (b["id"] + ".json")), means_sha256=sha(S / "base" / "norm" / (b["id"] + ".json")))}
                for c in aE:
                    if c["ic"] == b["ic"]:
                        row[c["filter"]["arm"]] = dict(e("arm", c), u_mv=c["field"]["u_mv"], reference=b["id"])
                recs.append(row)
            refw = dict(state="E", mv_equivalent=bE[0]["field"]["tonic"]["mv_equivalent"], folder=rel(S), block=BLOCK, configuration=dict(file=rel(S / "config.json"), sha256=shaE), report=None,
                        phases={ph: {n: sha(S / ph / (n + ".json")) for n in ("manifest", "queue", "ledger")} for ph in PHASES}, archives=6, records=recs)
            X = root / "extension"; study(X, "F", bF, aF, dict(analysis=anE, reference=refw, specification=cfg0["specification"], late_declaration=cfg0["late_declaration"])); return X
        def run(X):
            g["NOTES"] = Path(X); g["CONFIG"] = Path(X) / "config.json"; _ADMITTED.clear()
            try:
                return report_main(sha(Path(X) / "config.json"), str(Path(X) / "report.json")), None
            except (ValueError, KeyError, FileNotFoundError) as e:
                return None, f"{type(e).__name__}: {e}"[:260]
            finally:
                g["NOTES"] = keep["NOTES"]; g["CONFIG"] = keep["CONFIG"]; _ADMITTED.clear()
        X = build(tmp / "admitted"); rep, err = run(X); out = {}
        if rep is None:
            out["admitted"] = dict(error=err, ok=False)
        else:
            E = rep["estimands"]["endpoints"]; cell = lambda root, ph, c: recompute.read_cell(str(root / ph / "records" / (c["id"] + ".npz")), sha(root / ph / "records" / (c["id"] + ".npz")))
            st_ = lambda root, bq, aq: recompute.stack([[cell(root, "base", b)] + [cell(root, "arm", c) for c in aq if c["ic"] == b["ic"]] for b in bq]); an = dict(an0, draws=2)
            r = recompute.estimands(st_(X, bF, aF), st_(tmp / "admitted" / "study", bE, aE), an["bootstrap"]["seed"], an["bootstrap"]["resamples"], arms=tuple(arms0), baseline=ba, positive=an["positive_arm"], negative=an["negative_arm"])
            dev = {k: max(rp._agree(E[k][q], v[q]) for q in ("per_key", "mean", "ci95", "standard_error")) for k, v in r["endpoints"].items()}
            out["admitted"] = dict(records=rep["records"], keys=rep["design"]["keys"], states=[rep["design"]["lowered"]["state"], rep["design"]["original"]["state"]], pairing=rep["pairing"], power_interaction_by_key=np.asarray(E["power_interaction"]["per_key"], float).tolist(),
                                   negative_log_power_lowered_by_key=np.asarray(E["negative_log_power_lowered"]["per_key"], float).tolist(), negative_log_power_original_by_key=np.asarray(E["negative_log_power_original"]["per_key"], float).tolist(),
                                   fc_row_mean_interaction_by_key=np.asarray(E["fc_row_mean_interaction"]["per_key"], float).tolist(), assessment={k: v["assessed"] for k, v in rep["estimands"]["assessment"].items()},
                                   diagnostics_rows=dict(lowered=len(rep["diagnostics"]["lowered"]), original=len(rep["diagnostics"]["original"])), tonic_input_lowered=sorted({d["tonic_input_per_s"] for d in rep["diagnostics"]["lowered"]}),
                                   tonic_input_original=sorted({d["tonic_input_per_s"] for d in rep["diagnostics"]["original"]}), largest_abs_difference_from_the_separate_recomputation=dev, bootstrap_indices_equal=bool(r["bootstrap_index_sha256"] == rep["estimands"]["bootstrap"]["index_sha256"]),
                                   report_written=(X / "report.json").is_file())
            a_ = out["admitted"]; a_["ok"] = bool(rep["records"] == dict(extension=6, original_tonic=6) and a_["states"] == ["F", "E"] and max(dev.values()) <= AGREE and a_["bootstrap_indices_equal"] and a_["report_written"] and a_["diagnostics_rows"] == dict(lowered=6, original=6)
                                                  and len(a_["tonic_input_lowered"]) == 1 and len(a_["tonic_input_original"]) == 1 and a_["tonic_input_lowered"][0] == cfg0["states"][0]["tonic_input_per_s"] and a_["tonic_input_original"][0] == cfg0["states"][0]["native_tonic_input_per_s"])
        alt = {}
        def altered(name, change, expect):
            R_ = tmp / name; X_ = build(R_); change(R_, X_); rep_, err_ = run(X_); alt[name] = dict(refused=rep_ is None, reason=err_, ok=bool(rep_ is None and err_ and expect in err_))
        def ed(path, fn):
            o = json.loads(Path(path).read_text()); fn(o); Path(path).write_text(json.dumps(o, sort_keys=True, separators=(",", ":")) if Path(path).name == "config.json" else json.dumps(o, indent=1))
        def recfg(X_, fn):
            """The configuration of the stand-in extension changed by fn, with the manifests and their hashes in the ledgers following it, so that only the content named is at fault."""
            ed(X_ / "config.json", fn); csha = sha(X_ / "config.json")
            for ph in PHASES:
                ed(X_ / ph / "manifest.json", lambda o: o.update(confirmation_config_sha256=csha)); msha = sha(X_ / ph / "manifest.json"); ed(X_ / ph / "ledger.json", lambda o: [r.update(manifest_sha=msha) for r in o["rows"] if r.get("kind") == "block_open"])
        nE = aE[1]["id"]; nF = aF[1]["id"]
        altered("an_original_tonic_archive_changed_after_the_configuration", lambda R_, X_: (R_ / "study" / "arm" / "records" / (nE + ".npz")).write_bytes((R_ / "study" / "arm" / "records" / (nE + ".npz")).read_bytes()[:-1] + b"x"), "Archive hash differs")
        altered("another_hash_for_an_original_tonic_archive", lambda R_, X_: recfg(X_, lambda o: [row[a].update(npz_sha256="0" * 64) for row in o["reference"]["records"] for a in row if a != "key" and row[a]["id"] == nE]), "is not the archive, key, state, arm and initial vector")
        altered("the_ledger_of_the_completed_study_changed_after_the_configuration", lambda R_, X_: ed(R_ / "study" / "base" / "ledger.json", lambda o: o["rows"].append(dict(kind="note"))), "ledger.json of phase base of the completed study")
        altered("an_archive_of_the_extension_changed", lambda R_, X_: (X_ / "arm" / "records" / (nF + ".npz")).write_bytes((X_ / "arm" / "records" / (nF + ".npz")).read_bytes()[:-1] + b"x"), "Archive hash differs")
        altered("a_manifest_of_the_extension_that_does_not_name_this_report", lambda R_, X_: [(ed(X_ / ph / "manifest.json", lambda o: o["sources"].pop(EXT_REPORT)), ed(X_ / ph / "ledger.json", lambda o: [r.update(manifest_sha=sha(X_ / ph / "manifest.json"), sources={k: v for k, v in r["sources"].items() if k != EXT_REPORT}) for r in o["rows"] if r.get("kind") == "block_open"])) for ph in PHASES], "do not name this report")
        altered("the_original_tonic_cells_named_in_another_key_order", lambda R_, X_: recfg(X_, lambda o: o["reference"].update(records=o["reference"]["records"][::-1])), "does not name one cell for every key and arm")
        out["altered"] = dict(alt, ok=bool(all(v["ok"] for v in alt.values()))); out["pass_"] = bool(all(v["ok"] for v in out.values())); return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def witness_main(output):
    """The evidence of the launch gate: the tests of --static, the saved records of the in-process witnesses, and both tonic states of the
    fixture through the whole report."""
    cfg = json.loads(CONFIG.read_text()); t0 = time.time(); out = header(); out["checks"], out["calculators"] = static_checks(cfg); out["checks"]["records"] = saved_records(); out["checks"]["fixture_phases"] = fixture_phases()
    out["wall_s"] = time.time() - t0; out["pass_all"] = bool(all(v["pass_"] for v in out["checks"].values()))
    try:
        import resource; out["process_peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    except Exception:
        out["process_peak_rss_gb"] = None
    Path(output).write_text(json.dumps(clean(out), indent=1)); print(json.dumps({k: v["pass_"] for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"]); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--static", action="store_true"); ap.add_argument("--witness", action="store_true"); ap.add_argument("--report"); ap.add_argument("--output")
    a = ap.parse_args()
    if a.static:
        sys.exit(0 if static_main(a.output or str(NOTES / "report_static.json"))["pass_all"] else 1)
    elif a.witness:
        sys.exit(0 if witness_main(a.output or str(NOTES / "report_witness.json"))["pass_all"] else 1)
    elif a.report and a.output:
        report_main(a.report, a.output)
    else:
        ap.error("use --static, --witness or --report <config-sha256> --output <file>")
