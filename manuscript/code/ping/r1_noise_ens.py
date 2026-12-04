"""Independent-noise ensemble (Kaiti's notes/2026-10-23_kaiti_synthesis/noise_followup.md, b1a7106; repairs per her
noise_implementation_review.md, fcf9b8e; retry budget per noise_attempt2_decision.md, d3a54f0: PING- 45 GB, SL- 40 GB).
Eight frozen-parameter records: native PING- with noise seeds 4201-4204 through the frozen block-M record path (r1_q2noisyf.record_noisyf,
native arm), and the primary first-order SL- comparator with noise seeds 5201-5204 through the frozen r1_slcal.record_main. Every
operating-point, calibration (kappa 1, offset 0), initial-state, integration, onset and observation setting is that of the reviewed
seed-4102 cases; only the PCG64 noise seed and the record identity change. No refit. Initial states: PING- starts at the reviewed
equilibrium (x0_sha, seed-independent); SL- at the reviewed projected state z0 = p^H (x0 - x*) of realization 4102, which the frozen
code keys by realization, so this driver extends r1_slcal.branch_setup's z0 table with the new seeds mapped to that state (verified by
hash). The SL native-normalization source is the reviewed seed-4102 native record for every SL seed (no paired native exists). Frozen
kernels are imported, never edited; the three runtime adaptations of r1_slcal (z0 table extension, normalization source, block name in
the archive identity) are declared in the manifest and the record metadata. The 1-ms z and 0.5-ms noise exports of r1_slcal.record_main
are verified bitwise against the scratch (acceptance) and then retired, since no new long trajectory exports are needed; set KEEP_ZDATA
to keep them.

Provenance gates: at launch and before every submission the current source and input pins, the driver and the queue must equal the
checked manifest, and the checks and the fixture must have run on those same sources; a record is accepted only when its archive
identity and archived case equal the submitted case (id, release, block, model, seed, initial state, settings) and its hashes agree
across worker result, ledger and sidecar; a duplicate launch of a release is refused. Free disk must exceed both MIN_FREE_GB and the
measured per-record transient plus MARGIN_GB before each record; one worker, model-specific RSS ceiling (selected on the shared
monitor per call and restored), two-hour block ceiling; a failed record stops submissions and preserves its scratch. `witness` exercises the refusals on saved data (no trajectory).

    ../.venv/bin/python r1_noise_ens.py check | plan | fixture | witness | run <release> | record <case> | record_fixture <case> <dir>
"""
import copy, csv, glob, json, os, re, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_q2 as q2, r1_q2isominus as qim, r1_q2noisyf as qm, r1_slcal as sl

BLOCK = "noiseens"; OUT = os.path.join(rc.NOTES, "2026-10-23_klaus_noiseens"); SCRATCH = os.path.join(rc.SCRATCH, "fit_noiseens")
FIX_DIR = os.path.join(rc.SCRATCH, "fixture_noiseens"); FIX_SCRATCH = os.path.join(rc.SCRATCH, "fit_noiseens_fixture")
SPEC = "b1a7106"; SPEC_NOTE = "notes/2026-10-23_kaiti_synthesis/noise_followup.md"; REVIEW = "notes/2026-10-23_kaiti_synthesis/noise_implementation_review.md (fcf9b8e)"
PING_SEEDS = (4201, 4202, 4203, 4204); SL_SEEDS = (5201, 5202, 5203, 5204); FROZEN_SEED = 4102; PREFIX = "q2e"
HOURS_CEILING = 2.0; RSS_CEILING_GB = dict(ping=45.0, sl=40.0); MIN_FREE_GB = 60.0; MARGIN_GB = 10.0; KEEP_ZDATA = False
DECISION = "notes/2026-10-23_kaiti_synthesis/noise_attempt2_decision.md (d3a54f0): PING- 45 GB after attempt 1 stopped at 40.3 GB in component BOLD; SL- 40 GB; one retry"
EST_S = dict(ping=620.0, sl=830.0)                 # reviewed records: 596 / 601 s (block M natives), 800 / 804 s (SL- seeds); not a new benchmark
REVIEWED = dict(ping=dict(dir=os.path.join(rc.NOTES, "2026-10-22_klaus_noisyf"), id=f"s3b_q2mnative_a1_b0.5_ell0.6_c100_seed{FROZEN_SEED}_dt0.25ms", case_sub="cases", rec_suffix=""),
                sl=dict(dir=os.path.join(rc.NOTES, "2026-10-22_klaus_slcal"), id=f"slcal_minus_seed{FROZEN_SEED}", case_sub="cases_continuation2", rec_suffix="_X1"))
KERNELS = ("r1_core.py", "r1_stage3.py", "r1_stage3b.py", "r1_q2.py", "r1_q2onset.py", "r1_q2fast.py", "r1_delay.py", "r1_q2isominus.py", "r1_q2noisyf.py", "r1_q2natc.py", "r1_t14.py", "r1_slcal.py")
PING_VARY = {"id", "seed", "variant", "id_prefix", "block", "task", "spec", "spec_notes", "release", "frozen_from", "independent_factor"}
SL_VARY = {"id", "realization", "noise_seed", "initial_state_realization", "block", "task", "spec", "spec_note", "spec_amendment", "release", "original_release", "frozen_from", "independent_factor",
           "native_normalization_source", "runtime_adaptations", "zdata_exports"}
FIX_SCHED = dict(shadow_end=40.0, ramp_end=60.0, t_total=300.0, retain=240.0, win_abs=((100.0, 200.0), (200.0, 300.0)), norm_abs=(100.0, 300.0))


def reviewed(model):
    """The reviewed seed-4102 case, worker result and archive sidecar, with the archive hash verified."""
    r = REVIEWED[model]; case = json.load(open(os.path.join(r["dir"], r["case_sub"], r["id"] + ".json"))); res = json.load(open(os.path.join(r["dir"], "results", r["id"] + ".json")))
    arc = os.path.join(r["dir"], "records", r["id"] + r["rec_suffix"] + ".npz"); side = json.load(open(arc[:-4] + ".json"))
    if rc.sha(arc) != res["npz_sha256"] or side["npz_sha256"] != res["npz_sha256"]:
        raise RuntimeError(f"reviewed archive hash changed: {arc}")
    return dict(case=case, result=res, sidecar=side, archive=os.path.relpath(arc, rc.ROOT), npz_sha256=res["npz_sha256"], case_sha256=rc.sha(os.path.join(r["dir"], r["case_sub"], r["id"] + ".json")))


def _frozen_from(model, rv):
    return dict(model=model, case=rv["case"]["id"], case_sha256=rv["case_sha256"], archive=rv["archive"], npz_sha256=rv["npz_sha256"], release=rv["case"].get("release"))


def ping_cases(sched=None, seeds=PING_SEEDS, S=None):
    """Native PING- cases from the frozen block-M case builder at the reviewed seed, cloned per new noise seed."""
    kw = {} if sched is None else dict(shadow_end=sched["shadow_end"], ramp_end=sched["ramp_end"], t_total=sched["t_total"], retain=sched["retain"], win_abs=sched["win_abs"], norm_abs=sched["norm_abs"])
    tmpl, S = qm.noisy_cases(S, arms=("native",), seeds=(FROZEN_SEED,), **kw); tmpl = tmpl[0]; rv = reviewed("ping")
    if sched is None:
        diff = sorted(k for k in set(tmpl) | set(rv["case"]) if k not in PING_VARY and json.dumps(tmpl.get(k), sort_keys=True, default=str) != json.dumps(rv["case"].get(k), sort_keys=True, default=str))
        if diff:
            raise RuntimeError(f"rebuilt block-M native case differs from the reviewed case in {diff}")
    out = []
    for sd in seeds:
        c = copy.deepcopy(tmpl); c["seed"] = sd; c["noise"]["seed"] = sd; c["id"] = tmpl["id"].replace(f"seed{FROZEN_SEED}", f"seed{sd}").replace("q2mnative", f"{PREFIX}native")
        c.update(variant=f"{PREFIX}native", id_prefix=PREFIX, block=f"fit_{BLOCK}", task="independent-noise ensemble: native PING- at the reviewed seed-4102 setting, new noise path", spec=SPEC, spec_notes=[SPEC_NOTE], release=None,
                 frozen_from=_frozen_from("ping", rv), independent_factor="noise path only: PCG64(seed) regional Wiener increments from absolute t = 0; initial state the reviewed equilibrium x0 (x0_sha), seed-independent")
        out.append(c)
    return out, S


def _sl_cal():
    cal = json.load(open(os.path.join(REVIEWED["sl"]["dir"], "calibration.json")))
    return dict(plus=dict(selected=None), minus=dict(selected=cal["minus"]["selected"])), rc.sha(os.path.join(REVIEWED["sl"]["dir"], "calibration.json"))


def sl_cases(sched=None, seeds=SL_SEEDS):
    """First-order SL- cases rebuilt by the frozen r1_slcal.production_cases at the frozen calibration, taken at realization 4102 and
    cloned per new noise seed; z0 stays that of realization 4102."""
    cal, cal_sha = _sl_cal()
    kw = {} if sched is None else dict(t_total=sched["t_total"], t_ret=sched["t_total"] - sched["retain"], win_abs=sched["win_abs"], norm_abs=sched["norm_abs"])
    tmpl = [c for c in sl.production_cases(cal, **kw) if c["realization"] == FROZEN_SEED][0]; rv = reviewed("sl")
    if sched is None:
        diff = sorted(k for k in set(tmpl) | set(rv["case"]) if k not in SL_VARY and json.dumps(tmpl.get(k), sort_keys=True, default=str) != json.dumps(rv["case"].get(k), sort_keys=True, default=str))
        if diff:
            raise RuntimeError(f"rebuilt SL- case differs from the reviewed case in {diff}")
    out = []
    for sd in seeds:
        c = copy.deepcopy(tmpl); c["id"] = f"slcal_minus_seed{sd}"; c["realization"] = sd
        c.update(noise_seed=sd, initial_state_realization=FROZEN_SEED, block=f"fit_{BLOCK}", task="independent-noise ensemble: primary first-order SL- comparator at the frozen calibration, new noise path", spec=SPEC, spec_note=SPEC_NOTE,
                 spec_amendment=f"{tmpl['spec_note']} ({tmpl['spec']}); {tmpl['spec_amendment']}", release=None, held_out=True, calibration_sha256=cal_sha, frozen_from=_frozen_from("sl", rv),
                 independent_factor="noise path only: PCG64(realization) regional Wiener increments from absolute t = 0 through pb_i and the 5-Hz filtered direct drive; z0 = p^H (x0 - x*) of realization 4102 (z0_sha)",
                 native_normalization_source=f"reviewed block-M native seed{FROZEN_SEED} record for every SL seed (r1_slcal.native_mu adapted; no paired native record exists)",
                 runtime_adaptations=["r1_slcal.branch_setup: z0 table extended with the new seeds mapped to z0[4102] (hash-verified)", f"r1_slcal.native_mu: M_NATIVE({FROZEN_SEED}) for the minus branch", f"r1_slcal.BLOCK = '{BLOCK}' (archive identity block fit_{BLOCK})"],
                 zdata_exports=("kept" if KEEP_ZDATA else "verified bitwise against the scratch (acceptance), hashes recorded, then retired: no new long trajectory exports (spec)"))
        out.append(c)
    return out


def all_cases(sched=None, ping_seeds=PING_SEEDS, sl_seeds=SL_SEEDS):
    """Queue order alternates the models so that a deadline stop leaves balanced partial ensembles."""
    P, _ = ping_cases(sched, ping_seeds); L = sl_cases(sched, sl_seeds); out = []
    for i in range(max(len(P), len(L))):
        out += ([dict(P[i], model="ping")] if i < len(P) else []) + ([dict(L[i], model="sl")] if i < len(L) else [])
    return out


def case_seed(c):
    return c["seed"] if c["model"] == "ping" else c["noise_seed"]


# ------------------------------------------------------------------ worker ------------------------------------------------------------
def patch_sl():
    """Runtime adaptations of the frozen r1_slcal module for the ensemble worker (declared in every SL case)."""
    orig = sl.branch_setup
    def branch_setup_ens(branch, S=None):
        B = orig(branch, S)
        if branch == "minus":
            for sd in SL_SEEDS:
                B["z0"][sd] = B["z0"][FROZEN_SEED].copy()
        return B
    def native_mu_ens(case):
        path = sl.N_NATIVE(case["realization"]) if case["branch"] == "plus" else sl.M_NATIVE(FROZEN_SEED)
        z = np.load(path); return np.where(np.asarray(z["bold_status"]) == 0, np.asarray(z["bold_mu"], float), np.nan), os.path.relpath(path, rc.ROOT), rc.sha(path)
    sl.branch_setup = branch_setup_ens; sl.native_mu = native_mu_ens; sl.BLOCK = BLOCK


def record(case_path, out_dir=None, scratch_root=None):
    out_dir = out_dir or OUT; scratch_root = scratch_root or SCRATCH; c = json.load(open(case_path))
    if c["model"] == "ping":
        return qm.record_noisyf(case_path, out_dir=out_dir, scratch_root=scratch_root)
    patch_sl(); res = sl.record_main(case_path, out_dir=out_dir, scratch_root=scratch_root)
    if res.get("status") == "ok" and res.get("acceptance", {}).get("pass") and not KEEP_ZDATA:
        zd = res["zdata"]; retired = []
        for k, hk in (("z_1ms", "z_1ms_sha256"), ("xi", "xi_sha256")):
            if zd.get(k):
                p = os.path.join(rc.ROOT, zd[k])
                if os.path.exists(p):
                    retired.append(dict(path=zd[k], bytes=os.path.getsize(p), sha256=zd[hk])); os.remove(p)
        res["zdata_retired"] = dict(after="acceptance (saved_zdata_verified bitwise against the scratch)", files=retired, when=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
        json.dump(res, open(os.path.join(out_dir, "results", c["id"] + ".json"), "w"), indent=1, default=str)
    return res


# ------------------------------------------------------------------ provenance ----------------------------------------------------------
def _pins():
    p = s3b.pins()
    for nm in KERNELS + ("r1_noise_ens.py", "r1_noise_ens_report.py"):
        p[f"manuscript/code/ping/{nm}"] = rc.sha(os.path.join(HERE, nm))
    for m in ("ping", "sl"):
        r = REVIEWED[m]; p[os.path.relpath(os.path.join(r["dir"], r["case_sub"], r["id"] + ".json"), rc.ROOT)] = rc.sha(os.path.join(r["dir"], r["case_sub"], r["id"] + ".json"))
    p[os.path.relpath(os.path.join(REVIEWED["sl"]["dir"], "calibration.json"), rc.ROOT)] = rc.sha(os.path.join(REVIEWED["sl"]["dir"], "calibration.json"))
    p[os.path.relpath(os.path.join(REVIEWED["sl"]["dir"], "inputs", "lam_minus.npy"), rc.ROOT)] = rc.sha(os.path.join(REVIEWED["sl"]["dir"], "inputs", "lam_minus.npy"))
    p[os.path.relpath(sl.M_NATIVE(FROZEN_SEED), rc.ROOT)] = rc.sha(sl.M_NATIVE(FROZEN_SEED))
    return p


def pin_problems(expected, current=None):
    current = _pins() if current is None else current
    return [f"pin changed: {k}" for k in expected if current.get(k) != expected[k]] + [f"unpinned source: {k}" for k in current if k not in expected]


def launch_problems(man, cases, queue_path, pins_now=None):
    """Current sources, inputs, driver and queue against the checked manifest, and the checks and fixture bound to the same sources."""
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


def duplicate_launch(ledger_rows, release):
    return any(r.get("kind") == "block_open" and r.get("release") == release for r in ledger_rows)


def scratch_left(cid, root):
    return sorted(glob.glob(os.path.join(root, cid + "_*")))


def verify_record(c, res, out_dir, code, breach):
    """Acceptance of one record: worker status and ceilings, hashes equal across worker result and sidecar, archive identity and the
    archived case equal the submitted case (id, release, block, model, seed, initial state, settings), model-specific acceptance."""
    ping = c["model"] == "ping"; arc = os.path.join(rc.ROOT, res.get("archive", "missing")) if not ping else os.path.join(out_dir, "records", c["id"] + ".npz"); pr = []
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
    exp = dict(case=c["id"], release=c["release"], block=f"fit_{BLOCK}", x0_sha=(c["x0_sha"] if ping else c["z0_sha"]), chart_sha=(None if ping else c["coeff_sha"]), setting=None, variant=c["variant"], W_sha=c["W_sha"])
    ident = side.get("identity", {}); pr += [f"identity {k}: archived {ident.get(k)!r}, submitted {v!r}" for k, v in exp.items() if ident.get(k) != v]
    mc = side.get("meta", {}).get("case"); sub = json.loads(json.dumps(c, default=str))
    if mc != sub:
        pr.append("archived case differs from the submitted case in " + str(sorted(k for k in set(mc or {}) | set(sub) if (mc or {}).get(k) != sub.get(k))))
    if ping:
        if not (mc and mc.get("seed") == c["seed"] == mc.get("noise", {}).get("seed") and mc.get("filter", {}).get("arm") == "native" and mc.get("variant") == f"{PREFIX}native"):
            pr.append("PING model, seed or arm differs")
        if not res.get("component_bold_closure", {}).get("pass"):
            pr.append("component BOLD closure failed")
        if not res.get("retention", {}).get("retired"):
            pr.append("scratch not retired")
    else:
        if not (mc and mc.get("branch") == "minus" and mc.get("realization") == c["noise_seed"] == mc.get("noise_seed") and mc.get("initial_state_realization") == FROZEN_SEED and mc.get("z0_sha") == c["z0_sha"]):
            pr.append("SL branch, seed or initial state differs")
        if not res.get("acceptance", {}).get("pass"):
            pr.append("SL acceptance failed")
    return not pr, os.path.relpath(arc, rc.ROOT), pr


# ------------------------------------------------------------------ checks, plan, fixture, witness, run ----------------------------
def requirements():
    """Measured per-record scratch and transient export sizes of the reviewed records (GB), the launch gates and the cost estimate."""
    rp, rl = reviewed("ping")["result"], reviewed("sl")["result"]; N = 82; n1 = rc.steps(sl.T_TOTAL - sl.T_RET0, s3b.DT)
    zdata_gb = (N * (n1 // rc.steps(rc.STORE_Z, s3b.DT)) * 16 + N * (n1 // rc.steps(rc.STORE_R, s3b.DT)) * 8) / 1e9
    req = dict(ping=dict(scratch_gb=rp["scratch_bytes"] / 1e9, archive_gb=rp["archive_bytes"] / 1e9, transient_gb=rp["scratch_bytes"] / 1e9, rss_gb=rp["peak_rss_bytes"] / 1e9, wall_s=rp["wall_s"]),
               sl=dict(scratch_gb=rl["disk"]["scratch_gb"], zdata_gb=zdata_gb, transient_gb=rl["disk"]["scratch_gb"] + zdata_gb, rss_gb=rl["peak_rss_bytes"] / 1e9, wall_s=rl["wall_s"]))
    for m in req:
        req[m]["free_gb_required"] = max(MIN_FREE_GB, req[m]["transient_gb"] + MARGIN_GB); req[m]["est_s"] = EST_S[m]
    for m in req:
        req[m]["rss_ceiling_gb"] = RSS_CEILING_GB[m]
    req["block_est_s"] = 4 * EST_S["ping"] + 4 * EST_S["sl"]; req["block_ceiling_s"] = HOURS_CEILING * 3600.0; req["rss_ceiling_gb"] = dict(RSS_CEILING_GB); req["decision"] = DECISION
    return req


def identifiers_unused():
    """The new seeds appear in no run-registry row, record, case or scratch file name, nor as a seed in any case file of notes/."""
    seeds = [str(s) for s in PING_SEEDS + SL_SEEDS]; hits = []
    for csvp in glob.glob(os.path.join(rc.NOTES, "2026-10-19_klaus_registry", "*.csv")):
        for row in csv.DictReader(open(csvp)):
            for k, v in row.items():
                if v in seeds and ("seed" in (k or "").lower() or "id" == (k or "").lower()):
                    hits.append(f"{os.path.basename(csvp)}: {k}={v}")
    pat = re.compile(r"seed(" + "|".join(seeds) + r")\b")
    own = tuple(os.path.abspath(p) for p in (OUT, FIX_DIR, FIX_SCRATCH, SCRATCH)) + tuple(os.path.abspath(p) for p in glob.glob(os.path.join(rc.SCRATCH, "fit_noiseens_attempt*")) + glob.glob(os.path.join(rc.SCRATCH, "fixture_noiseens_*")))
    for root in (rc.NOTES, rc.SCRATCH):
        for dp, dn, fn in os.walk(root):
            if os.path.abspath(dp).startswith(own):                                                            # this block's own folders, preserved attempts and fixtures
                continue
            hits += [os.path.relpath(os.path.join(dp, f), rc.ROOT) for f in fn if pat.search(f)]
    for cp in glob.glob(os.path.join(rc.NOTES, "*", "cases*", "*.json")):
        if os.path.abspath(cp).startswith(os.path.abspath(OUT)):
            continue
        try:
            c = json.load(open(cp))
        except Exception:
            continue
        if str(c.get("seed")) in seeds or str(c.get("realization")) in seeds or str((c.get("noise") or {}).get("seed")) in seeds:
            hits.append(os.path.relpath(cp, rc.ROOT))
    return dict(seeds=seeds, hits=hits, excluded_own=[os.path.relpath(p, rc.ROOT) for p in own], pass_=not hits)


def checks_main():
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, spec_note=SPEC_NOTE, review=REVIEW, checks={}); N = 82
    out["checks"]["identifiers_unused"] = identifiers_unused()
    # frozen kernels: current hashes equal the pins recorded in both reviewed archives (for every pinned file that still exists)
    cur = _pins(); rows = {}
    for m in ("ping", "sl"):
        pins = reviewed(m)["sidecar"]["meta"]["pins"]; diff = sorted(k for k in pins if k in cur and cur[k] != pins[k]); rows[m] = dict(compared=len([k for k in pins if k in cur]), differ=diff)
    out["checks"]["frozen_kernels"] = dict(rows, pass_=all(not r["differ"] for r in rows.values()))
    # cases rebuild frozen and differ from the reviewed case only in the declared keys
    cases = all_cases(); P = [c for c in cases if c["model"] == "ping"]; L = [c for c in cases if c["model"] == "sl"]; rvp, rvl = reviewed("ping"), reviewed("sl")
    frozen_p = ("x0_sha", "p_sha", "setting", "setting_npz_sha256", "G", "alpha", "beta", "beta_over_H", "ell", "mu", "dt", "T", "m", "windows", "norm", "onset", "filter", "W_sha", "observation", "I")
    frozen_l = ("kappa", "offset_hz", "G_ref", "lam_file", "lam_sha", "coeff_sha", "z0_sha", "W_sha", "dt", "T", "windows", "norm", "t_retain0", "sigma_input", "lineage", "model_class", "variant", "calibration_realization")
    same_p = [all(json.dumps(c[k], sort_keys=True) == json.dumps(rvp["case"][k], sort_keys=True) for k in frozen_p) and c["seed"] == c["noise"]["seed"] and {k: v for k, v in c["noise"].items() if k != "seed"} == {k: v for k, v in rvp["case"]["noise"].items() if k != "seed"} for c in P]
    same_l = [all(json.dumps(c[k], sort_keys=True) == json.dumps(rvl["case"][k], sort_keys=True) for k in frozen_l) and c["realization"] == c["noise_seed"] and c["initial_state_realization"] == FROZEN_SEED for c in L]
    out["checks"]["cases_frozen"] = dict(ping_ids=[c["id"] for c in P], sl_ids=[c["id"] for c in L], ping_frozen=same_p, sl_frozen=same_l, seeds_disjoint=bool(not set(PING_SEEDS) & set(SL_SEEDS) and not {FROZEN_SEED, 4101} & set(PING_SEEDS + SL_SEEDS)),
                                         pass_=bool(len(P) == 4 and len(L) == 4 and all(same_p) and all(same_l) and not set(PING_SEEDS) & set(SL_SEEDS)))
    # noise paths: pairwise distinct generators (first 4096 draws) across the reviewed and new seeds
    keys = (4101, FROZEN_SEED) + PING_SEEDS + SL_SEEDS; draws = {k: rc.noise_stream(k, N).standard_normal(4096) for k in keys}
    distinct = all(not np.array_equal(draws[a], draws[b]) for i, a in enumerate(keys) for b in keys[i + 1:])
    out["checks"]["noise_paths_distinct"] = dict(seeds=list(keys), pass_=bool(distinct))
    # SL initial state: the extended z0 table maps every new seed to z0[4102], whose hash is the reviewed z0_sha; the PING equilibrium hash is the reviewed x0_sha
    patch_sl(); B = sl.branch_setup("minus"); z0 = B["z0"]
    zs = dict(z0_sha_4102=s3.sha_arr(z0[FROZEN_SEED]), reviewed_z0_sha=rvl["case"]["z0_sha"], new_equal_4102=[bool(np.array_equal(z0[sd], z0[FROZEN_SEED])) for sd in SL_SEEDS], z0_4101_equals_4102=bool(np.array_equal(z0[4101], z0[FROZEN_SEED])))
    S = s3.setup(); st = qim.setting(S, rvp["case"]); x0 = st["x"].reshape(N, 10)
    zs.update(x0_sha=s3.sha_arr(x0), reviewed_x0_sha=rvp["case"]["x0_sha"], native_mu_source=sl.native_mu(L[0])[1])
    zs["pass_"] = bool(zs["z0_sha_4102"] == zs["reviewed_z0_sha"] and all(zs["new_equal_4102"]) and zs["x0_sha"] == zs["reviewed_x0_sha"] and zs["native_mu_source"] == rvl["result"]["native_normalization"]["source"])
    out["checks"]["initial_states_fixed"] = zs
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
    man = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, spec_note=SPEC_NOTE, review=REVIEW, driver="manuscript/code/ping/r1_noise_ens.py", driver_sha256=rc.sha(os.path.abspath(__file__)), pins=_pins(),
               queue_sha256=rc.sha(qp), ids=[c["id"] for c in cases], declared=[dict(id=c["id"], model=c["model"], seed=case_seed(c)) for c in cases], block=f"fit_{BLOCK}",
               frozen_from={m: _frozen_from(m, reviewed(m)) for m in ("ping", "sl")}, requirements=requirements(), keep_zdata=KEEP_ZDATA, runtime_adaptations=cases[1]["runtime_adaptations"],
               gates=dict(provenance="current pins, driver and queue equal this manifest, checks and fixture ran on these pins (checked at launch and before each submission)", checks="checks.json pass_all", fixture="fixture.json pass_all",
                          acceptance="archive identity and archived case equal the submitted case; hashes agree across worker result, ledger and sidecar; model acceptance (closure/retention, SL acceptance)",
                          free_disk=f"above max({MIN_FREE_GB} GB, measured transient + {MARGIN_GB} GB) before each record", rss=f"one worker; monitor ceiling per model {RSS_CEILING_GB} GB (r1_slcal._monitored with the model's ceiling selected and restored per call); {DECISION}",
                          block=f"{HOURS_CEILING} h; a record is not started when its estimate exceeds the remaining time", duplicate="a release already opened in the ledger is refused", failure="stops submissions, scratch preserved"))
    json.dump(man, open(os.path.join(OUT, "manifest.json"), "w"), indent=1, default=float)
    for c in cases:
        print(c["model"], c["id"], case_seed(c))
    print("manifest", os.path.relpath(os.path.join(OUT, "manifest.json"), rc.ROOT), "pins", len(man["pins"])); return man


def monitored(cmd, deadline, logf, model):
    """r1_slcal._monitored enforces r1_slcal.RSS_CEILING_GB; select this model's ceiling for the call and restore the module's value
    afterwards, also on an exception. Returns (returncode, rss_max_gb, breach, ceiling_gb)."""
    prev = sl.RSS_CEILING_GB; sl.RSS_CEILING_GB = float(RSS_CEILING_GB[model])
    try:
        code, rss_max, breach = sl._monitored(cmd, deadline, logf)
    finally:
        sl.RSS_CEILING_GB = prev
    return code, rss_max, breach, float(RSS_CEILING_GB[model])


def _run_record(cp, out_dir, deadline, logf, model):
    fixture = out_dir != OUT
    return monitored([sys.executable, os.path.abspath(__file__), "record_fixture" if fixture else "record", cp] + ([out_dir] if fixture else []), deadline, logf, model)


def fixture_main():
    """Compressed records outside the project (shadow 40 s, ramp 40-60 s, total 300 s, retained 240 s, windows [100, 200) and [200, 300) s):
    the reviewed seed 4102 and the first new seed of each model, one process per record under the RSS monitor, through the production
    acceptance (verify_record). Verifies, per model, that the new-seed record equals the 4102 record in initial state and parameters and
    differs in the direct-noise BOLD component, that closure and acceptance pass, and that the worker's scratch root holds nothing of the
    record afterwards. Records the pins of the sources it ran on."""
    os.makedirs(os.path.join(FIX_DIR, "cases"), exist_ok=True); rows = []; recs = {}; pins = _pins()
    cases = all_cases(FIX_SCHED, ping_seeds=(FROZEN_SEED, PING_SEEDS[0]), sl_seeds=(FROZEN_SEED, SL_SEEDS[0]))
    for c in cases:
        if c["model"] == "sl" and c["realization"] == FROZEN_SEED:
            c.update(noise_seed=FROZEN_SEED)
        c["release"] = "fixture"; cp = os.path.join(FIX_DIR, "cases", c["id"] + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str); t0 = time.time(); free0 = s3b.free_gb()
        logf = open(os.path.join(FIX_DIR, c["id"] + ".out"), "w"); code, rss, breach, ceil = _run_record(cp, FIX_DIR, time.time() + 3600.0, logf, c["model"]); logf.close()
        rp = os.path.join(FIX_DIR, "results", c["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"exit {code}")
        ok, arc, pr = verify_record(c, res, FIX_DIR, code, breach); left = scratch_left(c["id"], FIX_SCRATCH); ok = ok and not left; recs[(c["model"], case_seed(c) if c["model"] == "ping" else c["noise_seed"])] = (os.path.join(rc.ROOT, arc) if ok else None)
        rows.append(dict(model=c["model"], id=c["id"], seed=(case_seed(c) if c["model"] == "ping" else c["noise_seed"]), ok=ok, problems=pr, exit_code=code, breach=breach, rss_monitor_max_gb=rss, rss_ceiling_gb=ceil, monitor_wall_s=time.time() - t0, free_drop_gb=free0 - s3b.free_gb(),
                         scratch_root=FIX_SCRATCH, scratch_left=left, **{k: res.get(k) for k in ("status", "error", "wall_s", "run_s", "peak_rss_bytes", "component_bold_closure", "acceptance", "retention", "zdata_retired", "physical")}))
        if not ok:
            rows[-1]["traceback"] = (res.get("traceback") or "")[-3000:]; break
    wit = {}
    for m, new in (("ping", PING_SEEDS[0]), ("sl", SL_SEEDS[0])):
        a, b = recs.get((m, FROZEN_SEED)), recs.get((m, new))
        if a and b:
            A, B_ = np.load(a), np.load(b); ja, jb = json.load(open(a[:-4] + ".json")), json.load(open(b[:-4] + ".json"))
            ca, cb = ja["meta"]["case"], jb["meta"]["case"]; idk = "x0_sha" if m == "ping" else "z0_sha"
            wit[m] = dict(initial_state_equal=bool(ca[idk] == cb[idk]), direct_noise_component_differs=bool(not np.array_equal(A["bold_component_coef"][2], B_["bold_component_coef"][2])),
                          bold_coef_differs=bool(not np.array_equal(A["coef"][2], B_["coef"][2])), closure_a=ja["meta"]["component_bold_closure"]["pass"], closure_b=jb["meta"]["component_bold_closure"]["pass"],
                          pins_equal=bool(ja["meta"]["pins"] == jb["meta"]["pins"]), identity_block=jb["identity"]["block"])
            if m == "sl":
                wit[m]["native_normalization_source"] = [json.load(open(os.path.join(FIX_DIR, "results", f"slcal_minus_seed{s}.json")))["native_normalization"]["source"] for s in (FROZEN_SEED, new)]
                wit[m]["lam_equal"] = bool(np.array_equal(A["lam"], B_["lam"]))
            wit[m]["pass_"] = bool(wit[m]["initial_state_equal"] and wit[m]["direct_noise_component_differs"] and wit[m]["bold_coef_differs"] and wit[m]["closure_a"] and wit[m]["closure_b"] and wit[m]["pins_equal"])
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, review=REVIEW, schedule=FIX_SCHED, fixture_dir=os.path.relpath(FIX_DIR, rc.ROOT), scratch_root=os.path.relpath(FIX_SCRATCH, rc.ROOT),
               note="compressed implementation fixture outside the project, not a result", pins=pins, driver_sha256=rc.sha(os.path.abspath(__file__)), rows=rows, witnesses=wit,
               pass_all=bool(all(r["ok"] for r in rows) and len(rows) == 4 and all(w.get("pass_") for w in wit.values()) and len(wit) == 2))
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(os.path.join(OUT, "fixture.json"), "w"), indent=1, default=float)
    for r in rows:
        print(r["model"], r["seed"], r["ok"], r["problems"], "rss", round(r["rss_monitor_max_gb"], 2), "wall", round(r.get("wall_s") or 0), "free drop", round(r["free_drop_gb"], 2), "closure", (r.get("component_bold_closure") or {}).get("pass"), "accept", (r.get("acceptance") or {}).get("pass"), "scratch left", r["scratch_left"])
    print("witnesses", json.dumps(wit, indent=1, default=str)); print("pass_all", out["pass_all"]); return out


def witness_main():
    """Refusal witnesses on saved data, no trajectory: a changed source pin, a wrong release, case or seed on the saved fixture records,
    a duplicate launch, and a scratch sentinel in the fixture worker's scratch root. Every expectation must hold."""
    man = json.load(open(os.path.join(OUT, "manifest.json"))); qp = os.path.join(OUT, "queue.json"); cases = json.load(open(qp))["queue"]; out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), review=REVIEW)
    pins_now = _pins(); clean = launch_problems(man, cases, qp, pins_now); out["launch_state"] = dict(problems=clean, pass_=not clean)
    tam = copy.deepcopy(man); tam["pins"]["manuscript/code/ping/r1_slcal.py"] = "0" * 64; bad = launch_problems(tam, cases, qp, pins_now); out["changed_source_pin"] = dict(problems=bad, pass_=any(p.startswith("pin changed") for p in bad))
    tam = copy.deepcopy(man); tam["driver_sha256"] = "0" * 64; bad = launch_problems(tam, cases, qp, pins_now); out["changed_driver"] = dict(problems=bad, pass_="driver differs from the manifest" in bad)
    cur = dict(pins_now); cur["manuscript/code/ping/extra_source.py"] = "1" * 64; bad = launch_problems(man, cases, qp, cur); out["unpinned_source"] = dict(problems=bad, pass_=any(p.startswith("unpinned source") for p in bad))
    rec = {}
    for cid in (f"s3b_{PREFIX}native_a1_b0.5_ell0.6_c100_seed{PING_SEEDS[0]}_dt0.25ms", f"slcal_minus_seed{SL_SEEDS[0]}"):
        c = json.load(open(os.path.join(FIX_DIR, "cases", cid + ".json"))); res = json.load(open(os.path.join(FIX_DIR, "results", cid + ".json"))); ping = c["model"] == "ping"
        ok0, _, pr0 = verify_record(c, res, FIX_DIR, 0, None)
        variants = {"wrong_release": dict(c, release="incorrect-release-witness"), "wrong_case_id": dict(c, id=cid.replace(str(case_seed(c) if ping else c["noise_seed"]), "9999")),
                    "wrong_seed": (dict(c, seed=9999, noise=dict(c["noise"], seed=9999)) if ping else dict(c, noise_seed=9999, realization=9999)),
                    "wrong_initial_state": (dict(c, x0_sha="0" * 64) if ping else dict(c, z0_sha="0" * 64)), "wrong_block_settings": dict(c, windows=[[0.0, 1.0], [1.0, 2.0]])}
        rows = {k: verify_record(v, res, FIX_DIR, 0, None) for k, v in variants.items()}
        rec[cid] = dict(saved_record_accepted=ok0, problems=pr0, refusals={k: dict(refused=not r[0], problems=r[2]) for k, r in rows.items()}, pass_=bool(ok0 and all(not r[0] for r in rows.values())))
    out["record_identity"] = rec
    led = [dict(kind="block_open", release="witness-release")]; out["duplicate_launch"] = dict(same_release_refused=duplicate_launch(led, "witness-release"), other_release_allowed=not duplicate_launch(led, "other-release"))
    out["duplicate_launch"]["pass_"] = bool(out["duplicate_launch"]["same_release_refused"] and out["duplicate_launch"]["other_release_allowed"])
    os.makedirs(FIX_SCRATCH, exist_ok=True); cid = f"slcal_minus_seed{SL_SEEDS[0]}"; sent = os.path.join(FIX_SCRATCH, cid + "_sentinel.dat"); before = scratch_left(cid, FIX_SCRATCH)
    open(sent, "wb").write(b"sentinel"); during = scratch_left(cid, FIX_SCRATCH); os.remove(sent); after = scratch_left(cid, FIX_SCRATCH)
    out["scratch_sentinel"] = dict(root=os.path.relpath(FIX_SCRATCH, rc.ROOT), before=before, detected=[os.path.relpath(p, rc.ROOT) for p in during], after=after, pass_=bool(not before and during == [sent] and not after))
    # monitor: model-specific ceiling selected during the call and restored afterwards (also on an exception); termination above the ceiling and at the deadline, on small probe processes
    seen = {}; orig = sl._monitored
    def probe(cmd, deadline, logf):
        seen[len(seen)] = sl.RSS_CEILING_GB; return 0, 0.0, None
    sl._monitored = probe
    try:
        before_c = sl.RSS_CEILING_GB; _ = monitored(["true"], time.time() + 5, None, "ping"); _ = monitored(["true"], time.time() + 5, None, "sl"); mid = sl.RSS_CEILING_GB
        sl._monitored = lambda cmd, deadline, logf: (_ for _ in ()).throw(RuntimeError("probe"))
        try:
            monitored(["true"], time.time() + 5, None, "ping"); raised = False
        except RuntimeError:
            raised = True
        after_exc = sl.RSS_CEILING_GB
    finally:
        sl._monitored = orig
    mon = dict(selected=dict(ping=seen.get(0), sl=seen.get(1)), expected=dict(RSS_CEILING_GB), restored_after_calls=bool(mid == before_c), exception_propagated=raised, restored_after_exception=bool(after_exc == before_c))
    prev = sl.RSS_CEILING_GB
    try:
        RSS_CEILING_GB["probe"] = 0.05; logf = open(os.devnull, "w")
        code, rss, breach, ceil = monitored([sys.executable, "-c", "import time; x = bytearray(400_000_000); time.sleep(20)"], time.time() + 60, logf, "probe"); mon["limit_stop"] = dict(breach=breach, rss_gb=rss, ceiling_gb=ceil, code=code, pass_=bool(breach and "above the ceiling" in breach and code != 0))
        RSS_CEILING_GB["probe"] = 40.0
        code, rss, breach, ceil = monitored([sys.executable, "-c", "import time; time.sleep(20)"], time.time() + 2, logf, "probe"); mon["deadline_stop"] = dict(breach=breach, code=code, pass_=bool(breach and "deadline" in breach and code != 0)); logf.close()
    finally:
        RSS_CEILING_GB.pop("probe", None); sl.RSS_CEILING_GB = prev
    mon["pass_"] = bool(mon["selected"] == mon["expected"] and mon["restored_after_calls"] and mon["exception_propagated"] and mon["restored_after_exception"] and mon["limit_stop"]["pass_"] and mon["deadline_stop"]["pass_"] and sl.RSS_CEILING_GB == before_c)
    out["monitor"] = mon
    out["pass_all"] = bool(all(v.get("pass_") for v in out.values() if isinstance(v, dict) and "pass_" in v) and all(v["pass_"] for v in rec.values()))
    json.dump(out, open(os.path.join(OUT, "witnesses.json"), "w"), indent=1, default=str)
    print(json.dumps({k: (v.get("pass_") if isinstance(v, dict) and "pass_" in v else ({kk: vv["pass_"] for kk, vv in v.items()} if k == "record_identity" else v)) for k, v in out.items() if k not in ("created", "review")}, indent=1)); print("pass_all", out["pass_all"]); return out


def run_main(release):
    """Provenance gates (manifest pins, driver, queue, checks and fixture on the same sources), duplicate launch refused; one worker,
    alternating models, per-record disk and time gates, RSS monitor, pins rechecked before each submission; acceptance by verify_record;
    stop on the first failure with scratch preserved."""
    man = json.load(open(os.path.join(OUT, "manifest.json"))); qp = os.path.join(OUT, "queue.json"); cases = json.load(open(qp))["queue"]
    bad = launch_problems(man, cases, qp)
    if bad:
        raise RuntimeError("launch refused: " + "; ".join(bad))
    lp = os.path.join(OUT, "ledger.json")
    if os.path.exists(lp) and duplicate_launch(json.load(open(lp))["rows"], release):
        raise RuntimeError("duplicate launch refused")
    req = man["requirements"]; ledger = rs.Ledger(lp); t0 = time.time(); deadline = t0 + HOURS_CEILING * 3600.0
    for d in ("cases", "logs"):
        os.makedirs(os.path.join(OUT, d), exist_ok=True)
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=release, spec=SPEC, review=REVIEW, decision=DECISION, t0=t0, t_end=deadline, workers=1, rss_ceiling_gb=dict(RSS_CEILING_GB), manifest_sha=rc.sha(os.path.join(OUT, "manifest.json")), pins=man["pins"],
               queue_sha=rc.sha(qp), checks_sha=rc.sha(os.path.join(OUT, "checks.json")), fixture_sha=rc.sha(os.path.join(OUT, "fixture.json")), witnesses_sha=(rc.sha(os.path.join(OUT, "witnesses.json")) if os.path.exists(os.path.join(OUT, "witnesses.json")) else None),
               git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), free_gb=s3b.free_gb(), requirements=req)
    stop = None
    for c in cases:
        c = dict(c, release=release); cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if os.path.exists(cp) and json.dumps(json.load(open(cp)), sort_keys=True, default=str) != json.dumps(json.loads(json.dumps(c, default=str)), sort_keys=True):
            raise RuntimeError(f"existing case file differs: {cp}")
        json.dump(c, open(cp, "w"), indent=1, default=str); need = req[c["model"]]["free_gb_required"]; free = s3b.free_gb(); pins_bad = pin_problems(man["pins"])
        reason = stop or (("sources changed during the block: " + "; ".join(pins_bad)) if pins_bad else None) or ("deadline: estimate exceeds the remaining time" if time.time() + EST_S[c["model"]] > deadline else None) or (f"free disk {free:.1f} GB below the {need:.1f} GB gate" if free < need else None)
        if reason:
            ledger.add(kind="job_skipped", job=c["id"], reason=reason); stop = stop or reason; continue
        logf = open(os.path.join(OUT, "logs", c["id"] + ".log"), "w"); ts = time.time(); ledger.add(kind="job_start", job=c["id"], model=c["model"], seed=case_seed(c), t0=ts, free_gb=free, case_sha=rc.sha(cp), rss_ceiling_gb=RSS_CEILING_GB[c["model"]])
        code, rss_max, breach, ceil = _run_record(cp, OUT, deadline, logf, c["model"]); logf.close()
        rp = os.path.join(OUT, "results", c["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"exit {code}")
        ok, arc, pr = verify_record(c, res, OUT, code, breach)
        ledger.add(kind="job_done" if ok else "job_failed", job=c["id"], model=c["model"], seed=case_seed(c), release=release, wall_s=time.time() - ts, exit_code=code, rss_monitor_max_gb=rss_max, rss_ceiling_gb=ceil, error=breach or res.get("error"), problems=pr,
                   archive=arc, npz_sha256=res.get("npz_sha256"), acceptance=res.get("acceptance"), closure=(res.get("component_bold_closure") or {}).get("pass"), retention=res.get("retention"), zdata_retired=res.get("zdata_retired"),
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
        r = record(sys.argv[2]); sys.exit(0 if r["status"] == "ok" else 1)
    elif cmd == "record_fixture":
        r = record(sys.argv[2], out_dir=sys.argv[3], scratch_root=FIX_SCRATCH); sys.exit(0 if r["status"] == "ok" else 1)
    else:
        raise SystemExit(__doc__)
