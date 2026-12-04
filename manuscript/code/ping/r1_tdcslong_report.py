"""Analysis-only admission and report for the PING+ long records (r1_tdcslong.py). No simulation driver is imported or executed; the model
constants come from nodes.py. Specification: Kaiti's CONTINUATION_PROTOCOL.md and long_design_review.md; the declared configuration is
notes/2026-11-28_klaus_tdcslong/confirmation_config.json, identified by its SHA-256.

Admission of a phase (admit_phase). Before any record of a phase is read as data, the phase is bound to its release: the manifest is a
production manifest of this block and phase, planned under the configuration of the given SHA-256, and pins this script; its queue file
has the hash it names; the queue is the list of cases that the configuration declares (for the baselines by the hash of each complete
case, for the arms by identifier, key, state, arm, field and reference, and by equality with their baseline case in everything that
does not distinguish an arm); every submitted case is its queue case under the release of the ledger; the ledger holds blocks of one
release only, each opened under the manifest's hash, queue hash, worker pins and sources and closed by its block_done, the last
without a stop. The ledger is read in order (attempt_lineage): every other row lies inside an attempt, and a record is accepted by a
job_start and a job_done inside one attempt, both naming the number of that attempt, the job_start with the hash of the submitted
case; a stopped attempt followed by a resume that accepts the remaining records is such a history. There is one job_done row for
every record of the queue and none for another. The two phases must carry the same worker pins.

Admission of a record (admit_record). A record enters as one complete accepted trajectory: result ok with every witness, archive hash equal
in file, result and sidecar, archived case equal to the submitted case, worker pins equal to those of the phase manifest (without a
manifest: every pinned source on disk at the hash that the archive names), a continuation record whose genesis carries those pins, that
holds every planned interval to the end and whose numerical fingerprint is recomputed here, a ledger row that names the same archive,
continuation record, means and export with exit code 0, ten window covariances, the declared tonic increment recomputed from nodes.py,
and its normalization: a baseline's pinned means, or an arm's reference means equal to the pinned means of the baseline of its state and
key with the same shadow chain. Attempts and resumed intervals are counted in the lineage and never as replicates; a second record of
one identifier is refused. The design (design) holds exactly the declared cells, each with the tonic state, the polarization and the
initial vector that the configuration declares, and each arm on the archive and the pinned means of the admitted baseline of its cell.

Estimands (estimands), written here from the protocol and independent of the reference calculator
notes/2026-11-28_kaiti_tdcs_state/confirmation_estimands.py, which the witness calls only to compare:
    trajectory covariance   arithmetic mean of the ten window covariances; FC is that mean divided by the square roots of its diagonal
    trajectory power        arithmetic mean of the ten window powers; effect = natural log of the ratio to the baseline of the same state and key
    primary power           negative-arm effect at the target, deeper state minus current state, per key
    primary FC              positive arm minus negative arm on the 81 edges of the target row, deeper state minus current state, per key; row and mean
    uncertainty             20,000 resamples of whole keys with the declared seed and index rule; 95% percentile interval; standard deviation of the resampled means
    resolution              a parcel of a trajectory is resolved when its reference normalization is assessed and none of its ten windows is flagged;
                            an unresolved operand makes its effect, mean and interval unassessed (NaN) and is counted; nothing is zero-filled, and no
                            subset of keys or edges replaces the complete one
    secondary               mean of the window FC matrices; the intermediate state; own-normalization, rate and drive powers; cumulative estimates over
                            the first 2, 5 and 10 windows and first half against second half, all under the full-record normalization
    rate and drive powers   the paired log effect of the trajectory power (mean of the ten window powers) of the filtered rate and of the drive
                            X = 270 r_f + p + C_f at the target, negative arm against its baseline, by state, and deeper minus current state; a
                            trajectory is resolved for one of these signals when none of its ten windows carries that signal's own low-band flag
                            (the normalization does not enter them); summarized like every other endpoint, with the same resampling indices
Regime and carrier flags are reported beside every key's effect and exclude nothing.

    ../.venv/bin/python r1_tdcslong_report.py --witness [--output evidence.json]
    ../.venv/bin/python r1_tdcslong_report.py --report <config-sha256> --output report.json
"""
from __future__ import annotations
import argparse, hashlib, importlib.util, json, os, sys, time
from pathlib import Path
import numpy as np
import nodes                                                                    # model constants only

ROOT = Path(__file__).resolve().parents[3]; NOTES = ROOT / "notes" / "2026-11-28_klaus_tdcslong"; TARGET = 25; N_NODES = 82; FORMAT = "tdcslong-1"
CONFIG = NOTES / "confirmation_config.json"; REFERENCE = ROOT / "notes" / "2026-11-28_kaiti_tdcs_state" / "confirmation_estimands.py"; SIGNALS = ("rate", "drive", "bold_own", "bold_ref")
WITNESSES = ("archive_identity", "component_closure", "fixed_normalization", "bypass", "delivery", "observer_identity", "continuation", "diagnostic_export", "target_traces")
REGIME_BOUNDS = (0.1, 10.0); AGREE = 1e-12
WORKER = "manuscript/code/ping/r1_tdcslong.py"; REPORT = "manuscript/code/ping/r1_tdcslong_report.py"; BLOCK = "fit_tdcslong"; PHASES = ("base", "arm")
ARM_VARIES = ("id", "variant", "variant_desc", "native_reference", "release")   # top-level case fields in which an arm differs from the baseline of its state and key; field.u_mv and filter.arm differ as well
SECONDARY_POWERS = ("rate", "drive")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def sha_obj(o):
    return hashlib.sha256(json.dumps(o, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def require(cond, msg):
    if not cond:
        raise ValueError(msg)


_SHA = {}


def sha_now(path):
    """SHA-256 of a file, remembered for the unchanged file (same size and modification time)."""
    st = os.stat(path); key = (str(path), st.st_size, st.st_mtime_ns)
    if key not in _SHA:
        _SHA[key] = sha(path)
    return _SHA[key]


def read_json(path, what):
    try:
        return json.loads(Path(path).read_text())
    except Exception as e:
        raise ValueError(f"{what} absent or unreadable: {path} ({type(e).__name__})")


def clean(v):
    if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    if isinstance(v, np.ndarray): return clean(v.tolist())
    if isinstance(v, np.generic): return clean(v.item())
    if isinstance(v, float) and not np.isfinite(v): return None
    return v


# ------------------------------------------------------------------ admission -----------------------------------------------------------
def plan_names(case):
    """The interval names of a case, formed here from its schedule."""
    dt = float(case["dt"]); n_total = int(round(case["onset"]["t_total"] / dt)); n_ck = int(round(case["continuation"]["checkpoint_s"] / dt)); require(n_ck > 0 and n_total % n_ck == 0, "Schedule is not a whole number of checkpoint intervals")
    return [f"{k:010d}_{k + n_ck:010d}" for k in range(0, n_total, n_ck)]


def tonic_dp(mv):
    return float(mv) * float(nodes.NMM1_a[2]) / (float(nodes.NMM1_A[2]) * float(nodes.NMM1_C[2]))


def admit_record(block, case, done=None, windows=10, pins=None):
    """Read-only admission of one long record in a block folder (module docstring). done: its job_done ledger row, when a ledger exists.
    pins: the worker pins of the phase manifest; without them the pins that the archive names must be the hashes of the files on disk.
    Returns the view the estimands use: window covariances and powers under both normalizations, flags, means, regime diagnostics, lineage."""
    block = Path(block); cid = case["id"]; rp = block / "results" / (cid + ".json"); ap = block / "records" / (cid + ".npz"); sp = block / "records" / (cid + ".json")
    require(rp.is_file() and ap.is_file() and sp.is_file(), f"Result, archive or sidecar missing: {cid}"); res = json.loads(rp.read_text()); side = json.loads(sp.read_text()); h = sha(ap)
    require(res.get("status") == "ok" and res.get("id") == cid, f"Result is not an accepted record of {cid}"); require(h == res.get("npz_sha256") == side.get("npz_sha256"), "Archive hash differs between file, result and sidecar")
    require(side.get("meta", {}).get("case") == case, "Archived case differs from the submitted case"); wit = res.get("witnesses") or {}
    require(set(WITNESSES) <= set(wit) and all(wit.values()), "A witness of the record is absent or failed"); require((res.get("retention") or {}).get("retired") is True, "Scratch of the record was not retired")
    rpins = side.get("meta", {}).get("pins"); require(isinstance(rpins, dict) and isinstance(rpins.get(WORKER), str) and all(isinstance(x, str) for x in rpins.values()), "The archive names no worker pins")
    if pins is None:                                                            # no manifest: the sources that produced the record must be the files now on disk
        off = sorted(f for f, x in rpins.items() if not (ROOT / f).is_file() or sha_now(ROOT / f) != x); require(not off, f"The record was produced by sources that differ from the files on disk in {len(off)} pins, first {off[:2]}")
    else:
        require(rpins == pins, "The worker pins of the archive differ from those of the phase manifest")
    co = res.get("continuation") or {}; cp = block / co.get("file", "missing"); require(cp.is_file() and sha(cp) == co.get("sha256"), "Continuation record missing or differs from the result"); cr = json.loads(cp.read_text()); names = plan_names(case)
    if done is not None:
        require(done.get("kind") == "job_done" and done.get("job") == cid and done.get("npz_sha256") == h, "Ledger row does not accept this archive")
        require(done.get("exit_code") == 0 and done.get("breach") is None and not done.get("problems"), "Ledger row carries a nonzero exit code, a breach or problems")
        require(done.get("continuation_sha256") == co.get("sha256") and done.get("numeric_sha256") == co.get("numeric_sha256") and done.get("record_attempts") == co.get("attempts"), "Ledger row and result differ in the continuation record")
        require(done.get("normalization_sha256") == (res.get("normalization") or {}).get("sha256") and done.get("diagnostic_export_sha256") == (res.get("diagnostic_export") or {}).get("sha256"), "Ledger row and result differ in the pinned means or in the export")
    require([s["name"] for s in cr["segments"]] == names and cr["head"]["name"] == names[-1], "The record does not hold every planned interval to its end")
    require(cr.get("case_sha256") == sha_obj(case) and cr.get("id") == cid and cr.get("format") == FORMAT, "Continuation record belongs to another case or format")
    require((cr.get("genesis") or {}).get("pins") == rpins and cr.get("pins_sha256") == sha_obj(rpins), "The worker pins of the record's genesis differ from those of its archive")
    num = sha_obj(dict(segments=[dict(k0=s["k0"], k1=s["k1"], state=s["state"], streams=s["streams"], demod=s["demod"]) for s in cr["segments"]], windows=cr["windows"], shadow=cr["shadow"], chain=cr["chain"]))
    require(num == cr.get("numeric_sha256") == co.get("numeric_sha256"), "Numerical fingerprint of the continuation record differs")
    require(all(a["k1"] == b["k0"] for a, b in zip(cr["segments"][:-1], cr["segments"][1:])) and cr["segments"][0]["k0"] == 0, "Intervals of the record are not contiguous from step 0")
    require(len(cr["windows"]) == len(case["windows"]) and all(m["verified"]["pass_"] for m in cr["window_manifests"]), "Window diagnostics are incomplete or unverified")
    starts = [e for e in cr["events"] if e.get("kind") == "start"]; require(len(starts) == co.get("attempts") >= 1, "Attempt lineage differs between result and record")
    ton = case["field"]["tonic"]; rt = res.get("tonic") or {}; kb = res.get("kernel_boundary") or {}; dp = tonic_dp(ton["mv_equivalent"])
    require(ton["dp_per_s"] == dp == rt.get("dp_per_s") and rt.get("others_unchanged") is True and rt.get("p_target") == (rt["p_target_native"] + dp if ton["mv_equivalent"] else rt["p_target_native"]), "Tonic increment differs from the declared state")
    require(kb.get("par_target") == rt["p_target"] and kb.get("x0_sha") == case["x0_sha"] and kb.get("field_target_mv") == case["field"]["u_mv"], "The worker did not integrate the declared input, field and initial vector")
    require((res.get("observer_identity") or {}).get("pass_") is True, "Observer identity absent or failed")
    with np.load(ap, allow_pickle=False) as z:
        need = ("win_cov", "traj_cov", "traj_fc", "fc_status", "traj_power", "meanwin_fc", "power", "cn_power", "cn_flag", "flag", "cn_mu", "cn_status", "bold_mu", "bold_status", "physical_ok", "nnegdeliv_total", "carrier_status", "fast_bandpow", "mean_drive",
                "rate_window", "car_f", "car_rel", "field_u_mv"); require(all(k in z.files for k in need), "Archive lacks a field the report reads"); A = {k: z[k] for k in need}
    wn = len(case["windows"]); require(wn == windows and A["win_cov"].shape == (len(SIGNALS), wn, N_NODES, N_NODES), f"The record does not have {windows} complete window covariances"); require(np.all(np.isfinite(A["win_cov"])), "Nonfinite window covariance")
    require(bool(np.all(A["physical_ok"])) and float(np.sum(A["nnegdeliv_total"])) == 0.0 and float(A["field_u_mv"][0]) == case["field"]["u_mv"], "Physical validity or field of the archive differs")
    nr = case["native_reference"]; sh = res.get("shadow_state") or {}; require(sh.get("t") == case["onset"]["shadow_end"] and sh.get("field_mv") == 0.0, "No shadow chain at the end of the shadow interval")
    if nr.get("self"):
        npth = block / "norm" / (cid + ".json"); require(npth.is_file() and sha(npth) == (res.get("normalization") or {}).get("sha256"), "Pinned means of the baseline missing or changed"); nj = json.loads(npth.read_text())
        require(nj["npz_sha256"] == h and np.array_equal(np.array([float.fromhex(x) for x in nj["mu_hex"]]), A["bold_mu"]), "Pinned means differ from the archive"); ref_id = None; ref_npz = None; ref_means = None; means_sha = sha(npth)
    else:
        mp = ROOT / nr["means"]; require(mp.is_file() and sha(mp) == nr["means_sha256"], "Reference means of the arm missing or changed"); nj = json.loads(mp.read_text()); mu = np.array([float.fromhex(x) for x in nj["mu_hex"]]); st = np.array(nj["status"])
        require(np.array_equal(A["cn_mu"][st == 0], mu[st == 0]) and bool(np.all(A["cn_status"][st == 0] == 0)), "Reference normalization differs from the pinned baseline means")
        bc = nj["case"]; require(bc["field"]["tonic"] == ton and bc["ic"] == case["ic"] and bc["field"]["u_mv"] == 0.0 and bc["x0_sha"] == case["x0_sha"], "Reference is not the zero-field record of the same state and key")
        require(nj.get("id") == nr.get("id") and nj.get("npz_sha256") == nr.get("npz_sha256"), "The means file is not that of the archive that the case names as its reference")
        bs = nj.get("shadow") or {}; require(bs.get("chain_sha256") == sh.get("chain_sha256") and bs.get("state_sha256") == sh.get("state_sha256"), "Shadow chain differs from the baseline's"); ref_id = nj["id"]; ref_npz = nr["npz_sha256"]; ref_means = nr["means_sha256"]; means_sha = None
    ib = [i for i, b in enumerate(case["fast_measurement"]["bands_hz"]) if list(b) == [25.0, 60.0]]
    low = np.any(A["cn_flag"][:, 0, :], axis=0); resolved = (A["cn_status"] == 0) & ~low; resolved_own = (A["bold_status"] == 0) & ~np.any(A["flag"][2, :, 0, :], axis=0)
    return dict(id=cid, key=case["ic"], state=ton["state"], arm=case["filter"]["arm"], u_mv=case["field"]["u_mv"], mv_equivalent=ton["mv_equivalent"], dp_per_s=ton["dp_per_s"], x0_sha=case["x0_sha"], reference=ref_id, npz_sha256=h,
                normalization_sha256=means_sha, reference_npz_sha256=ref_npz, reference_means_sha256=ref_means, cov=A["win_cov"][SIGNALS.index("bold_ref")], cov_own=A["win_cov"][SIGNALS.index("bold_own")],
                cov_rate=A["win_cov"][0], cov_drive=A["win_cov"][1], power=A["cn_power"][:, 0, :], power_own=A["power"][2, :, 0, :], power_rate=A["power"][0, :, 0, :], power_drive=A["power"][1, :, 0, :], resolved=resolved, resolved_own=resolved_own,
                resolved_rate=~np.any(A["flag"][0, :, 0, :], axis=0), resolved_drive=~np.any(A["flag"][1, :, 0, :], axis=0),
                unresolved=dict(normalization_unassessed=np.flatnonzero(A["cn_status"] != 0).tolist(), low_band_flag=np.flatnonzero(low).tolist(), windows_flagged_at_target=int(np.sum(A["cn_flag"][:, 0, TARGET]))),
                cn_mu=A["cn_mu"], bold_mu=A["bold_mu"], worker=dict(traj_cov=A["traj_cov"], traj_fc=A["traj_fc"], fc_status=A["fc_status"], traj_power=A["traj_power"], meanwin_fc=A["meanwin_fc"]),
                regime=dict(crossing_assessed=(A["carrier_status"][:, TARGET] == 0).tolist(), band_25_60=(A["fast_bandpow"][:, 0, ib[0], TARGET].tolist() if len(ib) == 1 else None), carrier_hz=A["car_f"][:, TARGET].tolist(),
                            carrier_reliable=(A["car_rel"][:, TARGET] > 0).tolist(), mean_rate=A["rate_window"][:, TARGET, 0].tolist(), mean_drive=A["mean_drive"][:, TARGET].tolist()),
                lineage=dict(attempts=len(starts), attempt_head_steps=[e["head_step"] for e in starts], intervals=len(names), numeric_sha256=num, quarantined=sum(1 for e in cr["events"] if e.get("kind") == "quarantine"),
                             repairs=[dict(report=e.get("report"), refusal_sha256=e.get("refusal_sha256"), head_step=e.get("head_step")) for e in cr["events"] if e.get("kind") == "repair"]),
                shadow_chain=sh.get("chain_sha256"), windows=wn)


def case_core(c):
    """A case without what distinguishes an arm from the baseline of its state and key (ARM_VARIES, the field value, the arm name) and without
    the retention and restart declarations of the continuation (keep_chain, reexec_at), which do not enter the numbers."""
    d = {k: v for k, v in c.items() if k not in ARM_VARIES}; d["field"] = {k: v for k, v in c["field"].items() if k != "u_mv"}; d["filter"] = {k: v for k, v in c["filter"].items() if k != "arm"}
    d["continuation"] = {k: v for k, v in c["continuation"].items() if k not in ("keep_chain", "reexec_at")}; return d


def attempt_lineage(rows, ids, case_sha):
    """The rows of a ledger read in order as attempts, each from its block_open to its block_done. Returns (problems, {record: its job_done
    row}). Every other row must lie inside an open attempt. A job_start or job_done row must name the number of the attempt that
    encloses it, and so must a job_failed row that names one (the failure rows that the coordinator writes itself name none). A
    record of the queue (ids) is started at most once in an attempt and never after its acceptance; its job_start carries the hash
    of its submitted case (case_sha: {record: SHA-256 of cases/<record>.json}); its job_done follows its job_start inside the same
    attempt and occurs once in the ledger; no job_failed row of the record lies between them, and no row of the record follows its
    acceptance. A stopped attempt that accepted some records, followed by an attempt that starts and accepts the others, satisfies
    these rules; a completion after the close of its attempt, between two attempts or under the number of another attempt does not.
    The same function, statement for statement, is in r1_tdcslong_run.py."""
    pr = []; done = {}; cur = None; started = set(); ended = set()
    for r in rows:
        k = r.get("kind"); j = r.get("job")
        if k == "block_open":
            if cur is not None:
                pr.append(f"attempt {r.get('attempt')!r} is opened before attempt {cur.get('attempt')!r} is closed")
            cur = r; started = set(); ended = set()
        elif k == "block_done":
            if cur is None:
                pr.append("a block_done row closes no open attempt")
            cur = None
        elif cur is None:
            pr.append(f"the {k} row{'' if j is None else ' of ' + str(j)} lies outside every attempt of the ledger")
        elif k in ("job_start", "job_done", "job_failed", "job_skipped"):
            a = cur.get("attempt"); named = r.get("attempt")
            if (k in ("job_start", "job_done") or (k == "job_failed" and "attempt" in r)) and not (type(a) is int and type(named) is int and named == a):
                pr.append(f"the {k} row of {j} names attempt {named!r} inside attempt {a!r}")
            elif k == "job_start":
                if j not in ids:
                    pr.append(f"the job_start row of {j} belongs to no record of the queue")
                elif j in started or j in done:
                    pr.append(f"{j} is started twice in attempt {a!r}" if j in started else f"{j} is started in attempt {a!r} after its acceptance")
                elif not case_sha.get(j) or r.get("case_sha") != case_sha[j]:
                    pr.append(f"the job_start row of {j} in attempt {a!r} does not carry the hash of its submitted case")
                started.add(j)
            elif k == "job_done":
                if j in done or j not in ids:
                    pr.append(f"the job_done row of {j} is repeated or belongs to no record of the queue")
                elif j in ended:
                    pr.append(f"the job_done row of {j} follows a job_failed row of {j} in attempt {a!r}")
                elif j not in started:
                    pr.append(f"the job_done row of {j} has no job_start row of attempt {a!r} before it")
                else:
                    done[j] = r
            elif j in done:
                pr.append(f"the {k} row of {j} follows its acceptance")
            elif k == "job_failed":
                ended.add(j)
    return pr, done


def admit_phase(B, phase, cfg, cfg_sha, base=None):
    """Admission of one phase folder of the confirmation (module docstring), before any of its records is read as data. base: the facts
    returned for the baseline phase, required for the arms. Returns (views of the admitted records, facts of the phase)."""
    B = Path(B); what = f"Phase {phase}"; man = read_json(B / "manifest.json", what + ": manifest"); queue = read_json(B / "queue.json", what + ": queue").get("queue"); rows = read_json(B / "ledger.json", what + ": ledger").get("rows")
    require(isinstance(queue, list) and isinstance(rows, list) and phase in PHASES, what + ": queue or ledger malformed"); me = sha(__file__); src = man.get("sources") or {}; pins = man.get("pins") or {}; an = cfg["analysis"]
    require(man.get("kind") == "production" and man.get("block") == BLOCK and man.get("phase") == phase, what + ": the manifest belongs to another kind, block or phase")
    require(man.get("confirmation_config_sha256") == cfg_sha, what + ": the manifest was planned under another configuration")
    require(man.get("report_pins") == {REPORT: me} and src.get(REPORT) == me, what + ": the report script is not the one that the manifest pins")
    require(bool(pins) and man.get("driver_sha256") == src.get(WORKER) == pins.get(WORKER), what + ": the manifest does not bind its worker")
    require(man.get("queue_sha256") == sha(B / "queue.json") and man.get("ids") == [c.get("id") for c in queue], what + ": the queue file differs from the manifest")
    # the queue against the configuration
    states = {s["label"]: s for s in cfg["states"]}; arms = {a["arm"]: a["u_mv"] for a in cfg["arms"]}; keys = {k["key"]: k["x0_sha256"] for k in cfg["keys"]}; decl = cfg["baselines"] if phase == "base" else cfg["arms_planned"]
    require([c.get("id") for c in queue] == [d["id"] for d in decl], what + ": the queue does not hold exactly the cases that the configuration declares, in its order")
    if phase == "arm":
        require(isinstance(base, dict) and base.get("phase") == "base", "The arms are admitted after the baselines")
    for c, d in zip(queue, decl):
        ton = c["field"]["tonic"]; st = states.get(d["state"]); arm = c["filter"]["arm"]
        require(st is not None and c["ic"] == d["key"] and ton["state"] == d["state"] and ton["mv_equivalent"] == st["mv_equivalent"] and ton["dp_per_s"] == st["dp_per_s"] and c["x0_sha"] == keys.get(d["key"]),
                f"{what}: case {c['id']} does not carry the key, tonic state and initial vector that the configuration declares")
        if phase == "base":
            require(arm == an["baseline_arm"] and c["field"]["u_mv"] == arms[arm] == 0.0 and c["native_reference"].get("self") is True and sha_obj(c) == d["case_sha256_before_release"],
                    f"{what}: case {c['id']} is not the baseline case that the configuration declares by hash")
        else:
            bq = base["queue"].get(d["reference"]); require(arm == d["arm"] and arm in arms and arm != an["baseline_arm"] and c["field"]["u_mv"] == d["u_mv"] == arms[arm], f"{what}: case {c['id']} does not carry the declared arm and polarization")
            require(bq is not None and c["native_reference"].get("id") == d["reference"] and not c["native_reference"].get("self") and case_core(c) == case_core(bq), f"{what}: case {c['id']} differs from the baseline of its state and key outside the arm")
    # the ledger: one release, every block opened under this manifest and closed
    opens = [r for r in rows if r.get("kind") == "block_open"]; dones = [r for r in rows if r.get("kind") == "block_done"]; require(len(opens) >= 1, what + ": the ledger holds no block"); release = opens[0].get("release")
    require(release is not None and len({json.dumps(r.get("release")) for r in opens + dones}) == 1, what + ": the ledger holds blocks of more than one release")
    require([r["kind"] for r in rows if r.get("kind") in ("block_open", "block_done")] == ["block_open", "block_done"] * len(opens), what + ": a block of the ledger is not closed")
    msha = sha(B / "manifest.json")
    require(all(o.get("manifest_sha") == msha and o.get("queue_sha") == man.get("queue_sha256") and o.get("pins") == pins and o.get("sources") == src and o.get("phase") == phase for o in opens), what + ": a block was opened under another manifest, queue, pin set or source set")
    require([o.get("attempt") for o in opens] == list(range(1, len(opens) + 1)), what + ": the attempts of the ledger are not numbered from 1"); require(dones[-1].get("stopped") is None, what + ": the last block was stopped")
    ids = [c["id"] for c in queue]; subs = {}
    for c in queue:                                                             # every submitted case is its queue case under the release of the ledger
        subs[c["id"]] = read_json(B / "cases" / (c["id"] + ".json"), f"{what}: submitted case of {c['id']}"); require(subs[c["id"]] == dict(c, release=release), f"{what}: the submitted case of {c['id']} is not its queue case under release {release!r}")
    apr, done = attempt_lineage(rows, ids, {i: sha(B / "cases" / (i + ".json")) for i in ids})                               # the ledger in order: every job row inside its attempt
    require(not apr, f"{what}: " + "; ".join(apr[:3]) + (f" (and {len(apr) - 3} more of the attempt lineage)" if len(apr) > 3 else ""))
    require(all(i in done for i in ids), f"{what}: records not accepted in the ledger: {[i for i in ids if i not in done][:3]}")
    views = [admit_record(B, subs[c["id"]], done[c["id"]], windows=an["windows"], pins=pins) for c in queue]
    return views, dict(phase=phase, release=release, manifest_sha256=msha, queue_sha256=man["queue_sha256"], ledger_sha256=sha(B / "ledger.json"), configuration_sha256=cfg_sha, report_sha256=me, sources=src, pins=pins, pins_sha256=sha_obj(pins),
                       attempts=len(opens), accepted_in_attempt={i: done[i].get("attempt") for i in ids}, records=len(views), ids=ids, queue={c["id"]: c for c in queue})


def design(views, cfg, expected_draws=None):
    """Stack admitted record views into arrays with axes (key, state, arm, window, parcel[, parcel]) in the order of the configuration.
    Every declared cell must hold exactly one record and no record may lie outside the declared cells; each record must carry the tonic
    state, the polarization and the initial vector that the configuration declares for its cell; an arm must reference the admitted
    baseline of its state and key: its identifier, its archive, its pinned means and its shadow chain."""
    an = cfg["analysis"]; keys = [k["key"] for k in cfg["keys"]]; states = [s["label"] for s in cfg["states"]]; arms = [a["arm"] for a in cfg["arms"]]; cells = {}
    for v in views:
        ck = (v["key"], v["state"], v["arm"]); require(ck not in cells, f"More than one record for key {ck[0]}, state {ck[1]}, arm {ck[2]}: attempts are not replicates"); cells[ck] = v
    extra = [ck for ck in cells if ck[0] not in keys or ck[1] not in states or ck[2] not in arms]; require(not extra, f"Records outside the declared design: {len(extra)}, first {extra[:3]}")
    missing = [(k, s, a) for k in keys for s in states for a in arms if (k, s, a) not in cells]; require(not missing, f"Incomplete design: {len(missing)} of {len(keys) * len(states) * len(arms)} cells have no admitted record, first {missing[:3]}")
    require(len(keys) == (an["draws"] if expected_draws is None else expected_draws), "The number of keys differs from the declared number of draws")
    sv = {s["label"]: s for s in cfg["states"]}; av = {a["arm"]: a["u_mv"] for a in cfg["arms"]}; kv = {k["key"]: k["x0_sha256"] for k in cfg["keys"]}
    for (k, s, a), v in cells.items():
        require(v["mv_equivalent"] == sv[s]["mv_equivalent"] and v["dp_per_s"] == sv[s]["dp_per_s"] and v["u_mv"] == av[a] and v["x0_sha"] == kv[k], f"Record {v['id']} does not carry the tonic state, polarization and initial vector that the configuration declares for its cell")
        base = cells[(k, s, an["baseline_arm"])]; require((v["reference"] is None) == (a == an["baseline_arm"]) and (a == an["baseline_arm"] or v["reference"] == base["id"]), f"Record {v['id']} is not referenced to the baseline of its state and key")
        require(a == an["baseline_arm"] or (v["reference_npz_sha256"] == base["npz_sha256"] and v["reference_means_sha256"] == base["normalization_sha256"] and base["normalization_sha256"] is not None), f"Record {v['id']} is referenced to another archive or to other means than the admitted baseline of its state and key")
        require(v["shadow_chain"] == base["shadow_chain"], f"Shadow chain of {v['id']} differs from its baseline")
    st = lambda f: np.array([[[cells[(k, s, a)][f] for a in arms] for s in states] for k in keys]); tab = lambda f: [[[cells[(k, s, a)][f] for a in arms] for s in states] for k in keys]
    return dict(cov=st("cov"), power=st("power"), power_own=st("power_own"), power_rate=st("power_rate"), power_drive=st("power_drive"), resolved=st("resolved"), resolved_own=st("resolved_own"), resolved_rate=st("resolved_rate"), resolved_drive=st("resolved_drive"),
                cov_own=st("cov_own"), keys=keys, states=states, arms=arms, ids=tab("id"), regime=tab("regime"), lineage=tab("lineage"), unresolved=tab("unresolved"))


# ------------------------------------------------------------------ estimands -----------------------------------------------------------
def trajectory_fc(cov_w, resolved):
    """FC of the mean of the window covariances of one trajectory; rows and columns of unresolved or zero-variance parcels are NaN."""
    C = np.mean(cov_w, axis=0); d = np.diag(C); ok = resolved & (d > 0); F = np.full(C.shape, np.nan); ix = np.flatnonzero(ok); s = np.sqrt(d[ix]); F[np.ix_(ix, ix)] = C[np.ix_(ix, ix)] / (s[:, None] * s[None, :]); return F, C


def mean_window_fc(cov_w, resolved):
    out = []
    for C in cov_w:
        d = np.diag(C); ok = resolved & (d > 0); F = np.full(C.shape, np.nan); ix = np.flatnonzero(ok); s = np.sqrt(d[ix]); F[np.ix_(ix, ix)] = C[np.ix_(ix, ix)] / (s[:, None] * s[None, :]); out.append(F)
    return np.mean(out, axis=0)                                                 # an edge undefined in one window is undefined in the mean


def summarize(per_draw, idx):
    """Equal-key mean, 95% percentile interval and standard deviation of the resampled means; a key with an unassessed value leaves the endpoint unassessed."""
    v = np.asarray(per_draw, float); flat = v.reshape(v.shape[0], -1); miss = np.sum(~np.isfinite(flat), axis=0); mean = np.full(flat.shape[1], np.nan); lo = mean.copy(); hi = mean.copy(); se = mean.copy()
    for j in np.flatnonzero(miss == 0):
        x = flat[:, j]; m = x[idx].mean(axis=1); mean[j] = x.mean(); lo[j], hi[j] = np.quantile(m, [0.025, 0.975]); se[j] = m.std(ddof=1)
    sh = v.shape[1:]; return dict(per_key=v, mean=mean.reshape(sh), ci95=np.array([lo.reshape(sh), hi.reshape(sh)]), standard_error=se.reshape(sh), unassessed_keys=miss.reshape(sh))


def estimands(cov, power, resolved, an, states, arms, power_own=None, resolved_own=None, target=TARGET, windows=None, expected_draws=None, power_rate=None, resolved_rate=None, power_drive=None, resolved_drive=None):
    """The estimands of the protocol from window covariances (key, state, arm, window, parcel, parcel), window powers (key, state, arm,
    window, parcel) and the resolution mask (key, state, arm, parcel). windows: indices of the windows used (default all). power_rate
    and power_drive, with their own resolution masks, give the declared secondary rate and drive powers (SECONDARY_POWERS)."""
    cov = np.asarray(cov, float); power = np.asarray(power, float); resolved = np.asarray(resolved, bool); D, S, A_, W, N, _ = cov.shape; nd = an["draws"] if expected_draws is None else expected_draws
    require(D == nd, f"All {nd} complete keys are required; {D} supplied"); require(power.shape == (D, S, A_, W, N) and resolved.shape == (D, S, A_, N), "Powers or resolution mask do not match the covariances")
    require(np.all(np.isfinite(cov)) and np.all(np.isfinite(power)) and np.all(power >= 0), "Nonfinite covariance or negative power: an undefined value is never replaced")
    ws = list(range(W)) if windows is None else list(windows); i0 = states.index(an["current_state"]); i2 = states.index(an["deeper_state"]); i1 = states.index(an["intermediate_state"])
    ab = arms.index(an["baseline_arm"]); ap = arms.index(an["positive_arm"]); am = arms.index(an["negative_arm"]); edges = np.array([j for j in range(N) if j != target])
    fc = np.full((D, S, A_, N, N), np.nan); mw = np.full((D, S, A_, N, N), np.nan); tp = np.full((D, S, A_, N), np.nan)
    for d in range(D):
        for s in range(S):
            for a in range(A_):
                fc[d, s, a], _ = trajectory_fc(cov[d, s, a, ws], resolved[d, s, a]); mw[d, s, a] = mean_window_fc(cov[d, s, a, ws], resolved[d, s, a]); tp[d, s, a] = power[d, s, a, ws].mean(axis=0)
    def log_effect(P, R):
        E = np.full(P.shape, np.nan)
        for a in range(A_):
            ok = R[:, :, a] & R[:, :, ab] & (P[:, :, a] > 0) & (P[:, :, ab] > 0); E[:, :, a][ok] = np.log(P[:, :, a][ok]) - np.log(P[:, :, ab][ok])
        return E
    eff = log_effect(tp, resolved); neg = eff[:, :, am, target]; row = fc[:, :, ap, target][..., edges] - fc[:, :, am, target][..., edges]; rng = np.random.default_rng(an["bootstrap"]["seed"]); idx = rng.integers(0, D, size=(an["bootstrap"]["resamples"], D))
    ep = dict(negative_log_power_by_state=neg, power_interaction=neg[:, i2] - neg[:, i0], power_interaction_intermediate=neg[:, i1] - neg[:, i0], positive_log_power_by_state=eff[:, :, ap, target],
              fc_contrast_by_state=row, fc_row_interaction=row[:, i2] - row[:, i0], fc_row_mean_interaction=(row[:, i2] - row[:, i0]).mean(axis=-1), fc_row_interaction_intermediate=row[:, i1] - row[:, i0],
              fc_row_mean_by_state=row.mean(axis=-1))
    mrow = mw[:, :, ap, target][..., edges] - mw[:, :, am, target][..., edges]; ep["secondary_mean_window_fc_row_mean_interaction"] = (mrow[:, i2] - mrow[:, i0]).mean(axis=-1)
    iu = np.triu_indices(N, 1); whole = (fc[:, :, ap] - fc[:, :, am])[..., iu[0], iu[1]]; ep["secondary_whole_network_fc_mean_interaction"] = (whole[:, i2] - whole[:, i0]).mean(axis=-1)
    if power_own is not None:
        po = np.asarray(power_own, float)[:, :, :, ws].mean(axis=3); eo = log_effect(po, resolved if resolved_own is None else np.asarray(resolved_own, bool))[:, :, am, target]; ep["secondary_own_power_interaction"] = eo[:, i2] - eo[:, i0]
    sec = {}
    for nm, P_, R_ in (("rate", power_rate, resolved_rate), ("drive", power_drive, resolved_drive)):                 # the declared secondary powers of the neural rate and of the drive
        if P_ is None:
            continue
        P_ = np.asarray(P_, float); R_ = resolved if R_ is None else np.asarray(R_, bool)
        require(P_.shape == power.shape and R_.shape == resolved.shape and np.all(np.isfinite(P_)) and np.all(P_ >= 0), f"Window powers of the {nm} do not match the design, or are nonfinite or negative")
        tq = P_[:, :, :, ws].mean(axis=3); eq = log_effect(tq, R_); ng = eq[:, :, am, target]; sec[nm] = dict(trajectory_power=tq, log_effect=eq, unresolved_trajectories_at_target=int(np.sum(~R_[..., target])))
        ep[f"secondary_{nm}_negative_log_power_by_state"] = ng; ep[f"secondary_{nm}_power_interaction"] = ng[:, i2] - ng[:, i0]; ep[f"secondary_{nm}_power_interaction_intermediate"] = ng[:, i1] - ng[:, i0]
        ep[f"secondary_{nm}_positive_log_power_by_state"] = eq[:, :, ap, target]
    out = dict(endpoints={k: summarize(v, idx) for k, v in ep.items()}, trajectory_fc=fc, trajectory_power=tp, log_effect=eff, mean_window_fc=mw, edges=edges, windows_used=ws, draws=D,
               bootstrap=dict(seed=an["bootstrap"]["seed"], resamples=an["bootstrap"]["resamples"], index_sha256=hashlib.sha256(idx.tobytes()).hexdigest()),
               unresolved=dict(parcels=int(np.sum(~resolved)), trajectories_with_unresolved_target=int(np.sum(~resolved[..., target])), zero_variance=int(np.sum(np.diagonal(cov.mean(axis=3), axis1=-2, axis2=-1) == 0)),
                               fc_edges_unassessed_keys=out_counts(row[:, i2] - row[:, i0])), secondary_powers=sec,
               masks=dict(primary="reference normalization assessed and no window with the low-band flag of the reference-normalized BOLD", own="own normalization assessed and no window with the low-band flag of the own-normalized BOLD",
                          rate="no window with the low-band flag of the filtered rate", drive="no window with the low-band flag of the drive"))
    se = out["endpoints"]["fc_row_interaction"]["standard_error"]; out["rms_edge_standard_error"] = float(np.sqrt(np.mean(se ** 2)))
    hw = out["endpoints"]["fc_row_mean_interaction"]["ci95"]; out["precision"] = dict(mean_contrast_half_width=float((hw[1] - hw[0]) / 2), rms_edge_standard_error=out["rms_edge_standard_error"], targets=an["precision_targets"],
                                                                                 note="pointwise percentile intervals from the declared keys; no simultaneous coverage and no stopping rule")
    return out


def out_counts(x):
    m = np.sum(~np.isfinite(np.asarray(x, float)), axis=0); return dict(edges_with_an_unassessed_key=int(np.sum(m > 0)), largest_number_of_unassessed_keys=int(m.max()) if m.size else 0)


def convergence(D_, an, **kw):
    """Cumulative estimates over the first 2, 5 and 10 windows and the first against the second half; all under the full-record normalization."""
    out = {}; W = D_["cov"].shape[3]
    for n in an["cumulative_windows"]:
        e = estimands(D_["cov"], D_["power"], D_["resolved"], an, D_["states"], D_["arms"], windows=range(min(n, W)), **kw)["endpoints"]; out[f"first_{n}_windows"] = {k: dict(mean=e[k]["mean"], ci95=e[k]["ci95"]) for k in ("power_interaction", "fc_row_mean_interaction")}
    h = W // 2; a = estimands(D_["cov"], D_["power"], D_["resolved"], an, D_["states"], D_["arms"], windows=range(h), **kw)["endpoints"]; b = estimands(D_["cov"], D_["power"], D_["resolved"], an, D_["states"], D_["arms"], windows=range(h, W), **kw)["endpoints"]
    out["first_minus_second_half_per_key"] = {k: (a[k]["per_key"] - b[k]["per_key"]) for k in ("power_interaction", "fc_row_mean_interaction")}; return out


def regime_table(D_, an):
    """Carrier and regime flags of every record beside its key: reported, never used to exclude."""
    rows = []; ab = D_["arms"].index(an["baseline_arm"])
    for d, k in enumerate(D_["keys"]):
        for s, st in enumerate(D_["states"]):
            for a, arm in enumerate(D_["arms"]):
                r = D_["regime"][d][s][a]; b = D_["regime"][d][s][ab]; ratio = [x / y if (x is not None and y) else None for x, y in zip(r["band_25_60"] or [], b["band_25_60"] or [])]
                rows.append(dict(key=k, state=st, arm=arm, id=D_["ids"][d][s][a], crossing_assessed_windows=int(sum(r["crossing_assessed"])), carrier_reliable_windows=int(sum(r["carrier_reliable"])), band_25_60_ratio_to_baseline=ratio,
                                 outside_frozen_bounds=[bool(x is not None and not (REGIME_BOUNDS[0] <= x <= REGIME_BOUNDS[1])) for x in ratio], mean_rate=r["mean_rate"], attempts=D_["lineage"][d][s][a]["attempts"]))
    return rows


def resolution_table(D_, an, target=TARGET):
    """Every trajectory with an unresolved parcel, with the cause, so that exclusions and unassessed values are stated and not only counted."""
    rows = []
    for d, k in enumerate(D_["keys"]):
        for s, st in enumerate(D_["states"]):
            for a, arm in enumerate(D_["arms"]):
                u = D_["unresolved"][d][s][a]; bad = sorted(set(u["normalization_unassessed"]) | set(u["low_band_flag"]))
                if bad or not (D_["resolved_rate"][d, s, a].all() and D_["resolved_drive"][d, s, a].all() and D_["resolved_own"][d, s, a].all()):
                    rows.append(dict(key=k, state=st, arm=arm, id=D_["ids"][d][s][a], parcels_unresolved=bad, normalization_unassessed=u["normalization_unassessed"], low_band_flag=u["low_band_flag"], target_resolved=bool(D_["resolved"][d, s, a, target]),
                                     target_resolved_own=bool(D_["resolved_own"][d, s, a, target]), target_resolved_rate=bool(D_["resolved_rate"][d, s, a, target]), target_resolved_drive=bool(D_["resolved_drive"][d, s, a, target]),
                                     parcels_unresolved_rate=np.flatnonzero(~D_["resolved_rate"][d, s, a]).tolist(), parcels_unresolved_drive=np.flatnonzero(~D_["resolved_drive"][d, s, a]).tolist()))
    return dict(rule=an["resolution"], trajectories=int(D_["resolved"].shape[0] * D_["resolved"].shape[1] * D_["resolved"].shape[2]), trajectories_with_an_unresolved_parcel=len(rows), rows=rows)


def report_main(cfg_sha, output):
    """The confirmation report from the admitted records of the two phases. Refuses unless the configuration has the given SHA-256, each
    phase is admitted against its manifest, queue, submitted cases and closed ledger of one release (admit_phase), both phases carry
    the same worker pins, and the design is complete and is the declared one (design)."""
    require(CONFIG.is_file() and sha(CONFIG) == cfg_sha, "Confirmation configuration absent or of another SHA-256"); cfg = json.loads(CONFIG.read_text()); an = cfg["analysis"]
    vb, fb = admit_phase(NOTES / "base", "base", cfg, cfg_sha); va, fa = admit_phase(NOTES / "arm", "arm", cfg, cfg_sha, base=fb); require(fa["pins"] == fb["pins"], "The two phases were produced under different worker pins"); views = vb + va
    D_ = design(views, cfg); kw = dict(power_rate=D_["power_rate"], resolved_rate=D_["resolved_rate"], power_drive=D_["power_drive"], resolved_drive=D_["resolved_drive"])
    E = estimands(D_["cov"], D_["power"], D_["resolved"], an, D_["states"], D_["arms"], power_own=D_["power_own"], resolved_own=D_["resolved_own"], **kw)
    public = lambda f: {k: v for k, v in f.items() if k not in ("queue", "pins")}
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), script_sha256=sha(__file__), configuration_sha256=cfg_sha, configuration=str(Path(CONFIG)), records=len(views), admission=dict(base=public(fb), arm=public(fa), worker_pins_sha256=fb["pins_sha256"]),
               design=dict(keys=D_["keys"], states=D_["states"], arms=D_["arms"], ids=D_["ids"]), estimands=E, convergence=convergence(D_, an), regime=regime_table(D_, an), resolution=resolution_table(D_, an), lineage=D_["lineage"],
               scope="paired initialization ensemble of the declared keys; pointwise 95% percentile intervals; flags reported beside effects and excluding nothing; unassessed endpoints are stated with their counts")
    Path(output).write_text(json.dumps(clean(out), indent=1)); return out


# ------------------------------------------------------------------ witnesses -----------------------------------------------------------
def load_reference():
    """Kaiti's independent calculator, loaded by path for comparison only; its hash is recorded."""
    spec = importlib.util.spec_from_file_location("confirmation_estimands_reference", REFERENCE); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod, sha(REFERENCE)


def _agree(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    if a.shape != b.shape or not np.array_equal(np.isfinite(a), np.isfinite(b)):
        return float("inf")
    m = np.isfinite(a); return float(np.max(np.abs(a[m] - b[m]))) if m.any() else 0.0


def compare_with_reference(ref, cov, power, resolved, an, states, arms, power_own=None, expected_draws=None):
    """This script's estimands against the reference calculator on the same arrays: largest absolute difference per endpoint, with equal patterns of unassessed values required."""
    mine = estimands(cov, power, resolved, an, states, arms, power_own=power_own, expected_draws=expected_draws); kw = dict(target=TARGET, current_state=states.index(an["current_state"]), deeper_state=states.index(an["deeper_state"]),
                                                                                                                baseline_arm=arms.index(an["baseline_arm"]), negative_arm=arms.index(an["negative_arm"]), positive_arm=arms.index(an["positive_arm"]))
    theirs = ref.analyze_confirmation(cov, resolved_nodes=resolved, own_window_power=power_own, expected_draws=cov.shape[0], resamples=an["bootstrap"]["resamples"], seed=an["bootstrap"]["seed"], **kw)
    pairs = dict(power_interaction="negative_log_power_state_interaction", negative_log_power_by_state="negative_log_power_by_state", fc_contrast_by_state="positive_minus_negative_fc_by_state", fc_row_interaction="target_row_fc_state_interaction",
                 fc_row_mean_interaction="target_row_mean_fc_state_interaction"); dev = {}
    for k, q in pairs.items():
        m, t = mine["endpoints"][k], theirs["summaries"][q]; dev[k] = dict(per_key=_agree(m["per_key"], t["per_draw"]), mean=_agree(m["mean"], t["mean"]), ci95=_agree(m["ci95"], t["ci95_percentile"]), standard_error=_agree(m["standard_error"], t["bootstrap_standard_error"]),
                                                                           unassessed_keys_equal=bool(np.array_equal(m["unassessed_keys"], t["unresolved_draw_count"])))
    if power_own is not None:
        m, t = mine["endpoints"]["secondary_own_power_interaction"], theirs["secondary_own_power_interaction"]; dev["secondary_own_power_interaction"] = dict(per_key=_agree(m["per_key"], t["per_draw"]), mean=_agree(m["mean"], t["mean"]), ci95=_agree(m["ci95"], t["ci95_percentile"]),
                                                                                                                                                             standard_error=_agree(m["standard_error"], t["bootstrap_standard_error"]), unassessed_keys_equal=bool(np.array_equal(m["unassessed_keys"], t["unresolved_draw_count"])))
    agg = dict(trajectory_fc=_agree(mine["trajectory_fc"], theirs["aggregation"]["fc"]), mean_window_fc=_agree(mine["mean_window_fc"], theirs["aggregation"]["secondary_mean_window_fc"]),
               log_effect=_agree(mine["log_effect"], theirs["primary_power"]["log_effect"]), bootstrap_indices_equal=bool(mine["bootstrap"]["index_sha256"] == hashlib.sha256(theirs["bootstrap_indices"].tobytes()).hexdigest()),
               rms_edge_standard_error=(abs(mine["rms_edge_standard_error"] - theirs["rms_edge_standard_error"]) if np.isfinite(mine["rms_edge_standard_error"]) and np.isfinite(theirs["rms_edge_standard_error"])
                                        else (0.0 if (not np.isfinite(mine["rms_edge_standard_error"]) and not np.isfinite(theirs["rms_edge_standard_error"])) else float("inf"))))
    largest = max([v[q] for v in dev.values() for q in ("per_key", "mean", "ci95", "standard_error")] + [agg["trajectory_fc"], agg["mean_window_fc"], agg["log_effect"], agg["rms_edge_standard_error"]])
    return dict(endpoints=dev, aggregation=agg, largest_abs_difference=largest, pass_=bool(largest <= AGREE and agg["bootstrap_indices_equal"] and all(v["unassessed_keys_equal"] for v in dev.values())), mine=mine)


def compare_secondary(ref, mine, name, P, R, an, states, arms):
    """One secondary power of this script (rate or drive) against the reference calculator's power_effects and summarize_paired on the
    same window powers and resolution mask: the paired effect of the negative arm at the target by state, and deeper minus current."""
    ab = arms.index(an["baseline_arm"]); am = arms.index(an["negative_arm"]); i0 = states.index(an["current_state"]); i2 = states.index(an["deeper_state"]); pe = ref.power_effects(P, ab, expected_windows=P.shape[3], resolved_nodes=R)
    ng = pe["log_effect"][:, :, am, TARGET]; idx = ref.bootstrap_indices(P.shape[0], an["bootstrap"]["resamples"], an["bootstrap"]["seed"]); t = ref.summarize_paired(ng[:, i2] - ng[:, i0], idx); tb = ref.summarize_paired(ng, idx)
    m = mine["endpoints"][f"secondary_{name}_power_interaction"]; mb = mine["endpoints"][f"secondary_{name}_negative_log_power_by_state"]
    d = dict(per_key=_agree(m["per_key"], t["per_draw"]), mean=_agree(m["mean"], t["mean"]), ci95=_agree(m["ci95"], t["ci95_percentile"]), standard_error=_agree(m["standard_error"], t["bootstrap_standard_error"]),
             by_state_mean=_agree(mb["mean"], tb["mean"]), by_state_ci95=_agree(mb["ci95"], tb["ci95_percentile"]), trajectory_power=_agree(mine["secondary_powers"][name]["trajectory_power"], pe["mean_power"]),
             log_effect=_agree(mine["secondary_powers"][name]["log_effect"], pe["log_effect"]), unassessed_keys_equal=bool(np.array_equal(m["unassessed_keys"], t["unresolved_draw_count"])))
    d["pass_"] = bool(max(v for k, v in d.items() if k != "unassessed_keys_equal") <= AGREE and d["unassessed_keys_equal"]); return d


def synthetic_design(rng, D=8, S=3, A_=3, W=10, N=N_NODES, rank=6):
    """Positive semidefinite window covariances with state- and arm-dependent structure, and the matching powers; no neural data."""
    cov = np.empty((D, S, A_, W, N, N)); load = rng.normal(size=(S, A_, N, rank)) * 0.3
    for d in range(D):
        for s in range(S):
            for a in range(A_):
                for w in range(W):
                    L = load[s, a] + 0.15 * rng.normal(size=(N, rank)); v = 0.5 + rng.uniform(size=N); cov[d, s, a, w] = (L @ L.T + np.diag(v)) * (1.0 + 0.2 * rng.uniform()) * 1e-9
    return cov, np.diagonal(cov, axis1=-2, axis2=-1).copy()


LINEAGE_IDS = ("rec_a", "rec_b", "rec_c")


def lineage_histories():
    """Ledger histories for the witnesses of attempt_lineage, in a short form that the witness of each admission expands into the rows of its
    ledger: ("open", attempt), ("close", stop reason or None), ("start", record, attempt[, "other" or None for the case hash]),
    ("done", record, attempt), ("failed", record, attempt or None), ("skipped", record), ("stopped",). Returns (valid, refused):
    valid is a list of (name, rows, {record: number of the attempt that accepts it}); refused is a list of (name, rows, reason
    expected). Each refused history changes one thing in a valid one."""
    a, b, c = LINEAGE_IDS; stop = "stopped after " + b
    one = [("open", 1), ("start", a, 1), ("start", b, 1), ("done", a, 1), ("start", c, 1), ("done", b, 1), ("done", c, 1), ("close", None)]
    two = [("open", 1), ("start", a, 1), ("start", b, 1), ("done", a, 1), ("failed", b, 1), ("stopped",), ("skipped", c), ("close", stop), ("open", 2), ("start", b, 2), ("start", c, 2), ("done", b, 2), ("done", c, 2), ("close", None)]
    three = [("open", 1), ("start", a, 1), ("start", b, 1), ("failed", b, None), ("done", a, 1), ("stopped",), ("skipped", c), ("close", stop), ("open", 2), ("start", b, 2), ("failed", b, 2), ("stopped",), ("skipped", c), ("close", stop),
             ("open", 3), ("start", b, 3), ("start", c, 3), ("done", c, 3), ("done", b, 3), ("close", None)]
    cut = [("open", 1), ("start", a, 1), ("start", b, 1), ("done", a, 1), ("stopped",), ("skipped", c), ("close", "coordinator failure"), ("open", 2), ("start", b, 2), ("start", c, 2), ("done", b, 2), ("done", c, 2), ("close", None)]
    valid = [("one attempt", one, {a: 1, b: 1, c: 1}), ("a stopped attempt, then a resume that accepts the other records", two, {a: 1, b: 2, c: 2}),
             ("three attempts, one record failed twice, once in a row that the coordinator wrote without attempt number", three, {a: 1, b: 3, c: 3}),
             ("a record started in a stopped attempt without a completion row, started again and accepted in the next", cut, {a: 1, b: 2, c: 2})]
    without = lambda h, row: h[:h.index(row)] + h[h.index(row) + 1:]; after = lambda h, anchor, row: h[:h.index(anchor) + 1] + [row] + h[h.index(anchor) + 1:]; swapped = lambda h, old, new: [new if x == old else x for x in h]
    OUT, NUM, NOSTART, CASE, OLD = "lies outside every attempt", "names attempt", "has no job_start row", "does not carry the hash of its submitted case", "is repeated or belongs to no record of the queue"
    refused = [("completion after the close of its attempt", without(one, ("done", c, 1)) + [("done", c, 1)], OUT),
               ("completion before the first attempt opens", [("done", a, 1)] + without(one, ("done", a, 1)), OUT),
               ("completion between two attempts", after(without(two, ("done", a, 1)), ("close", stop), ("done", a, 1)), OUT),
               ("completion of the first attempt moved into the second", after(without(two, ("done", a, 1)), ("open", 2), ("done", a, 1)), NUM),
               ("completion that names attempt 99", swapped(one, ("done", a, 1), ("done", a, 99)), NUM),
               ("completion inside the first attempt that names the second", swapped(two, ("done", a, 1), ("done", a, 2)), NUM),
               ("completion whose attempt number is a truth value", swapped(one, ("done", a, 1), ("done", a, True)), NUM),
               ("start that names attempt 99", swapped(one, ("start", a, 1), ("start", a, 99)), NUM),
               ("start inside the second attempt that names the first", swapped(two, ("start", c, 2), ("start", c, 1)), NUM),
               ("start after the close of its attempt", without(one, ("start", c, 1)) + [("start", c, 1)], OUT),
               ("completion without a start", without(one, ("start", b, 1)), NOSTART),
               ("completion whose only start lies in the earlier attempt", without(two, ("start", b, 2)), NOSTART),
               ("completion before its start", after(without(one, ("done", c, 1)), ("start", b, 1), ("done", c, 1)), NOSTART),
               ("start with the hash of another case", swapped(one, ("start", a, 1), ("start", a, 1, "other")), CASE),
               ("start without a case hash", swapped(one, ("start", a, 1), ("start", a, 1, None)), CASE),
               ("record started twice in one attempt", after(one, ("start", a, 1), ("start", a, 1)), "is started twice"),
               ("record started again after its acceptance", after(two, ("open", 2), ("start", a, 2)), "after its acceptance"),
               ("start of a record outside the queue", after(one, ("open", 1), ("start", "rec_x", 1)), "belongs to no record of the queue"),
               ("failure row that names another attempt", swapped(two, ("failed", b, 1), ("failed", b, 2)), NUM),
               ("skip row after the close of its attempt", one + [("skipped", c)], OUT),
               ("completion after a failure of the same record in one attempt", after(two, ("failed", b, 1), ("done", b, 1)), "follows a job_failed row"),
               ("failure row after the acceptance of the same record", after(one, ("done", a, 1), ("failed", a, 1)), "follows its acceptance"),
               ("skip row of an accepted record in a later attempt", after(two, ("open", 2), ("skipped", a)), "follows its acceptance"),
               ("completion repeated in a later attempt", after(two, ("start", b, 2), ("done", a, 2)), OLD),
               ("completion of a record outside the queue", after(one, ("open", 1), ("done", "rec_x", 1)), OLD),
               ("second attempt opened before the first is closed", without(two, ("close", stop)), "is not closed")]
    return valid, refused


def lineage_rows(history, common, case_sha):
    """The short rows of lineage_histories as ledger rows in the launcher's form. common: the fields of a block_open row."""
    out = []
    for t in history:
        k = t[0]
        if k == "open":
            out.append(dict(common, kind="block_open", attempt=t[1], continuation_of=(None if t[1] == 1 else common.get("release"))))
        elif k == "close":
            out.append(dict(kind="block_done", block=common.get("block"), release=common.get("release"), wall_s=1.0, stopped=t[1]))
        elif k == "start":
            row = dict(kind="job_start", job=t[1], attempt=t[2])
            if len(t) == 3 or t[3] is not None:
                row["case_sha"] = case_sha.get(t[1], "0" * 64) if len(t) == 3 else "0" * 64
            out.append(row)
        elif k == "done":
            out.append(dict(kind="job_done", job=t[1], attempt=t[2], exit_code=0, breach=None, problems=[]))
        elif k == "failed":
            out.append(dict(dict(kind="job_failed", job=t[1], exit_code=1, breach=None, problems=["stand-in failure"]), **({} if t[2] is None else dict(attempt=t[2]))))
        else:
            out.append(dict(kind="job_skipped", job=t[1], reason="stand-in stop") if k == "skipped" else dict(kind="submissions_stopped", reason="stand-in stop", resource=False))
    return out


def lineage_witnesses(m=None):
    """The attempt lineage of a ledger through admit_phase, on small phase folders written here: no record and no trajectory. The queue holds
    three stand-in baseline cases under a witness configuration that declares exactly them; manifest, submitted cases and ledger rows
    have the form that the launcher writes; admit_record is replaced by a stand-in that accepts every record, so that a refusal comes
    from the rules of the ledger alone. The valid histories of lineage_histories must be admitted, with every record accepted in
    the attempt that holds its rows; every other history must be refused for the reason expected. m: the report module whose
    admit_phase is called (this module)."""
    import shutil, tempfile
    m = sys.modules[__name__] if m is None else m; me = sha(m.__file__); tmp = Path(tempfile.mkdtemp(prefix="tn0486_tdcslong_lin_")); keep = m.admit_record; valid, refused = lineage_histories(); rel = "witness-lineage"; n = [0]
    cases = [dict(id=i, ic=9000 + k, x0_sha="initial vector of " + i, field=dict(tonic=dict(state="S", mv_equivalent=0.0, dp_per_s=0.0), u_mv=0.0), filter=dict(arm="native"), native_reference=dict(self=True), release=None,
                  stand_in="attempt-lineage witness: no record") for k, i in enumerate(LINEAGE_IDS)]
    cfg = dict(analysis=dict(baseline_arm="native", windows=10), keys=[dict(key=c["ic"], x0_sha256=c["x0_sha"]) for c in cases], states=[dict(label="S", mv_equivalent=0.0, dp_per_s=0.0)], arms=[dict(arm="native", u_mv=0.0)],
               baselines=[dict(id=c["id"], key=c["ic"], state="S", case_sha256_before_release=sha_obj(c)) for c in cases]); cs = sha_obj(cfg); pins = {WORKER: sha(Path(__file__).resolve().parent / "r1_tdcslong.py")}; src = {WORKER: pins[WORKER], REPORT: me}
    def admit(history):
        n[0] += 1; B = tmp / f"phase_{n[0]:02d}"; (B / "cases").mkdir(parents=True); (B / "queue.json").write_text(json.dumps(dict(queue=cases), indent=1)); case_sha = {}
        man = dict(kind="production", block=BLOCK, phase="base", confirmation_config_sha256=cs, sources=src, pins=pins, driver_sha256=pins[WORKER], report_pins={REPORT: me}, queue_sha256=sha(B / "queue.json"), ids=[c["id"] for c in cases],
                   stand_in="manifest of the attempt-lineage witness, with the fields that admit_phase reads"); (B / "manifest.json").write_text(json.dumps(man, indent=1))
        for c in cases:
            (B / "cases" / (c["id"] + ".json")).write_text(json.dumps(dict(c, release=rel), indent=1)); case_sha[c["id"]] = sha(B / "cases" / (c["id"] + ".json"))
        common = dict(block=BLOCK, phase="base", release=rel, manifest_sha=sha(B / "manifest.json"), queue_sha=man["queue_sha256"], pins=pins, sources=src); (B / "ledger.json").write_text(json.dumps(dict(rows=lineage_rows(history, common, case_sha)), indent=1))
        try:
            return m.admit_phase(B, "base", cfg, cs)[1], None
        except (ValueError, KeyError) as e:
            return None, str(e)
    try:
        m.admit_record = lambda B, c, done=None, windows=10, pins=None: dict(id=c["id"]); adm = {}; bound = {}; ref = {}
        for name, h, exp in valid:
            f, err = admit(h); acc = (f or {}).get("accepted_in_attempt"); adm[name] = dict(admitted=f is not None, reason=(err or "")[:200], attempts=(f or {}).get("attempts"), ok=bool(f is not None and f.get("attempts") == max(exp.values())))
            bound[name] = dict(accepted_in_attempt=acc, expected=exp, ok=bool(acc == exp))
        for name, h, expect in refused:
            f, err = admit(h); ref[name] = dict(refused=f is None, reason=(err or "")[:230], reason_as_expected=bool(err and expect in err), ok=bool(f is None and err and expect in err))
        out = dict(valid_histories_admitted=dict(adm, ok=bool(all(v["ok"] for v in adm.values()))), records_bound_to_their_attempt=dict(bound, ok=bool(all(v["ok"] for v in bound.values()))), refused=dict(ref, ok=bool(all(v["ok"] for v in ref.values()))),
                   scope="admit_phase on stand-in phase folders with admit_record replaced by a stand-in that accepts; no record, no trajectory")
        out["pass_"] = bool(out["valid_histories_admitted"]["ok"] and out["records_bound_to_their_attempt"]["ok"] and out["refused"]["ok"] and len(adm) == len(valid) and len(ref) == len(refused)); return out
    finally:
        m.admit_record = keep; shutil.rmtree(tmp, ignore_errors=True)


def phase_witnesses(m=None):
    """The admission of the two phases and the whole report on saved records, without a trajectory. The fixture of r1_tdcslong_run.py leaves
    six accepted records that form a complete design of two keys, one tonic state and three arms. They are copied into two phase
    folders of a temporary notes folder; the queue, the manifest, the submitted cases and the ledger rows of each phase are written
    here in the form in which the launcher writes them, and a witness configuration declares exactly these cases (its three contrast
    states coincide, so that the state interactions are identically zero and only the by-state effects carry numbers). The unaltered
    phases must be admitted and the report must run to its end; each alteration changes one thing and must be refused. The ledger
    rows are also moved or relabeled against the attempt that encloses them, and the arm phase is rewritten as a stopped attempt
    followed by a resume, which must be admitted with every record bound to its attempt. m: the report module whose report_main is
    called (this module)."""
    import shutil, tempfile
    m = sys.modules[__name__] if m is None else m; F = Path(__file__).resolve().parent / "cache_noise_ensemble" / "r1_scratch" / "fixture_tdcslong"; me = sha(m.__file__)
    cases = [json.loads(p.read_text()) for p in sorted((F / "cases").glob("*.json"))] if (F / "cases").is_dir() else []; cfg0 = json.loads(CONFIG.read_text()); an0 = cfg0["analysis"]; arms0 = [a["arm"] for a in cfg0["arms"]]
    bq = sorted([c for c in cases if c["field"]["tonic"]["state"] == "F" and c["filter"]["arm"] == an0["baseline_arm"]], key=lambda c: c["id"]); kord = [c["ic"] for c in bq]
    aq = sorted([c for c in cases if c["field"]["tonic"]["state"] == "F" and c["filter"]["arm"] != an0["baseline_arm"]], key=lambda c: (kord.index(c["ic"]) if c["ic"] in kord else 99, arms0.index(c["filter"]["arm"])))
    if len(bq) != 2 or len(aq) != 4 or not all((F / "results" / (c["id"] + ".json")).is_file() for c in bq + aq):
        return dict(pass_=False, problem="the saved records of the fixture are absent or do not form two keys with three arms: run r1_tdcslong_run.py fixture first")
    tmp = Path(tempfile.mkdtemp(prefix="tn0486_tdcslong_ph_")); keep = dict(NOTES=m.NOTES, CONFIG=m.CONFIG)
    try:
        ton = bq[0]["field"]["tonic"]; st = dict(label="F", mv_equivalent=ton["mv_equivalent"], dp_per_s=ton["dp_per_s"])
        cfgw = dict(cfg0, nonproduction_witness="the six records of the fixture as a design of two keys, one tonic state and three arms; the three contrast states coincide", states=[st], keys=[dict(key=c["ic"], x0_sha256=c["x0_sha"]) for c in bq],
                    baselines=[dict(id=c["id"], key=c["ic"], state="F", case_sha256_before_release=sha_obj(dict(c, release=None))) for c in bq],
                    arms_planned=[dict(id=c["id"], key=c["ic"], state="F", arm=c["filter"]["arm"], u_mv=c["field"]["u_mv"], reference=c["native_reference"]["id"]) for c in aq], trajectories=6,
                    analysis=dict(an0, draws=2, current_state="F", intermediate_state="F", deeper_state="F"))
        tpl = tmp / "template"; tpl.mkdir(); (tpl / "config.json").write_text(json.dumps(cfgw, sort_keys=True, separators=(",", ":"))); csha = sha(tpl / "config.json")
        for name, qc in (("base", bq), ("arm", aq)):
            B = tpl / name; release = qc[0]["release"]; pins = json.loads((F / "records" / (qc[0]["id"] + ".json")).read_text())["meta"]["pins"]
            for sub in ("results", "records", "continuation", "norm", "cases"):
                (B / sub).mkdir(parents=True)
            for c in qc:
                for rel in (f"results/{c['id']}.json", f"records/{c['id']}.npz", f"records/{c['id']}.json", f"continuation/{c['id']}.json", f"norm/{c['id']}.json"):
                    if (F / rel).is_file():
                        shutil.copyfile(F / rel, B / rel)
                (B / "cases" / (c["id"] + ".json")).write_text(json.dumps(c, indent=1))
            (B / "queue.json").write_text(json.dumps(dict(queue=[dict(c, release=None) for c in qc]), indent=1)); src = {WORKER: pins[WORKER], REPORT: me}
            man = dict(kind="production", block=BLOCK, phase=name, sources=src, driver_sha256=pins[WORKER], pins=pins, report_pins={REPORT: me}, queue_sha256=sha(B / "queue.json"), ids=[c["id"] for c in qc], confirmation_config_sha256=csha,
                       stand_in="manifest of the report witness, with the fields of the launcher's manifest that the report reads")
            (B / "manifest.json").write_text(json.dumps(man, indent=1)); rows = [dict(kind="block_open", block=BLOCK, phase=name, release=release, attempt=1, manifest_sha=sha(B / "manifest.json"), queue_sha=man["queue_sha256"], pins=pins, sources=src)]
            for c in qc:
                r = json.loads((B / "results" / (c["id"] + ".json")).read_text()); co = r["continuation"]; rows.append(dict(kind="job_start", job=c["id"], attempt=1, case_sha=sha(B / "cases" / (c["id"] + ".json"))))
                rows.append(dict(kind="job_done", job=c["id"], attempt=1, exit_code=0, breach=None, problems=[], npz_sha256=r["npz_sha256"], numeric_sha256=co["numeric_sha256"], continuation_sha256=co["sha256"], record_attempts=co["attempts"],
                                 normalization_sha256=(r.get("normalization") or {}).get("sha256"), diagnostic_export_sha256=(r.get("diagnostic_export") or {}).get("sha256")))
            rows.append(dict(kind="block_done", block=BLOCK, release=release, wall_s=100.0, stopped=None)); (B / "ledger.json").write_text(json.dumps(dict(rows=rows), indent=1))
        def run(root):
            m.NOTES = Path(root); m.CONFIG = Path(root) / "config.json"
            try:
                return m.report_main(sha(Path(root) / "config.json"), str(Path(root) / "report.json")), None
            except (ValueError, KeyError, FileNotFoundError) as e:
                return None, f"{type(e).__name__}: {e}"[:260]
            finally:
                m.NOTES = keep["NOTES"]; m.CONFIG = keep["CONFIG"]
        good = tmp / "admitted"; shutil.copytree(tpl, good); rep, err = run(good); out = {}
        if rep is None:
            out["admitted"] = dict(error=err, ok=False)
        else:
            E = rep["estimands"]["endpoints"]; adm = rep.get("admission") or {}; sec = sorted(k for k in E if k.startswith(("secondary_rate", "secondary_drive"))); by = E["negative_log_power_by_state"]["per_key"]; inter = E["power_interaction"]["per_key"]
            out["admitted"] = dict(records=rep["records"], keys=rep["design"]["keys"], states=rep["design"]["states"], arms=rep["design"]["arms"], releases=[(adm.get(ph) or {}).get("release") for ph in PHASES],
                                   attempts=[(adm.get(ph) or {}).get("attempts") for ph in PHASES], manifests_bound=bool(all((adm.get(ph) or {}).get("manifest_sha256") == sha(good / ph / "manifest.json") for ph in PHASES)),
                                   negative_log_power_by_key=np.asarray(by, float).ravel().tolist(), state_interaction_is_zero=bool(np.all(np.asarray(inter, float) == 0.0)), secondary_endpoints=sec,
                                   rate_effect_by_key=np.asarray(E["secondary_rate_negative_log_power_by_state"]["per_key"], float).ravel().tolist() if sec else None,
                                   drive_effect_by_key=np.asarray(E["secondary_drive_negative_log_power_by_state"]["per_key"], float).ravel().tolist() if sec else None,
                                   trajectories_with_an_unresolved_parcel=(rep.get("resolution") or {}).get("trajectories_with_an_unresolved_parcel"), report_written=(good / "report.json").is_file())
            a_ = out["admitted"]; a_["ok"] = bool(rep["records"] == 6 and a_["manifests_bound"] and len(sec) == 8 and a_["state_interaction_is_zero"] and np.all(np.isfinite(a_["negative_log_power_by_key"])) and np.all(np.isfinite(a_["rate_effect_by_key"]))
                                                  and np.all(np.isfinite(a_["drive_effect_by_key"])) and a_["report_written"] and a_["trajectories_with_an_unresolved_parcel"] is not None)
        # ---- alterations: one change in a copy of the two phases
        def ed(path, fn):
            o = json.loads(Path(path).read_text()); fn(o); Path(path).write_text(json.dumps(o, indent=1))
        def rows_(B, fn):
            ed(B / "ledger.json", lambda o: o.update(rows=fn(o["rows"])))
        def requeue(B, fn):
            """The queue changed by fn, with the manifest, its hash in the ledger and the submitted cases following it, so that only the content of the queue is at fault."""
            ed(B / "queue.json", lambda o: fn(o["queue"])); q = json.loads((B / "queue.json").read_text())["queue"]; ed(B / "manifest.json", lambda o: o.update(queue_sha256=sha(B / "queue.json"), ids=[c["id"] for c in q]))
            rel = [r for r in json.loads((B / "ledger.json").read_text())["rows"] if r["kind"] == "block_open"][0]["release"]; mq = json.loads((B / "manifest.json").read_text())["queue_sha256"]
            rows_(B, lambda rows: [dict(r, manifest_sha=sha(B / "manifest.json"), queue_sha=mq) if r["kind"] == "block_open" else r for r in rows])
            for c in q:
                (B / "cases" / (c["id"] + ".json")).write_text(json.dumps(dict(c, release=rel), indent=1))
            rows_(B, lambda rows: [dict(r, case_sha=sha(B / "cases" / (r["job"] + ".json"))) if r["kind"] == "job_start" else r for r in rows])
        def set_row(kind, **kw):
            return lambda rows: [dict(r, **kw) if r["kind"] == kind else r for r in rows]
        b0, a0 = bq[0]["id"], aq[0]["id"]; alts = {}; att = {}
        def alter(name, fn, expect, into=alts, start=None):
            root = tmp / ("alt_" + name); shutil.copytree(start or tpl, root); fn(root); rep, err = run(root); into[name] = dict(refused=rep is None, reason=(err or "")[:230], reason_as_expected=bool(err and expect in err), ok=bool(rep is None and err and expect in err)); shutil.rmtree(root)
        alter("manifest_of_another_configuration", lambda r: ed(r / "base" / "manifest.json", lambda o: o.update(confirmation_config_sha256="0" * 64)), "planned under another configuration")
        alter("manifest_absent", lambda r: (r / "arm" / "manifest.json").unlink(), "manifest absent or unreadable")
        alter("manifest_of_another_kind", lambda r: ed(r / "base" / "manifest.json", lambda o: o.update(kind="benchmark")), "another kind, block or phase")
        alter("report_script_not_the_pinned_one", lambda r: ed(r / "base" / "manifest.json", lambda o: (o["report_pins"].update({REPORT: "0" * 64}), o["sources"].update({REPORT: "0" * 64}))), "the report script is not the one that the manifest pins")
        alter("manifest_without_worker_binding", lambda r: ed(r / "arm" / "manifest.json", lambda o: o.update(driver_sha256="0" * 64)), "does not bind its worker")
        alter("queue_file_changed_after_the_manifest", lambda r: (r / "base" / "queue.json").write_text((r / "base" / "queue.json").read_text() + " "), "the queue file differs from the manifest")
        alter("baseline_case_not_the_declared_one", lambda r: requeue(r / "base", lambda q: q[0].update(G=q[0]["G"] * (1.0 + 1e-12))), "is not the baseline case that the configuration declares by hash")
        alter("baseline_with_another_tonic_increment", lambda r: requeue(r / "base", lambda q: q[0]["field"]["tonic"].update(dp_per_s=q[0]["field"]["tonic"]["dp_per_s"] + 1e-9)), "does not carry the key, tonic state and initial vector")
        alter("arm_with_another_polarization", lambda r: requeue(r / "arm", lambda q: q[0]["field"].update(u_mv=0.25)), "does not carry the declared arm and polarization")
        alter("arm_differing_from_its_baseline_outside_the_arm", lambda r: requeue(r / "arm", lambda q: q[0].update(G=q[0]["G"] * (1.0 + 1e-12))), "differs from the baseline of its state and key outside the arm")
        alter("queue_with_an_undeclared_case", lambda r: requeue(r / "base", lambda q: q.append(dict(q[0], id=q[0]["id"].replace("tdcslongF", "tdcslongZ")))), "does not hold exactly the cases that the configuration declares")
        alter("queue_without_a_declared_case", lambda r: requeue(r / "arm", lambda q: q.pop()), "does not hold exactly the cases that the configuration declares")
        alter("submitted_case_of_another_release", lambda r: ed(r / "base" / "cases" / (b0 + ".json"), lambda o: o.update(release="another")), "is not its queue case under release")
        alter("ledger_block_not_closed", lambda r: rows_(r / "arm", lambda rows: [x for x in rows if x["kind"] != "block_done"]), "a block of the ledger is not closed")
        alter("ledger_of_two_releases", lambda r: rows_(r / "base", lambda rows: rows + [dict(kind="block_open", release="another", attempt=2), dict(kind="block_done", release="another", stopped=None)]), "blocks of more than one release")
        alter("last_block_stopped", lambda r: rows_(r / "arm", set_row("block_done", stopped="shared deadline reached")), "the last block was stopped")
        alter("block_opened_under_other_pins", lambda r: rows_(r / "base", set_row("block_open", pins={WORKER: "0" * 64})), "opened under another manifest, queue, pin set or source set")
        alter("record_not_accepted_in_the_ledger", lambda r: rows_(r / "arm", lambda rows: [x for x in rows if not (x["kind"] == "job_done" and x["job"] == a0)]), "records not accepted in the ledger")
        alter("ledger_row_of_another_archive", lambda r: rows_(r / "base", lambda rows: [dict(x, npz_sha256="0" * 64) if x.get("job") == b0 else x for x in rows]), "Ledger row does not accept this archive")
        alter("ledger_row_with_exit_code", lambda r: rows_(r / "arm", lambda rows: [dict(x, exit_code=9) if x.get("job") == a0 else x for x in rows]), "nonzero exit code")
        alter("ledger_row_of_another_continuation", lambda r: rows_(r / "base", lambda rows: [dict(x, continuation_sha256="0" * 64) if x.get("job") == b0 else x for x in rows]), "differ in the continuation record")
        alter("sidecar_worker_pin_zeroed", lambda r: ed(r / "base" / "records" / (b0 + ".json"), lambda o: o["meta"]["pins"].update({WORKER: "0" * 64})), "The worker pins of the archive differ from those of the phase manifest")
        alter("result_not_ok", lambda r: ed(r / "arm" / "results" / (a0 + ".json"), lambda o: o.update(status="witness_failed")), "Result is not an accepted record")
        alter("configuration_of_another_hash", lambda r: (r / "config.json").write_text((r / "config.json").read_text() + " "), "planned under another configuration")
        out["altered"] = dict(alts, ok=bool(all(v["ok"] for v in alts.values())))
        # ---- the job rows of the ledger against the attempt that encloses them: one change of the ledger of a phase, every file and hash of the records unchanged
        is_row = lambda x, kind, job: x["kind"] == kind and x.get("job") == job; last = lambda rows, kind, job: [x for x in rows if not is_row(x, kind, job)] + [x for x in rows if is_row(x, kind, job)]
        relabel = lambda kind, job, n: (lambda rows: [dict(x, attempt=n) if is_row(x, kind, job) else x for x in rows])
        alter("job_done_after_the_close_of_its_attempt", lambda r: rows_(r / "base", lambda rows: last(rows, "job_done", b0)), "lies outside every attempt", att)
        alter("job_done_naming_another_attempt", lambda r: rows_(r / "arm", relabel("job_done", a0, 99)), "names attempt 99 inside attempt 1", att)
        alter("job_start_naming_another_attempt", lambda r: rows_(r / "base", relabel("job_start", b0, 99)), "names attempt 99 inside attempt 1", att)
        alter("job_start_after_the_close_of_its_attempt", lambda r: rows_(r / "arm", lambda rows: last(rows, "job_start", a0)), "lies outside every attempt", att)
        alter("job_done_without_its_job_start", lambda r: rows_(r / "arm", lambda rows: [x for x in rows if not is_row(x, "job_start", a0)]), "has no job_start row", att)
        alter("job_start_of_another_case", lambda r: rows_(r / "base", lambda rows: [dict(x, case_sha="0" * 64) if is_row(x, "job_start", b0) else x for x in rows]), "does not carry the hash of its submitted case", att)
        # a stopped attempt followed by a resume: the first two arms accepted in attempt 1, which ends in a stop with the other two skipped; these are started and accepted in attempt 2
        a_ids = [c["id"] for c in aq]; stop = "stand-in stop of the resume witness"
        def two_attempts(rows):
            o = [x for x in rows if x["kind"] == "block_open"][0]; e = [x for x in rows if x["kind"] == "block_done"][0]; job = lambda i: [x for x in rows if x.get("job") == i]
            return ([o] + job(a_ids[0]) + job(a_ids[1]) + [dict(kind="submissions_stopped", reason=stop, resource=False)] + [dict(kind="job_skipped", job=i, reason=stop) for i in a_ids[2:]] + [dict(e, stopped=stop)]
                    + [dict(o, attempt=2, continuation_of=o["release"], already_accepted=a_ids[:2])] + [dict(x, attempt=2) for i in a_ids[2:] for x in job(i)] + [e])
        res_root = tmp / "resumed"; shutil.copytree(tpl, res_root); rows_(res_root / "arm", two_attempts); rep2, err2 = run(res_root); adm2 = ((rep2 or {}).get("admission") or {}).get("arm") or {}; exp2 = {a_ids[0]: 1, a_ids[1]: 1, a_ids[2]: 2, a_ids[3]: 2}
        res = dict(admitted=dict(error=err2, records=(rep2 or {}).get("records"), attempts_of_the_arm_phase=adm2.get("attempts"), report_written=(res_root / "report.json").is_file(), ok=bool(rep2 is not None and rep2["records"] == 6 and adm2.get("attempts") == 2 and (res_root / "report.json").is_file())),
                   records_bound_to_their_attempt=dict(accepted_in_attempt=adm2.get("accepted_in_attempt"), expected=exp2, ok=bool(adm2.get("accepted_in_attempt") == exp2)))
        (res_root / "report.json").unlink(missing_ok=True); ralt = {}
        def moved_into_second(rows):
            x = [r for r in rows if is_row(r, "job_done", a_ids[0])]; rest = [r for r in rows if r not in x]; k = [i for i, r in enumerate(rest) if r["kind"] == "block_open"][1]; return rest[:k + 1] + x + rest[k + 1:]
        alter("completion_of_the_first_attempt_moved_into_the_second", lambda r: rows_(r / "arm", moved_into_second), "names attempt 1 inside attempt 2", ralt, res_root)
        alter("completion_inside_the_first_attempt_naming_the_second", lambda r: rows_(r / "arm", relabel("job_done", a_ids[0], 2)), "names attempt 2 inside attempt 1", ralt, res_root)
        alter("completion_of_the_second_attempt_without_its_start", lambda r: rows_(r / "arm", lambda rows: [x for x in rows if not is_row(x, "job_start", a_ids[2])]), "has no job_start row of attempt 2", ralt, res_root)
        alter("completion_between_the_two_attempts", lambda r: rows_(r / "arm", lambda rows: (lambda x, rest: (lambda k: rest[:k] + x + rest[k:])([i for i, q in enumerate(rest) if q["kind"] == "block_open"][1]))([q for q in rows if is_row(q, "job_done", a_ids[1])], [q for q in rows if not is_row(q, "job_done", a_ids[1])])),
              "lies outside every attempt", ralt, res_root)
        out["attempt_binding"] = dict(att, ok=bool(all(v["ok"] for v in att.values()))); out["resumed"] = dict(res, altered=dict(ralt, ok=bool(all(v["ok"] for v in ralt.values()))), ok=bool(res["admitted"]["ok"] and res["records_bound_to_their_attempt"]["ok"] and all(v["ok"] for v in ralt.values())))
        out["pass_"] = bool(out["admitted"]["ok"] and out["altered"]["ok"] and out["attempt_binding"]["ok"] and out["resumed"]["ok"]); out["configuration"] = "witness configuration of two keys, one state and three arms; no confirmation record"; return out
    finally:
        m.NOTES = keep["NOTES"]; m.CONFIG = keep["CONFIG"]; shutil.rmtree(tmp, ignore_errors=True)


def witness_main(output):
    ref, ref_sha = load_reference(); cfg = json.loads(CONFIG.read_text()); an = cfg["analysis"]; states = [s["label"] for s in cfg["states"]]; arms = [a["arm"] for a in cfg["arms"]]; rng = np.random.default_rng(486); t0 = time.time()
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), script_sha256=sha(__file__), sources={f"manuscript/code/ping/{f}": sha(Path(__file__).resolve().parent / f) for f in ("r1_tdcslong.py", "r1_tdcslong_check.py", "r1_tdcslong_run.py", "r1_tdcslong_report.py")}, reference=dict(file=str(REFERENCE.relative_to(ROOT)), sha256=ref_sha, role="independent calculator, called for comparison only"),
               configuration_sha256=sha(CONFIG), agreement_tolerance=AGREE, checks={})
    # 1. the estimands against the reference calculator at the planned dimensions, complete and with unresolved parcels
    cov, power = synthetic_design(rng); res = np.ones(cov.shape[:3] + (N_NODES,), bool); own = power * (1.0 + 0.1 * rng.uniform(size=power.shape)); c1 = compare_with_reference(ref, cov, power, res, an, states, arms, power_own=own); m1 = c1.pop("mine")
    out["checks"]["reference_full_design"] = dict(c1, dimensions=list(cov.shape), power_interaction=dict(mean=float(m1["endpoints"]["power_interaction"]["mean"]), ci95=m1["endpoints"]["power_interaction"]["ci95"].tolist()),
                                                  fc_row_mean_interaction=dict(mean=float(m1["endpoints"]["fc_row_mean_interaction"]["mean"]), ci95=m1["endpoints"]["fc_row_mean_interaction"]["ci95"].tolist()), rms_edge_standard_error=m1["rms_edge_standard_error"])
    # an unresolved parcel other than the target in one negative-arm trajectory of the deeper state: its edge is unassessed, the other 80 and the power endpoint are assessed
    r2 = res.copy(); r2[0, states.index(an["deeper_state"]), arms.index(an["negative_arm"]), 7] = False; c2 = compare_with_reference(ref, cov, power, r2, an, states, arms, power_own=own); m2 = c2.pop("mine"); e2 = m2["endpoints"]
    fa = dict(power_interaction_assessed=bool(np.isfinite(e2["power_interaction"]["mean"])), row_mean_unassessed=bool(np.isnan(e2["fc_row_mean_interaction"]["mean"])), edges_assessed=int(np.sum(np.isfinite(e2["fc_row_interaction"]["mean"]))),
              edges_unassessed=int(np.sum(~np.isfinite(e2["fc_row_interaction"]["mean"]))), unassessed_keys_of_that_edge=int(e2["fc_row_interaction"]["unassessed_keys"].max()), rms_edge_standard_error_unassessed=bool(not np.isfinite(m2["rms_edge_standard_error"])))
    out["checks"]["reference_unresolved_edge"] = dict(c2, unresolved=m2["unresolved"], **fa, pass_=bool(c2["pass_"] and fa["power_interaction_assessed"] and fa["row_mean_unassessed"] and fa["edges_assessed"] == N_NODES - 2 and fa["edges_unassessed"] == 1
                                                                                                    and fa["unassessed_keys_of_that_edge"] == 1 and fa["rms_edge_standard_error_unassessed"]))
    # an unresolved target in one baseline of the current state: the paired power effect of that key is unassessed while its absolute powers stay; the FC contrast, which does not use the baseline arm, is assessed
    r3 = res.copy(); r3[3, states.index(an["current_state"]), arms.index(an["baseline_arm"]), TARGET] = False; c3 = compare_with_reference(ref, cov, power, r3, an, states, arms, power_own=own); m3 = c3.pop("mine"); e3 = m3["endpoints"]
    fb = dict(power_interaction_unassessed=bool(np.isnan(e3["power_interaction"]["mean"]) and np.all(np.isnan(e3["power_interaction"]["ci95"]))), unassessed_keys=int(e3["power_interaction"]["unassessed_keys"]), per_key_value_of_that_key_is_nan=bool(np.isnan(e3["power_interaction"]["per_key"][3])),
              other_keys_kept=int(np.sum(np.isfinite(e3["power_interaction"]["per_key"]))), absolute_powers_kept=bool(np.all(np.isfinite(m3["trajectory_power"])) and np.array_equal(m3["trajectory_power"], m1["trajectory_power"])),
              fc_edges_assessed=int(np.sum(np.isfinite(e3["fc_row_interaction"]["mean"]))), own_power_follows=bool(np.isnan(e3["secondary_own_power_interaction"]["mean"])))
    out["checks"]["reference_unresolved_baseline_power"] = dict(c3, unresolved=m3["unresolved"], **fb, pass_=bool(c3["pass_"] and fb["power_interaction_unassessed"] and fb["unassessed_keys"] == 1 and fb["per_key_value_of_that_key_is_nan"] and fb["other_keys_kept"] == cov.shape[0] - 1
                                                                                                              and fb["absolute_powers_kept"] and fb["fc_edges_assessed"] == N_NODES - 1 and fb["own_power_follows"]))
    # the declared secondary rate and drive powers against the reference calculator, each under its own mask: an unresolved target of the rate in one negative-arm trajectory of the deeper state leaves the rate
    # interaction of that key unassessed, and the drive interaction and the primary interaction assessed
    pr_ = power * (1.0 + 0.3 * rng.uniform(size=power.shape)); pd_ = power * (2.0 + rng.uniform(size=power.shape)); rr = res.copy(); rr[5, states.index(an["deeper_state"]), arms.index(an["negative_arm"]), TARGET] = False
    ms = estimands(cov, power, res, an, states, arms, power_own=own, power_rate=pr_, resolved_rate=rr, power_drive=pd_, resolved_drive=res); es = ms["endpoints"]; cs = {nm: compare_secondary(ref, ms, nm, P_, R_, an, states, arms) for nm, P_, R_ in (("rate", pr_, rr), ("drive", pd_, res))}
    fs = dict(rate_interaction_unassessed=bool(np.isnan(es["secondary_rate_power_interaction"]["mean"])), rate_unassessed_keys=int(es["secondary_rate_power_interaction"]["unassessed_keys"]), rate_other_keys_kept=int(np.sum(np.isfinite(es["secondary_rate_power_interaction"]["per_key"]))),
              drive_interaction_assessed=bool(np.isfinite(es["secondary_drive_power_interaction"]["mean"])), primary_interaction_unchanged=bool(np.array_equal(es["power_interaction"]["per_key"], m1["endpoints"]["power_interaction"]["per_key"])),
              primary_endpoints_unchanged=bool(all(np.array_equal(es[k]["per_key"], m1["endpoints"][k]["per_key"], equal_nan=True) for k in m1["endpoints"])), endpoints=sorted(k for k in es if k.startswith(("secondary_rate", "secondary_drive"))),
              drive_interaction=dict(mean=float(es["secondary_drive_power_interaction"]["mean"]), ci95=es["secondary_drive_power_interaction"]["ci95"].tolist()), masks=ms["masks"])
    out["checks"]["reference_secondary_powers"] = dict(cs, **fs, pass_=bool(all(c["pass_"] for c in cs.values()) and fs["rate_interaction_unassessed"] and fs["rate_unassessed_keys"] == 1 and fs["rate_other_keys_kept"] == cov.shape[0] - 1 and fs["drive_interaction_assessed"]
                                                                              and fs["primary_endpoints_unchanged"] and len(fs["endpoints"]) == 8))
    # 2. definitions that the protocol separates: covariance average against mean window FC, log of mean powers against mean of logs
    F, C = trajectory_fc(cov[0, 0, 0], res[0, 0, 0]); mwf = mean_window_fc(cov[0, 0, 0], res[0, 0, 0]); lm = np.log(power[0, 0, 1].mean(0) / power[0, 0, 0].mean(0)); ml = np.log(power[0, 0, 1] / power[0, 0, 0]).mean(0)
    out["checks"]["definitions"] = dict(covariance_average_minus_mean_window_fc_max=float(np.max(np.abs(F - mwf))), log_of_means_minus_mean_of_logs_max=float(np.max(np.abs(lm - ml))), fc_diagonal_is_one=bool(np.allclose(np.diag(F), 1.0, atol=1e-12)),
                                        pass_=bool(np.max(np.abs(F - mwf)) > 1e-6 and np.max(np.abs(lm - ml)) > 1e-6 and np.allclose(np.diag(F), 1.0, atol=1e-12)))
    # 3. refusals: fewer keys than declared, a missing window in the stacked arrays, a nonfinite covariance, a duplicated cell, an incomplete design
    refs = {}
    def refuses(name, fn):
        try:
            fn(); refs[name] = dict(refused=False)
        except ValueError as e:
            refs[name] = dict(refused=True, reason=str(e)[:160])
    refuses("seven_keys", lambda: estimands(cov[:7], power[:7], res[:7], an, states, arms)); bad = cov.copy(); bad[0, 0, 0, 0, 0, 0] = np.nan; refuses("nonfinite_covariance", lambda: estimands(bad, power, res, an, states, arms))
    refuses("power_of_other_shape", lambda: estimands(cov, power[:, :, :, :9], res, an, states, arms))
    sv_ = {s["label"]: s for s in cfg["states"]}; av_ = {a["arm"]: a["u_mv"] for a in cfg["arms"]}; kv_ = {k["key"]: k["x0_sha256"] for k in cfg["keys"]}; ba = an["baseline_arm"]
    views = [dict(id=f"k{k}{s}{a}", key=k, state=s, arm=a, reference=(None if a == ba else f"k{k}{s}{ba}"), shadow_chain="x", cn_mu=np.ones(N_NODES), bold_mu=np.ones(N_NODES), resolved=np.ones(N_NODES, bool), resolved_own=np.ones(N_NODES, bool),
                  resolved_rate=np.ones(N_NODES, bool), resolved_drive=np.ones(N_NODES, bool), unresolved=dict(normalization_unassessed=[], low_band_flag=[], windows_flagged_at_target=0), u_mv=av_[a], mv_equivalent=sv_[s]["mv_equivalent"], dp_per_s=sv_[s]["dp_per_s"], x0_sha=kv_[k],
                  npz_sha256=f"archive of k{k}{s}{a}", normalization_sha256=(f"means of k{k}{s}{a}" if a == ba else None), reference_npz_sha256=(None if a == ba else f"archive of k{k}{s}{ba}"), reference_means_sha256=(None if a == ba else f"means of k{k}{s}{ba}"),
                  cov=cov[0, 0, 0], cov_own=cov[0, 0, 0], power=power[0, 0, 0], power_own=power[0, 0, 0], power_rate=power[0, 0, 0], power_drive=power[0, 0, 0], regime={}, lineage=dict(attempts=1)) for k in [x["key"] for x in cfg["keys"]] for s in states for a in arms]
    ok_design = design(views, cfg); refuses("two_records_of_one_cell", lambda: design(views + [views[0]], cfg)); refuses("incomplete_design", lambda: design(views[:-1], cfg))
    v2 = [dict(v) for v in views]; v2[1]["reference"] = "another"; refuses("arm_of_another_baseline", lambda: design(v2, cfg)); v3 = [dict(v) for v in views]; v3[2]["shadow_chain"] = "y"; refuses("shadow_chain_of_an_arm_differs", lambda: design(v3, cfg))
    def changed(i, **kw):
        w = [dict(v) for v in views]; w[i].update(kw); return w
    refuses("record_outside_the_declared_design", lambda: design(views + [dict(views[0], id="extra", key=9999)], cfg)); refuses("record_of_an_undeclared_state", lambda: design(views + [dict(views[0], id="extra", state="T9")], cfg))
    refuses("tonic_increment_differs_from_the_configuration", lambda: design(changed(4, dp_per_s=views[4]["dp_per_s"] + 1e-9), cfg)); refuses("tonic_offset_differs_from_the_configuration", lambda: design(changed(4, mv_equivalent=views[4]["mv_equivalent"] + 0.5), cfg))
    refuses("polarization_differs_from_the_configuration", lambda: design(changed(1, u_mv=0.25), cfg)); refuses("initial_vector_differs_from_the_configuration", lambda: design(changed(0, x0_sha="0" * 64), cfg))
    refuses("arm_on_the_means_of_another_record", lambda: design(changed(1, reference_means_sha256="other means"), cfg)); refuses("arm_on_another_archive", lambda: design(changed(2, reference_npz_sha256="other archive"), cfg))
    out["checks"]["refusals"] = dict(refs, complete_design_shape=list(ok_design["cov"].shape), pass_=bool(all(v["refused"] for v in refs.values()) and ok_design["cov"].shape[:3] == (len(cfg["keys"]), len(states), len(arms))))
    # 4. admission of the saved baseline and arm of the in-process witnesses, the worker's trajectory arrays against this script and against the reference calculator, and refusals of altered copies
    W = Path(__file__).resolve().parent / "cache_noise_ensemble" / "r1_scratch" / "witness_tdcslong"; rec = {}
    for lab, d in (("baseline", W / "continuation" / "out_U"), ("arm", W / "arm" / "out")):
        rps = sorted((d / "results").glob("*.json")) if (d / "results").is_dir() else []
        if not rps:
            rec[lab] = dict(pass_=False, problem="saved record of the in-process witnesses absent: run r1_tdcslong_check.py check first"); continue
        cid = json.loads(rps[0].read_text())["id"]; case = json.loads((d / "continuation" / (cid + ".json")).read_text())["genesis"]["case"]; v = admit_record(d, case, windows=len(case["windows"])); s_ = SIGNALS.index("bold_ref"); F, C = trajectory_fc(v["cov"], v["worker"]["fc_status"][s_] == 0)
        wf = np.where(v["worker"]["fc_status"][s_][:, None] == 0, v["worker"]["traj_fc"][s_], np.nan); wf = np.where(v["worker"]["fc_status"][s_][None, :] == 0, wf, np.nan)
        agg = ref.aggregate_trajectories(v["cov"][None, None, None], expected_windows=v["windows"]); pw = ref.power_effects(np.stack([v["power"], v["power"]])[None, None], 0, expected_windows=v["windows"])
        dev = dict(trajectory_covariance=_agree(C, v["worker"]["traj_cov"][s_]), trajectory_fc=_agree(F, wf), trajectory_power=_agree(v["power"].mean(0), v["worker"]["traj_power"][s_]), mean_window_fc=_agree(mean_window_fc(v["cov"], v["worker"]["fc_status"][s_] == 0), np.where(np.isfinite(wf), v["worker"]["meanwin_fc"][s_], np.nan)),
                   reference_fc=_agree(F, agg["fc"][0, 0, 0]), reference_mean_window_fc=_agree(mean_window_fc(v["cov"], np.ones(N_NODES, bool)), agg["secondary_mean_window_fc"][0, 0, 0]), reference_mean_power=_agree(v["power"].mean(0), pw["mean_power"][0, 0, 0]),
                   covariance_diagonal_against_window_power=float(np.max(np.abs(np.diagonal(v["cov"], axis1=-2, axis2=-1) / v["power"] - 1.0))))
        alt = {}
        def alt_(name, mutate):
            import shutil, tempfile
            with tempfile.TemporaryDirectory(prefix="tn0486_tdcslong_rep_") as tmp:
                for sub in ("results", "records", "continuation", "norm"):
                    if (d / sub).is_dir():
                        shutil.copytree(d / sub, Path(tmp) / sub)
                c2 = json.loads(json.dumps(case)); m_ = mutate(Path(tmp), c2); c2 = m_ if isinstance(m_, dict) else c2
                try:
                    admit_record(tmp, c2, windows=len(case["windows"])); alt[name] = dict(refused=False)
                except (ValueError, KeyError) as e:
                    alt[name] = dict(refused=True, reason=str(e)[:140])
        def edit(p, fn):
            o = json.loads(p.read_text()); fn(o); p.write_text(json.dumps(o))
        alt_("result_not_ok", lambda t, c: edit(t / "results" / (cid + ".json"), lambda o: o.update(status="witness_failed"))); alt_("failed_witness", lambda t, c: edit(t / "results" / (cid + ".json"), lambda o: o["witnesses"].update(observer_identity=False)))
        alt_("other_case", lambda t, c: dict(c, release="other")); alt_("continuation_truncated", lambda t, c: edit(t / "continuation" / (cid + ".json"), lambda o: o["segments"].pop()))
        alt_("continuation_stream_hash_changed", lambda t, c: edit(t / "continuation" / (cid + ".json"), lambda o: o["segments"][3].update(state="0" * 64))); alt_("archive_byte_changed", lambda t, c: (t / "records" / (cid + ".npz")).write_bytes((t / "records" / (cid + ".npz")).read_bytes()[:-1] + b"x"))
        alt_("other_tonic_increment", lambda t, c: edit(t / "results" / (cid + ".json"), lambda o: o["tonic"].update(dp_per_s=61.54))); alt_("attempts_miscounted", lambda t, c: edit(t / "results" / (cid + ".json"), lambda o: o["continuation"].update(attempts=o["continuation"]["attempts"] + 1)))
        alt_("sidecar_worker_pin_zeroed", lambda t, c: edit(t / "records" / (cid + ".json"), lambda o: o["meta"]["pins"].update({WORKER: "0" * 64})))
        def other_genesis_pins(t, c):                                           # the continuation record under other pins, with the result naming its new hash: only the pins differ from the archive's
            edit(t / "continuation" / (cid + ".json"), lambda o: o["genesis"]["pins"].update({WORKER: "0" * 64})); edit(t / "results" / (cid + ".json"), lambda o: o["continuation"].update(sha256=sha(t / "continuation" / (cid + ".json"))))
        alt_("genesis_of_other_worker_pins", other_genesis_pins)
        try:                                                                    # the saved record against the pins of a manifest that names another worker
            admit_record(d, case, windows=len(case["windows"]), pins=dict(json.loads((d / "records" / (cid + ".json")).read_text())["meta"]["pins"], **{WORKER: "0" * 64})); alt["manifest_of_another_worker"] = dict(refused=False)
        except ValueError as e:
            alt["manifest_of_another_worker"] = dict(refused=True, reason=str(e)[:140])
        rec[lab] = dict(id=cid, admitted=True, state=v["state"], arm=v["arm"], reference=v["reference"], lineage=v["lineage"], resolved_parcels=int(v["resolved"].sum()), deviations=dev, altered=alt, windows=v["windows"],
                        pass_=bool(max(v_ for k_, v_ in dev.items() if k_ != "covariance_diagonal_against_window_power") <= AGREE and dev["covariance_diagonal_against_window_power"] <= 1e-10 and all(a["refused"] for a in alt.values())))
    out["checks"]["records"] = dict(rec, pass_=bool(all(v.get("pass_") for v in rec.values())))
    # 5. the admission of the two phases and the whole report on the saved records of the fixture, and refusals of altered phases
    out["checks"]["phases"] = phase_witnesses()
    # 6. the attempt lineage of a ledger through admit_phase on stand-in phase folders: valid histories, a resume among them, and refusals
    out["checks"]["attempt_lineage"] = lineage_witnesses()
    out["wall_s"] = time.time() - t0; out["pass_all"] = bool(all(v["pass_"] for v in out["checks"].values()))
    try:
        import resource; out["process_peak_rss_gb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9
    except Exception:
        out["process_peak_rss_gb"] = None
    Path(output).write_text(json.dumps(clean(out), indent=1)); print(json.dumps({k: v["pass_"] for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"]); return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); ap.add_argument("--witness", action="store_true"); ap.add_argument("--report"); ap.add_argument("--output")
    a = ap.parse_args()
    if a.witness:
        sys.exit(0 if witness_main(a.output or str(NOTES / "report_witness.json"))["pass_all"] else 1)
    elif a.report and a.output:
        report_main(a.report, a.output)
    else:
        ap.error("use --witness or --report <config-sha256> --output <file>")
