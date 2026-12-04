"""Analysis-only report for the PING+ dose sweep (r1_tdcsdose.py); no simulation driver is imported or executed.

Admission (complete closed block only): block fit_tdcsdose with its pinned queue, manifest and ledger; every queued case's IC, arm and
dose against the dose table below, in the declared order; target 25, no filter; windows, normalization, length and onset equal to the
accepted PING+ case; the matched block-N native of its IC; the explicit release; worker pins equal to the manifest's, including the
accepted driver r1_tdcs.py of bc0c9ba; report pins equal to this script and r1_tdcs_report.py; checks and fixture passing on the pins;
one block opening and completion, every job started once in queue order and completed after its start, at most the declared number of
concurrent jobs, no failed, skipped or stopped job; 82 physical nodes and no negative delivered sample per record. Record checks reuse
r1_tdcs_report.load_admitted_record, load_matched_reference and fixed_native_view unchanged.

Scoring (Kaiti's notes/2026-11-27_kaiti_tdcs_followup/README.md, 55abffe and b2a9079): r1_tdcs_report.compare per record and window
(rate, drive, own-normalized and fixed-native BOLD powers and signed FC, carrier and regime diagnostics, components, window variability),
plus
  - log(P_dose / P_native) per window where both target powers are resolved (finite, positive, not low-band flagged); the IC estimate is
    the mean of its two window log ratios and is marked incomplete, with its count, when a window is unresolved; both IC estimates and
    their equal-IC mean, which is not formed across ICs with different regime flags. Endpoints: target rate ISO power (generation) and
    fixed-native BOLD ISO power (observation); own-normalized BOLD, drive ISO power and the mean drive of the normalization interval
    separately;
  - archived Hann band powers below 0.01 Hz and in 0.1-1 Hz beside ISO, for rate, local, incoming and drive (BOLD outside ISO is not
    archived and stays unavailable);
  - physical-rate RMS, 25-60 Hz raw-rate power and carrier estimates as amplitude and regime evidence; the modal envelope and the
    Kuramoto order are unpolarized-chart projection diagnostics;
  - regional mean incoming-input change from the archived delivered-input means (p + C; the tonic input p cancels in the paired
    difference), cross-checked against G W (mean-rate change);
  - cross-IC correlation of the target-edge change vectors (rate, BOLD, fixed-native BOLD), None when undefined; non-target power-change
    distributions; the continuous regime evidence of every record and window (raw-rate RMS and 25-60 Hz power ratios, carrier
    frequencies and statuses) with a flag for an order-of-magnitude change (target 25-60 Hz raw-rate power ratio outside [0.1, 10]) or a
    native-assessed crossing carrier unassessed under the dose, declared before production; a carrier that persists under the dose may
    be forced by network input and is not evidence of autonomous cycling;
  - the accepted +0.05 and +0.10 mV records of bc0c9ba as earlier observations, read from their admitted report with its hash.
Windows are repeated measurements within two trajectories and shared natives make dose contrasts dependent: ranges and directions, no
confidence intervals.

    ../.venv/bin/python r1_tdcsdose_report.py --witness [--output evidence.json]
    ../.venv/bin/python r1_tdcsdose_report.py --report BLOCK_DIR --release RELEASE --output report.json
"""
from __future__ import annotations
import argparse, copy, json, tempfile
from pathlib import Path
import numpy as np
import r1_tdcs_report as tr

ROOT = tr.ROOT; TARGET = tr.TARGET; sha = tr.sha; require = tr.require; read_json = tr.read_json; clean = tr.clean
BLOCK = "fit_tdcsdose"; ACCEPTED_DRIVER = ("manuscript/code/ping/r1_tdcs.py", "89b53322263f29fd329474bda9824aec318a22c06568f9a00f16e272d4181c3b")
DOSES = (("neg010", -0.10), ("pol025", 0.25), ("neg025", -0.25), ("pol050", 0.50), ("neg050", -0.50), ("pol100", 1.00)); ICS = (1402, 1401)
DECLARED = [(ic, a, u) for ic in ICS for a, u in DOSES]
NATIVES = {1402: ("notes/2026-10-22_klaus_natc/records/s3b_q2nnative_a1_b-1.5_ell0.45_ic1402_dt0.25ms.npz", "f9df43a4448b596aff9518290e59c98e1ab0b9ecdd5433c5d8aee74f3bc41dba"),
           1401: ("notes/2026-10-22_klaus_natc/records/s3b_q2nnative_a1_b-1.5_ell0.45_ic1401_dt0.25ms.npz", "0e72935a7e0b0a9a067f0b148bdcbd1205e2ee7cfea1d65ff4a33e1c117fb03b")}
TIMING = dict(windows=[[400.0, 1400.0], [1400.0, 2400.0]], norm=[400.0, 2400.0], T=2400.0,
              onset=dict(shadow_end=400.0, ramp_end=600.0, t_total=3000.0, t_retain0=600.0, windows_abs=[[1000.0, 2000.0], [2000.0, 3000.0]], norm_abs=[1000.0, 3000.0]))
EARLIER = ("notes/2026-11-27_klaus_tdcs/analysis_report.json", "3f70ad9f0b8f2ff9b59dfe5b3a6d1bb6b01f081ffe76c451fda0b683bf7d0cee", "bc0c9ba")
REPORT_FILES = ("manuscript/code/ping/r1_tdcsdose_report.py", "manuscript/code/ping/r1_tdcs_report.py")
SPEC_SIGNALS = ("rate", "local", "incoming", "drive"); SPEC_BANDS = ("[0,0.01)Hz", "[0.01,0.1)Hz", "[0.1,1)Hz", "[1,5)Hz")   # archived half-open Hann bands; the primary ISO endpoint uses the inclusive [0.01,0.1] coefficient band
EXTRA = ("bandpow", "env_power", "delivered_mean", "fast_bandpow", "rate_window", "f_cross", "carrier_status")
REGIME_GAMMA = (0.1, 10.0)
ENDPOINTS = ("rate_iso", "bold_fixed_iso", "bold_own_iso", "drive_iso")


# ------------------------------------------------------------------ admission ---------------------------------------------------------
def admit_dose(block, release, root=ROOT, declared=DECLARED, natives=NATIVES):
    require(isinstance(release, str) and bool(release.strip()), "Explicit reviewed release required")
    block = Path(block).resolve(); root = Path(root).resolve()
    man = read_json(block / "manifest.json"); queue = read_json(block / "queue.json")["queue"]; rows = read_json(block / "ledger.json")["rows"]
    require(man.get("block") == BLOCK and queue, "Wrong or empty block")
    ids = [c["id"] for c in queue]
    require(len(ids) == len(set(ids)) and ids == man.get("ids"), "Declared ids missing, duplicated or out of order")
    require([tr.declared_identity(c) for c in queue] == man.get("declared"), "Declared arm/branch/dose/realization differs from the manifest")
    require([(c.get("ic"), c["filter"]["arm"], c["field"]["u_mv"]) for c in queue] == [tuple(x) for x in declared], "Queued IC/arm/dose order differs from the dose table")
    require({c["id"]: c["native_reference"] for c in queue} == man.get("native_references"), "Declared reference mapping differs")
    require(all(c.get("release") is None for c in queue), "Queue is not an unbound prospective queue")
    qsha = sha(block / "queue.json"); require(qsha == man.get("queue_sha256"), "Queue hash differs")
    pins = man.get("pins", {}); require(pins, "Source pins absent")
    for path, expected in pins.items():
        require(sha(tr.repo_path(path, root)) == expected, f"Source pin differs: {path}")
    require(pins.get(man["driver"]) == man.get("driver_sha256") == sha(tr.repo_path(man["driver"], root)), "Driver pin differs")
    require(pins.get(ACCEPTED_DRIVER[0]) == ACCEPTED_DRIVER[1], "Accepted driver pin differs from release bc0c9ba")
    rp_ = man.get("report_pins", {}); require(set(rp_) == set(REPORT_FILES) and all(sha(ROOT / f) == rp_[f] for f in REPORT_FILES), "Report pins differ from this report")
    for name in ("checks", "fixture"):
        d = read_json(block / (name + ".json")); require(d.get("pass_all") is True and d.get("pins") == pins, f"{name} did not pass on the release pins")
    workers = int(man.get("runtime", {}).get("workers", 1))
    opens = [r for r in rows if r.get("kind") == "block_open"]; ends = [r for r in rows if r.get("kind") == "block_done"]
    require(len(opens) == len(ends) == 1, "Exactly one block opening and completion required")
    op, en = opens[0], ends[0]
    require(rows[0] == op and rows[-1] == en and op.get("block") == en.get("block") == man["block"] and op.get("release") == en.get("release") == release, "Release/block boundary mismatch")
    require(op.get("queue_sha") == qsha and op.get("manifest_sha") == sha(block / "manifest.json") and op.get("pins") == pins and op.get("report_pins") == rp_, "Ledger release pins differ")
    require(op.get("workers") == workers, "Ledger worker count differs from the manifest")
    require(en.get("stopped", "missing") is None, "Stopped/incomplete block cannot be reported as complete")
    require(not any(r.get("kind") in ("job_failed", "job_skipped", "submissions_stopped") for r in rows), "Failed/skipped jobs in complete report")
    starts = [r for r in rows if r.get("kind") == "job_start"]; done = [r for r in rows if r.get("kind") == "job_done"]
    require([r.get("job") for r in starts] == ids, "Starts do not follow the declared queue order")
    require(sorted(r.get("job") for r in done) == sorted(ids) and len(done) == len(ids), "Completions do not match the declared queue")
    sb = {r["job"]: r for r in starts}; db = {r["job"]: r for r in done}; running = 0; peak = 0
    for r in rows:
        running += (r.get("kind") == "job_start") - (r.get("kind") == "job_done"); peak = max(peak, running)
        require(running >= 0, "Completion precedes submission")
    require(all(rows.index(sb[i]) < rows.index(db[i]) for i in ids), "Job completion precedes submission")
    require(peak <= workers, f"{peak} concurrent jobs exceed the declared {workers}")
    for folder, suffix in (("cases", ".json"), ("results", ".json"), ("records", ".npz")):
        require({p.stem for p in (block / folder).glob("*" + suffix)} == set(ids), f"Undeclared or missing {folder}")
    admitted = []; refs = {}
    for queued in queue:
        c = dict(queued, release=release); cid = c["id"]; cp = block / "cases" / (cid + ".json"); st, dn = sb[cid], db[cid]
        require(read_json(cp) == c and st.get("case_sha") == sha(cp), "Submitted case differs from queue/release/start hash")
        require(c.get("branch") == "plus" and c.get("block") == man["block"] and c["field"].get("target") == c["filter"].get("target") == TARGET and not c["filter"].get("hp") and c["filter"].get("kind") == 0, "Branch/block/target/filter differs")
        require(all(c.get(k) == TIMING[k] for k in ("windows", "norm", "T")) and all(c["onset"].get(k) == v for k, v in TIMING["onset"].items()), "Windows, normalization, length or onset differ")
        nat = natives[c["ic"]]; nr = c["native_reference"]
        require(nr.get("archive") == nat[0] and nr.get("npz_sha256") == nat[1] and nr.get("self") is False and nr.get("realization") == c["ic"], "Native reference differs from the matched block-N native")
        res = read_json(block / "results" / (cid + ".json")); record = tr.load_admitted_record(block, c, res, dn, st, pins)
        require(not physical_problems(block / "records" / (cid + ".npz"), c, res), "Physical or delivery acceptance failed: " + "; ".join(physical_problems(block / "records" / (cid + ".npz"), c, res)))
        native = tr.load_matched_reference(c, pins, root); tr.fixed_native_view(record, native)
        key = (nr["archive"], nr["npz_sha256"]); refs.setdefault(key, native); admitted.append((record, refs[key]))
    return admitted, dict(block=str(block), release=release, declared=len(ids), admitted=len(admitted), partial=False, max_concurrent=peak, workers=workers,
                          manifest_sha256=sha(block / "manifest.json"), queue_sha256=qsha, ledger_sha256=sha(block / "ledger.json"), script_sha256=sha(__file__), report_pins=rp_, pins=pins)


PHYS_ZERO = ("nnegdeliv_total", "nneg_onset", "stage_neg_onset", "stage_neg_retained")
PHYS_MIN = ("dmin_onset", "dmin_retained", "stage_min_onset", "stage_min_retained", "sender_delivered_min")


def physical_problems(npz, c, res):
    """Read from the admitted archive (hash already verified): archived dose and target, 82 physical nodes, zero post-step and RK4-stage
    negative delivered counts, finite positive delivered minima; and the worker result fields cross-checked against those arrays."""
    pr = []; ng = res.get("negative_delivered_rate_samples") or {}
    with np.load(npz, allow_pickle=False) as z:
        missing = [k for k in ("field_u_mv", "physical_ok") + PHYS_ZERO + PHYS_MIN if k not in z.files]
        if missing:
            return [f"archive lacks {missing}"]
        if float(z["field_u_mv"][0]) != float(c["field"]["u_mv"]) or c["field"]["target"] != TARGET:
            pr.append("archived dose or target differs")
        phys = np.asarray(z["physical_ok"], bool)
        if phys.shape != (82,) or not phys.all():
            pr.append(f"{int(phys.sum())} of 82 nodes physical in the archive")
        pr += [f"archive {k} nonzero" for k in PHYS_ZERO if not np.all(np.asarray(z[k]) == 0)]
        pr += [f"archive {k} not finite and positive" for k in PHYS_MIN if not (np.all(np.isfinite(np.asarray(z[k], float))) and np.all(np.asarray(z[k], float) > 0))]
        cross = dict(physical_ok_nodes=(res.get("physical_ok_nodes"), int(phys.sum())), negative_total=(ng.get("total"), int(np.sum(z["nnegdeliv_total"]))),
                     negative_onset=(ng.get("onset_phase"), int(np.sum(z["nneg_onset"]))), stage_onset=(ng.get("stage_onset"), int(np.sum(z["stage_neg_onset"]))),
                     stage_retained=(ng.get("stage_retained"), int(np.sum(z["stage_neg_retained"]))), delivered_min=((res.get("delivered_min") or {}).get("min"), float(np.min(z["sender_delivered_min"]))))
    pr += [f"result {k} {a!r} differs from archive {b!r}" for k, (a, b) in cross.items() if a != b]
    return pr


# ------------------------------------------------------------------ scoring -----------------------------------------------------------
def extra_arrays(provenance):
    p = Path(provenance["archive"]); require(sha(p) == provenance["sha256"], "Archive changed after admission")
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in EXTRA if k in z.files}


def lr(a, b):
    return float(np.log(a / b)) if (a is not None and b is not None and np.isfinite(a) and np.isfinite(b) and a > 0 and b > 0) else None


def band_index(case, band):
    bands = case.get("fast_measurement", {}).get("bands_hz") or []; m = [i for i, b in enumerate(bands) if list(b) == list(band)]
    return m[0] if len(m) == 1 else None


def endpoint_views(record, native):
    fx = tr.fixed_native_view(record, native); nb = tr.fixed_native_view(native, native, is_reference=True); okr = record["bold_status"] == 0; okn = native["bold_status"] == 0
    ones = np.ones(record["power"].shape[2], bool)
    return dict(rate_iso=(record["power"][0], record["flags"][0], ones, native["power"][0], native["flags"][0], ones),
                drive_iso=(record["power"][1], record["flags"][1], ones, native["power"][1], native["flags"][1], ones),
                bold_own_iso=(record["power"][2], record["flags"][2], okr, native["power"][2], native["flags"][2], okn),
                bold_fixed_iso=(fx[1], fx[2], fx[3], nb[1], nb[2], nb[3]))


def record_metrics(record, native, cr, W, G):
    t = TARGET; ex = extra_arrays(record["provenance"]); exn = extra_arrays(native["provenance"]); views = endpoint_views(record, native); out = dict(windows=[])
    gi, gin = band_index(record["case"], (25.0, 60.0)), band_index(native["case"], (25.0, 60.0))
    for w in range(2):
        row = dict(window=w + 1, endpoints={}, adjacent_bands={}, incoming={}, regime={}, rate={})
        for name, (P, F, OK, Pn, Fn, OKn) in views.items():
            res_t = bool(OK[t] and np.isfinite(P[w, t]) and P[w, t] > 0 and not F[w, t]); res_n = bool(OKn[t] and np.isfinite(Pn[w, t]) and Pn[w, t] > 0 and not Fn[w, t])
            nt = [lr(P[w, i], Pn[w, i]) for i in range(P.shape[1]) if i != t and OK[i] and OKn[i] and not F[w, i] and not Fn[w, i]]
            row["endpoints"][name] = dict(target=float(P[w, t]) if OK[t] else None, native_target=float(Pn[w, t]) if OKn[t] else None, resolved=res_t, native_resolved=res_n,
                                          log_ratio=lr(P[w, t], Pn[w, t]) if (res_t and res_n) else None, nontarget_log_ratio=tr.distribution([x for x in nt if x is not None]))
        if "bandpow" in ex and "bandpow" in exn:
            for si, sn in enumerate(SPEC_SIGNALS):
                row["adjacent_bands"][sn] = {}
                for bi, bn in enumerate(SPEC_BANDS):
                    a, b = ex["bandpow"][w, si, bi], exn["bandpow"][w, si, bi]
                    row["adjacent_bands"][sn][bn] = dict(target=float(a[t]), native_target=float(b[t]), log_ratio=lr(a[t], b[t]),
                                                         nontarget_log_ratio=tr.distribution([lr(a[i], b[i]) for i in range(a.size) if i != t and lr(a[i], b[i]) is not None]))
        row["adjacent_bands"]["BOLD"] = dict(available=False, reason="BOLD is archived only as ISO-band coefficients; drive band powers above are its input")
        row["adjacent_bands"]["note"] = "archived half-open Hann periodogram bands [lo, hi); the [0.01,0.1) row differs from the inclusive primary ISO band [0.01,0.1] of the endpoints"
        rm, rmn = ex["rate_window"][w, :, 0], exn["rate_window"][w, :, 0]
        row["rate"] = dict(target_mean=float(rm[t]), native_target_mean=float(rmn[t]), target_mean_change=float(rm[t] - rmn[t]), target_mean_rel=float(rm[t] / rmn[t] - 1.0),
                           target_rms=float(ex["rate_window"][w, t, 1]), native_target_rms=float(exn["rate_window"][w, t, 1]), target_rms_log_ratio=lr(ex["rate_window"][w, t, 1], exn["rate_window"][w, t, 1]),
                           scope="physical raw-rate mean and demeaned RMS: primary amplitude evidence")
        if "delivered_mean" in ex and "delivered_mean" in exn:
            for lab, k in (("window", w), ("normalization_interval", 2)):
                d = ex["delivered_mean"][k] - exn["delivered_mean"][k]
                rr = (ex["rate_window"][w, :, 0] - exn["rate_window"][w, :, 0]) if lab == "window" else None
                cross = (G * (W @ rr)) if rr is not None else None
                row["incoming"][lab] = dict(target_change=float(d[t]), nontarget_change=tr.distribution(np.delete(d, t)), per_region_change=d,
                                            transmission_identity_max_abs=(float(np.max(np.abs(d - cross))) if cross is not None else None),
                                            scope="mean delivered input p + C, paired difference (p fixed): the incoming mean change, including the transmitted change of the target's mean rate")
        gam = (float(ex["fast_bandpow"][w, 0, gi, t]) if gi is not None else None, float(exn["fast_bandpow"][w, 0, gin, t]) if gin is not None else None)
        gr = (gam[0] / gam[1]) if (gam[0] is not None and gam[1] is not None and gam[1] > 0) else None
        car_t, car_n = int(ex["carrier_status"][w, t]) if "carrier_status" in ex else None, int(exn["carrier_status"][w, t]) if "carrier_status" in exn else None
        reasons = ([f"25-60 Hz power ratio {gr:.3g} outside [{REGIME_GAMMA[0]}, {REGIME_GAMMA[1]}]"] if (gr is not None and not (REGIME_GAMMA[0] <= gr <= REGIME_GAMMA[1])) else []) + \
                  (["native-assessed crossing carrier unassessed under the dose"] if (car_n == 0 and car_t != 0) else [])
        cc = cr["windows"][w]["regime"].get("compact_carrier") or {}
        row["regime"] = dict(target_gamma_25_60_power=gam[0], native_target_gamma_25_60_power=gam[1], target_gamma_ratio=gr, crossing_carrier_status=car_t, native_crossing_carrier_status=car_n,
                             target_crossing_carrier_hz=float(ex["f_cross"][w, t]) if car_t == 0 else None, native_target_crossing_carrier_hz=float(exn["f_cross"][w, t]) if car_n == 0 else None,
                             compact_target_f_hz=cc.get("target_f_hz"), regime_review_screen=bool(reasons), screen_reasons=reasons,
                             rule=f"regime-review screen, not a demonstrated dynamical transition: set when the target 25-60 Hz raw-rate power ratio lies outside [{REGIME_GAMMA[0]}, {REGIME_GAMMA[1]}] or a native-assessed crossing carrier is unassessed under the dose; declared before production; a persisting carrier may be network-forced and does not establish autonomous cycling")
        row["unpolarized_chart_diagnostics"] = dict(target_envelope_iso_power=float(ex["env_power"][w, t]) if "env_power" in ex else None, native_target_envelope_iso_power=float(exn["env_power"][w, t]) if "env_power" in exn else None,
                                                    label="modal envelope projected on the unpolarized chart: a projection diagnostic, not a physical amplitude under the voltage offset")
        out["windows"].append(row)
    mu, mun = record["mu"][t], native["mu"][t]
    out["mean_drive_normalization_interval"] = dict(target=float(mu) if record["bold_status"][t] == 0 else None, native_target=float(mun) if native["bold_status"][t] == 0 else None,
                                                    log_ratio=lr(mu, mun) if (record["bold_status"][t] == 0 and native["bold_status"][t] == 0) else None)
    return out


def ic_estimate(vals):
    ok = [v for v in vals if v is not None]
    return dict(window_log_ratios=vals, resolved_windows=len(ok), complete=len(ok) == len(vals), estimate=(float(np.mean(ok)) if len(ok) == len(vals) else None))


def regime_status(screens):
    return "unflagged" if not any(screens) else ("flagged" if all(screens) else "mixed")


def cross_ic(a, b):
    """Correlation of two target-edge change vectors with its availability derived from the returned value."""
    if not (a.get("available") and b.get("available")):
        return dict(r=None, defined=False, edges=None, reason="target seed unavailable in a record")
    if a["peer_nodes"] != b["peer_nodes"]:
        return dict(r=None, defined=False, edges=None, reason="peer masks differ")
    x, y = np.array(a["changes"], float), np.array(b["changes"], float); r = tr.correlation(x, y)
    return dict(r=r, defined=r is not None, edges=int(x.size), reason=(None if r is not None else ("constant change vector" if (np.std(x) <= 1e-12 or np.std(y) <= 1e-12) else "nonfinite or too few edges")))


def dose_summary(scored):
    by = {}
    for s in scored:
        by.setdefault(s["arm"], {})[s["ic"]] = s
    out = []
    for arm, u in DOSES:
        if arm not in by:
            continue
        d = dict(arm=arm, u_mv=u, ics={}, equal_ic_mean={}, cross_ic_target_edge_change={}, regime_screens={})
        for ic, s in sorted(by[arm].items(), key=lambda kv: ICS.index(kv[0])):
            scr = [bool(w["regime"]["regime_review_screen"]) for w in s["metrics"]["windows"]]; d["regime_screens"][str(ic)] = dict(windows=scr, status=regime_status(scr))
            d["ics"][str(ic)] = {e: dict(ic_estimate([w["endpoints"][e]["log_ratio"] for w in s["metrics"]["windows"]]), regime=regime_status(scr)) for e in ENDPOINTS}
            d["ics"][str(ic)]["target_rate_rms"] = dict(ic_estimate([w["rate"]["target_rms_log_ratio"] for w in s["metrics"]["windows"]]), regime=regime_status(scr))
            d["ics"][str(ic)]["mean_drive"] = s["metrics"]["mean_drive_normalization_interval"]["log_ratio"]
        flagged = [f"IC {ic} window {k + 1}" for ic, v in d["regime_screens"].items() for k, x in enumerate(v["windows"]) if x]
        for e in ENDPOINTS + ("target_rate_rms",):
            est = [d["ics"][str(ic)][e]["estimate"] for ic in ICS if str(ic) in d["ics"]]
            complete = len(est) == len(ICS) and all(x is not None for x in est)
            d["equal_ic_mean"][e] = dict(value=(float(np.mean(est)) if complete and not flagged else None),
                                         reason=(None if complete and not flagged else ("regime-review screen set in " + ", ".join(flagged) if flagged else "incomplete IC estimate")))
        if all(ic in by[arm] for ic in ICS):
            for name in ("rate", "BOLD", "BOLD_fixed_native"):
                ch = {ic: [by[arm][ic]["compare"]["windows"][w]["observables"][name]["target_seed"] for w in range(2)] for ic in ICS}
                rows = [dict(window=w + 1, **cross_ic(ch[ICS[0]][w], ch[ICS[1]][w])) for w in range(2)]
                if all(ch[ic][w].get("available") for ic in ICS for w in range(2)) and ch[ICS[0]][0]["peer_nodes"] == ch[ICS[1]][0]["peer_nodes"] == ch[ICS[0]][1]["peer_nodes"] == ch[ICS[1]][1]["peer_nodes"]:
                    mean = {ic: dict(available=True, peer_nodes=ch[ic][0]["peer_nodes"], changes=((np.array(ch[ic][0]["changes"], float) + np.array(ch[ic][1]["changes"], float)) / 2).tolist()) for ic in ICS}
                    wm = cross_ic(mean[ICS[0]], mean[ICS[1]])
                else:
                    wm = dict(r=None, defined=False, edges=None, reason="target seed unavailable or peer masks differ across windows")
                d["cross_ic_target_edge_change"][name] = dict(per_window=rows, window_mean=wm, scope="correlation over the target's peer edges of the two ICs' change vectors; undefined when a vector is constant or the masks differ")
        out.append(d)
    return out


def earlier_observations(root=ROOT):
    p = Path(root) / EARLIER[0]; h = sha(p); require(h == EARLIER[1], "Earlier admitted report hash differs")
    rep = read_json(p); out = []
    for c in rep["comparisons"]:
        iv = c["intervention"]
        if iv["branch"] != "plus" or iv["arm"] not in ("pol005", "pol010"):
            continue
        row = dict(arm=iv["arm"], u_mv=iv["u_mv"], ic=iv["realization"], windows=[])
        for w in c["windows"]:
            o = w["observables"]; row["windows"].append({e: lr(o[k]["power"]["target"], o[k]["power"]["native_target"]) for e, k in (("rate_iso", "rate"), ("bold_own_iso", "BOLD"), ("bold_fixed_iso", "BOLD_fixed_native"), ("drive_iso", "drive"))})
        row["ic_estimates"] = {e: ic_estimate([w[e] for w in row["windows"]]) for e in ENDPOINTS}; out.append(row)
    return dict(source=EARLIER[0], sha256=h, release=EARLIER[2], rows=out, scope="accepted bc0c9ba records, not rerun; log ratios recomputed from their admitted target powers")


def sc_matrix(root=ROOT):
    W = np.loadtxt(tr.repo_path("manuscript/code/data/sc_enigma82/strucMatrix_with_sctx.csv", root), delimiter=","); return W / np.max(abs(np.linalg.eigvalsh(W)))


def score(admitted, W, earlier=True, root=ROOT):
    scored = []
    for record, native in admitted:
        cr = tr.compare(record, native, W); c = record["case"]
        scored.append(dict(id=c["id"], arm=c["filter"]["arm"], u_mv=c["field"]["u_mv"], ic=c["ic"], compare=cr, metrics=clean(record_metrics(record, native, cr, W, float(c["G"])))))
    out = dict(records=[dict(id=s["id"], arm=s["arm"], u_mv=s["u_mv"], ic=s["ic"], metrics=s["metrics"], comparison=s["compare"]) for s in scored], doses=dose_summary(scored),
               scope="Matched-IC contrasts; the two windows are repeated measurements within a trajectory, regions are not independent replicates, and shared natives make dose contrasts dependent. "
                     "Ranges and directions only; the conditional 0.106 planning SE is not used. Idealized voltage offsets; no applied-current or montage conversion.")
    if earlier:
        out["earlier_observations"] = earlier_observations(root)
    return clean(out)


def report_block(block, release, root=ROOT):
    admitted, evidence = admit_dose(block, release, root)
    return dict(admission=clean(evidence), **score(admitted, sc_matrix(root), root=root))


def markdown_report(report):
    def f(x):
        return "—" if x is None else f"{x:+.3f}"
    def wl(e):
        return " / ".join(f(x) for x in e["window_log_ratios"])
    lines = ["# PING+ target-polarization dose sweep", "", f"Release `{report['admission']['release']}`: {report['admission']['admitted']} of {report['admission']['declared']} declared records admitted; "
             f"at most {report['admission']['max_concurrent']} concurrent workers.", "", report["scope"], "",
             "Target log(P_dose/P_native) per window (w1 / w2) and the within-IC mean; — marks an unresolved window or an incomplete IC estimate. The regime-review screen is not a demonstrated transition; "
             "IC summaries are labeled unflagged, mixed or flagged, and no equal-IC mean is formed when any window of a dose is screened.", "",
             "| Dose (mV) | Arm | IC | Rate ISO w1 / w2 | Rate ISO IC | Fixed-native BOLD ISO w1 / w2 | Fixed-native BOLD ISO IC | Rate RMS IC | Screen w1 / w2 | Regime label |",
             "|---:|---|---:|---|---:|---|---:|---:|---|---|"]
    for d in sorted(report["doses"], key=lambda x: x["u_mv"]):
        for ic in ICS:
            e = d["ics"].get(str(ic))
            if not e:
                continue
            sc = d["regime_screens"][str(ic)]
            lines.append(f"| {d['u_mv']:+.2f} | {d['arm']} | {ic} | {wl(e['rate_iso'])} | {f(e['rate_iso']['estimate'])} | {wl(e['bold_fixed_iso'])} | {f(e['bold_fixed_iso']['estimate'])} | "
                         f"{f(e['target_rate_rms']['estimate'])} | {' / '.join('screened' if x else 'clear' for x in sc['windows'])} | {sc['status']} |")
    for r in (report.get("earlier_observations") or {}).get("rows", []):
        e = r["ic_estimates"]
        lines.append(f"| {r['u_mv']:+.2f} | {r['arm']} (bc0c9ba, earlier) | {r['ic']} | {wl(e['rate_iso'])} | {f(e['rate_iso']['estimate'])} | {wl(e['bold_fixed_iso'])} | {f(e['bold_fixed_iso']['estimate'])} | — | — | earlier observation |")
    lines += ["", "| Dose (mV) | Equal-IC mean, rate ISO | Equal-IC mean, fixed-native BOLD ISO | Reason when not formed |", "|---:|---:|---:|---|"]
    for d in sorted(report["doses"], key=lambda x: x["u_mv"]):
        m = d["equal_ic_mean"]; lines.append(f"| {d['u_mv']:+.2f} | {f(m['rate_iso']['value'])} | {f(m['bold_fixed_iso']['value'])} | {m['rate_iso']['reason'] or m['bold_fixed_iso']['reason'] or ''} |")
    lines += ["", "The JSON retains per-window absolute and relative powers (own and fixed-native BOLD, rate, drive), the archived half-open bands [0,0.01), [0.01,0.1) and [0.1,1) Hz, mean incoming-input "
              "changes with their transmission cross-check, carrier and gamma-power regime evidence, unpolarized-chart envelope diagnostics, signed target and global FC comparisons, cross-IC "
              "correlations of target-edge changes with their availability, non-target distributions and the earlier +0.05/+0.10 mV observations.", ""]
    return "\n".join(lines)


# ------------------------------------------------------------------ witnesses ---------------------------------------------------------
def witnesses():
    """Scoring witnesses on saved native archives and synthetic admission witnesses around saved arrays; no simulation."""
    W = sc_matrix(); out = dict(script_sha256=sha(__file__)); nat = {ic: tr.load_reference(ROOT / NATIVES[ic][0], NATIVES[ic][1]) for ic in ICS}
    # self comparison: every log ratio, incoming change and adjacent-band ratio is exactly zero
    d = nat[1402]; dd = copy.deepcopy(d); dd["arrays"].update(cn_coef=d["coef"][2], cn_power=d["power"][2], cn_flag=d["flags"][2], cn_mu=d["mu"].copy(), cn_status=d["bold_status"].copy())
    cr = tr.compare(dd, d, W); m = clean(record_metrics(dd, d, cr, W, float(d["case"]["G"])))
    zeros = [w["endpoints"][e]["log_ratio"] for w in m["windows"] for e in ENDPOINTS] + [w["adjacent_bands"][s][b]["log_ratio"] for w in m["windows"] for s in SPEC_SIGNALS for b in SPEC_BANDS]
    inc = [w["incoming"]["window"]["target_change"] for w in m["windows"]] + [w["incoming"]["window"]["transmission_identity_max_abs"] for w in m["windows"]]
    require(all(z == 0.0 for z in zeros) and all(x == 0.0 for x in inc) and not any(w["regime"]["regime_review_screen"] for w in m["windows"]), "Self comparison is not exactly null")
    out["self_comparison_null"] = True
    # incomplete IC estimate: a flagged window leaves the IC estimate unformed and counted
    e1 = ic_estimate([0.1, None]); e2 = ic_estimate([0.1, 0.3])
    require(e1["estimate"] is None and not e1["complete"] and e1["resolved_windows"] == 1 and abs(e2["estimate"] - 0.2) < 1e-15, "Incomplete-window rule failed")
    fl = copy.deepcopy(dd); fl["flags"] = fl["flags"].copy(); fl["flags"][0, 1, TARGET] = True; mf = clean(record_metrics(fl, d, tr.compare(fl, d, W), W, float(d["case"]["G"])))
    require(mf["windows"][1]["endpoints"]["rate_iso"]["log_ratio"] is None and mf["windows"][0]["endpoints"]["rate_iso"]["log_ratio"] == 0.0, "Flagged window not unresolved")
    out["incomplete_window_rule"] = True
    # transmission identity on the two independent natives: the delivered-input mean change equals G W (mean-rate change)
    e1, e2 = extra_arrays(nat[1401]["provenance"]), extra_arrays(nat[1402]["provenance"]); G = float(d["case"]["G"]); idn = []
    for w in range(2):
        dlt = e1["delivered_mean"][w] - e2["delivered_mean"][w]; crs = G * (W @ (e1["rate_window"][w, :, 0] - e2["rate_window"][w, :, 0])); idn.append((float(np.max(np.abs(dlt - crs))), float(np.max(np.abs(dlt)))))
    out["transmission_identity_independent_natives"] = dict(max_abs_discrepancy=[a for a, _ in idn], max_abs_change=[b for _, b in idn])
    out["constant_vector_correlation_undefined"] = bool(tr.correlation(np.ones(81), np.arange(81.0)) is None)
    require(out["constant_vector_correlation_undefined"], "Constant correlation not undefined")
    out["summary_rules"] = summary_witnesses()
    out["admission"] = admission_witnesses()
    out["status"] = "pass"; out["scope"] = "Saved native coefficients and temporary synthetic metadata only; no simulations and no intervention evidence."
    return out


def _build(root, decl, mutate=None, workers=2, rows=None, arrays_mutate=None, result_mutate=None):
    """A consistent synthetic dose block around the saved IC-1402 native arrays; mutate(case) edits each queued case and arrays_mutate(arrays)
    each record archive before every hash is formed, result_mutate(result) edits the worker results, workers sets the declared worker count
    and rows(op, starts, dones, en) the ledger rows. Physical and delivery arrays the native lacks are added at their clean values."""
    src, src_sha = NATIVES[1402]; source = ROOT / src; require(sha(source) == src_sha, "Witness reference hash changed")
    nc = copy.deepcopy(read_json(source.with_suffix(".json"))["meta"]["case"])
    with np.load(source, allow_pickle=False) as z:
        arrays = {k: z[k] for k in tr.PRIMARY + ("bold_component_coef", "physical_ok") + EXTRA + PHYS_ZERO + PHYS_MIN if k in z.files}
    block = root / "block"; baseline = root / "baseline"
    for b in (block, baseline):
        for dname in ("cases", "results", "records"):
            (b / dname).mkdir(parents=True, exist_ok=True)
    def put(path, value):
        path.write_text(json.dumps(value, indent=2, allow_nan=False))
    def save(path, data, ident, meta):
        np.savez(path, **data); put(path.with_suffix(".json"), dict(identity=ident, schema={k: dict(shape=list(v.shape), dtype=str(v.dtype)) for k, v in data.items()}, npz_sha256=sha(path), meta=meta, raw_sources=[]))
    nc["id"] = "synthetic_native"; ncp = baseline / "cases" / (nc["id"] + ".json"); put(ncp, nc); nap = baseline / "records" / (nc["id"] + ".npz"); save(nap, arrays, {}, dict(case=nc))
    put(baseline / "results" / (nc["id"] + ".json"), dict(id=nc["id"], status="ok", npz_sha256=sha(nap)))
    nr = dict(id=nc["id"], archive="baseline/records/synthetic_native.npz", npz_sha256=sha(nap), case_sha256=sha(ncp), branch="plus", realization=1402, self=False)
    driver = root / "manuscript/code/ping/r1_tdcsdose.py"; driver.parent.mkdir(parents=True, exist_ok=True); driver.write_text("# Synthetic provenance witness only; not executable simulation evidence.\n")
    (root / ACCEPTED_DRIVER[0]).write_bytes((ROOT / ACCEPTED_DRIVER[0]).read_bytes())
    pins = {str(p.relative_to(root)): sha(p) for p in (driver, nap, ncp, nap.with_suffix(".json"))}; pins[ACCEPTED_DRIVER[0]] = ACCEPTED_DRIVER[1]
    cases = []
    for ic, arm, u in decl:
        c = copy.deepcopy(nc); c.update(id=f"synthetic_{arm}", variant=f"tdcsdose{arm}", block=BLOCK, branch="plus", release=None, native_reference=nr, ic=ic)
        c["field"] = dict(target=TARGET, u_mv=u); c["filter"] = dict(arm=arm, target=TARGET, hp=False, kind=0); c["carrier"] = dict(estimator="Synthetic mask witness only")
        if mutate:
            mutate(c)
        cases.append(c)
    put(block / "queue.json", dict(queue=cases)); qsha = sha(block / "queue.json"); rpins = {f: sha(ROOT / f) for f in REPORT_FILES}
    put(block / "manifest.json", dict(block=BLOCK, driver="manuscript/code/ping/r1_tdcsdose.py", driver_sha256=sha(driver), pins=pins, report_pins=rpins, ids=[c["id"] for c in cases],
                                      declared=[tr.declared_identity(c) for c in cases], native_references={c["id"]: c["native_reference"] for c in cases}, queue_sha256=qsha, runtime=dict(workers=workers)))
    for name in ("checks", "fixture"):
        put(block / (name + ".json"), dict(pass_all=True, pins=pins))
    release = "synthetic-release"; files = {}; starts = []; dones = []
    closure = dict(pass_=True, **{"pass": True}, waveform_max_rel=0., windows=[dict(cov_rel_frobenius=0., coef_max_abs_rel=0.) for _ in range(2)])
    cnw = dict(pass_=True, cn_mu_equal=True, cn_status_ok=True); cw = dict(within_bound=True); byp = dict(pass_=True); refmeta = {k: nr[k] for k in ("id", "archive", "npz_sha256")}
    for c in cases:
        sub = dict(c, release=release); cp = block / "cases" / (c["id"] + ".json"); put(cp, sub)
        meta = dict(case=sub, pins=pins, component_bold_closure=closure, c_witness=cw, bypass_witness=byp, native_reference=refmeta, common_normalization=dict(witness=cnw), fields=dict(encoded=["cn_mean"], unavailable="synthetic"))
        aa = {k: v.copy() for k, v in arrays.items()}; aa.update(cn_coef=arrays["coef"][2], cn_power=arrays["power"][2], cn_flag=arrays["flag"][2], cn_mu=arrays["bold_mu"].copy(), cn_status=arrays["bold_status"].copy(),
                                                            cn_mean=np.zeros((2, 82)), cn_mean_status=np.zeros((2, 82), dtype=np.int64), mean_drive=np.tile(arrays["bold_mu"], (3, 1)), field_u_mv=np.array([c["field"]["u_mv"]]))
        dm = np.asarray(arrays["sender_delivered_min"], float)
        for k in PHYS_ZERO:
            aa.setdefault(k, np.zeros(82))
        for k in PHYS_MIN:
            aa.setdefault(k, dm.copy())
        if arrays_mutate:
            arrays_mutate(aa)
        ap = block / "records" / (c["id"] + ".npz"); save(ap, aa, tr.identity(sub), meta); wit = {k: True for k in tr.WITNESSES}
        res = dict(id=c["id"], status="ok", branch="plus", arm=c["filter"]["arm"], npz_sha256=sha(ap), witnesses=wit, retention=dict(retired=True), component_bold_closure=closure, c_witness=cw, bypass_witness=byp,
                   fixed_normalization=cnw, native_reference=refmeta, physical_ok_nodes=int(np.sum(aa["physical_ok"])),
                   negative_delivered_rate_samples=dict(total=int(np.sum(aa["nnegdeliv_total"])), onset_phase=int(np.sum(aa["nneg_onset"])), stage_onset=int(np.sum(aa["stage_neg_onset"])), stage_retained=int(np.sum(aa["stage_neg_retained"]))),
                   delivered_min=dict(min=float(np.min(aa["sender_delivered_min"]))))
        if result_mutate:
            result_mutate(res)
        rp = block / "results" / (c["id"] + ".json"); put(rp, res); retp = ap.with_name(ap.stem + "_retention.json")
        put(retp, dict(archive=str(ap.with_suffix("")), identity=tr.identity(sub), intent=[], deleted=[], completed="synthetic"))
        starts.append(dict(kind="job_start", job=c["id"], case_sha=sha(cp))); dones.append(dict(kind="job_done", job=c["id"], exit_code=0, problems=[], npz_sha256=sha(ap), witnesses=wit, retention=dict(retired=True)))
        files[c["id"]] = (cp, rp, ap, retp)
    op = dict(kind="block_open", block=BLOCK, release=release, queue_sha=qsha, manifest_sha=sha(block / "manifest.json"), pins=pins, report_pins=rpins, workers=workers)
    en = dict(kind="block_done", block=BLOCK, release=release, stopped=None)
    put(block / "ledger.json", dict(rows=(rows(op, starts, dones, en) if rows else [op, starts[0], starts[1], dones[0], dones[1], en])))
    return block, release, {1402: (nr["archive"], nr["npz_sha256"])}, files, cases


def summary_witnesses():
    """dose_summary and markdown_report on synthetic scored records: a constant change vector is unavailable with its reason, differing window
    screens are labeled mixed and block the equal-IC mean, and earlier rows keep their IC in the IC column."""
    peers = list(range(81)); seed = lambda ch: dict(available=True, peer_nodes=peers, changes=list(ch))
    def rec(ic, screens, ch, lrs=(0.1, 0.2)):
        win = [dict(regime=dict(regime_review_screen=sc), endpoints={e: dict(log_ratio=l) for e in ENDPOINTS}, rate=dict(target_rms_log_ratio=l)) for sc, l in zip(screens, lrs)]
        cmp_ = dict(windows=[dict(observables={o: dict(target_seed=seed(ch)) for o in ("rate", "BOLD", "BOLD_fixed_native")}) for _ in range(2)])
        return dict(arm="pol025", ic=ic, u_mv=0.25, metrics=dict(windows=win, mean_drive_normalization_interval=dict(log_ratio=0.01)), compare=cmp_)
    rng = np.random.default_rng(5); v = rng.normal(size=81)
    d = dose_summary([rec(1402, [False, False], np.zeros(81)), rec(1401, [True, False], v)])[0]
    cx = d["cross_ic_target_edge_change"]["BOLD"]
    require(cx["per_window"][0]["r"] is None and cx["per_window"][0]["defined"] is False and cx["per_window"][0]["reason"] == "constant change vector" and cx["per_window"][0]["edges"] == 81, "Constant change vector labeled defined")
    require(d["regime_screens"]["1401"]["status"] == "mixed" and d["regime_screens"]["1402"]["status"] == "unflagged" and d["equal_ic_mean"]["rate_iso"]["value"] is None
            and "IC 1401 window 1" in d["equal_ic_mean"]["rate_iso"]["reason"] and d["ics"]["1401"]["rate_iso"]["regime"] == "mixed", "Mixed screens pooled or mislabeled")
    d2 = dose_summary([rec(1402, [False, False], v), rec(1401, [False, False], v + 0.1 * rng.normal(size=81))])[0]
    require(d2["equal_ic_mean"]["rate_iso"]["value"] is not None and abs(d2["equal_ic_mean"]["rate_iso"]["value"] - 0.15) < 1e-12 and d2["cross_ic_target_edge_change"]["rate"]["window_mean"]["defined"], "Clean dose not pooled")
    early = dict(rows=[dict(arm="pol010", u_mv=0.1, ic=1401, ic_estimates={e: ic_estimate([0.3, None]) for e in ENDPOINTS})])
    md = markdown_report(dict(admission=dict(release="w", admitted=2, declared=2, max_concurrent=2), scope="s", doses=[d], earlier_observations=early))
    row = next(l for l in md.splitlines() if "bc0c9ba" in l); cells = [x.strip() for x in row.strip("|").split("|")]
    require(cells[2] == "1401" and cells[4] == "—", "Earlier IC 1401 row misplaced or incomplete estimate shown")
    return dict(constant_vector_unavailable=True, mixed_screens_not_pooled=True, clean_dose_pooled=True, earlier_rows_in_ic_column=True)


def admission_witnesses():
    """A consistent two-record synthetic dose block with interleaved two-worker ledger rows is admitted; each refusal witness changes one
    property, consistently re-hashed where the property is a declared one, so that the dose-specific rule (not a stale hash) refuses it."""
    decl = [(1402, "neg010", -0.10), (1402, "pol025", 0.25)]; names = {}
    def refused(name, fn):
        try:
            fn()
        except (ValueError, KeyError, FileNotFoundError) as e:
            names[name] = f"{type(e).__name__}: {e}"
        else:
            raise AssertionError(f"Admission accepted: {name}")
    with tempfile.TemporaryDirectory(prefix="tn0486_tdcsdose_report_") as tmp:
        root = Path(tmp); block, release, natives, files, cases = _build(root, decl)
        adm, ev = admit_dose(block, release, root, declared=decl, natives=natives)
        require(len(adm) == 2 and ev["max_concurrent"] == 2, "Consistent synthetic two-worker block refused")
        sc = score(adm, sc_matrix(), earlier=False)
        require(all(w["endpoints"]["rate_iso"]["log_ratio"] == 0.0 and w["incoming"]["window"]["target_change"] == 0.0 for r in sc["records"] for w in r["metrics"]["windows"]), "Synthetic saved-array scoring is not null")
        def put(path, value):
            path.write_text(json.dumps(value, indent=2, allow_nan=False))
        def mutated(name, path, mutation, **kw):
            original = path.read_bytes(); data = read_json(path); mutation(data); put(path, data)
            try:
                refused(name, lambda: admit_dose(block, release, root, declared=kw.get("declared", decl), natives=kw.get("natives", natives)))
            finally:
                path.write_bytes(original)
        lp = block / "ledger.json"; cp0, rp0, ap0, ret0 = files[cases[0]["id"]]
        mutated("wrong_release", lp, lambda d: d["rows"][0].update(release="wrong"))
        mutated("incomplete_block", lp, lambda d: d["rows"].pop())
        mutated("stopped_block", lp, lambda d: d["rows"][-1].update(stopped="resource guard"))
        mutated("skipped_job", lp, lambda d: d["rows"].insert(-1, dict(kind="job_skipped", job="x", reason="deadline")))
        mutated("start_order_differs", lp, lambda d: d["rows"].__setitem__(slice(1, 3), [d["rows"][2], d["rows"][1]]))
        mutated("completion_before_start", lp, lambda d: d["rows"].__setitem__(slice(1, 5), [d["rows"][1], d["rows"][4], d["rows"][2], d["rows"][3]]))
        mutated("ledger_worker_count", lp, lambda d: d["rows"][0].update(workers=1))
        mutated("failed_worker", rp0, lambda d: d.update(status="failed"))
        mutated("negative_delivery", rp0, lambda d: d["negative_delivered_rate_samples"].update(total=3))
        mutated("nonphysical_nodes", rp0, lambda d: d.update(physical_ok_nodes=81))
        mutated("submitted_dose_differs_from_queue", cp0, lambda d: d["field"].update(u_mv=0.1))
        mutated("dose_not_in_table", block / "manifest.json", lambda d: None, declared=[(1402, "neg010", -0.10), (1402, "pol050", 0.50)])
        mutated("native_not_block_n", block / "manifest.json", lambda d: None, natives={1402: ("notes/other.npz", "1" * 64)})
        mutated("wrong_report_pin", block / "manifest.json", lambda d: d["report_pins"].update({REPORT_FILES[0]: "0" * 64}))
        mutated("wrong_accepted_driver_pin", block / "manifest.json", lambda d: d["pins"].update({ACCEPTED_DRIVER[0]: "0" * 64}))
        mutated("missing_checks", block / "checks.json", lambda d: d.update(pass_all=False))
        mutated("wrong_archive_hash", rp0, lambda d: d.update(npz_sha256="0" * 64))
        extra = block / "results" / "undeclared.json"; put(extra, {})
        refused("undeclared_result", lambda: admit_dose(block, release, root, declared=decl, natives=natives)); extra.unlink()
        admit_dose(block, release, root, declared=decl, natives=natives)
    for name, kw in (("consistent_wrong_target", dict(mutate=lambda c: (c["field"].update(target=24), c["filter"].update(target=24)))),
                     ("consistent_wrong_windows", dict(mutate=lambda c: c.update(windows=[[0.0, 1000.0], [1000.0, 2000.0]]))),
                     ("consistent_wrong_onset", dict(mutate=lambda c: c["onset"].update(ramp_end=500.0))),
                     ("consistent_filter_arm", dict(mutate=lambda c: c["filter"].update(hp=True, kind=3))),
                     ("concurrency_above_declared", dict(workers=1)),
                     ("undeclared_job_start", dict(rows=lambda op, s, d, en: [op, s[0], s[1], dict(kind="job_start", job="phantom"), d[0], d[1], en])),
                     ("nonphysical_node_in_archive", dict(arrays_mutate=lambda a: a["physical_ok"].__setitem__(0, False))),
                     ("stage_negative_delivery_in_archive", dict(arrays_mutate=lambda a: a["stage_neg_retained"].__setitem__(3, 1.0))),
                     ("nonpositive_delivered_minimum_in_archive", dict(arrays_mutate=lambda a: a["dmin_retained"].__setitem__(5, 0.0))),
                     ("archived_dose_differs", dict(arrays_mutate=lambda a: a["field_u_mv"].__setitem__(0, 0.3))),
                     ("result_differs_from_archive", dict(result_mutate=lambda r: r["delivered_min"].update(min=0.5)))):
        with tempfile.TemporaryDirectory(prefix="tn0486_tdcsdose_report_") as tmp:
            root = Path(tmp); block, release, natives, files, cases = _build(root, decl, **kw)
            refused(name, lambda: admit_dose(block, release, root, declared=decl, natives=natives))
    return dict(status="pass", consistent_two_worker_block_admitted=True, refusal_witnesses=names, scope="Temporary metadata around saved native arrays; no simulations, no intervention evidence")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__); mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--witness", action="store_true"); mode.add_argument("--report", type=Path, metavar="BLOCK_DIR")
    ap.add_argument("--release"); ap.add_argument("--output", type=Path); args = ap.parse_args()
    if args.report and not args.release:
        ap.error("--report requires an explicit --release")
    result = report_block(args.report, args.release) if args.report else witnesses()
    text = json.dumps(clean(result), indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.write_text(text)
        if args.report:
            args.output.with_suffix(".md").write_text(markdown_report(result))
    print(text[:3000])
