"""PING+ polarization bracket at target 25: +1.50 and +2.50 mV at both accepted initial conditions, with the all-parcel demodulation
retained. The two offsets sample inside and beyond the decline of the target's slow power between +1.00 and +2.00 mV recorded in
Kaiti's review of the extension (notes/2026-11-28_kaiti_tdcsext_review/results_review.md); they do not locate a maximum. Specification:
her notes/2026-11-28_kaiti_tdcs_state/replay_and_next_stage_review.md and the row of PLAN.md that authorizes the preparation (5c03e19),
and her handoff of 28 November 2026, 14:37, on the proposal notes/2026-11-28_klaus_tdcs_stage1/README.md. Protocol, retention adapter,
checks and fixtures are those of the extension 0cbd518: this file is r1_tdcsext.py (5610db5a...) with the dose table, the names and
folders of the block, the specification strings and the frozen list changed, and one check added that no state of the extension driver
is present in the process; the unified diff is saved in the block folder. Worker driver. Prepared, not released.

Frozen sources, imported and never edited: the accepted driver r1_tdcs.py (bc0c9ba, sha256 89b53322...) with its numerical functions,
record worker, witnesses and acceptance, and the worker driver r1_tdcsdose.py of release 3b3cfe4 (15759e4f...) with its physical gate
and archive-based acceptance. The launch entry is r1_tdcsbrk_run.py on the reviewed coordinator of r1_tdcsdose_run.py (0a87671d...).
The three sources of the extension (r1_tdcsext.py 5610db5a..., r1_tdcsext_run.py 2e6fdf93..., r1_tdcsext_report.py 635fe24e...) are not
imported; they are held at their released hashes as the base of the saved diffs.
Target 25 is the accepted constant r1_tdcs.TARGET and is never assigned; a target-general worker is a separate source.

Runtime configuration, by assignment to r1_tdcs module globals before any case is built or record is run (configure(), in the style of
r1_tdcsdose):
    ARMS     two offset arms added, pol150 (+1.50 mV) and pol250 (+2.50 mV); every released and dose-sweep arm is unchanged
    BLOCK    "tdcsbrk": case block fit_tdcsbrk, record identity and verify_record
    PREFIX   "tdcsbrk": case namespace s3b_tdcsbrk<arm>_...
    OUT      notes/2026-11-28_klaus_tdcsbrk, scratch <scratch>/fit_tdcsbrk, fixture folders likewise
    SPEC     5c03e19, SPEC_NOTES the specification of the block, the staged plan, the review and release decisions of the extension, the proposal
    pins     the pins of r1_tdcsdose (r1_tdcs.pins plus that driver) plus this driver
Order (Kaiti): within each IC +1.50 then +2.50 mV; IC 1402 then IC 1401.

Declared retention metadata: each case carries demod = export_decl(), a key of the accepted VARY sets of r1_tdcs.case_problems and
r1_tdcs_report.load_matched_reference that the tDCS record worker never reads.

Retention adapter, in the record worker processes only (r1_tdcs.carrier_diag(keep_all=True) returns neither s nor sC):
    install_capture    r1_q2natc.demod_stream is wrapped; the wrapper calls it unchanged, returns its result unchanged and keeps
                       references to the a, c, s, sC, t, record means and FIR taps that r1_tdcs.carrier_diag computes anyway
    install_retention  r1_store.retire runs behind the physical gate of r1_tdcsdose (dose, target, 82 physical nodes, zero negative
                       delivered counts, finite positive minima) and, between that gate and any deletion, write_export: the arrays are
                       saved under a temporary name with the keys of the block-N demodulation files, read back and checked
                       (export_problems: keys, shapes, dtypes, finite values, the uniform 20-Hz grid inside the retained record, the FIR
                       taps equal to the production design, and every compact carrier diagnostic of the archive, target traces included,
                       recomputed by r1_tdcs.carrier_diag itself from the read-back arrays and compared bitwise), then renamed to
                       demod/<id>.npz, re-hashed, and described in demod/<id>.json with the archive hash it belongs to and the measured
                       time, memory and size. A failed check raises: the record fails, its scratch is kept, the rejected file stays.
After r1_tdcs.record_tdcs returns, the worker writes the export identity into the result file (diagnostic_export); the runner's
acceptance repeats export_problems, the ledger row carries the hash, and the report checks the export independently.
record_fixture_noexport is the unwrapped worker of r1_tdcsdose (physical gate only), used to show that the adapter leaves every archived
array bitwise unchanged.

    ../.venv/bin/python r1_tdcsbrk.py check | fixture
    ../.venv/bin/python r1_tdcsbrk.py record <case> | record_fixture <case> <dir> | record_fixture_noexport <case> <dir> | record_fixture_forced <case> <dir>
"""
import glob, json, os, sys, threading, time, types
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_tdcsdose as dd                                                        # frozen; its import assigns the dose-sweep block to r1_tdcs, configure() reassigns
import nodes, sampler_nb as sn, r1_core as rc, r1_stage3 as s3, r1_stage3b as s3b, r1_store as rs, r1_q2natc as qn, r1_q2fast as fq
from r1_q2onset import _ramp
td = dd.td

FROZEN = {"manuscript/code/ping/r1_tdcs.py": "89b53322263f29fd329474bda9824aec318a22c06568f9a00f16e272d4181c3b",
          "manuscript/code/ping/r1_tdcsdose.py": "15759e4f763347b368ebae69c429ffaa7f615189f93f5f4064dfac13f0fcc593",
          "manuscript/code/ping/r1_tdcsdose_run.py": "0a87671de5de906761c4761273c43d6afcd6411739e2351b08d21836d383fcff",
          "manuscript/code/ping/r1_tdcsdose_report.py": "0ad6efe834a101885caa246a34a74116a194ce15ad1364051b4a00b2ed96c9c1",
          "manuscript/code/ping/r1_tdcs_report.py": "7c5efece4a5b44bf1e604210242c18e43d220f50dc9c37f16726bbfb725ea51a",
          "manuscript/code/ping/r1_tdcsext.py": "5610db5a2893de1598927af748eb31468e58305aad21a22a2669ee4ba57a7b16",      # not imported: the base of the saved diffs
          "manuscript/code/ping/r1_tdcsext_run.py": "2e6fdf933a806ce8c541a876ecab68820ee8af9ce340234170d115f28bf252e5",
          "manuscript/code/ping/r1_tdcsext_report.py": "635fe24e36968b9923a580406b4c9164fef0d7b5b2c841fa5c31ab48e9c14330"}
ACCEPTED = dict(release="3b3cfe4", folder="notes/2026-11-27_klaus_tdcsdose", manifest="notes/2026-11-27_klaus_tdcsdose/manifest.json", checks="notes/2026-11-27_klaus_tdcsdose/checks.json",
                case="notes/2026-11-27_klaus_tdcsdose/cases/s3b_tdcsdosepol100_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.json")
DOSES = (("pol150", 1.50), ("pol250", 2.50)); ARM_ORDER = tuple(a for a, _ in DOSES); U_OF = dict(DOSES); ICS = (1402, 1401)
BLOCK = "tdcsbrk"; OUT = os.path.join(rc.NOTES, "2026-11-28_klaus_tdcsbrk"); SCRATCH = os.path.join(rc.SCRATCH, "fit_tdcsbrk")
FIX_DIR = os.path.join(rc.SCRATCH, "fixture_tdcsbrk"); FIX_SCRATCH = os.path.join(rc.SCRATCH, "fit_tdcsbrk_fixture"); FORCED_SCRATCH = os.path.join(rc.SCRATCH, "fit_tdcsbrk_forced")
SPEC = "5c03e19"; SPEC_NOTES = ["notes/2026-11-28_kaiti_tdcs_state/replay_and_next_stage_review.md", "notes/2026-11-28_kaiti_tdcs_state/PLAN.md", "notes/2026-11-28_kaiti_tdcsext_review/results_review.md",
                                 "notes/2026-11-28_kaiti_tdcsext_review/production_release.md", "notes/2026-11-28_klaus_tdcs_stage1/README.md"]
EXPORT_KEYS = ("a", "c", "s", "sC", "t", "hA", "hB", "mean_r", "mean_C")         # the keys of the block-N files notes/2026-10-22_klaus_natc/demod/*.npz
ALLOWED_VS_ACCEPTED = {"id", "variant", "variant_desc", "id_prefix", "block", "release", "spec", "spec_notes", "filter.arm", "field.u_mv", "demod"}
PASSBAND_HZ = (qn.F0_HZ - qn.PASS_HZ, qn.F0_HZ + qn.PASS_HZ)                     # carriers the 40.8-Hz demodulation passes unattenuated
_PATCH = threading.Lock()


def pins():
    """Worker pins: those of r1_tdcsdose (every executed source of the accepted driver, the matched natives, that driver) plus this driver."""
    p = dd.pins(); p["manuscript/code/ping/r1_tdcsbrk.py"] = rc.sha(os.path.abspath(__file__)); return p


def frozen_hashes():
    return {f: rc.sha(os.path.join(rc.ROOT, f)) for f in FROZEN}


def configure():
    for a, u in DOSES:
        d = dict(u_mv=float(u), hp=False, desc=f"target pyramidal somatic offset {u:+.2f} mV inside the P2 sigmoid, gradual onset (samples inside and beyond the +1 to +2 mV decline of slow power)")
        if a in td.ARMS and td.ARMS[a] != d:
            raise RuntimeError(f"arm {a} is already defined differently")
        td.ARMS[a] = d
    td.BLOCK = BLOCK; td.PREFIX = BLOCK; td.OUT = OUT; td.SCRATCH = SCRATCH; td.FIX_DIR = FIX_DIR; td.FIX_SCRATCH = FIX_SCRATCH
    td.SPEC = SPEC; td.SPEC_NOTES = list(SPEC_NOTES); td.pins = pins


configure()


def export_decl():
    """Declared retention metadata of a case (key demod): what the worker keeps beside the archive before scratch is retired."""
    return dict(export=True, file="demod/<id>.npz", sidecar="demod/<id>.json", keys=list(EXPORT_KEYS), nodes="all 82 parcels", rate_hz=qn.FS / (qn.D1 * qn.D2), f0_hz=qn.F0_HZ,
                signals="a = 2 LP[(r - <r>) exp(-i 2 pi f0 t)] of the raw sender rate, c the same of C = G W y, s = LP[r - <r>], sC = LP[C - <C>]: the arrays r1_tdcs.carrier_diag computes "
                        "with r1_q2natc.demod_stream (production FIR), kept unchanged; t the centre times in absolute seconds, mean_r and mean_C the retained-record means, hA and hB the FIR taps",
                windows="the whole retained record at the production cadence; the guarded diagnostic windows of the carrier statistics (carrier.diag_windows_abs) are not the primary power windows",
                gate="written under a temporary name, read back and verified between the physical gate and scratch retirement, then renamed; its SHA-256 and the archive hash are bound in the sidecar, "
                     "the result and the ledger")


def ext_cases(sched=None, nrefs=None, ics=ICS, arms=ARM_ORDER):
    """r1_tdcs.tdcs_cases per IC in the declared order, each with the declared retention metadata."""
    out = []
    for ic in ics:
        for c in td.tdcs_cases(sched, arms=tuple(arms), which=[("plus", ic)], nrefs=nrefs):
            c["demod"] = export_decl(); out.append(c)
    return out


# ------------------------------------------------------------------ retention adapter ---------------------------------------------------
def export_paths(out_dir, cid):
    return os.path.join(out_dir, "demod", cid + ".npz"), os.path.join(out_dir, "demod", cid + ".json")


def recompute_compact(E, case):
    """The compact carrier diagnostics recomputed by r1_tdcs.carrier_diag itself from exported arrays: under a lock, r1_q2natc.demod_stream is
    replaced for that one call by a stand-in returning the export, and restored. Encoded as r1_tdcs.record_tdcs stores them (booleans as
    floats, the ENCODED fields with their sentinel and status)."""
    stub = types.SimpleNamespace(maps=dict(raw=np.empty((E["a"].shape[0], 0)), y=np.empty((E["a"].shape[0], 0))))
    with _PATCH:
        keep = qn.demod_stream
        qn.demod_stream = lambda *a_, **k_: dict(a=E["a"], c=E["c"], s=E["s"], sC=E["sC"], t=E["t"], mean_r=E["mean_r"], mean_C=E["mean_C"], s_imag_max=None)
        try:
            car, _, prov = td.carrier_diag(stub, case, float(case["G"]), None)
        finally:
            qn.demod_stream = keep
    enc = {}
    for k, v in car.items():
        v = v.astype(float) if v.dtype == bool else v
        if k in td.ENCODED:
            bad = ~np.isfinite(v); vv = v.copy(); vv[bad] = s3.MISSING; enc[k] = vv; enc[k + "_status"] = np.where(bad, 2, 0).astype(np.int64)
        else:
            enc[k] = v
    return enc, prov


def export_problems(path, base, case):
    """Problems of a saved diagnostic export against its case and its record (base + .npz and .json), and the measured facts. Read from disk."""
    pr = []; facts = {}; on = case["onset"]; N = 82
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(EXPORT_KEYS):
            return [f"keys {sorted(z.files)} differ from {sorted(EXPORT_KEYS)}"], facts
        E = {k: z[k] for k in EXPORT_KEYS}
    n = E["t"].size; want = dict(a=((N, n), "complex128"), c=((N, n), "complex128"), s=((N, n), "float64"), sC=((N, n), "float64"), t=((n,), "float64"), mean_r=((N,), "float64"), mean_C=((N,), "float64"))
    pr += [f"{k}: shape {E[k].shape} dtype {E[k].dtype}, expected {sh} {dty}" for k, (sh, dty) in want.items() if E[k].shape != sh or str(E[k].dtype) != dty]
    pr += [f"{k}: not a one-dimensional float64 filter" for k in ("hA", "hB") if E[k].ndim != 1 or str(E[k].dtype) != "float64"]
    pr += [f"nonfinite values in {k}" for k in EXPORT_KEYS if not np.all(np.isfinite(E[k]))]
    if pr:
        return pr, facts
    dts = np.diff(E["t"]); step = 1.0 / case["demod"]["rate_hz"]
    if n < 2 or np.max(np.abs(dts - step)) > 1e-9:
        pr.append("time vector is not the uniform production grid")
    if not (on["t_retain0"] <= E["t"][0] and E["t"][-1] <= on["t_total"]):
        pr.append("time vector leaves the retained record")
    lp = qn.design_lp(); taps = bool(np.array_equal(E["hA"], lp["A"]) and np.array_equal(E["hB"], lp["B"]))
    if not taps:
        pr.append("FIR taps differ from the production design")
    facts.update(n_samples=int(n), t0=float(E["t"][0]), t1=float(E["t"][-1]), dt_s=float(np.median(dts)) if n > 1 else None, taps=[int(E["hA"].size), int(E["hB"].size)], taps_equal_production_design=taps)
    if pr:
        return pr, facts
    enc, prov = recompute_compact(E, case)
    with np.load(base + ".npz", allow_pickle=False) as z:
        miss = sorted(k for k in enc if k not in z.files); diff = sorted(k for k in enc if k in z.files and not (enc[k].shape == z[k].shape and enc[k].dtype == z[k].dtype
                                                                                                          and np.array_equal(enc[k], z[k], equal_nan=(enc[k].dtype.kind in "fc"))))
    if miss:
        pr.append(f"record archive lacks {miss}")
    if diff:
        pr.append(f"compact diagnostics recomputed from the export differ from the record archive: {diff}")
    side = json.load(open(base + ".json")); cp = side["meta"]["carrier"]; pk = ("f0_hz", "rate_hz", "n", "t0", "response", "windows", "blocks", "n_per_window")
    pd = [k for k in pk if json.dumps(prov[k], default=rs._jd) != json.dumps(cp.get(k), default=rs._jd)]
    if pd:
        pr.append(f"demodulation provenance recomputed from the export differs from the record sidecar in {pd}")
    facts.update(compact_fields_bitwise_equal_archive=len(enc) - len(miss) - len(diff), compact_fields=sorted(enc), provenance_fields_equal_sidecar=[k for k in pk if k not in pd],
                 target_traces_bitwise=bool(not {"tgt_demod_t", "tgt_a", "tgt_c"} & set(miss + diff)), diag_windows_abs=cp.get("windows"), guard_s=case["carrier"]["guard_s"])
    return pr, facts


def write_export(base, case, cap, force=None):
    """demod/<id>.npz and its sidecar for the record at base, from the captured demodulation, atomically; raises on any failed check. force
    is the fixture witness: "nonfinite" writes one NaN, so that the check must refuse the export before scratch is retired."""
    cid = case["id"]; out_dir = os.path.dirname(os.path.dirname(base)); path, side = export_paths(out_dir, cid); tmp = path[:-4] + ".partial.npz"
    if not (case.get("demod") or {}).get("export"):
        raise RuntimeError("the case does not declare the diagnostic export")
    if cap.get("calls") != 1 or cap.get("N") != 82:
        raise RuntimeError(f"diagnostic export: the all-parcel demodulation was computed {cap.get('calls', 0)} times on {cap.get('N')} parcels in this worker; expected once on 82")
    for p_ in (path, side, tmp):
        if os.path.exists(p_):
            raise FileExistsError(f"refusing to overwrite {p_}")
    os.makedirs(os.path.dirname(path), exist_ok=True); arrays = {k: cap[k] for k in EXPORT_KEYS}; rss0 = td.current_rss_gb()
    if force == "nonfinite":
        arrays["a"] = arrays["a"].copy(); arrays["a"][0, 0] = np.nan
    t0 = time.time(); np.savez(tmp, **arrays); t_write = time.time() - t0; t0 = time.time(); pr, facts = export_problems(tmp, base, case); t_check = time.time() - t0
    if not pr:
        with np.load(tmp, allow_pickle=False) as z:                             # what is on disk is, sample for sample, what r1_tdcs.carrier_diag used
            bad = [k for k in EXPORT_KEYS if not (z[k].dtype == cap[k].dtype and np.array_equal(z[k], cap[k]))]
        pr += [f"read-back differs from the captured arrays in {bad}"] if bad else []; facts["read_back_bitwise_equal_captured"] = not bad
    if pr:
        os.replace(tmp, path[:-4] + ".rejected.npz")
        raise RuntimeError("pre-retirement diagnostic-export check failed (scratch kept): " + "; ".join(pr))
    h = rc.sha(tmp); os.replace(tmp, path)
    if rc.sha(path) != h:
        raise RuntimeError("diagnostic export changed while it was renamed (scratch kept)")
    rec = json.load(open(base + ".json")); hA, hB = arrays["hA"], arrays["hB"]; cw = case["carrier"]
    prov = dict(f0_hz=qn.F0_HZ, rate_hz=qn.FS / (qn.D1 * qn.D2), stages=[dict(fs=qn.FS, decim=qn.D1, taps=int(hA.size)), dict(fs=qn.FS / qn.D1, decim=qn.D2, taps=int(hB.size))], window="kaiser, scipy.signal.firwin/kaiserord",
                response=qn.lp_response(hA, hB), time="center of the composite symmetric FIR support (integer group delays); absolute seconds", means="over the retained record",
                a="2 LP[(r - <r>) exp(-i 2 pi f0 t)], r the raw sender rate (0.25 ms)", c="2 LP[(C - <C>) exp(-i 2 pi f0 t)], C = G W y from the raw delivered deviation", s="LP[r - <r>] (real)", sC="LP[C - <C>] (real)",
                s_imag_max=cap["s_imag_max"], raw_samples=cap["n_raw"], guard_s=cw["guard_s"], diag_windows_abs=cw["diag_windows_abs"], blocks_abs=cw["blocks_abs"],
                windows_note="the carrier statistics of the archive use the guarded diagnostic windows; the primary powers use the scoring windows of the case",
                source="r1_q2natc.demod_stream as called once by r1_tdcs.carrier_diag in this worker; arrays unchanged")
    cost = dict(write_s=t_write, check_s=t_check, rss_before_gb=rss0, rss_after_gb=td.current_rss_gb(), process_peak_rss_bytes=rs.rss_bytes(), bytes=os.path.getsize(path))
    info = dict(id=cid, file=os.path.relpath(path, out_dir), sha256=h, bytes=cost["bytes"], record_npz_sha256=rec["npz_sha256"], schema=rs.schema(arrays), checks=facts, provenance=prov, cost=cost,
                created=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    with open(side + ".tmp", "w") as fh:
        json.dump(info, fh, indent=1, allow_nan=False, default=rs._jd)
    os.replace(side + ".tmp", side)
    return dict(file=info["file"], sidecar=os.path.relpath(side, out_dir), sha256=h, bytes=info["bytes"], record_npz_sha256=info["record_npz_sha256"], sidecar_sha256=rc.sha(side), checks=facts, cost=cost)


def install_capture(cap):
    """Record worker processes only: keep references to what r1_q2natc.demod_stream returns to r1_tdcs.carrier_diag; the call and its result are unchanged."""
    orig = qn.demod_stream
    def demod_capture(get_r, get_C, n, t_of, hA, hB, N, chunk_out=20_000):
        D = orig(get_r, get_C, n, t_of, hA, hB, N, chunk_out=chunk_out); cap["calls"] = cap.get("calls", 0) + 1
        cap.update(a=D["a"], c=D["c"], s=D["s"], sC=D["sC"], t=D["t"], mean_r=D["mean_r"], mean_C=D["mean_C"], hA=np.asarray(hA, float), hB=np.asarray(hB, float), s_imag_max=float(D["s_imag_max"]), n_raw=int(n), N=int(N))
        return D
    qn.demod_stream = demod_capture


def install_retention(cap, force=None):
    """Record worker processes only: r1_store.retire behind the physical gate of r1_tdcsdose, then the verified export, then the original retirement."""
    def export_then_retire(base, identity, expected_schema, expected_meta, scratch_root=rc.SCRATCH):
        pr = dd.physical_gate(base + ".npz", expected_meta["case"])
        if pr:
            raise RuntimeError("pre-retirement physical gate failed (scratch kept): " + "; ".join(pr))
        cap["info"] = write_export(base, expected_meta["case"], cap, force=force)
        return dd._rs_retire(base, identity, expected_schema, expected_meta, scratch_root=scratch_root)
    rs.retire = export_then_retire


def record_main(case_path, out_dir=None, scratch="production", export=True, force=None):
    """One record through r1_tdcs.record_tdcs. export: capture and retention adapters, and the export identity written into the result
    file; otherwise the unwrapped worker of r1_tdcsdose (physical gate only)."""
    cap = {}; out_dir = out_dir or OUT; scratch_root = dict(production=SCRATCH, fixture=FIX_SCRATCH, forced=FORCED_SCRATCH)[scratch]
    if export:
        install_capture(cap); install_retention(cap, force=force)
    else:
        dd.install_gate()
    r = td.record_tdcs(case_path, out_dir=out_dir, scratch_root=scratch_root)
    if export and r.get("status") == "ok":
        rp = os.path.join(out_dir, "results", r["id"] + ".json"); res = json.load(open(rp))
        if cap.get("info") is None:
            res.update(status="failed", error="scratch was retired without the diagnostic export")
        else:
            res["diagnostic_export"] = cap["info"]
        with open(rp + ".tmp", "w") as fh:
            json.dump(res, fh, indent=1, default=rs._jd)
        os.replace(rp + ".tmp", rp); r = res
    return r


def export_acceptance(c, res, out_dir):
    """Runner side: the export named by the result exists, carries the hashes of the result and of its sidecar, belongs to this archive and passes export_problems."""
    info = res.get("diagnostic_export"); path, side = export_paths(out_dir, c["id"])
    if not (c.get("demod") or {}).get("export"):
        return ["case does not declare the diagnostic export"]
    if not isinstance(info, dict):
        return ["result carries no diagnostic export"]
    if not os.path.exists(path) or not os.path.exists(side):
        return ["diagnostic export or its sidecar is missing"]
    sd = json.load(open(side)); pr = []
    if not (rc.sha(path) == info.get("sha256") == sd.get("sha256")):
        pr.append("diagnostic export hash differs between file, result and sidecar")
    if rc.sha(side) != info.get("sidecar_sha256"):
        pr.append("diagnostic export sidecar differs from the result")
    if not (info.get("record_npz_sha256") == sd.get("record_npz_sha256") == res.get("npz_sha256")):
        pr.append("diagnostic export is bound to another archive")
    if not (os.path.getsize(path) == info.get("bytes") == sd.get("bytes")):
        pr.append("diagnostic export size differs")
    if pr:
        return pr
    return export_problems(path, os.path.join(out_dir, "records", c["id"]), c)[0]


def accept(c, res, out_dir, code, breach):
    """r1_tdcsdose.accept (verify_record, physical gate, result fields against the archive), then the diagnostic export."""
    ok, pr = dd.accept(c, res, out_dir, code, breach)
    if not ok:
        return ok, pr
    pr = list(pr) + export_acceptance(c, res, out_dir); return not pr, pr


# ------------------------------------------------------------------ checks ------------------------------------------------------------
def checks_main():
    S = s3.setup(); N = S["net"]["N"]; W = np.asarray(S["net"]["W"], float); csr = S["net"]["csr"]; t = td.TARGET; dt = s3b.DT; T = 1.0; wins = ((0.25, 0.75),); ck = rc.steps(0.5, dt)
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, spec_notes=SPEC_NOTES, checks={}); K_ = rc.K; doses = list(DOSES)
    # 0. frozen sources: the eight frozen files at their reviewed hashes, every pin of bc0c9ba and of 3b3cfe4 unchanged, one pin added, earlier arms and the target unchanged,
    #    and no state of the extension driver in this process (it is not imported: its arms, block names and folders must be absent)
    cur = pins(); fz = frozen_hashes(); rel = dd.released_pins(); acc = json.load(open(os.path.join(rc.ROOT, ACCEPTED["manifest"])))["pins"]
    ch_rel = sorted(k for k in rel if cur.get(k) != rel[k]); ch_acc = sorted(k for k in acc if cur.get(k) != acc[k]); added = sorted(set(cur) - set(acc))
    arms_ok = bool(all(td.ARMS[a] == v for a, v in dd._RELEASED_ARMS.items()) and all(td.ARMS[a]["u_mv"] == u and not td.ARMS[a]["hp"] for a, u in dd.DOSES))
    no_ext = bool("r1_tdcsext" not in sys.modules and not {"neg100", "pol200"} & set(td.ARMS) and td.BLOCK == td.PREFIX == BLOCK and td.pins is pins
                  and (td.OUT, td.SCRATCH, td.FIX_DIR, td.FIX_SCRATCH) == (OUT, SCRATCH, FIX_DIR, FIX_SCRATCH) and all(BLOCK in os.path.basename(p_) for p_ in (OUT, SCRATCH, FIX_DIR, FIX_SCRATCH, FORCED_SCRATCH)))
    out["checks"]["frozen_sources"] = dict(frozen=fz, expected=FROZEN, pins_bc0c9ba=len(rel), changed_vs_bc0c9ba=ch_rel, pins_3b3cfe4=len(acc), changed_vs_3b3cfe4=ch_acc, added_pins=added, earlier_arms_unchanged=arms_ok,
                                           arms_added={a: u for a, u in DOSES}, target=td.TARGET, target_label=td.TARGET_LABEL, extension_state_absent=no_ext,
                                           block_names=dict(BLOCK=td.BLOCK, PREFIX=td.PREFIX, OUT=os.path.relpath(td.OUT, rc.ROOT), SCRATCH=os.path.basename(td.SCRATCH), FIX_DIR=os.path.basename(td.FIX_DIR),
                                                            FIX_SCRATCH=os.path.basename(td.FIX_SCRATCH), FORCED_SCRATCH=os.path.basename(FORCED_SCRATCH)),
                                           pass_=bool(fz == FROZEN and not ch_rel and not ch_acc and added == ["manuscript/code/ping/r1_tdcsbrk.py"] and arms_ok and td.TARGET == 25 and td.TARGET_LABEL == "L_rostralmiddlefrontal"
                                                      and no_ext))
    # 0b. dose-independent kernel identity (native bitwise against the accepted kernels): the evidence of 3b3cfe4 on the same worker pins, not repeated
    ack = json.load(open(os.path.join(rc.ROOT, ACCEPTED["checks"]))); nb = ack["checks"]["native_bitwise_accepted_kernels"]
    out["checks"]["kernel_identity_reused"] = dict(file=ACCEPTED["checks"], sha256=rc.sha(os.path.join(rc.ROOT, ACCEPTED["checks"])), release=ACCEPTED["release"], its_pins_equal_current_frozen_worker_pins=bool(ack["pins"] == dd.pins()),
                                                   native_bitwise_accepted_kernels=nb["pass_"], pass_=bool(ack["pins"] == dd.pins() and nb["pass_"] and ack["pass_all"]))
    refs = {ic: td.reference("plus", ic) for ic in ICS}; P = td.branch_setup(S, dict(refs[1402]["case"], branch="plus"))
    def cfg_(u):
        U = np.zeros(N); U[t] = u; return dict(U=U, tgt=t, hp=False, bo_t=0.0)
    # 1. shadow: the offset arm bitwise native before the ramp
    nat = td.run_tdcs(P["x0"], np.zeros((1, 0)), P["p"], P["G"], P["m"], dt, T, csr, cfg_(0.0), P["modal"], 0.0, 400.0, 600.0, windows=wins, chunk=ck); rows = {}
    for a, u in doses:
        o = td.run_tdcs(P["x0"], np.zeros((1, 0)), P["p"], P["G"], P["m"], dt, T, csr, cfg_(u), P["modal"], 0.0, 400.0, 600.0, windows=wins, chunk=ck)
        rr = td._cmp_runs(o, nat, mem=("r", "zp", "raw", "c", "y", "x")); rr["field_zero"] = bool(o["u_last"] == 0.0); rr["acc_dmin"] = bool(np.array_equal(o["acc"]["dmin"], nat["acc"]["dmin"]))
        rr["pass"] = all(v for k, v in rr.items() if k != "pass"); rows[a] = rr
    out["checks"]["shadow_bitwise_native"] = dict(rows, pass_=all(r_["pass"] for r_ in rows.values()))
    # 2. field locality, outgoing-column routing, all-stage and post-step rates at fixed states, at representative ramp values
    Xf = nat["final"]; par = P["p"]; mv = np.broadcast_to(np.asarray(P["m"], float), (N,)); Wt = W[:, t]; syn = [(1, 0), (7, 3)]; rows = []; obs = {}
    po = td.stage_prod(Xf, par, P["G"], P["m"], csr); v_t = Xf[t, 0] + Xf[t, 2] + Xf[t, 4]
    for tt in (399.99975, 400.0, 400.000125, 450.0, 500.0, 599.999875, 600.0, 1000.0):
        al = float(_ramp(tt, 400.0, 600.0))
        for a, u0 in doses:
            U = np.zeros(N); U[t] = u0; fo = td.stage_once(Xf, np.zeros((1, 0)), par, P["G"], P["m"], csr, U, t, False, 0.0, al)
            dr_ = nodes.sigmoid(v_t + al * u0, nodes.V0_P2) - nodes.sigmoid(v_t, nodes.V0_P2); exp_ = np.zeros((N, 10))
            for idx, s_ in syn:
                exp_[t, idx] += K_ * nodes.NMM1_a[s_] * nodes.NMM1_A[s_] * nodes.NMM1_C[s_] * dr_
            exp_[:, rc.PORT] += K_ * rc.B_GAIN * P["G"] * Wt * dr_
            d = fo["KX"] - po["KX"]; chg = np.zeros((N, 10), bool); chg[t, 1] = chg[t, 7] = True; chg[Wt != 0, rc.PORT] = True
            err = float(np.max(np.abs(d - exp_))); scale = float(max(np.max(np.abs(exp_)), 1e-300))
            r_ = dict(t=tt, a=al, arm=a, u_mv=u0, dr=float(dr_), max_abs_err=err, rel_err=err / scale if scale > 1e-300 else None, unchanged_bitwise=bool(np.all(fo["KX"][~chg] == po["KX"][~chg])),
                      y_nontarget_bitwise=bool(np.array_equal(np.delete(fo["y"], t), np.delete(po["y"], t))), y_target_err=float(abs((fo["y"][t] - po["y"][t]) - dr_)),
                      rate_target=bool(fo["a"][t] == sn._sig(v_t + al * u0, sn._V0P2)), field_value=bool(fo["uf"][t] == al * u0))
            r_["ok"] = bool(((al == 0.0 and np.array_equal(fo["KX"], po["KX"])) or (al > 0 and err <= 1e-9 * scale + 1e-12 * np.max(np.abs(po["KX"])))) and r_["unchanged_bitwise"] and r_["y_nontarget_bitwise"]
                            and r_["y_target_err"] <= 1e-15 + 1e-12 * abs(dr_) and r_["rate_target"] and r_["field_value"])
            rows.append(r_)
    for a, u0 in doses:
        U = np.zeros(N); U[t] = u0; ob = td.run_tdcs(Xf, np.zeros((1, 0)), par, P["G"], P["m"], dt, 0.001, csr, dict(U=U, tgt=t, hp=False, bo_t=0.0), P["modal"], 999.0, 400.0, 600.0)
        rr_ = np.empty(N); td._rates(ob["final"], U, rr_)
        obs[a] = dict(raw_last_is_polarized=bool(np.array_equal(ob["mem"]["raw"][:, -1], rr_)), init_rate_polarized=bool(ob["filter_init"][t] == sn._sig(v_t + u0, sn._V0P2)), field_last=bool(ob["u_last"] == u0),
                      nontarget_raw_unpolarized=bool(np.array_equal(np.delete(ob["filter_init"], t), np.delete(dd.sn_rates(Xf), t))))
    out["checks"]["field_fixed_state_witness"] = dict(rows=rows, observation=obs, max_rel_err_above_onset=max((r_["rel_err"] for r_ in rows if r_["a"] > 1e-6), default=None),
                                                      pass_=bool(all(r_["ok"] for r_ in rows) and all(all(v.values()) for v in obs.values())))
    # 3. Kaiti's independent dense field oracle at the offset and three onset weights (production SC and a small nonsymmetric matrix)
    sys.path.insert(0, os.path.join(rc.NOTES, "2026-11-27_kaiti_tdcs_plan")); import field_reference as fr
    rng = np.random.default_rng(486); Ns = 5; Wsm = rng.uniform(0.1, 1.0, (Ns, Ns)) * (rng.uniform(size=(Ns, Ns)) < 0.8); np.fill_diagonal(Wsm, 0.0); Wsm[1, 2] = 0.0; Wsm[2, 1] = 0.7; csr_s = rc.csr(Wsm); ts_ = 2
    sel = [3, 10, 25, 40, 70]; xi_s = np.random.default_rng(27).normal(size=Ns) * 3.0; orows = []
    for lab, Xo, po_, mo_, Wo, csro, to_, xo in (("small_nonsymmetric", Xf[sel], par[sel], mv[sel], Wsm, csr_s, ts_, xi_s), ("production_sc", Xf, par, mv, W, csr, t, np.zeros(N))):
        No = Xo.shape[0]
        for al in (0.0, 0.43, 1.0):
            for a, u0 in doses:
                Uo = np.zeros(No); Uo[to_] = u0; mine = td.stage_once(Xo, np.zeros((1, 0)), po_ + xo, P["G"], mo_, csro, Uo, to_, False, 0.0, al)
                ref = fr.reference_field(Xo, po_, Wo, P["G"], mo_, target=to_, acceleration=rc.K, field_mv=al * u0, highpass=False, onset=al, q_target=None, baseline_rate=None, pole_rad_s=float(fq.WC), noise_rate=xo)
                e_rhs = float(np.max(np.abs(mine["KX"] - ref["rhs"])) / np.max(np.abs(ref["rhs"]))); e_y = float(np.max(np.abs(mine["y"] - ref["delivered"]))); e_r = float(np.max(np.abs(mine["a"] - ref["rate"])))
                orows.append(dict(matrix=lab, arm=a, a=al, rhs_rel=e_rhs, delivered_abs=e_y, rate_abs=e_r, ok=bool(e_rhs < 1e-12 and e_y < 1e-14 and e_r < 1e-14)))
    out["checks"]["independent_reference"] = dict(source="notes/2026-11-27_kaiti_tdcs_plan/field_reference.py", source_sha256=rc.sha(os.path.join(rc.NOTES, "2026-11-27_kaiti_tdcs_plan", "field_reference.py")),
                                                  rows=orows, max_rhs_rel=max(r_["rhs_rel"] for r_ in orows), pass_=bool(all(r_["ok"] for r_ in orows)))
    # 4. segmentation across the ramp midpoint: one 1-s run equals two 0.5-s segments
    seg = {}; ck2 = rc.steps(0.25, dt)
    for a, u0 in doses:
        cf_ = cfg_(u0); a1 = td.run_tdcs(P["x0"], np.zeros((1, 0)), P["p"], P["G"], P["m"], dt, 1.0, csr, cf_, P["modal"], 450.0, 400.0, 600.0, chunk=ck2)
        s1 = td.run_tdcs(P["x0"], np.zeros((1, 0)), P["p"], P["G"], P["m"], dt, 0.5, csr, cf_, P["modal"], 450.0, 400.0, 600.0, chunk=ck2)
        s2 = td.run_tdcs(s1["final"], s1["Q_final"], P["p"], P["G"], P["m"], dt, 0.5, csr, cf_, P["modal"], 450.5, 400.0, 600.0, fx_state=s1["fx_final"], fst=s1["filter_final"], fc=s1["fc_final"], chunk=ck2)
        e = dict(final=bool(np.array_equal(a1["final"], s2["final"])), fst=bool(np.array_equal(a1["filter_final"], s2["filter_final"])), fc=bool(np.array_equal(a1["fc_final"], s2["fc_final"])), u_last=bool(a1["u_last"] == s2["u_last"]),
                 **{f"mem_{k}": bool(np.array_equal(a1["mem"][k], np.concatenate([s1["mem"][k], s2["mem"][k]], 1))) for k in ("r", "zp", "raw", "c", "y", "x")})
        e["pass"] = all(e.values()); seg[a] = e
    out["checks"]["segmentation_mid_ramp"] = dict(seg, pass_=all(e["pass"] for e in seg.values()))
    # 5. cases: declared keys only against the native; against the accepted +1.00 mV case of 3b3cfe4 exactly dose, identity and the declared retention metadata
    cases = ext_cases(); ids = [c["id"] for c in cases]; probs = {c["id"]: td.case_problems(c, refs[c["ic"]]["case"]) for c in cases}
    accd = {ic: json.load(open(os.path.join(rc.ROOT, ACCEPTED["case"].format(ic=ic)))) for ic in ICS}
    diffs = {c["id"]: sorted(dd.deep_diff(c, accd[c["ic"]])) for c in cases}; beyond = {k: sorted(set(v) - ALLOWED_VS_ACCEPTED) for k, v in diffs.items()}
    used = []; own = tuple(os.path.abspath(p_) for p_ in (OUT, FIX_DIR, FIX_SCRATCH, SCRATCH, FORCED_SCRATCH))
    for root in (rc.NOTES, rc.SCRATCH):
        for dp, dn, fn in os.walk(root):
            if not os.path.abspath(dp).startswith(own):
                used += [os.path.relpath(os.path.join(dp, f), rc.ROOT) for f in fn if any(i in f for i in ids)]
    order = [(c["ic"], c["filter"]["arm"], c["field"]["u_mv"]) for c in cases]; want = [(ic, a, u) for ic in ICS for a, u in DOSES]
    nref_ok = all(c["native_reference"]["npz_sha256"] == refs[c["ic"]]["npz_sha256"] == accd[c["ic"]]["native_reference"]["npz_sha256"] and c["native_reference"]["archive"] == accd[c["ic"]]["native_reference"]["archive"] for c in cases)
    out["checks"]["cases"] = dict(ids=ids, order=order, problems_vs_native=probs, accepted_case=ACCEPTED["case"], differences_vs_accepted_pol100=diffs, beyond_dose_identity_retention=beyond, declared_retention=export_decl(),
                                  unused_elsewhere=used, native_references_match_accepted=nref_ok,
                                  pass_=bool(len(cases) == len(ICS) * len(DOSES) == 4 and order == want and len(set(ids)) == len(ids) and all(not v for v in probs.values()) and all(not v for v in beyond.values())
                                             and all(set(v) == ALLOWED_VS_ACCEPTED for v in diffs.values()) and not used and nref_ok
                                             and all(not c["filter"]["hp"] and c["field"]["target"] == c["filter"]["target"] == t == accd[c["ic"]]["field"]["target"] and c["field"]["label"] == accd[c["ic"]]["field"]["label"]
                                                     and c["block"] == f"fit_{BLOCK}" and c["demod"] == export_decl() for c in cases)))
    # 6. plumbing of every queued case through the worker setup: verified initial state, chart and input, offset vector, matched native, plateau field
    plumb = {}
    for c in cases:
        Bs = td.branch_setup(S, c); cfg = td.intervention(c, Bs["m"], N); mu, info = td.reference_mu(c)
        o = td.run_tdcs(Bs["x0"], np.zeros((1, 0)), Bs["p"], Bs["G"], Bs["m"], dt, 0.002, csr, cfg, Bs["modal"], 1000.0, c["onset"]["shadow_end"], c["onset"]["ramp_end"])
        plumb[c["id"]] = dict(u_target=float(cfg["U"][t]), others_zero=bool(np.count_nonzero(cfg["U"]) == 1), u_last=float(o["u_last"]), native=info["id"], mu_assessed=int(np.isfinite(mu).sum()),
                              ok=bool(cfg["U"][t] == U_OF[c["filter"]["arm"]] and np.count_nonzero(cfg["U"]) == 1 and o["u_last"] == U_OF[c["filter"]["arm"]] and info["id"] == refs[c["ic"]]["id"]))
    out["checks"]["queued_offset_plumbing"] = dict(rows=plumb, pass_=all(v["ok"] for v in plumb.values()))
    out["pins"] = pins(); out["spec_pins"] = td.spec_pins(); out["driver_sha256"] = rc.sha(os.path.abspath(__file__)); out["frozen"] = fz; out["free_gb"] = s3b.free_gb()
    out["other_workers"] = td.other_workers(); out["memory_level"] = dd.mem_level()
    out["pass_all"] = bool(all(v.get("pass_", v.get("pass", False)) for v in out["checks"].values()))
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(os.path.join(OUT, "checks.json"), "w"), indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    print(json.dumps({k: v.get("pass_", v.get("pass")) for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"]); return out


# ------------------------------------------------------------------ fixture -------------------------------------------------------------
def fixture_main():
    """Compressed full-worker records outside the project (shadow 40 s, ramp 40-60 s, 300 s, windows [100, 200), [200, 300)) on the reviewed
    coordinator (two workers, 20-s stagger, second-start memory gate open for these small records, every runtime guard at its production
    value): this worker's native of each IC with the export; both offset arms of each IC with the export, referenced to that native; the
    same four cases replayed with the export disabled (the unwrapped worker of r1_tdcsdose) and compared array by array; +1.50 mV at IC 1402
    with one NaN forced into the export, which must fail before retirement, keep its scratch and archive and be refused."""
    import r1_tdcsdose_run as dr
    workers = td.other_workers()
    if workers:
        raise RuntimeError(f"other simulation workers are running: {workers}")
    if glob.glob(os.path.join(FIX_SCRATCH, "*")):
        raise RuntimeError(f"fixture scratch is not empty (a failed record keeps its scratch for diagnosis): {FIX_SCRATCH}")
    stamp = time.strftime("%Y%m%d_%H%M%S")
    for d in (FIX_DIR, FORCED_SCRATCH):                                         # earlier attempts are preserved, never read
        if os.path.isdir(d) and os.listdir(d):
            os.rename(d, d + "_attempt" + stamp)
    os.makedirs(os.path.join(FIX_DIR, "cases"), exist_ok=True); pins_ = pins(); rows = []; led = rs.Ledger(os.path.join(FIX_DIR, "ledger.json")); phases = []
    def job(c, cmd, d=FIX_DIR):
        os.makedirs(os.path.join(d, "cases"), exist_ok=True); cp = os.path.join(d, "cases", c["id"] + ".json"); json.dump(c, open(cp, "w"), indent=1, default=str)
        return dict(id=c["id"], case=c, cp=cp, dir=d, cmd=[sys.executable, os.path.abspath(__file__), cmd, cp, d], log=os.path.join(d, c["id"] + ".out"), kind=cmd)
    def on_start(j, n, lvl):
        led.add(kind="job_start", job=j["id"], dir=os.path.relpath(j["dir"], FIX_DIR), concurrent=n + 1, memory_level=lvl)
    def on_done(j, code, rss, breach, t0):
        rp = os.path.join(j["dir"], "results", j["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"exit {code}")
        row = dict(id=j["id"], arm=j["case"]["filter"]["arm"], ic=j["case"].get("ic"), cmd=j["kind"], dir=os.path.relpath(j["dir"], FIX_DIR), exit_code=code, breach=breach, rss_monitor_max_gb=rss, monitor_wall_s=time.time() - t0,
                   **{k: res.get(k) for k in ("status", "error", "witnesses", "retention", "timings_s", "wall_s", "peak_rss_bytes", "physical_ok_nodes", "negative_delivered_rate_samples", "delivered_min", "fixed_normalization",
                                              "npz_sha256", "scratch_kept", "diagnostic_export", "rss_now_gb")})
        root = FORCED_SCRATCH if j["kind"] == "record_fixture_forced" else FIX_SCRATCH
        row["scratch_left"] = sorted(glob.glob(os.path.join(root, j["id"] + "_*"))); ok = bool(res.get("status") == "ok" and code == 0 and breach is None and not row["scratch_left"])
        by = accept if j["kind"] == "record_fixture" else dd.accept; ok2, pr2 = by(j["case"], res, j["dir"], code, breach)
        row["acceptance"] = dict(by=("r1_tdcsbrk.accept" if by is accept else "r1_tdcsdose.accept"), ok=ok2, problems=pr2); ok = ok and ok2
        if not ok:
            row["traceback"] = (res.get("traceback") or "")[-3000:]
        rows.append(row); return ok, ([] if ok else [f"{j['id']} refused"]), dict(kind="job_done" if ok else "job_failed", job=j["id"], dir=row["dir"], exit_code=code, rss_monitor_max_gb=rss, breach=breach,
                                                                                  diagnostic_export_sha256=(res.get("diagnostic_export") or {}).get("sha256"))
    def run_phase(name, jobs, workers=dd.WORKERS):
        st = dr.schedule(jobs, led, time.time() + 3600.0, lambda j, n: None, on_start, on_done, workers=workers, stagger_s=20.0, mem_start2=0)
        phases.append(dict(phase=name, jobs=[j["id"] for j in jobs], workers=workers, max_concurrent=st["max_conc"], overlaps=dd.overlap(st), stop=st["stop"], resource_stop=st["resource_stop"],
                           sum_rss_peak_gb=st["sum_rss_peak_gb"], memory_level_min=st["mem_level_min"], samples=st["samples"], max_sample_gap_s=st["max_sample_gap_s"])); return st["stop"] is None
    nat = {}; arms = {}; wit = {}; forced = None; nrefs = {}; t = td.TARGET
    for ic in ICS:
        nc_ = ext_cases(td.FIX_SCHED, nrefs={("plus", ic): dict(self=True, rule="fixture: own normalization (cn witness)")}, ics=(ic,), arms=("native",))[0]; nc_["release"] = "fixture"; nat[ic] = nc_
    ok = run_phase("natives with export", [job(nat[ic], "record_fixture") for ic in ICS])
    if ok:
        jobs = []
        for ic in ICS:
            na = os.path.join(FIX_DIR, "records", nat[ic]["id"] + ".npz")
            nrefs[ic] = {("plus", ic): dict(id=nat[ic]["id"], archive=os.path.relpath(na, rc.ROOT), npz_sha256=rc.sha(na), branch="plus", realization=ic, self=False, rule="fixture: the fixture native of this worker")}
            for a in ARM_ORDER:
                c = ext_cases(td.FIX_SCHED, nrefs=nrefs[ic], ics=(ic,), arms=(a,))[0]; c["release"] = "fixture"; arms[(ic, a)] = c; jobs.append(job(c, "record_fixture"))
        ok = run_phase("offset arms with export", jobs)
    if ok:
        ok = run_phase("replay with export disabled", [job(arms[(ic, a)], "record_fixture_noexport", os.path.join(FIX_DIR, "noexport")) for ic in ICS for a in ARM_ORDER])
    if ok:
        c = arms[(1402, ARM_ORDER[0])]; fd = os.path.join(FIX_DIR, "forced"); run_phase("forced export failure", [job(c, "record_fixture_forced", fd)], workers=1)
        res = json.load(open(os.path.join(fd, "results", c["id"] + ".json"))); base = os.path.join(fd, "records", c["id"]); kept = sorted(glob.glob(os.path.join(FORCED_SCRATCH, c["id"] + "_*")))
        lrow = [r for r in led.rows if r.get("job") == c["id"] and r.get("dir") == "forced" and r.get("kind") in ("job_done", "job_failed")]; ep, es = export_paths(fd, c["id"])
        forced = dict(id=c["id"], status=res.get("status"), error=res.get("error"), scratch_kept_listed=res.get("scratch_kept"), scratch_kept_on_disk=kept, archive_kept=os.path.exists(base + ".npz"),
                      retention_file=os.path.exists(base + "_retention.json"), export_file_written=os.path.exists(ep), rejected_file_kept=os.path.exists(ep[:-4] + ".rejected.npz"), export_sidecar_written=os.path.exists(es),
                      runner_row=(lrow[-1]["kind"] if lrow else None), stop=phases[-1]["stop"], physical_gate_alone=dd.physical_gate(base + ".npz", c) if os.path.exists(base + ".npz") else None)
        forced["pass_"] = bool(res.get("status") == "failed" and "pre-retirement diagnostic-export check failed" in str(res.get("error")) and "nonfinite values in a" in str(res.get("error")) and kept
                               and set(res.get("scratch_kept") or []) <= set(kept) and forced["archive_kept"] and not forced["retention_file"] and not forced["export_file_written"] and forced["rejected_file_kept"]
                               and not forced["export_sidecar_written"] and forced["runner_row"] == "job_failed" and forced["stop"] and forced["physical_gate_alone"] == [])
    if ok:
        rb = {(r_["id"], r_["dir"]): r_ for r_ in rows}
        for ic in ICS:
            Zn = np.load(os.path.join(FIX_DIR, "records", nat[ic]["id"] + ".npz")); w_ = {}
            for a in ARM_ORDER:
                cid = arms[(ic, a)]["id"]; on = os.path.join(FIX_DIR, "records", cid + ".npz"); off = os.path.join(FIX_DIR, "noexport", "records", cid + ".npz"); Z = np.load(on); u = U_OF[a]
                ident = td.compare_archives(off, on, skip_prefix=()); ep, es = export_paths(FIX_DIR, cid); sd = json.load(open(es)); res = json.load(open(os.path.join(FIX_DIR, "results", cid + ".json")))
                r_on, r_off = rb[(cid, ".")], rb[(cid, "noexport")]
                w_[a] = dict(export_on_off=dict(ident, arrays=len(Z.files), note="every archived array of the export-enabled record against its replay through the unwrapped worker; only_production and only_tdcs must be empty"),
                             export=dict(file=os.path.relpath(ep, FIX_DIR), bytes=sd["bytes"], sha256=sd["sha256"], schema=sd["schema"], checks=sd["checks"], bound_archive=bool(sd["record_npz_sha256"] == res["npz_sha256"] == rc.sha(on))),
                             cost=dict(export=sd["cost"], wall_s=dict(with_export=r_on.get("wall_s"), without=r_off.get("wall_s")), monitor_peak_rss_gb=dict(with_export=r_on["rss_monitor_max_gb"], without=r_off["rss_monitor_max_gb"]),
                                       worker_peak_rss_gb=dict(with_export=(r_on.get("peak_rss_bytes") or 0) / 1e9, without=(r_off.get("peak_rss_bytes") or 0) / 1e9),
                                       note="the two records ran in different phases with another worker beside them; the differences bound the adapter's cost, they do not isolate it"),
                             field_end_mv=float(Z["onset_u"][-1]), field_end_ok=bool(Z["onset_u"][-1] == u), target_mean_rate=Z["rate_window"][:, t, 0].tolist(), native_mean_rate=Zn["rate_window"][:, t, 0].tolist(),
                             mean_rate_shift_sign_matches_offset=bool(np.all(np.sign(Z["rate_window"][:, t, 0] - Zn["rate_window"][:, t, 0]) == np.sign(u))),
                             target_rate_rms=Z["rate_window"][:, t, 1].tolist(), native_rate_rms=Zn["rate_window"][:, t, 1].tolist(), target_rate_min_max=Z["rate_window"][:, t, 2:4].tolist(),
                             rates_all_nodes=dict(pyramidal_min=float(Z["rate_window"][:, :, 2].min()), pyramidal_max=float(Z["rate_window"][:, :, 3].max()), sigmoid_range=[0.0, float(nodes.R_MAX)],
                                                  inside_sigmoid_range=bool(Z["rate_window"][:, :, 2].min() >= 0.0 and Z["rate_window"][:, :, 3].max() <= nodes.R_MAX)),
                             demodulation_passband=dict(passband_hz=list(PASSBAND_HZ), stop_hz=[qn.F0_HZ - qn.STOP_HZ, qn.F0_HZ + qn.STOP_HZ], target_car_f=Z["car_f"][:, t].tolist(), target_ridge_f=Z["ridge_f"][:, t].tolist(),
                                                        target_carrier_inside=bool(np.all((Z["ridge_f"][:, t] > PASSBAND_HZ[0]) & (Z["ridge_f"][:, t] < PASSBAND_HZ[1]))),
                                                        margin_hz=float(min(np.min(Z["ridge_f"][:, t] - PASSBAND_HZ[0]), np.min(PASSBAND_HZ[1] - Z["ridge_f"][:, t]))),
                                                        all_nodes_ridge_f=[float(Z["ridge_f"].min()), float(Z["ridge_f"].max())],
                                                        note="ridge_f is the Welch gamma ridge of the raw rate (30-50 Hz search band), independent of the demodulation; car_f is the demodulated carrier estimate"),
                             cn_mu_equals_native_bold_mu=bool(np.array_equal(Z["cn_mu"][Zn["bold_status"] == 0], Zn["bold_mu"][Zn["bold_status"] == 0])),
                             negative_delivered_rate_samples=res.get("negative_delivered_rate_samples"), physical_ok_nodes=res.get("physical_ok_nodes"), delivered_min=res.get("delivered_min"),
                             regime=dict(car_f=Z["car_f"][:, t].tolist(), car_f_status=Z["car_f_status"][:, t].tolist(), car_low=Z["car_low"][:, t].tolist(), car_rel=Z["car_rel"][:, t].tolist(), car_amp=Z["car_amp"][:, t].tolist(),
                                         car_amp_cv=Z["car_amp_cv"][:, t].tolist(), car_slips=Z["car_slips"][:, t].tolist(), native_car_f=Zn["car_f"][:, t].tolist(), native_car_amp=Zn["car_amp"][:, t].tolist(),
                                         ridge_f=Z["ridge_f"][:, t].tolist(), ridge_p=Z["ridge_p"][:, t].tolist(), native_ridge_p=Zn["ridge_p"][:, t].tolist(),
                                         gamma_power_rate=Z["tgt_spec"][:, 0, 5].tolist(), native_gamma_power_rate=Zn["tgt_spec"][:, 0, 5].tolist(),
                                         crossing_carrier_status=Z["carrier_status"][:, t].tolist(), native_crossing_carrier_status=Zn["carrier_status"][:, t].tolist(),
                                         note="diagnostic, not gating: a missing carrier or a finite regime change under the offset is an outcome, not an implementation failure"))
                w_[a]["pass_"] = bool(ident["pass_"] and ident["same"] == len(Z.files) and not ident["shape_differs"] and not ident["only_production"] and not ident["only_tdcs"] and w_[a]["export"]["bound_archive"]
                                      and w_[a]["field_end_ok"] and w_[a]["cn_mu_equals_native_bold_mu"])
            sd = json.load(open(export_paths(FIX_DIR, nat[ic]["id"])[1])); w_["native_export"] = dict(bytes=sd["bytes"], checks=sd["checks"], cost=sd["cost"])
            w_["pass_"] = bool(all(w_[a]["pass_"] for a in ARM_ORDER)); wit[str(ic)] = w_
    good = [r_ for r_ in rows if r_["dir"] != "forced"]; n_good = len(ICS) * (1 + 2 * len(ARM_ORDER)); conc = bool(len(phases) >= 3 and all(p_["max_concurrent"] == 2 and p_["overlaps"] for p_ in phases[:3]))
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, schedule=td.FIX_SCHED, fixture_dir=os.path.relpath(FIX_DIR, rc.ROOT),
               note="compressed implementation fixture outside the project, not a result", pins=pins_, driver_sha256=rc.sha(os.path.abspath(__file__)), frozen=frozen_hashes(),
               coordinator="manuscript/code/ping/r1_tdcsdose_run.py:schedule", rows=rows, phases=phases, witnesses=wit, forced_export_failure=forced, other_workers_at_start=workers,
               acceptance=f"{n_good} records: status ok, exit 0, no breach, no scratch left, acceptance passed (with the export checks for the export-enabled records, the frozen acceptance for the replays); two concurrent "
                          "workers overlapped in the three parallel phases; per IC every archived array of the export-enabled offset record equals its replay with the export disabled, and the export is bound to its archive; "
                          "the forced export failure kept its scratch, its archive and the rejected file, wrote no retention log, no export and no sidecar, and was refused by the runner, while the physical gate passes on that archive",
               pass_all=bool(ok and len(good) == n_good and all(r_.get("status") == "ok" and r_["exit_code"] == 0 and r_["breach"] is None and not r_["scratch_left"] and r_["acceptance"]["ok"] for r_ in good) and conc
                             and all(wit.get(str(ic), {}).get("pass_") for ic in ICS) and forced and forced["pass_"]))
    os.makedirs(OUT, exist_ok=True); json.dump(out, open(os.path.join(OUT, "fixture.json"), "w"), indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    for r_ in rows:
        print(r_.get("ic"), r_["arm"], r_["cmd"], r_["dir"], r_.get("status"), "wall", round(r_.get("wall_s") or 0), "rss", round(r_["rss_monitor_max_gb"], 2), r_.get("acceptance"))
    print(json.dumps(phases, default=str)); print(json.dumps(forced, default=str)); print("pass_all", out["pass_all"]); return out


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "check":
        checks_main()
    elif cmd == "fixture":
        fixture_main()
    elif cmd == "record":
        r_ = record_main(sys.argv[2]); sys.exit(0 if r_["status"] == "ok" else 1)
    elif cmd == "record_fixture":
        r_ = record_main(sys.argv[2], sys.argv[3], scratch="fixture"); sys.exit(0 if r_["status"] == "ok" else 1)
    elif cmd == "record_fixture_noexport":                                      # the unwrapped worker of r1_tdcsdose: physical gate only, no capture, no export
        r_ = record_main(sys.argv[2], sys.argv[3], scratch="fixture", export=False); sys.exit(0 if r_["status"] == "ok" else 1)
    elif cmd == "record_fixture_forced":                                        # fixture witness only: one NaN in the export, which must fail before retirement
        r_ = record_main(sys.argv[2], sys.argv[3], scratch="forced", force="nonfinite"); sys.exit(0 if r_["status"] == "ok" else 1)
    else:
        raise SystemExit(__doc__)
