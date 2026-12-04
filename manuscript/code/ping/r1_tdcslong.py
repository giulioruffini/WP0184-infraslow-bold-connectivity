"""PING+ long records: one continuous trajectory integrated in committed checkpoint intervals and observed as one record. Specification:
Kaiti's notes/2026-11-28_kaiti_tdcs_state/CONTINUATION_PROTOCOL.md, with PLAN.md and execution_and_paper.md; design note
notes/2026-11-28_klaus_tdcslong/DESIGN.md. Worker driver. Prepared, not released; nothing here starts a block.

Frozen sources, imported and never edited: r1_tdcs.py (bc0c9ba), r1_tdcsdose.py (3b3cfe4), r1_tdcsdeep.py (4504818f...) and the modules
they execute. Their module globals are assigned at run time only (configure(), in the style of r1_tdcsdose and r1_tdcsdeep): BLOCK
"tdcslong", PREFIX, OUT, SCRATCH, the fixture folders, SPEC and pins (those of r1_tdcsdeep plus this driver).

Integration. r1_tdcs.run_tdcs is called once per accepted 10-s segment (r1_stage3.SEGMENT_S, boundary at the retention start) with the
arguments of the accepted record loop r1_tdcs.run_record_tdcs; the statements around the call repeat that loop's bookkeeping. A
checkpoint interval is a whole number of accepted segments (case key continuation.checkpoint_s).

Checkpoints. An interval is written to <record>/work/<k0>_<k1>.partial/ and committed by one rename to <record>/chain/<k0>_<k1>/:
    segment.json   manifest: hashes and sizes of the files, hashes of case, pins, references and genesis, predecessor manifest hash,
                   stream offsets, decimation phases, shadow chain, generator state, index of the state file
    state.bin      every dynamical state at step k1 (neural, target cascade, rate/incoming/noise observation filters, clock, accumulators,
                   onset diagnostics, demodulation context, in-step witnesses), raw bytes in sorted key order
    r.npy c.npy [x.npy]      retained 0.5-ms signals of the interval
    raw.npy y.npy zp.npy     retained fast traces, retired after the window diagnostics that need them
    demod.bin      the 20-Hz demodulation samples completed in the interval
Manifests hold no time, path or process value, so an uninterrupted and a resumed run of one case write identical manifests and reach
the same head hash. verify_chain refuses a missing, altered, foreign, overlapping or discontinuous set, verify_derived altered window
diagnostics; a refusal adds its report and changes no other file. The repair command answers one named refusal: it moves the tail
that does not verify to quarantine/ and deletes nothing, and the record command then recomputes that tail under the original pins.

Retirement. The files that the diagnostics of a window read and the fast traces that they release are functions of the layout alone
(window_files): a window reads the retained intervals from the one that ends at its start to the one that ends at its end, and
releases raw.npy, y.npy and zp.npy of every retained interval that ends one checkpoint interval before its end or earlier. A
diagnostics manifest whose inputs or releases differ from these lists is refused (verify_derived) and releases nothing (released); no
other file is ever accepted as absent or deleted, and a present file is deleted only when every interval that the releasing
diagnostics read is committed with the hashes they read (retire_fast).

Publication. The final stage stages every output under final.partial/ and writes the journal publish.json, which carries the identity
of the run: record, release, and the hashes of the complete case, of the worker pins, of the references and of the genesis.
publish_final compares that identity with the case and sources of the call, requires the journal to list exactly the files that the
case requires, each once (required_artifacts), binds the accepted result to those files, and checks every staged file before it
moves one; it then logs the retention in the output folder, removes the scratch that the case does not keep, records the retention
as complete and removes the journal last. A further call on a published record verifies the completed transaction in the same way
and returns the accepted result.

Indexing. Scoring times in a case are absolute (onset.windows_abs); analysis times are relative to the retained origin t_r =
onset.t_retain0. Sample k of a retained stream with storage interval h lies at retained time (k + 1) h, absolute time t_r + (k + 1) h.
Window [L, H) (absolute) selects the indices [(L - t_r)/h - 1, (H - t_r)/h - 1): its first sample lies at L exactly and is written by
the last step before L; the sample at H is excluded and opens the next window. With t_r = 600 s and h = 0.5 ms, [1000, 2000) starts at
index 799999. layout() forms these ranges from integer steps and mask_problems() requires the accepted mask to select them.

Observation (two passes per parcel, final stage). Pass 1: the mean of X = 270 r_f + p + C_f over the normalization interval, the accepted
expression float(np.mean(.)) on the samples assembled in time order, with the exactly rounded sum beside it. Pass 2: lin_block, the block
form of hemodynamics._lin, through the segment files with the four-state vector and the last input sample carried; total, local and
incoming component each with their own state. The accepted functions r1_observe.bold and hemodynamics.linear_exact are applied to the
whole series of each parcel and must agree bitwise (case key continuation.options.identity_check).

    ../.venv/bin/python r1_tdcslong.py record <case> [<out_dir> <scratch_root>] | verify <record scratch dir>
    ../.venv/bin/python r1_tdcslong.py repair <case> <out_dir> <scratch_root> <SHA-256 of the newest refusal report>
The in-process witnesses are in r1_tdcslong_check.py; launch entries, gates, the benchmark and the gated fixture in r1_tdcslong_run.py.
Not prepared: the noise-driven branch, the target-output filter arm, and the retention of the target's exact stage inputs.
"""
import sys
if __name__ == "__main__":                                                      # run under the module's own name (r1_tdcsdeep): one identity for compiled kernels and their cache
    import r1_tdcslong as _me
    sys.exit(_me.main(sys.argv))
import copy, glob, hashlib, json, math, os, shutil, time, traceback
import numpy as np
from numba import njit
from scipy.signal import welch

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_tdcsdeep as ex                                                        # frozen; its import configures r1_tdcs for the deep block, configure() below reassigns
import nodes, sampler_nb as sn, hemodynamics as hd, r1_core as rc, r1_observe as ro, r1_stage3 as s3, r1_stage3b as s3b, r1_store as rs, r1_q2 as q2, r1_q2natc as qn, r1_q2fast as fq
td = ex.td; dd = ex.dd

FROZEN = {'manuscript/code/ping/r1_tdcs.py': '89b53322263f29fd329474bda9824aec318a22c06568f9a00f16e272d4181c3b',
          'manuscript/code/ping/r1_tdcsdose.py': '15759e4f763347b368ebae69c429ffaa7f615189f93f5f4064dfac13f0fcc593',
          'manuscript/code/ping/r1_tdcsdose_run.py': '0a87671de5de906761c4761273c43d6afcd6411739e2351b08d21836d383fcff',
          'manuscript/code/ping/r1_tdcsdose_report.py': '0ad6efe834a101885caa246a34a74116a194ce15ad1364051b4a00b2ed96c9c1',
          'manuscript/code/ping/r1_tdcs_report.py': '7c5efece4a5b44bf1e604210242c18e43d220f50dc9c37f16726bbfb725ea51a',
          'manuscript/code/ping/r1_tdcsext.py': '5610db5a2893de1598927af748eb31468e58305aad21a22a2669ee4ba57a7b16',
          'manuscript/code/ping/r1_tdcsext_run.py': '2e6fdf933a806ce8c541a876ecab68820ee8af9ce340234170d115f28bf252e5',
          'manuscript/code/ping/r1_tdcsext_report.py': '635fe24e36968b9923a580406b4c9164fef0d7b5b2c841fa5c31ab48e9c14330',
          'manuscript/code/ping/r1_tdcsbrk.py': '0da9a4cd44efe526598f3de8454d33eb93dc66ad155acad214047122f92fcb77',
          'manuscript/code/ping/r1_tdcsbrk_run.py': '17321efbe7d11942958677368564a61ec9858ebcaf15764dede0b3af6da40456',
          'manuscript/code/ping/r1_tdcsbrk_report.py': 'c6cf569eb70b65ec0ad3f1b9c5754ba73dd8efecc5f203aa4a55a4f8c7191cb0',
          'manuscript/code/ping/r1_tdcsdeep.py': '4504818f23a9ca427dae732bc7a32d443cc540b09235897b41dd8fbc7b0a00e4',
          'manuscript/code/ping/r1_tdcsdeep_run.py': '6f7198b3a96541cd009d4a585ba141e6c9745931a18f04622bebf308eafe420a',
          'manuscript/code/ping/r1_tdcsdeep_report.py': 'c321532dda29fbb96b5bf2628ae73f02147afeec68e80bbee2182a1755452f87'}
FORMAT = "tdcslong-1"; BLOCK = "tdcslong"; ROOT_DIR = os.path.join(rc.NOTES, "2026-11-28_klaus_tdcslong")
SCRATCH = os.path.join(rc.SCRATCH, "fit_tdcslong"); FIX_DIR = os.path.join(rc.SCRATCH, "fixture_tdcslong"); FIX_SCRATCH = os.path.join(rc.SCRATCH, "fit_tdcslong_fixture"); WIT_DIR = os.path.join(rc.SCRATCH, "witness_tdcslong")
SPEC_NOTES = ["notes/2026-11-28_kaiti_tdcs_state/CONTINUATION_PROTOCOL.md", "notes/2026-11-28_kaiti_tdcs_state/PLAN.md", "notes/2026-11-28_kaiti_tdcs_state/execution_and_paper.md", "notes/2026-11-28_klaus_tdcslong/DESIGN.md"]
TEMPLATE_IC = 1402; CKPT_S = 100.0; N_PRIMARY = 10; SIGNALS = ("rate", "drive", "bold_own", "bold_ref"); COMPONENTS = ("total", "local", "incoming")
STREAMS05 = ("r", "c"); FAST = ("raw", "y", "zp"); KEPT = ("tgt",); DIAG = ("t_end", "env_mean", "rate_mean", "a_end", "neg", "u_end", "stage_neg"); CLOSURE_TOL = 1e-9
OPTIONS = dict(identity_check=True, modal_plv=False, demod_export=True, target_crossing_times=True, target_raw=False)
ABSENT = dict(e_const="constant-rate control (e_const, e_const_status of r1_delay.analyze_record_fit_delay): not computed for long records; it needs the constant-rate series of all parcels at once",
              cf="observation with the incoming input rebuilt from the filtered rates of the senders (cf_coef, cf_power, cf_flag, cf_mu, cf_status, drive_cf_power of r1_q2.counterfactual): not computed for long records; "
                 "no identity with the production observation is asserted",
              crossing_times="crossing times of the parcels other than the target: not stored; status, reason, frequency, residuals, endpoints and counts are stored for every parcel",
              plv="phase-locking matrix, Kuramoto order and phase validity of the modal projection (r1_observe.phase_stats): computed only when continuation.options.modal_plv is set")
VERIFY_RTOL = 1e-9
SELF_RULE = "own normalization: this record is the zero-field baseline of its tonic state and draw; its means are pinned in norm/<id>.json for its arms"
REF_RULE = ("cn_mu = the pinned normalization means (status 0) of the zero-field long record of the same tonic state and draw; schedule, initial vector, tonic state, input, SC and coupling must match; "
            "a missing or mismatched means file fails the record")


class Refused(RuntimeError):
    """A checkpoint or data set that the worker will not continue from. Nothing is deleted, truncated or overwritten."""


# ------------------------------------------------------------------ configuration, pins, hashing ---------------------------------------
def pins():
    """Worker pins: those of r1_tdcsdeep in its base phase (every executed source of the accepted driver, the matched natives, r1_tdcsdose,
    r1_tdcsdeep) plus this driver."""
    p = ex.pins("base"); p["manuscript/code/ping/r1_tdcslong.py"] = rc.sha(os.path.abspath(__file__)); return p


def frozen_hashes():
    return {f: rc.sha(os.path.join(rc.ROOT, f)) for f in FROZEN}


def configure(out=None):
    td.BLOCK = BLOCK; td.PREFIX = BLOCK; td.OUT = out or ROOT_DIR; td.SCRATCH = SCRATCH; td.FIX_DIR = FIX_DIR; td.FIX_SCRATCH = FIX_SCRATCH
    td.SPEC = "CONTINUATION_PROTOCOL"; td.SPEC_NOTES = list(SPEC_NOTES); td.pins = pins


configure()


def _jd(o):
    return o.tolist() if hasattr(o, "tolist") else str(o)


def canon(o):
    """Canonical JSON bytes: sorted keys, fixed separators. Manifests and the genesis file are written in this form."""
    return json.dumps(o, sort_keys=True, separators=(",", ":"), default=_jd).encode()


def sha_obj(o):
    return hashlib.sha256(canon(o)).hexdigest()


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(16 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _sync(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_canon(path, obj):
    """Canonical JSON written under a temporary name, flushed, renamed."""
    with open(path + ".tmp", "wb") as fh:
        fh.write(canon(obj)); fh.flush(); os.fsync(fh.fileno())
    os.replace(path + ".tmp", path)


def pack(path, arrays):
    """Deterministic container: the C-order bytes of each array in sorted key order. Returns the index (dtype, shape, offset, bytes)."""
    idx = {}; off = 0
    with open(path, "wb") as fh:
        for k in sorted(arrays):
            a = np.asarray(arrays[k]); b = a.tobytes(order="C"); fh.write(b); idx[k] = dict(dtype=a.dtype.str, shape=[int(x) for x in a.shape], offset=off, nbytes=len(b)); off += len(b)
        fh.flush(); os.fsync(fh.fileno())
    return idx


def unpack(path, idx):
    buf = open(path, "rb").read()
    if len(buf) != sum(v["nbytes"] for v in idx.values()):
        raise Refused(f"{path}: {len(buf)} bytes, index describes {sum(v['nbytes'] for v in idx.values())}")
    return {k: np.frombuffer(buf, dtype=np.dtype(v["dtype"]), count=int(np.prod(v["shape"], dtype=np.int64)), offset=v["offset"]).reshape(v["shape"]).copy() for k, v in idx.items()}


# ------------------------------------------------------------------ cases ---------------------------------------------------------------
def make_sched(shadow_end, ramp_end, score_start, window_s, n_windows):
    """Schedule dictionary of r1_tdcs.apply_sched: retention and observation origin at the end of the ramp, consecutive equal windows, normalization = their union."""
    wins = tuple((float(score_start + k * window_s), float(score_start + (k + 1) * window_s)) for k in range(n_windows)); t_total = wins[-1][1]
    return dict(shadow_end=float(shadow_end), ramp_end=float(ramp_end), t_total=float(t_total), retain=float(t_total - ramp_end), win_abs=wins, norm_abs=(wins[0][0], wins[-1][1]))


LONG_SCHED = make_sched(400.0, 600.0, 1000.0, 1000.0, N_PRIMARY)


def tonic_decl(mv, state):
    """Declared tonic state of a case (key field.tonic): an equivalent offset mv (mV) at the target and its increment dp = mv a3 / (A3 J3)."""
    return dict(target=td.TARGET, label=td.TARGET_LABEL, state=str(state), mv_equivalent=float(mv), dp_per_s=ex.tonic_dp(float(mv)),
                rule="dp = mv a3 / (A3 J3) with the kernel constants a3 = sampler_nb._a1[2], A3 = sampler_nb._A1[2], J3 = sampler_nb._C1[2] (r1_tdcsdeep.tonic_dp); the worker computes it and refuses another declared value",
                constants=dict(a3=float(sn._a1[2]), A3=float(sn._A1[2]), J3=float(sn._C1[2])),
                site="added to the target's entry of the verified native tonic input vector; every other parcel input and the coupling compensation mean are unchanged",
                start="present from initialization (t = 0); the full neural initial vector of the declared key on the native chart is used unchanged, whatever the tonic state",
                observation="the tonic vector enters the BOLD drive X = 270 r_f + p + C_f, so the mean drive of the target contains the increment",
                case_hashes="x0_sha, chart_sha and p_sha are those of the native input and chart: the worker verifies the native input against p_sha and then adds the increment")


def tonic_problems(ton):
    if not isinstance(ton, dict):
        return ["the case declares no tonic state (field.tonic)"]
    pr = []; mv = ton.get("mv_equivalent")
    if ton.get("target") != td.TARGET or ton.get("label") != td.TARGET_LABEL:
        pr.append("tonic target differs from the accepted target")
    if not isinstance(mv, float) or not np.isfinite(mv):
        pr.append("tonic offset is not a finite float")
    elif ton.get("dp_per_s") != ex.tonic_dp(mv) or ton.get("constants") != dict(a3=float(sn._a1[2]), A3=float(sn._A1[2]), J3=float(sn._C1[2])):
        pr.append(f"tonic increment {ton.get('dp_per_s')!r} differs from mv a3 / (A3 J3) = {ex.tonic_dp(mv)!r}")
    return pr


def cont_decl(ckpt_s=CKPT_S, options=None):
    """Declared continuation and observation of a case (key continuation)."""
    o = dict(OPTIONS); o.update(options or {})
    return dict(format=FORMAT, checkpoint_s=float(ckpt_s), segment_s=float(s3.SEGMENT_S), options=o,
                integration="r1_tdcs.run_tdcs per accepted segment with the arguments of r1_tdcs.run_record_tdcs; a checkpoint interval is a whole number of segments",
                commit="work/<k0>_<k1>.partial renamed to chain/<k0>_<k1>; manifests hold no time, path or process value",
                fast_traces="raw rate, delivered deviation and modal projection are retired after the diagnostics of their window, except the last interval of that window",
                observer=dict(origin="the first retained sample, with zero hemodynamic state; no reset at any later sample", mean="float(np.mean(X[normalization interval])), numpy pairwise order on the samples assembled in time order; "
                              "math.fsum of the same samples stored beside it", waveform="lin_block (block form of hemodynamics._lin) with the four-state vector and the last input sample carried",
                              components="total X/mu - 1, local (270 r_f + p)/mu - 1, incoming C_f/mu, each with its own state"),
                fc="trajectory FC = normalized arithmetic mean of the window covariances scale Re(F F^H) of the closed 0.01-0.1 Hz Hann coefficients at 0.5 ms; mean-window FC stored separately; undefined entries carry a status",
                demodulation="r1_q2natc._fir_dec streamed with its context in the checkpoint; the record mean is removed after filtering through the responses to the unit carrier and to the unit constant; "
                             "the incoming signal G W y is formed in the row order of the kernel's coupling loop")


def demod_decl():
    return dict(export=True, file="demod/<id>.npz", keys=list(ex.EXPORT_KEYS), nodes="all 82 parcels", rate_hz=qn.FS / (qn.D1 * qn.D2), f0_hz=qn.F0_HZ,
                signals="a = 2 LP[(r - <r>) exp(-i 2 pi f0 t)] of the raw sender rate, c the same of C = G W y, s = LP[r - <r>], sC = LP[C - <C>]; production FIR pair and lattice of r1_q2natc.demod_stream; "
                        "means over the retained record, removed after filtering (continuation.demodulation)")


def long_case(state, mv, arm, ic, sched=None, ref=None, ckpt_s=CKPT_S, options=None, S=None):
    """One long-record case: r1_tdcs.tdcs_cases on the accepted native case of key TEMPLATE_IC for the arm, with the schedule, the declared
    tonic state, the continuation declaration and the reference (None: the record is its own baseline). For another key the identifier,
    the key and the hash of its initial vector are replaced; nothing else differs (case_problems)."""
    sched = LONG_SCHED if sched is None else sched; nref = dict(self=True, rule=SELF_RULE) if ref is None else dict(ref); prev = td.PREFIX; td.PREFIX = f"{BLOCK}{state}"
    try:
        c = td.tdcs_cases(sched, arms=(arm,), which=[("plus", TEMPLATE_IC)], nrefs={("plus", TEMPLATE_IC): nref})[0]
    finally:
        td.PREFIX = prev
    if int(ic) != TEMPLATE_IC:
        _, _, ics = s3b.setup_auto(float(c["beta_over_H"]), (int(ic),), S=S)
        if f"_ic{TEMPLATE_IC}_" not in c["id"]:
            raise RuntimeError("identifier of the template case carries no key")
        c["id"] = c["id"].replace(f"_ic{TEMPLATE_IC}_", f"_ic{int(ic)}_"); c["ic"] = int(ic); c["x0_sha"] = s3.sha_arr(ics[int(ic)][0])
    c["field"]["tonic"] = tonic_decl(mv, state); c["demod"] = demod_decl(); c["continuation"] = cont_decl(ckpt_s, options)
    return json.loads(json.dumps(c, default=str))


def case_problems(c):
    """Keys of a long case that differ from the accepted native case of the template key outside the declared variation."""
    ref = td.reference("plus", TEMPLATE_IC)["case"]; allowed = td.VARY | td.VARY_SCHED | {"continuation"} | ({"ic", "x0_sha"} if c.get("ic") != TEMPLATE_IC else set())
    return sorted(k for k in set(c) | set(ref) if k not in allowed and json.dumps(c.get(k), sort_keys=True, default=str) != json.dumps(ref.get(k), sort_keys=True, default=str))


def layout(c):
    """Integer layout of a case, or problems. Steps are absolute; columns are retained sample indices (sample k of a stream lies at
    retained time (k + 1) times its storage interval)."""
    on = c["onset"]; dt = float(c["dt"]); co = c.get("continuation") or {}; pr = []
    if co.get("format") != FORMAT or co.get("segment_s") != float(s3.SEGMENT_S):
        return None, ["the case does not declare this continuation format and the accepted segment length"]
    try:
        n_seg = rc.steps(s3.SEGMENT_S, dt); n_ck = rc.steps(co["checkpoint_s"], dt); n_A = rc.steps(on["t_retain0"], dt); n_total = rc.steps(on["t_total"], dt); n_sh = rc.steps(on["shadow_end"], dt)
        er = rc.steps(rc.STORE_R, dt); ez = rc.steps(rc.STORE_Z, dt); wa = [tuple(rc.steps(x, dt) for x in w) for w in on["windows_abs"]]; na = tuple(rc.steps(x, dt) for x in on["norm_abs"])
    except (ValueError, KeyError) as e:
        return None, [f"schedule is not a whole number of steps: {e!r}"]
    if n_ck % n_seg or n_ck <= 0:
        pr.append("checkpoint interval is not a whole number of accepted segments")
    if any(k % n_ck for k in (n_A, n_total)) or n_sh % n_seg or not 0 < n_sh <= n_A < n_total:
        pr.append("shadow end, retention start or record end is not a segment or checkpoint boundary")
    if on["t_retain0"] != on["ramp_end"] or abs(c["T"] - (on["t_total"] - on["t_retain0"])) > 1e-9:
        pr.append("the retained interval does not start at the end of the ramp, or T differs from it")
    if not wa or any(b - a != wa[0][1] - wa[0][0] or a % n_ck or b % n_ck for a, b in wa) or any(wa[k + 1][0] != wa[k][1] for k in range(len(wa) - 1)) or wa[0][0] <= n_A or wa[-1][1] > n_total:
        pr.append("scoring windows are not consecutive, equal, checkpoint-aligned intervals after the retention start")
    elif na != (wa[0][0], wa[-1][1]):
        pr.append("the normalization interval is not the union of the scoring windows")
    if any(not (x == "final" or (isinstance(x, int) and 0 < x < n_total and x % n_ck == 0)) for x in (co.get("reexec_at") or ())):
        pr.append("a declared restart point is not a checkpoint boundary inside the record or the word final")
    if not isinstance(co.get("keep_chain", False), bool):
        pr.append("continuation.keep_chain is not a boolean")
    rel = [[lo - on["t_retain0"], hi - on["t_retain0"]] for lo, hi in on["windows_abs"]]
    if json.dumps(rel) != json.dumps(c["windows"]) or json.dumps([on["norm_abs"][0] - on["t_retain0"], on["norm_abs"][1] - on["t_retain0"]]) != json.dumps(c["norm"]):
        pr.append("relative windows or normalization interval differ from the absolute ones")
    if pr:
        return None, pr
    col = lambda k, e=1: (k - n_A) // e - 1                                    # first sample at or after absolute step time k dt: retained index k/e - n_A/e - 1
    L = dict(dt=dt, n_seg=n_seg, n_ck=n_ck, n_A=n_A, n_total=n_total, n_sh=n_sh, er=er, ez=ez, wins_abs=wa, norm_abs=na, n_ret=n_total - n_A,
             plan=[(k, k + n_ck) for k in range(0, n_total, n_ck)],
             raw=[(col(a), col(b)) for a, b in wa + [na]], r=[(col(a, er), col(b, er)) for a, b in wa + [na]], zp=[(col(a, ez), col(b, ez)) for a, b in wa + [na]], primary=len(wa) == N_PRIMARY,
             target_raw=bool((co.get("options") or {}).get("target_raw")))
    return L, []


def mask_problems(c, L):
    """The accepted masks r1_observe.mask on the three retained time grids against the integer ranges of the layout (windows, then the
    normalization interval): the sample sets of the accepted chain, evaluated once per record."""
    pr = []; wins = [tuple(w) for w in c["windows"]] + [tuple(c["norm"])]
    for kind, store, n in (("raw", L["dt"], L["n_ret"]), ("r", rc.STORE_R, L["n_ret"] // L["er"]), ("zp", rc.STORE_Z, L["n_ret"] // L["ez"])):
        t = ro.times(n, store)
        for w, (lo, hi) in enumerate(wins):
            ix = np.flatnonzero(ro.mask(t, lo, hi)); a, b = L[kind][w]
            if ix.size != b - a or ix.size == 0 or int(ix[0]) != a or int(ix[-1]) != b - 1:
                pr.append(f"{kind} interval {w}: accepted mask selects {ix.size} samples from {int(ix[0]) if ix.size else None}, layout [{a}, {b})")
    return pr


def tonic_vector(p_native, c, info=None):
    """The tonic input vector of the record: the verified native vector with the declared increment at the target."""
    ton = c["field"].get("tonic"); pr = tonic_problems(ton)
    if pr or c.get("branch") != "plus":
        raise RuntimeError("tonic state refused: " + "; ".join(pr or ["only the PING+ branch is prepared"]))
    p = np.array(p_native, float); p_nat = float(p[td.TARGET]); dp = ex.tonic_dp(ton["mv_equivalent"])
    if ton["mv_equivalent"] != 0.0:
        p[td.TARGET] = p_nat + dp
    if info is not None:
        info.update(target=td.TARGET, state=ton["state"], mv_equivalent=ton["mv_equivalent"], p_target_native=p_nat, dp_per_s=dp, p_target=float(p[td.TARGET]),
                    others_unchanged=bool(np.array_equal(np.delete(p, td.TARGET), np.delete(np.asarray(p_native, float), td.TARGET))), native_p_sha=s3.sha_arr(p_native), case_p_sha=c.get("p_sha"))
    return p


# ------------------------------------------------------------------ reference normalization (arms) -------------------------------------
MATCH = ("windows", "norm", "dt", "T", "x0_sha", "p_sha", "W_sha", "chart_sha", "G", "alpha", "beta", "m", "ic", "branch")
MATCH_ON = ("shadow_end", "ramp_end", "t_total", "t_retain0", "windows_abs", "norm_abs")


def initial_check(x0):
    """The protocol's check of an initial vector: finite states, and initial sigmoid rates strictly inside their range, without clipping."""
    x0 = np.asarray(x0, float); N = x0.shape[0]; r0 = np.empty(N); td._rates(x0, np.zeros(N), r0); pv0 = np.array([sn._sig(x0[i, 6] + x0[i, 8], sn._V0PV) for i in range(N)]); rmax = float(nodes.R_MAX)
    return dict(x0_sha=s3.sha_arr(x0), finite=bool(np.all(np.isfinite(x0))), pyramidal_rate=[float(r0.min()), float(r0.max())], pv_rate=[float(pv0.min()), float(pv0.max())], sigmoid_range=[0.0, rmax],
                rates_strictly_inside=bool(r0.min() > 0.0 and r0.max() < rmax and pv0.min() > 0.0 and pv0.max() < rmax))


def norm_paths(out_dir, cid):
    return os.path.join(out_dir, "norm", cid + ".json")


def reference_entry(out_dir, base_case):
    """The pinned normalization means of an accepted zero-field long record in out_dir, as the reference of an arm case."""
    cid = base_case["id"]; npth = norm_paths(out_dir, cid); ap = os.path.join(out_dir, "records", cid + ".npz"); res = json.load(open(os.path.join(out_dir, "results", cid + ".json"))); nj = json.load(open(npth)); h = rc.sha(ap)
    if res.get("status") != "ok" or (res.get("normalization") or {}).get("sha256") != rc.sha(npth) or not (h == res.get("npz_sha256") == nj.get("npz_sha256")):
        raise RuntimeError(f"baseline not accepted, or its means file is not the one its result and archive name: {cid}")
    return dict(id=cid, means=os.path.relpath(npth, rc.ROOT), means_sha256=rc.sha(npth), archive=os.path.relpath(ap, rc.ROOT), npz_sha256=h, case_sha256=sha_obj(base_case), branch="plus", realization=base_case["ic"], self=False, rule=REF_RULE)


def reference_means(c):
    """The reference normalization of a case: None for a baseline (own normalization); otherwise the pinned means, with the baseline case
    of the means file compared with this case in everything but the field arm."""
    nr = c["native_reference"]
    if nr.get("self"):
        if c["field"]["u_mv"] != 0.0 or c["filter"]["arm"] != "native":
            raise RuntimeError("a record with a field needs the pinned means of its zero-field baseline")
        return None, dict(self=True)
    pth = os.path.join(rc.ROOT, nr["means"])
    if not os.path.exists(pth):
        raise RuntimeError(f"reference means missing ({nr['means']}): the intervention normalization cannot be formed")
    if rc.sha(pth) != nr["means_sha256"]:
        raise RuntimeError("reference means file differs from the hash pinned in the case")
    nj = json.load(open(pth)); bc = nj["case"]; bad = [k for k in MATCH if json.dumps(bc.get(k), sort_keys=True) != json.dumps(c.get(k), sort_keys=True)]
    bad += [f"onset.{k}" for k in MATCH_ON if json.dumps(bc["onset"].get(k)) != json.dumps(c["onset"].get(k))]
    if bc["field"].get("tonic") != c["field"].get("tonic"):
        bad.append("field.tonic")
    if bc["field"].get("u_mv") != 0.0 or bc["filter"].get("arm") != "native" or not bc["native_reference"].get("self"):
        bad.append("reference is not a zero-field baseline")
    if nj.get("id") != nr.get("id") or sha_obj(bc) != nr.get("case_sha256") or nj.get("npz_sha256") != nr.get("npz_sha256"):
        bad.append("identity of the means file differs from the case")
    if bad:
        raise RuntimeError(f"reference means do not match the case in {bad}")
    mu = np.array([float.fromhex(x) for x in nj["mu_hex"]]); status = np.array(nj["status"], np.int64)
    if mu.shape != (82,) or not np.array_equal(mu, np.array(nj["mu"], float)):
        raise RuntimeError("reference means are malformed")
    mu = np.where(status == 0, mu, np.nan)
    if not np.isfinite(mu).any():
        raise RuntimeError("reference has no assessed normalization mean")
    return mu, dict(self=False, id=nr["id"], means=nr["means"], means_sha256=nr["means_sha256"], npz_sha256=nr["npz_sha256"], assessed_nodes=int(np.isfinite(mu).sum()), shadow=nj.get("shadow"))


# ------------------------------------------------------------------ chain: genesis, manifests, verification ----------------------------
def seg_name(k0, k1):
    return f"{int(k0):010d}_{int(k1):010d}"


def paths(scratch_root, cid):
    d = os.path.join(scratch_root, cid)
    return dict(dir=d, chain=os.path.join(d, "chain"), work=os.path.join(d, "work"), quarantine=os.path.join(d, "quarantine"), derived=os.path.join(d, "derived"), genesis=os.path.join(d, "record.json"),
                events=os.path.join(d, "events.json"), retired=os.path.join(d, "retired.json"), final=os.path.join(d, "final.partial"), publish=os.path.join(d, "publish.json"))


def refuse(P, problems, where):
    """Write the refusal report beside the record (a new file; nothing else is touched) and raise."""
    rep = dict(refused=time.strftime("%Y-%m-%d %H:%M:%S %Z"), where=where, problems=[str(x) for x in problems])
    if os.path.isdir(P["dir"]):
        k = len(glob.glob(os.path.join(P["dir"], "refusal_*.json"))); write_canon(os.path.join(P["dir"], f"refusal_{k:03d}.json"), rep)
    raise Refused(f"{where}: " + "; ".join(str(x) for x in problems))


def window_files(L, w):
    """What the diagnostics of scoring window w read and release, from the layout alone. The samples of window [a, b) lie at steps
    [a - 1, b - 1), so the window reads every stream file of the retained intervals from the one that ends at a, which holds its first
    sample, to the one that ends at b. It releases the fast traces (FAST) of every retained interval that ends at b - n_ck or earlier; the
    last interval of the window is kept, because it holds the first sample of the next window. Returns (inputs, releases, kept): two
    lists of (interval name, file name) in the order in which stage() writes them, and the name of the kept interval. No manifest is
    read here."""
    a, b = L["wins_abs"][w]; n_ck = L["n_ck"]; kinds = sorted(STREAMS05 + FAST + (KEPT if L["target_raw"] else ())); ret = [(k0, k1) for k0, k1 in L["plan"] if k0 >= L["n_A"]]
    return ([(seg_name(k0, k1), k + ".npy") for k0, k1 in ret if k1 > a - 1 and k0 < b for k in kinds], [(seg_name(k0, k1), k + ".npy") for k0, k1 in ret if k1 <= b - n_ck for k in FAST], seg_name(b - n_ck, b))


def geometry_problems(man, L, w):
    """The inputs, the releases and the kept interval of a diagnostics manifest of window w against window_files: every entry that the
    layout does not list, with the reason, and every listed entry that the manifest lacks. Hashes are not compared here."""
    inp, rel, kept = window_files(L, w); plan = {seg_name(k0, k1): (k0, k1) for k0, k1 in L["plan"]}; b = L["wins_abs"][w][1]; pr = []
    try:
        gi = [(r["segment"], r["file"]) for r in man.get("inputs") or []]; gr = [(r["segment"], r["file"]) for r in man.get("releases") or []]
        if not all(isinstance(r["sha256"], str) for r in list(man.get("inputs") or []) + list(man.get("releases") or [])):
            raise TypeError("an entry without hash")
    except (KeyError, TypeError) as e:
        return [f"inputs or releases are malformed ({e!r})"]
    def why(s_, f):
        if s_ not in plan or plan[s_][0] < L["n_A"]:
            return "not a retained interval of this record"
        if f not in [k + ".npy" for k in FAST]:
            return "not a fast trace"
        if s_ == kept:
            return "the last interval of the window, which holds the first sample of the next window"
        return "an interval after the window" if plan[s_][1] > b else "not released by this window"
    if gi != inp or gr != rel:                                                 # equal lists are the ordinary case and need no search
        si, sr, sgi, sgr = set(inp), set(rel), set(gi), set(gr)
        pr += [f"releases {s_}/{f}: {why(s_, f)}" for s_, f in gr if (s_, f) not in sr] + [f"does not release {s_}/{f}, which the layout releases" for s_, f in rel if (s_, f) not in sgr]
        pr += [f"reads {s_}/{f}, which the layout does not list for this window" for s_, f in gi if (s_, f) not in si] + [f"does not list the input {s_}/{f}, which the window reads" for s_, f in inp if (s_, f) not in sgi]
        if not pr:
            pr.append("inputs or releases are repeated or out of order")
    if man.get("kept") != kept:
        pr.append(f"kept interval {man.get('kept')!r} differs from the last interval of the window, {kept}")
    return pr


def release_manifests(P, L):
    """The committed diagnostics manifests that release files: those of the leading windows win_00, win_01, ... that are verified, name
    their own window, and have inputs and releases equal to the lists of the layout (geometry_problems). The walk ends at the first
    window whose manifest is absent, unreadable or otherwise; that manifest and every later one release nothing, and verify_derived
    reports it."""
    out = []
    for w in range(len(L["wins_abs"])):
        try:
            man = json.load(open(os.path.join(P["derived"], f"win_{w:02d}", "manifest.json")))
        except Exception:
            break
        if not (isinstance(man, dict) and (man.get("verified") or {}).get("pass_") and man.get("window") == w and not geometry_problems(man, L, w)):
            break
        out.append(man)
    return out


def geometry_scan(P, L):
    """geometry_problems of every readable diagnostics manifest in derived/, by directory name. Run.open refuses on these before it
    accepts the absence of any file, so that a manifest with a list the layout does not give is named as the cause."""
    pr = []
    for e in sorted(e for e in (os.listdir(P["derived"]) if os.path.isdir(P["derived"]) else []) if e.startswith("win_") and e[4:].isdigit() and int(e[4:]) < len(L["wins_abs"])):
        try:
            man = json.load(open(os.path.join(P["derived"], e, "manifest.json")))
        except Exception:
            continue                                                            # verify_derived reports an unreadable manifest
        if isinstance(man, dict):
            pr += [f"{e}: {x}" for x in geometry_problems(man, L, int(e[4:]))]
    return pr


def released(P, L):
    """Files that committed diagnostics stages release for retirement: {(interval, file): sha256}, from release_manifests only."""
    return {(r["segment"], r["file"]): r["sha256"] for man in release_manifests(P, L) for r in man["releases"]}


def verify_chain(P, G, L, deep=True, names=None, rel=None, info=None):
    """The committed intervals of a record against its genesis G and layout L. Returns (segments, problems); segments are dictionaries
    (name, k0, k1, manifest, manifest_sha256, dir). Read only. For the repair command: names restricts the walk to these directory
    names, rel replaces the release map of the committed diagnostics, and info receives first_bad, the index of the first interval
    that does not verify."""
    pr = []; segs = []; want = [seg_name(a, b) for a, b in L["plan"]]
    if names is None:
        names = sorted(os.listdir(P["chain"])) if os.path.isdir(P["chain"]) else []
    if names != want[:len(names)]:
        pr.append(f"chain directories are not the planned intervals from step 0 without gap, overlap or extra entry: found {names[:3]}...{names[-2:]} ({len(names)}), unexpected {sorted(set(names) - set(want))[:4]}, "
                  f"first missing {next((w for w in want[:len(names)] if w not in names), None)}")
        return segs, pr
    rel = released(P, L) if rel is None else rel; prev = None; off = {k: 0 for k in STREAMS05 + FAST + KEPT + ("x", "demod")}
    for j, nm in enumerate(names):
        d = os.path.join(P["chain"], nm); mp = os.path.join(d, "segment.json")
        if info is not None:
            info["first_bad"] = j                                               # removed below when the walk ends without a problem
        try:
            raw = open(mp, "rb").read(); man = json.loads(raw)
        except Exception as e:
            pr.append(f"{nm}: manifest unreadable ({e!r})"); break
        if canon(man) != raw:
            pr.append(f"{nm}: manifest is not in canonical form")
        k0, k1 = L["plan"][j]
        if man.get("format") != FORMAT or man.get("id") != G["id"] or (man.get("k0"), man.get("k1"), man.get("index")) != (k0, k1, j):
            pr.append(f"{nm}: format, record or step range differs from the plan")
        for key in ("case_sha256", "pins_sha256", "references_sha256"):
            if man.get(key) != G[key]:
                pr.append(f"{nm}: {key} differs from the genesis of this run")
        if man.get("genesis_sha256") != G["genesis_sha256"]:
            pr.append(f"{nm}: genesis hash differs")
        want_prev = None if prev is None else dict(name=prev["name"], manifest_sha256=prev["manifest_sha256"])
        if man.get("predecessor") != want_prev:
            pr.append(f"{nm}: predecessor differs from the preceding manifest")
        listed = dict(man.get("files") or {}); present = set(os.listdir(d)) - {"segment.json"}
        if present - set(listed):
            pr.append(f"{nm}: unlisted files {sorted(present - set(listed))}")
        for fn, rec in sorted(listed.items()):
            fp = os.path.join(d, fn)
            if not os.path.exists(fp):
                if rel.get((nm, fn)) != rec["sha256"]:
                    pr.append(f"{nm}/{fn}: missing and not released by a committed diagnostics stage")
                continue
            if os.path.getsize(fp) != rec["bytes"]:
                pr.append(f"{nm}/{fn}: {os.path.getsize(fp)} bytes, manifest {rec['bytes']}")
            elif deep and sha_file(fp) != rec["sha256"]:
                pr.append(f"{nm}/{fn}: content hash differs from the manifest")
        for kind, s_ in (man.get("streams") or {}).items():
            if s_["col0"] != off[kind]:
                pr.append(f"{nm}: stream {kind} starts at {s_['col0']}, expected {off[kind]}")
            off[kind] = s_["col0"] + s_["ncol"]
        dmn = man.get("demod")
        if dmn:
            if dmn["k_first"] != off["demod"]:
                pr.append(f"{nm}: demodulation samples start at {dmn['k_first']}, expected {off['demod']}")
            off["demod"] += dmn["n"]
        oa = man.get("offsets_after") or {}
        if any(oa.get(k) != off[k] for k in list(man.get("streams") or {}) + ["demod"]):
            pr.append(f"{nm}: committed stream offsets differ from the sum of the intervals")
        prev = dict(name=nm, k0=k0, k1=k1, manifest=man, manifest_sha256=hashlib.sha256(raw).hexdigest(), dir=d); segs.append(prev)
        if pr:
            break
    if info is not None and not pr:
        info.pop("first_bad", None)
    return segs, pr


def verify_derived(P, G, L, segs):
    """The committed window diagnostics of a record: directories win_00, win_01, ... without gap, each with a canonical, verified manifest
    of this genesis and window, the diagnostics file that the manifest names, inputs and releases that are exactly the lists that the
    layout gives for the window (geometry_problems: no extra, missing, foreign or premature entry), and hashes equal to the file hashes
    of the committed intervals segs. Returns (manifests of the leading windows that hold, problems, expect). expect maps the name of an
    interval that is not committed to the file hashes that kept diagnostics read: a recomputed interval must reproduce them
    (Run.write_partial). Entries of an interrupted or rejected stage (*.partial, *.rejected) are not read here. Read only."""
    pr = []; mans = []; expect = {}; by = {s["name"]: s["manifest"]["files"] for s in segs}
    ents = sorted(e for e in (os.listdir(P["derived"]) if os.path.isdir(P["derived"]) else []) if not e.endswith((".partial", ".rejected")))
    for k, e in enumerate(ents):
        d = os.path.join(P["derived"], e); bad = []; exp = {}
        if e != f"win_{k:02d}" or k >= len(L["wins_abs"]):
            pr.append(f"derived entry {e} is not the window diagnostics expected at position {k}"); break
        try:
            raw = open(os.path.join(d, "manifest.json"), "rb").read(); man = json.loads(raw)
        except Exception as err:
            pr.append(f"{e}: manifest unreadable ({err!r})"); break
        a, b = L["wins_abs"][k]; bp = os.path.join(d, "win.bin"); fr = man.get("file") or {}
        if canon(man) != raw:
            bad.append("manifest is not in canonical form")
        if man.get("format") != FORMAT or man.get("id") != G["id"] or man.get("window") != k or man.get("steps") != [int(a), int(b)] or man.get("genesis_sha256") != G["genesis_sha256"]:
            bad.append("format, record, window or genesis differs from this run")
        if not (man.get("verified") or {}).get("pass_"):
            bad.append("diagnostics are not verified")
        if not os.path.exists(bp) or os.path.getsize(bp) != fr.get("bytes") or sha_file(bp) != fr.get("sha256"):
            bad.append("diagnostics file is missing or differs from the manifest")
        geo = geometry_problems(man, L, k); bad += geo                          # the lists of the layout, before any hash of the manifest is used
        for r in ([] if geo else list(man.get("inputs") or []) + list(man.get("releases") or [])):
            if r["segment"] in by:
                if (by[r["segment"]].get(r["file"]) or {}).get("sha256") != r["sha256"]:
                    bad.append(f"{r['segment']}/{r['file']} differs from the committed interval")
            elif exp.setdefault(r["segment"], {}).setdefault(r["file"], r["sha256"]) != r["sha256"]:
                bad.append(f"{r['segment']}/{r['file']} is named with two hashes")
        bad += [f"{s_}/{f_} is named with another hash than by the diagnostics of an earlier window" for s_, fs in exp.items() for f_, h_ in fs.items() if expect.get(s_, {}).get(f_, h_) != h_]
        if bad:
            pr += [f"{e}: {x}" for x in sorted(set(bad))]; break
        mans.append(man)
        for s_, fs in exp.items():
            expect.setdefault(s_, {}).update(fs)
    return mans, pr, expect


# ------------------------------------------------------------------ in-step pieces: coupling, demodulation, observer --------------------
@njit(cache=True)
def couple_block(Y, rp, ci, wv, G, out):
    """out[i, k] = G * sum_q wv[q] Y[ci[q], k] in the row order of the kernel's coupling loop (r1_q2._coupling), column by column."""
    N, n = Y.shape
    for k in range(n):
        for i in range(N):
            acc = 0.0
            for q in range(rp[i], rp[i + 1]):
                acc += wv[q] * Y[ci[q], k]
            out[i, k] = G * acc


def couple(Y, csr, G):
    Y = np.ascontiguousarray(Y, float); out = np.empty(Y.shape); couple_block(Y, csr[0], csr[1], csr[2], float(G), out); return out


@njit(cache=True)
def lin_block(w, Phi, Pa, Pb, C, x, w_prev, first, dt_in, out):
    """hemodynamics._lin for one block of a longer input. x (4,) is the state at the previous input sample and is advanced in place. first:
    the block starts the record, out[0] is the output of the initial state at w[0] (as hemodynamics._lin). Otherwise w_prev is the last
    input sample of the previous block and the bridging interval from w_prev to w[0] is advanced first, with the same statements, so
    that out[0] belongs to w[0] and no output is produced twice. Returns the last input sample."""
    xn = np.empty(4); i0 = 0; prev = w_prev
    if first:
        out[0] = C[0] * x[0] + C[1] * x[1] + C[2] * x[2] + C[3] * x[3]
        i0 = 1; prev = w[0]
    for i in range(i0, w.size):
        a = prev; b = (w[i] - prev) / dt_in
        for r in range(4):
            acc = Pa[r] * a + Pb[r] * b
            for c in range(4):
                acc += Phi[r, c] * x[c]
            xn[r] = acc
        for r in range(4):
            x[r] = xn[r]
        out[i] = C[0] * x[0] + C[1] * x[1] + C[2] * x[2] + C[3] * x[3]
        prev = w[i]
    return prev


class Observer:
    """One linear-BOLD component as a continuous pass through blocks: four-state vector and last input sample carried, never reset."""
    def __init__(self, dt_in=rc.STORE_R):
        Phi, Pa, Pb = hd._interval_maps(dt_in); _, _, C = hd.linear_matrices()
        self.Phi = np.ascontiguousarray(Phi); self.Pa = Pa.copy(); self.Pb = Pb.copy(); self.C = C; self.dt = float(dt_in); self.x = np.zeros(4); self.last = 0.0; self.first = True; self.n = 0

    def block(self, w):
        w = np.ascontiguousarray(w, float)
        if w.ndim != 1 or w.size < 1 or not np.all(np.isfinite(w)):
            raise ValueError("observer input must be a finite 1-D block of at least one sample")
        out = np.empty(w.size); self.last = float(lin_block(w, self.Phi, self.Pa, self.Pb, self.C, self.x, float(self.last), self.first, self.dt, out)); self.first = False; self.n += w.size
        return out

    def state(self):
        return dict(x=self.x.copy(), last=self.last, n=self.n)


class Demod:
    """The two FIR stages of r1_q2natc.demod_stream as a stream. Stage A output k uses retained raw columns [D1 k, D1 k + LA - 1], stage B
    output k the stage-A outputs [D2 k, D2 k + LB - 1]: the lattice of the accepted function, anchored at the first retained sample.
    The accepted kernel r1_q2natc._fir_dec is called with the accepted products; unconsumed columns of each stage are kept (and
    checkpointed). mref_r, mref_c: per-parcel constants removed before filtering (zero in production; the witness passes the accepted
    record means). Two unit rows, the carrier phase and the constant one, pass through the same stages for the mean correction."""
    def __init__(self, N, dt, t_ret, csr, G, mref_r=None, mref_c=None):
        lp = qn.design_lp(); self.hA = lp["A"]; self.hB = lp["B"]; self.LA = self.hA.size; self.LB = self.hB.size; self.N = N; self.dt = float(dt); self.t_ret = float(t_ret); self.csr = csr; self.G = float(G)
        self.mr = np.zeros(N) if mref_r is None else np.asarray(mref_r, float).copy(); self.mc = np.zeros(N) if mref_c is None else np.asarray(mref_c, float).copy()
        self.R = np.empty((N, 0)); self.Cb = np.empty((N, 0)); self.A = np.empty((4, N, 0), complex); self.U = np.empty((2, 0), complex); self.kA = 0; self.kB = 0

    def t_of(self, k):
        return self.t_ret + (np.asarray(k, float) + 1.0) * self.dt              # r1_tdcs.carrier_diag

    def feed(self, raw, C):
        """New retained columns of the raw rate and of the incoming signal C = G W y (row order of the kernel, couple()), in order. Returns the
        stage-B outputs that became complete."""
        D1, D2, LA, LB, N = qn.D1, qn.D2, self.LA, self.LB, self.N
        R = np.ascontiguousarray(np.concatenate([self.R, raw], 1)); Cc = np.ascontiguousarray(np.concatenate([self.Cb, C], 1)); n = R.shape[1]; K = (n - LA) // D1 + 1 if n >= LA else 0
        if K > 0:
            used = D1 * (K - 1) + LA; j0 = D1 * self.kA; Rm = R[:, :used] - self.mr[:, None]; Cm = Cc[:, :used] - self.mc[:, None]
            tt = self.t_of(np.arange(j0, j0 + used)); ph = 2.0 * np.exp(-2j * np.pi * ((qn.F0_HZ * tt) % 1.0)); new = np.empty((4, N, K), complex); nu = np.empty((2, K), complex)
            qn._fir_dec(Rm * ph[None, :], self.hA, D1, LA - 1, K, new[0], 0); qn._fir_dec(Cm * ph[None, :], self.hA, D1, LA - 1, K, new[1], 0)
            qn._fir_dec(Rm.astype(complex), self.hA, D1, LA - 1, K, new[2], 0); qn._fir_dec(Cm.astype(complex), self.hA, D1, LA - 1, K, new[3], 0)
            qn._fir_dec(np.ascontiguousarray(np.vstack([ph, np.ones(used, complex)])), self.hA, D1, LA - 1, K, nu, 0)
            self.A = np.concatenate([self.A, new], 2); self.U = np.concatenate([self.U, nu], 1); self.kA += K; R = R[:, D1 * K:]; Cc = Cc[:, D1 * K:]
        self.R = np.ascontiguousarray(R); self.Cb = np.ascontiguousarray(Cc); m = self.A.shape[2]; KB = (m - LB) // D2 + 1 if m >= LB else 0
        out = np.empty((4, N, KB), complex); ou = np.empty((2, KB), complex); k_first = self.kB
        if KB > 0:
            for s in range(4):
                qn._fir_dec(np.ascontiguousarray(self.A[s]), self.hB, D2, LB - 1, KB, out[s], 0)
            qn._fir_dec(np.ascontiguousarray(self.U), self.hB, D2, LB - 1, KB, ou, 0)
            self.kB += KB; self.A = np.ascontiguousarray(self.A[:, :, D2 * KB:]); self.U = np.ascontiguousarray(self.U[:, D2 * KB:])
        return dict(k_first=k_first, a=out[0], c=out[1], s=out[2], sC=out[3], e=ou[0], h=ou[1])

    def get_state(self):
        return dict(dm_R=self.R, dm_C=self.Cb, dm_A=self.A, dm_U=self.U, dm_k=np.array([self.kA, self.kB], np.int64))

    def set_state(self, A):
        self.R = np.ascontiguousarray(A["dm_R"], float); self.Cb = np.ascontiguousarray(A["dm_C"], float); self.A = np.ascontiguousarray(A["dm_A"], complex); self.U = np.ascontiguousarray(A["dm_U"], complex)
        self.kA, self.kB = (int(x) for x in A["dm_k"])

    def times(self, KB):
        center = qn.D1 * (qn.D2 * np.arange(KB) + (self.LB - 1) // 2) + (self.LA - 1) // 2; return self.t_of(center)   # r1_q2natc.demod_stream


def demod_finalize(pieces, dm, mean_r, mean_c):
    """The export arrays of r1_q2natc.demod_stream from the streamed pieces: a = a0 - (mean_r - mref_r) e, s = Re[s0 - (mean_r - mref_r) h],
    and the same for the incoming signal; e and h are the responses of the two stages to the unit carrier and to the unit constant."""
    cat = lambda k: np.concatenate([p[k] for p in pieces], -1); e = cat("e"); h = cat("h"); dr = (np.asarray(mean_r, float) - dm.mr)[:, None]; dc = (np.asarray(mean_c, float) - dm.mc)[:, None]
    a = cat("a") - dr * e[None, :]; c = cat("c") - dc * e[None, :]; s = cat("s") - dr * h[None, :]; sC = cat("sC") - dc * h[None, :]
    return dict(a=a, c=c, s=s.real.copy(), sC=sC.real.copy(), t=dm.times(e.size), hA=np.asarray(dm.hA, float), hB=np.asarray(dm.hB, float), mean_r=np.asarray(mean_r, float), mean_C=np.asarray(mean_c, float),
                s_imag_max=float(max(np.abs(s.imag).max(), np.abs(sC.imag).max())) if e.size else 0.0, unit_carrier_max=float(np.abs(e).max()) if e.size else 0.0, unit_constant=[float(h.real.min()), float(h.real.max())] if e.size else None)


def chain_link(prev, arrays):
    """digest(k + 1) = SHA-256(digest(k) | float64 bytes of the arrays); the first link has no predecessor."""
    h = hashlib.sha256(bytes.fromhex(prev) if prev else b"")
    for A in arrays:
        h.update(np.ascontiguousarray(A, float).tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------ committed streams as arrays ------------------------------------------
MAX_MAPS = 64                                                                   # stream files kept mapped at once; a full record has several hundred


class Store:
    """Read access to the committed streams of a record: columns are retained sample indices of the stream. Rows and blocks are copied
    out of memory maps, of which at most MAX_MAPS stay open (least recently used first out), so that the number of open files does
    not grow with the length of the record."""
    def __init__(self, segs, N):
        self.N = N; self.tab = {}; self.maps = {}
        for s in segs:
            for kind, d in (s["manifest"].get("streams") or {}).items():
                self.tab.setdefault(kind, []).append((d["col0"], d["col0"] + d["ncol"], os.path.join(s["dir"], d["file"]), np.dtype(d["dtype"])))

    def n(self, kind):
        return self.tab[kind][-1][1] if kind in self.tab else 0

    def _map(self, path):
        m = self.maps.pop(path, None)
        if m is None:
            if not os.path.exists(path):
                raise Refused(f"stream file needed by the analysis is absent: {path}")
            while len(self.maps) >= MAX_MAPS:                                   # callers copy what they read, so no view of a closed map remains
                self.maps.pop(next(iter(self.maps)))._mmap.close()
            m = np.load(path, mmap_mode="r")
        self.maps[path] = m; return m

    def forget(self, path):
        m = self.maps.pop(path, None)
        if m is not None:
            m._mmap.close()

    def _parts(self, kind, i0, i1):
        if not (0 <= i0 <= i1 <= self.n(kind)):
            raise IndexError(f"columns [{i0}, {i1}) outside stream {kind} of {self.n(kind)}")
        return [(a, b, p) for a, b, p, _ in self.tab.get(kind, []) if b > i0 and a < i1]

    def row(self, kind, i, i0, i1):
        out = np.empty(i1 - i0, self.tab[kind][0][3])
        for a, b, p in self._parts(kind, i0, i1):
            lo, hi = max(a, i0), min(b, i1); out[lo - i0:hi - i0] = self._map(p)[i, lo - a:hi - a]
        return out

    def block(self, kind, i0, i1):
        out = np.empty((self.N, i1 - i0), self.tab[kind][0][3])
        for a, b, p in self._parts(kind, i0, i1):
            lo, hi = max(a, i0), min(b, i1); out[:, lo - i0:hi - i0] = self._map(p)[:, lo - a:hi - a]
        return out

    def bounds(self, kind):
        return [(a, b) for a, b, _, _ in self.tab.get(kind, [])]


class View:
    """Columns [c0, c0 + n) of a committed stream with the indexing that the accepted diagnostics use on a scratch map: [i], [i, slice],
    [i, mask] and [:, slice]. Rows are assembled on access, one at a time."""
    def __init__(self, store, kind, c0, n):
        self.store = store; self.kind = kind; self.c0 = int(c0); self.shape = (store.N, int(n)); self.dtype = store.tab[kind][0][3]; self.ndim = 2

    def __len__(self):
        return self.shape[0]

    def __getitem__(self, key):
        n = self.shape[1]
        if isinstance(key, (int, np.integer)):
            return self.store.row(self.kind, int(key), self.c0, self.c0 + n)
        i, j = key
        if isinstance(i, (int, np.integer)):
            if isinstance(j, slice):
                a, b, st = j.indices(n)
                if st != 1:
                    raise IndexError("only unit-step column slices")
                return self.store.row(self.kind, int(i), self.c0 + a, self.c0 + max(a, b))
            return self.store.row(self.kind, int(i), self.c0, self.c0 + n)[j]
        if isinstance(i, slice) and i == slice(None) and isinstance(j, slice):
            a, b, st = j.indices(n)
            if st != 1:
                raise IndexError("only unit-step column slices")
            return self.store.block(self.kind, self.c0 + a, self.c0 + max(a, b))
        raise IndexError(f"unsupported index {key!r}")


class _Sc:
    """Stand-in for the scratch object of the accepted diagnostics: maps only."""
    def __init__(self, **maps):
        self.maps = maps


# ------------------------------------------------------------------ window diagnostics ---------------------------------------------------
def crossing_window(y, k0, dt, zp, zs, min_periods=100, xcheck_hz=s3.STEP_FREQ_HZ):
    """r1_stage3.crossing_record (with r1_observe.carrier_frequency) for one window given its samples: y the raw rate at retained columns
    [k0, k0 + y.size), which are the columns of the accepted mask (mask_problems), zp the modal projection at 1-ms columns
    [zs, zs + zp.size), which must reach one sample beyond the window on either side where the record has one. The statements are those
    of the two accepted functions; only the time axes are built from the absolute sample index instead of from the record start."""
    y = np.asarray(y, float); tt = (np.arange(k0, k0 + y.size) + 1) * dt; dt_z = rc.STORE_Z; zp = np.asarray(zp); tz = (np.arange(zs, zs + zp.size) + 1) * dt_z
    if y.size < 3 or not np.all(np.isfinite(y)):
        out = dict(status="unassessed", reason="empty or nonfinite window")
    else:
        c = y - y.mean(); up = np.nonzero((c[:-1] < 0) & (c[1:] >= 0))[0]
        if up.size < min_periods + 1:
            out = dict(status="unassessed", reason=f"{up.size} crossings < {min_periods + 1}", n_crossings=int(up.size))
        else:
            tc = tt[up] - c[up] * (tt[up + 1] - tt[up]) / (c[up + 1] - c[up])
            if not np.all(np.isfinite(tc)) or np.any(np.diff(tc) <= 0):
                out = dict(status="unassessed", reason="ambiguous crossing sequence", n_crossings=int(up.size))
            else:
                idx = np.arange(tc.size, dtype=float); A = np.vstack([np.ones_like(idx), idx]).T; coef, *_ = np.linalg.lstsq(A, tc, rcond=None); period = float(coef[1]); resid = tc - A @ coef
                out = dict(status="ok", n_crossings=int(tc.size), period_s=period, f_cross_hz=1.0 / period, fit_resid_rms_s=float(np.sqrt(np.mean(resid ** 2))), fit_resid_max_s=float(np.max(np.abs(resid))),
                           first_s=float(tc[0]), last_s=float(tc[-1]))
                sz = (tz >= tc[0] - dt_z) & (tz <= tc[-1] + dt_z); zz = zp[sz]; (a0, a1), ok = ro.phase_valid_run(zz)
                if zz.size < 2 or not ok.all():
                    out.update(status="unassessed", reason="modal phase not valid throughout the crossing interval")
                else:
                    ph = np.unwrap(np.angle(zz)); p0, p1 = np.interp([tc[0], tc[-1]], tz[sz], ph); f_ph = abs(p1 - p0) / (2 * np.pi * (tc[-1] - tc[0]))
                    if not np.isfinite(f_ph):
                        out.update(status="unassessed", reason="nonfinite phase cross-check")
                    else:
                        out["f_phase_hz"] = float(f_ph)
                        if abs(f_ph - out["f_cross_hz"]) > xcheck_hz:
                            out.update(status="unassessed", reason="crossing and phase frequencies disagree")
    reason = out.get("reason") or "ok"; CR = s3.CARRIER_REASONS
    code = next((v for k, v in CR.items() if k != "ok" and reason.startswith(k.split(" ")[0]) and k in reason), CR["other"]) if out["status"] != "ok" else 0
    if out["status"] != "ok" and "crossings <" in reason:
        code = CR["too few crossings"]
    rec = dict(status=out["status"], reason=reason, reason_code=code, n_crossings=out.get("n_crossings"), f_cross_hz=out.get("f_cross_hz"), f_phase_hz=out.get("f_phase_hz"), period_s=out.get("period_s"),
               fit_resid_rms_s=out.get("fit_resid_rms_s"), fit_resid_max_s=out.get("fit_resid_max_s"), first_s=out.get("first_s"), last_s=out.get("last_s"),
               mean=float(y.mean()) if y.size else None, rms=float(np.sqrt(np.mean((y - y.mean()) ** 2))) if y.size else None, rmin=float(y.min()) if y.size else None, rmax=float(y.max()) if y.size else None,
               crossing_times=np.zeros(0), phase_endpoints=None)
    if y.size >= 3 and np.all(np.isfinite(y)):
        c = y - y.mean(); up = np.nonzero((c[:-1] < 0) & (c[1:] >= 0))[0]
        if up.size:
            tc = tt[up] - c[up] * (tt[up + 1] - tt[up]) / (c[up + 1] - c[up]); rec["crossing_times"] = tc
            if out.get("first_s") is not None:
                sz = (tz >= tc[0] - rc.STORE_Z) & (tz <= tc[-1] + rc.STORE_Z); zz = zp[sz]; (a0, a1), ok = ro.phase_valid_run(zz)
                if zz.size >= 2 and ok.all():
                    ph = np.unwrap(np.angle(zz)); p0, p1 = np.interp([tc[0], tc[-1]], tz[sz], ph); rec["phase_endpoints"] = [float(p0), float(p1)]
    return rec


def window_case(c, a0, n, dt):
    """The case that the accepted window functions receive with a view of the raw columns [a0, a0 + n): one relative window that covers
    the view, and the retained origin moved to the view, so that local column k lies at absolute time t_retain0' + (k + 1) dt."""
    return dict(c, windows=[[0.0, (n + 1) * dt]], onset=dict(c["onset"], t_retain0=c["onset"]["t_retain0"] + a0 * dt))


def window_stage(R, store, w):
    """Diagnostics of scoring window w from committed files: the accepted functions on a view of the window, and the crossing estimator
    per parcel. Returns the arrays of the stage."""
    c = R.c; L = R.L; N = R.N; dt = L["dt"]; a0, a1 = L["raw"][w]; b0, b1 = L["r"][w]; z0, z1 = L["zp"][w]; n = a1 - a0; T_ = td.TARGET
    raw = View(store, "raw", a0, n); yv = View(store, "y", a0, n); sc = _Sc(raw=raw, y=yv, r=View(store, "r", b0, b1 - b0), c=View(store, "c", b0, b1 - b0), zp=View(store, "zp", z0, z1 - z0))
    cw = window_case(c, a0, n, dt)
    out = dict(tgt_spec=td.target_spectra(sc, cw)[0])
    rdg = td.ridge_stats(sc, cw, [c["carrier"]["diag_windows_abs"][w]], td.RIDGE_SEG_S[0])
    out.update(ridge_f=rdg["f_peak"][0], ridge_p=rdg["p_peak"][0], ridge_fwhm=rdg["fwhm"][0], ridge_band=rdg["p_band"][0])
    sig = dict(rate=lambda i0, i1: np.asarray(raw[:, i0:i1], float), y=lambda i0, i1: np.asarray(yv[:, i0:i1], np.float64), C=lambda i0, i1: couple(yv[:, i0:i1], R.csr, R.G))
    fsp = qn.beat_spectra(sc, cw, R.G, R.W, sig); out.update(fast_bandpow=fsp["bandpow"][0], fast_fullpow=fsp["fullpow"][0], fast_segvar=fsp["segvar"][0], fast_nseg=np.array([float(fsp["nseg"][0])]))
    sp = q2.slow_spectra(R.S, cw, sc, R.p, R.G, R.m); out.update(bandpow=sp["bandpow"][0], xpow=sp["xpow"][0], env_bandpow=sp["env_bandpow"][0], env_coef=sp["env_coef"][0], env_power=sp["env_power"][0], env_mean=sp["env_mean"][0])
    zs = max(z0 - 1, 0); ze = min(z1 + 1, store.n("zp")); cr = dict(rate_window=np.zeros((N, 4)), f_cross=np.full(N, np.nan), f_phase=np.full(N, np.nan), n_cross=np.zeros(N, np.int64), resid=np.full((N, 2), np.nan),
                                                              endpoints=np.full((N, 2), np.nan), phase_ends=np.full((N, 2), np.nan), carrier_status=np.full(N, s3.STATUS["unassessed"], np.int64), carrier_reason=np.zeros(N, np.int64))
    reasons = [None] * N; tct = np.zeros(0)
    for i in range(N):
        rec = crossing_window(store.row("raw", i, a0, a1), a0, dt, store.row("zp", i, zs, ze), zs)
        cr["carrier_status"][i] = s3.STATUS["pass"] if rec["status"] == "ok" else s3.STATUS["unassessed"]; cr["carrier_reason"][i] = rec["reason_code"]; reasons[i] = rec["reason"]
        cr["rate_window"][i] = (rec["mean"], rec["rms"], rec["rmin"], rec["rmax"]) if rec["mean"] is not None else (np.nan,) * 4
        if rec["status"] == "ok":
            cr["f_cross"][i] = rec["f_cross_hz"]; cr["f_phase"][i] = rec["f_phase_hz"] if rec["f_phase_hz"] is not None else np.nan
            cr["resid"][i] = (rec["fit_resid_rms_s"], rec["fit_resid_max_s"]); cr["endpoints"][i] = (rec["first_s"], rec["last_s"])
        cr["n_cross"][i] = rec["n_crossings"] or 0
        if rec["phase_endpoints"] is not None:
            cr["phase_ends"][i] = rec["phase_endpoints"]
        if i == T_:
            tct = np.asarray(rec["crossing_times"], float)
    out.update(cr); out["tgt_crossing_times"] = tct; out["carrier_reason_text"] = reasons
    if R.opt["modal_plv"]:
        ps = ro.phase_stats(store.block("zp", z0, z1)); M = s3.MISSING
        out.update(plv=np.array([[M if v is None else v for v in row] for row in ps["plv"]]), kuramoto=np.array([M if ps["kuramoto_mean"] is None else ps["kuramoto_mean"], M if ps["kuramoto_valid_subset_mean"] is None else ps["kuramoto_valid_subset_mean"]]),
                   phase_valid=np.array(ps["phase_valid"], bool), phase_runs=np.array(ps["runs"], np.int64))
    return out


def band_power_plain(y, dt, lo, hi):
    """One-sided Hann periodogram band power in variance units, mean removed, half weight at DC and Nyquist; written apart from the diagnostic functions."""
    y = np.asarray(y, float); n = y.size; w = np.hanning(n); z = np.fft.rfft((y - y.mean()) * w); f = np.fft.rfftfreq(n, dt); g = np.ones(f.size); g[0] = 0.5
    if n % 2 == 0:
        g[-1] = 0.5
    k = (f >= lo) & (f < hi); return float(2.0 / (np.sum(w ** 2) * n) * np.sum(g[k] * np.abs(z[k]) ** 2))


def verify_window(R, store, w, out, path, idx):
    """Verification of the diagnostics of window w that does not call the diagnostic functions: the written file read back array by array;
    mean, RMS, minimum and maximum of the raw rate of every parcel from blocks of the committed traces; the 25-60 Hz band power of the
    target from a plain periodogram and from scipy.signal.welch. Relative tolerance VERIFY_RTOL; extrema must be equal."""
    L = R.L; N = R.N; a0, a1 = L["raw"][w]; n = a1 - a0; dt = L["dt"]; T_ = td.TARGET; pr = []; back = unpack(path, idx)
    bad = sorted(k for k in out if not (back[k].dtype == np.asarray(out[k]).dtype and back[k].shape == np.asarray(out[k]).shape and np.array_equal(back[k], out[k], equal_nan=(np.asarray(out[k]).dtype.kind in "fc"))))
    if bad or set(back) != set(out):
        pr.append(f"read-back differs in {bad or sorted(set(back) ^ set(out))}")
    s = np.zeros(N); q = np.zeros(N); mn = np.full(N, np.inf); mx = np.full(N, -np.inf)
    for i0 in range(a0, a1, 400_000):
        B = store.block("raw", i0, min(a1, i0 + 400_000)); s += B.sum(1); q += (B * B).sum(1); mn = np.minimum(mn, B.min(1)); mx = np.maximum(mx, B.max(1))
    mean = s / n; rms = np.sqrt(np.maximum(q / n - mean ** 2, 0.0)); rw = np.asarray(out["rate_window"], float)
    dev = dict(rate_mean=float(np.max(np.abs(mean / rw[:, 0] - 1.0))), rate_rms=float(np.max(np.abs(rms - rw[:, 1]) / np.maximum(rw[:, 1], 1e-300))), rate_extrema_equal=bool(np.array_equal(mn, rw[:, 2]) and np.array_equal(mx, rw[:, 3])))
    yt = store.row("raw", T_, a0, a1); nper = rc.steps(fq.WELCH_S, dt); bp = band_power_plain(yt, dt, 25.0, 60.0); ib = [i for i, b_ in enumerate(td.TSPEC_BANDS) if tuple(b_) == (25.0, 60.0)][0]
    dev["target_periodogram_25_60"] = float(abs(bp / out["tgt_spec"][0, ib] - 1.0))
    if n >= nper:
        f, Pxx = welch(yt, fs=1.0 / dt, window="hann", nperseg=nper, noverlap=nper // 2, detrend="constant", scaling="density"); wb = float(np.sum(Pxx[(f >= 25.0) & (f < 60.0)]) * (f[1] - f[0]))
        jb = [i for i, b_ in enumerate(qn.BEAT_BANDS) if tuple(b_) == (25.0, 60.0)][0]; dev["target_welch_25_60"] = float(abs(wb / out["fast_bandpow"][0, jb, T_] - 1.0))
    if not dev["rate_extrema_equal"] or any(v > VERIFY_RTOL for k, v in dev.items() if k != "rate_extrema_equal"):
        pr.append(f"recomputed statistics differ from the diagnostics: {dev}")
    return dict(pass_=not pr, problems=pr, deviations=dev, rtol=VERIFY_RTOL, raw_columns=[int(a0), int(a1)],
                scope="read-back of the written file; rate statistics of every parcel and two band powers of the target recomputed from the committed traces without the diagnostic functions")


# ------------------------------------------------------------------ one record ---------------------------------------------------------
class Run:
    """One record, from its case and the committed set found on disk. open() verifies and loads; advance() integrates, commits and runs
    the due diagnostics of one checkpoint interval; finalize() observes, archives and retires. A new Run on the same folders is a
    restart: it reads nothing but committed files."""
    def __init__(self, case_path, out_dir=None, scratch_root=None):
        self.case_path = case_path; self.c = json.load(open(case_path)); self.cid = self.c["id"]; self.out_dir = out_dir or ROOT_DIR; self.scratch_root = scratch_root or SCRATCH
        self.P = paths(self.scratch_root, self.cid); self.tim = {}; self.opened = False

    # ---- setup
    def prepare(self):
        """Case, layout, model, pins and genesis of this run. Reads the case and the sources; touches no file of the record."""
        c = self.c; configure(self.out_dir); self.threads = rs.enforce_threads(); P = self.P
        L, pr = layout(c)
        if pr:
            raise RuntimeError("case refused: " + "; ".join(pr))
        self.L = L; self.opt = dict(c["continuation"]["options"]); S = s3.setup(); N = S["net"]["N"]; self.N = N; self.W = np.asarray(S["net"]["W"], float)
        if s3.sha_arr(S["net"]["W"]) != c["W_sha"]:
            raise RuntimeError("worker network matrix differs from the case")
        pr = case_problems(c) + mask_problems(c, L)
        if pr:
            raise RuntimeError("case refused: " + "; ".join(pr))
        Bs = td.branch_setup(S, c); self.S = Bs["S"]; self.tonic = {}; self.p = tonic_vector(Bs["p"], c, self.tonic); self.x0 = np.asarray(Bs["x0"], float); self.m = Bs["m"]; self.modal = Bs["modal"]; self.G = Bs["G"]
        if Bs["noisy"]:
            raise RuntimeError("the noise-driven branch is not prepared for long records")
        self.sig = 0.0; self.cfg = td.intervention(c, self.m, N); self.csr = self.S["net"]["csr"]; self.mv = np.broadcast_to(np.asarray(self.m, float), (N,)).copy()
        if self.cfg["hp"]:
            raise RuntimeError("the target-output filter arm is not prepared for long records")
        self.mu_ref, self.ref_info = reference_means(c); self.wins = [tuple(w) for w in c["windows"]] + [tuple(c["norm"])]; self.t_ret = c["onset"]["t_retain0"]; self.pins = pins()
        init = initial_check(self.x0)
        if not (init["finite"] and init["rates_strictly_inside"] and init["x0_sha"] == c["x0_sha"]):
            raise RuntimeError(f"initial vector refused: {init}")
        refs = dict(x0_sha=c["x0_sha"], chart_sha=c.get("chart_sha"), p_sha=c.get("p_sha"), W_sha=c["W_sha"], tonic=self.tonic, reference=c["native_reference"], frozen=frozen_hashes())
        G_ = dict(format=FORMAT, id=self.cid, case=c, case_sha256=sha_obj(c), pins=self.pins, pins_sha256=sha_obj(self.pins), references=refs, references_sha256=sha_obj(refs), plan=[list(x) for x in L["plan"]],
                  initial=init, field_target_mv=float(self.cfg["U"][td.TARGET]), p_target=float(self.p[td.TARGET]))
        G_["genesis_sha256"] = sha_obj(G_); self.G_ = G_
        if frozen_hashes() != FROZEN:
            raise RuntimeError("a frozen source differs from its reviewed hash")
        return self

    def open(self):
        self.prepare(); P = self.P; L = self.L; G_ = self.G_; N = self.N
        base = os.path.join(self.out_dir, "records", self.cid); self.journal = json.load(open(P["publish"])) if os.path.exists(P["publish"]) else None
        if (os.path.exists(base + ".npz") or os.path.exists(base + ".json")) and self.journal is None:
            raise FileExistsError(f"refusing to overwrite the archive of {self.cid}")
        if not os.path.isdir(P["dir"]):
            for k in ("chain", "work", "quarantine", "derived"):
                os.makedirs(P[k], exist_ok=True)
            write_canon(P["genesis"], G_)
        elif not os.path.exists(P["genesis"]):
            refuse(P, ["record folder exists without a genesis file"], "open")
        else:
            st = json.loads(open(P["genesis"], "rb").read())
            if canon(st) != canon(G_):
                refuse(P, ["genesis of the record on disk differs from this run in " + str(sorted(k for k in set(st) | set(G_) if canon(st.get(k)) != canon(G_.get(k))))], "open")
        self.events = rs.Ledger(P["events"]); self._quarantine_work()
        for d in sorted(glob.glob(os.path.join(P["derived"], "*.rejected"))):
            refuse(P, [f"window diagnostics rejected by their verification remain: {os.path.basename(d)}"], "open")
        t0 = time.time(); pr = geometry_scan(P, L)                              # inputs and releases of the diagnostics against the layout, before any absence is accepted
        if pr:
            refuse(P, pr, "verify_derived")
        self.segs, pr = verify_chain(P, G_, L, deep=True)
        if pr:
            refuse(P, pr, "verify_chain")
        _, pr, self.expect = verify_derived(P, G_, L, self.segs)
        if pr:
            refuse(P, pr, "verify_derived")
        self.dm = Demod(N, L["dt"], self.t_ret, self.csr, self.G); self.gen = None
        if self.segs:
            self.st = self._load_state(self.segs[-1])
        else:
            self.st = self._initial_state()
        self.store = Store(self.segs, N); self.restarts = sum(1 for r in self.events.rows if r.get("kind") == "start")
        self.events.add(kind="start", head_step=int(self.st["step"]), segments=len(self.segs), verify_s=time.time() - t0, pid=os.getpid(), pins_sha256=G_["pins_sha256"], at=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
        self.opened = True; return self

    def _quarantine_work(self):
        """Directories left in work/ by an interrupted write are moved aside, never read as checkpoints."""
        for d in sorted(os.listdir(self.P["work"])) if os.path.isdir(self.P["work"]) else []:
            k = len(os.listdir(self.P["quarantine"])); dst = os.path.join(self.P["quarantine"], f"{k:03d}_{d}"); os.rename(os.path.join(self.P["work"], d), dst)
            mp = os.path.join(dst, "segment.json"); man = None
            try:
                man = json.load(open(mp)) if os.path.exists(mp) else None
            except Exception:
                man = None
            self.events.add(kind="quarantine", entry=os.path.basename(dst), had_manifest=man is not None, files=sorted(os.listdir(dst)) if os.path.isdir(dst) else None,
                            stream_hashes={k_: v["sha256"] for k_, v in (man or {}).get("files", {}).items()} if man else None)

    def _initial_state(self):
        N = self.N; wn = len(self.wins); X = self.x0.copy(); Q = td.q_init_t(X, self.m, self.cfg)
        st = dict(X=X, Q=Q, fst=None, fc=None, fx=None, step=0, f_init=None, acc=None, c_last=np.zeros(N), u_last=0.0, neg_A=np.zeros(N, np.int64), neg_B=np.zeros(N, np.int64), nnegdeliv=np.zeros((wn, N), np.int64),
                  dmin_on=np.full(N, np.inf), dmin_ret=np.full(N, np.inf), smin_on=np.full(N, np.inf), smin_ret=np.full(N, np.inf), sneg_on=np.zeros(N, np.int64), sneg_ret=np.zeros(N, np.int64),
                  diag={k: [] for k in DIAG}, c_idx=[], c_val=[], off={k: 0 for k in ("r", "zp", "raw", "c", "y", "x")}, n_demod=0,
                  w_byp=np.zeros(2, np.int64), w_tmin=np.inf, w_ymin=np.full(N, np.inf), w_ywin=np.full((wn - 1, N), np.inf), w_cw=np.zeros(3), seg_raw_sum=[], seg_c_sum=[],
                  chain=dict(links=1, sha256=chain_link(None, (X, Q))), shadow=None)
        return st

    # ---- state file
    def _state_arrays(self, st):
        A = dict(X=st["X"], Q=st["Q"], fst=st["fst"], fc=st["fc"], fx=st["fx"], step=np.array(st["step"], np.int64), f_init=st["f_init"], c_last=st["c_last"], u_last=np.array(st["u_last"], float),
                 neg_A=st["neg_A"], neg_B=st["neg_B"], nnegdeliv=st["nnegdeliv"], dmin_on=st["dmin_on"], dmin_ret=st["dmin_ret"], smin_on=st["smin_on"], smin_ret=st["smin_ret"], sneg_on=st["sneg_on"], sneg_ret=st["sneg_ret"],
                 c_idx=np.array(st["c_idx"], np.int64), c_val=np.array(st["c_val"], float).reshape(len(st["c_val"]), self.N), w_byp=st["w_byp"], w_tmin=np.array(st["w_tmin"], float), w_ymin=st["w_ymin"], w_ywin=st["w_ywin"], w_cw=st["w_cw"],
                 seg_raw_sum=np.array(st["seg_raw_sum"], float).reshape(len(st["seg_raw_sum"]), self.N), seg_c_sum=np.array(st["seg_c_sum"], float).reshape(len(st["seg_c_sum"]), self.N),
                 off=np.array([st["off"][k] for k in ("r", "zp", "raw", "c", "y", "x")], np.int64), n_demod=np.array(st["n_demod"], np.int64))
        A.update({"diag_" + k: np.array(st["diag"][k], float) for k in DIAG})
        if st["acc"] is not None:
            A.update({"acc_" + k: v for k, v in st["acc"].items()})
        A.update(self.dm.get_state()); return A

    def _load_state(self, seg):
        man = seg["manifest"]; A = unpack(os.path.join(seg["dir"], "state.bin"), man["state_index"]); N = self.N; wn = len(self.wins); pr = []
        want = dict(X=(N, 10), Q=(1, 0), fst=(N, 2), fc=(N, 2), fx=(N, 2), f_init=(N,), nnegdeliv=(wn, N), w_ywin=(wn - 1, N))
        pr += [f"state array {k} has shape {A[k].shape if k in A else None}, expected {v}" for k, v in want.items() if k not in A or A[k].shape != v]
        if not pr and (int(A["step"]) != seg["k1"] or not all(np.all(np.isfinite(A[k])) for k in ("X", "Q", "fst", "fc", "fx", "f_init"))):
            pr.append("state step differs from the interval end, or a dynamical state is not finite")
        if not pr and chain_link(None, (A["X"], A["Q"], A["fst"], A["fc"], A["fx"])) != man["state_sha256"]:
            pr.append("dynamical state differs from the state hash of the manifest")
        if pr:
            refuse(self.P, [f"{seg['name']}: {x}" for x in pr], "load_state")
        acc = {k[4:]: A[k] for k in A if k.startswith("acc_")} or None; o = [int(x) for x in A["off"]]
        st = dict(X=A["X"], Q=A["Q"], fst=A["fst"], fc=A["fc"], fx=A["fx"], step=int(A["step"]), f_init=A["f_init"], acc=acc, c_last=A["c_last"], u_last=float(A["u_last"]), neg_A=A["neg_A"], neg_B=A["neg_B"], nnegdeliv=A["nnegdeliv"],
                  dmin_on=A["dmin_on"], dmin_ret=A["dmin_ret"], smin_on=A["smin_on"], smin_ret=A["smin_ret"], sneg_on=A["sneg_on"], sneg_ret=A["sneg_ret"], diag={k: A["diag_" + k].tolist() for k in DIAG},
                  c_idx=[int(x) for x in A["c_idx"]], c_val=[v.copy() for v in A["c_val"]], off=dict(zip(("r", "zp", "raw", "c", "y", "x"), o)), n_demod=int(A["n_demod"]), w_byp=A["w_byp"], w_tmin=float(A["w_tmin"]),
                  w_ymin=A["w_ymin"], w_ywin=A["w_ywin"], w_cw=A["w_cw"], seg_raw_sum=[v.copy() for v in A["seg_raw_sum"]], seg_c_sum=[v.copy() for v in A["seg_c_sum"]], chain=dict(man["chain"]), shadow=man.get("shadow"))
        self.dm.set_state(A); return st

    # ---- integration of one checkpoint interval
    def integrate(self):
        """The next planned interval in accepted segments. The statements between the markers repeat r1_tdcs.run_record_tdcs."""
        st = self.st; L = self.L; c = self.c; on = c["onset"]; dt = L["dt"]; N = self.N; wins = self.wins; t_ret = self.t_ret; k0 = st["step"]; k1 = k0 + L["n_ck"]; retained_iv = k0 >= L["n_A"]; n = k1 - k0
        buf = dict(r=np.empty((N, n // L["er"])), c=np.empty((N, n // L["er"])), raw=np.empty((N, n)), y=np.empty((N, n)), zp=np.empty((N, n // L["ez"]), complex)) if retained_iv else {}
        tgt = np.empty((2, n)) if (retained_iv and self.opt["target_raw"]) else None; pos = {k: 0 for k in buf}; pieces = []; t0 = time.time()
        while st["step"] < k1:
            # --- accepted loop: segment length, absolute time, local windows, sink
            step = st["step"]; n_this = min(L["n_seg"], (L["n_A"] if step < L["n_A"] else L["n_total"]) - step); tabs = step * dt; seg_len = n_this * dt; retained = step >= L["n_A"]; blk = dict(r=[], zp=[])
            if retained:
                t0_rel = tabs - t_ret
                local_w = [(max(lo - t0_rel, 0.0), max(hi - t0_rel, 0.0)) for lo, hi in wins]; local_w = [(lo, hi) for lo, hi in local_w if hi > lo]
                def sink(kind, start, block, blk=blk):
                    if kind == "x":
                        return
                    buf[kind][:, pos[kind] + start:pos[kind] + start + block.shape[1]] = block
                    if kind == "zp":
                        blk["zp"].append(float(np.abs(block).mean()))
                    elif kind == "r":
                        blk["r"].append(float(block.mean()))
            else:
                local_w = []
                def sink(kind, start, block, blk=blk):
                    if kind == "zp":
                        blk["zp"].append(float(np.abs(block).mean()))
                    elif kind == "r":
                        blk["r"].append(float(block.mean()))
            o = td.run_tdcs(st["X"], st["Q"], self.p, self.G, self.m, dt, seg_len, self.csr, self.cfg, self.modal, tabs, on["shadow_end"], on["ramp_end"], sig=self.sig, gen=self.gen, fx_state=st["fx"], fst=st["fst"], fc=st["fc"],
                            windows=local_w if local_w else (), chunk=rc.steps(min(seg_len, 1.0), dt), sink=sink)
            if st["f_init"] is None:
                st["f_init"] = o["filter_init"]
            st["X"], st["Q"], st["fst"], st["fc"], st["fx"] = o["final"], o["Q_final"], o["filter_final"], o["fc_final"], o["fx_final"]; dg = st["diag"]
            dg["t_end"].append(tabs + seg_len); dg["env_mean"].append(float(np.mean(blk["zp"]))); dg["rate_mean"].append(float(np.mean(blk["r"])))
            dg["a_end"].append(float(td._ramp(tabs + seg_len, on["shadow_end"], on["ramp_end"]))); dg["neg"].append(int(o["acc"]["nnegtot"].sum())); dg["u_end"].append(o["u_last"]); dg["stage_neg"].append(int(o["acc"]["sneg"].sum()))
            ph = "ret" if retained else "on"; st["dmin_" + ph] = np.minimum(st["dmin_" + ph], o["acc"]["dmin"]); st["smin_" + ph] = np.minimum(st["smin_" + ph], o["acc"]["smin"]); st["sneg_" + ph] = st["sneg_" + ph] + o["acc"]["sneg"]
            if retained:
                st["neg_B"] = st["neg_B"] + o["acc"]["nnegtot"]; kk_ = 0
                for w_, (lo, hi) in enumerate(wins):
                    if max(hi - t0_rel, 0.0) > max(lo - t0_rel, 0.0):
                        st["nnegdeliv"][w_] += o["acc"]["nnegdeliv"][kk_]; kk_ += 1
                for kk in o["counts"]:
                    st["off"][kk] += o["counts"][kk]
                st["c_idx"].append(st["off"]["y"] - 1); st["c_val"].append(o["c_last"].copy()); st["acc"] = s3._merge_acc(st["acc"], o["acc"], wins, t0_rel)
            else:
                st["neg_A"] = st["neg_A"] + o["acc"]["nnegtot"]
            st["c_last"] = o["c_last"]; st["u_last"] = o["u_last"]; st["step"] = step + n_this
            # --- end of the accepted loop body; below: chain, in-step witnesses and demodulation of the segment
            if st["step"] <= L["n_sh"]:
                st["chain"] = dict(links=st["chain"]["links"] + 1, sha256=chain_link(st["chain"]["sha256"], (st["X"], st["Q"], st["fst"], st["fc"], st["fx"])))
                if st["step"] == L["n_sh"]:
                    st["shadow"] = dict(t=on["shadow_end"], step=int(st["step"]), chain_sha256=st["chain"]["sha256"], links=st["chain"]["links"], state_sha256=chain_link(None, (st["X"], st["Q"], st["fst"], st["fc"], st["fx"])),
                                        field_mv=float(o["u_last"]))
            if retained:
                a = pos["raw"]; raw = buf["raw"][:, a:a + n_this]; y = buf["y"][:, a:a + n_this]; t = td.TARGET; nt = np.arange(N) != t
                eq = (y == (raw - self.mv[:, None])); st["w_byp"] = st["w_byp"] + np.array([int((~eq[nt]).sum()), int((~eq[t]).sum())]); st["w_tmin"] = min(st["w_tmin"], float(y[t].min()) + float(self.mv[t]))
                st["w_ymin"] = np.minimum(st["w_ymin"], y.min(1)); col0 = step - L["n_A"]
                for w_ in range(len(wins) - 1):
                    lo_, hi_ = max(L["raw"][w_][0], col0), min(L["raw"][w_][1], col0 + n_this)
                    if hi_ > lo_:
                        st["w_ywin"][w_] = np.minimum(st["w_ywin"][w_], y[:, lo_ - col0:hi_ - col0].min(1))
                C = couple(y, self.csr, self.G); cb = self.G * (self.W @ np.ascontiguousarray(y))                 # the kernel's row order, and the BLAS product of the accepted diagnostics
                st["w_cw"] = np.array([st["w_cw"][0] + float(np.sum(C[:, -1] != o["c_last"])), max(st["w_cw"][1], float(np.abs(cb - C).max())), max(st["w_cw"][2], float(np.abs(C).max()))])
                st["seg_raw_sum"].append(raw.sum(1)); st["seg_c_sum"].append(C.sum(1)); pieces.append(self.dm.feed(raw, C))
                if tgt is not None:
                    tgt[0, a:a + n_this] = raw[t]; tgt[1, a:a + n_this] = C[t]
                for kk in pos:
                    pos[kk] += o["counts"][kk]
        self.tim["integration"] = self.tim.get("integration", 0.0) + time.time() - t0
        if tgt is not None:
            buf["tgt"] = tgt
        return dict(k0=k0, k1=k1, buf=buf, pieces=pieces)

    # ---- commit
    def write_partial(self, iv):
        """The interval as a directory under work/, every file flushed, the manifest last. Returns the directory."""
        st = self.st; L = self.L; nm = seg_name(iv["k0"], iv["k1"]); d = os.path.join(self.P["work"], nm + ".partial"); os.makedirs(d); files = {}; streams = {}; j = len(self.segs)
        col0 = {k: st["off"]["raw" if k == "tgt" else k] - iv["buf"][k].shape[1] for k in iv["buf"]}
        for kind, arr in iv["buf"].items():
            fp = os.path.join(d, kind + ".npy"); np.save(fp, arr); _sync(fp); streams[kind] = dict(file=kind + ".npy", col0=int(col0[kind]), ncol=int(arr.shape[1]), dtype=arr.dtype.str)
        dem = None
        if iv["pieces"]:
            cat = lambda k: np.concatenate([p[k] for p in iv["pieces"]], -1); D = {k: cat(k) for k in ("a", "c", "s", "sC", "e", "h")}; nd = D["e"].size
            dem = dict(index=pack(os.path.join(d, "demod.bin"), D), k_first=int(st["n_demod"]), n=int(nd)); st["n_demod"] += nd
        sidx = pack(os.path.join(d, "state.bin"), self._state_arrays(st))
        for fn in sorted(os.listdir(d)):
            fp = os.path.join(d, fn); files[fn] = dict(sha256=sha_file(fp), bytes=os.path.getsize(fp))
        exp = self.expect.get(nm) or {}; diff = sorted(f for f, h in exp.items() if (files.get(f) or {}).get("sha256") != h)
        if diff:                                                                # only after a repair: kept diagnostics name the files of this interval
            refuse(self.P, [f"{nm}: recomputed {diff} differ from the files that committed window diagnostics read"], "write_partial")
        prev = self.segs[-1] if self.segs else None; G_ = self.G_
        man = dict(format=FORMAT, id=self.cid, index=j, k0=int(iv["k0"]), k1=int(iv["k1"]), genesis_sha256=G_["genesis_sha256"], case_sha256=G_["case_sha256"], pins_sha256=G_["pins_sha256"], references_sha256=G_["references_sha256"],
                   predecessor=None if prev is None else dict(name=prev["name"], manifest_sha256=prev["manifest_sha256"]), files=files, state_index=sidx, streams=streams, demod=dem,
                   state_sha256=chain_link(None, (st["X"], st["Q"], st["fst"], st["fc"], st["fx"])), offsets_after={k: int(v) for k, v in st["off"].items()} | dict(demod=int(st["n_demod"])) | (dict(tgt=int(st["off"]["raw"])) if "tgt" in iv["buf"] else {}),
                   phases=dict(er=L["er"], ez=L["ez"], step_mod_er=int(st["step"] % L["er"]), step_mod_ez=int(st["step"] % L["ez"])), chain=st["chain"], shadow=st["shadow"],
                   generator=None, prefetched_normals=0, retained=bool(iv["buf"]))
        if man["phases"]["step_mod_er"] or man["phases"]["step_mod_ez"]:
            raise RuntimeError("a checkpoint must lie on both storage grids")
        write_canon(os.path.join(d, "segment.json"), man); _sync(d); return d

    def publish(self, d):
        """The commit: one rename of the finished directory into chain/."""
        nm = os.path.basename(d)[:-len(".partial")]; dst = os.path.join(self.P["chain"], nm)
        if os.path.exists(dst):
            refuse(self.P, [f"{nm} is already committed"], "publish")
        os.rename(d, dst); _sync(self.P["chain"]); raw = open(os.path.join(dst, "segment.json"), "rb").read(); man = json.loads(raw)
        self.segs.append(dict(name=nm, k0=man["k0"], k1=man["k1"], manifest=man, manifest_sha256=hashlib.sha256(raw).hexdigest(), dir=dst)); self.store = Store(self.segs, self.N); return self.segs[-1]

    # ---- diagnostics stages and retirement
    def due_windows(self):
        head = self.segs[-1]["k1"] if self.segs else 0
        return [w for w, (a, b) in enumerate(self.L["wins_abs"]) if b <= head and not os.path.exists(os.path.join(self.P["derived"], f"win_{w:02d}", "manifest.json"))]

    def stage(self, w):
        """Window diagnostics of window w as a committed directory derived/win_<w>. The diagnostics are written, read back and verified
        apart from the diagnostic functions (verify_window) before the manifest is written; the manifest lists the files read and the
        fast traces it releases: every interval that ends before the last interval of the window, which is kept because it holds the
        boundary sample of the next window. A failed verification raises: nothing is released."""
        t0 = time.time(); L = self.L; a, b = L["wins_abs"][w]; d = os.path.join(self.P["derived"], f"win_{w:02d}"); tmp = d + ".partial"
        if os.path.exists(tmp):                                                # left by an interrupted run: kept aside, never read
            k = len(os.listdir(self.P["quarantine"])); os.rename(tmp, os.path.join(self.P["quarantine"], f"{k:03d}_{os.path.basename(tmp)}")); self.events.add(kind="quarantine", entry=f"{k:03d}_{os.path.basename(tmp)}", had_manifest=False)
        out = window_stage(self, self.store, w); reasons = out.pop("carrier_reason_text"); os.makedirs(tmp); idx = pack(os.path.join(tmp, "win.bin"), out)
        ver = verify_window(self, self.store, w, out, os.path.join(tmp, "win.bin"), idx)
        if not ver["pass_"]:
            os.rename(tmp, d + ".rejected"); raise RuntimeError(f"window diagnostics {w} failed their independent verification (fast traces kept): {ver['problems']}")
        need = lambda s: s["k1"] > a - 1 and s["k0"] < b and s["manifest"]["retained"]            # the window's samples lie at steps [a - 1, b - 1)
        inputs = [dict(segment=s["name"], file=f, sha256=s["manifest"]["files"][f]["sha256"]) for s in self.segs if need(s) for f in sorted(s["manifest"]["files"]) if f.endswith(".npy")]
        rel = [dict(segment=s["name"], file=k + ".npy", sha256=s["manifest"]["files"][k + ".npy"]["sha256"]) for s in self.segs if s["manifest"]["retained"] and s["k1"] <= b - L["n_ck"] for k in FAST]
        man = dict(format=FORMAT, id=self.cid, window=w, steps=[a, b], index=idx, file=dict(sha256=sha_file(os.path.join(tmp, "win.bin")), bytes=os.path.getsize(os.path.join(tmp, "win.bin"))), inputs=inputs, releases=rel,
                   kept=seg_name(b - L["n_ck"], b), verified=ver, carrier_reason_text=reasons, genesis_sha256=self.G_["genesis_sha256"])
        geo = geometry_problems(man, L, w)                                      # the lists formed from the committed manifests against the lists of the layout
        if geo:
            os.rename(tmp, d + ".rejected"); raise RuntimeError(f"window diagnostics {w}: the files read or released differ from the layout (fast traces kept): {geo}")
        write_canon(os.path.join(tmp, "manifest.json"), man); _sync(tmp); os.rename(tmp, d); _sync(self.P["derived"]); self.tim["windows"] = self.tim.get("windows", 0.0) + time.time() - t0; return man

    def retire_fast(self):
        """Delete the fast traces that committed diagnostics stages release; each deletion is logged before it is made. A file is deleted only
        when a verified manifest with the lists of the layout releases it (release_manifests), every interval that those diagnostics
        read is committed with the hashes they read (after a repair the deletion waits for the recomputed intervals), and the file
        is a fast trace of a committed interval under the hash that the interval's own manifest names. Anything else raises before a
        file is touched."""
        by = {s["name"]: s["manifest"]["files"] for s in self.segs}; rel = {}
        for man in release_manifests(self.P, self.L):
            if all((by.get(r["segment"], {}).get(r["file"]) or {}).get("sha256") == r["sha256"] for r in man["inputs"]):
                rel.update({(r["segment"], r["file"]): r["sha256"] for r in man["releases"]})
        bad = sorted(f"{seg}/{fn}" for (seg, fn), h in rel.items() if fn not in [k + ".npy" for k in FAST] or (by.get(seg, {}).get(fn) or {}).get("sha256") != h)
        if bad:
            refuse(self.P, [f"release of {bad} is not that of a fast trace of a committed interval under its committed hash"], "retire_fast")
        log = json.load(open(self.P["retired"])) if os.path.exists(self.P["retired"]) else []; done = {(r["segment"], r["file"]) for r in log}; n = 0
        for (seg, fn), h in sorted(rel.items()):
            fp = os.path.join(self.P["chain"], seg, fn)
            if os.path.exists(fp):
                if (seg, fn) not in done:
                    log.append(dict(segment=seg, file=fn, sha256=h, bytes=os.path.getsize(fp))); write_canon(self.P["retired"], log); done.add((seg, fn))
                self.store.forget(fp); os.remove(fp); n += 1
        return n

    def advance(self):
        """One checkpoint interval: integrate, commit, then the due window diagnostics and retirement. False when the record is integrated."""
        for w in self.due_windows():                                            # stages left unfinished by an interrupted run
            self.stage(w)
        self.retire_fast()
        if self.st["step"] >= self.L["n_total"]:
            return False
        iv = self.integrate(); t0 = time.time(); self.publish(self.write_partial(iv)); self.tim["commit"] = self.tim.get("commit", 0.0) + time.time() - t0
        for w in self.due_windows():
            self.stage(w)
        self.retire_fast(); return self.st["step"] < self.L["n_total"]

    # ---- final stage
    def run_dict(self):
        """The result dictionary of r1_tdcs.run_record_tdcs from the state of the head."""
        st = self.st
        return dict(final=st["X"], Q_final=st["Q"], filter_init=np.asarray(st["f_init"], float), filter_final=np.asarray(st["fst"], float), fc_init=np.full(self.N, np.nan), fc_final=np.asarray(st["fc"], float), acc=st["acc"],
                    counts=dict(st["off"]), n_steps=self.L["n_total"], nnegdeliv=st["nnegdeliv"], nnegtot=st["neg_A"] + st["neg_B"], nneg_onset=st["neg_A"], nneg_retained=st["neg_B"], c_last=st["c_last"], diag=st["diag"],
                    c_samples_idx=np.array(st["c_idx"], np.int64), c_samples=np.array(st["c_val"]), dmin_onset=st["dmin_on"], dmin_retained=st["dmin_ret"], fx_final=np.asarray(st["fx"], float),
                    stage_min_onset=st["smin_on"], stage_min_retained=st["smin_ret"], stage_neg_onset=st["sneg_on"], stage_neg_retained=st["sneg_ret"])

    def demod_arrays(self):
        """The streamed demodulation of the whole record with the record means removed (demod_finalize)."""
        st = self.st; pieces = []
        for s in self.segs:
            dm = s["manifest"].get("demod")
            if dm:
                pieces.append(unpack(os.path.join(s["dir"], "demod.bin"), dm["index"]))
        n = self.L["n_ret"]; mean_r = np.array([math.fsum(col) for col in np.array(st["seg_raw_sum"]).T]) / n; mean_c = np.array([math.fsum(col) for col in np.array(st["seg_c_sum"]).T]) / n
        return demod_finalize(pieces, self.dm, mean_r, mean_c)


def observe_parcel(r, cc, p_i, mu, bounds):
    """Pass 2 for one parcel under the normalization mean mu: total, local and incoming component through the blocks of the segment files
    (bounds: their column ranges), each with its own carried state. Inputs are the accepted expressions of r1_observe.bold and
    r1_q2natc.component_bold_n. Returns the three waveforms and the final observer states."""
    obs = [Observer() for _ in COMPONENTS]; out = [np.empty(r.size) for _ in COMPONENTS]
    for a, b in bounds:
        rb = r[a:b]; cb = cc[a:b]
        out[0][a:b] = obs[0].block((rc.M_LOCAL * rb + p_i + cb) / mu - 1.0); out[1][a:b] = obs[1].block((rc.M_LOCAL * rb + p_i) / mu - 1.0); out[2][a:b] = obs[2].block(cb / mu)
    return out, [o.state() for o in obs]


def window_pair(y, L, w):
    """r1_observe.windowed_pair by the verified integer ranges: the 0.5-ms samples of window w and the samples of the global 1-ms decimation."""
    b0, b1 = L["r"][w]; z0, z1 = L["zp"][w]
    return np.ascontiguousarray(y[b0:b1]), np.ascontiguousarray(y[1::2][z0:z1])


def fc_from_cov(C):
    """FC of a covariance matrix: C_ij / sqrt(C_ii C_jj) where both variances are finite and positive; NaN elsewhere, with the validity mask."""
    d = np.diag(C); ok = np.isfinite(d) & (d > 0) & np.all(np.isfinite(C), axis=1); F = np.full(C.shape, np.nan); ix = np.flatnonzero(ok)
    F[np.ix_(ix, ix)] = C[np.ix_(ix, ix)] / np.sqrt(d[ix, None] * d[None, ix]); return F, ok


def analyze(R):
    """Final stage of a record: per parcel the two-pass observation under the record's own and under the reference normalization, the
    window statistics of the accepted chain, components and closure, then covariances and FC. Returns (arrays, facts)."""
    L = R.L; c = R.c; N = R.N; store = R.store; wn = len(L["wins_abs"]); n05 = L["n_ret"] // L["er"]; nm0, nm1 = L["r"][wn]; pp = np.asarray(R.p, float); bounds = store.bounds("r"); ident = R.opt["identity_check"]; ST = s3.STATUS
    if store.n("r") != n05 or store.n("c") != n05 or bounds != store.bounds("c"):
        raise Refused("committed 0.5-ms streams do not cover the retained record")
    t05 = ro.times(n05, rc.STORE_R); norm_mask = ro.mask(t05, *tuple(c["norm"])); del t05
    nb = max(s3.n_band_bins(L["r"][0][1] - L["r"][0][0], rc.STORE_R), s3.n_band_bins(L["zp"][0][1] - L["zp"][0][0], rc.STORE_Z))
    out = dict(coef=np.zeros((3, wn, 2, N, nb), complex), scale=np.zeros((3, wn, 2)), power=np.zeros((3, wn, 2, N)), var=np.zeros((3, wn, 2, N)), flag=np.zeros((3, wn, 2, N), bool), e_cadence=np.zeros((3, wn, N)),
               bold_mu=np.zeros(N), bold_status=np.full(N, ST["pass"], np.int64), mu_exact=np.zeros(N), cn_coef=np.zeros((wn, 2, N, nb), complex), cn_power=np.zeros((wn, 2, N)), cn_flag=np.zeros((wn, 2, N), bool), cn_mu=np.zeros(N),
               cn_status=np.full(N, 2, np.int64), cn_mean=np.full((wn, N), np.nan), mean_drive=np.zeros((wn + 1, N)), bold_component_coef=np.zeros((2, wn, N, nb), complex), cn_component_coef=np.zeros((2, wn, N, nb), complex),
               incoming_rms_filtered_diag=np.zeros((wn, N)), observer_state=np.zeros((2, 3, N, 5)))
    bold_reason = [None] * N; wave_err = 0.0; wave_err_ref = 0.0; gate = dict(nodes=0, mean_equal=0, total=0, local=0, incoming=0, reference_total=0, checked=bool(ident)); t_obs = 0.0; t_gate = 0.0
    self_ref = R.mu_ref is None
    for i in range(N):
        r = store.row("r", i, 0, n05); cc = store.row("c", i, 0, n05)
        if not (np.all(np.isfinite(r)) and np.all(np.isfinite(cc))):
            raise FloatingPointError("nonfinite filtered rate or incoming signal in the record")
        X = rc.M_LOCAL * r + pp[i] + cc; Xn = np.ascontiguousarray(X[nm0:nm1]); mu = float(np.mean(Xn)); out["bold_mu"][i] = mu; out["mu_exact"][i] = math.fsum(Xn) / Xn.size; del Xn          # pass 1
        for w in range(wn + 1):
            b0, b1 = L["r"][w]; out["mean_drive"][w, i] = float(X[b0:b1].mean())
        ok = bool(np.isfinite(mu) and mu > 0); series = [r, X, None]; comps = None
        if not ok:
            out["bold_status"][i] = ST["unassessed"]; bold_reason[i] = f"normalization mean {mu} not positive and finite"
        else:
            t0 = time.time(); comps, states = observe_parcel(r, cc, pp[i], mu, bounds); t_obs += time.time() - t0; series[2] = comps[0]; out["observer_state"][0, :, i, :4] = [s_["x"] for s_ in states]; out["observer_state"][0, :, i, 4] = [s_["last"] for s_ in states]
            wave_err = max(wave_err, float(np.max(np.abs(comps[1] + comps[2] - comps[0])) / max(np.max(np.abs(comps[0])), 1e-300)))
            if ident:                                                           # the accepted observer on the whole series of the parcel
                t0 = time.time(); b_acc, mu_acc = ro.bold(X, norm_mask, rc.STORE_R); gate["nodes"] += 1; gate["mean_equal"] += int(mu_acc == mu); gate["total"] += int(np.array_equal(b_acc, comps[0])); del b_acc
                gate["local"] += int(np.array_equal(hd.linear_exact((rc.M_LOCAL * r + pp[i]) / mu - 1.0, rc.STORE_R), comps[1])); gate["incoming"] += int(np.array_equal(hd.linear_exact(cc / mu, rc.STORE_R), comps[2])); t_gate += time.time() - t0
        for w in range(wn):
            for s, y in enumerate(series):
                if y is None:
                    out["power"][s, w, :, i] = np.nan; out["var"][s, w, :, i] = np.nan; out["e_cadence"][s, w, i] = np.nan; out["flag"][s, w, :, i] = True; continue
                y05, y1 = window_pair(y, L, w); bs = s3.band_stats(y05, y1)
                out["coef"][s, w, 0, i, :bs["F"][0].size] = bs["F"][0]; out["coef"][s, w, 1, i, :bs["F"][1].size] = bs["F"][1]
                out["scale"][s, w] = bs["scale"]; out["power"][s, w, :, i] = bs["P"]; out["var"][s, w, :, i] = bs["var"]
                out["flag"][s, w, :, i] = s3.bold_flag(out["flag"][1, w, :, i], bs["P"]) if s == 2 else bs["flag"]
                out["e_cadence"][s, w, i] = ro.e_cadence(y05, y1)
            b0, b1 = L["r"][w]; cw_ = cc[b0:b1]; out["incoming_rms_filtered_diag"][w, i] = float(np.sqrt(np.mean((cw_ - cw_.mean()) ** 2)))
            if comps is not None:
                for k in (0, 1):
                    y05, y1 = window_pair(comps[k + 1], L, w); bs = s3.band_stats(y05, y1); out["bold_component_coef"][k, w, i, :bs["F"][0].size] = bs["F"][0]
        mr = mu if (self_ref and ok) else (float(R.mu_ref[i]) if not self_ref else np.nan)                 # reference normalization: own for a baseline, the pinned means for an arm
        if np.isfinite(mr) and mr > 0:
            if self_ref:
                rc_ = comps; out["observer_state"][1, :, i] = out["observer_state"][0, :, i]
            else:
                t0 = time.time(); rc_, states = observe_parcel(r, cc, pp[i], mr, bounds); t_obs += time.time() - t0; out["observer_state"][1, :, i, :4] = [s_["x"] for s_ in states]; out["observer_state"][1, :, i, 4] = [s_["last"] for s_ in states]
                if ident:
                    t0 = time.time(); gate["reference_total"] += int(np.array_equal(hd.linear_exact(X / mr - 1.0, rc.STORE_R), rc_[0])); t_gate += time.time() - t0
            wave_err_ref = max(wave_err_ref, float(np.max(np.abs(rc_[1] + rc_[2] - rc_[0])) / max(np.max(np.abs(rc_[0])), 1e-300)))
            out["cn_mu"][i] = mr; out["cn_status"][i] = 0
            for w in range(wn):
                y05, y1 = window_pair(rc_[0], L, w); bs = s3.band_stats(y05, y1); out["cn_coef"][w, 0, i, :bs["F"][0].size] = bs["F"][0]; out["cn_coef"][w, 1, i, :bs["F"][1].size] = bs["F"][1]
                out["cn_power"][w, :, i] = bs["P"]; out["cn_flag"][w, :, i] = bs["flag"]; b0, b1 = L["r"][w]; out["cn_mean"][w, i] = float(rc_[0][b0:b1].mean())
                for k in (0, 1):
                    y05, y1 = window_pair(rc_[k + 1], L, w); bs = s3.band_stats(y05, y1); out["cn_component_coef"][k, w, i, :bs["F"][0].size] = bs["F"][0]
        else:
            out["cn_flag"][:, :, i] = True
        del r, cc, X, comps, series
    # unit-constant response from the observation origin (the affine baseline of a changed normalization), band coefficients per window
    ob = Observer(); bstep = np.empty(n05)
    for a, b in bounds:
        bstep[a:b] = ob.block(np.ones(b - a))
    step_eq = bool(np.array_equal(bstep, hd.linear_exact(np.ones(n05), rc.STORE_R))) if ident else None; out["step_coef"] = np.zeros((wn, 2, nb), complex); out["step_power"] = np.zeros((wn, 2)); out["step_mean"] = np.zeros(wn)
    for w in range(wn):
        y05, y1 = window_pair(bstep, L, w); bs = s3.band_stats(y05, y1); out["step_coef"][w, 0, :bs["F"][0].size] = bs["F"][0]; out["step_coef"][w, 1, :bs["F"][1].size] = bs["F"][1]; out["step_power"][w] = bs["P"]; out["step_mean"][w] = float(y05.mean())
    # closure of the components against the total (the statements of r1_q2natc.component_bold_n), own and reference normalization
    def closure(F, A, okm, wave):
        clos = []
        for w in range(wn):
            Ft = (F[0, w] + F[1, w])[okm]; At = A[w][okm]; Kt = np.real(Ft @ Ft.conj().T); Ka = np.real(At @ At.conj().T)
            clos.append(dict(window=list(c["windows"][w]), cov_rel_frobenius=float(np.linalg.norm(Kt - Ka) / np.linalg.norm(Ka)), coef_max_abs_rel=float(np.max(np.abs(Ft - At)) / np.max(np.abs(At)))))
        errs = [wave] + [x for d in clos for x in (d["cov_rel_frobenius"], d["coef_max_abs_rel"])]; ok_ = bool(np.all(np.isfinite(errs)) and max(errs) <= CLOSURE_TOL)
        return {"waveform_max_rel": wave, "windows": clos, "nodes": int(okm.sum()), "tol": CLOSURE_TOL, "pass_": ok_, "pass": ok_}
    ok_own = (out["bold_status"] == 0) & np.isfinite(out["bold_mu"]) & (out["bold_mu"] > 0); ok_ref = out["cn_status"] == 0
    clos = closure(out["bold_component_coef"], out["coef"][2, :, 0], ok_own, wave_err) if ok_own.any() else {"pass_": False, "pass": False, "nodes": 0}
    clos_ref = closure(out["cn_component_coef"], out["cn_coef"][:, 0], ok_ref, wave_err_ref) if ok_ref.any() else {"pass_": False, "pass": False, "nodes": 0}
    # affine relation B(mu_ref) = a B(mu_own) + (a - 1) B_step, a = mu_own / mu_ref: a consistency check on the stored coefficients, not their source
    both = ok_own & ok_ref; aff = None
    if both.any():
        a_ = (out["bold_mu"][both] / out["cn_mu"][both])[None, :, None]; rec_ = a_ * out["coef"][2, :, 0][:, both] + (a_ - 1.0) * out["step_coef"][:, 0][:, None, :]; ref_ = out["cn_coef"][:, 0][:, both]; sc_ = max(float(np.max(np.abs(ref_))), 1e-300)
        resc = a_ * out["coef"][2, :, 0][:, both]
        aff = dict(nodes=int(both.sum()), a_minus_1_max=float(np.max(np.abs(a_ - 1.0))), affine_max_rel=float(np.max(np.abs(rec_ - ref_)) / sc_), plain_rescaling_max_rel=float(np.max(np.abs(resc - ref_)) / sc_),
                   note="max |difference| of band coefficients over windows, parcels and bins, relative to the largest reference coefficient; plain rescaling omits the unit-constant response")
    # covariances and FC: window covariance scale Re(F F^H) at the 0.5-ms cadence, trajectory mean, normalization
    Fs = dict(rate=out["coef"][0, :, 0], drive=out["coef"][1, :, 0], bold_own=out["coef"][2, :, 0], bold_ref=out["cn_coef"][:, 0]); sc = dict(rate=out["scale"][0, :, 0], drive=out["scale"][1, :, 0], bold_own=out["scale"][2, :, 0], bold_ref=out["scale"][2, :, 0])
    asse = dict(rate=np.ones(N, bool), drive=np.ones(N, bool), bold_own=ok_own, bold_ref=ok_ref)
    out["win_cov"] = np.zeros((len(SIGNALS), wn, N, N)); out["traj_cov"] = np.zeros((len(SIGNALS), N, N)); out["traj_fc"] = np.zeros((len(SIGNALS), N, N)); out["meanwin_fc"] = np.zeros((len(SIGNALS), N, N)); out["traj_power"] = np.zeros((len(SIGNALS), N))
    out["fc_status"] = np.zeros((len(SIGNALS), N), np.int64); out["meanwin_fc_count"] = np.zeros((len(SIGNALS), N, N), np.int64); M = s3.MISSING
    for s, nm in enumerate(SIGNALS):
        Wc = np.zeros((wn, N, N)); fsum_ = np.zeros((N, N)); cnt = np.zeros((N, N), np.int64)
        for w in range(wn):
            Wc[w] = sc[nm][w] * np.real(Fs[nm][w] @ Fs[nm][w].conj().T); Fw, okw = fc_from_cov(np.where(asse[nm][:, None] & asse[nm][None, :], Wc[w], np.nan)); good = np.isfinite(Fw); fsum_[good] += Fw[good]; cnt += good
        Cbar = Wc.mean(0); Fbar, okf = fc_from_cov(np.where(asse[nm][:, None] & asse[nm][None, :], Cbar, np.nan))
        out["win_cov"][s] = Wc; out["traj_cov"][s] = Cbar; out["traj_fc"][s] = np.where(np.isfinite(Fbar), Fbar, M); out["fc_status"][s] = np.where(okf, 0, 2)
        out["meanwin_fc"][s] = np.where(cnt > 0, fsum_ / np.maximum(cnt, 1), M); out["meanwin_fc_count"][s] = cnt
        P = dict(rate=out["power"][0, :, 0], drive=out["power"][1, :, 0], bold_own=out["power"][2, :, 0], bold_ref=out["cn_power"][:, 0])[nm]; out["traj_power"][s] = np.where(asse[nm], np.mean(np.where(asse[nm][None, :], P, 0.0), axis=0), M)
    facts = dict(bold_reason=bold_reason, closure=clos, closure_reference=clos_ref, affine=aff, identity=dict(gate, unit_step_equal=step_eq, observe_s=t_obs, accepted_s=t_gate),
                 mean_exact_max_rel=float(np.max(np.abs(out["bold_mu"][ok_own] / out["mu_exact"][ok_own] - 1.0))) if ok_own.any() else None, nb=int(nb), self_reference=self_ref)
    return out, facts


def finalize(R, t_start=None):
    """Observation, archive, pinned means, continuation record and witnesses of an integrated record. Every output is written into
    <record>/final.partial; when all witnesses pass, a journal of the staged files is written and publish_final moves them into the output
    folder and removes the scratch. Until then nothing of the chain is deleted, so an interrupted or failed final stage is repeated
    from the committed set without integration."""
    c = R.c; L = R.L; N = R.N; cid = R.cid; out_dir = R.out_dir; P = R.P; st = R.st; wn = len(L["wins_abs"]); t_all = time.time(); T_ = td.TARGET
    if st["step"] != L["n_total"] or R.due_windows():
        raise RuntimeError("the record is not integrated to its end, or window diagnostics are missing")
    t0 = time.time(); segs, pr = verify_chain(P, R.G_, L, deep=True)
    if pr:
        refuse(P, pr, "verify_chain before the final stage")
    R.tim["verify_final"] = time.time() - t0; run = R.run_dict(); head = segs[-1]
    if sha_obj(pins()) != R.G_["pins_sha256"] or sha_obj(json.load(open(R.case_path))) != R.G_["case_sha256"]:
        refuse(P, ["sources or case changed since the record was opened"], "final stage")
    mu2, _ = reference_means(c)                                             # the pinned baseline means, read again before they are used
    if (mu2 is None) != (R.mu_ref is None) or (mu2 is not None and not np.array_equal(mu2, R.mu_ref, equal_nan=True)):
        refuse(P, ["reference means changed since the record was opened"], "final stage")
    # window diagnostics, stacked
    wd = []
    for w in range(wn):
        d = os.path.join(P["derived"], f"win_{w:02d}"); man = json.load(open(os.path.join(d, "manifest.json")))
        if sha_file(os.path.join(d, "win.bin")) != man["file"]["sha256"]:
            refuse(P, [f"window diagnostics {w} differ from their manifest"], "final stage")
        wd.append((unpack(os.path.join(d, "win.bin"), man["index"]), man))
    W_ = {k: np.array([x[0][k] for x in wd]) for k in wd[0][0] if k != "tgt_crossing_times"}; reasons = [x[1]["carrier_reason_text"] for x in wd]
    tct = [x[0]["tgt_crossing_times"] for x in wd]
    # demodulation of the whole record and the compact carrier diagnostics of r1_tdcs.carrier_diag
    t0 = time.time(); E = R.demod_arrays(); enc, car_prov = ex.recompute_compact({k: E[k] for k in ("a", "c", "s", "sC", "t", "mean_r", "mean_C")}, c); R.tim["carrier"] = time.time() - t0
    t0 = time.time(); A, facts = analyze(R); R.tim["analysis"] = time.time() - t0
    # the remaining fields of the accepted archive from the accumulators (r1_delay.analyze_record_fit_delay, r1_stage3.archive_auto)
    wins = [tuple(w) for w in c["windows"]]; norm = tuple(c["norm"]); dl = s3.delivered_stats(run["acc"], wins + [norm], c["dt"]); mue = s3.mu_eff(R.S, dl["mean"][:wn])
    counters = np.array([run["acc"]["rmin"], run["acc"]["rmax"], run["acc"]["pvmin"], run["acc"]["pvmax"], run["acc"]["nneg"], run["acc"]["nhigh"]], float).T; physical_ok = (counters[:, 4] == 0) & (counters[:, 5] == 0)
    unas = W_["carrier_status"] == s3.STATUS["unassessed"]; sig_unas = np.zeros((3, wn, N), bool); sig_unas[2] = (A["bold_status"] == s3.STATUS["unassessed"])[None, :]; fe = s3.finite_expected
    mu3 = np.array([[[r_.get("mu_eff", 0.0) if r_["status"] == "ok" else 0.0, r_.get("f_hz", 0.0) if r_["status"] == "ok" else 0.0, r_["u"]] for r_ in row] for row in mue])
    arrays = dict(coef=A["coef"], scale=A["scale"], power=fe(A["power"], np.broadcast_to(sig_unas[:, :, None, :], A["power"].shape)), var=fe(A["var"], np.broadcast_to(sig_unas[:, :, None, :], A["var"].shape)), flag=A["flag"],
                  e_cadence=fe(A["e_cadence"], sig_unas), rate_window=fe(W_["rate_window"], np.zeros(W_["rate_window"].shape, bool)), f_cross=fe(W_["f_cross"], unas), f_phase=fe(W_["f_phase"], unas | ~np.isfinite(W_["f_phase"])),
                  n_cross=W_["n_cross"], resid=fe(W_["resid"], np.broadcast_to(unas[:, :, None], W_["resid"].shape)), endpoints=fe(W_["endpoints"], np.broadcast_to(unas[:, :, None], W_["endpoints"].shape)),
                  phase_ends=fe(W_["phase_ends"], ~np.isfinite(W_["phase_ends"]), 0.0), carrier_status=W_["carrier_status"], carrier_reason=W_["carrier_reason"],
                  tgt_crossing_lengths=np.array([t_.size for t_ in tct], np.int64), tgt_crossing_times=np.concatenate(tct) if R.opt["target_crossing_times"] else np.zeros(0),
                  delivered_mean=dl["mean"], delivered_rms=dl["rms"], delivered_min=dl["umin"], delivered_max=dl["umax"], incoming_rms=dl["rms"][:wn].copy(), incoming_rms_filtered_diag=A["incoming_rms_filtered_diag"],
                  mu_eff=mu3, mu_eff_status=np.array([[0 if r_["status"] == "ok" else 1 if r_["status"] == "out_of_domain" else 2 for r_ in row] for row in mue], np.int64),
                  mu_eff_span=np.array([[{"exact": 0, "inside_span": 1, "outside_span": 2, "outside_domain": 3, "unassessed": 4}[r_["span"]] for r_ in row] for row in mue], np.int64),
                  bold_mu=fe(A["bold_mu"], ~np.isfinite(A["bold_mu"]), 0.0), bold_status=A["bold_status"], mu_exact=fe(A["mu_exact"], ~np.isfinite(A["mu_exact"]), 0.0), physical_ok=physical_ok, counters=counters,
                  final=run["final"], filter_init=run["filter_init"], filter_final=run["filter_final"])
    qf = np.zeros((N, 4)); dg = run["diag"]; deliv_min = st["w_ymin"] + R.mv
    extra = dict(fc_final=run["fc_final"], q_final=qf, nnegdeliv=run["nnegdeliv"].astype(float), nnegdeliv_total=run["nnegtot"].astype(float), nneg_onset=run["nneg_onset"].astype(float), c_last=run["c_last"],
                 onset_t=np.array(dg["t_end"]), onset_env_mean=np.array(dg["env_mean"]), onset_rate_mean=np.array(dg["rate_mean"]), onset_a=np.array(dg["a_end"]), onset_neg=np.array(dg["neg"], float),
                 onset_u=np.array(dg["u_end"]), onset_stage_neg=np.array(dg["stage_neg"], float), cn_coef=A["cn_coef"], cn_power=A["cn_power"], cn_flag=A["cn_flag"], cn_mu=A["cn_mu"], cn_status=A["cn_status"],
                 cn_mean=A["cn_mean"], mean_drive=A["mean_drive"], bandpow=W_["bandpow"], xpow=W_["xpow"], env_bandpow=W_["env_bandpow"], env_coef=W_["env_coef"], env_power=W_["env_power"], env_mean=W_["env_mean"],
                 sender_delivered_min=deliv_min, sender_delivered_min_window=st["w_ywin"] + R.mv[None, :], fast_bandpow=W_["fast_bandpow"], fast_fullpow=W_["fast_fullpow"], fast_segvar=W_["fast_segvar"], fast_nseg=W_["fast_nseg"][:, 0],
                 c_samples_idx=run["c_samples_idx"].astype(float), c_samples=run["c_samples"], dmin_onset=run["dmin_onset"], dmin_retained=run["dmin_retained"], stage_min_onset=run["stage_min_onset"],
                 stage_min_retained=run["stage_min_retained"], stage_neg_onset=run["stage_neg_onset"].astype(float), stage_neg_retained=run["stage_neg_retained"].astype(float),
                 bold_component_coef=A["bold_component_coef"], cn_component_coef=A["cn_component_coef"], tgt_spec=W_["tgt_spec"], ridge_f=W_["ridge_f"], ridge_p=W_["ridge_p"], ridge_fwhm=W_["ridge_fwhm"], ridge_band=W_["ridge_band"],
                 field_u_mv=np.array([R.cfg["U"][T_]]), target_b=np.array([np.nan]), step_coef=A["step_coef"], step_power=A["step_power"], step_mean=A["step_mean"], observer_state=A["observer_state"],
                 win_cov=A["win_cov"], traj_cov=A["traj_cov"], traj_fc=A["traj_fc"], meanwin_fc=A["meanwin_fc"], meanwin_fc_count=A["meanwin_fc_count"], traj_power=A["traj_power"], fc_status=A["fc_status"])
    if R.opt["modal_plv"]:
        extra.update(plv=W_["plv"], kuramoto=W_["kuramoto"], phase_valid=W_["phase_valid"], phase_runs=W_["phase_runs"])
    for k in td.ENCODED:                                                        # the rule of r1_tdcs.encode_unavailable for the fields formed here; the compact carrier fields arrive encoded
        if k in extra:
            v = np.asarray(extra[k]); bad_ = ~np.isfinite(v); vv = v.copy(); vv[bad_] = (0.0 if k == "cn_mean" else s3.MISSING); extra[k] = vv; extra[k + "_status"] = np.where(bad_, 2, 0).astype(np.int64)
    extra.update(enc)
    if any(k not in extra or k + "_status" not in extra for k in td.ENCODED):
        raise RuntimeError("an encoded diagnostic field is absent")
    overlap = set(extra) & set(arrays)
    if overlap:
        raise RuntimeError(f"extra diagnostics overwrite archive fields: {sorted(overlap)}")
    arrays.update(extra); expected = rs.schema(arrays)
    want = dict(coef=[3, wn, 2, N, facts["nb"]], cn_coef=[wn, 2, N, facts["nb"]], win_cov=[len(SIGNALS), wn, N, N], traj_fc=[len(SIGNALS), N, N], power=[3, wn, 2, N], bold_mu=[N], final=[N, 10], mean_drive=[wn + 1, N],
                tgt_spec=[wn, 2, len(td.TSPEC_BANDS)], car_f=[wn, N], fast_bandpow=[wn, 3, len(qn.BEAT_BANDS), N])
    bad = [k for k, v in want.items() if expected[k]["shape"] != v]
    if bad:
        raise RuntimeError(f"archive arrays have unexpected shapes: {bad}")
    ident = dict(case=cid, release=c["release"], block=c.get("block"), x0_sha=c["x0_sha"], chart_sha=c.get("chart_sha"), setting=None, variant=c.get("variant"), W_sha=c.get("W_sha"))
    byp = dict(samples=int(st["off"]["raw"]), nontarget_mismatch=int(st["w_byp"][0]), target_mismatch=int(st["w_byp"][1]), target_delivered_min=float(st["w_tmin"]), filtered=False, pass_=bool(st["w_byp"].sum() == 0))
    cwit = dict(n_samples=len(st["c_idx"]), kernel_order_mismatches=int(st["w_cw"][0]), blas_max_abs_err=float(st["w_cw"][1]), max_abs_C=float(st["w_cw"][2]),
                within_bound=bool(st["w_cw"][0] == 0 and st["w_cw"][1] <= 1e-12 + 1e-12 * st["w_cw"][2]),
                note="the incoming input rebuilt from the stored delivered deviation at the last step of every retained segment: bitwise equal to the kernel's in the kernel's row order; the BLAS product of the accepted witness within rounding")
    neg = dict(total=int(run["nnegtot"].sum()), onset_phase=int(run["nneg_onset"].sum()), retained=int(run["nneg_retained"].sum()), per_window=run["nnegdeliv"].sum(1).tolist(), stage_onset=int(run["stage_neg_onset"].sum()),
               stage_retained=int(run["stage_neg_retained"].sum()))
    idg = facts["identity"]; n_ok = int((A["bold_status"] == 0).sum()); n_ref = int((A["cn_status"] == 0).sum())
    id_pass = (not idg["checked"]) or bool(idg["nodes"] == n_ok and idg["mean_equal"] == idg["total"] == idg["local"] == idg["incoming"] == n_ok and idg["unit_step_equal"] and (facts["self_reference"] or idg["reference_total"] == n_ref))
    cont = dict(format=FORMAT, id=cid, genesis_sha256=R.G_["genesis_sha256"], case_sha256=R.G_["case_sha256"], pins_sha256=R.G_["pins_sha256"], references_sha256=R.G_["references_sha256"], head=dict(name=head["name"], manifest_sha256=head["manifest_sha256"]),
                segments=[dict(name=s["name"], k0=s["k0"], k1=s["k1"], manifest_sha256=s["manifest_sha256"], state_sha256=s["manifest"]["state_sha256"], state=s["manifest"]["files"]["state.bin"]["sha256"], streams={k: s["manifest"]["files"][v["file"]]["sha256"] for k, v in s["manifest"]["streams"].items()},
                               demod=(s["manifest"]["files"]["demod.bin"]["sha256"] if s["manifest"].get("demod") else None)) for s in segs],
                windows=[dict(window=x[1]["window"], sha256=x[1]["file"]["sha256"]) for x in wd], shadow=st["shadow"], chain=st["chain"])
    cont["content_sha256"] = sha_obj(cont)
    cont["numeric_sha256"] = sha_obj(dict(segments=[dict(k0=x["k0"], k1=x["k1"], state=x["state"], streams=x["streams"], demod=x["demod"]) for x in cont["segments"]], windows=cont["windows"], shadow=st["shadow"], chain=st["chain"]))
    meta = dict(case=c, pins=R.pins, threads=R.threads, carrier_reasons=reasons, bold_reasons=facts["bold_reason"], mu_eff=mue, native_reference=R.ref_info, tonic=R.tonic, continuation=cont, carrier=car_prov,
                component_bold_closure=facts["closure"], component_bold_closure_reference=facts["closure_reference"], affine_check=facts["affine"], observer_identity=idg, bypass_witness=byp, c_witness=cwit,
                negative_delivered_rate_samples=neg, mean_exact_max_rel=facts["mean_exact_max_rel"], absent=ABSENT,
                demodulation=dict(s_imag_max=E["s_imag_max"], unit_carrier_max=E["unit_carrier_max"], unit_constant=E["unit_constant"], samples=int(E["t"].size)),
                observation="X = 270 r_f + p + C_f; r_f the 5-Hz filtered polarized sender rate, C_f the filtered delivered incoming signal; no direct field term; observer origin at the first retained sample",
                fields=dict(win_cov="(signal, window, parcel, parcel): scale Re(F F^H) of the closed 0.01-0.1 Hz Hann coefficients at 0.5 ms; signals " + ", ".join(SIGNALS),
                            traj_fc="FC of the mean of the window covariances; -1 with fc_status 2 where a variance is not finite and positive or the observation is unassessed",
                            meanwin_fc="mean of the window FC matrices over the windows where the entry is defined (meanwin_fc_count); secondary", traj_power="arithmetic mean of the window powers",
                            cn_="BOLD under the reference normalization cn_mu (own mean for a baseline, the pinned baseline means for an arm)", bold_component_coef="local and incoming components, own normalization",
                            cn_component_coef="local and incoming components, reference normalization", step_coef="band coefficients of the response to a unit constant from the observation origin",
                            mu_exact="math.fsum of the normalization-interval samples divided by their number", observer_state="(normalization, component, parcel, [four states, last input]) at the end of the record",
                            unavailable=td.ENCODE_RULE, encoded=list(td.ENCODED)),
                signals=list(SIGNALS), tspec_bands=[list(b) for b in td.TSPEC_BANDS], time_convention=c["onset"]["time_convention"], primary_design=bool(L["primary"]))
    SD = P["final"]
    if os.path.exists(SD):                                                      # staged outputs of an interrupted final stage: kept aside, never read
        k = len(os.listdir(P["quarantine"])); os.rename(SD, os.path.join(P["quarantine"], f"{k:03d}_final.partial")); R.events.add(kind="quarantine", entry=f"{k:03d}_final.partial", had_manifest=False)
    os.makedirs(SD); emeta = dict(case=c, pins=R.pins); stt = dict(alloc=0); t0 = time.time(); base, rec = s3.save_record(SD, cid, arrays, expected, ident, meta, emeta, [], stt); R.tim["archive"] = time.time() - t0
    # the pinned normalization means of a baseline, the all-parcel demodulation, the target traces, the continuation record
    info = dict(normalization=None, diagnostic_export=None, target_traces=None)
    if facts["self_reference"]:
        npth = norm_paths(SD, cid); os.makedirs(os.path.dirname(npth), exist_ok=True)
        nj = dict(id=cid, case=c, npz_sha256=rec["npz_sha256"], interval_abs=list(c["onset"]["norm_abs"]), samples=int(L["r"][wn][1] - L["r"][wn][0]), mu=[float(x) for x in A["bold_mu"]], mu_hex=[float(x).hex() for x in A["bold_mu"]],
                  status=[int(x) for x in A["bold_status"]], order="float(np.mean(.)) of the normalization-interval samples of X = 270 r_f + p + C_f assembled in time order", shadow=st["shadow"])
        write_canon(npth, nj); info["normalization"] = dict(file=os.path.relpath(npth, SD), sha256=rc.sha(npth), assessed_nodes=int((A["bold_status"] == 0).sum()))
    if R.opt["demod_export"]:
        ep = os.path.join(SD, "demod", cid + ".npz"); os.makedirs(os.path.dirname(ep), exist_ok=True); np.savez(ep[:-4] + ".partial.npz", **{k: E[k] for k in ex.EXPORT_KEYS}); os.replace(ep[:-4] + ".partial.npz", ep)
        with np.load(ep) as z:
            back = all(np.array_equal(z[k], E[k]) for k in ex.EXPORT_KEYS)
        tb = bool(np.array_equal(arrays["tgt_a"], E["a"][T_]) and np.array_equal(arrays["tgt_c"], E["c"][T_]) and np.array_equal(arrays["tgt_demod_t"], E["t"]))
        info["diagnostic_export"] = dict(file=os.path.relpath(ep, SD), sha256=rc.sha(ep), bytes=os.path.getsize(ep), record_npz_sha256=rec["npz_sha256"], read_back=back, target_traces_bitwise=tb, samples=int(E["t"].size))
    if R.opt["target_raw"]:                                                     # benchmark option: the target's raw rate and row-ordered incoming input over the whole retained record
        tp = os.path.join(SD, "target", cid + ".npz"); os.makedirs(os.path.dirname(tp), exist_ok=True); n_raw = R.store.n("tgt")
        np.savez(tp, raw=R.store.row("tgt", 0, 0, n_raw), C=R.store.row("tgt", 1, 0, n_raw), t_retain0=np.array([R.t_ret]), dt=np.array([L["dt"]]), target=np.array([T_]))
        info["target_traces"] = dict(file=os.path.relpath(tp, SD), sha256=rc.sha(tp), bytes=os.path.getsize(tp), samples=int(n_raw), complete=bool(n_raw == L["n_ret"]),
                                     content="raw rate of the target and its incoming input G W y in the kernel's row order at every retained step; sample k at absolute time t_retain0 + (k + 1) dt")
    cp = os.path.join(SD, "continuation", cid + ".json"); os.makedirs(os.path.dirname(cp), exist_ok=True)
    full = dict(cont, genesis=R.G_, manifests=[s["manifest"] for s in segs], window_manifests=[x[1] for x in wd], retired=json.load(open(P["retired"])) if os.path.exists(P["retired"]) else [], events=R.events.rows)
    write_canon(cp, full)
    wit = dict(archive_identity=True, component_closure=bool(facts["closure"]["pass_"] and facts["closure_reference"]["pass_"]), fixed_normalization=bool(n_ref > 0 and (facts["self_reference"] or np.array_equal(A["cn_mu"][A["cn_status"] == 0], R.mu_ref[A["cn_status"] == 0]))),
               bypass=bool(byp["pass_"]), delivery=bool(cwit["within_bound"]), observer_identity=bool(id_pass), continuation=bool(st["shadow"] is not None and len(segs) == len(L["plan"]) and all(x[1]["verified"]["pass_"] for x in wd)),
               diagnostic_export=bool(info["diagnostic_export"] is None or (info["diagnostic_export"]["read_back"] and info["diagnostic_export"]["target_traces_bitwise"])),
               target_traces=bool(info["target_traces"] is None or info["target_traces"]["complete"]))
    scratch_bytes = rs.dir_bytes(P["dir"]); starts = [r for r in R.events.rows if r.get("kind") == "start"]; ok = all(wit.values())
    out = dict(status=("ok" if ok else "witness_failed"), id=cid, arm=c["filter"]["arm"], branch=c["branch"], witnesses=wit, retention=dict(retired=True, chain_kept=bool(c["continuation"].get("keep_chain"))) if ok else dict(retired=False, failed=[k for k, v in wit.items() if not v], scratch_kept=P["dir"]),
               timings_s=dict(R.tim), final_stage_s=time.time() - t_all, archive_bytes=stt["alloc"],
               scratch_bytes=scratch_bytes, peak_rss_bytes=rs.rss_bytes(), n_steps=L["n_total"], npz_sha256=rec["npz_sha256"], c_witness=cwit, bypass_witness=byp, component_bold_closure=facts["closure"],
               component_bold_closure_reference=facts["closure_reference"], affine_check=facts["affine"], observer_identity=dict(idg, pass_=bool(id_pass)), native_reference=R.ref_info, negative_delivered_rate_samples=neg,
               delivered_min=dict(min=float(deliv_min.min()), target=float(deliv_min[T_]), n_negative_nodes=int(np.sum(deliv_min < 0))), onset_delivered_min=float(run["dmin_onset"].min()),
               stage_delivered_min=dict(onset=float(run["stage_min_onset"].min()), retained=float(run["stage_min_retained"].min())), bold_unassessed_nodes=int(np.sum(arrays["bold_status"] == 2)), physical_ok_nodes=int(np.sum(physical_ok)),
               threads=R.threads, tonic=R.tonic, kernel_boundary=dict(par_target=R.G_["p_target"], field_target_mv=R.G_["field_target_mv"], x0_sha=R.G_["initial"]["x0_sha"], initial=R.G_["initial"]), shadow_state=st["shadow"],
               continuation=dict(head=cont["head"], content_sha256=cont["content_sha256"], numeric_sha256=cont["numeric_sha256"], file=os.path.relpath(cp, SD), sha256=rc.sha(cp), segments=len(segs), attempts=len(starts),
                                 quarantined=sum(1 for r in R.events.rows if r.get("kind") == "quarantine"), repairs=sum(1 for r in R.events.rows if r.get("kind") == "repair"), attempt_head_steps=[r["head_step"] for r in starts],
                                 attempt_times=[r.get("at") for r in starts],
                                 window_verification=[x[1]["verified"]["deviations"] for x in wd]),
               mean_exact_max_rel=facts["mean_exact_max_rel"], primary_design=bool(L["primary"]), absent=ABSENT, incoming_blas_max_abs_diff=cwit["blas_max_abs_err"], **info)
    out["wall_s"] = time.time() - (t_start if t_start is not None else t_all)
    if not ok:                                                                  # staged outputs stay with the scratch; nothing is published
        k = len(glob.glob(os.path.join(P["dir"], "final.failed_*"))); os.rename(SD, os.path.join(P["dir"], f"final.failed_{k:02d}")); return out
    os.makedirs(os.path.join(SD, "results"), exist_ok=True)
    with open(os.path.join(SD, "results", cid + ".json"), "w") as fh:
        json.dump(out, fh, indent=1, default=_jd)
    write_journal(R)
    return publish_final(R)


def journal_identity(G_):
    """The identity that binds a publication to its run: the record, its release, and the hashes of the complete case, of the worker pins, of
    the references and of the genesis."""
    return dict(format=FORMAT, id=G_["id"], release=G_["case"].get("release"), case_sha256=G_["case_sha256"], pins_sha256=G_["pins_sha256"], references_sha256=G_["references_sha256"], genesis_sha256=G_["genesis_sha256"])


def write_journal(R):
    """The publication journal of a completed final stage: the identity of the run and every staged file with its size and hash, the result
    file last. Written once, under a temporary name, flushed and renamed; from then on the record command only publishes."""
    SD = R.P["final"]; files = sorted(os.path.relpath(os.path.join(dp, f), SD) for dp, _, fs in os.walk(SD) for f in fs); files = [f for f in files if not f.startswith("results")] + [f for f in files if f.startswith("results")]
    write_canon(R.P["publish"], dict(journal_identity(R.G_), result=os.path.join("results", R.cid + ".json"), files=[dict(rel=f, sha256=sha_file(os.path.join(SD, f)), bytes=os.path.getsize(os.path.join(SD, f))) for f in files]))


def transaction_run(R, where):
    """The case, pins, references and genesis of this call for a publication or a completed publication. A case or source set that the
    worker does not prepare is refused here, so that nothing is moved or retired for it."""
    if not hasattr(R, "G_"):
        try:
            R.prepare()
        except Refused:
            raise
        except Exception as e:
            refuse(R.P, [f"the case, sources or references of this call are not those of a record that the worker prepares: {e}"], where)
    return R.G_


def required_artifacts(c):
    """The files of a completed final stage of case c, by role, as paths relative to the staged folder and to the output folder: the archive,
    its sidecar, the continuation record and the result of every record; the pinned normalization means of a record that is its own
    reference (native_reference.self); the all-parcel demodulation (continuation.options.demod_export); the target traces
    (continuation.options.target_raw). finalize writes these files and no other, and a publication transaction must list exactly
    these names, each once (transaction_problems)."""
    cid = c["id"]; opt = (c.get("continuation") or {}).get("options") or {}
    req = dict(archive=os.path.join("records", cid + ".npz"), sidecar=os.path.join("records", cid + ".json"), continuation=os.path.join("continuation", cid + ".json"))
    if (c.get("native_reference") or {}).get("self"):
        req["normalization"] = os.path.join("norm", cid + ".json")
    if opt.get("demod_export"):
        req["diagnostic_export"] = os.path.join("demod", cid + ".npz")
    if opt.get("target_raw"):
        req["target_traces"] = os.path.join("target", cid + ".npz")
    req["result"] = os.path.join("results", cid + ".json"); return req


ARTIFACT = dict(archive="archive", sidecar="sidecar", continuation="continuation record", normalization="pinned means", diagnostic_export="all-parcel demodulation", target_traces="target traces", result="result")   # the roles of required_artifacts in words, for refusal reports


def result_problems(R, by, req, what):
    """The result file of a publication transaction against the files that the transaction lists (by: {relative path: entry}; req:
    required_artifacts of the case). The file is read where it lies with the size and hash of its entry: in the output folder when an
    earlier call has published it, otherwise in the staged folder. It must be the accepted result of this record. Each artifact that
    it names (archive, continuation record, pinned means, all-parcel demodulation, target traces) must be the file of that role in the
    transaction, under the same hash and, where the result states one, the same size; the sizes of archive and sidecar must add up to
    the archive size of the result; and it must name no artifact that the case does not require."""
    e = by[req["result"]]; at = [os.path.join(d, e["rel"]) for d in (R.out_dir, R.P["final"])]; p = next((q for q in at if os.path.isfile(q) and os.path.getsize(q) == e["bytes"] and sha_file(q) == e["sha256"]), None)
    if p is None:
        return [f"the result {e['rel']} of the {what} is missing or altered: neither the output folder nor the staged folder holds it with the listed size and hash"]
    try:
        res = json.load(open(p))
    except Exception as x:
        return [f"the result {e['rel']} of the {what} is unreadable ({x!r})"]
    if not isinstance(res, dict) or res.get("status") != "ok" or res.get("id") != R.cid:
        return [f"the result {e['rel']} of the {what} is not an accepted result of {R.cid}"]
    pr = []; a = by[req["archive"]]
    if res.get("npz_sha256") != a["sha256"]:
        pr.append(f"the archive that the result names is not {a['rel']} as the {what} lists it")
    if res.get("archive_bytes") != a["bytes"] + by[req["sidecar"]]["bytes"]:
        pr.append(f"the archive size of the result is not that of {a['rel']} and {req['sidecar']} as the {what} lists them")
    for role, fields in (("continuation", ("sha256",)), ("normalization", ("sha256",)), ("diagnostic_export", ("sha256", "bytes")), ("target_traces", ("sha256", "bytes"))):
        ref = res.get(role); name = ARTIFACT[role]
        if role not in req:
            if ref is not None:
                pr.append(f"the result names an artifact that the case does not require: {name}")
        elif not isinstance(ref, dict) or ref.get("file") != req[role] or any(ref.get(k) != by[req[role]][k] for k in fields):
            pr.append(f"the {name} that the result names is not {req[role]} as the {what} lists it")
        elif role == "diagnostic_export" and ref.get("record_npz_sha256") != a["sha256"]:
            pr.append(f"the {name} that the result names belongs to another archive than {a['rel']}")
    return pr


def transaction_problems(R, T, what):
    """A publication transaction T (the journal, or its copy in the retention log) against this run, before anything is moved or removed.
    Identity: record, release and the hashes of the complete case, of the worker pins, of the references and of the genesis must be
    those of the case and sources of this call, and the genesis file of the record, while the scratch holds it, must be the genesis
    of this run. Completeness: the transaction must list exactly the files that the case requires (required_artifacts), each once,
    and name the required result file as its result and as its last entry, so that the result is the last file moved; a missing,
    repeated or other name is a problem, which excludes an unrelated file and a path outside the staged folder. Result: the result
    file must be the accepted result of this record and must name the listed files (result_problems). No chain file is read."""
    want = journal_identity(R.G_); pr = [f"{k} of the {what} is {T.get(k)!r}, this call has {v!r}" for k, v in want.items() if T.get(k) != v]; files = T.get("files")
    if not isinstance(files, list) or not files or not T.get("result") or not all(isinstance(e, dict) and isinstance(e.get("rel"), str) and isinstance(e.get("sha256"), str) and type(e.get("bytes")) is int for e in files):
        pr.append(f"the {what} does not list its files with sizes and hashes")
    else:
        req = required_artifacts(R.c); need = list(req.values()); names = [e["rel"] for e in files]
        bad = [f"does not list the {ARTIFACT[role]} {rel}, which the case requires" for role, rel in req.items() if rel not in names]
        bad += [f"lists {rel} {names.count(rel)} times" for rel in need if names.count(rel) > 1]
        bad += [f"lists {rel!r}, which is not an output of this case" for rel in sorted(set(names) - set(need))]
        if T["result"] != req["result"]:
            bad.append(f"names {T['result']!r} as its result, and the case requires {req['result']}")
        if req["result"] in names and names[-1] != req["result"]:
            bad.append(f"does not list its result {req['result']} last")
        pr += [f"the {what} {x}" for x in bad]
        if not bad:
            pr += result_problems(R, {e["rel"]: e for e in files}, req, what)
    gp = R.P["genesis"]
    if os.path.exists(gp):
        try:
            same = canon(json.loads(open(gp, "rb").read())) == canon(R.G_)
        except Exception:
            same = False
        if not same:
            pr.append("the genesis file of the record differs from the genesis of this call")
    return pr


def publish_final(R):
    """Move the staged outputs of a completed final stage into the output folder, in the order of the journal (the result file last), then
    retire the record's scratch. Before any file is moved or removed, the journal is compared with the case, release, pins, references
    and genesis of this call, with the files that the case requires and with its own result (transaction_problems), and every file
    of the journal is found, either in place or staged, with its size and hash; anything else is refused and changes nothing: a
    journal that omits or repeats a required file, or lists another one, moves nothing and retires nothing. The retention log in the
    output folder carries the transaction; it is written before the removal, and completed after it. The journal is removed after
    that completion, so that a call interrupted at any point finds either the journal, and completes what remains, or a completed
    retention log (completed_publication). A case that declares continuation.keep_chain (benchmark and fixture cases) keeps its
    committed chain and window diagnostics for an independent verification from disk; a refused or repaired record keeps its
    quarantine and its refusal and repair reports."""
    P = R.P; out_dir = R.out_dir; transaction_run(R, "publish"); base = os.path.join(out_dir, "records", R.cid); rp = base + "_retention.json"
    try:
        J = json.load(open(P["publish"]))
    except Exception as e:
        refuse(P, [f"publication journal unreadable ({e!r})"], "publish")
    pr = transaction_problems(R, J, "publication journal"); moves = []
    if not pr:
        for e in J["files"]:
            src = os.path.join(P["final"], e["rel"]); dst = os.path.join(out_dir, e["rel"]); stale = False
            if os.path.exists(dst) and e["rel"] == J["result"] and sha_file(dst) != e["sha256"]:      # the result file of an earlier attempt that did not end ok is replaced
                try:
                    stale = json.load(open(dst)).get("status") != "ok"
                except Exception:
                    stale = False
            if os.path.exists(dst) and not stale:
                if os.path.getsize(dst) != e["bytes"] or sha_file(dst) != e["sha256"]:
                    pr.append(f"{e['rel']} exists in the output folder with another content")
            elif os.path.exists(src) and os.path.getsize(src) == e["bytes"] and sha_file(src) == e["sha256"]:
                moves.append((src, dst, stale))
            else:
                pr.append(f"staged output {e['rel']} is missing or altered")
        log = None
        if os.path.exists(rp):
            try:
                log = json.load(open(rp))
            except Exception:
                log = {}
            if log.get("transaction") != J:
                pr.append("the retention log in the output folder belongs to another publication")
    if pr:
        refuse(P, pr, "publish")
    for src, dst, stale in moves:
        os.makedirs(os.path.dirname(dst), exist_ok=True); os.replace(src, dst) if stale else os.rename(src, dst)
    rep = sorted(os.path.basename(x) for x in glob.glob(os.path.join(P["dir"], "repair_*.json")) + glob.glob(os.path.join(P["dir"], "refusal_*.json")))   # a refused or repaired record keeps its quarantine and reports
    keep = bool((R.c.get("continuation") or {}).get("keep_chain")); now = lambda: time.strftime("%Y-%m-%d %H:%M:%S %Z")
    if log is None:
        log = dict(archive=base, record_dir=P["dir"], published=[e["rel"] for e in J["files"]], transaction=J, started=now(), bytes=rs.dir_bytes(P["dir"]), kept_evidence=(dict(folder=P["dir"], reports=rep) if rep else None),
                   kept_chain=(P["dir"] if keep else None), scratch_removed=bool(not (rep or keep)))
        rs._write(rp, log)
    elif "completed" not in log:                                                # an interrupted retention is resumed; a report written since then is kept as well
        log.setdefault("resumed", []).append(now()); log.update(kept_evidence=(dict(folder=P["dir"], reports=rep) if rep else None), scratch_removed=bool(not (rep or keep))); rs._write(rp, log)
    R.store = None
    if "completed" not in log:
        for k in ("work", "final") + (() if keep else ("chain", "derived")) + (() if (rep or keep) else ("quarantine",)):
            if os.path.isdir(P[k]):
                shutil.rmtree(P[k])
        if log["scratch_removed"]:                                              # nothing of the scratch is kept: every other entry goes; the journal and the genesis stay until the retention is complete
            for e in sorted(os.listdir(P["dir"])):
                ep = os.path.join(P["dir"], e)
                if ep not in (P["publish"], P["genesis"]):
                    shutil.rmtree(ep) if os.path.isdir(ep) else os.remove(ep)
        log["completed"] = now(); rs._write(rp, log)                            # the commit of the retention; the journal goes after it
    os.remove(P["publish"])
    if log["scratch_removed"]:
        _remove_emptied(P)
    return json.load(open(os.path.join(out_dir, J["result"])))


def _remove_emptied(P):
    """The last step of a retention that keeps nothing: the genesis file and the emptied record folder. Nothing else is removed here; a
    folder that holds any other entry is left as it is."""
    if os.path.isdir(P["dir"]) and set(os.listdir(P["dir"])) <= {os.path.basename(P["genesis"])}:
        if os.path.exists(P["genesis"]):
            os.remove(P["genesis"])
        os.rmdir(P["dir"])


def published(R):
    """The output folder holds an archive or sidecar of this record."""
    base = os.path.join(R.out_dir, "records", R.cid); return os.path.exists(base + ".npz") or os.path.exists(base + ".json")


def completed_publication(R):
    """A record whose archive is in the output folder while its scratch holds no publication journal: an earlier call completed the
    publication, or the archive is not this run's. The accepted result is returned after verification: the retention log is complete,
    its transaction is that of this call and lists exactly the files that the case requires, with the result bound to them
    (transaction_problems), every published file has the size and hash of the transaction, and the result is an accepted one.
    Anything else is refused; no file of the output folder is replaced and nothing is integrated."""
    P = R.P; transaction_run(R, "published record"); rp = os.path.join(R.out_dir, "records", R.cid) + "_retention.json"
    try:
        log = json.load(open(rp))
    except Exception:
        log = None
    if not isinstance(log, dict) or "completed" not in log or not isinstance(log.get("transaction"), dict):
        refuse(P, [f"the output folder holds an archive of {R.cid} without a completed retention log, and the scratch holds no publication journal: refusing to overwrite the archive"], "published record")
    T = log["transaction"]; pr = transaction_problems(R, T, "completed publication")
    if not pr:
        pr += [f"published {e['rel']} is missing or differs from the completed publication" for e in T["files"]
               if not os.path.exists(os.path.join(R.out_dir, e["rel"])) or os.path.getsize(os.path.join(R.out_dir, e["rel"])) != e["bytes"] or sha_file(os.path.join(R.out_dir, e["rel"])) != e["sha256"]]
    res = json.load(open(os.path.join(R.out_dir, T["result"]))) if not pr else {}
    if not pr and (res.get("status") != "ok" or res.get("id") != R.cid):
        pr.append("the published result is not an accepted result of this record")
    if pr:
        refuse(P, pr + [f"refusing to overwrite the archive of {R.cid}"], "published record")
    if log.get("scratch_removed"):
        _remove_emptied(P)                                                      # what an interruption after the completed retention left
    return res


def repair_main(case_path, out_dir, scratch_root, refusal_sha):
    """Explicit repair of a refused record. refusal_sha is the SHA-256 of the record's newest refusal report and names the refusal that
    this repair answers. The genesis on disk must equal the genesis of this case under the current sources, so that the tail is
    recomputed under the original pins or not at all. Kept: the leading planned intervals that verify, and the leading window
    diagnostics that verify against their own files and against those intervals. Every other entry of chain/ and derived/ is moved to
    quarantine/; nothing is deleted or overwritten. A report repair_NNN.json and an event row name what was moved. The next record
    command integrates from the head that is left; an interval that kept diagnostics had read must be reproduced with the same file
    hashes (Run.write_partial), and a repaired record keeps its quarantine and reports after publication."""
    R = Run(case_path, out_dir, scratch_root).prepare(); P = R.P; L = R.L; G_ = R.G_; pr = []; reps = sorted(glob.glob(os.path.join(P["dir"], "refusal_*.json")))
    if not os.path.exists(P["genesis"]):
        pr.append("no record folder with a genesis file")
    elif canon(json.loads(open(P["genesis"], "rb").read())) != canon(G_):
        pr.append("the genesis on disk differs from the genesis of this case under the current sources: the tail cannot be recomputed under the original pins")
    if not reps:
        pr.append("the record has no refusal report")
    elif sha_file(reps[-1]) != refusal_sha:
        pr.append(f"the given hash is not that of the newest refusal report {os.path.basename(reps[-1])}")
    if os.path.exists(P["publish"]):
        pr.append("a publication journal exists: the final stage was complete, and the record command repeats the publication")
    if pr:
        out = dict(status="repair_refused", id=R.cid, problems=pr); print(json.dumps(out, indent=1)); return out
    want = [seg_name(a, b) for a, b in L["plan"]]; names = sorted(os.listdir(P["chain"])) if os.path.isdir(P["chain"]) else []; prefix = []
    for w in want:                                                              # the leading planned intervals that are present
        if w not in names:
            break
        prefix.append(w)
    i1 = {}; segs, p1 = verify_chain(P, G_, L, deep=True, names=prefix, info=i1); j1 = i1.get("first_bad", len(prefix)); wm, p2, _ = verify_derived(P, G_, L, segs[:j1])
    rel = {(r["segment"], r["file"]): r["sha256"] for m in wm for r in m.get("releases", [])}                 # what the kept diagnostics release
    i2 = {}; _, p3 = verify_chain(P, G_, L, deep=False, names=prefix[:j1], rel=rel, info=i2); T = i2.get("first_bad", j1)
    keep_c = set(prefix[:T]); keep_d = {f"win_{k:02d}" for k in range(len(wm))}; moved = []; os.makedirs(P["quarantine"], exist_ok=True)
    def aside(src, why):
        k = len(os.listdir(P["quarantine"])); dst = os.path.join(P["quarantine"], f"{k:03d}_{os.path.basename(src)}.repair"); os.rename(src, dst)
        moved.append(dict(entry=os.path.relpath(src, P["dir"]), to=os.path.relpath(dst, P["dir"]), reason=why))
    for nm in names:
        if nm not in keep_c:
            aside(os.path.join(P["chain"], nm), "at or after the first interval that does not verify" if nm in want else "not a planned interval")
    for e in sorted(os.listdir(P["derived"])) if os.path.isdir(P["derived"]) else []:
        if e not in keep_d:
            aside(os.path.join(P["derived"], e), "window diagnostics that do not verify, or that follow such diagnostics")
    if not moved:
        out = dict(status="nothing_to_repair", id=R.cid, problems=["every committed interval and every window diagnostics verify; the refusal has another cause"]); print(json.dumps(out, indent=1)); return out
    k = len(glob.glob(os.path.join(P["dir"], "repair_*.json"))); name = f"repair_{k:03d}.json"
    rep = dict(repaired=time.strftime("%Y-%m-%d %H:%M:%S %Z"), id=R.cid, refusal=dict(file=os.path.basename(reps[-1]), sha256=refusal_sha, problems=json.load(open(reps[-1])).get("problems")), genesis_sha256=G_["genesis_sha256"],
               pins_sha256=G_["pins_sha256"], chain_problems=p1, derived_problems=p2, release_problems=p3, intervals_kept=T, head=(prefix[T - 1] if T else None), head_step=int(L["plan"][T - 1][1] if T else 0), windows_kept=len(wm), moved=moved)
    write_canon(os.path.join(P["dir"], name), rep)
    rs.Ledger(P["events"]).add(kind="repair", report=name, refusal_sha256=refusal_sha, intervals_kept=T, head_step=rep["head_step"], windows_kept=len(wm), moved=[m["to"] for m in moved], at=rep["repaired"])
    out = dict(status="repaired", id=R.cid, report=os.path.join(P["dir"], name), intervals_kept=T, head_step=rep["head_step"], windows_kept=len(wm), moved=moved); print(json.dumps(out, indent=1)); return out


def record_main(case_path, out_dir=None, scratch_root=None):
    """One record to its end, from step 0 or from the committed set found on disk. A refused set leaves status "refused" and every file.
    A record with a publication journal is published (publish_final) and a published record is verified and returned
    (completed_publication); both compare the transaction with the case and sources of this call before anything else.
    A case may declare restart points (continuation.reexec_at; benchmark and fixture cases only, as continuation.keep_chain): absolute steps, and "final", at which
    the worker replaces itself by a new process with the same command line once the interval ending there is committed. The new process
    has the same process id, so the coordinator keeps sampling it, and it reads nothing but committed files."""
    out_dir = out_dir or ROOT_DIR; c = json.load(open(case_path)); cid = c["id"]; t_all = time.time(); reexec = tuple(str(x) for x in ((c.get("continuation") or {}).get("reexec_at") or ()))
    for d in ("results", "logs"):
        os.makedirs(os.path.join(out_dir, d), exist_ok=True)
    res_path = os.path.join(out_dir, "results", cid + ".json"); log_path = os.path.join(out_dir, "logs", cid + ".progress"); R = None
    def log(msg):
        with open(log_path, "a") as fh:
            fh.write(time.strftime("%H:%M:%S ") + msg + "\n")
    try:
        R = Run(case_path, out_dir, scratch_root)
        if os.path.exists(R.P["publish"]):                                      # the final stage of an earlier attempt was complete; only its publication remained
            out = publish_final(R); log(f"{cid} publication completed")
        elif published(R):                                                      # the publication was completed by an earlier call: verified and returned, neither repeated nor integrated again
            out = completed_publication(R); log(f"{cid} already published: the accepted result is returned")
        else:
            R.open(); log(f"{cid} opened at step {R.st['step']} of {R.L['n_total']} ({len(R.segs)} intervals committed, attempt {R.restarts + 1})"); more = True; start = R.st["step"]
            def again(where):
                log(f"{cid} new process at {where}"); sys.stdout.flush(); sys.stderr.flush(); os.execv(sys.executable, [sys.executable] + sys.argv)
            while more:
                more = R.advance(); log(f"{cid} {R.st['step'] * R.L['dt']:.0f}/{R.c['onset']['t_total']:.0f} s, {time.time() - t_all:.0f} s wall, rss {td.current_rss_gb():.1f} GB")
                if more and str(R.st["step"]) in reexec and R.st["step"] != start:
                    again(f"step {R.st['step']}")
            if "final" in reexec and start < R.L["n_total"]:
                again("the final stage")
            out = finalize(R, t_all); log(f"{cid} {out['status']}")
    except Refused as e:
        out = dict(status="refused", id=cid, error=str(e), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(), scratch_kept=paths(scratch_root or SCRATCH, cid)["dir"])
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(), scratch_kept=paths(scratch_root or SCRATCH, cid)["dir"])
    if out.get("status") != "ok":                                               # an accepted result is published by the final stage itself
        try:
            held = os.path.exists(res_path) and json.load(open(res_path)).get("status") == "ok"
        except Exception:
            held = False
        if not held:                                                            # a later call never replaces the result of a published record
            with open(res_path + ".tmp", "w") as fh:
                json.dump(out, fh, indent=1, default=_jd)
            os.replace(res_path + ".tmp", res_path)
    print(json.dumps({k: v for k, v in out.items() if k not in ("traceback",)}, default=str)[:4000]); return out


def verify_main(record_dir):
    """Read-only verification of a record's committed set against its own genesis file."""
    P = paths(os.path.dirname(os.path.abspath(record_dir)), os.path.basename(os.path.abspath(record_dir))); G_ = json.loads(open(P["genesis"], "rb").read()); L, pr = layout(G_["case"])
    segs, pr2 = verify_chain(P, G_, L, deep=True) if L else ([], []); pr2 = pr2 + (verify_derived(P, G_, L, segs)[1] if L and not pr2 else [])
    out = dict(id=G_["id"], segments=len(segs), planned=len(L["plan"]) if L else None, head=(segs[-1]["name"] if segs else None), head_manifest_sha256=(segs[-1]["manifest_sha256"] if segs else None), problems=pr + pr2,
               work_entries=sorted(os.listdir(P["work"])) if os.path.isdir(P["work"]) else [], quarantine_entries=sorted(os.listdir(P["quarantine"])) if os.path.isdir(P["quarantine"]) else [])
    print(json.dumps(out, indent=1)); return out


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "record":
        return 0 if record_main(argv[2], *(argv[3:5]))["status"] == "ok" else 1
    if cmd == "verify":
        return 0 if not verify_main(argv[2])["problems"] else 1
    if cmd == "repair" and len(argv) == 6:
        return 0 if repair_main(argv[2], argv[3], argv[4], argv[5])["status"] == "repaired" else 1
    raise SystemExit(__doc__)
