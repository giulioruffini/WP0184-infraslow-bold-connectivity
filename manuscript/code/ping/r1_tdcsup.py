"""PING+ upper tonic state U at target 25, the closing-edge control: a baseline U with the target's tonic input set from initialization to
p_U = I_H,upper - g x 2.2 mV - C_ref, nominally 2.2 mV-equivalent below the upper Hopf point of the isolated target under the frozen
native mean input, and its -1.00 mV and +1.00 mV arms (U-1, U+1), each from both accepted initial conditions, with the all-parcel
demodulation retained, the spectra of all parcels and the upper-carrier demodulation of the target retained and, on the baselines, the
exact stage inputs of the target. Specification: Kaiti's notes/2026-11-28_kaiti_tdcs_state/closing_regime.md (e2e2864), which governs;
REPLAY_PROTOCOL.md for the stage inputs; notes/2026-11-28_kaiti_tdcsdeep_review/production_release.md for what a release needs.
Worker driver. Prepared, not released. This file is derived from r1_tdcsdeep.py (4504818f...), the worker driver of the deep tonic
state; the patch saved in the block folder lists every difference.

Frozen sources, imported and never edited: the accepted driver r1_tdcs.py (bc0c9ba, sha256 89b53322...) with its numerical functions,
record worker, witnesses and acceptance, and the worker driver r1_tdcsdose.py of release 3b3cfe4 (15759e4f...) with its physical gate
and archive-based acceptance. The sources of the extension 0cbd518, of the bracket block and of the deep tonic state are not imported;
they are held at their hashes. Target 25 is the accepted constant r1_tdcs.TARGET and is never assigned.

Three phases, each a block folder with its own checks, fixture, queue, manifest, ledger and release, because an arm needs the archive
of its baseline before its queue can be written:
    base   notes/2026-11-28_klaus_tdcsup/base   U: arm "native" (no field) with the tonic state, referenced to the block-N native of its
                                                 initial condition, so that its fixed normalization is the original native mean drive
    neg    notes/2026-11-28_klaus_tdcsup/neg    U-1: arm "neg100" (-1.00 mV, accepted onset) with the same tonic state, referenced to the
                                                 accepted U baseline of its initial condition, which supplies its normalization
    pos    notes/2026-11-28_klaus_tdcsup/pos    U+1: arm "pos100" (+1.00 mV, accepted onset), likewise; in both arm phases the baselines'
                                                 archives, cases and sidecars enter the worker pins

Decisions held as named constants: PHASE_ARMS (two arm phases with one arm each), F_UPPER_HZ (center of the upper-carrier demodulation;
its passband is that of the production FIR pair), SPEC_SEG_S, SPEC_STORE_HZ, LINE_BANDS, LINE_HALF_HZ, PROM_EXCLUDE_HZ and PROM_MIN (the
spectra and the applicability rule), RETAIN_STAGE (the phases that retain exact stage inputs), CONJ_TOL (the tolerances of the conjugacy
witness, which is measured at the equivalent offset of U), ONSET_SCHED (the accepted onset and scoring schedule), DISTANCE_MV.

Case-driven arguments. The tonic state is declared in the case, inside the accepted variation key "field": field.tonic = tonic_decl().
The worker computes the state itself (tonic_state): g = a3 / (A3 J3) from the kernel constants a3 = sampler_nb._a1[2], A3 = _A1[2],
J3 = _C1[2]; I_H,upper, C_ref and the native tonic input of the target from the pinned isolated-parcel reference REFERENCE, whose hash
is a worker pin; p_U = I_H,upper - g DISTANCE_MV - C_ref; the increment dp = p_U - p_native; the equivalent offset dp / g. It refuses a
case whose declared values differ, a native input that differs from the pinned one, and a sum p_native + dp that is not p_U bitwise.
No module global of a frozen file carries the tonic state or the target.

Runtime configuration, by assignment to r1_tdcs module globals before any case is built or record is run (configure(), in the style of
r1_tdcsdose): ARMS gains "neg100" (-1.00 mV) and "pos100" (+1.00 mV; "native" is the accepted arm, unchanged); BLOCK "tdcsup" and
PREFIX "tdcsupU" (record ids s3b_tdcsupUnative_*, s3b_tdcsupUneg100_* and s3b_tdcsupUpos100_*); OUT, SCRATCH and the fixture folders;
SPEC and SPEC_NOTES; pins (those of r1_tdcsdose plus this driver and the pinned reference; in the arm phases plus the accepted U
baselines).

Adapters, in the record worker processes only:
    install_tonic      r1_tdcs.branch_setup is wrapped: the wrapper calls it unchanged (initial state, chart and native input verified
                       against the case hashes) and returns its result with the target's entry of the tonic vector raised by dp when the
                       case declares the tonic state. Dynamics and observation receive that one vector, as in the frozen worker. It also
                       compares the tonic state of the case with that of its reference, which the frozen reference check does not read.
    install_capture    r1_q2natc.demod_stream is wrapped for the all-parcel export (the adapter of the bracket block, textually unchanged)
    install_spectra    r1_q2natc.demod_stream is wrapped once more: after the production demodulation has returned, unchanged, the same
                       readers of the raw rate and of C = G W y give the Welch densities of all parcels in the scoring windows (welch_psd)
                       and the demodulation of the target at F_UPPER_HZ (demod_rows, the arithmetic of demod_stream with the carrier
                       frequency as an argument); the same call at the production 40.8 Hz must reproduce the target rows of the
                       production demodulation, which ties the new function to the frozen one in every record
    install_stage      r1_tdcs.chunk_tdcs is wrapped. All phases: the wrapper hashes the full neural and filter state of all parcels at
                       the start and at every chunk end of the shadow interval (paired shadow identity of U and its arms). Phases of
                       RETAIN_STAGE: it calls chunk_tdcs_ret, which is chunk_tdcs with five added statements that copy the kernel's own
                       row sum v[target] after each of the four RK4 stages and after the step, and it keeps the target's closed-loop
                       rate, filtered rate, filtered incoming input and chunk-end states. Other phases: it calls the frozen kernel.
    install_retention  r1_store.retire runs behind the physical gate of r1_tdcsdose, then write_export, then write_spectra, then (phases
                       of RETAIN_STAGE) write_stage: the target is replayed alone from its recorded initial state with the retained
                       inputs (replay_chunk, the arithmetic of the kernel for one node) and must reproduce bitwise its rate at every
                       step, its filtered rate and filtered incoming input at every stored sample and its state and filter states at
                       every chunk end; the final states and the window statistics of the rate must equal the archive; then
                       stage/<id>.npz is written, read back, hashed and described in stage/<id>.json. A failed check raises: the record
                       fails and its scratch is kept.
The plain commands run the worker with the tonic wrapper and the physical gate only (frozen chunk kernel, no capture, no export, no
spectra, no stage file); the fixture uses them to show that the adapters leave every archived array bitwise unchanged.

    ../.venv/bin/python r1_tdcsup.py check [base|neg|pos] | fixture [base|neg|pos]
    ../.venv/bin/python r1_tdcsup.py record <case> | record_fixture <case> <dir> <pins-phase> | record_fixture_plain <case> <dir> <pins-phase>
                                            | record_fixture_forced <case> <dir> <pins-phase>
"""
import sys
if __name__ == "__main__":                                                      # run under the module's own name: the kernels of this file and their cache then have one identity in
    import r1_tdcsup as _me                                                     # every process (worker, launcher, checks), and no cached kernel can import a second copy mid-run
    sys.exit(_me.main(sys.argv))
import ast, difflib, glob, hashlib, inspect, json, os, re, threading, time, types
import numpy as np
from numba import njit
from scipy.signal import get_window

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_tdcsdose as dd                                                        # frozen; its import assigns the dose-sweep block to r1_tdcs, configure() reassigns
import nodes, sampler_nb as sn, network_compare as nk, noise_compare as nc, r1_core as rc, r1_observe as ro, r1_stage3 as s3, r1_stage3b as s3b, r1_store as rs, r1_q2natc as qn, r1_q2fast as fq
td = dd.td
_stage_t = td._stage_t; _tgt_hp = td._tgt_hp; _rhs1_field = td._rhs1_field; _coupling = td._coupling; _ramp = td._ramp   # the kernel functions of the frozen driver

FROZEN = {"manuscript/code/ping/r1_tdcs.py": "89b53322263f29fd329474bda9824aec318a22c06568f9a00f16e272d4181c3b",
          "manuscript/code/ping/r1_tdcsdose.py": "15759e4f763347b368ebae69c429ffaa7f615189f93f5f4064dfac13f0fcc593",
          "manuscript/code/ping/r1_tdcsdose_run.py": "0a87671de5de906761c4761273c43d6afcd6411739e2351b08d21836d383fcff",
          "manuscript/code/ping/r1_tdcsdose_report.py": "0ad6efe834a101885caa246a34a74116a194ce15ad1364051b4a00b2ed96c9c1",
          "manuscript/code/ping/r1_tdcs_report.py": "7c5efece4a5b44bf1e604210242c18e43d220f50dc9c37f16726bbfb725ea51a",
          "manuscript/code/ping/r1_tdcsext.py": "5610db5a2893de1598927af748eb31468e58305aad21a22a2669ee4ba57a7b16",      # not imported
          "manuscript/code/ping/r1_tdcsext_run.py": "2e6fdf933a806ce8c541a876ecab68820ee8af9ce340234170d115f28bf252e5",
          "manuscript/code/ping/r1_tdcsext_report.py": "635fe24e36968b9923a580406b4c9164fef0d7b5b2c841fa5c31ab48e9c14330",
          "manuscript/code/ping/r1_tdcsbrk.py": "0da9a4cd44efe526598f3de8454d33eb93dc66ad155acad214047122f92fcb77",      # not imported; its export adapter is copied
          "manuscript/code/ping/r1_tdcsbrk_run.py": "17321efbe7d11942958677368564a61ec9858ebcaf15764dede0b3af6da40456",
          "manuscript/code/ping/r1_tdcsbrk_report.py": "c6cf569eb70b65ec0ad3f1b9c5754ba73dd8efecc5f203aa4a55a4f8c7191cb0",
          "manuscript/code/ping/r1_tdcsdeep.py": "4504818f23a9ca427dae732bc7a32d443cc540b09235897b41dd8fbc7b0a00e4",     # not imported; this file is derived from it
          "manuscript/code/ping/r1_tdcsdeep_run.py": "6f7198b3a96541cd009d4a585ba141e6c9745931a18f04622bebf308eafe420a",
          "manuscript/code/ping/r1_tdcsdeep_report.py": "c321532dda29fbb96b5bf2628ae73f02147afeec68e80bbee2182a1755452f87"}
ACCEPTED = dict(release="3b3cfe4", folder="notes/2026-11-27_klaus_tdcsdose", manifest="notes/2026-11-27_klaus_tdcsdose/manifest.json", checks="notes/2026-11-27_klaus_tdcsdose/checks.json",
                case="notes/2026-11-27_klaus_tdcsdose/cases/s3b_tdcsdosepol100_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.json")
REFERENCE = dict(file="notes/2026-11-28_klaus_tdcs_state/local_cycles.json", sha256="3f75a4da2bdf6b2eec22e9b4e0f46696d1f7e6a2c72709279ef83d97196853d9",
                 keys=dict(I_H_upper_per_s="hopf_inputs_per_s[1]", C_ref_per_s="native_target.mean_incoming_per_s", p_native_per_s="native_target.tonic_input_per_s"))   # the isolated-parcel reference of the tonic rule
DISTANCE_MV = 2.2                                                                # nominal distance of U below the upper Hopf point of the isolated target, mV-equivalent (specification)
ICS = (1402, 1401); PHASE_ARMS = dict(base=("native",), neg=("neg100",), pos=("pos100",)); PHASES = tuple(PHASE_ARMS); U_OF = dict(native=0.0, neg100=-1.0, pos100=1.0)
STATE_OF = dict(native="U", neg100="U_minus1", pos100="U_plus1"); ARM_PHASES = tuple(p_ for p_ in PHASES if p_ != "base"); ARMS_ALL = tuple(a_ for p_ in ARM_PHASES for a_ in PHASE_ARMS[p_])
RETAIN_STAGE = ("base",)                                                         # phases whose records retain the exact stage inputs of the target
ONSET_SCHED = None                                                               # None: the accepted schedule of the native case (no field to 400 s, cosine ramp to 600 s, 3000 s, windows [1000, 2000) s and [2000, 3000) s)
F_UPPER_HZ = 74.0; UPPER_PASS_HZ = (F_UPPER_HZ - qn.PASS_HZ, F_UPPER_HZ + qn.PASS_HZ); UPPER_NODES = (td.TARGET,)   # upper-carrier demodulation: center, unattenuated passband of the production FIR pair, parcels
SPEC_SEG_S = 8.0; SPEC_STORE_HZ = (10.0, 130.0); LINE_BANDS = dict(lower=(35.0, 48.0), upper=(65.0, 80.0)); LINE_HALF_HZ = 0.5; PROM_EXCLUDE_HZ = 1.0; PROM_MIN = 10.0
INPUT_PASS_HZ = UPPER_PASS_HZ; INPUT_PROM_MIN = 10.0                               # the phase of the incoming input at the upper carrier is read only where its own upper line lies in this passband with at least this prominence
FROZEN_BANDS = ((10.0, 25.0), (25.0, 60.0), (60.0, 120.0)); TIE_RTOL = 1e-12       # archived Welch bands inside the stored range; relative tolerance of the tie to the production demodulation
TONE = dict(mean=4.1, f_lower_hz=41.3, amp_lower=0.2, f_upper_hz=73.6, amp_upper=0.3, slow_hz=0.05, slow_factor=100.0, seconds=200.0,
            f_tol_bins=1.0, power_rtol=0.01, leak_max=1e-6, demod_f_tol_hz=1e-3, demod_amp_rtol=1e-3)   # the tone and leakage test of the spectral functions and its thresholds
CONJ_TOL = dict(rhs_rel=1e-12, rate_abs=1e-12, state_abs=1e-8, rate_trajectory_abs=1e-10, untranslated_min=1e-6)   # conjugacy witness at the equivalent offset of U: tolerances declared after measurement there
BLOCK = "tdcsup"; PREFIX_U = "tdcsupU"; PREFIX_N = "tdcsupN"; ROOT_DIR = os.path.join(rc.NOTES, "2026-11-28_klaus_tdcsup"); OUT = {p_: os.path.join(ROOT_DIR, p_) for p_ in PHASES}
SCRATCH = os.path.join(rc.SCRATCH, "fit_tdcsup"); FIX_DIR = os.path.join(rc.SCRATCH, "fixture_tdcsup"); FIX_SCRATCH = os.path.join(rc.SCRATCH, "fit_tdcsup_fixture"); FORCED_SCRATCH = os.path.join(rc.SCRATCH, "fit_tdcsup_forced")
SPEC = "e2e2864"; SPEC_NOTES = ["notes/2026-11-28_kaiti_tdcs_state/closing_regime.md", "notes/2026-11-28_kaiti_tdcs_state/REPLAY_PROTOCOL.md", "notes/2026-11-28_kaiti_tdcsdeep_review/production_release.md",
                                 "notes/2026-11-28_klaus_tdcs_closing/README.md"]
EXPORT_KEYS = ("a", "c", "s", "sC", "t", "hA", "hB", "mean_r", "mean_C")         # the keys of the block-N files notes/2026-10-22_klaus_natc/demod/*.npz
SPEC_KEYS = ("f", "psd_r", "psd_C", "nseg", "t", "aU", "cU", "mean_r", "mean_C")
STAGE_KEYS = ("v", "v_init", "chunks", "x_init", "fst_init", "fc_init", "x_end", "fst_end", "fc_end", "par_t", "u_t", "coef", "consts")
ALLOWED_VS_ACCEPTED = {"id", "variant", "variant_desc", "id_prefix", "block", "release", "spec", "spec_notes", "filter.arm", "field.u_mv", "field.tonic", "demod"}
ALLOWED_REFERENCE = {"native_reference.id", "native_reference.archive", "native_reference.npz_sha256", "native_reference.case_sha256", "native_reference.rule"}   # arm phases only: the U baseline replaces the block-N native
PASSBAND_HZ = (qn.F0_HZ - qn.PASS_HZ, qn.F0_HZ + qn.PASS_HZ)                     # carriers the 40.8-Hz demodulation passes unattenuated
RET_RE = re.compile(r"^\s+ret\[jstep, ([0-4])\] = v\[tgt\]\s+# retained: .*$")
_PATCH = threading.Lock(); _PINS_PHASE = "base"; _td_branch_setup = td.branch_setup; _td_chunk = td.chunk_tdcs; _qn_demod = qn.demod_stream; _TONIC = {}
_IDX = {name: i for i, name in enumerate(inspect.signature(_td_chunk.py_func).parameters)}   # positions of the frozen kernel's arguments


def base_reference(ic, root=None, sched=None):
    """The accepted U baseline of an initial condition as the reference of its arms: result status ok, archive hash equal across file,
    result and sidecar, and the case file equal to the archived case (the rule of r1_tdcs.reference)."""
    d = root or OUT["base"]; cid = [c["id"] for c in up_cases("base", sched, ics=(ic,))][0]
    cp = os.path.join(d, "cases", cid + ".json"); ap = os.path.join(d, "records", cid + ".npz"); rp = os.path.join(d, "results", cid + ".json")
    res = json.load(open(rp)); side = json.load(open(ap[:-4] + ".json")); h = rc.sha(ap); case = json.load(open(cp))
    if res.get("status") != "ok" or h != res.get("npz_sha256") or h != side.get("npz_sha256", h):
        raise RuntimeError(f"U baseline not accepted or its hash differs: {cid}")
    if json.dumps(side["meta"]["case"], sort_keys=True) != json.dumps(case, sort_keys=True):
        raise RuntimeError(f"U baseline case file differs from its archived case: {cid}")
    return dict(id=cid, archive=os.path.relpath(ap, rc.ROOT), npz_sha256=h, case_sha256=rc.sha(cp), sidecar_sha256=rc.sha(ap[:-4] + ".json"), branch="plus", realization=ic, self=False,
                rule="cn_mu = bold_mu (bold_status 0) of the U baseline of this initial condition: the upper tonic state without field supplies the reference and the mean-drive normalization of its arms")


def pins(phase=None):
    """Worker pins: those of r1_tdcsdose (every executed source of the accepted driver, the matched natives, that driver) plus this driver
    and the pinned isolated-parcel reference of the tonic rule; in the arm phases also the accepted U baselines (archive, case, sidecar),
    which are the references of the arms."""
    p = dd.pins(); p["manuscript/code/ping/r1_tdcsup.py"] = rc.sha(os.path.abspath(__file__)); p[REFERENCE["file"]] = rc.sha(os.path.join(rc.ROOT, REFERENCE["file"]))
    if (phase or _PINS_PHASE) != "base":
        for ic in ICS:
            ref = base_reference(ic); p[ref["archive"]] = ref["npz_sha256"]; p[ref["archive"][:-4] + ".json"] = ref["sidecar_sha256"]
            p[os.path.relpath(os.path.join(OUT["base"], "cases", ref["id"] + ".json"), rc.ROOT)] = ref["case_sha256"]
    return p


def frozen_hashes():
    return {f: rc.sha(os.path.join(rc.ROOT, f)) for f in FROZEN}


def arm_desc(arm):
    return dict(u_mv=U_OF[arm], hp=False, desc=f"upper tonic state U: target pyramidal somatic offset {U_OF[arm]:+.2f} mV inside the P2 sigmoid, gradual onset, applied from the tonic baseline U")


def configure(phase="base"):
    global _PINS_PHASE
    for arm in ARMS_ALL:
        if arm in td.ARMS and td.ARMS[arm] != arm_desc(arm):
            raise RuntimeError(f"arm {arm} is already defined differently")
        td.ARMS[arm] = arm_desc(arm)
    _PINS_PHASE = phase
    td.BLOCK = BLOCK; td.PREFIX = PREFIX_U; td.OUT = OUT[phase]; td.SCRATCH = SCRATCH; td.FIX_DIR = FIX_DIR; td.FIX_SCRATCH = FIX_SCRATCH
    td.SPEC = SPEC; td.SPEC_NOTES = list(SPEC_NOTES); td.pins = pins


configure()


# ------------------------------------------------------------------ tonic state and cases ---------------------------------------------
def tonic_state():
    """The tonic state U in full precision, from the kernel constants and the pinned isolated-parcel reference, which must have its
    pinned hash: g = a3 / (A3 J3); p_U = I_H,upper - g DISTANCE_MV - C_ref; dp = p_U - p_native, the increment over the native tonic
    input of the target; mv_equivalent = dp / g, the offset that dp equals in the neural plateau identity. Computed once per process."""
    if not _TONIC:
        path = os.path.join(rc.ROOT, REFERENCE["file"])
        if rc.sha(path) != REFERENCE["sha256"]:
            raise RuntimeError("the isolated-parcel reference of the tonic rule differs from its pinned hash")
        L = json.load(open(path)); a3, A3, J3 = float(sn._a1[2]), float(sn._A1[2]), float(sn._C1[2]); g = a3 / (A3 * J3)
        ih = float(L["hopf_inputs_per_s"][1]); cref = float(L["native_target"]["mean_incoming_per_s"]); pn = float(L["native_target"]["tonic_input_per_s"]); pu = ih - g * DISTANCE_MV - cref; dp = pu - pn
        _TONIC.update(g_per_mv=g, I_H_upper_per_s=ih, C_ref_per_s=cref, p_native_per_s=pn, distance_mv=DISTANCE_MV, p_u_per_s=pu, dp_per_s=dp, mv_equivalent=dp / g, constants=dict(a3=a3, A3=A3, J3=J3),
                      reference_gain_per_mv=float(L["input_shift_per_mv"]))
    return dict(_TONIC)


def tonic_dp():
    """Tonic increment of U over the native tonic input of the target, dp = p_U - p_native (tonic_state)."""
    return tonic_state()["dp_per_s"]


def tonic_decl():
    """Declared tonic state of a case (key field.tonic)."""
    ts = tonic_state()
    return dict(target=td.TARGET, label=td.TARGET_LABEL, state="U", p_u_per_s=ts["p_u_per_s"], dp_per_s=ts["dp_per_s"], mv_equivalent=ts["mv_equivalent"], distance_mv=DISTANCE_MV,
                rule="p_U = I_H,upper - g x 2.2 mV - C_ref, with g = a3 / (A3 J3) from the kernel constants a3 = sampler_nb._a1[2], A3 = sampler_nb._A1[2], J3 = sampler_nb._C1[2] and with I_H,upper and C_ref from the "
                     "pinned isolated-parcel reference; dp = p_U - p_native is the increment over the native tonic input of the target and mv_equivalent = dp / g; the worker computes the three values and refuses "
                     "another declared value",
                reference=dict(file=REFERENCE["file"], sha256=REFERENCE["sha256"], keys=REFERENCE["keys"], I_H_upper_per_s=ts["I_H_upper_per_s"], C_ref_per_s=ts["C_ref_per_s"], p_native_per_s=ts["p_native_per_s"], g_per_mv=ts["g_per_mv"]),
                constants=ts["constants"],
                meaning="a high-drive model operating point of the target, one value for both initial conditions; mv_equivalent is the offset that the increment equals in the neural plateau identity, not a stimulation "
                        "dose and not an empirical fit; the nominal distance refers to the isolated target under the frozen native mean input and does not locate a bifurcation of the coupled network",
                site="added to the target's entry of the tonic input vector; every other parcel input and the coupling compensation mean are unchanged",
                start="present from initialization (t = 0); the accepted full neural initial vector of the initial condition is used unchanged, with no translated start",
                observation="the tonic vector enters the BOLD drive X = 270 r_f + p + C_f, so the mean drive of the target contains the increment",
                chart="the modal projection and its diagnostics keep the chart of the native input (labeled diagnostic of the unpolarized, unshifted chart)",
                case_hashes="x0_sha, chart_sha and p_sha remain those of the accepted native case: the worker verifies the native input against p_sha and then adds the increment")


def tonic_problems(ton):
    if not isinstance(ton, dict):
        return ["tonic declaration is not a mapping"]
    pr = []; ts = tonic_state()
    if ton.get("target") != td.TARGET or ton.get("label") != td.TARGET_LABEL:
        pr.append("tonic target differs from the accepted target")
    if ton.get("p_u_per_s") != ts["p_u_per_s"] or ton.get("dp_per_s") != ts["dp_per_s"] or ton.get("mv_equivalent") != ts["mv_equivalent"]:
        pr.append(f"tonic increment {ton.get('dp_per_s')!r} (tonic input {ton.get('p_u_per_s')!r}) differs from p_U - p_native = {ts['dp_per_s']!r} (p_U = {ts['p_u_per_s']!r})")
    if not pr and ton != json.loads(json.dumps(tonic_decl())):
        pr.append("tonic declaration differs from the declared state U")
    return pr


def phase_of(c):
    arm = c["filter"]["arm"]
    if arm not in U_OF or (c.get("field") or {}).get("tonic") is None:
        raise RuntimeError("not a case of the upper tonic block")
    return next(p_ for p_, arms in PHASE_ARMS.items() if arm in arms)


def reference_tonic_problems(c):
    """The tonic state of a case against its reference, which the frozen reference check does not read: a baseline is referenced to a
    record without tonic state, an arm to a record without field that declares the same tonic state."""
    nr = c["native_reference"]
    if nr.get("self"):
        return ["a record of the upper tonic block needs an archived reference"]
    sp = os.path.join(rc.ROOT, nr["archive"])[:-4] + ".json"
    if not os.path.exists(sp):
        return [f"reference sidecar missing: {nr['archive']}"]
    rt = (json.load(open(sp))["meta"]["case"].get("field") or {}).get("tonic"); want = None if phase_of(c) == "base" else c["field"]["tonic"]
    return [] if rt == want else [("the reference of a U baseline declares a tonic state" if want is None else "the reference of the arm does not declare the tonic state of the arm")]


def install_tonic(info=None):
    """Record worker processes and checks: r1_tdcs.branch_setup returns the tonic vector with the declared increment at the target."""
    def branch_setup_tonic(S, c):
        Bs = _td_branch_setup(S, c); ton = (c.get("field") or {}).get("tonic")
        if ton is None:
            return Bs
        pr = tonic_problems(ton) + reference_tonic_problems(c)
        if pr or c.get("branch") != "plus":
            raise RuntimeError("tonic state refused: " + "; ".join(pr or ["only the PING+ branch is prepared"]))
        ts = tonic_state(); p = np.array(Bs["p"], float); p_nat = float(p[td.TARGET]); dp = ts["dp_per_s"]; p[td.TARGET] = p_nat + dp
        if p_nat != ts["p_native_per_s"] or float(p[td.TARGET]) != ts["p_u_per_s"]:
            raise RuntimeError("tonic state refused: the native tonic input of the target differs from the pinned reference, or native input plus increment is not p_U")
        if info is not None:
            info.update(target=td.TARGET, p_target_native=p_nat, dp_per_s=dp, p_target=float(p[td.TARGET]), p_u_per_s=ts["p_u_per_s"], mv_equivalent=ts["mv_equivalent"],
                        others_unchanged=bool(np.array_equal(np.delete(p, td.TARGET), np.delete(np.asarray(Bs["p"], float), td.TARGET))), native_p_sha=s3.sha_arr(Bs["p"]), case_p_sha=c.get("p_sha"),
                        x0_sha=s3.sha_arr(Bs["x0"]), case_x0_sha=c.get("x0_sha"))
        return dict(Bs, p=p)
    td.branch_setup = branch_setup_tonic


def stage_decl():
    """Declared retention of the target's exact stage inputs (U baselines; key demod.stage_inputs)."""
    return dict(retain=True, file="stage/<id>.npz", sidecar="stage/<id>.json", target=td.TARGET, keys=list(STAGE_KEYS), protocol="notes/2026-11-28_kaiti_tdcs_state/REPLAY_PROTOCOL.md",
                content="v[k, 0..3]: the unscaled structural row sum sum_j W_tj y_j of the target at the four RK4 stages of step k; v[k, 4]: the same after the step, from which the observation filter takes "
                        "C = G v; every 0.25-ms step of the whole record from t = 0, onset included; v_init the row sum at the initial state, from which the incoming-input filter is initialized",
                operation_order="the kernel adds gain * G * v / ts to the port derivative after the local right-hand side divided by ts; the stored value is the kernel's own v[target], copied after each stage",
                identity="before scratch is retired the target is replayed alone from its recorded initial state, tonic input and field protocol with these inputs and must reproduce bitwise its rate at every "
                         "step, its filtered rate and filtered incoming input at every stored sample, and its state and filter states at every chunk end; the final states and the window statistics of the "
                         "rate must equal the archive",
                physical_signal="the physical incoming signal is G v[k, 4], the product the kernel forms; it is not stored separately")


def spectra_decl():
    """Declared spectral retention of a case (key demod.spectra): the frozen bands and the applicability rule of the upper-carrier statistics."""
    return dict(retain=True, file="spec/<id>.npz", sidecar="spec/<id>.json", keys=list(SPEC_KEYS),
                psd=dict(signals="psd_r: raw rate of all 82 parcels; psd_C: their incoming input C = G W y", windows="the scoring windows of the case", segment_s=SPEC_SEG_S, overlap=0.5, window="hann",
                         detrend="segment mean removed", scaling="one-sided density, signal units squared per Hz", stored_hz=list(SPEC_STORE_HZ), bin_hz=1.0 / SPEC_SEG_S),
                lines=dict(bands_hz={k: list(v) for k, v in LINE_BANDS.items()}, frequency="largest bin of the band, parabolic interpolation of the log density", line_power_half_width_hz=LINE_HALF_HZ,
                           prominence=f"peak density over the median density of the band outside +-{PROM_EXCLUDE_HZ:g} Hz of the peak bin", archived_bands_hz=[list(b) for b in FROZEN_BANDS]),
                upper_carrier=dict(f0_hz=F_UPPER_HZ, passband_hz=list(UPPER_PASS_HZ), stop_hz=[F_UPPER_HZ - qn.STOP_HZ, F_UPPER_HZ + qn.STOP_HZ], nodes=list(UPPER_NODES), rate_hz=qn.FS / (qn.D1 * qn.D2),
                                   signals="aU = 2 LP[(r - <r>) exp(-i 2 pi f0 t)] of the target's raw rate and cU the same of its incoming input C = G W y, with the production FIR pair on the lattice of the "
                                           "40.8-Hz export; t the centre times in absolute seconds, mean_r and mean_C the retained-record means",
                                   statistics="per guarded window of the carrier statistics: envelope mean and coefficient of variation, the r1_slcal.carrier_stats frequency referred to f0, phase slips, and the "
                                              "locking of the rate to the incoming input (mean unit phasor of aU conj(cU))",
                                   tie=f"the same function at {qn.F0_HZ} Hz must reproduce the target rows of the production demodulation within {TIE_RTOL:g} in relative terms before scratch is retired"),
                applicability=dict(rule=f"the upper-carrier statistics of the rate in a window are read only where the largest line of the target's rate spectrum in the upper band lies inside the passband with "
                                        f"prominence at least {PROM_MIN:g}; otherwise the window is labeled 'no upper line in the passband', its upper-carrier statistics are unavailable and only the spectra are read",
                                   prominence_min=PROM_MIN, passband_hz=list(UPPER_PASS_HZ),
                                   input=dict(rule=f"the phase of the incoming input at the upper carrier is read only where the largest line of the target's incoming-input spectrum in the upper band lies inside its "
                                                   f"passband with prominence at least {INPUT_PROM_MIN:g} and the demodulate of the incoming input is reliable by the production carrier rule: finite samples, a positive "
                                                   f"median amplitude, a nonzero summed increment and fewer than {td.sl.AMP_RULE:.0%} of samples below a tenth of the median amplitude",
                                              prominence_min=INPUT_PROM_MIN, passband_hz=list(INPUT_PASS_HZ), low_amplitude_fraction_max=td.sl.AMP_RULE),
                                   locking="the locking of the rate to the incoming input is reported only where the rule of the rate and the rule of the input both hold; otherwise it is unassessed. It is a "
                                           "phase-consistency statistic of two demodulates and does not establish forcing",
                                   validity="a statistic that the production carrier rule leaves undefined (nonfinite samples, zero median amplitude or zero summed increment) is unavailable; an unavailable "
                                            "statistic and an absent upper line are outcomes of the record and do not fail it"),
                legacy="the 40.8-Hz envelope, its carrier statistics and the 25-60 Hz screen are computed and stored unchanged as legacy quantities; in the upper state they describe the response near 41 Hz and "
                       "cannot diagnose the loss of the upper cycle. A line of the target at the frequency of an incoming line may be forced; agreement of frequencies does not establish forcing, and it does not "
                       "establish autonomy. The frozen regime-review screen keeps its thresholds and forbids pooling where it is set",
                frozen="bands, segment length, passband and applicability rule are fixed in the worker driver before any production outcome")


def export_decl(phase="base"):
    """Declared retention metadata of a case (key demod): what the worker keeps beside the archive before scratch is retired."""
    d = dict(export=True, file="demod/<id>.npz", sidecar="demod/<id>.json", keys=list(EXPORT_KEYS), nodes="all 82 parcels", rate_hz=qn.FS / (qn.D1 * qn.D2), f0_hz=qn.F0_HZ,
             signals="a = 2 LP[(r - <r>) exp(-i 2 pi f0 t)] of the raw sender rate, c the same of C = G W y, s = LP[r - <r>], sC = LP[C - <C>]: the arrays r1_tdcs.carrier_diag computes "
                     "with r1_q2natc.demod_stream (production FIR), kept unchanged; t the centre times in absolute seconds, mean_r and mean_C the retained-record means, hA and hB the FIR taps",
             windows="the whole retained record at the production cadence; the guarded diagnostic windows of the carrier statistics (carrier.diag_windows_abs) are not the primary power windows",
             gate="written under a temporary name, read back and verified between the physical gate and scratch retirement, then renamed; its SHA-256 and the archive hash are bound in the sidecar, "
                  "the result and the ledger",
             shadow_state="SHA-256 chain over the full neural state and both observation filter states of all parcels at the start and at every chunk end of the shadow interval, recorded by the worker; "
                          "an arm must carry the value of its baseline",
             spectra=spectra_decl())
    if phase in RETAIN_STAGE:
        d["stage_inputs"] = stage_decl()
    return d


def up_cases(phase, sched=None, nrefs=None, ics=ICS):
    """r1_tdcs.tdcs_cases per initial condition for the arms of the phase, each with the declared tonic state and retention metadata. Base:
    the matched block-N native is the reference (default of tdcs_cases). Arm phases: nrefs must give the U baseline of each initial
    condition. sched: a compressed schedule (fixture); otherwise ONSET_SCHED."""
    out = []; sched = ONSET_SCHED if sched is None else sched
    for ic in ics:
        for c in td.tdcs_cases(sched, arms=PHASE_ARMS[phase], which=[("plus", ic)], nrefs=nrefs):
            c["field"]["tonic"] = tonic_decl(); c["demod"] = export_decl(phase); out.append(c)
    return out


def reference_entry(ref):
    return {k: ref[k] for k in ("id", "archive", "npz_sha256", "case_sha256", "branch", "realization", "self", "rule")}


def arm_cases(phase, sched=None, ics=ICS, root=None):
    """The cases of an arm phase, referenced to the accepted U baselines of the base folder (root: another folder holding them, for the fixture)."""
    out = []
    for ic in ics:
        out += up_cases(phase, sched, nrefs={("plus", ic): reference_entry(base_reference(ic, root, sched))}, ics=(ic,))
    return out


def phase_cases(phase):
    return up_cases("base") if phase == "base" else arm_cases(phase)


def fixture_native_case(ic):
    """Fixture only: this worker's record without tonic state and without field on the compressed schedule, under its own normalization.
    It stands in for the accepted block-N native as the reference of the fixture U baseline; its id carries the prefix tdcsupN."""
    td.PREFIX = PREFIX_N
    try:
        c = td.tdcs_cases(td.FIX_SCHED, arms=("native",), which=[("plus", ic)], nrefs={("plus", ic): dict(self=True, rule="fixture: own normalization (cn witness)")})[0]
    finally:
        td.PREFIX = PREFIX_U
    return c


# ------------------------------------------------------------------ diagnostic export (r1_tdcsbrk.py, textually unchanged) ----------------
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


def export_block_unchanged():
    """The five functions of the export adapter against their source in the frozen r1_tdcsbrk.py (read as text, not imported)."""
    path = os.path.join(rc.ROOT, "manuscript/code/ping/r1_tdcsbrk.py"); src = open(path).read(); tree = ast.parse(src); rows = {}
    for nm in ("export_paths", "recompute_compact", "export_problems", "write_export", "install_capture"):
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == nm); rows[nm] = bool(ast.get_source_segment(src, node) == inspect.getsource(globals()[nm]).rstrip("\n"))
    return dict(source="manuscript/code/ping/r1_tdcsbrk.py", sha256=rc.sha(path), functions=rows, pass_=bool(all(rows.values()) and rc.sha(path) == FROZEN["manuscript/code/ping/r1_tdcsbrk.py"]))


# ------------------------------------------------------------------ spectra and upper-carrier demodulation -------------------------------
def _js(o):
    """JSON form of a nested result: arrays as lists, numpy scalars as Python numbers, a nonfinite number as None."""
    if isinstance(o, dict):
        return {str(k): _js(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_js(v) for v in o]
    if isinstance(o, np.ndarray):
        return _js(o.tolist())
    if isinstance(o, (bool, np.bool_)):
        return bool(o)
    if isinstance(o, (int, np.integer)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if np.isfinite(o) else None
    return o


def rel_dev(x, y):
    """Largest absolute difference of two arrays over the largest magnitude of either: zero for equal arrays, identically zero ones
    included, without a division; nonfinite when a value is nonfinite."""
    if np.array_equal(x, y):
        return 0.0
    return float(np.max(np.abs(x - y)) / max(float(np.max(np.abs(x))), float(np.max(np.abs(y)))))


def spec_layout(windows, n, dt):
    """Per scoring window (seconds of the retained record; sample k at (k + 1) dt, the convention of r1_q2fast.welch_layout): the starts
    of the Hann segments of SPEC_SEG_S with 50% overlap."""
    nseg = rc.steps(SPEC_SEG_S, dt); hop = nseg // 2; t = ro.times(n, dt); out = []
    for lo, hi in windows:
        idx = np.flatnonzero(ro.mask(t, lo, hi)); out.append(np.arange(int(idx[0]), int(idx[-1]) + 2 - nseg, hop))
    return nseg, out


def welch_psd(get, starts, nseg, dt, chunk_segments=8):
    """One-sided Welch density of every row of get(i0, i1) -> float64 (N, i1 - i0): Hann segments at the given starts, the mean of each
    segment removed, averaged over the segments. Returns the frequencies inside SPEC_STORE_HZ and the density there (N, bins)."""
    win = get_window("hann", nseg); f = np.fft.rfftfreq(nseg, dt); sel = (f >= SPEC_STORE_HZ[0] - 1e-9) & (f <= SPEC_STORE_HZ[1] + 1e-9); scale = 2.0 * dt / float(np.sum(win ** 2)); P = None
    if not (0.0 < SPEC_STORE_HZ[0] and SPEC_STORE_HZ[1] < 0.5 / dt and starts.size):
        raise ValueError("stored band must lie strictly between zero and the Nyquist frequency, and a window must hold a segment")
    for b0 in range(0, starts.size, chunk_segments):
        sb = starts[b0:b0 + chunk_segments]; i0 = int(sb[0]); Y = get(i0, int(sb[-1]) + nseg)
        for s0 in sb:
            x = Y[:, s0 - i0:s0 - i0 + nseg]; x = x - x.mean(1, keepdims=True); p_ = np.abs(np.fft.rfft(x * win, axis=1)[:, sel]) ** 2; P = p_ if P is None else P + p_
    return f[sel], P * (scale / starts.size)


def demod_rows(get_r, get_C, n, t_of, hA, hB, rows, f0s, chunk_out=20_000):
    """r1_q2natc.demod_stream for the parcels rows and the carrier frequencies f0s: the same blocks, record means, phase factor, FIR
    stages and centre times, with the carrier frequency an argument. Returns per frequency the demodulates a (rate) and c (incoming
    input), each (len(rows), samples), the centre times and the record means."""
    rows = np.asarray(rows, np.int64); M = rows.size; mr = np.zeros(M); mc = np.zeros(M); blk = 400_000; D1, D2 = qn.D1, qn.D2
    for i0 in range(0, n, blk):
        R = get_r(i0, min(n, i0 + blk))[rows]; Cc = get_C(i0, min(n, i0 + blk))[rows]; mr += R.sum(1); mc += Cc.sum(1)
    mr /= n; mc /= n
    LA = hA.size; KA = (n - LA) // D1 + 1; Ar = {f0: np.empty((M, KA), complex) for f0 in f0s}; Ac = {f0: np.empty((M, KA), complex) for f0 in f0s}
    for k0 in range(0, KA, chunk_out):
        k1 = min(KA, k0 + chunk_out); j0 = D1 * k0; j1 = D1 * (k1 - 1) + LA
        R = get_r(j0, j1)[rows] - mr[:, None]; Cc = get_C(j0, j1)[rows] - mc[:, None]; tt = t_of(np.arange(j0, j1))
        for f0 in f0s:
            ph = 2.0 * np.exp(-2j * np.pi * ((f0 * tt) % 1.0))
            qn._fir_dec(R * ph[None, :], hA, D1, LA - 1, k1 - k0, Ar[f0], k0); qn._fir_dec(Cc * ph[None, :], hA, D1, LA - 1, k1 - k0, Ac[f0], k0)
    LB = hB.size; KB = (KA - LB) // D2 + 1; out = {}
    for f0 in f0s:
        a = np.empty((M, KB), complex); c = np.empty((M, KB), complex); qn._fir_dec(Ar[f0], hB, D2, LB - 1, KB, a, 0); qn._fir_dec(Ac[f0], hB, D2, LB - 1, KB, c, 0); out[f0] = (a, c)
    center = D1 * (D2 * np.arange(KB) + (LB - 1) // 2) + (LA - 1) // 2
    return dict(demod=out, t=t_of(center), mean_r=mr, mean_C=mc)


def line_stats(f, P, band):
    """The largest line of each row of a density P (rows, bins) inside band: frequency and peak density by parabolic interpolation of the
    log density (the rule of r1_tdcs.ridge_stats), the power within LINE_HALF_HZ of the peak bin, the band power, the prominence (density
    of the peak bin over the median density of the band outside PROM_EXCLUDE_HZ of it) and whether the peak bin is an edge of the band."""
    df = float(f[1] - f[0]); sel = np.flatnonzero((f >= band[0] - 1e-9) & (f <= band[1] + 1e-9)); fb = f[sel]; R = P.shape[0]; hw = int(round(LINE_HALF_HZ / df))
    out = dict(f_hz=np.full(R, np.nan), peak_density=np.full(R, np.nan), line_power=np.full(R, np.nan), band_power=np.full(R, np.nan), prominence=np.full(R, np.nan), at_band_edge=np.zeros(R, bool))
    for i in range(R):
        Pb = P[i, sel]; j = int(np.argmax(Pb)); out["band_power"][i] = float(np.sum(Pb) * df); out["at_band_edge"][i] = bool(j == 0 or j == Pb.size - 1)
        if 0 < j < Pb.size - 1 and np.all(Pb[j - 1:j + 2] > 0):
            l0, l1, l2 = np.log(Pb[j - 1:j + 2]); den = l0 - 2 * l1 + l2; dx = 0.5 * (l0 - l2) / den if den < 0 else 0.0
            out["f_hz"][i] = float(fb[j] + dx * df); out["peak_density"][i] = float(np.exp(l1 - 0.25 * (l0 - l2) * dx))
        else:
            out["f_hz"][i] = float(fb[j]); out["peak_density"][i] = float(Pb[j])
        k = int(sel[j]); out["line_power"][i] = float(np.sum(P[i, max(k - hw, 0):k + hw + 1]) * df)
        rest = Pb[np.abs(fb - fb[j]) > PROM_EXCLUDE_HZ + 1e-9]; med = float(np.median(rest)) if rest.size else np.nan
        out["prominence"][i] = float(Pb[j] / med) if med > 0 else np.nan
    return out


def band_power(f, P, lo, hi):
    """Power of each row of a density in the half-open band [lo, hi), the convention of the archived Welch band powers."""
    return np.sum(P[:, (f >= lo - 1e-9) & (f < hi - 1e-9)], 1) * float(f[1] - f[0])


def upper_stats(aU, cU, t, wins):
    """Statistics of the upper-carrier demodulates per guarded window, for each parcel of UPPER_NODES: the frozen estimator
    r1_slcal.carrier_stats, whose frequencies are referred to its 40.8 Hz and are shifted here to F_UPPER_HZ; envelope mean and
    coefficient of variation; phase slips (increment above pi/2); and the locking of the rate to the incoming input, the magnitude
    and angle of the mean unit phasor of aU conj(cU)."""
    sh = F_UPPER_HZ - qn.F0_HZ; rows = []
    for win in wins:
        cs = td.sl.carrier_stats(aU, t, win); ci = td.sl.carrier_stats(cU, t, win); mk = (t >= win[0]) & (t < win[1]); A_ = aU[:, mk]; C_ = cU[:, mk]; amp = np.abs(A_); ampc = np.abs(C_)
        ok = np.all(amp > 0, 1) & np.all(ampc > 0, 1); z = np.full(A_.shape[0], np.nan, complex)
        for i in np.flatnonzero(ok):
            z[i] = np.mean((A_[i] / amp[i]) * np.conj(C_[i] / ampc[i]))
        with np.errstate(divide="ignore", invalid="ignore"):
            cv = amp.std(1) / amp.mean(1)
        rows.append(dict(window=[float(win[0]), float(win[1])], n=int(mk.sum()), rate_f_hz=cs["f"] + sh, rate_f_slope_hz=cs["f_slope"] + sh, rate_low_fraction=cs["low_frac"], rate_reliable=cs["reliable"],
                         envelope_mean=amp.mean(1), envelope_cv=cv, slips=np.sum(np.abs(np.angle(A_[:, 1:] * np.conj(A_[:, :-1]))) > np.pi / 2, axis=1), incoming_f_hz=ci["f"] + sh,
                         incoming_low_fraction=ci["low_frac"], incoming_reliable=ci["reliable"], incoming_envelope_mean=ampc.mean(1), locking_plv=np.abs(z), locking_lag_rad=np.angle(z)))
    return rows


def spectral_summary(A, case):
    """Lines, band powers, upper-carrier statistics and the applicability of each window from the arrays of a spectral file; the worker
    writes it into the sidecar and the acceptance recomputes it from the file."""
    f = A["f"]; t = td.TARGET; nw = A["psd_r"].shape[0]; out = dict(lines={}, archived_bands={})
    for sig, key in (("rate", "psd_r"), ("incoming", "psd_C")):
        out["lines"][sig] = {b: [line_stats(f, A[key][w], LINE_BANDS[b]) for w in range(nw)] for b in LINE_BANDS}
        out["archived_bands"][sig] = [[band_power(f, A[key][w], lo, hi) for lo, hi in FROZEN_BANDS] for w in range(nw)]
    out["upper_carrier"] = upper_stats(A["aU"], A["cU"], A["t"], [tuple(w) for w in case["carrier"]["diag_windows_abs"]]); app = []
    for w in range(nw):
        L = out["lines"]["rate"]["upper"][w]; fl = float(L["f_hz"][t]); pm = float(L["prominence"][t]); inside = bool(UPPER_PASS_HZ[0] <= fl <= UPPER_PASS_HZ[1]); ok = bool(inside and np.isfinite(pm) and pm >= PROM_MIN)
        app.append(dict(window=w + 1, target_upper_line_hz=fl, prominence=pm, in_passband=inside, applicable=ok, label=("upper line in the passband" if ok else "no upper line in the passband")))
    out["applicability"] = app
    return _js(out)


def target_spectral_rows(summary):
    """The target's entries of a spectral summary per window: both lines of the rate and of the incoming input, the upper-carrier
    statistics and the applicability label."""
    t = td.TARGET; rows = []
    for w, ap in enumerate(summary["applicability"]):
        row = dict(window=w + 1, applicability=ap, upper_carrier={k: (v[0] if isinstance(v, list) and k != "window" else v) for k, v in summary["upper_carrier"][w].items()})
        for sig in ("rate", "incoming"):
            for b in LINE_BANDS:
                L = summary["lines"][sig][b][w]; row[f"{sig}_{b}"] = {k: L[k][t] for k in ("f_hz", "peak_density", "line_power", "band_power", "prominence", "at_band_edge")}
            row[f"{sig}_archived_bands"] = [summary["archived_bands"][sig][w][i][t] for i in range(len(FROZEN_BANDS))]
        rows.append(row)
    return rows


def install_spectra(sp, case):
    """Record worker processes only: after r1_q2natc.demod_stream has returned to r1_tdcs.carrier_diag (the call and its result are
    unchanged), the same readers give the Welch densities of all parcels in the scoring windows and the demodulation of the parcels
    UPPER_NODES at F_UPPER_HZ and, as the tie to the production function, at its 40.8 Hz."""
    orig = qn.demod_stream
    def demod_spectra(get_r, get_C, n, t_of, hA, hB, N, chunk_out=20_000):
        D = orig(get_r, get_C, n, t_of, hA, hB, N, chunk_out=chunk_out); t0 = time.time(); dt = float(case["dt"]); rows = np.array(UPPER_NODES, np.int64); rss0 = td.current_rss_gb()
        nseg, starts = spec_layout(case["windows"], n, dt); PR = []; PC = []; f = None
        for st_ in starts:
            f, p_ = welch_psd(get_r, st_, nseg, dt); PR.append(p_); f, p_ = welch_psd(get_C, st_, nseg, dt); PC.append(p_)
        t1 = time.time(); R = demod_rows(get_r, get_C, n, t_of, np.asarray(hA, float), np.asarray(hB, float), rows, (qn.F0_HZ, F_UPPER_HZ), chunk_out=chunk_out); a0, c0 = R["demod"][qn.F0_HZ]; aU, cU = R["demod"][F_UPPER_HZ]
        tie = dict(f0_hz=qn.F0_HZ, nodes=[int(i) for i in rows], a_bitwise=bool(np.array_equal(a0, D["a"][rows])), c_bitwise=bool(np.array_equal(c0, D["c"][rows])), t_bitwise=bool(np.array_equal(R["t"], D["t"])),
                   means_bitwise=bool(np.array_equal(R["mean_r"], D["mean_r"][rows]) and np.array_equal(R["mean_C"], D["mean_C"][rows])), a_max_rel=rel_dev(a0, D["a"][rows]), c_max_rel=rel_dev(c0, D["c"][rows]), rtol=TIE_RTOL)
        tie["pass_"] = bool(tie["t_bitwise"] and tie["a_max_rel"] <= TIE_RTOL and tie["c_max_rel"] <= TIE_RTOL and np.allclose(R["mean_r"], D["mean_r"][rows], rtol=TIE_RTOL, atol=0.0) and np.allclose(R["mean_C"], D["mean_C"][rows], rtol=TIE_RTOL, atol=0.0))
        sp["calls"] = sp.get("calls", 0) + 1
        sp.update(f=f, psd_r=np.array(PR), psd_C=np.array(PC), nseg=np.array([s_.size for s_ in starts], float), t=R["t"], aU=aU, cU=cU, mean_r=R["mean_r"], mean_C=R["mean_C"], tie=tie, N=int(N), n_raw=int(n), nperseg=int(nseg),
                  cost=dict(psd_s=t1 - t0, demod_s=time.time() - t1, rss_before_gb=rss0, rss_after_gb=td.current_rss_gb()))
        return D
    qn.demod_stream = demod_spectra


def spec_paths(out_dir, cid):
    return os.path.join(out_dir, "spec", cid + ".npz"), os.path.join(out_dir, "spec", cid + ".json")


def spectra_problems(path, base, case):
    """Problems of a saved spectral file against its case and its record (base + .npz), and the measured facts with the recomputed
    summary. Read from disk: keys, shapes, types, finite and nonnegative densities, the frequency grid, the segment counts of the
    case's scoring windows, the time vector of the production demodulation; the archived Welch band powers of the record (4-s
    segments) beside the same bands of these densities, as a recorded consistency check without a threshold."""
    pr = []; facts = {}; N = 82; nw = len(case["windows"]); M = len(UPPER_NODES); dt = float(case["dt"]); df = 1.0 / SPEC_SEG_S
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(SPEC_KEYS):
            return [f"keys {sorted(z.files)} differ from {sorted(SPEC_KEYS)}"], facts
        A = {k: z[k] for k in SPEC_KEYS}
    nf = int(round((SPEC_STORE_HZ[1] - SPEC_STORE_HZ[0]) / df)) + 1; n = A["t"].size
    want = dict(f=((nf,), "float64"), psd_r=((nw, N, nf), "float64"), psd_C=((nw, N, nf), "float64"), nseg=((nw,), "float64"), t=((n,), "float64"), aU=((M, n), "complex128"), cU=((M, n), "complex128"), mean_r=((M,), "float64"), mean_C=((M,), "float64"))
    pr += [f"{k}: shape {A[k].shape} dtype {A[k].dtype}, expected {sh} {dty}" for k, (sh, dty) in want.items() if A[k].shape != sh or str(A[k].dtype) != dty]
    pr += [f"nonfinite values in {k}" for k in SPEC_KEYS if not np.all(np.isfinite(A[k]))]
    if pr:
        return pr, facts
    if np.max(np.abs(A["f"] - (SPEC_STORE_HZ[0] + df * np.arange(nf)))) > 1e-9:
        pr.append("frequency grid differs from the declared stored band and bin width")
    if np.any(A["psd_r"] < 0) or np.any(A["psd_C"] < 0):
        pr.append("negative spectral density")
    nseg, starts = spec_layout(case["windows"], rc.steps(case["T"], dt), dt)
    if [float(s_.size) for s_ in starts] != A["nseg"].tolist():
        pr.append("segment counts differ from the scoring windows of the case")
    with np.load(base + ".npz", allow_pickle=False) as z:
        if not np.array_equal(z["tgt_demod_t"], A["t"]):
            pr.append("time vector differs from that of the production demodulation in the record archive")
        bands = [list(b) for b in case["fast_measurement"]["bands_hz"]]; cons = {}
        for sig, key, si in (("rate", "psd_r", 0), ("incoming", "psd_C", 2)):
            for lo, hi in FROZEN_BANDS:
                bi = bands.index([lo, hi]); mine = np.array([band_power(A["f"], A[key][w], lo, hi) for w in range(nw)]); arch = np.asarray(z["fast_bandpow"], float)[:, si, bi, :]
                with np.errstate(divide="ignore", invalid="ignore"):
                    rel = np.abs(mine / arch - 1.0)
                cons[f"{sig}_{lo:g}_{hi:g}"] = _js(dict(target=rel[:, td.TARGET], median=np.nanmedian(rel), max=np.nanmax(rel)))
    if pr:
        return pr, facts
    facts.update(n_samples=int(n), bins=int(nf), bin_hz=df, segments=[int(x_) for x_ in A["nseg"]], nperseg=int(nseg), time_vector_equals_production_demodulation=True, archived_band_power_relative_difference=cons,
                 archived_band_note="relative difference between the band power of these densities (8-s segments) and the archived Welch band power of the record (4-s segments); a consistency check without a threshold",
                 summary=spectral_summary(A, case))
    return pr, facts


def write_spectra(base, case, sp, force=None):
    """spec/<id>.npz and its sidecar for the record at base, from the captured spectra and upper-carrier demodulation, atomically; raises
    on any failed check, the tie to the production demodulation included. force is a witness: "tie" marks the tie as failed."""
    cid = case["id"]; out_dir = os.path.dirname(os.path.dirname(base)); path, side = spec_paths(out_dir, cid); tmp = path[:-4] + ".partial.npz"
    if not ((case.get("demod") or {}).get("spectra") or {}).get("retain"):
        raise RuntimeError("the case does not declare the spectral retention")
    if sp.get("calls") != 1 or sp.get("N") != 82:
        raise RuntimeError(f"spectral retention: the spectra were computed {sp.get('calls', 0)} times on {sp.get('N')} parcels in this worker; expected once on 82")
    tie = dict(sp["tie"], pass_=bool(sp["tie"]["pass_"] and force != "tie"))
    if not tie["pass_"]:
        raise RuntimeError(f"pre-retirement spectral check failed (scratch kept): the upper-carrier function at {qn.F0_HZ} Hz does not reproduce the production demodulation of the target: {tie}")
    for p_ in (path, side, tmp):
        if os.path.exists(p_):
            raise FileExistsError(f"refusing to overwrite {p_}")
    os.makedirs(os.path.dirname(path), exist_ok=True); arrays = {k: sp[k] for k in SPEC_KEYS}; rss0 = td.current_rss_gb()
    t0 = time.time(); np.savez(tmp, **arrays); t_write = time.time() - t0; t0 = time.time(); pr, facts = spectra_problems(tmp, base, case); t_check = time.time() - t0
    if not pr:
        with np.load(tmp, allow_pickle=False) as z:
            bad = [k for k in SPEC_KEYS if not (z[k].dtype == arrays[k].dtype and np.array_equal(z[k], arrays[k]))]
        pr += [f"read-back differs from the captured arrays in {bad}"] if bad else []; facts["read_back_bitwise_equal_captured"] = not bad
    if pr:
        os.replace(tmp, path[:-4] + ".rejected.npz")
        raise RuntimeError("pre-retirement spectral check failed (scratch kept): " + "; ".join(pr))
    h = rc.sha(tmp); os.replace(tmp, path)
    if rc.sha(path) != h:
        raise RuntimeError("spectral file changed while it was renamed (scratch kept)")
    rec = json.load(open(base + ".json")); summary = facts.pop("summary")
    cost = dict(sp["cost"], write_s=t_write, check_s=t_check, rss_write_before_gb=rss0, rss_write_after_gb=td.current_rss_gb(), process_peak_rss_bytes=rs.rss_bytes(), bytes=os.path.getsize(path))
    info = dict(id=cid, file=os.path.relpath(path, out_dir), sha256=h, bytes=cost["bytes"], record_npz_sha256=rec["npz_sha256"], schema=rs.schema(arrays), checks=facts, tie=tie, summary=summary, declaration=spectra_decl(), cost=cost,
                raw_samples=sp["n_raw"], nperseg=sp["nperseg"], created=time.strftime("%Y-%m-%d %H:%M:%S %Z"))
    with open(side + ".tmp", "w") as fh:
        json.dump(info, fh, indent=1, allow_nan=False, default=rs._jd)
    os.replace(side + ".tmp", side)
    return dict(file=info["file"], sidecar=os.path.relpath(side, out_dir), sha256=h, bytes=info["bytes"], record_npz_sha256=info["record_npz_sha256"], sidecar_sha256=rc.sha(side), tie=tie, target=target_spectral_rows(summary), cost=cost)


def spectral_checks():
    """Executable tone and leakage test of the spectral functions on synthetic signals (no simulation): a mean with lines at the two
    TONE frequencies of known amplitude and a slow component TONE slow_factor times the larger line at TONE slow_hz. Line frequencies and
    powers from welch_psd and line_stats with and without the slow component; the power the slow component alone leaves in the stored
    band; the level of a white-noise row; the upper-carrier demodulation of the tones (demod_rows, upper_stats); demod_rows at 40.8 Hz
    against r1_q2natc.demod_stream on the same signals; and the refusal of a failed tie by write_spectra."""
    T = TONE; dt = s3b.DT; n = rc.steps(T["seconds"], dt); tt = ro.times(n, dt); two = 2.0 * np.pi; rng = np.random.default_rng(486); lag = 7
    tones = T["amp_lower"] * np.cos(two * T["f_lower_hz"] * tt + 0.3) + T["amp_upper"] * np.cos(two * T["f_upper_hz"] * tt + 1.1); slow = T["slow_factor"] * max(T["amp_lower"], T["amp_upper"]) * np.cos(two * T["slow_hz"] * tt + 0.7)
    X = np.array([T["mean"] + tones + slow, T["mean"] + tones, T["mean"] + slow, rng.standard_normal(n)]); Cin = np.array([0.5 * np.roll(X[0], lag), 0.5 * np.roll(X[1], lag), X[2], X[3]])   # rows: tones with the slow component, tones, slow component, white noise
    get_r = lambda i0, i1: X[:, i0:i1]; get_C = lambda i0, i1: Cin[:, i0:i1]; t_of = lambda k: (np.asarray(k, float) + 1.0) * dt
    nseg, starts = spec_layout([(0.0, T["seconds"])], n, dt); f, P = welch_psd(get_r, starts[0], nseg, dt); df = float(f[1] - f[0]); rows = {}
    for nm, f0, amp in (("lower", T["f_lower_hz"], T["amp_lower"]), ("upper", T["f_upper_hz"], T["amp_upper"])):
        L = line_stats(f, P, LINE_BANDS[nm]); want = 0.5 * amp ** 2
        rows[nm] = dict(band_hz=list(LINE_BANDS[nm]), f_true_hz=f0, amplitude=amp, f_hz=float(L["f_hz"][0]), f_without_slow_hz=float(L["f_hz"][1]), f_error_bins=float(abs(L["f_hz"][0] - f0) / df), power_true=want,
                        line_power=float(L["line_power"][0]), line_power_without_slow=float(L["line_power"][1]), power_rel_error=float(abs(L["line_power"][0] / want - 1.0)), prominence=float(L["prominence"][0]),
                        prominence_of_white_noise=float(L["prominence"][3]),
                        ok=bool(abs(L["f_hz"][0] - f0) <= T["f_tol_bins"] * df and abs(L["f_hz"][1] - f0) <= T["f_tol_bins"] * df and abs(L["line_power"][0] / want - 1.0) <= T["power_rtol"]
                                and abs(L["line_power"][1] / want - 1.0) <= T["power_rtol"] and L["prominence"][0] >= PROM_MIN and L["prominence"][3] < PROM_MIN))
    small = 0.5 * min(T["amp_lower"], T["amp_upper"]) ** 2; hw = int(round(LINE_HALF_HZ / df)); run_ = np.convolve(P[2], np.ones(2 * hw + 1), "valid") * df
    leak = dict(slow_power=float(0.5 * (T["slow_factor"] * max(T["amp_lower"], T["amp_upper"])) ** 2), smallest_line_power=small, stored_band_power=float(np.sum(P[2]) * df), stored_band_over_smallest_line=float(np.sum(P[2]) * df / small),
                largest_line_window_over_smallest_line=float(run_.max() / small), largest_density_hz=float(f[int(np.argmax(P[2]))]), limit=T["leak_max"])
    leak["ok"] = bool(leak["stored_band_over_smallest_line"] <= T["leak_max"])
    white = dict(mean_density_over_expected=float(np.mean(P[3]) / (2.0 * dt)), segments=int(starts[0].size), ok=bool(abs(np.mean(P[3]) / (2.0 * dt) - 1.0) < 0.03))
    fsp = qn.beat_spectra(types.SimpleNamespace(maps=dict(raw=X)), dict(dt=dt, windows=[[0.0, T["seconds"]]]), 1.0, np.eye(X.shape[0]), dict(rate=get_r)); bnd = [tuple(b_) for b_ in qn.BEAT_BANDS]; arch = {}
    for lo, hi in FROZEN_BANDS:                                                 # the band powers of these densities against the archived form (r1_q2natc.beat_spectra, 4-s segments) on the same signals
        mine = band_power(f, P, lo, hi); ref = fsp["bandpow"][0, 0, bnd.index((lo, hi))]
        arch[f"{lo:g}-{hi:g} Hz"] = dict(tones_power=float(mine[1]), tones_power_archived_form=float(ref[1]), tones_rel_difference=float(abs(mine[1] / ref[1] - 1.0)), white_noise_rel_difference=float(abs(mine[3] / ref[3] - 1.0)))
    arch["ok"] = bool(all(arch[f"{lo:g}-{hi:g} Hz"]["tones_rel_difference"] <= 1e-3 for lo, hi in FROZEN_BANDS[1:]) and all(arch[f"{lo:g}-{hi:g} Hz"]["white_noise_rel_difference"] <= 0.05 for lo, hi in FROZEN_BANDS))
    lp = qn.design_lp(); allr = np.arange(X.shape[0]); R = demod_rows(get_r, get_C, n, t_of, lp["A"], lp["B"], allr, (qn.F0_HZ, F_UPPER_HZ)); aU, cU = R["demod"][F_UPPER_HZ]; a0, c0 = R["demod"][qn.F0_HZ]; tq = R["t"]
    win = (float(tq[0]) + 2.0, float(tq[-1]) - 2.0); us = upper_stats(aU, cU, tq, [win])[0]; cs0 = td.sl.carrier_stats(a0, tq, win); mk = (tq >= win[0]) & (tq < win[1]); want_lag = two * T["f_upper_hz"] * lag * dt
    dem = dict(window=list(win), samples=int(mk.sum()), f_upper_hz=float(us["rate_f_hz"][0]), f_upper_without_slow_hz=float(us["rate_f_hz"][1]), envelope_upper=float(us["envelope_mean"][0]), envelope_upper_without_slow=float(us["envelope_mean"][1]),
               envelope_cv=float(us["envelope_cv"][0]), slips=int(us["slips"][0]), reliable=bool(us["rate_reliable"][0]), incoming_envelope=float(us["incoming_envelope_mean"][0]), locking_plv=float(us["locking_plv"][0]),
               locking_lag_rad=float(us["locking_lag_rad"][0]), locking_lag_expected_rad=float(want_lag), f_lower_hz=float(cs0["f"][0]), envelope_lower=float(np.abs(a0[0, mk]).mean()),
               slow_only_envelope_max=float(np.abs(aU[2, mk]).max()), slow_changes_envelope_by=float(np.max(np.abs(np.abs(aU[0, mk]) - np.abs(aU[1, mk])))), fir=dict(lp["response"]))
    dem["ok"] = bool(abs(dem["f_upper_hz"] - T["f_upper_hz"]) <= T["demod_f_tol_hz"] and abs(dem["envelope_upper"] / T["amp_upper"] - 1.0) <= T["demod_amp_rtol"] and abs(dem["f_lower_hz"] - T["f_lower_hz"]) <= T["demod_f_tol_hz"]
                     and abs(dem["envelope_lower"] / T["amp_lower"] - 1.0) <= T["demod_amp_rtol"] and dem["slips"] == 0 and dem["reliable"] and abs(dem["incoming_envelope"] / (0.5 * T["amp_upper"]) - 1.0) <= T["demod_amp_rtol"]
                     and dem["locking_plv"] > 1.0 - 1e-6 and abs(dem["locking_lag_rad"] - want_lag) <= 1e-3 and dem["slow_only_envelope_max"] <= T["leak_max"] * min(T["amp_lower"], T["amp_upper"])
                     and dem["slow_changes_envelope_by"] <= T["leak_max"] * min(T["amp_lower"], T["amp_upper"]))
    D = _qn_demod(get_r, get_C, n, t_of, lp["A"], lp["B"], X.shape[0]); sub = np.array([1, 3]); R2 = demod_rows(get_r, get_C, n, t_of, lp["A"], lp["B"], sub, (qn.F0_HZ,)); a2, c2 = R2["demod"][qn.F0_HZ]
    tie = dict(all_rows=dict(a=bool(np.array_equal(a0, D["a"])), c=bool(np.array_equal(c0, D["c"])), t=bool(np.array_equal(tq, D["t"])), means=bool(np.array_equal(R["mean_r"], D["mean_r"]) and np.array_equal(R["mean_C"], D["mean_C"]))),
               row_subset=dict(rows=[int(i) for i in sub], a=bool(np.array_equal(a2, D["a"][sub])), c=bool(np.array_equal(c2, D["c"][sub])), means=bool(np.array_equal(R2["mean_r"], D["mean_r"][sub]) and np.array_equal(R2["mean_C"], D["mean_C"][sub]))),
               a_max_rel=rel_dev(a0, D["a"]), c_max_rel=rel_dev(c0, D["c"]), production_function_is_frozen=bool(_qn_demod.__module__ == "r1_q2natc"))
    tie["ok"] = bool(all(tie["all_rows"].values()) and all(v for k, v in tie["row_subset"].items() if k != "rows") and tie["production_function_is_frozen"])
    zc = np.zeros((1, tq.size), complex); weak = 1e-200 * aU[1:2]; keys = ("rate_f_hz", "rate_low_fraction", "rate_reliable", "envelope_mean", "envelope_cv", "slips", "incoming_f_hz", "incoming_reliable", "locking_plv", "locking_lag_rad")
    with np.errstate(all="ignore"):
        uz = _js(upper_stats(zc, zc, tq, [win])[0]); uw = _js(upper_stats(weak, weak, tq, [win])[0]); Lz = _js(line_stats(f, np.zeros((1, f.size)), LINE_BANDS["upper"]))
    zero = dict(tie_of_identical_zero_demodulates=rel_dev(zc, zc), tie_of_demodulates_that_differ=rel_dev(zc + 1.0, zc + (1.0 + 1e-9)), statistics_of_a_zero_demodulate={k: uz[k] for k in keys},
                statistics_of_a_demodulate_whose_increment_underflows={k: uw[k] for k in keys[:3]}, line_of_a_zero_density=Lz,
                note="an identically zero demodulate ties to an identical production demodulate without a division; the production carrier rule leaves its frequency and low-amplitude fraction undefined and it is not "
                     "reliable; its coefficient of variation and locking are unavailable; a zero density has zero powers and no prominence")
    zero["ok"] = bool(zero["tie_of_identical_zero_demodulates"] == 0.0 and 0.0 < zero["tie_of_demodulates_that_differ"] < 1e-8 and uz["rate_f_hz"] == [None] and uz["rate_low_fraction"] == [None] and uz["rate_reliable"] == [False]
                      and uz["envelope_mean"] == [0.0] and uz["envelope_cv"] == [None] and uz["incoming_f_hz"] == [None] and uz["incoming_reliable"] == [False] and uz["locking_plv"] == [None] and uz["locking_lag_rad"] == [None]
                      and uw["rate_f_hz"] == [None] and uw["rate_low_fraction"] == [0.0] and uw["rate_reliable"] == [False] and Lz["line_power"] == [0.0] and Lz["band_power"] == [0.0] and Lz["prominence"] == [None] and Lz["at_band_edge"] == [True])
    try:
        write_spectra(os.path.join("nowhere", "records", "x"), dict(id="x", demod=dict(spectra=dict(retain=True))), dict(calls=1, N=82, tie=dict(pass_=True)), force="tie"); refusal = None
    except RuntimeError as e:
        refusal = str(e)[:150]
    return dict(signal=dict(T), samples=int(n), nperseg=int(nseg), bin_hz=df, stored_bins=int(f.size), stored_hz=[float(f[0]), float(f[-1])], lines=rows, slow_leakage=leak, white_noise=white, archived_band_powers=arch, upper_carrier_demodulation=dem,
                tie_to_production_demodulation=tie, zero_and_unavailable_carriers=zero, failed_tie_refused=refusal,
                note="synthetic signals; the thresholds are those of TONE. The tie compares demod_rows at 40.8 Hz with r1_q2natc.demod_stream on the same readers, for all rows and for a subset of rows",
                pass_=bool(all(r_["ok"] for r_ in rows.values()) and leak["ok"] and white["ok"] and arch["ok"] and dem["ok"] and tie["ok"] and zero["ok"] and refusal is not None and "does not reproduce the production demodulation" in refusal))


# ------------------------------------------------------------------ exact stage inputs of the target -----------------------------------
@njit(cache=True)
def chunk_tdcs_ret(X, Q, par, ts, dt, nsteps, kw, tabs0, t0r, t1r, rp, ci, wv, G, m, port, gain, U, tgt, hp, w, bo_t, x0, pr, pim, coef, fst, fc,
                   er, ez, out_r, out_zp, out_raw, out_c, out_y, out_clast, wlo, whi, usum, usq, umin, umax, rmin, rmax, pvmin, pvmax, nneg, nhigh, nnegdeliv, nnegtot, rmax_bound,
                   sig, dW, fx, out_x, dmin, smin, sneg, ulast, ret):
    """r1_tdcs.chunk_tdcs with five added statements, marked retained: ret[jstep, 0..3] receive the kernel's row sum v[tgt] after each of the four RK4 stages and ret[jstep, 4] after the post-step coupling. Nothing else differs (variant_diff)."""
    N, n = X.shape; ns = Q.shape[1]
    f = np.empty(n); pn = np.empty(N); wn_ = np.empty(N); lxn = np.empty(N); a = np.empty(N); u = np.empty(N); uf = np.empty(N); y = np.empty(N); v = np.empty(N); lx = np.empty(N); last = np.empty(N)
    K1 = np.empty((N, n)); K2 = np.empty((N, n)); K3 = np.empty((N, n)); K4 = np.empty((N, n)); XP = np.empty((N, n))
    D1 = np.empty((1, ns)); D2 = np.empty((1, ns)); D3 = np.empty((1, ns)); D4 = np.empty((1, ns)); QP = np.empty((1, ns))
    h2 = 0.5 * dt; h6 = dt / 6.0
    nr = 0; nz = 0; nw = 0; nwin = wlo.size
    for jstep in range(nsteps):
        sloc = kw + jstep; t = tabs0 + jstep * dt
        for i in range(N):
            wn_[i] = sig * dW[jstep, i] / dt
            pn[i] = par[i] + wn_[i]
        _stage_t(X, Q, pn, ts, G, port, gain, m, rp, ci, wv, U, tgt, hp, w, bo_t, a, u, uf, y, v, D1, K1, f, _ramp(t, t0r, t1r), smin, sneg)
        ret[jstep, 0] = v[tgt]                                                   # retained: row sum of the target at RK4 stage 1
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K1[i, k]
        for s in range(ns):
            QP[0, s] = Q[0, s] + h2 * D1[0, s]
        _stage_t(XP, QP, pn, ts, G, port, gain, m, rp, ci, wv, U, tgt, hp, w, bo_t, a, u, uf, y, v, D2, K2, f, _ramp(t + h2, t0r, t1r), smin, sneg)
        ret[jstep, 1] = v[tgt]                                                   # retained: row sum of the target at RK4 stage 2
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K2[i, k]
        for s in range(ns):
            QP[0, s] = Q[0, s] + h2 * D2[0, s]
        _stage_t(XP, QP, pn, ts, G, port, gain, m, rp, ci, wv, U, tgt, hp, w, bo_t, a, u, uf, y, v, D3, K3, f, _ramp(t + h2, t0r, t1r), smin, sneg)
        ret[jstep, 2] = v[tgt]                                                   # retained: row sum of the target at RK4 stage 3
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + dt * K3[i, k]
        for s in range(ns):
            QP[0, s] = Q[0, s] + dt * D3[0, s]
        _stage_t(XP, QP, pn, ts, G, port, gain, m, rp, ci, wv, U, tgt, hp, w, bo_t, a, u, uf, y, v, D4, K4, f, _ramp(t + dt, t0r, t1r), smin, sneg)
        ret[jstep, 3] = v[tgt]                                                   # retained: row sum of the target at RK4 stage 4
        for i in range(N):
            for k in range(n):
                X[i, k] = X[i, k] + h6 * (K1[i, k] + 2.0 * K2[i, k] + 2.0 * K3[i, k] + K4[i, k])
                if not np.isfinite(X[i, k]):
                    return 1, nr, nz, nw
        for s in range(ns):
            Q[0, s] = Q[0, s] + h6 * (D1[0, s] + 2.0 * D2[0, s] + 2.0 * D3[0, s] + D4[0, s])
            if not np.isfinite(Q[0, s]):
                return 1, nr, nz, nw
        al = _ramp(t + dt, t0r, t1r)
        for j in range(N):
            uf[j] = al * U[j]
            a[j] = sn._sig(X[j, 0] + X[j, 2] + X[j, 4] + uf[j], sn._V0P2); u[j] = a[j] - m[j]; y[j] = u[j]
        if hp:
            y[tgt] = (1.0 - al) * u[tgt] + al * _tgt_hp(u[tgt], Q, w, bo_t, D1)
        _coupling(y, rp, ci, wv, v)
        ret[jstep, 4] = v[tgt]                                                   # retained: row sum of the target after the step
        for j in range(N):
            if m[j] + y[j] < dmin[j]:
                dmin[j] = m[j] + y[j]
            if m[j] + y[j] < 0.0:
                nnegtot[j] += 1
                for ww in range(nwin):
                    if sloc >= wlo[ww] and sloc < whi[ww]:
                        nnegdeliv[ww, j] += 1
        for i in range(N):
            c0 = a[i]
            pv = sn._sig(X[i, 6] + X[i, 8], sn._V0PV)
            last[i] = nk._biquad(coef, fst[i], c0)
            Ci = G * v[i]
            lx[i] = nk._biquad(coef, fc[i], Ci)
            lxn[i] = nk._biquad(coef, fx[i], wn_[i])
            if c0 < rmin[i]:
                rmin[i] = c0
            if c0 > rmax[i]:
                rmax[i] = c0
            if pv < pvmin[i]:
                pvmin[i] = pv
            if pv > pvmax[i]:
                pvmax[i] = pv
            if c0 < 0.0 or pv < 0.0:
                nneg[i] += 1
            if c0 > rmax_bound or pv > rmax_bound:
                nhigh[i] += 1
            if nwin > 0:
                uu = par[i] + Ci
                for ww in range(nwin):
                    if sloc >= wlo[ww] and sloc < whi[ww]:
                        usum[ww, i] += uu; usq[ww, i] += uu * uu
                        if uu < umin[ww, i]:
                            umin[ww, i] = uu
                        if uu > umax[ww, i]:
                            umax[ww, i] = uu
        if (sloc + 1) % er == 0:
            for i in range(N):
                out_r[i, nr] = last[i]; out_c[i, nr] = lx[i]; out_x[i, nr] = lxn[i]
            nr += 1
        if (sloc + 1) % ez == 0:
            for i in range(N):
                zr = 0.0; zi = 0.0
                for k in range(n):
                    dd = X[i, k] - x0[i, k]
                    zr += pr[i, k] * dd; zi -= pim[i, k] * dd
                out_zp[i, nz] = zr + 1j * zi
            nz += 1
        for i in range(N):
            out_raw[i, nw] = a[i]; out_y[i, nw] = y[i]
        nw += 1
        ulast[0] = uf[tgt]
        if jstep == nsteps - 1:
            for i in range(N):
                out_clast[i] = G * v[i]
    return 0, nr, nz, nw


def variant_diff():
    """chunk_tdcs_ret against the frozen r1_tdcs.chunk_tdcs, as text: the same signature with one added argument, and the same body once
    the five declared statements are removed, each of which follows the call that fills v (the four stages in order, then the post-step
    coupling)."""
    a = inspect.getsource(_td_chunk.py_func).split("\n"); b = inspect.getsource(chunk_tdcs_ret.py_func).split("\n")
    ia = next(i for i, l in enumerate(a) if '"""' in l); ib = next(i for i, l in enumerate(b) if '"""' in l); norm = lambda ls: " ".join(" ".join(ls).split())
    body_a = a[ia + 1:]; body_b = b[ib + 1:]; added = [(i, l) for i, l in enumerate(body_b) if RET_RE.match(l)]; rest = [l for l in body_b if not RET_RE.match(l)]
    sig = bool(norm(b[:ib]) == norm(a[:ia]).replace("def chunk_tdcs(", "def chunk_tdcs_ret(").replace("ulast):", "ulast, ret):"))
    prev = [body_b[i - 1].strip() for i, _ in added]; cols = [int(RET_RE.match(l).group(1)) for _, l in added]
    place = bool(cols == [0, 1, 2, 3, 4] and all(p.startswith("_stage_t(") for p in prev[:4]) and prev[4:] == ["_coupling(y, rp, ci, wv, v)"])
    return dict(frozen_body_lines=len(body_a), variant_body_lines=len(body_b), added=[l.strip() for _, l in added], follows=prev, signature_ok=sig, body_equal_without_added=bool(rest == body_a), placement_ok=place,
                diff=[l for l in difflib.unified_diff(a, b, "r1_tdcs.chunk_tdcs", "r1_tdcsup.chunk_tdcs_ret", lineterm="", n=0)], pass_=bool(sig and rest == body_a and place and len(added) == 5))


@njit(cache=True)
def replay_chunk(x, fst, fc, par_t, ts, dt, nsteps, kw, tabs0, t0r, t1r, G, port, gain, u_t, coef, er, v, out_raw, out_r, out_c):
    """The target alone under retained stage inputs: for one node, the arithmetic of r1_tdcs._stage_t and of the step and post-step parts of
    r1_tdcs.chunk_tdcs (PING+: no noise term, no target filter). x, fst and fc are advanced in place; returns the number of stored samples."""
    n = x.size; f = np.empty(n); K1 = np.empty(n); K2 = np.empty(n); K3 = np.empty(n); K4 = np.empty(n); XP = np.empty(n)
    h2 = 0.5 * dt; h6 = dt / 6.0; nr = 0
    for jstep in range(nsteps):
        sloc = kw + jstep; t = tabs0 + jstep * dt
        uf = _ramp(t, t0r, t1r) * u_t
        _rhs1_field(x, par_t, uf, f)
        for k in range(n):
            K1[k] = f[k] / ts
        K1[port] += gain * G * v[jstep, 0] / ts
        for k in range(n):
            XP[k] = x[k] + h2 * K1[k]
        uf = _ramp(t + h2, t0r, t1r) * u_t
        _rhs1_field(XP, par_t, uf, f)
        for k in range(n):
            K2[k] = f[k] / ts
        K2[port] += gain * G * v[jstep, 1] / ts
        for k in range(n):
            XP[k] = x[k] + h2 * K2[k]
        uf = _ramp(t + h2, t0r, t1r) * u_t
        _rhs1_field(XP, par_t, uf, f)
        for k in range(n):
            K3[k] = f[k] / ts
        K3[port] += gain * G * v[jstep, 2] / ts
        for k in range(n):
            XP[k] = x[k] + dt * K3[k]
        uf = _ramp(t + dt, t0r, t1r) * u_t
        _rhs1_field(XP, par_t, uf, f)
        for k in range(n):
            K4[k] = f[k] / ts
        K4[port] += gain * G * v[jstep, 3] / ts
        for k in range(n):
            x[k] = x[k] + h6 * (K1[k] + 2.0 * K2[k] + 2.0 * K3[k] + K4[k])
        uf = _ramp(t + dt, t0r, t1r) * u_t
        a = sn._sig(x[0] + x[2] + x[4] + uf, sn._V0P2)
        last = nk._biquad(coef, fst, a)
        Ci = G * v[jstep, 4]
        lx = nk._biquad(coef, fc, Ci)
        if (sloc + 1) % er == 0:
            out_r[nr] = last; out_c[nr] = lx
            nr += 1
        out_raw[jstep] = a
    return nr


def state_bytes(X, Q, fst, fc):
    return b"".join(np.ascontiguousarray(A, float).tobytes() for A in (X, Q, fst, fc))


def series_hash(A):
    return hashlib.sha256(np.ascontiguousarray(A, np.float64).tobytes()).hexdigest()


def install_stage(st, n_total, retain, dt, k_start=0):
    """Record worker processes and checks: r1_tdcs.chunk_tdcs wrapped (module docstring). st receives the capture. n_total: steps the
    wrapper will see, from absolute step k_start (0 in a record); retain: call chunk_tdcs_ret and keep the target's stage inputs and
    closed-loop series; otherwise the frozen kernel runs. The wrapper accepts exactly the positional arguments of the frozen kernel."""
    T_ = td.TARGET; er = rc.steps(rc.STORE_R, dt); ix = _IDX
    st.update(retain=bool(retain), n_total=int(n_total), k_start=int(k_start), calls=0, next=int(k_start), nr=0, chunks=[], x_end=[], shadow=None, dt=float(dt), chain=hashlib.sha256(), chain_links=0)
    if retain:
        st.update(v=np.full((n_total, 5), np.nan), raw=np.full(n_total, np.nan), r=np.full(n_total // er, np.nan), c=np.full(n_total // er, np.nan))
    def chunk_hook(*args):
        if len(args) != len(ix):
            raise RuntimeError("stage capture: the kernel was called with another number of arguments")
        g = lambda nm: args[ix[nm]]
        X, Q, par, fst, fc, U, m = g("X"), g("Q"), g("par"), g("fst"), g("fc"), g("U"), g("m"); dt_, nsteps, tabs0, t0r, t1r, G, tgt = g("dt"), g("nsteps"), g("tabs0"), g("t0r"), g("t1r"), g("G"), g("tgt")
        k0 = int(round(tabs0 / dt_)); j0 = k0 - st["k_start"]
        if k0 != st["next"] or tgt != T_ or g("hp") or g("sig") != 0.0 or g("er") != er or dt_ != st["dt"]:
            raise RuntimeError(f"stage capture: unexpected kernel call (step {k0}, expected {st['next']}; target {tgt}; filter {g('hp')}; noise {g('sig')})")
        if st["calls"] == 0:
            N = X.shape[0]; al0 = float(_ramp(tabs0, t0r, t1r)); r0 = np.empty(N); td._rates(X, al0 * U, r0); v0 = np.empty(N); _coupling(r0 - m, g("rp"), g("ci"), g("wv"), v0); coef = g("coef")
            st.update(x_init=X[tgt].copy(), fst_init=fst[tgt].copy(), fc_init=fc[tgt].copy(), par_t=float(par[tgt]), u_t=float(U[tgt]), coef=np.array(coef, float).copy(), v_init=float(v0[tgt]),
                      consts=np.array([g("ts"), dt_, G, g("port"), g("gain"), t0r, t1r, er], float), x0_sha=s3.sha_arr(X), par_others_sha=s3.sha_arr(np.delete(np.asarray(par, float), tgt)),
                      filter_init_expected=bool(np.array_equal(fc[tgt], nc.filter_init(coef, float(G) * v0[tgt])) and np.array_equal(fst[tgt], nc.filter_init(coef, r0[tgt]))))
            if tabs0 <= t0r:
                st["chain"].update(state_bytes(X, Q, fst, fc)); st["chain_links"] += 1
            if tabs0 >= t0r:
                st["shadow"] = dict(t=float(tabs0), step=int(k0), chain_sha256=st["chain"].hexdigest(), links=st["chain_links"], at="the first state the worker saw lies at or after the end of the shadow interval")
        if st["retain"]:
            buf = np.empty((nsteps, 5)); res = chunk_tdcs_ret(*args, buf)
        else:
            res = _td_chunk(*args)
        code, nr, nz, nw = res
        if code == 0:
            if st["retain"]:
                if nw != nsteps or j0 + nsteps > st["n_total"]:
                    raise RuntimeError("stage capture: the kernel returned an unexpected number of samples")
                st["v"][j0:j0 + nsteps] = buf; st["raw"][j0:j0 + nw] = g("out_raw")[tgt, :nw]; i0 = st["nr"]; st["r"][i0:i0 + nr] = g("out_r")[tgt, :nr]; st["c"][i0:i0 + nr] = g("out_c")[tgt, :nr]
            st["nr"] += int(nr); st["chunks"].append((float(tabs0), int(nsteps), int(g("kw")))); st["x_end"].append(X[tgt].copy()); st["fst_end"] = fst[tgt].copy(); st["fc_end"] = fc[tgt].copy()
            st["next"] = k0 + int(nsteps); st["calls"] += 1; t_end = tabs0 + nsteps * dt_
            if t_end <= t0r + 0.5 * dt_:
                st["chain"].update(state_bytes(X, Q, fst, fc)); st["chain_links"] += 1
                if abs(t_end - t0r) < 0.5 * dt_:
                    st["shadow"] = dict(t=float(t0r), step=int(k0 + nsteps), chain_sha256=st["chain"].hexdigest(), links=st["chain_links"], state_sha256=hashlib.sha256(state_bytes(X, Q, fst, fc)).hexdigest(),
                                        at="end of the shadow interval, before the first step of the ramp; the chain covers the first state the worker saw and every chunk end up to it")
        return res
    td.chunk_tdcs = chunk_hook


def uninstall_stage():
    td.chunk_tdcs = _td_chunk


def replay_capture(S_):
    """Replays the target from a capture or a read-back stage file (keys of STAGE_KEYS) in the recorded chunk structure. Returns the replayed
    rate, filtered rate, filtered incoming input, chunk-end states and final filter states."""
    ts, dt, G, port, gain, t0r, t1r, er = [float(x_) for x_ in S_["consts"]]; port = int(port); er = int(er); v = np.ascontiguousarray(S_["v"], float); n = v.shape[0]
    x = np.array(S_["x_init"], float).copy(); fst = np.array(S_["fst_init"], float).copy(); fc = np.array(S_["fc_init"], float).copy(); coef = np.array(S_["coef"], float)
    par_t = float(np.asarray(S_["par_t"]).reshape(-1)[0]); u_t = float(np.asarray(S_["u_t"]).reshape(-1)[0]); raw = np.empty(n); r = np.empty(n // er + 1); c = np.empty(n // er + 1); xe = []; k0 = 0; j0 = 0
    for tabs0, nsteps, kw in np.asarray(S_["chunks"], float).reshape(-1, 3):
        nsteps = int(nsteps); nr = replay_chunk(x, fst, fc, par_t, ts, dt, nsteps, int(kw), float(tabs0), t0r, t1r, G, port, gain, u_t, coef, er, v[k0:k0 + nsteps], raw[k0:k0 + nsteps], r[j0:], c[j0:])
        k0 += nsteps; j0 += int(nr); xe.append(x.copy())
    return dict(raw=raw[:k0], r=r[:j0], c=c[:j0], x_end=np.array(xe), fst_end=fst, fc_end=fc, steps=k0, stored=j0)


def settling_blocks(raw, v_post, G, dt, block_s):
    """Target rate and incoming input per block over the whole record (onset included): mean and standard deviation."""
    nb = int(round(block_s / dt)); k = raw.size // nb; R = raw[:k * nb].reshape(k, nb); C = G * v_post[:k * nb].reshape(k, nb)
    return dict(block_s=block_s, t_end=[float((i + 1) * block_s) for i in range(k)], rate_mean=R.mean(1).tolist(), rate_sd=R.std(1).tolist(), incoming_mean=C.mean(1).tolist(), incoming_sd=C.std(1).tolist())


def stage_paths(out_dir, cid):
    return os.path.join(out_dir, "stage", cid + ".npz"), os.path.join(out_dir, "stage", cid + ".json")


def stage_arrays(st):
    return dict(v=st["v"], v_init=np.array([st["v_init"]]), chunks=np.array(st["chunks"], float), x_init=st["x_init"], fst_init=st["fst_init"], fc_init=st["fc_init"], x_end=np.array(st["x_end"]),
                fst_end=st["fst_end"], fc_end=st["fc_end"], par_t=np.array([st["par_t"]]), u_t=np.array([st["u_t"]]), coef=st["coef"], consts=st["consts"])


def stage_problems(path, base, case, series=None):
    """Problems of a saved stage file against its case and record (base + .npz), read from disk: keys, shapes, finite values, a complete
    contiguous chunk list from t = 0, the kernel constants and field of the case, the declared tonic input, the filter initial state;
    the self-replay identity against the chunk-end states of the file and, when series gives them, the hashes of the closed-loop rate,
    filtered rate and filtered incoming input; the final states, the window statistics of the rate (bitwise) and the mean delivered
    input of the kernel accumulator (relative 1e-9) against the archive."""
    pr = []; facts = {}; on = case["onset"]; dt = float(case["dt"]); n_total = rc.steps(on["t_total"], dt); T_ = td.TARGET
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(STAGE_KEYS):
            return [f"keys {sorted(z.files)} differ from {sorted(STAGE_KEYS)}"], facts
        A = {k: z[k] for k in STAGE_KEYS}
    if A["v"].shape != (n_total, 5) or str(A["v"].dtype) != "float64":
        pr.append(f"v: shape {A['v'].shape} dtype {A['v'].dtype}, expected {(n_total, 5)} float64")
    pr += [f"nonfinite values in {k}" for k in STAGE_KEYS if not np.all(np.isfinite(A[k]))]
    if pr:
        return pr, facts
    ch = A["chunks"]; starts = np.round(ch[:, 0] / dt).astype(np.int64); ns = ch[:, 1].astype(np.int64)
    if starts[0] != 0 or np.any(starts[1:] != np.cumsum(ns)[:-1]) or int(ns.sum()) != n_total or A["x_end"].shape != (ch.shape[0], 10):
        pr.append("chunk list is not complete and contiguous from t = 0")
    ts, dt_, G, port, gain, t0r, t1r, er = [float(x_) for x_ in A["consts"]]; ton = (case.get("field") or {}).get("tonic") or {}
    if not (dt_ == dt and ts == 1.0 / rc.K and G == float(case["G"]) and int(port) == rc.PORT and gain == rc.B_GAIN and t0r == float(on["shadow_end"]) and t1r == float(on["ramp_end"]) and int(er) == rc.steps(rc.STORE_R, dt)):
        pr.append("kernel constants of the stage file differ from the case")
    if float(A["u_t"][0]) != float(case["field"]["u_mv"]):
        pr.append("field of the stage file differs from the case")
    if not np.array_equal(A["fc_init"], nc.filter_init(A["coef"], G * float(A["v_init"][0]))):
        pr.append("incoming-filter initial state differs from the steady state of G v_init")
    if pr:
        return pr, facts
    rep = replay_capture(A); eq = dict(x_end=bool(np.array_equal(rep["x_end"], A["x_end"])), fst_end=bool(np.array_equal(rep["fst_end"], A["fst_end"])), fc_end=bool(np.array_equal(rep["fc_end"], A["fc_end"])))
    hashes = dict(raw=series_hash(rep["raw"]), r=series_hash(rep["r"]), c=series_hash(rep["c"]))
    if series is not None:
        eq.update({k: bool(hashes[k] == series.get(k)) for k in ("raw", "r", "c")})
    pr += [f"self-replay differs from the closed-loop record in {k}" for k, v_ in eq.items() if not v_]
    k_ret = rc.steps(on["t_retain0"], dt); rr = rep["raw"][k_ret:]; tt = (np.arange(rr.size) + 1) * dt; uu = float(A["par_t"][0]) + G * A["v"][k_ret:, 4]; wins = [tuple(w) for w in case["windows"]] + [tuple(case["norm"])]
    with np.load(base + ".npz", allow_pickle=False) as z:
        arch = dict(final=bool(np.array_equal(z["final"][T_], A["x_end"][-1])), filter_final=bool(np.array_equal(z["filter_final"][T_], A["fst_end"])), fc_final=bool(np.array_equal(z["fc_final"][T_], A["fc_end"])),
                    filter_init=bool(z["filter_init"][T_] == sn._sig(A["x_init"][0] + A["x_init"][2] + A["x_init"][4], sn._V0P2)))
        rw = np.asarray(z["rate_window"], float)[:, T_, :]; dm = np.asarray(z["delivered_mean"], float)[:, T_]; stat = []; ddev = []
        for w_, (lo, hi) in enumerate(wins):
            sel = ro.mask(tt, lo, hi)
            if w_ < len(case["windows"]):                                       # the statistics of r1_stage3.crossing_record, from the replayed rate
                y = rr[sel]; mine = (float(y.mean()), float(np.sqrt(np.mean((y - y.mean()) ** 2))), float(y.min()), float(y.max())); stat.append(bool(mine == tuple(float(x_) for x_ in rw[w_])))
            ddev.append(float(abs(float(uu[sel].mean()) / float(dm[w_]) - 1.0)))
    pr += [f"state of the stage file differs from the archive in {k}" for k, v_ in arch.items() if not v_]
    if not all(stat):
        pr.append("window statistics of the replayed target rate differ from the archive")
    if max(ddev) > 1e-9:
        pr.append(f"mean delivered input of the archive differs from tonic input plus retained incoming input by {max(ddev):.2e}")
    facts.update(steps=int(n_total), chunks=int(ch.shape[0]), par_t=float(A["par_t"][0]), u_t=float(A["u_t"][0]), v_init=float(A["v_init"][0]), replay_bitwise=eq, replay_hashes=hashes, archive_bitwise=arch,
                 rate_window_bitwise=stat, delivered_mean_max_rel_dev=max(ddev), delivered_mean_target=[float(x_) for x_ in dm], tonic_dp_per_s=ton.get("dp_per_s"))
    return pr, facts


def write_stage(base, case, st, info, force=None):
    """stage/<id>.npz and its sidecar for the U baseline at base, from the capture, atomically; raises on any failed check. force is the
    fixture witness: "stage" alters one retained stage input by one part in 10^6, so that the self-replay must refuse it before scratch
    is retired."""
    cid = case["id"]; out_dir = os.path.dirname(os.path.dirname(base)); path, side = stage_paths(out_dir, cid); tmp = path[:-4] + ".partial.npz"
    if not ((case.get("demod") or {}).get("stage_inputs") or {}).get("retain"):
        raise RuntimeError("the case does not declare the retention of stage inputs")
    if not st.get("retain") or st.get("next") != st.get("n_total") or st.get("nr") != st["r"].size or st.get("k_start") != 0:
        raise RuntimeError(f"stage capture is incomplete: {st.get('next')} of {st.get('n_total')} steps")
    if st["par_t"] != info.get("p_target") or not st.get("filter_init_expected"):
        raise RuntimeError("stage capture: the tonic input integrated by the kernel differs from the declared tonic state, or the observation filters were not initialized from the initial state")
    for p_ in (path, side, tmp):
        if os.path.exists(p_):
            raise FileExistsError(f"refusing to overwrite {p_}")
    os.makedirs(os.path.dirname(path), exist_ok=True); rss0 = td.current_rss_gb(); arrays = stage_arrays(st)
    if force == "stage":
        arrays["v"] = arrays["v"].copy(); arrays["v"][st["n_total"] // 2, 1] *= (1.0 + 1e-6)
    series = dict(raw=series_hash(st["raw"]), r=series_hash(st["r"]), c=series_hash(st["c"]))
    t0 = time.time(); np.savez(tmp, **arrays); t_write = time.time() - t0; t0 = time.time(); pr, facts = stage_problems(tmp, base, case, series=series); t_check = time.time() - t0
    if not pr:
        with np.load(tmp, allow_pickle=False) as z:
            bad = [k for k in STAGE_KEYS if not (z[k].dtype == arrays[k].dtype and np.array_equal(z[k], arrays[k]))]
        pr += [f"read-back differs from the captured arrays in {bad}"] if bad else []; facts["read_back_bitwise_equal_captured"] = not bad
    if pr:
        os.replace(tmp, path[:-4] + ".rejected.npz")
        raise RuntimeError("pre-retirement stage-input check failed (scratch kept): " + "; ".join(pr))
    h = rc.sha(tmp); os.replace(tmp, path)
    if rc.sha(path) != h:
        raise RuntimeError("stage file changed while it was renamed (scratch kept)")
    rec = json.load(open(base + ".json")); G = float(st["consts"][2]); dt = float(st["consts"][1]); on = case["onset"]
    cost = dict(write_s=t_write, check_s=t_check, rss_before_gb=rss0, rss_after_gb=td.current_rss_gb(), process_peak_rss_bytes=rs.rss_bytes(), bytes=os.path.getsize(path),
                capture_bytes=int(st["v"].nbytes + st["raw"].nbytes + st["r"].nbytes + st["c"].nbytes))
    sd = dict(id=cid, file=os.path.relpath(path, out_dir), sha256=h, bytes=cost["bytes"], record_npz_sha256=rec["npz_sha256"], schema=rs.schema(arrays), checks=facts, closed_loop_series_sha256=series,
              tonic=dict(info), shadow_state=st.get("shadow"), initial_state=dict(x0_sha=st.get("x0_sha"), case_x0_sha=case.get("x0_sha"), target=[float(x_) for x_ in st["x_init"]]),
              settling=settling_blocks(st["raw"], st["v"][:, 4], G, dt, 50.0 if on["t_total"] >= 1000.0 else 10.0), declaration=stage_decl(), cost=cost, created=time.strftime("%Y-%m-%d %H:%M:%S %Z"),
              series_note="SHA-256 of the float64 bytes of the closed-loop target rate at every step, and of its filtered rate and filtered incoming input at every stored sample, as the kernel wrote them; "
                          "the replay from this file must reproduce the three hashes")
    with open(side + ".tmp", "w") as fh:
        json.dump(sd, fh, indent=1, allow_nan=False, default=rs._jd)
    os.replace(side + ".tmp", side)
    return dict(file=sd["file"], sidecar=os.path.relpath(side, out_dir), sha256=h, bytes=sd["bytes"], record_npz_sha256=sd["record_npz_sha256"], sidecar_sha256=rc.sha(side), checks=facts, closed_loop_series_sha256=series, cost=cost)


def install_retention(cap, sp, st, info, phase, force=None):
    """Record worker processes only: r1_store.retire behind the physical gate of r1_tdcsdose, then the kernel-boundary checks of the tonic
    state, the verified export, the verified spectral file, the verified stage file (phases of RETAIN_STAGE), then the original
    retirement."""
    def gated_retire(base, identity, expected_schema, expected_meta, scratch_root=rc.SCRATCH):
        c = expected_meta["case"]; pr = dd.physical_gate(base + ".npz", c)
        if st.get("shadow") is None or st.get("next") != st.get("n_total"):
            pr.append("the kernel wrapper did not see the whole record or the end of the shadow interval")
        if info.get("p_target") is None or st.get("par_t") != info.get("p_target") or not info.get("others_unchanged") or st.get("x0_sha") != c.get("x0_sha"):
            pr.append("the tonic input or the initial vector integrated by the kernel differs from the declared tonic state or the accepted initial vector")
        if pr:
            raise RuntimeError("pre-retirement physical gate failed (scratch kept): " + "; ".join(pr))
        cap["info"] = write_export(base, c, cap, force=("nonfinite" if force == "nonfinite" else None))
        sp["info"] = write_spectra(base, c, sp, force=("tie" if force == "tie" else None))
        if phase in RETAIN_STAGE:
            st["info"] = write_stage(base, c, st, info, force=("stage" if force == "stage" else None))
        return dd._rs_retire(base, identity, expected_schema, expected_meta, scratch_root=scratch_root)
    rs.retire = gated_retire


def record_main(case_path, out_dir=None, scratch="production", adapters=True, force=None, pins_phase=None):
    """One record through r1_tdcs.record_tdcs with the tonic wrapper. adapters: the all-parcel export, the spectra and upper-carrier
    demodulation, the kernel wrapper (shadow hash; in the phases of RETAIN_STAGE the stage inputs) and their identities written into the
    result file; otherwise the tonic wrapper and the physical gate only. A case without tonic declaration is the fixture's untreated
    native and runs only without adapters outside production."""
    c = json.load(open(case_path)); ton = (c.get("field") or {}).get("tonic"); phase = phase_of(c) if ton is not None else None; cap = {}; sp = {}; st = {}; info = {}
    if phase is None and (adapters or scratch == "production"):
        raise RuntimeError("a case without tonic declaration runs only as the fixture's untreated native")
    configure(pins_phase or phase or "base"); out_dir = out_dir or OUT[phase]; scratch_root = dict(production=SCRATCH, fixture=FIX_SCRATCH, forced=FORCED_SCRATCH)[scratch]
    install_tonic(info)
    if adapters:
        dt = float(c["dt"]); install_capture(cap); install_spectra(sp, c); install_stage(st, rc.steps(c["onset"]["t_total"], dt), phase in RETAIN_STAGE, dt); install_retention(cap, sp, st, info, phase, force=force)
    else:
        dd.install_gate()
    r = td.record_tdcs(case_path, out_dir=out_dir, scratch_root=scratch_root)
    if r.get("status") == "ok" and phase is not None:
        rp = os.path.join(out_dir, "results", r["id"] + ".json"); res = json.load(open(rp)); res["tonic"] = dict(info)
        if adapters:
            if cap.get("info") is None or sp.get("info") is None or (phase in RETAIN_STAGE and st.get("info") is None):
                res.update(status="failed", error="scratch was retired without the diagnostic export, the spectral file or the stage file")
            else:
                res["diagnostic_export"] = cap["info"]; res["spectral_export"] = sp["info"]; res["shadow_state"] = st.get("shadow")
                res["kernel_boundary"] = dict(par_target=st.get("par_t"), field_target_mv=st.get("u_t"), x0_sha=st.get("x0_sha"), par_others_sha=st.get("par_others_sha"), filter_init_expected=st.get("filter_init_expected"), chunks=st.get("calls"))
                if phase in RETAIN_STAGE:
                    res["stage_inputs"] = st["info"]
        with open(rp + ".tmp", "w") as fh:
            json.dump(res, fh, indent=1, default=rs._jd)
        os.replace(rp + ".tmp", rp); r = res
    return r


# ------------------------------------------------------------------ acceptance (runner side) ---------------------------------------------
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


def spectra_acceptance(c, res, out_dir):
    """Runner side: the spectral file named by the result exists, carries the hashes of the result and of its sidecar, belongs to this
    archive, carries a passed tie to the production demodulation and the frozen declaration, and passes spectra_problems again with the
    summary of the sidecar and the target rows of the result reproduced from the file."""
    info = res.get("spectral_export"); path, side = spec_paths(out_dir, c["id"])
    if not ((c.get("demod") or {}).get("spectra") or {}).get("retain"):
        return ["case does not declare the spectral retention"]
    if not isinstance(info, dict):
        return ["result carries no spectral export"]
    if not os.path.exists(path) or not os.path.exists(side):
        return ["spectral file or its sidecar is missing"]
    sd = json.load(open(side)); pr = []; tie = sd.get("tie") or {}
    if not (rc.sha(path) == info.get("sha256") == sd.get("sha256")):
        pr.append("spectral file hash differs between file, result and sidecar")
    if rc.sha(side) != info.get("sidecar_sha256"):
        pr.append("spectral sidecar differs from the result")
    if not (info.get("record_npz_sha256") == sd.get("record_npz_sha256") == res.get("npz_sha256")):
        pr.append("spectral file is bound to another archive")
    if not (os.path.getsize(path) == info.get("bytes") == sd.get("bytes")):
        pr.append("spectral file size differs")
    if not (tie.get("pass_") is True and tie == info.get("tie") and tie.get("t_bitwise") is True and tie.get("a_max_rel", 1.0) <= TIE_RTOL and tie.get("c_max_rel", 1.0) <= TIE_RTOL):
        pr.append("the tie of the upper-carrier function to the production demodulation is absent or failed")
    if sd.get("declaration") != json.loads(json.dumps(spectra_decl())) or json.loads(json.dumps(c["demod"]["spectra"])) != sd.get("declaration"):
        pr.append("spectral declaration differs from the frozen bands and rules")
    if pr:
        return pr
    pr, facts = spectra_problems(path, os.path.join(out_dir, "records", c["id"]), c)
    if not pr and facts["summary"] != sd.get("summary"):
        pr.append("spectral summary recomputed from the file differs from the sidecar")
    if not pr and target_spectral_rows(facts["summary"]) != info.get("target"):
        pr.append("target rows of the spectral summary differ from the result")
    return pr


def stage_acceptance(c, res, out_dir):
    """Runner side, records with retained stage inputs: the stage file named by the result exists, carries the hashes of the result and of its sidecar, belongs to
    this archive, and passes stage_problems again (the replay is repeated from the file against the series hashes of the sidecar)."""
    info = res.get("stage_inputs"); path, side = stage_paths(out_dir, c["id"])
    if not ((c.get("demod") or {}).get("stage_inputs") or {}).get("retain"):
        return ["case does not declare the retention of stage inputs"]
    if not isinstance(info, dict):
        return ["result carries no stage inputs"]
    if not os.path.exists(path) or not os.path.exists(side):
        return ["stage file or its sidecar is missing"]
    sd = json.load(open(side)); pr = []
    if not (rc.sha(path) == info.get("sha256") == sd.get("sha256")):
        pr.append("stage file hash differs between file, result and sidecar")
    if rc.sha(side) != info.get("sidecar_sha256"):
        pr.append("stage sidecar differs from the result")
    if not (info.get("record_npz_sha256") == sd.get("record_npz_sha256") == res.get("npz_sha256")):
        pr.append("stage file is bound to another archive")
    if not (os.path.getsize(path) == info.get("bytes") == sd.get("bytes")):
        pr.append("stage file size differs")
    if sd.get("closed_loop_series_sha256") != info.get("closed_loop_series_sha256"):
        pr.append("closed-loop series hashes differ between result and sidecar")
    if pr:
        return pr
    pr, facts = stage_problems(path, os.path.join(out_dir, "records", c["id"]), c, series=sd["closed_loop_series_sha256"])
    if not pr and facts.get("par_t") != (res.get("tonic") or {}).get("p_target"):
        pr.append("tonic input of the stage file differs from the result")
    return pr


def tonic_acceptance(c, res, kernel=True):
    """Runner side: the declared tonic state, the increment the worker computed and, with kernel, the input, field and initial vector the kernel integrated."""
    ton = res.get("tonic") or {}; kb = res.get("kernel_boundary") or {}; pr = tonic_problems((c.get("field") or {}).get("tonic")); ts = tonic_state()
    if not (ton.get("dp_per_s") == ts["dp_per_s"] and ton.get("target") == td.TARGET and isinstance(ton.get("p_target_native"), float) and ton["p_target_native"] == ts["p_native_per_s"]
            and ton.get("p_target") == ton["p_target_native"] + ts["dp_per_s"] == ts["p_u_per_s"] and ton.get("others_unchanged") is True):
        pr.append("the result does not carry the declared tonic increment at the target with every other input unchanged")
    if not (ton.get("native_p_sha") == ton.get("case_p_sha") == c.get("p_sha") and ton.get("x0_sha") == ton.get("case_x0_sha") == c.get("x0_sha")):
        pr.append("native input or initial vector of the worker differs from the case hashes")
    if kernel and not (kb.get("par_target") == ton.get("p_target") and kb.get("x0_sha") == c.get("x0_sha") and kb.get("field_target_mv") == c["field"]["u_mv"] and kb.get("filter_init_expected") is True):
        pr.append("the kernel did not integrate the declared tonic input, field and accepted initial vector")
    return pr


def shadow_identity(arm_npz, base_npz, shadow_end):
    """Archive side of the paired shadow identity: the per-segment onset diagnostics of the arm and of its baseline through the shadow
    interval (all-parcel mean filtered rate, mean modal envelope, negative counts) and the initial rates of all parcels, bitwise."""
    with np.load(arm_npz, allow_pickle=False) as a, np.load(base_npz, allow_pickle=False) as b:
        k = int(np.sum(a["onset_t"] <= shadow_end + 1e-9)); eq = {key: bool(np.array_equal(a[key][:k], b[key][:k])) for key in ("onset_t", "onset_rate_mean", "onset_env_mean", "onset_neg", "onset_stage_neg")}
        out = dict(segments=k, field_zero_in_shadow=bool(np.all(a["onset_u"][:k] == 0.0) and np.all(b["onset_u"] == 0.0)), initial_rates_equal=bool(np.array_equal(a["filter_init"], b["filter_init"])),
                   differs_after_onset=bool(not np.array_equal(a["onset_rate_mean"][k:], b["onset_rate_mean"][k:])), **eq)
    out["pass_"] = bool(k > 0 and out["field_zero_in_shadow"] and out["initial_rates_equal"] and out["differs_after_onset"] and all(eq.values())); return out


def shadow_acceptance(c, res, out_dir):
    """Runner side, arms: the worker's shadow-state chain equals that of the baseline it is referenced to, and the archived onset
    diagnostics of the two records agree bitwise through the shadow interval."""
    nr = c["native_reference"]; bd = os.path.dirname(os.path.dirname(os.path.join(rc.ROOT, nr["archive"]))); brp = os.path.join(bd, "results", nr["id"] + ".json")
    if not os.path.exists(brp):
        return ["result of the referenced baseline is missing"]
    bs = (json.load(open(brp)).get("shadow_state") or {}); ss = res.get("shadow_state") or {}; pr = []
    if not (ss.get("chain_sha256") and ss.get("chain_sha256") == bs.get("chain_sha256") and ss.get("state_sha256") == bs.get("state_sha256") and ss.get("links") == bs.get("links") and ss.get("t") == bs.get("t") == c["onset"]["shadow_end"]):
        pr.append("shadow-state chain of the arm differs from that of its baseline")
    si = shadow_identity(os.path.join(out_dir, "records", c["id"] + ".npz"), os.path.join(rc.ROOT, nr["archive"]), c["onset"]["shadow_end"])
    if not si["pass_"]:
        pr.append(f"archived onset diagnostics of the arm and its baseline differ in the shadow interval: {si}")
    return pr


def accept(c, res, out_dir, code, breach):
    """r1_tdcsdose.accept (verify_record, physical gate, result fields against the archive), then the tonic state, the diagnostic export,
    the spectral file and, in the phases of RETAIN_STAGE, the stage inputs with their replay; on an arm, the paired shadow identity with
    its baseline."""
    ok, pr = dd.accept(c, res, out_dir, code, breach)
    if not ok:
        return ok, pr
    pr = list(pr) + tonic_acceptance(c, res) + export_acceptance(c, res, out_dir) + spectra_acceptance(c, res, out_dir); ph = phase_of(c)
    if not isinstance(res.get("shadow_state"), dict) or res["shadow_state"].get("t") != c["onset"]["shadow_end"]:
        pr.append("result carries no shadow-state chain at the end of the shadow interval")
    pr += (stage_acceptance(c, res, out_dir) if ph in RETAIN_STAGE else []) + (shadow_acceptance(c, res, out_dir) if ph != "base" else [])
    return not pr, pr


def plain_accept(c, res, out_dir, code, breach):
    """r1_tdcsdose.accept and, when the case declares the tonic state, the worker's record of the increment (records run without adapters)."""
    ok, pr = dd.accept(c, res, out_dir, code, breach)
    if ok and (c.get("field") or {}).get("tonic") is not None:
        pr = list(pr) + tonic_acceptance(c, res, kernel=False)
    return not pr, pr




# ------------------------------------------------------------------ checks ------------------------------------------------------------
def checks_main(phase="base"):
    """In-process witnesses on the production network (no worker process, no record): frozen sources; the tonic increment; the retention
    kernel against the frozen kernel (text and every output of short runs); the retained row sums against an explicit RK4 step through the
    frozen stage function; the self-replay identity and its power; the tonic term at fixed states; the conjugacy of the tonic and the
    field form at a translated state; the paired shadow identity of U and its arms; segmentation; Kaiti's dense reference; cases; plumbing;
    the tone and leakage test of the spectral functions with the tie of the upper-carrier function to the production demodulation."""
    configure(phase); S = s3.setup(); N = S["net"]["N"]; W = np.asarray(S["net"]["W"], float); csr = S["net"]["csr"]; t = td.TARGET; dt = s3b.DT; K_ = rc.K; dp = tonic_dp(); ts = tonic_state(); mvq = ts["mv_equivalent"]; zQ = np.zeros((1, 0)); h2 = 0.5 * dt; h6 = dt / 6.0
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, spec_notes=SPEC_NOTES, phase=phase, checks={}); ck = rc.steps(0.25, dt); wins = ((0.25, 0.75),)
    refs = {ic: td.reference("plus", ic) for ic in ICS}; P = _td_branch_setup(S, dict(refs[1402]["case"], branch="plus")); G = P["G"]; mv = np.broadcast_to(np.asarray(P["m"], float), (N,)).copy()
    par = np.asarray(P["p"], float); pU = par.copy(); pU[t] = pU[t] + dp; a3, A3, J3 = float(sn._a1[2]), float(sn._A1[2]), float(sn._C1[2])
    def cfg_(u):
        U = np.zeros(N); U[t] = u; return dict(U=U, tgt=t, hp=False, bo_t=0.0)
    def run(p_, u, T, tabs0, t0r=400.0, t1r=600.0, x=None, retain=None, w=(), st=None, **kw):
        """td.run_tdcs with the frozen kernel (retain None) or through the kernel wrapper (True: chunk_tdcs_ret; False: the frozen kernel under the wrapper)."""
        if retain is not None:
            install_stage(st, rc.steps(T, dt), retain, dt, k_start=int(round(tabs0 / dt)))
        try:
            return td.run_tdcs(P["x0"] if x is None else x, zQ, p_, G, P["m"], dt, T, csr, cfg_(u), P["modal"], tabs0, t0r, t1r, windows=w, chunk=ck, **kw)
        finally:
            uninstall_stage()
    def segmented(p_, u, n_seg, seg_s, tabs0, t0r, t1r, retain=None, st=None, x=None):
        """n_seg segments with the neural state and both observation filter states carried across, as r1_tdcs.run_record_tdcs does."""
        if retain is not None:
            install_stage(st, n_seg * rc.steps(seg_s, dt), retain, dt, k_start=int(round(tabs0 / dt)))
        try:
            X = P["x0"] if x is None else x; fst = None; fc = None; fx = None; o = None
            for k in range(n_seg):
                o = td.run_tdcs(X, zQ, p_, G, P["m"], dt, seg_s, csr, cfg_(u), P["modal"], tabs0 + k * seg_s, t0r, t1r, fx_state=fx, fst=fst, fc=fc, chunk=ck); X, fst, fc, fx = o["final"], o["filter_final"], o["fc_final"], o["fx_final"]
            return o
        finally:
            uninstall_stage()
    full = lambda a_, b_: dict(td._cmp_runs(a_, b_, mem=("r", "zp", "raw", "c", "y", "x")), acc_dmin=bool(np.array_equal(a_["acc"]["dmin"], b_["acc"]["dmin"])), acc_smin=bool(np.array_equal(a_["acc"]["smin"], b_["acc"]["smin"])),
                               acc_sneg=bool(np.array_equal(a_["acc"]["sneg"], b_["acc"]["sneg"])), u_last=bool(a_["u_last"] == b_["u_last"]), filter_init=bool(np.array_equal(a_["filter_init"], b_["filter_init"])))
    # 0. frozen sources: the fourteen frozen files at their reviewed hashes, every pin of bc0c9ba and of 3b3cfe4 unchanged, the declared pins added, the accepted arms and the target unchanged,
    #    and no state of the extension or bracket drivers in this process (they are not imported)
    cur = pins(); fz = frozen_hashes(); rel = dd.released_pins(); acc = json.load(open(os.path.join(rc.ROOT, ACCEPTED["manifest"])))["pins"]
    ch_rel = sorted(k for k in rel if cur.get(k) != rel[k]); ch_acc = sorted(k for k in acc if cur.get(k) != acc[k]); added = sorted(set(cur) - set(acc)); want_added = ["manuscript/code/ping/r1_tdcsup.py", REFERENCE["file"]]
    if phase != "base":
        for ic in ICS:
            r_ = base_reference(ic); want_added += [r_["archive"], r_["archive"][:-4] + ".json", os.path.relpath(os.path.join(OUT["base"], "cases", r_["id"] + ".json"), rc.ROOT)]
    arms_ok = bool(all(td.ARMS[a] == v for a, v in dd._RELEASED_ARMS.items()) and all(td.ARMS[a]["u_mv"] == u and not td.ARMS[a]["hp"] for a, u in dd.DOSES) and td.ARMS["native"]["u_mv"] == 0.0
                   and all(td.ARMS[a_] == arm_desc(a_) and td.ARMS[a_]["u_mv"] == U_OF[a_] and not td.ARMS[a_]["hp"] for a_ in ARMS_ALL))
    apart = bool(not {"r1_tdcsext", "r1_tdcsbrk", "r1_tdcsdeep"} & set(sys.modules) and not {"pol150", "pol200", "pol250"} & set(td.ARMS) and td.BLOCK == BLOCK and td.PREFIX == PREFIX_U and td.pins is pins and td.OUT == OUT[phase]
                 and (td.SCRATCH, td.FIX_DIR, td.FIX_SCRATCH) == (SCRATCH, FIX_DIR, FIX_SCRATCH) and all(BLOCK in os.path.basename(p_) for p_ in (ROOT_DIR, SCRATCH, FIX_DIR, FIX_SCRATCH, FORCED_SCRATCH)))
    out["checks"]["frozen_sources"] = dict(frozen=fz, expected=FROZEN, pins_bc0c9ba=len(rel), changed_vs_bc0c9ba=ch_rel, pins_3b3cfe4=len(acc), changed_vs_3b3cfe4=ch_acc, added_pins=added, earlier_arms_unchanged=arms_ok,
                                           arm_added={a_: td.ARMS[a_]["u_mv"] for a_ in ARMS_ALL}, target=td.TARGET, target_label=td.TARGET_LABEL, other_drivers_absent=apart, kernel_functions_are_the_frozen_ones=bool(_coupling is td._coupling and _ramp is td._ramp and _stage_t is td._stage_t),
                                           block_names=dict(BLOCK=td.BLOCK, PREFIX=td.PREFIX, OUT=os.path.relpath(td.OUT, rc.ROOT), SCRATCH=os.path.basename(td.SCRATCH), FIX_DIR=os.path.basename(td.FIX_DIR),
                                                            FIX_SCRATCH=os.path.basename(td.FIX_SCRATCH), FORCED_SCRATCH=os.path.basename(FORCED_SCRATCH)),
                                           pass_=bool(fz == FROZEN and not ch_rel and not ch_acc and added == sorted(want_added) and arms_ok and td.TARGET == 25 and td.TARGET_LABEL == "L_rostralmiddlefrontal" and apart))
    # 0b. dose-independent kernel identity (native bitwise against the accepted kernels): the evidence of 3b3cfe4 on the same frozen worker pins, not repeated
    ack = json.load(open(os.path.join(rc.ROOT, ACCEPTED["checks"]))); nb = ack["checks"]["native_bitwise_accepted_kernels"]
    out["checks"]["kernel_identity_reused"] = dict(file=ACCEPTED["checks"], sha256=rc.sha(os.path.join(rc.ROOT, ACCEPTED["checks"])), release=ACCEPTED["release"], its_pins_equal_current_frozen_worker_pins=bool(ack["pins"] == dd.pins()),
                                                   native_bitwise_accepted_kernels=nb["pass_"], pass_=bool(ack["pins"] == dd.pins() and nb["pass_"] and ack["pass_all"]))
    out["checks"]["export_adapter_unchanged"] = export_block_unchanged()
    # 1. the tonic state from the kernel constants and the pinned isolated-parcel reference
    lhs = a3 * A3 * J3 * dp; rhs = mvq * a3 ** 2; refp = os.path.join(rc.ROOT, REFERENCE["file"]); gref = ts["reference_gain_per_mv"]
    out["checks"]["tonic_increment"] = dict(a3=a3, A3=A3, J3=J3, nodes_constants=[float(nodes.NMM1_a[2]), float(nodes.NMM1_A[2]), float(nodes.NMM1_C[2])], state=ts, p_u_repr=repr(ts["p_u_per_s"]), dp_per_s=dp, dp_repr=repr(dp),
                                            mv_equivalent_repr=repr(mvq), gain_per_mv=ts["g_per_mv"], distance_mv=DISTANCE_MV, distance_recomputed_mv=(ts["I_H_upper_per_s"] - ts["p_u_per_s"] - ts["C_ref_per_s"]) / ts["g_per_mv"],
                                            reference=dict(file=REFERENCE["file"], sha256=rc.sha(refp), pinned_sha256=REFERENCE["sha256"], keys=REFERENCE["keys"], gain_per_mv_in_file=gref, gain_difference=gref - ts["g_per_mv"],
                                                           p_u_with_the_gain_of_the_file=ts["I_H_upper_per_s"] - gref * DISTANCE_MV - ts["C_ref_per_s"],
                                                           note="the gain stored in the file differs from a3 / (A3 J3) in the last place; the worker uses the kernel constants"),
                                            port_gain=rc.B_GAIN, port_term=lhs, translation_term=rhs, port_minus_translation_rel=abs(lhs / rhs - 1.0), p_target_native=float(par[t]), p_target=float(pU[t]),
                                            native_plus_increment_is_p_u=bool(par[t] + dp == ts["p_u_per_s"]), increment_from_equivalent_offset_bitwise=bool(mvq * a3 / (A3 * J3) == dp), native_input_equals_reference=bool(par[t] == ts["p_native_per_s"]),
                                            identity="the port derivative gains a3 A3 J3 dp, which equals the term mv a3^2 that a translation of the input-synapse potential by mv = dp / g removes",
                                            pass_=bool(ts["g_per_mv"] == a3 / (A3 * J3) and (a3, A3, J3) == (float(nodes.NMM1_a[2]), float(nodes.NMM1_A[2]), float(nodes.NMM1_C[2])) and rc.B_GAIN == a3 * A3 * J3 and rc.sha(refp) == REFERENCE["sha256"]
                                                       and ts["p_u_per_s"] == ts["I_H_upper_per_s"] - ts["g_per_mv"] * DISTANCE_MV - ts["C_ref_per_s"] and abs(ts["p_u_per_s"] - 3542.321) < 0.0005 and abs(dp - 3177.732) < 0.0005
                                                       and abs(mvq - 103.276) < 0.0005 and abs(lhs / rhs - 1.0) < 1e-14 and pU[t] == par[t] + dp == ts["p_u_per_s"] and par[t] == ts["p_native_per_s"]
                                                       and np.array_equal(np.delete(pU, t), np.delete(par, t))))
    # 2. retention kernel: text against the frozen kernel, and every output of short runs bitwise with retention on and off
    vd = variant_diff(); rows = {}; caps = {}
    for lab, p_, u, tabs0 in (("native_input_no_field", par, 0.0, 0.0), ("U_no_field_from_start", pU, 0.0, 0.0), ("U_minus1_mid_ramp", pU, -1.0, 499.5), ("U_plus1_plateau", pU, 1.0, 1000.0)):
        st1 = {}; st2 = {}; o0 = run(p_, u, 1.0, tabs0, w=wins); o1 = run(p_, u, 1.0, tabs0, w=wins, retain=True, st=st1); o2 = run(p_, u, 1.0, tabs0, w=wins, retain=False, st=st2); caps[lab] = (st1, o0, p_, u, tabs0)
        r1 = full(o1, o0); r2 = full(o2, o0); r1["pass"] = all(v for k, v in r1.items() if k != "pass"); r2["pass"] = all(v for k, v in r2.items() if k != "pass")
        same_next = int(np.sum(st1["v"][:-1, 4] != st1["v"][1:, 0]))
        rows[lab] = dict(retention_on=r1, wrapper_with_frozen_kernel=r2, steps=int(st1["next"] - st1["k_start"]), retained_finite=bool(np.all(np.isfinite(st1["v"]))), last_row_sum_is_c_last=bool(o0["c_last"][t] == G * st1["v"][-1, 4]),
                         post_step_differs_from_next_stage1=same_next, captured_rate_equals_memory=bool(np.array_equal(st1["raw"], o0["mem"]["raw"][t]) and np.array_equal(st1["r"], o0["mem"]["r"][t]) and np.array_equal(st1["c"], o0["mem"]["c"][t])),
                         shadow_chain_equal_on_off=bool(st1["shadow"] == st2["shadow"]),
                         ok=bool(r1["pass"] and r2["pass"] and np.all(np.isfinite(st1["v"])) and o0["c_last"][t] == G * st1["v"][-1, 4] and same_next == 0
                                 and np.array_equal(st1["raw"], o0["mem"]["raw"][t]) and np.array_equal(st1["r"], o0["mem"]["r"][t]) and np.array_equal(st1["c"], o0["mem"]["c"][t])))
    out["checks"]["retention_kernel"] = dict(text=vd, runs=rows, note="post_step_differs_from_next_stage1 counts steps whose post-step row sum differs from the first-stage row sum of the next step; both are formed from the "
                                                                      "same state, and the target's own rate does not enter its row (zero diagonal)", diagonal_zero=bool(W[t, t] == 0.0),
                                             pass_=bool(vd["pass_"] and all(r_["ok"] for r_ in rows.values())))
    # 3. the retained row sums of the first step against an explicit RK4 step through the frozen stage function (r1_tdcs.stage_once) and numpy arithmetic
    orc = {}
    for lab, (st1, o0, p_, u, tabs0) in caps.items():
        U = cfg_(u)["U"]; al = lambda tt: float(_ramp(tt, 400.0, 600.0)); X0 = np.asarray(P["x0"], float)
        s1 = td.stage_once(X0, zQ, p_, G, P["m"], csr, U, t, False, 0.0, al(tabs0)); s2 = td.stage_once(X0 + h2 * s1["KX"], zQ, p_, G, P["m"], csr, U, t, False, 0.0, al(tabs0 + h2))
        s3_ = td.stage_once(X0 + h2 * s2["KX"], zQ, p_, G, P["m"], csr, U, t, False, 0.0, al(tabs0 + h2)); s4 = td.stage_once(X0 + dt * s3_["KX"], zQ, p_, G, P["m"], csr, U, t, False, 0.0, al(tabs0 + dt))
        X1 = X0 + h6 * (s1["KX"] + 2.0 * s2["KX"] + 2.0 * s3_["KX"] + s4["KX"]); r1 = np.empty(N); td._rates(X1, al(tabs0 + dt) * U, r1); v5 = np.empty(N); _coupling(r1 - mv, csr[0], csr[1], csr[2], v5)
        mine = np.array([s1["v"][t], s2["v"][t], s3_["v"][t], s4["v"][t], v5[t]]); one = run(p_, u, dt * 4, tabs0, x=X0)        # four steps: the smallest whole storage interval of the modal projection
        orc[lab] = dict(retained=st1["v"][0].tolist(), oracle=mine.tolist(), bitwise=bool(np.array_equal(mine, st1["v"][0])), max_abs=float(np.max(np.abs(mine - st1["v"][0]))), state_after_step_bitwise=bool(np.array_equal(one["mem"]["raw"][:, 0], r1)),
                        ok=bool(np.array_equal(mine, st1["v"][0])))
    out["checks"]["stage_oracle_first_step"] = dict(rows=orc, pass_=bool(all(r_["ok"] for r_ in orc.values())))
    # 4. self-replay: the target alone under its retained inputs reproduces the closed loop bitwise over three segments of four chunks; a changed input is detected
    rep_rows = {}
    for lab, p_, u, tabs0, t0r, t1r in (("U_no_field_from_start", pU, 0.0, 0.0, 400.0, 600.0), ("U_minus1_compressed_onset", pU, -1.0, 0.0, 1.0, 2.0), ("U_plus1_compressed_onset", pU, 1.0, 0.0, 1.0, 2.0),
                                         ("U_plus1_plateau", pU, 1.0, 1000.0, 400.0, 600.0)):
        st1 = {}; o1 = segmented(p_, u, 3, 1.0, tabs0, t0r, t1r, retain=True, st=st1); o0 = segmented(p_, u, 3, 1.0, tabs0, t0r, t1r); A = stage_arrays(st1)
        rp = replay_capture(A); eq = dict(raw=bool(np.array_equal(rp["raw"], st1["raw"])), r=bool(np.array_equal(rp["r"], st1["r"])), c=bool(np.array_equal(rp["c"], st1["c"])), x_end=bool(np.array_equal(rp["x_end"], A["x_end"])),
                                          fst_end=bool(np.array_equal(rp["fst_end"], A["fst_end"])), fc_end=bool(np.array_equal(rp["fc_end"], A["fc_end"])),
                                          network_final=bool(np.array_equal(o1["final"], o0["final"]) and np.array_equal(o1["filter_final"], o0["filter_final"]) and np.array_equal(o1["fc_final"], o0["fc_final"])),
                                          target_final=bool(np.array_equal(rp["x_end"][-1], o0["final"][t]) and np.array_equal(rp["fst_end"], o0["filter_final"][t]) and np.array_equal(rp["fc_end"], o0["fc_final"][t])))
        k_ = A["v"].shape[0] // 2; det = {}
        for nm, fac in (("one_ulp", None), ("1e-12", 1e-12), ("1e-9", 1e-9), ("1e-6", 1e-6)):
            B = dict(A, v=A["v"].copy()); B["v"][k_, 2] = np.nextafter(B["v"][k_, 2], np.inf) if fac is None else B["v"][k_, 2] * (1.0 + fac); rb = replay_capture(B)
            C = dict(A, par_t=np.array([np.nextafter(float(A["par_t"][0]), np.inf) if fac is None else float(A["par_t"][0]) * (1.0 + fac)])); rc_ = replay_capture(C)
            det[nm] = dict(stage_input=bool(not (np.array_equal(rb["raw"], st1["raw"]) and np.array_equal(rb["x_end"], A["x_end"]))), unchanged_before=bool(np.array_equal(rb["raw"][:k_], st1["raw"][:k_])),
                           tonic_input=bool(not (np.array_equal(rc_["raw"], st1["raw"]) and np.array_equal(rc_["x_end"], A["x_end"]))))
        rep_rows[lab] = dict(steps=int(rp["steps"]), stored=int(rp["stored"]), chunks=int(A["chunks"].shape[0]), bitwise=eq, field_end_mv=float(o1["u_last"]), relative_change_detected=det,
                             ok=bool(all(eq.values()) and det["1e-6"]["stage_input"] and det["1e-6"]["unchanged_before"] and det["1e-9"]["tonic_input"]))
    out["checks"]["self_replay_identity"] = dict(rows=rep_rows, scope="identity of the replay with the closed loop under the unchanged target, its recorded initial state, tonic input and field protocol; it is no bound on a "
                                                                        "replay under changed conditions. relative_change_detected: one stage input of one step (third stage, mid-run) or the tonic input is changed "
                                                                        "by one unit in the last place or by the given relative amount; a change too small to alter the trajectory in double precision leaves the "
                                                                        "replay identical, which is the identity and not a missed detection", pass_=bool(all(r_["ok"] for r_ in rep_rows.values())))
    # 5. the tonic term at fixed states: only the port derivative of the target changes, by K a3 A3 J3 dp; rates, delivered deviations and row sums are bitwise those of the production kernel
    nat = run(par, 0.0, 1.0, 0.0); Xf = nat["final"]; po = td.stage_prod(Xf, par, G, P["m"], csr); fo = td.stage_once(Xf, zQ, pU, G, P["m"], csr, np.zeros(N), t, False, 0.0, 0.0); d = fo["KX"] - po["KX"]
    msk = np.ones((N, 10), bool); msk[t, rc.PORT] = False; exp_ = K_ * a3 * A3 * J3 * dp
    out["checks"]["tonic_fixed_state_witness"] = dict(port_index=rc.PORT, port_derivative_change=float(d[t, rc.PORT]), expected=float(exp_), rel_err=float(abs(d[t, rc.PORT] / exp_ - 1.0)), every_other_entry_bitwise=bool(np.all(fo["KX"][msk] == po["KX"][msk])),
                                                      rates_bitwise=bool(np.array_equal(fo["a"], po["a"])), delivered_bitwise=bool(np.array_equal(fo["y"], po["y"])), row_sums_bitwise=bool(np.array_equal(fo["v"], po["v"])),
                                                      pass_=bool(abs(d[t, rc.PORT] / exp_ - 1.0) < 1e-12 and np.all(fo["KX"][msk] == po["KX"][msk]) and np.array_equal(fo["a"], po["a"]) and np.array_equal(fo["y"], po["y"]) and np.array_equal(fo["v"], po["v"])))
    # 6. conjugacy witness (translated state, separate from every production start): tonic form at the state translated by the equivalent offset of U against the field form at that offset, right-hand side and a 1-s plateau trajectory
    U2 = cfg_(mvq)["U"]; Xt = Xf.copy(); Xt[t, 4] = Xt[t, 4] + mvq
    ff = td.stage_once(Xf, zQ, par, G, P["m"], csr, U2, t, False, 0.0, 1.0); tf = td.stage_once(Xt, zQ, pU, G, P["m"], csr, np.zeros(N), t, False, 0.0, 0.0); sc_ = float(np.max(np.abs(ff["KX"])))
    of = run(par, mvq, 1.0, 1000.0, x=Xf); ot = run(pU, 0.0, 1.0, 1000.0, x=Xt); ou = run(pU, 0.0, 1.0, 1000.0, x=Xf); back = ot["final"].copy(); back[t, 4] = back[t, 4] - mvq
    cj = dict(mv_equivalent=mvq, tolerances=dict(CONJ_TOL), rhs_max_abs=float(np.max(np.abs(tf["KX"] - ff["KX"]))), rhs_scale=sc_, rhs_max_rel=float(np.max(np.abs(tf["KX"] - ff["KX"])) / sc_), rate_max_abs=float(np.max(np.abs(tf["a"] - ff["a"]))), delivered_max_abs=float(np.max(np.abs(tf["y"] - ff["y"]))),
              trajectory_s=1.0, state_max_abs=float(np.max(np.abs(back - of["final"]))), state_scale=float(np.max(np.abs(of["final"]))), rate_trajectory_max_abs=float(np.max(np.abs(ot["mem"]["raw"] - of["mem"]["raw"]))),
              target_rate_trajectory_max_abs=float(np.max(np.abs(ot["mem"]["raw"][t] - of["mem"]["raw"][t]))), filtered_incoming_max_abs=float(np.max(np.abs(ot["mem"]["c"] - of["mem"]["c"]))),
              untranslated_start_rate_max_abs=float(np.max(np.abs(ou["mem"]["raw"] - of["mem"]["raw"]))),
              note="tolerance witness, not a bitwise identity: the two forms add the same terms in another order, and the translation is the equivalent offset of U, about 103 mV. The tolerances of CONJ_TOL were declared after "
                   "measurement at this offset. The untranslated start is the form of the production U records, which are not translated copies of a "
                   "field history; its difference from the field form shows that the witness can fail")
    cj["pass_"] = bool(cj["rhs_max_rel"] < CONJ_TOL["rhs_rel"] and cj["rate_max_abs"] < CONJ_TOL["rate_abs"] and cj["state_max_abs"] < CONJ_TOL["state_abs"] and cj["rate_trajectory_max_abs"] < CONJ_TOL["rate_trajectory_abs"]
                       and cj["untranslated_start_rate_max_abs"] > CONJ_TOL["untranslated_min"]); out["checks"]["conjugacy_witness"] = cj
    # 7. paired shadow identity of U and each arm, both initial conditions: every output bitwise before the ramp; across the end of the shadow interval the state chain agrees and the records then differ
    sh = {}
    for ic in ICS:
        Bi = _td_branch_setup(S, dict(refs[ic]["case"], branch="plus")); x0 = Bi["x0"]; pi_ = np.asarray(Bi["p"], float).copy(); pi_[t] = pi_[t] + dp; sb = {}; sn_ = {}; hk = rc.steps(0.5, dt); per = {}
        b0 = run(pi_, 0.0, 1.0, 0.0, x=x0, w=wins); b1 = run(pi_, 0.0, 1.0, 399.5, x=x0, retain=True, st=sb); n1 = run(np.asarray(Bi["p"], float), 0.0, 1.0, 399.5, x=x0, retain=False, st=sn_)
        for arm_ in ARMS_ALL:
            sa = {}; a0 = run(pi_, U_OF[arm_], 1.0, 0.0, x=x0, w=wins); r0 = full(a0, b0); r0["field_zero"] = bool(a0["u_last"] == 0.0); a1 = run(pi_, U_OF[arm_], 1.0, 399.5, x=x0, retain=False, st=sa)
            per[arm_] = dict(first_second=r0, before_onset_bitwise=bool(np.array_equal(a1["mem"]["raw"][:, :hk], b1["mem"]["raw"][:, :hk]) and np.array_equal(a1["mem"]["y"][:, :hk], b1["mem"]["y"][:, :hk])),
                             differs_after_onset=bool(not np.array_equal(a1["mem"]["raw"][:, hk:], b1["mem"]["raw"][:, hk:])), first_differing_step_after_shadow_end=int(np.flatnonzero(np.any(a1["mem"]["raw"] != b1["mem"]["raw"], axis=0))[0] - hk),
                             chain_equal=bool(sa["shadow"] == sb["shadow"] and sa["shadow"]["t"] == 400.0), chain_links=sa["shadow"]["links"], chain_differs_for_native_input=bool(sn_["shadow"]["chain_sha256"] != sa["shadow"]["chain_sha256"]),
                             ok=bool(all(r0.values()) and np.array_equal(a1["mem"]["raw"][:, :hk], b1["mem"]["raw"][:, :hk]) and not np.array_equal(a1["mem"]["raw"][:, hk:], b1["mem"]["raw"][:, hk:]) and sa["shadow"] == sb["shadow"]
                                     and sn_["shadow"]["chain_sha256"] != sa["shadow"]["chain_sha256"]))
        sh[str(ic)] = dict(per, ok=bool(all(v["ok"] for v in per.values())))
    out["checks"]["paired_shadow_identity"] = dict(sh, note="first_second: each arm against U over the first second of the record, every stored array and accumulator; then a run across the end of the shadow interval (399.5 to 400.5 s "
                                                          "of the production onset) from the same state", pass_=bool(all(v["ok"] for v in sh.values())))
    # 8. segmentation across the ramp midpoint in the tonic state: one 1-s run equals two 0.5-s segments
    seg = {}; ck2 = ck
    for lab, u0 in (("U", 0.0), ("U_minus1", -1.0), ("U_plus1", 1.0)):
        cf_ = cfg_(u0); a1 = td.run_tdcs(P["x0"], zQ, pU, G, P["m"], dt, 1.0, csr, cf_, P["modal"], 499.5, 400.0, 600.0, chunk=ck2); s1 = td.run_tdcs(P["x0"], zQ, pU, G, P["m"], dt, 0.5, csr, cf_, P["modal"], 499.5, 400.0, 600.0, chunk=ck2)
        s2 = td.run_tdcs(s1["final"], s1["Q_final"], pU, G, P["m"], dt, 0.5, csr, cf_, P["modal"], 500.0, 400.0, 600.0, fx_state=s1["fx_final"], fst=s1["filter_final"], fc=s1["fc_final"], chunk=ck2)
        e = dict(final=bool(np.array_equal(a1["final"], s2["final"])), fst=bool(np.array_equal(a1["filter_final"], s2["filter_final"])), fc=bool(np.array_equal(a1["fc_final"], s2["fc_final"])), u_last=bool(a1["u_last"] == s2["u_last"]),
                 **{f"mem_{k}": bool(np.array_equal(a1["mem"][k], np.concatenate([s1["mem"][k], s2["mem"][k]], 1))) for k in ("r", "zp", "raw", "c", "y", "x")})
        e["pass"] = all(e.values()); seg[lab] = e
    out["checks"]["segmentation_mid_ramp"] = dict(seg, pass_=all(e["pass"] for e in seg.values()))
    # 9. Kaiti's independent dense reference with the tonic vector, U and its two arms at three onset weights (production SC and a small nonsymmetric matrix); the increment also as her additive input term
    sys.path.insert(0, os.path.join(rc.NOTES, "2026-11-27_kaiti_tdcs_plan")); import field_reference as fr
    rng = np.random.default_rng(486); Ns = 5; Wsm = rng.uniform(0.1, 1.0, (Ns, Ns)) * (rng.uniform(size=(Ns, Ns)) < 0.8); np.fill_diagonal(Wsm, 0.0); Wsm[1, 2] = 0.0; Wsm[2, 1] = 0.7; csr_s = rc.csr(Wsm); ts_ = 2; sel = [3, 10, 25, 40, 70]; orows = []
    for lab, Xo, po_, mo_, Wo, csro, to_ in (("small_nonsymmetric", Xf[sel], par[sel], mv[sel], Wsm, csr_s, ts_), ("production_sc", Xf, par, mv, W, csr, t)):
        No = Xo.shape[0]; pt = po_.copy(); pt[to_] = pt[to_] + dp; add = np.zeros(No); add[to_] = dp
        for al in (0.0, 0.43, 1.0):
            for an, u0 in (("U", 0.0), ("U_minus1", -1.0), ("U_plus1", 1.0)):
                Uo = np.zeros(No); Uo[to_] = u0; mine = td.stage_once(Xo, zQ, pt, G, mo_, csro, Uo, to_, False, 0.0, al); kw = dict(target=to_, acceleration=rc.K, field_mv=al * u0, highpass=False, onset=al, q_target=None, baseline_rate=None, pole_rad_s=float(fq.WC))
                ref = fr.reference_field(Xo, pt, Wo, G, mo_, noise_rate=np.zeros(No), **kw); ref2 = fr.reference_field(Xo, po_, Wo, G, mo_, noise_rate=add, **kw)
                e_rhs = float(np.max(np.abs(mine["KX"] - ref["rhs"])) / np.max(np.abs(ref["rhs"]))); e_add = float(np.max(np.abs(mine["KX"] - ref2["rhs"])) / np.max(np.abs(ref2["rhs"]))); e_y = float(np.max(np.abs(mine["y"] - ref["delivered"]))); e_r = float(np.max(np.abs(mine["a"] - ref["rate"])))
                orows.append(dict(matrix=lab, state=an, a=al, rhs_rel=e_rhs, rhs_rel_increment_as_additive_input=e_add, delivered_abs=e_y, rate_abs=e_r, ok=bool(e_rhs < 1e-12 and e_add < 1e-12 and e_y < 1e-14 and e_r < 1e-14)))
    out["checks"]["independent_reference"] = dict(source="notes/2026-11-27_kaiti_tdcs_plan/field_reference.py", source_sha256=rc.sha(os.path.join(rc.NOTES, "2026-11-27_kaiti_tdcs_plan", "field_reference.py")),
                                                  rows=orows, max_rhs_rel=max(r_["rhs_rel"] for r_ in orows), pass_=bool(all(r_["ok"] for r_ in orows)))
    # 10. cases: declared keys only against the native; against the accepted +1.00 mV case of 3b3cfe4 exactly identity, arm, dose where it differs, tonic state and retention metadata (arms: also the reference)
    base = up_cases("base"); accd = {ic: json.load(open(os.path.join(rc.ROOT, ACCEPTED["case"].format(ic=ic)))) for ic in ICS}; real_arm = phase != "base"; arm = []
    for ph in ARM_PHASES:
        if real_arm:
            arm += arm_cases(ph)
        else:                                                                   # preview: the references are named, their hashes exist only after the base phase
            for i, ic in enumerate(ICS):
                arm += up_cases(ph, nrefs={("plus", ic): dict(id=base[i]["id"], archive=os.path.relpath(os.path.join(OUT["base"], "records", base[i]["id"] + ".npz"), rc.ROOT), npz_sha256=None, case_sha256=None, branch="plus",
                                                               realization=ic, self=False, rule="preview: the hashes of the U baseline are entered when the arm queue is planned")}, ics=(ic,))
    cases = base + arm; ids = [c["id"] for c in cases]; probs = {c["id"]: td.case_problems(c, refs[c["ic"]]["case"]) for c in cases}; diffs = {c["id"]: sorted(dd.deep_diff(c, accd[c["ic"]])) for c in cases}
    allowed = {c["id"]: ((ALLOWED_VS_ACCEPTED - ({"field.u_mv"} if c["field"]["u_mv"] == accd[c["ic"]]["field"]["u_mv"] else set())) | (ALLOWED_REFERENCE if c["filter"]["arm"] != "native" else set())) for c in cases}
    beyond = {k: sorted(set(v) - allowed[k]) for k, v in diffs.items()}
    used = []; own = tuple(os.path.abspath(p_) for p_ in (ROOT_DIR, FIX_DIR, FIX_SCRATCH, SCRATCH, FORCED_SCRATCH))
    for root in (rc.NOTES, rc.SCRATCH):
        for dp_, dn, fn in os.walk(root):
            if not os.path.abspath(dp_).startswith(own):
                used += [os.path.relpath(os.path.join(dp_, f), rc.ROOT) for f in fn if any(i in f for i in ids)]
    order = [(c["ic"], c["filter"]["arm"], c["field"]["u_mv"]) for c in cases]; want = [(ic, "native", 0.0) for ic in ICS] + [(ic, a_, U_OF[a_]) for ph in ARM_PHASES for ic in ICS for a_ in PHASE_ARMS[ph]]
    nref_base = all(c["native_reference"]["npz_sha256"] == refs[c["ic"]]["npz_sha256"] == accd[c["ic"]]["native_reference"]["npz_sha256"] and c["native_reference"]["archive"] == accd[c["ic"]]["native_reference"]["archive"] for c in base)
    bid = {c["ic"]: c["id"] for c in base}; nref_arm = all(c["native_reference"]["id"] == bid[c["ic"]] and c["native_reference"]["self"] is False for c in arm)
    out["checks"]["cases"] = dict(ids=ids, order=order, problems_vs_native=probs, accepted_case=ACCEPTED["case"], differences_vs_accepted_pol100=diffs, beyond_declared=beyond, declared_tonic=tonic_decl(), declared_retention={ph: export_decl(ph) for ph in PHASES},
                                  unused_elsewhere=used, base_references_are_the_accepted_natives=nref_base, arm_references_are_the_baselines=nref_arm, arm_cases=("referenced to the accepted U baselines" if real_arm else "preview without reference hashes"),
                                  onset_schedule=("the accepted schedule of the native case" if ONSET_SCHED is None else ONSET_SCHED), phase_arms={ph: list(a_) for ph, a_ in PHASE_ARMS.items()}, retain_stage=list(RETAIN_STAGE),
                                  pass_=bool(len(cases) == len(want) and order == want and len(set(ids)) == len(want) and all(not v for v in probs.values()) and all(not v for v in beyond.values()) and all(set(diffs[c["id"]]) == allowed[c["id"]] for c in cases)
                                             and not used and nref_base and nref_arm and all(c["field"]["tonic"] == tonic_decl() and not c["filter"]["hp"] and c["field"]["target"] == c["filter"]["target"] == t and c["block"] == f"fit_{BLOCK}"
                                                                                               and c["x0_sha"] == refs[c["ic"]]["case"]["x0_sha"] and c["p_sha"] == refs[c["ic"]]["case"]["p_sha"] for c in cases)
                                             and all(c["demod"] == export_decl(phase_of(c)) for c in cases)))
    # 11. plumbing of every case through the worker setup with the tonic wrapper and the kernel wrapper: verified initial vector, tonic vector, field, reference, and the conventions of the start
    plumb = {}; conv = None
    for c in cases:
        info = {}; st1 = {}; ic = c["ic"]; has_ref = bool(c["native_reference"].get("npz_sha256"))
        install_tonic(info)
        try:
            if has_ref:
                Bs = td.branch_setup(S, c); mu, rinfo = td.reference_mu(c)
            else:                                                               # the reference of a preview arm does not exist yet: the setup of its baseline, which carries the same tonic state
                Bs = td.branch_setup(S, base[ICS.index(ic)]); mu, rinfo = None, dict(id=None)
        finally:
            td.branch_setup = _td_branch_setup
        cfg = td.intervention(c, Bs["m"], N); install_stage(st1, 8, True, dt, k_start=0)
        try:
            o = td.run_tdcs(Bs["x0"], zQ, Bs["p"], Bs["G"], Bs["m"], dt, 0.002, csr, cfg, Bs["modal"], 0.0, c["onset"]["shadow_end"], c["onset"]["ramp_end"])
        finally:
            uninstall_stage()
        op = td.run_tdcs(Bs["x0"], zQ, Bs["p"], Bs["G"], Bs["m"], dt, 0.002, csr, cfg, Bs["modal"], 1000.0, c["onset"]["shadow_end"], c["onset"]["ramp_end"]); r0 = np.empty(N); td._rates(np.asarray(Bs["x0"], float), np.zeros(N), r0)
        with np.load(refs[ic]["path"]) as zn:
            ir = dict(equal_native_archive=bool(np.array_equal(r0, zn["filter_init"])))
        row = dict(ic=ic, arm=c["filter"]["arm"], p_target_native=info["p_target_native"], dp_per_s=info["dp_per_s"], p_target=info["p_target"], others_unchanged=info["others_unchanged"], kernel_par_target=st1["par_t"],
                   x0_sha=s3.sha_arr(Bs["x0"]), kernel_x0_sha=st1["x0_sha"], case_x0_sha=c["x0_sha"], native_case_x0_sha=refs[ic]["case"]["x0_sha"], x0_shape=list(np.shape(Bs["x0"])),
                   x0_target=[float(x_) for x_ in np.asarray(Bs["x0"], float)[t]], initial_rates=ir, initial_rate_target=float(r0[t]), filter_init_expected=st1["filter_init_expected"], u_target=float(cfg["U"][t]),
                   others_zero=bool(np.count_nonzero(cfg["U"]) <= 1), field_at_start=float(o["u_last"]), field_at_plateau=float(op["u_last"]), reference=rinfo.get("id"), mu_assessed=(int(np.isfinite(mu).sum()) if mu is not None else None))
        row["ok"] = bool(info["p_target"] == info["p_target_native"] + dp == st1["par_t"] == ts["p_u_per_s"] and info["others_unchanged"] and row["x0_sha"] == row["kernel_x0_sha"] == row["case_x0_sha"] == row["native_case_x0_sha"]
                         and ir["equal_native_archive"] and st1["filter_init_expected"] and cfg["U"][t] == U_OF[c["filter"]["arm"]] and o["u_last"] == 0.0 and op["u_last"] == U_OF[c["filter"]["arm"]]
                         and (rinfo.get("id") == c["native_reference"]["id"] if has_ref else True))
        plumb[c["id"]] = row
        conv = conv or dict(initial_vector="the accepted full neural initial vector of the initial condition (r1_stage3.initial_state through r1_stage3b.setup_auto), 82 x 10, unchanged; its SHA-256 is the case's x0_sha",
                            target_filter_state="none (arm without the target high-pass: the cascade state is empty)",
                            observation_filters="the 5-Hz rate filter of every parcel starts at the steady state of its initial rate S(x0 + x2 + x4), the incoming-input filter at the steady state of G W (r(0) - m); "
                                                "the tonic vector is not filtered and enters X = 270 r_f + p + C_f directly",
                            projection="modal projection on the chart of the native input at the unpolarized fixed point; under the tonic state it is a labeled diagnostic, not a physical amplitude",
                            field="zero through the shadow interval, cosine onset weight between shadow_end and ramp_end, constant after", time="sample k of a stored series lies at (k + 1) times its storage interval")
    out["checks"]["plumbing_and_initial_vectors"] = dict(rows=plumb, conventions=conv, note="initial_rates compares S(x0 + x2 + x4) of the vector used here with the archived filter_init of the accepted native "
                                                                                                                  "record of the same initial condition", pass_=all(v["ok"] for v in plumb.values()))
    # 12. the spectral functions: tone and leakage test on synthetic signals, the upper-carrier demodulation of known tones, and the tie of the new function to the production demodulation at 40.8 Hz
    out["checks"]["spectral_tone_and_leakage"] = spectral_checks()
    out["pins"] = pins(); out["spec_pins"] = td.spec_pins(); out["driver_sha256"] = rc.sha(os.path.abspath(__file__)); out["frozen"] = fz; out["free_gb"] = s3b.free_gb()
    out["other_workers"] = td.other_workers(); out["memory_level"] = dd.mem_level()
    out["pass_all"] = bool(all(v.get("pass_", v.get("pass", False)) for v in out["checks"].values()))
    os.makedirs(OUT[phase], exist_ok=True); json.dump(out, open(os.path.join(OUT[phase], "checks.json"), "w"), indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    print(json.dumps({k: v.get("pass_", v.get("pass")) for k, v in out["checks"].items()}, indent=1)); print("pass_all", out["pass_all"]); return out


# ------------------------------------------------------------------ fixture -------------------------------------------------------------
def regime_row(Z, Zr, t, bands):
    """Target regime of a fixture record against its reference record, per window: rate, gamma ridge, carrier, passband. Diagnostic.
    screen_ratio is the statistic of the frozen regime-review screen (the 25-60 Hz band of fast_bandpow, raw rate, target over reference)."""
    gi = [i for i, b in enumerate(bands) if list(b) == [25.0, 60.0]]; sr = (Z["fast_bandpow"][:, 0, gi[0], t] / Zr["fast_bandpow"][:, 0, gi[0], t]) if len(gi) == 1 else np.full(Z["rate_window"].shape[0], np.nan)
    return dict(screen_ratio_25_60=sr.tolist(), screen_ratio_inside_frozen_bounds=[bool(0.1 <= x_ <= 10.0) for x_ in sr], frozen_bounds=[0.1, 10.0],
                target_mean_rate=Z["rate_window"][:, t, 0].tolist(), reference_mean_rate=Zr["rate_window"][:, t, 0].tolist(), target_rate_rms=Z["rate_window"][:, t, 1].tolist(), reference_rate_rms=Zr["rate_window"][:, t, 1].tolist(),
                target_rate_min_max=Z["rate_window"][:, t, 2:4].tolist(), ridge_f=Z["ridge_f"][:, t].tolist(), reference_ridge_f=Zr["ridge_f"][:, t].tolist(), ridge_p=Z["ridge_p"][:, t].tolist(), reference_ridge_p=Zr["ridge_p"][:, t].tolist(),
                car_f=Z["car_f"][:, t].tolist(), car_f_status=Z["car_f_status"][:, t].tolist(), car_amp=Z["car_amp"][:, t].tolist(), car_amp_cv=Z["car_amp_cv"][:, t].tolist(), car_slips=Z["car_slips"][:, t].tolist(), car_rel=Z["car_rel"][:, t].tolist(),
                reference_car_f=Zr["car_f"][:, t].tolist(), reference_car_amp=Zr["car_amp"][:, t].tolist(), gamma_power_rate=Z["tgt_spec"][:, 0, 5].tolist(), reference_gamma_power_rate=Zr["tgt_spec"][:, 0, 5].tolist(),
                window_periodogram_25_60_ratio=(Z["tgt_spec"][:, 0, 5] / Zr["tgt_spec"][:, 0, 5]).tolist(),
                crossing_carrier_status=Z["carrier_status"][:, t].tolist(), reference_crossing_carrier_status=Zr["carrier_status"][:, t].tolist(), mean_drive=Z["mean_drive"][:, t].tolist(), reference_mean_drive=Zr["mean_drive"][:, t].tolist(),
                delivered_mean=Z["delivered_mean"][:, t].tolist(), reference_delivered_mean=Zr["delivered_mean"][:, t].tolist(), mu_eff_status=Z["mu_eff_status"][:, t].tolist(), mu_eff_span=Z["mu_eff_span"][:, t].tolist(),
                bold_status_target=int(Z["bold_status"][t]), bold_mu_target=float(Z["bold_mu"][t]), cn_mu_target=float(Z["cn_mu"][t]),
                rates_all_nodes=dict(pyramidal_min=float(Z["rate_window"][:, :, 2].min()), pyramidal_max=float(Z["rate_window"][:, :, 3].max()), sigmoid_range=[0.0, float(nodes.R_MAX)],
                                     inside_sigmoid_range=bool(Z["rate_window"][:, :, 2].min() >= 0.0 and Z["rate_window"][:, :, 3].max() <= nodes.R_MAX)),
                demodulation_passband=dict(passband_hz=list(PASSBAND_HZ), stop_hz=[qn.F0_HZ - qn.STOP_HZ, qn.F0_HZ + qn.STOP_HZ], target_carrier_inside=bool(np.all((Z["ridge_f"][:, t] > PASSBAND_HZ[0]) & (Z["ridge_f"][:, t] < PASSBAND_HZ[1]))),
                                           margin_hz=float(min(np.min(Z["ridge_f"][:, t] - PASSBAND_HZ[0]), np.min(PASSBAND_HZ[1] - Z["ridge_f"][:, t]))), all_nodes_ridge_f=[float(Z["ridge_f"].min()), float(Z["ridge_f"].max())],
                                           note="ridge_f is the Welch gamma ridge of the raw rate (30-50 Hz search band), independent of the demodulation; car_f is the demodulated carrier estimate"),
                onset=dict(t=Z["onset_t"].tolist(), all_parcel_rate_mean=Z["onset_rate_mean"].tolist(), all_parcel_envelope_mean=Z["onset_env_mean"].tolist(), field_mv=Z["onset_u"].tolist()),
                note="diagnostic, not gating: a regime change under the tonic state or the offset is an outcome, not an implementation failure")


def fixture_main(phase="base"):
    """Compressed full-worker records in the scratch folder (shadow 40 s, ramp 40-60 s, 300 s, windows [100, 200), [200, 300)) on the reviewed
    coordinator (two workers, 20-s stagger, second-start memory gate open for these small records, every runtime guard at its production
    value), per initial condition: the untreated native of this worker under its own normalization, which stands in for the accepted
    block-N native; the U baseline with export, spectra and stage inputs, referenced to it; the -1.00 mV and +1.00 mV arms with export and
    spectra, referenced to the U baseline; the U baseline and both arms replayed through the plain worker (tonic wrapper and physical gate
    only) and compared array by array; and the U baseline of IC 1402 with one retained stage input altered, which must fail before
    retirement, keep its scratch and archive and be refused. phase names the pins the evidence is bound to and the folder that receives
    fixture.json."""
    import r1_tdcsdose_run as dr
    configure(phase); workers = td.other_workers()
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
        return dict(id=c["id"], case=c, cp=cp, dir=d, cmd=[sys.executable, os.path.abspath(__file__), cmd, cp, d, phase], log=os.path.join(d, c["id"] + ".out"), kind=cmd)
    def on_start(j, n, lvl):
        led.add(kind="job_start", job=j["id"], dir=os.path.relpath(j["dir"], FIX_DIR), concurrent=n + 1, memory_level=lvl)
    def on_done(j, code, rss, breach, t0):
        rp = os.path.join(j["dir"], "results", j["id"] + ".json"); res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=breach or f"exit {code}")
        row = dict(id=j["id"], arm=j["case"]["filter"]["arm"], ic=j["case"].get("ic"), tonic_declared=bool((j["case"].get("field") or {}).get("tonic")), cmd=j["kind"], dir=os.path.relpath(j["dir"], FIX_DIR), exit_code=code, breach=breach,
                   rss_monitor_max_gb=rss, monitor_wall_s=time.time() - t0,
                   **{k: res.get(k) for k in ("status", "error", "witnesses", "retention", "timings_s", "wall_s", "peak_rss_bytes", "physical_ok_nodes", "negative_delivered_rate_samples", "delivered_min", "fixed_normalization", "spectral_export",
                                              "npz_sha256", "scratch_kept", "diagnostic_export", "stage_inputs", "shadow_state", "tonic", "kernel_boundary", "rss_now_gb")})
        root = FORCED_SCRATCH if j["kind"] == "record_fixture_forced" else FIX_SCRATCH
        row["scratch_left"] = sorted(glob.glob(os.path.join(root, j["id"] + "_*"))); ok = bool(res.get("status") == "ok" and code == 0 and breach is None and not row["scratch_left"])
        full_ = j["kind"] == "record_fixture"; ok2, pr2 = (accept if full_ else plain_accept)(j["case"], res, j["dir"], code, breach)
        row["acceptance"] = dict(by=("r1_tdcsup.accept" if full_ else "r1_tdcsup.plain_accept (r1_tdcsdose.accept and the worker's tonic record)"), ok=ok2, problems=pr2); ok = ok and ok2
        if not ok:
            row["traceback"] = (res.get("traceback") or "")[-3000:]
        rows.append(row); return ok, ([] if ok else [f"{j['id']} refused"]), dict(kind="job_done" if ok else "job_failed", job=j["id"], dir=row["dir"], exit_code=code, rss_monitor_max_gb=rss, breach=breach,
                                                                                  diagnostic_export_sha256=(res.get("diagnostic_export") or {}).get("sha256"), spectral_export_sha256=(res.get("spectral_export") or {}).get("sha256"), stage_inputs_sha256=(res.get("stage_inputs") or {}).get("sha256"),
                                                                                  shadow_chain_sha256=(res.get("shadow_state") or {}).get("chain_sha256"))
    def run_phase(name, jobs, workers=dd.WORKERS):
        st = dr.schedule(jobs, led, time.time() + 3600.0, lambda j, n: None, on_start, on_done, workers=workers, stagger_s=20.0, mem_start2=0)
        phases.append(dict(phase=name, jobs=[j["id"] for j in jobs], workers=workers, max_concurrent=st["max_conc"], overlaps=dd.overlap(st), stop=st["stop"], resource_stop=st["resource_stop"],
                           sum_rss_peak_gb=st["sum_rss_peak_gb"], memory_level_min=st["mem_level_min"], samples=st["samples"], max_sample_gap_s=st["max_sample_gap_s"])); return st["stop"] is None
    def ref_entry(c, d, rule):
        ap = os.path.join(d, "records", c["id"] + ".npz")
        return dict(id=c["id"], archive=os.path.relpath(ap, rc.ROOT), npz_sha256=rc.sha(ap), case_sha256=rc.sha(os.path.join(d, "cases", c["id"] + ".json")), branch="plus", realization=c["ic"], self=False, rule=rule)
    nat = {}; base = {}; arm = {}; wit = {}; forced = None; t = td.TARGET; plain = os.path.join(FIX_DIR, "plain")
    for ic in ICS:
        nat[ic] = dict(fixture_native_case(ic), release="fixture")
    ok = run_phase("untreated natives (plain worker, own normalization)", [job(nat[ic], "record_fixture_plain") for ic in ICS])
    if ok:
        for ic in ICS:
            base[ic] = dict(up_cases("base", td.FIX_SCHED, nrefs={("plus", ic): ref_entry(nat[ic], FIX_DIR, "fixture: the untreated native of this worker stands in for the accepted block-N native")}, ics=(ic,))[0], release="fixture")
        ok = run_phase("U baselines with export, spectra and stage inputs", [job(base[ic], "record_fixture") for ic in ICS])
    if ok:
        for ic in ICS:
            for ph in ARM_PHASES:
                for c in up_cases(ph, td.FIX_SCHED, nrefs={("plus", ic): ref_entry(base[ic], FIX_DIR, "fixture: the fixture U baseline of this initial condition")}, ics=(ic,)):
                    arm[(c["filter"]["arm"], ic)] = dict(c, release="fixture")
        ok = run_phase("arms with export and spectra", [job(arm[(a_, ic)], "record_fixture") for a_ in ARMS_ALL for ic in ICS])
    if ok:
        ok = run_phase("replay through the plain worker", [job(base[ic], "record_fixture_plain", plain) for ic in ICS] + [job(arm[(a_, ic)], "record_fixture_plain", plain) for a_ in ARMS_ALL for ic in ICS])
    if ok:
        c = base[1402]; fd = os.path.join(FIX_DIR, "forced"); run_phase("forced stage-input failure", [job(c, "record_fixture_forced", fd)], workers=1)
        res = json.load(open(os.path.join(fd, "results", c["id"] + ".json"))); bp = os.path.join(fd, "records", c["id"]); kept = sorted(glob.glob(os.path.join(FORCED_SCRATCH, c["id"] + "_*")))
        lrow = [r for r in led.rows if r.get("job") == c["id"] and r.get("dir") == "forced" and r.get("kind") in ("job_done", "job_failed")]; sp_, ss_ = stage_paths(fd, c["id"]); ep, es = export_paths(fd, c["id"])
        forced = dict(id=c["id"], status=res.get("status"), error=res.get("error"), scratch_kept_listed=res.get("scratch_kept"), scratch_kept_on_disk=kept, archive_kept=os.path.exists(bp + ".npz"),
                      retention_file=os.path.exists(bp + "_retention.json"), stage_file_written=os.path.exists(sp_), rejected_file_kept=os.path.exists(sp_[:-4] + ".rejected.npz"), stage_sidecar_written=os.path.exists(ss_),
                      export_written_before_the_stage_check=bool(os.path.exists(ep) and os.path.exists(es)), spectra_written_before_the_stage_check=bool(all(os.path.exists(p_) for p_ in spec_paths(fd, c["id"]))), runner_row=(lrow[-1]["kind"] if lrow else None), stop=phases[-1]["stop"],
                      physical_gate_alone=dd.physical_gate(bp + ".npz", c) if os.path.exists(bp + ".npz") else None,
                      note="the export and the spectral file precede the stage check, so a record refused at the stage check leaves both beside the kept scratch and archive; a rerun needs the folder cleared by hand")
        forced["pass_"] = bool(res.get("status") == "failed" and "pre-retirement stage-input check failed" in str(res.get("error")) and "self-replay differs" in str(res.get("error")) and kept
                               and set(res.get("scratch_kept") or []) <= set(kept) and forced["archive_kept"] and not forced["retention_file"] and not forced["stage_file_written"] and forced["rejected_file_kept"]
                               and not forced["stage_sidecar_written"] and forced["runner_row"] == "job_failed" and forced["stop"] and forced["physical_gate_alone"] == [])
    if ok:
        rb = {(r_["id"], r_["dir"]): r_ for r_ in rows}
        for ic in ICS:
            Zn = np.load(os.path.join(FIX_DIR, "records", nat[ic]["id"] + ".npz")); w_ = {}; arch = {}
            for lab, c in [("U", base[ic])] + [(STATE_OF[a_], arm[(a_, ic)]) for a_ in ARMS_ALL]:
                cid = c["id"]; on = os.path.join(FIX_DIR, "records", cid + ".npz"); off = os.path.join(plain, "records", cid + ".npz"); Z = np.load(on); arch[lab] = Z; Zr = Zn if lab == "U" else arch["U"]; u = c["field"]["u_mv"]
                ident = td.compare_archives(off, on, skip_prefix=()); ep, es = export_paths(FIX_DIR, cid); sd = json.load(open(es)); res = json.load(open(os.path.join(FIX_DIR, "results", cid + ".json"))); r_on, r_off = rb[(cid, ".")], rb[(cid, "plain")]
                xp, xs = spec_paths(FIX_DIR, cid); xd = json.load(open(xs)); ul = xd["summary"]["lines"]["rate"]["upper"]; oth = [i for i in range(82) if i != t]
                w_[lab] = dict(id=cid, adapters_on_off=dict(ident, arrays=len(Z.files), note="every archived array of the record with the adapters against its replay through the plain worker; only_production and only_tdcs must be empty"),
                               export=dict(file=os.path.relpath(ep, FIX_DIR), bytes=sd["bytes"], sha256=sd["sha256"], checks=sd["checks"], bound_archive=bool(sd["record_npz_sha256"] == res["npz_sha256"] == rc.sha(on))),
                               spectra=dict(file=os.path.relpath(xp, FIX_DIR), bytes=xd["bytes"], sha256=xd["sha256"], tie=xd["tie"], checks=xd["checks"], target=target_spectral_rows(xd["summary"]), bound_archive=bool(xd["record_npz_sha256"] == res["npz_sha256"] == rc.sha(on)),
                                            other_parcels_with_an_upper_line_in_the_passband=[int(sum(1 for i in oth if L["prominence"][i] is not None and L["f_hz"][i] is not None and L["prominence"][i] >= PROM_MIN and UPPER_PASS_HZ[0] <= L["f_hz"][i] <= UPPER_PASS_HZ[1])) for L in ul],
                                            other_parcels_upper_line_prominence_max=[float(max(L["prominence"][i] or 0.0 for i in oth)) for L in ul]),
                               cost=dict(export=sd["cost"], spectra=xd["cost"], wall_s=dict(with_adapters=r_on.get("wall_s"), plain=r_off.get("wall_s")), timings_s=dict(with_adapters=r_on.get("timings_s"), plain=r_off.get("timings_s")),
                                         monitor_peak_rss_gb=dict(with_adapters=r_on["rss_monitor_max_gb"], plain=r_off["rss_monitor_max_gb"]),
                                         worker_peak_rss_gb=dict(with_adapters=(r_on.get("peak_rss_bytes") or 0) / 1e9, plain=(r_off.get("peak_rss_bytes") or 0) / 1e9),
                                         note="the two records ran in different phases with another worker beside them; the differences bound the adapters' cost, they do not isolate it"),
                               field_end_mv=float(Z["onset_u"][-1]), field_end_ok=bool(Z["onset_u"][-1] == u), tonic=res.get("tonic"), kernel_boundary=res.get("kernel_boundary"), shadow_state=res.get("shadow_state"),
                               cn_mu_equals_reference_bold_mu=bool(np.array_equal(Z["cn_mu"][Zr["bold_status"] == 0], Zr["bold_mu"][Zr["bold_status"] == 0])),
                               negative_delivered_rate_samples=res.get("negative_delivered_rate_samples"), physical_ok_nodes=res.get("physical_ok_nodes"), delivered_min=res.get("delivered_min"), regime=regime_row(Z, Zr, t, c["fast_measurement"]["bands_hz"]),
                               physical=dict(pyramidal_rate_max=float(Z["rate_window"][:, :, 3].max()), target_rate_max=float(Z["rate_window"][:, t, 3].max()), target_rate_max_over_sigmoid_range=float(Z["rate_window"][:, t, 3].max() / nodes.R_MAX),
                                             sigmoid_range=[0.0, float(nodes.R_MAX)], counters_columns_4_5_zero=(bool(np.all(Z["counters"][:, 4:6] == 0)) if "counters" in Z.files else None), bold_status_nonzero_nodes=int(np.sum(Z["bold_status"] != 0)),
                                             carrier_status_target=Z["carrier_status"][:, t].tolist(), gate=dd.physical_gate(on, c),
                                             note="the frozen gate requires finite states, every population rate inside the sigmoid range, no negative delivered rate at any stage and positive delivered minima; the sigmoid "
                                                  "bounds the rates by construction, so the gate does not measure how close the target is to saturation, which target_rate_max_over_sigmoid_range reports"),
                               reference=("the untreated native of this worker" if lab == "U" else "the fixture U baseline"))
                w_[lab]["pass_"] = bool(ident["pass_"] and ident["same"] == len(Z.files) and not ident["shape_differs"] and not ident["only_production"] and not ident["only_tdcs"] and w_[lab]["export"]["bound_archive"]
                                        and w_[lab]["spectra"]["bound_archive"] and xd["tie"]["pass_"] and w_[lab]["field_end_ok"] and w_[lab]["cn_mu_equals_reference_bold_mu"])
            cid = base[ic]["id"]; sp_, ss_ = stage_paths(FIX_DIR, cid); sd = json.load(open(ss_)); res = json.load(open(os.path.join(FIX_DIR, "results", cid + ".json")))
            w_["U"]["stage_inputs"] = dict(file=os.path.relpath(sp_, FIX_DIR), bytes=sd["bytes"], sha256=sd["sha256"], schema=sd["schema"], checks=sd["checks"], cost=sd["cost"], closed_loop_series_sha256=sd["closed_loop_series_sha256"],
                                           initial_state=sd["initial_state"], settling=sd["settling"], bound_archive=bool(sd["record_npz_sha256"] == res["npz_sha256"]),
                                           bytes_per_step=sd["bytes"] / sd["checks"]["steps"], extrapolated_bytes_3000_s=sd["bytes"] / sd["checks"]["steps"] * rc.steps(3000.0, s3b.DT))
            w_["U"]["pass_"] = bool(w_["U"]["pass_"] and w_["U"]["stage_inputs"]["bound_archive"] and all(sd["checks"]["replay_bitwise"].values()) and all(sd["checks"]["archive_bitwise"].values()) and all(sd["checks"]["rate_window_bitwise"]))
            sb = w_["U"]["shadow_state"] or {}; psi = {}
            for a_ in ARMS_ALL:
                lab = STATE_OF[a_]; si = shadow_identity(os.path.join(FIX_DIR, "records", arm[(a_, ic)]["id"] + ".npz"), os.path.join(FIX_DIR, "records", cid + ".npz"), td.FIX_SCHED["shadow_end"]); sa = w_[lab]["shadow_state"] or {}
                psi[lab] = dict(archives=si, chain_equal=bool(sa.get("chain_sha256") and sa == sb), chain_sha256=sa.get("chain_sha256"), links=sa.get("links"), t=sa.get("t"),
                                pass_=bool(si["pass_"] and sa.get("chain_sha256") and sa == sb and sa.get("t") == td.FIX_SCHED["shadow_end"]))
            w_["paired_shadow_identity"] = dict(psi, pass_=bool(all(v["pass_"] for v in psi.values())))
            w_["tonic_input"] = dict(target_native=w_["U"]["tonic"]["p_target_native"], dp_per_s=w_["U"]["tonic"]["dp_per_s"], target=w_["U"]["tonic"]["p_target"], kernel={lab: w_[lab]["kernel_boundary"]["par_target"] for lab in arch},
                                     untreated_native_delivered_mean=Zn["delivered_mean"][:, t].tolist(), U_delivered_mean=arch["U"]["delivered_mean"][:, t].tolist(),
                                     pass_=bool(w_["U"]["tonic"]["p_target"] == w_["U"]["tonic"]["p_target_native"] + tonic_dp() == tonic_state()["p_u_per_s"] and all(w_[lab]["kernel_boundary"]["par_target"] == w_["U"]["tonic"]["p_target"] for lab in arch)))
            w_["untreated_native"] = dict(id=nat[ic]["id"], wall_s=rb[(nat[ic]["id"], ".")].get("wall_s"), monitor_peak_rss_gb=rb[(nat[ic]["id"], ".")]["rss_monitor_max_gb"])
            w_["pass_"] = bool(all(w_[lab]["pass_"] for lab in arch) and w_["paired_shadow_identity"]["pass_"] and w_["tonic_input"]["pass_"]); wit[str(ic)] = w_
    good = [r_ for r_ in rows if r_["dir"] != "forced"]; n_good = len(ICS) * (3 + 2 * len(ARMS_ALL)); conc = bool(len(phases) >= 4 and all(p_["max_concurrent"] == 2 and p_["overlaps"] for p_ in phases[:4]))
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), spec=SPEC, phase=phase, schedule=td.FIX_SCHED, fixture_dir=os.path.relpath(FIX_DIR, rc.ROOT),
               note="compressed implementation fixture in the scratch folder, not a result", pins=pins_, driver_sha256=rc.sha(os.path.abspath(__file__)), frozen=frozen_hashes(),
               coordinator="manuscript/code/ping/r1_tdcsdose_run.py:schedule", rows=rows, phases=phases, witnesses=wit, forced_stage_failure=forced, other_workers_at_start=workers, states=dict(STATE_OF), tonic_state=tonic_state(),
               ids=dict(untreated_native={str(ic): nat[ic]["id"] for ic in ICS}, U={str(ic): base[ic]["id"] for ic in base}, **{STATE_OF[a_]: {str(ic): arm[(a_, ic)]["id"] for ic in ICS if (a_, ic) in arm} for a_ in ARMS_ALL}),
               acceptance=f"{n_good} records: status ok, exit 0, no breach, no scratch left, acceptance passed (with the tonic, export, spectral, stage-input and shadow checks for the records with adapters, the frozen acceptance "
                          "and the worker's tonic record for the plain ones); two concurrent workers overlapped in the four parallel phases; per initial condition every archived array of the U baseline and of both arms "
                          "equals its replay through the plain worker, the export, the spectral file and the stage file are bound to their archive, the upper-carrier function reproduces the production demodulation of the "
                          "target at 40.8 Hz, the self-replay of the target is bitwise, the tonic input the kernel integrated is the declared one, and each arm agrees with U through the shadow interval; the forced "
                          "stage-input failure kept its scratch, its archive and the rejected file, wrote no retention log, no stage file and no stage sidecar, and was refused by the runner, while the physical gate "
                          "passes on that archive",
               pass_all=bool(ok and len(good) == n_good and all(r_.get("status") == "ok" and r_["exit_code"] == 0 and r_["breach"] is None and not r_["scratch_left"] and r_["acceptance"]["ok"] for r_ in good) and conc
                             and all(wit.get(str(ic), {}).get("pass_") for ic in ICS) and forced and forced["pass_"]))
    os.makedirs(OUT[phase], exist_ok=True); json.dump(out, open(os.path.join(OUT[phase], "fixture.json"), "w"), indent=1, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else str(o))
    for r_ in rows:
        print(r_.get("ic"), r_["arm"], r_["cmd"], r_["dir"], r_.get("status"), "wall", round(r_.get("wall_s") or 0), "rss", round(r_["rss_monitor_max_gb"], 2), r_.get("acceptance"))
    print(json.dumps(phases, default=str)); print(json.dumps(forced, default=str)); print("pass_all", out["pass_all"]); return out


def main(argv):
    """Command line of this file (module docstring); returns the exit code."""
    cmd = argv[1] if len(argv) > 1 else ""; ph = argv[2] if len(argv) > 2 and cmd in ("check", "fixture") else "base"
    if cmd in ("check", "fixture") and ph not in PHASES:
        raise SystemExit(__doc__)
    if cmd == "check":
        return 0 if checks_main(ph)["pass_all"] else 1
    if cmd == "fixture":
        return 0 if fixture_main(ph)["pass_all"] else 1
    if cmd == "record":
        return 0 if record_main(argv[2])["status"] == "ok" else 1
    if cmd == "record_fixture":
        return 0 if record_main(argv[2], argv[3], scratch="fixture", pins_phase=argv[4])["status"] == "ok" else 1
    if cmd == "record_fixture_plain":                                           # tonic wrapper and physical gate only: frozen chunk kernel, no capture, no export, no stage file
        return 0 if record_main(argv[2], argv[3], scratch="fixture", adapters=False, pins_phase=argv[4])["status"] == "ok" else 1
    if cmd == "record_fixture_forced":                                          # fixture witness only: one altered stage input, which must fail before retirement
        return 0 if record_main(argv[2], argv[3], scratch="forced", force="stage", pins_phase=argv[4])["status"] == "ok" else 1
    raise SystemExit(__doc__)
