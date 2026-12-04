"""In-process witnesses of the long-record worker r1_tdcslong.py for the lower-tonic extension of the confirmation (Kaiti's
notes/2026-12-01_kaiti_low_tonic_extension/SPEC.md), on the production network, each below 2 GB of resident memory, and the gated
fixture. No production record, no benchmark. Scratch: r1_scratch/witness_tdcslow (removed and rebuilt by this script only).

Derived file. This is r1_tdcslong_check.py (SHA-256 12b4bfc4...) with the declared diff
notes/2026-12-01_klaus_low_tonic/patches/r1_tdcslow_check.patch; the source file is not edited and is not imported, and its scratch
r1_scratch/witness_tdcslong is not touched. The worker under witness is the unchanged r1_tdcslong.py. The diff changes the identity
(r1_tdcslow is imported first, so that the witness scratch and the block folder are those of the extension), the tonic offset of
the witness cases (MV, -1 mV-equivalent in place of +2: the tonic state of the extension), the launcher module that the witnesses
call (r1_tdcslow_run), the source hashes that the evidence names (the six bound sources of that launcher), and the identifier of the
accepted-worker record, which the source file forms from the block name of the completed study. Every witness function outside
these lines is the function of the source file, statement for statement.

    ../.venv/bin/python r1_tdcslow_check.py check                  every group in its own process; writes notes/2026-12-01_klaus_low_tonic/checks.json
    ../.venv/bin/python r1_tdcslow_check.py check <names>          the named witnesses of one group in this process; writes a group file in the scratch
    ../.venv/bin/python r1_tdcslow_check.py fixture                gated: needs notes/2026-12-01_klaus_low_tonic/FIXTURES_ALLOWED and no other simulation worker

Witnesses (Kaiti's CONTINUATION_PROTOCOL.md and long_design_review.md):
    index         absolute and retained indexing of the production schedule against the accepted mask
    observer      lin_block against hemodynamics.linear_exact and a dense reference: constant, step, drive-like inputs, block sizes from one
                  sample, three wrong treatments of the block boundary
    store         the stream reader across more interval files than it keeps mapped
    geometry      the retirement rule on a stand-in set: inputs and releases of the window diagnostics against the layout, altered manifests
                  that name a file under its legitimate hash, and deletion deferred while a read interval is not committed (no trajectory)
    publication   the publication journal against the case, release, pins and references of the call; interruptions of the retention on
                  either side of its completion; a published record under another call; the journal and its result against the
                  files that the case requires: omitted, repeated and other entries, results that do not match, publications
                  interrupted between two moves, completed publications with an incomplete transaction (no trajectory)
    loop          the new record loop against r1_tdcs.run_record_tdcs: states, streams, accumulators
    continuation  one record uninterrupted, one reloaded from disk at every checkpoint, under distinct identities
    interruptions one record interrupted before and after commits, around window diagnostics and three times in the final stage
    refusals      altered, missing, foreign, overlapping and unfinished sets
    repair        the repair command on refused sets: quarantine without loss, recomputation, equality with the uninterrupted record
    arm           a field arm on the pinned means of its baseline: shadow identity, reference normalization, affine relation
    demodulation  the stream against r1_q2natc.demod_stream on a continuous record, per-window statistics, large-DC and two-tone inputs
    accepted      the accepted worker r1_tdcs.record_tdcs against the long worker on one two-window schedule
    options       the case options that differ from their defaults: only the outputs they govern change
    process       the worker as a process: uninterrupted, restarted as a new process at declared steps, terminated by signal and continued
"""
import sys
if __name__ == "__main__":
    import r1_tdcslow_check as _me
    sys.exit(_me.main(sys.argv))
import copy, glob, hashlib, json, os, resource, shutil, subprocess, time
import numpy as np
from scipy.linalg import expm

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_tdcslow as lw                                                         # the identity of the extension, assigned to the worker module before anything below reads it
import r1_tdcslong as lg
import hemodynamics as hd, r1_core as rc, r1_observe as ro, r1_stage3 as s3, r1_store as rs, r1_q2natc as qn, r1_q2fast as fq
td = lg.td; ex = lg.ex; dd = lg.dd

WIT = lg.WIT_DIR; OUT = lg.ROOT_DIR; T_ = td.TARGET
W_SCHED = lg.make_sched(20.0, 40.0, 60.0, 20.0, 10)                              # the witness schedule of DESIGN.md: 260 s, ten 20-s windows
S_SCHED = lg.make_sched(10.0, 20.0, 30.0, 10.0, 3)                               # small sets for the refusals: 60 s
A_SCHED = lg.make_sched(10.0, 20.0, 30.0, 20.0, 2)                               # two windows of 20 s, for the accepted loop and the demodulation: 70 s
B_SCHED = lg.make_sched(10.0, 20.0, 30.0, 10.0, 2)                               # two windows of 10 s, for the accepted worker, whose analysis holds whole records in memory: 50 s
CKPT = 10.0; MV = -1.0                                                          # the tonic offset of the witness cases, in mV-equivalent: the tonic state of the extension
NAMES = ("index", "store", "observer", "geometry", "publication", "loop", "continuation", "interruptions", "refusals", "repair", "arm", "demodulation", "accepted", "options", "process")


def rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def fresh(name):
    d = os.path.join(WIT, name)
    if os.path.isdir(d):
        shutil.rmtree(d)
    os.makedirs(os.path.join(d, "cases")); return d


def put_case(root, c):
    p = os.path.join(root, "cases", c["id"] + "__" + str(c["release"]) + ".json"); json.dump(c, open(p, "w"), indent=1); return p


def new_case(state, mv, arm, sched, release, ref=None, options=None, ic=1402):
    c = lg.long_case(state, mv, arm, ic, sched=sched, ref=ref, ckpt_s=CKPT, options=options); c["release"] = release; return c


def tree(root):
    """{relative path: (bytes, sha256)} of every file below root."""
    return {os.path.relpath(os.path.join(dp, f), root): (os.path.getsize(os.path.join(dp, f)), lg.sha_file(os.path.join(dp, f))) for dp, _, fs in os.walk(root) for f in fs}


def published_tree(od):
    """tree() of an output folder without its progress logs, to which every call of the record command appends a line."""
    return {k: v for k, v in tree(od).items() if k.split(os.sep)[0] != "logs"}


def arrays_equal(a_path, b_path):
    """Array-by-array comparison of two archives: names only in one, shape differences, unequal arrays (NaN equal)."""
    with np.load(a_path) as A, np.load(b_path) as B:
        ka, kb = set(A.files), set(B.files); diff = sorted(k for k in ka & kb if A[k].shape != B[k].shape or not np.array_equal(A[k], B[k], equal_nan=(A[k].dtype.kind in "fc")))
        return dict(arrays=len(ka & kb), only_first=sorted(ka - kb), only_second=sorted(kb - ka), differ=diff, pass_=bool(not diff and ka == kb and len(ka) > 0))


def boundary_kind(c, t):
    on = c["onset"]; wa = on["windows_abs"]
    if t < on["shadow_end"]: return "inside the shadow interval"
    if t == on["shadow_end"]: return "end of the shadow interval"
    if t < on["ramp_end"]: return "inside the ramp"
    if t == on["ramp_end"]: return "end of the ramp and start of retention"
    if t < wa[0][0]: return "retained interval before scoring"
    if t == wa[0][0]: return "start of the first scoring window"
    if t == on["t_total"]: return "end of the record"
    return "boundary between scoring windows" if any(t == w[1] for w in wa) else "inside a scoring window"


# ------------------------------------------------------------------ index ---------------------------------------------------------------
def w_index():
    """The production schedule: absolute scoring times, retained-relative times and index ranges of the three grids, against the accepted mask."""
    c = new_case("X", 0.0, "native", lg.LONG_SCHED, "witness-index"); c["continuation"]["checkpoint_s"] = lg.CKPT_S; L, pr = lg.layout(c); on = c["onset"]; t_r = on["t_retain0"]; rows = []
    mp = lg.mask_problems(c, L)
    for w, (lo, hi) in enumerate(on["windows_abs"] + [on["norm_abs"]]):
        rows.append(dict(interval=("normalization" if w == len(on["windows_abs"]) else f"window {w + 1}"), absolute_s=[lo, hi], retained_relative_s=[lo - t_r, hi - t_r], raw_0p25ms=list(L["raw"][w]), filtered_0p5ms=list(L["r"][w]), modal_1ms=list(L["zp"][w]),
                         first_sample_abs_s=float(t_r + (L["r"][w][0] + 1) * rc.STORE_R), last_sample_abs_s=float(t_r + L["r"][w][1] * rc.STORE_R), samples_0p5ms=int(L["r"][w][1] - L["r"][w][0])))
    first = rows[0]; conv = dict(retained_origin_s=t_r, first_retained_sample_abs_s=float(t_r + rc.STORE_R), rule="window [L, H) selects indices [(L - t_r)/h - 1, (H - t_r)/h - 1) of a stream with storage interval h",
                                 shared_boundary="the sample at H is the first sample of the next window and is not in [L, H)", end_exclusive=bool(rows[0]["filtered_0p5ms"][1] == rows[1]["filtered_0p5ms"][0]))
    # the guarded diagnostic interval of every window as the accepted ridge function reads it: on the whole record, and on the window view with the moved origin
    class Rec:
        def __init__(self, n):
            self.shape = (1, n); self.got = None; self.rng = np.random.default_rng(0)
        def __getitem__(self, key):
            self.got = (int(key[1].start), int(key[1].stop)); return self.rng.standard_normal(key[1].stop - key[1].start)
    dt = L["dt"]; stp = lambda x: int(round(x / dt)); guard = []
    for w, (lo, hi) in enumerate(c["carrier"]["diag_windows_abs"]):
        a0, a1 = L["raw"][w]; want = (stp(lo) - stp(t_r) - 1, stp(hi) - stp(t_r) - 1); full = Rec(L["n_ret"]); td.ridge_stats(type("Sc", (), dict(maps=dict(raw=full)))(), c, [[lo, hi]], td.RIDGE_SEG_S[0])
        view = Rec(a1 - a0); td.ridge_stats(type("Sc", (), dict(maps=dict(raw=view)))(), lg.window_case(c, a0, a1 - a0, dt), [[lo, hi]], td.RIDGE_SEG_S[0])
        guard.append(dict(window=w + 1, guarded_abs_s=[lo, hi], columns_intended=list(want), columns_read_on_record=list(full.got), columns_read_on_view=list(view.got), view_start=int(a0),
                          equal=bool(tuple(full.got) == want and (view.got[0] + a0, view.got[1] + a0) == want)))
    return dict(schedule=dict(shadow_end=on["shadow_end"], ramp_end=on["ramp_end"], t_total=on["t_total"], t_retain0=t_r), convention=conv, rows=rows, layout_problems=pr, mask_problems=mp, steps=L["n_total"], checkpoints=len(L["plan"]),
                first_window_starts_at_index_0p5ms=first["filtered_0p5ms"][0], guarded_intervals=guard, guard_columns=[guard[0]["columns_read_on_view"][0], int(L["raw"][0][1] - L["raw"][0][0]) - guard[0]["columns_read_on_view"][1]],
                pass_=bool(not pr and not mp and first["filtered_0p5ms"][0] == int(round((on["windows_abs"][0][0] - t_r) / rc.STORE_R)) - 1 and all(r["first_sample_abs_s"] == r["absolute_s"][0] for r in rows) and conv["end_exclusive"]
                           and len(guard) == len(on["windows_abs"]) and all(g["equal"] for g in guard)))


# ------------------------------------------------------------------ stream reader -------------------------------------------------------
def w_store():
    """The stream reader on more interval files than it keeps mapped: one row and one block assembled across them, the number of maps
    held, and the open descriptors of this process before and after."""
    root = fresh("store"); N = 4; ncol = 50; nseg = 300; rng = np.random.default_rng(1); full = rng.standard_normal((N, nseg * ncol)); segs = []
    for j in range(nseg):
        d = os.path.join(root, f"{j:04d}"); os.makedirs(d); np.save(os.path.join(d, "r.npy"), full[:, j * ncol:(j + 1) * ncol])
        segs.append(dict(dir=d, manifest=dict(streams=dict(r=dict(file="r.npy", col0=j * ncol, ncol=ncol, dtype=full.dtype.str)))))
    nfd = lambda: len(os.listdir("/dev/fd")); f0 = nfd(); st = lg.Store(segs, N); row = st.row("r", 2, 7, nseg * ncol - 3); f1 = nfd(); blk = st.block("r", 1234, 9876); f2 = nfd(); again = st.row("r", 0, 0, nseg * ncol)
    out = dict(interval_files=nseg, maps_limit=lg.MAX_MAPS, maps_held=len(st.maps), descriptors_added=[f1 - f0, f2 - f0], row_equal=bool(np.array_equal(row, full[2, 7:nseg * ncol - 3])), block_equal=bool(np.array_equal(blk, full[:, 1234:9876])),
               second_pass_equal=bool(np.array_equal(again, full[0])))
    out["pass_"] = bool(out["row_equal"] and out["block_equal"] and out["second_pass_equal"] and out["maps_held"] <= lg.MAX_MAPS and max(out["descriptors_added"]) <= lg.MAX_MAPS and nseg > 256)
    shutil.rmtree(root); return out


# ------------------------------------------------------------------ observer ------------------------------------------------------------
def dense_bold(w, dt):
    """Independent reference of the linear observer for a piecewise-linear input from zero state: per interval the exact update with the
    matrix exponential and its two integrals formed from the state matrices by a series-free route (scipy.linalg.expm of A alone, the
    integrals by solving with A), in numpy; no hemodynamics kernel."""
    A, B, C = hd.linear_matrices(); E = expm(A * dt); I = np.eye(4); Ai = np.linalg.inv(A); J0 = Ai @ (E - I) @ B; J1 = Ai @ (Ai @ (E - I) - dt * I) @ B   # int e^{A(dt-s)} B ds and int e^{A(dt-s)} B s ds
    x = np.zeros(4); out = np.empty(w.size); out[0] = 0.0
    for k in range(w.size - 1):
        x = E @ x + J0 * w[k] + J1 * ((w[k + 1] - w[k]) / dt); out[k + 1] = C @ x
    return out, x


def w_observer():
    dt = rc.STORE_R; rng = np.random.default_rng(486); n = 6000; t = dt * np.arange(n); out = {}
    inputs = dict(constant=np.full(n, 0.37), step=np.r_[np.zeros(2500), np.full(n - 2500, 0.8)], drive_like=0.01 * rng.normal(size=n) + 0.02 * np.sin(2 * np.pi * 0.05 * t) + 0.003)
    cuts = dict(one_block=[], two_blocks=[2500], one_sample_before_the_step=[2499], one_sample_after_the_step=[2501], blocks_of_997=list(range(997, n, 997)), single_sample_blocks=[1, 2, 3, 2499, 2500, 2501, n - 1],
                every_sample_of_the_first_300=list(range(1, 300)))
    def stream(w, cs, mode="right"):
        ob = lg.Observer(dt); parts = []; e = [0] + list(cs) + [w.size]
        for a, b in zip(e[:-1], e[1:]):
            blk = np.ascontiguousarray(w[a:b], float)
            if mode == "right" or a == 0:
                parts.append(ob.block(blk))
            elif mode == "state_reset":                                         # wrong: every block starts from zero state
                parts.append(hd.linear_exact(blk, dt) if blk.size > 1 else np.zeros(1))
            elif mode == "bridging_skipped":                                    # wrong: the carried state is used, but the interval from the last sample of the previous block is not advanced
                o = np.empty(blk.size); ob.last = float(lg.lin_block(blk, ob.Phi, ob.Pa, ob.Pb, ob.C, ob.x, 0.0, True, dt, o)); parts.append(o)
            elif mode == "boundary_duplicated":                                 # wrong: the boundary sample is processed again as an interval of its own
                o = np.empty(blk.size + 1); ob.last = float(lg.lin_block(np.r_[ob.last, blk], ob.Phi, ob.Pa, ob.Pb, ob.C, ob.x, float(ob.last), False, dt, o)); parts.append(o[1:])
        return np.concatenate(parts), ob.state()
    rows = {}; ok = True
    for nm, w in inputs.items():
        ref = hd.linear_exact(w, dt); dense, xd = dense_bold(w, dt); sc = float(np.max(np.abs(ref))); r = dict(max_abs=sc, accepted_vs_dense_max_rel=float(np.max(np.abs(ref - dense)) / sc), cuts={}); states = []
        for cn, cs in cuts.items():
            y, st = stream(w, cs); r["cuts"][cn] = dict(blocks=len(cs) + 1, waveform_bitwise=bool(np.array_equal(y, ref)), samples=int(st["n"]), last_input_equal=bool(st["last"] == w[-1])); states.append(st["x"])
        r["final_state_equal_across_cuts"] = bool(all(np.array_equal(s_, states[0]) for s_ in states)); r["final_state_vs_dense_max_rel"] = float(np.max(np.abs(states[0] - xd)) / np.max(np.abs(xd)))
        r["wrong"] = {}
        for mode in ("state_reset", "bridging_skipped", "boundary_duplicated"):
            y, _ = stream(w, cuts["blocks_of_997"], mode); r["wrong"][mode] = float(np.max(np.abs(y - ref)) / sc)
        r["ok"] = bool(all(v["waveform_bitwise"] and v["samples"] == n and v["last_input_equal"] for v in r["cuts"].values()) and r["final_state_equal_across_cuts"] and r["accepted_vs_dense_max_rel"] < 1e-10
                       and r["final_state_vs_dense_max_rel"] < 1e-10); rows[nm] = r; ok = ok and r["ok"]
    exposed = {m: bool(rows["constant"]["wrong"][m] > 1e-6 and rows["step"]["wrong"][m] > 1e-6) for m in ("state_reset", "bridging_skipped", "boundary_duplicated")}
    # affine relation on the step-like drive: B(mu2) = a B(mu1) + (a - 1) B_step, and the error of plain rescaling
    X = 500.0 * (1.0 + inputs["drive_like"]); mu1, mu2 = float(X.mean()), float(X.mean()) * 1.07; a = mu1 / mu2; b1 = hd.linear_exact(X / mu1 - 1.0, dt); b2 = hd.linear_exact(X / mu2 - 1.0, dt); bs = hd.linear_exact(np.ones(n), dt); sc = float(np.max(np.abs(b2)))
    aff = dict(a=a, affine_max_rel=float(np.max(np.abs(a * b1 + (a - 1.0) * bs - b2)) / sc), plain_rescaling_max_rel=float(np.max(np.abs(a * b1 - b2)) / sc))
    return dict(inputs=rows, wrong_treatments_exposed=exposed, affine=aff, pass_=bool(ok and all(exposed.values()) and aff["affine_max_rel"] < 1e-10 and aff["plain_rescaling_max_rel"] > 1e-3))


# ------------------------------------------------------------------ record helpers ------------------------------------------------------
def integrate_all(R, stages=True):
    """Every remaining interval in one object (states carried in memory). stages False: commit only, every file kept."""
    if stages:
        while R.advance():
            pass
    else:
        while R.st["step"] < R.L["n_total"]:
            R.publish(R.write_partial(R.integrate()))
    return R


def seg_files(R):
    return [(s["name"], {k: v["sha256"] for k, v in s["manifest"]["files"].items()}, s["manifest"]["state_sha256"]) for s in R.segs]


def waveforms(R, parcels):
    """Pass 1 and pass 2 of a few parcels from the committed files of a record, and the accepted observer on the whole series."""
    L = R.L; n05 = L["n_ret"] // L["er"]; wn = len(L["wins_abs"]); nm0, nm1 = L["r"][wn]; out = {}; mask = ro.mask(ro.times(n05, rc.STORE_R), *tuple(R.c["norm"]))
    for i in parcels:
        r = R.store.row("r", i, 0, n05); cc = R.store.row("c", i, 0, n05); X = rc.M_LOCAL * r + R.p[i] + cc; mu = float(np.mean(np.ascontiguousarray(X[nm0:nm1]))); comps, states = lg.observe_parcel(r, cc, R.p[i], mu, R.store.bounds("r"))
        b_acc, mu_acc = ro.bold(X, mask, rc.STORE_R); out[i] = dict(mu=mu, comps=comps, states=states, accepted_total_bitwise=bool(mu == mu_acc and np.array_equal(b_acc, comps[0])))
    return out


# ------------------------------------------------------------------ loop ----------------------------------------------------------------
def w_loop(keep=None):
    """r1_tdcs.run_record_tdcs with the accepted scratch against the new loop on one case: every stream, state and accumulator."""
    root = fresh("loop"); c = new_case("L", MV, "native", A_SCHED, "witness-loop"); cp = put_case(root, c); R = lg.Run(cp, os.path.join(root, "out"), os.path.join(root, "scratch")).open(); integrate_all(R, stages=False)
    sc = fq.FastScratch(os.path.join(root, "accepted"), c["id"], R.N, c["dt"], c["T"]); t0 = time.time(); run = td.run_record_tdcs(R.S, c, R.x0, R.p, R.G, R.m, R.modal, sc, R.cfg); sc.flush(); t_acc = time.time() - t0; mine = R.run_dict()
    streams = {}
    for k in ("r", "zp", "raw", "c", "y"):                                      # in blocks of columns, so that no stream is held twice in memory
        n_k = R.store.n(k); streams[k] = bool(sc.maps[k].shape[1] == n_k and all(np.array_equal(np.asarray(sc.maps[k][:, a:min(a + 20_000, n_k)]), R.store.block(k, a, min(a + 20_000, n_k))) for a in range(0, n_k, 20_000)))
    sc.release(list(sc.maps))
    keys = ("final", "Q_final", "filter_init", "filter_final", "fc_final", "nnegdeliv", "nnegtot", "nneg_onset", "nneg_retained", "c_last", "c_samples_idx", "c_samples", "dmin_onset", "dmin_retained", "fx_final", "stage_min_onset",
            "stage_min_retained", "stage_neg_onset", "stage_neg_retained")
    st = {k: bool(np.array_equal(np.asarray(run[k]), np.asarray(mine[k]))) for k in keys}; acc = {k: bool(np.array_equal(run["acc"][k], mine["acc"][k])) for k in run["acc"]}
    diag = {k: bool(np.array_equal(np.array(run["diag"][k], float), np.array(mine["diag"][k], float))) for k in run["diag"]}; counts = bool(run["counts"] == mine["counts"] and run["n_steps"] == mine["n_steps"])
    out = dict(case=c["id"], steps=int(mine["n_steps"]), segments=len(run["diag"]["t_end"]), streams_bitwise=streams, states_bitwise=st, accumulators_bitwise=acc, onset_diagnostics_bitwise=diag, counts_equal=counts, accepted_loop_s=t_acc,
               new_loop_s=R.tim.get("integration"), field_end_mv=float(mine["diag"]["u_end"][-1]), pass_=bool(all(streams.values()) and all(st.values()) and all(acc.values()) and all(diag.values()) and counts))
    if keep is not None:
        keep.update(R=R, c=c, root=root)
    return out


# ------------------------------------------------------------------ continuation --------------------------------------------------------
def w_continuation(keep=None):
    """One case run twice under distinct identities (release tags): U uninterrupted in one object, R with a new object, which reads only
    committed files, for every checkpoint interval. Every committed file hash, the window diagnostics, three parcels' waveforms and
    observer states, and the two archives are compared; the identities differ, the numerical content must not."""
    root = fresh("continuation"); out = {}; runs = {}
    for tag in ("U", "R"):
        c = new_case("W", MV, "native", W_SCHED, f"witness-{tag}", options=dict(target_raw=True)); cp = put_case(root, c); od = os.path.join(root, "out_" + tag); sd = os.path.join(root, "scratch_" + tag); t0 = time.time()
        if tag == "U":
            R = integrate_all(lg.Run(cp, od, sd).open()); objects = 1
        else:
            objects = 0
            while True:
                R = lg.Run(cp, od, sd).open(); objects += 1
                if not R.advance():
                    break
            R = lg.Run(cp, od, sd).open(); objects += 1
        runs[tag] = dict(R=R, c=c, cp=cp, od=od, sd=sd, objects=objects, integrate_s=time.time() - t0)
    U, R = runs["U"]["R"], runs["R"]["R"]; fu, fr = seg_files(U), seg_files(R)
    kinds = {}
    for (nm, files_u, st_u), (_, files_r, st_r) in zip(fu, fr):
        t = int(nm.split("_")[1]) * U.L["dt"]; k = boundary_kind(U.c, t); d = kinds.setdefault(k, dict(checkpoints=0, state_bitwise=0, files_bitwise=0)); d["checkpoints"] += 1; d["state_bitwise"] += int(st_u == st_r and files_u["state.bin"] == files_r["state.bin"])
        d["files_bitwise"] += int(files_u == files_r)
    wu, wr = waveforms(U, (T_, 0, 60)), waveforms(R, (T_, 0, 60))
    wave = {str(i): dict(mean_equal=bool(wu[i]["mu"] == wr[i]["mu"]), waveforms_bitwise=bool(all(np.array_equal(a, b) for a, b in zip(wu[i]["comps"], wr[i]["comps"]))),
                         states_bitwise=bool(all(np.array_equal(a["x"], b["x"]) and a["last"] == b["last"] for a, b in zip(wu[i]["states"], wr[i]["states"]))), accepted_total_bitwise=bool(wu[i]["accepted_total_bitwise"] and wr[i]["accepted_total_bitwise"])) for i in wu}
    win = [lg.sha_file(os.path.join(U.P["derived"], f"win_{w:02d}", "win.bin")) == lg.sha_file(os.path.join(R.P["derived"], f"win_{w:02d}", "win.bin")) for w in range(len(U.L["wins_abs"]))]
    manifests_differ = bool(all(a["manifest_sha256"] != b["manifest_sha256"] for a, b in zip(U.segs, R.segs))); scratch_peak = {t_: rs.dir_bytes(runs[t_]["sd"]) for t_ in runs}
    res = {}
    for tag in ("U", "R"):
        t0 = time.time(); res[tag] = lg.finalize(runs[tag]["R"]); runs[tag]["final_s"] = time.time() - t0
    au = os.path.join(runs["U"]["od"], "records", U.cid + ".npz"); ar = os.path.join(runs["R"]["od"], "records", R.cid + ".npz"); arch = arrays_equal(au, ar)
    import r1_tdcslow_run as lr                                                # the comparison of the benchmark report, here on the witness record
    tgt = lr.target_reference(os.path.join(runs["U"]["od"], res["U"]["target_traces"]["file"]), au, runs["U"]["c"]); twins = lr.compare_twins(runs["U"]["od"], U.cid, runs["R"]["od"], R.cid)
    out = dict(case=U.cid, schedule=dict(shadow_end=W_SCHED["shadow_end"], ramp_end=W_SCHED["ramp_end"], t_total=W_SCHED["t_total"], windows=len(W_SCHED["win_abs"]), window_s=W_SCHED["win_abs"][0][1] - W_SCHED["win_abs"][0][0], checkpoint_s=CKPT),
               identities=dict(U=runs["U"]["c"]["release"], R=runs["R"]["c"]["release"], case_hashes_differ=bool(U.G_["case_sha256"] != R.G_["case_sha256"]), manifests_differ=manifests_differ),
               checkpoints=len(fu), objects=dict(U=runs["U"]["objects"], R=runs["R"]["objects"]), boundaries=kinds, target_diagnostic_against_continuous_reference=tgt, twins_by_the_benchmark_comparison=twins, window_diagnostics_bitwise=win, waveforms=wave, archives=arch,
               numeric_sha256=dict(U=res["U"]["continuation"]["numeric_sha256"], R=res["R"]["continuation"]["numeric_sha256"]), status=dict(U=res["U"]["status"], R=res["R"]["status"]), witnesses=dict(U=res["U"]["witnesses"], R=res["R"]["witnesses"]),
               attempts=dict(U=res["U"]["continuation"]["attempts"], R=res["R"]["continuation"]["attempts"]), observer_identity=dict(U=res["U"]["observer_identity"], R=res["R"]["observer_identity"]),
               closure=dict(U=res["U"]["component_bold_closure"], reference=res["U"]["component_bold_closure_reference"]), mean_exact_max_rel=res["U"]["mean_exact_max_rel"], incoming_blas_max_abs_diff=res["U"]["incoming_blas_max_abs_diff"],
               c_witness=res["U"]["c_witness"], window_verification=res["U"]["continuation"]["window_verification"], scratch_bytes_before_final=scratch_peak, timings_s=dict(U=res["U"]["timings_s"], R=res["R"]["timings_s"]),
               wall_s=dict(U=runs["U"]["integrate_s"] + runs["U"]["final_s"], R=runs["R"]["integrate_s"] + runs["R"]["final_s"]), scratch_retired=bool(not os.path.exists(runs["U"]["sd"] + "/" + U.cid) and not os.path.exists(runs["R"]["sd"] + "/" + R.cid)))
    out["pass_"] = bool(all(d["checkpoints"] == d["state_bitwise"] == d["files_bitwise"] for d in kinds.values()) and len(kinds) == 9 and all(win) and all(all(v.values()) for v in wave.values()) and arch["pass_"]
                        and out["numeric_sha256"]["U"] == out["numeric_sha256"]["R"] and out["status"] == dict(U="ok", R="ok") and out["identities"]["case_hashes_differ"] and manifests_differ and out["attempts"]["U"] == 1
                        and out["attempts"]["R"] == len(fu) + 1 and out["scratch_retired"] and tgt["time_equal"] and tgt["slow_compared"] and tgt["largest"] < lr.SLOW_TOL and twins["pass_"])
    if keep is not None:
        keep.update(out_U=runs["U"]["od"], case_U=runs["U"]["c"], archive_U=au, result_U=res["U"], root=root)
    return out


# ------------------------------------------------------------------ interruptions -------------------------------------------------------
def w_interruptions(ref):
    """One record of the same numerical case with interruptions: an unfinished write without manifest (shadow), a finished but unpublished
    interval (ramp), a published interval whose window diagnostics were not started, diagnostics committed without retirement, an
    unfinished diagnostics directory, and three interruptions of the final stage (before the archive, before publication, during
    publication). The result must equal the uninterrupted record of the continuation witness; the final stage is repeated without integration."""
    root = fresh("interruptions"); c = new_case("W", MV, "native", W_SCHED, "witness-I", options=dict(target_raw=True)); cp = put_case(root, c); od = os.path.join(root, "out"); sd = os.path.join(root, "scratch"); ev = []; n_ck = None
    def open_():
        return lg.Run(cp, od, sd).open()
    R = open_(); L = R.L; plan = L["plan"]; script = {1: "unfinished_write", 3: "unpublished", 7: "published_no_diagnostics", 9: "diagnostics_no_retirement", 11: "unfinished_diagnostics", 13: "unpublished", 20: "unfinished_write"}
    j = 0
    while R.st["step"] < L["n_total"]:
        act = script.get(j); k0, k1 = plan[j]
        if act == "unfinished_write":                                           # a directory with a truncated stream and no manifest, as an interrupted write leaves it
            d = os.path.join(R.P["work"], lg.seg_name(k0, k1) + ".partial"); os.makedirs(d); open(os.path.join(d, "r.npy"), "wb").write(b"\x93NUMPY" + b"\0" * 1000); ev.append(dict(interval=j, action=act)); script.pop(j); R = open_(); continue
        if act == "unpublished":                                                # integrated and written, the rename not made
            d = R.write_partial(R.integrate()); man = json.load(open(os.path.join(d, "segment.json"))); script.pop(j); R = open_()
            q = [r for r in R.events.rows if r.get("kind") == "quarantine"][-1]; ev.append(dict(interval=j, action=act, quarantined=q["entry"], quarantined_file_hashes=q["stream_hashes"], manifest_files={k: v["sha256"] for k, v in man["files"].items()})); continue
        iv = R.integrate(); R.publish(R.write_partial(iv))
        if act == "published_no_diagnostics":
            due = R.due_windows(); R = open_(); ev.append(dict(interval=j, action=act, due_at_interruption=due, due_after_restart=R.due_windows()))
        elif act == "diagnostics_no_retirement":
            for w in R.due_windows():
                R.stage(w)
            rel = len(lg.released(R.P, R.L)); present = sum(os.path.exists(os.path.join(R.P["chain"], s_, f)) for (s_, f) in lg.released(R.P, R.L)); R = open_(); ev.append(dict(interval=j, action=act, released=rel, still_present_at_interruption=present))
        elif act == "unfinished_diagnostics":
            w = R.due_windows()[0]; d = os.path.join(R.P["derived"], f"win_{w:02d}.partial"); os.makedirs(d); open(os.path.join(d, "win.bin"), "wb").write(b"partial"); R = open_(); ev.append(dict(interval=j, action=act, window=w))
        for w in R.due_windows():
            R.stage(w)
        R.retire_fast(); j += 1
    # the unpublished interval of the recomputation must reproduce the hashes of the quarantined manifest
    seg_by = {s["name"]: {k: v["sha256"] for k, v in s["manifest"]["files"].items()} for s in R.segs}
    for e in ev:
        if e["action"] == "unpublished":
            e["recomputed_equals_quarantined"] = bool(seg_by[lg.seg_name(*plan[e["interval"]])] == e["manifest_files"] == e["quarantined_file_hashes"]); e.pop("manifest_files"); e.pop("quarantined_file_hashes")
    # final stage, interrupted three times
    fin = []; keep_save = lg.s3.save_record
    def boom(*a, **k):
        raise KeyboardInterrupt("interruption before the archive")
    lg.s3.save_record = boom
    try:
        lg.finalize(open_())
    except KeyboardInterrupt as e:
        fin.append(dict(at="before the archive", chain_intact=bool(not lg.verify_chain(R.P, R.G_, L)[1]), archive_written=os.path.exists(os.path.join(od, "records", R.cid + ".npz"))))
    finally:
        lg.s3.save_record = keep_save
    keep_pub = lg.publish_final
    def boom2(R_):
        raise KeyboardInterrupt("interruption before publication")
    lg.publish_final = boom2
    try:
        lg.finalize(open_())
    except KeyboardInterrupt:
        fin.append(dict(at="after the journal, before publication", journal=os.path.exists(R.P["publish"]), staged=len(json.load(open(R.P["publish"]))["files"]), published=os.path.exists(os.path.join(od, "records", R.cid + ".npz")),
                        quarantined_first_attempt=bool(any("final.partial" in x for x in os.listdir(R.P["quarantine"])))))
    finally:
        lg.publish_final = keep_pub
    real = os.rename; calls = dict(n=0)
    def partial_rename(a, b):
        calls["n"] += 1
        if calls["n"] > 2:
            raise KeyboardInterrupt("interruption during publication")
        return real(a, b)
    os.rename = partial_rename
    try:
        lg.publish_final(lg.Run(cp, od, sd))
    except KeyboardInterrupt:
        fin.append(dict(at="during publication", files_moved=calls["n"] - 1, result_published=os.path.exists(os.path.join(od, "results", R.cid + ".json"))))
    finally:
        os.rename = real
    n_events = len(json.load(open(R.P["events"]))["rows"]); t0 = time.time(); res = lg.record_main(cp, od, sd); t_last = time.time() - t0
    cont = json.load(open(os.path.join(od, "continuation", R.cid + ".json"))); starts = [r for r in cont["events"] if r.get("kind") == "start"]; qs = [r["entry"] for r in cont["events"] if r.get("kind") == "quarantine"]
    arch = arrays_equal(ref["archive_U"], os.path.join(od, "records", R.cid + ".npz"))
    out = dict(case=R.cid, release=c["release"], interruptions=ev, final_stage=fin, attempts=len(starts), attempt_head_steps=[r["head_step"] for r in starts], quarantined=qs, status=res.get("status"), witnesses=res.get("witnesses"),
               last_call=dict(wall_s=t_last, integration_s=(res.get("timings_s") or {}).get("integration"), completed_by="publication of the staged outputs"), final_stage_attempts_start_at_record_end=bool(all(r["head_step"] == L["n_total"] for r in starts[-2:])),
               numeric_sha256=res["continuation"]["numeric_sha256"], reference_numeric_sha256=ref["result_U"]["continuation"]["numeric_sha256"], archive_vs_uninterrupted=arch, scratch_retired=bool(not os.path.exists(R.P["dir"])),
               retired_log=len(cont["retired"]), retired_all_released=bool(all(any(x["segment"] == r["segment"] and x["file"] == r["file"] and x["sha256"] == r["sha256"] for m in cont["window_manifests"] for x in m["releases"]) for r in cont["retired"])))
    out["pass_"] = bool(res.get("status") == "ok" and arch["pass_"] and out["numeric_sha256"] == out["reference_numeric_sha256"] and all(e.get("recomputed_equals_quarantined", True) for e in ev) and len(fin) == 3 and fin[0]["chain_intact"]
                        and not fin[0]["archive_written"] and fin[1]["journal"] and not fin[1]["published"] and fin[2]["files_moved"] == 2 and not fin[2]["result_published"] and out["final_stage_attempts_start_at_record_end"]
                        and out["scratch_retired"] and out["retired_all_released"] and out["retired_log"] > 0 and len(qs) >= 5)
    return out


# ------------------------------------------------------------------ refusals ------------------------------------------------------------
def w_refusals():
    """A committed set of four intervals (two retained, one window with its diagnostics and one retirement) is copied and altered; opening
    each copy must be refused with its reason, and nothing of the copy may change apart from the refusal report that is added. Three
    of the alterations add a release to the committed diagnostics manifest under the legitimate hash of the file it names."""
    root = fresh("refusals"); c = new_case("S", MV, "native", S_SCHED, "witness-set"); cp = put_case(root, c); od = os.path.join(root, "out"); sd = os.path.join(root, "set"); R = lg.Run(cp, od, sd).open()
    for _ in range(4):
        R.advance()
    base = R.P["dir"]; names = [s["name"] for s in R.segs]; head = names[-1]; cid = R.cid; rel0 = sorted(lg.released(R.P, R.L)); out = {}
    c2 = new_case("S", 1.0, "native", S_SCHED, "witness-set-other"); cp2 = put_case(root, c2); R2 = lg.Run(cp2, od, os.path.join(root, "other")).open()   # the same identifier at another tonic state
    for _ in range(4):
        R2.advance()
    def flip(path, where=0.5):
        with open(path, "r+b") as fh:
            fh.seek(int(os.path.getsize(path) * where)); b = fh.read(1); fh.seek(-1, 1); fh.write(bytes([b[0] ^ 1]))
    def flip_after(path, needle):
        b = open(path, "rb").read(); k = b.index(needle) + len(needle); open(path, "wb").write(b[:k] + bytes([b[k] ^ 1]) + b[k + 1:])
    def edit_manifest(d, **kw):
        mp = os.path.join(d, "segment.json"); man = json.load(open(mp)); man.update(kw); open(mp, "wb").write(lg.canon(man))
    def case(name, mutate, expect, use_case=cp, expect_exception=lg.Refused):
        v = os.path.join(root, "v_" + name); shutil.copytree(base, os.path.join(v, cid)); P = lg.paths(v, cid); mutate(P); before = tree(v); err = None; kind = None
        try:
            lg.Run(use_case, od, v).open()
        except expect_exception as e:
            err = str(e); kind = type(e).__name__
        except Exception as e:
            err = repr(e); kind = "other:" + type(e).__name__
        after = tree(v); added = sorted(set(after) - set(before)); changed = sorted(k for k in before if after.get(k) != before[k])
        out[name] = dict(refused=err is not None, exception=kind, reason=(err or "")[:300], reason_as_expected=bool(err and expect in err), files_changed=changed, files_added=added,
                         ok=bool(err is not None and expect in err and not changed and all(os.path.basename(a).startswith("refusal_") for a in added) and kind == expect_exception.__name__))
        shutil.rmtree(v)
    case("state_byte_flipped", lambda P: flip(os.path.join(P["chain"], head, "state.bin")), "content hash differs")
    case("data_byte_flipped", lambda P: flip(os.path.join(P["chain"], names[2], "r.npy")), "content hash differs")
    case("manifest_byte_flipped", lambda P: flip_after(os.path.join(P["chain"], names[1], "segment.json"), b'"k1":'), names[1])
    case("state_truncated", lambda P: open(os.path.join(P["chain"], head, "state.bin"), "r+b").truncate(1000), "bytes, manifest")
    case("interval_missing", lambda P: shutil.rmtree(os.path.join(P["chain"], names[1])), "not the planned intervals")
    case("interval_duplicated_overlapping", lambda P: shutil.copytree(os.path.join(P["chain"], names[1]), os.path.join(P["chain"], lg.seg_name(R.segs[1]["k0"], R.segs[2]["k1"]))), "not the planned intervals")
    def foreign(P):
        shutil.rmtree(os.path.join(P["chain"], head)); shutil.copytree(os.path.join(R2.P["chain"], head), os.path.join(P["chain"], head))
    case("interval_of_another_case", foreign, "case_sha256 differs")
    def other_sources(P):
        g = json.load(open(P["genesis"])); k = "manuscript/code/ping/r1_tdcs.py"; g["pins"][k] = "0" * 64; g["pins_sha256"] = lg.sha_obj(g["pins"]); open(P["genesis"], "wb").write(lg.canon(g))
    case("genesis_of_other_sources", other_sources, "genesis of the record on disk differs")
    case("interval_of_other_sources", lambda P: edit_manifest(os.path.join(P["chain"], head), pins_sha256="0" * 64), "pins_sha256 differs")
    case("interval_of_other_references", lambda P: edit_manifest(os.path.join(P["chain"], head), references_sha256="0" * 64), "references_sha256 differs")
    case("predecessor_altered", lambda P: edit_manifest(os.path.join(P["chain"], head), predecessor=dict(name=names[-2], manifest_sha256="0" * 64)), "predecessor differs")
    case("other_format", lambda P: edit_manifest(os.path.join(P["chain"], head), format="tdcslong-0"), "format, record or step range")
    case("file_missing_not_released", lambda P: os.remove(os.path.join(P["chain"], head, "raw.npy")), "missing and not released")
    case("state_file_missing", lambda P: os.remove(os.path.join(P["chain"], head, "state.bin")), "missing and not released")
    def forged(P):
        os.remove(os.path.join(P["chain"], head, "y.npy")); log = json.load(open(P["retired"])); log.append(dict(segment=head, file="y.npy", sha256=R.segs[-1]["manifest"]["files"]["y.npy"]["sha256"], bytes=1)); open(P["retired"], "wb").write(lg.canon(log))
    case("retirement_log_without_release", forged, "missing and not released")
    def unverified(P):
        mp = os.path.join(P["derived"], "win_00", "manifest.json"); man = json.load(open(mp)); man["verified"]["pass_"] = False; open(mp, "wb").write(lg.canon(man))
    case("released_by_unverified_diagnostics", unverified, "missing and not released")
    case("unlisted_file", lambda P: open(os.path.join(P["chain"], head, "extra.npy"), "wb").write(b"x"), "unlisted files")
    case("other_case_file", lambda P: None, "genesis of the record on disk differs", use_case=cp2)
    case("rejected_diagnostics_left", lambda P: os.makedirs(os.path.join(P["derived"], "win_01.rejected")), "rejected by their verification")
    case("window_diagnostics_byte_flipped", lambda P: flip(os.path.join(P["derived"], "win_00", "win.bin")), "diagnostics file is missing or differs from the manifest")
    def other_inputs(P):
        mp = os.path.join(P["derived"], "win_00", "manifest.json"); man = json.load(open(mp)); man["inputs"][0]["sha256"] = "0" * 64; open(mp, "wb").write(lg.canon(man))
    case("window_diagnostics_of_other_inputs", other_inputs, "differs from the committed interval")
    def release(seg, fn):                                                       # a release added to the committed manifest of window 0, under the hash that the committed interval gives the file
        def mutate(P):
            mp = os.path.join(P["derived"], "win_00", "manifest.json"); man = json.load(open(mp)); man["releases"].append(dict(segment=seg["name"], file=fn, sha256=seg["manifest"]["files"][fn]["sha256"])); open(mp, "wb").write(lg.canon(man))
        return mutate
    case("release_of_a_slow_stream_under_its_hash", release(R.segs[2], "r.npy"), "not a fast trace")
    case("release_of_the_boundary_interval_under_its_hash", release(R.segs[3], "raw.npy"), "the last interval of the window")
    case("release_of_a_state_file_under_its_hash", release(R.segs[3], "state.bin"), "not a fast trace")
    # an unfinished directory alone is never a checkpoint: it is moved aside unread and the record starts at step 0
    v = os.path.join(root, "v_unfinished_alone"); P = lg.paths(v, cid); os.makedirs(P["work"]); os.makedirs(P["chain"]); os.makedirs(P["quarantine"]); os.makedirs(P["derived"]); shutil.copy(os.path.join(base, "record.json"), P["genesis"])
    shutil.copytree(os.path.join(base, "chain", names[0]), os.path.join(P["work"], names[0] + ".partial")); before = tree(os.path.join(P["work"], names[0] + ".partial")); Rv = lg.Run(cp, od, v).open(); q = os.listdir(P["quarantine"])
    out["unfinished_directory_alone"] = dict(refused=True, start_step=int(Rv.st["step"]), quarantined=q, evidence_preserved=bool(len(q) == 1 and tree(os.path.join(P["quarantine"], q[0])) == before), chain_empty=bool(not os.listdir(P["chain"])),
                                             ok=bool(Rv.st["step"] == 0 and len(q) == 1 and tree(os.path.join(P["quarantine"], q[0])) == before and not os.listdir(P["chain"])))
    # the unaltered copy opens at the head
    v = os.path.join(root, "v_unaltered"); shutil.copytree(base, os.path.join(v, cid)); Rv = lg.Run(cp, od, v).open(); clean = dict(head_step=int(Rv.st["step"]), expected=int(R.segs[-1]["k1"]), ok=bool(Rv.st["step"] == R.segs[-1]["k1"]))
    return dict(set=dict(case=cid, intervals=names, released=[list(x) for x in rel0], retired=len(json.load(open(R.P["retired"]))), windows_committed=sorted(os.listdir(R.P["derived"]))), unaltered_copy=clean, refusals=out,
                pass_=bool(clean["ok"] and len(rel0) > 0 and all(v_["ok"] for v_ in out.values())))


# ------------------------------------------------------------------ arm -----------------------------------------------------------------
def w_arm(ref):
    """A +0.5 mV arm of the same tonic state and key on the pinned means of the baseline of the continuation witness, reloaded at every
    third checkpoint: reference normalization, shadow identity with the baseline, affine relation; refusals of altered or foreign means."""
    root = fresh("arm"); entry = lg.reference_entry(ref["out_U"], ref["case_U"]); c = new_case("W", MV, "pol050", W_SCHED, "witness-arm", ref=entry); cp = put_case(root, c); od = os.path.join(root, "out"); sd = os.path.join(root, "scratch"); n = 0
    while True:
        R = lg.Run(cp, od, sd).open(); more = True
        for _ in range(3):
            more = R.advance()
            if not more:
                break
        n += 1
        if not more:
            break
    res = lg.finalize(lg.Run(cp, od, sd).open()); zb = np.load(ref["archive_U"]); za = np.load(os.path.join(od, "records", c["id"] + ".npz")); bs = ref["result_U"]["shadow_state"]; sa = res["shadow_state"]
    k = int(np.sum(za["onset_t"] <= c["onset"]["shadow_end"] + 1e-9)); shadow = dict(chain_equal=bool(sa["chain_sha256"] == bs["chain_sha256"] and sa["state_sha256"] == bs["state_sha256"] and sa["links"] == bs["links"]), links=sa["links"], field_zero=bool(sa["field_mv"] == 0.0),
                                                                                  onset_diagnostics_bitwise=bool(all(np.array_equal(za[q][:k], zb[q][:k]) for q in ("onset_t", "onset_rate_mean", "onset_env_mean", "onset_neg", "onset_stage_neg"))),
                                                                                  differs_after_onset=bool(not np.array_equal(za["onset_rate_mean"][k:], zb["onset_rate_mean"][k:])), segments=k)
    ok0 = zb["bold_status"] == 0; norm = dict(cn_mu_equals_baseline_mean=bool(np.array_equal(za["cn_mu"][ok0], zb["bold_mu"][ok0])), own_mean_differs=bool(not np.array_equal(za["bold_mu"], zb["bold_mu"])),
                                                 target_own_over_reference=float(za["bold_mu"][T_] / za["cn_mu"][T_]), reference_gate_parcels=res["observer_identity"]["reference_total"])
    # refusals of the reference
    refus = {}
    def attempt(name, cc, expect):
        p_ = put_case(root, dict(cc, release="witness-arm-" + name))
        try:
            lg.Run(p_, od, os.path.join(root, "s_" + name)).open(); refus[name] = dict(refused=False)
        except RuntimeError as e:
            refus[name] = dict(refused=True, reason=str(e)[:200], ok=bool(expect in str(e)))
    attempt("means_hash_altered", dict(c, native_reference=dict(entry, means_sha256="0" * 64)), "differs from the hash pinned")
    attempt("field_arm_without_reference", new_case("W", MV, "pol050", W_SCHED, "x"), "needs the pinned means")
    attempt("baseline_of_another_tonic_state", new_case("W", 1.0, "pol050", W_SCHED, "x", ref=entry), "do not match the case")
    attempt("baseline_of_another_key", new_case("W", MV, "pol050", W_SCHED, "x", ref=entry, ic=1401), "do not match the case")
    out = dict(case=c["id"], reference=entry["id"], means_sha256=entry["means_sha256"], objects=n + 1, status=res["status"], witnesses=res["witnesses"], shadow=shadow, normalization=norm, affine=res["affine_check"], closure_reference=res["component_bold_closure_reference"],
               field_end_mv=float(za["onset_u"][-1]), refusals=refus, attempts=res["continuation"]["attempts"])
    out["pass_"] = bool(res["status"] == "ok" and all(shadow.values()) and norm["cn_mu_equals_baseline_mean"] and norm["own_mean_differs"] and norm["reference_gate_parcels"] == 82 and out["field_end_mv"] == 0.5
                        and res["affine_check"]["affine_max_rel"] < 1e-9 and all(v.get("ok") for v in refus.values()))
    return out


# ------------------------------------------------------------------ demodulation --------------------------------------------------------
def _stats(E, case):
    """The compact carrier diagnostics of r1_tdcs.carrier_diag and, per guarded window and parcel, envelope and slow-rate ISO coefficients."""
    enc, _ = ex.recompute_compact({k: E[k] for k in ("a", "c", "s", "sC", "t", "mean_r", "mean_C")}, case); t = E["t"]; dtt = float(t[1] - t[0]); co = {}
    for w, (lo, hi) in enumerate(case["carrier"]["diag_windows_abs"]):
        mk = (t >= lo) & (t < hi)
        for nm, Y in (("envelope", np.abs(E["a"][:, mk])), ("slow_rate", E["s"][:, mk]), ("incoming_envelope", np.abs(E["c"][:, mk])), ("slow_incoming", E["sC"][:, mk])):
            F = np.array([ro.band(Y[i], dtt)[0] for i in range(Y.shape[0])]); P = np.array([ro.band(Y[i], dtt)[2] for i in range(Y.shape[0])]); co[(nm, w)] = (F, P)
    return enc, co


def _dev(A, B):
    """Largest |A - B| relative to the largest |B| (0 for equal arrays, including equal NaN patterns)."""
    A = np.asarray(A); B = np.asarray(B)
    if A.shape != B.shape:
        return float("inf")
    if A.dtype.kind in "fc":
        m = np.isfinite(A) & np.isfinite(B)
        if not np.array_equal(np.isfinite(A), np.isfinite(B)):
            return float("inf")
        return float(np.max(np.abs(A[m] - B[m])) / max(np.max(np.abs(B[m])), 1e-300)) if m.any() else 0.0
    return 0.0 if np.array_equal(A, B) else float("inf")


def _stream(raw, C, N, dt, t_ret, cuts, mref=None, roundtrip=False):
    dm = lg.Demod(N, dt, t_ret, None, 1.0, *(mref or (None, None))); pieces = []; e = [0] + list(cuts) + [raw.shape[1]]
    for a, b in zip(e[:-1], e[1:]):
        pieces.append(dm.feed(raw[:, a:b], C[:, a:b]))
        if roundtrip:                                                           # the context through the container of the state file, as at a restart
            d = os.path.join(WIT, "demod_state.bin"); idx = lg.pack(d, dm.get_state()); dm2 = lg.Demod(N, dt, t_ret, None, 1.0, dm.mr, dm.mc); dm2.set_state(lg.unpack(d, idx)); dm = dm2
    return dm, pieces


def w_demodulation(src):
    """src: the record of the loop witness with every committed file kept (raw rate and delivered deviation of all parcels, 50 s)."""
    R = src["R"]; c = src["c"]; NP = 32; N = NP; n = R.store.n("raw"); dt = R.L["dt"]; t_ret = R.t_ret; y = R.store.block("y", 0, n); lp = qn.design_lp(); rows_ = slice(0, NP)    # the first 32 parcels, which include the target
    raw = np.ascontiguousarray(np.vstack([R.store.row("raw", i, 0, n) for i in range(NP)])); Cfull = lg.couple(y, R.csr, R.G); kernel_eq = bool(np.array_equal(Cfull[:, np.array(R.st["c_idx"])], np.array(R.st["c_val"]).T)); blas = [0.0, 0.0]
    for a_ in range(0, n, 40_000):                                              # the BLAS product of the accepted diagnostics against the kernel's row order, all parcels, every retained sample
        cb_ = R.G * (R.W @ np.ascontiguousarray(y[:, a_:a_ + 40_000])); blas = [max(blas[0], float(np.abs(cb_ - Cfull[:, a_:a_ + 40_000]).max())), max(blas[1], float(np.abs(Cfull[:, a_:a_ + 40_000]).max()))]
    blas_bitwise = bool(blas[0] == 0.0); C = np.ascontiguousarray(Cfull[rows_]); del Cfull, cb_
    for p_ in list(R.store.maps):
        R.store.forget(p_)
    t_of = lambda k: t_ret + (np.asarray(k, float) + 1.0) * dt; out = {}
    D = qn.demod_stream(lambda i0, i1: np.asarray(raw[:, i0:i1], float), lambda i0, i1: np.asarray(C[:, i0:i1], float), n, t_of, lp["A"], lp["B"], N); D.pop("stageA")
    Db = qn.demod_stream(lambda i0, i1: np.asarray(raw[:, i0:i1], float), lambda i0, i1: (R.G * (R.W @ np.asarray(y[:, i0:i1], np.float64)))[rows_], n, t_of, lp["A"], lp["B"], N); Db.pop("stageA"); del y
    acc = dict(a=D["a"], c=D["c"], s=D["s"], sC=D["sC"], t=D["t"], mean_r=D["mean_r"], mean_C=D["mean_C"]); seg = list(range(40_000, n, 40_000)); odd = list(range(12_345, n, 12_345))
    # 1. the stream given the accepted means: the same lattice, every sample bitwise, for the committed segments and for odd blocks, with the context through the state container
    rows = {}
    for nm, cuts, rt in (("committed_segments", seg, False), ("committed_segments_reloaded_context", seg, True), ("blocks_of_12345_columns", odd, True), ("one_block", [], False)):
        dm, pieces = _stream(raw, C, N, dt, t_ret, cuts, (D["mean_r"], D["mean_C"]), rt); E = lg.demod_finalize(pieces, dm, D["mean_r"], D["mean_C"])
        rows[nm] = dict(blocks=len(cuts) + 1, samples=int(E["t"].size), **{k: bool(np.array_equal(E[k], acc[k])) for k in ("a", "c", "s", "sC", "t")}, leftover_columns=int(dm.R.shape[1]), leftover_stage_a=int(dm.A.shape[2]))
        rows[nm]["ok"] = bool(all(rows[nm][k] for k in ("a", "c", "s", "sC", "t")) and E["t"].size == D["t"].size)
    out["bitwise_with_accepted_means"] = rows
    # 2. the production form: no reference, the record means removed after filtering through the unit responses
    dm, pieces = _stream(raw, C, N, dt, t_ret, seg, None, True); n_ret = n; mr = np.array([lg.math.fsum(col) for col in np.array([raw[:, a:b].sum(1) for a, b in zip([0] + seg, seg + [n])]).T]) / n_ret
    mc = np.array([lg.math.fsum(col) for col in np.array([C[:, a:b].sum(1) for a, b in zip([0] + seg, seg + [n])]).T]) / n_ret; E = lg.demod_finalize(pieces, dm, mr, mc)
    enc_a, co_a = _stats(acc, c); enc_p, co_p = _stats(E, c); enc_b, co_b = _stats(dict(a=Db["a"], c=Db["c"], s=Db["s"], sC=Db["sC"], t=Db["t"], mean_r=Db["mean_r"], mean_C=Db["mean_C"]), c)
    wave = {k: _dev(E[k], acc[k]) for k in ("a", "c", "s", "sC")}; means = dict(mean_r=_dev(mr, D["mean_r"]), mean_C=_dev(mc, D["mean_C"]))
    per_window = {f"{nm}_window_{w + 1}": dict(coefficients=_dev(co_p[(nm, w)][0], co_a[(nm, w)][0]), power=float(np.max(np.abs(co_p[(nm, w)][1] / co_a[(nm, w)][1] - 1.0)))) for (nm, w) in co_a}
    compact = {k: _dev(enc_p[k], enc_a[k]) for k in sorted(enc_a) if not k.endswith("_status")}; status_eq = bool(all(np.array_equal(enc_p[k], enc_a[k]) for k in enc_a if k.endswith("_status")))
    out["production_form_against_accepted"] = dict(waveform_max_rel=wave, record_means_max_rel=means, per_window_max_rel=per_window, compact_diagnostics_max_rel=compact, status_fields_equal=status_eq, unit_carrier_max=E["unit_carrier_max"],
                                                   unit_constant=E["unit_constant"], stopband_amplitude=lp["response"]["stop_amp_max"], largest=float(max(list(wave.values()) + [v["coefficients"] for v in per_window.values()] + [v["power"] for v in per_window.values()])))
    # 3. the BLAS product of the accepted diagnostics against the kernel's row order, and its effect on the incoming-signal statistics
    out["incoming_row_order_against_blas"] = dict(max_abs=blas[0], max_abs_C=blas[1], max_rel=blas[0] / blas[1], bitwise=blas_bitwise, parcels_compared=int(R.N), parcels_demodulated=NP,
                                                  demodulate_max_rel=dict(c=_dev(D["c"], Db["c"]), sC=_dev(D["sC"], Db["sC"])), rate_outputs_bitwise=bool(np.array_equal(D["a"], Db["a"]) and np.array_equal(D["s"], Db["s"])),
                                                  compact_incoming_max_rel={k: _dev(enc_a[k], enc_b[k]) for k in sorted(enc_a) if (k.startswith("inc_") or k in ("beat_pc", "beat_fc", "beat_iso_sC", "beat_iso_x", "tgt_c", "blk_inc_f_t")) and not k.endswith("_status")},
                                                  kernel_row_order_equals_kernel=kernel_eq)
    # 4. synthetic inputs: a large mean with a weak modulated carrier, and two tones; three rows, 60 s; accepted function against the production form per window
    ns = rc.steps(60.0, dt); tt = t_of(np.arange(ns)); syn = {}
    sig = dict(large_mean_weak_carrier=np.array([5.0 + 1e-3 * (1 + 0.3 * np.cos(2 * np.pi * 0.05 * tt + k)) * np.cos(2 * np.pi * (41.3 + 0.1 * k) * tt + 0.7 * k) + 0.2 * np.sin(2 * np.pi * 0.03 * tt + k) for k in range(3)]),
               two_tones=np.array([0.5 + np.cos(2 * np.pi * 40.0 * tt + k) + 0.6 * np.cos(2 * np.pi * 42.1 * tt + 2 * k) for k in range(3)]))
    wins = [(t_ret + 4.0, t_ret + 30.0), (t_ret + 30.0, t_ret + 56.0)]
    for nm, X in sig.items():
        Xc = np.ascontiguousarray(X[::-1] * 0.5 + 1.0); Da = qn.demod_stream(lambda i0, i1: X[:, i0:i1].copy(), lambda i0, i1: Xc[:, i0:i1].copy(), ns, t_of, lp["A"], lp["B"], 3); cuts = list(range(40_000, ns, 40_000))
        scale = float(np.max(np.abs(X - X.mean(1, keepdims=True)))); dm, pieces = _stream(X, Xc, 3, dt, t_ret, cuts, None, True); mr = np.array([lg.math.fsum(col) for col in np.array([X[:, a:b].sum(1) for a, b in zip([0] + cuts, cuts + [ns])]).T]) / ns
        mc = np.array([lg.math.fsum(col) for col in np.array([Xc[:, a:b].sum(1) for a, b in zip([0] + cuts, cuts + [ns])]).T]) / ns; Es = lg.demod_finalize(pieces, dm, mr, mc); dtt = float(Da["t"][1] - Da["t"][0]); pw = {}
        for w, (lo, hi) in enumerate(wins):
            mk = (Da["t"] >= lo) & (Da["t"] < hi); pa = 0.5 * np.mean(np.abs(Da["a"][:, mk]) ** 2, 1); pp = 0.5 * np.mean(np.abs(Es["a"][:, mk]) ** 2, 1)
            Fa = np.array([ro.band(np.abs(Da["a"][i, mk]), dtt)[0] for i in range(3)]); Fp = np.array([ro.band(np.abs(Es["a"][i, mk]), dtt)[0] for i in range(3)]); Sa = np.array([ro.band(Da["s"][i, mk], dtt)[0] for i in range(3)]); Sp = np.array([ro.band(Es["s"][i, mk], dtt)[0] for i in range(3)])
            cs = scale * int(mk.sum()) / 4.0                                    # the Hann coefficient of an in-band sinusoid of the input amplitude
            pw[f"window_{w + 1}"] = dict(envelope_power=float(np.max(np.abs(pp / pa - 1.0))), envelope_coefficients=_dev(Fp, Fa), slow_coefficients=_dev(Sp, Sa), envelope_mean=[float(x) for x in np.abs(Da["a"][:, mk]).mean(1)],
                                         envelope_coefficients_on_input_scale=float(np.max(np.abs(Fp - Fa)) / cs), slow_coefficients_on_input_scale=float(np.max(np.abs(Sp - Sa)) / cs), slow_power_accepted=float(np.max(np.sum(np.abs(Sa) ** 2, 1))) / cs ** 2)
        uncorrected = lg.demod_finalize(pieces, dm, dm.mr, dm.mc)                # the stream without the mean correction, to show what the correction removes
        on_scale = {k: float(np.max(np.abs(Es[k] - Da[k])) / scale) for k in ("a", "c", "s", "sC")}
        syn[nm] = dict(input_scale=scale, mean=float(mr[0]), waveform_max_rel={k: _dev(Es[k], Da[k]) for k in ("a", "c", "s", "sC")}, waveform_on_input_scale=on_scale, per_window=pw,
                       without_correction_on_input_scale={k: float(np.max(np.abs(uncorrected[k] - Da[k])) / scale) for k in ("a", "s")}, slow_series_max_abs_accepted=float(np.max(np.abs(Da["s"]))),
                       note="deviations are gated on the input scale: |difference| over the largest |input - mean| (waveforms) or over the Hann coefficient of an in-band sinusoid of that amplitude (coefficients); a slow series "
                            "that is itself stopband residue has no meaningful relative deviation, which is listed and not gated",
                       largest=float(max(list(on_scale.values()) + [v[q] for v in pw.values() for q in ("envelope_power", "envelope_coefficients_on_input_scale", "slow_coefficients_on_input_scale")])))
    out["synthetic"] = syn
    pf = out["production_form_against_accepted"]; ib = out["incoming_row_order_against_blas"]
    out["pass_"] = bool(all(r["ok"] for r in rows.values()) and pf["largest"] < 1e-9 and pf["status_fields_equal"] and max(pf["compact_diagnostics_max_rel"].values()) < 1e-6 and ib["rate_outputs_bitwise"] and ib["max_rel"] < 1e-12
                        and ib["kernel_row_order_equals_kernel"] and all(v["largest"] < 1e-10 for v in syn.values()))
    return out


# ------------------------------------------------------------------ accepted worker -----------------------------------------------------
ROUNDING = ("car_", "inc_", "blk_", "beat_", "tgt_a", "tgt_c", "fast_bandpow", "fast_fullpow", "fast_segvar", "incoming_rms_filtered_diag")
# declared rounding classes: demodulation (mean removed after filtering), incoming-signal Welch powers (row order against BLAS), and the centered RMS of the filtered incoming
# signal, a diagnostic that the accepted worker reduces on the all-parcel matrix and the long worker parcel by parcel


def w_accepted():
    """r1_tdcs.record_tdcs (the accepted worker, with the tonic increment added to its verified native input by a wrapper of its
    branch_setup, as r1_tdcsdeep does) against the long worker on one two-window schedule and one case content: every array the two
    archives share. Demodulation and incoming-signal Welch arrays may differ by rounding (declared); every other shared array must be bitwise equal."""
    root = fresh("accepted"); c = new_case("A", MV, "native", B_SCHED, "witness-accepted"); cp = put_case(root, c); od = os.path.join(root, "out"); R = integrate_all(lg.Run(cp, od, os.path.join(root, "scratch")).open()); res = lg.finalize(R)
    ca = copy.deepcopy(c); ca["id"] = c["id"].replace(f"{lg.BLOCK}A", f"{lg.BLOCK}Aacc"); ca["variant"] = "accepted-worker"; cpa = put_case(root, ca); orig = td.branch_setup; info = {}
    def with_tonic(S, cc):
        Bs = orig(S, cc); return dict(Bs, p=lg.tonic_vector(Bs["p"], cc, info))
    td.branch_setup = with_tonic; t0 = time.time(); rss0 = rss_gb()
    try:
        ra = td.record_tdcs(cpa, out_dir=os.path.join(root, "out_accepted"), scratch_root=os.path.join(root, "scratch_accepted"))
    finally:
        td.branch_setup = orig; lg.configure()
    t_acc = time.time() - t0
    if ra.get("status") != "ok":
        return dict(pass_=False, accepted_status=ra.get("status"), error=ra.get("error"), traceback=(ra.get("traceback") or "")[-1500:])
    A = np.load(os.path.join(root, "out_accepted", "records", ca["id"] + ".npz")); B = np.load(os.path.join(od, "records", c["id"] + ".npz")); common = sorted(set(A.files) & set(B.files)); bit = []; rnd = {}; bad = {}
    for k in common:
        if A[k].shape != B[k].shape:
            bad[k] = f"shape {A[k].shape} against {B[k].shape}"; continue
        if np.array_equal(A[k], B[k], equal_nan=(A[k].dtype.kind in "fc")):
            bit.append(k)
        elif k.startswith(ROUNDING) and not k.endswith("_status"):
            rnd[k] = _dev(B[k], A[k])
        else:
            bad[k] = _dev(B[k], A[k]) if A[k].dtype.kind in "fc" else "differs"
    primary = ("coef", "scale", "power", "var", "flag", "e_cadence", "bold_mu", "bold_status", "cn_coef", "cn_power", "cn_flag", "cn_mu", "cn_status", "cn_mean", "mean_drive", "bold_component_coef", "rate_window", "f_cross", "f_phase", "n_cross",
               "resid", "endpoints", "phase_ends", "carrier_status", "carrier_reason", "delivered_mean", "delivered_rms", "delivered_min", "delivered_max", "incoming_rms", "mu_eff", "physical_ok", "counters", "final",
               "filter_init", "filter_final", "fc_final", "bandpow", "xpow", "env_bandpow", "env_coef", "env_power", "env_mean", "tgt_spec", "ridge_f", "ridge_p", "ridge_fwhm", "ridge_band", "sender_delivered_min", "sender_delivered_min_window",
               "onset_t", "onset_env_mean", "onset_rate_mean", "onset_a", "onset_u", "c_samples", "c_samples_idx", "c_last", "nnegdeliv", "dmin_onset", "dmin_retained", "stage_min_onset", "stage_min_retained", "field_u_mv", "tgt_demod_t")
    only_acc = sorted(set(A.files) - set(B.files)); absent_named = bool(all(any(k == q or k.startswith(q) for q in ("e_const", "cf_", "drive_cf_power", "crossing_", "plv", "kuramoto", "phase_valid", "phase_runs", "raw_sources", "y_quant_max")) for k in only_acc))
    sideA = json.load(open(os.path.join(root, "out_accepted", "records", ca["id"] + ".json")))["meta"]; sideB = json.load(open(os.path.join(od, "records", c["id"] + ".json")))["meta"]
    clos = dict(accepted=sideA["component_bold_closure"]["waveform_max_rel"], long=sideB["component_bold_closure"]["waveform_max_rel"], equal=bool(sideA["component_bold_closure"]["waveform_max_rel"] == sideB["component_bold_closure"]["waveform_max_rel"]
                                                                                                                                                     and sideA["component_bold_closure"]["windows"] == sideB["component_bold_closure"]["windows"]))
    out = dict(case=c["id"], accepted_case=ca["id"], tonic=info, shared_arrays=len(common), bitwise=len(bit), rounding={k: v for k, v in sorted(rnd.items())}, rounding_largest=(max(rnd.values()) if rnd else 0.0), other_differences=bad,
               primary_arrays_bitwise=bool(all(k in bit for k in primary)), primary_arrays=len(primary), only_in_accepted=only_acc, only_in_accepted_are_the_declared_absent_or_bookkeeping=absent_named, only_in_long=sorted(set(B.files) - set(A.files)),
               component_closure=clos, accepted_worker=dict(wall_s=t_acc, timings_s=ra.get("timings_s"), peak_rss_gb=ra.get("peak_rss_bytes", 0) / 1e9, process_peak_before_gb=rss0), long_worker=dict(timings_s=res["timings_s"], status=res["status"]))
    out["pass_"] = bool(res["status"] == "ok" and not bad and out["primary_arrays_bitwise"] and out["rounding_largest"] < 1e-9 and absent_named and clos["equal"] and info.get("dp_per_s") == ex.tonic_dp(MV))
    return out


# ------------------------------------------------------------------ explicit repair ----------------------------------------------------
def w_repair():
    """The repair command on refused sets of the small schedule. A set of five committed intervals (two windows with their diagnostics, the
    fast traces of two intervals retired) is copied and altered. Each copy must be refused by the record command without change, repaired
    by the repair command under the hash of its refusal report without losing a file, and completed by the record command; the completed
    record must equal the uninterrupted one in every archive array and in the numerical fingerprint, and must keep its quarantine and
    reports. Three further copies are not repairable and must stay as they are."""
    root = fresh("repair"); c = new_case("RP", MV, "native", S_SCHED, "witness-repair"); cp = put_case(root, c); cid = c["id"]; od0 = os.path.join(root, "out_ref")
    ref = lg.record_main(cp, od0, os.path.join(root, "scratch_ref")); aref = os.path.join(od0, "records", cid + ".npz")                    # the uninterrupted record
    R = lg.Run(cp, os.path.join(root, "out_set"), os.path.join(root, "set")).open()
    for _ in range(5):
        R.advance()
    base = R.P["dir"]; names = [s["name"] for s in R.segs]; segs = R.segs; fast_gone = sorted({s for (s, f) in lg.released(R.P, R.L) if not os.path.exists(os.path.join(R.P["chain"], s, f))}); wins = sorted(os.listdir(R.P["derived"])); del R
    def flip(path, where=0.5):
        with open(path, "r+b") as fh:
            fh.seek(int(os.path.getsize(path) * where)); b = fh.read(1); fh.seek(-1, 1); fh.write(bytes([b[0] ^ 1]))
    content = lambda t: sorted(v for k, v in t.items() if os.path.basename(k) != "events.json" and not os.path.basename(k).startswith("repair_"))
    out = {}
    def scenario(name, mutate, kept, windows, complete=True, sha=None, refused_first=True):
        v = os.path.join(root, "v_" + name); od = os.path.join(root, "out_" + name); shutil.copytree(base, os.path.join(v, cid)); P = lg.paths(v, cid); mutate(P); t0 = tree(v)
        r1 = lg.record_main(cp, od, v) if refused_first else dict(status="not called"); t1 = tree(v); reps = sorted(glob.glob(os.path.join(P["dir"], "refusal_*.json")))
        row = dict(first_call=r1["status"], reason=str(r1.get("error", ""))[:240], refusal_changed_nothing=bool(all(t1.get(k) == t0[k] for k in t0) and all(os.path.basename(a).startswith("refusal_") for a in set(t1) - set(t0))))
        rp = lg.repair_main(cp, od, v, sha or (lg.sha_file(reps[-1]) if reps else "0" * 64)); t2 = tree(v)
        row.update(repair=rp["status"], repair_problems=rp.get("problems"), intervals_kept=rp.get("intervals_kept"), windows_kept=rp.get("windows_kept"), moved=[m["entry"] for m in rp.get("moved", [])],
                   no_file_lost=bool(content(t2) == content(t1)), folder_unchanged_by_refused_repair=bool(t2 == t1))
        if not complete:
            row["ok"] = bool(rp["status"] == "repair_refused" and row["folder_unchanged_by_refused_repair"] and (not refused_first or (r1["status"] == "refused" and row["refusal_changed_nothing"])))
            out[name] = row; return
        r2 = lg.record_main(cp, od, v); arch = arrays_equal(aref, os.path.join(od, "records", cid + ".npz")) if r2.get("status") == "ok" else dict(pass_=False)
        co = r2.get("continuation") or {}; left = sorted(os.listdir(P["dir"])) if os.path.isdir(P["dir"]) else []; q = sorted(os.listdir(P["quarantine"])) if os.path.isdir(P["quarantine"]) else []
        t_out = published_tree(od); t_scr = tree(v) if os.path.isdir(v) else {}
        r3 = lg.record_main(cp, od, v); res_after = json.load(open(os.path.join(od, "results", cid + ".json")))                           # a further call returns the published result and changes no file
        row.update(second_call=r2.get("status"), second_call_error=str(r2.get("error", ""))[:240], archive_vs_uninterrupted=arch, numeric_equal=bool(co.get("numeric_sha256") == ref["continuation"]["numeric_sha256"]), attempts=co.get("attempts"),
                   repairs_in_result=co.get("repairs"), attempt_head_steps=co.get("attempt_head_steps"), kept_after_publication=left, quarantine_after_publication=q, third_call=r3.get("status"), result_kept_by_third_call=bool(res_after.get("status") == "ok"),
                   third_call_returns_the_published_result=bool(r3 == res_after and r3.get("npz_sha256") == r2.get("npz_sha256")), third_call_changed_nothing=bool(published_tree(od) == t_out and (tree(v) if os.path.isdir(v) else {}) == t_scr))
        row["ok"] = bool(r1["status"] == "refused" and row["refusal_changed_nothing"] and rp["status"] == "repaired" and row["no_file_lost"] and rp["intervals_kept"] == kept and rp["windows_kept"] == windows and r2.get("status") == "ok"
                         and arch["pass_"] and row["numeric_equal"] and co.get("repairs") == 1 and co.get("attempt_head_steps", [None])[-1] == segs[kept - 1]["k1"] and len(q) >= len(rp["moved"])
                         and any(x.startswith("repair_") for x in left) and any(x.startswith("refusal_") for x in left) and "chain" not in left and r3.get("status") == "ok" and row["result_kept_by_third_call"]
                         and row["third_call_returns_the_published_result"] and row["third_call_changed_nothing"])
        out[name] = row
    scenario("tail_data_altered", lambda P: flip(os.path.join(P["chain"], names[4], "r.npy")), 4, 2)
    scenario("interval_with_retired_traces_altered", lambda P: flip(os.path.join(P["chain"], names[3], "c.npy")), 3, 2)
    scenario("window_diagnostics_altered", lambda P: flip(os.path.join(P["derived"], "win_00", "win.bin")), 2, 0)
    scenario("interval_missing", lambda P: shutil.rmtree(os.path.join(P["chain"], names[2])), 2, 2)
    scenario("overlapping_entry_added", lambda P: shutil.copytree(os.path.join(P["chain"], names[1]), os.path.join(P["chain"], lg.seg_name(segs[1]["k0"], segs[2]["k1"]))), 5, 2)
    def other_sources(P):
        g = json.load(open(P["genesis"])); k = "manuscript/code/ping/r1_tdcs.py"; g["pins"][k] = "0" * 64; g["pins_sha256"] = lg.sha_obj(g["pins"]); open(P["genesis"], "wb").write(lg.canon(g))
    scenario("record_of_other_sources", other_sources, None, None, complete=False)
    scenario("hash_of_another_refusal", lambda P: flip(os.path.join(P["chain"], names[4], "r.npy")), None, None, complete=False, sha="0" * 64)
    scenario("record_without_refusal", lambda P: None, None, None, complete=False, refused_first=False)
    # after a repair, an interval that kept diagnostics had read must be reproduced: diagnostics that name another hash for it stop the record
    v = os.path.join(root, "v_kept_diagnostics_of_other_files"); od = os.path.join(root, "out_kept_diagnostics_of_other_files"); shutil.copytree(base, os.path.join(v, cid)); P = lg.paths(v, cid); shutil.rmtree(os.path.join(P["chain"], names[2]))
    r1 = lg.record_main(cp, od, v); rp = lg.repair_main(cp, od, v, lg.sha_file(sorted(glob.glob(os.path.join(P["dir"], "refusal_*.json")))[-1])); mp = os.path.join(P["derived"], "win_00", "manifest.json"); man = json.load(open(mp))
    for r_ in man["inputs"]:
        if r_["segment"] == names[2] and r_["file"] == "r.npy":
            r_["sha256"] = "0" * 64
    open(mp, "wb").write(lg.canon(man)); r2 = lg.record_main(cp, od, v)
    out["recomputed_interval_differs_from_kept_diagnostics"] = dict(first_call=r1["status"], repair=rp["status"], second_call=r2["status"], reason=str(r2.get("error", ""))[:240], interval_committed=os.path.isdir(os.path.join(P["chain"], names[2])),
                                                                    ok=bool(rp["status"] == "repaired" and r2["status"] == "refused" and "differ from the files that committed window diagnostics read" in str(r2.get("error")) and not os.path.isdir(os.path.join(P["chain"], names[2]))))
    return dict(case=cid, set=dict(intervals=names, windows_committed=wins, intervals_with_retired_traces=fast_gone), uninterrupted=dict(status=ref["status"], numeric_sha256=ref["continuation"]["numeric_sha256"]), scenarios=out,
                pass_=bool(ref["status"] == "ok" and len(fast_gone) == 2 and wins == ["win_00", "win_01"] and all(v["ok"] for v in out.values())))


# ------------------------------------------------------------------ case options -------------------------------------------------------
def w_options():
    """One case twice on the small schedule: with the default options, and with the identity check and the all-parcel demodulation export
    off, the modal phase statistics on and the target's crossing times not stored. The options must change only the outputs they
    govern: every other archive array and every committed interval are equal, and both records pass the launcher's acceptance."""
    import r1_tdcslow_run as lr
    root = fresh("options"); res = {}; arch = {}; acc = {}; variant = dict(identity_check=False, demod_export=False, modal_plv=True, target_crossing_times=False)
    for tag, opt in (("default", None), ("variant", variant)):
        c = new_case("OP", MV, "native", S_SCHED, "witness-options-" + tag, options=opt); cp = put_case(root, c); od = os.path.join(root, "out_" + tag); res[tag] = lg.record_main(cp, od, os.path.join(root, "scratch_" + tag))
        arch[tag] = os.path.join(od, "records", c["id"] + ".npz"); acc[tag] = lr.accept(c, res[tag], od, 0, None, need_primary=False) if res[tag].get("status") == "ok" else (False, [str(res[tag].get("error"))[:300]])
    if not all(r.get("status") == "ok" for r in res.values()):
        return dict(status={k: v.get("status") for k, v in res.items()}, errors={k: str(v.get("error"))[:400] for k, v in res.items()}, pass_=False)
    with np.load(arch["default"]) as A, np.load(arch["variant"]) as B:
        only_d = sorted(set(A.files) - set(B.files)); only_v = sorted(set(B.files) - set(A.files)); differ = sorted(k for k in set(A.files) & set(B.files) if A[k].shape != B[k].shape or not np.array_equal(A[k], B[k], equal_nan=(A[k].dtype.kind in "fc")))
        shared = len(set(A.files) & set(B.files)); n_ct = [int(A["tgt_crossing_times"].size), int(B["tgt_crossing_times"].size)]; plv_shape = list(B["plv"].shape) if "plv" in B.files else None
    rd, rv = res["default"], res["variant"]; ods = {t_: os.path.dirname(os.path.dirname(arch[t_])) for t_ in arch}; cont = {t_: json.load(open(os.path.join(ods[t_], res[t_]["continuation"]["file"]))) for t_ in arch}
    num = lambda c_: [(s_["k0"], s_["k1"], s_["state"], s_["streams"], s_["demod"]) for s_ in c_["segments"]]                                   # the window files hold the modal statistics when the option is on, so only the intervals are compared
    out = dict(variant_options=variant, intervals=len(cont["default"]["segments"]), intervals_equal=int(sum(a == b for a, b in zip(num(cont["default"]), num(cont["variant"])))),
               window_files_equal=bool([w["sha256"] for w in cont["default"]["windows"]] == [w["sha256"] for w in cont["variant"]["windows"]]), shared_arrays=shared, arrays_only_in_default=only_d, arrays_only_in_variant=only_v, arrays_differing=differ, target_crossing_times_stored=n_ct, plv_shape=plv_shape,
               identity_checked=[rd["observer_identity"]["checked"], rv["observer_identity"]["checked"]],
               demodulation_export=[rd["diagnostic_export"] is not None, rv["diagnostic_export"] is not None], accepted=[acc["default"][0], acc["variant"][0]], acceptance_problems=[acc["default"][1], acc["variant"][1]],
               witnesses=[rd["witnesses"], rv["witnesses"]], final_stage_s=[rd["final_stage_s"], rv["final_stage_s"]])
    out["pass_"] = bool(differ == ["tgt_crossing_times"] and not only_d and "plv" in only_v and out["intervals_equal"] == out["intervals"] > 0 and not out["window_files_equal"] and out["identity_checked"] == [True, False] and out["demodulation_export"] == [True, False]
                        and out["accepted"] == [True, True] and n_ct[0] > 0 and n_ct[1] == 0 and all(rd["witnesses"].values()) and all(rv["witnesses"].values()))
    return out


# ------------------------------------------------------------------ the worker as a process --------------------------------------------
def w_process():
    """Three records of one numerical case on the schedule of two 20-s windows, under distinct identities, each as a worker process: U uninterrupted; X
    restarting itself as a new process at two declared steps and before the final stage; K terminated by SIGTERM while it integrates
    and continued by a second process. The benchmark comparison of twins is applied to (U, X) and (U, K); U and X keep their committed
    chains, which are verified from disk and compared file by file, as the benchmark report does."""
    import signal
    import r1_tdcslow_run as lr
    root = fresh("process"); od = os.path.join(root, "out"); sd = os.path.join(root, "scratch"); env = dict(os.environ, **dd.THREAD_ENV); dt = lg.s3b.DT; cmd = lambda p: [sys.executable, os.path.join(HERE, "r1_tdcslong.py"), "record", p, od, sd]
    def mk(lab, reexec=None, keep=False):
        c = new_case(lab, MV, "native", A_SCHED, "witness-process", options=dict(target_raw=True))   # two 20-s windows and the target traces, so that the launcher's admission witness can compare the pair in full
        if reexec:
            c["continuation"]["reexec_at"] = reexec
        if keep:
            c["continuation"]["keep_chain"] = True
        return c, put_case(root, c)
    cu, pu = mk("PU", keep=True); p0 = subprocess.run(cmd(pu), cwd=HERE, env=env, capture_output=True, text=True)
    ru = json.load(open(os.path.join(od, "results", cu["id"] + ".json"))) if os.path.exists(os.path.join(od, "results", cu["id"] + ".json")) else dict(status="absent", error=p0.stderr[-1500:])
    cx, px = mk("PX", [rc.steps(20.0, dt), rc.steps(40.0, dt), "final"], keep=True); t0 = time.time(); p = subprocess.run(cmd(px), cwd=HERE, env=env, capture_output=True, text=True); tx = time.time() - t0
    rx = json.load(open(os.path.join(od, "results", cx["id"] + ".json"))) if os.path.exists(os.path.join(od, "results", cx["id"] + ".json")) else dict(status="absent", error=p.stderr[-1500:])
    ex_ = None
    if rx.get("status") == "ok":
        ev = json.load(open(os.path.join(od, rx["continuation"]["file"])))["events"]; st = [e for e in ev if e.get("kind") == "start"]
        ex_ = dict(exit_code=p.returncode, attempts=rx["continuation"]["attempts"], attempt_head_steps=rx["continuation"]["attempt_head_steps"], one_process_id=bool(len({e["pid"] for e in st}) == 1), twins=lr.compare_twins(od, cu["id"], od, cx["id"]), wall_s=tx,
                   chains_on_disk=lr.compare_chains(sd, cu["id"], cx["id"]), retention=[ru.get("retention"), rx.get("retention")])
    ck, pk = mk("PK"); P = lg.paths(sd, ck["id"]); t0 = time.time(); q = subprocess.Popen(cmd(pk), cwd=HERE, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); n_at = None
    while q.poll() is None and time.time() - t0 < 300:
        n = len(os.listdir(P["chain"])) if os.path.isdir(P["chain"]) else 0
        if n >= 3:
            n_at = n; q.send_signal(signal.SIGTERM); break
        time.sleep(0.05)
    code1 = q.wait(60); kept = sorted(os.listdir(P["chain"])) if os.path.isdir(P["chain"]) else []; res1 = os.path.exists(os.path.join(od, "results", ck["id"] + ".json")); left = sorted(os.listdir(P["work"])) if os.path.isdir(P["work"]) else []
    p2 = subprocess.run(cmd(pk), cwd=HERE, env=env, capture_output=True, text=True); rk = json.load(open(os.path.join(od, "results", ck["id"] + ".json"))) if os.path.exists(os.path.join(od, "results", ck["id"] + ".json")) else dict(status="absent", error=p2.stderr[-1500:])
    kk = None
    if rk.get("status") == "ok":
        kk = dict(first_exit_code=code1, intervals_committed_at_signal=n_at, intervals_kept=len(kept), result_after_signal=res1, unfinished_directories_left=left, second_exit_code=p2.returncode, attempts=rk["continuation"]["attempts"],
                  attempt_head_steps=rk["continuation"]["attempt_head_steps"], quarantined=rk["continuation"]["quarantined"], twins=lr.compare_twins(od, cu["id"], od, ck["id"]), scratch_removed=bool(not os.path.exists(P["dir"])))
    ch = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e9
    out = dict(uninterrupted=dict(id=cu["id"], status=ru["status"]), restarted_as_new_process=ex_ or rx, terminated_and_continued=kk or rk, largest_child_peak_rss_gb=ch, command="../.venv/bin/python r1_tdcslong.py record <case> <out_dir> <scratch_root>")
    out["pass_"] = bool(ru["status"] == "ok" and ex_ and ex_["exit_code"] == 0 and ex_["attempts"] == 4 and ex_["one_process_id"] and ex_["twins"]["pass_"] and ex_["chains_on_disk"]["pass_"] and kk and kk["scratch_removed"]
                        and kk["first_exit_code"] == -signal.SIGTERM and not kk["result_after_signal"]
                        and kk["second_exit_code"] == 0 and kk["attempts"] == 2 and kk["twins"]["pass_"] and kk["attempt_head_steps"][1] == kk["intervals_kept"] * lg.rc.steps(CKPT, dt) and ch < 2.0)
    return out


# ------------------------------------------------------------------ release geometry (no trajectory) -----------------------------------
def w_geometry():
    """The retirement rule on a stand-in set, without a trajectory. The layout of the small schedule; five committed intervals whose stream
    files are a few bytes under their true hashes; and the diagnostics manifests of the first two windows, whose inputs and releases
    are formed here from the window steps, not by the worker's function. The unaltered set must verify, release exactly the fast
    traces of the retained intervals that end before the last interval of each window, and retirement must delete those files and no
    other. Every alteration names a file under its legitimate hash; it must be refused by verify_derived, the altered manifest and
    those after it must release nothing, and retirement must leave the named file in place. With the last interval of the second
    window uncommitted, as after a repair, the fast traces that only the second window releases must stay until that interval is
    committed."""
    root = fresh("geometry"); c = new_case("GM", MV, "native", S_SCHED, "witness-geometry", options=dict(target_raw=True)); cp = put_case(root, c); R0 = lg.Run(cp, os.path.join(root, "out"), os.path.join(root, "unused")).prepare()
    L = R0.L; G = R0.G_; n_ck = L["n_ck"]; plan = [tuple(x) for x in L["plan"]][:5]; ret = [iv for iv in plan if iv[0] >= L["n_A"]]; fast = ("raw.npy", "y.npy", "zp.npy"); streams = ("c.npy", "r.npy", "raw.npy", "tgt.npy", "y.npy", "zp.npy")
    nm = lambda iv: lg.seg_name(*iv); sha = lambda b: hashlib.sha256(b).hexdigest(); content = lambda iv, f: f"{nm(iv)}/{f}".encode() * 3
    def build(v, committed=plan, windows=(0, 1)):
        """The stand-in record folder v: committed intervals and the manifests of the given windows. Returns (paths, segments)."""
        P = lg.paths(v, c["id"]); segs = []
        for iv in committed:
            d = os.path.join(P["chain"], nm(iv)); os.makedirs(d); files = {"state.bin": b"state of " + nm(iv).encode()}
            if iv in ret:
                files.update({f: content(iv, f) for f in streams})
            for f, b in files.items():
                open(os.path.join(d, f), "wb").write(b)
            segs.append(dict(name=nm(iv), k0=iv[0], k1=iv[1], dir=d, manifest_sha256="-", manifest=dict(retained=iv in ret, files={f: dict(sha256=sha(b), bytes=len(b)) for f, b in files.items()})))
        for w in windows:
            a, b = L["wins_abs"][w]; wd = os.path.join(P["derived"], f"win_{w:02d}"); os.makedirs(wd); open(os.path.join(wd, "win.bin"), "wb").write(b"diagnostics %d" % w)
            reads = [iv for iv in ret if a - n_ck <= iv[0] < b]; frees = [iv for iv in ret if iv[1] < b]                    # from the interval that ends at the window start to the window end; every interval before the last of the window
            man = dict(format=lg.FORMAT, id=c["id"], window=w, steps=[int(a), int(b)], index={}, file=dict(sha256=lg.sha_file(os.path.join(wd, "win.bin")), bytes=os.path.getsize(os.path.join(wd, "win.bin"))),
                       inputs=[dict(segment=nm(iv), file=f, sha256=sha(content(iv, f))) for iv in reads for f in streams], releases=[dict(segment=nm(iv), file=f, sha256=sha(content(iv, f))) for iv in frees for f in fast],
                       kept=nm((b - n_ck, b)), verified=dict(pass_=True), carrier_reason_text=[], genesis_sha256=G["genesis_sha256"])
            open(os.path.join(wd, "manifest.json"), "wb").write(lg.canon(man))
        return P, segs
    def retire(v, P, segs):
        """Run.retire_fast on the stand-in set; returns the files it deleted, or the refusal."""
        Rv = lg.Run(cp, os.path.join(root, "out"), v).prepare(); Rv.segs = segs; Rv.store = lg.Store([], Rv.N); before = set(tree(P["chain"]))
        try:
            Rv.retire_fast(); err = None
        except lg.Refused as e:
            err = str(e)[:200]
        return sorted(before - set(tree(P["chain"]))), err
    def edit(P, w, fn):
        mp = os.path.join(P["derived"], f"win_{w:02d}", "manifest.json"); man = json.load(open(mp)); fn(man); open(mp, "wb").write(lg.canon(man))
    ent = lambda iv, f: dict(segment=nm(iv), file=f, sha256=sha(content(iv, f)))
    # the unaltered set
    v = os.path.join(root, "v_unaltered"); P, segs = build(v); mans, pr, expect = lg.verify_derived(P, G, L, segs); rel = sorted(lg.released(P, L)); want = sorted((nm(iv), f) for iv in ret[:2] for f in fast); gone, err = retire(v, P, segs)
    log = json.load(open(P["retired"])) if os.path.exists(P["retired"]) else []
    out = dict(set=dict(case=c["id"], intervals=[nm(iv) for iv in plan], retained=[nm(iv) for iv in ret], windows=[list(L["wins_abs"][w]) for w in (0, 1)], checkpoint_steps=int(n_ck)),
               unaltered=dict(problems=pr, manifests_held=len(mans), released=[list(x) for x in rel], released_as_the_window_steps_give=bool(rel == want), deleted=gone, refusal=err, retirement_log=len(log),
                              ok=bool(not pr and len(mans) == 2 and not expect and rel == want and err is None and gone == sorted(os.path.join(a_, f) for a_, f in want) and len(log) == len(want))))
    # altered manifests: each names its file under the hash of the committed interval
    alt = {}
    def case(name, w, fn, expect_reason, kept_file=None, **kw):
        """One alteration of the manifest of window w. Only the windows before w may release: with w = 0 nothing is deleted, with w = 1 the
        fast traces of the retained interval before scoring, which window 0 releases."""
        v = os.path.join(root, "v_" + name); P, segs = build(v, **kw); edit(P, w, fn); mans, pr, _ = lg.verify_derived(P, G, L, segs); rel = lg.released(P, L); gone, err = retire(v, P, segs); held = len(mans)
        still = None if kept_file is None else os.path.exists(os.path.join(P["chain"], *kept_file)); may = sorted(os.path.join(nm(ret[0]), f) for f in fast) if w else []
        alt[name] = dict(window=w, problems=[x[:200] for x in pr], manifests_held=held, named_file_released=(None if kept_file is None else bool(tuple(kept_file) in rel)), named_file_still_present=still, deleted=gone,
                         ok=bool(pr and any(expect_reason in x for x in pr) and held == w and (kept_file is None or (tuple(kept_file) not in rel and still)) and gone == may and sorted(os.path.join(*k) for k in rel) == may))
        shutil.rmtree(v)
    i2, i3, i4 = ret[0], ret[1], ret[2]                                        # the retained interval before scoring, the one of window 0, the one of window 1
    case("release_of_a_slow_stream", 1, lambda m: m["releases"].append(ent(i3, "r.npy")), "not a fast trace", (nm(i3), "r.npy"))
    case("release_of_the_boundary_interval", 1, lambda m: m["releases"].append(ent(i4, "raw.npy")), "the last interval of the window", (nm(i4), "raw.npy"))
    case("release_of_its_own_last_interval_by_window_0", 0, lambda m: m["releases"].extend(ent(i3, f) for f in fast), "the last interval of the window", (nm(i3), "y.npy"), committed=plan[:4], windows=(0,))
    case("release_of_a_later_interval", 0, lambda m: m["releases"].append(ent(i4, "zp.npy")), "an interval after the window", (nm(i4), "zp.npy"))
    case("release_of_the_target_trace", 1, lambda m: m["releases"].append(ent(i3, "tgt.npy")), "not a fast trace", (nm(i3), "tgt.npy"))
    case("release_of_a_state_file", 1, lambda m: m["releases"].append(dict(segment=nm(i3), file="state.bin", sha256=sha(b"state of " + nm(i3).encode()))), "not a fast trace", (nm(i3), "state.bin"))
    case("release_of_an_interval_before_retention", 1, lambda m: m["releases"].append(dict(segment=nm(plan[0]), file="state.bin", sha256=sha(b"state of " + nm(plan[0]).encode()))), "not a retained interval of this record", (nm(plan[0]), "state.bin"))
    case("release_of_a_foreign_interval", 1, lambda m: m["releases"].append(dict(segment=lg.seg_name(7, 11), file="raw.npy", sha256="f" * 64)), "not a retained interval of this record")
    case("release_dropped", 1, lambda m: m["releases"].pop(0), "which the layout releases")
    case("input_dropped", 1, lambda m: m["inputs"].pop(0), "which the window reads")
    case("input_of_a_later_interval_added", 0, lambda m: m["inputs"].append(ent(i4, "r.npy")), "which the layout does not list for this window")
    case("inputs_reordered", 1, lambda m: m["inputs"].reverse(), "repeated or out of order")
    case("kept_interval_renamed", 1, lambda m: m.update(kept=nm(i3)), "differs from the last interval of the window")
    case("release_without_hash", 1, lambda m: m["releases"][0].pop("sha256"), "malformed")
    out["altered"] = alt
    # after a repair: the last interval of window 1 is not committed; its diagnostics constrain the recomputation and release nothing yet
    v = os.path.join(root, "v_pending"); P, segs = build(v, committed=plan[:4]); mans, pr, expect = lg.verify_derived(P, G, L, segs); gone, err = retire(v, P, segs); only0 = sorted(os.path.join(nm(i2), f) for f in fast)
    iv = plan[4]; d = os.path.join(P["chain"], nm(iv)); os.makedirs(d); files = {"state.bin": b"state of " + nm(iv).encode(), **{f: content(iv, f) for f in streams}}
    for f, b in files.items():
        open(os.path.join(d, f), "wb").write(b)
    segs2 = segs + [dict(name=nm(iv), k0=iv[0], k1=iv[1], dir=d, manifest_sha256="-", manifest=dict(retained=True, files={f: dict(sha256=sha(b), bytes=len(b)) for f, b in files.items()}))]; gone2, err2 = retire(v, P, segs2)
    out["pending_recomputation"] = dict(problems=pr, manifests_held=len(mans), recomputation_constrained={k: sorted(v_) for k, v_ in expect.items()}, deleted_while_pending=gone, deleted_once_committed=gone2,
                                        ok=bool(not pr and len(mans) == 2 and sorted(expect.get(nm(iv), {})) == sorted(streams) and err is None and gone == only0 and err2 is None and gone2 == sorted(os.path.join(nm(i3), f) for f in fast)))
    out["pass_"] = bool(out["unaltered"]["ok"] and all(a_["ok"] for a_ in alt.values()) and out["pending_recomputation"]["ok"])
    shutil.rmtree(root); return out


# ------------------------------------------------------------------ publication transaction (no trajectory) ----------------------------
def w_publication():
    """The publication of a completed final stage, without a trajectory: record folders as the final stage leaves them, with stand-in output
    files of a few bytes, the genesis of the case under the current sources, and the journal written by the worker's own function.
    Identity: a call with the same identifier and another release, another case, other pins or other references must be refused before
    any staged file moves, with the staged files and the journal unchanged; the original call then publishes. Interruptions: the
    publication is stopped while it removes the scratch, immediately before the retention log is completed, immediately after it,
    and after the journal is removed; each time the next call must return the accepted result with the published files unchanged, and
    a further call must change nothing. A published record under another call is refused and stays as it is.
    Completeness: the staged set is the one that the case requires, formed here by role and not by the worker's function: archive,
    sidecar, continuation record and result, the pinned means of a record that is its own reference, the all-parcel demodulation
    and the target traces when the case declares them. A journal that omits one of these entries, repeats one, lists another
    file or a path outside the staged folder, or names another result file must be refused, as must a result that is not the
    accepted result of the record or that names another file than the journal lists, before a file is moved and in a
    publication of which some files are already in the output folder. Each refusal must leave every file of the record folder
    and of the output folder as it was, apart from the refusal report and the refused status that the record command writes. A
    publication interrupted between two moves must complete at the next call, and a completed publication whose transaction is
    incomplete must be refused without a change."""
    root = fresh("publication"); c0 = new_case("PB", MV, "native", S_SCHED, "witness-publication"); out = {}; hb = lambda b: hashlib.sha256(b).hexdigest()
    def stage(name, c, keep=False):
        """The record folder of case c as the final stage leaves it before publication, with every file that the case requires as a stand-in
        of a few bytes and a result that names them. Returns its handles; roles maps each role to its relative path."""
        d = os.path.join(root, name); os.makedirs(d); c = json.loads(json.dumps(c)); c["continuation"]["keep_chain"] = bool(keep); cp = os.path.join(d, "case.json"); json.dump(c, open(cp, "w"), indent=1)
        od = os.path.join(d, "out"); sd = os.path.join(d, "scratch"); R = lg.Run(cp, od, sd).prepare(); P = R.P; cid = R.cid
        for k in ("chain", "work", "quarantine", "derived"):
            os.makedirs(P[k])
        lg.write_canon(P["genesis"], R.G_)
        for rel, b in (("chain/0000000000_0000040000/state.bin", b"committed state"), ("derived/win_00/win.bin", b"window diagnostics"), ("quarantine/000_0000040000_0000080000.partial/r.npy", b"moved aside"), ("events.json", b'{"rows": []}')):
            os.makedirs(os.path.dirname(os.path.join(P["dir"], rel)), exist_ok=True); open(os.path.join(P["dir"], rel), "wb").write(b)
        opt = c["continuation"]["options"]; art = dict(archive=(f"records/{cid}.npz", b"stand-in archive"), sidecar=(f"records/{cid}.json", b'{"stand_in": true}'), continuation=(f"continuation/{cid}.json", b"{}"))
        if c["native_reference"].get("self"):
            art["normalization"] = (f"norm/{cid}.json", b'{"stand_in": "pinned means"}')
        if opt["demod_export"]:
            art["diagnostic_export"] = (f"demod/{cid}.npz", b"stand-in demodulation of every parcel")
        if opt["target_raw"]:
            art["target_traces"] = (f"target/{cid}.npz", b"stand-in target traces")
        named = lambda role, *more: (dict(file=art[role][0], sha256=hb(art[role][1]), **{k: v for k, v in more}) if role in art else None)
        res = dict(status="ok", id=cid, release=c.get("release"), stand_in="publication witness: no trajectory", retention=dict(retired=True, chain_kept=bool(keep)), npz_sha256=hb(art["archive"][1]),
                   archive_bytes=len(art["archive"][1]) + len(art["sidecar"][1]), continuation=named("continuation"), normalization=named("normalization"),
                   diagnostic_export=named("diagnostic_export", ("bytes", len(art.get("diagnostic_export", ("", b""))[1])), ("record_npz_sha256", hb(art["archive"][1]))),
                   target_traces=named("target_traces", ("bytes", len(art.get("target_traces", ("", b""))[1]))))
        art["result"] = (f"results/{cid}.json", json.dumps(res).encode())
        for rel, b in art.values():
            os.makedirs(os.path.dirname(os.path.join(P["final"], rel)), exist_ok=True); open(os.path.join(P["final"], rel), "wb").write(b)
        lg.write_journal(R); J = json.load(open(P["publish"]))
        return dict(dir=d, case=c, cp=cp, od=od, sd=sd, P=P, cid=cid, files={e["rel"]: e["sha256"] for e in J["files"]}, journal_sha256=lg.sha_file(P["publish"]), keep=keep, roles={k: v[0] for k, v in art.items()}, result=res)
    def state(h):
        P = h["P"]; rp = os.path.join(h["od"], "records", h["cid"] + "_retention.json"); log = json.load(open(rp)) if os.path.exists(rp) else None
        return dict(journal=os.path.exists(P["publish"]), archive=os.path.exists(os.path.join(h["od"], "records", h["cid"] + ".npz")), retention_log=log is not None, retention_completed=bool(log and "completed" in log),
                    scratch=os.path.isdir(P["dir"]), chain_file=os.path.exists(os.path.join(P["chain"], "0000000000_0000040000", "state.bin")), staged=os.path.isdir(P["final"]))
    def placed(h):
        return bool(all(os.path.exists(os.path.join(h["od"], rel)) and lg.sha_file(os.path.join(h["od"], rel)) == sha for rel, sha in h["files"].items()))
    def variant(h, name, c):
        p_ = os.path.join(h["dir"], "variant_" + name + ".json"); json.dump(c, open(p_, "w"), indent=1); return p_
    # ---- identity: one staged publication, six calls that are not its own
    h = stage("identity", c0); P = h["P"]; staged0 = tree(P["final"]); rows = {}
    def refused(name, cp_, expect, patch=None):
        keep_ = {k: getattr(lg, k) for k in (patch or {})}
        for k, v_ in (patch or {}).items():
            setattr(lg, k, v_)
        try:
            r = lg.record_main(cp_, h["od"], h["sd"])
        finally:
            for k, v_ in keep_.items():
                setattr(lg, k, v_)
            lg.configure()
        st = state(h); rows[name] = dict(status=r.get("status"), reason=str(r.get("error", ""))[:260], reason_as_expected=bool(expect in str(r.get("error", ""))), staged_files_unchanged=bool(tree(P["final"]) == staged0),
                                         journal_unchanged=bool(st["journal"] and lg.sha_file(P["publish"]) == h["journal_sha256"]), archive_published=st["archive"], retention_log=st["retention_log"])
        rows[name]["ok"] = bool(r.get("status") == "refused" and rows[name]["reason_as_expected"] and rows[name]["staged_files_unchanged"] and rows[name]["journal_unchanged"] and not st["archive"] and not st["retention_log"] and st["chain_file"])
    pn = lg.pins(); k_pin = "manuscript/code/ping/r1_q2natc.py"; fz = dict(lg.frozen_hashes()); k_fz = "manuscript/code/ping/r1_tdcs.py"; fz2 = dict(fz, **{k_fz: "6" * 64})
    refused("another_release", variant(h, "release", dict(h["case"], release="witness-publication-other")), "release of the publication journal")
    refused("another_case_under_the_same_identifier", variant(h, "case", dict(new_case("PB", 1.0, "native", S_SCHED, "witness-publication"), continuation=dict(new_case("PB", 1.0, "native", S_SCHED, "witness-publication")["continuation"], keep_chain=False))), "case_sha256 of the publication journal")
    refused("other_worker_pins", h["cp"], "pins_sha256 of the publication journal", patch=dict(pins=lambda: dict(pn, **{k_pin: "0" * 64})))
    refused("other_references", h["cp"], "references_sha256 of the publication journal", patch=dict(frozen_hashes=lambda: dict(fz2), FROZEN=dict(fz2)))
    refused("frozen_source_off_its_reviewed_hash", h["cp"], "not those of a record that the worker prepares", patch=dict(frozen_hashes=lambda: dict(fz2)))
    gp = json.load(open(P["genesis"])); g2 = dict(gp, pins_sha256="0" * 64); open(P["genesis"], "wb").write(lg.canon(g2)); refused("genesis_file_of_other_pins", h["cp"], "genesis file of the record differs"); open(P["genesis"], "wb").write(lg.canon(gp))
    r = lg.record_main(h["cp"], h["od"], h["sd"]); st = state(h); reports = sorted(x for x in os.listdir(P["dir"]) if x.startswith("refusal_")) if st["scratch"] else []
    own = dict(status=r.get("status"), published_files_have_the_journal_hashes=placed(h), state=st, refusal_reports_kept=len(reports), quarantine_kept=os.path.isdir(P["quarantine"]),
               ok=bool(r.get("status") == "ok" and placed(h) and not st["journal"] and st["retention_completed"] and not st["staged"] and len(reports) == len(rows) and os.path.isdir(P["quarantine"])))
    out["identity"] = dict(refusals=rows, own_call=own, ok=bool(all(v["ok"] for v in rows.values()) and own["ok"]))
    # ---- a staged file altered, and a journal without the identity of its run: refused before anything moves
    more = {}
    h = stage("staged_file_altered", c0); ap = os.path.join(h["P"]["final"], "records", h["cid"] + ".npz"); open(ap, "wb").write(b"stand-in archivE"); r = lg.record_main(h["cp"], h["od"], h["sd"]); st = state(h)
    more["staged_file_altered"] = dict(status=r.get("status"), reason=str(r.get("error", ""))[:200], files_published=sorted(k for k in tree(h["od"]) if k.split(os.sep)[0] not in ("logs", "results")),
                                       ok=bool(r.get("status") == "refused" and "missing or altered" in str(r.get("error")) and st["journal"] and not st["archive"] and not [k for k in tree(h["od"]) if k.split(os.sep)[0] not in ("logs", "results")]))
    h = stage("journal_without_identity", c0); J = json.load(open(h["P"]["publish"])); open(h["P"]["publish"], "wb").write(lg.canon(dict(id=J["id"], result=J["result"], files=J["files"]))); r = lg.record_main(h["cp"], h["od"], h["sd"]); st = state(h)
    more["journal_without_identity"] = dict(status=r.get("status"), reason=str(r.get("error", ""))[:200], ok=bool(r.get("status") == "refused" and "case_sha256 of the publication journal is None" in str(r.get("error")) and st["journal"] and not st["archive"]))
    out["staged_evidence"] = dict(more, ok=bool(all(v["ok"] for v in more.values())))
    # ---- interruptions of the retention, on either side of its completion
    points = ("while the scratch is removed", "before the retention log is completed", "after the retention log is completed", "after the journal is removed")
    def interrupted(h, point):
        P = h["P"]; n = dict(k=0); real = dict(rmtree=shutil.rmtree, write=lg.rs._write, remove=os.remove)
        def rmtree(path, *a, **k):
            n["k"] += 1
            if n["k"] == 2:
                raise KeyboardInterrupt(point)
            return real["rmtree"](path, *a, **k)
        def write(path, obj):
            if isinstance(obj, dict) and "completed" in obj and str(path).endswith("_retention.json"):
                raise KeyboardInterrupt(point)
            return real["write"](path, obj)
        def remove(path, *a, **k):
            if path == (P["publish"] if point == points[2] else P["genesis"]):
                raise KeyboardInterrupt(point)
            return real["remove"](path, *a, **k)
        if point == points[0]:
            shutil.rmtree = rmtree
        elif point == points[1]:
            lg.rs._write = write
        else:
            os.remove = remove
        try:
            lg.record_main(h["cp"], h["od"], h["sd"]); hit = False
        except KeyboardInterrupt:
            hit = True
        finally:
            shutil.rmtree = real["rmtree"]; lg.rs._write = real["write"]; os.remove = real["remove"]
        return hit
    rows = {}
    for keep in (False, True):
        for point in points:
            if keep and point == points[3]:
                continue                                                        # a kept scratch has no last removal after the journal
            name = ("kept_chain, " if keep else "scratch_removed, ") + point; h = stage("interrupted_" + ("keep_" if keep else "") + str(points.index(point)), c0, keep=keep); hit = interrupted(h, point); s1 = state(h)
            r2 = lg.record_main(h["cp"], h["od"], h["sd"]); s2 = state(h); t_out = published_tree(h["od"]); t_scr = tree(h["sd"]) if os.path.isdir(h["sd"]) else {}; ok_files = placed(h)
            r3 = lg.record_main(h["cp"], h["od"], h["sd"]); s3_ = state(h); same = bool(published_tree(h["od"]) == t_out and (tree(h["sd"]) if os.path.isdir(h["sd"]) else {}) == t_scr)
            rows[name] = dict(interrupted=hit, after_interruption=s1, next_call=r2.get("status"), next_call_error=str(r2.get("error", ""))[:200], after_next_call=s2, published_files_have_the_journal_hashes=ok_files,
                              further_call=r3.get("status"), further_call_returns_the_same_result=bool(r3 == r2), further_call_changed_nothing=same)
            rows[name]["ok"] = bool(hit and s1["archive"] and r2.get("status") == "ok" and ok_files and not s2["journal"] and s2["retention_completed"] and not s2["staged"] and s2["scratch"] == keep and s2["chain_file"] == keep
                                    and r3.get("status") == "ok" and r3 == r2 and same and s3_ == s2
                                    and (s1["journal"] if point != points[3] else (not s1["journal"] and s1["retention_completed"])) and s1["retention_completed"] == (point in points[2:]))
    out["interruptions"] = dict(rows, ok=bool(all(v["ok"] for v in rows.values()) and len(rows) == 7))
    # ---- a published record under another call, and an archive without a completed retention log
    rows = {}
    for keep in (False, True):
        h = stage("published_" + ("kept" if keep else "removed"), c0, keep=keep); r1 = lg.record_main(h["cp"], h["od"], h["sd"]); t_out = published_tree(h["od"])
        r2 = lg.record_main(variant(h, "release", dict(h["case"], release="witness-publication-other")), h["od"], h["sd"]); res = json.load(open(os.path.join(h["od"], "results", h["cid"] + ".json")))
        rows["another_release, " + ("kept_chain" if keep else "scratch_removed")] = dict(first=r1.get("status"), second=r2.get("status"), reason=str(r2.get("error", ""))[:200], published_unchanged=bool(published_tree(h["od"]) == t_out), result_kept=res.get("status"),
                                                                                    ok=bool(r1.get("status") == "ok" and r2.get("status") == "refused" and "refusing to overwrite the archive" in str(r2.get("error")) and published_tree(h["od"]) == t_out and res.get("status") == "ok"))
    h = stage("published_without_log", c0); r1 = lg.record_main(h["cp"], h["od"], h["sd"]); os.remove(os.path.join(h["od"], "records", h["cid"] + "_retention.json")); t_out = published_tree(h["od"]); r2 = lg.record_main(h["cp"], h["od"], h["sd"])
    rows["archive_without_retention_log"] = dict(first=r1.get("status"), second=r2.get("status"), reason=str(r2.get("error", ""))[:200], published_unchanged=bool(published_tree(h["od"]) == t_out),
                                                 ok=bool(r1.get("status") == "ok" and r2.get("status") == "refused" and "without a completed retention log" in str(r2.get("error")) and published_tree(h["od"]) == t_out))
    out["published_record"] = dict(rows, ok=bool(all(v["ok"] for v in rows.values())))
    # ---- completeness of the transaction: the journal and its result against the files that the case requires
    ALL = ("archive", "sidecar", "continuation", "normalization", "diagnostic_export", "target_traces", "result")
    words = dict(archive="archive", sidecar="sidecar", continuation="continuation record", normalization="pinned means", diagnostic_export="all-parcel demodulation", target_traces="target traces", result="result").get
    cF = new_case("PB", MV, "native", S_SCHED, "witness-publication", options=dict(target_raw=True))        # the set of a benchmark record: own reference, all-parcel demodulation, target traces
    cN = new_case("PB", MV, "native", S_SCHED, "witness-publication", options=dict(demod_export=False))     # own reference, neither export nor target traces
    mp = os.path.join(root, "arm_reference", "norm", c0["id"] + ".json"); os.makedirs(os.path.dirname(mp))  # stand-in pinned means of c0, so that an arm case is prepared: an arm has no pinned means of its own
    lg.write_canon(mp, dict(id=c0["id"], case=c0, npz_sha256=hb(b"stand-in archive"), mu=[1.0] * 82, mu_hex=[(1.0).hex()] * 82, status=[0] * 82, shadow=None, stand_in="publication witness: no trajectory"))
    cA = new_case("PB", MV, "pol050", S_SCHED, "witness-publication", ref=dict(id=c0["id"], means=os.path.relpath(mp, rc.ROOT), means_sha256=rc.sha(mp), archive="stand-in", npz_sha256=hb(b"stand-in archive"), case_sha256=lg.sha_obj(c0), branch="plus",
                                                                             realization=c0["ic"], self=False, rule=lg.REF_RULE))
    def edit_journal(h, fn):
        J = json.load(open(h["P"]["publish"])); fn(J); open(h["P"]["publish"], "wb").write(lg.canon(J))
    def edit_log(h, fn):
        """The transaction in the retention log of a completed publication, changed by fn."""
        rp_ = os.path.join(h["od"], "records", h["cid"] + "_retention.json"); log = json.load(open(rp_)); fn(log["transaction"]); json.dump(log, open(rp_, "w"), indent=1)
    omit = lambda rel: (lambda J: J.update(files=[e for e in J["files"] if e["rel"] != rel])); twice = lambda rel: (lambda J: J["files"].insert([e["rel"] for e in J["files"]].index(rel), dict(next(e for e in J["files"] if e["rel"] == rel))))
    def listed(h, rel, content):
        """A further file in the staged folder of h with its entry in the journal."""
        xp = os.path.join(h["P"]["final"], rel); os.makedirs(os.path.dirname(xp), exist_ok=True); open(xp, "wb").write(content); edit_journal(h, lambda J: J["files"].insert(0, dict(rel=rel, sha256=hb(content), bytes=len(content))))
    def edit_result(h, fn, folder=None, edit=edit_journal):
        """The result file of h changed by fn, in the staged folder or in the given one, with its entry of the transaction following it, so that
        only the content of the result is at fault. fn changes the result in place, or returns the bytes that replace the file."""
        rel = h["roles"]["result"]; rp_ = os.path.join(folder or h["P"]["final"], rel); res = json.load(open(rp_)); b = fn(res); b = json.dumps(res).encode() if b is None else b; open(rp_, "wb").write(b)
        edit(h, lambda J: [e.update(sha256=hb(b), bytes=len(b)) for e in J["files"] if e["rel"] == rel])
    def refusal(h, expect, also=""):
        """One record command on h that must be refused, for the reason expect (and also), with nothing moved and nothing removed. Compared
        before and after the call: every file of the record folder, to which only one refusal report may be added, and every file of
        the output folder outside the progress logs, where only the refused status of this call may appear, and only when no
        accepted result is there."""
        rr = os.path.join("results", h["cid"] + ".json"); s0 = tree(h["sd"]) if os.path.isdir(h["sd"]) else {}; o0 = published_tree(h["od"]) if os.path.isdir(h["od"]) else {}; n_rep = 1 if os.path.isdir(h["P"]["dir"]) else 0
        held = bool(rr in o0 and json.load(open(os.path.join(h["od"], rr))).get("status") == "ok"); r = lg.record_main(h["cp"], h["od"], h["sd"]); s1 = tree(h["sd"]) if os.path.isdir(h["sd"]) else {}; o1 = published_tree(h["od"]); added = sorted(k for k in s1 if k not in s0)
        row = dict(status=r.get("status"), reason=str(r.get("error", ""))[:300], reason_as_expected=bool(expect in str(r.get("error", "")) and also in str(r.get("error", ""))), files_of_the_record_folder=len(s0), record_folder_unchanged=bool(all(s1.get(k) == v for k, v in s0.items())),
                   added_to_the_record_folder=[os.path.basename(k) for k in added], files_of_the_output_folder=len(o0), output_folder_unchanged=bool({k: v for k, v in o1.items() if k != rr} == {k: v for k, v in o0.items() if k != rr}),
                   result_in_the_output_folder=(json.load(open(os.path.join(h["od"], rr))).get("status") if rr in o1 else None), accepted_result_unchanged=(bool(o1.get(rr) == o0.get(rr)) if held else None))
        row["ok"] = bool(r.get("status") == "refused" and row["reason_as_expected"] and row["record_folder_unchanged"] and len(added) == n_rep and all(os.path.basename(k).startswith("refusal_") for k in added) and row["output_folder_unchanged"]
                         and (row["accepted_result_unchanged"] if held else row["result_in_the_output_folder"] == "refused"))
        return row
    rows = {}; h = stage("set_of_the_benchmark_case", cF); r = lg.record_main(h["cp"], h["od"], h["sd"]); st = state(h)
    rows["the required set is published"] = dict(roles=h["roles"], status=r.get("status"), published_files_have_the_journal_hashes=placed(h), ok=bool(r.get("status") == "ok" and placed(h) and tuple(h["roles"]) == ALL and not st["journal"] and st["retention_completed"]))
    for keep in (False, True):
        tag = "kept_chain" if keep else "scratch_removed"
        for role in ALL:
            h = stage(f"omitted_{role}_{tag}", cF, keep=keep); edit_journal(h, omit(h["roles"][role])); rows[f"entry omitted: {words(role)}, {tag}"] = refusal(h, f"{h['roles'][role]}, which the case requires")
            h = stage(f"repeated_{role}_{tag}", cF, keep=keep); edit_journal(h, twice(h["roles"][role])); rows[f"entry repeated: {words(role)}, {tag}"] = refusal(h, f"lists {h['roles'][role]} 2 times")
    h = stage("unrelated_file", cF); listed(h, os.path.join("records", h["cid"] + "_other.npz"), b"a file that is no output of the case"); rows["unrelated file listed"] = refusal(h, "which is not an output of this case")
    h = stage("path_outside", cF); gb_ = open(h["P"]["genesis"], "rb").read(); edit_journal(h, lambda J: J["files"].insert(0, dict(rel=os.path.join("..", "record.json"), sha256=hb(gb_), bytes=len(gb_))))
    rows["path outside the staged folder listed (the genesis file of the record)"] = refusal(h, "which is not an output of this case")
    h = stage("another_result_named", cF); edit_journal(h, lambda J: J.update(result=os.path.join("results", "another.json"))); rows["another file named as the result"] = refusal(h, "as its result")
    h = stage("result_not_last", cF); edit_journal(h, lambda J: J.update(files=[e for e in J["files"] if e["rel"] == J["result"]] + [e for e in J["files"] if e["rel"] != J["result"]])); rows["result listed before the other files"] = refusal(h, f"does not list its result {h['roles']['result']} last")
    out["completeness"] = dict(rows, ok=bool(all(v["ok"] for v in rows.values()) and len(rows) == 1 + 4 * len(ALL) + 4))
    # ---- the set follows the case: a baseline without exports and an arm publish their own sets, and a file that the case does not declare is refused
    rows = {}
    for name, c_, role, rel_ in (("baseline without exports", cN, "diagnostic_export", "demod/{}.npz"), ("arm", cA, "normalization", "norm/{}.json")):
        h = stage("own_set_" + name.split()[0], c_); r = lg.record_main(h["cp"], h["od"], h["sd"]); st = state(h)
        rows[f"{name}: its own set is published"] = dict(roles=h["roles"], status=r.get("status"), published_files_have_the_journal_hashes=placed(h),
                                                       ok=bool(r.get("status") == "ok" and placed(h) and role not in h["roles"] and set(h["roles"]) < set(ALL) and not st["journal"] and st["retention_completed"]))
        h = stage("undeclared_" + name.split()[0], c_); listed(h, rel_.format(h["cid"]), b"a file that the case does not declare"); rows[f"{name}: {words(role)} listed"] = refusal(h, "which is not an output of this case")
    h = stage("undeclared_in_result", c0); edit_result(h, lambda r_: r_.update(target_traces=dict(file=f"target/{h['cid']}.npz", sha256="0" * 64, bytes=1))); rows["result names target traces that the case does not declare"] = refusal(h, "names an artifact that the case does not require: target traces")
    out["set_follows_the_case"] = dict(rows, ok=bool(all(v["ok"] for v in rows.values())))
    # ---- the result against the transaction: each row changes one thing in the staged result, and the journal lists the changed file
    rows = {}
    def bad_result(name, fn, expect):
        h = stage("result_" + str(len(rows)), cF); edit_result(h, fn); rows[name] = refusal(h, expect)
    bad_result("result of another record", lambda r_: r_.update(id=r_["id"] + "_other"), "is not an accepted result")
    bad_result("result that is not accepted", lambda r_: r_.update(status="witness_failed"), "is not an accepted result")
    bad_result("result that is not readable", lambda r_: b"not a result", "is unreadable")
    bad_result("result names another archive", lambda r_: r_.update(npz_sha256="0" * 64), "the archive that the result names")
    bad_result("result states another archive size", lambda r_: r_.update(archive_bytes=r_["archive_bytes"] + 1), "the archive size of the result")
    bad_result("result names another continuation record", lambda r_: r_["continuation"].update(sha256="0" * 64), "the continuation record that the result names")
    bad_result("result names a continuation record elsewhere", lambda r_: r_["continuation"].update(file="continuation/another.json"), "the continuation record that the result names")
    bad_result("result without the pinned means", lambda r_: r_.update(normalization=None), "the pinned means that the result names")
    bad_result("result names other pinned means", lambda r_: r_["normalization"].update(sha256="0" * 64), "the pinned means that the result names")
    bad_result("result names another demodulation", lambda r_: r_["diagnostic_export"].update(sha256="0" * 64), "the all-parcel demodulation that the result names")
    bad_result("result states another demodulation size", lambda r_: r_["diagnostic_export"].update(bytes=r_["diagnostic_export"]["bytes"] + 1), "the all-parcel demodulation that the result names")
    bad_result("result names the demodulation of another archive", lambda r_: r_["diagnostic_export"].update(record_npz_sha256="0" * 64), "belongs to another archive")
    bad_result("result without the target traces", lambda r_: r_.update(target_traces=None), "the target traces that the result names")
    bad_result("result names other target traces", lambda r_: r_["target_traces"].update(sha256="0" * 64), "the target traces that the result names")
    out["result_binding"] = dict(rows, ok=bool(all(v["ok"] for v in rows.values())))
    # ---- a publication interrupted between two moves: it completes at the next call, and an incomplete or unbound transaction is refused in that state as well
    def stopped(h, k=None):
        """The record command on h, interrupted after k files are moved, or (k None) after every move, where the retention log is first written."""
        real = dict(rename=os.rename, write=lg.rs._write); n = dict(k=0)
        def rename(a, b):
            if n["k"] >= k:
                raise KeyboardInterrupt(f"interruption after {k} moves")
            n["k"] += 1; return real["rename"](a, b)
        def write(path, obj):
            raise KeyboardInterrupt("interruption after the last move")
        if k is None:
            lg.rs._write = write
        else:
            os.rename = rename
        try:
            lg.record_main(h["cp"], h["od"], h["sd"]); hit = False
        except KeyboardInterrupt:
            hit = True
        finally:
            os.rename = real["rename"]; lg.rs._write = real["write"]
        return hit
    rows = {}; n_all = len(ALL); art_out = lambda h: sorted(k for k in published_tree(h["od"]) if k in h["files"])
    for keep in (False, True):
        tag = "kept_chain" if keep else "scratch_removed"
        for k in (1, 3, n_all - 1, None):
            h = stage(f"stopped_{k}_{tag}", cF, keep=keep); hit = stopped(h, k); at = art_out(h); s1 = state(h); r2 = lg.record_main(h["cp"], h["od"], h["sd"]); s2 = state(h); t_out = published_tree(h["od"]); t_scr = tree(h["sd"]) if os.path.isdir(h["sd"]) else {}
            ok_files = placed(h); r3 = lg.record_main(h["cp"], h["od"], h["sd"]); same = bool(published_tree(h["od"]) == t_out and (tree(h["sd"]) if os.path.isdir(h["sd"]) else {}) == t_scr)
            rows[f"interrupted after {'every move' if k is None else str(k) + ' of ' + str(n_all) + ' moves'}, {tag}"] = dict(interrupted=hit, files_in_the_output_folder_at_the_interruption=len(at), result_published_at_the_interruption=bool(h["roles"]["result"] in at), after_interruption=s1,
                next_call=r2.get("status"), next_call_error=str(r2.get("error", ""))[:200], after_next_call=s2, published_files_have_the_journal_hashes=ok_files, further_call_returns_the_same_result=bool(r3 == r2), further_call_changed_nothing=same,
                ok=bool(hit and len(at) == (n_all if k is None else k) and s1["journal"] and not s1["retention_log"] and r2.get("status") == "ok" and ok_files and not s2["journal"] and s2["retention_completed"] and not s2["staged"] and s2["scratch"] == keep and r3 == r2 and same))
    h = stage("partial_omitted_staged", cF); stopped(h, 3); edit_journal(h, omit(h["roles"]["archive"])); rows["after 3 moves: entry of a staged file omitted (archive)"] = refusal(h, "does not list the archive")
    h = stage("partial_omitted_published", cF); stopped(h, 3); edit_journal(h, omit(h["roles"]["continuation"])); rows["after 3 moves: entry of a published file omitted (continuation record)"] = refusal(h, "does not list the continuation record")
    h = stage("partial_repeated_published", cF); stopped(h, 3); edit_journal(h, twice(h["roles"]["normalization"])); rows["after 3 moves: entry of a published file repeated (pinned means)"] = refusal(h, f"lists {h['roles']['normalization']} 2 times")
    h = stage("partial_result", cF); stopped(h, 3); edit_result(h, lambda r_: r_["continuation"].update(sha256="0" * 64)); rows["after 3 moves: staged result names another continuation record than the published one"] = refusal(h, "the continuation record that the result names")
    h = stage("moved_omitted", cF); stopped(h); edit_journal(h, omit(h["roles"]["archive"])); rows["after every move: entry of the archive omitted"] = refusal(h, "does not list the archive")
    h = stage("moved_result", cF); stopped(h); edit_result(h, lambda r_: r_.update(npz_sha256="0" * 64), folder=h["od"]); rows["after every move: published result names another archive"] = refusal(h, "the archive that the result names")
    out["partial_publication"] = dict(rows, ok=bool(all(v["ok"] for v in rows.values()) and len(rows) == 14))
    # ---- a completed publication whose transaction is incomplete or whose result is not bound to it: refused, nothing replaced or removed
    rows = {}
    for keep in (False, True):
        tag = "kept_chain" if keep else "scratch_removed"
        for name, mutate, expect in (("archive entry omitted", lambda h: edit_log(h, omit(h["roles"]["archive"])), "does not list the archive"), ("result entry repeated", lambda h: edit_log(h, twice(h["roles"]["result"])), "2 times"),
                                     ("result names another archive", lambda h: edit_result(h, lambda r_: r_.update(npz_sha256="0" * 64), folder=h["od"], edit=edit_log), "the archive that the result names")):
            h = stage(f"completed_{len(rows)}", cF, keep=keep); r1 = lg.record_main(h["cp"], h["od"], h["sd"]); mutate(h); row = refusal(h, expect, also="refusing to overwrite the archive"); row["first_call"] = r1.get("status"); row["ok"] = bool(row["ok"] and r1.get("status") == "ok")
            rows[f"completed publication, {name}, {tag}"] = row
    out["completed_publication"] = dict(rows, ok=bool(all(v["ok"] for v in rows.values())))
    out["pass_"] = bool(all(out[k]["ok"] for k in ("identity", "staged_evidence", "interruptions", "published_record", "completeness", "set_follows_the_case", "result_binding", "partial_publication", "completed_publication")))
    lg.configure(); shutil.rmtree(root); return out


# ------------------------------------------------------------------ driver --------------------------------------------------------------
GROUPS = (("index",), ("observer", "store"), ("geometry", "publication"), ("loop", "demodulation"), ("continuation", "interruptions", "arm"), ("refusals",), ("repair",), ("accepted",), ("options",), ("process",))


def checks_main(which=None):
    """All witnesses, each group in its own process (peak memory is a per-process maximum), merged into checks.json; or the named ones in this process."""
    if which is None:
        return all_groups()
    which = list(which); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks={}, cost={}); keep_loop = {}; keep_cont = {}; os.makedirs(WIT, exist_ok=True)
    def run(name, fn, *a, **k):
        if name not in which:
            return
        t0 = time.time(); r0 = rss_gb(); res = fn(*a, **k); out["checks"][name] = res; out["cost"][name] = dict(wall_s=time.time() - t0, process_peak_rss_gb=rss_gb(), process_peak_rss_before_gb=r0)
        print(f"{name:14s} pass {res.get('pass_')}  {time.time() - t0:6.1f} s  peak rss {rss_gb():.2f} GB", flush=True)
    run("index", w_index); run("observer", w_observer); run("store", w_store); run("geometry", w_geometry); run("publication", w_publication)
    if "loop" in which or "demodulation" in which:
        t0 = time.time(); res = w_loop(keep_loop); print(f"{'loop':14s} pass {res.get('pass_')}  {time.time() - t0:6.1f} s  peak rss {rss_gb():.2f} GB", flush=True)
        if "loop" in which:
            out["checks"]["loop"] = res; out["cost"]["loop"] = dict(wall_s=time.time() - t0, process_peak_rss_gb=rss_gb())
    run("demodulation", w_demodulation, keep_loop); keep_loop.clear()
    if any(k in which for k in ("continuation", "interruptions", "arm")):
        t0 = time.time(); res = w_continuation(keep_cont); print(f"{'continuation':14s} pass {res.get('pass_')}  {time.time() - t0:6.1f} s  peak rss {rss_gb():.2f} GB", flush=True)
        if "continuation" in which:
            out["checks"]["continuation"] = res; out["cost"]["continuation"] = dict(wall_s=time.time() - t0, process_peak_rss_gb=rss_gb())
    run("interruptions", w_interruptions, keep_cont); run("arm", w_arm, keep_cont); run("refusals", w_refusals); run("repair", w_repair); run("accepted", w_accepted); run("options", w_options); run("process", w_process)
    out["pins"] = lg.pins(); out["frozen"] = lg.frozen_hashes(); out["frozen_ok"] = bool(out["frozen"] == lg.FROZEN)
    import r1_tdcslow_run as lr                                                 # the six bound sources of the launcher, which its launch gate compares with this evidence
    out["sources"] = lr.source_hashes(); out["spec"] = {f: rc.sha(os.path.join(rc.ROOT, f)) for f in lg.SPEC_NOTES + ["notes/2026-11-28_kaiti_tdcs_state/long_design_review.md"]}
    out["witness_schedule"] = dict(W=W_SCHED, S=S_SCHED, A=A_SCHED, B=B_SCHED, checkpoint_s=CKPT, tonic_mv=MV); out["process_peak_rss_gb"] = rss_gb(); out["wall_s"] = sum(v["wall_s"] for v in out["cost"].values())
    out["group"] = which; out["pass_all"] = bool(out["frozen_ok"] and set(out["checks"]) == set(which) and all(v.get("pass_") for v in out["checks"].values()) and out["process_peak_rss_gb"] < 2.0)
    json.dump(out, open(os.path.join(WIT, "group_" + which[0] + ".json"), "w"), indent=1, default=lg._jd)
    print("group", which, "pass", out["pass_all"], "peak rss", round(out["process_peak_rss_gb"], 2), "GB"); return out


def all_groups():
    os.makedirs(WIT, exist_ok=True); env = dict(os.environ, **dd.THREAD_ENV); t0 = time.time(); groups = []
    for g in GROUPS:
        gp = os.path.join(WIT, "group_" + g[0] + ".json")
        if os.path.exists(gp):
            os.remove(gp)
        code = subprocess.run([sys.executable, os.path.abspath(__file__), "check"] + list(g), cwd=HERE, env=env).returncode
        groups.append(dict(json.load(open(gp)), exit_code=code) if os.path.exists(gp) else dict(group=list(g), pass_all=False, checks={}, cost={}, exit_code=code))
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks={}, cost={}, groups=[dict(names=g["group"], pass_all=g["pass_all"], exit_code=g["exit_code"], process_peak_rss_gb=g.get("process_peak_rss_gb"), wall_s=g.get("wall_s")) for g in groups])
    for g in groups:
        out["checks"].update(g["checks"])
        for k, v in g["cost"].items():
            out["cost"][k] = dict(v, group_process_peak_rss_gb=g.get("process_peak_rss_gb"))
    one = lambda key: (groups[0].get(key) if all(g.get(key) == groups[0].get(key) for g in groups) else None)
    out.update(pins=one("pins"), frozen=one("frozen"), frozen_ok=bool(one("frozen") == lg.FROZEN), sources=one("sources"), spec=one("spec"), witness_schedule=one("witness_schedule"), wall_s=time.time() - t0,
               largest_process_peak_rss_gb=max((g.get("process_peak_rss_gb") or 9e9) for g in groups),
               command="cd manuscript/code/ping && ../.venv/bin/python r1_tdcslow_check.py check", group_command="../.venv/bin/python r1_tdcslow_check.py check <names of one group>")
    out["complete"] = bool(set(out["checks"]) == set(NAMES)); out["pass_all"] = bool(out["complete"] and out["frozen_ok"] and out["sources"] is not None and out["pins"] is not None and all(g["pass_all"] and g["exit_code"] == 0 for g in groups))
    json.dump(out, open(os.path.join(OUT, "checks.json"), "w"), indent=1, default=lg._jd)
    print("pass_all", out["pass_all"], "complete", out["complete"], "largest process peak rss", round(out["largest_process_peak_rss_gb"], 2), "GB", "wall", round(out["wall_s"]), "s"); return out


def fixture_main():
    """Gated: compressed full-worker records through the reviewed coordinator. Refuses unless the allocation file exists and no other
    simulation worker runs; the launcher r1_tdcslow_run.py holds the fixture itself."""
    if not os.path.exists(os.path.join(OUT, "FIXTURES_ALLOWED")):
        raise SystemExit("blocked on fixture allocation: notes/2026-12-01_klaus_low_tonic/FIXTURES_ALLOWED is absent")
    import r1_tdcslow_run as lr
    return lr.fixture_main()


def main(argv):
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "check":
        return 0 if checks_main(argv[2:] or None)["pass_all"] else 1
    if cmd == "fixture":
        return 0 if fixture_main()["pass_all"] else 1
    raise SystemExit(__doc__)
