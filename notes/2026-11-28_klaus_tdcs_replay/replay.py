"""Approximate fixed-input replay of the target parcel from the saved 20-Hz exports (Klaus, 28 November 2026). No network trajectory is run.

The target (parcel 25) is integrated alone, with the accepted node equations and time scale, under an incoming input C(t) that is rebuilt
from a saved export: its record mean, its low-passed part sC and its complex gamma envelope c around 40.8 Hz,
    C(t) = <C> + sC(t) + Re[c(t) exp(2 pi i 40.8 t)],
interpolated from 20 samples per second to the half-step grid of the integrator. This keeps the band below 3 Hz and the band 37.8-43.8 Hz
of the input (transition bands to 8 Hz on either side) and drops everything else, so the replay is approximate by construction. It is not
the exact four-stage replay of notes/2026-11-28_kaiti_tdcs_state/REPLAY_PROTOCOL.md and does not replace it. Its accuracy is measured by
self-replay: the target under the input of its own record, started from the zero state, against the saved envelope of that record.

A constant voltage offset u (mV) is applied inside the pyramidal sigmoid with the kernel's own field function r1_tdcs._rhs1_field (imported,
unchanged). One further case applies the same offset as a tonic-input shift g u, g = a/A = 30.769 /s per mV, from the translated initial
state: the two rate series must agree to rounding (the constant-plateau identity of Kaiti's plateau_reuse_review.md, here for one driven
parcel over the whole record).

Cases, for each initial condition (1402, 1401):
  self      the native input at u = 0, and the input of each extension record at its own offset (-1.00, +2.00 mV): fidelity
  frozen    the native input at every offset of the two blocks: the response of the target with the rest of the network held fixed
  crossed   the input of each extension record at u = 0: the effect of the changed input alone
  deep      the input of the +2.00 mV record with the target at a constant offset of +1.00, +1.50 or +2.50 mV
  restart   the native input at u = 0 from a second, unrelated initial state: dependence of the driven response on its own start
  conjugate the native input at +1.00 mV in the tonic-input form, from the translated zero state: identity with the field form

Every replay starts from the zero state and holds its offset throughout. A comparison between two offsets is therefore a comparison of two
such replays under one prescribed input history; no switch from a settled state is simulated, and the self-replay error is no bound for the
error under another offset or input (Kaiti's review, notes/2026-11-28_kaiti_tdcs_state/replay_and_next_stage_review.md). The frequency
reported is the production carrier statistic, the amplitude-weighted mean phase increment of the demodulated envelope.

The replayed rate is demodulated with the production function r1_q2natc.demod_stream and the FIR taps stored in the export, on the lattice
of the saved envelopes, so that every statistic has the definition of the archives (mechanism.py).

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcs_replay/replay.py
writes replay.json and replay_tables.md next to this file. Inputs are checked against the SHA-256 recorded in mechanism_ext.json.
"""
import json, os, sys, time
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "manuscript/code/ping")); sys.path.insert(0, os.path.join(ROOT, "notes/2026-11-28_klaus_tdcsdose_mechanism"))
import sampler_nb as sn, r1_core as rc, r1_q2natc as qn, r1_tdcs as td, mechanism as M

T = M.T; WINS = M.WINS; ISO = M.ISO; ICS = M.ICS; F0 = M.F0; DT = 2.5e-4; UPF = 200; NEW = (-1.0, 2.0); US = (-1.0, -0.5, -0.25, -0.1, 0.0, 0.25, 0.5, 1.0, 2.0)     # reset in main() from mechanism_ext.json
EXT = "notes/2026-11-28_klaus_tdcsext_mechanism/mechanism_ext.json"; SCREEN = "notes/2026-11-28_kaiti_tdcs_state/input_screen.json"
NATDEM = "notes/2026-10-22_klaus_natc/demod/s3b_q2nnative_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz"
N0 = 149      # first replay step: N0 integration steps after the first export time, which puts the demodulated samples on the saved lattice (26 samples later)
LAG = 26


def upsample(y, f):
    """Band-limited interpolation by the integer factor f (FFT zero padding) after removing the line through the end points; the last
    output sample is the last input sample."""
    y = np.asarray(y, complex); n = y.size; ramp = y[0] + (y[-1] - y[0]) * np.arange(n) / (n - 1); Z = np.fft.fft(y - ramp); m = n * f; P = np.zeros(m, complex); h = n // 2
    P[:h] = Z[:h]; P[-(n - h):] = Z[h:]; out = np.fft.ifft(P) * f; k = (n - 1) * f + 1
    return out[:k] + (y[0] + (y[-1] - y[0]) * np.arange(k) / (f * (n - 1)))


def rebuild_input(D):
    """C on the half-step grid, from the first to the last export time."""
    t = D["t"]; f = 2 * UPF; cu = upsample(D["c"][T], f); su = upsample(D["sC"][T], f).real; th = t[0] + (t[1] - t[0]) / f * np.arange(cu.size)
    return float(D["mean_C"][T]) + su + (cu * np.exp(2j * np.pi * ((F0 * th) % 1.0))).real, th


_field = td._rhs1_field; _sig = sn._sig; _V0 = sn._V0P2; G_MV = float(sn._a1[2] / (sn._A1[2] * sn._C1[2]))     # tonic input per mV of offset, a/A


@njit(cache=True)
def integrate(x, p_half, uf, k, dt):
    """RK4 of dx/dt = k F(x, p(t); uf) for one NMM1 parcel with the kernel's field function; p_half holds the input on the half-step grid.
    Returns the pyramidal rate S(v + uf) after every step."""
    n = (p_half.size - 1) // 2; k1 = np.empty(10); k2 = np.empty(10); k3 = np.empty(10); k4 = np.empty(10); y = np.empty(10); out = np.empty(n)
    for s in range(n):
        _field(x, p_half[2 * s], uf, k1)
        for i in range(10):
            y[i] = x[i] + 0.5 * dt * k * k1[i]
        _field(y, p_half[2 * s + 1], uf, k2)
        for i in range(10):
            y[i] = x[i] + 0.5 * dt * k * k2[i]
        _field(y, p_half[2 * s + 1], uf, k3)
        for i in range(10):
            y[i] = x[i] + dt * k * k3[i]
        _field(y, p_half[2 * s + 2], uf, k4)
        for i in range(10):
            x[i] += dt * k * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6.0
        out[s] = _sig(x[0] + x[2] + x[4] + uf, _V0)
    return out


def replay(C_half, th, p, u, hA, hB, x0=None):
    """One replay at tonic input p (/s) and offset u (mV). Returns the demodulated envelope and slow rate on the saved lattice (first sample LAG export
    samples after the first export time), the demodulated input, the raw rate with its times, and the final state."""
    x = np.zeros(10) if x0 is None else np.array(x0, float); ph = p + C_half[2 * N0:]; r = integrate(x, ph, float(u), rc.K, DT); n = r.size; tau0 = th[2 * N0]; t_of = lambda k: tau0 + (np.asarray(k) + 1) * DT
    Cs = ph[2::2] - p; d = qn.demod_stream(lambda i0, i1: r[None, i0:i1], lambda i0, i1: Cs[None, i0:i1], n, t_of, hA, hB, 1)
    return dict(a=d["a"][0], s=d["s"][0], c=d["c"][0], sC=d["sC"][0], t=d["t"], r=r, tr=t_of(np.arange(n)), final=x)


def stats(o, ref=None):
    """Per guarded window: the target quantities of mechanism.py that need only the rate, and the agreement with a reference envelope (a, s, t)."""
    out = []; dt = float(o["t"][1] - o["t"][0])
    if ref is not None:                                                    # the reference on the samples of the replay (the replay ends 1.26 s before the saved record)
        k0 = int(round((o["t"][0] - ref["t"][0]) / dt)); n = o["t"].size; ra = ref["a"][k0:k0 + n]; rs = ref["s"][k0:k0 + n]; assert ra.size == n and np.max(np.abs(ref["t"][k0:k0 + n] - o["t"])) < 1e-6
    for lo, hi in WINS:
        mk = (o["t"] >= lo) & (o["t"] < hi); a = o["a"][mk]; s = o["s"][mk]; E = np.abs(a) ** 2; amp = np.abs(a); mr = (o["tr"] >= lo) & (o["tr"] < hi); r = o["r"][mr]; pE = M.bandpow(E, dt, *ISO)
        w = dict(mean_rate=float(r.mean()), rate_rms=float(r.std()), rate_min=float(r.min()), rate_max=float(r.max()), carrier_power=float(0.5 * E.mean()), f_target=float(M.fweighted(a, dt)), env_mean=float(amp.mean()),
                 env_cv=float(amp.std() / amp.mean()), slips=int(np.sum(np.abs(np.angle(a[1:] * np.conj(a[:-1]))) > np.pi / 2)), rate_iso_power=M.bandpow(s, dt, *ISO), E_iso_power=pE,
                 drive_iso_power=M.bandpow(270.0 * s + o["sC"][mk], dt, *ISO), n=int(mk.sum()))
        if ref is not None:
            a0 = ra[mk]; s0 = rs[mk]
            w["vs_saved"] = dict(envelope_overlap=float(np.abs(np.vdot(a0, a)) / np.sqrt(np.vdot(a0, a0).real * np.vdot(a, a).real)), envelope_rel_rms_error=float(np.linalg.norm(a - a0) / np.linalg.norm(a0)),
                                 r_squared_envelope=M.corr(np.abs(a0) ** 2, E), r_slow_rate=M.corr(s0, s), slow_rate_rel_rms_error=float(np.linalg.norm((s - s.mean()) - (s0 - s0.mean())) / np.linalg.norm(s0 - s0.mean())),
                                 saved_env_mean=float(np.abs(a0).mean()), saved_rate_iso_power=M.bandpow(s0, dt, *ISO), saved_f=float(M.fweighted(a0, dt)),
                                 rate_iso_power_ratio=float(M.bandpow(s, dt, *ISO) / M.bandpow(s0, dt, *ISO)))
        out.append(w)
    return out


def main():
    global NEW, US
    t_start = time.time(); pins = {}; ep = os.path.join(ROOT, EXT); pins[EXT] = M.sha(ep); X = json.load(open(ep)); S = json.load(open(os.path.join(ROOT, SCREEN))); pins[SCREEN] = M.sha(os.path.join(ROOT, SCREEN))
    NEW = tuple(X["new_offsets"]); US = tuple(X["offsets"])
    p_t = S["baselines"]["plus"]["tonic_input_per_s"]; g = G_MV; assert abs(g - X["isolated"]["input_shift_per_mv"]) < 1e-9; conj = []; rows = {(r["u_mv"], r["ic"], r["window"]): r for r in X["rows"]}; cases = []; hA = hB = None
    for ic in ICS:
        D = {}
        for u in (0.0,) + NEW:
            rel = NATDEM.format(ic=ic) if u == 0 else X["exports"][f"{u:+.2f}|{ic}"]; p = os.path.join(ROOT, rel); assert M.sha(p) == X["pins"][rel], rel; pins[rel] = X["pins"][rel]; D[u] = np.load(p)
            if hA is None:
                hA, hB = D[u]["hA"], D[u]["hB"]
            assert np.array_equal(D[u]["hA"], hA) and np.array_equal(D[u]["hB"], hB) and np.array_equal(D[u]["t"], D[0.0]["t"])
        ref = {u: dict(a=D[u]["a"][T], s=D[u]["s"][T], t=D[u]["t"]) for u in D}; inp = {u: rebuild_input(D[u]) for u in D}
        def run(kind, u_in, u, x0=None, ref_u=None):
            C, th = inp[u_in]; o = replay(C, th, p_t, u, hA, hB, x0); assert abs(o["t"][0] - D[0.0]["t"][LAG]) < 1e-6
            c0 = D[u_in]["c"][T][LAG:LAG + o["c"].size]; rec = float(np.linalg.norm(o["c"] - c0) / np.linalg.norm(c0))
            cases.append(dict(kind=kind, ic=ic, input_from_offset_mv=u_in, u_mv=u, windows=stats(o, None if ref_u is None else ref[ref_u]), input_envelope_rel_error=rec, mean_incoming=float(D[u_in]["mean_C"][T]),
                              tonic_input_per_s=p_t)); return o
        o0 = run("self", 0.0, 0.0, ref_u=0.0)
        for u in NEW:
            run("self", u, u, ref_u=u); run("crossed", u, 0.0)
        for u in (1.0, 1.5, 2.5):                                           # constant offsets under the input of the +2.00 mV record
            run("deep", 2.0, u)
        fro = {}
        for u in US:
            if u != 0.0:
                fro[u] = run("frozen", 0.0, u)
        x0c = np.zeros(10); x0c[4] = 1.0; oc = replay(*inp[0.0], p_t + g * 1.0, 0.0, hA, hB, x0=x0c); dr = np.abs(oc["r"] - fro[1.0]["r"])
        conj.append(dict(ic=ic, u_mv=1.0, steps=int(dr.size), max_abs_rate_difference=float(dr.max()), max_abs_rate_difference_after_1000_s=float(dr[oc["tr"] >= 1000.0].max()), rate_rms=float(fro[1.0]["r"].std()),
                         note="field form (tonic input p, offset +1.00 mV, zero initial state) against tonic form (p + g, no offset, initial state translated by +1.00 mV in the input-synapse potential)"))
        rng = np.random.default_rng(20261128 + ic); o1 = replay(*inp[0.0], p_t, 0.0, hA, hB, x0=o0["final"] + rng.normal(0, 1.0, 10) * np.array([1, 50, 1, 50, 1, 50, 1, 50, 1, 50.0]))
        cases.append(dict(kind="restart", ic=ic, input_from_offset_mv=0.0, u_mv=0.0, windows=stats(o1, dict(a=o0["a"], s=o0["s"], t=o0["t"])), tonic_input_per_s=p_t,
                          note="second start: the final state of the first replay plus a random displacement of order 1 mV; agreement is with the first replay, not with the saved record"))
        print(f"IC {ic}: {len([c for c in cases if c['ic'] == ic])} replays, {time.time() - t_start:.0f} s", flush=True)
    # closed-loop values of the same quantities (mechanism_ext.json), for the comparison tables
    closed = [dict(u_mv=u, ic=ic, window=w, **{k: rows[(u, ic, w)][k] for k in ("mean_rate", "rate_rms", "carrier_power", "f_target", "env_mean", "env_cv", "slips", "rate_iso_power", "E_iso_power")})
              for u in US for ic in ICS for w in (1, 2)]
    out = dict(scope="Approximate replay of the target alone under a band-limited reconstruction of a saved incoming input; guarded windows [1002, 1998] and [2002, 2998] s. Not the exact four-stage replay. "
                     "Two initial conditions and two repeated windows: values and ranges, no test.", target=T, tonic_input_per_s=p_t, input_shift_per_mv=g, dt=DT, acceleration=rc.K, offsets=list(US), cases=cases, conjugacy=conj, closed_loop=closed,
               pins=pins, wall_s=time.time() - t_start)
    json.dump(out, open(os.path.join(HERE, "replay.json"), "w"), indent=1, allow_nan=False); open(os.path.join(HERE, "replay_tables.md"), "w").write(tables(out)); print(f"done, {out['wall_s']:.0f} s")


def tables(o):
    table = M.table; L = []; C = o["cases"]; cl = {(r["u_mv"], r["ic"], r["window"]): r for r in o["closed_loop"]}
    def rng(v, fmt):
        a, b = format(min(v), fmt), format(max(v), fmt); return a if a == b else f"{a} to {b}"
    def get(kind, u, f, u_in=None):
        return [f(w) for c in C if c["kind"] == kind and c["u_mv"] == u and (u_in is None or c["input_from_offset_mv"] == u_in) for w in c["windows"]]
    lab = lambda u: "0" if u == 0 else f"{u:+.2f}"
    L += ["# Approximate replay of the target under a saved incoming input: tables", "",
          "Generated by `replay.py`. The target parcel is integrated alone under an input rebuilt from a 20-Hz export (record mean, part below 3 Hz, and the band 37.8–43.8 Hz); the rest of the "
          "network is absent. Windows are the guarded windows [1002, 1998] s and [2002, 2998] s, the second ending 0.6 s early because the replay stops with the export; entries are window 1 / window 2 "
          "or ranges over the four windows of an offset. The replay is approximate "
          "and is not the exact four-stage replay of `REPLAY_PROTOCOL.md`.", ""]
    L += ["## 1. Self-replay: the target under the input of its own record", "",
          "Started from the zero state. The overlap is |⟨a₀* a⟩|/√(⟨|a₀|²⟩⟨|a|²⟩) between the saved and the replayed complex gamma envelope; the relative error is ‖a − a₀‖/‖a₀‖ over the window. "
          "The input error is the same relative error between the demodulated rebuilt input and the saved input envelope over the whole record. The three errors are reported separately: envelope, slow "
          "waveform and ISO power of the slow rate. They measure the replay of a record under its own input and offset and are no bound for a replay under another offset or input.", "",
          table(["IC", "Record (mV)", "Envelope overlap", "Envelope relative error", "r of squared envelopes", "r of slow rates", "Slow rate, relative error", "Mean rate, replay (s⁻¹)", "Rate RMS, replay (s⁻¹)",
                 "ISO power of the slow rate, replay / saved", "Weighted frequency, replay ; saved (Hz)", "Rebuilt input, relative error"],
                [[c["ic"], lab(c["u_mv"]), " / ".join(f"{w['vs_saved']['envelope_overlap']:.4f}" for w in c["windows"]), " / ".join(f"{w['vs_saved']['envelope_rel_rms_error']:.3f}" for w in c["windows"]),
                  " / ".join(f"{w['vs_saved']['r_squared_envelope']:.4f}" for w in c["windows"]), " / ".join(f"{w['vs_saved']['r_slow_rate']:.4f}" for w in c["windows"]),
                  " / ".join(f"{w['vs_saved']['slow_rate_rel_rms_error']:.3f}" for w in c["windows"]), " / ".join(f"{w['mean_rate']:.4f}" for w in c["windows"]), " / ".join(f"{w['rate_rms']:.4f}" for w in c["windows"]),
                  " / ".join(f"{w['vs_saved']['rate_iso_power_ratio']:.4f}" for w in c["windows"]), " / ".join(f"{w['f_target']:.3f}" for w in c["windows"]) + " ; " + " / ".join(f"{w['vs_saved']['saved_f']:.3f}" for w in c["windows"]), f"{c['input_envelope_rel_error']:.1e}"]
                 for c in C if c["kind"] == "self"]), "",
          "Second start of the native replay without offset, from a displaced state, against the first replay. Two starts per initial condition were tested, at this one condition; their agreement "
          "does not establish a unique driven response at other offsets or inputs.", "",
          table(["IC", "Envelope overlap", "Envelope relative error", "r of slow rates"],
                [[c["ic"], " / ".join(f"{w['vs_saved']['envelope_overlap']:.6f}" for w in c["windows"]), " / ".join(f"{w['vs_saved']['envelope_rel_rms_error']:.1e}" for w in c["windows"]),
                  " / ".join(f"{w['vs_saved']['r_slow_rate']:.6f}" for w in c["windows"])] for c in C if c["kind"] == "restart"]), ""]
    L += ["Constant-plateau identity on the replayed target: the offset of +1.00 mV applied inside the sigmoid, against the same offset applied as a tonic input of "
          f"{o['input_shift_per_mv']:.5f} s⁻¹ from the translated initial state, over the whole record.", "",
          table(["IC", "Integration steps", "Largest rate difference (s⁻¹)", "Rate RMS (s⁻¹)"], [[c["ic"], c["steps"], f"{c['max_abs_rate_difference']:.1e}", f"{c['rate_rms']:.3f}"] for c in o["conjugacy"]]), ""]
    nat = {(c["ic"], i + 1): w for c in C if c["kind"] == "self" and c["u_mv"] == 0 for i, w in enumerate(c["windows"])}
    def ratio_frozen(u, key, log=False):
        return [w[key] / nat[(c["ic"], i + 1)][key] for c in C if c["kind"] == "frozen" and c["u_mv"] == u for i, w in enumerate(c["windows"])]
    def ratio_closed(u, key):
        return [cl[(u, ic, w)][key] / cl[(0.0, ic, w)][key] for ic in ICS for w in (1, 2)]
    L += ["## 2. Offsets under the frozen native input, against the closed loop", "",
          "Frozen: the target at a constant offset under the input of the no-offset record of the same initial condition, as a ratio or difference to its own replay without offset. "
          "Closed loop: the network records, as a ratio or difference to the native record (`mechanism_ext.json`). Ranges over the four windows. The frequency is the amplitude-weighted mean phase "
          "increment of the demodulated envelope; a shift of this statistic is not by itself a shift of an intrinsic carrier.", "",
          table(["Offset (mV)", "Mean rate change (%), frozen", "closed loop", "Rate RMS ratio, frozen", "closed loop", "Gamma power ratio, frozen", "closed loop", "Weighted-frequency shift (Hz), frozen", "closed loop"],
                [[f"{u:+.2f}", rng([100 * (x - 1) for x in ratio_frozen(u, "mean_rate")], "+.1f"), rng([100 * (x - 1) for x in ratio_closed(u, "mean_rate")], "+.1f"), rng(ratio_frozen(u, "rate_rms"), ".2f"),
                  rng(ratio_closed(u, "rate_rms"), ".2f"), rng(ratio_frozen(u, "carrier_power"), ".3f"), rng(ratio_closed(u, "carrier_power"), ".3f"),
                  rng([w["f_target"] - nat[(c["ic"], i + 1)]["f_target"] for c in C if c["kind"] == "frozen" and c["u_mv"] == u for i, w in enumerate(c["windows"])], "+.3f"),
                  rng([cl[(u, ic, w)]["f_target"] - cl[(0.0, ic, w)]["f_target"] for ic in ICS for w in (1, 2)], "+.3f")] for u in o["offsets"] if u != 0]), "",
          table(["Offset (mV)", "Modulation depth (%), frozen", "closed loop", "Phase slips per window, frozen", "closed loop", "Rate ISO power ratio, frozen", "closed loop", "ISO power of the squared envelope, ratio, frozen", "closed loop"],
                [[f"{u:+.2f}", rng(get("frozen", u, lambda w: 100 * w["env_cv"]), ".0f"), rng([100 * cl[(u, ic, w)]["env_cv"] for ic in ICS for w in (1, 2)], ".0f"), rng(get("frozen", u, lambda w: w["slips"]), "d"),
                  rng([cl[(u, ic, w)]["slips"] for ic in ICS for w in (1, 2)], "d"), rng(ratio_frozen(u, "rate_iso_power"), ".3f"), rng(ratio_closed(u, "rate_iso_power"), ".3f"),
                  rng(ratio_frozen(u, "E_iso_power"), ".3f"), rng(ratio_closed(u, "E_iso_power"), ".3f")] for u in o["offsets"] if u != 0]), "",
          "Per window, in the order IC 1402 w1, w2, IC 1401 w1, w2: rate ISO power ratio under the frozen input and in the closed loop.", "",
          table(["Offset (mV)", "Frozen native input", "Closed loop"],
                [[f"{u:+.2f}", ", ".join(f"{x:.3f}" for x in ratio_frozen(u, "rate_iso_power")), ", ".join(f"{x:.3f}" for x in ratio_closed(u, "rate_iso_power"))] for u in o["offsets"] if u != 0]), ""]
    L += ["## 3. The changed input alone", "",
          "Crossed: the target without offset under the input recorded at −1.00 or +2.00 mV, as a ratio to its replay under the native input. It shows what the altered incoming input does to a target "
          "that is itself left unchanged. Window 1 / window 2.", "",
          table(["IC", "Input recorded at (mV)", "Mean incoming input (s⁻¹)", "Mean rate change (%)", "Rate RMS ratio", "Gamma power ratio", "Weighted-frequency shift (Hz)", "Modulation depth (%)", "Rate ISO power ratio"],
                [[c["ic"], f"{c['input_from_offset_mv']:+.2f}", f"{c['mean_incoming']:+.4f}"] +
                 [" / ".join(format(fn(w, nat[(c["ic"], i + 1)]), fmt) for i, w in enumerate(c["windows"])) for fn, fmt in (
                     (lambda w, n: 100 * (w["mean_rate"] / n["mean_rate"] - 1), "+.2f"), (lambda w, n: w["rate_rms"] / n["rate_rms"], ".3f"), (lambda w, n: w["carrier_power"] / n["carrier_power"], ".3f"),
                     (lambda w, n: w["f_target"] - n["f_target"], "+.3f"), (lambda w, n: 100 * w["env_cv"], ".0f"), (lambda w, n: w["rate_iso_power"] / n["rate_iso_power"], ".3f"))]
                 for c in C if c["kind"] == "crossed"]), ""]
    deep0 = {(c["ic"], i + 1): w for c in C if c["kind"] == "self" and c["u_mv"] == 2.0 for i, w in enumerate(c["windows"])}
    frz = {(c["u_mv"], c["ic"], i + 1): w for c in C if c["kind"] == "frozen" for i, w in enumerate(c["windows"])}
    order = [(ic, w) for ic in ICS for w in (1, 2)]
    L += ["## 4. Constant offsets under the input of the +2.00 mV record", "",
          "Deep: the target under the input recorded at +2.00 mV, at another constant offset, as a ratio or difference to its self-replay at +2.00 mV. Each replay starts from the zero state with its "
          "offset throughout; no switch from a settled +2.00 mV state is simulated. Per window in the order IC 1402 w1, w2, IC 1401 w1, w2.", "",
          table(["Target offset (mV)", "Offset minus +2.00 (mV)", "Mean rate change (%)", "Rate RMS ratio", "Weighted-frequency difference (Hz)", "Modulation depth (%)", "Rate ISO power ratio",
                 "Rate ISO power ratio between the network records"],
                [[f"{u:+.2f}", f"{u - 2.0:+.2f}"] + [", ".join(format(fn(w, deep0[(c["ic"], i + 1)]), fmt) for c in C if c["kind"] == "deep" and c["u_mv"] == u for i, w in enumerate(c["windows"])) for fn, fmt in (
                    (lambda w, n: 100 * (w["mean_rate"] / n["mean_rate"] - 1), "+.1f"), (lambda w, n: w["rate_rms"] / n["rate_rms"], ".2f"), (lambda w, n: w["f_target"] - n["f_target"], "+.3f"),
                    (lambda w, n: 100 * w["env_cv"], ".1f"), (lambda w, n: w["rate_iso_power"] / n["rate_iso_power"], ".2f"))] +
                 [(", ".join(f"{cl[(u, ic, w)]['rate_iso_power'] / cl[(2.0, ic, w)]['rate_iso_power']:.2f}" for ic, w in order) if (u, 1402, 1) in cl else "not run")] for u in (1.0, 1.5, 2.5)]), "",
          "The +1.00 mV condition against the +2.00 mV condition, three ways. Closed loop: the +1.00 mV network record over the +2.00 mV record. Native input fixed: the two replays of section 2. "
          "+2.00 mV input fixed: the row at +1.00 mV above. For the two donor histories tested, the closed-loop ordering is not reproduced. This motivates a test of changed incoming activity; it does not "
          "show that feedback is necessary in general, exclude an increase under another fixed input, or separate the roles of input mean, amplitude, detuning and harmonics. The ratios near one at "
          "+1.50 mV are too close to unity to interpret.", "",
          table(["Quantity", "Closed loop", "Native input fixed", "+2.00 mV input fixed"],
                [["Rate ISO power ratio", ", ".join(f"{cl[(1.0, ic, w)]['rate_iso_power'] / cl[(2.0, ic, w)]['rate_iso_power']:.2f}" for ic, w in order),
                  ", ".join(f"{frz[(1.0, ic, w)]['rate_iso_power'] / frz[(2.0, ic, w)]['rate_iso_power']:.2f}" for ic, w in order),
                  ", ".join(f"{w['rate_iso_power'] / deep0[(c['ic'], i + 1)]['rate_iso_power']:.2f}" for c in C if c["kind"] == "deep" and c["u_mv"] == 1.0 for i, w in enumerate(c["windows"]))],
                 ["Modulation depth at the lower offset (%)", ", ".join(f"{100 * cl[(1.0, ic, w)]['env_cv']:.1f}" for ic, w in order), ", ".join(f"{100 * frz[(1.0, ic, w)]['env_cv']:.1f}" for ic, w in order),
                  ", ".join(f"{100 * w['env_cv']:.1f}" for c in C if c["kind"] == "deep" and c["u_mv"] == 1.0 for w in c["windows"])],
                 ["Weighted-frequency difference (Hz)", ", ".join(f"{cl[(1.0, ic, w)]['f_target'] - cl[(2.0, ic, w)]['f_target']:+.3f}" for ic, w in order),
                  ", ".join(f"{frz[(1.0, ic, w)]['f_target'] - frz[(2.0, ic, w)]['f_target']:+.3f}" for ic, w in order),
                  ", ".join(f"{w['f_target'] - deep0[(c['ic'], i + 1)]['f_target']:+.3f}" for c in C if c["kind"] == "deep" and c["u_mv"] == 1.0 for i, w in enumerate(c["windows"]))]]), ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
