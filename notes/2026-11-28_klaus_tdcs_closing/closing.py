"""The target parcel alone at tonic states across its whole bifurcation diagram, under one saved incoming input (Klaus, 28 November 2026).
At K's question of 16:24 on the closing regime of the cycle. No network trajectory is run.

For each initial condition (1402, 1401) the incoming input of the target saved in the record WITHOUT offset is rebuilt as in
notes/2026-11-28_klaus_tdcs_replay/replay.py (record mean, part below 3 Hz, band 37.8-43.8 Hz) and the target is integrated alone, from the
zero state, with its tonic input raised by g d, g = a/A = 30.769 /s per mV, for a grid of d from below the first Hopf point to beyond the
second. By the constant-plateau identity (replay.py, conjugate case) a field of u mV at the state d is the state d + u, so the response to
a field is read along the same curve. Everything here is the parcel ALONE under a prescribed input history: its changed output is not
returned to the network, the input keeps its native statistics at every state, and the replay was checked against saved records only at
offsets from -1 to +2.5 mV. It is a reference calculation like the bifurcation diagram, not a prediction of a network run.

Per guarded window ([1002, 1998] and [2002, 2998] s):
  mean rate, total rate variance, rate range                            from the raw rate
  frequency of the largest spectral line of the rate in 20-120 Hz       Hann-windowed FFT of the window
  power of the rate in the demodulation band 37.8-43.8 Hz               0.5 <|a|^2> of the production demodulation at 40.8 Hz
  ISO power (0.01-0.1 Hz) of the low-passed rate s and of the slow input sC; the three largest lines of the rebuilt incoming input
  linear relation of s to sC in the ISO band                            complex gain and the share of ISO power of s it carries
and, from the isolated cycle map local_cycles.json, the cycle of the parcel under a constant input at the same state.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcs_closing/closing.py
writes closing.json next to this file. Inputs are checked against the SHA-256 recorded in mechanism_ext.json.
"""
import json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "notes/2026-11-28_klaus_tdcs_replay"))
import replay as RP
M = RP.M; T = RP.T; WINS = RP.WINS; ISO = RP.ISO; ICS = RP.ICS
CYCLES = "notes/2026-11-28_klaus_tdcs_state/local_cycles.json"
OPEN = (-1.0, -0.5, -0.25, 0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0, 10.0, 12.5, 15.0, 20.0)     # mV from the native point
MID = (30.0, 40.0, 50.0, 60.0, 70.0, 80.0, 90.0)
INSIDE = (15.0, 10.0, 7.5, 5.0, 4.2, 3.2, 2.2, 1.5, 1.2, 0.7, 0.2, -0.2, -0.8)                                    # mV inside the second Hopf point (negative: beyond it)


def line_frequency(r, dt):
    """Frequency of the largest spectral line of the rate in 20-120 Hz (parabolic interpolation of the Hann-windowed periodogram)."""
    n = 1 << int(np.floor(np.log2(r.size))); x = (r[:n] - r[:n].mean()) * np.hanning(n); P = np.abs(np.fft.rfft(x)) ** 2; f = np.fft.rfftfreq(n, dt); mk = (f >= 20) & (f <= 120)
    if P[mk].max() <= 1e-18 * n * n:
        return None
    k = int(np.flatnonzero(mk)[np.argmax(P[mk])]); a, b, c = np.log(P[k - 1]), np.log(P[k]), np.log(P[k + 1]); return float(f[k] + 0.5 * (a - c) / (a - 2 * b + c) * (f[1] - f[0]))


def line_peaks(r, dt, k=3, lo=20.0, hi=120.0, sep=0.1):
    """The k largest local maxima of the Hann-windowed periodogram in [lo, hi] Hz that lie at least sep Hz apart: (frequency, power relative to the largest)."""
    n = 1 << int(np.floor(np.log2(r.size))); x = (r[:n] - r[:n].mean()) * np.hanning(n); P = np.abs(np.fft.rfft(x)) ** 2; f = np.fft.rfftfreq(n, dt); mk = np.flatnonzero((f >= lo) & (f <= hi))
    loc = mk[(P[mk] >= P[mk - 1]) & (P[mk] >= P[mk + 1])]; loc = loc[np.argsort(P[loc])[::-1]]; out = []
    for i in loc:
        if all(abs(f[i] - fo) >= sep for fo, _ in out):
            out.append((float(f[i]), float(P[i])))
        if len(out) == k:
            break
    return [dict(f_hz=fo, relative_power=po / out[0][1]) for fo, po in out]


def incoming_lines(Cin, th):
    """Largest spectral lines of the rebuilt incoming input in each guarded window (the input is on the half-step grid)."""
    t = th[::2]; x = Cin[::2]; dt = float(t[1] - t[0]); return [line_peaks(x[(t >= lo) & (t < hi)], dt) for lo, hi in WINS]


def band_gain(s, x, dt, lo, hi):
    """Complex gain of s on x over the FFT bins in [lo, hi] of the window-centered signals, and the share of the band power of s it carries."""
    S = np.fft.rfft(s - s.mean()); X = np.fft.rfft(x - x.mean()); f = np.fft.rfftfreq(s.size, dt); mk = (f >= lo) & (f <= hi); sxx = float(np.sum(np.abs(X[mk]) ** 2)); h = np.sum(S[mk] * np.conj(X[mk])) / sxx
    return dict(gain_abs=float(abs(h)), gain_real=float(h.real), share=float(abs(h) ** 2 * sxx / np.sum(np.abs(S[mk]) ** 2)), bins=int(mk.sum()))


def main():
    t0 = time.time(); pins = {}; ep = os.path.join(ROOT, RP.EXT); pins[RP.EXT] = M.sha(ep); X = json.load(open(ep)); S = json.load(open(os.path.join(ROOT, RP.SCREEN))); pins[RP.SCREEN] = M.sha(os.path.join(ROOT, RP.SCREEN))
    cp = os.path.join(ROOT, CYCLES); pins[CYCLES] = M.sha(cp); C = json.load(open(cp)); p_t = S["baselines"]["plus"]["tonic_input_per_s"]; g = RP.G_MV; h1, h2 = C["hopf_inputs_per_s"]
    p_nat = C["native_target"]["frozen_native_mean_input_per_s"]; d2 = (h2 - p_nat) / g; d1 = (h1 - p_nat) / g                # the two Hopf points as offsets from the native point
    grid = sorted(set(OPEN) | set(MID) | {round(d2 - e, 6) for e in INSIDE}); rows = []; slow_in = []; in_lines = []
    cyc = [(r["p"], (r["cycle"] if isinstance(r["cycle"], dict) else r["small"])) for r in C["rows"]]
    iso_p = np.array([p for p, _ in cyc]); iso = {k: np.array([(c.get(k) if c.get(k) is not None else np.nan) for _, c in cyc], float) for k in ("mean", "rms", "f_hz", "rate_min", "rate_max")}
    for ic in ICS:
        rel = RP.NATDEM.format(ic=ic); pth = os.path.join(ROOT, rel); assert M.sha(pth) == X["pins"][rel], rel; pins[rel] = X["pins"][rel]; D = np.load(pth); hA, hB = D["hA"], D["hB"]; Cin, th = RP.rebuild_input(D)
        in_lines += [dict(ic=ic, window=wi + 1, lines=v) for wi, v in enumerate(incoming_lines(Cin, th))]
        for d in grid:
            o = RP.replay(Cin, th, p_t + g * d, 0.0, hA, hB); dt = float(o["t"][1] - o["t"][0]); dtr = float(o["tr"][1] - o["tr"][0])
            for wi, (lo, hi) in enumerate(WINS):
                mk = (o["t"] >= lo) & (o["t"] < hi); mr = (o["tr"] >= lo) & (o["tr"] < hi); r = o["r"][mr]; s = o["s"][mk]; sC = o["sC"][mk]; a = o["a"][mk]
                rows.append(dict(ic=ic, window=wi + 1, d_mv=float(d), inside_closing_mv=float(d2 - d), tonic_input_per_s=float(p_t + g * d), effective_input_per_s=float(p_nat + g * d),
                                 mean_rate=float(r.mean()), rate_variance=float(r.var()), rate_min=float(r.min()), rate_max=float(r.max()), line_frequency_hz=line_frequency(r, dtr),
                                 band_37p8_43p8_power=float(0.5 * np.mean(np.abs(a) ** 2)), rate_iso_power=M.bandpow(s, dt, *ISO), slow_rate_on_slow_input=band_gain(s, sC, dt, *ISO)))
                if d == grid[0]:
                    slow_in.append(dict(ic=ic, window=wi + 1, slow_input_iso_power=M.bandpow(sC, dt, *ISO), mean_incoming_per_s=float(D["mean_C"][T])))
        print(f"IC {ic}: {len(grid)} states, {time.time() - t0:.0f} s", flush=True)
    out = dict(scope="The target alone at tonic states across its bifurcation diagram, under the band-limited incoming input saved in the record without offset; guarded windows. Not a network prediction: "
                     "the changed output of the target is not returned and the input keeps its native statistics. Two initial conditions, two repeated windows: values and ranges, no test.",
               target=T, tonic_input_per_s=p_t, native_effective_input_per_s=p_nat, input_shift_per_mv=g, hopf_inputs_per_s=[h1, h2], hopf_offsets_mv=[d1, d2], grid_mv=grid, rows=rows, slow_input=slow_in, incoming_lines=in_lines,
               isolated=dict(p=iso_p.tolist(), **{k: [None if np.isnan(x) else float(x) for x in v] for k, v in iso.items()}), pins=pins, wall_s=time.time() - t0)
    json.dump(out, open(os.path.join(HERE, "closing.json"), "w"), indent=1, allow_nan=False); print(f"done, {out['wall_s']:.0f} s; Hopf offsets {d1:+.2f}, {d2:+.2f} mV")


if __name__ == "__main__":
    main()
