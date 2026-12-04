"""Block N report (notes/2026-10-22_klaus_natc; release d7f76db; Kaiti's next_blocks.md and natc_release_decision.md). Native
(replay of the complementary native record) against the 40.8-Hz carrier-rejection arm nnotch, per IC (1402 primary, 1401
replication unless its regime departs) and window: replay identity; actual incoming power (Welch bands of C = G W y and the
demodulated 40.8-Hz carrier); receiver ISO powers (s and x from the 20-Hz demodulation outputs; production rate, drive, envelope and
BOLD); carrier frequencies and ranges, synchrony, rate statistics and post-step positivity; native-cadence component BOLD (local and
incoming) covariance fractions where closure passes; the beat proxy p = a conj(c) with its ISO cross statistic against s; and a
held-out prediction score: two real coefficients fitted in window 1 by least squares of the ISO-band receiver s on the ISO-band Re p
and Im p, scored in window 2 as 1 - |s - s_hat|^2 / |s|^2 (a prediction score, not a causal percentage). Signed FC rows are in
notes/2026-10-22_klaus_fcpreserve. The comparison estimates the complete notch intervention (amplitude and phase, intermediate and
harmonic effects); it does not isolate gamma amplitude or prove necessity."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_fc_score_saved as fs

OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_natc"); COMP = os.path.join(rc.NOTES, "2026-10-22_klaus_comp", "records"); ARMS = ("native", "nnotch"); ICS = (1402, 1401); ISO = (0.01, 0.1)


def load(p):
    side = json.load(open(p[:-4] + ".json")); h = side.get("npz_sha256") or json.load(open(os.path.join(os.path.dirname(os.path.dirname(p)), "results", os.path.basename(p)[:-4] + ".json")))["npz_sha256"]
    if fs.sha(p) != h:
        raise RuntimeError(f"hash changed: {p}")
    return np.load(p)


cid = lambda arm, ic: f"s3b_q2n{arm}_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms"
med = lambda x: float(np.median(x))
q = lambda x: f"{np.median(x):.3g} [{np.percentile(x, 25):.3g}, {np.percentile(x, 75):.3g}]"


def iso_band(x, dt):
    X = np.fft.rfft(x - x.mean(), axis=-1); f = np.fft.rfftfreq(x.shape[-1], dt); X[..., (f < ISO[0]) | (f >= ISO[1])] = 0; return np.fft.irfft(X, n=x.shape[-1], axis=-1)


def heldout(dem, wins):
    """Per node: fit s_iso = alpha Re p_iso + beta Im p_iso in window 1, score in window 2."""
    a, c, s, t = dem["a"], dem["c"], dem["s"], dem["t"]; dt = float(t[1] - t[0]); p = a * np.conj(c); sc = []
    m1 = (t >= wins[0][0]) & (t < wins[0][1]); m2 = (t >= wins[1][0]) & (t < wins[1][1]); n = min(m1.sum(), m2.sum())
    i1 = np.flatnonzero(m1)[:n]; i2 = np.flatnonzero(m2)[:n]
    for i in range(s.shape[0]):
        S1 = iso_band(s[i, i1], dt); S2 = iso_band(s[i, i2], dt); R1 = iso_band(p[i, i1].real, dt); I1 = iso_band(p[i, i1].imag, dt); R2 = iso_band(p[i, i2].real, dt); I2 = iso_band(p[i, i2].imag, dt)
        co, *_ = np.linalg.lstsq(np.stack([R1, I1], 1), S1, rcond=None); e = S2 - (co[0] * R2 + co[1] * I2); sc.append(1.0 - float(np.sum(e ** 2) / np.sum(S2 ** 2)))
    return np.array(sc)


def main():
    out = dict(replay={}, rows={}, heldout={}, components={}); L = ["# Block N: carrier rejection at native PING+", "",
         "Release d7f76db, four records, noise-free PING+ T13 point. Arms: native (exact bypass, replay of the complementary native record) and nnotch (two 40.8-Hz notch sections, g = 2π·20 rad/s, no L4). "
         "Production windows [1000, 2000) and [2000, 3000) s; 20-Hz demodulation estimates in [1002, 1998) and [2002, 2998) s. Medians over regions [IQR]. Single realization per IC; IC 1402 primary. "
         "The contrast estimates the complete notch intervention (amplitude and phase, intermediate and harmonic effects), not gamma amplitude alone, and does not prove necessity.", ""]
    for ic in ICS:
        a = load(os.path.join(OUT, "records", cid("native", ic) + ".npz")); b = load(os.path.join(COMP, f"s3b_q2cnative_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz")); sh = [k for k in b.files if k in a.files]
        diff = [k for k in sh if not (a[k].shape == b[k].shape and np.array_equal(a[k], b[k], equal_nan=True))]
        out["replay"][ic] = dict(shared=len(sh), identical=len(sh) - len(diff), differing=diff, fast_bandpow_first5_identical=bool(np.array_equal(a["fast_bandpow"][:, :, :5], b["fast_bandpow"])))
    L += ["## Replay identity", ""] + [f"- IC {ic}: {v['identical']}/{v['shared']} shared archive fields bitwise identical to the complementary native record; differing {v['differing']} (first five Welch bands identical: {v['fast_bandpow_first5_identical']})." for ic, v in out["replay"].items()] + [""]
    for ic in ICS:
        Z = {arm: load(os.path.join(OUT, "records", cid(arm, ic) + ".npz")) for arm in ARMS}
        D = {arm: np.load(os.path.join(OUT, "demod", cid(arm, ic) + ".npz")) for arm in ARMS}
        R = {arm: json.load(open(os.path.join(OUT, "results", cid(arm, ic) + ".json"))) for arm in ARMS}
        wins = [tuple(w) for w in json.load(open(os.path.join(OUT, "cases", cid("native", ic) + ".json")))["demod"]["diag_windows_abs"]]
        L += [f"## IC {ic}" + (" (primary)" if ic == 1402 else ""), "",
              "| Arm | Win | C 10–25 Hz | C 25–60 Hz | C 37.8–43.8 Hz | C 60–120 Hz | Demod c | Local carrier a | ISO s | ISO x | Prod. rate ISO | Prod. drive ISO | Envelope ISO | BOLD power |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm in ARMS:
            z = Z[arm]
            for w in range(2):
                fb = z["fast_bandpow"][w, 2]
                row = dict(C_10_25=med(fb[1]), C_25_60=med(fb[2]), C_carrier=med(fb[5]), C_60_120=med(fb[3]), pc=med(z["beat_pc"][w]), pa=med(z["beat_pa"][w]), iso_s=med(z["beat_iso_s"][w]), iso_x=med(z["beat_iso_x"][w]),
                           prod_rate=med(z["bandpow"][w, 0, 1]), prod_drive=med(z["bandpow"][w, 3, 1]), env=med(z["env_bandpow"][w, 1]), bold=med(z["power"][2, w, 0]))
                out["rows"][f"{arm}_ic{ic}_w{w + 1}"] = row
                L.append(f"| {arm} | {w + 1} | " + " | ".join(f"{row[k]:.3g}" for k in row) + " |")
        L += ["", "Regime and positivity (post-step delivered rate m + y):", ""]
        for arm in ARMS:
            z = Z[arm]
            for w in range(2):
                cs = z["carrier_status"][w] == 0
                L.append(f"- {arm} w{w + 1}: carrier {med(z['f_cross'][w][cs]) if cs.any() else float('nan'):.3f} Hz ({int(cs.sum())} assessed); demod carrier a {z['beat_fa'][w].min():.3f}–{z['beat_fa'][w].max():.3f} Hz (median {med(z['beat_fa'][w]):.3f}), "
                         f"c {z['beat_fc'][w].min():.3f}–{z['beat_fc'][w].max():.3f}; Kuramoto valid {float(z['kuramoto'][w][1]):.3f} ({int(z['phase_valid'][w].sum())}); rate mean/RMS {med(z['rate_window'][w, :, 0]):.4f}/{med(z['rate_window'][w, :, 1]):.4f}; "
                         f"negative delivered {int(z['nnegdeliv'][w].sum())}; window minimum {float(z['sender_delivered_min_window'][w].min()):.4f}")
            L.append(f"  - {arm}: onset minimum {float(z['dmin_onset'].min()):.4f}, negative samples total {R[arm]['negative_delivered_rate_samples']['total']}; component BOLD closure pass {R[arm]['component_bold_closure']['pass']} "
                     f"(waveform {R[arm]['component_bold_closure']['waveform_max_rel']:.1e}); s/production rate ISO {R[arm]['s_iso_over_slow_spectra_rate']['median']:.4f}")
        L += ["", "Rejection over native (regional log10 ratio, median [IQR]):", ""]
        for w in range(2):
            n, c = Z["nnotch"], Z["native"]; lr = lambda k: np.log10(n[k][w] / c[k][w])
            d = dict(incoming_25_60=np.log10(n["fast_bandpow"][w, 2, 2] / c["fast_bandpow"][w, 2, 2]), incoming_10_25=np.log10(n["fast_bandpow"][w, 2, 1] / c["fast_bandpow"][w, 2, 1]),
                     incoming_60_120=np.log10(n["fast_bandpow"][w, 2, 3] / c["fast_bandpow"][w, 2, 3]), incoming_carrier=lr("beat_pc"), local_carrier=lr("beat_pa"), iso_s=lr("beat_iso_s"), iso_x=lr("beat_iso_x"),
                     envelope=np.log10(n["env_bandpow"][w, 1] / c["env_bandpow"][w, 1]), bold=np.log10(n["power"][2, w, 0] / c["power"][2, w, 0]))
            L.append(f"- w{w + 1}: " + "; ".join(f"{k} {q(v)}" for k, v in d.items()))
        L += ["", "Component BOLD (window power fractions of the local and incoming linear BOLD and twice their cross term; closure-passing records only):", ""]
        for arm in ARMS:
            if not R[arm]["component_bold_closure"]["pass"]:
                L.append(f"- {arm}: closure failed; not interpreted"); continue
            F = Z[arm]["bold_component_coef"]
            for w in range(2):
                pl = np.sum(np.abs(F[0, w]) ** 2, 1); pi = np.sum(np.abs(F[1, w]) ** 2, 1); px = 2 * np.real(np.sum(F[0, w] * F[1, w].conj(), 1)); pt = pl + pi + px
                out["components"][f"{arm}_ic{ic}_w{w + 1}"] = dict(local=med(pl / pt), incoming=med(pi / pt), cross=med(px / pt))
                L.append(f"- {arm} w{w + 1}: local {med(pl / pt):.3f}, incoming {med(pi / pt):.3f}, cross {med(px / pt):+.3f}")
        L += ["", "Beat proxy and held-out prediction:", ""]
        for arm in ARMS:
            z = Z[arm]; ho = heldout(D[arm], wins); out["heldout"][f"{arm}_ic{ic}"] = dict(median=med(ho), q1=float(np.percentile(ho, 25)), q3=float(np.percentile(ho, 75)))
            for w in range(2):
                L.append(f"- {arm} w{w + 1}: ISO Re p {med(z['beat_iso_rep'][w]):.3g}, Im p {med(z['beat_iso_imp'][w]):.3g}; cross Re p–s {q(z['beat_coh_rep_s'][w])}, Im p–s {q(z['beat_coh_imp_s'][w])}")
            L.append(f"  - held-out score (fit w1, score w2) {q(ho)}")
        L.append("")
    json.dump(out, open(os.path.join(OUT, "report.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
