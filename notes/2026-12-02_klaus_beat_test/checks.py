"""Executable checks for beat_test.py (synthetic signals only; no record is read).

1. Detector and nomination on known complex tones in colored complex noise (frequency recovery, resolution, drift flag).
2. Detector false alarms on noise-only carriers for one and five averaged windows.
3. Reference-draw normalization: mean periodogram over draws equals the generating continuum.
4. Equivalence of the 0.5-Hz reference draws with the 20-Hz observed pipeline under the same continuum (null quantiles).
5. Null calibration: probabilities of synthetic 20-Hz null cases with the full calibration (type-I rates).
6. Positive controls: a coherent and a phase-diffusing line injected at the locked frequency.
"""
import json, os, time
import numpy as np
import beat_test as bt
from multiprocessing import Pool

FS = bt.FS; DF = bt.DF; N = bt.NWIN
TH_FLAT = np.array([np.log(4e-6), np.log(0.03), 0.0, np.log(6e-6)])            # flat continuum near the development level (1e-5)
TH_RED = np.array([np.log(4e-5), np.log(0.02), 2.0, np.log(4e-6)])             # red continuum with a white floor


def carrier_noise(rng, n, level=1e-4, fc=0.5, width=0.3):
    f = np.fft.fftfreq(n, 1 / FS); S = level * (np.exp(-0.5 * ((f - fc) / width) ** 2) + 1e-3)
    return np.fft.ifft(np.sqrt(S * n * FS) * (rng.standard_normal(n) + 1j * rng.standard_normal(n)) / np.sqrt(2))


def tone(f, amp, phase=0.0, n=N):
    return amp * np.exp(1j * (2 * np.pi * f * np.arange(n) / FS + phase))


def check_detector():
    rng = np.random.default_rng(11); out = {}; w = bt.hann(N)
    fl1, fl2, fi1, fi2 = 458.3 * DF, 430.6 * DF, 430.6 * DF, 469.45 * DF
    for K in (1, 5):
        A = [carrier_noise(rng, N) + tone(fl1, 0.05) + tone(fl2, 0.03) for _ in range(K)]
        C = [carrier_noise(rng, N) + tone(fi1, 0.05) + tone(fi2, 0.025) for _ in range(K)]
        Pa_w = [bt.psd_two(x, w) for x in A]; Pc_w = [bt.psd_two(x, w) for x in C]
        nom = bt.nominate(np.mean(Pa_w, 0), np.mean(Pc_w, 0), K, True, Pa_w, Pc_w)
        out[f"tones_K{K}"] = dict(true_local_hz=fl1, true_incoming_hz=fi1, true_delta_hz=fl1 - fi1, true_kstar=int(round(abs(fl1 - fi1) / DF)),
                                  status=nom["status"], local_hz=nom.get("f_local_offset_hz"), incoming_hz=nom.get("f_incoming_offset_hz"),
                                  delta_hz=nom.get("delta_hz"), kstar=nom.get("kstar"), n_local_peaks=nom["n_local_peaks"], n_incoming_peaks=nom["n_incoming_peaks"],
                                  local_error_bins=(nom.get("f_local_offset_hz", np.nan) - fl1) / DF, incoming_error_bins=(nom.get("f_incoming_offset_hz", np.nan) - fi1) / DF,
                                  pass_=bool(nom["status"] == "nominated" and nom["kstar"] == int(round(abs(fl1 - fi1) / DF))
                                             and abs(nom["f_local_offset_hz"] - fl1) < 0.1 * DF and abs(nom["f_incoming_offset_hz"] - fi1) < 0.1 * DF))
    res = {}
    for sep in (1.0, 2.0, 3.0, 6.0):                                              # two equal tones sep bins apart
        x = carrier_noise(rng, N, level=1e-6) + tone(300.25 * DF, 0.05) + tone((300.25 + sep) * DF, 0.05)
        d = bt.detect(bt.psd_two(x, w), bt.F2, 1); near = np.sum(np.abs(d["f"] - (300.25 + sep / 2) * DF) < (sep / 2 + 2) * DF)
        res[f"sep_{sep:g}_bins"] = int(near)
    out["resolution_detected_peaks"] = res
    A = [carrier_noise(rng, N) + tone((458 + 2 * k) * DF, 0.05) for k in range(5)]   # local tone stepping 2 bins per window
    C = [carrier_noise(rng, N) + tone(430 * DF, 0.05) for k in range(5)]
    Pa_w = [bt.psd_two(x, w) for x in A]; Pc_w = [bt.psd_two(x, w) for x in C]
    nom = bt.nominate(np.mean(Pa_w, 0), np.mean(Pc_w, 0), 5, True, Pa_w, Pc_w)
    out["drift_tone_8_bins"] = dict(status=nom["status"], drift_bins=nom.get("drift_bins"), drifting=nom.get("drifting"))
    fa = {}
    for K in (1, 5):
        cnt = []; cand = []
        for r in range(30):
            P = np.mean([bt.psd_two(carrier_noise(rng, N), w) for _ in range(K)], 0)
            cnt.append(bt.detect(P, bt.F2, K)["k"].size); cand.append(bt.detect(P, bt.F2, K, prominence=False)["k"].size)
        fa[f"K{K}"] = dict(spectra=30, mean_detected=float(np.mean(cnt)), mean_candidates=float(np.mean(cand)), expected_detected=float(np.mean(cand) * bt.tau(K)[1]),
                           tau_db=float(10 * np.log10(bt.tau(K)[0])))
    out["noise_false_alarms"] = fa
    return out


def check_normalization():
    rng = np.random.default_rng(12); sim = bt.Sim("val"); th = np.repeat(TH_RED[None], 2000, 0)
    x = sim.series(bt.Bend, th, rng); P = bt.psd_one(sim.windows(x), sim.w, sim.fs).mean(1)
    k = np.arange(5, 200); S = np.exp(bt.Bend.logS(TH_RED[None], np.log(k * DF)))[0]
    r = P[:, k].mean(0) / S
    return dict(mean_ratio=float(r.mean()), min_bin_ratio=float(r.min()), max_bin_ratio=float(r.max()), draws=2000)


def series20(rng, th, n_sec, oversample=2):
    """20-Hz Gaussian series with the continuum th over the whole band (no band limit)."""
    n = int(round(n_sec * FS)); M = oversample * n; M += M % 2; f = np.arange(M // 2 + 1) * FS / M
    S = np.zeros_like(f); S[1:] = np.exp(bt.Bend.logS(th[None], np.log(f[1:])))[0]
    X = np.sqrt(S * FS * M / 4) * (rng.standard_normal(f.size) + 1j * rng.standard_normal(f.size)); X[0] = 0
    return np.fft.irfft(X, n=M)[:n]


def split20(x, sset):
    R = bt.SET["records"][sset]; lo0 = R["test"][0][0]
    sw = [x[int(round((lo - lo0) * FS)):int(round((lo - lo0) * FS)) + N] for lo, hi in R["test"]]
    t0s = [lo - lo0 for lo, hi in R["test"]]
    sl = x[:int(round((R["continuous"][1] - R["continuous"][0]) * FS))] if R["continuous"] else None
    return sw, sl, t0s


def _equiv20(args):
    th, seed, kstar = args; rng = np.random.default_rng(seed); out = []
    for _ in range(50):
        x = series20(rng, th, 5000.0); sw, sl, t0s = split20(x, "val")
        o, obs, *_ = bt.observe(sw, sl, t0s, kstar); out.append([obs[k] for k in ("E", "T", "Q", "F", "G", "R")])
    return out


def check_equivalence(pool, kstar=40):
    res = {}
    for name, th in (("flat", TH_FLAT), ("red", TH_RED)):
        o20 = np.array(sum(pool.map(_equiv20, [(th, 1000 + s, kstar) for s in range(20)]), []))       # 1000 cases at 20 Hz
        rng = np.random.default_rng(13); sim = bt.Sim("val"); Mb = bt.block_matrix(bt.fit_bins(kstar)); grid = bt.line_grid(kstar)
        st = bt.draw_batch(sim, np.repeat(th[None], 1000, 0), kstar, th, 5, Mb, sim.tap.kernel(grid), grid.size, rng)
        o05 = np.stack([st[k] for k in ("E", "T", "Q", "F", "G", "R")], 1)
        q = (0.5, 0.9, 0.99)
        res[name] = {k: dict(q_20hz=np.quantile(o20[:, i], q).tolist(), q_05hz=np.quantile(o05[:, i], q).tolist(),
                             ks_p=float(__import__("scipy.stats").stats.ks_2samp(o20[:, i], o05[:, i]).pvalue)) for i, k in enumerate(("E", "T", "Q", "F", "G", "R"))}
    return res


def _null_case(args):
    sset, th, seed, kstar, inject = args; rng = np.random.default_rng(seed)
    R = bt.SET["records"][sset]; span = R["test"][-1][1] - R["test"][0][0] + 4.0
    x = series20(rng, th, span)
    if inject is not None:
        t = np.arange(x.size) / FS; f = (kstar + 0.3) * DF; amp = np.sqrt(2 * inject["line_power"])
        if inject["kind"] == "coherent":
            x = x + amp * np.cos(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
        else:
            ph = np.cumsum(rng.standard_normal(x.size)) * np.sqrt(2 * np.pi * inject["fwhm_hz"] / FS)
            x = x + amp * np.cos(2 * np.pi * f * t + ph)
    sw, sl, t0s = split20(x, sset)
    o = bt.score_case(sset, sw, sl, t0s, kstar, rng, 1000, 1000, False, False)
    return {k: o.get(k) for k in ("E", "matched", "adequate", "p_excess", "p_peak", "p_line", "p_fit", "p_gain", "p_phase", "G", "R", "fwhm_long_mhz")}


def rates(rows, keys=("p_excess", "p_peak", "p_line", "p_fit", "p_gain", "p_phase")):
    out = {}
    for k in keys:
        v = np.array([r[k] for r in rows], float); v = v[np.isfinite(v)]
        if v.size:
            out[k] = dict(n=int(v.size), le_0p05=float(np.mean(v <= 0.05)), le_0p01=float(np.mean(v <= 0.01)), median=float(np.median(v)))
    out["E_median"] = float(np.median([r["E"] for r in rows])); out["adequate_frac"] = float(np.mean([r["adequate"] for r in rows]))
    return out


def main():
    t0 = time.time(); out = dict(note=__doc__)
    out["detector"] = check_detector(); print("detector", json.dumps(out["detector"])[:600], flush=True)
    out["normalization"] = check_normalization(); print("normalization", out["normalization"], flush=True)
    with Pool(4) as pool:
        out["equivalence_05hz_vs_20hz"] = check_equivalence(pool); print("equivalence done", time.time() - t0, flush=True)
        line_power = 2.0 * 5 * float(np.exp(bt.Bend.logS(TH_FLAT[None], np.log(np.array([40 * DF]))))[0, 0]) * DF   # expected E = 3 for a coherent line
        out["null_calibration"] = {}; out["positive_controls"] = dict(line_power=line_power, expected_E_coherent=3.0)
        for sset in ("val", "dev"):
            for name, th in (("flat", TH_FLAT), ("red", TH_RED)):
                rows = pool.map(_null_case, [(sset, th, 5000 + s, 40, None) for s in range(150)])
                out["null_calibration"][f"{sset}_{name}"] = rates(rows); print("null", sset, name, out["null_calibration"][f"{sset}_{name}"], time.time() - t0, flush=True)
        for kind in ("coherent", "diffusing"):
            inj = dict(kind=kind, line_power=line_power, fwhm_hz=0.003)
            rows = pool.map(_null_case, [("val", TH_FLAT, 7000 + s, 40, inj) for s in range(40)])
            out["positive_controls"][kind] = dict(rates(rows), fwhm_long_mhz_median=float(np.nanmedian([r["fwhm_long_mhz"] for r in rows])),
                                                  matched_frac=float(np.mean([r["matched"] for r in rows])))
            print("positive", kind, out["positive_controls"][kind], flush=True)
    out["seconds"] = time.time() - t0
    bt.jdump(out, os.path.join(bt.HERE, "checks.json"))


if __name__ == "__main__":
    main()
