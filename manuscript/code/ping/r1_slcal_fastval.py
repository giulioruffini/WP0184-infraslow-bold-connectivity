"""Approximate production fast-regime checks of the four SL records from saved data (Kaiti 8fcb10d, 9d0ddf7): approximate
counterparts of the r1_slcal.pilot calibration estimators in the production windows. No trajectory is integrated. Sharing carrier_stats
does not make these pipelines identical to the pilot's.

SL+: regional carrier frequency and time-averaged Kuramoto magnitude on the fixed target mask (r1_slcal.carrier_stats, windows trimmed by
2 s as in the pilot), from a = g1 z exp(-i 2 pi F0 t) built directly from the saved 1-ms trajectory. The pilot formed a by FIR
demodulation of the 0.25-ms rate r1 = r* + 2 Re(g1 z); the direct form omits that FIR and is not shown to equal the pilot's demodulate. Rate RMS from the production record (rate_window, 0.25 ms). SL-: rate RMS as above and the 25-60 Hz fraction of
raw-rate variance from r1_q2fast.fast_spectra on r1 rebuilt from the 1-ms trajectory (the production record keeps no 25-60 Hz raw-rate
band power). The 1-ms RMS agrees with the 0.25-ms record RMS, which is not a band-power equivalence test; the 250-500 Hz share of the
1-ms Welch spectrum is reported for information only and cannot bound content above the 500-Hz Nyquist frequency or aliasing already
folded into the 1-ms samples. Objective parts use the calibration scales (SCALE_F, SCALE_K, SCALE_RMS, SCALE_BF)."""
import json, os, sys, time
import numpy as np
from scipy.signal import welch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import r1_core as rc, r1_slcal as sl, r1_q2fast as fq, r1_q2natc as qn

OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_slcal"); DT = 1e-3
CAL = json.load(open(os.path.join(OUT, "calibration.json")))
CASES = (("plus", 1402), ("plus", 1401), ("minus", 4101), ("minus", 4102))


def main():
    out = dict(calibration_sha256=rc.sha(os.path.join(OUT, "calibration.json")), driver="r1_slcal_fastval.py", source_sha256=rc.sha(os.path.abspath(__file__)), cases={}); t_start = time.time()
    for branch, real in CASES:
        B = sl.branch_setup(branch); C = B["C"]; tg = sl.load_targets(branch); cid = f"slcal_{branch}_{'ic' if branch == 'plus' else 'seed'}{real}"
        Z = np.load(os.path.join(OUT, "zdata", cid + "_z1ms.npy"), mmap_mode="r"); n = Z.shape[1]; t = sl.T_RET0 + (np.arange(n) + 1) * DT
        R = np.load(os.path.join(OUT, "records", cid + "_X1.npz")); rows = []
        for w, (lo, hi) in enumerate(sl.WIN_ABS):
            mk = (t >= lo) & (t < hi); zz = np.asarray(Z[:, mk]); tt = t[mk]
            rms = R["rate_window"][w, :, 1]; lr = np.log(rms / np.asarray(tg["rate_rms"], float))
            r1 = C["rstar"][:, None] + 2 * np.real(C["g1"][:, None] * zz); rms1 = r1.std(1)
            row = dict(window=[lo, hi], rate_rms_median=float(np.median(rms)), native_rate_rms_median=float(np.median(tg["rate_rms"])), log_rms_rms=float(np.sqrt(np.mean(lr ** 2))),
                       rms_ratio_median=float(np.median(rms / np.asarray(tg["rate_rms"], float))), rms_1ms_vs_record_maxrel=float(np.max(np.abs(rms1 / rms - 1))))
            if branch == "plus":
                a = C["g1"][:, None] * zz * np.exp(-2j * np.pi * qn.F0_HZ * tt)[None, :]; rel = np.asarray(tg["reliable"], bool)
                cs = sl.carrier_stats(a, tt, (lo + 2.0, hi - 2.0), mask=rel); df = cs["f"][rel] - np.asarray(tg["f_target"], float)[rel]
                row.update(freq_rmse=float(np.sqrt(np.mean(df ** 2))), freq_median_diff=float(np.median(df)), freq_max_abs_diff=float(np.max(np.abs(df))), carrier_median=float(np.median(cs["f"][rel])),
                           target_median=float(np.median(np.asarray(tg["f_target"], float)[rel])), n_mask=int(rel.sum()), mask_invalid=int(np.sum(rel & ~cs["valid"])),
                           kuramoto=cs["kuramoto"], kuramoto_reason=cs["kuramoto_reason"], kuramoto_target=tg["kuramoto"], f_vs_record_phase_maxabs=float(np.nanmax(np.abs(cs["f"] - R["f_phase"][w]))))
                row["parts"] = [(row["freq_rmse"] / sl.SCALE_F) ** 2, ((row["kuramoto"] - tg["kuramoto"]) / sl.SCALE_K) ** 2, (row["log_rms_rms"] / sl.SCALE_RMS) ** 2]
            else:
                class _S:
                    maps = dict(raw=r1)
                fsp = fq.fast_spectra(_S, dict(dt=DT, windows=[[0.0, (hi - lo) - DT]]), 1.0, np.eye(r1.shape[0]), dict(rate=lambda i0, i1: r1[:, i0:i1]))
                bf = fsp["bandpow"][0, 0, 2] / fsp["fullpow"][0, 0]; dbf = bf - np.asarray(tg["band_frac_25_60"], float)
                fw, Pw = welch(r1, fs=1.0 / DT, nperseg=rc.steps(fq.WELCH_S, DT), axis=1); tail = Pw[:, fw >= 250.0].sum(1) / Pw.sum(1)
                row.update(band_frac_median=float(np.median(bf)), band_frac_target_median=float(np.median(tg["band_frac_25_60"])), band_frac_rms_diff=float(np.sqrt(np.mean(dbf ** 2))),
                           tail_250_500_max=float(tail.max()))
                row["parts"] = [(row["log_rms_rms"] / sl.SCALE_RMS) ** 2, (row["band_frac_rms_diff"] / sl.SCALE_BF) ** 2]
            row["objective_window"] = float(np.mean(row["parts"])); rows.append(row); del zz, r1
            print(cid, w + 1, {k: v for k, v in row.items() if not isinstance(v, list)}, flush=True)
        out["cases"][cid] = dict(windows=rows, objective=float(np.mean([r["objective_window"] for r in rows])),
                                 pilot_selected=CAL[branch]["selected"]["windows"], pilot_objective=CAL[branch]["selected"]["objective"])
    out["wall_s"] = time.time() - t_start
    json.dump(out, open(os.path.join(OUT, "fastval.json"), "w"), indent=1, default=float); print("wrote fastval.json", out["wall_s"])


if __name__ == "__main__":
    main()
