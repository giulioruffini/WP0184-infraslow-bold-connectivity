"""SL surrogate report (notes/2026-10-22_klaus_slcal; release c8cf0b4 continued at the I/O repair). Calibrated signed-amplitude SL
surrogates against the native PING record of the same IC or seed (PING+: Block N native; PING-: Block M native), windows [1000, 2000)
and [2000, 3000) s. Per readout (X1 first-order drive, X2_local, X2_reconstructed counterfactual, squared envelope) and window: BOLD
ISO-band power ratio to native (regional median), signed BOLD FC metrics against native (pattern r, RMSE, mean, r with SC; one node mask
per comparison, r1_fcpreserve conventions), the test's window reproducibility, and the physical-range flags. Calibration rows used the
IC1402 / seed4101 realization (window 1 only for the targets); the other realization is held out. Physical interpretation follows the
flags: a negative r1 makes X1 a mathematical surrogate observation; a negative r2 excludes X2's physical-rate interpretation."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_stage3 as s3, r1_fcpreserve as fp

OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_slcal")
NAT = dict(plus=lambda r: os.path.join(rc.NOTES, "2026-10-22_klaus_natc", "records", f"s3b_q2nnative_a1_b-1.5_ell0.45_ic{r}_dt0.25ms.npz"),
           minus=lambda r: os.path.join(rc.NOTES, "2026-10-22_klaus_noisyf", "records", f"s3b_q2mnative_a1_b0.5_ell0.6_c100_seed{r}_dt0.25ms.npz"))
CASES = (("plus", 1402), ("plus", 1401), ("minus", 4101), ("minus", 4102)); READ = ("X1", "X2_local", "X2_reconstructed", "envelope"); OBS = ("rate", "drive", "BOLD")


def fc_of(coef, w, k=2):
    return fp.fc_full(coef[k, w, 0])


def main():
    W = np.asarray(s3.setup()["net"]["W"], float); out = {}; L = ["# Calibrated signed-amplitude SL surrogates against native PING", "",
         "Release c8cf0b4 (calibration) continued at the I/O repair. SL+ kappa = 0.0221 (G = 7.16), common offset −0.0047 Hz; SL− kappa = 1 (G = 427.9). Readouts on one trajectory per realization: X1 = first-order drive, X2_local = second-order local rate with the actual first-order input, "
         "X2_reconstructed = second-order rate and reconstructed second-order input (counterfactual), envelope = |z|²: a separately normalized phenomenological BOLD (own envelope mean), not a physical rate or source fraction. Metrics against the native PING record of the same IC or seed for rate, drive and BOLD; one row per window. "
         "ISO power ratio: regional median of test over native power, each BOLD under its own normalization; the native-normalization column holds BOLD computed with the native record's normalization. Low-band flags: number of the 82 regions whose ISO estimate carries the inherited low-band flag; a flagged row's power and FC are spectral diagnostics, "
         "not resolved results (a leakage/resolution check from saved data is required before any mechanism reading). Calibrated realizations: IC 1402 and seed 4101; the others are held out. Audit: Kaiti 8fcb10d (notes/2026-10-22_kaiti_sl/results_review.md).", ""]
    fv = json.load(open(os.path.join(OUT, "fastval.json")))["cases"]
    L += ["## Approximate production fast-regime checks (saved data; r1_slcal_fastval.py)", "",
          "| Record | Win | Carrier median (target) | Freq RMSE (Hz) | Kuramoto (target) | Rate RMS (native) | 25–60 Hz fraction (target) | Objective (pilot) |", "|---|---|---|---|---|---|---|---|"]
    for cid, v in fv.items():
        for w, r in enumerate(v["windows"]):
            car = f"{r['carrier_median']:.3f} ({r['target_median']:.3f})" if "carrier_median" in r else "—"
            L.append(f"| {cid} | {w + 1} | {car} | {(f"{r['freq_rmse']:.4f}" if 'freq_rmse' in r else '—')} | " + (f"{r['kuramoto']:.3f} ({r['kuramoto_target']:.3f})" if "kuramoto" in r else "—") + f" | {r['rate_rms_median']:.3f} ({r['native_rate_rms_median']:.3f}) | "
                     + (f"{r['band_frac_median']:.3f} ({r['band_frac_target_median']:.3f})" if "band_frac_median" in r else "—") + f" | {r['objective_window']:.3f} ({v['pilot_objective']:.3f}) |")
    L += ["", "SL+ rate RMS is high by 14% as the median regional RMS ratio and by 16% as the ratio of regional medians (0.276/0.238); the log-RMS term dominates the objective. SL− rate RMS is low by 7% (median regional ratio). Case-mean objectives differ from the selected pilots by at most 0.86%. "
          "These are approximate counterparts of the calibration estimators: SL+ carrier statistics use g1 z exp(−i2πF0t) built directly from the saved 1-ms trajectory, which omits the calibration FIR and is not shown to equal the pilot's demodulate (its frequencies agree with the record's own phase estimates to 0.006 Hz); "
          "SL− band fractions use r1 rebuilt at 1 ms. RMS agreement with the 0.25-ms record (1e-5) is not a band-power equivalence test, and the 250–500 Hz share (< 1e-4) cannot bound content above Nyquist or folded aliasing. Frequency and synchrony numbers carry this qualification.", "",
          "Scope (Kaiti 8fcb10d): SL− paired BOLD agreement rests on shared noise paths (direct-noise coefficients match native to 7e-15); the test's own window-to-window FC r is 0.09–0.10 and cross-seed X1 BOLD FC r is 0.114 and 0.071, so paired agreement does not establish cross-realization fidelity or a causal noise fraction. SL− rate ISO power is only 0.69–0.72 (X1) and 0.78 (X2_local) of native. "
          "All SL+ X1 rate, drive and BOLD rows are low-band flagged in every region and window: they are diagnostics, not evidence of absent ISO or of anticorrelation. X2 rows are unflagged and recover neither native power nor pattern. These are calibrated signed-amplitude surrogates; negative reconstructed rates exclude a physical firing-rate reading.", ""]
    for branch, real in CASES:
        cid = f"slcal_{branch}_{'ic' if branch == 'plus' else 'seed'}{real}"; rp = os.path.join(OUT, "results", cid + ".json")
        if not os.path.exists(rp):
            L.append(f"- {cid}: no result"); continue
        res = json.load(open(rp)); nat = np.load(NAT[branch](real))
        L += [f"## {'SL+' if branch == 'plus' else 'SL−'} {'IC' if branch == 'plus' else 'seed'} {real}" + (" (calibration realization)" if real in (1402, 4101) else " (held out)"), "",
              f"Status {res['status']}; physical: r1 negative samples {res['physical']['r1_negative']} (min {res['physical']['r1_min']:.3f}), r2 negative {res['physical']['r2_negative']} (min {res['physical']['r2_min']:.3f}); {res.get('physical_interpretation')}", "",
              "| Readout | Observable | Win | ISO power ratio | BOLD ratio, native normalization | Low-band flags | Pattern r vs native | RMSE | Mean FC | r(FC, SC) | Native r(FC, SC) | Test w1–w2 r |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for rd in READ:
            if rd == "X1":
                z = np.load(os.path.join(rc.ROOT, res["archive"])); coef = z["coef"][:, :, 0]; pw = z["power"][:, :, 0]; fl = z["flag"][:, :, 0]
                zl = np.load(os.path.join(rc.ROOT, res["light"]["X1_light"]["file"]))
            else:
                zl = z = np.load(os.path.join(rc.ROOT, res["light"][rd]["file"])); coef = z["coef"][:, :, 0]; pw = z["power"]; fl = z["flag"]
            for k in ((2,) if rd == "envelope" else (0, 1, 2)):
                Ft = [fp.fc_full(coef[k, w]) for w in range(2)]; Fn = [fp.fc_full(nat["coef"][k, w, 0]) for w in range(2)]; w12 = fp.compare(*Ft[0], *Ft[1], W)["r_native"]
                for w in range(2):
                    cmp_ = fp.compare(*Ft[w], *Fn[w], W); natc = fp.compare(*Fn[w], *Fn[w], W); ratio = float(np.median(pw[k, w] / nat["power"][k, w, 0]))
                    cn = float(np.median(zl["cn_power"][w] / nat["power"][2, w, 0])) if (k == 2 and zl is not None and rd != "envelope") else None
                    nfl = int(fl[k, w].sum())
                    row = dict(power_ratio=ratio, common_norm_bold_ratio=cn, flags=nfl, r_native=cmp_["r_native"], rmse=cmp_["rmse_native"], mean=cmp_["fc_mean"], r_sc=cmp_["r_sc"], native_r_sc=natc["r_sc"],
                               test_w12=w12, edge_sd=cmp_["edge_sd"], nodes=cmp_["nodes"], diagnostic_only=bool(nfl > 0), phenomenological=(rd == "envelope"))
                    out[f"{cid}_{rd}_{OBS[k]}_w{w + 1}"] = row; g = lambda x: "—" if x is None else f"{x:+.2f}"
                    L.append(f"| {rd} | {OBS[k]} | {w + 1} | {ratio:.3g}{' (diagnostic)' if nfl else ''}{' (own normalization)' if rd == 'envelope' else ''} | {'—' if cn is None else f'{cn:.3g}'} | {nfl}/82 | {g(row['r_native'])} | {row['rmse']:.3f} | {row['mean']:+.3f} | {g(row['r_sc'])} | {g(row['native_r_sc'])} | {g(w12)} |")
        L.append("")
    json.dump(out, open(os.path.join(OUT, "report.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
