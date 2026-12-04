"""Test A report: isolated parcels (zero dynamic coupling; reference or native-mean constant input) against the paired T13 native
records, by IC and window. Regional ratios iso/native of the physical receiver-rate band powers (0.5-ms Hann periodograms), the
gamma-envelope band powers (1 ms), the BOLD primary-band power, and carrier/locking/rate summaries. Regions and windows are not
independent replicates; two ICs establish no generality."""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_fc_score_saved as fs

OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_iso"); Q2 = os.path.join(rc.NOTES, "2026-10-21_klaus_q2")
BANDS = ("0-0.01", "0.01-0.1", "0.1-1", "1-5"); ICS = (1401, 1402)


def load(path):
    side = json.load(open(path[:-4] + ".json"))
    if fs.sha(path) != side["npz_sha256"]:
        raise RuntimeError(f"record hash changed: {path}")
    return np.load(path), side["meta"]["case"]


def q(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return dict(median=float(np.median(x)), q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75)), min=float(x.min()), max=float(x.max()), n=int(x.size)) if x.size else None


def summary(a, w):
    cs = a["carrier_status"][w] == 0; P = a["power"][2, w, 0]; fl = a["flag"][2, w, 0]
    return dict(rate_band_median={b: float(np.median(a["bandpow"][w, 0, i])) for i, b in enumerate(BANDS)}, env_band_median={b: float(np.median(a["env_bandpow"][w, i])) for i, b in enumerate(BANDS)},
                env_mean_median=float(np.median(a["env_mean"][w])), bold_power_median=float(np.median(P[~fl])) if (~fl).any() else None, bold_resolved=int((~fl).sum()),
                carrier_hz_median=float(np.median(a["f_cross"][w][cs])) if cs.any() else None, carrier_hz_range=[float(a["f_cross"][w][cs].min()), float(a["f_cross"][w][cs].max())] if cs.any() else None, carrier_assessed=int(cs.sum()),
                kuramoto_all=(None if a["kuramoto"][w][0] < 0 else float(a["kuramoto"][w][0])), kuramoto_valid_subset=float(a["kuramoto"][w][1]), phase_valid_nodes=int(a["phase_valid"][w].sum()),
                rate_mean_median=float(np.median(a["rate_window"][w, :, 0])), rate_rms_median=float(np.median(a["rate_window"][w, :, 1])), physical_ok=int(a["physical_ok"].sum()))


def main():
    out = dict(records={}, contrasts={})
    for ic in ICS:
        zn, cn = load(os.path.join(Q2, "records", f"s3b_q2native_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz"))
        out["records"][f"native_ic{ic}"] = [summary(zn, w) for w in range(2)]
        for mode in ("ref", "mean"):
            p = os.path.join(OUT, "records", f"s3b_q2iso{mode}_a1_b-1.5_ell0_ic{ic}_dt0.25ms.npz")
            if not os.path.exists(p):
                continue
            za, ca = load(p); out["records"][f"iso{mode}_ic{ic}"] = [summary(za, w) for w in range(2)]; rows = []
            for w in range(2):
                fl = za["flag"][2, w, 0] | zn["flag"][2, w, 0]
                rows.append(dict(window=ca["windows"][w], log10_rate_ratio={b: q(np.log10(za["bandpow"][w, 0, i] / zn["bandpow"][w, 0, i])) for i, b in enumerate(BANDS)},
                                 log10_env_ratio={b: q(np.log10(za["env_bandpow"][w, i] / zn["env_bandpow"][w, i])) for i, b in enumerate(BANDS)},
                                 log10_bold_ratio=q(np.log10(za["power"][2, w, 0][~fl] / zn["power"][2, w, 0][~fl])), bold_flagged_either=int(fl.sum()),
                                 regions_rate_slow_below_10pct=int(np.sum(za["bandpow"][w, 0, 1] < 0.1 * zn["bandpow"][w, 0, 1])),
                                 regions_rate_slow_below_1pct=int(np.sum(za["bandpow"][w, 0, 1] < 0.01 * zn["bandpow"][w, 0, 1]))))
            out["contrasts"][f"iso{mode}_vs_native_ic{ic}"] = rows
    with open(os.path.join(OUT, "report.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    L = ["# Test A: isolated parcels against the T13 native records", "", "Median over regions of log10(isolated / native), with the interquartile range; window 1 = [400, 1400) s, window 2 = [1400, 2400) s. Isolated powers near 1e-28 are numerical residuals: the ratios are not resolved physical attenuation factors.", "",
         "| Contrast | Window | Rate 0.01–0.1 Hz | Rate 0.1–1 Hz | Envelope 0.01–0.1 Hz | BOLD power (resolved in both) | Regions below 1% of native slow rate power (comparison threshold) |", "|---|---|---|---|---|---|---|"]
    f = lambda d: f"{d['median']:+.2f} [{d['q1']:+.2f}, {d['q3']:+.2f}]" if d else "n/a"
    for k, rows in out["contrasts"].items():
        for w, r in enumerate(rows):
            L.append(f"| {k} | {w + 1} | {f(r['log10_rate_ratio']['0.01-0.1'])} | {f(r['log10_rate_ratio']['0.1-1'])} | {f(r['log10_env_ratio']['0.01-0.1'])} | {f(r['log10_bold_ratio'])} | {r['regions_rate_slow_below_1pct']}/82 |")
    L += ["", "| Record | Window | Rate slow power (median) | Carrier Hz, regional median [range] (assessed) | Kuramoto: all nodes; valid subset (nodes) | Rate mean / rms (medians) | Envelope mean (median) |", "|---|---|---|---|---|---|---|"]
    for k, rows in out["records"].items():
        for w, r in enumerate(rows):
            L.append(f"| {k} | {w + 1} | {r['rate_band_median']['0.01-0.1']:.3g} | {r['carrier_hz_median']:.2f} [{r['carrier_hz_range'][0]:.3f}, {r['carrier_hz_range'][1]:.3f}] ({r['carrier_assessed']}) | {'unavailable' if r['kuramoto_all'] is None else format(r['kuramoto_all'], '.3f')}; {r['kuramoto_valid_subset']:.3f} ({r['phase_valid_nodes']}) | {r['rate_mean_median']:.4g} / {r['rate_rms_median']:.4g} | {r['env_mean_median']:.4g} |")
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
