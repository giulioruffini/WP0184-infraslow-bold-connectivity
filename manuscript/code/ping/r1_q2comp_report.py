"""Complementary-transmission block report (notes/2026-10-22_klaus_comp): each filtered arm against native, by IC and window. Receiver
slow powers first (rate, envelope), then drive/incoming, BOLD power, regime descriptors and transmitted fast-band powers, then the exact
drive-FC decomposition (r1_fcdecomp.decompose, delivered F_C = F_X - 270 F_r) and BOLD FC structure. Arms are labeled high-pass and
low-pass (four 5-Hz poles); effects are reported per arm against native, not summed."""
import glob, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_stage3 as s3, r1_fc_score_saved as fs, r1_fcdecomp as fd

OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_comp"); IU = np.triu_indices(82, 1); ARMS = ("native", "hpass", "lpass"); ICS = (1401, 1402)
BANDS = ("0-0.01", "0.01-0.1", "0.1-1", "1-5"); FAST = ("1-10", "10-25", "25-60", "60-120", "120-200")


def load(arm, ic):
    p = os.path.join(OUT, "records", f"s3b_q2c{arm}_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz"); side = json.load(open(p[:-4] + ".json"))
    if fs.sha(p) != side["npz_sha256"]:
        raise RuntimeError(f"hash changed: {p}")
    return np.load(p), side["meta"]["case"]


def q(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return dict(median=float(np.median(x)), q1=float(np.percentile(x, 25)), q3=float(np.percentile(x, 75))) if x.size else None


def per(a, c, W, w):
    cs = a["carrier_status"][w] == 0; B = a["coef"][2, w, 0]; bold_fc = fd.fc_from_cov(fd.cov(B, B, 1.0))[IU]
    R = a["coef"][0, w, 0]; X = a["coef"][1, w, 0]; L = 270.0 * R; scale = float(a["scale"][1, w, 0])
    dec, FCt = fd.decompose(dict(L=L, C=X - L), scale, dict(bold_fc=bold_fc, sc=W[IU]))
    return dict(rate=np.asarray(a["bandpow"][w, 0]), env=np.asarray(a["env_bandpow"][w]), drive=np.asarray(a["bandpow"][w, 3]), incoming=np.asarray(a["bandpow"][w, 2]), bold=np.asarray(a["power"][2, w, 0]),
                bold_flag=np.asarray(a["flag"][2, w, 0]), fastC=np.asarray(a["fast_bandpow"][w, 2]), fastrate=np.asarray(a["fast_bandpow"][w, 0]), bold_fc=bold_fc, drive_fc=FCt[IU], dec=dec,
                summary=dict(carrier_median=float(np.median(a["f_cross"][w][cs])) if cs.any() else None, carrier_assessed=int(cs.sum()), kuramoto_valid=float(a["kuramoto"][w][1]), phase_valid=int(a["phase_valid"][w].sum()),
                             kuramoto_all=None if a["kuramoto"][w][0] < 0 else float(a["kuramoto"][w][0]), rate_rms=float(np.median(a["rate_window"][w, :, 1])), rate_mean=float(np.median(a["rate_window"][w, :, 0])),
                             env_mean=float(np.median(a["env_mean"][w])), physical_ok=int(a["physical_ok"].sum()), neg_delivered=int(a["nnegdeliv"][w].sum()),
                             sender_min=float(np.min(a["sender_delivered_min"])) if "sender_delivered_min" in a.files else None))


def main():
    S = s3.setup(); W = np.asarray(S["net"]["W"], float); out = dict(records={}, contrasts={}); L = ["# Complementary transmission block: high-pass and low-pass against native", "",
         "Four 5-Hz low-pass sections (L4) and their complement (high-pass H = 1 − L4, frozen native sender mean restored). Medians over regions; windows 1 = [1000, 2000) s, 2 = [2000, 3000) s. Records are single realizations; regions and windows are not independent replicates.", ""]
    P = {}
    for ic in ICS:
        for arm in ARMS:
            a, c = load(arm, ic); P[(arm, ic)] = [per(a, c, W, w) for w in range(2)]
    L += ["## Receiver state and slow powers", "", "| IC | Arm | Win | Rate 0.01–0.1 Hz | Envelope 0.01–0.1 Hz | Drive 0.01–0.1 Hz | Incoming 0.01–0.1 Hz | BOLD power | Carrier Hz (n) | Kuramoto valid (n) | Rate RMS | Neg. delivered |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for ic in ICS:
        for arm in ARMS:
            for w, r in enumerate(P[(arm, ic)]):
                s_ = r["summary"]; okb = ~r["bold_flag"]
                L.append(f"| {ic} | {arm} | {w + 1} | {np.median(r['rate'][1]):.3g} | {np.median(r['env'][1]):.3g} | {np.median(r['drive'][1]):.3g} | {np.median(r['incoming'][1]):.3g} | {np.median(r['bold'][okb]) if okb.any() else float('nan'):.3g} ({int(okb.sum())}) | "
                         f"{s_['carrier_median']:.2f} ({s_['carrier_assessed']}) | {s_['kuramoto_valid']:.3f} ({s_['phase_valid']}) | {s_['rate_rms']:.4f} | {s_['neg_delivered']} |")
                out["records"][f"{arm}_ic{ic}_w{w + 1}"] = dict(summary=s_, rate_slow_median=float(np.median(r["rate"][1])), drive_slow_median=float(np.median(r["drive"][1])), incoming_slow_median=float(np.median(r["incoming"][1])),
                                                                fastC_median=np.median(r["fastC"], axis=1).tolist(), dec=r["dec"])
    L += ["", "## Per-region log10 ratios against native (median [IQR])", "", "| IC | Arm | Win | Rate 0.01–0.1 | Rate 0.1–1 | Envelope 0.01–0.1 | Drive 0.01–0.1 | BOLD power (both resolved) |", "|---|---|---|---|---|---|---|---|"]
    f = lambda d: f"{d['median']:+.2f} [{d['q1']:+.2f}, {d['q3']:+.2f}]" if d else "n/a"
    for ic in ICS:
        for arm in ("hpass", "lpass"):
            rows = []
            for w in range(2):
                A = P[(arm, ic)][w]; N = P[("native", ic)][w]; ok = ~A["bold_flag"] & ~N["bold_flag"]
                d = dict(rate_slow=q(np.log10(A["rate"][1] / N["rate"][1])), rate_01_1=q(np.log10(A["rate"][2] / N["rate"][2])), env_slow=q(np.log10(A["env"][1] / N["env"][1])),
                         drive_slow=q(np.log10(A["drive"][1] / N["drive"][1])), bold=q(np.log10(A["bold"][ok] / N["bold"][ok])) if ok.any() else None,
                         bold_fc_vs_native=float(np.corrcoef(A["bold_fc"], N["bold_fc"])[0, 1]), bold_fc_mean_diff=float(A["bold_fc"].mean() - N["bold_fc"].mean()),
                         fastC_ratio_median=np.median(A["fastC"] / N["fastC"], axis=1).tolist())
                rows.append(d); L.append(f"| {ic} | {arm} | {w + 1} | {f(d['rate_slow'])} | {f(d['rate_01_1'])} | {f(d['env_slow'])} | {f(d['drive_slow'])} | {f(d['bold'])} |")
            out["contrasts"][f"{arm}_vs_native_ic{ic}"] = rows
    L += ["", "## Transmitted fast-band power of the incoming term C (Welch, median over regions; 1–10, 10–25, 25–60, 60–120, 120–200 Hz)", ""]
    for ic in ICS:
        for arm in ARMS:
            for w, r in enumerate(P[(arm, ic)]):
                L.append(f"- {ic} {arm} w{w + 1}: " + ", ".join(f"{x:.3g}" for x in np.median(r["fastC"], axis=1)))
    L += ["", "## BOLD and drive FC structure (exact drive decomposition; contributions on the total normalizer)", "",
          "| IC | Arm | Win | BOLD FC mean | r(BOLD FC, SC) | r(BOLD FC, native BOLD FC) | LL proj / r SC | L+C proj / r SC | CC proj / r SC |", "|---|---|---|---|---|---|---|---|---|"]
    for ic in ICS:
        for arm in ARMS:
            for w, r in enumerate(P[(arm, ic)]):
                t = r["dec"]["terms"]; nat = P[("native", ic)][w]["bold_fc"]
                L.append(f"| {ic} | {arm} | {w + 1} | {r['bold_fc'].mean():+.3f} | {np.corrcoef(r['bold_fc'], W[IU])[0, 1]:.3f} | {np.corrcoef(r['bold_fc'], nat)[0, 1]:.3f} | "
                         + " | ".join(f"{t[k]['projection_weight']:+.2f} / {t[k]['pearson_vs_sc']:+.2f}" for k in ("LL", "L+C", "CC")) + " |")
    with open(os.path.join(OUT, "report.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=float)
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
