"""Beating-block report (notes/2026-10-22_klaus_beat; release ecd6fba; Kaiti's spec e4ab181 and reviews aeb34d4). Per IC and window:
replay identity against the complementary low-pass archive; actual incoming power (raw delivered C = G W y, Welch bands, and the
demodulated 40.3-Hz carrier); receiver ISO powers (resolution-safe s and drive low-pass x = 270 s + sC from the 20-Hz demodulation
outputs in 996-s guarded windows, and the production 1000-s estimates of rate, drive, envelope and BOLD); regime and post-step
positivity; beat-proxy ISO powers and their band cross statistic with s; and the within-region test of the weak quadratic-mixing
scaling, log(ISO_s ratio) against log(product of local and incoming carrier power ratios), rejection over phase control. Signed FC
metrics are in notes/2026-10-22_klaus_fcpreserve (beat rows). Floors are estimated leakage levels, not certified bounds."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_fc_score_saved as fs

OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_beat"); COMP = os.path.join(rc.NOTES, "2026-10-22_klaus_comp", "records"); ARMS = ("lbase", "lallp", "lnotch"); ICS = (1402, 1401)
BANDS = ("1-10", "10-25", "25-60", "60-120", "120-200", "37.3-43.3")


def load(p):
    side = json.load(open(p[:-4] + ".json")); h = side.get("npz_sha256") or json.load(open(os.path.join(os.path.dirname(os.path.dirname(p)), "results", os.path.basename(p)[:-4] + ".json")))["npz_sha256"]
    if fs.sha(p) != h:
        raise RuntimeError(f"hash changed: {p}")
    return np.load(p)


rec = lambda arm, ic: load(os.path.join(OUT, "records", f"s3b_q2b{arm}_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz"))
med = lambda x: float(np.median(x))
q = lambda x: f"{np.median(x):.3g} [{np.percentile(x, 25):.3g}, {np.percentile(x, 75):.3g}]"


def main():
    out = dict(replay={}, rows={}, scaling={}); L = ["# Beating block: carrier rejection and the low-pass ISO residual", "",
         "Release ecd6fba, six records, noise-free PING+ T13 point. Arms: lbase = L4 (replay of the complementary low-pass arm), lallp = L4 A (phase control), lnotch = L4 N² (40.3-Hz carrier rejection). "
         "Windows 1 = [1000, 2000) s, 2 = [2000, 3000) s for production estimates; the 20-Hz demodulation estimates use [1002, 1998) and [2002, 2998) s. Medians over regions [IQR]. Single realizations per IC; IC 1402 primary.", ""]
    for ic in ICS:
        a = rec("lbase", ic); b = load(os.path.join(COMP, f"s3b_q2clpass_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz")); sh = [k for k in b.files if k in a.files]
        diff = [k for k in sh if not (a[k].shape == b[k].shape and np.array_equal(a[k], b[k], equal_nan=True))]
        out["replay"][ic] = dict(shared=len(sh), identical=len(sh) - len(diff), differing=diff, fast_bandpow_first5_identical=bool(np.array_equal(a["fast_bandpow"][:, :, :5], b["fast_bandpow"])),
                                 q_final_first4_identical=bool(np.array_equal(a["q_final"][:, :4], b["q_final"])))
    L += ["## Replay identity", ""] + [f"- IC {ic}: {v['identical']}/{v['shared']} shared archive fields bitwise identical to the complementary low-pass record; differing {v['differing']} (first five Welch bands identical: {v['fast_bandpow_first5_identical']}; first four filter states identical: {v['q_final_first4_identical']})." for ic, v in out["replay"].items()] + [""]
    for ic in ICS:
        Z = {arm: rec(arm, ic) for arm in ARMS}
        L += [f"## IC {ic}" + (" (replication; no changed regime in this block)" if ic == 1401 else " (primary)"), "",
              "| Arm | Win | Incoming C 25–60 Hz | C 37.3–43.3 Hz | C 60–120 Hz | Demod carrier power c | Local carrier a | ISO s (rate) | ISO x (drive) | Prod. rate ISO | Prod. drive ISO | Envelope ISO | BOLD power | s / band floor (min) |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for arm in ARMS:
            z = Z[arm]
            for w in range(2):
                fb = z["fast_bandpow"][w, 2]; row = dict(C_25_60=med(fb[2]), C_carrier=med(fb[5]), C_60_120=med(fb[3]), pc=med(z["beat_pc"][w]), pa=med(z["beat_pa"][w]), iso_s=med(z["beat_iso_s"][w]), iso_x=med(z["beat_iso_x"][w]),
                           prod_rate=med(z["bandpow"][w, 0, 1]), prod_drive=med(z["bandpow"][w, 3, 1]), env=med(z["env_bandpow"][w, 1]), bold=med(z["power"][2, w, 0]), s_over_floor_min=float(np.min(z["beat_iso_s"][w] / z["beat_floor_s_band"][w])))
                out["rows"][f"{arm}_ic{ic}_w{w + 1}"] = row
                L.append(f"| {arm} | {w + 1} | " + " | ".join(f"{row[k]:.3g}" for k in ("C_25_60", "C_carrier", "C_60_120", "pc", "pa", "iso_s", "iso_x", "prod_rate", "prod_drive", "env", "bold", "s_over_floor_min")) + " |")
        L += ["", "Regime and positivity (post-step delivered rate m + y):", ""]
        for arm in ARMS:
            z = Z[arm]; res = json.load(open(os.path.join(OUT, "results", f"s3b_q2b{arm}_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.json")))
            for w in range(2):
                cs = z["carrier_status"][w] == 0
                L.append(f"- {arm} w{w + 1}: carrier {med(z['f_cross'][w][cs]):.3f} Hz ({int(cs.sum())} assessed), carrier range a {z['beat_fa'][w].min():.3f}–{z['beat_fa'][w].max():.3f}, c {z['beat_fc'][w].min():.3f}–{z['beat_fc'][w].max():.3f} Hz; "
                         f"Kuramoto (valid nodes) {float(z['kuramoto'][w][1]):.3f} ({int(z['phase_valid'][w].sum())}); rate mean/RMS {med(z['rate_window'][w, :, 0]):.4f}/{med(z['rate_window'][w, :, 1]):.4f}; "
                         f"negative delivered {int(z['nnegdeliv'][w].sum())}; window minimum {float(z['sender_delivered_min_window'][w].min()):.4f}")
            L.append(f"  - {arm}: onset minimum {float(z['dmin_onset'].min()):.4f}, retained minimum {float(z['sender_delivered_min'].min()):.4f}, negative samples total {res['negative_delivered_rate_samples']['total']}")
        L += ["", "Contrasts, rejection over phase control (regional log10 ratio, median [IQR]):", ""]
        for w in range(2):
            n, c = Z["lnotch"], Z["lallp"]; lr = lambda k: np.log10(n[k][w] / c[k][w])
            d = dict(incoming_25_60=np.log10(n["fast_bandpow"][w, 2, 2] / c["fast_bandpow"][w, 2, 2]), incoming_carrier=lr("beat_pc"), local_carrier=lr("beat_pa"), iso_s=lr("beat_iso_s"), iso_x=lr("beat_iso_x"),
                     beat_proxy_re=lr("beat_iso_rep"), envelope=np.log10(n["env_bandpow"][w, 1] / c["env_bandpow"][w, 1]), bold=np.log10(n["power"][2, w, 0] / c["power"][2, w, 0]))
            L.append(f"- w{w + 1}: " + "; ".join(f"{k} {q(v)}" for k, v in d.items()))
            pred = lr("beat_pa") + lr("beat_pc"); obs = lr("beat_iso_s")
            out["scaling"][f"ic{ic}_w{w + 1}"] = dict(pred_median=med(pred), obs_median=med(obs), slope=float(np.polyfit(pred, obs, 1)[0]), r=float(np.corrcoef(pred, obs)[0, 1]), resid_median=med(obs - pred), resid_iqr=[float(np.percentile(obs - pred, 25)), float(np.percentile(obs - pred, 75))])
            sv = out["scaling"][f"ic{ic}_w{w + 1}"]
            L.append(f"  - quadratic-mixing check: predicted log10 ratio (local × incoming carrier power) {sv['pred_median']:+.2f}, observed ISO_s {sv['obs_median']:+.2f}, residual {sv['resid_median']:+.2f} [{sv['resid_iqr'][0]:+.2f}, {sv['resid_iqr'][1]:+.2f}], across-region slope {sv['slope']:.2f}, r {sv['r']:.2f}")
        L += ["", "Beat proxy p = a conj(c) and receiver ISO s (band cross statistic |∫S_xy| / sqrt(∫S_xx ∫S_yy), 0.01–0.1 Hz):", ""]
        for arm in ARMS:
            z = Z[arm]
            for w in range(2):
                L.append(f"- {arm} w{w + 1}: ISO Re p {med(z['beat_iso_rep'][w]):.3g}, Im p {med(z['beat_iso_imp'][w]):.3g}, +ISO {med(z['beat_iso_ppos'][w]):.3g}, −ISO {med(z['beat_iso_pneg'][w]):.3g}; "
                         f"cross Re p–s {q(z['beat_coh_rep_s'][w])}, Im p–s {q(z['beat_coh_imp_s'][w])}")
        L.append("")
    sens = {f"{arm}_ic{ic}": json.load(open(os.path.join(OUT, "results", f"s3b_q2b{arm}_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.json")))["demod"]["sensitivity"]["max_rel_change"] for ic in ICS for arm in ARMS}
    out["sensitivity"] = sens
    L += ["## Measurement", "", "Alternative stage-B design (stop 7 Hz), maximum relative change on four representative nodes per record (covers a, c, s and the beat proxy; not sC or x):", ""] + [f"- {k}: " + ", ".join(f"{kk} {v:.1e}" for kk, v in d.items()) for k, d in sens.items()]
    L += ["", "The s / band-floor ratios use estimated leakage levels (sampled composite response maxima per Welch band), not certified bounds. Production rate and drive ISO estimates use 1000-s windows, where the rectangular-mean carrier error falls in bins 0–1 below the band; they are compared with s and x directly."]
    json.dump(out, open(os.path.join(OUT, "report.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
