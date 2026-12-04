"""Forcing-screen report (notes/2026-10-22_klaus_force; release d3ce103). Primary measurement: the neuronal susceptibility chi = Y_rate /
Y_input at 0.05 Hz per region and window (lock-in on the 5-Hz filtered rate and applied input). Resolution is assessed per region from
the retained coefficients, not from the broad-band flags (Kaiti 9670f53): the Hann coefficient at the forced bin k against the median of
its neighbours k +/- 3..10 in the same record (outside the Hann main lobe), the unforced A-mean bin on its own grid, and the lock-in
residual. A gain is reported for a region only when its line-to-neighbor amplitude contrast exceeds 100 in both windows; this is a
disclosed descriptive screen (Kaiti 77aa8d0), not a significance threshold, false-positive rate or error bound, and the neighbors here
are predominantly numerical background. Single-bin amplitudes and integrated 0.01-0.1-Hz band powers are reported separately. Envelope and BOLD bins are shown as evidence; BOLD also observes the
input directly and is not a neuronal response measure. Native IC 1402 amplitudes at the same bin and grid give the scale comparison."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_fc_score_saved as fs, r1_q2 as q2, r1_q2iso as iso

OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_force"); KB = 40; NEIGH = [KB + s * j for j in range(3, 11) for s in (-1, 1)]; CONTRAST_MIN = 100.0
REC = lambda s: os.path.join(OUT, "records", f"s3b_q2force{s}_a1_b-1.5_ell0_ic1402_dt0.25ms.npz")
NAT = os.path.join(q2.OUT, "records", "s3b_q2native_a1_b-1.5_ell0.45_ic1402_dt0.25ms.npz")


def load(p):
    side = json.load(open(p[:-4] + ".json")); h = side.get("npz_sha256") or json.load(open(os.path.join(os.path.dirname(os.path.dirname(p)), "results", os.path.basename(p)[:-4] + ".json")))["npz_sha256"]
    if fs.sha(p) != h:
        raise RuntimeError(f"hash changed: {p}")
    return np.load(p), json.load(open(p[:-4] + ".json"))


def contrast(F):
    """|F_k| / median |F_neighbours| per region; F (regions, bins)."""
    return np.abs(F[:, KB]) / np.median(np.abs(F[:, NEIGH]), axis=1)


def q(x):
    x = np.asarray(x, float); return f"{np.median(x):.4g} [{np.percentile(x, 25):.4g}, {np.percentile(x, 75):.4g}] (min {x.min():.3g}, max {x.max():.3g})"


def main():
    nat, _ = load(NAT); un, _ = load(os.path.join(iso.OUT, "records", "s3b_q2isomean_a1_b-1.5_ell0_ic1402_dt0.25ms.npz")); out = {}; L = ["# Forcing screen: neuronal susceptibility at 0.05 Hz (IC 1402, isolated A-mean parcels)", "",
         f"Forced bin k = {KB} (0.05 Hz) of the 0.001-Hz primary-band grid; neighbors k ± 3..10. Medians [IQR] over regions. A region's gain is reported when its rate line-to-neighbor amplitude contrast exceeds {CONTRAST_MIN:g} in both windows: a disclosed descriptive screen, not a significance threshold or error bound; the neighbors are predominantly numerical background. "
         "Kaiti's sensitivity check (77aa8d0) finds all 82 regions pass at contrasts 10 to 1e6; the weakest contrast is 9.74e9. The forced line is comparable with native at the same single frequency, but this is not a restoration of the native broadband ISO signal: the integrated band powers are listed separately. BOLD also observes the imposed input directly.", ""]
    G = {}
    for s in ("full", "half"):
        a, side = load(REC(s)); mb = side["meta"]["band_bin"]
        if mb["forced"]["index"] != KB or abs(mb["forced"]["f_hz"] - 0.05) > 1e-12:
            raise RuntimeError("forced bin index differs")
        r = dict(scale=float(side["meta"]["case"]["forcing"]["scale"]), windows=[])
        for w in range(2):
            Fr = a["coef"][0, w, 0]; Fx = a["coef"][1, w, 0]; Fb = a["coef"][2, w, 0]; Fe = a["env_coef"][w]; Fn = nat["coef"][0, w, 0]
            chi = a["chi"][w]; s_r = contrast(Fr)
            r["windows"].append(dict(contrast_rate=s_r, contrast_drive=contrast(Fx), contrast_bold=contrast(Fb), contrast_env=contrast(Fe), chi=chi, unforced_ratio=a["rate_bin_amp_unforced"][w] / a["rate_bin_amp_forced"][w],
                                     lockin_resid_over_amp=a["resid_rate"][w] / np.abs(a["Y_rate"][w]), forced_over_native_bin=np.abs(Fr[:, KB]) / np.abs(Fn[:, KB]),
                                     forced_over_native_neigh=np.abs(Fr[:, KB]) / np.median(np.abs(Fn[:, NEIGH]), axis=1), env_chi=a["Y_env"][w] / a["Y_input"][w],
                                     resid_over_unforced_rms=a["resid_rate"][w] / np.sqrt(un["var"][0, w, 0]), band_ratio_rate=a["power"][0, w, 0] / nat["power"][0, w, 0], band_ratio_bold=a["power"][2, w, 0] / nat["power"][2, w, 0]))
        r["resolved"] = (r["windows"][0]["contrast_rate"] > CONTRAST_MIN) & (r["windows"][1]["contrast_rate"] > CONTRAST_MIN); G[s] = r
        L += [f"## Amplitude scale {r['scale']:g} (A_i = {r['scale']:g} √(2P_i))", "", f"Resolved regions (both windows): {int(r['resolved'].sum())}/82.", ""]
        for w, d in enumerate(r["windows"]):
            ok = r["resolved"]
            L += [f"Window {w + 1}:", "",
                  f"- rate line-to-neighbor amplitude contrast: {q(d['contrast_rate'])}",
                  f"- unforced A-mean bin / forced bin (amplitudes on their own grids): {q(d['unforced_ratio'])}",
                  f"- lock-in residual rms / |Y_rate|: {q(d['lockin_resid_over_amp'])}; |residual rms / unforced filtered-rate rms − 1|: {q(np.abs(d['resid_over_unforced_rms'] - 1))} (carrier content, not a measured ISO-noise floor)",
                  f"- line-to-neighbor contrast, envelope: {q(d['contrast_env'])}; drive: {q(d['contrast_drive'])}; BOLD: {q(d['contrast_bold'])}",
                  f"- |chi| (resolved regions): {q(np.abs(d['chi'][ok]))}; phase deg: {q(np.degrees(np.angle(d['chi'][ok])))}",
                  f"- envelope |Y_env/Y_input| (resolved regions): {q(np.abs(d['env_chi'][ok]))}",
                  f"- single bin: forced rate bin / native IC 1402 rate bin, same grid: {q(d['forced_over_native_bin'])}; / native neighbor median: {q(d['forced_over_native_neigh'])}",
                  f"- integrated 0.01–0.1-Hz band power / native IC 1402: rate {q(d['band_ratio_rate'])}; BOLD {q(d['band_ratio_bold'])}", ""]
    ok = G["full"]["resolved"] & G["half"]["resolved"]; lin = [np.abs(G["full"]["windows"][w]["chi"][ok] / G["half"]["windows"][w]["chi"][ok] - 1) for w in range(2)]
    L += ["## Linearity", "", f"|chi_full / chi_half − 1| over regions resolved at both amplitudes ({int(ok.sum())}): window 1 {q(lin[0])}; window 2 {q(lin[1])}.", ""]
    out = {s: dict(scale=r["scale"], resolved=r["resolved"].tolist(), windows=[{k: (np.abs(v) if np.iscomplexobj(v) else v).tolist() for k, v in d.items()} for d in r["windows"]],
                   chi_phase_deg=[np.degrees(np.angle(d["chi"])).tolist() for d in r["windows"]]) for s, r in G.items()}
    json.dump(dict(rule=dict(bin=KB, neighbours=NEIGH, contrast_min=CONTRAST_MIN), records=out), open(os.path.join(OUT, "report.json"), "w"), indent=1)
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
