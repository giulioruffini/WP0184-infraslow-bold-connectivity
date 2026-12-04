"""PING- noisy-isolation report (notes/2026-10-22_klaus_isominus; release d3ce103). Each isolated record against the coupled native
record of its seed (block 4), per window: medians over regions of slow-band (0.01-0.1 Hz) power ratios for rate, drive and BOLD, the
regime summary (carrier, Kuramoto on valid nodes, rate mean and RMS), and the split of isolated BOLD band power into the linear BOLD of
the local input (270 r + u)/mu - 1 (component 0), of the filtered direct noise xi/mu (component 1) and their cross term, from the
archived component coefficients (which sum to the total). FC metrics are in notes/2026-10-22_klaus_fcpreserve."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_fc_score_saved as fs, r1_fcdecomp as fd, r1_stage3 as s3

OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_isominus"); NAT = os.path.join(rc.NOTES, "2026-10-18_klaus_fit", "block4", "records"); IU = np.triu_indices(82, 1)


def load(p):
    side = json.load(open(p[:-4] + ".json")); h = side.get("npz_sha256") or json.load(open(os.path.join(os.path.dirname(os.path.dirname(p)), "results", os.path.basename(p)[:-4] + ".json")))["npz_sha256"]
    if fs.sha(p) != h:
        raise RuntimeError(f"hash changed: {p}")
    return np.load(p)


def med(x):
    return float(np.median(x))


def summ(a, w):
    cs = a["carrier_status"][w] == 0
    return dict(carrier=float(np.median(a["f_cross"][w][cs])) if cs.any() else None, kuramoto_valid=float(a["kuramoto"][w][1]), phase_valid=int(a["phase_valid"][w].sum()), rate_mean=med(a["rate_window"][w, :, 0]), rate_rms=med(a["rate_window"][w, :, 1]))


def main():
    W = np.asarray(s3.setup()["net"]["W"], float); out = {}
    L = ["# PING− noisy isolation against the coupled native records (block 4, seeds 4101/4102)", "",
         "Medians over regions; windows 1 = [100, 1100) s, 2 = [1100, 2100) s. Power ratios isolated/native in the 0.01–0.1-Hz band. BOLD split: fractions of isolated BOLD band power from the local-input component (270 r + u)/μ − 1, the direct-noise component ξ/μ and twice their cross term (they sum to 1 per region, not necessarily after separate medians). These are observation-power terms on isolated noisy trajectories, not independent causes and not a decomposition of native BOLD. "
         "Noise is paired: each region keeps its own realization across conditions, independent across parcels. Kuramoto order uses only the phase-valid nodes, counted for both conditions. Single realizations. FC metrics: notes/2026-10-22_klaus_fcpreserve/report.md.", "",
         "| Seed | Input | Win | Rate ratio | Drive ratio | BOLD ratio | Local / noise / cross | r(FC_local, SC) | r(FC_noise, SC) | Carrier Hz iso/nat | Kuramoto iso/nat (valid nodes) | Rate mean iso/nat |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for sd in (4101, 4102):
        n = load(os.path.join(NAT, f"s3b_noisy_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms.npz"))
        for m in ("ref", "mean"):
            a = load(os.path.join(OUT, "records", f"s3b_q2isominus{m}_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms.npz"))
            for w in range(2):
                rat = [med(a["power"][k, w, 0] / n["power"][k, w, 0]) for k in range(3)]
                F0 = a["bold_component_coef"][0, w]; F1 = a["bold_component_coef"][1, w]; p0 = np.sum(np.abs(F0) ** 2, 1); p1 = np.sum(np.abs(F1) ** 2, 1); pc = 2 * np.real(np.sum(F0 * F1.conj(), 1)); pt = p0 + p1 + pc
                fr = [med(p0 / pt), med(p1 / pt), med(pc / pt)]
                rsc = [fd.pear(fd.fc_from_cov(fd.cov(F, F, 1.0))[IU], W[IU]) for F in (F0, F1)]
                si, sn = summ(a, w), summ(n, w); fmt = lambda x: "—" if x is None else f"{x:.2f}"
                L.append(f"| {sd} | {m} | {w + 1} | {rat[0]:.3f} | {rat[1]:.3f} | {rat[2]:.3f} | {fr[0]:.3f} / {fr[1]:.3f} / {fr[2]:+.3f} | {rsc[0]:+.2f} | {rsc[1]:+.2f} | {fmt(si['carrier'])}/{fmt(sn['carrier'])} | "
                         f"{si['kuramoto_valid']:.3f}/{sn['kuramoto_valid']:.3f} ({si['phase_valid']}/{sn['phase_valid']}) | {si['rate_mean']:.4f}/{sn['rate_mean']:.4f} |")
                out[f"{m}_seed{sd}_w{w + 1}"] = dict(power_ratio=dict(zip(("rate", "drive", "BOLD"), rat)), bold_split=dict(zip(("local", "noise", "cross"), fr)), r_sc_local=rsc[0], r_sc_noise=rsc[1], iso=si, native=sn)
    br = [v["power_ratio"]["BOLD"] for v in out.values()]
    L += ["", f"BOLD band-power reduction on isolation: {100 * (1 - max(br)):.0f}–{100 * (1 - min(br)):.0f}% across seed, input and window (regional medians). In these comparisons removing coupling eliminates the observed FC–SC alignment (native 0.29–0.33, isolated ≈ 0); paired FC-pattern similarity remains high (fcpreserve). This does not assign a causal fraction of FC to noise."]
    json.dump(out, open(os.path.join(OUT, "report.json"), "w"), indent=1)
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
