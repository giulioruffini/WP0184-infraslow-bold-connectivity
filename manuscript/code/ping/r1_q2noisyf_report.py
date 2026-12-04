"""Block M report (notes/2026-10-22_klaus_noisyf; chain release f914dbc; Kaiti's next_blocks.md and noisyf_release_decision.md). Noisy
PING- at the block-4 point, native against high-pass (1 - L4 about the frozen native sender mean) and low-pass (L4), paired seeds 4101
and 4102 (identical regional noise across arms), windows [1000, 2000) and [2000, 3000) s. Per seed and window: regional medians of slow
(0.01-0.1 Hz) power for rate, drive and BOLD and their ratios to native; fast incoming and rate band powers (Welch), including the
high-pass enhancement near the crossover (1-10 Hz); post-step positivity; component BOLD fractions (local, incoming, direct noise) where
closure passes. Signed FC rows are in notes/2026-10-22_klaus_fcpreserve (Block M). No envelope is reported (no declared valid projection),
which does not establish the absence of a carrier."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_fc_score_saved as fs

OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_noisyf"); ARMS = ("native", "hpass", "lpass"); SEEDS = (4101, 4102); FB = ("1-10", "10-25", "25-60", "60-120", "120-200")
cid = lambda arm, sd: f"s3b_q2m{arm}_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms"
med = lambda x: float(np.median(x))
q = lambda x: f"{np.median(x):+.3f} [{np.percentile(x, 25):+.3f}, {np.percentile(x, 75):+.3f}]"


def load(p):
    side = json.load(open(p[:-4] + ".json")); h = side.get("npz_sha256") or json.load(open(os.path.join(OUT, "results", os.path.basename(p)[:-4] + ".json")))["npz_sha256"]
    if fs.sha(p) != h:
        raise RuntimeError(f"hash changed: {p}")
    return np.load(p)


def main():
    out = {}; L = ["# Block M: transmission filtering in noisy PING−", "", "Chain release f914dbc (native pair, frozen sender means, four filtered records). Paired noise: each parcel keeps its own noise path across arms; regional paths are independent. "
         "High-pass and low-pass name the actual transfers (1 − L4 about the frozen mean, and L4; four 5-Hz poles), not pure ISO or gamma selectors. Medians over regions; single realization per seed.", ""]
    for sd in SEEDS:
        Z = {a: load(os.path.join(OUT, "records", cid(a, sd) + ".npz")) for a in ARMS}; R = {a: json.load(open(os.path.join(OUT, "results", cid(a, sd) + ".json"))) for a in ARMS}
        L += [f"## Seed {sd}", "", "| Arm | Win | Rate ISO | Drive ISO | BOLD power | Incoming ISO | Rate ISO ratio | Drive ISO ratio | BOLD ratio | Neg. delivered | Window min | Closure |", "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for a in ARMS:
            z = Z[a]
            for w in range(2):
                n = Z["native"]; rr = z["bandpow"][w, 0, 1] / n["bandpow"][w, 0, 1]; dr = z["bandpow"][w, 3, 1] / n["bandpow"][w, 3, 1]; br = z["power"][2, w, 0] / n["power"][2, w, 0]
                row = dict(rate_iso=med(z["bandpow"][w, 0, 1]), drive_iso=med(z["bandpow"][w, 3, 1]), bold=med(z["power"][2, w, 0]), incoming_iso=med(z["bandpow"][w, 2, 1]), rate_ratio=med(rr), drive_ratio=med(dr), bold_ratio=med(br),
                           neg=int(z["nnegdeliv"][w].sum()), wmin=float(z["sender_delivered_min_window"][w].min()), closure=bool(R[a]["component_bold_closure"]["pass"]))
                out[f"{a}_seed{sd}_w{w + 1}"] = row
                L.append(f"| {a} | {w + 1} | {row['rate_iso']:.3g} | {row['drive_iso']:.3g} | {row['bold']:.3g} | {row['incoming_iso']:.3g} | {row['rate_ratio']:.3f} | {row['drive_ratio']:.3f} | {row['bold_ratio']:.3f} | {row['neg']} | {row['wmin']:.4f} | {row['closure']} |")
        L += ["", "Fast incoming power (Welch, median; 1–10, 10–25, 25–60, 60–120, 120–200 Hz) and rate 25–60-Hz fraction of variance:", ""]
        for a in ARMS:
            z = Z[a]
            for w in range(2):
                fc = np.median(z["fast_bandpow"][w, 2], axis=1); frac = med(z["fast_bandpow"][w, 0, 2] / z["fast_fullpow"][w, 0])
                L.append(f"- {a} w{w + 1}: incoming " + ", ".join(f"{x:.3g}" for x in fc) + f"; rate 25–60 fraction {frac:.3f}")
        L += ["", "High-pass over native, incoming 1–10 Hz (log10, regional median [IQR]): " + "; ".join(f"w{w + 1} {q(np.log10(Z['hpass']['fast_bandpow'][w, 2, 0] / Z['native']['fast_bandpow'][w, 2, 0]))}" for w in range(2)), "",
              "Component BOLD power fractions (local / incoming / noise; cross terms in the remainder), closure-passing records:", ""]
        for a in ARMS:
            if not R[a]["component_bold_closure"]["pass"]:
                L.append(f"- {a}: closure failed; not interpreted"); continue
            F = Z[a]["bold_component_coef"]
            for w in range(2):
                P = [np.sum(np.abs(F[k, w]) ** 2, 1) for k in range(3)]; T = np.sum(np.abs(F[:, w].sum(0)) ** 2, 1)
                L.append(f"- {a} w{w + 1}: local {med(P[0] / T):.3f}, incoming {med(P[1] / T):.3f}, noise {med(P[2] / T):.3f}, cross {med((T - P[0] - P[1] - P[2]) / T):+.3f}")
        L.append("")
    json.dump(out, open(os.path.join(OUT, "report.json"), "w"), indent=1)
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
