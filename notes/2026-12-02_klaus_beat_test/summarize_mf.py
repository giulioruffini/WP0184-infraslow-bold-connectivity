"""Per-case and per-parcel tables for the multifrequency test, partial conjunction and Holm over the 82 family claims."""
import json, os
import numpy as np
import beat_test as bt
from summarize import partial_conjunction, holm, write_csv

COLS = ["parcel", "label", "ic", "eligibility", "inference", "n_local", "n_incoming", "family_size", "family_bins_in_band", "band_coverage",
        "lambda_family", "p_family", "lambda_pair", "p_pair_spectral", "delta_family_minus_pair", "p_delta", "p_fit", "adequate",
        "r2_family_forecast", "p_wave_family", "r2_pair_forecast", "p_wave_pair", "r2_conditional_full", "r2_conditional_finite_mode", "preserved_fraction",
        "dl_pair_forecast_bits", "dl_family_forecast_bits", "dl_conditional_full_bits", "dl_conditional_finite_mode_bits", "rel_amp_spearman", "n_draws"]


def rows_for(sset):
    sc = json.load(open(os.path.join(bt.HERE, sset, "mf_scores.json")))["rows"]; out = []
    for r in sc:
        m = r["mf"] or {}; row = dict(parcel=r["parcel"], label=r["label"], ic=r["ic"])
        if r["primary_status"] == "excluded" or m.get("status") == "excluded":
            row.update(eligibility="excluded", inference="excluded")
        elif r["primary_status"] != "nominated" or m.get("status") == "no_family":
            row.update(eligibility=r["primary_status"] if r["primary_status"] != "nominated" else "no_family", inference="indeterminate")
        else:
            row.update(eligibility="eligible", inference="assessed" if m["adequate"] else "unresolved")
        for k in COLS:
            if k in m:
                row[k] = m[k]
        for k, v in (m.get("dl_bits_vs_aperiodic") or {}).items():
            row[f"dl_{k}_bits"] = v
        out.append(row)
    out.sort(key=lambda r: (r["parcel"], r["ic"])); return out


def q(v):
    v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
    return dict(n=int(v.size)) | ({} if not v.size else dict(q10=float(np.quantile(v, 0.1)), q25=float(np.quantile(v, 0.25)), median=float(np.median(v)),
                                                           q75=float(np.quantile(v, 0.75)), q90=float(np.quantile(v, 0.9)), min=float(v.min()), max=float(v.max())))


def describe(rows):
    el = [r for r in rows if r["eligibility"] == "eligible"]; ass = [r for r in el if r["inference"] == "assessed"]
    seed = {}
    for k in ("p_family", "p_pair_spectral", "p_wave_family", "p_wave_pair"):
        v = np.array([r[k] for r in ass], float); seed[k] = {f"le_{a:g}": int(np.sum(v <= a)) for a in (0.05, 0.01, 0.001)} | dict(n=int(v.size))
    return dict(cases=len(rows), eligible=len(el), assessed=len(ass), unresolved=sum(r["inference"] == "unresolved" for r in rows),
                indeterminate=sum(r["inference"] == "indeterminate" for r in rows), excluded=sum(r["inference"] == "excluded" for r in rows),
                family_size=q([r["family_size"] for r in el]), family_bins_in_band=q([r["family_bins_in_band"] for r in el]), band_coverage=q([r["band_coverage"] for r in el]),
                lambda_family=q([r["lambda_family"] for r in ass]), lambda_pair=q([r["lambda_pair"] for r in ass]), delta_family_minus_pair=q([r["delta_family_minus_pair"] for r in ass]),
                family_beats_pair=sum(r["delta_family_minus_pair"] > 0 for r in ass), seed_level=seed,
                r2_family_forecast=q([r["r2_family_forecast"] for r in el]), r2_pair_forecast=q([r["r2_pair_forecast"] for r in el]),
                r2_conditional_full=q([r["r2_conditional_full"] for r in el]), r2_conditional_finite_mode=q([r["r2_conditional_finite_mode"] for r in el]),
                preserved_fraction=q([r["preserved_fraction"] for r in el]),
                dl_bits={k: q([r.get(f"dl_{k}_bits") for r in el]) for k in ("pair_forecast", "family_forecast", "conditional_full", "conditional_finite_mode")},
                dl_negative_counts={k: sum((r.get(f"dl_{k}_bits") or 0) < 0 for r in el) for k in ("pair_forecast", "family_forecast", "conditional_full", "conditional_finite_mode")},
                rel_amp_spearman=q([r.get("rel_amp_spearman") for r in el]))


def main():
    out = {}
    for sset in ("dev", "val"):
        if not os.path.exists(os.path.join(bt.HERE, sset, "mf_scores.json")):
            continue
        rows = rows_for(sset); write_csv(rows, os.path.join(bt.HERE, sset, "mf_per_case.csv"), COLS); bt.jdump(rows, os.path.join(bt.HERE, sset, "mf_per_case.json"))
        s = describe(rows)
        if sset == "val":
            ics = bt.SET["records"]["val"]["ics"]; lab = bt.labels(); par = []
            for i in range(82):
                rr = {r["ic"]: r for r in rows if r["parcel"] == i}
                ps = [float(rr[ic]["p_family"]) if rr[ic]["inference"] == "assessed" else 1.0 for ic in ics]
                par.append(dict(parcel=i, label=lab[i], n_eligible=sum(rr[ic]["eligibility"] == "eligible" for ic in ics), n_assessed=sum(rr[ic]["inference"] == "assessed" for ic in ics),
                                pc_family=partial_conjunction(ps), **{f"p_family_ic{ic}": p for ic, p in zip(ics, ps)},
                                **{f"lambda_family_ic{ic}": rr[ic].get("lambda_family") for ic in ics}, **{f"r2_full_ic{ic}": rr[ic].get("r2_conditional_full") for ic in ics}))
            adj, rej = holm([p["pc_family"] for p in par], bt.SET["inference"]["alpha"])
            for k, p in enumerate(par):
                p["holm_family"], p["pass_family"] = float(adj[k]), bool(rej[k])
            cols = ["parcel", "label", "n_eligible", "n_assessed", "pc_family", "holm_family", "pass_family"] + [f"p_family_ic{ic}" for ic in ics] + \
                   [f"lambda_family_ic{ic}" for ic in ics] + [f"r2_full_ic{ic}" for ic in ics]
            write_csv(par, os.path.join(bt.HERE, sset, "mf_per_parcel.csv"), cols); bt.jdump(par, os.path.join(bt.HERE, sset, "mf_per_parcel.json"))
            s["parcel_level"] = dict(claims=82, pass_family=sum(p["pass_family"] for p in par), parcels_with_ge4_assessed=sum(p["n_assessed"] >= 4 for p in par),
                                     min_pc=min(p["pc_family"] for p in par), min_holm=float(adj.min()), named_parcel_25=par[25])
        out[sset] = s
    bt.jdump(out, os.path.join(bt.HERE, "summary_mf.json"))
    print(json.dumps(out, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
