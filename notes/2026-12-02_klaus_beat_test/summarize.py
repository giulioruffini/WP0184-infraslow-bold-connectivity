"""Per-case and per-parcel tables, partial-conjunction probabilities and Holm adjustment for the strongest-pair test."""
import csv, json, os
import numpy as np
import beat_test as bt

COLS = ["parcel", "label", "ic", "eligibility", "reasons", "n_local_peaks", "n_incoming_peaks", "f_local_hz", "f_incoming_hz", "delta_hz", "abs_delta_hz",
        "kstar", "f_star_hz", "near_tie", "runner_up_product_ratio", "drift_bins", "drifting", "product_local_max_within_tol", "product_prominence_db",
        "E", "E_alt_over_E", "spectral_rank", "nearest_max_hz", "nearest_max_offset_mhz", "matched", "p_excess", "p_peak", "F_max", "f_F_hz", "p_line",
        "p_fit", "adequate", "inference", "fwhm_short_mhz", "f_L_hz", "G", "p_gain", "R", "p_phase", "fwhm_long_mhz", "n_draws",
        "sec_delta_hz", "sec_kstar", "sec_E", "sec_matched", "sec_p_excess", "sec_p_peak", "sec_p_line", "sec_adequate", "sec_near_tie"]


def case_rows(sset):
    sc = json.load(open(os.path.join(bt.HERE, sset, "scores.json")))["rows"]; out = []
    for r in sc:
        pn = r["primary"]; ps = r["primary_score"] or {}; sn = r["secondary"]; ss = r["secondary_score"] or {}
        row = dict(parcel=r["parcel"], label=r["label"], ic=r["ic"], eligibility=pn["status"], reasons=";".join(pn.get("reasons", [])))
        for k in ("n_local_peaks", "n_incoming_peaks", "f_local_hz", "f_incoming_hz", "delta_hz", "abs_delta_hz", "kstar", "f_star_hz", "near_tie",
                  "runner_up_product_ratio", "drift_bins", "drifting", "product_local_max_within_tol", "product_prominence_db"):
            row[k] = pn.get(k)
        for k in ("E", "E_alt_over_E", "spectral_rank", "nearest_max_hz", "nearest_max_offset_mhz", "matched", "p_excess", "p_peak", "F_max", "f_F_hz", "p_line",
                  "p_fit", "adequate", "fwhm_short_mhz", "f_L_hz", "G", "p_gain", "R", "p_phase", "fwhm_long_mhz", "n_draws"):
            row[k] = ps.get(k)
        if pn["status"] != "nominated":
            row["inference"] = "indeterminate" if pn["status"] != "excluded" else "excluded"
        elif ps.get("status") == "excluded":
            row["inference"] = "excluded"; row["eligibility"] = "excluded"; row["reasons"] = ";".join(ps.get("reasons", []))
        else:
            row["inference"] = "assessed" if ps["adequate"] else "unresolved"
        row.update(sec_delta_hz=sn.get("delta_hz"), sec_kstar=sn.get("kstar"), sec_near_tie=sn.get("near_tie"), sec_E=ss.get("E"), sec_matched=ss.get("matched"),
                   sec_p_excess=ss.get("p_excess"), sec_p_peak=ss.get("p_peak"), sec_p_line=ss.get("p_line"), sec_adequate=ss.get("adequate"))
        out.append(row)
    return out


def seed_p(row, key):
    return float(row[key]) if row["inference"] == "assessed" and row[key] is not None else 1.0


def partial_conjunction(ps, u=4):
    ps = np.sort(np.asarray(ps, float)); n = ps.size
    return float(min(1.0, (n - u + 1) * ps[u - 1]))


def holm(p, alpha):
    p = np.asarray(p, float); m = p.size; order = np.argsort(p, kind="stable"); adj = np.empty(m); run = 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * p[i])); adj[i] = run
    return adj, adj <= alpha


def write_csv(rows, path, cols):
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in cols})


def describe(rows):
    def q(v):
        v = np.array([x for x in v if x is not None and np.isfinite(x)], float)
        return dict(n=int(v.size), **({} if not v.size else dict(min=float(v.min()), q25=float(np.quantile(v, 0.25)), median=float(np.median(v)),
                                                                   q75=float(np.quantile(v, 0.75)), max=float(v.max()))))
    nom = [r for r in rows if r["eligibility"] == "nominated" or r["inference"] in ("assessed", "unresolved")]
    ass = [r for r in rows if r["inference"] == "assessed"]
    cnt = {}
    for r in rows:
        cnt[r["eligibility"]] = cnt.get(r["eligibility"], 0) + 1
    seed = {}
    for key in ("p_excess", "p_peak", "p_line"):
        v = np.array([r[key] for r in ass], float)
        seed[key] = {f"le_{a:g}": int(np.sum(v <= a)) for a in (0.05, 0.01, 0.001)} | dict(n_assessed=int(v.size), expected_at_0p05=0.05 * v.size)
    sec = [r for r in rows if r["sec_E"] is not None]; sec_ad = [r for r in sec if r["sec_adequate"]]
    sec_seed = {}
    for key in ("sec_p_excess", "sec_p_peak", "sec_p_line"):
        v = np.array([r[key] for r in sec_ad], float)
        sec_seed[key] = {f"le_{a:g}": int(np.sum(v <= a)) for a in (0.05, 0.01, 0.001)} | dict(n=int(v.size))
    return dict(cases=len(rows), eligibility_counts=cnt, nominated=len(nom), assessed=len(ass), unresolved=sum(r["inference"] == "unresolved" for r in rows),
                indeterminate=sum(r["inference"] == "indeterminate" for r in rows), excluded=sum(r["inference"] == "excluded" for r in rows),
                near_tie=sum(bool(r["near_tie"]) for r in nom), drifting=sum(bool(r["drifting"]) for r in nom),
                product_local_max_within_tol=sum(bool(r["product_local_max_within_tol"]) for r in nom),
                abs_delta_hz=q([r["abs_delta_hz"] for r in nom]), E_nominated=q([r["E"] for r in nom]), E_assessed=q([r["E"] for r in ass]),
                E_alt_over_E=q([r["E_alt_over_E"] for r in nom]), nearest_max_offset_mhz=q([r["nearest_max_offset_mhz"] for r in nom]),
                matched=sum(bool(r["matched"]) for r in nom), spectral_rank=q([r["spectral_rank"] for r in nom]),
                adequacy=dict(p_fit_below_min=sum((r["p_fit"] is not None and r["p_fit"] < bt.SET["adequacy"]["p_min"]) for r in nom),
                              alt_sensitive=sum((r["E_alt_over_E"] is not None and abs(np.log(r["E_alt_over_E"])) > np.log(bt.SET["adequacy"]["alt_ratio_max"])) for r in nom)),
                seed_level=seed, G=q([r["G"] for r in nom]), R=q([r["R"] for r in nom]), fwhm_long_mhz=q([r["fwhm_long_mhz"] for r in nom if r["matched"]]),
                secondary=dict(scored=len(sec), adequate=len(sec_ad), E=q([r["sec_E"] for r in sec]), matched=sum(bool(r["sec_matched"]) for r in sec),
                               near_tie=sum(bool(r["sec_near_tie"]) for r in sec), seed_level=sec_seed))


def main():
    out = {}
    for sset in ("dev", "val"):
        if not os.path.exists(os.path.join(bt.HERE, sset, "scores.json")):
            continue
        rows = case_rows(sset); rows.sort(key=lambda r: (r["parcel"], r["ic"]))
        write_csv(rows, os.path.join(bt.HERE, sset, "per_case.csv"), COLS); bt.jdump(rows, os.path.join(bt.HERE, sset, "per_case.json"))
        summ = describe(rows)
        if sset == "val":
            lab = bt.labels(); ics = bt.SET["records"]["val"]["ics"]; inf = bt.SET["inference"]; par = []
            for i in range(82):
                rr = {r["ic"]: r for r in rows if r["parcel"] == i}
                pk = [seed_p(rr[ic], "p_peak") for ic in ics]; pl = [seed_p(rr[ic], "p_line") for ic in ics]
                par.append(dict(parcel=i, label=lab[i], n_nominated=sum(rr[ic]["eligibility"] == "nominated" for ic in ics),
                                n_assessed=sum(rr[ic]["inference"] == "assessed" for ic in ics), pc_peak=partial_conjunction(pk), pc_line=partial_conjunction(pl),
                                **{f"p_peak_ic{ic}": p for ic, p in zip(ics, pk)}, **{f"p_line_ic{ic}": p for ic, p in zip(ics, pl)},
                                **{f"E_ic{ic}": rr[ic]["E"] for ic in ics}))
            adj, rej = holm([p["pc_peak"] for p in par] + [p["pc_line"] for p in par], inf["alpha"])
            for k, p in enumerate(par):
                p["holm_peak"], p["pass_peak"] = float(adj[k]), bool(rej[k]); p["holm_line"], p["pass_line"] = float(adj[82 + k]), bool(rej[82 + k])
            cols = ["parcel", "label", "n_nominated", "n_assessed", "pc_peak", "holm_peak", "pass_peak", "pc_line", "holm_line", "pass_line"] + \
                   [f"p_peak_ic{ic}" for ic in ics] + [f"p_line_ic{ic}" for ic in ics] + [f"E_ic{ic}" for ic in ics]
            write_csv(par, os.path.join(bt.HERE, sset, "per_parcel.csv"), cols); bt.jdump(par, os.path.join(bt.HERE, sset, "per_parcel.json"))
            summ["parcel_level"] = dict(claims=164, pass_peak=sum(p["pass_peak"] for p in par), pass_line=sum(p["pass_line"] for p in par),
                                        parcels_with_ge4_assessed=sum(p["n_assessed"] >= 4 for p in par), min_pc_peak=min(p["pc_peak"] for p in par),
                                        min_pc_line=min(p["pc_line"] for p in par), min_holm=float(adj.min()))
        out[sset] = summ
    bt.jdump(out, os.path.join(bt.HERE, "summary.json"))
    flat = []
    for sset, s in out.items():
        flat.append(dict(set=sset, cases=s["cases"], nominated=s["nominated"], assessed=s["assessed"], unresolved=s["unresolved"], indeterminate=s["indeterminate"],
                         excluded=s["excluded"], matched=s["matched"], E_median=s["E_nominated"].get("median"), offset_mhz_median=s["nearest_max_offset_mhz"].get("median"),
                         seed_peak_le_0p05=s["seed_level"]["p_peak"]["le_0.05"], seed_line_le_0p05=s["seed_level"]["p_line"]["le_0.05"],
                         parcels_pass_peak=s.get("parcel_level", {}).get("pass_peak"), parcels_pass_line=s.get("parcel_level", {}).get("pass_line")))
    write_csv(flat, os.path.join(bt.HERE, "summary.csv"), list(flat[0].keys()) if flat else [])
    print(json.dumps(out, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
