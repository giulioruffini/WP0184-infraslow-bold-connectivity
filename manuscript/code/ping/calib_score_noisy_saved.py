"""Score saved noisy NMM1 full-PING records against the HCP target (Kaiti, 0797659): pilot82 G* and G_hi at sigma0 and
the G_hi noise sweep c = 3, 10, 30, 100, both saved steps (10 and 5 us), path 401. Reads the frozen analysis JSONs only
(no integration, no raw traces). Each step and condition is scored separately: signed band FC from the saved analysis,
target transform atanh(min(max(FC, 0), 1 - 1e-12)) over the 3321 strict upper edges, RMSE/Pearson/Spearman, with the
constant-mean (0.192051) and zero (0.311253) references. Full-drive BOLD is primary; no-direct BOLD is a diagnostic.

    ../.venv/bin/python calib_score_noisy_saved.py <out.json>
"""
import hashlib, json, os, sys, time
import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
TARGET = os.path.join(ROOT, "manuscript/code/data/fc_enigma_hcp/funcMatrix_with_sctx.csv")
SC = os.path.join(ROOT, "manuscript/code/data/sc_enigma82/strucMatrix_with_sctx.csv")
PILOT = os.path.join(ROOT, "notes/2026-10-13_klaus_pilot82"); SWEEP = os.path.join(ROOT, "notes/2026-10-13_klaus_sweep82")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def records():
    out = []
    for g, key in (("Gstar", "NMM1/G*"), ("Ghi", "NMM1/G_hi")):
        for lv in ("coarse", "fine"):
            out.append(dict(cond=f"{g}_c1", G=g, c=1, step=lv, path=os.path.join(PILOT, "runs", f"network82_NMM1_{g}_{lv}_analysis.json"),
                            verdict=(os.path.join(PILOT, "pilot82_batch.json"), key)))
    for c in (3, 10, 30, 100):
        for lv in ("coarse", "fine"):
            out.append(dict(cond=f"Ghi_c{c}", G="Ghi", c=c, step=lv, path=os.path.join(SWEEP, "runs", f"sweep82_NMM1_Ghi_c{c:03d}_{lv}_analysis.json"),
                            verdict=(os.path.join(SWEEP, "sweep82_batch.json"), str(c))))
    return out


def main(path):
    if os.path.exists(path):
        raise SystemExit("refusing to overwrite")
    t0 = time.time(); iu = np.triu_indices(82, 1)
    z = np.loadtxt(TARGET, delimiter=",")[iu]; scv = np.loadtxt(SC, delimiter=",")[iu]
    assert z.size == 3321 and np.isfinite(z).all()
    base = dict(mean_only_rmse=float(z.std()), zero_rmse=float(np.sqrt(np.mean(z * z))))
    rows = []; inputs = {}
    for r in records():
        d = json.load(open(r["path"])); inputs[os.path.relpath(r["path"], ROOT)] = sha(r["path"])
        vb = json.load(open(r["verdict"][0])); inputs[os.path.relpath(r["verdict"][0], ROOT)] = sha(r["verdict"][0])
        sc_ = vb["step_checks"][r["verdict"][1]]
        row = dict(cond=r["cond"], G=r["G"], c=r["c"], step=r["step"], dt_s=d["dt_s"], window_s=d["grid"]["window_s"], n_bins=d["grid"]["n_bins"],
                   step_check=dict(overall=sc_["overall"], power_rel=sc_["power_rel"], fc_abs=sc_["fc_abs"],
                                   low_band_fraction_series=sc_.get("low_band_fraction_series"), normalization_failures=sc_.get("normalization_failures", sc_.get("drive_normalization_failures"))))
        for obs in ("full", "no_direct"):
            B = d["arms"]["PING"]["bold"][obs]
            F = np.array([[np.nan if x is None else x for x in rw] for rw in B["fc"]], float); e = F[iu]
            P = np.array(B["power"], float); low = np.array(B["low_band_fraction"], bool)
            o = dict(role="primary" if obs == "full" else "diagnostic", n_low_band=int(low.sum()), n_nonpositive_power=int((P <= 0).sum()),
                     S_median=float(np.median(np.sqrt(np.maximum(P, 0)))), S_range=[float(np.sqrt(max(P.min(), 0))), float(np.sqrt(P.max()))],
                     n_finite_edges=int(np.isfinite(e).sum()))
            o["eligible"] = bool(o["n_low_band"] == 0 and o["n_nonpositive_power"] == 0 and o["n_finite_edges"] == 3321)
            if o["n_finite_edges"] == 3321:
                if np.any(np.abs(e) > 1 + 1e-10):
                    raise RuntimeError(f"{r['cond']} {r['step']} {obs}: |FC| > 1")
                rc = np.minimum(np.maximum(e, 0.0), 1 - 1e-12); zt = np.arctanh(rc)
                o.update(signed_fc=dict(mean=float(e.mean()), sd=float(e.std()), min=float(e.min()), max=float(e.max()), negative_fraction=float(np.mean(e < 0))),
                         fc_sc_pearson=float(np.corrcoef(e, scv)[0, 1]), transformed_mean=float(zt.mean()), capped=int(np.sum(np.maximum(e, 0) > 1 - 1e-12)),
                         rmse=float(np.sqrt(np.mean((zt - z) ** 2))), pearson=float(np.corrcoef(zt, z)[0, 1]), spearman=float(spearmanr(zt, z).statistic),
                         signed_pearson=float(np.corrcoef(e, z)[0, 1]))
            row[f"bold_{obs}"] = o
        rows.append(row)
    out = dict(task="Kaiti 0797659: score saved noisy NMM1 full-PING records against the HCP target; JSON/FC reading only", path_seed=401,
               target=dict(path=os.path.relpath(TARGET, ROOT), sha256=sha(TARGET), n_edges=3321, **base), sc_sha256=sha(SC), inputs=inputs,
               source_sha256=sha(os.path.abspath(__file__)), records=rows, wall_s=time.time() - t0,
               scope="one noise path per condition; each step scored separately; no averaging over steps; not a calibration")
    json.dump(out, open(path, "w"), indent=1)
    for r in rows:
        b = r["bold_full"]; n = r["bold_no_direct"]
        print(f"{r['cond']:9s} {r['step']:6s} chk={r['step_check']['overall']} low={b['n_low_band']} S={b['S_median']:.2e} fc={b['signed_fc']['mean']:+.4f}/{b['signed_fc']['sd']:.3f} "
              f"fcsc={b['fc_sc_pearson']:+.3f} zmean={b['transformed_mean']:.3f} RMSE={b['rmse']:.4f} r={b['pearson']:+.3f} rho={b['spearman']:+.3f} | nd RMSE={n['rmse']:.4f} r={n['pearson']:+.3f} fcsc={n['fc_sc_pearson']:+.3f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
