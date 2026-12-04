"""Read-only comparison of autonomous common-input designs (Kaiti, 66a778f). No integration.

Native PING input of node i: I + beta rho_i + G (W r)_i. Equivalent reference form: par_i = I + beta rho_i + G m k_i with
the centered coupling G W (r - m), k_i = sum_j W_ij, kbar = mean k. Designs at G/G* in {3, 10, 30}, beta/beta_H in {0, 0.8}:
  alpha1 (completed search):  I_i = p0 - G m k_i  (node-specific physical tonic; par_i = p0 + beta rho_i)
  A (alpha = 0):              I(G) = p0 - G m kbar (one shared physical tonic per G)
  B (fixed common input):     I0 = p0 - 3 G* m kbar for every G
For each node, the isolated native equilibrium is continued from p0 in small parameter steps (previous equilibrium as
the guess); the critical pair and the rest of the spectrum are recorded. A continuation failure is recorded and stops
that node's branch; nothing is retuned.

    ../.venv/bin/python calib_input_designs.py <out.json>
"""
import hashlib, json, os, sys, time
import numpy as np
import network82_overnight as ov
import network82_auto as au
from network82_auto import nk

STEP = 1.0


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def continue_to(node, ts, x0, p0, target, cache):
    key = round(float(target), 10)
    if key in cache:
        return cache[key]
    n = max(1, int(np.ceil(abs(target - p0) / STEP))); x = np.array(x0, float); out = None
    try:
        for p in np.linspace(p0, target, n + 1)[1:]:
            x = nk.nf.equilibrium(node, float(p), x)
        md = nk.nf.critical_modes(node, float(target), x)
        out = dict(ok=True, lam_re_per_s=float(md["lam"].real / ts), lam_freq_hz=float(abs(md["lam"].imag) / ts / (2 * np.pi)),
                   rest_per_s=float(md["rest"] / ts), above_hopf=bool(md["lam"].real > 0), rate=float(nk.nodes.nmm1_rate_P2(x)))
    except Exception as e:
        out = dict(ok=False, error=repr(e)[:200])
    cache[key] = out
    return out


def main(path):
    if os.path.exists(path):
        raise SystemExit("refusing to overwrite")
    t0 = time.time()
    R, net0, _, _ = au.setup(ov.GSTAR)
    W = np.asarray(net0["W"]); k = W.sum(1); kbar = float(k.mean()); p0, m = au.PAR, au.M_POOLED
    rho = ov.receptor_map(); node = R["pt"]["node"]; ts = R["ts"]; x0 = R["x0"]
    iso0 = continue_to(node, ts, x0, p0, p0, {})
    cache = {}; out = dict(constants=dict(p0=p0, m=m, Gstar=ov.GSTAR, beta_H=ov.BETA_H, kbar=kbar, k_range=[float(k.min()), float(k.max())],
                                          rho_range=[float(rho.min()), float(rho.max())], isolated_p0=iso0), designs={})
    for design in ("alpha1", "A", "B"):
        for gf in (3.0, 10.0, 30.0):
            G = gf * ov.GSTAR
            for bf in (0.0, 0.8):
                beta = bf * ov.BETA_H
                if design == "alpha1":
                    I = p0 - G * m * k
                elif design == "A":
                    I = np.full(82, p0 - G * m * kbar)
                else:
                    I = np.full(82, p0 - 3 * ov.GSTAR * m * kbar)
                par = I + beta * rho + G * m * k
                nodes = [continue_to(node, ts, x0, p0, float(p), cache) for p in par]
                ok = [x for x in nodes if x["ok"]]
                rec = dict(G_over_Gstar=gf, beta_over_beta_H=bf, G=G,
                           physical_tonic=dict(shared=bool(np.ptp(I) == 0), value=float(I[0]) if np.ptp(I) == 0 else None, range=[float(I.min()), float(I.max())]),
                           physical_input_at_r_eq_m=dict(range=[float((I + beta * rho + G * m * k).min()), float((I + beta * rho + G * m * k).max())]),
                           reference_par=dict(min=float(par.min()), max=float(par.max()), span=float(np.ptp(par)), minus_p0_range=[float((par - p0).min()), float((par - p0).max())]),
                           n_continuation_failures=len(nodes) - len(ok), failures=[dict(node=i, par=float(par[i]), error=x["error"]) for i, x in enumerate(nodes) if not x["ok"]][:5],
                           n_below_hopf=int(sum(not x["above_hopf"] for x in ok)), n_above_hopf=int(sum(x["above_hopf"] for x in ok)),
                           lam_re_per_s=[min(x["lam_re_per_s"] for x in ok), max(x["lam_re_per_s"] for x in ok)] if ok else None,
                           freq_hz=[min(x["lam_freq_hz"] for x in ok), max(x["lam_freq_hz"] for x in ok)] if ok else None,
                           rest_max_per_s=max(x["rest_per_s"] for x in ok) if ok else None,
                           eq_rate=[min(x["rate"] for x in ok), max(x["rate"] for x in ok)] if ok else None)
                out["designs"].setdefault(design, []).append(rec)
    # cost of a later native-PING-only 3-IC exploratory comparison, from the completed search ledger
    lg = json.load(open(os.path.join(au.NOTES, "2026-10-17_klaus_calibration", "search", "calib_batch_log.json")))
    f = [e for e in lg["log"] if e["event"] == "job finished"]
    per = [e["integration_s"] + e["extraction_s"] + e["archive_s"] + e["retire_s"] for e in f]
    n_new = 2 * 3 * 2 * 3   # designs A, B x 3 G x 2 beta x 3 IC
    out["cost_estimate"] = dict(per_record_s_measured=dict(min=min(per), median=float(np.median(per)), max=max(per)), n_records=n_new,
                                processing_h=n_new * float(np.median(per)) / 3600, processing_h_at_max=n_new * max(per) / 3600,
                                elapsed_h_two_workers=n_new * float(np.median(per)) / 3600 / 2, peak_rss_GB=max(e["peak_rss_GB"] for e in f),
                                archive_GB=n_new * 20.43e6 / 1e9, note="native PING, 0.5 ms, 100 + 1000 s, from the 18 completed search records; estimate only")
    out["inputs"] = dict(sc=au.n82.SC_SHA256, labels=au.n82.LABELS_SHA256, map=ov.map_pins(), source_sha256=sha(os.path.abspath(__file__)))
    out["wall_s"] = time.time() - t0
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out["constants"], indent=0)[:600])
    for d, recs in out["designs"].items():
        for r in recs:
            print(f"{d:6s} G={r['G_over_Gstar']:4g}G* b={r['beta_over_beta_H']:.1f} tonic={'shared %.2f' % r['physical_tonic']['value'] if r['physical_tonic']['shared'] else 'node %.1f..%.1f' % tuple(r['physical_tonic']['range'])} "
                  f"par-p0=[{r['reference_par']['minus_p0_range'][0]:+.2f},{r['reference_par']['minus_p0_range'][1]:+.2f}] fail={r['n_continuation_failures']} belowH={r['n_below_hopf']} "
                  f"lamRe=[{r['lam_re_per_s'][0]:+.2f},{r['lam_re_per_s'][1]:+.2f}] f=[{r['freq_hz'][0]:.2f},{r['freq_hz'][1]:.2f}] rest={r['rest_max_per_s']:.1f}")
    print(out["cost_estimate"], out["wall_s"])


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
