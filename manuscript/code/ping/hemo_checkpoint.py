"""Four-case hemodynamic checkpoint (specification notes/2026-10-12_kaiti_hemodynamics, adce113).

Inputs: the four accepted synaptic drives (budget.json, 6c4ddf2 / b6b43d0), reconstructed from the hashed
neural caches and the replayed, 5-Hz-filtered direct input; cached locally with hashes. Every arm passes
through nonlinear Balloon-Windkessel (RK4, 1 ms, piecewise-linear input) and its exact linearization,
starting at rest at cache time 100 s; [200, 1100) is scored (900000 samples, 82 bins). Checks: RK4 at
0.5 ms on the same interpolant, constant-input-equilibrium initialization, neurotwin sequential
compatibility. Results: notes/2026-10-12_klaus_hemodynamics/hemodynamics.json (strict JSON).

All results concern 5-Hz-filtered inputs on the 1-ms grid; no TR sampling or GSR.

    ../.venv/bin/python hemo_checkpoint.py
"""
import json, os, platform, resource, time
import numpy as np
import numba, scipy
import noise_compare as nc, noise_ensemble as ne, synaptic_drive as sd, hemodynamics as hd
from noise_refine import sha, SOURCES

OUT = os.path.join(nc.HERE, "..", "..", "..", "notes", "2026-10-12_klaus_hemodynamics")
DT = 1e-3
N_REC, I0, I1 = 1_000_000, 100_000, 1_000_000           # half-open record; scoring window [200, 1100) s
FAIL = "FAILED: nonpositive or nonfinite normalization mean; not computed"


def reconstruct(name, regime):
    """Arm drives R = M r (per s), tonic b and filtered direct input N on the cached 1-ms grid."""
    pt = nc.setup_point(name, regime, ne.PAR[regime]); ts = pt["ts"]; per_s = 1.0 / ts
    tag = f"{name}_{regime}_s{sd.MULT}_seed{sd.SEED}"
    budget = json.load(open(os.path.join(sd.OUT, "budget.json")))["cases"][tag]
    meta = {k: budget["cache"][k] for k in ("path", "sha256", "bytes")}
    M, b, d = sd.drive_constants(pt)
    incs, dtn, streams = sd.increment_source(name, regime, nc.DT[name])
    steps = lambda x_s: int(round(x_s / ts / dtn))
    nburn, nret, every = steps(ne.BURN_S), steps(ne.T_S), steps(ne.STORE_S)
    t_expect = (nburn + every * np.arange(nret // every + 1)) * dtn * ts
    C, _ = sd.load_cache(meta, nret // every + 1, t_expect, fixed=(regime == "fixed"))   # fails before replay
    N, coef = sd.filtered_direct(incs, dtn, ts, d, MULT_SIGMA(name), nburn, nret, every)
    F = {k[2:]: C[k] for k in C if k.startswith("f_")}
    req = pt["r_eq"]
    rates = {"PING": F["PING"], "SL1": F["SL1"], "SL2": F["SL2"], "SL1+stable": F["SL1"] + F["stable"],
             "SL2+stable": F["SL2"] + F["stable"]}
    if regime == "fixed":
        rates["linear"] = req + F["linear"]; rates["linear_nlobs"] = F["linear_nlobs"]
    R = {k: M * v * per_s for k, v in rates.items()}
    X0 = M * req * per_s + b
    # consistency with the audited budget on its own 1000-s record
    vX = nc.band_variance((R["PING"] + b + N)[:-1], ne.STORE_S)
    recon_rel = abs(vX - budget["arms"]["PING"]["band_var_X_per_s2"]) / budget["arms"]["PING"]["band_var_X_per_s2"]
    if recon_rel > 1e-12:
        raise ValueError(f"reconstructed drive differs from budget.json ({recon_rel})")
    os.makedirs(ne.CACHE, exist_ok=True)
    path = os.path.join(ne.CACHE, f"hemo_inputs_{tag}.npz")
    np.savez(path, t=C["t"], N=N, b=b, X0=X0, **{"R_" + k: v for k, v in R.items()})
    info = dict(tag=tag, model=name, regime=regime, M=M, b_per_s=b, d=d, X0_per_s=X0, neural_cache=meta, streams=streams,
                dt_native=dtn, dt_s=dtn * ts, direct_filter=dict(coefficients=coef.tolist(), cutoff_hz=nc.AA_CUTOFF_HZ, initial_state="zero"),
                reconstruction_vs_budget_rel=recon_rel,
                input_cache=dict(path=os.path.relpath(path, nc.HERE), sha256=sha(path), bytes=os.path.getsize(path)),
                t_first_s=float(C["t"][0]), t_last_s=float(C["t"][-1]))
    return R, b, N, X0, info


def MULT_SIGMA(name):
    return sd.MULT * nc.SIGMA0[name]


def mean_record(x):
    return sd.mean_ok(x[:N_REC])


def win(x):
    return x[I0:I1]


def bv(x):
    return nc.band_variance(win(x), DT)


def pairs(P, A):
    return sd.pair_metrics(win(P), win(A))


def hemo(u):
    """Nonlinear (rest start, 1 ms), nonlinear 0.5 ms, nonlinear from constant-input equilibrium, linear exact
    (rest and linear equilibrium), linear exact at 0.5 ms on the same interpolant."""
    w = u - 1
    r1 = hd.nonlinear_rk4(u, DT)
    r2 = hd.nonlinear_rk4(u, DT, sub=2)
    try:
        y0 = hd.equilibrium(u[0]); req = hd.nonlinear_rk4(u, DT, y0=y0); eq_state = y0.tolist()
    except ValueError as e:
        req, eq_state = dict(y=None, status=f"equilibrium invalid: {e}"), None
    yl = hd.linear_exact(w, DT)
    whalf = np.empty(2 * w.size - 1); whalf[0::2] = w; whalf[1::2] = (w[:-1] + w[1:]) / 2
    yl2 = hd.linear_exact(whalf, DT / 2)[0::2]
    yl_eq = hd.linear_exact(w, DT, x0=hd.linear_equilibrium(u[0]))
    return dict(y=r1["y"], y_half=r2["y"], y_eq=req["y"], yL=yl, yL_half=yl2, yL_eq=yl_eq,
                status=dict(rest=r1["status"], half=r2["status"], equilibrium=req["status"]),
                failed_interval=r1["failed_interval"], state_min=r1["state_min"], state_max=r1["state_max"],
                equilibrium_initial_state=eq_state)


def rel(a, b):
    return abs(a - b) / abs(b) if b != 0 else None


def run_case(name, regime):
    R, b, N, X0, info = reconstruct(name, regime)
    res = dict(info=info, arms={}, sensitivity_rate_only={}, sensitivity_X0={}, paired={}, checks={})
    H = {}
    for k, Rk in R.items():
        X = Rk + b + N
        mu = mean_record(X)
        if mu is None:
            res["arms"][k] = dict(failure=FAIL); continue
        u = X / mu
        h = hemo(u)
        if h["y"] is None:
            res["arms"][k] = dict(failure=f"nonlinear RK4 stopped: {h['status']['rest']} at interval {h['failed_interval']}",
                                  state_min=h["state_min"], state_max=h["state_max"]); continue
        r_c = (Rk - Rk[:N_REC].mean()) / mu; n_c = (N - N[:N_REC].mean()) / mu
        yR, yN = hd.linear_exact(r_c, DT), hd.linear_exact(n_c, DT)
        lin_id = float(np.max(np.abs(yR + yN - h["yL"])) / np.max(np.abs(h["yL"])))
        eH = h["y"] - h["yL"]
        Cm, fb = sd.band_cov([win(yR), win(yN), win(eH)])
        vy = bv(h["y"])
        seq, clamps = hd.neurotwin_seq(u, DT)
        seq_al = np.r_[np.nan, seq[:-1]]                            # seq[k] belongs to t_{k+1}
        res["arms"][k] = dict(
            mu_X_per_s=mu, u_first=float(u[0]), status=h["status"], state_min=h["state_min"], state_max=h["state_max"],
            equilibrium_initial_state=h["equilibrium_initial_state"],
            band_var_y=vy, band_var_yL=bv(h["yL"]), ratio_y_over_yL=vy / bv(h["yL"]),
            corr_y_yL=nc.band_correlation(win(h["y"]), win(h["yL"]), DT),
            band_var_drive_u=bv(u), mean_y=float(win(h["y"]).mean()), mean_yL=float(win(h["yL"]).mean()),
            linear_budget=dict(components=["y_R", "y_N", "e_H"], band_cov=Cm.tolist(), linear_identity_max_rel=lin_id,
                               cov_sum_minus_var_y_rel=abs(Cm.sum() - vy) / vy,
                               fractions={c: float(v) for c, v in zip(("R", "N", "e_H", "2cov_RN", "2cov_ReH", "2cov_NeH"),
                                          (Cm[0, 0] / vy, Cm[1, 1] / vy, Cm[2, 2] / vy, 2 * Cm[0, 1] / vy, 2 * Cm[0, 2] / vy, 2 * Cm[1, 2] / vy))}),
            neurotwin_compat=dict(clamp_count=clamps, convention="seq[k] is the state after consuming u[k], time t_k + 1 ms; compared with RK4 y[k+1]",
                                  band_var_ratio_to_rk4=nc.band_variance(win(seq_al), DT) / vy,
                                  max_abs_diff_over_std=float(np.max(np.abs(win(seq_al) - win(h["y"]))) / np.std(win(h["y"])))),
            timestep=dict(band_var_y_rel=rel(bv(h["y_half"]), vy), band_var_yL_rel=rel(bv(h["yL_half"]), bv(h["yL"])),
                          corr_y_yL_abs=abs(nc.band_correlation(win(h["y_half"]), win(h["yL_half"]), DT) - nc.band_correlation(win(h["y"]), win(h["yL"]), DT)),
                          max_abs_y_diff=float(np.max(np.abs(win(h["y_half"]) - win(h["y"]))))),
            init=(dict(band_var_y_rel=rel(bv(h["y_eq"]), vy), band_var_yL_rel=rel(bv(h["yL_eq"]), bv(h["yL"])),
                       corr_y_yL_abs=abs(nc.band_correlation(win(h["y_eq"]), win(h["yL_eq"]), DT) - nc.band_correlation(win(h["y"]), win(h["yL"]), DT)),
                       max_abs_y_diff=float(np.max(np.abs(win(h["y_eq"]) - win(h["y"])))))
                  if h["y_eq"] is not None else dict(failure=h["status"]["equilibrium"])))
        H[k] = dict(u=u, **{x: h[x] for x in ("y", "y_half", "y_eq", "yL", "yL_half", "yL_eq")})
        # rate-only sensitivity
        Xr = Rk + b; mur = mean_record(Xr)
        if mur is None:
            res["sensitivity_rate_only"][k] = dict(failure=FAIL)
        else:
            hr = hemo(Xr / mur)
            res["sensitivity_rate_only"][k] = dict(mu_per_s=mur, status=hr["status"],
                                                   band_var_y=bv(hr["y"]) if hr["y"] is not None else hr["status"]["rest"],
                                                   band_var_yL=bv(hr["yL"]), corr_y_yL=nc.band_correlation(win(hr["y"]), win(hr["yL"]), DT) if hr["y"] is not None else None)
            H[k]["rate"] = hr
        if k in ("PING", "SL2+stable"):
            if not (np.isfinite(X0) and X0 > 0):
                res["sensitivity_X0"][k] = dict(failure=FAIL)
            else:
                h0 = hemo(X / X0)
                res["sensitivity_X0"][k] = dict(status=h0["status"], band_var_y=bv(h0["y"]) if h0["y"] is not None else h0["status"]["rest"],
                                                band_var_yL=bv(h0["yL"]))
                H[k]["X0"] = h0
    # paired PING-vs-arm comparisons on the 900-s window
    if "PING" in H:
        P = H["PING"]
        for k, A in H.items():
            if k == "PING":
                continue
            row = dict(drive_u=pairs(P["u"], A["u"]), bold_y=pairs(P["y"], A["y"]), bold_yL=pairs(P["yL"], A["yL"]))
            if "rate" in P and "rate" in A and P["rate"]["y"] is not None and A["rate"]["y"] is not None:
                row["rate_only_y"] = pairs(P["rate"]["y"], A["rate"]["y"]); row["rate_only_yL"] = pairs(P["rate"]["yL"], A["rate"]["yL"])
            if "X0" in P and "X0" in A and P["X0"]["y"] is not None and A["X0"]["y"] is not None:
                row["X0_y"] = pairs(P["X0"]["y"], A["X0"]["y"]); row["X0_yL"] = pairs(P["X0"]["yL"], A["X0"]["yL"])
            for lab, ky, kl in (("timestep", "y_half", "yL_half"), ("init", "y_eq", "yL_eq")):
                if P[ky] is not None and A[ky] is not None:
                    row[lab + "_corr_change"] = dict(
                        y=abs(nc.band_correlation(win(P[ky]), win(A[ky]), DT) - row["bold_y"]["corr"]),
                        yL=abs(nc.band_correlation(win(P[kl]), win(A[kl]), DT) - row["bold_yL"]["corr"]))
            res["paired"][k] = row
    # acceptance (primary: y and y_L, full drive, own original mean)
    arms_ok = [v for v in res["arms"].values() if "failure" not in v]
    for lab in ("timestep", "init"):
        powers = [max(v[lab]["band_var_y_rel"], v[lab]["band_var_yL_rel"]) for v in arms_ok if "failure" not in v[lab]]
        corrs = [v[lab]["corr_y_yL_abs"] for v in arms_ok if "failure" not in v[lab]]
        corrs += [max(r[lab + "_corr_change"].values()) for r in res["paired"].values() if lab + "_corr_change" in r]
        res["checks"][lab] = dict(max_power_rel=max(powers), max_corr_abs=max(corrs),
                                  passes=bool(len(arms_ok) == len(res["arms"]) and max(powers) < 0.01 and max(corrs) < 0.01))
    return info["tag"], res


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    res = dict(meta=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__,
                         command="../.venv/bin/python hemo_checkpoint.py (from manuscript/code/ping)",
                         specification="notes/2026-10-12_kaiti_hemodynamics (adce113)",
                         sources={f: sha(os.path.join(nc.HERE, f)) for f in SOURCES + ("noise_ensemble.py", "noise_bridge_refine.py",
                                  "noise_bridge_dt4.py", "noise_bridge_dt8.py", "synaptic_drive.py", "hemodynamics.py", "hemo_checkpoint.py")},
                         budget_json_sha256=sha(os.path.join(sd.OUT, "budget.json")),
                         constants=hd.CONSTANTS, units="physical seconds; y dimensionless relative BOLD; drives per s",
                         solver=dict(primary="RK4, 1 ms, piecewise-linear input", timestep_check="RK4, 0.5 ms, same interpolant",
                                     linear="exact per-interval augmented-matrix exponential", compatibility="neurotwin sequential Euler, 1 ms"),
                         scope="5-Hz-filtered inputs on the 1-ms grid; no TR sampling, no GSR",
                         window=dict(start_s=200.0, end_s=1100.0, half_open=True, samples=I1 - I0, hemodynamic_start_s=100.0,
                                     discard_s=100.0, normalization="each arm's mean over the original half-open 1000-s record"),
                         estimator=dict(window="periodic Hann", band_hz=[0.01, 0.1], df_hz=1 / 900, bins="9..90 (82)")),
               cases={})
    for name, regime in sd.CASES:
        tag, r = run_case(name, regime)
        res["cases"][tag] = r
        P = r["arms"].get("PING", {})
        print(tag, "PING y/yL %.4f corr %.4f" % (P.get("ratio_y_over_yL", np.nan), P.get("corr_y_yL", np.nan)),
              "eH %.2e" % P["linear_budget"]["fractions"]["e_H"] if "linear_budget" in P else "",
              "checks", {k: (round(v["max_power_rel"], 5), round(v["max_corr_abs"], 5), v["passes"]) for k, v in r["checks"].items()},
              "clamps", sum(a.get("neurotwin_compat", {}).get("clamp_count", 0) for a in r["arms"].values()), flush=True)
    res["meta"]["wall_s"] = time.time() - t0
    res["meta"]["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    json.dump(res, open(os.path.join(OUT, "hemodynamics.json"), "w"), indent=1, allow_nan=False)


if __name__ == "__main__":
    main()
