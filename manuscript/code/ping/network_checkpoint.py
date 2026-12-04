"""Bounded small-network checkpoint (specification notes/2026-10-12_kaiti_network, fc2458b).

1. Calibration: uncoupled full PING, three node replicas, 100 s + 1000 s, replica 901 (suffix 991),
   pooled transmitted-signal mean m per model and condition (block and replica spread recorded).
2. Bounded runs: both models x {fixed+noise, osc+noise, osc-no-noise} x {pair, chain} x {G = 0, G*},
   sigma0, replica 401, 100 s + 100 s at dt (NMM1 1e-5 s, NMM2 5e-6 s); chain at G* also at dt/2 on the
   same Brownian path. Results in notes/2026-10-12_klaus_network/checkpoint.json (strict JSON).

    ../.venv/bin/python network_checkpoint.py [--workers 8]
"""
import argparse, json, os, platform, resource, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import numba, scipy
import nodes, noise_compare as nc, noise_ensemble as ne, network_fields as nfd, network_compare as nk
import hemodynamics as hd, synaptic_drive as sd
from noise_refine import acf, sha, SOURCES

OUT = os.path.join(nc.HERE, "..", "..", "..", "notes", "2026-10-12_klaus_network")
BURN, RET, CAL_RET = 100.0, 100.0, 1000.0
ARM_CH = {"PING": 0, "SLc1": 1, "SLc2": 2, "SLa1": 3, "SLa2": 4, "Jlin": 5, "Jnl": 6}
MODAL = {"PING": "zp", "SLc": "zc", "SLa": "za", "J": "zj"}
SENDER_ROWS = {"PING": 0, "SLc": 1, "SLa": 2, "J": 3}
LOW_FRACTION = 1e-8                      # screening convention: band power / total variance


def sigma_of(name, condition):
    return 0.0 if condition == "osc_nonoise" else nc.SIGMA0[name]


# ------------------------------------------------------------------ calibration ---------------
def calibrate(name, condition):
    R = nk.reduced_setup(name, condition)
    net = nfd.make_network(name, np.zeros((3, 3)), 0.0, np.full(3, R["a0"]), R["pt"]["par"])
    init = nk.initial_conditions(R, net, 901, x_star=np.tile(R["x0"], 3))
    dt = nk.DT_S[name]; sig = sigma_of(name, condition)
    incs = nk.increment_source(name, condition, 901, 3, dt / 2, suffix=991, zero=(sig == 0))
    t0 = time.time()
    o = nk.run_network(R, net, sig, dt, BURN, CAL_RET, incs, 2, init, ping_only=True, blocks_s=[250.0, 500.0, 750.0])
    node_means = o["a_mean"][0]
    blocks = np.array([b[0] for b in o["block_means"]])                  # blocks x nodes
    return (name, condition), dict(
        m_pooled=float(node_means.mean()), node_means=node_means.tolist(), replica_spread=float(np.ptp(node_means)),
        block_means=blocks.tolist(), block_spread=float(np.ptp(blocks)), a0=R["a0"],
        signal="r_P2" if name == "NMM1" else "s_E", sigma_native=sig, dt_s=dt, burn_s=BURN, retained_s=CAL_RET,
        streams=dict(noise="[20261012, model_id, condition_id, node, 901, 991]", initial="[20261012, 0, 3, 901, 41]"),
        initial=dict(phases=init["phases"], radii_over_R=init["radii_over_R"]), wall_s=time.time() - t0)


# ------------------------------------------------------------------ helpers -------------------
def lam_shift(name, par, x0, delta):
    """Critical-eigenvalue displacement (per s) when the receiving input changes by delta: NMM1 p -> p + delta;
    NMM2 E-only, eta_E -> eta + delta (I held fixed)."""
    node = getattr(nodes, name); ts = node["to_seconds"]
    lam0 = nk.nf.critical_pair(node["jac"](x0, par))[0]
    if name == "NMM1":
        x = nk.nf.equilibrium(node, par + delta, x0); lam1 = nk.nf.critical_pair(node["jac"](x, par + delta))[0]
    else:
        e1 = np.zeros(8); e1[1] = delta / nodes.TAU_E
        x = x0.copy()
        for _ in range(60):
            step = np.linalg.solve(nodes.nmm2_jac(x, par), nodes.nmm2_rhs(x, par) + e1)
            x -= step
            if np.linalg.norm(step) < 1e-14 * max(1, np.linalg.norm(x)):
                break
        lam1 = nk.nf.critical_pair(nodes.nmm2_jac(x, par))[0]
    return complex((lam1 - lam0) / ts)


def band_stats(Y, flag=None, store_s=nk.STORE_S):
    """Y: nodes x samples (retained, 1 ms). Band covariance, FC and powers, all retained. low_band_fraction is a
    labeled screening flag (band power below LOW_FRACTION of the series' total variance, or zero), not a
    numerical-resolution test; BOLD, a linear low-pass of the normalized drive, inherits the drive's flag."""
    C, f = ne.band_cov(list(Y), store_s)
    pw = np.diag(C)
    tot = np.array([np.var(y) for y in Y])
    low = ((pw < LOW_FRACTION * tot) | (pw <= 0)) if flag is None else (np.array(flag, bool) | (pw <= 0))
    N = len(pw)
    fc = [[float(C[i, j] / np.sqrt(pw[i] * pw[j])) if (pw[i] > 0 and pw[j] > 0) else None for j in range(N)] for i in range(N)]
    return dict(cov=C.tolist(), power=pw.tolist(), low_band_fraction=[bool(x) for x in low], fc=fc)


def modal_stats(Zr, every_s=nk.STORE_S):
    P = np.abs(Zr) ** 2
    maxlag = min(int(round(25.0 / every_s)), Zr.shape[1] // 2)
    ph = np.unwrap(np.angle(Zr), axis=1)
    freq = (ph[:, -1] - ph[:, 0]) / (2 * np.pi * (Zr.shape[1] - 1) * every_s)
    N = Zr.shape[0]
    plv = [[float(np.abs(np.mean(np.exp(1j * (ph[i] - ph[j]))))) for j in range(N)] for i in range(N)]
    return dict(mean=P.mean(1).tolist(), var=P.var(1).tolist(), freq_hz=freq.tolist(), plv=plv,
                min_radius=np.abs(Zr).min(1).tolist(), _acf=[acf(p, maxlag) for p in P])


def drive_variants(M, tonic, G, W, m, r, Nd, ts):
    """Synaptic-drive observations per second: full = [M r + b - G W m + G W r]/ts + N; no_direct drops N;
    no_long_range drops only the explicit long-range observation G W r and keeps the compensation -G W m."""
    comp = -G * (W @ m)
    lr = G * (W @ r)
    full = (M * r + tonic + comp[:, None] + lr) / ts + Nd
    return dict(full=full, no_direct=full - Nd, no_long_range=full - lr / ts), comp, lr


def compensated_tonic(name, G, W, m, par):
    """Actual constant external input per node after compensation (native units)."""
    c = G * (W @ m)
    if name == "NMM1":
        return dict(P2_input_p=(par - c).tolist())
    return dict(eta_E=(par - nodes.TAU_E * c).tolist(), eta_I=[float(par)] * len(m))


def build(name, condition, motif, coupled, cal):
    R = nk.reduced_setup(name, condition)
    W = nk.MOTIFS[motif]; N = len(W)
    G = nk.G_NONZERO[name] if coupled else 0.0
    m = np.full(N, cal["m_pooled"])
    net = nfd.make_network(name, W, G, m, R["pt"]["par"])
    eq = None; xs = None
    if condition == "fixed_noise":
        xs, res, ev, ok = nk.coupled_equilibrium(net, np.tile(R["x0"], N))
        eq = dict(residual=res, newton_converged=ok, max_real_eig_per_s=float(ev.real.max()), stable=bool(ev.real.max() < 0))
    return R, net, xs, eq


def analyze(R, net, o, xs, eq, init, sig, dt, wall, store_s=nk.STORE_S, stat_mask=None, residuals=True):
    """Statistics over stat_mask (default: the retained window); each drive is normalized once by its mean over
    the whole retained window and BOLD runs continuously from the first stored sample."""
    name = R["name"]; W, G, m, N = net["W"], net["G"], np.array(net["m"]), net["N"]
    ts = R["ts"]; norm = o["retained"]; keep = norm if stat_mask is None else stat_mask
    arms = [a for a in ARM_CH if (a[0] != "J" or o["with_full"])]
    M, _, _ = sd.drive_constants(dict(R["pt"], par=float(R["pt"]["par"])))
    tonic = float(nfd.tonic(net)[0])
    Nd = o["f"][7]
    raw = {a: dict(min_per_s=(o["raw_rate_min"][ARM_CH[a]] / ts).tolist(), max_per_s=(o["raw_rate_max"][ARM_CH[a]] / ts).tolist(),
                   negative_count=o["raw_negative_count"][ARM_CH[a]].tolist(), steps=o["n_retained_steps"]) for a in arms}
    out = dict(model=name, condition=R["condition"], N=N, G=G, dt_s=dt, sigma_native=sig, m=m.tolist(),
               tonic_native=tonic, compensated_tonic=compensated_tonic(name, G, W, m, float(R["pt"]["par"])),
               wall_s=wall, equilibrium=eq,
               initial=dict(phases=init["phases"], radii_over_R=init["radii_over_R"], R_cycle=init["R_cycle"],
                            reconstruction_mismatch=init["mismatch"]),
               raw_rate_extrema_retained=raw, arms={}, modal={}, residuals={})
    series = {}
    for a in arms:
        r = o["f"][ARM_CH[a]]
        variants, comp, lr = drive_variants(M, tonic, G, W, m, r, Nd, ts)
        A = dict(rate=band_stats(r[:, keep] / ts, store_s=store_s), drive={}, bold={})
        for vname, Xv in variants.items():
            mu = Xv[:, norm].mean(1)
            if not np.all(np.isfinite(mu)) or np.any(mu <= 0):
                A["drive"][vname] = dict(failure="nonpositive or nonfinite mean; not computed"); continue
            u = Xv / mu[:, None]
            yb = np.array([hd.linear_exact(ui - 1, store_s) for ui in u])
            A["drive"][vname] = dict(mean_per_s=mu.tolist(), **band_stats(u[:, keep], store_s=store_s))
            A["bold"][vname] = band_stats(yb[:, keep], flag=A["drive"][vname]["low_band_fraction"], store_s=store_s)
        acc = []
        for i in range(N):
            C, _ = ne.band_cov([(M * r[i] + tonic + comp[i])[keep] / ts, lr[i][keep] / ts, Nd[i][keep]], store_s)
            vX = nc.band_variance(variants["full"][i][keep], store_s)
            acc.append(dict(cov=C.tolist(), var_X=vX, identity_rel=abs(C.sum() - vX) / vX if vX > 0 else None))
        A["accounting_local_longrange_direct"] = acc
        out["arms"][a] = A
    modal = {"PING": o["zp"], "SLc": o["zc"], "SLa": o["za"]}
    modal["SLc_S"] = np.array([(nk.quad_reconstruct(R, zr) - R["x0"][None, :]) @ np.conj(R["p"]) for zr in o["zc"]])
    modal["SLa_S"] = np.array([(nk.quad_reconstruct(R, zr) - R["x0"][None, :]) @ np.conj(R["p"]) for zr in o["za"]])
    if o["with_full"]:
        modal["J"] = o["zj"]
    for k, Zr in modal.items():
        ms = modal_stats(Zr[:, keep], every_s=store_s)
        series[("modal", k)] = ms.pop("_acf")
        out["modal"][k] = ms
    if not residuals:
        return dict(out, _series=series)
    rows = dict(PING=0, SLc=1, SLa=2)
    if o["with_full"]:
        rows["J"] = 3
    mu = abs(R["lam"].real)
    for k, row in rows.items():
        am = o["a_mean"][row]
        delta = G * (W @ (am - m)) * (1.0 if name == "NMM1" else nodes.TAU_E)
        shifts = [lam_shift(name, float(R["pt"]["par"]), R["x0"], float(d)) for d in delta]
        out["residuals"][k] = dict(sender_mean=am.tolist(), delta_native=delta.tolist(),
                                   delta_name="delta_p" if name == "NMM1" else "delta_eta_E",
                                   lambda_shift_per_s=[[s_.real, s_.imag] for s_ in shifts],
                                   passes=bool(all(abs(s_.real) < 0.01 * mu and abs(s_.imag) < 0.01 * mu for s_ in shifts)))
    if o["with_full"]:
        out["residuals"]["J_nonlinear_source_diagnostic"] = dict(sender_mean=o["a_mean"][4].tolist(),
                                                                 note="a(x* + y); the Jacobian drift transmits a(x*) + Da(x*) y")
    return dict(out, _series=series)


def run_case(args):
    name, condition, motif, coupled, cal, dt_factor = args
    if dt_factor not in (1, 0.5):
        raise ValueError("run_case supports dt and dt/2 only (agg = 2 or 1); finer steps use the bridge driver")
    R, net, xs, eq = build(name, condition, motif, coupled, cal)
    if eq is not None and not (eq["newton_converged"] and eq["stable"]):
        return args, dict(failure="coupled equilibrium not found or unstable", equilibrium=eq)
    sig = sigma_of(name, condition)
    init = nk.initial_conditions(R, net, 401, x_star=xs)
    dt = nk.DT_S[name] * dt_factor
    incs = nk.increment_source(name, condition, 401, net["N"], nk.DT_S[name] / 2, zero=(sig == 0))
    agg = int(round(dt / (nk.DT_S[name] / 2)))
    t0 = time.time()
    o = nk.run_network(R, net, sig, dt, BURN, RET, incs, agg, init, x_star=xs)
    return args, analyze(R, net, o, xs, eq, init, sig, dt, time.time() - t0)


def compare_steps(a, b):
    """Step comparison on the same path. A series enters the power and FC checks only if neither run flags
    it as low band fraction; a flag that differs between the runs is listed as unresolved. A criterion with
    no assessed series is UNASSESSED."""
    ch = dict(power_rel=[], fc_abs=[], modal_mean_rel=[], acf_abs=[])
    flagged, changed = [], []
    for k, v in a["arms"].items():
        w = b["arms"][k]
        blocks = [("rate", v["rate"], w["rate"])] + [(f"drive_{x}", v["drive"][x], w["drive"][x]) for x in v["drive"]
                                                     if "failure" not in v["drive"][x] and "failure" not in w["drive"][x]] \
            + [(f"bold_{x}", v["bold"][x], w["bold"][x]) for x in v["bold"] if x in w["bold"]]
        for lab, s1, s2 in blocks:
            f1, f2 = s1["low_band_fraction"], s2["low_band_fraction"]
            for i, (p1, p2) in enumerate(zip(s1["power"], s2["power"])):
                if f1[i] != f2[i]:
                    changed.append(f"{k}/{lab}/node{i}")
                elif f1[i]:
                    flagged.append(f"{k}/{lab}/node{i}")
                else:
                    ch["power_rel"].append(abs(p1 - p2) / abs(p2))
            for i, (r1, r2) in enumerate(zip(s1["fc"], s2["fc"])):
                for j, (x1, x2) in enumerate(zip(r1, r2)):
                    if i != j and not (f1[i] or f1[j] or f2[i] or f2[j]) and x1 is not None and x2 is not None:
                        ch["fc_abs"].append(abs(x1 - x2))
    for k in a["modal"]:
        ch["modal_mean_rel"] += [abs(x - y) / abs(y) for x, y in zip(a["modal"][k]["mean"], b["modal"][k]["mean"])]
        ch["acf_abs"] += [float(np.max(np.abs(x - y))) for x, y in zip(a["_series"][("modal", k)], b["_series"][("modal", k)])]
    bound = dict(power_rel=0.01, fc_abs=0.01, modal_mean_rel=0.01, acf_abs=0.01)
    res = {}
    for k, v in ch.items():
        res[k] = dict(max=max(v) if v else None, n_assessed=len(v),
                      status="UNASSESSED" if not v else ("pass" if max(v) < bound[k] else "FAIL"))
    res["low_band_fraction_series"] = flagged
    res["flag_changed_unresolved"] = changed
    st = [r["status"] for k, r in res.items() if k in bound]
    res["overall"] = "FAIL" if "FAIL" in st or changed else ("pass on assessed channels" if ("UNASSESSED" in st or flagged) else "pass")
    return res


def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not str(k).startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=8); a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    pairs = [(n, c) for n in ("NMM1", "NMM2") for c in nk.CONDITIONS]
    with ProcessPoolExecutor(a.workers) as ex:
        cal = dict(ex.map(_cal, pairs))
    print("calibration", {f"{k[0]}/{k[1]}": (round(v["m_pooled"], 8), round(v["a0"], 8), v["replica_spread"], round(v["wall_s"])) for k, v in cal.items()}, flush=True)
    jobs = [(n, c, mo, g, cal[(n, c)], 1) for n in ("NMM1", "NMM2") for c in nk.CONDITIONS for mo in ("pair", "chain") for g in (False, True)]
    jobs += [(n, c, "chain", True, cal[(n, c)], 0.5) for n in ("NMM1", "NMM2") for c in nk.CONDITIONS]
    with ProcessPoolExecutor(a.workers) as ex:
        results = list(ex.map(nk_run, jobs))
    runs = {}; refine = {}
    for args, r in results:
        n, c, mo, g, _, f = args
        tag = f"{n}/{c}/{mo}/{'G' if g else '0'}"
        if f == 1:
            runs[tag] = r
        else:
            refine[tag] = r
    steps = {}
    for tag, r in refine.items():
        steps[tag] = compare_steps(runs[tag], r) if "failure" not in r and "failure" not in runs[tag] else dict(failure=True)
    res = dict(meta=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__,
                         command="../.venv/bin/python network_checkpoint.py (from manuscript/code/ping)",
                         specification="notes/2026-10-12_kaiti_network (fc2458b)",
                         sources={f: sha(os.path.join(nc.HERE, f)) for f in SOURCES + ("network_fields.py", "network_compare.py",
                                  "network_checkpoint.py", "hemodynamics.py", "synaptic_drive.py")},
                         settings=dict(burn_s=BURN, retained_s=RET, calibration_retained_s=CAL_RET, store_s=nk.STORE_S,
                                       dt_s=nk.DT_S, G=nk.G_NONZERO, motifs={k: v.tolist() for k, v in nk.MOTIFS.items()},
                                       noise_stream="[20261012, model_id, condition_id, node, 401, 73], fine at dt/2, coarse = pair sums",
                                       initial_stream="[20261012, 0, N, 401, 41]", low_band_fraction_threshold=LOW_FRACTION,
                                       bold="linear Balloon-Windkessel from rest at the first stored sample (t = 1 ms)"),
                         wall_s=time.time() - t0, peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6),
               calibration={f"{k[0]}/{k[1]}": v for k, v in cal.items()},
               runs=runs, refinement_runs=refine, step_checks=steps)
    json.dump(_clean(res), open(os.path.join(OUT, "checkpoint.json"), "w"), indent=1, allow_nan=False)
    for tag, s in steps.items():
        print("step", tag, s.get("overall"), {k: (v["max"], v["status"]) for k, v in s.items() if isinstance(v, dict)})
    print("residual passes", {t: {k: v["passes"] for k, v in r["residuals"].items()} for t, r in runs.items() if "residuals" in r})


def _cal(p):
    return calibrate(*p)


def nk_run(job):
    return run_case(job)


if __name__ == "__main__":
    main()
