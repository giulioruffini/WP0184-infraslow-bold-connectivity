"""Full-duration network checks (specification notes/2026-10-12_kaiti_network/full_duration_protocol.md,
released in 0b32699; carrier-control rule frozen in notes/2026-10-12_klaus_network/full_duration_review.md).

Release A: the noisy oscillatory chain at G*, replica 401, frozen calibration, continued bridge streams,
100 s + 1000 s at the released step pairs (NMM1 dt/4 and dt/8, NMM2 dt/8 and dt/16 of the original
steps). The first 200 s must reproduce the cached trajectories exactly. Full-window metrics carry the
unchanged bounds; four 250-s blocks are diagnostics.

Release B: the noise-free chain at G = 0 and G*, replica 401, noise-free calibration, 100 s + two 1000-s
windows, coarse step at 1-ms storage and half step at 0.5-ms storage (1-ms grid by exact decimation,
first common sample at 1 ms). Every small band amplitude is reported with E_step, E_cadence, E_const,
E_carrier, two-sign tone injections and the separation rule.

    ../.venv/bin/python network_full.py A [--workers 2]
    ../.venv/bin/python network_full.py B [--workers 2]
"""
import argparse, json, os, platform, resource, sys, time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import numba, scipy
from scipy.signal import lfilter
import nodes, noise_compare as nc, noise_ensemble as ne, network_fields as nfd, network_compare as nk
import network_checkpoint as ck, network_refine as nr, hemodynamics as hd, synaptic_drive as sd
from noise_refine import sha, SOURCES

BAND = (0.01, 0.1)
A_BURN, A_RET = 100.0, 1000.0
A_LEVELS = {"NMM1": ("dt_quarter", "dt_eighth"), "NMM2": ("dt_eighth", "dt_sixteenth")}
B_DT = {"NMM1": 1e-5, "NMM2": 5e-6}
B_STORE = {"coarse": 1e-3, "fine": 5e-4}
B_BURN, B_WIN = 100.0, 1000.0                  # burn-in and window length (s); two consecutive windows
INJ_FACTORS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)
RATE_ARMS = ("PING", "SLc1", "SLc2", "SLa1", "SLa2")
MODAL_OF = {"PING": "zp", "SLc1": "zc", "SLc2": "zc", "SLa1": "za", "SLa2": "za"}


def calibration(condition):
    cp = json.load(open(os.path.join(ck.OUT, "checkpoint.json")))
    return {n: cp["calibration"][f"{n}/{condition}"]["m_pooled"] for n in ("NMM1", "NMM2")}


def sources():
    return {f: sha(os.path.join(nc.HERE, f)) for f in SOURCES + ("network_fields.py", "network_compare.py",
            "network_checkpoint.py", "network_refine.py", "network_full.py", "noise_bridge_dt4.py", "hemodynamics.py",
            "synaptic_drive.py")}


def env():
    return dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__)


def cache_run(o, tag, extra=None):
    os.makedirs(ne.CACHE, exist_ok=True)
    path = os.path.join(ne.CACHE, f"network_full_{tag}.npz")
    if os.path.exists(path):
        raise RuntimeError(f"refusing to overwrite {path}")
    np.savez(path, t=o["t"], f=o["f"], zp=o["zp"], zc=o["zc"], za=o["za"], retained=o["retained"], a_mean=o["a_mean"],
             meta=json.dumps(extra or {}))
    return dict(path=os.path.relpath(path, nc.HERE), sha256=sha(path), bytes=os.path.getsize(path))


# ------------------------------------------------------------------ release A -----------------
def run_A(args):
    name, level, m_pooled = args
    R, net, xs, eq = ck.build(name, "osc_noise", "chain", True, dict(m_pooled=m_pooled))
    h = nk.DT_S[name] / 2; depth = nr.LEVELS[level]; dt = h / 2 ** depth
    incs, srcs = nr.node_increments(name, net["N"], h, depth=depth)
    sig = ck.sigma_of(name, "osc_noise")
    init = nk.initial_conditions(R, net, 401, x_star=xs)
    t0 = time.time()
    blk_s = A_RET / 4
    o = nk.run_network(R, net, sig, dt, A_BURN, A_RET, incs, 1, init, x_star=xs, blocks_s=[blk_s, 2 * blk_s, 3 * blk_s])
    wall = time.time() - t0
    # regression: the first 200 s reproduce the accepted cached trajectory exactly
    old = np.load(os.path.join(ne.CACHE, f"network_{name}_osc_noise_chain_G_{level}.npz"))
    n200 = old["t"].size
    if o["t"].size < n200:
        raise RuntimeError("record shorter than the cached 200 s")
    repro = {k: bool(np.array_equal(o[k][..., :n200], old[k])) for k in ("t", "f", "zp", "zc", "za")}
    if not all(repro.values()):
        raise RuntimeError(f"{name} {level}: first 200 s do not reproduce the cached trajectory: {repro}")
    t1 = time.time()
    full = ck.analyze(R, net, o, xs, eq, init, sig, dt, wall)
    blocks = []
    for b in range(4):
        mask = (o["t"] >= A_BURN + blk_s * b - 1e-9) & (o["t"] < A_BURN + blk_s * (b + 1) - 1e-9)
        blk = ck.analyze(R, net, o, xs, eq, init, sig, dt, wall, stat_mask=mask, residuals=False)
        blk["window_s"] = [A_BURN + blk_s * b, A_BURN + blk_s * (b + 1)]
        f = np.fft.rfftfreq(int(mask.sum()), nk.STORE_S)
        blk["band_bins_hz"] = f[nc.band_bins(f, BAND)].tolist()
        blocks.append(blk)
    cache = cache_run(o, f"A_{name}_{level}", dict(name=name, level=level, dt_s=dt, m=m_pooled))
    res = dict(full, blocks=blocks, cache=cache, first_200s_reproduced=repro, analysis_s=time.time() - t1,
               bridge_checks=[s_.summary() for s_ in srcs] if depth else None, sender_block_means=o["block_means"],
               n_samples=int(o["t"].size), peak_rss_MB_worker=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    return args, res


def main_A(workers):
    cal = calibration("osc_noise")
    jobs = [(n, lv, cal[n]) for n in ("NMM1", "NMM2") for lv in A_LEVELS[n]]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        out = {f"{a[0]}/{a[1]}": r for a, r in ex.map(run_A, jobs)}
    res = dict(meta=dict(env(), command="../.venv/bin/python network_full.py A --workers 2 (from manuscript/code/ping)",
                         release="0b32699", sources=sources(), wall_s=time.time() - t0,
                         previous_records={f: sha(os.path.join(ck.OUT, f)) for f in ("checkpoint.json", "refinement_dt4.json", "refinement_dt16.json")}),
               runs={}, step_checks={}, block_diagnostics={})
    for n in ("NMM1", "NMM2"):
        c, f = out[f"{n}/{A_LEVELS[n][0]}"], out[f"{n}/{A_LEVELS[n][1]}"]
        res["step_checks"][n] = ck.compare_steps(c, f)
        res["block_diagnostics"][n] = [ck.compare_steps(bc, bf) for bc, bf in zip(c["blocks"], f["blocks"])]
        res["runs"][f"{n}/{A_LEVELS[n][0]}"] = c; res["runs"][f"{n}/{A_LEVELS[n][1]}"] = f
        s = res["step_checks"][n]
        print("A", n, s["overall"], {k: (v["max"], v["n_assessed"], v["status"]) for k, v in s.items() if isinstance(v, dict)},
              "blocks", [b["overall"] for b in res["block_diagnostics"][n]], flush=True)
    res["meta"]["peak_rss_MB_parent"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    json.dump(ck._clean(res), open(os.path.join(ck.OUT, "full_duration_A.json"), "w"), indent=1, allow_nan=False)


# ------------------------------------------------------------------ release B: estimators ------
def band_amp(y, dt):
    return float(np.sqrt(max(nc.band_variance(y, dt, BAND), 0.0)))


def hann_coeffs(y, dt):
    """Sample-count-normalized complex Hann coefficients in the band and the factor that turns their
    squared norm into the band power of nc.band_variance."""
    n = y.size; w = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / n)
    Y = np.fft.rfft((y - y.mean()) * w) / n
    f = np.fft.rfftfreq(n, dt); sel = nc.band_bins(f, BAND)
    scale = 2 * n * dt / np.mean(w ** 2) * (f[1] - f[0])          # P_B = scale * sum |Y_sel|^2
    return Y[sel], f[sel], scale


def e_cadence(y05, y1):
    c05, f05, s05 = hann_coeffs(y05, 5e-4); c1, f1, s1 = hann_coeffs(y1, 1e-3)
    assert np.allclose(f05, f1) and np.isclose(s05, s1)
    return float(np.sqrt(s1 * np.sum(np.abs(c05 - c1) ** 2)))


def fast_var(y, dt, f_lo=1.0):
    Y = np.fft.rfft(y - y.mean()); f = np.fft.rfftfreq(y.size, dt)
    Y[f <= f_lo] = 0
    return float(np.sum(np.abs(Y[1:]) ** 2))


def fit_template(theta, y, mask, K):
    """Constant plus K harmonics of the fitted phase, least squares on mask (filtered coefficients)."""
    cols = [np.ones(mask.sum())]
    for k in range(1, K + 1):
        cols += [np.cos(k * theta[mask]), np.sin(k * theta[mask])]
    A = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(A, y[mask], rcond=None)
    return coef


def eval_template(theta, coef):
    K = (coef.size - 1) // 2
    out = np.full(theta.size, coef[0])
    for k in range(1, K + 1):
        out += coef[2 * k - 1] * np.cos(k * theta) + coef[2 * k] * np.sin(k * theta)
    return out


def carrier_control(t, zeta, y, fit_mask, windows, R_iso, dt_int, store):
    """Frozen rule: linear phase from the raw modal coordinate over fit_mask; constant + harmonics k f < 450 Hz
    fitted to the stored filtered rate; applicability per window (phase RMS < 0.05 rad, fast residual
    < 1e-3, block first-harmonic range < 1%, min |zeta| / R > 0.5)."""
    ph = np.unwrap(np.angle(zeta))
    tm = t[fit_mask].mean()
    p = np.polyfit(t[fit_mask] - tm, ph[fit_mask], 1)
    theta = np.polyval(p, t - tm)
    omega = p[0]; f = abs(omega) / (2 * np.pi)
    K = int(np.floor((450.0 - 1e-9) / f))
    coef = fit_template(theta, y, fit_mask, K)
    ctrl = eval_template(theta, coef)
    coef_filter = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt_int)
    native = [complex(coef[2 * k - 1], -coef[2 * k]) / nc.butter2_response(coef_filter, np.sign(omega) * k * f, dt_int)
              for k in range(1, K + 1)]
    app = {}
    for wname, wm in windows.items():
        rms = float(np.sqrt(np.mean((ph[wm] - theta[wm]) ** 2)))
        fr = fast_var(y[wm] - ctrl[wm], store) / max(fast_var(y[wm], store), 1e-300)
        amps = []
        t_w = t[wm]; nb = 4; L = t_w.size // nb
        idx = np.nonzero(wm)[0]
        for b in range(nb):
            bm = np.zeros_like(wm); bm[idx[b * L:(b + 1) * L]] = True
            cb = fit_template(theta, y, bm, K)
            amps.append(float(np.hypot(cb[1], cb[2])))
        amps = np.array(amps)
        brange = float((amps.max() - amps.min()) / amps.mean())
        rmin = float(np.abs(zeta[wm]).min() / R_iso)
        crit = dict(phase_rms_rad=rms, phase_ok=rms < 0.05, fast_residual_ratio=fr, fast_ok=fr < 1e-3,
                    block_first_harmonic_range=brange, block_ok=brange < 0.01, block_amplitudes=amps.tolist(),
                    min_radius_over_R=rmin, radius_ok=rmin > 0.5)
        crit["applicable"] = bool(crit["phase_ok"] and crit["fast_ok"] and crit["block_ok"] and crit["radius_ok"])
        app[wname] = crit
    return ctrl, dict(f_hz=float(f), omega_rad_s=float(omega), K=K, constant=float(coef[0]),
                      filtered_coefficients=[[float(coef[2 * k - 1]), float(coef[2 * k])] for k in range(1, K + 1)],
                      native_coefficients=[[c.real, c.imag] for c in native], applicability=app)


def injection(ctrl_w, s_w, E_sum, S, dt, rhs_s_w=None):
    """Two-sign 0.05-Hz injections into a control window: returns recovered/expected per amplitude."""
    rhs = s_w if rhs_s_w is None else rhs_s_w
    Ps = nc.band_variance(rhs, dt, BAND)
    P0 = nc.band_variance(ctrl_w, dt, BAND)
    targets = [("x%g" % fct, fct * E_sum ** 2) for fct in INJ_FACTORS] if E_sum > 0 else []
    if S > 0:
        targets.append(("signal", S ** 2))                         # always tested: recovery at the observed level
    rows = []
    for lab, target in targets:
        a = np.sqrt(target / Ps)
        if rhs_s_w is None:
            Pp, Pm = nc.band_variance(ctrl_w + a * s_w, dt, BAND), nc.band_variance(ctrl_w - a * s_w, dt, BAND)
        else:
            Pp, Pm = nc.band_variance(ctrl_w + a * rhs, dt, BAND), nc.band_variance(ctrl_w - a * rhs, dt, BAND)
        rec = (Pp + Pm) / 2 - P0
        rows.append(dict(level=lab, injected_power=float(a ** 2 * Ps), recovered_power=float(rec),
                         rel_error=float(abs(rec / (a ** 2 * Ps) - 1))))
    ok = [r for r in rows if r["rel_error"] < 0.1]
    smallest = min((r["injected_power"] for r in ok), default=None)
    at_signal = next((r for r in rows if r["level"] == "signal"), None)
    rec_at_S = bool(at_signal is not None and at_signal["rel_error"] < 0.1)
    return dict(rows=rows, smallest_recovered_power=smallest, recovered_at_or_below_signal=rec_at_S, signal_row=at_signal,
                note="all estimated errors zero; only the signal level tested" if E_sum == 0 else None)


@numba.njit(cache=True)
def _const_recurrence(c, coef, st, nsteps, every, out):
    """The kernel's biquad recurrence with constant input c over nsteps integration steps, storing the output
    every `every` steps (after step k when (k + 1) % every == 0)."""
    k_out = 0
    for k in range(nsteps):
        y = nc._biquad(coef, st, c)
        if (k + 1) % every == 0:
            out[k_out] = y; k_out += 1
    return k_out


def const_rate_series(c, r_init, dt_int, store, n_out):
    """Constant c carried through the actual anti-alias recurrence at the integration step, initialized as
    in the run (steady state of r_init), sampled on the storage grid for the whole record."""
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt_int)
    st = nc.filter_init(coef, r_init).copy()
    every = int(round(store / dt_int))
    out = np.empty(n_out)
    k = _const_recurrence(float(c), coef, st, n_out * every, every, out)
    assert k == n_out
    return out


# ------------------------------------------------------------------ release B: runs ------------
def drive_from_rates(R, net, rates, store, Nd=None):
    """Normalized drive (full, no_long_range) and linear BOLD from per-node native rates (nodes x T), normalized
    once over the two retained windows; BOLD from the first stored sample. Returns also the raw drive means."""
    M, _, _ = sd.drive_constants(dict(R["pt"], par=float(R["pt"]["par"])))
    tonic = float(nfd.tonic(net)[0]); ts = R["ts"]
    V, _, _ = ck.drive_variants(M, tonic, net["G"], net["W"], np.array(net["m"]), rates,
                                np.zeros_like(rates) if Nd is None else Nd, ts)
    t = (np.arange(rates.shape[1]) + 1) * store
    norm = (t >= B_BURN - 1e-9) & (t < B_BURN + 2 * B_WIN - 1e-9)
    out = {}
    for v in ("full", "no_long_range"):
        mu = V[v][:, norm].mean(1)
        if not np.all(np.isfinite(mu)) or np.any(mu <= 0):
            raise FloatingPointError(f"nonpositive drive mean ({v})")
        u = V[v] / mu[:, None]
        out[("drive", v)] = u
        out[("bold", v)] = np.array([hd.linear_exact(ui - 1, store) for ui in u])
        out[("mean", v)] = V[v]
    return out


def decimate(o):
    """1-ms record from a 0.5-ms record by exact decimation (first common sample at 1 ms)."""
    sl = slice(1, None, 2)
    d = dict(o, t=o["t"][sl], f=o["f"][..., sl], zp=o["zp"][:, sl], zc=o["zc"][:, sl], za=o["za"][:, sl],
             retained=o["retained"][sl])
    assert np.allclose(d["t"], (np.arange(d["t"].size) + 1) * 1e-3, rtol=0, atol=1e-12)
    return d


def windows(t):
    return {"W1": (t >= B_BURN - 1e-9) & (t < B_BURN + B_WIN - 1e-9),
            "W2": (t >= B_BURN + B_WIN - 1e-9) & (t < B_BURN + 2 * B_WIN - 1e-9)}


def window_grid(t, store):
    out = {}
    for w, m in windows(t).items():
        f = np.fft.rfftfreq(int(m.sum()), store)
        out[w] = dict(n=int(m.sum()), t_first=float(t[m][0]), t_last=float(t[m][-1]), store_s=store,
                      band_bins_hz=f[nc.band_bins(f, BAND)].tolist())
    return out


def expected_B(R, net, name, m_pooled, lab, init, replica=401):
    """Identity of a release-B integration, stored in its sidecar and required on reload."""
    dt = B_DT[name] / (1 if lab == "coarse" else 2)
    return dict(model=name, condition="osc_nonoise", W=np.array(net["W"]).tolist(), G=float(net["G"]),
                par=float(R["pt"]["par"]), m=float(m_pooled), dt_s=dt, store_s=B_STORE[lab], burn_s=B_BURN,
                retained_s=2 * B_WIN, sigma_native=0.0, ic=dict(replica=replica, phases=list(map(float, init["phases"])),
                                                                radii_over_R=list(map(float, init["radii_over_R"]))))


def validate_cached(meta, z, exp, N):
    """Reject a cached integration whose identity, grid or arrays do not match the expected run."""
    ident = meta.get("identity")
    if ident is None:
        raise RuntimeError("cached sidecar has no identity record")
    for k, v in exp.items():
        a = ident.get(k)
        if isinstance(v, (float, int)):
            ok = a is not None and np.isclose(a, v, rtol=1e-14, atol=0)
        else:
            ok = a == v if not isinstance(v, (list, dict)) else json.dumps(a, sort_keys=True) == json.dumps(v, sort_keys=True)
        if not ok:
            raise RuntimeError(f"cached run identity mismatch in {k}: {a!r} != {v!r}")
    store = exp["store_s"]; T = int(round((exp["burn_s"] + exp["retained_s"]) / store))
    t_exp = (np.arange(T) + 1) * store
    shapes = dict(t=(T,), f=(nk.NCH, N, T), zp=(N, T), zc=(N, T), za=(N, T), retained=(T,))
    for k, shp in shapes.items():
        if z[k].shape != shp:
            raise RuntimeError(f"cached {k} has shape {z[k].shape}, expected {shp}")
    for k in ("t", "f", "zp", "zc", "za"):
        v = z[k]
        if not (np.all(np.isfinite(v.real)) and np.all(np.isfinite(v.imag))):
            raise RuntimeError(f"cached {k} is not finite")
    if np.max(np.abs(z["t"] - t_exp)) > 1e-9:
        raise RuntimeError("cached timestamps are off the storage grid")
    ret = (t_exp >= exp["burn_s"] - 1e-12) & (t_exp < exp["burn_s"] + exp["retained_s"] - 1e-12)
    if not np.array_equal(z["retained"], ret):
        raise RuntimeError("cached retained mask does not match the window")


def b_suffix(replica):
    """Cache/sidecar suffix of a release-B initial condition: none for the original 401."""
    return "" if replica == 401 else f"_r{replica}"


def integrate_B(name, coupled, m_pooled, lab, src, replica=401):
    """One deterministic integration; cache the arrays and a metadata sidecar before any analysis.
    If the cache exists, load it instead (analysis repairs never repeat the neural run)."""
    R, net, xs, eq = ck.build(name, "osc_nonoise", "chain", coupled, dict(m_pooled=m_pooled))
    tag = f"B_{name}_{'G' if coupled else '0'}_{lab}{b_suffix(replica)}"
    path = os.path.join(ne.CACHE, f"network_full_{tag}.npz")
    side = os.path.join(ck.OUT, "full_duration_B_runs", f"{tag}.json")
    init = nk.initial_conditions(R, net, replica)
    exp = expected_B(R, net, name, m_pooled, lab, init, replica)
    if os.path.exists(path) and os.path.exists(side):
        z = np.load(path); meta = json.load(open(side))
        if sha(path) != meta["cache"]["sha256"]:
            raise RuntimeError(f"cache hash mismatch: {path}")
        validate_cached(meta, z, exp, net["N"])
        o = dict(t=z["t"], f=z["f"], zp=z["zp"], zc=z["zc"], za=z["za"], retained=z["retained"], a_mean=z["a_mean"],
                 filter_init=np.array(meta["filter_init"]), block_means=meta["sender_window_means"])
        return R, net, o, meta
    dt = exp["dt_s"]
    zero = lambda mm, agg: np.zeros((mm, net["N"]))
    t0 = time.time()
    o = nk.run_network(R, net, 0.0, dt, B_BURN, 2 * B_WIN, zero, 1, init, blocks_s=[B_WIN], store_s=B_STORE[lab])
    wall = time.time() - t0
    cache = cache_run(o, tag, dict(name=name, G=net["G"], dt_s=dt, store_s=B_STORE[lab], m=m_pooled))
    meta = dict(tag=tag, identity=exp, model=name, G=net["G"], m=m_pooled, dt_s=dt, store_s=B_STORE[lab], wall_s=wall,
                cache=cache, integration_sources=src, init=dict(phases=init["phases"], radii_over_R=init["radii_over_R"]),
                filter_coefficients=o["filter_coef"], filter_init=np.array(o["filter_init"]).tolist(),
                raw_rate_min=o["raw_rate_min"].tolist(), raw_rate_max=o["raw_rate_max"].tolist(),
                raw_negative_count=o["raw_negative_count"].tolist(), sender_means=o["a_mean"].tolist(),
                sender_window_means=o["block_means"], n_samples=int(o["t"].size), t_first=float(o["t"][0]),
                t_last=float(o["t"][-1]), windows=window_grid(o["t"], B_STORE[lab]))
    os.makedirs(os.path.dirname(side), exist_ok=True)
    json.dump(ck._clean(meta), open(side, "w"), indent=1, allow_nan=False)
    return R, net, o, meta


def window_residuals(R, net, meta):
    """Compensation residuals and local eigenvalue shifts per retained window, from the sender window means."""
    name = R["name"]; W, G, m = net["W"], net["G"], np.array(net["m"])
    mu = abs(R["lam"].real); out = {}
    for w, bm in zip(("W1", "W2"), meta["sender_window_means"]):
        bm = np.array(bm); rows = {}
        for k, row in (("PING", 0), ("SLc", 1), ("SLa", 2)):
            delta = G * (W @ (bm[row] - m)) * (1.0 if name == "NMM1" else nodes.TAU_E)
            sh = [ck.lam_shift(name, float(R["pt"]["par"]), R["x0"], float(d)) for d in delta]
            rows[k] = dict(sender_mean=bm[row].tolist(), delta_native=delta.tolist(),
                           lambda_shift_per_s=[[x.real, x.imag] for x in sh],
                           passes=bool(all(abs(x.real) < 0.01 * mu and abs(x.imag) < 0.01 * mu for x in sh)))
        out[w] = rows
    return out


def run_B(args):
    """Integrate (or load) the coarse and fine runs of one model/coupling, then analyze arm by arm."""
    name, coupled, m_pooled, src = args[:4]
    replica = args[4] if len(args) > 4 else 401
    R, net, oc, mc = integrate_B(name, coupled, m_pooled, "coarse", src, replica)
    _, _, of, mf = integrate_B(name, coupled, m_pooled, "fine", src, replica)
    od = decimate(of)
    assert np.array_equal(od["t"], oc["t"])
    tag = f"{name}/{'G' if coupled else '0'}"
    t1 = time.time()
    W1 = windows(oc["t"]); W05 = windows(of["t"]); t1ms = oc["t"]
    init = nk.initial_conditions(R, net, replica)
    oc_a = dict(oc, raw_rate_min=np.array(mc["raw_rate_min"]), raw_rate_max=np.array(mc["raw_rate_max"]),
                raw_negative_count=np.array(mc["raw_negative_count"]), n_retained_steps=None, with_full=False, zj=None)
    od_a = dict(od, raw_rate_min=np.array(mf["raw_rate_min"]), raw_rate_max=np.array(mf["raw_rate_max"]),
                raw_negative_count=np.array(mf["raw_negative_count"]), n_retained_steps=None, with_full=False, zj=None)
    stats = {lab: {w: ck.analyze(R, net, oo, None, None, init, 0.0, mm["dt_s"], mm["wall_s"], stat_mask=msk, residuals=False)
                   for w, msk in W1.items()} for lab, oo, mm in (("coarse", oc_a, mc), ("fine_1ms", od_a, mf))}
    step_cmp = {w: ck.compare_steps(stats["coarse"][w], stats["fine_1ms"][w]) for w in W1}
    R_iso = float(np.sqrt(R["lam"].real / -R["c1"].real))
    fitm = (t1ms >= B_BURN - 1e-9) & (t1ms < B_BURN + 2 * B_WIN - 1e-9)
    dt_f = mf["dt_s"]
    om = R["lam"].imag + R["c1"].imag * R_iso ** 2
    cf = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt_f)
    Hf, H2 = nc.butter2_response(cf, om / (2 * np.pi), dt_f), nc.butter2_response(cf, 2 * om / (2 * np.pi), dt_f)
    s1 = np.sin(2 * np.pi * 0.05 * t1ms); sb = hd.linear_exact(s1, 1e-3)
    templ, budget, persistence, drive_means = {}, {}, {}, {}
    N = net["N"]
    incoming = [[i] + [j for j in range(N) if net["W"][i, j] != 0 and net["G"] > 0] for i in range(N)]
    for a in RATE_ARMS:
        ch = ck.ARM_CH[a]
        # carrier templates on the decimated fine record
        zeta = od[MODAL_OF[a]]
        rows, cr = [], []
        for i in range(N):
            c, info = carrier_control(t1ms, zeta[i], od["f"][ch][i], fitm, W1, R_iso, dt_f, 1e-3)
            cr.append(c); rows.append(info)
        templ[a] = rows; ctrl_r = np.array(cr)
        # constant control through the actual recurrence (fine run's step and initialization)
        const_r = np.array([const_rate_series(float(od["f"][ch][i][fitm].mean()), float(mf["filter_init"][ch][i]),
                                              dt_f, 1e-3, t1ms.size) for i in range(N)])
        an_r = None
        if not coupled and a != "PING":
            an = []
            for i in range(N):
                phi = np.angle(np.mean(zeta[i][fitm] * np.exp(-1j * om * t1ms[fitm])))
                z = R_iso * np.exp(1j * (om * t1ms + phi))
                r = R["r0"] + 2 * np.real(R["g1"] * Hf * z)
                if a.endswith("2"):
                    r = r + R["s11"] * R_iso ** 2 + np.real(R["g20"] * H2 * z ** 2)
                an.append(r)
            an_r = np.array(an)
        grids = {"c": (oc["f"][ch], oc["f"][7], 1e-3), "d": (od["f"][ch], od["f"][7], 1e-3), "h": (of["f"][ch], of["f"][7], 5e-4)}
        chans = {}
        for g, (r, Nd, st) in grids.items():
            D = drive_from_rates(R, net, r, st, Nd)
            chans[g] = {("rate", ""): r / R["ts"], ("drive", "full"): D[("drive", "full")], ("drive", "no_long_range"): D[("drive", "no_long_range")],
                        ("bold", "full"): D[("bold", "full")], ("bold", "no_long_range"): D[("bold", "no_long_range")]}
            if g == "d":
                for v in ("full", "no_long_range"):
                    for w, wm in W1.items():
                        drive_means[f"{a}/{v}/{w}"] = D[("mean", v)][:, wm].mean(1).tolist()
            del D
        ctl = {"carrier": ctrl_r, "const": const_r}
        if an_r is not None:
            ctl["analytic"] = an_r
        ctl_ch = {}
        for k_, r in ctl.items():
            D = drive_from_rates(R, net, r, 1e-3)
            ctl_ch[k_] = {("rate", ""): r / R["ts"], ("drive", "full"): D[("drive", "full")], ("drive", "no_long_range"): D[("drive", "no_long_range")],
                          ("bold", "full"): D[("bold", "full")], ("bold", "no_long_range"): D[("bold", "no_long_range")]}
            del D
        for (kind, v) in chans["d"]:
            for w, wm in W1.items():
                wm05 = W05[w]
                for i in range(N):
                    yd = chans["d"][(kind, v)][i]
                    S = band_amp(yd[wm], 1e-3)
                    Es = band_amp(chans["c"][(kind, v)][i][wm] - yd[wm], 1e-3)
                    Ec = e_cadence(chans["h"][(kind, v)][i][wm05], yd[wm])
                    Ek = band_amp(ctl_ch["const"][(kind, v)][i][wm], 1e-3)
                    ctrl = ctl_ch["carrier"][(kind, v)][i][wm]
                    Ecar = band_amp(ctrl, 1e-3)
                    deps = [i] if (kind == "rate" or v == "no_long_range") else incoming[i]
                    applicable = all(templ[a][j]["applicability"][w]["applicable"] for j in deps)
                    Esum = Es + Ec + Ek + Ecar
                    inj = injection(ctrl, s1[wm], Esum, S, 1e-3, rhs_s_w=sb[wm] if kind == "bold" else None)
                    sep = bool(applicable and S > 10 * Esum and inj["recovered_at_or_below_signal"])
                    rec = dict(S=S, E_step=Es, E_cadence=Ec, E_const=Ek, E_carrier=Ecar, E_sum=Esum,
                               carrier_applicable=applicable, carrier_dependencies=deps, injection=inj,
                               status="separated" if sep else "incomplete",
                               reasons=[r_ for r_, c_ in (("carrier control inapplicable", not applicable),
                                                          ("S <= 10 x error sum", not S > 10 * Esum),
                                                          ("injection not recovered at signal level", not inj["recovered_at_or_below_signal"])) if c_])
                    if "analytic" in ctl_ch:
                        rec["E_carrier_analytic_SL_cycle"] = band_amp(ctl_ch["analytic"][(kind, v)][i][wm], 1e-3)
                    budget[f"{kind}/{a}/{v or '-'}/{w}/node{i}"] = rec
                for i in range(N):
                    y = chans["d"][(kind, v)][i]
                    p1 = nc.band_variance(y[W1["W1"]], 1e-3, BAND); p2 = nc.band_variance(y[W1["W2"]], 1e-3, BAND)
                    persistence[f"{kind}/{a}/{v or '-'}/node{i}"] = dict(P_W1=p1, P_W2=p2, ratio_W2_W1=p2 / p1 if p1 > 0 else None)
        del chans, ctl_ch, ctl
    res = dict(model=name, G=net["G"], m=m_pooled, replica=replica, runs=dict(coarse=mc, fine=mf), analysis_sources=sources(), window_stats=stats, step_comparison=step_cmp,
               window_residuals=window_residuals(R, net, mf), drive_window_means=drive_means,
               templates=templ, budget=budget, persistence=persistence,
               grid_1ms=window_grid(t1ms, 1e-3), grid_0p5ms=window_grid(of["t"], 5e-4),
               analysis_s=time.time() - t1, peak_rss_MB_worker=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    side = os.path.join(ck.OUT, "full_duration_B_runs", f"analysis_{name}_{'G' if coupled else '0'}{b_suffix(replica)}.json")
    json.dump(ck._clean(res), open(side, "w"), indent=1, allow_nan=False)
    return args, res


def main_B(workers):
    cal = calibration("osc_nonoise")
    src = sources()                                                     # provenance at launch
    jobs = [(n, g, cal[n], src) for n in ("NMM1", "NMM2") for g in (False, True)]
    t0 = time.time()
    res = dict(meta=dict(env(), command="../.venv/bin/python network_full.py B --workers 2 (from manuscript/code/ping)",
                         release="0b32699", review="notes/2026-10-12_klaus_network/full_duration_review.md (e9173fb)",
                         launch_sources=src, injection_factors=INJ_FACTORS, band_hz=BAND,
                         previous_records={f: sha(os.path.join(ck.OUT, f)) for f in ("checkpoint.json", "refinement_dt4.json", "refinement_dt16.json")}),
               cases={})
    with ProcessPoolExecutor(workers) as ex:
        for (n, g, _, _), r in ex.map(run_B, jobs):
            tag = f"{n}/{'G' if g else '0'}"
            res["cases"][tag] = r
            sep = sum(v["status"] == "separated" for v in r["budget"].values())
            print("B", tag, "separated", sep, "of", len(r["budget"]), "step W1/W2",
                  r["step_comparison"]["W1"]["overall"], r["step_comparison"]["W2"]["overall"], flush=True)
    res["meta"]["wall_s"] = time.time() - t0
    res["meta"]["peak_rss_MB_parent"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    json.dump(ck._clean(res), open(os.path.join(ck.OUT, "full_duration_B.json"), "w"), indent=1, allow_nan=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("release", choices=["A", "B"]); ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    if a.workers > 2:
        raise SystemExit("the release caps concurrency at two workers")
    main_A(a.workers) if a.release == "A" else main_B(a.workers)
