"""82-region fixed point with noise: full PING against its coupled Jacobian dynamics (release
notes/2026-10-13_kaiti_replay/pilot82_review.md, 302b7ca).

Structure: ENIGMA HCP SC, 68 DK cortical + 14 subcortical (data/sc_enigma82/, from literal c2d9374), divided by its
spectral radius (the motif convention). Nodes: NMM1 or NMM2 at the fixed-point operating point (Re lambda = -0.3 /s),
sigma0, frozen noisy calibration mean m (checkpoint.json), compensation -G W m, native ports and drive accounting
unchanged. Couplings: G* and G_hi = 0.8 G_crit from Kaiti's linear audit. Compensated tonic inputs are signed effective
inputs (negative = inhibition or reduced excitability); their sign is recorded, not rejected. Where compensation is
inhibitory the drive X = [M r + b - G W m + G W r]/t_s + N is a signed effective-drive convention, kept for arithmetic
continuity; it is then not literally an excitatory-synapse activity sum.

Arms on identical node-wise physical increments (stochastic Heun, coupling at both stages):
  PING      dx_i = [F(x_i)/t_s + b v_i] dt + L dW_i,  v_i = G sum_j W_ij (a(x_j) - m_j)
  Jacobian  dy_i = [J_i y_i + b G sum_j W_ij d_j . y_j] dt + L dW_i  at the solved coupled equilibrium x*,
            J_i the local block of the coupled Jacobian, d_j the sender gradient at x*_j (block-structured action,
            no dense (82 n)^2 product).
Observations after the 5-Hz anti-alias filter, stored every 1 ms: PING rate; Jacobian rate through the first-order
map r*_i + a*_i . y_i and through the original map r(x*_i + y_i) (identical in NMM2); the direct input d sigma dW/dt.

    ../.venv/bin/python network82.py timing
"""
import argparse, hashlib, json, os, platform, resource, time
import numpy as np
import numba, scipy
from numba import njit
import nodes, noise_compare as nc, noise_ensemble as ne, network_fields as nfd, network_compare as nk
import network_checkpoint as ck, synaptic_drive as sd, sampler_nb as sn
from noise_refine import sha, SOURCES

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data", "sc_enigma82")
OUT = os.path.join(HERE, "..", "..", "..", "notes", "2026-10-13_klaus_pilot82")
SC_SHA256 = "ee3825eed9d83786fbfa4804c13c78ef4b94267ad48b517e2a732f2c05300634"
LABELS_SHA256 = "331333840228ccb9489d7b63f6d12c08bef9ee12ec0fbe95e27b7d86759ce97a"
AUDIT = os.path.join(HERE, "..", "..", "..", "notes", "2026-10-13_kaiti_replay", "pilot82_linear_audit.json")
CONDITION = "fixed_noise"
STEPS = {"NMM1": (1e-5, 5e-6), "NMM2": (5e-6, 2.5e-6)}
CH = ("PING", "Jlin", "Jnl", "direct")


# ------------------------------------------------------------------ structure -----------------
def load_sc82():
    """Pinned SC and labels; returns W / rho(W), labels and provenance."""
    pm, pl = os.path.join(DATA, "strucMatrix_with_sctx.csv"), os.path.join(DATA, "strucLabels_with_sctx.csv")
    if sha(pm) != SC_SHA256 or sha(pl) != LABELS_SHA256:
        raise ValueError("SC or label file differs from the pinned c2d9374 bytes")
    W = np.loadtxt(pm, delimiter=",")
    labels = open(pl).read().strip().split(",")
    if W.shape != (82, 82) or len(labels) != 82 or len(set(labels)) != 82:
        raise ValueError("expected 82 distinct regions")
    if not (np.array_equal(W, W.T) and np.all(np.diag(W) == 0) and np.all(W >= 0)):
        raise ValueError("SC must be symmetric, nonnegative, with zero diagonal")
    if not (all(l.startswith(("L_", "R_")) for l in labels[:68]) and not any("_" in l for l in labels[68:])):
        raise ValueError("label order must be 68 cortical then 14 subcortical")
    rho = float(np.max(np.abs(np.linalg.eigvalsh(W))))
    return W / rho, labels, dict(sc_sha256=SC_SHA256, labels_sha256=LABELS_SHA256, source_commit="c2d9374", rho=rho)


def couplings(name):
    """G* (motifs) and G_hi = 0.8 G_crit from the linear audit (K, 2026-10-13: signed effective inputs are allowed,
    so the earlier positive-tonic cap no longer limits G)."""
    a = json.load(open(AUDIT))["models"][name]
    return {"G*": nk.G_NONZERO[name], "G_hi": 0.8 * a["first_critical_G"]}


def setup_hashes():
    return dict(checkpoint_json=sha(os.path.join(ck.OUT, "checkpoint.json")), linear_audit_json=sha(AUDIT),
                sc=SC_SHA256, labels=LABELS_SHA256)


def check_setup(eq):
    """Reject a setup before integration: no retuning of a failed point. The sign of the compensated tonic input
    is recorded, not checked: negative effective inputs are inhibition or reduced excitability (K, 2026-10-13)."""
    bad = []
    if not eq["newton_converged"]:
        bad.append("Newton not converged")
    if not eq["x_star_finite"]:
        bad.append("nonfinite equilibrium")
    if not eq["spectrum_finite"]:
        bad.append("nonfinite spectrum")
    if not (eq["residual_relative"] <= 1e-10):
        bad.append(f"relative residual {eq['residual_relative']:.3g} > 1e-10")
    if not eq["stable"]:
        bad.append("coupled equilibrium not stable")
    if not eq["rates_positive"]:
        bad.append("nonpositive MPR equilibrium rate")
    if bad:
        raise ValueError("setup rejected: " + "; ".join(bad))


def build82(name, G):
    """Network at the fixed-point operating point with the frozen noisy calibration mean; solved and checked
    equilibrium with its full spectrum."""
    W, labels, prov = load_sc82()
    R = nk.reduced_setup(name, CONDITION)
    cal = json.load(open(os.path.join(ck.OUT, "checkpoint.json")))["calibration"][f"{name}/{CONDITION}"]
    m = cal["m_pooled"]
    net = nfd.make_network(name, W, G, np.full(82, m), R["pt"]["par"])
    xs, res, ev, ok = nk.coupled_equilibrium(net, np.tile(R["x0"], 82))
    X = xs.reshape(82, -1)
    F = nfd.rhs(net, xs); J = nfd.jac(net, xs)
    scale = max(1.0, float(np.max(np.abs(J) @ np.abs(xs))))
    tonic = ck.compensated_tonic(name, G, net["W"], np.array(net["m"]), float(R["pt"]["par"]))
    tmin = min(tonic["P2_input_p"]) if name == "NMM1" else min(tonic["eta_E"])
    eq = dict(model=name, G=G, m=m, par=float(R["pt"]["par"]), sigma_native=ck.sigma_of(name, CONDITION),
              newton_converged=bool(ok), x_star_finite=bool(np.all(np.isfinite(xs))),
              residual_abs_per_s=float(np.max(np.abs(F))), residual_relative=float(np.max(np.abs(F)) / scale),
              spectrum=[[float(z.real), float(z.imag)] for z in ev], max_real_eig_per_s=float(ev.real.max()),
              spectrum_finite=bool(np.all(np.isfinite(ev))), stable=bool(ev.real.max() < 0), n_eig=int(ev.size), x_star=X.tolist(),
              rates_positive=bool(name == "NMM1" or (np.all(X[:, 0] > 0) and np.all(X[:, 2] > 0))),
              tonic_min=float(tmin), tonic_name="P2_input_p" if name == "NMM1" else "eta_E", tonic_positive=bool(tmin > 0), tonic_negative_nodes=int(np.sum(np.array(tonic["P2_input_p"] if name == "NMM1" else tonic["eta_E"]) <= 0)),
              sender_spread=float(np.ptp(nfd.sender(net, X))), hashes=setup_hashes())
    check_setup(eq)
    return R, net, xs, eq, prov, labels


def jac_blocks(net, xs):
    """Local blocks J_i (per second) and sender gradients d_i at x*; J_net y = J_i y_i + port coupling."""
    X = xs.reshape(net["N"], net["n"])
    Jb = np.array([net["node"]["jac"](X[i], net["par"][i]) / net["ts"] for i in range(net["N"])])
    D = np.array([nfd._dsender(net, X[i]) for i in range(net["N"])])
    return Jb, D


@njit(cache=True)
def _jac_action(Y, Jb, D, W, G, port, gain, ts, out, s):
    N, n = Y.shape
    for j in range(N):
        acc = 0.0
        for k in range(n):
            acc += D[j, k] * Y[j, k]
        s[j] = acc
    for i in range(N):
        for r in range(n):
            acc = 0.0
            for c in range(n):
                acc += Jb[i, r, c] * Y[i, c]
            out[i, r] = acc
        v = 0.0
        for j in range(N):
            v += W[i, j] * s[j]
        out[i, port] += gain * G * v / ts


def jac_action(net, Jb, D, Y):
    out = np.empty_like(Y); s = np.empty(Y.shape[0])
    _jac_action(np.ascontiguousarray(Y), Jb, D, np.ascontiguousarray(net["W"]), net["G"], nfd.SPEC[net["name"]]["port"],
                nfd.SPEC[net["name"]]["port_gain"], net["ts"], out, s)
    return out


# ------------------------------------------------------------------ kernel --------------------
@njit(cache=True)
def fixed82_chunk(model, X, Y, par, ts, dt, dW, W, G, m, port, gain, Ls, Jb, D, xstar, rstar, astar, sstar,
                  dcoef, coef, fst, k0, every, out_f, nst, k_ret0, k_ret1, asum, rmin, rmax, nneg):
    """Advance PING and Jacobian arms over dW.shape[0] steps from global step k0; store filtered channels
    (PING, Jlin, Jnl, direct) when (step + 1) % every == 0. Over retained steps accumulate the transmitted
    signal of each arm (PING a(x), Jacobian a(x*) + d.y) and raw extrema/negative counts of the three rates.
    Returns (status, nst): 0 ok, 1 non-finite, 2 nonpositive MPR rate."""
    N, n = X.shape
    f = np.empty(n); a = np.empty(N); s = np.empty(N)
    F0 = np.empty((N, n)); F1 = np.empty((N, n)); XP = np.empty((N, n))
    G0 = np.empty((N, n)); G1 = np.empty((N, n)); YP = np.empty((N, n))
    comp = np.empty(4); last = np.empty((4, N))
    for jstep in range(dW.shape[0]):
        step = k0 + jstep
        nk._ping_drift(model, X, par, ts, W, G, m, port, gain, F0, f, a)
        _jac_action(Y, Jb, D, W, G, port, gain, ts, G0, s)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + F0[i, k] * dt + Ls[k] * dW[jstep, i]
                YP[i, k] = Y[i, k] + G0[i, k] * dt + Ls[k] * dW[jstep, i]
        nk._ping_drift(model, XP, par, ts, W, G, m, port, gain, F1, f, a)
        _jac_action(YP, Jb, D, W, G, port, gain, ts, G1, s)
        for i in range(N):
            for k in range(n):
                X[i, k] = X[i, k] + 0.5 * (F0[i, k] + F1[i, k]) * dt + Ls[k] * dW[jstep, i]
                Y[i, k] = Y[i, k] + 0.5 * (G0[i, k] + G1[i, k]) * dt + Ls[k] * dW[jstep, i]
                if not (np.isfinite(X[i, k]) and np.isfinite(Y[i, k])):
                    return 1, nst
            if model == 2 and (X[i, 0] <= 0.0 or X[i, 2] <= 0.0):
                return 2, nst
        retained = step >= k_ret0 and step < k_ret1
        for i in range(N):
            comp[0] = nk._rate(model, X[i])
            rl = rstar[i]
            for k in range(n):
                rl += astar[i, k] * Y[i, k]
            comp[1] = rl
            if model == 1:
                comp[2] = sn._sig(xstar[i, 0] + Y[i, 0] + xstar[i, 2] + Y[i, 2] + xstar[i, 4] + Y[i, 4], sn._V0P2)
            else:
                comp[2] = xstar[i, 0] + Y[i, 0]
            comp[3] = dcoef * dW[jstep, i] / dt
            for c in range(4):
                last[c, i] = nk._biquad(coef, fst[c, i], comp[c])
            if retained:
                for c in range(3):
                    if comp[c] < rmin[c, i]:
                        rmin[c, i] = comp[c]
                    if comp[c] > rmax[c, i]:
                        rmax[c, i] = comp[c]
                    if comp[c] < 0.0:
                        nneg[c, i] += 1
                asum[0, i] += nk._sender(model, X[i])
                sl = 0.0
                for k in range(n):
                    sl += D[i, k] * Y[i, k]
                asum[1, i] += sstar[i] + sl
        if (step + 1) % every == 0:
            for c in range(4):
                for i in range(N):
                    out_f[c, i, nst] = last[c, i]
            nst += 1
    return 0, nst


def run82(R, net, sigma_native, dt_s, burn_s, T_s, incs, agg, x_star, chunk=200_000, store_s=nk.STORE_S):
    """Integrate both arms from the solved equilibrium on increments incs(m, agg) -> m x N of variance dt_s.
    Stored samples are taken at t = k store_s, k >= 1; the retained statistics use samples with t in
    [burn, burn + T). The sender sums are right-endpoint quadrature over the accepted states of the steps
    ending in (burn, burn + T]."""
    name, N, n = R["name"], net["N"], R["n"]
    for nm, v in (("agg", agg), ("chunk", chunk)):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, np.integer)) or v < 1:
            raise ValueError(f"{nm} must be a positive integer")
    xs_chk = np.asarray(x_star, float)
    if xs_chk.size != N * n or not np.all(np.isfinite(xs_chk)):
        raise ValueError(f"x_star must be finite with {N * n} entries")
    for nm, v in (("dt_s", dt_s), ("burn_s", burn_s), ("T_s", T_s), ("store_s", store_s)):
        if not (np.isfinite(v) and v > 0):
            raise ValueError(f"{nm} must be finite and positive")
    if not (np.isfinite(sigma_native) and sigma_native >= 0):
        raise ValueError("sigma_native must be finite and nonnegative")
    if net["name"] != name or np.ptp(net["par"]) != 0 or net["par"][0] != R["pt"]["par"]:
        raise ValueError("homogeneous network at the setup's parameter required")
    def steps(x):
        k = x / dt_s
        if abs(k - round(k)) > 1e-6:
            raise ValueError(f"{x} s is not a whole number of steps")
        return int(round(k))
    nburn, nret, every = steps(burn_s), steps(T_s), steps(store_s)
    if min(nburn, nret, every) < 1:
        raise ValueError("burn-in, retention and storage interval must each be at least one step")
    if nburn % every or nret % every:
        raise ValueError("burn-in and retention must be whole storage intervals")
    nsteps = nburn + nret; nout = nsteps // every
    W = np.ascontiguousarray(net["W"]); m = np.array(net["m"], float)
    Ls, _, _ = nk.physical_noise(R, sigma_native)
    _, _, dphys = sd.drive_constants(dict(R["pt"], par=float(net["par"][0])))
    dcoef = dphys * sigma_native * np.sqrt(R["ts"])
    xs = np.asarray(x_star, float).reshape(N, n)
    Jb, D = jac_blocks(net, xs)
    astar = np.array([nc.rate_gradient(name, xs[i]) for i in range(N)])
    rstar = nfd.rate_observation(net, xs).astype(float)
    sstar = nfd.sender(net, xs).astype(float)
    X = xs.copy(); Y = np.zeros((N, n))
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt_s)
    fst = np.zeros((4, N, 2))
    for i in range(N):
        for c in range(3):
            fst[c, i] = nc.filter_init(coef, rstar[i])
    out_f = np.empty((4, N, nout))
    asum = np.zeros((2, N)); rmin = np.full((3, N), np.inf); rmax = np.full((3, N), -np.inf); nneg = np.zeros((3, N), np.int64)
    model = nc.MODEL_ID[name]; nst = 0; k = 0
    while k < nsteps:
        mm = min(chunk, nsteps - k)
        dW = np.ascontiguousarray(incs(mm, agg), dtype=float)
        if dW.shape != (mm, N) or not np.all(np.isfinite(dW)):
            raise ValueError(f"increments must be finite with shape ({mm}, {N})")
        st, nst = fixed82_chunk(model, X, Y, float(net["par"][0]), R["ts"], dt_s, dW, W, net["G"], m,
                                nfd.SPEC[name]["port"], nfd.SPEC[name]["port_gain"], Ls, Jb, D, xs, rstar, astar, sstar,
                                dcoef, coef, fst, k, every, out_f, nst, nburn, nburn + nret, asum, rmin, rmax, nneg)
        if st:
            raise FloatingPointError(f"{name}: guard failed ({st}) in chunk at step {k}")
        k += mm
    if nst != nout:
        raise RuntimeError(f"stored {nst}, expected {nout}")
    t = (np.arange(nout) + 1) * store_s
    return dict(t=t, f=out_f, retained=(t >= burn_s - 1e-12) & (t < burn_s + T_s - 1e-12), a_mean=asum / nret,
                raw_rate_min=rmin, raw_rate_max=rmax, raw_negative_count=nneg, n_retained_steps=nret, dcoef=dcoef,
                filter_coef=coef.tolist(), final=dict(x=X.copy(), y=Y.copy()))


def reference_steps(R, net, sigma_native, dt_s, dW, x_star):
    """Plain NumPy Heun with the assembled dense Jacobian (tests only); returns final X and Y."""
    N, n = net["N"], R["n"]
    Ls, _, _ = nk.physical_noise(R, sigma_native)
    J = nfd.jac(net, np.asarray(x_star, float))
    X = np.asarray(x_star, float).copy(); Y = np.zeros(N * n)
    for d in dW:
        L = np.kron(d, Ls)
        f0 = nfd.rhs(net, X); xp = X + f0 * dt_s + L; X = X + 0.5 * (f0 + nfd.rhs(net, xp)) * dt_s + L
        g0 = J @ Y; yp = Y + g0 * dt_s + L; Y = Y + 0.5 * (g0 + J @ yp) * dt_s + L
    return X.reshape(N, n), Y.reshape(N, n)


# ------------------------------------------------------------------ timing preflight ----------
def sources():
    return {f: sha(os.path.join(HERE, f)) for f in SOURCES + ("network_fields.py", "network_compare.py", "network_checkpoint.py",
            "network82.py", "hemodynamics.py", "synaptic_drive.py")}


def timing_one(name, gname, G, dt, replica=401):
    R, net, xs, eq, prov, labels = build82(name, G)
    sig = ck.sigma_of(name, CONDITION)
    h = STEPS[name][1]                                        # path increments at the half step; the step sums two
    agg = int(round(dt / h))
    incs = nk.increment_source(name, CONDITION, replica, 82, h)
    t0 = time.time()
    run82(R, net, sig, dt, 0.01, 0.01, nk.increment_source(name, CONDITION, replica, 82, h), agg, xs)
    warm = time.time() - t0
    r0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    t0 = time.time()
    o = run82(R, net, sig, dt, 0.5, 0.5, incs, agg, xs)
    wall = time.time() - t0
    nsteps = int(round(1.0 / dt)); full = int(round(1100.0 / dt))
    bytes_1100 = o["f"][:, :, :1].nbytes * 1_100_000 + 8 * 1_100_000
    return dict(model=name, coupling=gname, G=G, dt_s=dt, equilibrium=eq, warmup_including_compile_s=warm,
                integration_1s_wall_s=wall, us_per_step=wall / nsteps * 1e6, projected_1100s_wall_h=wall / nsteps * full / 3600,
                projected_cache_GB_1100s=bytes_1100 / 1e9, peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
                rss_before_run_MB=r0 / 1e6, finite=bool(np.all(np.isfinite(o["f"]))),
                raw_negative_count_total=int(o["raw_negative_count"].sum()),
                increments=dict(stream="[20261012, model, 0, node, 401, 73]", path_increment_variance_s=h, agg=agg))


def main_timing(only=None, tag="timing82"):
    os.makedirs(OUT, exist_ok=True)
    import subprocess
    head = subprocess.run(["git", "-C", HERE, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(["git", "-C", HERE, "status", "--porcelain", "--", "."], capture_output=True, text=True).stdout
    launch = dict(started=time.strftime("%Y-%m-%d %H:%M:%S %Z"), git_head=head, ping_tree_clean=not dirty.strip(),
                  sources=sources(), data=dict(sc=sha(os.path.join(DATA, "strucMatrix_with_sctx.csv")),
                                               labels=sha(os.path.join(DATA, "strucLabels_with_sctx.csv"))),
                  checkpoint_json=sha(os.path.join(ck.OUT, "checkpoint.json")), linear_audit_json=sha(AUDIT))
    json.dump(launch, open(os.path.join(OUT, f"{tag}_launch.json"), "w"), indent=1)
    runs = []
    for name in ("NMM1", "NMM2"):
        for gname, G in couplings(name).items():
            if only and f"{name}:{gname}" not in only:
                continue
            for dt in STEPS[name]:
                r = timing_one(name, gname, G, dt); runs.append(r)
                print(name, gname, round(G, 6), dt, "stable", r["equilibrium"]["stable"], round(r["equilibrium"]["max_real_eig_per_s"], 5),
                      "tonic_min", round(r["equilibrium"]["tonic_min"], 5), "us/step", round(r["us_per_step"], 2),
                      "1100s h", round(r["projected_1100s_wall_h"], 2), flush=True)
    res = dict(meta=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__, numba=numba.__version__,
                         release="302b7ca", launch=launch, sources_at_write=sources(), structure=load_sc82()[2],
                         command="../.venv/bin/python network82.py timing (from manuscript/code/ping)",
                         scope="cost and implementation checks only; no FC or stationarity result"), runs=runs)
    json.dump(ck._clean(res), open(os.path.join(OUT, f"{tag}.json"), "w"), indent=1, allow_nan=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("mode", choices=("timing",))
    ap.add_argument("--only", nargs="*", help="model:coupling selections, e.g. NMM2:G_hi"); ap.add_argument("--tag", default="timing82")
    a = ap.parse_args()
    main_timing(a.only, a.tag)
