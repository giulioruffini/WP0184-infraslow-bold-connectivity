"""RK4 preflight kernel (network82_rk4.py): agreement with an independent NumPy RK4 at 82 regions, chunk invariance,
storage grids, filter recurrence, initial and final states, raw ranges, sender quadrature and nonfinite rejection."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import network82_rk4 as rk, network82_het as h, network82_auto as au, noise_compare as nc, sampler_nb as sn

LOG = {}
_SETUP = {}


def _setup():
    if not _SETUP:
        R, Rs, net, rcsr, _ = h.setup(au.GS["G3star"], 0.0)
        init = h.initial_conditions(R, Rs, net, 401)
        _SETUP.update(R=R, Rs=Rs, net=net, rcsr=rcsr, init=init, scales=rk.state_scales(R, Rs))
    s = _SETUP
    return s["R"], s["Rs"], s["net"], s["rcsr"], s["init"]


def _numpy_rk4(R, Rs, net, X, Z, dt, steps):
    """Independent NumPy RK4: PING with the physical common external input p0 - G m kbar and the SL written out per
    node; both couplings recomputed at all four stages."""
    W, G = net["W"], net["G"]; kbar = W.sum(1).mean(); m = au.M_POOLED; port, gain = 5, 325.0
    node = R["pt"]["node"]; pc = au.PAR - G * m * kbar; ts = R["ts"]
    lam = np.array([S["lam"] for S in Rs]); pb = np.array([S["pb"] for S in Rs]); r0 = np.array([S["r0"] for S in Rs])
    g1 = np.array([S["g1"] for S in Rs]); c1 = np.array([S["c1"] for S in Rs])
    def fx(X):
        r = np.array([sn._sig(x[0] + x[2] + x[4], sn._V0P2) for x in X])
        F = np.array([node["rhs"](x, pc) for x in X]); F[:, port] += gain * G * (W @ r); return F / ts
    def fz(Z):
        return lam * Z + c1 * np.abs(Z) ** 2 * Z + pb * G * (W @ (r0 + 2 * np.real(g1 * Z) - m))
    for _ in range(steps):
        k1 = fx(X); k2 = fx(X + dt / 2 * k1); k3 = fx(X + dt / 2 * k2); k4 = fx(X + dt * k3)
        X = X + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        q1 = fz(Z); q2 = fz(Z + dt / 2 * q1); q3 = fz(Z + dt / 2 * q2); q4 = fz(Z + dt * q3)
        Z = Z + dt / 6 * (q1 + 2 * q2 + 2 * q3 + q4)
    return X, Z


def test_rk4_against_independent_numpy():
    R, Rs, net, rcsr, init = _setup()
    sx, sz = _SETUP["scales"]
    X, Z = np.array(init["x"]), np.array(init["z"])
    for lv, L in rk.LEVELS.items():
        xs, zs = rk._states_rk4(R, Rs, net, rcsr, init, L["dt_s"], 30 * L["dt_s"], every_s=30 * L["dt_s"])
        Xn, Zn = _numpy_rk4(R, Rs, net, X, Z, L["dt_s"], 30)
        ex = np.abs(xs[-1] - Xn); ez = np.abs(zs[-1] - Zn)
        dg = sx < rk.DEGENERATE * sx.max(1, keepdims=True)
        rel = max(float(np.max((ex / sx)[~dg])), float(np.max(ez / sz)))
        dabs = float(np.max(ex[dg])) if dg.any() else 0.0
        LOG[f"numpy_{lv}"] = dict(max_abs_ping=float(ex.max()), max_abs_sl=float(ez.max()), max_scale_normalized=rel,
                                  degenerate_max_abs=dabs, degenerate_max_abs_state=float(np.max(np.abs(Xn[dg]))) if dg.any() else 0.0)
        assert rel < 1e-11, (lv, rel)
        assert dabs < 1e-11, (lv, dabs)                     # degenerate (port) component: absolute


def test_chunk_invariance_and_grids():
    R, Rs, net, rcsr, init = _setup()
    for lv, L in rk.LEVELS.items():
        a = rk.run_rk4(R, Rs, net, rcsr, L["dt_s"], 0.002, 0.001, init, L["store_r"])
        b = rk.run_rk4(R, Rs, net, rcsr, L["dt_s"], 0.002, 0.001, init, L["store_r"], chunk=40)
        for k in ("r", "zp", "zc"):
            assert np.array_equal(a["mem"][k], b["mem"][k]), (lv, k)
        assert np.array_equal(a["final"]["x"], b["final"]["x"]) and np.array_equal(a["window_sender_means"], b["window_sender_means"])
        nr = 4 if lv == "coarse" else 8
        assert a["mem"]["r"].shape == (2, 82, nr) and a["mem"]["zc"].shape == (82, 4)
    dt = rk.LEVELS["fine"]["dt_s"]
    f = rk.run_rk4(R, Rs, net, rcsr, dt, 0.002, 0.001, init, 5e-4)
    c = rk.run_rk4(R, Rs, net, rcsr, dt, 0.002, 0.001, init, 1e-3)
    assert np.array_equal(f["mem"]["r"][:, :, 1::2], c["mem"]["r"])          # 0.5-ms odd samples = 1-ms grid
    assert np.array_equal(f["mem"]["zc"], c["mem"]["zc"])


def test_filter_states_ranges_quadrature():
    R, Rs, net, rcsr, init = _setup()
    dt = rk.LEVELS["coarse"]["dt_s"]; nb, nw = 20, 10                    # burn 1 ms, windows 0.5 ms
    o = rk.run_rk4(R, Rs, net, rcsr, dt, nb * dt, nw * dt, init, dt, store_z=dt * 10)
    xs, zs = rk._states_rk4(R, Rs, net, rcsr, init, dt, (nb + 2 * nw) * dt, every_s=dt)
    A = h.arrays(Rs)
    raw = np.stack([np.array([[sn._sig(x[0] + x[2] + x[4], sn._V0P2) for x in X] for X in xs]),
                    A["r0"][None, :] + 2 * np.real(A["g1"][None, :] * zs)])            # (2, steps, N)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
    init_rate = np.array([sn._sig(x[0] + x[2] + x[4], sn._V0P2) for x in np.array(init["x"])])
    for c, u0 in ((0, init_rate), (1, A["r0"])):
        st = np.array([nc.filter_init(coef, u) for u in u0]); y = np.empty((raw.shape[1], 82))
        for k in range(raw.shape[1]):
            u = raw[c, k]; y[k] = coef[0] * u + st[:, 0]
            st = np.stack([coef[1] * u - coef[3] * y[k] + st[:, 1], coef[2] * u - coef[4] * y[k]], 1)
        assert np.max(np.abs(o["mem"]["r"][c].T - y)) < 1e-14, c
    assert np.array_equal(o["final"]["x"], xs[-1]) and np.array_equal(o["final"]["z"], zs[-1])
    ret = raw[:, nb:nb + 2 * nw]
    assert np.array_equal(o["raw_rate_min"], ret.min(1)) and np.array_equal(o["raw_rate_max"], ret.max(1))
    assert np.all(o["raw_negative_count"] == 0) and np.all(o["raw_above_max_count"] == 0)
    sender = np.stack([raw[0], A["a0"][None, :] + 2 * np.real(A["dq"][None, :] * zs)])  # steps k = nb .. nb+2nw-1 hold t in (a, b]
    for w in range(2):
        ref = sender[:, nb + w * nw:nb + (w + 1) * nw].mean(1)
        assert np.max(np.abs(o["window_sender_means"][w] - ref)) < 1e-14, w
    assert np.allclose(o["mem"]["zp"][:, -1], [np.vdot(Rs[i]["p"], xs[-1][i] - Rs[i]["x0"]) for i in range(82)], rtol=1e-12)


def test_nonfinite_rejected():
    R, Rs, net, rcsr, init = _setup()
    bad = dict(x=np.array(init["x"]).copy(), z=np.array(init["z"]).copy()); bad["x"][3, 1] = np.nan
    try:
        rk.run_rk4(R, Rs, net, rcsr, 5e-5, 0.002, 0.001, bad, 1e-3); assert False
    except FloatingPointError:
        pass
    bad = dict(x=np.array(init["x"]).copy(), z=np.array(init["z"]).copy()); bad["z"][5] = np.inf
    try:
        rk.run_rk4(R, Rs, net, rcsr, 5e-5, 0.002, 0.001, bad, 1e-3); assert False
    except FloatingPointError:
        pass
    try:
        rk.run_rk4(R, Rs, net, rcsr, 5e-5, 0.0021, 0.001, init, 1e-3); assert False
    except ValueError:
        pass


if __name__ == "__main__":
    import json, time
    res = {}
    for t in (test_rk4_against_independent_numpy, test_chunk_invariance_and_grids, test_filter_states_ranges_quadrature, test_nonfinite_rejected):
        t0 = time.time()
        try:
            t(); res[t.__name__] = dict(status="pass", s=round(time.time() - t0, 1))
        except Exception as e:                               # assertion or error: recorded, then nonzero exit
            res[t.__name__] = dict(status="FAIL", error=repr(e), s=round(time.time() - t0, 1))
        print(t.__name__, res[t.__name__], flush=True)
    res["log"] = LOG
    print(json.dumps(res, indent=1))
    sys.exit(1 if any(isinstance(v, dict) and v.get("status") != "pass" for k, v in res.items() if k.startswith("test_")) else 0)
