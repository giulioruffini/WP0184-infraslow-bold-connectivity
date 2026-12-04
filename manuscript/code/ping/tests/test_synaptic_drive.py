"""Synaptic-drive observation (synaptic_drive.py): units, filter, chunking, zero noise, timestamps, alignment."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import noise_compare as nc, synaptic_drive as sd

PT = {n: nc.setup_point(n, "fixed", 0.3) for n in ("NMM1", "NMM2")}


def test_constants_and_units():
    M, b, d = sd.drive_constants(PT["NMM1"])
    assert M == 270 and d == 1 and b == PT["NMM1"]["par"]
    M, b, d = sd.drive_constants(PT["NMM2"])
    eta = PT["NMM2"]["par"]
    assert M == 30 and abs(d - 1 / 0.015) < 1e-12 and abs(b - (eta / 0.015 + eta / 0.0075)) < 1e-9 * abs(b)
    X0 = {n: sd.drive_constants(p)[0] * p["r_eq"] / p["ts"] + sd.drive_constants(p)[1] for n, p in PT.items()}
    assert abs(X0["NMM1"] - 485.951) < 1e-3 and abs(X0["NMM2"] - 1757.732) < 1e-3       # preflight values
    rng = np.random.default_rng(0)
    for n, p in PT.items():
        dW = rng.standard_normal(100) * np.sqrt(nc.DT[n])
        a = sd.step_average_native(2.0, 0.03, dW, nc.DT[n])
        b_ = sd.step_average_physical(2.0, 0.03, dW, nc.DT[n], p["ts"])
        assert np.allclose(a, b_, rtol=1e-13, atol=0)


def test_filter_matches_kernel_biquad_and_known_inputs():
    dt_s = 1e-5
    coef = nc.butter2_lowpass(5.0, dt_s)
    u = np.random.default_rng(1).standard_normal(5000)
    from scipy.signal import lfilter
    y = lfilter(coef[:3], np.r_[1.0, coef[3:]], u)
    bq = getattr(nc._biquad, "py_func", nc._biquad)
    st = np.zeros(2); y2 = np.array([bq(coef, st, x) for x in u])
    assert np.max(np.abs(y - y2)) < 1e-10 * np.max(np.abs(y))       # rounding order differs (7e-12 observed)
    c = np.full(int(5.0 / dt_s), 3.7)                                    # DC: settles to the input
    assert abs(lfilter(coef[:3], np.r_[1.0, coef[3:]], c)[-1] - 3.7) < 1e-6
    t = np.arange(int(40.0 / dt_s)) * dt_s; f0 = 1.0                     # 1 Hz tone: digital gain
    yy = lfilter(coef[:3], np.r_[1.0, coef[3:]], np.sin(2 * np.pi * f0 * t))
    tail = yy[-int(1.0 / dt_s):]
    assert abs((tail.max() - tail.min()) / 2 - np.sqrt(nc.butter2_gain2(coef, f0, dt_s))) < 1e-4


def stored(incs, dtn, nburn, nret, every, chunk=sd.CHUNK, sigma=0.05):
    return sd.filtered_direct(incs, dtn, 1.0, 1.0, sigma, nburn, nret, every, chunk=chunk)[0]


def test_chunks_zero_noise_aggregation():
    dW = np.random.default_rng(2).standard_normal(30000) * np.sqrt(1e-5)
    def src():
        pos = {"k": 0}
        def f(m):
            a = dW[pos["k"]:pos["k"] + m]; pos["k"] += m; return a
        return f
    a = stored(src(), 1e-5, 1000, 29000, 100)
    b = stored(src(), 1e-5, 1000, 29000, 100, chunk=777)
    assert np.allclose(a, b, rtol=0, atol=1e-12 * np.abs(a).max())
    z = stored(lambda m: np.zeros(m), 1e-5, 1000, 29000, 100)
    assert np.all(z == 0)
    c = sd.filtered_direct(src(), 1e-5, 1.0, 1.0, 0.05, 1000, 29000, 100, aggregate=2)[0]
    assert c.size == a.size


def test_alignment_and_timestamps_against_run_pair():
    """An impulse at one step appears in the stored direct input at the same stored sample where the
    filtered PING rate first leaves equilibrium; stored times equal run_pair's."""
    pt = PT["NMM1"]; dt = nc.DT["NMM1"]
    burn, T, store = 0.01, 0.02, 1e-3
    nburn, nret, every = int(round(burn / dt)), int(round(T / dt)), int(round(store / dt))
    k = nburn + 1234
    inc = np.zeros(nburn + nret); inc[k] = np.sqrt(dt)
    def src():
        pos = {"k": 0}
        def f(m):
            a = inc[pos["k"]:pos["k"] + m]; pos["k"] += m; return a
        return f
    o = nc.run_pair(pt, 0.05, dt, burn, T, store, increments=src())
    N = stored(src(), dt, nburn, nret, every)
    o0 = nc.run_pair(pt, 0.05, dt, burn, T, store, increments=lambda m: np.zeros(m))
    dev = np.abs(o["filtered"]["PING"] - o0["filtered"]["PING"])         # impulse response only
    i_rate = int(np.argmax(dev > 0)); i_N = int(np.argmax(np.abs(N) > 0))
    assert i_N == i_rate == (k + 1 - nburn + every - 1) // every
    t = (nburn + every * np.arange(nret // every + 1)) * dt
    assert np.max(np.abs(o["t"] - t)) < 1e-12


def _raises(fn, *a, **k):
    try:
        fn(*a, **k)
    except ValueError:
        return True
    return False


def test_filtered_direct_rejections():
    ok = lambda m: np.zeros(m)
    base = dict(incs=ok, dt_native=1e-5, ts=1.0, d=1.0, sigma_native=0.05, nburn=1000, nret=2000, every=100)
    for bad in (dict(dt_native=0.0), dict(dt_native=np.nan), dict(ts=-1.0), dict(sigma_native=np.inf),
                dict(nburn=0), dict(nret=2.5), dict(every=0), dict(every=300), dict(aggregate=0), dict(aggregate=3),
                dict(chunk=0), dict(chunk=1.5), dict(nburn=True),
                dict(incs=lambda m: np.zeros(m + 1)), dict(incs=lambda m: np.full(m, np.nan))):
        assert _raises(sd.filtered_direct, **dict(base, **bad)), bad
    assert sd.filtered_direct(**base)[0].size == 21


def test_cache_rejections(tmp=None):
    import tempfile, json as _j
    from noise_refine import sha
    tmp = tempfile.mkdtemp()
    n = 11; t = 100.0 + 1e-3 * np.arange(n)
    good = dict(t=t, r=np.ones(n), zeta=np.ones(n, complex), z=np.ones(n, complex), **{"f_" + k: np.ones(n) for k in nc.FILTERED})
    def make(name, **over):
        path = os.path.join(tmp, name + ".npz"); np.savez(path, **dict(good, **over))
        return dict(path=path, sha256=sha(path), bytes=os.path.getsize(path))
    meta = make("good")
    C, dtm = sd.load_cache(meta, n, t, here=tmp)
    assert dtm == 0.0
    assert _raises(sd.load_cache, dict(meta, sha256="0" * 64), n, t, here=tmp)
    assert _raises(sd.load_cache, dict(meta, bytes=meta["bytes"] + 1), n, t, here=tmp)
    assert _raises(sd.load_cache, meta, n + 1, np.r_[t, t[-1] + 1e-3], here=tmp)        # wrong shape
    assert _raises(sd.load_cache, meta, n, t + 1e-6, here=tmp)                          # timestamps
    bad = np.ones(n); bad[3] = np.nan
    assert _raises(sd.load_cache, make("nan", f_PING=bad), n, t, here=tmp)
    badz = np.ones(n, complex); badz[2] = complex(0, np.inf)
    assert _raises(sd.load_cache, make("nanz", z=badz), n, t, here=tmp)
    g = dict(good); g.pop("f_linear")
    sd.load_cache(make("osc", **{}), n, t, here=tmp, fixed=False)
    path = os.path.join(tmp, "nolin.npz"); np.savez(path, **g)
    m2 = dict(path=path, sha256=sha(path), bytes=os.path.getsize(path))
    sd.load_cache(m2, n, t, here=tmp, fixed=False)                                       # osc: no linear arms needed
    assert _raises(sd.load_cache, m2, n, t, here=tmp, fixed=True)
    g = dict(good); g.pop("f_stable"); path = os.path.join(tmp, "miss.npz"); np.savez(path, **g)
    assert _raises(sd.load_cache, dict(path=path, sha256=sha(path), bytes=os.path.getsize(path)), n, t, here=tmp)


def test_mean_guard():
    assert sd.mean_ok(np.array([1.0, 2.0])) == 1.5
    assert sd.mean_ok(np.array([-1.0, 0.5])) is None and sd.mean_ok(np.array([np.nan, 1.0])) is None
    assert sd.mean_ok(np.zeros(3)) is None


if __name__ == "__main__":
    for f in (test_filtered_direct_rejections, test_cache_rejections, test_mean_guard, test_constants_and_units, test_filter_matches_kernel_biquad_and_known_inputs, test_chunks_zero_noise_aggregation,
              test_alignment_and_timestamps_against_run_pair):
        f(); print(f.__name__, "ok")
