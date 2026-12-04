"""Stage A coarse-step screen (staged_revision.md, Kaiti, d1d7aaa): NMM1, alpha = 0, 3G*, IC 401, zero noise, RK4 at
1, 0.5 and 0.25 ms for 2100 s, compared with the saved 25-us and 12.5-us IC-401 records. One development trajectory;
not an ensemble-equivalence result.

Integration: network82_rk4.run_rk4 unchanged through its explicit dt argument (all-stage coupling, accepted-step 5-Hz
filter with coefficients for each step). Storage: rates and modal coordinates at 1 ms for 1 ms; rates at 0.5 ms and
modal coordinates at 1 ms for 0.5 and 0.25 ms (their 1-ms rates are the exact decimation [..., 1::2]). No interpolated
0.5-ms channel exists for the 1-ms run, so its cadence check is unassessed.

Analysis (lean; no carrier template or injection, which are outside this release): every record, candidate or
reference, is reduced once to per-node primary-band Hann coefficients of rate, full/local drive and full/local BOLD on
the 1-ms grid, with network82_auto._obs / spec / stats_from_coeffs / modal_window and network_checkpoint.compare_steps
unchanged. Candidate-versus-reference outputs: compare_steps verdict quantities, signed power differences, FC
differences, same-IC band-difference amplitudes. Per record: E_const through the record's own filter cadence, E_cadence
where a 0.5-ms channel exists, demodulated envelope/phase/PLV/locking (sequence.md definitions), and spectra.
Numerical diagnostics: RK4 modified eigenvalues, digital filter response, constant and periodic-waveform checks.
Frozen modules are imported, never modified or patched. Directories are explicit arguments for tests.
    ../.venv/bin/python network82_coarse_screen_launch.py "<authorization text>"
"""
import json, os, time, resource
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import numpy as np
from scipy.signal import lfilter
import network82_het as h
import network82_rk4 as rk
import network82_rk4_run as rr
import network82_rk4_refine as rf
import network82_auto as au
from network82_auto import ck, nc, nfu, sn, sha, _steps, STORE_Z, BURN, WIN, ARMS, NAME

HERE = au.HERE
LEVELS = {"h1ms": dict(dt_s=1e-3, store_r=1e-3), "h0p5ms": dict(dt_s=5e-4, store_r=5e-4), "h0p25ms": dict(dt_s=2.5e-4, store_r=5e-4)}
DIRS = dict(out=os.path.join(rk.OUT, "coarse_screen"), cache=os.path.join(au.ne.CACHE, "rk4_82_coarse_screen"))
REF = dict(us25=dict(loader="rr.load('fine')", dirs=rr.DIRS), us12p5=dict(loader="rf.load", dirs=rf.DIRS))
RELEASE = os.path.join(au.NOTES, "2026-10-16_kaiti_statistical_steps", "staged_revision.md")
PROTOCOL = os.path.join(au.NOTES, "2026-10-16_kaiti_statistical_steps", "protocol.md")
PREFLIGHT = os.path.join(DIRS["out"], "preflight_coarse_screen.json")
LOAD_FACTOR = 1.35
ANALYSIS_RESERVE_H = 0.5
CAPS = dict(workers=2, project_workers=2, storage_GB=40.0, integration_hours=1.0, elapsed_hours=2.0, analysis_memory_GB=40.0)
ALPHA, GTAG, IC = rr.ALPHA, rr.GTAG, rr.IC
LOCK_PLV, LOCK_DF_HZ, COVER_FRAC, OSC_FRAC, LP_HZ = 0.95, 1e-4, 0.05, 0.1, 1.0
SAMPLE_FREQS_HZ = [0.01, 0.05, 0.1, 1.0, 5.0, 32.0, 64.0, 128.0, 250.0]


# ------------------------------------------------------------------ identity and pins ---------
def tag(level):
    return f"rk4_82_{NAME}_a{ALPHA:g}_{GTAG}_ic{IC}_{level}"


def paths(level, dirs=DIRS):
    tg = tag(level)
    return {k: os.path.join(dirs["cache"], f"{tg}_{k}.npy") for k in ("r", "zp", "zc")}, os.path.join(dirs["out"], tg + ".json")


def reference_pins(ref=REF):
    """Sidecar bytes and recorded cache hashes of the two saved fine records."""
    out = {}
    for key, side in (("us25", rr.paths("fine", ref["us25"]["dirs"])[1]), ("us12p5", rf.paths(ref["us12p5"]["dirs"])[1])):
        m = json.load(open(side))
        out[key] = dict(tag=m["tag"], sidecar=os.path.relpath(side, HERE), sidecar_sha256=sha(side),
                        caches={k: c["sha256"] for k, c in m["caches"].items()})
    return out


def sources():
    s = rf.sources()
    s["network82_coarse_screen.py"] = sha(os.path.join(HERE, "network82_coarse_screen.py"))
    return s


def pins(ref=REF):
    p = rr.pins()
    p["sources"] = sources()
    for k, f in (("staged_revision", RELEASE), ("statistical_steps_protocol", PROTOCOL), ("rk4_refinement_protocol", rf.RELEASE)):
        p["inputs"][k] = sha(f) if os.path.exists(f) else None
    p["reference"] = reference_pins(ref)
    return p


def check_pins(launch, ref=REF):
    now = pins(ref)
    bad = [f"{g}/{k}" for g in ("sources", "inputs", "setup") for k in sorted(set(now[g]) | set(launch.get(g, {})))
           if now[g].get(k) != launch.get(g, {}).get(k)]
    if now["reference"] != launch.get("reference"):
        bad.append("reference")
    wr = launch.get("wrapper") or {}
    wp = os.path.join(HERE, wr.get("path", ""))
    if not wr.get("path") or not os.path.isfile(wp) or sha(wp) != wr.get("sha256"):
        bad.append(f"wrapper/{wr.get('path')}")
    if bad:
        raise RuntimeError(f"pinned sources, inputs, setup or reference changed since launch: {bad}")


def identity(level, burn=BURN, win=WIN):
    L = LEVELS[level]
    return dict(model=NAME, alpha=ALPHA, coupling=GTAG, G=au.GS[GTAG], p0=au.PAR, m=au.M_POOLED, ic=IC, level=level, solver=rr.SOLVER,
                dt_s=L["dt_s"], filter_cadence_s=L["dt_s"], store_rate_s=L["store_r"], store_modal_s=STORE_Z, burn_s=burn,
                window_s=win, arms=list(ARMS), time_axis=au.TIME_META, sc_sha256=au.n82.SC_SHA256, labels_sha256=au.n82.LABELS_SHA256,
                role="coarse-step screen candidate (Stage A, development record)")


def expected_arrays(level, burn=BURN, win=WIN, N=82):
    T = burn + 2 * win
    return dict(r=([2, N, _steps(T, LEVELS[level]["store_r"])], "float64"), zp=([N, _steps(T, STORE_Z)], "complex128"),
                zc=([N, _steps(T, STORE_Z)], "complex128"))


def run_bytes(burn=BURN, win=WIN, N=82):
    return sum(int(np.prod(s)) * (8 if d == "float64" else 16) for lv in LEVELS for s, d in expected_arrays(lv, burn, win, N).values())


# ------------------------------------------------------------------ integration ---------------
def integrate(level, launch, dirs=DIRS, ref=REF, burn=BURN, win=WIN):
    os.makedirs(dirs["cache"], exist_ok=True); os.makedirs(dirs["out"], exist_ok=True)
    arr, side = paths(level, dirs)
    if any(os.path.exists(p) for p in list(arr.values()) + [side]):
        raise RuntimeError(f"refusing to overwrite {tag(level)}")
    check_pins(launch, ref)
    L = LEVELS[level]
    R, Rs, net, rcsr, prov = h.setup(au.GS[GTAG], ALPHA)
    init = h.initial_conditions(R, Rs, net, IC)
    N = net["N"]; ident = identity(level, burn, win)
    shapes = {k: v[0] for k, v in expected_arrays(level, burn, win, N).items()}
    t0 = time.time()
    try:
        mm = {k: np.lib.format.open_memmap(arr[k], "w+", np.float64 if k == "r" else np.complex128, tuple(shapes[k])) for k in arr}
        def sink(kind, start, block):
            mm[kind][..., start:start + block.shape[-1]] = block
        o = rk.run_rk4(R, Rs, net, rcsr, L["dt_s"], burn, win, init, L["store_r"], STORE_Z, sink)
        for v in mm.values():
            v.flush()
        del mm
    except Exception as e:
        json.dump(ck._clean(dict(tag=tag(level), status="failed", error=repr(e), identity=ident, launch=launch, elapsed_s=time.time() - t0,
                                 allocated_bytes=sum(os.path.getsize(p) for p in arr.values() if os.path.exists(p)),
                                 note="partial arrays are not valid data; no automatic restart")), open(side, "w"), indent=1)
        raise
    caches = {k: dict(path=os.path.relpath(p, HERE), sha256=sha(p), bytes=os.path.getsize(p)) for k, p in arr.items()}
    meta = dict(tag=tag(level), status="complete", identity=ident, launch=launch, structure=prov, wall_s=time.time() - t0, caches=caches,
                reduction=h.reduction_record(R, Rs, net), shapes=shapes, filter_coefficients=np.asarray(o["filter_coef"]).tolist(),
                initial=dict(x=np.asarray(init["x"]).tolist(), z=[[c.real, c.imag] for c in init["z"]], phases=init["phases"],
                             radii_over_R=init["radii_over_R"], R_cycle=init["R_cycle"]),
                window_sender_means=dict(PING=o["window_sender_means"][:, 0].tolist(), SL=o["window_sender_means"][:, 1].tolist()),
                raw_rate_min=o["raw_rate_min"].tolist(), raw_rate_max=o["raw_rate_max"].tolist(),
                raw_negative_count=o["raw_negative_count"].tolist(), raw_above_max_count=o["raw_above_max_count"].tolist(),
                rate_max_bound=o["rate_max_bound"], filter_initialization=o["filter_init"],
                final_state=dict(x=o["final"]["x"].tolist(), z=[[c.real, c.imag] for c in o["final"]["z"]]),
                peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    json.dump(ck._clean(meta), open(side, "w"), indent=1, allow_nan=False)
    return meta


def load(level, dirs=DIRS, ref=REF, burn=BURN, win=WIN, block=1_000_000):
    """A candidate record: status, pins, identity, filter coefficients for its step, reduction, initial state, exact
    filter initialization, shapes, dtypes, path, size, hash and a chunked finiteness scan."""
    arr, side = paths(level, dirs)
    meta = json.load(open(side))
    if meta.get("status") != "complete":
        raise RuntimeError(f"{meta['tag']}: status {meta.get('status')!r}")
    check_pins(meta["launch"], ref)
    if not au._same(meta["identity"], identity(level, burn, win)):
        raise RuntimeError(f"{meta['tag']}: identity differs from the specified setting")
    if not np.array_equal(np.array(meta["filter_coefficients"]), nc.butter2_lowpass(nc.AA_CUTOFF_HZ, LEVELS[level]["dt_s"])):
        raise RuntimeError(f"{meta['tag']}: filter coefficients do not match the recorded step")
    R, Rs, net, _, _ = h.setup(au.GS[GTAG], ALPHA)
    if not au._same(meta["reduction"], h.reduction_record(R, Rs, net)):
        raise RuntimeError(f"{meta['tag']}: reduction differs from the intended setup")
    init = h.initial_conditions(R, Rs, net, IC)
    if not (np.array_equal(np.array(meta["initial"]["x"]), init["x"]) and np.array_equal(np.array([complex(*c) for c in meta["initial"]["z"]]), init["z"])):
        raise RuntimeError(f"{meta['tag']}: initial state differs")
    fi = meta["filter_initialization"]
    if not (np.array_equal(np.array(fi["PING"]), au.nfd.rate_observation(net, np.array(init["x"]))) and
            np.array_equal(np.array(fi["SL"]), np.array([S["r0"] for S in Rs]))):
        raise RuntimeError(f"{meta['tag']}: filter initialization differs from the initial PING rate and per-node r0")
    out = {}
    for k, (shape, dtype) in expected_arrays(level, burn, win, net["N"]).items():
        p = arr[k]; c = meta["caches"][k]
        if meta["shapes"][k] != shape or os.path.relpath(p, HERE) != c["path"] or os.path.getsize(p) != c["bytes"] or sha(p) != c["sha256"]:
            raise RuntimeError(f"{meta['tag']}: {k} shape, path, size or hash mismatch")
        a = np.load(p, mmap_mode="r")
        if list(a.shape) != shape or str(a.dtype) != dtype:
            raise RuntimeError(f"{meta['tag']}: {k} array {a.shape} {a.dtype}, expected {shape} {dtype}")
        for s0 in range(0, a.shape[-1], block):
            if not np.all(np.isfinite(a[..., s0:s0 + block])):
                raise RuntimeError(f"{meta['tag']}: {k} not finite near sample {s0}")
        out[k] = a
    return out, meta


def load_references(launch, ref=REF, burn=BURN, win=WIN):
    """The saved 25-us and 12.5-us records through their own validators, then this launch's reference pins."""
    if reference_pins(ref) != launch["reference"]:
        raise RuntimeError("reference records differ from the launch pin")
    a25, m25 = rr.load("fine", ref["us25"]["dirs"], burn, win)
    a12, m12 = rf.load(ref["us12p5"]["dirs"], ref["us25"]["dirs"], burn, win)
    return dict(us25=(a25, m25), us12p5=(a12, m12))


# ------------------------------------------------------------------ per-record reduction ------
def _lowpass(x, fc_hz, dt):
    """Two-pole Butterworth (noise_compare convention) applied continuously from the start, initialized at x[0]."""
    c = nc.butter2_lowpass(fc_hz, dt)
    b, a = c[:3], np.r_[1.0, c[3:]]
    zi = nc.filter_init(c, 1.0)
    re = lfilter(b, a, x.real, zi=zi * x.real[0])[0]
    im = lfilter(b, a, x.imag, zi=zi * x.imag[0])[0] if np.iscomplexobj(x) else 0.0
    return re + 1j * im if np.iscomplexobj(x) else re


def omega0(R):
    """Baseline isolated SL cycle angular frequency (cubic frequency correction included) at the reference input."""
    return float(R["lam"].imag + R["c1"].imag * (R["lam"].real / -R["c1"].real))


def phase_stats(z, R0, w0, W1, t1, block_s=100.0, store=1e-3):
    """Demodulated envelope, phase, frequency, PLV and locking per window (sequence.md definitions): remove the common
    carrier exp(i w0 t), two-pole 1-Hz low-pass from the start, phase available where |u| > 0.05 R0_i."""
    u = np.empty(z.shape, complex)
    for i in range(z.shape[0]):
        u[i] = _lowpass(np.asarray(z[i]) * np.exp(-1j * w0 * t1), LP_HZ, store)
    out = {}
    for w, wm in W1.items():
        uw = u[:, wm]; tw = t1[wm]; amp = np.abs(uw)
        cover = (amp > COVER_FRAC * R0[:, None]).mean(1)
        valid = cover >= 0.999
        nb = int(round(block_s / store)); nblk = uw.shape[1] // nb
        blk_rms = np.sqrt((amp[:, :nblk * nb].reshape(len(R0), nblk, nb) ** 2).mean(2))
        ph = np.unwrap(np.angle(uw), axis=1)
        tc = tw - tw.mean()
        slope = (ph - ph.mean(1, keepdims=True)) @ tc / (tc @ tc)
        f_hz = (w0 + slope) / (2 * np.pi)
        E = uw / np.where(amp > 0, amp, 1.0)
        plv = np.abs(E @ E.conj().T) / uw.shape[1]
        df = np.abs(f_hz[:, None] - f_hz[None, :])
        iu = np.triu_indices(len(R0), 1)
        vp = valid[iu[0]] & valid[iu[1]]
        locked = (plv[iu] >= LOCK_PLV) & (df[iu] <= LOCK_DF_HZ) & vp
        kur = np.abs(E.mean(0))
        osc = (blk_rms > OSC_FRAC * R0[:, None]).all(1) & (f_hz >= 20) & (f_hz <= 50)
        rel = ph - ph.mean(0, keepdims=True)
        out[w] = dict(envelope_rms_over_R0=(np.sqrt((amp ** 2).mean(1)) / R0).tolist(), envelope_min_over_R0=(amp.min(1) / R0).tolist(),
                      phase_coverage=cover.tolist(), phase_valid=valid.tolist(), freq_hz=f_hz.tolist(),
                      freq_spread_hz=dict(sd=float(np.std(f_hz[valid])) if valid.any() else None,
                                          range=float(np.ptp(f_hz[valid])) if valid.any() else None),
                      net_relative_phase_displacement_rad=(rel[:, -1] - rel[:, 0]).tolist(),
                      plv_mean=float(plv[iu][vp].mean()) if vp.any() else None, plv_quantiles=np.quantile(plv[iu][vp], [0, .1, .5, .9, 1]).tolist() if vp.any() else None,
                      locked_pair_fraction=float(locked.sum() / vp.sum()) if vp.any() else None, n_valid_pairs=int(vp.sum()),
                      kuramoto_mean=float(kur.mean()), kuramoto_sd=float(kur.std()), oscillatory=osc.tolist(), n_oscillatory=int(osc.sum()),
                      global_locking_label=None if not valid.all() else bool(locked.all()))
    return out


def reduce_record(r, zp, zc, dt_int, store_r, filter_init, R, Rs, net, burn=BURN, win=WIN):
    """Per-node primary-band coefficients, window statistics in network82_het.analyze_arrays format, E_const through the
    record's own filter cadence, E_cadence where a 0.5-ms channel exists, phase statistics and secondary-band power."""
    W, G, m, N, ts = net["W"], net["G"], np.array(net["m"]), net["N"], R["ts"]
    M, _, _ = au.sd.drive_constants(dict(R["pt"], par=float(R["pt"]["par"])))
    tonic = np.array(au.nfd.tonic(net), float); comp = -G * (W @ m)
    half = abs(store_r - 5e-4) < 1e-15
    T1 = r.shape[2] // 2 if half else r.shape[2]
    t1, W1, norm1 = au.grid(T1, 1e-3, burn, win)
    if half:
        t05, W05, norm05 = au.grid(r.shape[2], 5e-4, burn, win)
        if not np.array_equal(t05[1::2], t1):
            raise RuntimeError("0.5-ms grid does not decimate onto the 1-ms grid")
    coeffs, tot, sec, rows, failures = {}, {}, {}, {}, []
    scale = None
    for ai, a in enumerate(ARMS):
        r1 = np.array(r[ai][:, 1::2]) if half else np.array(r[ai])
        lr1 = au.lr_blocks(W, G, r1)
        if half:
            rh = np.array(r[ai]); lrh = au.lr_blocks(W, G, rh)
        kr = np.array([nfu.const_rate_series(float(r1[i][norm1].mean()), float(filter_init[a][i]), dt_int, 1e-3, T1) for i in range(N)])
        lrk = au.lr_blocks(W, G, kr)
        for i in range(N):
            s1, mu = au._obs(r1[i], lr1[i], M, tonic[i], comp[i], ts, norm1, 1e-3)
            for v, m_ in mu.items():
                if not (np.isfinite(m_) and m_ > 0):
                    failures.append(dict(arm=a, node=i, variant=v, mean=m_ if np.isfinite(m_) else None))
            sh = au._obs(rh[i], lrh[i], M, tonic[i], comp[i], ts, norm05, 5e-4)[0] if half else None
            sk = au._obs(kr[i], lrk[i], M, tonic[i], comp[i], ts, norm1, 1e-3)[0]
            for key, y in s1.items():
                for w, wm in W1.items():
                    F, p2, scale, v = au.spec(y[wm], 1e-3)
                    coeffs.setdefault((a, key, w), [None] * N)[i] = F; tot.setdefault((a, key, w), np.zeros(N))[i] = v
                    sec[(a, key, w, i)] = p2
                    rows[(a, key, w, i)] = dict(S=float(np.sqrt(max(scale * np.sum(np.abs(F) ** 2), 0.0))),
                                                E_const=nfu.band_amp(sk[key][wm], 1e-3) if key in sk else None,
                                                E_cadence=nfu.e_cadence(sh[key][W05[w]], y[wm]) if (half and key in sh) else None)
        del lr1, lrk, kr
        if half:
            del rh, lrh
    stats = {}
    for w in W1:
        arms = {}
        for a in ARMS:
            A = dict(drive={}, bold={})
            A["rate"] = au.stats_from_coeffs(np.array(coeffs[(a, ("rate", "-"), w)]), scale, tot[(a, ("rate", "-"), w)])
            for v in ("full", "local"):
                kd, kb = (a, ("drive", v), w), (a, ("bold", v), w)
                if kd not in coeffs or any(x is None for x in coeffs[kd]):
                    A["drive"][v] = dict(failure="nonpositive or nonfinite mean; not computed"); continue
                A["drive"][v] = au.stats_from_coeffs(np.array(coeffs[kd]), scale, tot[kd])
                A["bold"][v] = au.stats_from_coeffs(np.array(coeffs[kb]), scale, tot[kb], flag=A["drive"][v]["low_band_fraction"])
            arms[a] = A
        modal, series = {}, {}
        for a, zz in (("PING", zp), ("SL", zc)):
            ms = au.modal_window(np.asarray(zz)[:, W1[w]])
            series[("modal", a)] = ms.pop("_acf"); modal[a] = ms
        stats[w] = dict(arms=arms, modal=modal, _series=series)
    R0 = np.array([h.r_iso(S) for S in Rs]); w0 = omega0(R)
    phases = {a: phase_stats(np.asarray(zz), R0, w0, W1, t1) for a, zz in (("PING", zp), ("SL", zc))}
    return dict(coeffs=coeffs, scale=scale, stats=stats, rows=rows, secondary=sec, phases=phases, failures=failures,
                omega0=w0, R0=R0.tolist(), T1=T1)


def compare(cand, ref):
    """Candidate against a reference reduction: compare_steps quantities, signed power and FC differences and the
    same-IC band-difference amplitude (exact: the Hann coefficients are linear in the mean-subtracted series)."""
    out = {}
    for w in cand["stats"]:
        cs = ck.compare_steps(cand["stats"][w], ref["stats"][w])
        per = {}
        for a in ARMS:
            for (aa, key, ww), F in cand["coeffs"].items():
                if aa != a or ww != w or (a, key, w) not in ref["coeffs"]:
                    continue
                Fr = ref["coeffs"][(a, key, w)]
                if any(x is None for x in F) or any(x is None for x in Fr):
                    continue
                Pc = np.array([cand["scale"] * np.sum(np.abs(x) ** 2) for x in F]); Pr = np.array([ref["scale"] * np.sum(np.abs(x) ** 2) for x in Fr])
                Ed = np.array([np.sqrt(ref["scale"] * np.sum(np.abs(x - y) ** 2)) for x, y in zip(F, Fr)])
                Cc = au.stats_from_coeffs(np.array(F), cand["scale"], np.ones(len(F)))["fc"]; Cr = au.stats_from_coeffs(np.array(Fr), ref["scale"], np.ones(len(Fr)))["fc"]
                iu = np.triu_indices(len(F), 1)
                dfc = np.array([Cc[i][j] - Cr[i][j] if (Cc[i][j] is not None and Cr[i][j] is not None) else np.nan for i, j in zip(*iu)])
                lab = f"{key[0]}/{a}/{key[1]}"
                per[lab] = dict(P_cand=Pc.tolist(), P_ref=Pr.tolist(), signed_rel=((Pc - Pr) / np.where(Pr > 0, Pr, np.nan)).tolist(),
                                diff_amp=Ed.tolist(), diff_amp_over_S_ref=(Ed / np.sqrt(np.where(Pr > 0, Pr, np.nan))).tolist(),
                                fc_diff_max_abs=float(np.nanmax(np.abs(dfc))) if np.isfinite(dfc).any() else None,
                                fc_diff_median_abs=float(np.nanmedian(np.abs(dfc))) if np.isfinite(dfc).any() else None,
                                fc_diff_mean_signed=float(np.nanmean(dfc)) if np.isfinite(dfc).any() else None)
        out[w] = dict(step_criteria=cs, per_quantity=per)
    return out


# ------------------------------------------------------------------ numerical diagnostics -----
def numerical_diagnostics(R, Rs, net, f_carrier_hz):
    """RK4 modified eigenvalues log(R(h lam))/h, digital-filter response, and a nonlinear periodic rate waveform
    (P2 sigmoid of a first-order voltage cycle) filtered at each native cadence and sampled at 1 ms."""
    node = R["pt"]["node"]
    J = [np.linalg.eigvals(node["jac"](S["x0"], S["par"]) / R["ts"]) for S in Rs]
    lam = np.array([S["lam"] for S in Rs])
    def mod(z, hh):
        Rz = 1 + z + z ** 2 / 2 + z ** 3 / 6 + z ** 4 / 24
        return np.log(Rz.astype(complex)) / hh
    S0 = Rs[0]; v0 = float(S0["x0"][0] + S0["x0"][2] + S0["x0"][4])
    qv = complex(S0["q"][0] + S0["q"][2] + S0["q"][4])
    amp = 2 * abs(qv) * h.r_iso(S0)
    out = dict(eigen={}, filter={}, periodic=dict(carrier_hz=f_carrier_hz, v0=v0, voltage_amplitude=amp, by_step={}))
    steps = {k: L["dt_s"] for k, L in LEVELS.items()}; steps.update(us25=2.5e-5, us12p5=1.25e-5)
    T = 1100.0
    for k, hh in steps.items():
        dl = np.concatenate([mod(e * hh, hh) - e for e in J])
        ml = mod(lam * hh, hh) - lam
        out["eigen"][k] = dict(h_s=hh, max_abs_h_lambda=float(max(np.abs(e).max() for e in J) * hh),
                               max_abs_shift_per_s=float(np.abs(dl).max()), max_rel_shift=float(np.max(np.abs(dl) / np.abs(np.concatenate(J)))),
                               critical_growth_shift_per_s=dict(min=float(ml.real.min()), max=float(ml.real.max())),
                               critical_freq_shift_hz=dict(min=float(ml.imag.min() / 2 / np.pi), max=float(ml.imag.max() / 2 / np.pi),
                                                           across_node_range=float(np.ptp(ml.imag) / 2 / np.pi)))
        c = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, hh)
        Hd = np.array([nc.butter2_response(c, f, hh) for f in SAMPLE_FREQS_HZ]); Ha = 1 / np.sqrt(1 + (np.array(SAMPLE_FREQS_HZ) / nc.AA_CUTOFF_HZ) ** 4)
        out["filter"][k] = dict(freqs_hz=SAMPLE_FREQS_HZ, abs_digital=np.abs(Hd).tolist(), abs_analog=Ha.tolist(), phase_digital_rad=np.angle(Hd).tolist(),
                                constant_gain=float(abs(nc.butter2_response(c, 0.0, hh))))
        if hh >= 2.5e-4 or k == "us25":                       # periodic waveform at native cadence, 1100 s, sampled at 1 ms
            n = int(round(T / hh)); every = int(round(1e-3 / hh))
            tt = (np.arange(n) + 1) * hh
            x = sn._sig(v0 + amp * np.cos(2 * np.pi * f_carrier_hz * tt), sn._V0P2)
            b, a_ = c[:3], np.r_[1.0, c[3:]]
            y = lfilter(b, a_, x, zi=nc.filter_init(c, 1.0) * x[0])[0][every - 1::every]
            yw = y[-1000000:]
            P = nc.band_variance(yw, 1e-3); P2 = nc.band_variance(yw, 1e-3, (0.001, 0.01))
            out["periodic"]["by_step"][k] = dict(mean=float(yw.mean()), primary_band_power=float(P), secondary_band_power=float(P2),
                                                 carrier_amplitude=float(np.std(yw) * np.sqrt(2)))
    return out


# ------------------------------------------------------------------ analysis ------------------
def summarize_rows(rows):
    out = {}
    for (a, key, w, i), r in rows.items():
        out[f"{key[0]}/{a}/{key[1]}/{w}/node{i}"] = r
    return out


def analyze(dirs=DIRS, ref=REF, burn=BURN, win=WIN, label=None, levels=tuple(LEVELS)):
    t0 = time.time()
    R, Rs, net, _, _ = h.setup(au.GS[GTAG], ALPHA)
    recs, metas = {}, {}
    for lv in levels:
        a, m = load(lv, dirs, ref, burn, win); metas[lv] = m
        recs[lv] = reduce_record(a["r"], a["zp"], a["zc"], LEVELS[lv]["dt_s"], LEVELS[lv]["store_r"], m["filter_initialization"], R, Rs, net, burn, win)
        del a
    refs = load_references(metas[levels[0]]["launch"], ref, burn, win)
    for k, (a, m) in refs.items():
        metas[k] = m
        recs[k] = reduce_record(a["r"], a["zp"], a["zc"], m["identity"]["dt_s"], m["identity"]["store_rate_s"], m["filter_initialization"], R, Rs, net, burn, win)
    del refs
    comps = {f"{c}_vs_{r_}": compare(recs[c], recs[r_]) for c in list(levels) + ["us25"] for r_ in ("us12p5", "us25") if c != r_}
    fcar = float(np.median(recs["us12p5"]["phases"]["PING"]["W1"]["freq_hz"]))
    diag = numerical_diagnostics(R, Rs, net, fcar)
    phys = {lv: dict(negative=int(np.sum(metas[lv]["raw_negative_count"])), above_max=int(np.sum(metas[lv]["raw_above_max_count"])),
                     min=np.array(metas[lv]["raw_rate_min"]).min(1).tolist(), max=np.array(metas[lv]["raw_rate_max"]).max(1).tolist())
            for lv in metas}
    res = dict(scope="Stage A screen of one development trajectory (IC 401); not an ensemble-equivalence result",
               comparisons=comps, rows={k: summarize_rows(v["rows"]) for k, v in recs.items()},
               phases={k: v["phases"] for k, v in recs.items()}, normalization_failures={k: v["failures"] for k, v in recs.items()},
               secondary_band={k: {f"{key[0]}/{a}/{key[1]}/{w}/node{i}": p for (a, key, w, i), p in v["secondary"].items()} for k, v in recs.items()},
               window_power={k: {w: {a: dict(rate=s["arms"][a]["rate"]["power"], **{f"{q}_{v_}": s["arms"][a][q][v_].get("power") for q in ("drive", "bold") for v_ in s["arms"][a][q]})
                                     for a in ARMS} for w, s in v["stats"].items()} for k, v in recs.items()},
               omega0=recs["us12p5"]["omega0"], R0=recs["us12p5"]["R0"], numerical=diag, physical=phys,
               runs={k: m["tag"] for k, m in metas.items()}, dt_s={k: m["identity"]["dt_s"] for k, m in metas.items()},
               cadence_note="E_cadence unassessed for h1ms (no native 0.5-ms channel); 0.5-ms channels at native filter cadence for h0p5ms, h0p25ms",
               reference=metas[levels[0]]["launch"]["reference"], analysis_sources=sources(), analysis_s=time.time() - t0,
               peak_rss_MB_analysis=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)
    if label:
        res["label"] = label
    np.savez_compressed(os.path.join(dirs["out"], f"coeffs_coarse_screen_ic{IC}.npz"),
                        **{f"{k}|{a}|{key[0]}|{key[1]}|{w}": np.array(F) for k, v in recs.items() for (a, key, w), F in v["coeffs"].items()
                           if not any(x is None for x in F)})
    json.dump(ck._clean(res), open(os.path.join(dirs["out"], f"analysis_coarse_screen_ic{IC}.json"), "w"), indent=1, allow_nan=False)
    return res


# ------------------------------------------------------------------ launch --------------------
def _job(args):
    level, launch, dirs, ref, burn, win = args
    return integrate(level, launch, dirs, ref, burn, win)["wall_s"]


def _analysis_job(args):
    dirs, ref, burn, win, label = args
    res = analyze(dirs, ref, burn, win, label)
    return {c: {w: v["step_criteria"]["overall"] for w, v in d.items()} for c, d in res["comparisons"].items()}


def measure(seconds=1.0):
    R, Rs, net, rcsr, _ = h.setup(au.GS[GTAG], ALPHA); init = h.initial_conditions(R, Rs, net, IC)
    out = {}
    for lv, L in LEVELS.items():
        rk.run_rk4(R, Rs, net, rcsr, L["dt_s"], 0.004, 0.002, init, L["store_r"])
        t0 = time.time(); rk.run_rk4(R, Rs, net, rcsr, L["dt_s"], seconds / 2, seconds / 4, init, L["store_r"]); out[lv] = time.time() - t0
    return out


def forecast(per_second, preflight_integration_s, analysis_h=ANALYSIS_RESERVE_H, burn=BURN, win=WIN, caps=CAPS, load=LOAD_FACTOR):
    T = burn + 2 * win
    integ = load * sum(per_second.values()) * T / 3600 + preflight_integration_s / 3600
    el = load * max(sum(per_second.values()) - max(per_second.values()), max(per_second.values())) * T / 3600 + analysis_h
    ok = integ <= caps["integration_hours"] and el <= caps["elapsed_hours"] and run_bytes(burn, win) <= caps["storage_GB"] * 1e9
    return dict(per_second_wall_s=per_second, load_factor=load, integration_h_including_preflight=integ, preflight_integration_s=preflight_integration_s,
                analysis_reserve_h=analysis_h, elapsed_h=el, storage_GB=run_bytes(burn, win) / 1e9, ok=bool(ok))


def main(authorization, wrapper, dirs=DIRS, ref=REF, burn=BURN, win=WIN, caps=CAPS, require_release=True, label=None, preflight=PREFLIGHT):
    """Three integrations on two spawned workers, then the analysis on one worker. Refuses an existing log, a dirty tree
    or missing release (production), a failed or missing preflight (production), or a forecast that breaks a cap."""
    os.makedirs(dirs["out"], exist_ok=True)
    logp = os.path.join(dirs["out"], f"coarse_screen_ic{IC}_log.json")
    if os.path.exists(logp):
        raise SystemExit("refusing to overwrite the screen log")
    pre_s = 0.0; pre = None
    if require_release:
        if not os.path.exists(RELEASE):
            raise SystemExit(f"no release note at {RELEASE}")
        if not os.path.exists(preflight):
            raise SystemExit("no committed preflight record")
        pre = json.load(open(preflight))
        if pre.get("overall") != "pass":
            raise SystemExit("preflight did not pass")
        pre_s = float(pre["integration_seconds"])
    fc = forecast(measure(), pre_s, burn=burn, win=win, caps=caps)
    launch = dict(au.launch_record(), **pins(ref), workers=caps["workers"], caps=caps, forecast=fc, worker_authorization=authorization,
                  release=dict(path=os.path.relpath(RELEASE, HERE), sha256=sha(RELEASE) if os.path.exists(RELEASE) else None),
                  preflight=dict(path=os.path.relpath(preflight, HERE), sha256=sha(preflight)) if pre else None,
                  pair=dict(alpha=ALPHA, coupling=GTAG, ic=IC), solver=rr.SOLVER, levels=LEVELS, wrapper=wrapper)
    launch.pop("order", None)
    if require_release and not launch["ping_tree_clean"]:
        raise SystemExit("launch requires a clean committed ping tree")
    if not fc["ok"]:
        json.dump(dict(launch=launch, log=[dict(t=time.strftime("%H:%M:%S"), event="forecast breaks a cap; not launched")]), open(logp, "w"), indent=1, default=str)
        raise SystemExit(f"forecast breaks a cap: {fc}")
    log = [dict(t=time.strftime("%H:%M:%S"), event="launched coarse screen", levels=list(LEVELS))]
    totals = dict(integration_seconds=pre_s, preflight_integration_seconds=pre_s, bytes=0, completed=0, failed=0)
    def save():
        json.dump(dict(launch=launch, log=log, totals=dict(totals, integration_hours=totals["integration_seconds"] / 3600,
                                                          storage_GB=totals["bytes"] / 1e9)), open(logp, "w"), indent=1, default=str)
    t_launch = time.time(); save()
    with ProcessPoolExecutor(caps["workers"], mp_context=mp.get_context("spawn")) as ex:
        futs = {lv: ex.submit(_job, (lv, launch, dirs, ref, burn, win)) for lv in LEVELS}
        ok = True
        for lv, f in futs.items():
            try:
                sec = f.result(); totals["completed"] += 1
                log.append(dict(t=time.strftime("%H:%M:%S"), event="completed", level=lv, seconds=sec))
            except Exception as e:
                ok = False; totals["failed"] += 1; log.append(dict(t=time.strftime("%H:%M:%S"), event="failed", level=lv, error=repr(e)))
            side = paths(lv, dirs)[1]
            if os.path.exists(side):
                m_ = json.load(open(side))
                totals["integration_seconds"] += m_.get("wall_s", m_.get("elapsed_s", 0.0))
                totals["bytes"] += sum(c["bytes"] for c in m_["caches"].values()) if "caches" in m_ else m_.get("allocated_bytes", 0)
            save()
        el = (time.time() - t_launch) / 3600
        if ok and (totals["bytes"] > caps["storage_GB"] * 1e9 or totals["integration_seconds"] > caps["integration_hours"] * 3600
                   or el > caps["elapsed_hours"]):
            ok = False; log.append(dict(t=time.strftime("%H:%M:%S"), event="cap exceeded after integration; analysis not run", totals=dict(totals), elapsed_hours=el))
        if ok:
            try:
                out = ex.submit(_analysis_job, (dirs, ref, burn, win, label)).result()
                log.append(dict(t=time.strftime("%H:%M:%S"), event="screen comparisons", overall=out))
            except Exception as e:
                log.append(dict(t=time.strftime("%H:%M:%S"), event="analysis failed", error=repr(e)))
        log.append(dict(t=time.strftime("%H:%M:%S"), event="finished", elapsed_hours=(time.time() - t_launch) / 3600))
        save()
    return logp
