"""TN0486 R1 observation and extraction: physical drive, frozen linear BOLD, Hann band statistics, numerical
discrepancies, crossing-based carrier frequency and phase statistics.

All quantities are in physical seconds; no factor k enters the observation. Sample s (1-based) of a record stored every
`store` seconds is at t_s = s * store. Windows and the normalization interval are half-open on those times. The 1-ms
cadence series is the GLOBAL decimation y05[1::2] (times 1, 2, ... ms), constructed before any window selection.

Phase validity (frozen before candidate trajectories): a modal sample is phase-valid when it is finite and
|zeta| >= max(PHASE_ABS_FLOOR, PHASE_REL_FLOOR * median |zeta| over the window). A node's phase is valid for a window
when its longest contiguous run of valid samples covers >= 99.9% of the window samples; gaps are not bridged. Pair and
Kuramoto statistics use only valid nodes, over the intersection of their runs; pairs with an invalid node are None.

Repairs after Kaiti's Stage-0 review (cf02001): global cadence grid; finite/resolved carrier and the phase cross-check on
the same interpolated first-to-last crossing interval; contiguous-coverage phase validity; invalid pairs unassessed;
matched disconnected controls observed with their frozen constant delivered input.
"""
import numpy as np
import hemodynamics as hd, noise_compare as nc, network_full as nfu, network82_auto as au
import r1_core as rc

BAND = (0.01, 0.1)
PHASE_ABS_FLOOR = 1e-12
PHASE_REL_FLOOR = 1e-3
PHASE_COVERAGE = 0.999


def times(T_samples, store):
    return (np.arange(T_samples) + 1) * store


def mask(t, lo, hi):
    return (t >= lo - 1e-12) & (t < hi - 1e-12)


def decimate_1ms(y05):
    """Global 0.5 ms -> 1 ms decimation: samples at 1, 2, ... ms (indices 1, 3, 5, ... of the 0.5-ms record)."""
    return np.asarray(y05)[..., 1::2]


def windowed_pair(y05, lo, hi):
    """(0.5-ms window samples, 1-ms window samples) with each grid built before selection."""
    y05 = np.asarray(y05); y1 = decimate_1ms(y05)
    t05 = times(y05.shape[-1], 5e-4); t1 = times(y1.shape[-1], 1e-3)
    return y05[..., mask(t05, lo, hi)], y1[..., mask(t1, lo, hi)]


def incoming(r, W, i, m):
    """sum_j W_ij (r_j - m_j) of one region, accumulated one sender row at a time."""
    m = np.broadcast_to(np.asarray(m, float), (r.shape[0],))
    out = np.zeros(r.shape[1])
    for j in np.nonzero(W[i])[0]:
        out += W[i, j] * (r[j] - m[j])
    return out


def drive(r, p, W, G, m, xi=None):
    """Connected arm: X = 270 r + p + xi + G W (r - m) for rates r (N x T); p (N,), m scalar or (N,)."""
    m = np.broadcast_to(np.asarray(m, float), (r.shape[0],))
    X = rc.M_LOCAL * r + np.asarray(p, float)[:, None] + G * (W @ (r - m[:, None]))
    if xi is not None:
        X = X + xi
    return X


def drive_control(r, u_const, xi=None):
    """Matched disconnected control: X = 270 r + u (+ xi), u the frozen constant delivered input of each region."""
    X = rc.M_LOCAL * r + np.asarray(u_const, float)[:, None]
    return X if xi is None else X + xi


def bold(X_i, norm_mask, store):
    """Mean-normalized linear BOLD of one region's drive; (None, mu) when the normalization mean is not positive/finite."""
    mu = float(np.mean(X_i[norm_mask]))
    if not (np.isfinite(mu) and mu > 0):
        return None, mu
    return hd.linear_exact(X_i / mu - 1.0, store), mu


def band(y, dt):
    """(Hann coefficients in the closed primary band, scale, band power) with the frozen network82_auto.spec convention."""
    F, _, scale, _ = au.spec(np.asarray(y, float), dt)
    return F, scale, float(scale * np.sum(np.abs(F) ** 2))


def e_step(yc, yf, dt):
    return nfu.band_amp(np.asarray(yc) - np.asarray(yf), dt)


def e_cadence(y05_window, y1_window):
    """Arguments from windowed_pair (aligned grids)."""
    return nfu.e_cadence(np.asarray(y05_window, float), np.asarray(y1_window, float))


def phase_valid_run(z):
    """(start, stop) of the longest contiguous valid run and the per-sample validity mask."""
    z = np.asarray(z)
    a = np.abs(z)
    fin = np.isfinite(z)
    med = np.median(a[fin]) if fin.any() else np.nan
    thr = max(PHASE_ABS_FLOOR, PHASE_REL_FLOOR * med) if np.isfinite(med) else np.inf
    ok = fin & (a >= thr)
    d = np.diff(np.concatenate([[0], ok.astype(np.int8), [0]]))
    st, sp = np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]
    if st.size == 0:
        return (0, 0), ok
    k = int(np.argmax(sp - st))
    return (int(st[k]), int(sp[k])), ok


def carrier_frequency(raw, dt_raw, t0, t1, zp=None, dt_z=None, min_periods=100, xcheck_hz=0.005):
    """Upward crossings of the unfiltered rate through its window mean, linearly interpolated; OLS of crossing time on
    index; frequency = 1 / fitted period. Cross-check: unwrapped modal phase interpolated at the first and last
    interpolated crossing times. Nonfinite data, too few periods, ambiguity, invalid phase or disagreement > xcheck_hz
    make the result unassessed."""
    raw = np.asarray(raw, float)
    t = (np.arange(raw.size) + 1) * dt_raw
    sel = mask(t, t0, t1); y = raw[sel]; tt = t[sel]
    if y.size < 3 or not np.all(np.isfinite(y)):
        return dict(status="unassessed", reason="empty or nonfinite window")
    c = y - y.mean()
    up = np.nonzero((c[:-1] < 0) & (c[1:] >= 0))[0]
    if up.size < min_periods + 1:
        return dict(status="unassessed", reason=f"{up.size} crossings < {min_periods + 1}", n_crossings=int(up.size))
    tc = tt[up] - c[up] * (tt[up + 1] - tt[up]) / (c[up + 1] - c[up])
    if not np.all(np.isfinite(tc)) or np.any(np.diff(tc) <= 0):
        return dict(status="unassessed", reason="ambiguous crossing sequence", n_crossings=int(up.size))
    idx = np.arange(tc.size, dtype=float)
    A = np.vstack([np.ones_like(idx), idx]).T
    coef, *_ = np.linalg.lstsq(A, tc, rcond=None)
    period = float(coef[1]); resid = tc - A @ coef
    out = dict(status="ok", n_crossings=int(tc.size), period_s=period, f_cross_hz=1.0 / period,
               fit_resid_rms_s=float(np.sqrt(np.mean(resid ** 2))), fit_resid_max_s=float(np.max(np.abs(resid))),
               first_s=float(tc[0]), last_s=float(tc[-1]))
    if zp is not None:
        zp = np.asarray(zp); tz = (np.arange(zp.size) + 1) * dt_z
        sz = (tz >= tc[0] - dt_z) & (tz <= tc[-1] + dt_z)
        zz = zp[sz]
        (a0, a1), ok = phase_valid_run(zz)
        if zz.size < 2 or not ok.all():
            out.update(status="unassessed", reason="modal phase not valid throughout the crossing interval"); return out
        ph = np.unwrap(np.angle(zz))
        p0, p1 = np.interp([tc[0], tc[-1]], tz[sz], ph)
        f_ph = abs(p1 - p0) / (2 * np.pi * (tc[-1] - tc[0]))
        if not np.isfinite(f_ph):
            out.update(status="unassessed", reason="nonfinite phase cross-check"); return out
        out["f_phase_hz"] = float(f_ph)
        if abs(f_ph - out["f_cross_hz"]) > xcheck_hz:
            out.update(status="unassessed", reason="crossing and phase frequencies disagree")
    return out


def phase_stats(zp_win):
    """PLV (None for pairs with an invalid node), Kuramoto order over valid nodes (all-node value only if all valid)."""
    Z = np.asarray(zp_win); N, T = Z.shape
    runs = []; valid = np.zeros(N, bool)
    for i in range(N):
        (a, b), _ = phase_valid_run(Z[i])
        runs.append((a, b)); valid[i] = (b - a) >= PHASE_COVERAGE * T
    E = np.zeros_like(Z, dtype=complex)
    for i in range(N):
        if valid[i]:
            a, b = runs[i]; E[i, a:b] = Z[i, a:b] / np.abs(Z[i, a:b])
    plv = [[None] * N for _ in range(N)]
    for i in range(N):
        for j in range(i, N):
            if valid[i] and valid[j]:
                a = max(runs[i][0], runs[j][0]); b = min(runs[i][1], runs[j][1])
                v = float(np.abs(np.mean(E[i, a:b] * np.conj(E[j, a:b]))))
                plv[i][j] = plv[j][i] = v
    kur_sub = None; kur_all = None
    if valid.any():
        a = max(runs[i][0] for i in range(N) if valid[i]); b = min(runs[i][1] for i in range(N) if valid[i])
        k = np.abs(E[valid, a:b].mean(0))
        kur_sub = float(k.mean())
        if valid.all():
            kur_all = kur_sub
    return dict(plv=plv, kuramoto_mean=kur_all, kuramoto_valid_subset_mean=kur_sub, phase_valid=valid.tolist(),
                runs=[list(r) for r in runs])


def const_pipeline(c, r_init, dt_int, store, n_out):
    """A constant rate carried through the run's initialized 5-Hz filter and sampled on the storage grid."""
    return nfu.const_rate_series(c, r_init, dt_int, store, n_out)
