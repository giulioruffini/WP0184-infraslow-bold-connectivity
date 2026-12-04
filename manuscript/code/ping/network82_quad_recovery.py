"""Saved-trajectory quadratic recovery (quadratic_recovery_protocol.md; preflight release 85db5a1). NMM1, alpha = 0,
3G*, IC 401, the saved RK4 25-us and 12.5-us records. Observation only: SL dynamics and transmission stay first order;
the recorded first-order comparison is unchanged. No fitted coefficient, scale, phase or alignment.

For region i, with continued x0_i, q_i and the frozen Hopf quadratic vectors h11_H, h20_H (P2-voltage components hv,
h20v), qv_i = L q_i and the P2 sigmoid derivatives at v0_i = L x0_i:
    kappa_i = sigma'(v0_i) hv + sigma''(v0_i) |qv_i|^2,   g20_i = sigma'(v0_i) h20v + sigma''(v0_i) qv_i^2   (no half)
    r2_i    = r1_i + kappa_i |z_i|^2 + Re(g20_i z_i^2)                      (full derived map)
    rsig_i  = r1_i + sigma'' |qv_i|^2 |z_i|^2 + Re(sigma'' qv_i^2 z_i^2)    (sigmoid-curvature sensitivity)
r1_i is the saved native-filtered first-order SL rate decimated to the 1-ms grid; only the quadratic correction is
computed from the saved 1-ms z and filtered with the two-pole 5-Hz Butterworth at 1 ms (bilinear, prewarped),
initialized at its steady state for the correction at the exact initial z, processed continuously from t = 0.
The corrected rates enter the common drive X_i = (270 r_i + p_ext,i + G sum_j W_ij r_j) / ts through the frozen
network82_auto._obs, normalized by their own mean over [100, 2100) s, and the unchanged exact linear BOLD operator.

Saved-grid limitation: the correction is filtered at 1 ms, not at the integration step; E_cadence is a 2/1-ms check
(exact decimation of the fine record) and cannot exclude aliasing already in the saved 1-ms z. Frozen modules are
imported, never modified.
"""
import json, os, time, resource, hashlib
import numpy as np
import nodes
import network82_het as h
import network82_rk4_run as rr
import network82_rk4_refine as rf
import network82_auto as au
from network82_auto import ck, nc, nfu, sha, BURN, WIN, ARMS, BAND

HERE = au.HERE
OUT = os.path.join(au.NOTES, "2026-10-15_klaus_autonomous82", "rk4", "quad_recovery")
PROTOCOL = os.path.join(au.NOTES, "2026-10-16_kaiti_recovery_plan", "quadratic_recovery_protocol.md")
RELEASE = os.path.join(au.NOTES, "2026-10-16_kaiti_recovery_plan", "quadratic_recovery_preflight_release.md")
ALPHA, GTAG, IC = rr.ALPHA, rr.GTAG, rr.IC
LEVEL_MARGIN, PAIRED_MARGIN = 0.10, 0.10
VARIANTS = ("full", "sigmoid_only")


def sources():
    s = rf.sources()
    s["network82_quad_recovery.py"] = sha(os.path.join(HERE, "network82_quad_recovery.py"))
    return s


def pins():
    p = rr.pins(); p["sources"] = sources()
    for k, f in (("quadratic_recovery_protocol", PROTOCOL), ("quadratic_recovery_preflight_release", RELEASE)):
        p["inputs"][k] = sha(f) if os.path.exists(f) else None
    return p


# ------------------------------------------------------------------ coefficients --------------
def coefficients(R, Rs):
    """Per-region kappa, g20 and their sigmoid-only and state-slaving parts, in the saved coordinate convention."""
    L = nodes._NMM1_LV[0]
    hv, h20v = float(L @ R["h11"]), complex(L @ R["h20"])
    out = dict(kappa=[], g20=[], kappa_sig=[], g20_sig=[], kappa_state=[], g20_state=[], qv=[], v0=[])
    for S in Rs:
        v0 = float(L @ S["x0"]); qv = complex(L @ S["q"])
        _, d1, d2, _ = nodes._sig_derivs(v0, nodes.V0_P2)
        if not np.isclose(d1 * qv, S["g1"], rtol=1e-13, atol=0):
            raise RuntimeError("first-order coefficient differs from the saved reduction")
        out["kappa_state"].append(d1 * hv); out["kappa_sig"].append(d2 * abs(qv) ** 2)
        out["g20_state"].append(d1 * h20v); out["g20_sig"].append(d2 * qv ** 2)
        out["kappa"].append(d1 * hv + d2 * abs(qv) ** 2); out["g20"].append(d1 * h20v + d2 * qv ** 2)
        out["qv"].append(qv); out["v0"].append(v0)
    out = {k: np.array(v) for k, v in out.items()}
    out["hv"], out["h20v"] = hv, h20v
    return out


def variant(co, name):
    if name not in VARIANTS:
        raise RuntimeError(f"unknown recovery variant {name!r}")
    return (co["kappa"], co["g20"]) if name == "full" else (co["kappa_sig"], co["g20_sig"])


# ------------------------------------------------------------------ signal path ---------------
def lowpass_from(x, x0, dt):
    """Two-pole 5-Hz Butterworth at step dt, steady state at x0, applied to samples x (taken at dt, 2 dt, ...)."""
    from scipy.signal import lfilter
    c = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
    return lfilter(c[:3], np.r_[1.0, c[3:]], x, zi=nc.filter_init(c, x0))[0]


def correction(z, z0, kappa, g20, dt):
    """Filtered quadratic correction per region on the grid of z (first sample at dt), from the exact initial z0."""
    out = np.empty(z.shape)
    for i in range(z.shape[0]):
        raw = kappa[i] * np.abs(z[i]) ** 2 + np.real(g20[i] * z[i] ** 2)
        c0 = kappa[i] * abs(z0[i]) ** 2 + np.real(g20[i] * z0[i] ** 2)
        out[i] = lowpass_from(raw, c0, dt)
    return out


def observe(r, R, net, store, burn=BURN, win=WIN):
    """Frozen network82_auto._obs for every region: dict key -> (N, T) and means; norm over [burn, burn + 2 win)."""
    W, G, m, N, ts = net["W"], net["G"], np.array(net["m"]), net["N"], R["ts"]
    M, _, _ = au.sd.drive_constants(dict(R["pt"], par=float(R["pt"]["par"])))
    tonic = np.array(au.nfd.tonic(net), float); comp = -G * (W @ m)
    t, Wn, norm = au.grid(r.shape[1], store, burn, win)
    lr = au.lr_blocks(W, G, r)
    series, means = {}, []
    for i in range(N):
        s, mu = au._obs(r[i], lr[i], M, tonic[i], comp[i], ts, norm, store)
        means.append(mu)
        for k, v in s.items():
            series.setdefault(k, np.full((N, r.shape[1]), np.nan))[i] = v     # rows of failed nodes stay NaN (labeled by means)
    return series, means, Wn


def hann_e(ya, yb, dta, dtb):
    """Band norm of the difference between sample-count-normalized complex Hann coefficients at two cadences."""
    ca, fa, sa = nfu.hann_coeffs(ya, dta); cb, fb, sb = nfu.hann_coeffs(yb, dtb)
    if fa.shape != fb.shape or not (np.allclose(fa, fb) and np.isclose(sa, sb)):
        raise RuntimeError("cadence grids differ")
    return float(np.sqrt(sb * np.sum(np.abs(ca - cb) ** 2)))


# ------------------------------------------------------------------ inputs --------------------
def load_inputs(ref_dirs=rr.DIRS, fine_dirs=rf.DIRS, burn=BURN, win=WIN):
    """The saved 25-us and 12.5-us records through their frozen validators (sources, setup, identity, sidecars,
    cache hashes, finiteness). Returns arrays (memory maps) and metadata; nothing is written."""
    a25, m25 = rr.load("fine", ref_dirs, burn, win)
    a12, m12 = rf.load(fine_dirs, ref_dirs, burn, win)
    for m in (m25, m12):
        if m["identity"]["store_rate_s"] != 5e-4 or m["identity"]["store_modal_s"] != 1e-3:
            raise RuntimeError(f"{m['tag']}: unexpected storage cadence")
    return dict(us25=(a25, m25), us12p5=(a12, m12))


def z0_of(meta):
    return np.array([complex(*c) for c in meta["initial"]["z"]])


def recovered_rates(arr, meta, co, name, every=1, sl_slice=None):
    """Recovery rate (N, T) on the 1-ms grid (every = 1) or the 2-ms grid (every = 2) from a saved record.
    sl_slice limits the samples (bounded preflight); the correction always starts at t = 0."""
    k, g = variant(co, name)
    zc = np.asarray(arr["zc"]) if sl_slice is None else np.asarray(arr["zc"][:, :sl_slice])
    r1 = np.asarray(arr["r"][1, :, 1::2]) if sl_slice is None else np.asarray(arr["r"][1, :, 1:2 * sl_slice:2])
    if every == 2:
        zc, r1 = zc[:, 1::2], r1[:, 1::2]
    return r1 + correction(zc, z0_of(meta), k, g, 1e-3 * every)


def const_control(r1_mean, r1_init, corr_mean, corr_init, dt_int, T1):
    """Composite constant input through the same arithmetic: constant SL1 rate through the native-step filter
    (initialized at the record's SL filter state) plus a constant correction through the 1-ms filter (initialized at
    the correction at the exact initial z)."""
    base = nfu.const_rate_series(float(r1_mean), float(r1_init), dt_int, 1e-3, T1)
    return base + lowpass_from(np.full(T1, float(corr_mean)), float(corr_init), 1e-3)




def amp(F, scale):
    return np.sqrt(np.maximum(scale * np.sum(np.abs(F) ** 2, axis=-1), 0.0))


def cadence_amp(F2, F1, n2, n1, scale1):
    """2/1-ms E_cadence from unnormalized coefficients with network_full.hann_coeffs normalization (divide by the
    sample count); the 1-ms band-power factor is scale1 * n1^2."""
    return np.sqrt(scale1 * n1 * n1 * np.sum(np.abs(F2 / n2 - F1 / n1) ** 2, axis=-1))


# ------------------------------------------------------------------ streaming observation ------
KEYS = (("rate", "-"), ("drive", "full"), ("drive", "local"), ("bold", "full"), ("bold", "local"))
STEP_THR = dict(power_rel=0.01, fc_abs=0.01, cadence_power_rel=0.01)


def observe_record(r, R, net, store, burn=BURN, win=WIN, label=""):
    """Streaming observation: per region the frozen _obs series are reduced at once to the per-window primary-band Hann
    coefficients (network82_auto.spec convention) and measured total variances; series are dropped. A region whose
    drive mean is nonpositive or nonfinite gets NaN rows for that variant's drive and BOLD, valid = False, and a labeled
    failure; its rate is kept. Returns dict(coeffs, var, valid, failures, means, scale)."""
    W, G, m, N, ts = net["W"], net["G"], np.array(net["m"]), net["N"], R["ts"]
    M, _, _ = au.sd.drive_constants(dict(R["pt"], par=float(R["pt"]["par"])))
    tonic = np.array(au.nfd.tonic(net), float); comp = -G * (W @ m)
    t, Wn, norm = au.grid(r.shape[1], store, burn, win)
    nb = int(nc.band_bins(np.fft.rfftfreq(int(Wn["W1"].sum()), store), BAND).sum())
    lr = au.lr_blocks(W, G, r)
    C = {k: {w: np.full((N, nb), np.nan + 0j) for w in Wn} for k in KEYS}
    V = {k: {w: np.full(N, np.nan) for w in Wn} for k in KEYS}
    valid = {k: np.zeros(N, bool) for k in KEYS}
    failures, means, scale = [], [], None
    for i in range(N):
        s_, mu = au._obs(np.asarray(r[i], float), lr[i], M, tonic[i], comp[i], ts, norm, store)
        means.append(mu)
        for v_, m_ in mu.items():
            if not (np.isfinite(m_) and m_ > 0):
                failures.append(dict(record=label, store_s=store, node=i, variant=v_, mean=m_ if np.isfinite(m_) else None,
                                     not_computed=[f"drive/{v_}", f"bold/{v_}"]))
        for k, v in s_.items():
            valid[k][i] = True
            for w, wm in Wn.items():
                F, _, scale, var = au.spec(v[wm], store)
                C[k][w][i] = F; V[k][w][i] = var
    del lr
    return dict(coeffs=C, var=V, valid=valid, failures=failures, means=means, scale=scale, windows=list(Wn), store=store, win=win)


def flags_of(obs):
    """Low-band-fraction flags with each series' measured variance (frozen ck rule); BOLD inherits its drive's flag;
    invalid (failed-normalization) rows are flagged as invalid separately."""
    out = {}
    for w in obs["windows"]:
        for k in KEYS:
            if k[0] == "bold":
                out[(k, w)] = out[(("drive", k[1]), w)].copy(); continue
            P = obs["scale"] * np.sum(np.abs(obs["coeffs"][k][w]) ** 2, axis=1)
            fl = (P < ck.LOW_FRACTION * obs["var"][k][w]) | ~(P > 0)
            out[(k, w)] = np.where(obs["valid"][k], fl, False)
    return out


def _status(vals, thr):
    if not vals:
        return dict(max=None, n_assessed=0, status="UNASSESSED")
    mx = float(max(vals)); return dict(max=mx, n_assessed=len(vals), status="pass" if mx < thr else "FAIL")


def numerical(o12, o25, o2):
    """Per-channel (key, window) timestep power, cadence power and FC edge comparisons with masks, flags, changed
    flags, per-node and per-edge values and pass/FAIL/UNASSESSED statuses (thresholds unchanged)."""
    f12, f25, f2 = flags_of(o12), flags_of(o25), flags_of(o2)
    out = {}
    N = len(o12["means"]); iu = np.triu_indices(N, 1)
    for w in o12["windows"]:
        for k in KEYS:
            ok = o12["valid"][k] & o25["valid"][k]; okc = o12["valid"][k] & o2["valid"][k]
            P12 = o12["scale"] * np.sum(np.abs(o12["coeffs"][k][w]) ** 2, 1); P25 = o25["scale"] * np.sum(np.abs(o25["coeffs"][k][w]) ** 2, 1)
            P2 = o2["scale"] * np.sum(np.abs(o2["coeffs"][k][w]) ** 2, 1)
            a, b, c2 = f12[(k, w)], f25[(k, w)], f2[(k, w)]
            changed = [int(i) for i in np.flatnonzero(ok & (a != b))]; changed_c = [int(i) for i in np.flatnonzero(okc & (a != c2))]
            asd = ok & ~a & ~b & (P12 > 0); asc = okc & ~a & ~c2 & (P12 > 0)
            pr = np.where(asd, np.abs(P25 - P12) / np.where(P12 > 0, P12, 1), np.nan)
            cr = np.where(asc, np.abs(P2 - P12) / np.where(P12 > 0, P12, 1), np.nan)
            node_status = ["UNASSESSED" if not asd[i] else ("pass" if pr[i] < STEP_THR["power_rel"] else "FAIL") for i in range(N)]
            node_cad = ["UNASSESSED" if not asc[i] else ("pass" if cr[i] < STEP_THR["cadence_power_rel"] else "FAIL") for i in range(N)]
            st = au.stats_from_coeffs(np.nan_to_num(o12["coeffs"][k][w]), o12["scale"], np.ones(N)); sb_ = au.stats_from_coeffs(np.nan_to_num(o25["coeffs"][k][w]), o25["scale"], np.ones(N))
            fa = np.array([[np.nan if x is None else x for x in row] for row in st["fc"]])[iu]; fb = np.array([[np.nan if x is None else x for x in row] for row in sb_["fc"]])[iu]
            ea = asd[iu[0]] & asd[iu[1]] & np.isfinite(fa) & np.isfinite(fb)
            fd = np.where(ea, np.abs(fa - fb), np.nan)
            edge_status = np.where(~ea, "UNASSESSED", np.where(fd < STEP_THR["fc_abs"], "pass", "FAIL"))
            out[f"{k[0]}/{k[1]}/{w}"] = dict(
                power=_status([float(x) for x in pr[asd]], STEP_THR["power_rel"]), cadence_power=_status([float(x) for x in cr[asc]], STEP_THR["cadence_power_rel"]),
                fc=_status([float(x) for x in fd[ea]], STEP_THR["fc_abs"]), node_power_rel=[None if not asd[i] else float(pr[i]) for i in range(N)],
                node_cadence_rel=[None if not asc[i] else float(cr[i]) for i in range(N)], node_power_status=node_status, node_cadence_status=node_cad,
                edge_fc_abs=[None if not e else float(x) for x, e in zip(fd, ea)], edge_status=edge_status.tolist(),
                n_fc_fail=int(np.sum(edge_status == "FAIL")), flagged=[int(i) for i in np.flatnonzero(a & o12["valid"][k])], invalid=[int(i) for i in np.flatnonzero(~o12["valid"][k])],
                flag_changed_step=changed, flag_changed_cadence=changed_c, thresholds=STEP_THR)
    return out


def recovery_rows(o12, o25, o2, ok_, op, ping_sep, name):
    """Per region/key/window: S, measured discrepancies (None when a channel is missing, never zero), resolution,
    amplitude and paired recovery (protocol definitions, unchanged), paired band correlation, signed power difference,
    difference amplitude and covariance identity against PING."""
    sc = o12["scale"]; N = len(o12["means"]); n1, n2 = int(round(o12["win"] / 1e-3)), int(round(o2["win"] / 2e-3)); rows = {}
    for w in o12["windows"]:
        for k in KEYS:
            F = o12["coeffs"][k][w]; Fp = op["coeffs"][k][w]
            for i in range(N):
                lab = f"{k[0]}/{k[1]}/{w}/node{i}"
                if not o12["valid"][k][i]:
                    rows[lab] = dict(status="not computed: normalization failure", variant=name); continue
                S = float(amp(F[i], sc))
                Es = float(amp(o25["coeffs"][k][w][i] - F[i], sc)) if o25["valid"][k][i] else None
                Ec = float(cadence_amp(o2["coeffs"][k][w][i], F[i], n2, n1, sc)) if o2["valid"][k][i] else None
                Ek = float(amp(ok_["coeffs"][k][w][i], sc)) if (ok_ is not None and ok_["valid"][k][i]) else None
                En = (Es + Ec + Ek) if None not in (Es, Ec, Ek) else None
                sep = (S > 10 * En) if En is not None else None
                r_ = dict(S=S, E_step=Es, E_cadence=Ec, E_const=Ek, E_numerical=En, separated=sep,
                          E_status="assessed" if En is not None else "UNASSESSED: missing " + ",".join(n for n, e in (("step", Es), ("cadence", Ec), ("constant", Ek)) if e is None))
                if op["valid"][k][i]:
                    Sp = float(amp(Fp[i], sc)); Sd = float(amp(F[i] - Fp[i], sc))
                    Pa, Pp, Pd = S ** 2, Sp ** 2, Sd ** 2; cov = float(sc * np.sum(np.real(F[i] * np.conj(Fp[i]))))
                    both = bool(sep) and bool(ping_sep.get(lab))
                    ratio = S / Sp if (both and Sp > 0) else None
                    lev = (abs(ratio - 1) <= LEVEL_MARGIN) if ratio is not None else None
                    pr_ = Sd / Sp if (both and Sp > 0) else None
                    r_.update(S_PING=Sp, PING_separated_saved=bool(ping_sep.get(lab)), S_diff=Sd, signed_power_difference=Pa - Pp,
                              band_correlation=cov / np.sqrt(Pa * Pp) if Pa > 0 and Pp > 0 else None,
                              covariance_identity_residual=abs(Pd - (Pa + Pp - 2 * cov)) / max(Pa + Pp, 1e-300),
                              ratio=ratio, paired_ratio=pr_, level_recovery=lev, paired_recovery=(lev and pr_ <= PAIRED_MARGIN) if lev is not None else None)
                rows[lab] = r_
    return rows


def verify(rows, num):
    """Verification status: an amplitude-recovery label counts as verified only if the region is resolved with all
    discrepancy channels assessed, its own timestep power and cadence comparisons pass, and its channel has no FAIL."""
    for lab, r_ in rows.items():
        if "S" not in r_:
            continue
        kind, var, w, node = lab.split("/"); i = int(node[4:]); ch = num[f"{kind}/{var}/{w}"]
        node_ok = ch["node_power_status"][i] == "pass" and ch["node_cadence_status"][i] == "pass"
        chan_ok = ch["power"]["status"] != "FAIL" and ch["cadence_power"]["status"] != "FAIL"
        r_["numerical_status"] = "pass" if (node_ok and chan_ok and r_.get("E_numerical") is not None) else (
            "FAIL" if ("FAIL" in (ch["node_power_status"][i], ch["node_cadence_status"][i]) or not chan_ok) else "UNASSESSED")
        for lbl in ("level_recovery", "paired_recovery"):
            if lbl in r_:
                r_[f"verified_{lbl}"] = bool(r_[lbl]) and r_["numerical_status"] == "pass" if r_[lbl] is not None else None
    return rows


def counts(rows):
    out = {}
    for w in ("W1", "W2"):
        for k in KEYS:
            sel = {int(l.split("node")[1]): r_ for l, r_ in rows.items() if l.startswith(f"{k[0]}/{k[1]}/{w}/")}
            out[f"{k[0]}/{k[1]}/{w}"] = {q: sum(1 for r_ in sel.values() if r_.get(q)) for q in ("separated", "level_recovery", "paired_recovery", "verified_level_recovery", "verified_paired_recovery")}
            out[f"{k[0]}/{k[1]}/{w}"]["not_computed"] = sum(1 for r_ in sel.values() if "S" not in r_)
    for k in KEYS:
        for q in ("level_recovery", "paired_recovery", "verified_level_recovery", "verified_paired_recovery"):
            both = [i for i in range(10 ** 4) if rows.get(f"{k[0]}/{k[1]}/W1/node{i}", {}).get(q) and rows.get(f"{k[0]}/{k[1]}/W2/node{i}", {}).get(q)]
            out[f"{k[0]}/{k[1]}/intersection_{q}"] = len(both)
    return out


# ------------------------------------------------------------------ runner -------------------
CAPS = dict(workers=1, elapsed_hours=2.0, output_GB=16.0, rss_GB=40.0)   # proposed for the full analysis, not released


def _peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def coefficient_hash(co):
    h_ = hashlib.sha256()
    for k in ("kappa", "g20", "kappa_sig", "g20_sig"):
        h_.update(np.ascontiguousarray(co[k]).tobytes())
    return h_.hexdigest()


def analysis_pins(saved_path, input_sidecars, co):
    p = pins()
    p["coefficients_sha256"] = coefficient_hash(co)
    p["saved_analysis"] = dict(path=os.path.relpath(saved_path, HERE) if saved_path.startswith(HERE) else saved_path, sha256=sha(saved_path))
    p["input_sidecars"] = {k: sha(v) for k, v in input_sidecars.items()}
    return p


def check_saved_ping(op, saved, tol=1e-9):
    """Reproduce unchanged PING powers, FC and normalization means from the loaded arrays against the pinned saved
    analysis; raise on disagreement before its resolution flags are used."""
    N = len(op["means"]); worst = dict(power=0.0, fc=0.0, means=0.0)
    for w in op["windows"]:
        for k in KEYS:
            blk = saved["window_stats"]["d"][w]["arms"]["PING"]
            ref = blk["rate"] if k[0] == "rate" else blk[k[0]][k[1]]
            P = op["scale"] * np.sum(np.abs(op["coeffs"][k][w]) ** 2, 1); Pr = np.array(ref["power"], float)
            worst["power"] = max(worst["power"], float(np.max(np.abs(P - Pr) / np.abs(Pr))))
            st = au.stats_from_coeffs(op["coeffs"][k][w], op["scale"], np.ones(N))
            a = np.array([[np.nan if x is None else x for x in row] for row in st["fc"]]); b = np.array([[np.nan if x is None else x for x in row] for row in ref["fc"]])
            worst["fc"] = max(worst["fc"], float(np.nanmax(np.abs(a - b))))
    for i, mu in enumerate(op["means"]):
        rm = saved["normalization_means"][f"PING/d/node{i}"]
        for v in ("full", "local"):
            worst["means"] = max(worst["means"], abs(mu[v] - rm[v]) / abs(rm[v]))
    if worst["power"] > tol or worst["fc"] > tol or worst["means"] > tol:
        raise RuntimeError(f"PING reproduction differs from the saved analysis: {worst}")
    return worst


def run(inputs, R, Rs, net, saved_path, input_sidecars, out=OUT, caps=CAPS, burn=BURN, win=WIN, label=None, expected=None):
    """Complete analysis runner: pins checked before and after, overwrite refusal, launch/failure records, caps.
    inputs: dict(us25=(arrays, meta), us12p5=(arrays, meta)); expected: pins recorded at release (None = current)."""
    os.makedirs(out, exist_ok=True)
    res_p, log_p, npz_p = (os.path.join(out, f) for f in ("analysis_quad_recovery_ic401.json", "quad_recovery_log.json", "coeffs_quad_recovery_ic401.npz"))
    if any(os.path.exists(x) for x in (res_p, log_p, npz_p)):
        raise RuntimeError("refusing to overwrite the recovery analysis")
    co = coefficients(R, Rs)
    p0 = analysis_pins(saved_path, input_sidecars, co)
    if expected is not None and expected != p0:
        bad = [k for k in set(expected) | set(p0) if expected.get(k) != p0.get(k)]
        raise RuntimeError(f"pins differ from the release record: {bad}")
    t0 = time.time(); log = dict(launch=dict(pins=p0, caps=caps, label=label, started=time.strftime("%Y-%m-%d %H:%M:%S %Z")), events=[])
    def ev(**kw):
        log["events"].append(dict(t=time.strftime("%H:%M:%S"), **kw)); json.dump(ck._clean(log), open(log_p, "w"), indent=1, default=str)
        if _peak_rss_gb() > caps["rss_GB"] or (time.time() - t0) / 3600 > caps["elapsed_hours"]:
            raise RuntimeError(f"cap exceeded: rss {_peak_rss_gb():.1f} GB, elapsed {(time.time() - t0) / 3600:.3f} h")
    ev(event="launched")
    try:
        saved = json.load(open(saved_path))
        a12, m12 = inputs["us12p5"]; a25, m25 = inputs["us25"]; N = net["N"]
        for a_ in (a12, a25):
            T1_ = a_["zc"].shape[1]
            if a_["zc"].shape[0] != N or tuple(a_["r"].shape) != (2, N, 2 * T1_) or a_["zp"].shape != a_["zc"].shape:
                raise RuntimeError(f"malformed input: r {a_['r'].shape}, zc {a_['zc'].shape}, zp {a_['zp'].shape}")
        if a12["zc"].shape != a25["zc"].shape:
            raise RuntimeError("malformed input: records differ in length")
        op = observe_record(np.asarray(a12["r"][0, :, 1::2]), R, net, 1e-3, burn, win, "PING 12.5 us")
        worst = check_saved_ping(op, saved); ev(event="PING reproduced", worst=worst)
        ping_sep = {}
        for lab_, r_ in saved["budget"].items():
            kind, arm, var, w, node = lab_.split("/")
            if arm == "PING":
                ping_sep[f"{kind}/{var}/{w}/{node}"] = bool(r_.get("numerical_separated"))
        res = dict(variants={}, ping_reproduction=worst, coefficients=dict(kappa=co["kappa"].tolist(), kappa_sig=co["kappa_sig"].tolist(), kappa_state=co["kappa_state"].tolist(),
                   g20=[[c.real, c.imag] for c in co["g20"]], g20_sig=[[c.real, c.imag] for c in co["g20_sig"]]),
                   modal_checks=dict(provenance="unchanged SL dynamics: modal mean/ACF step checks carried from the pinned refinement analysis",
                                     **{w: {k: saved["step_comparison"][w][k] for k in ("modal_mean_rel", "acf_abs")} for w in ("W1", "W2")}),
                   qualifications=["E_cadence is a 2/1-ms saved-grid check and cannot exclude aliasing already in the saved z",
                                   "carrier controls remain incomplete and taper/band-edge sensitivities apply (refinement records); no leakage certificate",
                                   "the 0.6% first-order processing-slice discrepancy (100.001-200.000 s) is not an error estimate for the 1000-s result"],
                   failures=list(op["failures"]))
        arrays = {}
        _, _, norm = au.grid(a12["zc"].shape[1], 1e-3, burn, win); T1 = a12["zc"].shape[1]
        for name in VARIANTS:
            k_, g_ = variant(co, name)
            r12 = recovered_rates(a12, m12, co, name)
            rng = dict(mean=r12[:, norm].mean(1).tolist(), min=r12.min(1).tolist(), max=r12.max(1).tolist(), note="saved 1-ms grid; not integration-step extrema")
            o12 = observe_record(r12, R, net, 1e-3, burn, win, f"{name} 12.5 us"); del r12
            o25 = observe_record(recovered_rates(a25, m25, co, name), R, net, 1e-3, burn, win, f"{name} 25 us")
            o2 = observe_record(recovered_rates(a12, m12, co, name, every=2), R, net, 2e-3, burn, win, f"{name} 12.5 us 2 ms")
            z0 = z0_of(m12); kr = np.empty((N, T1))
            for i in range(N):
                zi = np.asarray(a12["zc"][i]); ci = k_[i] * np.abs(zi) ** 2 + np.real(g_[i] * zi ** 2)
                kr[i] = const_control(np.asarray(a12["r"][1, i, 1::2])[norm].mean(), m12["filter_initialization"]["SL"][i], ci[norm].mean(),
                                      k_[i] * abs(z0[i]) ** 2 + np.real(g_[i] * z0[i] ** 2), m12["identity"]["dt_s"], T1)
            okc = observe_record(kr, R, net, 1e-3, burn, win, f"{name} constant"); del kr
            ev(event="observations", variant=name)
            num = numerical(o12, o25, o2)
            rows = verify(recovery_rows(o12, o25, o2, okc, op, ping_sep, name), num)
            fails = o12["failures"] + o25["failures"] + o2["failures"] + okc["failures"]
            res["variants"][name] = dict(rows=rows, numerical=num, counts=counts(rows), failures=fails, rate_summary=rng, norm_means=o12["means"])
            for tagk, o in (("12p5", o12), ("25", o25), ("2ms", o2), ("const", okc)):
                for k in KEYS:
                    for w in o["windows"]:
                        arrays[f"{name}|{tagk}|{k[0]}|{k[1]}|{w}"] = o["coeffs"][k][w]; arrays[f"var|{name}|{tagk}|{k[0]}|{k[1]}|{w}"] = o["var"][k][w]
                    arrays[f"valid|{name}|{tagk}|{k[0]}|{k[1]}"] = o["valid"][k]
        for k in KEYS:
            for w in op["windows"]:
                arrays[f"PING|{k[0]}|{k[1]}|{w}"] = op["coeffs"][k][w]
        arrays["freq_primary"] = np.fft.rfftfreq(int(round(win / 1e-3)), 1e-3)[nc.band_bins(np.fft.rfftfreq(int(round(win / 1e-3)), 1e-3), BAND)]
        np.savez(npz_p, **arrays)
        p1 = analysis_pins(saved_path, input_sidecars, co)
        if p1 != p0:
            raise RuntimeError("pins changed during the analysis")
        res.update(analysis_s=time.time() - t0, peak_rss_GB=_peak_rss_gb(), pins=p0, label=label, coeffs_npz_sha256=sha(npz_p))
        json.dump(ck._clean(res), open(res_p, "w"), indent=1, allow_nan=False)
        out_b = sum(os.path.getsize(x) for x in (res_p, npz_p))
        if out_b / 1e9 > caps["output_GB"]:
            raise RuntimeError("output cap exceeded")
        ev(event="finished", analysis_s=time.time() - t0, peak_rss_GB=_peak_rss_gb(), output_bytes=out_b)
        return res
    except Exception as e:
        log["events"].append(dict(t=time.strftime("%H:%M:%S"), event="failed", error=repr(e), elapsed_s=time.time() - t0, peak_rss_GB=_peak_rss_gb()))
        json.dump(ck._clean(log), open(log_p, "w"), indent=1, default=str)
        raise


def reopen(inputs):
    """Fresh read-only memory maps of the already validated caches (hashes rechecked against the sidecars), so that
    pages touched by the validation scan are unmapped before the analysis."""
    out = {}
    for k, (a, m) in inputs.items():
        arr = {}
        for q, c in m["caches"].items():
            p = os.path.join(HERE, c["path"])
            if sha(p) != c["sha256"]:
                raise RuntimeError(f"{m['tag']}: {q} hash changed since validation")
            arr[q] = np.load(p, mmap_mode="r")
        out[k] = (arr, m)
    return out
