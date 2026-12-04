#!/usr/bin/env python3
"""Multifrequency (quasiperiodic mixing) test for TN0486: amendment 2202c9d / 3fc7a9c of BEAT_FREQUENCY_TEST.md.

The family of all supported local-incoming difference frequencies (0.01-0.1 Hz) from the training-window carrier
components, with complex product amplitudes summed before power is formed, is tested against the held-out low-pass
firing rate: a spectral joint test (continuum plus one gain times the family template, against the continuum and
against the strongest pair), a waveform forecast with one quadrature-coefficient pair per parcel, a conditional
comparison of the full a conj(c) predictor with a finite-mode reconstruction, and description-length differences.
Settings: settings_multifreq.json (and settings.json for the detector, windows and calibration).

    ../../manuscript/code/.venv/bin/python multifreq.py run dev|val [workers]
    ../../manuscript/code/.venv/bin/python multifreq.py summarize
"""
import json, os, sys, time
import numpy as np
from scipy import stats
import beat_test as bt

MF_PATH = os.path.join(bt.HERE, "settings_multifreq.json"); MF = json.load(open(MF_PATH))
B_LO, B_HI = MF["band_bins"]; KB = np.arange(B_LO, B_HI + 1)
KFIT = np.arange(bt.K_LO, bt.K_HI + 1); LNFIT = np.log(KFIT * bt.DF); NB = bt.K_HI + bt.TOL + 4


class Tmpl:
    """Bending continuum plus g >= 0 times a fixed template T (aligned with the fit bins)."""
    p = 5

    def __init__(self, T):
        self.T = np.asarray(T, float)

    def logS(self, th, lnf):
        return np.log(np.exp(bt.Bend.logS(th[:, :4], lnf)) + th[:, 4:5] * self.T[None])

    def logS_J(self, th, lnf):
        L0, J0 = bt.Bend.logS_J(th[:, :4], lnf); S0 = np.exp(L0); S = S0 + th[:, 4:5] * self.T[None]
        J = np.empty(S.shape + (5,)); J[..., :4] = J0 * (S0 / S)[..., None]; J[..., 4] = self.T[None] / S
        return np.log(S), J

    def bounds(self, m):
        lo, hi = bt.Bend.bounds(m); gmax = 1e4 * m / max(self.T.max(), 1e-300)
        return np.c_[lo, np.zeros_like(m)], np.c_[hi, gmax]


def fit_m0(P, starts=None):
    Pin = P[:, KFIT]
    st = [bt.Bend.init(Pin, LNFIT)] + (bt.Bend.fixed_starts(Pin) if starts is None else starts)
    return bt.whittle_fit(bt.Bend, Pin, LNFIT, st)


def fit_tmpl(P, T, th0, g_obs=None, draw=False):
    """Observed fits start from g = 0, 0.3 and 3 times the mean level over the template maximum (and g_obs); reference-draw
    refits start from g = 0 and g_obs (or 0.3 times the level)."""
    model = Tmpl(T[KFIT]); Pin = P[:, KFIT]; B = P.shape[0]; m = Pin.mean(1)
    g1 = 0.3 * m / max(T[KFIT].max(), 1e-300)
    gs = [np.zeros(B), np.full(B, g_obs) if g_obs is not None else g1] if draw else [np.zeros(B), g1, 10 * g1] + ([np.full(B, g_obs)] if g_obs is not None else [])
    starts = [np.c_[th0, g] for g in gs]
    return bt.whittle_fit(model, Pin, LNFIT, starts)


def coef(x, w, fs):
    """PSD-normalized Hann Fourier coefficients of the demeaned window(s) along the last axis (|coef|^2 = one-sided PSD)."""
    x = x - x.mean(-1, keepdims=True); return np.fft.rfft(x * w, axis=-1) * np.sqrt(2.0 / (fs * np.sum(w ** 2)))


def amp_at(x, f, w):
    """Hann-weighted complex amplitude of exp(i 2 pi f t) in a window, phase referenced to the window start."""
    e = np.exp(-2j * np.pi * np.outer(f, np.arange(x.size) / bt.FS)); return (e @ (w * x)) / w.sum()


def gains(Ys, Xs):
    """Real least-squares coefficients b with Ys ~ sum_m b_m Xs[m] on complex coefficients (stacked real and imaginary parts)."""
    A = np.stack([np.concatenate([X.real.ravel(), X.imag.ravel()]) for X in Xs], 1); y = np.concatenate([Ys.real.ravel(), Ys.imag.ravel()])
    b, *_ = np.linalg.lstsq(A, y, rcond=None); return b


def r2(Ys, Yp):
    return float(1.0 - np.sum(np.abs(Ys - Yp) ** 2) / np.sum(np.abs(Ys) ** 2))


def dl_bits(Ys_all, Yp_all, K, n_par):
    """Description length (bits) of the held-out band coefficients given a prediction: complex Gaussian residual with the
    bending continuum refitted to the residual periodogram over the fit range, plus 0.5 log2(N_eff) per real parameter."""
    R = Ys_all - Yp_all; P = np.mean(np.abs(R) ** 2, 0)[None, :]
    th, _ = fit_m0(P); S = np.exp(bt.Bend.logS(th, np.log(KB * bt.DF)))[0]
    nll = np.sum(np.log(S)[None, :] + np.abs(R[:, KB]) ** 2 / S[None, :]) / np.log(2.0)
    n_eff = 2 * KB.size * K
    return float(nll + 0.5 * np.log2(n_eff) * n_par)


def find_pair(pa, pc, nom):
    ia = int(np.argmin(np.abs(pa["f"] - nom["f_local_offset_hz"]))); ic = int(np.argmin(np.abs(pc["f"] - nom["f_incoming_offset_hz"])))
    return ia, ic


def mf_case(sset, j, i, nom, rng, d_min, d_max):
    R = bt.SET["records"][sset]; rec = bt.Record(sset, j); a = rec.arr("a"); c = rec.arr("c"); s = rec.arr("s")
    w = bt.hann(bt.NWIN); Ktr = len(R["train"]); K = len(R["test"])
    s_tr = [rec.slc(lo, hi) for lo, hi in R["train"]]; s_te = [rec.slc(lo, hi) for lo, hi in R["test"]]
    t_ref = rec.t[s_te[0].start]
    A = [np.asarray(a[i, sl]) for sl in s_tr]; C = [np.asarray(c[i, sl]) for sl in s_tr]
    Pa = np.mean([bt.psd_two(x, w) for x in A], 0); Pc = np.mean([bt.psd_two(x, w) for x in C], 0)
    pa = bt.detect(Pa, bt.F2, Ktr); pc = bt.detect(Pc, bt.F2, Ktr)
    D = pa["f"][:, None] - pc["f"][None, :]; ii, jj = np.nonzero((np.abs(D) >= 0.01 - 1e-12) & (np.abs(D) <= 0.1 + 1e-12))
    out = dict(n_local=int(pa["k"].size), n_incoming=int(pc["k"].size), family_size=int(ii.size))
    if not ii.size:
        out["status"] = "no_family"; return out
    d = D[ii, jj]
    # product amplitudes referenced to t_ref, averaged over training windows
    Z = np.zeros(ii.size, complex)
    for wi, sl in enumerate(s_tr):
        al = amp_at(A[wi], pa["f"], w); ga = amp_at(C[wi], pc["f"], w); tw = rec.t[sl.start]
        Z += al[ii] * np.conj(ga[jj]) * np.exp(-2j * np.pi * d * (tw - t_ref))
    Z /= Ktr
    ia, ic = find_pair(pa, pc, nom); pidx = int(np.nonzero((ii == ia) & (jj == ic))[0][0])

    def zwin(sl, sel):
        tt = rec.t[sl] - t_ref; return np.exp(2j * np.pi * np.outer(tt, d[sel])) @ Z[sel]

    allsel = np.arange(ii.size); psel = np.array([pidx])
    Ys = {k: np.stack([coef(np.asarray(s[i, sl], float), w, bt.FS) for sl in sls]) for k, sls in (("tr", s_tr), ("te", s_te))}
    if not np.all(np.isfinite(Ys["te"])):
        out["status"] = "excluded"; out["reasons"] = ["nonfinite_rate"]; return out
    pred = {}
    for name, sel in (("family", allsel), ("pair", psel)):
        Ztr = [zwin(sl, sel) for sl in s_tr]; Zte = [zwin(sl, sel) for sl in s_te]
        Xre_tr = np.stack([coef(z.real, w, bt.FS) for z in Ztr]); Xim_tr = np.stack([coef(z.imag, w, bt.FS) for z in Ztr])
        Xre_te = np.stack([coef(z.real, w, bt.FS) for z in Zte]); Xim_te = np.stack([coef(z.imag, w, bt.FS) for z in Zte])
        b = gains(Ys["tr"][:, KB], [Xre_tr[:, KB], Xim_tr[:, KB]])
        Yp = b[0] * Xre_te + b[1] * Xim_te
        T = np.mean((np.abs(Xre_te) ** 2 + np.abs(Xim_te) ** 2) / 2.0, 0)
        pred[name] = dict(b=b, Yp=Yp, T=T, r2=r2(Ys["te"][:, KB], Yp[:, KB]))
    # conditional reconstruction: full a conj(c) and finite-mode projection
    cond = {}
    for name in ("full", "finite_mode"):
        X = {}
        for part, sls in (("tr", s_tr), ("te", s_te)):
            xr = []; xi = []
            for sl in sls:
                aw = np.asarray(a[i, sl]); cw = np.asarray(c[i, sl])
                if name == "finite_mode":
                    tt = np.arange(aw.size) / bt.FS
                    Ea = np.exp(2j * np.pi * np.outer(tt, pa["f"])); Ec = np.exp(2j * np.pi * np.outer(tt, pc["f"]))
                    aw = Ea @ np.linalg.lstsq(Ea, aw, rcond=None)[0]; cw = Ec @ np.linalg.lstsq(Ec, cw, rcond=None)[0]
                p = aw * np.conj(cw); xr.append(coef(p.real, w, bt.FS)); xi.append(coef(p.imag, w, bt.FS))
            X[part] = (np.stack(xr), np.stack(xi))
        b = gains(Ys["tr"][:, KB], [X["tr"][0][:, KB], X["tr"][1][:, KB]])
        Yp = b[0] * X["te"][0] + b[1] * X["te"][1]; cond[name] = dict(r2=r2(Ys["te"][:, KB], Yp[:, KB]), Yp=Yp)
    # held-out spectrum, continuum and joint spectral test
    P = np.mean(np.abs(Ys["te"]) ** 2, 0)[None, :NB]
    th0, nll0 = fit_m0(P); th0 = th0[0]
    th1, nll1 = fit_tmpl(P, pred["pair"]["T"][:NB], th0[None]); th2, nll2 = fit_tmpl(P, pred["family"]["T"][:NB], th0[None])
    lam_f = float(2 * K * (nll0[0] - nll2[0])); lam_p = float(2 * K * (nll0[0] - nll1[0]))
    Mb = bt.block_matrix(KFIT); S0 = np.exp(bt.Bend.logS(th0[None], LNFIT))[0]; Q = float(bt.q_stat(P[0, KFIT] / S0, Mb))
    # descriptive: relative amplitudes, band coverage
    kfam = np.unique(np.round(np.abs(d) / bt.DF).astype(int)); kfam = kfam[(kfam >= B_LO) & (kfam <= B_HI)]
    Sb = np.exp(bt.Bend.logS(th0[None], np.log(np.maximum(kfam, 1) * bt.DF)))[0] if kfam.size else np.zeros(0)
    rho = float(stats.spearmanr(np.sqrt(pred["family"]["T"][kfam]), np.sqrt(np.maximum(P[0, kfam] - Sb, 0))).statistic) if kfam.size >= 3 else np.nan
    cov = np.zeros(KB.size, bool)
    for k in kfam:
        cov |= np.abs(KB - k) <= bt.TOL
    # description lengths (bits) relative to the aperiodic baseline
    Yte = Ys["te"]; nloc, ninc = int(pa["k"].size), int(pc["k"].size); ncomp = nloc + ninc
    L0 = dl_bits(Yte, 0 * Yte, K, 4)
    dl = dict(pair_forecast=dl_bits(Yte, pred["pair"]["Yp"], K, 4 + 2 + 6) - L0, family_forecast=dl_bits(Yte, pred["family"]["Yp"], K, 4 + 2 + 3 * ncomp) - L0,
              conditional_full=dl_bits(Yte, cond["full"]["Yp"], K, 4 + 2) - L0,
              conditional_finite_mode=dl_bits(Yte, cond["finite_mode"]["Yp"], K, 4 + 2 + ncomp + 2 * K * ncomp) - L0)
    obs = dict(lam_f=lam_f, lam_p=lam_p, delta=lam_f - lam_p, Q=Q, r2_f=pred["family"]["r2"], r2_p=pred["pair"]["r2"])
    cal = calibrate_mf(sset, th0, P, pred, obs, nll2, th2, rng, d_min, d_max)
    pr = cal["p"]
    out.update(status="scored", n_draws=cal["n_draws"], lambda_family=lam_f, lambda_pair=lam_p, delta_family_minus_pair=lam_f - lam_p,
               g_family=float(th2[0, 4]), g_pair=float(th1[0, 4]), p_family=pr["lam_f"], p_pair_spectral=pr["lam_p"], p_delta=pr["delta"], p_fit=pr["Q"],
               adequate=bool(pr["Q"] >= bt.SET["adequacy"]["p_min"]),
               r2_family_forecast=pred["family"]["r2"], r2_pair_forecast=pred["pair"]["r2"], p_wave_family=pr["r2_f"], p_wave_pair=pr["r2_p"],
               gains_family=pred["family"]["b"].tolist(), gains_pair=pred["pair"]["b"].tolist(),
               r2_conditional_full=cond["full"]["r2"], r2_conditional_finite_mode=cond["finite_mode"]["r2"],
               preserved_fraction=(cond["finite_mode"]["r2"] / cond["full"]["r2"] if cond["full"]["r2"] > 0 else np.nan),
               dl_bits_vs_aperiodic=dl, family_bins_in_band=int(kfam.size), band_coverage=float(cov.mean()), rel_amp_spearman=rho,
               template_family_band_power=float(np.sum(pred["family"]["T"][KB]) * bt.DF), template_pair_band_power=float(np.sum(pred["pair"]["T"][KB]) * bt.DF),
               null_median=cal["null_median"], null_q95=cal["null_q95"],
               _P=P[0, :bt.K_HI + 1], _S0=S0, _Tf=pred["family"]["T"][:bt.K_HI + 1], _Tp=pred["pair"]["T"][:bt.K_HI + 1],
               _S2=np.exp(Tmpl(pred["family"]["T"][KFIT]).logS(th2, LNFIT))[0])
    return out


def calibrate_mf(sset, th0, P, pred, obs, nll2, th2, rng, d_min, d_max):
    cal = bt.SET["calibration"]; sim = bt.Sim(sset); Mb = bt.block_matrix(KFIT); K = len(bt.SET["records"][sset]["test"])
    xb = sim.windows(sim.series(bt.Bend, np.broadcast_to(th0, (cal["bootstrap_draws"], 4)), rng))
    Pb = bt.psd_one(xb, sim.w, sim.fs).mean(1)[:, :NB]
    thb, _ = fit_m0(Pb, [np.broadcast_to(th0, (Pb.shape[0], 4))]); cov = np.cov(thb.T) + 1e-10 * np.eye(4)
    lo, hi = bt.Bend.bounds(np.array([np.exp(th0[0]) + np.exp(th0[3])]))
    Yf = pred["family"]["Yp"][:, KB]; Yq = pred["pair"]["Yp"][:, KB]; Tf = pred["family"]["T"][:NB]; Tp = pred["pair"]["T"][:NB]
    keys = ["lam_f", "lam_p", "delta", "Q", "r2_f", "r2_p"]; cnt = {k: 0 for k in keys}; n = 0; null = {k: [] for k in keys}
    while True:
        B = cal["batch"]; thg = np.clip(rng.multivariate_normal(th0, cov, size=B), lo, hi)
        x = sim.series(bt.Bend, thg, rng); Xw = sim.windows(x); Y = coef(Xw, sim.w, sim.fs); Pd = np.mean(np.abs(Y) ** 2, 1)[:, :NB]
        t0, n0 = fit_m0(Pd, [np.broadcast_to(th0, (B, 4))])
        _, n1 = fit_tmpl(Pd, Tp, t0, draw=True); _, n2 = fit_tmpl(Pd, Tf, t0, g_obs=float(th2[0, 4]), draw=True)
        S0d = np.exp(bt.Bend.logS(t0, LNFIT))
        st = dict(lam_f=2 * K * (n0 - n2), lam_p=2 * K * (n0 - n1), Q=bt.q_stat(Pd[:, KFIT] / S0d, Mb),
                  r2_f=1 - np.sum(np.abs(Y[:, :, KB] - Yf[None]) ** 2, (1, 2)) / np.sum(np.abs(Y[:, :, KB]) ** 2, (1, 2)),
                  r2_p=1 - np.sum(np.abs(Y[:, :, KB] - Yq[None]) ** 2, (1, 2)) / np.sum(np.abs(Y[:, :, KB]) ** 2, (1, 2)))
        st["delta"] = st["lam_f"] - st["lam_p"]; n += B
        for k in keys:
            cnt[k] += int(np.sum(st[k] >= obs[k]))
            if len(null[k]) < 4000:
                null[k].extend(st[k][:4000 - len(null[k])].tolist())
        if n >= d_max or (n >= d_min and cnt["lam_f"] >= cal["h_stop"]):
            break
    return dict(n_draws=n, p={k: (cnt[k] + 1) / (n + 1) for k in keys}, null_median={k: float(np.median(v)) for k, v in null.items()},
                null_q95={k: float(np.quantile(v, 0.95)) for k, v in null.items()})


def _worker(args):
    sset, j, i, nom = args; rec = bt.SET["records"][sset]
    rng = np.random.default_rng([bt.SET["calibration"]["seed"], rec["ics"][j], i, 7])
    t1 = time.time(); r = mf_case(sset, j, i, nom, rng, bt.SET["calibration"]["D_min"], bt.SET["calibration"]["D_max"]); r["seconds"] = time.time() - t1
    return j, i, r


def cmd_run(sset, workers=4):
    from multiprocessing import Pool
    nom = json.load(open(os.path.join(bt.HERE, sset, "nominations.json")))["rows"]; R = bt.SET["records"][sset]
    jobs = [(sset, R["ids"].index(r["record"]), r["parcel"], r["primary"]) for r in nom if r["primary"]["status"] == "nominated"]
    res = {}; spectra = {}; t0 = time.time(); log = open(os.path.join(bt.HERE, sset, "mf_log.txt"), "a")
    with Pool(workers) as pool:
        for n, (j, i, r) in enumerate(pool.imap_unordered(_worker, jobs, chunksize=1)):
            for k in [k for k in r if k.startswith("_")]:
                spectra[f"ic{R['ics'][j]}_p{i:02d}_{k[1:]}"] = r.pop(k)
            res[f"{j}:{i}"] = r
            msg = (f"{n + 1}/{len(jobs)} ic{R['ics'][j]} p{i} fam={r.get('family_size')} lamF={r.get('lambda_family', np.nan):.3g} pF={r.get('p_family', np.nan):.3g} "
                   f"lamP={r.get('lambda_pair', np.nan):.3g} r2F={r.get('r2_family_forecast', np.nan):.3g} r2full={r.get('r2_conditional_full', np.nan):.3g} "
                   f"r2fm={r.get('r2_conditional_finite_mode', np.nan):.3g} draws={r.get('n_draws')} {time.time() - t0:.0f}s")
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
    np.savez_compressed(os.path.join(bt.HERE, sset, "mf_spectra.npz"), **spectra)
    rows = []
    for r in nom:
        j = R["ids"].index(r["record"]); o = dict(set=sset, record=r["record"], ic=r["ic"], parcel=r["parcel"], label=r["label"], primary_status=r["primary"]["status"],
                                                  reasons=r["primary"].get("reasons"))
        o["mf"] = res.get(f"{j}:{r['parcel']}"); rows.append(o)
    bt.jdump(dict(set=sset, settings_sha256=bt.sha256(bt.SETTINGS_PATH), mf_settings_sha256=bt.sha256(MF_PATH), code_sha256=bt.sha256(os.path.abspath(__file__)),
                  rows=rows), os.path.join(bt.HERE, sset, "mf_scores.json"))


if __name__ == "__main__":
    if sys.argv[1] == "run":
        cmd_run(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif sys.argv[1] == "summarize":
        import summarize_mf; summarize_mf.main()
    else:
        raise SystemExit(__doc__)
