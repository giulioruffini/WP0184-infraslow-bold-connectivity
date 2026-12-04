"""Saved-data accounting of what the pyramidal voltage offset does to the target parcel in the PING+ dose block 3b3cfe4
(Klaus, 28 November 2026, for K's question on the mechanism). No simulation of the network is run.

Inputs, all read-only and checked against their recorded SHA-256:
  notes/2026-11-27_klaus_tdcsdose/analysis_report.json        the declared report (sources and cross-checks)
  the twelve dose archives and the two matched native archives named in its `comparison.sources`
  notes/2026-10-22_klaus_natc/demod/*.npz                     20-Hz gamma envelopes of all 82 parcels in the two native records
  notes/2026-11-27_kaiti_tdcs_followup/local_screen.{py,json} Kaiti's isolated-parcel calculation (its `stats` function is called,
                                                              unchanged, on a finer offset grid; her nine tabulated rows are reproduced)

Definitions (target t = parcel 25, left rostral middle frontal; windows [1002, 1998] s and [2002, 2998] s, the guarded scoring windows
of the production carrier diagnostics; ISO = [0.01, 0.1) Hz):
  a(t)   complex gamma envelope of the parcel's firing rate, a = 2 LP[(r - <r>) exp(-i 2 pi 40.8 t)], 20 samples per second
  c(t)   the same for the parcel's incoming input C = G sum_j W_tj (r_j - m)
  E(t)   |a(t)|^2, the squared gamma envelope (its mean is twice the demodulated carrier variance); s(t) the firing rate passed through the
         same FIR low-pass without demodulation (passband to 3 Hz, stopband from 8 Hz; saved as a trace for the natives only)
  band powers follow the production convention (mean removed, Hann, one-sided, variance units; r1_q2._hann_fft and _band_sums)
  local and incoming BOLD components: the linear BOLD responses to 270 r_f + p and to C_f (bold_component_coef), put under the matched
  native normalization as in Kaiti's covariance_followup.py; K = LL + LC + CL + CC is the ISO-band covariance

Accounting identities (exact by construction; they allocate nothing causally and, for the dose records, test nothing: kappa is defined
from the observed power ratio; see Kaiti's audit notes/2026-11-28_kaiti_tdcs_mechanism/envelope_audit.md):
  P_s = kappa^2 * <E>^2 * (P_E / <E>^2) * (P_E,ISO / P_E),  kappa^2 := P_s,ISO / P_E,ISO           (target rate ISO power)
  FC_tj = [K^LL_tj + K^LC_tj] / (s_t s_j) + [K^CL_tj + K^CC_tj] / (s_t s_j)                         (local- and incoming-component terms)

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsdose_mechanism/mechanism.py
writes mechanism.json and mechanism_tables.md next to this file.
"""
import hashlib, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "manuscript/code/ping")); sys.path.insert(0, os.path.join(ROOT, "notes/2026-11-27_kaiti_tdcs_followup"))
import network82 as n82

T = 25; F0 = 40.8; WINS = ((1002.0, 1998.0), (2002.0, 2998.0)); ISO = (0.01, 0.1); ICS = (1402, 1401); DOSES = (-0.5, -0.25, -0.1, 0.25, 0.5, 1.0)
REPORT = "notes/2026-11-27_klaus_tdcsdose/analysis_report.json"; REPORT_SHA = "5dee41088073aefb48b7cc698cac842f7f30a1caf6617a89a6bc93124049fd40"
NATREF = "notes/2026-11-27_kaiti_tdcs_plan/native_carrier_reference.json"; SCREEN = "notes/2026-11-27_kaiti_tdcs_followup/local_screen.json"
SCREEN_PY = "notes/2026-11-27_kaiti_tdcs_followup/local_screen.py"
GRID = (-1.0, -0.75, -0.5, -0.35, -0.25, -0.22, -0.19, -0.175, -0.15, -0.125, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.75, 0.9, 1.0,
        1.25, 1.5, 1.75, 2.0)


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def rel(p):
    return os.path.relpath(p, ROOT)


def bandpow(y, dt, lo, hi):
    """Production band power (r1_q2._hann_fft, _band_sums): mean removed, Hann, one-sided, variance units."""
    y = np.asarray(y, float); y = y - y.mean(); n = y.size; w = np.hanning(n); Y = np.fft.rfft(y * w); f = np.fft.rfftfreq(n, dt)
    wg = np.ones(f.size); wg[0] = 0.5
    if n % 2 == 0:
        wg[-1] = 0.5
    sel = (f >= lo) & (f < hi); return float(2.0 / (np.sum(w ** 2) * n) * np.sum(wg[sel] * np.abs(Y[sel]) ** 2))


def hfft(y, dt):
    y = np.asarray(y, float); y = y - y.mean(); n = y.size; return np.fft.rfftfreq(n, dt), np.fft.rfft(y * np.hanning(n))


def fweighted(A, dt):
    """r1_slcal.carrier_stats primary estimator: 40.8 Hz plus the amplitude-weighted mean phase increment."""
    return F0 + np.angle(np.sum(A[..., 1:] * np.conj(A[..., :-1]), axis=-1)) / (2 * np.pi * dt)


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def isolated(pins):
    """Kaiti's isolated-parcel statistics on a finer offset grid, at the target's frozen native mean input."""
    import local_screen as ls, nodes, normal_form as nf, r1_core as rc
    J = json.load(open(os.path.join(ROOT, SCREEN))); pins[SCREEN] = sha(os.path.join(ROOT, SCREEN)); pins[SCREEN_PY] = sha(os.path.join(ROOT, SCREEN_PY))
    bg = next(b for b in J["backgrounds"] if b["branch"] == "plus" and b["background"] == "frozen_native_mean"); inp = bg["input_per_s"]
    ih, xh, *_ = nf.hopf(nodes.NMM1, 353.0, 356.0); cubic = nf.normal_form(nodes.NMM1, ih, xh)["c1"]; rows = []; worst = 0.0
    for u in GRID:
        r = ls.stats(inp, float(u), xh, cubic)
        rows.append(dict(u_mv=float(u), oscillates=bool(r["cycle_frequency_hz"] is not None), growth_per_s=r["linear_growth_per_s"], f_hz=r["cycle_frequency_hz"],
                         damped_f_hz=r["linear_frequency_hz"], mean_rate=r["rate_mean_per_s"], rms=(r["rate_rms_per_s"] if r["cycle_frequency_hz"] is not None else 0.0),
                         rate_max=r["pyr_max"], rate_min=r["pyr_min"]))
        ref = [q for q in bg["rows"] if abs(q["u_mv"] - u) < 1e-12]
        if ref:
            q = ref[0]; worst = max(worst, abs(q["rate_mean_per_s"] - r["rate_mean_per_s"]), abs((q["cycle_frequency_hz"] or 0.0) - (r["cycle_frequency_hz"] or 0.0)),
                                    abs(q["linear_growth_per_s"] - r["linear_growth_per_s"]))
    assert worst < 1e-9, worst
    uh = bg["hopf_offset_mv"]; r0 = next(r for r in rows if r["u_mv"] == 0.0); dev = [abs(r["rms"] / (r0["rms"] * np.sqrt((r["u_mv"] - uh) / (0.0 - uh))) - 1) for r in rows if r["oscillates"]]
    return dict(sqrt_law_max_relative_deviation=float(max(dev)), frequency_slope_hz_per_mv=float(np.polyfit([r["u_mv"] for r in rows if r["oscillates"]], [r["f_hz"] for r in rows if r["oscillates"]], 1)[0]),
                input_per_s=inp, hopf_offset_mv=bg["hopf_offset_mv"], input_shift_per_mv=J["input_shift_per_mV_per_s"], rows=rows, reproduces_kaiti_rows_within=worst,
                acceleration=rc.K)


def components(z, nat_mu):
    """Per window: ISO-band covariance parts of the BOLD components under the matched native normalization (Kaiti's convention)."""
    C = z["bold_component_coef"].copy(); B = z["coef"][2, :, 0].copy(); sc = z["scale"][2, :, 0]; mult = z["bold_mu"] / nat_mu
    assert np.linalg.norm(C.sum(0) - B) / np.linalg.norm(B) < 1e-10
    C *= mult[None, None, :, None]; B *= mult[None, :, None]; out = []
    for w in range(2):
        L, I = C[:, w]; LL = sc[w] * np.real(L @ L.conj().T); LC = sc[w] * np.real(L @ I.conj().T); CC = sc[w] * np.real(I @ I.conj().T); K = LL + LC + LC.T + CC
        KB = sc[w] * np.real(B[w] @ B[w].conj().T); assert np.linalg.norm(K - KB) / np.linalg.norm(KB) < 1e-10
        out.append(dict(LL=LL, LC=LC, CL=LC.T, CC=CC, K=K))
    return out


def target_row(u, ic, wi, z, a, c, f_all, f_inc, plv, slips, q, dt, W, peers, wt, nb):
    """One row of target quantities for one record and window. a and c are the complex gamma envelopes of the target's rate and of its incoming input in the
    window, f_all the carrier frequency of every parcel, q the component covariances of this window under the matched native normalization (components)."""
    E = np.abs(a) ** 2; G2 = float(E.mean()); pE = bandpow(E, dt, 0.0, 1e9); pEiso = bandpow(E, dt, *ISO); ps = float(z["beat_iso_s"][wi, T]); amp = np.abs(a)
    coh = np.mean(a * np.conj(c)) / np.sqrt(np.mean(np.abs(a) ** 2) * np.mean(np.abs(c) ** 2)); v = np.diag(q["K"]); den = np.sqrt(v[T] * v[peers])
    F = q["K"][T, peers] / den; Floc = (q["LL"][T, peers] + q["LC"][T, peers]) / den; Finc = (q["CL"][T, peers] + q["CC"][T, peers]) / den
    row = dict(u_mv=u, ic=ic, window=wi + 1, mean_rate=float(z["rate_window"][wi, T, 0]), rate_rms=float(z["rate_window"][wi, T, 1]), gamma_25_60_power=float(z["fast_bandpow"][wi, 0, 2, T]),
               carrier_power=float(z["beat_pa"][wi, T]), incoming_carrier_power=float(z["beat_pc"][wi, T]), f_target=float(f_all[T]), f_incoming=f_inc, f_neighbors=float(np.sum(wt * f_all[peers])),
               f_neighbors_sd=float(np.sqrt(np.sum(wt * (f_all[peers] - np.sum(wt * f_all[peers])) ** 2))), plv_neighbors=float(np.sum(wt * plv[peers])), slips=slips,
               sc_weight_within_iso=float(np.sum(wt * ((np.abs(f_all[T] - f_all[peers]) >= ISO[0]) & (np.abs(f_all[T] - f_all[peers]) < ISO[1])))),
               sc_weight_below_iso=float(np.sum(wt * (np.abs(f_all[T] - f_all[peers]) < ISO[0]))),
               env_mean=float(amp.mean()), env_sd=float(amp.std()), env_cv=float(amp.std() / amp.mean()), coherence_with_incoming=float(abs(coh)), phase_with_incoming_rad=float(np.angle(coh)),
               E_mean=G2, E_relvar=pE / G2 ** 2, E_iso_share=pEiso / pE, E_iso_power=pEiso, rate_iso_power=ps, kappa=float(np.sqrt(ps / pEiso)), coh_beat_rate=float(z["beat_coh_rep_s"][wi, T]),
               bold_var=float(v[T]), bold_var_local=float(q["LL"][T, T]), bold_var_incoming=float(q["CC"][T, T]), bold_var_overlap=float(2 * q["LC"][T, T]), bold_sd=float(np.sqrt(v[T])),
               fc=F.tolist(), fc_local=Floc.tolist(), fc_incoming=Finc.tolist(), fc_mean=float(F.mean()), fc_mean_neighbors=float(F[nb].mean()), fc_mean_non_neighbors=float(F[~nb].mean()),
               fc_local_mean=float(Floc.mean()), fc_incoming_mean=float(Finc.mean()), fc_r_sc=corr(F, W[T, peers]), fc_incoming_r_sc=corr(Finc, W[T, peers]), fc_local_r_sc=corr(Floc, W[T, peers]))
    return row


def add_vs_native(r, n, W, peers, nb):
    """Adds to the row r its comparison with the matched native row n (same initial condition and window) and returns it."""
    lg = lambda k: float(np.log(r[k] / n[k])); F = np.array(r["fc"]); Fn = np.array(n["fc"]); Fi = np.array(r["fc_incoming"]); Fin = np.array(n["fc_incoming"])
    Fl = np.array(r["fc_local"]); Fln = np.array(n["fc_local"]); pred = Fin * (n["bold_sd"] / r["bold_sd"] - 1.0)
    r["vs_native"] = dict(mean_rate_pct=100 * (r["mean_rate"] / n["mean_rate"] - 1), rms_ratio=r["rate_rms"] / n["rate_rms"], gamma_power_ratio=r["gamma_25_60_power"] / n["gamma_25_60_power"],
                          carrier_power_ratio=r["carrier_power"] / n["carrier_power"], incoming_carrier_power_ratio=r["incoming_carrier_power"] / n["incoming_carrier_power"],
                          f_target_shift=r["f_target"] - n["f_target"], f_neighbors_shift=r["f_neighbors"] - n["f_neighbors"], f_incoming_shift=r["f_incoming"] - n["f_incoming"],
                          log_rate_iso=lg("rate_iso_power"), log_kappa2=2 * lg("kappa"), log_E_mean2=2 * lg("E_mean"), log_E_relvar=lg("E_relvar"), log_E_iso_share=lg("E_iso_share"),
                          env_sd_ratio=r["env_sd"] / n["env_sd"], bold_var_ratio=r["bold_var"] / n["bold_var"], bold_var_local_ratio=r["bold_var_local"] / n["bold_var_local"],
                          bold_var_incoming_ratio=r["bold_var_incoming"] / n["bold_var_incoming"], bold_sd_ratio=r["bold_sd"] / n["bold_sd"],
                          d_fc_mean=float((F - Fn).mean()), d_fc_neighbors=float((F - Fn)[nb].mean()), d_fc_non_neighbors=float((F - Fn)[~nb].mean()), d_fc_local_mean=float((Fl - Fln).mean()),
                          d_fc_incoming_mean=float((Fi - Fin).mean()), dilution_prediction_mean=float(pred.mean()),
                          r_d_incoming_vs_prediction=(corr(Fi - Fin, pred) if r["u_mv"] != 0 else None), fc_row_r_native=(corr(F, Fn) if r["u_mv"] != 0 else None),
                          predictor_residual_norm_fraction=(float(np.linalg.norm(Fi - Fin - pred) / np.linalg.norm(Fi - Fin)) if r["u_mv"] != 0 else None))
    d = r["vs_native"]; assert abs(d["log_rate_iso"] - (d["log_kappa2"] + d["log_E_mean2"] + d["log_E_relvar"] + d["log_E_iso_share"])) < 1e-10
    return d


def main():
    pins = {}; rp = os.path.join(ROOT, REPORT); assert sha(rp) == REPORT_SHA; pins[REPORT] = REPORT_SHA; R = json.load(open(rp))
    W, labels, _ = n82.load_sc82(); assert labels[T] == "L_rostralmiddlefrontal"; peers = np.array([i for i in range(82) if i != T]); wt = W[T, peers] / W[T, peers].sum(); nb = W[T, peers] > 0
    KR = json.load(open(os.path.join(ROOT, NATREF))); pins[NATREF] = sha(os.path.join(ROOT, NATREF))
    by = {(r["u_mv"], r["ic"]): r for r in R["records"]}; arch = {}; nat = {}; dem = {}
    for (u, ic), r in by.items():
        s = r["comparison"]["sources"]
        for key, tag in (("test", (u, ic)), ("native", (0.0, ic))):
            p = s[key]["archive"]
            if tag not in arch:
                assert sha(p) == s[key]["sha256"], p; pins[rel(p)] = s[key]["sha256"]; arch[tag] = np.load(p)
    for ic in ICS:
        k = KR["records"][f"s3b_q2nnative_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms"]; p = os.path.join(ROOT, k["demod"]); assert sha(p) == k["demod_sha256"]; pins[k["demod"]] = k["demod_sha256"]
        dem[ic] = np.load(p); nat[ic] = arch[(0.0, ic)]

    out = dict(scope="Saved-data accounting, release 3b3cfe4; two initial conditions with two repeated 1000-s windows each; six doses of an IC share one native record. "
                     "Identities are exact and allocate nothing causally.", target=T, label=labels[T], windows=[list(w) for w in WINS], iso_band=list(ISO),
               sc=dict(neighbors=int(nb.sum()), non_neighbors=int((~nb).sum()), in_strength=float(W[T].sum()), weight_range_connected=[float(W[T, peers][nb].min()), float(W[T, peers][nb].max())]))
    out["isolated"] = isolated(pins)

    # ---- every parcel of the native records: the slow rate against the squared gamma envelope --------------------------------------
    nat_all = []
    for ic in ICS:
        d = dem[ic]; t = d["t"]; dt = float(t[1] - t[0])
        for wi, (lo, hi) in enumerate(WINS):
            mk = (t >= lo) & (t < hi)
            for i in range(82):
                E = np.abs(d["a"][i, mk]) ** 2; s = d["s"][i, mk]; f, S = hfft(s, dt); _, X = hfft(E, dt); row = dict(ic=ic, window=wi + 1, node=i)
                for name, (blo, bhi) in (("iso", ISO), ("b01_1", (0.1, 1.0)), ("b1_3", (1.0, 3.0))):
                    b = (f >= blo) & (f < bhi); g = np.sum(S[b] * np.conj(X[b])).real / np.sum(np.abs(X[b]) ** 2)
                    row[name] = dict(gain=float(g), r2=float(1 - np.sum(np.abs(S[b] - g * X[b]) ** 2) / np.sum(np.abs(S[b]) ** 2)))
                nat_all.append(row)
    summ = {}
    for name in ("iso", "b01_1", "b1_3"):
        g = np.array([r[name]["gain"] for r in nat_all]); r2 = np.array([r[name]["r2"] for r in nat_all])
        summ[name] = dict(gain_median=float(np.median(g)), gain_min=float(g.min()), gain_max=float(g.max()), r2_median=float(np.median(r2)), r2_min=float(r2.min()), r2_max=float(r2.max()), n=int(g.size))
    tg = [r for r in nat_all if r["node"] == T]
    out["native_rate_vs_envelope"] = dict(all_parcels=summ, target=[dict(ic=r["ic"], window=r["window"], gain=r["iso"]["gain"], r2=r["iso"]["r2"]) for r in tg],
                                          note="One-coefficient regression s = gain * |a|^2 within each band, per parcel, window and IC (82 x 2 x 2 fits)")

    # ---- the target, window by window ------------------------------------------------------------------------------------------------
    rows = []; worst = dict(iso_vs_report=0.0, fc_vs_report=0.0, seed_r_vs_report=0.0, bold_vs_report=0.0, f_native_vs_kaiti=0.0, f_dose_vs_archive=0.0, rms_vs_report=0.0)
    comp = {}
    for ic in ICS:
        t = dem[ic]["t"]; dt = float(t[1] - t[0]); comp[(0.0, ic)] = components(nat[ic], nat[ic]["bold_mu"]); kref = KR["records"][f"s3b_q2nnative_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms"]["windows"]
        for u in (0.0,) + DOSES:
            z = arch[(u, ic)]
            if u != 0.0:
                assert float(z["field_u_mv"][0]) == u and np.array_equal(z["tgt_demod_t"], t); comp[(u, ic)] = components(z, nat[ic]["bold_mu"])
            for wi, (lo, hi) in enumerate(WINS):
                mk = (t >= lo) & (t < hi)
                if u == 0.0:
                    A = dem[ic]["a"][:, mk]; a = A[T]; c = dem[ic]["c"][T, mk]; f_all = fweighted(A, dt); f_inc = float(fweighted(c, dt)); U = A / np.abs(A)
                    plv = np.abs(np.mean(U[T][None] * np.conj(U), axis=1)); slips = int(np.sum(np.abs(np.angle(a[1:] * np.conj(a[:-1]))) > np.pi / 2))
                    worst["f_native_vs_kaiti"] = max(worst["f_native_vs_kaiti"], float(np.max(np.abs(f_all - np.array(kref[wi]["rate"]["f"])))))
                else:
                    a = z["tgt_a"][mk]; c = z["tgt_c"][mk]; f_all = z["car_f"][wi]; f_inc = float(z["inc_f"][wi, T]); plv = z["car_plv_t"][wi]; slips = int(z["car_slips"][wi, T])
                    worst["f_dose_vs_archive"] = max(worst["f_dose_vs_archive"], abs(float(fweighted(a, dt)) - f_all[T]), abs(float(fweighted(c, dt)) - f_inc))
                row = target_row(u, ic, wi, z, a, c, f_all, f_inc, plv, slips, comp[(u, ic)][wi], dt, W, peers, wt, nb)
                rows.append(row)
    key = {(r["u_mv"], r["ic"], r["window"]): r for r in rows}
    for r in rows:
        n = key[(0.0, r["ic"], r["window"])]; d = add_vs_native(r, n, W, peers, nb); F = np.array(r["fc"])
        if r["u_mv"] != 0:
            rr = by[(r["u_mv"], r["ic"])]; mw = rr["metrics"]["windows"][r["window"] - 1]; cw = rr["comparison"]["windows"][r["window"] - 1]["observables"]["BOLD_fixed_native"]
            for obs, name in (("rate", "rate"), ("BOLD_fixed_native", "bold")):
                lr = np.log(np.array(rr["comparison"]["windows"][r["window"] - 1]["observables"][obs]["power"]["ratio_per_region"], float))[peers]
                d[f"log_iso_{name}_neighbors_median"] = float(np.median(lr[nb])); d[f"log_iso_{name}_others_median"] = float(np.median(lr[~nb]))
            worst["iso_vs_report"] = max(worst["iso_vs_report"], abs(d["log_rate_iso"] - mw["endpoints"]["rate_iso"]["log_ratio"]))
            worst["bold_vs_report"] = max(worst["bold_vs_report"], abs(np.log(d["bold_var_ratio"]) - mw["endpoints"]["bold_fixed_iso"]["log_ratio"]))
            worst["rms_vs_report"] = max(worst["rms_vs_report"], abs(np.log(d["rms_ratio"]) - mw["rate"]["target_rms_log_ratio"]))
            worst["fc_vs_report"] = max(worst["fc_vs_report"], float(np.max(np.abs(F - np.array(cw["target_seed"]["values"])))), abs(d["d_fc_mean"] - cw["target_seed"]["mean_change"]))
            worst["seed_r_vs_report"] = max(worst["seed_r_vs_report"], abs(d["fc_row_r_native"] - cw["target_seed"]["r_native"]), abs(r["fc_r_sc"] - cw["target_seed"]["r_sc"]))
    assert worst["fc_vs_report"] < 1e-9 and worst["seed_r_vs_report"] < 1e-9 and worst["bold_vs_report"] < 1e-9 and worst["rms_vs_report"] < 1e-9 and worst["f_native_vs_kaiti"] < 1e-9 and worst["f_dose_vs_archive"] < 1e-9
    # Kaiti's covariance table, +0.50 against -0.50 mV: local and incoming variance ratios
    kt = {(1402, 1): (3.00, 1.04), (1402, 2): (5.85, 1.31), (1401, 1): (6.38, 0.76), (1401, 2): (7.58, 1.20)}; kworst = 0.0
    for (ic, w), (rl, ri) in kt.items():
        p, m = key[(0.5, ic, w)], key[(-0.5, ic, w)]; kworst = max(kworst, abs(p["bold_var_local"] / m["bold_var_local"] - rl), abs(p["bold_var_incoming"] / m["bold_var_incoming"] - ri))
    assert kworst < 0.006, kworst

    # ---- reproducibility across the two initial conditions, and the native baselines -------------------------------------------------
    repro = []
    for u in DOSES:
        wm = {ic: {k: 0.5 * sum(np.array(key[(u, ic, w)][k]) - np.array(key[(0.0, ic, w)][k]) for w in (1, 2)) for k in ("fc", "fc_local", "fc_incoming")} for ic in ICS}
        allm = 0.5 * (wm[1402]["fc"] + wm[1401]["fc"])
        repro.append(dict(u_mv=u, cross_ic_r_fc=corr(wm[1402]["fc"], wm[1401]["fc"]), cross_ic_r_incoming=corr(wm[1402]["fc_incoming"], wm[1401]["fc_incoming"]),
                          cross_ic_r_local=corr(wm[1402]["fc_local"], wm[1401]["fc_local"]), r_mean_change_vs_sc=corr(allm, W[T, peers]),
                          report_cross_ic_r_fc=next(d for d in R["doses"] if d["u_mv"] == u)["cross_ic_target_edge_change"]["BOLD_fixed_native"]["window_mean"]["r"]))
        assert abs(repro[-1]["cross_ic_r_fc"] - repro[-1]["report_cross_ic_r_fc"]) < 1e-9
    base = dict(windows={ic: {k: corr(key[(0.0, ic, 1)][k], key[(0.0, ic, 2)][k]) for k in ("fc", "fc_local", "fc_incoming")} for ic in ICS},
                ics={w: {k: corr(key[(0.0, 1402, w)][k], key[(0.0, 1401, w)][k]) for k in ("fc", "fc_local", "fc_incoming")} for w in (1, 2)})
    out.update(rows=rows, reproducibility=repro, native_baseline=base,
               checks=dict(worst_abs_difference=worst, kaiti_covariance_table_max_abs_difference=kworst, iso_note="rate ISO log ratios here use the guarded windows of the saved "
                           "demodulation statistic (beat_iso_s); the report scores [1000, 2000) and [2000, 3000) s"), pins=pins)
    json.dump(out, open(os.path.join(HERE, "mechanism.json"), "w"), indent=1, allow_nan=False)
    open(os.path.join(HERE, "mechanism_tables.md"), "w").write(tables(out))
    md, tex = summary(out); open(os.path.join(HERE, "summary_table.md"), "w").write(md); open(os.path.join(HERE, "summary_table.tex"), "w").write(tex)
    print("checks", json.dumps(worst), "kaiti table", kworst)


def summary(o):
    """The target at -0.50 mV, without offset and at +1.00 mV, one row per quantity: Markdown and LaTeX, generated so that no number is copied by hand."""
    rows = o["rows"]; iso = {r["u_mv"]: r for r in o["isolated"]["rows"]}; US = (-0.5, 0.0, 1.0)
    def rg(u, f, fmt, pre="", post=""):
        v = [f(r) for r in rows if r["u_mv"] == u]; a, b = format(min(v), fmt), format(max(v), fmt)
        return (pre + (a if a == b else (f"{a} to {b}" if (min(v) < 0 or fmt.startswith("+")) else f"{a}–{b}")) + post).replace("-", "−")
    def line(name, f, fmt, pre="", post="", remark=""):
        return [name] + [rg(u, f, fmt, pre, post) for u in US] + [remark]
    vn = lambda k: (lambda r: r["vs_native"][k])
    b = o["native_baseline"]["windows"]; base = sorted(b[k]["fc"] for k in b)
    T = [line("Mean firing rate (s⁻¹)", lambda r: r["mean_rate"], ".3f", remark=f"alone: {iso[-0.5]['mean_rate']:.3f}, {iso[0.0]['mean_rate']:.3f}, {iso[1.0]['mean_rate']:.3f}"),
         line("change (%)", vn("mean_rate_pct"), "+.1f"),
         line("Gamma amplitude: RMS of the rate (s⁻¹)", lambda r: r["rate_rms"], ".3f", remark=f"alone: 0 (no oscillation), {iso[0.0]['rms']:.3f}, {iso[1.0]['rms']:.3f}"),
         line("ratio to no offset", vn("rms_ratio"), ".2f", pre="×"),
         line("Gamma power, 25–60 Hz, ratio", vn("gamma_power_ratio"), ".2f", pre="×"),
         line("Gamma frequency (Hz)", lambda r: r["f_target"], ".2f"),
         line("shift (Hz)", vn("f_target_shift"), "+.2f", remark=f"alone: {iso[1.0]['f_hz'] - iso[0.0]['f_hz']:+.2f} Hz at +1.00 mV"),
         line("Target minus its neighbors (Hz)", lambda r: r["f_target"] - r["f_neighbors"], "+.2f",
              remark=f"spread of the neighbors (SD): {min(r['f_neighbors_sd'] for r in rows if r['u_mv'] == 0):.2f} Hz"),
         line("Modulation depth of the gamma envelope (%)", lambda r: 100 * r["env_cv"], ".0f"),
         line("Phase slips per 1000-s window", lambda r: r["slips"], "d"),
         line("ISO power of the firing rate, ratio", lambda r: float(np.exp(r["vs_native"]["log_rate_iso"])), ".2f", pre="×"),
         line("BOLD fluctuation power, 0.01–0.1 Hz, ratio", vn("bold_var_ratio"), ".2f", pre="×"),
         line("share of the local component (%)", lambda r: 100 * r["bold_var_local"] / r["bold_var"], ".0f"),
         line("share of the incoming component (%)", lambda r: 100 * r["bold_var_incoming"] / r["bold_var"], ".0f"),
         line("Mean FC with the other 81 parcels", lambda r: r["fc_mean"], ".2f"),
         line("change from no offset", vn("d_fc_mean"), "+.2f"),
         line("term through the incoming component", lambda r: r["fc_incoming_mean"], ".2f"),
         line("term through the local component", lambda r: r["fc_local_mean"], ".2f"),
         line("FC map against the no-offset map (r)", lambda r: (r["vs_native"]["fc_row_r_native"] if r["u_mv"] != 0 else base[0]), ".2f")]
    T[-1][2] = f"{base[0]:.2f}–{base[-1]:.2f} (window 1 against 2)"; T[1][2] = "0"; T[3][2] = "1"; T[4][2] = "1"; T[6][2] = "0"; T[10][2] = "1"; T[11][2] = "1"; T[15][2] = "0"
    head = ["Quantity at the target", "−0.50 mV", "No offset", "+1.00 mV", "Remark"]
    md = "\n".join(["Generated by `mechanism.py`. Ranges are over the four windows of a dose (two initial conditions, two 1000-s windows each); they are not confidence intervals.", "",
                    "| " + " | ".join(head) + " |", "|---|---:|---:|---:|---|"] + ["| " + " | ".join(r) + " |" for r in T]) + "\n"
    esc = lambda x: x.replace("%", "\\%").replace("×", "$\\times$").replace("⁻¹", "$^{-1}$").replace("−", "$-$").replace("–", "--")
    # LaTeX variant: four columns; the remarks become rows of their own
    X = [list(r[:4]) for r in T]; X[-1][2] = f"{base[0]:.2f}–{base[-1]:.2f}"
    alone = {1: ["the parcel alone (s⁻¹)"] + [f"{iso[u]['mean_rate']:.3f}" for u in US], 3: ["the parcel alone (s⁻¹)", "0 (silent)", f"{iso[0.0]['rms']:.3f}", f"{iso[1.0]['rms']:.3f}"],
             6: ["the parcel alone (Hz)", "silent", "0", f"{iso[1.0]['f_hz'] - iso[0.0]['f_hz']:+.2f}"], 7: ["spread of the neighbors' frequencies, SD (Hz)"] + [rg(u, lambda r: r["f_neighbors_sd"], ".2f") for u in US]}
    sub = {1, 3, 6, 12, 13, 15, 16, 17}; body = []
    for i, r in enumerate(X):
        body.append(("\\quad " if i in sub else "") + " & ".join(esc(c) for c in r) + " \\\\")
        if i in alone:
            body.append("\\quad " + " & ".join(esc(c) for c in alone[i]) + " \\\\")
    tex = "\n".join(["% generated by mechanism.py; do not edit", "\\begin{tabular}{@{}lrrr@{}}", "\\toprule", " & ".join(esc(h) for h in head[:4]) + " \\\\", "\\midrule"] + body + ["\\bottomrule", "\\end{tabular}"]) + "\n"
    return md, tex


def table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---:|" * len(head)] + ["| " + " | ".join(str(x) for x in r) + " |" for r in rows])


def tables(o):
    rows = o["rows"]; nat = [r for r in rows if r["u_mv"] == 0]; L = []
    def rng(vals, fmt, unit=""):
        lo, hi = min(vals), max(vals); a, b = format(lo, fmt), format(hi, fmt); return (a if a == b else f"{a} to {b}") + unit
    def col(u, f):
        return [f(r) for r in rows if r["u_mv"] == u]
    us = [-0.5, -0.25, -0.1, 0.0, 0.25, 0.5, 1.0]; lab = lambda u: "0 (native)" if u == 0 else f"{u:+.2f}"
    L += ["# Target parcel in the PING+ dose block 3b3cfe4: mechanism tables", "",
          "Generated by `mechanism.py` from the admitted archives; every range is over the four windows of a dose (two initial conditions, two repeated 1000-s windows). "
          "The windows are repeated measurements, the six doses of an initial condition share one native record, and no range is a confidence interval. "
          "Offsets are idealized voltage shifts inside the pyramidal sigmoid of parcel 25 (left rostral middle frontal); the network is noise-free PING+ at "
          "α = 1, β/β_H = −1.5, G = 324.", ""]
    iso = o["isolated"]
    L += ["## 1. The isolated parcel", "",
          f"Kaiti's isolated-parcel calculation (`local_screen.py`, function `stats`, unchanged) at the target's frozen native mean input {iso['input_per_s']:.3f} s⁻¹; "
          f"one millivolt equals {iso['input_shift_per_mv']:.3f} s⁻¹ of tonic input. The Hopf point lies at {iso['hopf_offset_mv']:+.3f} mV. "
          f"Her nine tabulated rows are reproduced within {iso['reproduces_kaiti_rows_within']:.1e}. Above the Hopf point the rate RMS equals its no-offset value times "
          f"the square root of (u − u_H)/(−u_H) within {100 * iso['sqrt_law_max_relative_deviation']:.0f}% over the whole grid, and the frequency rises by {iso['frequency_slope_hz_per_mv']:.2f} Hz per mV.", "",
          table(["Offset (mV)", "State", "Linear growth (s⁻¹)", "Frequency (Hz)", "Mean rate (s⁻¹)", "Rate RMS (s⁻¹)", "Rate range in the cycle (s⁻¹)"],
                [[f"{r['u_mv']:+.3f}", "cycle" if r["oscillates"] else "equilibrium", f"{r['growth_per_s']:+.3f}", f"{r['f_hz']:.3f}" if r["oscillates"] else "—", f"{r['mean_rate']:.4f}",
                  f"{r['rms']:.4f}" if r["oscillates"] else "0", f"{r['rate_min']:.3f} to {r['rate_max']:.3f}"] for r in iso["rows"]]), ""]
    L += ["## 2. The target in the network: rate, gamma amplitude, frequency", "",
          "Frequencies are the amplitude-weighted carrier estimate of the production diagnostics. The neighbor frequency is the SC-weighted mean over the other 81 parcels "
          "(37 have a structural connection to the target); the incoming frequency is that of the summed input C.", "",
          table(["Offset (mV)", "Mean rate (s⁻¹)", "Change (%)", "Rate RMS (s⁻¹)", "RMS / native", "25–60 Hz power / native", "Target f (Hz)", "f shift (Hz)", "Neighbors' f shift (Hz)",
                 "Target − neighbors (Hz)", "Target − incoming (Hz)"],
                [[lab(u), rng(col(u, lambda r: r["mean_rate"]), ".4f"), rng(col(u, lambda r: r["vs_native"]["mean_rate_pct"]), "+.1f"), rng(col(u, lambda r: r["rate_rms"]), ".3f"),
                  rng(col(u, lambda r: r["vs_native"]["rms_ratio"]), ".2f"), rng(col(u, lambda r: r["vs_native"]["gamma_power_ratio"]), ".2f"), rng(col(u, lambda r: r["f_target"]), ".2f"),
                  rng(col(u, lambda r: r["vs_native"]["f_target_shift"]), "+.3f"), rng(col(u, lambda r: r["vs_native"]["f_neighbors_shift"]), "+.3f"),
                  rng(col(u, lambda r: r["f_target"] - r["f_neighbors"]), "+.3f"), rng(col(u, lambda r: r["f_target"] - r["f_incoming"]), "+.3f")] for u in us]), "",
          f"SC-weighted standard deviation of the neighbors' frequencies in the native windows: {rng([r['f_neighbors_sd'] for r in nat], '.3f')} Hz.", "",
          "Share of the target's structural weight that lies on parcels whose carrier differs from the target's by a frequency inside the ISO band, 0.01 to 0.1 Hz "
          "(below 0.01 Hz in the second column). Pairwise beats at those difference frequencies would fall in the ISO band:", "",
          table(["Offset (mV)", "Weight with |Δf| in 0.01–0.1 Hz (%)", "Weight with |Δf| < 0.01 Hz (%)"],
                [[lab(u), rng(col(u, lambda r: 100 * r["sc_weight_within_iso"]), ".0f"), rng(col(u, lambda r: 100 * r["sc_weight_below_iso"]), ".0f")] for u in us]), ""]
    L += ["## 3. The gamma envelope of the target", "",
          "Envelope |a| in s⁻¹; its coefficient of variation is the depth of the amplitude modulation. A phase slip is a jump of the carrier phase by more than π/2 between "
          "two samples 50 ms apart. The overlap is |⟨a c*⟩|/√(⟨|a|²⟩⟨|c|²⟩), an uncentered normalized overlap of the complex envelopes of the target's rate and of its "
          "summed incoming input over the window; it is not a coherence of their ISO modulations.", "",
          table(["Offset (mV)", "Mean envelope", "Envelope SD", "SD / native", "Modulation depth (%)", "Phase slips per window", "Complex-envelope overlap with incoming", "Relative envelope phase (rad)",
                 "Incoming gamma power / native", "PLV with neighbors (SC-weighted)"],
                [[lab(u), rng(col(u, lambda r: r["env_mean"]), ".3f"), rng(col(u, lambda r: r["env_sd"]), ".3f"), rng(col(u, lambda r: r["vs_native"]["env_sd_ratio"]), ".2f"),
                  rng(col(u, lambda r: 100 * r["env_cv"]), ".0f"), rng(col(u, lambda r: r["slips"]), "d"), rng(col(u, lambda r: r["coherence_with_incoming"]), ".3f"),
                  rng(col(u, lambda r: (r["phase_with_incoming_rad"] + 2 * np.pi) % (2 * np.pi)), ".2f"), rng(col(u, lambda r: r["vs_native"]["incoming_carrier_power_ratio"]), ".2f"),
                  rng(col(u, lambda r: r["plv_neighbors"]), ".2f")] for u in us]), ""]
    a = o["native_rate_vs_envelope"]["all_parcels"]
    L += ["## 4. Slow firing rate and squared gamma envelope", "",
          "Native records, every parcel, window and initial condition (328 fits per band): one real coefficient fitted to the Fourier coefficients of the slow firing rate and of the squared envelope within the band, s = κ |a|²; R² is the in-sample fraction of band energy explained. Kaiti's held-out check (gain fitted in window 1, frozen for window 2) gives a median of 0.987 and 0.958 and 0.972 for the target.", "",
          table(["Band (Hz)", "κ median (s)", "κ range (s)", "R² median", "R² range"],
                [[b, f"{a[k]['gain_median']:.4f}", f"{a[k]['gain_min']:.4f} to {a[k]['gain_max']:.4f}", f"{a[k]['r2_median']:.3f}", f"{a[k]['r2_min']:.3f} to {a[k]['r2_max']:.3f}"]
                 for k, b in (("iso", "0.01–0.1"), ("b01_1", "0.1–1"), ("b1_3", "1–3"))]), "",
          "For the dose records the slow rate of the target is saved only as ISO-band power, so the table below uses the apparent gain κ² = (rate ISO power) / (ISO power of |a|²). "
          "The four factors multiply to the ISO-power ratio of the firing rate by construction: the table describes the records and tests no mechanism.", "",
          table(["Offset (mV)", "Rate ISO power / native", "= (mean squared envelope)²", "× relative fluctuation power of |a|²", "× ISO share of that power", "× κ²", "κ (s)", "Band coherence of beat product and slow rate"],
                [[lab(u), rng(col(u, lambda r: np.exp(r["vs_native"]["log_rate_iso"])), ".2f"), rng(col(u, lambda r: np.exp(r["vs_native"]["log_E_mean2"])), ".2f"),
                  rng(col(u, lambda r: np.exp(r["vs_native"]["log_E_relvar"])), ".2f"), rng(col(u, lambda r: np.exp(r["vs_native"]["log_E_iso_share"])), ".2f"),
                  rng(col(u, lambda r: np.exp(r["vs_native"]["log_kappa2"])), ".2f"), rng(col(u, lambda r: r["kappa"]), ".4f"), rng(col(u, lambda r: r["coh_beat_rate"]), ".2f")] for u in us]), "",
          "Geometric means over the four windows:", "",
          table(["Offset (mV)", "Rate ISO power / native", "(mean squared envelope)²", "Relative fluctuation power of |a|²", "ISO share", "κ²", "Fluctuation power of |a|² / native, all frequencies",
                 "Relative fluctuation power (absolute)", "ISO share (absolute)"],
                [[lab(u)] + [f"{np.exp(np.mean(col(u, lambda r, k=k: r['vs_native'][k]))):.2f}" for k in ("log_rate_iso", "log_E_mean2", "log_E_relvar", "log_E_iso_share", "log_kappa2")] +
                 [f"{np.exp(np.mean(col(u, lambda r: r['vs_native']['log_E_mean2'] + r['vs_native']['log_E_relvar']))):.2f}", rng(col(u, lambda r: r["E_relvar"]), ".3f"),
                  rng(col(u, lambda r: r["E_iso_share"]), ".3f")] for u in us]), "",
          "The fluctuation power of |a|² is its total Hann-tapered power about the window mean; the relative power divides it by the square of the mean of |a|², which is twice the demodulated carrier variance.", ""]
    L += ["## 5. BOLD fluctuation power of the target, 0.01–0.1 Hz, by component", "",
          "Band power under the matched native normalization: local component (response to 270 r_f + p), incoming component (response to C_f) and twice their covariance.", "",
          table(["Offset (mV)", "Total / native", "Local / native", "Incoming / native", "Local share (%)", "Incoming share (%)", "Overlap share (%)", "BOLD SD / native"],
                [[lab(u), rng(col(u, lambda r: r["vs_native"]["bold_var_ratio"]), ".2f"), rng(col(u, lambda r: r["vs_native"]["bold_var_local_ratio"]), ".2f"),
                  rng(col(u, lambda r: r["vs_native"]["bold_var_incoming_ratio"]), ".2f"), rng(col(u, lambda r: 100 * r["bold_var_local"] / r["bold_var"]), ".0f"),
                  rng(col(u, lambda r: 100 * r["bold_var_incoming"] / r["bold_var"]), ".0f"), rng(col(u, lambda r: 100 * r["bold_var_overlap"] / r["bold_var"]), ".0f"),
                  rng(col(u, lambda r: r["vs_native"]["bold_sd_ratio"]), ".2f")] for u in us]), ""]
    L += ["ISO power of the other parcels, median log ratio to native: the 37 structural neighbors of the target minus the 44 other parcels, per window in the order "
          "IC 1402 w1, w2, IC 1401 w1, w2 (from the declared report's per-region ratios):", "",
          table(["Offset (mV)", "Rate, neighbors − others", "BOLD, neighbors − others", "Rate, neighbors", "Rate, others"],
                [[f"{u:+.2f}"] + [", ".join(format(x, "+.3f") for x in col(u, g)) for g in (lambda r: r["vs_native"]["log_iso_rate_neighbors_median"] - r["vs_native"]["log_iso_rate_others_median"],
                                                                                           lambda r: r["vs_native"]["log_iso_bold_neighbors_median"] - r["vs_native"]["log_iso_bold_others_median"],
                                                                                           lambda r: r["vs_native"]["log_iso_rate_neighbors_median"], lambda r: r["vs_native"]["log_iso_rate_others_median"])]
                 for u in us if u != 0]), ""]
    L += ["## 6. BOLD FC of the target with the other 81 parcels", "",
          "FC is the signed ISO-band correlation. Its local-component term is [cov(L_t, B_j)]/(s_t s_j) and its incoming-component term [cov(C_t, B_j)]/(s_t s_j); they add to FC. "
          "The target-SD-only predictor keeps the native incoming-component covariance and peer SDs and changes only the target's SD: native incoming-component term × (native SD / dose SD − 1). "
          "Its residual is the norm of (observed change − predictor) over the 81 edges divided by the norm of the observed change.", "",
          table(["Offset (mV)", "Mean FC", "Neighbors (37)", "Non-neighbors (44)", "Local-component term", "Incoming-component term", "FC–SC r", "Incoming term–SC r"],
                [[lab(u), rng(col(u, lambda r: r["fc_mean"]), ".3f"), rng(col(u, lambda r: r["fc_mean_neighbors"]), ".3f"), rng(col(u, lambda r: r["fc_mean_non_neighbors"]), ".3f"),
                  rng(col(u, lambda r: r["fc_local_mean"]), ".3f"), rng(col(u, lambda r: r["fc_incoming_mean"]), ".3f"), rng(col(u, lambda r: r["fc_r_sc"]), ".2f"),
                  rng(col(u, lambda r: r["fc_incoming_r_sc"]), ".2f")] for u in us]), "",
          "Changes from the matched native, per window in the order IC 1402 w1, w2, IC 1401 w1, w2:", "",
          table(["Offset (mV)", "Mean FC change", "Incoming-component term", "Target-SD-only predictor", "Local-component term", "r of incoming-term change with predictor (81 edges)", "Predictor residual (norm fraction)", "FC map r with native"],
                [[f"{u:+.2f}"] + [", ".join(format(x, f) for x in col(u, g)) for g, f in ((lambda r: r["vs_native"]["d_fc_mean"], "+.3f"), (lambda r: r["vs_native"]["d_fc_incoming_mean"], "+.3f"),
                                                                                        (lambda r: r["vs_native"]["dilution_prediction_mean"], "+.3f"), (lambda r: r["vs_native"]["d_fc_local_mean"], "+.3f"),
                                                                                        (lambda r: r["vs_native"]["r_d_incoming_vs_prediction"], "+.2f"), (lambda r: r["vs_native"]["predictor_residual_norm_fraction"], ".2f"),
                                                                                        (lambda r: r["vs_native"]["fc_row_r_native"], ".2f"))]
                 for u in us if u != 0]), ""]
    b = o["native_baseline"]
    L += ["Reproducibility of the change pattern across the two initial conditions (correlation over the 81 edges of the window-mean change vectors), and native baselines:", "",
          table(["Offset (mV)", "FC change", "Incoming-component term", "Local-component term", "r of mean FC change with SC weights"],
                [[f"{r['u_mv']:+.2f}", f"{r['cross_ic_r_fc']:+.2f}", f"{r['cross_ic_r_incoming']:+.2f}", f"{r['cross_ic_r_local']:+.2f}", f"{r['r_mean_change_vs_sc']:+.2f}"] for r in o["reproducibility"]]), "",
          table(["Native similarity of the target's map", "FC", "Incoming-component term", "Local-component term"],
                [[f"IC {ic}, window 1 against window 2"] + [f"{b['windows'][ic][k]:.2f}" for k in ("fc", "fc_incoming", "fc_local")] for ic in ICS] +
                [[f"window {w}, IC 1402 against IC 1401"] + [f"{b['ics'][w][k]:.2f}" for k in ("fc", "fc_incoming", "fc_local")] for w in (1, 2)]), ""]
    c = o["checks"]["worst_abs_difference"]
    L += ["## 7. Checks", "",
          f"- Report file and all fourteen archives equal their recorded SHA-256; the two native envelope files equal the hashes in Kaiti's `native_carrier_reference.json`.",
          f"- Target FC values, mean FC changes, map correlations, FC–SC correlations, fixed-normalization BOLD ISO log ratios and RMS log ratios equal the declared report "
          f"within {max(c['fc_vs_report'], c['seed_r_vs_report'], c['bold_vs_report'], c['rms_vs_report']):.1e}.",
          f"- Native carrier frequencies of all 82 parcels equal Kaiti's reference within {c['f_native_vs_kaiti']:.1e} Hz; target and incoming frequencies recomputed from the saved envelopes "
          f"equal the archived values within {c['f_dose_vs_archive']:.1e} Hz.",
          f"- Rate ISO log ratios on the guarded windows differ from the report's scoring windows by at most {c['iso_vs_report']:.3f}.",
          f"- The local and incoming variance ratios of Kaiti's ±0.50 mV table are reproduced within {o['checks']['kaiti_covariance_table_max_abs_difference']:.3f} (her two-decimal rounding).",
          "- The four-factor product equals the rate ISO power ratio, and the two FC terms add to FC, by construction (asserted to 1e-10).", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
