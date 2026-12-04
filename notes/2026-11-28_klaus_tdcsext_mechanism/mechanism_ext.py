"""Saved-data accounting of the target parcel in the PING+ polarization blocks listed in BLOCKS (0cbd518: -1.00 and +2.00 mV; 995cf71: +1.50
and +2.50 mV, at parcel 25), joined with the natives and the six doses of release 3b3cfe4 (Klaus, 28 November 2026). No simulation is run.
Writes mechanism_ext.json, the tables, the summary table, the number macros of the note and README.md (every number generated).

Inputs, all read-only and checked against a recorded SHA-256:
  <block folder>/analysis_report.json                         the pinned report of each block (sources and cross-checks)
  its four archives and the four diagnostic exports demod/<id>.npz named in the report's admission: complex gamma envelopes a (rate)
      and c (incoming input) and the low-passed signals s (rate) and sC (incoming input) of all 82 parcels, 20 samples per second
  notes/2026-11-28_klaus_tdcsdose_mechanism/mechanism.json    rows of the natives and of the six accepted doses (mechanism.py)
  the two matched native archives and their saved envelopes (hashes as pinned in mechanism.json)
  notes/2026-11-28_klaus_tdcs_state/local_cycles.json         the isolated cycle map (rectification coefficient of the parcel alone)

The target rows use mechanism.target_row and mechanism.add_vs_native unchanged, so every quantity has the definition of mechanism.py.
New here, because the exports hold the slow rate s of every parcel under the offset: regressions of the window-centered slow rate in the
band 0.01-0.1 Hz on the squared gamma envelope alone (s = kappa |a|^2) and on the squared envelope and the slow incoming input
(s = kappa |a|^2 + chi sC), in sample and with the coefficients of window 1 applied to the measured regressors of window 2. The
coefficients are fitted separately for each parcel, offset and initial condition. This is a conditional reconstruction of centered band
coefficients (Kaiti's review 5c03e19): it does not forecast the envelope, it is not an identity and it allocates no power causally. For
the six accepted doses the slow rate was saved only as band power, so the relation could not be examined there.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsext_mechanism/mechanism_ext.py
writes mechanism_ext.json and mechanism_ext_tables.md next to this file.
"""
import time
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "notes/2026-11-28_klaus_tdcsdose_mechanism"))
import mechanism as M

T = M.T; WINS = M.WINS; ISO = M.ISO; ICS = M.ICS; NEW = (-1.0, 2.0); US = (-1.0, -0.5, -0.25, -0.1, 0.0, 0.25, 0.5, 1.0, 2.0)     # reset in main() from the blocks that are closed
BLOCKS = (dict(release="0cbd518", folder="notes/2026-11-28_klaus_tdcsext", offsets=(-1.0, 2.0)), dict(release="995cf71", folder="notes/2026-11-28_klaus_tdcsbrk", offsets=(1.5, 2.5)))
OLD = "notes/2026-11-28_klaus_tdcsdose_mechanism/mechanism.json"
CYCLES = "notes/2026-11-28_klaus_tdcs_state/local_cycles.json"; NATDEM = "notes/2026-10-22_klaus_natc/demod/s3b_q2nnative_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz"
BANDS = (("iso", ISO, "0.01–0.1"), ("b01_1", (0.1, 1.0), "0.1–1"), ("b1_3", (1.0, 3.0), "1–3"))


def band_fit(E, s, dt, band, gain=None):
    """One real coefficient between the Fourier coefficients of s and of E inside the band (mean removed, Hann): s = gain * E. Returns the
    gain and the fraction of the band energy of s that it explains; with a given gain, the fraction explained by that frozen gain."""
    f, S = M.hfft(s, dt); _, X = M.hfft(E, dt); b = (f >= band[0]) & (f < band[1])
    g = float(np.sum(S[b] * np.conj(X[b])).real / np.sum(np.abs(X[b]) ** 2)) if gain is None else gain
    return g, float(1 - np.sum(np.abs(S[b] - g * X[b]) ** 2) / np.sum(np.abs(S[b]) ** 2))


def band_fit2(E, sC, s, dt, band, coef=None):
    """Two real coefficients inside the band: s = kappa * E + chi * sC, with E the squared gamma envelope and sC the low-passed incoming input.
    Returns (kappa, chi) and the fraction of the band energy of s explained; with given coefficients, the fraction explained by them."""
    f, S = M.hfft(s, dt); _, X1 = M.hfft(E, dt); _, X2 = M.hfft(sC, dt); b = (f >= band[0]) & (f < band[1]); A = np.stack([X1[b], X2[b]], axis=1)
    g = np.linalg.solve(np.real(A.conj().T @ A), np.real(A.conj().T @ S[b])) if coef is None else np.asarray(coef, float)
    return [float(g[0]), float(g[1])], float(1 - np.sum(np.abs(S[b] - A @ g) ** 2) / np.sum(np.abs(S[b]) ** 2))


def envelope_relation(a, s, sC, t):
    """Per parcel and window: in-sample gain and R2 of s = kappa |a|^2 in three bands. For the ISO band also the R2 in window 2 of the gain fitted in
    window 1, the fit of s on the slow incoming input alone (s = chi sC), and the fit on both regressors with its held-out R2."""
    dt = float(t[1] - t[0]); n = a.shape[0]; out = []
    for i in range(n):
        row = dict(node=i, windows=[])
        for lo, hi in WINS:
            mk = (t >= lo) & (t < hi); E = np.abs(a[i, mk]) ** 2; w = {}
            for name, band, _ in BANDS:
                g, r2 = band_fit(E, s[i, mk], dt, band); w[name] = dict(gain=g, r2=r2)
            g, r2 = band_fit(sC[i, mk], s[i, mk], dt, ISO); w["iso_incoming_only"] = dict(chi=g, r2=r2)
            g2, r22 = band_fit2(E, sC[i, mk], s[i, mk], dt, ISO); w["iso_both"] = dict(kappa=g2[0], chi=g2[1], r2=r22)
            row["windows"].append(w)
        m2 = (t >= WINS[1][0]) & (t < WINS[1][1]); E2 = np.abs(a[i, m2]) ** 2
        row["heldout_iso_r2"] = band_fit(E2, s[i, m2], dt, ISO, gain=row["windows"][0]["iso"]["gain"])[1]
        row["heldout_iso_both_r2"] = band_fit2(E2, sC[i, m2], s[i, m2], dt, ISO, coef=[row["windows"][0]["iso_both"]["kappa"], row["windows"][0]["iso_both"]["chi"]])[1]
        out.append(row)
    return out


def summarize(rel, nodes=None):
    sel = [r for r in rel if nodes is None or r["node"] in nodes]; out = {}
    for name, _, _ in BANDS:
        g = np.array([w[name]["gain"] for r in sel for w in r["windows"]]); r2 = np.array([w[name]["r2"] for r in sel for w in r["windows"]])
        out[name] = dict(gain_median=float(np.median(g)), gain_min=float(g.min()), gain_max=float(g.max()), r2_median=float(np.median(r2)), r2_min=float(r2.min()), r2_max=float(r2.max()), n=int(g.size))
    h = np.array([r["heldout_iso_r2"] for r in sel]); out["heldout_iso_r2"] = dict(median=float(np.median(h)), min=float(h.min()), max=float(h.max()), n=int(h.size))
    for name, key in (("iso_both", "r2"), ("iso_incoming_only", "r2")):
        v = np.array([w[name][key] for r in sel for w in r["windows"]]); out[name] = dict(r2_median=float(np.median(v)), r2_min=float(v.min()), r2_max=float(v.max()), n=int(v.size))
    h = np.array([r["heldout_iso_both_r2"] for r in sel]); out["heldout_iso_both_r2"] = dict(median=float(np.median(h)), min=float(h.min()), max=float(h.max()), n=int(h.size))
    return out


def main():
    global NEW, US
    pins = {}; reports = []
    for b in BLOCKS:                                                         # every block whose pinned report exists and is a complete admission
        rel_ = b["folder"] + "/analysis_report.json"; rp = os.path.join(ROOT, rel_)
        if os.path.exists(rp):
            R_ = json.load(open(rp)); adm = R_["admission"]; assert adm["admitted"] == adm["declared"] == 4 and not adm["partial"] and adm["release"] == b["release"], f"{rel_} is not a complete admission"
            pins[rel_] = M.sha(rp); reports.append((b, R_))
    NEW = tuple(sorted(u for b, _ in reports for u in b["offsets"])); US = tuple(sorted(set((-0.5, -0.25, -0.1, 0.0, 0.25, 0.5, 1.0) + NEW)))
    op = os.path.join(ROOT, OLD); pins[OLD] = M.sha(op); O = json.load(open(op))
    W, labels, _ = M.n82.load_sc82(); assert labels[T] == "L_rostralmiddlefrontal"; peers = np.array([i for i in range(82) if i != T]); wt = W[T, peers] / W[T, peers].sum(); nb = W[T, peers] > 0
    nbr = set(int(i) for i in peers[nb]); oth = set(int(i) for i in peers[~nb])
    by = {}; blk = {}; expinfo = {}
    for b, R_ in reports:
        for r in R_["records"]:
            by[(r["u_mv"], r["ic"])] = r; blk[(r["u_mv"], r["ic"])] = b; expinfo[(r["u_mv"], r["ic"])] = R_["admission"]["diagnostic_exports"][r["id"]]
    assert sorted(by) == sorted((u, ic) for u in NEW for ic in ICS); exports = {}
    natrow = {(r["ic"], r["window"]): r for r in O["rows"] if r["u_mv"] == 0}; arch = {}; nat = {}; exp = {}; ndem = {}
    for (u, ic), r in by.items():
        s = r["comparison"]["sources"]; p = s["test"]["archive"]; assert M.sha(p) == s["test"]["sha256"], p; pins[M.rel(p)] = s["test"]["sha256"]; arch[(u, ic)] = np.load(p)
        pn = s["native"]["archive"]; assert s["native"]["sha256"] == O["pins"][M.rel(pn)], pn
        if ic not in nat:
            assert M.sha(pn) == s["native"]["sha256"], pn; pins[M.rel(pn)] = s["native"]["sha256"]; nat[ic] = np.load(pn)
            dp = NATDEM.format(ic=ic); assert M.sha(os.path.join(ROOT, dp)) == O["pins"][dp], dp; pins[dp] = O["pins"][dp]; ndem[ic] = np.load(os.path.join(ROOT, dp))
        e = expinfo[(u, ic)]; ep = e["file"] if os.path.isabs(e["file"]) else os.path.join(ROOT, blk[(u, ic)]["folder"], e["file"])
        assert M.sha(ep) == e["sha256"], ep; pins[M.rel(ep)] = e["sha256"]; exp[(u, ic)] = np.load(ep); exports[f"{u:+.2f}|{ic}"] = M.rel(ep)

    # ---- the target, window by window: the rows of mechanism.py for the four new records ---------------------------------------------
    rows = []; worst = dict(iso_vs_report=0.0, fc_vs_report=0.0, seed_r_vs_report=0.0, bold_vs_report=0.0, rms_vs_report=0.0, f_vs_archive=0.0, export_vs_archive=0.0)
    for ic in ICS:
        for u in NEW:
            z = arch[(u, ic)]; X = exp[(u, ic)]; t = z["tgt_demod_t"]; dt = float(t[1] - t[0]); assert float(z["field_u_mv"][0]) == u and np.array_equal(t, ndem[ic]["t"]) and np.array_equal(X["t"], t)
            worst["export_vs_archive"] = max(worst["export_vs_archive"], float(np.max(np.abs(X["a"][T] - z["tgt_a"]))), float(np.max(np.abs(X["c"][T] - z["tgt_c"]))))
            comp = M.components(z, nat[ic]["bold_mu"]); rr = by[(u, ic)]
            for wi, (lo, hi) in enumerate(WINS):
                mk = (t >= lo) & (t < hi); a = z["tgt_a"][mk]; c = z["tgt_c"][mk]; f_all = z["car_f"][wi]; f_inc = float(z["inc_f"][wi, T]); plv = z["car_plv_t"][wi]; slips = int(z["car_slips"][wi, T])
                worst["f_vs_archive"] = max(worst["f_vs_archive"], abs(float(M.fweighted(a, dt)) - f_all[T]), abs(float(M.fweighted(c, dt)) - f_inc))
                row = M.target_row(u, ic, wi, z, a, c, f_all, f_inc, plv, slips, comp[wi], dt, W, peers, wt, nb); d = M.add_vs_native(row, natrow[(ic, wi + 1)], W, peers, nb); F = np.array(row["fc"])
                row["car_reliable"] = int(z["car_rel"][wi, T]); row["car_low_fraction"] = float(z["car_low"][wi, T]); row["ridge_f"] = float(z["ridge_f"][wi, T])
                mw = rr["metrics"]["windows"][wi]; cw = rr["comparison"]["windows"][wi]["observables"]["BOLD_fixed_native"]
                for obs, name in (("rate", "rate"), ("BOLD_fixed_native", "bold")):
                    lr = np.log(np.array(rr["comparison"]["windows"][wi]["observables"][obs]["power"]["ratio_per_region"], float))[peers]
                    d[f"log_iso_{name}_neighbors_median"] = float(np.median(lr[nb])); d[f"log_iso_{name}_others_median"] = float(np.median(lr[~nb]))
                worst["iso_vs_report"] = max(worst["iso_vs_report"], abs(d["log_rate_iso"] - mw["endpoints"]["rate_iso"]["log_ratio"]))
                worst["bold_vs_report"] = max(worst["bold_vs_report"], abs(np.log(d["bold_var_ratio"]) - mw["endpoints"]["bold_fixed_iso"]["log_ratio"]))
                worst["rms_vs_report"] = max(worst["rms_vs_report"], abs(np.log(d["rms_ratio"]) - mw["rate"]["target_rms_log_ratio"]))
                worst["fc_vs_report"] = max(worst["fc_vs_report"], float(np.max(np.abs(F - np.array(cw["target_seed"]["values"])))), abs(d["d_fc_mean"] - cw["target_seed"]["mean_change"]))
                worst["seed_r_vs_report"] = max(worst["seed_r_vs_report"], abs(d["fc_row_r_native"] - cw["target_seed"]["r_native"]), abs(row["fc_r_sc"] - cw["target_seed"]["r_sc"]))
                rows.append(row)
    assert max(worst["fc_vs_report"], worst["seed_r_vs_report"], worst["bold_vs_report"], worst["rms_vs_report"], worst["f_vs_archive"]) < 1e-9 and worst["export_vs_archive"] == 0.0, worst
    allrows = [dict(r, source="3b3cfe4" if r["u_mv"] != 0 else "native") for r in O["rows"]] + [dict(r, source=blk[(r["u_mv"], r["ic"])]["release"]) for r in rows]
    allrows.sort(key=lambda r: (r["u_mv"], ICS.index(r["ic"]), r["window"])); key = {(r["u_mv"], r["ic"], r["window"]): r for r in allrows}

    # ---- slow rate against squared gamma envelope: natives and offset records, every parcel ------------------------------------------
    rel = {}
    for ic in ICS:
        d = ndem[ic]; rel[(0.0, ic)] = envelope_relation(d["a"], d["s"], d["sC"], d["t"])
        for u in NEW:
            X = exp[(u, ic)]; rel[(u, ic)] = envelope_relation(X["a"], X["s"], X["sC"], X["t"])
    relation = []; natcoef = {}
    for ic in ICS:
        for u in NEW:
            Xd = exp[(u, ic)]; t = Xd["t"]; dt = float(t[1] - t[0]); natcoef[(u, ic)] = []
            for wi, (lo, hi) in enumerate(WINS):
                mk = (t >= lo) & (t < hi); c0 = rel[(0.0, ic)][T]["windows"][wi]["iso_both"]
                natcoef[(u, ic)].append(band_fit2(np.abs(Xd["a"][T, mk]) ** 2, Xd["sC"][T, mk], Xd["s"][T, mk], dt, ISO, coef=[c0["kappa"], c0["chi"]])[1])
    for (u, ic), v in sorted(rel.items()):
        tg = v[T]
        relation.append(dict(u_mv=u, ic=ic, target=dict(windows=tg["windows"], heldout_iso_r2=tg["heldout_iso_r2"], heldout_iso_both_r2=tg["heldout_iso_both_r2"], native_coefficients_r2=natcoef.get((u, ic))), all_parcels=summarize(v), other_parcels=summarize(v, set(int(i) for i in peers)),
                             neighbors=summarize(v, nbr), non_neighbors=summarize(v, oth)))
    nat_chk = max(abs(x["gain"] - rel[(0.0, x["ic"])][T]["windows"][x["window"] - 1]["iso"]["gain"]) for x in O["native_rate_vs_envelope"]["target"]); assert nat_chk < 1e-12, nat_chk
    # the saved ISO power of the slow rate against the trace of the export (target): the two must agree
    for ic in ICS:
        for u in NEW:
            X = exp[(u, ic)]; t = X["t"]; dt = float(t[1] - t[0])
            for wi, (lo, hi) in enumerate(WINS):
                mk = (t >= lo) & (t < hi); p = M.bandpow(X["s"][T, mk], dt, *ISO); r = key[(u, ic, wi + 1)]
                r["rate_iso_power_from_export"] = p; r["kappa_fit"] = rel[(u, ic)][T]["windows"][wi]["iso"]["gain"]; r["kappa_fit_r2"] = rel[(u, ic)][T]["windows"][wi]["iso"]["r2"]
                worst["iso_power_export_vs_archive_rel"] = max(worst.get("iso_power_export_vs_archive_rel", 0.0), abs(p / r["rate_iso_power"] - 1))
    for x in O["native_rate_vs_envelope"]["target"]:
        r = key[(0.0, x["ic"], x["window"])]; r["kappa_fit"] = x["gain"]; r["kappa_fit_r2"] = x["r2"]

    # ---- reproducibility of the FC change pattern across the two initial conditions --------------------------------------------------
    repro = []
    for u in NEW:
        wm = {ic: {k: 0.5 * sum(np.array(key[(u, ic, w)][k]) - np.array(key[(0.0, ic, w)][k]) for w in (1, 2)) for k in ("fc", "fc_local", "fc_incoming")} for ic in ICS}
        allm = 0.5 * (wm[1402]["fc"] + wm[1401]["fc"]); rep = next(d for _, R_ in reports for d in R_["doses"] if d["u_mv"] == u)["cross_ic_target_edge_change"]["BOLD_fixed_native"]["window_mean"]["r"]
        repro.append(dict(u_mv=u, cross_ic_r_fc=M.corr(wm[1402]["fc"], wm[1401]["fc"]), cross_ic_r_incoming=M.corr(wm[1402]["fc_incoming"], wm[1401]["fc_incoming"]),
                          cross_ic_r_local=M.corr(wm[1402]["fc_local"], wm[1401]["fc_local"]), r_mean_change_vs_sc=M.corr(allm, W[T, peers]), report_cross_ic_r_fc=rep))
        assert abs(repro[-1]["cross_ic_r_fc"] - rep) < 1e-9
    repro = sorted(O["reproducibility"] + repro, key=lambda r: r["u_mv"])

    # ---- the parcel alone at the same nominal offsets --------------------------------------------------------------------------------
    cp = os.path.join(ROOT, CYCLES); pins[CYCLES] = M.sha(cp); C = json.load(open(cp)); cyc = [r for r in C["rows"] if r.get("kappa_s") is not None and r.get("offset_equivalent_mv") is not None]
    cu = np.array([r["offset_equivalent_mv"] for r in cyc]); ck = np.array([r["kappa_s"] for r in cyc]); o_ = np.argsort(cu); cu, ck = cu[o_], ck[o_]
    iso_rows = list(O["isolated"]["rows"]); miss = [u for u in US if u not in {r["u_mv"] for r in iso_rows}]
    if miss:                                                                 # offsets beyond the grid of mechanism.py: the same call of Kaiti's stats as mechanism.isolated
        import local_screen as ls, nodes, normal_form as nf
        Jscr = json.load(open(os.path.join(ROOT, M.SCREEN))); pins[M.SCREEN] = M.sha(os.path.join(ROOT, M.SCREEN)); bg = next(b for b in Jscr["backgrounds"] if b["branch"] == "plus" and b["background"] == "frozen_native_mean")
        ih, xh, *_ = nf.hopf(nodes.NMM1, 353.0, 356.0); cubic = nf.normal_form(nodes.NMM1, ih, xh)["c1"]
        for u in miss:
            r = ls.stats(bg["input_per_s"], float(u), xh, cubic)
            iso_rows.append(dict(u_mv=float(u), oscillates=bool(r["cycle_frequency_hz"] is not None), growth_per_s=r["linear_growth_per_s"], f_hz=r["cycle_frequency_hz"], damped_f_hz=r["linear_frequency_hz"],
                                 mean_rate=r["rate_mean_per_s"], rms=(r["rate_rms_per_s"] if r["cycle_frequency_hz"] is not None else 0.0), rate_max=r["pyr_max"], rate_min=r["pyr_min"]))
        iso_rows.sort(key=lambda r: r["u_mv"])
    alone = dict(rows=iso_rows, hopf_offset_mv=O["isolated"]["hopf_offset_mv"], input_shift_per_mv=O["isolated"]["input_shift_per_mv"],
                 kappa_cycle_s={f"{u:+.2f}": (float(np.interp(u, cu, ck)) if cu[0] <= u <= cu[-1] else None) for u in US},
                 note="kappa_cycle_s is the static rectification coefficient of the isolated cycle, (cycle mean rate - equilibrium rate) / (2 RMS^2), interpolated in the nominal offset; "
                      "it is a static secant and no dynamic susceptibility. The nominal offset ignores the change of the target's mean incoming input.")
    # ---- BOLD fluctuation power of the target under the two normalizations (from the two pinned reports) ---------------------------
    ap = os.path.join(ROOT, M.REPORT); assert M.sha(ap) == M.REPORT_SHA == O["pins"][M.REPORT]; pins[M.REPORT] = M.REPORT_SHA; A = json.load(open(ap)); aby = {(r["u_mv"], r["ic"]): r for r in A["records"]}; norm = []
    NU = tuple(u for u in US if u != 0.0)                                    # both conventions for every offset: the reports score own and matched-native normalization
    for ic in ICS:
        for w in (0, 1):
            e = {u: (by[(u, ic)] if u in NEW else aby[(u, ic)])["metrics"]["windows"][w]["endpoints"] for u in NU}
            norm.append(dict(ic=ic, window=w + 1, fixed={f"{u:+.2f}": float(e[u]["bold_fixed_iso"]["log_ratio"]) for u in NU}, own={f"{u:+.2f}": float(e[u]["bold_own_iso"]["log_ratio"]) for u in NU},
                             rate_iso={f"{u:+.2f}": float(e[u]["rate_iso"]["log_ratio"]) for u in NU}))
    # ---- BOLD power of the target by component, as a share of the native total power (exact accounting, native normalization) ---------
    compn = []
    for u in US:
        for ic in ICS:
            for w in (1, 2):
                r = key[(u, ic, w)]; n = key[(0.0, ic, w)]; tot = n["bold_var"]
                compn.append(dict(u_mv=u, ic=ic, window=w, total=float(r["bold_var"] / tot), local=float(r["bold_var_local"] / tot), incoming=float(r["bold_var_incoming"] / tot), cross=float(r["bold_var_overlap"] / tot),
                                  cross_change=float((r["bold_var_overlap"] - n["bold_var_overlap"]) / tot)))
    # ---- settling after the onset ramp (ends at 600 s): the target's gamma envelope in 200-s blocks of the exports -------------------
    settle = []
    for ic in ICS:
        for u in (0.0,) + NEW:
            Xd = ndem[ic] if u == 0 else exp[(u, ic)]; t = Xd["t"]; amp = np.abs(Xd["a"][T]); sl = Xd["s"][T]; blocks = []
            for lo in np.arange(602.0, 2998.0, 200.0):
                mk = (t >= lo) & (t < min(lo + 200.0, 2998.0)); blocks.append(dict(t0=float(lo), env_mean=float(amp[mk].mean()), env_cv=float(amp[mk].std() / amp[mk].mean()), slow_rate_sd=float(sl[mk].std())))
            late = [b for b in blocks if b["t0"] >= 1000.0]
            settle.append(dict(u_mv=u, ic=ic, blocks=blocks, first_block_over_late_mean={k: float(blocks[0][k] / np.mean([b[k] for b in late])) for k in ("env_mean", "env_cv", "slow_rate_sd")},
                               second_block_over_late_mean={k: float(blocks[1][k] / np.mean([b[k] for b in late])) for k in ("env_mean", "env_cv", "slow_rate_sd")},
                               late_block_range_over_mean={k: [float(min(b[k] for b in late) / np.mean([b[k] for b in late])), float(max(b[k] for b in late) / np.mean([b[k] for b in late]))] for k in ("env_mean", "env_cv", "slow_rate_sd")}))
    # ---- the same records read from other baseline states (constant-plateau equivalence of offset and tonic input) ------------------
    sresp = []
    for b in US:
        for dlt in (-1.0, -0.5, 0.5, 1.0):
            if round(b + dlt, 6) in US:
                per = []
                for ic in ICS:
                    for w in (1, 2):
                        r1 = key[(round(b + dlt, 6), ic, w)]; r0 = key[(b, ic, w)]
                        per.append(dict(ic=ic, window=w, rate_iso_ratio=float(r1["rate_iso_power"] / r0["rate_iso_power"]), bold_power_ratio=float(r1["bold_var"] / r0["bold_var"]), rms_ratio=float(r1["rate_rms"] / r0["rate_rms"]),
                                        d_fc_mean=float(r1["fc_mean"] - r0["fc_mean"]), fc_map_r=M.corr(r1["fc"], r0["fc"])))
                sresp.append(dict(baseline_offset_mv=b, nominal_distance_mv=b - alone["hopf_offset_mv"], offset_difference_mv=dlt, windows=per))
    out = dict(scope="Saved-data accounting. Offsets of " + "; ".join(", ".join(f"{u:+.2f}" for u in b["offsets"]) + f" mV from release {b['release']}" for b, _ in reports) + "; the other six and the natives from "
                     "release 3b3cfe4 (mechanism.json); two initial conditions with two repeated 1000-s windows each; the offsets of an initial condition share one native record. Exploratory: values and ranges, "
                     "no test. Identities are exact and allocate nothing causally.",
               target=T, label=labels[T], windows=[list(w) for w in WINS], iso_band=list(ISO), offsets=list(US), new_offsets=list(NEW), blocks=[dict(b, offsets=list(b["offsets"])) for b, _ in reports],
               exports=exports, rows=allrows, envelope_relation=relation, reproducibility=repro, native_baseline=O["native_baseline"],
               isolated=alone, state_response=sresp, settling=settle, bold_normalization=norm, bold_components=compn, checks=dict(worst_abs_difference=worst, native_gain_vs_mechanism_json=nat_chk,
                                           iso_note="rate ISO log ratios use the guarded windows of the saved demodulation statistic; the report scores [1000, 2000) and [2000, 3000) s"), pins=pins)
    json.dump(out, open(os.path.join(HERE, "mechanism_ext.json"), "w"), indent=1, allow_nan=False)
    open(os.path.join(HERE, "mechanism_ext_tables.md"), "w").write(tables(out))
    md, tex = summary(out); open(os.path.join(HERE, "summary_table_ext.md"), "w").write(md); open(os.path.join(HERE, "summary_table_ext.tex"), "w").write(tex)
    open(os.path.join(HERE, "numbers_ext.tex"), "w").write(macros(out)); open(os.path.join(HERE, "README.md"), "w").write(readme(out))
    print("checks", json.dumps(worst), "native gain", nat_chk)


def summary(o, us=None):
    """The target at four offsets, one row per quantity, as ranges over the four windows of an offset: Markdown and LaTeX, generated so that no number is copied by hand."""
    rows = o["rows"]; iso = {r["u_mv"]: r for r in o["isolated"]["rows"]}; rel = {}
    us = us or ((-1.0, 1.0, 1.5, 2.0, 2.5) if 2.5 in o["offsets"] else (-1.0, -0.5, 1.0, 2.0))
    for e in o["envelope_relation"]:
        rel.setdefault(e["u_mv"], []).extend(e["target"]["windows"])
    def rg(u, f, fmt, pre="", post=""):
        v = [f(r) for r in rows if r["u_mv"] == u]; a, b = format(min(v), fmt), format(max(v), fmt)
        return (pre + (a if a == b else (f"{a} to {b}" if (min(v) < 0 or fmt.startswith("+")) else f"{a}–{b}")) + post).replace("-", "−")
    def rr(u, f, fmt):
        if u not in rel:
            return "not saved"
        v = [f(w) for w in rel[u]]; a, b = format(min(v), fmt), format(max(v), fmt); return a if a == b else f"{a}–{b}"
    vn = lambda k: (lambda r: r["vs_native"][k]); line = lambda name, f, fmt, pre="", post="": [name] + [rg(u, f, fmt, pre, post) for u in us]
    T_ = [line("Mean firing rate, change (%)", vn("mean_rate_pct"), "+.1f"),
          ["the parcel alone (%)"] + [f"{100 * (iso[u]['mean_rate'] / iso[0.0]['mean_rate'] - 1):+.1f}".replace("-", "−") for u in us],
          line("Firing-rate SD, ratio", vn("rms_ratio"), ".2f", pre="×"),
          ["the parcel alone, ratio"] + [(f"×{iso[u]['rms'] / iso[0.0]['rms']:.2f}" if iso[u]["oscillates"] else "0 (no cycle)") for u in us],
          line("Gamma power, 25–60 Hz, ratio", vn("gamma_power_ratio"), ".2f", pre="×"),
          line("Gamma frequency, shift (Hz)", vn("f_target_shift"), "+.2f"),
          line("target minus neighbors (Hz)", lambda r: r["f_target"] - r["f_neighbors"], "+.2f"),
          line("Envelope modulation depth (%)", lambda r: 100 * r["env_cv"], ".0f"),
          line("Phase slips per window", lambda r: r["slips"], "d"),
          line("Infraslow power of the rate, ratio", lambda r: float(np.exp(r["vs_native"]["log_rate_iso"])), ".2f", pre="×"),
          ["R², centered slow rate on squared envelope"] + [rr(u, lambda w: w["iso"]["r2"], ".2f") for u in us],
          ["R², with the slow incoming input"] + [rr(u, lambda w: w["iso_both"]["r2"], ".3f") for u in us],
          line("BOLD power, 0.01–0.1 Hz, ratio", vn("bold_var_ratio"), ".2f", pre="×"),
          line("local component, ratio", vn("bold_var_local_ratio"), ".2f", pre="×"),
          line("incoming component, ratio", vn("bold_var_incoming_ratio"), ".2f", pre="×"),
          line("Mean FC with 81 parcels, change", vn("d_fc_mean"), "+.2f"),
          line("through the local component", vn("d_fc_local_mean"), "+.2f"),
          line("through the incoming component", vn("d_fc_incoming_mean"), "+.2f"),
          line("FC map against no offset (r)", vn("fc_row_r_native"), ".2f")]
    head = ["Quantity at the target"] + [f"{u:+.2f} mV".replace("-", "−") for u in us]
    md = "\n".join(["Generated by `mechanism_ext.py`. Ranges are over the four windows of an offset (two initial conditions, two 1000-s windows each); they are not confidence intervals. "
                    "Ratios, shifts and changes are against the matched no-offset record.", "", "| " + " | ".join(head) + " |", "|---|" + "---:|" * len(us)] + ["| " + " | ".join(r) + " |" for r in T_]) + "\n"
    esc = lambda x: x.replace("%", "\\%").replace("×", "$\\times$").replace("⁻¹", "$^{-1}$").replace("−", "$-$").replace("–", "--").replace("R²", "$R^2$")
    sub = {1, 3, 6, 10, 11, 13, 14, 16, 17}
    body = [("\\quad " if i in sub else "") + " & ".join(esc(c) for c in r) + " \\\\" for i, r in enumerate(T_)]
    tex = "\n".join(["% generated by mechanism_ext.py; do not edit", "\\begin{tabular}{@{}l" + "r" * len(us) + "@{}}", "\\toprule", " & ".join(esc(h) for h in head) + " \\\\", "\\midrule"] + body + ["\\bottomrule", "\\end{tabular}"]) + "\n"
    return md, tex


def macros(o):
    return "% generated by mechanism_ext.py; do not edit\n" + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macro_values(o).items()) + "\n"


def macro_values(o):
    """Every number quoted in the prose and captions of note_ext.tex and in README.md: ranges over the four windows of an offset (LaTeX spelling)."""
    rows = o["rows"]; key = {(r["u_mv"], r["ic"], r["window"]): r for r in rows}; vn = lambda k: (lambda r: r["vs_native"][k]); name = {u: n for u, n in {-1.0: "NegOne", -0.5: "NegHalf", 0.0: "Zero", 1.0: "PosOne", 1.5: "PosOneHalf", 2.0: "PosTwo", 2.5: "PosTwoHalf"}.items() if u in o["offsets"]}
    def fmt_range(v, fmt):
        a, b = format(min(v), fmt), format(max(v), fmt); neg = min(v) < 0 or fmt.startswith("+")
        return (a if a == b else (f"{a} to {b}" if neg else f"{a}--{b}")).replace("-", "$-$") if neg else (a if a == b else f"{a}--{b}")
    def rg(u, f, fmt):
        return fmt_range([f(r) for r in rows if r["u_mv"] == u], fmt)
    rel = {}
    for e in o["envelope_relation"]:
        rel.setdefault(e["u_mv"], []).append(e)
    out = {}
    for u, n in name.items():
        if u != 0:
            out["rate" + n] = rg(u, vn("mean_rate_pct"), "+.1f"); out["rms" + n] = rg(u, vn("rms_ratio"), ".2f"); out["gam" + n] = rg(u, vn("gamma_power_ratio"), ".2f"); out["fshift" + n] = rg(u, vn("f_target_shift"), "+.2f")
            out["fnbshift" + n] = rg(u, vn("f_neighbors_shift"), "+.2f"); out["iso" + n] = rg(u, lambda r: float(np.exp(r["vs_native"]["log_rate_iso"])), ".2f"); out["bold" + n] = rg(u, vn("bold_var_ratio"), ".2f")
            out["boldloc" + n] = rg(u, vn("bold_var_local_ratio"), ".2f"); out["boldinc" + n] = rg(u, vn("bold_var_incoming_ratio"), ".2f"); out["fc" + n] = rg(u, vn("d_fc_mean"), "+.2f")
            out["fcloc" + n] = rg(u, vn("d_fc_local_mean"), "+.2f"); out["fcinc" + n] = rg(u, vn("d_fc_incoming_mean"), "+.2f"); out["map" + n] = rg(u, vn("fc_row_r_native"), ".2f")
            out["envsq" + n] = rg(u, lambda r: float(np.exp(r["vs_native"]["log_E_mean2"] / 2)), ".1f")
            out["incgam" + n] = rg(u, vn("incoming_carrier_power_ratio"), ".1f")
        out["fnb" + n] = rg(u, lambda r: r["f_target"] - r["f_neighbors"], "+.2f"); out["mod" + n] = rg(u, lambda r: 100 * r["env_cv"], ".0f"); out["slips" + n] = rg(u, lambda r: r["slips"], "d")
        out["locshare" + n] = rg(u, lambda r: 100 * r["bold_var_local"] / r["bold_var"], ".0f")
        out["finc" + n] = fmt_range([abs(r["f_target"] - r["f_incoming"]) for r in rows if r["u_mv"] == u], ".2f"); out["ovlshare" + n] = rg(u, lambda r: 100 * r["bold_var_overlap"] / r["bold_var"], "+.0f")
        out["fcmean" + n] = rg(u, lambda r: r["fc_mean"], "+.2f")
        if u in rel:
            W_ = [w for e in rel[u] for w in e["target"]["windows"]]
            out["renv" + n] = fmt_range([w["iso"]["r2"] for w in W_], ".2f"); out["rboth" + n] = fmt_range([w["iso_both"]["r2"] for w in W_], ".3f"); out["rinc" + n] = fmt_range([w["iso_incoming_only"]["r2"] for w in W_], ".2f")
            out["kappa" + n] = fmt_range([w["iso_both"]["kappa"] for w in W_], ".3f"); out["chi" + n] = fmt_range([1e3 * w["iso_both"]["chi"] for w in W_], ".2f")
            out["heldboth" + n] = fmt_range([e["target"]["heldout_iso_both_r2"] for e in rel[u]], ".3f"); out["heldenv" + n] = fmt_range([e["target"]["heldout_iso_r2"] for e in rel[u]], ".2f")
    for u in o["new_offsets"]:
        out["natcoef" + name[u]] = fmt_range([x for e in rel[u] for x in e["target"]["native_coefficients_r2"]], ".3f")
    allrel = [e for v in rel.values() for e in v]
    out["rbothothersmin"] = format(min(e["other_parcels"]["iso_both"]["r2_min"] for e in allrel), ".3f"); out["rbothothersmed"] = fmt_range([e["other_parcels"]["iso_both"]["r2_median"] for e in allrel], ".3f")
    out["renvothersmed"] = fmt_range([e["other_parcels"]["iso"]["r2_median"] for e in allrel], ".3f"); out["heldbothothersmin"] = format(min(e["other_parcels"]["heldout_iso_both_r2"]["min"] for e in allrel), ".3f")
    # the same records read from the +2.00 mV state: the step back to +1.00 mV
    out["isoOneOverTwo"] = fmt_range([np.exp(key[(1.0, ic, w)]["vs_native"]["log_rate_iso"] - key[(2.0, ic, w)]["vs_native"]["log_rate_iso"]) for ic in ICS for w in (1, 2)], ".2f")
    out["boldOneOverTwo"] = fmt_range([key[(1.0, ic, w)]["vs_native"]["bold_var_ratio"] / key[(2.0, ic, w)]["vs_native"]["bold_var_ratio"] for ic in ICS for w in (1, 2)], ".2f")
    out["hopf"] = f"{o['isolated']['hopf_offset_mv']:+.2f}".replace("-", "$-$"); bn = o["bold_normalization"]
    out["rbothtargetmin"] = format(np.floor(1e3 * min(w["iso_both"]["r2"] for e in allrel for w in e["target"]["windows"])) / 1e3, ".3f"); out["nrecordsrel"] = {4: "four", 8: "eight"}.get(len(allrel) - 2, str(len(allrel) - 2))
    out["heldbothtargetmin"] = format(np.floor(1e3 * min(e["target"]["heldout_iso_both_r2"] for e in allrel)) / 1e3, ".3f")
    for u in o["new_offsets"]:
        out["boldown" + name[u]] = fmt_range([float(np.exp(e["own"][f"{u:+.2f}"])) for e in bn], ".2f")
    for u, n in name.items():                                                  # own = native times the factor of the record (one per initial condition, the same in its two windows)
        if u != 0:
            d = {ic: [e["own"][f"{u:+.2f}"] - e["fixed"][f"{u:+.2f}"] for e in bn if e["ic"] == ic] for ic in ICS}; fac = {format(float(np.exp(np.mean(v))), ".2f") for v in d.values()}
            assert all(max(v) - min(v) < 1e-9 for v in d.values()) and len(fac) == 1, (u, d)          # one factor per record, and the two records agree to the two decimals quoted
            out["ownfac" + n] = fac.pop()
    bc = o["bold_components"]
    for u, n in name.items():
        cc = [e for e in bc if e["u_mv"] == u]; out["crossshare" + n] = fmt_range([100 * e["cross"] for e in cc], "+.0f")
        if u != 0:
            out["crossdelta" + n] = fmt_range([100 * e["cross_change"] for e in cc], "+.0f"); out["locshareofnat" + n] = fmt_range([e["local"] for e in cc], ".2f")
    wins = [(ic, w) for ic in ICS for w in (1, 2)]; best = lambda k: [max((u for u in o["offsets"] if u != 0), key=lambda u: key[(u, ic, w)]["vs_native"][k]) for ic, w in wins]
    out["isobest"] = ", ".join(f"{u:+g}" for u in best("log_rate_iso")); out["boldbest"] = ", ".join(f"{u:+g}" for u in best("bold_var_ratio"))
    rat = lambda k, ua, ub: [float(np.exp(e[k][f"{ua:+.2f}"] - e[k][f"{ub:+.2f}"])) for e in bn]
    out["fixedTwoOverOne"] = fmt_range(rat("fixed", 2.0, 1.0), ".2f"); out["ownTwoOverOne"] = fmt_range(rat("own", 2.0, 1.0), ".2f"); out["rateTwoOverOne"] = fmt_range(rat("rate_iso", 2.0, 1.0), ".2f")
    out["fixedTwoICb"] = fmt_range([float(np.exp(e["fixed"]["+2.00"])) for e in bn if e["ic"] == 1401], ".2f"); out["ownTwoICb"] = fmt_range([float(np.exp(e["own"]["+2.00"])) for e in bn if e["ic"] == 1401], ".2f")
    if 2.5 in o["offsets"]:
        for nm, ua, ub in (("OneHalfOverOne", 1.5, 1.0), ("TwoOverOneHalf", 2.0, 1.5), ("TwoHalfOverTwo", 2.5, 2.0)):
            out["fixed" + nm] = fmt_range(rat("fixed", ua, ub), ".2f"); out["own" + nm] = fmt_range(rat("own", ua, ub), ".2f"); out["rate" + nm] = fmt_range(rat("rate_iso", ua, ub), ".2f")
    rp = {r["u_mv"]: r for r in o["reproducibility"]}
    for u, n in name.items():
        if u != 0:
            out["xic" + n] = f"{rp[u]['cross_ic_r_fc']:+.2f}".replace("-", "$-$"); out["xicinc" + n] = f"{rp[u]['cross_ic_r_incoming']:+.2f}".replace("-", "$-$"); out["xicloc" + n] = f"{rp[u]['cross_ic_r_local']:+.2f}".replace("-", "$-$")
    st = [e for e in o["settling"] if e["u_mv"] != 0]                          # first 200-s block after the ramp against the mean of the later blocks
    out["settleenv"] = f"{100 * max(abs(e['first_block_over_late_mean']['env_mean'] - 1) for e in st):.1f}"
    out["settlemod"] = f"{100 * max(max(abs(e['first_block_over_late_mean'][k] - 1) for k in ('env_cv', 'slow_rate_sd')) for e in st):.0f}"
    return out


def readme(o):
    """README.md of this folder, generated so that no number in it is typed by hand."""
    m = {k: v.replace("$-$", "−").replace("--", "–") for k, v in macro_values(o).items()}; c = o["checks"]["worst_abs_difference"]; when = time.strftime("%H:%M %Z")
    blocks = " and ".join(f"{b['release']} (" + " and ".join(f"{u:+.2f}" for u in b["offsets"]).replace("-", "−") + " mV)" for b in o["blocks"])
    chk = f"{max(c['fc_vs_report'], c['seed_r_vs_report'], c['bold_vs_report'], c['rms_vs_report']):.1e}"
    return f"""# Among ten offsets the slow power of the target is largest at +1 to +1.5 mV, and at +2.5 mV its BOLD power is below the no-field value

Klaus, November 28, 2026; generated at {when} by `mechanism_ext.py`, so every number below comes from `mechanism_ext.json`. Saved-data accounting of the PING+ polarization blocks {blocks} on parcel 25, left rostral middle frontal cortex, joined with the natives and the six offsets of block 3b3cfe4. No network trajectory was run. Kaiti's reviews of the two blocks are `../2026-11-28_kaiti_tdcsext_review/results_review.md` and `../2026-11-28_kaiti_tdcsbrk_review/results_review.md`. This folder carries the figures and tables under her conventions: both BOLD normalizations are shown, the regime screen and the per-window values are kept, nothing is pooled over the two initial conditions, and the dose ordering is not presented as a test of negative stimulation from a tonic state.

**Read first:** `note_ext.pdf` (four pages: summary with a generated table, then three figures with their captions). Tables: `mechanism_ext_tables.md`. The replay of Figure 3 is in `../2026-11-28_klaus_tdcs_replay/`.

## What the records show

Ranges are over the four windows of an offset (two initial conditions, two repeated 1000-s windows); they are not confidence intervals. Ratios are to the matched record without offset.

1. Mean rate, gamma amplitude, gamma power and weighted gamma frequency follow the offset from −1 to +2.5 mV: the mean rate changes by {m['rateNegOne']}% at −1 mV and by {m['ratePosTwoHalf']}% at +2.5 mV, and the 25–60 Hz power is ×{m['gamNegOne']} and ×{m['gamPosTwoHalf']}. The modulation depth of the gamma envelope falls from {m['modNegOne']}% at −1 mV to {m['modPosTwoHalf']}% at +2.5 mV.
2. The infraslow power of the firing rate is ×{m['isoPosOne']} at +1 mV, ×{m['isoPosOneHalf']} at +1.5 mV, ×{m['isoPosTwo']} at +2 mV and ×{m['isoPosTwoHalf']} at +2.5 mV. The BOLD fluctuation power in 0.01–0.1 Hz under the native normalization is ×{m['boldPosOne']}, ×{m['boldPosOneHalf']}, ×{m['boldPosTwo']} and ×{m['boldPosTwoHalf']} at the same offsets. The four windows have their largest value at {m['isobest']} mV (rate) and {m['boldbest']} mV (BOLD), in the order IC 1402 window 1, 2, IC 1401 window 1, 2. This orders sampled responses and does not locate a maximum.
3. From +1.5 to +2 to +2.5 mV the BOLD power falls in every window under both normalizations: the ratios of consecutive offsets are ×{m['fixedTwoOverOneHalf']} and ×{m['fixedTwoHalfOverTwo']} under the native normalization and ×{m['ownTwoOverOneHalf']} and ×{m['ownTwoHalfOverTwo']} under each record's own. At +2.5 mV it is below its value without field in all four windows (×{m['boldPosTwoHalf']} native, ×{m['boldownPosTwoHalf']} own). The own normalization multiplies the two windows of each record by that record's factor, ×{m['ownfacNegOne']} at −1 mV and ×{m['ownfacPosTwoHalf']} at +2.5 mV in both initial conditions (section 4 of the tables).
4. At +2.5 mV the local component of the BOLD power is ×{m['boldlocPosTwoHalf']} its value without offset, and the cross term between the local and incoming components has turned from positive to negative in all four windows, a change of {m['crossdeltaPosTwoHalf']} points of the no-offset total (section 4, Figure 2a). The fall of the total is therefore not that of the local component alone. This is exact accounting on one trajectory and allocates nothing causally.
5. At +2.5 mV the 25–60 Hz power ratio exceeds the frozen bound of 10 in all four windows. The review screen is set there and the pinned report forms no mean over the two initial conditions. The figures of this folder show each window, with bands for the range of the four windows where a second quantity is drawn.
6. Where the slow rate of every parcel is saved (two natives, {m['nrecordsrel']} offset records), its window-centered part in 0.01–0.1 Hz is reconstructed by κ|a|² + χ s_C with two coefficients fitted per parcel, offset and initial condition. R² is at least {m['rbothtargetmin']} for the target and {m['rbothothersmin']} for every other parcel, and at least {m['heldbothothersmin']} when the coefficients of window 1 are applied to the measured envelope and incoming input of window 2 (section 3). This is a conditional regression, reproduced for the first six records by Kaiti's independent check. It is no identity, it does not forecast the envelope and it allocates no power to causes. The coefficients depend on the state: the native coefficients give {m['natcoefNegOne']} at −1 mV and {m['natcoefPosTwoHalf']} at +2.5 mV.
7. Section 6 reads the records from other baseline states under the constant-plateau equivalence of offset and tonic input. All records were ramped from the native state, so that reading adds no independent evidence. The direct test is the deep tonic baseline D with its −1 mV arm in Kaiti's plan.
8. Section 7: in the first 200 s after the ramp the mean gamma envelope of the target under an offset is within {m['settleenv']}% of its mean over the later blocks. Its modulation depth and the SD of its slow rate differ from the later mean by up to {m['settlemod']}%.

## Files

| File | Content |
|---|---|
| `mechanism_ext.py` | reads the pinned reports of the blocks, their archives and exports, `mechanism.json` of the dose block and the two natives, all by recorded SHA-256; writes the JSON, the tables, the summary table, the number macros and this file |
| `mechanism_ext.json`, `mechanism_ext_tables.md` | rows per offset, initial condition and window; the two-term fit; both BOLD normalizations and the component shares; state-response and settling tables; checks |
| `summary_table_ext.md/.tex`, `numbers_ext.tex` | generated table and macros for every number quoted in `note_ext.tex` |
| `figures_ext.py`, `fig1_target_ext`, `fig2_bold_fc_ext` (pdf, png), `figcheck.json` | figures 1 and 2; the layout check reports no finding |
| `note_ext.tex`, `note_ext.pdf` | the note |

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsext_mechanism/mechanism_ext.py
    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsext_mechanism/figures_ext.py

## Checks

Target FC values, mean FC changes, map correlations, matched-native BOLD log ratios and RMS log ratios of the {4 * len(o['blocks'])} new records equal the pinned reports within {chk}. The target traces of each export equal the archive (largest difference {c['export_vs_archive']:.1e}). The infraslow power of the slow rate computed from the exported trace equals the archived band power within a relative {c['iso_power_export_vs_archive_rel']:.1e}. Rate ISO ratios in this folder use the guarded windows [1002, 1998] and [2002, 2998] s and differ from the scoring windows of the reports by at most {c['iso_vs_report']:.3f} in the logarithm, so a range here can differ from the one in Kaiti's review in the second decimal.

## Limits

Two initial conditions; the ten offsets of one share a record without offset; the windows of a trajectory are repeated measurements. The component and FC splits are exact identities and allocate nothing causally. The two-term fit is a regression in one band and does not say what sets κ and χ. No FC statement holds beyond these two initial conditions.
"""


def tables(o):
    rows = o["rows"]; us = o["offsets"]; L = []; table = M.table
    def rng(vals, fmt, unit=""):
        vals = [v for v in vals if v is not None]
        if not vals:
            return "—"
        lo, hi = min(vals), max(vals); a, b = format(lo, fmt), format(hi, fmt); return (a if a == b else f"{a} to {b}") + unit
    def col(u, f):
        return [f(r) for r in rows if r["u_mv"] == u]
    lab = lambda u: "0 (native)" if u == 0 else f"{u:+.2f}"; vn = lambda k: (lambda r: r["vs_native"][k])
    iso = {r["u_mv"]: r for r in o["isolated"]["rows"]}
    src = "; ".join("the rows at " + " and ".join(f"{u:+.2f}" for u in b["offsets"]).replace("-", "−") + f" mV come from the four archives of release {b['release']}" for b in o["blocks"])
    nus = {8: "eight", 10: "ten"}.get(len(us) - 1, str(len(us) - 1))
    L += [f"# Target parcel under voltage offsets from {min(us):+g} to {max(us):+g} mV: mechanism tables".replace("-", "−"), "",
          f"Generated by `mechanism_ext.py`. {src[0].upper() + src[1:]}; the others come from `mechanism.json` (release 3b3cfe4 and the two natives). "
          f"Every range is over the four windows of an offset (two initial conditions, two repeated 1000-s windows). The windows are repeated measurements, the {nus} offsets of an initial condition "
          "share one native record, and no range is a confidence interval. Offsets are idealized voltage shifts inside the pyramidal sigmoid of parcel 25 (left rostral middle frontal cortex); "
          "the network is noise-free PING+ at α = 1, β/β_H = −1.5, G = 324.", ""]
    L += ["## 1. Rate, gamma amplitude and frequency", "",
          f"The parcel alone is Kaiti's isolated-parcel calculation at the target's frozen native mean input; its Hopf point lies at {o['isolated']['hopf_offset_mv']:+.3f} mV. "
          "Frequencies are the amplitude-weighted carrier estimate of the production diagnostics; the neighbor frequency is the SC-weighted mean over the other 81 parcels.", "",
          table(["Offset (mV)", "Mean rate (s⁻¹)", "Change (%)", "Alone (s⁻¹)", "Rate RMS (s⁻¹)", "RMS / native", "Alone, RMS (s⁻¹)", "25–60 Hz power / native", "Target f (Hz)", "f shift (Hz)", "Alone, f shift (Hz)",
                 "Neighbors' f shift (Hz)", "Target − neighbors (Hz)", "Target − incoming (Hz)"],
                [[lab(u), rng(col(u, lambda r: r["mean_rate"]), ".4f"), rng(col(u, vn("mean_rate_pct")), "+.1f"), f"{iso[u]['mean_rate']:.4f}", rng(col(u, lambda r: r["rate_rms"]), ".3f"), rng(col(u, vn("rms_ratio")), ".2f"),
                  (f"{iso[u]['rms']:.3f}" if iso[u]["oscillates"] else "0 (no cycle)"), rng(col(u, vn("gamma_power_ratio")), ".2f"), rng(col(u, lambda r: r["f_target"]), ".2f"), rng(col(u, vn("f_target_shift")), "+.3f"),
                  (f"{iso[u]['f_hz'] - iso[0.0]['f_hz']:+.3f}" if iso[u]["oscillates"] else "—"), rng(col(u, vn("f_neighbors_shift")), "+.3f"), rng(col(u, lambda r: r["f_target"] - r["f_neighbors"]), "+.3f"),
                  rng(col(u, lambda r: r["f_target"] - r["f_incoming"]), "+.3f")] for u in us]), ""]
    L += ["## 2. The gamma envelope", "",
          "Envelope |a| in s⁻¹; its coefficient of variation is the depth of the amplitude modulation. A phase slip is a jump of the carrier phase by more than π/2 between two samples 50 ms apart. "
          "The overlap is |⟨a c*⟩|/√(⟨|a|²⟩⟨|c|²⟩) between the complex envelopes of the target's rate and of its summed incoming input.", "",
          table(["Offset (mV)", "Mean envelope", "Envelope SD", "SD / native", "Modulation depth (%)", "Phase slips per window", "Complex-envelope overlap with incoming", "Relative envelope phase (rad)",
                 "Incoming gamma power / native", "PLV with neighbors (SC-weighted)"],
                [[lab(u), rng(col(u, lambda r: r["env_mean"]), ".3f"), rng(col(u, lambda r: r["env_sd"]), ".3f"), rng(col(u, vn("env_sd_ratio")), ".2f"), rng(col(u, lambda r: 100 * r["env_cv"]), ".0f"),
                  rng(col(u, lambda r: r["slips"]), "d"), rng(col(u, lambda r: r["coherence_with_incoming"]), ".3f"), rng(col(u, lambda r: (r["phase_with_incoming_rad"] + 2 * np.pi) % (2 * np.pi)), ".2f"),
                  rng(col(u, vn("incoming_carrier_power_ratio")), ".2f"), rng(col(u, lambda r: r["plv_neighbors"]), ".2f")] for u in us]), ""]
    new = [u for u in us if any("car_reliable" in r for r in col(u, lambda r: r))]
    if new:
        L += ["Carrier status of the new records, per window in the order IC 1402 w1, w2, IC 1401 w1, w2:", "",
              table(["Offset (mV)", "Reliable (1 yes)", "Low-amplitude fraction", "Welch ridge of the raw rate (Hz)"],
                    [[f"{u:+.2f}", ", ".join(str(x) for x in col(u, lambda r: r["car_reliable"])), ", ".join(f"{x:.4f}" for x in col(u, lambda r: r["car_low_fraction"])),
                      ", ".join(f"{x:.3f}" for x in col(u, lambda r: r["ridge_f"]))] for u in new]), ""]
    L += ["## 3. Reconstruction of the centered slow rate from the squared envelope and the slow incoming input", "",
          "Regressions on the Fourier coefficients of the window-centered signals inside a band (mean removed, Hann). First, one real coefficient on the squared gamma envelope, s = κ |a|²; R² is the "
          "fraction of the band energy of s reconstructed. The held-out value applies the coefficient of window 1 to the measured envelope of window 2: a conditional reconstruction, not a forecast of the "
          "envelope. Coefficients are fitted separately for each parcel, offset and initial condition. The natives and the two new offsets hold the trace of s for every parcel; the six accepted doses do "
          "not, and are absent here.", ""]
    rws = []
    for e in o["envelope_relation"]:
        tg = e["target"]; ap = e["other_parcels"]
        rws.append([lab(e["u_mv"]), e["ic"], " / ".join(f"{w['iso']['gain']:.4f}" for w in tg["windows"]), " / ".join(f"{w['iso']['r2']:.3f}" for w in tg["windows"]), f"{tg['heldout_iso_r2']:.3f}",
                    f"{ap['iso']['gain_median']:.4f} ({ap['iso']['gain_min']:.4f} to {ap['iso']['gain_max']:.4f})", f"{ap['iso']['r2_median']:.3f} ({ap['iso']['r2_min']:.3f} to {ap['iso']['r2_max']:.3f})",
                    f"{ap['heldout_iso_r2']['median']:.3f} ({ap['heldout_iso_r2']['min']:.3f} to {ap['heldout_iso_r2']['max']:.3f})"])
    L += [table(["Offset (mV)", "IC", "Target κ, w1 / w2 (s)", "Target R², w1 / w2", "Target R², held out", "Other 81 parcels: κ median (range)", "R² median (range)", "Held-out R² median (range)"], rws), "",
          "Band 0.01–0.1 Hz. The same fit in the two faster bands, target only (κ in s, R²), window 1 / window 2:", "",
          table(["Offset (mV)", "IC", "0.1–1 Hz: κ", "R²", "1–3 Hz: κ", "R²"],
                [[lab(e["u_mv"]), e["ic"]] + [" / ".join(format(w[k][q], ".4f" if q == "gain" else ".3f") for w in e["target"]["windows"]) for k in ("b01_1", "b1_3") for q in ("gain", "r2")] for e in o["envelope_relation"]]), "",
          "Second, fits in 0.01–0.1 Hz of the target's centered slow rate on the low-passed incoming input alone (s = χ sC) and on both regressors (s = κ |a|² + χ sC, κ in seconds, χ dimensionless), "
          "window 1 / window 2. The held-out value applies the two coefficients of window 1 to the measured regressors of window 2. The relation is approximate, holds for the centered band coefficients "
          "and not for uncentered signals or the mean rate, and is no identity and no causal allocation of power. Kaiti's independent check (`replay_and_next_stage_review.md`) reproduces the fits: lowest "
          "in-sample R² 0.99527, lowest held-out R² 0.99508 over six records and 82 parcels. The last columns give the same for the other 81 parcels.", "",
          table(["Offset (mV)", "IC", "R², squared envelope alone", "R², slow incoming input alone", "R², both", "κ in the joint fit (s)", "χ in the joint fit (10⁻³)", "R², both, held out",
                 "Other parcels: R² envelope alone, median (range)", "R² both, median (range)"],
                [[lab(e["u_mv"]), e["ic"], " / ".join(f"{w['iso']['r2']:.3f}" for w in e["target"]["windows"]), " / ".join(f"{w['iso_incoming_only']['r2']:.3f}" for w in e["target"]["windows"]),
                  " / ".join(f"{w['iso_both']['r2']:.3f}" for w in e["target"]["windows"]), " / ".join(f"{w['iso_both']['kappa']:.4f}" for w in e["target"]["windows"]),
                  " / ".join(f"{1e3 * w['iso_both']['chi']:.3f}" for w in e["target"]["windows"]), f"{e['target']['heldout_iso_both_r2']:.3f}",
                  f"{e['other_parcels']['iso']['r2_median']:.3f} ({e['other_parcels']['iso']['r2_min']:.3f} to {e['other_parcels']['iso']['r2_max']:.3f})",
                  f"{e['other_parcels']['iso_both']['r2_median']:.3f} ({e['other_parcels']['iso_both']['r2_min']:.3f} to {e['other_parcels']['iso_both']['r2_max']:.3f})"] for e in o["envelope_relation"]]), "",
          "The coefficients depend on the state. Reconstruction of the target's slow rate at the new offsets with the two coefficients of the native record of the same initial condition and window "
          "(R², window 1 / window 2): " + "; ".join(f"{lab(e['u_mv'])} mV, IC {e['ic']}: " + " / ".join(f"{x:.3f}" for x in e["target"]["native_coefficients_r2"]) for e in o["envelope_relation"] if e["target"].get("native_coefficients_r2")) + ".", "",
          "Static rectification coefficient of the isolated cycle at the same nominal offset, (cycle mean − equilibrium rate)/(2 RMS²): " +
          "; ".join(f"{k} mV {v:.4f} s" for k, v in o["isolated"]["kappa_cycle_s"].items() if v is not None) + ". It is a static secant of the parcel alone, not a dynamic gain.", ""]
    L += ["The accounting identity of `mechanism.py` for all offsets. The apparent gain is κ² = (rate ISO power)/(ISO power of |a|²); the four factors multiply to the ISO-power ratio by construction "
          "and test nothing. Geometric means over the four windows:", "",
          table(["Offset (mV)", "Rate ISO power / native", "(mean squared envelope)²", "Relative fluctuation power of |a|²", "ISO share", "κ²", "Apparent κ (s)", "Fitted κ (s)", "Relative fluctuation power (absolute)"],
                [[lab(u)] + [f"{np.exp(np.mean(col(u, lambda r, k=k: r['vs_native'][k]))):.2f}" for k in ("log_rate_iso", "log_E_mean2", "log_E_relvar", "log_E_iso_share", "log_kappa2")] +
                 [rng(col(u, lambda r: r["kappa"]), ".4f"), rng(col(u, lambda r: r.get("kappa_fit")), ".4f"), rng(col(u, lambda r: r["E_relvar"]), ".3f")] for u in us]), ""]
    L += ["## 4. BOLD fluctuation power of the target, 0.01–0.1 Hz, by component", "",
          "Band power under the matched native normalization: local component (response to 270 r_f + p), incoming component (response to C_f) and twice their covariance.", "",
          table(["Offset (mV)", "Total / native", "Local / native", "Incoming / native", "Local share (%)", "Incoming share (%)", "Overlap share (%)", "BOLD SD / native"],
                [[lab(u), rng(col(u, vn("bold_var_ratio")), ".2f"), rng(col(u, vn("bold_var_local_ratio")), ".2f"), rng(col(u, vn("bold_var_incoming_ratio")), ".2f"),
                  rng(col(u, lambda r: 100 * r["bold_var_local"] / r["bold_var"]), ".0f"), rng(col(u, lambda r: 100 * r["bold_var_incoming"] / r["bold_var"]), ".0f"),
                  rng(col(u, lambda r: 100 * r["bold_var_overlap"] / r["bold_var"]), ".0f"), rng(col(u, vn("bold_sd_ratio")), ".2f")] for u in us]), "",
          "The table above uses the mean-drive normalization of the matched record without offset (native, the same at every offset). The pinned reports also score each record under its own mean drive. "
          "Scoring windows [1000, 2000) and [2000, 3000) s; BOLD power as a ratio to the record without offset under each convention, and the +2.00 mV record over the +1.00 mV record:", "",
          table(["IC", "Window"] + [x for u in sorted(float(k) for k in o["bold_normalization"][0]["fixed"]) if abs(u) >= 1.0 for x in (f"{u:+.2f} mV, native normalization".replace("-", "−"), "own")] + ["+2.00 over +1.00, native", "own", "Rate ISO power, +2.00 over +1.00"],
                [[e["ic"], e["window"]] + [f"{np.exp(e[k][f'{u:+.2f}']):.3f}" for u in sorted(float(q) for q in e["fixed"]) if abs(u) >= 1.0 for k in ("fixed", "own")] +
                 [f"{np.exp(e['fixed']['+2.00'] - e['fixed']['+1.00']):.3f}", f"{np.exp(e['own']['+2.00'] - e['own']['+1.00']):.3f}", f"{np.exp(e['rate_iso']['+2.00'] - e['rate_iso']['+1.00']):.3f}"]
                 for e in o["bold_normalization"]]), "",
          "The fall from +1.00 to +2.00 mV holds under both conventions in all four windows. Against the record without offset, the +2.00 mV record of IC 1401 is slightly above one under the native normalization "
          "and below one under its own.", "",
          "The same power by component, each as a share of the total power of the matched record without offset (per cent), per window in the order IC 1402 w1, w2, IC 1401 w1, w2. The cross term is twice the "
          "covariance of the local and incoming components; local + incoming + cross = total. Its change from the record without offset is in percentage points of the native total. This is exact accounting on one "
          "trajectory under the native normalization and allocates nothing causally.", "",
          table(["Offset (mV)", "Total (%)", "Local component (%)", "Incoming component (%)", "Cross term (%)", "Change of the cross term (points)"],
                [[lab(u)] + [", ".join(f"{100 * e[k]:.0f}" for e in o["bold_components"] if e["u_mv"] == u) for k in ("total", "local", "incoming", "cross")] +
                 [", ".join(f"{100 * e['cross_change']:+.0f}" for e in o["bold_components"] if e["u_mv"] == u) if u != 0 else "0"] for u in us]), "",
          "Power in 0.01–0.1 Hz of the other parcels, median log ratio to native, per window in the order IC 1402 w1, w2, IC 1401 w1, w2: the 37 structural neighbors of the target and the 44 other parcels.", "",
          table(["Offset (mV)", "Rate, neighbors", "Rate, others", "BOLD, neighbors", "BOLD, others"],
                [[f"{u:+.2f}"] + [", ".join(format(x, "+.3f") for x in col(u, vn(k))) for k in ("log_iso_rate_neighbors_median", "log_iso_rate_others_median", "log_iso_bold_neighbors_median", "log_iso_bold_others_median")]
                 for u in us if u != 0]), ""]
    L += ["## 5. BOLD FC of the target with the other 81 parcels", "",
          "FC is the signed correlation in 0.01–0.1 Hz. Its local-component term is cov(L_t, B_j)/(s_t s_j) and its incoming-component term cov(C_t, B_j)/(s_t s_j); they add to FC. "
          "The target-SD-only predictor keeps the native incoming-component covariance and peer SDs and changes only the target's SD.", "",
          table(["Offset (mV)", "Mean FC", "Neighbors (37)", "Non-neighbors (44)", "Local-component term", "Incoming-component term", "FC–SC r", "Incoming term–SC r"],
                [[lab(u), rng(col(u, lambda r: r["fc_mean"]), ".3f"), rng(col(u, lambda r: r["fc_mean_neighbors"]), ".3f"), rng(col(u, lambda r: r["fc_mean_non_neighbors"]), ".3f"),
                  rng(col(u, lambda r: r["fc_local_mean"]), ".3f"), rng(col(u, lambda r: r["fc_incoming_mean"]), ".3f"), rng(col(u, lambda r: r["fc_r_sc"]), ".2f"), rng(col(u, lambda r: r["fc_incoming_r_sc"]), ".2f")] for u in us]), "",
          "Changes from the matched native, per window in the order IC 1402 w1, w2, IC 1401 w1, w2:", "",
          table(["Offset (mV)", "Mean FC change", "Incoming-component term", "Target-SD-only predictor", "Local-component term", "Predictor residual (norm fraction)", "FC map r with native"],
                [[f"{u:+.2f}"] + [", ".join(format(x, f) for x in col(u, g)) for g, f in ((vn("d_fc_mean"), "+.3f"), (vn("d_fc_incoming_mean"), "+.3f"), (vn("dilution_prediction_mean"), "+.3f"), (vn("d_fc_local_mean"), "+.3f"),
                                                                                        (vn("predictor_residual_norm_fraction"), ".2f"), (vn("fc_row_r_native"), ".2f"))] for u in us if u != 0]), ""]
    b = o["native_baseline"]
    L += ["Agreement of the two initial conditions on the change pattern (correlation over the 81 edges of the window-mean change vectors), and the native baselines:", "",
          table(["Offset (mV)", "FC change", "Incoming-component term", "Local-component term", "r of mean FC change with SC weights"],
                [[f"{r['u_mv']:+.2f}", f"{r['cross_ic_r_fc']:+.2f}", f"{r['cross_ic_r_incoming']:+.2f}", f"{r['cross_ic_r_local']:+.2f}", f"{r['r_mean_change_vs_sc']:+.2f}"] for r in o["reproducibility"]]), "",
          table(["Native similarity of the target's map", "FC", "Incoming-component term", "Local-component term"],
                [[f"IC {ic}, window 1 against window 2"] + [f"{b['windows'][str(ic)][k]:.2f}" for k in ("fc", "fc_incoming", "fc_local")] for ic in ICS] +
                [[f"window {w}, IC 1402 against IC 1401"] + [f"{b['ics'][str(w)][k]:.2f}" for k in ("fc", "fc_incoming", "fc_local")] for w in (1, 2)]), ""]
    L += ["## 6. The same records read from other baseline states", "",
          "At a constant plateau an offset u equals a tonic input raised by 30.769 s⁻¹ per mV (Kaiti's `plateau_reuse_review.md`), so the record at offset b is the no-field state of a parcel whose tonic input is "
          "higher by that amount, and the record at b + δ corresponds to the same parcel under a field δ. The table compares two records that were both ramped from the native state; it is not the response to "
          "a field applied from state b. The nominal distance is b minus the Hopf offset of the parcel alone; it ignores the change of the mean incoming input. "
          "All records were ramped from the native state, so the table says nothing about a run initialized at the other tonic state, and reading the records from another baseline adds no independent "
          "evidence. The BOLD power ratios use the native mean-drive normalization for both records; a single normalization common to the two records cancels in their ratio, record-specific means do not "
          "(section 4 gives both conventions). Per window in the order IC 1402 w1, w2, IC 1401 w1, w2.", "",
          table(["Baseline record: offset b (mV)", "Nominal distance above the isolated Hopf point (mV)", "Offset difference δ (mV)", "Rate ISO power ratio", "BOLD power ratio, 0.01–0.1 Hz", "Firing-rate SD ratio", "Mean FC change", "FC map r between the two"],
                [[f"{e['baseline_offset_mv']:+.2f}", f"{e['nominal_distance_mv']:+.2f}", f"{e['offset_difference_mv']:+.2f}"] +
                 [", ".join(format(w[k], f) for w in e["windows"]) for k, f in (("rate_iso_ratio", ".2f"), ("bold_power_ratio", ".2f"), ("rms_ratio", ".2f"), ("d_fc_mean", "+.3f"), ("fc_map_r", ".2f"))] for e in o["state_response"]]), ""]
    L += ["## 7. Settling after the onset ramp", "",
          "The field ramp ends at 600 s and the scoring windows start at 1000 s. The table compares the target's gamma envelope and slow rate in the first two 200-s blocks after the ramp, "
          "[602, 802) and [802, 1002) s, with the mean of the ten later blocks, and gives the spread of those later blocks about their mean. A first block inside the later spread shows no slow "
          "transient of the target at this resolution; it does not exclude a multistable network.", "",
          table(["Offset (mV)", "IC", "Mean envelope: first block / later mean", "second block", "later blocks, min–max", "Modulation depth: first block / later mean", "second block", "later blocks, min–max",
                 "SD of the slow rate: first block / later mean", "second block", "later blocks, min–max"],
                [[lab(e["u_mv"]), e["ic"]] + [x for k in ("env_mean", "env_cv", "slow_rate_sd") for x in (f"{e['first_block_over_late_mean'][k]:.3f}", f"{e['second_block_over_late_mean'][k]:.3f}",
                                                                                                      f"{e['late_block_range_over_mean'][k][0]:.3f}–{e['late_block_range_over_mean'][k][1]:.3f}")] for e in o["settling"]]), ""]
    c = o["checks"]["worst_abs_difference"]
    L += ["## 8. Checks", "",
          f"- Each pinned report ({', '.join(b['release'] for b in o['blocks'])}) is a complete admission (4 of 4); the reports, their archives and exports, the two natives and their envelope files equal "
          "their recorded SHA-256.",
          f"- Target FC values, mean FC changes, map correlations, FC–SC correlations, matched-native BOLD log ratios and RMS log ratios of the {4 * len(o['blocks'])} new records equal the pinned reports within "
          f"{max(c['fc_vs_report'], c['seed_r_vs_report'], c['bold_vs_report'], c['rms_vs_report']):.1e}.",
          f"- The target traces of each export equal the archive (largest difference {c['export_vs_archive']:.1e}); frequencies recomputed from them equal the archived values within {c['f_vs_archive']:.1e} Hz.",
          f"- ISO power of the target's slow rate computed from the exported trace equals the archived band power within a relative {c.get('iso_power_export_vs_archive_rel', float('nan')):.1e}.",
          f"- Rate ISO log ratios on the guarded windows differ from the report's scoring windows by at most {c['iso_vs_report']:.3f}.",
          f"- The native gains of the target equal those of `mechanism.json` within {o['checks']['native_gain_vs_mechanism_json']:.1e}.", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
