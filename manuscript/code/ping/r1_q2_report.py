"""T13 report: paired receiver statistics of the three arms from the saved archives and exports (notes/2026-10-21_klaus_q2).
Primary comparison: slow attenuation (atten) against the phase control (sham), paired by IC and window; the control is also
compared against native. Receiver statistics first (rate band power and rate FC), then drive, delivered-input BOLD, the
counterfactual (unfiltered) observation and the common-normalization diagnostic; empirical fit secondary. Windows and
regions are not independent replicates; two ICs establish no equivalence."""
import glob, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_fc_score_saved as fs, network82 as n82, network82_calib as cal

OUT = os.path.join(rc.NOTES, "2026-10-21_klaus_q2"); IU = np.triu_indices(82, 1); ARMS = ("native", "sham", "atten"); SIG = {"rate": 0, "drive": 1, "bold": 2}
BANDS = (("below_0.01", 0.0, 0.01), ("band_0.01_0.1", 0.01, 0.1), ("0.1_1", 0.1, 1.0), ("1_5", 1.0, 5.0)); SPEC_SIGNALS = ("rate", "local", "incoming", "drive"); SPEC_PAIRS = ((0, 2), (1, 2), (0, 3), (2, 3), (1, 0))


def load_records():
    recs = {}
    for p in sorted(glob.glob(os.path.join(OUT, "records", "*.npz"))):
        side = json.load(open(p[:-4] + ".json")); c = side["meta"]["case"]
        if fs.sha(p) != side["npz_sha256"]:
            raise RuntimeError(f"record hash changed: {p}")
        recs[(c["filter"]["arm"], int(c["ic"]))] = dict(a=np.load(p), case=c, meta=side["meta"], path=p)
    return recs


def fc_from(F):
    C = np.real(F @ F.conj().T); return fs.fc_of(C)


def band_power_series(y, dt, lo, hi):
    """Hann periodogram power of a 0.1-s series in [lo, hi) Hz (one-sided, variance units)."""
    y = np.asarray(y, float); y = y - y.mean(); n = y.size; w = np.hanning(n); Y = np.fft.rfft(y * w); f = np.fft.rfftfreq(n, dt)
    P = (np.abs(Y) ** 2) / np.sum(w ** 2) / n * 2.0; sel = (f >= lo) & (f < hi); return float(P[sel].sum() / n) if sel.any() else float("nan")


def per_record(rec, z, W):
    a = rec["a"]; c = rec["case"]; wins = c["windows"]; wn = len(wins); N = a["power"].shape[3]; out = dict(id=c["id"], arm=c["filter"]["arm"], ic=c["ic"], windows=[])
    sig_dir = os.path.join(OUT, "signals", c["id"]); slow = np.load(os.path.join(sig_dir, "slow_0p1s.npz")) if os.path.exists(os.path.join(sig_dir, "slow_0p1s.npz")) else None
    env = np.load(os.path.join(sig_dir, "envelope_0p1s.npz")) if os.path.exists(os.path.join(sig_dir, "envelope_0p1s.npz")) else None
    for w in range(wn):
        row = dict(window=list(wins[w]))
        for name, s in SIG.items():
            P = a["power"][s, w, 0]; fl = a["flag"][s, w, 0]; FC = fc_from(a["coef"][s, w, 0])
            row[name] = dict(power=P.tolist(), resolved=(~fl & (P > 0)).tolist(), power_median=float(np.median(P[~fl])) if (~fl).any() else None, fc=(FC[IU].tolist() if FC is not None else None))
            if FC is not None:
                sc, zb = fs.score_edges(FC[IU], z); row[name]["score"] = dict(z_pearson=sc["z_pearson"], z_rmse=sc["z_rmse"], raw_pearson=sc["raw_pearson"], offdiag_mean=sc["offdiag_mean"], neg_fraction=sc["neg_fraction"],
                                                                                 fc_sc_pearson=float(np.corrcoef(zb, W[IU])[0, 1]))
        for tag in ("cf", "cn"):
            if f"{tag}_power" in a.files:
                P = a[f"{tag}_power"][w, 0]; fl = a[f"{tag}_flag"][w, 0]; st = a[f"{tag}_status"]; ok = (st == 0) & ~fl & (P > 0); FC = fc_from(a[f"{tag}_coef"][w, 0]) if np.all(st == 0) else None
                row[f"{tag}_bold"] = dict(power=P.tolist(), resolved=ok.tolist(), power_median=float(np.median(P[ok])) if ok.any() else None, n_status_ok=int(np.sum(st == 0)), fc=(FC[IU].tolist() if FC is not None else None))
                if FC is not None:
                    sc, zb = fs.score_edges(FC[IU], z); row[f"{tag}_bold"]["score"] = dict(z_pearson=sc["z_pearson"], z_rmse=sc["z_rmse"], fc_sc_pearson=float(np.corrcoef(zb, W[IU])[0, 1]), offdiag_mean=sc["offdiag_mean"])
        if "drive_cf_power" in a.files:
            row["drive_cf"] = dict(power=a["drive_cf_power"][w, 0].tolist(), power_median=float(np.median(a["drive_cf_power"][w, 0])))
        fcr = a["f_cross"][w]; cs = a["carrier_status"][w] == 0
        row["dynamics"] = dict(carrier_hz_median=float(np.median(fcr[cs])) if cs.any() else None, carrier_assessed=int(cs.sum()), rate_mean_median=float(np.median(a["rate_window"][w, :, 0])), rate_rms_median=float(np.median(a["rate_window"][w, :, 1])),
                               delivered_mean_median=float(np.median(a["delivered_mean"][w])), delivered_rms_median=float(np.median(a["delivered_rms"][w])), incoming_rms_median=float(np.median(a["incoming_rms"][w])),
                               kuramoto=a["kuramoto"][w].tolist(), negative_delivered_samples=int(a["nnegdeliv"][w].sum()) if "nnegdeliv" in a.files else None, physical_ok_nodes=int(a["physical_ok"].sum()))
        if "bandpow" in a.files:                                   # high-rate spectra from the archive (0.5-ms scratch): signal x band x node
            row["spectrum_bands"] = {SPEC_SIGNALS[si]: {nm: a["bandpow"][w, si, bi].tolist() for bi, (nm, _, _) in enumerate(BANDS)} for si in range(len(SPEC_SIGNALS))}
            row["band_coherence"] = {f"{SPEC_SIGNALS[a_]}-{SPEC_SIGNALS[b_]}": {nm: (np.abs(a["xpow"][w, pi, bi]) / np.sqrt(a["bandpow"][w, a_, bi] * a["bandpow"][w, b_, bi])).tolist() for bi, (nm, _, _) in enumerate(BANDS)} for pi, (a_, b_) in enumerate(SPEC_PAIRS)}
            row["envelope"] = dict(mean=a["env_mean"][w].tolist(), slow_band_power=a["env_bandpow"][w, 1].tolist(), primary_band_power=a["env_power"][w].tolist(), bands={nm: a["env_bandpow"][w, bi].tolist() for bi, (nm, _, _) in enumerate(BANDS)})
        out["windows"].append(row)
    return out


def paired(ra, rb, key_a, key_b=None):
    """Fractional change of a regional power (a/b - 1) over regions resolved in both, with the median and quartiles; FC edge comparison."""
    key_b = key_b or key_a; out = []
    for wa, wb in zip(ra["windows"], rb["windows"]):
        A = wa.get(key_a); B = wb.get(key_b)
        if A is None or B is None or A.get("power") is None or B.get("power") is None:
            out.append(None); continue
        pa = np.asarray(A["power"], float); pb = np.asarray(B["power"], float); ok = np.asarray(A["resolved"], bool) & np.asarray(B["resolved"], bool)
        fr = pa[ok] / pb[ok] - 1.0
        d = dict(n_resolved=int(ok.sum()), frac_change_median=float(np.median(fr)) if ok.any() else None, frac_change_q1=float(np.percentile(fr, 25)) if ok.any() else None, frac_change_q3=float(np.percentile(fr, 75)) if ok.any() else None,
                 frac_change_min=float(fr.min()) if ok.any() else None, frac_change_max=float(fr.max()) if ok.any() else None, log10_ratio_median=float(np.median(np.log10(pa[ok] / pb[ok]))) if ok.any() else None)
        if A.get("fc") is not None and B.get("fc") is not None:
            ea = np.asarray(A["fc"], float); eb = np.asarray(B["fc"], float); d["fc_edge_pearson"] = float(np.corrcoef(ea, eb)[0, 1]); d["fc_rms_diff"] = float(np.sqrt(np.mean((ea - eb) ** 2))); d["fc_mean_diff"] = float(ea.mean() - eb.mean())
        out.append(d)
    return out


def main():
    z = cal.load_target(); W = n82.load_sc82()[0]; recs = load_records(); rows = {k: per_record(v, z, W) for k, v in recs.items()}
    ics = sorted({ic for _, ic in recs}); res = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), records={f"{a}_ic{ic}": r for (a, ic), r in rows.items()}, pairs={})
    comps = [("atten_vs_sham", "atten", "sham"), ("sham_vs_native", "sham", "native"), ("atten_vs_native", "atten", "native")]
    keys = ["rate", "drive", "bold", "cf_bold", "cn_bold", "envelope_slow"]
    for ic in ics:
        for name, a, b in comps:
            if (a, ic) in rows and (b, ic) in rows:
                ra, rb = rows[(a, ic)], rows[(b, ic)]; d = {}
                for k in keys:
                    if k == "envelope_slow":
                        if all("envelope" in w for w in ra["windows"] + rb["windows"]):
                            for r_ in (ra, rb):
                                for w in r_["windows"]:
                                    w["envelope_slow"] = dict(power=w["envelope"]["slow_band_power"], resolved=[bool(np.isfinite(x) and x > 0) for x in w["envelope"]["slow_band_power"]])
                            d[k] = paired(ra, rb, k)
                        continue
                    if k == "cn_bold" and b == "native":                     # the native arm's own BOLD is the common-normalization reference
                        d[k] = paired(ra, rb, "cn_bold", "bold"); continue
                    d[k] = paired(ra, rb, k)
                res["pairs"][f"{name}_ic{ic}"] = d
    # drop the bulky per-edge FC vectors from the JSON (kept in the archives) but keep everything else
    slim = json.loads(json.dumps(res, default=float))
    for r in slim["records"].values():
        for w in r["windows"]:
            for k in list(w):
                if isinstance(w[k], dict) and "fc" in w[k]:
                    w[k].pop("fc", None)
    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(slim, fh, indent=1)
    write_report(slim, rows, ics); figures(rows, ics)
    return slim


def fmt(x, nd=3):
    return "—" if x is None or (isinstance(x, float) and not np.isfinite(x)) else f"{x:.{nd}f}"


def write_report(res, rows, ics):
    L = [f"# T13 report: slow-transmission intervention at the previous best fit (generated {res['created']})", "",
         "Arms: native (F = 1), sham (all-pass S, unit gain, the phase of H), atten (H = N^2, 4% power at 0.01 and 0.1 Hz). Previous best fit: α = 1, β/β_H = −1.5, G = 324, no delay, no noise; "
         "T = 2400 s; windows [400, 1400) and [1400, 2400). Primary comparison: atten against sham, paired by IC and window, on receiver rate band power (0.01–0.1 Hz) and rate FC; then drive, delivered-input BOLD, "
         "the counterfactual observation (F = 1 on the arm's own rates) and the common-normalization diagnostic. Fractional change = atten/sham − 1 per region over regions resolved in both; median [Q1, Q3]. "
         "FC comparison = Pearson of the upper-triangle FC edge vectors and their RMS difference. Windows and regions are not independent replicates; two ICs establish no equivalence.", ""]
    L += ["## Per record", "", "| arm | IC | window | carrier Hz (n) | rate mean / rms | delivered mean / rms | rate P median | drive P | BOLD P | cf BOLD P | cn BOLD P | BOLD cc / z-RMSE | cf cc / z-RMSE | FC–SC | neg. delivered |", "|---|---:|---|---|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|"]
    for (arm, ic) in sorted(rows, key=lambda k: (k[1], ARMS.index(k[0]))):
        for w in rows[(arm, ic)]["windows"]:
            dy = w["dynamics"]; bs = w["bold"].get("score", {}); cs = w.get("cf_bold", {}).get("score", {})
            L.append(f"| {arm} | {ic} | {w['window'][0]:.0f}–{w['window'][1]:.0f} | {fmt(dy['carrier_hz_median'], 2)} ({dy['carrier_assessed']}) | {fmt(dy['rate_mean_median'])} / {fmt(dy['rate_rms_median'])} | {fmt(dy['delivered_mean_median'], 1)} / {fmt(dy['delivered_rms_median'], 2)} | "
                     f"{w['rate']['power_median']:.3e} | {w['drive']['power_median']:.3e} | {w['bold']['power_median']:.3e} | {fmt(w.get('cf_bold', {}).get('power_median'), 0) if w.get('cf_bold', {}).get('power_median') is None else format(w['cf_bold']['power_median'], '.3e')} | "
                     f"{'—' if w.get('cn_bold', {}).get('power_median') is None else format(w['cn_bold']['power_median'], '.3e')} | {fmt(bs.get('z_pearson'))} / {fmt(bs.get('z_rmse'))} | {fmt(cs.get('z_pearson'))} / {fmt(cs.get('z_rmse'))} | {fmt(bs.get('fc_sc_pearson'))} | {dy['negative_delivered_samples']} |")
    L += ["", "## Paired comparisons", "", "| comparison | IC | window | rate P: median [Q1, Q3] (n) | rate FC cc / RMS | drive P | BOLD P | BOLD FC cc / RMS | cf BOLD P | cf BOLD FC cc / RMS | cn BOLD P | envelope slow P |", "|---|---:|---|---|---|---|---|---|---|---|---|---|"]
    for key, d in res["pairs"].items():
        name, ic = key.rsplit("_ic", 1)
        nw = len(next(iter(d.values()))) if d else 0
        for wi in range(nw):
            def cell(k, fc=False):
                x = d.get(k); x = x[wi] if x else None
                if x is None: return "—"
                s = f"{fmt(x['frac_change_median'])} [{fmt(x['frac_change_q1'])}, {fmt(x['frac_change_q3'])}] ({x['n_resolved']})"
                if fc: s = f"{fmt(x.get('fc_edge_pearson'))} / {fmt(x.get('fc_rms_diff'))}"
                return s
            L.append(f"| {name} | {ic} | w{wi + 1} | {cell('rate')} | {cell('rate', True)} | {cell('drive')} | {cell('bold')} | {cell('bold', True)} | {cell('cf_bold')} | {cell('cf_bold', True)} | {cell('cn_bold')} | {cell('envelope_slow')} |")
    L += ["", "## Spectra by band from the 0.5-ms scratch (median over regions of the Hann-periodogram band power, variance units) and the gamma envelope (1 ms)", "",
          "| arm | IC | window | signal | < 0.01 Hz | 0.01–0.1 Hz | 0.1–1 Hz | 1–5 Hz |", "|---|---:|---|---|---:|---:|---:|---:|"]
    for (arm, ic) in sorted(rows, key=lambda k: (k[1], ARMS.index(k[0]))):
        for w in rows[(arm, ic)]["windows"]:
            if "spectrum_bands" in w:
                for sg in SPEC_SIGNALS:
                    b = w["spectrum_bands"][sg]; L.append(f"| {arm} | {ic} | {w['window'][0]:.0f}–{w['window'][1]:.0f} | {sg} | " + " | ".join(format(float(np.nanmedian(b[nm])), ".3e") for nm, _, _ in BANDS) + " |")
                b = w["envelope"]["bands"]; L.append(f"| {arm} | {ic} | {w['window'][0]:.0f}–{w['window'][1]:.0f} | gamma envelope | " + " | ".join(format(float(np.nanmedian(b[nm])), ".3e") for nm, _, _ in BANDS) + " |")
    L += ["", "## Band coherence (|cross| / sqrt(auto auto) over the band, median over regions)", "", "| arm | IC | window | pair | < 0.01 Hz | 0.01–0.1 Hz | 0.1–1 Hz | 1–5 Hz |", "|---|---:|---|---|---:|---:|---:|---:|"]
    for (arm, ic) in sorted(rows, key=lambda k: (k[1], ARMS.index(k[0]))):
        for w in rows[(arm, ic)]["windows"]:
            if "band_coherence" in w:
                for pr_, b in w["band_coherence"].items():
                    L.append(f"| {arm} | {ic} | {w['window'][0]:.0f}–{w['window'][1]:.0f} | {pr_} | " + " | ".join(fmt(float(np.nanmedian(b[nm]))) for nm, _, _ in BANDS) + " |")
    L += ["", "Figures: `report_powers.png` (regional rate and BOLD band power, atten against sham and sham against native, per IC and window), `report_fc.png` (window-mean FC matrices per arm and IC, rate and delivered-input BOLD).", ""]
    with open(os.path.join(OUT, "report.md"), "w") as fh:
        fh.write("\n".join(L))


def figures(rows, ics):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    pairs = [("atten", "sham"), ("sham", "native"), ("atten", "native")]; sigs = ["rate", "bold", "cf_bold"]
    fig, axes = plt.subplots(len(ics) * 2, len(pairs) * len(sigs), figsize=(4.2 * len(pairs) * len(sigs), 3.6 * len(ics) * 2), squeeze=False)
    for ii, ic in enumerate(ics):
        for wi in range(2):
            for pi, (a, b) in enumerate(pairs):
                for si, sg in enumerate(sigs):
                    ax = axes[ii * 2 + wi, pi * len(sigs) + si]
                    if (a, ic) not in rows or (b, ic) not in rows or wi >= len(rows[(a, ic)]["windows"]):
                        ax.axis("off"); continue
                    A = rows[(a, ic)]["windows"][wi].get(sg); B = rows[(b, ic)]["windows"][wi].get(sg)
                    if not A or not B or A.get("power") is None: ax.axis("off"); continue
                    pa = np.asarray(A["power"]); pb = np.asarray(B["power"]); ok = np.asarray(A["resolved"], bool) & np.asarray(B["resolved"], bool)
                    ax.loglog(pb[ok], pa[ok], ".", ms=4); lim = [min(pb[ok].min(), pa[ok].min()) * 0.5, max(pb[ok].max(), pa[ok].max()) * 2]; ax.plot(lim, lim, "k--", lw=0.6); ax.set_xlim(lim); ax.set_ylim(lim)
                    ax.set_xlabel(f"{b} {sg} band power", fontsize=7); ax.set_ylabel(f"{a}", fontsize=7); ax.tick_params(labelsize=6)
                    ax.set_title(f"IC {ic}, window {wi + 1}: {a} vs {b}, {sg}; median ratio {np.median(pa[ok] / pb[ok]):.2f}", fontsize=7)
    fig.suptitle("T13: regional 0.01–0.1 Hz band power, one point per region (resolved in both arms)", fontsize=10); fig.tight_layout(); fig.savefig(os.path.join(OUT, "report_powers.png"), dpi=130); plt.close(fig)
    fig, axes = plt.subplots(len(ics) * 2, 3, figsize=(10.5, 3.4 * len(ics) * 2), squeeze=False)
    for ii, ic in enumerate(ics):
        for si, sg in enumerate(("rate", "bold")):
            for ai, arm in enumerate(ARMS):
                ax = axes[ii * 2 + si, ai]
                if (arm, ic) not in rows: ax.axis("off"); continue
                M = np.zeros((82, 82)); n = 0
                for w in rows[(arm, ic)]["windows"]:
                    if w[sg].get("fc") is not None:
                        F = np.eye(82); F[IU] = w[sg]["fc"]; F = F + F.T - np.eye(82); M += F; n += 1
                if n == 0: ax.axis("off"); continue
                im = ax.imshow(np.maximum(M / n, 0), cmap="Reds", vmin=0, vmax=1); ax.set_xticks([]); ax.set_yticks([]); ax.set_title(f"{arm}, IC {ic}, {sg} FC (window mean, rectified)", fontsize=8)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.6); fig.savefig(os.path.join(OUT, "report_fc.png"), dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
