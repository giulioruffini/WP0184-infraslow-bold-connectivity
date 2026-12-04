"""Summary of the overnight archives (overnight_release.md 4ee5e0b). Reads compact archives only.

Per record pair (condition, IC; 0.5 vs 0.25 ms) and window: the frozen network_checkpoint.compare_steps on stats rebuilt
from the archived coefficients and measured variances (a changed low-band flag is a FAIL there), per-region S,
E_step (0.5/0.25-ms measured discrepancy), E_cadence (native 0.5-ms vs 1-ms), E_const and the S > 10 E flag for each
channel (PING, SL1, SLq, SLsig) and observable. Across ICs per condition: regional power means/SDs, paired PING-SL and
0.5-vs-0.25 summaries (network82_pilot.pilot_stats), quadratic recovery ratios against PING with the unchanged 10%
margins, FC-SC correlation, FC spread, W1-W2 FC correspondence, phase/locking descriptors.
"""
import json, os, time
import numpy as np
import network82_overnight as ov
import network82_pilot as pl
import network82_auto as au
from network82_auto import ck

CH = ov.CHANNELS
KEYS = (("rate", "-"), ("drive", "full"), ("drive", "local"), ("bold", "full"), ("bold", "local"))


def _stats(A, S, ch, key, w):
    lab = f"{ch}|{key[0]}|{key[1]}|{w}"
    flag = None
    if key[0] == "bold":
        flag = _stats(A, S, ch, ("drive", key[1]), w)["low_band_fraction"]
    return au.stats_from_coeffs(A[f"F1|{lab}"], S["scale"], A[f"var|{lab}"], flag=flag)


def step_stats(A, S, w):
    """compare_steps input for one record and window (arms = the four channels; modal for PING and SL1)."""
    arms = {}
    for ch in CH:
        a = dict(rate=_stats(A, S, ch, ("rate", "-"), w), drive={}, bold={})
        for v in ("full", "local"):
            a["drive"][v] = _stats(A, S, ch, ("drive", v), w); a["bold"][v] = _stats(A, S, ch, ("bold", v), w)
        arms[ch] = a
    modal = {a: S["stats"][w]["modal"][a] for a in ("PING", "SL")}
    series = {("modal", a): A[f"acf|{ {'PING': 'PING', 'SL': 'SL1'}[a] }|{w}"] for a in ("PING", "SL")}
    return dict(arms=arms, modal=modal, _series=series)


def resolution(A05, S05, A25, S25, ch, key, w):
    """Per region S, E_step, E_cadence, E_const and the separation flag for the 0.5-ms record."""
    lab = f"{ch}|{key[0]}|{key[1]}|{w}"; F = A05[f"F1|{lab}"]; sc = S05["scale"]; n1 = int(round(ov.WIN / 1e-3))
    S_ = np.sqrt(sc * np.sum(np.abs(F) ** 2, 1)); Es = np.sqrt(sc * np.sum(np.abs(A25[f"F1|{lab}"] - F) ** 2, 1))
    c05 = A05.get(f"C05|{lab}")
    Ec = np.sqrt(sc * n1 * n1 * np.sum(np.abs(c05 - F / n1) ** 2, 1)) if c05 is not None else np.full(len(S_), np.nan)
    rows = S05["rows"]; arm = ch
    def _ek(i):
        v = rows.get(f"{key[0]}/{arm}/{key[1]}/{w}/node{i}", {}).get("E_const")
        return np.nan if v is None else float(v)          # a measured zero stays zero; a missing control is NaN (unassessed)
    Ek = np.array([_ek(i) for i in range(len(S_))], float)
    En = Es + Ec + Ek
    return dict(S=S_.tolist(), E_step=Es.tolist(), E_cadence=Ec.tolist(), E_const=Ek.tolist(), separated=[bool(x) if np.isfinite(e) else None for x, e in zip(S_ > 10 * En, En)])


def summarize(dirs=ov.DIRS, burn=ov.BURN, win=ov.WIN, check_launch=True):
    t0 = time.time()
    _, _, net, _, _, _ = ov.setup(3.0, 0.0); W = net["W"]; iu = np.triu_indices(82, 1); sc_edges = W[iu]
    conds = {}
    for g, b, ic in ov.campaign_order():
        conds.setdefault(ov.cond_tag(g, b), dict(g=g, b=b, ics=[]))["ics"].append(ic)
    out = dict(conditions={}, missing=[], scope="exploratory ensembles at the 0.5-ms working step with paired 0.25-ms sensitivity; not a 1% accuracy certificate")
    for ct, c in conds.items():
        g, b = c["g"], c["b"]; ics = sorted(c["ics"])
        if ct == ov.cond_tag(3.0, 0.0):
            ics = list(ov.HOMOG_ICS)
        recs = {}
        for ic in ics:
            for lv in ov.LEVELS:
                try:
                    recs[(ic, lv)] = ov.load_archive(g, b, lv, ic, dirs, burn, win, check_launch)
                except (FileNotFoundError, RuntimeError) as e:
                    out["missing"].append(dict(cond=ct, ic=ic, level=lv, reason=repr(e)))
        co = dict(G_over_Gstar=g, beta_over_beta_H=b, ics=ics, per_ic={}, windows={})
        for ic in ics:
            if (ic, "h0p5ms") not in recs or (ic, "h0p25ms") not in recs:
                continue
            (A05, m05), (A25, m25) = recs[(ic, "h0p5ms")], recs[(ic, "h0p25ms")]
            S05, S25 = m05["summaries"], m25["summaries"]
            pi = dict(step={}, resolution={}, recipe=m05.get("extra"), setup=json.load(open(ov.sidecar_path(g, b, "h0p5ms", ic, dirs))).get("setup", {}).get("below_hopf"))
            for w in ("W1", "W2"):
                pi["step"][w] = ck.compare_steps(step_stats(A05, S05, w), step_stats(A25, S25, w))
                pi["resolution"][w] = {f"{ch}/{k[0]}/{k[1]}": resolution(A05, S05, A25, S25, ch, k, w) for ch in CH for k in (("rate", "-"), ("bold", "full"))}
            pi["phases"] = {lv: recs[(ic, lv)][1]["summaries"]["phases"] for lv in ov.LEVELS}
            co["per_ic"][ic] = pi
        for w in ("W1", "W2"):
            ow = {}
            for key in (("rate", "-"), ("bold", "full"), ("bold", "local")):
                P = {}; FC = {}
                for ch in CH:
                    for lv in ov.LEVELS:
                        Pl, Fl = [], []
                        for ic in ics:
                            if (ic, lv) not in recs:
                                Pl.append(np.full(82, np.nan)); Fl.append(np.full(len(sc_edges), np.nan)); continue
                            A, m = recs[(ic, lv)]; st = _stats(A, m["summaries"], ch, key, w)
                            Pl.append(np.array(st["power"], float)); Fl.append(np.array([[np.nan if x is None else x for x in row] for row in st["fc"]], float)[iu])
                        P[(ch, lv)] = np.array(Pl); FC[(ch, lv)] = np.array(Fl)
                d = {}
                for ch in CH:
                    st = pl.pilot_stats({"h0p5ms": P[(ch, "h0p5ms")], "h0p25ms": P[(ch, "h0p25ms")]}, {"h0p5ms": FC[(ch, "h0p5ms")], "h0p25ms": FC[(ch, "h0p25ms")]},
                                        None, ("h0p5ms", "h0p25ms"), (("h0p5ms", "h0p25ms"),), sc_edges)
                    d[ch] = st
                rec = {}
                for ch in ("SL1", "SLq", "SLsig"):
                    ratio = np.sqrt(P[(ch, "h0p5ms")] / P[("PING", "h0p5ms")])
                    rec[ch] = dict(amp_ratio_median_per_ic=np.nanmedian(ratio, 1).tolist(), amp_ratio_region_median=np.nanmedian(ratio, 0).tolist(),
                                   level_within_10pct_per_ic=np.sum(np.abs(ratio - 1) <= 0.1, 1).tolist(),
                                   note="amplitude ratio only; resolution and verification per record in per_ic")
                ow[f"{key[0]}|{key[1]}"] = dict(stats=d, recovery_vs_PING=rec)
            out_fc = {}
            for ic in ics:
                if (ic, "h0p5ms") in recs:
                    A, m = recs[(ic, "h0p5ms")]
                    f1 = np.array([[np.nan if x is None else x for x in row] for row in _stats(A, m["summaries"], "PING", ("bold", "full"), "W1")["fc"]])[iu]
                    f2 = np.array([[np.nan if x is None else x for x in row] for row in _stats(A, m["summaries"], "PING", ("bold", "full"), "W2")["fc"]])[iu]
                    ok = np.isfinite(f1) & np.isfinite(f2)
                    out_fc[ic] = dict(W1_W2_fc_corr=float(np.corrcoef(f1[ok], f2[ok])[0, 1]) if ok.sum() > 2 else None, n_edges=int(ok.sum()))
            ow["PING_bold_full_W1_W2"] = out_fc
            co["windows"][w] = ow
        out["conditions"][ct] = co
    out["summary_s"] = time.time() - t0
    return ck._clean(out)


def main(path=os.path.join(ov.OUT, "overnight_summary.json")):
    if os.path.exists(path):
        raise SystemExit("refusing to overwrite the summary")
    s = summarize()
    json.dump(s, open(path, "w"), indent=1, allow_nan=False)
    print(path, s["summary_s"], len(s["missing"]))


if __name__ == "__main__":
    main()
