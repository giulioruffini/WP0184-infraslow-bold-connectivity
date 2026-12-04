"""One page: the BOLD FC of the three fit candidates beside the empirical target, with the statistics at hand (Klaus, 20 Oct 2026).

FC matrices are recomputed from the saved record archives with the production scorer's own functions (r1_fc_score_saved.fc_of,
score_edges, ensemble; network82_calib.target_transform, score), so the numbers equal grid_scores.json. Display matrices are
the mean of the two analysis windows' signed correlation matrices; statistics are per window and window-averaged as in
production. Run with the project venv:  ../../manuscript/code/.venv/bin/python candidates_onepager.py
"""
import glob
import json
import os
import sys
import time

import numpy as np
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "manuscript", "code", "ping"))
import network82 as n82  # noqa: E402
import network82_calib as cal  # noqa: E402
import r1_fc_score_saved as fs  # noqa: E402

IU = np.triu_indices(82, 1)
BOLD = 2  # signal index in the archives: rate, drive, bold
CANDIDATES = [
    ("Previous best fit\nα = 1, β/β_H = −1.5, no delay", "s3b_long_a1_b-1.5_ell0.45_ic1401_dt0.25ms"),
    ("Delays, v = 12 m/s\nα = 0.3, β/β_H = −1.5", "s3b_longpcdelayv12_a0.3_b-1.5_ell0.45_ic1401_dt0.25ms"),
]


def find(rid):
    p = glob.glob(os.path.join(ROOT, "notes", "**", "records", rid + ".npz"), recursive=True)
    if len(p) != 1:
        raise RuntimeError(f"{rid}: {len(p)} archives")
    return p[0]


def candidate(rid, z, W):
    a = np.load(find(rid)); fcs = []; per = []; zb = {}; pw = []
    for w in range(a["coef"].shape[1]):
        F = a["coef"][BOLD, w, 0]; C = np.real(F @ F.conj().T); FC = fs.fc_of(C)
        if FC is None:
            raise RuntimeError(f"{rid}: undefined FC in window {w}")
        sc, zz = fs.score_edges(FC[IU], z); zb[w] = [zz]; fcs.append(FC); per.append(sc)
        pw.append(float(np.median(a["power"][BOLD, w, 0])))
        per[-1]["fc_sc_pearson"] = float(np.corrcoef(zz, W[IU])[0, 1])
        per[-1]["flagged_nodes"] = int(np.sum(a["flag"][BOLD, w, 0]))
    ens = fs.ensemble(zb, z)
    return dict(id=rid, path=os.path.relpath(find(rid), ROOT), fc_mean=np.mean(fcs, 0), fcs=fcs, windows=per, ensemble=ens, bold_power_median=pw,
                zbar_mean=np.mean([zb[w][0] for w in zb], 0), zws=[zb[w][0] for w in sorted(zb)])


def page2(C, z, Rt, W, lab, pdf):
    """Second page: interhemispheric edges removed. Edge classes from the labels (41 nodes per hemisphere, 41 homotopic pairs)."""
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    hemi = np.array(["L" if l.startswith("L") else "R" for l in lab]); base = [l[2:] if l[1] == "_" else l[1:] for l in lab]
    inter = hemi[IU[0]] != hemi[IU[1]]; intra = ~inter
    homo = np.array([base[i] == base[j] and hemi[i] != hemi[j] for i, j in zip(*IU)])
    sets = [("all edges", np.ones(IU[0].size, bool)), ("intrahemispheric", intra), ("interhemispheric", inter), ("homotopic pairs", homo)]
    Lidx = [i for i in range(82) if hemi[i] == "L"]; Ridx = [i for i in range(82) if hemi[i] == "R"]; order = Lidx + Ridx
    w = W[IU]

    def cc_sets(zws):
        out = {}
        for name, m in sets:
            pe = [float(np.corrcoef(zz[m], z[m])[0, 1]) for zz in zws]; rm = [float(np.sqrt(np.mean((zz[m] - z[m]) ** 2))) for zz in zws]
            out[name] = dict(pearson=float(np.mean(pe)), rmse=float(np.mean(rm)), mean_model_r=float(np.mean([np.tanh(zz[m]).mean() for zz in zws])))
        # literal zeroing of interhemispheric edges in both, correlation over all edges
        pe0 = [float(np.corrcoef(np.where(inter, 0, zz), np.where(inter, 0, z))[0, 1]) for zz in zws]
        out["all edges, interhemispheric zeroed in both"] = dict(pearson=float(np.mean(pe0)))
        return out

    stats = {n.split(chr(10))[0]: cc_sets(c["zws"]) for (n, _), c in zip(CANDIDATES, C)}
    sc = {name: dict(pearson=float(np.corrcoef(w[m], z[m])[0, 1]), mean_weight=float(w[m].mean()), zero_fraction=float((w[m] == 0).mean())) for name, m in sets}
    tgt = {name: dict(mean_r=float(np.tanh(z[m]).mean())) for name, m in sets}
    n_homo_zero = int(np.sum((w == 0) & homo))

    def zero_inter(M):
        M2 = M.copy(); M2[np.ix_(Lidx, Ridx)] = 0; M2[np.ix_(Ridx, Lidx)] = 0; return M2[np.ix_(order, order)]

    fig = plt.figure(figsize=(11.69, 8.27))
    gs = gridspec.GridSpec(3, 5, height_ratios=[0.85, 0.7, 1.3], hspace=0.55, wspace=0.32, left=0.04, right=0.955, top=0.80, bottom=0.005)
    ax = fig.add_subplot(gs[0, 0]); im0 = ax.imshow(W[np.ix_(order, order)] / W.max(), cmap="Greys", vmin=0, vmax=0.3, interpolation="nearest")
    ax.set_title("SC (ENIGMA HCP), full\nreordered L | R, scale 0–0.3 of max", fontsize=7.5); ax.set_xticks([]); ax.set_yticks([]); ax.axhline(40.5, color="r", lw=0.5); ax.axvline(40.5, color="r", lw=0.5)
    mats = [("Target, interhemispheric zeroed", Rt)] + [(name.split(chr(10))[0] + "\ninterhemispheric zeroed", np.maximum(c["fc_mean"], 0)) for (name, _), c in zip(CANDIDATES, C)]
    for k, (name, M) in enumerate(mats):
        ax = fig.add_subplot(gs[0, k + 1]); im = ax.imshow(zero_inter(M), cmap="Reds", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(name + "\nreordered L | R", fontsize=7.5); ax.set_xticks([]); ax.set_yticks([]); ax.axhline(40.5, color="k", lw=0.4); ax.axvline(40.5, color="k", lw=0.4)
    cax = fig.add_axes([0.962, 0.63, 0.008, 0.16]); fig.colorbar(im, cax=cax).set_label("correlation, rectified at 0", fontsize=7); cax.tick_params(labelsize=6.5)

    cols = ["tab:blue", "tab:green", "tab:orange"]; names = [n.split(chr(10))[0] for n, _ in CANDIDATES]
    ax = fig.add_subplot(gs[1, 0:2]); xs = np.arange(len(sets)); wd = 0.18
    for k, nm in enumerate(names):
        ax.bar(xs + (k - (len(names) - 1) / 2) * wd, [stats[nm][sn]["pearson"] for sn, _ in sets], wd, color=cols[k], label=nm)
    ax.plot(xs + 2 * wd, [sc[sn]["pearson"] for sn, _ in sets], "k_", ms=12, mew=1.5, label="SC against target")
    ax.set_xticks(xs); ax.set_xticklabels([sn for sn, _ in sets], fontsize=7); ax.set_ylabel("pattern cc (rectified z)", fontsize=7.5); ax.tick_params(labelsize=6.5)
    ax.axhline(0, color="gray", lw=0.5); ax.legend(fontsize=6.3, frameon=False, ncol=2); ax.set_title("Pattern cc by edge class (per window, averaged)", fontsize=8.5)
    ax = fig.add_subplot(gs[1, 2]); 
    for k, nm in enumerate(names):
        ax.bar(xs[:3] + (k - (len(names) - 1) / 2) * wd, [stats[nm][sn]["rmse"] for sn, _ in sets[:3]], wd, color=cols[k])
    ax.set_xticks(xs[:3]); ax.set_xticklabels(["all", "intra", "inter"], fontsize=7); ax.set_ylabel("z-RMSE", fontsize=7.5); ax.tick_params(labelsize=6.5); ax.set_title("z-RMSE by edge class", fontsize=8.5)
    ax = fig.add_subplot(gs[1, 3]); cls = [("intra", intra), ("inter, non-homotopic", inter & ~homo), ("homotopic", homo)]; xs3 = np.arange(3)
    ax.bar(xs3 - 2 * wd, [np.tanh(z[m]).mean() for _, m in cls], wd, color="k", label="target r")
    for k, ((n, _), c) in enumerate(zip(CANDIDATES, C)):
        ax.bar(xs3 + (k - (len(names) - 1) / 2) * wd, [np.mean([np.tanh(zz[m]).mean() for zz in c["zws"]]) for _, m in cls], wd, color=cols[k])
    ax2 = ax.twinx(); ax2.plot(xs3 + 2 * wd, [w[m].mean() / w.mean() for _, m in cls], "k_", ms=12, mew=1.5); ax2.tick_params(labelsize=6, pad=1)
    ax.set_xticks(xs3); ax.set_xticklabels(["intra", "inter\nnon-homotopic", "homotopic"], fontsize=6.3); ax.set_ylabel("mean rectified r (bars; black: target)", fontsize=7); ax.tick_params(labelsize=6.5); ax.set_title("Mean level by edge class\n(ticks: SC weight / overall mean, right axis)", fontsize=7.5)
    ax = fig.add_subplot(gs[1, 4])
    for k, ((n, _), c) in enumerate(zip(CANDIDATES, C)):
        ax.scatter(z[homo], c["zbar_mean"][homo], s=9, color=cols[k], alpha=0.8, label=f"{names[k]} cc {stats[names[k]]['homotopic pairs']['pearson']:.2f}")
    lim = 1.6; ax.plot([0, lim], [0, lim], color="gray", lw=0.6, ls="--"); ax.set_xlim(0, lim); ax.set_ylim(0, lim); ax.set_xlabel("target z", fontsize=7.5); ax.set_ylabel("model z", fontsize=7.5); ax.tick_params(labelsize=6.5)
    ax.legend(fontsize=5.8, frameon=False); ax.set_title("41 homotopic pairs", fontsize=8.5)

    rows = [[f"Pattern cc, {sn}", f"{sc[sn]['pearson']:.3f} (SC vs target)"] + [f"{stats[nm][sn]['pearson']:.3f}" for nm in names] for sn, _ in sets]
    rows.append(["Pattern cc, all edges, interhemispheric zeroed in both (matched zeros inflate it)", "–"] + [f"{stats[nm]['all edges, interhemispheric zeroed in both']['pearson']:.3f}" for nm in names])
    rows += [[f"z-RMSE, {sn}", "–"] + [f"{stats[nm][sn]['rmse']:.3f}" for nm in names] for sn, _ in sets[:3]]
    rows += [[f"Mean rectified r, {sn}", f"{tgt[sn]['mean_r']:.3f}"] + [f"{stats[nm][sn]['mean_model_r']:.3f}" for nm in names] for sn, _ in sets[1:]]
    rows.append(["SC mean weight, intra / inter / homotopic (relative to overall mean)", " / ".join(f"{sc[sn]['mean_weight'] / w.mean():.2f}" for sn, _ in sets[1:])] + [""] * len(names))
    rows.append(["SC edges with zero weight, intra / inter / homotopic", " / ".join(f"{sc[sn]['zero_fraction']:.2f}" for sn, _ in sets[1:]), f"{n_homo_zero} of 41 homotopic pairs have no SC edge"] + [""] * (len(names) - 1))
    ax = fig.add_subplot(gs[2, :]); ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=["", "Target / SC"] + [n.replace(chr(10), ": ") for n, _ in CANDIDATES], loc="upper center", cellLoc="center", colWidths=[0.32, 0.16, 0.26, 0.26])
    tb.auto_set_font_size(False); tb.set_fontsize(6.3); tb.scale(1, 0.88)
    for (r, cidx), cell in tb.get_celld().items():
        cell.set_linewidth(0.3)
        if r == 0:
            cell.set_text_props(weight="bold")
        if cidx == 0:
            cell.get_text().set_ha("left"); cell.PAD = 0.02
    fig.suptitle("Page 2: the same candidates with interhemispheric edges removed (K, 20 Oct 18:00)", fontsize=9.5, y=0.975)
    fig.text(0.04, 0.945, f"Edge classes from the labels: 41 nodes per hemisphere; {int(intra.sum())} intrahemispheric and {int(inter.sum())} interhemispheric edges, of which 41 are homotopic pairs.\n"
             "Statistics are computed on the edge subset (zeroed entries excluded), per window and averaged, in the target convention (rectified z). Zeroing in both and correlating over all\n"
             "edges counts the matched zeros as agreement; that number appears once in the table for comparison only. The SC panel is the full matrix: its interhemispheric block is what the models have.", fontsize=7.2, color="0.25", va="top", linespacing=1.4)
    pdf.savefig(fig); fig.savefig(os.path.join(HERE, "best_two_hemispheres.png"), dpi=170)
    return dict(sets={sn: int(m.sum()) for sn, m in sets}, candidates=stats, sc=sc, target=tgt, homotopic_pairs_without_sc=n_homo_zero)


def page3(C, z, Rt, W, lab, pdf):
    """Third page: the complement of page 2. Intrahemispheric edges removed; every statistic and plot on the interhemispheric edges only."""
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    hemi = np.array(["L" if l.startswith("L") else "R" for l in lab]); base = [l[2:] if l[1] == "_" else l[1:] for l in lab]
    inter = hemi[IU[0]] != hemi[IU[1]]; homo = np.array([base[i] == base[j] and hemi[i] != hemi[j] for i, j in zip(*IU)])
    Lidx = [i for i in range(82) if hemi[i] == "L"]; Ridx = [i for i in range(82) if hemi[i] == "R"]; order = Lidx + Ridx
    w = W[IU]; names = [n.split(chr(10))[0] for n, _ in CANDIDATES]; cols = ["tab:blue", "tab:green", "tab:orange"]

    def st(zws, m):
        pe = [float(np.corrcoef(zz[m], z[m])[0, 1]) for zz in zws]; rm = [float(np.sqrt(np.mean((zz[m] - z[m]) ** 2))) for zz in zws]
        sp = [float(spearmanr(zz[m], z[m]).statistic) for zz in zws]
        return dict(pearson=float(np.mean(pe)), pearson_w=pe, rmse=float(np.mean(rm)), spearman=float(np.mean(sp)), mean_r=float(np.mean([np.tanh(zz[m]).mean() for zz in zws])),
                    frac_clipped=float(np.mean([np.mean(zz[m] == 0) for zz in zws])))

    stats = {nm: dict(inter=st(c["zws"], inter), homotopic=st(c["zws"], homo), nonhomo=st(c["zws"], inter & ~homo)) for nm, c in zip(names, C)}
    sc = dict(inter=dict(pearson=float(np.corrcoef(w[inter], z[inter])[0, 1]), zero=float((w[inter] == 0).mean()), mean=float(w[inter].mean() / w.mean())),
              homotopic=dict(pearson=float(np.corrcoef(w[homo], z[homo])[0, 1]), zero=float((w[homo] == 0).mean()), mean=float(w[homo].mean() / w.mean())),
              nonhomo=dict(pearson=float(np.corrcoef(w[inter & ~homo], z[inter & ~homo])[0, 1]), zero=float((w[inter & ~homo] == 0).mean()), mean=float(w[inter & ~homo].mean() / w.mean())))
    tgt = dict(inter=float(np.tanh(z[inter]).mean()), homotopic=float(np.tanh(z[homo]).mean()), nonhomo=float(np.tanh(z[inter & ~homo]).mean()))

    def zero_intra(M):
        M2 = M.copy(); M2[np.ix_(Lidx, Lidx)] = 0; M2[np.ix_(Ridx, Ridx)] = 0; return M2[np.ix_(order, order)]

    fig = plt.figure(figsize=(11.69, 8.27))
    gs = gridspec.GridSpec(3, 5, height_ratios=[0.8, 0.7, 1.35], hspace=0.55, wspace=0.32, left=0.04, right=0.955, top=0.80, bottom=0.005)
    ax = fig.add_subplot(gs[0, 0]); ax.imshow(zero_intra(W) / W.max(), cmap="Greys", vmin=0, vmax=0.3, interpolation="nearest")
    ax.set_title("SC (ENIGMA HCP), interhemispheric block\nreordered L | R, scale 0–0.3 of max", fontsize=7.5); ax.set_xticks([]); ax.set_yticks([]); ax.axhline(40.5, color="r", lw=0.5); ax.axvline(40.5, color="r", lw=0.5)
    mats = [("Target", Rt)] + [(name.split(chr(10))[0], np.maximum(c["fc_mean"], 0)) for (name, _), c in zip(CANDIDATES, C)]
    for k, (name, M) in enumerate(mats):
        ax = fig.add_subplot(gs[0, k + 1]); im = ax.imshow(zero_intra(M), cmap="Reds", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(name + "\nintrahemispheric zeroed, L | R", fontsize=7.5); ax.set_xticks([]); ax.set_yticks([]); ax.axhline(40.5, color="k", lw=0.4); ax.axvline(40.5, color="k", lw=0.4)
    cax = fig.add_axes([0.962, 0.63, 0.008, 0.16]); fig.colorbar(im, cax=cax).set_label("correlation, rectified at 0", fontsize=7); cax.tick_params(labelsize=6.5)

    ax = fig.add_subplot(gs[1, 0]); bins = np.linspace(0, 1, 41)
    ax.hist(Rt[IU][inter], bins, histtype="step", color="k", lw=1.2, label="target")
    for k, ((n, _), c) in enumerate(zip(CANDIDATES, C)):
        e = np.maximum(c["fc_mean"][IU][inter], 0); ax.hist(e, bins, histtype="step", color=cols[k], lw=1.0, label=f"{names[k]} ({int(np.sum(e <= 0))} at 0)")
    ax.set_ylim(0, 260); ax.set_xlabel("interhemispheric edge correlation, rectified (1,681)", fontsize=7); ax.set_ylabel("count", fontsize=7.5); ax.tick_params(labelsize=6.5)
    ax.legend(fontsize=5.8, frameon=False); ax.set_title("Interhemispheric edge distributions", fontsize=8.5)
    for k, ((n, _), c) in enumerate(zip(CANDIDATES, C)):
        ax = fig.add_subplot(gs[1, k + 1]); ax.scatter(z[inter & ~homo], c["zbar_mean"][inter & ~homo], s=2, alpha=0.35, color=cols[k], edgecolors="none", label="non-homotopic")
        ax.scatter(z[homo], c["zbar_mean"][homo], s=10, color="k", marker="x", lw=0.6, label="homotopic (41)")
        lim = max(1.5, float(c["zbar_mean"][inter].max()) + 0.05); ax.plot([0, lim], [0, lim], color="gray", lw=0.6, ls="--")
        ax.set_xlim(0, 1.5); ax.set_ylim(0, lim); ax.set_xlabel("target z", fontsize=7.5); ax.set_ylabel("model z (window mean)", fontsize=7.5); ax.tick_params(labelsize=6.5)
        s_ = stats[names[k]]["inter"]; ax.set_title(f"{names[k]}\ninter cc {s_['pearson']:.3f}   z-RMSE {s_['rmse']:.3f}", fontsize=7.5); ax.legend(fontsize=5.5, frameon=False, loc="upper right")
    ax = fig.add_subplot(gs[1, 4]); xs = np.arange(3); wd = 0.2; keys = [("inter", "all interhemispheric"), ("nonhomo", "non-homotopic"), ("homotopic", "homotopic")]
    for k, nm in enumerate(names):
        ax.bar(xs + (k - (len(names) - 1) / 2) * wd, [stats[nm][kk]["pearson"] for kk, _ in keys], wd, color=cols[k])
    ax.plot(xs + 2 * wd, [sc[kk]["pearson"] for kk, _ in keys], "k_", ms=12, mew=1.5, label="SC against target")
    ax.set_xticks(xs); ax.set_xticklabels(["all inter", "non-\nhomotopic", "homotopic"], fontsize=6.3); ax.axhline(0, color="gray", lw=0.5); ax.set_ylabel("pattern cc", fontsize=7.5); ax.tick_params(labelsize=6.5)
    ax.legend(fontsize=5.8, frameon=False); ax.set_title("Pattern cc, interhemispheric classes", fontsize=8.5)

    rows = []
    for kk, lab_ in keys:
        rows.append([f"Pattern cc, {lab_} ({int((inter if kk == 'inter' else (homo if kk == 'homotopic' else inter & ~homo)).sum())} edges)", f"{sc[kk]['pearson']:.3f} (SC vs target)"] + [f"{stats[nm][kk]['pearson']:.3f}" for nm in names])
    rows.append(["Pattern cc, all interhemispheric, window 1 / 2", "–"] + [" / ".join(f"{x:.3f}" for x in stats[nm]["inter"]["pearson_w"]) for nm in names])
    rows.append(["Spearman of rectified z, all interhemispheric", "–"] + [f"{stats[nm]['inter']['spearman']:.3f}" for nm in names])
    for kk, lab_ in keys:
        rows.append([f"z-RMSE, {lab_}", "–"] + [f"{stats[nm][kk]['rmse']:.3f}" for nm in names])
    for kk, lab_ in keys:
        rows.append([f"Mean rectified r, {lab_}", f"{tgt[kk]:.3f}"] + [f"{stats[nm][kk]['mean_r']:.3f}" for nm in names])
    rows.append(["Model edges clipped to zero, all interhemispheric", "0 (zeroed upstream)"] + [f"{stats[nm]['inter']['frac_clipped']:.3f}" for nm in names])
    rows.append(["SC mean weight / overall mean: inter, non-homotopic, homotopic", f"{sc['inter']['mean']:.2f} / {sc['nonhomo']['mean']:.2f} / {sc['homotopic']['mean']:.2f}"] + [""] * len(names))
    rows.append(["SC zero-weight fraction: inter, non-homotopic, homotopic", f"{sc['inter']['zero']:.2f} / {sc['nonhomo']['zero']:.2f} / {sc['homotopic']['zero']:.2f}", f"{int(np.sum((w == 0) & homo))} of 41 homotopic pairs have no SC edge"] + [""] * (len(names) - 1))
    ax = fig.add_subplot(gs[2, :]); ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=["", "Target / SC"] + [n for n, _ in CANDIDATES], loc="upper center", cellLoc="center", colWidths=[0.30, 0.22, 0.24, 0.24])
    tb.auto_set_font_size(False); tb.set_fontsize(6.2); tb.scale(1, 0.86)
    for cidx in range(len(names) + 2):
        tb[(0, cidx)].set_height(tb[(1, 0)].get_height() * 1.9)
    for (r, cidx), cell in tb.get_celld().items():
        cell.set_linewidth(0.3)
        if r == 0:
            cell.set_text_props(weight="bold")
        if cidx == 0:
            cell.get_text().set_ha("left"); cell.PAD = 0.02
    fig.suptitle("Page 3: the complement of page 2. Intrahemispheric edges removed; statistics and plots on the interhemispheric edges only", fontsize=9.5, y=0.975)
    fig.text(0.04, 0.945, f"{int(inter.sum())} interhemispheric edges (41 nodes per hemisphere), of which 41 are homotopic pairs and {int((inter & ~homo).sum())} are not. Statistics on the edge subset, per window and averaged,\n"
             "in the target convention (rectified z). Scatters: dots are non-homotopic interhemispheric edges, crosses the 41 homotopic pairs. The SC panel shows its interhemispheric block only.",
             fontsize=7.2, color="0.25", va="top", linespacing=1.4)
    pdf.savefig(fig); fig.savefig(os.path.join(HERE, "best_two_interhemispheric.png"), dpi=170)
    return dict(candidates=stats, sc=sc, target=tgt)


MATCHED = [("α = 0.3, β/β_H = −1.5", "s3b_longpc_a0.3_b-1.5_ell0.45_ic1401_dt0.25ms", "s3b_longpcdelayv12_a0.3_b-1.5_ell0.45_ic1401_dt0.25ms", "v = 12 m/s")]


def page4(C, z, Rt, W, lab, pdf):
    """Fourth page (Kaiti's point 4, 19:13): the delay effect isolated. Each delayed candidate beside the saved zero-delay record at the same
    alpha, beta/beta_H, G and IC (block 12 no-delay plane), on the same edge classes."""
    import matplotlib.pyplot as plt
    from matplotlib import gridspec
    hemi = np.array(["L" if l.startswith("L") else "R" for l in lab]); base = [l[2:] if l[1] == "_" else l[1:] for l in lab]
    inter = hemi[IU[0]] != hemi[IU[1]]; intra = ~inter; homo = np.array([base[i] == base[j] and hemi[i] != hemi[j] for i, j in zip(*IU)])
    classes = [("all", np.ones(IU[0].size, bool)), ("intra", intra), ("inter", inter), ("homotopic", homo)]
    p0 = float(np.mean(C[0]["bold_power_median"]))

    def st(c, m):
        pe = [float(np.corrcoef(zz[m], z[m])[0, 1]) for zz in c["zws"]]; rm = [float(np.sqrt(np.mean((zz[m] - z[m]) ** 2))) for zz in c["zws"]]
        return dict(pearson=float(np.mean(pe)), rmse=float(np.mean(rm)), mean_r=float(np.mean([np.tanh(zz[m]).mean() for zz in c["zws"]])), clipped=float(np.mean([np.mean(zz[m] == 0) for zz in c["zws"]])))

    pairs = []
    for label, rid0, rid1, vlab in MATCHED:
        c0 = candidate(rid0, z, W); c1 = candidate(rid1, z, W)
        pairs.append(dict(label=label, vlab=vlab, no_delay=dict(id=rid0, stats={k: st(c0, m) for k, m in classes}, power=float(np.mean(c0["bold_power_median"]) / p0), c=c0),
                          delayed=dict(id=rid1, stats={k: st(c1, m) for k, m in classes}, power=float(np.mean(c1["bold_power_median"]) / p0), c=c1)))
    fig = plt.figure(figsize=(11.69, 8.27))
    gs = gridspec.GridSpec(3, 4, height_ratios=[0.8, 0.65, 1.35], hspace=0.55, wspace=0.3, left=0.04, right=0.955, top=0.80, bottom=0.005)
    Lidx = [i for i in range(82) if hemi[i] == "L"]; Ridx = [i for i in range(82) if hemi[i] == "R"]; order = Lidx + Ridx
    k = 0
    for pr in pairs:
        for side in ("no_delay", "delayed"):
            ax = fig.add_subplot(gs[0, k]); M = np.maximum(pr[side]["c"]["fc_mean"], 0)[np.ix_(order, order)]
            im = ax.imshow(M, cmap="Reds", vmin=0, vmax=1, interpolation="nearest"); ax.axhline(40.5, color="k", lw=0.4); ax.axvline(40.5, color="k", lw=0.4)
            ax.set_title(f"{pr['label']}\n{'no delay' if side == 'no_delay' else 'delays, ' + pr['vlab']}; all-edge cc {pr[side]['stats']['all']['pearson']:.3f}", fontsize=7.5); ax.set_xticks([]); ax.set_yticks([]); k += 1
    cax = fig.add_axes([0.962, 0.63, 0.008, 0.16]); fig.colorbar(im, cax=cax).set_label("correlation, rectified at 0", fontsize=7); cax.tick_params(labelsize=6.5)
    xs = np.arange(len(classes)); wd = 0.2
    for j, pr in enumerate(pairs):
        ax = fig.add_subplot(gs[1, 2 * j]); 
        ax.bar(xs - wd / 2, [pr["no_delay"]["stats"][kk]["pearson"] for kk, _ in classes], wd, color="0.55", label="no delay")
        ax.bar(xs + wd / 2, [pr["delayed"]["stats"][kk]["pearson"] for kk, _ in classes], wd, color="tab:green" if j == 0 else "tab:orange", label="delays, " + pr["vlab"])
        ax.set_xticks(xs); ax.set_xticklabels([kk for kk, _ in classes], fontsize=6.5); ax.axhline(0, color="gray", lw=0.5); ax.set_ylabel("pattern cc", fontsize=7.5); ax.tick_params(labelsize=6.5)
        ax.legend(fontsize=6, frameon=False); ax.set_title(f"{pr['label']}: pattern cc by edge class", fontsize=8)
        ax = fig.add_subplot(gs[1, 2 * j + 1])
        ax.bar(xs - wd / 2, [pr["no_delay"]["stats"][kk]["mean_r"] for kk, _ in classes], wd, color="0.55", label="no delay")
        ax.bar(xs + wd / 2, [pr["delayed"]["stats"][kk]["mean_r"] for kk, _ in classes], wd, color="tab:green" if j == 0 else "tab:orange", label="delays, " + pr["vlab"])
        ax.plot(xs, [np.tanh(z[m]).mean() for _, m in classes], "k_", ms=12, mew=1.5, label="target")
        ax.set_xticks(xs); ax.set_xticklabels([kk for kk, _ in classes], fontsize=6.5); ax.set_ylabel("mean rectified r", fontsize=7.5); ax.tick_params(labelsize=6.5)
        ax.legend(fontsize=6, frameon=False); ax.set_title(f"{pr['label']}: mean level by edge class", fontsize=8)
    rows = []
    for kk, _ in classes:
        rows.append([f"Pattern cc, {kk}"] + [f"{pr[side]['stats'][kk]['pearson']:.3f}" for pr in pairs for side in ("no_delay", "delayed")])
    for kk, _ in classes[:3]:
        rows.append([f"z-RMSE, {kk}"] + [f"{pr[side]['stats'][kk]['rmse']:.3f}" for pr in pairs for side in ("no_delay", "delayed")])
    for kk, _ in classes[1:]:
        rows.append([f"Mean rectified r, {kk} (target {np.tanh(z[dict(classes)[kk]]).mean():.3f})"] + [f"{pr[side]['stats'][kk]['mean_r']:.3f}" for pr in pairs for side in ("no_delay", "delayed")])
    rows.append(["Model edges clipped to zero, inter"] + [f"{pr[side]['stats']['inter']['clipped']:.3f}" for pr in pairs for side in ("no_delay", "delayed")])
    rows.append(["BOLD band power relative to the previous best fit"] + [f"{pr[side]['power']:.2f}" for pr in pairs for side in ("no_delay", "delayed")])
    rows.append(["Record"] + [pr[side]["id"].replace("_ell0.45_ic1401_dt0.25ms", "") for pr in pairs for side in ("no_delay", "delayed")])
    ax = fig.add_subplot(gs[2, :]); ax.axis("off")
    tb = ax.table(cellText=rows, colLabels=[""] + [f"{pr['label']}\n{'no delay' if side == 'no_delay' else 'delays, ' + pr['vlab']}" for pr in pairs for side in ("no_delay", "delayed")], loc="upper center", cellLoc="center", colWidths=[0.30, 0.17, 0.17, 0.17, 0.17])
    tb.auto_set_font_size(False); tb.set_fontsize(6.3); tb.scale(1, 0.86)
    for cidx in range(1 + 2 * len(pairs)):
        tb[(0, cidx)].set_height(tb[(1, 0)].get_height() * 1.9)
    for (r, cidx), cell in tb.get_celld().items():
        cell.set_linewidth(0.3)
        if r == 0:
            cell.set_text_props(weight="bold")
        if cidx == 0:
            cell.get_text().set_ha("left"); cell.PAD = 0.02
    fig.suptitle("Page 4: the delay effect isolated. The 12 m/s cell beside the saved zero-delay record at the same α, β/β_H, G = 324 and IC 1401", fontsize=9.5, y=0.975)
    fig.text(0.04, 0.945, "The two fits of pages 1–3 differ in α and β/β_H as well as in delay (Kaiti, 20 Oct 19:13), so their differences do not isolate the delay. The block-12 no-delay plane\n"
             "holds the matched zero-delay records; no new simulation. Same convention (rectified z), same edge classes; one realization per record; the 41-pair homotopic cc is descriptive.",
             fontsize=7.2, color="0.25", va="top", linespacing=1.4)
    pdf.savefig(fig); fig.savefig(os.path.join(HERE, "best_two_matched.png"), dpi=170)
    return [dict(label=pr["label"], velocity=pr["vlab"], no_delay=dict(id=pr["no_delay"]["id"], stats=pr["no_delay"]["stats"], power=pr["no_delay"]["power"]),
                 delayed=dict(id=pr["delayed"]["id"], stats=pr["delayed"]["stats"], power=pr["delayed"]["power"])) for pr in pairs]


def main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib import gridspec
    z = cal.load_target(); Zt = np.loadtxt(cal.TARGET, delimiter=","); Rt = np.tanh(Zt); np.fill_diagonal(Rt, 1.0)
    W = n82.load_sc82()[0]
    C = [candidate(rid, z, W) for _, rid in CANDIDATES]
    p0 = float(np.mean(C[0]["bold_power_median"]))
    sc_target = float(np.corrcoef(W[IU], z)[0, 1]); bl = cal.baselines(z)

    fig = plt.figure(figsize=(11.69, 8.27))
    gs = gridspec.GridSpec(3, 4, height_ratios=[1.0, 0.85, 0.95], hspace=0.45, wspace=0.25, left=0.04, right=0.955, top=0.81, bottom=0.015)
    mats = [("Empirical target (ENIGMA-HCP)\nr = tanh z, negatives zeroed per subject", Rt)] + [(name, np.maximum(c["fc_mean"], 0)) for (name, _), c in zip(CANDIDATES, C)]
    for k, (name, M) in enumerate(mats):
        ax = fig.add_subplot(gs[0, k]); im = ax.imshow(M, cmap="Reds", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(name, fontsize=8); ax.set_xticks([]); ax.set_yticks([])
        ax.axhline(13.5, color="k", lw=0.4); ax.axvline(13.5, color="k", lw=0.4)
        if k == 0:
            ax.text(-2, 7, "subcortical", rotation=90, va="center", ha="right", fontsize=6.5); ax.text(-2, 48, "cortical", rotation=90, va="center", ha="right", fontsize=6.5)
    cax = fig.add_axes([0.962, 0.61, 0.008, 0.20]); fig.colorbar(im, cax=cax).set_label("correlation, rectified at 0", fontsize=7); cax.tick_params(labelsize=6.5)

    ax = fig.add_subplot(gs[1, 0]); bins = np.linspace(0, 1, 51)
    ax.hist(Rt[IU], bins, histtype="step", color="k", lw=1.2, label="target")
    for (name, _), c, col in zip(CANDIDATES, C, ["tab:blue", "tab:green", "tab:orange"]):
        ax.hist(np.maximum(c["fc_mean"][IU], 0), bins, histtype="step", color=col, lw=1.0, label=f"{name.split(chr(10))[0]} ({int(np.sum(c['fc_mean'][IU] <= 0))} edges at 0)")
    ax.set_xlabel("edge correlation, rectified at 0 (3,321 pairs)", fontsize=7.5); ax.set_ylabel("count", fontsize=7.5)
    ax.legend(fontsize=6.5, frameon=False); ax.tick_params(labelsize=6.5); ax.set_title("Edge distributions (target convention)", fontsize=8.5)
    ax.set_ylim(0, 420)
    for k, ((name, _), c, col) in enumerate(zip(CANDIDATES, C, ["tab:blue", "tab:green", "tab:orange"])):
        ax = fig.add_subplot(gs[1, k + 1]); ax.scatter(z, c["zbar_mean"], s=2, alpha=0.35, color=col, edgecolors="none")
        lim = max(1.5, float(c["zbar_mean"].max()) + 0.05); ax.plot([0, lim], [0, lim], color="gray", lw=0.6, ls="--")
        ax.set_xlim(0, 1.5); ax.set_ylim(0, lim); ax.set_xlabel("target z", fontsize=7.5); ax.set_ylabel("model z (rectified, window mean)", fontsize=7.5); ax.tick_params(labelsize=6.5)
        e = c["ensemble"]; ax.set_title(f"cc {e['mean_z_pearson']:.3f}   z-RMSE {e['mean_z_rmse']:.3f}", fontsize=8.5)

    rows = [("Pattern cc, window 1 / 2 / mean", lambda c: f"{c['windows'][0]['z_pearson']:.3f} / {c['windows'][1]['z_pearson']:.3f} / {c['ensemble']['mean_z_pearson']:.3f}"),
            ("z-RMSE, window 1 / 2 / mean", lambda c: f"{c['windows'][0]['z_rmse']:.3f} / {c['windows'][1]['z_rmse']:.3f} / {c['ensemble']['mean_z_rmse']:.3f}"),
            ("Spearman of rectified z, window mean", lambda c: f"{np.mean([w['z_spearman'] for w in c['windows']]):.3f}"),
            ("Mean rectified r, window 1 / 2", lambda c: " / ".join(f"{np.mean(np.maximum(F[IU], 0)):.3f}" for F in c["fcs"])),
            ("Model edges clipped to zero, window 1 / 2", lambda c: f"{c['windows'][0]['neg_fraction']:.3f} / {c['windows'][1]['neg_fraction']:.3f}"),
            ("BOLD band power, median, rel. previous best", lambda c: f"{np.mean(c['bold_power_median']) / p0:.2f}  ({np.mean(c['bold_power_median']):.2e})"),
            ("FC–SC Pearson (rectified z against SC)", lambda c: f"{np.mean([w['fc_sc_pearson'] for w in c['windows']]):.3f}"),
            ("Flagged (constant-output) nodes", lambda c: f"{c['windows'][0]['flagged_nodes']} / {c['windows'][1]['flagged_nodes']}"),
            ("Two-IC production score, cc / z-RMSE", lambda c: {"s3b_long_a1_b-1.5_ell0.45_ic1401_dt0.25ms": "0.202 / 0.231", "s3b_longpcdelayv12_a0.3_b-1.5_ell0.45_ic1401_dt0.25ms": "0.206 / 0.207"}[c["id"]]),
            ("Realizations (IC 1401 shown; second IC)", lambda c: {"s3b_long_a1_b-1.5_ell0.45_ic1401_dt0.25ms": "IC 1402: two-IC 0.202 / 0.231", "s3b_longpcdelayv10_a0.1_b0_ell0.45_ic1401_dt0.25ms": "IC 1402: 0.133 / 0.231", "s3b_longpcdelayv12_a0.3_b-1.5_ell0.45_ic1401_dt0.25ms": "IC 1402: 0.187 / 0.216"}[c["id"]])]
    tgt = ["–", "–", "–", f"{np.mean(Rt[IU]):.3f}", "0 (zeroed upstream)", "–", f"{sc_target:.3f}", "–", "group FC"]
    cells = [[lab, t] + [f(c) for c in C] for (lab, f), t in zip(rows, tgt)]
    ax = fig.add_subplot(gs[2, :]); ax.axis("off")
    tb = ax.table(cellText=cells, colLabels=["", "Target"] + [n.replace(chr(10), ": ") for n, _ in CANDIDATES], loc="upper center", cellLoc="center", colWidths=[0.28, 0.14, 0.29, 0.29])
    tb.auto_set_font_size(False); tb.set_fontsize(7.0); tb.scale(1, 1.05)
    for (r, cidx), cell in tb.get_celld().items():
        cell.set_linewidth(0.3)
        if r == 0:
            cell.set_text_props(weight="bold")
        if cidx == 0:
            cell.get_text().set_ha("left"); cell.PAD = 0.02
    fig.suptitle("TN0486 R1 (21 Oct 2026): BOLD FC of the two best fits (G = 324, IC 1401 shown, T = 2100 s; windows [100, 1100) and [1100, 2100) s) beside the empirical target", fontsize=9.5, y=0.975)
    fig.text(0.04, 0.94, f"References: SC–target cc {sc_target:.3f}; constant-mean z-RMSE {bl['mean_only_rmse']:.3f}. Score convention: edges rectified at 0, Fisher z, Pearson against the "
             "target z per window, averaged over the two windows.\nThe ENIGMA normative FC sets negative connections to zero per subject before the Fisher z and the group average, so the target has no negative edges.\n"
             "Every panel and row is in that convention: matrices, histograms and scatters show rectified edges, the mean of the two windows.\nBest of each readout after 14 blocks: the previous best fit (highest two-IC cc without delays) and the 12 m/s cell (lowest z-RMSE; replicates at IC 1402, 0.187 / 0.216).\nTwo-IC production scores: 0.202 / 0.231 against 0.206 / 0.207; SC 0.263 and mean-only 0.192, neither reached.", fontsize=7.2, color="0.25", va="top", linespacing=1.4)
    from matplotlib.backends.backend_pdf import PdfPages
    pdf = PdfPages(os.path.join(HERE, "best_two.pdf")); pdf.savefig(fig); fig.savefig(os.path.join(HERE, "best_two.png"), dpi=170)
    lab = open(cal.TARGET_LABELS).read().strip().split(","); p2 = page2(C, z, Rt, W, lab=lab, pdf=pdf); p3 = page3(C, z, Rt, W, lab=lab, pdf=pdf); p4 = page4(C, z, Rt, W, lab=lab, pdf=pdf); pdf.close()
    json.dump(dict(generated=time.strftime("%Y-%m-%d %H:%M:%S %Z"), sc_target=sc_target, baselines=bl, target_mean_r=float(np.mean(Rt[IU])), target_mean_z=float(np.mean(z)),
                   candidates=[dict(name=n, id=c["id"], path=c["path"], windows=c["windows"], ensemble=c["ensemble"], bold_power_median=c["bold_power_median"], power_rel_center=float(np.mean(c["bold_power_median"]) / p0))
                               for (n, _), c in zip(CANDIDATES, C)], hemispheres=p2, interhemispheric=p3, matched=p4), open(os.path.join(HERE, "best_two.json"), "w"), indent=1)
    for (n, _), c in zip(CANDIDATES, C):
        print(n.replace("\n", " | "), f"cc {c['ensemble']['mean_z_pearson']:.4f} rmse {c['ensemble']['mean_z_rmse']:.4f}")


if __name__ == "__main__":
    main()
