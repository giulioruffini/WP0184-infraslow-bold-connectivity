"""Proposed paper Figure 4: direct comparison of the PING branches from accepted saved data only (Kaiti's handoff of
October 23, 21:42, base 5b7018e; specification review/2026-10-23/PAPER_STRUCTURE.md). No trajectory is integrated.

Primary comparison: two realizations per branch (noise-free PING+ initial conditions 1401 and 1402 from block N, the
bitwise replay of the complementary-block natives; noise-driven PING- seeds 4101 and 4102 from block M), signed
0.01-0.1-Hz BOLD FC on all 3,321 edges from the archived 0.5-ms-cadence Hann band coefficients, windows [1000, 2000)
and [2000, 3000) s reported separately, FC means taken over FC matrices (never covariances), empirical scores by the
fitting-target convention (rectify, cap, Fisher-transform each record, average, Pearson against the target). The
six-seed PING- sensitivity (seeds 4101, 4102, 4201-4204) is a separate panel row. Every statistic is recomputed from
the archives and compared with the audited notes/2026-10-23_kaiti_synthesis/ping_branch_comparison.json and
ping_sampling_readout.json (tolerance 1e-9).

Writes figure4_branches.pdf/.png, figure4_branches_data.csv, figure4_branches_sources.json, figcheck.json,
caption.md and caption.tex next to this file."""
import csv, hashlib, itertools, json, os, sys, tempfile
os.environ.setdefault("MPLCONFIGDIR", os.path.join(tempfile.gettempdir(), "tn0486-mpl-klaus"))
for v in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); N = os.path.join(ROOT, "notes")
sys.path.insert(0, os.path.join(ROOT, "manuscript", "code", "ping"))
import r1_stage3 as s3, network82_calib as cal
sys.path.insert(0, os.path.expanduser("~/.claude/skills/figcheck/scripts")); import overlap

NAME = "figure4_branches"; WIDTH = 180 / 25.4; TOL = 1e-9
INK = "#253844"; PLUS, MINUS, CROSS = "#B45926", "#227AA1", "#4F5B63"
GROUPS = {"plus": ("2026-10-22_klaus_natc", "s3b_q2nnative_a1_b-1.5_ell0.45_ic{r}_dt0.25ms", (1401, 1402)),
          "minus": ("2026-10-22_klaus_noisyf", "s3b_q2mnative_a1_b0.5_ell0.6_c100_seed{r}_dt0.25ms", (4101, 4102)),
          "minus_new": ("2026-10-23_klaus_noiseens", "s3b_q2enative_a1_b0.5_ell0.6_c100_seed{r}_dt0.25ms", (4201, 4202, 4203, 4204))}
SIX = (4101, 4102, 4201, 4202, 4203, 4204); WINS = (1, 2); IX = np.triu_indices(82, 1)
AUDITED = dict(branch=os.path.join(N, "2026-10-23_kaiti_synthesis", "ping_branch_comparison.json"), sampling=os.path.join(N, "2026-10-23_kaiti_synthesis", "ping_sampling_readout.json"))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def corr(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def fc_matrix(A):
    """Signed FC from the complex band coefficients of one window: Re(A A^H) normalized by its diagonal."""
    C = (A @ A.conj().T).real; d = np.diag(C)
    assert np.all(np.isfinite(C)) and np.all(d > 0)
    F = C / np.sqrt(d[:, None] * d[None, :]); assert np.max(np.abs(F[IX])) < 1 + 1e-10
    return F


# ---------------------------------------------------------------- shared benchmarks ---------------------------------------
S = s3.setup(); W = np.asarray(S["net"]["W"]); labels = list(S["net"]["labels"]); sc_prov = dict(S["net"]["prov"]); W_sha = s3.sha_arr(W)
assert W.shape == (82, 82) and np.allclose(W, W.T) and np.all(np.diag(W) == 0) and abs(np.max(np.abs(np.linalg.eigvalsh(W))) - 1) < 1e-9
sc = W[IX]
target = cal.load_target(); Z = np.loadtxt(cal.TARGET, delimiter=","); assert np.array_equal(Z[IX], target) and sha(cal.TARGET) == cal.TARGET_SHA
target_facts = dict(edges=int(target.size), min=float(target.min()), max=float(target.max()), mean=float(target.mean()), zero_edges=int(np.sum(target == 0)),
                    subcortical_block_populated=int(np.count_nonzero(np.triu(Z[68:, 68:], 1))), subcortical_block_edges=91, diagonal_unique=[float(x) for x in np.unique(np.diag(Z))])

# ---------------------------------------------------------------- records ----------------------------------------------------
sources = dict(records={}, sc=dict(W_sha256_normalized=W_sha, **sc_prov, spectral_radius_after_normalization=float(np.max(np.abs(np.linalg.eigvalsh(W)))), labels_first=labels[:2], labels_last=labels[-2:]),
               target=dict(path=os.path.relpath(cal.TARGET, ROOT), sha256=cal.TARGET_SHA, labels_path=os.path.relpath(cal.TARGET_LABELS, ROOT), labels_sha256=sha(cal.TARGET_LABELS), facts=target_facts),
               audited={k: dict(path=os.path.relpath(p, ROOT), sha256=sha(p)) for k, p in AUDITED.items()}, generator_sha256=sha(os.path.abspath(__file__)))
FC, E, ZT = {}, {}, {}
for g, (folder, pat, ids) in GROUPS.items():
    for r in ids:
        cid = pat.format(r=r); base = os.path.join(N, folder)
        case = json.load(open(os.path.join(base, "cases", cid + ".json"))); res = json.load(open(os.path.join(base, "results", cid + ".json")))
        ap = os.path.join(base, "records", cid + ".npz"); digest = sha(ap)
        assert digest == res["npz_sha256"], cid
        assert case["W_sha"] == W_sha, (cid, "SC pin")
        assert [list(map(float, w)) for w in case["onset"]["windows_abs"]] == [[1000.0, 2000.0], [2000.0, 3000.0]], cid
        with np.load(ap) as a:
            coef = a["coef"][:, :, 0]; flags = a["flag"][:, :, 0]; comp = a["bold_component_coef"]
            assert not flags.any(), cid
            closure = float(np.linalg.norm(comp.sum(0) - coef[2]) / np.linalg.norm(coef[2])); assert closure < 1e-9, (cid, closure)
            extra = {}
            if g == "plus":
                op = os.path.join(N, "2026-10-22_klaus_comp", "records", cid.replace("q2n", "q2c") + ".npz")
                with np.load(op) as old:
                    assert np.array_equal(old["coef"][:, :, 0], coef), cid
                extra = dict(complementary_native_replay=dict(path=os.path.relpath(op, ROOT), sha256=sha(op), primary_coef_bitwise_equal=True))
        sources["records"][cid] = dict(group=g, realization=r, case=os.path.relpath(os.path.join(base, "cases", cid + ".json"), ROOT), result=os.path.relpath(os.path.join(base, "results", cid + ".json"), ROOT),
                                       archive=os.path.relpath(ap, ROOT), npz_sha256=digest, release=res.get("release", case.get("release")), status=res["status"], component_closure=closure,
                                       parameters=dict(alpha=case["alpha"], beta_over_H=case["beta_over_H"], beta=case["beta"], ell=case["ell"], G=case["G"], I=case["I"], m=case["m"], m_provenance=case["m_provenance"],
                                                       dt=case["dt"], windows_abs=case["onset"]["windows_abs"], norm_abs=case["onset"]["norm_abs"], t_retain0=case["onset"]["t_retain0"], t_total=case["onset"]["t_total"],
                                                       noise=case.get("noise"), observation=case.get("observation"), mu=case.get("mu"), ic=case.get("ic"), seed=case.get("seed")), **extra)
        for w in WINS:
            F = fc_matrix(coef[2, w - 1]); FC[g, r, w] = F; E[g, r, w] = F[IX]; ZT[g, r, w] = cal.target_transform(F[IX])[0]
MINUS_ALL = {**{r: "minus" for r in GROUPS["minus"][2]}, **{r: "minus_new" for r in GROUPS["minus_new"][2]}}


def edges(g, r, w):
    return E[g, r, w] if g != "six" else E[MINUS_ALL[r], r, w]


def ztr(g, r, w):
    return ZT[g, r, w] if g != "six" else ZT[MINUS_ALL[r], r, w]


# ---------------------------------------------------------------- statistics -------------------------------------------------
rows = []


def add(panel, statistic, branch, realizations, window, value, note=""):
    rows.append(dict(panel=panel, statistic=statistic, branch=branch, realizations=realizations, window=window, value=float(value), note=note)); return float(value)


ST = dict(individual={}, mean={}, cross={}, cross_individual={}, within={}, window_pair={}, six={}, six_summary={}, six_cross={}, disjoint={})
for g in ("plus", "minus"):
    ids = GROUPS[g][2]
    for w in WINS:
        for r in ids:
            ST["individual"][g, r, w] = dict(r_sc=add("f", "FC-SC r, single record", g, str(r), w, corr(E[g, r, w], sc)),
                                             emp_r=add("g", "empirical pattern r, single record", g, str(r), w, corr(ZT[g, r, w], target)),
                                             emp_rmse=add("g", "empirical Fisher-z RMSE, single record", g, str(r), w, rmse(ZT[g, r, w], target)))
        M = np.mean([E[g, r, w] for r in ids], 0); zm = np.mean([ZT[g, r, w] for r in ids], 0)
        ST["mean"][g, w] = dict(edges=M, r_sc=add("f", "FC-SC r, two-realization mean FC", g, "+".join(map(str, ids)), w, corr(M, sc)),
                                emp_r=add("g", "empirical pattern r, two-realization", g, "+".join(map(str, ids)), w, corr(zm, target)),
                                emp_rmse=add("g", "empirical Fisher-z RMSE, two-realization", g, "+".join(map(str, ids)), w, rmse(zm, target)),
                                mean_fc=add("c/d", "mean FC edge value, two-realization mean", g, "+".join(map(str, ids)), w, M.mean()))
        ST["within"][g, w] = add("e", "FC r between the two realizations", g, "+".join(map(str, ids)), w, corr(E[g, ids[0], w], E[g, ids[1], w]))
    for r in ids:
        ST["window_pair"][g, r] = add("e", "FC r between windows 1 and 2 of one record", g, str(r), "1 vs 2", corr(E[g, r, 1], E[g, r, 2]))
for w in WINS:
    ST["cross"][w] = dict(r=add("e", "FC r between branch two-realization means", "plus vs minus", "1401+1402 vs 4101+4102", w, corr(ST["mean"]["plus", w]["edges"], ST["mean"]["minus", w]["edges"])),
                          rmse=add("e", "signed-FC RMSE between branch two-realization means", "plus vs minus", "1401+1402 vs 4101+4102", w, rmse(ST["mean"]["plus", w]["edges"], ST["mean"]["minus", w]["edges"])))
    for p, m in itertools.product(GROUPS["plus"][2], GROUPS["minus"][2]):
        ST["cross_individual"][p, m, w] = add("e", "FC r between single records across branches", "plus vs minus", f"{p} vs {m}", w, corr(E["plus", p, w], E["minus", m, w]))
# six-seed sensitivity (all subsets; medians and ranges are descriptive, subsets overlap)
six_means = {}
for w in WINS:
    for n in range(1, 7):
        vals = []
        for ss in itertools.combinations(SIX, n):
            M = np.mean([edges("six", r, w) for r in ss], 0); zm = np.mean([ztr("six", r, w) for r in ss], 0); six_means[w, ss] = M
            vals.append(dict(seeds=ss, r_sc=corr(M, sc), emp_r=corr(zm, target), emp_rmse=rmse(zm, target)))
        ST["six"][w, n] = vals
        ST["six_summary"][w, n] = {k: dict(median=float(np.median([v[k] for v in vals])), min=float(min(v[k] for v in vals)), max=float(max(v[k] for v in vals)), n_subsets=len(vals)) for k in ("r_sc", "emp_r", "emp_rmse")}
        for k in ("r_sc", "emp_r"):
            for q in ("median", "min", "max"):
                add("h" if k == "r_sc" else "i", f"{'FC-SC r' if k == 'r_sc' else 'empirical pattern r'} of subset-mean FC, {q} over subsets", "minus six-seed", f"n={n}", w, ST["six_summary"][w, n][k][q], f"{len(vals)} subsets")
        if n <= 3:
            dd = []
            for aa in itertools.combinations(SIX, n):
                for bb in itertools.combinations([x for x in SIX if x not in aa], n):
                    if aa < bb:
                        dd.append(corr(six_means[w, aa], six_means[w, bb]))
            ST["disjoint"][w, n] = add("caption", "FC r between disjoint subset means, median", "minus six-seed", f"n={n}", w, np.median(dd), f"{len(dd)} disjoint pairs")
    ST["six_cross"][w] = add("caption", "FC r, PING+ two-IC mean vs PING- six-seed mean", "plus vs minus six-seed", "1401+1402 vs six", w, corr(ST["mean"]["plus", w]["edges"], six_means[w, SIX]))
    pair = next(v for v in ST["six"][w, 2] if v["seeds"] == (4101, 4102)); assert abs(pair["r_sc"] - ST["mean"]["minus", w]["r_sc"]) < 1e-12 and abs(pair["emp_r"] - ST["mean"]["minus", w]["emp_r"]) < 1e-12

# ---------------------------------------------------------------- cross-check against the audited JSONs ---------------------
B = json.load(open(AUDITED["branch"])); A = json.load(open(AUDITED["sampling"])); checks = []


def chk(label, mine, theirs):
    checks.append(dict(statistic=label, recomputed=float(mine), audited=float(theirs), abs_diff=abs(float(mine) - float(theirs))))


for e in B["ensembles"]:
    if e["observable"] == "BOLD" and e["group"] in ("plus", "minus_original"):
        g = "plus" if e["group"] == "plus" else "minus"; m = ST["mean"][g, e["window"]]
        chk(f"ensemble r_sc {g} w{e['window']}", m["r_sc"], e["r_sc"]); chk(f"ensemble emp_r {g} w{e['window']}", m["emp_r"], e["empirical_z_r"]); chk(f"ensemble emp_rmse {g} w{e['window']}", m["emp_rmse"], e["empirical_z_rmse"])
for e in B["cross"]:
    if e["observable"] == "BOLD" and e["minus"] == "minus_original":
        if e["kind"] == "all_record_means":
            chk(f"cross means r w{e['window']}", ST["cross"][e["window"]]["r"], e["r"]); chk(f"cross means rmse w{e['window']}", ST["cross"][e["window"]]["rmse"], e["rmse"])
        elif e["kind"] == "individual":
            chk(f"cross individual {e['plus_id']}x{e['minus_id']} w{e['window']}", ST["cross_individual"][e["plus_id"], e["minus_id"], e["window"]], e["r"])
for e in B["within"]:
    if e["observable"] == "BOLD" and e["group"] in ("plus", "minus_original"):
        chk(f"within {e['group']} w{e['window']}", ST["within"]["plus" if e["group"] == "plus" else "minus", e["window"]], e["r"])
for e in B["window_repeatability"]:
    if e["observable"] == "BOLD" and e["group"] in ("plus", "minus_original"):
        chk(f"window pair {e['group']} {e['realization']}", ST["window_pair"]["plus" if e["group"] == "plus" else "minus", e["realization"]], e["r"])
for e in B["individual"]:
    if e["observable"] == "BOLD" and e["group"] in ("plus", "minus_original"):
        i = ST["individual"]["plus" if e["group"] == "plus" else "minus", e["realization"], e["window"]]
        chk(f"individual r_sc {e['group']} {e['realization']} w{e['window']}", i["r_sc"], e["r_sc"]); chk(f"individual emp_r {e['group']} {e['realization']} w{e['window']}", i["emp_r"], e["empirical_z_r"])
for e in A["summary"]:
    if e["group"] == "minus" and e["weight"] == 1.0:
        for k, kk in (("r_sc", "r_sc"), ("empirical_z_r", "emp_r")):
            for q in ("median", "min", "max"):
                chk(f"six n={e['n']} {kk} {q} w{e['window']}", ST["six_summary"][e["window"], e["n"]][kk][q], e[k][q])
        if e["disjoint_r"]:
            chk(f"six disjoint n={e['n']} median w{e['window']}", ST["disjoint"][e["window"], e["n"]], e["disjoint_r"]["median"])
for e in A["cross"]:
    if e["weight"] == 1.0:
        chk(f"plus vs six-seed r w{e['window']}", ST["six_cross"][e["window"]], e["r"])
assert all(c["abs_diff"] < TOL for c in checks), max(checks, key=lambda c: c["abs_diff"])
sources["cross_check"] = dict(n_statistics=len(checks), max_abs_diff=max(c["abs_diff"] for c in checks), tolerance=TOL, entries=checks)

# ---------------------------------------------------------------- figure -----------------------------------------------------
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5,
                     "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#75828A", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "savefig.dpi": 220})
PP, PM = "$\\mathrm{PING}^{+}$", "$\\mathrm{PING}^{-}$"
fig = plt.figure(figsize=(WIDTH, 162 / 25.4), layout="constrained"); sub = fig.subfigures(3, 1, height_ratios=[0.86, 1.0, 1.0], hspace=0.03)


def panel(ax, letter, title=None):
    ax.set_title(letter, loc="left", weight="bold", pad=8)
    if title:
        ax.set_title(title, loc="center", pad=8)


def matrix(ax, M, cmap, vmin, vmax, letter, title):
    M = np.array(M, float); np.fill_diagonal(M, np.nan); cm = plt.get_cmap(cmap).copy(); cm.set_bad("white")
    im = ax.imshow(M, cmap=cm, vmin=vmin, vmax=vmax, interpolation="nearest", aspect="equal")
    for b in (33.5, 67.5):
        ax.axhline(b, color="#75828A", lw=0.5); ax.axvline(b, color="#75828A", lw=0.5)
    ax.set_xticks([16.5, 50.5, 74.5]); ax.set_xticklabels(["L", "R", "sub"]); ax.set_yticks([16.5, 50.5, 74.5]); ax.set_yticklabels(["L", "R", "sub"])
    ax.tick_params(length=0, pad=2)
    for s in ax.spines.values():
        s.set_visible(True)
    ax.set_title(letter, loc="left", weight="bold", pad=8); ax.set_title(title, loc="right", pad=8); return im


ax = sub[0].subplots(1, 4)
vlim = float(np.ceil(max(np.max(np.abs(ST["mean"][g, w]["edges"])) for g in ("plus", "minus") for w in WINS) * 20) / 20)
im_sc = matrix(ax[0], W, "Greys", 0, float(W.max()), "a", "SC"); im_t = matrix(ax[1], Z, "Purples", 0, float(Z.max()), "b", "Empirical FC")
FCp = np.mean([FC["plus", r, 1] for r in GROUPS["plus"][2]], 0); FCm = np.mean([FC["minus", r, 1] for r in GROUPS["minus"][2]], 0)
assert np.allclose(FCp[IX], ST["mean"]["plus", 1]["edges"]) and np.allclose(FCm[IX], ST["mean"]["minus", 1]["edges"])
im_p = matrix(ax[2], FCp, "RdBu_r", -vlim, vlim, "c", PP + " FC"); im_m = matrix(ax[3], FCm, "RdBu_r", -vlim, vlim, "d", PM + " FC")
cb = sub[0].colorbar(im_sc, ax=ax[0], fraction=0.05, pad=0.03, shrink=0.72); cb.set_label("SC weight", labelpad=2); cb.ax.tick_params(labelsize=8.5); cb.set_ticks([0, 0.025, 0.05])
cb = sub[0].colorbar(im_t, ax=ax[1], fraction=0.05, pad=0.03, shrink=0.72); cb.set_label("Fisher $z$", labelpad=2); cb.ax.tick_params(labelsize=8.5); cb.set_ticks([0, 0.5, 1.0])
cb = sub[0].colorbar(im_m, ax=[ax[2], ax[3]], fraction=0.035, pad=0.03, shrink=0.55); cb.set_label("signed FC, window 1", labelpad=2); cb.ax.tick_params(labelsize=8.5); cb.set_ticks([-0.6, -0.3, 0, 0.3, 0.6])


def wpair(ax, x, v1, v2, color, filled=True, size=26, dx=0.10, line=True):
    """Window-1 values as circles (left), window-2 values as triangles (right); a thin line spans all values."""
    v1, v2 = np.atleast_1d(np.asarray(v1, float)), np.atleast_1d(np.asarray(v2, float)); allv = np.concatenate([v1, v2])
    if line and allv.size > 1:
        ax.plot([x, x], [allv.min(), allv.max()], color=color, lw=0.8, zorder=2)
    for vals, dxx, mk in ((v1, -dx, "o"), (v2, dx, "^")):
        xs = np.full(vals.size, x + dxx) + (np.linspace(-0.035, 0.035, vals.size) if vals.size > 1 else 0.0)
        ax.scatter(xs, vals, marker=mk, s=size, facecolor=(color if filled else "white"), edgecolor=color, lw=0.9, zorder=(4 if filled else 3))


ax_e, ax_f, ax_g = sub[1].subplots(1, 3, width_ratios=[1.3, 1, 1])
# e: pattern similarity between and within branches
wpair(ax_e, 0, ST["cross"][1]["r"], ST["cross"][2]["r"], CROSS, size=34)
wpair(ax_e, 0, [ST["cross_individual"][p, m, 1] for p in GROUPS["plus"][2] for m in GROUPS["minus"][2]], [ST["cross_individual"][p, m, 2] for p in GROUPS["plus"][2] for m in GROUPS["minus"][2]], CROSS, filled=False, size=14, dx=0.26, line=False)
for x, g, col in ((1, "plus", PLUS), (2, "minus", MINUS)):
    wpair(ax_e, x, ST["within"][g, 1], ST["within"][g, 2], col, size=34)
    vals = [ST["window_pair"][g, r] for r in GROUPS[g][2]]
    ax_e.scatter(np.full(2, x + 0.32) + np.array([-0.03, 0.03]), vals, marker="D", s=22, facecolor=col, edgecolor=col, lw=0.9, zorder=4); ax_e.plot([x + 0.32] * 2, [min(vals), max(vals)], color=col, lw=0.8, zorder=2)
ax_e.axhline(0, color="#B5BFC4", lw=0.8, zorder=1); ax_e.set_xticks([0, 1, 2]); ax_e.set_xticklabels(["between\nbranches", PP + "\nwithin", PM + "\nwithin"]); ax_e.set_xlim(-0.55, 2.65)
ax_e.set_ylim(-0.02, 0.8); ax_e.set_yticks([0, 0.2, 0.4, 0.6, 0.8]); ax_e.set_ylabel("FC pattern correlation"); panel(ax_e, "e", "Pattern similarity")
# f, g: SC alignment and empirical correspondence
for axx, key, ylab, title, lo, hi, ticks in ((ax_f, "r_sc", "Signed FC–SC correlation", "SC alignment", 0.2, 0.65, [0.2, 0.3, 0.4, 0.5, 0.6]), (ax_g, "emp_r", "Empirical pattern correlation", "Fitting-target transform", 0.0, 0.25, [0, 0.05, 0.1, 0.15, 0.2, 0.25])):
    for x, g, col in ((0, "plus", PLUS), (1, "minus", MINUS)):
        wpair(axx, x, ST["mean"][g, 1][key], ST["mean"][g, 2][key], col, size=34)
        wpair(axx, x, [ST["individual"][g, r, 1][key] for r in GROUPS[g][2]], [ST["individual"][g, r, 2][key] for r in GROUPS[g][2]], col, filled=False, size=14, dx=0.26, line=False)
    axx.set_xticks([0, 1]); axx.set_xticklabels([PP + "\n(2 ICs)", PM + "\n(2 seeds)"]); axx.set_xlim(-0.55, 1.55); axx.set_ylim(lo, hi); axx.set_yticks(ticks); axx.set_ylabel(ylab)
    if lo <= 0:
        axx.axhline(0, color="#B5BFC4", lw=0.8, zorder=1)
panel(ax_f, "f", "SC alignment"); panel(ax_g, "g", "Empirical score")
sub[1].legend(handles=[Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, label="window 1"), Line2D([], [], marker="^", ls="", mfc=INK, mec=INK, label="window 2"),
                       Line2D([], [], marker="o", ls="", mfc=INK, mec=INK, ms=7, label="two-realization statistic (filled)"), Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=5, label="single records (hollow)"),
                       Line2D([], [], marker="D", ls="", mfc=INK, mec=INK, ms=5, label="window 1 vs window 2 of one record")],
              loc="outside lower center", ncol=3, frameon=False, columnspacing=1.2, handletextpad=0.4)
# h, i: six-seed sensitivity
ax_h, ax_i = sub[2].subplots(1, 2)
for axx, key, ylab, title, lo, hi in ((ax_h, "r_sc", "Signed FC–SC correlation", PM + " six seeds: SC alignment", 0.25, 0.65), (ax_i, "emp_r", "Empirical pattern correlation", PM + " six seeds: empirical correspondence", 0.0, 0.23)):
    for w, mk, dx in ((1, "o", -0.09), (2, "^", 0.09)):
        ns = list(range(1, 7)); med = [ST["six_summary"][w, n][key]["median"] for n in ns]
        err = np.array([[ST["six_summary"][w, n][key]["median"] - ST["six_summary"][w, n][key]["min"] for n in ns], [ST["six_summary"][w, n][key]["max"] - ST["six_summary"][w, n][key]["median"] for n in ns]])
        axx.errorbar(np.array(ns) + dx, med, yerr=err, color=MINUS, lw=0.9, marker=mk, ms=4.5, capsize=2, zorder=3)
        axx.axhline(ST["mean"]["plus", w][key], color=PLUS, lw=1.0, ls=("--" if w == 1 else ":"), zorder=2)
        axx.scatter([2 + dx], [ST["mean"]["minus", w][key]], marker=mk, s=40, facecolor="white", edgecolor=INK, lw=1.0, zorder=5)
    axx.set_xticks(range(1, 7)); axx.set_xlim(0.6, 6.4); axx.set_ylim(lo, hi); axx.set_xlabel("Noise realizations averaged"); axx.set_ylabel(ylab)
    if lo <= 0:
        axx.axhline(0, color="#B5BFC4", lw=0.8, zorder=1)
panel(ax_h, "h", "Six seeds: SC alignment"); panel(ax_i, "i", "Six seeds: empirical score")
sub[2].legend(handles=[Line2D([], [], color=MINUS, marker="o", ms=4.5, lw=0.9, label=PM + " subsets, window 1 (median, range)"), Line2D([], [], color=MINUS, marker="^", ms=4.5, lw=0.9, label=PM + " subsets, window 2"),
                       Line2D([], [], color=PLUS, ls="--", label=PP + " two ICs, window 1"), Line2D([], [], color=PLUS, ls=":", label=PP + " two ICs, window 2"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec=INK, ms=6, label="seeds 4101 + 4102 (panels c–g)")],
              loc="outside lower center", ncol=3, frameon=False, columnspacing=1.2, handletextpad=0.4)
fig.canvas.draw()
findings = overlap.check(fig, name=NAME, placed_frac=1.0, min_pt=8.0, textwidth_in=WIDTH, check_clipping=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, f"{NAME}.{ext}"))
json.dump(dict(findings=findings, width_mm=180, height_mm=fig.get_figheight() * 25.4, min_pt=8.0, placed_frac=1.0, fc_color_limit=vlim), open(os.path.join(HERE, "figcheck.json"), "w"), indent=1)

# ---------------------------------------------------------------- data table, sources, caption -------------------------------
with open(os.path.join(HERE, f"{NAME}_data.csv"), "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
summary = dict(cross_means={w: ST["cross"][w] for w in WINS}, cross_individual={f"{p}x{m}_w{w}": v for (p, m, w), v in ST["cross_individual"].items()},
               within={f"{g}_w{w}": v for (g, w), v in ST["within"].items()}, window_pair={f"{g}_{r}": v for (g, r), v in ST["window_pair"].items()},
               means={f"{g}_w{w}": {k: v for k, v in d.items() if k != "edges"} for (g, w), d in ST["mean"].items()}, individual={f"{g}_{r}_w{w}": d for (g, r, w), d in ST["individual"].items()},
               six_summary={f"w{w}_n{n}": d for (w, n), d in ST["six_summary"].items()}, six_disjoint_median={f"w{w}_n{n}": v for (w, n), v in ST["disjoint"].items()}, six_cross={f"w{w}": v for w, v in ST["six_cross"].items()},
               six_seed_values={f"w{w}": ST["six"][w, 6][0] for w in WINS}, fc_display_window=1, fc_color_limit=vlim)
json.dump(dict(sources=sources, statistics=summary, rows=rows), open(os.path.join(HERE, f"{NAME}_sources.json"), "w"), indent=1, default=float)
P = sources["records"]; pp = P["s3b_q2nnative_a1_b-1.5_ell0.45_ic1401_dt0.25ms"]["parameters"]; pm = P["s3b_q2mnative_a1_b0.5_ell0.6_c100_seed4101_dt0.25ms"]["parameters"]
f = lambda x, d=3: f"{x:.{d}f}"
ci = [ST["cross_individual"][p, m, w] for p in GROUPS["plus"][2] for m in GROUPS["minus"][2] for w in WINS]
body = (f"Noise-free {{PP}} (initial conditions 1401 and 1402) and noise-driven {{PM}} (noise seeds 4101 and 4102), two realizations per branch, signed 0.01--0.1-Hz BOLD FC on all 3,321 edges; "
        f"windows [1000, 2000) and [2000, 3000) s are kept separate (circles and triangles). "
        f"\\textbf{{(a)}} Shared SC (ENIGMA Toolbox HCP group connectome, 68 Desikan--Killiany cortical plus 14 subcortical regions, scaled to unit spectral radius). "
        f"\\textbf{{(b)}} Shared empirical FC target (ENIGMA Toolbox HCP group-average resting-state FC, Fisher $z$, nonnegative). "
        f"\\textbf{{(c, d)}} Two-realization mean FC of each branch in window 1 on one signed color scale; diagonals masked. "
        f"\\textbf{{(e)}} FC pattern correlation between the branch means ({f(ST['cross'][1]['r'])} and {f(ST['cross'][2]['r'])}; hollow: single-record pairs, {f(min(ci))}--{f(max(ci))}), "
        f"between the two realizations within a branch ({{PP}} {f(ST['within']['plus',1])}/{f(ST['within']['plus',2])}, {{PM}} {f(ST['within']['minus',1])}/{f(ST['within']['minus',2])}) "
        f"and between the two windows of one record (diamonds; {{PP}} {f(ST['window_pair']['plus',1401],2)}/{f(ST['window_pair']['plus',1402],2)}, {{PM}} {f(ST['window_pair']['minus',4101],2)}/{f(ST['window_pair']['minus',4102],2)}). "
        f"\\textbf{{(f)}} Signed FC--SC correlation of the two-realization mean FC (filled; {{PP}} {f(ST['mean']['plus',1]['r_sc'])}/{f(ST['mean']['plus',2]['r_sc'])}, {{PM}} {f(ST['mean']['minus',1]['r_sc'])}/{f(ST['mean']['minus',2]['r_sc'])}) and of single records (hollow). "
        f"\\textbf{{(g)}} Correspondence to the empirical fitting target: each record's FC is rectified, capped and Fisher-transformed, the two realizations are averaged in that domain, and the Pearson correlation with the target is taken "
        f"({{PP}} {f(ST['mean']['plus',1]['emp_r'])}/{f(ST['mean']['plus',2]['emp_r'])}, mean {f(np.mean([ST['mean']['plus',w]['emp_r'] for w in WINS]))}; {{PM}} {f(ST['mean']['minus',1]['emp_r'])}/{f(ST['mean']['minus',2]['emp_r'])}, mean {f(np.mean([ST['mean']['minus',w]['emp_r'] for w in WINS]))}; "
        f"Fisher-$z$ RMSE {f(np.mean([ST['mean']['plus',w]['emp_rmse'] for w in WINS]))} and {f(np.mean([ST['mean']['minus',w]['emp_rmse'] for w in WINS]))}). The target is the one used to select operating points, not an independent validation set. "
        f"\\textbf{{(h, i)}} Six-seed {{PM}} sensitivity (seeds 4101, 4102, 4201--4204): median and full range, over all subsets of $n$ realizations, of the FC--SC correlation (h) and empirical pattern correlation (i) of the subset-mean FC; "
        f"six-seed values {f(ST['six_summary'][1,6]['r_sc']['median'])}/{f(ST['six_summary'][2,6]['r_sc']['median'])} and {f(ST['six_summary'][1,6]['emp_r']['median'])}/{f(ST['six_summary'][2,6]['emp_r']['median'])}; "
        f"dashed and dotted lines: {{PP}} two-IC values for windows 1 and 2; hollow markers at $n=2$: the pair of panels c--g. Subsets overlap; realizations and windows are the only replicates, and ranges are descriptive, not confidence intervals. "
        f"The branches also differ in coupling ($G={pp['G']:.1f}$ and ${pm['G']:.1f}$; $\\ell={pp['ell']}$ and ${pm['ell']}$), tonic-input heterogeneity ($\\beta/\\beta_H={pp['beta_over_H']:+g}$ and ${pm['beta_over_H']:+g}$) and local regime, so the comparison does not isolate the ISO source as the sole cause of the FC difference. "
        f"Source numbers and hashes: \\texttt{{figure4\\_branches\\_sources.json}}.")
title = "Figure 4. The PING branches produce different FC patterns despite shared structural alignment"
tex = body.replace("{PP}", "\\(\\text{PING}^{+}\\)").replace("{PM}", "\\(\\text{PING}^{-}\\)")
open(os.path.join(HERE, "caption.tex"), "w").write(f"\\figtitle{{{title}}}\n\\figimage{{{NAME}.pdf}}\n{{\\small\n{tex}}}\n\\clearpage\n")
md = body.replace("{PP}", "PING⁺").replace("{PM}", "PING⁻").replace("\\textbf{", "**").replace("}", "}").replace("--", "–").replace("\\texttt{figure4\\_branches\\_sources.json}", "`figure4_branches_sources.json`")
md = md.replace("**(a)}", "**(a)**").replace("**(b)}", "**(b)**").replace("**(c, d)}", "**(c, d)**").replace("**(e)}", "**(e)**").replace("**(f)}", "**(f)**").replace("**(g)}", "**(g)**").replace("**(h, i)}", "**(h, i)**")
open(os.path.join(HERE, "caption.md"), "w").write(f"**{title}.** {md}\n")
print(f"cross-check {len(checks)} statistics, max abs diff {sources['cross_check']['max_abs_diff']:.2e}; figcheck findings {len(findings)}; rows {len(rows)}; fc color limit {vlim}")
print(open(os.path.join(HERE, "caption.md")).read())
