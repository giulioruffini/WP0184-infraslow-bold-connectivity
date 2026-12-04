"""FC preservation across mechanism cases (K, 22 Oct 2026; specification notes/2026-10-22_kaiti_fast_input/fc_reporting_requirements.md,
2f96f75). Signed Pearson FC from the saved closed 0.01-0.1-Hz primary-band coefficients (rate, drive X, BOLD; envelope from env_coef where
both archives keep it): K = Re(A A^H), FC = K_ij / sqrt(K_ii K_jj), unique off-diagonal edges. Each comparison uses one node mask, the
nodes with finite positive band variance in both records; no rectification, cap or Fisher transform. Per window and signal: node and
edge counts, edge SD, mean FC, r(FC, native FC) (undefined when either edge SD <= 1e-9), RMSE(FC - native FC), r(FC, SC), median band
power and its ratio to native, the implemented low-band flag counts (band power < 1e-8 of the variance), and for rate the median relative
slow fluctuation sqrt(P)/mean as numerical-resolution evidence. Native references: window-1 vs window-2 r and RMSE, RMS FC."""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_stage3 as s3, r1_fc_score_saved as fs, r1_q2 as q2

OUT = os.path.join(rc.NOTES, "2026-10-22_klaus_fcpreserve"); SIG = ("rate", "drive", "BOLD", "envelope"); SD_MIN = 1e-9; SD_NEAR = 0.01
N = lambda d: os.path.join(rc.NOTES, d, "records")
PP = lambda ic: os.path.join(q2.OUT, "records", f"s3b_q2native_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz")
PM = lambda sd: os.path.join(rc.NOTES, "2026-10-18_klaus_fit", "block4", "records", f"s3b_noisy_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms.npz")
CMP = lambda arm, ic: os.path.join(N("2026-10-22_klaus_comp"), f"s3b_q2c{arm}_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz")
ISOM = lambda ic: os.path.join(N("2026-10-22_klaus_iso"), f"s3b_q2isomean_a1_b-1.5_ell0_ic{ic}_dt0.25ms.npz")
FRC = lambda s: os.path.join(N("2026-10-22_klaus_force"), f"s3b_q2force{s}_a1_b-1.5_ell0_ic1402_dt0.25ms.npz")
PAIRS = ([("PING+ isolation", f"{m} ic{ic}", os.path.join(N("2026-10-22_klaus_iso"), f"s3b_q2iso{m}_a1_b-1.5_ell0_ic{ic}_dt0.25ms.npz"), PP(ic), "native") for ic in (1401, 1402) for m in ("ref", "mean")]
         + [("PING− isolation", f"{m} seed{sd}", os.path.join(N("2026-10-22_klaus_isominus"), f"s3b_q2isominus{m}_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms.npz"), PM(sd), "native") for sd in (4101, 4102) for m in ("ref", "mean")]
         + [("Complementary", f"{arm} ic{ic}", CMP(arm, ic), CMP("native", ic), "native") for ic in (1401, 1402) for arm in ("hpass", "lpass")]
         + [("Forcing (input-imposed FC)", f"{s} ic1402", FRC(s), PP(1402), "native") for s in ("full", "half")]
         + [("Forcing (input-imposed FC)", f"{s} ic1402", FRC(s), ISOM(1402), "unforced A-mean") for s in ("full", "half")]
         + [(f"T13 filtered ({'IC 1401, changed regime' if ic == 1401 else 'IC 1402'})", f"{arm} ic{ic}", os.path.join(q2.OUT, "records", f"s3b_q2{arm}_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz"), PP(ic), "native")
            for ic in (1402, 1401) for arm in ("atten", "sham")]
         + [(f"Beating block (IC {ic})", f"{arm} ic{ic}", os.path.join(N("2026-10-22_klaus_beat"), f"s3b_q2b{arm}_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz"), CMP("native", ic), "native")
            for ic in (1402, 1401) for arm in ("lbase", "lallp", "lnotch")]
         + [(f"Beating block (IC {ic})", f"{arm} ic{ic}", os.path.join(N("2026-10-22_klaus_beat"), f"s3b_q2b{arm}_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz"),
             os.path.join(N("2026-10-22_klaus_beat"), f"s3b_q2blallp_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz"), "phase control") for ic in (1402, 1401) for arm in ("lnotch",)]
         + [(f"Block N (IC {ic})", f"native ic{ic}", os.path.join(N("2026-10-22_klaus_natc"), f"s3b_q2nnative_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz"), CMP("native", ic), "complementary native") for ic in (1402, 1401)]
         + [(f"Block N (IC {ic})", f"nnotch ic{ic}", os.path.join(N("2026-10-22_klaus_natc"), f"s3b_q2nnnotch_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz"),
             os.path.join(N("2026-10-22_klaus_natc"), f"s3b_q2nnative_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.npz"), "native") for ic in (1402, 1401)]
         + [(f"Block M (seed {sd})", f"{arm} seed{sd}", os.path.join(N("2026-10-22_klaus_noisyf"), f"s3b_q2m{arm}_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms.npz"),
             os.path.join(N("2026-10-22_klaus_noisyf"), f"s3b_q2mnative_a1_b0.5_ell0.6_c100_seed{sd}_dt0.25ms.npz"), "native") for sd in (4101, 4102) for arm in ("hpass", "lpass")])
NOTE = {"PING+ isolation": "numerical-residual correlations (diagnostic; not resolved neural FC)"}
NOTE_REF = {"unforced A-mean": "reference is a numerical residual; ratios and comparisons against it are not resolved effect sizes"}


def load(p):
    side = json.load(open(p[:-4] + ".json")); h = side.get("npz_sha256")
    if h is None:
        h = json.load(open(os.path.join(os.path.dirname(os.path.dirname(p)), "results", os.path.basename(p)[:-4] + ".json")))["npz_sha256"]
    if fs.sha(p) != h:
        raise RuntimeError(f"hash changed: {p}")
    return np.load(p)


def coefs(a, k, w):
    if k == 3:
        return a["env_coef"][w] if "env_coef" in a.files else None
    return a["coef"][k, w, 0]


def bandpower(a, k, w):
    return np.asarray(a["env_power"][w] if k == 3 else a["power"][k, w, 0], float)


def fc_full(A):
    """Signed Pearson FC from complex band coefficients; nodes with nonfinite or nonpositive variance get NaN rows (never zero edges)."""
    K = np.real(A @ A.conj().T); d = np.diag(K).copy(); ok = np.isfinite(d) & (d > 0); d[~ok] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        return K / np.sqrt(np.outer(d, d)), ok


def pattern_r(f, g):
    if f.std() <= SD_MIN or g.std() <= SD_MIN:
        return None
    return float(np.corrcoef(f, g)[0, 1])


def compare(Ft, okt, Fn, okn, W):
    m = okt & okn; iu = np.triu_indices(int(m.sum()), 1); f = Ft[np.ix_(m, m)][iu]; g = Fn[np.ix_(m, m)][iu]; s = W[np.ix_(m, m)][iu]
    return dict(nodes=int(m.sum()), excluded=[int(i) for i in np.where(~m)[0]], edges=int(f.size), edge_sd=float(f.std()), native_edge_sd=float(g.std()), fc_mean=float(f.mean()),
                edge_range=[float(f.min()), float(f.max())], native_edge_range=[float(g.min()), float(g.max())],
                near_uniform=[bool(f.std() < SD_NEAR), bool(g.std() < SD_NEAR)],
                r_native=pattern_r(f, g), r_native_label=None if pattern_r(f, g) is not None else "undefined (edge SD <= 1e-9)",
                rmse_native=float(np.sqrt(np.mean((f - g) ** 2))), r_sc=pattern_r(f, s))


def row(T, Nt, W, k, w):
    A = coefs(T, k, w); B = coefs(Nt, k, w)
    if A is None or B is None:
        return dict(available=False)
    Ft, okt = fc_full(A); Fn, okn = fc_full(B); pt = bandpower(T, k, w); pn = bandpower(Nt, k, w)
    r = dict(available=True, **compare(Ft, okt, Fn, okn, W), power_median=float(np.median(pt)), power_ratio_median=float(np.median(pt / pn)))
    if k < 3:
        r.update(lowband_flags=int(T["flag"][k, w, 0].sum()), native_lowband_flags=int(Nt["flag"][k, w, 0].sum()))
    if k == 0:
        r["rel_slow_fluct_median"] = float(np.median(np.sqrt(np.maximum(pt, 0)) / T["rate_window"][w, :, 0]))
    return r


def native_ref(Nt, W, k):
    if coefs(Nt, k, 0) is None:
        return None
    (F1, o1), (F2, o2) = fc_full(coefs(Nt, k, 0)), fc_full(coefs(Nt, k, 1)); c = compare(F1, o1, F2, o2, W)
    rms = lambda F, o: float(np.sqrt(np.mean(F[np.ix_(o, o)][np.triu_indices(int(o.sum()), 1)] ** 2)))
    return dict(r_w1w2=c["r_native"], rmse_w1w2=c["rmse_native"], nodes=c["nodes"], rms=[rms(F1, o1), rms(F2, o2)], r_sc=[c["r_sc"], compare(F2, o2, F1, o1, W)["r_sc"]])


def selftest():
    rng = np.random.default_rng(0); A = rng.normal(size=(6, 9)) + 1j * rng.normal(size=(6, 9)); F, ok = fc_full(A)
    K = np.zeros((6, 6))
    for i in range(6):
        for j in range(6):
            K[i, j] = sum(A[i, b].real * A[j, b].real + A[i, b].imag * A[j, b].imag for b in range(9))
    ind = np.array([[K[i, j] / np.sqrt(K[i, i] * K[j, j]) for j in range(6)] for i in range(6)])
    s = np.exp(rng.normal(size=6))[:, None]; Fs, _ = fc_full(s * A); W = rng.random((6, 6)); W = W + W.T
    c = compare(F, ok, F, ok, W); iu = np.triu_indices(6, 1)
    const = compare(np.ones((6, 6)), ok, F, ok, W); Z = A.copy(); Z[2] = 0; Fz, okz = fc_full(Z)
    return dict(independent_fc_max_err=float(np.max(np.abs(F - ind))), rescale_fc_max_err=float(np.max(np.abs(Fs - F))), rescale_power_changes=bool(not np.allclose(np.sum(np.abs(s * A) ** 2, 1), np.sum(np.abs(A) ** 2, 1))),
                identity_r=c["r_native"], identity_rmse=c["rmse_native"], edges_6=c["edges"] == 15, constant_label=const["r_native_label"], constant_rmse=const["rmse_native"],
                zero_node_excluded=bool(not okz[2] and compare(Fz, okz, F, ok, W)["edges"] == 10), rmse_independent=float(np.sqrt(np.mean((np.ones((6, 6))[iu] - ind[iu]) ** 2))))


def main():
    st = selftest(); assert st["independent_fc_max_err"] < 1e-12 and st["rescale_fc_max_err"] < 1e-12 and st["rescale_power_changes"] and abs(st["identity_r"] - 1) < 1e-12 and st["identity_rmse"] == 0
    assert st["constant_label"] and abs(st["constant_rmse"] - st["rmse_independent"]) < 1e-12 and st["zero_node_excluded"] and st["edges_6"]
    S = s3.setup(); W = np.asarray(S["net"]["W"], float); os.makedirs(OUT, exist_ok=True); out = dict(selftest=st, pairs=[], absent=[]); nat = {}
    for fam, lab, tp, npth, ref in PAIRS:
        if not (os.path.exists(tp) and os.path.exists(npth)):
            out["absent"].append(f"{fam} {lab} vs {ref}"); continue
        T = load(tp); Nt = load(npth)
        rows = {SIG[k]: [row(T, Nt, W, k, w) for w in range(2)] for k in range(4)}
        test_w12 = {SIG[k]: (None if coefs(T, k, 0) is None else compare(*fc_full(coefs(T, k, 0)), *fc_full(coefs(T, k, 1)), W)["r_native"]) for k in range(4)}
        out["pairs"].append(dict(family=fam, label=lab, reference=ref, note=NOTE.get(fam) or NOTE_REF.get(ref), test=os.path.relpath(tp, rc.ROOT), native=os.path.relpath(npth, rc.ROOT), rows=rows, test_r_w1w2=test_w12))
        if ref in ("native", "complementary native") and npth not in nat:
            nat[npth] = {SIG[k]: native_ref(Nt, W, k) for k in range(4)}
    out["natives"] = {os.path.relpath(k, rc.ROOT): v for k, v in nat.items()}
    g = lambda x, fmt: "—" if x is None else format(x, fmt)
    L = ["# FC preservation against native (0.01–0.1 Hz primary band)", "",
         "Signed Pearson FC from the saved primary-band coefficients on one node mask per comparison (finite positive band variance in both records); no rectification or Fisher transform. "
         "r(FC, ref) is the edge-pattern correlation; the code withholds it when an edge SD is ≤ 1e-9, a computational guard (an exactly constant vector has undefined correlation). A pattern with edge SD below 0.01 is labeled near-uniform (test/reference, applied symmetrically); its finite correlations are kept and read with the edge range. RMSE is the raw signed-FC difference. Flags are the implemented low-band flags (band power < 1e-8 of the variance), test/reference. "
         "For rate, sqrt(P)/mean is the relative slow fluctuation, shown as numerical-resolution evidence. Native window-1 vs window-2 values describe realization variability and are not an equivalence criterion. "
         "Single realizations; edges, regions and windows are not independent replicates. PING− noise is paired: each region keeps its own noise realization across conditions, independent across parcels; high paired r does not assign a causal fraction of FC to noise. "
         "Noise-free isolated PING+ (A) rows are numerical-residual correlations, kept as diagnostics. Under the common-phase forcing input, FC reflects imposed input coherence, not network propagation. T13 IC 1401 is a changed-regime stratum, reported separately.", "",
         f"Self-test: FC vs independent loop {st['independent_fc_max_err']:.1e}; positive rescaling changes power, FC change {st['rescale_fc_max_err']:.1e}; constant edge vector labeled undefined; zero-variance node excluded, not zeroed.", ""]
    if out["absent"]:
        L += ["Absent records: " + "; ".join(out["absent"]), ""]
    L += ["## Native references", "", "| Native | Signal | Nodes | r(FC, SC) w1/w2 | r w1–w2 | RMSE w1–w2 | RMS FC w1/w2 |", "|---|---|---|---|---|---|---|"]
    for p, d in out["natives"].items():
        for s, v in d.items():
            L.append(f"| {os.path.basename(p)[:-4]} | {s} | " + ("unavailable (no env_coef) | | | | |" if v is None else
                     f"{v['nodes']} | {g(v['r_sc'][0], '+.2f')}/{g(v['r_sc'][1], '+.2f')} | {g(v['r_w1w2'], '+.2f')} | {v['rmse_w1w2']:.3f} | {v['rms'][0]:.3f}/{v['rms'][1]:.3f} |"))
    L += ["", "## Test records against their reference", "", "| Family | Record | Ref. | Signal | Win | Nodes/edges | Power (median) | Power ratio | Flags | sqrt(P)/mean | Edge SD (range) | FC mean | r(FC, ref) | RMSE | r(FC, SC) | Test r w1–w2 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for P in out["pairs"]:
        if P["note"]:
            L.append(f"| {P['family']} | {P['label']} | {P['reference']} | note: {P['note']} | | | | | | | | | | | | |")
        for s, rs_ in P["rows"].items():
            for w, r in enumerate(rs_):
                pre = f"| {P['family']} | {P['label']} | {P['reference']} | {s} | {w + 1} | "; nu = r.get("near_uniform", [False, False]) if r["available"] else None
                lab_nu = "" if not (nu and any(nu)) else f" (near-uniform {'test' if nu[0] else ''}{'/' if all(nu) else ''}{'ref' if nu[1] else ''})"
                if not r["available"]:
                    L.append(pre + "envelope unavailable (no env_coef) | | | | | | | | | | |"); continue
                L.append(pre + f"{r['nodes']}/{r['edges']} | {r['power_median']:.3g} | {r['power_ratio_median']:.3g} | {str(r.get('lowband_flags', '—')) + '/' + str(r.get('native_lowband_flags', '—'))} | "
                         f"{g(r.get('rel_slow_fluct_median'), '.2g')} | {r['edge_sd']:.2g} ({r['edge_range'][0]:+.4f}, {r['edge_range'][1]:+.4f}) | {r['fc_mean']:+.3f} | {('undefined' if r['r_native'] is None else format(r['r_native'], '+.2f')) + lab_nu} | "
                         f"{r['rmse_native']:.3f} | {('undefined' if r['r_sc'] is None else format(r['r_sc'], '+.2f')) + (' (near-uniform test)' if nu[0] else '')} | {g(P['test_r_w1w2'][s], '+.3f')} |")

    json.dump(out, open(os.path.join(OUT, "fcpreserve.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "report.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()
