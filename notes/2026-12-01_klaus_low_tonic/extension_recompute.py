"""Recomputation of the estimands of the lower-tonic extension by a second route, written separately from the report code
(manuscript/code/ping/r1_tdcslow_report.py): it imports numpy and the standard library only, reads archives directly and shares no
function with the report or with the pinned report of the completed study. Same author as the report; it is no review.

    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_low_tonic/extension_recompute.py reference
        The original-tonic constituents from the 24 accepted archives that low_tonic_config.json names, each read at its SHA-256, against
        the values of the completed report: the negative-arm and positive-arm log effects at the original tonic input for each key,
        and the polarity contrast of the target row. Writes reference_recompute.json beside this file. No simulation.
    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_low_tonic/extension_recompute.py report <extension_report.json>
        After both phases of the extension have closed: every primary and declared secondary endpoint from the 48 archives (24 of the
        extension, named by the completion rows of its ledgers; 24 of the completed study, named by the configuration) against the
        report. Writes extension_recompute.json beside this file.

Definitions (Kaiti's notes/2026-12-01_kaiti_low_tonic_extension/SPEC.md). For tonic state s (0: original; -1: lowered), polarization u
(mV) and key k, Pbar(s, u, k) is the arithmetic mean of the ten window powers of the target's BOLD fluctuation in 0.01-0.1 Hz under
the normalization of the zero-field baseline of the same state and key, and L(s, u, k) = ln[Pbar(s, u, k) / Pbar(s, 0, k)]. R(s, u, k)
is the correlation matrix of the mean of the ten window covariances. Then
    D_P(k) = L(-1, -0.5, k) - L(0, -0.5, k)                                                  primary power interaction
    D_R(k) = [R(-1, +0.5, k) - R(-1, -0.5, k)] - [R(0, +0.5, k) - R(0, -0.5, k)]             primary FC interaction, 81 edges of the target row
with L(-1, +0.5, k) and L(-1, +0.5, k) - L(0, +0.5, k) as declared secondary quantities. A parcel of a trajectory is resolved when its
reference normalization is assessed and none of its ten windows carries the low-band flag; a value with an unresolved operand is
NaN, and an endpoint with a NaN key has no mean and no interval. Bootstrap: the eight keys resampled with replacement, the index
matrix numpy.random.default_rng(seed).integers(0, keys, size=(resamples, keys)) for every endpoint, percentile 95% interval and the
standard deviation (ddof 1) of the resampled means.
"""
import hashlib, json, math, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); CONFIG = os.path.join(HERE, "low_tonic_config.json"); TARGET = 25; BOLD_REF = 3     # win_cov signal order: rate, drive, bold_own, bold_ref
ARMS = ("native", "pol050", "neg050")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def correlation(cov_windows, ok):
    """Correlation matrix of the mean of the window covariances; NaN in the rows and columns of parcels that are unresolved or without variance."""
    W = len(cov_windows); C = np.zeros_like(np.asarray(cov_windows[0], float))
    for w in range(W):
        C = C + np.asarray(cov_windows[w], float)
    C = C / W; n = C.shape[0]; R = np.full((n, n), np.nan)
    for i in range(n):
        if not ok[i] or not C[i, i] > 0:
            continue
        for j in range(n):
            if ok[j] and C[j, j] > 0:
                R[i, j] = C[i, j] / math.sqrt(C[i, i] * C[j, j])
    return R


def mean_power(power_windows):
    """Arithmetic mean of the window powers, parcel by parcel."""
    P = np.asarray(power_windows, float); return P.sum(axis=0) / P.shape[0]


def log_ratio(p_arm, p_base, ok_arm, ok_base):
    """ln(p_arm / p_base) where both operands are resolved and positive; NaN elsewhere."""
    out = np.full(np.shape(p_arm), np.nan)
    for i in range(out.size):
        if ok_arm[i] and ok_base[i] and p_arm[i] > 0 and p_base[i] > 0:
            out[i] = math.log(p_arm[i] / p_base[i])
    return out


def summary(per_key, idx):
    """Equal-key mean, percentile 95% interval and standard deviation of the resampled means; NaN where a key has no value."""
    v = np.asarray(per_key, float); flat = v.reshape(v.shape[0], -1); mean = np.full(flat.shape[1], np.nan); lo = mean.copy(); hi = mean.copy(); se = mean.copy(); miss = np.zeros(flat.shape[1], int)
    for j in range(flat.shape[1]):
        x = flat[:, j]; miss[j] = int(np.sum(~np.isfinite(x)))
        if miss[j]:
            continue
        m = x[idx].sum(axis=1) / x.size
        mean[j] = x.sum() / x.size; lo[j], hi[j] = np.quantile(m, [0.025, 0.975]); se[j] = math.sqrt(np.sum((m - m.mean()) ** 2) / (m.size - 1))
    s = v.shape[1:]; return dict(per_key=v, mean=mean.reshape(s), ci95=np.array([lo.reshape(s), hi.reshape(s)]), standard_error=se.reshape(s), unassessed_keys=miss.reshape(s))


def state(cov, power, resolved, windows=None, target=TARGET, arms=ARMS, baseline="native", positive="pol050", negative="neg050"):
    """One tonic state. cov (key, arm, window, parcel, parcel), power (key, arm, window, parcel), resolved (key, arm, parcel). Returns the
    log effects of the two field arms at the target, per key, and the polarity contrast of the target row (key, edge)."""
    cov = np.asarray(cov, float); power = np.asarray(power, float); resolved = np.asarray(resolved, bool); D = cov.shape[0]; N = cov.shape[-1]; ws = list(range(cov.shape[2])) if windows is None else list(windows)
    b, p, n = arms.index(baseline), arms.index(positive), arms.index(negative); edges = [j for j in range(N) if j != target]; neg = np.full(D, np.nan); pos = np.full(D, np.nan); row = np.full((D, N - 1), np.nan)
    for d in range(D):
        pb = mean_power(power[d, b][ws]); neg[d] = log_ratio(mean_power(power[d, n][ws]), pb, resolved[d, n], resolved[d, b])[target]; pos[d] = log_ratio(mean_power(power[d, p][ws]), pb, resolved[d, p], resolved[d, b])[target]
        Rp = correlation([cov[d, p][w] for w in ws], resolved[d, p]); Rn = correlation([cov[d, n][w] for w in ws], resolved[d, n]); row[d] = Rp[target, edges] - Rn[target, edges]
    return dict(negative=neg, positive=pos, polarity_row=row)


def estimands(lowered, original, seed, resamples, windows=None, **kw):
    """The endpoints of the specification from the cells of the two tonic states (each a dict cov, power, resolved). Sign: lowered minus original."""
    L = state(lowered["cov"], lowered["power"], lowered["resolved"], windows, **kw); O = state(original["cov"], original["power"], original["resolved"], windows, **kw); D = L["negative"].shape[0]
    idx = np.random.default_rng(seed).integers(0, D, size=(resamples, D)); row = L["polarity_row"] - O["polarity_row"]
    ep = dict(power_interaction=L["negative"] - O["negative"], negative_log_power_lowered=L["negative"], negative_log_power_original=O["negative"], positive_log_power_lowered=L["positive"], positive_log_power_original=O["positive"],
              positive_power_interaction=L["positive"] - O["positive"], fc_polarity_lowered=L["polarity_row"], fc_polarity_original=O["polarity_row"], fc_row_interaction=row, fc_row_mean_interaction=row.sum(axis=1) / row.shape[1],
              fc_row_mean_lowered=L["polarity_row"].sum(axis=1) / row.shape[1], fc_row_mean_original=O["polarity_row"].sum(axis=1) / row.shape[1])
    out = {k: summary(v, idx) for k, v in ep.items()}; se = out["fc_row_interaction"]["standard_error"]
    return dict(endpoints=out, bootstrap_index_sha256=hashlib.sha256(idx.tobytes()).hexdigest(), rms_edge_standard_error=float(np.sqrt(np.mean(se ** 2))))


def read_cell(path, want):
    """The window covariances and window powers of the reference-normalized BOLD and the resolution mask of one archive, read at its SHA-256."""
    if sha(path) != want:
        raise SystemExit(f"refused: {os.path.relpath(path, ROOT)} is not at the SHA-256 that names it")
    with np.load(path, allow_pickle=False) as z:
        cov = np.array(z["win_cov"][BOLD_REF], float); pw = np.array(z["cn_power"][:, 0, :], float); ok = (z["cn_status"] == 0) & ~np.any(z["cn_flag"][:, 0, :], axis=0)
    return cov, pw, ok


def stack(cells):
    """cells[key index][arm index] = (cov, power, resolved) into the arrays of one tonic state."""
    return dict(cov=np.array([[c[0] for c in row] for row in cells]), power=np.array([[c[1] for c in row] for row in cells]), resolved=np.array([[c[2] for c in row] for row in cells]))


def original_state(cfg):
    """The 24 accepted archives of the original tonic input that the configuration names, key by key and arm by arm."""
    return stack([[read_cell(os.path.join(ROOT, row[a]["archive"]), row[a]["npz_sha256"]) for a in ARMS] for row in cfg["reference"]["records"]])


def numbers(v):
    """A value read from JSON as a float array: null stands for NaN."""
    if isinstance(v, (list, tuple)):
        return [numbers(x) for x in v]
    return float("nan") if v is None else v


def gap(a, b):
    """Largest absolute difference of two arrays with equal shapes and equal patterns of NaN; infinite otherwise."""
    a = np.asarray(a, float); b = np.asarray(numbers(b.tolist() if hasattr(b, "tolist") else b), float)
    if a.shape != b.shape or not np.array_equal(np.isfinite(a), np.isfinite(b)):
        return float("inf")
    m = np.isfinite(a); return float(np.max(np.abs(a[m] - b[m]))) if m.any() else 0.0


def reference_main():
    cfg = json.load(open(CONFIG)); ref = cfg["reference"]; rp_ = os.path.join(ROOT, ref["report"]["file"]); t0 = time.time()
    if sha(rp_) != ref["report"]["sha256"]:
        raise SystemExit("refused: the completed report is not the file that the configuration names")
    R = json.load(open(rp_)); D_ = R["design"]; s0 = D_["states"].index(ref["state"]); keys = [row["key"] for row in ref["records"]]
    if D_["keys"] != keys or D_["arms"] != list(ARMS) or [[D_["ids"][d][s0][a] for a in range(3)] for d in range(len(keys))] != [[row[a]["id"] for a in ARMS] for row in ref["records"]]:
        raise SystemExit("refused: the completed report does not hold the cells that the configuration names")
    O = original_state(cfg); S = state(O["cov"], O["power"], O["resolved"]); E = R["estimands"]["endpoints"]
    theirs = dict(negative=[r[s0] for r in E["negative_log_power_by_state"]["per_key"]], positive=[r[s0] for r in E["positive_log_power_by_state"]["per_key"]], polarity_row=[r[s0] for r in E["fc_contrast_by_state"]["per_key"]])
    dev = {k: gap(S[k], theirs[k]) for k in theirs}; tol = 1e-12
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), script_sha256=sha(os.path.abspath(__file__)), configuration_sha256=sha(CONFIG), completed_report=dict(ref["report"]), state=ref["state"], keys=keys, archives_read=len(keys) * len(ARMS),
               values=dict(negative_log_power=S["negative"].tolist(), positive_log_power=S["positive"].tolist(), polarity_row_mean=(S["polarity_row"].sum(axis=1) / S["polarity_row"].shape[1]).tolist(), polarity_row_edges=int(S["polarity_row"].shape[1])),
               largest_abs_difference_from_the_completed_report=dev, tolerance=tol, unresolved_operands=int(np.sum(~np.isfinite(S["negative"])) + np.sum(~np.isfinite(S["positive"])) + np.sum(~np.isfinite(S["polarity_row"]))),
               wall_s=time.time() - t0, pass_all=bool(max(dev.values()) <= tol))
    json.dump(out, open(os.path.join(HERE, "reference_recompute.json"), "w"), indent=1); print(json.dumps({k: out[k] for k in ("archives_read", "largest_abs_difference_from_the_completed_report", "unresolved_operands", "pass_all")}, indent=1)); return out


def report_main(report_path):
    cfg = json.load(open(CONFIG)); R = json.load(open(report_path)); an = cfg["analysis"]; t0 = time.time(); done = {}
    if R.get("configuration_sha256") != sha(CONFIG):
        raise SystemExit("refused: the report was written under another configuration")
    for ph in ("base", "arm"):
        done.update({r["job"]: r["npz_sha256"] for r in json.load(open(os.path.join(HERE, ph, "ledger.json")))["rows"] if r.get("kind") == "job_done"})
    base = {b["key"]: b["id"] for b in cfg["baselines"]}; arm = {(a["key"], a["arm"]): a["id"] for a in cfg["arms_planned"]}; keys = [k["key"] for k in cfg["keys"]]
    ids = [[base[k]] + [arm[(k, a)] for a in ARMS[1:]] for k in keys]; phase = lambda a: "base" if a == 0 else "arm"
    L = stack([[read_cell(os.path.join(HERE, phase(a), "records", ids[d][a] + ".npz"), done[ids[d][a]]) for a in range(3)] for d in range(len(keys))]); O = original_state(cfg)
    mine = estimands(L, O, an["bootstrap"]["seed"], an["bootstrap"]["resamples"]); E = R["estimands"]["endpoints"]; dev = {}
    for k, v in mine["endpoints"].items():
        dev[k] = {q: gap(v[q], E[k][q]) for q in ("per_key", "mean", "ci95", "standard_error")}
    largest = max(x for v in dev.values() for x in v.values()); tol = 1e-12
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), script_sha256=sha(os.path.abspath(__file__)), configuration_sha256=sha(CONFIG), report=dict(file=os.path.relpath(os.path.abspath(report_path), ROOT), sha256=sha(report_path)), archives_read=2 * len(keys) * len(ARMS),
               largest_abs_difference=dev, largest=largest, bootstrap_indices_equal=bool(mine["bootstrap_index_sha256"] == R["estimands"]["bootstrap"]["index_sha256"]), tolerance=tol, wall_s=time.time() - t0)
    out["pass_all"] = bool(largest <= tol and out["bootstrap_indices_equal"]); json.dump(out, open(os.path.join(HERE, "extension_recompute.json"), "w"), indent=1); print("largest", largest, "pass_all", out["pass_all"]); return out


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[:1] == ["reference"]:
        sys.exit(0 if reference_main()["pass_all"] else 1)
    elif a[:1] == ["report"] and len(a) == 2:
        sys.exit(0 if report_main(a[1])["pass_all"] else 1)
    raise SystemExit(__doc__)
