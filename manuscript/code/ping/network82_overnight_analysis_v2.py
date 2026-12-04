"""Overnight analysis, version 2 (Kaiti's homogeneous_checkpoint_review.md, dca4f0e, and overnight_analysis_v2_review.md,
7bb55e3). Reads compact archives only and leaves network82_overnight_summary.py (1bdacec) and its output untouched; this
writes its own files.

Per record pair (condition, IC; 0.5 vs 0.25 ms), window, channel (PING, SL1, SLq, SLsig) and each of the five KEYS:
  - S, E_step, E_cadence, E_const, E_numerical and S > 10 E_numerical (None where any term is missing);
  - per-node timestep power status |P_0.5 - P_0.25| / P_0.25 (as the frozen network_checkpoint.compare_steps, assessed
    only when neither step flags the node and P_0.25 > 0) and cadence power status |P_1ms - P_C05| / P_C05 against the
    native 0.5-ms band power P_C05 (assessed only when the node is unflagged, P_C05 > 0 and the native coefficients
    exist); both thresholds 1%, unchanged. Changed low-band flags are listed and fail the channel, as in compare_steps;
  - separate channel statuses for power, cadence and FC (FC: |FC_0.5 - FC_0.25| < 0.01 over edges whose endpoints are
    unflagged at both steps, finite at both); a combined channel label is "pass" only when all three pass;
  - a per-node numerical status: pass only when the node's power and cadence comparisons pass, its channel has no
    power/cadence FAIL or changed flag and all discrepancy terms are measured; UNASSESSED when evidence is missing.
Against PING for SL1, SLq and SLsig: raw amplitude ratio and raw within-10% count (no resolution requirement);
level recovery (both resolved, |ratio - 1| <= 0.1) and paired recovery (also S_diff <= 0.1 S_PING), None (unclassified)
where either signal is unresolved or unassessed; verified variants need numerical_status pass in both channels (None
when either is UNASSESSED); eligible counts for each; paired difference amplitude, signed power difference, band
correlation and covariance-identity residual; W1 & W2 intersections. Direct FC edge-vector comparison against PING:
descriptive all-finite and both-resolved subsets, and the assessed subset (both resolved, endpoints unflagged at both
steps in both channels, finite FC at both steps in both channels, |dFC_step| < 0.01 in both), each with node/edge counts,
correlation, RMS and maximum absolute FC difference. SL1 FC fields are kept and labeled not interpreted (screened).
Context: matched Stage B common-input (alpha = 0, 3G*) PING at IC 402-409 and 0.5 ms with its own discrepancies.
This changes operating points and reconstructed initial states as declared; it does not isolate one mechanism.

Integrity: the finished batch ledger (pinned among the inputs) must reconcile with the declared order (reconcile());
the unlaunched pairs are the order suffix named by not_submitted and are listed without values. A loader RuntimeError,
a missing file for a completed pair or any unreconciled pair is an analysis failure (failure record, then raised).

    ../.venv/bin/python network82_overnight_analysis_v2.py <test_record.json>
"""
import gzip, hashlib, json, os, resource, sys, time
import numpy as np
import network82_overnight as ov
import network82_pilot as pl
import network82_overnight_summary as su
from network82_auto import ck, sha

KEYS = su.KEYS
THR = dict(power_rel=0.01, cadence_power_rel=0.01, fc_abs=0.01)
LEVEL_MARGIN, PAIRED_MARGIN = 0.1, 0.1
N = 82
IU = np.triu_indices(N, 1)
OUT_JSON = os.path.join(ov.OUT, "overnight_analysis_v2.json")
TEST = os.path.join(ov.HERE, "tests", "test_overnight_analysis_v2.py")


def outputs(path=OUT_JSON):
    b = path[:-len(".json")]
    return dict(main=path, gz=path + ".gz", hashes=b + ".hashes.json", compact=b + "_compact.json", failure=b + "_failure.json", usage=b + "_usage.json")


class IntegrityFailure(RuntimeError):
    pass


def _lab(ch, key, w):
    return f"{ch}|{key[0]}|{key[1]}|{w}"


def _amp(F, sc):
    return np.sqrt(np.maximum(sc * np.sum(np.abs(F) ** 2, -1), 0.0))


def _fc(F, sc):
    C = np.real(F @ F.conj().T) * sc; p = np.diag(C)
    with np.errstate(divide="ignore", invalid="ignore"):
        M = C / np.sqrt(np.outer(p, p))
    M[~np.isfinite(M)] = np.nan
    return M[IU]


def _flags(A, S, ch, key, w):
    """Low-band flags as network82_overnight_summary._stats (BOLD inherits the drive flag; nonpositive power flagged)."""
    return np.array(su._stats(A, S, ch, key, w)["low_band_fraction"], bool)


def _status(vals, thr):
    vals = [float(x) for x in vals]
    return dict(max=max(vals) if vals else None, n_assessed=len(vals), status="UNASSESSED" if not vals else ("pass" if max(vals) < thr else "FAIL"))


def node_table(A05, S05, A25, S25, ch, key, w, rowname=None):
    lab = _lab(ch, key, w); F = A05[f"F1|{lab}"]; F25 = A25[f"F1|{lab}"]; sc = S05["scale"]; n1 = int(round(ov.WIN / 1e-3))
    S_ = _amp(F, sc); Es = _amp(F25 - F, sc)
    c05 = A05.get(f"C05|{lab}")
    Ec = np.sqrt(sc * n1 * n1 * np.sum(np.abs(c05 - F / n1) ** 2, 1)) if c05 is not None else np.full(N, np.nan)
    Pc = sc * n1 * n1 * np.sum(np.abs(c05) ** 2, 1) if c05 is not None else np.full(N, np.nan)
    rows = S05["rows"]; arm = rowname or ch
    def _ek(i):
        v = rows.get(f"{key[0]}/{arm}/{key[1]}/{w}/node{i}", {}).get("E_const")
        return np.nan if v is None else float(v)
    Ek = np.array([_ek(i) for i in range(N)], float)
    En = Es + Ec + Ek
    assessed_sep = np.isfinite(En)
    sep = np.where(assessed_sep, S_ > 10 * np.where(assessed_sep, En, 0), False)
    P05, P25 = S_ ** 2, _amp(F25, S25["scale"]) ** 2
    fa, fb = _flags(A05, S05, ch, key, w), _flags(A25, S25, ch, key, w)
    changed = np.flatnonzero(fa != fb)
    asd = ~fa & ~fb & (P25 > 0); asc = ~fa & np.isfinite(Pc) & (Pc > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        pr = np.where(asd, np.abs(P05 - P25) / P25, np.nan); cr = np.where(asc, np.abs(P05 - Pc) / Pc, np.nan)
    st_p = np.where(~asd, "UNASSESSED", np.where(pr < THR["power_rel"], "pass", "FAIL"))
    st_c = np.where(~asc, "UNASSESSED", np.where(cr < THR["cadence_power_rel"], "pass", "FAIL"))
    fc05, fc25 = _fc(F, sc), _fc(F25, S25["scale"])
    unfl = ~fa & ~fb
    e_ok = unfl[IU[0]] & unfl[IU[1]] & np.isfinite(fc05) & np.isfinite(fc25)
    fd = np.abs(fc05 - fc25)
    s_power = _status(pr[asd], THR["power_rel"]); s_cad = _status(cr[asc], THR["cadence_power_rel"]); s_fc = _status(fd[e_ok], THR["fc_abs"])
    if len(changed):
        s_power["status"] = "FAIL"; s_power["flag_changed"] = len(changed)
    stats = (s_power["status"], s_cad["status"], s_fc["status"])
    channel = "FAIL" if "FAIL" in stats else ("pass" if all(s == "pass" for s in stats) else "UNASSESSED")
    amp_fail = "FAIL" in (s_power["status"], s_cad["status"])
    num = np.where((st_p == "pass") & (st_c == "pass") & ~amp_fail & assessed_sep, "pass",
                   np.where((st_p == "FAIL") | (st_c == "FAIL") | amp_fail, "FAIL", "UNASSESSED"))
    return dict(S=S_, E_step=Es, E_cadence=Ec, E_const=Ek, E_numerical=En, separated=sep, separation_assessed=assessed_sep,
                node_power_rel=pr, node_cadence_rel=cr, node_power_status=st_p, node_cadence_status=st_c,
                flagged_05=np.flatnonzero(fa), flagged_025=np.flatnonzero(fb), flag_changed_step=changed, unflagged_both=unfl,
                power_status=s_power, cadence_status=s_cad, fc_status=s_fc, channel_status=channel,
                numerical_status=num, fc05=fc05, fc25=fc25, fc_step_abs=fd, fc_step_eligible=e_ok, F=F, sc=sc)


def _f(v):
    return [None if not np.isfinite(x) else float(x) for x in v]


def _jsonable_node(t):
    out = {k: _f(t[k]) for k in ("S", "E_step", "E_cadence", "E_const", "E_numerical", "node_power_rel", "node_cadence_rel")}
    out["separated"] = [bool(s) if a else None for s, a in zip(t["separated"], t["separation_assessed"])]
    for k in ("node_power_status", "node_cadence_status", "numerical_status"):
        out[k] = [str(x) for x in t[k]]
    for k in ("flagged_05", "flagged_025", "flag_changed_step"):
        out[k] = [int(i) for i in t[k]]
    for k in ("power_status", "cadence_status", "fc_status", "channel_status"):
        out[k] = t[k]
    out["counts"] = dict(separated=int(np.sum(t["separated"] & t["separation_assessed"])), separation_assessed=int(np.sum(t["separation_assessed"])),
                         numerical_pass=int(np.sum(t["numerical_status"] == "pass")), numerical_unassessed=int(np.sum(t["numerical_status"] == "UNASSESSED")),
                         power_FAIL=int(np.sum(t["node_power_status"] == "FAIL")), cadence_FAIL=int(np.sum(t["node_cadence_status"] == "FAIL")),
                         cadence_unassessed=int(np.sum(t["node_cadence_status"] == "UNASSESSED")))
    return out


def _fcdesc(a, b, m, **extra):
    d = dict(n_edges=int(m.sum()), **extra)
    if m.sum() > 2 and np.std(a[m]) > 0 and np.std(b[m]) > 0:
        d["r"] = float(np.corrcoef(a[m], b[m])[0, 1])
    else:
        d["r"] = None
    diff = a[m] - b[m]
    d["rms_diff"] = float(np.sqrt(np.mean(diff ** 2))) if m.any() else None
    d["max_abs_diff"] = float(np.max(np.abs(diff))) if m.any() else None
    return d


def _label(cond, eligible):
    """True/False where eligible, None (unclassified) elsewhere."""
    return [bool(c) if e else None for c, e in zip(cond, eligible)]


def recovery(tc, tp):
    """Channel tc against PING tp at one key and window (protocol margins unchanged)."""
    S, Sp = tc["S"], tp["S"]; Sd = _amp(tc["F"] - tp["F"], tc["sc"])
    Pa, Pp, Pd = S ** 2, Sp ** 2, Sd ** 2
    cov = tc["sc"] * np.sum(np.real(tc["F"] * np.conj(tp["F"])), 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = np.where(Sp > 0, S / Sp, np.nan)
        bc = np.where((Pa > 0) & (Pp > 0), cov / np.sqrt(Pa * Pp), np.nan)
        cid = np.abs(Pd - (Pa + Pp - 2 * cov)) / np.maximum(Pa + Pp, 1e-300)
        pratio = np.where(Sp > 0, Sd / Sp, np.nan)
    elig = tc["separation_assessed"] & tp["separation_assessed"] & tc["separated"] & tp["separated"] & (Sp > 0)
    lev = elig & (np.abs(raw - 1) <= LEVEL_MARGIN); par = lev & (pratio <= PAIRED_MARGIN)
    nc, npg = tc["numerical_status"], tp["numerical_status"]
    v_elig = elig & (nc != "UNASSESSED") & (npg != "UNASSESSED"); ver = (nc == "pass") & (npg == "pass")
    rows = dict(raw_amp_ratio=_f(raw), S_diff=_f(Sd), paired_ratio=_f(pratio), signed_power_difference=_f(Pa - Pp), band_correlation=_f(bc),
                covariance_identity_residual=_f(cid), both_resolved=elig.tolist(),
                level_recovery=_label(lev, elig), paired_recovery=_label(par, elig),
                verified_level_recovery=_label(lev & ver, v_elig), verified_paired_recovery=_label(par & ver, v_elig))
    fin_raw = np.isfinite(raw)
    cnt = dict(raw_within_10pct=int(np.sum(fin_raw & (np.abs(np.where(fin_raw, raw, 0) - 1) <= LEVEL_MARGIN))), raw_eligible=int(fin_raw.sum()),
               recovery_eligible=int(elig.sum()), level_recovery=int(lev.sum()), paired_recovery=int(par.sum()),
               verification_eligible=int(v_elig.sum()), verified_level_recovery=int((lev & ver & v_elig).sum()), verified_paired_recovery=int((par & ver & v_elig).sum()),
               raw_amp_ratio_median=float(np.nanmedian(raw)) if fin_raw.any() else None,
               band_correlation_median=float(np.nanmedian(bc)) if np.isfinite(bc).any() else None,
               paired_ratio_median=float(np.nanmedian(pratio)) if np.isfinite(pratio).any() else None,
               covariance_identity_residual_max=float(np.nanmax(cid)) if np.isfinite(cid).any() else None)
    a, b = tc["fc05"], tp["fc05"]; fin = np.isfinite(a) & np.isfinite(b)
    res_e = elig[IU[0]] & elig[IU[1]] & fin
    step_e = res_e & tc["fc_step_eligible"] & tp["fc_step_eligible"] & (tc["fc_step_abs"] < THR["fc_abs"]) & (tp["fc_step_abs"] < THR["fc_abs"])
    excluded_screen = res_e & ~(tc["fc_step_eligible"] & tp["fc_step_eligible"])
    fc = dict(all_finite=_fcdesc(a, b, fin, view="descriptive"),
              both_resolved=_fcdesc(a, b, res_e, n_nodes=int(elig.sum()), view="descriptive"),
              assessed=_fcdesc(a, b, step_e, n_nodes_unflagged_both=int((tc["unflagged_both"] & tp["unflagged_both"] & elig).sum()),
                               n_excluded_by_screen=int(excluded_screen.sum()), n_excluded_by_step_difference=int((res_e & ~excluded_screen & ~step_e).sum()),
                               view="both resolved, endpoints unflagged at both steps in both channels, |dFC_step| < 0.01 in both"))
    return rows, cnt, fc


def pair_analysis(A05, S05, A25, S25, channels, rowname=None):
    rowname = rowname or {}
    out = dict(nodes={}, recovery={}, counts={}, fc_vs_PING={}, intersections={})
    for w in ("W1", "W2"):
        for key in KEYS:
            kk = f"{key[0]}/{key[1]}/{w}"
            T = {ch: node_table(A05, S05, A25, S25, ch, key, w, rowname.get(ch)) for ch in channels}
            out["nodes"][kk] = {ch: _jsonable_node(t) for ch, t in T.items()}
            for ch in channels:
                if ch == "PING":
                    continue
                rows, cnt, fc = recovery(T[ch], T["PING"])
                fc["interpretation"] = "not interpreted: first-order SL output screened" if ch in ("SL1", "SL") else "direct edge-vector comparison; not FC verification of recovery"
                out["recovery"].setdefault(ch, {})[kk] = rows; out["counts"].setdefault(ch, {})[kk] = cnt; out["fc_vs_PING"].setdefault(ch, {})[kk] = fc
    for ch, d in out["recovery"].items():
        for key in KEYS:
            k1, k2 = f"{key[0]}/{key[1]}/W1", f"{key[0]}/{key[1]}/W2"
            out["intersections"].setdefault(ch, {})[f"{key[0]}/{key[1]}"] = {
                q: dict(both_windows=int(sum(1 for a, b in zip(d[k1][q], d[k2][q]) if a is True and b is True)),
                        eligible_both_windows=int(sum(1 for a, b in zip(d[k1][q], d[k2][q]) if a is not None and b is not None)))
                for q in ("level_recovery", "paired_recovery", "verified_level_recovery", "verified_paired_recovery")}
    return out


def strip_rows(pa):
    return dict(counts=pa["counts"], fc_vs_PING=pa["fc_vs_PING"], intersections=pa["intersections"],
                nodes={kk: {ch: {k: v[k] for k in ("power_status", "cadence_status", "fc_status", "channel_status", "counts")} |
                            dict(S_median=float(np.median([x for x in v["S"] if x is not None])) if any(x is not None for x in v["S"]) else None)
                            for ch, v in d.items()} for kk, d in pa["nodes"].items()})


def ledger_path(dirs=ov.DIRS):
    return os.path.join(dirs["out"], "overnight_batch_log.json")


def reconcile(d, order=None):
    """Completed and unlaunched pair identities from a finished batch log (Kaiti, 36ad65d). The queue preserves order,
    so the unlaunched identities are the final n triples of launch['order'], n = len(not_submitted), and each recorded
    (G, beta) must match that suffix. Every other declared triple needs exactly one 'job finished' event with status ok
    (labelled by condition tag and IC); anything else is an accounting failure."""
    lo = [tuple(x) for x in d["launch"]["order"]]
    if order is not None and lo != [tuple(x) for x in order]:
        raise IntegrityFailure("launch order differs from the declared campaign order")
    if len(set(lo)) != len(lo):
        raise IntegrityFailure("launch order has duplicate pair identities")
    final = [e for e in d["log"] if e["event"] == "finished"]
    if len(final) != 1:
        raise IntegrityFailure(f"batch log has {len(final)} 'finished' events; the analysis needs a completed batch")
    ns = final[0].get("not_submitted") or []
    n = len(ns); suffix = lo[len(lo) - n:] if n else []
    for (g, b, _), r in zip(suffix, ns):
        if abs(g - r[0]) > 1e-12 or abs(b - r[1]) > 1e-12:
            raise IntegrityFailure(f"not_submitted entry {r} does not match the order suffix {(g, b)}")
    done = {}
    for e in d["log"]:
        if e["event"] == "job finished":
            k = (e["level"], int(e["ic"]))
            if k in done:
                raise IntegrityFailure(f"duplicate completion for {k}")
            done[k] = e.get("status")
    completed = []
    for g, b, ic in lo[:len(lo) - n]:
        st = done.pop((ov.cond_tag(g, b), int(ic)), None)
        if st != "ok":
            raise IntegrityFailure(f"submitted pair {(g, b, ic)} lacks a successful attributable completion (status {st})")
        completed.append((g, b, ic))
    if done:
        raise IntegrityFailure(f"completions not attributable to a submitted declared pair: {sorted(done)}")
    return dict(completed=completed, unlaunched=suffix, n_declared=len(lo), all_successful=n == 0)


def _load_pair(loader, finished):
    try:
        return loader("h0p5ms"), loader("h0p25ms")
    except FileNotFoundError as e:
        if finished:
            raise IntegrityFailure(f"missing file for a finished pair: {e!r}")
        return None
    except RuntimeError as e:
        raise IntegrityFailure(f"archive integrity: {e!r}")


def context_alpha0(homog):
    out = {}
    for ic in ov.HOMOG_ICS:
        pr = _load_pair(lambda lv: pl.load_archive(lv, ic), True)     # Stage B pilot completed 24/24
        (B05, mb05), (B25, mb25) = pr
        res = {}
        for w in ("W1", "W2"):
            for key in KEYS:
                kk = f"{key[0]}/{key[1]}/{w}"
                tb = node_table(B05, mb05["summaries"], B25, mb25["summaries"], "PING", key, w)
                d = dict(alpha0_PING=_jsonable_node(tb)["counts"], alpha0_PING_S_median=float(np.median(tb["S"])),
                         alpha0_power_status=tb["power_status"], alpha0_cadence_status=tb["cadence_status"])
                h = homog.get(ic, {}).get("nodes", {}).get(kk, {}).get("PING")
                if h is not None:
                    Sh = np.array([np.nan if x is None else x for x in h["S"]]); r = Sh / tb["S"]
                    both = np.array([x is True for x in h["separated"]]) & tb["separated"] & tb["separation_assessed"]
                    d.update(homog_PING_S_median=float(np.nanmedian(Sh)), homog_over_alpha0_median=float(np.nanmedian(r)),
                             homog_over_alpha0_median_both_resolved=float(np.nanmedian(r[both])) if both.any() else None, n_both_resolved=int(both.sum()))
                res[kk] = d
        out[ic] = res
    return out


def input_hashes(dirs=ov.DIRS):
    h = {}
    for g, b, ic in sorted(set(ov.campaign_order()) | {(3.0, 0.0, i) for i in ov.HOMOG_ICS}):
        for lv in ov.LEVELS:
            for p in (*ov.archive_paths(g, b, lv, ic, dirs)[:2], ov.sidecar_path(g, b, lv, ic, dirs)):
                if os.path.exists(p):
                    h[os.path.relpath(p, ov.HERE)] = sha(p)
    lp = ledger_path(dirs)
    if os.path.exists(lp):
        h[os.path.relpath(lp, ov.HERE)] = sha(lp)
    for ic in ov.HOMOG_ICS:
        for lv in ("h0p5ms", "h0p25ms"):
            for p in (*pl.archive_paths(lv, ic)[:2], pl.sidecar_path(lv, ic)):
                if os.path.exists(p):
                    h[os.path.relpath(p, ov.HERE)] = sha(p)
    return h


def source_hashes():
    return {os.path.relpath(p, ov.HERE): sha(p) for p in (os.path.abspath(__file__), su.__file__, ov.__file__, pl.__file__, TEST)}


def analyze(dirs=ov.DIRS, check_launch=True):
    t0 = time.time(); conds = {}
    for g, b, ic in ov.campaign_order():
        conds.setdefault(ov.cond_tag(g, b), dict(g=g, b=b, ics=set()))["ics"].add(ic)
    conds[ov.cond_tag(3.0, 0.0)]["ics"] = set(ov.HOMOG_ICS)
    rc = reconcile(json.load(open(ledger_path(dirs))), ov.campaign_order())
    done_set, unl = set(rc["completed"]), set(rc["unlaunched"])
    out = dict(conditions={}, unlaunched=[], version="overnight analysis v2 (homogeneous_checkpoint_review.md, overnight_analysis_v2_review.md)",
               scope="exploratory ensembles at the 0.5-ms working step with paired 0.25-ms sensitivity; not a 1% accuracy certificate",
               ledger=dict(n_declared=rc["n_declared"], n_completed=len(rc["completed"]), unlaunched=[list(x) for x in rc["unlaunched"]], all_successful=rc["all_successful"]),
               definitions=dict(step_power="|P_0.5 - P_0.25| / P_0.25, assessed when unflagged at both steps and P_0.25 > 0 (compare_steps)",
                                cadence_power="|P_0.5 - P_C05| / P_C05 against native 0.5-ms band power, assessed when unflagged and P_C05 > 0",
                                level_recovery="both resolved (S > 10 E_numerical) and |S/S_PING - 1| <= 0.1; None where not both resolved",
                                paired_recovery="level recovery and S_diff <= 0.1 S_PING", verified="label and numerical_status pass in both channels; None if either is UNASSESSED",
                                raw_within_10pct="|S/S_PING - 1| <= 0.1 without resolution", SL1_FC="numerical fields kept; not interpreted (screened first-order output)"))
    full = {}
    for ct, c in conds.items():
        co = dict(G_over_Gstar=c["g"], beta_over_beta_H=c["b"], per_ic={})
        for ic in sorted(c["ics"]):
            if (c["g"], c["b"], ic) in unl:
                out["unlaunched"].append(dict(cond=ct, ic=ic, ledger="final triple of launch order, listed in not_submitted")); continue
            if (c["g"], c["b"], ic) not in done_set:
                raise IntegrityFailure(f"{ct} ic{ic} neither completed nor unlaunched")
            pr = _load_pair(lambda lv: ov.load_archive(c["g"], c["b"], lv, ic, dirs, ov.BURN, ov.WIN, check_launch), True)
            (A05, m05), (A25, m25) = pr
            pa = pair_analysis(A05, m05["summaries"], A25, m25["summaries"], ov.CHANNELS)
            full.setdefault(ct, {})[ic] = pa; co["per_ic"][ic] = pa
        out["conditions"][ct] = co
    out["context_alpha0_vs_homogeneous"] = context_alpha0(full.get(ov.cond_tag(3.0, 0.0), {}))
    out["analysis_s"] = time.time() - t0
    return ck._clean(out)


def compact(out):
    return dict({k: out[k] for k in ("version", "scope", "definitions", "unlaunched", "analysis_s", "ledger", "context_alpha0_vs_homogeneous")},
                conditions={ct: dict(G_over_Gstar=c["G_over_Gstar"], beta_over_beta_H=c["beta_over_beta_H"], per_ic={ic: strip_rows(pa) for ic, pa in c["per_ic"].items()})
                            for ct, c in out["conditions"].items()})


def _h(b):
    return hashlib.sha256(b).hexdigest()


def write_outputs(out, paths):
    raw = json.dumps(out, indent=1, allow_nan=False).encode(); gz = gzip.compress(raw, 9)
    open(paths["main"], "wb").write(raw); open(paths["gz"], "wb").write(gz)
    back = gzip.decompress(open(paths["gz"], "rb").read())
    rec = dict(uncompressed=dict(path=os.path.basename(paths["main"]), bytes=len(raw), sha256=_h(raw)),
               compressed=dict(path=os.path.basename(paths["gz"]), bytes=len(gz), sha256=_h(gz)),
               round_trip=dict(decompressed_bytes=len(back), decompressed_sha256=_h(back), identical=back == raw), note="raw JSON kept locally, not in Git")
    json.dump(rec, open(paths["hashes"], "w"), indent=1)
    if not rec["round_trip"]["identical"]:
        raise IntegrityFailure("gzip round trip failed")
    c = compact(out); c["source"] = out["pins"]; c["full_record"] = rec
    json.dump(c, open(paths["compact"], "w"), indent=1, allow_nan=False)
    return rec


def preconditions(test_record, paths):
    bad = [f"refusing to overwrite {p}" for p in paths.values() if os.path.exists(p)]
    if not os.path.exists(test_record):
        bad.append("no test record")
    else:
        tr = json.load(open(test_record))
        if tr.get("overall") != "pass" or tr.get("test_sha256") != sha(TEST) or tr.get("analysis_sha256") != sha(os.path.abspath(__file__)):
            bad.append("test record not passing for these sources")
    return bad


def main(argv=sys.argv[1:], path=OUT_JSON, dirs=ov.DIRS, check_launch=True):
    if len(argv) != 1:
        raise SystemExit(__doc__)
    paths = outputs(path); bad = preconditions(argv[0], paths)
    if bad:
        raise SystemExit("not running: " + "; ".join(bad))
    t0 = time.time()
    pins = dict(sources=source_hashes(), test_record=dict(path=os.path.relpath(argv[0], ov.HERE), sha256=sha(argv[0])), inputs=input_hashes(dirs))
    try:
        out = analyze(dirs, check_launch)
        after = source_hashes()
        if after != pins["sources"]:
            raise IntegrityFailure(f"sources changed during analysis: {sorted(k for k in after if after[k] != pins['sources'].get(k))}")
        if input_hashes(dirs) != pins["inputs"]:
            raise IntegrityFailure("input manifests changed during analysis")
        out["pins"] = pins
        rec = write_outputs(out, paths)
    except Exception as e:
        json.dump(dict(failure=repr(e), wall_s=time.time() - t0, peak_rss_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9, pins=pins),
                  open(paths["failure"], "w"), indent=1)
        raise
    usage = dict(wall_s=time.time() - t0, peak_rss_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9,
                 output_bytes={k: os.path.getsize(p) for k, p in paths.items() if os.path.exists(p)}, charged_to="overnight campaign budget (overnight_release.md)")
    json.dump(usage, open(paths["usage"], "w"), indent=1)
    print(paths["main"], out["analysis_s"], len(out["unlaunched"]), rec["round_trip"]["identical"])


if __name__ == "__main__":
    main()
