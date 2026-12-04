#!/usr/bin/env python3
"""The estimates and intervals of the pinned confirmation report, as a note for scientific review.

    python3 notes/2026-11-28_klaus_tdcslong/confirmation_estimates.py <report.json> <note.md> [<endpoints.json>]

<report.json> is the output of `r1_tdcslong_report.py --report <config-sha256> --output <report.json>`. Nothing is estimated here:
every mean, interval, standard error and count is read from the report, and the note says so where a number is formed here from
reported numbers (a count of signs, a geometric-mean ratio exp(mean), a range, a mean over edges). The optional third file receives
the report without its trajectory-level arrays (trajectory FC, mean-window FC, trajectory powers, log effects), for reading and for
version control when the full report is large; the full report stays the record and is named by its SHA-256.
The sentences are typed below; a refusal follows if the report is not a complete one of 72 records.
"""
import hashlib
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
LABELS = os.path.join(ROOT, "manuscript", "code", "data", "sc_enigma82", "strucLabels_with_sctx.csv")
BIG = ("trajectory_fc", "mean_window_fc", "trajectory_power", "log_effect")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def num(v, d=4):
    """A number with the true minus sign; an unassessed value is said so."""
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return "unassessed"
    s = f"{v:.{d}f}"
    if float(s) == 0:
        s = s.lstrip("-")
    return s.replace("-", "−")


def ci(c, d=4):
    return "unassessed" if c is None or c[0] is None or c[1] is None else f"{num(c[0], d)} to {num(c[1], d)}"


def keys_line(v, d=4):
    return ", ".join(num(x, d) for x in v)


def signs(v):
    a = [x for x in v if x is not None]
    return sum(x > 0 for x in a), sum(x < 0 for x in a), len(v) - len(a)


def excludes_zero(c):
    return c[0] is not None and c[1] is not None and (c[0] > 0 or c[1] < 0)


def within(v, target):
    """How a reported precision stands against its declared target, with the difference."""
    return f"below its target by {num(target - v, 6)}" if v <= target else f"above its target by {num(v - target, 6)}"


def col(e, j):
    """Endpoint e restricted to its j-th component along the first non-key axis."""
    return dict(per_key=[r[j] for r in e["per_key"]], mean=e["mean"][j], ci95=[e["ci95"][0][j], e["ci95"][1][j]], standard_error=e["standard_error"][j], unassessed_keys=e["unassessed_keys"][j])


def row_summary(e):
    """Counts over the edges of a row endpoint (mean, pointwise interval, standard error per edge)."""
    m = e["mean"]; lo, hi = e["ci95"]; n = len(m); ok = [j for j in range(n) if m[j] is not None]
    pos = [j for j in ok if lo[j] > 0]; neg = [j for j in ok if hi[j] < 0]
    return dict(edges=n, assessed=len(ok), positive_mean=sum(m[j] > 0 for j in ok), negative_mean=sum(m[j] < 0 for j in ok), interval_above_zero=len(pos), interval_below_zero=len(neg),
                min=min(m[j] for j in ok) if ok else None, max=max(m[j] for j in ok) if ok else None, mean_over_edges=(sum(m[j] for j in ok) / len(ok)) if len(ok) == n else None,
                rms_standard_error=math.sqrt(sum(e["standard_error"][j] ** 2 for j in ok) / len(ok)) if ok else None)


def main(src, out, compact=None):
    with open(src) as f:
        R = json.load(f)
    E = R["estimands"]; P = E["endpoints"]; D = R["design"]; keys = D["keys"]; states = D["states"]; arms = D["arms"]; nk = len(keys)
    if R["records"] != 72 or nk != E["draws"] or len(states) != 3 or len(arms) != 3:
        sys.exit(f"refused: the report holds {R['records']} records, {nk} keys, {len(states)} states and {len(arms)} arms; a complete report of 72 records is required")
    with open(LABELS) as f:
        labels = f.read().strip().split(",")
    edges = E["edges"]; target = [j for j in range(len(labels)) if j not in edges]
    if len(labels) != 82 or len(edges) != 81 or len(target) != 1:
        sys.exit("refused: the labels or the edge list do not describe one target among 82 parcels")
    tl = labels[target[0]]; s0, s1, s2 = states.index("T0"), states.index("T1"), states.index("T2")
    pw = P["power_interaction"]; fm = P["fc_row_mean_interaction"]; fr = P["fc_row_interaction"]; neg = P["negative_log_power_by_state"]; pos = P["positive_log_power_by_state"]; fs = P["fc_row_mean_by_state"]
    rs = row_summary(fr); ri = row_summary(P["fc_row_interaction_intermediate"]); pr = E["precision"]; un = E["unresolved"]; bs = E["bootstrap"]; adm = R["admission"]
    unassessed = {k: v["unassessed_keys"] for k, v in P.items()}
    flat = lambda v: [x for y in v for x in flat(y)] if isinstance(v, list) else [v]
    n_un = sum(1 for k, v in unassessed.items() if any(flat(v)))
    L = [f"# From T0 to T2 the negative-arm log power effect at the target changes by {num(pw['mean'])} ({ci(pw['ci95'])}) and the mean target-row FC contrast by {num(fm['mean'])} ({ci(fm['ci95'])})", "",
         f"Klaus, {time.strftime('%Y-%m-%d %H:%M:%S %Z')}. Prepared for scientific review; no manuscript claim follows from this note. Every estimate, interval and standard error below is read from the pinned confirmation report "
         f"`{os.path.relpath(os.path.abspath(src), ROOT)}` (SHA-256 `{sha(src)[:16]}…`, written {R['created']} by `r1_tdcslong_report.py` `{R['script_sha256'][:12]}…` under configuration `{R['configuration_sha256'][:16]}…`). "
         f"The report admitted {adm['base']['records']} baselines of release {adm['base']['release']} and {adm['arm']['records']} field records of release {adm['arm']['release']}, {R['records']} trajectories in all: "
         f"{nk} initialization keys ({keys[0]} to {keys[-1]}) in the tonic states {', '.join(states)} and the arms {', '.join(arms)}. Parentheses hold 95% percentile intervals from {bs['resamples']:,} resamples of whole keys "
         f"(seed {bs['seed']}, index hash `{bs['index_sha256'][:12]}…`); the standard error is the standard deviation of the resampled means. Power is the fluctuation power of the BOLD signal in 0.01 to 0.1 Hz at the target, "
         f"parcel {target[0]} ({tl}), normalized by the pinned means of the zero-field record of the same state and key; a power effect is the natural logarithm of the ratio of a field record to that baseline. "
         "The FC contrast is the FC of the +0.5 mV record minus that of the −0.5 mV record on the 81 edges of the target row.", "",
         "## The two primary endpoints", "",
         "| Endpoint | Mean over keys | 95% interval | Standard error | Keys above zero, below zero | Unassessed keys |", "|---|---:|---|---:|---|---:|"]
    for name, e in (("Power: negative-arm log power effect at the target, T2 minus T0", pw), ("FC: mean over the target row of the contrast +0.5 mV minus −0.5 mV, T2 minus T0", fm)):
        a, b, c = signs(e["per_key"]); L.append(f"| {name} | {num(e['mean'])} | {ci(e['ci95'])} | {num(e['standard_error'])} | {a}, {b} | {e['unassessed_keys']} |")
    L += ["", "Every key's value, in the order of the keys " + ", ".join(str(k) for k in keys) + ":", "",
          f"- power: {keys_line(pw['per_key'])}", f"- FC row mean: {keys_line(fm['per_key'])}", "",
          f"The declared reporting targets are a half-width of {pr['targets']['mean_target_fc_contrast_half_width']} for the mean FC contrast and a root-mean-square standard error of {pr['targets']['rms_edge_standard_error']} over the edges; the report gives "
          f"a half-width of {num(pr['mean_contrast_half_width'], 6)}, which is {within(pr['mean_contrast_half_width'], pr['targets']['mean_target_fc_contrast_half_width'])}, and a root-mean-square edge standard error of "
          f"{num(pr['rms_edge_standard_error'], 6)}, which is {within(pr['rms_edge_standard_error'], pr['targets']['rms_edge_standard_error'])}. The targets are reporting targets and no stopping rule.", "",
          "## State-specific effects at the target", "",
          "An interaction does not by itself establish opposite signs, so the effect of each arm is given in each state. The ratio is exp(mean), the geometric-mean ratio of the field record's power to its baseline's, formed here from the reported mean.", "",
          "| Arm | State | Mean log power effect | 95% interval | Standard error | Ratio exp(mean) | Range over keys | Keys above zero, below zero |", "|---|---|---:|---|---:|---:|---|---|"]
    for arm, e in (("−0.5 mV", neg), ("+0.5 mV", pos)):
        for j, st in enumerate(states):
            c = col(e, j); a, b, _ = signs(c["per_key"]); v = [x for x in c["per_key"] if x is not None]
            L.append(f"| {arm} | {st} | {num(c['mean'])} | {ci(c['ci95'])} | {num(c['standard_error'])} | {num(math.exp(c['mean']), 3) if c['mean'] is not None else 'unassessed'} | {num(min(v))} to {num(max(v))} | {a}, {b} |")
    L += ["", "| State | Mean over the target row of the FC contrast +0.5 mV minus −0.5 mV | 95% interval | Standard error | Range over keys | Keys above zero, below zero |", "|---|---:|---|---:|---|---|"]
    for j, st in enumerate(states):
        c = col(fs, j); a, b, _ = signs(c["per_key"]); v = [x for x in c["per_key"] if x is not None]
        L.append(f"| {st} | {num(c['mean'])} | {ci(c['ci95'])} | {num(c['standard_error'])} | {num(min(v))} to {num(max(v))} | {a}, {b} |")
    same = sum(1 for j in range(81) if max(signs([r[j] for r in fr["per_key"]])[:2]) == nk)
    order = sorted(range(81), key=lambda j: -abs(fr["mean"][j]) if fr["mean"][j] is not None else 0.0)
    L += ["", "## The target row, edge by edge", "",
          f"The primary FC endpoint is the whole row. Of its {rs['edges']} edges, {rs['assessed']} are assessed; {rs['positive_mean']} have a positive mean and {rs['negative_mean']} a negative one, between {num(rs['min'])} and {num(rs['max'])}. "
          f"The pointwise interval lies above zero on {rs['interval_above_zero']} edges and below zero on {rs['interval_below_zero']}; on {same} edges all {nk} keys have the same sign. The intervals are pointwise and not simultaneous: no familywise statement about the row follows from these counts, "
          "and the root-mean-square edge standard error is a summary of precision, not a test that every edge reproduces. The ten edges of largest absolute mean follow; the complete row is in the appendix.", "",
          "| Edge of the target with | Mean | 95% interval | Standard error | Keys above zero, below zero |", "|---|---:|---|---:|---|"]
    edge_line = lambda j: (lambda a, b, _: f"| {labels[edges[j]]} ({edges[j]}) | {num(fr['mean'][j])} | {ci([fr['ci95'][0][j], fr['ci95'][1][j]])} | {num(fr['standard_error'][j])} | {a}, {b} |")(*signs([r[j] for r in fr["per_key"]]))
    L += [edge_line(j) for j in order[:10]]
    sec = [("Power, intermediate state: negative-arm log power effect, T1 minus T0", P["power_interaction_intermediate"]),
           ("Power under the record's own normalization: negative-arm log power effect, T2 minus T0", P.get("secondary_own_power_interaction")),
           (f"Whole-network FC: mean over all {len(labels) * (len(labels) - 1) // 2} edges of the contrast +0.5 mV minus −0.5 mV, T2 minus T0", P["secondary_whole_network_fc_mean_interaction"]),
           ("Mean of the window FC matrices: target-row mean of the contrast, T2 minus T0", P["secondary_mean_window_fc_row_mean_interaction"])]
    for nm, title in (("rate", "filtered rate"), ("drive", "drive")):
        e = P.get(f"secondary_{nm}_negative_log_power_by_state")
        if e is None:
            continue
        sec += [(f"Power of the {title} at the target, −0.5 mV, {st}", col(e, j)) for j, st in enumerate(states)]
        sec += [(f"Power of the {title} at the target, +0.5 mV, {st}", col(P[f"secondary_{nm}_positive_log_power_by_state"], j)) for j, st in enumerate(states)]
        sec += [(f"Power of the {title}: negative-arm log power effect, T2 minus T0", P[f"secondary_{nm}_power_interaction"]), (f"Power of the {title}: negative-arm log power effect, T1 minus T0", P[f"secondary_{nm}_power_interaction_intermediate"])]
    L += ["", "## Secondary endpoints", "",
          "The declared secondary quantities, each summarized with the same resampling indices as the primary endpoints. The powers of the filtered rate and of the drive are powers in the same band, 0.01 to 0.1 Hz, at the target; they use their own resolution masks and no BOLD normalization.", "",
          "| Endpoint | Mean over keys | 95% interval | Standard error | Keys above zero, below zero | Unassessed keys |", "|---|---:|---|---:|---|---:|"]
    for name, e in sec:
        if e is None:
            continue
        a, b, _ = signs(e["per_key"]); L.append(f"| {name} | {num(e['mean'])} | {ci(e['ci95'])} | {num(e['standard_error'])} | {a}, {b} | {e['unassessed_keys']} |")
    L += ["", f"For the intermediate state the row of the FC contrast, T1 minus T0, has {ri['positive_mean']} edges with a positive mean and {ri['negative_mean']} with a negative one, between {num(ri['min'])} and {num(ri['max'])}; the pointwise interval lies "
          f"above zero on {ri['interval_above_zero']} edges and below zero on {ri['interval_below_zero']}. The mean over the 81 edges of the reported edge means is {num(ri['mean_over_edges'])}; the report carries no interval for that mean.", "",
          "## Convergence within the record", "",
          "Cumulative estimates over the first windows of every record, all under the normalization of the complete record. They are diagnostics of convergence and give no reason to change the record length.", "",
          "| Windows used | Power interaction, mean | 95% interval | FC row-mean interaction, mean | 95% interval |", "|---|---:|---|---:|---|"]
    C = R["convergence"]
    for k in sorted((k for k in C if k.startswith("first_") and k.endswith("_windows")), key=lambda s: int(s.split("_")[1])):
        L.append(f"| first {k.split('_')[1]} | {num(C[k]['power_interaction']['mean'])} | {ci(C[k]['power_interaction']['ci95'])} | {num(C[k]['fc_row_mean_interaction']['mean'])} | {ci(C[k]['fc_row_mean_interaction']['ci95'])} |")
    h = C["first_minus_second_half_per_key"]
    L += ["", "First half minus second half of the windows, every key in the order above:", "", f"- power interaction: {keys_line(h['power_interaction'])}; mean over keys {num(sum(h['power_interaction']) / nk)}, {signs(h['power_interaction'])[0]} keys above zero and {signs(h['power_interaction'])[1]} below",
          f"- FC row-mean interaction: {keys_line(h['fc_row_mean_interaction'])}; mean over keys {num(sum(h['fc_row_mean_interaction']) / nk)}, {signs(h['fc_row_mean_interaction'])[0]} keys above zero and {signs(h['fc_row_mean_interaction'])[1]} below", "",
          "The means over keys of these differences are formed here from the reported values of the keys; the report carries no interval for them.", "",
          "## Resolution and unavailable values", "",
          f"A parcel of a trajectory is resolved when its reference normalization is assessed and none of its ten windows carries the low-band flag; an unresolved operand leaves its effect, mean and interval unassessed, and nothing is zero-filled. "
          f"The report counts {un['parcels']} unresolved parcels over all trajectories, {un['trajectories_with_unresolved_target']} trajectories with an unresolved target, {un['zero_variance']} parcels of zero variance, and "
          f"{un['fc_edges_unassessed_keys']['edges_with_an_unassessed_key']} edges of the primary row with an unassessed key. Its resolution table lists {R['resolution']['trajectories_with_an_unresolved_parcel']} of "
          f"{R['resolution']['trajectories']} trajectories with a parcel that is unresolved for the BOLD, the rate or the drive. Trajectories unresolved at the target for the secondary powers: "
          + ", ".join(f"{k} {v['unresolved_trajectories_at_target']}" for k, v in E["secondary_powers"].items()) + f". Endpoints with an unassessed key: {n_un} of {len(P)}.", "",
          "## Regime flags beside the effects", "",
          "The flags are reported beside the effects and exclude nothing. The ratio is the rate power in 25 to 60 Hz at the target divided by that of the baseline of the same state and key, window by window; the frozen bounds are 0.1 and 10.", "",
          "| State | Arm | Records | Windows with an assessed crossing | Windows with a reliable carrier | Ratio of the 25 to 60 Hz rate power to the baseline, range | Windows outside the bounds | Worker attempts |", "|---|---|---:|---:|---:|---|---:|---|"]
    for st in states:
        for arm in arms:
            g = [r for r in R["regime"] if r["state"] == st and r["arm"] == arm]; rt = [x for r in g for x in r["band_25_60_ratio_to_baseline"] if x is not None]; w = sum(len(r["outside_frozen_bounds"]) for r in g)
            at = sorted({r["attempts"] for r in g})
            L.append(f"| {st} | {arm} | {len(g)} | {sum(r['crossing_assessed_windows'] for r in g)} of {w} | {sum(r['carrier_reliable_windows'] for r in g)} of {w} | " + (("1 (the baseline itself)" if arm == arms[0] and min(rt) == max(rt) == 1.0 else f"{min(rt):.3g} to {max(rt):.3g}") if rt else "n/a")
                     + f" | {sum(sum(r['outside_frozen_bounds']) for r in g)} | {', '.join(str(x) for x in at)} |")
    L += ["", "## Scope of these intervals", "",
          f"The model is deterministic, and the {nk} keys are {nk} initial vectors, each crossed over every state and arm. The intervals describe this ensemble of initializations and do not guarantee nominal coverage for a population of basins. "
          "The edge intervals are pointwise. The offsets of ±0.5 mV are model somatic polarizations at one parcel: no montage, applied current or calibration of field to polarization is implied. A familywise or permutation statement would be a "
          "separately declared analysis.", "",
          "## Appendix: the complete target row", "",
          "FC contrast +0.5 mV minus −0.5 mV, T2 minus T0, for the 81 edges of the target, in the order of the parcels.", "",
          "| Edge of the target with | Mean | 95% interval | Standard error | Keys above zero, below zero |", "|---|---:|---|---:|---|"]
    L += [edge_line(j) for j in range(81)]
    L += ["", "## Appendix: every key", "",
          "Negative-arm and positive-arm log power effects at the target and the target-row mean of the FC contrast, by key and state.", "",
          "| Key | −0.5 mV, T0 | −0.5 mV, T1 | −0.5 mV, T2 | +0.5 mV, T0 | +0.5 mV, T1 | +0.5 mV, T2 | FC row mean, T0 | FC row mean, T1 | FC row mean, T2 |", "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d, k in enumerate(keys):
        L.append(f"| {k} | " + " | ".join(num(neg["per_key"][d][j]) for j in (s0, s1, s2)) + " | " + " | ".join(num(pos["per_key"][d][j]) for j in (s0, s1, s2)) + " | " + " | ".join(num(fs["per_key"][d][j]) for j in (s0, s1, s2)) + " |")
    with open(out, "w") as f:
        f.write("\n".join(L) + "\n")
    if compact:
        small = dict(R, estimands={k: v for k, v in E.items() if k not in BIG}); small["estimands"]["secondary_powers"] = {k: {x: y for x, y in v.items() if x not in ("trajectory_power", "log_effect")} for k, v in E["secondary_powers"].items()}
        small["derived_from"] = dict(report=os.path.relpath(os.path.abspath(src), ROOT), report_sha256=sha(src), omitted=list(BIG) + ["secondary_powers.*.trajectory_power", "secondary_powers.*.log_effect"])
        with open(compact, "w") as f:
            json.dump(small, f, indent=1)
            f.write("\n")
    print(json.dumps(dict(note=out, words=sum(len(x.split()) for x in L), report_sha256=sha(src), power_interaction=dict(mean=pw["mean"], ci95=pw["ci95"]), fc_row_mean_interaction=dict(mean=fm["mean"], ci95=fm["ci95"]),
                          row=rs, endpoints=len(P), endpoints_with_an_unassessed_key=n_un, compact=compact), indent=1))


if __name__ == "__main__":
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    main(*sys.argv[1:])
