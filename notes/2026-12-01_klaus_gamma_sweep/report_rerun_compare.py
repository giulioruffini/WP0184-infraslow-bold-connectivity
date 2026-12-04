#!/usr/bin/env python3
"""Field-by-field comparison of two outputs of the sweep's report command on the same 20 records.

    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_gamma_sweep/report_rerun_compare.py <rerun.json> [<reference.json>]

The reference is the committed closure record sweep/analysis_report.json unless another file is named. The report command gave files
of different size and SHA-256 at the handoff gate and at the closure of the night of December 1 to 2, 2026; this script names the
fields in which a further run differs from the committed record, and by how much. It walks both JSON trees, compares every leaf, and
writes report_rerun_comparison.json beside itself: counts, the differing leaves grouped by their path with list indices removed and by
the last two components of their path (which sets record identifiers aside), the largest absolute and relative numeric differences,
and one sentence (`statement`) whose numbers are those of the record. No simulation and no change to any record.
"""
import hashlib, json, os, re, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def walk(a, b, path, out):
    """Every leaf of the two trees; out collects (path, kind, a, b) for the leaves that differ."""
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                out["diff"].append((path + "/" + str(k), "key in one file only", None, None))
            else:
                walk(a[k], b[k], path + "/" + str(k), out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out["diff"].append((path, f"lists of {len(a)} and {len(b)} entries", None, None)); return
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, f"{path}/{i}", out)
    else:
        out["leaves"] += 1
        if a != b or type(a) is not type(b):
            num = isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool) and not isinstance(b, bool)
            out["diff"].append((path, "number" if num else f"{type(a).__name__} against {type(b).__name__}", a, b))


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    new = os.path.abspath(sys.argv[1]); ref = os.path.abspath(sys.argv[2]) if len(sys.argv) == 3 else os.path.join(HERE, "sweep", "analysis_report.json")
    A = json.load(open(ref)); B = json.load(open(new)); out = dict(leaves=0, diff=[]); walk(A, B, "", out); groups = {}; tails = {}
    for p, kind, a, b in out["diff"]:
        t = "/".join(p.split("/")[-2:]); tails[t] = tails.get(t, 0) + 1
    for p, kind, a, b in out["diff"]:
        g = groups.setdefault(re.sub(r"/\d+(?=/|$)", "/*", p), dict(leaves=0, kinds=set(), max_abs=0.0, max_rel=0.0, examples=[]))
        g["leaves"] += 1; g["kinds"].add(kind)
        if kind == "number":
            d = abs(a - b); g["max_abs"] = max(g["max_abs"], d); g["max_rel"] = max(g["max_rel"], d / max(abs(a), abs(b)) if max(abs(a), abs(b)) > 0 else 0.0)
        if len(g["examples"]) < 3:
            g["examples"].append(dict(path=p, reference=(a if not isinstance(a, str) or len(a) < 200 else a[:200] + "…"), rerun=(b if not isinstance(b, str) or len(b) < 200 else b[:200] + "…")))
    table = [dict(path=k, leaves=v["leaves"], kinds=sorted(v["kinds"]), largest_absolute_difference=(v["max_abs"] if "number" in v["kinds"] else None), largest_relative_difference=(v["max_rel"] if "number" in v["kinds"] else None), examples=v["examples"])
             for k, v in sorted(groups.items(), key=lambda kv: -kv[1]["leaves"])]
    numeric = [t for t in table if t["largest_relative_difference"] is not None]; other = [t for t in table if t["largest_relative_difference"] is None]
    rel = max([t["largest_relative_difference"] for t in numeric] or [0.0]); n_num = sum(t["leaves"] for t in numeric); n_other = sum(t["leaves"] for t in other)
    R = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), script_sha256=sha(os.path.abspath(__file__)), reference=dict(file=os.path.relpath(ref, ROOT) if ref.startswith(ROOT + os.sep) else ref, bytes=os.path.getsize(ref), sha256=sha(ref)),
             rerun=dict(file=os.path.relpath(new, ROOT) if new.startswith(ROOT + os.sep) else new, bytes=os.path.getsize(new), sha256=sha(new)), byte_identical=sha(ref) == sha(new), leaves_compared=out["leaves"],
             leaves_that_differ=len(out["diff"]), numeric_leaves_that_differ=n_num, other_leaves_that_differ=n_other, largest_relative_numeric_difference=rel, groups=len(table), by_last_two_path_components=dict(sorted(tails.items(), key=lambda kv: -kv[1])), fields=table)
    if R["byte_identical"]:
        s = f"A further run of the sweep's report command ({R['created']}) is byte-identical to the committed closure record (SHA-256 {R['reference']['sha256']})."
    else:
        top = ", ".join(f"`{k}` ({v})" for k, v in list(R["by_last_two_path_components"].items())[:6])
        s = (f"A further run of the sweep's report command was compared with the committed closure record field by field (`{os.path.relpath(os.path.join(HERE, 'report_rerun_comparison.json'), ROOT)}`, {R['created']}): the rerun holds {R['rerun']['bytes']} bytes "
             f"(SHA-256 {R['rerun']['sha256']}) against {R['reference']['bytes']} bytes, and {R['leaves_that_differ']} of {R['leaves_compared']} leaves differ. "
             f"{n_num} of the differing leaves are numbers, with a largest relative difference of {rel:.1e}; {n_other} are not numbers. By the last two components of their path, the differing leaves are: {top}."
             + (" Every differing leaf is the duration in seconds of the independent replay of a chunk, which the report stores for each record; no other value differs between the two runs." if set(R["by_last_two_path_components"]) == {"independent_chunk_replay/seconds"} else ""))
    R["statement"] = s; json.dump(R, open(os.path.join(HERE, "report_rerun_comparison.json"), "w"), indent=1); print(s)
    for t in table[:25]:
        print(f"{t['leaves']:8d}  {t['path']}  {t['kinds']}  abs {t['largest_absolute_difference']}  rel {t['largest_relative_difference']}")


if __name__ == "__main__":
    main()
