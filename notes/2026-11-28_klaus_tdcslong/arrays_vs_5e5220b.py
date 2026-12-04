"""Compares the arrays of the refreshed fixture and of the refreshed in-process witnesses with the arrays of the same cases written under
the sources of commit 5e5220b, array by array, and the numerical fingerprints of the fixture records. The worker is the same file at
5e5220b and now (its hash is checked); only the launcher differs. The comparison shows that no number of a record changed with the
launcher. Kaiti's decision of 28 November (notes/2026-11-28_kaiti_tdcslong_review/repair/DECISION.md) allows existing arrays for such
a comparison and forbids relabeling them: the old arrays stay evidence of the preparation at 5e5220b, they are only the other side
of this comparison, and no evidence file of the current sources reads them.

The old folders are kept in the scratch root: the fixture of 5e5220b under the name that the later fixture run gave it
(fixture_tdcslong_attempt<time>), the witness scratch as witness_tdcslong_5e5220b. The two sides carry the same worker pin, so
each side is identified otherwise. The old fixture folder is the kept one whose ledger rows were written inside the run interval
of superseded_5e5220b/fixture.json and whose results carry its numerical fingerprints. The witness scratch of each side is
identified by the launcher hash in its group files: that of 5e5220b on the old side, the current one on the new side. The new
fixture folder holds, besides the eight fixture records, the block that the coordinator resumed (resume_block); its files have
no counterpart on the old side and are listed, not compared. Nothing is integrated and nothing is written outside this folder.

    cd manuscript/code/ping && ../.venv/bin/python ../../../notes/2026-11-28_klaus_tdcslong/arrays_vs_5e5220b.py
Writes arrays_vs_5e5220b.json.
"""
import glob, hashlib, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); CODE = os.path.join(ROOT, "manuscript", "code", "ping"); SCR = os.path.join(CODE, "cache_noise_ensemble", "r1_scratch"); COMMIT = "5e5220b"
SOURCES = ("r1_tdcslong.py", "r1_tdcslong_check.py", "r1_tdcslong_run.py", "r1_tdcslong_report.py"); WORKER = "manuscript/code/ping/r1_tdcslong.py"; LAUNCHER = "manuscript/code/ping/r1_tdcslong_run.py"; KINDS = ("records", "demod", "target"); OLD = os.path.join(HERE, "superseded_5e5220b")
RESUME = "resume_block"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def archives(root):
    """{path relative to root: file} of the archives, all-parcel demodulations and target traces below root."""
    return {os.path.relpath(p, root): p for k in KINDS for p in glob.glob(os.path.join(root, "**", k, "*.npz"), recursive=True)}


def worker_pins(root):
    """The worker hashes that the sidecars below root name, with the number of sidecars that name each."""
    out = {}
    for p in glob.glob(os.path.join(root, "**", "records", "*.json"), recursive=True):
        if p.endswith("_retention.json"):
            continue
        h = ((json.load(open(p)).get("meta") or {}).get("pins") or {}).get(WORKER); out[h] = out.get(h, 0) + 1
    return out


def launchers_of_the_groups(root):
    """The launcher hashes that the group files of a witness scratch name."""
    return sorted({(json.load(open(p)).get("sources") or {}).get(LAUNCHER) for p in glob.glob(os.path.join(root, "group_*.json"))}, key=str)


def compare(old_root, new_root):
    """The files present under the same relative path on both sides, array by array (NaN equal to NaN), and the files of one side only."""
    a, b = archives(old_root), archives(new_root); both = sorted(set(a) & set(b)); n_arr = 0; differ = []
    for r in both:
        with np.load(a[r]) as za, np.load(b[r]) as zb:
            if set(za.files) != set(zb.files):
                differ.append(dict(file=r, arrays_only_on_one_side=sorted(set(za.files) ^ set(zb.files))))
            for k in sorted(set(za.files) & set(zb.files)):
                n_arr += 1
                if za[k].dtype != zb[k].dtype or za[k].shape != zb[k].shape or not np.array_equal(za[k], zb[k], equal_nan=(za[k].dtype.kind in "fc")):
                    differ.append(dict(file=r, array=k))
    return dict(files_compared=len(both), by_kind={k: sum(1 for r in both if r.split(os.sep)[-2] == k) for k in KINDS}, arrays_compared=n_arr, arrays_differing=differ, only_old=sorted(set(a) - set(b)), only_new=sorted(set(b) - set(a)), bitwise_equal=bool(both and not differ))


def run_interval(fx):
    """Start and end of a fixture run in seconds since the epoch, from the creation time and the wall time that its evidence file records."""
    end = time.mktime(time.strptime(fx["created"][:19], "%Y-%m-%d %H:%M:%S")); return end - fx["wall_s"], end


if __name__ == "__main__":
    t0 = time.time(); src = {f"manuscript/code/ping/{f}": sha(os.path.join(CODE, f)) for f in SOURCES}; old_src = json.load(open(os.path.join(OLD, "checks.json")))["sources"]; problems = []
    at_commit = {f"manuscript/code/ping/{f}": hashlib.sha256(subprocess.run(["git", "show", f"{COMMIT}:manuscript/code/ping/{f}"], cwd=ROOT, capture_output=True, check=True).stdout).hexdigest() for f in SOURCES}
    if old_src != at_commit:
        problems.append("the evidence of the superseded folder does not name the sources of the commit")
    if src[WORKER] != old_src[WORKER]:
        problems.append("the worker differs from the worker of the commit: this script compares records of one worker")
    old_fx = json.load(open(os.path.join(OLD, "fixture.json"))); new_fx = json.load(open(os.path.join(HERE, "fixture.json"))); lo, hi = run_interval(old_fx)
    fp_old = {r["id"]: r["numeric_sha256"] for r in old_fx["rows"] if r.get("accepted")}; fp_new = {r["id"]: r["numeric_sha256"] for r in new_fx["rows"] if r.get("accepted")}
    def is_old_fixture(d):
        lp = os.path.join(d, "ledger.json")
        if not os.path.isfile(lp):
            return False
        ts = [r.get("time") for r in json.load(open(lp))["rows"] if isinstance(r.get("time"), (int, float))]; on_disk = {os.path.basename(p)[:-5]: json.load(open(p))["continuation"]["numeric_sha256"] for p in glob.glob(os.path.join(d, "results", "*.json"))}
        return bool(ts and lo - 5.0 <= min(ts) and max(ts) <= hi + 5.0 and on_disk == fp_old)
    cands = [d for d in sorted(glob.glob(os.path.join(SCR, "fixture_tdcslong_attempt*"))) if is_old_fixture(d)]; new_dir = os.path.join(SCR, "fixture_tdcslong")
    if len(cands) != 1:
        problems.append(f"{len(cands)} kept fixture folders lie in the run interval of the fixture of the commit and carry its fingerprints; one is expected")
    if set(worker_pins(new_dir)) != {src[WORKER]}:
        problems.append("the fixture folder does not carry the pin of the current worker in every sidecar")
    if new_fx.get("sources") != src:
        problems.append("fixture.json does not name the current sources")
    fixture = None
    if len(cands) == 1:
        c = compare(cands[0], new_dir); extra = [r for r in c["only_new"] if not r.startswith(RESUME + os.sep)]
        fixture = dict(c, old_folder=os.path.basename(cands[0]), new_folder=os.path.basename(new_dir), old_run_interval=[time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(x)) for x in (lo, hi)], records=len(fp_new),
                       numerical_fingerprints_equal=int(sum(fp_old.get(i) == h and h is not None for i, h in fp_new.items())), same_records=bool(set(fp_old) == set(fp_new)), files_of_the_resumed_block_on_the_new_side=len(c["only_new"]) - len(extra), other_files_on_the_new_side_only=extra,
                       old_sidecars_name_the_worker_of_the_commit=bool(set(worker_pins(cands[0])) == {old_src[WORKER]}))
    wo = os.path.join(SCR, "witness_tdcslong_" + COMMIT); wn = os.path.join(SCR, "witness_tdcslong"); witness = None
    if not os.path.isdir(wo) or launchers_of_the_groups(wo) != [old_src[LAUNCHER]]:
        problems.append("the kept witness scratch of the commit is absent, or its group files do not all name the launcher of the commit")
    elif launchers_of_the_groups(wn) != [src[LAUNCHER]]:
        problems.append("the group files of the witness scratch do not all name the current launcher")
    else:
        witness = dict(compare(wo, wn), old_folder=os.path.basename(wo), new_folder=os.path.basename(wn), old_groups_name_the_launcher_of_the_commit=True, new_groups_name_the_current_launcher=True, worker_pins_old=worker_pins(wo), worker_pins_new=worker_pins(wn))
    ok = bool(not problems and fixture and witness and fixture["bitwise_equal"] and witness["bitwise_equal"] and fixture["same_records"] and fixture["numerical_fingerprints_equal"] == fixture["records"] == 8 and not fixture["only_old"]
              and not fixture["other_files_on_the_new_side_only"] and fixture["by_kind"] == dict(records=8, demod=8, target=8) and fixture["old_sidecars_name_the_worker_of_the_commit"] and not witness["only_new"]
              and set(witness["worker_pins_old"]) == set(witness["worker_pins_new"]) == {src[WORKER]})
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), sources=src, commit=COMMIT, sources_of_the_commit_first_12_characters={k: v[:12] for k, v in old_src.items()}, sources_equal_at_the_commit_and_now=sorted(k for k in src if src[k] == old_src[k]),
               worker_unchanged=bool(src[WORKER] == old_src[WORKER]),
               compared_with="the arrays written under the sources of commit 5e5220b, kept in the scratch root; evidence of that preparation, not of the current sources",
               scope="array-by-array equality of archives, all-parcel demodulations and target traces under the same relative path on both sides, and the numerical fingerprints of the fixture records; nothing is integrated",
               problems=problems, fixture=fixture, witnesses=witness, wall_s=time.time() - t0, pass_all=ok)
    json.dump(out, open(os.path.join(HERE, "arrays_vs_5e5220b.json"), "w"), indent=1)
    print(json.dumps({k: ({q: v[q] for q in ("files_compared", "by_kind", "arrays_compared", "bitwise_equal", "only_old", "only_new", "old_folder") if q in v} if isinstance(v, dict) else v) for k, v in out.items() if k in ("problems", "fixture", "witnesses", "pass_all")}, indent=1)); sys.exit(0 if ok else 1)
