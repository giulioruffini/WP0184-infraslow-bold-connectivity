"""Compares the arrays that the current worker wrote for the refreshed fixture and for the in-process witnesses with the arrays that the
worker of commit 655ded6 wrote for the same cases, array by array, and the numerical fingerprints of the fixture records. The two
workers differ in the publication transaction only; the comparison shows whether any number changed with it. Kaiti's decision
(notes/2026-11-28_kaiti_tdcslong_review/repair/DECISION.md) allows existing trajectory arrays for such a comparison and forbids
relabeling them: the old arrays stay evidence of the old worker, they are only the other side of this comparison, and no evidence
file of the current sources reads them.

The old folders are kept in the scratch root: the fixture of 655ded6 under the name that a later fixture run gave it
(fixture_tdcslong_attempt<time>), the witness scratch as witness_tdcslong_655ded6. Each side is identified by the worker pin in the
sidecars of its archives, not by its name: the old side must carry the worker hash that superseded_655ded6/checks.json names, the new
side the hash of the current worker. A side that carries another pin is not compared. Nothing is integrated and nothing is written
outside this folder.

    cd manuscript/code/ping && ../.venv/bin/python ../../../notes/2026-11-28_klaus_tdcslong/arrays_vs_655ded6.py
Writes arrays_vs_655ded6.json.
"""
import glob, hashlib, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); CODE = os.path.join(ROOT, "manuscript", "code", "ping"); SCR = os.path.join(CODE, "cache_noise_ensemble", "r1_scratch")
SOURCES = ("r1_tdcslong.py", "r1_tdcslong_check.py", "r1_tdcslong_run.py", "r1_tdcslong_report.py"); WORKER = "manuscript/code/ping/r1_tdcslong.py"; KINDS = ("records", "demod", "target")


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


def pin_of(path):
    """The worker hash in the sidecar of the record to which an archive, a demodulation or a target-trace file belongs; None without one."""
    sp = os.path.join(os.path.dirname(os.path.dirname(path)), "records", os.path.basename(path)[:-4] + ".json")
    try:
        return ((json.load(open(sp)).get("meta") or {}).get("pins") or {}).get(WORKER)
    except Exception:
        return None


def compare(old_root, new_root, old_pin, new_pin):
    """The files present under the same relative path on both sides whose records carry the old worker pin on the old side and the current
    one on the new side, array by array (NaN equal to NaN). A file of a record with another pin is counted and not compared."""
    a, b = archives(old_root), archives(new_root); common = sorted(set(a) & set(b)); both = [r for r in common if pin_of(a[r]) == old_pin and pin_of(b[r]) == new_pin]; n_arr = 0; differ = []
    for r in both:
        with np.load(a[r]) as za, np.load(b[r]) as zb:
            if set(za.files) != set(zb.files):
                differ.append(dict(file=r, arrays_only_on_one_side=sorted(set(za.files) ^ set(zb.files))))
            for k in sorted(set(za.files) & set(zb.files)):
                n_arr += 1
                if za[k].dtype != zb[k].dtype or za[k].shape != zb[k].shape or not np.array_equal(za[k], zb[k], equal_nan=(za[k].dtype.kind in "fc")):
                    differ.append(dict(file=r, array=k))
    return dict(files_compared=len(both), by_kind={k: sum(1 for r in both if r.split(os.sep)[-2] == k) for k in KINDS}, arrays_compared=n_arr, arrays_differing=differ, only_old=sorted(set(a) - set(b)), only_new=sorted(set(b) - set(a)),
                files_of_records_with_another_worker_pin=len(common) - len(both), bitwise_equal=bool(both and not differ))


if __name__ == "__main__":
    t0 = time.time(); src = {f"manuscript/code/ping/{f}": sha(os.path.join(CODE, f)) for f in SOURCES}; old_worker = json.load(open(os.path.join(HERE, "superseded_655ded6", "checks.json")))["sources"][WORKER]; now_worker = src[WORKER]
    old_fx = json.load(open(os.path.join(HERE, "superseded_655ded6", "fixture.json"))); new_fx = json.load(open(os.path.join(HERE, "fixture.json")))
    # the fixture of 655ded6: the kept attempt whose sidecars all name the old worker
    cands = [d for d in sorted(glob.glob(os.path.join(SCR, "fixture_tdcslong_attempt*"))) if set(worker_pins(d)) == {old_worker}]; new_dir = os.path.join(SCR, "fixture_tdcslong"); problems = []
    if len(cands) != 1:
        problems.append(f"{len(cands)} kept fixture folders carry the worker pin of 655ded6; one is expected")
    if set(worker_pins(new_dir)) != {now_worker}:
        problems.append("the fixture folder does not carry the pin of the current worker in every sidecar")
    fp_old = {r["id"]: r["numeric_sha256"] for r in old_fx["rows"] if r.get("accepted")}; fp_new = {r["id"]: r["numeric_sha256"] for r in new_fx["rows"] if r.get("accepted")}
    fixture = dict(compare(cands[0], new_dir, old_worker, now_worker), old_folder=os.path.basename(cands[0]), new_folder=os.path.basename(new_dir), records=len(fp_new), numerical_fingerprints_equal=int(sum(fp_old.get(i) == h and h is not None for i, h in fp_new.items())),
                   same_records=bool(set(fp_old) == set(fp_new))) if len(cands) == 1 else None
    if fixture is not None:                                                     # the kept folder is the one that the superseded fixture.json describes
        on_disk = {os.path.basename(p)[:-5]: json.load(open(p))["continuation"]["numeric_sha256"] for p in glob.glob(os.path.join(cands[0], "results", "*.json"))}
        fixture["old_folder_is_the_fixture_of_the_superseded_evidence"] = bool(on_disk == fp_old)
    wo = os.path.join(SCR, "witness_tdcslong_655ded6"); wn = os.path.join(SCR, "witness_tdcslong"); witness = None
    if not os.path.isdir(wo) or old_worker not in worker_pins(wo):
        problems.append("the kept witness scratch of 655ded6 is absent or holds no record of that worker")
    elif now_worker not in worker_pins(wn):
        problems.append("the witness scratch holds no record of the current worker")
    else:
        witness = dict(compare(wo, wn, old_worker, now_worker), old_folder=os.path.basename(wo), new_folder=os.path.basename(wn))
    ok = bool(not problems and fixture and witness and fixture["bitwise_equal"] and witness["bitwise_equal"] and fixture["same_records"] and fixture["numerical_fingerprints_equal"] == fixture["records"] == 8
              and fixture["old_folder_is_the_fixture_of_the_superseded_evidence"] and not fixture["only_old"] and not fixture["only_new"] and fixture["by_kind"] == dict(records=8, demod=8, target=8))
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), sources=src, compared_with="the arrays of the worker of commit 655ded6, kept in the scratch root; identified by the worker pin of their sidecars; evidence of that worker, not of the current sources",
               scope="array-by-array equality of archives, all-parcel demodulations and target traces under the same relative path on both sides, and the numerical fingerprints of the fixture records; nothing is integrated",
               problems=problems, fixture=fixture, witnesses=witness, wall_s=time.time() - t0, pass_all=ok)
    json.dump(out, open(os.path.join(HERE, "arrays_vs_655ded6.json"), "w"), indent=1)
    print(json.dumps({k: ({q: v[q] for q in ("files_compared", "by_kind", "arrays_compared", "bitwise_equal", "only_old", "only_new") if q in v} if isinstance(v, dict) else v) for k, v in out.items() if k in ("problems", "fixture", "witnesses", "pass_all")}, indent=1)); sys.exit(0 if ok else 1)
