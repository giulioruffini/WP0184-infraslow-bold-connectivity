"""Compares the saved arrays of two runs of the compressed fixture: the current fixture folder and the preserved folder of the run made
before the last change of the worker driver, which touched only code that runs after the trajectory (the tie of the upper-carrier
function, declaration texts, in-process checks). Every array of every record archive, export, spectral file and stage file is compared
bitwise. No simulation code is imported.

    ../../manuscript/code/.venv/bin/python rerun_identity.py <preserved fixture folder>
"""
import glob, hashlib, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); FIX = os.path.join(ROOT, "manuscript", "code", "ping", "cache_noise_ensemble", "r1_scratch", "fixture_tdcsup")


def main(old):
    old = os.path.abspath(old); rows = []; fx = json.load(open(os.path.join(HERE, "base", "fixture.json")))
    for sub in ("records", os.path.join("plain", "records"), "demod", "spec", "stage"):
        for p in sorted(glob.glob(os.path.join(FIX, sub, "*.npz"))):
            q = os.path.join(old, sub, os.path.basename(p)); row = dict(folder=sub, file=os.path.basename(p), in_both=os.path.exists(q))
            if row["in_both"]:
                with np.load(p, allow_pickle=False) as a, np.load(q, allow_pickle=False) as b:
                    keys = sorted(set(a.files) | set(b.files)); diff = [k for k in keys if not (k in a.files and k in b.files and a[k].shape == b[k].shape and a[k].dtype == b[k].dtype and np.array_equal(a[k], b[k], equal_nan=(a[k].dtype.kind in "fc")))]
                row.update(arrays=len(keys), differing=diff)
            rows.append(row)
    n_old = sum(len(glob.glob(os.path.join(old, sub, "*.npz"))) for sub in ("records", os.path.join("plain", "records"), "demod", "spec", "stage"))
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), current_fixture=os.path.relpath(FIX, ROOT), current_worker_driver_sha256=fx["driver_sha256"], current_fixture_created=fx["created"],
               earlier_fixture=os.path.relpath(old, ROOT), earlier_fixture_ledger_sha256=hashlib.sha256(open(os.path.join(old, "ledger.json"), "rb").read()).hexdigest(),
               files=len(rows), files_in_the_earlier_folder=n_old, arrays=sum(r.get("arrays", 0) for r in rows), files_with_a_differing_array=[r["file"] for r in rows if r.get("differing")], files_missing_in_the_earlier_folder=[r["file"] for r in rows if not r["in_both"]],
               per_folder={sub: dict(files=sum(1 for r in rows if r["folder"] == sub), arrays=sum(r.get("arrays", 0) for r in rows if r["folder"] == sub)) for sub in sorted({r["folder"] for r in rows})},
               scope="bitwise comparison of saved arrays between two runs of the same compressed fixture; sidecars and results are not compared, since they carry times, costs, pins and declaration texts")
    out["pass_"] = bool(rows and len(rows) == n_old and not out["files_with_a_differing_array"] and not out["files_missing_in_the_earlier_folder"])
    json.dump(out, open(os.path.join(HERE, "base", "rerun_identity.json"), "w"), indent=1); print(json.dumps({k: v for k, v in out.items() if k != "per_folder"}, indent=1)); return 0 if out["pass_"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
