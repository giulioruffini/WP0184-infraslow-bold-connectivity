"""Checks that the evidence of the completed benchmark and the tools pinned by hash are unchanged by the confirmation preparation, and
writes frozen_check.json. Read only.

Frozen files: the folder bench/, gates.json, bench_gate.py, bench_gate_witness.py, bench_gate_witness.json, bench_gate.json,
bench_close.py, bench_close.md, bench_release_note.py, RELEASE_bench.md, and the folders superseded_fe87584/ and superseded_655ded6/.
    tracked     every frozen file that commit BASE holds must be on disk with the same content (git blob hash of the file against the
                blob of the commit), and no tracked frozen file may be added, removed or modified in the working tree
    untracked   the outputs of the benchmark that git does not hold (archives, sidecars, continuation records, pinned means, exports,
                target traces, worker logs): each must have the SHA-256 that Kaiti's backup review recorded for it before this
                preparation began (notes/2026-11-29_kaiti_tdcslong_results/backup_check.json), when that review lists it
    snapshot    the SHA-256 of every frozen file, taken at the start of this preparation and kept in frozen_before_task.sha256,
                against the files now
    chains      the two kept checkpoint chains in the production scratch root: the same paths and sizes as the inventory of their
                verified backup (notes/2026-10-23_klaus_backup/incremental_2026-11-29_tdcslong_bench_chains_ef92f93_inventory.json),
                no other entry in the root, and no file or folder with a modification time later than that inventory. The 60 GB
                are not hashed again.

    cd manuscript/code/ping && ../.venv/bin/python ../../../notes/2026-11-28_klaus_tdcslong/frozen_check.py
"""
import hashlib, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); FOLDER = os.path.relpath(HERE, ROOT); BASE = "ea6cfc5"
FROZEN_DIRS = ("bench", "superseded_fe87584", "superseded_655ded6"); FROZEN_FILES = ("gates.json", "bench_gate.py", "bench_gate_witness.py", "bench_gate_witness.json", "bench_gate.json", "bench_close.py", "bench_close.md", "bench_release_note.py", "RELEASE_bench.md")
BACKUP = "notes/2026-11-29_kaiti_tdcslong_results/backup_check.json"; CHAINS = "notes/2026-10-23_klaus_backup/incremental_2026-11-29_tdcslong_bench_chains_ef92f93_inventory.json"; SNAPSHOT = "frozen_before_task.sha256"
SCRATCH = "manuscript/code/ping/cache_noise_ensemble/r1_scratch/fit_tdcslong"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def git(*a):
    return subprocess.run(["git"] + list(a), cwd=ROOT, capture_output=True, text=True, check=True).stdout


if __name__ == "__main__":
    t0 = time.time(); paths = [f"{FOLDER}/{d}" for d in FROZEN_DIRS] + [f"{FOLDER}/{f}" for f in FROZEN_FILES]
    on_disk = sorted(os.path.relpath(os.path.join(dp, f), ROOT) for d in FROZEN_DIRS for dp, _, fs in os.walk(os.path.join(HERE, d)) for f in fs) + sorted(f"{FOLDER}/{f}" for f in FROZEN_FILES if os.path.isfile(os.path.join(HERE, f)))
    # ---- tracked files against the commit
    base = {}
    for line in git("ls-tree", "-r", BASE, "--", *paths).splitlines():
        meta, p = line.split("\t", 1); base[p] = meta.split()[2]
    now = {p: git("hash-object", "--", p).strip() for p in base if os.path.isfile(os.path.join(ROOT, p))}; changed = sorted(p for p in base if now.get(p) != base[p]); status = [l for l in git("status", "--short", "--", *paths).splitlines() if l.strip()]
    tracked = dict(commit=git("rev-parse", BASE).strip(), files_in_the_commit=len(base), present_with_equal_content=len(base) - len(changed), changed_or_absent=changed, git_status_of_tracked_files=[l for l in status if not l.startswith("??")], diff_against_the_commit=git("diff", "--stat", BASE, "--", *paths).strip(),
                   ok=bool(base and not changed and not [l for l in status if not l.startswith("??")] and not git("diff", "--stat", BASE, "--", *paths).strip()))
    # ---- untracked outputs of the benchmark against Kaiti's backup review
    bk = json.load(open(os.path.join(ROOT, BACKUP))); rec = {r["path"]: r for r in bk["source_destination_checks"]}; untracked = [p for p in on_disk if p not in base]; cmp_ = {}
    for p in sorted(set(rec) | set(untracked)):
        if p in rec and os.path.isfile(os.path.join(ROOT, p)):
            h = sha(os.path.join(ROOT, p)); cmp_[p] = dict(bytes=os.path.getsize(os.path.join(ROOT, p)), recorded_bytes=rec[p]["bytes"], equal=bool(h == rec[p]["sha256"] == rec[p]["source_sha256_now"]), tracked=p in base)
        elif p in rec:
            cmp_[p] = dict(equal=False, absent=True)
    not_recorded = sorted(p for p in untracked if p not in rec)
    backup = dict(review=BACKUP, review_sha256=sha(os.path.join(ROOT, BACKUP)), review_created=bk.get("created"), files_recorded=len(rec), bytes_recorded=bk.get("bytes"), files_equal=sum(1 for v in cmp_.values() if v.get("equal")), bytes_now=sum(v.get("bytes", 0) for v in cmp_.values()),
                  untracked_frozen_files=len(untracked), untracked_files_recorded=sum(1 for p in untracked if p in rec), untracked_files_not_recorded_by_the_review=not_recorded, differing=sorted(p for p, v in cmp_.items() if not v.get("equal")),
                  ok=bool(rec and all(v.get("equal") for v in cmp_.values()) and len(cmp_) == len(rec)))
    # ---- the snapshot taken at the start of this preparation
    sp = os.path.join(HERE, SNAPSHOT); snap = None
    if os.path.isfile(sp):
        before = {l.split("  ", 1)[1]: l.split("  ", 1)[0] for l in open(sp).read().splitlines() if l and not l.startswith("#")}; head = [l[1:].strip() for l in open(sp).read().splitlines() if l.startswith("#")]; after = {p: sha(os.path.join(ROOT, p)) for p in on_disk}
        snap = dict(file=SNAPSHOT, taken=head, files_then=len(before), files_now=len(after), added=sorted(set(after) - set(before)), removed=sorted(set(before) - set(after)), changed=sorted(p for p in before if p in after and before[p] != after[p]),
                    untracked_files_not_recorded_by_the_review_unchanged=bool(all(before.get(p) == after.get(p) for p in not_recorded)), ok=bool(before and before == after))
    # ---- the kept chains against the inventory of their verified backup
    inv = json.load(open(os.path.join(ROOT, CHAINS))); want = {e["path"]: e["bytes"] for e in inv["entries"]}; root = os.path.join(ROOT, SCRATCH); have = {}; newest = 0.0; folders = 0
    for dp, dn, fs in os.walk(root):
        folders += 1; newest = max(newest, os.stat(dp).st_mtime)
        for f in fs:
            p = os.path.join(dp, f); st = os.stat(p); have[os.path.relpath(p, ROOT)] = st.st_size; newest = max(newest, st.st_mtime)
    t_inv = time.mktime(time.strptime(inv["created"][:19], "%Y-%m-%d %H:%M:%S"))
    chains = dict(inventory=CHAINS, inventory_sha256=sha(os.path.join(ROOT, CHAINS)), inventory_created=inv["created"], inventory_status=inv.get("status"), inventory_verified_ok=inv.get("verified_ok"), inventory_verified_failed=inv.get("verified_failed"), files_in_the_inventory=len(want),
                  bytes_in_the_inventory=sum(want.values()), files_now=len(have), bytes_now=sum(have.values()), folders_now=folders, entries_of_the_root=sorted(os.listdir(root)), paths_and_sizes_equal=bool(have == want),
                  newest_modification=time.strftime("%Y-%m-%d %H:%M:%S %Z", time.localtime(newest)), nothing_modified_after_the_inventory=bool(newest <= t_inv), hashed_again=False,
                  ok=bool(have == want and newest <= t_inv and sorted(os.listdir(root)) == sorted(os.path.basename(b) for b in inv["blocks"])))
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), git_head=git("rev-parse", "HEAD").strip(), base_commit=BASE, frozen_folders=list(FROZEN_DIRS), frozen_files=list(FROZEN_FILES), frozen_files_on_disk=len(on_disk), tracked=tracked, backup_review=backup, snapshot=snap, chains=chains,
               wall_s=time.time() - t0)
    out["pass_all"] = bool(tracked["ok"] and backup["ok"] and (snap is None or snap["ok"]) and chains["ok"] and (snap is not None or not not_recorded)); json.dump(out, open(os.path.join(HERE, "frozen_check.json"), "w"), indent=1)
    print(json.dumps(dict(tracked={k: tracked[k] for k in ("files_in_the_commit", "present_with_equal_content", "changed_or_absent", "git_status_of_tracked_files", "ok")}, backup_review={k: backup[k] for k in ("files_recorded", "files_equal", "untracked_frozen_files", "untracked_files_recorded", "untracked_files_not_recorded_by_the_review", "differing", "ok")},
                          snapshot=(None if snap is None else {k: snap[k] for k in ("taken", "files_then", "files_now", "added", "removed", "changed", "ok")}), chains={k: chains[k] for k in ("files_in_the_inventory", "files_now", "bytes_now", "paths_and_sizes_equal", "newest_modification", "nothing_modified_after_the_inventory", "entries_of_the_root", "ok")},
                          pass_all=out["pass_all"]), indent=1)); sys.exit(0 if out["pass_all"] else 1)
