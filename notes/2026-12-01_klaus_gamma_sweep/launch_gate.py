"""Pre-launch gate of the tonic sweep: recheck the release pins and measure the live gates, in one process.

    cd manuscript/code/ping
    ../.venv/bin/python ../../../notes/2026-12-01_klaus_gamma_sweep/launch_gate.py sweep <release> <queue-sha256> <release_audit.json>

Writes notes/2026-12-01_klaus_gamma_sweep/launch_gate_sweep.json and exits 0 only if every condition holds, so the launch can be chained
after it with `&&`, or by timed_launch.py, which runs it at the due time. It starts nothing and changes no pinned file. The launcher
repeats its own gates when it opens the ledger; this record adds the recheck of Kaiti's release pins and the state of the machine a few
seconds before the launch, with the times read from the system clock in this process. It follows
notes/2026-11-28_klaus_tdcsup/launch_gate.py; the differences are the names, the single phase, the count of queued records and the
processes it leaves out of the inventory (itself and the timed wrapper that calls it).

The release audit is the JSON of Kaiti's release review. The gate reads four keys of it: release_pins (project-relative path to
SHA-256, the manifest of the phase among them), pass_all (true), phase ("sweep") and queue_sha256. A missing key refuses the launch.

The content of every pinned file is bound by its SHA-256 in the audit (condition pins_match). The list of pinned files that differ
between the release commit and HEAD is recorded as information and is not a condition: an audit may hash a file from the work tree
before that file is committed, and its content is then the audited one although git shows a later commit. Pinned archives are never
tracked; a tracked pinned file with uncommitted modifications refuses the launch.
"""
import hashlib, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); PING = os.path.join(ROOT, "manuscript", "code", "ping")
sys.path.insert(0, PING)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
run = lambda *a: subprocess.run(a, capture_output=True, text=True, cwd=ROOT).stdout.strip()
RECORDS = 20                                                                    # queued records of the block
FIXTURE_FLAGS = ("notes/2026-12-01_klaus_gamma_sweep/FIXTURES_ALLOWED", "notes/2026-11-28_klaus_tdcsup/FIXTURES_ALLOWED", "notes/2026-11-28_klaus_tdcslong/FIXTURES_ALLOWED")
NOT_WORKERS = ("launch_gate.py", "timed_launch.py", "r1_tdcssweep_run.py run", "/bin/zsh -c")   # command lines left out of the process inventory: this gate, the wrapper that calls it, and shells that quote the launch command


def main():
    phase, release, queue_sha, audit_path = sys.argv[1:5]
    import r1_tdcssweep_run as R
    ex = R.ex; td = R.td; ex.configure(phase); OUT = ex.OUT[phase]
    A = json.load(open(os.path.join(ROOT, audit_path))); pins = A.get("release_pins") or {}
    bad = {p: ("missing" if not os.path.exists(os.path.join(ROOT, p)) else sha(os.path.join(ROOT, p))) for p, h in pins.items() if not os.path.exists(os.path.join(ROOT, p)) or sha(os.path.join(ROOT, p)) != h}
    man = json.load(open(os.path.join(OUT, "manifest.json"))); qp = os.path.join(OUT, "queue.json")
    head = run("git", "rev-parse", "HEAD"); rel_full = run("git", "rev-parse", release)
    me = os.getpid(); procs = []
    for ln in run("ps", "-axo", "pid=,rss=,etime=,command=").splitlines():
        parts = ln.split(None, 3)
        if len(parts) == 4 and "r1_tdcs" in parts[3] and int(parts[0]) != me and not any(k in parts[3] for k in NOT_WORKERS):
            procs.append(dict(pid=int(parts[0]), rss_gb=round(int(parts[1]) / 1048576, 2), etime=parts[2], command=parts[3][:160]))
    status = run("git", "status", "--short", "--", *pins.keys()).splitlines() if pins else []   # untracked pinned files are archives, never tracked; their content is bound by the hash check alone
    need = max(R.dd.MIN_FREE_GB, max(v["scratch_gb"] for v in td.requirements().values()) + R.dd.MARGIN_GB)
    G = man["runtime"]["guards"]; ids = [c["id"] for c in json.load(open(qp))["queue"]]
    rec = dict(
        phase=phase, release=release, release_commit=rel_full, git_head=head, time=time.strftime("%Y-%m-%d %H:%M:%S %Z"), t=time.time(),
        audit=dict(path=audit_path, sha256=sha(os.path.join(ROOT, audit_path)), pass_all=A.get("pass_all"), phase=A.get("phase"), queue_sha256=A.get("queue_sha256")),
        release_pins=dict(n=len(pins), mismatches=bad),
        pinned_changed_since_release=(run("git", "diff", "--name-only", release, "HEAD", "--", *pins.keys()).splitlines() if pins else []),
        pinned_modified_uncommitted=[ln for ln in status if not ln.startswith("??")], pinned_untracked=[ln[3:] for ln in status if ln.startswith("??")],
        files_changed_since_release=run("git", "diff", "--name-only", release, "HEAD").splitlines(),
        queue_sha256=R.rc.sha(qp), queue_sha256_given=queue_sha, manifest_sha256=R.rc.sha(os.path.join(OUT, "manifest.json")), queue_ids=ids,
        worker_pins=len(man["pins"]), driver_sha256=man["driver_sha256"], launcher_sha256=man["launcher_sha256"], report_pins=man["report_pins"],
        launch_problems=R.launch_problems(phase, man, qp), other_workers=td.other_workers(), tdcs_processes=procs,
        ledger_exists=os.path.exists(os.path.join(OUT, "ledger.json")), production_scratch_exists=os.path.exists(ex.SCRATCH), production_scratch=os.path.relpath(ex.SCRATCH, ROOT),
        production_scratch_files=(sum(len(fs) for _, _, fs in os.walk(ex.SCRATCH)) if os.path.exists(ex.SCRATCH) else 0),
        fixture_flags={f: os.path.exists(os.path.join(ROOT, f)) for f in FIXTURE_FLAGS},
        memory_level=R.dd.mem_level(), free_gb=round(R.s3b.free_gb(), 1), free_gb_required_per_record=need, power=run("pmset", "-g", "batt").splitlines()[0],
        guards={k: G[k] for k in ("stagger_s", "rss_ceiling_gb", "rss_sum_ceiling_gb", "memory_level_second_start", "memory_level_runtime", "min_free_gb", "block_ceiling_s")}, tonic_levels_mv=(man.get("tonic") or {}).get("levels_mv"))
    ok = dict(
        audit_passes=A.get("pass_all") is True and A.get("phase") == phase, pins_present=bool(pins), pins_match=not bad, no_pinned_tracked_file_modified=not rec["pinned_modified_uncommitted"],
        queue_is_released=rec["queue_sha256"] == queue_sha == A.get("queue_sha256") == man["queue_sha256"], queue_holds_the_declared_records=len(ids) == len(set(ids)) == RECORDS == len(man.get("ids") or []),
        manifest_pinned=pins.get(os.path.relpath(os.path.join(OUT, "manifest.json"), ROOT)) == rec["manifest_sha256"],
        file_gate_clean=rec["launch_problems"] == [], no_other_worker=rec["other_workers"] == [] and not procs, no_ledger=not rec["ledger_exists"], production_scratch_empty=rec["production_scratch_files"] == 0,
        fixture_permissions_withdrawn=not any(rec["fixture_flags"].values()), memory=rec["memory_level"] >= G["memory_level_second_start"], disk=rec["free_gb"] >= need, mains="AC Power" in rec["power"])
    rec["conditions"] = ok; rec["pass_all"] = all(ok.values())
    json.dump(rec, open(os.path.join(HERE, f"launch_gate_{phase}.json"), "w"), indent=1)
    print(json.dumps(dict(time=rec["time"], pass_all=rec["pass_all"], failed=[k for k, v in ok.items() if not v], head=head[:7], pins=len(pins), memory_level=rec["memory_level"], free_gb=rec["free_gb"])))
    sys.exit(0 if rec["pass_all"] else 1)


if __name__ == "__main__":
    main()
