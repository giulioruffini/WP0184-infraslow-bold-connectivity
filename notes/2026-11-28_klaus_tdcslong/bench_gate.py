"""Pre-launch gate of the long-record benchmark: recheck the release pins and measure the live gates, in one process.

    cd manuscript/code/ping
    ../.venv/bin/python ../../../notes/2026-11-28_klaus_tdcslong/bench_gate.py <release> <queue-sha256> <release_audit.json>

Writes notes/2026-11-28_klaus_tdcslong/bench_gate.json and exits 0 only if every condition holds, so the launch can be chained after
it with `&&`. It starts nothing and changes no pinned file. The launcher repeats its own gate when it opens the ledger; this record adds
the recheck of Kaiti's release pins and the state of the machine a few seconds before the launch, with the time read from the system
clock in this process.

Every required read fails closed. The process inventory, the tracked status of the pinned files, the power source, the revision of the
release and HEAD are read by commands whose exit status is checked and whose run time is bounded; a failed, timed-out or empty read is
unknown state and refuses the launch, it is never taken for an empty result. The process listing must contain this process. A
directory that cannot be traversed under the production scratch root refuses the launch. The audit must carry pass_all exactly True,
the exact queue hash and a non-empty map of pins. The release must resolve to a commit.

The content of every pinned file is bound by its SHA-256 in the audit (condition pins_match). The list of pinned files that differ
between the release commit and HEAD is recorded as information and is not a condition; if that read fails, the failure is recorded.
Pinned archives are never tracked; a tracked pinned file with uncommitted modifications refuses the launch. The production scratch
root of the long worker may exist; it must hold no file.

gather() performs the live reads and imports the launcher; evaluate() is a pure function of what gather() returns, so that
bench_gate_witness.py can exercise every refusal with mocked reads, without a process query, a git call or a simulation module.
"""
import hashlib, json, os, re, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); PING = os.path.join(ROOT, "manuscript", "code", "ping")
FLAGS = ("notes/2026-11-28_klaus_tdcsup/FIXTURES_ALLOWED", "notes/2026-11-28_klaus_tdcslong/FIXTURES_ALLOWED")
WORKER_KEYS = ("r1_", "network82", "run_all", "slcal", "noise_")       # the names that the frozen r1_tdcs.other_workers looks for
RSS_WORKER_GB = 5.0; TIMEOUT_S = 20.0; HEX64 = re.compile(r"^[0-9a-f]{64}$"); HEX40 = re.compile(r"^[0-9a-f]{40}$")
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def checked(cmd, timeout=TIMEOUT_S, runner=subprocess.run, cwd=ROOT):
    """One required read. ok is True only for exit status 0 inside the time limit; out is the standard output."""
    try:
        r = runner(cmd, capture_output=True, text=True, cwd=cwd, timeout=timeout)
    except subprocess.TimeoutExpired:
        return dict(ok=False, out="", error=f"no result within {timeout:g} s", code=None, cmd=" ".join(cmd[:4]))
    except OSError as e:
        return dict(ok=False, out="", error=f"{type(e).__name__}: {e}", code=None, cmd=" ".join(cmd[:4]))
    if r.returncode != 0:
        return dict(ok=False, out=r.stdout or "", error=f"exit status {r.returncode}: {(r.stderr or '').strip()[:200]}", code=r.returncode, cmd=" ".join(cmd[:4]))
    return dict(ok=True, out=r.stdout or "", error=None, code=0, cmd=" ".join(cmd[:4]))


def inventory(ps, me):
    """Simulation workers in a checked process listing (lines `pid ppid rss etime command`). Returns (workers, problem): workers is None,
    with the reason in problem, when the listing is unknown: a failed read, no parsable line, or a listing without this process. This
    process and its ancestors (shell, caffeinate) are not workers. A worker is a process whose command names python and one of
    WORKER_KEYS or holds more than RSS_WORKER_GB of memory, as in the frozen r1_tdcs.other_workers, or any process naming r1_tdcs."""
    if not ps.get("ok"):
        return None, f"process query failed: {ps.get('error')}"
    rows = []
    for ln in ps.get("out", "").splitlines():
        p = ln.split(None, 4)
        if len(p) == 5 and p[0].isdigit() and p[1].isdigit() and p[2].isdigit():
            rows.append((int(p[0]), int(p[1]), int(p[2]) * 1024 / 1e9, p[3], p[4]))
    if not rows:
        return None, "process query returned no parsable line"
    parent = {pid: ppid for pid, ppid, _, _, _ in rows}
    if me not in parent:
        return None, "process listing does not contain this process"
    mine = {me}; q = me
    for _ in range(64):
        q = parent.get(q)
        if q is None or q <= 1 or q in mine:
            break
        mine.add(q)
    out = []
    for pid, ppid, rss, et, cmd in rows:
        if pid in mine or cmd.startswith("caffeinate"):
            continue
        if ("python" in cmd.lower() and (any(k in cmd for k in WORKER_KEYS) or rss > RSS_WORKER_GB)) or "r1_tdcs" in cmd:
            out.append(dict(pid=pid, rss_gb=round(rss, 2), etime=et, command=cmd[:160]))
    return out, None


def scratch_files(root, walk=os.walk, exists=os.path.exists):
    """Number of files under the production scratch root and the traversal errors. An unreadable directory is an error, not an empty one."""
    if not exists(root):
        return 0, []
    errors = []; n = 0
    for _, _, fs in walk(root, onerror=errors.append):
        n += len(fs)
    return n, [f"{type(e).__name__}: {e}" for e in errors]


def audit_problems(A, queue_sha):
    """What makes an audit unusable for this launch: pass_all not exactly True, another or absent queue hash, no usable map of pins."""
    bad = []
    if not isinstance(A, dict):
        return ["audit is not a JSON object"]
    if A.get("pass_all") is not True:
        bad.append("audit pass_all is not exactly True")
    if not (isinstance(queue_sha, str) and HEX64.match(queue_sha) and A.get("queue_sha256") == queue_sha):
        bad.append("audit queue hash is absent or differs from the released queue hash")
    pins = A.get("release_pins")
    if not (isinstance(pins, dict) and pins and all(isinstance(k, str) and isinstance(v, str) and HEX64.match(v) for k, v in pins.items())):
        bad.append("audit release_pins is not a non-empty map of paths to SHA-256 values")
    return bad


def resolve(read):
    """The commit of a checked `git rev-parse --verify <rev>^{commit}` read, or None."""
    out = read.get("out", "").strip() if read.get("ok") else ""
    return out if HEX40.match(out) else None


def evaluate(I):
    """Conditions of the launch from gathered inputs I (see gather). Pure: no read, no import of a simulation module."""
    workers, wprob = inventory(I["ps"], I["me"]); status = [ln for ln in I["status"].get("out", "").splitlines() if ln.strip()] if I["status"].get("ok") else None
    release_commit = resolve(I["release_read"]); head = resolve(I["head_read"]); aprob = audit_problems(I["audit"], I["queue_sha"]); pins = I["audit"].get("release_pins") if isinstance(I["audit"], dict) else None
    pins = pins if isinstance(pins, dict) else {}; bad = {p: I["disk_hashes"].get(p, "missing") for p, h in pins.items() if I["disk_hashes"].get(p) != h}
    power_ok = bool(I["power"].get("ok") and I["power"].get("out", "").strip()); L = I["launcher"]; need = L["min_free_gb"] * L["workers"]
    rec = dict(
        kind="benchmark", release=I["release"], release_commit=release_commit, git_head=head, time=I["time"], t=I["t"],
        audit=dict(path=I["audit_path"], sha256=I["audit_sha256"], pass_all=I["audit"].get("pass_all") if isinstance(I["audit"], dict) else None,
                   queue_sha256=I["audit"].get("queue_sha256") if isinstance(I["audit"], dict) else None, problems=aprob),
        release_pins=dict(n=len(pins), mismatches=bad), reads={k: dict(ok=I[k].get("ok"), error=I[k].get("error"), cmd=I[k].get("cmd")) for k in ("ps", "status", "power", "release_read", "head_read", "diff")},
        pinned_changed_since_release=([ln for ln in I["diff"].get("out", "").splitlines() if ln.strip()] if I["diff"].get("ok") else None), pinned_modified_uncommitted=(None if status is None else [ln for ln in status if not ln.startswith("??")]),
        pinned_untracked=(None if status is None else [ln[3:] for ln in status if ln.startswith("??")]),
        queue_sha256=L["queue_sha256"], manifest_sha256=L["manifest_sha256"], manifest_queue_sha256=L["manifest_queue_sha256"], manifest_pin=pins.get(L["manifest_path"]), queue_ids=L["queue_ids"], sources=L["sources"],
        worker_pins=L["worker_pins"], launch_problems=L["launch_problems"], other_workers_frozen_call=L["other_workers"], workers_in_checked_listing=workers, process_listing_problem=wprob,
        ledger=L["ledger"], budget=L["budget"], production_scratch=I["scratch_path"], production_scratch_files=I["scratch"][0], production_scratch_errors=I["scratch"][1], fixture_flags=I["flags"],
        memory_level=L["memory_level"], memory_level_required=L["memory_level_second_start"], free_gb=L["free_gb"], free_gb_required=need, workers=L["workers"], gates=L["gates"], runtime=L["runtime"],
        power=I["power"].get("out", "").splitlines()[0] if power_ok else None)
    ok = dict(
        audit_usable=not aprob, release_is_a_commit=release_commit is not None and head is not None, pins_match=bool(pins) and not bad,
        no_pinned_tracked_file_modified=status is not None and not rec["pinned_modified_uncommitted"],
        queue_is_released=isinstance(I["queue_sha"], str) and L["queue_sha256"] == I["queue_sha"] == L["manifest_queue_sha256"], manifest_pinned=bool(pins) and pins.get(L["manifest_path"]) == L["manifest_sha256"],
        file_gate_clean=L["launch_problems"] == [], process_listing_known=workers is not None, no_other_worker=workers == [] and L["other_workers"] == [],
        no_earlier_attempt=L["ledger"]["attempts_of_this_release"] == 0 and not L["ledger"]["problems"], budget_available=not L["budget"]["problems"] and L["budget"]["budget_s"] - L["budget"]["spent_s"] > 0,
        production_scratch_readable=not I["scratch"][1], production_scratch_empty=not I["scratch"][1] and I["scratch"][0] == 0, fixture_permissions_withdrawn=not any(I["flags"].values()),
        memory=isinstance(L["memory_level"], (int, float)) and L["memory_level"] >= L["memory_level_second_start"], disk=isinstance(L["free_gb"], (int, float)) and L["free_gb"] >= need,
        mains=power_ok and "AC Power" in I["power"]["out"])
    rec["conditions"] = ok; rec["pass_all"] = all(ok.values()); return rec


def gather(release, queue_sha, audit_path):
    """The live reads. Imports the launcher, which imports the simulation modules; starts nothing."""
    sys.path.insert(0, PING)
    import r1_tdcslong_run as R
    import r1_tdcsdose as dd
    import r1_tdcs as td
    D = R.BENCH_DIR; man = json.load(open(os.path.join(D, "manifest.json"))); qp = os.path.join(D, "queue.json"); lp = os.path.join(D, "ledger.json"); scratch = R.lg.SCRATCH
    ap = os.path.join(ROOT, audit_path); A = json.load(open(ap)); pins = A.get("release_pins") if isinstance(A, dict) and isinstance(A.get("release_pins"), dict) else {}
    disk = {p: (sha(os.path.join(ROOT, p)) if os.path.isfile(os.path.join(ROOT, p)) else "missing") for p in pins}
    n_att, lpr, accepted = R.ledger_state(lp, release); budget, spent, bpr = R.attempt_budget(man, lp, release); g = man["gates"]; rt = man.get("runtime") or {}
    launcher = dict(queue_sha256=R.rc.sha(qp), manifest_sha256=R.rc.sha(os.path.join(D, "manifest.json")), manifest_queue_sha256=man["queue_sha256"], manifest_path=os.path.relpath(os.path.join(D, "manifest.json"), ROOT),
                    queue_ids=[c["id"] for c in json.load(open(qp))["queue"]], sources=R.source_hashes(), worker_pins=len(man["pins"]), launch_problems=R.launch_problems(D, man, qp, R.bench_cases(), "benchmark", need_fixture=True),
                    other_workers=td.other_workers(), ledger=dict(exists=os.path.exists(lp), attempts_of_this_release=n_att, problems=lpr, accepted=sorted(accepted) if accepted else []),
                    budget=dict(budget_s=budget, spent_s=spent, problems=bpr), memory_level=dd.mem_level(), memory_level_second_start=(rt.get("guards") or {}).get("memory_level_second_start", 35),
                    free_gb=round(R.s3b.free_gb(), 1), min_free_gb=g["min_free_gb"], workers=int(rt.get("workers", 2)), gates={k: g[k] for k in ("est_record_s", "block_ceiling_s", "min_free_gb") if k in g}, runtime=rt)
    return dict(release=release, queue_sha=queue_sha, audit_path=audit_path, audit_sha256=sha(ap), audit=A, disk_hashes=disk, me=os.getpid(), time=time.strftime("%Y-%m-%d %H:%M:%S %Z"), t=time.time(),
                ps=checked(["ps", "-axo", "pid=,ppid=,rss=,etime=,command="]), status=checked(["git", "status", "--short", "--", *pins.keys()]) if pins else dict(ok=False, out="", error="no pins to query", cmd="git status"),
                power=checked(["pmset", "-g", "batt"]), release_read=checked(["git", "rev-parse", "--verify", f"{release}^{{commit}}"]), head_read=checked(["git", "rev-parse", "--verify", "HEAD^{commit}"]),
                diff=checked(["git", "diff", "--name-only", release, "HEAD", "--", *pins.keys()]) if pins else dict(ok=False, out="", error="no pins to query", cmd="git diff"),
                scratch_path=os.path.relpath(scratch, ROOT), scratch=scratch_files(scratch), flags={f: os.path.exists(os.path.join(ROOT, f)) for f in FLAGS}, launcher=launcher)


def main():
    release, queue_sha, audit_path = sys.argv[1:4]; rec = evaluate(gather(release, queue_sha, audit_path)); rec["gate_sha256"] = sha(os.path.abspath(__file__))
    json.dump(rec, open(os.path.join(HERE, "bench_gate.json"), "w"), indent=1, default=str)
    print(json.dumps(dict(time=rec["time"], pass_all=rec["pass_all"], failed=[k for k, v in rec["conditions"].items() if not v], head=(rec["git_head"] or "")[:7], pins=rec["release_pins"]["n"],
                          memory_level=rec["memory_level"], free_gb=rec["free_gb"])))
    sys.exit(0 if rec["pass_all"] else 1)


if __name__ == "__main__":
    main()
