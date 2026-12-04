"""Chain guard for the 22 Oct release d3ce103 (Kaiti 2f96f75): r1_q2isominus.run_main returns normally after recorded failures or skips,
so shell && does not enforce four successful isolation records. This waits for the running isolation driver (by PID) to exit, then
starts the forcing screen only if the isolation ledger, after its block_open for this release, has block_done with no stop reason,
job_done for every queued case, no job_failed or job_skipped, every result file status ok, and the forcing review pins unchanged.

    ../.venv/bin/python r1_chain_guard.py <isominus-pid> <release-commit>
"""
import hashlib, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
ISO = os.path.join(ROOT, "notes", "2026-10-22_klaus_isominus"); PINS = os.path.join(ROOT, "notes", "2026-10-22_kaiti_fast_input", "forcing_review_pins.json")
LOG = os.path.join(ISO, "chain_guard.json")


def alive(pid):
    try:
        os.kill(pid, 0); return True
    except OSError:
        return False


def verdict(rel):
    rows = json.load(open(os.path.join(ISO, "ledger.json")))["rows"]
    opens = [i for i, r in enumerate(rows) if r["kind"] == "block_open" and r.get("release") == rel]
    if not opens:
        return [f"no block_open for release {rel}"]
    rows = rows[opens[-1]:]; ids = [c["id"] for c in json.load(open(os.path.join(ISO, "queue.json")))["manifest"]["cases"]]; bad = []
    done = [r for r in rows if r["kind"] == "block_done"]
    if len(done) != 1 or done[0].get("stopped"):
        bad.append(f"block_done rows {len(done)}, stop {done[0].get('stopped') if done else None}")
    bad += [f"{r['kind']} {r.get('job')}" for r in rows if r["kind"] in ("job_failed", "job_skipped", "submissions_stopped")]
    ok = {r["job"] for r in rows if r["kind"] == "job_done"}
    for i in ids:
        if i not in ok:
            bad.append(f"no job_done for {i}")
        rp = os.path.join(ISO, "results", i + ".json")
        if not os.path.exists(rp) or json.load(open(rp)).get("status") != "ok":
            bad.append(f"result not ok: {i}")
    d = json.load(open(PINS)); items = d.get("files", d.get("pins", d)); items = list(items.items()) if isinstance(items, dict) else [(x["path"], x["sha256"]) for x in items]
    for p, h in items:
        h = h.get("sha256") if isinstance(h, dict) else h
        if hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest() != h:
            bad.append(f"forcing pin changed: {p}")
    return bad


def main(pid, rel):
    while alive(pid):
        time.sleep(30)
    bad = verdict(rel); out = dict(time=time.strftime("%Y-%m-%d %H:%M:%S %Z"), release=rel, isominus_pid=pid, problems=bad, forcing_started=not bad)
    json.dump(out, open(LOG, "w"), indent=1)
    if bad:
        sys.exit(1)
    os.chdir(HERE); os.execv(os.path.join(HERE, "..", ".venv", "bin", "python"), ["python", "r1_q2force.py", "run", rel])


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2])
