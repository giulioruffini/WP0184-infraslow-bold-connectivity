"""Write the launch record RELEASE_bench.md of the long-record benchmark from the gate record and the ledger.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcslong/bench_release_note.py

Every hash, time and measured value in the note is read from bench_gate.json (written by bench_gate.py a few seconds before the launch)
and from the block_open and first job_start rows of bench/ledger.json. The sentences on authorization, scope and what follows closure
are typed below.
"""
import json, os, time

HERE = os.path.dirname(os.path.abspath(__file__))
hm = lambda t: time.strftime("%H:%M:%S", time.localtime(t))


def main():
    G = json.load(open(os.path.join(HERE, "bench_gate.json"))); L = json.load(open(os.path.join(HERE, "bench", "ledger.json")))["rows"]
    op = next(r for r in L if r["kind"] == "block_open"); js = next(r for r in L if r["kind"] == "job_start"); lt = time.localtime(op["t0"]); g = G["gates"]; rt = G["runtime"] or {}; gd = rt.get("guards") or {}
    assert G["pass_all"] and op["release"] == G["release"] and op["queue_sha"] == G["queue_sha256"] and op["manifest_sha"] == G["manifest_sha256"] and op["t0"] > G["t"] and op.get("attempt", 1) == 1
    short = lambda h: f"`{h[:8]}…`"; ch = G["pinned_changed_since_release"]
    out = [f"# Long-record benchmark released at {G['release']}", "",
           f"Klaus, {time.strftime('%B', lt)} {lt.tm_mday}, {time.strftime('%Y, %H:%M %Z', lt)}. Authorization: K's instruction of November 28 to execute the whole plan, and Kaiti's release of this benchmark "
           f"(`../2026-11-29_kaiti_tdcslong_review/RELEASE_REVIEW.md`, audit `../{G['audit']['path'].split('notes/', 1)[-1]}` with {G['release_pins']['n']} release pins and pass_all {G['audit']['pass_all']}) after her two reviews of the "
           "long-record sources. The release covers this two-record block only: no confirmation record and no coordinator resume.", "",
           f"**Release identity.** Release commit `{G['release_commit']}`, " + ("which is HEAD at launch." if G["git_head"] == G["release_commit"] else f"an ancestor of HEAD at launch, `{G['git_head'][:7]}`.")
           + f" Queue `{G['queue_sha256']}`; manifest `{G['manifest_sha256']}`; {G['worker_pins']} worker pins; sources " + ", ".join(f"`{os.path.basename(k)}` {short(v)}" for k, v in sorted(G["sources"].items()))
           + f"; gate `bench_gate.py` {short(G['gate_sha256'])}.", "",
           f"**Pins and reads at {G['time'][11:19]}.** All {G['release_pins']['n']} release pins of the audit (SHA-256 {short(G['audit']['sha256'])}) equal the files on disk. The six required reads succeeded "
           f"({', '.join(k for k, v in G['reads'].items() if v['ok'])}). No tracked pinned file has uncommitted modifications; {len(G['pinned_untracked'])} pinned files are untracked archives and sidecars, bound by their hashes alone; "
           + ("no pinned file differs between the release commit and HEAD in git." if not ch else f"{len(ch)} pinned files differ between the release commit and HEAD in git, with the audited content on disk.")
           + " The launcher's own gate, `launch_problems` on this manifest and queue, returned no problem. The record of this check is `bench_gate.json`, written by the gate in the command that then started the launcher.", "",
           f"**Measured gates at {G['time'][11:19]}.** The checked process listing contained this process and no simulation worker, and the frozen worker query agreed; both fixture permissions withdrawn; no ledger in `bench/` and no earlier "
           f"attempt of this release; budget {G['budget']['budget_s']:.3f} s, spent {G['budget']['spent_s']:.0f} s; the production scratch root `{os.path.basename(G['production_scratch'])}` held no file; memory level {G['memory_level']} "
           f"(a second start needs {G['memory_level_required']}); free disk {G['free_gb']} GB against {G['free_gb_required']:.1f} GB for {G['workers']} workers; mains power.", "",
           f"**Scope and controls.** Two noise-free PING+ records of 11,000 s at the native state, initialization 1402, each scoring ten 1000-s windows: `{G['queue_ids'][0]}` runs uninterrupted, and `{G['queue_ids'][1]}` restarts itself as a new "
           "process at 500 s, at 6500 s and before the final stage. Both keep their checkpoint chains, the target's raw rate and incoming input, the all-parcel 20-Hz export and the observer identity check. "
           f"At most {G['workers']} workers with a {gd.get('stagger_s', 300):.0f}-s stagger; {gd.get('rss_ceiling_gb', 45):.0f} GB per worker and {gd.get('rss_sum_ceiling_gb', 70):.0f} GB combined RSS; "
           f"{g['min_free_gb']:.3f} GB of free disk per running record; provisional estimate {g['est_record_s']:.3f} s per record; block budget {g['block_ceiling_s']:.3f} s. These limits are extrapolated from compressed records. "
           "Stop on the first failure with outputs and chains kept; no retry and no resume under this release.", "",
           f"**Launch.** From `manuscript/code/ping`: `caffeinate -i ../.venv/bin/python r1_tdcslong_run.py bench {G['release']} {G['queue_sha256']}`, chained after the gate, output in `bench/logs/run_{G['release']}.stdout`. "
           f"The ledger opened at {hm(op['t0'])} as attempt {op.get('attempt', 1)} with memory level {op.get('memory_level')}; the first record, `{js['job']}`, started at {hm(js['t0'])}. "
           + (f"The deadline of the block is {hm(op['t_end'])}. " if "t_end" in op else "") + "Ledger: `bench/ledger.json`.", "",
           "**After closure.** The pinned `bench-report`: admission of both records, equality of archive arrays and of every retained checkpoint and window between the twins, the attempt counts, the target diagnostic against the whole-record "
           "reference in all ten guarded windows, and the resource evidence, with trajectory and resource verdicts stated apart. Only if it passes, the pinned `gates`, which proposes confirmation budgets and grants no authority to simulate. "
           "Then a verified backup and one closure report to Kaiti. Neither chain is retired without a later explicit decision.", ""]
    open(os.path.join(HERE, "RELEASE_bench.md"), "w").write("\n".join(out)); print(f"wrote RELEASE_bench.md, {sum(len(x.split()) for x in out)} words")


if __name__ == "__main__":
    main()
