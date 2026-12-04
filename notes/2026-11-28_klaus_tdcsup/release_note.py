"""Write the launch record RELEASE_<phase>.md of one phase of the upper-state control U from the gate record and the ledger.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsup/release_note.py <phase>

Every hash, time and measured value in the note is read from launch_gate_<phase>.json (written by launch_gate.py a few seconds before
the launch) and from the block_open and first job_start rows of <phase>/ledger.json. The sentences that name the authorization, the
scope and what follows closure are typed below, one set per phase.
"""
import json, os, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
hm = lambda t: time.strftime("%H:%M:%S", time.localtime(t))
TYPED = dict(
    base=dict(
        title="Upper-state baselines released at {rel}",
        auth=("Authorization: K's instruction of November 28 to execute the whole plan, as recorded in Kaiti's release "
              "(`../2026-11-28_kaiti_tdcsup_review/production_release.md`), and her handoff of 18:38 after her audit (`release_audit.json`, {npins} release pins, "
              "{wpins} worker pins, {rpins} report pins) and her launcher and spectral reviews (commits `88697ae`, `392b831`). This file records the baseline phase only; "
              "each field arm needs its own release."),
        scope=("Two noise-free PING+ records at target {target} ({label}) with its tonic input set to p_U = {pu} s⁻¹ from initialization and no field, at IC 1402 and IC 1401, "
               "on the accepted initial vectors. The increment over the native tonic input is {dp} s⁻¹, equivalent to an offset of {mv:.3f} mV; the rule places the isolated "
               "reference {dist} mV-equivalent inside its upper Hopf point at the native mean incoming input. Each record keeps the all-parcel diagnostic export, the exact stage and "
               "post-step inputs of the target, the Welch densities of rate and incoming input of all 82 parcels from 10 to 130 Hz, and the demodulation at 74.0 Hz."),
        after=("The pinned report of the baseline phase with complete admission; the achieved state of the target (mean incoming input and the distance to the upper Hopf point "
               "that follows from it), the settling evidence and the spectra, for Kaiti's review; then a verified incremental backup of the whole block to a new destination folder. "
               "The backup claim is a verified local copy only. No arm launch follows from this release.")),
)
ARM = dict(
    title="{name} arm of the upper-state control released at {rel}",
    auth=("Authorization: K's instruction of November 28 to execute the whole plan, and Kaiti's release of this phase (audit `{audit}`, {npins} release pins, {wpins} worker pins, {rpins} report pins) "
          "after her acceptance of the U baselines (`../2026-11-28_kaiti_tdcsup_review/base_results/results_review.md`, commit `49d309e`). This file records the phase `{phase}` only."),
    scope=("Two noise-free PING+ records at target {target} ({label}) at the tonic input p_U = {pu} s⁻¹ of the baselines, with a field of {u} mV at that parcel: a shadow interval of 400 s that repeats the baseline, a raised-cosine ramp "
           "from 400 to 600 s, then the plateau. IC 1402 and IC 1401, on the accepted initial vectors, each referenced to the accepted U archive of its initial condition and normalized by that record's mean drive. Each record keeps the "
           "all-parcel diagnostic export, the Welch densities of rate and incoming input of all 82 parcels from 10 to 130 Hz, the demodulation at 74.0 Hz and the chain of state hashes of the shadow interval. Stage inputs are retained on the baselines only."),
    after=("The pinned report of the phase with complete admission and the paired shadow identity; the closure note with the achieved state of the target, its spectral lines with their availability, and the values against U per window; "
           "then a verified incremental backup of the whole block to a new destination folder. The backup claim is a verified local copy only. No other launch follows from this release."))
for _ph, _nm, _u in (("neg", "U−1", "−1.00"), ("pos", "U+1", "+1.00")):
    TYPED[_ph] = {k: (v.replace("{name}", _nm).replace("{u}", _u).replace("{phase}", _ph)) for k, v in ARM.items()}


def pinned_sentence(G):
    """What the gate recorded about pinned files in git, for both forms of the gate record."""
    ch = G["pinned_changed_since_release"]
    if "pinned_uncommitted" in G:                                               # record of the first form of the gate (baseline phase)
        assert not ch and not G["pinned_uncommitted"]; return "No pinned file differs between the release commit and HEAD or is uncommitted;"
    assert not G["pinned_modified_uncommitted"]
    return (f"No tracked pinned file has uncommitted modifications; {len(G['pinned_untracked'])} pinned files are untracked archives and sidecars, bound by their hashes alone; "
            + ("no pinned file differs between the release commit and HEAD;" if not ch else
               f"{len(ch)} pinned file{'s differ' if len(ch) > 1 else ' differs'} between the release commit and HEAD in git ({', '.join('`' + os.path.basename(c) + '`' for c in ch)}), with the audited content on disk;"))


def main():
    phase = sys.argv[1]; G = json.load(open(os.path.join(HERE, f"launch_gate_{phase}.json"))); L = json.load(open(os.path.join(HERE, phase, "ledger.json")))["rows"]
    op = next(r for r in L if r["kind"] == "block_open"); lt = time.localtime(op["t0"]); js = next(r for r in L if r["kind"] == "job_start"); T = TYPED[phase]; g = G["guards"]; tn = G["tonic"]
    assert G["pass_all"] and op["release"] == G["release"] and op["queue_sha"] == G["queue_sha256"] and op["manifest_sha"] == G["manifest_sha256"] and op["git_head"] == G["git_head"] and op["t0"] > G["t"]
    short = lambda h: f"`{h[:8]}…`"; rp = {k.split("/")[-1]: v for k, v in G["report_pins"].items()}
    out = [f"# {T['title'].format(rel=G['release'])}", "",
           f"Klaus, {time.strftime('%B', lt)} {lt.tm_mday}, {time.strftime('%Y, %H:%M %Z', lt)}. " + T["auth"].format(npins=G["release_pins"]["n"], wpins=G["worker_pins"], rpins=len(G["report_pins"]), audit="../" + G["audit"]["path"].split("notes/", 1)[-1]), "",
           f"**Release identity.** Release commit `{G['release_commit']}`, " + ("which is HEAD at launch." if G["git_head"] == G["release_commit"] else f"an ancestor of HEAD at launch, `{G['git_head'][:7]}`.") + f" Queue `{G['queue_sha256']}`; manifest `{G['manifest_sha256']}`; worker driver `r1_tdcsup.py` {short(G['driver_sha256'])}; "
           f"launcher `r1_tdcsup_run.py` {short(G['launcher_sha256'])}; report `r1_tdcsup_report.py` {short(rp['r1_tdcsup_report.py'])}; frozen coordinator `r1_tdcsdose_run.py` {short(op['coordinator_sha256'])}.", "",
           f"**Pins rechecked before launch, {G['time'][11:19]}.** All {G['release_pins']['n']} release pins of `{os.path.basename(G['audit']['path'])}` (SHA-256 {short(G['audit']['sha256'])}) equal the files on disk. " + pinned_sentence(G) + f" {len(G['files_changed_since_release'])} files of any kind changed between the release commit and HEAD. The launcher's own gate, `launch_problems` on this manifest and queue, returned no problem. "
           f"The record of this check is `launch_gate_{phase}.json`, written by `launch_gate.py` in the command that then started the launcher.", "",
           f"**Measured gates at {G['time'][11:19]}.** No other simulation worker and no process of the `r1_tdcs` family; both fixture permissions withdrawn (the flag files of this folder and of `../2026-11-28_klaus_tdcslong/` absent); "
           f"no ledger in `{phase}/`, so no duplicate launch; the production scratch root `{os.path.basename(G['production_scratch'])}` {'did not exist' if not G['production_scratch_exists'] else 'held no file'}; memory level {G['memory_level']} "
           f"(a second start needs {g['memory_level_second_start']}, the floor is {g['memory_level_runtime']}); free disk {G['free_gb']} GB against {G['free_gb_required_per_record']:.0f} GB per running record; mains power.", "",
           "**Scope and controls.** " + T["scope"].format(target=tn["target"], label=tn["label"], pu=tn["p_u_per_s"], dp=tn["dp_per_s"], mv=tn["mv_equivalent"], dist=tn["distance_mv"])
           + f" At most {op['workers']} workers with a {g['stagger_s']:.0f}-s stagger; {g['rss_ceiling_gb']:.0f} GB per worker and {g['rss_sum_ceiling_gb']:.0f} GB combined RSS; memory level {g['memory_level_second_start']} for a second start and "
           f"{g['memory_level_runtime']} as start and runtime floor; {g['min_free_gb']:.0f} GB of free disk per active record; a shared deadline {g['block_ceiling_s']:.0f} s after the ledger opens. Stop on the first failure, evidence kept, no automatic retry.", "",
           f"**Launch.** From `manuscript/code/ping`: `caffeinate -i ../.venv/bin/python r1_tdcsup_run.py run {phase} {G['release']} {G['queue_sha256']}`, output in `{phase}/logs/run_{G['release']}.stdout`. "
           f"The ledger opened at {hm(op['t0'])} with memory level {op['memory_level']} and {op['free_gb']:.1f} GB free; the first record, `{js['job']}`, started at {hm(js['t0'])}. "
           f"The shared deadline is {hm(op['t_end'])}. Ledger: `{phase}/ledger.json`.", "",
           "**After accepted closure.** " + T["after"], ""]
    refused = sorted(f for f in os.listdir(HERE) if f.startswith(f"launch_gate_{phase}_refused_") and f.endswith(".json"))
    if refused:
        parts = []
        for f in refused:
            r = json.load(open(os.path.join(HERE, f))); bad = [k for k, v in r["conditions"].items() if not v]
            parts.append(f"at {r['time'][11:19]} under release `{r['release']}` the gate refused on the condition{'s' if len(bad) > 1 else ''} {', '.join('`' + b + '`' for b in bad)}, with {len(r['release_pins']['mismatches'])} hash mismatches among "
                         f"{r['release_pins']['n']} pins (`{f}`)")
        txt = "; ".join(parts); out[-2:-2] = ["**Earlier refusal before any ledger opened.** " + txt[0].upper() + txt[1:] + ". The refusal came from two git conditions of the gate itself, corrected in commit `79ef319` and re-audited by Kaiti "
                      "(`../2026-11-28_kaiti_tdcsup_review/arm_release/release_neg_gatefix.md`). No simulation ran in that attempt.", ""]
    open(os.path.join(HERE, f"RELEASE_{phase}.md"), "w").write("\n".join(out)); print(f"wrote RELEASE_{phase}.md, {sum(len(x.split()) for x in out)} words")


if __name__ == "__main__":
    main()
