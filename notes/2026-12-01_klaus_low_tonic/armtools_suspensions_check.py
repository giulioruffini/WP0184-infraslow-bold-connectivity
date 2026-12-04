"""Exercise of notes/2026-12-01_klaus_night_chain/suspensions.py on ledgers and power-log excerpts that exist; writes armtools_suspensions.json.

    manuscript/code/.venv/bin/python -B notes/2026-12-01_klaus_low_tonic/armtools_suspensions_check.py <scratch folder>

No block of the extension exists, so the reading runs on stand-ins, all read where they lie and none written:
    regression      the two excerpts that arm_suspensions.py captured for phase arm of the completed study, with its ledger: every field
                    of the account of arm_suspensions.py that does not depend on the state of the ledger at the time must be equal in
                    the new account, and for the account taken after the block closed every field must be equal
    other ledgers   the three closed blocks of the closing-edge control, whose launcher is the source of the sweep's launcher, and phase
                    base of the completed study, each read from its ledger alone with the newest excerpt of the completed study
    live capture    `both` on the block of two baselines that the fixture of this block launched, interrupted and resumed today
                    (two attempts in one ledger, in the scratch folder of the fixture): a capture of the power log of this machine
                    and its account, written into the scratch folder given as argument
    open block      a copy of the ledger of phase arm of the completed study without its closing row, in the scratch folder: the block is
                    read as not closed, to the end of the excerpt, with the same lines inside it
    refusals        a second write of the same files, and a folder without a ledger
It imports no simulation module. Every number of the record is computed here.
"""
import hashlib, importlib.util, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); TOOL = os.path.join(ROOT, "notes", "2026-12-01_klaus_night_chain", "suspensions.py"); STUDY = "notes/2026-11-28_klaus_tdcslong"
OLD = ("created", "phase", "release", "excerpt", "excerpt_sha256", "closed_lid_intervals", "closed_lid_total_s", "asleep_total_s", "interval_still_open", "on_battery_intervals", "on_battery_since", "last_source_line", "records_accepted",
       "records_spanning_a_closed_lid_interval", "wall_s_all", "wall_s_not_spanning")
LEDGER_FREE = ("phase", "release", "excerpt", "excerpt_sha256", "closed_lid_total_s", "asleep_total_s", "interval_still_open", "on_battery_intervals", "on_battery_since", "last_source_line")   # fields that the later ledger cannot change
FIXTURE_BLOCK = "manuscript/code/ping/cache_noise_ensemble/r1_scratch/fixture_tdcslow/resume_block"
sha = lambda p: hashlib.sha256(open(os.path.join(ROOT, p), "rb").read()).hexdigest()


def main(scratch):
    sys.dont_write_bytecode = True; os.chdir(ROOT); spec = importlib.util.spec_from_file_location("suspensions", TOOL); T = importlib.util.module_from_spec(spec); spec.loader.exec_module(T)
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), tool="notes/2026-12-01_klaus_night_chain/suspensions.py", tool_sha256=sha("notes/2026-12-01_klaus_night_chain/suspensions.py"), script_sha256=hashlib.sha256(open(os.path.abspath(__file__), "rb").read()).hexdigest(),
               source="notes/2026-11-28_klaus_tdcslong/arm_suspensions.py", source_sha256=sha(f"{STUDY}/arm_suspensions.py"), checks={})
    # ---- regression against the two accounts of the completed study
    reg = {}
    for tag in ("20261130-153207", "20261130-201211"):
        old = json.load(open(f"{STUDY}/arm_suspensions_{tag}.json")); new = T.account(f"{STUDY}/arm", f"{STUDY}/arm_power_log_{tag}.txt"); differ = [k for k in OLD if k != "created" and new.get(k) != old.get(k)]
        strip = lambda iv: [{k: v for k, v in c.items() if k != "records"} for c in iv]; closed_after = old["records_accepted"] == new["records_accepted"]
        reg[tag] = dict(old_account_sha256=sha(f"{STUDY}/arm_suspensions_{tag}.json"), excerpt_sha256=new["excerpt_sha256"], fields_compared=len(OLD) - 1, fields_that_differ=differ, records_accepted_then=old["records_accepted"], records_accepted_now=new["records_accepted"],
                        intervals_equal_without_their_records=bool(strip(new["closed_lid_intervals"]) == strip(old["closed_lid_intervals"])), ledger_free_fields_equal=bool(all(new.get(k) == old.get(k) for k in LEDGER_FREE)),
                        closed_lid_intervals=len(new["closed_lid_intervals"]), closed_lid_total_s=new["closed_lid_total_s"], asleep_total_s=new["asleep_total_s"], records_spanning=new["records_spanning_a_closed_lid_interval"],
                        added=dict(attempts=len(new["attempts"]), lines_inside_the_block=new["lines_inside_the_block"], sleep_entries=len(new["sleep_entries_overlapping_the_block"]), sleep_reasons=new["sleep_reasons"],
                                   asleep_inside_the_block_s=new["asleep_inside_the_block_s"], records_spanning_a_sleep_entry=len(new["records_spanning_a_sleep_entry"])),
                        ok=bool(strip(new["closed_lid_intervals"]) == strip(old["closed_lid_intervals"]) and all(new.get(k) == old.get(k) for k in LEDGER_FREE) and (differ == [] if closed_after else True)))
    out["checks"]["regression"] = dict(reg, pass_=bool(all(v["ok"] for v in reg.values()) and reg["20261130-201211"]["fields_that_differ"] == []))
    # ---- other closed ledgers of the same coordinator, each from its ledger alone
    oth = {}
    for b in ("notes/2026-11-28_klaus_tdcsup/base", "notes/2026-11-28_klaus_tdcsup/pos", "notes/2026-11-28_klaus_tdcsup/neg", f"{STUDY}/base"):
        before = sha(f"{b}/ledger.json"); a = T.account(b, f"{STUDY}/arm_power_log_20261130-201211.txt")
        oth[b] = dict(release=a["release"], attempts=len(a["attempts"]), block_closed=a["block_closed"], records_started=a["records_started"], records_accepted=a["records_accepted"], lines_inside_the_block=a["lines_inside_the_block"],
                      asleep_inside_the_block_s=a["asleep_inside_the_block_s"], wall_s_all=a["wall_s_all"], excerpt_covers_the_block=bool(a["excerpt_first_line"][:19] <= a["attempts"][0]["opened"][:19]), ledger_unchanged=bool(sha(f"{b}/ledger.json") == before == a["ledger_sha256"]),
                      ok=bool(a["block_closed"] and a["records_accepted"] == a["records_started"] > 0 and isinstance(a["statement"], str) and sha(f"{b}/ledger.json") == before))
    out["checks"]["other_ledgers"] = dict(oth, note="the excerpt of November 30 begins after these blocks ran, so their counts of lines are zero by construction; the check is that the reading runs on these ledgers from the ledger alone",
                                          pass_=bool(all(v["ok"] for v in oth.values())))
    # ---- a capture of today and its account, on the block that the fixture launched, interrupted and resumed
    before = sha(f"{FIXTURE_BLOCK}/ledger.json"); ex, js = T.both(FIXTURE_BLOCK, scratch); a = json.load(open(js)); raw = open(ex).read()
    live = dict(block=FIXTURE_BLOCK, excerpt=ex, excerpt_sha256=hashlib.sha256(raw.encode()).hexdigest(), account=js, account_sha256=hashlib.sha256(open(js, "rb").read()).hexdigest(), attempts=[{k: x[k] for k in ("attempt", "opened", "closed", "is_closed", "stopped", "lines_inside", "asleep_inside_s")} for x in a["attempts"]],
                excerpt_lines=a["excerpt_lines"], lines_inside_the_block=a["lines_inside_the_block"], asleep_inside_the_block_s=a["asleep_inside_the_block_s"], records_started=a["records_started"], records_accepted=a["records_accepted"],
                closed_lid_intervals=len(a["closed_lid_intervals"]), on_battery_intervals=len(a["on_battery_intervals"]), statement=a["statement"], ledger_unchanged=bool(sha(f"{FIXTURE_BLOCK}/ledger.json") == before == a["ledger_sha256"]))
    live["ok"] = bool(a["excerpt_sha256"] == live["excerpt_sha256"] and len(a["attempts"]) >= 2 and a["block_closed"] and live["ledger_unchanged"] and a["phase"] == "resume_block")
    out["checks"]["live_capture"] = dict(live, pass_=live["ok"])
    # ---- a block that is still open: the ledger of phase arm of the completed study without its block_done row, as a copy in the scratch folder
    ob = os.path.join(scratch, "open_block", "arm"); os.makedirs(ob, exist_ok=True); L = json.load(open(f"{STUDY}/arm/ledger.json")); L["rows"] = [r for r in L["rows"] if r.get("kind") != "block_done"]; json.dump(L, open(os.path.join(ob, "ledger.json"), "w"))
    a = T.account(ob, f"{STUDY}/arm_power_log_20261130-201211.txt"); full = T.account(f"{STUDY}/arm", f"{STUDY}/arm_power_log_20261130-201211.txt")
    opn = dict(block_closed=a["block_closed"], attempt=[{k: x[k] for k in ("is_closed", "closed", "read_to", "lines_inside", "asleep_inside_s")} for x in a["attempts"]], excerpt_last_line=a["excerpt_last_line"],
               lines_inside_the_closed_block=full["lines_inside_the_block"], asleep_inside_the_closed_block_s=full["asleep_inside_the_block_s"], records_spanning_a_sleep_entry=len(a["records_spanning_a_sleep_entry"]), statement_says_not_closed="not closed, read to" in a["statement"])
    opn["ok"] = bool(a["block_closed"] is False and a["attempts"][0]["is_closed"] is False and a["attempts"][0]["read_to"][:19] == a["excerpt_last_line"][:19] and a["lines_inside_the_block"] == full["lines_inside_the_block"]
                     and a["asleep_inside_the_block_s"] == full["asleep_inside_the_block_s"] and opn["statement_says_not_closed"])
    out["checks"]["open_block"] = dict(opn, pass_=opn["ok"])
    # ---- refusals
    ref = {}
    try:
        T.report(FIXTURE_BLOCK, ex, js); ref["second_write_of_an_account"] = dict(refused=False)
    except FileExistsError as e:
        ref["second_write_of_an_account"] = dict(refused=True, reason=type(e).__name__)
    try:
        T.account(scratch, ex); ref["folder_without_a_ledger"] = dict(refused=False)
    except (FileNotFoundError, SystemExit) as e:
        ref["folder_without_a_ledger"] = dict(refused=True, reason=type(e).__name__)
    r = subprocess.run([sys.executable, "-B", TOOL], capture_output=True, text=True); ref["no_argument_prints_the_usage"] = dict(refused=bool(r.returncode != 0 and "Usage" in (r.stderr + r.stdout)), code=r.returncode)
    out["checks"]["refusals"] = dict(ref, pass_=bool(all(v["refused"] for v in ref.values())))
    out["pass_all"] = bool(all(v["pass_"] for v in out["checks"].values())); json.dump(out, open(os.path.join(HERE, "armtools_suspensions.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v["pass_"] for k, v in out["checks"].items()})); print("pass_all", out["pass_all"]); return out


if __name__ == "__main__":
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        sys.exit(__doc__)
    sys.exit(0 if main(os.path.abspath(sys.argv[1]))["pass_all"] else 1)
