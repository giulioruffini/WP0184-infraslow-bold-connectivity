#!/usr/bin/env python3
"""Suspensions of a block by system sleep, from the macOS power log and the ledger of the block.

This is the reading of notes/2026-11-28_klaus_tdcslong/arm_suspensions.py for any block folder that holds a
ledger.json written by the coordinator r1_tdcsdose_run.py (the sweep block, phase base and phase arm of the
lower-tonic extension). It reads the ledger and nothing else of the block, so it works before any closure or
admission record of the block exists. It imports no simulation module and no file of another block.

Usage, from the repository root:

  python3 notes/2026-12-01_klaus_night_chain/suspensions.py capture <block folder> <excerpt.txt>
      saves the Sleep, Wake and DarkWake lines of `pmset -g log` for the day the block opened and every
      later day, and the lines at which the power source changes between mains and battery
  python3 notes/2026-12-01_klaus_night_chain/suspensions.py report <block folder> <excerpt.txt> <out.json>
      the account: the attempts of the block, the power-log lines inside them, the time asleep inside them,
      the closed-lid intervals, the intervals on battery, and the records that span a sleep entry
  python3 notes/2026-12-01_klaus_night_chain/suspensions.py both <block folder> <output folder>
      capture, then report, into <name>_power_log_<stamp>.txt and <name>_suspensions_<stamp>.json, where
      <name> is the last component of the block folder (sweep, base, arm) and <stamp> the time of the call

Read-only for the block: it writes only the named files, and refuses to overwrite one.

The account holds every field of the account of arm_suspensions.py with the same meaning. A closed-lid interval
runs from a line "Entering Sleep state due to 'Clamshell Sleep'" to the next line of kind Wake; the duration
printed on a Sleep line is the time asleep until the next wake of any kind, so the sum of those durations
inside an interval is the time the machine was asleep, and the rest of the interval is dark wake, in which
processes may run. Added here, because a block can be suspended with the lid open: for every attempt of the
block (a block_open row to the next block_done row, or to the end of the excerpt while the block runs) the
number of lines of each kind inside it, every Sleep entry that overlaps it with its stated reason, and the
time asleep inside it, which is the overlap of each entry's printed duration with the attempt. Times are local
wall-clock times as the log prints them. The sentences of the field `statement` are typed in this script; its
numbers are those of the account.
"""
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys

LINE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) ([+-]\d{4}) (\S+(?: \S+)*?)\s*\t(.*)$")
KINDS = ("Sleep", "Wake", "DarkWake")
SOURCE = re.compile(r"Using (AC|Batt)", re.I)
REASON = re.compile(r"due to '([^']*)'")


def stamp(text, zone):
    return dt.datetime.strptime(text + " " + zone, "%Y-%m-%d %H:%M:%S %z")


def iso(t):
    return None if t is None else dt.datetime.fromtimestamp(t).astimezone().isoformat(timespec="seconds")


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def ledger_rows(block):
    with open(os.path.join(block, "ledger.json")) as f:
        return [r for r in json.load(f)["rows"] if isinstance(r, dict)]


def first_opening(rows):
    opens = [r for r in rows if r.get("kind") == "block_open" and r.get("t0") is not None]
    if not opens:
        raise SystemExit("refused: the ledger holds no block_open row with a time")
    return opens[0]


def capture(block, out):
    first = dt.datetime.fromtimestamp(first_opening(ledger_rows(block))["t0"]).strftime("%Y-%m-%d")
    log = subprocess.run(["pmset", "-g", "log"], capture_output=True, text=True, check=True).stdout.splitlines()
    kept, source = [], None
    for line in log:
        m = LINE.match(line)
        if not m or m.group(1)[:10] < first:
            continue
        s = SOURCE.search(m.group(4))
        new = s.group(1).upper() if s else None
        changed = new is not None and new != source
        if new is not None:
            source = new
        if m.group(3) in KINDS or changed:
            kept.append(line.rstrip())
    now = dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout.strip()
    with open(out, "x") as f:
        f.write(f"# pmset -g log, lines of kind Sleep, Wake or DarkWake and lines at which the power source changes, from {first}; captured {now}\n")
        f.write("# pmset -g batt at capture: " + " | ".join(x.strip() for x in batt.splitlines()) + "\n")
        f.write("\n".join(kept) + "\n")
    print(f"{out}: {len(kept)} lines, captured {now}")
    return out


def parse(raw):
    events = []
    for line in raw.splitlines():
        m = LINE.match(line)
        if m:
            secs = re.search(r"(\d+) secs\s*$", m.group(4))
            s = SOURCE.search(m.group(4))
            why = REASON.search(m.group(4))
            events.append(dict(t=stamp(m.group(1), m.group(2)), kind=m.group(3), text=m.group(4), secs=int(secs.group(1)) if secs else None,
                               source=s.group(1).upper() if s else None, reason=why.group(1) if why else None))
    return events


def closed_lid(events):
    """The closed-lid intervals of arm_suspensions.py, by its rule, and the interval that the excerpt leaves open."""
    lid, cur = [], None
    for e in events:
        if e["kind"] == "Sleep" and "Clamshell Sleep" in e["text"] and cur is None:
            cur = dict(start=e["t"], asleep_s=0, sleep_entries=0)
        if cur is not None and e["kind"] == "Sleep":
            cur["asleep_s"] += e["secs"] or 0
            cur["sleep_entries"] += 1
        if cur is not None and e["kind"] == "Wake":
            cur["end"] = e["t"]
            lid.append(cur)
            cur = None
    return lid, (None if cur is None else dict(start=cur["start"].isoformat(), asleep_s=cur["asleep_s"], note="no Wake line follows in the excerpt"))


def on_battery(events):
    battery, since, last = [], None, None
    for e in events:
        if e["source"] is None:
            continue
        if e["source"] == "BATT" and since is None:
            since = e["t"]
        if e["source"] == "AC" and since is not None:
            battery.append(dict(start=since.isoformat(), end=e["t"].isoformat(), length_s=round((e["t"] - since).total_seconds())))
            since = None
        last = e
    return battery, since, last


def attempts_of(rows):
    """The attempts of the block: every block_open row with the block_done row that follows it, if one does."""
    out, cur = [], None
    for r in rows:
        if r.get("kind") == "block_open":
            cur = dict(attempt=r.get("attempt", len(out) + 1), release=r.get("release"), t_open=r.get("t0"), t_close=None, stopped=None, closed=False, wall_s=None)
            out.append(cur)
        elif r.get("kind") == "block_done" and cur is not None and not cur["closed"]:
            cur.update(t_close=r.get("time"), stopped=r.get("stopped"), closed=True, wall_s=r.get("wall_s"))
    return out


def record_row(job, s, d, asleep_s=None):
    w = None if d is None else d.get("witnesses")
    return dict(job=job, start=iso(s.get("t0")), done=None if d is None else iso(d.get("time")), wall_s=None if d is None or d.get("wall_s") is None else round(d["wall_s"], 1),
                wall_less_asleep_s=None if d is None or d.get("wall_s") is None or asleep_s is None else round(d["wall_s"] - asleep_s, 1),
                timings_s=None if d is None or not isinstance(d.get("timings_s"), dict) else {x: round(v) for x, v in d["timings_s"].items()},
                exit_code=None if d is None else d.get("exit_code"), problems=None if d is None else d.get("problems"),
                witnesses_true=None if not isinstance(w, dict) else sum(bool(v) for v in w.values()), witnesses=None if not isinstance(w, dict) else len(w))


def account(block, src):
    with open(src) as f:
        raw = f.read()
    events = parse(raw)
    rows = ledger_rows(block)
    first = first_opening(rows)
    lid, open_interval = closed_lid(events)
    battery, since, last = on_battery(events)
    starts = {r["job"]: r for r in rows if r.get("kind") == "job_start"}
    done = {r["job"]: r for r in rows if r.get("kind") == "job_done"}
    walls = sorted(r["wall_s"] for r in done.values() if r.get("wall_s") is not None)
    intervals = []
    for k, c in enumerate(lid, 1):
        a, b = c["start"].timestamp(), c["end"].timestamp()
        span = [record_row(job, s, done.get(job), c["asleep_s"]) for job, s in starts.items() if s["t0"] < b and (done.get(job) is None or done[job]["time"] > a)]
        intervals.append(dict(interval=k, start=c["start"].isoformat(), end=c["end"].isoformat(), length_s=round(b - a), asleep_s=c["asleep_s"],
                              dark_wake_s=round(b - a) - c["asleep_s"], sleep_entries=c["sleep_entries"], records=span))
    spanning = {r["job"] for c in intervals for r in c["records"]}
    clear = sorted(d["wall_s"] for j, d in done.items() if j not in spanning and d.get("wall_s") is not None)
    med = lambda v: None if not v else round((v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2, 1)
    summary = lambda v: dict(n=len(v), min=round(v[0], 1), median=med(v), max=round(v[-1], 1)) if v else None
    # ---- every attempt of the block against every line of the excerpt
    end_of_excerpt = events[-1]["t"].timestamp() if events else None
    sleeps = [e for e in events if e["kind"] == "Sleep"]
    attempts, entries = [], []
    for a_ in attempts_of(rows):
        lo = a_["t_open"]
        hi = a_["t_close"] if a_["closed"] else end_of_excerpt
        inside = [e for e in events if e["kind"] in KINDS and lo is not None and hi is not None and lo <= e["t"].timestamp() <= hi]
        asleep = 0.0
        for e in sleeps:
            t0, t1 = e["t"].timestamp(), e["t"].timestamp() + (e["secs"] or 0)
            if lo is None or hi is None or t1 < lo or t0 > hi:
                continue
            part = max(0.0, min(t1, hi) - max(t0, lo))
            asleep += part
            entries.append(dict(attempt=a_["attempt"], time=e["t"].isoformat(), reason=e["reason"], printed_s=e["secs"], inside_the_attempt_s=round(part)))
        attempts.append(dict(attempt=a_["attempt"], release=a_["release"], opened=iso(a_["t_open"]), closed=iso(a_["t_close"]), is_closed=a_["closed"], stopped=a_["stopped"],
                             wall_s=None if a_["wall_s"] is None else round(a_["wall_s"], 1), read_to=iso(hi), lines_inside={k: sum(1 for e in inside if e["kind"] == k) for k in KINDS},
                             asleep_inside_s=round(asleep)))
    by_reason = {}
    for e in entries:
        by_reason[e["reason"] or "no reason printed"] = by_reason.get(e["reason"] or "no reason printed", 0) + 1
    spans_entry = []
    for job, s in starts.items():
        d = done.get(job)
        t0 = s.get("t0")
        t1 = d.get("time") if d is not None else end_of_excerpt
        hit = [e for e in sleeps if t0 is not None and t1 is not None and e["t"].timestamp() + (e["secs"] or 0) >= t0 and e["t"].timestamp() <= t1]
        if hit:
            row = record_row(job, s, d)
            row.update(sleep_entries=len(hit), asleep_inside_s=round(sum(max(0.0, min(e["t"].timestamp() + (e["secs"] or 0), t1) - max(e["t"].timestamp(), t0)) for e in hit)))
            spans_entry.append(row)
    header = raw.splitlines()[0] if raw.startswith("#") else ""
    captured = re.search(r"captured (.*)$", header)
    R = dict(created=dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"), phase=os.path.basename(os.path.normpath(block)), release=first.get("release"), excerpt=os.path.basename(src),
             excerpt_sha256=hashlib.sha256(raw.encode()).hexdigest(), closed_lid_intervals=intervals, closed_lid_total_s=sum(c["length_s"] for c in intervals),
             asleep_total_s=sum(c["asleep_s"] for c in intervals), interval_still_open=open_interval, on_battery_intervals=battery,
             on_battery_since=None if since is None else since.isoformat(), last_source_line=None if last is None else dict(time=last["t"].isoformat(), source=last["source"]),
             records_accepted=len(done), records_spanning_a_closed_lid_interval=len(spanning), wall_s_all=summary(walls), wall_s_not_spanning=summary(clear),
             # ---- added to the account of arm_suspensions.py
             block_folder=os.path.normpath(block), ledger_sha256=sha(os.path.join(block, "ledger.json")), script_sha256=sha(os.path.abspath(__file__)), excerpt_captured=captured.group(1) if captured else None,
             excerpt_lines=len(events), excerpt_first_line=events[0]["t"].isoformat() if events else None, excerpt_last_line=events[-1]["t"].isoformat() if events else None,
             attempts=attempts, block_closed=bool(attempts) and all(a_["is_closed"] for a_ in attempts), lines_inside_the_block={k: sum(a_["lines_inside"][k] for a_ in attempts) for k in KINDS},
             sleep_entries_overlapping_the_block=entries, sleep_reasons=by_reason, asleep_inside_the_block_s=sum(a_["asleep_inside_s"] for a_ in attempts),
             records_spanning_a_sleep_entry=spans_entry, records_started=len(starts))
    R["statement"] = statement(R)
    return R


def statement(R):
    """The account in sentences. Every number is a field of R."""
    plural = lambda k, one, many: f"{k} {one if k == 1 else many}"
    at = R["attempts"]
    li = R["lines_inside_the_block"]
    out = [f"Block `{R['block_folder']}` of release {R['release']}: {plural(len(at), 'attempt', 'attempts')}, "
           + "; ".join(f"attempt {a['attempt']} opened {a['opened']} and " + (f"closed {a['closed']}" + (f", stopped: {a['stopped']}" if a["stopped"] is not None else "") if a["is_closed"] else f"not closed, read to {a['read_to']}") for a in at) + ". "
           f"The excerpt of the power log (`{R['excerpt']}`, {R['excerpt_lines']} lines from {R['excerpt_first_line']} to {R['excerpt_last_line']}, captured {R['excerpt_captured']}) holds, inside the block, "
           f"{li['Sleep']} lines of kind Sleep, {li['Wake']} of kind Wake and {li['DarkWake']} of kind DarkWake."]
    if R["sleep_entries_overlapping_the_block"]:
        out.append(f"{plural(len(R['sleep_entries_overlapping_the_block']), 'Sleep entry overlaps', 'Sleep entries overlap')} the block ("
                   + ", ".join(f"{n} with the reason {k}" for k, n in sorted(R["sleep_reasons"].items())) + f"), and the machine was asleep for {R['asleep_inside_the_block_s']} s inside it. "
                   f"Closed-lid intervals in the excerpt: {len(R['closed_lid_intervals'])}, together {R['closed_lid_total_s']} s of which {R['asleep_total_s']} s asleep"
                   + ("; one more is open at the end of the excerpt" if R["interval_still_open"] else "") + f". {plural(len(R['records_spanning_a_sleep_entry']), 'record spans', 'records span')} a Sleep entry, of {R['records_started']} started and "
                   f"{R['records_accepted']} accepted" + (": " + ", ".join(f"`{r['job']}` ({r['asleep_inside_s']} s asleep inside it)" for r in R["records_spanning_a_sleep_entry"]) if R["records_spanning_a_sleep_entry"] else "") + ".")
    else:
        out.append(f"No Sleep entry overlaps the block, so no time asleep falls inside it, and none of its {R['records_started']} started records spans one.")
    if R["on_battery_intervals"] or R["on_battery_since"]:
        out.append("The excerpt shows battery power " + "; ".join(f"from {b['start']} to {b['end']}" for b in R["on_battery_intervals"])
                   + (("; and " if R["on_battery_intervals"] else "") + f"from {R['on_battery_since']} to its end" if R["on_battery_since"] else "") + ".")
    else:
        out.append("The excerpt shows no interval on battery power.")
    return " ".join(out)


def report(block, src, out):
    R = account(block, src)
    with open(out, "x") as f:
        json.dump(R, f, indent=1)
        f.write("\n")
    print(R["statement"])
    for c in R["closed_lid_intervals"]:
        print(f"interval {c['interval']}: {c['start']} to {c['end']}, {c['length_s']} s, asleep {c['asleep_s']} s, dark wake {c['dark_wake_s']} s")
        for r in c["records"]:
            print("   ", r["job"], "wall", r["wall_s"], "less asleep", r["wall_less_asleep_s"], "exit", r["exit_code"], "problems", r["problems"], "witnesses", r["witnesses_true"], "of", r["witnesses"])
    return R


def both(block, folder):
    name = os.path.basename(os.path.normpath(block))
    tag = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    ex = os.path.join(folder, f"{name}_power_log_{tag}.txt")
    js = os.path.join(folder, f"{name}_suspensions_{tag}.json")
    capture(block, ex)
    report(block, ex, js)
    print("wrote", ex, "and", js)
    return ex, js


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) == 3 and a[0] == "capture":
        capture(a[1], a[2])
    elif len(a) == 4 and a[0] == "report":
        report(a[1], a[2], a[3])
    elif len(a) == 3 and a[0] == "both":
        both(a[1], a[2])
    else:
        sys.exit(__doc__)
