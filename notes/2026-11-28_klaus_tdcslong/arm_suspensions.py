#!/usr/bin/env python3
"""Suspensions of a running block by system sleep, from the macOS power log and the block ledger.

Usage, from the repository root:

  python3 notes/2026-11-28_klaus_tdcslong/arm_suspensions.py capture <excerpt.txt>
      saves the Sleep, Wake and DarkWake lines of `pmset -g log` for the day the block opened and every
      later day, and the lines at which the power source changes between mains and battery
  python3 notes/2026-11-28_klaus_tdcslong/arm_suspensions.py report <excerpt.txt> <out.json> [phase]
      the closed-lid intervals, the intervals on battery, and the ledger records that span a closed-lid interval

Read-only for the block: it reads <phase>/ledger.json (default phase: arm) and writes only the named files.
A closed-lid interval runs from a line "Entering Sleep state due to 'Clamshell Sleep'" to the next line of
kind Wake. The duration printed on a Sleep line is the time asleep until the next wake of any kind, so the
sum of those durations inside an interval is the time the machine was asleep; the rest of the interval is
dark wake, in which processes may run. Times are local wall-clock times as the log prints them.
"""
import datetime as dt
import hashlib
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LINE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}) ([+-]\d{4}) (\S+(?: \S+)*?)\s*\t(.*)$")
KINDS = ("Sleep", "Wake", "DarkWake")
SOURCE = re.compile(r"Using (AC|Batt)", re.I)


def stamp(text, zone):
    return dt.datetime.strptime(text + " " + zone, "%Y-%m-%d %H:%M:%S %z")


def ledger_rows(phase):
    with open(os.path.join(HERE, phase, "ledger.json")) as f:
        return json.load(f)["rows"]


def capture(out, phase):
    first = dt.datetime.fromtimestamp(ledger_rows(phase)[0]["t0"]).strftime("%Y-%m-%d")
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


def report(src, out, phase):
    with open(src) as f:
        raw = f.read()
    events = []
    for line in raw.splitlines():
        m = LINE.match(line)
        if m:
            secs = re.search(r"(\d+) secs\s*$", m.group(4))
            s = SOURCE.search(m.group(4))
            events.append(dict(t=stamp(m.group(1), m.group(2)), kind=m.group(3), text=m.group(4), secs=int(secs.group(1)) if secs else None,
                               source=s.group(1).upper() if s else None))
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
    open_interval = None if cur is None else dict(start=cur["start"].isoformat(), asleep_s=cur["asleep_s"], note="no Wake line follows in the excerpt")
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
    rows = ledger_rows(phase)
    starts = {r["job"]: r for r in rows if r["kind"] == "job_start"}
    done = {r["job"]: r for r in rows if r["kind"] == "job_done"}
    walls = sorted(r["wall_s"] for r in done.values())
    intervals = []
    for k, c in enumerate(lid, 1):
        a, b = c["start"].timestamp(), c["end"].timestamp()
        span = []
        for job, s in starts.items():
            d = done.get(job)
            if s["t0"] < b and (d is None or d["time"] > a):
                span.append(dict(job=job, start=dt.datetime.fromtimestamp(s["t0"]).astimezone().isoformat(timespec="seconds"),
                                 done=None if d is None else dt.datetime.fromtimestamp(d["time"]).astimezone().isoformat(timespec="seconds"),
                                 wall_s=None if d is None else round(d["wall_s"], 1), wall_less_asleep_s=None if d is None else round(d["wall_s"] - c["asleep_s"], 1),
                                 timings_s=None if d is None else {x: round(v) for x, v in d["timings_s"].items()},
                                 exit_code=None if d is None else d["exit_code"], problems=None if d is None else d["problems"],
                                 witnesses_true=None if d is None else sum(bool(v) for v in d["witnesses"].values()), witnesses=None if d is None else len(d["witnesses"])))
        intervals.append(dict(interval=k, start=c["start"].isoformat(), end=c["end"].isoformat(), length_s=round(b - a), asleep_s=c["asleep_s"],
                              dark_wake_s=round(b - a) - c["asleep_s"], sleep_entries=c["sleep_entries"], records=span))
    spanning = {r["job"] for c in intervals for r in c["records"]}
    clear = sorted(d["wall_s"] for j, d in done.items() if j not in spanning)
    med = lambda v: None if not v else round((v[(len(v) - 1) // 2] + v[len(v) // 2]) / 2, 1)
    R = dict(created=dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"), phase=phase, release=rows[0]["release"], excerpt=os.path.basename(src),
             excerpt_sha256=hashlib.sha256(raw.encode()).hexdigest(), closed_lid_intervals=intervals, closed_lid_total_s=sum(c["length_s"] for c in intervals),
             asleep_total_s=sum(c["asleep_s"] for c in intervals), interval_still_open=open_interval, on_battery_intervals=battery,
             on_battery_since=None if since is None else since.isoformat(), last_source_line=None if last is None else dict(time=last["t"].isoformat(), source=last["source"]),
             records_accepted=len(done), records_spanning_a_closed_lid_interval=len(spanning), wall_s_all=dict(n=len(walls), min=round(walls[0], 1), median=med(walls), max=round(walls[-1], 1)) if walls else None,
             wall_s_not_spanning=dict(n=len(clear), min=round(clear[0], 1), median=med(clear), max=round(clear[-1], 1)) if clear else None)
    with open(out, "x") as f:
        json.dump(R, f, indent=1)
        f.write("\n")
    print(json.dumps({k: v for k, v in R.items() if k != "closed_lid_intervals"}, indent=1))
    for c in intervals:
        print(f"interval {c['interval']}: {c['start']} to {c['end']}, {c['length_s']} s, asleep {c['asleep_s']} s, dark wake {c['dark_wake_s']} s")
        for r in c["records"]:
            print("   ", r["job"], "wall", r["wall_s"], "less asleep", r["wall_less_asleep_s"], "exit", r["exit_code"], "problems", r["problems"], "witnesses", r["witnesses_true"], "of", r["witnesses"])


if __name__ == "__main__":
    a = sys.argv[1:]
    if len(a) >= 2 and a[0] == "capture":
        capture(a[1], a[2] if len(a) > 2 else "arm")
    elif len(a) >= 3 and a[0] == "report":
        report(a[1], a[2], a[3] if len(a) > 3 else "arm")
    else:
        sys.exit(__doc__)
