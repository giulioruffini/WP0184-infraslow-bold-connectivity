"""Read-only diagnostic on Stage-1 cycle records: fixed 5-s block means versus integer-cycle means.

block_stats in r1_stage1.py averages the raw rate over the fixed windows [40,45), [45,50), [50,55)
and [55,60) (sample k at raw_t0 + (k+1) dt with raw_t0 = 40 - dt). A 5-s window holds a non-integer
number of cycles, and the leftover fraction biases the window mean by an amount of order
(amplitude x fraction) / (number of cycles). This script re-averages each window between its first
and last upward crossing of the whole-record mean, so over complete cycles only, with the trapezoid
rule and interpolated endpoints, as cycle_mean does over [40,60). It writes nothing.

Usage: python stage1_partial_cycle_check.py <records_dir> <case_id> [<case_id> ...]
Run on 2026-10-18 from notes/2026-10-17_klaus_R1; output recorded in stage1_report.md.
"""
import sys
import numpy as np

BLOCKS = ((40.0, 45.0), (45.0, 50.0), (50.0, 55.0), (55.0, 60.0))


def crossings_mean(t, y, lo, hi, level):
    m = (t >= lo) & (t < hi)
    tt, yy = t[m], y[m]
    s = yy - level
    up = np.where((s[:-1] < 0) & (s[1:] >= 0))[0]
    if up.size < 2:
        return np.nan, 0
    tc = tt[up] - s[up] / (s[up + 1] - s[up]) * (tt[up + 1] - tt[up])
    a, b = tc[0], tc[-1]
    inside = (tt > a) & (tt < b)
    T = np.concatenate([[a], tt[inside], [b]])
    Y = np.concatenate([[np.interp(a, tt, yy)], yy[inside], [np.interp(b, tt, yy)]])
    return float(np.trapezoid(Y, T) / (b - a)), int(up.size - 1)


def rel(a, b):
    return abs(a - b) / max(abs(a), abs(b))


def main(base, cases):
    for case in cases:
        z = np.load(f"{base}/{case}.npz")
        raw = z["raw"]
        dt = {"0.5ms": 5e-4, "0.25ms": 2.5e-4, "0.0625ms": 6.25e-5}[case.split("_dt")[1]]
        t = (40.0 - dt) + (np.arange(raw.size) + 1) * dt
        level = raw.mean()
        print(f"== {case}: n={raw.size} dt={dt} whole-record mean={level:.9f}")
        fixed, integer = [], []
        for lo, hi in BLOCKS:
            m = (t >= lo) & (t < hi)
            fm = float(raw[m].mean())
            im, ncyc = crossings_mean(t, raw, lo, hi, level)
            fixed.append(fm); integer.append(im)
            print(f"   [{lo:.0f},{hi:.0f})  fixed-window mean {fm:.9f}   integer-cycle mean {im:.9f} over {ncyc} cycles")
        print(f"   fixed-window:  rel(blk2,blk3) {rel(fixed[-2], fixed[-1]):.3e}   max spread {max(rel(a, b) for a in fixed for b in fixed):.3e}")
        print(f"   integer-cycle: rel(blk2,blk3) {rel(integer[-2], integer[-1]):.3e}   max spread {max(rel(a, b) for a in integer for b in integer):.3e}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
