"""Rejection guards of the analysis-only replay review on a small synthetic record."""
import copy, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import network_replay_review as rv, network_replay as rp


def _record():
    meta = dict(name="NMM1", level="dt_quarter", dt_s=2.5e-6, m=1.5, G=0.38, sigma_native=0.03, burn_s=0.002, retained_s=0.003,
                streams=[[1, 2]], bridge_suffixes=[[271828]], initial=dict(x=[[0.1, 0.2]]), store_s=1e-3, diag_s=5e-4)
    exp = {k: v for k, v in meta.items() if k != "initial"}; exp["initial_x"] = [[0.1, 0.2]]
    t = (np.arange(5) + 1) * 1e-3; td = (np.arange(10) + 1) * 5e-4
    arrays = dict(t=t, td=td, x=np.zeros((2, 5)), retained=(t >= 0.002 - 1e-12) & (t < 0.005 - 1e-12),
                  retained_d=(td >= 0.002 - 1e-12) & (td < 0.005 - 1e-12))
    shapes = dict(t=(5,), td=(10,), x=(2, 5), retained=(5,), retained_d=(10,))
    run = dict(cache=dict(sha256="ab", bytes=10), launch=dict(dt_s=2.5e-6, level="dt_quarter"))
    return arrays, meta, run, dict(sha256="ab", bytes=10), exp, shapes


def _rejects(args):
    try:
        rv.validate(*args)
    except ValueError:
        return True
    return False


def test_validate_accepts_and_rejects():
    base = _record()
    rv.validate(*base)
    cases = []
    a = copy.deepcopy(base); a[3]["sha256"] = "cd"; cases.append(a)                     # hash
    a = copy.deepcopy(base); a[3]["bytes"] = 11; cases.append(a)                        # size
    a = copy.deepcopy(base); a[1]["m"] = 1.5000001; cases.append(a)                     # identity
    a = copy.deepcopy(base); a[1]["initial"]["x"] = [[0.1, 0.3]]; cases.append(a)       # initial condition
    a = copy.deepcopy(base); a[1]["streams"] = [[1, 3]]; cases.append(a)                # streams
    a = copy.deepcopy(base); a[2]["launch"]["level"] = "dt_eighth"; cases.append(a)     # run JSON vs cache
    a = copy.deepcopy(base); a[0]["x"] = np.zeros((2, 4)); cases.append(a)              # shape
    a = copy.deepcopy(base); a[0]["x"][0, 1] = np.nan; cases.append(a)                  # finiteness
    a = copy.deepcopy(base); a[0]["retained"][0] = True; cases.append(a)                # retained grid
    a = copy.deepcopy(base); a[0]["td"] = a[0]["td"] * 1.001; cases.append(a)           # storage grid
    assert all(_rejects(c) for c in cases)


def test_source_pins_checked():
    orig = rp.sources
    try:
        rp.sources = lambda: dict(orig(), **{"network_replay.py": "0" * 64})
        try:
            rv.check_sources(); raise AssertionError("changed source accepted")
        except ValueError:
            pass
    finally:
        rp.sources = orig
    rv.check_sources()


if __name__ == "__main__":
    for f in (test_validate_accepts_and_rejects, test_source_pins_checked):
        f(); print(f.__name__, "ok")
