"""Overnight summary checks (no neural integration): an otherwise-passing pair with one changed low-band flag is a
FAIL under the frozen compare_steps rule, as used by network82_overnight_summary; the per-region E_cadence from archived
coefficients equals network_full.e_cadence on the underlying series."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
import network82_overnight_summary as osum, network82_auto as au


def main(record):
    res = dict(checks={})
    def check(name, ok, **kw):
        res["checks"][name] = dict(status="pass" if ok else "FAIL", **kw); print(name, res["checks"][name]["status"], kw if kw else "")
    rng = np.random.default_rng(2); N, nb = 4, 91
    F = rng.normal(size=(N, nb)) + 1j * rng.normal(size=(N, nb)); var = np.full(N, 1e9)
    st = au.stats_from_coeffs(F, 1e-3, var)                    # all flagged low-band (variance huge) except where changed
    var2 = var.copy(); var2[2] = 1e-30
    st2 = au.stats_from_coeffs(F, 1e-3, var2)
    def wrap(s):
        return dict(arms=dict(X=dict(rate=s, drive={}, bold={})), modal={}, _series={})
    same = au.ck.compare_steps(wrap(st), wrap(st))
    chg = au.ck.compare_steps(wrap(st), wrap(st2))
    check("identical_flags_not_FAIL", same["overall"] != "FAIL", overall=same["overall"])
    check("changed_flag_is_FAIL", chg["overall"] == "FAIL" and chg["flag_changed_unresolved"] == ["X/rate/node2"], overall=chg["overall"], changed=chg["flag_changed_unresolved"])
    t05 = (np.arange(400_000) + 1) * 5e-4; t1 = t05[1::2]
    y05 = np.sin(2 * np.pi * 0.05 * t05) + 0.1 * np.sin(2 * np.pi * 0.07 * t05 + 1); y1 = y05[1::2] * (1 + 1e-6)
    from network82_auto import nfu
    c05, _, _ = nfu.hann_coeffs(y05, 5e-4); F1, _, sc, _ = au.spec(y1, 1e-3)
    n1 = y1.size
    e_arch = float(np.sqrt(sc * n1 * n1 * np.sum(np.abs(c05 - F1 / n1) ** 2)))
    e_ref = nfu.e_cadence(y05, y1)
    check("archived_cadence_equals_e_cadence", abs(e_arch - e_ref) / e_ref < 1e-10, e_arch=e_arch, e_ref=e_ref)
    res["overall"] = "pass" if all(c["status"] == "pass" for c in res["checks"].values()) else "FAIL"
    json.dump(res, open(record, "w"), indent=1, default=str)
    return res["overall"] == "pass"


if __name__ == "__main__":
    sys.exit(0 if main(sys.argv[1]) else 1)
