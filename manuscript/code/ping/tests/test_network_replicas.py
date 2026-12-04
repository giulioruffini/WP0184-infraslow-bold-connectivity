"""Replication follow-up driver (network_replicas.py) and the replica keyword of network_full release B."""
import json, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import network_replicas as rpl, network_refine as nr, network_full as nf_, network_compare as nk, network_checkpoint as ck
import noise_ensemble as ne


def test_increments_match_replica_401_construction():
    for name in ("NMM1", "NMM2"):
        h = nk.DT_S[name] / 2
        for depth in (0, 1, 2, 3):
            a, _ = nr.node_increments(name, 3, h, depth=depth)
            b, _ = rpl.node_increments(name, 3, h, depth, 401)
            for m in (5, 17, 1):
                assert np.array_equal(a(m, 1), b(m, 1))
    c, _ = rpl.node_increments("NMM1", 3, 5e-6, 1, 402); d, _ = rpl.node_increments("NMM1", 3, 5e-6, 1, 401)
    assert not np.array_equal(c(10, 1), d(10, 1))
    assert rpl.parent_streams("NMM2", 3, 402)[2] == [20261012, 2, 1, 2, 402, 73]


def test_release_B_defaults_unchanged():
    assert nf_.b_suffix(401) == "" and nf_.b_suffix(402) == "_r402"
    m0 = 0.4978
    R, net, xs, eq = ck.build("NMM1", "osc_nonoise", "chain", True, dict(m_pooled=m0))
    i401 = nk.initial_conditions(R, net, 401); i402 = nk.initial_conditions(R, net, 402)
    e = nf_.expected_B(R, net, "NMM1", m0, "coarse", i401)
    assert e["ic"]["replica"] == 401 and nf_.expected_B(R, net, "NMM1", m0, "coarse", i402, 402)["ic"]["replica"] == 402
    assert i401["phases"] != i402["phases"]


def test_existing_B_cache_reloads_with_default():
    """The accepted 401 integration reloads through the default path, validated against its identity."""
    cal = nf_.calibration("osc_nonoise")
    R, net, o, meta = nf_.integrate_B("NMM1", True, cal["NMM1"], "coarse", nf_.sources())
    assert meta["identity"]["ic"]["replica"] == 401 and o["t"].size == 2_100_000


def test_short_noisy_and_autonomous_paths():
    """Both blocks run end to end on shortened windows into a temporary cache; each sidecar precedes analysis."""
    cal_noise = nf_.calibration("osc_noise"); cal_auto = nf_.calibration("osc_nonoise")
    old = (nf_.A_BURN, nf_.A_RET, nf_.B_BURN, nf_.B_WIN, ne.CACHE, rpl.OUT, ck.OUT)
    with tempfile.TemporaryDirectory() as tmp:
        try:
            nf_.A_BURN, nf_.A_RET, nf_.B_BURN, nf_.B_WIN = 0.02, 0.04, 0.02, 0.02
            ne.CACHE = os.path.join(tmp, "cache"); rpl.OUT = os.path.join(tmp, "out"); ck.OUT = os.path.join(tmp, "ck")
            a, res = rpl.run_noisy(("NMM1", "dt_quarter", 402, cal_noise["NMM1"], {}))
            side = json.load(open(os.path.join(rpl.OUT, "runs", "A_NMM1_dt_quarter_r402.json")))
            assert side["identity"]["replica"] == 402 and side["identity"]["streams"][0][4] == 402
            assert os.path.exists(os.path.join(ne.CACHE, "network_full_A_NMM1_dt_quarter_r402.npz"))
            assert "arms" in res and len(res["blocks"]) == 4
            _, out = nf_.run_B(("NMM2", True, cal_auto["NMM2"], {}, 403))
            assert out["replica"] == 403
            assert os.path.exists(os.path.join(ne.CACHE, "network_full_B_NMM2_G_coarse_r403.npz"))
            assert os.path.exists(os.path.join(tmp, "ck", "full_duration_B_runs", "B_NMM2_G_fine_r403.json"))
        finally:
            nf_.A_BURN, nf_.A_RET, nf_.B_BURN, nf_.B_WIN, ne.CACHE, rpl.OUT, ck.OUT = old


if __name__ == "__main__":
    for f in (test_increments_match_replica_401_construction, test_release_B_defaults_unchanged,
              test_existing_B_cache_reloads_with_default, test_short_noisy_and_autonomous_paths):
        f(); print(f.__name__, "ok")
