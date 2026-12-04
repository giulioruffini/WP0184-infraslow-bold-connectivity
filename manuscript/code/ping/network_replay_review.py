"""Analysis-only review of the four receiver-replay runs (Kaiti's review of b27b992, 2026-10-13 09:59).

No integration. Reloads the unchanged caches and per-run JSON of network_replay.py, recomputes the analysis with the
launched code (checking it against the run JSON), and writes
  replay_accumulators.json  run-level accumulator metadata available at this checkpoint
  replay_review.json        analysis grid and boundary conventions, raw step checks with distinct
                            pass / FAIL / UNASSESSED / failed-normalization statuses, the primary neural verdict
                            for the paired response, and the secondary observation checks beside it.
Thresholds and scientific settings are those of release 505a53a.

    ../.venv/bin/python network_replay_review.py
"""
import json, os
import numpy as np
import network_replay as rp, network_full as nf_, network_compare as nk, network_checkpoint as ck, noise_compare as nc
import noise_ensemble as ne
from noise_refine import sha

BOUND = 0.01


def status(x):
    return "UNASSESSED" if x is None else ("pass" if x < BOUND else "FAIL")


def rel(a, b):
    return abs(a - b) / abs(b) if b != 0 else None


def check_sources():
    """Pinned launch sources (launch_provenance.json) must equal the files the analysis is about to import."""
    pins = json.load(open(os.path.join(rp.OUT, "launch_provenance.json")))["source_sha256_at_b27b992"]
    now = rp.sources()
    bad = [f for f in pins if now.get(f) != pins[f]]
    if bad or set(now) != set(pins):
        raise ValueError(f"launched sources changed since b27b992: {bad or sorted(set(now) ^ set(pins))}")
    return pins


def expected_record(name, level):
    R, net, dt, _, _, init, m_pooled, sig = rp.setup(name, level)
    nout = int(round((rp.BURN + rp.RET) / nk.STORE_S)); ndg = int(round((rp.BURN + rp.RET) / rp.DIAG_S))
    nst = 6 if name == "NMM2" else 3
    meta = dict(name=name, level=level, dt_s=dt, m=m_pooled, G=net["G"], sigma_native=sig, burn_s=rp.BURN, retained_s=rp.RET,
                streams=rp.nr.parent_streams(name, 3), bridge_suffixes=rp.nr.BRIDGE_SUFFIXES[:rp.nr.LEVELS[level]],
                initial_x=np.asarray(init["x"]).tolist(), store_s=nk.STORE_S, diag_s=rp.DIAG_S)
    shapes = dict(t=(nout,), f=(2, 3, nout), zp=(3, nout), rs=(4, nout), zs=(4, nout), tobs=(3, nout), td=(ndg,),
                  diag=(nst, ndg), retained=(nout,), retained_d=(ndg,))
    return meta, shapes, (R, net, dt, sig)


def validate(arrays, meta, run, cache_now, exp_meta, exp_shapes):
    """Reject a record whose identity, hashes, shapes, finiteness or retained grids differ from the launched one."""
    if cache_now["sha256"] != run["cache"]["sha256"] or cache_now["bytes"] != run["cache"]["bytes"]:
        raise ValueError("cache hash or size differs from the run record")
    got = dict(meta, initial_x=meta["initial"]["x"])
    for k, v in exp_meta.items():
        same = got.get(k) == json.loads(json.dumps(v))          # exact: the cache meta is the JSON of the same values
        if not same:
            raise ValueError(f"cached metadata {k} differs from the launched setup")
    if run["launch"]["dt_s"] != meta["dt_s"] or run["launch"]["level"] != meta["level"]:
        raise ValueError("run JSON and cache metadata disagree")
    for k, shp in exp_shapes.items():
        if k not in arrays or arrays[k].shape != shp:
            raise ValueError(f"array {k} missing or with shape other than {shp}")
        if arrays[k].dtype != bool and not np.all(np.isfinite(arrays[k])):
            raise ValueError(f"array {k} is not finite")
    for t, r, step in ((arrays["t"], arrays["retained"], meta["store_s"]), (arrays["td"], arrays["retained_d"], meta["diag_s"])):
        if not np.allclose(t, (np.arange(t.size) + 1) * step, rtol=0, atol=1e-9):
            raise ValueError("timestamps differ from the launched storage grid")
        want = (t >= meta["burn_s"] - 1e-12) & (t < meta["burn_s"] + meta["retained_s"] - 1e-12)
        if not np.array_equal(r, want) or r.sum() != int(round(meta["retained_s"] / step)):
            raise ValueError("retained grid differs from the launched window")


def load(name, level):
    path = os.path.join(ne.CACHE, f"network_replay_{name}_{level}.npz")
    run = json.load(open(os.path.join(rp.OUT, f"run_{name}_{level}.json")))
    cache = dict(path=os.path.relpath(path, rp.HERE), sha256=sha(path), bytes=os.path.getsize(path), recorded_sha256=run["cache"]["sha256"])
    z = np.load(path); o = {k: z[k] for k in z.files if k != "meta"}; meta = json.loads(str(z["meta"]))
    exp_meta, exp_shapes, setup = expected_record(name, level)
    validate(o, meta, run, cache, exp_meta, exp_shapes)
    o.update(input_mean=run["input_mean"], extrema=run["extrema"], identity_max_abs=run["identity_max_abs"],
             filter_states_initial=run["filter_states_initial"])
    return o, run, cache, setup


def grid(o):
    keep, kd = o["retained"], o["retained_d"]
    n = int(keep.sum()); f = np.fft.rfftfreq(n, nk.STORE_S); sel = nc.band_bins(f, nf_.BAND)
    return dict(store_s=nk.STORE_S, diag_s=rp.DIAG_S, retained_window_s=[rp.BURN, rp.BURN + rp.RET],
                retained_samples_1ms=n, retained_samples_diag=int(kd.sum()),
                first_last_retained_t_s=[float(o["t"][keep][0]), float(o["t"][keep][-1])],
                primary_band_bins_hz=dict(n=int(sel.sum()), first=float(f[sel][0]), last=float(f[sel][-1]), spacing=float(f[1] - f[0])),
                boundary_conventions=("Primary band 0.01-0.1 Hz is closed: bins with centers in [0.01, 0.1] (1e-6-bin tolerance), "
                                      "so 0.1 Hz is included. Input spectral bands are half-open [lo, hi) with DC excluded, except "
                                      "the last, [25, 500] Hz, which is closed; the 0.01-0.1 input band therefore excludes the 0.1-Hz "
                                      "bin, which falls in 0.1-0.5."))


def primary(c, f, sc, sf, cp):
    rc, rf = c["rate"], f["rate"]
    resolved = not (rc["low_band_fraction"][cp] or rf["low_band_fraction"][cp])
    chk = dict(rate_power_rel=rel(rc["band_power"][cp], rf["band_power"][cp]) if resolved else None,
               rate_mean_rel=rel(rc["mean_per_s"][cp], rf["mean_per_s"][cp]),
               modal_mean_rel=rel(c["modal"][cp]["mean"], f["modal"][cp]["mean"]),
               acf_abs=float(np.max(np.abs(np.array(sc[cp]) - np.array(sf[cp])))))
    out = {k: dict(value=v, status=status(v)) for k, v in chk.items()}
    if not resolved:
        out["rate_power_rel"]["reason"] = "low band fraction in at least one run"
    st = [v["status"] for v in out.values()]
    out["overall"] = "FAIL" if "FAIL" in st else ("UNASSESSED" if "UNASSESSED" in st else "pass")
    return out


def secondary(c, f, cp):
    out = {}
    for kind in ("drive", "bold"):
        for v in ("full", "no_long_range"):
            a, b = c[kind][cp].get(v), f[kind][cp].get(v)
            if a is None or b is None or "failure" in a or "failure" in b:
                out[f"{kind}_{v}"] = dict(value=None, status="failed normalization",
                                          detail=[x.get("failure") if x else "missing" for x in (a, b)])
                continue
            x = rel(a["band_power"], b["band_power"]) if b["band_power"] > 0 else None
            out[f"{kind}_{v}"] = dict(value=x, status=status(x))
    return out


def paired(c, f, oc, of_, prim):
    ts = 1.0 if c["model"] == "NMM1" else 1e-3
    iS, iH = rp.COPIES.index("S"), rp.COPIES.index("H")
    kc, kf = oc["retained"], of_["retained"]
    assert np.array_equal(oc["t"][kc], of_["t"][kf])
    drc = (oc["rs"][iH] - oc["rs"][iS])[kc] / ts; drf = (of_["rs"][iH] - of_["rs"][iS])[kf] / ts
    rms_f = float(np.sqrt(max(nc.band_variance(drf, nk.STORE_S), 0)))
    rms_c = float(np.sqrt(max(nc.band_variance(drc, nk.STORE_S), 0)))
    err = float(np.sqrt(max(nc.band_variance(drc - drf, nk.STORE_S), 0)))
    indiv = {cp: prim[cp]["overall"] for cp in ("S", "H")}
    if any(v == "FAIL" for v in indiv.values()):
        verdict = "unresolved: an individual primary check fails"
    elif any(v == "UNASSESSED" for v in indiv.values()):
        verdict = "unresolved: an individual primary check is unassessed"
    elif err == 0:
        verdict = "zero measured discrepancy: ratio rule not applicable"
    else:
        verdict = "numerically separated" if rms_f > 10 * err else "not separated"
    out = dict(band_rms_dr_fine=rms_f, band_rms_dr_coarse=rms_c, band_rms_dr_coarse_minus_fine=err,
               ratio=rms_f / err if err > 0 else None, individual_primary=indiv, verdict=verdict,
               signed_PH_minus_PS=dict(coarse=c["rate"]["signed_PH_minus_PS"], fine=f["rate"]["signed_PH_minus_PS"]),
               power_of_rH_minus_rS=dict(coarse=c["rate"]["power_of_rH_minus_rS"], fine=f["rate"]["power_of_rH_minus_rS"]))
    if prim["S"]["rate_power_rel"]["status"] == "pass":
        out["relative_PH_minus_PS"] = dict(coarse=c["rate"]["signed_PH_minus_PS"] / c["rate"]["band_power"]["S"],
                                           fine=f["rate"]["signed_PH_minus_PS"] / f["rate"]["band_power"]["S"])
    return out


def main():
    pins = check_sources()
    acc, rev = {}, dict(meta=dict(nf_.env(), release="505a53a", launch="b27b992", launch_sources_verified=sorted(pins), review="Kaiti 2026-10-13 09:59",
                                  command="../.venv/bin/python network_replay_review.py", bound=BOUND), models={})
    for name in ("NMM1", "NMM2"):
        lv = nf_.A_LEVELS[name]; res = {}
        for level in lv:
            o, run, cache, (R, net, dt, sig) = load(name, level)
            a, s = rp.analyze_replay(R, net, o, sig, dt, run["wall_s"])
            same = json.dumps(ck._clean(a["rate"]), sort_keys=True) == json.dumps(run["rate"], sort_keys=True)
            if not same:
                raise ValueError(f"{name} {level}: reanalysis does not reproduce the run JSON rate block")
            res[level] = (a, s, o)
            acc[f"{name}/{level}"] = dict(cache=cache, input_mean=run["input_mean"], extrema=run["extrema"],
                                          identity_max_abs=run["identity_max_abs"], filter_states_initial=run["filter_states_initial"],
                                          parent_reproduces_A_cache=run["parent_reproduces_A_cache"], wall_s=run["wall_s"],
                                          filter_states_final="not preserved: held only in worker memory at b27b992",
                                          reanalysis_rate_block_matches_run_json=same)
        (c, sc, oc), (f, sf, of_) = res[lv[0]], res[lv[1]]
        prim = {cp: primary(c, f, sc, sf, cp) for cp in rp.COPIES}
        rev["models"][name] = dict(levels=list(lv), grid={lv[0]: grid(oc), lv[1]: grid(of_)},
                                   primary_neural=dict(copies=prim, paired_response=paired(c, f, oc, of_, prim)),
                                   secondary_observation={cp: secondary(c, f, cp) for cp in rp.COPIES})
    json.dump(ck._clean(acc), open(os.path.join(rp.OUT, "replay_accumulators.json"), "w"), indent=1, allow_nan=False)
    json.dump(ck._clean(rev), open(os.path.join(rp.OUT, "replay_review.json"), "w"), indent=1, allow_nan=False)
    for n, v in rev["models"].items():
        print(n, json.dumps(ck._clean(v["primary_neural"]["paired_response"])))


if __name__ == "__main__":
    main()
