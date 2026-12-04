"""Independent archive/covariance audit of the completed disjoint-noise ensemble."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "manuscript/code/ping"))
import r1_noise_ens as ne
import r1_noise_ens_report as report
import network82_calib as cal


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    folder = Path(ne.OUT)
    saved = json.loads((folder / "ensemble_report.json").read_text())
    ledger = json.loads((folder / "ledger.json").read_text())["rows"]
    opened = [r for r in ledger if r["kind"] == "block_open"]
    done = [r for r in ledger if r["kind"] == "job_done"]
    closed = [r for r in ledger if r["kind"] == "block_done"]
    assert len(opened) == len(closed) == 1 and len(done) == 8
    assert not closed[0]["stopped"] and closed[0]["t1"] < opened[0]["t_end"]
    assert not any(r["kind"] in ("job_failed", "job_skipped") for r in ledger)
    src, admission = report.sources_production(str(folder))
    assert admission == saved["admission"] and admission["admitted"] == 8
    release_pins = json.loads(Path(__file__).with_name("noise_retry_audit.json").read_text())["release_pins"]
    assert all(sha(ROOT / p) == h for p, h in release_pins.items())
    assert {s for m, s in src if m == "ping"} == {4201, 4202, 4203, 4204}
    assert {s for m, s in src if m == "sl"} == {5201, 5202, 5203, 5204}
    ix = np.triu_indices(82, 1)
    W = np.asarray(ne.s3.setup()["net"]["W"], float)
    sc = W[ix]
    target = np.loadtxt(cal.TARGET, delimiter=",")[ix]
    assert sha(cal.TARGET) == cal.TARGET_SHA == saved["inputs"]["empirical_target_sha256"]
    assert ne.s3.sha_arr(W) == saved["inputs"]["sc_W_sha"]
    corr = lambda a, b: float(np.corrcoef(a, b)[0, 1])
    rmse = lambda a, b: float(np.sqrt(np.mean((a - b)**2)))
    edges = {}
    covs = {}
    powers = {}
    errors = []
    def check(actual, expected):
        assert np.isfinite(actual) and np.isfinite(expected)
        errors.append(abs(actual - expected))
        assert abs(actual - expected) < 2e-12, (actual, expected)
    archive_checks = []
    observations = ("rate", "drive", "BOLD", "BOLD_local_incoming")
    for job in done:
        cid = job["job"]
        c = json.loads((folder / "cases" / (cid + ".json")).read_text())
        result = json.loads((folder / "results" / (cid + ".json")).read_text())
        ok, arc, problems = ne.verify_record(c, result, str(folder), job["exit_code"], None)
        assert ok and not problems and job["rss_monitor_max_gb"] <= job["rss_ceiling_gb"]
        path = ROOT / arc
        with np.load(path) as z:
            cf, comp, power, flags = z["coef"][:, :, 0], z["bold_component_coef"], z["power"][:, :, 0], z["flag"][:, :, 0]
        assert np.all(np.isfinite(cf)) and np.all(np.isfinite(comp)) and not np.any(flags)
        closure = float(np.linalg.norm(comp.sum(0) - cf[2]) / np.linalg.norm(cf[2]))
        scale = (4 / 3) * 1e-12
        scale_err = float(np.max(np.abs(scale * np.sum(abs(cf)**2, -1) / power - 1)))
        assert closure < 1e-9 and scale_err < 1e-12
        assert not ne.scratch_left(cid, ne.SCRATCH)
        if c["model"] == "sl":
            assert result["acceptance"]["pass"]
            for f in result["zdata_retired"]["files"]:
                assert not (ROOT / f["path"]).exists()
            for item in result["light"].values():
                if isinstance(item, dict) and "file" in item:
                    assert sha(ROOT / item["file"]) == item["sha256"]
        archive_checks.append(dict(id=cid, archive=arc, sha256=sha(path), closure=closure,
            spectral_scale_relative_error=scale_err, flags=int(flags.sum()), rss_gb=job["rss_monitor_max_gb"],
            physical=result.get("physical"), physical_ok_nodes=result.get("physical_ok_nodes")))
        for oi, obs in enumerate(observations):
            A = cf[oi] if oi < 3 else comp[0] + comp[1]
            for w in range(2):
                K = (A[w] @ A[w].conj().T).real
                d = np.diag(K)
                assert np.all(np.isfinite(d)) and np.all(d > 0)
                key = (c["model"], ne.case_seed(c), obs, w + 1)
                covs[key] = K
                edges[key] = (K / np.sqrt(d[:, None] * d[None, :]))[ix]
                powers[key] = scale * np.sum(abs(A[w])**2, -1)
    for row in saved["within"]:
        a, b = [edges[row["model"], row[k], row["observable"], row["window"]] for k in ("seed_a", "seed_b")]
        check(corr(a, b), row["r"]); check(rmse(a, b), row["rmse"])
    for row in saved["cross"]:
        assert not row["shared_path"]
        a = edges["sl", row["sl_seed"], row["observable"], row["window"]]
        b = edges["ping", row["ping_seed"], row["observable"], row["window"]]
        check(corr(a, b), row["r"]); check(rmse(a, b), row["rmse"])
    for row in saved["ensemble"]:
        obs, w = row["observable"], row["window"]
        means, model_power = {}, {}
        for model in ("ping", "sl"):
            keys = [k for k in edges if k[0] == model and k[2:] == (obs, w)]
            E = np.array([edges[k] for k in keys])
            means[model] = E.mean(0)
            model_power[model] = np.median([powers[k] for k in keys], axis=0)
            zbar = np.arctanh(np.minimum(np.maximum(E, 0), 1-cal.CAP_EPS)).mean(0)
            check(corr(means[model], sc), row[model]["mean_fc"]["r_sc"])
            check(float(means[model].mean()), row[model]["mean_fc"]["offdiag_mean"])
            check(corr(zbar, target), row[model]["empirical_fit"]["z_pearson"])
            check(rmse(zbar, target), row[model]["empirical_fit"]["z_rmse"])
        check(corr(means["sl"], means["ping"]), row["sl_vs_ping"]["mean_fc_r"])
        check(rmse(means["sl"], means["ping"]), row["sl_vs_ping"]["mean_fc_rmse"])
        check(float(np.median(model_power["sl"] / model_power["ping"])), row["sl_vs_ping"]["power_ratio"])
    assert len(saved["within"]) == 96 and len(saved["cross"]) == 128 and len(saved["ensemble"]) == 8
    result = dict(release=admission["release"], accepted=True, admission=admission,
        verified_release_pins=len(release_pins), archives=archive_checks,
        within_pairings_checked=96, cross_pairings_checked=128, ensemble_rows_checked=8,
        numeric_comparisons=len(errors), max_absolute_difference=max(errors), wall_s=closed[0]["wall_s"],
        active_scratch_empty=not list(Path(ne.SCRATCH).glob("*")),
        sources={r["archive"]:r["sha256"] for r in archive_checks},
        report_sha256=sha(folder / "ensemble_report.json"), ledger_sha256=sha(folder / "ledger.json"),
        empirical_target_sha256=sha(cal.TARGET), sc_sha256=ne.s3.sha_arr(W), new_trajectories=0)
    Path(__file__).with_suffix(".json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k:result[k] for k in ("accepted", "admission", "numeric_comparisons", "max_absolute_difference", "active_scratch_empty", "wall_s")}, indent=2))


if __name__ == "__main__":
    main()
