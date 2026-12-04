"""Spectra, band diagnostics and slow powers of the target recomputed from the saved outputs of the fixture records.

    cd manuscript/code/ping
    ../.venv/bin/python ../../../notes/2026-12-01_klaus_gamma_sweep/recompute.py

No network is simulated. For every fixture record with adapters the target is replayed alone from its saved stage file
(r1_tdcssweep.replay_capture, the single-node arithmetic that the worker's own self-replay uses), which gives its rate at every step
and its filtered rate and filtered incoming input at every stored sample. From these series and the constants of the archive:

    spectra            the Welch density of the target's rate in each scoring window (r1_tdcssweep.welch_psd on the replayed rate)
                       against the stored density psd_r of the spectral file, and the density of G times the retained post-step row
                       sum against psd_C. The worker formed psd_C from G W y on the scratch record of the delivered deviations of the
                       senders, not from the kernel's own row sum, so that comparison carries a tolerance
    band diagnostics   r1_tdcssweep.band_diagnostics on the recomputed densities against the target rows of the result
    slow powers        the band power in 0.01-0.1 Hz (r1_tdcssweep_report.iso_power, written independently of the worker) of the
                       filtered rate, of the drive X = 270 r_f + p + C_f and of the BOLD under the record's own and under the fixed
                       normalization (hemodynamics.linear_exact on X / mu - 1) against the powers of the archive; and the mean of X
                       over the normalization interval against the archived normalization mean

Writes sweep/recompute.json in this folder. This file is evidence beside the frozen sources, not one of them; the record names the
hashes of the worker, of the report and of fixture.json, which must be the fixture of the current worker.
"""
import hashlib, json, os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); PING = os.path.join(ROOT, "manuscript", "code", "ping"); sys.path.insert(0, PING)
import r1_tdcssweep as ex
import r1_tdcssweep_report as R
import hemodynamics as hd

sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
RATE_PSD_RTOL = 1e-12; INPUT_PSD_RTOL = 1e-6; POWER_RTOL = 1e-9; MEAN_RTOL = 1e-12   # declared tolerances: rate density, incoming density, slow powers, normalization mean
rel = lambda x, y: float(np.max(np.abs(np.asarray(x, float) - np.asarray(y, float)) / np.maximum(np.abs(np.asarray(y, float)), 1e-300)))


def main():
    phase = ex.PHASES[0]; fxp = os.path.join(ex.OUT[phase], "fixture.json"); fx = json.load(open(fxp)); FIX = os.path.join(ROOT, fx["fixture_dir"]); t = ex.td.TARGET; rc = ex.rc; rows = {}
    assert fx["pass_all"] and fx["driver_sha256"] == sha(os.path.join(PING, "r1_tdcssweep.py")), "fixture.json did not pass or belongs to another worker"
    for v in ex.FIXTURE_LEVELS_MV:
        for ic in ex.ICS:
            cid = fx["ids"][ex.level_label(v)][str(ic)]; c = json.load(open(os.path.join(FIX, "cases", cid + ".json"))); res = json.load(open(os.path.join(FIX, "results", cid + ".json"))); dt = float(c["dt"]); on = c["onset"]
            with np.load(ex.stage_paths(FIX, cid)[0], allow_pickle=False) as z:
                A = {k: z[k] for k in z.files}
            with np.load(ex.spec_paths(FIX, cid)[0], allow_pickle=False) as z:
                S = {k: z[k] for k in ("f", "psd_r", "psd_C")}
            with np.load(os.path.join(FIX, "records", cid + ".npz"), allow_pickle=False) as z:
                Z = {k: z[k] for k in ("power", "cn_power", "bold_mu", "cn_mu", "bold_status", "cn_status", "rate_window", "mean_drive")}
            t0 = time.time(); rep = ex.replay_capture(A); G = float(A["consts"][2]); par_t = float(A["par_t"][0]); k_ret = rc.steps(on["t_retain0"], dt); er = rc.steps(rc.STORE_R, dt)
            raw = rep["raw"][k_ret:]; C = G * A["v"][k_ret:, 4]; r = rep["r"][k_ret // er:]; cf = rep["c"][k_ret // er:]; n = raw.size; nseg, starts = ex.spec_layout(c["windows"], n, dt); wrow = []
            X = rc.M_LOCAL * r + par_t + cf; tt = (np.arange(r.size) + 1) * R.OBS_DT; nm = (tt >= c["norm"][0] - 1e-12) & (tt < c["norm"][1] - 1e-12); mu_own = float(X[nm].mean())
            b_own = hd.linear_exact(X / float(Z["bold_mu"][t]) - 1.0, R.OBS_DT); b_fix = hd.linear_exact(X / float(Z["cn_mu"][t]) - 1.0, R.OBS_DT)
            for w, (lo, hi) in enumerate(c["windows"]):
                f, Pr = ex.welch_psd(lambda i0, i1: raw[None, i0:i1], starts[w], nseg, dt); _, Pc = ex.welch_psd(lambda i0, i1: C[None, i0:i1], starts[w], nseg, dt)
                dr_ = ex._js(ex.band_diagnostics(f, Pr, ex.GAMMA_BAND, ex.ZERO_POWER["rate"])); saved = res["spectral_export"]["target"][w]["rate_gamma"]; mine = {k: dr_[k][0] for k in ex.GAMMA_KEYS}
                di_ = ex._js(ex.band_diagnostics(f, Pc, ex.GAMMA_BAND, ex.ZERO_POWER["incoming"])); saved_i = res["spectral_export"]["target"][w]["incoming_gamma"]; mk = (tt >= lo - 1e-12) & (tt < hi - 1e-12)
                pw = dict(rate=(R.iso_power(r[mk], R.OBS_DT), float(Z["power"][0, w, 0, t])), drive=(R.iso_power(X[mk], R.OBS_DT), float(Z["power"][1, w, 0, t])),
                          bold_own=(R.iso_power(b_own[mk], R.OBS_DT), float(Z["power"][2, w, 0, t])), bold_fixed=(R.iso_power(b_fix[mk], R.OBS_DT), float(Z["cn_power"][w, 0, t])))
                wrow.append(dict(window=w + 1, rate_density_bitwise=bool(np.array_equal(Pr[0], S["psd_r"][w, t])), rate_density_max_rel=rel(Pr[0], S["psd_r"][w, t]), incoming_density_max_rel=rel(Pc[0], S["psd_C"][w, t]),
                                 rate_band_diagnostics_equal_the_result=bool(mine == saved), rate_band_frequency_hz=mine["f_hz"], incoming_band_frequency_hz=[di_["f_hz"][0], saved_i["f_hz"]],
                                 incoming_band_power_rel=(abs(di_["band_power"][0] / saved_i["band_power"] - 1.0) if saved_i["band_power"] else None), incoming_band_availability_equal=bool(di_["assessed"][0] == saved_i["assessed"]),
                                 slow_powers={k: dict(recomputed=a, archive=b, rel=abs(a / b - 1.0)) for k, (a, b) in pw.items()},
                                 rate_mean_bitwise=bool(float(raw[(np.arange(n) + 1) * dt >= lo - 1e-12][: int(round((hi - lo) / dt))].mean()) == float(Z["rate_window"][w, t, 0]))))
            row = dict(v_mv=v, ic=ic, steps=int(rep["steps"]), retained_steps=int(n), replay_s=time.time() - t0, windows=wrow, normalization_mean=dict(recomputed=mu_own, archive=float(Z["bold_mu"][t]), rel=abs(mu_own / float(Z["bold_mu"][t]) - 1.0)),
                       assessed=bool(Z["bold_status"][t] == 0 and Z["cn_status"][t] == 0))
            row["ok"] = bool(row["assessed"] and row["normalization_mean"]["rel"] <= MEAN_RTOL and all(x["rate_density_max_rel"] <= RATE_PSD_RTOL and x["incoming_density_max_rel"] <= INPUT_PSD_RTOL and x["rate_band_diagnostics_equal_the_result"]
                                                                                                         and x["incoming_band_availability_equal"] and all(p_["rel"] <= POWER_RTOL for p_ in x["slow_powers"].values()) for x in wrow))
            rows[cid] = row
    out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), script="notes/2026-12-01_klaus_gamma_sweep/recompute.py", script_sha256=sha(os.path.abspath(__file__)), worker_sha256=sha(os.path.join(PING, "r1_tdcssweep.py")),
               report_sha256=sha(os.path.join(PING, "r1_tdcssweep_report.py")), fixture_sha256=sha(fxp), fixture_dir=fx["fixture_dir"], tolerances=dict(rate_density=RATE_PSD_RTOL, incoming_density=INPUT_PSD_RTOL, slow_powers=POWER_RTOL, normalization_mean=MEAN_RTOL),
               rows=rows, records=len(rows), rate_densities_bitwise=int(sum(x["rate_density_bitwise"] for r_ in rows.values() for x in r_["windows"])), windows=int(sum(len(r_["windows"]) for r_ in rows.values())),
               max_rate_density_rel=max(x["rate_density_max_rel"] for r_ in rows.values() for x in r_["windows"]), max_incoming_density_rel=max(x["incoming_density_max_rel"] for r_ in rows.values() for x in r_["windows"]),
               max_slow_power_rel={k: max(x["slow_powers"][k]["rel"] for r_ in rows.values() for x in r_["windows"]) for k in ("rate", "drive", "bold_own", "bold_fixed")},
               scope="the target only: its series are regenerated from the saved stage inputs by the single-node replay. The densities of the other parcels cannot be recomputed after the scratch is retired; their band "
                     "powers are listed beside the archived Welch band powers by the report. Compressed fixture records",
               pass_all=bool(len(rows) == len(ex.FIXTURE_LEVELS_MV) * len(ex.ICS) and all(r_["ok"] for r_ in rows.values())))
    json.dump(out, open(os.path.join(ex.OUT[phase], "recompute.json"), "w"), indent=1)
    print(json.dumps({k: out[k] for k in ("records", "windows", "rate_densities_bitwise", "max_rate_density_rel", "max_incoming_density_rel", "max_slow_power_rel", "pass_all")}, indent=1)); return 0 if out["pass_all"] else 1


if __name__ == "__main__":
    sys.exit(main())
