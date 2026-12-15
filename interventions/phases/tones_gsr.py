"""Recompute the change shown in Figure 6a before and after in-band regression.

Use the saved spectra, with no neural integrations. A separate time-domain fit
checks each full simulation, including its linear comparison at the same phases.
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PHASE = HERE
import verify_phases as experiment


def covariance(x, y):
    return (x.conj().T @ y).real


def regress(z):
    """Fit one real slope per parcel using the unweighted mean of all 82."""
    global_signal = z.mean(1, keepdims=True)
    slope = covariance(global_signal, z) / covariance(global_signal, global_signal)
    residual = z - global_signal @ slope
    scale = np.linalg.norm(global_signal) * np.linalg.norm(z)
    assert np.max(np.abs(covariance(global_signal, residual))) < 1e-13 * scale
    return residual


def time_check(z):
    """Regress in the reconstructed 500-s traces, including an intercept."""
    spectrum = np.zeros((251, 82), complex)
    spectrum[5:51] = z
    y = np.fft.irfft(spectrum, n=500, axis=0, norm="forward")
    design = np.column_stack((np.ones(len(y)), y.mean(1)))
    fit = np.linalg.lstsq(design, y, rcond=None)[0]
    for signal, coefficients in [(y, z), (y - design @ fit, regress(z))]:
        np.testing.assert_allclose(np.corrcoef(signal.T), experiment.fc(coefficients),
                                   atol=3e-13, rtol=0)


def means(matrix):
    block = matrix[:34, 34:68]
    homologues = block[experiment.MATCH]
    others = block[~experiment.MATCH]
    assert (homologues.size, others.size) == (34, 1122)
    return dict(matched=homologues.mean(), other=others.mean(),
                difference=homologues.mean() - others.mean())


def compare(x, y):
    # The global signal, regression slopes and normalization can all change.
    return means(experiment.fc(y) - experiment.fc(x))


def explain(x, y):
    """Resolve the unregressed change into covariance and normalization terms."""
    d = y - x
    sx, sy, sd = (np.linalg.norm(z, axis=0) for z in (x, y, d))
    denom = np.outer(sy, sy)
    added = covariance(d, d) / denom
    interference = (covariance(x, d) + covariance(d, x)) / denom
    normalization = experiment.fc(x) * (np.outer(sx / sy, sx / sy) - 1)
    np.testing.assert_allclose(added + interference + normalization,
                               experiment.fc(y) - experiment.fc(x), atol=2e-14, rtol=0)
    # This ratio measures added amplitude relative to the final SD. It need
    # not be a fraction of power because the added and original signals covary.
    size = sd / sy
    phase = np.unwrap(np.angle(d[experiment.K, :68]))
    return dict(cortical_phase_span_deg=np.degrees(np.ptp(phase)),
                cortical_added_energy_at_beat=np.linalg.norm(d[experiment.K, :68])**2 /
                    np.linalg.norm(d[:, :68])**2,
                matched_relative_size_r=np.corrcoef(size[:34], size[34:68])[0, 1],
                added_covariance=means(added), equal_phase_product=means(np.outer(size, size)),
                interference=means(interference), normalization=means(normalization))


def describe(rows, predicted):
    out = {}
    for key in ("raw", "gsr"):
        x = np.array([item[key]["difference"] for item in rows])
        out[key] = dict(mean=x.mean(), median=np.median(x), positive=int(sum(x > 0)))
        if predicted:
            out[key]["middle_95pct"] = np.percentile(x, [2.5, 97.5]).tolist()
        else:
            out[key]["range"] = [x.min(), x.max()]
    out["smaller_absolute_difference_with_gsr"] = sum(
        bool(abs(row["gsr"]["difference"]) < abs(row["raw"]["difference"])) for row in rows)
    return out


def evaluate():
    with np.load(PHASE / "spectra.npz", allow_pickle=False) as archive:
        a = dict(archive)
    prior = json.loads((PHASE / "results.json").read_text())
    transfer, beat = experiment.responses(a)
    assert list(a["seed"]) == [486, *experiment.CHECKS]
    assert len(experiment.DRAWS) == 1000 and experiment.SLOW[experiment.K] == .05

    def linear(seed):
        return np.einsum("fij,fj->fi", transfer, experiment.slow(seed))

    def pair(seed, x, y):
        return dict(seed=int(seed), raw=compare(x, y), gsr=compare(regress(x), regress(y)))

    runs = []
    for seed, rate in zip(a["seed"], a["spectrum"], strict=True):
        x = linear(seed)
        y = a["hemo"] * (experiment.slow(seed) + rate @ a["mix"].T)
        time_check(x)
        time_check(y)
        runs.append(pair(seed, x, y))
        if seed == 486:
            delta = experiment.fc(y) - experiment.fc(x)
            np.testing.assert_allclose(delta[experiment.UPPER], a["original_change"],
                                       rtol=0, atol=1e-10)
            detail = explain(x, y)
            detail.update(linear=means(experiment.fc(x)), full=means(experiment.fc(y)),
                          linear_gsr=means(experiment.fc(regress(x))),
                          full_gsr=means(experiment.fc(regress(y))))
    main, *extra = runs
    for new, old in zip(extra, prior["validation"], strict=True):
        assert new["seed"] == old["seed"]
        np.testing.assert_allclose(new["raw"]["difference"], old["measured"]["extra"],
                                   rtol=0, atol=1e-12)
    forecasts = []
    for seed in experiment.DRAWS:
        x = linear(seed)
        y = x.copy()
        y[experiment.K] += beat
        forecasts.append(pair(seed, x, y))
    sim, pred = describe(extra, False), describe(forecasts, True)
    np.testing.assert_allclose(list(main["raw"].values()), [.0442, .0388, .0054],
                               rtol=0, atol=5e-5)
    np.testing.assert_allclose(list(main["gsr"].values()), [.000196, .000230, -.000035],
                               rtol=0, atol=5e-7)
    assert (sim["raw"]["positive"], sim["gsr"]["positive"]) == (12, 7)
    assert pred["raw"]["positive"] == 986
    return dict(band_Hz=[.01, .10], regression="separate for each condition over 82 parcels",
                difference="mean change in 34 homologues minus mean change in 1122 other LR pairs",
                original=main, original_detail=detail, further_12_simulations=sim,
                further_12_runs=extra, predictions_1000=pred)


if __name__ == "__main__":
    report = evaluate()
    target = HERE / "tones_gsr.json"
    experiment.compare(report, json.loads(target.read_text()))
    print("GSR results agree for the original comparison, 12 additional runs and 1,000 predictions.")
