"""Reproduce the estimates of mean flow and infraslow flow power in S14."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
import hemodynamics as hd
from target import compare

TONIC = (-1., 0., 1., 2.)
OFFSETS = (0., -.5, .5)
FREQ = np.arange(10, 101) / 1000
TARGET = 25  # left rostral middle frontal
FIELDS = json.loads((HERE / "baseline.json").read_text())
SPECTRA = HERE / "spectra.npz"


def flow_gain(freq):
    z = 2j*np.pi*freq
    return hd.CHI / (z*z + hd.KAPPA*z + hd.GAMMA)


def check():
    peak = np.sqrt(hd.GAMMA - hd.KAPPA**2/2)/(2*np.pi)
    A, B, _ = hd.linear_matrices()
    for f in [0., *FREQ, peak, 40.]:
        value = np.linalg.solve(2j*np.pi*f*np.eye(4) - A, B)[1]
        np.testing.assert_allclose(value, flow_gain(f), atol=1e-13, rtol=0.)
    with np.load(SPECTRA, allow_pickle=False) as spec:
        for name, value in (("tonic", TONIC), ("offset", OFFSETS), ("hz", FREQ),
                            ("keys", FIELDS["keys"]), ("choice", FIELDS["choice"])):
            np.testing.assert_array_equal(spec[name], value)
        drive, bold = spec["drive"], spec["bold"]

    def read(name):
        return np.array([[FIELDS["absolute"][str(t)]["target"][str(u)][name]
                          for u in OFFSETS] for t in TONIC])

    ref = read("reference")
    ratio = ref / ref[:, :1]
    flow = 1 + hd.CHI / hd.GAMMA * (ratio - 1)
    for u, f in zip(ratio.flat, flow.flat):
        np.testing.assert_allclose([hd.equilibrium(u)[1], 1+hd.linear_equilibrium(u)[1]], f)
    np.testing.assert_allclose(drive.sum(-1), read("drive"), rtol=1e-11, atol=0)
    bold_power = bold.sum(-1) * ratio**2
    np.testing.assert_allclose(bold_power, read("bold"), rtol=1e-11, atol=0)
    # The neural spectra have physical units. The BOLD spectra use each run's own mean.
    flow_power = (drive * abs(flow_gain(FREQ))**2).sum(-1) / ref[:, :1]**2
    # Finite Hann windows make the two routes to the flow spectrum slightly different.
    replay = (bold * abs(flow_gain(FREQ)/hd.transfer(FREQ))**2).sum(-1) * ratio**2
    assert np.max(abs(replay/flow_power - 1)) < .002
    rate = read("mean_rate")
    assert np.all(rate[:, 1] < rate[:, 0]) and np.all(rate[:, 0] < rate[:, 2])
    assert np.all(flow[:, 1] < 1) and np.all(flow[:, 2] > 1)
    draws = FIELDS["bootstrap"]
    samples = np.random.default_rng(draws["seed"]).integers(0, 8, (draws["draws"], 8))

    def summarize(values, log=False):
        delta = np.log(values) if log else values - 1
        series = np.r_[delta.mean(), np.percentile(delta[samples].mean(-1), [2.5, 97.5])]
        return (100 * (np.expm1(series) if log else series)).round(6).tolist()

    results = []
    for i, t in enumerate(TONIC):
        for j in (1, 2):
            row = dict(tonic_mV=t, offset_mV=OFFSETS[j])
            for name, data in (("mean_rate", rate), ("mean_drive", ref), ("steady_flow", flow),
                               ("rate_power", read("rate")), ("drive_power", read("drive")),
                               ("flow_power", flow_power), ("flow_via_bold_power", replay),
                               ("bold_power", bold_power)):
                row[name] = summarize(data[i,j]/data[i,0], log=name.endswith("_power"))
            if t == 0:
                assert np.all((flow_power[i,j] - flow_power[i,0])*OFFSETS[j] < 0)
                assert np.all((bold_power[i,j] - bold_power[i,0])*OFFSETS[j] < 0)
                expected = (-3.3, 5.1, 4.7, 5.5) if j == 1 else (3.3, -10.8, -11.1, -10.4)
                printed = [row["steady_flow"][0], *row["flow_power"]]
                np.testing.assert_array_equal(np.round(printed, 1), expected)
                if OFFSETS[j] > 0:
                    measures = ["mean_rate", "steady_flow", "rate_power", "flow_power", "bold_power"]
                    np.testing.assert_array_equal([round(row[q][0]) for q in measures], [4, 3, -32, -11, -11])
            assert abs(row["drive_power"][0] - row["bold_power"][0]) < .1
            assert abs(row["flow_power"][0] - row["bold_power"][0]) < .1
            results.append(row)
    report = dict(peak_Hz=float(peak), peak_to_dc=abs(flow_gain(peak)/flow_gain(0)),
                  trajectories=int(flow.size), max_relative_power_difference=float(np.max(abs(replay/flow_power-1))),
                  percent_change_and_paired_95_interval=results)
    return report


if __name__ == "__main__":
    result = check()
    compare(result, json.loads((HERE / "perfusion.json").read_text()))
    print("Mean flow and ISF power agree for", result["trajectories"], "records.")
