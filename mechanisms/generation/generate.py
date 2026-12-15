"""Local and propagated responses to the same fast voltage products in S11."""
from pathlib import Path
import json
import numpy as np

HERE = Path(__file__).resolve().parent
M = 270.
MATCH = np.eye(34, dtype=bool)
TAPER = .5*np.eye(91, 93, k=1) - .25*(np.eye(91, 93) + np.eye(91, 93, k=2))
with np.load(HERE / "slow.npz") as data:
    F, EXPORT, BOLD = (data[key] for key in ("f", "export", "bold"))
JOINT = np.vstack((TAPER * EXPORT, TAPER * BOLD))
INVERSE = np.linalg.pinv(JOINT)


def synapses(f):
    a = np.array([100., 220., 100., 100., 220.])[:, None]
    dc = (np.array([3.25, -30., 3.25, 3.25, -30.])*[70, 550, 1, 200, 100])[:, None]/a
    return dc/(1+2j*np.pi*f/(1.2400212043695926*a))**2


def correlations(z, regress):
    """Check all 1,156 entries against an independent reconstruction in time."""
    assert z.shape == (82, 91)
    x = np.c_[z.real, z.imag]
    time = np.fft.irfft(np.pad(z, ((0, 0), (10, 0))), n=1000)
    if regress:
        g = x.mean(axis=0)
        x = x - np.outer(x @ g / (g @ g), g)
        mean = time.mean(axis=0)[:, None]
        time = time - (mean @ np.linalg.lstsq(mean, time.T, rcond=None)[0]).T
    unit = x[:68] / np.linalg.norm(x[:68], axis=1, keepdims=True)
    c = unit[:34] @ unit[34:].T
    np.testing.assert_allclose(c, np.corrcoef(time[:68])[:34, 34:], atol=2e-12, rtol=0)
    h, other = c[MATCH].mean(), c[~MATCH].mean()
    return np.array([h, other, h - other])


def local_response(z, w, gain):
    """Retain local E/I dynamics and remove incoming slow rates at fixed products."""
    mu = z['mu'][:, None]
    mixing = M * np.eye(82) + gain * w
    de, di = z['slope'][:, :, None]
    ee, ei, ext, ie, ii = synapses(F)
    beta = ei / (1 - di * ii)
    diagonal = 1 / de - ee - beta * di * ie
    chi = ext / diagonal

    def recover(pair):
        bold, rate = pair
        filtered = np.linalg.solve(mixing, mu * bold)
        observed = np.hstack((rate, filtered))
        raw = observed @ INVERSE.T
        relative = np.linalg.norm(raw @ JOINT.T - observed) / np.linalg.norm(observed)
        assert relative < 1e-10
        return raw - chi * gain * (w @ raw)

    # For the full nonlinear remainder we have the original sources as well.
    qe, qi = z['remainder']
    direct = (qe / de + beta * qi) / diagonal
    recovered = recover(z['total'])
    error = np.linalg.norm(recovered - direct) / np.linalg.norm(direct)
    assert error < 1e-9

    # Separate all 15–80 Hz products from those generated in cortex alone.
    quadratic = z['quadratic']
    local = recover(quadratic)
    cortical = recover(z['cortex'])
    np.testing.assert_allclose(cortical[:68], local[:68], atol=1e-10, rtol=1e-9)
    assert np.linalg.norm(cortical[68:]) < 1e-9 * np.linalg.norm(cortical[:68])
    signals = {
        'pyramidal_nonlinear_remainder': z['remainder'][0] @ TAPER.T,
        'quadratic_local_rate': (local * EXPORT) @ TAPER.T,
        'quadratic_local_bold': (M * local * BOLD / mu) @ TAPER.T,
        'quadratic_network_rate': quadratic[1],
        'quadratic_network_bold': quadratic[0],
        'simulated_rate': z['observed'][1],
        'simulated_bold': z['observed'][0],
    }
    return signals, error


def group(model, a, ref):
    rows = []
    for i, saved in enumerate(ref["runs"]):
        prefix = f"{model}_{i}_"
        z = {k[len(prefix):]: a[k] for k in a.files if k.startswith(prefix)}
        assert int(z["key"]) == saved["key"]
        signals, error = local_response(z, a["w"], float(a[model+"_gain"]))
        row = {}
        for label, adjust in (("full", False), ("band_regression", True)):
            row[label] = {k: correlations(x, adjust).round(8).tolist() for k, x in signals.items()}
            for k, values in row[label].items():
                np.testing.assert_allclose(values, saved[label][k], atol=1.1e-8, rtol=0)
        rows.append(row)
    assert len(rows) == 6
    for row in rows:
        for kind in ('rate', 'bold'):
            local, spread = 'quadratic_local_' + kind, 'quadratic_network_' + kind
            # Within-start comparisons. Regression changes the direction of
            # the contrast between local and propagated reconstructions.
            for rule in ('full', 'band_regression'):
                assert row[rule][local][2] > 0
            change = np.subtract(row['full'][spread], row['full'][local])
            assert 0 < change[0] < change[1]
            assert row['band_regression'][spread][2] > row['band_regression'][local][2]
    means = {label: {name: np.mean([r[label][name] for r in rows], axis=0).round(7).tolist()
                     for name in signals} for label in ('full', 'band_regression')}
    for label, entries in means.items():
        for key, values in entries.items():
            np.testing.assert_allclose(values, ref["means"][label][key], atol=1.1e-7, rtol=0)
        print(model, label, "homologues, other pairs, difference")
        print("  local  ", entries["quadratic_local_bold"])
        print("  network", entries["quadratic_network_bold"])


if __name__ == "__main__":
    results = json.loads((HERE / "results.json").read_text())
    np.testing.assert_allclose(INVERSE @ JOINT, np.eye(93), atol=1e-10, rtol=0)
    assert round(np.linalg.cond(JOINT), 2) == results["condition_number"]
    with np.load(HERE / "slow.npz") as a:
        names = a["labels"].tolist()
        assert len(set(names)) == 82 and names[74] == "Lthal" and names[81] == "Rthal"
        assert all(l.startswith("L_") and r == "R_" + l[2:]
                   for l, r in zip(names[:34], names[34:68], strict=True))
        assert np.count_nonzero(a["w"].diagonal()) == 0
        for model in ("cycle", "damped"):
            group(model, a, results[model])
