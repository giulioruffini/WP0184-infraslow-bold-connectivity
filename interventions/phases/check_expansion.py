"""Verify the expansion of the neural state in Section 2.3 and Supplement S8.

Integrate one 20 s beat period from the damped equilibrium. The first three
rows hold x1, x2 and x3. The other rows compare the scaled sigmoid at drive d
with the full sigmoid at drive epsilon*d. This test does not estimate FC.
"""
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().parent / "spectra.npz"


def inputs(second, fs, phases, thalami):
    """Sample the two tones and slow inputs at the Runge–Kutta half steps."""
    t = second + np.arange(2 * fs + 1) / (2 * fs)
    waves = np.exp(2j * np.pi * t[:, None] * (np.arange(5, 51) / 500))
    background = 0.001 * (waves @ phases).real
    tones = np.cos(2 * np.pi * 40 * t) + np.cos(2 * np.pi * 40.05 * t)
    return background + tones[:, None] * thalami


def check(fs):
    with np.load(DATA, allow_pickle=False) as data:
        assert data["setting"] == "damped_22b6014534eb"
        g, slope, top = data["g"], data["slope"], data["rmax"]
        scale, gain, decay = data["scale"], data["P"], data["A"]
        thalami, gw = data["thal"], data["G"] * data["w"]
    # First three derivatives of each sigmoid at equilibrium.
    d1 = top * slope * g * (1 - g)
    d2 = d1 * slope * (1 - 2 * g)
    d3 = d1 * slope**2 * (1 - 6 * g + 6 * g**2)
    # The last fraction also tests rescaling by a value other than a power of two.
    eps = np.array([1., 0.5, 0.25, 0.125, 0.0625, 0.37])
    n = len(eps)
    h = eps[:, None, None]
    curvature = np.r_[eps, np.ones(n)][:, None, None]
    drive = np.r_[1., 0., 0., np.ones(n), eps][:, None]
    parcels = len(thalami)
    state = np.zeros((len(drive), parcels, 5, 2))
    rng = np.random.default_rng(486)
    phases = np.exp(1j * rng.uniform(0, 2 * np.pi, (46, parcels)))

    def rhs(x, external):
        u, v = x[..., 0], x[..., 1]
        voltage = np.stack((u[:, :, :3].sum(-1), u[:, :, 3:].sum(-1)), axis=1)
        p, q, r = voltage[:3]
        rate = np.empty_like(voltage)
        rate[0] = d1 * p
        rate[1] = d1 * q + 0.5 * d2 * p**2
        # The next correction includes mixing with q and the cubic sigmoid term.
        rate[2] = d1 * r + d2 * p * q + d3 * p**3 / 6
        delta = np.expm1(slope * curvature * voltage[3:])
        rate[3:] = top * g * (1 - g) * delta / (curvature * (1 + g * delta))
        e, i = rate[:, 0], rate[:, 1]
        afferent = e @ gw.T + drive * external
        sources = np.stack((e, i, afferent, e, i), axis=-1)
        dx = np.empty_like(x)
        dx[..., 0] = scale * v
        dx[..., 1] = scale * (gain * sources - 2 * decay * v - decay**2 * u)
        return dx

    error = np.zeros((4, n))
    peak_difference = 0.
    for step in range(20 * fs):
        second, j = divmod(step, fs)
        if j == 0:
            samples = inputs(second, fs, phases, thalami)
        k1 = rhs(state, samples[2*j])
        k2 = rhs(state + k1 / (2 * fs), samples[2*j + 1])
        k3 = rhs(state + k2 / (2 * fs), samples[2*j + 1])
        k4 = rhs(state + k3 / fs, samples[2*j + 2])
        state += (k1 + 2*k2 + 2*k3 + k4) / (6 * fs)
        # Compare the five synaptic potentials in each parcel, in mV.
        u = state[..., 0]
        linear, quadratic, cubic = u[:3]
        full = u[3:3+n]
        err1 = full - linear
        err2 = err1 - h * quadratic
        err3 = err2 - h**2 * cubic
        for row, value in zip(error, (err1, err2, err3, full), strict=True):
            row += (value**2).sum(axis=(1, 2))
        peak_difference = max(peak_difference, float(np.max(np.abs(u[3+n:] / h - full))))

    rel = np.sqrt(error[:3, :-1] / error[3, :-1])
    orders = np.log2(rel[:, :-1] / rel[:, 1:])
    print("Sample rate", fs, "Hz. Curvature fractions", eps[:-1])
    print("Maximum discrepancy after rescaling, mV", peak_difference)
    print("Relative errors in synaptic potentials after each truncation\n", rel)
    print("Observed powers as curvature is halved\n", orders)
    assert peak_difference < 1e-11
    np.testing.assert_allclose(orders[:, -1], [1, 2, 3], rtol=0, atol=0.03)
    return rel


if __name__ == "__main__":
    coarse = check(4000)
    fine = check(8000)
    np.testing.assert_allclose(coarse, fine, rtol=0.005, atol=1e-13)
