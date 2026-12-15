"""Verify the S7 susceptibilities using the filters and Fourier collocation of isolated cycles."""
from pathlib import Path
import json
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
import audit as a


def local(regime):
    rec, _, _, c, p, _ = a.load(regime)
    zero = np.zeros((a.N, a.N))
    def solve(offset):
        v = a.equilibrium(p + offset, zero, 0)
        rate = a.sigmoid(v)
        lam, residue = a.roots_and_residues(a.slope(rate))
        return rate, lam, residue

    r, poles, residues = solve(0)
    transfer = a.check_transfer(a.slope(r), poles, residues, c)
    # The static response equals the sum over all poles at zero frequency.
    static = (-residues/poles).real
    eq_rate_slope = static.sum(axis=1)
    pair_slope = static[:, :2].sum(axis=1)
    delta = .025
    above = solve(delta)
    below = solve(-delta)
    eig_slope = (above[1][:, 0]-below[1][:, 0]) / (2*delta)
    np.testing.assert_allclose((above[0]-below[0])[:, 0]/(2*delta), eq_rate_slope,
                               atol=1e-10, rtol=0)
    out = dict(setting=rec["setting"]["id"], input_sha256=rec["p_sha"],
               relative_complex_error=transfer, growth_slope=a.span(eig_slope.real),
               frequency_slope_Hz=a.span(eig_slope.imag/a.TAU),
               equilibrium_slope=a.span(eq_rate_slope),
               retained_fraction_of_equilibrium_slope=a.span(pair_slope/eq_rate_slope))
    if regime == "cycle":
        def means(shift, n):
            eq, roots, _ = solve(shift)
            chart = dict(c, lam=roots[:, 0])
            r2 = -chart["lam"].real / chart["c1"].real
            assert np.all(r2 > 0)
            # orbit returns (cycle mean - equilibrium rate)/(s11 * radius^2).
            # Undo that normalization. The mode here only initializes the root solver.
            result = np.stack([a.orbit(p[j]+shift, eq[j], chart, j, n) for j in range(a.N)])
            assert max(result[:, -1]) < 1e-10
            return eq[:, 0]+result[:, 4]*c["s11"]*r2

        def cycle_slope(h, n):
            return (means(h, n) - means(-h, n))/(2*h)

        full = cycle_slope(.25, 49)
        res = cycle_slope(.25, 25)
        half = cycle_slope(.125, 25)
        gamma = -c["s11"]*eig_slope.real/c["c1"].real
        np.testing.assert_allclose(full, res, atol=1e-10, rtol=0)
        np.testing.assert_allclose(full, half, atol=1e-8, rtol=0)
        out.update(cycle_slope=a.span(full), equilibrium_fraction_of_cycle=a.span(eq_rate_slope/full),
                   amplitude_term=a.span(gamma), amplitude_fraction_of_cycle=a.span(gamma/full),
                   remaining_fraction=a.span(1-(eq_rate_slope+gamma)/full),
                   grid_error=max(abs(full-res)), step_error=max(abs(full-half)))
    return out


if __name__ == "__main__":
    data = {r: local(r) for r in ("cycle", "damped")}
    peaks = {f:max(row["relative_complex_error"][f][-1] for row in data.values())*100
             for f in ("at resonance", "21 Hz", "0.05 Hz")}
    assert [round(v, 2) for v in peaks.values()] == [.31, 5.86, 7.90]
    assert all(74 == round(100*v) for v in data["cycle"]["equilibrium_fraction_of_cycle"])
    assert all(92 == round(100*v) for v in data["cycle"]["retained_fraction_of_equilibrium_slope"])
    assert round(100*data["cycle"]["amplitude_fraction_of_cycle"][1]) == 24
    assert round(data["cycle"]["cycle_slope"][1], 4) == .0019
    assert round(100*data["cycle"]["remaining_fraction"][1], 1) == 1.8
    assert all(.205 < v < .225 for row in data.values() for v in row["growth_slope"])
    assert all(.045 < v < .055 for row in data.values() for v in row["frequency_slope_Hz"])
    doc = dict(order="minimum, median, maximum over the 82 parcels", peak_error_percent=peaks,
               **data)
    a.compare(doc, json.loads((HERE / "checks.json").read_text()))
    print("Both equilibrium responses and the self-sustaining cycle slopes verified.")
