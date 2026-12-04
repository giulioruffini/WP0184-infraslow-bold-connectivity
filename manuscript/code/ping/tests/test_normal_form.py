"""Checks for nodes.py and normal_form.py.

Run from manuscript/code/ping:  python tests/test_normal_form.py   (numpy, scipy)

1. analytic J, B, C3 against independent finite differences;
2. equilibrium residuals, positive MPR rates, a simple critical pair with the rest of the spectrum
   stable, eigenvector and homological residuals;
3. the second-order rate reconstruction and the at-Hopf contract;
4. agreement with Kaiti's independent values (notes/2026-10-08_kaiti_nmm1, _kaiti_mean_input).
"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import nodes, normal_form as nf

RNG = np.random.default_rng(0)


def _check_derivatives(node, par, x, h2, h3):
    rhs = node["rhs"]
    Jfd = nf.fd_jacobian(rhs, x, par)
    J = node["jac"](x, par)
    assert np.max(np.abs(J - Jfd)) <= 1e-5 * (1 + np.max(np.abs(J))), "J"
    for _ in range(3):
        u = RNG.standard_normal(x.size)
        b, bfd = node["B"](x, par, u, u), nf.fd_directional(rhs, x, par, u, 2, h2)
        assert np.max(np.abs(b - bfd)) <= 1e-4 * (1 + np.max(np.abs(b))), "B"
        c, cfd = node["C3"](x, par, u, u, u), nf.fd_directional(rhs, x, par, u, 3, h3)
        assert np.max(np.abs(c - cfd)) <= 1e-3 * (1 + np.max(np.abs(c))), "C3"


def _check_residuals(r):
    res = r["residuals"]
    assert res["eigen"] < 1e-8 * abs(r["lam"]) and res["left"] < 1e-8 * abs(r["lam"]) * np.linalg.norm(r["p"])
    assert res["h11"] < 1e-10 and res["h20"] < 1e-10 and res["h11_imag"] < 1e-12
    assert r["rest"] < 0


def test_nmm1():
    node = nodes.NMM1
    par, x, lam, rest, cross = nf.hopf(node, 300.0, 400.0)
    assert cross > 0          # more external input destabilizes the isolated NMM1 equilibrium (sweep: -9.7/s at p=300, +7.4/s at 400)
    _check_derivatives(node, par, x, h2=1e-3, h3=1e-2)
    r = nf.normal_form(node, par, x)
    _check_residuals(r)
    assert abs(par - 354.275273366) < 1e-5
    assert abs(r["f_hz"] - 32.257512903) < 1e-6
    vP2, vPV = nodes.nmm1_potentials(x)
    assert abs(vP2 + 2.93679808) < 1e-7 and abs(vPV - 0.39561411) < 1e-7
    assert abs(r["c1"] - (-9.92957051e-5 - 1.13550981e-4j)) / abs(r["c1"]) < 1e-6
    rc = nf.rate_coefficients(node, x, r)
    assert abs(rc["P2"]["s11"] - 2.83953214e-7) / 2.83953214e-7 < 1e-6
    assert abs(rc["PV"]["s11"] - 1.05514426e-7) / 1.05514426e-7 < 1e-6
    assert abs(rc["P2"]["r"] - 0.49668774) < 1e-7


def test_nmm2():
    node = nodes.NMM2
    par, x, lam, rest, cross = nf.hopf(node, 1.0, 1.2)
    assert abs(cross - 0.02647396849) / 0.02647396849 < 1e-4     # Kaiti, d Re(lambda)/d eta per ms
    _check_derivatives(node, par, x, h2=1e-2, h3=1e-1)
    r = nf.normal_form(node, par, x)
    _check_residuals(r)
    assert abs(par - 1.11044678896) < 1e-8
    assert abs(r["f_hz"] - 53.9702083) < 1e-5
    assert abs(r["c1"] - (-2.431071791828468e-3 + 9.011855257205512e-4j)) / abs(r["c1"]) < 1e-6
    rc = nf.rate_coefficients(node, x, r)
    assert abs(rc["E"]["s11"] + 3.25541042e-4) / 3.25541042e-4 < 1e-6
    assert abs(rc["I"]["s11"] - 9.08491369e-4) / 9.08491369e-4 < 1e-6
    assert abs(r["h11"][1] + 5.69733306e-2) / 5.69733306e-2 < 1e-6


def _rates(node, x):
    if node["name"] == "NMM1":
        v = nodes._NMM1_LV @ x
        return {"P2": nodes.sigmoid(v[0], nodes.V0_P2), "PV": nodes.sigmoid(v[1], nodes.V0_PV)}
    return {"E": x[0], "I": x[2]}


def test_reconstruction():
    """Second-order rate map against the rate evaluated at the reconstructed state, at small
    complex z: the error must scale as |z|^3, which fails if the z^2 term has the wrong factor."""
    for node, lo, hi in ((nodes.NMM1, 300.0, 400.0), (nodes.NMM2, 1.0, 1.2)):
        par, x, *_ = nf.hopf(node, lo, hi)
        r = nf.normal_form(node, par, x)
        rc = nf.rate_coefficients(node, x, r)
        errs = []
        for eps in (1e-1, 5e-2):
            z = eps * np.exp(0.7j)
            xs = x + 2 * (r["q"] * z).real + r["h11"] * abs(z) ** 2 + (r["h20"] * z ** 2).real
            true = _rates(node, xs)
            e = max(abs(true[n] - (c["r"] + 2 * (c["g1"] * z).real + c["s11"] * abs(z) ** 2
                                   + (c["g20"] * z ** 2).real)) for n, c in rc.items())
            errs.append(e)
        if node["name"] == "NMM1":     # sigmoid observation: remainder O(|z|^3), ratio ~8
            assert errs[0] / errs[1] > 6 and errs[0] < 1e-3, (node["name"], errs)
        else:                          # MPR rates are state variables: the map is exact
            assert max(errs) < 1e-14, (node["name"], errs)


def test_off_hopf_contract():
    node = nodes.NMM2
    x = nf.equilibrium(node, 0.8, node["x0"])
    try:
        nf.normal_form(node, 0.8, x)
        raise AssertionError("normal_form accepted an off-Hopf point")
    except ValueError:
        pass
    m = nf.critical_modes(node, 0.8, x)
    assert m["lam"].real < 0 and abs(np.vdot(m["p"], m["q"]) - 1) < 1e-12


if __name__ == "__main__":
    for t in (test_nmm1, test_nmm2, test_reconstruction, test_off_hopf_contract):
        t(); print(t.__name__, "ok")
