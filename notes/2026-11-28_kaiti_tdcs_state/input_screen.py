"""Algebraic isolated NMM1 input screen; no time integration or network trajectories.

Run from the repository root with manuscript/code/.venv/bin/python.
Equilibria are parameterized by pyramidal potential, avoiding branch jumping.
"""
from pathlib import Path
import hashlib
import json
import sys
import time

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import expit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "manuscript/code/ping"))
import nodes
import normal_form as nf
import r1_core as rc

TARGET = 25
R = nodes.R_MAX
S = nodes.R_SLOPE
A = nodes.NMM1_A * nodes.NMM1_C / nodes.NMM1_a


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def equilibrium_at_voltage(v):
    re = R * expit(S * (v - nodes.V0_P2))
    ri = brentq(lambda q: q - R * expit(S * (A[3] * re + A[4] * q - nodes.V0_PV)),
                0.0, R, xtol=1e-14)
    p = (v - A[0] * re - A[1] * ri) / A[2]
    x = np.zeros(10)
    x[::2] = A * np.array([re, ri, p, re, ri])
    return float(p), x


def at_voltage(v):
    p, x = equilibrium_at_voltage(v)
    ev = np.linalg.eigvals(rc.K * nodes.nmm1_jac(x, p))
    order = np.argsort(-ev.real)
    lead = ev[order[0]]
    re, ri = nodes._nmm1_deriv(x, 0)
    se, si = nodes._nmm1_deriv(x, 1)
    dridre = A[3] * si / (1 - A[4] * si)
    dpdv = (1 - A[0] * se - A[1] * dridre * se) / A[2]
    residual = float(np.max(np.abs(nodes.nmm1_rhs(x, p))))
    term_scale = max(1., float(np.max(np.abs(nodes.NMM1_a ** 2 * x[::2]))))
    return dict(p_per_s=float(p), pyramidal_potential_mv=float(v),
                pyramidal_rate_per_s=float(re), inhibitory_rate_per_s=float(ri),
                spectral_abscissa_per_s=float(lead.real),
                leading_frequency_hz=float(abs(lead.imag) / (2 * np.pi)),
                unstable_eigenvalues=int(np.count_nonzero(ev.real > 1e-7)),
                other_eigenvalues_max_real_per_s=float(np.max(ev[order[2:]].real)),
                dp_dv_per_s_per_mv=float(dpdv),
                sigmoid_slope_per_s_per_mv=float(se),
                sigmoid_curvature_per_s_per_mv2=float(nodes._nmm1_deriv(x, 2)[0]),
                rhs_max_abs=residual, rhs_relative_to_synaptic_term=residual / term_scale)


def at_input(p):
    v = brentq(lambda v: equilibrium_at_voltage(v)[0] - p, -200.0, 200.0, xtol=1e-13)
    return at_voltage(v)


def main():
    start = time.monotonic()
    calibration_path = ROOT / "notes/2026-11-27_kaiti_tdcs_plan/polarization_calibration.json"
    cal = json.loads(calibration_path.read_text())
    pins = {str(calibration_path.relative_to(ROOT)): sha(calibration_path)}
    for rel in ("manuscript/code/ping/nodes.py", "manuscript/code/ping/normal_form.py",
                "manuscript/code/ping/r1_core.py"):
        pins[rel] = sha(ROOT / rel)
        assert pins[rel] == cal["sources"][rel]
    for rel in ("notes/2026-10-19_klaus_model_note/model_note.tex",
                "notes/2026-10-19_klaus_model_note/bifurcation.py",
                "notes/2026-10-19_klaus_model_note/points.json",
                str(Path(__file__).resolve().relative_to(ROOT))):
        pins[rel] = sha(ROOT / rel)
    net = rc.network()
    assert str(net["labels"][TARGET]) == "L_rostralmiddlefrontal"
    baselines = {}
    for branch, folder in (("plus", "2026-10-22_klaus_comp"), ("minus", "2026-10-23_klaus_noiseens")):
        name = cal["branches"][branch]["case"]
        base = Path("notes") / folder
        paths = [base / "cases" / (name + ".json"), base / "records" / (name + ".npz"),
                 base / "records" / (name + ".json"), base / "results" / (name + ".json")]
        for rel in paths:
            pins[str(rel)] = sha(ROOT / rel)
            if str(rel) in cal["sources"]:
                assert pins[str(rel)] == cal["sources"][str(rel)]
        case, meta, result = [json.loads((ROOT / paths[i]).read_text()) for i in (0, 2, 3)]
        assert pins[str(paths[1])] == meta["npz_sha256"] == result["npz_sha256"]
        p = case["I"] + case["beta"] * net["rho"]
        assert array_sha(p) == case["p_sha"]
        assert array_sha(net["W"]) == case["W_sha"]
        with np.load(ROOT / paths[1]) as archive:
            frozen = float(archive["delivered_mean"][2, TARGET])
        assert p[TARGET] == cal["branches"][branch]["tonic_input_per_s"]
        assert frozen == cal["branches"][branch]["native_mean_input_per_s"]
        baselines[branch] = dict(case=name, tonic_input_per_s=float(p[TARGET]),
                                frozen_native_mean_input_per_s=frozen,
                                mean_incoming_per_s=frozen - float(p[TARGET]),
                                normalized_W_sha=case["W_sha"])

    # Dense central grid plus saturated tails. Every point uses the full 10x10 spectrum.
    voltage = np.unique(np.r_[np.linspace(-200, -30, 341), np.linspace(-30, 30, 12001),
                              np.linspace(30, 200, 341)])
    rows = [at_voltage(float(v)) for v in voltage]
    brackets = [(voltage[i - 1], voltage[i]) for i in range(1, len(rows))
                if rows[i - 1]["spectral_abscissa_per_s"] * rows[i]["spectral_abscissa_per_s"] < 0]
    crossings = []
    for lo, hi in brackets:
        v = brentq(lambda v: at_voltage(v)["spectral_abscissa_per_s"], lo, hi, xtol=1e-13)
        row = at_voltage(v)
        p, x = equilibrium_at_voltage(v)
        normal = nf.normal_form(nodes.NMM1, p, x)
        c = rc.K * normal["c1"]
        dh = 1e-3
        slope = (at_input(p + dh)["spectral_abscissa_per_s"] -
                 at_input(p - dh)["spectral_abscissa_per_s"]) / (2 * dh)
        row.update(cubic_real=float(c.real), cubic_imag=float(c.imag),
                   growth_derivative_wrt_input=float(slope),
                   local_hopf_type="supercritical; small stable cycles on the unstable-equilibrium side",
                   side_with_local_small_cycles="higher p" if slope > 0 else "lower p")
        crossings.append(row)
    assert len(crossings) == 2
    lower, upper = crossings
    assert abs(lower["p_per_s"] - rc.I_H) < 1e-8
    peak = minimize_scalar(lambda v: -at_voltage(v)["spectral_abscissa_per_s"],
                           bounds=(lower["pyramidal_potential_mv"], upper["pyramidal_potential_mv"]),
                           method="bounded", options={"xatol": 1e-12})

    # Global uniqueness: inhibitory fixed point is monotone in rE. Its entire range
    # remains below R/2, so its sigmoid slope is smallest at rE=0.
    ris = [brentq(lambda q: q - R * expit(S * (A[3] * re + A[4] * q - nodes.V0_PV)),
                   0, R, xtol=1e-14) for re in (0, R)]
    assert 0 < ris[0] < ris[1] < R / 2
    si_min = S * ris[0] * (1 - ris[0] / R)
    dri_min = A[3] * si_min / (1 - A[4] * si_min)
    dpdre_bound = (4 / (S * R) - A[0] - A[1] * dri_min) / A[2]
    assert dpdre_bound > 0

    prior = json.loads((ROOT / "notes/2026-10-19_klaus_model_note/points.json").read_text())
    prior_rows = [at_input(p) for p in prior["sweep"]["p"]]
    prior_errors = {key: float(np.max(np.abs(np.array(prior["sweep"][old]) -
                          np.array([r[key] for r in prior_rows]))))
                    for key, old in (("pyramidal_rate_per_s", "r_eq"),
                                     ("spectral_abscissa_per_s", "mu"),
                                     ("leading_frequency_hz", "f_lin"))}
    references = {}
    selections = {"lower_quiet": lower["p_per_s"] - 20,
                  "near_lower_inside": lower["p_per_s"] + 2,
                  "native_plus_tonic": baselines["plus"]["tonic_input_per_s"],
                  "native_plus_frozen_mean": baselines["plus"]["frozen_native_mean_input_per_s"],
                  "native_plus_frozen_mean_plus_2mV": baselines["plus"]["frozen_native_mean_input_per_s"] + 2 / A[2],
                  "native_plus_tonic_plus_2mV": baselines["plus"]["tonic_input_per_s"] + 2 / A[2],
                  "peak_equilibrium_growth": at_voltage(peak.x)["p_per_s"],
                  "pyramidal_sigmoid_inflection": equilibrium_at_voltage(nodes.V0_P2)[0],
                  "near_upper_inside": upper["p_per_s"] - 20,
                  "upper_quiet": upper["p_per_s"] + 20}
    for label, p in selections.items():
        references[label] = at_input(p)
        references[label]["equivalent_constant_polarization_from_native_tonic_mv"] = A[2] * (p - baselines["plus"]["tonic_input_per_s"])
    assert max(r["rhs_relative_to_synaptic_term"] for r in rows) < 1e-12
    out = dict(scope="Isolated equilibrium and local Hopf algebra only; no cycle or network simulation.",
               target=TARGET, target_label="L_rostralmiddlefrontal", acceleration=rc.K,
               sources=pins, baselines=baselines, synaptic_steady_gains=A.tolist(),
               input_shift_per_mv_per_s=1 / A[2], crossings=crossings,
               upper_boundary_from_native_plus=dict(
                   input_ratio_tonic=upper["p_per_s"] / baselines["plus"]["tonic_input_per_s"],
                   input_ratio_frozen_mean=upper["p_per_s"] / baselines["plus"]["frozen_native_mean_input_per_s"],
                   constant_polarization_equivalent_from_tonic_mv=A[2] * (upper["p_per_s"] - baselines["plus"]["tonic_input_per_s"]),
                   constant_polarization_equivalent_from_frozen_mean_mv=A[2] * (upper["p_per_s"] - baselines["plus"]["frozen_native_mean_input_per_s"])),
               reference_points=references,
               uniqueness=dict(inhibitory_rate_endpoint_values=ris,
                               dp_dre_global_positive_lower_bound=dpdre_bound,
                               statement="One equilibrium for every finite p; no equilibrium folds or multiple equilibria. Does not exclude multiple limit cycles or network attractors."),
               screen=dict(voltage_range_mv=[float(voltage[0]), float(voltage[-1])],
                           p_range_per_s=[rows[0]["p_per_s"], rows[-1]["p_per_s"]],
                           n_points=len(rows), central_step_mv=0.005,
                           max_unstable_eigenvalues=max(r["unstable_eigenvalues"] for r in rows),
                           other_eigenvalues_max_real_per_s=max(r["other_eigenvalues_max_real_per_s"] for r in rows),
                           maximum_rhs_residual=max(r["rhs_max_abs"] for r in rows),
                           maximum_relative_rhs_residual=max(r["rhs_relative_to_synaptic_term"] for r in rows),
                           sampled_only_two_hopf_crossings=True),
               prior_300_to_430_agreement_max_abs=prior_errors,
               diagram_rows=[rows[i] for i in range(0, len(rows), 10)],
               wall_s=time.monotonic() - start)
    (HERE / "input_screen.json").write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"crossings": crossings, "reference_points": references,
                      "uniqueness": out["uniqueness"], "screen": out["screen"],
                      "prior_agreement": prior_errors, "wall_s": out["wall_s"]}, indent=2))


if __name__ == "__main__":
    main()
