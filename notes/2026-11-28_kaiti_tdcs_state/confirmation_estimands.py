"""Analysis reference for CONTINUATION_PROTOCOL.md; no simulation or record admission.

Covariance axes: (draw, state, arm, window, node, node). Each matrix must be
the accepted ISO-band covariance from one complete scoring window, computed
under the same-state, same-draw zero-field normalization. Covariance entries
and their diagonal powers have squared observable units (dimensionless for
fractional BOLD); FC and natural-log power effects are dimensionless.

Eight draws and ten windows are required by default. Smaller synthetic
ensembles require an explicit expected_draws override, recorded in the output.
The caller must verify their timestamps,
common normalization, continuous observation, and archive provenance. Array
validation cannot establish those properties. Optional ``resolved_nodes`` is
a common trajectory-level scientific resolution mask for power and FC, not an
inferred floor. Separately named power_resolved_nodes and fc_resolved_nodes
override that common mask for their respective assessments. These Boolean
masks have D,S,A,N axes. Absolute powers are retained even when unassessed;
log effects require both the arm and its baseline to be resolved and positive.
Zero variance is always unresolved for FC. No epsilon, clipping, zero fill,
nanmean, or silently varying draw/edge subset is used in reported estimates.

Run this file with --check to write only the companion synthetic-check JSON.
These checks validate estimands, not any neural data or production outcome.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


BOOTSTRAP_SEED = 20261128
BOOTSTRAP_RESAMPLES = 20_000


def _real_array(value, name):
    array = np.asarray(value)
    if array.dtype.kind not in "fiu" or not np.all(np.isfinite(array)):
        raise ValueError(f"{name} must contain finite real numbers")
    return array.astype(np.float64, copy=False)


def validate_covariances(covariance, expected_windows=10, tolerance=1e-10):
    """Reject missing/nonfinite matrices, asymmetry, negative variance and non-PSD.

Symmetry and eigenvalue tolerances are relative to each matrix's largest
absolute entry and largest absolute eigenvalue, respectively. No matrix is
altered to make it pass. Exact all-zero covariance is valid but has no FC.
"""
    cov = _real_array(covariance, "covariance")
    if (cov.ndim != 6 or cov.shape[-1] != cov.shape[-2]
            or min(cov.shape) < 1 or cov.shape[-1] < 2):
        raise ValueError("covariance requires nonempty D,S,A,W,N,N axes, N >= 2")
    if not isinstance(expected_windows, int) or expected_windows < 1:
        raise ValueError("expected_windows must be a positive integer")
    if cov.shape[3] != expected_windows:
        raise ValueError(f"all {expected_windows} complete windows are required")
    if not np.isfinite(tolerance) or not 0 <= tolerance <= 1e-8:
        raise ValueError("invalid covariance roundoff tolerance")
    scale = np.max(np.abs(cov), axis=(-2, -1))
    asymmetry = np.max(np.abs(cov - cov.swapaxes(-1, -2)), axis=(-2, -1))
    if np.any(asymmetry > tolerance * scale):
        raise ValueError("covariance is asymmetric")
    if np.any(np.diagonal(cov, axis1=-2, axis2=-1) < 0):
        raise ValueError("covariance has negative variance")
    eigenvalues = np.linalg.eigvalsh(cov)
    eigen_scale = np.max(np.abs(eigenvalues), axis=-1)
    if np.any(eigenvalues[..., 0] < -tolerance * eigen_scale):
        raise ValueError("covariance is not positive semidefinite")
    # A zero-variance variable cannot have any nonzero covariance. This exact
    # identity is checked separately, even below the relative PSD tolerance.
    zero = np.diagonal(cov, axis1=-2, axis2=-1) == 0
    if np.any(zero & (np.max(np.abs(cov), axis=-1) != 0)):
        raise ValueError("zero variance has nonzero covariance")
    return cov


def covariance_to_fc(covariance, resolved_nodes=None):
    """Normalize validated covariance; unresolved rows/columns remain NaN.

Returns FC and the explicit resolved-node mask. Scientific resolution flags
may exclude positive-variance nodes; they never restore zero-variance nodes.
"""
    cov = np.asarray(covariance, dtype=np.float64)
    variance = np.diagonal(cov, axis1=-2, axis2=-1)
    resolved = variance > 0
    if resolved_nodes is not None:
        flags = np.asarray(resolved_nodes)
        if flags.dtype != bool or flags.shape != variance.shape:
            raise ValueError("resolved_nodes must be Boolean with covariance node axes")
        resolved = resolved & flags
    denominator = np.sqrt(variance)[..., :, None] * np.sqrt(variance)[..., None, :]
    edges = resolved[..., :, None] & resolved[..., None, :]
    fc = np.full(cov.shape, np.nan)
    np.divide(cov, denominator, out=fc, where=edges)
    return fc, resolved


def aggregate_trajectories(covariance, expected_windows=10, resolved_nodes=None):
    """Average window covariance first; return equal-draw FC and explicit counts."""
    cov = validate_covariances(covariance, expected_windows)
    pooled = cov.mean(axis=3)
    fc, resolved = covariance_to_fc(pooled, resolved_nodes)
    window_flags = None if resolved_nodes is None else np.asarray(resolved_nodes)[..., None, :]
    if window_flags is not None:
        window_flags = np.broadcast_to(window_flags, cov.shape[:-1])
    window_fc, _ = covariance_to_fc(cov, window_flags)
    return {
        "covariance": pooled,
        "power": np.diagonal(pooled, axis1=-2, axis2=-1),
        "fc": fc,
        "resolved_nodes": resolved,
        "zero_variance_nodes": np.diagonal(pooled, axis1=-2, axis2=-1) == 0,
        "fc_mean_over_draws": fc.mean(axis=0),
        "fc_unresolved_draw_count": (~np.isfinite(fc)).sum(axis=0),
        "secondary_mean_window_fc": window_fc.mean(axis=3),
    }


def power_effects(window_power, baseline_arm, expected_windows=10, resolved_nodes=None):
    """Mean windows, then log each arm/baseline ratio, preserving draw pairing.

Input axes are D,S,A,W,N. Zero numerator or denominator yields NaN with
explicit flags. Absolute zero powers remain in ``mean_power``; no floor is
invented to turn them into finite log effects. An explicit D,S,A,N scientific
resolution mask also makes an arm/baseline log ratio unassessed if either
operand is unresolved, even when its power is positive. Absolute powers and
the mask are returned unchanged; no resolved-only draw estimate is formed.
"""
    power = _real_array(window_power, "window_power")
    if power.ndim != 5 or min(power.shape) < 1 or power.shape[3] != expected_windows:
        raise ValueError("power requires complete D,S,A,W,N axes")
    if np.any(power < 0):
        raise ValueError("power must be nonnegative")
    _indices(power.shape[2], [baseline_arm], "baseline arm")
    means = power.mean(axis=3)
    baseline = means[:, :, baseline_arm:baseline_arm + 1, :]
    positive = (means > 0) & (baseline > 0)
    assessed = np.ones(means.shape, dtype=bool)
    if resolved_nodes is not None:
        assessed = np.asarray(resolved_nodes)
        if assessed.dtype != bool or assessed.shape != means.shape:
            raise ValueError("power resolved_nodes must be Boolean with D,S,A,N axes")
    assessed_baseline = assessed[:, :, baseline_arm:baseline_arm + 1, :]
    resolved = positive & assessed & assessed_baseline
    effect = np.full(means.shape, np.nan)
    # Log difference equals log of the ratio of arithmetic window means,
    # while avoiding overflow/underflow from forming the ratio itself.
    log_means = np.full(means.shape, np.nan)
    np.log(means, out=log_means, where=means > 0)
    log_baseline = np.full(baseline.shape, np.nan)
    np.log(baseline, out=log_baseline, where=baseline > 0)
    np.subtract(log_means, log_baseline, out=effect, where=resolved)
    return {"window_power": power, "mean_power": means, "log_effect": effect,
            "zero_numerator": means == 0,
            "zero_baseline": np.broadcast_to(baseline == 0, means.shape),
            "scientifically_resolved_nodes": assessed,
            "scientifically_resolved_baseline": np.broadcast_to(assessed_baseline, means.shape),
            "resolved": resolved}


def _indices(length, indices, name):
    if (any(not isinstance(i, (int, np.integer)) or isinstance(i, (bool, np.bool_))
            or not 0 <= i < length for i in indices)
            or len(set(indices)) != len(indices)):
        raise ValueError(f"{name} indices must be distinct integers in range")


def bootstrap_indices(draws, resamples=BOOTSTRAP_RESAMPLES, seed=BOOTSTRAP_SEED):
    """One common draw-index array for every cell and endpoint in an analysis."""
    if draws < 2 or resamples < 2:
        raise ValueError("bootstrap requires at least two draws and resamples")
    return np.random.default_rng(seed).integers(0, draws, size=(resamples, draws))


def summarize_paired(per_draw, indices):
    """Equal-draw mean and 95% percentile interval from whole paired blocks.

Any unresolved draw makes that unconditional endpoint and its interval
unresolved. Other endpoints are retained with their own explicit counts;
no conditional resolved-only estimate is calculated.
"""
    values = np.asarray(per_draw, dtype=np.float64)
    if values.ndim < 1 or np.any(np.isinf(values)):
        raise ValueError("per_draw must have a draw axis and finite values or NaN")
    if (indices.ndim != 2 or indices.shape[1] != values.shape[0]
            or indices.dtype.kind not in "iu" or np.any(indices < 0)
            or np.any(indices >= values.shape[0])):
        raise ValueError("bootstrap indices do not match the complete draw blocks")
    shape = values.shape[1:]
    flat = values.reshape(values.shape[0], -1)
    missing = (~np.isfinite(flat)).sum(axis=0)
    complete = missing == 0
    mean = np.full(flat.shape[1], np.nan)
    interval = np.full((2, flat.shape[1]), np.nan)
    se = np.full(flat.shape[1], np.nan)
    if np.any(complete):
        complete_values = flat[:, complete]
        mean[complete] = complete_values.mean(axis=0)
        sampled_means = complete_values[indices].mean(axis=1)
        interval[:, complete] = np.quantile(sampled_means, [0.025, 0.975], axis=0)
        se[complete] = sampled_means.std(axis=0, ddof=1)
    return {"per_draw": values, "mean": mean.reshape(shape),
            "ci95_percentile": interval.reshape((2,) + shape),
            "bootstrap_standard_error": se.reshape(shape),
            "unresolved_draw_count": missing.reshape(shape),
            "resolved": complete.reshape(shape)}


def analyze_confirmation(covariance, *, target, current_state, deeper_state,
                         baseline_arm, negative_arm, positive_arm,
                         own_window_power=None, resolved_nodes=None,
                         power_resolved_nodes=None, fc_resolved_nodes=None,
                         own_power_resolved_nodes=None,
                         expected_draws=8, expected_windows=10, resamples=BOOTSTRAP_RESAMPLES,
                         seed=BOOTSTRAP_SEED):
    """Return protocol estimands, with explicit state/arm indices and one bootstrap.

Primary power interaction = (negative minus baseline log power at deeper
state) minus the same effect at current state. Primary target-row FC
interaction = (positive minus negative FC at deeper state) minus the same
contrast at current state. Self edges are excluded once by fixed node index.
Own-normalization powers, when supplied, have D,S,A,W,N axes and are secondary.
The common resolved_nodes mask applies to both power and FC unless separately
overridden by power_resolved_nodes or fc_resolved_nodes. Own power inherits
the effective primary power mask unless own_power_resolved_nodes is supplied.
No mask is inferred from positivity alone. None means no additional scientific
resolution exclusion, and the caller is responsible for supplying assessments.
All masks have D,S,A,N axes. Eight complete draws are required unless the
caller explicitly overrides expected_draws for a nonproduction reference run.
"""
    if (not isinstance(expected_draws, (int, np.integer)) or isinstance(expected_draws, (bool, np.bool_))
            or expected_draws < 2):
        raise ValueError("expected_draws must be an integer >= 2")
    shape = np.shape(covariance)
    if len(shape) != 6 or shape[0] != expected_draws:
        raise ValueError(f"all {expected_draws} complete paired draws are required")
    fc_mask = resolved_nodes if fc_resolved_nodes is None else fc_resolved_nodes
    power_mask = resolved_nodes if power_resolved_nodes is None else power_resolved_nodes
    own_mask = power_mask if own_power_resolved_nodes is None else own_power_resolved_nodes
    agg = aggregate_trajectories(covariance, expected_windows, fc_mask)
    draws, states, arms, nodes, _ = agg["fc"].shape
    _indices(nodes, [target], "target")
    _indices(states, [current_state, deeper_state], "state")
    _indices(arms, [baseline_arm, negative_arm, positive_arm], "arm")
    window_power = np.diagonal(covariance, axis1=-2, axis2=-1)
    powers = power_effects(window_power, baseline_arm, expected_windows, power_mask)
    state_effect = powers["log_effect"][:, :, negative_arm, target]
    power_interaction = state_effect[:, deeper_state] - state_effect[:, current_state]
    edge_nodes = np.delete(np.arange(nodes), target)
    rows = agg["fc"][..., target, :][..., edge_nodes]
    state_row_contrast = rows[:, :, positive_arm] - rows[:, :, negative_arm]
    row_interaction = state_row_contrast[:, deeper_state] - state_row_contrast[:, current_state]
    # Plain mean deliberately propagates any unresolved edge in the complete row.
    row_mean_interaction = row_interaction.mean(axis=-1)
    indices = bootstrap_indices(draws, resamples, seed)
    endpoints = {
        "negative_log_power_by_state": state_effect,
        "negative_log_power_state_interaction": power_interaction,
        "positive_minus_negative_fc_by_state": state_row_contrast,
        "target_row_fc_state_interaction": row_interaction,
        "target_row_mean_fc_state_interaction": row_mean_interaction,
    }
    summaries = {name: summarize_paired(values, indices) for name, values in endpoints.items()}
    edge_se = summaries["target_row_fc_state_interaction"]["bootstrap_standard_error"]
    output = {"aggregation": agg, "primary_power": powers, "summaries": summaries,
              "target_edge_nodes": edge_nodes, "bootstrap_indices": indices,
              "bootstrap_seed": seed, "bootstrap_resamples": resamples,
              "expected_draws": int(expected_draws), "observed_draws": draws,
              "draw_count_override": expected_draws != 8,
              "resolution_policy": "Separate power/FC masks override common resolved_nodes; unresolved operands propagate.",
              "rms_edge_standard_error": float(np.sqrt(np.mean(edge_se ** 2))),
              "scope": "Paired initialization ensemble; pointwise intervals, no simultaneous test."
                       + (" Draw-count override: nonproduction reference run." if expected_draws != 8 else "")}
    if own_window_power is not None:
        if np.shape(own_window_power) != window_power.shape:
            raise ValueError("own powers must match primary D,S,A,W,N axes")
        own = power_effects(own_window_power, baseline_arm, expected_windows, own_mask)
        own_state = own["log_effect"][:, :, negative_arm, target]
        output["secondary_own_power"] = own
        output["secondary_own_power_interaction"] = summarize_paired(
            own_state[:, deeper_state] - own_state[:, current_state], indices)
    return output


def synthetic_checks():
    """Small deterministic witnesses; no accepted data or simulation imports."""
    checks = {}

    def check(name, condition, **evidence):
        checks[name] = {"pass": bool(condition), **evidence}

    def refuses(name, callback):
        try:
            callback()
        except ValueError as error:
            check(name, True, reason=str(error))
        else:
            check(name, False, reason="invalid input was accepted")

    cov = np.empty((4, 2, 3, 10, 3, 3))
    for d in range(4):
        for s in range(2):
            for a in range(3):
                for w in range(10):
                    loading = np.array([0.2 + 0.04*d, 0.3 + 0.03*s, 0.4 + 0.02*a])
                    cov[d, s, a, w] = (np.eye(3) + np.outer(loading, loading)) * (
                        1 + w/10 + 0.2*d + 0.1*s*a)
    before = hashlib.sha256(cov.tobytes()).hexdigest()
    result = analyze_confirmation(cov, target=0, current_state=0, deeper_state=1,
                                  baseline_arm=0, negative_arm=1, positive_arm=2, expected_draws=4)
    check("inputs_not_mutated", before == hashlib.sha256(cov.tobytes()).hexdigest())
    check("bootstrap_20000_fixed_seed", result["bootstrap_indices"].shape == (20_000, 4)
          and np.array_equal(result["bootstrap_indices"], bootstrap_indices(4)))
    index = result["bootstrap_indices"]
    rows = result["aggregation"]["fc"][..., 0, 1:]
    manually_sampled = ((rows[index, 1, 2] - rows[index, 1, 1])
                        - (rows[index, 0, 2] - rows[index, 0, 1])).mean(axis=1)
    expected = np.quantile(manually_sampled, [0.025, 0.975], axis=0)
    error = np.max(np.abs(expected - result["summaries"]["target_row_fc_state_interaction"]
                          ["ci95_percentile"]))
    check("paired_resampling_across_all_cells", error < 1e-15,
          max_interval_error=float(error), shared_index_sha256=hashlib.sha256(index.tobytes()).hexdigest())
    manual_power_interaction = np.array([
        np.log(np.mean(cov[d, 1, 1, :, 0, 0]) / np.mean(cov[d, 1, 0, :, 0, 0]))
        - np.log(np.mean(cov[d, 0, 1, :, 0, 0]) / np.mean(cov[d, 0, 0, :, 0, 0]))
        for d in range(4)])
    power_summary = result["summaries"]["negative_log_power_state_interaction"]
    check("negative_power_interaction_sign_and_pairing",
          np.allclose(manual_power_interaction, power_summary["per_draw"], rtol=0, atol=1e-15)
          and np.allclose(np.quantile(manual_power_interaction[index].mean(axis=1), [.025, .975]),
                          power_summary["ci95_percentile"], rtol=0, atol=1e-15))
    own = np.diagonal(cov, axis1=-2, axis2=-1).copy()
    own[:, 1, 1] *= np.exp(np.arange(4.)[:, None, None] / 10)
    own_result = analyze_confirmation(cov, target=0, current_state=0, deeper_state=1,
                                     baseline_arm=0, negative_arm=1, positive_arm=2,
                                     own_window_power=own, expected_draws=4)
    expected_own = manual_power_interaction + np.arange(4.) / 10
    check("own_power_secondary_shared_resamples",
          np.array_equal(own_result["bootstrap_indices"], index)
          and np.allclose(own_result["secondary_own_power_interaction"]["ci95_percentile"],
                          np.quantile(expected_own[index].mean(axis=1), [.025, .975]),
                          rtol=0, atol=1e-15))
    # A draw-specific nuisance cancels only under common block resampling.
    nuisance = np.arange(4.0)
    paired_difference = (nuisance[index] + 2 - nuisance[index]).mean(axis=1)
    check("paired_draw_nuisance_cancels", np.array_equal(paired_difference, np.full(20_000, 2.0)))

    two_windows = np.array([[[[[[1., .5], [.5, 1.]], [[9., 1.5], [1.5, 1.]]]]]])
    aggregate = aggregate_trajectories(two_windows, expected_windows=2)
    pooled_fc = float(aggregate["fc"][0, 0, 0, 0, 1])
    mean_fc = float(aggregate["secondary_mean_window_fc"][0, 0, 0, 0, 1])
    check("covariance_average_not_mean_fc", abs(pooled_fc - mean_fc) > .01,
          pooled_fc=pooled_fc, mean_window_fc=mean_fc)
    wp = np.ones((2, 1, 2, 2, 1))
    wp[:, 0, 0, :, 0] = [1., 9.]
    wp[:, 0, 1, :, 0] = [2., 9.]
    effect = float(power_effects(wp, 0, 2)["log_effect"][0, 0, 1, 0])
    wrong = float(np.log(wp[0, 0, 1, :, 0] / wp[0, 0, 0, :, 0]).mean())
    check("log_mean_power_ratio_not_mean_logs", abs(effect - np.log(11/10)) < 1e-15
          and abs(effect - wrong) > .1, specified_effect=effect, mean_window_log_effect=wrong)
    wp[1, 0, 1, :, 0] *= 3
    pe = power_effects(wp, 0, 2)
    mean_draw_effect = pe["log_effect"][:, 0, 1, 0].mean()
    ensemble_power_effect = np.log(pe["mean_power"][:, 0, 1, 0].mean()
                                   / pe["mean_power"][:, 0, 0, 0].mean())
    check("equal_draw_log_effect_not_ensemble_power_ratio",
          abs(mean_draw_effect - ensemble_power_effect) > .1,
          mean_draw_effect=float(mean_draw_effect), ensemble_power_effect=float(ensemble_power_effect))

    factors = np.array([.2, 3., 7.])
    scaled = cov * factors[None, None, None, None, :, None] * factors[None, None, None, None, None, :]
    fc_error = float(np.max(np.abs(aggregate_trajectories(scaled)["fc"] - result["aggregation"]["fc"])))
    check("fc_positive_node_rescale_invariance", fc_error < 1e-14, max_error=fc_error)
    rank_one = np.ones((2, 1, 1, 10, 3, 3))
    check("constant_fc_edge_pattern_is_valid", np.array_equal(aggregate_trajectories(rank_one)["fc"],
                                                             np.ones((2, 1, 1, 3, 3))))
    zero = cov.copy(); zero[0, 1, 2, :, 1, :] = 0; zero[0, 1, 2, :, :, 1] = 0
    zr = analyze_confirmation(zero, target=0, current_state=0, deeper_state=1,
                              baseline_arm=0, negative_arm=1, positive_arm=2, expected_draws=4)
    zs = zr["summaries"]["target_row_fc_state_interaction"]
    check("zero_variance_unresolved_no_subset_or_zero_fill",
          np.isnan(zs["mean"][0]) and zs["unresolved_draw_count"][0] == 1
          and np.isfinite(zs["mean"][1])
          and np.isnan(zr["summaries"]["target_row_mean_fc_state_interaction"]["mean"])
          and np.isnan(zr["rms_edge_standard_error"]))
    zero_power = np.zeros((2, 1, 2, 10, 1))
    zp = power_effects(zero_power, 0)
    check("zero_power_log_is_explicitly_unresolved", np.isnan(zp["log_effect"]).all()
          and zp["zero_baseline"].all() and zp["zero_numerator"].all())
    flags = np.ones((4, 2, 3, 3), dtype=bool); flags[0, 0, 0, 2] = False
    flagged = aggregate_trajectories(cov, resolved_nodes=flags)
    check("scientific_resolution_flags_preserved", np.isnan(flagged["fc"][0, 0, 0, :, 2]).all()
          and flagged["fc_unresolved_draw_count"][0, 0, 0, 2] == 1)
    common_flags = np.ones((4, 2, 3, 3), dtype=bool)
    common_flags[0, 1, 1, 0] = False
    unresolved = analyze_confirmation(cov, target=0, current_state=0, deeper_state=1,
                                      baseline_arm=0, negative_arm=1, positive_arm=2,
                                      expected_draws=4, resolved_nodes=common_flags,
                                      own_window_power=own)
    us = unresolved["summaries"]["negative_log_power_state_interaction"]
    check("unresolved_positive_power_no_primary_effect_or_ci",
          np.isnan(us["per_draw"][0]) and np.isnan(us["mean"])
          and np.isnan(us["ci95_percentile"]).all() and us["unresolved_draw_count"] == 1
          and np.array_equal(unresolved["primary_power"]["window_power"],
                             np.diagonal(cov, axis1=-2, axis2=-1))
          and np.array_equal(unresolved["primary_power"]["mean_power"], result["primary_power"]["mean_power"])
          and np.isnan(unresolved["secondary_own_power_interaction"]["mean"]),
          unresolved_draw_count=int(us["unresolved_draw_count"]), absolute_powers_retained=True)
    baseline_flags = np.ones((4, 2, 3, 3), dtype=bool)
    baseline_flags[0, 1, 0, 0] = False
    ub = power_effects(np.diagonal(cov, axis1=-2, axis2=-1), 0, resolved_nodes=baseline_flags)
    check("unresolved_baseline_invalidates_all_paired_power_effects",
          np.isnan(ub["log_effect"][0, 1, :, 0]).all()
          and (ub["mean_power"][0, 1, :, 0] > 0).all())
    separate = analyze_confirmation(cov, target=0, current_state=0, deeper_state=1,
                                    baseline_arm=0, negative_arm=1, positive_arm=2,
                                    expected_draws=4, resolved_nodes=common_flags,
                                    power_resolved_nodes=np.ones(common_flags.shape, dtype=bool))
    check("explicit_separate_power_fc_assessments",
          np.isfinite(separate["summaries"]["negative_log_power_state_interaction"]["mean"])
          and np.isnan(separate["summaries"]["target_row_mean_fc_state_interaction"]["mean"]))
    check("synthetic_draw_override_recorded", result["draw_count_override"]
          and result["expected_draws"] == result["observed_draws"] == 4
          and "nonproduction" in result["scope"])
    refuses("seven_draws_refused_by_default", lambda: analyze_confirmation(
        np.repeat(cov[:1], 7, axis=0), target=0, current_state=0, deeper_state=1,
        baseline_arm=0, negative_arm=1, positive_arm=2))
    eight = analyze_confirmation(np.concatenate([cov, cov]), target=0, current_state=0, deeper_state=1,
                                 baseline_arm=0, negative_arm=1, positive_arm=2)
    check("eight_draws_default_admitted", not eight["draw_count_override"]
          and eight["expected_draws"] == eight["observed_draws"] == 8)
    refuses("missing_window_refused", lambda: aggregate_trajectories(cov[:, :, :, :-1]))
    invalid = cov.copy(); invalid[0, 0, 0, 0, 0, 0] = np.nan
    refuses("nonfinite_refused", lambda: aggregate_trajectories(invalid))
    asymmetric = cov.copy(); asymmetric[0, 0, 0, 0, 0, 1] += .1
    refuses("asymmetry_refused", lambda: aggregate_trajectories(asymmetric))
    indefinite = cov.copy(); indefinite[0, 0, 0, 0, 0, 1] = 100; indefinite[0, 0, 0, 0, 1, 0] = 100
    refuses("non_psd_refused", lambda: aggregate_trajectories(indefinite))
    negative = cov.copy(); negative[0, 0, 0, 0, 0, 0] = -1
    refuses("negative_variance_refused", lambda: aggregate_trajectories(negative))
    corrupt_zero = cov.copy(); corrupt_zero[0, 0, 0, 0, 0, 0] = 0
    refuses("zero_variance_nonzero_covariance_refused", lambda: aggregate_trajectories(corrupt_zero))
    refuses("duplicate_arm_refused", lambda: analyze_confirmation(
        cov, target=0, current_state=0, deeper_state=1, baseline_arm=0, negative_arm=1,
        positive_arm=1, expected_draws=4))
    return {"scope": "Synthetic estimand checks only; no simulation or production admission.",
            "pass_all": all(item["pass"] for item in checks.values()),
            "bootstrap_seed": BOOTSTRAP_SEED, "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
            "checks": checks}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="write synthetic-check evidence")
    args = parser.parse_args()
    if not args.check:
        parser.error("use --check; this file has no simulation or production-data CLI")
    evidence = synthetic_checks()
    here = Path(__file__)
    evidence["source_sha256"] = hashlib.sha256(here.read_bytes()).hexdigest()
    evidence["protocol_sha256"] = hashlib.sha256(here.with_name("CONTINUATION_PROTOCOL.md").read_bytes()).hexdigest()
    evidence["numpy_version"] = np.__version__
    here.with_name("confirmation_estimands_checks.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"pass_all": evidence["pass_all"], "checks": len(evidence["checks"]),
                      "source_sha256": evidence["source_sha256"]}))
    raise SystemExit(0 if evidence["pass_all"] else 1)
