"""Closed-form checks independent of the PING implementation.

Run with python tests/test_linear_reference.py from manuscript/code/ping,
or use unittest discovery. Requires NumPy and SciPy only.
"""

from pathlib import Path
import sys
import unittest

import numpy as np
from numpy.testing import assert_allclose

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from linear_reference import (discrete_transition, in_seconds,
                              projected_power_covariance, stationary_covariance)


class LinearReferenceTests(unittest.TestCase):
    def test_scalar_real_ou_power(self):
        kappa, sigma = 0.7, 1.3
        A, L = np.array([[-kappa]]), np.array([sigma])
        S = stationary_covariance(A, L)
        expected_S = sigma ** 2 / (2 * kappa)
        assert_allclose(S, [[expected_S]])
        lags = np.array([0.0, 0.2, 1.0, 4.0])
        result = projected_power_covariance(A, S, [1], lags)
        self.assertAlmostEqual(result.mean_power, expected_S)
        assert_allclose(result.covariance, 2 * expected_S ** 2 * np.exp(-2 * kappa * lags))
        assert_allclose(result.K, result.P)

    def test_circular_complex_mode(self):
        kappa, omega, sigma = 0.4, 17.0, 0.8
        A = np.array([[-kappa, -omega], [omega, -kappa]])
        S = stationary_covariance(A, sigma * np.eye(2))
        lags = np.array([0.0, 0.1, 0.7, 2.0])
        # p^H x = x_0 + i x_1.
        result = projected_power_covariance(A, S, [1, -1j], lags)
        power = sigma ** 2 / kappa
        assert_allclose(result.K, power * np.exp((-kappa + 1j * omega) * lags))
        assert_allclose(result.P, 0, atol=1e-14)
        assert_allclose(result.covariance, power ** 2 * np.exp(-2 * kappa * lags))

    def test_real_forcing_improper_complex_mode(self):
        kappa, omega, sigma = 0.3, 2.0, 0.7
        lam = -kappa + 1j * omega
        A = np.array([[-kappa, -omega], [omega, -kappa]])
        S = stationary_covariance(A, [sigma, 0])
        lags = np.array([0.0, 0.2, 1.0, 3.0])
        result = projected_power_covariance(A, S, [1, -1j], lags)
        K0, P0 = sigma ** 2 / (2 * kappa), -sigma ** 2 / (2 * lam)
        assert_allclose(result.K, K0 * np.exp(lam * lags))
        assert_allclose(result.P, P0 * np.exp(lam * lags))
        self.assertGreater(abs(result.P[0]), 0.1)
        assert_allclose(result.covariance, (K0 ** 2 + abs(P0) ** 2) * np.exp(-2 * kappa * lags))
        assert_allclose(result.correlation, np.exp(-2 * kappa * lags))

    def test_multiple_modes_are_not_one_exponential(self):
        A = np.diag([-0.2, -0.9])
        S = stationary_covariance(A, np.diag([0.6, 1.1]))
        lags = np.array([0.1, 0.8, 3.0])  # normalization must not assume lags[0]=0
        result = projected_power_covariance(A, S, [1, 1], lags)
        K = 0.6 ** 2 / 0.4 * np.exp(-0.2 * lags) + 1.1 ** 2 / 1.8 * np.exp(-0.9 * lags)
        K0 = 0.6 ** 2 / 0.4 + 1.1 ** 2 / 1.8
        assert_allclose(result.covariance, 2 * K ** 2)
        assert_allclose(result.correlation, (K / K0) ** 2)

    def test_colored_input_augmented_state(self):
        # dx=(-a*x+u)dt, du=-b*u*dt+sigma*dW; x has differentiable covariance at zero.
        a, b, sigma = 0.3, 1.1, 0.5
        A = np.array([[-a, 1], [0, -b]])
        S = stationary_covariance(A, [0, sigma])
        lags = np.array([0.0, 0.4, 2.0])
        normalized_x_covariance = (b * np.exp(-a * lags) - a * np.exp(-b * lags)) / (b - a)
        expected_S00 = sigma ** 2 / (2 * a * b * (a + b))
        self.assertAlmostEqual(S[0, 0], expected_S00)
        result = projected_power_covariance(A, S, [1, 0], lags)
        assert_allclose(result.correlation, normalized_x_covariance ** 2)

    def test_time_units_preserve_covariance_and_transition(self):
        A_ms = np.array([[-0.002, -0.3], [0.3, -0.002]])
        L_ms = np.array([[0.01], [0.0]])
        A_s, L_s = in_seconds(A_ms, L_ms, 0.001)
        S_ms = stationary_covariance(A_ms, L_ms)
        S_s = stationary_covariance(A_s, L_s)
        assert_allclose(S_s, S_ms, atol=1e-14)
        p, seconds = [1, -1j], np.array([0.0, 0.01, 0.3])
        ms_result = projected_power_covariance(A_ms, S_ms, p, seconds * 1000)
        s_result = projected_power_covariance(A_s, S_s, p, seconds)
        assert_allclose(s_result.covariance, ms_result.covariance, atol=1e-14)
        F_ms, Q_ms = discrete_transition(A_ms, L_ms, 0.1)
        F_s, Q_s = discrete_transition(A_s, L_s, 0.0001)
        assert_allclose(F_s, F_ms)
        assert_allclose(Q_s, Q_ms, atol=1e-18)

    def test_exact_step_noise_and_composition(self):
        kappa, sigma, dt = 0.8, 1.2, 0.03
        A, L = [[-kappa]], [sigma]
        F, Q = discrete_transition(A, L, dt)
        assert_allclose(F, [[np.exp(-kappa * dt)]])
        assert_allclose(Q, [[-sigma ** 2 * np.expm1(-2 * kappa * dt) / (2 * kappa)]])
        A = np.array([[-0.4, 1.3], [-0.7, -0.9]])
        L = np.array([[0.2], [0.5]])
        F, Q = discrete_transition(A, L, dt)
        F2, Q2 = discrete_transition(A, L, 2 * dt)
        assert_allclose(F2, F @ F, atol=1e-15)
        assert_allclose(Q2, F @ Q @ F.T + Q, atol=1e-15)
        S = stationary_covariance(A, L)
        assert_allclose(S, F @ S @ F.T + Q, atol=1e-14)

    def test_stationary_domain_and_zero_variance(self):
        for A in ([[0.0]], [[0.1]]):
            with self.assertRaisesRegex(ValueError, "strictly stable"):
                stationary_covariance(A, [1.0])
        S = stationary_covariance([[-1.0]], [0.0])
        result = projected_power_covariance([[-1.0]], S, [1], [0, 1])
        assert_allclose(result.covariance, 0)
        self.assertTrue(np.all(np.isnan(result.correlation)))
        with self.assertRaises(ValueError):
            stationary_covariance([[np.nan]], [1.0])


if __name__ == "__main__":
    unittest.main()
