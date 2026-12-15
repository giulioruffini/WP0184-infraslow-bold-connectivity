"""Balloon–Windkessel observation for the selected models.

The hemodynamic state consists of the vascular signal, flow, blood volume
and deoxyhemoglobin content. The BOLD observation follows Stephan et al.
(2007), Eq. B9. Time is in seconds.
"""
import numpy as np
from scipy.linalg import expm

KAPPA, GAMMA, TAU, ALPHA, E0, V0, CHI = 0.65, 0.41, 0.98, 0.32, 0.4, 0.04, 1.0
EPSILON = 1.43
K1 = 4.3 * 40.3 * E0 * 0.04
K2 = EPSILON * 25 * E0 * 0.04
K3 = 1.0 - EPSILON  # coefficient of (1 - v), Stephan et al., Eq. B9


def linear_matrices():
    """A_H, B_H, C_H for h = (s, f-1, v-1, q-1) and y_L = C_H h."""
    eta = 1 + (1 - E0) * np.log(1 - E0) / E0                     # d[f E(f)/E0]/df at f = 1
    A = np.array([[-KAPPA, -GAMMA, 0, 0],
                  [1, 0, 0, 0],
                  [0, 1 / TAU, -1 / (ALPHA * TAU), 0],
                  [0, eta / TAU, -(1 / ALPHA - 1) / TAU, -1 / TAU]], float)
    B = np.array([CHI, 0, 0, 0], float)
    C = V0 * np.array([0, 0, K2 - K3, -(K1 + K2)], float)
    return A, B, C


def _interval_maps(h):
    A, B, _ = linear_matrices()
    G = np.zeros((6, 6))
    G[:4, :4] = A
    G[:4, 4] = B
    G[4, 5] = 1.0
    P = expm(G * h)
    return P[:4, :4], P[:4, 4], P[:4, 5]
