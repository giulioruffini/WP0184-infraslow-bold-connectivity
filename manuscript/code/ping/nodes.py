"""Single PING nodes for TN0486 (simulation plan, Part I).

NMM1: the superficial P2/PV gamma loop of the LaNMM, synapses 6-10 of TN0484
      code/lanmm_resonance.py @93a1818 (transcribed from lanmmv11.py), deep-loop inputs removed,
      PV external input zero. Time in seconds. Bifurcation parameter: external input rate p to P2.
NMM2: the Montbrio-Pazo-Roxin E-I PING of TN0484 code/nmm2_ping.py @5e9d98a. Time in ms.
      Bifurcation parameter: common drive eta (applied to E and I). The applied field is off.

Each node exposes rhs(x, par) for a single state vector x (1-D array), the parameter name, and
an initial guess for the equilibrium.
"""
import numpy as np

# ------------------------------------------------------------------ NMM1 (LaNMM P2/PV) -------
# synapses in order: P2<-P2, P2<-PV, ext->P2, PV<-P2, PV<-PV
NMM1_C = np.array([70.0, 550.0, 1.0, 200.0, 100.0])
NMM1_A = np.array([3.25, -30.0, 3.25, 3.25, -30.0])      # mV
NMM1_a = np.array([100.0, 220.0, 100.0, 100.0, 220.0])   # 1/s
R_MAX, R_SLOPE, V0_P2, V0_PV = 5.0, 0.56, 1.0, 6.0        # 1/s, 1/mV, mV, mV


def sigmoid(v, v0):
    return R_MAX / (1.0 + np.exp(R_SLOPE * (v0 - v)))


def nmm1_potentials(x):
    u = x[0::2]
    return u[0] + u[1] + u[2], u[3] + u[4]               # v_P2, v_PV


def nmm1_rhs(x, p):
    """x = (u_1, du_1, ..., u_5, du_5): potentials (mV) and their derivatives (mV/s)."""
    u, du = x[0::2], x[1::2]
    vP2, vPV = u[0] + u[1] + u[2], u[3] + u[4]
    sP2, sPV = sigmoid(vP2, V0_P2), sigmoid(vPV, V0_PV)
    phi = np.array([sP2, sPV, p, sP2, sPV]) * NMM1_C
    out = np.empty_like(x)
    out[0::2] = du
    out[1::2] = NMM1_a * NMM1_A * phi - 2.0 * NMM1_a * du - NMM1_a ** 2 * u
    return out


def nmm1_rate_P2(x):
    return sigmoid(nmm1_potentials(x)[0], V0_P2)


NMM1 = dict(name="NMM1", rhs=nmm1_rhs, n=10, time_unit="s", x0=np.zeros(10))

# ------------------------------------------------------------------ NMM2 (MPR PING) ----------
TAU_E, TAU_A, TAU_I, TAU_G = 15.0, 10.0, 7.5, 2.5          # ms
A_EE, A_EI, A_IE, A_II = 1.0, 1.0, 1.0, 2.0
C_LOC, DELTA = 15.0, 1.0


def nmm2_rhs(x, eta):
    """x = (r_e, v_e, r_i, v_i, s_e, z_e, s_i, z_i); time in ms."""
    r_e, v_e, r_i, v_i, s_e, z_e, s_i, z_i = x
    pi = np.pi
    return np.array([
        (DELTA / (pi * TAU_E) + 2 * r_e * v_e) / TAU_E,
        (eta - (pi * TAU_E * r_e) ** 2 + v_e ** 2) / TAU_E + C_LOC * (A_EE * s_e - A_EI * s_i),
        (DELTA / (pi * TAU_I) + 2 * r_i * v_i) / TAU_I,
        (eta - (pi * TAU_I * r_i) ** 2 + v_i ** 2) / TAU_I + C_LOC * (A_IE * s_e - A_II * s_i),
        z_e / TAU_A, (r_e - 2 * z_e - s_e) / TAU_A,
        z_i / TAU_G, (r_i - 2 * z_i - s_i) / TAU_G,
    ])


NMM2 = dict(name="NMM2", rhs=nmm2_rhs, n=8, time_unit="ms",
            x0=np.array([0.05, -0.2, 0.03, -0.7, 0.05, 0.0, 0.03, 0.0]))


# ------------------------------------------------------------------ analytic derivatives -----
def _sig_derivs(v, v0):
    """sigma and its first three derivatives in v (sigma = R_MAX g, g logistic)."""
    g = 1.0 / (1.0 + np.exp(R_SLOPE * (v0 - v)))
    r = R_SLOPE
    return (R_MAX * g, R_MAX * r * g * (1 - g), R_MAX * r ** 2 * g * (1 - g) * (1 - 2 * g),
            R_MAX * r ** 3 * g * (1 - g) * (1 - 6 * g + 6 * g ** 2))


# presynaptic population of each NMM1 synapse: 0 = P2, 1 = PV, None = external
_NMM1_PRE = (0, 1, None, 0, 1)
_NMM1_LV = np.zeros((2, 10)); _NMM1_LV[0, [0, 2, 4]] = 1.0; _NMM1_LV[1, [6, 8]] = 1.0  # v = L u


def _nmm1_deriv(x, k):
    """k-th derivative of the sigmoids of P2 and PV at x."""
    v = _NMM1_LV @ x
    return np.array([_sig_derivs(v[0], V0_P2)[k], _sig_derivs(v[1], V0_PV)[k]])


def nmm1_jac(x, p):
    J = np.zeros((10, 10))
    s1 = _nmm1_deriv(x, 1)
    for s in range(5):
        J[2 * s, 2 * s + 1] = 1.0
        J[2 * s + 1, 2 * s] = -NMM1_a[s] ** 2
        J[2 * s + 1, 2 * s + 1] = -2 * NMM1_a[s]
        if _NMM1_PRE[s] is not None:
            J[2 * s + 1] += NMM1_a[s] * NMM1_A[s] * NMM1_C[s] * s1[_NMM1_PRE[s]] * _NMM1_LV[_NMM1_PRE[s]]
    return J


def nmm1_B(x, p, a, b):
    s2 = _nmm1_deriv(x, 2)
    la, lb = _NMM1_LV @ a, _NMM1_LV @ b
    out = np.zeros(10, dtype=np.result_type(a, b, float))
    for s in range(5):
        k = _NMM1_PRE[s]
        if k is not None:
            out[2 * s + 1] = NMM1_a[s] * NMM1_A[s] * NMM1_C[s] * s2[k] * la[k] * lb[k]
    return out


def nmm1_C3(x, p, a, b, c):
    s3 = _nmm1_deriv(x, 3)
    la, lb, lc = _NMM1_LV @ a, _NMM1_LV @ b, _NMM1_LV @ c
    out = np.zeros(10, dtype=np.result_type(a, b, c, float))
    for s in range(5):
        k = _NMM1_PRE[s]
        if k is not None:
            out[2 * s + 1] = NMM1_a[s] * NMM1_A[s] * NMM1_C[s] * s3[k] * la[k] * lb[k] * lc[k]
    return out


def nmm2_jac(x, eta):
    r_e, v_e, r_i, v_i = x[:4]
    pi = np.pi
    J = np.zeros((8, 8))
    J[0, 0], J[0, 1] = 2 * v_e / TAU_E, 2 * r_e / TAU_E
    J[1, 0], J[1, 1] = -2 * pi ** 2 * TAU_E * r_e, 2 * v_e / TAU_E
    J[1, 4], J[1, 6] = C_LOC * A_EE, -C_LOC * A_EI
    J[2, 2], J[2, 3] = 2 * v_i / TAU_I, 2 * r_i / TAU_I
    J[3, 2], J[3, 3] = -2 * pi ** 2 * TAU_I * r_i, 2 * v_i / TAU_I
    J[3, 4], J[3, 6] = C_LOC * A_IE, -C_LOC * A_II
    J[4, 5] = 1 / TAU_A; J[5, 0], J[5, 4], J[5, 5] = 1 / TAU_A, -1 / TAU_A, -2 / TAU_A
    J[6, 7] = 1 / TAU_G; J[7, 2], J[7, 6], J[7, 7] = 1 / TAU_G, -1 / TAU_G, -2 / TAU_G
    return J


def nmm2_B(x, eta, a, b):
    out = np.zeros(8, dtype=np.result_type(a, b, float))
    for k, t in ((0, TAU_E), (2, TAU_I)):
        out[k] = 2 / t * (a[k] * b[k + 1] + a[k + 1] * b[k])
        out[k + 1] = 2 / t * a[k + 1] * b[k + 1] - 2 * np.pi ** 2 * t * a[k] * b[k]
    return out


def nmm2_C3(x, eta, a, b, c):
    return np.zeros(8, dtype=np.result_type(a, b, c, float))


NMM1.update(jac=nmm1_jac, B=nmm1_B, C3=nmm1_C3, par_name="p", to_seconds=1.0)
NMM2.update(jac=nmm2_jac, B=nmm2_B, C3=nmm2_C3, par_name="eta", to_seconds=1e-3,
            positive=(0, 2))                      # MPR rates r_e, r_i must stay positive
