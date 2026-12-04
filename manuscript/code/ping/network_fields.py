"""Coupled PING network fields (Kaiti's release of 2026-10-12 17:28; network-field checkpoint only).

States are each node's native coordinates (nodes.py), stacked node by node; the API is in physical
seconds. W[i, j] is the weight of the edge j -> i (zero diagonal), G >= 0 the global coupling, and m the
frozen sender means used for compensation, never recomputed inside a right-hand side.

  NMM1: G * (W @ (r_P2 - m))_i enters as an extra input rate through the existing external P2 synapse,
        native port index 5 with gain a A C = 325 (the same port as p and the noise), not into a voltage.
  NMM2: G * (W @ (s_E - m))_i is added to v_E' in native ms with gain 1 (not the 1/tau_E noise port);
        the transmitted signal is the synaptic variable s_E; the synaptic-drive observation uses r_E
        in both its local and long-range terms.
        The full native right-hand side is divided by ts = 0.001 to give per-second derivatives.

Physical noise: each node's existing native port times sigma_native / sqrt(ts), independent by node.
No SL coupling, parameter selection, calibration or long runs here.
"""
import numpy as np
import nodes, ou_pilot as op

SPEC = {
    "NMM1": dict(node=nodes.NMM1, ts=1.0, n=10, port=5, port_gain=float(nodes.NMM1_a[2] * nodes.NMM1_A[2] * nodes.NMM1_C[2]),
                 sender="r_P2", M=float(nodes.NMM1_C[0] + nodes.NMM1_C[3])),
    "NMM2": dict(node=nodes.NMM2, ts=1e-3, n=8, port=1, port_gain=1.0,
                 sender="s_E", M=float(nodes.C_LOC * (nodes.A_EE + nodes.A_IE))),
}


def make_network(name, W, G, m, par):
    """Validate and freeze a network definition. par: one bifurcation parameter per node (native units)."""
    if name not in SPEC:
        raise ValueError(f"unknown model {name!r}")
    W = np.array(W, float)
    if W.ndim != 2 or W.shape[0] != W.shape[1] or W.shape[0] < 1:
        raise ValueError("W must be a square matrix")
    if not np.all(np.isfinite(W)) or np.any(W < 0):
        raise ValueError("W must be finite and nonnegative")
    if np.any(np.diag(W) != 0):
        raise ValueError("W must have a zero diagonal")
    if not (np.isfinite(G) and G >= 0):
        raise ValueError("G must be finite and nonnegative")
    N = W.shape[0]
    m = np.array(m, float).copy(); par = np.broadcast_to(np.array(par, float), (N,)).copy()
    if m.shape != (N,) or not np.all(np.isfinite(m)) or not np.all(np.isfinite(par)):
        raise ValueError("m and par must be finite with one entry per node")
    m.setflags(write=False); W.setflags(write=False); par.setflags(write=False)
    return dict(name=name, W=W, G=float(G), m=m, par=par, N=N, **SPEC[name])


def _split(net, x):
    x = np.asarray(x, float)
    if x.shape != (net["N"] * net["n"],):
        raise ValueError(f"state must have length {net['N'] * net['n']}")
    return x.reshape(net["N"], net["n"])


def sender(net, X):
    """Transmitted sender signal per node (native units): r_P2 (NMM1) or s_E (NMM2). X: (..., N, n)."""
    if net["name"] == "NMM1":
        v = X[..., 0] + X[..., 2] + X[..., 4]
        return nodes.sigmoid(v, nodes.V0_P2)
    return X[..., 4]


def _dsender(net, Xi):
    """Gradient of the sender signal with respect to one node's native state."""
    g = np.zeros(net["n"])
    if net["name"] == "NMM1":
        g += nodes._sig_derivs(Xi[0] + Xi[2] + Xi[4], nodes.V0_P2)[1] * nodes._NMM1_LV[0]
    else:
        g[4] = 1.0
    return g


def coupling_input(net, X):
    """G * W @ (a - m) per receiving node (native input units)."""
    return net["G"] * ((sender(net, X) - net["m"]) @ net["W"].T)


def rhs(net, x):
    """Per-second derivative of the stacked native state."""
    X = _split(net, x)
    rhs1 = net["node"]["rhs"]
    out = np.array([rhs1(X[i], net["par"][i]) for i in range(net["N"])])
    out[:, net["port"]] += net["port_gain"] * coupling_input(net, X)
    return (out / net["ts"]).ravel()


def jac(net, x):
    """Analytic per-second Jacobian: block diagonal node Jacobians plus G/ts W_ij b D a_j at the port row."""
    X = _split(net, x)
    N, n, ts = net["N"], net["n"], net["ts"]
    J = np.zeros((N * n, N * n))
    for i in range(N):
        J[i * n:(i + 1) * n, i * n:(i + 1) * n] = net["node"]["jac"](X[i], net["par"][i])
    for j in range(N):
        da = _dsender(net, X[j])
        for i in range(N):
            if net["W"][i, j]:
                J[i * n + net["port"], j * n:(j + 1) * n] += net["G"] * net["W"][i, j] * net["port_gain"] * da
    return J / ts


def noise_matrix(net, sigma_native):
    """Physical diffusion matrix (N n x N): node j's native noise port times sigma_native / sqrt(ts)."""
    if not (np.isfinite(sigma_native) and sigma_native >= 0):
        raise ValueError("sigma_native must be finite and nonnegative")
    N, n = net["N"], net["n"]
    L = op.noise_vector(net["name"], n) * sigma_native / np.sqrt(net["ts"])
    D = np.zeros((N * n, N))
    for j in range(N):
        D[j * n:(j + 1) * n, j] = L
    return D


def rate_observation(net, X):
    """Local rate used in the drive (native): r_P2 (NMM1) or r_E (NMM2). X: (..., N, n)."""
    if net["name"] == "NMM1":
        return sender(net, X)
    return X[..., 0]


def tonic(net):
    """Constant external drive per node (native input units): p (NMM1), eta/tau_E + eta/tau_I (NMM2)."""
    if net["name"] == "NMM1":
        return net["par"].copy()
    return net["par"] * (1 / nodes.TAU_E + 1 / nodes.TAU_I)


def deterministic_drive(net, X):
    """Deterministic synaptic drive per node and second: [M r + b_const - G W m + G W r] / ts, with r the
    rate observation (r_P2 in NMM1, r_E in NMM2) in both the local and the long-range term. The dynamics
    transmit s_E in NMM2 (coupling_input); the drive observes r_E. X: (..., N, n) native states."""
    X = np.asarray(X, float)
    r = rate_observation(net, X)
    return (net["M"] * r + tonic(net) + net["G"] * ((r - net["m"]) @ net["W"].T)) / net["ts"]
