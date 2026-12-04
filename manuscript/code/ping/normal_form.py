"""Hopf normal form of a single node (TN0486 plan, Appendix A; Kuznetsov 1998, Secs 3.5, 5.4).

For dx/dt = F(x; par) with equilibrium x*, Jacobian J, second and third derivatives B and C3:
    h11 = -J^{-1} B(q, conj q),   h20 = (2 i w I - J)^{-1} B(q, q),
    c1  = 1/2 p^H [C3(q, q, conj q) + 2 B(q, h11) + B(conj q, h20)].

Conventions. J q = i w q with w > 0; ||q||_2 = 1 and the phase of q is fixed so that its
largest-magnitude component is real and positive; J^T p = -i w p (p is the left eigenvector of the
same eigenvalue) with p^H q = 1. The modal projection zeta = p^H (x - x*) equals the normal-form
coordinate z only to first order: zeta = z + p^H h11 |z|^2 + (p^H h20) z^2 / 2 + (p^H conj h20) conj(z)^2 / 2 + ...
(the linear stochastic pilot uses zeta, which is exact for the linearized dynamics). Coefficients are computed
in each model's native time unit (NMM1 s, NMM2 ms); `to_seconds` converts rates to 1/s
(c1 and lambda divided by node['to_seconds']). c1 and h11 do not depend on the phase of q; h20
does.

J, B and C3 are analytic (nodes.py). The finite-difference versions below are kept only to verify
them (tests/test_normal_form.py).
"""
import numpy as np
from scipy.optimize import brentq, root


# ------------------------------------------------------------------ equilibrium and spectrum --
def equilibrium(node, par, x0, tol=1e-13):
    rhs, jac = node["rhs"], node["jac"]
    sol = root(lambda x: rhs(x, par), x0, jac=lambda x: jac(x, par), method="hybr", tol=tol)
    x = sol.x
    if not np.all(np.isfinite(x)):
        raise RuntimeError(f"{node['name']}: non-finite equilibrium at {par}")
    res = np.max(np.abs(rhs(x, par)))
    if res > 1e-9 * (1.0 + np.max(np.abs(rhs(x0, par)))):
        raise RuntimeError(f"{node['name']}: equilibrium residual {res:.2e} at {par}")
    for k in node.get("positive", ()):
        if x[k] <= 0:
            raise RuntimeError(f"{node['name']}: non-positive rate x[{k}] = {x[k]} at {par}")
    return x


def critical_pair(J, tol=1e-9):
    """The complex pair with the largest real part: its eigenvalue (positive imaginary part), right
    eigenvector, and the largest real part among all remaining eigenvalues. Raises if the leading
    eigenvalues are not exactly one complex-conjugate pair (e.g. a real eigenvalue or a second pair
    at the same real part), so that the pair is simple and separated."""
    w, V = np.linalg.eig(J)
    order = np.argsort(-w.real)
    lead = w[order[0]]
    scale = max(1.0, np.max(np.abs(w)))
    if abs(lead.imag) <= tol * scale:
        raise RuntimeError(f"leading eigenvalue is real ({lead})")
    k = order[0] if lead.imag > 0 else order[1]
    kc = order[1] if lead.imag > 0 else order[0]
    if abs(w[kc] - np.conj(w[k])) > tol * scale:
        raise RuntimeError("leading eigenvalues are not a conjugate pair")
    rest = w[order[2:]]
    if np.any(np.abs(rest - w[k]) <= tol * scale) or np.any(np.abs(rest - np.conj(w[k])) <= tol * scale):
        raise RuntimeError("critical eigenvalue is not simple")
    return w[k], V[:, k], float(np.max(rest.real)) if rest.size else -np.inf


def critical_modes(node, par, x):
    """Continued critical right/left eigenvectors at any equilibrium (on or off the Hopf), with
    the conventions of normal_form; for the modal coordinate z = p^H (x - x*)."""
    J = node["jac"](x, par)
    lam, q, rest = critical_pair(J)
    q = q / np.linalg.norm(q)
    k = int(np.argmax(np.abs(q)))
    q = q * np.exp(-1j * np.angle(q[k]))
    wl, U = np.linalg.eig(J.T)
    p = U[:, int(np.argmin(np.abs(wl - np.conj(lam))))]
    p = p / np.conj(np.vdot(p, q))
    return dict(J=J, lam=lam, q=q, p=p, rest=rest, lam_per_s=lam / node["to_seconds"])


def hopf(node, lo, hi, x0=None, xtol=1e-12):
    """Parameter where Re of the leading complex pair crosses zero in [lo, hi], with continuation
    of the equilibrium; checks that the crossing pair is simple and the rest of the spectrum stable."""
    state = {"x": node["x0"] if x0 is None else x0}
    def f(par):
        x = equilibrium(node, par, state["x"])
        state["x"] = x
        return critical_pair(node["jac"](x, par))[0].real
    par = brentq(f, lo, hi, xtol=xtol)
    x = equilibrium(node, par, state["x"])
    lam, _, rest = critical_pair(node["jac"](x, par))
    if not rest < 0:
        raise RuntimeError(f"{node['name']}: other eigenvalues not stable at the Hopf ({rest})")
    d = 1e-6 * max(1.0, abs(par))                        # transversality: d Re(lambda) / d par
    rp = critical_pair(node["jac"](equilibrium(node, par + d, x), par + d))[0].real
    rm = critical_pair(node["jac"](equilibrium(node, par - d, x), par - d))[0].real
    cross = (rp - rm) / (2 * d)
    if not abs(cross) > 0:
        raise RuntimeError(f"{node['name']}: non-transversal crossing")
    return par, x, lam, rest, cross


# ------------------------------------------------------------------ normal form ---------------
def normal_form(node, par, x, tol=1e-8):
    """Normal-form coefficients AT the Hopf point only (Re lambda ~ 0); off the Hopf use
    critical_modes, since these homological formulas do not hold there."""
    res_F = np.max(np.abs(node["rhs"](x, par)))
    m = critical_modes(node, par, x)
    J, lam, q, p, rest = m["J"], m["lam"], m["q"], m["p"], m["rest"]
    if abs(lam.real) > tol * abs(lam) or res_F > 1e-8 * (1 + np.max(np.abs(J))):
        raise ValueError(f"{node['name']}: not at a Hopf point (Re lambda = {lam.real:.2e}, |F| = {res_F:.2e})")
    om = lam.imag
    B, C3 = (lambda a, b: node["B"](x, par, a, b)), (lambda a, b, c: node["C3"](x, par, a, b, c))
    I = np.eye(x.size)
    Bqqc, Bqq = B(q, q.conj()), B(q, q)
    h11 = -np.linalg.solve(J, Bqqc)
    h20 = np.linalg.solve(2j * om * I - J, Bqq)
    g21 = np.vdot(p, C3(q, q, q.conj()) + 2 * B(q, h11) + B(q.conj(), h20))
    c1 = 0.5 * g21
    residuals = dict(
        eigen=np.linalg.norm(J @ q - lam * q),
        left=np.linalg.norm(J.T @ p - np.conj(lam) * p),
        h11=np.linalg.norm(J @ h11 + Bqqc) / max(np.linalg.norm(Bqqc), 1e-300),
        h20=np.linalg.norm((2j * om * I - J) @ h20 - Bqq) / max(np.linalg.norm(Bqq), 1e-300),
        h11_imag=np.max(np.abs(h11.imag)),
    )
    ts = node["to_seconds"]
    return dict(J=J, lam=lam, omega=om, q=q, p=p, h11=h11.real, h20=h20, c1=c1, rest=rest,
                lam_per_s=lam / ts, c1_per_s=c1 / ts, f_hz=om / ts / (2 * np.pi),
                residuals=residuals)


def rate_coefficients(node, x, nf):
    """Slow (|z|^2) coefficient s11 of each firing rate in the reconstruction
    r = r* + 2 Re(g1 z) + s11 |z|^2 + Re(g20 z^2) + O(|z|^3)  (native units), consistent with
    x = x* + q z + conj(q z) + h11 |z|^2 + Re(h20 z^2) + O(|z|^3)."""
    import nodes
    q, h11, h20 = nf["q"], nf["h11"], nf["h20"]
    if node["name"] == "NMM1":
        out = {}
        for name, k, v0 in (("P2", 0, nodes.V0_P2), ("PV", 1, nodes.V0_PV)):
            L = nodes._NMM1_LV[k]
            s0, s1, s2, _ = nodes._sig_derivs(L @ x, v0)
            qv, hv, h20v = L @ q, L @ h11, L @ h20
            out[name] = dict(r=s0, g1=s1 * qv, s11=s1 * hv + s2 * abs(qv) ** 2,
                             g20=s1 * h20v + s2 * qv ** 2)
        return out
    return {name: dict(r=x[k], g1=q[k], s11=h11[k], g20=h20[k])
            for name, k in (("E", 0), ("I", 2))}


# ------------------------------------------------------------------ finite-difference checks --
def fd_jacobian(rhs, x, par, rel=1e-6):
    n = x.size
    J = np.empty((n, n))
    for k in range(n):
        h = rel * max(1.0, abs(x[k]))
        e = np.zeros(n); e[k] = h
        J[:, k] = (rhs(x + e, par) - rhs(x - e, par)) / (2 * h)
    return J


def fd_directional(rhs, x, par, u, order, h):
    """order-th directional derivative of rhs along real u (central differences)."""
    if order == 2:
        return (rhs(x + h * u, par) - 2 * rhs(x, par) + rhs(x - h * u, par)) / h ** 2
    return (rhs(x + 2 * h * u, par) - 2 * rhs(x + h * u, par)
            + 2 * rhs(x - h * u, par) - rhs(x - 2 * h * u, par)) / (2 * h ** 3)
