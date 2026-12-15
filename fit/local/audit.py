"""Audit the local and coupled SL comparisons from the five synaptic filters in S1."""
from pathlib import Path
import json
import sys

HERE = Path(__file__).resolve().parent
REPLAY = HERE.parent / "replay"
sys.path.insert(0, str(REPLAY))
import hashlib
from receptors import prepare_tonic
import numpy as np
from scipy.linalg import eigvals
from scipy.optimize import brentq, root
from scipy.special import expit

if not __debug__:
    raise RuntimeError("Run with assertions enabled")
N = 82
K = 1.2400212043695926
TAU = 2*np.pi
A = K*np.array([100., 220., 100., 100., 220.])
B = A*K*np.array([3.25, -30., 3.25, 3.25, -30.])*[70, 550, 1, 200, 100]
AE, AI = A[:2]
B1, B2, B3, B4, B5 = B
DC = (B/A**2)[[0, 1, 3, 4]].reshape(2, 2)
V0 = np.array([1., 6.])


def span(x):
    return [float(f(x)) for f in (np.min, np.median, np.max)]


def sigmoid(v):
    return 5*expit(.56*(v-V0))


def slope(r):
    return .56*r*(1-r/5)


def voltage(x):
    return np.column_stack((x[:, 0:6:2].sum(1), x[:, 6::2].sum(1)))


def equilibrium(p, U, m):
    """Solve for two voltages per parcel. U contains the long-range gain."""
    def residual(y):
        v = y.reshape(-1, 2)
        r = sigmoid(v)
        w = v-r@DC.T
        w[:, 0] -= (B3/AE**2)*(p+U@(r[:, 0]-m))
        return w.ravel()
    result = root(residual, np.tile([-3., .5], N), tol=1e-11)
    assert np.max(abs(result.fun)) < 1e-10
    return result.x.reshape(-1, 2)


def roots_and_residues(d):
    """Full local input-to-rate transfer numerator and denominator from S1."""
    poles, weights = [], []
    for e, i in d:
        a = np.array([1., 2*AE, AE**2-e*B1])
        b = np.array([1., 2*AI, AI**2-i*B5])
        poly = np.convolve(a, b)
        poly[-1] -= e*i*B2*B4
        z = np.roots(poly)
        z = z[np.lexsort((-z.imag, -z.real))]
        assert z[0].imag > 0 and abs(z[0]-z[1].conjugate()) < 1e-9
        assert np.all(z[2:].real < -100)
        poles.append(z)
        weights.append(e*B3*np.polyval(b, z)/np.polyval(np.polyder(poly), z))
    return np.array(poles), np.array(weights)


def analytic_spectrum(d, U):
    """Eliminate identical synaptic filters. Six omitted modes per parcel decay."""
    e, i = d.T
    force = np.block([[np.diag(e*B1)+B3*e[:, None]*U, np.diag(e*B2)],
                      [np.diag(i*B4), np.diag(i*B5)]])
    a = np.repeat([AE, AI], N)
    return eigvals(np.block([[np.zeros_like(force), np.eye(2*N)],
                             [force-np.diag(a*a), -2*np.diag(a)]]))


def network(poles, residues, U, fraction):
    """Vary only the contribution of the two discarded transfer poles."""
    obs = (residues*[1., 1., fraction, fraction]).ravel()
    return eigvals(np.diag(poles.ravel())+np.kron(U, np.ones((4, 4)))*obs[None, :])


def check_transfer(d, poles, residues, c):
    lam = poles[:, 0]
    np.testing.assert_allclose(lam, c["lam"], atol=1e-8, rtol=0)
    np.testing.assert_allclose(residues[:, 0], c["g1"]*c["pb"], atol=1e-10, rtol=0)
    result = {}
    e, i = d.T
    for name, f in [("at resonance", lam.imag/TAU), ("resonance + 1 Hz", lam.imag/TAU+1),
                    ("resonance - 5 Hz", lam.imag/TAU-5), ("21 Hz", 21.), ("0.05 Hz", .05)]:
        s = 1j*TAU*np.broadcast_to(f, (N,))
        den_i = (s+AI)**2-i*B5
        full = e*B3*den_i/(((s+AE)**2-e*B1)*den_i-e*i*B2*B4)
        parts = residues/(s[:, None]-poles)
        np.testing.assert_allclose(parts.sum(1), full, rtol=2e-10, atol=1e-12)
        result[name] = span(abs(parts[:, :2].sum(1)/full-1))
    return result


def mode(z):
    return [float(z.real), float(abs(z.imag)/TAU)]


def describe(ev):
    growing = ev[ev.real > 0]
    assert np.all(abs(growing.imag) > 1e-6)
    return dict(growing_pairs=len(growing)//2, leading=mode(ev[ev.real.argmax()]))


def follow(poles, residues, U, full):
    tracked = []
    step_ratio = 0.
    for t in np.linspace(0, 1, 21):
        ev = network(poles, residues, U, t)
        if t == 0:
            z = ev[(ev.real > 0) & (ev.imag > 0)]
            assert len(z) == 2 and describe(ev)["growing_pairs"] == 2
            z = z[np.argsort(z.imag)]
        else:
            distances = abs(z[:, None]-ev)
            closest = np.argsort(distances, axis=1)[:, :2]
            assert len(set(closest[:, 0])) == 2
            first, second = np.take_along_axis(distances, closest, axis=1).T
            step_ratio = max(step_ratio, np.max(first/second))
            assert step_ratio < .1
            z = ev[closest[:, 0]]
        tracked.append(dict(fraction=float(t), modes=list(map(mode, z)),
                            growing_pairs=describe(ev)["growing_pairs"]))
    assert max(np.min(abs(ev[:, None]-full), axis=1)) < 1e-6
    return dict(max_step_over_next_distance=float(step_ratio), path=tracked)


def coupled_sl(c, U, m, kappa):
    """Jacobian in real coordinates about the actual displaced SL equilibrium."""
    lam, g, cubic, h = [c[k] for k in ("lam", "g1", "c1", "pb")]
    def drift(x):
        z = x[:N] + 1j*x[N:]
        r = c["rstar"]-m+2*(g*z).real
        dz = (lam+cubic*abs(z)**2)*z+h*(kappa*(U@r))
        return np.r_[dz.real, dz.imag]
    sol = root(drift, np.zeros(2*N), tol=1e-11)
    assert np.max(abs(sol.fun)) < 1e-9
    z = sol.x[:N] + 1j*sol.x[N:]
    a, b = lam+2*cubic*abs(z)**2, cubic*z*z
    local = np.stack((a+b, 1j*(a-b)))
    jac = np.column_stack([np.diag(v) for v in local])
    jac += (kappa*h[:, None]*U)@np.column_stack((np.diag(2*g.real), np.diag(-2*g.imag)))
    return describe(eigvals(np.vstack((jac.real, jac.imag))))


def load(regime):
    """Read the selected model. Compute the regional inputs from the external atlas."""
    cases = json.loads((REPLAY / "cases.json").read_text())["cases"]
    name = regime+"_0"
    rec = cases[name]
    with np.load(REPLAY / "initial.npz") as stored:
        data = {k: stored[k] for k in ("W", "labels", name+"_x0")}
    prepare_tonic({name: rec}, data)
    p = data[name+"_p"]
    U = rec["setting"]["G"]*data["W"]
    m = rec["m"]
    rec["p_sha"] = rec["tonic_sha256"]
    rec["W_sha"] = hashlib.sha256(data["W"].astype("<f8").tobytes()).hexdigest()
    with np.load(HERE / "coefficients.npz") as file:
        c = {k[len(regime)+1:]: file[k] for k in file.files if k.startswith(regime+"_")}
    rates = sigmoid(equilibrium(p, U*0, m))
    c["x_star"] = np.zeros((N, 10))
    c["x_star"][:, ::2] = np.column_stack((rates, p, rates))*(B/A**2)
    return rec, U, m, c, p, data[name+"_x0"]


def case(regime):
    rec, U, m, c, p, initial = load(regime)
    isolated = equilibrium(p, U*0, m)
    np.testing.assert_allclose(isolated, voltage(c["x_star"]), atol=1e-9, rtol=0)
    r = sigmoid(isolated)
    np.testing.assert_allclose(r[:, 0], c["rstar"], atol=1e-10, rtol=0)
    np.testing.assert_allclose(equilibrium(p, U, r[:, 0]), isolated, atol=1e-9, rtol=0)
    d = slope(r)
    poles, residues = roots_and_residues(d)
    full = analytic_spectrum(d, U)
    shifted = equilibrium(p, U, m)
    spectrum = analytic_spectrum(slope(sigmoid(shifted)), U)
    row = dict(setting=rec["setting"]["id"], input_sha256=rec["p_sha"], W_sha256=rec["W_sha"],
               local_pole_Hz=span(poles[:, 0].imag/TAU),
               relative_complex_error=check_transfer(d, poles, residues, c),
               full_at_own_references=describe(full), full_at_common_reference=describe(spectrum))
    if regime == "damped":
        np.testing.assert_allclose(shifted, voltage(initial), atol=1e-8, rtol=0)
        row["sl_at_common_reference"] = {str(k): coupled_sl(c, U, m, k) for k in (.5, 1.)}
        row["crossing"] = brentq(lambda k: coupled_sl(c, U, m, k)["leading"][0], .5, 1.)
        row["restoration"] = follow(poles, residues, U, full)
    return row, c, p, r


def orbit(p, eq, c, j, samples):
    """Solve for the two periodic output rates and period by Fourier collocation."""
    lam = c["lam"][j]
    radius2 = -lam.real/c["c1"][j].real
    frequency = (lam.imag+c["c1"][j].imag*radius2)/TAU
    q = c["q"][j]*np.exp(-1j*np.angle(c["g1"][j]))
    v1 = np.array([q[:6:2].sum(), q[6::2].sum()])
    arg = np.exp(1j*TAU*np.arange(samples)/samples)
    rates = eq+2*np.sqrt(radius2)*(arg[:, None]*v1*slope(eq)).real

    def state(x):
        r = x[:-1].reshape(samples, 2)
        inputs = np.column_stack((r, np.full(samples, p), r))
        s = 1j*TAU*x[-1]*np.arange(1+samples//2)[:, None]
        pots = np.fft.rfft(inputs, axis=0)*B/(s+A)**2
        y = np.empty((samples, 10))
        y[:, ::2] = np.fft.irfft(pots, n=samples, axis=0)
        y[:, 1::2] = np.fft.irfft(pots*s/K, n=samples, axis=0)
        return r, y

    def error(x):
        r, y = state(x)
        return np.r_[(r-sigmoid(voltage(y))).ravel(), arg.imag@r[:, 0]/samples]

    fitted = root(error, np.r_[rates.ravel(), frequency], tol=1e-12)
    residual = float(max(abs(fitted.fun)))
    assert residual < 1e-10
    r, y = state(fitted.x)
    z = (y-c["x_star"][j])@c["p"][j].conj()
    assert abs(np.unwrap(np.angle(z))[-1]-np.angle(z[0])-TAU) < .6
    scale = 2*np.sqrt(radius2)*abs(c["g1"][j])
    demod = 2*abs(np.mean((r[:, 0]-r[:, 0].mean())*z.conj()/abs(z)))
    fourier = 2*abs(arg@r[:, 0])/samples
    d = slope(eq)
    local_dc = np.linalg.solve(np.eye(2)-d[:, None]*DC,
                               .56*d*(1-2*eq/5)*abs(v1)**2)[0]
    shift = r[:, 0].mean()-eq[0]
    return np.array([np.mean(abs(z))/np.sqrt(radius2), fitted.x[-1]-frequency,
                     demod/scale, fourier/scale, shift/(c["s11"][j]*radius2),
                     shift/(local_dc*radius2), residual], float)


def isolated_orbits(c, p, r):
    names = ("radius_PING_over_SL", "frequency_difference_Hz",
             "rate_amplitude_PING_over_SL", "fundamental_PING_over_SL",
             "mean_rate_shift_over_s11_R2", "mean_rate_shift_over_s11loc_R2",
             "max_rate_residual")
    solutions = [np.array([orbit(p[j], r[j], c, j, n) for j in range(N)])
                 for n in (25, 49)]
    error = float(np.max(abs(solutions[0]-solutions[1])))
    assert error < 1e-7
    return dict(max_grid_difference=error, **{name: span(x) for name, x in zip(names, solutions[-1].T)})


def compare(new, saved, key=""):
    """Match all reported quantities and detect omitted rows."""
    if isinstance(saved, dict):
        assert new.keys() == saved.keys(), key
        for k, x in saved.items():
            compare(new[k], x, key+"/"+k)
    elif isinstance(saved, list):
        assert len(new) == len(saved), key
        for i, x in enumerate(saved):
            compare(new[i], x, key+"/"+str(i))
    elif isinstance(saved, (str, int)) or saved is None:
        assert new == saved, (key, new, saved)
    else:
        np.testing.assert_allclose(new, saved, atol=1e-8, rtol=1e-6, err_msg=key)


def check_report(data):
    compare(data, json.loads((HERE / "verified.json").read_text()))
    local = data["cycle"]["isolated"]
    assert max(map(abs, local["frequency_difference_Hz"])) < .001
    assert max(abs(v-1) for v in local["fundamental_PING_over_SL"]) < .01
    assert [round(local["mean_rate_shift_over_s11_R2"][j], 2) for j in (0,-1)] == [1.05, 1.12]
    damped = data["damped"]
    assert damped["full_at_own_references"]["growing_pairs"] == 0
    assert damped["full_at_common_reference"]["growing_pairs"] == 0
    assert data["cycle"]["full_at_common_reference"]["growing_pairs"] == 65
    print("Both selected settings, 82 periodic solutions, two tracked mode pairs and the SL stability checks agree.")


if __name__ == "__main__":
    data = {}
    for regime in ("cycle", "damped"):
        row, c, tonic, eq = case(regime)
        if regime == "cycle":
            row["isolated"] = isolated_orbits(c, tonic, eq)
            print(row["isolated"], flush=True)
        data[regime] = row
    check_report(data)
