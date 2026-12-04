"""TN0486 mode study: coupled PING equilibria on the damped branch continued in the dimensionless coupling ell through the
first loss of stability, full 820-state spectra, and 0.01-0.1 Hz BOLD band power by linear response.

Specification: review/2026-12-02_francisco/MODE_STUDY.md (Kaiti, commit 3a71557). Algebra and linear response only; no
trajectory is integrated anywhere in this file.

Branch      mu = -4 (isolated leading real part -4/s), alpha = 1 (full mean-input compensation), G = ell / h0.
Paths       het: beta/beta_H = 0.5 (the paper's regional 5-HT2A heterogeneity); hom: beta = 0.
Reused      manuscript/code/ping/r1_stage2.py by import: setup, inputs and network (make_cnet), scaled residual, Newton
            continuation in G (continue_branch), spectra with the eigenpair residual (spectrum), graph-mode block spectra
            (graph_mode_spectrum, spectrum_distance), port data, drive gradient C, input matrix L, BOLD gain
            |H_hemo|^2 |H_aa|^2 (bold_gain2). Nothing in manuscript/ is modified.
New here    pseudo-arclength continuation in (x, ell) through a fold; pole classification; Brent location of thresholds
            along the branch; per-graph-mode BOLD power (hom); pole-group projector attribution (het).

Pole conventions (accelerated Jacobian, physical seconds). For lam = sigma + i omega: frequency |omega|/(2 pi) Hz, damping
-sigma (1/s), decay time -1/sigma (s) for stable poles, cycles per decay time = frequency x decay time. A pole is
classified real when |omega|/(2 pi) < REAL_HZ = 1e-3 Hz; for a real pole |sigma|/(2 pi) is its relaxation frequency.
Lightly damped: damping < 50/s. An ISO-band oscillatory pole has a nonzero frequency in [0.01, 0.1] Hz.

BOLD convention. Independent Gaussian white inputs xi_i added to the external P2 input rate p_i of every region (port
index 5) and, through the direct path, to the drive X_i = 270 r_i + p_i + xi_i + G sum_j W_ij (r_j - m). Each xi_i has
two-sided power spectral density 1 (input unit)^2/Hz: E[xi_i(t) xi_j(t')] = delta_ij delta(t - t'). BOLD is the
linearized Balloon-Windkessel output (dimensionless) of X_i / mu_X,i, mu_X,i the equilibrium drive mean, after the
continuous second-order 5-Hz Butterworth reference |H_aa|^2 = 1 / (1 + (f/5)^4). Band power
P_ij = int_{0.01 <= |f| <= 0.1} S_ij(f) df = 2 Re int_{0.01}^{0.1} S_ij(f) df, dimensionless per unit input PSD; for input
PSD s^2 every power scales by s^2. This is the Stage-2 atlas convention (iso_I_bold_64 holds the positive-half integral).

Run from the repository root (about ten minutes, one process, two BLAS threads):
    NUMBA_NUM_THREADS=1 manuscript/code/.venv/bin/python notes/2026-12-02_klaus_mode_study/mode_study.py [out_dir]
Outputs (default: this folder): continuation.json, crossings.json, bold_power.json, spectra.npz.
"""
import os, sys
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import hashlib, json, resource, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
CODE = os.path.join(ROOT, "manuscript", "code", "ping")
sys.path.insert(0, CODE)
import numpy as np
from scipy.linalg import schur, solve_triangular
from scipy.optimize import brentq
import r1_stage2 as s2, r1_core as rc, network_fields as nfd, network82_calib as cal

R1 = os.path.join(ROOT, "notes", "2026-10-17_klaus_R1")
FC_SAVED = os.path.join(R1, "fc_saved", "fc_saved_scores.json")
MU, ALPHA = -4.0, 1
PATHS = dict(het=0.5, hom=0.0)
ARCHIVED = (0.0, 0.003, 0.01, 0.03, 0.1, 0.3, 0.6, 0.9)
DENSE = tuple(sorted(set(ARCHIVED) | {0.05, 0.15, 0.2, 0.25, 0.35, 0.4, 0.45, 0.5, 0.55, 0.65, 0.7, 0.75, 0.8, 0.85}))
ZOOM = (3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6, 1e-6, 3e-7, 1e-7)     # distances below the crossing
HOM_BEYOND = (1.000001, 1.001, 1.01)
HET_ELL_TARGETS = (0.92, 0.94, 0.96, 0.98, 0.99, 0.995, 0.997)
PAPER_ELL = 0.6
ISO = (0.01, 0.1)
PAIR_TARGETS_HZ = (1.0, 0.3, 0.1, 10 ** -1.5, 0.01, 1e-3)     # descending-pair frequencies located along each path
RELAX_TARGETS_HZ = (1.0, 0.3, 0.1, 0.03, 0.01)              # relaxation frequencies of the upper real pole
REAL_HZ = 1e-3
LIGHT = 50.0
GAMMA_MIN_HZ = 20.0
THETA = 100.0                     # arclength weight of ell against the state (mV): d ell = 0.01 counts as 1 mV
DS = 0.5
CONT_BUDGET = 4000
PANEL_EDGES = np.geomspace(ISO[0], ISO[1], 5)
QUAD = (32, 64)
CONV_REL = 1e-6
GROUP_ELLS = (0.6, 0.9, 0.99, 0.997)
GROUP_FOLD_OFFSET = 1e-5
N, NS, PORT = 82, rc.N_STATE, rc.PORT
T0 = time.time()
OUT = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else HERE


def log(msg):
    print(f"[{time.time() - T0:7.1f} s] {msg}", flush=True)


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def jsonable(o):
    if isinstance(o, dict):
        return {str(k): jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonable(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return jsonable(o.tolist())
    if isinstance(o, complex):
        return [float(o.real), float(o.imag)]
    return o


# ------------------------------------------------------------------ setup ---------------------------
S = s2.setup()
P = S["pts"][MU]
H0 = P["h0"]
W = S["net"]["W"]
WEIG, WVEC = np.linalg.eigh(W)
XSTAR = np.tile(P["x"], N)


def cnet(bov, ell):
    return s2.make_cnet(S, MU, ALPHA, bov, ell / H0)[0]


# ------------------------------------------------------------------ poles ---------------------------
def pole(z):
    f = abs(z.imag) / (2 * np.pi); d = -z.real; real = f < REAL_HZ
    return dict(re=float(z.real), im=float(z.imag), damping=float(d), freq_hz=float(f), real=bool(real),
                decay_time_s=float(1 / d) if d > 0 else None, relax_hz=float(abs(z.real) / (2 * np.pi)) if real else None,
                cycles_per_decay=float(f / d) if (d > 0 and not real) else None)


def classify(lam):
    """Pole summary of one spectrum (see the module docstring for the conventions)."""
    f = np.abs(lam.imag) / (2 * np.pi); d = -lam.real
    real = f < REAL_HZ; osc = (~real) & (lam.imag > 0); light = d < LIGHT
    out = dict(max_re=float(lam.real.max()), stable=bool(lam.real.max() < 0), n_real=int(real.sum()), n_pairs=int(osc.sum()),
               n_light=int(light.sum()), max_imag_hz_of_real=float(f[real].max()) if real.any() else None)
    out["lead"] = pole(lam[np.argmax(lam.real)])
    g = np.where(osc & (f >= GAMMA_MIN_HZ))[0]
    out["lead_gamma"] = pole(lam[g[np.argmax(lam.real[g])]]) if g.size else None
    lo = np.where(osc & light)[0]
    out["light_pair_min_freq"] = pole(lam[lo[np.argmin(f[lo])]]) if lo.size else None
    sp = np.where(osc & light & (f < GAMMA_MIN_HZ))[0]
    out["slow_pair"] = pole(lam[sp[np.argmax(lam.real[sp])]]) if sp.size else None
    r = np.where(real)[0]
    out["slowest_real"] = pole(lam[r[np.argmax(lam.real[r])]]) if r.size else None
    rl = np.where(real & light)[0]
    out["light_real"] = [pole(z) for z in sorted(lam[rl], key=lambda z: -z.real)]
    iso = np.where(osc & (f >= ISO[0]) & (f <= ISO[1]))[0]
    out["iso_poles"] = [pole(lam[i]) for i in iso]
    out["n_iso"] = int(iso.size)
    out["n_sub_iso_oscillatory"] = int(np.sum(osc & (f < ISO[0])))
    return out


def light_spread(J, lam):
    """Numerical uncertainty of the lightly damped poles: distance of each to the nearest eigenvalue of J^T."""
    l2 = np.linalg.eigvals(J.T); sel = -lam.real < LIGHT
    return float(max(np.min(np.abs(l2 - z)) for z in lam[sel])) if sel.any() else None


def feature(c, name):
    if name == "pair_hz":
        return c["slow_pair"]["freq_hz"] if c["slow_pair"] else 0.0
    if name == "relax_hz":
        return c["slowest_real"]["relax_hz"]
    return c[name]


# ------------------------------------------------------------------ equilibria ----------------------
def polish(bov, ell, x, it_max=6):
    """Extra Newton iterations (analytic Jacobian) until the update is at roundoff; returns x and the scaled residual."""
    cn = cnet(bov, ell); x = x.copy()
    for _ in range(it_max):
        dx = np.linalg.solve(nfd.jac(cn, x), -nfd.rhs(cn, x)); x = x + dx
        if np.max(np.abs(dx)) <= 1e-14 * (1 + np.max(np.abs(x))):
            break
    return x, s2.scaled_residual(cn, x)[0]


def evaluate(bov, x, ell, vectors=True, spread=True):
    cn = cnet(bov, ell)
    res = s2.scaled_residual(cn, x)[0]
    if vectors:
        sp = s2.spectrum(cn, x); J, lam, er = sp["J"], sp["lam"], sp["eig_residual"]
    else:
        J = rc.K * nfd.jac(cn, x); lam = np.linalg.eigvals(J); er = None
    u, r = s2.effective_input(cn, x)
    rec = dict(ell=float(ell), G=float(ell / H0), residual=float(res), eig_residual=er, u_min=float(u.min()), u_max=float(u.max()),
               in_domain=s2.in_domain(u), r_min=float(r.min()), r_max=float(r.max()), **classify(lam))
    if spread:
        rec["light_pole_spread"] = light_spread(J, lam)
    return rec, lam, J


# ------------------------------------------------------------------ pseudo-arclength (het) ----------
def field(bov, y):
    x, ell = y[:-1], y[-1]; cn = cnet(bov, ell)
    F = nfd.rhs(cn, x); Jx = nfd.jac(cn, x)
    r = nfd.sender(cn, x.reshape(N, NS)); Fl = np.zeros_like(F)
    Fl[PORT::NS] = cn["port_gain"] * (W @ (r - cn["m"])) / H0          # dF/d ell (alpha = 1: p does not depend on G)
    return F, Jx, Fl, cn


def bordered(Jx, Fl, t):
    A = np.zeros((NS * N + 1, NS * N + 1)); A[:-1, :-1] = Jx; A[:-1, -1] = Fl
    A[-1, :-1] = t[:-1]; A[-1, -1] = THETA ** 2 * t[-1]
    return A


def tangent(bov, y, tprev):
    _, Jx, Fl, _ = field(bov, y)
    rhs = np.zeros(NS * N + 1); rhs[-1] = 1.0
    t = np.linalg.solve(bordered(Jx, Fl, tprev), rhs)
    return t / np.sqrt(t[:-1] @ t[:-1] + THETA ** 2 * t[-1] ** 2)


def correct(bov, yp, t, it_max=25):
    y = yp.copy()
    for it in range(it_max):
        F, Jx, Fl, cn = field(bov, y)
        g = t[:-1] @ (y[:-1] - yp[:-1]) + THETA ** 2 * t[-1] * (y[-1] - yp[-1])
        d = np.linalg.solve(bordered(Jx, Fl, t), -np.concatenate([F, [g]]))
        y = y + d
        if np.max(np.abs(d)) <= 1e-13 * (1 + np.max(np.abs(y))):
            return y, "ok", it + 1
    return y, "corrector_not_converged", it_max


class Branch:
    """Pseudo-arclength points P_k (state y = (x, ell), unit tangent t in the weighted norm, step to the next point)."""

    def __init__(self, bov):
        self.bov = bov; self.pts = []; self.cache = {}

    def add(self, y, t, ds):
        rec, lam, J = evaluate(self.bov, y[:-1], y[-1])
        rec.update(t_ell=float(t[-1]), kind="arclength", index=len(self.pts))
        self.pts.append(dict(y=y, t=t, ds=ds, rec=rec, lam=lam))

    def seg_point(self, j, tau, full=False):
        key = (j, float(tau), full)
        if key in self.cache:
            return self.cache[key]
        Pj = self.pts[j]
        y, st, it = correct(self.bov, Pj["y"] + tau * Pj["t"], Pj["t"])
        if st != "ok":
            raise RuntimeError(f"corrector failed inside segment {j} at tau={tau}")
        t = tangent(self.bov, y, Pj["t"])
        rec, lam, _ = evaluate(self.bov, y[:-1], y[-1], vectors=full, spread=full)
        rec.update(t_ell=float(t[-1]), segment=j, tau=float(tau))
        out = (rec, lam, y)
        self.cache[key] = out
        return out


def run_arclength(bov, x0, ell0, beyond=3, max_steps=300):
    br = Branch(bov)
    y = np.concatenate([x0, [ell0]]); e = np.zeros_like(y); e[-1] = 1.0
    t = tangent(bov, y, e); br.add(y, t, DS)
    n_beyond, ds = 0, DS
    for _ in range(max_steps):
        yn, st, it = correct(bov, y + ds * t, t)
        if st != "ok":
            ds *= 0.5; br.pts[-1]["ds"] = ds
            if ds < 1e-6:
                raise RuntimeError("arclength step underflow")
            continue
        tn = tangent(bov, yn, t)
        br.pts[-1]["ds"] = ds; br.add(yn, tn, DS)
        y, t, ds = yn, tn, DS
        if tn[-1] < 0 and br.pts[-1]["rec"]["max_re"] > 0:
            n_beyond += 1
            if n_beyond >= beyond:
                break
    return br


def locate(br, name, target, segments):
    """Brent root of feature(name) = target on the first listed segment (j, tau_end) whose ends straddle the target."""
    for j, tau_end in segments:
        fa = feature(br.pts[j]["rec"], name) - target
        fb = feature(br.seg_point(j, tau_end)[0], name) - target
        if fa == 0:
            return j, 0.0
        if fa * fb < 0:
            g = lambda tau: feature(br.seg_point(j, tau)[0], name) - target
            tau = brentq(g, 0.0, tau_end, xtol=1e-15, rtol=4 * np.finfo(float).eps, maxiter=200)
            return j, tau
    return None, None


# ------------------------------------------------------------------ homogeneous blocks --------------
JK = rc.K * P["J0"]
BK = np.zeros(NS); BK[PORT] = rc.K * rc.B_GAIN
AV = P["a"]


def block(g):
    """Ten-state graph-mode block at zero-frequency loop gain g = ell w_m."""
    return JK + (g / H0) * np.outer(BK, AV)


def hloc(s):
    return AV @ np.linalg.solve(s * np.eye(NS) - JK, BK)


def dhloc(s):
    M = s * np.eye(NS) - JK
    return -AV @ np.linalg.solve(M, np.linalg.solve(M, BK))


def hom_windows():
    """Exceptional point and the ISO thresholds of the leading graph mode (w = 1) from the scalar characteristic equation
    ell h(s) / h0 = 1, with block eigenvalues as the check."""
    sstar = brentq(lambda s: dhloc(s).real, -12.0, -0.5, xtol=1e-14)
    out = dict(s_star=sstar, h_star_over_h0=float(hloc(sstar).real / H0), ell_ep=float(H0 / hloc(sstar).real))
    pairs = {}
    for ft in PAIR_TARGETS_HZ:
        om = 2 * np.pi * ft
        sig = brentq(lambda s: hloc(s + 1j * om).imag, sstar - 2.0, sstar + 2.0, xtol=1e-15)
        hv = hloc(sig + 1j * om); ell = float(H0 / hv.real)
        lam = np.linalg.eigvals(block(ell)); lam = lam[lam.imag > 0]
        z = lam[np.argmin(np.abs(lam - (sig + 1j * om)))]
        pairs[str(ft)] = dict(target_hz=ft, ell=ell, one_minus_ell=1 - ell, sigma=sig, damping=-sig, imag_residual=float(abs(hv.imag / hv.real)),
                              block_pole=pole(z), cycles_per_decay=ft / (-sig))
    out["pair_frequency"] = pairs
    reals = {}
    for ft in RELAX_TARGETS_HZ:
        s = -2 * np.pi * ft; ell = float(H0 / hloc(s).real)
        lam = np.linalg.eigvals(block(ell)); z = lam[np.argmax(lam.real)]
        reals[str(ft)] = dict(target_relax_hz=ft, sigma=s, ell=ell, one_minus_ell=1 - ell, block_leading=pole(z))
    out["real_relaxation"] = reals
    return out


# ------------------------------------------------------------------ BOLD ----------------------------
def quad_nodes(n):
    xs, ws = np.polynomial.legendre.leggauss(n); f, w = [], []
    for a, b in zip(PANEL_EDGES[:-1], PANEL_EDGES[1:]):
        f.append(0.5 * (b - a) * xs + 0.5 * (a + b)); w.append(0.5 * (b - a) * ws)
    f, w = np.concatenate(f), np.concatenate(w)
    return f, w, np.array([s2.bold_gain2(fk) for fk in f])


def bold_full(bov, x, ell, n):
    """Real BOLD band-power matrix (N x N) from full 820-state resolvent solves at every quadrature node."""
    cn = cnet(bov, ell); pd = s2.port_data(cn, x); J = rc.K * nfd.jac(cn, x)
    C = s2.drive_gradient(pd); L = s2.input_matrix(N); M = 1.0 / pd["muX"]
    f, w, g = quad_nodes(n); I = np.zeros((N, N), complex); E = np.eye(NS * N)
    for fk, wk, gk in zip(f, w, g):
        T = C @ np.linalg.solve(2j * np.pi * fk * E - J, L) + np.eye(N)
        I += wk * gk * (M[:, None] * (T @ T.conj().T) * M[None, :])
    return 2 * I.real, pd


def bold_modes_hom(ell, n):
    """Per-graph-mode BOLD band power at the homogeneous equilibrium: P_m = 2 int g |1 + 270 h|^2 / |1 - G w_m h|^2 / mu_X^2."""
    cn = cnet(0.0, ell); pd = s2.port_data(cn, XSTAR); G = ell / H0
    mu = float(pd["muX"][0]); mu_dev = float(np.max(np.abs(pd["muX"] - mu)) / mu)
    f, w, g = quad_nodes(n)
    h = np.array([hloc(2j * np.pi * fk) for fk in f])
    num = np.abs(1 + rc.M_LOCAL * h) ** 2
    Pm = np.array([2 * np.sum(w * g * num / np.abs(1 - G * wm * h) ** 2) for wm in WEIG]) / mu ** 2
    return Pm, mu, mu_dev


def fc_scores(Pmat, z):
    d = np.sqrt(np.diag(Pmat)); F = Pmat / np.outer(d, d); F = 0.5 * (F + F.T)
    e = F[np.triu_indices(N, 1)]
    zbar, caps = cal.target_transform(e); sc = cal.score(zbar, z)
    return dict(fc_offdiag_mean=float(e.mean()), fc_offdiag_max=float(e.max()), z_pearson=sc["pearson"], z_rmse=sc["rmse"])


def power_row(Pm_full=None, Pmat=None):
    dg = np.diag(Pmat)
    return dict(regional_mean=float(dg.mean()), regional_median=float(np.median(dg)), regional_min=float(dg.min()), regional_max=float(dg.max()))


def conv(Pa, Pb):
    da, db = np.diag(Pa), np.diag(Pb)
    fa = Pa / np.sqrt(np.outer(da, da)); fb = Pb / np.sqrt(np.outer(db, db))
    return dict(power_rel=float(np.max(np.abs(da - db) / db)), fc_abs=float(np.max(np.abs(fa - fb))))


# ------------------------------------------------------------------ pole-group attribution (het) ----
GROUPS = dict(slow=lambda z: (-z.real < LIGHT) and abs(z.imag) / (2 * np.pi) < GAMMA_MIN_HZ,
              gamma=lambda z: (-z.real < LIGHT) and abs(z.imag) / (2 * np.pi) >= GAMMA_MIN_HZ,
              fast_real=lambda z: (-z.real >= LIGHT) and abs(z.imag) / (2 * np.pi) < 1.0,
              fast_pair=lambda z: (-z.real >= LIGHT) and abs(z.imag) / (2 * np.pi) >= 1.0)


def group_attribution(bov, x, ell, n=QUAD[-1]):
    """Exact partial-fraction split of the full transfer, T = I + sum_g C P_g (s - J)^{-1} L, with oblique spectral projectors
    P_g = Z_g (W_g^H Z_g)^{-1} W_g^H from sorted Schur forms of J and J^H; every pair term of the band power, cross
    terms signed, and the closure against the full-resolvent band power."""
    cn = cnet(bov, ell); pd = s2.port_data(cn, x); J = rc.K * nfd.jac(cn, x)
    C = s2.drive_gradient(pd); L = s2.input_matrix(N); M = 1.0 / pd["muX"]; E = np.eye(NS * N)
    lam = np.linalg.eigvals(J); parts, info, Psum = {}, {}, np.zeros((NS * N, NS * N), complex)
    for name, sel in GROUPS.items():
        cnt = int(sum(sel(z) for z in lam))
        if cnt == 0:
            info[name] = dict(dim=0); continue
        T, Z, k = schur(J, output="complex", sort=sel)
        Tl, Zl, kl = schur(J.conj().T, output="complex", sort=lambda z: sel(np.conj(z)))
        if not (k == kl == cnt):
            raise RuntimeError(f"group {name}: Schur dimensions {k}, {kl} differ from the count {cnt}")
        Zs, Ts, Wl = Z[:, :k], T[:k, :k], Zl[:, :k]
        Minv = np.linalg.inv(Wl.conj().T @ Zs); Pg = Zs @ Minv @ Wl.conj().T; Psum += Pg
        parts[name] = (C @ Zs, Ts, Minv @ (Wl.conj().T @ L))
        info[name] = dict(dim=k, projector_norm2=float(np.linalg.norm(Pg, 2)), cond_WZ=float(np.linalg.cond(Wl.conj().T @ Zs)),
                          damping_range=[float(-lam[[sel(z) for z in lam]].real.max()), float(-lam[[sel(z) for z in lam]].real.min())])
    proj_err = float(np.linalg.norm(Psum - E, 2))
    names = ["direct"] + list(parts)
    f, w, g = quad_nodes(n); I = {(a, b): np.zeros((N, N), complex) for i, a in enumerate(names) for b in names[i:]}
    Ifull = np.zeros((N, N), complex); recon = 0.0
    for fk, wk, gk in zip(f, w, g):
        s = 2j * np.pi * fk
        Tf = C @ np.linalg.solve(s * E - J, L) + np.eye(N)
        Tg = {"direct": np.eye(N, dtype=complex)}
        for name, (CZ, Ts, B) in parts.items():
            Tg[name] = CZ @ solve_triangular(s * np.eye(Ts.shape[0]) - Ts, B)
        recon = max(recon, float(np.linalg.norm(sum(Tg.values()) - Tf) / np.linalg.norm(Tf)))
        Ifull += wk * gk * (M[:, None] * (Tf @ Tf.conj().T) * M[None, :])
        for (a, b) in I:
            I[(a, b)] += wk * gk * (M[:, None] * (Tg[a] @ Tg[b].conj().T) * M[None, :])
    Pfull = 2 * Ifull.real; tot = np.zeros((N, N)); terms = {}
    for (a, b), Iab in I.items():
        Pab = 2 * Iab.real if a == b else 2 * (Iab + Iab.conj().T).real
        tot += Pab
        terms[f"{a}" if a == b else f"{a} x {b}"] = dict(regional_mean=float(np.trace(Pab) / N), share_of_total=float(np.trace(Pab) / np.trace(Pfull)))
    closure = dict(frobenius_rel=float(np.linalg.norm(tot - Pfull) / np.linalg.norm(Pfull)),
                   trace_rel=float(abs(np.trace(tot) - np.trace(Pfull)) / np.trace(Pfull)), transfer_reconstruction_max_rel=recon,
                   projector_sum_error_2norm=proj_err)
    cross_abs = sum(abs(v["share_of_total"]) for k, v in terms.items() if " x " in k)
    rcond = {str(fb): float(np.linalg.cond(2j * np.pi * fb * E - J)) for fb in ISO}
    return dict(ell=float(ell), groups=info, terms=terms, closure=closure, full_regional_mean=float(np.trace(Pfull) / N),
                sum_abs_cross_share=float(cross_abs), resolvent_condition_number=rcond)


# ------------------------------------------------------------------ archive -------------------------
def archived_record(bov, ell):
    cid = s2.case_id(MU, None if ell == 0 else ALPHA, bov, ell)
    base = os.path.join(R1, "stage2", "records", cid)
    side = json.load(open(base + ".json"))
    if sha(base + ".npz") != side["npz_sha256"]:
        raise RuntimeError(f"record hash changed: {cid}")
    return cid, np.load(base + ".npz")


def archived_atlas(cid, atlas_json):
    ent = atlas_json.get(cid)
    if ent is None:
        return None
    p = os.path.join(R1, "stage2", ent["archive"] + ".npz")
    if sha(p) != ent["npz_sha256"]:
        raise RuntimeError(f"atlas hash changed: {cid}")
    return np.load(p)


# ------------------------------------------------------------------ main ----------------------------
def main():
    out_cont, out_cross, out_bold, spectra = dict(hom=[], het=[]), dict(hom={}, het={}), dict(hom=[], het=[]), {}
    t03 = {r["id"]: r for r in json.load(open(os.path.join(R1, "stage2", "T03_regime_map.json")))["rows"] if "id" in r}
    atlas_json = json.load(open(os.path.join(R1, "stage2", "T04_transfer_atlas.json")))["atlas"]
    fc_saved = json.load(open(FC_SAVED))["stationary_linear"]
    z = cal.load_target()
    inputs = {os.path.relpath(p, ROOT): sha(p) for p in [os.path.join(R1, "stage2", "T03_regime_map.json"), os.path.join(R1, "stage2", "T04_transfer_atlas.json"), FC_SAVED,
                                                          os.path.join(CODE, "r1_stage2.py"), os.path.join(CODE, "r1_core.py"), os.path.join(CODE, "network_fields.py"),
                                                          os.path.join(CODE, "nodes.py"), os.path.join(CODE, "hemodynamics.py"), os.path.join(CODE, "network82_calib.py"),
                                                          os.path.abspath(__file__)]}
    archive_cmp = dict(hom=[], het=[])

    # ---------------- homogeneous path: x* at every ell; full spectra and the graph-mode union ----------------
    log("hom: spectra")
    hom_ells = sorted(set(DENSE) | {0.92, 0.94, 0.96, 0.97, 0.98, 0.99, 0.995} | {1 - d for d in ZOOM} | set(HOM_BEYOND))
    lams = []
    for ell in hom_ells:
        rec, lam, J = evaluate(0.0, XSTAR, ell)
        lg, _ = s2.graph_mode_spectrum(S, MU, ell / H0)
        rec["graph_mode_distance"] = s2.spectrum_distance(lam, lg); rec["homogeneous"] = s2.homogeneous(S, MU, XSTAR)
        lb = np.linalg.eigvals(block(ell * WEIG[-1]))
        rec["leading_mode_block"] = [pole(q) for q in sorted(lb[lb.imag >= -1e-12], key=lambda q: -q.real)[:4]]
        rec["kind"] = "archived" if ell in ARCHIVED else "new"
        out_cont["hom"].append(rec); lams.append(lam)
        if ell in ARCHIVED:
            cid, A = archived_record(0.0, ell)
            row = t03.get(cid, {})
            archive_cmp["hom"].append(dict(id=cid, ell=ell, x_maxabs_diff=float(np.max(np.abs(A["x"] - XSTAR))), spectrum_distance=s2.spectrum_distance(lam, A["lam"]),
                                           damping_archived=row.get("damping"), damping_now=-rec["max_re"]))
    spectra["hom_ell"] = np.array(hom_ells); spectra["hom_lam"] = np.array(lams)

    log("hom: crossing and block scans")
    gs = np.linspace(-0.2, 1.0, 1201)
    blk = np.array([np.linalg.eigvals(block(g)).real.max() for g in gs])
    w2 = float(WEIG[-2]); wmin = float(WEIG[0])
    in_other = (gs >= wmin) & (gs <= w2)
    lo_grid = max(e for e in hom_ells if e < 1 and next(r for r in out_cont["hom"] if r["ell"] == e)["stable"])
    hi_grid = min(e for e in hom_ells if e > 1)
    fmax = lambda ell: max(np.linalg.eigvals(block(ell * wm)).real.max() for wm in WEIG)
    root = brentq(fmax, lo_grid, hi_grid, xtol=1e-15, rtol=4 * np.finfo(float).eps)
    eps = 1e-12
    lam1 = np.linalg.eigvals(block(1.0))
    out_cross["hom"] = dict(
        first_crossing=dict(status="observed_crossing", type="real eigenvalue through zero (zero frequency) in the leading graph mode (w_max = 1); "
                                                             "the homogeneous equilibrium exists on both sides (branch point); the bifurcating branch was not computed",
                            grid_bracket=[lo_grid, hi_grid], ell_root=root, bracket=[root - eps, root + eps],
                            max_re_at_bracket=[fmax(root - eps), fmax(root + eps)], G_root=root / H0, frequency_hz=0.0,
                            residual_x_star=float(s2.scaled_residual(cnet(0.0, 1.0), XSTAR)[0]),
                            analytic=dict(w_max=float(WEIG[-1]), loop_gain_at_ell1=float((1.0 / H0) * WEIG[-1] * H0),
                                          leading_block_real_eigenvalue_at_ell1=float(lam1.real.max()), G_at_ell1=1.0 / H0),
                            full_spectrum_at_grid_bracket=[next(r for r in out_cont["hom"] if r["ell"] == e)["max_re"] for e in (lo_grid, hi_grid)]),
        other_modes=dict(w_second=w2, w_min=wmin, note="the block spectrum depends only on g = ell w_m; for ell <= 1 every mode other than the leading one has g in [w_min, w_second]",
                         max_re_over_g_in_other_range=float(blk[in_other].max()), g_at_that_max=float(gs[in_other][np.argmax(blk[in_other])]),
                         max_re_over_g_in_0_to_0p999=float(blk[(gs >= 0) & (gs <= 0.999)].max()),
                         first_g_with_max_re_nonnegative=float(gs[np.argmax(blk >= 0)]) if (blk >= 0).any() else None,
                         g_scan=dict(g=gs, max_re=blk)),
        windows=hom_windows())
    for grp in ("pair_frequency", "real_relaxation"):
        for k, v in out_cross["hom"]["windows"][grp].items():
            rec, lam, _ = evaluate(0.0, XSTAR, v["ell"])
            v["full_spectrum"] = dict(n_iso=rec["n_iso"], iso_poles=rec["iso_poles"], slowest_real=rec["slowest_real"], slow_pair=rec["slow_pair"],
                                      graph_mode_distance=s2.spectrum_distance(lam, s2.graph_mode_spectrum(S, MU, v["ell"] / H0)[0]))

    # ---------------- heterogeneous path: natural continuation on the dense grid, arclength beyond 0.9 ----------------
    log("het: natural continuation 0 -> 0.9")
    bov = PATHS["het"]
    x0 = s2.zero_coupling_equilibrium(S, MU, bov)
    res, counter = s2.continue_branch(S, MU, ALPHA, bov, [e for e in DENSE if e > 0], budget=CONT_BUDGET)
    het_pts = [(0.0, x0)] + [(c["ell"], c["x"]) for c in res if c["status"] == "ok"]
    if any(c["status"] != "ok" for c in res):
        raise RuntimeError("het natural continuation failed inside the archived range")
    nat_rows, nat_lams, xs_by_ell = [], [], {}
    for ell, x in het_pts:
        x, _ = polish(bov, ell, x); xs_by_ell[ell] = x
        rec, lam, J = evaluate(bov, x, ell); rec["kind"] = "archived" if ell in ARCHIVED else "new"
        nat_rows.append(rec); nat_lams.append(lam)
        if ell in ARCHIVED:
            cid, A = archived_record(bov, ell); row = t03.get(cid, {})
            archive_cmp["het"].append(dict(id=cid, ell=ell, x_maxabs_diff=float(np.max(np.abs(A["x"] - x))), spectrum_distance=s2.spectrum_distance(lam, A["lam"]),
                                           damping_archived=row.get("damping"), damping_now=-rec["max_re"]))
    cont_counter = {k: v for k, v in counter.items() if k != "unit"}

    log("het: natural continuation beyond 0.9 (failure record)")
    nat_beyond, c2 = s2.continue_branch(S, MU, ALPHA, bov, [0.99, 0.995, 1.0, 1.01], x_start=xs_by_ell[0.9], G_start=0.9 / H0, budget=CONT_BUDGET)
    natural_failure = [dict(ell=c["ell"], status=c["status"], ell_reached=c.get("G_reached", c["G"]) * H0 if c["status"] != "ok" else c["ell"],
                            u_min=c.get("u_min"), u_max=c.get("u_max")) for c in nat_beyond]

    log("het: pseudo-arclength from 0.9")
    br = run_arclength(bov, xs_by_ell[0.9], 0.9)
    kf = next(k for k in range(len(br.pts) - 1) if br.pts[k]["rec"]["t_ell"] > 0 and br.pts[k + 1]["rec"]["t_ell"] <= 0)
    jf, tau_f = locate(br, "t_ell", 0.0, [(kf, br.pts[kf]["ds"])])
    fold_rec, fold_lam, fold_y = br.seg_point(jf, tau_f, full=True)
    kc = next(k for k in range(len(br.pts) - 1) if br.pts[k]["rec"]["max_re"] < 0 and br.pts[k + 1]["rec"]["max_re"] >= 0)
    jc, tau_c = locate(br, "max_re", 0.0, [(kc, br.pts[kc]["ds"])])
    dtau = 1e-9 * br.pts[jc]["ds"]
    c_lo = br.seg_point(jc, tau_c - dtau, full=True)[0]; c_hi = br.seg_point(jc, tau_c + dtau, full=True)[0]
    ell_fold = fold_rec["ell"]
    # stable-side segments up to the fold
    stable_segs = [(j, br.pts[j]["ds"]) for j in range(jf)] + [(jf, tau_f)]
    # natural Newton just above the fold, started from the fold point (evidence that no nearby equilibrium exists)
    above = []
    for d in (1e-7, 1e-6, 1e-5):
        cn = cnet(bov, ell_fold + d); xg = fold_y[:-1].copy(); st = "newton_not_converged"
        for it in range(40):
            dx = np.linalg.solve(nfd.jac(cn, xg), -nfd.rhs(cn, xg)); xg = xg + dx
            if not np.all(np.isfinite(xg)):
                st = "nonfinite"; break
            if s2.scaled_residual(cn, xg)[0] <= 1e-10:
                st = "converged"; break
        above.append(dict(ell=ell_fold + d, status=st, iterations=it + 1, final_scaled_residual=float(s2.scaled_residual(cn, xg)[0]) if np.all(np.isfinite(xg)) else None,
                          max_state_move=float(np.max(np.abs(xg - fold_y[:-1]))) if np.all(np.isfinite(xg)) else None))

    log("het: thresholds along the branch")
    arc_segs = [(j, br.pts[j]["ds"]) for j in range(jf)] + [(jf, tau_f)]
    win = {}
    for name, target in [("pair_hz", f) for f in PAIR_TARGETS_HZ] + [("relax_hz", f) for f in RELAX_TARGETS_HZ]:
        j, tau = locate(br, name, target, arc_segs)
        if j is None:
            win[f"{name}={target}"] = dict(status="not_found_on_stable_side"); continue
        rec, lam, y = br.seg_point(j, tau, full=True)
        win[f"{name}={target}"] = dict(status="located", ell=rec["ell"], ell_fold_minus_ell=ell_fold - rec["ell"], record=rec)
    located = []
    for target in list(HET_ELL_TARGETS) + [ell_fold - d for d in ZOOM if ell_fold - d > 0.9]:
        j, tau = locate(br, "ell", target, stable_segs)
        if j is None:
            continue
        rec, lam, y = br.seg_point(j, tau, full=True)
        rec["kind"] = "located"; located.append((rec, lam, y))
    het_rows = nat_rows + [p["rec"] for p in br.pts] + [r for r, _, _ in located]
    het_lams = nat_lams + [p["lam"] for p in br.pts] + [l for _, l, _ in located]
    out_cont["het"] = het_rows
    spectra["het_ell"] = np.array([r["ell"] for r in het_rows]); spectra["het_lam"] = np.array(het_lams)
    spectra["het_kind"] = np.array([r.get("kind", "") for r in het_rows]); spectra["het_t_ell"] = np.array([r.get("t_ell", np.nan) for r in het_rows])
    out_cross["het"] = dict(
        natural_continuation=dict(counter_0_to_0p9=cont_counter, beyond_0p9=natural_failure,
                                  note="natural-parameter continuation in G (r1_stage2.continue_branch): a failed solve, not a crossing"),
        arclength=dict(theta=THETA, ds=DS, n_points=len(br.pts), fold_segment=kf,
                       ell_max_reached=max(p["rec"]["ell"] for p in br.pts)),
        first_crossing=dict(status="observed_crossing", type="fold (limit point): a real eigenvalue passes through zero where d ell/ds changes sign; "
                                                             "the stable equilibrium meets an unstable one and no nearby equilibrium exists for larger ell",
                            ell_fold=ell_fold, G_fold=ell_fold / H0, fold_record=fold_rec,
                            crossing_bracket=dict(lo=c_lo, hi=c_hi, ell=[c_lo["ell"], c_hi["ell"]], max_re=[c_lo["max_re"], c_hi["max_re"]],
                                                  residual=[c_lo["residual"], c_hi["residual"]], t_ell=[c_lo["t_ell"], c_hi["t_ell"]]),
                            fold_vs_zero_eigenvalue_ell_difference=abs(ell_fold - 0.5 * (c_lo["ell"] + c_hi["ell"])), frequency_hz=0.0,
                            newton_above_fold=above),
        windows=win)

    # ---------------- BOLD band power ----------------
    log("BOLD: hom per graph mode")
    for rec in out_cont["hom"]:
        if not rec["stable"]:
            continue
        ell = rec["ell"]
        Pm32, mu, mu_dev = bold_modes_hom(ell, QUAD[0]); Pm, _, _ = bold_modes_hom(ell, QUAD[-1])
        cov = (WVEC * Pm) @ WVEC.T; cov32 = (WVEC * Pm32) @ WVEC.T
        row = dict(ell=ell, G=ell / H0, mu_X=mu, mu_X_rel_dev=mu_dev, **power_row(Pmat=cov), convergence=conv(cov32, cov),
                   leading_mode_share=float(Pm[-1] / Pm.sum()), mode_powers_regional_mean=Pm / N, w=WEIG)
        if ell > 0:
            row.update(fc_scores(cov, z))
        out_bold["hom"].append(row)
    log("BOLD: hom full-resolvent checks")
    for ell in sorted(set(ARCHIVED) | {0.99, 1 - 1e-4}):
        Pfull, pd = bold_full(0.0, XSTAR, ell, QUAD[-1])
        row = next(r for r in out_bold["hom"] if r["ell"] == ell)
        cov = (WVEC * row["mode_powers_regional_mean"] * N) @ WVEC.T
        row["full_resolvent_check"] = dict(rel_frobenius=float(np.linalg.norm(Pfull - cov) / np.linalg.norm(Pfull)))
        if ell in ARCHIVED:
            cid = s2.case_id(MU, None if ell == 0 else ALPHA, 0.0, ell); A = archived_atlas(cid, atlas_json)
            if A is not None:
                Pa = 2 * A["iso_I_bold_64"].real
                row["archive"] = dict(id=cid, rel_frobenius_full_vs_atlas=float(np.linalg.norm(Pfull - Pa) / np.linalg.norm(Pa)),
                                      rel_frobenius_modes_vs_atlas=float(np.linalg.norm(cov - Pa) / np.linalg.norm(Pa)),
                                      fc_saved=dict(z_pearson=fc_saved.get(cid, {}).get("bold", {}).get("z_pearson"), z_rmse=fc_saved.get(cid, {}).get("bold", {}).get("z_rmse")))

    log("BOLD: het full resolvent")
    het_bold_pts = [(r["ell"], xs_by_ell[r["ell"]], "natural") for r in nat_rows] + [(r["ell"], y[:-1], "located") for r, _, y in located]
    for ell, x, kind in het_bold_pts:
        P32, _ = bold_full(bov, x, ell, QUAD[0]); P64, pd = bold_full(bov, x, ell, QUAD[-1])
        row = dict(ell=ell, G=ell / H0, kind=kind, ell_fold_minus_ell=ell_fold - ell, **power_row(Pmat=P64), convergence=conv(P32, P64),
                   mu_X_range=[float(pd["muX"].min()), float(pd["muX"].max())])
        if ell > 0:
            row.update(fc_scores(P64, z))
        if ell in ARCHIVED:
            cid = s2.case_id(MU, None if ell == 0 else ALPHA, bov, ell); A = archived_atlas(cid, atlas_json)
            if A is not None:
                Pa = 2 * A["iso_I_bold_64"].real
                row["archive"] = dict(id=cid, rel_frobenius_full_vs_atlas=float(np.linalg.norm(P64 - Pa) / np.linalg.norm(Pa)),
                                      max_rel_diag=float(np.max(np.abs(np.diag(P64) - np.diag(Pa)) / np.diag(Pa))),
                                      fc_saved=dict(z_pearson=fc_saved.get(cid, {}).get("bold", {}).get("z_pearson"), z_rmse=fc_saved.get(cid, {}).get("bold", {}).get("z_rmse")))
        out_bold["het"].append(row)

    log("BOLD: het pole-group attribution")
    attrib = []
    for ell in GROUP_ELLS:
        if ell in xs_by_ell:
            x = xs_by_ell[ell]
        else:
            r = next((rr, y) for rr, _, y in located if abs(rr["ell"] - ell) < 1e-12); x = r[1][:-1]
        attrib.append(group_attribution(bov, x, ell))
    j, tau = locate(br, "ell", ell_fold - GROUP_FOLD_OFFSET, stable_segs)
    rec, lam, y = br.seg_point(j, tau, full=True)
    attrib.append(group_attribution(bov, y[:-1], rec["ell"]))

    # ---------------- write ----------------
    log("write")
    ru = resource.getrusage(resource.RUSAGE_SELF)
    try:
        head = subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        head = None
    meta = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), wall_s=time.time() - T0, peak_rss_bytes=int(ru.ru_maxrss),
                git_head=head, threads={k: os.environ.get(k) for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")},
                numpy=np.__version__, input_sha256=inputs,
                branch=dict(mu=MU, alpha=ALPHA, h0=H0, I_mu=P["I"], m=P["m"], beta_H=P["beta_H"], paper_ell=PAPER_ELL, paper_G=PAPER_ELL / H0),
                conventions=dict(real_hz=REAL_HZ, light_damping_per_s=LIGHT, gamma_min_hz=GAMMA_MIN_HZ, iso_band_hz=ISO, theta=THETA, ds=DS,
                                 panels_hz=PANEL_EDGES, quad_nodes_per_panel=QUAD,
                                 input="independent white xi_i at the external P2 input port and in the drive (direct path), two-sided PSD 1 (input unit)^2/Hz",
                                 band_power="P_ij = 2 Re int_0.01^0.1 S_ij(f) df, BOLD dimensionless per unit input PSD"))
    with open(os.path.join(OUT, "continuation.json"), "w") as fh:
        json.dump(jsonable(dict(meta=meta, hom=out_cont["hom"], het=out_cont["het"], archive_comparison=archive_cmp)), fh, indent=1)
    with open(os.path.join(OUT, "crossings.json"), "w") as fh:
        json.dump(jsonable(dict(meta=meta, **out_cross)), fh, indent=1)
    with open(os.path.join(OUT, "bold_power.json"), "w") as fh:
        json.dump(jsonable(dict(meta=meta, hom=out_bold["hom"], het=out_bold["het"], het_attribution=attrib)), fh, indent=1)
    np.savez_compressed(os.path.join(OUT, "spectra.npz"), **spectra)
    log("done")


if __name__ == "__main__":
    main()
