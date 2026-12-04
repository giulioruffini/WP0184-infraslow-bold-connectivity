#!/usr/bin/env python3
"""Held-out beat-frequency test for TN0486 (specification: review/2026-12-02_francisco/BEAT_FREQUENCY_TEST.md, 0ea1847).

For each parcel and initialization, one infraslow frequency is nominated from the complex local and incoming gamma
carriers in the training windows; the held-out low-pass firing rate s is then scored at that frequency against a fitted
smooth continuum (excess power and matched peak) and with a multitaper harmonic F test (line). Both are calibrated by
colored-null reference draws that reproduce record length, window placement, tapering, refitting and the searches.
Every setting is read from settings.json. Saved records only; no neural simulation.

    ../../manuscript/code/.venv/bin/python beat_test.py checks
    ../../manuscript/code/.venv/bin/python beat_test.py verify   dev|val
    ../../manuscript/code/.venv/bin/python beat_test.py nominate dev|val
    ../../manuscript/code/.venv/bin/python beat_test.py score    dev|val [workers]
    ../../manuscript/code/.venv/bin/python beat_test.py scale    dev|val
    ../../manuscript/code/.venv/bin/python beat_test.py summarize
    ../../manuscript/code/.venv/bin/python beat_test.py figure
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import hashlib, json, struct, sys, time, zipfile
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import stats
from scipy.signal import get_window, firwin
from scipy.signal.windows import dpss
from scipy.special import digamma

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
SETTINGS_PATH = os.path.join(HERE, "settings.json")
SET = json.load(open(SETTINGS_PATH))
FS = SET["signal"]["fs_hz"]; NWIN = SET["signal"]["window_samples"]; DF = FS / NWIN          # 1/996 Hz
F2 = np.fft.fftshift(np.fft.fftfreq(NWIN, 1.0 / FS))                                        # signed baseband offsets
TOL = SET["receiver"]["tolerance_bins"]; SKIRT = SET["receiver"]["fit_exclude_bins"]
K_LO = int(np.ceil(SET["receiver"]["fit_range_hz"][0] / DF - 1e-9)); K_HI = int(np.floor(SET["receiver"]["fit_range_hz"][1] / DF + 1e-9))


def jdump(obj, path):
    def conv(o):
        if isinstance(o, (np.floating,)): return float(o)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.bool_,)): return bool(o)
        if isinstance(o, np.ndarray): return o.tolist()
        raise TypeError(type(o))
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1, default=conv, allow_nan=True)


# ----------------------------------------------------------------------------------------------------------- records
def sha256(path, bs=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(bs), b""):
            h.update(b)
    return h.hexdigest()


def npz_member(path, key):
    """Read-only memory map of one member of an uncompressed .npz (no copy into memory)."""
    with zipfile.ZipFile(path) as zf:
        info = zf.getinfo(key + ".npy")
    if info.compress_type != zipfile.ZIP_STORED:
        raise ValueError(f"{path}:{key} is compressed")
    with open(path, "rb") as fh:
        fh.seek(info.header_offset); hdr = fh.read(30)
        if hdr[:4] != b"PK\x03\x04":
            raise ValueError("bad local header")
        n, m = struct.unpack("<HH", hdr[26:30]); fh.seek(info.header_offset + 30 + n + m)
        ver = np.lib.format.read_magic(fh)
        shape, fortran, dtype = (np.lib.format.read_array_header_1_0(fh) if ver == (1, 0) else np.lib.format.read_array_header_2_0(fh))
        off = fh.tell()
    return np.memmap(path, dtype=dtype, mode="r", shape=shape, order="F" if fortran else "C", offset=off)


def labels():
    return open(os.path.join(ROOT, SET["labels_file"])).read().strip().split(",")


class Record:
    def __init__(self, sset, j):
        R = SET["records"][sset]; base = os.path.join(ROOT, R["dir"])
        self.set, self.j, self.id, self.ic = sset, j, R["ids"][j], R["ics"][j]
        self.demod_path = os.path.join(base, "demod", self.id + ".npz"); self.record_path = os.path.join(base, "records", self.id + ".npz")
        self.result_path = os.path.join(base, "results", self.id + ".json"); self.case_path = os.path.join(base, "cases", self.id + ".json")
        self.train, self.test, self.cont = R["train"], R["test"], R["continuous"]
        self.t = np.array(npz_member(self.demod_path, "t"))

    def arr(self, key):
        return npz_member(self.demod_path, key)

    def slc(self, lo, hi):
        n = int(round((hi - lo) * FS)); idx = np.nonzero((self.t >= lo) & (self.t < hi))[0]
        if idx.size != n or idx[-1] - idx[0] + 1 != n:
            raise ValueError(f"{self.id}: window [{lo}, {hi}) has {idx.size} samples, expected {n}")
        return slice(int(idx[0]), int(idx[-1]) + 1)


# ----------------------------------------------------------------------------------------------------------- spectra
def hann(n):
    return get_window("hann", n)                     # periodic Hann (fftbins=True)


def psd_two(x, w):
    X = np.fft.fftshift(np.fft.fft(x * w)); return np.abs(X) ** 2 / (FS * np.sum(w ** 2))


def psd_one(x, w, fs):
    """One-sided Hann PSD of the demeaned series along the last axis."""
    x = x - x.mean(axis=-1, keepdims=True); X = np.fft.rfft(x * w, axis=-1)
    return 2.0 * np.abs(X) ** 2 / (fs * np.sum(w ** 2))


def tau(K):
    """Prominence factor for a K-window average with the per-bin false-alarm probability of the reference rule."""
    d = SET["detector"]; Kr = d["prominence_reference_windows"]
    med = lambda k: stats.chi2.median(2 * k) / (2 * k)
    pfa = stats.chi2.sf(10 ** (d["prominence_reference_db"] / 10) * med(Kr) * 2 * Kr, 2 * Kr)
    return float(stats.chi2.isf(pfa, 2 * K) / (2 * K) / med(K)), float(pfa)


def detect(P, f, K, prominence=True):
    """Resolved local maxima of a two-sided PSD inside the guarded passband (settings 'detector')."""
    d = SET["detector"]; df = f[1] - f[0]
    H = int(round(d["neighborhood_half_hz"] / df)); E = d["exclude_own_bins"]; R = d["resolved_half_bins"]
    fmax = d["passband_hz"] - d["edge_guard_hz"]; n = P.size
    k = np.arange(1, n - 1); k = k[np.abs(f[k]) <= fmax + 1e-12]; k = k[(k - H >= 0) & (k + H < n)]
    k = k[(P[k] > P[k - 1]) & (P[k] >= P[k + 1])]
    win = sliding_window_view(np.pad(P, R, constant_values=-np.inf), 2 * R + 1)
    k = k[P[k] >= win[k].max(1)]
    offs = np.r_[np.arange(-H, -E), np.arange(E + 1, H + 1)]
    ratio = P[k] / np.median(P[k[:, None] + offs[None, :]], axis=1) if k.size else np.zeros(0)
    if prominence:
        keep = ratio >= tau(K)[0]; k, ratio = k[keep], ratio[keep]
    L0, L1, L2 = np.log(P[k - 1]), np.log(P[k]), np.log(P[k + 1]); den = L0 - 2 * L1 + L2
    delta = np.clip(np.where(den < 0, 0.5 * (L0 - L2) / np.where(den < 0, den, -1.0), 0.0), -0.5, 0.5)
    return dict(k=k, f=f[k] + delta * df, P=P[k], ratio=ratio)


def local_prominence(P, k, half_tol=TOL):
    """Strict local maximum within +-half_tol of bin k, and max within tolerance over the neighborhood median (dB)."""
    d = SET["detector"]; H = int(round(d["neighborhood_half_hz"] / DF)); E = d["exclude_own_bins"]
    kk = np.arange(k - half_tol, k + half_tol + 1)
    lm = bool(np.any((P[kk] > P[kk - 1]) & (P[kk] >= P[kk + 1])))
    offs = np.r_[np.arange(-H, -E), np.arange(E + 1, H + 1)]
    return lm, float(10 * np.log10(P[kk].max() / np.median(P[k + offs])))


def nominate(Pa, Pc, K, prominence=True, Pa_w=None, Pc_w=None, Pp=None):
    """Strongest local-incoming peak pair with |f_local - f_incoming| in the beat band (settings 'nomination')."""
    nm = SET["nomination"]; lo, hi = nm["beat_band_hz"]
    pa = detect(Pa, F2, K, prominence); pc = detect(Pc, F2, K, prominence)
    out = dict(n_local_peaks=int(pa["k"].size), n_incoming_peaks=int(pc["k"].size))
    if not pa["k"].size:
        out["status"] = "no_local_peak"; return out
    if not pc["k"].size:
        out["status"] = "no_incoming_peak"; return out
    D = pa["f"][:, None] - pc["f"][None, :]; ok = (np.abs(D) >= lo - 1e-12) & (np.abs(D) <= hi + 1e-12)
    out["n_eligible_pairs"] = int(ok.sum())
    if not ok.any():
        out["status"] = "no_eligible_pair"; return out
    ii, jj = np.nonzero(ok); prod = pa["P"][ii] * pc["P"][jj]; ad = np.abs(D[ii, jj])
    order = np.lexsort((pc["f"][jj], pa["f"][ii], ad, -np.round(np.log(prod) * 1e12)))
    b = order[0]; ia, ic = ii[b], jj[b]; delta = float(D[ia, ic]); kstar = int(round(abs(delta) / DF))
    other = np.abs(ad - abs(delta)) > TOL * DF
    runner = float(prod[other].max()) if other.any() else 0.0
    out.update(status="nominated", f_local_offset_hz=float(pa["f"][ia]), f_incoming_offset_hz=float(pc["f"][ic]),
               f_local_hz=SET["signal"]["f0_hz"] + float(pa["f"][ia]), f_incoming_hz=SET["signal"]["f0_hz"] + float(pc["f"][ic]),
               delta_hz=delta, abs_delta_hz=abs(delta), kstar=kstar, f_star_hz=kstar * DF,
               local_prominence_db=float(10 * np.log10(pa["ratio"][ia])) if pa["ratio"].size else np.nan,
               incoming_prominence_db=float(10 * np.log10(pc["ratio"][ic])) if pc["ratio"].size else np.nan,
               product=float(prod[b]), runner_up_product_ratio=runner / float(prod[b]),
               near_tie=bool(runner >= prod[b] / nm["near_tie_factor"]),
               runner_up_abs_delta_hz=float(ad[other][np.argmax(prod[other])]) if other.any() else np.nan)
    if kstar - SKIRT <= K_LO or kstar + SKIRT >= K_HI:
        out["status"] = "no_room"; return out
    if Pa_w is not None and len(Pa_w) >= 2:                                                  # drift across training windows
        ka, kc = int(pa["k"][ia]), int(pc["k"][ic]); s = nm["drift_search_bins"]; dw = []
        for A_, C_ in zip(Pa_w, Pc_w):
            ka_w = ka - s + int(np.argmax(A_[ka - s:ka + s + 1])); kc_w = kc - s + int(np.argmax(C_[kc - s:kc + s + 1]))
            dw.append((F2[ka_w] - F2[kc_w]) / DF)
        out["drift_bins"] = float(np.max(dw) - np.min(dw)); out["drifting"] = bool(out["drift_bins"] > nm["drift_flag_bins"])
    else:
        out["drift_bins"] = np.nan; out["drifting"] = None
    if Pp is not None:                                                                       # product-spectrum check
        kd = int(np.argmin(np.abs(F2 - delta))); lm, pr = local_prominence(Pp, kd)
        out["product_local_max_within_tol"] = lm; out["product_prominence_db"] = pr
    return out


# ------------------------------------------------------------------------------------------------- continuum models
class Bend:
    """S(f) = A / (1 + (f/f_b)^alpha) + W; parameters (ln A, ln f_b, alpha, ln W)."""
    name, p = "bend", 4

    @staticmethod
    def logS(th, lnf):
        z = lnf[None, :] - th[:, 1:2]; g = 1.0 / (1.0 + np.exp(np.clip(th[:, 2:3] * z, -60, 60)))
        return np.log(np.exp(th[:, 0:1]) * g + np.exp(th[:, 3:4]))

    @staticmethod
    def logS_J(th, lnf):
        z = lnf[None, :] - th[:, 1:2]; u = np.exp(np.clip(th[:, 2:3] * z, -60, 60)); g = 1.0 / (1.0 + u)
        Bt = np.exp(th[:, 0:1]) * g; W = np.exp(th[:, 3:4]); S = Bt + W
        J = np.empty(S.shape + (4,))
        J[..., 0] = Bt / S; J[..., 1] = Bt * th[:, 2:3] * u * g / S; J[..., 2] = -Bt * z * u * g / S; J[..., 3] = W / S
        return np.log(S), J

    @staticmethod
    def bounds(m):
        b = SET["receiver"]["bounds"]; lm = np.log(m)
        lo = np.stack([lm + b["ln_amp_rel_mean"][0], np.full_like(lm, b["ln_fb_hz"][0]), np.full_like(lm, b["alpha"][0]), lm + b["ln_amp_rel_mean"][0]], 1)
        hi = np.stack([lm + b["ln_amp_rel_mean"][1], np.full_like(lm, b["ln_fb_hz"][1]), np.full_like(lm, b["alpha"][1]), lm + b["ln_amp_rel_mean"][1]], 1)
        return lo, hi

    @staticmethod
    def init(P, lnf):
        t3 = max(P.shape[1] // 3, 1); L0 = np.median(P[:, :t3], 1); H0 = np.median(P[:, -t3:], 1); fall = L0 >= H0
        W = np.where(fall, 0.5 * H0, 0.5 * L0); A = np.where(fall, np.maximum(L0 - 0.5 * H0, 0.1 * H0), np.maximum(H0 - 0.5 * L0, 0.1 * L0))
        return np.stack([np.log(A), np.full_like(A, np.log(0.03)), np.where(fall, 1.0, -1.0), np.log(W)], 1)

    @staticmethod
    def fixed_starts(P):
        m = np.median(P, 1)
        return [np.stack([np.log(m), np.full_like(m, np.log(fb)), np.full_like(m, al), np.log(0.2 * m)], 1) for al, fb in SET["receiver"]["starts_observed"]]


class Quad:
    """ln S = c0 + c1 x + c2 x^2, x = ln(f / 0.03 Hz)."""
    name, p = "quad", 3
    X0 = np.log(0.03)

    @staticmethod
    def logS(th, lnf):
        x = lnf[None, :] - Quad.X0; return th[:, 0:1] + th[:, 1:2] * x + th[:, 2:3] * x ** 2

    @staticmethod
    def logS_J(th, lnf):
        x = lnf - Quad.X0; L = Quad.logS(th, lnf); J = np.broadcast_to(np.stack([np.ones_like(x), x, x ** 2], 1)[None], L.shape + (3,))
        return L, J

    @staticmethod
    def bounds(m):
        lm = np.log(m); lo = np.stack([lm - 30, np.full_like(lm, -20.0), np.full_like(lm, -5.0)], 1); hi = np.stack([lm + 10, np.full_like(lm, 20.0), np.full_like(lm, 5.0)], 1)
        return lo, hi

    @staticmethod
    def init(P, lnf, K=1):
        x = lnf - Quad.X0; X = np.stack([np.ones_like(x), x, x ** 2], 1)
        c, *_ = np.linalg.lstsq(X, (np.log(P) - (digamma(K) - np.log(K))).T, rcond=None)
        return c.T


def whittle_fit(model, P, lnf, starts, iters=100):
    """Vectorized Levenberg-Marquardt Fisher scoring of the Whittle likelihood; rows of P are independent fits."""
    B = P.shape[0]; lo, hi = model.bounds(P.mean(1)); eye = np.eye(model.p)
    best_th = None; best_nll = np.full(B, np.inf)
    for th0 in starts:
        th = np.clip(np.array(th0, float), lo, hi); nll = np.sum(model.logS(th, lnf) + P * np.exp(-model.logS(th, lnf)), 1)
        lam = np.full(B, 1e-2); active = np.isfinite(nll)
        for _ in range(iters):
            ia = np.nonzero(active)[0]
            if not ia.size:
                break
            L, J = model.logS_J(th[ia], lnf); r = 1.0 - P[ia] * np.exp(-L)
            J = np.ascontiguousarray(J); Jt = J.transpose(0, 2, 1)
            g = (Jt @ r[:, :, None])[..., 0]; I = Jt @ J
            dI = np.diagonal(I, axis1=1, axis2=2)
            A = I + (lam[ia, None, None] * dI[:, :, None] + 1e-12) * eye
            step = np.linalg.solve(A, g[..., None])[..., 0]
            thn = np.clip(th[ia] - step, lo[ia], hi[ia]); Ln = model.logS(thn, lnf); nlln = np.sum(Ln + P[ia] * np.exp(-Ln), 1)
            acc = np.isfinite(nlln) & (nlln <= nll[ia]); dn = nll[ia] - nlln
            th[ia[acc]] = thn[acc]; nll[ia[acc]] = nlln[acc]
            lam[ia[acc]] *= 0.3; lam[ia[~acc]] *= 5.0
            conv = (acc & (dn <= 1e-10 * np.abs(nll[ia])) & (np.max(np.abs(step), 1) < 1e-6)) | (lam[ia] > 1e10)
            active[ia[conv]] = False
        better = nll < best_nll
        if best_th is None:
            best_th = th.copy()
        best_th[better] = th[better]; best_nll[better] = nll[better]
    return best_th, best_nll


# ---------------------------------------------------------------------------------------------------- line test
class Tapers:
    def __init__(self, n, dt):
        lt = SET["line_test"]; self.v = dpss(n, lt["NW"], lt["K"]); self.V0 = self.v.sum(1); self.n, self.dt = n, dt

    def kernel(self, freqs):
        """(n, K*J) complex kernel: Y[..., k*J + j] = sum_n x[n] v_k[n] exp(-i 2 pi f_j n dt)."""
        e = np.exp(-2j * np.pi * np.outer(np.arange(self.n) * self.dt, freqs))
        return (self.v.T[:, :, None] * e[:, None, :]).reshape(self.n, -1)

    def joint_F(self, X, M, J):
        """X (..., W, n) demeaned windows; returns joint F (..., J) and per-window amplitudes mu (..., W, J)."""
        K = self.v.shape[0]; Y = (X @ M.real + 1j * (X @ M.imag)).reshape(X.shape[:-1] + (K, J))
        s2 = np.sum(self.V0 ** 2); mu = np.einsum("k,...wkj->...wj", self.V0, Y) / s2
        res = Y - self.V0[:, None] * mu[..., None, :]; Wn = X.shape[-2]
        F = (np.sum(np.abs(mu) ** 2, -2) * s2 / (2 * Wn)) / (np.sum(np.abs(res) ** 2, axis=(-3, -2)) / (2 * Wn * (K - 1)))
        return F, mu

    def mu_at(self, X, f):
        """Per-window multitaper amplitude at per-row frequency f (rows of X (B, W, n)), phase referenced to each window start."""
        e = np.exp(-2j * np.pi * f[:, None] * (np.arange(self.n) * self.dt)[None, :])
        Y = np.einsum("bwn,kn,bn->bwk", X, self.v, e, optimize=True)
        return np.einsum("k,bwk->bw", self.V0, Y) / np.sum(self.V0 ** 2)


def line_grid(kstar):
    lt = SET["line_test"]; s = lt["grid_step_bins"]; h = lt["search_tolerance_bins"]
    return (kstar + np.arange(-h, h + s / 2, s)) * DF


# --------------------------------------------------------------------------------------------- receiver statistics
def fit_bins(kstar):
    kfit = np.arange(K_LO, K_HI + 1); return kfit[np.abs(kfit - kstar) > SKIRT]


def block_matrix(kin):
    f = kin * DF; nb = SET["adequacy"]["blocks"]
    edges = np.geomspace(SET["receiver"]["fit_range_hz"][0], SET["receiver"]["fit_range_hz"][1] + 1e-9, nb + 1)
    b = np.clip(np.searchsorted(edges, f, "right") - 1, 0, nb - 1); Mb = np.zeros((kin.size, nb)); Mb[np.arange(kin.size), b] = 1.0
    return Mb


def q_stat(R, Mb):
    n = Mb.sum(0); v = n > 0; m = (R @ Mb[:, v]) / n[v]; return np.sum(n[v] * (m - 1.0) ** 2, -1)       # blocks emptied by the skirt are skipped


def strict_max(P, k):
    return (P[..., k] > P[..., k - 1]) & (P[..., k] >= P[..., k + 1])


def receiver_stats(P, th, kstar, Mb, model=Bend):
    """From averaged periodograms P (B, nbins) and fitted continuum parameters: E, matched flag, T, Q."""
    kin = fit_bins(kstar); lnin = np.log(kin * DF); kt = np.arange(kstar - TOL, kstar + TOL + 1)
    S_t = np.exp(model.logS(th, np.log(kt * DF))); E = P[:, kt].sum(1) / S_t.sum(1)
    matched = np.zeros(P.shape[0], bool)
    for k in kt:
        matched |= strict_max(P, k)
    Q = q_stat(P[:, kin] / np.exp(model.logS(th, lnin)), Mb)
    return E, matched, np.where(matched, E, 0.0), Q


def long_stats(PL, dfL, P_short, kstar, mu_fn):
    """Continuous-interval statistics for rows of PL: max within +-2 short bins of k* DF, gain G, frequency f_L."""
    fL = np.arange(PL.shape[-1]) * dfL; h = SET["continuous"]["search_half_bins_short"]
    sel = np.nonzero(np.abs(fL - kstar * DF) <= h * DF + 1e-12)[0]
    j = sel[np.argmax(PL[:, sel], 1)]; rows = np.arange(PL.shape[0])
    L0, L1, L2 = np.log(PL[rows, j - 1]), np.log(PL[rows, j]), np.log(PL[rows, j + 1]); den = L0 - 2 * L1 + L2
    dlt = np.clip(np.where(den < 0, 0.5 * (L0 - L2) / np.where(den < 0, den, -1.0), 0.0), -0.5, 0.5)
    f_L = (j + dlt) * dfL
    G = PL[rows, j] / P_short[:, kstar - TOL:kstar + TOL + 1].max(1)
    return G, f_L, j


def fwhm(P, j, df, cap=60):
    """Full width at half maximum of the peak at bin j (linear interpolation), in Hz; NaN if not closed within cap bins."""
    half = P[j] / 2.0; out = []
    for sgn in (-1, 1):
        k = j
        while abs(k - j) < cap and 0 < k + sgn < P.size and P[k + sgn] > half:
            k += sgn
        if abs(k - j) >= cap or not (0 < k + sgn < P.size):
            return np.nan
        a, b = P[k], P[k + sgn]; out.append(abs(k - j) + (a - half) / (a - b))
    return float((out[0] + out[1]) * df)


# --------------------------------------------------------------------------------------------- reference draws
class Sim:
    """Timmer-Koenig synthesis of a Gaussian process with continuum S over the held-out span (settings 'calibration')."""

    def __init__(self, sset):
        R = SET["records"][sset]; cal = SET["calibration"]; fs = cal["fs_sim_hz"]; lo0 = R["test"][0][0]
        self.fs = fs; self.offs = [int(round((lo - lo0) * fs)) for lo, hi in R["test"]]; self.t0 = np.array([lo - lo0 for lo, hi in R["test"]])
        self.nw = int(round((R["test"][0][1] - R["test"][0][0]) * fs)); self.n = int(round((R["test"][-1][1] - lo0) * fs))
        M = cal["oversample"] * self.n; self.M = M + (M % 2)
        fk = np.arange(self.M // 2 + 1) * fs / self.M; self.band = (fk > 0) & (fk <= cal["band_limit_hz"]); self.lnf = np.log(fk[self.band])
        self.w = hann(self.nw); self.tap = Tapers(self.nw, 1.0 / fs)
        self.long = R["continuous"] is not None
        if self.long:
            self.nL = int(round((R["continuous"][1] - R["continuous"][0]) * fs)); self.wL = hann(self.nL); self.dfL = fs / self.nL

    def series(self, model, th, rng):
        B = th.shape[0]; amp = np.sqrt(np.exp(model.logS(th, self.lnf)) * self.fs * self.M / 4.0)
        X = np.zeros((B, self.M // 2 + 1), complex)
        X[:, self.band] = amp * (rng.standard_normal(amp.shape) + 1j * rng.standard_normal(amp.shape))
        return np.fft.irfft(X, n=self.M, axis=1)[:, :self.n]

    def windows(self, x):
        Xw = np.stack([x[:, o:o + self.nw] for o in self.offs], 1); return Xw - Xw.mean(-1, keepdims=True)


def refit_draws(P, kstar, th_hat, K):
    kin = fit_bins(kstar); lnin = np.log(kin * DF); Pin = P[:, kin]
    th, _ = whittle_fit(Bend, Pin, lnin, [np.broadcast_to(th_hat, (P.shape[0], 4)), Bend.init(Pin, lnin)])
    return th


def draw_batch(sim, th_gen, kstar, th_hat, K, Mb, Msim, J, rng):
    x = sim.series(Bend, th_gen, rng); Xw = sim.windows(x)
    P = psd_one(Xw, sim.w, sim.fs).mean(1)[:, :K_HI + SKIRT + TOL + 3]
    th = refit_draws(P, kstar, th_hat, K)
    E, matched, T, Q = receiver_stats(P, th, kstar, Mb)
    F, _ = sim.tap.joint_F(Xw, Msim, J); Fmax = F.max(1)
    out = dict(E=E, T=T, Q=Q, F=Fmax)
    if sim.long:
        xL = x[:, :sim.nL]; PL = psd_one(xL, sim.wL, sim.fs)
        G, f_L, _ = long_stats(PL, sim.dfL, P, kstar, None)
        mu = sim.tap.mu_at(Xw, f_L); ph = np.angle(mu) - 2 * np.pi * f_L[:, None] * sim.t0[None, :]
        out["G"] = G; out["R"] = np.abs(np.mean(np.exp(1j * ph), 1))
    return out


def calibrate(sset, kstar, th_hat, K, obs, rng, d_min, d_max, sequential):
    cal = SET["calibration"]; sim = Sim(sset); Mb = block_matrix(fit_bins(kstar))
    grid = line_grid(kstar); Msim = sim.tap.kernel(grid); J = grid.size
    # fit uncertainty: refit bootstrap draws at the fitted parameters
    xb = sim.windows(sim.series(Bend, np.broadcast_to(th_hat, (cal["bootstrap_draws"], 4)), rng))
    Pb = psd_one(xb, sim.w, sim.fs).mean(1)[:, :K_HI + SKIRT + TOL + 3]
    thb = refit_draws(Pb, kstar, th_hat, K); cov = np.cov(thb.T) + 1e-10 * np.eye(4)
    lo, hi = Bend.bounds(np.array([np.exp(th_hat[0]) + np.exp(th_hat[3])]))
    keys = ["E", "T", "Q", "F"] + (["G", "R"] if sim.long else [])
    cnt = {k: 0 for k in keys}; n = 0; null_med = {k: [] for k in keys}
    while True:
        B = cal["batch"]; th_gen = np.clip(rng.multivariate_normal(th_hat, cov, size=B), lo, hi)
        st = draw_batch(sim, th_gen, kstar, th_hat, K, Mb, Msim, J, rng); n += B
        for k in keys:
            if obs.get(k) is not None and np.isfinite(obs[k]):
                cnt[k] += int(np.sum(st[k] >= obs[k]))
            if len(null_med[k]) < 4000:
                null_med[k].extend(st[k][:4000 - len(null_med[k])].tolist())
        if n >= d_max or (n >= d_min and (not sequential or (cnt["T"] >= cal["h_stop"] and cnt["F"] >= cal["h_stop"]))):
            break
    p = {k: ((cnt[k] + 1) / (n + 1) if obs.get(k) is not None and np.isfinite(obs[k]) else np.nan) for k in keys}
    return dict(n_draws=n, p=p, exceed=cnt, null_median={k: float(np.median(v)) for k, v in null_med.items()},
                null_q95={k: float(np.quantile(v, 0.95)) for k, v in null_med.items()},
                fit_param_sd_boot=np.sqrt(np.diag(cov)).tolist())


def lowpass_decimate(s_row, rec, R):
    """Zero-phase FIR low-pass of the parcel's rate over the held-out span (reflection at the record ends), sampled at
    fs_out from each held-out window start: the observed receiver pipeline then matches the reference draws exactly."""
    dec = SET["receiver"]["decimation"]; D = int(round(FS / dec["fs_out_hz"]))
    h = firwin(dec["numtaps"], dec["cutoff_hz"], window=("kaiser", dec["kaiser_beta"]), fs=FS); M = (h.size - 1) // 2
    sls = [rec.slc(lo, hi) for lo, hi in R["test"]]; i0, i1 = sls[0].start, sls[-1].stop; n = s_row.shape[0]
    a0, a1 = max(0, i0 - M), min(n, i1 + M)
    x = np.pad(np.asarray(s_row[a0:a1], float), (M - (i0 - a0), M - (a1 - i1)), mode="reflect")
    y = np.convolve(x, h, mode="valid")[::D]                                                   # y[k] at sample i0 + k D
    def cut(sl):
        if (sl.start - i0) % D or (sl.stop - sl.start) % D:
            raise ValueError("window not aligned with the decimation grid")
        return y[(sl.start - i0) // D:(sl.start - i0) // D + (sl.stop - sl.start) // D]
    sw = [cut(sl) for sl in sls]; sl_long = cut(rec.slc(*R["continuous"])) if R["continuous"] else None
    t0s = [rec.t[sl.start] - rec.t[i0] for sl in sls]
    return sw, sl_long, t0s


def observe(s_windows, s_long, t0s, kstar, fs=FS):
    """Observed receiver statistics at the locked bin kstar (no calibration); windows sampled at fs."""
    K = len(s_windows); n = len(s_windows[0]); w = hann(n)
    P = np.mean([psd_one(x, w, fs) for x in s_windows], 0)[None, :]
    kin = fit_bins(kstar); lnin = np.log(kin * DF); Pin = P[:, kin]
    th, nll = whittle_fit(Bend, Pin, lnin, [Bend.init(Pin, lnin)] + Bend.fixed_starts(Pin)); th = th[0]
    tq, _ = whittle_fit(Quad, Pin, lnin, [Quad.init(Pin, lnin, K)]); tq = tq[0]
    Mb = block_matrix(kin)
    E, matched, T, Q = receiver_stats(P, th[None], kstar, Mb); E, matched, T, Q = float(E[0]), bool(matched[0]), float(T[0]), float(Q[0])
    kt = np.arange(kstar - TOL, kstar + TOL + 1)
    E_alt = float(P[0, kt].sum() / np.exp(Quad.logS(tq[None], np.log(kt * DF)))[0].sum())
    lm = np.nonzero((P[0, 1:K_HI] > P[0, :K_HI - 1]) & (P[0, 1:K_HI] >= P[0, 2:K_HI + 1]))[0] + 1
    near = int(lm[np.argmin(np.abs(lm - kstar))])
    band = np.arange(int(np.ceil(0.01 / DF)), int(np.floor(0.1 / DF)) + 1)
    S_band = np.exp(Bend.logS(th[None], np.log(np.arange(band[0] - TOL, band[-1] + TOL + 1) * DF)))[0]
    E_band = np.array([P[0, k - TOL:k + TOL + 1].sum() / S_band[k - band[0]:k - band[0] + 2 * TOL + 1].sum() for k in band])
    R_fit = P[0, kin] / np.exp(Bend.logS(th[None], lnin))[0]
    q999 = stats.chi2.ppf(0.999, 2 * K) / (2 * K)
    tap = Tapers(n, 1.0 / fs); grid = line_grid(kstar); Mk = tap.kernel(grid)
    Xw = np.stack([x - x.mean() for x in s_windows], 0)[None]
    Fg, mu = tap.joint_F(Xw, Mk, grid.size); jF = int(np.argmax(Fg[0]))
    obs = dict(E=E, T=T, Q=Q, F=float(Fg[0, jF]))
    out = dict(kstar=kstar, f_star_hz=kstar * DF, n_test_windows=K, E=E, E_alt=E_alt, E_alt_over_E=E_alt / E, matched=matched,
               nearest_max_bin=near, nearest_max_hz=near * DF, nearest_max_offset_bins=near - kstar, nearest_max_offset_mhz=(near - kstar) * DF * 1e3,
               spectral_rank=float(np.mean(E_band < E)), Q=Q, tail_frac_q999=float(np.mean(R_fit > q999)),
               continuum_bend=dict(lnA=th[0], ln_fb=th[1], alpha=th[2], lnW=th[3]), continuum_quad=dict(c0=tq[0], c1=tq[1], c2=tq[2]),
               F_max=obs["F"], f_F_hz=float(grid[jF]), fwhm_short_mhz=(fwhm(P[0], near, DF) * 1e3 if matched else np.nan))
    if s_long is not None:
        wL = hann(s_long.size); PL = psd_one(s_long, wL, fs)[None, :]; dfL = fs / s_long.size
        G, f_L, jL = long_stats(PL, dfL, P, kstar, None); f_L = float(f_L[0])
        e = tap.mu_at(Xw, np.array([f_L]))[0]; ph = np.angle(e) - 2 * np.pi * f_L * np.asarray(t0s)
        obs.update(G=float(G[0]), R=float(np.abs(np.mean(np.exp(1j * ph)))))
        out.update(f_L_hz=f_L, G=obs["G"], R=obs["R"], fwhm_long_mhz=fwhm(PL[0], int(jL[0]), dfL) * 1e3,
                   peak_long_over_continuum=float(PL[0, int(jL[0])] / np.exp(Bend.logS(th[None], np.log(np.array([max(f_L, 1e-4)]))))[0, 0]))
    sp = dict(P=P[0, :K_HI + 1], S=np.exp(Bend.logS(th[None], np.log(np.arange(1, K_HI + 1) * DF)))[0])
    if s_long is not None:
        sp["PL"] = PL[0, :int(K_HI * s_long.size / n) + 1]
    return out, obs, th, K, E_alt, E, matched, sp


def score_case(sset, s_windows, s_long, t0s, kstar, rng, d_min, d_max, sequential=True, keep_spectra=False, fs=FS):
    """Score one parcel and initialization at the locked bin kstar: observed statistics, then colored-null calibration."""
    out, obs, th, K, E_alt, E, matched, sp = observe(s_windows, s_long, t0s, kstar, fs)
    cal = calibrate(sset, kstar, th, K, obs, rng, d_min, d_max, sequential)
    pr = cal["p"]; ad = SET["adequacy"]
    adequate = bool(pr["Q"] >= ad["p_min"] and abs(np.log(E_alt / E)) <= np.log(ad["alt_ratio_max"]))
    out.update(n_draws=cal["n_draws"], p_excess=pr["E"], p_peak=(pr["T"] if matched else 1.0), p_line=pr["F"], p_fit=pr["Q"],
               p_gain=pr.get("G", np.nan), p_phase=pr.get("R", np.nan), adequate=adequate, null_median=cal["null_median"], null_q95=cal["null_q95"],
               fit_param_sd_boot=cal["fit_param_sd_boot"])
    if keep_spectra:
        out.update({"_" + k: v for k, v in sp.items()})
    return out


# ------------------------------------------------------------------------------------------------------- commands
def outdir(*p):
    d = os.path.join(HERE, *p); os.makedirs(d, exist_ok=True); return d


def cmd_verify(sset):
    """Digests, timestamps, demodulation center, quality and a consistency check against archived carrier diagnostics."""
    R = SET["records"][sset]; out = []
    for j in range(len(R["ids"])):
        rec = Record(sset, j); res = json.load(open(rec.result_path)); case = json.load(open(rec.case_path))
        dk = R["result_demod_key"]; arch = np.load(rec.record_path)
        d = dict(id=rec.id, ic=rec.ic, demod_file=os.path.relpath(rec.demod_path, ROOT), record_file=os.path.relpath(rec.record_path, ROOT),
                 result_file=os.path.relpath(rec.result_path, ROOT), result_sha256=sha256(rec.result_path), case_sha256=sha256(rec.case_path))
        d["demod_sha256"] = sha256(rec.demod_path); d["demod_sha256_expected"] = res[dk]["sha256"]
        d["record_sha256"] = sha256(rec.record_path); d["record_sha256_expected"] = res["npz_sha256"]
        if dk == "diagnostic_export":
            d["record_sha256_expected_by_export"] = res[dk]["record_npz_sha256"]
        d["digests_match"] = bool(d["demod_sha256"] == d["demod_sha256_expected"] and d["record_sha256"] == d["record_sha256_expected"]
                                  and d.get("record_sha256_expected_by_export", d["record_sha256"]) == d["record_sha256"])
        d["status_ok"] = res["status"] == "ok"
        d["witnesses_all_true"] = bool(all(res["witnesses"].values())) if "witnesses" in res else None
        d["negative_delivered_total"] = res["negative_delivered_rate_samples"]["total"]
        d["case_demod_f0_hz"] = case["demod"]["f0_hz"]; d["center_ok"] = case["demod"]["f0_hz"] == SET["signal"]["f0_hz"]
        dt = np.diff(rec.t); d["t_first"] = float(rec.t[0]); d["t_last"] = float(rec.t[-1]); d["n_samples"] = int(rec.t.size)
        d["dt_max_dev"] = float(np.max(np.abs(dt - 1.0 / FS))); d["timestamps_ok"] = d["dt_max_dev"] < SET["signal"]["dt_tolerance_s"] * 1e3
        wins = R["train"] + R["test"]; d["window_samples"] = [rec.slc(lo, hi).stop - rec.slc(lo, hi).start for lo, hi in wins]
        if R["continuous"]:
            sl = rec.slc(*R["continuous"]); d["continuous_samples"] = sl.stop - sl.start
        # consistency of the demodulated carriers with the archived diagnostics (beat_fa, beat_fc: f0 + mean phase slope)
        a = rec.arr("a"); c = rec.arr("c"); diag = case["carrier"]["diag_windows_abs"] if "carrier" in case else case["demod"]["diag_windows_abs"]
        errs = []; dev_center = []
        for w, (lo, hi) in enumerate(R["train"]):
            wi = [tuple(x) for x in diag].index((lo, hi)); sl = rec.slc(lo, hi)
            for i in range(a.shape[0]):
                fa = SET["signal"]["f0_hz"] + np.mean(np.diff(np.unwrap(np.angle(a[i, sl])))) * FS / (2 * np.pi)
                fc = SET["signal"]["f0_hz"] + np.mean(np.diff(np.unwrap(np.angle(c[i, sl])))) * FS / (2 * np.pi)
                errs.append(max(abs(fa - arch["beat_fa"][wi, i]), abs(fc - arch["beat_fc"][wi, i])))
                if "car_f" in arch.files and arch["car_f_status"][wi, i] == 0:
                    dev_center.append(fa - arch["car_f"][wi, i])
                elif "f_cross" in arch.files and arch["carrier_status"][wi, i] == 0:
                    dev_center.append(fa - arch["f_cross"][wi, i])
        d["carrier_frequency_vs_archive_max_abs_hz"] = float(np.max(errs))
        d["center_check_mean_phase_speed_minus_production_carrier_hz"] = dict(median=float(np.median(dev_center)), iqr=np.percentile(dev_center, [25, 75]).tolist(), n=len(dev_center),
                                                                             note="production carrier frequency from the undemodulated rate (car_f or f_cross, status 0); demodulated mean phase speed + 40.8 Hz")
        d["physical_ok_parcels"] = int(arch["physical_ok"].sum()); d["parcels_with_negative_delivered"] = int(np.sum(arch["nnegdeliv_total"] > 0))
        d["record_ok"] = bool(d["digests_match"] and d["status_ok"] and d["center_ok"] and d["timestamps_ok"] and d["negative_delivered_total"] == 0
                              and (d["witnesses_all_true"] in (None, True)) and all(n_ == NWIN for n_ in d["window_samples"]))
        out.append(d); print(rec.id, "record_ok", d["record_ok"], "carrier diag max err %.2e" % d["carrier_frequency_vs_archive_max_abs_hz"], flush=True)
    jdump(dict(set=sset, records=out), os.path.join(outdir(sset), "verify.json"))


def cmd_nominate(sset):
    """Nomination from the complex carriers only; the rate channel s is not opened."""
    R = SET["records"][sset]; lab = labels(); out = []; K = len(R["train"]); w = hann(NWIN)
    ver = json.load(open(os.path.join(HERE, sset, "verify.json")))["records"]
    for j in range(len(R["ids"])):
        rec = Record(sset, j); a = rec.arr("a"); c = rec.arr("c"); arch = np.load(rec.record_path)
        sls = [rec.slc(lo, hi) for lo, hi in R["train"]]
        for i in range(a.shape[0]):
            row = dict(set=sset, record=rec.id, ic=rec.ic, parcel=i, label=lab[i])
            A = [np.asarray(a[i, sl]) for sl in sls]; C = [np.asarray(c[i, sl]) for sl in sls]
            excl = []
            if not ver[j]["record_ok"]: excl.append("record_check_failed")
            if not arch["physical_ok"][i]: excl.append("physical_ok_false")
            if arch["nnegdeliv_total"][i] > 0: excl.append("negative_delivered")
            if not all(np.all(np.isfinite(x)) for x in A + C): excl.append("nonfinite_carrier")
            if any(np.mean(np.abs(x) ** 2) == 0 for x in A + C): excl.append("zero_carrier_power")
            row["carrier_power_local"] = float(np.mean([0.5 * np.mean(np.abs(x) ** 2) for x in A]))
            row["carrier_power_incoming"] = float(np.mean([0.5 * np.mean(np.abs(x) ** 2) for x in C]))
            if excl:
                row.update(primary=dict(status="excluded", reasons=excl), secondary=dict(status="excluded", reasons=excl)); out.append(row); continue
            Pa_w = [psd_two(x, w) for x in A]; Pc_w = [psd_two(x, w) for x in C]
            Pa = np.mean(Pa_w, 0); Pc = np.mean(Pc_w, 0)
            Pp = np.mean([psd_two(x * np.conj(y) - np.mean(x * np.conj(y)), w) for x, y in zip(A, C)], 0)
            row["primary"] = nominate(Pa, Pc, K, True, Pa_w, Pc_w, Pp)
            row["secondary"] = nominate(Pa, Pc, K, False, Pa_w, Pc_w, Pp)
            out.append(row)
        print(rec.id, "nominated:", sum(r["primary"]["status"] == "nominated" for r in out if r["record"] == rec.id), "of", a.shape[0], flush=True)
    jdump(dict(set=sset, tau_db=10 * np.log10(tau(K)[0]), pfa=tau(K)[1], K_train=K, rows=out), os.path.join(outdir(sset), "nominations.json"))


def _score_worker(args):
    sset, j, i, kstar, analysis, d_min, d_max, sequential, keep = args
    rec = Record(sset, j); s = rec.arr("s"); R = SET["records"][sset]
    if not all(np.all(np.isfinite(np.asarray(s[i, rec.slc(lo, hi)]))) for lo, hi in R["test"]):
        return (j, i, analysis, dict(status="excluded", reasons=["nonfinite_rate"]))
    sw, s_long, t0s = lowpass_decimate(s[i], rec, R)
    rng = np.random.default_rng([SET["calibration"]["seed"], rec.ic, i, analysis])
    t1 = time.time(); r = score_case(sset, sw, s_long, t0s, kstar, rng, d_min, d_max, sequential, keep, SET["receiver"]["decimation"]["fs_out_hz"])
    r["seconds"] = time.time() - t1
    return (j, i, analysis, r)


def cmd_score(sset, workers=4):
    from multiprocessing import Pool
    nom = json.load(open(os.path.join(HERE, sset, "nominations.json")))["rows"]; R = SET["records"][sset]; cal = SET["calibration"]
    jobs = []
    for row in nom:
        j = R["ids"].index(row["record"]); i = row["parcel"]
        if row["primary"]["status"] == "nominated":
            jobs.append((sset, j, i, row["primary"]["kstar"], 0, cal["D_min"], cal["D_max"], True, True))
        if row["secondary"]["status"] == "nominated":
            jobs.append((sset, j, i, row["secondary"]["kstar"], 1, SET["secondary_nomination"]["draws"], SET["secondary_nomination"]["draws"], False, True))
    jobs.sort(key=lambda a: (a[4], a[1], a[2]))
    spectra = {}; res = {}; t0 = time.time()
    log = open(os.path.join(HERE, sset, "score_log.txt"), "a")
    with Pool(workers) as pool:
        for n, (j, i, an, r) in enumerate(pool.imap_unordered(_score_worker, jobs, chunksize=1)):
            sp = {k: r.pop(k) for k in list(r) if k.startswith("_")}
            for k, v in sp.items():
                spectra[f"ic{R['ics'][j]}_p{i:02d}_{'pri' if an == 0 else 'sec'}_{k[1:]}"] = v
            res[f"{j}:{i}:{an}"] = r
            msg = f"{n + 1}/{len(jobs)} ic{R['ics'][j]} p{i} {'pri' if an == 0 else 'sec'} E={r.get('E', np.nan):.3g} p_peak={r.get('p_peak', np.nan):.3g} p_line={r.get('p_line', np.nan):.3g} draws={r.get('n_draws')} {time.time() - t0:.0f}s"
            print(msg, flush=True); log.write(msg + "\n"); log.flush()
    np.savez_compressed(os.path.join(HERE, sset, "spectra.npz"), **spectra)
    rows = []
    for row in nom:
        j = R["ids"].index(row["record"]); i = row["parcel"]; o = dict(row)
        o["primary_score"] = res.get(f"{j}:{i}:0"); o["secondary_score"] = res.get(f"{j}:{i}:1"); rows.append(o)
    jdump(dict(set=sset, settings_sha256=sha256(SETTINGS_PATH), code_sha256=sha256(os.path.abspath(__file__)), rows=rows), os.path.join(HERE, sset, "scores.json"))


def cmd_scale(sset):
    """Rate-channel 0.01-0.1-Hz power (production convention) against archived beat_iso_s and production bandpow."""
    R = SET["records"][sset]; out = []
    for j in range(len(R["ids"])):
        rec = Record(sset, j); s = rec.arr("s"); arch = np.load(rec.record_path); case = json.load(open(rec.case_path))
        diag = [tuple(x) for x in (case["carrier"]["diag_windows_abs"] if "carrier" in case else case["demod"]["diag_windows_abs"])]
        ratio_prod = []; ratio_iso = []
        for w, (lo, hi) in enumerate(diag):
            sl = rec.slc(lo, hi); x = np.asarray(s[:, sl], float); x = x - x.mean(1, keepdims=True); n = x.shape[1]; win = np.hanning(n)
            Y = np.fft.rfft(x * win, axis=1); f = np.fft.rfftfreq(n, 1 / FS); sc = 2.0 / (np.sum(win ** 2) * n); sel = (f >= 0.01) & (f < 0.1)
            iso = sc * np.sum(np.abs(Y[:, sel]) ** 2, 1)                               # variance units, as r1_q2._band_sums
            ratio_prod.append(iso / arch["bandpow"][w, 0, 1]); ratio_iso.append(iso / arch["beat_iso_s"][w])
        rp = np.array(ratio_prod); ri = np.array(ratio_iso)
        out.append(dict(id=rec.id, ic=rec.ic, windows=[list(x) for x in diag],
                        rate_channel_over_production_rate_iso=dict(median=float(np.median(rp)), min=float(rp.min()), max=float(rp.max()), per_window_median=np.median(rp, 1).tolist()),
                        rate_channel_over_archived_beat_iso_s=dict(max_abs_dev=float(np.max(np.abs(ri - 1))))))
        print(rec.id, out[-1]["rate_channel_over_production_rate_iso"]["median"], out[-1]["rate_channel_over_archived_beat_iso_s"], flush=True)
    jdump(dict(set=sset, note="rate-channel ISO power: Hann (numpy symmetric, as r1_q2._hann_fft) periodogram of s over each guarded 996-s diagnostic window, one-sided sum over 0.01 <= f < 0.1 Hz; production: archived bandpow[w, rate, 0.01-0.1] from the 5-Hz filtered rate over the full 1000-s window", rows=out),
          os.path.join(outdir(sset), "scale.json"))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "verify": cmd_verify(sys.argv[2])
    elif cmd == "nominate": cmd_nominate(sys.argv[2])
    elif cmd == "score": cmd_score(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4)
    elif cmd == "scale": cmd_scale(sys.argv[2])
    elif cmd == "checks":
        import checks; checks.main()
    elif cmd == "summarize":
        import summarize; summarize.main()
    elif cmd == "figure":
        import figure; figure.main()
    else:
        raise SystemExit(__doc__)
