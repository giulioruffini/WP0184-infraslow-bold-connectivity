"""Q7 preflight, part 2: the stochastic Heun discretization of the analog high-pass state (q7_highpass_preflight.py,
run 2) leaks band power above the analog attenuation (PSD relative error 519 at 0.01 Hz, 0.40 at 0.0316 Hz, 0.011 at
0.1 Hz). This checks a candidate construction that keeps the high-pass zeros exact: filter the step-average white
forcing xi_k = dW_k / dt with the digital 4th-order Butterworth high-pass (bilinear transform, numerator (1 - z^-1)^4),
u_k = sigma Hd(xi)_k, and feed w_k = u_k dt to the linear arm's Heun update and d u_k to the direct drive term.
Compares the discrete band PSD of the drive with the analog prediction at both integration steps (10 and 5 us).

    ../.venv/bin/python q7_digital_check.py <out.json>
"""
import json, os, resource, sys, time
import numpy as np
import scipy.signal as ss
import q7_highpass_preflight as q7
from network82_auto import sha


def digital_hp(fc, dt):
    return ss.butter(4, fc, btype="high", fs=1 / dt, output="zpk")


def Hd(f, zpk, dt):
    z, p, k = zpk; zf = np.exp(2j * np.pi * f * dt)
    return k * np.prod(zf - z) / np.prod(zf - p)


def discrete_psd(S, f, fc, dt):
    """2 |G_d|^2, G_d = [Cdrive (zI - My)^-1 (I + J dt / 2) Lhat dt + d I] sigma Hd(z) for the step-average forcing."""
    J = S["J"]; I = np.eye(J.shape[0]); Jd = J * dt
    My = I + Jd + Jd @ Jd / 2; Ny = (I + Jd / 2) @ S["Lhat"] * dt
    zpk = digital_hp(fc, dt) if fc else None; out = []
    for fi in f:
        zf = np.exp(2j * np.pi * fi * dt)
        G = S["Cdrive"] @ np.linalg.solve(zf * I - My, Ny) + S["d"] * np.eye(S["N"])
        h = Hd(fi, zpk, dt) if zpk else 1.0
        out.append(2 * np.sum(np.abs(G * S["sigma"] * h) ** 2, 1))
    return np.array(out)


def main(path):
    if os.path.exists(path):
        raise SystemExit("refusing to overwrite")
    t0 = time.time(); S = q7.setup(); fchk = np.array([0.01, 0.0316, 0.1, 1.0, 32.0]); fb = np.geomspace(0.01, 0.1, q7.NF)
    out = dict(construction="digital Butterworth high-pass on the step-average forcing; exact zeros at z = 1", checks={})
    for fc in (1.0, 2.0, None):
        lab = f"{fc:g}Hz" if fc else "unfiltered"
        ana = np.array([q7.transfer(S, np.array([x]), q7.butter_hp(fc) if fc else None)["drive"][0] for x in fchk])
        anab = q7.band_int(fb, q7.transfer(S, fb, q7.butter_hp(fc) if fc else None)["drive"])
        o = {}
        for dt in (1e-5, 5e-6):
            dis = discrete_psd(S, fchk, fc, dt); disb = q7.band_int(fb, discrete_psd(S, fb, fc, dt))
            o[f"dt{dt:g}"] = dict(psd_rel_err_vs_analog={f"{x:g}": float(np.max(np.abs(dis[k] - ana[k]) / ana[k])) for k, x in enumerate(fchk)},
                                  band_power_rel_err_vs_analog_max=float(np.max(np.abs(disb - anab) / anab)), band_power_median=float(np.median(disb)))
        o["dt_pair_band_power_rel_diff_max"] = float(np.max(np.abs(q7.band_int(fb, discrete_psd(S, fb, fc, 1e-5)) - q7.band_int(fb, discrete_psd(S, fb, fc, 5e-6))) / anab))
        out["checks"][lab] = o
    out["digital_filter_1Hz_dt1e-5_gain2"] = {f"{x:g}": float(abs(Hd(x, digital_hp(1.0, 1e-5), 1e-5)) ** 2) for x in fchk}
    out["usage"] = dict(wall_s=time.time() - t0, peak_rss_GB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9)
    out["source"] = dict(sha256=sha(os.path.abspath(__file__)), preflight_sha256=sha(q7.__file__))
    json.dump(out, open(path, "w"), indent=1); print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    main(sys.argv[1])
