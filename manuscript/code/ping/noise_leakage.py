"""Carrier leakage into the slow band: band variance of the zero-noise oscillatory PING rate (raw and
anti-alias filtered, Hann and boxcar), relative to the noisy filtered PING band variance of
refinement.json (2 sigma0, dt/2, 1 ms). Same half-open 100-s record as noise_refine.

    ../.venv/bin/python noise_leakage.py
"""
import json, os
import numpy as np
import noise_compare as nc


def main():
    ref = json.load(open(os.path.join(nc.OUT, "refinement.json")))
    res = {}
    for name in ("NMM1", "NMM2"):
        pt = nc.setup_point(name, "osc", 0.1)
        o = nc.run_pair(pt, 0.0, nc.DT[name], 100.0, 100.0, 1e-3, increments=lambda m: np.zeros(m))
        per_s = 1.0 / pt["ts"]
        noisy = ref["pairs"][f"{name}_osc"]["runs"]["dt_half"]["m1"]["band_var_hann_per_s2"]["PING"]
        out = dict(noisy_filtered_band_var_hann=noisy)
        for lab, y in (("raw", o["r"][:-1]), ("filtered", o["filtered"]["PING"][:-1])):
            for w in ("hann", "box"):
                v = nc.band_variance(y * per_s, 1e-3, window=w)
                out[f"zero_noise_{lab}_{w}"] = v; out[f"ratio_{lab}_{w}"] = v / noisy
        res[name] = out
        print(name, {k: "%.2e" % v for k, v in out.items() if k.startswith("ratio")})
    json.dump(res, open(os.path.join(nc.OUT, "leakage_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
