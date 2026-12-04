"""Actual-signal export from a fit record's scratch before retirement (Kaiti's ninth_queue.md, 48e4558): the same arrays as
r1_signal_export (bold_0p1s.npz, excerpts_native.npz) without importing the driver, so record_main can call it. The 0.1-s
BOLD grid is every 200th sample of the 0.5-ms linear_exact BOLD of the mean-normalized drive; the native excerpts are six
regions at 0.25 ms (raw rate) and 0.5 ms (filtered rate, drive, BOLD, noise). The coarsely subsampled filtered rate and
drive are not exported here (they alias; r1_signal_export documents that); nothing is reconstructed from band coefficients.
"""
import json, os
import numpy as np
import r1_core as rc, r1_observe as ro, r1_stage3 as s3

GRID_S = 0.1
EXCERPT_LABELS = ("L_precentral", "L_superiorfrontal", "R_lateraloccipital", "Lthal", "Rput", "Lhippo")
EXCERPT_RAW = (1000.0, 1002.0); EXCERPT_05 = (1000.0, 1030.0)


def export_signals(out_dir, c, net, p, G, m, noisy, maps, arrays):
    """Write bold_0p1s.npz, excerpts_native.npz and signals.json under out_dir from the scratch memmaps `maps` (r, raw, x)."""
    os.makedirs(out_dir, exist_ok=True); N = net["N"]; W = net["W"]; labels = list(net["labels"])
    R = np.asarray(maps["r"]); xi = np.asarray(maps["x"]) if noisy else None
    X = ro.drive(R, p, W, G, m, xi=xi)
    t05 = ro.times(R.shape[1], rc.STORE_R); norm_mask = ro.mask(t05, *c["norm"])
    per = rc.steps(GRID_S, rc.STORE_R); idx = np.arange(per - 1, R.shape[1], per); t_out = t05[idx]
    if not np.allclose(t_out, GRID_S * np.arange(1, idx.size + 1), rtol=0, atol=1e-9) or idx.size != rc.steps(c["T"], GRID_S):
        raise RuntimeError("the 0.1-s grid does not land on the 0.5-ms samples")
    ex = [labels.index(l) for l in EXCERPT_LABELS]; m05 = ro.mask(t05, *EXCERPT_05)
    traw = ro.times(maps["raw"].shape[1], c["dt"]); mraw = ro.mask(traw, *EXCERPT_RAW)
    B = np.full((N, idx.size), np.nan); mu = np.zeros(N); status = np.zeros(N, np.int64); Bex = np.full((len(ex), int(m05.sum())), np.nan)
    for i in range(N):
        bi, mu_i = ro.bold(X[i], norm_mask, rc.STORE_R); mu[i] = mu_i
        if bi is None:
            status[i] = s3.STATUS["unassessed"]; continue
        B[i] = bi[idx]
        if i in ex:
            Bex[ex.index(i)] = bi[m05]
    ok = status == s3.STATUS["pass"]
    checks = dict(bold_mu_equals_archive=bool(np.array_equal(mu[ok], np.asarray(arrays["bold_mu"])[ok])), bold_status_equals_archive=bool(np.array_equal(status, np.asarray(arrays["bold_status"]))),
                  n_unassessed_nodes=int(np.sum(~ok)), excerpt_nodes={l: int(i) for l, i in zip(EXCERPT_LABELS, ex)})
    sub = np.array(["_" not in l for l in labels]); lab = np.array(labels)
    np.savez(os.path.join(out_dir, "bold_0p1s.npz"), t_s=t_out, bold=B, bold_mu=mu, bold_status=status, labels=lab, subcortical=sub, windows=np.array(c["windows"], float), norm=np.array(c["norm"], float))
    raw = maps["raw"]
    exc = dict(nodes=np.array(ex, np.int64), labels=np.array(EXCERPT_LABELS), t_raw_s=traw[mraw], rate_raw=np.stack([np.asarray(raw[i])[mraw] for i in ex]),
               t05_s=t05[m05], rate_filtered=R[ex][:, m05], drive=X[ex][:, m05], bold=Bex)
    if noisy:
        exc["xi"] = xi[ex][:, m05]
    np.savez(os.path.join(out_dir, "excerpts_native.npz"), **exc)
    info = dict(case=c["id"], created=__import__("time").strftime("%Y-%m-%d %H:%M:%S %Z"), checks=checks,
                schema=dict(bold_0p1s="all 82 actual BOLD traces at t = 0.1 j s (every 200th sample of the 0.5-ms linear_exact BOLD of X / mu - 1, no further filtering); bold_mu the normalization mean over [100, 2100) s; bold_status 0 pass, 2 unassessed",
                            excerpts_native="six regions: raw unfiltered P2 rate at 0.25 ms over [1000, 1002) s; 5-Hz filtered rate, drive X = 270 r + p (+ xi) + G W (r - m) and BOLD at 0.5 ms over [1000, 1030) s; xi for noisy records",
                            not_exported="coarsely subsampled filtered rate and drive (they alias on a 0.1-s grid); inverse-Hann reconstructions (none computed)"))
    with open(os.path.join(out_dir, "signals.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    return checks
