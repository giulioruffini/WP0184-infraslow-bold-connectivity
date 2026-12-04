"""Figures and the component-spectrum table for TN0486 R0, made only from the saved R0 tables.

    python3 r0_plots.py        # system python with matplotlib (the TN0486 venv has none)
"""
import json, os, resource, time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

t0, c0 = time.perf_counter(), time.process_time()
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "notes", "2026-10-17_klaus_campaign_review", "R0")
P = lambda f: os.path.join(OUT, f)
for f in ("component_spectrum.png", "component_spectrum_table.csv", "family_input_frequency.png", "family_coefficients.png", "plot_costs.json"):
    if os.path.exists(P(f)):
        raise SystemExit(f"refusing to overwrite {f}")
obs = json.load(open(P("t01_observation.json")))
atlas = json.load(open(P("family_atlas.json")))

# component band covariance (0.01-0.1 Hz, W1) for the regular synthetic nodes
rows = []
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
for ax, level in zip(axs, ("drive", "bold")):
    for i in range(4):
        s = obs["spectra"][f"{level}|node{i}|W1"]
        names, C = s["components"], np.array(s["band_cov"])
        auto = np.diag(C); cross = C.sum() - auto.sum()
        for a, v in zip(names, auto):
            rows.append((level, i, f"auto:{a}", v / s["P_full"]))
        for x in range(len(names)):
            for y in range(x + 1, len(names)):
                rows.append((level, i, f"cross:{names[x]}x{names[y]}", 2 * C[x, y] / s["P_full"]))
        rows.append((level, i, "P_full", s["P_full"]))
        bottom = 0
        for a, v in zip(names, auto):
            ax.bar(i, v / s["P_full"], bottom=bottom, color={"local": "C0", "direct": "C1", "long_range": "C2", "tonic_transient": "C7"}[a],
                   label=a if i == 0 else None)
            bottom += v / s["P_full"]
        ax.bar(i + 0.3, cross / s["P_full"], width=0.25, color="k", label="sum of cross terms" if i == 0 else None)
    ax.axhline(1, color="0.5", lw=0.6); ax.set_xticks(range(4)); ax.set_xlabel("synthetic node")
    ax.set_title(f"{level}: band power / full (W1, 0.01-0.1 Hz)", fontsize=9)
axs[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(P("component_spectrum.png"), dpi=150); plt.close(fig)
with open(P("component_spectrum_table.csv"), "w") as fh:
    fh.write("level,node,term,value\n")
    for r in rows:
        fh.write(f"{r[0]},{r[1]},{r[2]},{r[3]!r}\n")

R = [r for r in atlas["rows"] if "failed" not in r]
I = np.array([r["input"] for r in R]); mu = np.array([r["mu_per_s"] for r in R])
f_lin = np.array([r["frequency_linear_hz"] for r in R])
pred = [(r["input"], r["cubic_sl_prediction"]["frequency_hz"]) for r in R if r["cubic_sl_prediction"]]
lab = [r for r in R if r["label"] != "grid"]
fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
axs[0].plot(I, mu, "-", color="C0"); axs[0].plot([r["input"] for r in lab], [r["mu_per_s"] for r in lab], "o", color="C3", ms=4)
axs[0].axhline(0, color="0.5", lw=0.6); axs[0].set_xlabel("external input I (1/s)"); axs[0].set_ylabel("Re lambda (1/s), accelerated")
axs[1].plot(I, f_lin, "-", color="C0", label="Im lambda / 2 pi (equilibrium)")
axs[1].plot(*zip(*pred), "s", color="C1", ms=4, label="cubic-SL cycle prediction (not measured)")
axs[1].axhline(40, color="0.5", lw=0.6); axs[1].set_xlabel("external input I (1/s)"); axs[1].set_ylabel("Hz"); axs[1].legend(fontsize=7)
fig.tight_layout(); fig.savefig(P("family_input_frequency.png"), dpi=150); plt.close(fig)

fig, axs = plt.subplots(1, 3, figsize=(11, 3.2))
axs[0].plot(I, [r["r_star"] for r in R]); axs[0].set_title("r* (1/s)", fontsize=9)
axs[1].plot(I, [r["kappa"] for r in R], label="kappa"); axs[1].plot(I, [abs(complex(*r["g20"])) for r in R], label="|g20|")
axs[1].plot(I, [abs(complex(*r["g1"])) for r in R], label="|g1|"); axs[1].set_yscale("log"); axs[1].legend(fontsize=7)
axs[1].set_title("rate coefficients (continued q, a, R; frozen h11, h20)", fontsize=8)
axs[2].plot(I, [r["d_lambda_dI"][0] for r in R], label="Re d lambda/dI"); axs[2].plot(I, [r["d_lambda_dI"][1] for r in R], label="Im d lambda/dI")
axs[2].plot(I, [abs(complex(*r["projected_input_gain"])) / 1e3 for r in R], label="|p^H k b| / 1e3"); axs[2].legend(fontsize=7)
for ax in axs:
    ax.axvline(atlas["meta"]["I_H"], color="0.6", lw=0.6); ax.set_xlabel("I (1/s)")
fig.tight_layout(); fig.savefig(P("family_coefficients.png"), dpi=150); plt.close(fig)

json.dump(dict(wall_s=time.perf_counter() - t0, cpu_s=time.process_time() - c0,
               peak_rss_MB=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 / 1024), open(P("plot_costs.json"), "w"), indent=1)
