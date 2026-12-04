"""Figure: held-out rate spectra with the predicted frequencies and fitted continua in three named cases, and the
all-parcel summary of both tests (strongest pair and multifrequency family). Caption printed on the same page."""
import json, os, sys, textwrap
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
import beat_test as bt

sys.path.insert(0, os.path.expanduser("~/.agents/skills/figcheck/scripts"))
STATUS = ["excluded", "indeterminate", "unresolved", "p > 0.05", "p ≤ 0.05", "p ≤ 0.001"]
COLORS = ["#3a3a3a", "#d9d9d9", "#d8b365", "#9ec9e8", "#0a4f8c", "#b3361f"]


def code(inf, p):
    if inf == "excluded": return 0
    if inf == "indeterminate": return 1
    if inf == "unresolved": return 2
    return 5 if p <= 0.001 else 4 if p <= 0.05 else 3


def nice(label):
    return label.replace("_", " ")


def training_family_bins(sset, ic, parcel):
    """Return distinct in-band grid centers of the carrier differences in this example."""
    record_index = bt.SET["records"][sset]["ics"].index(ic)
    record = bt.Record(sset, record_index)
    windows = [record.slc(lo, hi) for lo, hi in record.train]
    taper = bt.hann(bt.NWIN)
    frequencies = []
    for name in ("a", "c"):
        trace = record.arr(name)[parcel]
        mean_psd = np.mean([bt.psd_two(trace[sl], taper) for sl in windows], axis=0)
        frequencies.append(bt.detect(mean_psd, bt.F2, len(windows))["f"])
    differences = np.abs(frequencies[0][:, None] - frequencies[1][None, :])
    lo, hi = bt.SET["nomination"]["beat_band_hz"]
    selected = differences[(differences >= lo - 1e-12) & (differences <= hi + 1e-12)]
    bins = np.unique(np.rint(selected / bt.DF).astype(int))
    return bins[(bins * bt.DF >= lo) & (bins * bt.DF <= hi)], len(selected)


def main(sset="val"):
    plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 6.8,
                         "axes.spines.top": False, "axes.spines.right": False, "font.family": "sans-serif"})
    pc = json.load(open(os.path.join(bt.HERE, sset, "per_case.json"))); mf = {(r["parcel"], r["ic"]): r for r in json.load(open(os.path.join(bt.HERE, sset, "mf_per_case.json")))}
    sp = np.load(os.path.join(bt.HERE, sset, "spectra.npz")); msp = np.load(os.path.join(bt.HERE, sset, "mf_spectra.npz"))
    ics = bt.SET["records"][sset]["ics"]
    ass = sorted([r for r in pc if r["inference"] == "assessed"], key=lambda r: r["E"]); src = "primary"
    if len(ass) < 3:
        ass = sorted([r for r in pc if r["sec_adequate"]], key=lambda r: r["sec_E"]); src = "secondary"
    ex = [ass[-1], ass[len(ass) // 2], ass[0]] if len(ass) >= 3 else ass
    fig = plt.figure(figsize=(6.5, 10.6))
    gs = fig.add_gridspec(4, 3, height_ratios=[1.15, 0.85, 0.85, 1.0], hspace=0.78, wspace=0.45, left=0.09, right=0.985, top=0.957, bottom=0.30)
    f = np.arange(1, bt.K_HI + 1) * bt.DF
    for n, r in enumerate(ex):
        ax = fig.add_subplot(gs[0, n]); key = f"ic{r['ic']}_p{r['parcel']:02d}_{'pri' if src == 'primary' else 'sec'}"
        P = sp[key + "_P"]; S = sp[key + "_S"]; k = r["kstar"] if src == "primary" else r["sec_kstar"]
        ax.loglog(f, P[1:bt.K_HI + 1], color="0.55", lw=0.6, label="held-out rate")
        ax.loglog(f, S, color="#b3361f", lw=1.3, label="pair continuum (skirt omitted)")
        mk = f"ic{r['ic']}_p{r['parcel']:02d}_"
        if mk + "S2" in msp.files:
            ax.loglog(np.arange(bt.K_LO, bt.K_HI + 1) * bt.DF, msp[mk + "S2"], color="#1a9850", lw=1.0, ls="--", label="family fit (full range)")
            kk, pair_count = training_family_bins(sset, r["ic"], r["parcel"])
            case = mf[r["parcel"], r["ic"]]
            assert pair_count == case["family_size"] and len(kk) == case["family_bins_in_band"]
            ax.plot(kk * bt.DF, np.full(kk.size, .055), "|", color="#147c43", ms=6,
                    transform=ax.get_xaxis_transform(), zorder=5)
        ax.axvspan((k - bt.TOL - 0.5) * bt.DF, (k + bt.TOL + 0.5) * bt.DF, color="#0a4f8c", alpha=0.25, lw=0)
        ax.axvline(k * bt.DF, color="#0a4f8c", lw=0.8)
        ax.set_xlim(0.005, 0.2); ax.set_xlabel("frequency (Hz)")
        if n == 0: ax.set_ylabel("PSD of s (rate$^2$/Hz)")
        ax.set_title(f"({'abc'[n]}) {nice(r['label'])}\ninit. {r['ic']}, E = {r['E'] if src == 'primary' else r['sec_E']:.2f}", loc="left", fontsize=7)
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    fig.legend(handles=[
        Line2D([], [], color="0.55", label="Held-out rate"),
        Line2D([], [], color="#b3361f", label="Pair fit, target bins omitted"),
        Line2D([], [], color="#1a9850", linestyle="--", label="Family fit, full range (under review)"),
    ], loc="upper center", bbox_to_anchor=(.52,.796), ncol=3, frameon=False, fontsize=6.7)
    # status heatmaps
    for row, (name, getter) in enumerate((("strongest pair: matched peak", lambda r: code(r["inference"], r["p_peak"] if r["p_peak"] is not None else 1)),
                                          ("multifrequency family (numerical review)", lambda r: code(mf[(r["parcel"], r["ic"])]["inference"], mf[(r["parcel"], r["ic"])].get("p_family", 1) or 1)))):
        ax = fig.add_subplot(gs[1 + row, :]); M = np.zeros((len(ics), 82))
        for r in pc:
            M[ics.index(r["ic"]), r["parcel"]] = getter(r)
        ax.imshow(M, aspect="auto", cmap=ListedColormap(COLORS), norm=BoundaryNorm(np.arange(-0.5, 6), 6), interpolation="nearest")
        ax.set_yticks(range(len(ics))); ax.set_yticklabels([str(i) for i in ics], fontsize=6.2)
        ax.set_xticks([16.5, 50.5, 74.5]); ax.set_xticklabels(["left cortex (0\u201333)", "right cortex (34\u201367)", "subcortical (68\u201381)"], fontsize=6.8); ax.tick_params(axis="x", length=0)
        ax.axvline(33.5, color="w", lw=0.8); ax.axvline(67.5, color="w", lw=0.8)
        ax.set_ylabel("initialization", fontsize=6.8); ax.set_title(f"({'de'[row]}) {name}: status and nominal probability per parcel", loc="left")
        for sp_ in ("top", "right", "left", "bottom"): ax.spines[sp_].set_visible(False)
    fig.legend(handles=[Patch(color=c, label=s) for c, s in zip(COLORS, STATUS)], loc="upper center", bbox_to_anchor=(0.53, 0.478), ncol=6, frameon=False, fontsize=6.8, handlelength=1.2)
    # p-value distributions
    ax = fig.add_subplot(gs[3, 0:2])
    for lab, v, c in (("pair, matched peak", [r["p_peak"] for r in pc if r["inference"] == "assessed"], "#0a4f8c"),
                      ("pair, line (F test)", [r["p_line"] for r in pc if r["inference"] == "assessed"], "#e08214"),
                      ("family, under review", [m["p_family"] for m in mf.values() if m["inference"] == "assessed"], "#1a9850")):
        v = np.sort(np.array(v, float))
        if v.size:
            ax.loglog((np.arange(1, v.size + 1) - 0.5) / v.size, v, ".", ms=3, color=c, label=f"{lab} (n = {v.size})")
    ax.plot([1e-4, 1], [1e-4, 1], color="0.3", lw=0.8, ls=":")
    ax.set_xlabel("uniform reference quantile"); ax.set_ylabel("nominal probability")
    ax.set_title("(f) Seed-level spectral tests", loc="left"); ax.legend(loc="upper left", frameon=False, fontsize=6.5, markerscale=2)
    ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter()); ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax = fig.add_subplot(gs[3, 2])
    el = [m for m in mf.values() if m["eligibility"] == "eligible"]
    data = [[m["r2_conditional_full"] for m in el], [m["r2_conditional_finite_mode"] for m in el], [m["r2_family_forecast"] for m in el], [m["r2_pair_forecast"] for m in el]]
    for x, v in enumerate(data):
        v = np.array(v, float); ax.plot(x + np.random.default_rng(x).uniform(-0.18, 0.18, v.size), v, ".", ms=2.5, color="0.35")
        if v.size: ax.plot([x - 0.3, x + 0.3], [np.median(v)] * 2, color="#b3361f", lw=1.5)
    ax.axhline(0, color="0.5", lw=0.6); ax.set_xticks(range(4)); ax.set_xticklabels(["full", "finite", "family", "pair"], fontsize=6.8); ax.set_xlabel("predictor")
    ax.set_ylabel("held-out R$^2$, 0.01–0.1 Hz"); ax.set_title("(g) waveform", loc="left"); ax.set_ylim(max(-1.0, ax.get_ylim()[0]), 1.0)
    # Matplotlib includes log decade ticks beyond the visible axis limits.
    # Restrict the explicit major ticks to the values that the printed figure shows.
    for axes in fig.axes:
        for axis in (axes.xaxis, axes.yaxis):
            if axis.get_scale() == "log":
                lo, hi = sorted(axis.get_view_interval())
                ticks = [tick for tick in axis.get_majorticklocs() if lo <= tick <= hi]
                axis.set_major_locator(matplotlib.ticker.FixedLocator(ticks))
    cap = caption(sset, pc, mf, ex, src)
    fig.text(0.022, 0.012, "\n".join(textwrap.fill(p, 110) for p in cap.split("\n")), fontsize=7.1, va="bottom", ha="left", wrap=False)
    try:
        import overlap
        overlap.check(fig, placed_frac=1.0, name=f"beat_test_{sset}", min_pt=6.0, textwidth_in=6.5, check_clipping=True)
    except Exception as e:
        print("overlap check unavailable:", e)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(bt.HERE, f"figure_{sset}.{ext}"), dpi=300)
    open(os.path.join(bt.HERE, f"figure_{sset}_caption.md"), "w").write(cap + "\n")


def caption(sset, pc, mf, ex, src):
    n_init = len(bt.SET["records"][sset]["ics"]); win = "five 996-s held-out windows (6002–10998 s)" if sset == "val" else "one 996-s held-out window (2002–2998 s)"
    names = "; ".join(f"({'abc'[n]}) {nice(r['label'])}, initialization {r['ic']}" for n, r in enumerate(ex))
    eligible = [r for r in mf.values() if r["eligibility"] == "eligible"]
    return (f"Held-out firing-rate spectra and carrier predictions in the noise-free PING+ model. "
            f"{n_init} initializations, 82 parcels, {'validation' if sset == 'val' else 'development'}. "
            f"(a–c) Gray shows the low-pass rate spectrum used for the pair test over {win}. The blue line is the predicted pair bin "
            f"and shading marks its ±2-bin tolerance. Green ticks mark distinct in-band Fourier bins nearest to resolved training-carrier differences. "
            f"Red gives the pair-test continuum (bending spectrum plus white floor), fitted over 0.005–0.20 Hz with the pair bin and ±5 neighbors omitted. "
            f"The green dashed curve includes those bins. Both this full-rate family fit and its probability are under numerical review. Both curves were fitted to held-out rate spectra. "
            f"The examples have largest, median and smallest assessed {'pair' if src == 'primary' else 'secondary-pair'} excess ratio E. {names}.\n"
            f"(d, e) Parcel columns cover left cortex (0–33), right cortex (34–67) and subcortex (68–81). Rows are initializations. "
            f"Gray marks excluded or indeterminate cases. Tan marks an inadequate fit. The remaining colors show nominal seed probabilities "
            f"for the matched-peak test (d) and the frozen family statistic (e). The family statistic can include improvement of the nuisance continuum "
            f"when its fitted template gain is zero.\n"
            f"(f) Sorted probabilities among assessed cases. The dotted diagonal is a uniform reference. The tests share parcels and initializations. "
            f"(g) Descriptive waveform R² over held-out Hann Fourier bins in 0.01–0.1 Hz in all {len(eligible)} eligible cases. Full and finite use carriers observed during the test interval. "
            f"Family and pair forecast from training carriers. All four use gains fitted on training rates. Red bars give medians. Values below −1 are outside the axis.")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "val")
