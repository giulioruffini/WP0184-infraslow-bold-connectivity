"""Paper Figure 2: generation of PING+ infraslow (ISO) activity and the beating evidence, from audited saved results only (Kaiti's handoff
of October 23, base 0447e43). Panel A: receiver ISO power (regional median of the 0.01-0.1 Hz band power of the P2 rate) at the PING+ T13
point under native, high-pass (1 - L4), low-pass (L4) transmission and numerical isolation (notes/2026-10-22_klaus_comp and
notes/2026-10-22_klaus_iso). Panel B: incoming 25-60 Hz power of C and receiver ISO s for the native 40.8-Hz carrier notch against native
(notes/2026-10-22_klaus_natc) and the low-pass 40.3-Hz notch against its phase-matched all-pass control (notes/2026-10-22_klaus_beat).
Panel C: held-out temporal beat-prediction scores (fit window 1, score window 2): block N (two real coefficients per parcel) and Kaiti's
low-pass audit (one complex gain per parcel; notes/2026-10-22_kaiti_beating/results_audit.json). Points are per-IC and per-window values;
bars are ranges or interquartile ranges, never confidence intervals. Writes figure2.pdf, figure2.png, figure2_sources.json,
figure2_data.csv and caption.md next to this file."""
import csv, hashlib, json, os, sys
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); N = os.path.join(ROOT, "notes")
ICS = (1401, 1402); WINS = (1, 2)
SRC = dict(comp=os.path.join(N, "2026-10-22_klaus_comp", "report.json"), iso=os.path.join(N, "2026-10-22_klaus_iso", "report.json"), natc=os.path.join(N, "2026-10-22_klaus_natc", "report.json"),
           beat=os.path.join(N, "2026-10-22_klaus_beat", "report.json"), audit=os.path.join(N, "2026-10-22_kaiti_beating", "results_audit.json"))
RECORDS = dict(comp=("2026-10-22_klaus_comp", "s3b_q2c{arm}_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms", ("native", "hpass", "lpass")), iso=("2026-10-22_klaus_iso", "s3b_q2{arm}_a1_b-1.5_ell0_ic{ic}_dt0.25ms", ("isoref", "isomean")),
               natc=("2026-10-22_klaus_natc", "s3b_q2n{arm}_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms", ("native", "nnotch")), beat=("2026-10-22_klaus_beat", "s3b_q2b{arm}_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms", ("lbase", "lallp", "lnotch")))


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


D = {k: json.load(open(p)) for k, p in SRC.items()}; rows = []


def add(panel, group, arm, ic, w, quantity, value, units, source, note=""):
    rows.append(dict(panel=panel, group=group, arm=arm, ic=ic, window=w, quantity=quantity, value=value, units=units, source=source, note=note)); return value


# ---------------------------------------------------------------- panel A: receiver ISO power across transmission conditions ------------
A = {}
for arm in ("native", "hpass", "lpass"):
    A[arm] = [add("A", "complementary", arm, ic, w, "rate ISO power 0.01-0.1 Hz, regional median", D["comp"]["records"][f"{arm}_ic{ic}_w{w}"]["rate_slow_median"], "rate^2", "comp/report.json records") for ic in ICS for w in WINS]
A["native_T13"] = [add("A", "isolation block reference", "native", ic, w, "rate ISO power 0.01-0.1 Hz, regional median", D["iso"]["records"][f"native_ic{ic}"][w - 1]["rate_band_median"]["0.01-0.1"], "rate^2", "iso/report.json records",
                       "T13 native record; windows [400, 1400) and [1400, 2400) s") for ic in ICS for w in WINS]
A["isolated"] = [add("A", "isolation", arm, ic, w, "rate ISO power 0.01-0.1 Hz, regional median", D["iso"]["records"][f"{arm}_ic{ic}"][w - 1]["rate_band_median"]["0.01-0.1"], "rate^2", "iso/report.json records",
                     "numerical residual, not a resolved ISO power") for arm in ("isoref", "isomean") for ic in ICS for w in WINS]
A_ratio = {arm: [add("A", "complementary", arm, ic, w, "log10 regional ratio to native, median", D["comp"]["contrasts"][f"{arm}_vs_native_ic{ic}"][w - 1]["rate_slow"]["median"], "log10", "comp/report.json contrasts") for ic in ICS for w in WINS] for arm in ("hpass", "lpass")}

# ---------------------------------------------------------------- panel B: carrier notch contrasts -------------------------------------
B = {}
for blk, arms in (("natc", ("native", "nnotch")), ("beat", ("lallp", "lnotch"))):
    for arm in arms:
        B[blk, arm, "C"] = [add("B", blk, arm, ic, w, "incoming C power 25-60 Hz, regional median", D[blk]["rows"][f"{arm}_ic{ic}_w{w}"]["C_25_60"], "C^2", f"{blk}/report.json rows") for ic in ICS for w in WINS]
        B[blk, arm, "s"] = [add("B", blk, arm, ic, w, "receiver ISO s (demodulated rate, 0.01-0.1 Hz), regional median", D[blk]["rows"][f"{arm}_ic{ic}_w{w}"]["iso_s"], "rate^2", f"{blk}/report.json rows") for ic in ICS for w in WINS]
# regime qualifications (from the block reports' regime lines; values recorded in the source table)
Q = {}
for blk, arms, keys in (("natc", ("native", "nnotch"), ("carrier_median", "kuramoto_valid", "rate_rms")), ("beat", ("lallp", "lnotch"), ("carrier_median", "kuramoto_valid", "rate_rms"))):
    pass
# the natc/beat report.json rows carry pa (local carrier power); regime medians are quoted from report.md in the caption and recorded here
Q["natc"] = dict(local_carrier_log10_ratio_w1_ic1402=0.116, carrier_hz=(41.26, 40.22), kuramoto=(0.089, 0.119), rate_rms=(0.238, 0.275), source="natc/report.md regime lines, IC 1402")
Q["beat"] = dict(local_carrier_log10_ratio_w1_ic1402=6.3e-7, carrier_hz=(40.214, 40.213), kuramoto=(0.118, 0.119), rate_rms=(0.2757, 0.2757), source="beat/report.md regime lines, IC 1402")
for blk, (a0, a1) in (("natc", ("native", "nnotch")), ("beat", ("lallp", "lnotch"))):
    for ic in ICS:
        for w in WINS:
            add("B", blk, f"{a1} vs {a0}", ic, w, "local carrier power pa ratio (log10)", float(np.log10(D[blk]["rows"][f"{a1}_ic{ic}_w{w}"]["pa"] / D[blk]["rows"][f"{a0}_ic{ic}_w{w}"]["pa"])), "log10", f"{blk}/report.json rows pa")

# ---------------------------------------------------------------- panel C: held-out beat prediction ----------------------------------
C = {}
for arm in ("native", "nnotch"):
    for ic in ICS:
        h = D["natc"]["heldout"][f"{arm}_ic{ic}"]; C["natc", arm, ic] = (h["q1"], h["median"], h["q3"])
        add("C", "natc", arm, ic, "fit 1, score 2", "held-out beat prediction score, regional median [IQR]", [h["q1"], h["median"], h["q3"]], "score", "natc/report.json heldout", "two real coefficients per parcel")
for arm in ("lbase", "lallp", "lnotch"):
    for ic in ICS:
        h = D["audit"]["records"][f"{arm}_ic{ic}"]["heldout_beat_prediction_1_minus_relative_squared_error"]; C["beat", arm, ic] = tuple(h)
        add("C", "beat", arm, ic, "fit 1, score 2", "held-out beat prediction score, regional [q1, median, q3]", list(h), "score", "kaiti_beating/results_audit.json", "one complex gain per parcel (Kaiti's audit)")

# ---------------------------------------------------------------- figure ---------------------------------------------------------------
plt.rcParams.update({"font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5, "legend.fontsize": 8.5, "axes.titlesize": 9.5, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})
MM = 1 / 25.4; fig = plt.figure(figsize=(180 * MM, 98 * MM), dpi=300); gs = fig.add_gridspec(1, 3, width_ratios=[0.95, 1.45, 1.3], wspace=0.40, left=0.09, right=0.985, bottom=0.30, top=0.92)
axA, axB, axC = [fig.add_subplot(gs[0, i]) for i in range(3)]
COL = dict(native="#3a3a3a", hpass="#2a78d6", lpass="#1baf7a", isolated="#e87ba4", C="#6250d6", s="#eb6834", notch="#6250d6", control="#1baf7a")
MK = {1401: "o", 1402: "s"}                                                                                      # marker shape = IC; filled = window 1, hollow = window 2


def pts(ax, x, vals, color, marker_by_ic=True, jitter=0.0, size=16, alpha=1.0, logy=True):
    """Four per-IC/window points (1401 w1, 1401 w2, 1402 w1, 1402 w2) with a range bar."""
    v = np.asarray(vals, float); y = np.log10(v) if logy else v; ax.plot([x, x], [y.min(), y.max()], color=color, lw=0.9, alpha=alpha, zorder=2)
    for k, (ic, w) in enumerate([(ic, w) for ic in ICS for w in WINS]):
        ax.scatter(x + (k - 1.5) * jitter, y[k], s=size, marker=MK[ic], facecolor=(color if w == 1 else "white"), edgecolor=color, linewidth=0.8, alpha=alpha, zorder=3)


# A
xs = dict(native=0, hpass=1.35, lpass=2.7, isolated=4.05)
pts(axA, xs["native"], A["native"], COL["native"]); pts(axA, xs["hpass"], A["hpass"], COL["hpass"]); pts(axA, xs["lpass"], A["lpass"], COL["lpass"])
pts(axA, xs["native"] + 0.3, A["native_T13"], "#9a9a9a", size=10)
axA.axhspan(-29, -26.5, color="#f6e3ea", zorder=0); pts(axA, xs["isolated"], A["isolated"], COL["isolated"], size=12)
axA.text(4.6, -26.1, "numerical\nresidual", ha="right", va="bottom", fontsize=8.5, color=COL["isolated"])
axA.set_xticks(list(xs.values())); axA.set_xticklabels(["native", "high-\npass", "low-\npass", "iso-\nlated"]); axA.set_xlim(-0.65, 4.7)
axA.set_ylim(-29, -4); axA.set_yticks([-5, -10, -15, -20, -25]); axA.set_yticklabels(["$10^{-5}$", "$10^{-10}$", "$10^{-15}$", "$10^{-20}$", "$10^{-25}$"]); axA.set_ylabel("receiver ISO power (rate²)")
axA.set_title("A  Transmission", loc="left")

# B
xb = {("natc", "native"): 0, ("natc", "nnotch"): 1.15, ("beat", "lallp"): 2.75, ("beat", "lnotch"): 3.9}
for (blk, arm), x in xb.items():
    pts(axB, x - 0.13, B[blk, arm, "C"], COL["C"]); pts(axB, x + 0.13, B[blk, arm, "s"], COL["s"])
for blk, a0, a1 in (("natc", "native", "nnotch"), ("beat", "lallp", "lnotch")):
    for q, dx in (("C", -0.13), ("s", 0.13)):
        y0, y1 = np.median(np.log10(B[blk, a0, q])), np.median(np.log10(B[blk, a1, q])); axB.plot([xb[blk, a0] + dx, xb[blk, a1] + dx], [y0, y1], color=COL[q], lw=0.7, ls=":", zorder=1)
        axB.annotate(f"{y1 - y0:+.1f}", ((xb[blk, a0] + xb[blk, a1]) / 2 + dx, (y0 + y1) / 2), xytext=((5, 4) if q == "C" else (-5, -4)), textcoords="offset points", ha=("left" if q == "C" else "right"), va=("bottom" if q == "C" else "top"), fontsize=8.5, color=COL[q])
axB.axvline(1.95, color="#cccccc", lw=0.7); axB.set_xticks(list(xb.values())); axB.set_xticklabels(["native", "notch\n40.8 Hz", "all-pass", "notch\n40.3 Hz"]); axB.set_xlim(-0.45, 4.35)
axB.set_ylim(-19, 6.6); axB.set_yticks([0, -5, -10, -15]); axB.set_yticklabels(["$10^{0}$", "$10^{-5}$", "$10^{-10}$", "$10^{-15}$"]); axB.set_ylabel("power (regional median)")
axB.text(0.55, 6.4, "native:\nlocal state\nchanges", ha="center", va="top", fontsize=8.5, color="#555555"); axB.text(3.3, 6.4, "low-pass:\nregime\nunchanged", ha="center", va="top", fontsize=8.5, color="#555555")
axB.set_title("B  Carrier rejection", loc="left")

# C
xc = {("natc", "native"): 0, ("natc", "nnotch"): 1.2, ("beat", "lbase"): 2.7, ("beat", "lallp"): 3.6, ("beat", "lnotch"): 4.5}
for (blk, arm), x in xc.items():
    for k, ic in enumerate(ICS):
        q1, md, q3 = C[blk, arm, ic]; xx = x + (k - 0.5) * 0.28; col = COL["notch"] if "notch" in arm else COL["native"] if arm == "native" else COL["control"]
        axC.plot([xx, xx], [q1, q3], color=col, lw=0.9); axC.scatter(xx, md, s=16, marker=MK[ic], facecolor=col, edgecolor=col, linewidth=0.8, zorder=3)
axC.axvline(1.95, color="#cccccc", lw=0.7); axC.set_xticks(list(xc.values())); axC.set_xticklabels(["native", "notch", "low-\npass", "all-\npass", "notch"]); axC.set_xlim(-0.55, 5.0)
axC.set_ylim(0, 1.02); axC.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1.0]); axC.set_ylabel("held-out prediction score"); axC.set_title("C  Beat prediction", loc="left")
axC.text(0.6, 0.57, "2 real\ncoeff.", ha="center", va="center", fontsize=8.5, color="#555555"); axC.text(2.85, 0.78, "1 complex\ngain", ha="center", va="center", fontsize=8.5, color="#555555")

h = [Line2D([], [], marker="o", ls="", mfc="#3a3a3a", mec="#3a3a3a", label="IC 1401, w1"), Line2D([], [], marker="o", ls="", mfc="white", mec="#3a3a3a", label="IC 1401, w2"),
     Line2D([], [], marker="s", ls="", mfc="#3a3a3a", mec="#3a3a3a", label="IC 1402, w1"), Line2D([], [], marker="s", ls="", mfc="white", mec="#3a3a3a", label="IC 1402, w2"),
     Line2D([], [], marker="o", ls="", mfc="#9a9a9a", mec="#9a9a9a", ms=4, label="T13 native ref. (A)")]
fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.055), ncol=5, frameon=False, columnspacing=1.0, handletextpad=0.3, fontsize=8.5)
fig.legend(handles=[Line2D([], [], marker="s", ls="", mfc="white", mec=COL["C"], label="C: incoming signal, 25–60 Hz power (B)"), Line2D([], [], marker="s", ls="", mfc="white", mec=COL["s"], label="s: receiver ISO, 0.01–0.1 Hz power of the demodulated rate (B)")],
           loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=2, frameon=False, columnspacing=1.5, handletextpad=0.3, fontsize=8.5)
sys.path.insert(0, os.path.expanduser("~/.claude/skills/figcheck/scripts")); import overlap
overlap.check(fig, placed_frac=1.0, name="figure2", min_pt=8.0, textwidth_in=180 / 25.4, check_clipping=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, f"figure2.{ext}"))

# ---------------------------------------------------------------- sources, data table, caption ----------------------------------------
sources = dict(reports={k: dict(path=os.path.relpath(p, ROOT), sha256=sha(p)) for k, p in SRC.items()}, records={})
for blk, (folder, pat, arms) in RECORDS.items():
    for arm in arms:
        for ic in ICS:
            cid = pat.format(arm=arm, ic=ic); rp = os.path.join(N, folder, "results", cid + ".json"); r = json.load(open(rp)); ap = os.path.join(N, folder, "records", cid + ".npz")
            sources["records"][cid] = dict(block=blk, result=os.path.relpath(rp, ROOT), npz_sha256=r.get("npz_sha256"), release=r.get("release"), archive_on_disk=os.path.exists(ap), archive_sha256_matches=(sha(ap) == r.get("npz_sha256")) if os.path.exists(ap) else None)
sources["regime_qualifications"] = Q; sources["generator_sha256"] = sha(os.path.abspath(__file__))
json.dump(dict(sources=sources, rows=rows), open(os.path.join(HERE, "figure2_sources.json"), "w"), indent=1, default=float)
with open(os.path.join(HERE, "figure2_data.csv"), "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0])); wr.writeheader()
    for r in rows:
        wr.writerow(dict(r, value=(json.dumps(r["value"]) if isinstance(r["value"], list) else r["value"])))
nat = 10 ** np.median(A_ratio["hpass"]); hp = (10 ** min(A_ratio["hpass"]), 10 ** max(A_ratio["hpass"]))
dC_n = np.median(np.log10(B["natc", "nnotch", "C"]) - np.log10(B["natc", "native", "C"])); ds_n = np.median(np.log10(B["natc", "nnotch", "s"]) - np.log10(B["natc", "native", "s"]))
dC_l = np.median(np.log10(B["beat", "lnotch", "C"]) - np.log10(B["beat", "lallp", "C"])); ds_l = np.median(np.log10(B["beat", "lnotch", "s"]) - np.log10(B["beat", "lallp", "s"]))
cap = f"""**Figure 2. Gamma exchange supports infraslow generation in noise-free PING.** Operating point α = 1, β/β_H = −1.5, G = 324; one trajectory per initial condition (IC 1401, 1402); markers are regional medians over 82 parcels, one per IC and window ([1000, 2000) and [2000, 3000) s), bars their range; the two ICs and two windows are the only replicates and are not independent samples.
**(A)** Receiver ISO power (0.01–0.1 Hz band power of the rate) under native transmission, high-pass transmission (1 − L4: transmitted ISO suppressed; receiver ISO {hp[0]:.2f}–{hp[1]:.2f} of native), low-pass transmission (L4, four 5-Hz poles: transmitted gamma strongly attenuated; receiver ISO about 10^{np.median(A_ratio['lpass']):.0f} of native; neither filter removes its band exactly) and isolation (G = 0, with the reference or the native-mean constant input). Isolated parcels remain gamma limit cycles (carrier 40.03–40.56 Hz); their ISO powers near 10^−28 are numerical residuals, not resolved attenuation factors; the isolation block's own T13 native reference (windows [400, 1400) and [1400, 2400) s) is shown in grey.
**(B)** Carrier rejection in two settings. Left: a 40.8-Hz notch on native transmission lowers the incoming 25–60-Hz power of C by {-dC_n:.1f} decades and the receiver ISO s by {-ds_n:.1f} decades, but it also changes the local state (carrier {Q['natc']['carrier_hz'][0]} → {Q['natc']['carrier_hz'][1]} Hz, Kuramoto order {Q['natc']['kuramoto'][0]} → {Q['natc']['kuramoto'][1]}, rate RMS {Q['natc']['rate_rms'][0]} → {Q['natc']['rate_rms'][1]}, local carrier power +0.12 decades), so the contrast measures the complete filter intervention, not gamma amplitude alone, and it has no usable phase control. Right (the phase-controlled causal support): on low-pass transmission, a 40.3-Hz notch against a phase-matched all-pass control lowers incoming carrier power by {-dC_l:.2f} decades and receiver ISO by {-ds_l:.2f} decades with the regime unchanged (carrier 40.21 Hz, local carrier power, synchrony and rate RMS equal in the two arms). s is the demodulated-rate ISO estimate; C the delivered incoming signal; within each contrast both arms use the same units and estimators.
**(C)** Held-out temporal beat prediction: a model of receiver ISO from the product of the local carrier and the conjugate incoming carrier is fitted in window 1 and scored in window 2 (regional median, interquartile bars). Native (block N; two real coefficients per parcel): {C['natc','native',1402][1]:.2f} and {C['natc','native',1401][1]:.2f} for IC 1402 and 1401, falling to {C['natc','nnotch',1402][1]:.2f}–{C['natc','nnotch',1401][1]:.2f} after the native notch. Low-pass (one complex gain per parcel, from the audit of the beating block): {min(C['beat',a,ic][1] for a in ('lbase', 'lallp') for ic in ICS):.3f}–{max(C['beat',a,ic][1] for a in ('lbase', 'lallp') for ic in ICS):.3f} in the low-pass record and its all-pass control, {min(C['beat','lnotch',ic][1] for ic in ICS):.2f}–{max(C['beat','lnotch',ic][1] for ic in ICS):.2f} after rejection. The two estimators differ and are not interchangeable; both are prediction scores, not causal fractions. Source numbers and archive hashes: figure2_sources.json."""
open(os.path.join(HERE, "caption.md"), "w").write(cap + "\n"); print(cap); print("rows", len(rows), "records", len(sources["records"]), "archives verified", sum(1 for v in sources["records"].values() if v["archive_sha256_matches"]))
