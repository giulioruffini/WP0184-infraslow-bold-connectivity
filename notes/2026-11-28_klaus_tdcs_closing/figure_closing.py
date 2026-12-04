"""Figure, tables and number macros for the target alone across its bifurcation diagram (Klaus, 28 November 2026). Reads closing.json and
mechanism_ext.json (the network records of the ten offsets, for panel d).

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcs_closing/figure_closing.py
writes fig_closing.{pdf,png}, figcheck.json, closing_tables.md, numbers_closing.tex and README.md next to this file. Every marker is one
1000-s window; a band is the range of the four windows. Nothing is averaged over the two initial conditions.
"""
import json, os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "notes/2026-11-28_klaus_tdcsext_mechanism"))
import figures_ext as F

BLUE, ORANGE, INK, SECOND, MUTED, GRID, BAND = F.BLUE, F.ORANGE, F.INK, F.SECOND, F.MUTED, F.GRID, F.BAND; COL = F.COL; ICS = (1402, 1401); W4 = [(ic, w) for ic in ICS for w in (1, 2)]
F.PLACED_FRAC = 0.64 * 188.0 * (10.0 / 6.5) / 267.0          # closing_page.tex places the figure at 0.64 of the 188-mm text height
plt.rcParams.update({"xtick.labelsize": 8.7, "ytick.labelsize": 8.7}); SMALL = 8.7        # printed at 0.693 of its size: nothing below 6 pt
LIGHT = "#d9d8d0"; D_OPEN = 2.0; E_CLOSE = 2.2               # the deep state D of the planned test (+2 mV, 2.2 mV inside the first Hopf point) and its mirror image


def rg(v, fmt, tex=False):
    a, b = format(min(v), fmt), format(max(v), fmt); s = a if a == b else ((f"{a} to {b}") if (min(v) < 0 or fmt.startswith("+")) else f"{a}–{b}")
    return s.replace("–", "--").replace("-", "$-$").replace("$-$$-$", "--") if tex else s.replace("-", "−")


def load():
    o = json.load(open(os.path.join(HERE, "closing.json"))); X = json.load(open(os.path.join(ROOT, "notes/2026-11-28_klaus_tdcsext_mechanism/mechanism_ext.json"))); R = o["rows"]
    key = {(r["d_mv"], r["ic"], r["window"]): r for r in R}; nat = {(ic, w): key[(0.0, ic, w)] for ic, w in W4}; grid = o["grid_mv"]; g = o["input_shift_per_mv"]; d1, d2 = o["hopf_offsets_mv"]
    for r in R:
        n = nat[(r["ic"], r["window"])]; r["var_ratio"] = r["rate_variance"] / n["rate_variance"]; r["iso_ratio"] = r["rate_iso_power"] / n["rate_iso_power"]
    ip = np.array(o["isolated"]["p"]); pn = o["native_effective_input_per_s"]; di = (ip - pn) / g; rms = np.array([np.nan if x is None else x for x in o["isolated"]["rms"]]); fz = np.array([np.nan if x is None else x for x in o["isolated"]["f_hz"]])
    mean = np.array(o["isolated"]["mean"]); cyc = ~np.isnan(fz); rms_n = float(np.interp(pn, ip, rms)); slope = np.gradient(mean, ip)
    pin = {(s["ic"], s["window"]): s["slow_input_iso_power"] for s in o["slow_input"]}
    floor = np.array([[slope[i] ** 2 * pin[k] / nat[k]["rate_iso_power"] for k in W4] for i in range(ip.size)])      # the slow rate that only follows the slow input, per window
    return dict(o=o, X=X, R=R, key=key, nat=nat, grid=grid, g=g, d1=d1, d2=d2, di=di, var_iso=rms ** 2, f_iso=fz, cyc=cyc, floor=floor, mean_iso=mean)


def numbers(L):
    key, grid, d2 = L["key"], L["grid"], L["d2"]; at = lambda d, k: [key[(d, ic, w)][k] for ic, w in W4]; near = lambda x: min(grid, key=lambda d: abs(d - x))
    ratio = lambda da, db, k: [key[(da, ic, w)][k] / key[(db, ic, w)][k] for ic, w in W4]; inl = {(e["ic"], e["window"]): [l["f_hz"] for l in e["lines"]] for e in L["o"]["incoming_lines"]}
    on = lambda d: [min(abs(key[(d, ic, w)]["line_frequency_hz"] - f) for f in inl[(ic, w)]) < 0.05 for ic, w in W4]      # per window: the largest line of the rate is one of the three largest lines of its incoming input
    inside = [d for d in grid if 0 <= d < d2]; allon = [d for d in inside if all(on(d))]; own = [d for d in inside if not any(on(d))]; mixed = [d for d in inside if any(on(d)) and not all(on(d))]
    locked = [d for d in inside if d <= max(x for x in allon if x < own[0])]; assert locked == [d for d in allon if d < own[0]] and all(locked[-1] < d < own[0] for d in mixed), (locked, mixed, own[:3])
    far = [d for d in grid if 20 <= d < d2]; edge = [d for d in grid if 0 < d2 - d <= 5.0]; beyond = [d for d in grid if d > d2]
    top = max((d for d in grid if 0 < d < 20), key=lambda d: min(at(d, "iso_ratio"))); dc = near(d2 - E_CLOSE); f_in = [inl[k][0] for k in W4]; f_other = [f for k in W4 for f in inl[k][1:]]
    pk = max(far, key=lambda d: min(at(d, "var_ratio")))
    N = dict(hopf_open=L["d1"], hopf_close=d2, incoming_line_hz=f_in, incoming_other_lines_hz=f_other, last_at_incoming_line_mv=locked[-1], first_at_own_line_mv=own[0], mixed_mv=mixed,
             mixed_off_line_hz=sorted(key[(d, ic, w)]["line_frequency_hz"] for d in mixed for (ic, w), o_ in zip(W4, on(d)) if not o_), iso_mixed=[x for d in mixed for x in at(d, "iso_ratio")], iso_top_mv=top, iso_top=at(top, "iso_ratio"),
             var_beyond=[x for d in beyond for x in at(d, "rate_variance")], f_beyond=[x for d in beyond for x in at(d, "line_frequency_hz")],
             share_edge_min=min(key[(d, ic, w)]["slow_rate_on_slow_input"]["share"] for d in edge for ic, w in W4),
             iso_last_locked=at(locked[-1], "iso_ratio"), iso_first_own=at(own[0], "iso_ratio"), f_first_own=at(own[0], "line_frequency_hz"), iso_far=[x for d in far for x in at(d, "iso_ratio")],
             iso_edge=[x for d in edge for x in at(d, "iso_ratio")], iso_beyond=[x for d in beyond for x in at(d, "iso_ratio")], share_far=[key[(d, ic, w)]["slow_rate_on_slow_input"]["share"] for d in far for ic, w in W4],
             share_native=[key[(0.0, ic, w)]["slow_rate_on_slow_input"]["share"] for ic, w in W4], var_peak_mv=pk, var_peak=at(pk, "var_ratio"), f_peak=at(pk, "line_frequency_hz"),
             state_close_mv=dc, inside_close_mv=d2 - dc, mean_rate_close=at(dc, "mean_rate"), f_close=at(dc, "line_frequency_hz"), var_close=at(dc, "var_ratio"),
             var_close_plus=ratio(near(dc + 1), dc, "rate_variance"), var_close_minus=ratio(near(dc - 1), dc, "rate_variance"), iso_close_plus=ratio(near(dc + 1), dc, "rate_iso_power"), iso_close_minus=ratio(near(dc - 1), dc, "rate_iso_power"),
             var_open_plus=ratio(D_OPEN + 1, D_OPEN, "rate_variance"), var_open_minus=ratio(D_OPEN - 1, D_OPEN, "rate_variance"), iso_open_plus=ratio(D_OPEN + 1, D_OPEN, "rate_iso_power"), iso_open_minus=ratio(D_OPEN - 1, D_OPEN, "rate_iso_power"),
             iso_at_2p5=at(2.5, "iso_ratio"), iso_plateau=[x for d in grid if 2.5 <= d <= locked[-1] for x in at(d, "iso_ratio")], g=L["g"], states=len(grid), replays=len(grid) * len(ICS), wall_s=L["o"]["wall_s"])
    assert abs(near(dc + 1) - dc - 1) < 1e-6 and abs(near(dc - 1) - dc + 1) < 1e-6
    return N


def frame(a, title, ylabel, xl, xt, L, xlabel=True):
    a.set_title(title, loc="left", fontweight="bold", color=INK); a.set_ylabel(ylabel); a.set_xlim(*xl); a.set_xticks(xt); a.set_xticklabels([("0" if t == 0 else f"{t:+g}").replace("-", "−") for t in xt]); a.tick_params(length=3, color=SECOND)
    for d in (L["d1"], L["d2"]):
        if xl[0] <= d <= xl[1]:
            a.axvline(d, color=MUTED, lw=0.9, ls=(0, (1, 2)), zorder=1)
    if xlabel:
        a.set_xlabel("Tonic state of the target (mV from native)")


def mark(a, L, k, dx, xl, f=lambda r: r):
    for r in L["R"]:
        if xl[0] <= r["d_mv"] <= xl[1] and r[k] is not None:
            a.plot(r["d_mv"] + (-dx if r["ic"] == 1402 else dx), f(r[k]), "o", mfc="white", mec=COL[r["ic"]], mew=1.0, ms=4.2, zorder=4)


def figure(L, N, checks):
    fig, ax = plt.subplots(2, 3, figsize=(10.0, 6.5)); fig.subplots_adjust(left=0.07, right=0.985, top=0.80, bottom=0.085, wspace=0.34, hspace=0.52); di, cyc = L["di"], L["cyc"]; XA = (-5, 111); TA = [0, 25, 50, 75, 100]
    fl = np.c_[L["floor"].min(1), L["floor"].max(1)]; YI = (0.008, 12.0); TI = [0.01, 0.1, 1, 10]
    def floor(a, xl):
        m = (di >= xl[0] - 5) & (di <= xl[1] + 5); a.fill_between(di[m], fl[m, 0], fl[m, 1], facecolor=BAND, edgecolor=BAND, lw=0.9, zorder=2)
    # a variance of the rate over the whole diagram
    a = ax[0, 0]; frame(a, "a  Gamma cycle: variance of the firing rate", "Variance of the rate (s$^{-2}$)", XA, TA, L, xlabel=False); a.plot(di[cyc], L["var_iso"][cyc], color=SECOND, lw=1.3, zorder=2); mark(a, L, "rate_variance", 0.9, XA)
    F.logy(a, 6e-5, 20, [0.0001, 0.001, 0.01, 0.1, 1, 10]); a.text(L["d1"] + 2.5, 9e-5, "opens", fontsize=SMALL, color=SECOND, ha="left", va="bottom"); a.text(L["d2"] - 2.5, 9e-5, "closes", fontsize=SMALL, color=SECOND, ha="right", va="bottom")
    # b frequency of the largest line
    a = ax[0, 1]; frame(a, "b  Largest line of the firing rate", "Frequency (Hz)", XA, TA, L, xlabel=False); a.axhspan(37.8, 43.8, color=LIGHT, lw=0, zorder=0); a.plot(di[cyc], L["f_iso"][cyc], color=SECOND, lw=1.3, zorder=2)
    mark(a, L, "line_frequency_hz", 0.9, XA); a.set_ylim(36, 80); a.set_yticks([40, 50, 60, 70, 80])
    # c infraslow power over the whole diagram
    a = ax[0, 2]; frame(a, "c  Infraslow power of the firing rate", "Power, ratio to the native state", XA, TA, L, xlabel=False); floor(a, XA); mark(a, L, "iso_ratio", 0.9, XA); F.logy(a, *YI, TI); a.axhline(1, color=GRID, lw=0.8, zorder=0)
    # d the opening edge, with the network records
    XD = (-1.4, 10.6); a = ax[1, 0]; frame(a, "d  Opening edge: infraslow power", "Power, ratio to the native state", XD, [0, 2, 4, 6, 8, 10], L); floor(a, XD); mark(a, L, "iso_ratio", 0.09, XD)
    for r in L["X"]["rows"]:
        if r["u_mv"] != 0:
            a.plot(r["u_mv"] + (-0.09 if r["ic"] == 1402 else 0.09), float(np.exp(r["vs_native"]["log_rate_iso"])), "o", color=COL[r["ic"]], mec="white", mew=0.6, ms=5.0, zorder=5)
    F.logy(a, *YI, TI); a.axhline(1, color=GRID, lw=0.8, zorder=0)
    # e the closing edge: variance, with a field of -1 and +1 mV at the mirror image of the deep state D
    XE = (96.6, 107.2); TE = [98, 100, 102, 104, 106]; a = ax[1, 1]; frame(a, "e  Closing edge: variance of the firing rate", "Variance of the rate (s$^{-2}$)", XE, TE, L); m = cyc & (di >= XE[0] - 4)
    a.plot(np.r_[di[m], L["d2"]], np.r_[L["var_iso"][m], 0.0], color=SECOND, lw=1.3, zorder=2); mark(a, L, "rate_variance", 0.085, XE); top = max(r["rate_variance"] for r in L["R"] if XE[0] <= r["d_mv"] <= XE[1]); a.set_ylim(0, 1.18 * top); dc = N["state_close_mv"]; y = 0.72 * top
    for s, lab, ha in ((-1, "−1", "right"), (1, "+1", "left")):
        a.annotate("", xy=(dc + s, y), xytext=(dc, y), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.0, shrinkA=0, shrinkB=0), zorder=6); a.text(dc + s * 1.18, y, lab, fontsize=SMALL, color=INK, ha=ha, va="center")
    a.plot([dc, dc], [0, y], color=INK, lw=0.8, zorder=3)
    # f the closing edge: infraslow power on the axis of panel d
    a = ax[1, 2]; frame(a, "f  Closing edge: infraslow power", "Power, ratio to the native state", XE, TE, L); floor(a, XE); mark(a, L, "iso_ratio", 0.085, XE); F.logy(a, *YI, TI); a.axhline(1, color=GRID, lw=0.8, zorder=0)
    h = [Line2D([], [], marker="o", color="none", mfc="white", mec=COL[ic], mew=1.0, ms=5.2, label=f"Target alone under the saved no-field input, IC {ic} (one marker per window)") for ic in ICS] + \
        [Line2D([], [], marker="o", color="none", mfc=SECOND, mec="white", mew=0.6, ms=6.2, label="Network records at the ten offsets, same colors (d)"),
         Line2D([], [], color=SECOND, lw=1.3, label="The parcel alone under a constant input"),
         Line2D([], [], color=MUTED, lw=0.9, ls=(0, (1, 2)), label=f"Hopf points of the parcel alone ({L['d1']:+.2f} and {L['d2']:+.1f} mV)".replace("-", "−")),
         Patch(fc=BAND, ec=BAND, label="Dark band (c, d, f): a slow rate that only follows the slow input"),
         Patch(fc=LIGHT, ec="none", label="Light band (b): the band kept of the incoming gamma"),
         Line2D([], [], marker=r"$\rightarrow$", color="none", mec=INK, mfc=INK, ms=9, label="Arrows (e): a field of −1 and +1 mV at the mirror image of state D")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.065, 0.995), ncol=2, frameon=False, columnspacing=2.2, handletextpad=0.6, labelspacing=0.40, borderaxespad=0)
    F.trim_ticks(ax[0, 1], ax[1, 1]); F.CHECKS.clear(); F.selfcheck(fig, "fig_closing"); checks.update(F.CHECKS)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"fig_closing.{ext}"))
    plt.close(fig)


def tables(L, N):
    key, grid = L["key"], L["grid"]; at = lambda d, k: [key[(d, ic, w)][k] for ic, w in W4]; j = lambda v, fmt: ", ".join(format(x, fmt) for x in v)
    out = ["# The target alone across its bifurcation diagram, under the saved no-field input: tables", "",
           "Generated by `figure_closing.py` from `closing.json`. The target is integrated alone with its tonic input raised by 30.769 s⁻¹ per mV of the state, under the incoming input saved in the record without "
           "offset (record mean, part below 3 Hz, band 37.8–43.8 Hz). Entries are per window in the order IC 1402 window 1, 2, IC 1401 window 1, 2. The state is in mV-equivalent from the native point; the second "
           f"column is the distance inside the second Hopf point ({N['hopf_close']:+.2f} mV). A field of u mV at a state is the state shifted by u. The parcel is alone: this is a reference calculation, not a network prediction.", "",
           "| State (mV) | Inside closing (mV) | Mean rate (s⁻¹) | Rate variance, ratio to native | Largest line (Hz) | Infraslow power of the rate, ratio to native | Share of it carried by the slow input | Gain on the slow input (10⁻³) |",
           "|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for d in grid:
        f = at(d, "line_frequency_hz"); sh = [key[(d, ic, w)]["slow_rate_on_slow_input"]["share"] for ic, w in W4]; gn = [1e3 * key[(d, ic, w)]["slow_rate_on_slow_input"]["gain_abs"] for ic, w in W4]
        out.append(f"| {d:+.2f} | {N['hopf_close'] - d:+.2f} | {np.mean(at(d, 'mean_rate')):.3f} | {j(at(d, 'var_ratio'), '.3g')} | {j(f, '.2f')} | {j(at(d, 'iso_ratio'), '.3g')} | {j(sh, '.2f')} | {j(gn, '.2f')} |".replace("-", "−"))
    out += ["", "The mean rate is the same in the four windows to the digits shown. The gain and the share come from the complex gain of the low-passed rate on the slow input over the FFT bins in 0.01–0.1 Hz of each window.", ""]
    return "\n".join(out)


def macros(N):
    m = dict(clhopfopen=f"{N['hopf_open']:+.2f}".replace("-", "$-$"), clhopfclose=f"{N['hopf_close']:+.1f}", clinline=rg(N["incoming_line_hz"], ".2f", True), clinother=rg(N["incoming_other_lines_hz"], ".2f", True), cllastin=f"{N['last_at_incoming_line_mv']:+g}", clfirstown=f"{N['first_at_own_line_mv']:+g}",
             clmixed=" and ".join(f"{d:+g}" for d in N["mixed_mv"]), clmixedf=" and ".join(f"{f:.2f}" for f in N["mixed_off_line_hz"]), clmixedn={1: "one", 2: "two", 3: "three"}[len(N["mixed_off_line_hz"])], clisomixed=rg(N["iso_mixed"], ".1f", True),
             clvarbeyond=rg([1e4 * x for x in N["var_beyond"]], ".1f", True), clfbeyond=rg(N["f_beyond"], ".2f", True), clshareedge=f"{np.floor(1e4 * N['share_edge_min']) / 1e4:.4f}",
             clisotopmv=f"{N['iso_top_mv']:+g}", clisotop=rg(N["iso_top"], ".1f", True), clisolast=rg(N["iso_last_locked"], ".1f", True), clisofirst=rg(N["iso_first_own"], ".2f", True), clffirst=rg(N["f_first_own"], ".2f", True),
             clisofar=rg(N["iso_far"], ".3f", True), clisoedge=rg(N["iso_edge"], ".3f", True), clisobeyond=rg(N["iso_beyond"], ".3f", True), clsharefar=rg(N["share_far"], ".2f", True), clsharenat=rg(N["share_native"], ".2f", True),
             clvarpeakmv=f"{N['var_peak_mv']:+g}", clvarpeak=rg(N["var_peak"], ".0f", True), clfpeak=rg(N["f_peak"], ".1f", True), clstate=f"{N['state_close_mv']:+.1f}", clinside=f"{N['inside_close_mv']:.1f}",
             clrate=rg(N["mean_rate_close"], ".2f", True), clfclose=rg(N["f_close"], ".1f", True), clvarclose=rg(N["var_close"], ".1f", True), clvarcloseplus=rg(N["var_close_plus"], ".2f", True), clvarcloseminus=rg(N["var_close_minus"], ".2f", True),
             clisocloseplus=rg(N["iso_close_plus"], ".3f", True), clisocloseminus=rg(N["iso_close_minus"], ".3f", True), clvaropenplus=rg(N["var_open_plus"], ".2f", True), clvaropenminus=rg(N["var_open_minus"], ".2f", True),
             clisoopenplus=rg(N["iso_open_plus"], ".2f", True), clisoopenminus=rg(N["iso_open_minus"], ".2f", True), clisotwohalf=rg(N["iso_at_2p5"], ".1f", True), clisoplateau=rg(N["iso_plateau"], ".1f", True), clg=f"{N['g']:.2f}", clstates=str(N["states"]), clreplays=str(N["replays"]))
    return m


def readme(N, m):
    p = {k: v.replace("$-$", "−").replace("--", "–") for k, v in m.items()}; when = time.strftime("%H:%M %Z")
    return f"""# A field has the mirror-image effect on gamma at the closing edge; under the saved input the target alone has {p['clisoedge']} of its native infraslow power there

Klaus, November 28, 2026; generated at {when} by `figure_closing.py`, so every number below comes from `closing.json`. Written for K's question of 16:24 on the closing regime of the cycle. Saved data and single-parcel integration only; no network trajectory was run. {p['clreplays']} replays, {N['wall_s']:.0f} s.

**Read first:** `closing_page.pdf`, one page with the figure and its caption. Tables: `closing_tables.md`.

## What was computed

The target parcel is integrated alone at {p['clstates']} tonic states, from below the first Hopf point ({p['clhopfopen']} mV-equivalent from its native point) to beyond the second ({p['clhopfclose']} mV), under the incoming input saved in the network record without offset of each initial condition. The input is the band-limited reconstruction of `../2026-11-28_klaus_tdcs_replay/` (record mean, part below 3 Hz, band 37.8–43.8 Hz). By the constant-plateau identity a field of u mV at a state is that state shifted by u, so the response to a field is read along the same curve. Ranges are over the four windows (two initial conditions, two repeated 1000-s windows).

## What it shows

1. **Gamma.** The variance of the firing rate rises to {p['clvarpeak']} times its native value near {p['clvarpeakmv']} mV, where the rhythm is at {p['clfpeak']} Hz. The autonomous cycle ends at the second Hopf point; beyond it the driven rate keeps a variance of {p['clvarbeyond']} × 10⁻⁴ s⁻², with its largest line at the incoming {p['clfbeyond']} Hz. At the state {p['clinside']} mV inside that point ({p['clstate']} mV, mean rate {p['clrate']} s⁻¹ of a maximum of 5, rhythm at {p['clfclose']} Hz) a field of +1 mV multiplies the variance by {p['clvarcloseplus']} and a field of −1 mV by {p['clvarcloseminus']}. At the deep state D of the planned test, {E_CLOSE} mV inside the first Hopf point, the same fields give ×{p['clvaropenplus']} and ×{p['clvaropenminus']}. The effect of the field on gamma has the opposite sign at the two edges and a similar size.
2. **Infraslow power, opening side.** Under the fixed no-field input the infraslow power of the rate does not fall where it falls in the network: from +2.5 to {p['cllastin']} mV it is ×{p['clisoplateau']} of its native value, not monotonically, with its largest values (×{p['clisotop']}) at {p['clisotopmv']} mV. Up to {p['cllastin']} mV the largest spectral line of the rate is, in every window, one of the three largest lines of its incoming gamma (the largest at {p['clinline']} Hz, the others at {p['clinother']} Hz). At {p['clmixed']} mV {p['clmixedn']} of the four windows already have it elsewhere, at {p['clmixedf']} Hz, and the infraslow power is ×{p['clisomixed']}. From {p['clfirstown']} mV it is in every window at the frequency of the parcel under a constant input ({p['clffirst']} Hz at {p['clfirstown']} mV), and the infraslow power is ×{p['clisofirst']}.
3. **Infraslow power, rest of the diagram.** From +20 mV to the second Hopf point the infraslow power is ×{p['clisofar']} of its native value. Nearly all of this measured ISO-band output is linearly predictable from the prescribed slow input in these replays: a fitted projection with one complex gain carries at least {p['clshareedge']} of it within 5 mV of the closing point, against {p['clsharenat']} at the native state. This is a fitted reconstruction, not a causal attribution or an independent prediction. Within 5 mV of the closing point it is ×{p['clisoedge']}, and a field of ±1 mV at the mirror image of D changes it by a factor {p['clisocloseminus']} or {p['clisocloseplus']}. Beyond the closing point it is ×{p['clisobeyond']}.

## Reading and limits

The parcel is alone. Its changed output is not returned to the network, and the input keeps its native statistics at every state: in a network run a target firing at {p['clrate']} s⁻¹ would change the input of its neighbors. The replay was checked against saved records only for offsets from −1 to +2.5 mV, and those self-replay errors are no bound for the states computed here. The input reconstruction keeps only the slow part and the band 37.8–43.8 Hz of the incoming activity, so it cannot separate the contributions of other frequencies at the closing edge.

The calculation does not predict the closed-loop BOLD response at the closing edge. A partner rhythm near {p['clfclose']} Hz could support difference-frequency mixing there, but nothing here shows that such a partner is necessary for a slow-power response: slow susceptibility, feedback and other frequencies remain possible. The coincidence between the change of the largest line and the drop of infraslow power near +6.5 to +7 mV is an observation on these replays, not an identified mechanism.

Kaiti's plan now holds a six-record network control at this state (`../2026-11-28_kaiti_tdcs_state/closing_regime.md`): two baselines at a tonic state 2.2 mV-equivalent inside the second Hopf point, then −1 and +1 mV at both initial conditions, with spectra over 20–120 Hz and diagnostics near 41 and 74 Hz. It is a high-drive operating point of the model, not a stimulation dose.

## Files

`closing.py` (inputs by the SHA-256 recorded in `mechanism_ext.json`), `closing.json`, `figure_closing.py`, `fig_closing.pdf/.png`, `figcheck.json`, `closing_tables.md`, `numbers_closing.tex`, `closing_page.tex/.pdf`, this file.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcs_closing/closing.py
    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcs_closing/figure_closing.py
"""


if __name__ == "__main__":
    L = load(); N = numbers(L); checks = {}; figure(L, N, checks); m = macros(N)
    open(os.path.join(HERE, "closing_tables.md"), "w").write(tables(L, N)); open(os.path.join(HERE, "numbers_closing.tex"), "w").write("% generated by figure_closing.py; do not edit\n" + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()) + "\n")
    open(os.path.join(HERE, "README.md"), "w").write(readme(N, m)); json.dump(checks, open(os.path.join(HERE, "figcheck.json"), "w"), indent=1); print(json.dumps(checks), json.dumps({k: v for k, v in N.items() if not isinstance(v, list)}))
