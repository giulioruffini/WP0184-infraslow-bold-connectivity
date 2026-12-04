"""Figure and number macros for the upper-state control U at the closing edge of the gamma cycle (Klaus, 28 November 2026). No simulation.

    manuscript/code/.venv/bin/python notes/2026-11-28_klaus_tdcsup/figure_up.py
reads the reports of the phases that are closed (base/, neg/, pos/: analysis_report.json), the admitted spectral files of their records
(<phase>/spec/<id>.npz) and the isolated cycle map of the single-parcel reference (notes/2026-11-28_klaus_tdcs_closing/closing.json);
writes fig_up.{pdf,png}, figcheck_up.json and numbers_up.tex next to this file. Every marker is one 1000-s window of one record
(circle: window 1; square: window 2; blue: initial condition 1402; orange: 1401). Nothing is averaged over windows or over the two
initial conditions. The position of a record on the horizontal axis of panels b and c is computed from its own measured mean incoming
input: (p_U + C + g u - I_H,upper) / g, in mV-equivalent, zero at the upper Hopf point of the isolated parcel.
"""
import hashlib, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "notes/2026-11-28_klaus_tdcsext_mechanism"))
import figures_ext as F

FIGSIZE = (10.0, 4.9); PAGE_FRAC = 0.49
F.PLACED_FRAC = PAGE_FRAC * 188.0 * (FIGSIZE[0] / FIGSIZE[1]) / 267.0      # up_page.tex places the figure at PAGE_FRAC of the 188-mm text height
BLUE, ORANGE, INK, SECOND, MUTED, GRID = F.BLUE, F.ORANGE, F.INK, F.SECOND, F.MUTED, F.GRID; COL = F.COL; ICS = (1402, 1401); W4 = [(ic, w) for ic in ICS for w in (0, 1)]; TARGET = 25
PHASES = ("neg", "base", "pos"); NAME = dict(neg="U−1", base="U", pos="U+1"); SCOL = dict(neg="#1b7a5a", base=INK, pos="#a8326b"); CLOSING = "notes/2026-11-28_klaus_tdcs_closing/closing.json"
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()


def load():
    D = {}; pins = {}
    for ph in PHASES:
        rp = os.path.join(HERE, ph, "analysis_report.json")
        if not os.path.exists(rp):
            continue
        R = json.load(open(rp)); a = R["admission"]; assert a["admitted"] == a["declared"] == 2 and not a["partial"] and a["phase"] == ph, ph
        pins[os.path.relpath(rp, ROOT)] = sha(rp); rec = {r["ic"]: r for r in R["records"]}; rows = []
        for ic, w in W4:
            r = rec[ic]; m = r["metrics"]["windows"][w]; ap = r["all_parcels"][w]["target"]; sp = r["spectra"]["windows"][w]; cv = (r.get("covariance") or [None, None])[w]; sx = a["spectral_exports"][r["id"]]
            with np.load(os.path.join(HERE, ph, "spec", r["id"] + ".npz"), allow_pickle=False) as z:
                f = z["f"].copy(); psd = z["psd_r"][w, TARGET].copy()
            assert sha(os.path.join(HERE, ph, "spec", r["id"] + ".npz")) == sx["sha256"], "spectral file is not the admitted one"
            rows.append(dict(ic=ic, w=w, u=r["u_mv"], x=-r["reference_distance"]["rows"][w]["distance_with_offset_mv"], mean=ap["mean_rate"], sd=ap["rate_rms"], ref_mean=ap["reference_mean_rate"], ref_sd=ap["reference_rate_rms"],
                             incoming=ap["mean_incoming"], iso=m["endpoints"]["rate_iso"]["target"], ref_iso=m["endpoints"]["rate_iso"]["native_target"], lr_iso=m["endpoints"]["rate_iso"]["log_ratio"],
                             lr_bold=m["endpoints"]["bold_fixed_iso"]["log_ratio"], lr_bold_own=m["endpoints"]["bold_own_iso"]["log_ratio"], fc=None if cv is None else cv["fc_mean"], ref_fc=None if cv is None else cv["native_fc_mean"],
                             up_band=sp["rate_upper"]["band_power"], up_f=sp["rate_upper"]["f_hz"], up_prom=sp["rate_upper"]["prominence"], rule=bool(sp["applicable"]), env=None if sp["upper_carrier"] is None else sp["upper_carrier"]["envelope_mean"],
                             low_line=sp["rate_lower"]["line_power"], low_f=sp["rate_lower"]["f_hz"], others=sp["other_parcels"]["with_an_upper_line_in_the_passband"], f=f, psd=psd, screen=bool(m["regime"]["regime_review_screen"])))
        D[ph] = dict(rows=rows, tonic=R["tonic"], release=a["release"], wrapper=bool(R.get("wrapper")))
    cp = os.path.join(ROOT, CLOSING); C = json.load(open(cp)); pins[CLOSING] = sha(cp); I = C["isolated"]; g = C["input_shift_per_mv"]; H = C["hopf_inputs_per_s"][1]; k = np.argsort(I["p"])
    iso = dict(x=(np.array(I["p"])[k] - H) / g, sd=np.array([np.nan if v is None else v for v in I["rms"]], float)[k], mean=np.array([np.nan if v is None else v for v in I["mean"]], float)[k],
               f=np.array([np.nan if v is None else v for v in I["f_hz"]], float)[k])
    assert abs(D["base"]["tonic"]["I_H_upper_per_s"] - H) < 1e-9 and abs(D["base"]["tonic"]["g_per_mv"] - g) < 1e-12, "the isolated map and the report use different reference constants"
    return D, iso, pins


def mark(a, x, y, ic, w, filled=True):
    a.plot(x, y, "o" if w == 0 else "s", color=COL[ic], mfc=COL[ic] if filled else "white", mec="white" if filled else COL[ic], mew=0.6 if filled else 1.1, ms=6.2 if w == 0 else 5.6, zorder=4)


def frame(a, title, ylabel, xlabel=None):
    a.set_title(title, loc="left", fontweight="bold", color=INK); a.set_ylabel(ylabel); a.tick_params(length=3, color=SECOND)
    if xlabel:
        a.set_xlabel(xlabel)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)


def categories(a, D, f_state, f_native=None, log=False):
    """One column per state in the order of increasing input: native (reference values of the baselines), U-1, U, U+1."""
    cols = (["native"] if f_native else []) + [NAME[ph] for ph in PHASES if ph in D]; xs = {c: i for i, c in enumerate(cols)}
    for ph in PHASES:
        if ph not in D:
            continue
        for r in D[ph]["rows"]:
            dx = (-0.16 if r["ic"] == 1402 else 0.16) + (-0.05 if r["w"] == 0 else 0.05); y = f_state(r)
            if y is not None:
                mark(a, xs[NAME[ph]] + dx, y, r["ic"], r["w"])
            if ph == "base" and f_native and f_native(r) is not None:
                mark(a, xs["native"] + dx, f_native(r), r["ic"], r["w"], filled=False)
    a.set_xlim(-0.6, len(cols) - 0.4); a.set_xticks(range(len(cols))); a.set_xticklabels(cols)
    if log:
        a.set_yscale("log")
    return cols


def figure(D, iso, checks):
    plt.rcParams.update({"xtick.labelsize": 8.6, "ytick.labelsize": 8.6})
    fig, ax = plt.subplots(2, 3, figsize=FIGSIZE); fig.subplots_adjust(left=0.075, right=0.985, top=0.865, bottom=0.075, wspace=0.36, hspace=0.62); a = ax[0, 0]
    frame(a, "a  Rate spectrum", "Power density (s$^{-2}$ Hz$^{-1}$)", "Frequency (Hz)")
    for ph in PHASES:
        if ph in D:
            for r in D[ph]["rows"]:
                a.plot(r["f"], np.maximum(r["psd"], 1e-30), color=SCOL[ph], lw=0.9, alpha=0.75, zorder=3 if ph == "base" else 2)
    a.set_yscale("log"); a.set_xlim(10, 130); lo = min(float(np.percentile(r["psd"][r["psd"] > 0], 2)) for ph in D for r in D[ph]["rows"]); hi = max(float(r["psd"].max()) for ph in D for r in D[ph]["rows"])
    a.set_ylim(10 ** np.floor(np.log10(lo)), 10 ** (np.ceil(np.log10(hi)) + 0.3)); a.set_xticks([20, 40, 60, 80, 100, 120])
    a.legend(handles=[Line2D([], [], color=SCOL[ph], lw=1.6, label=NAME[ph]) for ph in PHASES if ph in D], loc="lower right", bbox_to_anchor=(1.02, 1.0), ncol=3, frameon=False, handlelength=0.9, columnspacing=0.7, handletextpad=0.3, borderaxespad=0.15)
    xl = (-2.6, 1.1)
    for a, key, title, yl in ((ax[0, 1], "sd", "b  Firing-rate SD of the target", "SD of the firing rate (s$^{-1}$)"), (ax[0, 2], "mean", "c  Mean firing rate of the target", "Mean firing rate (s$^{-1}$)")):
        frame(a, title, yl, "Position from the isolated closing point (mV-eq.)"); mk = (iso["x"] >= xl[0] - 0.9) & (iso["x"] <= xl[1] + 0.5)
        a.plot(iso["x"][mk], iso[key][mk], color=SECOND, lw=1.4, zorder=2); a.axvline(0.0, color=GRID, lw=0.8, zorder=0)
        for ph in PHASES:
            if ph in D:
                for r in D[ph]["rows"]:
                    mark(a, r["x"] + (-0.05 if r["ic"] == 1402 else 0.05) + (-0.025 if r["w"] == 0 else 0.025), r[key], r["ic"], r["w"])   # displaced by at most 0.075 mV for visibility
        a.set_xlim(*xl); a.set_xticks([-2, -1, 0, 1])
        a.set_xticklabels(["−2", "−1", "0", "+1"])
    ax[0, 1].set_ylim(-0.02, 0.56); yv = [r["mean"] for ph in D for r in D[ph]["rows"]]; ax[0, 2].set_ylim(min(yv + [4.08]) - 0.01, max(yv + [4.20]) + 0.01)
    a = ax[1, 0]; frame(a, "d  Infraslow power of the firing rate", "Power, 0.01–0.1 Hz (s$^{-2}$)"); categories(a, D, lambda r: r["iso"], lambda r: r["ref_iso"], log=True)
    a = ax[1, 1]; frame(a, "e  BOLD fluctuation power relative to U", "Ratio to U, 0.01–0.1 Hz")
    categories(a, D, lambda r: 1.0 if abs(r["u"]) < 1e-12 else float(np.exp(r["lr_bold"])), lambda r: float(np.exp(-r["lr_bold"])), log=True); a.axhline(1.0, color=GRID, lw=0.8, zorder=0)
    a = ax[1, 2]; frame(a, "f  Mean FC of the target with 81 parcels", "Mean correlation"); categories(a, D, lambda r: r["fc"], lambda r: r["ref_fc"]); a.axhline(0.0, color=GRID, lw=0.8, zorder=0)
    h = [Line2D([], [], marker="o", color="none", mfc=COL[ic], mec="white", mew=0.6, ms=6.8, label=f"Initial condition {ic}: circle window 1, square window 2") for ic in ICS] + \
        [Line2D([], [], marker="o", color="none", mfc="white", mec=SECOND, mew=1.1, ms=6.0, label="Open: the native network (reference of the U baselines)"),
         Line2D([], [], color=SECOND, lw=1.4, label="Gray line: the isolated parcel under a constant input")]
    fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.07, 0.995), ncol=2, frameon=False, columnspacing=2.2, handletextpad=0.6, labelspacing=0.40, borderaxespad=0)
    F.trim_ticks(*ax.ravel()); F.CHECKS.clear(); F.selfcheck(fig, "fig_up"); checks.update(F.CHECKS)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"fig_up.{ext}"))
    plt.close(fig)


def macros(D, iso, pins):
    seq = lambda v, fmt: ", ".join("---" if x is None else format(x, fmt) for x in v).replace("-", "$-$").replace("$-$$-$$-$", "---")
    def rg(v, fmt):
        v = [x for x in v if x is not None]; a, b = format(min(v), fmt), format(max(v), fmt); return (a if a == b else f"{a}--{b}") if min(v) >= 0 and not fmt.startswith("+") else (a if a == b else f"{a} to {b}").replace("-", "$-$")
    at = lambda key, x: float(np.interp(x, iso["x"], iso[key]))
    def sci(v):
        """A value or a range of values with one common power of ten, for text mode: 3.9--4.4$\\times10^{-5}$."""
        v = sorted(v); e = int(np.floor(np.log10(abs(v[-1])))); a, b = format(v[0] / 10 ** e, ".1f"), format(v[-1] / 10 ** e, ".1f"); return (a if a == b else f"{a}--{b}") + f"$\\times10^{{{e}}}$"
    word = {0: "none", 1: "one", 2: "two", 3: "three", 4: "all four"}; m = {}
    for ph in D:
        R = D[ph]["rows"]; n = dict(neg="upneg", base="upbase", pos="uppos")[ph]
        m.update({n + "x": rg([r["x"] for r in R], "+.2f"), n + "mean": rg([r["mean"] for r in R], ".3f"), n + "sd": rg([r["sd"] for r in R], ".3f"), n + "incoming": rg([r["incoming"] for r in R], "+.1f"),
                  n + "isomean": rg([at("mean", r["x"]) for r in R], ".3f"), n + "isosd": rg([at("sd", r["x"]) for r in R], ".3f"), n + "sdoveriso": rg([r["sd"] / at("sd", r["x"]) for r in R], ".2f") if all(at("sd", r["x"]) > 1e-6 for r in R) else "---",
                  n + "line": rg([r["up_f"] for r in R if r["rule"]], ".2f") if any(r["rule"] for r in R) else "---", n + "rule": word[sum(r["rule"] for r in R)], n + "upband": (rg([r["up_band"] for r in R], ".2g") if min(r["up_band"] for r in R) >= 1e-3 else sci([r["up_band"] for r in R])),
                  n + "lriso": seq([r["lr_iso"] for r in R], "+.2f"), n + "lrbold": seq([r["lr_bold"] for r in R], "+.2f"), n + "isoratio": rg([float(np.exp(r["lr_iso"])) for r in R], ".2g"), n + "boldratio": rg([float(np.exp(r["lr_bold"])) for r in R], ".2g"),
                  n + "boldownratio": rg([float(np.exp(r["lr_bold_own"])) for r in R], ".2g"), n + "ownshift": format(max(abs(r["lr_bold_own"] - r["lr_bold"]) for r in R), ".3f"),
                  n + "sdratioiso": rg([r["sd"] / at("sd", r["x"]) for r in R], ".2f") if all(at("sd", r["x"]) > 1e-6 for r in R) else "---", n + "meandiffiso": rg([abs(r["mean"] - at("mean", r["x"])) for r in R], ".4f"),
                  n + "fc": seq([r["fc"] for r in R], "+.3f"), n + "others": rg([r["others"] for r in R], "d"), n + "release": D[ph]["release"], n + "sha": pins[f"notes/2026-11-28_klaus_tdcsup/{ph}/analysis_report.json"][:12]})
        if ph != "base":
            B = {(r["ic"], r["w"]): r for r in D["base"]["rows"]}
            m.update({n + "sdratio": rg([r["sd"] / B[(r["ic"], r["w"])]["sd"] for r in R], ".2f"), n + "upbandratio": (rg([r["up_band"] / B[(r["ic"], r["w"])]["up_band"] for r in R], ".2g") if min(r["up_band"] / B[(r["ic"], r["w"])]["up_band"] for r in R) >= 1e-3 else sci([r["up_band"] / B[(r["ic"], r["w"])]["up_band"] for r in R])),
                      n + "meanchange": rg([r["mean"] - B[(r["ic"], r["w"])]["mean"] for r in R], "+.3f"), n + "dfc": seq([r["fc"] - r["ref_fc"] for r in R], "+.3f") if all(r["fc"] is not None for r in R) else "---"})
    if "neg" in D and "pos" in D:
        P = D["pos"]["rows"]; Ng = D["neg"]["rows"]; n_rule = sum(r["rule"] for r in P); B = {(r["ic"], r["w"]): r for r in D["base"]["rows"]}
        band = m["upposupbandratio"]; sdr = rg([r["sd"] / B[(r["ic"], r["w"])]["sd"] for r in P], ".2f"); low = rg([r["low_line"] / B[(r["ic"], r["w"])]["low_line"] for r in P], ".2f")
        if n_rule == 0:
            m["uppossentence"] = (f"In U$+$1 no line of the rate is assessed inside 71--77~Hz in any window (largest line of 65--80~Hz inside that passband with prominence at least 10): the power of its rate in 65--80~Hz is {band} times that of U and its firing-rate SD {sdr} times, "
                                  f"while its line near 42~Hz has {low} times the power it has in U.")
        else:
            m["uppossentence"] = (f"In U$+$1 the rule finds a line of the rate at {m['upposline']}~Hz in {word[n_rule]} window{'s' if n_rule != 1 else ''}; the power of its rate in 65--80~Hz is {band} times that of U and its "
                                  f"firing-rate SD {sdr} times, and its line near 42~Hz has {low} times the power it has in U.")
        def signs(R, key):
            k = sum(1 for r in R if r[key] > 0); return "positive in all four windows" if k == 4 else ("negative in all four windows" if k == 0 else f"positive in {word[k]} and negative in {word[4 - k]} of four windows")
        sn, sp = signs(Ng, "lr_bold"), signs(P, "lr_bold"); mixed = lambda t: "and negative" in t
        m["upslowsentence"] = (f"The BOLD change is {sn} for U$-$1 and {sp} for U$+$1" + (", so these values fix no direction where the sign differs." if (mixed(sn) or mixed(sp)) else "."))
        slow = ("the BOLD power changes without a consistent sign in either arm" if (mixed(sn) and mixed(sp)) else
                ("the BOLD power of the target changes with a consistent sign in U$+$1 only" if mixed(sn) else ("the BOLD power of the target changes with a consistent sign in U$-$1 only" if mixed(sp) else "the BOLD power of the target changes with one sign per arm")))
        NB = {(r["ic"], r["w"]): r for r in Ng}
        m["uparmsbold"] = seq([r["lr_bold"] - NB[(r["ic"], r["w"])]["lr_bold"] for r in P], "+.2f"); m["uparmsiso"] = seq([r["lr_iso"] - NB[(r["ic"], r["w"])]["lr_iso"] for r in P], "+.2f")
        m["uparmsboldratio"] = rg([float(np.exp(r["lr_bold"] - NB[(r["ic"], r["w"])]["lr_bold"])) for r in P], ".2f"); m["uparmsgamma"] = sci([min(NB[(r["ic"], r["w"])]["up_band"] / r["up_band"] for r in P)])
        m["upmeandiff"] = format(max(abs(r["mean"] - at("mean", r["x"])) for ph_ in D for r in D[ph_]["rows"]), ".4f")
        m["upinsidepct"] = format(100 * max(abs(1 - r["sd"] / at("sd", r["x"])) for ph_ in ("neg", "base") for r in D[ph_]["rows"]), ".0f")
        m["uptitle"] = (f"At the closing edge a $-1$~mV field multiplies the target's upper-band gamma power by {m['upnegupbandratio']} and a $+1$~mV field "
                        + ("leaves no assessed line in 71--77~Hz" if n_rule == 0 else f"multiplies it by {band}") + f"; the isolated diagram gives the mean rate within {m['upmeandiff']}~s$^{{-1}}$ and the firing-rate SD inside the cycle within {m['upinsidepct']}\\%; {slow}")
    m["upnativemean"] = rg([r["ref_mean"] for r in D["base"]["rows"]], ".3f"); m["upnativesd"] = rg([r["ref_sd"] for r in D["base"]["rows"]], ".3f"); m["upnativefc"] = seq([r["ref_fc"] for r in D["base"]["rows"]], "+.3f")
    m["upphases"] = " and ".join(NAME[ph].replace("−", "$-$") for ph in PHASES if ph in D)
    open(os.path.join(HERE, "numbers_up.tex"), "w").write("% generated by figure_up.py; do not edit\n" + "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in m.items()) + "\n"); return m


if __name__ == "__main__":
    D, iso, pins = load(); checks = {}; figure(D, iso, checks); m = macros(D, iso, pins)
    json.dump(dict(checks=checks, pins=pins, phases=list(D), values={ph: [{k: v for k, v in r.items() if k not in ("f", "psd")} for r in D[ph]["rows"]] for ph in D}), open(os.path.join(HERE, "figcheck_up.json"), "w"), indent=1)
    print(json.dumps(checks)); print({k: v for k, v in m.items()})
