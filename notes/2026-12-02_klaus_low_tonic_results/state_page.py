#!/usr/bin/env python3
"""One captioned page for K: the response of the target to a polarization of -0.5 or +0.5 mV at four tonic inputs, with the tonic input
lowered by 1 mV-equivalent added by the extension of December 1 to 2, 2026. No simulation: the report of the extension, the report of the
completed study, and (for the standard deviation of the firing rate at the two raised tonic inputs, which no report holds) the accepted
archives of the completed study, each read at the SHA-256 that its ledger names.

    manuscript/code/.venv/bin/python notes/2026-12-02_klaus_low_tonic_results/state_page.py
    cd notes/2026-12-02_klaus_low_tonic_results && xelatex -interaction=nonstopmode state_page.tex

Declared quantities (Kaiti's notes/2026-12-01_kaiti_low_tonic_extension/SPEC.md) are taken from the reports with their intervals and are
not recomputed here: L(s, u, k), the natural logarithm of the ratio of the target's BOLD fluctuation power in 0.01-0.1 Hz with a
polarization u to that of the zero-field record of the same tonic state s and key k; the row mean of the FC polarity contrast. Everything
else on the page is descriptive and no declared endpoint: the standard deviation of the firing rate, and the slow power of the BOLD
signal and of the firing rate as ratios to the record of the original tonic input without field and of the same key.

The palette, the page template and the figure check are those of notes/2026-12-01_klaus_gamma_cycle_map/cycle_map.py, which is imported.
Every number of the title and the caption is computed here; the sentences are typed below. The records of the extension come from
releases that Kaiti has not reviewed; the page says so.
"""
import csv, hashlib, importlib.util, json, os, sys, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); MAP = os.path.join(ROOT, "notes", "2026-12-01_klaus_gamma_cycle_map")
spec_ = importlib.util.spec_from_file_location("cycle_map", os.path.join(MAP, "cycle_map.py")); CM = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(CM)
BLUE, INK, SECOND, MUTED, GRID, SHADE = CM.BLUE, CM.INK, CM.SECOND, CM.MUTED, CM.GRID, CM.SHADE; AMBER = "#c8641e"; TARGET = 25
LOW = os.path.join(ROOT, "notes", "2026-12-01_klaus_low_tonic"); LONG = os.path.join(ROOT, "notes", "2026-11-28_klaus_tdcslong")
ARMS = ("neg050", "native", "pol050"); U = {"neg050": -0.5, "native": 0.0, "pol050": 0.5}; COL = {"neg050": BLUE, "native": INK, "pol050": AMBER}; MK = {"neg050": "v", "native": "o", "pol050": "^"}
SHIFT = {"Tm1": -1.0, "T0": 0.0, "T1": 1.0, "T2": 2.0}; STATES = ("Tm1", "T0", "T1", "T2"); LOCAL_GAIN = 270.0   # the drive of the BOLD model is X = 270 r + p + C (r1_tdcslong.py)
sha = lambda p: hashlib.sha256(open(p, "rb").read()).hexdigest()
arr = lambda x: np.array(json.loads(json.dumps(x).replace("null", "NaN")), float)
gm = lambda v: float(np.exp(np.mean(np.log(np.asarray(v, float)))))
n_ = lambda v, d=2: f"{v:.{d}f}".replace("-", "−"); pct = lambda r: f"{abs(100 * (r - 1)):.0f}"


def load():
    """The cells (tonic state, arm) of the page with their per-key values, and the facts of the sources."""
    cfg_p = os.path.join(LOW, "low_tonic_config.json"); cfg = json.load(open(cfg_p)); xp = os.path.join(LOW, "extension_report.json"); cp = os.path.join(ROOT, cfg["reference"]["report"]["file"]); rc_p = os.path.join(LOW, "extension_recompute.json")
    X = json.load(open(xp)); C = json.load(open(cp)); rc = json.load(open(rc_p))
    assert sha(cp) == cfg["reference"]["report"]["sha256"], "the completed report is not the file that the configuration of the extension names"
    assert X["configuration_sha256"] == sha(cfg_p), "the report of the extension was written under another configuration"
    assert rc["pass_all"] is True and rc["report"]["sha256"] == sha(xp), "the recomputation does not pass, or was run on another report"
    EX, EC = X["estimands"], C["estimands"]; keys = EX["keys"]; assert keys == C["design"]["keys"] and C["design"]["states"] == ["T0", "T1", "T2"]
    ax_, ac_ = EX["arms"], C["design"]["arms"]; cells = {}
    powC = dict(bold=arr(EC["trajectory_power"])[..., TARGET], rate=arr(EC["secondary_powers"]["rate"]["trajectory_power"])[..., TARGET], drive=arr(EC["secondary_powers"]["drive"]["trajectory_power"])[..., TARGET])   # (key, state, arm)
    powX = dict(bold=arr(EX["lowered"]["trajectory_power"])[..., TARGET], rate=arr(EX["lowered"]["secondary"]["rate"]["trajectory_power"])[..., TARGET], drive=arr(EX["lowered"]["secondary"]["drive"]["trajectory_power"])[..., TARGET])   # (key, arm)
    same = dict(bold_power=float(np.max(np.abs(arr(EX["original"]["trajectory_power"])[..., TARGET] - powC["bold"][:, 0]))),
                fc_row_mean=float(np.max(np.abs(arr(EX["endpoints"]["fc_row_mean_original"]["per_key"]) - arr(EC["endpoints"]["fc_row_mean_by_state"]["per_key"])[:, 0]))),
                negative_log_power=float(np.max(np.abs(arr(EX["endpoints"]["negative_log_power_original"]["per_key"]) - arr(EC["endpoints"]["negative_log_power_by_state"]["per_key"])[:, 0]))))
    assert max(same.values()) == 0.0, "the original-tonic operands of the extension are not the T0 cells of the completed report"
    ref = {q: powC[q][:, 0, ac_.index("native")] for q in powC}                 # the original tonic input without field, per key
    for st in STATES:
        for a in ARMS:
            p = {q: (powX[q][:, ax_.index(a)] if st == "Tm1" else powC[q][:, C["design"]["states"].index(st), ac_.index(a)]) for q in powC}
            cells[(st, a)] = dict(state=st, arm=a, shift=SHIFT[st], u=U[a], total=SHIFT[st] + U[a], power=p, ratio={q: p[q] / ref[q] for q in p})
    # ---- declared log effects with their intervals, from the reports
    ep = EX["endpoints"]; ec = EC["endpoints"]
    for a, nm in (("neg050", "negative"), ("pol050", "positive")):
        e = ep[f"{nm}_log_power_lowered"]; cells[("Tm1", a)]["L"] = dict(per_key=arr(e["per_key"]), mean=e["mean"], ci=e["ci95"])
        e = ec[f"{nm}_log_power_by_state"]
        for s, st in enumerate(("T0", "T1", "T2")):
            cells[(st, a)]["L"] = dict(per_key=arr(e["per_key"])[:, s], mean=e["mean"][s], ci=[e["ci95"][0][s], e["ci95"][1][s]])
    for st in STATES:                                                           # the declared log effect is the log of the ratio of the trajectory powers of this page
        for a in ("neg050", "pol050"):
            assert np.max(np.abs(cells[(st, a)]["L"]["per_key"] - np.log(cells[(st, a)]["power"]["bold"] / cells[(st, "native")]["power"]["bold"]))) < 1e-12
    fc = {"Tm1": dict(per_key=arr(ep["fc_row_mean_lowered"]["per_key"]), mean=ep["fc_row_mean_lowered"]["mean"], ci=ep["fc_row_mean_lowered"]["ci95"])}
    e = ec["fc_row_mean_by_state"]
    for s, st in enumerate(("T0", "T1", "T2")):
        fc[st] = dict(per_key=arr(e["per_key"])[:, s], mean=e["mean"][s], ci=[e["ci95"][0][s], e["ci95"][1][s]])
    # ---- mean rate and rate SD at the target: the report of the extension for the lowered and the original input, the archives for the raised inputs
    diag = {(r["state"], r["arm"], r["key"]): r for st in ("lowered", "original") for r in X["diagnostics"][st]}; done = {}; read = 0; cross = 0.0
    for ph in ("base", "arm"):
        done.update({r["job"]: (ph, r["npz_sha256"]) for r in json.load(open(os.path.join(LONG, ph, "ledger.json")))["rows"] if r.get("kind") == "job_done"})
    for st in STATES:
        for a in ARMS:
            sd = []; mr = []
            for d, k in enumerate(keys):
                if (st, a, k) in diag:
                    sd.append(float(np.mean(diag[(st, a, k)]["rate_sd"]))); mr.append(float(np.mean(diag[(st, a, k)]["mean_rate"])))
                if st != "Tm1":                                                 # the archive, at the hash of its ledger; for T0 it must give the numbers of the report
                    cid = C["design"]["ids"][d][C["design"]["states"].index(st)][ac_.index(a)]; ph, want = done[cid]; ap = os.path.join(LONG, ph, "records", cid + ".npz")
                    assert sha(ap) == want, f"archive of {cid} is not at the hash its ledger names"
                    with np.load(ap, allow_pickle=False) as z:
                        w = z["rate_window"][:, TARGET, :2].astype(float)
                    assert w.shape == (10, 2); read += 1
                    if (st, a, k) in diag:
                        cross = max(cross, float(np.max(np.abs(w[:, 1] - np.array(diag[(st, a, k)]["rate_sd"])))), float(np.max(np.abs(w[:, 0] - np.array(diag[(st, a, k)]["mean_rate"])))))
                    else:
                        sd.append(float(w[:, 1].mean())); mr.append(float(w[:, 0].mean()))
            cells[(st, a)]["rate_sd"] = np.array(sd); cells[(st, a)]["mean_rate"] = np.array(mr)
    # ---- the mean drive of the zero-field record of every tonic input and key (the normalization of its BOLD signal), from the archives at the hashes of their ledgers
    lowdone = {r["job"]: r["npz_sha256"] for r in json.load(open(os.path.join(LOW, "base", "ledger.json")))["rows"] if r.get("kind") == "job_done"}; lowid = {b["key"]: b["id"] for b in cfg["baselines"]}
    for st in STATES:
        mu = []
        for d, k in enumerate(keys):
            if st == "Tm1":
                cid = lowid[k]; ap = os.path.join(LOW, "base", "records", cid + ".npz"); want = lowdone[cid]
            else:
                cid = C["design"]["ids"][d][C["design"]["states"].index(st)][ac_.index("native")]; ap = os.path.join(LONG, "base", "records", cid + ".npz"); want = done[cid][1]
            assert sha(ap) == want, f"archive of {cid} is not at the hash its ledger names"
            with np.load(ap, allow_pickle=False) as z:
                mu.append(float(z["mean_drive"][-1, TARGET]))
            read += 1
        cells[(st, "native")]["mean_drive"] = np.array(mu)
    kappa = {st: gm(cells[(st, "native")]["power"]["bold"] * cells[(st, "native")]["mean_drive"] ** 2 / cells[(st, "native")]["power"]["drive"]) for st in STATES}
    facts = dict(keys=keys, extension_report=dict(file=os.path.relpath(xp, ROOT), sha256=sha(xp), created=X["created"]), completed_report=dict(file=os.path.relpath(cp, ROOT), sha256=sha(cp)),
                 recompute=dict(file=os.path.relpath(rc_p, ROOT), largest=rc["largest"], pass_all=rc["pass_all"]), original_operands_equal_T0_of_the_completed_report=same, archives_read=read,
                 largest_difference_archive_against_report_at_T0=cross, mean_drive_of_the_zero_field_record_per_s={st: float(np.mean(cells[(st, "native")]["mean_drive"])) for st in STATES},
                 bold_power_times_squared_mean_drive_over_drive_power=kappa, its_largest_relative_spread_across_tonic_inputs=float(max(kappa.values()) / min(kappa.values()) - 1), releases=dict(base=X["admission"]["base"]["release"], arm=X["admission"]["arm"]["release"]), resamples=EX["bootstrap"]["resamples"])
    return cells, fc, EX, facts


def components(cells):
    """The target's BOLD fluctuation power in 0.01-0.1 Hz split into its archived components, for every record of the twelve cells. The worker
    stores the band coefficients of the reference-normalized BOLD signal (cn_coef) and of the BOLD model applied separately to the local
    term (270 r + p)/mu - 1 and to the incoming term C/mu (cn_component_coef); the total is their sum, so its power is the power of the
    local component plus that of the incoming component plus their cross term. Checked here on every record: the closure of the
    coefficients, and that the archived window power is one constant times the sum of the squared band coefficients. Levels are stated
    in units of the drive, by multiplying with the squared mean drive mu of the normalization, relative to the total of the record at the
    original tonic input without field and of the same key."""
    cfg = json.load(open(os.path.join(LOW, "low_tonic_config.json"))); C = json.load(open(os.path.join(ROOT, cfg["reference"]["report"]["file"]))); keys = C["design"]["keys"]; ac_ = C["design"]["arms"]; sts = C["design"]["states"]; done = {}
    for root in (LONG, LOW):
        for ph in ("base", "arm"):
            done.update({r["job"]: (os.path.join(root, ph, "records", r["job"] + ".npz"), r["npz_sha256"]) for r in json.load(open(os.path.join(root, ph, "ledger.json")))["rows"] if r.get("kind") == "job_done"})
    lowbase = {b["key"]: b["id"] for b in cfg["baselines"]}; lowarm = {(a["key"], a["arm"]): a["id"] for a in cfg["arms_planned"]}
    cid = lambda st, a, d: ((lowbase[keys[d]] if a == "native" else lowarm[(keys[d], a)]) if st == "Tm1" else C["design"]["ids"][d][sts.index(st)][ac_.index(a)])
    raw = {}; closure = 0.0; const = []
    for st in STATES:
        for a in ARMS:
            rows = []
            for d in range(len(keys)):
                ap, want = done[cid(st, a, d)]; assert sha(ap) == want, f"archive of {cid(st, a, d)} is not at the hash its ledger names"
                with np.load(ap, allow_pickle=False) as z:
                    F = z["cn_coef"][:, 0, TARGET, :]; Lc = z["cn_component_coef"][0, :, TARGET, :]; Ic = z["cn_component_coef"][1, :, TARGET, :]; P = z["cn_power"][:, 0, TARGET].astype(float); mu = float(z["cn_mu"][TARGET])
                tot = np.sum(np.abs(F) ** 2, axis=1); closure = max(closure, float(np.max(np.abs(F - (Lc + Ic))) / np.max(np.abs(F)))); const += (P / tot).tolist()
                rows.append(dict(total=float(tot.sum()), local=float(np.sum(np.abs(Lc) ** 2)), incoming=float(np.sum(np.abs(Ic) ** 2)), cross=float(2 * np.real(np.sum(Lc * np.conj(Ic)))), mu=mu))
            raw[(st, a)] = rows
    ref = raw[("T0", "native")]; out = {}
    for (st, a), rows in raw.items():
        share = {q: float(np.mean([r[q] / r["total"] for r in rows])) for q in ("local", "incoming", "cross")}
        level = {q: np.array([r[q] * r["mu"] ** 2 / (o["total"] * o["mu"] ** 2) for r, o in zip(rows, ref)]) for q in ("local", "incoming", "cross", "total")}
        out[(st, a)] = dict(state=st, arm=a, total_mv=cells[(st, a)]["total"], share=share, level={q: (gm(v) if q != "cross" else float(np.mean(v))) for q, v in level.items()}, level_range={q: [float(v.min()), float(v.max())] for q, v in level.items()})
    inc = [c["level"]["incoming"] for c in out.values()]; rng = [x for c in out.values() for x in c["level_range"]["incoming"]]
    facts = dict(records=sum(len(v) for v in raw.values()), largest_relative_closure_error=closure, window_power_over_sum_of_squared_coefficients=[min(const), max(const)],
                 incoming_level_over_cells=[min(inc), max(inc)], incoming_level_over_records=[min(rng), max(rng)])
    return out, facts


def figure(cells, fc):
    plt.rcParams.update(CM.RC); FIG = (6.7, 5.45); fig = plt.figure(figsize=FIG); W, H = FIG; A = lambda x, y, w, h: fig.add_axes([x / W, y / H, w / W, h / H])
    a = A(0.68, 3.35, 2.5, 1.75); b = A(4.05, 3.35, 2.5, 1.75); c1 = A(0.68, 1.8, 2.5, 0.8); c2 = A(0.68, 0.86, 2.5, 0.8); d = A(4.05, 0.86, 2.5, 1.74)
    title = lambda ax, t: ax.set_title(t, loc="left", fontweight="bold", color=INK, pad=5)
    def frame(ax, by_state):
        ax.tick_params(length=3, color=SECOND); ax.grid(axis="y", color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)
        if by_state:
            ax.axvspan(-1.42, -0.58, color=SHADE, lw=0, zorder=0); ax.set_xlim(-1.5, 2.5); ax.set_xticks([-1, 0, 1, 2]); ax.set_xticklabels(["−1", "0", "+1", "+2"])
        else:
            ax.set_xlim(-1.8, 2.8); ax.set_xticks([-1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 2.5]); ax.set_xticklabels(["−1.5", "−1", "−0.5", "0", "0.5", "1", "1.5", "2", "2.5"])
    def logticks(ax, ticks, lo, hi):
        ax.set_yscale("log"); ax.set_ylim(lo, hi); ax.set_yticks(ticks); ax.set_yticklabels([f"{t:g}" for t in ticks]); ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    # ---- a: the declared log effects, drawn as ratios
    frame(a, True); a.axhline(1.0, color=MUTED, lw=0.8, zorder=1)
    for st in STATES:
        for arm, off in (("neg050", -0.13), ("pol050", 0.13)):
            c = cells[(st, arm)]; x = c["shift"] + off; r = np.exp(c["L"]["per_key"]); jit = np.linspace(-0.07, 0.07, r.size)
            a.plot(x + jit, r, ".", color=COL[arm], ms=3.2, alpha=0.45, mew=0, zorder=2)
            a.plot([x, x], np.exp(c["L"]["ci"]), color=COL[arm], lw=1.6, zorder=3, solid_capstyle="butt"); a.plot([x], [np.exp(c["L"]["mean"])], MK[arm], color=COL[arm], ms=6.2, mec="white", mew=0.6, zorder=4)
    logticks(a, [0.4, 0.6, 0.8, 1, 1.5, 2], 0.36, 2.15); a.set_ylabel("Power with field / without"); a.set_xlabel("Tonic shift of the target (mV-equivalent)"); title(a, "a  Slow BOLD power: response to the field")
    a.text(-1.0, 2.0, "new", ha="center", va="top", fontsize=7.5, color=SECOND)
    # ---- b, c: against the total shift; the three cells of one tonic input are joined
    def against_total(ax, value, agg=gm):
        for st in STATES:
            xs = [cells[(st, arm)]["total"] for arm in ARMS]; ys = [agg(value(cells[(st, arm)])) for arm in ARMS]; ax.plot(xs, ys, color=MUTED, lw=0.8, zorder=2)
        for st in STATES:
            for arm in ARMS:
                c = cells[(st, arm)]; v = value(c)
                ax.plot([c["total"]] * 2, [v.min(), v.max()], color=COL[arm], lw=1.2, zorder=3); ax.plot([c["total"]], [agg(v)], MK[arm], color=COL[arm], ms=5.6, mec="white", mew=0.6, zorder=4, clip_on=False)
    frame(b, False); against_total(b, lambda c: c["rate_sd"], agg=lambda v: float(np.mean(v))); logticks(b, [0.05, 0.1, 0.2, 0.5], 0.036, 0.75); b.set_ylabel("SD of the firing rate (s$^{-1}$)"); b.set_xlabel("Tonic shift plus polarization (mV-equivalent)")
    title(b, "b  Fast fluctuation of the target")
    for st, lab, dx, dy in (("Tm1", "tonic −1", 0.0, 0.62), ("T0", "0", 0.14, 0.8), ("T1", "+1", 0.0, 1.22), ("T2", "+2", 0.0, 1.22)):
        c = cells[(st, "native")]; b.text(c["total"] + dx, float(np.mean(c["rate_sd"])) * dy, lab, ha="center", va="center", fontsize=7.5, color=SECOND)
    frame(c1, False); against_total(c1, lambda c: c["ratio"]["bold"]); logticks(c1, [0.3, 0.5, 1, 2], 0.22, 2.6); c1.tick_params(labelbottom=False); title(c1, "c  Slow power, relative to tonic 0 without field")
    c1.text(0.03, 0.9, "BOLD", transform=c1.transAxes, ha="left", va="top", fontsize=7.5, color=SECOND)
    frame(c2, False); against_total(c2, lambda c: c["ratio"]["rate"]); logticks(c2, [0.1, 0.3, 1, 3], 0.03, 4.2); c2.set_xlabel("Tonic shift plus polarization (mV-equivalent)")
    c2.text(0.03, 0.9, "Firing rate", transform=c2.transAxes, ha="left", va="top", fontsize=7.5, color=SECOND)
    fig.text(0.13 / W, (0.86 + 1.74 / 2) / H, "Power / power at tonic 0", rotation=90, ha="center", va="center", fontsize=8.5, color=INK)
    # ---- d: the FC polarity contrast of the target row
    frame(d, True); d.axhline(0.0, color=MUTED, lw=0.8, zorder=1)
    for st in STATES:
        f = fc[st]; x = SHIFT[st]; jit = np.linspace(-0.09, 0.09, f["per_key"].size)
        d.plot(x + jit, f["per_key"], ".", color=INK, ms=3.2, alpha=0.4, mew=0, zorder=2); d.plot([x, x], f["ci"], color=INK, lw=1.6, zorder=3, solid_capstyle="butt"); d.plot([x], [f["mean"]], "s", color=INK, ms=5.4, mec="white", mew=0.6, zorder=4)
    d.set_ylim(-0.105, 0.008); d.set_yticks([-0.1, -0.075, -0.05, -0.025, 0]); d.set_yticklabels(["−0.1", "−0.075", "−0.05", "−0.025", "0"]); d.set_ylabel("Mean difference of correlation"); d.set_xlabel("Tonic shift of the target (mV-equivalent)")
    title(d, "d  FC of the target: +0.5 mV minus −0.5 mV"); d.text(-1.0, -0.006, "new", ha="center", va="top", fontsize=7.5, color=SECOND)
    h = [Line2D([], [], marker="v", color="none", mfc=BLUE, mec="white", mew=0.6, ms=6.5, label="−0.5 mV at the target"), Line2D([], [], marker="o", color="none", mfc=INK, mec="white", mew=0.6, ms=6, label="no field"),
         Line2D([], [], marker="^", color="none", mfc=AMBER, mec="white", mew=0.6, ms=6.5, label="+0.5 mV at the target"), Line2D([], [], marker="s", color="none", mfc=INK, mec="white", mew=0.6, ms=5.6, label="FC contrast (d)"),
         Line2D([], [], marker=".", color="none", mfc=SECOND, mec="none", ms=6, alpha=0.6, label="one starting state (a, d)")]
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.012), ncol=5, frameon=False, handletextpad=0.3, columnspacing=1.3)
    return fig


def page(path, title, by, cap, pdf):
    with open(path, "w") as f:
        f.write("% generated by state_page.py; do not edit\n\\documentclass[10pt]{article}\n\\usepackage[a4paper,left=15mm,right=15mm,top=12mm,bottom=12mm]{geometry}\n\\usepackage{fontspec}\n\\usepackage{amsmath}\n\\usepackage{graphicx}\n"
                "\\setlength{\\parindent}{0pt}\\setlength{\\parskip}{3pt}\n\\pagestyle{empty}\n\\begin{document}\n{\\large\\bfseries " + title.replace("−", "$-$") + "}\\\\[2pt]\n{\\small " + by + "}\n\n\\begin{center}\n\\includegraphics[width=170mm]{" + pdf + "}\n\\end{center}\n\\vspace{-6pt}\n{\\footnotesize "
                + cap.replace("−", "$-$") + "\\par}\n\\end{document}\n")


def readme(S, cells, fc, comp):
    """The note beside the page. Every number is a field of the summary S or of the cells; the sentences are typed here."""
    f = S["sources"]; P = S["primary"]; R = S["ratios"]; O = S["overlaps"]; D = S["largest_relative_difference_at_a_shared_total_shift"]; sh = S["local_share_of_drive_power_percent"]; mu = f["mean_drive_of_the_zero_field_record_per_s"]
    iv = lambda t, d=2: f"{n_(t[0], d)} ({n_(t[1], d)} to {n_(t[2], d)})"; lab = {"Tm1": "−1", "T0": "0", "T1": "+1", "T2": "+2"}; cf = S["components"]["checks"]; sd0 = lambda st: float(np.mean(cells[(st, "native")]["rate_sd"])); mr0 = lambda st: float(np.mean(cells[(st, "native")]["mean_rate"]))
    down = lambda st: abs(100 * (R[f"{st} -0.5 mV"][0] - 1)); up = lambda st: abs(100 * (R[f"{st} +0.5 mV"][0] - 1))
    out = [f"# With the tonic input lowered by 1 mV-equivalent, −0.5 mV lowers the target's slow BOLD power by {down('Tm1'):.0f}% instead of {down('T0'):.0f}%, and +0.5 mV raises it by {up('Tm1'):.0f}% instead of {up('T0'):.0f}%", "",
           f"Klaus, {S['generated']}, for K. Generated by `state_page.py` from the report of the extension (`{f['extension_report']['file']}`, SHA-256 {f['extension_report']['sha256'][:16]}…), the report of the completed study "
           f"(`{f['completed_report']['file']}`, SHA-256 {f['completed_report']['sha256'][:16]}…) and {f['archives_read']} accepted archives read at the hashes of their ledgers. No simulation. The records at the lowered input come from the releases "
           f"{f['releases']['base']} and {f['releases']['arm']}, which the Klaus session wrote on K's instruction; Kaiti has not reviewed them, and her review decides whether they are admitted. The page is `state_page.pdf`, with its caption on the same page.", "",
           "The model is the accepted noise-free network of 82 parcels and the target is parcel 25, left rostral middle frontal cortex. A tonic shift is a change of the target's tonic input, written in mV-equivalent: 30.77 inputs per second, the steady input "
           "that polarizes the pyramidal population by 1 mV. The field is a steady offset of −0.5 or +0.5 mV of the pyramidal membrane potential of the target. Each cell holds eight records of 11,000 s from the same eight starting states. "
           "Slow BOLD power is the target's BOLD fluctuation power in 0.01–0.1 Hz, the mean of ten 1000-s windows.", "",
           "## At the lowered input the response to −0.5 mV is small, and the response to +0.5 mV is close to that at the original input", "",
           "The ratio is the slow BOLD power with the field divided by that without field at the same tonic input and starting state, as a geometric mean over the eight starting states with its 95% percentile interval "
           f"({f['resamples']:,} resamples of the starting states). The first row is new; the others are the completed study.", "",
           "| Tonic shift (mV-equivalent) | Ratio for −0.5 mV | Ratio for +0.5 mV | Mean firing rate without field (1/s) | SD of the firing rate without field (1/s) | FC contrast, +0.5 mV minus −0.5 mV |", "|---:|---|---|---:|---:|---|"]
    for st in STATES:
        out.append(f"| {lab[st]} | {iv(R[f'{st} -0.5 mV'])} | {iv(R[f'{st} +0.5 mV'])} | {mr0(st):.3f} | {sd0(st):.3f} | {iv(S['fc_row_mean'][st], 3)} |")
    pk = P["power_interaction_per_key"]; e = P["fc_edges_with_interval_excluding_zero"]
    out += ["", f"The declared primary contrast for the power is the difference of the natural logarithms of the −0.5-mV ratios, shift −1 minus shift 0: {iv(P['power_interaction'], 3)}, with all eight starting states between {n_(min(pk), 2)} and {n_(max(pk), 2)}. "
                f"The declared secondary contrast, the same difference for +0.5 mV, is {iv(P['positive_power_interaction'], 3)}; its interval reaches zero. The FC contrast is the mean over the 81 edges of the target's row of the difference of BOLD correlation "
                f"between the +0.5-mV and the −0.5-mV record. Its declared contrast between the two tonic inputs is {iv(P['fc_row_mean_interaction'], 3)}, and {e['all']} of the {e['edges']} edges have a pointwise interval that excludes zero "
                f"({e['negative']} negative, {e['positive']} positive); no familywise claim is made. A recomputation of the declared endpoints by a second route agrees with the report within {f['recompute']['largest']:.0e}; both have one author.", "",
            "## At the three total shifts reached from two tonic inputs, the firing of the target agrees", "",
            "The rest of this note is descriptive and no declared endpoint. One total shift (tonic shift plus polarization) is reached from two tonic inputs in three places. The two cells of such a pair share the starting states and the steady total input once the field is on; "
            "they differ in how the total is reached (a tonic input present from the start, or a polarization ramped on between 400 and 600 s) and in the record whose mean drive normalizes their BOLD signal.", "",
            "| Total shift (mV-equivalent) | Reached as | Mean firing rate (1/s) | SD of the firing rate (1/s) | Ratio of the slow power of the rate | Ratio of the slow BOLD power |", "|---:|---|---|---|---:|---:|"]
    for o in O:
        a, b = o["from_states"]; out.append(f"| {n_(o['total_mv'], 1)} | shift {lab[a]} with +0.5 mV, shift {lab[b]} with −0.5 mV | {o['mean_rate'][0]:.5f}, {o['mean_rate'][1]:.5f} | {o['rate_sd'][0]:.4f}, {o['rate_sd'][1]:.4f} | {o['rate_power_ratio']:.3f} | {o['bold_power_ratio']:.3f} |")
    k = f["bold_power_times_squared_mean_drive_over_drive_power"]
    out += ["", f"The SD of the firing rate agrees within {100 * D['rate_sd']:.1f}% and the slow power of the rate within {100 * D['rate_power']:.1f}%. The slow BOLD power does not agree (up to {100 * D['bold_power']:.0f}% apart). The BOLD "
                "signal of a record is computed from its drive divided by the mean drive of the record without field at the same tonic input, and that mean contains the tonic input itself ("
                + ", ".join(f"{mu[st]:.1f} per second at the shift {lab[st]}" for st in STATES) + "). "
                f"Across the four tonic inputs, the slow BOLD power times the squared mean drive, divided by the slow power of the drive, is one constant within {100 * f['its_largest_relative_spread_across_tonic_inputs']:.2f}% "
                f"({', '.join(f'{k[st]:.5f}' for st in STATES)}), and at the three shared totals the squared ratio of the two mean drives times the ratio of the drive powers gives the ratio of the BOLD powers within "
                f"{100 * max(abs(o['bold_power_ratio_from_the_mean_drives'] / o['bold_power_ratio'] - 1) for o in O):.1f}%. The normalization therefore accounts for the difference. Within one tonic input the normalization is common to the three records, and the ratios of the table above equal the corresponding ratios of the slow power of the drive within {100 * S['largest_relative_difference_of_the_bold_ratio_from_the_drive_ratio']:.1f}%; "
                "a comparison of BOLD power between tonic inputs carries the factor of the squared mean drive.", "",
            "## Across the nine total shifts the SD of the firing rate rises throughout, and the slow power of the rate is largest at +1", "",
            "Against the total shift, from −1.5 to +2.5 mV-equivalent, the SD of the firing rate (the total fluctuation of the rate about its window mean, not the amplitude of one gamma line) rises from each total shift to the next, from "
            f"{float(np.mean(cells[('Tm1', 'neg050')]['rate_sd'])):.3f} to {float(np.mean(cells[('T2', 'pol050')]['rate_sd'])):.3f} per second. The slow power of the firing rate, relative to the shift 0 without field, is "
            + ", ".join(f"{gm(cells[(st, a)]['ratio']['rate']):.2f} at {n_(cells[(st, a)]['total'], 1)}" for st, a in (("Tm1", "neg050"), ("Tm1", "native"), ("T0", "neg050"), ("T0", "native"), ("T0", "pol050"), ("T1", "native"), ("T1", "pol050"), ("T2", "native"), ("T2", "pol050")))
            + ": it is largest at +1 and smaller on both sides. The slow power of the drive, which the BOLD signal reads, falls less on the low side: "
            + ", ".join(f"{gm(cells[(st, a)]['ratio']['drive']):.2f} at {n_(cells[(st, a)]['total'], 1)}" for st, a in (("Tm1", "neg050"), ("Tm1", "native"), ("T0", "neg050"), ("T0", "native")))
            + ".", "",
            f"## The slow power that the target receives from the network stays between {cf['incoming_level_over_cells'][0]:.2f} and {cf['incoming_level_over_cells'][1]:.2f} of the original total in all twelve cells; the target's own term carries the change", "",
            "The drive of the BOLD model is 270 times the filtered firing rate of the target plus its tonic input (the local term) plus the input from the other parcels (the incoming term). The worker archives the BOLD model applied to each term separately, "
            f"and the two components add up to the total (largest relative difference {cf['largest_relative_closure_error']:.0e} over {cf['records']} records), so the slow BOLD power of a record is the power of the local component, plus that of the incoming component, "
            "plus their cross term. The table gives the three as fractions of the record's own total (means over starting states), and the local and incoming power in units of the drive relative to the total at the shift 0 without field "
            "(geometric means over starting states).", "",
            "| Total shift (mV-equivalent) | Cell | Local share | Incoming share | Cross-term share | Local power / total at shift 0 | Incoming power / total at shift 0 |", "|---:|---|---:|---:|---:|---:|---:|"]
    for (st, a), c in sorted(comp.items(), key=lambda kv: (kv[1]["total_mv"], SHIFT[kv[0][0]])):
        out.append(f"| {n_(c['total_mv'], 1)} | shift {lab[st]}, {'no field' if a == 'native' else ('−0.5 mV' if a == 'neg050' else '+0.5 mV')} | {100 * c['share']['local']:.0f}% | {100 * c['share']['incoming']:.0f}% | {n_(100 * c['share']['cross'], 0)}% | {c['level']['local']:.3f} | {c['level']['incoming']:.3f} |")
    lo = comp[("Tm1", "native")]; o0 = comp[("T0", "native")]; lm = comp[("Tm1", "neg050")]; om = comp[("T0", "neg050")]; L_ = lambda c, q: c["level"][q]
    out += ["", f"The incoming power lies between {cf['incoming_level_over_cells'][0]:.2f} and {cf['incoming_level_over_cells'][1]:.2f} of the original total in every cell ({cf['incoming_level_over_records'][0]:.2f} to {cf['incoming_level_over_records'][1]:.2f} over the single records), "
                f"while the local power runs from {min(c['level']['local'] for c in comp.values()):.2f} to {max(c['level']['local'] for c in comp.values()):.2f}. At the shift 0 without field the local component alone is {100 * o0['share']['local']:.0f}% of the slow BOLD power of the target; "
                f"at the shift −1 it is {100 * lo['share']['local']:.0f}%, with {100 * lo['share']['incoming']:.0f}% for the incoming component alone and {100 * lo['share']['cross']:.0f}% for the cross term. "
                f"A polarization of −0.5 mV lowers the local power from {L_(lo, 'local'):.3f} to {L_(lm, 'local'):.3f} at the shift −1 and from {L_(o0, 'local'):.3f} to {L_(om, 'local'):.3f} at the shift 0, while the incoming power goes from {L_(lo, 'incoming'):.3f} to {L_(lm, 'incoming'):.3f} "
                f"and from {L_(o0, 'incoming'):.3f} to {L_(om, 'incoming'):.3f}. The total goes from {L_(lo, 'total'):.2f} to {L_(lm, 'total'):.2f} at the shift −1 and from {L_(o0, 'total'):.2f} to {L_(om, 'total'):.2f} at the shift 0. "
                "At the lowered input the target's own term still responds to the field, but it is a small part of a total whose incoming part stays where it is: this is the arithmetic behind the small response to −0.5 mV there. "
                "It is a decomposition of these records; it does not say how the incoming term would change if other parcels were shifted or polarized as well.", "",
            "## Limits", "",
            "The releases of the extension are unreviewed. The intervals describe eight starting states of a noise-free model and are no interval for subjects or sessions. The tonic state at −1 and its contrasts were declared after the results of the completed study. "
            "The descriptive quantities (SD of the rate, slow power against the total shift, the components of the BOLD power) carry no interval and were chosen after seeing the data.", "",
            "## Files", "",
            "- `state_page.pdf`: the page, figure and caption (`state_page.tex`, `state_figure.pdf`, `state_figure.png`).", "- `state_cells.csv`: the twelve cells with every value drawn.", "- `state_page.json`: the numbers of the title and caption, the sources with their hashes, the checks and the figure check "
            f"({len((S['figcheck'] or {}).get('findings') or [])} findings).", "- `state_page.py`: the generator. `manuscript/code/.venv/bin/python notes/2026-12-02_klaus_low_tonic_results/state_page.py`, then `xelatex state_page.tex` in this folder.", ""]
    return "\n".join(out)


def main():
    cells, fc, EX, facts = load(); comp, comp_facts = components(cells); stamp = time.strftime("%Y-%m-%d %H:%M:%S %Z"); fig = figure(cells, fc); checks = {}
    if os.path.isdir(CM.FIGCHECK):
        sys.path.insert(0, CM.FIGCHECK); import overlap
        checks = dict(placed_frac=round(CM.PLACED, 3), textwidth_in=round(CM.TEXTWIDTH_IN, 2), min_pt=6.0, findings=[str(x) for x in overlap.check(fig, placed_frac=CM.PLACED, name="state_page", min_pt=6.0, textwidth_in=CM.TEXTWIDTH_IN, check_clipping=True, quiet=True)])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(HERE, f"state_figure.{ext}"), dpi=200)
    plt.close(fig)
    # ---- the table of the cells
    rows = []
    for st in STATES:
        for arm in ARMS:
            c = cells[(st, arm)]; L = c.get("L"); bold = c["ratio"]["bold"]; rate = c["ratio"]["rate"]
            rows.append(dict(state=st, tonic_shift_mv=c["shift"], polarization_mv=c["u"], total_mv=c["total"], keys=len(bold),
                             log_effect_mean=(L["mean"] if L else ""), log_effect_ci_low=(L["ci"][0] if L else ""), log_effect_ci_high=(L["ci"][1] if L else ""),
                             ratio_mean=(float(np.exp(L["mean"])) if L else ""), ratio_ci_low=(float(np.exp(L["ci"][0])) if L else ""), ratio_ci_high=(float(np.exp(L["ci"][1])) if L else ""),
                             mean_rate_per_s=float(np.mean(c["mean_rate"])), rate_sd_per_s_mean=float(np.mean(c["rate_sd"])), rate_sd_per_s_min=float(c["rate_sd"].min()), rate_sd_per_s_max=float(c["rate_sd"].max()),
                             bold_power_to_T0_native_gm=gm(bold), bold_power_to_T0_native_min=float(bold.min()), bold_power_to_T0_native_max=float(bold.max()),
                             rate_power_to_T0_native_gm=gm(rate), rate_power_to_T0_native_min=float(rate.min()), rate_power_to_T0_native_max=float(rate.max()),
                             drive_power_to_T0_native_gm=gm(c["ratio"]["drive"]), local_share_of_drive_power=float(LOCAL_GAIN ** 2 * gm(c["power"]["rate"]) / gm(c["power"]["drive"]))))
    with open(os.path.join(HERE, "state_cells.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)
    R = {(r["state"], r["polarization_mv"]): r for r in rows}; ep = EX["endpoints"]; e = lambda k: (ep[k]["mean"], ep[k]["ci95"][0], ep[k]["ci95"][1]); iv = lambda t, d=3: f"{n_(t[0], d)} (95\\% interval {n_(t[1], d)} to {n_(t[2], d)})"
    rr = lambda st, u: (R[(st, u)]["ratio_mean"], R[(st, u)]["ratio_ci_low"], R[(st, u)]["ratio_ci_high"]); fcv = lambda st: (fc[st]["mean"], fc[st]["ci"][0], fc[st]["ci"][1])
    # ---- overlaps: one total shift reached from two tonic inputs
    over = []
    for lo, hi in (("Tm1", "T0"), ("T0", "T1"), ("T1", "T2")):
        p, q = cells[(lo, "pol050")], cells[(hi, "neg050")]
        over.append(dict(total_mv=p["total"], from_states=[lo, hi], rate_sd=[float(p["rate_sd"].mean()), float(q["rate_sd"].mean())], mean_rate=[float(p["mean_rate"].mean()), float(q["mean_rate"].mean())],
                         rate_power_ratio=gm(p["power"]["rate"]) / gm(q["power"]["rate"]), drive_power_ratio=gm(p["power"]["drive"]) / gm(q["power"]["drive"]), bold_power_ratio=gm(p["power"]["bold"]) / gm(q["power"]["bold"]),
                         bold_power_ratio_from_the_mean_drives=gm((cells[(hi, "native")]["mean_drive"] / cells[(lo, "native")]["mean_drive"]) ** 2 * p["power"]["drive"] / q["power"]["drive"])))
    dev = lambda key: max(abs(o[key] - 1) for o in over); sdd = max(abs(o["rate_sd"][0] / o["rate_sd"][1] - 1) for o in over)
    row = arr(ep["fc_row_interaction"]["mean"]); lo_, hi_ = arr(ep["fc_row_interaction"]["ci95"]); nz = int(np.sum((lo_ > 0) | (hi_ < 0))); neg = int(np.sum(hi_ < 0)); pos = int(np.sum(lo_ > 0))
    dp = e("power_interaction"); dpp = e("positive_power_interaction"); dr = e("fc_row_mean_interaction"); kneg = arr(ep["power_interaction"]["per_key"])
    t_m1n, t_m1p, t_0n, t_0p = rr("Tm1", -0.5), rr("Tm1", 0.5), rr("T0", -0.5), rr("T0", 0.5)
    title = (f"With the tonic input lowered by 1 mV-equivalent, −0.5 mV lowers the target's slow BOLD power by {pct(t_m1n[0])}\\% (by {pct(t_0n[0])}\\% at the original input) and +0.5 mV raises it by {pct(t_m1p[0])}\\% (by {pct(t_0p[0])}\\%)")
    by = (f"Klaus, {stamp}, for K. Saved results only, no simulation. Generator state\\_page.py; values in state\\_cells.csv beside it. Report of the extension SHA-256 {facts['extension_report']['sha256'][:16]}\\ldots; "
          f"report of the completed study SHA-256 {facts['completed_report']['sha256'][:16]}\\ldots. The records at the lowered input come from the releases {facts['releases']['base']} and {facts['releases']['arm']}, written on K's instruction and not yet reviewed by Kaiti.")
    share = lambda st, u: 100 * R[(st, u)]["local_share_of_drive_power"]
    cap = ("\\textbf{Figure. The target at four tonic inputs, without field and with a polarization of −0.5 or +0.5~mV.} The model is the accepted noise-free network of 82 parcels; the target is parcel 25, left rostral middle frontal cortex. "
           "Its tonic input is shifted by −1, 0, +1 or +2 mV-equivalent, where 1 mV-equivalent is 30.77 inputs per second, the steady input that polarizes the pyramidal population by 1~mV; a shift is a change of input, not a field dose. "
           "The field is a steady offset of the pyramidal membrane potential of the target, ramped on between 400 and 600~s. Each cell holds eight records of 11,000~s from the same eight starting states, scored in ten 1000-s windows from 1000~s. "
           "The shift −1 (shaded, `new') is the extension of December 1 to 2; the other shifts are the completed study. Blue downward triangles are −0.5~mV, black circles no field, orange upward triangles +0.5~mV. "
           "\\textbf{a}, the declared quantity: the target's BOLD fluctuation power in 0.01–0.1~Hz with the field, divided by that of the record without field at the same tonic input and starting state; both are "
           f"normalized by the mean drive of the record without field. Markers are geometric means over the starting states, bars 95\\% percentile intervals over {facts['resamples']:,} resamples of the starting states, small dots the "
           f"starting states. At the shift −1 the ratio is {iv(t_m1n, 2)} for −0.5~mV and {iv(t_m1p, 2)} for +0.5~mV; at the shift 0 it is {iv(t_0n, 2)} and {iv(t_0p, 2)}. The declared primary contrast, the difference of the natural logarithms of the "
           f"−0.5-mV ratios (shift −1 minus shift 0), is {iv(dp)}, with all eight starting states between {n_(float(kneg.min()), 2)} and {n_(float(kneg.max()), 2)}; for +0.5~mV it is {iv(dpp)}. "
           "\\textbf{b}, standard deviation of the target's firing rate about its window mean (the total fluctuation at all frequencies, not the amplitude of one gamma line) against the tonic shift plus the polarization: mean over records "
           f"and windows, with the range over starting states; gray lines join the three cells of one tonic input. Where one total shift is reached from two tonic inputs, the two markers coincide (within {100 * sdd:.1f}\\%). "
           "\\textbf{c}, slow fluctuation power in 0.01–0.1~Hz divided by that at the shift 0 without field and the same starting state: geometric mean and range over starting states. "
           f"Above, the BOLD signal. Each tonic input is normalized by the mean drive of its own record without field, which contains the tonic input, so the lines of two tonic inputs do not meet (up to {100 * dev('bold_power_ratio'):.0f}\\% apart at a shared "
           f"total shift). Below, the firing rate, which needs no normalization and agrees within {100 * dev('rate_power_ratio'):.1f}\\% at a shared total shift. "
           "\\textbf{d}, mean over the 81 edges of the target's row of the difference of BOLD correlation between the +0.5-mV and the −0.5-mV record of one starting state; markers, bars and dots as in a. "
           f"It is {iv(fcv('Tm1'))} at the shift −1 and {iv(fcv('T0'))} at the shift 0; the declared contrast between the two is {iv(dr)}, and {nz} of the 81 edges have a pointwise interval that excludes zero "
           f"({neg} negative, {pos} positive), without a familywise claim. "
           f"Panels b and c are descriptive and no declared endpoint. A recomputation of the declared endpoints by a second route agrees with the report within {facts['recompute']['largest']:.0e}. "
           "The intervals describe the eight starting states of a noise-free model, not subjects or sessions.")
    page(os.path.join(HERE, "state_page.tex"), title, by, cap, "state_figure.pdf")
    summary = dict(generated=stamp, script_sha256=sha(os.path.abspath(__file__)), sources=facts, figcheck=checks, title=title, primary=dict(power_interaction=dp, positive_power_interaction=dpp, fc_row_mean_interaction=dr, power_interaction_per_key=kneg.tolist(),
                   fc_edges_with_interval_excluding_zero=dict(all=nz, negative=neg, positive=pos, edges=int(row.size))), ratios={f"{st} {u:+g} mV": rr(st, u) for st in STATES for u in (-0.5, 0.5)}, fc_row_mean={st: fcv(st) for st in STATES},
                   overlaps=over, largest_relative_difference_at_a_shared_total_shift=dict(rate_sd=sdd, rate_power=dev("rate_power_ratio"), drive_power=dev("drive_power_ratio"), bold_power=dev("bold_power_ratio")),
                   largest_relative_difference_of_the_bold_ratio_from_the_drive_ratio=max(abs(gm(cells[(st, a)]["power"]["bold"] / cells[(st, "native")]["power"]["bold"]) / gm(cells[(st, a)]["power"]["drive"] / cells[(st, "native")]["power"]["drive"]) - 1) for st in STATES for a in ("neg050", "pol050")),
                   components=dict(checks=comp_facts, cells=[dict(state=c["state"], arm=c["arm"], total_mv=c["total_mv"], share=c["share"], level=c["level"], level_range=c["level_range"]) for c in comp.values()]),
                   local_share_of_drive_power_percent={f"{st} {u:+g} mV": share(st, u) for st in STATES for u in (-0.5, 0.0, 0.5)}, cells=rows)
    json.dump(summary, open(os.path.join(HERE, "state_page.json"), "w"), indent=1); open(os.path.join(HERE, "README.md"), "w").write(readme(summary, cells, fc, comp))
    print(json.dumps(dict(title=title.replace("\\%", "%"), figcheck=checks.get("findings"), archives_read=facts["archives_read"], overlaps=[{k: (v if not isinstance(v, float) else round(v, 4)) for k, v in o.items()} for o in over]), indent=1))


if __name__ == "__main__":
    main()
