"""Verify this repository and assert numbers that the paper prints against the recorded results.

Usage:  python3 reproduce.py [--strict] [--smoke]

Steps
  1. Every file is compared with its SHA-256 in MANIFEST.sha256.
  2. The unit tests that need nothing outside this repository run in a temporary copy.
  3. Figure 7 and Supplementary Figures S2 and S3 are regenerated in the temporary copy. For
     S3 the recomputed checks are compared with the recorded ones. For all three, the text of
     the new PDF is compared with the text of the figure the paper includes.
  4. Numbers printed in the paper (version 0.5.0) are asserted against the recorded result
     files. The table PRINTED below gives, for every number, its place in the paper, the value
     as printed, the rounding rule, and the file and field it is read from.
  5. Paired bootstrap intervals of Supplement S9 are recomputed from the values recorded for
     each initial state, with the seed and index rule of the recorded configuration.
  6. With --smoke, the noise-free 82-region network is integrated for five simulated seconds
     from the recorded case of initial condition 1401 (needs the files of fetch_inputs.py).

Nothing in the repository is rewritten. Step 4 needs only the standard library. A step whose
requirement is missing (NumPy, SciPy, Numba, Matplotlib, pdftotext, or the fetched inputs) is
reported as skipped; with --strict a skipped step is an error. The simulations themselves are
not rerun here: see README.md.
"""
from pathlib import Path
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile

if not __debug__:
    raise RuntimeError("Run without -O: the assertions must remain enabled.")

ROOT = Path(__file__).resolve().parent
STRICT = "--strict" in sys.argv[1:]
SMOKE = "--smoke" in sys.argv[1:]
NOTES = ROOT / "notes"
FIGURES = ROOT / "manuscript/figures"
done, skipped = [], []

SELF_CONTAINED_TESTS = (
    "test_linear_reference.py", "test_network_compare.py", "test_network_fields.py",
    "test_network_full.py", "test_network_refine.py", "test_noise_bridge.py",
    "test_noise_bridge_dt4.py", "test_noise_bridge_dt8.py", "test_noise_compare.py",
    "test_normal_form.py", "test_sl_compare.py", "test_synaptic_drive.py")
INPUTS = ("manuscript/code/data/sc_enigma82/strucMatrix_with_sctx.csv",
          "manuscript/code/data/sc_enigma82/strucLabels_with_sctx.csv",
          "manuscript/code/data/fc_enigma_hcp/funcMatrix_with_sctx.csv",
          "manuscript/code/data/fc_enigma_hcp/funcLabels_with_sctx.csv",
          "references/receptor_maps_hansen2022/5HT2a_cimbi_hc29_beliveau.csv")


def have(*modules):
    return all(importlib.util.find_spec(m) is not None for m in modules)


def load(path):
    return json.loads((ROOT / path).read_text())


def table(path):
    with (ROOT / path).open(newline="") as handle:
        return list(csv.DictReader(handle))


# ---------------------------------------------------------------- rounding rules -------------
def dec(x, n):
    """n decimals, trailing zeros dropped, as the paper prints (0.30 -> 0.3, 1.00 -> 1)."""
    s = f"{x:.{n}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def sig(x, n):
    """n significant digits in plain notation, trailing zeros dropped."""
    if x == 0:
        return "0"
    rounded = float(f"{x:.{n - 1}e}")
    return dec(rounded, max(n - 1 - math.floor(math.log10(abs(rounded))), 0))


def sci(x, n):
    """n significant digits and a decimal exponent: 1.3e-9 for 1.3 x 10^-9."""
    mantissa, exponent = f"{x:.{n - 1}e}".split("e")
    return f"{dec(float(mantissa), n - 1)}e{int(exponent)}"


RULES = {
    "0 decimals": lambda x: dec(x, 0), "1 decimal": lambda x: dec(x, 1),
    "2 decimals": lambda x: dec(x, 2), "3 decimals": lambda x: dec(x, 3),
    "2 significant": lambda x: sig(x, 2),
    "percent, 0 decimals": lambda x: dec(100 * x, 0), "percent, 1 decimal": lambda x: dec(100 * x, 1),
    "percent, 2 significant": lambda x: sig(100 * x, 2),
    "percent change, 0 decimals": lambda x: dec(100 * abs(x - 1), 0),
    "1 significant, exponent": lambda x: sci(x, 1), "2 significant, exponent": lambda x: sci(x, 2),
    "decade (rounded log10)": lambda x: dec(math.log10(x), 0),
    "count": lambda x: str(int(x)) if int(x) == x else repr(x),
}
PRINTED = []      # (place in the paper, value as printed, rounding rule, source file :: field, source value)


def add(place, printed, rule, source, value):
    PRINTED.append((place, printed, rule, source, value))


def span(place, low, high, rule, source, values):
    """A printed range low-high over a set of recorded values: both ends are asserted."""
    values = list(values)
    add(place + " (lower end)", low, rule, source, min(values))
    add(place + " (upper end)", high, rule, source, max(values))


def mean(values):
    values = list(values)
    return sum(values) / len(values)


# ================================================================ the printed numbers ========
def build_table():
    # ---- Table 1 (main text) and Supplement S1: operating points, from the archived cases
    plus = "notes/2026-10-22_klaus_natc/cases/s3b_q2nnative_a1_b-1.5_ell0.45_ic1401_dt0.25ms.json"
    minus = "notes/2026-10-22_klaus_noisyf/cases/s3b_q2mnative_a1_b0.5_ell0.6_c100_seed4101_dt0.25ms.json"
    cp, cm = load(plus), load(minus)
    for label, path, case, values in (("limit cycle", plus, cp, ("374", "-9.6", "324", "0.53")),
                                      ("damped", minus, cm, ("336", "6.4", "428", "0.47"))):
        add(f"Table 1, uniform input I, {label}", values[0], "0 decimals", f"{path} :: I", case["I"])
        add(f"Table 1, heterogeneity scale beta, {label}", values[1], "1 decimal", f"{path} :: beta", case["beta"])
        add(f"Table 1, coupling multiplier G, {label}", values[2], "0 decimals", f"{path} :: G", case["G"])
        add(f"Table 1, reference rate m, {label}", values[3], "2 decimals", f"{path} :: m", case["m"])
    add("Table 1, noise intensity, damped", "2.6", "1 decimal", f"{minus} :: noise.sigma_input", cm["noise"]["sigma_input"])
    add("Table 1, noise intensity, limit cycle (no noise entry in the case)", "0", "count", f"{plus} :: noise", int("noise" in cp))
    add("Supplement S1, beta/beta_H, limit cycle", "-1.5", "1 decimal", f"{plus} :: beta_over_H", cp["beta_over_H"])
    add("Supplement S1, beta/beta_H, damped", "0.5", "1 decimal", f"{minus} :: beta_over_H", cm["beta_over_H"])
    add("Table S3, beta_H, limit cycle", "6.4", "1 decimal", f"{plus} :: beta_H", cp["beta_H"])
    add("Table S3, beta_H, damped", "12.8", "1 decimal", f"{minus} :: beta / beta_over_H", cm["beta"] / cm["beta_over_H"])
    add("Section 3.4, least damped mode frequency (Hz)", "34", "0 decimals", f"{minus} :: leading_freq_hz", cm["leading_freq_hz"])
    add("Section 3.4, least damped mode decay rate (1/s)", "2.8", "1 decimal", f"{minus} :: damping", cm["damping"])
    modes = "notes/2026-12-02_klaus_mode_study/tables.json"
    row = next(r for r in load(modes)["continuation_het"] if abs(r["ell"] - 0.6) < 1e-12)
    add("Section 3.4, least damped mode frequency (Hz), linear study", "34", "0 decimals", f"{modes} :: continuation_het[ell=0.6].lead.freq_hz", row["lead"]["freq_hz"])
    add("Section 3.4, least damped mode decay rate (1/s), linear study", "2.8", "1 decimal", f"{modes} :: continuation_het[ell=0.6].lead.damping", row["lead"]["damping"])
    add("Section 3.4, modes oscillating in the infraslow band", "0", "count", f"{modes} :: continuation_het[ell=0.6].n_iso", row["n_iso"])

    # ---- Methods 2.1-2.2 and Supplement S1: benchmarks of the empirical target
    saved = "notes/2026-10-17_klaus_R1/fc_saved/fc_saved_scores.json"
    scores = load(saved)
    add("Methods 2.2, SC reference correlation", "0.26", "2 decimals", f"{saved} :: baselines.sc_pearson", scores["baselines"]["sc_pearson"])
    add("Supplement S1, constant target-mean Fisher-z RMSE", "0.19", "2 decimals", f"{saved} :: baselines.mean_only_rmse", scores["baselines"]["mean_only_rmse"])
    linear = scores["stationary_linear"]["s2_mu-4_a1_b0.5_ell0.6"]["bold"]
    add("Section 3.4, linearized network, empirical correlation", "0.21", "2 decimals", f"{saved} :: stationary_linear[s2_mu-4_a1_b0.5_ell0.6].bold.z_pearson", linear["z_pearson"])
    add("Section 3.4, linearized network, Fisher-z RMSE", "0.27", "2 decimals", f"{saved} :: stationary_linear[s2_mu-4_a1_b0.5_ell0.6].bold.z_rmse", linear["z_rmse"])
    sampling = "notes/2026-10-23_kaiti_synthesis/ping_linear_sampling.json"
    lin = load(sampling)
    by_n = {e["n"]: e for e in lin["ensembles"]}
    add("Supplement S7, expected FC of the linear benchmark, empirical correlation", "0.21", "2 decimals", f"{sampling} :: empirical_of_expected_fc", lin["empirical_of_expected_fc"])
    add("Supplement S7, independent Gaussian fields", "1200", "count", f"{sampling} :: draws", lin["draws"])
    for n, printed in ((1, "0.06"), (2, "0.09"), (6, "0.13")):
        add(f"Section 3.4 / Supplement S7, mean empirical correlation with {n} record(s)", printed, "2 decimals",
            f"{sampling} :: ensembles[n={n}].metrics.empirical_z_r.mean", by_n[n]["metrics"]["empirical_z_r"]["mean"])
    check = "notes/2026-10-23_kaiti_synthesis/ping_linear_windowcheck.json"
    wc = load(check)
    add("Supplement S7, draws of the independent window check", "240", "count", f"{check} :: draws", wc["draws"])
    add("Supplement S7, mean SC correlations agree within", "0.001", "upper bound", f"{check} :: individual_sc.mean and six_seed_sc.mean against {sampling}",
        max(abs(wc["individual_sc"]["mean"] - by_n[1]["metrics"]["r_sc"]["mean"]), abs(wc["six_seed_sc"]["mean"] - by_n[6]["metrics"]["r_sc"]["mean"])))

    # ---- Supplement S3: responses of the four-section low-pass of Eq. (8), evaluated from the formula
    def low_pass(f):
        return (1 + 1j * f / 5.0) ** -4
    add("Supplement S3, low-pass power gain at 41 Hz", "4.6e-8", "2 significant, exponent", "Eq. (8) with fc = 5 Hz and four sections", abs(low_pass(41.0)) ** 2)
    add("Supplement S3, ISF-band power retained by the low-pass exceeds", "0.998", "lower bound", "Eq. (8), smallest gain on 0.01-0.1 Hz", min(abs(low_pass(f)) ** 2 for f in (0.01, 0.1)))
    add("Supplement S3, power gain of the high-pass complement at 3.2 Hz", "1.9", "1 decimal", "Eq. (8), |1 - L|^2", abs(1 - low_pass(3.2)) ** 2)

    # ---- Section 3.1: generation (Fig. 2), coupled equilibrium, held-out waveform comparison
    gen = "manuscript/figures/jne/generation_data.json"
    g = load(gen)
    rows = g["table"]

    def pick(panel, group, arm, start):
        return [r["value"] for r in rows if r["panel"] == panel and r["group"] == group and r["arm"] == arm and r["quantity"].startswith(start)]
    for v in pick("A", "isolation", "isoref", "rate ISO power") + pick("A", "isolation", "isomean", "rate ISO power"):
        add("Section 3.1, isolated parcels, receiver ISF power, order of magnitude", "-28", "floor of log10", f"{gen} :: table[panel A, isolation]", v)
    for v in pick("A", "complementary", "native", "rate ISO power"):
        add("Section 3.1, native receiver ISF power", "8e-7", "1 significant, exponent", f"{gen} :: table[panel A, complementary, native]", v)
    for v in pick("A", "complementary", "lpass", "log10 regional ratio"):
        add("Section 3.1, low-pass receiver ISF power relative to native, decades", "-5", "0 decimals", f"{gen} :: table[panel A, complementary, lpass, log10 ratio]", v)
    medians = [v[1] for v in pick("C", "natc", "native", "held-out beat prediction score")]
    span("Section 3.1, native beat prediction, regional median score", "0.85", "0.86", "2 decimals", f"{gen} :: table[panel C, natc, native] median", medians)
    ratios = {(r["group"], r["signal"]): [] for r in g["ratios"]}
    for r in g["ratios"]:
        ratios[(r["group"], r["signal"])].append(math.log10(r["ratio"]))
    add("Section 3.1, carrier notch, incoming 25-60-Hz power, decades (median of four record-windows)", "-4.6", "1 decimal", f"{gen} :: ratios[natc, incoming] log10", statistics.median(ratios[("natc", "incoming")]))
    add("Section 3.1, carrier notch, receiver ISF power, decades (median of four record-windows)", "-2.1", "1 decimal", f"{gen} :: ratios[natc, receiver] log10", statistics.median(ratios[("natc", "receiver")]))
    for v in ratios[("beat", "receiver")]:
        add("Section 3.1, leaked-carrier rejection, receiver ISF power, decades", "-6", "0 decimals", f"{gen} :: ratios[beat, receiver] log10", v)
    t15 = "notes/2026-10-22_klaus_t15/diagnostics.json"
    spectrum = load(t15)["network_spectrum"]
    add("Section 3.1, unstable oscillatory mode pairs", "82", "count", f"{t15} :: network_spectrum.n_unstable_pairs", spectrum["n_unstable_pairs"])
    span("Section 3.1, frequencies of the unstable pairs (Hz)", "31", "43", "0 decimals", f"{t15} :: network_spectrum.leading_hz", spectrum["leading_hz"])
    add("Section 3.1, largest real part of the remaining eigenvalues (1/s)", "-124", "0 decimals", f"{t15} :: network_spectrum.next_real_after_164", spectrum["next_real_after_164"])
    wave = "notes/2026-12-02_klaus_beat_test/waveform_comparison.json"
    w = load(wave)
    eligible = [r for r in w["per_case"] if r["eligibility"] == "eligible"]
    add("Section 3.1, conditional reconstruction, median held-out R2", "0.84", "2 decimals", f"{wave} :: per_case[eligible].r2_conditional_full, median", statistics.median(r["r2_conditional_full"] for r in eligible))
    add("Section 3.1, family forecast, median held-out R2", "-0.005", "3 decimals", f"{wave} :: per_case[eligible].r2_family_forecast, median", statistics.median(r["r2_family_forecast"] for r in eligible))
    add("Section 3.1 / Supplement S6, eligible parcel-initialization pairs", "382", "count", f"{wave} :: per_case[eligible]", len(eligible))
    add("Supplement S6, parcel-initialization pairs", "656", "count", f"{wave} :: per_case", len(w["per_case"]))

    # ---- Figures 3, 5 and 6: recorded figure statistics
    fig = "manuscript/figures/jne/main_figure_data_without_sc.json"
    d = load(fig)
    add("Methods 2.1, distinct region pairs", "3321", "count", f"{fig} :: provenance.edge_count", d["provenance"]["edge_count"])
    sl = {(r["branch"], r["readout"]): r for r in d["fig3_sl"]}
    span("Section 3.2, first-order SL to PING BOLD ISF power ratio", "1.3e-9", "1.4e-9", "2 significant, exponent", f"{fig} :: fig3_sl[plus, X1].bold_power", sl[("plus", "X1")]["bold_power"])
    add("Section 3.2, quadratic readout, empirical correlation (mean of two windows)", "-0.02", "2 decimals", f"{fig} :: fig3_sl[plus, X2_local].empirical_window_scores", mean(sl[("plus", "X2_local")]["empirical_window_scores"]))
    add("Section 3.2, quadratic readout, FC-SC alignment is negative in every record-window", "0", "upper bound", f"{fig} :: fig3_sl[plus, X2_local].r_sc", max(sl[("plus", "X2_local")]["r_sc"]))
    span("Section 3.3, first-order SL, BOLD ISF power relative to PING (percent)", "92", "94", "percent, 0 decimals", f"{fig} :: fig3_sl[minus, X1].bold_power", sl[("minus", "X1")]["bold_power"])
    span("Section 3.3, first-order SL, receiver-rate ISF power relative to PING (percent)", "69", "72", "percent, 0 decimals", f"{fig} :: fig3_sl[minus, X1].rate_power", sl[("minus", "X1")]["rate_power"])
    span("Section 3.3, first-order SL, FC-SC alignment", "0.24", "0.27", "2 decimals", f"{fig} :: fig3_sl[minus, X1].r_sc", sl[("minus", "X1")]["r_sc"])
    add("Section 3.3, first-order SL, empirical correlation (mean of two windows)", "0.08", "2 decimals", f"{fig} :: fig3_sl[minus, X1].empirical_window_scores", mean(sl[("minus", "X1")]["empirical_window_scores"]))
    tr = d["fig4_transmission"]

    def arm(branch, name, key):
        return [r[key] for r in tr if r["branch"] == branch and r["arm"] == name]
    span("Section 3.1, high-pass transmission, receiver ISF power retained (percent)", "89", "98", "percent, 0 decimals", f"{fig} :: fig4_transmission[plus, hpass].rate_power_ratio", arm("plus", "hpass", "rate_power_ratio"))
    span("Section 3.3, low-pass transmission, receiver ISF power (percent of native)", "105", "107", "percent, 0 decimals", f"{fig} :: fig4_transmission[minus, lpass].rate_power_ratio", arm("minus", "lpass", "rate_power_ratio"))
    span("Section 3.3, low-pass transmission, BOLD ISF power (percent of native)", "101", "102", "percent, 0 decimals", f"{fig} :: fig4_transmission[minus, lpass].bold_power_ratio", arm("minus", "lpass", "bold_power_ratio"))
    span("Section 3.5, low-pass transmission, SC alignment, limit cycle", "0.47", "0.53", "2 decimals", f"{fig} :: fig4_transmission[plus, lpass].r_sc", arm("plus", "lpass", "r_sc"))
    for v in arm("plus", "lpass", "bold_power_ratio"):
        add("Section 3.5, low-pass transmission, BOLD ISF power relative to native, decade", "-5", "decade (rounded log10)", f"{fig} :: fig4_transmission[plus, lpass].bold_power_ratio", v)
    comp = {b: [r for r in d["fig5_components"] if r["branch"] == b] for b in ("plus", "minus")}

    def part(branch, key, index):
        return mean(r[key][index] for r in comp[branch])
    for index, printed, name in ((0, "81", "local"), (1, "8", "incoming"), (3, "11", "cross terms")):
        add(f"Section 3.5, limit cycle, {name} share of regional BOLD power (percent)", printed, "percent, 0 decimals", f"{fig} :: fig5_components[plus].power[{index}], mean of four", part("plus", "power", index))
    add("Section 3.5, limit cycle, total FC-SC correlation", "0.53", "2 decimals", f"{fig} :: fig5_components[plus].r_sc, mean of four", mean(r["r_sc"] for r in comp["plus"]))
    for index, printed, name in ((0, "0.13", "local"), (1, "0.09", "incoming"), (3, "0.31", "cross terms")):
        add(f"Section 3.5, limit cycle, {name} contribution to FC-SC correlation", printed, "2 decimals", f"{fig} :: fig5_components[plus].sc_contributions[{index}], mean of four", part("plus", "sc_contributions", index))
    for index, printed, rule, name in ((2, "46", "percent, 0 decimals", "direct noise"), (0, "9", "percent, 0 decimals", "local"),
                                       (1, "2.5", "percent, 2 significant", "incoming"), (3, "42", "percent, 0 decimals", "cross terms")):
        add(f"Section 3.5, damped, {name} share of regional BOLD power (percent)", printed, rule, f"{fig} :: fig5_components[minus].power[{index}], mean of four", part("minus", "power", index))
    for index, printed, name in ((0, "0.03", "local"), (1, "0.05", "incoming"), (3, "0.25", "cross terms")):
        add(f"Section 3.5, damped, {name} contribution to FC-SC correlation", printed, "2 decimals", f"{fig} :: fig5_components[minus].sc_contributions[{index}], mean of four", part("minus", "sc_contributions", index))
    add("Section 3.5, damped, direct-noise contribution to FC-SC correlation is zero to two decimals", "0", "2 decimals", f"{fig} :: fig5_components[minus].sc_contributions[2], mean of four", abs(part("minus", "sc_contributions", 2)))

    # ---- Sections 3.4 and 3.5: empirical scores of the transmission arms
    emp = "notes/2026-10-23_kaiti_synthesis/empirical_filter_scores.json"
    e = load(emp)["ensembles"]
    for place, key, field, printed in (
            ("Sections 3.2, 3.4 and 3.5, empirical correlation, limit cycle, native", "plus_native", "mean_z_pearson", "0.18"),
            ("Sections 3.3, 3.4 and 3.5, empirical correlation, damped, native", "minus_native", "mean_z_pearson", "0.1"),
            ("Sections 3.4 and 3.5, Fisher-z RMSE, limit cycle, native", "plus_native", "mean_z_rmse", "0.23"),
            ("Sections 3.4 and 3.5, Fisher-z RMSE, damped, native", "minus_native", "mean_z_rmse", "0.25"),
            ("Section 3.5, empirical correlation, limit cycle, high-pass", "plus_hpass", "mean_z_pearson", "0.04"),
            ("Section 3.5, Fisher-z RMSE, limit cycle, high-pass", "plus_hpass", "mean_z_rmse", "0.28"),
            ("Section 3.5, Fisher-z RMSE, damped, high-pass", "minus_hpass", "mean_z_rmse", "0.28"),
            ("Section 3.5, empirical correlation, limit cycle, low-pass", "plus_lpass", "mean_z_pearson", "-0.02")):
        add(place, printed, "2 decimals", f"{emp} :: ensembles.{key}.{field}", e[key][field])
    add("Section 3.5, empirical correlation, damped, high-pass, is below", "0.01", "upper bound", f"{emp} :: ensembles.minus_hpass.mean_z_pearson", e["minus_hpass"]["mean_z_pearson"])

    # ---- Section 3.3: isolation, external-noise filters, shared and independent noise
    iso = "notes/2026-10-22_klaus_isominus/report.json"
    span("Section 3.3, isolated damped parcels, BOLD ISF power retained (percent)", "92", "96", "percent, 0 decimals", f"{iso} :: *.power_ratio.BOLD", [v["power_ratio"]["BOLD"] for v in load(iso).values() if isinstance(v, dict) and "power_ratio" in v])
    spec = "notes/2026-10-23_klaus_noisespectrum/spectrum_report.json"
    s = load(spec)

    def versus(arm_name, observable, key):
        return [r[key] for r in s["vs_native"] if r["arm"] == arm_name and r["observable"] == observable]
    span("Section 3.3, low-pass noise, receiver ISF power retained (percent)", "80", "82", "percent, 0 decimals", f"{spec} :: vs_native[lpnoise, rate].power_ratio_median", versus("lpnoise", "rate", "power_ratio_median"))
    span("Section 3.3, low-pass noise, BOLD ISF power retained (percent)", "97", "98", "percent, 0 decimals", f"{spec} :: vs_native[lpnoise, BOLD].power_ratio_median", versus("lpnoise", "BOLD", "power_ratio_median"))
    span("Section 3.3, low-pass noise, paired BOLD FC correlation", "0.98", "0.99", "2 decimals", f"{spec} :: vs_native[lpnoise, BOLD].r_native", versus("lpnoise", "BOLD", "r_native"))
    span("Section 3.3, high-pass noise, receiver ISF power retained (percent)", "8.8", "10", "percent, 2 significant", f"{spec} :: vs_native[hpnoise, rate].power_ratio_median", versus("hpnoise", "rate", "power_ratio_median"))
    span("Section 3.3, high-pass noise, BOLD ISF power retained (percent)", "1.3", "1.5", "percent, 2 significant", f"{spec} :: vs_native[hpnoise, BOLD].power_ratio_median", versus("hpnoise", "BOLD", "power_ratio_median"))
    span("Section 3.3, high-pass noise, FC-SC alignment", "0.62", "0.66", "2 decimals", f"{spec} :: vs_native[hpnoise, BOLD].r_sc", versus("hpnoise", "BOLD", "r_sc"))
    add("Section 3.3, native FC-SC alignment in the noise-filter records (lower end)", "0.3", "2 decimals", f"{spec} :: vs_native[hpnoise, BOLD].r_sc_native", min(versus("hpnoise", "BOLD", "r_sc_native")))
    span("Section 3.3, native between-seed reproducibility in the noise-filter records", "0.15", "0.2", "2 decimals", f"{spec} :: between_seeds[hpnoise, BOLD].r_native", [r["r_native"] for r in s["between_seeds"] if r["arm"] == "hpnoise" and r["observable"] == "BOLD"])
    add("Section 3.3, high-pass noise, between-seed reproducibility (upper end)", "0.73", "2 decimals", f"{spec} :: between_seeds[hpnoise, BOLD].r", max(r["r"] for r in s["between_seeds"] if r["arm"] == "hpnoise" and r["observable"] == "BOLD"))
    cross = "notes/2026-10-23_kaiti_synthesis/noise_crosscheck.json"
    n = load(cross)
    for same, low, high in ((True, "0.98", "0.98"), (False, "0.09", "0.15")):
        span(f"Section 3.3, SL-PING total-BOLD FC correlation, {'identical' if same else 'different'} noise paths", low, high, "2 decimals",
             f"{cross} :: comparisons[SL_X1, BOLD, same_seed={same}].r", [c["r"] for c in n["comparisons"] if c["test"] == "SL_X1" and c["signal"] == "BOLD" and c["same_seed"] is same])
    span("Section 3.3, native PING repeatability across the two paths", "0.13", "0.2", "2 decimals", f"{cross} :: within_model[PING_native, BOLD].r", [c["r"] for c in n["within_model"] if c["test"] == "PING_native" and c["signal"] == "BOLD"])
    ens = "notes/2026-10-23_klaus_noiseens/ensemble_report.json"
    en = load(ens)
    span("Section 3.3, independent seeds, cross-model correlation", "0.04", "0.15", "2 decimals", f"{ens} :: cross[BOLD].r", [r["r"] for r in en["cross"] if r["observable"] == "BOLD"])
    span("Section 3.3, independent seeds, correlation within PING", "0.1", "0.2", "2 decimals", f"{ens} :: within[ping, BOLD].r", [r["r"] for r in en["within"] if r["model"] == "ping" and r["observable"] == "BOLD"])
    span("Section 3.3, independent seeds, correlation within SL", "0.05", "0.1", "2 decimals", f"{ens} :: within[sl, BOLD].r", [r["r"] for r in en["within"] if r["model"] == "sl" and r["observable"] == "BOLD"])
    span("Section 3.3, direct noise subtracted, independent cross-model correlation", "0.59", "0.71", "2 decimals", f"{ens} :: cross[BOLD_local_incoming].r", [r["r"] for r in en["cross"] if r["observable"] == "BOLD_local_incoming"])
    add("Section 3.3, independent seeds, ensemble-mean cross-model correlation (upper end)", "0.35", "2 decimals", f"{ens} :: ensemble[BOLD].sl_vs_ping.mean_fc_r", max(r["sl_vs_ping"]["mean_fc_r"] for r in en["ensemble"] if r["observable"] == "BOLD"))
    add("Section 3.3, direct noise subtracted, ensemble-mean agreement (upper end)", "0.89", "2 decimals", f"{ens} :: ensemble[BOLD_local_incoming].sl_vs_ping.mean_fc_r", max(r["sl_vs_ping"]["mean_fc_r"] for r in en["ensemble"] if r["observable"] == "BOLD_local_incoming"))

    # ---- Section 3.4: branch comparison, six seeds, initial states
    branch = "notes/2026-10-23_kaiti_synthesis/ping_branch_comparison.json"
    b = load(branch)
    means = {r["window"]: r["r"] for r in b["cross"] if r["observable"] == "BOLD" and r["kind"] == "equal_two_record_means" and r["minus"] == "minus_original"}
    add("Section 3.4, correlation of the branch-mean FC matrices, window 1", "0.22", "2 decimals", f"{branch} :: cross[BOLD, equal_two_record_means, minus_original, window 1].r", means[1])
    add("Section 3.4, correlation of the branch-mean FC matrices, window 2", "0.32", "2 decimals", f"{branch} :: cross[BOLD, equal_two_record_means, minus_original, window 2].r", means[2])
    span("Section 3.4, window-to-window FC correlation, limit cycle", "0.63", "0.68", "2 decimals", f"{branch} :: window_repeatability[plus, BOLD].r", [r["r"] for r in b["window_repeatability"] if r["observable"] == "BOLD" and r["group"] == "plus"])
    span("Section 3.4, window-to-window FC correlation, damped", "0.14", "0.17", "2 decimals", f"{branch} :: window_repeatability[minus_original, BOLD].r", [r["r"] for r in b["window_repeatability"] if r["observable"] == "BOLD" and r["group"] == "minus_original"])
    readout = "notes/2026-10-23_kaiti_synthesis/ping_sampling_readout.json"
    sr = load(readout)
    six = {(r["window"], r["weight"]): r for r in sr["summary"] if r["group"] == "minus" and r["n"] == 6}
    crossed = {(r["window"], r["weight"]): r["r"] for r in sr["cross"]}
    add("Section 3.4, six seeds, empirical correlation, window 1", "0.11", "2 decimals", f"{readout} :: summary[minus, n=6, weight 1, window 1].empirical_z_r.median", six[(1, 1.0)]["empirical_z_r"]["median"])
    add("Section 3.4, six seeds, empirical correlation, window 2", "0.12", "2 decimals", f"{readout} :: summary[minus, n=6, weight 1, window 2].empirical_z_r.median", six[(2, 1.0)]["empirical_z_r"]["median"])
    for window in (1, 2):
        add(f"Section 3.4, six seeds, FC-SC alignment, window {window}", "0.6", "1 decimal", f"{readout} :: summary[minus, n=6, weight 1, window {window}].r_sc.median", six[(window, 1.0)]["r_sc"]["median"])
    add("Section 3.4, six seeds, correlation with the two-IC limit-cycle mean, window 2", "0.41", "2 decimals", f"{readout} :: cross[weight 1, window 2].r", crossed[(2, 1.0)])
    disjoint = {}
    for r in sr["disjoint_subsets"]:
        if r["group"] == "minus" and r["weight"] == 1.0:
            disjoint.setdefault((r["n"], r["window"]), []).append(r["r"])
    for size, low, high in ((1, "0.14", "0.15"), (2, "0.25", "0.26"), (3, "0.34", "0.35")):
        span(f"Supplement S7 (and Section 3.4 for three), median correlation between disjoint {size}-path means, over the two windows", low, high, "2 decimals",
             f"{readout} :: disjoint_subsets[minus, weight 1, n={size}].r, median per window", [statistics.median(disjoint[(size, window)]) for window in (1, 2)])
    add("Supplement S7, weight zero, six-seed FC-SC alignment, window 2", "0.75", "2 decimals", f"{readout} :: summary[minus, n=6, weight 0, window 2].r_sc.median", six[(2, 0.0)]["r_sc"]["median"])
    add("Supplement S7, weight zero, empirical correlation, window 1", "0.14", "2 decimals", f"{readout} :: summary[minus, n=6, weight 0, window 1].empirical_z_r.median", six[(1, 0.0)]["empirical_z_r"]["median"])
    add("Supplement S7, weight zero, empirical correlation, window 2", "0.16", "2 decimals", f"{readout} :: summary[minus, n=6, weight 0, window 2].empirical_z_r.median", six[(2, 0.0)]["empirical_z_r"]["median"])
    add("Supplement S7, weight zero, correlation with the two-IC limit-cycle mean, window 1", "0.45", "2 decimals", f"{readout} :: cross[weight 0, window 1].r", crossed[(1, 0.0)])
    add("Supplement S7, weight zero, correlation with the two-IC limit-cycle mean, window 2", "0.52", "2 decimals", f"{readout} :: cross[weight 0, window 2].r", crossed[(2, 0.0)])
    ic = "notes/2026-10-23_klaus_pingic/ic_report.json"
    p = load(ic)
    for r in p["startup"]:
        add("Section 3.4, median rate difference from the equilibrium-start baseline at 10 s, order of magnitude", "-14", "decade (rounded log10)", f"{ic} :: startup[*].rate_abs_diff_median_at_s[10]", r["rate_abs_diff_median_at_s"]["10"])
    add("Section 3.4, FC edge RMSE against the baseline is below", "5.3e-13", "upper bound", f"{ic} :: vs_baseline[*].rmse_baseline", max(r["rmse_baseline"] for r in p["vs_baseline"]))
    paths = sorted({round(r["r"], 12) for r in p["dependence"] if r["observable"] == "BOLD" and r["kind"] == "same state, two paths"})
    add("Section 3.4, BOLD FC correlation after changing the noise path, window 1", "0.15", "2 decimals", f"{ic} :: dependence[BOLD, same state, two paths].r", paths[0])
    add("Section 3.4, BOLD FC correlation after changing the noise path, window 2", "0.2", "2 decimals", f"{ic} :: dependence[BOLD, same state, two paths].r", paths[-1])

    # ---- Abstract, Section 3.6, Fig. 7 and Supplement S9: polarization
    cells_path = "notes/2026-12-02_klaus_low_tonic_results/state_cells.csv"
    cells = {(float(r["tonic_shift_mv"]), float(r["polarization_mv"])): r for r in table(cells_path)}
    add("Abstract, Section 3.6 and Fig. 7b, BOLD ISF power change at the original input, +0.5 mV (percent increase)", "73", "percent change, 0 decimals", f"{cells_path} :: [shift 0, +0.5].ratio_mean", float(cells[(0.0, 0.5)]["ratio_mean"]))
    add("Abstract, Section 3.6 and Fig. 7b, BOLD ISF power change at the highest input, +0.5 mV (percent decrease)", "41", "percent change, 0 decimals", f"{cells_path} :: [shift +2, +0.5].ratio_mean", float(cells[(2.0, 0.5)]["ratio_mean"]))
    add("Supplement S9.4, BOLD power change at the lowered input, -0.5 mV (percent decrease)", "11", "percent change, 0 decimals", f"{cells_path} :: [shift -1, -0.5].ratio_mean", float(cells[(-1.0, -0.5)]["ratio_mean"]))
    table_s2 = (  # tonic shift, polarization, rate, neural power ratio, BOLD ratio, interval low, interval high
        (-1, -0.5, "0.44", "0.042", "0.89", "0.85", "0.93"), (-1, 0, "0.46", "0.086", None, None, None), (-1, 0.5, "0.48", "0.29", "1.6", "1.52", "1.67"),
        (0, -0.5, "0.48", "0.3", "0.42", "0.41", "0.44"), (0, 0, "0.51", "1", None, None, None), (0, 0.5, "0.54", "1.87", "1.73", "1.62", "1.83"),
        (1, -0.5, "0.54", "1.88", "0.83", "0.8", "0.87"), (1, 0, "0.57", "2.33", None, None, None), (1, 0.5, "0.59", "1.95", "0.8", "0.78", "0.83"),
        (2, -0.5, "0.59", "1.89", "1.33", "1.28", "1.37"), (2, 0, "0.62", "1.62", None, None, None), (2, 0.5, "0.65", "0.97", "0.59", "0.58", "0.61"))
    for shift, field, rate, neural, bold, low, high in table_s2:
        r = cells[(float(shift), float(field))]
        where = f"Table S2, tonic shift {shift:+d}, polarization {field:+g} mV"
        add(f"{where}, rate", rate, "2 decimals", f"{cells_path} :: mean_rate_per_s", float(r["mean_rate_per_s"]))
        power = float(r["rate_power_to_T0_native_gm"])
        add(f"{where}, neural power ratio", neural, "2 significant" if power < 0.1 else "2 decimals", f"{cells_path} :: rate_power_to_T0_native_gm", power)
        if bold is not None:
            add(f"{where}, BOLD power ratio", bold, "2 decimals", f"{cells_path} :: ratio_mean", float(r["ratio_mean"]))
            add(f"{where}, BOLD power ratio, interval low", low, "2 decimals", f"{cells_path} :: ratio_ci_low", float(r["ratio_ci_low"]))
            add(f"{where}, BOLD power ratio, interval high", high, "2 decimals", f"{cells_path} :: ratio_ci_high", float(r["ratio_ci_high"]))

    def neural(shift, field):
        return float(cells[(shift, field)]["rate_power_to_T0_native_gm"]) / float(cells[(shift, 0.0)]["rate_power_to_T0_native_gm"])
    for shift, field, printed in ((0.0, -0.5, "0.3"), (2.0, -0.5, "1.17"), (0.0, 0.5, "1.87"), (2.0, 0.5, "0.6")):
        add(f"Supplement S9.4, neural infraslow power ratio to the zero-field baseline, shift {shift:+g}, {field:+g} mV", printed, "2 decimals", f"{cells_path} :: rate_power_to_T0_native_gm, ratio to the zero-field row", neural(shift, field))
    rec = "notes/2026-11-28_klaus_tdcslong/confirmation_recompute.json"
    add("Supplement S9.4, higher-minus-original log-power interaction", "1.15", "2 decimals", f"{rec} :: recomputed.power_interaction.mean", load(rec)["recomputed"]["power_interaction"]["mean"])
    page = "notes/2026-12-02_klaus_low_tonic_results/state_page.json"
    sp = load(page)
    for name, printed in (("power_interaction", ("0.75", "0.72", "0.8")), ("positive_power_interaction", ("-0.08", "-0.15", None))):
        estimate, low, high = sp["primary"][name]
        label = "lower-minus-original log-power contrast, -0.5 mV" if name == "power_interaction" else "between-state log contrast, +0.5 mV"
        add(f"Supplement S9.4, {label}", printed[0], "2 decimals", f"{page} :: primary.{name}[0]", estimate)
        add(f"Supplement S9.4, {label}, interval low", printed[1], "2 decimals", f"{page} :: primary.{name}[1]", low)
        if printed[2] is not None:
            add(f"Supplement S9.4, {label}, interval high", printed[2], "2 decimals", f"{page} :: primary.{name}[2]", high)
    add("Supplement S9.4, between-state log contrast, +0.5 mV, interval high", "0.002", "3 decimals", f"{page} :: primary.positive_power_interaction[2]", sp["primary"]["positive_power_interaction"][2])
    add("Supplement S9.4, lowering tonic drive weakened the response to -0.5 mV in every initialization (smallest per-key contrast is positive)", "0", "lower bound", f"{page} :: primary.power_interaction_per_key", min(sp["primary"]["power_interaction_per_key"]))
    overlaps = sp["overlaps"]
    add("Supplement S9.4, shared total shift, mean firing rates agree within (1/s)", "4e-5", "upper bound", f"{page} :: overlaps[*].mean_rate", max(abs(o["mean_rate"][0] - o["mean_rate"][1]) for o in overlaps))
    add("Supplement S9.4, shared total shift, relative neural infraslow powers within (percent)", "3.2", "percent, 1 decimal", f"{page} :: largest_relative_difference_at_a_shared_total_shift.rate_power", sp["largest_relative_difference_at_a_shared_total_shift"]["rate_power"])
    add("Supplement S9.4, shared total shift, BOLD powers differ by up to (percent)", "25", "percent, 0 decimals", f"{page} :: largest_relative_difference_at_a_shared_total_shift.bold_power", sp["largest_relative_difference_at_a_shared_total_shift"]["bold_power"])
    share = {(c["state"], c["arm"]): c for c in sp["components"]["cells"]}
    for state, label, values in (("T0", "original", ("72", "14", "14")), ("Tm1", "lower", ("23", "47", "30"))):
        for name, printed in zip(("local", "incoming", "cross"), values):
            add(f"Supplement S9.4, {label} zero-field state, {name} share of slow BOLD power (percent)", printed, "percent, 0 decimals", f"{page} :: components.cells[{state}, native].share.{name}", share[(state, "native")]["share"][name])
    add("Supplement S9.4, lower state, local component without field (percent of the original total)", "6", "percent, 0 decimals", f"{page} :: components.cells[Tm1, native].level.local", share[("Tm1", "native")]["level"]["local"])
    add("Supplement S9.4, lower state, local component at -0.5 mV (percent of the original total)", "3", "percent, 0 decimals", f"{page} :: components.cells[Tm1, neg050].level.local", share[("Tm1", "neg050")]["level"]["local"])
    for arm_name in ("native", "neg050"):
        add(f"Supplement S9.4, lower state, incoming component, {arm_name} (percent of the original total)", "13", "percent, 0 decimals", f"{page} :: components.cells[Tm1, {arm_name}].level.incoming", share[("Tm1", arm_name)]["level"]["incoming"])
    fig_a = "notes/2026-11-30_klaus_confirmation_figures/figA_table.csv"
    per_key = table(fig_a)
    for state, sign, text in (("T0", -1, "lowered"), ("T2", 1, "raised")):
        effects = [float(r["bold_log_effect"]) for r in per_key if r["state"] == state and float(r["polarization_mv"]) == -0.5]
        add(f"Supplement S9.4, -0.5 mV {text} slow BOLD power at {state} in all eight initializations (count with that sign)", "8", "count", f"{fig_a} :: bold_log_effect[{state}, -0.5 mV]", sum(1 for v in effects if sign * v > 0))
    summary = table("notes/2026-11-30_klaus_confirmation_figures/figA_summary.csv")
    positions = load("notes/2026-12-02_klaus_paper_figures/paper_figures.json")
    up = [float(r["mean_rate_ratio_geometric_mean_descriptive"]) for r in summary if r["arm"] == "pol050"] + [c["mean_rate_ratio"] for c in positions["cells"] if c["state"] == "Tm1" and c["arm"] == "pol050"]
    fast = [float(r["rate_power_25_60_ratio_geometric_mean_descriptive"]) for r in summary if r["arm"] == "pol050"] + [c["fast_power_ratio"] for c in positions["cells"] if c["state"] == "Tm1" and c["arm"] == "pol050"]
    add("Section 3.6 / Supplement S9.4, tonic inputs at which depolarization increased mean firing", "4", "count", "notes/2026-11-30_klaus_confirmation_figures/figA_summary.csv and notes/2026-12-02_klaus_paper_figures/paper_figures.json :: mean-rate ratios, +0.5 mV", sum(v > 1 for v in up))
    add("Section 3.6 / Supplement S9.4, tonic inputs at which depolarization increased 25-60-Hz firing-rate power", "4", "count", "notes/2026-11-30_klaus_confirmation_figures/figA_summary.csv and notes/2026-12-02_klaus_paper_figures/paper_figures.json :: 25-60-Hz power ratios, +0.5 mV", sum(v > 1 for v in fast))

    # ---- Supplement S9.5: functional connectivity
    fig_b = "notes/2026-11-30_klaus_confirmation_figures/figB_table.csv"
    edges = table(fig_b)
    change = [float(r["change_T2_minus_T0_mean"]) for r in edges]
    add("Supplement S9.5, connections of the target", "81", "count", f"{fig_b} :: rows", len(edges))
    span("Supplement S9.5, higher-minus-original FC interaction across connections", "-0.24", "0.23", "2 decimals", f"{fig_b} :: change_T2_minus_T0_mean", change)
    add("Supplement S9.5, positive edge changes", "40", "count", f"{fig_b} :: change_T2_minus_T0_mean > 0", sum(v > 0 for v in change))
    add("Supplement S9.5, negative edge changes", "41", "count", f"{fig_b} :: change_T2_minus_T0_mean < 0", sum(v < 0 for v in change))
    add("Supplement S9.5, root mean square of the FC edge standard errors", "0.02", "2 decimals", f"{fig_b} :: change_standard_error", math.sqrt(mean(float(r["change_standard_error"]) ** 2 for r in edges)))
    duration = {int(r["windows"]): r for r in table("notes/2026-11-30_klaus_confirmation_figures/figB_duration.csv")}
    for windows, printed in ((2, "0.013"), (5, "0.021"), (10, "0.001")):
        add(f"Supplement S9.5, row-mean interaction after {windows} windows", printed, "3 decimals", "notes/2026-11-30_klaus_confirmation_figures/figB_duration.csv :: row_mean_change_mean", float(duration[windows]["row_mean_change_mean"]))
    add("Supplement S9.5, row-mean interaction, interval low", "-0.007", "3 decimals", "notes/2026-11-30_klaus_confirmation_figures/figB_duration.csv :: ci95_low[10 windows]", float(duration[10]["ci95_low"]))
    add("Supplement S9.5, row-mean interaction, interval high", "0.008", "3 decimals", "notes/2026-11-30_klaus_confirmation_figures/figB_duration.csv :: ci95_high[10 windows]", float(duration[10]["ci95_high"]))
    halves = table("notes/2026-11-30_klaus_confirmation_figures/figB_halves.csv")
    add("Supplement S9.5 and Fig. S5d, first-half minus second-half row mean", "0.039", "3 decimals", "notes/2026-11-30_klaus_confirmation_figures/figB_halves.csv :: mean over initializations", mean(float(r["row_mean_change_first_half_minus_second_half"]) for r in halves))
    estimate, low, high = sp["primary"]["fc_row_mean_interaction"]
    add("Supplement S9.5, lower-minus-original FC contrast, mean over 81 connections", "-0.021", "3 decimals", f"{page} :: primary.fc_row_mean_interaction[0]", estimate)
    add("Supplement S9.5, lower-minus-original FC contrast, interval low", "-0.031", "3 decimals", f"{page} :: primary.fc_row_mean_interaction[1]", low)
    add("Supplement S9.5, lower-minus-original FC contrast, interval high", "-0.011", "3 decimals", f"{page} :: primary.fc_row_mean_interaction[2]", high)
    counts = sp["primary"]["fc_edges_with_interval_excluding_zero"]
    for key, printed in (("negative", "30"), ("positive", "8"), ("all", "38")):
        add(f"Supplement S9.5 and Fig. S6, edge changes with pointwise interval excluding zero ({key})", printed, "count", f"{page} :: primary.fc_edges_with_interval_excluding_zero.{key}", counts[key])
    add("Fig. S6, remaining connections", "43", "count", f"{page} :: primary.fc_edges_with_interval_excluding_zero", counts["edges"] - counts["all"])

    # ---- Supplement S9.6: isolated cycle, positions and tonic sweep
    cycle = "notes/2026-12-01_klaus_gamma_cycle_map/sources.json"
    constants = load(cycle)["constants"]
    add("Supplement S9.6 and Table S3, lower isolated Hopf input (1/s)", "354", "0 decimals", f"{cycle} :: constants.h0", constants["h0"])
    add("Supplement S9.6, upper isolated Hopf input (1/s)", "3606", "0 decimals", f"{cycle} :: constants.h1", constants["h1"])
    add("Supplement S9.6, separation of the Hopf inputs (mV)", "106", "0 decimals", f"{cycle} :: constants.width", constants["width"])
    fig_path = "notes/2026-12-02_klaus_paper_figures/paper_figures.json"
    place = {(c["state"], c["arm"]): c for c in positions["cells"]}
    add("Supplement S9.6, twelve long-record conditions, lowest position (mV-equivalent below the reference)", "1.3", "1 decimal", f"{fig_path} :: cells[*].position_mv, minimum", -min(c["position_mv"] for c in positions["cells"]))
    add("Supplement S9.6, twelve long-record conditions, highest position (mV-equivalent above the reference)", "2.8", "1 decimal", f"{fig_path} :: cells[*].position_mv, maximum", max(c["position_mv"] for c in positions["cells"]))
    add("Supplement S9.6, position of the original zero-field state (mV-equivalent)", "0.2", "1 decimal", f"{fig_path} :: cells[T0, native].position_mv", place[("T0", "native")]["position_mv"])
    top = max(positions["cells"], key=lambda c: c["slow_rate_power_to_unshifted"])
    add("Supplement S9.6, position of the greatest neural infraslow power among the twelve conditions", "1.2", "1 decimal", f"{fig_path} :: cells[argmax slow_rate_power_to_unshifted].position_mv", top["position_mv"])
    levels = positions["sweep"]["levels"]
    add("Supplement S9.6, tonic sweep, levels", "10", "count", f"{fig_path} :: sweep.levels", len(levels))
    span("Supplement S9.6, tonic sweep, span of the levels (mV-equivalent)", "-5", "95", "0 decimals", f"{fig_path} :: sweep.levels", levels)
    add("Supplement S9.6, tonic sweep, scored windows (20 trajectories, two each)", "40", "count", f"{fig_path} :: sweep.windows", positions["sweep"]["windows"])
    sweep_path = "notes/2026-12-01_klaus_gamma_sweep/production_pages/sweep_windows.csv"
    sweep = table(sweep_path)
    span("Supplement S9.6, tonic sweep, largest assessed spectral peak (Hz)", "41", "71", "0 decimals", f"{sweep_path} :: f", [float(r["f"]) for r in sweep if r["f"] not in ("", "None")])
    widest = max(sweep, key=lambda r: float(r["sd"]))
    add("Supplement S9.6, tonic sweep, position of the greatest firing-rate standard deviation (mV-equivalent)", "51", "0 decimals", f"{sweep_path} :: d at the largest sd", float(widest["d"]))
    add("Supplement S9.6, tonic sweep, greatest firing-rate standard deviation (1/s)", "2.1", "1 decimal", f"{sweep_path} :: sd, maximum", float(widest["sd"]))
    for level, low, high, where in ((-2.0, "0.02", "0.04", "-1.8"), (5.0, "0.05", "0.07", "5.3")):
        at = [r for r in sweep if float(r["v"]) == level]
        span(f"Supplement S9.6, tonic sweep, slow firing-rate power relative to the original near xi = {where}", low, high, "2 decimals", f"{sweep_path} :: rate_ratio[v={level:g}]", [float(r["rate_ratio"]) for r in at])
        add(f"Supplement S9.6, tonic sweep, position of level {level:+g} (mean over its windows)", where, "1 decimal", f"{sweep_path} :: d[v={level:g}], mean", mean(float(r["d"]) for r in at))


def check_printed():
    build_table()
    failures = []
    for place, printed, rule, source, value in PRINTED:
        if rule == "upper bound":
            ok = value < float(printed)
        elif rule == "lower bound":
            ok = value > float(printed)
        elif rule == "floor of log10":
            ok = str(math.floor(math.log10(value))) == printed
        else:
            ok = RULES[rule](value) == printed
        if not ok:
            failures.append(f"{place}: printed {printed}, source {value!r} ({rule}; {source})")
    assert not failures, "printed numbers that do not match their source:\n  " + "\n  ".join(failures)
    places = sorted({p.split(",")[0] for p, *_ in PRINTED})
    done.append(f"printed numbers: {len(PRINTED)} values asserted against the recorded results")
    return places


# ================================================================ step 1: manifest ===========
def check_manifest():
    listed = {}
    for line in (ROOT / "MANIFEST.sha256").read_text().splitlines():
        digest, name = line.split("  ", 1)
        listed[name] = digest
    present = set()
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in (".git", "__pycache__", ".venv", "venv")]
        for name in files:
            relative = (Path(folder) / name).relative_to(ROOT).as_posix()
            if relative in INPUTS or relative == "MANIFEST.sha256" or name.endswith((".pyc", ".nbi", ".nbc")) or name == ".DS_Store":
                continue
            present.add(relative)
    missing, extra = sorted(set(listed) - present), sorted(present - set(listed))
    assert not missing, f"files listed in MANIFEST.sha256 are missing: {missing[:5]}"
    assert not extra, f"files are not listed in MANIFEST.sha256: {extra[:5]}"
    changed = [name for name, digest in listed.items() if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != digest]
    assert not changed, f"files differ from MANIFEST.sha256: {changed[:5]}"
    done.append(f"manifest: {len(listed)} files equal to their recorded SHA-256")


# ================================================================ steps 2, 3 and 6 ===========
def child_env(work):
    env = dict(os.environ, MPLBACKEND="Agg", MPLCONFIGDIR=str(work / "_mpl"), PYTHONDONTWRITEBYTECODE="1",
               NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", SOURCE_DATE_EPOCH="1796169600")
    env["PYTHONPATH"] = str(work / "_stand_in") + os.pathsep + env.get("PYTHONPATH", "")
    return env


def run_tests(work):
    if not have("numpy", "scipy", "numba"):
        skipped.append("unit tests: NumPy, SciPy and Numba are needed (requirements.txt)")
        return
    ping = work / "manuscript/code/ping"
    for name in SELF_CONTAINED_TESTS:
        result = subprocess.run([sys.executable, str(Path("tests") / name)], cwd=ping, env=child_env(work), capture_output=True, text=True)
        assert result.returncode == 0, f"{name} failed:\n{result.stderr[-2000:]}"
    done.append(f"unit tests: {len(SELF_CONTAINED_TESTS)} self-contained test files pass")


def regenerate_figure_s3(work):
    if not have("numpy", "matplotlib"):
        skipped.append("Figure S3: NumPy and Matplotlib are needed (requirements.txt)")
        return
    folder = work / "manuscript/figures/20261024"
    subprocess.run([sys.executable, "linear_and_mixing.py"], cwd=folder, env=child_env(work), check=True, capture_output=True, text=True)
    fresh, recorded = json.loads((folder / "checks.json").read_text()), load("manuscript/figures/20261024/checks.json")

    def close(a, b):
        if isinstance(a, dict):
            return isinstance(b, dict) and a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
        if isinstance(a, list):
            return isinstance(b, list) and len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
        if isinstance(a, float) or isinstance(b, float):
            return math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9)
        return a == b
    assert close(fresh, recorded), "Figure S3: the recomputed checks differ from manuscript/figures/20261024/checks.json"
    message = "Figure S3: regenerated; recomputed checks equal to the record"
    if shutil.which("pdftotext"):
        def text(path):
            return subprocess.check_output(["pdftotext", "-raw", str(path), "-"], text=True)
        new = re.sub(r"\bISO\b", "ISF", text(folder / "figS3_frequency_conversion.pdf"))
        assert new == text(FIGURES / "20261202/isf/figS3_frequency_conversion.pdf"), "Figure S3: text of the regenerated PDF differs from the paper's figure"
        message += "; PDF text equal to the paper's figure after the ISO to ISF relabel"
    else:
        skipped.append("Figure S3 text comparison: pdftotext is not installed")
    done.append(message)


def regenerate_figure_s2(work):
    if not have("numpy", "matplotlib"):
        skipped.append("Figure S2: NumPy and Matplotlib are needed (requirements.txt)")
        return
    folder = work / "notes/2026-10-23_kaiti_synthesis"
    subprocess.run([sys.executable, "plot_ping_sampling.py"], cwd=folder, env=child_env(work), check=True, capture_output=True, text=True)
    assert (folder / "ping_sampling_readout.pdf").stat().st_size > 0
    message = "Figure S2: regenerated from the recorded sampling and readout statistics"
    if shutil.which("pdftotext"):
        def words(path):
            text = subprocess.check_output(["pdftotext", "-raw", str(path), "-"], text=True)
            text = text.replace("PING+", "PING(limit cycle)").replace("PING\u2212", "PING(damped)")
            return re.sub(r"\s+", " ", text).strip()
        assert words(folder / "ping_sampling_readout.pdf") == words(FIGURES / "20261203/regimes/figS2_sampling_and_readout.pdf"), \
            "Figure S2: text of the regenerated PDF differs from the paper's figure"
        message += "; PDF text equal to the paper's figure once the regime labels are written out"
    else:
        skipped.append("Figure S2 text comparison: pdftotext is not installed")
    done.append(message)


def regenerate_figure_7(work):
    if not have("numpy", "matplotlib"):
        skipped.append("Figure 7: NumPy and Matplotlib are needed (requirements.txt)")
        return
    folder = work / "manuscript/figures/20261202"
    subprocess.run([sys.executable, "build_mean_input.py"], cwd=folder, env=child_env(work), check=True, capture_output=True, text=True)
    assert (folder / "mean_input.pdf").stat().st_size > 0
    message = "Figure 7: regenerated from the recorded condition summaries"
    if shutil.which("pdftotext"):
        def words(path):
            return re.sub(r"\s+", " ", subprocess.check_output(["pdftotext", "-raw", str(path), "-"], text=True)).strip()
        assert words(folder / "mean_input.pdf") == words(FIGURES / "20261202/mean_input.pdf"), \
            "Figure 7: text of the regenerated PDF differs from the paper's figure"
        message += "; PDF text equal to the paper's figure"
    else:
        skipped.append("Figure 7 text comparison: pdftotext is not installed")
    done.append(message)


SMOKE_CODE = r'''
import json, os, sys
root = sys.argv[1]
sys.path.insert(0, os.path.join(root, "manuscript/code/ping"))
import numpy as np
import r1_core as rc, r1_stage3 as s3
case = json.load(open(os.path.join(root, "notes/2026-10-22_klaus_natc/cases/s3b_q2nnative_a1_b-1.5_ell0.45_ic1401_dt0.25ms.json")))
net = rc.network(); hc = rc.hopf_coefficients()
S = dict(net=net, hc=hc, parent=dict(I=case["I"], beta_H=rc.beta_H(case["I"], net["rho"])))
chart = s3.chart(S, case["beta_over_H"]); assert not chart["unavailable"]
x0 = s3.initial_state(S, chart, case["ic"])[0]
inputs = rc.inputs(case["I"], case["alpha"], case["beta_over_H"], case["G"], case["m"], net)
run = rc.run_native(x0, inputs["p"], case["G"], case["m"], case["dt"], 5.0, net["csr"], (chart["x_star"], chart["p"]), store_raw=False)
rate = run["mem"]["r"]; tail = rate[:, rate.shape[1] // 5:]
freq = np.fft.rfftfreq(tail.shape[1], rc.STORE_R); band = (freq >= 20) & (freq <= 80); peaks = []
for series in tail:
    power = np.abs(np.fft.rfft((series - series.mean()) * np.hanning(series.size))) ** 2
    peaks.append(float(freq[band][np.argmax(power[band])]))
print(json.dumps(dict(beta=inputs["beta"], beta_recorded=case["beta"], beta_H=S["parent"]["beta_H"], beta_H_recorded=case["beta_H"],
                      finite=bool(np.all(np.isfinite(rate))), mean_rate=float(tail.mean()), reference_rate=case["m"],
                      peak_hz_min=min(peaks), peak_hz_max=max(peaks), regions=int(rate.shape[0]))))
'''


def smoke_run(work):
    if not all((ROOT / p).exists() for p in INPUTS):
        skipped.append("smoke run: the third-party inputs are missing (python3 fetch_inputs.py)")
        return
    if not have("numpy", "scipy", "numba"):
        skipped.append("smoke run: NumPy, SciPy and Numba are needed (requirements.txt)")
        return
    script = work / "_smoke.py"
    script.write_text(SMOKE_CODE)
    out = subprocess.run([sys.executable, str(script), str(work)], env=child_env(work), check=True, capture_output=True, text=True).stdout
    r = json.loads(out[out.rindex("{"):])
    assert r["regions"] == 82 and r["finite"]
    assert math.isclose(r["beta"], r["beta_recorded"], rel_tol=1e-12) and math.isclose(r["beta_H"], r["beta_H_recorded"], rel_tol=1e-12), \
        "the heterogeneity scale computed from the fetched inputs differs from the recorded case"
    assert abs(r["mean_rate"] - r["reference_rate"]) < 0.02 and 35 <= r["peak_hz_min"] <= r["peak_hz_max"] <= 45
    done.append(f"smoke run: 82 regions, 5 s; heterogeneity scale equal to the recorded case; mean rate {r['mean_rate']:.3f} 1/s "
                f"(reference {r['reference_rate']:.3f}); regional gamma peaks {r['peak_hz_min']:.1f}-{r['peak_hz_max']:.1f} Hz")


# ================================================================ step 5: bootstrap ==========
def bootstrap_intervals():
    if not have("numpy"):
        skipped.append("bootstrap intervals: NumPy is needed (requirements.txt)")
        return
    import numpy as np
    setting = load("notes/2026-11-28_klaus_tdcslong/confirmation_config.json")["analysis"]["bootstrap"]
    recompute = load("notes/2026-11-28_klaus_tdcslong/confirmation_recompute.json")
    page = load("notes/2026-12-02_klaus_low_tonic_results/state_page.json")["primary"]
    duration = {int(r["windows"]): r for r in table("notes/2026-11-30_klaus_confirmation_figures/figB_duration.csv")}
    index = np.random.default_rng(setting["seed"]).integers(0, 8, size=(setting["resamples"], 8))
    assert hashlib.sha256(index.tobytes()).hexdigest() == recompute["index_sha256"], "bootstrap indices differ from the recorded index hash"

    def interval(per_key):
        low, high = np.quantile(np.asarray(per_key, float)[index].mean(axis=1), setting["interval"])
        return float(low), float(high)
    low, high = interval(recompute["recomputed"]["power_interaction"]["per_key"])
    assert (dec(low, 2), dec(high, 2)) == ("1.08", "1.2"), (low, high)          # Supplement S9.4: 1.15 (1.08 to 1.2)
    low, high = interval(recompute["recomputed"]["fc_row_mean_interaction"]["per_key"])
    assert (dec(low, 3), dec(high, 3)) == ("-0.007", "0.008"), (low, high)      # Supplement S9.5: 0.001 (-0.007 to 0.008)
    assert math.isclose(low, float(duration[10]["ci95_low"]), abs_tol=1e-12) and math.isclose(high, float(duration[10]["ci95_high"]), abs_tol=1e-12)
    low, high = interval(page["power_interaction_per_key"])
    assert (dec(low, 2), dec(high, 2)) == ("0.72", "0.8"), (low, high)          # Supplement S9.4: 0.75 (0.72 to 0.8)
    assert math.isclose(low, page["power_interaction"][1], abs_tol=1e-12) and math.isclose(high, page["power_interaction"][2], abs_tol=1e-12)
    done.append(f"bootstrap: {setting['resamples']} resamples with seed {setting['seed']} reproduce the recorded index hash and three printed intervals")


def main():
    check_manifest()
    places = check_printed()
    bootstrap_intervals()
    with tempfile.TemporaryDirectory(prefix="wp0184-reproduce-") as scratch:
        work = Path(scratch) / "copy"
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns(".git", "__pycache__", ".venv", "venv", "*.nbi", "*.nbc"))
        (work / "_stand_in").mkdir()
        # The figure scripts call a layout checker that is not part of this repository. This stand-in
        # reports no finding; it is used only where the original module cannot be imported.
        (work / "_stand_in/overlap.py").write_text("def check(fig, **kwargs):\n    return []\n")
        run_tests(work)
        regenerate_figure_s3(work)
        regenerate_figure_s2(work)
        regenerate_figure_7(work)
        if SMOKE:
            smoke_run(work)
    print(json.dumps({"all_checks_passed": True, "steps": done, "skipped": skipped, "parts_of_the_paper_with_asserted_numbers": places}, indent=2))
    if STRICT and skipped:
        sys.exit(f"--strict: {len(skipped)} step(s) were skipped")


if __name__ == "__main__":
    main()
