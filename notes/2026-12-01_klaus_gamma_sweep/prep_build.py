"""Generates prep_tables.md, README.md and the three saved patches of this folder from the JSON evidence of the block (freeze.json,
sweep/checks.json, fixture.json, queue.json, manifest.json, report_witness.json, run_witnesses.json, recompute.json and
timed_launch_witness.json) and from the current sources. No simulation code is imported. Every number of the two notes is read from
those files or computed here from the sources, and the time of writing is read from the clock. The notes are written only if every
evidence file names the hashes of freeze.json and the files on disk have those hashes.

    manuscript/code/.venv/bin/python notes/2026-12-01_klaus_gamma_sweep/prep_build.py
"""
import ast, difflib, hashlib, json, os, subprocess, sys, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); B = os.path.join(HERE, "sweep"); CODE = os.path.join(ROOT, "manuscript", "code", "ping")
NEW = (("r1_tdcssweep.py", "r1_tdcsup.py", "worker driver: cases with the level bound in each, tonic wrapper, spectra with the diagnostics of the declared band, retention kernel, stage file and replay, acceptance, checks, fixture"),
       ("r1_tdcssweep_run.py", "r1_tdcsup_run.py", "launch entry on the reviewed coordinator: plan, witness, run"),
       ("r1_tdcssweep_report.py", "r1_tdcsup_report.py", "admission of the block with independent tonic, export, spectral and stage checks; scoring record by record; position, slow powers under both normalizations, hemodynamic transient, settling"))
LAUNCH = (("launch_gate.py", "pre-launch gate: release pins and live conditions"), ("timed_launch.py", "timed launch wrapper: wait, machine checks, gate, launcher under caffeinate; its own witness"))
EVIDENCE = ("checks.json", "fixture.json", "queue.json", "manifest.json", "initial_vectors.json", "report_witness.json", "run_witnesses.json", "recompute.json")
OTHER = ("recompute.py", "sweep_pages.py", "gate_trial.py", "freeze.sh", "prep_build.py", "prep_readme.py")   # scripts of this folder that are not frozen sources: evidence and note generators
PAGES = ("sweep_pages.json", "sweep_main_page.pdf", "sweep_companion_page.pdf", "sweep_main_page.tex", "sweep_companion_page.tex", "sweep_main.pdf", "sweep_main.png", "sweep_companion.pdf", "sweep_companion.png", "sweep_windows.csv")
MINUS = str.maketrans("-", "−")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def J(name, folder=B):
    return json.load(open(os.path.join(folder, name)))


def num(x, fmt=".3f"):
    """A number with a true minus sign; a missing value as a dash; a zero in the signed general format, which is the zero level, as 0."""
    return "—" if x is None else "0" if fmt == "+g" and x == 0 else format(x, fmt).translate(MINUS)


def sci(x, d=1):
    """A number in the form 3.2 × 10⁻⁷; zero as 0."""
    if x is None:
        return "—"
    if x == 0:
        return "0"
    m, e = f"{x:.{d}e}".split("e"); sup = str(int(e)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")); return f"{m.translate(MINUS)} × 10{sup}"


def rng(vals, fmt=".3f"):
    vals = [v for v in vals if v is not None]; lo, hi = min(vals), max(vals); return num(lo, fmt) if format(lo, fmt) == format(hi, fmt) else f"{num(lo, fmt)} to {num(hi, fmt)}"


def srng(vals, d=1):
    vals = [v for v in vals if v is not None]; lo, hi = min(vals), max(vals); return sci(lo, d) if sci(lo, d) == sci(hi, d) else f"{sci(lo, d)} to {sci(hi, d)}"


def pair(vals, fmt=".3f"):
    return " / ".join(num(v, fmt) for v in vals)


def yes(b):
    return "yes" if b else "no"


def functions(path):
    src = open(path).read(); return {n.name: ast.get_source_segment(src, n) for n in ast.parse(src).body if isinstance(n, ast.FunctionDef)}


def source_rows():
    """Per new source: the unified diff against the closing-edge source it is derived from, saved as a patch; whether patch(1) applied to
    that source gives the new file; and the top-level functions of the two files compared as text."""
    rows = []
    for new, old, role in NEW:
        pn, po = os.path.join(CODE, new), os.path.join(CODE, old); patch = os.path.join(HERE, "diff_" + new[:-3] + ".patch")
        d = subprocess.run(["diff", "-u", "--label", "a/manuscript/code/ping/" + old, "--label", "b/manuscript/code/ping/" + new, po, pn], capture_output=True, text=True).stdout
        if not os.path.exists(patch) or open(patch).read() != d:
            open(patch, "w").write(d)
        with tempfile.TemporaryDirectory(prefix="tn0486_sweep_patch_") as tmp:
            out = os.path.join(tmp, new); r = subprocess.run(["patch", "-s", "-o", out, po, patch], capture_output=True, text=True); applies = bool(r.returncode == 0 and open(out, "rb").read() == open(pn, "rb").read())
        fo, fn = functions(po), functions(pn); body = [ln for ln in d.split("\n") if not ln.startswith(("+++", "---"))]
        rows.append(dict(new=new, old=old, role=role, sha=sha(pn), old_sha=sha(po), patch=os.path.basename(patch), patch_sha=sha(patch), added=sum(ln.startswith("+") for ln in body), removed=sum(ln.startswith("-") for ln in body), applies=applies,
                         lines=len(open(pn).read().split("\n")) - 1, equal=sorted(k for k in fn if k in fo and fo[k] == fn[k]), changed=sorted(k for k in fn if k in fo and fo[k] != fn[k]), new_functions=sorted(k for k in fn if k not in fo),
                         removed_functions=sorted(k for k in fo if k not in fn)))
    return rows


def binding(FZ, ck, fx, man, q, rw, wit, rcp, tw, src):
    """Every evidence file must name the frozen hashes and one another; returns the list of bindings as (statement, holds)."""
    w, l, r = (FZ["sources"][n] for n, _, _ in NEW); git = lambda *a: subprocess.run(("git",) + a, capture_output=True, text=True, cwd=ROOT).stdout.strip()
    paths = [os.path.join("manuscript/code/ping", n) for n, _, _ in NEW] + [os.path.join("notes/2026-12-01_klaus_gamma_sweep", n) for n, _ in LAUNCH]
    rows = [("the three sources on disk have the hashes of freeze.json", all(sha(os.path.join(CODE, n)) == FZ["sources"][n] for n, _, _ in NEW)),
            ("the two launch files on disk have the hashes of freeze.json", all(sha(os.path.join(HERE, n)) == FZ["launch_files"][n] for n, _ in LAUNCH)),
            ("the five files have no uncommitted change and their last commit is the commit of freeze.json", git("status", "--short", "--", *paths) == "" and git("log", "-1", "--format=%h", "--", *paths) == FZ["commit"]),
            ("checks.json passes and names the worker and the worker pins of the manifest", ck["pass_all"] is True and ck["driver_sha256"] == w and ck["pins"] == man["pins"]),
            ("fixture.json passes and names the worker and the worker pins of the manifest", fx["pass_all"] is True and fx["driver_sha256"] == w and fx["pins"] == man["pins"]),
            ("the worker pins of the manifest equal the files on disk", all(os.path.exists(os.path.join(ROOT, k)) and sha(os.path.join(ROOT, k)) == v for k, v in man["pins"].items())),
            ("the manifest names the worker, the launcher and the report script", man["driver_sha256"] == w and man["launcher_sha256"] == l and man["report_pins"]["manuscript/code/ping/" + NEW[2][0]] == r),
            ("the manifest names the queue file and the file of initial vectors", man["queue_sha256"] == sha(os.path.join(B, "queue.json")) and man["initial_vectors"]["sha256"] == sha(os.path.join(B, "initial_vectors.json"))),
            ("the queue holds the ids of the manifest", [c["id"] for c in q["queue"]] == man["ids"]),
            ("report_witness.json passes on the report script and admits this manifest and queue", rw["status"] == "pass" and rw["script_sha256"] == r and rw["manifest_admission"]["status"] == "pass"
             and rw["manifest_admission"]["manifest_sha256"] == sha(os.path.join(B, "manifest.json")) and rw["manifest_admission"]["queue_sha256"] == man["queue_sha256"] and rw["fixture_records"]["status"] == "pass"),
            ("run_witnesses.json passes on the launcher, the coordinator and the worker", wit["pass_all"] is True and wit["launcher_sha256"] == l and wit["worker_driver_unchanged"]["sha256"] == w and wit["coordinator_unchanged"]["pass_"] is True),
            ("recompute.json passes on the worker, the report script and this fixture.json, and was written by the recomputation script on disk", rcp["pass_all"] is True and rcp["worker_sha256"] == w and rcp["report_sha256"] == r
             and rcp["fixture_sha256"] == sha(os.path.join(B, "fixture.json")) and rcp["script_sha256"] == sha(os.path.join(HERE, "recompute.py"))),
            ("timed_launch_witness.json passes on the wrapper and the gate", tw["pass_all"] is True and tw["wrapper_sha256"] == FZ["launch_files"]["timed_launch.py"] and tw["gate_sha256"] == FZ["launch_files"]["launch_gate.py"]),
            ("each saved patch, applied to its closing-edge source, gives the new source", all(s["applies"] for s in src)),
            ("the seventeen frozen files have their reviewed hashes", ck["checks"]["frozen_sources"]["frozen"] == ck["checks"]["frozen_sources"]["expected"] and len(ck["frozen"]) == 17
             and all(sha(os.path.join(ROOT, k)) == v for k, v in ck["frozen"].items())),
            ("no production ledger, record folder or scratch root exists", not os.path.exists(os.path.join(B, "ledger.json")) and not os.path.exists(os.path.join(B, "records")) and not os.path.exists(os.path.join(CODE, "cache_noise_ensemble", "r1_scratch", "fit_tdcssweep")))]
    pj = os.path.join(HERE, "fixture_pages", "sweep_pages.json")
    if os.path.exists(pj):
        PG = json.load(open(pj)); rp = rw["fixture_records"]["report_path_on_fixture"]
        rows.append(("the fixture pages were written by the page generator on disk from the report of the fixture records that report_witness.json names", PG["kind"] == "fixture" and PG["script_sha256"] == sha(os.path.join(HERE, "sweep_pages.py"))
                     and PG["report_sha256"] == rp["report_sha256"] and all(os.path.exists(os.path.join(HERE, "fixture_pages", n)) for n in PAGES)))
    gj = os.path.join(HERE, "gate_trial.json")
    if os.path.exists(gj):
        GT = json.load(open(gj))
        rows.append(("gate_trial.json was written by the trial script on disk for the frozen gate and wrapper; its stand-in pinned the present hashes and was removed, and no launch function was called", GT["script_sha256"] == sha(os.path.join(HERE, "gate_trial.py"))
                     and GT["gate_sha256"] == FZ["launch_files"]["launch_gate.py"] and GT["wrapper_sha256"] == FZ["launch_files"]["timed_launch.py"] and all(sha(os.path.join(ROOT, f)) == h for f, h in GT["standin"]["pins"].items())
                     and GT["ran_as_written"] is True and GT["launch_function_called"] is False and GT["standin"]["removed"] is True and GT["gate_record_removed"] is True and not os.path.exists(os.path.join(HERE, "launch_gate_sweep.json"))))
    bad = [s for s, ok in rows if not ok]
    if bad:
        raise SystemExit("evidence does not bind the frozen sources:\n  " + "\n  ".join(bad))
    return rows


# ------------------------------------------------------------------ tables ---------------------------------------------------------------
def tables(FZ, ck, fx, man, q, rw, wit, rcp, tw, src, bound, now, GT=None):
    C = ck["checks"]; T = C["tonic_levels"]; L = [f"# Tonic sweep across the target's gamma cycle: evidence tables of the preparation", "",
         f"Generated by `prep_build.py` on {now} from `freeze.json` and the JSON files of `sweep/`. Each section is referred to by its number in `README.md`. Entries of the form a / b are window 1 / window 2 of one record.", ""]
    L += ["## 1. Sources, patches, frozen files and bindings", "", "| New file | SHA-256 | Derived from | Patch | Lines added | Lines removed | Patch gives the new file | Functions textually equal | changed | new | removed |", "|---|---|---|---|---:|---:|---|---:|---:|---:|---:|"]
    for s in src:
        L.append(f"| `{s['new']}` | `{s['sha']}` | `{s['old']}` (`{s['old_sha'][:8]}…`) | `{s['patch']}` (`{s['patch_sha'][:16]}…`) | {s['added']} | {s['removed']} | {yes(s['applies'])} | {len(s['equal'])} | {len(s['changed'])} | {len(s['new_functions'])} | {len(s['removed_functions'])} |")
    L += [""] + [f"`{s['new']}`: changed {', '.join('`' + k + '`' for k in s['changed']) or 'none'}; new {', '.join('`' + k + '`' for k in s['new_functions']) or 'none'}; removed {', '.join('`' + k + '`' for k in s['removed_functions']) or 'none'}." for s in src]
    L += ["", "| Launch file | SHA-256 |", "|---|---|"] + [f"| `{n}` | `{FZ['launch_files'][n]}` |" for n, _ in LAUNCH]
    L += ["", "| Frozen file | SHA-256 |", "|---|---|"] + [f"| `{k}` | `{v}` |" for k, v in ck["frozen"].items()]
    L += ["", f"Worker pins: {len(man['pins'])}; added to those of release 3b3cfe4: {', '.join('`' + k + '`' for k in C['frozen_sources']['added_pins'])}; changed against bc0c9ba: {len(C['frozen_sources']['changed_vs_bc0c9ba'])}; changed against 3b3cfe4: "
          f"{len(C['frozen_sources']['changed_vs_3b3cfe4'])}.", "", "| Binding | Holds |", "|---|---|"] + [f"| {s} | {yes(ok)} |" for s, ok in bound]
    L += ["", "| Evidence file | SHA-256 |", "|---|---|"] + [f"| `sweep/{n}` | `{sha(os.path.join(B, n))}` |" for n in EVIDENCE] + [f"| `timed_launch_witness.json` | `{sha(os.path.join(HERE, 'timed_launch_witness.json'))}` |", f"| `freeze.json` | `{sha(os.path.join(HERE, 'freeze.json'))}` |"]
    L += [f"| `gate_trial.json` | `{sha(os.path.join(HERE, 'gate_trial.json'))}` |"] if GT else []
    L += [f"| `fixture_pages/{n}` | `{sha(os.path.join(HERE, 'fixture_pages', n))}` |" for n in PAGES if os.path.exists(os.path.join(HERE, "fixture_pages", n))]
    L += ["", "| Script of this folder, not a frozen source | SHA-256 |", "|---|---|"] + [f"| `{n}` | `{sha(os.path.join(HERE, n))}` |" for n in OTHER]
    # 2
    L += ["", "## 2. The ten levels", "", f"g = a₃/(A₃J₃) = {T['gain_repr']} s⁻¹ per mV from the kernel constants a₃ = {T['a3']:g}, A₃ = {T['A3']:g}, J₃ = {T['J3']:g}; gain stored in the pinned file {T['reference']['gain_in_file_repr']} "
          f"(difference {sci(T['reference']['gain_difference'])}); p_native = {T['p_native_per_s']!r} s⁻¹; I_H,lower = {T['I_H_lower_per_s']!r} s⁻¹; I_H,upper = {T['I_H_upper_per_s']!r} s⁻¹; C_ref = {T['C_ref_per_s']!r} s⁻¹; "
          f"upper reference (I_H,upper − I_H,lower)/g = {T['upper_reference_mv']:.6f} mV-equivalent.", "",
          "| v (mV-eq.) | Δp = g v (s⁻¹) | p_target = p_native + Δp (s⁻¹) | Nominal d (mV-eq.) | Δp as printed in the brief | p_target as printed in the brief | p_target bitwise equal | Difference (s⁻¹) | Brief value equals the file gain's |", "|---:|---|---|---:|---|---|---|---|---|"]
    for k, r in T["levels"].items():
        if r["production"]:
            b = r["brief"]; L.append(f"| {num(r['v_mv'], '+g')} | {r['dp_repr'].translate(MINUS)} | {r['p_target_repr']} | {num(r['nominal_d_mv'], '.3f')} | {b['dp'].translate(MINUS)} | {b['p_target']} | {yes(b['p_target_bitwise'])} | {sci(b['p_target_minus_brief'])} | {yes(b['brief_equals_the_gain_of_the_file'])} |")
    z = T["levels"]["p00"]; L += ["", f"Fixture level v = 0: Δp = {z['dp_repr']}, p_target = {z['p_target_repr']} s⁻¹, tonic vector bitwise native: {yes(z['vector_bitwise_native'])}."]
    # 3
    R = C["retention_kernel"]; SR = C["self_replay_identity"]["rows"]; CJ = C["conjugacy_witness"]; ZI = C["zero_increment_and_levels_in_sequence"]; FXW = C["tonic_fixed_state_witness"]; TL = C["spectral_tone_and_leakage"]
    L += ["", "## 3. In-process checks", "", f"`checks.json` of {ck['created']}: {sum(bool(v.get('pass_', v.get('pass'))) for v in C.values())} of {len(C)} checks pass. No worker process and no record; the runs are at most 3 s of model time.", "",
          "| Check | Content | Result |", "|---|---|---|",
          f"| frozen_sources | {len(ck['frozen'])} frozen files at their hashes; pins of bc0c9ba and 3b3cfe4 unchanged; added pins as declared; arms {', '.join(C['frozen_sources']['arms'])}; no arm added | {yes(C['frozen_sources']['pass_'])} |",
          f"| kernel_identity_reused | native bitwise against the accepted kernels: evidence of 3b3cfe4 on the same frozen worker pins | {yes(C['kernel_identity_reused']['pass_'])} |",
          f"| export_adapter_unchanged | five functions of the export adapter textually those of `r1_tdcsbrk.py` | {yes(C['export_adapter_unchanged']['pass_'])} |",
          f"| tonic_levels | section 2; port term equals translation term within {sci(max(r['port_minus_translation_rel'] for r in T['levels'].values()))} | {yes(T['pass_'])} |",
          f"| retention_kernel | body of `chunk_tdcs_ret` equals the {R['text']['frozen_body_lines']} lines of the frozen kernel without the five retention statements; {len(R['runs'])} runs bitwise with retention on and off ({', '.join(R['runs'])}) | {yes(R['pass_'])} |",
          f"| stage_oracle_first_step | retained row sums of the first step against an explicit RK4 step, {len(C['stage_oracle_first_step']['rows'])} cases, all bitwise | {yes(C['stage_oracle_first_step']['pass_'])} |",
          f"| self_replay_identity | {len(SR)} cases of {next(iter(SR.values()))['steps']} steps bitwise; a relative change of one stage input detected in " + "; ".join(f"{k}: {sum(r['relative_change_detected'][k]['stage_input'] for r in SR.values())}" for k in ("one_ulp", "1e-12", "1e-9", "1e-6"))
          + f" of {len(SR)}; one unit in the last place of the tonic input detected in {sum(r['relative_change_detected']['one_ulp']['tonic_input'] for r in SR.values())} | {yes(C['self_replay_identity']['pass_'])} |",
          f"| tonic_fixed_state_witness | every level: only the port derivative of the target changes, by K a₃A₃J₃ Δp; largest relative error {sci(FXW['max_rel_err'])}; every other entry, rates, delivered deviations and row sums bitwise | {yes(FXW['pass_'])} |",
          "| conjugacy_witness | " + "; ".join(f"v = {num(r['v_mv'], '+g')}: right-hand side {sci(r['rhs_max_rel'])} relative, state {sci(r['state_max_abs'])} on a scale of {r['state_scale']:.0f}, rate over 1 s {sci(r['rate_trajectory_max_abs'])} s⁻¹, untranslated start {num(r['untranslated_start_rate_max_abs'], '.3f')} s⁻¹" for r in CJ["rows"].values())
          + f"; tolerances {sci(CJ['tolerances']['rhs_rel'], 0)}, {sci(CJ['tolerances']['state_abs'], 0)}, {sci(CJ['tolerances']['rate_trajectory_abs'], 0)} | {yes(CJ['pass_'])} |",
          f"| zero_increment_and_levels_in_sequence | both initial conditions: v = 0 bitwise native in every output of a 1-s run, each nonzero fixture level differs from the native at step " + ", ".join(sorted({str(r['first_differing_step']) for d in ZI['zero_increment'].values() for k, r in d.items() if k not in ('ok', 'p00')}))
          + f"; {len(ZI['sequence'])} calls of the tonic wrapper in sequence, each returning the state of its declared level; {len(ZI['refused_declarations'])} altered declarations refused; no level kept between calls: {yes(ZI['no_level_kept_between_calls'])} | {yes(ZI['pass_'])} |",
          f"| segmentation | one 1-s run equals two 0.5-s segments at {len(C['segmentation']) - 1} levels | {yes(C['segmentation']['pass_'])} |",
          f"| independent_reference | Kaiti's dense reference, {len(C['independent_reference']['rows'])} rows, largest relative difference {sci(C['independent_reference']['max_rhs_rel'])} | {yes(C['independent_reference']['pass_'])} |",
          f"| cases | {len(C['cases']['ids'])} cases in the declared order; differences from the accepted +1.00 mV case exactly the declared keys; unused elsewhere: {yes(not C['cases']['unused_elsewhere'])} | {yes(C['cases']['pass_'])} |",
          f"| plumbing_and_initial_vectors | {len(C['plumbing_and_initial_vectors']['rows'])} cases through the worker setup: initial vector, tonic input of the level at the kernel, zero field | {yes(C['plumbing_and_initial_vectors']['pass_'])} |",
          f"| spectral_tone_and_leakage | tone test of the accepted densities and tie of the upper-carrier function to the production demodulation | {yes(TL['pass_'])} |",
          f"| gamma_band_rules | section 4 | {yes(C['gamma_band_rules']['pass_'])} |",
          f"| signal_scales | G max_i Σ_j \\|W_ij\\| R_max = {C['signal_scales']['incoming_bound_per_s']:.1f} s⁻¹ ≤ {C['signal_scales']['incoming_per_s']:g} s⁻¹ | {yes(C['signal_scales']['pass_'])} |"]
    # 4
    GB = C["gamma_band_rules"]; L += ["", "## 4. Availability rule of the band [25, 90) Hz on synthetic signals", "",
          f"Signals of {GB['signal']['seconds']:g} s at the integration step, {GB['segments']} Hann segments of {GB['nperseg']} samples, bins of {GB['bin_hz']:g} Hz. Numerically zero level: {sci(GB['zero_power']['rate'], 2)} s⁻² for a rate and "
          f"{sci(GB['zero_power']['incoming'], 2)} s⁻² for an incoming input. Single tones between 48 and 65 Hz: {', '.join(format(x, 'g') for x in GB['single_tones_between_48_and_65_hz'])} Hz.", "",
          "| Signal | Frequency assessed | Frequency (Hz) | Band power | Local peak power | Prominence | Largest bin at a band edge | Reason when unavailable | As expected |", "|---|---|---:|---:|---:|---:|---|---|---|"]
    for k, r in GB["rows"].items():
        L.append(f"| {k.replace('_', ' ')} | {yes(r['assessed'])} | {num(r['f_hz'], '.4f')} | {sci(r['band_power'], 2)} | {sci(r['peak_power'], 2)} | {sci(r['prominence'], 1)} | {yes(r['at_band_edge'])} | {(r['reason'] or '').split(':')[0]} | {yes(r['ok'])} |")
    # 5
    rows = fx["rows"]; L += ["", "## 5. Fixture runs", "", f"`fixture.json` of {fx['created']}, schedule {fx['schedule']['t_total']:g} s with windows {fx['schedule']['win_abs']}, folder `{fx['fixture_dir']}`. " +
          " ".join(f"Phase \"{p['phase']}\": {len(p['jobs'])} process(es), at most {p['max_concurrent']} concurrent, largest monitor gap {p['max_sample_gap_s']:.2f} s, combined peak RSS {p['sum_rss_peak_gb'] / 1e9 if p['sum_rss_peak_gb'] > 1e6 else p['sum_rss_peak_gb']:.2f} GB, stop: {p['stop'] or 'none'}." for p in fx["phases"]), "",
          "| Record | v (mV-eq.) | IC | Command | Folder | Status | Wall (s) | Monitor peak RSS (GB) | Accepted |", "|---|---:|---:|---|---|---|---:|---:|---|"]
    for r in rows:
        L.append(f"| `{r['id'].split('_a1_')[0]}` | {num(r['v_mv'], '+g') if r['v_mv'] is not None else 'native'} | {r['ic']} | {r['cmd']} | {r['dir']} | {r['status']} | {num(r['wall_s'], '.1f')} | {num(r['rss_monitor_max_gb'], '.2f')} | {yes(r['acceptance']['ok'])} |")
    # 6
    L += ["", "## 6. Fixture witnesses", "", "| IC | Level | Arrays equal to the plain replay | Scratch streams equal | Tie of the upper-carrier function | Self-replay bitwise | Tonic input: declared = worker = kernel | Field zero | Physical gate | Largest target rate over range | Smallest target rate (s⁻¹) | Stage file (MB) | Passes |",
          "|---:|---|---:|---|---|---|---|---|---|---:|---:|---:|---|"]
    for ic, w in fx["witnesses"].items():
        for lv in fx["levels"]:
            x = w[lv["label"]]; L.append(f"| {ic} | {num(lv['v_mv'], '+g')} | {x['adapters_on_off']['same']} of {x['adapters_on_off']['arrays']} | {yes(x['adapters_on_off']['scratch_streams_equal'])} | {yes(x['spectra']['tie']['pass_'])} | {yes(all(x['stage_inputs']['checks']['replay_bitwise'].values()))} | "
                                         f"{yes(x['tonic_input']['pass_'])} ({x['tonic_input']['kernel']!r}) | {yes(x['field_zero'])} | {'passes' if x['physical']['gate'] == [] else 'fails'} | {num(x['physical']['target_rate_max_over_sigmoid_range'], '.4f')} | {num(x['physical']['target_rate_min'], '.4f')} | "
                                         f"{x['stage_inputs']['bytes'] / 1e6:.1f} | {yes(x['pass_'])} |")
    L += ["", "| IC | Zero-level record equal to the untreated native: arrays, with adapters | plain worker | Scratch streams (bytes) equal, with adapters | plain | Other inputs: one hash for the four levels | State chains of the nonzero levels differ from the zero level | Initial rates equal native |",
          "|---:|---|---|---|---|---|---|---|"]
    for ic, w in fx["witnesses"].items():
        nt = w["native_tie"]; lv = w["levels"]; L.append(f"| {ic} | {nt['with_adapters']['same']} of {nt['arrays']} | {nt['plain_worker']['same']} of {nt['arrays']} | {yes(nt['scratch_streams_equal_with_adapters'])} ({len(nt['scratch_streams'])} streams, {nt['scratch_bytes']:,}) | "
                                                          f"{yes(nt['scratch_streams_equal_plain'])} | {yes(lv['other_inputs_equal_across_levels'])} | {yes(all(lv['shadow_chain_differs_from_the_zero_level'].values()))} | {yes(all(lv['initial_rates_equal_native'].values()))} |")
    sq = fx["sequence"]; L += ["", f"Levels in sequence in one process (`{sq['command'].split(' sweep ')[0]} … `, {sq['processes']} process):", "",
          "| Position | v (mV-eq.) | IC | Arrays equal to the record of its own process | Export, spectral and stage arrays equal | Tonic record | Kernel boundary | State chain | Scratch streams | Spectral summary | Passes |", "|---:|---:|---:|---|---|---|---|---|---|---|---|"]
    for r in sq["rows"].values():
        L.append(f"| {r['position']} | {num(r['v_mv'], '+g')} | {r['ic']} | {r['archive']['same']} of {r['archive']['arrays']} | {yes(all(r['files_equal_array_by_array'].values()))} | {yes(r['tonic_equal'])} | {yes(r['kernel_boundary_equal'])} | {yes(r['shadow_state_equal'])} | {yes(r['scratch_streams_equal'])} | {yes(r['spectral_summary_equal'])} | {yes(r['pass_'])} |")
    fo = fx["forced_stage_failure"]; L += ["", f"Forced stage-input failure (`{fo['id'].split('_a1_')[0]}`, IC 1402): status {fo['status']}; scratch kept: {yes(bool(fo['scratch_kept_on_disk']))}; archive kept: {yes(fo['archive_kept'])}; retention log written: {yes(fo['retention_file'])}; "
          f"stage file written: {yes(fo['stage_file_written'])}; rejected file kept: {yes(fo['rejected_file_kept'])}; runner row: {fo['runner_row']}; physical gate alone on its archive: {'passes' if fo['physical_gate_alone'] == [] else 'fails'}; witness passes: {yes(fo['pass_'])}."]
    # 7
    RS = rw["fixture_records"]["report_path_on_fixture"]["records_summary"]
    L += ["", "## 7. Fixture records through the report path", "", "Values of 300-s implementation records whose windows begin 100 s after the change of tonic input; they show what the production report tabulates and are no statement about the production outcome. "
          "Each record is compared with the untreated native of the same worker and initial condition.", "",
          "| v (mV-eq.) | IC | Mean incoming input C̄ (s⁻¹) | Achieved position d (mV-eq.) | Mean rate (s⁻¹) | Total rate SD (s⁻¹) | Rate, [25, 90) Hz: largest peak (Hz) | prominence | band power (s⁻²) | local peak power (s⁻²) | Input, [25, 90) Hz: largest peak (Hz) | 74-Hz demodulate applicable | Other parcels with an assessed frequency |",
          "|---:|---:|---|---|---|---|---|---|---|---|---|---|---|"]
    fq = lambda g_: num(g_["f_hz"], ".3f") if g_["assessed"] else "unavailable"
    for r in RS:
        p = r["position"]["rows"]; L.append(f"| {num(r['v_mv'], '+g')} | {r['ic']} | {pair([x['mean_incoming_per_s'] for x in p], '+.2f')} | {pair([x['d_mv'] for x in p], '+.3f')} | {pair(r['target_mean_rate'], '.4f')} | {pair(r['target_rate_sd'], '.4f')} | {' / '.join(fq(x) for x in r['rate_gamma'])} | "
                                           f"{' / '.join(sci(x['prominence']) for x in r['rate_gamma'])} | {' / '.join(sci(x['band_power'], 2) for x in r['rate_gamma'])} | {' / '.join(sci(x['peak_power'], 2) for x in r['rate_gamma'])} | {' / '.join(fq(x) for x in r['incoming_gamma'])} | "
                                           f"{' / '.join(yes(x) for x in r['upper_demodulate_applicable'])} | {' / '.join(str(x['with_an_assessed_frequency_in_the_declared_band']) for x in r['other_parcels_spectra'])} |")
    L += ["", "| v (mV-eq.) | IC | Rate power in 0.01–0.1 Hz: ratio to native | Drive power: ratio | BOLD fluctuation power in 0.01–0.1 Hz, fixed normalization: ratio | own normalization: ratio | Normalization mean, fixed; own (s⁻¹) | Step of the normalized drive, fixed | Transient share of the fixed-normalization power | Flagged windows | Fixed power over rescaled own power, minus one |",
          "|---:|---:|---|---|---|---|---|---:|---|---|---|"]
    for r in RS:
        s = r["slow_powers"]; tx = r["transient"]; col = lambda k: " / ".join(sci(x[k]["ratio_to_native"], 2) for x in s["rows"])
        L.append(f"| {num(r['v_mv'], '+g')} | {r['ic']} | {col('rate_iso')} | {col('drive_iso')} | {col('bold_fixed_iso')} | {col('bold_own_iso')} | {num(s['normalization']['fixed_native_mean_drive_per_s'], '.2f')}; {num(s['normalization']['own_mean_drive_per_s'], '.2f')} | "
                 f"{num(tx['rows'][0]['fixed']['step'], '+.4f')} | {' / '.join(sci(x['fixed']['fraction']) for x in tx['rows'])} | {', '.join(str(x) for x in tx['affected_windows']) or 'none'} | {' / '.join(sci(x['fixed_over_rescaled_own_minus_one']) for x in tx['rows'])} |")
    # 8
    L += ["", "## 8. Target spectra and slow powers recomputed from the saved outputs", "", f"`recompute.json` of {rcp['created']}: {rcp['records']} fixture records, {rcp['windows']} windows; the target is replayed alone from each saved stage file.", "",
          "| v (mV-eq.) | IC | Rate density bitwise equal to the stored one | Incoming density, largest relative difference | Band diagnostics of the rate equal the result | Slow powers against the archive, largest relative difference (rate; drive; BOLD own; BOLD fixed) | Normalization mean, relative difference | Passes |", "|---:|---:|---|---|---|---|---|---|"]
    for r in rcp["rows"].values():
        L.append(f"| {num(r['v_mv'], '+g')} | {r['ic']} | {' / '.join(yes(x['rate_density_bitwise']) for x in r['windows'])} | {' / '.join(sci(x['incoming_density_max_rel']) for x in r['windows'])} | {' / '.join(yes(x['rate_band_diagnostics_equal_the_result']) for x in r['windows'])} | "
                 + "; ".join(sci(max(x["slow_powers"][k]["rel"] for x in r["windows"])) for k in ("rate", "drive", "bold_own", "bold_fixed")) + f" | {sci(r['normalization_mean']['rel'])} | {yes(r['ok'])} |")
    # 9
    FR = rw["fixture_records"]; OB = rw["band_power_and_observer"]; LO = OB["linear_observer"]; OR_ = rw["older_references"]; UC = FR["unavailable_carriers"]
    L += ["", "## 9. Report witnesses", "", f"`report_witness.json` on report script `{rw['script_sha256'][:8]}…`: status {rw['status']}. Frozen admission rules under this script's assignments: {len(rw['frozen_admission_rules']['refusal_witnesses'])} refusals, a consistent two-worker block admitted: "
          f"{yes(rw['frozen_admission_rules']['consistent_two_worker_block_admitted'])}. Functions kept textually: " + "; ".join(f"{len(k['textually_equal'])} from `{os.path.basename(k['source'])}`" for k in rw["kept_functions"]) + ".", "",
          f"Carrier rule against the frozen estimator: {rw['carrier_rule']['cases']} cases, all equal. Rule of the declared band on synthetic densities: {rw['band_rule']['cases']} cases, all as expected. Band power of the report against the accepted estimator "
          f"`network82_auto.spec`, executed from its source text: largest relative difference {sci(max(r['relative_difference'] for r in OB['band_power'].values()))} on {len(OB['band_power'])} series. Linear observer `hemodynamics.linear_exact`: gain to a constant input {LO['dc_gain']:.6f}; "
          f"eigenvalues (s⁻¹) " + ", ".join(f"{num(e[0], '.3f')}{'' if e[1] == 0 else (' ± ' + num(abs(e[1]), '.3f') + 'i')}" for e in LO["eigenvalues_per_s"] if e[1] >= 0) + f"; slowest decay {LO['slowest_decay_per_s']:.3f} s⁻¹.", "",
          "| Schedule | Window | Seconds after the step | Band power of the unit-step response | Largest departure from the final value | Departure at the window start |", "|---|---:|---:|---|---|---|"]
    for w, u in enumerate(LO["unit_step_on_the_fixture_schedule"]["rows"]):
        L.append(f"| fixture (240 s retained) | {w + 1} | {u['seconds_after_the_step']:g} | {sci(u['power'], 2)} | {sci(u['max_abs_departure'], 2)} | {sci(u['departure_at_window_start'], 2)} |")
    for w, u in enumerate(OR_["records"][0]["transient"]["unit_step"]["rows"]):
        L.append(f"| production (2400 s retained) | {w + 1} | {u['seconds_after_the_step']:g} | {sci(u['power'], 2)} | {sci(u['max_abs_departure'], 2)} | {sci(u['departure_at_window_start'], 2)} |")
    L += ["", f"Older reference files (`{OR_['folder']}`, two accepted production records referenced to the block-N natives, read as stand-ins):", "",
          "| Record | IC | Reference archive carries window mean drive | Reference mean drive, windows; normalization interval (s⁻¹) | Record mean drive, normalization interval (s⁻¹) | Ratios to native: rate; drive; BOLD fixed; BOLD own | Step of the normalized drive, fixed | Transient share of the fixed-normalization power | Flagged windows | Fixed power over rescaled own power, minus one |",
          "|---|---:|---|---|---:|---|---:|---|---|---|"]
    for r in OR_["records"]:
        md = r["mean_drive"]["rows"]; s = r["slow_powers"]["rows"]; tx = r["transient"]
        L.append(f"| `{r['id'].split('_a1_')[0]}` | {r['ic']} | {yes(r['reference_archive_has_window_mean_drive'])} | {pair([md[0]['reference'], md[1]['reference']], '.2f')}; {num(md[2]['reference'], '.4f')} | {num(md[2]['record'], '.4f')} | "
                 + "; ".join(" / ".join(sci(x[k]["ratio_to_native"], 2) for x in s) for k in ("rate_iso", "drive_iso", "bold_fixed_iso", "bold_own_iso"))
                 + f" | {num(tx['rows'][0]['fixed']['step'], '+.4f')} | {' / '.join(sci(x['fixed']['fraction']) for x in tx['rows'])} | {', '.join(str(x) for x in tx['affected_windows']) or 'none'} | {' / '.join(sci(x['fixed_over_rescaled_own_minus_one']) for x in tx['rows'])} |")
    nrec = [r for r in FR["records"] if r["tonic"]]
    L += ["", f"Fixture records: {len(FR['records'])} admitted by the frozen record admission and the frozen physical check, {len(nrec)} of them with the tonic, export, spectral and stage admissions of this script; every chunk of every stage file replayed in plain Python "
          f"({sum(r['stage_admission']['independent_chunk_replay']['chunks'] for r in nrec)} chunks, {sum(r['stage_admission']['independent_chunk_replay']['seconds'] for r in nrec) / len(nrec):.1f} s per record on average); largest deviation of the recomputed diagnostics of the declared band "
          f"from the sidecars {sci(max(max(v for k, v in r['spectra_admission']['summary_max_rel_dev'].items() if k.startswith('gamma_')) for r in nrec))}; scratch streams equal to the plain replay for {len(FR['scratch_streams'])} records; scores of the zero-level records equal to the native: "
          f"{yes(FR['zero_increment_scores_equal_native'])}; {len(FR['refusals'])} refusals of altered copies; {len(UC['admitted_copies'])} altered copies with a zero demodulate or density admitted with their diagnostics marked unavailable; saved records with a window without an applicable 74-Hz line: "
          f"{len(UC['saved_records_with_a_window_without_an_upper_line'])}; saved records with an unavailable frequency of the declared band at the target: {len(UC['saved_records_with_an_unavailable_frequency_of_the_declared_band'])}.", "",
          "Refusals: " + ", ".join(f"`{k}`" for k in FR["refusals"]) + ". Alterations that the frozen rules do not make this report read, admitted: " + (", ".join(f"`{k}`" for k in FR.get("alterations_not_read_by_this_report") or {}) or "none") + ".", "",
          f"Frozen admission on the real manifest and queue with a ledger of the launcher's shape and no records ({len(rw['manifest_admission']['ids'])} ids, {rw['manifest_admission']['workers']} workers): first refusals " + "; ".join(f"\"{x}\"" for x in rw["manifest_admission"]["first_refusals"]) + "."]
    # 10
    AI = wit["acceptance_and_identity"]; flat = [k for k in wit if isinstance(wit[k], dict) and "pass_" in wit[k]]
    L += ["", "## 10. Run witnesses", "", f"`run_witnesses.json` of {wit['created']} on launcher `{wit['launcher_sha256'][:8]}…` and coordinator `{wit['coordinator_sha256'][:8]}…`: pass_all {yes(wit['pass_all'])}. Launch-gate and binding witnesses ({len(flat)}): " + ", ".join(f"`{k}`" for k in flat)
          + f". Coordinator witnesses of `r1_tdcsdose`, run unchanged: {sum(v['pass_'] for v in wit['coordinator_17'].values())} of {len(wit['coordinator_17'])} pass. Gate and failure witnesses of `r1_tdcsdose_run`: {sum(v['pass_'] for v in wit['gate_and_failure'].values())} of {len(wit['gate_and_failure'])} pass.", "",
          "| Fixture record | v (mV-eq.) | Saved record accepted | Refusals of altered copies | Refusals of altered cases and results | Passes |", "|---|---:|---|---:|---:|---|"]
    for cid, r in AI.items():
        L.append(f"| `{cid.split('_a1_')[0]}` ({cid.split('_ic')[1][:4]}) | {num(r['v_mv'], '+g')} | {yes(r['saved_accepted'])} | {sum(v['refused'] for v in r['refusals'].values())} of {len(r['refusals'])} | {sum(v['refused'] for v in r['identity_refusals'].values())} of {len(r['identity_refusals'])} | {yes(r['pass_'])} |")
    # 11
    L += ["", "## 11. Queue and manifest", "", f"Queue SHA-256 `{man['queue_sha256']}`; manifest SHA-256 `{sha(os.path.join(B, 'manifest.json'))}`; initial vectors `{man['initial_vectors']['sha256']}` ({', '.join(f'IC {k}: {v} cases' for k, v in man['initial_vectors']['cases_per_vector'].items())}).", "",
          "| # | Record | v (mV-eq.) | IC | p_target (s⁻¹) | Reference |", "|---:|---|---:|---:|---|---|"]
    for i, c in enumerate(q["queue"]):
        t_ = c["field"]["tonic"]; L.append(f"| {i + 1} | `{c['id']}` | {num(t_['v_mv'], '+g')} | {c['ic']} | {t_['p_target_per_s']!r} | `{c['native_reference']['id']}` |")
    # 12
    E = man["estimate"]["block"]; mc = man["measured_costs"]; ms = man["measured_sizes"]; ad = [r for r in rows if r["cmd"] == "record_fixture"]; pl = [r for r in rows if r["cmd"] == "record_fixture_plain" and r["v_mv"] is not None]; sqr = [r for r in rows if r["cmd"] == "record_fixture_sequence"]
    L += ["", "## 12. Cost", "", f"Measured 3000-s records of the same worker form ({len(mc)} records, releases {', '.join(sorted({str(m['release']) for m in mc}))}): {min(m['wall_s'] for m in mc):.0f} to {max(m['wall_s'] for m in mc):.0f} s each with two workers, coordinator peak RSS "
          f"{min(m['rss_monitor_max_gb'] for m in mc):.1f} to {max(m['rss_monitor_max_gb'] for m in mc):.1f} GB per worker. Sizes per record: all-parcel demodulation {ms['diagnostic_export_bytes'][0] / 1e6:.1f} MB, spectral file {ms['spectral_export_bytes'][0] / 1e6:.2f} MB, stage inputs {ms['stage_inputs_bytes'][0] / 1e6:.1f} MB.", "",
          "| Fixture records (300 s) | Records | Wall (s) | Monitor peak RSS (GB) |", "|---|---:|---|---|",
          f"| with adapters, own process | {len(ad)} | {rng([r['wall_s'] for r in ad], '.1f')} | {rng([r['rss_monitor_max_gb'] for r in ad], '.2f')} |", f"| plain worker (levels) | {len(pl)} | {rng([r['wall_s'] for r in pl], '.1f')} | {rng([r['rss_monitor_max_gb'] for r in pl], '.2f')} |",
          f"| with adapters, three in one process | {len(sqr)} | {rng([r['wall_s'] for r in sqr], '.1f')} | {rng([r['rss_monitor_max_gb'] for r in sqr], '.2f')} (the process) |"]
    L += ["", "| Fixture level | Wall with adapters, IC 1402 / IC 1401 (s) | Spectra pass (s) | Demodulation pass (s) | Stage file written and checked (s) |", "|---:|---|---|---|---|"]
    for lv in fx["levels"]:
        xs = [fx["witnesses"][str(ic)][lv["label"]] for ic in (1402, 1401)]
        L.append(f"| {num(lv['v_mv'], '+g')} | {pair([x['cost']['wall_s']['with_adapters'] for x in xs], '.1f')} | {pair([x['cost']['spectra']['psd_s'] for x in xs], '.2f')} | {pair([x['cost']['spectra']['demod_s'] for x in xs], '.2f')} | {pair([x['stage_inputs']['cost']['write_s'] + x['stage_inputs']['cost']['check_s'] for x in xs], '.2f')} |")
    L += ["", f"Block of {E['records']} records at {E['record_wall_s'][0]:.0f} to {E['record_wall_s'][1]:.0f} s per record: two workers {E['two_workers_s'][0]:.0f} to {E['two_workers_s'][1]:.0f} s ({E['two_workers_s'][0] / 3600:.2f} to {E['two_workers_s'][1] / 3600:.2f} h); one worker "
          f"{E['one_worker_s'][0]:.0f} to {E['one_worker_s'][1]:.0f} s ({E['one_worker_s'][0] / 3600:.2f} to {E['one_worker_s'][1] / 3600:.2f} h); shared ceiling {man['estimate']['block_ceiling_s']:.0f} s; a record is not started when {man['estimate']['record_s']:.0f} s exceed the remaining time, "
          f"so one worker could start {E['records_startable_with_one_worker']} of the {E['records']} records. Free disk at planning {man['disk']['free_gb_at_plan']:.0f} GB; required per running record {man['disk']['free_gb_required_per_record']:.0f} GB."]
    # 13
    L += ["", "## 13. Witness of the timed launch wrapper", "", f"`timed_launch_witness.json` of {tw['created']} on wrapper `{tw['wrapper_sha256'][:8]}…` and gate `{tw['gate_sha256'][:8]}…`: {sum(r['ok'] for r in tw['cases'].values())} of {len(tw['cases'])} cases as expected; process classification as expected: "
          f"{yes(tw['process_classification']['ok'])}. Injected probe results and an injected clock; no simulation, gate or launcher was run. Bound on a late start: {tw['max_late_s_default']:g} s (`MAX_LATE_S`), condition `{tw['due_time_condition']}`, which applies to a wrapper armed before its due time; "
          f"a negative, infinite or non-numeric bound is refused at arming: {yes(tw['invalid_bound']['ok'])} ({', '.join(tw['invalid_bound']['values'])}).", "",
          "| Case | Armed before the due time | Proceeded after the due time (s) | Bound (s) | Exit code | Probes called, in order | Refused at | Checks not run | Launcher started | As expected |", "|---|---|---:|---:|---:|---|---|---|---|---|"]
    for k, r in tw["cases"].items():
        L.append(f"| {k.replace('_', ' ')} | {yes(r['due_time']['bound_applies'])} | {r['late_by_s']:g} | {r['max_late_s']:g} | {r['exit_code']} | {', '.join(r['calls']) or '—'} | {(r['refused'] or {}).get('condition') or '—'} | {', '.join((r['refused'] or {}).get('not_run') or []) or '—'} | {'injected stand-in called' if r['launched'] else ('dry run' if (r['launcher'] or {}).get('started') is False else 'no')} | {yes(r['ok'])} |")
    rp = tw["real_probes"]["readings"]; L += ["", f"Real readings of the three machine probes at the time of the witness, as information: mains power {yes(rp['mains_power']['ok'])} (\"{rp['mains_power']['raw'].splitlines()[0]}\"); lid open {yes(rp['lid_open']['ok'])} ({'; '.join(rp['lid_open']['raw'])}); "
          f"simulation processes found {len(rp['idle_allocation']['raw'])}."]
    if GT:
        g_, w_, w2 = GT["gate"], GT["wrapper"], GT["wrapper_armed_before_the_due_time"]
        L += ["", f"Trial with the real probes (`gate_trial.json` of {GT['created']}, script `gate_trial.py` `{GT['script_sha256'][:8]}…`) against a stand-in audit written outside the repository and removed afterwards: {GT['standin']['n']} pinned files, release named "
              f"{GT['head']}; gate exit code {g_['exit_code']}; memory level {g_['memory_level']}; free disk {g_['free_gb']} GB against {g_['free_gb_required_per_record']} GB required per record; \"{g_['power']}\"; launch problems of the file gate: "
              f"{len(g_['launch_problems'])}; other workers: {len(g_['other_workers'])}; other `r1_tdcs` processes: {len(g_['tdcs_processes'])}; pinned files untracked at that moment: {len(g_['pinned_untracked'])}; pinned tracked files modified: "
              f"{len(g_['pinned_modified_uncommitted'])}. It is no release.", "", "| Condition of the gate | Held in the trial |", "|---|---|"] + [f"| `{k}` | {yes(v)} |" for k, v in g_["conditions"].items()]
        L += ["", f"Wrapper in the trial, armed after its due time: exit code {w_['exit_code']}, dry run; refused at: {(w_['refused'] or {}).get('condition') or '—'}. Armed before its due time (armed {w2['armed']}, due {w2['due_local']}, proceeded {w2['proceeded']}): "
              f"waited {w2['waited_s']:.2f} s, proceeded {w2['late_by_s']:.3f} s after the due time, wait assertion `{w2['wait_assertion'].get('command')}` found running after the wait: {yes(w2['wait_assertion_held'])}; exit code {w2['exit_code']}, dry run; refused at: "
              f"{(w2['refused'] or {}).get('condition') or '—'}. Launch function called in either run: {yes(GT['launch_function_called'])}.", "", "| Check of the wrapper | Run | Time | Passed |", "|---|---|---|---|"]
        L += [f"| {c['name'].replace('_', ' ')} | {lab} | {c['time']} | {yes(c['ok'])} |" for lab, w in (("armed after the due time", w_), ("armed before the due time", w2)) for c in w["checks"]]
    return "\n".join(L) + "\n"


sys.path.insert(0, HERE)
from prep_readme import readme   # the prose of the readiness note, with its numbers passed in from the evidence


def main():
    FZ = json.load(open(os.path.join(HERE, "freeze.json"))); ck, fx, q, man, rw, wit, rcp = (J(n) for n in ("checks.json", "fixture.json", "queue.json", "manifest.json", "report_witness.json", "run_witnesses.json", "recompute.json"))
    tw = json.load(open(os.path.join(HERE, "timed_launch_witness.json"))); src = source_rows(); bound = binding(FZ, ck, fx, man, q, rw, wit, rcp, tw, src); now = time.strftime("%B %-d, %Y, %H:%M %Z")
    GT = json.load(open(os.path.join(HERE, "gate_trial.json"))) if os.path.exists(os.path.join(HERE, "gate_trial.json")) else None
    RM = [ln[2:] for ln in difflib.ndiff(functions(os.path.join(CODE, NEW[1][1]))["run_main"].splitlines(), functions(os.path.join(CODE, NEW[1][0]))["run_main"].splitlines()) if ln.startswith("+ ")]   # lines of the production entry that differ from the closing-edge launcher
    open(os.path.join(HERE, "prep_tables.md"), "w").write(tables(FZ, ck, fx, man, q, rw, wit, rcp, tw, src, bound, now, GT))
    open(os.path.join(HERE, "README.md"), "w").write(readme(FZ, ck, fx, man, q, rw, wit, rcp, tw, src, bound, now, dict(sha=sha, num=num, sci=sci, rng=rng, srng=srng, pair=pair, yes=yes, B=B, HERE=HERE, ROOT=ROOT, NEW=NEW, LAUNCH=LAUNCH, GT=GT, RM=RM)))
    print("written prep_tables.md, README.md and", ", ".join(s["patch"] for s in src), "at", now)


if __name__ == "__main__":
    main()
