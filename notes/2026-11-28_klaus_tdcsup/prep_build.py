"""Generates prep_tables.md, README.md and the saved patches of this folder from the JSON evidence of the base phase (base/checks.json,
fixture.json, queue.json, manifest.json, report_witness.json, run_witnesses.json) and from the current sources. No simulation code is
imported; every number of the two notes is read from those files, and the time of writing is read from the clock.

    ../../manuscript/code/.venv/bin/python prep_build.py
"""
import ast, difflib, hashlib, json, os, subprocess, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); B = os.path.join(HERE, "base"); CODE = os.path.join(ROOT, "manuscript", "code", "ping")
NEW = (("r1_tdcsup.py", "r1_tdcsdeep.py", "worker driver: cases, tonic wrapper, spectra and upper-carrier demodulation, retention kernel, stage file and replay, acceptance, checks, fixture"),
       ("r1_tdcsup_run.py", "r1_tdcsdeep_run.py", "launch entry on the reviewed coordinator, one phase at a time: plan, witness, run"),
       ("r1_tdcsup_report.py", "r1_tdcsdeep_report.py", "admission of a phase with independent tonic, export, spectral, stage and shadow checks; scoring; mean drive, all-parcel means, reference distance, spectra, settling"))
FZ = json.load(open(os.path.join(HERE, "freeze.json")))                       # written at the freeze by one command: the three hashes by shasum, the commit by git, the time by date
FROZEN_SOURCES = FZ["sources"]; FREEZE = f"The three sources are frozen for Kaiti's review at the tree of commit {FZ['commit']} ({FZ['time']})"
STATES = ("U", "U_minus1", "U_plus1"); LAB = dict(U="U", U_minus1="U−1", U_plus1="U+1", untreated_native="untreated native")
ROLE = {"r1_tdcs.py": "accepted driver (bc0c9ba): kernel, record worker, witnesses", "r1_tdcsdose.py": "worker driver of 3b3cfe4: physical gate, archive-based acceptance", "r1_tdcsdose_run.py": "reviewed coordinator: schedule, run_block",
        "r1_tdcsdose_report.py": "admission and scoring of 3b3cfe4", "r1_tdcs_report.py": "record and reference admission, comparison", "r1_tdcsext.py": "worker driver of the extension 0cbd518: not imported",
        "r1_tdcsext_run.py": "launcher of the extension 0cbd518: not imported", "r1_tdcsext_report.py": "report of the extension 0cbd518: not imported",
        "r1_tdcsbrk.py": "worker driver of the bracket 995cf71: not imported; source of the copied export adapter", "r1_tdcsbrk_run.py": "launcher of the bracket 995cf71: not imported", "r1_tdcsbrk_report.py": "report of the bracket 995cf71: source of five kept functions",
        "r1_tdcsdeep.py": "worker driver of the deep tonic state: not imported; base of the saved patch", "r1_tdcsdeep_run.py": "launcher of the deep tonic state: not imported; base of the saved patch",
        "r1_tdcsdeep_report.py": "report of the deep tonic state: not imported; base of the saved patch and source of seven kept functions"}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def J(name, folder=B):
    p = os.path.join(folder, name); return json.load(open(p)) if os.path.exists(p) else None


SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def num(x, fmt=".3f"):
    """A number with a true minus sign; a missing value as a dash."""
    return "—" if x is None else format(x, fmt).replace("-", "−")


def rng(vals, fmt=".3f"):
    """Smallest and largest value; an en dash between positive values, the word to where a value is negative."""
    vals = [v for v in vals if v is not None]
    if not vals:
        return "—"
    a, b = num(min(vals), fmt), num(max(vals), fmt); return a if a == b else (f"{a} to {b}" if min(vals) < 0 else f"{a}–{b}")


def sci(x):
    if x is None:
        return "—"
    if x == 0:
        return "0"
    m, e = f"{x:.1e}".split("e"); return f"{m} × 10{str(int(e)).translate(SUP)}"


def yes(b):
    return "yes" if b else "no"


def P2(v, fmt=".3f"):
    return " / ".join(num(x, fmt) for x in v)


def functions(path):
    """Per top-level function: its source text, and a dump of its arguments and of its body without the docstring."""
    src = open(path).read(); out = {}
    for n in ast.parse(src).body:
        if isinstance(n, ast.FunctionDef):
            doc = bool(n.body and isinstance(n.body[0], ast.Expr) and isinstance(getattr(n.body[0], "value", None), ast.Constant) and isinstance(n.body[0].value.value, str))
            out[n.name] = (ast.get_source_segment(src, n), ast.dump(n.args) + ast.dump(ast.Module(body=n.body[1:] if doc else n.body, type_ignores=[])))
    return out


def source_rows():
    """Per new source: the unified diff against its deep-tonic source, saved as a patch, and the functions of the two files compared as text."""
    rows = []
    for new, old, _ in NEW:
        la = open(os.path.join(CODE, old)).read().split("\n"); lb = open(os.path.join(CODE, new)).read().split("\n"); d = list(difflib.unified_diff(la, lb, old, new, lineterm="", n=2)); name = f"diff_{new[:-3]}.patch"
        open(os.path.join(HERE, name), "w").write("\n".join(d) + "\n"); fa, fb = functions(os.path.join(CODE, old)), functions(os.path.join(CODE, new))
        with tempfile.TemporaryDirectory() as tmp:                              # the saved patch, applied to the deep-tonic source with patch(1), must give the new source
            out = os.path.join(tmp, new); ok = subprocess.run(["patch", "-s", "-o", out, os.path.join(CODE, old), os.path.join(HERE, name)], capture_output=True).returncode == 0 and sha(out) == sha(os.path.join(CODE, new))
        rows.append(dict(patch=name, old=old, new=new, added=sum(1 for l in d if l.startswith("+") and not l.startswith("+++")), removed=sum(1 for l in d if l.startswith("-") and not l.startswith("---")), sha=sha(os.path.join(HERE, name)), reproduces=bool(ok),
                         same=sorted(k for k in fb if k in fa and fa[k][0] == fb[k][0]), changed=sorted(k for k in fb if k in fa and fa[k][0] != fb[k][0]), docstring_only=sorted(k for k in fb if k in fa and fa[k][0] != fb[k][0] and fa[k][1] == fb[k][1]), new_functions=sorted(k for k in fb if k not in fa), dropped=sorted(k for k in fa if k not in fb), lines=len(lb)))
    return rows


def binding(ck, fx, man, q, rw, wit):
    """Every evidence file of base/ against the three frozen sources and against each other; raises on the first mismatch."""
    P = "manuscript/code/ping/"; d, l, r = (FROZEN_SOURCES[k] for k in ("r1_tdcsup.py", "r1_tdcsup_run.py", "r1_tdcsup_report.py")); rows = []
    def need(name, ok):
        rows.append((name, bool(ok)))
        if not ok:
            raise SystemExit(f"evidence does not bind the frozen sources: {name}")
    need("the three source files have the frozen hashes", all(sha(os.path.join(CODE, k)) == v for k, v in FROZEN_SOURCES.items()))
    need("checks.json: passes, on the frozen worker driver, which is among its worker pins", ck["pass_all"] and ck["driver_sha256"] == d == ck["pins"][P + "r1_tdcsup.py"])
    need("fixture.json: passes, on the frozen worker driver, with the worker pins of checks.json", fx["pass_all"] and fx["driver_sha256"] == d and fx["pins"] == ck["pins"])
    need("manifest.json: frozen worker driver, launcher and report script, the worker pins of checks.json", man["driver_sha256"] == d and man["launcher_sha256"] == l and man["report_pins"][P + "r1_tdcsup_report.py"] == r and man["pins"] == ck["pins"])
    need("queue.json: the hash named by the manifest; the ids of the manifest", sha(os.path.join(B, "queue.json")) == man["queue_sha256"] and [c["id"] for c in q["queue"]] == man["ids"])
    need("initial_vectors.json: the hash named by the manifest", sha(os.path.join(B, man["initial_vectors"]["file"])) == man["initial_vectors"]["sha256"])
    fxh = sorted([w[k][f]["sha256"] for w in fx["witnesses"].values() for k in STATES for f in ("export", "spectra")] + [w["U"]["stage_inputs"]["sha256"] for w in fx["witnesses"].values()])
    rwh = sorted([x[k] for x in rw["fixture_records"]["records"] if x.get("tonic") for k in ("export_sha256", "spectra_sha256")] + [x["stage_sha256"] for x in rw["fixture_records"]["records"] if x.get("stage_sha256")])
    need("report_witness.json: passes, on the frozen report script, on the exports, spectral files and stage files of fixture.json, on this manifest and queue",
         rw["status"] == "pass" and rw["script_sha256"] == r and fxh == rwh and rw["manifest_admission"]["manifest_sha256"] == sha(os.path.join(B, "manifest.json")) and rw["manifest_admission"]["queue_sha256"] == man["queue_sha256"])
    need("run_witnesses.json: passes, on the frozen launcher and the reviewed coordinator, with the launch state clean", wit["pass_all"] and wit["launcher_sha256"] == l and wit["launch_state"]["pass_"] and wit["worker_driver_unchanged"]["sha256"] == d)
    need("the pinned isolated-parcel reference of the tonic rule has the hash the worker, the manifest and the report name",
         ck["checks"]["tonic_increment"]["reference"]["sha256"] == ck["checks"]["tonic_increment"]["reference"]["pinned_sha256"] == man["tonic"]["reference"]["sha256"] == rw["tonic_state"]["reference"]["sha256"]
         == sha(os.path.join(ROOT, man["tonic"]["reference"]["file"])))
    return rows


def tables(ck, fx, man, q, rw, wit, bound, src):
    C = ck["checks"]; frozen = ck["frozen"]; exp = C["frozen_sources"]["expected"]; T = []; add = T.append; ICS = ("1402", "1401"); W = fx["witnesses"]; rows = fx["rows"]; fr = rw["fixture_records"]; RX = {(str(r["ic"]), r["kind"]): r["spectra_admission"]["windows"] for r in fr["records"] if r.get("spectra_admission")}
    open(os.path.join(HERE, "diff_chunk_tdcs_ret.patch"), "w").write("\n".join(C["retention_kernel"]["text"]["diff"]) + "\n")
    fsch = fx["schedule"]; fwn = fsch["win_abs"]; on = q["queue"][0]["onset"]; wn = on["windows_abs"]; F0 = W["1402"]["U"]["spectra"]["tie"]["f0_hz"]; HW = man["decisions"]["line_half_width_hz"]; UB = "{:g}–{:g} Hz".format(*man["decisions"]["line_bands_hz"]["upper"]); LBD = "{:g}–{:g} Hz".format(*man["decisions"]["line_bands_hz"]["lower"]); SR = W["1402"]["U"]["physical"]["sigmoid_range"]
    assert [25.0, 60.0] in q["queue"][0]["fast_measurement"]["bands_hz"]              # the band of the frozen regime screen, named in the legacy rows
    add("# PING+ upper tonic state U at target 25: every preparation check of the baseline phase passes on one set of hashes\n")
    add("Generated by `prep_build.py` from `base/checks.json`, `base/fixture.json`, `base/manifest.json`, `base/queue.json`, `base/run_witnesses.json` and `base/report_witness.json`. Fixture records are compressed "
        f"{fsch['t_total']:g}-s implementation records (shadow {fsch['shadow_end']:g} s, ramp {fsch['shadow_end']:g}–{fsch['ramp_end']:g} s, windows [{fwn[0][0]:g}, {fwn[0][1]:g}) s and [{fwn[1][0]:g}, {fwn[1][1]:g}) s); they are evidence on the "
        "implementation, not results.\n")
    add(f"{FREEZE}. Every file of `base/` was produced from them. `prep_build.py` writes these tables only if each of the following holds:\n"); T.extend(f"- {name}: {yes(ok)}" for name, ok in bound)
    add(f"\nCreated: checks `{ck['created']}`, fixture `{fx['created']}`, manifest `{man['created']}`, run witnesses `{wit['created']}`.\n")
    ri = J("rerun_identity.json")
    if ri:
        add(f"The fixture ran twice. After the first run the worker driver changed in code that runs after the trajectory (the tie of the upper-carrier function, declaration texts, in-process checks), and the fixture was run again on the frozen "
            f"driver. `rerun_identity.py` compares the saved arrays of the two runs bitwise (`base/rerun_identity.json`, {ri['created']}): {ri['files']} files of {ri['files_in_the_earlier_folder']} in the earlier folder, {ri['arrays']} arrays, files with a "
            f"differing array {len(ri['files_with_a_differing_array'])}, files missing in the earlier folder {len(ri['files_missing_in_the_earlier_folder'])}; passes: {yes(ri['pass_'])}, on the worker driver of this fixture: "
            f"{yes(ri['current_worker_driver_sha256'] == fx['driver_sha256'])}.\n")
    # 1
    add(f"## 1. {WORD[len(NEW)].capitalize()} new sources are frozen and {WORD[len(exp)]} earlier files are at their reviewed hashes\n"); add("| File | SHA-256 | State | Role |\n|---|---|---|---|")
    for f, _, role in NEW:
        add(f"| `{f}` | `{sha(os.path.join(CODE, f))}` | new, frozen for review | {role} |")
    for f, h in exp.items():
        cur = sha(os.path.join(ROOT, f)); add(f"| `{os.path.basename(f)}` | `{cur}` | {'frozen, equal to its reviewed hash' if cur == h == frozen[f] else 'DIFFERS FROM ITS REVIEWED HASH'} | {ROLE[os.path.basename(f)]} |")
    fs = C["frozen_sources"]
    add(f"\nWorker pins: {len(ck['pins'])}, of which {fs['pins_3b3cfe4']} are those of 3b3cfe4 (changed: {len(fs['changed_vs_3b3cfe4'])}; against bc0c9ba: {len(fs['changed_vs_bc0c9ba'])} of {fs['pins_bc0c9ba']} changed) and the added ones are "
        f"{', '.join('`' + a + '`' for a in fs['added_pins'])}. Worker driver of the checks: `{ck['driver_sha256']}`; of the fixture: `{fx['driver_sha256']}`; current file: `{sha(os.path.join(CODE, 'r1_tdcsup.py'))}`.\n")
    add("Saved patches: each new source against the deep-tonic source it is derived from (unified diff, two lines of context), and the functions of the two files compared as text.\n")
    add("| Patch | Sources | Lines added | Lines removed | Functions textually equal | changed | new | dropped | Applied to the old source, gives the new source | SHA-256 |\n|---|---|---:|---:|---:|---:|---:|---:|---|---|")
    for r in src:
        add(f"| `{r['patch']}` | `{r['old']}` → `{r['new']}` | {r['added']} | {r['removed']} | {len(r['same'])} | {len(r['changed'])} | {len(r['new_functions'])} | {len(r['dropped'])} | {yes(r['reproduces'])} | `{r['sha'][:16]}…` |")
    vt = C["retention_kernel"]["text"]
    add(f"| `diff_chunk_tdcs_ret.patch` | `r1_tdcs.chunk_tdcs` → `r1_tdcsup.chunk_tdcs_ret` | {len(vt['added'])} statements | 0 | | | | | | `{sha(os.path.join(HERE, 'diff_chunk_tdcs_ret.patch'))[:16]}…` |\n")
    for r in src:
        add(f"`{r['new']}` against `{r['old']}`: textually equal {', '.join('`' + k + '`' for k in r['same']) or '—'}; changed {', '.join('`' + k + '`' for k in r['changed']) or '—'}, of which in the docstring only {', '.join('`' + k + '`' for k in r['docstring_only']) or '—'}; new {', '.join('`' + k + '`' for k in r['new_functions']) or '—'}; "
            f"dropped {', '.join('`' + k + '`' for k in r['dropped']) or '—'}.\n")
    eb = C["export_adapter_unchanged"]; add(f"Export adapter copied from `r1_tdcsbrk.py`: {', '.join(f'`{k}` {yes(v)}' for k, v in eb['functions'].items())} (textually equal to the frozen source).\n")
    # 2
    ti = C["tonic_increment"]; st = ti["state"]; add("## 2. The tonic state follows from the pinned reference and the kernel constants, and the initial vectors are the accepted ones\n"); add("| Quantity | Value |\n|---|---|")
    add(f"| a₃ (s⁻¹), A₃ (mV), J₃ | {ti['a3']:g}, {ti['A3']:g}, {ti['J3']:g} |"); add(f"| g = a₃/(A₃J₃) (s⁻¹ per mV), from the kernel constants | {st['g_per_mv']!r} |")
    add(f"| I_H,upper (s⁻¹), `{ti['reference']['keys']['I_H_upper_per_s']}` of the pinned reference | {st['I_H_upper_per_s']!r} |"); add(f"| C_ref (s⁻¹), `{ti['reference']['keys']['C_ref_per_s']}` | {repr(st['C_ref_per_s']).replace('-', '−')} |")
    add(f"| Native tonic input of the target (s⁻¹), `{ti['reference']['keys']['p_native_per_s']}` | {st['p_native_per_s']!r} |"); add(f"| Nominal distance below the upper Hopf point (mV-equivalent) | {st['distance_mv']:g} |")
    add(f"| p_U = I_H,upper − g × {st['distance_mv']:g} mV − C_ref (s⁻¹), as the worker computes it | `{ti['p_u_repr']}` |"); add(f"| Increment Δp = p_U − native (s⁻¹) | `{ti['dp_repr']}` |")
    add(f"| Equivalent offset Δp/g (mV) | `{ti['mv_equivalent_repr']}` |"); add(f"| Native input + Δp equals p_U bitwise; (Δp/g) a₃/(A₃J₃) equals Δp bitwise | {yes(ti['native_plus_increment_is_p_u'])}; {yes(ti['increment_from_equivalent_offset_bitwise'])} |")
    add(f"| Native tonic input of the worker's setup equals the pinned reference bitwise | {yes(ti['native_input_equals_reference'])} |"); add(f"| Distance recomputed from p_U (mV) | {ti['distance_recomputed_mv']!r} |")
    add(f"| Gain stored in the pinned file (s⁻¹ per mV); its difference from g; p_U with that gain | {ti['reference']['gain_per_mv_in_file']!r}; {sci(ti['reference']['gain_difference'])}; {ti['reference']['p_u_with_the_gain_of_the_file']!r} |")
    add(f"| Pinned reference `{ti['reference']['file']}`, SHA-256 | `{ti['reference']['sha256']}` |"); add(f"| Port term a₃A₃J₃Δp against the translation term (Δp/g)a₃², relative difference | {sci(ti['port_minus_translation_rel'])} |")
    tf = C["tonic_fixed_state_witness"]
    add(f"| Port derivative of the target at a fixed state: change, expected K a₃A₃J₃Δp, relative error | {tf['port_derivative_change']:.6f}, {tf['expected']:.6f}, {sci(tf['rel_err'])} |")
    add(f"| Every other entry of the right-hand side, rates, delivered deviations, row sums | bitwise those of the production kernel: {yes(tf['every_other_entry_bitwise'] and tf['rates_bitwise'] and tf['delivered_bitwise'] and tf['row_sums_bitwise'])} |\n")
    add("| Case | IC | Arm | SHA-256 of the initial vector used | = case | = accepted native case | = vector the kernel integrated | Initial rates = archived native | Tonic input the kernel integrated | Field at start / plateau (mV) |\n|---|---:|---|---|---|---|---|---|---|---|")
    for cid, r in C["plumbing_and_initial_vectors"]["rows"].items():
        add(f"| `{cid[4:20]}…` | {r['ic']} | {r['arm']} | `{r['x0_sha'][:16]}…` | {yes(r['x0_sha'] == r['case_x0_sha'])} | {yes(r['x0_sha'] == r['native_case_x0_sha'])} | {yes(r['x0_sha'] == r['kernel_x0_sha'])} | "
            f"{yes(r['initial_rates']['equal_native_archive'])} | {r['kernel_par_target']!r} | {r['field_at_start'] + 0.0:g} / {num(r['field_at_plateau'], 'g')} |")
    cv = C["plumbing_and_initial_vectors"]["conventions"]; add("\nConventions of the start, as recorded in `checks.json`:\n"); T.extend(f"- {k.replace('_', ' ')}: {v}" for k, v in cv.items()); add("")
    # 3
    add(f"## 3. The {len(C)} in-process checks pass\n"); add("| Check | Pass |\n|---|---|"); T.extend(f"| {k.replace('_', ' ')} | {yes(v.get('pass_', v.get('pass')))} |" for k, v in C.items()); add(f"\nAll checks pass: {yes(ck['pass_all'])}.\n")
    rk = C["retention_kernel"]
    add(f"Retention kernel against the frozen kernel, as text: {vt['frozen_body_lines']} body lines in the frozen function, {vt['variant_body_lines']} in the copy; the same signature with one added argument: {yes(vt['signature_ok'])}; "
        f"the same body once the added statements are removed: {yes(vt['body_equal_without_added'])}; each added statement follows the call that fills the row sum: {yes(vt['placement_ok'])}. Added statements:\n")
    T.extend(f"- `{' '.join(a.split())}`" for a in vt["added"]); add("")
    add("| Short run (1 s, four chunks) | Steps | Every stored array, accumulator and final state bitwise, retention on against the frozen kernel | the same, frozen kernel under the wrapper | Retained post-step sum = first-stage sum of the next step, steps that differ | Last row sum × G = archived last incoming input |\n|---|---:|---|---|---:|---|")
    for k, r in rk["runs"].items():
        add(f"| {k.replace('_', ' ')} | {r['steps']} | {yes(r['retention_on']['pass'])} | {yes(r['wrapper_with_frozen_kernel']['pass'])} | {r['post_step_differs_from_next_stage1']} | {yes(r['last_row_sum_is_c_last'])} |")
    add("\n| First step, explicit RK4 through the frozen stage function | Five retained values bitwise | Rates of all parcels after the step bitwise |\n|---|---|---|")
    T.extend(f"| {k.replace('_', ' ')} | {yes(r['bitwise'])} | {yes(r['state_after_step_bitwise'])} |" for k, r in C["stage_oracle_first_step"]["rows"].items())
    o = list(next(iter(C["self_replay_identity"]["rows"].values()))["relative_change_detected"]); oh = " / ".join("one unit in the last place" if k == "one_ulp" else sci(float(k)) for k in o); r0 = next(iter(C["self_replay_identity"]["rows"].values()))
    add(f"\n| Self-replay of the target ({r0['chunks']} chunks) | Steps | Rate at every step | Filtered rate and incoming input at stored samples | State and filter states at chunk ends | Network final state unchanged by retention | Relative change of one stage input detected: {oh} | of the tonic input |\n|---|---:|---|---|---|---|---|---|")
    for k, r in C["self_replay_identity"]["rows"].items():
        b = r["bitwise"]; d = r["relative_change_detected"]
        add(f"| {k.replace('_', ' ')} | {r['steps']} | {yes(b['raw'])} | {yes(b['r'] and b['c'])} | {yes(b['x_end'] and b['fst_end'] and b['fc_end'])} | {yes(b['network_final'])} | {' / '.join(yes(d[x]['stage_input']) for x in o)} | {' / '.join(yes(d[x]['tonic_input']) for x in o)} |")
    # 4
    cj = C["conjugacy_witness"]; tol = cj["tolerances"]; add("\n## 4. The conjugacy witness holds at the offset of U, and each arm equals U through the shadow interval\n")
    add(f"| Tonic form at the state translated by {cj['mv_equivalent']:.3f} mV against the field form at that offset | Measured | Declared tolerance |\n|---|---|---|")
    add(f"| Right-hand side, largest absolute difference; scale; relative | {sci(cj['rhs_max_abs'])}; {cj['rhs_scale']:.1f}; {sci(cj['rhs_max_rel'])} | relative below {sci(tol['rhs_rel'])} |")
    add(f"| Rates and delivered deviations at the fixed state, largest difference (s⁻¹) | {sci(cj['rate_max_abs'])}, {sci(cj['delivered_max_abs'])} | rates below {sci(tol['rate_abs'])} |")
    add(f"| After a {cj['trajectory_s']:g}-s plateau trajectory: state (translation removed), largest absolute difference; scale | {sci(cj['state_max_abs'])}; {cj['state_scale']:.1f} | below {sci(tol['state_abs'])} |")
    add(f"| Rates of all parcels over the trajectory; target rate; filtered incoming input | {sci(cj['rate_trajectory_max_abs'])}; {sci(cj['target_rate_trajectory_max_abs'])}; {sci(cj['filtered_incoming_max_abs'])} | rates below {sci(tol['rate_trajectory_abs'])} |")
    add(f"| The same trajectory from the untranslated state (the form of the production start), largest rate difference (s⁻¹) | {cj['untranslated_start_rate_max_abs']:.3f} | above {sci(tol['untranslated_min'])} |\n")
    add("| IC | Arm | Arm against U over the first second: every stored array, accumulator and final state | Across the end of the shadow interval: bitwise before it | differs after it, first differing step | State chain equal, links | Chain differs for the native input |\n|---:|---|---|---|---|---|---|")
    for ic in ICS:
        for arm, r in C["paired_shadow_identity"][ic].items():
            if isinstance(r, dict):
                add(f"| {ic} | {arm} | {yes(all(r['first_second'].values()))} | {yes(r['before_onset_bitwise'])} | {yes(r['differs_after_onset'])}, step {r['first_differing_step_after_shadow_end']} | {yes(r['chain_equal'])}, {r['chain_links']} | {yes(r['chain_differs_for_native_input'])} |")
    ir = C["independent_reference"]; sg = C["segmentation_mid_ramp"]
    add(f"\nKaiti's dense reference with the tonic vector ({len(ir['rows'])} rows: two matrices, three onset weights, U and both arms): largest relative difference of the right-hand side {sci(ir['max_rhs_rel'])}; "
        f"with the increment passed as her additive input term {sci(max(r['rhs_rel_increment_as_additive_input'] for r in ir['rows']))}. Segmentation across the ramp midpoint, one 1-s run against two 0.5-s segments, every array bitwise: "
        f"{', '.join(LAB[k] + ' ' + yes(v['pass']) for k, v in sg.items() if isinstance(v, dict))}.\n")
    # 5
    sp = C["spectral_tone_and_leakage"]; sig = sp["signal"]; lk = sp["slow_leakage"]; dm = sp["upper_carrier_demodulation"]; tie = sp["tie_to_production_demodulation"]; ab = sp["archived_band_powers"]
    add("## 5. The spectral functions pass the tone, leakage and tie checks\n")
    add(f"Synthetic signal of {sig['seconds']:g} s at the {1e3 * sig['seconds'] / sp['samples']:g}-ms step: mean {sig['mean']:g}, lines of amplitude {sig['amp_lower']:g} at {sig['f_lower_hz']:g} Hz and {sig['amp_upper']:g} at {sig['f_upper_hz']:g} Hz, and a slow component "
        f"{sig['slow_factor']:g} times the larger line at {sig['slow_hz']:g} Hz. Welch densities with {sp['nperseg']}-sample Hann segments ({sp['bin_hz']:g}-Hz bins), {sp['stored_bins']} stored bins from {sp['stored_hz'][0]:g} to {sp['stored_hz'][1]:g} Hz.\n")
    add(f"| Line | True frequency (Hz) | Estimated (Hz) | Error (bins) | Limit (bins) | True power A²/2 | Power within ±{HW:g} Hz | Relative error | Limit | Prominence | Prominence of a white-noise row |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, r in sp["lines"].items():
        add(f"| {k} | {r['f_true_hz']:g} | {r['f_hz']:.4f} | {r['f_error_bins']:.3f} | {sig['f_tol_bins']:g} | {r['power_true']:.4f} | {r['line_power']:.6f} | {sci(r['power_rel_error'])} | {sci(sig['power_rtol'])} | {sci(r['prominence'])} | {r['prominence_of_white_noise']:.2f} |")
    add(f"\nSlow component alone (power {lk['slow_power']:g}): power left in the stored band over the smallest line power {sci(lk['stored_band_over_smallest_line'])} (limit {sci(lk['limit'])}); largest power in one ±{HW:g}-Hz window over the smallest "
        f"line power {sci(lk['largest_line_window_over_smallest_line'])}, at {lk['largest_density_hz']:g} Hz. White-noise row: mean stored density over the expected level {sp['white_noise']['mean_density_over_expected']:.4f} "
        f"({sp['white_noise']['segments']} segments; inside the limit of the check: {yes(sp['white_noise']['ok'])}).\n")
    add("| Archived band (Hz) | Band power of the tone row from these densities | from the archived form (`r1_q2natc.beat_spectra`, shorter segments) | Relative difference | the same for the white-noise row |\n|---|---:|---:|---:|---:|")
    T.extend(f"| {k} | {sci(v['tones_power'])} | {sci(v['tones_power_archived_form'])} | {sci(v['tones_rel_difference'])} | {sci(v['white_noise_rel_difference'])} |" for k, v in ab.items() if isinstance(v, dict))
    add("\nThe lowest of these bands holds only leakage in the tone row, which the two segment lengths weight differently; it does not enter the check.\n")
    add("| Upper-carrier demodulation of the synthetic signal | Value | Limit |\n|---|---|---|")
    add(f"| Frequency of the upper tone, with and without the slow component (Hz) | {dm['f_upper_hz']:.6f}, {dm['f_upper_without_slow_hz']:.6f} | within {sci(sig['demod_f_tol_hz'])} Hz of {sig['f_upper_hz']:g} |")
    add(f"| Envelope mean of the upper tone; its coefficient of variation; phase slips | {dm['envelope_upper']:.9f}; {sci(dm['envelope_cv'])}; {dm['slips']} | within {sci(sig['demod_amp_rtol'])} of {sig['amp_upper']:g} |")
    add(f"| Frequency and envelope of the lower tone from the same function at {F0:g} Hz | {dm['f_lower_hz']:.6f} Hz; {dm['envelope_lower']:.9f} | within {sci(sig['demod_f_tol_hz'])} Hz and {sci(sig['demod_amp_rtol'])} |")
    add(f"| Incoming stand-in (half amplitude, delayed by seven steps): envelope; locking; lag (rad), expected | {dm['incoming_envelope']:.9f}; {dm['locking_plv']:.9f}; {dm['locking_lag_rad']:.6f}, {dm['locking_lag_expected_rad']:.6f} | inside the limits of the check: {yes(dm['ok'])} |")
    add(f"| Slow component alone, largest envelope; change of the envelope by the slow component | {sci(dm['slow_only_envelope_max'])}; {sci(dm['slow_changes_envelope_by'])} | below {sci(sig['leak_max'])} of the smallest amplitude |")
    add(f"| Production FIR pair: passband error; stopband | {sci(dm['fir']['pass_err_max'])}; {dm['fir']['stop_db']:.1f} dB beyond ±{dm['fir']['stop_hz']:g} Hz | |\n")
    add(f"Tie of `demod_rows` at {F0:g} Hz to `r1_q2natc.demod_stream` on the same synthetic readers: demodulates of the rate, of the incoming input, centre times and record means bitwise for all rows: {yes(all(tie['all_rows'].values()))}; "
        f"for the row subset {tie['row_subset']['rows']}: {yes(all(v for k, v in tie['row_subset'].items() if k != 'rows'))}. A failed tie is refused before any file is written: `{sp['failed_tie_refused'][:118]}…`.\n")
    zc = sp["zero_and_unavailable_carriers"]; zs = zc["statistics_of_a_zero_demodulate"]; zu = zc["statistics_of_a_demodulate_whose_increment_underflows"]; zl = zc["line_of_a_zero_density"]; na = lambda v: "unavailable" if v[0] is None else repr(v[0])
    add("| Zero and unavailable carriers in the worker's functions | Value |\n|---|---|")
    add(f"| Tie deviation of two identically zero demodulates; of two that differ slightly | {zc['tie_of_identical_zero_demodulates']!r}; {sci(zc['tie_of_demodulates_that_differ'])} |")
    add(f"| Zero demodulate: frequency; low-amplitude fraction; reliable; envelope mean; coefficient of variation; locking | {na(zs['rate_f_hz'])}; {na(zs['rate_low_fraction'])}; {yes(zs['rate_reliable'][0])}; {na(zs['envelope_mean'])}; {na(zs['envelope_cv'])}; {na(zs['locking_plv'])} |")
    add(f"| Demodulate whose summed increment underflows: frequency; low-amplitude fraction; reliable | {na(zu['rate_f_hz'])}; {na(zu['rate_low_fraction'])}; {yes(zu['rate_reliable'][0])} |")
    add(f"| Zero density: line power; band power; prominence; largest bin at the band edge | {na(zl['line_power'])}; {na(zl['band_power'])}; {na(zl['prominence'])}; {yes(zl['at_band_edge'][0])} |\n")
    # 6
    cs = C["cases"]; add("## 6. The cases differ from the accepted case in the declared keys only\n"); add("| Case | IC | Arm | Offset (mV) | Keys that differ from the accepted +1.00 mV case of 3b3cfe4 | Beyond the declared keys | Differs from its native beyond the variation keys |\n|---|---:|---|---:|---|---|---|")
    for cid, (ic, arm, u) in zip(cs["ids"], cs["order"]):
        add(f"| `{cid}` | {ic} | {arm} | {u:+.2f} | {', '.join('`' + k + '`' for k in cs['differences_vs_accepted_pol100'][cid])} | {len(cs['beyond_declared'][cid])} | {len(cs['problems_vs_native'][cid])} |")
    add(f"\nIds used elsewhere under `notes/` or the scratch root: {len(cs['unused_elsewhere'])}. Arm cases in this file: {cs['arm_cases']}. Phases and arms: {', '.join(k + ' ' + '/'.join(v) for k, v in cs['phase_arms'].items())}; phases that retain stage inputs: "
        f"{', '.join(cs['retain_stage'])}; onset: {cs['onset_schedule']}.\n")
    # 7
    add(f"## 7. The {len(rows)} fixture runs end as designed\n"); add(f"`fixture.json` passes: {yes(fx['pass_all'])}. Schedule: shadow to {fx['schedule']['shadow_end']:g} s, ramp to {fx['schedule']['ramp_end']:g} s, {fx['schedule']['t_total']:g} s in all.\n")
    add("| Record | IC | Command | Folder | Status | Wall (s) | Coordinator peak RSS (GB) | Acceptance |\n|---|---:|---|---|---|---:|---:|---|")
    kind = lambda r: ("untreated native" if not r["tonic_declared"] else {"native": "U", "neg100": "U−1", "pos100": "U+1"}[r["arm"]])
    T.extend(f"| {kind(r)} | {r['ic']} | `{r['cmd']}` | `{r['dir']}` | {r.get('status')} | {(r.get('wall_s') or 0):.1f} | {r['rss_monitor_max_gb']:.2f} | {'passed' if r['acceptance']['ok'] else 'refused'} ({r['acceptance']['by'].split(' ')[0]}) |" for r in rows)
    add("\n| Phase | Jobs | Workers | Largest concurrency | Combined peak RSS (GB) | Lowest memory level | Stopped |\n|---|---:|---:|---:|---:|---:|---|")
    T.extend(f"| {p['phase']} | {len(p['jobs'])} | {p['workers']} | {p['max_concurrent']} | {p['sum_rss_peak_gb']:.1f} | {p['memory_level_min']:.0f} | {'no' if p['stop'] is None else 'yes'} |" for p in fx["phases"])
    add("\n| IC | State | Archived arrays | Equal to the replay through the plain worker | Differ | Only in one | Export and spectral file bound to the archive | Wall with adapters / plain (s) | Carrier phase with adapters / plain (s) | Worker peak RSS with adapters / plain (GB) |\n|---:|---|---:|---:|---:|---:|---|---|---|---|")
    for ic in ICS:
        for lab in STATES:
            w = W[ic][lab]; a = w["adapters_on_off"]; c = w["cost"]
            add(f"| {ic} | {LAB[lab]} | {a['arrays']} | {a['same']} | {len(a['differ'])} | {len(a['only_production']) + len(a['only_tdcs'])} | {yes(w['export']['bound_archive'] and w['spectra']['bound_archive'])} | {c['wall_s']['with_adapters']:.1f} / {c['wall_s']['plain']:.1f} | "
                f"{c['timings_s']['with_adapters']['carrier']:.1f} / {c['timings_s']['plain']['carrier']:.1f} | {c['worker_peak_rss_gb']['with_adapters']:.2f} / {c['worker_peak_rss_gb']['plain']:.2f} |")
    add(f"\n| IC | State | Spectral file (bytes) | Segments per window | Welch pass (s) | Demodulation pass (s) | Written and checked (s) | Tie at {F0:g} Hz: rate, input, times, means bitwise | largest relative difference | Summary reproduced at acceptance |\n|---:|---|---:|---|---:|---:|---:|---|---|---|")
    acc = {r["id"]: r["acceptance"]["ok"] for r in rows if r["cmd"] == "record_fixture" and r["dir"] == "."}
    for ic in ICS:
        for lab in STATES:
            s = W[ic][lab]["spectra"]; c = W[ic][lab]["cost"]["spectra"]; t = s["tie"]
            add(f"| {ic} | {LAB[lab]} | {s['bytes']} | {' / '.join(str(x) for x in s['checks']['segments'])} | {c['psd_s']:.2f} | {c['demod_s']:.2f} | {c['write_s'] + c['check_s']:.2f} | {yes(t['a_bitwise'] and t['c_bitwise'] and t['t_bitwise'] and t['means_bitwise'])} | "
                f"{sci(max(t['a_max_rel'], t['c_max_rel']))} | {yes(acc[W[ic][lab]['id']])} |")
    add("\n| IC | Stage file (bytes) | Steps | Chunks | Written (s) | Checked with replay (s) | Held in memory during the run (bytes) | Extrapolated to 3000 s (bytes) | Self-replay bitwise: rate, filtered rate, filtered input, chunk-end state, filter states | Final state and initial rate equal the archive | Window rate statistics bitwise | Mean delivered input, largest relative deviation |\n|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|")
    for ic in ICS:
        s = W[ic]["U"]["stage_inputs"]; k = s["checks"]; b = k["replay_bitwise"]
        add(f"| {ic} | {s['bytes']} | {k['steps']} | {k['chunks']} | {s['cost']['write_s']:.3f} | {s['cost']['check_s']:.2f} | {s['cost']['capture_bytes']} | {s['extrapolated_bytes_3000_s']:.0f} | {yes(all(b[x] for x in ('raw', 'r', 'c', 'x_end', 'fst_end', 'fc_end')))} | "
            f"{yes(all(k['archive_bitwise'].values()))} | {yes(all(k['rate_window_bitwise']))} | {sci(k['delivered_mean_max_rel_dev'])} |")
    add("\n| IC | Tonic input, native (s⁻¹) | Increment (s⁻¹) | Tonic input the kernel integrated: U, U−1, U+1 | Arm | Shadow chain equal to that of U, links | Archived onset diagnostics bitwise through the shadow interval, segments | Records differ after it |\n|---:|---|---|---|---|---|---|---|")
    for ic in ICS:
        t = W[ic]["tonic_input"]
        for lab in STATES[1:]:
            p = W[ic]["paired_shadow_identity"][lab]; a = p["archives"]
            add(f"| {ic} | {t['target_native']!r} | {t['dp_per_s']!r} | {', '.join(repr(t['kernel'][x]) for x in STATES)} | {LAB[lab]} | {yes(p['chain_equal'])}, {p['links']} | "
                f"{yes(all(a[x] for x in ('onset_t', 'onset_rate_mean', 'onset_env_mean', 'onset_neg', 'onset_stage_neg')))}, {a['segments']} | {yes(a['differs_after_onset'])} |")
    fo = fx["forced_stage_failure"]
    add(f"\nForced stage-input failure (one retained stage input of the IC-{fo['id'].split('_ic')[1].split('_')[0]} baseline altered): status `{fo['status']}`; scratch kept: {yes(bool(fo['scratch_kept_on_disk']))}; archive kept: {yes(fo['archive_kept'])}; "
        f"retention log written: {yes(fo['retention_file'])}; stage file written: {yes(fo['stage_file_written'])}; rejected file kept: {yes(fo['rejected_file_kept'])}; export and spectral file already written: "
        f"{yes(fo['export_written_before_the_stage_check'] and fo['spectra_written_before_the_stage_check'])}; runner row `{fo['runner_row']}`; physical gate alone on that archive: "
        f"{'passes' if fo['physical_gate_alone'] == [] else fo['physical_gate_alone']}; witness passes: {yes(fo['pass_'])}. Error: `{str(fo['error'])[:260]}`.\n")
    # 8
    add("## 8. The fixture records give the regime of the target, its spectra and its settling\n")
    add(f"Each entry is window 1 / window 2 of the {fsch['t_total']:g}-s fixture record, one column per record; nothing is averaged over the two initial conditions. U is compared with the untreated native of the same worker, each arm with U. "
        f"The fixture windows begin {fwn[0][0] - fsch['ramp_end']:g} s after the ramp ends and {fwn[0][0]:g} s after the start of U, against {wn[0][0] - on['ramp_end']:g} s and {wn[0][0]:g} s in production. The spectral rows are those of the report's independent admission of the saved records. The "
        "statistics of the rate phase are unavailable where its rule does not hold; the statistics of the input phase and the locking are unassessed where the rule of the input phase, or either rule, does not hold. A line of the target at "
        "the frequency of an incoming line may be forced; agreement of frequencies does not establish forcing, and it does not establish autonomy. The locking value does not establish forcing.\n")
    rr = rw["tonic_state"]["spectral_rules"]; cv_ = range(next(iter(C["plumbing_and_initial_vectors"]["rows"].values()))["x0_shape"][0]); cols = [(ic, lab) for ic in ICS for lab in STATES]; head = "| Quantity of the target | " + " | ".join(f"IC {ic}, {LAB[lab]}" for ic, lab in cols) + " |\n|---|" + "---|" * len(cols); add(head)
    G = lambda f: " | ".join(f(W[ic][lab]["regime"]) for ic, lab in cols); X = lambda f: " | ".join(f(RX[(ic, lab)]) for ic, lab in cols); Wf = lambda f: " | ".join(f(W[ic][lab]) for ic, lab in cols)
    uc = lambda k, fmt: X(lambda t: " / ".join(("unavailable" if (r["upper_carrier"] is None or r["upper_carrier"][k] is None) else num(r["upper_carrier"][k], fmt)) for r in t))
    inp = lambda f: X(lambda t: " / ".join(f(r["input"]) if r["input"]["applicable"] else "unassessed" for r in t))
    add(f"| Mean rate (s⁻¹) | {G(lambda r: P2(r['target_mean_rate']))} |"); add(f"| Mean rate of the reference (s⁻¹) | {G(lambda r: P2(r['reference_mean_rate']))} |"); add(f"| Rate RMS (s⁻¹) | {G(lambda r: P2(r['target_rate_rms']))} |")
    add(f"| Rate RMS of the reference (s⁻¹) | {G(lambda r: P2(r['reference_rate_rms']))} |"); add(f"| Rate range (s⁻¹) | {G(lambda r: ' / '.join(f'{a:.3f}–{b:.3f}' for a, b in r['target_rate_min_max']))} |")
    add(f"| Largest rate of the target over the sigmoid range {SR[0]:g}–{SR[1]:g} s⁻¹ | {Wf(lambda w: num(w['physical']['target_rate_max_over_sigmoid_range'], '.3f'))} |")
    add(f"| All parcels inside the sigmoid range; largest rate (s⁻¹) | {G(lambda r: yes(r['rates_all_nodes']['inside_sigmoid_range']) + '; ' + format(r['rates_all_nodes']['pyramidal_max'], '.3f'))} |")
    add(f"| Physical parcels; negative delivered-rate samples; frozen gate | {Wf(lambda w: str(w['physical_ok_nodes']) + ' of 82; ' + str(w['negative_delivered_rate_samples']['total']) + '; ' + ('passes' if w['physical']['gate'] == [] else 'REFUSES'))} |")
    add(f"| Parcels with an unassessed BOLD normalization | {Wf(lambda w: str(w['physical']['bold_status_nonzero_nodes']))} |")
    add(f"| Rate spectrum, upper band {UB}: largest line (Hz) | {X(lambda t: P2([r['rate_upper']['f_hz'] for r in t]))} |"); add(f"| its prominence | {X(lambda t: P2([r['rate_upper']['prominence'] for r in t], '.3g'))} |")
    add(f"| its power within ±{HW:g} Hz (s⁻²) | {X(lambda t: P2([r['rate_upper']['line_power'] for r in t], '.4g'))} |"); add(f"| Rate spectrum, lower band {LBD}: largest line (Hz) | {X(lambda t: P2([r['rate_lower']['f_hz'] for r in t]))} |")
    add(f"| its prominence | {X(lambda t: P2([r['rate_lower']['prominence'] for r in t], '.3g'))} |"); add(f"| its power within ±{HW:g} Hz (s⁻²) | {X(lambda t: P2([r['rate_lower']['line_power'] for r in t], '.4g'))} |")
    add(f"| Incoming-input spectrum, upper band: largest line (Hz) | {X(lambda t: P2([r['incoming_upper']['f_hz'] for r in t]))} |"); add(f"| its power within ±{HW:g} Hz (s⁻²) | {X(lambda t: P2([r['incoming_upper']['line_power'] for r in t], '.4g'))} |")
    add(f"| Incoming-input spectrum, lower band: largest line (Hz) | {X(lambda t: P2([r['incoming_lower']['f_hz'] for r in t]))} |"); add(f"| its power within ±{HW:g} Hz (s⁻²) | {X(lambda t: P2([r['incoming_lower']['line_power'] for r in t], '.4g'))} |")
    add(f"| Incoming-input spectrum, upper band: prominence of that line | {X(lambda t: P2([r['incoming_upper']['prominence'] for r in t], '.3g'))} |")
    add(f"| Rule of the rate phase holds (line inside {rr['passband_hz'][0]:g}–{rr['passband_hz'][1]:g} Hz, prominence at least {rr['prominence_min']:g}) | {X(lambda t: ' / '.join(yes(r['applicable']) for r in t))} |")
    add(f"| Upper carrier of the rate, {rr['f_upper_hz']:g}-Hz demodulation (Hz) | {uc('f_hz', '.3f')} |"); add(f"| Upper-carrier envelope mean (s⁻¹) | {uc('envelope_mean', '.4f')} |")
    add(f"| Modulation depth of the upper envelope (%) | {X(lambda t: ' / '.join(('unavailable' if (r['upper_carrier'] is None or r['upper_carrier']['envelope_cv'] is None) else num(100 * r['upper_carrier']['envelope_cv'], '.2f')) for r in t))} |")
    add(f"| Upper-carrier phase slips; reliable by the production carrier rule | {X(lambda t: ' / '.join('unavailable' if r['upper_carrier'] is None else (str(r['upper_carrier']['slips']) + '; ' + yes(r['upper_carrier']['reliable'])) for r in t))} |")
    add(f"| Rule of the input phase holds (its own line inside {rr['input_passband_hz'][0]:g}–{rr['input_passband_hz'][1]:g} Hz, prominence at least {rr['input_prominence_min']:g}, demodulate reliable) | {X(lambda t: ' / '.join(yes(r['input']['applicable']) for r in t))} |")
    add(f"| Demodulate of the incoming input reliable by the production carrier rule; its low-amplitude fraction | {X(lambda t: ' / '.join(yes(r['input']['reliable']) + '; ' + num(r['input']['low_fraction'], '.3f') for r in t))} |")
    add(f"| Upper carrier of the incoming input (Hz); its envelope mean (s⁻¹) | {inp(lambda i: num(i['f_hz'], '.3f') + '; ' + num(i['envelope_mean'], '.4g'))} |")
    add(f"| Locking of rate to incoming input, where both rules hold: magnitude; lag (rad) | {X(lambda t: ' / '.join((num(r['locking']['plv'], '.3f') + '; ' + num(r['locking']['lag_rad'], '.2f')) if r['locking']['assessed'] else 'unassessed' for r in t))} |")
    add(f"| Other parcels with an upper line in the passband, of {len(cv_) - 1} | {X(lambda t: P2([r['other_parcels']['with_an_upper_line_in_the_passband'] for r in t], 'd'))} |")
    add(f"| Legacy: {F0:g}-Hz demodulated carrier (Hz) | {G(lambda r: P2(r['car_f']))} |"); add(f"| Legacy: carrier assessed (status 0) / flagged reliable | {G(lambda r: ' / '.join(yes(s == 0 and bool(q)) for s, q in zip(r['car_f_status'], r['car_rel'])))} |")
    add(f"| Legacy: mean {F0:g}-Hz envelope (s⁻¹) | {G(lambda r: P2(r['car_amp']))} |"); add(f"| Legacy: modulation depth of that envelope (%) | {G(lambda r: P2([100 * x for x in r['car_amp_cv']], '.1f'))} |"); add(f"| Legacy: phase slips | {G(lambda r: P2(r['car_slips'], '.0f'))} |")
    add(f"| Legacy: 25–60 Hz rate power over the reference, statistic of the frozen screen (`fast_bandpow`) | {G(lambda r: P2(r['screen_ratio_25_60'], '.3g'))} |"); add(f"| Legacy: that statistic inside the frozen bounds [0.1, 10] | {G(lambda r: ' / '.join(yes(x) for x in r['screen_ratio_inside_frozen_bounds']))} |")
    add(f"| Legacy: Welch ridge of the raw rate, 30–50 Hz search band (Hz) | {G(lambda r: P2(r['ridge_f']))} |"); add(f"| Legacy: crossing estimator assessed (status 0) | {G(lambda r: ' / '.join(yes(s == 0) for s in r['crossing_carrier_status']))} |")
    add(f"| Mean drive X̄, windows and normalization interval (s⁻¹) | {G(lambda r: P2(r['mean_drive'], '.1f'))} |"); add(f"| Mean drive of the reference (s⁻¹) | {G(lambda r: P2(r['reference_mean_drive'], '.1f'))} |")
    add(f"| Mean delivered input p + C̄ (s⁻¹) | {G(lambda r: P2(r['delivered_mean'], '.2f'))} |"); add(f"| Mean delivered input of the reference (s⁻¹) | {G(lambda r: P2(r['reference_delivered_mean'], '.2f'))} |")
    add(f"| Own mean-drive normalization; fixed normalization of the archive (s⁻¹) | {G(lambda r: format(r['bold_mu_target'], '.2f') + '; ' + format(r['cn_mu_target'], '.2f'))} |")
    add("\nBand powers of the stored densities beside the archived Welch band powers of the same record, which use shorter segments: relative difference at the target, window 1 / window 2. A consistency check of the density scale; it carries no threshold.\n")
    bk = list(W[ICS[0]]["U"]["spectra"]["checks"]["archived_band_power_relative_difference"]); bl = lambda k: ("Rate" if k.startswith("rate") else "Input") + " {}–{} Hz".format(*k.split("_")[1:])
    add("| IC | State | " + " | ".join(bl(k) for k in bk) + " | Largest over all parcels, in the same order |\n|---:|---|" + "---|" * (len(bk) + 1))
    for ic, lab in cols:
        a = W[ic][lab]["spectra"]["checks"]["archived_band_power_relative_difference"]
        add(f"| {ic} | {LAB[lab]} | " + " | ".join(" / ".join(sci(x) for x in a[k]["target"]) for k in bk) + " | " + " / ".join(sci(a[k]["max"]) for k in bk) + " |")
    add("\nSettling of the fixture baselines: block means of the target's raw rate and incoming input from the retained stage inputs, over the whole record.\n")
    for ic in ICS:
        s = W[ic]["U"]["stage_inputs"]["settling"]; add(f"IC {ic}, {s['block_s']:g}-s blocks ending at the listed times:\n"); add("| Block end (s) | " + " | ".join(f"{x:g}" for x in s["t_end"]) + " |\n|---|" + "---:|" * len(s["t_end"]))
        add("| Target rate, mean (s⁻¹) | " + " | ".join(f"{x:.3f}" for x in s["rate_mean"]) + " |"); add("| Target rate, SD (s⁻¹) | " + " | ".join(f"{x:.3f}" for x in s["rate_sd"]) + " |")
        add("| Incoming input, mean (s⁻¹) | " + " | ".join(num(x, ".2f") for x in s["incoming_mean"]) + " |"); add("| Incoming input, SD (s⁻¹) | " + " | ".join(f"{x:.2f}" for x in s["incoming_sd"]) + " |\n")
    add("All-parcel mean filtered rate per 10-s segment (archived onset diagnostics), first and last six segments:\n"); add("| IC | State | First six segments (s⁻¹) | Last six segments (s⁻¹) |\n|---:|---|---|---|")
    for ic, lab in cols:
        o = W[ic][lab]["regime"]["onset"]["all_parcel_rate_mean"]; add(f"| {ic} | {LAB[lab]} | {', '.join(f'{x:.4f}' for x in o[:6])} | {', '.join(f'{x:.4f}' for x in o[-6:])} |")
    add("")
    # 9
    add("## 9. The report witnesses pass\n"); ma = rw["manifest_admission"]
    add(f"`report_witness.json`: status `{rw['status']}`, phase `{rw['phase']}`, script `{rw['script_sha256']}`. Frozen admission rules under this script's assignments: {len(rw['frozen_admission_rules']['refusal_witnesses'])} refusals. "
        + " ".join(f"Functions kept from `{os.path.basename(k['source'])}`, textually equal to that source: {', '.join('`' + f + '` ' + yes(v) for f, v in k['textually_equal'].items())}." for k in rw["kept_functions"]) + "\n")
    cr = rw["carrier_rule"]; fe = cr["frozen_estimator"]; na2 = lambda v, fmt=".6g": "unavailable" if v is None else num(v, fmt)
    add(f"Carrier rule of the report against the frozen estimator `r1_slcal.carrier_stats`, which is executed from its source text (`{fe['source']}`, SHA-256 `{fe['sha256'][:16]}…`) and not imported; pure functions on synthetic demodulates, each given "
        f"to the rate role and to the incoming role; no model trajectory. {sum(v['equal'] for v in cr['demodulates'].values())} of {cr['cases']} cases equal.\n")
    add("| Demodulate | Frozen estimator: frequency (Hz); low-amplitude fraction; reliable; valid | Report: frequency (Hz); low-amplitude fraction; reliable; valid | Equal, both roles |\n|---|---|---|---|")
    T.extend(f"| {k.replace('_', ' ')} | {na2(v['frozen']['f_hz'])}; {na2(v['frozen']['low_fraction'])}; {yes(v['frozen']['reliable'])}; {yes(v['frozen']['valid'])} | {na2(v['report']['rate_f_hz'])}; {na2(v['report']['low_fraction'])}; "
             f"{yes(v['report']['reliable'])}; {yes(v['report']['valid'])} | {yes(v['equal'] and v['incoming_role_equal'])} |" for k, v in cr["demodulates"].items())
    cd = cr["densities"]; cc = cr["comparisons"]
    add(f"\nLine statistics on synthetic densities: a zero density has band power {cd['zero']['band_power']!r} and line power {cd['zero']['line_power']!r}, no prominence ({yes(not cd['zero']['prominence_available'])}) and its largest bin at the band edge "
        f"({yes(cd['zero']['at_band_edge'])}); a weak flat density has prominence {cd['weak_flat']['prominence']:g}; a synthetic line in the upper band is found at {cd['line_at_74p5']['f_hz']:.3f} Hz with prominence {sci(cd['line_at_74p5']['prominence'])}. "
        f"Comparisons of a sidecar value with its recomputation: two zeros agree with deviation {cc['equal_zeros']!r} and no division; two unavailable values are not compared; refused are an availability that differs "
        f"(`{cc['sidecar_unavailable_only']}`), two values that differ and a zero against a nonzero value (`{cc['values_differ']}`).\n")
    un = fr["unavailable_carriers"]; sv = un["saved_records_with_a_window_without_an_upper_line"]
    add(f"Unavailable carriers in the admission path. The witness form of the worker's upper-carrier rows reproduces the saved sidecar of {sum(un['saved_sidecars_reproduced'].values())} of {len(un['saved_sidecars_reproduced'])} fixture records. "
        f"Saved records with a window in which the rate has no upper line in the passband: {len(sv)}, each admitted with the upper-carrier statistics of that window marked unavailable ({yes(all(v['upper_carrier_marked_unavailable'] and v['admitted'] for v in sv))}).\n")
    if sv:
        add("| Saved record | IC | Rule of the rate phase, window 1 / window 2 | Upper-carrier statistics | Locking |\n|---|---:|---|---|---|")
        T.extend(f"| {LAB[v['kind']]} | {v['ic']} | {' / '.join(yes(x) for x in v['applicability'])} | {' / '.join(v['upper_carrier_status'])} | {' / '.join(v['locking_status'])} |" for v in sv)
        add("")
    add("Altered copies that must be admitted (sidecar rows as the worker's rule gives them for the altered arrays, every hash consistent):\n")
    add("| Copy | State | Admitted | Rule of the rate phase | Upper-carrier statistics | Rule of the input phase | Locking assessed | Largest deviation of the compared statistics |\n|---|---|---|---|---|---|---|---|")
    T.extend(f"| {k.replace('_', ' ')} | {LAB[v['state']]} | {yes(v['admitted'])} | {' / '.join(yes(x) for x in v['applicability'])} | {' / '.join(v['upper_carrier_status'])} | {' / '.join(yes(x) for x in v['input_applicability'])} | "
             f"{' / '.join(yes(x) for x in v['locking_assessed'])} | {sci(max(v['summary_max_rel_dev'].values()))} |" for k, v in un["admitted_copies"].items())
    add("")
    add("| Fixture record | IC | Frozen record admission and physical check | Tonic admission | Export admitted, largest relative deviation of the all-parcel statistics | Spectral file admitted: largest relative deviation of the recomputed line and carrier statistics | Rule of the rate phase / of the input phase | "
        "Stage file admitted: chunks replayed in plain Python, all bitwise | Mean delivered input / exported mean incoming, relative deviations | Shadow admission |\n|---|---:|---|---|---|---|---|---|---|---|")
    for r in fr["records"]:
        st_ = r.get("stage_admission"); ex_ = max((v for k, v in (r.get("export_max_dev") or {}).items() if k != "car_slips"), default=None); sa = r.get("spectra_admission")
        add(f"| {LAB[r['kind']]} | {r['ic']} | {yes(r['frozen_record_admission'] and r['frozen_physical_check'])} | {'yes' if r.get('tonic_admission') else '—'} | {sci(ex_) if ex_ is not None else '—'} | "
            f"{sci(max(sa['summary_max_rel_dev'].values())) if sa else '—'} | {(' / '.join(yes(x) for x in sa['applicability']) + '; ' + ' / '.join(yes(x) for x in sa['input_applicability'])) if sa else '—'} | "
            f"{(str(st_['independent_chunk_replay']['chunks']) + ' (' + str(st_['independent_chunk_replay']['steps']) + ' steps), ' + yes(st_['independent_chunk_replay']['all_bitwise'])) if st_ else '—'} | "
            f"{(sci(st_['delivered_mean_max_rel_dev']) + ' / ' + sci(st_['exported_mean_incoming_rel_dev'])) if st_ else '—'} | {'yes' if r.get('shadow_admission') else '—'} |")
    fint = {str(r["ic"]): r["timings_s"]["integration"] for r in rows if r["cmd"] == "record_fixture" and r["arm"] == "native" and r["dir"] == "."}
    add("\nWhole-record replay of the baselines in plain Python: a cost of the report, after the block, and separate from the worker's integration.\n")
    add("| IC | Chunks | Steps | All chunk-end states bitwise | Replay (s) | Extrapolated to 3000 chunks, 12,000,000 steps (s) | Worker integration of the same fixture record (s) |\n|---:|---:|---:|---|---:|---:|---:|")
    for r in fr["records"]:
        if r.get("stage_admission"):
            x = r["stage_admission"]["independent_chunk_replay"]; add(f"| {r['ic']} | {x['chunks']} | {x['steps']:,} | {yes(x['all_bitwise'] and x['whole_record'])} | {x['seconds']:.2f} | {x['seconds'] * 12_000_000 / x['steps']:.0f} | {fint[str(r['ic'])]:.1f} |")
    ss = fr["scratch_streams"]
    add(f"\nThe extrapolation is linear in the number of steps and is not a measurement. Scratch streams of the records with adapters against those of their replays through the plain worker, by the SHA-256 that each worker recorded before "
        f"retirement: {sum(v['equal_with_and_without_adapters'] for v in ss.values())} of {len(ss)} records equal, streams {', '.join('`' + x.replace('.dat', '') + '`' for x in next(iter(ss.values()))['streams'])}, "
        f"{next(iter(ss.values()))['bytes'] / 1e9:.2f} GB per record.")
    add("\nFrozen scorer on the fixture records (implementation values, window 1 / window 2, one row per record):\n")
    add("| State | IC | Reference | BOLD fluctuation power in 0.01–0.1 Hz, mean-drive normalization of the reference, log ratio | the same, own mean-drive normalization | Neural rate ISO power, log ratio | Complete-drive ISO power, log ratio | Rate RMS, log ratio | "
        "Mean rate change (%) | 25–60 Hz power ratio (legacy) | Screen | Delivered-input identity without / with the tonic term, largest absolute residual (s⁻¹) |\n|---|---:|---|---|---|---|---|---|---|---|---|---|")
    for s in fr["frozen_scorer_on_fixture"]:
        di = s["delivered_input"]
        add(f"| {LAB[s['kind']]} | {s['ic']} | {LAB[s['reference']]} | {P2(s['bold_fixed_iso_log_ratio'], '+.3f')} | {P2(s['bold_own_iso_log_ratio'], '+.3f')} | {P2(s['rate_iso_log_ratio'], '+.3f')} | {P2(s['drive_iso_log_ratio'], '+.3f')} | "
            f"{P2(s['target_rms_log_ratio'], '+.3f')} | {P2([100 * x for x in s['target_mean_rel']], '+.2f')} | {P2(s['target_gamma_ratio'], '.3g')} | {' / '.join('screened' if x else 'clear' for x in s['regime_review_screen'])} | "
            f"{' / '.join(sci(x['identity_without_tonic_term_max_abs']) for x in di)}; {' / '.join(sci(x['identity_with_tonic_term_max_abs']) for x in di)} |")
    add("\nProduction report path (`build_report`, `markdown_report`) on the admitted fixture records of each phase:\n")
    add("| Phase | Records | Entry of the frozen dose summary | Regime-review screen per IC, window 1 / window 2 | Equal-IC means formed | withheld | Covariance terms unavailable |\n|---|---:|---|---|---:|---:|---|")
    for ph, v in fr["report_path_on_fixture"].items():
        add(f"| {ph} | {len(v['records'])} | `{v['dose_entry']}` | {'; '.join('IC ' + ic + ': ' + ' / '.join('screened' if x else 'clear' for x in sc_['windows']) for ic, sc_ in v['regime_screens'].items())} | "
            f"{sum(x is not None for x in v['equal_ic_mean'].values())} | {len(v['equal_ic_mean_withheld'])} | {sum(x is not None for x in v['covariance_unavailable'])} of {len(v['covariance_unavailable'])} |")
    add("\nReport quantities of the target on the fixture records (implementation values, window 1 / window 2, one row per record):\n")
    add("| Phase | IC | Mean drive (s⁻¹) | of the reference (s⁻¹) | Direct tonic term (s⁻¹) | Difference without it (s⁻¹) | Mean incoming input (s⁻¹) | Achieved isolated-reference distance (mV) | the same less the offset (mV) | Mean-gain ratio | "
        "Mean rate change of the other 81 parcels, median (s⁻¹) | smallest to largest (s⁻¹) |\n|---|---:|---|---|---|---|---|---|---|---|---|---|")
    for ph, v in fr["report_path_on_fixture"].items():
        for r in v["records_summary"]:
            m = r["mean_drive"][:2]; d = r["reference_distance"]["rows"]; o = r["other_parcels_mean_rate_change"]
            add(f"| {ph} | {r['ic']} | {P2([x['record'] for x in m], '.1f')} | {P2([x['reference'] for x in m], '.1f')} | {P2([x['direct_tonic_term'] for x in m], '.3f')} | {P2([x['difference_without_tonic_term'] for x in m], '+.2f')} | "
                f"{P2(r['target_mean_incoming'], '+.3f')} | {P2([x['distance_mv'] for x in d], '.3f')} | {P2([x['distance_with_offset_mv'] for x in d], '.3f')} | {P2(r['mean_gain_ratios'], '.5f')} | {P2([x['median'] for x in o], '+.5f')} | "
                f"{' / '.join(num(x['min'], '+.5f') + ' to ' + num(x['max'], '+.5f') for x in o)} |")
    add(f"\nRefusals of this script's own checks on altered copies ({len(fr['refusals'])}):\n"); T.extend(f"- {k.replace('_', ' ')}: `{v}`" for k, v in fr["refusals"].items()); add("")
    add(f"Frozen admission on the real manifest and queue with a ledger of the launcher's shape: first refusals `{ma['first_refusals'][0]}`, then `{ma['first_refusals'][1]}`; manifest `{ma['manifest_sha256']}`, queue `{ma['queue_sha256']}`.\n")
    # 10
    add("## 10. The run witnesses pass\n"); gate = [k for k, v in wit.items() if isinstance(v, dict) and "pass_" in v]; aw = wit["acceptance_and_identity"]
    add(f"`run_witnesses.json`: all pass: {yes(wit['pass_all'])}; launcher `{wit['launcher_sha256']}`, coordinator `{wit['coordinator_sha256']}`.\n"); add("| Launch-gate witness | Pass |\n|---|---|"); T.extend(f"| {k.replace('_', ' ')} | {yes(wit[k]['pass_'])} |" for k in gate)
    add(f"\nCoordinator witnesses of `r1_tdcsdose`, run unchanged on the reviewed coordinator: {sum(v['pass_'] for v in wit['coordinator_17'].values())} of {len(wit['coordinator_17'])} pass; gate and failure witnesses of `r1_tdcsdose_run`: "
        f"{sum(v['pass_'] for v in wit['gate_and_failure'].values())} of {len(wit['gate_and_failure'])} pass.\n")
    add("| Fixture record | State | Saved record accepted | Altered variants refused | of which spectral | Identity and cross-check variants refused | Refused by the content rule named for it |\n|---|---|---|---:|---:|---:|---|")
    spk = lambda v: [k for k in v["refusals"] if "spectr" in k or "density" in k or "upper_demodulate" in k or "segment_count" in k or "time_vector" in k or "sidecar_failed_tie" in k or "sidecar_tie" in k or "carrier_center" in k or "prominence_rule" in k or "input_rule" in k or "applicability" in k]
    T.extend(f"| `{k[4:20]}…{k[-17:-9]}` | {LAB[v['state']]} | {yes(v['saved_accepted'])} | {sum(x['refused'] for x in v['refusals'].values())} of {len(v['refusals'])} | {sum(v['refusals'][x]['refused'] for x in spk(v))} of {len(spk(v))} | "
             f"{sum(x['refused'] for x in v['identity_refusals'].values())} of {len(v['identity_refusals'])} | {yes(all(v['refused_by_content'].values()))} |" for k, v in aw.items())
    add("")
    # 11
    add(f"## 11. The queue of the base phase holds {WORD[len(q['queue'])]} records\n"); add("| Record | IC | Arm | Offset (mV) | Reference |\n|---|---:|---|---:|---|")
    T.extend(f"| `{c['id']}` | {c['ic']} | {c['filter']['arm']} | {c['field']['u_mv']:+.2f} | `{c['native_reference']['id']}` |" for c in q["queue"])
    mc = man["measured_costs"]; sc = man.get("stage_input_cost"); xc = man.get("spectral_cost")
    add(f"\nQueue SHA-256 `{man['queue_sha256']}`; manifest SHA-256 `{sha(os.path.join(B, 'manifest.json'))}`; launcher `{man['launcher_sha256']}`; block `{man['block']}`, phase `{man['phase']}`.\n")
    iv = man["initial_vectors"]; cur = sha(os.path.join(B, iv["file"]))
    add(f"Initial vectors of the queued records: `base/{iv['file']}`, SHA-256 `{cur}` ({'equal to' if cur == iv['sha256'] else 'DIFFERS FROM'} the manifest); SHA-256 of the vectors "
        f"{', '.join(f'IC {k} `{v[:16]}…`' for k, v in iv['sha256_of_vectors'].items())}; all equal to the case hashes: {yes(iv['all_equal_case_hashes'])}.\n")
    dc = man["decisions"]; add("Decisions held as named constants of the worker driver, as the manifest records them:\n")
    T.extend(f"- {k.replace('_', ' ')}: {json.dumps(v, ensure_ascii=False)}" for k, v in dc.items() if k != "note"); add("")
    st_rec = [r for r in mc if r.get("stage_inputs_bytes")]
    add(f"Measured costs of {len(mc)} completed 3000-s records of the same worker form: wall {rng([r['wall_s'] for r in mc], '.0f')} s, coordinator peak RSS {rng([r['rss_monitor_max_gb'] for r in mc], '.1f')} GB per worker, carrier phase "
        f"{rng([r['carrier_s'] for r in mc], '.0f')} s; of these, {len(st_rec)} records of release {', '.join(sorted({r['release'] for r in st_rec}))} retained the stage inputs ({rng([r['stage_inputs_bytes'] / 1e6 for r in st_rec], '.1f')} MB, wall "
        f"{rng([r['wall_s'] for r in st_rec], '.0f')} s, peak RSS {rng([r['rss_monitor_max_gb'] for r in st_rec], '.1f')} GB). Free disk required per running record {man['disk']['free_gb_required_per_record']:.0f} GB; free at plan "
        f"{man['disk']['free_gb_at_plan']:.0f} GB. Shared deadline {man['estimate']['block_ceiling_s']:.0f} s.\n")
    add("| IC | Fixture stage file (bytes) | Written (s) | Checked (s) | Extrapolated to 3000 s: bytes | written (s) | checked (s) | held in memory (bytes) |\n|---:|---:|---:|---:|---:|---:|---:|---:|")
    T.extend(f"| {r['ic']} | {r['bytes']} | {r['write_s']:.3f} | {r['check_s']:.2f} | {r['extrapolated_3000_s']['bytes']:.0f} | {r['extrapolated_3000_s']['write_s']:.1f} | {r['extrapolated_3000_s']['check_s']:.1f} | {r['extrapolated_3000_s']['capture_bytes']:.0f} |" for r in sc["rows"])
    add(f"\n{sc['rule'].capitalize()}.\n")
    add("| IC | State | Spectral file (bytes) | Welch pass (s) | Demodulation pass (s) | Carrier phase with adapters / plain (s) | Extrapolated to a 3000-s record: Welch pass (s) | demodulation pass (s) |\n|---:|---|---:|---:|---:|---|---:|---:|")
    T.extend(f"| {r['ic']} | {LAB[r['state']]} | {r['bytes']} | {r['psd_s']:.2f} | {r['demod_s']:.2f} | {r['carrier_phase_s']:.1f} / {r['carrier_phase_plain_s']:.1f} | {r['extrapolated_3000_s']['psd_s']:.0f} | {r['extrapolated_3000_s']['demod_s']:.0f} |" for r in xc["rows"])
    add(f"\n{xc['rule'].capitalize()}.\n")
    add(f"Launch command, after Kaiti's release: `{man['launch']}`.\n")
    open(os.path.join(HERE, "prep_tables.md"), "w").write("\n".join(T) + "\n")


def readme(ck, fx, man, q, rw, wit, src, now):
    C = ck["checks"]; W = fx["witnesses"]; ICS = ("1402", "1401"); R = []; add = R.append; cols = [(ic, lab) for ic in ICS for lab in STATES]; rows = fx["rows"]; good = [r for r in rows if r["dir"] != "forced"]
    ti = C["tonic_increment"]; st = ti["state"]; tf = C["tonic_fixed_state_witness"]; cj = C["conjugacy_witness"]; tol = cj["tolerances"]; ir = C["independent_reference"]; pl = C["plumbing_and_initial_vectors"]["rows"]; vt = C["retention_kernel"]["text"]
    sp = C["spectral_tone_and_leakage"]; zc = sp["zero_and_unavailable_carriers"]; sig = sp["signal"]; lk = sp["slow_leakage"]; dm = sp["upper_carrier_demodulation"]; x0 = {str(r["ic"]): r["x0_sha"] for r in pl.values()}; S = {ic: W[ic]["U"]["stage_inputs"] for ic in ICS}
    det = [r["relative_change_detected"] for r in C["self_replay_identity"]["rows"].values()]; n_arr = sorted({W[ic][lab]["adapters_on_off"]["arrays"] for ic, lab in cols}); fr = rw["fixture_records"]; aw = wit["acceptance_and_identity"]; dc = man["decisions"]
    RX = {(str(r["ic"]), r["kind"]): r["spectra_admission"]["windows"] for r in fr["records"] if r.get("spectra_admission")}; tg = lambda ic, lab: RX[(ic, lab)]; reg = lambda ic, lab: W[ic][lab]["regime"]; rr = rw["tonic_state"]["spectral_rules"]
    wa = [W[ic][lab]["cost"]["wall_s"]["with_adapters"] for ic, lab in cols]; wp = [W[ic][lab]["cost"]["wall_s"]["plain"] for ic, lab in cols]; ra = [W[ic][lab]["cost"]["worker_peak_rss_gb"]["with_adapters"] for ic, lab in cols]
    rp = [W[ic][lab]["cost"]["worker_peak_rss_gb"]["plain"] for ic, lab in cols]; ca = [W[ic][lab]["cost"]["timings_s"]["with_adapters"]["carrier"] for ic, lab in cols]; cp = [W[ic][lab]["cost"]["timings_s"]["plain"]["carrier"] for ic, lab in cols]
    xc = man["spectral_cost"]["rows"]; mc = man["measured_costs"]; st_rec = [r for r in mc if r.get("stage_inputs_bytes")]; k10 = 12_000_000 / S["1402"]["checks"]["steps"]; ext = lambda key: [S[ic]["cost"][key] for ic in ICS]
    rsec = [r["stage_admission"]["independent_chunk_replay"]["seconds"] for r in fr["records"] if r.get("stage_admission")]; nchunk = sorted({r["stage_admission"]["independent_chunk_replay"]["chunks"] for r in fr["records"] if r.get("stage_admission")})
    links = sorted({W[ic]["paired_shadow_identity"][lab]["links"] for ic in ICS for lab in STATES[1:]}); segs = sorted({W[ic]["paired_shadow_identity"][lab]["archives"]["segments"] for ic in ICS for lab in STATES[1:]})
    path = fr["report_path_on_fixture"]; summ = {(ph, str(r["ic"])): r for ph, v in path.items() for r in v["records_summary"]}; PH = dict(U="base", U_minus1="neg", U_plus1="pos"); fo = fx["forced_stage_failure"]
    dist = lambda lab: [x["distance_mv"] for ic in ICS for x in summ[(PH[lab], ic)]["reference_distance"]["rows"]]; dwo = lambda lab: [x["distance_with_offset_mv"] for ic in ICS for x in summ[(PH[lab], ic)]["reference_distance"]["rows"]]
    cin = lambda lab: [x for ic in ICS for x in summ[(PH[lab], ic)]["target_mean_incoming"]]; app = {lab: [r["applicable"] for ic in ICS for r in tg(ic, lab)] for lab in STATES}; iapp = {lab: [r["input"]["applicable"] for ic in ICS for r in tg(ic, lab)] for lab in STATES}
    env = lambda lab: [r["upper_carrier"]["envelope_mean"] for ic in ICS for r in tg(ic, lab) if r["applicable"] and r["upper_carrier"]["envelope_mean"] is not None]; fup = lambda lab: [r["rate_upper"]["f_hz"] for ic in ICS for r in tg(ic, lab)]
    scr = [x for s_ in fr["frozen_scorer_on_fixture"] for x in s_["regime_review_screen"]]; n_ref = len(rw["frozen_admission_rules"]["refusal_witnesses"]); cons = lambda key: [x for ic, lab in cols for x in W[ic][lab]["spectra"]["checks"]["archived_band_power_relative_difference"][key]["target"]]
    assert not os.path.exists(os.path.join(B, "ledger.json")) and not any(os.path.exists(os.path.join(HERE, p_)) for p_ in ("neg", "pos")) and not os.path.exists(os.path.join(CODE, "cache_noise_ensemble", "r1_scratch", "fit_tdcsup"))
    add("# PING+ upper tonic state U at target 25: the baseline phase is prepared for release review\n")
    add(f"Klaus, {now}. Specification: Kaiti's `notes/2026-11-28_kaiti_tdcs_state/closing_regime.md` (e2e2864), which governs; `REPLAY_PROTOCOL.md` for the stage inputs; `notes/2026-11-28_kaiti_tdcsdeep_review/production_release.md` for what a "
        "release needs. The preparation brief is `PREP_BRIEF.md` in this folder.\n")
    add("Status: prepared, not released. No production record has been run; the baseline folder holds no ledger, the folders of the arm phases do not exist, and the production scratch root `r1_scratch/fit_tdcsup` does not exist. Every table of "
        "evidence is in `prep_tables.md`, which `prep_build.py` generates from the JSON files of `base/`; the section numbers below refer to it, and the numbers of this note are filled in from the same files.\n")
    add(f"{FREEZE}, at the three hashes of the table below. Checks ({ck['created'][11:19]}), fixture (the run that ended at {fx['created'][11:19]}), queue, manifest and initial vectors ({man['created'][11:19]}), the report witness after them and the run witnesses "
        f"(started {wit['created'][11:19]}) of `base/` were all produced from these three files. `prep_build.py` writes this note only if every one of them names these hashes and they name one another (the list at the head of `prep_tables.md`).\n")
    F0 = W["1402"]["U"]["spectra"]["tie"]["f0_hz"]; HW = man["decisions"]["line_half_width_hz"]; UB = "{:g}–{:g} Hz".format(*man["decisions"]["line_bands_hz"]["upper"]); LBD = "{:g}–{:g} Hz".format(*man["decisions"]["line_bands_hz"]["lower"]); SR = W["1402"]["U"]["physical"]["sigmoid_range"]
    assert [25.0, 60.0] in q["queue"][0]["fast_measurement"]["bands_hz"]              # the band of the frozen regime screen, named in the legacy rows
    c0 = q["queue"][0]; on = c0["onset"]; wn = on["windows_abs"]; fsch = fx["schedule"]; fwn = fsch["win_abs"]; cs = C["cases"]; ua = {a_: u_ for _, a_, u_ in cs["order"]}; n_rec = len(cs["ids"]); n_ph = len(cs["phase_arms"])
    add(f"## The control is {WORD[n_rec]} records in {WORD[n_ph]} phases\n")
    add(f"U is the state in which the tonic input of parcel {C['frozen_sources']['target']} (left rostral middle frontal cortex) is p_U from the first step, one value for both initial conditions. U−1 and U+1 are the same state "
        f"with an offset of {num(ua['neg100'], '.2f')} mV and of {num(ua['pos100'], '+.2f')} mV inside the target's pyramidal sigmoid, applied with the accepted onset: no field to {on['shadow_end']:g} s, cosine ramp from {on['shadow_end']:g} to "
        f"{on['ramp_end']:g} s. Each is run from the initial conditions {' and '.join(ICS)} under the protocol of the earlier blocks: α = {c0['alpha']:g}, β/β_H = {num(c0['beta_over_H'], 'g')}, G = {c0['G']:.2f}, step {c0['dt'] * 1e3:g} ms, "
        f"T = {on['t_total']:g} s, retained interval {on['t_retain0']:g}–{on['t_total']:g} s, scoring windows [{wn[0][0]:g}, {wn[0][1]:g}) s and [{wn[1][0]:g}, {wn[1][1]:g}) s, all-parcel export, every guard of the reviewed coordinator. "
        "Structural connectivity, coupling, the compensation mean and every other tonic input are unchanged; the mean output of the target is not recentered and its neighbors are not moved.\n")
    add("The baseline phase holds the two U records, each referenced to the block-N native of its initial condition. The phases `neg` and `pos` hold the two U−1 and the two U+1 records, each referenced to the accepted U baseline of its "
        "initial condition. The phases are separate blocks with separate releases because the frozen admission binds a record to its reference by hash: the archive hash of a baseline enters the case of its arm, therefore the queue hash that "
        "the release pins, and the worker pins of the arm phases. The reference of a phase is also what the frozen scorer compares with and what fixes the mean-drive normalization, so U is scored against the record without tonic state under "
        "the original native mean drive, and each arm against U under the mean drive of U. Between the baseline release and the arm releases lies the review of physical validity, settling, observation closure and spectral coverage of U.\n")
    add("This note prepares the baseline phase. The arm phases are implemented and have run on the fixture through the full worker, the acceptance and the report checks; their checks, fixture, queue, manifest and witnesses are bound to the "
        "hashes of the baselines and are produced by the commands listed below once the baseline block is accepted.\n")
    add(f"## {WORD[len(NEW)].capitalize()} new sources are derived from the deep-tonic sources; {WORD[len(C['frozen_sources']['expected'])]} files stay frozen\n")
    add("| New file | SHA-256 (frozen) | Role |\n|---|---|---|")
    for f, _, role in NEW:
        add(f"| `{f}` | `{sha(os.path.join(CODE, f))}` | {role} |")
    fs = C["frozen_sources"]
    add(f"\nThe {WORD[len(fs['expected'])]} frozen files are at their reviewed hashes (section 1): the accepted driver, the three sources of 3b3cfe4 and `r1_tdcs_report.py`, the three sources of the extension, the three of the bracket and the three of the deep "
        f"tonic state. The worker imports `r1_tdcs.py` and `r1_tdcsdose.py` and changes them only by assignment at run time. The worker pins number {len(ck['pins'])}: the {fs['pins_3b3cfe4']} of 3b3cfe4, unchanged, plus the new worker driver "
        "and the pinned isolated-parcel reference of the tonic rule. Each new source is a copy of its deep-tonic source with a declared diff, saved as a patch in this folder: "
        + "; ".join(f"`{r['patch']}` adds {r['added']} lines and removes {r['removed']}, with {len(r['same'])} functions textually equal to `{r['old']}`, {len(r['changed'])} changed and {len(r['new_functions'])} new" for r in src)
        + f". Applied to its deep-tonic source with patch(1), each patch gives the new source: {yes(all(r['reproduces'] for r in src))}. Of the functions that retain and replay the stage inputs, {', '.join('`' + k + '`' for k in STAGE_FUNCS if k in src[0]['same'])} are textually equal to the deep-tonic worker and "
        f"{', '.join('`' + k + '`' for k in STAGE_FUNCS if k in src[0]['docstring_only']) or 'none'} differ in the docstring only; the export adapter equals its source in `r1_tdcsbrk.py` as text, and the report keeps five "
        "functions of the bracket report and seven of the deep-tonic report textually, which `report_witness.json` records.\n")
    add("## The tonic input is computed from the pinned reference and the kernel constants\n")
    add(f"p_U = I_H,upper − g × {st['distance_mv']:g} mV − C_ref with g = a₃/(A₃J₃) = {st['g_per_mv']!r} s⁻¹/mV from the kernel's third synapse (`sampler_nb._a1[2]`, `_A1[2]`, `_C1[2]`), I_H,upper = {st['I_H_upper_per_s']!r} s⁻¹ and "
        f"C_ref = {repr(st['C_ref_per_s']).replace('-', '−')} s⁻¹ from `{ti['reference']['file']}` (SHA-256 `{ti['reference']['sha256'][:16]}…`, a worker pin). This gives p_U = {ti['p_u_repr']} s⁻¹, an increment Δp = {ti['dp_repr']} s⁻¹ over the native tonic input "
        f"{st['p_native_per_s']!r} s⁻¹ of the target, and an equivalent offset Δp/g = {ti['mv_equivalent_repr']} mV in the neural plateau identity. The sources contain no typed decimal for these three values; the check compares them with the "
        "three decimals quoted in the specification. This is a high-drive model operating point, not a stimulation dose and not an empirical fit. The native input of the worker's own setup equals the pinned value bitwise, and native input "
        f"plus Δp equals p_U bitwise: {yes(ti['native_input_equals_reference'] and ti['native_plus_increment_is_p_u'])}. The gain stored in the pinned file differs from g in the last place ({sci(abs(ti['reference']['gain_difference']))} s⁻¹/mV); "
        f"p_U is the same double with either: {yes(ti['reference']['p_u_with_the_gain_of_the_file'] == st['p_u_per_s'])}.\n")
    add("The case declares the state under the key `field.tonic`; the worker recomputes it and refuses a case that declares another value, a native input that differs from the pinned one, or a sum that is not p_U. The hashes of the case "
        "(`x0_sha`, `chart_sha`, `p_sha`) stay those of the accepted native case, against which the worker verifies the native input before it adds the increment. The frozen worker receives one tonic vector for the dynamics and for the "
        "observation X = 270 r_f + p + C_f, so the mean drive of the target contains the increment; the report lists that direct term apart.\n")
    add(f"At a fixed state the increment changes one entry of the right-hand side, the port derivative of the target, by K a₃A₃J₃ Δp (relative error {sci(tf['rel_err'])}); every other entry, the rates, the delivered deviations and the row sums "
        f"are bitwise those of the production kernel (section 2). Kaiti's dense reference reproduces the right-hand side with the tonic vector to {sci(ir['max_rhs_rel'])} in relative terms, also when the increment is passed as her additive "
        "input term (section 4). What the kernel integrated is recorded at the kernel boundary: at its first call the wrapper of the chunk kernel reads the target's entry of the tonic vector, the field and the SHA-256 of the full neural "
        "state; the worker does not retire scratch unless these equal the declared tonic input, the field of the case and the accepted initial vector, and the runner and the report check the same values again.\n")
    add("## Both U records start from the unchanged accepted initial vector\n")
    add(f"The initial vectors are those of `r1_stage3.initial_state` for {' and '.join(ICS)}, {' × '.join(str(x) for x in next(iter(pl.values()))['x0_shape'])}, with SHA-256 `{x0['1402'][:16]}…` and `{x0['1401'][:16]}…`. Each equals the `x0_sha` of the case and of the accepted native case and the hash of "
        "the state the kernel integrated at step 0; the initial rates of all parcels equal the archived `filter_init` of the accepted native record (section 2). The full vectors of the two queued records are written to "
        "`base/initial_vectors.json` at planning, through the frozen worker setup, and the manifest holds the hash of that file. No start is translated: the target begins at its native state and moves to the upper state under the tonic "
        "input, which the settling tables of the report follow from t = 0.\n")
    add("## The tonic and the field form agree at a translated state, at the offset of U\n")
    add(f"Translated states appear only in the conjugacy witness, which is measured at the equivalent offset of U and not at the smaller offset of the deep block. At a fixed state whose input-synapse potential of the target is raised by "
        f"{cj['mv_equivalent']:.3f} mV, the right-hand side of the tonic form differs from that of the field form at that offset by {sci(cj['rhs_max_rel'])} in relative terms (declared tolerance {sci(tol['rhs_rel'])}) and the rates differ by "
        f"{sci(cj['rate_max_abs'])} s⁻¹ ({sci(tol['rate_abs'])}). After a {cj['trajectory_s']:g}-s plateau trajectory from that state the two forms differ by at most {sci(cj['state_max_abs'])} in state, on a scale of {cj['state_scale']:.0f} "
        f"({sci(tol['state_abs'])}), and by {sci(cj['rate_trajectory_max_abs'])} s⁻¹ in the rates ({sci(tol['rate_trajectory_abs'])}). From the untranslated state, which is the form of the production start, the same trajectory differs from the "
        f"field form by {cj['untranslated_start_rate_max_abs']:.2f} s⁻¹ in rate: U is not a translated copy of a field history (section 4). The tolerances were declared after this measurement; the witness is a tolerance and not a bitwise "
        "identity, because the two forms add the same terms in another order.\n")
    add("## Each arm is bitwise U through the shadow interval\n")
    add(f"In process, from both initial vectors, each arm equals U in every stored array, accumulator and final state over the first second of the record, and in a run across {on['shadow_end']:g} s the two agree bitwise up to the last shadow step and differ "
        f"from the first step of the ramp (section 4). In production the identity is checked on the whole shadow interval: the wrapper forms a SHA-256 chain over the neural state and both observation filter states of all parcels at the "
        f"initial state and at every chunk end up to {on['shadow_end']:g} s; the result of an arm must carry the chain of its baseline, and the archived per-segment onset diagnostics of the two records must agree bitwise through "
        f"{on['shadow_end']:g} s and differ after it. Both checks ran on the {WORD[len(ICS) * (len(STATES) - 1)]} fixture arms: the chains are equal over {rng(links, 'd')} links at the fixture's {fsch['shadow_end']:g}-s shadow, and the diagnostics agree over its {rng(segs, 'd')} shadow segments (section 7).\n")
    add("## The stage inputs of the target are retained on the baselines by the kernel copy of the deep block\n")
    add(f"The retention kernel `chunk_tdcs_ret`, the single-node replay and the kernel wrapper are textually those of `r1_tdcsdeep.py`: {yes(all(k in src[0]['same'] for k in ('chunk_tdcs_ret', 'replay_chunk', 'install_stage', 'replay_capture', 'stage_problems')))}. As text, the body of the copy equals the {vt['frozen_body_lines']} lines of the frozen kernel once the {WORD[len(vt['added'])]} "
        f"retention statements are removed. In process, {WORD[len(C['retention_kernel']['runs'])]} short runs give every stored array, accumulator and final state bitwise with retention on, and the five values of the first step equal an explicit RK4 step through the frozen stage function "
        f"(section 3). Through the full worker, every archived array of each fixture baseline and of each fixture arm ({rng(n_arr, 'd')} arrays) equals its replay through the plain worker, which runs the frozen kernel and none of the "
        "adapters, and so does every scratch stream by the hashes the two workers recorded before retirement (sections 7 and 9).\n")
    add(f"Before scratch is retired the worker replays the target alone from its recorded initial state, tonic input and field protocol with the retained inputs and requires bitwise agreement with the closed loop; the runner repeats the "
        f"replay from the file at acceptance; the report replays every chunk in plain Python floats written from the model equations. On the fixture baselines all {rng(nchunk, 'd')} chunks agree bitwise, in {rng(rsec, '.1f')} s per record, "
        f"which extrapolates linearly to about {max(rsec) * k10:.0f} s for a {on['t_total']:g}-s record. A changed input is detected when it changes the trajectory. A relative change of one stage input of one step was detected in the following numbers of the "
        f"{len(det)} in-process cases: " + "; ".join(('one unit in the last place' if k == 'one_ulp' else sci(float(k))) + f": {sum(d[k]['stage_input'] for d in det)}" for k in det[0])
        + f". A change of one unit in the last place of the tonic input was detected in {sum(d['one_ulp']['tonic_input'] for d in det)}. This is the self-replay identity of the protocol under "
        "unchanged conditions. It is no bound on a replay under changed conditions.\n")
    add(f"The measured cost on a {fsch['t_total']:g}-s fixture baseline is a stage file of {rng([S[ic]['bytes'] / 1e6 for ic in ICS], '.1f')} MB, written in {rng(ext('write_s'), '.3f')} s and checked, replay included, in {rng(ext('check_s'), '.2f')} s. At {on['t_total']:g} s "
        f"the stage file was measured in the two baselines of the deep tonic state: {rng([r['stage_inputs_bytes'] / 1e6 for r in st_rec], '.1f')} MB each. Stage inputs are retained on the baselines only (`RETAIN_STAGE`).\n")
    add("## Spectra of all parcels and an upper-carrier demodulation of the target are retained in every record\n")
    add(f"A second wrapper of `r1_q2natc.demod_stream` runs after the production demodulation has returned, unchanged, and uses the same readers of the raw rate and of the incoming input C = G W y before the scratch of the delivered deviation "
        f"is released. It stores, per scoring window and for all {next(iter(pl.values()))['x0_shape'][0]} parcels, the one-sided Welch density of the raw rate and of the incoming input: Hann segments of {dc['spectra_segment_s']:g} s with {100 * c0['demod']['spectra']['psd']['overlap']:g}% overlap and the segment mean removed, "
        f"bins of {1 / dc['spectra_segment_s']:g} Hz from {dc['spectra_stored_hz'][0]:g} to {dc['spectra_stored_hz'][1]:g} Hz ({sp['stored_bins']} bins). It also stores the demodulation of the target's raw rate and incoming input at "
        f"{dc['f_upper_hz']:g} Hz with the production FIR pair on the production {c0['demod']['rate_hz']:g}-Hz lattice, over the whole retained record; the passband is {dc['upper_passband_hz'][0]:g}–{dc['upper_passband_hz'][1]:g} Hz. The file `spec/<id>.npz` is "
        f"{rng([W[ic][lab]['spectra']['bytes'] / 1e6 for ic, lab in cols], '.1f')} MB on the fixture, written, read back and verified before scratch is retired, and bound by hash to its archive in the sidecar, the result and the ledger.\n")
    add(f"The frozen bands and rules are named constants of the worker driver and are declared in every case. From the densities, per parcel and window: the largest line of a lower band {dc['line_bands_hz']['lower'][0]:g}–"
        f"{dc['line_bands_hz']['lower'][1]:g} Hz and of an upper band {dc['line_bands_hz']['upper'][0]:g}–{dc['line_bands_hz']['upper'][1]:g} Hz, its frequency by parabolic interpolation of the log density, its power within "
        f"±{dc['line_half_width_hz']:g} Hz, the band power, and its prominence, the density of the largest bin over the median density of the band outside ±{dc['prominence_exclusion_hz']:g} Hz of it. The upper band ends below the second "
        "harmonic of the lower line. Two applicability rules are frozen. The upper-carrier statistics of the rate in a window are read only where the largest line of the target's rate spectrum in the upper band lies inside the passband "
        f"with prominence at least {dc['prominence_min']:g}; otherwise the window is labeled \"no upper line in the passband\", its statistics are unavailable and only the spectra are read. The phase of the incoming input is read only "
        f"where the largest line of the target's incoming-input spectrum in the upper band lies inside {dc['input_passband_hz'][0]:g}–{dc['input_passband_hz'][1]:g} Hz with prominence at least {dc['input_prominence_min']:g} and its demodulate is "
        "reliable by the production carrier rule (finite samples, a positive median amplitude, a nonzero summed increment and the low-amplitude limit of that rule). The locking of rate to input is reported only where both rules hold "
        "and is unassessed elsewhere. A statistic that the production carrier rule leaves undefined is unavailable. An absent upper line and an unavailable carrier are outcomes: the record is admitted and the statistics are marked. "
        f"The {F0:g}-Hz envelope, its carrier statistics and the 25–60 Hz screen are computed and stored unchanged as legacy quantities; in this state they describe the lower line and cannot diagnose the loss of the upper cycle. "
        "A line of the target at the frequency of an incoming line may be forced; agreement of frequencies does not establish forcing, and it does not establish autonomy. The locking value is a phase-consistency statistic of two "
        "demodulates and does not establish forcing.\n")
    add(f"The executable checks of section 5 pass. On a synthetic signal with lines at {sig['f_lower_hz']:g} and {sig['f_upper_hz']:g} Hz and a slow component {sig['slow_factor']:g} times larger at {sig['slow_hz']:g} Hz, the line frequencies "
        f"are within {rng([r['f_error_bins'] for r in sp['lines'].values()], '.3f')} bins (limit {sig['f_tol_bins']:g}), the line powers within {sci(max(r['power_rel_error'] for r in sp['lines'].values()))} (limit {sci(sig['power_rtol'])}), and "
        f"the slow component leaves {sci(lk['stored_band_over_smallest_line'])} of the smallest line power in the whole stored band (limit {sci(lk['limit'])}). The upper-carrier function returns the frequency of the upper tone to "
        f"{sci(abs(dm['f_upper_hz'] - sig['f_upper_hz']))} Hz and its amplitude to {sci(abs(dm['envelope_upper'] / sig['amp_upper'] - 1))}. The same function called at {F0:g} Hz reproduces `r1_q2natc.demod_stream` bitwise on the synthetic "
        f"readers, and in every fixture record with adapters it reproduces the production demodulation of the target bitwise: {sum(1 for ic, lab in cols if all(W[ic][lab]['spectra']['tie'][k] for k in ('a_bitwise', 'c_bitwise', 't_bitwise', 'means_bitwise')))} "
        f"of {len(cols)} records. The worker refuses to retire scratch when this tie differs by more than {sci(W['1402']['U']['spectra']['tie']['rtol'])} in relative terms; two identical demodulates tie without a division, identically zero ones included "
        f"(deviation {zc['tie_of_identical_zero_demodulates']!r}). The band powers of "
        f"the stored densities are listed beside the archived Welch band powers of each record as a consistency check of the density scale without a threshold: at the target they differ by at most {sci(max(cons('rate_25_60') + cons('rate_60_120')))} "
        "in the two rate bands that hold the lines (section 8).\n")
    add("## The frozen physical gate bounds validity, and the report states the distance from saturation\n"); sr = W["1402"]["U"]["physical"]["sigmoid_range"]
    add(f"The frozen gate requires finite states, every population rate inside the sigmoid range {sr[0]:g}–{sr[1]:g} s⁻¹, no negative delivered rate at any stage and positive delivered minima. The sigmoid bounds the rates by construction, so at U "
        f"these conditions state numerical validity and do not measure how close the target is to saturation. On the fixture the gate passes for {sum(W[ic][lab]['physical']['gate'] == [] for ic, lab in cols)} of the {len(cols)} records with "
        f"adapters, with {rng([W[ic][lab]['physical_ok_nodes'] for ic, lab in cols], 'd')} physical parcels and {sum(W[ic][lab]['negative_delivered_rate_samples']['total'] for ic, lab in cols)} negative delivered-rate samples; "
        f"the largest rate of the target is {rng([W[ic][lab]['physical']['target_rate_max'] for ic, lab in cols], '.3f')} s⁻¹, {rng([W[ic][lab]['physical']['target_rate_max_over_sigmoid_range'] for ic, lab in cols], '.3f')} of the range, and no "
        f"parcel has an unassessed BOLD normalization ({sum(W[ic][lab]['physical']['bold_status_nonzero_nodes'] for ic, lab in cols)} in all). The report tabulates the same quantities for production and does not gate on them. Loss of the "
        "upper line is an outcome and is not refused by any check; the covariance terms of a record whose BOLD normalization is unassessed are reported as unavailable.\n")
    add("## Compressed fixtures pass for U and both arms at both initial conditions\n")
    add(f"`fixture.json` passes on worker driver `{fx['driver_sha256'][:8]}…`, which is the driver of `checks.json`, of the manifest and of the current file (section 7). {len(rows)} full worker runs on the {fsch['t_total']:g}-s fixture schedule (shadow {fsch['shadow_end']:g} s, "
        f"ramp {fsch['shadow_end']:g}–{fsch['ramp_end']:g} s, windows [{fwn[0][0]:g}, {fwn[0][1]:g}) s and [{fwn[1][0]:g}, {fwn[1][1]:g}) s) went through the reviewed coordinator with {max(p['max_concurrent'] for p in fx['phases'])} concurrent workers. Per initial condition these are the untreated native of this worker under its own normalization, which stands "
        "in for the accepted block-N native; the U baseline with export, spectra and stage inputs, referenced to it; the two arms with export and spectra, referenced to the U baseline; and the baseline and both arms replayed through the "
        f"plain worker. One further run is the baseline of IC {fo['id'].split('_ic')[1].split('_')[0]} with one retained stage input altered. The {len(good)} regular runs took {rng([r['wall_s'] for r in good], '.0f')} s each at a coordinator peak of "
        f"{rng([r['rss_monitor_max_gb'] for r in good], '.2f')} GB per worker and at most {max(p['sum_rss_peak_gb'] for p in fx['phases']):.1f} GB combined. The altered run failed before retirement with the self-replay message, kept its "
        "scratch, its archive and the rejected file, wrote no retention log and no stage file, and was refused by the runner; the physical gate alone passes on its archive. Its export and spectral file had already been written, because "
        "they precede the stage check; a rerun of a record refused at that point needs its folder cleared by hand.\n")
    add(f"The fixture regime is diagnostic and does not gate. Its windows begin {fwn[0][0]:g} s after the start of U and {fwn[0][0] - fsch['ramp_end']:g} s after the ramp of an arm ends, against {wn[0][0]:g} s and "
        f"{wn[0][0] - on['ramp_end']:g} s in production, so the fixture bounds the implementation and does not predict the result. Each entry is window 1 / window 2 of one record; U is compared with the untreated native of the same worker and each arm with U; nothing is averaged over the two initial conditions.\n")
    add("| Quantity of the target | " + " | ".join(f"IC {ic}, {LAB[lab]}" for ic, lab in cols) + " |\n|---|" + "---|" * len(cols))
    G = lambda f: " | ".join(f(reg(ic, lab)) for ic, lab in cols); X = lambda f: " | ".join(f(tg(ic, lab)) for ic, lab in cols)
    ucx = lambda f: X(lambda t: " / ".join(f(r["upper_carrier"]) if (r["applicable"] and r["upper_carrier"]["valid"]) else "unavailable" for r in t))
    add(f"| Mean rate (s⁻¹) | {G(lambda r: P2(r['target_mean_rate']))} |"); add(f"| Mean rate of the reference (s⁻¹) | {G(lambda r: P2(r['reference_mean_rate']))} |"); add(f"| Rate RMS (s⁻¹) | {G(lambda r: P2(r['target_rate_rms']))} |")
    add(f"| Rate range (s⁻¹) | {G(lambda r: ' / '.join(f'{a:.2f}–{b:.2f}' for a, b in r['target_rate_min_max']))} |")
    add(f"| Rate spectrum, largest line of {UB} (Hz) | {X(lambda t: P2([r['rate_upper']['f_hz'] for r in t]))} |"); add(f"| its prominence | {X(lambda t: P2([r['rate_upper']['prominence'] for r in t], '.2g'))} |")
    add(f"| its power (s⁻²) | {X(lambda t: P2([r['rate_upper']['line_power'] for r in t], '.3g'))} |"); add(f"| Rate spectrum, largest line of {LBD} (Hz) | {X(lambda t: P2([r['rate_lower']['f_hz'] for r in t]))} |")
    add(f"| its power (s⁻²) | {X(lambda t: P2([r['rate_lower']['line_power'] for r in t], '.3g'))} |"); add(f"| Incoming input, largest line of {UB} (Hz); its power (s⁻²) | {X(lambda t: ' / '.join(num(r['incoming_upper']['f_hz'], '.3f') + '; ' + num(r['incoming_upper']['line_power'], '.3g') for r in t))} |")
    add(f"| Incoming input, largest line of {LBD} (Hz); its power (s⁻²) | {X(lambda t: ' / '.join(num(r['incoming_lower']['f_hz'], '.3f') + '; ' + num(r['incoming_lower']['line_power'], '.3g') for r in t))} |")
    add(f"| Rule of the rate phase holds | {X(lambda t: ' / '.join(yes(r['applicable']) for r in t))} |"); add(f"| Upper carrier of the rate, {rr['f_upper_hz']:g}-Hz demodulation (Hz) | {ucx(lambda u: num(u['f_hz'], '.3f'))} |")
    add(f"| Upper-carrier envelope mean (s⁻¹) | {ucx(lambda u: num(u['envelope_mean'], '.4f'))} |"); add(f"| Modulation depth of that envelope (%) | {ucx(lambda u: num(100 * u['envelope_cv'], '.2f'))} |"); add(f"| Phase slips | {ucx(lambda u: str(u['slips']))} |")
    add(f"| Incoming input, prominence of its upper line | {X(lambda t: P2([r['incoming_upper']['prominence'] for r in t], '.2g'))} |"); add(f"| Rule of the input phase holds | {X(lambda t: ' / '.join(yes(r['input']['applicable']) for r in t))} |")
    add(f"| Locking of rate to incoming input, where both rules hold | {X(lambda t: ' / '.join(num(r['locking']['plv'], '.3f') if r['locking']['assessed'] else 'unassessed' for r in t))} |"); add(f"| Legacy: {F0:g}-Hz demodulated carrier (Hz) | {G(lambda r: P2(r['car_f']))} |"); add(f"| Legacy: mean {F0:g}-Hz envelope (s⁻¹) | {G(lambda r: P2(r['car_amp'], '.4f'))} |")
    add(f"| Legacy: 25–60 Hz rate power over the reference, statistic of the frozen screen | {G(lambda r: P2(r['screen_ratio_25_60'], '.3g'))} |"); add(f"| Legacy: that statistic inside the frozen bounds [0.1, 10] | {G(lambda r: ' / '.join(yes(x) for x in r['screen_ratio_inside_frozen_bounds']))} |")
    add(f"| Mean drive X̄, windows and normalization interval (s⁻¹) | {G(lambda r: P2(r['mean_drive'], '.1f'))} |"); add(f"| The same for the reference (s⁻¹) | {G(lambda r: P2(r['reference_mean_drive'], '.1f'))} |")
    add(f"| Mean incoming input C̄ (s⁻¹) | {' | '.join(P2(summ[(PH[lab], ic)]['target_mean_incoming'], '+.2f') for ic, lab in cols)} |")
    add(f"| Achieved isolated-reference distance (mV); less the offset (mV) | {' | '.join(' / '.join(num(x['distance_mv'], '.3f') + '; ' + num(x['distance_with_offset_mv'], '.3f') for x in summ[(PH[lab], ic)]['reference_distance']['rows']) for ic, lab in cols)} |")
    n_app = {lab: sum(app[lab]) for lab in STATES}
    add(f"\nIn these fixture records the mean incoming input of the target at U is {rng(cin('U'), '.2f')} s⁻¹ against the reference value {num(st['C_ref_per_s'], '.2f')} s⁻¹ of the tonic rule; the mean rates of the other "
        f"parcels differ from those of the untreated native by a median of {rng([x['median'] for ic in ICS for x in summ[('base', ic)]['other_parcels_mean_rate_change']], '.4f')} s⁻¹, between "
        f"{num(min(x['min'] for ic in ICS for x in summ[('base', ic)]['other_parcels_mean_rate_change']), '+.4f')} and {num(max(x['max'] for ic in ICS for x in summ[('base', ic)]['other_parcels_mean_rate_change']), '+.4f')} s⁻¹. "
        f"Under that measured mean input the isolated reference places U {rng(dist('U'), '.2f')} mV-equivalent below its upper Hopf point, not the nominal {st['distance_mv']:g} mV; with the offset this is {rng(dwo('U_minus1'), '.2f')} mV for "
        f"U−1 and {rng(dwo('U_plus1'), '.2f')} mV for U+1. Neither the nominal nor the achieved distance locates a bifurcation of the coupled network. The largest line of the target's rate in the upper band lies at {rng(fup('U'), '.2f')} Hz at "
        f"U, {rng(fup('U_minus1'), '.2f')} Hz at U−1 and {rng(fup('U_plus1'), '.2f')} Hz at U+1; the frozen rule of the rate phase holds in {n_app['U']} of {len(app['U'])} windows at U, {n_app['U_minus1']} of "
        f"{len(app['U_minus1'])} at U−1 and {n_app['U_plus1']} of {len(app['U_plus1'])} at U+1, and the rule of the input phase in {sum(iapp['U'])}, {sum(iapp['U_minus1'])} and {sum(iapp['U_plus1'])} of them. "
        + (f"Where it is applicable the envelope mean is {rng(env('U'), '.3f')} s⁻¹ at U, {rng(env('U_minus1'), '.3f')} s⁻¹ at U−1" + (f" and {rng(env('U_plus1'), '.3f')} s⁻¹ at U+1. " if env('U_plus1') else "; at U+1 the statistics are unavailable in every window. ") if env('U') and env('U_minus1') else "")
        + f"The frozen regime-review screen is set in {sum(scr)} of {len(scr)} windows of the {WORD[len(fr['frozen_scorer_on_fixture'])]} records, and the frozen dose summary forms no pooled mean where it is set. These are values of {fsch['t_total']:g}-s implementation records with windows that "
        f"begin {fwn[0][0] - fsch['ramp_end']:g} s after the ramp; they show what the production report will tabulate and are no statement about the production outcome.\n")
    for ic in ICS:
        s = S[ic]["settling"]; rm = s["rate_mean"]; cm = s["incoming_mean"]; te = s["t_end"]; late = [i for i, t in enumerate(te) if t > fx["schedule"]["win_abs"][0][0] + 1e-9]; i_sh = max(i for i, t in enumerate(te) if t <= fx["schedule"]["shadow_end"] + 1e-9)
        add(f"Settling of the fixture baseline of IC {ic}, from the retained stage inputs in {s['block_s']:g}-s blocks: the target's mean rate is {rm[0]:.3f} s⁻¹ in the first block, {rm[i_sh]:.3f} s⁻¹ in the last block of the {fsch['shadow_end']:g}-s shadow and "
            f"{rng([rm[i] for i in late], '.3f')} s⁻¹ over the blocks of the scored windows; its mean incoming input is {num(cm[0], '.2f')} s⁻¹, {num(cm[i_sh], '.2f')} s⁻¹ and {rng([cm[i] for i in late], '.2f')} s⁻¹ in the same blocks.\n")
    add(f"These are block statistics of a {fsch['t_total']:g}-s implementation record and no statement about settling at {on['shadow_end']:g} s (section 8).\n")
    add("## The report tabulates each initial condition separately and separates the direct tonic term\n")
    cr = rw["carrier_rule"]; un = fr["unavailable_carriers"]
    add("The report admits a phase with the frozen `admit_dose` under three declared assignments (block name, report files, the arms of the phase) and passes the reference of the phase as the matched native. It then checks, with "
        "implementations independent of the worker's, the tonic state of every record, its export, its spectral file, the stage inputs of a baseline and the paired shadow identity of an arm. For the spectral file it recomputes every line "
        "statistic from the stored densities and the validity of both demodulates by the rule of the frozen carrier estimator, written independently, and it derives the applicability of the rate phase and of the input phase of each "
        "window from the frozen rules. The statistics of a phase are compared with the sidecar only where its rule holds, with the same availability required on both sides and without a division where a value is zero; the demodulation "
        "itself cannot be repeated once scratch is retired and rests on the worker's tie to the production demodulation.\n")
    add(f"An absent upper line and an unavailable carrier do not fail a record. The carrier rule of the report equals the frozen estimator `r1_slcal.carrier_stats` in {sum(v['equal'] for v in cr['demodulates'].values())} of {cr['cases']} "
        "pure-function cases on zero, weak and invalid demodulates; the estimator is executed from its source text at its pinned hash and is not imported. "
        f"The {len(un['saved_records_with_a_window_without_an_upper_line'])} saved fixture records with a window without an upper line are admitted with the upper-carrier statistics of those windows marked unavailable and the locking "
        f"unassessed, and so are {sum(v['admitted'] for v in un['admitted_copies'].values())} of {len(un['admitted_copies'])} altered copies whose demodulates or densities are zero (section 9).\n")
    add("Per record, and never pooled over the two initial conditions, the report gives the frozen scorer against the reference of the phase (neural rate ISO power, complete-drive ISO power, BOLD fluctuation power in 0.01–0.1 Hz under "
        "the mean-drive normalization of the reference and under the record's own, target-row and whole-network FC, the regime screen), the component covariance, the mean drive of the target with its direct tonic term apart, the mean rate "
        "and mean input of every parcel against the reference, the achieved isolated-reference distance under the measured mean input, the spectral lines of every parcel with the applicability and the upper-carrier statistics of the "
        "target, the range of the rates against the sigmoid range, the delivered-input identity with the tonic term, and settling as block statistics over time. The history comparison of the deep block has no counterpart here and is "
        f"removed; of it the report keeps the mean-gain ratio as a descriptive quantity, the window-mean fixed-normalization BOLD over the normalized mean-drive offset, which on the fixture baselines is "
        f"{rng([x for ic in ICS for x in summ[('base', ic)]['mean_gain_ratios']], '.5f')}. Equal ratios in the two windows bound neither a residual transient of the observation filter nor contamination of the 0.01–0.1 Hz band. The frozen "
        "scorer's incoming rows state the paired difference of p + C with p fixed; for U against the native that premise does not hold at the target, so the report gives the delivered-input identity again with the tonic term: on the "
        f"fixture baselines the largest residual falls from {max(x['identity_without_tonic_term_max_abs'] for s_ in fr['frozen_scorer_on_fixture'] if s_['kind'] == 'U' for x in s_['delivered_input']):.2f} s⁻¹ to "
        f"{sci(max(x['identity_with_tonic_term_max_abs'] for s_ in fr['frozen_scorer_on_fixture'] if s_['kind'] == 'U' for x in s_['delivered_input']))} s⁻¹ (section 9).\n")
    add("## Witnesses pass on the pinned sources\n")
    nsp = lambda v: sum(1 for k in v["refusals"] if any(x in k for x in ("spectr", "density", "upper_demodulate", "segment_count", "time_vector", "sidecar_failed_tie", "sidecar_tie", "carrier_center", "prominence_rule", "input_rule", "applicability")))
    add(f"`report_witness.json` passes on the report script of the manifest (section 9): the frozen admission rules under this script's assignments ({n_ref} refusals); the frozen record admission, the frozen physical check and the report's "
        f"tonic, export, spectral, stage and shadow checks on the {len(fr['records'])} saved fixture records; the frozen scorer and the report path of the three phases on them, from the admitted records to the markdown tables; "
        f"{len(fr['refusals'])} refusals of altered copies and the admission of {len(fr['unavailable_carriers']['admitted_copies'])} copies with zero demodulates or densities; the {rw['carrier_rule']['cases']} pure-function cases of the "
        f"carrier rule against the frozen estimator; and the frozen admission on the real manifest, queue, checks and fixture with a ledger of the launcher's shape and no records, which passes every manifest- and ledger-level "
        "requirement and refuses first at the absent case files and then at the absent results. `run_witnesses.json` passes on the launcher of the manifest (section 10): the launch-gate refusals, the "
        f"{len(wit['coordinator_17'])} coordinator witnesses of `r1_tdcsdose` and the {len(wit['gate_and_failure'])} gate and failure witnesses of `r1_tdcsdose_run`, run unchanged, and "
        f"{sum(sum(x['refused'] for x in v['refusals'].values()) + sum(x['refused'] for x in v['identity_refusals'].values()) for v in aw.values())} refusals of altered exports, spectral files, stage files, tonic records, shadow chains "
        f"and identities on the {len(aw)} fixture records with adapters, of which {sum(nsp(v) for v in aw.values())} concern the spectral file. Two witnesses concern the arm phases: neither can be planned before the baseline block is "
        "closed, and their queue builder, applied to the accepted baselines of the fixture folder, rebuilds the fixture's arm cases apart from the release and the wording of the reference rule.\n")
    add("## The baseline queue holds two records\n")
    add("| Record | IC | Arm | Offset (mV) | Reference |\n|---|---:|---|---:|---|")
    for c in q["queue"]:
        add(f"| `{c['id']}` | {c['ic']} | {c['filter']['arm']} (no field, tonic state U) | {c['field']['u_mv']:+.2f} | `{c['native_reference']['id']}` |")
    add(f"\nThe queue file has SHA-256 `{man['queue_sha256']}` and the manifest `{sha(os.path.join(B, 'manifest.json'))}` (section 11). Cases, records, results, exports, spectral files, stage files, scratch and ledger have their own namespace: "
        "ids `s3b_tdcsupU<arm>_…`, block `fit_tdcsup`, the folders `base/`, `neg/` and `pos/` of this note, and scratch root `r1_scratch/fit_tdcsup`. The record id of a baseline reads `tdcsupUnative`: the arm is the accepted arm `native`, "
        "without field, and the U of the prefix marks the tonic state.\n")
    add("## Production resources are predicted from measured blocks and from the fixture\n"); gd = man["runtime"]["guards"]; xmax = max(r["extrapolated_3000_s"]["psd_s"] + r["extrapolated_3000_s"]["demod_s"] for r in xc)
    add(f"The {len(mc)} completed {on['t_total']:g}-s records of the same worker form with the same export took {rng([r['wall_s'] for r in mc], '.0f')} s each with two workers, at a coordinator peak RSS of {rng([r['rss_monitor_max_gb'] for r in mc], '.1f')} "
        f"GB per worker; the {len(st_rec)} of them that retained the stage inputs took {rng([r['wall_s'] for r in st_rec], '.0f')} s at {rng([r['rss_monitor_max_gb'] for r in st_rec], '.1f')} GB. Every record of this block adds the spectra "
        f"and the upper-carrier demodulation inside its carrier phase: on the fixture the two passes took {rng([r['psd_s'] + r['demod_s'] for r in xc], '.2f')} s, and the carrier phase {rng(ca, '.1f')} s with adapters against "
        f"{rng(cp, '.1f')} s through the plain worker; scaled by the ratio of the retained lengths this is {rng([r['extrapolated_3000_s']['psd_s'] + r['extrapolated_3000_s']['demod_s'] for r in xc], '.0f')} s per production record, an "
        f"extrapolation and not a measurement, against a measured carrier phase of {rng([r['carrier_s'] for r in mc], '.0f')} s. The fixture records with adapters took {rng(wa, '.1f')} s against {rng(wp, '.1f')} s through the plain worker, "
        f"at a worker peak RSS of {rng(ra, '.2f')} GB against {rng(rp, '.2f')} GB; the two forms ran in different phases beside another worker, so the differences bound the cost of the adapters and do not isolate it. {WORD[len(q['queue'])].capitalize()} records with "
        f"{man['runtime']['workers']} workers and the {gd['stagger_s']:g}-s stagger are expected to close about {(max(r['wall_s'] for r in mc) + gd['stagger_s'] + xmax) / 60:.0f} min after launch; if the memory gate holds the block to one "
        f"worker, about {len(q['queue']) * (max(r['wall_s'] for r in mc) + xmax) / 60:.0f} min. The shared deadline is {man['estimate']['block_ceiling_s'] / 60:.0f} min, the free disk "
        f"required per running record {man['disk']['free_gb_required_per_record']:.0f} GB with {man['disk']['free_gb_at_plan']:.0f} GB free at planning. The report's plain-Python replay of a whole baseline is estimated at "
        f"{max(rsec) * k10:.0f} s. None of these numbers is measured at this state.\n")
    add("## The baseline phase launches with one command; each arm phase needs six steps first\n")
    add("After Kaiti's release of the baseline phase, with the release commit and the queue hash above:\n")
    add("```\ncd manuscript/code/ping\ncaffeinate -i ../.venv/bin/python r1_tdcsup_run.py run base <release-commit> <queue-sha256>\n```\n")
    add("The report of the closed block is `../.venv/bin/python r1_tdcsup_report.py --report base --release <release-commit> --output ../../../notes/2026-11-28_klaus_tdcsup/base/analysis_report.json`.\n")
    add("Each arm phase P (`neg`, then `pos`) needs the accepted baselines and then, in this order, from `manuscript/code/ping`:\n")
    add("1. `../.venv/bin/python r1_tdcsup.py check P`, the in-process checks on the worker pins of the arm phases, with the arm cases referenced to the real baselines.\n"
        f"2. `../.venv/bin/python r1_tdcsup.py fixture P`, the same fixture bound to those pins; {len(rows)} runs, about {sum(r['monitor_wall_s'] for r in rows) / max(p['max_concurrent'] for p in fx['phases']) / 60:.0f} minutes of two concurrent workers before staggers, with no production block beside it.\n"
        "3. `../.venv/bin/python r1_tdcsup_run.py plan P`, which writes `P/queue.json` and `P/manifest.json`; it refuses unless the baseline block is one complete closed block.\n"
        "4. `../.venv/bin/python r1_tdcsup_report.py --witness --phase P --fixture-dir cache_noise_ensemble/r1_scratch/fixture_tdcsup --block-dir ../../../notes/2026-11-28_klaus_tdcsup/P --output ../../../notes/2026-11-28_klaus_tdcsup/P/report_witness.json`.\n"
        "5. `../.venv/bin/python r1_tdcsup_run.py witness P`.\n"
        "6. Kaiti's review of U and her release of the arm queue, then `caffeinate -i ../.venv/bin/python r1_tdcsup_run.py run P <release-commit> <queue-sha256>`; the two arm blocks run one after the other.\n")
    add("None of these steps has been run: the first cannot be, because the worker pins of the arm phases contain the baselines' archives. What has run for the arms is the worker, the acceptance with the paired shadow identity and the "
        "report checks on the fixture arms, the case preview of `checks.json`, and the witness that an arm phase cannot be planned before the baseline block is closed.\n")
    add("## Kaiti's decisions are held as named constants\n"); fapp = [r["rate_upper"]["f_hz"] for ic, lab in cols for r in tg(ic, lab) if r["applicable"]]
    add("The choices of the brief are named constants of the worker driver, repeated in the report where it needs them. Kaiti's decisions on them were relayed to this preparation by the coordinating session; her written review of "
        "the spectral diagnostics is `notes/2026-11-28_kaiti_tdcsup_review/spectral_review.md` (2eadf46).\n")
    add(f"1. Two arm phases with one arm each (`PHASE_ARMS`): relayed as accepted; the arm phases are released only after the U baselines are accepted and their settling and spectra are reviewed. The frozen admission keys the reference "
        "by initial condition, so one arm phase with both arms would also be admissible; it is not exercised.\n"
        f"2. Spectra (`SPEC_SEG_S`, `SPEC_STORE_HZ`, `LINE_BANDS`): relayed as standing. Welch densities of the rate and of the incoming input of all parcels, {dc['spectra_segment_s']:g}-s Hann segments, bins from {dc['spectra_stored_hz'][0]:g} to "
        f"{dc['spectra_stored_hz'][1]:g} Hz, lines in {dc['line_bands_hz']['lower'][0]:g}–{dc['line_bands_hz']['lower'][1]:g} Hz and {dc['line_bands_hz']['upper'][0]:g}–{dc['line_bands_hz']['upper'][1]:g} Hz.\n"
        f"3. Upper-carrier demodulation at {dc['f_upper_hz']:g} Hz (`F_UPPER_HZ`), passband {dc['upper_passband_hz'][0]:g}–{dc['upper_passband_hz'][1]:g} Hz, and its applicability: qualified by her spectral review, and implemented as that review "
        "asks. The rate phase and the input phase have separate validity and applicability; a record with an absent upper line or an unavailable carrier is admitted with its statistics marked; the tie and the comparisons are safe at zero; "
        f"no forcing is inferred from matching frequencies or from the locking value. The thresholds of the input rule (`INPUT_PASS_HZ` {dc['input_passband_hz'][0]:g}–{dc['input_passband_hz'][1]:g} Hz, `INPUT_PROM_MIN` {dc['input_prominence_min']:g}) "
        f"were set here equal to those of the rate phase and are hers to change. On the fixture the upper line of the target's rate lies between {num(min(fapp), '.2f')} and {num(max(fapp), '.2f')} Hz in the {len(fapp)} windows where the rule "
        f"finds it, which leaves {num(dc['upper_passband_hz'][1] - max(fapp), '.2f')} Hz to the upper edge of the passband and {num(min(fapp) - dc['upper_passband_hz'][0], '.2f')} Hz to the lower one. A change of a center or of a threshold is "
        "one constant in the worker and one in the report, and needs the checks, the fixture, the plan and the witnesses again.\n"
        f"4. Tone and slow-leakage test, and the tie of the new demodulation at {W['1402']['U']['spectra']['tie']['f0_hz']:g} Hz to the production demodulation: relayed as standing, with the tie of identically zero signals repaired as her "
        "review says (section 5).\n"
        "5. Exact stage inputs on the baselines only (`RETAIN_STAGE`), the conjugacy witness at the equivalent offset of U with the tolerances of `CONJ_TOL` (section 4), and the accepted onset and scoring schedule (`ONSET_SCHED`): relayed as "
        "standing. Retention on the arms is supported by the worker and the runner through that constant, and the in-process self-replay covers records with a field; the report's plain-Python replay covers records without field "
        "only and would have to be extended with the onset weight. Another onset schedule is refused by the frozen reference check and the frozen admission unless the reference carries the same schedule, so it is not a change of one "
        "constant.\n")
    add("## Open points and deviations remain\n"); cl = closing_lines(st["mv_equivalent"], ua)
    add(f"1. {WORD[len(C['cases']['phase_arms'])].capitalize()} releases are needed: the dependency of an arm on the archive of U makes a single queue impossible under the frozen admission.\n"
        + f"2. On the fixture the measured mean incoming input places the isolated reference of U {rng(dist('U'), '.2f')} mV-equivalent below its upper Hopf point, against the nominal {st['distance_mv']:g} mV, and "
        + ("beyond that point for U+1 by the plateau identity; in the U+1 fixture records the rule finds no upper line in the passband in " + str(len(app['U_plus1']) - sum(app['U_plus1'])) + " of " + str(len(app['U_plus1'])) + " windows. "
           if max(dwo('U_plus1')) < 0 else "inside it for both arms by the plateau identity. ")
        + f"The specification fixes p_U by rule and treats the achieved mean input as an outcome; whether the baselines are released at this p_U is for the release review. The fixture is a {fsch['t_total']:g}-s implementation record.\n"
        +
        f"3. The upper-carrier center of {dc['f_upper_hz']:g} Hz was chosen from the single-parcel reference, whose replays have their dominant line at {rng(cl['U'], '.2f')} Hz at U, {rng(cl['U_minus1'], '.2f')} Hz at U−1 and "
        f"{rng(cl['U_plus1'], '.2f')} Hz at U+1 (`{CLOSING}`, SHA-256 `{sha(os.path.join(ROOT, CLOSING))[:16]}…`). The lines of the coupled target on the fixture are in the table above; where the rule finds an upper line it lies inside the "
        "passband, and the margins to the edges of the passband are stated under decision 3.\n"
        "4. The retention kernel is a second compiled copy of the frozen chunk kernel; its identity rests on the text comparison, the bitwise archive comparison through the plain worker and the self-replay of each record.\n"
        "5. The tonic increment enters through a wrapper of `r1_tdcs.branch_setup`, and the case keeps the `p_sha` of the native input. A reader of the case alone finds the tonic state under `field.tonic`, not in `p_sha`.\n"
        "6. The U baseline is a record of the arm `native`, because the frozen reference checks accept only that arm as a reference. The frozen checks do not read the tonic declaration, so the worker, the runner and the report each "
        "compare the tonic state of a record with that of its reference.\n"
        "7. The upper-carrier demodulation is stored for the target only (`UPPER_NODES`); for the other parcels the spectra hold the line near the carrier. The demodulation cannot be recomputed after scratch is retired. The raw "
        "spectra, the demodulates and the worker's raw statistics are stored whether or not a rule holds; the rules decide what the report reads.\n"
        "8. The comparison of the stored densities with the archived Welch band powers is a consistency check without a threshold: the two segment lengths weight a modulated signal differently, and a threshold could refuse a valid "
        "record. The density scale is verified by the tone test.\n"
        "9. The fixture's reference for U is an untreated native of this worker on the compressed schedule, not the accepted block-N native. The production path to the block-N natives is covered by the case checks, the worker setup "
        "check and the frozen admission on the real manifest.\n"
        "10. A record refused at the stage check leaves its export and spectral file written. No automatic cleanup or retry is provided.\n"
        "11. Storage, time and memory of a production record of this block are extrapolated or taken from other blocks; none is measured at this state. The admission of a closed production block by `admit_up` has not run, since no "
        "closed block exists; its parts have, on the fixture records and on the real manifest.\n"
        "12. The report script is a pin of the baseline manifest, and the report of an arm phase admits the baseline block again. The script therefore has to stay at its frozen hash from the baseline release to the reports of the arm "
        "phases.\n"
        "13. The cross-check of I_H,upper against Kaiti's algebraic screen (`input_screen.json`) was not done here; the worker uses the pinned value of `local_cycles.json`, which her specification quotes to three decimals.\n")
    open(os.path.join(HERE, "README.md"), "w").write("\n".join(R))


STAGE_FUNCS = ("chunk_tdcs_ret", "replay_chunk", "replay_capture", "install_stage", "uninstall_stage", "stage_arrays", "stage_paths", "stage_problems", "write_stage", "stage_acceptance", "stage_decl", "settling_blocks")
CLOSING = "notes/2026-11-28_klaus_tdcs_closing/closing.json"; WORD = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 14: "fourteen"}


def closing_lines(mv, offsets):
    """Dominant line of the single-parcel replays of the closing-edge reference at the offsets of U and of its arms (both initial conditions and windows)."""
    rows = json.load(open(os.path.join(ROOT, CLOSING)))["rows"]; want = dict(U=mv, U_minus1=mv + offsets["neg100"], U_plus1=mv + offsets["pos100"])
    return {k: [r["line_frequency_hz"] for r in rows if abs(r["d_mv"] - v) < 1e-5] for k, v in want.items()}


def main():
    ck, fx, man, q, rw, wit = J("checks.json"), J("fixture.json"), J("manifest.json"), J("queue.json"), J("report_witness.json"), J("run_witnesses.json"); bound = binding(ck, fx, man, q, rw, wit); src = source_rows()
    now = time.strftime("%B %-d, %Y, %H:%M %Z"); tables(ck, fx, man, q, rw, wit, bound, src); readme(ck, fx, man, q, rw, wit, src, now)
    print("prep_tables.md and README.md written;", len(bound), "binding conditions hold;", ", ".join(f"{r['patch']} +{r['added']} -{r['removed']}" for r in src))


if __name__ == "__main__":
    main()
