"""Generates prep_tables.md, README.md and the saved diffs of this folder from the JSON evidence of the base phase (base/checks.json,
fixture.json, queue.json, manifest.json, report_witness.json, run_witnesses.json) and from the current sources. No simulation code is
imported; every number of the two notes is read from those files.

    ../../manuscript/code/.venv/bin/python prep_build.py
"""
import difflib, hashlib, json, os, subprocess, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..")); B = os.path.join(HERE, "base"); CODE = os.path.join(ROOT, "manuscript", "code", "ping")
NEW = (("r1_tdcsdeep.py", "worker driver: cases, tonic wrapper, retention kernel, stage file and replay, acceptance, checks, fixture"),
       ("r1_tdcsdeep_run.py", "launch entry on the reviewed coordinator, one phase at a time: plan, witness, run"),
       ("r1_tdcsdeep_report.py", "admission of a phase with independent tonic, export, stage and shadow checks; scoring; history comparison; settling"))
FROZEN_SOURCES = {"r1_tdcsdeep.py": "4504818f23a9ca427dae732bc7a32d443cc540b09235897b41dd8fbc7b0a00e4", "r1_tdcsdeep_run.py": "6f7198b3a96541cd009d4a585ba141e6c9745931a18f04622bebf308eafe420a",
                  "r1_tdcsdeep_report.py": "c321532dda29fbb96b5bf2628ae73f02147afeec68e80bbee2182a1755452f87"}   # frozen for Kaiti's review on November 28, 2026, at the tree of commit 4569af6
FREEZE = "The three sources are frozen for Kaiti's review at the tree of commit 4569af6 (November 28, 2026, 16:25 CET)"
MEASURED_LEDGERS = ("notes/2026-11-28_klaus_tdcsext/ledger.json", "notes/2026-11-28_klaus_tdcsbrk/ledger.json")   # the 3000-s records of the same worker form: integration times


def integration_times():
    """Integration seconds of the completed 3000-s records of the measured blocks, from their ledgers."""
    out = []
    for f in MEASURED_LEDGERS:
        out += [r["timings_s"]["integration"] for r in json.load(open(os.path.join(ROOT, f)))["rows"] if r.get("kind") == "job_done" and r.get("timings_s")]
    return out
DIFFS = (("diff_r1_tdcsdeep_run.patch", "r1_tdcsbrk_run.py", "r1_tdcsdeep_run.py"), ("diff_r1_tdcsdeep_report.patch", "r1_tdcsbrk_report.py", "r1_tdcsdeep_report.py"))
ROLE = {"r1_tdcs.py": "accepted driver (bc0c9ba): kernel, record worker, witnesses", "r1_tdcsdose.py": "worker driver of 3b3cfe4: physical gate, archive-based acceptance", "r1_tdcsdose_run.py": "reviewed coordinator: schedule, run_block",
        "r1_tdcsdose_report.py": "admission and scoring of 3b3cfe4", "r1_tdcs_report.py": "record and reference admission, comparison", "r1_tdcsext.py": "worker driver of the extension 0cbd518: not imported",
        "r1_tdcsext_run.py": "launcher of the extension 0cbd518: not imported", "r1_tdcsext_report.py": "report of the extension 0cbd518: not imported",
        "r1_tdcsbrk.py": "worker driver of the bracket 995cf71: not imported; source of the copied export adapter", "r1_tdcsbrk_run.py": "launcher of the bracket 995cf71: base of the saved diff", "r1_tdcsbrk_report.py": "report of the bracket 995cf71: base of the saved diff"}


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
    """A number with a true minus sign."""
    return format(x, fmt).replace("-", "−")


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


def mbs(b):
    return f"{b / 1e6:.1f} MB"


def yes(b):
    return "yes" if b else "no"


def binding(ck, fx, man, q, rw, wit):
    """Every evidence file of base/ against the three frozen sources and against each other; raises on the first mismatch."""
    P = "manuscript/code/ping/"; d, l, r = (FROZEN_SOURCES[k] for k in ("r1_tdcsdeep.py", "r1_tdcsdeep_run.py", "r1_tdcsdeep_report.py")); rows = []
    def need(name, ok):
        rows.append((name, bool(ok)))
        if not ok:
            raise SystemExit(f"evidence does not bind the frozen sources: {name}")
    need("the three source files have the frozen hashes", all(sha(os.path.join(CODE, k)) == v for k, v in FROZEN_SOURCES.items()))
    need("checks.json: passes, on the frozen worker driver, which is among its worker pins", ck["pass_all"] and ck["driver_sha256"] == d == ck["pins"][P + "r1_tdcsdeep.py"])
    need("fixture.json: passes, on the frozen worker driver, with the worker pins of checks.json", fx["pass_all"] and fx["driver_sha256"] == d and fx["pins"] == ck["pins"])
    need("manifest.json: frozen worker driver, launcher and report script, the worker pins of checks.json", man["driver_sha256"] == d and man["launcher_sha256"] == l and man["report_pins"][P + "r1_tdcsdeep_report.py"] == r and man["pins"] == ck["pins"])
    need("queue.json: the hash named by the manifest; the ids of the manifest", sha(os.path.join(B, "queue.json")) == man["queue_sha256"] and [c["id"] for c in q["queue"]] == man["ids"])
    need("initial_vectors.json: the hash named by the manifest", sha(os.path.join(B, man["initial_vectors"]["file"])) == man["initial_vectors"]["sha256"])
    fxh = sorted([w[k]["export"]["sha256"] for w in fx["witnesses"].values() for k in ("D", "D_minus1")] + [w["D"]["stage_inputs"]["sha256"] for w in fx["witnesses"].values()])
    rwh = sorted([x["export_sha256"] for x in rw["fixture_records"]["records"] if x.get("tonic")] + [x["stage_sha256"] for x in rw["fixture_records"]["records"] if x.get("stage_sha256")])
    need("report_witness.json: passes, on the frozen report script, on the exports and stage files of fixture.json, on this manifest and queue",
         rw["status"] == "pass" and rw["script_sha256"] == r and fxh == rwh and rw["manifest_admission"]["manifest_sha256"] == sha(os.path.join(B, "manifest.json")) and rw["manifest_admission"]["queue_sha256"] == man["queue_sha256"])
    need("run_witnesses.json: passes, on the frozen launcher and the reviewed coordinator, with the launch state clean", wit["pass_all"] and wit["launcher_sha256"] == l and wit["launch_state"]["pass_"] and wit["worker_driver_unchanged"]["sha256"] == d)
    return rows


def main():
    ck, fx, man, q, rw, wit = J("checks.json"), J("fixture.json"), J("manifest.json"), J("queue.json"), J("report_witness.json"), J("run_witnesses.json"); bound = binding(ck, fx, man, q, rw, wit)
    C = ck["checks"]; frozen = ck["frozen"]; exp = C["frozen_sources"]["expected"]; T = []; add = T.append; now = time.strftime("%B %-d, %Y, %H:%M %Z"); ICS = ("1402", "1401")
    # saved diffs of the launcher, the report and the driver against the bracket sources, and of the retention kernel against the frozen kernel
    drows = []
    for name, a, b in DIFFS:
        la = open(os.path.join(CODE, a)).read().split("\n"); lb = open(os.path.join(CODE, b)).read().split("\n"); d = list(difflib.unified_diff(la, lb, a, b, lineterm="", n=2))
        open(os.path.join(HERE, name), "w").write("\n".join(d) + "\n"); drows.append((name, a, b, sum(1 for l in d if l.startswith("+") and not l.startswith("+++")), sum(1 for l in d if l.startswith("-") and not l.startswith("---")), sha(os.path.join(HERE, name))))
    open(os.path.join(HERE, "diff_chunk_tdcs_ret.patch"), "w").write("\n".join(C["retention_kernel"]["text"]["diff"]) + "\n")
    add("# PING+ deep tonic state at target 25: preparation tables\n")
    add("Generated by `prep_build.py` from `base/checks.json`, `base/fixture.json`, `base/manifest.json`, `base/queue.json`, `base/run_witnesses.json` and `base/report_witness.json`. Fixture records are compressed 300-s implementation "
        "records (shadow 40 s, ramp 40-60 s, windows [100, 200) s and [200, 300) s); they are evidence on the implementation, not results.\n")
    add(f"{FREEZE}. Every file of `base/` was produced from them. The checks and the fixture bind only the worker driver, which has not changed since commit c486a52 (16:08:08): the fixture is the run that ended at "
        f"{fx['created'][11:19]} and the checks ran at {ck['created'][11:19]}. The plan, the report witness and the run witnesses were produced after the last source change, at {man['created'][11:19]} and after. "
        "`prep_build.py` writes these tables only if each of the following holds:\n"); T.extend(f"- {name}: {yes(ok)}" for name, ok in bound)
    add(f"\nCreated: checks `{ck['created']}`, fixture `{fx['created']}`, manifest `{man['created']}`, run witnesses `{wit['created']}`.\n")
    add("## 1. Sources\n"); add("| File | SHA-256 | State | Role |\n|---|---|---|---|")
    for f, role in NEW:
        add(f"| `{f}` | `{sha(os.path.join(CODE, f))}` | new, frozen for review | {role} |")
    for f, h in exp.items():
        cur = sha(os.path.join(ROOT, f)); add(f"| `{os.path.basename(f)}` | `{cur}` | {'frozen, equal to its reviewed hash' if cur == h == frozen[f] else 'DIFFERS FROM ITS REVIEWED HASH'} | {ROLE[os.path.basename(f)]} |")
    fs = C["frozen_sources"]
    add(f"\nWorker pins: {len(ck['pins'])}, of which {fs['pins_3b3cfe4']} are those of 3b3cfe4 (changed: {len(fs['changed_vs_3b3cfe4'])}; against bc0c9ba: {len(fs['changed_vs_bc0c9ba'])} of {fs['pins_bc0c9ba']} changed) and the added ones are "
        f"{', '.join('`' + a + '`' for a in fs['added_pins'])}. Worker driver of the checks: `{ck['driver_sha256']}`; of the fixture: `{fx['driver_sha256'] if fx else '—'}`; current file: `{sha(os.path.join(CODE, 'r1_tdcsdeep.py'))}`.\n")
    add("Saved unified diffs. The launcher and the report keep the form of the bracket sources. The driver is a new file; of its copied parts, the export adapter is compared with its source in `checks.json` and the retention kernel with the frozen kernel below.\n"); add("| Diff file | Sources | Lines added | Lines removed | SHA-256 |\n|---|---|---:|---:|---|")
    for name, a, b, na, nr, h in drows:
        add(f"| `{name}` | `{a}` → `{b}` | {na} | {nr} | `{h[:16]}…` |")
    vt = C["retention_kernel"]["text"]
    add(f"| `diff_chunk_tdcs_ret.patch` | `r1_tdcs.chunk_tdcs` → `r1_tdcsdeep.chunk_tdcs_ret` | {len(vt['added'])} statements | 0 | `{sha(os.path.join(HERE, 'diff_chunk_tdcs_ret.patch'))[:16]}…` |")
    eb = C["export_adapter_unchanged"]; add(f"\nExport adapter copied from `r1_tdcsbrk.py`: {', '.join(f'`{k}` {yes(v)}' for k, v in eb['functions'].items())} (textually equal to the frozen source).\n")
    # 2
    ti = C["tonic_increment"]; add("## 2. Tonic increment and initial vectors\n"); add("| Quantity | Value |\n|---|---|")
    add(f"| a₃ (s⁻¹), A₃ (mV), J₃ | {ti['a3']:g}, {ti['A3']:g}, {ti['J3']:g} |"); add(f"| Δp = 2a₃/(A₃J₃) (s⁻¹), as the worker computes it | `{ti['dp_repr']}` |"); add(f"| Gain a₃/(A₃J₃) (s⁻¹ per mV) | {ti['gain_per_mv']!r} |")
    add(f"| Target tonic input, native (s⁻¹) | {ti['p_target_native']!r} |"); add(f"| Target tonic input in D (s⁻¹) | {ti['p_target']!r} |"); add(f"| Port term a₃A₃J₃Δp against the translation term 2a₃², relative difference | {sci(ti['port_minus_translation_rel'])} |")
    tf = C["tonic_fixed_state_witness"]
    add(f"| Port derivative of the target at a fixed state: change, expected K a₃A₃J₃Δp, relative error | {tf['port_derivative_change']:.6f}, {tf['expected']:.6f}, {sci(tf['rel_err'])} |")
    add(f"| Every other entry of the right-hand side, rates, delivered deviations, row sums | bitwise those of the production kernel: {yes(tf['every_other_entry_bitwise'] and tf['rates_bitwise'] and tf['delivered_bitwise'] and tf['row_sums_bitwise'])} |\n")
    add("| Case | IC | Arm | SHA-256 of the initial vector used | = case | = accepted native case | = +2.00 mV case of 0cbd518 | = vector the kernel integrated | Initial rates = archived native / +2.00 mV record | Tonic input the kernel integrated | Field at start / plateau (mV) |\n|---|---:|---|---|---|---|---|---|---|---|---|")
    for cid, r in C["plumbing_and_initial_vectors"]["rows"].items():
        add(f"| `{cid[4:20]}…` | {r['ic']} | {r['arm']} | `{r['x0_sha'][:16]}…` | {yes(r['x0_sha'] == r['case_x0_sha'])} | {yes(r['x0_sha'] == r['native_case_x0_sha'])} | {yes(r['x0_sha'] == r['history_case_x0_sha'])} | {yes(r['x0_sha'] == r['kernel_x0_sha'])} | "
            f"{yes(r['initial_rates']['equal_native_archive'])} / {yes(r['initial_rates']['equal_history_record'])} | {r['kernel_par_target']!r} | {r['field_at_start'] + 0.0:g} / {num(r['field_at_plateau'], 'g')} |")
    cv = C["plumbing_and_initial_vectors"]["conventions"]; add("\nConventions of the start, as recorded in `checks.json`:\n"); T.extend(f"- {k.replace('_', ' ')}: {v}" for k, v in cv.items()); add("")
    # 3
    add("## 3. In-process checks\n"); add("| Check | Pass |\n|---|---|"); T.extend(f"| {k.replace('_', ' ')} | {yes(v.get('pass_', v.get('pass')))} |" for k, v in C.items()); add(f"\nAll checks pass: {yes(ck['pass_all'])}.\n")
    rk = C["retention_kernel"]
    add(f"Retention kernel against the frozen kernel, as text: {vt['frozen_body_lines']} body lines in the frozen function, {vt['variant_body_lines']} in the copy; the same signature with one added argument: {yes(vt['signature_ok'])}; "
        f"the same body once the added statements are removed: {yes(vt['body_equal_without_added'])}; each added statement follows the call that fills the row sum: {yes(vt['placement_ok'])}. Added statements:\n")
    T.extend(f"- `{' '.join(a.split())}`" for a in vt["added"]); add("")
    add("| Short run (1 s, four chunks) | Steps | Every stored array, accumulator and final state bitwise, retention on against the frozen kernel | the same, frozen kernel under the wrapper | Retained post-step sum = first-stage sum of the next step, steps that differ | Last row sum × G = archived last incoming input |\n|---|---:|---|---|---:|---|")
    for k, r in rk["runs"].items():
        add(f"| {k.replace('_', ' ')} | {r['steps']} | {yes(r['retention_on']['pass'])} | {yes(r['wrapper_with_frozen_kernel']['pass'])} | {r['post_step_differs_from_next_stage1']} | {yes(r['last_row_sum_is_c_last'])} |")
    add("\n| First step, explicit RK4 through the frozen stage function | Five retained values bitwise | Rates of all parcels after the step bitwise |\n|---|---|---|")
    T.extend(f"| {k.replace('_', ' ')} | {yes(r['bitwise'])} | {yes(r['state_after_step_bitwise'])} |" for k, r in C["stage_oracle_first_step"]["rows"].items())
    add("\n| Self-replay of the target (three segments, twelve chunks) | Steps | Rate at every step | Filtered rate and incoming input at stored samples | State and filter states at chunk ends | Network final state unchanged by retention | Relative change of one stage input detected: one unit in the last place / 10⁻¹² / 10⁻⁹ / 10⁻⁶ | of the tonic input |\n|---|---:|---|---|---|---|---|---|")
    for k, r in C["self_replay_identity"]["rows"].items():
        b = r["bitwise"]; d = r["relative_change_detected"]; o = ("one_ulp", "1e-12", "1e-9", "1e-6")
        add(f"| {k.replace('_', ' ')} | {r['steps']} | {yes(b['raw'])} | {yes(b['r'] and b['c'])} | {yes(b['x_end'] and b['fst_end'] and b['fc_end'])} | {yes(b['network_final'])} | {' / '.join(yes(d[x]['stage_input']) for x in o)} | {' / '.join(yes(d[x]['tonic_input']) for x in o)} |")
    cj = C["conjugacy_witness"]; add("\n## 4. Conjugacy witness and paired shadow identity\n"); add("| Tonic form at the state translated by +2 mV against the field form at +2 mV | Value |\n|---|---|")
    add(f"| Right-hand side, largest absolute difference; scale; relative | {sci(cj['rhs_max_abs'])}; {cj['rhs_scale']:.1f}; {sci(cj['rhs_max_rel'])} |"); add(f"| Rates and delivered deviations at the fixed state, largest difference | {sci(cj['rate_max_abs'])}, {sci(cj['delivered_max_abs'])} |")
    add(f"| After a {cj['trajectory_s']:g}-s plateau trajectory: state (translation removed), largest absolute difference; scale | {sci(cj['state_max_abs'])}; {cj['state_scale']:.1f} |")
    add(f"| Rates of all parcels over the trajectory; target rate; filtered incoming input | {sci(cj['rate_trajectory_max_abs'])}; {sci(cj['target_rate_trajectory_max_abs'])}; {sci(cj['filtered_incoming_max_abs'])} |")
    add(f"| The same trajectory from the untranslated state (the form of the production start), largest rate difference (s⁻¹) | {cj['untranslated_start_rate_max_abs']:.3f} |\n")
    add("| IC | D−1 against D over the first second: every stored array, accumulator and final state | Across the end of the shadow interval: bitwise before it | differs after it, first differing step | State chain equal, links | Chain differs for the native input |\n|---:|---|---|---|---|---|")
    for ic in ICS:
        r = C["paired_shadow_identity"][ic]; add(f"| {ic} | {yes(r['first_second']['pass'])} | {yes(r['before_onset_bitwise'])} | {yes(r['differs_after_onset'])}, step {r['first_differing_step_after_shadow_end']} | {yes(r['chain_equal'])}, {r['chain_links']} | {yes(r['chain_differs_for_native_input'])} |")
    ir = C["independent_reference"]; add(f"\nKaiti's dense reference with the tonic vector ({len(ir['rows'])} rows: two matrices, three onset weights, D and D−1): largest relative difference of the right-hand side {sci(ir['max_rhs_rel'])}; "
                                         f"with the increment passed as her additive input term {sci(max(r['rhs_rel_increment_as_additive_input'] for r in ir['rows']))}.\n")
    cs = C["cases"]; add("## 5. Cases\n"); add("| Case | IC | Arm | Offset (mV) | Keys that differ from the accepted +1.00 mV case of 3b3cfe4 | Beyond the declared keys | Differs from its native beyond the variation keys |\n|---|---:|---|---:|---|---|---|")
    for cid, (ic, arm, u) in zip(cs["ids"], cs["order"]):
        add(f"| `{cid}` | {ic} | {arm} | {u:+.2f} | {', '.join('`' + k + '`' for k in cs['differences_vs_accepted_pol100'][cid])} | {len(cs['beyond_declared'][cid])} | {len(cs['problems_vs_native'][cid])} |")
    add(f"\nIds used elsewhere under `notes/` or the scratch root: {len(cs['unused_elsewhere'])}. Arm cases in this file: {cs['arm_cases']}.\n")
    if fx:
        W = fx["witnesses"]; rows = fx["rows"]; add("## 6. Fixture runs\n"); add(f"`fixture.json` passes: {yes(fx['pass_all'])}. Schedule: shadow to {fx['schedule']['shadow_end']:g} s, ramp to {fx['schedule']['ramp_end']:g} s, {fx['schedule']['t_total']:g} s in all.\n")
        add("| Record | IC | Command | Folder | Status | Wall (s) | Coordinator peak RSS (GB) | Acceptance |\n|---|---:|---|---|---|---:|---:|---|")
        kind = lambda r: ("untreated native" if not r["tonic_declared"] else ("D" if r["arm"] == "native" else "D−1"))
        T.extend(f"| {kind(r)} | {r['ic']} | `{r['cmd']}` | `{r['dir']}` | {r.get('status')} | {(r.get('wall_s') or 0):.1f} | {r['rss_monitor_max_gb']:.2f} | {'passed' if r['acceptance']['ok'] else 'refused'} ({r['acceptance']['by'].split(' ')[0]}) |" for r in rows)
        add("\n| Phase | Jobs | Workers | Largest concurrency | Combined peak RSS (GB) | Lowest memory level | Stopped |\n|---|---:|---:|---:|---:|---:|---|")
        T.extend(f"| {p['phase']} | {len(p['jobs'])} | {p['workers']} | {p['max_concurrent']} | {p['sum_rss_peak_gb']:.1f} | {p['memory_level_min']:.0f} | {'no' if p['stop'] is None else 'yes'} |" for p in fx["phases"])
        add("\n| IC | State | Archived arrays | Equal to the replay through the plain worker | Differ | Only in one | Export bound to its archive | Wall with adapters / plain (s) | Worker peak RSS with adapters / plain (GB) |\n|---:|---|---:|---:|---:|---:|---|---|---|")
        for ic in ICS:
            for lab in ("D", "D_minus1"):
                w = W[ic][lab]; a = w["adapters_on_off"]; c = w["cost"]
                add(f"| {ic} | {lab.replace('_minus', '−')} | {a['arrays']} | {a['same']} | {len(a['differ'])} | {len(a['only_production']) + len(a['only_tdcs'])} | {yes(w['export']['bound_archive'])} | {c['wall_s']['with_adapters']:.1f} / {c['wall_s']['plain']:.1f} | "
                    f"{c['worker_peak_rss_gb']['with_adapters']:.2f} / {c['worker_peak_rss_gb']['plain']:.2f} |")
        add("\n| IC | Stage file (bytes) | Steps | Chunks | Written (s) | Checked with replay (s) | Held in memory during the run (bytes) | Extrapolated to 3000 s (bytes) | Self-replay bitwise: rate, filtered rate, filtered input, chunk-end state, filter states | Final state and initial rate equal the archive | Window rate statistics bitwise | Mean delivered input, largest relative deviation |\n|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|")
        for ic in ICS:
            s = W[ic]["D"]["stage_inputs"]; k = s["checks"]; b = k["replay_bitwise"]
            add(f"| {ic} | {s['bytes']} | {k['steps']} | {k['chunks']} | {s['cost']['write_s']:.3f} | {s['cost']['check_s']:.2f} | {s['cost']['capture_bytes']} | {s['extrapolated_bytes_3000_s']:.0f} | {yes(all(b[x] for x in ('raw', 'r', 'c', 'x_end', 'fst_end', 'fc_end')))} | "
                f"{yes(all(k['archive_bitwise'].values()))} | {yes(all(k['rate_window_bitwise']))} | {sci(k['delivered_mean_max_rel_dev'])} |")
        add("\n| IC | Tonic input, native (s⁻¹) | Increment (s⁻¹) | Tonic input the kernel integrated, D | D−1 | Shadow chain of D−1 equal to that of D, links | Archived onset diagnostics bitwise through the shadow interval, segments | Records differ after it |\n|---:|---|---|---|---|---|---|---|")
        for ic in ICS:
            t = W[ic]["tonic_input"]; p = W[ic]["paired_shadow_identity"]; a = p["archives"]
            add(f"| {ic} | {t['target_native']!r} | {t['dp_per_s']!r} | {t['kernel_D']!r} | {t['kernel_D_minus1']!r} | {yes(p['chain_equal'])}, {p['links']} | {yes(all(a[x] for x in ('onset_t', 'onset_rate_mean', 'onset_env_mean', 'onset_neg', 'onset_stage_neg')))}, {a['segments']} | {yes(a['differs_after_onset'])} |")
        fo = fx["forced_stage_failure"]
        add(f"\nForced stage-input failure (one retained stage input of the IC-1402 baseline altered by one part in 10⁶): status `{fo['status']}`; scratch kept: {yes(bool(fo['scratch_kept_on_disk']))}; archive kept: {yes(fo['archive_kept'])}; "
            f"retention log written: {yes(fo['retention_file'])}; stage file written: {yes(fo['stage_file_written'])}; rejected file kept: {yes(fo['rejected_file_kept'])}; runner row `{fo['runner_row']}`; physical gate alone on that archive: "
            f"{'passes' if fo['physical_gate_alone'] == [] else fo['physical_gate_alone']}; witness passes: {yes(fo['pass_'])}. Error: `{str(fo['error'])[:260]}`.\n")
        add("## 7. Fixture regime of the target and settling\n")
        add("Each entry is window 1 / window 2 of the 300-s fixture record. D is compared with the untreated native of the same worker, D−1 with D. The fixture windows begin 40 s after the ramp ends and 100 s after the start of D, against 400 s and 1000 s in production.\n")
        add("| Quantity of the target | IC 1402, D | IC 1402, D−1 | IC 1401, D | IC 1401, D−1 |\n|---|---|---|---|---|"); P2 = lambda v, fmt=".3f": " / ".join(format(x, fmt) for x in v)
        G = lambda f: " | ".join(f(W[ic][lab]["regime"]) for ic in ICS for lab in ("D", "D_minus1"))
        add(f"| Mean rate (s⁻¹) | {G(lambda r: P2(r['target_mean_rate']))} |"); add(f"| Mean rate of the reference (s⁻¹) | {G(lambda r: P2(r['reference_mean_rate']))} |"); add(f"| Rate RMS (s⁻¹) | {G(lambda r: P2(r['target_rate_rms']))} |")
        add(f"| Rate RMS of the reference (s⁻¹) | {G(lambda r: P2(r['reference_rate_rms']))} |"); add(f"| Rate range (s⁻¹) | {G(lambda r: ' / '.join(f'{a:.3f}–{b:.3f}' for a, b in r['target_rate_min_max']))} |")
        add(f"| All parcels inside the sigmoid range 0–5 s⁻¹; largest rate | {G(lambda r: yes(r['rates_all_nodes']['inside_sigmoid_range']) + '; ' + format(r['rates_all_nodes']['pyramidal_max'], '.3f'))} |")
        add(f"| Demodulated carrier (Hz) | {G(lambda r: P2(r['car_f']))} |"); add(f"| Carrier of the reference (Hz) | {G(lambda r: P2(r['reference_car_f']))} |"); add(f"| Carrier assessed (status 0) / flagged reliable | {G(lambda r: ' / '.join(yes(s == 0 and bool(q)) for s, q in zip(r['car_f_status'], r['car_rel'])))} |")
        add(f"| Mean envelope (s⁻¹) | {G(lambda r: P2(r['car_amp']))} |"); add(f"| Modulation depth of the envelope (%) | {G(lambda r: P2([100 * x for x in r['car_amp_cv']], '.1f'))} |"); add(f"| Phase slips | {G(lambda r: P2(r['car_slips'], '.0f'))} |")
        add(f"| 25–60 Hz rate power over the reference, statistic of the frozen screen (`fast_bandpow`) | {G(lambda r: P2(r['screen_ratio_25_60'], '.2f'))} |"); add(f"| That statistic inside the frozen bounds [0.1, 10] | {G(lambda r: ' / '.join(yes(x) for x in r['screen_ratio_inside_frozen_bounds']))} |")
        add(f"| 25–60 Hz rate power over the reference, Hann periodogram of the window (`tgt_spec`; not the screen) | {G(lambda r: P2(r['window_periodogram_25_60_ratio'], '.2f'))} |")
        add(f"| Welch ridge of the raw rate (Hz) | {G(lambda r: P2(r['ridge_f']))} |"); add(f"| Ridge inside the 37.8–43.8 Hz passband; smallest margin (Hz) | {G(lambda r: yes(r['demodulation_passband']['target_carrier_inside']) + '; ' + format(r['demodulation_passband']['margin_hz'], '.2f'))} |")
        add(f"| Crossing estimator assessed (status 0) | {G(lambda r: ' / '.join(yes(s == 0) for s in r['crossing_carrier_status']))} |"); add(f"| Mean drive X̄, windows and normalization interval (s⁻¹) | {G(lambda r: P2(r['mean_drive'], '.2f'))} |")
        add(f"| Mean drive of the reference (s⁻¹) | {G(lambda r: P2(r['reference_mean_drive'], '.2f'))} |"); add(f"| Mean delivered input p + C̄ (s⁻¹) | {G(lambda r: P2(r['delivered_mean'], '.2f'))} |"); add(f"| Mean delivered input of the reference (s⁻¹) | {G(lambda r: P2(r['reference_delivered_mean'], '.2f'))} |")
        add(f"| Own mean-drive normalization; fixed normalization of the archive (s⁻¹) | {G(lambda r: format(r['bold_mu_target'], '.2f') + '; ' + format(r['cn_mu_target'], '.2f'))} |")
        add(f"| Physical parcels; negative delivered-rate samples | {' | '.join(str(W[ic][lab]['physical_ok_nodes']) + ' of 82; ' + str(W[ic][lab]['negative_delivered_rate_samples']['total']) for ic in ICS for lab in ('D', 'D_minus1'))} |")
        add("\nSettling of the fixture baselines: block means of the target's raw rate and incoming input from the retained stage inputs, over the whole record.\n")
        for ic in ICS:
            s = W[ic]["D"]["stage_inputs"]["settling"]; add(f"IC {ic}, {s['block_s']:g}-s blocks ending at the listed times:\n"); add("| Block end (s) | " + " | ".join(f"{x:g}" for x in s["t_end"]) + " |\n|---|" + "---:|" * len(s["t_end"]))
            add("| Target rate, mean (s⁻¹) | " + " | ".join(f"{x:.3f}" for x in s["rate_mean"]) + " |"); add("| Target rate, SD (s⁻¹) | " + " | ".join(f"{x:.3f}" for x in s["rate_sd"]) + " |")
            add("| Incoming input, mean (s⁻¹) | " + " | ".join(f"{x:.2f}" for x in s["incoming_mean"]) + " |"); add("| Incoming input, SD (s⁻¹) | " + " | ".join(f"{x:.2f}" for x in s["incoming_sd"]) + " |\n")
        add("All-parcel mean filtered rate per 10-s segment (archived onset diagnostics), first and last six segments:\n"); add("| IC | State | First six segments (s⁻¹) | Last six segments (s⁻¹) |\n|---:|---|---|---|")
        for ic in ICS:
            for lab in ("D", "D_minus1"):
                o = W[ic][lab]["regime"]["onset"]["all_parcel_rate_mean"]; add(f"| {ic} | {lab.replace('_minus', '−')} | {', '.join(f'{x:.4f}' for x in o[:6])} | {', '.join(f'{x:.4f}' for x in o[-6:])} |")
        add("")
    if rw:
        add("## 8. Report witnesses\n"); fr = rw["fixture_records"]; ma = rw["manifest_admission"]
        add(f"`report_witness.json`: status `{rw['status']}`, phase `{rw['phase']}`, script `{rw['script_sha256']}`. Frozen admission rules under this script's assignments: {len(rw['frozen_admission_rules']['refusal_witnesses'])} refusals. "
            f"Functions kept from `r1_tdcsbrk_report.py`, textually equal to that source: {', '.join(f'`{k}` {yes(v)}' for k, v in rw['kept_functions']['textually_equal'].items())}.\n")
        if fr.get("status") == "pass":
            add("| Fixture record | IC | Frozen record admission and physical check | Tonic admission | Export admitted, largest relative deviation of the all-parcel statistics | Stage file admitted: chunks replayed in plain Python, all bitwise | Mean delivered input / exported mean incoming, relative deviations | Shadow admission |\n|---|---:|---|---|---|---|---|---|")
            for r in fr["records"]:
                st = r.get("stage_admission"); ex_ = max((v for k, v in (r.get("export_max_dev") or {}).items() if k != "car_slips"), default=None)
                add(f"| {r['kind'].replace('_minus', '−').replace('_', ' ')} | {r['ic']} | {yes(r['frozen_record_admission'] and r['frozen_physical_check'])} | {'yes' if r.get('tonic_admission') else '—'} | {sci(ex_) if ex_ is not None else '—'} | "
                    f"{(str(st['independent_chunk_replay']['chunks']) + ' (' + str(st['independent_chunk_replay']['steps']) + ' steps), ' + yes(st['independent_chunk_replay']['all_bitwise'])) if st else '—'} | {(sci(st['delivered_mean_max_rel_dev']) + ' / ' + sci(st['exported_mean_incoming_rel_dev'])) if st else '—'} | {'yes' if r.get('shadow_admission') else '—'} |")
            it = integration_times(); fint = {str(r["ic"]): r["timings_s"]["integration"] for r in rows if r["cmd"] == "record_fixture" and r["arm"] == "native"}
            add("\nWhole-record replay of the baselines in plain Python: a cost of the report, after the block, and separate from the worker's integration.\n")
            add("| IC | Chunks | Steps | All chunk-end states bitwise | Replay (s) | Extrapolated to 3000 chunks, 12,000,000 steps (s) | Worker integration of the same fixture record (s) |\n|---:|---:|---:|---|---:|---:|---:|")
            for r in fr["records"]:
                if r.get("stage_admission"):
                    x = r["stage_admission"]["independent_chunk_replay"]; add(f"| {r['ic']} | {x['chunks']} | {x['steps']:,} | {yes(x['all_bitwise'] and x['whole_record'])} | {x['seconds']:.2f} | {x['seconds'] * 12_000_000 / x['steps']:.0f} | {fint[str(r['ic'])]:.1f} |")
            add(f"\nThe extrapolation is linear in the number of steps and is not a measurement. Worker integration of the {len(it)} completed 3000-s records of the measured blocks: {rng(it, '.0f')} s.")
            ss = fr["scratch_streams"]
            add(f"\nScratch streams of the records with adapters against those of their replays through the plain worker, by the SHA-256 that each worker recorded before retirement: {sum(v['equal_with_and_without_adapters'] for v in ss.values())} of {len(ss)} records equal, "
                f"streams {', '.join('`' + x.replace('.dat', '') + '`' for x in next(iter(ss.values()))['streams'])}, {next(iter(ss.values()))['bytes'] / 1e9:.2f} GB per record.")
            add("\nFrozen scorer on the fixture records (implementation values, window 1 / window 2):\n"); add("| State | IC | Reference | BOLD fluctuation power in 0.01–0.1 Hz, mean-drive normalization of the reference, log ratio | Neural rate ISO power, log ratio | Mean rate change (%) | 25–60 Hz power ratio | Screen | Delivered-input identity without / with the tonic term, largest absolute residual (s⁻¹) |\n|---|---:|---|---|---|---|---|---|---|")
            f2 = lambda v, fmt="+.3f": " / ".join("—" if x is None else format(x, fmt) for x in v)
            for s in fr["frozen_scorer_on_fixture"]:
                di = s["delivered_input"]
                add(f"| {s['kind'].replace('_minus', '−')} | {s['ic']} | {s['reference'].replace('_', ' ')} | {f2(s['bold_fixed_iso_log_ratio'])} | {f2(s['rate_iso_log_ratio'])} | {f2([100 * x for x in s['target_mean_rel']], '+.2f')} | {f2(s['target_gamma_ratio'], '.2f')} | "
                    f"{' / '.join('screened' if x else 'clear' for x in s['regime_review_screen'])} | {' / '.join(sci(x['identity_without_tonic_term_max_abs']) for x in di)}; {' / '.join(sci(x['identity_with_tonic_term_max_abs']) for x in di)} |")
            add("\nProduction report path (`build_report`, `markdown_report`, without the history comparison) on the admitted fixture records:\n"); add("| Phase | Records | Entry of the frozen dose summary | Regime-review screen per IC, window 1 / window 2 | Equal-IC means formed | withheld |\n|---|---:|---|---|---:|---:|")
            for ph, v in fr["report_path_on_fixture"].items():
                add(f"| {ph} | {len(v['records'])} | `{v['dose_entry']}` | {'; '.join('IC ' + ic + ': ' + ' / '.join('screened' if x else 'clear' for x in sc_['windows']) for ic, sc_ in v['regime_screens'].items())} | "
                    f"{sum(x is not None for x in v['equal_ic_mean'].values())} | {len(v['equal_ic_mean_withheld'])} |")
            add(f"\nRefusals of this script's own checks on altered copies ({len(fr['refusals'])}):\n"); T.extend(f"- {k.replace('_', ' ')}: `{v}`" for k, v in fr["refusals"].items()); add("")
        if ma.get("status") == "pass":
            add(f"Frozen admission on the real manifest and queue with a ledger of the launcher's shape: first refusals `{ma['first_refusals'][0]}`, then `{ma['first_refusals'][1]}`; manifest `{ma['manifest_sha256']}`, queue `{ma['queue_sha256']}`.\n")
        add("History comparison on the accepted ramped +2.00 mV records of 0cbd518 (rule test; values of accepted records). The mean-gain ratio is a descriptive consistency check, the window-mean fixed-normalization BOLD over the "
            "normalized mean-drive offset; equal ratios bound neither a residual transient nor contamination of the 0.01–0.1 Hz band.\n")
        add("| IC | Record against itself null | BOLD fluctuation power in 0.01–0.1 Hz, native mean-drive normalization, log ratio to the native, window 1 / window 2 | Mean-gain ratio, window 1 / window 2 | Relative spread |\n|---:|---|---|---|---|")
        for ic in ICS:
            h = rw["history_comparison"]["records"][ic]; add(f"| {ic} | {yes(h['self_comparison_null'])} | {' / '.join(format(x, '+.3f') for x in h['bold_native_normalization_log_ratio_ramped_over_native'])} | {' / '.join(format(x, '.6f') for x in h['observation_transient_ratios'][::2])} | {sci(h['observation_transient_relative_spread'])} |")
        add("")
    if wit:
        add("## 9. Run witnesses\n"); gate = [k for k, v in wit.items() if isinstance(v, dict) and "pass_" in v]; aw = wit["acceptance_and_identity"]
        add(f"`run_witnesses.json`: all pass: {yes(wit['pass_all'])}; launcher `{wit['launcher_sha256']}`, coordinator `{wit['coordinator_sha256']}`.\n"); add("| Launch-gate witness | Pass |\n|---|---|"); T.extend(f"| {k.replace('_', ' ')} | {yes(wit[k]['pass_'])} |" for k in gate)
        add(f"\nCoordinator witnesses of `r1_tdcsdose`, run unchanged on the reviewed coordinator: {sum(v['pass_'] for v in wit['coordinator_17'].values())} of {len(wit['coordinator_17'])} pass; gate and failure witnesses of `r1_tdcsdose_run`: "
            f"{sum(v['pass_'] for v in wit['gate_and_failure'].values())} of {len(wit['gate_and_failure'])} pass.\n")
        add("| Fixture record | State | Saved record accepted | Altered variants refused | Identity and cross-check variants refused | Refused by the content rule named for it |\n|---|---|---|---:|---:|---|")
        T.extend(f"| `{k[4:20]}…{k[-17:-9]}` | {v['state'].replace('_minus', '−')} | {yes(v['saved_accepted'])} | {sum(x['refused'] for x in v['refusals'].values())} of {len(v['refusals'])} | {sum(x['refused'] for x in v['identity_refusals'].values())} of {len(v['identity_refusals'])} | {yes(all(v['refused_by_content'].values()))} |" for k, v in aw.items())
        add("")
    if man:
        add("## 10. Queue and manifest of the base phase\n"); add("| Record | IC | Arm | Offset (mV) | Reference |\n|---|---:|---|---:|---|")
        T.extend(f"| `{c['id']}` | {c['ic']} | {c['filter']['arm']} | {c['field']['u_mv']:+.2f} | `{c['native_reference']['id']}` |" for c in q["queue"])
        mc = man["measured_costs"]; sc = man.get("stage_input_cost")
        add(f"\nQueue SHA-256 `{man['queue_sha256']}`; manifest SHA-256 `{sha(os.path.join(B, 'manifest.json'))}`; launcher `{man['launcher_sha256']}`; block `{man['block']}`, phase `{man['phase']}`.\n")
        iv = man["initial_vectors"]; cur = sha(os.path.join(B, iv["file"]))
        add(f"Initial vectors of the queued records: `base/{iv['file']}`, SHA-256 `{cur}` ({'equal to' if cur == iv['sha256'] else 'DIFFERS FROM'} the manifest); SHA-256 of the vectors "
            f"{', '.join(f'IC {k} `{v[:16]}…`' for k, v in iv['sha256_of_vectors'].items())}; all equal to the case hashes: {yes(iv['all_equal_case_hashes'])}.\n")
        add(f"Measured costs of {len(mc)} completed 3000-s records of the same worker form: wall {rng([r['wall_s'] for r in mc], '.0f')} s, coordinator peak RSS {rng([r['rss_monitor_max_gb'] for r in mc], '.1f')} GB per worker. "
            f"Free disk required per running record {man['disk']['free_gb_required_per_record']:.0f} GB; free at plan {man['disk']['free_gb_at_plan']:.0f} GB. Shared deadline {man['estimate']['block_ceiling_s']:.0f} s.\n")
        if sc:
            add("| IC | Fixture stage file (bytes) | Written (s) | Checked (s) | Extrapolated to 3000 s: bytes | written (s) | checked (s) | held in memory (bytes) |\n|---:|---:|---:|---:|---:|---:|---:|---:|")
            T.extend(f"| {r['ic']} | {r['bytes']} | {r['write_s']:.3f} | {r['check_s']:.2f} | {r['extrapolated_3000_s']['bytes']:.0f} | {r['extrapolated_3000_s']['write_s']:.1f} | {r['extrapolated_3000_s']['check_s']:.1f} | {r['extrapolated_3000_s']['capture_bytes']:.0f} |" for r in sc["rows"])
            add(f"\n{sc['rule'].capitalize()}.\n")
        add(f"Launch command, after Kaiti's release: `{man['launch']}`.\n")
    open(os.path.join(HERE, "prep_tables.md"), "w").write("\n".join(T) + "\n")
    return dict(ck=ck, fx=fx, man=man, q=q, rw=rw, wit=wit, drows=drows, now=now, bound=bound)


def readme(d):
    ck, fx, man, q, rw, wit = d["ck"], d["fx"], d["man"], d["q"], d["rw"], d["wit"]; C = ck["checks"]; W = fx["witnesses"]; ICS = ("1402", "1401"); R = []; add = R.append
    ti = C["tonic_increment"]; tf = C["tonic_fixed_state_witness"]; cj = C["conjugacy_witness"]; ir = C["independent_reference"]; pl = C["plumbing_and_initial_vectors"]["rows"]; vt = C["retention_kernel"]["text"]
    x0 = {str(r["ic"]): r["x0_sha"] for r in pl.values()}; rows = fx["rows"]; good = [r for r in rows if r["dir"] != "forced"]; S = {ic: W[ic]["D"]["stage_inputs"] for ic in ICS}
    det = [r["relative_change_detected"] for r in C["self_replay_identity"]["rows"].values()]; n_arr = sorted({W[ic][lab]["adapters_on_off"]["arrays"] for ic in ICS for lab in ("D", "D_minus1")})
    ext = lambda key: [S[ic]["cost"][key] for ic in ICS]; k10 = 12_000_000 / S["1402"]["checks"]["steps"]; mb = lambda b: f"{b / 1e6:.0f}"
    wa = [W[ic][lab]["cost"]["wall_s"]["with_adapters"] for ic in ICS for lab in ("D", "D_minus1")]; wp = [W[ic][lab]["cost"]["wall_s"]["plain"] for ic in ICS for lab in ("D", "D_minus1")]
    ra = [W[ic][lab]["cost"]["worker_peak_rss_gb"]["with_adapters"] for ic in ICS for lab in ("D", "D_minus1")]; rp = [W[ic][lab]["cost"]["worker_peak_rss_gb"]["plain"] for ic in ICS for lab in ("D", "D_minus1")]
    wD = [W[ic]["D"]["cost"]["wall_s"]["with_adapters"] for ic in ICS]; wDp = [W[ic]["D"]["cost"]["wall_s"]["plain"] for ic in ICS]; mc = man["measured_costs"]; sc = man["stage_input_cost"]["rows"]
    links = sorted({W[ic]["paired_shadow_identity"]["links"] for ic in ICS}); segs = sorted({W[ic]["paired_shadow_identity"]["archives"]["segments"] for ic in ICS}); fr = rw["fixture_records"]; hist = rw["history_comparison"]["records"]
    di = [x for s_ in fr["frozen_scorer_on_fixture"] if s_["kind"] == "D" for x in s_["delivered_input"]]; ddev = max(S[ic]["checks"]["delivered_mean_max_rel_dev"] for ic in ICS); aw = wit["acceptance_and_identity"]
    rsec = [r["stage_admission"]["independent_chunk_replay"]["seconds"] for r in fr["records"] if r.get("stage_admission")]; itp = integration_times()
    fint = [r["timings_s"]["integration"] for r in rows if r["cmd"] == "record_fixture" and r["arm"] == "native"]
    nchunk = sorted({r["stage_admission"]["independent_chunk_replay"]["chunks"] for r in fr["records"] if r.get("stage_admission")}); P2 = lambda v, fmt=".3f": " / ".join(format(x, fmt) for x in v)
    G = lambda f: " | ".join(f(W[ic][lab]["regime"]) for ic in ICS for lab in ("D", "D_minus1")); fo = fx["forced_stage_failure"]
    add("# PING+ deep tonic state at target 25: the baseline phase prepared for release review\n")
    add(f"Klaus, {d['now']}. Specification: Kaiti's `notes/2026-11-28_kaiti_tdcs_state/replay_and_next_stage_review.md` (5c03e19 and its addendum cf0f071), `REPLAY_PROTOCOL.md`, `plateau_reuse_review.md`, "
        "`notes/2026-11-28_kaiti_tdcs_mechanism/expanded_kernel_review.md`, and items 3 and 4 of her handoff of 14:42 CET, quoted at the end.\n")
    assert not os.path.exists(os.path.join(B, "ledger.json")) and not os.path.exists(os.path.join(HERE, "arm")) and not os.path.exists(os.path.join(CODE, "cache_noise_ensemble", "r1_scratch", "fit_tdcsdeep"))
    add("Status: prepared, not released. No production record has been run; the baseline folder holds no ledger, the arm folder does not exist, and the production scratch root `r1_scratch/fit_tdcsdeep` does not exist. Every table of evidence is in `prep_tables.md`, "
        "which `prep_build.py` generates from the JSON files of `base/`; the section numbers below refer to it, and the numbers of this note are filled in from the same files.\n")
    add(f"{FREEZE}, at the three hashes of the table below. Checks, fixture, queue, manifest, initial vectors, report witness and run witnesses of `base/` were all produced from these three files. The checks ({ck['created'][11:19]}) and "
        f"the fixture (the run that ended at {fx['created'][11:19]}) bind only the worker driver, which has not changed since commit c486a52 of 16:08:08; the plan, the report witness and the run witnesses were produced after the last "
        "source change. `prep_build.py` writes this note only if every one of them names these hashes and they name one another (the list at the head of `prep_tables.md`).\n")
    add("## The comparison is four records in two phases\n")
    add("D is the state in which the tonic input of parcel 25 (left rostral middle frontal cortex) is raised by Δp from the first step. D−1 is the same state with an offset of −1.00 mV inside the target's pyramidal sigmoid, applied with the "
        "standard onset: no field to 400 s, cosine ramp from 400 to 600 s. Each is run from the initial conditions 1402 and 1401 under the protocol of 0cbd518: α = 1, β/β_H = −1.5, G = 324.01, step 0.25 ms, T = 3000 s, retained interval "
        "600–3000 s, scoring windows [1000, 2000) s and [2000, 3000) s, all-parcel export, every guard of the reviewed coordinator.\n")
    add("The baseline phase holds the two D records, each referenced to the block-N native of its initial condition. The arm phase holds the two D−1 records, each referenced to the accepted D baseline of its initial condition. The phases "
        "are separate blocks with separate releases because the frozen admission binds a record to its reference by hash: the archive hash of a baseline enters the case of its arm, therefore the queue hash that the release pins, and "
        "the worker pins of the arm phase. A baseline that does not yet exist cannot be named in a queue. The reference of a phase is also what the frozen scorer compares with and what fixes the mean-drive normalization, so D is scored "
        "against the record without tonic state under the original native mean drive, and D−1 against D under the mean drive of D. Between the two releases lies the assessment of how far D has settled by 400 s, where the ramp of D−1 begins.\n")
    add("This note prepares the baseline phase. The arm phase is implemented and has run on the fixture through the full worker, the acceptance and the report checks; its checks, fixture, queue, manifest and witnesses are bound to the "
        "hashes of the baselines and are produced by the commands listed below once the baseline block is accepted.\n")
    add("## Three new sources; eleven files stay frozen\n")
    add("| New file | SHA-256 (frozen) | Role |\n|---|---|---|"); R.extend(f"| `{f}` | `{FROZEN_SOURCES[f]}` | {role} |" for f, role in NEW)
    add(f"\nThe eleven frozen files are at their reviewed hashes (section 1): the accepted driver, the three sources of 3b3cfe4 and `r1_tdcs_report.py`, the three sources of the extension and the three of the bracket. The worker imports "
        f"`r1_tdcs.py` and `r1_tdcsdose.py` and changes them only by assignment at run time. The worker pins number {len(ck['pins'])}: the {C['frozen_sources']['pins_3b3cfe4']} of 3b3cfe4, unchanged, plus the new worker driver. "
        "The export adapter is copied from `r1_tdcsbrk.py`, and `checks.json` records that its five functions equal that source as text. The launcher and the report keep the form of the bracket sources; their unified diffs against "
        "those sources and the diff of the retention kernel against the frozen kernel are saved in this folder.\n")
    add("The script entry of the worker driver delegates to the imported module. A kernel compiled in this file is cached under the module's name, and a process that ran the file as a script could otherwise import a second copy of "
        "the module while the chunk kernel was wrapped; with the delegation the kernels and their cache have one identity in workers, launcher and checks.\n")
    add("## The tonic increment is computed from the kernel constants\n")
    add(f"Δp = 2a₃/(A₃J₃) with a₃ = {ti['a3']:g} s⁻¹, A₃ = {ti['A3']:g} mV and J₃ = {ti['J3']:g}, the constants of the kernel's third synapse (`sampler_nb._a1[2]`, `_A1[2]`, `_C1[2]`), gives {ti['dp_repr']} s⁻¹; the sources contain no typed "
        f"decimal for it. The target's tonic input goes from {ti['p_target_native']!r} to {ti['p_target']!r} s⁻¹, and every other entry of the tonic vector and the coupling compensation mean are unchanged. The case declares the state under "
        "the key `field.tonic`; the worker recomputes the increment and refuses a case that declares another value. The hashes of the case (`x0_sha`, `chart_sha`, `p_sha`) stay those of the accepted native case, against which the worker "
        "verifies the native input before it adds the increment. The frozen worker receives one tonic vector for the dynamics and for the observation X = 270 r_f + p + C_f, so the mean drive of the target contains the increment. No "
        "module global of a frozen file carries the tonic state, and the target is the accepted constant 25, never assigned.\n")
    add(f"At a fixed state the increment changes one entry of the right-hand side, the port derivative of the target, by K a₃A₃J₃ Δp (relative error {sci(tf['rel_err'])}); every other entry, the rates, the delivered deviations and the "
        f"row sums are bitwise those of the production kernel (section 2). Kaiti's dense reference reproduces the right-hand side with the tonic vector to {sci(ir['max_rhs_rel'])} in relative terms, also when the increment is passed "
        "as her additive input term (section 4).\n")
    add(f"What the kernel integrated is recorded at the kernel boundary. At its first call the wrapper of the chunk kernel reads the target's entry of the tonic vector, the field and the SHA-256 of the full neural state; the worker "
        "does not retire scratch unless these equal the declared tonic input, the field of the case and the accepted initial vector, and the runner and the report check the same values again. On a baseline the archive gives a check "
        f"that does not pass through that record: in each window the mean delivered input of the kernel's own accumulator equals the tonic input plus the mean retained post-step input, to {sci(ddev)} in relative terms on the fixture.\n")
    add("## Both D records start from the unchanged accepted initial vector\n")
    add(f"The initial vectors are those of `r1_stage3.initial_state` for 1402 and 1401, 82 × 10, with SHA-256 `{x0['1402'][:16]}…` and `{x0['1401'][:16]}…`. Each equals the `x0_sha` of the case, of the accepted native case and of the +2.00 mV "
        "case of 0cbd518, and the hash of the state the kernel integrated at step 0; the initial rates S(x₀ + x₂ + x₄) of all parcels equal the archived `filter_init` of the accepted native record and of the ramped +2.00 mV record "
        "(section 2). The full vectors of the two queued records are written to `base/initial_vectors.json` at planning, through the frozen worker setup, and the manifest holds the hash of that file. No start is translated. The rate filter of every parcel starts at the steady state of its initial rate and the incoming-input filter at the steady state of G W (r(0) − m); the tonic vector is not filtered; the "
        "target cascade has no state in these arms; the modal projection keeps the chart of the native input and is a labeled diagnostic under the tonic state.\n")
    add("## The tonic and the field form agree at a translated state\n")
    add(f"Translated states appear only in the conjugacy witness. At a fixed state whose input-synapse potential of the target is raised by 2 mV, the right-hand side of the tonic form differs from that of the field form at +2.00 mV by "
        f"{sci(cj['rhs_max_rel'])} in relative terms and the rates are identical. After a 1-s plateau trajectory from that state the two forms differ by at most {sci(cj['state_max_abs'])} in state, on a scale of {cj['state_scale']:.0f}, and "
        f"by {sci(cj['rate_trajectory_max_abs'])} s⁻¹ in the rates. From the untranslated state, which is the form of the production start, the same trajectory differs from the field form by {cj['untranslated_start_rate_max_abs']:.2f} s⁻¹ "
        "in rate: D is not a translated copy of a field history (section 4). The witness is a tolerance and not a bitwise identity, because the two forms add the same terms in another order.\n")
    add("## D−1 is bitwise D through the shadow interval\n")
    add("In process, from both initial vectors, D−1 equals D in every stored array, accumulator and final state over the first second of the record, and in a run across 400 s the two agree bitwise up to the last shadow step and differ "
        "from the first step of the ramp (section 4). In production the identity is checked on the whole shadow interval. The wrapper forms a SHA-256 chain over the neural state and both observation filter states of all parcels at the "
        "initial state and at every chunk end up to 400 s; the result of an arm must carry the chain of its baseline, and the archived per-segment onset diagnostics of the two records must agree bitwise through 400 s and differ "
        f"after it. Both checks ran on the fixture arms: the chains are equal over {links[0]} links at the fixture's 40-s shadow, and the diagnostics agree over its {segs[0]} shadow segments (section 6).\n")
    add("## The target's stage inputs are retained by a copy of the chunk kernel with five added statements\n")
    add("The stage inputs exist only inside the compiled chunk kernel, so the baseline worker calls `chunk_tdcs_ret`, a copy of `r1_tdcs.chunk_tdcs` in the new driver. The copy has one added argument and five added statements, which "
        "store the kernel's own row sum v[target] after each of the four RK4 stages and after the post-step coupling: the unscaled structural row sum of `REPLAY_PROTOCOL.md`, in the kernel's operation order, for every 0.25-ms step from "
        "t = 0, onset included. The frozen kernel stays the reference and no frozen file is touched: in the worker process `r1_tdcs.chunk_tdcs` is replaced at run time by a wrapper that calls the copy on a baseline and the frozen kernel "
        "on an arm. The stage file also holds the row sum at the initial state, the initial state and filter states of the target, its state at every chunk end, the tonic input, the field and the kernel constants.\n")
    add(f"That the copy changes no neural output is shown at three levels (sections 3 and 6). As text, its body equals the {vt['frozen_body_lines']} lines of the frozen body once the five statements are removed, and each statement follows "
        "the call that fills the row sum. In process, four short runs give every stored array, accumulator and final state bitwise with retention on, and the five values of the first step equal an explicit RK4 step through the "
        f"frozen stage function. Through the full worker, every archived array of each fixture baseline and of each fixture arm ({' or '.join(str(n) for n in n_arr)} arrays) equals its replay through the plain worker, which runs the frozen "
        f"kernel and none of the adapters, and so does every scratch stream ({', '.join(x.replace('.dat', '') for x in next(iter(fr['scratch_streams'].values()))['streams'])}) by the hashes the two workers recorded before retirement.\n")
    add("Before scratch is retired the worker replays the target alone from its recorded initial state, tonic input and field protocol with the retained inputs, in a single-node function that follows the kernel's arithmetic, and requires "
        "bitwise agreement with the closed loop: the rate at every step, the filtered rate and the filtered incoming input at every stored sample, the state and both filter states at every chunk end, the final states against the "
        f"archive and the window statistics of the rate against the archive. The runner repeats the replay from the file at acceptance. The report replays every chunk of the record in plain Python floats written from the model "
        f"equations, each from the recorded state at its start; on the fixture baselines all {nchunk[0]} chunks ({fr['records'][2]['stage_admission']['independent_chunk_replay']['steps']:,} steps) agree bitwise, in "
        f"{rng(rsec, '.1f')} s per record. By linear extrapolation the replay of a 3000-s record (3000 chunks, 12,000,000 steps) takes about {10 * max(rsec):.0f} s. This is a cost of the report, after the block, and separate from the "
        f"worker's integration, which took {rng(fint, '.1f')} s on the fixture baselines and {rng(itp, '.0f')} s in the {len(itp)} completed 3000-s records of the two measured blocks. The report also requires every retained post-step input to equal the first-stage input of the next step (section 8). A changed input is detected when it changes the trajectory: relative changes "
        f"of 10⁻¹², 10⁻⁹ and 10⁻⁶ in one stage input of one step were detected in {sum(all(x[k]['stage_input'] for k in ('1e-12', '1e-9', '1e-6')) for x in det)} of the {len(det)} in-process cases, and a change of one unit in the last "
        f"place in {sum(x['one_ulp']['stage_input'] for x in det)} of them; where such a change is not detected, the replayed trajectory is identical in double precision. This is the self-replay identity of the protocol. It is no bound "
        "on a replay under changed conditions.\n")
    add(f"The measured cost on a 300-s fixture baseline is a stage file of {mbs(max(ext('bytes')))}, written in {rng(ext('write_s'), '.3f')} s and checked, replay included, in {rng(ext('check_s'), '.2f')} s, with "
        f"{mbs(max(ext('capture_bytes')))} held in memory during the run. Scaled linearly to the 12,000,000 steps of a 3000-s record this is {mb(max(ext('bytes')) * k10)} MB on disk, {max(ext('write_s')) * k10:.1f} s to write, "
        f"{max(ext('check_s')) * k10:.1f} s to check and {mb(max(ext('capture_bytes')) * k10)} MB in memory: an extrapolation, not a measurement. The fixture baselines took {rng(wD, '.1f')} s with the adapters and {rng(wDp, '.1f')} s "
        f"through the plain worker, at a worker peak RSS of {rng(ra, '.2f')} GB against {rng(rp, '.2f')} GB over baselines and arms. The two forms ran in different phases beside another worker, so the differences bound the cost of "
        "the adapters and do not isolate it.\n")
    add("## Compressed fixtures pass for D and D−1 at both initial conditions\n")
    assert fx["driver_sha256"] == ck["driver_sha256"] == sha(os.path.join(CODE, "r1_tdcsdeep.py")) == man["driver_sha256"] and fx["pass_all"] and ck["pass_all"] and rw["status"] == "pass" and wit["pass_all"]
    add(f"`fixture.json` passes on worker driver `{fx['driver_sha256'][:8]}…`, which is the driver of `checks.json`, of the manifest and of the current file (section 6). {len(rows)} full worker runs on the 300-s fixture schedule (shadow 40 s, ramp 40–60 s, windows [100, 200) s and "
        "[200, 300) s) went through the reviewed coordinator with two concurrent workers. Per initial condition these are the untreated native of this worker under its own normalization, which stands in for the accepted block-N "
        "native; the D baseline with export and stage inputs, referenced to it; the D−1 arm with export, referenced to the D baseline; and the D baseline and the arm replayed through the plain worker. One further run is the "
        f"baseline of IC 1402 with one retained stage input altered by one part in 10⁶. The {len(good)} regular runs took {rng([r['wall_s'] for r in good], '.0f')} s each at a coordinator peak of "
        f"{rng([r['rss_monitor_max_gb'] for r in good], '.2f')} GB per worker and at most {max(p['sum_rss_peak_gb'] for p in fx['phases']):.1f} GB combined. "
        + ("The altered run failed before retirement with the self-replay message, kept its scratch, its archive and the rejected file, wrote no retention log and no stage file, and was refused by the runner; the physical gate alone "
           "passes on its archive. " if fo["pass_"] else "THE FORCED-FAILURE WITNESS DID NOT PASS. ")
        + "Its export had already been written, because the export precedes the stage check; a rerun of a record refused at that point needs its folder cleared by hand.\n")
    add("The fixture regime is diagnostic and does not gate. Its windows begin 100 s after the start of D and 40 s after the ramp of D−1 ends, against 1000 s and 400 s in production, so the fixture bounds the implementation and does "
        "not predict the result. Each entry is window 1 / window 2; D is compared with the untreated native of the same worker and D−1 with D, and the BOLD rows of section 8 name the mean drive of that reference as their normalization.\n")
    add("| Quantity of the target | IC 1402, D | IC 1402, D−1 | IC 1401, D | IC 1401, D−1 |\n|---|---|---|---|---|")
    add(f"| Mean rate (s⁻¹) | {G(lambda r: P2(r['target_mean_rate']))} |"); add(f"| Mean rate of the reference (s⁻¹) | {G(lambda r: P2(r['reference_mean_rate']))} |"); add(f"| Rate RMS (s⁻¹) | {G(lambda r: P2(r['target_rate_rms']))} |")
    add(f"| Rate range (s⁻¹) | {G(lambda r: ' / '.join(f'{a:.3f}–{b:.3f}' for a, b in r['target_rate_min_max']))} |")
    add(f"| All parcels inside the 0–5 s⁻¹ sigmoid range; largest rate (s⁻¹) | {G(lambda r: yes(r['rates_all_nodes']['inside_sigmoid_range']) + '; ' + format(r['rates_all_nodes']['pyramidal_max'], '.3f'))} |")
    add(f"| Physical parcels; negative delivered-rate samples | {' | '.join(str(W[ic][lab]['physical_ok_nodes']) + ' of 82; ' + str(W[ic][lab]['negative_delivered_rate_samples']['total']) for ic in ICS for lab in ('D', 'D_minus1'))} |")
    add(f"| Demodulated carrier (Hz) | {G(lambda r: P2(r['car_f']))} |"); add(f"| Carrier of the reference (Hz) | {G(lambda r: P2(r['reference_car_f']))} |")
    add(f"| Carrier assessed and flagged reliable | {G(lambda r: ' / '.join(yes(s == 0 and bool(q)) for s, q in zip(r['car_f_status'], r['car_rel'])))} |")
    add(f"| Mean envelope (s⁻¹) | {G(lambda r: P2(r['car_amp']))} |"); add(f"| Modulation depth of the envelope (%) | {G(lambda r: P2([100 * x for x in r['car_amp_cv']], '.1f'))} |"); add(f"| Phase slips | {G(lambda r: P2(r['car_slips'], '.0f'))} |")
    add(f"| 25–60 Hz rate power over the reference, statistic of the frozen screen | {G(lambda r: P2(r['screen_ratio_25_60'], '.2f'))} |"); add(f"| That statistic inside the frozen bounds [0.1, 10] | {G(lambda r: ' / '.join(yes(x) for x in r['screen_ratio_inside_frozen_bounds']))} |")
    add(f"| Welch ridge of the raw rate (Hz) | {G(lambda r: P2(r['ridge_f']))} |"); add(f"| Ridge inside the 37.8–43.8 Hz passband; smallest margin (Hz) | {G(lambda r: yes(r['demodulation_passband']['target_carrier_inside']) + '; ' + format(r['demodulation_passband']['margin_hz'], '.2f'))} |")
    add(f"| Crossing estimator assessed | {G(lambda r: ' / '.join(yes(s == 0) for s in r['crossing_carrier_status']))} |")
    add(f"| Mean drive X̄ in the two windows and the normalization interval (s⁻¹) | {G(lambda r: P2(r['mean_drive'], '.1f'))} |"); add(f"| The same for the reference (s⁻¹) | {G(lambda r: P2(r['reference_mean_drive'], '.1f'))} |\n")
    scr = [(s_["kind"], s_["ic"], w + 1) for s_ in fr["frozen_scorer_on_fixture"] for w, x in enumerate(s_["regime_review_screen"]) if x]
    add("The regime screen keeps its frozen bounds and its frozen statistic, the 25–60 Hz band of `fast_bandpow`: where the ratio of a window leaves [0.1, 10], or a crossing carrier assessed in the reference is unassessed in the record, "
        "the frozen scorer sets the regime-review screen and the dose summary forms no pooled mean for that record. On the fixture the frozen scorer sets it in "
        + (", ".join(f"{k.replace('_minus', '−')} at IC {ic}, window {w}" for k, ic, w in scr) if scr else "no window") + " (section 8). The carrier and ridge rows are the passband check of the 40.8-Hz demodulation.\n")
    for ic in ICS:
        s = S[ic]["settling"]; te = s["t_end"]; rm = s["rate_mean"]; cm = s["incoming_mean"]; sh = [i for i, t in enumerate(te) if t <= fx["schedule"]["shadow_end"] + 1e-9]; late = [i for i, t in enumerate(te) if t > fx["schedule"]["win_abs"][0][0] + 1e-9]
        add(f"Settling of the fixture baseline of IC {ic}, from the retained stage inputs in {s['block_s']:g}-s blocks: the target's mean rate is {rm[0]:.3f} s⁻¹ in the first block, {rm[sh[-1]]:.3f} s⁻¹ in the last block of the 40-s shadow "
            f"and {rng([rm[i] for i in late])} s⁻¹ over the blocks of the scored windows; its mean incoming input is {num(cm[0], '.2f')} s⁻¹, {num(cm[sh[-1]], '.2f')} s⁻¹ and {rng([cm[i] for i in late], '.2f')} s⁻¹ in the same blocks.\n")
    add("These are block statistics of a 300-s implementation record. They show what the production report will tabulate and are no statement about settling at 400 s (section 7).\n")
    add("## The history comparison uses the native mean-drive normalization for both records\n")
    add("The report of the baseline phase compares D with the ramped +2.00 mV record of 0cbd518 of the same initial condition. Both records carry the mean drive of the matched block-N native as their fixed normalization; the comparison "
        "verifies this bitwise before it reads the archived fixed-normalization powers, and its BOLD entry is BOLD fluctuation power in 0.01–0.1 Hz under that native normalization for both. The mean drive is reported beside it: its "
        "difference between D and the ramped record, the direct tonic term Δp that only D has in X, and the difference without that term, split into the local rate term and the mean incoming input. The ratio under each record's own "
        "normalization is listed and labeled as not the comparison, since it multiplies the native-normalization ratio by the squared ratio of the two mean drives and so mixes history with mean drive.\n")
    h1, h2 = hist["1402"], hist["1401"]
    add("Beside the comparison the report gives a descriptive mean-gain consistency check on archived means: the ratio of the window-mean fixed-normalization BOLD to the normalized mean-drive offset, which is the window-mean drive "
        "over the fixed normalization minus one, for both windows of both records. Under a fixed normalization the normalized drive has a nonzero mean, which the hemodynamic filter meets as a step at 600 s, where the retained record "
        "begins. The ratio is compared across windows and records. Equal ratios do not bound a residual transient and do not bound contamination of the 0.01–0.1 Hz band. "
        f"On the accepted +2.00 mV records the ratio is {h1['observation_transient_ratios'][0]:.5f} in window 1 and {h1['observation_transient_ratios'][2]:.5f} in window 2 at IC 1402, and "
        f"{h2['observation_transient_ratios'][0]:.5f} and {h2['observation_transient_ratios'][2]:.5f} at IC 1401 (relative spread {sci(h1['observation_transient_relative_spread'])} and {sci(h2['observation_transient_relative_spread'])}), "
        "and a record compared with itself gives null log ratios and a null mean-drive difference (section 8). These are values of accepted records and a test of the rule, not evidence on D.\n")
    add("The comparison is a history test with a declared scope: the tonic state held from initialization against the field ramped from the native state, same windows, two initial conditions with two repeated windows each. Native-window "
        "spread is not used as an equivalence margin.\n")
    add("## The frozen scorer and admission are reused with the reference of the phase\n")
    add("The report admits a phase with the frozen `admit_dose` under three declared assignments (block name, report files, the one arm of the phase) and passes the reference of the phase as the matched native. It then checks, "
        "with implementations independent of the worker's, the tonic state of every record, its export, the stage inputs of a baseline and the paired shadow identity of an arm. The frozen scorer gives the endpoints of D against "
        "the matched native and of D−1 against D, with the frozen regime screen and summary rule. Its incoming rows state the paired difference of p + C with p fixed; for D against the native the tonic input differs at the target, "
        f"so the report gives the delivered-input identity again with the tonic term: on the fixture baselines the largest residual falls from {max(x['identity_without_tonic_term_max_abs'] for x in di):.2f} s⁻¹ to "
        f"{sci(max(x['identity_with_tonic_term_max_abs'] for x in di))} s⁻¹ (section 8).\n")
    add("Settling is reported as block statistics over time, without an equivalence margin. For a baseline these are the mean and SD of the target's raw rate and incoming input per 50-s block over the whole 3000 s, from the retained "
        "stage inputs, with the last shadow block, the range over the scored blocks and the linear slopes in the second half of the shadow interval and in the scored windows. For all four records they are the all-parcel mean filtered "
        "rate and modal envelope per 100-s block from the archived segment diagnostics, the target's gamma envelope and slow rate per 100-s block from the export, and the two scored windows as repeated measurements.\n")
    add("## Witnesses pass on the pinned sources\n")
    nref = sum(len(v["refusals"]) + len(v["identity_refusals"]) for v in aw.values())
    add(f"`report_witness.json` passes on the report script of the manifest (section 8): the frozen admission rules under this script's assignments ({len(rw['frozen_admission_rules']['refusal_witnesses'])} refusals); the frozen record "
        f"admission, the frozen physical check and the report's tonic, export, stage and shadow checks on the {len(fr['records'])} saved fixture records; the frozen scorer and the report path of both phases on them, from the admitted "
        f"records to the markdown tables, without the history comparison; {len(fr['refusals'])} refusals of altered copies; the history comparison on the accepted +2.00 mV records; and "
        "the frozen admission on the real manifest, queue, checks and fixture with a ledger of the launcher's shape and no records, which passes every manifest- and ledger-level requirement and refuses first at the absent case "
        f"files and then at the absent results. `run_witnesses.json` passes on the launcher of the manifest (section 9): the launch-gate refusals, the {len(wit['coordinator_17'])} coordinator witnesses of `r1_tdcsdose` and the "
        f"{len(wit['gate_and_failure'])} gate and failure witnesses of `r1_tdcsdose_run`, run unchanged, and {nref} refusals of altered exports, stage files, tonic records, shadow chains and identities on the four fixture records with "
        "adapters, of which the altered stage inputs, tonic inputs and initial states are refused by the replay and not by a stale hash. Two witnesses concern the arm phase: it cannot be planned before the baseline block is closed, and its "
        "queue builder, applied to the accepted baselines of the fixture folder, rebuilds the fixture's arm cases apart from the release and the wording of the reference rule.\n")
    add("## The baseline queue holds two records\n")
    add("| Record | IC | Arm | Offset (mV) | Reference |\n|---|---:|---|---:|---|"); R.extend(f"| `{c['id']}` | {c['ic']} | {c['filter']['arm']} (no field, tonic state D) | {c['field']['u_mv']:+.2f} | `{c['native_reference']['id']}` |" for c in q["queue"])
    add(f"\nThe queue file has SHA-256 `{man['queue_sha256']}` and the manifest `{sha(os.path.join(B, 'manifest.json'))}` (section 10). Cases, records, results, exports, stage files, scratch and ledger have their own namespace: ids "
        "`s3b_tdcsdeepD<arm>_…`, block `fit_tdcsdeep`, the folders `base/` and `arm/` of this note, and scratch root `r1_scratch/fit_tdcsdeep`. The record id of a baseline reads `tdcsdeepDnative`: the arm is the accepted arm "
        "`native`, without field, and the D of the prefix marks the tonic state.\n")
    wl = [r["wall_s"] for r in mc]; rs_ = [r["rss_monitor_max_gb"] for r in mc]; se = sc[0]["extrapolated_3000_s"]
    add("## Predicted production resources\n")
    add(f"The {len(mc)} completed 3000-s records of the same worker form with the same export (0cbd518 and the bracket 995cf71) took {rng(wl, '.0f')} s each with two workers, at a coordinator peak RSS of {rng(rs_, '.1f')} GB per "
        f"worker; their exports are {mc[0]['diagnostic_export_bytes'] / 1e6:.1f} MB each. A baseline adds the stage inputs: by linear extrapolation of the fixture about {mb(se['capture_bytes'])} MB in memory during the run, "
        f"{mb(se['bytes'])} MB on disk, {se['write_s']:.1f} s to write and {se['check_s']:.1f} s to check before retirement; the runner repeats the replay at acceptance. Apart from the block, the report's plain-Python replay of a whole "
        f"record is estimated at {10 * max(rsec):.0f} s per baseline, from {rng(rsec, '.1f')} s measured on the 300-chunk fixture baselines. Two records with two workers and the 300-s stagger are "
        f"expected to close about {(max(wl) + 300 + 60) / 60:.0f} min after launch; if the memory gate holds the block to one worker, about {2 * (max(wl) + 60) / 60:.0f} min. The shared deadline is "
        f"{man['estimate']['block_ceiling_s'] / 60:.0f} min, the free disk required per running record {man['disk']['free_gb_required_per_record']:.0f} GB with {man['disk']['free_gb_at_plan']:.0f} GB free at planning. The cost of a record does "
        "not depend on the tonic state in the worker's code; none of these numbers is measured at this state.\n")
    add("## Launch of the baseline phase, and what remains for the arm phase\n")
    add(f"After Kaiti's release of the baseline phase, with the release commit and the queue hash above:\n\n```\n{man['launch'].replace(' && ', '\n')}\n```\n")
    add("The report of the closed block is `../.venv/bin/python r1_tdcsdeep_report.py --report base --release <release-commit> --output ../../../notes/2026-11-28_klaus_tdcsdeep/base/analysis_report.json`.\n")
    add("The arm phase needs the accepted baselines and then, in this order, from `manuscript/code/ping`:\n")
    add("1. `../.venv/bin/python r1_tdcsdeep.py check arm`, the in-process checks on the worker pins of the arm phase, with the arm cases referenced to the real baselines.\n"
        "2. `../.venv/bin/python r1_tdcsdeep.py fixture arm`, the same fixture bound to those pins; about nine minutes with two workers and no production block beside it.\n"
        "3. `../.venv/bin/python r1_tdcsdeep_run.py plan arm`, which writes `arm/queue.json` and `arm/manifest.json`; it refuses unless the baseline block is one complete closed block.\n"
        "4. `../.venv/bin/python r1_tdcsdeep_report.py --witness --phase arm --fixture-dir cache_noise_ensemble/r1_scratch/fixture_tdcsdeep --block-dir ../../../notes/2026-11-28_klaus_tdcsdeep/arm --output ../../../notes/2026-11-28_klaus_tdcsdeep/arm/report_witness.json`.\n"
        "5. `../.venv/bin/python r1_tdcsdeep_run.py witness arm`.\n"
        "6. Kaiti's review of the settling of D and her release of the arm queue, then `caffeinate -i ../.venv/bin/python r1_tdcsdeep_run.py run arm <release-commit> <queue-sha256>`.\n")
    add("None of these six steps has been run: the first cannot be, because the worker pins of the arm phase contain the baselines' archives. What has run for the arm is the worker, the acceptance with the paired shadow identity "
        "and the report checks on the fixture arms, the case preview of `checks.json`, and the witness that the arm phase cannot be planned before the baseline block is closed.\n")
    add("## Open points and deviations\n")
    add("1. Two releases are needed. The dependency of D−1 on the archive of D makes a single queue impossible under the frozen admission; the alternative of rescaling a native-normalized D−1 in the report would have left the frozen "
        "scorer comparing D−1 with the native and not with D.\n"
        "2. The retention kernel is a copy of the frozen chunk kernel in a new source, and the worker replaces `r1_tdcs.chunk_tdcs` at run time. The copy is shown equal as text apart from five statements and bitwise equal in every "
        "archived array; it is nevertheless a second compiled kernel, and its identity rests on those witnesses and on the self-replay of each record.\n"
        "3. The tonic increment enters through a wrapper of `r1_tdcs.branch_setup`, and the case keeps the `p_sha` of the native input. A reader of the case alone finds the tonic state under `field.tonic`, not in `p_sha`.\n"
        "4. The D baseline is a record of the arm `native`, because the frozen reference checks accept only that arm as a reference. Its id carries the prefix `tdcsdeepD`; the frozen checks do not read the tonic declaration, so "
        "the worker, the runner and the report each compare the tonic state of a record with that of its reference.\n"
        "5. The frozen scorer's incoming rows describe a paired difference with fixed tonic input. For D against the native that premise does not hold at the target; the report adds the identity with the tonic term and leaves the "
        "frozen rows as they are.\n"
        "6. Stage inputs are retained on the baselines only, as specified. An exact replay of the target under the inputs of D−1 would need retention on the arms, which the worker supports by one argument and which is not planned here.\n"
        "7. The stage file stores the row sum, not the physical incoming signal G v, which the kernel forms from it; the product is recomputed where needed.\n"
        "8. Storage and time of the retention at 3000 s are extrapolated from the 300-s fixture; memory, disk and wall time of a production baseline are not measured.\n"
        "9. The fixture's reference for D is an untreated native of this worker on the compressed schedule, not the accepted block-N native, whose 3000-s schedule a 300-s record cannot be referenced to. The production path to the "
        "block-N natives is covered by the case checks, the worker setup check and the frozen admission on the real manifest.\n"
        "10. A record refused at the stage check leaves its export written. No automatic cleanup or retry is provided.\n"
        "11. Settling at 400 s is not known before the baselines exist. If D has not settled there, the onset of the arm is a decision for the release review of the arm phase; the worker takes the onset from the case.\n"
        "12. The mean-gain ratio of the history comparison is descriptive. Equal ratios across windows and records do not bound a residual transient of the observation filter and do not bound contamination of the 0.01–0.1 Hz band, "
        "and nothing in this preparation measures either. The first scored window begins 400 s after the start of that filter.\n"
        "13. The report script is a pin of the baseline manifest, and the report of the arm phase admits the baseline block again. The script therefore has to stay at its frozen hash from the baseline release to the report of the "
        "arm phase; a change in between would make the frozen admission refuse the baseline block.\n"
        "14. The admission of a closed production block by `admit_deep` has not run, since no closed block exists. Its parts have: the frozen admission on the real manifest and queue up to the absent records, every per-record check "
        "on the fixture records, and the report path from admitted records to the tables on the fixture records of both phases.\n"
        "15. Two earlier fixture runs remain in the scratch folder under names ending in `_attempt<time>`, with the kept scratch of one forced failure: the first run stopped in its first phase on an error in the fixture's own "
        "bookkeeping, since corrected, and the second was made by an earlier version of the worker driver. No evidence of this folder reads them.\n")
    add("## Kaiti's handoff, items 3 and 4 (14:42 CET)\n")
    add("> 3. ... After that, prepare D/D−1 at both ICs: full-precision target tonic increment 2a3/(A3 J3), unchanged accepted initial vectors, paired shadow identity. D supplies D−1 normalization; D versus ramped+2 uses original native "
        "normalization for BOTH, with changed tonic mean explicit. Validate settling.\n>\n> 4. Include exact stage/post-step target-input retention on new D baselines following REPLAY_PROTOCOL.md if validated without changing neural "
        "output; report measured cost. This avoids rerunning them for missing inputs. Approximate replay may guide discovery, but does not discharge the exact-replay requirement for a causal attribution. No additional production release yet.\n")
    open(os.path.join(HERE, "README.md"), "w").write("\n".join(R) + "\n")


if __name__ == "__main__":
    d = main(); print("prep_tables.md written")
    if all(d[k] for k in ("fx", "man", "rw", "wit")):
        readme(d); print("README.md written")
    else:
        print("README.md not written: evidence incomplete", {k: bool(d[k]) for k in ("fx", "man", "rw", "wit")})
