"""Run registry of the R1 / fit campaign (K's request, 19 Oct 15:45): one SQLite database plus CSV exports indexing every saved
simulation record, rebuilt from the saved files and never edited by hand. The files stay the source of truth: an archive
(.npz, hashed), its sidecar (.json: identity, schema, full case definition, pins), its retention note, the worker's result
file, the block ledger (start, end, cost, git head, release pin), the production scores, the regime descriptors and, from
block 9 on, the retained actual signals. The registry joins them so that any run can be found, compared and re-read later
without knowing the folder layout.

    ../.venv/bin/python r1_registry.py build            # rebuild notes/2026-10-19_klaus_registry/{runs.sqlite, runs.csv, settings.csv, summary.json}
    ../.venv/bin/python r1_registry.py build --verify   # also recompute every archive's sha256 against its sidecar (slow: reads every .npz)
    ../.venv/bin/python r1_registry.py check            # integrity report only: archives without sidecar, sidecars without archive, duplicates, missing results

Tables (runs.sqlite): blocks (one row per record store: release, git head, open/done times, cost, pins), runs (one row per
archive: case fields flattened plus the full case JSON, file paths, hashes, worker cost, ledger times, retention), scores
(per record, window and channel, with the score source file), settings (per setting key: ensemble score, source), descriptors
(per record and window: carriers, rate RMS, BOLD power, locking, delivered input), events (every ledger row).
"""
import csv, glob, hashlib, json, os, sqlite3, sys, time

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
R1 = os.path.join("notes", "2026-10-17_klaus_R1"); FIT = os.path.join("notes", "2026-10-18_klaus_fit")
OUT = os.path.join(ROOT, "notes", "2026-10-19_klaus_registry")
CASE_COLS = ("stage", "kind", "alpha", "beta_over_H", "beta", "beta_H", "ell", "G", "ic", "ic_set", "seed", "dt", "T", "mu", "parent_mu", "variant", "map_id", "I", "m", "release", "status",
             "x0_sha", "chart_sha", "p_sha", "W_sha", "compensation", "input_convention", "construction", "reference_stable", "setting", "setting_npz_sha256")
RESULT_COLS = ("run_s", "analysis_s", "wall_s", "archive_bytes", "scratch_bytes", "peak_rss_bytes", "n_steps", "flagged_bold_nodes", "bold_unassessed_nodes", "physical_ok_nodes", "carrier_assessed")
DESC_COLS = ("carrier_assessed", "carrier_median_hz", "carrier_min_hz", "carrier_max_hz", "rate_mean_median", "rate_rms_median", "rate_rms_min", "bold_power_median", "drive_power_median", "flagged_bold_nodes",
             "phase_valid_nodes", "kuramoto", "locked_pairs", "delivered_mean_median", "incoming_rms_median", "mu_eff_median")
SCORE_COLS = ("z_pearson", "z_rmse", "z_spearman", "z_caps", "raw_pearson", "offdiag_mean", "offdiag_abs_mean", "neg_fraction", "status", "flagged_nodes")


def rel(p):
    return os.path.relpath(p, ROOT) if p else None


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def jload(path):
    try:
        return json.load(open(path))
    except Exception as e:                                      # a damaged or partial file is recorded, not fatal
        return dict(_error=repr(e))


def stores():
    """Record stores in campaign order: Stage 1 to 3 of R1, then the fit blocks by number."""
    out = [(f"stage{i}", os.path.join(ROOT, R1, f"stage{i}", "records")) for i in (1, 2, 3)]
    blocks = sorted(glob.glob(os.path.join(ROOT, FIT, "block*", "records")), key=lambda p: int(os.path.basename(os.path.dirname(p))[5:]))
    return out + [(os.path.basename(os.path.dirname(p)), p) for p in blocks]


def ledger_path(store, rec_dir):
    base = os.path.dirname(rec_dir)
    if store.startswith("block"):
        return os.path.join(base, "ledger.json")
    cands = [os.path.join(ROOT, R1, f"R1_{store}_processing_ledger.json"), os.path.join(ROOT, R1, "R1_processing_ledger.json")]
    return next((c for c in cands if os.path.exists(c)), None)


def ledger_rows(path):
    if not path or not os.path.exists(path):
        return []
    L = jload(path); rows = L.get("rows", L if isinstance(L, list) else [])
    return [r for r in rows if isinstance(r, dict)]


def collect(verify=False):
    blocks, runs, events = [], [], []
    for store, rec_dir in stores():
        base = os.path.dirname(rec_dir); lp = ledger_path(store, rec_dir); rows = ledger_rows(lp)
        for r in rows:
            events.append(dict(block=store, kind=r.get("kind"), job=r.get("job") or r.get("id") or r.get("phase") or r.get("block"), t0=r.get("t0"), time=r.get("time") or r.get("t1"),
                               charged_s=r.get("charged_s"), wall_s=r.get("wall_s"), exit_code=r.get("exit_code"), error=r.get("error"), free_gb=r.get("free_gb"), rss_bytes=r.get("rss_bytes"), row_json=json.dumps(r, default=str)))
        opened = next((r for r in rows if r.get("kind") == "block_open"), {}); done = next((r for r in rows if r.get("kind") == "block_done"), {})
        starts = {r["job"]: r for r in rows if r.get("kind") == "job_start" and r.get("job")}; dones = {r["job"]: r for r in rows if r.get("kind") in ("job_done", "job_failed") and r.get("job")}
        npzs = sorted(glob.glob(os.path.join(rec_dir, "*.npz")))
        blocks.append(dict(block=store, records_dir=rel(rec_dir), ledger=rel(lp), release=opened.get("release"), git_head=opened.get("git_head"), workers=opened.get("workers"), t_open=opened.get("t0"), t_done=done.get("t1"),
                           wall_s=done.get("wall_s"), processing_s=done.get("processing_s"), output_bytes=done.get("output_bytes"), n_archives=len(npzs), pins_json=json.dumps(opened.get("pins"), sort_keys=True) if opened.get("pins") else None,
                           n_jobs_failed=sum(1 for r in rows if r.get("kind") == "job_failed")))
        for npz in npzs:
            stem = os.path.basename(npz)[:-4]; side_p = npz[:-4] + ".json"; ret_p = npz[:-4] + "_retention.json"
            side = jload(side_p) if os.path.exists(side_p) else {}; meta = side.get("meta", {}) if isinstance(side, dict) else {}
            case = meta.get("case") or {}; ident = side.get("identity", {}) if isinstance(side, dict) else {}
            res_p = os.path.join(base, "results", stem + ".json"); case_p = os.path.join(base, "cases", stem + ".json"); sig_p = os.path.join(base, "signals", stem, "signals.json")
            res = jload(res_p) if os.path.exists(res_p) else {}; ret = jload(ret_p) if os.path.exists(ret_p) else {}
            row = dict(id=stem, block=store, archive_path=rel(npz), archive_bytes_on_disk=os.path.getsize(npz), sidecar_path=rel(side_p) if os.path.exists(side_p) else None, retention_path=rel(ret_p) if os.path.exists(ret_p) else None,
                       result_path=rel(res_p) if os.path.exists(res_p) else None, case_path=rel(case_p) if os.path.exists(case_p) else None, signals_path=rel(os.path.dirname(sig_p)) if os.path.exists(sig_p) else None,
                       npz_sha256=side.get("npz_sha256"), npz_bytes=side.get("npz_bytes"), identity_block=ident.get("block"), identity_release=ident.get("release"),
                       pins_sha256=hashlib.sha256(json.dumps(meta.get("pins"), sort_keys=True).encode()).hexdigest() if meta.get("pins") else None, n_pins=len(meta.get("pins") or {}),
                       threads_json=json.dumps(meta.get("threads")) if meta.get("threads") else None, case_json=json.dumps(case, default=str) if case else None, sidecar_error=side.get("_error"),
                       noise_c=(case.get("noise") or {}).get("c"), sigma_input=(case.get("noise") or {}).get("sigma_input"), windows_json=json.dumps(case.get("windows")) if case.get("windows") else None, norm_json=json.dumps(case.get("norm")) if case.get("norm") else None,
                       map_kind=(case.get("map") or {}).get("kind"), map_sha=(case.get("map") or {}).get("sha"), map_beta_H=case.get("map_beta_H"), map_beta_over_own_H=case.get("map_beta_over_own_H"),
                       result_status=res.get("status"), result_error=res.get("error"), result_npz_sha256=res.get("npz_sha256"),
                       started_at=(starts.get(stem) or {}).get("t0"), finished_at=(dones.get(stem) or {}).get("time"), charged_s=(dones.get(stem) or {}).get("charged_s"), exit_code=(dones.get(stem) or {}).get("exit_code"), pid=(starts.get(stem) or {}).get("pid"),
                       retention_started=ret.get("started"), retention_completed=ret.get("completed"), retention_deleted_json=json.dumps(ret.get("deleted")) if ret.get("deleted") else None,
                       sha_ok=None, sha_verified_at=None)
            for k in CASE_COLS:
                row[k] = case.get(k) if not isinstance(case.get(k), (dict, list)) else json.dumps(case.get(k), default=str)
            for k in RESULT_COLS:
                row["res_" + k] = res.get(k)
            if verify and row["npz_sha256"]:
                h = sha256(npz); row["sha_ok"] = int(h == row["npz_sha256"]); row["sha_verified_at"] = time.strftime("%Y-%m-%d %H:%M:%S %Z")
            runs.append(row)
    return blocks, runs, events


def score_sources():
    """Every production score file, newest last; the newest fit-block file is the current one (it rescored all earlier blocks)."""
    files = sorted(glob.glob(os.path.join(ROOT, R1, "fc_saved", "*.json"))) + sorted(glob.glob(os.path.join(ROOT, FIT, "block*", "scores", "fc_saved_scores.json")), key=lambda p: int(p.split("block")[-1].split(os.sep)[0]))
    return files


def collect_scores():
    scores, settings = [], []; files = score_sources()
    for i, f in enumerate(files):
        J = jload(f)
        if not isinstance(J, dict) or "native" not in J:
            continue
        current = int(i == len(files) - 1); src = rel(f)
        for rid, r in J["native"].items():
            for w, ch in (r.get("windows") or {}).items():
                for name in ("bold", "drive", "rate"):
                    e = ch.get(name) or {}
                    scores.append(dict(source=src, current=current, record=rid, window=int(w), channel=name, **{k: e.get(k) for k in SCORE_COLS}))
        for key, e in (J.get("native_setting") or {}).items():
            settings.append(dict(source=src, current=current, setting_key=key, mean_z_pearson=e.get("mean_z_pearson"), mean_z_rmse=e.get("mean_z_rmse"), n_records=e.get("n_records"), entry_json=json.dumps(e, default=str)))
    return scores, settings


def collect_descriptors():
    files = sorted(glob.glob(os.path.join(ROOT, FIT, "block*", "regime_descriptors.json")), key=lambda p: int(p.split("block")[-1].split(os.sep)[0]))
    out = []
    if not files:
        return out
    D = jload(files[-1])
    for rid, ws in D.items():
        for w, d in (ws or {}).items():
            if isinstance(d, dict):
                out.append(dict(source=rel(files[-1]), record=rid, window=int(w), **{k: d.get(k) for k in DESC_COLS}))
    return out


def write_sqlite(path, blocks, runs, events, scores, settings, descs):
    if os.path.exists(path):
        os.remove(path)
    con = sqlite3.connect(path)
    def table(name, rows, pk=None):
        if not rows:
            return
        cols = list(rows[0].keys())
        con.execute(f"CREATE TABLE {name} ({', '.join(c for c in cols)}{', PRIMARY KEY (' + pk + ')' if pk else ''})")
        con.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(cols))})", [tuple(r.get(c) for c in cols) for r in rows])
    table("blocks", blocks, "block"); table("runs", runs, "id"); table("events", events); table("scores", scores); table("settings", settings); table("descriptors", descs)
    con.execute("CREATE INDEX IF NOT EXISTS scores_record ON scores(record, window, channel)"); con.execute("CREATE INDEX IF NOT EXISTS desc_record ON descriptors(record, window)")
    con.execute("CREATE VIEW IF NOT EXISTS current_bold AS SELECT r.id, r.block, r.kind, r.alpha, r.beta_over_H, r.G, r.ell, r.ic, r.seed, r.noise_c, r.map_id, r.T, s.window, s.z_pearson, s.z_rmse, s.raw_pearson, s.status, s.flagged_nodes "
                "FROM runs r JOIN scores s ON s.record = r.id AND s.channel = 'bold' AND s.current = 1")
    con.commit(); con.close()


def write_csv(path, rows, drop=("case_json", "threads_json", "pins_json", "row_json", "entry_json")):
    if not rows:
        return
    cols = [c for c in rows[0].keys() if c not in drop]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def check(runs):
    issues = dict(archives_without_sidecar=[r["id"] for r in runs if not r["sidecar_path"]], sidecar_errors=[r["id"] for r in runs if r.get("sidecar_error")],
                  size_mismatch=[r["id"] for r in runs if r["npz_bytes"] is not None and r["npz_bytes"] != r["archive_bytes_on_disk"]],
                  result_sha_differs=[r["id"] for r in runs if r["result_npz_sha256"] and r["npz_sha256"] and r["result_npz_sha256"] != r["npz_sha256"]],
                  missing_result_file=[r["id"] for r in runs if r["block"].startswith("block") and not r["result_path"]], failed_or_running=[r["id"] for r in runs if r["result_status"] not in (None, "ok")],
                  sha_failed=[r["id"] for r in runs if r["sha_ok"] == 0], duplicate_ids=sorted({r["id"] for r in runs if sum(1 for x in runs if x["id"] == r["id"]) > 1}))
    for store, rec_dir in stores():
        orphans = [os.path.basename(p) for p in glob.glob(os.path.join(rec_dir, "*.json")) if not p.endswith("_retention.json") and not os.path.exists(p[:-5] + ".npz")]
        if orphans:
            issues.setdefault("sidecars_without_archive", []).extend(f"{store}/{o}" for o in orphans)
    return issues


def main(cmd, verify=False):
    t0 = time.time(); os.makedirs(OUT, exist_ok=True)
    blocks, runs, events = collect(verify=verify)
    if cmd == "check":
        print(json.dumps(check(runs), indent=1)); return
    scores, settings = collect_scores(); descs = collect_descriptors()
    write_sqlite(os.path.join(OUT, "runs.sqlite"), blocks, runs, events, scores, settings, descs)
    write_csv(os.path.join(OUT, "runs.csv"), runs); write_csv(os.path.join(OUT, "settings.csv"), [s for s in settings if s["current"]]); write_csv(os.path.join(OUT, "blocks.csv"), blocks)
    summ = dict(built=time.strftime("%Y-%m-%d %H:%M:%S %Z"), wall_s=round(time.time() - t0, 1), verified_hashes=bool(verify), n_runs=len(runs), n_blocks=len(blocks), n_score_rows=len(scores), n_settings_current=sum(1 for s in settings if s["current"]),
                n_descriptor_rows=len(descs), n_events=len(events), archive_bytes_total=sum(r["archive_bytes_on_disk"] for r in runs), runs_per_store={b["block"]: b["n_archives"] for b in blocks},
                runs_with_signals=sum(1 for r in runs if r["signals_path"]), score_sources=[rel(f) for f in score_sources()], issues=check(runs))
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "build", verify="--verify" in sys.argv)
