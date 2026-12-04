"""Complementary coupling slice (Kaiti's overnight_extension.md, K's overnight authorization of 19 Oct 19:31): the mu +4 parent on
the original SC and map, alpha 1, beta/beta_H in {0, -1.5}, G in {162.0059, 216.0078, 432.0157, 648.0235} (ell 0.225, 0.3, 0.6, 0.9),
no delay and MICs fiber-length delays at v = 10, 5, 20 m/s; 32 cells, every exact saved IC-1401 2100-s match reused. New file: it
imports the block-12 sources unchanged and runs as block 13 (own folder, release 877e477, same two-worker limit) automatically after block 12 closes:
'arm' waits for the grid to exit, applies the block-13 dispatch metadata to r1_stage3b.py (commit), and starts 'run' in a new
process; the production scorer then scores block 13 beside all earlier blocks and the G-by-velocity maps are drawn for both receptor
levels with the G 324 block-12 rows included.

    R1_FIT_BLOCK=block12 ../.venv/bin/python r1_gslice.py queue <out_queue.json> --tau-file <npz> --note <overnight_extension commit>
    R1_FIT_BLOCK=block12 ../.venv/bin/python r1_gslice.py arm <queue.json>        # waits for block 12 to close, patches dispatch metadata, starts block 13
    R1_FIT_BLOCK=block13 ../.venv/bin/python r1_gslice.py maps
"""
import csv, glob, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_fc_score_saved as fs, r1_delay as rd, r1_grid as rg

GS = (162.00587409291716, 216.00783212388952, 432.01566424777904, 648.0234963716686); BETAS = (0.0, -1.5); VELS = (10.0, 5.0, 20.0); IC = 1401; ALPHA = 1.0
G324 = s3b.BLOCK9_G; OUT = s3b.OUT; FIT = s3b.FIT_DIR


def saved_points():
    """Saved IC-1401, 2100-s, alpha-1 autonomous records on the original map without variant: {(G rounded, bov): stem}."""
    pts = {}
    for p in glob.glob(os.path.join(FIT, "block*", "records", "*_dt0.25ms.json")):
        if p.endswith("_retention.json"):
            continue
        c = json.load(open(p)).get("meta", {}).get("case") or {}
        if c.get("kind") == "autonomous" and c.get("ic") == IC and float(c.get("T", 0)) == s3b.T_LONG and float(c.get("alpha", -1)) == ALPHA and not c.get("variant") and not c.get("map_id") and c.get("parent_mu") is None and c.get("ic_set") is None:
            pts[(round(float(c["G"]), 4), round(float(c.get("beta_over_H", 0.0)), 2))] = os.path.basename(p)[:-5]
    return pts


def build_queue(out_path, tau_file, note_commit):
    S = s3.setup(); charts = {}
    for bov in BETAS:
        _, ch, ics = s3b.setup_auto(bov, (IC,), S=S); charts[bov] = (ch, ics)
    saved = saved_points(); queue = []; reused = {}
    for bov in BETAS:
        for G in GS:
            key = (round(G, 4), round(bov, 2))
            if key in saved:
                reused[f"G{G:.6g}_b{bov:g}"] = saved[key]
            else:
                c = s3b.general_case(S, charts[bov][0], charts[bov][1], ALPHA, bov, G, IC, s3b.T_LONG, s3b.WIN_LONG, s3b.NORM_LONG, "longpc"); c.update(release=note_commit, release_note=note_commit, block_intended=BLOCK13); queue.append(dict(worker="stage3b", case=c))
    for v in VELS:
        for bov in BETAS:
            for G in GS:
                c = rd.delay_case(S, charts, ALPHA, bov, G, IC, tau_file, v, "longpc", snapshots=False); c.update(release=note_commit, release_note=note_commit, block_intended=BLOCK13); queue.append(dict(worker="delay", case=c))
    ids = [q["case"]["id"] for q in queue]; keys = [fs.setting_key({k: q["case"].get(k) for k in ("kind", "alpha", "beta_over_H", "ell", "G", "ic", "ic_set", "dt", "T", "noise", "mu", "variant", "map_id")}) for q in queue]
    existing = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(FIT, "block*", "records", "*.npz"))}
    chk = dict(n_cells=len(BETAS) * len(GS) * (1 + len(VELS)), n_reused=len(reused), n_new=len(queue), n_new_no_delay=sum(q["worker"] == "stage3b" for q in queue), n_new_delayed=sum(q["worker"] == "delay" for q in queue),
               ids_distinct=len(set(ids)) == len(ids), keys_distinct=len(set(keys)) == len(keys), no_id_collides_with_saved=not (set(ids) & existing),
               states_shared_per_beta={f"b{b:g}": len({(q["case"]["x0_sha"], q["case"]["chart_sha"]) for q in queue if q["case"]["beta_over_H"] == b}) == 1 for b in BETAS},
               delays_validated=all(q["case"]["delays"]["n_substep"] == 0 and q["case"]["delays"]["missing_length_on_active_edge"] == 0 for q in queue if q["worker"] == "delay"),
               snapshot_flags=sum(bool(q["case"].get("snapshots_1ms")) for q in queue), tau_file=os.path.relpath(tau_file, rc.ROOT), tau_file_sha=rc.sha(tau_file))
    chk["pass_all"] = bool(chk["ids_distinct"] and chk["keys_distinct"] and chk["no_id_collides_with_saved"] and all(chk["states_shared_per_beta"].values()) and chk["delays_validated"] and chk["snapshot_flags"] == 0 and chk["n_reused"] + chk["n_new"] == chk["n_cells"])
    man = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), note="notes/2026-10-19_kaiti_delay_discussion/overnight_extension.md", note_commit=note_commit, alpha=ALPHA, betas=list(BETAS), Gs=list(GS), velocities=list(VELS), ic=IC, reused=reused, setup_check=chk, block=s3b.BLOCK, release=s3b.RELEASE,
               source_sha=dict((os.path.relpath(f, rc.ROOT), rc.sha(f)) for f in (os.path.join(HERE, n) for n in ("r1_gslice.py", "r1_grid.py", "r1_delay.py", "r1_stage3b.py", "r1_variants.py", "r1_core.py", "r1_stage3.py"))))
    with open(out_path, "w") as fh:
        json.dump(dict(manifest=man, queue=queue), fh, indent=1, default=str)
    print(json.dumps(chk, indent=1)); print("reused", reused); return man


BLOCK13 = "block13"; RELEASE13 = "877e477"


def block12_closed():
    lp = os.path.join(s3b.FIT_DIR, "block12", "ledger.json")
    rows = json.load(open(lp))["rows"] if os.path.exists(lp) else []
    done = any(r.get("kind") == "block_done" for r in rows); running = subprocess.run(["pgrep", "-f", "r1_grid.py run"], capture_output=True).returncode == 0
    return done and not running


def patch_block13():
    """Metadata dispatch edit of r1_stage3b.py, applied only after block 12 has exited (Kaiti, 19:32): the block-13 release pin,
    queue document and signal-export membership. Committed path-limited before the follow-on starts."""
    path = os.path.join(HERE, "r1_stage3b.py"); src = open(path).read()
    if '"block13"' in src:
        return "already patched"
    reps = [('"block12": "4764e8b"}[BLOCK]', '"block12": "4764e8b", "block13": "877e477"}[BLOCK]'),
            ('"block12": "grid_release.md (notes/2026-10-19_kaiti_delay_discussion; alpha x beta x MICs fiber-length delays at 5/10/20 m/s)"}[BLOCK]',
             '"block12": "grid_release.md (notes/2026-10-19_kaiti_delay_discussion; alpha x beta x MICs fiber-length delays at 5/10/20 m/s)",\n             "block13": "overnight_extension.md (notes/2026-10-19_kaiti_delay_discussion; coupling slice at alpha 1, G 162/216/432/648, no delay and MICs delays)"}[BLOCK]'),
            ('if BLOCK in ("block9", "block10", "block11", "block12"):', 'if BLOCK in ("block9", "block10", "block11", "block12", "block13"):')]
    for a_, b_ in reps:
        if src.count(a_) != 1:
            raise RuntimeError(f"patch anchor not found exactly once: {a_[:60]}")
        src = src.replace(a_, b_)
    open(path, "w").write(src)
    subprocess.run(["git", "commit", "-q", "-m", "Block 13 dispatch metadata (release 877e477, overnight coupling slice) applied after block 12 exited\n\nCo-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>", "--", "manuscript/code/ping/r1_stage3b.py"], cwd=rc.ROOT, check=True)
    return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=rc.ROOT, text=True).strip()


def arm(queue_path, poll_s=120):
    """Wait for block 12 to close, patch the dispatch metadata, then start the follow-on under R1_FIT_BLOCK=block13 in a new process."""
    log = os.path.join(s3b.FIT_DIR, BLOCK13, "logs"); os.makedirs(log, exist_ok=True)
    with open(os.path.join(log, "arm.log"), "a") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + "armed; waiting for block 12 to close\n")
    while not block12_closed():
        time.sleep(poll_s)
    head = patch_block13()
    with open(os.path.join(log, "arm.log"), "a") as fh:
        fh.write(time.strftime("%Y-%m-%d %H:%M:%S ") + f"block 12 closed; r1_stage3b patched and committed ({head}); starting block 13\n")
    env = dict(os.environ, R1_FIT_BLOCK=BLOCK13, OMP_NUM_THREADS="1", NUMBA_NUM_THREADS="1")
    with open(os.path.join(log, "run13.stdout"), "w") as out:
        subprocess.Popen([sys.executable, os.path.abspath(__file__), "run", queue_path], cwd=HERE, env=env, stdout=out, stderr=subprocess.STDOUT)


def run_main(queue_path):
    if s3b.BLOCK != BLOCK13:
        raise RuntimeError("run needs R1_FIT_BLOCK=block13 (use 'arm' to schedule it after block 12)")
    Q = json.load(open(queue_path)); os.makedirs(OUT, exist_ok=True); ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time()
    ledger.add(kind="block_open", block=f"fit_{s3b.BLOCK}", release=s3b.RELEASE, note=Q["manifest"]["note"], note_commit=Q["manifest"]["note_commit"], t0=t_open, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(),
               pins=s3b.pins(), queue=os.path.relpath(queue_path, rc.ROOT), queue_sha=rc.sha(queue_path), manifest={k: v for k, v in Q["manifest"].items() if k != "reused"}, reused=Q["manifest"]["reused"], workers=s3b.WORKERS,
               free_gb=s3b.free_gb(), phys_mem_gb=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9)
    cpath = os.path.join(OUT, "checks.json"); chk = json.load(open(cpath)) if os.path.exists(cpath) else s3b.checks_main()
    if not chk.get("pass_all"):
        raise RuntimeError(f"checks failed: {chk['checks']}")
    rg.run_queue(Q["queue"], ledger, f"{s3b.BLOCK}_gslice")
    s3b.score_main(ledger)
    maps_main()
    ledger.add(kind="block_done", block=f"fit_{s3b.BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), output_bytes=rs.dir_bytes(os.path.join(OUT, "records")))
    print("block done", time.time() - t_open)


def cell_ids(man):
    ids = {}
    for b in man["betas"]:
        for G in man["Gs"] + [G324]:
            ell = round(G * s3.setup()["parent"]["h0"], 6) if False else None
            ids[("none", None, G, b)] = man["reused"].get(f"G{G:.6g}_b{b:g}") or None
            for v in man["velocities"]:
                ids[(f"v{v:g}", v, G, b)] = None
    return ids


def maps_main():
    """G-by-velocity maps of the mean BOLD z-Pearson and z-RMSE for beta/beta_H 0 and -1.5, including the G 324 rows of block 12."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows_l = json.load(open(os.path.join(OUT, "ledger.json")))["rows"]; man = next(r["manifest"] for r in rows_l if r.get("kind") == "block_open" and "manifest" in r)
    SC = json.load(open(os.path.join(OUT, "scores", "fc_saved_scores.json")))["native"]; Gs = sorted(list(man["Gs"]) + [G324]); planes = ["none"] + [f"v{v:g}" for v in man["velocities"]]
    stem_by = {}
    for stem, r in SC.items():
        if r.get("kind") != "autonomous" or r.get("ic") != IC or r.get("alpha") not in (1, 1.0) or r.get("map_id") or r.get("mu") not in (None, 4, 4.0) or r.get("ic_set"):
            continue
        var = r.get("variant"); pl = "none" if not var else (var.replace("delay", "") if var.startswith("delayv") else None)
        if pl is None:
            continue
        key = (pl, round(float(r["G"]), 4), round(float(r["beta_over_H"]), 2))
        if r.get("T") == s3b.T_LONG:
            stem_by.setdefault(key, stem)
    rows = []; fig, ax = plt.subplots(2, len(man["betas"]), figsize=(5.2 * len(man["betas"]) + 1, 7.0), squeeze=False)
    for ib, b in enumerate(man["betas"]):
        Z = np.full((len(planes), len(Gs)), np.nan); RM = np.full((len(planes), len(Gs)), np.nan); UN = np.zeros((len(planes), len(Gs)), bool)
        for ip, pl in enumerate(planes):
            for ig, G in enumerate(Gs):
                stem = stem_by.get((pl, round(G, 4), round(b, 2)))
                if stem is None:
                    rows.append(dict(beta_over_H=b, plane=pl, G=G, id=None, status="missing")); continue
                w = SC[stem]["windows"]; fl = sum(w[s]["bold"].get("flagged_nodes", 0) for s in w); zs = [w[s]["bold"].get("z_pearson") for s in sorted(w)]; rm = [w[s]["bold"].get("z_rmse") for s in sorted(w)]
                ok = fl == 0 and all(x is not None for x in zs) and all(w[s]["bold"].get("status") == "ok" for s in w)
                rows.append(dict(beta_over_H=b, plane=pl, G=G, id=stem, status="assessed" if ok else "unassessed", flagged_nodes=fl, W1=zs[0], W2=zs[1] if len(zs) > 1 else None, mean_z_pearson=(float(np.mean(zs)) if ok else None), mean_z_rmse=(float(np.mean(rm)) if ok else None)))
                if ok:
                    Z[ip, ig] = np.mean(zs); RM[ip, ig] = np.mean(rm)
                else:
                    UN[ip, ig] = True
        best = np.nanmax(Z) if np.isfinite(Z).any() else None
        for row, (M, name, cmap, vmin, vmax) in enumerate(((Z, "mean z-Pearson", "viridis", min(0.0, float(np.nanmin(Z))) if np.isfinite(Z).any() else 0.0, 0.27), (RM, "mean z-RMSE", "magma_r", 0.19, max(0.35, float(np.nanmax(RM))) if np.isfinite(RM).any() else 0.35))):
            a_ = ax[row, ib]; Mm = np.ma.masked_invalid(M); im = a_.pcolormesh(np.arange(len(Gs) + 1) - 0.5, np.arange(len(planes) + 1) - 0.5, Mm, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat")
            for ip in range(len(planes)):
                for ig in range(len(Gs)):
                    if UN[ip, ig]:
                        a_.text(ig, ip, "u", ha="center", va="center", fontsize=8, color="r")
                    elif np.isfinite(M[ip, ig]):
                        a_.text(ig, ip, f"{M[ip, ig]:.3f}", ha="center", va="center", fontsize=7, color="w" if row == 0 else "k")
                        if row == 0 and best is not None and M[ip, ig] == best:
                            a_.add_patch(plt.Rectangle((ig - 0.5, ip - 0.5), 1, 1, fill=False, edgecolor="yellow", lw=2.5))
            a_.set_xticks(np.arange(len(Gs))); a_.set_xticklabels([f"{G:.0f}" for G in Gs], fontsize=8); a_.set_yticks(np.arange(len(planes))); a_.set_yticklabels(["no delay"] + [f"v {p[1:]} m/s" for p in planes[1:]], fontsize=8)
            a_.set_xlabel("G"); a_.set_title(f"beta/beta_H = {b:g}: {name}" + (" (u = unassessed, yellow = observed best)" if row == 0 else ""), fontsize=9); fig.colorbar(im, ax=a_, shrink=0.8)
    fig.suptitle("Coupling slice at alpha 1 (overnight extension) with the G 324 block-12 rows; one IC-1401 2100-s record per cell (saved records reused); SC Pearson 0.263, saved best 0.202 (two ICs)", fontsize=9); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "gslice_maps.pdf")); fig.savefig(os.path.join(OUT, "gslice_maps.png"), dpi=130); plt.close(fig)
    with open(os.path.join(OUT, "gslice_scores.csv"), "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=["beta_over_H", "plane", "G", "id", "status", "flagged_nodes", "W1", "W2", "mean_z_pearson", "mean_z_rmse"], extrasaction="ignore"); wtr.writeheader(); wtr.writerows(rows)
    with open(os.path.join(OUT, "gslice_scores.json"), "w") as fh:
        json.dump(dict(manifest={k: v for k, v in man.items() if k != "source_sha"}, rows=rows, references=dict(sc_pearson=0.262744, constant_mean_z_rmse=0.192051, saved_best_two_ic=0.202051)), fh, indent=1)
    print(json.dumps(dict(n=len(rows), assessed=sum(r["status"] == "assessed" for r in rows), unassessed=sum(r["status"] == "unassessed" for r in rows), missing=sum(r["status"] == "missing" for r in rows)), indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "queue":
        args = sys.argv[3:]; build_queue(sys.argv[2], args[args.index("--tau-file") + 1], args[args.index("--note") + 1] if "--note" in args else "pending")
    elif cmd == "run":
        run_main(sys.argv[2])
    elif cmd == "arm":
        arm(sys.argv[2])
    elif cmd == "maps":
        maps_main()
    else:
        raise SystemExit(__doc__)
