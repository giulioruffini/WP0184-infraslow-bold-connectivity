"""Parameter grid around the best fit (K, 19 Oct 18:08): compensation alpha 0 to 1 in steps of 0.1, receptor gain beta/beta_H on
the saved ladder levels, and conduction delays (none, or fiber-length delays tau_ij = L_ij / v at a few velocities), at G 324.0117,
IC 1401, 2100 s, the production objective. Saved IC-1401 records at grid points are reused, not rerun. No-delay cases run through
the frozen r1_stage3b worker; delayed cases through r1_delay. Maps: alpha x beta heatmaps of the mean BOLD z-Pearson and z-RMSE
per delay plane, and the alpha profile at each beta across planes; every assessed value is shown, unassessed points marked.

    R1_FIT_BLOCK=block12 ../.venv/bin/python r1_grid.py queue queue.json --tau-file <npz> --velocities 10,5 [--betas 0,-0.5,-1,-1.5] [--no-delay-only] [--snapshots a1_b-1.5]
    R1_FIT_BLOCK=block12 ../.venv/bin/python r1_grid.py run queue.json
    R1_FIT_BLOCK=block12 ../.venv/bin/python r1_grid.py maps
"""
import csv, glob, json, os, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_fc_score_saved as fs, r1_delay as rd

ALPHAS = [round(0.1 * i, 1) for i in range(11)]; BETAS = [0.0, -0.5, -1.0, -1.5]; G = s3b.BLOCK9_G; IC = 1401; ELL = 0.45
OUT = s3b.OUT; FIT = s3b.FIT_DIR


def saved_points():
    """Saved IC-1401 autonomous records at G 324 on the original map without variant: {(alpha, bov): stem}."""
    pts = {}
    for p in glob.glob(os.path.join(FIT, "block*", "records", "*_dt0.25ms.json")):
        if p.endswith("_retention.json"):
            continue
        c = json.load(open(p)).get("meta", {}).get("case") or {}
        if c.get("kind") == "autonomous" and c.get("ic") == IC and abs(float(c.get("G", 0)) - G) < 1e-6 and not c.get("variant") and not c.get("map_id") and c.get("parent_mu") is None and c.get("ic_set") is None:
            pts[(round(float(c["alpha"]), 2), round(float(c.get("beta_over_H", 0.0)), 2))] = os.path.basename(p)[:-5]
    return pts


def build_queue(out_path, tau_file=None, velocities=(), betas=BETAS, alphas=ALPHAS, no_delay_only=False, snapshot_points=((1.0, -1.5),)):
    S = s3.setup(); charts = {}
    for bov in betas:
        _, ch, ics = s3b.setup_auto(bov, (IC,), S=S); charts[bov] = (ch, ics)
    saved = saved_points(); queue = []; reused = {}
    for bov in betas:
        for a in alphas:
            key = (round(a, 2), round(bov, 2))
            if key in saved:
                reused[f"a{a:g}_b{bov:g}"] = saved[key]; continue
            c = s3b.general_case(S, charts[bov][0], charts[bov][1], a, bov, G, IC, s3b.T_LONG, s3b.WIN_LONG, s3b.NORM_LONG, "longpc"); queue.append(dict(worker="stage3b", case=c))
    if not no_delay_only:
        if tau_file is None or not velocities:
            raise RuntimeError("delayed planes need --tau-file and --velocities")
        for v in velocities:
            for bov in betas:
                for a in alphas:
                    snap = any(abs(a - sa) < 1e-9 and abs(bov - sb) < 1e-9 for sa, sb in snapshot_points)
                    c = rd.delay_case(S, charts, a, bov, G, IC, tau_file, v, "longpc", snapshots=snap); queue.append(dict(worker="delay", case=c))
    # Inspect delayed counterparts of the saved best early, then complete every plane.
    anchors = [q for q in queue if q["worker"] == "delay" and q["case"].get("snapshots_1ms")]
    queue = anchors + [q for q in queue if not (q["worker"] == "delay" and q["case"].get("snapshots_1ms"))]
    ids = [q["case"]["id"] for q in queue]
    if len(set(ids)) != len(ids):
        raise RuntimeError("duplicate case ids in the queue")
    man = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), alphas=alphas, betas=betas, velocities=list(velocities), G=G, ic=IC, tau_file=(os.path.relpath(tau_file, rc.ROOT) if tau_file else None), tau_file_sha=(rc.sha(tau_file) if tau_file else None),
               n_new=len(queue), n_new_no_delay=sum(q["worker"] == "stage3b" for q in queue), n_new_delayed=sum(q["worker"] == "delay" for q in queue), reused=reused, snapshot_points=[list(x) for x in snapshot_points], order="delayed snapshot anchors, new no-delay cases, remaining delayed planes in velocity order", release=s3b.RELEASE, block=s3b.BLOCK)
    with open(out_path, "w") as fh:
        json.dump(dict(manifest=man, queue=queue), fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in man.items() if k != "reused"}, indent=1)); print("reused", len(reused)); return man


def run_queue(queue, ledger, label):
    """r1_stage3b.run_queue with a per-case worker script (frozen r1_stage3b for no-delay cases, r1_delay for delayed cases)."""
    os.makedirs(os.path.join(OUT, "cases"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1", R1_FIT_BLOCK=s3b.BLOCK)
    script = {"stage3b": os.path.join(HERE, "r1_stage3b.py"), "delay": os.path.join(HERE, "r1_delay.py")}
    pending = []
    for q in queue:
        c = q["case"]; cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if not os.path.exists(cp):
            with open(cp, "w") as fh:
                json.dump(c, fh, indent=1, default=str)
        rp = os.path.join(OUT, "results", c["id"] + ".json")
        if os.path.exists(os.path.join(OUT, "records", c["id"] + ".npz")) and os.path.exists(rp) and json.load(open(rp)).get("status") == "ok":
            ledger.add(kind="job_skipped", job=c["id"], note="archive present from an earlier run of this block"); continue
        pending.append((c, cp, script[q["worker"]]))
    running = {}; done = {}; t_phase = time.time(); ledger.add(kind="phase_open", phase=label, n_cases=len(pending), t0=t_phase)
    while pending or running:
        while pending and len(running) < s3b.WORKERS:
            if s3b.free_gb() < s3b.MIN_FREE_GB:
                ledger.add(kind="wait_disk", free_gb=s3b.free_gb()); time.sleep(30)
                if s3b.free_gb() < s3b.MIN_FREE_GB and not running:
                    raise RuntimeError(f"free disk below {s3b.MIN_FREE_GB} GB with nothing running")
                break
            c, cp, scr = pending.pop(0); logf = open(os.path.join(OUT, "logs", c["id"] + ".log"), "w")
            pr = subprocess.Popen([sys.executable, scr, "record", cp], cwd=HERE, env=env, stdout=logf, stderr=subprocess.STDOUT)
            running[c["id"]] = dict(proc=pr, log=logf, t0=time.time()); ledger.add(kind="job_start", job=c["id"], pid=pr.pid, worker=os.path.basename(scr), t0=running[c["id"]]["t0"], free_gb=s3b.free_gb())
        time.sleep(5)
        for cid in list(running):
            r = running[cid]; rcode = r["proc"].poll()
            if rcode is None:
                continue
            r["log"].close(); wall = time.time() - r["t0"]; rp = os.path.join(OUT, "results", cid + ".json")
            res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=f"no result file, exit code {rcode}")
            ledger.add(kind="job_done" if res.get("status") == "ok" else "job_failed", job=cid, charged_s=wall, wall_s=wall, exit_code=rcode, run_s=res.get("run_s"), analysis_s=res.get("analysis_s"),
                       output_bytes=res.get("archive_bytes", 0), scratch_bytes=res.get("scratch_bytes"), rss_bytes=res.get("peak_rss_bytes"), error=res.get("error"), free_gb=s3b.free_gb())
            done[cid] = res; del running[cid]
    ledger.add(kind="phase_done", phase=label, t0=t_phase, t1=time.time(), n_ok=sum(1 for v in done.values() if v.get("status") == "ok"), n_failed=sum(1 for v in done.values() if v.get("status") != "ok"))
    return done


def run_main(queue_path):
    Q = json.load(open(queue_path)); os.makedirs(OUT, exist_ok=True); ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time()
    ledger.add(kind="block_open", block=f"fit_{s3b.BLOCK}", release=s3b.RELEASE, t0=t_open, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), pins=s3b.pins(),
               free_gb=s3b.free_gb(), phys_mem_gb=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, workers=s3b.WORKERS, queue=os.path.relpath(queue_path, rc.ROOT), queue_sha=rc.sha(queue_path), manifest=Q["manifest"])
    cpath = os.path.join(OUT, "checks.json"); chk = json.load(open(cpath)) if os.path.exists(cpath) else s3b.checks_main()
    if not chk.get("pass_all"):
        raise RuntimeError(f"checks failed: {chk['checks']}")
    run_queue(Q["queue"], ledger, f"{s3b.BLOCK}_grid")
    s3b.score_main(ledger)
    maps_main()
    ledger.add(kind="block_done", block=f"fit_{s3b.BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), output_bytes=rs.dir_bytes(os.path.join(OUT, "records")))
    print("block done", time.time() - t_open)


def grid_ids(man):
    """(plane, v, alpha, bov) -> record stem, from the manifest (reused saved stems plus the queued ids)."""
    ids = {}
    for key, stem in man["reused"].items():
        a, b = key.split("_b"); ids[("none", None, float(a[1:]), float(b))] = stem
    for a in man["alphas"]:
        for b in man["betas"]:
            ids.setdefault(("none", None, a, b), f"s3b_longpc_a{a:g}_b{b:g}_ell{ELL:g}_ic{IC}_dt0.25ms")
            for v in man["velocities"]:
                ids[(f"v{v:g}", v, a, b)] = f"s3b_longpcdelayv{v:g}_a{a:g}_b{b:g}_ell{ELL:g}_ic{IC}_dt0.25ms"
    return ids


def maps_main():
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    man = json.load(open(os.path.join(OUT, "ledger.json")))["rows"][0]["manifest"] if os.path.exists(os.path.join(OUT, "ledger.json")) else None
    if man is None:
        raise RuntimeError("no ledger with a manifest in the block folder")
    SC = json.load(open(os.path.join(OUT, "scores", "fc_saved_scores.json")))["native"]; ids = grid_ids(man); planes = ["none"] + [f"v{v:g}" for v in man["velocities"]]
    A = np.array(man["alphas"]); B = np.array(man["betas"]); rows = []; Z = {pl: np.full((B.size, A.size), np.nan) for pl in planes}; RM = {pl: np.full((B.size, A.size), np.nan) for pl in planes}; UN = {pl: np.zeros((B.size, A.size), bool) for pl in planes}
    for (pl, v, a, b), stem in ids.items():
        r = SC.get(stem); ia = int(np.argmin(np.abs(A - a))); ib = int(np.argmin(np.abs(B - b)))
        if r is None:
            rows.append(dict(plane=pl, velocity=v, alpha=a, beta_over_H=b, id=stem, status="missing")); continue
        w = r["windows"]; fl = sum(w[s]["bold"].get("flagged_nodes", 0) for s in w); zs = [w[s]["bold"].get("z_pearson") for s in sorted(w)]; rm = [w[s]["bold"].get("z_rmse") for s in sorted(w)]
        ok = (len(w) == 2 and fl == 0 and all(z is not None and np.isfinite(z) for z in zs)
              and all(r is not None and np.isfinite(r) for r in rm)
              and all(w[s]["bold"].get("status") == "ok" and w[s]["bold"].get("bold_unassessed_nodes", 0) == 0 for s in w))
        rows.append(dict(plane=pl, velocity=v, alpha=a, beta_over_H=b, id=stem, status="assessed" if ok else "unassessed", flagged_nodes=fl, W1=zs[0], W2=zs[1] if len(zs) > 1 else None, mean_z_pearson=(float(np.mean(zs)) if ok else None), mean_z_rmse=(float(np.mean(rm)) if ok else None),
                         reused=("saved" if stem in man["reused"].values() else "new")))
        if ok:
            Z[pl][ib, ia] = np.mean(zs); RM[pl][ib, ia] = np.mean(rm)
        else:
            UN[pl][ib, ia] = True
    with open(os.path.join(OUT, "grid_scores.csv"), "w", newline="") as fh:
        wtr = csv.DictWriter(fh, fieldnames=["plane", "velocity", "alpha", "beta_over_H", "id", "status", "flagged_nodes", "W1", "W2", "mean_z_pearson", "mean_z_rmse", "reused"], extrasaction="ignore"); wtr.writeheader(); wtr.writerows(rows)
    with open(os.path.join(OUT, "grid_scores.json"), "w") as fh:
        json.dump(dict(manifest=man, rows=rows, references=dict(sc_pearson=0.262744, constant_mean_z_rmse=0.192051, saved_best_two_ic=0.202051)), fh, indent=1)
    best = sorted([r for r in rows if r["status"] == "assessed"], key=lambda r: -r["mean_z_pearson"])[:10]
    finite_z = np.concatenate([m[np.isfinite(m)] for m in Z.values()])
    finite_rm = np.concatenate([m[np.isfinite(m)] for m in RM.values()])
    z_limits = (min(0.0, float(finite_z.min())) if finite_z.size else 0.0, max(0.262744, float(finite_z.max())) if finite_z.size else 0.262744)
    rm_limits = (min(0.192051, float(finite_rm.min())) if finite_rm.size else 0.192051, max(0.35, float(finite_rm.max())) if finite_rm.size else 0.35)
    n = len(planes); fig, ax = plt.subplots(2, n, figsize=(4.2 * n + 1, 7.2), squeeze=False)
    for k, pl in enumerate(planes):
        for row, (M, name, cmap, vmin, vmax) in enumerate(((Z, "FC-target Pearson", "viridis", *z_limits), (RM, "FC-target z-RMSE", "magma_r", *rm_limits))):
            a_ = ax[row, k]; m_ = M[pl]; im = a_.pcolormesh(np.arange(A.size + 1) - 0.5, np.arange(B.size + 1) - 0.5, m_, cmap=cmap, vmin=vmin, vmax=vmax, shading="flat")
            fin = np.isfinite(m_)
            if fin.sum() >= 4 and np.ptp(m_[fin]) > 0:
                try:
                    a_.contour(np.arange(A.size), np.arange(B.size), np.ma.masked_invalid(m_), levels=6, colors="w", linewidths=0.6, corner_mask=False)
                except Exception:
                    pass
            for ib in range(B.size):
                for ia in range(A.size):
                    if UN[pl][ib, ia]:
                        a_.text(ia, ib, "u", ha="center", va="center", fontsize=7, color="r")
                    elif np.isfinite(m_[ib, ia]):
                        a_.text(ia, ib, f"{m_[ib, ia]:.2f}", ha="center", va="center", fontsize=6, color="w" if row == 0 else "k")
                    else:
                        a_.text(ia, ib, "m", ha="center", va="center", fontsize=7, color="gray")
            if best and best[0]["plane"] == pl:
                ia = int(np.argmin(np.abs(A - best[0]["alpha"]))); ib = int(np.argmin(np.abs(B - best[0]["beta_over_H"])))
                a_.add_patch(Rectangle((ia - 0.47, ib - 0.47), 0.94, 0.94, fill=False, edgecolor="yellow", linewidth=2.5))
            a_.set_xticks(np.arange(A.size)); a_.set_xticklabels([f"{a:g}" for a in A], fontsize=7); a_.set_yticks(np.arange(B.size)); a_.set_yticklabels([f"{b:g}" for b in B], fontsize=7)
            a_.set_xlabel("compensation alpha"); a_.set_ylabel("beta / beta_H"); a_.set_title("no delay" if pl == "none" else f"fiber-length delays, v = {pl[1:]} m/s", fontsize=9)
            fig.colorbar(im, ax=a_, shrink=0.8, label=name if k == n - 1 else None)
    fig.suptitle("G 324, IC 1401, one 2100-s record per point; target-matched z, scores averaged over two windows\nSC Pearson 0.263; constant-mean RMSE 0.192; saved same-IC center Pearson 0.1794\nYellow: highest assessed grid Pearson; u: unassessed; m: missing. Contours connect assessed cells only.", fontsize=10); fig.tight_layout()
    fig.savefig(os.path.join(OUT, "grid_maps.pdf")); fig.savefig(os.path.join(OUT, "grid_maps.png"), dpi=130); plt.close(fig)
    fig, ax = plt.subplots(1, B.size, figsize=(4.0 * B.size, 3.6), squeeze=False)
    for ib, b in enumerate(B):
        for pl in planes:
            ax[0, ib].plot(A, Z[pl][ib], marker="o", ms=3, label=("no delay" if pl == "none" else f"v = {pl[1:]} m/s"))
        ax[0, ib].axhline(0.262744, color="gray", ls=":", lw=0.8, label="SC reference"); ax[0, ib].set_title(f"beta/beta_H = {b:g}", fontsize=9); ax[0, ib].set_xlabel("alpha"); ax[0, ib].set_ylabel("mean z-Pearson"); ax[0, ib].grid(alpha=0.3); ax[0, ib].legend(fontsize=7)
        ax[0, ib].set_xlim(-0.02, 1.02); ax[0, ib].set_xticks(np.linspace(0, 1, 6))
        pad = 0.05 * (z_limits[1] - z_limits[0]); ax[0, ib].set_ylim(z_limits[0] - pad, z_limits[1] + pad)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "grid_profiles.pdf")); fig.savefig(os.path.join(OUT, "grid_profiles.png"), dpi=130); plt.close(fig)
    print(json.dumps(dict(n_points=len(rows), assessed=sum(r["status"] == "assessed" for r in rows), unassessed=sum(r["status"] == "unassessed" for r in rows), missing=sum(r["status"] == "missing" for r in rows), top10=best), indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "queue":
        args = sys.argv[3:]; tau = args[args.index("--tau-file") + 1] if "--tau-file" in args else None
        vels = [float(x) for x in args[args.index("--velocities") + 1].split(",")] if "--velocities" in args else []
        betas = [float(x) for x in args[args.index("--betas") + 1].split(",")] if "--betas" in args else BETAS
        build_queue(sys.argv[2], tau_file=tau, velocities=vels, betas=betas, no_delay_only="--no-delay-only" in args)
    elif cmd == "run":
        run_main(sys.argv[2])
    elif cmd == "maps":
        maps_main()
    else:
        raise SystemExit(__doc__)
