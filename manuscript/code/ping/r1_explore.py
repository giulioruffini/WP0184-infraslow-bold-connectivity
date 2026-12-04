"""Block 14: K's 12-hour exploration around the two delayed fit candidates (20 Oct 2026, 19:40, "I give you 12h of simulations.
Explore away ... scan alpha and velocity near the optimum, then we can check non-zero betas").

Imports the block-12/13 sources unchanged and runs as block 14 (own folder, own release) in sequential phases, scoring between
phases with the production scorer and choosing the next cells from the scores:

  phase 1  IC-1402 replications of the two delayed candidates and their matched zero-delay records (Kaiti's 19:35 recommendation)
  phase 2a alpha x beta x velocity scan of the magnitude region (K 19:50: "focus on RMSE rather than cc", "velocity needs to be
           high"): v in {8, 12, 15, 6} m/s, all four beta/beta_H levels, alpha in {0, 0.1, 0.2, 0.3}  (v = 5, 10, 20 exist from block 12)
  phase 2b the pattern region: alpha in {0.7, 0.8}, beta/beta_H in {-1, -1.5}, v in {6, 8, 12}
  phase 3  coupling check at the two best cells (lowest z-RMSE; highest cc with z-RMSE <= 0.25): G = 270 and 216 (Kaiti's choice)
  phase 4  IC-1402 replication of the two cells
Each phase is skipped when the deadline would be exceeded; nothing extends beyond the authorized window. One realization per cell
unless stated; all records at T = 2100 s, IC 1401 unless stated, MICA-MICs lengths, two workers.

  R1_FIT_BLOCK=block14 python3 r1_explore.py run notes/2026-10-20_klaus_explore/release.md <release-commit> [hours]
  python3 r1_explore.py plan   (build and check the phase-1/2 queue without running)
"""
import glob
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import r1_core as rc, r1_store as rs, r1_stage3 as s3, r1_stage3b as s3b, r1_fc_score_saved as fs, r1_delay as rd, r1_grid as rg  # noqa: E402

BLOCK14 = "block14"; FIT = s3b.FIT_DIR; OUT = os.path.join(FIT, BLOCK14)
TAU_FILE = os.path.join(rc.ROOT, "manuscript", "code", "data", "lengths_mics", "lengths_mics_aparc82.npz")
G324 = s3b.BLOCK9_G; G270 = G324 * 270.0 / 324.0; G216 = G324 * 216.0 / 324.0
IC1, IC2 = 1401, 1402
CAND = [dict(alpha=0.7, bov=-1.0, v=5.0), dict(alpha=0.1, bov=0.0, v=10.0)]            # the two delayed candidates of block 12
VELS_2A = (8.0, 12.0, 15.0, 6.0); ALPHAS_2A = (0.0, 0.1, 0.2, 0.3); BETAS = (0.0, -0.5, -1.0, -1.5)
VELS_2B = (6.0, 8.0, 12.0); ALPHAS_2B = (0.7, 0.8); BETAS_2B = (-1.0, -1.5)
VELS_SAVED = (5.0, 10.0, 20.0); RMSE_PLAUSIBLE = 0.25
SEC_PER_RECORD_WALL = 420.0      # two workers: a delayed record charges ~800 s, so ~410 s of wall per record (block 12/13 medians)
KEYS = ("kind", "alpha", "beta_over_H", "ell", "G", "ic", "ic_set", "dt", "T", "noise", "mu", "variant", "map_id")


class Setup:
    def __init__(self):
        self.S = s3.setup(); self.charts = {}

    def chart(self, bov):
        if bov not in self.charts:
            _, ch, ics = s3b.setup_auto(bov, (IC1, IC2), S=self.S); self.charts[bov] = (ch, ics)
        return self.charts[bov]

    def case(self, alpha, bov, v, G=G324, ic=IC1):
        ch, ics = self.chart(bov)
        if v is None:
            c = s3b.general_case(self.S, ch, ics, alpha, bov, G, ic, s3b.T_LONG, s3b.WIN_LONG, s3b.NORM_LONG, "longpc"); return dict(worker="stage3b", case=c)
        c = rd.delay_case(self.S, {bov: (ch, ics)}, alpha, bov, G, ic, TAU_FILE, v, "longpc", snapshots=False); return dict(worker="delay", case=c)


def saved_ids():
    return {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(FIT, "block*", "records", "*.npz"))}


def saved_keys():
    keys = {}
    for p in glob.glob(os.path.join(FIT, "block*", "records", "*_dt0.25ms.json")):
        if p.endswith("_retention.json"):
            continue
        c = json.load(open(p)).get("meta", {}).get("case") or {}
        if c:
            keys.setdefault(fs.setting_key({k: c.get(k) for k in KEYS}), []).append(os.path.basename(p)[:-5])
    return keys


def dedupe(queue, label):
    ids = saved_ids(); out = []; seen = set()
    for q in queue:
        cid = q["case"]["id"]
        if cid in ids or cid in seen:
            continue
        seen.add(cid); q["case"].update(block_intended=BLOCK14, phase=label); out.append(q)
    return out


def phase1(st):
    q = []
    for c in CAND:
        q.append(st.case(c["alpha"], c["bov"], c["v"], ic=IC2)); q.append(st.case(c["alpha"], c["bov"], None, ic=IC2))
    return dedupe(q, "phase1_ic1402")


def phase2a(st):
    q = []
    for v in VELS_2A:
        for bov in BETAS:
            for a in ALPHAS_2A:
                q.append(st.case(a, bov, v))
    return dedupe(q, "phase2a_magnitude_region")


def phase2b(st):
    q = []
    for v in VELS_2B:
        for bov in BETAS_2B:
            for a in ALPHAS_2B:
                q.append(st.case(a, bov, v))
    return dedupe(q, "phase2b_pattern_region")


def record_scores():
    """Per-record window-mean BOLD z-Pearson and z-RMSE from the block's scorer output (all blocks' records)."""
    sc = json.load(open(os.path.join(OUT, "scores", "fc_saved_scores.json")))["native"]; out = {}
    for rid, r in sc.items():
        ws = r["windows"]; b = [ws[w]["bold"] for w in sorted(ws)]
        if any(x.get("status") != "ok" or x.get("flagged_nodes", 0) > 0 or x.get("z_pearson") is None for x in b):
            out[rid] = dict(assessed=False, case=r); continue
        out[rid] = dict(assessed=True, pearson=float(np.mean([x["z_pearson"] for x in b])), rmse=float(np.mean([x["z_rmse"] for x in b])), case=r)
    return out


def case_of(rid):
    for p in glob.glob(os.path.join(FIT, "block*", "records", rid + ".json")):
        return json.load(open(p)).get("meta", {}).get("case") or {}
    return {}


def pick_best(ledger):
    """The lowest-z-RMSE delayed cell and the highest-cc cell with z-RMSE <= RMSE_PLAUSIBLE among the block-14 phase-2 records and
    the two block-12 candidates (IC 1401, G 324, single realizations). K 19:50: the magnitude readout leads."""
    rsco = record_scores(); own = {os.path.basename(p)[:-4] for p in glob.glob(os.path.join(OUT, "records", "*.npz"))}
    pool = []
    for rid, r in rsco.items():
        if not r["assessed"]:
            continue
        c = r["case"]
        if c.get("ic") != IC1 or not str(c.get("variant") or "").startswith("delayv") or abs(float(c.get("G", 0)) - G324) > 1e-6:
            continue
        if rid in own or any(abs(float(c["alpha"]) - k["alpha"]) < 1e-9 and float(c["beta_over_H"]) == k["bov"] and c["variant"] == f"delayv{k['v']:g}" for k in CAND):
            pool.append(dict(id=rid, alpha=float(c["alpha"]), bov=float(c["beta_over_H"]), v=float(c["variant"][6:]), pearson=r["pearson"], rmse=r["rmse"]))
    pool.sort(key=lambda d: d["rmse"]); best_rmse = pool[0] if pool else None
    pl = sorted([d for d in pool if d["rmse"] <= RMSE_PLAUSIBLE], key=lambda d: -d["pearson"]); best_cc_pl = pl[0] if pl else None
    ledger.add(kind="selection", pool_by_rmse=pool[:12], best_rmse=best_rmse, best_cc_plausible=best_cc_pl)
    sel = [best_rmse] if best_rmse else []
    if best_cc_pl and (not best_rmse or best_cc_pl["id"] != best_rmse["id"]):
        sel.append(best_cc_pl)
    return sel


def phase3(st, sel):
    q = []
    for d in sel:
        for G in (G270, G216):
            q.append(st.case(d["alpha"], d["bov"], d["v"], G=G))
    return dedupe(q, "phase3_G")


def phase4(st, sel):
    return dedupe([st.case(d["alpha"], d["bov"], d["v"], ic=IC2) for d in sel], "phase4_ic1402")


def check_queue(queue):
    ids = [q["case"]["id"] for q in queue]; keys = [fs.setting_key({k: q["case"].get(k) for k in KEYS}) for q in queue]
    chk = dict(n=len(queue), n_no_delay=sum(q["worker"] == "stage3b" for q in queue), n_delayed=sum(q["worker"] == "delay" for q in queue),
               ids_distinct=len(set(ids)) == len(ids), no_id_collides_with_saved=not (set(ids) & saved_ids()),
               delays_validated=all(q["case"]["delays"]["n_substep"] == 0 and q["case"]["delays"]["missing_length_on_active_edge"] == 0 for q in queue if q["worker"] == "delay"),
               snapshot_flags=sum(bool(q["case"].get("snapshots_1ms")) for q in queue), keys_distinct_within_ic=len(set(zip(keys, [q["case"]["ic"] for q in queue]))) == len(queue))
    chk["pass_all"] = bool(chk["ids_distinct"] and chk["no_id_collides_with_saved"] and chk["delays_validated"] and chk["snapshot_flags"] == 0 and chk["keys_distinct_within_ic"])
    return chk


def fits(queue, t_end, ledger, label):
    need = len(queue) * SEC_PER_RECORD_WALL + 300.0; ok = time.time() + need <= t_end
    ledger.add(kind="phase_plan", phase=label, n=len(queue), est_s=need, remaining_s=t_end - time.time(), launched=ok)
    return ok


def run_phase(st, queue, label, ledger, t_end):
    if not queue:
        ledger.add(kind="phase_skipped", phase=label, reason="nothing to run"); return {}
    chk = check_queue(queue)
    if not chk["pass_all"]:
        raise RuntimeError(f"{label}: queue check failed {chk}")
    if not fits(queue, t_end, ledger, label):
        ledger.add(kind="phase_skipped", phase=label, reason="deadline"); return {}
    with open(os.path.join(OUT, f"queue_{label}.json"), "w") as fh:
        json.dump(dict(check=chk, queue=queue), fh, indent=1, default=str)
    done = rg.run_queue(queue, ledger, f"{BLOCK14}_{label}")
    s3b.score_main(ledger)
    return done


def run_main(release_note, release_commit, hours):
    if s3b.BLOCK != BLOCK14:
        raise RuntimeError("run needs R1_FIT_BLOCK=block14")
    os.makedirs(OUT, exist_ok=True); ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time(); t_end = t_open + hours * 3600.0
    ledger.add(kind="block_open", block=f"fit_{BLOCK14}", release=s3b.RELEASE, note=release_note, note_commit=release_commit, hours=hours, t0=t_open, t_end=t_end,
               git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), pins=s3b.pins(), workers=s3b.WORKERS, free_gb=s3b.free_gb(),
               tau_file=os.path.relpath(TAU_FILE, rc.ROOT), tau_file_sha=rc.sha(TAU_FILE), phys_mem_gb=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9,
               source_sha=dict((os.path.relpath(f, rc.ROOT), rc.sha(f)) for f in (os.path.join(HERE, n) for n in ("r1_explore.py", "r1_grid.py", "r1_delay.py", "r1_stage3b.py", "r1_variants.py", "r1_core.py", "r1_stage3.py"))))
    cpath = os.path.join(OUT, "checks.json"); chk = json.load(open(cpath)) if os.path.exists(cpath) else s3b.checks_main()
    if not chk.get("pass_all"):
        raise RuntimeError(f"checks failed: {chk['checks']}")
    st = Setup()
    run_phase(st, phase1(st), "phase1_ic1402", ledger, t_end)
    run_phase(st, phase2a(st), "phase2a_magnitude_region", ledger, t_end)
    run_phase(st, phase2b(st), "phase2b_pattern_region", ledger, t_end)
    sel = pick_best(ledger)
    run_phase(st, phase3(st, sel), "phase3_G", ledger, t_end)
    run_phase(st, phase4(st, sel), "phase4_ic1402", ledger, t_end)
    if not os.path.exists(os.path.join(OUT, "scores", "fc_saved_scores.json")):
        s3b.score_main(ledger)
    try:
        maps_main()
    except Exception as e:  # maps must not lose the block
        ledger.add(kind="maps_failed", error=repr(e))
    ledger.add(kind="block_done", block=f"fit_{BLOCK14}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), output_bytes=rs.dir_bytes(os.path.join(OUT, "records")))
    print("block done", time.time() - t_open)


def maps_main():
    """alpha x velocity maps of the per-record z-RMSE (first row) and cc (second row) at each receptor level (IC 1401, G 324),
    block-12 planes included; z-RMSE leads (K 19:50)."""
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rsco = record_scores(); vels = sorted(set(VELS_2A) | set(VELS_2B) | set(VELS_SAVED)); rows = []
    for rid, r in rsco.items():
        c = r["case"]
        if c.get("ic") != IC1 or abs(float(c.get("G") or 0) - G324) > 1e-6 or c.get("map_id") or c.get("noise"):   # G is None on records without a coupling field
            continue
        var = str(c.get("variant") or ""); v = float(var[6:]) if var.startswith("delayv") else 0.0
        if var and not var.startswith("delayv"):
            continue
        rows.append(dict(id=rid, alpha=float(c["alpha"]), bov=float(c["beta_over_H"]), v=v, assessed=r["assessed"], pearson=r.get("pearson"), rmse=r.get("rmse")))
    json.dump(rows, open(os.path.join(OUT, "explore_scores.json"), "w"), indent=1)
    alphas = sorted(set(ALPHAS_2A) | set(ALPHAS_2B) | {0.4, 0.5, 0.6, 0.9, 1.0})
    fig, axes = plt.subplots(2, len(BETAS), figsize=(17, 8))
    for j, bov in enumerate(BETAS):
        for i, (key, cmap, lab) in enumerate((("rmse", "magma_r", "z-RMSE"), ("pearson", "viridis", "cc"))):
            ax = axes[i, j]; M = np.full((len(alphas), len(vels) + 1), np.nan)
            for r in rows:
                if r["bov"] != bov or not r["assessed"]:
                    continue
                if any(abs(r["alpha"] - a) < 1e-9 for a in alphas):
                    ia = [k for k, a in enumerate(alphas) if abs(r["alpha"] - a) < 1e-9][0]; iv = 0 if r["v"] == 0 else vels.index(r["v"]) + 1
                    M[ia, iv] = r[key]
            im = ax.imshow(M, cmap=cmap, aspect="auto", origin="lower", vmin=(0 if key == "pearson" else 0.19), vmax=(0.3 if key == "pearson" else 0.7))
            for ia in range(M.shape[0]):
                for iv in range(M.shape[1]):
                    if np.isfinite(M[ia, iv]):
                        ax.text(iv, ia, f"{M[ia, iv]:.2f}", ha="center", va="center", fontsize=6, color="w" if (key == "pearson") == (M[ia, iv] < 0.15) else "k")
            ax.set_xticks(range(len(vels) + 1)); ax.set_xticklabels(["none"] + [f"{v:g}" for v in vels]); ax.set_yticks(range(len(alphas))); ax.set_yticklabels([f"{a:g}" for a in alphas])
            ax.set_xlabel("conduction velocity v (m/s)", fontsize=8); ax.set_ylabel("compensation α", fontsize=8); ax.tick_params(labelsize=7); ax.set_title(f"β/β_H = {bov:g}: {lab}", fontsize=9)
            fig.colorbar(im, ax=ax, shrink=0.8)
    fig.suptitle("Blocks 12 and 14: α × v at each β/β_H (IC 1401, G = 324, one record per cell; blank = not run or unassessed); z-RMSE above, cc below", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "explore_maps.pdf")); fig.savefig(os.path.join(OUT, "explore_maps.png"), dpi=150)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "plan":
        st = Setup(); q1 = phase1(st); q2 = phase2a(st); q3 = phase2b(st)
        print("phase1", json.dumps(check_queue(q1))); print("phase2a", json.dumps(check_queue(q2))); print("phase2b", json.dumps(check_queue(q3)))
        print("ids", [q["case"]["id"] for q in q1] + [q["case"]["id"] for q in q2][:4], "...")
        print("estimated wall h for phases 1-2", round((len(q1) + len(q2) + len(q3)) * SEC_PER_RECORD_WALL / 3600, 2))
    elif cmd == "run":
        run_main(sys.argv[2], sys.argv[3], float(sys.argv[4]) if len(sys.argv) > 4 else 12.0)
    elif cmd == "maps":
        maps_main()
    else:
        raise SystemExit("plan | run <note> <commit> [hours] | maps")
