"""R1 fixed-step native FC calibration, block 1 (Kaiti's first_queue.md at 86d8b78 under K's 0.25-ms decision of 18 Oct 2026).

Queue
  A  12 short autonomous records: mu = +4 parent, beta = 0, ell = G h0 in {0.1, 0.3, 0.9}, alpha in {0, 1}, ICs 1401/1402,
     300 s with windows [100,200) and [200,300); the Stage-3 initial-state construction (same chart and PCG64 draws).
  B  up to 8 long autonomous records at the settings selected per alpha among the 0.25-ms short records (existing
     ell 0.003/0.01/0.03 and A): best target-matched Pearson and best z-RMSE of the mean of the W1/W2 ensemble scores;
     if they coincide the next-best distinct Pearson; ties by the other score, then lower G. 100 s discard, windows
     [100,1100) and [1100,2100).
  C  up to 16 long noisy subcritical records: mu = -4 parent, beta = 0, two G per alpha selected from the stationary
     linear atlas scores by the same rule, c in {1, 10}, seeds 4101/4102, sigma_input = c 0.0286458157512 / sqrt(k).
     Gaussian step-average input w = sigma dW/dt (dW ~ N(0, dt) per region and step, PCG64(seed), sequential) added to
     the input port at all four RK4 stages, and the same w filtered into the direct-drive observation; start at the saved
     coupled equilibrium with the physical filter initialization. This defines a fixed-step model; no convergence claim.
Checks (minutes): the zero-noise kernel reproduces r1_core.run_native bitwise; one-millisecond noisy RK4 from a coupled
equilibrium matches the RK4 recurrence of the linear field to first order in sigma; the Stage-3 initial states and chart
are reproduced; the scoring baselines reproduce. Two workers (child processes, one BLAS thread each), a wall-time ledger,
free-disk check before every launch, failed runs preserved with their scratch. No caps ceremony, no controls, no gates.

Block 2 (Kaiti's second_queue.md at 4dba715): eight long autonomous records at ell in {0.45, 0.6}, alpha in {0, 1}, ICs
1401/1402, same state construction, kernel, observation and scoring as block 1; a new output directory (block2), block 1
preserved and its long records scored and plotted beside the new ones. Select the block with R1_FIT_BLOCK=block2.

Block 3 (Kaiti's third_queue.md at f8a2483): eight long autonomous records with signed receptor heterogeneity
beta/beta_H in {-0.5, +0.5} at (alpha 1, ell 0.45) and (alpha 0, ell 0.6), ICs 1401/1402, the Stage-3 chart and
initial-state construction at each beta; two long noisy records at mu = -4, alpha 1, ell 0.6, c = 100; two long noisy
records at mu = -1, alpha 1, G = 107.6, c = 100, on the homogeneous compensated equilibrium built algebraically with the
Stage-2 field (its leading eigenvalue recorded; an unstable equilibrium stops the block). Seeds 4101/4102. Changed-setup
checks go to block3/checks_setup.json; block-1 and block-2 records are scored and plotted beside the new ones.

    ../.venv/bin/python r1_stage3b.py check | run | score | record <case.json>
    R1_FIT_BLOCK=block2 ../.venv/bin/python r1_stage3b.py run2 | score
    R1_FIT_BLOCK=block3 ../.venv/bin/python r1_stage3b.py run3 | score
"""
import glob, json, os, shutil, subprocess, sys, time, traceback
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")                      # one thread per worker, set before numpy and numba load
import numpy as np
from numba import njit

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import nodes, network_compare as nk, noise_compare as nc, sampler_nb as sn, network82_het as het, normal_form as nf
import r1_core as rc, r1_queue as rq, r1_observe as ro, r1_store as rs, r1_stage3 as s3, r1_fc_score_saved as fs
import network82_calib as cal

BLOCK = os.environ.get("R1_FIT_BLOCK", "block1")                 # block1 (first_queue.md) ... block4 (fourth_queue.md)
RELEASE = {"block1": "86d8b78", "block2": "4dba715", "block3": "f8a2483", "block4": "c0e69da", "block5": "ce7a717", "block6": "d20fdd4", "block7": "8582acf", "block8": "ecb495c", "block9": "3c4b9b0", "block10": "cf5e5cd", "block11": "7f28e2b",
           "block12": "4764e8b", "block13": "877e477", "block14": "2090656"}[BLOCK]                                   # block 12: K's alpha x beta x delay grid (r1_grid.py)
QUEUE_DOC = {"block1": "first_queue.md", "block2": "second_queue.md", "block3": "third_queue.md", "block4": "fourth_queue.md", "block5": "fifth_queue.md", "block6": "sixth_queue.md",
             "block7": "seventh_queue.md (notes/2026-10-19_kaiti_fit_review)", "block8": "eighth_queue.md (notes/2026-10-19_kaiti_fit_review)", "block9": "ninth_queue.md (notes/2026-10-19_kaiti_fit_next)", "block10": "tenth_queue.md (notes/2026-10-19_kaiti_fit_next)",
             "block11": "local_refinement_proposal.md (notes/2026-10-19_kaiti_fit_next; K's ok at 15:27 without the symmetrized-map row)",
             "block12": "grid_release.md (notes/2026-10-19_kaiti_delay_discussion; alpha x beta x MICs fiber-length delays at 5/10/20 m/s)",
             "block13": "overnight_extension.md (notes/2026-10-19_kaiti_delay_discussion; coupling slice at alpha 1, G 162/216/432/648, no delay and MICs delays)",
             "block14": "release.md (notes/2026-10-20_klaus_explore; K's 12-hour exploration around the delayed candidates, z-RMSE leading)"}[BLOCK]
FIT_DIR = os.path.join(rc.NOTES, "2026-10-18_klaus_fit")
OUT = os.path.join(FIT_DIR, BLOCK)
SCRATCH = os.path.join(rc.SCRATCH, "fit_" + BLOCK)
EXTRA_RECORD_DIRS = [f"block{i}" for i in range(1, int(BLOCK[5:]))] if BLOCK.startswith("block") else []
EXTRA_RECORD_DIRS = [os.path.join(FIT_DIR, b, "records") for b in EXTRA_RECORD_DIRS]
ELL_BLOCK2 = (0.45, 0.6)
BLOCK3_AUTO = ((1, 0.45), (0, 0.6)); BLOCK3_BOV = (-0.5, 0.5); BLOCK3_C = 100; BLOCK3_MU1_G = 107.6; MU_ALT = -1.0
BLOCK4_AUTO = ((1, 0.45), (1, 0.6)); BLOCK4_BOV = (-1.0, -1.5); BLOCK4_FRESH = dict(a=1, ell=0.45, bov=-0.5, ics=(1403, 1404)); BLOCK4_NOISY = dict(a=1, ell=0.6, bov=0.5, c=100)
BLOCK5_AUTO = ((1, 0.45, -2.0), (1, 0.525, -1.5), (1, 0.525, -2.0)); BLOCK5_FRESH = dict(a=1, ell=0.45, bov=-1.5, ics=(1403, 1404))   # (alpha, ell, beta/beta_H) x ICs 1401/1402
BLOCK6_VARIANT = "rownorm"; BLOCK6_AUTO = ((1, 0.45, 0.0), (1, 0.45, -1.5))                                                        # (alpha, ell, beta/beta_H) x ICs 1401/1402 on Wbar
BLOCK6_COMPARATORS = {0.0: ("block2", "s3b_long_a1_b0_ell0.45"), -1.5: ("block4", "s3b_long_a1_b-1.5_ell0.45")}
BLOCK7_MU = 1.0; BLOCK7_G = (81.00293704645858, 324.0117481858343); BLOCK7_BOV = (0.0, -1.5)                                     # mu = +1 parent, alpha 1, original W, ICs 1401/1402
BLOCK8_G = (162.00587409291716,)                                                                                                 # block 8: the midpoint G at the mu = +1 parent, same charts and states as block 7
BLOCK9_G = 324.0117481858343; BLOCK9_PC = ((0.9, 0.0), (0.9, -1.5), (0.8, 0.0))                                                   # block 9 (ninth_queue.md): partial static compensation (alpha, beta/beta_H) at mu +4, ICs 1401/1402
BLOCK9_C300 = dict(ell=0.6, bovs=(0.0, 0.5), c=300); BLOCK9_MAPS = (9101, 9102); BLOCK9_MAP_BOV = -1.5                               # c = 300 at the saved mu -4 equilibria; cortical receptor permutations at the best fit
BLOCK9_NOISY_ELL = ((0.75, "algebraic", 534.9163179675331), (0.9, "stage2", 641.8995815610398)); BLOCK9_NOISY_C = 100                # stronger coupling in the noise-driven model
BLOCK9_KAITI = os.path.join(rc.NOTES, "2026-10-19_kaiti_fit_next"); BLOCK9_ICS = (1401,); BLOCK9_SEEDS = (4101,)            # amendment 11:25: one 2100-s record per setting (K's steer)
BLOCK10_CONFIRM = dict(alpha=0.8, bov=0.0, ic=1402, noisy_ell=0.9, noisy_seed=4102)                                                # block 10 (K's "all", 12:30): confirmations of the two block-9 candidates
BLOCK10_PC = ((1.1, 0.0), (1.1, -1.5), (1.2, 0.0), (1.2, -1.5), (0.7, 0.0), (0.8, -0.5), (0.8, -1.0), (0.8, -1.5))                 # alpha-beta grid at mu +4, G 324, IC 1401
BLOCK10_MAPS = tuple(("cortical_permutation", sd) for sd in (9103, 9104, 9105, 9106, 9107, 9108)) + (("hemispheric_mirror", None), ("instrength_z", None))   # at alpha 1, beta -1.5, G 324, IC 1401
BLOCK10_NOISY = (("algebraic", 0.8, 0.0, 100), ("algebraic", 0.85, 0.0, 100), ("stage2", 0.9, 0.0, 30), ("stage2", 0.9, 0.0, 300), ("general", 0.9, -1.0, 100))   # (construction, ell, beta/beta_H, c) at mu -4, alpha 1, seed 4101
BLOCK11_GRID = tuple((a, b) for a in (0.95, 1.0, 1.05) for b in (-1.25, -1.5, -1.75) if not (a == 1.0 and b == -1.5))   # block 11 (local_refinement_proposal.md 7f28e2b; K's ok 15:27): joint alpha-beta grid around the best fit at G 324, IC 1401; the center is saved
BLOCK11_G_NEIGHBORS = (270.0, 300.0); BLOCK11_BOV = -1.5                                                                  # lower-coupling neighbors at alpha 1, beta/beta_H -1.5, exact physical G
BLOCK11_SYM = False; BLOCK11_SYM_BETA = -9.583107410332383                                                                 # symmetrized receptor map: dropped by K (16:06, "skip the symmetrized map"); constructor kept, never queued
DT = 2.5e-4
T_SHORT = s3.T_AUTO; WIN_SHORT = s3.WINDOWS; NORM_SHORT = s3.NORM
T_LONG = 2100.0; WIN_LONG = ((100.0, 1100.0), (1100.0, 2100.0)); NORM_LONG = (100.0, 2100.0)
ELL_NEW = (0.1, 0.3, 0.9); C_NOISE = (1, 10); SEEDS = (4101, 4102); SIGMA0 = 0.0286458157512
WORKERS = 2; MIN_FREE_GB = 30.0; MU_SUB = -4.0
PIN_EXTRA = ["manuscript/code/ping/r1_stage3b.py", "manuscript/code/ping/r1_fc_score_saved.py",
             "notes/2026-10-18_kaiti_fit_first/decision.md", "notes/2026-10-18_kaiti_fit_first/first_queue.md",
             "notes/2026-10-18_kaiti_fit_first/second_queue.md", "notes/2026-10-18_kaiti_fit_first/third_queue.md",
             "notes/2026-10-18_kaiti_fit_first/fourth_queue.md", "notes/2026-10-18_kaiti_fit_first/fifth_queue.md", "notes/2026-10-18_kaiti_fit_first/sixth_queue.md",
             "notes/2026-10-19_kaiti_fit_review/seventh_queue.md", "notes/2026-10-19_kaiti_fit_review/eighth_queue.md", "manuscript/code/ping/r1_stage2.py", "manuscript/code/ping/r1_variants.py",
             "notes/2026-10-19_kaiti_fit_next/ninth_queue.md", "notes/2026-10-19_kaiti_fit_next/noisy_ell075_equilibrium.json", "notes/2026-10-19_kaiti_fit_next/noisy_saved_equilibria.json", "manuscript/code/ping/r1_signal_io.py",
             "notes/2026-10-19_kaiti_fit_next/tenth_queue.md", "notes/2026-10-19_klaus_feasibility/block10_feasibility.json", "notes/2026-10-19_klaus_feasibility/fixed_points.json",
             "notes/2026-10-19_kaiti_fit_next/local_refinement_proposal.md", "notes/2026-10-19_kaiti_fit_next/local_refinement_inputs.json"]
if BLOCK == "block12":
    PIN_EXTRA += ["manuscript/code/ping/r1_grid.py", "manuscript/code/ping/r1_delay.py", "manuscript/code/ping/r1_delay_checks.py",
                  "manuscript/code/data/lengths_mics/lengths_mics_aparc82.npz", "notes/2026-10-19_kaiti_delay_discussion/grid_release.md",
                  "notes/2026-10-19_kaiti_delay_discussion/grid_queue.json"]
IU = np.triu_indices(82, 1)


# ------------------------------------------------------------------ noisy native kernel ---------------
@njit(cache=True)
def native_chunk_noisy(X, par, ts, dt, nsteps, k0, rp, ci, wv, G, m, port, gain, x0, pr, pim, coef, fst, fx, sig, dW,
                       er, ez, eraw, out_r, out_zp, out_raw, out_x, wlo, whi, usum, usq, umin, umax,
                       rmin, rmax, pvmin, pvmax, nneg, nhigh, rmax_bound):
    """r1_core.native_chunk with the step-average input w_i = sig dW_i/dt added to the input of region i at all four RK4
    stages (p_i + w_i enters the audited drift as the node input) and the same w_i passed through the 5-Hz filter as the
    direct-drive observation (out_x every er steps). The delivered-input accumulators keep the neural input p_i + G v_i
    without the noise. Returns (status, nr, nz, nraw)."""
    N, n = X.shape
    f = np.empty(n); a = np.empty(N); pn = np.empty(N); w = np.empty(N); lx = np.empty(N)
    K1 = np.empty((N, n)); K2 = np.empty((N, n)); K3 = np.empty((N, n)); K4 = np.empty((N, n)); XP = np.empty((N, n))
    last = np.empty(N)
    h2 = 0.5 * dt; h6 = dt / 6.0
    nr = 0; nz = 0; nw = 0; nwin = wlo.size
    for jstep in range(nsteps):
        step = k0 + jstep
        for i in range(N):
            w[i] = sig * dW[jstep, i] / dt
            pn[i] = par[i] + w[i]
        het._ping_drift(X, pn, ts, rp, ci, wv, G, m, port, gain, K1, f, a)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K1[i, k]
        het._ping_drift(XP, pn, ts, rp, ci, wv, G, m, port, gain, K2, f, a)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + h2 * K2[i, k]
        het._ping_drift(XP, pn, ts, rp, ci, wv, G, m, port, gain, K3, f, a)
        for i in range(N):
            for k in range(n):
                XP[i, k] = X[i, k] + dt * K3[i, k]
        het._ping_drift(XP, pn, ts, rp, ci, wv, G, m, port, gain, K4, f, a)
        for i in range(N):
            for k in range(n):
                X[i, k] = X[i, k] + h6 * (K1[i, k] + 2.0 * K2[i, k] + 2.0 * K3[i, k] + K4[i, k])
                if not np.isfinite(X[i, k]):
                    return 1, nr, nz, nw
        for j in range(N):
            a[j] = nk._sender(1, X[j])
        for i in range(N):
            c0 = a[i]
            pv = sn._sig(X[i, 6] + X[i, 8], sn._V0PV)
            last[i] = nk._biquad(coef, fst[i], c0)
            lx[i] = nk._biquad(coef, fx[i], w[i])
            if c0 < rmin[i]:
                rmin[i] = c0
            if c0 > rmax[i]:
                rmax[i] = c0
            if pv < pvmin[i]:
                pvmin[i] = pv
            if pv > pvmax[i]:
                pvmax[i] = pv
            if c0 < 0.0 or pv < 0.0:
                nneg[i] += 1
            if c0 > rmax_bound or pv > rmax_bound:
                nhigh[i] += 1
            if nwin > 0:
                v = 0.0
                for q in range(rp[i], rp[i + 1]):
                    v += wv[q] * (a[ci[q]] - m[ci[q]])
                u = par[i] + G * v
                for ww in range(nwin):
                    if step >= wlo[ww] and step < whi[ww]:
                        usum[ww, i] += u; usq[ww, i] += u * u
                        if u < umin[ww, i]:
                            umin[ww, i] = u
                        if u > umax[ww, i]:
                            umax[ww, i] = u
        if (step + 1) % er == 0:
            for i in range(N):
                out_r[i, nr] = last[i]; out_x[i, nr] = lx[i]
            nr += 1
        if (step + 1) % ez == 0:
            for i in range(N):
                zr = 0.0; zi = 0.0
                for k in range(n):
                    dd = X[i, k] - x0[i, k]
                    zr += pr[i, k] * dd; zi -= pim[i, k] * dd
                out_zp[i, nz] = zr + 1j * zi
            nz += 1
        if eraw > 0 and (step + 1) % eraw == 0:
            for i in range(N):
                out_raw[i, nw] = a[i]
            nw += 1
    return 0, nr, nz, nw


def run_native_noisy(x_init, par, G, m, dt, T, net_csr, modal, sig, gen, fx_state, windows=(), chunk=100_000, k=rc.K, sink=None,
                     filter_state=None, dW_fixed=None):
    """r1_core.run_native with the noisy kernel: gen draws dW ~ N(0, dt) rows sequentially per chunk (dW_fixed overrides for
    checks). Returns the run_native dictionary plus fx_final and the 'x' (filtered direct-drive) store."""
    X = np.array(x_init, float).copy(); N = X.shape[0]
    par = np.asarray(par, float).copy(); m = np.broadcast_to(np.asarray(m, float), (N,)).copy()
    nsteps = rc.steps(T, dt); er = rc.steps(rc.STORE_R, dt); ez = rc.steps(rc.STORE_Z, dt)
    if nsteps % ez or nsteps % er:
        raise ValueError("duration must be a whole number of storage intervals")
    rp, ci, wv = net_csr
    x0 = np.asarray(modal[0], float); pc = np.asarray(modal[1], complex)
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, dt)
    r_init = np.array([nk._sender(1, X[i]) for i in range(N)])
    fst = (np.array([nc.filter_init(coef, r_init[i]) for i in range(N)]) if filter_state is None else np.array(filter_state, float).copy())
    fx = np.zeros((N, 2)) if fx_state is None else np.array(fx_state, float).copy()
    wlo, whi = rc.window_steps(windows, dt); nwn = len(windows)
    acc = dict(usum=np.zeros((nwn, N)), usq=np.zeros((nwn, N)), umin=np.full((nwn, N), np.inf), umax=np.full((nwn, N), -np.inf),
               rmin=np.full(N, np.inf), rmax=np.full(N, -np.inf), pvmin=np.full(N, np.inf), pvmax=np.full(N, -np.inf),
               nneg=np.zeros(N, np.int64), nhigh=np.zeros(N, np.int64))
    tot = dict(r=nsteps // er, zp=nsteps // ez, raw=nsteps, x=nsteps // er)
    mem = None
    if sink is None:
        mem = dict(r=np.empty((N, tot["r"])), zp=np.empty((N, tot["zp"]), complex), raw=np.empty((N, tot["raw"])), x=np.empty((N, tot["x"])))
        def sink(kind, start, block):
            mem[kind][:, start:start + block.shape[1]] = block
    cmax = max(chunk // ez, 1) * ez
    br = np.empty((N, cmax // er)); bz = np.empty((N, cmax // ez), complex); bw = np.empty((N, cmax)); bx = np.empty((N, cmax // er))
    pos = dict(r=0, zp=0, raw=0, x=0); s = 0
    while s < nsteps:
        mm = min(cmax, nsteps - s)
        dW = dW_fixed[s:s + mm] if dW_fixed is not None else (gen.standard_normal((mm, N)) * np.sqrt(dt) if gen is not None else np.zeros((mm, N)))
        st, nr, nz, nw = native_chunk_noisy(X, par, 1.0 / k, dt, mm, s, rp, ci, wv, float(G), m, rc.PORT, rc.B_GAIN, x0, pc.real.copy(), pc.imag.copy(),
                                            coef, fst, fx, float(sig), np.ascontiguousarray(dW, float), er, ez, 1, br, bz, bw, bx, wlo, whi,
                                            acc["usum"], acc["usq"], acc["umin"], acc["umax"], acc["rmin"], acc["rmax"], acc["pvmin"], acc["pvmax"],
                                            acc["nneg"], acc["nhigh"], float(nodes.R_MAX))
        if st:
            raise FloatingPointError(f"nonfinite state in chunk starting at step {s}")
        sink("r", pos["r"], br[:, :nr]); sink("zp", pos["zp"], bz[:, :nz]); sink("raw", pos["raw"], bw[:, :nw]); sink("x", pos["x"], bx[:, :nr])
        pos["r"] += nr; pos["zp"] += nz; pos["raw"] += nw; pos["x"] += nr; s += mm
    return dict(mem=mem, counts=pos, acc=acc, final=X, filter_coef=coef, filter_init=r_init, filter_final=fst, fx_final=fx,
                window_steps=(whi - wlo).astype(float), dt=dt, T=T, G=float(G), k=k, sig=float(sig))


# ------------------------------------------------------------------ records -----------------------------
class FitScratch(s3.Scratch):
    def __init__(self, root, cid, N, dt, T, noisy):
        super().__init__(root, cid, N, dt, T, store_raw=True)
        if noisy:
            n = rc.steps(T, dt); self.paths["x"] = os.path.join(root, f"{cid}_x.dat")
            if os.path.exists(self.paths["x"]):
                raise FileExistsError(self.paths["x"])
            self.maps["x"] = np.memmap(self.paths["x"], dtype=float, mode="w+", shape=(N, n // rc.steps(rc.STORE_R, dt))); self.pos["x"] = 0


def run_record_fit(S, c, x0, p, G, m, modal, scratch, sig=0.0, gen=None, log=None):
    """Segmented native integration (10-s segments, continued state, rate and direct-drive filters, noise generator)."""
    N = S["net"]["N"]; dt = c["dt"]; T = c["T"]; csr = S["net"]["csr"] if G > 0 else (np.zeros(N + 1, np.int64), np.zeros(0, np.int64), np.zeros(0))
    wins = [tuple(w) for w in c["windows"]] + [tuple(c["norm"])]
    X = np.array(x0, float).copy(); fst = None; fx = None; f_init = None; acc = None; offsets = dict(r=0, zp=0, raw=0, x=0)
    n_total = rc.steps(T, dt); n_seg = rc.steps(s3.SEGMENT_S, dt); step = 0; segs = 0; t_start = time.time()
    while step < n_total:
        n_this = min(n_seg, n_total - step); t0 = step * dt; seg_len = n_this * dt
        local_w = [(max(lo - t0, 0.0), max(hi - t0, 0.0)) for lo, hi in wins]; local_w = [(lo, hi) for lo, hi in local_w if hi > lo]
        sink = lambda kind, start, block: scratch.sink(kind, offsets[kind] + start, block)
        if sig > 0:
            o = run_native_noisy(X, p, G, m, dt, seg_len, csr, modal, sig, gen, fx, windows=local_w if local_w else (), chunk=rc.steps(min(seg_len, 1.0), dt), sink=sink, filter_state=fst)
            fx = o["fx_final"]
        else:
            o = rc.run_native(X, p, G, m, dt, seg_len, csr, modal, windows=local_w if local_w else (), store_raw=True, chunk=rc.steps(min(seg_len, 1.0), dt), sink=sink, filter_state=fst)
        if f_init is None:
            f_init = o["filter_init"]
        X, fst = o["final"], o["filter_final"]
        for k in o["counts"]:
            offsets[k] += o["counts"][k]
        acc = s3._merge_acc(acc, o["acc"], wins, t0); step += n_this; segs += 1
        if log is not None and segs % 30 == 0:
            log(f"{c['id']} {step * dt:.0f}/{T:.0f} s, {time.time() - t_start:.0f} s wall")
    return dict(final=X, filter_init=np.asarray(f_init, float), filter_final=np.asarray(fst, float), fx_final=(np.asarray(fx, float) if fx is not None else np.zeros((N, 2))),
                acc=acc, counts=offsets, segments=segs, n_steps=n_total)


def analyze_record_fit(S, c, scratch, run, p, G, m, xi=None):
    """r1_stage3.analyze_record with the filtered direct-drive noise xi added to the drive (the constant control passes the
    mean only; the noise has zero mean). Otherwise the frozen Stage-3 statistics."""
    N = S["net"]["N"]; W = S["net"]["W"]; dt = c["dt"]; wins = [tuple(w) for w in c["windows"]]; norm = tuple(c["norm"]); wn = len(wins)
    r = scratch.maps["r"]; zp = scratch.maps["zp"]; raw = scratch.maps["raw"]
    R = np.asarray(r)
    if not np.all(np.isfinite(R)):
        raise FloatingPointError("nonfinite filtered rate in the record")
    if xi is not None and not np.all(np.isfinite(xi)):
        raise FloatingPointError("nonfinite filtered direct drive in the record")
    t05 = ro.times(R.shape[1], rc.STORE_R); t1 = ro.times(zp.shape[1], rc.STORE_Z); norm_mask = ro.mask(t05, *norm)
    X = ro.drive(R, p, W, G, m, xi=xi)
    nb = max(s3.n_band_bins(int(ro.mask(t05, *wins[0]).sum()), rc.STORE_R), s3.n_band_bins(int(ro.mask(t1, *wins[0]).sum()), rc.STORE_Z))
    ST = s3.STATUS
    out = dict(coef=np.zeros((3, wn, 2, N, nb), complex), scale=np.zeros((3, wn, 2)), power=np.zeros((3, wn, 2, N)), var=np.zeros((3, wn, 2, N)), flag=np.zeros((3, wn, 2, N), bool),
               e_cadence=np.zeros((3, wn, N)), e_const=np.zeros((3, wn, N)), e_const_status=np.full((3, wn, N), ST["pass"], np.int64),
               rate_window=np.zeros((wn, N, 4)), f_cross=np.full((wn, N), np.nan), f_phase=np.full((wn, N), np.nan), n_cross=np.zeros((wn, N), np.int64),
               resid=np.full((wn, N, 2), np.nan), endpoints=np.full((wn, N, 2), np.nan), phase_ends=np.full((wn, N, 2), np.nan), carrier_status=np.full((wn, N), ST["unassessed"], np.int64),
               carrier_reason=np.zeros((wn, N), np.int64), carrier_reason_text=[[None] * N for _ in range(wn)], crossing_times=[[None] * N for _ in range(wn)],
               bold_mu=np.zeros(N), bold_status=np.full(N, ST["pass"], np.int64), bold_reason=[None] * N,
               delivered=s3.delivered_stats(run["acc"], wins + [norm], dt),
               counters=np.array([run["acc"]["rmin"], run["acc"]["rmax"], run["acc"]["pvmin"], run["acc"]["pvmax"], run["acc"]["nneg"], run["acc"]["nhigh"]], float).T)
    out["physical_ok"] = (out["counters"][:, 4] == 0) & (out["counters"][:, 5] == 0)
    const_r = np.array([ro.const_pipeline(float(R[i, norm_mask].mean()), run["filter_init"][i], dt, rc.STORE_R, R.shape[1]) for i in range(N)])
    const_X = ro.drive(const_r, p, W, G, m)
    for i in range(N):
        b, mu = ro.bold(X[i], norm_mask, rc.STORE_R); out["bold_mu"][i] = mu
        bc, _ = ro.bold(const_X[i], norm_mask, rc.STORE_R)
        if b is None:
            out["bold_status"][i] = ST["unassessed"]; out["bold_reason"][i] = f"normalization mean {mu} not positive and finite"
        series = (R[i], X[i], b); consts = (const_r[i], const_X[i], bc)
        for w, (lo, hi) in enumerate(wins):
            for s, (y, yc) in enumerate(zip(series, consts)):
                if y is None:
                    out["power"][s, w, :, i] = np.nan; out["var"][s, w, :, i] = np.nan; out["e_cadence"][s, w, i] = np.nan; out["e_const"][s, w, i] = np.nan
                    out["e_const_status"][s, w, i] = ST["unassessed"]; out["flag"][s, w, :, i] = True; continue
                y05, y1 = ro.windowed_pair(y, lo, hi); bs = s3.band_stats(y05, y1)
                out["coef"][s, w, 0, i, :bs["F"][0].size] = bs["F"][0]; out["coef"][s, w, 1, i, :bs["F"][1].size] = bs["F"][1]
                out["scale"][s, w] = bs["scale"]; out["power"][s, w, :, i] = bs["P"]; out["var"][s, w, :, i] = bs["var"]
                out["flag"][s, w, :, i] = s3.bold_flag(out["flag"][1, w, :, i], bs["P"]) if s == 2 else bs["flag"]
                out["e_cadence"][s, w, i] = ro.e_cadence(y05, y1)
                if yc is None:
                    out["e_const"][s, w, i] = np.nan; out["e_const_status"][s, w, i] = ST["unassessed"]
                else:
                    yc05, _ = ro.windowed_pair(yc, lo, hi); out["e_const"][s, w, i] = ro.e_step(yc05, np.zeros_like(yc05), rc.STORE_R)
            cr = s3.crossing_record(np.asarray(raw[i]), dt, lo, hi, np.asarray(zp[i]))
            out["carrier_status"][w, i] = ST["pass"] if cr["status"] == "ok" else ST["unassessed"]; out["carrier_reason"][w, i] = cr["reason_code"]; out["carrier_reason_text"][w][i] = cr["reason"]
            out["crossing_times"][w][i] = cr["crossing_times"]
            out["rate_window"][w, i] = (cr["mean"], cr["rms"], cr["rmin"], cr["rmax"]) if cr["mean"] is not None else (np.nan,) * 4
            if cr["status"] == "ok":
                out["f_cross"][w, i] = cr["f_cross_hz"]; out["f_phase"][w, i] = cr["f_phase_hz"] if cr["f_phase_hz"] is not None else np.nan
                out["resid"][w, i] = (cr["fit_resid_rms_s"], cr["fit_resid_max_s"]); out["endpoints"][w, i] = (cr["first_s"], cr["last_s"])
            out["n_cross"][w, i] = cr["n_crossings"] or 0
            if cr["phase_endpoints"] is not None:
                out["phase_ends"][w, i] = cr["phase_endpoints"]
    out["phase"] = [ro.phase_stats(np.asarray(zp[:, ro.mask(t1, lo, hi)])) for lo, hi in wins]
    out["mu_eff"] = s3.mu_eff(S, out["delivered"]["mean"][:wn])
    out["incoming_rms"] = out["delivered"]["rms"][:wn].copy()
    out["incoming_rms_filtered_diag"] = s3.incoming_rms(R, W, G, m, t05, wins) if G > 0 else np.zeros((wn, N))
    return out


# ------------------------------------------------------------------ setups and cases ------------------------
def pins():
    lr = json.load(open(os.path.join(rc.OUT, "stage3", "stage3_launch_record.json")))["pins"]
    rel = [k for k in lr if k != "approval_sha256"] + PIN_EXTRA
    return {k: rc.sha(os.path.join(rc.ROOT, k)) for k in rel if os.path.exists(os.path.join(rc.ROOT, k))}


def setup_auto(bov=0.0, ic_keys=rq.IC_S3, S=None):
    """Stage-3 chart and initial states at the +4 parent for the receptor level beta/beta_H = bov (0 in blocks 1 and 2)
    and the given IC keys (PCG64 draws of phase and radius factor; 1401/1402 in blocks 1 to 3, 1403/1404 fresh in block 4).
    The chart and initial states do not depend on the network, so a coupling-variant S (block 6) reuses them exactly."""
    S = s3.setup() if S is None else S; ch = s3.chart(S, bov)
    if ch["unavailable"]:
        raise RuntimeError(f"beta/beta_H = {bov} chart unavailable: {ch['unavailable'][:3]}")
    ics = {ic: s3.initial_state(S, ch, ic) for ic in ic_keys}
    return S, ch, ics


def auto_case(S, ch, ics, a, ell, ic, T, windows, norm, tag, bov=0.0, ic_set=None, G=None):
    """One autonomous case. ell = G h0 of the setup's parent; either ell (blocks 1 to 6) or an explicit G (block 7) is given.
    A coupling variant or a parent override in S is identified in the case and in its id."""
    if ch["beta_over_H"] != bov:
        raise RuntimeError("chart receptor level differs from the case")
    P = S["parent"]; net = S["net"]
    if G is None:
        G = float(ell / P["h0"]); label = f"ell{ell:g}"
    else:
        G = float(G); ell = round(G * P["h0"], 6); label = f"G{G:.6g}"
    inp = rc.inputs(P["I"], a, bov, G, P["m"], net); x0 = ics[ic][0]; var = net.get("variant"); pmu = S.get("parent_mu")
    c = dict(stage="3b", kind="autonomous", alpha=a, beta_over_H=bov, beta=inp["beta"], beta_H=P["beta_H"], ell=ell, G=G, ic=ic, ic_set=ic_set, dt=DT, T=T, I=P["I"], m=P["m"], m_provenance=P["m_provenance"],
             windows=[list(w) for w in windows], norm=list(norm), id=f"s3b_{tag}_a{a}_b{bov:g}_{label}_ic{ic}_dt0.25ms", x0_sha=s3.sha_arr(x0), chart_sha=s3.chart_sha(ch),
             p_sha=s3.sha_arr(inp["p"]), I_phys_min=float(inp["I_phys"].min()), I_phys_max=float(inp["I_phys"].max()), I_phys_negative_nodes=int(np.sum(inp["I_phys"] < 0)),
             I_init_min=float(inp["I_init"].min()), I_init_max=float(inp["I_init"].max()), W_sha=s3.sha_arr(net["W"]), release=RELEASE, status="ok")
    if var:
        c.update(variant=var, variant_desc=net["variant_desc"], base_W_sha=net["base_W_sha"], row_sum_min=float(net["k"].min()), row_sum_max=float(net["k"].max()),
                 compensation_row_sums="new (Wbar)", coupling_in_field_and_drive="the same Wbar (CSR in the field, dense in the drive)")
    if pmu is not None:
        c.update(parent_mu=float(pmu), mu=float(pmu), h0=P["h0"], t05_native_qualified=P.get("t05_native_qualified"), t05_source=P.get("t05_source"), ladder_source=P.get("ladder_source"),
                 local_lambda=P.get("local_lambda"), compensation="I + beta eta - G m sum_j W_ij with the parent's own T05 cycle mean")
    return c


def setup_sub(S, a, ell, bov=0.0):
    """The saved Stage-2 coupled equilibrium of mu = -4 at (alpha, beta/beta_H, ell): state, inputs, rates, spectrum, local
    modes. The case's beta and G are checked against the record's own case fields."""
    rid = f"s2_mu-4_a{a}_b{bov:g}_ell{ell:g}"; base = os.path.join(rc.OUT, "stage2", "records", rid)
    side = json.load(open(base + ".json"))
    if rc.sha(base + ".npz") != side["npz_sha256"]:
        raise RuntimeError(f"Stage-2 record hash changed: {rid}")
    z = np.load(base + ".npz"); case = side["meta"]["case"]
    if float(case["beta_over_H"]) != float(bov) or int(case["alpha"]) != int(a) or float(case["ell"]) != float(ell):
        raise RuntimeError(f"{rid}: record case (alpha {case['alpha']}, beta/beta_H {case['beta_over_H']}, ell {case['ell']}) differs from the request")
    t05 = json.load(open(os.path.join(rc.ROOT, s3.PRED["t05"])))
    lad = rc.ladder(); I = lad[MU_SUB]; m = float(t05["decision"]["table"][str(MU_SUB)]["equilibrium_rate"]); G = float(case["G"])
    inp = rc.inputs(I, a, bov, G, m, S["net"])
    if not np.allclose(inp["p"], z["p"], rtol=0, atol=1e-9):
        raise RuntimeError(f"input vector of {rid} differs from rc.inputs")
    lam = z["lam"]; d = float(-np.max(lam.real))
    if not d > 0:
        raise RuntimeError(f"{rid} is not a stable equilibrium")
    s = dict(id=rid, alpha=a, beta_over_H=float(bov), beta=float(inp["beta"]), ell=ell, G=G, mu=MU_SUB, I=I, x=z["x"].copy(), u=z["u"].copy(), r=z["r"].copy(), p=z["p"].copy(), lam=lam.copy(), damping=d, m=m,
             npz_sha256=side["npz_sha256"], I_phys=inp["I_phys"], leading_freq_hz=float(abs(lam[np.argmax(lam.real)].imag) / (2 * np.pi)), u_range=[float(z["u"].min()), float(z["u"].max())],
             r_range=[float(z["r"].min()), float(z["r"].max())])
    pert = s3.perturbation(S, s); s["modal"] = (pert["x_star"], pert["p"]); s["eig_residual_max"] = pert["eig_residual_max"]; s["mu"] = MU_SUB
    return s


def setup_sub_mu(S, mu, a, G):
    """The homogeneous compensated equilibrium of the mu parent at coupling G, built algebraically with the Stage-2 field:
    per-node isolated equilibria at I_mu (the compensated network input vanishes at the reference rate m), the scaled
    residual of the coupled field, the accelerated coupled spectrum and its leading eigenvalue. Unstable raises."""
    import r1_stage2 as s2
    if a != 1:
        raise RuntimeError("the algebraic homogeneous equilibrium is the compensated one (alpha = 1)")
    S2 = s2.setup(); P = S2["pts"][mu]; N = S["net"]["N"]
    cnet, inp = s2.make_cnet(S2, mu, a, 0.0, G); x = s2.zero_coupling_equilibrium(S2, mu, 0.0)
    res, _ = s2.scaled_residual(cnet, x)
    if res > s2.RESID_REL:
        raise RuntimeError(f"homogeneous equilibrium residual {res:.3e} above {s2.RESID_REL}")
    if not s2.homogeneous(S2, mu, x):
        raise RuntimeError("equilibrium is not homogeneous")
    u, r = s2.effective_input(cnet, x); spec = s2.spectrum(cnet, x); lm = s2.leading_modes(spec["lam"])
    if not lm["damping"] > 0:
        raise RuntimeError(f"mu = {mu} compensated equilibrium at G = {G} is unstable: leading eigenvalue {lm['leading_eigenvalue']} (report before any subcritical comparison)")
    if not np.allclose(inp["p"], np.full(N, P["I"]), rtol=0, atol=1e-9) or not np.allclose(u, P["I"], rtol=0, atol=1e-8) or not np.allclose(r, P["m"], rtol=0, atol=1e-9):
        raise RuntimeError("compensated inputs or rates differ from the parent values")
    s = dict(id=f"s3b_eq_mu{mu:g}_a{a}_b0_G{G:g}", alpha=a, beta_over_H=0.0, ell=round(float(G * P["h0"]), 6), G=float(G), mu=float(mu), I=P["I"], h0=P["h0"], x=x.copy(), u=np.asarray(u, float).copy(),
             r=np.asarray(r, float).copy(), p=inp["p"].copy(), lam=spec["lam"].copy(), damping=lm["damping"], m=P["m"], m_provenance=P["m_provenance"]["provenance"], npz_sha256=None,
             I_phys=inp["I_phys"], residual=res, eig_residual=spec["eig_residual"], leading_eigenvalue=lm["leading_eigenvalue"], leading_freq_hz=lm["leading_freq_hz"],
             leading_gamma=lm["leading_gamma"], leading_gamma_freq_hz=lm["leading_gamma_freq_hz"], n_gamma_pairs=lm["n_gamma_pairs_total"], construction="Stage-2 field: isolated equilibria at I_mu, coupled spectrum at G")
    pert = s3.perturbation(S, s); s["modal"] = (pert["x_star"], pert["p"]); s["eig_residual_max"] = pert["eig_residual_max"]
    return s


def noisy_case(s, c_, seed):
    sig = float(c_ * SIGMA0 / np.sqrt(rc.K)); mu = s.get("mu", MU_SUB); bov = float(s.get("beta_over_H", 0.0))
    cid = f"s3b_noisy_a{s['alpha']}_b{bov:g}_ell{s['ell']:g}_c{c_}_seed{seed}_dt0.25ms" if mu == MU_SUB else f"s3b_noisy_mu{mu:g}_a{s['alpha']}_b{bov:g}_G{s['G']:g}_c{c_}_seed{seed}_dt0.25ms"
    extra = dict(u_range=s.get("u_range"), r_range=s.get("r_range"), leading_freq_hz=s.get("leading_freq_hz")) if mu == MU_SUB else \
        dict(h0=s["h0"], residual=s["residual"], eig_residual=s["eig_residual"], leading_eigenvalue=s["leading_eigenvalue"], leading_freq_hz=s["leading_freq_hz"],
             leading_gamma=s["leading_gamma"], leading_gamma_freq_hz=s["leading_gamma_freq_hz"], construction=s["construction"])
    return dict(stage="3b", kind="noisy_subcritical", mu=float(mu), alpha=s["alpha"], beta_over_H=bov, beta=float(s.get("beta", 0.0)), ell=s["ell"], G=s["G"], ic=None, seed=seed, dt=DT, T=T_LONG, I=s["I"], m=s["m"],
                m_provenance=f"T05 equilibrium rate (mu = {mu:g})", windows=[list(w) for w in WIN_LONG], norm=list(NORM_LONG), setting=s["id"], setting_npz_sha256=s["npz_sha256"],
                damping=s["damping"], eig_residual_max=s["eig_residual_max"], I_phys_min=float(s["I_phys"].min()), I_phys_max=float(s["I_phys"].max()), I_phys_negative_nodes=int(np.sum(s["I_phys"] < 0)),
                noise=dict(c=c_, sigma_input=sig, sigma0=SIGMA0, k=rc.K, seed=seed, increments="dW ~ N(0, dt) per region and step, PCG64(seed), sequential rows",
                           scheme="w = sigma dW/dt added to the input port at all four RK4 stages; the same w filtered (5 Hz) into the direct-drive observation; fixed-step model"),
                id=cid, x0_sha=s3.sha_arr(s["x"].reshape(-1, 10)), p_sha=s3.sha_arr(s["p"]), release=RELEASE, status="ok", **extra)



# ------------------------------------------------------------------ block 9: general input, maps, noise ---------
def general_case(S, ch, ics, alpha, bov, G, ic, T, windows, norm, tag, map_info=None, bov_map=None):
    """Block-9 autonomous case with the general input p_i = I + beta eta_i + (1 - alpha) G m k_i (partial static compensation,
    alpha as given) and an optional cortical permutation of the receptor map. The initial state and its chart are the original
    map's at the same beta/beta_H (block-4 identities); the modal projection chart of a permuted-map case follows the new map,
    with its own identity. The frozen kernels receive p, W and m as before. bov_map (block 11): the gain on a map with its own
    beta_H, in that map's units, while bov stays the original-map reference label of the chart and the initial state."""
    import r1_variants as rv
    P = S["parent"]; net = S["net"]; rho = net["rho"] if map_info is None else map_info["rho"]; bov_in = bov if bov_map is None else float(bov_map)
    inp = rv.inputs_general(P["I"], alpha, bov_in, G, P["m"], net, rho=rho); x0 = ics[ic][0]; ell = round(G * P["h0"], 6)
    a_id = int(alpha) if float(alpha).is_integer() else float(alpha)
    ref = P["I"] + inp["beta"] * rho + (1 - float(alpha)) * G * P["m"] * net["k"]
    c = dict(stage="3b", kind="autonomous", alpha=a_id, beta_over_H=bov, beta=inp["beta"], beta_H=P["beta_H"], ell=ell, G=float(G), ic=ic, ic_set=None, dt=DT, T=T, I=P["I"], m=P["m"], m_provenance=P["m_provenance"],
             windows=[list(w) for w in windows], norm=list(norm), id=f"s3b_{tag}_a{a_id:g}_b{bov:g}_ell{ell:g}_ic{ic}_dt0.25ms", x0_sha=s3.sha_arr(x0), chart_sha=s3.chart_sha(ch), p_sha=s3.sha_arr(inp["p"]),
             input_convention="general: p_i = I + beta eta_i + (1 - alpha) G m k_i; I_phys = I + beta eta_i - alpha G m k_i (r1_variants.inputs_general)",
             compensation=("partial static compensation, alpha as given; no homeostatic law asserted" if float(alpha) < 1 else ("full compensation (alpha 1)" if float(alpha) == 1 else "over-compensation (alpha > 1), alpha as given: I_phys = I + beta eta - alpha G m k")),   # block-10 alpha 1.1/1.2 cases carry the older label 'full compensation (alpha 1)' in this field; their alpha field is correct
             I_phys_min=float(inp["I_phys"].min()), I_phys_max=float(inp["I_phys"].max()), I_phys_negative_nodes=int(np.sum(inp["I_phys"] < 0)), I_init_min=float(inp["I_init"].min()), I_init_max=float(inp["I_init"].max()),
             delivered_reference_min=float(ref.min()), delivered_reference_max=float(ref.max()), delivered_reference_sd=float(ref.std()), W_sha=s3.sha_arr(net["W"]), release=RELEASE, status="ok")
    if map_info is not None:
        map_beta_H = float(rc.beta_H(P["I"], map_info["rho"])); same_extrema = abs(map_beta_H - P["beta_H"]) < 1e-12
        c.update(map=dict(kind=map_info["kind"], seed=map_info["seed"], sha=map_info["sha"], perm_sha=map_info["perm_sha"], original_sha=map_info["original_sha"], desc=map_info["desc"],
                          perm=(map_info["perm"].tolist() if map_info.get("perm") is not None else None), rho=map_info["rho"].tolist()),
                 map_id=(f"map{map_info['seed']}" if map_info["kind"] == "cortical_permutation" else {"hemispheric_mirror": "mapmirror", "instrength_z": "mapkz", "symmetrized": "mapsym"}[map_info["kind"]]),
                 map_beta_H=map_beta_H, map_beta=inp["beta"], ic_chart_beta_H=P["beta_H"], ic_chart_beta=float(bov * P["beta_H"]), map_extrema_equal_original=same_extrema,
                 initial_state="reused from the original-map chart at the same beta/beta_H and G (block-4 identity)")
        if bov_map is not None:                            # block 11: physical beta held at the center's value; beta_over_H stays the original-map reference label
            c.update(map_beta_over_own_H=float(bov_map), map_sd_ratio=map_info.get("sd_ratio"), map_corr_original=map_info.get("corr_original"),
                     beta_label="beta_over_H is the original-map reference label of the chart and the initial state; the physical beta (field 'beta') is held at the center's value and equals map_beta_over_own_H x map_beta_H (local_refinement_proposal.md)")
        if same_extrema:                                   # distribution-preserving maps: the projection chart follows the map (its own identity)
            ch_map = s3.chart(dict(S, net=dict(net, rho=map_info["rho"])), bov)
            if ch_map["unavailable"]:
                raise RuntimeError(f"map chart unavailable: {ch_map['unavailable'][:3]}")
            c.update(chart_sha_map=s3.chart_sha(ch_map), projection_chart="map chart (chart_sha_map) for the descriptive modal observations only")
        else:                                              # the in-strength z-map: original fixed diagnostic chart; all physical quantities from the actual map (Kaiti, 12:36)
            below = int(np.sum(inp["I_init"] < rc.I_H))
            c.update(chart_sha_map=None, projection_chart="original-map fixed diagnostic chart (the map's own beta_H differs; no map chart built)", map_reference_parcels_below_hopf=below)
    return c


def setup_sub_general(S, mu, a, bov, G, step=25.0):
    """Coupled equilibrium of the mu parent at (alpha, beta/beta_H, G) by continuation in G from the isolated equilibria at
    I + beta eta_i with the Stage-2 Newton, and its accelerated spectrum. The equilibrium may be unstable (reference_stable
    False): it is then the actual converged coupled reference of a noisy heterogeneous variant, not a stable-equilibrium
    noise-driven regime (Kaiti, block 10). Residual and spectrum are retained in the case."""
    import r1_stage2 as s2, r1_variants as rv, network_fields as nfd
    S2 = s2.setup(); P2 = S2["pts"][mu]; net = S["net"]; m = P2["m"]; counter = dict(solves=0, budget=400, unit="solves"); x = None
    for g in list(np.arange(0.0, G, step)[1:]) + [G]:
        inp = rv.inputs_general(P2["I"], a, bov, g, m, net); cnet = nfd.make_network("NMM1", net["W"], g, np.full(net["N"], m), inp["p"])
        x0 = s2.zero_coupling_equilibrium(S2, mu, bov) if x is None else x
        x, status, it = s2.newton(cnet, x0, counter, max_it=20)
        if status != "ok":
            raise RuntimeError(f"coupled equilibrium continuation failed at G {g}: {status}")
    inp = rv.inputs_general(P2["I"], a, bov, G, m, net); cnet = nfd.make_network("NMM1", net["W"], G, np.full(net["N"], m), inp["p"])
    res, _ = s2.scaled_residual(cnet, x); u, r = s2.effective_input(cnet, x); spec = s2.spectrum(cnet, x); lm = s2.leading_modes(spec["lam"])
    s = dict(id=f"s3b_eqg_mu{mu:g}_a{a:g}_b{bov:g}_G{G:g}", alpha=a, beta_over_H=float(bov), beta=inp["beta"], ell=round(float(G * P2["h0"]), 6), G=float(G), mu=float(mu), I=P2["I"], h0=P2["h0"], x=np.asarray(x, float).copy(),
             u=np.asarray(u, float).copy(), r=np.asarray(r, float).copy(), p=inp["p"].copy(), lam=spec["lam"].copy(), damping=lm["damping"], m=m, m_provenance=P2["m_provenance"]["provenance"], npz_sha256=None, I_phys=inp["I_phys"],
             residual=res, eig_residual=spec["eig_residual"], leading_eigenvalue=lm["leading_eigenvalue"], leading_freq_hz=lm["leading_freq_hz"], leading_gamma=lm["leading_gamma"], leading_gamma_freq_hz=lm["leading_gamma_freq_hz"],
             n_unstable=int(np.sum(spec["lam"].real > 0)), reference_stable=bool(lm["damping"] > 0), u_range=[float(u.min()), float(u.max())], r_range=[float(r.min()), float(r.max())], n_u_above_IH=int(np.sum(u > rc.I_H)),
             construction="continuation in G (steps of 25) from the isolated equilibria at I + beta eta with the Stage-2 Newton; general input; stability not required")
    pert = s3.perturbation(S, s); s["modal"] = (pert["x_star"], pert["p"]); s["eig_residual_max"] = pert["eig_residual_max"]
    return s


def block10_cases(S):
    import r1_variants as rv
    labels = list(S["net"]["labels"]); S, ch0, ics0 = setup_auto(0.0, S=S); charts = {0.0: (ch0, ics0)}
    for bov in (-0.5, -1.0, -1.5):
        _, ch, ics = setup_auto(bov, S=S); charts[bov] = (ch, ics)
    A = [general_case(S, charts[BLOCK10_CONFIRM["bov"]][0], charts[BLOCK10_CONFIRM["bov"]][1], BLOCK10_CONFIRM["alpha"], BLOCK10_CONFIRM["bov"], BLOCK9_G, BLOCK10_CONFIRM["ic"], T_LONG, WIN_LONG, NORM_LONG, "longpc")]
    s = setup_sub(S, 1, BLOCK10_CONFIRM["noisy_ell"], 0.0); A.append(noisy_case(s, BLOCK9_NOISY_C, BLOCK10_CONFIRM["noisy_seed"])); A[-1].update(construction="stage2", construction_desc="saved Stage-2 record")
    B = [general_case(S, charts[bov][0], charts[bov][1], alpha, bov, BLOCK9_G, 1401, T_LONG, WIN_LONG, NORM_LONG, "longpc") for alpha, bov in BLOCK10_PC]
    C = []
    for kind, seed in BLOCK10_MAPS:
        mi = rv.make_map(S["net"], labels, kind, seed); tag = f"longmap{seed}" if kind == "cortical_permutation" else {"hemispheric_mirror": "longmapmirror", "instrength_z": "longmapkz"}[kind]
        C.append(general_case(S, charts[BLOCK9_MAP_BOV][0], charts[BLOCK9_MAP_BOV][1], 1, BLOCK9_MAP_BOV, BLOCK9_G, 1401, T_LONG, WIN_LONG, NORM_LONG, tag, map_info=mi))
    D = []
    for construction, ell, bov, cval in BLOCK10_NOISY:
        if construction == "algebraic":
            G = ell / S["sub"]["1"]["I"] * 0 + ell / rc.local_point(rc.ladder()[MU_SUB], S["hc"]["x_H"])["h0"]; s = setup_sub_mu(S, MU_SUB, 1, G)
            extra = dict(construction="algebraic", construction_desc="homogeneous compensated equilibrium rebuilt with the Stage-2 field", residual=s["residual"], eig_residual=s["eig_residual"], leading_eigenvalue=s["leading_eigenvalue"], h0=s["h0"], reference_stable=True)
        elif construction == "stage2":
            s = setup_sub(S, 1, ell, bov); extra = dict(construction="stage2", construction_desc="saved Stage-2 record", reference_stable=True)
        else:
            G = ell / rc.local_point(rc.ladder()[MU_SUB], S["hc"]["x_H"])["h0"]; s = setup_sub_general(S, MU_SUB, 1, bov, G)
            extra = dict(construction="general", construction_desc=s["construction"], residual=s["residual"], eig_residual=s["eig_residual"], leading_eigenvalue=s["leading_eigenvalue"], n_unstable=s["n_unstable"], n_u_above_IH=s["n_u_above_IH"],
                         spectrum=[[float(v.real), float(v.imag)] for v in s["lam"]], spectrum_sha=s3.sha_arr(np.asarray(s["lam"])), equilibrium_u_sha=s3.sha_arr(np.asarray(s["u"])),
                         reference_stable=s["reference_stable"], reporting_class="noisy heterogeneous variant of the mu -4 parent with an unstable coupled reference" if not s["reference_stable"] else "noisy subcritical")
        c = noisy_case(s, cval, 4101); c.update(extra); D.append(c)
    return A + B + D + C                                      # tenth_queue.md order: confirmations, compensation, noisy, then the map cases


def checks_setup_block10(S):
    """Routine setup checks of block 10: maps (permutations distinct and value-preserving, mirror over 34 pairs, z-map extrema and
    beta_H with the original projection chart), reused initial states against the saved identities, the noisy equilibria against
    the feasibility notes (ell 0.8/0.85 stable, ell 0.9 beta -1 unstable and flagged), c 30/300 sigmas, distinct ids and groups."""
    import r1_variants as rv
    os.makedirs(OUT, exist_ok=True); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks={}); P = S["parent"]; net = S["net"]; labels = list(net["labels"])
    cases = block10_cases(S); ids = [c["id"] for c in cases]
    rows = [{k: c.get(k) for k in ("kind", "alpha", "beta_over_H", "ell", "G", "ic", "ic_set", "dt", "T", "noise", "mu", "variant", "map_id")} for c in cases]
    keys = [fs.setting_key(r) for r in rows]; out["ids"] = ids; out["setting_keys"] = sorted(set(keys))
    out["checks"]["twenty_three_cases_distinct"] = bool(len(cases) == 23 and len(set(ids)) == 23 and len(set(keys)) == 23)
    existing = {os.path.basename(p)[:-4] for d in EXTRA_RECORD_DIRS for p in glob.glob(os.path.join(d, "*.npz"))}
    out["checks"]["no_id_collides_with_a_saved_archive"] = bool(not (set(ids) & existing))
    mc = [c for c in cases if c.get("map")]; perms = [c for c in mc if c["map"]["kind"] == "cortical_permutation"]
    out["maps"] = {c["map_id"]: dict(kind=c["map"]["kind"], sha=c["map"]["sha"], map_beta_H=c["map_beta_H"], map_beta=c["map_beta"], chart_sha_map=c.get("chart_sha_map"), projection=c["projection_chart"], below_hopf=c.get("map_reference_parcels_below_hopf")) for c in mc}
    out["checks"]["maps_distinct_and_value_preserving"] = bool(len({c["map"]["sha"] for c in mc}) == len(mc) and all(np.array_equal(np.sort(np.array(c["map"]["rho"])[:68]), np.sort(net["rho"][:68])) for c in mc if c["map"]["kind"] != "instrength_z"))
    kz = [c for c in mc if c["map"]["kind"] == "instrength_z"][0]
    out["checks"]["zmap_original_projection_and_metadata"] = bool(kz["chart_sha_map"] is None and abs(kz["map_beta_H"] - 9.808777) < 1e-3 and kz["map_reference_parcels_below_hopf"] == 7 and abs(kz["map_beta"] - (-1.5 * kz["map_beta_H"])) < 1e-9 and kz["ic_chart_beta_H"] == P["beta_H"])
    out["checks"]["distribution_maps_have_map_charts"] = bool(all(c["chart_sha_map"] is not None and c["map_extrema_equal_original"] for c in mc if c["map"]["kind"] != "instrength_z"))
    ref = {}
    for c in cases:
        if c["kind"] != "autonomous":
            continue
        b = {0.0: ("block2", "s3b_long_a1_b0_ell0.45"), -0.5: ("block3", "s3b_long_a1_b-0.5_ell0.45"), -1.0: ("block4", "s3b_long_a1_b-1_ell0.45"), -1.5: ("block4", "s3b_long_a1_b-1.5_ell0.45")}[c["beta_over_H"]]
        rj = json.load(open(os.path.join(FIT_DIR, b[0], "cases", f"{b[1]}_ic{c['ic']}_dt0.25ms.json"))); ref[c["id"]] = bool(c["x0_sha"] == rj["x0_sha"] and c["chart_sha"] == rj["chart_sha"])
    out["reused_states"] = ref; out["checks"]["autonomous_cases_reuse_saved_states"] = bool(all(ref.values()))
    out["checks"]["alpha_stored_as_given"] = bool(sorted({c["alpha"] for c in cases if c["kind"] == "autonomous"}) == [0.7, 0.8, 1, 1.1, 1.2])
    fj = json.load(open(os.path.join(rc.NOTES, "2026-10-19_klaus_feasibility", "block10_feasibility.json")))["equilibria"]
    nz = {c["id"]: c for c in cases if c["kind"] == "noisy_subcritical"}
    e08 = nz["s3b_noisy_a1_b0_ell0.8_c100_seed4101_dt0.25ms"]; e085 = nz["s3b_noisy_a1_b0_ell0.85_c100_seed4101_dt0.25ms"]; eb = nz["s3b_noisy_a1_b-1_ell0.9_c100_seed4101_dt0.25ms"]
    out["noisy"] = dict(ell08=dict(G=e08["G"], damping=e08["damping"], ref=fj["mu-4_a1_b0_ell0.8"]["damping"]), ell085=dict(G=e085["G"], damping=e085["damping"], ref=fj["mu-4_a1_b0_ell0.85"]["damping"]),
                        beta_m1=dict(G=eb["G"], damping=eb["damping"], n_unstable=eb["n_unstable"], reference_stable=eb["reference_stable"], ref=fj["mu-4_a1_b-1_G641.9"]["damping"], residual=eb["residual"]))
    out["checks"]["noisy_equilibria_match_feasibility"] = bool(abs(e08["damping"] - fj["mu-4_a1_b0_ell0.8"]["damping"]) < 1e-6 and abs(e085["damping"] - fj["mu-4_a1_b0_ell0.85"]["damping"]) < 1e-6 and abs(eb["damping"] - fj["mu-4_a1_b-1_G641.9"]["damping"]) < 1e-6
                                                              and eb["reference_stable"] is False and eb["n_unstable"] == 6 and eb["residual"] < 1e-10 and e08["damping"] > 0 and e085["damping"] > 0)
    sig = {cv: float(cv * SIGMA0 / np.sqrt(rc.K)) for cv in (30, 100, 300)}
    out["checks"]["sigmas"] = bool(all(abs(c["noise"]["sigma_input"] - sig[c["noise"]["c"]]) < 1e-12 for c in nz.values()))
    out["pass_all"] = bool(all(out["checks"].values()))
    with open(os.path.join(OUT, "checks_setup.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k not in ("ids",)}, indent=1, default=str)); return out


def run10_main():
    """Block 10 (tenth_queue.md, K's 'all'): 23 records, one realization each; signals exported before scratch retirement."""
    if BLOCK != "block10":
        raise RuntimeError("run10 needs R1_FIT_BLOCK=block10")
    os.makedirs(OUT, exist_ok=True); ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time()
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=RELEASE, t0=t_open, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), pins=pins(),
               free_gb=free_gb(), phys_mem_gb=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, workers=WORKERS)
    cpath = os.path.join(OUT, "checks.json")
    chk = json.load(open(cpath)) if os.path.exists(cpath) else checks_main()
    if not chk.get("pass_all"):
        raise RuntimeError(f"checks failed: {chk['checks']}")
    S = s3.setup(); cs = checks_setup_block10(S)
    if not cs.get("pass_all"):
        raise RuntimeError(f"changed-setup checks failed: {cs['checks']}")
    run_queue(block10_cases(S), ledger, "block10_all")
    score_main(ledger)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), output_bytes=rs.dir_bytes(os.path.join(OUT, "records")))
    print("block done", time.time() - t_open)


def block11_cases(S):
    """Block 11 (Kaiti's local_refinement_proposal.md, 7f28e2b; K's ok at 15:27 with the symmetrized-map row held back): the joint
    alpha-beta grid around the best fit (alpha 0.95/1/1.05 x beta/beta_H -1.25/-1.5/-1.75 at G 324, the saved center reused)
    and the lower-coupling neighbors G 270 and 300 at alpha 1, beta/beta_H -1.5; one 2100-s IC-1401 record each. The chart and
    the initial state follow the existing per-beta recipe (same seeded draws), so the full state is identical across alpha and G
    at fixed beta and differs across beta."""
    import r1_variants as rv
    labels = list(S["net"]["labels"]); charts = {}
    for bov in (-1.25, -1.5, -1.75):
        _, ch, ics = setup_auto(bov, S=S); charts[bov] = (ch, ics)
    A = [general_case(S, charts[b][0], charts[b][1], a, b, BLOCK9_G, 1401, T_LONG, WIN_LONG, NORM_LONG, "longloc") for a, b in BLOCK11_GRID]
    B = [general_case(S, charts[BLOCK11_BOV][0], charts[BLOCK11_BOV][1], 1.0, BLOCK11_BOV, G, 1401, T_LONG, WIN_LONG, NORM_LONG, "longloc") for G in BLOCK11_G_NEIGHBORS]
    C = []
    if BLOCK11_SYM:                                           # held back (K, 15:27); constructor and metadata ready if released
        mi = rv.make_map(S["net"], labels, "symmetrized"); bov_map = BLOCK11_SYM_BETA / float(rc.beta_H(S["parent"]["I"], mi["rho"]))
        C.append(general_case(S, charts[BLOCK11_BOV][0], charts[BLOCK11_BOV][1], 1.0, BLOCK11_BOV, BLOCK9_G, 1401, T_LONG, WIN_LONG, NORM_LONG, "longmapsym", map_info=mi, bov_map=bov_map))
    return A + B + C


def checks_setup_block11(S):
    """Routine setup checks of block 11: distinct ids and keys, no collision with saved archives, alpha stored as given, the
    beta/beta_H -1.5 cases reuse the saved block-4 IC-1401 state and chart, the new-beta charts are shared across alpha, the
    physical beta, reference-input ranges and below-Hopf reference counts match Kaiti's saved-input arithmetic, exact G,
    compensation labels; the symmetrized map is built and compared with her identity even while held back."""
    import r1_variants as rv
    os.makedirs(OUT, exist_ok=True); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks={}, sym_released=BLOCK11_SYM); P = S["parent"]; net = S["net"]; labels = list(net["labels"])
    cases = block11_cases(S); ids = [c["id"] for c in cases]; n = len(cases); n_exp = 10 + (1 if BLOCK11_SYM else 0)
    rows = [{k: c.get(k) for k in ("kind", "alpha", "beta_over_H", "ell", "G", "ic", "ic_set", "dt", "T", "noise", "mu", "variant", "map_id")} for c in cases]
    keys = [fs.setting_key(r) for r in rows]; out["ids"] = ids; out["setting_keys"] = sorted(set(keys))
    out["checks"]["cases_distinct"] = bool(n == n_exp and len(set(ids)) == n and len(set(keys)) == n)
    existing = {os.path.basename(p)[:-4] for d in EXTRA_RECORD_DIRS for p in glob.glob(os.path.join(d, "*.npz"))}
    out["checks"]["no_id_collides_with_a_saved_archive"] = bool(not (set(ids) & existing))
    out["checks"]["alpha_stored_as_given"] = bool(sorted({c["alpha"] for c in cases}) == [0.95, 1, 1.05])
    rj = json.load(open(os.path.join(FIT_DIR, "block4", "cases", "s3b_long_a1_b-1.5_ell0.45_ic1401_dt0.25ms.json")))
    out["checks"]["beta_m15_cases_reuse_saved_state"] = bool(all(c["x0_sha"] == rj["x0_sha"] and c["chart_sha"] == rj["chart_sha"] for c in cases if c["beta_over_H"] == -1.5))
    by_b = {}
    for c in cases:
        by_b.setdefault(c["beta_over_H"], set()).add((c["x0_sha"], c["chart_sha"]))
    out["states_by_beta"] = {str(b): sorted(v) for b, v in by_b.items()}
    out["checks"]["state_identical_across_alpha_and_G_at_fixed_beta"] = bool(all(len(v) == 1 for v in by_b.values()))
    out["checks"]["states_differ_across_beta"] = bool(len({next(iter(v)) for v in by_b.values()}) == 3)
    kj = json.load(open(os.path.join(rc.NOTES, "2026-10-19_kaiti_fit_next", "local_refinement_inputs.json")))
    ref = {(float(e["alpha"]), float(e["beta_over_original_H"])): e for e in kj["local_grid"]}
    cmp = {}
    for c in cases:
        if c.get("map") or c["G"] != BLOCK9_G:
            continue
        e = ref[(float(c["alpha"]), float(c["beta_over_H"]))]; delivered = P["I"] + c["beta"] * net["rho"] + (1 - float(c["alpha"])) * c["G"] * P["m"] * net["k"]
        below_ref = next((e[k] for k in ("reference_below_Hopf", "reference_parcels_below_Hopf", "n_reference_below_Hopf") if k in e), None)
        cmp[c["id"]] = dict(beta=c["beta"], beta_ref=e["physical_beta"], below=int(np.sum(delivered < rc.I_H)), below_ref=below_ref, ref_range=[c["delivered_reference_min"], c["delivered_reference_max"]], ref_range_ref=e.get("reference_input_range"))
    out["grid_vs_kaiti"] = cmp
    out["checks"]["physical_beta_and_reference_inputs_match_kaiti"] = bool(len(cmp) == 8 and all(abs(v["beta"] - v["beta_ref"]) < 1e-9 and (v["below_ref"] is None or v["below"] == v["below_ref"])
                                                                                                and (v["ref_range_ref"] is None or np.allclose(v["ref_range"], v["ref_range_ref"], atol=1e-6)) for v in cmp.values()))
    out["checks"]["G_neighbors_exact"] = bool(sorted(c["G"] for c in cases if c["G"] != BLOCK9_G and not c.get("map")) == list(BLOCK11_G_NEIGHBORS))
    out["checks"]["compensation_labels"] = bool(all((float(c["alpha"]) < 1) == c["compensation"].startswith("partial") and (float(c["alpha"]) > 1) == c["compensation"].startswith("over") for c in cases))
    mi = rv.make_map(net, labels, "symmetrized"); ks = kj["symmetrized_map"]; bov_map = BLOCK11_SYM_BETA / float(rc.beta_H(P["I"], mi["rho"]))
    out["symmetrized_map"] = dict(sha=mi["sha"], sha_kaiti=ks["sha"], beta_H=float(rc.beta_H(P["I"], mi["rho"])), beta_H_kaiti=ks["beta_H_own"], beta_over_own_H=bov_map, beta_over_own_H_kaiti=ks["beta_over_own_H"], sd_ratio=mi["sd_ratio"], corr_original=mi["corr_original"])
    out["checks"]["symmetrized_map_matches_kaiti_identity"] = bool(mi["sha"] == ks["sha"] and abs(out["symmetrized_map"]["beta_H"] - ks["beta_H_own"]) < 1e-9 and abs(bov_map - ks["beta_over_own_H"]) < 1e-12 and abs(mi["corr_original"] - ks["corr_original"]) < 1e-9)
    if BLOCK11_SYM:
        cs = [c for c in cases if c.get("map")][0]
        out["checks"]["symmetrized_case_holds_center_beta"] = bool(abs(cs["beta"] - BLOCK11_SYM_BETA) < 1e-9 and cs["chart_sha_map"] is None and cs["x0_sha"] == rj["x0_sha"] and cs["chart_sha"] == rj["chart_sha"] and cs["map_reference_parcels_below_hopf"] == ks["reference_below_Hopf"])
    out["pass_all"] = bool(all(out["checks"].values()))
    with open(os.path.join(OUT, "checks_setup.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k not in ("ids",)}, indent=1, default=str)); return out


def run11_main():
    """Block 11 (local_refinement_proposal.md; K's ok): ten records, one realization each; signals exported before scratch retirement."""
    if BLOCK != "block11":
        raise RuntimeError("run11 needs R1_FIT_BLOCK=block11")
    os.makedirs(OUT, exist_ok=True); ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time()
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=RELEASE, t0=t_open, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), pins=pins(),
               free_gb=free_gb(), phys_mem_gb=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, workers=WORKERS)
    cpath = os.path.join(OUT, "checks.json")
    chk = json.load(open(cpath)) if os.path.exists(cpath) else checks_main()
    if not chk.get("pass_all"):
        raise RuntimeError(f"checks failed: {chk['checks']}")
    S = s3.setup(); cs = checks_setup_block11(S)
    if not cs.get("pass_all"):
        raise RuntimeError(f"changed-setup checks failed: {cs['checks']}")
    run_queue(block11_cases(S), ledger, "block11_all")
    score_main(ledger)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), output_bytes=rs.dir_bytes(os.path.join(OUT, "records")))
    print("block done", time.time() - t_open)


def block9_cases(S):
    import r1_variants as rv
    S, ch0, ics0 = setup_auto(0.0, S=S); _, ch1, ics1 = setup_auto(BLOCK9_MAP_BOV, S=S)
    A = []
    for alpha, bov in BLOCK9_PC:
        ch, ics = (ch0, ics0) if bov == 0.0 else (ch1, ics1)
        A += [general_case(S, ch, ics, alpha, bov, BLOCK9_G, ic, T_LONG, WIN_LONG, NORM_LONG, "longpc") for ic in BLOCK9_ICS]
    C = []
    for bov in BLOCK9_C300["bovs"]:
        s = setup_sub(S, 1, BLOCK9_C300["ell"], bov); C += [noisy_case(s, BLOCK9_C300["c"], seed) for seed in BLOCK9_SEEDS]
    M = []
    for seed in BLOCK9_MAPS:
        mi = rv.cortical_permutation(S["net"]["rho"], seed)
        M += [general_case(S, ch1, ics1, 1, BLOCK9_MAP_BOV, BLOCK9_G, ic, T_LONG, WIN_LONG, NORM_LONG, f"longmap{seed}", map_info=mi) for ic in BLOCK9_ICS]
    Nn = []
    for ell, construction, G in BLOCK9_NOISY_ELL:
        if construction == "algebraic":
            s = setup_sub_mu(S, MU_SUB, 1, G)
            extra = dict(construction="algebraic", construction_desc="homogeneous compensated equilibrium rebuilt with the Stage-2 field (no Stage-2 record at this ell)", residual=s["residual"], eig_residual=s["eig_residual"],
                         leading_eigenvalue=s["leading_eigenvalue"], leading_gamma_freq_hz=s["leading_gamma_freq_hz"], h0=s["h0"])
        else:
            s = setup_sub(S, 1, ell, 0.0); extra = dict(construction="stage2", construction_desc="saved Stage-2 record")
        for seed in BLOCK9_SEEDS:
            c = noisy_case(s, BLOCK9_NOISY_C, seed); c.update(extra); Nn.append(c)
    return A + C + M + Nn


def checks_setup_block9(S):
    """Routine setup checks of block 9 (ninth_queue.md): the general input helper against rc.inputs at alpha 0/1, fractional alpha
    without truncation, the input identity between the field and the drive, the permuted maps and their identities, the reused
    initial states against the block-4 identities, the new noisy equilibria against Kaiti's recorded values, and distinct ids and
    scorer groups for the 18 cases."""
    import r1_variants as rv, network_fields as nfd
    os.makedirs(OUT, exist_ok=True); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks={}); P = S["parent"]; net = S["net"]; G = BLOCK9_G
    ok = True
    for a in (0, 1):
        for bov in (0.0, -1.5):
            old = rc.inputs(P["I"], a, bov, G, P["m"], net); new = rv.inputs_general(P["I"], a, bov, G, P["m"], net)
            ok &= bool(np.array_equal(old["p"], new["p"]) and np.array_equal(old["I_phys"], new["I_phys"]) and old["beta"] == new["beta"])
    out["checks"]["general_helper_equals_rc_inputs_at_alpha_0_1"] = bool(ok)
    p1 = rv.inputs_general(P["I"], 1, 0.0, G, P["m"], net)["p"]; p09 = rv.inputs_general(P["I"], 0.9, 0.0, G, P["m"], net)["p"]; p08 = rv.inputs_general(P["I"], 0.8, 0.0, G, P["m"], net)["p"]
    out["fractional"] = dict(alpha09_minus_alpha1_over_Gmk=[float((p09 - p1)[i] / (G * P["m"] * net["k"][i])) for i in (0, 40, 81)], p09_range=[float(p09.min()), float(p09.max())], p08_range=[float(p08.min()), float(p08.max())])
    out["checks"]["fractional_alpha_not_truncated"] = bool(np.allclose(p09 - p1, 0.1 * G * P["m"] * net["k"], rtol=0, atol=1e-9) and np.allclose(p08 - p1, 0.2 * G * P["m"] * net["k"], rtol=0, atol=1e-9) and not np.array_equal(p09, p1))
    cnet = nfd.make_network("NMM1", net["W"], G, np.full(net["N"], P["m"]), p09)
    out["checks"]["field_and_drive_share_the_input_vector"] = bool(np.array_equal(np.asarray(cnet["par"], float), p09) and np.array_equal(ro.drive(np.full((82, 3), P["m"]), p09, net["W"], G, P["m"])[:, 0], 270 * P["m"] + p09))
    maps = {seed: rv.cortical_permutation(net["rho"], seed) for seed in BLOCK9_MAPS}
    out["maps"] = {str(seed): dict(sha=mi["sha"], perm_sha=mi["perm_sha"], original_sha=mi["original_sha"], beta_H=float(rc.beta_H(P["I"], mi["rho"])), beta_H_original=P["beta_H"], perm_head=mi["perm"][:8].tolist(),
                                   fixed_points=int(np.sum(mi["perm"] == np.arange(68))), rho_min=float(mi["rho"].min()), rho_max=float(mi["rho"].max())) for seed, mi in maps.items()}
    out["checks"]["maps_preserve_values_and_are_distinct"] = bool(all(np.array_equal(np.sort(mi["rho"][:68]), np.sort(net["rho"][:68])) and np.all(mi["rho"][68:] == 0) and mi["sha"] != mi["original_sha"] and abs(rc.beta_H(P["I"], mi["rho"]) - P["beta_H"]) < 1e-12 for mi in maps.values())
                                                                 and maps[BLOCK9_MAPS[0]]["sha"] != maps[BLOCK9_MAPS[1]]["sha"])
    cases = block9_cases(S); ids = [c["id"] for c in cases]
    rows = [{k: c.get(k) for k in ("kind", "alpha", "beta_over_H", "ell", "G", "ic", "ic_set", "dt", "T", "noise", "mu", "variant", "map_id")} for c in cases]
    keys = [fs.setting_key(r) for r in rows]; out["ids"] = ids; out["setting_keys"] = sorted(set(keys))
    n_exp = 9 * len(BLOCK9_ICS); out["checks"]["cases_and_groups_distinct"] = bool(len(cases) == n_exp and len(set(ids)) == n_exp and len(set(keys)) == 9 and all(keys.count(k) == len(BLOCK9_ICS) for k in set(keys)))
    existing = {os.path.basename(p)[:-4] for d in EXTRA_RECORD_DIRS for p in glob.glob(os.path.join(d, "*.npz"))}
    out["checks"]["no_id_collides_with_a_saved_archive"] = bool(not (set(ids) & existing))
    b4 = {ic: json.load(open(os.path.join(FIT_DIR, "block4", "cases", f"s3b_long_a1_b-1.5_ell0.45_ic{ic}_dt0.25ms.json"))) for ic in rq.IC_S3}
    mc = [c for c in cases if c.get("map")]; pc15 = [c for c in cases if c["alpha"] == 0.9 and c["beta_over_H"] == -1.5]
    out["reused_states"] = {str(ic): dict(block4_x0_sha=b4[ic]["x0_sha"], block4_chart_sha=b4[ic]["chart_sha"], map_cases=[c["x0_sha"] for c in mc if c["ic"] == ic], partial_cases=[c["x0_sha"] for c in pc15 if c["ic"] == ic]) for ic in BLOCK9_ICS}
    out["checks"]["map_and_partial_cases_reuse_block4_initial_states_and_chart"] = bool(all(c["x0_sha"] == b4[c["ic"]]["x0_sha"] and c["chart_sha"] == b4[c["ic"]]["chart_sha"] for c in mc + pc15))
    out["checks"]["map_charts_have_their_own_identity"] = bool(len({c["chart_sha_map"] for c in mc}) == 2 and all(c["chart_sha_map"] != c["chart_sha"] for c in mc) and all(c["alpha"] == 1 for c in mc))
    out["checks"]["alpha_stored_as_given"] = bool(sorted({c["alpha"] for c in cases if c["kind"] == "autonomous"}) == [0.8, 0.9, 1] and all(isinstance(c["alpha"], float) for c in cases if c["alpha"] in (0.8, 0.9)))
    kj = json.load(open(os.path.join(BLOCK9_KAITI, "noisy_ell075_equilibrium.json"))); ks = {e["id"]: e for e in json.load(open(os.path.join(BLOCK9_KAITI, "noisy_saved_equilibria.json")))}
    s075 = setup_sub_mu(S, MU_SUB, 1, BLOCK9_NOISY_ELL[0][2]); s09 = setup_sub(S, 1, 0.9, 0.0); s06 = setup_sub(S, 1, 0.6, 0.0); s065 = setup_sub(S, 1, 0.6, 0.5)
    out["noisy_equilibria"] = dict(ell075=dict(G=s075["G"], ell=s075["ell"], damping=s075["damping"], leading_freq_hz=s075["leading_freq_hz"], residual=s075["residual"], eig_residual=s075["eig_residual"], kaiti_damping=kj["damping"], kaiti_freq_hz=kj["leading_freq_hz"], kaiti_residual=kj["residual"]),
                                   ell09=dict(G=s09["G"], damping=s09["damping"], leading_freq_hz=s09["leading_freq_hz"], npz_sha256=s09["npz_sha256"], kaiti=ks["s2_mu-4_a1_b0_ell0.9"]),
                                   ell06_b0=dict(G=s06["G"], damping=s06["damping"], npz_sha256=s06["npz_sha256"], kaiti=ks["s2_mu-4_a1_b0_ell0.6"]), ell06_b05=dict(G=s065["G"], damping=s065["damping"], npz_sha256=s065["npz_sha256"], kaiti=ks["s2_mu-4_a1_b0.5_ell0.6"]))
    out["checks"]["noisy_equilibria_match_kaiti_records"] = bool(abs(s075["damping"] - kj["damping"]) < 1e-9 and abs(s075["leading_freq_hz"] - kj["leading_freq_hz"]) < 1e-9 and s075["residual"] < 1e-10 and abs(s075["G"] - BLOCK9_NOISY_ELL[0][2]) < 1e-9
                                                                 and abs(s09["damping"] - ks["s2_mu-4_a1_b0_ell0.9"]["damping"]) < 1e-9 and s09["npz_sha256"] == ks["s2_mu-4_a1_b0_ell0.9"]["sha256"]
                                                                 and s06["npz_sha256"] == ks["s2_mu-4_a1_b0_ell0.6"]["sha256"] and s065["npz_sha256"] == ks["s2_mu-4_a1_b0.5_ell0.6"]["sha256"] and s075["damping"] > 0 and s09["damping"] > 0)
    sig = float(300 * SIGMA0 / np.sqrt(rc.K)); out["sigma_input_c300"] = sig; out["checks"]["sigma_c300"] = bool(all(c["noise"]["sigma_input"] == sig for c in cases if c["kind"] == "noisy_subcritical" and c["noise"]["c"] == 300))
    out["partial"] = {c["id"]: dict(I_phys=[c["I_phys_min"], c["I_phys_max"], c["I_phys_negative_nodes"]], delivered_reference=[c["delivered_reference_min"], c["delivered_reference_max"], c["delivered_reference_sd"]]) for c in cases if c["kind"] == "autonomous" and c["ic"] == 1401}
    out["pass_all"] = bool(all(out["checks"].values()))
    with open(os.path.join(OUT, "checks_setup.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k not in ("ids",)}, indent=1, default=str)); return out


def run9_main():
    """Block 9 (ninth_queue.md, amended 11:25 to one record per setting): three partial-compensation records, two c = 300 records,
    two receptor-permutation controls, two noisy records at ell 0.75 and 0.9; IC 1401 / seed 4101; signals exported before scratch retirement."""
    if BLOCK != "block9":
        raise RuntimeError("run9 needs R1_FIT_BLOCK=block9")
    os.makedirs(OUT, exist_ok=True); ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time()
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=RELEASE, t0=t_open, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), pins=pins(),
               free_gb=free_gb(), phys_mem_gb=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, workers=WORKERS)
    cpath = os.path.join(OUT, "checks.json")
    chk = json.load(open(cpath)) if os.path.exists(cpath) else checks_main()
    if not chk.get("pass_all"):
        raise RuntimeError(f"checks failed: {chk['checks']}")
    S = s3.setup(); cs = checks_setup_block9(S)
    if not cs.get("pass_all"):
        raise RuntimeError(f"changed-setup checks failed: {cs['checks']}")
    run_queue(block9_cases(S), ledger, "block9_partial_compensation_maps_noise")
    score_main(ledger)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), output_bytes=rs.dir_bytes(os.path.join(OUT, "records")))
    print("block done", time.time() - t_open)


# ------------------------------------------------------------------ child: one record ---------------------
def record_main(case_path):
    threads = rs.enforce_threads(); c = json.load(open(case_path)); cid = c["id"]
    os.makedirs(os.path.join(OUT, "results"), exist_ok=True); res_path = os.path.join(OUT, "results", cid + ".json")
    log_path = os.path.join(OUT, "logs", cid + ".progress")
    def log(msg):
        with open(log_path, "a") as fh:
            fh.write(time.strftime("%H:%M:%S ") + msg + "\n")
    t_all = time.time(); sc = None
    try:
        S = s3.setup(); N = S["net"]["N"]; p0 = pins()
        if c.get("variant"):                                   # coupling variant: rebuild it here and verify against the case (worker-reconstruction check)
            import r1_variants as rv
            S = rv.apply(S, c["variant"])
            if S["net"]["W_sha"] != c["W_sha"] or S["net"]["base_W_sha"] != c["base_W_sha"]:
                raise RuntimeError(f"worker reconstructed a different {c['variant']} matrix than the case")
        if c.get("parent_mu") is not None:                     # parent override: rebuild the requested parent here and verify its fields against the case
            import r1_variants as rv
            S = rv.parent(S, c["parent_mu"]); P = S["parent"]
            if (P["I"], P["m"], P["h0"], P["beta_H"]) != (c["I"], c["m"], c["h0"], c["beta_H"]):
                raise RuntimeError(f"worker rebuilt a different mu = {c['parent_mu']} parent than the case")
        if c.get("W_sha") and s3.sha_arr(S["net"]["W"]) != c["W_sha"]:
            raise RuntimeError("worker network matrix differs from the case")
        noisy = c["kind"] == "noisy_subcritical"
        if c["kind"] == "autonomous" and c.get("input_convention", "").startswith("general"):   # block 9: general input helper, optional permuted map, reused original-map state
            import r1_variants as rv
            bov = float(c.get("beta_over_H", 0.0)); S, ch, ics = setup_auto(bov, (int(c["ic"]),), S=S); x0 = ics[c["ic"]][0]; P = S["parent"]; rho = S["net"]["rho"]; modal = (ch["x_star"], ch["p"])
            if c.get("map"):
                mi = rv.make_map(S["net"], list(S["net"]["labels"]), c["map"]["kind"], c["map"]["seed"])
                if mi["sha"] != c["map"]["sha"] or mi.get("perm_sha") != c["map"]["perm_sha"] or mi["original_sha"] != c["map"]["original_sha"]:
                    raise RuntimeError("worker reconstructed a different receptor map than the case")
                rho = mi["rho"]
                if c.get("chart_sha_map"):                                       # distribution-preserving maps: the projection chart follows the map
                    ch_map = s3.chart(dict(S, net=dict(S["net"], rho=rho)), bov)
                    if s3.chart_sha(ch_map) != c["chart_sha_map"]:
                        raise RuntimeError("map projection chart differs from the case")
                    modal = (ch_map["x_star"], ch_map["p"])                       # else: the original fixed diagnostic chart (z-map)
            bov_in = float(c["map_beta_over_own_H"]) if c.get("map_beta_over_own_H") is not None else bov   # block 11: a map with the physical beta held (gain in its own beta_H units)
            inp = rv.inputs_general(P["I"], c["alpha"], bov_in, c["G"], P["m"], S["net"], rho=rho); p = inp["p"]; G = c["G"]; m = P["m"]; sig = 0.0; gen = None
            if s3.sha_arr(x0) != c["x0_sha"] or s3.chart_sha(ch) != c["chart_sha"] or s3.sha_arr(p) != c["p_sha"] or abs(inp["beta"] - c["beta"]) > 1e-9:
                raise RuntimeError("initial state, chart, input vector or physical beta differs from the case")
        elif c["kind"] == "autonomous":
            bov = float(c.get("beta_over_H", 0.0)); S, ch, ics = setup_auto(bov, (int(c["ic"]),), S=S); x0 = ics[c["ic"]][0]; P = S["parent"]; inp = rc.inputs(P["I"], c["alpha"], bov, c["G"], P["m"], S["net"]); p = inp["p"]; G = c["G"]; m = P["m"]
            modal = (ch["x_star"], ch["p"]); sig = 0.0; gen = None
            if s3.sha_arr(x0) != c["x0_sha"] or s3.chart_sha(ch) != c["chart_sha"] or s3.sha_arr(p) != c["p_sha"]:
                raise RuntimeError("initial state, chart or input vector differs from the case")
        else:
            mu = float(c.get("mu", MU_SUB)); bov_n = float(c.get("beta_over_H", 0.0))
            if c.get("construction") == "general":
                s = setup_sub_general(S, mu, c["alpha"], bov_n, c["G"])
                if bool(s["reference_stable"]) != bool(c["reference_stable"]) or s["n_unstable"] != c["n_unstable"]:
                    raise RuntimeError("worker rebuilt a different coupled reference (stability or unstable count) than the case")
            else:
                s = setup_sub_mu(S, mu, c["alpha"], c["G"]) if (mu != MU_SUB or c.get("construction") == "algebraic") else setup_sub(S, c["alpha"], c["ell"], bov_n)
            x0 = s["x"].reshape(N, 10); p = s["p"]; G = s["G"]; m = s["m"]; modal = s["modal"]
            sig = c["noise"]["sigma_input"]; gen = rc.noise_stream(c["seed"], N)
            if s3.sha_arr(x0) != c["x0_sha"] or s3.sha_arr(p) != c["p_sha"] or s["npz_sha256"] != c["setting_npz_sha256"]:
                raise RuntimeError("equilibrium or input vector differs from the case")
        os.makedirs(SCRATCH, exist_ok=True); sc = FitScratch(SCRATCH, cid, N, c["dt"], c["T"], noisy)
        t0 = time.time(); run = run_record_fit(S, c, x0, p, G, m, modal, sc, sig=sig, gen=gen, log=log); sc.flush(); run_s = time.time() - t0; log(f"integration done {run_s:.0f} s")
        t0 = time.time(); res = analyze_record_fit(S, c, sc, run, p, G, m, xi=np.asarray(sc.maps["x"]) if noisy else None); analysis_s = time.time() - t0; log(f"analysis done {analysis_s:.0f} s")
        srcs = sc.sources(); arrays = s3.archive_auto(res, run, srcs); wins_n = len(c["windows"])
        expected = s3.expected_schema_auto(N, wins_n, arrays["coef"].shape[4], int(arrays["crossing_times"].size)); expected["raw_sources"] = {"shape": [len(srcs), 1], "dtype": "float64"}
        if noisy:
            arrays["fx_final"] = np.asarray(run["fx_final"], float); expected["fx_final"] = {"shape": [N, 2], "dtype": "float64"}
        ident = dict(case=cid, release=RELEASE, block=f"fit_{BLOCK}", x0_sha=c["x0_sha"], chart_sha=c.get("chart_sha"), setting=c.get("setting"), variant=c.get("variant"), W_sha=c.get("W_sha"))
        meta = dict(case=c, pins=p0, threads=threads, raw_sources=srcs, carrier_reasons=res["carrier_reason_text"], bold_reasons=res["bold_reason"], mu_eff=res["mu_eff"]); emeta = dict(case=c, pins=p0)
        st = dict(alloc=0); base, rec = s3.save_record(OUT, cid, arrays, expected, ident, meta, emeta, srcs, st)
        scratch_bytes = sc.bytes(); sig_checks = None
        if BLOCK in ("block9", "block10", "block11", "block12", "block13", "block14"):   # ninth/tenth queue, the local refinement and the grid: actual signals retained before scratch retirement
            import r1_signal_io as sio
            sig_checks = sio.export_signals(os.path.join(OUT, "signals", cid), c, S["net"], p, G, m, noisy, sc.maps, arrays); log("signals exported")
        rs.retire(base, ident, expected, emeta, scratch_root=rc.SCRATCH)
        out = dict(status="ok", id=cid, run_s=run_s, analysis_s=analysis_s, wall_s=time.time() - t_all, archive_bytes=st["alloc"], scratch_bytes=scratch_bytes, peak_rss_bytes=rs.rss_bytes(),
                   n_steps=run["n_steps"], npz_sha256=rec["npz_sha256"], flagged_bold_nodes=int(np.sum(arrays["flag"][2, :, 0, :])), bold_unassessed_nodes=int(np.sum(arrays["bold_status"] == 2)),
                   physical_ok_nodes=int(np.sum(arrays["physical_ok"])), carrier_assessed=int(np.sum(arrays["carrier_status"] == 0)), threads=threads, signal_export=sig_checks)
    except Exception as e:
        out = dict(status="failed", id=cid, error=repr(e), traceback=traceback.format_exc(), wall_s=time.time() - t_all, peak_rss_bytes=rs.rss_bytes(),
                   scratch_kept=[p for p in getattr(sc, "paths", {}).values() if os.path.exists(p)] if sc is not None else [])
    with open(res_path, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "traceback"}))
    sys.exit(0 if out["status"] == "ok" else 1)


# ------------------------------------------------------------------ parent: queue, ledger -------------------
def free_gb(path=HERE):
    return shutil.disk_usage(path).free / 1e9


def run_queue(cases, ledger, label):
    """Run the cases in child processes, at most WORKERS at a time; ledger one row per job; skip archived cases (resume)."""
    os.makedirs(os.path.join(OUT, "cases"), exist_ok=True); os.makedirs(os.path.join(OUT, "logs"), exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMBA_NUM_THREADS="1", R1_FIT_BLOCK=BLOCK)
    pending = []
    for c in cases:
        cp = os.path.join(OUT, "cases", c["id"] + ".json")
        if not os.path.exists(cp):
            with open(cp, "w") as fh:
                json.dump(c, fh, indent=1, default=str)
        rp = os.path.join(OUT, "results", c["id"] + ".json")
        if os.path.exists(os.path.join(OUT, "records", c["id"] + ".npz")) and os.path.exists(rp) and json.load(open(rp)).get("status") == "ok":
            ledger.add(kind="job_skipped", job=c["id"], note="archive present from an earlier run of this block"); continue
        pending.append((c, cp))
    running = {}; done = {}; t_phase = time.time(); ledger.add(kind="phase_open", phase=label, n_cases=len(pending), t0=t_phase)
    while pending or running:
        while pending and len(running) < WORKERS:
            if free_gb() < MIN_FREE_GB:
                ledger.add(kind="wait_disk", free_gb=free_gb()); time.sleep(30)
                if free_gb() < MIN_FREE_GB and not running:
                    raise RuntimeError(f"free disk below {MIN_FREE_GB} GB with nothing running")
                break
            c, cp = pending.pop(0); logf = open(os.path.join(OUT, "logs", c["id"] + ".log"), "w")
            pr = subprocess.Popen([sys.executable, os.path.abspath(__file__), "record", cp], cwd=HERE, env=env, stdout=logf, stderr=subprocess.STDOUT)
            running[c["id"]] = dict(proc=pr, log=logf, t0=time.time(), case=c); ledger.add(kind="job_start", job=c["id"], pid=pr.pid, t0=running[c["id"]]["t0"], free_gb=free_gb())
        time.sleep(5)
        for cid in list(running):
            r = running[cid]; rcode = r["proc"].poll()
            if rcode is None:
                continue
            r["log"].close(); wall = time.time() - r["t0"]; rp = os.path.join(OUT, "results", cid + ".json")
            res = json.load(open(rp)) if os.path.exists(rp) else dict(status="failed", error=f"no result file, exit code {rcode}")
            ledger.add(kind="job_done" if res.get("status") == "ok" else "job_failed", job=cid, charged_s=wall, wall_s=wall, exit_code=rcode, run_s=res.get("run_s"), analysis_s=res.get("analysis_s"),
                       output_bytes=res.get("archive_bytes", 0), scratch_bytes=res.get("scratch_bytes"), rss_bytes=res.get("peak_rss_bytes"), error=res.get("error"), free_gb=free_gb())
            done[cid] = res; del running[cid]
    ledger.add(kind="phase_done", phase=label, t0=t_phase, t1=time.time(), n_ok=sum(1 for v in done.values() if v.get("status") == "ok"), n_failed=sum(1 for v in done.values() if v.get("status") != "ok"))
    return done


# ------------------------------------------------------------------ selection ------------------------------
def pick_two(cands, lower_is_better_second=True):
    """cands: list of dict(key, pearson, rmse, G). Best Pearson and best RMSE; if the same, the next-best distinct Pearson;
    ties by the other score, then lower G. Returns the chosen list and the ranked tables."""
    ok = [c for c in cands if c["pearson"] is not None and c["rmse"] is not None]
    by_p = sorted(ok, key=lambda c: (-c["pearson"], c["rmse"], c["G"])); by_r = sorted(ok, key=lambda c: (c["rmse"], -c["pearson"], c["G"]))
    chosen = []
    if by_p:
        chosen.append(dict(by_p[0], reason="best target-matched Pearson"))
    if by_r:
        if chosen and by_r[0]["key"] == chosen[0]["key"]:
            nxt = next((c for c in by_p if c["key"] != chosen[0]["key"]), None)
            if nxt:
                chosen.append(dict(nxt, reason="next-best distinct Pearson (best RMSE coincided with best Pearson)"))
        else:
            chosen.append(dict(by_r[0], reason="best z-RMSE"))
    return chosen, dict(by_pearson=by_p, by_rmse=by_r, excluded=[c for c in cands if c not in ok])


def select_autonomous(scores):
    """Per alpha, among the 0.25-ms 300-s autonomous settings (existing ell 0.003/0.01/0.03 and the new ell 0.1/0.3/0.9):
    the mean of the W1/W2 ensemble scores where the BOLD FC is defined at both windows and no replicate has a flagged
    (constant-output or screened) BOLD node."""
    out = {}
    for a in rq.ALPHAS:
        cands = []
        for key, e in scores["native_setting"].items():
            if not key.startswith(f"autonomous_a{a}_b0.0_") or "_T300" not in key:
                continue
            ell = float(key.split("_ell")[1].split("_")[0]); recs = [r for r in scores["native"].values() if r["kind"] == "autonomous" and r["alpha"] == a and r["ell"] == ell and r["T"] == 300.0]
            flagged = sum(w["bold"].get("flagged_nodes", 0) for r in recs for w in r["windows"].values()); undefined = sum(1 for r in recs for w in r["windows"].values() if w["bold"].get("status") != "ok")
            c = dict(key=key, ell=ell, G=float(recs[0]["G"]), n_records=len(recs), pearson=e["mean_z_pearson"], rmse=e["mean_z_rmse"], flagged_nodes=flagged, undefined_windows=undefined,
                     windows=e["windows"])
            if flagged or undefined or e["n_windows"] != 2:
                c["pearson"] = None; c["note"] = "excluded: flagged BOLD node, undefined FC or missing window"
            cands.append(c)
        chosen, ranked = pick_two(cands); out[str(a)] = dict(chosen=chosen, ranked=ranked)
    return out


def select_subcritical(scores):
    """Per alpha, among the saved mu = -4, beta = 0 stable atlas settings with nonzero G: the stationary linear BOLD-FC
    scores choose promising G (not native fits)."""
    rows = {r["id"]: r for r in json.load(open(os.path.join(rc.OUT, "stage2", "T03_regime_map.json")))["rows"]}
    out = {}
    for a in rq.ALPHAS:
        cands = []
        for key, row in scores["stationary_linear"].items():
            if not key.startswith(f"s2_mu-4_a{a}_b0_ell") or key.endswith("_ell0"):
                continue
            ell = float(key.split("_ell")[1]); b = row["bold"]; rr = rows.get(key, {})
            c = dict(key=key, ell=ell, G=float(rr.get("G", np.nan)), pearson=b.get("z_pearson"), rmse=b.get("z_rmse"), raw_pearson=b.get("raw_pearson"), stable=rr.get("stable"), damping=rr.get("damping"))
            if b.get("status") != "ok" or not rr.get("stable"):
                c["pearson"] = None; c["note"] = "excluded: undefined FC or unstable"
            cands.append(c)
        chosen, ranked = pick_two(cands); out[str(a)] = dict(chosen=chosen, ranked=ranked)
    return out


# ------------------------------------------------------------------ checks ---------------------------------
def checks_main():
    os.makedirs(OUT, exist_ok=True); rs.enforce_threads(); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks={}); t_all = time.time()
    S, ch, ics = setup_auto(); N = S["net"]["N"]; net = S["net"]
    # 1 initial states and chart reproduce the Stage-3 setup archive
    z = np.load(os.path.join(rc.OUT, "stage3", "records", "stage3_setup.npz"))
    out["checks"]["stage3_initial_states_reproduced"] = bool(all(np.array_equal(ics[ic][0], z[f"ic_b0_ic{ic}_x0"]) for ic in rq.IC_S3) and np.array_equal(ch["x_star"], z["chart_b0_x_star"]) and np.array_equal(ch["p"], z["chart_b0_p"]))
    # 2 zero-noise kernel reproduces run_native bitwise (2 s, G > 0)
    P = S["parent"]; G = float(0.1 / P["h0"]); inp = rc.inputs(P["I"], 0, 0.0, G, P["m"], net); x0 = ics[1401][0]; modal = (ch["x_star"], ch["p"])
    t0 = time.time(); a = rc.run_native(x0, inp["p"], G, P["m"], DT, 2.0, net["csr"], modal, windows=((0.5, 2.0),), chunk=rc.steps(1.0, DT))
    b = run_native_noisy(x0, inp["p"], G, P["m"], DT, 2.0, net["csr"], modal, 0.0, None, None, windows=((0.5, 2.0),), chunk=rc.steps(1.0, DT))
    same = all(np.array_equal(a["mem"][k], b["mem"][k]) for k in ("r", "zp", "raw")) and np.array_equal(a["final"], b["final"]) and np.array_equal(a["filter_final"], b["filter_final"]) \
        and all(np.array_equal(a["acc"][k], b["acc"][k]) for k in a["acc"]) and np.all(b["mem"]["x"] == 0.0)
    out["checks"]["zero_noise_bitwise"] = bool(same); out["zero_noise_check_s"] = time.time() - t0
    # 3 linear-field limit: 1 ms (4 steps) of the noisy kernel from the coupled equilibrium against the RK4 recurrence
    s = setup_sub(S, 1, 0.3); cnet = rc.coupled_net(net, s["G"], s["m"], s["p"]); Jl, A, rstar = rc.port_matrices(cnet, s["x"])
    J, L = rc.dense_linear(dict(A=A, Jk=Jl, W=net["W"], G=s["G"])); Ah, Bh = rc.rk4_recurrence(J, L, DT)
    gen = rc.noise_stream(4101, N); dW = gen.standard_normal((4, N)) * np.sqrt(DT); sig = 1e-6
    o = run_native_noisy(s["x"].reshape(N, 10), s["p"], s["G"], s["m"], DT, 4 * DT, net["csr"], s["modal"], sig, None, None, windows=(), chunk=4, dW_fixed=dW)
    # y_{n+1} = A_h y_n + B_h (sigma dW_n): with w = sigma dW/h held over the step, h (I + hJ/2 + h^2J^2/6 + h^3J^3/24) L w = B_h sigma dW
    y = np.zeros(N * 10)
    for j in range(4):
        y = Ah @ y + Bh @ (sig * dW[j])
    y_native = (o["final"] - s["x"].reshape(N, 10)).ravel()
    rel = float(np.linalg.norm(y_native - y) / np.linalg.norm(y))
    out["checks"]["linear_field_one_ms_recurrence"] = bool(rel < 1e-4); out["linear_field_relative_error"] = rel; out["linear_field_setting"] = s["id"]
    # direct-drive observation: the filtered w after 4 steps equals the biquad applied to sigma dW/dt
    coef = nc.butter2_lowpass(nc.AA_CUTOFF_HZ, DT); fx = np.zeros(2); lx = None
    for j in range(4):
        lx = nk._biquad(coef, fx, sig * dW[j, 0] / DT)
    out["checks"]["direct_drive_filter"] = bool(abs(o["mem"]["x"][0, -1] - lx) <= 1e-15 * max(1.0, abs(lx)))
    # 4 noise increments: variance dt
    d = rc.noise_stream(4102, N).standard_normal((20000, N)) * np.sqrt(DT); out["increment_variance_over_dt"] = float(np.var(d) / DT)
    out["checks"]["increment_variance"] = bool(abs(out["increment_variance_over_dt"] - 1) < 0.05)
    # 5 scoring baselines and the undefined/invalid paths
    zt = cal.load_target(); bl = cal.baselines(zt); W = net["W"]; sc = float(np.corrcoef(W[IU], zt)[0, 1])
    out["checks"]["scoring_baselines"] = bool(abs(bl["mean_only_rmse"] - 0.192051) < 1e-6 and abs(bl["zero_rmse"] - 0.311253) < 1e-6 and abs(sc - 0.262744) < 1e-6)
    C = np.eye(3); C[1, 1] = 0.0; und = fs.fc_of(C) is None
    try:
        fs.score_edges(np.array([1.0 + 1e-9] + [0.1] * 3320), zt); inv = False
    except ValueError:
        inv = True
    ok_tol, _ = fs.score_edges(np.array([1.0 + 1e-12] + [0.1] * 3320), zt)
    out["checks"]["scoring_undefined_and_tolerance"] = bool(und and inv and ok_tol is not None)
    out["pass_all"] = bool(all(out["checks"].values())); out["wall_s"] = time.time() - t_all; out["peak_rss_bytes"] = rs.rss_bytes()
    with open(os.path.join(OUT, "checks.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps(out, indent=1, default=str)); return out


# ------------------------------------------------------------------ run ------------------------------------
def run_main():
    os.makedirs(OUT, exist_ok=True); ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time()
    ledger.add(kind="block_open", block="fit_block1", release=RELEASE, t0=t_open, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), pins=pins(), free_gb=free_gb())
    cpath = os.path.join(OUT, "checks.json")
    chk = json.load(open(cpath)) if os.path.exists(cpath) else checks_main()
    if not chk.get("pass_all"):
        raise RuntimeError(f"checks failed: {chk['checks']}")
    S, ch, ics = setup_auto()
    # A: 12 short autonomous records
    A = [auto_case(S, ch, ics, a, ell, ic, T_SHORT, WIN_SHORT, NORM_SHORT, "auto") for a in rq.ALPHAS for ell in ELL_NEW for ic in rq.IC_S3]
    run_queue(A, ledger, "A_short_autonomous")
    scores = fs.main(os.path.join(OUT, "scores_after_A"), [os.path.join(OUT, "records")])
    selA = select_autonomous(scores); selC = select_subcritical(scores)
    with open(os.path.join(OUT, "selection.json"), "w") as fh:
        json.dump(dict(rule="per alpha: best target-matched Pearson and best z-RMSE of the mean W1/W2 ensemble score; coincide -> next-best distinct Pearson; ties by the other score, then lower G",
                       autonomous=selA, subcritical_from_stationary_atlas=selC, created=time.strftime("%Y-%m-%d %H:%M:%S %Z")), fh, indent=1, default=str)
    # B: long autonomous
    B = [auto_case(S, ch, ics, int(a), c["ell"], ic, T_LONG, WIN_LONG, NORM_LONG, "long") for a, v in selA.items() for c in v["chosen"] for ic in rq.IC_S3]
    # C: long noisy subcritical
    C = []
    for a, v in selC.items():
        for c in v["chosen"]:
            s = setup_sub(S, int(a), c["ell"])
            C += [noisy_case(s, c_, seed) for c_ in C_NOISE for seed in SEEDS]
    run_queue(B + C, ledger, "B_C_long_records")
    score_main(ledger)
    ledger.add(kind="block_done", block="fit_block1", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), output_bytes=rs.dir_bytes(os.path.join(OUT, "records")))
    print("block done", time.time() - t_open)


def run2_main():
    """Block 2: eight long autonomous records at ell in ELL_BLOCK2, both alpha, both ICs; existing checks path (rerun into
    the new directory if absent), existing kernel, observation and scoring; block-1 long records scored beside them."""
    if BLOCK != "block2":
        raise RuntimeError("run2 needs R1_FIT_BLOCK=block2")
    os.makedirs(OUT, exist_ok=True); ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time()
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=RELEASE, t0=t_open, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), pins=pins(),
               free_gb=free_gb(), phys_mem_gb=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, workers=WORKERS)
    cpath = os.path.join(OUT, "checks.json")
    chk = json.load(open(cpath)) if os.path.exists(cpath) else checks_main()
    if not chk.get("pass_all"):
        raise RuntimeError(f"checks failed: {chk['checks']}")
    S, ch, ics = setup_auto()
    B = [auto_case(S, ch, ics, a, ell, ic, T_LONG, WIN_LONG, NORM_LONG, "long") for a in rq.ALPHAS for ell in ELL_BLOCK2 for ic in rq.IC_S3]
    run_queue(B, ledger, "block2_long_autonomous")
    score_main(ledger)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), output_bytes=rs.dir_bytes(os.path.join(OUT, "records")))
    print("block done", time.time() - t_open)


def checks_setup_block3(S):
    """Brief checks of the changed setup fields of block 3: the signed-receptor charts and initial states, the mu = -1
    homogeneous equilibrium at G = 107.6 (and its reproduction of the saved Stage-2 record at the last atlas grid point),
    the reused mu = -4 setting and the c = 100 noise amplitude."""
    import r1_stage2 as s2
    os.makedirs(OUT, exist_ok=True); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks={}); P = S["parent"]; N = S["net"]["N"]
    for bov in BLOCK3_BOV:
        ch = s3.chart(S, bov); ics = {ic: s3.initial_state(S, ch, ic) for ic in rq.IC_S3}
        inp = {a: rc.inputs(P["I"], a, bov, float(ell / P["h0"]), P["m"], S["net"]) for a, ell in BLOCK3_AUTO}
        out[f"chart_b{bov:g}"] = dict(beta=ch["beta"], I_init_min=float(ch["I_init"].min()), I_init_max=float(ch["I_init"].max()), all_above_hopf=bool(np.all(ch["I_init"] > rc.I_H)),
                                     unavailable=len(ch["unavailable"]), R_min=float(ch["R"].min()), R_max=float(ch["R"].max()), chart_sha=s3.chart_sha(ch),
                                     x0_finite={str(ic): bool(np.all(np.isfinite(ics[ic][0]))) for ic in rq.IC_S3}, x0_sha={str(ic): s3.sha_arr(ics[ic][0]) for ic in rq.IC_S3},
                                     I_phys={f"a{a}": [float(v["I_phys"].min()), float(v["I_phys"].max()), int(np.sum(v["I_phys"] < 0))] for a, v in inp.items()})
        out["checks"][f"chart_b{bov:g}_available"] = bool(not ch["unavailable"] and np.all(ch["R"] > 0) and all(np.all(np.isfinite(ics[ic][0])) for ic in rq.IC_S3))
    ch0 = s3.chart(S, 0.0); out["checks"]["chart_b0_unchanged"] = bool(s3.chart_sha(ch0) == json.load(open(os.path.join(FIT_DIR, "block2", "cases", "s3b_long_a1_b0_ell0.45_ic1401_dt0.25ms.json")))["chart_sha"])
    # mu = -1 equilibrium at the block setting and at the last saved atlas grid point
    s1 = setup_sub_mu(S, MU_ALT, 1, BLOCK3_MU1_G)
    out["mu-1_G107.6"] = {k: s1[k] for k in ("ell", "G", "I", "h0", "m", "damping", "residual", "eig_residual", "leading_eigenvalue", "leading_freq_hz", "leading_gamma", "leading_gamma_freq_hz", "n_gamma_pairs", "eig_residual_max")}
    out["mu-1_G107.6"]["x0_sha"] = s3.sha_arr(s1["x"].reshape(N, 10)); out["mu-1_G107.6"]["u_range"] = [float(s1["u"].min()), float(s1["u"].max())]; out["mu-1_G107.6"]["r_range"] = [float(s1["r"].min()), float(s1["r"].max())]
    out["checks"]["mu-1_G107.6_stable"] = bool(s1["damping"] > 0)
    rid = "s2_mu-1_a1_b0_ell0.1"; base = os.path.join(rc.OUT, "stage2", "records", rid); side = json.load(open(base + ".json")); z = np.load(base + ".npz")
    out["checks"]["stage2_mu-1_record_hash"] = bool(rc.sha(base + ".npz") == side["npz_sha256"])
    sg = setup_sub_mu(S, MU_ALT, 1, float(side["meta"]["case"]["G"]))
    out["mu-1_reproduction"] = dict(record=rid, G=float(side["meta"]["case"]["G"]), x_max_abs_diff=float(np.max(np.abs(sg["x"] - z["x"].ravel()))), p_max_abs_diff=float(np.max(np.abs(sg["p"] - z["p"]))),
                                    damping_here=sg["damping"], damping_saved=float(-np.max(z["lam"].real)), lam_sorted_max_abs_diff=float(np.max(np.abs(np.sort_complex(sg["lam"]) - np.sort_complex(z["lam"])))))
    out["checks"]["mu-1_reproduces_stage2_grid_point"] = bool(out["mu-1_reproduction"]["x_max_abs_diff"] < 1e-9 and abs(sg["damping"] - out["mu-1_reproduction"]["damping_saved"]) < 1e-8)
    brk = json.load(open(os.path.join(rc.OUT, "stage2", "T03_regime_map.json")))["brackets"]["mu-1_a1_b0"]
    out["mu-1_bracket"] = dict(G_lo=brk["G_lo"], G_hi=brk["G_hi"], fraction=BLOCK3_MU1_G / brk["G_lo"]); out["checks"]["mu-1_G_below_bracket"] = bool(BLOCK3_MU1_G < brk["G_lo"])
    # reused mu = -4 setting and the c = 100 amplitude
    s4 = setup_sub(S, 1, 0.6); out["mu-4_a1_ell0.6"] = dict(setting=s4["id"], npz_sha256=s4["npz_sha256"], damping=s4["damping"], G=s4["G"])
    out["checks"]["mu-4_setting_matches_block1"] = bool(json.load(open(os.path.join(FIT_DIR, "block1", "cases", "s3b_noisy_a1_b0_ell0.6_c1_seed4101_dt0.25ms.json")))["setting_npz_sha256"] == s4["npz_sha256"])
    sig = float(BLOCK3_C * SIGMA0 / np.sqrt(rc.K)); out["sigma_input_c100"] = sig; out["checks"]["sigma_c100"] = bool(abs(sig / float(SIGMA0 / np.sqrt(rc.K)) - BLOCK3_C) < 1e-12)
    out["pass_all"] = bool(all(out["checks"].values()))
    with open(os.path.join(OUT, "checks_setup.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps(out, indent=1, default=str)); return out


def checks_setup_block4(S):
    """Brief checks of the changed setup of block 4: charts at beta/beta_H = -1 and -1.5 and their initial states, the fresh
    ICs 1403/1404 on the -0.5 chart (chart hash equal to block 3), the saved mu = -4 beta/beta_H = +0.5 equilibrium at
    (alpha 1, ell 0.6) with its recorded beta and G, and the c = 100 amplitude."""
    os.makedirs(OUT, exist_ok=True); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks={}); P = S["parent"]; N = S["net"]["N"]
    for bov in BLOCK4_BOV:
        ch = s3.chart(S, bov); ics = {ic: s3.initial_state(S, ch, ic) for ic in rq.IC_S3}
        inp = {f"a{a}_ell{ell:g}": rc.inputs(P["I"], a, bov, float(ell / P["h0"]), P["m"], S["net"]) for a, ell in BLOCK4_AUTO}
        out[f"chart_b{bov:g}"] = dict(beta=ch["beta"], I_init_min=float(ch["I_init"].min()), I_init_max=float(ch["I_init"].max()), all_above_hopf=bool(np.all(ch["I_init"] > rc.I_H)),
                                     unavailable=len(ch["unavailable"]), R_min=float(ch["R"].min()), R_max=float(ch["R"].max()), lam_re_min=float(ch["lam"].real.min()), lam_re_max=float(ch["lam"].real.max()),
                                     local_freq_hz=[float(abs(ch["lam"].imag).min() / 2 / np.pi), float(abs(ch["lam"].imag).max() / 2 / np.pi)], chart_sha=s3.chart_sha(ch),
                                     x0_finite={str(ic): bool(np.all(np.isfinite(ics[ic][0]))) for ic in rq.IC_S3}, x0_sha={str(ic): s3.sha_arr(ics[ic][0]) for ic in rq.IC_S3},
                                     I_phys={k: [float(v["I_phys"].min()), float(v["I_phys"].max()), int(np.sum(v["I_phys"] < 0))] for k, v in inp.items()})
        out["checks"][f"chart_b{bov:g}_available"] = bool(not ch["unavailable"] and np.all(ch["R"] > 0) and np.all(ch["I_init"] > rc.I_H) and all(np.all(np.isfinite(ics[ic][0])) for ic in rq.IC_S3))
    f = BLOCK4_FRESH; ch = s3.chart(S, f["bov"]); ics = {ic: s3.initial_state(S, ch, ic) for ic in f["ics"]}
    ref = json.load(open(os.path.join(FIT_DIR, "block3", "cases", f"s3b_long_a{f['a']}_b{f['bov']:g}_ell{f['ell']:g}_ic1401_dt0.25ms.json")))
    out["fresh"] = dict(chart_sha=s3.chart_sha(ch), chart_sha_block3=ref["chart_sha"], p_sha_block3=ref["p_sha"], x0_sha={str(ic): s3.sha_arr(ics[ic][0]) for ic in f["ics"]},
                        x0_finite={str(ic): bool(np.all(np.isfinite(ics[ic][0]))) for ic in f["ics"]}, x0_absmax={str(ic): float(np.abs(ics[ic][0]).max()) for ic in f["ics"]})
    out["checks"]["fresh_chart_equals_block3"] = bool(s3.chart_sha(ch) == ref["chart_sha"] and all(np.all(np.isfinite(ics[ic][0])) for ic in f["ics"]))
    out["checks"]["fresh_ics_distinct"] = bool(len({s3.sha_arr(ics[ic][0]) for ic in f["ics"]} | {ref["x0_sha"]}) == len(f["ics"]) + 1)
    n = BLOCK4_NOISY; s = setup_sub(S, n["a"], n["ell"], n["bov"]); s0 = setup_sub(S, n["a"], n["ell"], 0.0)
    out["noisy_b0.5"] = dict(setting=s["id"], npz_sha256=s["npz_sha256"], G=s["G"], beta=s["beta"], damping=s["damping"], leading_freq_hz=s["leading_freq_hz"], u_range=s["u_range"], r_range=s["r_range"],
                             I_phys=[float(s["I_phys"].min()), float(s["I_phys"].max()), int(np.sum(s["I_phys"] < 0))], eig_residual_max=s["eig_residual_max"],
                             beta0_setting=s0["id"], beta0_damping=s0["damping"], same_G=bool(abs(s["G"] - s0["G"]) < 1e-9))
    out["checks"]["noisy_b0.5_stable_same_G"] = bool(s["damping"] > 0 and abs(s["G"] - s0["G"]) < 1e-9 and s["beta_over_H"] == n["bov"])
    sig = float(n["c"] * SIGMA0 / np.sqrt(rc.K)); out["sigma_input_c100"] = sig; out["checks"]["sigma_c100"] = bool(abs(sig / float(SIGMA0 / np.sqrt(rc.K)) - n["c"]) < 1e-12)
    out["pass_all"] = bool(all(out["checks"].values()))
    with open(os.path.join(OUT, "checks_setup.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps(out, indent=1, default=str)); return out


def block4_cases(S):
    A = []
    for bov in BLOCK4_BOV:
        S, ch, ics = setup_auto(bov)
        A += [auto_case(S, ch, ics, a, ell, ic, T_LONG, WIN_LONG, NORM_LONG, "long", bov) for a, ell in BLOCK4_AUTO for ic in rq.IC_S3]
    f = BLOCK4_FRESH; S, ch, ics = setup_auto(f["bov"], f["ics"])
    F = [auto_case(S, ch, ics, f["a"], f["ell"], ic, T_LONG, WIN_LONG, NORM_LONG, "long", f["bov"], ic_set="fresh") for ic in f["ics"]]
    n = BLOCK4_NOISY; s = setup_sub(S, n["a"], n["ell"], n["bov"])
    C = [noisy_case(s, n["c"], seed) for seed in SEEDS]
    return A + F + C


def run4_main():
    """Block 4: eight compensated long records at beta/beta_H = -1 and -1.5 (ell 0.45, 0.6), two fresh-IC records at the
    current candidate, two noisy mu = -4 records at beta/beta_H = +0.5, c = 100."""
    if BLOCK != "block4":
        raise RuntimeError("run4 needs R1_FIT_BLOCK=block4")
    os.makedirs(OUT, exist_ok=True); ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time()
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=RELEASE, t0=t_open, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), pins=pins(),
               free_gb=free_gb(), phys_mem_gb=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, workers=WORKERS)
    cpath = os.path.join(OUT, "checks.json")
    chk = json.load(open(cpath)) if os.path.exists(cpath) else checks_main()
    if not chk.get("pass_all"):
        raise RuntimeError(f"checks failed: {chk['checks']}")
    S = s3.setup(); cs = checks_setup_block4(S)
    if not cs.get("pass_all"):
        raise RuntimeError(f"changed-setup checks failed: {cs['checks']}")
    run_queue(block4_cases(S), ledger, "block4_receptor_extension")
    score_main(ledger)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), output_bytes=rs.dir_bytes(os.path.join(OUT, "records")))
    print("block done", time.time() - t_open)


def checks_setup_block5(S):
    """Brief checks of the changed setup of block 5: the beta/beta_H = -2 chart and initial states, the -1.5 chart equal to
    block 4, the fresh ICs on it, and the inputs at ell 0.525."""
    os.makedirs(OUT, exist_ok=True); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks={}); P = S["parent"]
    for bov in sorted({b for _, _, b in BLOCK5_AUTO}):
        ch = s3.chart(S, bov); ics = {ic: s3.initial_state(S, ch, ic) for ic in rq.IC_S3}
        inp = {f"a{a}_ell{ell:g}": rc.inputs(P["I"], a, bov, float(ell / P["h0"]), P["m"], S["net"]) for a, ell, b in BLOCK5_AUTO if b == bov}
        out[f"chart_b{bov:g}"] = dict(beta=ch["beta"], I_init_min=float(ch["I_init"].min()), I_init_max=float(ch["I_init"].max()), min_margin_above_I_H=float(ch["I_init"].min() - rc.I_H),
                                     all_above_hopf=bool(np.all(ch["I_init"] > rc.I_H)), unavailable=len(ch["unavailable"]), R_min=float(ch["R"].min()), R_max=float(ch["R"].max()),
                                     lam_re_min=float(ch["lam"].real.min()), lam_re_max=float(ch["lam"].real.max()), local_freq_hz=[float(abs(ch["lam"].imag).min() / 2 / np.pi), float(abs(ch["lam"].imag).max() / 2 / np.pi)],
                                     chart_sha=s3.chart_sha(ch), x0_finite={str(ic): bool(np.all(np.isfinite(ics[ic][0]))) for ic in rq.IC_S3}, x0_sha={str(ic): s3.sha_arr(ics[ic][0]) for ic in rq.IC_S3},
                                     G={k: float(v) for k, v in {f"ell{ell:g}": ell / P["h0"] for _, ell, b in BLOCK5_AUTO if b == bov}.items()},
                                     I_phys={k: [float(v["I_phys"].min()), float(v["I_phys"].max()), int(np.sum(v["I_phys"] < 0))] for k, v in inp.items()})
        out["checks"][f"chart_b{bov:g}_available"] = bool(not ch["unavailable"] and np.all(ch["R"] > 0) and np.all(ch["I_init"] > rc.I_H) and all(np.all(np.isfinite(ics[ic][0])) for ic in rq.IC_S3))
    ref = json.load(open(os.path.join(FIT_DIR, "block4", "cases", "s3b_long_a1_b-1.5_ell0.45_ic1401_dt0.25ms.json")))
    out["checks"]["chart_b-1.5_equals_block4"] = bool(out["chart_b-1.5"]["chart_sha"] == ref["chart_sha"])
    f = BLOCK5_FRESH; ch = s3.chart(S, f["bov"]); ics = {ic: s3.initial_state(S, ch, ic) for ic in f["ics"]}
    out["fresh"] = dict(chart_sha=s3.chart_sha(ch), x0_sha={str(ic): s3.sha_arr(ics[ic][0]) for ic in f["ics"]}, x0_finite={str(ic): bool(np.all(np.isfinite(ics[ic][0]))) for ic in f["ics"]},
                        x0_absmax={str(ic): float(np.abs(ics[ic][0]).max()) for ic in f["ics"]}, block4_x0_sha_ic1401=ref["x0_sha"])
    out["checks"]["fresh_on_block4_chart"] = bool(s3.chart_sha(ch) == ref["chart_sha"] and all(np.all(np.isfinite(ics[ic][0])) for ic in f["ics"]))
    out["checks"]["fresh_ics_distinct"] = bool(len({s3.sha_arr(ics[ic][0]) for ic in f["ics"]} | {ref["x0_sha"]}) == len(f["ics"]) + 1)
    out["pass_all"] = bool(all(out["checks"].values()))
    with open(os.path.join(OUT, "checks_setup.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps(out, indent=1, default=str)); return out


def block5_cases(S):
    A = []
    for a, ell, bov in BLOCK5_AUTO:
        S, ch, ics = setup_auto(bov)
        A += [auto_case(S, ch, ics, a, ell, ic, T_LONG, WIN_LONG, NORM_LONG, "long", bov) for ic in rq.IC_S3]
    f = BLOCK5_FRESH; S, ch, ics = setup_auto(f["bov"], f["ics"])
    return A + [auto_case(S, ch, ics, f["a"], f["ell"], ic, T_LONG, WIN_LONG, NORM_LONG, "long", f["bov"], ic_set="fresh") for ic in f["ics"]]


def run5_main():
    """Block 5: eight compensated long records: beta/beta_H = -2 at ell 0.45, -1.5 and -2 at ell 0.525 (ICs 1401/1402), and
    fresh ICs 1403/1404 at beta/beta_H = -1.5, ell 0.45."""
    if BLOCK != "block5":
        raise RuntimeError("run5 needs R1_FIT_BLOCK=block5")
    os.makedirs(OUT, exist_ok=True); ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time()
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=RELEASE, t0=t_open, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), pins=pins(),
               free_gb=free_gb(), phys_mem_gb=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, workers=WORKERS)
    cpath = os.path.join(OUT, "checks.json")
    chk = json.load(open(cpath)) if os.path.exists(cpath) else checks_main()
    if not chk.get("pass_all"):
        raise RuntimeError(f"checks failed: {chk['checks']}")
    S = s3.setup(); cs = checks_setup_block5(S)
    if not cs.get("pass_all"):
        raise RuntimeError(f"changed-setup checks failed: {cs['checks']}")
    run_queue(block5_cases(S), ledger, "block5_receptor_ladder")
    score_main(ledger)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), output_bytes=rs.dir_bytes(os.path.join(OUT, "records")))
    print("block done", time.time() - t_open)


def checks_setup_block6(S0):
    """Brief checks of the block-6 variant: row orientation of Wbar (rows sum to one, columns do not; Wbar_ij = W_ij / d_i;
    asymmetric; spectral radius one), dense-versus-sparse product, the compensated input identity in field and observation,
    exact reuse of the saved initial states and G of the comparator cases, and distinct score grouping."""
    import r1_variants as rv, r1_observe as ro
    os.makedirs(OUT, exist_ok=True); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks={}); S = rv.apply(S0, BLOCK6_VARIANT)
    W = S0["net"]["W"]; d = W.sum(1); Wb = S["net"]["W"]; N = W.shape[0]; P = S["parent"]
    out["matrix"] = dict(variant=BLOCK6_VARIANT, W_sha=S["net"]["W_sha"], base_W_sha=S["net"]["base_W_sha"], row_sum_min=float(Wb.sum(1).min()), row_sum_max=float(Wb.sum(1).max()),
                         col_sum_min=float(Wb.sum(0).min()), col_sum_max=float(Wb.sum(0).max()), max_abs_asymmetry=float(np.max(np.abs(Wb - Wb.T))), base_symmetric=bool(np.allclose(W, W.T)),
                         spectral_radius=float(np.max(np.abs(np.linalg.eigvals(Wb)))), base_spectral_radius=float(np.max(np.abs(np.linalg.eigvals(W)))), d_min=float(d.min()), d_max=float(d.max()),
                         max_abs_err_Wij_over_di=float(np.max(np.abs(Wb - W / d[:, None]))), nnz=int(np.count_nonzero(Wb)), base_nnz=int(np.count_nonzero(W)))
    out["checks"]["row_orientation"] = bool(np.allclose(Wb.sum(1), 1.0, atol=1e-12) and out["matrix"]["max_abs_err_Wij_over_di"] == 0.0 and out["matrix"]["max_abs_asymmetry"] > 1e-3
                                            and abs(out["matrix"]["spectral_radius"] - 1.0) < 1e-9 and out["matrix"]["nnz"] == out["matrix"]["base_nnz"])
    # dense-versus-sparse product on random senders (the field uses the CSR, the drive the dense matrix)
    rng = np.random.Generator(np.random.PCG64(6)); v = rng.standard_normal(N); rp, ci, wv = S["net"]["csr"]
    sp = np.array([np.dot(wv[rp[i]:rp[i + 1]], v[ci[rp[i]:rp[i + 1]]]) for i in range(N)]); out["dense_vs_sparse_max_abs"] = float(np.max(np.abs(sp - Wb @ v)))
    out["checks"]["dense_vs_sparse"] = bool(out["dense_vs_sparse_max_abs"] < 1e-12)
    # compensated input identity: p = I + beta eta (alpha 1, new row sums), I_phys = I + beta eta - G m; the drive at the reference rate equals 270 m + p
    out["inputs"] = {}
    for a, ell, bov in BLOCK6_AUTO:
        G = float(ell / P["h0"]); inp = rc.inputs(P["I"], a, bov, G, P["m"], S["net"]); eta = S["net"]["rho"]
        p_expect = P["I"] + inp["beta"] * eta; iph_expect = P["I"] + inp["beta"] * eta - G * P["m"]
        X = ro.drive(np.full((N, 1), P["m"]), inp["p"], Wb, G, P["m"])[:, 0]
        out["inputs"][f"b{bov:g}"] = dict(G=G, beta=inp["beta"], p_minus_expected=float(np.max(np.abs(inp["p"] - p_expect))), I_phys_minus_expected=float(np.max(np.abs(inp["I_phys"] - iph_expect))),
                                          I_phys_min=float(inp["I_phys"].min()), I_phys_max=float(inp["I_phys"].max()), I_phys_negative_nodes=int(np.sum(inp["I_phys"] < 0)),
                                          drive_at_reference_minus_expected=float(np.max(np.abs(X - (rc.M_LOCAL * P["m"] + inp["p"])))))
        out["checks"][f"compensated_input_identity_b{bov:g}"] = bool(out["inputs"][f"b{bov:g}"]["p_minus_expected"] < 1e-9 and out["inputs"][f"b{bov:g}"]["I_phys_minus_expected"] < 1e-9
                                                                      and out["inputs"][f"b{bov:g}"]["drive_at_reference_minus_expected"] < 1e-9)
    # exact reuse of the saved initial states, chart and G of the comparator cases; distinct ids and score keys
    out["comparators"] = {}
    for a, ell, bov in BLOCK6_AUTO:
        blk, stem = BLOCK6_COMPARATORS[bov]; S_, ch, ics = setup_auto(bov, rq.IC_S3, S=S)
        for ic in rq.IC_S3:
            ref = json.load(open(os.path.join(FIT_DIR, blk, "cases", f"{stem}_ic{ic}_dt0.25ms.json"))); new = auto_case(S, ch, ics, a, ell, ic, T_LONG, WIN_LONG, NORM_LONG, "longrn", bov)
            out["comparators"][new["id"]] = dict(comparator=ref["id"], x0_equal=bool(new["x0_sha"] == ref["x0_sha"]), chart_equal=bool(new["chart_sha"] == ref["chart_sha"]), G_equal=bool(new["G"] == ref["G"]),
                                                p_differs=bool(new["p_sha"] != ref["p_sha"]), id_distinct=bool(new["id"] != ref["id"]), key_new=fs.setting_key(dict(new, noise=None)), key_ref=fs.setting_key(dict(ref, noise=None)))
    out["checks"]["initial_states_and_G_reused"] = bool(all(v["x0_equal"] and v["chart_equal"] and v["G_equal"] for v in out["comparators"].values()))
    out["checks"]["distinct_ids_and_score_groups"] = bool(all(v["id_distinct"] and v["key_new"] != v["key_ref"] and v["key_new"].endswith("_rownorm") for v in out["comparators"].values()))
    out["pass_all"] = bool(all(out["checks"].values()))
    with open(os.path.join(OUT, "checks_setup.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps(out, indent=1, default=str)); return out


def block6_cases(S0):
    import r1_variants as rv
    S = rv.apply(S0, BLOCK6_VARIANT); A = []
    for a, ell, bov in BLOCK6_AUTO:
        S, ch, ics = setup_auto(bov, rq.IC_S3, S=S)
        A += [auto_case(S, ch, ics, a, ell, ic, T_LONG, WIN_LONG, NORM_LONG, "longrn", bov) for ic in rq.IC_S3]
    return A


def run6_main():
    """Block 6: four compensated long records on the receiver-normalized network Wbar (beta/beta_H 0 and -1.5 at ell 0.45,
    ICs 1401/1402), compared with the saved spectral-normalized records of blocks 2 and 4."""
    if BLOCK != "block6":
        raise RuntimeError("run6 needs R1_FIT_BLOCK=block6")
    os.makedirs(OUT, exist_ok=True); ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time()
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=RELEASE, variant=BLOCK6_VARIANT, t0=t_open, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), pins=pins(),
               free_gb=free_gb(), phys_mem_gb=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, workers=WORKERS)
    cpath = os.path.join(OUT, "checks.json")
    chk = json.load(open(cpath)) if os.path.exists(cpath) else checks_main()
    if not chk.get("pass_all"):
        raise RuntimeError(f"checks failed: {chk['checks']}")
    S0 = s3.setup(); cs = checks_setup_block6(S0)
    if not cs.get("pass_all"):
        raise RuntimeError(f"changed-setup checks failed: {cs['checks']}")
    run_queue(block6_cases(S0), ledger, "block6_rownorm")
    score_main(ledger)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), output_bytes=rs.dir_bytes(os.path.join(OUT, "records")))
    print("block done", time.time() - t_open)


def checks_setup_block7(S0, Gs=BLOCK7_G, n_expected=8, ref_block=None):
    """Brief checks of the block-7 parent override: the actual original W, the rebuilt mu = +1 parent against the ladder root
    and the T05 table (mean provenance and qualification), beta_H and h0 recomputed, the compensation identity in field and
    observation with the parent's own mean, finite initial states, the same state across G at fixed (beta, IC), the mu = +4
    default reproduced setup-only (parent fields and the saved block-2 chart and initial-state hashes), distinct ids and keys."""
    import r1_variants as rv, r1_observe as ro
    os.makedirs(OUT, exist_ok=True); out = dict(created=time.strftime("%Y-%m-%d %H:%M:%S %Z"), checks={}); N = S0["net"]["N"]
    # original W (no variant): hash equal to the base hash recorded by the block-6 variant checks and to the block-2 default network
    base6 = json.load(open(os.path.join(FIT_DIR, "block6", "checks_setup.json")))["matrix"]["base_W_sha"]
    out["W_sha"] = s3.sha_arr(S0["net"]["W"]); out["checks"]["original_W"] = bool(out["W_sha"] == base6 and S0["net"].get("variant") is None)
    # rebuilt parent against the ladder and T05
    S = rv.parent(S0, BLOCK7_MU); P = S["parent"]; t05 = json.load(open(os.path.join(rc.ROOT, s3.PRED["t05"]))); row = t05["decision"]["table"][str(BLOCK7_MU)]; lad = rc.ladder()
    out["parent"] = {k: P[k] for k in ("mu", "I", "m", "h0", "beta_H", "m_provenance", "t05_native_qualified", "local_lambda")}
    out["parent"]["I_minus_I_H"] = P["I"] - rc.I_H; out["parent"]["beta_H_formula"] = float((P["I"] - rc.I_H) / (-S0["net"]["rho"].min()))
    out["checks"]["parent_from_ladder_and_t05"] = bool(P["I"] == lad[BLOCK7_MU] and P["m"] == float(row["compensation_mean"]) and row.get("native_qualified") is True
                                                         and abs(P["beta_H"] - out["parent"]["beta_H_formula"]) < 1e-12 and P["h0"] == rc.local_point(P["I"], S0["hc"]["x_H"])["h0"])
    # default parent reproduced setup-only
    S4 = rv.parent(S0, 4.0); P4 = S4["parent"]; ref = json.load(open(os.path.join(FIT_DIR, "block2", "cases", "s3b_long_a1_b0_ell0.45_ic1401_dt0.25ms.json")))
    _, ch4, ics4 = setup_auto(0.0, (1401,), S=S4)
    out["default_parent"] = dict(I=P4["I"], m=P4["m"], h0=P4["h0"], beta_H=P4["beta_H"], chart_sha_equal_block2=bool(s3.chart_sha(ch4) == ref["chart_sha"]), x0_sha_equal_block2=bool(s3.sha_arr(ics4[1401][0]) == ref["x0_sha"]))
    out["checks"]["mu4_default_reproduced"] = bool(all(P4[k] == S0["parent"][k] for k in ("I", "m", "h0", "beta_H")) and out["default_parent"]["chart_sha_equal_block2"] and out["default_parent"]["x0_sha_equal_block2"])
    # charts, initial states, compensation identity, same state across G
    out["charts"] = {}; out["inputs"] = {}; out["cases"] = {}
    for bov in BLOCK7_BOV:
        S_, ch, ics = setup_auto(bov, rq.IC_S3, S=S); I_init = ch["I_init"]
        out["charts"][f"b{bov:g}"] = dict(beta=ch["beta"], I_init_min=float(I_init.min()), I_init_max=float(I_init.max()), min_margin_above_I_H=float(I_init.min() - rc.I_H), all_above_hopf=bool(np.all(I_init > rc.I_H)),
                                          unavailable=len(ch["unavailable"]), R_min=float(ch["R"].min()), R_max=float(ch["R"].max()), lam_re_min=float(ch["lam"].real.min()), lam_re_max=float(ch["lam"].real.max()),
                                          local_freq_hz=[float(abs(ch["lam"].imag).min() / 2 / np.pi), float(abs(ch["lam"].imag).max() / 2 / np.pi)], chart_sha=s3.chart_sha(ch),
                                          x0_finite={str(ic): bool(np.all(np.isfinite(ics[ic][0]))) for ic in rq.IC_S3}, x0_sha={str(ic): s3.sha_arr(ics[ic][0]) for ic in rq.IC_S3})
        out["checks"][f"chart_b{bov:g}_available"] = bool(not ch["unavailable"] and np.all(ch["R"] > 0) and np.all(I_init > rc.I_H) and all(np.all(np.isfinite(ics[ic][0])) for ic in rq.IC_S3))
        for G in Gs:
            inp = rc.inputs(P["I"], 1, bov, G, P["m"], S["net"]); eta = S["net"]["rho"]; d = S["net"]["k"]
            p_expect = P["I"] + inp["beta"] * eta; iph_expect = P["I"] + inp["beta"] * eta - G * P["m"] * d
            X = ro.drive(np.full((N, 1), P["m"]), inp["p"], S["net"]["W"], G, P["m"])[:, 0]
            key = f"b{bov:g}_G{G:.6g}"
            out["inputs"][key] = dict(G=G, ell=round(G * P["h0"], 6), beta=inp["beta"], p_minus_expected=float(np.max(np.abs(inp["p"] - p_expect))), I_phys_minus_expected=float(np.max(np.abs(inp["I_phys"] - iph_expect))),
                                      I_phys_min=float(inp["I_phys"].min()), I_phys_max=float(inp["I_phys"].max()), I_phys_negative_nodes=int(np.sum(inp["I_phys"] < 0)),
                                      drive_at_reference_minus_expected=float(np.max(np.abs(X - (rc.M_LOCAL * P["m"] + inp["p"])))))
            out["checks"][f"compensated_input_identity_{key}"] = bool(out["inputs"][key]["p_minus_expected"] < 1e-9 and out["inputs"][key]["I_phys_minus_expected"] < 1e-9 and out["inputs"][key]["drive_at_reference_minus_expected"] < 1e-9)
            for ic in rq.IC_S3:
                new = auto_case(S, ch, ics, 1, None, ic, T_LONG, WIN_LONG, NORM_LONG, "longp1", bov, G=G)
                out["cases"][new["id"]] = dict(x0_sha=new["x0_sha"], chart_sha=new["chart_sha"], key=fs.setting_key(dict(new, noise=None)), mu=new["mu"], ell=new["ell"])
    ids = list(out["cases"])
    if len(Gs) > 1:
        same_state = all(out["cases"][f"s3b_longp1_a1_b{bov:g}_G{Gs[0]:.6g}_ic{ic}_dt0.25ms"]["x0_sha"] == out["cases"][f"s3b_longp1_a1_b{bov:g}_G{Gs[1]:.6g}_ic{ic}_dt0.25ms"]["x0_sha"] for bov in BLOCK7_BOV for ic in rq.IC_S3)
    else:                                                # one G: the state must equal the saved reference block's state at the same beta and IC
        same_state = all(out["cases"][f"s3b_longp1_a1_b{bov:g}_G{Gs[0]:.6g}_ic{ic}_dt0.25ms"]["x0_sha"] == json.load(open(os.path.join(FIT_DIR, ref_block, "cases", f"s3b_longp1_a1_b{bov:g}_G{BLOCK7_G[1]:.6g}_ic{ic}_dt0.25ms.json")))["x0_sha"]
                         for bov in BLOCK7_BOV for ic in rq.IC_S3)
    out["checks"]["same_state_across_G"] = bool(same_state)
    out["checks"]["distinct_ids_and_score_groups"] = bool(len(set(ids)) == n_expected and all(v["key"].endswith("_mu1") and v["mu"] == 1.0 for v in out["cases"].values()) and len({v["key"] for v in out["cases"].values()}) == 2 * len(Gs)
                                                           and not any(os.path.exists(os.path.join(FIT_DIR, b, "cases", i + ".json")) for b in EXTRA_RECORD_DIRS for i in ids))
    out["pass_all"] = bool(all(out["checks"].values()))
    with open(os.path.join(OUT, "checks_setup.json"), "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    print(json.dumps(out, indent=1, default=str)); return out


def block7_cases(S0, Gs=BLOCK7_G):
    import r1_variants as rv
    S = rv.parent(S0, BLOCK7_MU); A = []
    for bov in BLOCK7_BOV:
        S, ch, ics = setup_auto(bov, rq.IC_S3, S=S)
        A += [auto_case(S, ch, ics, 1, None, ic, T_LONG, WIN_LONG, NORM_LONG, "longp1", bov, G=G) for G in Gs for ic in rq.IC_S3]
    return A


def run8_main():
    """Block 8: four compensated long records at the mu = +1 parent and the midpoint G 162.0059 (beta/beta_H 0 and -1.5, ICs
    1401/1402, the block-7 charts and initial states), between the saved G 81 and G 324 records."""
    if BLOCK != "block8":
        raise RuntimeError("run8 needs R1_FIT_BLOCK=block8")
    os.makedirs(OUT, exist_ok=True); ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time()
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=RELEASE, parent_mu=BLOCK7_MU, G=list(BLOCK8_G), t0=t_open, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), pins=pins(),
               free_gb=free_gb(), phys_mem_gb=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, workers=WORKERS)
    cpath = os.path.join(OUT, "checks.json")
    chk = json.load(open(cpath)) if os.path.exists(cpath) else checks_main()
    if not chk.get("pass_all"):
        raise RuntimeError(f"checks failed: {chk['checks']}")
    S0 = s3.setup(); cs = checks_setup_block7(S0, Gs=BLOCK8_G, n_expected=4, ref_block="block7")
    if not cs.get("pass_all"):
        raise RuntimeError(f"changed-setup checks failed: {cs['checks']}")
    run_queue(block7_cases(S0, BLOCK8_G), ledger, "block8_mu1_midpoint")
    score_main(ledger)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), output_bytes=rs.dir_bytes(os.path.join(OUT, "records")))
    print("block done", time.time() - t_open)


def run7_main():
    """Block 7: eight compensated long records at the mu = +1 parent (original W; G 81.0029 and 324.0117; beta/beta_H 0 and
    -1.5; ICs 1401/1402), compared with the saved mu = +4 records at G 324.0117."""
    if BLOCK != "block7":
        raise RuntimeError("run7 needs R1_FIT_BLOCK=block7")
    os.makedirs(OUT, exist_ok=True); ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time()
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=RELEASE, parent_mu=BLOCK7_MU, t0=t_open, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), pins=pins(),
               free_gb=free_gb(), phys_mem_gb=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, workers=WORKERS)
    cpath = os.path.join(OUT, "checks.json")
    chk = json.load(open(cpath)) if os.path.exists(cpath) else checks_main()
    if not chk.get("pass_all"):
        raise RuntimeError(f"checks failed: {chk['checks']}")
    S0 = s3.setup(); cs = checks_setup_block7(S0)
    if not cs.get("pass_all"):
        raise RuntimeError(f"changed-setup checks failed: {cs['checks']}")
    run_queue(block7_cases(S0), ledger, "block7_mu1_parent")
    score_main(ledger)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), output_bytes=rs.dir_bytes(os.path.join(OUT, "records")))
    print("block done", time.time() - t_open)


def run3_main():
    """Block 3: eight signed-receptor long autonomous records, two mu = -4 and two mu = -1 noisy records at c = 100."""
    if BLOCK != "block3":
        raise RuntimeError("run3 needs R1_FIT_BLOCK=block3")
    os.makedirs(OUT, exist_ok=True); ledger = rs.Ledger(os.path.join(OUT, "ledger.json")); t_open = time.time()
    ledger.add(kind="block_open", block=f"fit_{BLOCK}", release=RELEASE, t0=t_open, git_head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=rc.ROOT, text=True).strip(), pins=pins(),
               free_gb=free_gb(), phys_mem_gb=os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9, workers=WORKERS)
    cpath = os.path.join(OUT, "checks.json")
    chk = json.load(open(cpath)) if os.path.exists(cpath) else checks_main()
    if not chk.get("pass_all"):
        raise RuntimeError(f"checks failed: {chk['checks']}")
    S = s3.setup(); cs = checks_setup_block3(S)
    if not cs.get("pass_all"):
        raise RuntimeError(f"changed-setup checks failed: {cs['checks']}")
    A = []
    for bov in BLOCK3_BOV:
        S, ch, ics = setup_auto(bov)
        A += [auto_case(S, ch, ics, a, ell, ic, T_LONG, WIN_LONG, NORM_LONG, "long", bov) for a, ell in BLOCK3_AUTO for ic in rq.IC_S3]
    s4 = setup_sub(S, 1, 0.6); s1 = setup_sub_mu(S, MU_ALT, 1, BLOCK3_MU1_G)
    C = [noisy_case(s4, BLOCK3_C, seed) for seed in SEEDS] + [noisy_case(s1, BLOCK3_C, seed) for seed in SEEDS]
    run_queue(A + C, ledger, "block3_receptor_and_noise")
    score_main(ledger)
    ledger.add(kind="block_done", block=f"fit_{BLOCK}", t0=t_open, t1=time.time(), wall_s=time.time() - t_open, processing_s=ledger.processing_s(), output_bytes=rs.dir_bytes(os.path.join(OUT, "records")))
    print("block done", time.time() - t_open)


# ------------------------------------------------------------------ scoring, plots, report ------------------
def regime_descriptors(p):
    a = np.load(p); wn = a["f_cross"].shape[0]; d = {}
    for w in range(wn):
        ok = a["carrier_status"][w] == 0; f = a["f_cross"][w][ok]
        d[str(w)] = dict(carrier_assessed=int(ok.sum()), carrier_median_hz=float(np.median(f)) if f.size else None, carrier_min_hz=float(f.min()) if f.size else None, carrier_max_hz=float(f.max()) if f.size else None,
                         rate_mean_median=float(np.median(a["rate_window"][w, :, 0])), rate_rms_median=float(np.median(a["rate_window"][w, :, 1])), rate_rms_min=float(a["rate_window"][w, :, 1].min()),
                         bold_power_median=float(np.median(a["power"][2, w, 0])), drive_power_median=float(np.median(a["power"][1, w, 0])), flagged_bold_nodes=int(a["flag"][2, w, 0].sum()),
                         phase_valid_nodes=int(a["phase_valid"][w].sum()), kuramoto=float(a["kuramoto"][w, 0]) if a["kuramoto"][w, 0] >= 0 else None,
                         locked_pairs=int(np.sum((a["plv"][w][IU] >= s3.LOCK_PLV))) if np.all(a["plv"][w][IU] >= 0) else None, delivered_mean_median=float(np.median(a["delivered_mean"][w])),
                         incoming_rms_median=float(np.median(a["incoming_rms"][w])), mu_eff_median=float(np.median(a["mu_eff"][w, :, 0])) if np.all(a["mu_eff_status"][w] == 0) else None)
    d["physical_ok_nodes"] = int(a["physical_ok"].sum()); d["bold_unassessed_nodes"] = int(np.sum(a["bold_status"] == 2)); d["n_windows"] = wn
    return d


def score_main(ledger=None):
    t0 = time.time(); scores = fs.main(os.path.join(OUT, "scores"), [os.path.join(OUT, "records")] + EXTRA_RECORD_DIRS); zt = cal.load_target()
    recs = {os.path.basename(p)[:-4]: p for d in EXTRA_RECORD_DIRS + [os.path.join(OUT, "records")] for p in glob.glob(os.path.join(d, "s3b_*_dt0.25ms.npz"))}
    desc = {stem: regime_descriptors(p) for stem, p in sorted(recs.items())}
    # a setting is excluded from fit comparisons when any replicate window has a flagged (constant-output) BOLD node or an undefined FC
    excluded = {key: any(w["bold"].get("flagged_nodes", 0) > 0 or w["bold"].get("status") != "ok" for r in scores["native"].values() if fs.setting_key(r) == key for w in r["windows"].values())
                for key in scores["native_setting"]}
    with open(os.path.join(OUT, "regime_descriptors.json"), "w") as fh:
        json.dump(desc, fh, indent=1)
    plots = {}
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        os.makedirs(os.path.join(OUT, "plots"), exist_ok=True)
        # score vs G per family
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        cof = lambda k: (k + "_").split("_c")[-1].split("_")[0]
        auto = lambda k, b: k.startswith("autonomous") and "_T2100" in k and f"_b{b}_" in k and "_fresh" not in k and "_rownorm" not in k and "_mu" not in k and "_map" not in k and "_a0." not in k and "_delayv" not in k
        fam = {"short autonomous (300 s)": lambda k: k.startswith("autonomous") and "_T300" in k and "_b0.0_" in k,
               "long autonomous (2100 s)": lambda k: auto(k, "0.0"),
               "long autonomous, beta/beta_H=-0.5": lambda k: auto(k, "-0.5"), "long autonomous, beta/beta_H=+0.5": lambda k: auto(k, "0.5"),
               "long autonomous, beta/beta_H=-1": lambda k: auto(k, "-1.0"), "long autonomous, beta/beta_H=-1.5": lambda k: auto(k, "-1.5"), "long autonomous, beta/beta_H=-2": lambda k: auto(k, "-2.0"),
               "fresh ICs 1403/1404 (beta/beta_H as labeled in the tables)": lambda k: k.startswith("autonomous") and "_fresh" in k,
               "row-normalized Wbar, beta/beta_H=0": lambda k: k.startswith("autonomous") and "_rownorm" in k and "_b0.0_" in k,
               "row-normalized Wbar, beta/beta_H=-1.5": lambda k: k.startswith("autonomous") and "_rownorm" in k and "_b-1.5_" in k,
               "parent mu=+1, beta/beta_H=0": lambda k: k.startswith("autonomous") and k.endswith("_mu1") and "_b0.0_" in k,
               "parent mu=+1, beta/beta_H=-1.5": lambda k: k.startswith("autonomous") and k.endswith("_mu1") and "_b-1.5_" in k,
               "noisy subcritical c=1": lambda k: k.startswith("noisy") and cof(k) == "1" and "_mu" not in k, "noisy subcritical c=10": lambda k: k.startswith("noisy") and cof(k) == "10" and "_mu" not in k,
               "noisy subcritical c=100": lambda k: k.startswith("noisy") and cof(k) == "100" and "_mu" not in k and "_b0.0_" in k,
               "noisy subcritical c=100, beta/beta_H=+0.5": lambda k: k.startswith("noisy") and cof(k) == "100" and "_b0.5_" in k, "noisy mu=-1 c=100": lambda k: k.startswith("noisy") and "_mu-1" in k,
               "partial static compensation, beta/beta_H=0": lambda k: k.startswith("autonomous") and "_a0." in k and "_b0.0_" in k, "partial static compensation, beta/beta_H=-1.5": lambda k: k.startswith("autonomous") and "_a0." in k and "_b-1.5_" in k,
               "receptor map permutations, beta/beta_H=-1.5": lambda k: k.startswith("autonomous") and "_map9" in k, "receptor map mirror / in-strength z-map": lambda k: k.startswith("autonomous") and ("_mapmirror" in k or "_mapkz" in k),
               "noisy subcritical c=30": lambda k: k.startswith("noisy") and cof(k) == "30", "noisy variant with unstable reference, beta/beta_H=-1": lambda k: k.startswith("noisy") and "_b-1.0_" in k,
               "noisy subcritical c=300, beta/beta_H=0": lambda k: k.startswith("noisy") and cof(k) == "300" and "_b0.0_" in k, "noisy subcritical c=300, beta/beta_H=+0.5": lambda k: k.startswith("noisy") and cof(k) == "300" and "_b0.5_" in k,
               "local refinement, beta/beta_H=-1.25": lambda k: k.startswith("autonomous") and "_b-1.25_" in k, "local refinement, beta/beta_H=-1.75": lambda k: k.startswith("autonomous") and "_b-1.75_" in k,
               "local refinement alpha 0.95/1.05, beta/beta_H=-1.5": lambda k: k.startswith("autonomous") and ("_a0.95_" in k or "_a1.05_" in k) and "_b-1.5_" in k, "symmetrized receptor map": lambda k: k.startswith("autonomous") and "_mapsym" in k,
               "fiber-length delays (block 12 grid)": lambda k: k.startswith("autonomous") and "_delayv" in k}
        fam["partial static compensation, beta/beta_H=-1.5"] = lambda k: k.startswith("autonomous") and "_a0." in k and "_a0.95_" not in k and "_b-1.5_" in k and "_delayv" not in k   # alpha 0.95 belongs to the local refinement family
        fam["partial static compensation, beta/beta_H=0"] = lambda k: k.startswith("autonomous") and "_a0." in k and "_b0.0_" in k and "_delayv" not in k
        ex_pts = []
        for name, sel in fam.items():
            for a, mk in ((0, "o"), (1, "s"), (0.9, "^"), (0.8, "v"), (0.7, "<"), (1.1, ">"), (1.2, "d"), (0.95, "P"), (1.05, "X"), (0.1, "1"), (0.2, "2"), (0.3, "3"), (0.4, "4"), (0.5, "*"), (0.6, "p")):
                pts = []
                for key, e in scores["native_setting"].items():
                    if sel(key) and f"_a{a}_" in key and e["mean_z_pearson"] is not None:
                        r = next(v for v in scores["native"].values() if fs.setting_key(v) == key)
                        (ex_pts if excluded.get(key) else pts).append((r["G"], e["mean_z_pearson"], e["mean_z_rmse"]))
                if pts:
                    pts.sort(); ax[0].plot([p[0] for p in pts], [p[1] for p in pts], marker=mk, label=f"{name}, alpha={a}"); ax[1].plot([p[0] for p in pts], [p[2] for p in pts], marker=mk, label=f"{name}, alpha={a}")
        # settings with a constant-output BOLD node or an undefined FC (ex_pts) are unassessed and stay out of the fit displays (Kaiti, 19 Oct 01:47)
        lin = [(float(r["G"]) if r.get("G") else None, row["bold"].get("z_pearson"), row["bold"].get("z_rmse")) for key, row in scores["stationary_linear"].items() if key.startswith("s2_mu-4_a1_b0_ell") and not key.endswith("_ell0")
               for r in [next((x for x in json.load(open(os.path.join(rc.OUT, "stage2", "T03_regime_map.json")))["rows"] if x["id"] == key), {})]]
        lin = sorted(p for p in lin if p[0])
        if lin:
            ax[0].plot([p[0] for p in lin], [p[1] for p in lin], "k--", label="stationary linear, mu=-4 alpha=1"); ax[1].plot([p[0] for p in lin], [p[2] for p in lin], "k--", label="stationary linear, mu=-4 alpha=1")
        for k, (lab, ref) in enumerate((("Pearson of target-matched z", scores["baselines"]["sc_pearson"]), ("z-RMSE", scores["baselines"]["mean_only_rmse"]))):
            ax[k].axhline(ref, color="gray", lw=0.8, ls=":", label="SC Pearson" if k == 0 else "mean-only RMSE"); ax[k].set_xscale("log"); ax[k].set_xlabel("G"); ax[k].set_ylabel(lab); ax[k].grid(alpha=0.3)
        ax[0].legend(fontsize=6); fig.tight_layout(); fig.savefig(os.path.join(OUT, "plots", "scores_vs_G.png"), dpi=130); plt.close(fig); plots["scores_vs_G"] = "plots/scores_vs_G.png"
        # FC matrices on one scale: the target z and, per long setting, the mean over replicate windows of the target-matched z
        # (each replicate FC rectified, capped and Fisher-transformed before averaging; the scale of the scores)
        Z = np.zeros((82, 82)); Z[IU] = zt; Z = Z + Z.T
        keys = [k for k in scores["native_setting"] if "_T2100" in k and not excluded.get(k)]           # unassessed settings are not displayed as FC
        if keys:
            n = len(keys) + 1; cols = min(4, n); rows = int(np.ceil(n / cols)); fig, axs = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.0 * rows)); axs = np.atleast_1d(axs).ravel()
            vmax = 1.0; im = axs[0].imshow(Z, cmap="Reds", vmin=0, vmax=vmax); axs[0].set_title("target (Fisher z)", fontsize=8)
            for i, key in enumerate(keys, 1):
                F = np.zeros((82, 82)); nrep = 0
                for stem, r in scores["native"].items():
                    if fs.setting_key(r) != key:
                        continue
                    a = np.load(recs[stem] if stem in recs else os.path.join(rc.OUT, "stage3", "records", stem + ".npz"))
                    for w in range(a["coef"].shape[1]):
                        Fw = fs.fc_of(np.real(a["coef"][2, w, 0] @ a["coef"][2, w, 0].conj().T))
                        if Fw is not None:
                            zb, _ = cal.target_transform(Fw[IU]); Fz = np.zeros((82, 82)); Fz[IU] = zb; F += Fz + Fz.T; nrep += 1
                if nrep:
                    F /= nrep
                e = scores["native_setting"][key]; axs[i].imshow(F, cmap="Reds", vmin=0, vmax=vmax)
                axs[i].set_title(f"{key}\nz-r {e['mean_z_pearson'] if e['mean_z_pearson'] is None else round(e['mean_z_pearson'], 3)}, z-RMSE {round(e['mean_z_rmse'], 3) if e['mean_z_rmse'] else None}"
                                 + (" (excluded)" if excluded.get(key) else ""), fontsize=6)
            for ax_ in axs[n:]:
                ax_.axis("off")
            fig.colorbar(im, ax=axs.tolist(), label="target-matched z (rectified, capped, atanh), mean of replicate windows", shrink=0.6)
            fig.savefig(os.path.join(OUT, "plots", "fc_matrices_long.png"), dpi=130); plt.close(fig); plots["fc_matrices_long"] = "plots/fc_matrices_long.png"
    except Exception as e:
        plots["error"] = repr(e)
    report(scores, desc, plots, excluded)
    try:                                                           # run registry (K, 19 Oct 15:45): rebuild the derived index of every saved record after each scoring
        import r1_registry; r1_registry.main("build")
    except Exception as e:
        print("registry rebuild failed:", repr(e))
    if ledger is not None:
        ledger.add(kind="job_done", job="scoring_plots_report", charged_s=time.time() - t0, wall_s=time.time() - t0, output_bytes=0)
    return scores


def report(scores, desc, plots, excluded=None):
    f = lambda v, n=3: ("" if v is None else f"{v:.{n}f}"); excluded = excluded or {}
    led = json.load(open(os.path.join(OUT, "ledger.json")))["rows"] if os.path.exists(os.path.join(OUT, "ledger.json")) else []
    jobs = [r for r in led if r.get("kind") in ("job_done", "job_failed") and r.get("job", "").startswith("s3b_")]
    sel = json.load(open(os.path.join(OUT, "selection.json"))) if os.path.exists(os.path.join(OUT, "selection.json")) else {}
    chk = json.load(open(os.path.join(OUT, "checks.json"))) if os.path.exists(os.path.join(OUT, "checks.json")) else {}
    b = scores["baselines"]
    L = [f"# Fixed-step native FC calibration, {BLOCK.replace('block', 'block ')}: results", "",
         f"Generated {time.strftime('%Y-%m-%d %H:%M:%S %Z')} by `r1_stage3b.py score` (R1_FIT_BLOCK={BLOCK}). Queue per Kaiti's `{QUEUE_DOC}` ({RELEASE}) under K's 0.25-ms decision. "
         + ("Block-1 records are scored and plotted beside the new ones; the cost table covers this block only. " if EXTRA_RECORD_DIRS else "") +
         f"Target: ENIGMA HCP 82-region FC (Fisher z, 3,321 edges). References: SC Pearson {b['sc_pearson']:.6f}, mean-only z-RMSE {b['mean_only_rmse']:.6f}, zero z-RMSE {b['zero_rmse']:.6f}. "
         "Primary score: Pearson of the target-matched z (each replicate transformed, replicates averaged per window, the two window scores averaged); z-RMSE beside it; raw signed-edge Pearson separately. "
         "Undefined FC stays unassessed. Nothing here is a timestep-convergence claim; the records describe the 0.25-ms model.", "",
         "## Checks", "", f"pass_all = {chk.get('pass_all')}: " + ", ".join(f"{k} {v}" for k, v in chk.get("checks", {}).items()) + f"; linear-field relative error {chk.get('linear_field_relative_error')}; wall {chk.get('wall_s', 0):.1f} s.", "",
         "## Block cost", "", "| Record | status | wall s | integration s | analysis s | peak RSS GB | archive MB | scratch GB |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in jobs:
        L.append(f"| {r['job']} | {r['kind'][4:]} | {r.get('wall_s', 0):.0f} | {f(r.get('run_s'), 0)} | {f(r.get('analysis_s'), 0)} | {f((r.get('rss_bytes') or 0) / 1e9, 1)} | {f((r.get('output_bytes') or 0) / 1e6, 1)} | {f((r.get('scratch_bytes') or 0) / 1e9, 1)} |")
    tot = sum(r.get("wall_s", 0) for r in jobs); ph = [r for r in led if r.get("kind") == "phase_done"]
    L += ["", f"Processing (sum of record walls): {tot:.0f} s; phases: " + "; ".join(f"{r['phase']} {r['t1'] - r['t0']:.0f} s elapsed, {r['n_ok']} ok, {r['n_failed']} failed" for r in ph) + ".", ""]
    L += ["## Selection", ""]
    for fam, key in (("autonomous (from the 300-s records)", "autonomous"), ("subcritical (from the stationary linear atlas; promising G, not native fits)", "subcritical_from_stationary_atlas")):
        if key in sel:
            L.append(f"**{fam}.** " + "; ".join(f"alpha = {a}: " + ", ".join(f"ell {c['ell']:g} (G {c['G']:.2f}; z-r {f(c['pearson'])}, z-RMSE {f(c['rmse'])}; {c['reason']})" for c in v["chosen"]) for a, v in sel[key].items()))
            for a, v in sel[key].items():
                L.append(f"- alpha = {a} ranked by Pearson: " + ", ".join(f"ell {c['ell']:g} {f(c['pearson'])}/{f(c['rmse'])}" for c in v["ranked"]["by_pearson"]) + (" | excluded: " + ", ".join(f"ell {c['ell']:g} ({c.get('note')})" for c in v["ranked"]["excluded"]) if v["ranked"]["excluded"] else ""))
            L.append("")
    L += ["## Scores per setting (native records, 0.25 ms)", "", "| Setting | n windows | W1 n, z-r, z-RMSE | W2 n, z-r, z-RMSE | mean z-r | mean z-RMSE | beats SC r | beats mean-only RMSE |", "|---|---:|---|---|---:|---:|---|---|"]
    for key, e in sorted(scores["native_setting"].items()):
        if excluded.get(key):
            L.append(f"| {key} | {e['n_windows']} | unassessed: constant-output BOLD node or undefined FC in a replicate window; no fit value | | | | | |"); continue
        ws = [e["windows"].get(str(w), {}) for w in (0, 1)]
        L.append(f"| {key} | {e['n_windows']} | " + " | ".join(f"{w.get('n', '')}, {f(w.get('pearson'))}, {f(w.get('rmse'))}" for w in ws) + f" | {f(e['mean_z_pearson'])} | {f(e['mean_z_rmse'])} | "
                 f"{'yes' if (e['mean_z_pearson'] or -9) > b['sc_pearson'] else 'no'} | {'yes' if (e['mean_z_rmse'] or 9) < b['mean_only_rmse'] else 'no'} |")
    L += ["", "## Per record and window (BOLD)", "", "| Record | window | z-r | z-RMSE | r_raw | neg frac | flagged | BOLD unassessed | status |", "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for stem, row in sorted(scores["native"].items()):
        if not stem.startswith("s3b_"):
            continue
        for w, rw in row["windows"].items():
            bb = rw["bold"]
            if bb.get("flagged_nodes", 0) > 0 or bb.get("status") != "ok":
                L.append(f"| {stem} | {w} | | | | | {bb['flagged_nodes']} | {bb.get('bold_unassessed_nodes')} | unassessed ({'constant-output BOLD' if bb.get('flagged_nodes', 0) else bb.get('status')}) |"); continue
            L.append(f"| {stem} | {w} | {f(bb.get('z_pearson'))} | {f(bb.get('z_rmse'))} | {f(bb.get('raw_pearson'))} | {f(bb.get('neg_fraction'), 2)} | {bb['flagged_nodes']} | {bb.get('bold_unassessed_nodes')} | {bb.get('status')} |")
    L += ["", "## Regime descriptors (per record, window medians)", "", "| Record | window | carrier assessed | carrier median Hz | rate RMS median | BOLD power median | flagged | phase-valid | Kuramoto | locked pairs | incoming RMS median | mu_eff median | physical ok |", "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for stem, d in desc.items():
        for w in range(d["n_windows"]):
            x = d[str(w)]
            L.append(f"| {stem} | {w} | {x['carrier_assessed']} | {f(x['carrier_median_hz'])} | {f(x['rate_rms_median'], 4)} | {x['bold_power_median']:.3e} | {x['flagged_bold_nodes']} | {x['phase_valid_nodes']} | {f(x['kuramoto'])} | {x['locked_pairs']} | {f(x['incoming_rms_median'], 4)} | {f(x['mu_eff_median'])} | {d['physical_ok_nodes']} |")
    L += ["", "## Plots", ""] + [f"- {k}: `{v}`" for k, v in plots.items()]
    with open(os.path.join(OUT, "report.md"), "w") as fh:
        fh.write("\n".join(L) + "\n")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "check":
        checks_main()
    elif cmd == "run":
        run_main()
    elif cmd == "run2":
        run2_main()
    elif cmd == "run3":
        run3_main()
    elif cmd == "check3":
        checks_setup_block3(s3.setup())
    elif cmd == "run4":
        run4_main()
    elif cmd == "check4":
        checks_setup_block4(s3.setup())
    elif cmd == "run5":
        run5_main()
    elif cmd == "check5":
        checks_setup_block5(s3.setup())
    elif cmd == "run6":
        run6_main()
    elif cmd == "check6":
        checks_setup_block6(s3.setup())
    elif cmd == "run7":
        run7_main()
    elif cmd == "check7":
        checks_setup_block7(s3.setup())
    elif cmd == "run8":
        run8_main()
    elif cmd == "check8":
        checks_setup_block7(s3.setup(), Gs=BLOCK8_G, n_expected=4, ref_block="block7")
    elif cmd == "run9":
        run9_main()
    elif cmd == "check9":
        checks_setup_block9(s3.setup())
    elif cmd == "run10":
        run10_main()
    elif cmd == "check10":
        checks_setup_block10(s3.setup())
    elif cmd == "run11":
        run11_main()
    elif cmd == "check11":
        checks_setup_block11(s3.setup())
    elif cmd == "score":
        score_main()
    elif cmd == "record":
        record_main(sys.argv[2])
    else:
        raise SystemExit(__doc__)
