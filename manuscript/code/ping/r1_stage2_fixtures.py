"""TN0486 R1 Stage 0e: targeted fixtures for Kaiti's three final Stage-2 driver repairs (13:33 CEST), no trajectories.

(1) quadrature panels cover the union of coupled and local disconnected poles, and the archive expectation uses the same
    union; (2) verify_atlas compares saved panel endpoints and finest nodes by value, so a same-shape tamper with updated
    hashes is refused; (3) the cap hook fires once per panel inside band_integrals, including before the first panel.
Plus the normal atlas round trip and the altered-grid (panel count) refusal, on committed sources, with cost.
Run once from manuscript/code/ping after committing this file and r1_stage2.py:  ../.venv/bin/python r1_stage2_fixtures.py
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"
import json, shutil, subprocess, sys, tempfile, time
import numpy as np
import r1_core as rc, r1_queue as rq, r1_store as rs, r1_stage2 as s2

OUT = os.path.join(rc.OUT, "stage0e_run4")       # runs 1-3 preserved (stage0e/, stage0e_run2/, stage0e_run3/); run 4 adds the accuracy check U1c
LEDGER = []


def flag(cid, cond, formula, **extra):
    LEDGER.append(dict(id=cid, formula=formula, passed=bool(cond), **extra))
    return bool(cond)


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False


def main():
    t0 = time.time(); threads = rs.enforce_threads()
    os.makedirs(OUT, exist_ok=False)
    src = dict(driver=rc.sha(os.path.join(rc.HERE, "r1_stage2.py")), fixtures=rc.sha(__file__), preflight4=rc.sha(os.path.join(rc.HERE, "r1_preflight4.py")))
    S = s2.setup(); ells = [l for l in rq.ELL_S2 if l > 0]
    # the alpha = 0, ell = 0.01 equilibrium: heterogeneous local poles differ from the coupled poles
    res, _ = s2.continue_branch(S, -4.0, 0, 0.0, ells); c = [r for r in res if r["status"] == "ok" and r["ell"] == 0.01][0]
    cn, _ = s2.make_cnet(S, -4.0, 0, 0.0, c["G"]); spec = s2.spectrum(cn, c["x"]); lead = s2.leading_modes(spec["lam"]); pd = s2.port_data(cn, c["x"])
    # (1) union panels
    loc = s2.local_spectrum(pd)
    pan_c = s2.panels(spec["lam"], s2.GAMMA_BAND); pan_l = s2.panels(loc, s2.GAMMA_BAND); pan_u = s2.panels(s2.pole_union(pd, spec["lam"]), s2.GAMMA_BAND)
    edges = lambda pan: sorted({e for p in pan for e in p})
    def gamma_poles(lam):
        return [(abs(w.imag) / (2 * np.pi), abs(w.real) / (2 * np.pi)) for w in lam if w.imag > 0 and 30 <= abs(w.imag) / (2 * np.pi) <= 50]
    pol_loc, pol_c = gamma_poles(loc), gamma_poles(spec["lam"])
    # Synthetic distinct poles: a coupled pole at 35 Hz and a local pole at 45 Hz (half-widths 0.05 Hz). The union grid
    # must carry the local pole's edges, which the coupled-only grid lacks. (Runs 1 and 2 asserted properties of the
    # transitive merge that the declared rule does not guarantee; on the real test point all 164 gamma poles merge.)
    lam_c = np.array([-2 * np.pi * 0.05 + 2j * np.pi * 35, -2 * np.pi * 0.05 - 2j * np.pi * 35])
    lam_l = np.array([-2 * np.pi * 0.05 + 2j * np.pi * 45, -2 * np.pi * 0.05 - 2j * np.pi * 45])
    e_c, e_u = edges(s2.panels(lam_c, s2.GAMMA_BAND)), edges(s2.panels(np.concatenate([lam_c, lam_l]), s2.GAMMA_BAND))
    has = lambda es, f: any(abs(e - f) < 1e-9 for e in es)
    # Kaiti 13:39: the local-only resonance must also be integrated accurately on the union grid
    hw = 0.05; lor = lambda f: 1.0 / ((f - 35.0) ** 2 + hw ** 2) + 1.0 / ((f - 45.0) ** 2 + hw ** 2)
    exact = sum((np.arctan((50.0 - f0) / hw) - np.arctan((30.0 - f0) / hw)) / hw for f0 in (35.0, 45.0))
    fu, wu = s2.gl_nodes(s2.panels(np.concatenate([lam_c, lam_l]), s2.GAMMA_BAND), 64); fc_, wc_ = s2.gl_nodes(s2.panels(lam_c, s2.GAMMA_BAND), 64)
    err_u, err_c = abs(float(np.sum(wu * lor(fu))) - exact) / exact, abs(float(np.sum(wc_ * lor(fc_))) - exact) / exact
    flag("U1c_local_resonance_integrated_accurately", err_u <= 1e-9 and err_c > err_u,
         "the two-resonance Lorentzian integrates to the arctan value within 1e-9 on the union grid; the coupled-only grid is less accurate", rel_error=dict(union=err_u, coupled_only=err_c))
    flag("U1_union_panels_carry_local_poles", has(e_u, 45.0) and has(e_u, 44.85) and has(e_u, 45.15) and has(e_u, 35.0) and not has(e_c, 45.0) and len(pol_loc) == 82,
         "a local pole absent from the coupled spectrum receives its own edges (f and f +- 3 half-widths) only in the union grid; the real alpha = 0 test point has 82 local gamma poles",
         synthetic_edges=dict(coupled=e_c, union=e_u), real_case=dict(n_panels=dict(coupled=len(pan_c), local=len(pan_l), union=len(pan_u)), union_edges=edges(pan_u),
                                                                      local_gamma_freq_range=[min(f for f, _ in pol_loc), max(f for f, _ in pol_loc)],
                                                                      coupled_gamma_freq_range=[min(f for f, _ in pol_c), max(f for f, _ in pol_c)]))
    pan_iso, pan_gamma = s2.atlas_panels(pd, spec["lam"])
    flag("U1b_atlas_panels_are_union", edges(pan_gamma) == edges(pan_u) and edges(pan_iso) == edges(s2.panels(s2.pole_union(pd, spec["lam"]), s2.ISO_BAND)),
         "atlas_panels returns the union construction for both bands (shared by integration, expectation and verification)")
    # (3) tick per panel including before the first
    calls = []; saved = s2.TICK; s2.TICK = lambda where: calls.append(where)
    try:
        t1 = time.time(); q = s2.quadrature(pd, spec["lam"], s2.GAMMA_BAND, bold=False); t_quad = time.time() - t1
    finally:
        s2.TICK = saved
    expect = sum(len(pan_u) for _ in s2.QUAD_NODES)
    flag("T1_tick_once_per_panel", len(calls) == expect and calls[0].endswith("panel 1/%d" % len(pan_u)) and q["convergence"]["all_connected"] and q["convergence"]["all_disconnected"],
         "one cap-check call per panel per grid, the first before any integration; the gamma-band quadrature converges on the union grid",
         calls=len(calls), expected=expect, n_panels=len(pan_u), first=calls[0] if calls else None, convergence={k: v for k, v in q["convergence"].items() if isinstance(v, dict)}, quadrature_s=t_quad)
    # full atlas, round trip, (2) value-level grid verification and tampers
    tmp = tempfile.mkdtemp(prefix="r1_s2e_")
    try:
        row = dict(id="s2_mu-4_a0_b0_ell0.01", atlas_status="eligible", homogeneous=False)
        by_id = {row["id"]: dict(G=c["G"], ell=0.01, mu=-4.0, alpha=0, beta_over_H=0.0, id=row["id"], m_provenance="x")}
        out_dir = os.path.join(tmp, "atl"); st = {"alloc": 0, "atlases": 0}; atlas = {}
        t1 = time.time(); s2._atlas(S, -4.0, row, cn, c, spec, lead, atlas, out_dir, "synthetic", {"p": "1"}, by_id, st); t_atlas = time.time() - t1
        base = os.path.join(out_dir, "atlas", row["id"]); summ = atlas[row["id"]]
        clean = {k: v for k, v in summ.items() if k not in ("npz_sha256", "summary_sha256", "archive")}
        expected = s2.expected_schema_atlas(82, pan_iso, pan_gamma); ident = dict(case=row["id"] + "_atlas", release="37d2cc7", acceptance="synthetic", G=c["G"])
        emeta = dict(case=by_id[row["id"]], pins={"p": "1"}, n_panels=dict(iso=len(pan_iso), gamma=len(pan_gamma))); declared = s2.declared_grids(pan_iso, pan_gamma)
        ok = s2.verify_atlas(base, ident, expected, emeta, clean, declared) is not None
        flag("V1_round_trip_with_declared_grids", ok, "the real atlas archive verifies against the expectation, the summary hash and the declared panel endpoints and nodes by value",
             n_arrays=len(expected), bytes=os.path.getsize(base + ".npz"), atlas_s=t_atlas)
        # same-shape tamper of one finest node, archive re-saved and sidecar hash updated
        arr = dict(np.load(base + ".npz")); tam = os.path.join(tmp, "tamper")
        arr2 = dict(arr); nodes = arr2["gamma_nodes_64"].copy(); nodes[len(nodes) // 2] += 1e-6; arr2["gamma_nodes_64"] = nodes
        side = json.load(open(base + ".json")); np.savez(tam + ".npz", **arr2); side["npz_sha256"] = rc.sha(tam + ".npz"); side["npz_bytes"] = os.path.getsize(tam + ".npz")
        json.dump(side, open(tam + ".json", "w"), indent=1)
        node_refused = raises(lambda: s2.verify_atlas(tam, ident, expected, emeta, clean, declared), ValueError)
        arr3 = dict(arr); pe = arr3["gamma_panels"].copy(); pe[0, 1] += 1e-7; arr3["gamma_panels"] = pe; tam2 = os.path.join(tmp, "tamper2")
        side2 = json.load(open(base + ".json")); np.savez(tam2 + ".npz", **arr3); side2["npz_sha256"] = rc.sha(tam2 + ".npz"); side2["npz_bytes"] = os.path.getsize(tam2 + ".npz")
        json.dump(side2, open(tam2 + ".json", "w"), indent=1)
        edge_refused = raises(lambda: s2.verify_atlas(tam2, ident, expected, emeta, clean, declared), ValueError)
        rehash_ok = not raises(lambda: rs.load_archive(tam, ident, expected, emeta), ValueError)
        flag("V2_same_shape_grid_tamper_refused", node_refused and edge_refused and rehash_ok,
             "a 1e-6 Hz shift of one finest node and a 1e-7 Hz shift of one panel endpoint, each re-hashed so the plain archive reload passes, are refused by the value comparison")
        grid_refused = raises(lambda: rs.save_archive(os.path.join(tmp, "w3"), ident, arr, s2.expected_schema_atlas(82, pan_iso + [(0.05, 0.06)], pan_gamma), emeta, emeta), ValueError)
        flag("V3_changed_panel_count_refused", grid_refused, "an expectation with one more ISO panel refuses the real arrays (shape-level refusal retained)")
        wrong_union = s2.panels(spec["lam"], s2.GAMMA_BAND)
        union_refused = raises(lambda: s2.verify_atlas(base, ident, s2.expected_schema_atlas(82, pan_iso, wrong_union), emeta, clean, s2.declared_grids(pan_iso, wrong_union)), ValueError) \
            if len(wrong_union) != len(pan_gamma) else raises(lambda: s2.verify_atlas(base, ident, expected, emeta, clean, s2.declared_grids(pan_iso, wrong_union)), ValueError)
        flag("V4_coupled_only_panels_refused", union_refused, "an expectation built from the coupled poles alone (not the union) does not verify the union-grid archive")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    wall = time.time() - t0
    rec = dict(release="37d2cc7", code_commit=subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, cwd=rc.ROOT).stdout.strip(),
               code_dirty=bool(subprocess.run(["git", "status", "--porcelain", "manuscript/code/ping"], capture_output=True, text=True, cwd=rc.ROOT).stdout.strip()),
               source_sha256=src, threads=threads, simulated=dict(native_82=0.0, linear_82=0.0, isolated=0.0), checks=LEDGER, n_checks=len(LEDGER),
               n_failed=sum(not x["passed"] for x in LEDGER), pass_all=all(x["passed"] for x in LEDGER), environment=dict(python=sys.version, numpy=np.__version__),
               cost=dict(wall_s=wall, rss_bytes=rs.rss_bytes()))
    with open(os.path.join(OUT, "stage0e_fixtures.json"), "x") as fh:
        json.dump(rec, fh, indent=1, allow_nan=False, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
    print(json.dumps(dict(n_checks=rec["n_checks"], n_failed=rec["n_failed"], pass_all=rec["pass_all"], wall_s=wall, driver_sha256=src["driver"]), indent=1))
    for x in LEDGER:
        if not x["passed"]:
            print("FAILED", x["id"], x["formula"])
    return 0 if rec["pass_all"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
