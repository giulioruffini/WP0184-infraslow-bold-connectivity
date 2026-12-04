"""Coupling variants on the saved 82-region network, kept apart from the default network (Kaiti's sixth_queue.md, d20fdd4).

rownorm  receiver row normalization: Wbar_ij = W_ij / d_i with d_i = sum_j W_ij the incoming strength of the spectral-radius
         normalized SC W. Every row of Wbar sums to one; Wbar is asymmetric (row i receives from sender j); it is not
         symmetrized or normalized again. The same Wbar enters the neural coupling (CSR) and the drive observation (dense),
         and the static compensation uses the new row sums (one), so under alpha = 1 the physical tonic input is
         I + beta eta_i - G m. The variant carries its own hash so that a worker can verify it reconstructed Wbar and not
         the default network.
"""
import numpy as np
import r1_core as rc, r1_stage3 as s3

VARIANTS = ("rownorm",)


def rownorm(net):
    W = np.asarray(net["W"], float); d = W.sum(1)
    if not np.all(d > 0):
        raise RuntimeError("a node has zero incoming strength; row normalization undefined")
    Wb = W / d[:, None]
    return dict(net, W=Wb, k=Wb.sum(1), csr=rc.csr(Wb), variant="rownorm", W_sha=s3.sha_arr(Wb), base_W_sha=s3.sha_arr(W), d_base=d,
                variant_desc="Wbar_ij = W_ij / d_i (receiver rows, asymmetric, no symmetrization); compensation on the new row sums")


def apply(S, variant):
    if variant is None:
        return S
    if variant == "rownorm":
        return dict(S, net=rownorm(S["net"]))
    raise RuntimeError(f"unknown coupling variant {variant!r}")


def parent(S, mu):
    """The Stage-3 setup with its positive parent replaced by the isolated parent at mu (Kaiti's seventh_queue.md, 8582acf):
    input from the accepted R0 ladder root, cycle mean from the accepted T05 complete-cycle table (its qualification flag
    carried, not gated), isolated DC rate sensitivity h0 and beta_H recomputed for that parent. The Hopf coefficients, the
    network, the chart recipe and the initial-state draws are unchanged; mu = +4 reproduces the default parent exactly."""
    import json, os
    t05 = json.load(open(os.path.join(rc.ROOT, s3.PRED["t05"]))); row = t05["decision"]["table"][str(float(mu))]
    lad = rc.ladder(); I = lad[float(mu)]; lp = rc.local_point(I, S["hc"]["x_H"])
    if row.get("compensation_mean") is None:
        raise RuntimeError(f"T05 has no cycle mean at mu = {mu}")
    P = dict(mu=float(mu), I=float(I), m=float(row["compensation_mean"]), h0=float(lp["h0"]), beta_H=float(rc.beta_H(I, S["net"]["rho"])),
             m_provenance=f"T05 complete-cycle mean at mu = {mu:+g} (native_qualified {row.get('native_qualified')})", t05_native_qualified=row.get("native_qualified"),
             t05_source=s3.PRED["t05"], ladder_source="R0 atlas roots (rc.ladder)", local_lambda=[float(lp["lam"].real), float(lp["lam"].imag)])
    return dict(S, parent=P, parent_mu=float(mu))


# ------------------------------------------------------------------ block 9 (Kaiti's ninth_queue.md, 48e4558) -----
def inputs_general(I, alpha, bov, G, m, net, rho=None):
    """r1_core.inputs with a real alpha and an optional receptor map: p_i = I + beta eta_i + (1 - alpha) G m k_i (the input
    parameter of the field; at the reference sender rate m it is the delivered input) and I_phys,i = I + beta eta_i - alpha G m k_i.
    alpha = 0 and 1 reproduce rc.inputs exactly; fractional alpha is used as given (no integer truncation). The frozen kernels
    receive p and the same W and m as before."""
    rho = net["rho"] if rho is None else np.asarray(rho, float); alpha = float(alpha)
    bet = bov * rc.beta_H(I, rho) if bov else 0.0
    return dict(beta=float(bet), alpha=alpha, p=I + bet * rho + (1 - alpha) * G * m * net["k"], I_phys=I + bet * rho - alpha * G * m * net["k"], I_init=I + bet * rho)


def cortical_permutation(rho, seed, n_cortical=68):
    """The receptor map with its 68 cortical values permuted by Generator(PCG64(seed)).permutation(68); the 14 subcortical
    zeros kept; no renormalization, rejection or selection. Returns the map with its identity."""
    rho = np.asarray(rho, float); perm = np.random.Generator(np.random.PCG64(int(seed))).permutation(n_cortical)
    new = rho.copy(); new[:n_cortical] = rho[:n_cortical][perm]
    if not np.all(rho[n_cortical:] == 0) or not np.array_equal(np.sort(new[:n_cortical]), np.sort(rho[:n_cortical])):
        raise RuntimeError("permuted map does not preserve the cortical values and subcortical zeros")
    return dict(kind="cortical_permutation", seed=int(seed), n_cortical=n_cortical, perm=perm, rho=new, sha=s3.sha_arr(new), perm_sha=s3.sha_arr(perm), original_sha=s3.sha_arr(rho),
                desc="eta_new[:68] = eta_original[:68][Generator(PCG64(seed)).permutation(68)]; subcortical zeros retained")


# ------------------------------------------------------------------ block 10 maps (Kaiti's release, K's "all" of 12:30) -----
def hemispheric_mirror(rho, labels):
    """The receptor map with the left and right homologous cortical values swapped by label (34 pairs); subcortical zeros kept;
    the value distribution, extrema and beta_H are unchanged."""
    rho = np.asarray(rho, float); pairs = {}
    for i, l in enumerate(labels):
        if "_" in l:
            pairs.setdefault(l[2:], {})[l[0]] = i
    new = rho.copy(); n = 0
    for d in pairs.values():
        if "L" in d and "R" in d:
            new[d["L"]], new[d["R"]] = rho[d["R"]], rho[d["L"]]; n += 1
    if n != 34 or not np.array_equal(np.sort(new[:68]), np.sort(rho[:68])):
        raise RuntimeError("mirror map does not preserve the cortical values over 34 pairs")
    return dict(kind="hemispheric_mirror", seed=None, n_pairs=n, rho=new, sha=s3.sha_arr(new), perm_sha=None, original_sha=s3.sha_arr(rho), desc="left/right homologous cortical values swapped by label (34 pairs); subcortical zeros kept")


def instrength_zmap(net, labels):
    """The cortical in-strength k_i standardized over the 68 cortical parcels (population SD), zero on the subcortex: a map
    with the SC's shape in the receptor channel; it changes the value distribution, the extrema and beta_H."""
    k = np.asarray(net["k"], float); ctx = np.array(["_" in l for l in labels]); new = np.zeros(k.size); new[ctx] = (k[ctx] - k[ctx].mean()) / k[ctx].std(ddof=0)
    return dict(kind="instrength_z", seed=None, rho=new, sha=s3.sha_arr(new), perm_sha=None, original_sha=s3.sha_arr(np.asarray(net["rho"], float)), desc="cortical in-strength standardized over cortex (population SD), zero subcortex")


def symmetrized_map(rho, labels):
    """Block 11 (Kaiti's local_refinement_proposal.md): the parcelwise mean of the receptor map and its hemispheric mirror,
    subcortical zeros kept, no recentering or variance rescaling. Its cortical SD is 0.989 of the original's and its
    extrema differ, so it has its own beta_H; the physical beta is held by the caller (map_beta_over_own_H)."""
    rho = np.asarray(rho, float); mir = hemispheric_mirror(rho, labels)["rho"]; new = 0.5 * (rho + mir)
    if not np.all(new[68:] == 0) or not np.allclose(new, 0.5 * (rho + mir)):
        raise RuntimeError("symmetrized map does not keep the subcortical zeros")
    return dict(kind="symmetrized", seed=None, rho=new, sha=s3.sha_arr(new), perm_sha=None, original_sha=s3.sha_arr(rho), sd_ratio=float(new[:68].std() / rho[:68].std()), corr_original=float(np.corrcoef(new[:68], rho[:68])[0, 1]),
                desc="eta_sym = (eta + hemispheric_mirror(eta)) / 2; subcortical zeros kept; no recentering or variance rescaling")


def make_map(net, labels, kind, seed=None):
    if kind == "cortical_permutation":
        return cortical_permutation(net["rho"], seed)
    if kind == "hemispheric_mirror":
        return hemispheric_mirror(net["rho"], labels)
    if kind == "instrength_z":
        return instrength_zmap(net, labels)
    if kind == "symmetrized":
        return symmetrized_map(net["rho"], labels)
    raise RuntimeError(f"unknown map kind {kind!r}")
