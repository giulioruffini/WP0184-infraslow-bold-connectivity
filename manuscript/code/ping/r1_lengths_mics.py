"""Fiber-length matrix on the ENIGMA 82 labels from the MICA-MICs micapipe aparc edge-length files (Royer et al. 2022, CC0;
CONP release, micapipe v0.1.1: tck2connectome -scale_length -stat_edge mean with SIFT2 weights, mm). Kaiti's lead of 19 Oct 17:53;
the aggregation rule across subjects is hers to declare (default here: mean over the subjects in which the edge has a positive
length, with the per-edge subject count kept). The output npz (lengths_mm, labels, provenance, n_subjects_per_edge, subject
ids and file hashes) is the tau_file consumed by r1_delay.delay_case.

    ../.venv/bin/python r1_lengths_mics.py fetch  [n]        # download the first n subjects' edgeLength files (default 50) into data/lengths_mics/raw
    ../.venv/bin/python r1_lengths_mics.py build [--rule mean_positive|median_positive] [--subjects HC001,HC002]
"""
import csv, hashlib, json, os, sys, time, urllib.request
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); DATA = os.path.join(HERE, "..", "data"); RAW = os.path.join(DATA, "lengths_mics", "raw"); OUTF = os.path.join(DATA, "lengths_mics", "lengths_mics_aparc82.npz")
BASE = "https://sftp.conp.ca/users/MICA/MICs_release/derivatives/micapipe/sub-{s}/ses-01/dwi/sub-{s}_ses-01_space-dwinative_atlas-aparc_desc-edgeLength.txt"
SUBJECTS = [f"HC{i:03d}" for i in range(1, 51)]
# micapipe v0.1.1 node order of the released aparc files (86 nodes): 14 subcortical by FreeSurfer index, then lh 1000..1035, then rh 2000..2035
SUBCORT = [(10, "Lthal"), (11, "Lcaud"), (12, "Lput"), (13, "Lpal"), (17, "Lhippo"), (18, "Lamyg"), (26, "Laccumb"), (49, "Rthal"), (50, "Rcaud"), (51, "Rput"), (52, "Rpal"), (53, "Rhippo"), (54, "Ramyg"), (58, "Raccumb")]
APARC = ["medial_wall", "bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "corpuscallosum", "cuneus", "entorhinal", "fusiform", "inferiorparietal", "inferiortemporal", "isthmuscingulate", "lateraloccipital",
         "lateralorbitofrontal", "lingual", "medialorbitofrontal", "middletemporal", "parahippocampal", "paracentral", "parsopercularis", "parsorbitalis", "parstriangularis", "pericalcarine", "postcentral",
         "posteriorcingulate", "precentral", "precuneus", "rostralanteriorcingulate", "rostralmiddlefrontal", "superiorfrontal", "superiorparietal", "superiortemporal", "supramarginal", "frontalpole", "temporalpole",
         "transversetemporal", "insula"]                     # FreeSurfer aparc 1000 + k, k = 0..35 (k = 0 medial wall, k = 4 corpus callosum)
NODES86 = [n for _, n in SUBCORT] + [f"L_{a}" for a in APARC] + [f"R_{a}" for a in APARC]


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def fetch(n=50):
    os.makedirs(RAW, exist_ok=True); got = []
    for s in SUBJECTS[:n]:
        p = os.path.join(RAW, f"sub-{s}_ses-01_space-dwinative_atlas-aparc_desc-edgeLength.txt")
        if not os.path.exists(p):
            urllib.request.urlretrieve(BASE.format(s=s), p); time.sleep(0.2)
        got.append(p)
    print(len(got), "files in", RAW); return got


def load86(path):
    M = np.loadtxt(path, delimiter=","); assert M.shape == (86, 86), M.shape
    return np.triu(M, 1) + np.triu(M, 1).T                     # symmetrize the upper triangle; the diagonal (within-node) is dropped


def build(rule="mean_positive", subjects=None):
    import network82 as n82
    _, labels, _ = n82.load_sc82(); labels = list(labels); keep = [NODES86.index(l) for l in labels]
    files = sorted(p for p in os.listdir(RAW) if p.endswith("edgeLength.txt")); subs = [f.split("_")[0][4:] for f in files]
    if subjects:
        files = [f for f, s in zip(files, subs) if s in subjects]; subs = [s for s in subs if s in subjects]
    stack = np.stack([load86(os.path.join(RAW, f))[np.ix_(keep, keep)] for f in files]); pos = stack > 0; n_pos = pos.sum(0)
    if rule == "mean_positive":
        L = np.where(n_pos > 0, stack.sum(0) / np.maximum(n_pos, 1), 0.0)
    elif rule == "median_positive":
        L = np.zeros((82, 82))
        for i in range(82):
            for j in range(82):
                v = stack[:, i, j][pos[:, i, j]]; L[i, j] = float(np.median(v)) if v.size else 0.0
    else:
        raise ValueError(rule)
    prov = dict(dataset="MICA-MICs (Royer et al. 2022, Sci Data), CONP release, CC0 1.0", pipeline="micapipe v0.1.1 03_SC.sh: tck2connectome -tck_weights_in (SIFT2) -scale_length -stat_edge mean; iFOD2, ACT, 40 M streamlines, maxlength 400 mm",
                units="mm (SIFT2-weighted mean streamline length per edge)", node_order="micapipe lut_subcortical-cerebellum_mics.csv (14 subcortical) then lut_aparc_mics.csv lh 1000-1035, rh 2000-2035; medial wall (1000/2000) and corpus callosum (1004/2004) dropped",
                aggregation=rule, subjects=subs, file_sha256={f: sha(os.path.join(RAW, f)) for f in files}, built=time.strftime("%Y-%m-%d %H:%M:%S %Z"), note="different cohort and pipeline from the ENIGMA HCP S1200 SC that is fitted; a declared provenance assumption")
    os.makedirs(os.path.dirname(OUTF), exist_ok=True); np.savez(OUTF, lengths_mm=L, labels=np.array(labels), n_subjects_per_edge=n_pos, provenance=json.dumps(prov))
    W = n82.load_sc82()[0]; act = W > 0
    print(json.dumps(dict(file=OUTF, subjects=len(files), rule=rule, active_edges=int(act.sum()), active_edges_with_length=int((act & (L > 0)).sum()), active_min_mm=float(L[act & (L > 0)].min()), active_median_mm=float(np.median(L[act & (L > 0)])), active_max_mm=float(L[act & (L > 0)].max()),
                          min_subject_count_on_active_edges=int(n_pos[act].min()), sha256=sha(OUTF)), indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "fetch":
        fetch(int(sys.argv[2]) if len(sys.argv) > 2 else 50)
    elif cmd == "build":
        rule = sys.argv[sys.argv.index("--rule") + 1] if "--rule" in sys.argv else "mean_positive"
        subs = sys.argv[sys.argv.index("--subjects") + 1].split(",") if "--subjects" in sys.argv else None
        build(rule, subs)
