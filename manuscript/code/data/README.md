# Third-party inputs

The code reads five files that are not redistributed in this repository. `fetch_inputs.py` at
the repository root downloads them from the URLs below, each pinned to a commit of its upstream
repository, and keeps a file only if its SHA-256 equals the hash of the copy used for the
paper. The downloaded files are listed in `.gitignore`.

| File | Destination | Source |
|---|---|---|
| `strucMatrix_with_sctx.csv`, `strucLabels_with_sctx.csv` | `manuscript/code/data/sc_enigma82/` | ENIGMA Toolbox, `enigmatoolbox/datasets/matrices/hcp_connectivity/`, [MICA-MNI/ENIGMA](https://github.com/MICA-MNI/ENIGMA) at commit `b08974b55243060cbc1fad12c87048037446e8f7` |
| `funcMatrix_with_sctx.csv`, `funcLabels_with_sctx.csv` | `manuscript/code/data/fc_enigma_hcp/` | the same folder and commit |
| `5HT2a_cimbi_hc29_beliveau.csv` | `references/receptor_maps_hansen2022/` | `data/PET_parcellated/scale033/`, [netneurolab/hansen_receptors](https://github.com/netneurolab/hansen_receptors) at commit `f8b41da92a733f99368c1f39d4959731aa1316c1` |

## Content

The two matrices are the group-average structural and resting-state functional connectomes of
the Human Connectome Project for 68 Desikan–Killiany cortical regions and 14 subcortical
regions, as distributed with the ENIGMA Toolbox (Larivière et al., 2021, *Nature Methods*
18:698–700; Van Essen et al., 2013, *NeuroImage* 80:62–79). The ENIGMA documentation states
that the structural connectome was distance-thresholded and log-transformed, and that negative
functional correlations were set to zero before the subject matrices were z-transformed and
averaged. The receptor file is the [¹¹C]Cimbi-36 5-HT2A map of 29 healthy participants
(Beliveau et al., 2017, *Journal of Neuroscience* 37:120–128) in the Lausanne scale033
parcellation of the atlas of Hansen et al. (2022, *Nature Neuroscience* 25:1569–1581).
`manuscript/code/ping/receptor_crosswalk_scale033.csv` maps that parcellation to the 82 region
labels; it holds labels and indices only.

## Licenses

- ENIGMA Toolbox: BSD 3-Clause License, as stated in the `LICENSE` file of its repository.
- The matrices derive from Human Connectome Project data, to which the HCP data-use terms apply.
- Hansen et al. receptor atlas: Creative Commons Attribution-NonCommercial-ShareAlike 4.0
  International, as stated in the `README.md` and `LICENSE.md` of its repository.

## Other inputs

The exploration of anatomical delays (Methods 2.2) used fiber lengths that
`manuscript/code/ping/r1_lengths_mics.py` builds from the MICA-MICs dataset. Those files are
not fetched by `fetch_inputs.py`, and the delay exploration is not rerun by `reproduce.py`.
