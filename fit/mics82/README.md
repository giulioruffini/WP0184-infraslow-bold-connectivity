# MICA-MICs group connectomes for the 82-parcel model

The CSV matrices are ready to use. Each row and column follows the model order in `regions.csv`. The inputs come from the same 50 adults, HC001–HC050, in session 01 of the MICA-MICs study. Each participant contributes equally. [Royer et al., *Scientific Data*, 2022](https://doi.org/10.1038/s41597-022-01682-y) · [Canadian Open Neuroscience Platform data release, CC0](https://portal.conp.ca/dataset?id=projects%2Fmica-mics)

| File | Group estimate |
|---|---|
| `sc_mean.csv` | Arithmetic mean of individual SIFT2-weighted streamline sums. An absent edge contributes zero. The diagonal is zero. |
| `fc_mean_no_gsr.csv` | Arithmetic mean of individual signed Pearson correlations from the released BOLD time series. |
| `fc_mean_parcel_gsr.csv` | Same estimate after regressing the participant’s mean parcel time course from each parcel. |
| `fc_isf_no_gsr.csv` | Mean signed FC calculated within the model’s 0.01–0.10 Hz band. |
| `fc_isf_parcel_gsr.csv` | Same band and estimator after parcel-mean regression. |

The SC file preserves the release’s linear units. SIFT2 weights estimate the relative fiber cross-section carried by reconstructed streamlines. Interpreting that quantity as a relative interparcel coupling is a model assumption. All 3,321 off-diagonal pairs occur in at least one participant. The strongest 10% of pairs carry 79% of the total weight. [SIFT2 method](https://doi.org/10.1016/j.neuroimage.2015.06.092) · [Tractography code](https://github.com/MICA-MNI/micapipe/blob/v0.1.1/functions/03_SC.sh#L209-L212)

### Functional connectivity

The released series incorporate the study’s motion and ICA denoising. We use 695 or 795 retained frames per participant, sampled every 0.6 s. The no-GSR calculation uses these series directly. For parcel GSR, we average the 82 contemporaneous parcel signals in their released units and regress that time course, with an intercept, from each parcel within each participant. Each parcel receives equal weight when constructing the regressor. A whole-brain voxel mean uses a different spatial weighting. [Study preprocessing](https://pmc.ncbi.nlm.nih.gov/articles/PMC9477866/) · [Published use of the pre-GSR MICs signals](https://doi.org/10.1162/imag_a_00381)

For infraslow FC, we demean the series, apply a Hann taper across each participant’s record, and sum the real cross-spectrum between 0.01 and 0.10 Hz. We divide each covariance by the two regional standard deviations in that band before averaging the signed correlations across participants. The GSR calculation fits the regressor before the spectral estimate. The full-band Pearson calculation reproduces every released participant FC to within 0.000008 across the 82 parcels; both source files carry rounded values. The unthresholded group ISF matrices contain 0 negative pairs without GSR and 1,990 with parcel GSR. [Numerical checks](summary.json)

### Reproduction

Run the following command from this folder with Python 3 and NumPy installed.

```sh
python3 build.py --output rebuilt
```

The builder downloads the SC, reference FC, and regional BOLD series for each subject into `.cache/`. It verifies all 150 files against the publisher’s checksums in `subjects.csv`. Later runs use the verified local files. The 86 source positions include bilateral medial-wall and corpus-callosum entries. We retain the 68 cortical and 14 subcortical model parcels and use the same label mapping as the tract-length data. Both index columns in `regions.csv` start at zero. [Pinned release inventory](https://github.com/conpdatasets/mica-mics/tree/64158cf7e32318170c05b63fde74b1191302671e/MICs_release/derivatives/micapipe)
