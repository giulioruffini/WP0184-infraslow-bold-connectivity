# Fixed-parameter comparisons

Run `python3 -B interventions.py` in this directory with Python 3.10 or later and NumPy. The calculation reads the model outputs and both human group averages. It recomputes the numbers in the four fixed-parameter comparisons that accompany the Supplement.

Each comparison keeps the PING parameters selected on the development sample of 30 participants. The Stuart–Landau (SL) parameters were calibrated using fast activity. The column `participants` identifies the 30 used for selection (`development`), the other 20 (`evaluation`) and all 50 (`cohort`). For the cohort we give each participant equal weight by combining the two empirical FC matrices in the ratio 30 to 20. Simulated FC uses a weight of 46/50 for the shorter scans. We score the resulting matrices after averaging. The JSON file gives the original parameter and input identifiers. The selection archive contains the preceding search.

## Reproducing the main comparison

Read the `cohort` rows of `scores_sources.csv` with `arm` equal to `ping_fitted` or `ping_shared`. The latter removes the independent noise and leaves the shared fast thalamic input in place. The script prints the concordance for both preprocessing conditions and their average for these four rows, as in Table 2. Supplement S6 gives the corresponding rows for the two subsets, and S17 gives all four comparisons for the cohort.

## Contents

- The models table compares the fitted nonlinear PING model with the SL readouts. For damped PING it includes the full linearization about equilibrium.
- The sources table changes the input, the interhemispheric projections or the connections within the right hemisphere. It also includes isolated parcels with and without restoration of their original mean input.
- The filters table compares transmitted signals under frequency-selective attenuation and the corresponding phase controls.
- The spectra table tests how the spectral content of the external input affects damped models.

## Quantities and units

The arrays ending in fc contain signed functional connectivity (FC). The four axes index the simulation, the scan length (695 or 795 frames), the preprocessing choice (without or with global signal regression) and the upper triangle of the 82-by-82 matrix. The order follows the parcel labels in the reference archive. The arrays ending in rate and bold contain unnormalized infraslow power per simulation, 1,000-s window and parcel, in squared reciprocal seconds and squared fractions of the resting signal, respectively. All powers use the 0.01–0.10 Hz band. A negative fraction is the proportion of negative rate samples in the simulation. Signed rates are possible for the approximations.

The program averages FC over simulations after matching the two scan durations to the participant group. Pearson correlation measures pattern similarity across connections. Mean squared error includes any difference in mean FC. Lin’s concordance also depends on the standard deviations across connections. The arithmetic mean of the two concordances is the score labeled $\rho_c(\theta)$ in the paper. Field names containing `J` refer to this average. Changes use the fitted PING model as the reference. The standard error omits one paired simulation at a time. The program also compares FC with the linear tract weights and with FC in fitted PING. Matching and other denote the 34 pairs of cortical homologues and the remaining 1,122 pairs joining opposite hemispheres.

For each window we take the median power over the 68 cortical parcels. The mean of the two window medians gives one value per simulation. The table gives the geometric mean of paired power ratios and a 95% Student interval on their logarithms. For the BOLD standard deviation expressed as a percentage of the resting signal we take the square root before computing the median. Tiny residual power can support high FC if two small signals are correlated.

The structural and functional measurements come from [MICA-MICs](https://doi.org/10.1038/s41597-022-01682-y). The study code and simulation ledger document the individual runs. The portable calculation begins at the saved FC and band powers.
