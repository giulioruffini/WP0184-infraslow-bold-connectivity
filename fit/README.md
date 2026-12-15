# Model fitting and simulation

Group connectomes, selection scores, initial conditions, random keys and code to reproduce the fitted models and comparisons with empirical functional connectivity.

## Reproducing the article

Extract this directory intact. To recheck the model choices and the main numerical comparisons, run `python3 verify.py` here with Python 3.10 or later and NumPy. This step works offline. It verifies all file digests, repeats the decisions from the stored search results and computes the comparisons for the groups of 30, 20 and 50 participants. It also checks the separate test at higher thalamic input. The program does not integrate a neural model during these checks.

- **Supplement S6 and Research supplement R13.** See `search/settings.json` and the search records in that folder. Each setting specifies tonic input I, interparcel gain G, receptor coefficient beta, shared thalamic noise amplitude sigma and independent noise amplitude background. The names cycle and damped denote the self-sustaining and damped PING regimes. In the archived files the variable J denotes the average of the two concordances, written ρ_c(θ) in the paper.
- **Table 1.** Run `python3 search/reproduce.py` to repeat the rankings and the final eligibility checks. Within each regime the fitted parameters came from direct simulation. The program reads the saved results of the search and the predicted scores. It does not retrain the Gaussian process or neural network.
- **Tables 2 and 3.** Run `python3 article.py`. The fitted trajectories are in `search/connectivity.npz`. The same trajectories with independent noise removed are in `paired.npz`. The score is computed after averaging FC, first matching the two scan durations and then averaging six simulated trajectories. Each empirical correlation is a mean over participants. Neither the absolute value nor the Fisher transformation is used. Numerical reference values are in `scores.json`.
- **The separate thalamic-input comparison.** See `thalamic/REPLAY.md`. This calculation keeps the other four parameters fixed.

## Rebuilding the empirical matrices and confidence intervals

The `mics82` folder contains the group estimates, labels in model order and publisher checksums for all 150 input files. Individual images, participant time series and individual FC matrices are excluded. The numerical procedures are in `mics82/build.py` and `article.py`.

To retrieve MICA-MICs files, run the following commands in this directory with internet access for the first command. The first command verifies the source checksums and writes group matrices to a separate folder. The second uses this cache to rerun preprocessing and repeat 20,000 paired resamples of participants and simulation starts at the fixed choices. This reproduces the intervals from the main comparison and Supplement S13. The full sample includes the development group.

    python3 mics82/build.py --cache mica-inputs --output rebuilt
    python3 article.py --cache mica-inputs

## Reintegrating the fitted models

The `replay` folder has instructions to regenerate the two sets of six 4,100 s simulations. This optional step needs NumPy, SciPy, Numba and a copy of the public atlas input. The verified initial states are included. Network weights, noise, integration and observation follow the article. The command `python3 replay/simulate.py both --smoke` checks the first second against recorded states and BOLD samples after the PET input is prepared. Hardware and library versions can influence agreement over long trajectories.

The published inputs are described in [Royer et al.](https://doi.org/10.1038/s41597-022-01682-y), [Beliveau et al.](https://doi.org/10.1523/JNEUROSCI.2830-16.2016) and [Hansen et al.](https://doi.org/10.1038/s41593-022-01186-3). See also [MICA-MICs](https://doi.org/10.17605/OSF.IO/J532R).

## Local dynamics

For Supplement S7, [local](local/README.md) checks the linear responses, stability of both networks, the periodic solutions and their dependence on tonic input. These additional calculations use SciPy and the cortical receptor file described in [replay](replay/README.md).
