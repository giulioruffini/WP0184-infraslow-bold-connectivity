# Paired delay comparisons at the four selected settings

After extraction, run `python3 check_fit.py` with NumPy installed and Python assertions enabled. The program checks the file digests, reproduces the point estimates and recomputes 20,000 paired bootstrap draws. The script runs without the network simulator.

## Observations

[The point estimates](comparison.json) concern signed BOLD correlations between 82 parcels. The matrices are means over simulated scans or participants. The 30 development participants supplied the target for choosing each setting. The 20 evaluation participants entered the comparison after the selection. The 50-person numbers include both groups.

In [the matrices](matrices.npz), the two rows of every array give the off-diagonal entries before and after global signal regression (GSR). Their order is `numpy.triu_indices(82, 1)`. The 34 left cortical regions are followed by the corresponding 34 right cortical regions and the 14 subcortical regions. The array names identify the group, the source and, for simulations, whether coupling is instantaneous or delayed. The model names in the files are `cycle` for self-sustaining PING and `damped` for damped PING.

For each GSR condition, the program computes the mean squared error over the 3,321 pairs. Dividing by the sum of the two variances across pairs and the squared difference of the means, then subtracting from one, gives Lin’s concordance. The score for a setting is the arithmetic mean of the two concordances.

## Sampling uncertainty

[The moments](moments.npz) preserve the mean and covariance across connections of the 98 FC vectors in each GSR condition. The first 50 vectors come from individual participants. Each of the four settings contributes 12 more, ordered first by scan length (695 or 795 frames) and then by simulation key (six per setting). The setting order is self-sustaining, then damped, with instantaneous before delayed in each regime. The covariance convention divides by 3,321. For any weights on these vectors the mean and variance of the weighted sum follow by matrix multiplication. This gives the full concordance without storing a separate matrix for each participant.

Each bootstrap draw resamples participants with replacement within the group under study and six simulation keys with replacement within each regime. The paired comparisons use the same draw of participants and of keys for the instantaneous and delayed settings. The weights on simulated scan lengths follow the fraction of resampled participants with each length. Standard deviations (SDs) of infraslow BOLD come from the simulated trajectories alone. Their uncertainty uses the six simulation keys. All intervals condition on the chosen settings.

The archive starts at the signed matrices, their moments and the SDs for each trajectory. It checks the comparison of the selected fits. Repeating the search, reconstructing correlations from time series and verifying the characteristic roots require the project files.

## Pairs of corresponding cortical parcels

Run `python3 subsets.py` from the extracted directory for the post hoc regional comparison. We kept both settings fixed and processed BOLD in the same 82 parcels, including the original projection for GSR. We then changed only which pairs entered the comparison. The four lists contain all 3,321 pairs, the 3,287 outside the 34 homologous cortical pairs, the 2,278 cortical pairs, and the 2,244 cortical pairs outside those 34. We computed the means, variances and covariance across the specified pairs anew for each list. The [regional moments](regional_moments.npz) let us repeat the same paired draws and compare them with [the reported results](subsets.json).

The change on removal is the delayed-minus-instantaneous difference calculated after omission minus that difference with the 34 pairs included. It measures the sensitivity of the score to the list of pairs. Neither the wiring nor the simulated activity changed. The option `--collect` rebuilds the regional moments from the private study records and is unnecessary for this check.
