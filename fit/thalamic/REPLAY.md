# Damped PING with stronger shared thalamic input

This comparison uses six matched double-precision CPU simulations at each of three amplitudes. We varied the strength of the shared high-pass filtered thalamic noise and held the tonic input, interparcel gain, heterogeneity coefficient and independent background noise fixed. Each simulation lasted 4,100 s. We used its last 2,000 s.

## Reproducing the paired scores

Run `python3 replay.py` in the extracted folder. The script uses the Python standard library. The [full table](scores.csv) gives Pearson correlation, mean squared error (MSE), Lin's concordance, its change from 99.149, and the paired jackknife standard error. Each score compares the simulated and empirical BOLD functional connectivity (FC) of the same 3,321 parcel pairs. We calculated FC with and without global signal regression (GSR) on both sides. The average of the two concordances is the score $J$. The average rows leave the columns for mean and standard deviation (SD) blank because each preprocessing choice gives its own FC distribution.

The first panel used the six noise realizations of the local GPU search and the empirical mean of 30 development participants. We would have reopened all five parameters if either amplitude had raised $J$ by more than one paired standard error. The second panel used the same participants and six different realizations on the CPU, matched to the original finalists. The last panel compares the same CPU simulations with the other 20 participants. These participants had appeared in previous analyses. They did not determine the ranking.

## Contents of the calculation

For each of the two preprocessing choices, [moments.json](moments.json) contains seven means and a seven-by-seven covariance matrix across parcel pairs. Row zero describes the empirical group mean and rows one through six describe simulated FC for each noise realization. Every row uses the same parcel order and the same mixture of scan lengths for that group. The population covariance uses the number of pairs as divisor.

For an average over $n$ simulations, the mean is the average of their $n$ means. The variance is the average of all $n^2$ entries in the simulation block of the covariance matrix, including off-diagonal entries. The covariance with the empirical target is the mean of the corresponding $n$ entries in row zero. These quantities suffice to recompute the three scores. Repeating the calculation with the same realization dropped at both amplitudes gives six paired changes. Their population SD multiplied by $\sqrt{5}$ is the jackknife standard error.

The script also checks how often each higher amplitude beats the reference across all 46,656 ordered samples of six inputs drawn with replacement from the six CPU inputs. Each sample uses the same inputs at all three amplitudes. We group identical samples by their counts and weight each by its number of orderings. These fractions describe sensitivity to the six available noise realizations at fixed empirical FC.

The export contains no individual scans. It reproduces scores and paired errors for the fixed empirical targets. Resampling participants or checking that trajectories return to equilibrium requires the study records. The additional script `brief.py` uses Matplotlib to render the PDF. In the released copy Helvetica Neue supplies the typeface.
