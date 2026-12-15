# Selection of the two PING models

Run `python3 -B reproduce.py` in this directory with Python 3.10 or later and NumPy. The calculation uses the saved matrices and moments. It takes seconds on one CPU and requires no network access. The source archive of the study retains the simulation and estimation code. This calculation starts after integration and preprocessing.

The file `fit_split.csv` gives the public MICA-MICs identifier, number of retained frames and role of each participant. Each participant contributes equally to the mean FC of their group. For the matching simulation, the weight of the shorter scans equals the fraction of that group's participants with 695 frames. The remaining scans have 795 frames. The program checks the group sizes and weights before comparing the models.

## The selection rule

For each regime, the development sample comprises the same 30 participants. A model setting specifies five parameters. In order, I is mean tonic input, G is the strength of coupling between parcels, beta multiplies the regional receptor map, sigma scales a shared fast input to the two thalami and background scales independent broadband input to every parcel. The sampling range for the last parameter includes a separate point at zero.

Each setting has six trajectories of 4,100 s, with 2,100 s discarded. A model FC is the arithmetic mean across trajectories after matching the two scan durations in the participant sample. The participant target is the mean of the corresponding individual FC matrices. The two preprocessing choices are no global signal regression and global signal regression. Within each choice, Lin’s concordance compares all 3,321 off-diagonal entries above the diagonal. Their order follows NumPy's upper triangle. J is the arithmetic mean of the two concordances.

For the initial 512 settings, the added survey and the two Gaussian process rounds, the calculation checks which admissible simulation had the highest J in each round. The Gaussian process proposed points by predicting FC in the enlarged range. The neural network supplied one of the initial candidate settings. Each predictor could nominate a setting without deciding the winner. The program regenerates the coordinates examined in the two local rounds and compares them with the stored coordinates. The second round used half the first step size, centered on the best admissible point from the first round. The score on the last line of the local search includes points from both rounds. Adjacent settings used the same six input realizations.

The program then checks the finalists on six fresh, paired CPU simulations each. It takes the highest admissible development J in each regime. Only after both decisions does it compare them with the mean FC in the second group of 20 participants. This group had also been used to evaluate earlier fits. Standard errors omit one whole simulation at a time. For differences, each omission removes the same input from both settings.

## Files and scope

- The two search files contain the five parameters, eligibility, run keys and the first moment, second moment and cross moment of each complete setting, on the development sample. For each preprocessing choice, these moments are the mean over edges of model FC, squared model FC and its product with participant FC. They suffice to reproduce J. Eligibility records include failed paths. The original state and withdrawal tests require the simulation records.
- The connectivity archive contains parcel labels, the linear structural weights, the two group means and each complete finalist's FC. Its four axes are trajectory, duration (695 and 795 samples), preprocessing and connection. The accompanying level arrays hold the mean no-GSR FC in the two halves of each of eight successive windows. The separate thresholds in the settings file determine whether a setting passes the state check.
- The settings file contains the CPU candidates, selected settings, simulation identifiers, expected values, input weights for the short scan and the digest of the original selection record. The test rejects a file with a different SHA-256 digest from the manifest.

The selected setting is the best among those directly compared on fresh CPU simulations. The search cannot establish a global maximum or unique parameters. The level screen, sampling range and finite number of input realizations all affect which settings can win. The package includes only group averages of the human data.

## Source

The structural and functional data come from [MICA-MICs](https://doi.org/10.1038/s41597-022-01682-y). The accompanying manuscript specifies the group split, regional order, spectral window and processing steps.
