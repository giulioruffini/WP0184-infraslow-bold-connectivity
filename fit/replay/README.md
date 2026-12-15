# CPU simulation of the fitted PING models

These simulations use the six initial states and random keys in each regime. The original implementation ran with the versions of Python, NumPy, SciPy and Numba listed in cases.json. The file initial.npz stores initial conditions, empirical group matrices and short verification records. The simulation computes the tonic inputs from the published PET source when it starts.

## Regional tonic inputs

The input is the [¹¹C]Cimbi-36 5-HT₂A map in 29 controls, measured by [Beliveau et al.](https://doi.org/10.1523/JNEUROSCI.2830-16.2016), from [Hansen et al.](https://doi.org/10.1038/s41593-022-01186-3). Consult the [atlas](https://github.com/netneurolab/hansen_receptors) and its [CC BY-NC-SA 4.0 terms](https://creativecommons.org/licenses/by-nc-sa/4.0/) before use. The original map and regional tonic input vectors are not included. The code selects the 68 cortical entries, centers and divides by their population standard deviation and assigns zero to the 14 subcortical positions. It checks the source SHA-256 and the reconstructed 82 regional drives at both fitted settings.

From this directory, fetch the single input file from the pinned atlas revision.

    python3 receptors.py --download

Alternatively, point the script to a byte-identical copy of the public atlas file.

    python3 receptors.py --from-file /path/to/5HT2a_cimbi_hc29_beliveau.csv

## Simulation and comparison with empirical FC

    python3 simulate.py both --smoke
    python3 simulate.py cycle --path 0
    python3 simulate.py damped --path 0
    python3 simulate.py both

The first command integrates one second from each of the 12 initial states and compares the state variables and BOLD samples from all parcels with the reference. The next two commands each regenerate one full realization. The last runs all twelve 4,100 s trajectories. Each takes 16.4 million integration steps. Across all six trajectories per regime the program reports concordance with empirical FC in the development, evaluation and full groups.

Full simulations generate Gaussian inputs with PCG64, remove frequencies below 0.5 Hz from the shared waveform over the full record, integrate the coupled equations and compute the linearized BOLD response. Each of four retained intervals contributes both a 695-frame and a 795-frame FC matrix. Their weights equal the proportions of the two scan lengths in the participant group used for comparison.

The program prints the BOLD digest comparison and the root mean squared difference from archived FC. Use `--strict` to require numerical agreement in FC with the original platform. The ordered sum over senders and float64 operations are preserved. Other library versions or hardware can change the last bits of integration or the Fourier transform. In self-sustaining PING this can separate trajectories over long times. A discrepancy in that case requires a comparison across realizations.
