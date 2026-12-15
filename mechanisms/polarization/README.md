# Polarization of the left rostral middle frontal parcel

The model applies a voltage offset to pyramidal cells in the self-sustaining network. Four tonic inputs, three offsets and eight matched starts give 96 records. The eight starts are the units for the paired intervals. The programs use saved powers and spectra from Figure 11 and Supplement S14.

Run **python3 target.py** to compare infraslow power in the local firing rate, the filtered local signal, the total neural drive to the vascular model and the BOLD signal. The change in drive power contains the change in local power, the change in incoming power and twice the change in their covariance.

Run **python3 check_flow.py** to check mean flow at each operating point and recover infraslow flow power from the BOLD spectra. The mean is the steady response to the average drive. The power measures deviations about this level at 0.01–0.10 Hz. The two responses can have different signs.

The matrices used for individual target connections and the right homologue are in [controls](../controls/README.md). The [plotting program](../plots/README.md) recomputes the 20,000 paired bootstrap draws used for Figure 11.
