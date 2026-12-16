# Mixing and conduction delays

Calculations of beat responses, slow rates in the reduced models, spectral changes under delayed transmission and agreement with empirical connectivity.

## Numerical checks

With the folder intact, run `python3 verify.py` using Python 3.10 or later and NumPy. The calculations work offline. The file digests are checked before the equations are evaluated. The following directories contain independent calculations from archived quantities.

- **beat** reconstructs the FC change caused by the two prescribed gamma tones in the selected damped model. The program solves for the fast voltage responses, forms products at the difference frequency and propagates the resulting slow sources. See [the prediction](beat/README.md) and Supplement S8.
- **state** checks what the unforced self-sustaining Stuart–Landau model actually transmits, using six trajectories. See [the state calculation](state/README.md) and Supplement S7.
- **drift** tests the origin of the slow component transmitted by the stable damped Stuart–Landau comparison under fast input. The eight trials contain no imposed input power below 0.5 Hz. [The analysis](drift/DRIFT.md) and the code distinguish terms in the oscillator dynamics from terms added to the observation.
- **delays** compares the separately fitted instantaneous and delayed settings in Research supplement R16. The code checks the full-group scores, the split by participant group and the change when homologous connections are omitted from scoring. The precomputed moments support paired bootstrap calculations without participant time series. [The delay notes](delays/REPLAY.md) describe these calculations. The spectrum folder includes numerical values for the resonance analysis and plots.

The programs start from the frequency-domain quantities, model states or aggregate moments listed in each directory. They do not repeat the search or all time-domain simulations. Where a score variable is called J, it denotes ρ_c(θ), averaged concordance before and after global signal regression.

- **controls** checks the common broadband calculation, bilateral correlations, voltage reconstructions and responses to polarization (Supplement S9, S11 and S14). [The control methods](controls/README.md) include the additional SciPy command for the finite scans.
- **generation** compares [local and propagated slow activity](generation/README.md) under shared fast drive at fixed voltage products (Supplement S11).
- **polarization** checks [changes at the frontal target](polarization/README.md), including the contributions of incoming activity and vascular filtering (Figure 11 and Supplement S14).
- **plots** checks [leading eigenvectors and correlations across parcel pairs](plots/README.md). Optional Matplotlib scripts generate nine sets of panels, including the power comparisons in Figure 5 and the input comparisons in Figure 9.
