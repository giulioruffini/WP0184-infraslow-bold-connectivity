# Infraslow activity in stable, driven Stuart–Landau oscillators

The archive contains the spectral data used to check the stable reduction of damped PING. Its 82 oscillators interact at half the fitted gain. The common thalamic input and the independent inputs have no Fourier components below 0.5 Hz. The transmitted firing rate is linear in the oscillator state. That same rate enters the hemodynamic calculation.

## Reproducing the numerical results

Extract the archive into an empty directory and run the following command there with Python 3 and NumPy.

```sh
python3 -I check_balance.py
```

The program verifies SHA-256 digests, solves the response equations, checks the recorded values in the three result files, and prints ranges over eight runs. As a timing control, it compares each reconstruction to the measurements in the other seven runs of the same model. It reads no simulation files outside the extracted directory. The optional command `python3 test_feedback.py` checks the complex derivative against centered differences and verifies that the left-out run cannot affect the two averaged coefficients. The supplied data suffice to repeat the response calculation. Repeating the integrations and the separation of fast factors requires the original simulation inputs and the code in the research repository.

## Quantities and array order

Each run contributes the two final 1,000 s intervals of a 4,100 s record. Each interval has 91 positive frequency bins from 0.010 to 0.100 Hz. The complex coefficients include the original spectral normalization. Indices start at zero. The first 68 rows are cortical parcels. Rows 74 and 81 are the thalami.

* `parameters.npz` contains the coupled equilibrium, the local coefficients, the scaled structural weights, the local input multiplier and the hemodynamic transfer relative to the recording filter.
* `forces.npz` contains the measured nonlinear terms with indices for run, component, window, parcel and frequency. The four components are the real and imaginary parts of the displacement term followed by those of the cubic term. The external inputs and reference levels are separate arrays.
* `observations.npz` contains the simulated transmitted rate, total BOLD drive and fractional BOLD change, in that order by name. These arrays have indices for run, window, parcel and frequency. The fourth array gives the fraction of negative samples in the linear rate for each run, window and parcel.
* `triple.npz` contains the product of three fast factors in the two thalami and the sum of products containing at least one slow factor. Both have indices for run, real or imaginary component, window, thalamus and frequency. The other arrays give the time averages of squared magnitude and complex square of the fast state.
* `projection.json` gives the response to each term across the network. `sites.json` separates the terms by their parcel of origin. `fast.json` gives the reconstruction from fast components, with and without the change in the slow response estimated from the other seven runs.

## The two calculations

In each parcel, subtract the coupled equilibrium $z_0$ from the complex state $z$ and write $w=z-z_0$. With cubic coefficient $c$, the nonlinear part left after linearization is exactly

$$c(2 z_0|w|^2+\bar z_0w^2)+c|w|^2w.$$

We measured these terms along the trajectories. The reference calculation solved all 164 real neural equations in the frequency domain for each forcing vector. The independent computation in this archive solves the two local equations for each complex state and its conjugate, then closes the network through the 82 transmitted rates. The methods give the same responses to numerical precision. [DESIGN.md](DESIGN.md) and [SITES.md](SITES.md) give the equations and error definitions.

The complete cubic term includes products with slow factors. To use only fast neural activity as input, decompose $w=F+L$ with $F$ containing the frequencies $|f|\geq 0.5$ Hz. First apply the equilibrium response to $c|F|^2F$ from the two thalami. Then include the change of the response caused by ongoing fast activity. For the latter calculation add the operator $L\mapsto c(2\langle|F|^2\rangle L+\langle F^2\rangle\bar L)$, with the time averages taken from the other seven runs. No measured slow firing rate or BOLD coefficient enters either reconstruction. [FAST.md](FAST.md) and [FEEDBACK.md](FEEDBACK.md) distinguish the original test from this follow-up.

For each run, the error is the sum of squared differences between complex coefficients divided by the summed energy of the measured signal, over the indicated parcels, both windows and all 91 frequencies. Multiply by 100 for percent. The signed projection instead uses the real inner product of reconstructed and measured coefficients in the numerator. The terms can correlate, so their individual powers need not add to the measured power.

These reconstructions condition on the simulated states. Their accuracy does not establish how the states would change if a term were removed from the oscillator equations.
