# Infraslow activity in the driven, stable SL reduction

We check the slow fluctuations already measured in the reduction of damped PING. Those eight simulations used the stable coupling multiplier 0.5. Both the common input to the thalami and the independent inputs to all parcels have zero power below 0.5 Hz. The transmitted firing rate is linear in the complex state of each oscillator.

## Terms in the equations of motion

Let $z_0$ denote the equilibrium of the coupled, unforced SL equations. Set $w=z-z_0$ and use the exact Jacobian $\mathcal J$ of all 164 real components at this equilibrium. Two terms remain in the local drift after subtracting the constant and linear terms from $c|z|^2z$. In each parcel these terms are

$$
Q(w)=c(2z_0|w|^2+\overline{z_0}w^2),\qquad D(w)=c|w|^2w.
$$

The first term needs a displacement and contains products between two components. The other survives when $z_0=0$ and contains products of three components. For a narrow analytic signal near 40 Hz, frequencies $f_1-f_2+f_3$ remain near 40 Hz. Under broadband excitation this restriction need not hold. Evaluating these terms along the simulated trajectory attributes the forcing in the equation. It cannot determine the spectrum that the network would produce if either term were deleted.

## Checks fixed before the recordings

Replay the eight trajectories without changing any parameter, initial condition, sample of the noise, neural dynamics or observation. Save the two terms in the drift, averaged over the four Runge–Kutta stages with the integration weights. Require the exact final states, input digests and transmitted infraslow rate coefficients of the archived trajectories. Test the recording code against the original stepper and a separate evaluation of the expansion. All files of the original study remain untouched.

At each positive frequency $f$ in the two 1,000 s analysis windows, apply $(2\pi\mathrm i f\,\mathrm{Id}-\mathcal J)^{-1}$ to the two terms separately and to the direct input. Work in real coordinates before transforming to complex Fourier coefficients. Compute the rate from the same linear expression as in the integrator. Propagate the intraparcel and interparcel inputs through the same linear hemodynamic response at the recorded reference level. Include the direct drive in the external contribution. Neither measured slow rate nor BOLD enters the neural inversion.

Compare the sum of all three terms with the original rate and BOLD in the band 0.01–0.10 Hz. The sum can differ because of tapering, integration steps, sampling and the observation filters. Report this discrepancy explicitly. If its squared norm exceeds 1% of the signal energy, resolve the numerical or analytic discrepancy before interpreting the split.

For each start and signal sum energy over the 68 cortical parcels, all frequencies and both windows. Report the squared error when omitting each source, and each signed projection on the measured signal divided by that signal's energy. Projections include cross terms and need not lie between zero and one. Give the range across starts. Keep the two thalami separate. The result concerns the stable, strongly driven reduction. The noise-free self-sustaining case and the weak-input calculation are different tests.
