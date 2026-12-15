# A prediction of the change in BOLD correlations from two gamma tones

With NumPy installed, run `python -B predict_beat.py` after extracting the archive. The script computes the leading spatial direction of the correlation matrix in Supplement S8, the rotation from the linear direction and the prediction error across 3,321 pairs. It also checks the results at half the integration step and after changing the phase of one tone. The calculation uses no participants' FC values.

## The prediction

The input contains two tones at 40 and 40.05 Hz in both thalami and 46 weak slow components in every parcel. The slow components provide a reference FC even when the network is linear. The parameters are those of the selected damped PING network, with the two fitted noise sources replaced by these prescribed signals.

For each frequency the code solves for the excitatory and inhibitory voltages in all 82 parcels. Let $v$ be the column of 164 complex voltage coefficients, $d$ the vector of local sigmoid slopes, $D=\operatorname{diag}(d)$ and $A$ the synaptic transfer matrix from rates to voltages. An external drive induces a voltage $u$ before recurrent input. An extra source $q$ in the firing rates gives the equations

$$ v=A(Dv+q)+u,\qquad v=(I-AD)^{-1}(u+Aq). $$

Here $I$ denotes the identity matrix. Initially $q=0$. Let $v_l$ and $v_h$ be the responses to the lower and upper gamma tones. For local sigmoid curvatures $c_i$, the quadratic product has coefficient $q_i=c_i v_{hi}\,\overline{v_{li}}$ at 0.05 Hz. Each positive-frequency Fourier coefficient represents half the complex peak amplitude of a real sinusoid. This convention accounts for the factor of two relative to the peak-amplitude equation in the article. Applying the same response at 0.05 Hz with $u=0$ gives the voltage change. The rate change includes both $q$ and its feedback through $D$.

The code adds the predicted beat to the linear BOLD signal before normalizing the covariance to correlations. Only this one frequency is changed. The error is the root mean square of the difference from the integrated FC, divided by the root mean square of the simulated change from linear FC.

## The comparison

The arrays in `frequencies.npz` contain the linear MICA-MICs structural weights divided by their spectral radius, local equilibrium fractions of the maximum firing rate, neuronal parameters and the mean BOLD input. The first 82 population entries are pyramidal and the remaining 82 are inhibitory. The five synaptic filters run from excitation to excitation, inhibition to excitation, external input to excitation, excitation to inhibition and inhibition to inhibition, in that order. The hemodynamic calculation uses $k_3=1-1.43$.

The archive also contains the measured pyramidal rate coefficients from the full network integrations at six curvature settings and two integration steps, together with the control signals. These arrays enter the comparison only after the prediction. Repeating the nonlinear integrations requires the full model code. The comparison uses a 500-s period after 40 s of settling. It concerns a controlled input and does not estimate the fraction of spontaneous activity due to beating.
