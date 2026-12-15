# Locating the forcing in the equations of the damped SL network

This secondary check follows the first of the eight replays. In that run the cubic term alone recovered the slow transmitted rate in cortex, with squared error about $1.2\times10^{-6}$ of signal energy. The signal could have arisen elsewhere in the network and reached cortex through a linear response. To distinguish these possibilities, we can group the forcing terms by the parcel in which they occur.

At each positive frequency solve the local two-variable equations for $w_i$ and its complex conjugate. For input gain $p_i$ in the complex state equation and coefficient $g_i$ in the linear rate, the transfer from an incoming rate to the rate sent by parcel $i$ is

$$
h_i(f)=
\begin{pmatrix}g_i&\bar g_i\end{pmatrix}
\begin{pmatrix}
2\pi\mathrm i f-\alpha_i&-c_i z_{0i}^2\\
-\overline{c_i z_{0i}^2}&2\pi\mathrm i f-\bar\alpha_i
\end{pmatrix}^{-1}
\begin{pmatrix}p_i\\\bar p_i\end{pmatrix},
\qquad \alpha_i=\lambda_i+2c_i|z_{0i}|^2.
$$

For a nonlinear term, replace the last column by the positive-frequency coefficients of that term and its conjugate. Obtain both coefficients from the transforms of the real and imaginary parts. For each source, solve the remaining 82 equations with the same operator $\mathrm{Id}-\mathrm{diag}(h_i)\,\kappa G W$. Compare the sum to the original 164-variable calculation before examining the contributions.

Keep the terms arising at the two thalami, 68 cortical parcels and 12 other subcortical parcels separate. Measure their projections on the archived cortical rate and BOLD and the errors of keeping only one set. This calculation holds the actual states fixed. It cannot identify which external input initiated a nonlinear interaction.
