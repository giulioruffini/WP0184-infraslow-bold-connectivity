# The slow response about a fluctuating fast state

In the first stable, driven SL run, the thalamic cubic term reproduced cortical infraslow BOLD with a squared error of about 0.05% of signal energy. The product of three fast factors alone gave 62%. This difference motivates a further calculation. The comparisons in [FAST.md](FAST.md) stand unchanged. No further trajectory is required.

Write $w=F+L$ as in that calculation, with $|f|\geq 0.5$ Hz in $F$. Terms linear in the slow state $L$ in the cubic drift are $c(2|F|^2L+F^2\bar L)$. They act back on the slow response. Approximate their coefficients by their time averages. For thalamus $i$ let $P_i=\langle |F_i|^2\rangle$ and $B_i=\langle F_i^2\rangle$. Modify only the corresponding two real rows of the coupled tangent matrix by the real representation of
$$u_i\longmapsto 2c_iP_i u_i+c_i B_i\bar u_i.$$
Keep the full network coupling in this matrix. Report the largest real part of its eigenvalues. The calculation is a frequency response over the observed band. The matrix is a time average of a derivative and its eigenvalues do not establish trajectory stability.

Use only the two thalamic terms $c_i |F_i|^2 F_i$ from a given trajectory to drive this response. For the check across eight starts use the averages of $P_i,B_i$ from the other seven starts. The single-start code check uses its own averages. Fit no gains. Use neither the recorded low components nor the slow cortical outputs as predictors. Calculate the same signed projections and errors as for the unmodified response. Determine the size of the residual forcing after moving the mean linear term to the left of the equations.

This is a conditional calculation given the fast states. The average omits coefficient fluctuations, products with two or three slow factors, the small displacement terms and cubic forcing outside the thalami. In particular it need not improve agreement with the measured cortical signal.
