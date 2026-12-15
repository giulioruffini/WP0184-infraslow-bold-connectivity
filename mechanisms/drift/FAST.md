# Products of three fast components in the two thalami

In the first replay of the stable SL reduction the cubic term at the two thalami recovered cortical BOLD with a squared error near 0.05% of signal energy. The cubic term can also contain products involving a slow state. This check asks how much of the reconstructed signal remains when all three factors are fast. It uses the same eight saved experiments and changes neither the input nor the state update.

Record the four Runge–Kutta stage states $w=z-z_0$ in the two thalami and use the 4,100 s discrete Fourier transform of each complex series. For each stage write $w=F+L$ with $F$ containing only $|f|\geq 0.5$ Hz. Compute

$$D_{\mathrm{fast}}=c|F|^2 F,\qquad
D_{\mathrm{rest}}=c[(2|F|^2 L + F^2 \bar L)+(2|L|^2 F + L^2\bar F)+|L|^2 L].$$

Verify $D_{\mathrm{fast}}+D_{\mathrm{rest}}=D$ before frequency selection. Match the stored slow coefficients of the complete cubic term after averaging the stages, applying the recording filters and selecting 0.01–0.10 Hz. Verify the input and final state against the original records as before.

Propagate $D_{\mathrm{fast}}$ alone from the two thalami to all parcels. Compare its cortical rate and BOLD against the archived signals over both windows, with the same energy normalization as in [the drift calculation](DESIGN.md). Report the error and signed projection without fitting a scale. Also report the error in reconstructing the thalamic cubic forcing itself. Every component in this calculation comes from neural dynamics. The calculation changes neither the rate a parcel sends nor the BOLD observer. It identifies products present in the trajectory and cannot predict how the trajectory would change after an intervention.
