# Infraslow modulation of the transmitted Stuart–Landau rate

Extract this directory and run `python3 check_state.py` with NumPy installed. The calculation uses six archived trajectories. It integrates no model and reads no participant scans.

Each oscillator sent its equilibrium rate plus twice the real part of its complex state multiplied by the local linear rate coefficient. A constant mismatch between that equilibrium rate and the reference rate in the coupling shifts the center of rotation. The cubic term then couples changes in squared radius to changes in the center. This produces a small, slow component of the rate that neighboring parcels actually receive.

The script solves the slow balance for all 82 complex centers. It differentiates the resulting 164 real equations with respect to the squared amplitudes. The first prediction includes the effects of slow rate fluctuations returning through the connections. The second keeps the same displaced centers and omits the return of the fluctuations. The script also checks that the leading response vanishes when each parcel uses its own equilibrium rate as the coupling reference.

## Files and units

- `oscillators.npz` contains the network and oscillator coefficients and the Fourier coefficients of the squared modulus of the complex state. The coupling matrix `U` includes the fitted interparcel gain and the SL calibration factor. The complex arrays `linear`, `cubic`, `input_gain` and `g1` are the linear growth and frequency coefficient, the cubic coefficient, the sensitivity to external input and the coefficient in the transmitted rate. The reference rate and equilibrium rates are in inverse seconds.
- `transmitted.npz` contains the Fourier coefficients of the actual rate used in neural coupling, in inverse seconds. The program opens this file only after it has computed the predictions.
- `check_state.py` reports the squared error divided by the simulated infraslow rate energy. It sums over the first 68 parcels, both windows and all retained frequencies before dividing. Each row represents one starting state.

The arrays of Fourier coefficients have shape (6, 2, 82, 91). The axes are simulation, 1,000-s window, parcel and frequency from 10 to 100 mHz inclusive. The two signals passed through identical sampling and filtering. The Fourier coefficients use a periodic Hann taper with a normalization such that their squared magnitudes sum to the in-band variance. Demeaning removes the constant part of the squared modulus. A sensitivity calculation includes changes in the squared displacement of the center.

The input contains the oscillator amplitudes along the simulated trajectory. Thus the calculation tests the conversion of amplitude fluctuations into a transmitted rate. It does not predict those amplitude fluctuations from the parameters alone. The recording uses neither external noise source.
