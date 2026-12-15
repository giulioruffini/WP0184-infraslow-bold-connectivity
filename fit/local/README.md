# S7. The local response to input and the stability of the reduced network

Both scripts use the model settings, connectome and initial conditions in [replay](../replay/README.md). Install SciPy and follow the instructions there to obtain the cortical receptor file. Run the following in this directory.

~~~sh
python3 audit.py
python3 check.py
~~~

The file `coefficients.npz` contains the linear and cubic coefficients of the local Stuart–Landau equations, the left and right eigenvectors, the equilibrium rate and the coefficient of the mean shift. The symbol p in this file denotes a left eigenvector. The regional tonic input comes from the independently supplied atlas.

The first script solves for the equilibrium of all five filters in each parcel. It checks the poles and residues against the saved coefficients, solves for the periodic orbit on two Fourier grids, and follows the leading eigenvalues as the remaining poles are restored. The second script varies the input, recomputes the pole frequency and growth rate, and compares changes in the cycle average with the equilibrium and amplitude terms. It tests the grid spacing and the size of the input step. The reported ranges use all 82 parcels in each regime. The scripts compare these quantities with verified.json and checks.json.
