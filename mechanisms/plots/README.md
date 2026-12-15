# Changes in BOLD power and connectivity

Run **python3 compare.py** with NumPy to check the FC matrices in Figures 5 and 7, and all 3,321 changes in Figure 6. The angle between leading eigenvectors is the inverse cosine of the absolute value of their normalized inner product. The absolute value removes the arbitrary choice of sign. The Pearson correlation compares the distinct off-diagonal entries of the matrices.

To generate the panels in names.json, install Matplotlib and run **python3 panels.py output**. The output folder must contain no previous copies of the panels. The files cover gamma attenuation and thalamic input alone (Figure 4), the matrix comparisons (Figures 5 and 7), the beat (Figure 6), transmission of slow rates (Figure 10), target polarization (Figure 11) and the phase of the transmission filter (Figure S14). The filter acts on the transmitted firing rate. The phase control for the two-tone experiment varies the prescribed slow inputs separately.

The JSON files contain the plotted values. The matrices in maps.npz use the parcel order in its labels array. The archived PDFs retain the original fonts. Matplotlib selects an available sans serif font on other machines.
