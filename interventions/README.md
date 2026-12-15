# Intervention comparisons

Regional powers, functional connectivity matrices and code for testing the effects of inputs, frequency filters and the choice of neural model.

## Reading the comparisons

Extract this folder and run `python3 verify.py` with Python 3.10 or later and NumPy. The calculation uses the stored model outputs. It checks regional powers, signed functional connectivity (FC) and the comparisons in Supplement S17–S19. The results in `comparisons` include all 50 participants and the two subsets. `cohort` denotes all 50. The 30 participants used to choose parameters are `development`. The other 20 are `evaluation`.

The two fitted regimes are called `cycle` and `damped` in the files. Each intervention changes the specified signal at those parameters. The suffix `fitted` denotes both noise sources at their chosen amplitudes. The suffix `shared` keeps the fast input common to the thalami and removes independent broadband noise. The scalar J in the CSV headers denotes averaged concordance, ρ_c(θ) in the paper. Columns for each global signal regression condition precede their average.

The four tables can be recalculated from the arrays with `python3 comparisons/interventions.py`. The calculation begins with FC matrices and powers. It does not regenerate the intervention trajectories. The [calculation notes](comparisons/README.md) give the row definitions and units. For the two original fitted PING models the integration code and initial states are in the separate model fitting archive.

## Prescribed inputs

The [phase tests](phases/README.md) check the second-order two-tone prediction and its sensitivity to the phases of the distributed slow inputs (Section 2.3, Figure 6 and Supplement S8). The verifier includes the four comparisons with stored records. Run **python3 phases/check_expansion.py** separately to test the expansion by numerical integration.
