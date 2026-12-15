# A beat at 0.05 Hz and the phases of the slow inputs

The weak slow inputs to all 82 regions establish a baseline BOLD covariance in the damped model. The two thalami also receive sustained tones of 40 and 40.05 Hz. Their difference lies in the band retained for FC. The two-tone condition and its baseline use identical slow inputs. The comparison isolates the change caused by adding the tones.

Run the following checks with NumPy. The first four also run under the main verifier.

| Program | Calculation |
| --- | --- |
| verify_fourier.py | Check the first and second orders, the frequency normalization and the BOLD covariance in Section 2.3 and Supplement S8. |
| verify_phases.py | Repeat the reference comparison and the 1,000 quadratic predictions with independent slow phases. Compare 12 additional full nonlinear integrations using their saved spectra. |
| tones_gsr.py | Recalculate all 34 homotopic changes before and after regressing the infraslow global signal. Check the precentral pair and all other left–right pairs separately. |
| specificity.py | Rank contralateral partners for the tone and resting conditions using the saved covariance matrices. |
| check_expansion.py | Integrate a 20 s beat period at 4 and 8 kHz to test convergence of the perturbation series. Run this longer test separately or with the extended checks. |

The spectra cover 500 s. The reference uses seed 486. Seeds 10000–10999 generate the 1,000 predicted rotations. Seeds 11000–11011 identify the 12 additional simulations. The 95% range describes sensitivity to the phases of the prescribed slow inputs. The full model comparisons use the archived rate spectra. The calculation of correlations also checks them in the time domain. Precentral was selected for the largest increase among the 34 corresponding pairs in the reference run.
