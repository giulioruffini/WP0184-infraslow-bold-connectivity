# A reader’s guide to the evidence in WP0184

[**Generation and transmission of infraslow fluctuations shape BOLD connectivity in whole-brain models**](https://doi.org/10.5281/zenodo.25297571) · Ruffini et al. · v0.5.2

Two brain regions can fluctuate together because one sends the other a slow signal. They can also generate similar slow fluctuations locally from a shared fast input. The paper tests how generation and transmission shape correlations between regions, both at rest and when one region is polarized.

The [v0.5.2 code and data](https://github.com/giulioruffini/WP0184-infraslow-bold-connectivity/tree/34e3cbf07c1ee797d84ad66e77e630bdcfdd20ee) are the reference for this guide, which was added after the release. Use the [citation metadata](CITATION.cff) and record the full commit from `git rev-parse HEAD` for the checkout you use. The example runs from the repository root in both the tagged release and the checkout containing this guide.

## Measurements and model

The [MICA-MICs analysis](fit/mics82/README.md) uses 50 participants and [82 parcels](fit/mics82/regions.csv). Mean tract weights from diffusion MRI define structural connectivity (SC). Functional connectivity (FC) is the correlation between each pair of blood-oxygen-level-dependent (BOLD) signals in the 0.01–0.10 Hz band. We call fluctuations in this band infraslow fluctuations (ISFs). Global signal regression (GSR) removes the component of each signal explained by the mean across parcels.

Each parcel in the [model](fit/replay/kernel.py) represents a pyramidal–interneuron gamma (PING) circuit. A sigmoid converts voltage into firing rate. The main experiments assume instantaneous transmission. Both fitted networks receive independent broadband noise in every parcel. The two thalami also receive the same fast waveform, which contains no frequencies below 0.5 Hz. With both noise sources off, self-sustaining PING (`cycle`) continues to generate gamma and ISFs. Damped PING (`damped`) returns to equilibrium and generates neither.

## Figure 6 measures rotation from linear FC

In the [two-tone experiment](figures/figure6a_6c.pdf), both thalami in damped PING receive two continuous tones at 40 and 40.05 Hz, each of peak amplitude 1 s⁻¹. These tones can mix to produce a 0.05 Hz fluctuation with a 20 s period. The linear network cannot generate that frequency from the tones alone. Without slow variance, its infraslow correlations would be undefined. The experiment therefore supplies 46 weak slow components to every parcel, each of peak amplitude 0.001 s⁻¹. These inputs and both tones replace the fitted noises and stay fixed as sigmoid curvature varies.

The neural Jacobian describes the linear response near equilibrium. It includes local gains, synaptic filters and coupling through SC. The [calculation in Section 2.3](mechanisms/beat/README.md) first solves for the two fast voltage responses. In the code, each positive-frequency coefficient is half the complex peak amplitude. At each site, multiply the higher-frequency coefficient by the complex conjugate of the lower one. Weight this product by the sigmoid curvature to obtain the firing-rate source at the difference frequency. The same linear system propagates this source. Adding the resulting BOLD signal to the linear signal **before** computing correlations preserves their relative phase.

### Calculation from archived coefficients

The check uses Python 3.10 or later and NumPy ([setup](README.md#reproducing-the-comparisons)). It takes seconds offline. The [solver](mechanisms/beat/predict_beat.py) makes the prediction from the inputs and model parameters. For the comparison, select the [archived firing-rate coefficients](mechanisms/beat/frequencies.npz) at full curvature and a 0.25 ms integration step. This is the 500 s reference run after 40 s of settling, with seed 486 and no GSR.

```sh
python3 -B - <<'PY'
import numpy as np
from mechanisms.beat.predict_beat import predict, connectivity, angle

with np.load("mechanisms/beat/frequencies.npz", allow_pickle=False) as data:
    base, beat, vascular, weights = predict(data)
    i = np.flatnonzero(data["step_ms"] == 0.25).item()
    j = np.flatnonzero(data["epsilon"] == 1).item()
    rates = data["integrated_rates"][i, j]
    signal = vascular * (data["slow_input"] + rates @ weights.T)

linear = connectivity(base)
predicted = connectivity(base + beat)
simulated = connectivity(signal)
change = simulated - linear
pairs = np.triu_indices(82, 1)
actual = change[pairs]
estimate = (predicted - linear)[pairs]
error = np.linalg.norm(estimate - actual) / np.linalg.norm(actual)
print(f"Rotation (deg): {angle(predicted, linear):.4f} predicted, "
      f"{angle(simulated, linear):.4f} simulated")
print(f"Same sign: {np.sum(estimate * actual > 0)}/{actual.size}, "
      f"relative error: {error:.3%}")

cross = change[:34, 34:68]
matched = np.eye(34, dtype=bool)
print(f"Matched increases: {np.sum(cross[matched] > 0)}/34")
print(f"Mean change in r: {cross[matched].mean():.4f} matched, "
      f"{cross[~matched].mean():.4f} other")
PY
```

```text
Rotation (deg): 12.3488 predicted, 12.3369 simulated
Same sign: 3320/3321, relative error: 0.122%
Matched increases: 30/34
Mean change in r: 0.0442 matched, 0.0388 other
```

Counts should match exactly and the remaining values should agree to the precision shown. The leading FC eigenvector gives the spatial pattern of greatest variance in the standardized BOLD signals. Both angles use the leading eigenvector of **linear FC** at the same inputs as their reference. The calculation takes the smaller angle after allowing either sign for an eigenvector. The relative error divides the root mean square prediction error by the root mean square simulated change across all 3,321 distinct pairs. These pairs share regions and are not independent replicates.

The [parcel order](fit/mics82/regions.csv) places 34 left cortical regions first and their right counterparts next. The diagonal of this left–right block gives the 34 homologues. The other 1,122 entries form the comparison group. A single beat raises correlations in most homologues, but the mean increase is nearly as large in other pairs. Figure 8 compares **correlation levels at rest** across input conditions.

A discrepancy here concerns the reconstruction from stored rates. Check the files with `python3 reproduce.py --hashes`, then compare with the [plotted changes](mechanisms/plots/two_tones.json) and the [curvature and time-step checks](mechanisms/beat/check.json). The [phase analysis](interventions/phases/verify_phases.py) separates 1,000 predictions from 12 additional nonlinear simulations. The [middle 95% of predictions](interventions/phases/results.json) span 9.9° to 17.1° as the slow-input phases vary.

## Evidence for the other experiments

Results for self-sustaining PING precede those for damped PING. Paired simulations use matched initial states and the same realization of any input they share. Uncertainty across simulations is assessed over runs.

| Paper | Comparison and result | Public evidence and scope |
| --- | --- | --- |
| §3.1, Figure 3 and Tables 2–3 | The [selection rule](fit/search/README.md) maximizes mean concordance in 30 participants using six fresh simulations per eligible finalist. For all 50 participants the scores are 0.37 and 0.34. Each score averages Lin’s concordance with and without GSR. | [Split](fit/search/fit_split.csv), [matrices](fit/search/connectivity.npz), [calculation](fit/article.py), [scores](fit/scores.json). Concordance measures agreement in mean, spread and pattern. The 20-person check is internal. All 50 contributed to SC, and the same 20 had helped evaluate earlier fits. |
| §§3.2–3.3, Figure 4 | Without noise in self-sustaining PING, attenuating gamma exchange leaves 130% of local gamma voltage power (25–60 Hz) but only 0.028% of BOLD ISF power. With shared fast input alone, BOLD ISF power reaches 93% and 74% of the respective fitted values. | [Noise off](mechanisms/plots/unforced_exchange.json), [shared input](mechanisms/plots/ratios.json), [panel calculations](mechanisms/plots/panels.py). Each comparison uses cortical medians and geometric means of six paired power ratios. Panel a uses ordinary transmission without noise as its reference. Panel b uses both fitted inputs. |
| §§3.2–3.4, Figure 5 | Without noise, a Stuart–Landau oscillator model that transmits a rate linear in its oscillatory state retains less than one millionth of the parent network’s BOLD ISF power (six paired runs). Linearized damped PING has zero stationary ISF power with purely fast input. | [Power ratios](mechanisms/plots/power.json), [oscillator check](mechanisms/state/check_state.py), [linear control](mechanisms/controls/check_controls.py). The oscillator reduction also changes the dynamics. Figure 6 isolates curvature at a fixed Jacobian. |
| §3.4, Figure 7d–g | Reconstruct FC from six fitted self-sustaining runs. The angle to simulated FC falls from 33° for the external contribution to 8° after adding the squares of structural modes and 2° after adding products between modes. | [FC matrices](mechanisms/plots/maps.npz), [angle calculation](mechanisms/plots/compare.py), [estimates](mechanisms/plots/contrasts.json). The reconstruction uses fast voltages recorded in the simulation. Figure 6 instead predicts them from the specified tones. |
| §3.5, Figure 8 and S10–S11 | Subtract mean FC of other left–right pairs from mean FC of homologues after GSR. Adding shared fast input to the background raises this difference from 0.04 to 0.52 and from 0.03 to 0.23. With shared fast input alone it is 0.63 and 0.84. Rearranging connections within the right hemisphere reduces it to 0.14 and 0.16. Removing interhemispheric tracts leaves it largely intact. | [Six paired runs](mechanisms/controls/bilateral.npz), [analysis](mechanisms/controls/check_controls.py), [means](mechanisms/controls/homotopy.json). [Holding fast activity fixed](mechanisms/generation/README.md) tests local generation separately. Cortical products recover the preference. Thalamic products alone give less than 0.01 in either regime with GSR within the ISF band. |
| §3.6, Figure 9 | Keep the background on. Switch the thalami from separate to shared fast waveforms at equal amplitude. Mean FC rises, yet Pearson’s correlation across pairs between FC and tract strength falls from 0.54 to 0.40 and from 0.48 to 0.34. | [Covariances](mechanisms/plots/pooled.npz) and [calculation](mechanisms/plots/input_effects.py). Pool two 1,000 s windows per run across six runs before normalization, without GSR. With background alone the values are 0.52 and 0.61, reversing the ordering. |
| §3.6, Figure 10 | Attenuating slow transmission lowers the correlation with tract strength from 0.39 to 0.25 and from 0.33 to 0.18. Restoring unfiltered input only in the BOLD calculation raises both to 0.49. | [Estimates for eight paired runs](mechanisms/plots/slow_transmission.json) and [plot](mechanisms/plots/panels.py). These are means of run estimates without GSR. Neural activity is held fixed during the last comparison. |
| §3.7, Figure 11 and S14 | The [simulation of direct current stimulation](mechanisms/polarization/README.md) compares +0.5 mV with zero polarization in the left rostral middle frontal parcel of self-sustaining PING. Mean firing rises at every tonic input. Firing-rate ISF power falls 32% at the fitted input and rises 30% at a +1 mV equivalent increment. | [Powers](mechanisms/polarization/target_powers.json), [paired calculation](mechanisms/polarization/target.py), [changes](mechanisms/polarization/target_changes.json). Power ratios are geometric means over eight matched runs. At +1 mV, incoming activity and its covariance with local firing offset the increase before hemodynamic filtering. BOLD power falls 0.14%. The [mean change in FC with the other 81 parcels](mechanisms/controls/polarization.npz) is −0.023 at +1 mV and +0.005 at +2 mV. |

For the noise-free reconstruction in [Figure 7a–c](figures/figure7a_7c.pdf), Section S8 averages correlations at two scan lengths. The angle to simulated FC falls from 34° to 2°. Section S11 pools covariances before normalization, giving 38° and 2° in `reconstruction.cycle_none` in the [estimates](mechanisms/plots/contrasts.json). Pooling gives more weight to high-variance signals.

## Archived analyses and new simulations

- `python3 reproduce.py` verifies the [manifest](MANIFEST.sha256) and recomputes comparisons from archived data offline. The public files include group matrices, spectra and summaries. They omit the full search trajectories and most intervention time series.
- [Replaying the fits](fit/replay/README.md) requires SciPy, Numba and the separately distributed receptor atlas under its [source terms](NOTICE.md). With these inputs, `python3 reproduce.py --smoke` checks the first second of each fit. The `--full` option integrates twelve 4,100 s trajectories on CPU, 16.4 million steps each. It does not rerun the parameter search or the two-tone simulations.
- [Rebuilding empirical FC](fit/mics82/README.md) and [repeating participant resampling](README.md#empirical-data-and-uncertainty) require 150 external MICA-MICs files. Neither these files nor the atlas is needed for the Figure 6 check.

## A proposed frequency control

The controlled beat shows that mixing can rotate the leading FC pattern. It does not measure how much resting FC comes from this mechanism. A further test could move the upper tone from 40.05 to 40.16 Hz while holding the lower tone, both amplitudes, the slow inputs and the network fixed. The predicted difference component would move outside the FC band. Comparing each run with a slow-input-only control would reveal how much in-band change persists when that component is excluded.
