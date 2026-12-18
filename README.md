# Generation and transmission of infraslow fluctuations shape BOLD connectivity in whole-brain models

Giulio Ruffini, Francesca Castaldo, Francisco Páscoa dos Santos and Borja Mercadal

[A reader’s guide to the evidence](README_AI.md) links the main findings to the data and code. Its worked example reproduces the 12° rotation of the leading pattern of BOLD correlations in Figure 6.

This repository accompanies [WP0184 v0.5.2](https://doi.org/10.5281/zenodo.25297571). The [v0.5.2 release](https://github.com/giulioruffini/WP0184-infraslow-bold-connectivity/releases/tag/v0.5.2) includes the three archives described below. It retains the [v0.5.1](https://doi.org/10.5281/zenodo.25253498) model parameters, simulations and numerical results. The revised Figure 4 labels identify infraslow fluctuations. Figure 5 distinguishes filtering both inputs from switching off the independent background. The new [Figure 9 check](mechanisms/plots/README.md) relates changes in BOLD correlation to tract strength. The [earlier release](https://github.com/giulioruffini/WP0184-infraslow-bold-connectivity/tree/v0.5.0) accompanies the [ENIGMA preprint](https://doi.org/10.5281/zenodo.24835445).

## The comparison

The two fitted networks have identical local equations. In one, gamma oscillations persist after the external noise sources are switched off. In the other, the oscillations decay. In the code these regimes are called `cycle` and `damped`. Both receive a fast waveform common to the thalami and independent broadband noise in each parcel.

Functional connectivity (FC) describes the correlations between regional BOLD signals in the 0.01–0.10 Hz band. For each setting we averaged each simulated FC entry across six trajectories, then compared the result with mean empirical FC using Lin's concordance. We did this once without global signal regression (GSR) and once after GSR. The score is the mean of the two concordances. Several scripts denote it by `J`. The paper uses ρ_c(θ).

We selected the settings using 30 participants, checked the comparison in the other 20 and report the full group of 50. For that group, removing independent noise while keeping the common thalamic input changed the score from 0.37 to 0.38 in the self-sustaining model and from 0.34 to 0.20 in the damped model. The change in the self-sustaining model was less than 0.01 before rounding.

## Reproducing the comparisons

Use Python 3.10 or later. The checks below use the local files and NumPy alone. The manifest covers every distributed file except the manifest itself. The scripts use one numerical thread per process.

```sh
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install numpy
python3 reproduce.py
```

| Directory | Quantities checked | Starting point |
| --- | --- | --- |
| [fit](fit/README.md) | Parameters, selection scores, group comparisons and sensitivity to the upper bound on thalamic noise | Search records, signed correlations, archived moments and parameter files |
| [interventions](interventions/README.md) | Effects of external input and transmitted frequencies on simulated power and FC | Saved power and connectivity matrices at the fixed parameters |
| [mechanisms](mechanisms/README.md) | Two-tone response, the slow rate transmitted by Stuart–Landau oscillators, cortical mixing, the linear broadband control, polarization and the separate search with conduction delays | Linear responses, fast states, slow rate coefficients and paired moments |

The archive includes the code to re-integrate the two selected PING models. The other comparisons begin with the quantities named in the table. The Gaussian-process and neural-network searches need no retraining for these checks. This distribution omits the complete search trajectories and the full set of intervention time series.

### Common thalamic input and local polarization

The [input controls](mechanisms/controls/README.md) include the matched comparisons of corresponding cortical regions and the effects of both polarities at different tonic inputs. The main check tests the stationary calculation and the saved measurements. To recompute the finite-scan response to shared broadband noise over the whole range of input powers, install SciPy and run the following additional command.

```sh
python3 mechanisms/controls/finite_scans.py
```

## Figures and additional tests

The [56 print files](figures/README.md) correspond to the figures of the article and the two supplements. The [plotting scripts](mechanisms/plots/README.md) regenerate the panels for gamma attenuation, power ratios, FC patterns, the beat, shared inputs, slow transmission and target polarization. Install Matplotlib to run them.

~~~sh
python3 -m pip install matplotlib
python3 reproduce.py --plots rebuilt-plots
~~~

The [phase comparisons](interventions/phases/README.md) distinguish 1,000 perturbative predictions from 12 further tests using nonlinear simulations. The [local generation calculation](mechanisms/generation/README.md) compares homotopic correlations before and after slow transmission. The [polarization analysis](mechanisms/polarization/README.md) compares mean firing and infraslow power at the target, as well as mean flow and infraslow flow power.

## Empirical data and uncertainty

The [MICA-MICs instructions](fit/mics82/README.md) describe the source files and their checksums. The group matrices and split are included. To rebuild the matrices and repeat the paired resampling with the original participant files, run the following from the repository root with access to the data release. The cache is local to this checkout.

```sh
python3 fit/mics82/build.py --cache fit/mics82/.cache --output fit/mics82/rebuilt
python3 reproduce.py --cache fit/mics82/.cache
```

## Full simulations

For the twelve CPU integrations, consult the [atlas terms and replay instructions](fit/replay/README.md). The atlas is a separate input. After obtaining it, run the one-second test or the complete simulations from the root.

```sh
python3 -m pip install -r requirements.txt
python3 fit/replay/receptors.py --download
python3 reproduce.py --smoke
python3 reproduce.py --full
```

To combine all tests after supplying the atlas, participant cache and Matplotlib, run the following command. The additional calculations verify the local dynamical responses in S7, the order of the nonlinear corrections in Section 2.3 and finite scans of the linear system in S9.

~~~sh
python3 reproduce.py --full --extended --cache fit/mics82/.cache --plots full-panels
~~~

The 4,100 s simulations use a 0.25 ms integration step. The numerical checks were run on an arm64 Mac with Python 3.12.10, NumPy 2.5.3, SciPy 1.18.1 and Numba 0.68.0. Small differences in floating-point arithmetic can eventually separate the trajectories in the self-sustaining regime. Compare the short replay, the model regime and the statistics over repeated trajectories when changing platforms.

## Attribution and reuse

See [CITATION.cff](CITATION.cff) for the paper and authors. The original code uses [Apache 2.0](LICENSES/Apache-2.0.txt). Original data products, figures and text use [CC BY 4.0](LICENSES/CC-BY-4.0.txt). BCOM adopted this exception to its proprietary default for public paper companions on September 27, 2026. External data and their adaptations retain the terms described in [NOTICE.md](NOTICE.md).
