# WP0184 — infraslow BOLD connectivity

Code and recorded results for **Infraslow generation and transmission shape BOLD connectivity in
neural mass models**, by Giulio Ruffini, Francesca Castaldo, Francisco Páscoa dos Santos and
Borja Mercadal (working paper WP0184, preprint version 0.5.0 of 4 December 2026,
[doi:10.5281/zenodo.24835445](https://doi.org/10.5281/zenodo.24835445); all versions:
[doi:10.5281/zenodo.24141602](https://doi.org/10.5281/zenodo.24141602)).

The paper studies an 82-region network of pyramidal–interneuron gamma (PING) neural masses in
two regimes, a noise-free regime with self-sustained gamma oscillations and a locally damped
regime driven by independent noise. It asks where infraslow fluctuations (0.01–0.1 Hz) come
from in each regime, how their transmission between regions shapes BOLD functional
connectivity, and how a small polarization of one frontal parcel changes both. This repository
holds the model, simulation and analysis code as it ran, the figures the paper includes, and
the recorded results from which the printed numbers can be checked.

## Contents

| Path | Content |
|---|---|
| `manuscript/code/ping/` | 159 Python modules (model, integrators, hemodynamics, experiment drivers, reports, figure scripts) and 35 test files |
| `manuscript/figures/` | The 14 figure PDFs of the paper, the scripts that drew or assembled them, and their recorded plot data |
| `review/2026-12-02_mean_input/` | The plotting module of Figure 7 |
| `notes/` | 42 dated analysis folders with analysis scripts and recorded results (1,380 JSON and 12 CSV files) |
| `fetch_inputs.py` | Downloads the third-party connectivity matrices and the receptor map |
| `reproduce.py` | Verifies the files, runs tests, regenerates three figures and asserts printed numbers |
| `MANIFEST.sha256` | SHA-256 of every file |

Scripts keep the relative paths they had when they ran, so that a script under `notes/` or
`manuscript/figures/` still finds the modules in `manuscript/code/ping/` and the result files it
reads. Each folder under `notes/` is named by the date on which its analysis started.

The code was written and checked with two AI coding agents, Claude Code (Anthropic) and Codex
(OpenAI), working under the authors' direction. File headers and folder names call them Klaus
and Kaiti, and refer to internal review notes and to commits of the authors' working
repository, neither of which is part of this repository. The files are published as they ran.
Two exceptions: one script that only wrote a test file to a local path was left out, and in
`notes/2026-10-23_kaiti_synthesis/plot_ping_sampling.py` an absolute home path was replaced by
one relative to the home directory.

## Paper locations and their sources

Section, figure and table numbers are those of version 0.5.0. `manuscript/figures/README.md`
maps every figure to its script and data file, and `manuscript/code/ping/README.md` describes
the code by group.

| Paper | Scripts in `manuscript/code/ping/` | Recorded results |
|---|---|---|
| Methods 2.1–2.2, Table 1, Supplement S1: model and operating points | `nodes.py`, `normal_form.py`, `r1_core.py`, `r1_stage1.py`, `r1_stage2.py`, `r1_stage3.py`, `r1_stage3b.py`, `r1_fc_score_saved.py` | `notes/2026-10-17_klaus_R1/`; case files in `notes/2026-10-22_klaus_natc/cases/` and `notes/2026-10-22_klaus_noisyf/cases/` |
| Methods 2.2: exploration of anatomical delays | `r1_delay.py`, `r1_explore.py` | `notes/2026-10-18_klaus_fit/block14/`, `notes/2026-10-21_klaus_best_two/` |
| Methods 2.3, Section 3.4, Supplement S7: linear benchmark | `r1_stage2.py`; `ping_linear_reference.py`, `ping_linear_sampling.py` and `ping_linear_windowcheck.py` in `notes/2026-10-23_kaiti_synthesis/` | `notes/2026-10-17_klaus_R1/fc_saved/`, `notes/2026-10-23_kaiti_synthesis/ping_linear_*.json`, `notes/2026-12-02_klaus_mode_study/` |
| Methods 2.4, Section 3.2, Supplement S2, Fig. 3: Stuart–Landau comparators | `r1_slcal.py`, `r1_slcal_report.py` | `notes/2026-10-22_klaus_slcal/`, `notes/2026-10-23_kaiti_synthesis/sl_target_scores.json` |
| Methods 2.5, Section 3.1, Fig. 2: isolation, carrier rejection, beat prediction | `r1_q2iso.py`, `r1_q2natc.py`, `r1_q2beat.py`, `r1_q2force.py` and their `_report.py` modules; `r1_t15.py` | `notes/2026-10-22_klaus_iso/`, `_natc/`, `_beat/`, `_force/`, `_t15/`, `notes/2026-10-22_kaiti_beating/`, `notes/2026-10-23_klaus_paperfig/` |
| Section 3.1, Supplement S6: held-out waveform comparison | `multifreq.py` and `beat_test.py` in `notes/2026-12-02_klaus_beat_test/` | `notes/2026-12-02_klaus_beat_test/waveform_comparison.json` |
| Sections 3.3 and 3.5, Fig. 5: transmission filters | `r1_q2comp.py`, `r1_q2noisyf.py`, `r1_q2isominus.py` and their `_report.py` modules | `notes/2026-10-22_klaus_comp/`, `_noisyf/`, `_isominus/`, `notes/2026-10-23_kaiti_synthesis/empirical_filter_scores.json` |
| Section 3.3, Fig. S1: external-noise filters, shared and independent noise | `r1_noise_spectrum.py`, `r1_noise_ens.py` and their `_report.py` modules | `notes/2026-10-23_klaus_noisespectrum/`, `notes/2026-10-23_klaus_noiseens/`, `notes/2026-10-23_kaiti_synthesis/noise_crosscheck.json` |
| Section 3.4, Figs. 4 and S2: branch comparison, six seeds, initial states | `r1_ping_ic.py`, `r1_ping_ic_report.py`; `ping_branch_comparison.py` and `ping_sampling_readout.py` in `notes/2026-10-23_kaiti_synthesis/` | `notes/2026-10-23_kaiti_synthesis/`, `notes/2026-10-23_klaus_branchfig/`, `notes/2026-10-23_klaus_pingic/` |
| Section 3.5, Supplement S5, Fig. 6: BOLD covariance components | `r1_q2natc.py`, `plot_paper_compact.py` | `manuscript/figures/jne/main_figure_data_without_sc.json` |
| Methods 2.7, Section 3.6, Fig. 7, Supplement S9.1–S9.5, Table S2, Figs. S4–S6: polarization at four tonic inputs | `r1_tdcs.py`, `r1_tdcslong.py`, `r1_tdcslong_run.py`, `r1_tdcslong_report.py`, `r1_tdcslow.py`, `r1_tdcslow_run.py`, `r1_tdcslow_report.py` | `notes/2026-11-28_klaus_tdcslong/`, `notes/2026-12-01_klaus_low_tonic/`, `notes/2026-12-02_klaus_low_tonic_results/`, `notes/2026-11-30_klaus_confirmation_figures/`, `notes/2026-12-02_klaus_paper_figures/` |
| Supplement S9.6, Fig. S7: isolated cycle, exploratory controls, tonic sweep | `r1_tdcsdose.py`, `r1_tdcsext.py`, `r1_tdcsbrk.py`, `r1_tdcsdeep.py`, `r1_tdcsup.py`, `r1_tdcssweep.py` and their `_run.py` and `_report.py` modules | `notes/2026-11-28_klaus_tdcs_state/`, `_tdcs_closing/`, `_tdcsext_mechanism/`, the run folders `notes/2026-11-27_klaus_tdcsdose/` to `notes/2026-11-28_klaus_tdcsup/`, `notes/2026-12-01_klaus_gamma_sweep/`, `notes/2026-12-01_klaus_gamma_cycle_map/` |

## Setup

The results were produced with Python 3.12.10 and the package versions pinned in
`requirements.txt` (NumPy 2.5.3, SciPy 1.18.1, Numba 0.68.0, llvmlite 0.50.0, Matplotlib 3.11.2).

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python fetch_inputs.py
.venv/bin/python reproduce.py --smoke
```

`fetch_inputs.py` uses only the standard library. It downloads five files from URLs pinned to a
commit of their upstream repositories, and keeps each only if its SHA-256 equals the hash of
the copy used for the paper. The figure scripts also call `pdfinfo`, `pdffonts` and `pdftotext`
from Poppler.

## What `reproduce.py` checks

The command exits with an error if a check fails and never rewrites a file of the repository. A
step whose requirement is missing is reported as skipped; `--strict` turns a skipped step into
an error.

1. Every file is compared with its SHA-256 in `MANIFEST.sha256`.
2. Twelve test files that need nothing outside the repository run in a temporary copy. They
   cover the single-node model and its normal form, the single-node Stuart–Landau and noise
   comparisons, the synaptic-drive budget, and the small-network fields and comparisons.
3. Figure 7 and Supplementary Figures S2 and S3 are regenerated in the temporary copy. For S3
   the recomputed checks are compared with the recorded ones, and for all three figures the
   text of the new PDF is compared with the text of the figure in the paper.
4. Printed numbers of the paper are compared with the recorded results: 296 comparisons, each
   listed in the script with its place in the paper, the value as printed, the rounding rule,
   and the file and field it is read from. A printed range counts as two comparisons, and a
   number that summarizes several records is compared once per record. The comparisons cover
   two numbers of the Abstract; Table 1; one number each of Methods 2.1 and 2.2; Sections 3.1
   to 3.6; Supplement S1, S3, S6 and S7; Supplement S9.4 to S9.6; Table S2 in full; three
   entries of Table S3; and counts in the captions of Figs. S5 and S6. This step needs only
   the standard library.
5. Three paired bootstrap intervals of Supplement S9 are recomputed from the values recorded
   for each of the eight initial states, with the seed, the number of resamples and the index rule of the recorded
   configuration, after the resampling indices have been matched to the recorded index hash.
6. With `--smoke`, the noise-free 82-region network is integrated for five simulated seconds
   from the recorded case of initial condition 1401. The step checks that the heterogeneity
   scale computed from the fetched inputs equals the recorded one, that all rates stay finite,
   that the mean rate lies within 0.02 s⁻¹ of the reference rate of Table 1, and that every
   region has its spectral peak between 35 and 45 Hz.

Not every printed number is asserted. Numbers whose source is one of the files listed in the
next section, and statements for which no recorded field was identified, are left out. Nine
printed ranges are left out as well: the recorded fields identified for them give ranges that
differ from the printed ones in the last digit, and their sources are being checked.

## What is not rerun here

The simulations are not rerun by `reproduce.py`, and the figures other than 7, S2 and S3 are
not regenerated. Three kinds of files that the remaining scripts read are not in this repository.

- The raw simulation archives (NumPy `.npz` records, about 300 GB) are not included. Most figure
  and report scripts read them and check their SHA-256. The recorded results keep those hashes.
- Result files above 2 MB are not included. These are the two polarization study reports
  (`confirmation_report.json`, `extension_report.json`) and the analysis reports of the
  exploratory polarization runs and of the tonic sweep. Smaller files derived from them carry
  the reported values: `state_cells.csv`, `state_page.json`, `paper_figures.json`, the tables
  of `notes/2026-11-30_klaus_confirmation_figures/`, `confirmation_recompute.json` and
  `sweep_windows.csv`.
- Internal specification and planning notes are not included. Several drivers compute the
  SHA-256 of such files and fail when one is missing.

The polarization study alone comprises 96 trajectories of 11,000 simulated seconds each. A full
rerun starts from the operating-point search (`r1_stage1.py`, `r1_stage2.py`, `r1_stage3.py` and
their launchers), because the experiment drivers build the network from equilibrium records of
that search, and then proceeds block by block through the drivers named in the table above.
The parameters of every record are in the case files under `notes/<folder>/cases/`. This path
has not been exercised from this repository. The integrator itself can be called directly, as
the smoke run of `reproduce.py` shows.

Three files of this repository are derived from records that could not be published as they
are. `manuscript/figures/jne/main_figure_data_without_sc.json` and
`manuscript/figures/20261023/main_figure_data_without_sc.json` are the recorded figure data
without the embedded structural matrix, written by `manuscript/figures/strip_sc_matrix.py`.
`notes/2026-12-02_klaus_beat_test/waveform_comparison.json` holds the waveform-comparison fields
of the multifrequency analysis, written by `extract_waveform_comparison.py` in the same folder.
Absolute paths of the machine that ran the analyses were replaced by `.` in the recorded JSON
files; no other recorded value was changed.

## Third-party inputs

The simulations use the group-average HCP structural and functional connectivity matrices
distributed with the [ENIGMA Toolbox](https://github.com/MICA-MNI/ENIGMA) and the
[¹¹C]Cimbi-36 5-HT2A map of the [Hansen et al. receptor atlas](https://github.com/netneurolab/hansen_receptors).
Neither is redistributed here. `manuscript/code/data/README.md` gives the sources, the pinned
commits and the license of each. Some recorded result files hold per-region tables of effective
input (`mu_eff`) that follow the receptor map closely; these tables are derived from the atlas
and are shared under its license, CC BY-NC-SA 4.0.

## Licensing and citation

Code is licensed under **Apache-2.0**. Data, recorded results, figures and repository text are
licensed under **CC-BY-4.0**. This is the BCOM paper-companion exception to
proprietary-by-default, adopted on **September 27, 2026**. See [LICENSE](LICENSE) and the full
texts in `LICENSES/`.

Use [CITATION.cff](CITATION.cff) for the preferred citation: cite the paper for the scientific
work, and the tagged release of this repository when using the code.
