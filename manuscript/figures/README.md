# Figures

The paper (version 0.5.0) includes the 14 PDF files of this folder. The table gives, for each
figure, the scripts that drew or assembled it and the files that hold the plotted values.
Script paths without a folder are in `manuscript/code/ping/`; `notes/...` paths are relative to
the repository root. File stems keep the numbering of an earlier figure order, so the stem of
a file does not always match its number in the paper.

| Figure | File in this folder | Scripts | Recorded plot data |
|---|---|---|---|
| 1 | `20261203/regimes/fig1_model_and_contrast.pdf` | `plot_paper_compact.py` (`schematic`), `20261203/model_and_contrast.py`, `20261203/regimes/build_figures.py` | none: schematic and the filter responses of Eq. (8) |
| 2 | `20261202/isf/fig2_generation_and_beating.pdf` | `plot_paper_generation.py`, `20261202/isf/build.py`; table built by `notes/2026-10-23_klaus_paperfig/figure2.py` | `jne/generation_data.json`, `notes/2026-10-23_klaus_paperfig/figure2_sources.json` |
| 3 | `20261202/isf/fig3_sl_sigmoid_mixing_contrast.pdf` | `plot_paper_compact.py` (`sl_contrast`), `20261202/isf/build.py` | `jne/main_figure_data_without_sc.json` (`fig3_sl`), `notes/2026-10-22_klaus_slcal/report.json`, `notes/2026-10-23_kaiti_synthesis/sl_target_scores.json` |
| 4 | `20261203/regimes/fig4_ping_branch_comparison.pdf` | `notes/2026-10-23_klaus_branchfig/figure4_branches.py`, `20261203/regimes/build_figures.py` | `notes/2026-10-23_klaus_branchfig/figure4_branches_data.csv`, `figure4_branches_sources.json` |
| 5 | `20261203/regimes/fig4_transmission_power_and_fc.pdf` | `plot_paper_compact.py` (`transmission`), `20261203/regimes/build_figures.py` | `jne/main_figure_data_without_sc.json` (`fig4_transmission`), `notes/2026-10-23_kaiti_synthesis/empirical_filter_scores.json` |
| 6 | `20261203/regimes/fig5_bold_covariance_components.pdf` | `plot_paper_compact.py` (`components`), `20261203/regimes/build_figures.py` | `jne/main_figure_data_without_sc.json` (`fig5_components`) |
| 7 | `20261202/mean_input.pdf` | `20261202/build_mean_input.py`, which runs `review/2026-12-02_mean_input/figure7.py` | `notes/2026-12-02_klaus_low_tonic_results/state_cells.csv`, `notes/2026-12-02_klaus_paper_figures/paper_figures.json` |
| S1 | `20261203/regimes/fig6_shared_and_independent_noise.pdf` | `plot_paper_20261023.py` (`noise`), `20261203/regimes/build_figures.py` | `20261023/main_figure_data_without_sc.json` (`fig6_noise`), `notes/2026-10-23_kaiti_synthesis/noise_crosscheck.json`, `notes/2026-10-23_klaus_noiseens/ensemble_report.json` |
| S2 | `20261203/regimes/figS2_sampling_and_readout.pdf` | `notes/2026-10-23_kaiti_synthesis/plot_ping_sampling.py`, `20261203/regimes/build_figures.py` | `notes/2026-10-23_kaiti_synthesis/ping_sampling_readout.json`, `ping_linear_sampling.json` |
| S3 | `20261202/isf/figS3_frequency_conversion.pdf` | `20261024/linear_and_mixing.py`, `20261202/isf/build.py` | `20261024/checks.json` |
| S4 | `20261204/supp_components.pdf` | `20261204/polarization_figures.py`, `notes/2026-12-02_klaus_paper_figures/paper_figures.py`, `notes/2026-12-02_klaus_low_tonic_results/state_page.py` | `notes/2026-12-02_klaus_paper_figures/paper_figures.json`, `notes/2026-12-02_klaus_low_tonic_results/state_page.json` |
| S5 | `20261201/state_fc.pdf` | `notes/2026-11-30_klaus_confirmation_figures/figures.py` | `figB_table.csv`, `figB_duration.csv`, `figB_halves.csv` in `notes/2026-11-30_klaus_confirmation_figures/` |
| S6 | `20261204/supp_lower_fc.pdf` | as S4 | `notes/2026-12-02_klaus_low_tonic_results/state_page.json` |
| S7 | `20261204/supp_cycle.pdf` | as S4, with `notes/2026-12-01_klaus_gamma_cycle_map/cycle_map.py` | `notes/2026-12-02_klaus_paper_figures/paper_figures.json`, `notes/2026-12-01_klaus_gamma_cycle_map/cycle_map_isolated.csv`, `cycle_map_network.csv`, `notes/2026-12-01_klaus_gamma_sweep/production_pages/sweep_windows.csv` |

## What can be regenerated from this repository

`reproduce.py` regenerates Figures 7, S2 and S3. The script of Figure 7 reads the two recorded
files named in the table. The script of S3 is analytic. The script of S2
reads two recorded JSON files; its output carries the labels PING+ and PING−, which
`20261203/regimes/build_figures.py` replaced by the regime symbols of the paper.

The other figures cannot be regenerated here, for one or more of these reasons.

- Their scripts read the raw simulation archives (`.npz`) and check their SHA-256: Figures 2,
  4, 5, 6, S1, S4, S5, S6 and S7.
- `plot_paper_compact.py` and `plot_paper_20261023.py` build the network at import through
  `r1_stage3.setup()`, which needs equilibrium records that are not included: Figures 1, 3, 5,
  6 and S1.
- `20261202/isf/build.py`, `20261203/model_and_contrast.py` and
  `20261203/regimes/build_figures.py` start from earlier versions of the figure files, which
  are not included.

The figure scripts import a layout checker named `overlap`, which is a separate tool and is not
included. `reproduce.py` supplies a stand-in that reports no finding when the tool is absent, so
the checks for overlapping or clipped text are not repeated.

## Files derived for this repository

`jne/main_figure_data_without_sc.json` and `20261023/main_figure_data_without_sc.json` are the
recorded figure-data files without the field `provenance.sc_matrix`, which held the normalized
structural connectivity matrix. `strip_sc_matrix.py` wrote them and records the SHA-256 of each
source file. All other fields are unchanged.
