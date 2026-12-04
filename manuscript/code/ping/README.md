# Model, simulation and analysis code

The modules of this folder ran with Python 3.12.10 and the packages pinned in
`requirements-ping.txt` (NumPy, SciPy, Numba, llvmlite); the figure modules also need
Matplotlib. Modules import each other by name, so scripts are run from this folder or with it
on the module path. The docstring of each module states what it computes and which files it
reads and writes.

| Group | Modules | Content |
|---|---|---|
| Single PING node | `nodes.py`, `normal_form.py`, `sl_compare.py`, `linear_reference.py`, `sampler_nb.py`, `ou_pilot.py`, `ou_full.py`, `ou_refine.py`, `noise_*.py`, `synaptic_drive.py` | The NMM1 node (superficial pyramidal and parvalbumin loop of the laminar neural mass) and the NMM2 node (a quadratic integrate-and-fire mean-field PING pair), with analytic Jacobian and higher derivatives; equilibrium, Hopf point and normal-form coefficients; single-node comparisons with the derived Stuart–Landau model, with and without noise |
| Hemodynamics and observation | `hemodynamics.py`, `hemo_checkpoint.py`, `r1_observe.py` | Balloon–Windkessel model and its linearization; synaptic drive, linear BOLD and Hann band statistics of the network records |
| Small networks and first 82-region runs | `network_*.py`, `network82*.py`, `calib_*.py`, `q7_*.py` | Coupled PING fields with analytic Jacobian, comparisons with projected Stuart–Landau networks, and the first 82-region runs and coupling calibrations |
| Network core | `r1_core.py`, `r1_store.py`, `r1_queue.py`, `r1_registry.py`, `r1_variants.py` | Accelerated NMM1 network, inputs, native and linear fourth-order Runge–Kutta kernels, transfer functions, record archives and their checks |
| Operating points | `r0_audit.py`, `r1_preflight*.py`, `r1_stage1*.py`, `r1_stage2*.py`, `r1_stage3*.py`, `r1_grid.py`, `r1_gslice.py`, `r1_fc_*.py`, `r1_signal_*.py` | Isolated-node stage, coupled equilibria with their spectra and transfers, native network trajectories, the grids around the selected points, and scoring of saved FC against the empirical target |
| Anatomical delays | `r1_delay.py`, `r1_delay_checks.py`, `r1_explore.py`, `r1_lengths_mics.py` | Delayed interregional transmission and the exploration reported in Methods 2.2 |
| Generation and transmission | `r1_q2.py`, `r1_q2onset.py`, `r1_q2comp.py`, `r1_q2iso.py`, `r1_q2isominus.py`, `r1_q2force.py`, `r1_q2beat.py`, `r1_q2natc.py`, `r1_q2noisyf.py`, `r1_q2fast.py`, `r1_q2fast_prep.py`, `r1_q2box_prep.py`, `r1_chain_guard.py`, `r1_fcdecomp.py`, `r1_fcpreserve.py`, `r1_t14.py`, `r1_t15.py`, `r1_t15b.py` | Transmission filters, isolation, slow forcing of isolated parcels, carrier rejection and the low-pass residual, BOLD components, and the spectrum of the coupled equilibrium; each driver has a `_report.py` module that summarizes its records |
| Stuart–Landau comparators | `r1_slcal.py`, `r1_slcal_report.py`, `r1_slcal_fastval.py` | Calibration of the comparators at the two operating points, their records and reports |
| Noise | `r1_noise_ens.py`, `r1_noise_spectrum.py`, `r1_ping_ic.py` and their `_report.py` modules | Independent-noise ensembles, filtered external noise, and sensitivity to the initial state |
| Polarization | `r1_tdcs.py`, `r1_tdcsdose.py`, `r1_tdcsext.py`, `r1_tdcsbrk.py`, `r1_tdcsdeep.py`, `r1_tdcsup.py`, `r1_tdcssweep.py`, `r1_tdcslong.py`, `r1_tdcslow.py` with their `_run.py`, `_check.py` and `_report.py` modules | Pyramidal polarization of the left rostral middle frontal parcel: the exploratory runs, the tonic sweep, the long records at three tonic inputs and their extension to the lowered input |
| Figures | `paper_style.py`, `plot_paper_20261023.py`, `plot_paper_compact.py`, `plot_paper_generation.py`, `plot_calib_summary.py`, `r0_plots.py`, `r0_plots_v2.py` | Figure style and the generators named in `manuscript/figures/README.md` |
| Receptor map | `receptor_crosswalk.py`, `receptor_crosswalk_scale033.csv` | One-to-one map from the Lausanne scale033 order of the receptor atlas to the 82 region labels; labels and indices only |

## Tests

`tests/` holds 35 test files, each run as a script from this folder, for example
`python tests/test_normal_form.py`. Twelve of them need nothing outside this repository and are
run by `reproduce.py`: `test_linear_reference.py`, `test_network_compare.py`,
`test_network_fields.py`, `test_network_full.py`, `test_network_refine.py`,
`test_noise_bridge.py`, `test_noise_bridge_dt4.py`, `test_noise_bridge_dt8.py`,
`test_noise_compare.py`, `test_normal_form.py`, `test_sl_compare.py` and
`test_synaptic_drive.py`. The other 23 read reference files or run records that are not part of
this repository, or take the path of a record as an argument.

## Inputs

`network82.load_sc82` and `network82_overnight.receptor_map` read the third-party files that
`fetch_inputs.py` downloads; `manuscript/code/data/README.md` describes them.
