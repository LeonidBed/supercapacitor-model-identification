# Synthetic numerical results

All CSV files in this folder are synthetic benchmark inputs or generated
numeric outputs, except the fixed nominal reference parameter vector which
serves as an input to the synthetic generator (not a recorded trace or an
independently determined physical parameter set). No primary experimental
records are distributed.

- `reference_parameters.csv`: fixed six-parameter benchmark, SI units.
- `model_demo.csv`: direct evaluations of model characteristics at positive times.
- `synthetic_short.csv`, `synthetic_cap.csv`, `synthetic_sequential.csv`:
  Monte Carlo results for short and long observations.
- `fim_designs.csv`, `fim_joint_exact.csv`, `fim_plan_robustness.csv`,
  `FIM_*.csv`, `grid_*.csv`, `joint_exact_grid.csv`:
  Fisher-information matrices, local relative standard-error lower bounds
  and idealized sampling designs. L-like is a synthetic uniform grid motivated
  by an acquisition duration, not measured data.
- `multipoint_cap.csv`, `block_estimator_comparison.csv`, `weak_full.csv`,
  `weak_pulse.csv`, `full_weak_diagnostic.csv`: numerical tests of the
  block and weak-form estimation methods.
- `joint_analytic.csv`, `joint_holdout.csv`, `robust_joint.csv`,
  `eiv_diagnostics.csv`: synthetic sequential estimation and robustness.
- `nlls_replicates.csv`, `nlls_summary.csv`, `nlls_paired.csv`: per-trial
  results, summaries, and paired comparisons for 900 common synthetic
  noise realizations (five methods, 4500 total entries).

Column suffixes identify units where applicable: `_s` seconds, `_A` ampere,
`_V` volt, `_mV` millivolt, and `_pct` percent. Parameter columns
R0/dR are in ohm, tauR/tauC in seconds, and C0/dC in farads unless a column
is explicitly an error or a relative Fisher bound. Noise values are standard
deviations of voltage noise. Blank entries are undefined (for example, a
failed estimate or statistic without admissible samples), not zero.
The replicate column is zero-based. `valid` flags an admissible estimate;
nfev counts solver residual evaluations and seconds measures runtime on the
original computation host (not total comparative wall time for all methods).
