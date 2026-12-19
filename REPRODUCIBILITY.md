# Reproducibility check

All seven numerical/plotting scripts ran successfully in a clean copy of this
bundle using Python 3.12.16 and the versions in requirements.txt, with
OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1. Eight automated model tests
also passed. The example generated its CSV and four-panel figure.

Of the 26 regenerated benchmark tables, 22 matched byte for byte;
the remaining 4 matched numerically with absolute and relative
tolerances of 1e-7. Wall-clock timing columns were excluded from comparison.
The original reference parameter vector is an input, not a regenerated table.
The quick-start demonstration is newly generated and not a table from the
earlier benchmark. Plotting programs completed successfully (PDF bytes are
not compared since document metadata may differ).

| File | Check |
| --- | --- |
| `FIM_L_like.csv` | Byte-identical |
| `FIM_best_grid.csv` | Byte-identical |
| `FIM_joint_close.csv` | Byte-identical |
| `FIM_joint_perturbed.csv` | Byte-identical |
| `FIM_joint_reference.csv` | Byte-identical |
| `block_estimator_comparison.csv` | Byte-identical |
| `eiv_diagnostics.csv` | Numeric match |
| `fim_designs.csv` | Byte-identical |
| `fim_joint_exact.csv` | Byte-identical |
| `fim_plan_robustness.csv` | Byte-identical |
| `full_weak_diagnostic.csv` | Byte-identical |
| `grid_L_like.csv` | Byte-identical |
| `grid_best_grid.csv` | Byte-identical |
| `joint_analytic.csv` | Byte-identical |
| `joint_exact_grid.csv` | Byte-identical |
| `joint_holdout.csv` | Byte-identical |
| `multipoint_cap.csv` | Byte-identical |
| `nlls_paired.csv` | Byte-identical |
| `nlls_replicates.csv` | Numeric match; timing excluded |
| `nlls_summary.csv` | Numeric match; timing excluded |
| `robust_joint.csv` | Numeric match |
| `synthetic_cap.csv` | Byte-identical |
| `synthetic_sequential.csv` | Byte-identical |
| `synthetic_short.csv` | Byte-identical |
| `weak_full.csv` | Byte-identical |
| `weak_pulse.csv` | Byte-identical |
