# Supercapacitor model identification

Research software and synthetic numerical benchmarks for a six-parameter linear
supercapacitor model with fractional resistive relaxation and an exponential
capacitive relaxation. The primary identification procedure uses block averages
and integrated moments; nonlinear least squares (NLLS) is included as an
independent numerical comparator, not as the definition of the model or as a
fit to laboratory data.

**Scope.** This repository contains synthetic numerical experiments and model
calculations only. No measured voltage/current traces, calibration files,
laboratory photographs, unpublished manuscript, or reviews are included. The
fixed reference vector is used to generate synthetic signals; it is not
claimed to be an independently identified or physically validated parameter
set. The synthetic results demonstrate mathematical and numerical properties
under stated assumptions, not experimental proof of the model.

## Model

For positive parameters (with R0 allowed to be zero), the impedance in the
open right half-plane is

$$
Z(s) = R_0 + \frac{\Delta R}{1+\sqrt{\tau_R s}}
       + \frac{1}{s(C_0+\Delta C/(1+\tau_C s))}.
$$

Parameter order in the code: R0, delta_R, tau_R, C0, delta_C, tau_C (SI units).
The regular impulse kernel excludes the instantaneous distribution
$R_0\delta(t)$. The functions R(t) and C(t) are step-response characteristics
of the resistive and capacitive branches, respectively; they are not
time-varying circuit elements to be substituted into arbitrary-input Ohm's
law. All demonstration pulses start with zero internal relaxation memory.

## Quick start

Python 3.12 was used for the benchmark. Install the dependencies in a virtual
environment from the repository root:

```sh
python -m venv .venv
# Linux/macOS: source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m examples.model_demo
```

For reproducible single-threaded BLAS runs on Linux/macOS:

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

On Windows PowerShell use
`$env:OPENBLAS_NUM_THREADS="1"; $env:OMP_NUM_THREADS="1"`.

The example writes `data/model_demo.csv` and `figures/model_demo.png`.
A minimal Python usage example:

```python
from src.supercapacitor import REFERENCE, resistance, capacitance, regular_kernel, pulse
import numpy as np

t = np.geomspace(0.001, 1000, 200)
R = resistance(t, REFERENCE)          # ohm
C = capacitance(t, REFERENCE)         # farad
z = regular_kernel(t, REFERENCE)     # ohm/s; excludes the Dirac term
u = pulse(t, 0.05, 60, REFERENCE)     # voltage increment in volts
```

![Synthetic model demonstration](figures/model_demo.png)

## Reproduce numerical studies

The code is primarily a research reproduction package rather than a
general-purpose system identification library. The numerical scripts retain
their full nominal trial counts and fixed seeds.

Run these commands from the repository root. They overwrite the corresponding
generated CSV/PDF outputs, so keep a clean copy of the supplied archive if
a byte-for-byte comparison is needed. Some studies take substantial time.

```sh
python code/synthetic_short_audit.py
python code/practical_identification.py
python code/joint_identification.py
python code/robust_identification.py
python code/nlls_benchmark.py
python code/plot_synthetic_results.py
python code/build_final_figures.py
```

| Script | Purpose |
| --- | --- |
| `synthetic_short_audit.py` | Short-time coefficient recovery and four-point capacitance estimates; 3000 trials per condition. |
| `practical_identification.py` | Analytic sensitivities, Fisher information, acquisition designs, weak-form and block estimators. |
| `joint_identification.py` | Two-record sequential estimation and independent synthetic holdout prediction. |
| `robust_identification.py` | Errors-in-variables correction, robustness, multi-cycle estimation, and acquisition design. |
| `nlls_benchmark.py` | Paired synthetic comparison: two vectors, three noise levels, 150 realizations per combination, five methods (4500 rows). |
| `plot_synthetic_results.py` | Regenerate synthetic comparison figures from CSV tables. |
| `build_final_figures.py` | Cumulative absolute relative error distributions, with all trials in the denominator. |

For the original study, NumPy 2.3.5, SciPy 1.17.0, pandas 2.2.3 and Matplotlib
3.10.8 were used. See `requirements.txt`. The archived plots retain their
original Ukrainian axis labels; the quick-start demonstration uses English.
Small floating-point differences between platforms are expected, and solver
wall-clock times are inherently machine dependent.

## Data and interpretation

See [data/README.md](data/README.md) for file provenance and units.
See [REPRODUCIBILITY.md](REPRODUCIBILITY.md) for the completed clean-copy rerun. The
Fisher-information bounds describe local information in idealized synthetic
observation designs, not assured estimation accuracy. Estimates from invalid
trials are flagged rather than silently discarded. Error statistics among
admissible trials must be read together with the admissibility fraction.
The NLLS comparison does not establish global convergence or independent
physical validation.

## Release and citation

This is a public pre-release reproducibility bundle. Final author attribution
and code/data licenses await the project owner's confirmation. No license is
granted by this bundle, and no peer-review or publication status is asserted.
Please see [RELEASE_CHECKLIST.md](RELEASE_CHECKLIST.md).
