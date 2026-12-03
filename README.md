# DMEHO: Differentiable Monotone Eco-Hydraulic Hydrology

Source code, native C99 exact-adjoint kernels, benchmark scripts, and figure reproduction workflows for:

> Deng Z, Yu J, Liao Z. *Structural Eco-Hydraulic Monotonicity Prevents Physical Inversion in Differentiable Drought Evapotranspiration and Runoff Modeling Across Great Britain*.

## Overview

When differentiable neural–physics hydrological models are calibrated against daily streamflow alone, unconstrained stress functions can fit historical hydrographs while violating basic eco-hydraulic monotonicity during unseen warm-dry droughts. This repository implements a sign-constrained monotone effective evapotranspiration efficiency operator (DMEHO) inside a strictly mass-conserving three-store daily hydrological model, calibrated via exact discrete-adjoint backpropagation across 101 near-natural UK Benchmark Network catchments from CAMELS-GB (HY1986–HY2015).

The benchmark compares six models under identical 3-seed multi-start L-BFGS-B optimization (`ClassicSoil`, `Jarvis`, `UnconstrainedDiff`, 100-fold L2-regularized `Unc_L2`, `DMEHO`, and exact-BPTT `GRU`) and evaluates offline FAO-56 Penman–Monteith vapor pressure deficit (VPD) sensitivity across humid, transitional, and water-limited regimes.

## Repository Structure

```text
.
├── src/dmeho/
│   ├── _fast_kernel.c               # C99 exact discrete-adjoint & GRU BPTT kernels
│   ├── camels_gb.py                 # CAMELS-GB loader and near-natural catchment screening
│   ├── data.py                      # Warm-dry out-of-distribution (OOD) holdout split
│   ├── physics.py                   # FAO-56 VPD and Penman-Monteith sensitivity kernel
│   ├── operator.py                  # Monotone and unconstrained eco-hydraulic operators
│   ├── model.py                     # Three-store daily water-balance model interface
│   ├── baselines.py                 # ClassicSoil, Jarvis, and GRU baseline wrappers
│   └── metrics.py                   # KGE, NSE, MAE, and water-balance diagnostics
├── experiments/
│   ├── run_benchmark.py # Full 101-catchment benchmark & statistical tests
│   ├── calibration.py       # Shared multi-start calibration & summary helpers
│   ├── generate_fig1_vector.py       # Vector conceptual schematic (Figure 1)
│   ├── generate_figures.py           # Benchmark and attribution figures (Figures 2-5)
│   └── build_submission_package.py   # Manuscript & supplementary .docx builder
├── results/                          # Aggregated 101-catchment CSV/JSON benchmark outputs
├── figures/                          # 300 DPI PNG and vector PDF/SVG figures
├── tests/                            # Unit and finite-difference gradient checks
└── requirements.txt
```

## Quickstart

### 1. Environment and C99 Kernel Compilation

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# macOS (Apple Silicon / x86_64)
cc -O3 -shared -fPIC src/dmeho/_fast_kernel.c -o src/dmeho/_fast_kernel.dylib -lm

# Linux
gcc -O3 -shared -fPIC src/dmeho/_fast_kernel.c -o src/dmeho/_fast_kernel.so -lm
```

### 2. Data Acquisition

Download the open-access CAMELS-GB dataset from the UK Centre for Ecology & Hydrology Environmental Information Data Centre:
- Coxon G, Addor N, Bloomfield JP, Freer J et al. (2020) *CAMELS-GB: hydrometeorological time series and landscape attributes for 671 catchments in Great Britain*. Earth Syst Sci Data 12:2459–2483. https://doi.org/10.5285/8344e4f3-d2ea-44f5-8afa-86d2987543a9

### 3. Reproducing Benchmarks and Figures

```bash
# Run finite-difference gradient and mass-balance tests
pytest tests/

# Run the 101-catchment OOD benchmark and statistical summary
python experiments/run_benchmark.py

# Generate Figures 1-5
python experiments/generate_fig1_vector.py
python experiments/generate_figures.py
```

## Archive & Citation

Permanent code and benchmark release archive: https://doi.org/10.5281/zenodo.24769085

## License

This project is released under the MIT License (see `LICENSE`).

## Contact

Zijie Deng — Jiangxi Provincial Key Laboratory of Water Resources Allocation and Efficient Utilization, Jiangxi University of Water Resources and Electric Power, Nanchang 330099, China (`3335196397vip@gmail.com`).
