# DMEHO: Differentiable Monotone Eco-Hydraulic Operator

Official reproducible code, benchmark datasets configuration, figures, and manuscript repository for:

> **Structurally Monotone Differentiable Eco-Hydraulic Modeling Prevents Physical Inversion and Improves Out-of-Distribution Drought Runoff Prediction** (Target Journal: *Climate Research*, Inter-Research)

## Repository Structure

- `src/dmeho/` — Core DMEHO package (three-store mass-conserving ODE with exact discrete-adjoint backpropagation, structurally monotone eco-hydraulic operator with analytical first- and second-order sensitivities, fair baselines & unconstrained ablation, and CAMELS-GB / Caravan data loaders).
- `tests/test_dmeho_core.py` — Automated physics-gate verification suite (mass balance $< 10^{-8}\,\mathrm{mm}$, structural monotonicity across 5,000 grid points, exact adjoint gradient check $< 10^{-5}$, and OOD split zero-leakage).
- `experiments/` — Reproducible scripts for the 40-catchment CAMELS-GB benchmark (`run_full_benchmark.py`), high-VPD & multi-seed robustness checks (`run_robustness_checks.py`), 300-DPI vector figure generation (`generate_figures.py`), and submission Word packaging (`build_submission_package.py`).
- `results/` — Benchmark CSVs, Wilcoxon statistical summaries, robustness checks, and saved 2D stress surfaces.
- `figures/` — Publication-ready 300-DPI PNG and vector PDF figures (`Fig1`–`Fig5`).
- `manuscript/` & `submission_package/` — Complete English manuscript (Markdown & formatted `.docx`), Supplementary Table S1, Cover Letter, and Suggested Referees.

## Quick Reproduction

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python tests/test_dmeho_core.py
python experiments/run_full_benchmark.py
python experiments/run_robustness_checks.py
python experiments/generate_figures.py
```
