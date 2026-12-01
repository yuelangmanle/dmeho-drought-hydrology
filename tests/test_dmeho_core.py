"""
Automated Physics-Gate & Exact-Adjoint Verification Suite for DMEHO (Gate 2 & Gate 3).
"""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dmeho.physics import compute_vpd_kpa, compute_vpd_from_specific_humidity_kpa
from dmeho.operator import MonotoneEcoHydraulicOperator
from dmeho.model import DifferentiableEcoHydroModel
from dmeho.data import build_ood_warm_dry_split


def test_vpd_physics():
    t = np.array([25.0, 25.0, 35.0])
    td = np.array([25.0, 15.0, 10.0])
    vpd = compute_vpd_kpa(t, td)
    assert abs(vpd[0]) < 1e-12
    assert vpd[2] > vpd[1] > 0.0
    vpd_q = compute_vpd_from_specific_humidity_kpa(np.array([9.38, 25.0]), np.array([6.05, 6.05]), elev_m=87.0)
    assert 0.15 < vpd_q[0] < 0.28 and vpd_q[1] > vpd_q[0]


def test_structural_monotonicity_and_jacobians():
    rng = np.random.default_rng(123)
    op = MonotoneEcoHydraulicOperator(hidden_dim=8, monotone=True)
    theta = rng.normal(0.0, 1.0, size=op.n_params)

    s_grid = rng.uniform(0.0, 1.0, size=5000)
    v_grid = rng.uniform(0.0, 6.0, size=5000)
    f_vals = op.evaluate(s_grid, v_grid, theta)
    df_ds, df_dv = op.sensitivities(s_grid, v_grid, theta)
    d2_sv = op.cross_sensitivity(s_grid[:50], v_grid[:50], theta)

    assert np.all((f_vals > 0.0) & (f_vals < 1.0))
    assert np.all(df_ds >= -1e-12)
    assert np.all(df_dv <= 1e-12)

    eps = 1e-6
    fd_s = (op.evaluate(s_grid[:50] + eps, v_grid[:50], theta) - op.evaluate(s_grid[:50] - eps, v_grid[:50], theta)) / (2 * eps)
    fd_v = (op.evaluate(s_grid[:50], v_grid[:50] + eps, theta) - op.evaluate(s_grid[:50], v_grid[:50] - eps, theta)) / (2 * eps)
    assert np.max(np.abs(fd_s - df_ds[:50])) < 1e-6
    assert np.max(np.abs(fd_v - df_dv[:50])) < 1e-6

    # Check exact second-order cross-sensitivity d^2f / (dS dVPD)
    _, df_dv_p = op.sensitivities(s_grid[:50] + eps, v_grid[:50], theta)
    _, df_dv_m = op.sensitivities(s_grid[:50] - eps, v_grid[:50], theta)
    fd_sv = (df_dv_p - df_dv_m) / (2 * eps)
    assert np.max(np.abs(fd_sv - d2_sv)) < 1e-6, "Cross-sensitivity mismatch!"


def test_exact_discrete_adjoint_gradient():
    rng = np.random.default_rng(7)
    n = 120
    precip = (rng.random(n) < 0.3) * rng.gamma(1.5, 8.0, size=n)
    pet = np.clip(2.5 + 1.5 * np.sin(2 * np.pi * np.arange(n) / 60.0), 0.3, None)
    vpd = np.clip(1.0 + 0.6 * np.sin(2 * np.pi * np.arange(n) / 60.0), 0.1, None)
    q_obs = rng.gamma(1.2, 2.0, size=n)
    valid_q = np.ones(n, dtype=bool); valid_q[:20] = False
    q_var = float(np.var(q_obs[valid_q]))

    model = DifferentiableEcoHydroModel(hidden_dim=4, monotone=True)
    p = np.zeros(model.n_phys + model.operator.n_params)
    p[:5] = [np.log(200.0), np.log(0.05), np.log(2.0), np.log(0.35), np.log(0.05)]
    p[5:] = rng.normal(0.0, 0.3, size=model.operator.n_params)

    loss0, grad_adj = model.loss_and_grad(p, precip, pet, vpd, q_obs, valid_q, q_var)
    eps = 1e-6
    grad_fd = np.zeros_like(p)
    for k in range(len(p)):
        p_plus = p.copy(); p_plus[k] += eps
        p_minus = p.copy(); p_minus[k] -= eps
        l_p, _ = model.loss_and_grad(p_plus, precip, pet, vpd, q_obs, valid_q, q_var)
        l_m, _ = model.loss_and_grad(p_minus, precip, pet, vpd, q_obs, valid_q, q_var)
        grad_fd[k] = (l_p - l_m) / (2 * eps)

    max_err = np.max(np.abs(grad_adj - grad_fd))
    assert max_err < 1e-5, f"Discrete adjoint gradient mismatch: max_err={max_err}"


def test_mass_conservation_and_counterfactuals():
    rng = np.random.default_rng(7)
    n = 1500
    t = np.arange(n)
    season = np.sin(2 * np.pi * t / 365.0)
    pet = np.clip(3.0 + 2.0 * season, 0.4, None)
    vpd = np.clip(1.2 + 0.9 * season + 0.0005 * t, 0.1, None)
    vpd_clim = np.clip(1.2 + 0.9 * season, 0.1, None)
    precip = (rng.random(n) < 0.28) * rng.gamma(1.4, 9.0, size=n)

    model = DifferentiableEcoHydroModel(hidden_dim=6, monotone=True)
    p_init = np.zeros(model.n_phys + model.operator.n_params)
    p_init[:5] = [np.log(200.0), np.log(0.05), np.log(2.0), np.log(0.35), np.log(0.05)]
    p_init[5:] = rng.normal(0.0, 0.5, size=model.operator.n_params)
    model.params_ = p_init

    cf = model.run_counterfactuals(precip, pet, vpd, vpd_clim, pet)
    for name, out in cf.items():
        assert out.mass_balance_error_mm < 1e-8, f"{name} violated mass balance: {out.mass_balance_error_mm}"
    assert np.sum(cf["factual"].et) <= np.sum(cf["fixed_vpd"].et) + 1e-8


def test_ood_split_zero_leakage():
    years = np.repeat(np.arange(2000, 2020), 365)
    rng = np.random.default_rng(99)
    vpd = rng.uniform(0.5, 2.0, size=len(years)) + 0.05 * (years - 2000)
    precip = rng.uniform(0.0, 10.0, size=len(years))
    tr, te, info = build_ood_warm_dry_split(years, vpd, precip, n_holdout_years=4, warmup_years=1)
    assert not np.any(tr & te)
    assert len(info["ood_warm_dry_years"]) == 4


if __name__ == "__main__":
    test_vpd_physics()
    test_structural_monotonicity_and_jacobians()
    test_exact_discrete_adjoint_gradient()
    test_mass_conservation_and_counterfactuals()
    test_ood_split_zero_leakage()
    print("ALL DMEHO PHYSICS-GATE & EXACT-ADJOINT TESTS PASSED (100%).")
