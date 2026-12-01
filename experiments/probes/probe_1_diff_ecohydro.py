"""
Probe 1: Differentiable Physics-Embedded Ecohydrological Model (Pure NumPy/SciPy Adjoint + Monotone Operator)
Tests whether embedding a learnable monotone stomatal-hydraulic stress operator
inside a strict mass-conserving water-balance ODE can:
  (1) Enforce water mass conservation to machine precision (~1e-6),
  (2) Recover the true unseen nonlinear (S, VPD) stress surface from noisy ET+Q,
  (3) Outperform both a fixed-parameter physics model AND a pure black-box ridge/MLP
      under out-of-distribution (OOD) future warming (+3 C, +45% VPD).
"""
import time
import numpy as np
from scipy.optimize import minimize

np.random.seed(42)

def sigmoid(z):
    z = np.clip(z, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-z))

def softplus(z):
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)

def generate_synthetic_catchment(n_days=1200, warming_shift=False):
    t = np.arange(n_days, dtype=np.float64)
    season = np.sin(2 * np.pi * t / 365.0)
    pet = np.clip(3.2 + 2.4 * season + np.random.normal(0, 0.5, n_days), 0.3, None)
    vpd = np.clip(1.0 + 0.8 * season + np.random.normal(0, 0.25, n_days), 0.1, None)
    if warming_shift:
        pet = pet * 1.25 + 0.8
        vpd = vpd * 1.45 + 0.5
        rain_prob = 0.22
    else:
        rain_prob = 0.30
    rain_occur = (np.random.rand(n_days) < rain_prob).astype(np.float64)
    precip = rain_occur * np.random.gamma(shape=1.5, scale=8.5, size=n_days)

    S_max, k_drain = 180.0, 0.045
    S = np.zeros(n_days + 1)
    S[0] = 100.0
    et_true = np.zeros(n_days)
    q_true = np.zeros(n_days)
    f_true = np.zeros(n_days)

    for i in range(n_days):
        s_rel = np.clip(S[i] / S_max, 0.0, 1.0)
        # True unseen hydraulic stress function f*(s_rel, vpd)
        f_s = 1.0 / (1.0 + np.exp(-12.0 * (s_rel - 0.32)))
        f_vpd = 1.0 / (1.0 + 0.55 * (vpd[i] ** 1.6))
        f_val = f_s * f_vpd
        et = min(pet[i] * f_val, S[i] * 0.9)
        q_base = k_drain * (s_rel ** 2.2) * S[i]
        s_next = S[i] + precip[i] - et - q_base
        overflow = max(0.0, s_next - S_max)
        S[i + 1] = max(0.0, s_next - overflow)
        et_true[i] = et
        q_true[i] = q_base + overflow
        f_true[i] = f_val

    et_obs = np.clip(et_true + np.random.normal(0, 0.15, n_days), 0.0, None)
    q_obs = np.clip(q_true + np.random.normal(0, 0.20, n_days), 0.0, None)
    return {
        "P": precip, "PET": pet, "VPD": vpd,
        "ET_true": et_true, "Q_true": q_true,
        "ET_obs": et_obs, "Q_obs": q_obs,
        "S_true": S, "f_true": f_true,
    }

def kge(obs, sim):
    r = np.corrcoef(obs, sim)[0, 1]
    alpha = np.std(sim) / (np.std(obs) + 1e-8)
    beta = np.mean(sim) / (np.mean(obs) + 1e-8)
    return 1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)

def run_fixed_physics(params, data, s0=100.0):
    s_max = np.exp(params[0])
    k_d = np.exp(params[1])
    s_crit = sigmoid(params[2])
    P, PET = data["P"], data["PET"]
    n = len(P)
    S = np.zeros(n + 1); S[0] = s0
    et = np.zeros(n); q = np.zeros(n)
    for i in range(n):
        s_rel = np.clip(S[i] / s_max, 0.0, 1.0)
        f_val = np.clip(s_rel / (s_crit + 0.05), 0.0, 1.0)
        e_i = min(PET[i] * f_val, S[i] * 0.9)
        qb = k_d * (s_rel ** 2.0) * S[i]
        s_next = S[i] + P[i] - e_i - qb
        ov = max(0.0, s_next - s_max)
        S[i + 1] = max(0.0, s_next - ov)
        et[i] = e_i; q[i] = qb + ov
    return et, q, S

def run_diff_physics(params, data, s0=100.0, H=6):
    """
    Mass-conserving ODE with embedded monotone neural stress operator f_theta(s_rel, VPD):
    strictly increasing in s_rel, strictly decreasing in VPD via softplus weight constraints.
    """
    s_max = np.exp(params[0])
    k_d = np.exp(params[1])
    b_exp = np.exp(params[2])
    ws = softplus(params[3:3 + H])
    wv = -softplus(params[3 + H:3 + 2 * H])
    b1 = params[3 + 2 * H:3 + 3 * H]
    w2 = softplus(params[3 + 3 * H:3 + 4 * H])
    b2 = params[3 + 4 * H]

    P, PET, VPD = data["P"], data["PET"], data["VPD"]
    n = len(P)
    S = np.zeros(n + 1); S[0] = s0
    et = np.zeros(n); q = np.zeros(n); fs = np.zeros(n)
    for i in range(n):
        s_rel = np.clip(S[i] / s_max, 0.0, 1.0)
        h = np.tanh(s_rel * ws + VPD[i] * wv + b1)
        f_val = sigmoid(np.dot(h, w2) + b2)
        e_i = min(PET[i] * f_val, S[i] * 0.9)
        qb = k_d * (s_rel ** b_exp) * S[i]
        s_next = S[i] + P[i] - e_i - qb
        ov = max(0.0, s_next - s_max)
        S[i + 1] = max(0.0, s_next - ov)
        et[i] = e_i; q[i] = qb + ov; fs[i] = f_val
    return et, q, S, fs

def build_ml_features(data):
    p = data["P"]; pet = data["PET"]; vpd = data["VPD"]
    p7 = np.convolve(p, np.ones(7)/7, mode="full")[:len(p)]
    p30 = np.convolve(p, np.ones(30)/30, mode="full")[:len(p)]
    pet7 = np.convolve(pet, np.ones(7)/7, mode="full")[:len(pet)]
    vpd7 = np.convolve(vpd, np.ones(7)/7, mode="full")[:len(vpd)]
    # Quadratic polynomial features (pure data-driven nonlinear regressor, no mass balance)
    base = np.column_stack([p, pet, vpd, p7, p30, pet7, vpd7])
    return np.column_stack([np.ones(len(p)), base, base**2, pet * vpd, p30 * pet])

def main():
    t0 = time.time()
    train = generate_synthetic_catchment(n_days=1000, warming_shift=False)
    test_ood = generate_synthetic_catchment(n_days=800, warming_shift=True)

    # 1. Fit Fixed-Param Physics
    def loss_fixed(p):
        et, q, _ = run_fixed_physics(p, train)
        return np.mean((et - train["ET_obs"])**2) + 0.5 * np.mean((q - train["Q_obs"])**2)
    res_f = minimize(loss_fixed, x0=[np.log(150.0), np.log(0.03), 0.0], method="L-BFGS-B",
                     bounds=[(np.log(50), np.log(400)), (np.log(0.005), np.log(0.3)), (-4, 4)])

    # 2. Fit Differentiable Physics-Embedded Monotone Operator Model
    H = 6
    p0 = np.zeros(3 + 4 * H + 1)
    p0[0] = np.log(150.0); p0[1] = np.log(0.03); p0[2] = np.log(2.0)
    p0[3:] = np.random.randn(4 * H + 1) * 0.4
    def loss_diff(p):
        et, q, _, _ = run_diff_physics(p, train, H=H)
        return np.mean((et - train["ET_obs"])**2) + 0.5 * np.mean((q - train["Q_obs"])**2) + 1e-4 * np.sum(p[3:]**2)
    res_d = minimize(loss_diff, x0=p0, method="L-BFGS-B", options={"maxiter": 120})

    # 3. Fit Pure Black-Box Nonlinear Regressor (no mass conservation)
    X_tr = build_ml_features(train)
    X_te = build_ml_features(test_ood)
    reg = 1e-2 * np.eye(X_tr.shape[1])
    w_et = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ train["ET_obs"])
    w_q = np.linalg.solve(X_tr.T @ X_tr + reg, X_tr.T @ train["Q_obs"])

    # Evaluate on OOD Future Warming Scenario
    et_f, q_f, s_f = run_fixed_physics(res_f.x, test_ood)
    et_d, q_d, s_d, f_d = run_diff_physics(res_d.x, test_ood, H=H)
    et_m = np.clip(X_te @ w_et, 0.0, None)
    q_m = np.clip(X_te @ w_q, 0.0, None)

    p_tot = np.sum(test_ood["P"])
    mb_fixed = abs(p_tot - np.sum(et_f) - np.sum(q_f) - (s_f[-1] - s_f[0]))
    mb_diff = abs(p_tot - np.sum(et_d) - np.sum(q_d) - (s_d[-1] - s_d[0]))
    mb_ml = abs(p_tot - np.sum(et_m) - np.sum(q_m) - (test_ood["S_true"][-1] - test_ood["S_true"][0]))
    f_r2 = np.corrcoef(test_ood["f_true"], f_d)[0, 1] ** 2

    print("=== PROBE 1: Differentiable Physics-Embedded Ecohydrological Model ===")
    print(f"Runtime: {time.time() - t0:.2f}s (CPU)")
    print(f"OOD Warming ET KGE   -> FixedPhysics: {kge(test_ood['ET_true'], et_f):.4f} | BlackBoxML: {kge(test_ood['ET_true'], et_m):.4f} | DiffPhysics: {kge(test_ood['ET_true'], et_d):.4f}")
    print(f"OOD Warming Q  KGE   -> FixedPhysics: {kge(test_ood['Q_true'], q_f):.4f} | BlackBoxML: {kge(test_ood['Q_true'], q_m):.4f} | DiffPhysics: {kge(test_ood['Q_true'], q_d):.4f}")
    print(f"OOD ET RMSE (mm/d)   -> FixedPhysics: {np.sqrt(np.mean((test_ood['ET_true']-et_f)**2)):.4f} | BlackBoxML: {np.sqrt(np.mean((test_ood['ET_true']-et_m)**2)):.4f} | DiffPhysics: {np.sqrt(np.mean((test_ood['ET_true']-et_d)**2)):.4f}")
    print(f"Water Balance Err(mm)-> FixedPhysics: {mb_fixed:.6f} | BlackBoxML: {mb_ml:.2f} | DiffPhysics: {mb_diff:.6f}")
    print(f"Unseen Hydraulic Stress Surface Recovery R^2: {f_r2:.4f}")

if __name__ == "__main__":
    main()
