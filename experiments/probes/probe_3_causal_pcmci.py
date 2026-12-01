"""
Probe 3: Physics-Constrained Lagged Causal Discovery (PCMCI-style) & Causal Model Weighting
Tests whether lagged conditional independence eliminates spurious correlations caused by
strong autocorrelation + shared atmospheric circulation confounding (directly addressing
the 'shared-variable artifact' pitfall), and narrows CMIP6-like ensemble projection error.
"""
import time
import numpy as np
from scipy.stats import t as t_dist

np.random.seed(42)

def partial_corr_pvalue(x, y, Z):
    """Linear partial correlation between x and y given matrix Z."""
    if Z is None or Z.shape[1] == 0:
        r = np.corrcoef(x, y)[0, 1]
        dof = len(x) - 2
    else:
        Z_aug = np.column_stack([np.ones(len(x)), Z])
        bx, _, _, _ = np.linalg.lstsq(Z_aug, x, rcond=None)
        by, _, _, _ = np.linalg.lstsq(Z_aug, y, rcond=None)
        rx = x - Z_aug @ bx
        ry = y - Z_aug @ by
        r = np.corrcoef(rx, ry)[0, 1]
        dof = len(x) - Z.shape[1] - 2
    r = np.clip(r, -0.999999, 0.999999)
    t_stat = r * np.sqrt(dof / (1.0 - r**2))
    pval = 2.0 * (1.0 - t_dist.cdf(abs(t_stat), df=dof))
    return r, pval

def simulate_climate_eco_system(n=480, coupling_params=None, warming_delta=0.0):
    """
    4-variable monthly climate-ecohydrology causal system:
      0: C (Circulation mode, e.g. ENSO/WNP)
      1: P (Precipitation)   <- C(t-1)
      2: T (Temperature/VPD) <- C(t-1) + warming_delta
      3: V (Vegetation/Crop) <- P(t-1), T(t-1)  [NO direct C -> V link!]
    All variables have strong AR(1) autocorrelation (rho = 0.72).
    """
    if coupling_params is None:
        coupling_params = {"c_to_p": 0.65, "c_to_t": -0.60, "p_to_v": 0.50, "t_to_v": -0.45, "c_to_v": 0.0}
    X = np.zeros((n, 4))
    for t in range(1, n):
        X[t, 0] = 0.78 * X[t - 1, 0] + np.random.randn() * 0.6
        X[t, 1] = 0.65 * X[t - 1, 1] + coupling_params["c_to_p"] * X[t - 1, 0] + np.random.randn() * 0.5
        X[t, 2] = 0.72 * X[t - 1, 2] + coupling_params["c_to_t"] * X[t - 1, 0] + warming_delta * 0.25 + np.random.randn() * 0.5
        X[t, 3] = (0.70 * X[t - 1, 3]
                   + coupling_params["p_to_v"] * X[t - 1, 1]
                   + coupling_params["t_to_v"] * X[t - 1, 2]
                   + coupling_params["c_to_v"] * X[t - 1, 0]
                   + np.random.randn() * 0.4)
    return X

def discover_lag1_graph(X, method="pcmci", alpha=0.01):
    """
    Compare naive lag-1 correlation vs PCMCI-style conditional independence
    (conditioning on target's own lag-1 + all other potential lag-1/lag-2 parents).
    Returns 4x4 adjacency matrix A[i, j] = 1 if i(t-1) -> j(t) (off-diagonal).
    """
    n, d = X.shape
    A = np.zeros((d, d), dtype=int)
    for j in range(d):
        y = X[2:, j]
        for i in range(d):
            if i == j:
                continue
            x = X[1:-1, i]
            if method == "naive":
                _, p = partial_corr_pvalue(x, y, None)
            else:
                # Condition on y(t-1), x(t-2), and all other variables at t-1 and t-2
                cond_cols = [X[1:-1, j], X[:-2, i]]
                for k in range(d):
                    if k != i and k != j:
                        cond_cols.append(X[1:-1, k])
                        cond_cols.append(X[:-2, k])
                Z = np.column_stack(cond_cols)
                _, p = partial_corr_pvalue(x, y, Z)
            if p < alpha:
                A[i, j] = 1
    return A

def f1_score_graph(A_true, A_pred):
    mask = ~np.eye(A_true.shape[0], dtype=bool)
    yt = A_true[mask]
    yp = A_pred[mask]
    tp = np.sum((yt == 1) & (yp == 1))
    fp = np.sum((yt == 0) & (yp == 1))
    fn = np.sum((yt == 1) & (yp == 0))
    prec = tp / (tp + fp + 1e-8)
    rec = tp / (tp + fn + 1e-8)
    return 2 * prec * rec / (prec + rec + 1e-8), fp / (np.sum(yt == 0) + 1e-8)

def main():
    t0 = time.time()
    A_true = np.zeros((4, 4), dtype=int)
    A_true[0, 1] = 1; A_true[0, 2] = 1; A_true[1, 3] = 1; A_true[2, 3] = 1

    obs = simulate_climate_eco_system(n=600)
    A_naive = discover_lag1_graph(obs, method="naive")
    A_pcmci = discover_lag1_graph(obs, method="pcmci")
    f1_n, fpr_n = f1_score_graph(A_true, A_naive)
    f1_p, fpr_p = f1_score_graph(A_true, A_pcmci)

    # Multi-model ensemble (12 GCM-impact models: 5 physically accurate, 7 structurally biased)
    true_future = simulate_climate_eco_system(n=600, warming_delta=2.0)[:, 3].mean() - obs[:, 3].mean()
    model_projections = []
    model_weights = []
    for m in range(12):
        if m < 5:
            # Good physics models
            params = {"c_to_p": 0.65 + np.random.normal(0, 0.08),
                      "c_to_t": -0.60 + np.random.normal(0, 0.08),
                      "p_to_v": 0.50 + np.random.normal(0, 0.06),
                      "t_to_v": -0.45 + np.random.normal(0, 0.06),
                      "c_to_v": 0.0}
        else:
            # Biased models (wrong thermal sensitivity + spurious direct C->V link)
            params = {"c_to_p": 0.20, "c_to_t": -0.15, "p_to_v": 0.50, "t_to_v": -0.05, "c_to_v": 0.45}
        hist = simulate_climate_eco_system(n=600, coupling_params=params, warming_delta=0.0)
        fut = simulate_climate_eco_system(n=600, coupling_params=params, warming_delta=2.0)
        A_m = discover_lag1_graph(hist, method="pcmci")
        f1_m, _ = f1_score_graph(A_pcmci, A_m)
        model_projections.append(fut[:, 3].mean() - hist[:, 3].mean())
        model_weights.append(np.exp(5.0 * f1_m))

    proj = np.array(model_projections)
    w = np.array(model_weights) / np.sum(model_weights)
    eq_mean = np.mean(proj)
    cw_mean = np.sum(w * proj)

    print("=== PROBE 3: Physics-Constrained Lagged Causal Discovery & Causal Weighting ===")
    print(f"Runtime: {time.time() - t0:.2f}s (CPU)")
    print(f"Graph Recovery F1    -> Naive Corr: {f1_n:.4f} (FPR={fpr_n:.3f}) | PCMCI-CondInd: {f1_p:.4f} (FPR={fpr_p:.3f})")
    print(f"True Future V Shift  : {true_future:+.3f}")
    print(f"Equal-Weight Ensemble: {eq_mean:+.3f} (Abs Err={abs(eq_mean - true_future):.3f}, Std={np.std(proj):.3f})")
    print(f"Causal-Weighted Ens. : {cw_mean:+.3f} (Abs Err={abs(cw_mean - true_future):.3f}, W-Std={np.sqrt(np.sum(w*(proj-cw_mean)**2)):.3f})")

if __name__ == "__main__":
    main()
