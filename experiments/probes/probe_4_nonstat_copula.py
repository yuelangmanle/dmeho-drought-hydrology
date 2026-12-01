"""
Probe 4: Non-Stationary Covariate-Driven Compound Extreme Copula Modeling
Tests finite-sample identifiability and return-period accuracy of a physical-covariate
time-varying Gumbel Copula theta(t) = 1 + exp(b0 + b1 * GMT(t)) vs a Static Copula
under realistic sample sizes (N=60 annual extremes vs N=300 seasonal/monthly extremes).
"""
import time
import numpy as np
from scipy.optimize import minimize

np.random.seed(42)

def gumbel_neg_loglik(u, v, theta):
    """Exact negative log-likelihood of bivariate Gumbel-Hougaard Copula."""
    theta = np.clip(theta, 1.0001, 25.0)
    u = np.clip(u, 1e-6, 1.0 - 1e-6)
    v = np.clip(v, 1e-6, 1.0 - 1e-6)
    lu = -np.log(u)
    lv = -np.log(v)
    # Numerically stable log-sum-exp for (lu^theta + lv^theta)^(1/theta)
    m = np.maximum(lu, lv)
    r = np.minimum(lu, lv) / m
    s = 1.0 + r ** theta
    log_sum = theta * np.log(m) + np.log(s)
    A = m * (s ** (1.0 / theta))
    log_c = (-A
             + (theta - 1.0) * (np.log(lu) + np.log(lv))
             - np.log(u) - np.log(v)
             + (1.0 - 2.0 * theta) / theta * log_sum
             + np.log(A + theta - 1.0))
    val = -np.sum(log_c)
    return float(val) if np.isfinite(val) else 1e12

def sample_gumbel_bivariate(theta_arr):
    """Exact Marshall-Olkin sampling for bivariate Gumbel Copula with time-varying theta."""
    n = len(theta_arr)
    u = np.zeros(n)
    v = np.zeros(n)
    for i, th in enumerate(theta_arr):
        alpha = 1.0 / th
        U_ang = np.random.uniform(1e-4, np.pi - 1e-4)
        W = np.random.exponential(1.0)
        if abs(alpha - 1.0) < 1e-6:
            S = 1.0
        else:
            S = (np.sin(alpha * U_ang) / (np.sin(U_ang) ** (1.0 / alpha))) * (
                (np.sin((1.0 - alpha) * U_ang) / W) ** ((1.0 - alpha) / alpha)
            )
        e1, e2 = np.random.exponential(1.0, size=2)
        u[i] = np.exp(-((e1 / S) ** alpha))
        v[i] = np.exp(-((e2 / S) ** alpha))
    return u, v

def joint_upper_exceedance(p, theta):
    """P(U > p, V > p) = 1 - 2p + C(p, p; theta) for Gumbel Copula."""
    C_pp = np.exp(-(((-np.log(p)) ** theta + (-np.log(p)) ** theta) ** (1.0 / theta)))
    return 1.0 - 2.0 * p + C_pp

def run_experiment(N, n_mc=30):
    b0_true, b1_true = -0.3, 1.1  # theta rises from ~1.74 (GMT=0) to ~3.22 (GMT=1.0)
    aic_wins = 0
    b1_ests = []
    err_static_list, err_nonstat_list = [], []

    for _ in range(n_mc):
        gmt = np.linspace(0.0, 1.0, N)
        theta_true = 1.0 + np.exp(b0_true + b1_true * gmt)
        u, v = sample_gumbel_bivariate(theta_true)

        # Fit Static Copula (bounded L-BFGS-B)
        res_s = minimize(
            lambda p: gumbel_neg_loglik(u, v, 1.0 + np.exp(p[0])),
            x0=[0.0], method="L-BFGS-B", bounds=[(-4.0, 3.0)]
        )
        aic_s = 2 * 1 + 2 * res_s.fun
        th_s = 1.0 + np.exp(res_s.x[0])

        # Fit Non-Stationary Copula (bounded L-BFGS-B)
        res_ns = minimize(
            lambda p: gumbel_neg_loglik(u, v, 1.0 + np.exp(p[0] + p[1] * gmt)),
            x0=[res_s.x[0], 0.0], method="L-BFGS-B", bounds=[(-4.0, 3.0), (-3.0, 3.0)]
        )
        aic_ns = 2 * 2 + 2 * res_ns.fun
        b1_ests.append(res_ns.x[1])
        if aic_ns < aic_s:
            aic_wins += 1

        # Predict future (GMT=1.5) joint 95th-percentile compound exceedance probability
        th_fut_true = 1.0 + np.exp(b0_true + b1_true * 1.5)
        th_fut_ns = np.clip(1.0 + np.exp(res_ns.x[0] + res_ns.x[1] * 1.5), 1.0001, 25.0)
        p_true = joint_upper_exceedance(0.95, th_fut_true)
        p_s = joint_upper_exceedance(0.95, th_s)
        p_ns = joint_upper_exceedance(0.95, th_fut_ns)
        err_static_list.append(abs(p_s - p_true) / p_true)
        err_nonstat_list.append(abs(p_ns - p_true) / p_true)

    return aic_wins / n_mc, np.mean(b1_ests), np.std(b1_ests), np.mean(err_static_list), np.mean(err_nonstat_list)

def main():
    t0 = time.time()
    print("=== PROBE 4: Non-Stationary Covariate-Driven Compound Copula ===")
    for N in [60, 300]:
        win_rate, b1_m, b1_s, err_s, err_ns = run_experiment(N=N, n_mc=30)
        print(f"Sample N={N:3d} -> AIC WinRate: {win_rate*100:5.1f}% | b1_est={b1_m:.2f}+/-{b1_s:.2f} (true=1.10) | Future Joint-95% RelErr -> Static: {err_s*100:.1f}% vs NonStat: {err_ns*100:.1f}%")
    print(f"Runtime: {time.time() - t0:.2f}s (CPU)")

if __name__ == "__main__":
    main()
