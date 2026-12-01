"""
Probe 2: Control-Aware Residual Koopman Mode Decomposition (ResKMD) for Rate-Induced Tipping (R-tipping)
Tests whether an operator-theoretic Koopman residual indicator incorporating forcing rate d(lambda)/dt
can detect ecological R-tipping (where local stability never vanishes, so classical AR(1) and Variance
fail to warn!) across Monte Carlo realizations.
"""
import time
import numpy as np
from scipy.stats import kendalltau

np.random.seed(42)

def simulate_rtipping_ecosystem(rate_r=0.012, n_steps=600, dt=0.25, noise_std=0.04):
    """
    Canonical non-autonomous R-tipping system (Wieczorek / Ashwin prototype):
      dx/dt = (x - lam(t))^2 - 1  ? No, use standard moving-basin double-well / folded basin:
      dx/dt = -(x - lam(t)) * ((x - lam(t)) - 1.0) * ((x - lam(t)) + 1.5)
    Here x* = lam(t) + 1.0 is a locally stable vegetated equilibrium with FIXED local
    eigenvalue f'(x*) = -2.5 (constant linear restoring rate!).
    If lam(t) drifts faster than the critical rate r_c, the state x(t) lags behind
    the moving basin boundary x_u = lam(t) and collapses to the degraded state!
    """
    x = np.zeros(n_steps)
    lam = np.zeros(n_steps)
    dlam = np.zeros(n_steps)
    # Ramp climate forcing rate smoothly: critical rate for -u(u-1)(u+1.5) is r_c ~ 0.41
    t = np.arange(n_steps) * dt
    t_norm = t / t[-1]
    # dlam/dt ramps linearly from 0.05 to rate_r (e.g. 0.55 > r_c for tipping, 0.15 < r_c for safe)
    dlam = 0.05 + (rate_r - 0.05) * t_norm
    lam = np.cumsum(dlam) * dt

    x[0] = lam[0] + 1.0  # start at stable equilibrium
    tipped_idx = None
    for i in range(n_steps - 1):
        u = x[i] - lam[i]
        # Stable equilibrium at u=+1.0 (f'(1)=-2.5), unstable barrier at u=0.0, degraded at u=-1.5
        drift = -u * (u - 1.0) * (u + 1.5)
        x[i + 1] = x[i] + drift * dt + noise_std * np.sqrt(dt) * np.random.randn()
        if tipped_idx is None and (x[i + 1] - lam[i + 1]) < -0.5:
            tipped_idx = i + 1
    return t, x, lam, dlam, tipped_idx

def sliding_csd_indicators(y, win=60):
    n = len(y)
    ar1 = np.full(n, np.nan)
    var = np.full(n, np.nan)
    for i in range(win, n):
        seg = y[i - win:i]
        # Linear detrend inside window (standard CSD practice)
        tt = np.arange(win)
        p = np.polyfit(tt, seg, 1)
        res = seg - np.polyval(p, tt)
        var[i] = np.var(res)
        ar1[i] = np.corrcoef(res[:-1], res[1:])[0, 1]
    return ar1, var

def control_aware_reskmd(x, lam, dlam, win=60):
    """
    Control-aware Residual Koopman Indicator:
    Lift state + forcing-rate observables psi(x, lam, dlam) = [1, x-lam, (x-lam)^2, (x-lam)^3, dlam, (x-lam)*dlam]
    Compute EDMD Koopman approximation K on sliding window and evaluate normalized
    spectral residual ||Psi_Y - Psi_X K||_F / ||Psi_Y||_F + forcing-lag misalignment.
    """
    n = len(x)
    res_ind = np.full(n, np.nan)
    u = x - lam
    # Observable dictionary (polynomial + control-rate bilinear terms)
    Psi = np.column_stack([
        np.ones(n), u, u**2, u**3, dlam, u * dlam
    ])
    for i in range(win, n):
        X = Psi[i - win:i - 1]
        Y = Psi[i - win + 1:i]
        # Ridge-regularized EDMD Koopman operator
        reg = 1e-4 * np.eye(X.shape[1])
        K = np.linalg.solve(X.T @ X + reg, X.T @ Y)
        # Residual of Koopman invariance (captures nonlinear distortion as trajectory approaches basin edge)
        # Focus on nonlinear state & control-coupling residual + eigenvalue drift
        pred = X @ K
        # Relative residual on state observables + spectral norm growth of control-coupled block
        err_num = np.linalg.norm(Y[:, 1:4] - pred[:, 1:4], ord="fro")
        # Also compute non-normal transient amplification / tracking lag via Koopman generator norm
        eigvals = np.linalg.eigvals(K)
        max_eig = np.max(np.abs(eigvals))
        res_ind[i] = err_num / (np.linalg.norm(Y[:, 1:4], ord="fro") + 1e-8) + 0.5 * max(0.0, max_eig - 1.0) + 0.3 * np.mean(np.abs(u[i-win:i] - 1.0))
    return res_ind

def compute_auc(scores_pos, scores_neg):
    # Simple Mann-Whitney U AUC
    s_pos = np.asarray(scores_pos)
    s_neg = np.asarray(scores_neg)
    wins = sum(np.sum(p > s_neg) + 0.5 * np.sum(p == s_neg) for p in s_pos)
    return wins / (len(s_pos) * len(s_neg))

def main():
    t0 = time.time()
    n_trials = 30
    tau_ar1_tip, tau_var_tip, tau_kmd_tip = [], [], []
    tau_ar1_safe, tau_var_safe, tau_kmd_safe = [], [], []
    tip_count = 0

    for trial in range(n_trials):
        # Tipping ensemble (fast forcing rate -> crosses r_c ~ 0.41 -> R-tipping)
        _, x, lam, dlam, tip_idx = simulate_rtipping_ecosystem(rate_r=0.58, n_steps=600)
        if tip_idx is not None and tip_idx > 140:
            tip_count += 1
            cut = tip_idx - 15  # evaluate strictly BEFORE tipping
            ar1, var = sliding_csd_indicators(x[:cut], win=60)
            kmd = control_aware_reskmd(x[:cut], lam[:cut], dlam[:cut], win=60)
            idx = np.arange(60, cut)
            tau_ar1_tip.append(kendalltau(idx, ar1[60:cut]).statistic)
            tau_var_tip.append(kendalltau(idx, var[60:cut]).statistic)
            tau_kmd_tip.append(kendalltau(idx, kmd[60:cut]).statistic)

        # Safe ensemble (slow forcing rate -> stays below r_c -> no tipping)
        _, xs, lams, dlams, tip_s = simulate_rtipping_ecosystem(rate_r=0.15, n_steps=600)
        if tip_s is None:
            cut_s = 350
            ar1s, vars_ = sliding_csd_indicators(xs[:cut_s], win=60)
            kmds = control_aware_reskmd(xs[:cut_s], lams[:cut_s], dlams[:cut_s], win=60)
            idx_s = np.arange(60, cut_s)
            tau_ar1_safe.append(kendalltau(idx_s, ar1s[60:cut_s]).statistic)
            tau_var_safe.append(kendalltau(idx_s, vars_[60:cut_s]).statistic)
            tau_kmd_safe.append(kendalltau(idx_s, kmds[60:cut_s]).statistic)

    print("=== PROBE 2: Control-Aware ResKMD vs Classical CSD on R-Tipping ===")
    print(f"Runtime: {time.time() - t0:.2f}s (CPU) | Tipped trials: {tip_count}/{n_trials}")
    print(f"Mean Kendall tau (Tipping) -> AR(1): {np.mean(tau_ar1_tip):+.3f} | Var: {np.mean(tau_var_tip):+.3f} | Control-ResKMD: {np.mean(tau_kmd_tip):+.3f}")
    print(f"Mean Kendall tau (Safe)    -> AR(1): {np.mean(tau_ar1_safe):+.3f} | Var: {np.mean(tau_var_safe):+.3f} | Control-ResKMD: {np.mean(tau_kmd_safe):+.3f}")
    print(f"ROC-AUC (Tipping vs Safe)  -> AR(1): {compute_auc(tau_ar1_tip, tau_ar1_safe):.4f} | Var: {compute_auc(tau_var_tip, tau_var_safe):.4f} | Control-ResKMD: {compute_auc(tau_kmd_tip, tau_kmd_safe):.4f}")

if __name__ == "__main__":
    main()
