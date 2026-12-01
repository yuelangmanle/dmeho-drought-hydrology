"""
Fair, Strong Baselines & Ablations for DMEHO Benchmarking:
  1. ClassicSoilPhysics       : Same 3-store mass-conserving hydrology, parametric soil-only
                                stress f(S_rel) = sigmoid(a*(S_rel - S_c)), NO VPD term.
  2. JarvisParametricPhysics  : Same 3-store mass-conserving hydrology, empirical multiplicative
                                Jarvis soil x VPD stress f = sigmoid(a*(S_rel - S_c)) / (1 + g*VPD).
  3. UnconstrainedDiffPhysics : Ablation = DifferentiableEcoHydroModel(monotone=False).
  4. BlackBoxMLBaseline       : Regularized nonlinear multi-lag Ridge regressor (no mass balance).
"""
from typing import Optional
import numpy as np
from scipy.optimize import minimize

from .model import SimulationOutput
from .physics import compute_water_balance_residual


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + np.exp(-max(min(z, 35.0), -35.0)))


class ParametricEcoHydroBaseline:
    """
    Shared 3-store mass-conserving physics with fixed-form parametric stress:
      - mode="soil_only" : ClassicSoilPhysics (ignores VPD)
      - mode="jarvis"    : JarvisParametricPhysics (fixed multiplicative VPD term)
    """

    def __init__(self, mode: str = "soil_only"):
        assert mode in ("soil_only", "jarvis")
        self.mode = mode
        self.params_: Optional[np.ndarray] = None

    def _bounds(self):
        base = [
            (np.log(30.0), np.log(1200.0)),  # S_max
            (np.log(1e-4), np.log(0.6)),     # k_perc
            (np.log(0.4), np.log(6.0)),      # b_perc
            (np.log(0.05), np.log(0.95)),    # k_fast
            (np.log(1e-4), np.log(0.35)),    # k_base
            (np.log(1.0), np.log(25.0)),     # alpha_s (steepness)
            (0.05, 0.95),                    # s_crit
        ]
        if self.mode == "jarvis":
            base.append((np.log(1e-3), np.log(5.0)))  # gamma_vpd
        return base

    def simulate(self, precip, pet, vpd, params=None) -> SimulationOutput:
        if params is None:
            params = self.params_
        s_max = float(np.exp(params[0]))
        k_perc = float(np.exp(params[1]))
        b_perc = float(np.exp(params[2]))
        k_fast = float(np.exp(params[3]))
        k_base = float(np.exp(params[4]))
        alpha_s = float(np.exp(params[5]))
        s_crit = float(params[6])
        gamma_v = float(np.exp(params[7])) if self.mode == "jarvis" else 0.0

        p = np.asarray(precip, dtype=np.float64)
        e_pot = np.asarray(pet, dtype=np.float64)
        v = np.asarray(vpd, dtype=np.float64)
        n = len(p)

        s_r = np.zeros(n + 1); s_f = np.zeros(n + 1); s_g = np.zeros(n + 1)
        s_r[0] = 0.5 * s_max; s_f[0] = 5.0; s_g[0] = 30.0
        et = np.zeros(n); qf_arr = np.zeros(n); qs_arr = np.zeros(n); f_arr = np.zeros(n)

        for t in range(n):
            s_rel = min(max(s_r[t] / s_max, 0.0), 1.0)
            f_s = _sigmoid(alpha_s * (s_rel - s_crit))
            f_t = f_s / (1.0 + gamma_v * v[t]) if self.mode == "jarvis" else f_s
            f_arr[t] = f_t

            s_avail = s_r[t] + p[t]
            ov = max(0.0, s_avail - s_max)
            s1 = s_avail - ov
            et_t = min(e_pot[t] * f_t, 0.95 * s1)
            s2 = s1 - et_t
            s_rel2 = min(max(s2 / s_max, 0.0), 1.0)
            perc = min(k_perc * (s_rel2 ** b_perc) * s2, s2)
            s_r[t + 1] = s2 - perc

            sf_av = s_f[t] + ov
            qf = k_fast * sf_av
            s_f[t + 1] = sf_av - qf

            sg_av = s_g[t] + perc
            qs = k_base * sg_av
            s_g[t + 1] = sg_av - qs

            et[t] = et_t; qf_arr[t] = qf; qs_arr[t] = qs

        q_tot = qf_arr + qs_arr
        mb = compute_water_balance_residual(p, et, q_tot, s_r[0] + s_f[0] + s_g[0], s_r[-1] + s_f[-1] + s_g[-1])
        return SimulationOutput(et, q_tot, qf_arr, qs_arr, s_r, s_f, s_g, f_arr, mb)

    def fit(self, precip, pet, vpd, q_obs, valid_q_mask=None, warmup_days=365, maxiter=80):
        q_target = np.asarray(q_obs, dtype=np.float64)
        valid_q = np.isfinite(q_target) if valid_q_mask is None else (np.isfinite(q_target) & valid_q_mask)
        valid_q[:warmup_days] = False
        q_var = float(np.var(q_target[valid_q])) + 1e-8

        p0 = [np.log(220.0), np.log(0.05), np.log(2.0), np.log(0.35), np.log(0.04), np.log(6.0), 0.35]
        if self.mode == "jarvis":
            p0.append(np.log(0.3))

        def loss_fn(x):
            out = self.simulate(precip, pet, vpd, params=x)
            return float(np.mean((out.q_total[valid_q] - q_target[valid_q]) ** 2)) / q_var

        res = minimize(loss_fn, x0=p0, method="L-BFGS-B", bounds=self._bounds(), options={"maxiter": maxiter})
        self.params_ = res.x
        return res


class BlackBoxMLBaseline:
    """
    Pure data-driven nonlinear Ridge regressor using multi-scale antecedent
    precipitation, PET, VPD, and interaction features (no mass conservation).
    """

    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha
        self.w_: Optional[np.ndarray] = None
        self.mu_: Optional[np.ndarray] = None
        self.sd_: Optional[np.ndarray] = None

    @staticmethod
    def _rolling_mean(x: np.ndarray, w: int) -> np.ndarray:
        c = np.cumsum(np.insert(x, 0, 0.0))
        out = np.empty_like(x)
        for i in range(len(x)):
            j = max(0, i - w + 1)
            out[i] = (c[i + 1] - c[j]) / (i - j + 1)
        return out

    def _features(self, precip, pet, vpd) -> np.ndarray:
        p = np.asarray(precip, dtype=np.float64)
        e = np.asarray(pet, dtype=np.float64)
        v = np.asarray(vpd, dtype=np.float64)
        cols = [
            p, e, v,
            self._rolling_mean(p, 3), self._rolling_mean(p, 7),
            self._rolling_mean(p, 30), self._rolling_mean(p, 90),
            self._rolling_mean(e, 7), self._rolling_mean(e, 30),
            self._rolling_mean(v, 7), self._rolling_mean(v, 30),
        ]
        B = np.column_stack(cols)
        # Add quadratic & cross-interaction terms
        return np.column_stack([B, B ** 2, B[:, 5] * B[:, 8], B[:, 5] * B[:, 10], B[:, 0] * B[:, 5]])

    def fit(self, precip, pet, vpd, q_obs, valid_q_mask=None, warmup_days=365):
        X = self._features(precip, pet, vpd)
        q_target = np.asarray(q_obs, dtype=np.float64)
        valid = np.isfinite(q_target) if valid_q_mask is None else (np.isfinite(q_target) & valid_q_mask)
        valid[:warmup_days] = False

        X_tr = X[valid]
        y_tr = q_target[valid]
        self.mu_ = np.mean(X_tr, axis=0)
        self.sd_ = np.std(X_tr, axis=0) + 1e-8
        Xn = np.column_stack([np.ones(len(X_tr)), (X_tr - self.mu_) / self.sd_])
        reg = self.alpha * np.eye(Xn.shape[1])
        reg[0, 0] = 0.0
        self.w_ = np.linalg.solve(Xn.T @ Xn + reg, Xn.T @ y_tr)

    def predict(self, precip, pet, vpd) -> np.ndarray:
        X = self._features(precip, pet, vpd)
        Xn = np.column_stack([np.ones(len(X)), (X - self.mu_) / self.sd_])
        return np.maximum(0.0, Xn @ self.w_)
