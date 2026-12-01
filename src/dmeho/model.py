"""
Differentiable Mass-Conserving Ecohydrological Model (DMEHO).

Two-store daily water-balance ODE:
  - Root-zone soil moisture store S_r in [0, S_max]
  - Slow groundwater / baseflow reservoir S_g >= 0

Exact daily mass conservation:
  P_t - ET_t - Q_t = (S_{r,t+1} - S_{r,t}) + (S_{g,t+1} - S_{g,t})
where Q_t = Q_fast,t (saturation excess) + Q_slow,t (baseflow).
"""
from dataclasses import dataclass
from typing import Dict, Optional
import numpy as np
from scipy.optimize import minimize

from .operator import MonotoneEcoHydraulicOperator
from .physics import compute_water_balance_residual


@dataclass
class SimulationOutput:
    et: np.ndarray
    q_total: np.ndarray
    q_fast: np.ndarray
    q_slow: np.ndarray
    s_root: np.ndarray
    s_slow: np.ndarray
    stress_f: np.ndarray
    mass_balance_error_mm: float


class DifferentiableEcoHydroModel:
    """
    Physics-embedded ecohydrological model pairing exact two-store mass conservation
    with a learnable monotone eco-hydraulic stress operator f_theta(S_rel, VPD).
    """

    def __init__(self, hidden_dim: int = 8, l2_reg: float = 1e-4):
        self.operator = MonotoneEcoHydraulicOperator(hidden_dim=hidden_dim)
        self.l2_reg = l2_reg
        self.n_phys = 4
        self.params_: Optional[np.ndarray] = None

    def _unpack_phys(self, params: np.ndarray):
        s_max = float(np.exp(np.clip(params[0], np.log(30.0), np.log(800.0))))
        k_perc = float(np.exp(np.clip(params[1], np.log(1e-4), np.log(0.5))))
        b_perc = float(np.exp(np.clip(params[2], np.log(0.5), np.log(6.0))))
        k_base = float(np.exp(np.clip(params[3], np.log(1e-4), np.log(0.5))))
        return s_max, k_perc, b_perc, k_base

    def simulate(
        self,
        precip: np.ndarray,
        pet: np.ndarray,
        vpd: np.ndarray,
        params: Optional[np.ndarray] = None,
        s_root_init: Optional[float] = None,
        s_slow_init: float = 20.0,
    ) -> SimulationOutput:
        if params is None:
            if self.params_ is None:
                raise RuntimeError("Model must be fitted or given explicit params.")
            params = self.params_

        s_max, k_perc, b_perc, k_base = self._unpack_phys(params)
        theta = params[self.n_phys:]

        p = np.asarray(precip, dtype=np.float64)
        e_pot = np.asarray(pet, dtype=np.float64)
        v = np.asarray(vpd, dtype=np.float64)
        n = len(p)

        s_r = np.zeros(n + 1, dtype=np.float64)
        s_g = np.zeros(n + 1, dtype=np.float64)
        s_r[0] = 0.5 * s_max if s_root_init is None else min(float(s_root_init), s_max)
        s_g[0] = float(s_slow_init)

        et = np.zeros(n, dtype=np.float64)
        q_fast = np.zeros(n, dtype=np.float64)
        q_slow = np.zeros(n, dtype=np.float64)
        stress_f = np.zeros(n, dtype=np.float64)

        for t in range(n):
            s_rel = np.clip(s_r[t] / s_max, 0.0, 1.0)
            f_t = float(self.operator.evaluate(s_rel, v[t], theta))
            stress_f[t] = f_t

            s_avail = s_r[t] + p[t]
            qf = max(0.0, s_avail - s_max)
            s_after_qf = s_avail - qf

            et_t = min(e_pot[t] * f_t, s_after_qf * 0.95)
            s_after_et = s_after_qf - et_t

            s_rel_post = np.clip(s_after_et / s_max, 0.0, 1.0)
            perc = min(k_perc * (s_rel_post ** b_perc) * s_after_et, s_after_et)
            s_r[t + 1] = s_after_et - perc

            sg_avail = s_g[t] + perc
            qs = min(k_base * sg_avail, sg_avail)
            s_g[t + 1] = sg_avail - qs

            et[t] = et_t
            q_fast[t] = qf
            q_slow[t] = qs

        q_tot = q_fast + q_slow
        mb_err = compute_water_balance_residual(
            p, et, q_tot, s_r[0] + s_g[0], s_r[-1] + s_g[-1]
        )
        return SimulationOutput(
            et=et,
            q_total=q_tot,
            q_fast=q_fast,
            q_slow=q_slow,
            s_root=s_r,
            s_slow=s_g,
            stress_f=stress_f,
            mass_balance_error_mm=mb_err,
        )

    def fit(
        self,
        precip: np.ndarray,
        pet: np.ndarray,
        vpd: np.ndarray,
        q_obs: np.ndarray,
        et_obs: Optional[np.ndarray] = None,
        warmup_days: int = 365,
        et_weight: float = 0.5,
        maxiter: int = 120,
        seed: int = 42,
    ):
        rng = np.random.default_rng(seed)
        p0 = np.zeros(self.n_phys + self.operator.n_params, dtype=np.float64)
        p0[0] = np.log(200.0)
        p0[1] = np.log(0.05)
        p0[2] = np.log(2.0)
        p0[3] = np.log(0.05)
        p0[self.n_phys:] = rng.normal(0.0, 0.35, size=self.operator.n_params)

        q_target = np.asarray(q_obs, dtype=np.float64)
        valid_q = np.isfinite(q_target)
        valid_q[:warmup_days] = False
        q_var = float(np.var(q_target[valid_q])) + 1e-8

        if et_obs is not None:
            et_target = np.asarray(et_obs, dtype=np.float64)
            valid_et = np.isfinite(et_target)
            valid_et[:warmup_days] = False
            et_var = float(np.var(et_target[valid_et])) + 1e-8
        else:
            et_target = None
            valid_et = None
            et_var = 1.0

        def loss_fn(params: np.ndarray) -> float:
            out = self.simulate(precip, pet, vpd, params=params)
            loss_q = float(np.mean((out.q_total[valid_q] - q_target[valid_q]) ** 2)) / q_var
            loss_et = 0.0
            if et_target is not None and np.any(valid_et):
                loss_et = float(np.mean((out.et[valid_et] - et_target[valid_et]) ** 2)) / et_var
            reg = self.l2_reg * float(np.sum(params[self.n_phys:] ** 2))
            return loss_q + et_weight * loss_et + reg

        res = minimize(loss_fn, x0=p0, method="L-BFGS-B", options={"maxiter": maxiter})
        self.params_ = res.x
        return res

    def run_counterfactuals(
        self,
        precip: np.ndarray,
        pet: np.ndarray,
        vpd: np.ndarray,
        vpd_climatology: np.ndarray,
        pet_climatology: np.ndarray,
    ) -> Dict[str, SimulationOutput]:
        return {
            "factual": self.simulate(precip, pet, vpd),
            "fixed_vpd": self.simulate(precip, pet, vpd_climatology),
            "fixed_pet_and_vpd": self.simulate(precip, pet_climatology, vpd_climatology),
        }
