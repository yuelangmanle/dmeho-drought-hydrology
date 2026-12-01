"""
Differentiable Eco-Hydraulic Stress Operators f_theta(S_rel, VPD):
  1. MonotoneEcoHydraulicOperator (DMEHO): structurally enforces
       df/dS_rel >= 0  and  df/dVPD <= 0  everywhere.
  2. UnconstrainedEcoHydraulicOperator (Ablation): identical capacity without
       monotonicity sign constraints, used to test whether unconstrained hybrids
       invert physical gradients under OOD warming.

Includes exact analytical first-order sensitivities (df/dS, df/dVPD),
second-order compound cross-sensitivity (d^2 f / (dS dVPD)), and parameter
gradients (df/dtheta) for exact discrete-adjoint backpropagation.
"""
from dataclasses import dataclass
import numpy as np


def _sigmoid(z):
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def _softplus(z):
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)


@dataclass
class MonotoneEcoHydraulicOperator:
    hidden_dim: int = 8
    monotone: bool = True

    @property
    def n_params(self) -> int:
        return 4 * self.hidden_dim + 1

    def unpack(self, theta: np.ndarray):
        H = self.hidden_dim
        a_s = theta[0:H]
        a_v = theta[H:2 * H]
        b1 = theta[2 * H:3 * H]
        c2 = theta[3 * H:4 * H]
        b2 = theta[4 * H]
        if self.monotone:
            ws = _softplus(a_s)       # > 0
            wv = -_softplus(a_v)      # < 0
            w2 = _softplus(c2)        # > 0
        else:
            ws = a_s
            wv = a_v
            w2 = c2
        return ws, wv, b1, w2, b2

    def evaluate(self, s_rel: np.ndarray, vpd: np.ndarray, theta: np.ndarray) -> np.ndarray:
        ws, wv, b1, w2, b2 = self.unpack(theta)
        s_arr = np.asarray(s_rel, dtype=np.float64)[..., None]
        v_arr = np.asarray(vpd, dtype=np.float64)[..., None]
        h = np.tanh(s_arr * ws + v_arr * wv + b1)
        logit = np.sum(h * w2, axis=-1) + b2
        return _sigmoid(logit)

    def eval_with_grads_scalar(self, s_rel: float, vpd: float, theta: np.ndarray):
        """
        Fast scalar forward + exact partial derivatives (f, df/ds_rel, df/dtheta)
        used inside the exact discrete-adjoint backward pass.
        """
        H = self.hidden_dim
        a_s = theta[0:H]
        a_v = theta[H:2 * H]
        b1 = theta[2 * H:3 * H]
        c2 = theta[3 * H:4 * H]
        b2 = theta[4 * H]

        if self.monotone:
            ws = _softplus(a_s)
            wv = -_softplus(a_v)
            w2 = _softplus(c2)
            dws_das = _sigmoid(a_s)
            dwv_dav = -_sigmoid(a_v)
            dw2_dc2 = _sigmoid(c2)
        else:
            ws, wv, w2 = a_s, a_v, c2
            dws_das = np.ones(H)
            dwv_dav = np.ones(H)
            dw2_dc2 = np.ones(H)

        z1 = s_rel * ws + vpd * wv + b1
        h = np.tanh(z1)
        sech2 = 1.0 - h * h
        logit = float(np.dot(h, w2) + b2)
        f = float(_sigmoid(logit))
        df_dlogit = f * (1.0 - f)

        df_ds = df_dlogit * float(np.dot(w2 * sech2, ws))

        grad_theta = np.empty_like(theta)
        common = df_dlogit * w2 * sech2
        grad_theta[0:H] = common * s_rel * dws_das
        grad_theta[H:2 * H] = common * vpd * dwv_dav
        grad_theta[2 * H:3 * H] = common
        grad_theta[3 * H:4 * H] = df_dlogit * h * dw2_dc2
        grad_theta[4 * H] = df_dlogit
        return f, df_ds, grad_theta

    def sensitivities(self, s_rel: np.ndarray, vpd: np.ndarray, theta: np.ndarray):
        """Exact analytical first-order partial derivatives (df/dS_rel, df/dVPD)."""
        ws, wv, b1, w2, b2 = self.unpack(theta)
        s_arr = np.asarray(s_rel, dtype=np.float64)[..., None]
        v_arr = np.asarray(vpd, dtype=np.float64)[..., None]
        h = np.tanh(s_arr * ws + v_arr * wv + b1)
        sech2 = 1.0 - h * h
        logit = np.sum(h * w2, axis=-1) + b2
        f = _sigmoid(logit)
        df_dlogit = f * (1.0 - f)
        df_ds = df_dlogit * np.sum(w2 * sech2 * ws, axis=-1)
        df_dv = df_dlogit * np.sum(w2 * sech2 * wv, axis=-1)
        return df_ds, df_dv

    def cross_sensitivity(self, s_rel: np.ndarray, vpd: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """
        Exact analytical second-order compound interaction curvature:
            d^2 f / (dS_rel dVPD).
        Quantifies whether root-zone soil drying amplifies or dampens stomatal
        sensitivity to atmospheric VPD.
        """
        ws, wv, b1, w2, b2 = self.unpack(theta)
        s_arr = np.asarray(s_rel, dtype=np.float64)[..., None]
        v_arr = np.asarray(vpd, dtype=np.float64)[..., None]
        h = np.tanh(s_arr * ws + v_arr * wv + b1)
        sech2 = 1.0 - h * h
        logit = np.sum(h * w2, axis=-1) + b2
        f = _sigmoid(logit)

        # g_s = d(logit)/dS, g_v = d(logit)/dV, g_sv = d^2(logit)/(dS dV)
        g_s = np.sum(w2 * sech2 * ws, axis=-1)
        g_v = np.sum(w2 * sech2 * wv, axis=-1)
        g_sv = np.sum(w2 * (-2.0 * h * sech2) * ws * wv, axis=-1)

        f1 = f * (1.0 - f)
        f2 = f1 * (1.0 - 2.0 * f)
        return f2 * g_s * g_v + f1 * g_sv

    def vpd_dominance_index(
        self,
        s_rel: np.ndarray,
        vpd: np.ndarray,
        theta: np.ndarray,
        sigma_s: float = 0.2,
        sigma_v: float = 0.5,
    ) -> np.ndarray:
        df_ds, df_dv = self.sensitivities(s_rel, vpd, theta)
        num = np.abs(df_dv) * sigma_v
        den = num + np.abs(df_ds) * sigma_s + 1e-12
        return num / den
