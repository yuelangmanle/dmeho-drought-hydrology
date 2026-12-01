"""
Differentiable Monotone Eco-Hydraulic Stress Operator f_theta(S_rel, VPD).

Guarantees physical monotonicity structurally everywhere in the domain:
  - df / d(S_rel) >= 0  (higher root-zone moisture never reduces ET efficiency)
  - df / d(VPD)   <= 0  (higher atmospheric aridity never increases stomatal conductance)
  - f in (0, 1)         (strictly bounded physical transpiration efficiency)

Also provides exact analytical partial derivatives for diagnosing whether soil
moisture depletion or atmospheric VPD dominates drought suppression.
"""
from dataclasses import dataclass
import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-z))


def _softplus(z: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(z))) + np.maximum(z, 0.0)


@dataclass
class MonotoneEcoHydraulicOperator:
    """
    Single-hidden-layer sign-constrained monotone neural operator:
        h_k = tanh( softplus(a_s,k) * S_rel - softplus(a_v,k) * VPD + b_1,k )
        f   = sigmoid( sum_k softplus(w_2,k) * h_k + b_2 )
    """
    hidden_dim: int = 8

    @property
    def n_params(self) -> int:
        return 4 * self.hidden_dim + 1

    def unpack(self, theta: np.ndarray):
        H = self.hidden_dim
        ws = _softplus(theta[0:H])          # strictly > 0
        wv = -_softplus(theta[H:2 * H])     # strictly < 0
        b1 = theta[2 * H:3 * H]
        w2 = _softplus(theta[3 * H:4 * H])  # strictly > 0
        b2 = theta[4 * H]
        return ws, wv, b1, w2, b2

    def evaluate(self, s_rel: np.ndarray, vpd: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Evaluate f_theta(s_rel, vpd) for scalar or 1D/2D array inputs."""
        ws, wv, b1, w2, b2 = self.unpack(theta)
        s_arr = np.asarray(s_rel, dtype=np.float64)[..., None]
        v_arr = np.asarray(vpd, dtype=np.float64)[..., None]
        h = np.tanh(s_arr * ws + v_arr * wv + b1)
        logit = np.sum(h * w2, axis=-1) + b2
        return _sigmoid(logit)

    def sensitivities(self, s_rel: np.ndarray, vpd: np.ndarray, theta: np.ndarray):
        """
        Exact analytical partial derivatives (df/dS_rel, df/dVPD) for mechanism
        attribution across aridity gradients.
        """
        ws, wv, b1, w2, b2 = self.unpack(theta)
        s_arr = np.asarray(s_rel, dtype=np.float64)[..., None]
        v_arr = np.asarray(vpd, dtype=np.float64)[..., None]
        h = np.tanh(s_arr * ws + v_arr * wv + b1)
        sech2 = 1.0 - h ** 2
        logit = np.sum(h * w2, axis=-1) + b2
        f = _sigmoid(logit)
        df_dlogit = f * (1.0 - f)
        df_ds = df_dlogit * np.sum(w2 * sech2 * ws, axis=-1)
        df_dv = df_dlogit * np.sum(w2 * sech2 * wv, axis=-1)
        return df_ds, df_dv

    def vpd_dominance_index(
        self,
        s_rel: np.ndarray,
        vpd: np.ndarray,
        theta: np.ndarray,
        sigma_s: float = 0.2,
        sigma_v: float = 0.5,
    ) -> np.ndarray:
        """
        Dimensionless VPD-vs-Soil-Moisture Dominance Index in [0, 1]:
            D_vpd = |df/dVPD * sigma_v| / (|df/dVPD * sigma_v| + |df/dS * sigma_s|).
        """
        df_ds, df_dv = self.sensitivities(s_rel, vpd, theta)
        num = np.abs(df_dv) * sigma_v
        den = num + np.abs(df_ds) * sigma_s + 1e-12
        return num / den
