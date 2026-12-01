"""
Evaluation metrics aligned with Climate Research (Willmott & Matsuura MAE tradition)
and top-tier hydrology standards (KGE decomposition, NSE, RMSE, bias).
"""
from typing import Dict, Tuple
import numpy as np


def kge_components(obs: np.ndarray, sim: np.ndarray) -> Tuple[float, float, float, float]:
    obs = np.asarray(obs, dtype=np.float64)
    sim = np.asarray(sim, dtype=np.float64)
    mask = np.isfinite(obs) & np.isfinite(sim)
    o, s = obs[mask], sim[mask]
    r = float(np.corrcoef(o, s)[0, 1])
    alpha = float(np.std(s) / (np.std(o) + 1e-12))
    beta = float(np.mean(s) / (np.mean(o) + 1e-12))
    kge = float(1.0 - np.sqrt((r - 1.0) ** 2 + (alpha - 1.0) ** 2 + (beta - 1.0) ** 2))
    return kge, r, alpha, beta


def evaluate_predictions(obs: np.ndarray, sim: np.ndarray) -> Dict[str, float]:
    obs = np.asarray(obs, dtype=np.float64)
    sim = np.asarray(sim, dtype=np.float64)
    mask = np.isfinite(obs) & np.isfinite(sim)
    o, s = obs[mask], sim[mask]
    kge, r, alpha, beta = kge_components(o, s)
    nse = float(1.0 - np.sum((s - o) ** 2) / (np.sum((o - np.mean(o)) ** 2) + 1e-12))
    mae = float(np.mean(np.abs(s - o)))
    rmse = float(np.sqrt(np.mean((s - o) ** 2)))
    return {
        "KGE": kge,
        "KGE_r": r,
        "KGE_alpha": alpha,
        "KGE_beta": beta,
        "NSE": nse,
        "MAE": mae,
        "RMSE": rmse,
    }
