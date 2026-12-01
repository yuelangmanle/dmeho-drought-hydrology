"""
Physical constants and exact thermodynamic/conservation utilities for DMEHO.
Includes FAO-56 Penman-Monteith VPD aerodynamic sensitivity for thermodynamically
coupled counterfactual decomposition (Demand Amplification vs Stomatal Closure).
"""
import numpy as np


def saturation_vapor_pressure_kpa(temp_c: np.ndarray) -> np.ndarray:
    """Magnus-Tetens saturation vapor pressure e_s(T) in kPa (FAO-56 Eq. 11)."""
    temp_c = np.asarray(temp_c, dtype=np.float64)
    return 0.6108 * np.exp((17.27 * temp_c) / (temp_c + 237.3))


def slope_svp_curve_kpa_per_c(temp_c: np.ndarray) -> np.ndarray:
    """Slope of saturation vapor pressure curve Delta(T) in kPa/C (FAO-56 Eq. 13)."""
    temp_c = np.asarray(temp_c, dtype=np.float64)
    es = saturation_vapor_pressure_kpa(temp_c)
    return 4098.0 * es / ((temp_c + 237.3) ** 2)


def barometric_pressure_kpa(elev_m: float = 0.0) -> float:
    """Standard atmosphere barometric pressure (kPa) at catchment mean elevation (m)."""
    return float(101.325 * ((1.0 - 2.25577e-5 * float(elev_m)) ** 5.25588))


def psychrometric_constant_kpa_per_c(elev_m: float = 0.0) -> float:
    """FAO-56 psychrometric constant gamma(z) in kPa/C (FAO-56 Eq. 8)."""
    return 0.000665 * barometric_pressure_kpa(elev_m)


def penman_monteith_dpet_dvpd(
    temp_c: np.ndarray,
    windspeed_m_s: np.ndarray,
    elev_m: float = 0.0,
) -> np.ndarray:
    """
    Exact FAO-56 Penman-Monteith aerodynamic sensitivity d(PET)/d(VPD) [mm day^-1 kPa^-1]:
        d(PET)/d(VPD) = [gamma * (900 / (T + 273)) * u2] / [Delta(T) + gamma * (1 + 0.34 * u2)].
    Used to construct thermodynamically coupled counterfactual PET when VPD is held at climatology.
    """
    t = np.asarray(temp_c, dtype=np.float64)
    u2 = np.maximum(0.1, np.asarray(windspeed_m_s, dtype=np.float64))
    delta = slope_svp_curve_kpa_per_c(t)
    gamma = psychrometric_constant_kpa_per_c(elev_m)
    num = gamma * (900.0 / (t + 273.0)) * u2
    den = delta + gamma * (1.0 + 0.34 * u2)
    return num / den


def compute_vpd_kpa(temp_c: np.ndarray, dewpoint_c: np.ndarray) -> np.ndarray:
    es = saturation_vapor_pressure_kpa(temp_c)
    ea = saturation_vapor_pressure_kpa(dewpoint_c)
    return np.maximum(0.0, es - ea)


def compute_vpd_from_specific_humidity_kpa(
    temp_c: np.ndarray,
    specific_humidity_g_kg: np.ndarray,
    elev_m: float = 0.0,
) -> np.ndarray:
    q_kg = np.maximum(0.0, np.asarray(specific_humidity_g_kg, dtype=np.float64) * 1e-3)
    p_kpa = barometric_pressure_kpa(elev_m)
    ea = (q_kg * p_kpa) / (0.622 + 0.378 * q_kg)
    es = saturation_vapor_pressure_kpa(temp_c)
    return np.maximum(0.0, es - ea)


def compute_water_balance_residual(
    precip: np.ndarray,
    et: np.ndarray,
    runoff: np.ndarray,
    storage_start: float,
    storage_end: float,
) -> float:
    flux_net = float(np.sum(precip) - np.sum(et) - np.sum(runoff))
    delta_s = float(storage_end - storage_start)
    return abs(flux_net - delta_s)
