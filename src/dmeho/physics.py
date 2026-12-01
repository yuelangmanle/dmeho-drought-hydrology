"""
Physical constants and exact thermodynamic/conservation utilities for DMEHO.
All forcing inputs must be basin-area-weighted daily time series (e.g., Caravan-MultiMet).
"""
import numpy as np


def saturation_vapor_pressure_kpa(temp_c: np.ndarray) -> np.ndarray:
    """
    Magnus-Tetens saturation vapor pressure e_s(T) in kPa (FAO-56 Eq. 11).
    temp_c: daily mean 2m air temperature in degrees Celsius.
    """
    temp_c = np.asarray(temp_c, dtype=np.float64)
    return 0.6108 * np.exp((17.27 * temp_c) / (temp_c + 237.3))


def compute_vpd_kpa(temp_c: np.ndarray, dewpoint_c: np.ndarray) -> np.ndarray:
    """
    Compute exact daily Vapor Pressure Deficit (VPD, kPa) from basin-averaged
    2m air temperature and 2m dewpoint temperature:
        VPD = max(0, e_s(T_2m) - e_s(T_dew)).
    Strictly avoids any shared-precipitation mathematical coupling.
    """
    es = saturation_vapor_pressure_kpa(temp_c)
    ea = saturation_vapor_pressure_kpa(dewpoint_c)
    return np.maximum(0.0, es - ea)


def compute_water_balance_residual(
    precip: np.ndarray,
    et: np.ndarray,
    runoff: np.ndarray,
    storage_start: float,
    storage_end: float,
) -> float:
    """
    Exact catchment water mass-balance closure error (mm):
        residual = |sum(P - ET - Q) - (S_end - S_start)|.
    Gate 2 requires residual < 1e-5 mm over multi-decadal daily simulations.
    """
    flux_net = float(np.sum(precip) - np.sum(et) - np.sum(runoff))
    delta_s = float(storage_end - storage_start)
    return abs(flux_net - delta_s)
