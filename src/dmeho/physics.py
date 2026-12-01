"""
Physical constants and exact thermodynamic/conservation utilities for DMEHO.
All forcing inputs must be basin-area-weighted daily time series (CAMELS-GB / Caravan-MultiMet).
"""
import numpy as np


def saturation_vapor_pressure_kpa(temp_c: np.ndarray) -> np.ndarray:
    """
    Magnus-Tetens saturation vapor pressure e_s(T) in kPa (FAO-56 Eq. 11).
    temp_c: daily mean 2m air temperature in degrees Celsius.
    """
    temp_c = np.asarray(temp_c, dtype=np.float64)
    return 0.6108 * np.exp((17.27 * temp_c) / (temp_c + 237.3))


def barometric_pressure_kpa(elev_m: float = 0.0) -> float:
    """Standard atmosphere barometric pressure (kPa) at catchment mean elevation (m)."""
    return float(101.325 * ((1.0 - 2.25577e-5 * float(elev_m)) ** 5.25588))


def compute_vpd_kpa(temp_c: np.ndarray, dewpoint_c: np.ndarray) -> np.ndarray:
    """
    Compute exact daily Vapor Pressure Deficit (VPD, kPa) from basin-averaged
    2m air temperature and 2m dewpoint temperature (Caravan / ERA5-Land).
    """
    es = saturation_vapor_pressure_kpa(temp_c)
    ea = saturation_vapor_pressure_kpa(dewpoint_c)
    return np.maximum(0.0, es - ea)


def compute_vpd_from_specific_humidity_kpa(
    temp_c: np.ndarray,
    specific_humidity_g_kg: np.ndarray,
    elev_m: float = 0.0,
) -> np.ndarray:
    """
    Compute exact daily VPD (kPa) from 2m air temperature (C) and specific
    humidity q (g/kg, CAMELS-GB / CHESS-met standard) using elevation-corrected
    barometric pressure:
        e_a = (q_kg * P_atm) / (0.622 + 0.378 * q_kg),   VPD = max(0, e_s(T) - e_a).
    """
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
    """
    Exact catchment water mass-balance closure error (mm):
        residual = |sum(P - ET - Q) - (S_end - S_start)|.
    """
    flux_net = float(np.sum(precip) - np.sum(et) - np.sum(runoff))
    delta_s = float(storage_end - storage_start)
    return abs(flux_net - delta_s)
