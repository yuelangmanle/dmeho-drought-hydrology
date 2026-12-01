"""
Caravan / Caravan-MultiMet & Independent Benchmark (GLEAM v4 / FLUXNET) Data Pipeline.
"""
from dataclasses import dataclass
from typing import Dict, Tuple
import csv
import numpy as np

from .physics import compute_vpd_kpa


CARAVAN_REQUIRED_COLUMNS = {
    "date": "date",
    "precip": "total_precipitation_sum",
    "pet_fao": "potential_evaporation_FAO_PENMAN_MONTEITH",
    "pet_fallback": "potential_evaporation_sum",
    "t2m": "temperature_2m_mean",
    "td2m": "dewpoint_temperature_2m_mean",
    "streamflow": "streamflow",
}


@dataclass
class CatchmentRecord:
    gauge_id: str
    dates: np.ndarray
    years: np.ndarray
    precip: np.ndarray
    pet: np.ndarray
    vpd: np.ndarray
    streamflow: np.ndarray
    et_gleam: np.ndarray
    precip_alt: np.ndarray


def load_caravan_csv(filepath: str, gauge_id: str) -> CatchmentRecord:
    dates, p_list, pet_list, t_list, td_list, q_list = [], [], [], [], [], []
    et_g_list, p_alt_list = [], []

    with open(filepath, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fields = set(reader.fieldnames or [])
        pet_col = (
            CARAVAN_REQUIRED_COLUMNS["pet_fao"]
            if CARAVAN_REQUIRED_COLUMNS["pet_fao"] in fields
            else CARAVAN_REQUIRED_COLUMNS["pet_fallback"]
        )
        for row in reader:
            dates.append(row["date"])
            p_list.append(float(row[CARAVAN_REQUIRED_COLUMNS["precip"]]))
            pet_list.append(float(row[pet_col]))
            t_list.append(float(row[CARAVAN_REQUIRED_COLUMNS["t2m"]]))
            td_list.append(float(row[CARAVAN_REQUIRED_COLUMNS["td2m"]]))
            q_val = row.get(CARAVAN_REQUIRED_COLUMNS["streamflow"], "")
            q_list.append(float(q_val) if q_val not in ("", "nan", "NaN") else np.nan)

            eg = row.get("gleam_et", "")
            et_g_list.append(float(eg) if eg not in ("", "nan", "NaN") else np.nan)
            pa = row.get("chirps_precip", "")
            p_alt_list.append(float(pa) if pa not in ("", "nan", "NaN") else np.nan)

    dates_arr = np.array(dates)
    years_arr = np.array([int(d[:4]) for d in dates], dtype=int)
    t_arr = np.array(t_list, dtype=np.float64)
    td_arr = np.array(td_list, dtype=np.float64)
    vpd_arr = compute_vpd_kpa(t_arr, td_arr)

    return CatchmentRecord(
        gauge_id=gauge_id,
        dates=dates_arr,
        years=years_arr,
        precip=np.array(p_list, dtype=np.float64),
        pet=np.maximum(0.0, np.array(pet_list, dtype=np.float64)),
        vpd=vpd_arr,
        streamflow=np.array(q_list, dtype=np.float64),
        et_gleam=np.array(et_g_list, dtype=np.float64),
        precip_alt=np.array(p_alt_list, dtype=np.float64),
    )


def build_ood_warm_dry_split(
    years: np.ndarray,
    vpd: np.ndarray,
    precip: np.ndarray,
    n_holdout_years: int = 5,
    warmup_years: int = 1,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    unique_years = np.unique(years)
    eligible_years = unique_years[warmup_years:]
    ann_vpd = np.array([np.nanmean(vpd[years == y]) for y in eligible_years])
    ann_p = np.array([np.nanmean(precip[years == y]) for y in eligible_years])

    z_vpd = (ann_vpd - np.mean(ann_vpd)) / (np.std(ann_vpd) + 1e-8)
    z_p = (ann_p - np.mean(ann_p)) / (np.std(ann_p) + 1e-8)
    compound_score = z_vpd - z_p

    top_idx = np.argsort(compound_score)[-n_holdout_years:]
    ood_years = set(int(eligible_years[i]) for i in top_idx)
    warmup_set = set(int(y) for y in unique_years[:warmup_years])

    ood_mask = np.isin(years, list(ood_years))
    train_mask = (~ood_mask) & (~np.isin(years, list(warmup_set)))
    return train_mask, ood_mask, {
        "warmup_years": sorted(warmup_set),
        "ood_warm_dry_years": sorted(ood_years),
        "n_train_days": int(np.sum(train_mask)),
        "n_ood_days": int(np.sum(ood_mask)),
    }
