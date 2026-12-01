"""
CAMELS-GB Benchmark Catchment Screener & Loader (Coxon et al., ESSD 2020).
Loads exact UK hydrological-year records (1985-10-01 to 2015-09-30, HY1986-HY2015)
including temperature and windspeed for thermodynamically coupled Penman-Monteith counterfactuals.
"""
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict
import csv
import numpy as np

from .physics import compute_vpd_from_specific_humidity_kpa


@dataclass
class CamelsGBCatchment:
    gauge_id: str
    gauge_name: str
    aridity: float
    p_mean: float
    pet_mean: float
    elev_mean: float
    area_km2: float
    dom_land_cover: str
    dates: np.ndarray
    hydro_years: np.ndarray  # UK hydrological year (Oct 1 - Sep 30), e.g., 1985-10-01 -> HY 1986
    precip: np.ndarray
    pet: np.ndarray
    temperature: np.ndarray
    windspeed: np.ndarray
    vpd: np.ndarray
    streamflow: np.ndarray


def _read_attr_csv(path: Path) -> Dict[str, Dict[str, str]]:
    out = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            out[row["gauge_id"].strip()] = row
    return out


def screen_benchmark_catchments(
    camels_data_dir: str,
    n_stratified: int = 500,
    max_snow_frac: float = 0.05,
    max_urban_perc: float = 5.0,
) -> List[Dict[str, object]]:
    root = Path(camels_data_dir)
    clim = _read_attr_csv(root / "CAMELS_GB_climatic_attributes.csv")
    hum = _read_attr_csv(root / "CAMELS_GB_humaninfluence_attributes.csv")
    topo = _read_attr_csv(root / "CAMELS_GB_topographic_attributes.csv")
    lc = _read_attr_csv(root / "CAMELS_GB_landcover_attributes.csv")
    hyd = _read_attr_csv(root / "CAMELS_GB_hydrologic_attributes.csv")

    candidates = []
    for gid, hrow in hum.items():
        if hrow.get("benchmark_catch", "").strip() != "Y":
            continue
        try:
            n_res = float(hrow.get("num_reservoir", "0") or 0)
            aridity = float(clim[gid]["aridity"])
            frac_snow = float(clim[gid]["frac_snow"])
            urban = float(lc[gid]["urban_perc"])
            elev = float(topo[gid]["elev_mean"])
            area = float(topo[gid]["area"])
            rr = float(hyd[gid]["runoff_ratio"])
        except (KeyError, ValueError):
            continue
        if n_res > 0 or frac_snow > max_snow_frac or urban > max_urban_perc:
            continue
        if not (0.05 < rr < 0.98):
            continue
        ts_path = root / "timeseries" / f"CAMELS_GB_hydromet_timeseries_{gid}_19701001-20150930.csv"
        if not ts_path.exists():
            continue
        candidates.append({
            "gauge_id": gid,
            "gauge_name": topo[gid].get("gauge_name", gid),
            "aridity": aridity,
            "p_mean": float(clim[gid]["p_mean"]),
            "pet_mean": float(clim[gid]["pet_mean"]),
            "elev_mean": elev,
            "area_km2": area,
            "runoff_ratio": rr,
            "dom_land_cover": lc[gid].get("dom_land_cover", "Unknown"),
            "ts_path": str(ts_path),
        })

    candidates.sort(key=lambda d: d["aridity"])
    if len(candidates) <= n_stratified:
        return candidates
    idx = np.linspace(0, len(candidates) - 1, n_stratified, dtype=int)
    return [candidates[i] for i in idx]


def load_camels_gb_catchment(meta: Dict[str, object], start_date: str = "1985-10-01") -> CamelsGBCatchment:
    dates, hy_l, p_l, pet_l, t_l, qh_l, w_l, q_l = [], [], [], [], [], [], [], []
    with open(meta["ts_path"], "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            d = row["date"]
            if d < start_date:
                continue
            yr = int(d[:4])
            mo = int(d[5:7])
            hy = yr + 1 if mo >= 10 else yr
            dates.append(d)
            hy_l.append(hy)
            p_l.append(float(row["precipitation"]))
            pet_l.append(float(row["pet"]))
            t_l.append(float(row["temperature"]))
            qh_l.append(float(row["humidity"]))
            w_l.append(float(row["windspeed"]))
            qv = row["discharge_spec"]
            q_l.append(float(qv) if qv not in ("", "NaN", "nan") else np.nan)

    t_arr = np.array(t_l, dtype=np.float64)
    qh_arr = np.array(qh_l, dtype=np.float64)
    vpd_arr = compute_vpd_from_specific_humidity_kpa(t_arr, qh_arr, elev_m=float(meta["elev_mean"]))

    return CamelsGBCatchment(
        gauge_id=str(meta["gauge_id"]),
        gauge_name=str(meta["gauge_name"]),
        aridity=float(meta["aridity"]),
        p_mean=float(meta["p_mean"]),
        pet_mean=float(meta["pet_mean"]),
        elev_mean=float(meta["elev_mean"]),
        area_km2=float(meta["area_km2"]),
        dom_land_cover=str(meta["dom_land_cover"]),
        dates=np.array(dates),
        hydro_years=np.array(hy_l, dtype=int),
        precip=np.maximum(0.0, np.array(p_l, dtype=np.float64)),
        pet=np.maximum(0.0, np.array(pet_l, dtype=np.float64)),
        temperature=t_arr,
        windspeed=np.maximum(0.1, np.array(w_l, dtype=np.float64)),
        vpd=vpd_arr,
        streamflow=np.array(q_l, dtype=np.float64),
    )
