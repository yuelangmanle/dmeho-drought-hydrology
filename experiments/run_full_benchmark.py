"""
Phase 4B Full Large-Sample Benchmark & Counterfactual Attribution Suite
across 40 Near-Natural UK Benchmark Network Catchments (CAMELS-GB, 1985-2015).

Sampling design:
  - All 21 water-limited / transitional dry benchmark catchments (AI >= 0.70)
  - 19 evenly stratified humid-to-transitional benchmark catchments (AI in [0.12, 0.69])
  Total: 40 near-natural catchments (benchmark_catch=='Y', zero reservoirs, <5% urban, <5% snow).

Outputs:
  1. results/full_40_benchmark_results.csv  (per-catchment OOD metrics, ablation, counterfactuals)
  2. results/full_40_statistical_summary.json (Wilcoxon p-values, regime breakdowns)
  3. results/representative_surfaces.npz (2D learned stress surfaces for Unconstrained vs DMEHO)
"""
import csv
import json
import sys
import time
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dmeho.camels_gb import screen_benchmark_catchments, load_camels_gb_catchment
from dmeho.data import build_ood_warm_dry_split
from dmeho.model import DifferentiableEcoHydroModel
from dmeho.baselines import ParametricEcoHydroBaseline, BlackBoxMLBaseline
from dmeho.metrics import evaluate_predictions

CAMELS_GB_DIR = "/Users/yueliangmanle/Desktop/论文10.19/data/camels_gb/data"


def monotonicity_violation_rate(model: DifferentiableEcoHydroModel, s_rel: np.ndarray, vpd: np.ndarray) -> float:
    theta = model.params_[model.n_phys:]
    df_ds, df_dv = model.operator.sensitivities(s_rel, vpd, theta)
    return float(np.mean((df_ds < -1e-9) | (df_dv > 1e-9)) * 100.0)


def day_of_year_climatology(arr: np.ndarray, dates: np.ndarray, train_mask: np.ndarray) -> np.ndarray:
    """Compute historical daily seasonal climatology from training years only."""
    doy = np.array([int(d[5:7]) * 31 + int(d[8:10]) for d in dates])
    clim = np.copy(arr)
    for key in np.unique(doy):
        m_tr = (doy == key) & train_mask
        if np.any(m_tr):
            clim[doy == key] = float(np.nanmean(arr[m_tr]))
    return clim


def select_40_stratified(all_metas):
    dry = [m for m in all_metas if m["aridity"] >= 0.70]
    wet_trans = [m for m in all_metas if m["aridity"] < 0.70]
    idx = np.linspace(0, len(wet_trans) - 1, 19, dtype=int)
    selected = [wet_trans[i] for i in idx] + dry
    selected.sort(key=lambda d: d["aridity"])
    return selected


def main():
    t0 = time.time()
    all_metas = screen_benchmark_catchments(CAMELS_GB_DIR, n_stratified=500)
    metas = select_40_stratified(all_metas)
    print(f"Selected {len(metas)} near-natural benchmark catchments (AI [{metas[0]['aridity']:.2f}, {metas[-1]['aridity']:.2f}], dry AI>=0.70: {sum(m['aridity']>=0.70 for m in metas)})", flush=True)

    rows = []
    surface_store = {}
    s_grid_1d = np.linspace(0.02, 0.98, 50)
    v_grid_1d = np.linspace(0.05, 2.50, 50)
    S_mesh, V_mesh = np.meshgrid(s_grid_1d, v_grid_1d)

    for idx, meta in enumerate(metas, 1):
        c = load_camels_gb_catchment(meta)
        keep = c.years >= 1985
        dates = c.dates[keep]
        years = c.years[keep]
        precip = c.precip[keep]
        pet = c.pet[keep]
        vpd = c.vpd[keep]
        q_obs = c.streamflow[keep]

        tr_mask, ood_mask, split_info = build_ood_warm_dry_split(
            years, vpd, precip, n_holdout_years=5, warmup_years=1
        )
        if np.sum(np.isfinite(q_obs[ood_mask])) < 365 * 3:
            continue

        # Fit all 5 models strictly on training years
        m_soil = ParametricEcoHydroBaseline(mode="soil_only")
        m_soil.fit(precip, pet, vpd, q_obs, valid_q_mask=tr_mask, maxiter=50)
        out_soil = m_soil.simulate(precip, pet, vpd)

        m_jarv = ParametricEcoHydroBaseline(mode="jarvis")
        m_jarv.fit(precip, pet, vpd, q_obs, valid_q_mask=tr_mask, maxiter=50)
        out_jarv = m_jarv.simulate(precip, pet, vpd)

        m_ml = BlackBoxMLBaseline(alpha=15.0)
        m_ml.fit(precip, pet, vpd, q_obs, valid_q_mask=tr_mask)
        q_ml = m_ml.predict(precip, pet, vpd)

        m_unc = DifferentiableEcoHydroModel(hidden_dim=6, monotone=False, l2_reg=1e-4)
        m_unc.fit(precip, pet, vpd, q_obs, valid_q_mask=tr_mask, maxiter=60, seed=42)
        out_unc = m_unc.simulate(precip, pet, vpd)

        m_dmeho = DifferentiableEcoHydroModel(hidden_dim=6, monotone=True, l2_reg=1e-4)
        m_dmeho.fit(precip, pet, vpd, q_obs, valid_q_mask=tr_mask, maxiter=60, seed=42)
        out_dmeho = m_dmeho.simulate(precip, pet, vpd)

        # Evaluate on full OOD warm-dry years
        ev_soil = evaluate_predictions(q_obs[ood_mask], out_soil.q_total[ood_mask])
        ev_jarv = evaluate_predictions(q_obs[ood_mask], out_jarv.q_total[ood_mask])
        ev_ml = evaluate_predictions(q_obs[ood_mask], q_ml[ood_mask])
        ev_unc = evaluate_predictions(q_obs[ood_mask], out_unc.q_total[ood_mask])
        ev_dmeho = evaluate_predictions(q_obs[ood_mask], out_dmeho.q_total[ood_mask])

        # Evaluate specifically on high-VPD drought days (top 25% VPD within OOD years)
        vpd_q75 = float(np.percentile(vpd[ood_mask], 75))
        hi_vpd_mask = ood_mask & (vpd >= vpd_q75)
        mae_hv_soil = evaluate_predictions(q_obs[hi_vpd_mask], out_soil.q_total[hi_vpd_mask])["MAE"]
        mae_hv_dmeho = evaluate_predictions(q_obs[hi_vpd_mask], out_dmeho.q_total[hi_vpd_mask])["MAE"]

        # Monotonicity violation & mechanism extraction
        s_max_d = float(np.exp(m_dmeho.params_[0]))
        s_rel_ood_d = np.clip(out_dmeho.s_root[:-1][ood_mask] / s_max_d, 0.0, 1.0)
        s_max_u = float(np.exp(m_unc.params_[0]))
        s_rel_ood_u = np.clip(out_unc.s_root[:-1][ood_mask] / s_max_u, 0.0, 1.0)

        viol_unc = monotonicity_violation_rate(m_unc, s_rel_ood_u, vpd[ood_mask])
        viol_dmeho = monotonicity_violation_rate(m_dmeho, s_rel_ood_d, vpd[ood_mask])

        theta_d = m_dmeho.params_[m_dmeho.n_phys:]
        d_vpd = float(np.mean(m_dmeho.operator.vpd_dominance_index(
            s_rel_ood_d, vpd[ood_mask], theta_d,
            sigma_s=float(np.std(s_rel_ood_d) + 1e-6),
            sigma_v=float(np.std(vpd[ood_mask]) + 1e-6),
        )))
        cross_curv = float(np.mean(m_dmeho.operator.cross_sensitivity(s_rel_ood_d, vpd[ood_mask], theta_d)))

        # Counterfactual VPD attribution on OOD warm-dry years
        vpd_clim = day_of_year_climatology(vpd, dates, tr_mask)
        pet_clim = day_of_year_climatology(pet, dates, tr_mask)
        cf = m_dmeho.run_counterfactuals(precip, pet, vpd, vpd_clim, pet_clim)
        n_ood_yr = len(split_info["ood_warm_dry_years"])
        et_fact_yr = float(np.sum(cf["factual"].et[ood_mask]) / n_ood_yr)
        et_fixv_yr = float(np.sum(cf["fixed_vpd"].et[ood_mask]) / n_ood_yr)
        q_fact_yr = float(np.sum(cf["factual"].q_total[ood_mask]) / n_ood_yr)
        q_fixv_yr = float(np.sum(cf["fixed_vpd"].q_total[ood_mask]) / n_ood_yr)
        delta_et_vpd_mm = et_fact_yr - et_fixv_yr      # negative = VPD stomatal closure suppresses ET
        delta_q_vpd_mm = q_fact_yr - q_fixv_yr         # positive = VPD closure buffers runoff loss
        delta_et_vpd_pct = 100.0 * delta_et_vpd_mm / (et_fixv_yr + 1e-8)

        # Save 2D surfaces for key representative catchments (humid vs water-limited)
        if c.gauge_id in ("67010", "54034", "34011", "36003"):
            theta_u = m_unc.params_[m_unc.n_phys:]
            surface_store[f"{c.gauge_id}_dmeho"] = m_dmeho.operator.evaluate(S_mesh, V_mesh, theta_d)
            surface_store[f"{c.gauge_id}_unc"] = m_unc.operator.evaluate(S_mesh, V_mesh, theta_u)
            surface_store[f"{c.gauge_id}_curv"] = m_dmeho.operator.cross_sensitivity(S_mesh, V_mesh, theta_d)

        regime = "Humid" if c.aridity < 0.50 else ("Transitional" if c.aridity < 0.70 else "WaterLimited")
        r = {
            "gauge_id": c.gauge_id,
            "gauge_name": c.gauge_name,
            "aridity": round(c.aridity, 3),
            "regime": regime,
            "area_km2": round(c.area_km2, 1),
            "land_cover": c.dom_land_cover,
            "kge_soil": round(ev_soil["KGE"], 4),
            "kge_jarvis": round(ev_jarv["KGE"], 4),
            "kge_ml": round(ev_ml["KGE"], 4),
            "kge_unconstrained": round(ev_unc["KGE"], 4),
            "kge_dmeho": round(ev_dmeho["KGE"], 4),
            "nse_soil": round(ev_soil["NSE"], 4),
            "nse_dmeho": round(ev_dmeho["NSE"], 4),
            "mae_soil": round(ev_soil["MAE"], 4),
            "mae_dmeho": round(ev_dmeho["MAE"], 4),
            "mae_hivpd_soil": round(mae_hv_soil, 4),
            "mae_hivpd_dmeho": round(mae_hv_dmeho, 4),
            "mb_err_dmeho_mm": float(f"{out_dmeho.mass_balance_error_mm:.2e}"),
            "mono_viol_unc_pct": round(viol_unc, 2),
            "mono_viol_dmeho_pct": round(viol_dmeho, 2),
            "vpd_dominance": round(d_vpd, 3),
            "cross_curv": round(cross_curv, 4),
            "delta_et_vpd_mm_yr": round(delta_et_vpd_mm, 2),
            "delta_et_vpd_pct": round(delta_et_vpd_pct, 2),
            "delta_q_vpd_mm_yr": round(delta_q_vpd_mm, 2),
        }
        rows.append(r)
        if idx % 5 == 0 or idx == len(metas) or c.aridity >= 0.70:
            print(
                f"[{idx:2d}/{len(metas)}] {c.gauge_id:>6s} (AI={c.aridity:.2f}, {regime:12s}) | "
                f"KGE Soil:{r['kge_soil']:.3f} Jarv:{r['kge_jarvis']:.3f} ML:{r['kge_ml']:.3f} Unc:{r['kge_unconstrained']:.3f} DMEHO:{r['kge_dmeho']:.3f} | "
                f"Viol(U/D):{viol_unc:5.1f}%/{viol_dmeho:4.1f}% | dET_VPD:{delta_et_vpd_mm:+.1f}mm/yr",
                flush=True,
            )

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    csv_path = out_dir / "full_40_benchmark_results.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    surface_store["S_mesh"] = S_mesh
    surface_store["V_mesh"] = V_mesh
    np.savez(out_dir / "representative_surfaces.npz", **surface_store)

    # Compute rigorous statistical summary (Wilcoxon signed-rank tests + regime stratification)
    def summarize_subset(sub_rows):
        d = np.array([r["kge_dmeho"] for r in sub_rows])
        res = {"n": len(sub_rows)}
        for col in ["kge_soil", "kge_jarvis", "kge_ml", "kge_unconstrained", "kge_dmeho"]:
            arr = np.array([r[col] for r in sub_rows])
            res[col] = {"median": round(float(np.median(arr)), 4), "mean": round(float(np.mean(arr)), 4)}
            if col != "kge_dmeho" and len(sub_rows) >= 6:
                diff = d - arr
                if np.any(diff != 0):
                    stat, pval = wilcoxon(d, arr, alternative="greater")
                    res[f"wilcoxon_dmeho_gt_{col}"] = {"stat": float(stat), "p": float(pval), "win_rate_pct": round(float(np.mean(diff > 0) * 100), 1)}
        res["mono_viol_unc_mean_pct"] = round(float(np.mean([r["mono_viol_unc_pct"] for r in sub_rows])), 2)
        res["mono_viol_dmeho_mean_pct"] = round(float(np.mean([r["mono_viol_dmeho_pct"] for r in sub_rows])), 2)
        res["max_mb_err_dmeho_mm"] = float(np.max([r["mb_err_dmeho_mm"] for r in sub_rows]))
        res["mean_delta_et_vpd_mm_yr"] = round(float(np.mean([r["delta_et_vpd_mm_yr"] for r in sub_rows])), 2)
        res["mean_delta_q_vpd_mm_yr"] = round(float(np.mean([r["delta_q_vpd_mm_yr"] for r in sub_rows])), 2)
        return res

    summary = {
        "all_catchments": summarize_subset(rows),
        "Humid_AI_lt_0.50": summarize_subset([r for r in rows if r["regime"] == "Humid"]),
        "Transitional_0.50_0.70": summarize_subset([r for r in rows if r["regime"] == "Transitional"]),
        "WaterLimited_AI_ge_0.70": summarize_subset([r for r in rows if r["regime"] == "WaterLimited"]),
        "spearman_aridity_vs_delta_kge_soil": {
            "rho": round(float(spearmanr([r["aridity"] for r in rows], [r["kge_dmeho"] - r["kge_soil"] for r in rows]).statistic), 4),
            "p": float(spearmanr([r["aridity"] for r in rows], [r["kge_dmeho"] - r["kge_soil"] for r in rows]).pvalue),
        },
        "runtime_sec": round(time.time() - t0, 1),
    }
    json_path = out_dir / "full_40_statistical_summary.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n=== FULL 40-CATCHMENT STATISTICAL SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
