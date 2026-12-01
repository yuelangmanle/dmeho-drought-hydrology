"""
Step 2 Robustness Verification:
  1. High-VPD Drought-Day (Top 25% VPD in OOD years) MAE analysis across all 40 catchments.
  2. Multi-seed stability check (5 random seeds: 7, 21, 42, 99, 123) on 3 representative
     water-limited catchments (54034, 34011, 30012) verifying seed-invariant OOD KGE & 0% violation.
"""
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dmeho.camels_gb import screen_benchmark_catchments, load_camels_gb_catchment
from dmeho.data import build_ood_warm_dry_split
from dmeho.model import DifferentiableEcoHydroModel
from dmeho.metrics import evaluate_predictions

CAMELS_GB_DIR = "/Users/yueliangmanle/Desktop/论文10.19/data/camels_gb/data"


def main():
    df = pd.read_csv(ROOT / "results" / "full_40_benchmark_results.csv")
    # 1. High-VPD Drought-Day MAE analysis
    hivpd_summary = {}
    for name, sub in [("all_40", df), ("water_limited_21", df[df["regime"] == "WaterLimited"])]:
        s_mae = sub["mae_hivpd_soil"].values
        d_mae = sub["mae_hivpd_dmeho"].values
        stat, pval = wilcoxon(s_mae, d_mae, alternative="greater")
        hivpd_summary[name] = {
            "n": int(len(sub)),
            "median_mae_soil": round(float(np.median(s_mae)), 4),
            "median_mae_dmeho": round(float(np.median(d_mae)), 4),
            "mean_mae_soil": round(float(np.mean(s_mae)), 4),
            "mean_mae_dmeho": round(float(np.mean(d_mae)), 4),
            "pct_reduction_mean": round(float(100.0 * (np.mean(s_mae) - np.mean(d_mae)) / np.mean(s_mae)), 2),
            "wilcoxon_p_dmeho_better": float(pval),
            "win_rate_pct": round(float(np.mean(d_mae < s_mae) * 100.0), 1),
        }

    # 2. Multi-seed stability check on 3 water-limited catchments
    all_metas = {str(m["gauge_id"]): m for m in screen_benchmark_catchments(CAMELS_GB_DIR, n_stratified=500)}
    seeds = [7, 21, 42, 99, 123]
    seed_results = {}
    for gid in ["54034", "34011", "30012"]:
        c = load_camels_gb_catchment(all_metas[gid])
        keep = c.years >= 1985
        years, precip, pet, vpd, q_obs = c.years[keep], c.precip[keep], c.pet[keep], c.vpd[keep], c.streamflow[keep]
        tr_mask, ood_mask, _ = build_ood_warm_dry_split(years, vpd, precip, n_holdout_years=5, warmup_years=1)
        kges, viols = [], []
        for sd in seeds:
            m = DifferentiableEcoHydroModel(hidden_dim=6, monotone=True, l2_reg=1e-4)
            m.fit(precip, pet, vpd, q_obs, valid_q_mask=tr_mask, maxiter=55, seed=sd)
            out = m.simulate(precip, pet, vpd)
            kges.append(evaluate_predictions(q_obs[ood_mask], out.q_total[ood_mask])["KGE"])
            s_max = float(np.exp(m.params_[0]))
            s_rel = np.clip(out.s_root[:-1][ood_mask] / s_max, 0.0, 1.0)
            df_ds, df_dv = m.operator.sensitivities(s_rel, vpd[ood_mask], m.params_[m.n_phys:])
            viols.append(float(np.mean((df_ds < -1e-9) | (df_dv > 1e-9)) * 100.0))
        seed_results[gid] = {
            "aridity": round(c.aridity, 2),
            "seeds": seeds,
            "ood_kges": [round(float(x), 4) for x in kges],
            "mean_kge": round(float(np.mean(kges)), 4),
            "std_kge": round(float(np.std(kges)), 4),
            "max_mono_viol_pct": round(float(np.max(viols)), 2),
        }
        print(f"Multi-seed {gid} (AI={c.aridity:.2f}): OOD KGE = {np.mean(kges):.4f} +/- {np.std(kges):.4f} | Max Viol = {np.max(viols):.1f}%", flush=True)

    out_obj = {"high_vpd_drought_day_mae": hivpd_summary, "multi_seed_stability": seed_results}
    with open(ROOT / "results" / "robustness_checks.json", "w", encoding="utf-8") as f:
        json.dump(out_obj, f, indent=2)
    print(json.dumps(out_obj, indent=2), flush=True)


if __name__ == "__main__":
    main()
