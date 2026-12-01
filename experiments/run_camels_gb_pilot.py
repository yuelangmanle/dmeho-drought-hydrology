"""
Phase 3B Real-Data Benchmark Pilot on UK CAMELS-GB Near-Natural Catchments (1985-2015, 30 yr daily).

Compares 5 models strictly on Zero-Leakage Out-of-Distribution (OOD) Extreme Warm-Dry Years:
  1. ClassicSoilPhysics       (3-store parametric soil-only, no VPD)
  2. JarvisParametricPhysics  (3-store fixed multiplicative soil x VPD)
  3. BlackBoxMLBaseline       (regularized nonlinear lagged ML, no mass conservation)
  4. UnconstrainedDiffPhysics (ABLATION: 3-store + unconstrained neural operator)
  5. DMEHO                    (OURS: 3-store + structurally monotone eco-hydraulic operator)
"""
import csv
import sys
import time
from pathlib import Path
import numpy as np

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
    viol = (df_ds < -1e-9) | (df_dv > 1e-9)
    return float(np.mean(viol) * 100.0)


def main():
    t0 = time.time()
    metas = screen_benchmark_catchments(CAMELS_GB_DIR, n_stratified=12)
    print(f"Screened {len(metas)} near-natural UK Benchmark catchments across aridity [{metas[0]['aridity']:.2f}, {metas[-1]['aridity']:.2f}].", flush=True)

    rows = []
    for idx, meta in enumerate(metas, 1):
        c = load_camels_gb_catchment(meta)
        # Use 1985-2015 (30 full hydrological years) for high-quality modern gauge coverage
        keep = c.years >= 1985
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

        # 1. Classic Soil-Only Physics
        m_soil = ParametricEcoHydroBaseline(mode="soil_only")
        m_soil.fit(precip, pet, vpd, q_obs, valid_q_mask=tr_mask, maxiter=25)
        out_soil = m_soil.simulate(precip, pet, vpd)

        # 2. Jarvis Parametric Soil x VPD Physics
        m_jarv = ParametricEcoHydroBaseline(mode="jarvis")
        m_jarv.fit(precip, pet, vpd, q_obs, valid_q_mask=tr_mask, maxiter=25)
        out_jarv = m_jarv.simulate(precip, pet, vpd)

        # 3. Black-Box ML (no mass balance)
        m_ml = BlackBoxMLBaseline(alpha=15.0)
        m_ml.fit(precip, pet, vpd, q_obs, valid_q_mask=tr_mask)
        q_ml = m_ml.predict(precip, pet, vpd)

        # 4. Ablation: Unconstrained Differentiable Physics (exact adjoint)
        m_unc = DifferentiableEcoHydroModel(hidden_dim=6, monotone=False, l2_reg=1e-4)
        m_unc.fit(precip, pet, vpd, q_obs, valid_q_mask=tr_mask, maxiter=55, seed=42)
        out_unc = m_unc.simulate(precip, pet, vpd)

        # 5. OURS: DMEHO (Structurally Monotone Differentiable Physics, exact adjoint)
        m_dmeho = DifferentiableEcoHydroModel(hidden_dim=6, monotone=True, l2_reg=1e-4)
        m_dmeho.fit(precip, pet, vpd, q_obs, valid_q_mask=tr_mask, maxiter=55, seed=42)
        out_dmeho = m_dmeho.simulate(precip, pet, vpd)

        ev_soil = evaluate_predictions(q_obs[ood_mask], out_soil.q_total[ood_mask])
        ev_jarv = evaluate_predictions(q_obs[ood_mask], out_jarv.q_total[ood_mask])
        ev_ml = evaluate_predictions(q_obs[ood_mask], q_ml[ood_mask])
        ev_unc = evaluate_predictions(q_obs[ood_mask], out_unc.q_total[ood_mask])
        ev_dmeho = evaluate_predictions(q_obs[ood_mask], out_dmeho.q_total[ood_mask])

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

        r = {
            "gauge_id": c.gauge_id,
            "aridity": round(c.aridity, 3),
            "land_cover": c.dom_land_cover,
            "ood_years": ";".join(map(str, split_info["ood_warm_dry_years"])),
            "kge_soil": round(ev_soil["KGE"], 4),
            "kge_jarvis": round(ev_jarv["KGE"], 4),
            "kge_ml": round(ev_ml["KGE"], 4),
            "kge_unconstrained": round(ev_unc["KGE"], 4),
            "kge_dmeho": round(ev_dmeho["KGE"], 4),
            "nse_soil": round(ev_soil["NSE"], 4),
            "nse_dmeho": round(ev_dmeho["NSE"], 4),
            "mae_soil": round(ev_soil["MAE"], 4),
            "mae_dmeho": round(ev_dmeho["MAE"], 4),
            "mb_err_dmeho_mm": f"{out_dmeho.mass_balance_error_mm:.2e}",
            "mono_viol_unc_pct": round(viol_unc, 2),
            "mono_viol_dmeho_pct": round(viol_dmeho, 2),
            "vpd_dominance": round(d_vpd, 3),
            "cross_curv": round(cross_curv, 4),
        }
        rows.append(r)
        print(
            f"[{idx:2d}/{len(metas)}] {r['gauge_id']:>6s} (AI={r['aridity']:.2f}) | "
            f"OOD KGE -> Soil:{r['kge_soil']:.3f} Jarv:{r['kge_jarvis']:.3f} ML:{r['kge_ml']:.3f} "
            f"Unc:{r['kge_unconstrained']:.3f} DMEHO:{r['kge_dmeho']:.3f} | "
            f"MonoViol(Unc/DMEHO): {r['mono_viol_unc_pct']:5.1f}%/{r['mono_viol_dmeho_pct']:4.1f}% | D_vpd={r['vpd_dominance']:.2f}",
            flush=True,
        )

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)
    out_csv = out_dir / "camels_gb_pilot_results.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== SUMMARY ACROSS REAL CAMELS-GB OOD EXTREME WARM-DRY YEARS (1985-2015) ===", flush=True)
    for col, label in [
        ("kge_soil", "ClassicSoilPhysics"),
        ("kge_jarvis", "JarvisParametric  "),
        ("kge_ml", "BlackBoxML        "),
        ("kge_unconstrained", "UnconstrainedDiff "),
        ("kge_dmeho", "DMEHO (Ours)      "),
    ]:
        vals = [r[col] for r in rows]
        print(f"{label} -> Median OOD KGE: {np.median(vals):.4f} | Mean OOD KGE: {np.mean(vals):.4f}", flush=True)
    print(f"Mean Monotonicity Violation (OOD) -> UnconstrainedDiff: {np.mean([r['mono_viol_unc_pct'] for r in rows]):.1f}% vs DMEHO: {np.mean([r['mono_viol_dmeho_pct'] for r in rows]):.1f}%", flush=True)
    print(f"Saved: {out_csv} | Total Runtime: {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
