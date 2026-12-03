"""
Comprehensive 101-catchment out-of-distribution drought benchmark across near-natural CAMELS-GB catchments.
  1. OOD 5-year climate anomalies (Delta T, Delta VPD, Delta P, top drought years).
  2. Equal 3-seed GRUBaseline (seeds 7, 42, 99) eliminating 2-seed vs 3-seed asymmetry.
  3. Regularized UnconstrainedDiff ablation (L2 = 1e-2) + dual monotonicity violation thresholds (1e-9 and 1e-3).
  4. Full 4-model (r, alpha, beta), signed ET Mean Bias, internal simulated Delta S_sim over OOD years.
  5. Unified TWO-SIDED paired Wilcoxon + Holm-Bonferroni correction across ALL KGE and ET comparisons.
  6. Side-by-side DMEHO vs. Jarvis offline Penman-Monteith VPD counterfactual decomposition with IQR & 95% Bootstrap CI.
"""
import csv
import ctypes
import json
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.stats import wilcoxon, spearmanr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

from dmeho.camels_gb import screen_benchmark_catchments, load_camels_gb_catchment
from dmeho.data import build_ood_warm_dry_split
from dmeho.operator import MonotoneEcoHydraulicOperator
from dmeho.physics import penman_monteith_dpet_dvpd, compute_water_balance_residual
from dmeho.metrics import evaluate_predictions
from run_101_ars_revision import (
    CAMELS_GB_DIR, _LIB, _DBL_P, _UCH_P,
    fit_param_multistart, doy_climatology, holm_bonferroni,
)


def simulate_with_storage(params, precip, pet, vpd, mode="dmeho", H=6):
    """Exact post-infiltration 3-store simulation returning daily ET, Q, S_rel, total storage S_tot, and mass-balance error."""
    s_max, k_perc, b_perc, k_fast, k_base = np.exp(params[:5])
    n = len(precip)
    s_r = np.zeros(n + 1); s_f = np.zeros(n + 1); s_g = np.zeros(n + 1)
    s_r[0] = 0.5 * s_max; s_f[0] = 5.0; s_g[0] = 30.0
    et = np.zeros(n); qf_a = np.zeros(n); qs_a = np.zeros(n); s1_rel_a = np.zeros(n)

    if mode in ("dmeho", "unc"):
        op = MonotoneEcoHydraulicOperator(hidden_dim=H, monotone=(mode == "dmeho"))
        ws, wv, b1, w2, b2 = op.unpack(params[5:])
    else:
        alpha = float(np.exp(params[5]))
        scrit = float(params[6])
        gamma = float(np.exp(params[7])) if mode == "jarvis" else 0.0

    for t in range(n):
        s_av = s_r[t] + precip[t]
        ov = max(0.0, s_av - s_max)
        s1 = s_av - ov
        s_rel = min(max(s1 / s_max, 0.0), 1.0)
        s1_rel_a[t] = s_rel

        if mode in ("dmeho", "unc"):
            h = np.tanh(s_rel * ws + vpd[t] * wv + b1)
            logit = float(np.dot(h, w2) + b2)
            ft = 1.0 / (1.0 + np.exp(-max(min(logit, 35.0), -35.0)))
        else:
            z = max(min(alpha * (s_rel - scrit), 35.0), -35.0)
            fs = 1.0 / (1.0 + np.exp(-z))
            ft = fs / (1.0 + gamma * vpd[t]) if mode == "jarvis" else fs

        et_t = min(pet[t] * ft, 0.95 * s1)
        s2 = s1 - et_t
        sr2 = min(max(s2 / s_max, 0.0), 1.0)
        perc = min(k_perc * (sr2 ** b_perc) * s2, s2)
        s_r[t + 1] = s2 - perc

        sf_av = s_f[t] + ov; qf = k_fast * sf_av; s_f[t + 1] = sf_av - qf
        sg_av = s_g[t] + perc; qs = k_base * sg_av; s_g[t + 1] = sg_av - qs
        et[t] = et_t; qf_a[t] = qf; qs_a[t] = qs

    q_tot = qf_a + qs_a
    s_tot = s_r + s_f + s_g
    mb = compute_water_balance_residual(precip, et, q_tot, s_tot[0], s_tot[-1])
    return et, q_tot, s1_rel_a, s_tot, mb


def fit_dmeho_l2(p, pet, vpd, q, vq, qv, monotone=True, l2_reg=1e-4, H=6, seeds=(7, 42, 99), maxiter=100):
    n = len(p)
    bounds = [
        (np.log(30.0), np.log(1200.0)), (np.log(1e-4), np.log(0.6)), (np.log(0.4), np.log(6.0)),
        (np.log(0.05), np.log(0.95)), (np.log(1e-4), np.log(0.35)),
    ] + [(-6.0, 6.0)] * (4 * H + 1)
    p_c = np.ascontiguousarray(p, dtype=np.float64)
    pet_c = np.ascontiguousarray(pet, dtype=np.float64)
    vpd_c = np.ascontiguousarray(vpd, dtype=np.float64)
    q_c = np.ascontiguousarray(np.nan_to_num(q, nan=0.0), dtype=np.float64)
    vq_c = np.ascontiguousarray(vq.astype(np.uint8))

    def obj(x):
        xc = np.ascontiguousarray(x, dtype=np.float64)
        g = np.zeros_like(xc)
        val = _LIB.dmeho_loss_and_grad(
            n, H, 1 if monotone else 0, l2_reg,
            xc.ctypes.data_as(_DBL_P), p_c.ctypes.data_as(_DBL_P), pet_c.ctypes.data_as(_DBL_P),
            vpd_c.ctypes.data_as(_DBL_P), q_c.ctypes.data_as(_DBL_P), vq_c.ctypes.data_as(_UCH_P),
            qv, g.ctypes.data_as(_DBL_P)
        )
        return val, g

    best_loss, best_x = np.inf, None
    for sd in seeds:
        rng = np.random.default_rng(sd)
        x0 = np.zeros(5 + 4 * H + 1)
        x0[:5] = [np.log(220.0), np.log(0.05), np.log(2.0), np.log(0.35), np.log(0.04)]
        x0[5:] = rng.normal(0.0, 0.35, size=4 * H + 1)
        res = minimize(obj, x0=x0, jac=True, method="L-BFGS-B", bounds=bounds, options={"maxiter": maxiter})
        if res.fun < best_loss:
            best_loss, best_x = res.fun, res.x.copy()
    return best_x


def fit_gru_3seed(p, pet, vpd, q, vq, qv, H=8, seeds=(7, 42, 99), maxiter=90):
    n = len(p)
    tr_idx = vq == 1
    X_raw = np.column_stack([p, pet, vpd])
    mu = np.mean(X_raw[tr_idx], axis=0)
    sd = np.std(X_raw[tr_idx], axis=0) + 1e-8
    X = np.ascontiguousarray((X_raw - mu) / sd, dtype=np.float64)
    q_c = np.ascontiguousarray(np.nan_to_num(q, nan=0.0), dtype=np.float64)
    vq_c = np.ascontiguousarray(vq.astype(np.uint8))
    n_p = 3 * (H * 3 + H * H + H) + H + 1

    def obj(x):
        xc = np.ascontiguousarray(x, dtype=np.float64)
        g = np.zeros_like(xc)
        val = _LIB.gru_loss_and_grad(
            n, H, 1e-3, xc.ctypes.data_as(_DBL_P), X.ctypes.data_as(_DBL_P),
            q_c.ctypes.data_as(_DBL_P), vq_c.ctypes.data_as(_UCH_P), qv, None, g.ctypes.data_as(_DBL_P)
        )
        return val, g

    best_loss, best_x = np.inf, None
    for s in seeds:
        rng = np.random.default_rng(s)
        x0 = rng.normal(0.0, 0.18, size=n_p)
        res = minimize(obj, x0=x0, jac=True, method="L-BFGS-B", options={"maxiter": maxiter})
        if res.fun < best_loss:
            best_loss, best_x = res.fun, res.x.copy()

    yp = np.zeros(n, dtype=np.float64)
    _LIB.gru_loss_and_grad(
        n, H, 1e-3, best_x.ctypes.data_as(_DBL_P), X.ctypes.data_as(_DBL_P),
        q_c.ctypes.data_as(_DBL_P), vq_c.ctypes.data_as(_UCH_P), qv, yp.ctypes.data_as(_DBL_P), None
    )
    return yp


def ood_annual_delta_s(s_tot, hydro_years, ood_years):
    """Mean annual simulated storage change (mm/yr) across the 5 OOD hydrological years."""
    ds_list = []
    for y in ood_years:
        idx = np.where(hydro_years == y)[0]
        if len(idx) > 0:
            ds_list.append(float(s_tot[idx[-1] + 1] - s_tot[idx[0]]))
    return float(np.mean(ds_list))


def bootstrap_ci(arr, n_boot=2000, seed=42):
    arr = np.asarray(arr, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    q25, med, q75 = np.percentile(arr, [25, 50, 75])
    return {
        "mean": round(float(np.mean(arr)), 2),
        "median": round(float(med), 2),
        "iqr": [round(float(q25), 2), round(float(q75), 2)],
        "ci95": [round(float(lo), 2), round(float(hi), 2)],
    }


def main():
    t0 = time.time()
    metas = screen_benchmark_catchments(CAMELS_GB_DIR, n_stratified=500)
    H = 6
    rows = []
    ood_year_counter = Counter()

    for idx, meta in enumerate(metas, 1):
        c = load_camels_gb_catchment(meta, start_date="1985-10-01")
        tr_mask, ood_mask, split_info = build_ood_warm_dry_split(
            c.hydro_years, c.vpd, c.precip, n_holdout_years=5, warmup_years=1
        )
        valid_tr = tr_mask & np.isfinite(c.streamflow)
        if np.sum(np.isfinite(c.streamflow[ood_mask])) < 365 * 3 or np.sum(valid_tr) < 365 * 10:
            continue
        qv = float(np.var(c.streamflow[valid_tr])) + 1e-8
        ood_years = split_info["ood_warm_dry_years"]
        for y in ood_years:
            ood_year_counter[int(y)] += 1

        # OOD Climate anomalies vs 24 training years
        dt_c = float(np.nanmean(c.temperature[ood_mask]) - np.nanmean(c.temperature[tr_mask]))
        dvpd_kpa = float(np.nanmean(c.vpd[ood_mask]) - np.nanmean(c.vpd[tr_mask]))
        dvpd_pct = float(100.0 * dvpd_kpa / (np.nanmean(c.vpd[tr_mask]) + 1e-8))
        p_tr_yr = float(np.nanmean(c.precip[tr_mask]) * 365.25)
        p_ood_yr = float(np.nanmean(c.precip[ood_mask]) * 365.25)
        dp_pct = float(100.0 * (p_ood_yr - p_tr_yr) / (p_tr_yr + 1e-8))

        # All 6 models with EQUAL 3-seed multi-start
        p_soil   = fit_param_multistart(c.precip, c.pet, c.vpd, c.streamflow, valid_tr, qv, is_jarvis=False)
        p_jarv   = fit_param_multistart(c.precip, c.pet, c.vpd, c.streamflow, valid_tr, qv, is_jarvis=True)
        q_gru    = fit_gru_3seed(c.precip, c.pet, c.vpd, c.streamflow, valid_tr, qv, H=8, seeds=(7, 42, 99))
        p_unc    = fit_dmeho_l2(c.precip, c.pet, c.vpd, c.streamflow, valid_tr, qv, monotone=False, l2_reg=1e-4, H=H)
        p_uncl2  = fit_dmeho_l2(c.precip, c.pet, c.vpd, c.streamflow, valid_tr, qv, monotone=False, l2_reg=1e-2, H=H)
        p_dm     = fit_dmeho_l2(c.precip, c.pet, c.vpd, c.streamflow, valid_tr, qv, monotone=True,  l2_reg=1e-4, H=H)

        et_soil,  q_soil,  _,      st_soil,  _     = simulate_with_storage(p_soil,  c.precip, c.pet, c.vpd, mode="soil")
        et_jarv,  q_jarv,  _,      st_jarv,  _     = simulate_with_storage(p_jarv,  c.precip, c.pet, c.vpd, mode="jarvis")
        et_unc,   q_unc,   srel_u, st_unc,   _     = simulate_with_storage(p_unc,   c.precip, c.pet, c.vpd, mode="unc", H=H)
        et_uncl2, q_uncl2, srel_l, st_uncl2, _     = simulate_with_storage(p_uncl2, c.precip, c.pet, c.vpd, mode="unc", H=H)
        et_dm,    q_dm,    srel_d, st_dm,    mb_dm = simulate_with_storage(p_dm,    c.precip, c.pet, c.vpd, mode="dmeho", H=H)

        ev_s = evaluate_predictions(c.streamflow[ood_mask], q_soil[ood_mask])
        ev_j = evaluate_predictions(c.streamflow[ood_mask], q_jarv[ood_mask])
        ev_g = evaluate_predictions(c.streamflow[ood_mask], q_gru[ood_mask])
        ev_u = evaluate_predictions(c.streamflow[ood_mask], q_unc[ood_mask])
        ev_l = evaluate_predictions(c.streamflow[ood_mask], q_uncl2[ood_mask])
        ev_d = evaluate_predictions(c.streamflow[ood_mask], q_dm[ood_mask])

        # High-VPD drought-day MAE (top 25% VPD within OOD years)
        v75 = float(np.percentile(c.vpd[ood_mask], 75))
        hv_m = ood_mask & (c.vpd >= v75)
        mae_hv_s = evaluate_predictions(c.streamflow[hv_m], q_soil[hv_m])["MAE"]
        mae_hv_d = evaluate_predictions(c.streamflow[hv_m], q_dm[hv_m])["MAE"]

        # Water-balance ET & internal simulated storage change over 5 OOD years
        ood_vq = ood_mask & np.isfinite(c.streamflow)
        et_wb = float(np.mean(c.precip[ood_vq] - c.streamflow[ood_vq]) * 365.25)
        et_s_yr = float(np.mean(et_soil[ood_vq]) * 365.25)
        et_j_yr = float(np.mean(et_jarv[ood_vq]) * 365.25)
        et_u_yr = float(np.mean(et_unc[ood_vq]) * 365.25)
        et_l_yr = float(np.mean(et_uncl2[ood_vq]) * 365.25)
        et_d_yr = float(np.mean(et_dm[ood_vq]) * 365.25)

        ds_s = ood_annual_delta_s(st_soil, c.hydro_years, ood_years)
        ds_j = ood_annual_delta_s(st_jarv, c.hydro_years, ood_years)
        ds_u = ood_annual_delta_s(st_unc,  c.hydro_years, ood_years)
        ds_d = ood_annual_delta_s(st_dm,   c.hydro_years, ood_years)

        # Dual-threshold monotonicity audit (1e-9 strict AND 1e-3 non-trivial)
        op_u = MonotoneEcoHydraulicOperator(hidden_dim=H, monotone=False)
        op_d = MonotoneEcoHydraulicOperator(hidden_dim=H, monotone=True)
        du_ds, du_dv = op_u.sensitivities(srel_u[ood_mask], c.vpd[ood_mask], p_unc[5:])
        dl_ds, dl_dv = op_u.sensitivities(srel_l[ood_mask], c.vpd[ood_mask], p_uncl2[5:])
        dd_ds, dd_dv = op_d.sensitivities(srel_d[ood_mask], c.vpd[ood_mask], p_dm[5:])

        viol_u_1e9 = float(np.mean((du_ds < -1e-9) | (du_dv > 1e-9)) * 100.0)
        viol_u_1e3 = float(np.mean((du_ds < -1e-3) | (du_dv > 1e-3)) * 100.0)
        viol_l_1e9 = float(np.mean((dl_ds < -1e-9) | (dl_dv > 1e-9)) * 100.0)
        viol_l_1e3 = float(np.mean((dl_ds < -1e-3) | (dl_dv > 1e-3)) * 100.0)
        viol_d_1e9 = float(np.mean((dd_ds < -1e-9) | (dd_dv > 1e-9)) * 100.0)

        # Offline PM VPD sensitivity decomposition for BOTH DMEHO and Jarvis
        vpd_clim = doy_climatology(c.vpd, c.dates, tr_mask)
        dpet_dvpd = penman_monteith_dpet_dvpd(c.temperature, c.windspeed, elev_m=c.elev_mean)
        pet_cpl = np.maximum(0.0, c.pet + dpet_dvpd * (vpd_clim - c.vpd))
        n_ood_yr = len(ood_years)

        et_d_dec, q_d_dec, _, _, _ = simulate_with_storage(p_dm,   c.precip, c.pet,   vpd_clim, mode="dmeho",  H=H)
        et_d_cpl, q_d_cpl, _, _, _ = simulate_with_storage(p_dm,   c.precip, pet_cpl, vpd_clim, mode="dmeho",  H=H)
        et_j_dec, q_j_dec, _, _, _ = simulate_with_storage(p_jarv, c.precip, c.pet,   vpd_clim, mode="jarvis")
        et_j_cpl, q_j_cpl, _, _, _ = simulate_with_storage(p_jarv, c.precip, pet_cpl, vpd_clim, mode="jarvis")

        det_d_stom = float((np.sum(et_dm[ood_mask])   - np.sum(et_d_dec[ood_mask])) / n_ood_yr)
        det_d_dem  = float((np.sum(et_d_dec[ood_mask]) - np.sum(et_d_cpl[ood_mask])) / n_ood_yr)
        det_d_net  = det_d_dem + det_d_stom
        dq_d_net   = float((np.sum(q_dm[ood_mask])    - np.sum(q_d_cpl[ood_mask]))  / n_ood_yr)

        det_j_stom = float((np.sum(et_jarv[ood_mask]) - np.sum(et_j_dec[ood_mask])) / n_ood_yr)
        det_j_dem  = float((np.sum(et_j_dec[ood_mask]) - np.sum(et_j_cpl[ood_mask])) / n_ood_yr)
        det_j_net  = det_j_dem + det_j_stom
        dq_j_net   = float((np.sum(q_jarv[ood_mask])  - np.sum(q_j_cpl[ood_mask]))  / n_ood_yr)

        regime = "Humid" if c.aridity < 0.50 else ("Transitional" if c.aridity < 0.70 else "WaterLimited")
        rows.append({
            "gauge_id": c.gauge_id, "aridity": round(c.aridity, 3), "regime": regime,
            "dt_c": round(dt_c, 3), "dvpd_kpa": round(dvpd_kpa, 4), "dvpd_pct": round(dvpd_pct, 2),
            "dp_mm_yr": round(p_ood_yr - p_tr_yr, 2), "dp_pct": round(dp_pct, 2),
            "kge_soil": round(ev_s["KGE"], 4), "kge_jarvis": round(ev_j["KGE"], 4),
            "kge_gru": round(ev_g["KGE"], 4), "kge_unc": round(ev_u["KGE"], 4),
            "kge_uncl2": round(ev_l["KGE"], 4), "kge_dmeho": round(ev_d["KGE"], 4),
            "beta_soil": round(ev_s["KGE_beta"], 4), "beta_jarvis": round(ev_j["KGE_beta"], 4),
            "beta_unc": round(ev_u["KGE_beta"], 4), "beta_dmeho": round(ev_d["KGE_beta"], 4),
            "r_dmeho": round(ev_d["KGE_r"], 4), "alpha_dmeho": round(ev_d["KGE_alpha"], 4),
            "nse_soil": round(ev_s["NSE"], 4), "nse_jarvis": round(ev_j["NSE"], 4),
            "nse_gru": round(ev_g["NSE"], 4), "nse_unc": round(ev_u["NSE"], 4),
            "nse_uncl2": round(ev_l["NSE"], 4), "nse_dmeho": round(ev_d["NSE"], 4),
            "mae_hivpd_soil": round(mae_hv_s, 4), "mae_hivpd_dmeho": round(mae_hv_d, 4),
            "et_wb_obs_yr": round(et_wb, 2), "et_soil_yr": round(et_s_yr, 2),
            "et_jarvis_yr": round(et_j_yr, 2), "et_unc_yr": round(et_u_yr, 2),
            "et_uncl2_yr": round(et_l_yr, 2), "et_dmeho_yr": round(et_d_yr, 2),
            "ds_soil_yr": round(ds_s, 2), "ds_jarvis_yr": round(ds_j, 2),
            "ds_unc_yr": round(ds_u, 2), "ds_dmeho_yr": round(ds_d, 2),
            "mb_err_mm": float(f"{mb_dm:.2e}"),
            "viol_unc_1e9": round(viol_u_1e9, 2), "viol_unc_1e3": round(viol_u_1e3, 2),
            "viol_uncl2_1e9": round(viol_l_1e9, 2), "viol_uncl2_1e3": round(viol_l_1e3, 2),
            "viol_dmeho_1e9": round(viol_d_1e9, 2),
            "det_d_dem": round(det_d_dem, 2), "det_d_stom": round(det_d_stom, 2),
            "det_d_net": round(det_d_net, 2), "dq_d_net": round(dq_d_net, 2),
            "det_j_dem": round(det_j_dem, 2), "det_j_stom": round(det_j_stom, 2),
            "det_j_net": round(det_j_net, 2), "dq_j_net": round(dq_j_net, 2),
        })
        if idx % 25 == 0 or idx == len(metas):
            print(f"[{idx:3d}/{len(metas)}] {c.gauge_id:>6s} | GRU3:{ev_g['KGE']:.3f} DM:{ev_d['KGE']:.3f} | Viol(Unc/L2@1e-3): {viol_u_1e3:.0f}%/{viol_l_1e3:.0f}% | dET_stom(DM/Jrv): {det_d_stom:+.1f}/{det_j_stom:+.1f}", flush=True)

    out_dir = ROOT / "results"
    with open(out_dir / "v3_101_comprehensive_results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Unified TWO-SIDED Wilcoxon + Holm-Bonferroni across all KGE (16) and ET (12) tests
    kge_pvals_2s = {}
    et_pvals_2s = {}

    def summarize(sub, prefix):
        out = {"n": len(sub)}
        d_kge = np.array([r["kge_dmeho"] for r in sub])
        obs_et = np.array([r["et_wb_obs_yr"] for r in sub])
        d_et_err = np.abs(np.array([r["et_dmeho_yr"] for r in sub]) - obs_et)

        for m in ["soil", "jarvis", "gru", "unc", "uncl2", "dmeho"]:
            k_arr = np.array([r[f"kge_{m}"] for r in sub])
            n_arr = np.array([r[f"nse_{m}"] for r in sub])
            entry = {
                "kge_median": round(float(np.median(k_arr)), 4),
                "nse_median": round(float(np.median(n_arr)), 4),
            }
            if m != "gru":
                et_arr = np.array([r[f"et_{m}_yr"] for r in sub])
                entry["et_mae"] = round(float(np.mean(np.abs(et_arr - obs_et))), 2)
                entry["et_bias"] = round(float(np.mean(et_arr - obs_et)), 2)
            if m in ("soil", "jarvis", "unc", "dmeho"):
                entry["beta_median"] = round(float(np.median([r[f"beta_{m}"] for r in sub])), 4)
                entry["ds_ood_mean_yr"] = round(float(np.mean([r[f"ds_{m}_yr"] for r in sub])), 2)
            out[m] = entry

            if m in ("soil", "jarvis", "gru", "unc"):
                diff = d_kge - k_arr
                _, p2 = wilcoxon(d_kge, k_arr, alternative="two-sided") if np.any(diff != 0) else (0, 1.0)
                kge_pvals_2s[f"{prefix}_kge_vs_{m}"] = float(p2)
                out[f"kge_2s_vs_{m}"] = {"p_raw_2s": round(float(p2), 5), "dmeho_win_pct": round(float(np.mean(diff > 0) * 100), 1)}
            if m in ("soil", "jarvis", "unc"):
                m_et_err = np.abs(np.array([r[f"et_{m}_yr"] for r in sub]) - obs_et)
                _, p2e = wilcoxon(m_et_err, d_et_err, alternative="two-sided") if np.any(m_et_err != d_et_err) else (0, 1.0)
                et_pvals_2s[f"{prefix}_et_vs_{m}"] = float(p2e)
                out[f"et_2s_vs_{m}"] = {
                    "pct_reduction": round(float(100.0 * (np.mean(m_et_err) - np.mean(d_et_err)) / np.mean(m_et_err)), 1),
                    "p_raw_2s": round(float(p2e), 5),
                    "dmeho_win_pct": round(float(np.mean(d_et_err < m_et_err) * 100), 1),
                }

        # High-VPD drought-day MAE across climatic regimes
        s_hv = np.array([r["mae_hivpd_soil"] for r in sub])
        d_hv = np.array([r["mae_hivpd_dmeho"] for r in sub])
        _, p_hv2 = wilcoxon(s_hv, d_hv, alternative="two-sided")
        out["hivpd_mae"] = {
            "soil_mean": round(float(np.mean(s_hv)), 4), "dmeho_mean": round(float(np.mean(d_hv)), 4),
            "pct_reduction": round(float(100 * (np.mean(s_hv) - np.mean(d_hv)) / np.mean(s_hv)), 2),
            "p_raw_2s": round(float(p_hv2), 5), "dmeho_win_pct": round(float(np.mean(d_hv < s_hv) * 100), 1),
        }
        out["monotonicity_violations_pct"] = {
            "unc_1e9": round(float(np.mean([r["viol_unc_1e9"] for r in sub])), 2),
            "unc_1e3": round(float(np.mean([r["viol_unc_1e3"] for r in sub])), 2),
            "uncl2_1e9": round(float(np.mean([r["viol_uncl2_1e9"] for r in sub])), 2),
            "uncl2_1e3": round(float(np.mean([r["viol_uncl2_1e3"] for r in sub])), 2),
            "dmeho_1e9": round(float(np.mean([r["viol_dmeho_1e9"] for r in sub])), 2),
        }
        out["counterfactual_dmeho"] = {
            "demand": bootstrap_ci([r["det_d_dem"] for r in sub]),
            "stomatal": bootstrap_ci([r["det_d_stom"] for r in sub]),
            "net_et": bootstrap_ci([r["det_d_net"] for r in sub]),
            "net_q": bootstrap_ci([r["dq_d_net"] for r in sub]),
        }
        out["counterfactual_jarvis"] = {
            "demand": bootstrap_ci([r["det_j_dem"] for r in sub]),
            "stomatal": bootstrap_ci([r["det_j_stom"] for r in sub]),
            "net_et": bootstrap_ci([r["det_j_net"] for r in sub]),
            "net_q": bootstrap_ci([r["dq_j_net"] for r in sub]),
        }
        out["max_mb_err_mm"] = float(np.max([r["mb_err_mm"] for r in sub]))
        return out

    summary = {
        "ood_climate_anomalies_all101": {
            "delta_T_C": bootstrap_ci([r["dt_c"] for r in rows]),
            "delta_VPD_kPa": bootstrap_ci([r["dvpd_kpa"] for r in rows]),
            "delta_VPD_pct": bootstrap_ci([r["dvpd_pct"] for r in rows]),
            "delta_P_mm_yr": bootstrap_ci([r["dp_mm_yr"] for r in rows]),
            "delta_P_pct": bootstrap_ci([r["dp_pct"] for r in rows]),
            "top_5_most_frequent_ood_years": ood_year_counter.most_common(8),
        },
        "all_101": summarize(rows, "all"),
        "Humid": summarize([r for r in rows if r["regime"] == "Humid"], "humid"),
        "Transitional": summarize([r for r in rows if r["regime"] == "Transitional"], "trans"),
        "WaterLimited": summarize([r for r in rows if r["regime"] == "WaterLimited"], "dry"),
        "holm_bonferroni_kge_2s_16": holm_bonferroni(kge_pvals_2s),
        "holm_bonferroni_et_2s_12": holm_bonferroni(et_pvals_2s),
        "runtime_sec": round(time.time() - t0, 1),
    }
    with open(out_dir / "v3_101_comprehensive_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print("\n=== V3.0 COMPREHENSIVE AUDIT COMPLETE ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
