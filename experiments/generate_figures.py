"""
v3.1 Publication-Grade Vector Figures Generator (300 DPI PNG + PDF)
Fully synchronized with v3.1_FINAL manuscript, v3_101_comprehensive_results.csv,
and v3_101_comprehensive_summary.json (n = 101 Near-Natural CAMELS-GB Catchments, HY1986-HY2015).
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 10.5,
    "axes.labelsize": 10,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

COLORS = {
    "dmeho": "#0B5D7A",
    "soil": "#6C757D",
    "jarvis": "#D97706",
    "gru": "#9333EA",
    "unc": "#C0392B",
    "uncl2": "#7F1D1D",
    "demand": "#D97706",
    "supp": "#0B5D7A",
    "net": "#2C3E50",
}


def save_fig(fig, name: str):
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)
    print(f"Saved figures/{name}.png & .pdf", flush=True)


def make_fig1_flowchart():
    fig, ax = plt.subplots(figsize=(11.4, 5.4))
    ax.set_xlim(0, 11.4)
    ax.set_ylim(0, 5.4)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F0F6FA", ec="#0B5D7A", lw=1.6):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.10,rounding_size=0.12",
                                      facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.18, title, ha="center", va="top", fontsize=9.0, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h - 0.48, body, ha="center", va="top", fontsize=7.25, color="#222222", linespacing=1.34)

    def arrow(x1, y1, x2, y2, color="#333333"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.4, color=color))

    box(0.18, 2.75, 2.42, 2.20, "1. Polygon-Averaged Data",
        "ALL 101 Near-Natural CAMELS-GB\nCatchments (HY1986–HY2015)\n- CEH-GEAR 1 km Precip (P)\n- CHESS-met PM PET, T, u2\n- Elevation-adjusted VPD\n- Gauged Streamflow (Q)",
        fc="#F4F7F9", ec="#2C3E50")

    box(2.96, 2.75, 2.36, 2.20, "2. Extreme Warm-Dry OOD",
        "Rank 29 years by z(VPD)−z(P)\n- Hold out Top-5 drought years\n  (+0.29 °C, +16.5% VPD, −18.5% P)\n- HY1986 state spin-up excluded\n- Equal 3-Seed Multi-Start (Train)\n- Continuous state + OOD mask",
        fc="#FFF8EB", ec="#B45309")

    box(5.68, 2.55, 2.84, 2.40, "3. DMEHO Physical Core",
        "3-Store Mass-Conserving ODE\n(Post-infiltration S1 / S_max)\n|P − ET − Q − dS| ≤ 1.02×10⁻¹⁰ mm\nMonotone Effective ET Function:\ndf/dS_rel ≥ 0,  df/dVPD ≤ 0\nNative C99 Exact Discrete Adjoint",
        fc="#E6F3F8", ec="#0B5D7A", lw=2.0)

    box(8.88, 2.75, 2.34, 2.20, "4. Audit & PM Sensitivity",
        "- OOD KGE / NSE / High-VPD MAE\n- Water-Balance ET & dS_sim\n- Dual Inversion (1e−9 & 1e−3)\n- Offline PM VPD Sensitivity:\n  DMEHO vs. Jarvis (95% CI)",
        fc="#EEF7EE", ec="#1E7E34")

    arrow(2.70, 3.85, 2.86, 3.85)
    arrow(5.42, 3.85, 5.58, 3.85)
    arrow(8.62, 3.85, 8.78, 3.85)

    box(0.25, 0.35, 10.90, 1.55, "Equal 3-Seed Benchmark & Ablation Suite (n = 101, Unified Two-Sided Wilcoxon + Holm–Bonferroni)",
        "ClassicSoil (7p)  |  Jarvis (8p, strictly monotone)  |  GRU (297p, H=8 exact BPTT, no mass balance)\n"
        "UnconstrainedDiff (30p, λ=1e−4) & Unc_L2 (30p, λ=1e−2, 100× L2 decay)  vs.  DMEHO (30p, structurally monotone)",
        fc="#FDF2F2", ec="#991B1B", lw=1.3)

    arrow(7.05, 1.95, 7.05, 2.50, color="#991B1B")
    ax.set_title("Methodological Architecture, OOD Drought Holdout Protocol, and Offline PM Sensitivity Workflow (n = 101)",
                 fontsize=10.8, fontweight="bold", pad=8)
    save_fig(fig, "Fig1_Framework_Flowchart")


def make_fig2_ood_benchmark(df: pd.DataFrame, summary: dict):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.7))

    # Panel A: 5-Model Equal 3-Seed OOD KGE across all 101 catchments
    ax = axes[0]
    cols = ["kge_soil", "kge_jarvis", "kge_gru", "kge_unc", "kge_dmeho"]
    labels = ["ClassicSoil\n(7p)", "Jarvis\n(8p)", "GRU (3-seed)\n(No Mass Bal.)", "Unconstrained\nDiff (30p)", "DMEHO\n(30p)"]
    col_list = [COLORS["soil"], COLORS["jarvis"], COLORS["gru"], COLORS["unc"], COLORS["dmeho"]]
    bp = ax.boxplot([df[c].values for c in cols], tick_labels=labels, patch_artist=True, widths=0.52,
                    medianprops=dict(color="white", lw=2.0), showfliers=False)
    for patch, color in zip(bp["boxes"], col_list):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    ax.set_ylim(0.25, 1.0)
    ax.set_ylabel("OOD Extreme Warm-Dry Daily Streamflow KGE")
    ax.set_title(f"(a) OOD Streamflow Skill (Equal 3-Seed, n = {len(df)})")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: OOD Water-Balance ET MAE vs (P - Q_obs) for ALL 4 Physical Models
    ax = axes[1]
    regimes = ["Humid", "Transitional", "WaterLimited"]
    r_labels = ["Humid\n(AI<0.5, n=55)", "Transitional\n(0.5–0.7, n=25)", "Water-Limited\n(AI≥0.7, n=21)"]
    soil_et = [summary[r]["soil"]["et_mae"] for r in regimes]
    jarv_et = [summary[r]["jarvis"]["et_mae"] for r in regimes]
    unc_et  = [summary[r]["unc"]["et_mae"] for r in regimes]
    dm_et   = [summary[r]["dmeho"]["et_mae"] for r in regimes]

    x = np.arange(len(regimes))
    w = 0.19
    ax.bar(x - 1.5 * w, soil_et, width=w, color=COLORS["soil"],   label="ClassicSoil")
    ax.bar(x - 0.5 * w, jarv_et, width=w, color=COLORS["jarvis"], label="Jarvis")
    ax.bar(x + 0.5 * w, unc_et,  width=w, color=COLORS["unc"],    label="UnconstrainedDiff")
    ax.bar(x + 1.5 * w, dm_et,   width=w, color=COLORS["dmeho"],  label="DMEHO")
    for i in range(len(regimes)):
        ax.text(i + 1.5 * w, dm_et[i] + 0.7,   f"{dm_et[i]:.1f}",   ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=COLORS["dmeho"])
        ax.text(i - 0.5 * w, jarv_et[i] + 0.7, f"{jarv_et[i]:.1f}", ha="center", va="bottom", fontsize=7.4, color=COLORS["jarvis"])
    ax.set_xticks(x)
    ax.set_xticklabels(r_labels)
    ax.set_ylim(0, 55)
    ax.set_ylabel("OOD Water-Balance ET MAE vs. (P − Q_obs) [mm yr⁻¹]")
    ax.set_title("(b) Out-of-Sample Water-Balance ET Error (All 4 Physical Models)")
    ax.legend(frameon=False, loc="upper right", ncol=2)
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    save_fig(fig, "Fig2_OOD_KGE_Aridity_Regimes")


def make_fig3_surfaces(summary: dict, surf_path: Path):
    data = np.load(surf_path)
    S, V = data["S_mesh"], data["V_mesh"]
    best_id, best_std = None, -1.0
    for gid in ("54034", "36003", "30012", "34011"):
        if f"{gid}_dmeho" in data:
            st = float(np.std(data[f"{gid}_dmeho"]))
            if st > best_std:
                best_std, best_id = st, gid
    Z_unc = data[f"{best_id}_unc"]
    Z_dmeho = data[f"{best_id}_dmeho"]

    fig = plt.figure(figsize=(14.4, 4.4))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.0, 0.055, 0.30, 1.35], wspace=0.28)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])
    ax2 = fig.add_subplot(gs[0, 4])

    levels = np.linspace(0.0, 1.0, 21)
    ax0.contourf(S, V, Z_unc, levels=levels, cmap="RdYlBu")
    ax0.contour(S, V, Z_unc, levels=np.linspace(0.1, 0.9, 9), colors="k", linewidths=0.45, alpha=0.55)
    ax0.set_title(f"(a) UnconstrainedDiff ({best_id})\nPhysically Inverted Gradients", fontsize=9.8)
    ax0.set_xlabel("Relative Root-Zone Storage $S_{\\mathrm{rel}}$")
    ax0.set_ylabel("Vapor Pressure Deficit VPD (kPa)")

    c2 = ax1.contourf(S, V, Z_dmeho, levels=levels, cmap="RdYlBu")
    ax1.contour(S, V, Z_dmeho, levels=np.linspace(0.1, 0.9, 9), colors="k", linewidths=0.45, alpha=0.55)
    ax1.set_title(f"(b) DMEHO ({best_id})\nStrictly Monotone Surface (0% Viol.)", fontsize=9.8)
    ax1.set_xlabel("Relative Root-Zone Storage $S_{\\mathrm{rel}}$")

    cbar = fig.colorbar(c2, cax=cax)
    cbar.set_label("Effective ET Efficiency $f_\\theta(S_{\\mathrm{rel}}, \\mathrm{VPD})$", fontsize=9)

    regimes = ["Humid", "Transitional", "WaterLimited"]
    reg_labels = ["Humid\n(n=55)", "Transitional\n(n=25)", "Water-Limited\n(n=21)"]
    u1e9  = [summary[r]["monotonicity_violations_pct"]["unc_1e9"] for r in regimes]
    u1e3  = [summary[r]["monotonicity_violations_pct"]["unc_1e3"] for r in regimes]
    l21e3 = [summary[r]["monotonicity_violations_pct"]["uncl2_1e3"] for r in regimes]
    dm    = [summary[r]["monotonicity_violations_pct"]["dmeho_1e9"] for r in regimes]

    x = np.arange(len(regimes))
    w = 0.20
    ax2.bar(x - 1.5 * w, u1e9,  width=w, color=COLORS["unc"],   alpha=0.65, label="Unc (1e−9)")
    ax2.bar(x - 0.5 * w, u1e3,  width=w, color=COLORS["unc"],   label="Unc (1e−3)")
    ax2.bar(x + 0.5 * w, l21e3, width=w, color=COLORS["uncl2"], label="Unc_L2 (1e−3)")
    ax2.bar(x + 1.5 * w, dm,    width=w, color=COLORS["dmeho"], label="DMEHO (0%)")
    for i in range(len(regimes)):
        ax2.text(i - 0.5 * w, u1e3[i] + 1.8,  f"{u1e3[i]:.0f}%",  ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=COLORS["unc"])
        ax2.text(i + 0.5 * w, l21e3[i] + 1.8, f"{l21e3[i]:.0f}%", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=COLORS["uncl2"])
        ax2.text(i + 1.5 * w, 1.8,            "0%",               ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=COLORS["dmeho"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(reg_labels)
    ax2.set_ylim(0, 118)
    ax2.set_ylabel("OOD Monotonicity Violation Rate (%)")
    ax2.set_title("(c) Dual-Threshold & L2 Inversion Audit (n = 101)", fontsize=9.8)
    ax2.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.6)
    ax2.grid(axis="y", alpha=0.25)

    save_fig(fig, "Fig3_Monotonicity_Ablation_Surfaces")


def make_fig4_mechanism(df_mech: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))

    ax = axes[0]
    ax.axhline(0.5, color="#666666", ls="--", lw=1.0)
    ax.scatter(df_mech["aridity"], df_mech["vpd_dominance"], c=COLORS["dmeho"], s=42, alpha=0.8, edgecolor="k", lw=0.4)
    z = np.polyfit(df_mech["aridity"], df_mech["vpd_dominance"], 1)
    xs = np.linspace(df_mech["aridity"].min(), df_mech["aridity"].max(), 100)
    ax.plot(xs, np.polyval(z, xs), color=COLORS["unc"], lw=1.8, ls="-", label=f"Linear trend (slope={z[0]:+.2f})")
    ax.set_xlabel("Catchment Aridity Index (PET / P)")
    ax.set_ylabel("VPD Dominance Index $D_{\\mathrm{VPD}}$")
    ax.set_title(f"(a) Atmospheric VPD vs. Soil Moisture Control (n = {len(df_mech)})")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.axhline(0.0, color="#666666", ls="--", lw=1.0)
    colors = [COLORS["dmeho"] if v < 0 else COLORS["jarvis"] for v in df_mech["cross_curv"]]
    ax.scatter(df_mech["aridity"], df_mech["cross_curv"], c=colors, s=42, alpha=0.8, edgecolor="k", lw=0.4)
    ax.set_xlabel("Catchment Aridity Index (PET / P)")
    ax.set_ylabel("Compound Curvature $\\partial^2 f / (\\partial S_{\\mathrm{rel}} \\partial \\mathrm{VPD})$")
    ax.set_title(f"(b) Nonlinear Soil–VPD Interaction Curvature (n = {len(df_mech)})")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    save_fig(fig, "Fig4_Mechanism_Dominance_Curvature")


def make_fig5_offline_pm_sensitivity(df: pd.DataFrame, summary: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))

    # Panel A: Offline PM 3-Term Decomposition (DMEHO by Regime + All-101 Jarvis Comparison)
    ax = axes[0]
    cats = ["Humid\n(DMEHO)", "Trans.\n(DMEHO)", "Water-Lim.\n(DMEHO)", "All 101\n(DMEHO)", "All 101\n(Jarvis)"]
    dem  = [summary[r]["counterfactual_dmeho"]["demand"]["mean"] for r in ("Humid", "Transitional", "WaterLimited", "all_101")] + [summary["all_101"]["counterfactual_jarvis"]["demand"]["mean"]]
    supp = [summary[r]["counterfactual_dmeho"]["stomatal"]["mean"] for r in ("Humid", "Transitional", "WaterLimited", "all_101")] + [summary["all_101"]["counterfactual_jarvis"]["stomatal"]["mean"]]
    net  = [summary[r]["counterfactual_dmeho"]["net_et"]["mean"] for r in ("Humid", "Transitional", "WaterLimited", "all_101")] + [summary["all_101"]["counterfactual_jarvis"]["net_et"]["mean"]]

    x = np.arange(len(cats))
    w = 0.25
    ax.axhline(0.0, color="#333333", lw=1.0)
    ax.axvline(3.5, color="#999999", ls=":", lw=1.1)
    ax.bar(x - w, dem,  width=w, color=COLORS["demand"], label="Aerodynamic Demand (+)")
    ax.bar(x,     supp, width=w, color=COLORS["supp"],   label="Effective VPD Suppression (−)")
    ax.bar(x + w, net,  width=w, color=COLORS["net"],    label="Net Offline VPD ET Effect")
    for i in range(len(cats)):
        ax.text(i - w, dem[i] + 0.35,  f"+{dem[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color=COLORS["demand"], fontweight="bold")
        ax.text(i,     supp[i] - 0.45, f"{supp[i]:.1f}", ha="center", va="top",    fontsize=7.5, color=COLORS["supp"], fontweight="bold")
        ax.text(i + w, net[i] + 0.35,  f"+{net[i]:.1f}", ha="center", va="bottom", fontsize=7.5, color=COLORS["net"], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.4)
    ax.set_ylim(-10.5, 17.5)
    ax.set_ylabel("Offline PM VPD Effect on OOD ET (mm yr⁻¹)")
    ax.set_title("(a) Offline Penman–Monteith VPD Decomposition: DMEHO vs. Jarvis")
    ax.legend(frameon=False, loc="lower right", fontsize=7.8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Net Offline VPD Drought Runoff Impact (DMEHO vs Jarvis across all 101 catchments)
    ax = axes[1]
    ax.axhline(0.0, color="#666666", ls="--", lw=1.0)
    ax.scatter(df["aridity"], df["dq_d_net"], c=COLORS["dmeho"], s=40, alpha=0.82, edgecolor="k", lw=0.35,
               label=f"DMEHO (mean {summary['all_101']['counterfactual_dmeho']['net_q']['mean']:+.2f} mm yr⁻¹)")
    ax.scatter(df["aridity"], df["dq_j_net"], c=COLORS["jarvis"], s=32, alpha=0.60, marker="^", edgecolor="k", lw=0.3,
               label=f"Jarvis (mean {summary['all_101']['counterfactual_jarvis']['net_q']['mean']:+.2f} mm yr⁻¹)")
    ax.set_xlabel("Catchment Aridity Index (PET / P)")
    ax.set_ylabel("Net Offline VPD Runoff Change ΔQ_net (mm yr⁻¹)")
    ax.set_title(f"(b) Net Offline VPD Impact on OOD Drought Runoff (n = {len(df)})")
    ax.legend(frameon=False, loc="lower right", fontsize=8.2)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    save_fig(fig, "Fig5_Counterfactual_VPD_Attribution")


def main():
    df_v3 = pd.read_csv(RES_DIR / "v3_101_comprehensive_results.csv")
    df_mech = pd.read_csv(RES_DIR / "full_101_benchmark_results.csv")
    with open(RES_DIR / "v3_101_comprehensive_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    make_fig1_flowchart()
    make_fig2_ood_benchmark(df_v3, summary)
    make_fig3_surfaces(summary, RES_DIR / "representative_surfaces_101.npz")
    make_fig4_mechanism(df_mech)
    make_fig5_offline_pm_sensitivity(df_v3, summary)
    print("ALL 5 V3.1 SYNCHRONIZED FIGURES GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
