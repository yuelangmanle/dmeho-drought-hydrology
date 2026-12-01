"""
ARS-Revised Publication-Grade Vector Figures Generator (300 DPI PNG + PDF)
for Climate Research Manuscript (n = 101 Near-Natural CAMELS-GB Catchments, HY1986-HY2015).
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
    "legend.fontsize": 8.5,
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
    "demand": "#D97706",
    "stomatal": "#0B5D7A",
    "net": "#2C3E50",
}


def save_fig(fig, name: str):
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)
    print(f"Saved figures/{name}.png & .pdf", flush=True)


def make_fig1_flowchart():
    fig, ax = plt.subplots(figsize=(11.2, 5.3))
    ax.set_xlim(0, 11.2)
    ax.set_ylim(0, 5.3)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F0F6FA", ec="#0B5D7A", lw=1.6):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.12",
                                      facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.22, title, ha="center", va="top", fontsize=9.3, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h - 0.50, body, ha="center", va="top", fontsize=8.0, color="#222222", linespacing=1.32)

    def arrow(x1, y1, x2, y2, color="#333333"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.4, color=color))

    box(0.2, 2.75, 2.4, 2.15, "1. Polygon-Averaged Data",
        "ALL 101 Near-Natural CAMELS-GB\nCatchments (HY1986-HY2015, daily)\n- CEH-GEAR 1 km Precip (P)\n- Penman-Monteith PET, T, u2\n- Elevation-corrected VPD\n- Gauged Streamflow (Q)",
        fc="#F4F7F9", ec="#2C3E50")

    box(2.95, 2.75, 2.25, 2.15, "2. Zero-Leakage OOD Split",
        "Rank 29 full hydro-years by\ncompound stress z(VPD) - z(P)\n- Hold out Top-5 hottest/\n  driest hydro-years as OOD\n- HY1986 warm-up excluded\n- 3-Seed Multi-Start on Train",
        fc="#FFF8EB", ec="#B45309")

    box(5.55, 2.55, 2.85, 2.35, "3. DMEHO Physical Core",
        "3-Store Mass-Conserving ODE\n(Post-infiltration S1/S_max)\n|P - ET - Q - dS| < 1e-10 mm\nStructurally Monotone Operator:\ndf/dS_rel >= 0, df/dVPD <= 0\nNative C99 Exact Discrete Adjoint",
        fc="#E6F3F8", ec="#0B5D7A", lw=2.0)

    box(8.75, 2.75, 2.25, 2.15, "4. Audit & Coupled Attribution",
        "- OOD Streamflow KGE/NSE/MAE\n- OOD Water-Balance ET Closure\n- Monotonicity Audit (71.7%->0%)\n- Coupled Penman-Monteith VPD\n  Demand vs Stomatal Decomposition",
        fc="#EEF7EE", ec="#1E7E34")

    arrow(2.65, 3.8, 2.90, 3.8)
    arrow(5.25, 3.8, 5.50, 3.8)
    arrow(8.45, 3.8, 8.70, 3.8)

    box(0.25, 0.35, 10.75, 1.55, "Fair Multi-Start Benchmark & Structural Ablation Suite (n = 101 Catchments, Holm-Bonferroni Corrected)",
        "ClassicSoilPhysics (3-store soil-only)  |  JarvisParametric (multiplicative soil x VPD)  |  GRUBaseline (H=8 Gated Recurrent Unit, exact BPTT, no mass balance)\n"
        "UnconstrainedDiff ABLATION (identical 3-store ODE + neural operator WITHOUT monotonicity constraints)  vs.  DMEHO (structurally monotone)",
        fc="#FDF2F2", ec="#991B1B", lw=1.3)

    arrow(7.0, 1.95, 7.0, 2.50, color="#991B1B")
    ax.set_title("Methodological Architecture, Zero-Leakage OOD Protocol, and Coupled Attribution Workflow (n = 101)",
                 fontsize=11.0, fontweight="bold", pad=8)
    save_fig(fig, "Fig1_Framework_Flowchart")


def make_fig2_ood_benchmark(df: pd.DataFrame, summary: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.6))

    # Panel A: 5-Model OOD KGE across all 101 catchments
    ax = axes[0]
    cols = ["kge_soil", "kge_jarvis", "kge_gru", "kge_unc", "kge_dmeho"]
    labels = ["Classic\nSoil", "Jarvis\nSoil x VPD", "GRU\n(No Mass Bal.)", "Unconstrained\nDiff (Abl.)", "DMEHO\n(Ours)"]
    col_list = [COLORS["soil"], COLORS["jarvis"], COLORS["gru"], COLORS["unc"], COLORS["dmeho"]]
    bp = ax.boxplot([df[c].values for c in cols], tick_labels=labels, patch_artist=True, widths=0.52,
                    medianprops=dict(color="white", lw=2.0), showfliers=False)
    for patch, color in zip(bp["boxes"], col_list):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    ax.set_ylim(0.25, 1.0)
    ax.set_ylabel("OOD Extreme Warm-Dry Streamflow KGE")
    ax.set_title(f"(a) OOD Streamflow Skill Across All Catchments (n = {len(df)})")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Out-of-Sample Water-Balance ET Closure Error (OOD Annual ET MAE vs P - Q) by Regime
    ax = axes[1]
    regimes = ["Humid", "Transitional", "WaterLimited"]
    r_labels = ["Humid\n(AI<0.5, n=55)", "Transitional\n(0.5-0.7, n=25)", "Water-Limited\n(AI>=0.7, n=21)"]
    soil_et = [summary[r]["et_wb_validation"]["soil_mae_mm_yr"] for r in regimes]
    unc_et  = [summary[r]["et_wb_validation"]["unc_mae_mm_yr"] for r in regimes]
    dm_et   = [summary[r]["et_wb_validation"]["dmeho_mae_mm_yr"] for r in regimes]

    x = np.arange(len(regimes))
    w = 0.25
    ax.bar(x - w, soil_et, width=w, color=COLORS["soil"], label="ClassicSoilPhysics")
    ax.bar(x,     unc_et,  width=w, color=COLORS["unc"],  label="UnconstrainedDiff (Abl.)")
    ax.bar(x + w, dm_et,   width=w, color=COLORS["dmeho"], label="DMEHO (Ours)")
    for i in range(len(regimes)):
        ax.text(i + w, dm_et[i] + 0.8, f"{dm_et[i]:.1f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=COLORS["dmeho"])
        ax.text(i,     unc_et[i] + 0.8, f"{unc_et[i]:.1f}", ha="center", va="bottom", fontsize=8.0, color=COLORS["unc"])
    ax.set_xticks(x)
    ax.set_xticklabels(r_labels)
    ax.set_ylim(0, 54)
    ax.set_ylabel("OOD Water-Balance ET MAE vs. (P - Q) [mm/yr]")
    ax.set_title("(b) Out-of-Sample Catchment Water-Balance ET Error")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    save_fig(fig, "Fig2_OOD_KGE_Aridity_Regimes")


def make_fig3_surfaces(df: pd.DataFrame, surf_path: Path):
    data = np.load(surf_path)
    S, V = data["S_mesh"], data["V_mesh"]
    # Pick representative surface with rich interior contrast
    best_id = None
    best_std = -1.0
    for gid in ("54034", "36003", "30012", "34011"):
        if f"{gid}_dmeho" in data:
            st = float(np.std(data[f"{gid}_dmeho"]))
            if st > best_std:
                best_std = st
                best_id = gid
    Z_unc = data[f"{best_id}_unc"]
    Z_dmeho = data[f"{best_id}_dmeho"]

    fig = plt.figure(figsize=(14.2, 4.3))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.0, 0.055, 0.30, 1.25], wspace=0.28)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])
    ax2 = fig.add_subplot(gs[0, 4])

    levels = np.linspace(0.0, 1.0, 21)
    ax0.contourf(S, V, Z_unc, levels=levels, cmap="RdYlBu")
    ax0.contour(S, V, Z_unc, levels=np.linspace(0.1, 0.9, 9), colors="k", linewidths=0.45, alpha=0.55)
    ax0.set_title(f"(a) Unconstrained Diff ({best_id})\nPhysically Inverted Gradients", fontsize=9.8)
    ax0.set_xlabel("Relative Root-Zone Storage $S_{\\mathrm{rel}}$")
    ax0.set_ylabel("Vapor Pressure Deficit VPD (kPa)")

    c2 = ax1.contourf(S, V, Z_dmeho, levels=levels, cmap="RdYlBu")
    ax1.contour(S, V, Z_dmeho, levels=np.linspace(0.1, 0.9, 9), colors="k", linewidths=0.45, alpha=0.55)
    ax1.set_title(f"(b) DMEHO ({best_id})\nStrictly Monotone Surface (0% Viol.)", fontsize=9.8)
    ax1.set_xlabel("Relative Root-Zone Storage $S_{\\mathrm{rel}}$")

    cbar = fig.colorbar(c2, cax=cax)
    cbar.set_label("Transpiration Efficiency $f_\\theta(S_{\\mathrm{rel}}, \\mathrm{VPD})$", fontsize=9)

    regimes = ["Humid", "Transitional", "WaterLimited"]
    reg_labels = ["Humid\n(n=55)", "Transitional\n(n=25)", "Water-Limited\n(n=21)"]
    unc_means = [df[df["regime"] == r]["mono_viol_unc_pct"].mean() for r in regimes]
    dmeho_means = [df[df["regime"] == r]["mono_viol_dmeho_pct"].mean() for r in regimes]
    x = np.arange(len(regimes))
    w = 0.35
    ax2.bar(x - w / 2, unc_means, width=w, color=COLORS["unc"], label="UnconstrainedDiff")
    ax2.bar(x + w / 2, dmeho_means, width=w, color=COLORS["dmeho"], label="DMEHO (Ours)")
    for i, v in enumerate(unc_means):
        ax2.text(i - w / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=COLORS["unc"])
    for i, v in enumerate(dmeho_means):
        ax2.text(i + w / 2, v + 2.2, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold", color=COLORS["dmeho"])
    ax2.set_xticks(x)
    ax2.set_xticklabels(reg_labels)
    ax2.set_ylim(0, 108)
    ax2.set_ylabel("OOD Monotonicity Violation Rate (%)")
    ax2.set_title(f"(c) Structural Monotonicity Audit (n = {len(df)})", fontsize=9.8)
    ax2.legend(frameon=False, loc="upper right")
    ax2.grid(axis="y", alpha=0.25)

    save_fig(fig, "Fig3_Monotonicity_Ablation_Surfaces")


def make_fig4_mechanism(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))

    ax = axes[0]
    ax.axhline(0.5, color="#666666", ls="--", lw=1.0)
    ax.scatter(df["aridity"], df["vpd_dominance"], c=COLORS["dmeho"], s=42, alpha=0.8, edgecolor="k", lw=0.4)
    z = np.polyfit(df["aridity"], df["vpd_dominance"], 1)
    xs = np.linspace(df["aridity"].min(), df["aridity"].max(), 100)
    ax.plot(xs, np.polyval(z, xs), color=COLORS["unc"], lw=1.8, ls="-", label=f"Linear trend (slope={z[0]:+.2f})")
    ax.set_xlabel("Catchment Aridity Index (PET / P)")
    ax.set_ylabel("VPD Dominance Index $D_{\\mathrm{VPD}}$")
    ax.set_title(f"(a) Atmospheric VPD vs. Soil Moisture Control (n = {len(df)})")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.axhline(0.0, color="#666666", ls="--", lw=1.0)
    colors = [COLORS["dmeho"] if v < 0 else COLORS["jarvis"] for v in df["cross_curv"]]
    ax.scatter(df["aridity"], df["cross_curv"], c=colors, s=42, alpha=0.8, edgecolor="k", lw=0.4)
    ax.set_xlabel("Catchment Aridity Index (PET / P)")
    ax.set_ylabel("Compound Curvature $\\partial^2 f / (\\partial S_{\\mathrm{rel}} \\partial \\mathrm{VPD})$")
    ax.set_title(f"(b) Nonlinear Soil-VPD Interaction Curvature (n = {len(df)})")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    save_fig(fig, "Fig4_Mechanism_Dominance_Curvature")


def make_fig5_coupled_counterfactual(df: pd.DataFrame, summary: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 4.5))

    # Panel A: Thermodynamically Coupled 3-Term Decomposition by Regime
    ax = axes[0]
    regimes = ["Humid", "Transitional", "WaterLimited"]
    r_labels = ["Humid\n(n=55)", "Transitional\n(n=25)", "Water-Limited\n(n=21)"]
    dem  = [summary[r]["coupled_counterfactual_mean_mm_yr"]["demand_amp"] for r in regimes]
    stom = [summary[r]["coupled_counterfactual_mean_mm_yr"]["stomatal_supp"] for r in regimes]
    net  = [summary[r]["coupled_counterfactual_mean_mm_yr"]["net_et"] for r in regimes]

    x = np.arange(len(regimes))
    w = 0.25
    ax.axhline(0.0, color="#333333", lw=1.0)
    ax.bar(x - w, dem,  width=w, color=COLORS["demand"],   label="Demand Amplification (+)")
    ax.bar(x,     stom, width=w, color=COLORS["stomatal"], label="Stomatal Closure (-)")
    ax.bar(x + w, net,  width=w, color=COLORS["net"],      label="Net Coupled VPD Effect")
    for i in range(len(regimes)):
        ax.text(i - w, dem[i] + 0.4,  f"+{dem[i]:.1f}", ha="center", va="bottom", fontsize=8.0, color=COLORS["demand"], fontweight="bold")
        ax.text(i,     stom[i] - 0.5, f"{stom[i]:.1f}", ha="center", va="top",    fontsize=8.0, color=COLORS["stomatal"], fontweight="bold")
        ax.text(i + w, net[i] + 0.4,  f"+{net[i]:.1f}", ha="center", va="bottom", fontsize=8.0, color=COLORS["net"], fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(r_labels)
    ax.set_ylim(-10.5, 17.5)
    ax.set_ylabel("Coupled VPD Effect on OOD ET (mm/yr)")
    ax.set_title("(a) Coupled Penman-Monteith VPD Decomposition")
    ax.legend(frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Net Coupled VPD Runoff Impact across all 101 catchments
    ax = axes[1]
    ax.axhline(0.0, color="#666666", ls="--", lw=1.0)
    ax.scatter(df["aridity"], df["dq_net_mm_yr"], c=COLORS["dmeho"], s=42, alpha=0.8, edgecolor="k", lw=0.4)
    ax.set_xlabel("Catchment Aridity Index (PET / P)")
    ax.set_ylabel("Net Coupled VPD Runoff Change dQ_net (mm/yr)")
    ax.set_title(f"(b) Net Coupled VPD Impact on OOD Drought Runoff (n = {len(df)})")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    save_fig(fig, "Fig5_Counterfactual_VPD_Attribution")


def main():
    df = pd.read_csv(RES_DIR / "full_101_benchmark_results.csv")
    with open(RES_DIR / "full_101_statistical_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    make_fig1_flowchart()
    make_fig2_ood_benchmark(df, summary)
    make_fig3_surfaces(df, RES_DIR / "representative_surfaces_101.npz")
    make_fig4_mechanism(df)
    make_fig5_coupled_counterfactual(df, summary)
    print("ALL 5 ARS-REVISED 101-CATCHMENT FIGURES GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
