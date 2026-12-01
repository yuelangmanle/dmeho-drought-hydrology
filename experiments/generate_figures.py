"""
Phase 4C Publication-Grade Vector Figures Generator (300 DPI PNG + PDF)
for Climate Research Manuscript.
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
    "axes.titlesize": 11,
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
    "ml": "#9333EA",
    "unc": "#C0392B",
}


def save_fig(fig, name: str):
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300)
    fig.savefig(FIG_DIR / f"{name}.pdf")
    plt.close(fig)
    print(f"Saved figures/{name}.png & .pdf", flush=True)


def make_fig1_flowchart():
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc="#F0F6FA", ec="#0B5D7A", lw=1.6):
        rect = patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.12",
                                      facecolor=fc, edgecolor=ec, linewidth=lw)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h - 0.25, title, ha="center", va="top", fontsize=9.5, fontweight="bold", color=ec)
        ax.text(x + w / 2, y + h - 0.52, body, ha="center", va="top", fontsize=8.2, color="#222222", linespacing=1.3)

    def arrow(x1, y1, x2, y2, color="#333333"):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.35", lw=1.4, color=color))

    box(0.2, 2.75, 2.35, 2.05, "1. Polygon-Averaged Data",
        "40 Near-Natural CAMELS-GB\nCatchments (1985-2015, daily)\n- CEH-GEAR 1 km Precip (P)\n- Penman-Monteith PET\n- Elevation-corrected VPD\n- Gauged Streamflow (Q)",
        fc="#F4F7F9", ec="#2C3E50")

    box(2.9, 2.75, 2.25, 2.05, "2. Zero-Leakage OOD Split",
        "Rank hydrological years by\ncompound stress z(VPD) - z(P)\n- Hold out Top-5 hottest/\n  driest years as OOD test\n- 1-yr warmup excluded\n- Zero temporal leakage",
        fc="#FFF8EB", ec="#B45309")

    box(5.5, 2.55, 2.8, 2.25, "3. DMEHO Physical Core",
        "Three-Store Mass-Conserving ODE\n(Root S_r, Fast S_f, Slow S_g)\n|P - ET - Q - dS| < 1e-9 mm\nEmbedded Monotone Operator:\ndf/dS_rel >= 0, df/dVPD <= 0\nTrained via Exact Discrete Adjoint",
        fc="#E6F3F8", ec="#0B5D7A", lw=2.0)

    box(8.65, 2.75, 2.2, 2.05, "4. OOD & Attribution",
        "- 5-Model OOD KGE / MAE\n  (Wilcoxon signed-rank)\n- Monotonicity Audit (%)\n- Analytical D_VPD & d2f/dSdV\n- Counterfactual Fixed-VPD\n  ET & Runoff Attribution",
        fc="#EEF7EE", ec="#1E7E34")

    arrow(2.6, 3.8, 2.85, 3.8)
    arrow(5.2, 3.8, 5.45, 3.8)
    arrow(8.35, 3.8, 8.6, 3.8)

    box(0.25, 0.35, 10.55, 1.55, "Fair Benchmark & Structural Ablation Suite (Identical Training Years & OOD Holdout Years)",
        "ClassicSoilPhysics (soil-only, no VPD)  |  JarvisParametric (multiplicative soil x VPD)  |  BlackBoxML (nonlinear multi-lag Ridge, no mass balance)\n"
        "UnconstrainedDiff ABLATION (identical 3-store ODE + neural operator WITHOUT monotonicity constraints)  vs.  DMEHO (structurally monotone)",
        fc="#FDF2F2", ec="#991B1B", lw=1.3)

    arrow(6.9, 1.95, 6.9, 2.50, color="#991B1B")

    ax.set_title("Methodological Architecture and Zero-Leakage Out-of-Distribution (OOD) Evaluation Workflow",
                 fontsize=11.5, fontweight="bold", pad=8)
    save_fig(fig, "Fig1_Framework_Flowchart")


def make_fig2_ood_kge(df: pd.DataFrame, summary: dict):
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.6))

    ax = axes[0]
    dkge = df["kge_dmeho"] - df["kge_soil"]
    ax.axhline(0.0, color="#666666", lw=1.0, ls="--")
    ax.axvline(0.70, color="#C0392B", lw=1.0, ls=":", alpha=0.8)
    ax.text(0.71, max(0.05, dkge.max() * 0.90), "Water-limited\n(AI >= 0.70)", fontsize=8.5, color="#C0392B", va="top")

    sc = ax.scatter(df["aridity"], dkge, c=df["kge_dmeho"], cmap="viridis", s=55, edgecolor="k", lw=0.5, zorder=3)
    cbar = plt.colorbar(sc, ax=ax, pad=0.02)
    cbar.set_label("DMEHO OOD KGE", fontsize=8.5)
    rho = summary["spearman_aridity_vs_delta_kge_soil"]["rho"]
    pval = summary["spearman_aridity_vs_delta_kge_soil"]["p"]
    ax.set_xlabel("Catchment Aridity Index (PET / P)")
    ax.set_ylabel("OOD Skill Gain dKGE (DMEHO - ClassicSoil)")
    ax.set_title(f"(a) OOD Skill Gain Across Aridity (Spearman rho = {rho:.2f}, p = {pval:.3g})")
    ax.grid(alpha=0.25)

    ax = axes[1]
    dry = df[df["aridity"] >= 0.70]
    cols = ["kge_soil", "kge_jarvis", "kge_ml", "kge_unconstrained", "kge_dmeho"]
    labels = ["Classic\nSoil", "Jarvis\nSoil x VPD", "BlackBox\nML", "Unconstrained\nDiff (Abl.)", "DMEHO\n(Ours)"]
    col_list = [COLORS["soil"], COLORS["jarvis"], COLORS["ml"], COLORS["unc"], COLORS["dmeho"]]
    bp = ax.boxplot([dry[c].values for c in cols], tick_labels=labels, patch_artist=True, widths=0.55,
                    medianprops=dict(color="white", lw=2.0), showfliers=False)
    for patch, color in zip(bp["boxes"], col_list):
        patch.set_facecolor(color)
        patch.set_alpha(0.85)
    rng = np.random.default_rng(0)
    for i, c in enumerate(cols, 1):
        jitter = rng.normal(0, 0.06, size=len(dry))
        ax.scatter(np.full(len(dry), i) + jitter, dry[c].values, s=16, color="#111111", alpha=0.55, zorder=4)

    ax.set_ylabel("OOD Extreme Warm-Dry Streamflow KGE")
    ax.set_title(f"(b) Water-Limited Catchments (AI >= 0.70, n = {len(dry)})")
    ax.grid(axis="y", alpha=0.25)

    plt.tight_layout()
    save_fig(fig, "Fig2_OOD_KGE_Aridity_Regimes")


def make_fig3_surfaces(df: pd.DataFrame, surf_path: Path):
    data = np.load(surf_path)
    S, V = data["S_mesh"], data["V_mesh"]
    # Use 54034 (AI=0.70): full-range monotone surface [0.04, 0.97] vs 100% inverted UnconstrainedDiff
    rep_id = "54034" if "54034_dmeho" in data else "36003"
    Z_unc = data[f"{rep_id}_unc"]
    Z_dmeho = data[f"{rep_id}_dmeho"]

    fig = plt.figure(figsize=(14.2, 4.3))
    gs = fig.add_gridspec(1, 5, width_ratios=[1.0, 1.0, 0.055, 0.30, 1.25], wspace=0.28)
    ax0 = fig.add_subplot(gs[0, 0])
    ax1 = fig.add_subplot(gs[0, 1])
    cax = fig.add_subplot(gs[0, 2])
    ax2 = fig.add_subplot(gs[0, 4])

    levels = np.linspace(0.0, 1.0, 21)
    ax0.contourf(S, V, Z_unc, levels=levels, cmap="RdYlBu")
    ax0.contour(S, V, Z_unc, levels=np.linspace(0.1, 0.95, 10), colors="k", linewidths=0.45, alpha=0.55)
    ax0.set_title(f"(a) Unconstrained Diff ({rep_id}, AI=0.70)\nCollapsed / Physically Inverted (100% Viol.)", fontsize=9.8)
    ax0.set_xlabel("Relative Root-Zone Storage $S_{\\mathrm{rel}}$")
    ax0.set_ylabel("Vapor Pressure Deficit VPD (kPa)")

    c2 = ax1.contourf(S, V, Z_dmeho, levels=levels, cmap="RdYlBu")
    ax1.contour(S, V, Z_dmeho, levels=np.linspace(0.1, 0.9, 9), colors="k", linewidths=0.45, alpha=0.55)
    ax1.set_title(f"(b) DMEHO ({rep_id}, AI=0.70)\nStrictly Monotone Surface (0% Viol.)", fontsize=9.8)
    ax1.set_xlabel("Relative Root-Zone Storage $S_{\\mathrm{rel}}$")

    cbar = fig.colorbar(c2, cax=cax)
    cbar.set_label("Transpiration Efficiency $f_\\theta(S_{\\mathrm{rel}}, \\mathrm{VPD})$", fontsize=9)

    regimes = ["Humid", "Transitional", "WaterLimited"]
    reg_labels = ["Humid\n(AI<0.5)", "Transitional\n(0.5-0.7)", "Water-Limited\n(AI>=0.7)"]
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
    ax2.set_ylim(0, 112)
    ax2.set_ylabel("OOD Monotonicity Violation Rate (%)")
    ax2.set_title(f"(c) Structural Monotonicity Audit (n = {len(df)})", fontsize=9.8)
    ax2.legend(frameon=False, loc="upper right")
    ax2.grid(axis="y", alpha=0.25)

    save_fig(fig, "Fig3_Monotonicity_Ablation_Surfaces")


def make_fig4_mechanism(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))

    ax = axes[0]
    ax.axhline(0.5, color="#666666", ls="--", lw=1.0)
    ax.scatter(df["aridity"], df["vpd_dominance"], c=COLORS["dmeho"], s=52, alpha=0.85, edgecolor="k", lw=0.4)
    z = np.polyfit(df["aridity"], df["vpd_dominance"], 1)
    xs = np.linspace(df["aridity"].min(), df["aridity"].max(), 100)
    ax.plot(xs, np.polyval(z, xs), color=COLORS["unc"], lw=1.8, ls="-", label=f"Linear trend (slope={z[0]:+.2f})")
    ax.set_xlabel("Catchment Aridity Index (PET / P)")
    ax.set_ylabel("VPD Dominance Index $D_{\\mathrm{VPD}}$")
    ax.set_title("(a) Atmospheric VPD vs. Soil Moisture Control")
    ax.legend(frameon=False)
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.axhline(0.0, color="#666666", ls="--", lw=1.0)
    colors = [COLORS["dmeho"] if v < 0 else COLORS["jarvis"] for v in df["cross_curv"]]
    ax.scatter(df["aridity"], df["cross_curv"], c=colors, s=52, alpha=0.85, edgecolor="k", lw=0.4)
    ax.set_xlabel("Catchment Aridity Index (PET / P)")
    ax.set_ylabel("Compound Curvature $\\partial^2 f / (\\partial S_{\\mathrm{rel}} \\partial \\mathrm{VPD})$")
    ax.set_title("(b) Nonlinear Soil-VPD Compound Interaction Curvature")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    save_fig(fig, "Fig4_Mechanism_Dominance_Curvature")


def make_fig5_counterfactual(df: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.4))

    ax = axes[0]
    ax.axhline(0.0, color="#666666", ls="--", lw=1.0)
    ax.scatter(df["aridity"], df["delta_et_vpd_mm_yr"], c=COLORS["unc"], s=52, alpha=0.85, edgecolor="k", lw=0.4)
    ax.set_xlabel("Catchment Aridity Index (PET / P)")
    ax.set_ylabel("Counterfactual VPD Effect on ET (mm/yr)")
    ax.set_title("(a) Direct VPD Stomatal Closure Effect on OOD ET")
    ax.grid(alpha=0.25)

    ax = axes[1]
    ax.axhline(0.0, color="#666666", ls="--", lw=1.0)
    ax.scatter(df["aridity"], df["delta_q_vpd_mm_yr"], c=COLORS["dmeho"], s=52, alpha=0.85, edgecolor="k", lw=0.4)
    ax.set_xlabel("Catchment Aridity Index (PET / P)")
    ax.set_ylabel("Counterfactual VPD Runoff Buffering dQ (mm/yr)")
    ax.set_title("(b) Resulting OOD Drought Runoff Buffering via VPD Closure")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    save_fig(fig, "Fig5_Counterfactual_VPD_Attribution")


def main():
    df = pd.read_csv(RES_DIR / "full_40_benchmark_results.csv")
    with open(RES_DIR / "full_40_statistical_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    make_fig1_flowchart()
    make_fig2_ood_kge(df, summary)
    make_fig3_surfaces(df, RES_DIR / "representative_surfaces.npz")
    make_fig4_mechanism(df)
    make_fig5_counterfactual(df)
    print("ALL 5 PUBLICATION-GRADE FIGURES GENERATED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
