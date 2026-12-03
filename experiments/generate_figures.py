"""
Figure generation script for the 101-catchment CAMELS-GB drought benchmark (300 DPI PNG and vector PDF).

Visual diversity across all 4 data figures (zero repetitive bar/box clones):
  - Fig 2: (a) True UK Geographic Map of 101 Catchments (lon/lat, colored by AI, sized by inversion)
           (b) Raincloud Plot (half-violin + jittered points + median/IQR) of OOD KGE across 5 models
           (c) Connected Dumbbell Plot of Water-Limited OOD ET MAE & Bias across 4 physical models
  - Fig 3: (a,b) Response Surfaces overlaid with analytical gradient vector fields (quiver arrows)
           (c) 101-Catchment Inversion Barcode Strip + Dual-Threshold / L2 Lollipop Audit
  - Fig 4: Joint Scatter + LOESS/Poly 95% CI Band + Marginal KDE Distributions of D_VPD and Curvature
  - Fig 5: (a) Waterfall Decomposition Chart (Demand -> VPD Suppression -> Net ET: DMEHO vs Jarvis)
           (b) Forest Plot (Mean + 95% Bootstrap CI + IQR) of Net ET & Net Runoff across Regimes
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
RES_DIR = ROOT / "results"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)
TOPO_CSV = Path("/Users/yueliangmanle/Desktop/论文10.19/data/camels_gb/data/CAMELS_GB_topographic_attributes.csv")

# Publication typography and colorblind-safe palette
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.9,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

PAL = {
    "dmeho":  "#0E6BA8",  # deep ocean teal-blue
    "soil":   "#64748B",  # cool slate
    "jarvis": "#D97706",  # warm amber
    "gru":    "#7C3AED",  # royal violet
    "unc":    "#DC2626",  # coral crimson
    "uncl2":  "#7F1D1D",  # dark burgundy
    "demand": "#E07A2F",  # warm orange
    "supp":   "#0D9488",  # emerald teal
    "net":    "#1E293B",  # charcoal navy
    "bg":     "#F8FAFC",
}


def save_fig(fig, name: str):
    fig.savefig(FIG_DIR / f"{name}.png", dpi=300, facecolor="white")
    fig.savefig(FIG_DIR / f"{name}.pdf", facecolor="white")
    plt.close(fig)
    print(f"Saved figures/{name}.png & .pdf", flush=True)


def make_fig2_spatial_raincloud_dumbbell(df: pd.DataFrame, summary: dict):
    """Three-panel composite: UK catchment map, OOD KGE distributions, and water-limited ET error comparison."""
    topo = pd.read_csv(TOPO_CSV)[["gauge_id", "gauge_lat", "gauge_lon"]]
    topo["gauge_id"] = topo["gauge_id"].astype(str)
    dfm = df.copy()
    dfm["gauge_id"] = dfm["gauge_id"].astype(str)
    dfm = dfm.merge(topo, on="gauge_id", how="left")

    fig = plt.figure(figsize=(15.6, 5.3))
    gs = gridspec.GridSpec(1, 3, width_ratios=[1.12, 1.48, 1.08], wspace=0.42)

    # --- Panel (a): Geographic distribution of all 101 UK Benchmark catchments ---
    ax0 = fig.add_subplot(gs[0, 0])
    ax0.set_facecolor("#F4F8FB")
    # Approximate clean GB coastline outline for spatial context
    # Detailed ~70-vertex Great Britain mainland coastline (Land's End -> South Coast -> East Anglia -> Scotland -> Wales)
    gb_lon = [
        -5.71, -5.20, -4.75, -4.15, -3.55, -3.10, -2.45, -1.95, -1.30, -0.80, -0.15,  0.30,  0.95,  1.42,  1.38,
         0.85,  1.15,  1.72,  1.65,  1.15,  0.50,  0.15,  0.32,  0.10, -0.15, -0.55, -1.10, -1.40, -1.55, -1.80,
        -2.10, -2.60, -3.10, -2.65, -2.10, -1.78, -2.05, -2.65, -3.45, -4.05, -3.70, -3.10, -3.08, -3.50, -4.20,
        -4.95, -5.15, -5.35, -5.85, -5.75, -5.35, -5.65, -5.55, -5.15, -4.85, -4.65, -4.95, -5.10, -4.80, -4.30,
        -3.55, -3.50, -3.20, -3.05, -3.35, -4.05, -4.65, -4.35, -4.10, -4.85, -5.30, -5.05, -4.20, -3.55, -3.10,
        -3.65, -4.25, -4.60, -5.20, -5.71
    ]
    gb_lat = [
        50.07, 49.96, 50.25, 50.36, 50.55, 50.68, 50.52, 50.68, 50.78, 50.76, 50.82, 50.77, 51.07, 51.14, 51.38,
        51.48, 51.78, 52.48, 52.78, 52.96, 52.95, 52.82, 53.15, 53.55, 53.75, 54.10, 54.55, 54.85, 55.25, 55.65,
        55.90, 56.02, 56.00, 56.25, 56.65, 57.50, 57.70, 57.68, 57.62, 57.55, 57.85, 58.35, 58.65, 58.60, 58.55,
        58.60, 58.35, 57.90, 57.55, 57.05, 56.55, 56.10, 55.45, 55.65, 55.35, 54.85, 54.65, 54.88, 54.62, 54.85,
        54.95, 54.55, 54.15, 53.75, 53.38, 53.30, 53.25, 52.85, 52.45, 52.08, 51.85, 51.62, 51.65, 51.45, 51.35,
        51.22, 51.18, 50.80, 50.30, 50.07
    ]
    ax0.fill(gb_lon, gb_lat, color="#EAEFF2", edgecolor="#94A3B8", lw=0.9, zorder=1)

    sc = ax0.scatter(
        dfm["gauge_lon"], dfm["gauge_lat"],
        c=dfm["aridity"], cmap="YlOrRd", vmin=0.12, vmax=0.92,
        s=28 + 0.55 * dfm["viol_unc_1e3"], alpha=0.90,
        edgecolor="#1E293B", linewidth=0.55, zorder=3
    )
    cbar = fig.colorbar(sc, ax=ax0, fraction=0.046, pad=0.04, shrink=0.82)
    cbar.set_label("Aridity Index (PET / P)", fontsize=8.5)
    ax0.set_xlim(-6.8, 2.4)
    ax0.set_ylim(49.7, 59.1)
    ax0.set_xlabel("Longitude (°E)")
    ax0.set_ylabel("Latitude (°N)")
    ax0.set_title("(a) 101 UK Benchmark Catchments\n(Color: Aridity; Size: Unc. Inversion)", pad=8)
    ax0.grid(alpha=0.25, ls="--", zorder=0)
    ax0.text(-6.55, 51.15, "Humid West\n($n = 55$)", fontsize=7.6, color="#334155", fontweight="bold")
    ax0.text(0.55, 50.05, "Water-Limited\nSE ($n = 21$)", fontsize=7.5, color="#991B1B", fontweight="bold", ha="center")

    # --- Panel (b): Raincloud Plot (Half-violin + Jitter + Median/IQR) of OOD KGE ---
    ax1 = fig.add_subplot(gs[0, 1])
    models = ["kge_soil", "kge_jarvis", "kge_unc", "kge_dmeho", "kge_gru"]
    m_labels = ["ClassicSoil\n(7p)", "Jarvis\n(8p)", "Unconstrained\nDiff (30p)", "DMEHO\n(30p)", "GRU (3-seed)\nNo Mass Bal."]
    m_colors = [PAL["soil"], PAL["jarvis"], PAL["unc"], PAL["dmeho"], PAL["gru"]]
    rng = np.random.default_rng(42)

    for idx, (col, col_hex) in enumerate(zip(models, m_colors)):
        vals = df[col].values
        vals_clip = vals[(vals >= 0.20) & (vals <= 1.0)]
        kde = gaussian_kde(vals_clip, bw_method=0.32)
        y_grid = np.linspace(max(0.22, vals_clip.min()), 1.0, 180)
        dens = kde(y_grid)
        dens = dens / (dens.max() + 1e-9) * 0.34
        # Right half-violin
        ax1.fill_betweenx(y_grid, idx + 0.04, idx + 0.04 + dens, color=col_hex, alpha=0.32, lw=0)
        ax1.plot(idx + 0.04 + dens, y_grid, color=col_hex, lw=1.1, alpha=0.85)
        # Left jittered raw points
        jitter = rng.uniform(-0.24, -0.05, size=len(vals_clip))
        ax1.scatter(idx + jitter, vals_clip, color=col_hex, s=11, alpha=0.45, edgecolors="none")
        # Median + IQR spine
        q25, med, q75 = np.percentile(vals, [25, 50, 75])
        ax1.plot([idx, idx], [q25, q75], color="#1E293B", lw=2.4, zorder=4)
        ax1.scatter([idx], [med], color="white", edgecolor="#1E293B", s=46, lw=1.6, zorder=5)
        ax1.text(idx + 0.05, med, f"{med:.3f}", va="center", ha="left", fontsize=7.6, fontweight="bold", color="#1E293B")

    ax1.set_xticks(range(len(models)))
    ax1.set_xticklabels(m_labels, fontsize=8.2)
    ax1.set_ylim(0.24, 1.02)
    ax1.set_ylabel("OOD Warm-Dry Daily Streamflow KGE")
    ax1.set_title("(b) OOD Streamflow Skill Distribution (n = 101)\n(Half-Violin Density, Raw Catchments, Median & IQR)", pad=8)
    ax1.grid(axis="y", alpha=0.25, ls="--")

    # --- Panel (c): Water-Limited ET MAE vs Signed Bias Dumbbell Chart ---
    ax2 = fig.add_subplot(gs[0, 2])
    phys_keys = ["soil", "jarvis", "unc", "dmeho"]
    phys_names = ["ClassicSoil", "Jarvis", "Unconstrained\nDiff", "DMEHO"]
    phys_cols = [PAL["soil"], PAL["jarvis"], PAL["unc"], PAL["dmeho"]]
    maes = [summary["WaterLimited"][k]["et_mae"] for k in phys_keys]
    biases = [summary["WaterLimited"][k]["et_bias"] for k in phys_keys]
    y_pos = np.arange(len(phys_keys))

    for y, mae, bias, c in zip(y_pos, maes, biases, phys_cols):
        ax2.plot([bias, mae], [y, y], color=c, lw=2.4, alpha=0.65, zorder=2)
        ax2.scatter([bias], [y], color="white", edgecolor=c, s=70, lw=2.0, zorder=4, marker="D",
                    label="Signed Bias" if y == 0 else None)
        ax2.scatter([mae], [y], color=c, edgecolor="#1E293B", s=85, lw=0.8, zorder=5, marker="o",
                    label="ET MAE" if y == 0 else None)
        ax2.text(mae + 1.0, y, f"{mae:.1f}", va="center", ha="left", fontsize=8.3, fontweight="bold", color=c)
        ax2.text(bias - 1.0, y, f"+{bias:.1f}", va="center", ha="right", fontsize=7.8, color="#475569")

    ax2.axvline(0.0, color="#94A3B8", ls=":", lw=1.0)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(phys_names, fontsize=8.8)
    ax2.set_xlim(-3, 36.5)
    ax2.set_xlabel(r"OOD Water-Balance ET Error vs. $(P - Q_{\mathrm{obs}})$ [$\mathrm{mm\,yr^{-1}}$]")
    ax2.set_title("(c) Water-Limited Regime (n = 21)\nET MAE (●) & Signed Bias (◇)", pad=8)
    ax2.grid(axis="x", alpha=0.25, ls="--")
    # Custom clean legend
    h_mae = plt.Line2D([], [], marker="o", color="w", markerfacecolor="#334155", markersize=7, label="ET MAE")
    h_bias = plt.Line2D([], [], marker="D", color="w", markeredgecolor="#334155", markerfacecolor="w", markeredgewidth=1.6, markersize=6, label="Signed Bias")
    ax2.legend(handles=[h_mae, h_bias], frameon=True, facecolor="white", framealpha=0.92, edgecolor="#E2E8F0", loc="center left", bbox_to_anchor=(0.02, 0.62), fontsize=8.0)

    save_fig(fig, "Fig2_OOD_KGE_Aridity_Regimes")


def make_fig3_vectorfield_barcode_lollipop(df: pd.DataFrame, summary: dict, surf_path: Path):
    """(a,b) Response Surfaces + Analytical Gradient Quiver Arrows; (c) 101-Catchment Barcode + Lollipop Audit."""
    data = np.load(surf_path)
    S, V = data["S_mesh"], data["V_mesh"]
    best_id = "54034"
    Z_unc = data[f"{best_id}_unc"]
    Z_dm  = data[f"{best_id}_dmeho"]

    # Numerical gradient vectors on coarse grid for visual clarity
    dV_u, dS_u = np.gradient(Z_unc, V[:, 0], S[0, :])
    dV_d, dS_d = np.gradient(Z_dm,  V[:, 0], S[0, :])
    sl = slice(4, -3, 7)

    fig = plt.figure(figsize=(16.0, 5.0))
    gs = gridspec.GridSpec(2, 5, width_ratios=[1.05, 1.05, 0.055, 0.44, 1.50], height_ratios=[0.28, 1.0], wspace=0.24, hspace=0.38)

    ax0 = fig.add_subplot(gs[:, 0])
    ax1 = fig.add_subplot(gs[:, 1])
    cax = fig.add_subplot(gs[:, 2])
    ax_bar = fig.add_subplot(gs[0, 4])
    ax_lol = fig.add_subplot(gs[1, 4])

    levels = np.linspace(0.0, 1.0, 21)
    cmap = "RdYlBu"

    # Panel (a): UnconstrainedDiff + Red Quiver Arrows
    ax0.contourf(S, V, Z_unc, levels=levels, cmap=cmap, alpha=0.92)
    ax0.contour(S, V, Z_unc, levels=np.linspace(0.1, 0.9, 9), colors="#1E293B", linewidths=0.4, alpha=0.45)
    # Normalize arrows for clean visual direction
    mag_u = np.hypot(dS_u[sl, sl], dV_u[sl, sl]) + 1e-8
    ax0.quiver(S[sl, sl], V[sl, sl], dS_u[sl, sl] / mag_u, dV_u[sl, sl] / mag_u,
               color="#991B1B", scale=14, width=0.007, headwidth=3.8, alpha=0.9)
    ax0.set_title(rf"(a) UnconstrainedDiff (Gauge {best_id})" + "\n" + r"Arrows Show $\nabla f_\theta$ (100% Inverted)", pad=7)
    ax0.set_xlabel(r"Relative Root-Zone Moisture $S_{\mathrm{rel}}$")
    ax0.set_ylabel("Vapor Pressure Deficit VPD (kPa)")
    ax0.text(0.04, 0.96, r"$\partial f_\theta / \partial S_{\mathrm{rel}} < 0$ (inverted)", transform=ax0.transAxes, va="top", ha="left", fontsize=8.0, fontweight="bold", color="#991B1B", bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#FCA5A5", alpha=0.92))

    # Panel (b): DMEHO + Teal/Navy Quiver Arrows
    cf = ax1.contourf(S, V, Z_dm, levels=levels, cmap=cmap, alpha=0.92)
    ax1.contour(S, V, Z_dm, levels=np.linspace(0.1, 0.9, 9), colors="#1E293B", linewidths=0.4, alpha=0.45)
    mag_d = np.hypot(dS_d[sl, sl], dV_d[sl, sl]) + 1e-8
    ax1.quiver(S[sl, sl], V[sl, sl], dS_d[sl, sl] / mag_d, dV_d[sl, sl] / mag_d,
               color="#0F172A", scale=14, width=0.007, headwidth=3.8, alpha=0.88)
    ax1.set_title(rf"(b) DMEHO (Gauge {best_id})" + "\n" + r"Strictly Monotone $\nabla f_\theta$ (0% Inversion)", pad=7)
    ax1.set_xlabel(r"Relative Root-Zone Moisture $S_{\mathrm{rel}}$")
    ax1.text(0.04, 0.96, r"$\partial f_\theta / \partial S_{\mathrm{rel}} > 0$ (monotone)", transform=ax1.transAxes, va="top", ha="left", fontsize=8.0, fontweight="bold", color="#0F172A", bbox=dict(boxstyle="round,pad=0.25", facecolor="white", edgecolor="#93C5FD", alpha=0.92))

    cbar = fig.colorbar(cf, cax=cax)
    cbar.set_label(r"Effective ET Efficiency $f_\theta(S_{\mathrm{rel}}, \mathrm{VPD})$", fontsize=9.0)

    # Panel (c-top): 101-Catchment Inversion Barcode Strip sorted by Aridity
    df_s = df.sort_values("aridity").reset_index(drop=True)
    strip = np.vstack([df_s["viol_unc_1e3"].values, df_s["viol_uncl2_1e3"].values, df_s["viol_dmeho_1e9"].values])
    im = ax_bar.imshow(strip, aspect="auto", cmap="Reds", vmin=0, vmax=100, interpolation="nearest")
    ax_bar.set_yticks([0, 1, 2])
    ax_bar.set_yticklabels([r"Unc ($10^{-3}$)", r"Unc$_{\mathrm{L2}}$ ($10^{-3}$)", "DMEHO"], fontsize=7.8)
    ax_bar.set_xticks([0, 54, 79, 100])
    ax_bar.set_xticklabels(["AI=0.12", "0.50", "0.70", "0.92"], fontsize=7.6)
    ax_bar.set_title("(c) All-101 Catchment Inversion Barcode (Sorted by Aridity)", fontsize=9.6, pad=5)
    ax_bar.axvline(54.5, color="#1E293B", ls="--", lw=0.9)
    ax_bar.axvline(79.5, color="#1E293B", ls="--", lw=0.9)

    # Panel (c-bottom): Lollipop Audit across Regimes
    regimes = ["Humid", "Transitional", "WaterLimited"]
    r_labels = ["Humid\n(n=55)", "Transitional\n(n=25)", "Water-Limited\n(n=21)"]
    u1e9  = [summary[r]["monotonicity_violations_pct"]["unc_1e9"] for r in regimes]
    u1e3  = [summary[r]["monotonicity_violations_pct"]["unc_1e3"] for r in regimes]
    l21e3 = [summary[r]["monotonicity_violations_pct"]["uncl2_1e3"] for r in regimes]
    dm    = [summary[r]["monotonicity_violations_pct"]["dmeho_1e9"] for r in regimes]

    x = np.arange(len(regimes))
    offsets = [-0.24, -0.08, 0.08, 0.24]
    series = [
        (u1e9,  "#F87171", "o", r"Unc ($10^{-9}$)"),
        (u1e3,  PAL["unc"], "s", r"Unc ($10^{-3}$)"),
        (l21e3, PAL["uncl2"], "^", r"Unc$_{\mathrm{L2}}$ ($10^{-3}$)"),
        (dm,    PAL["dmeho"], "D", "DMEHO (0%)"),
    ]
    for off, (vals, col, mk, lbl) in zip(offsets, series):
        ax_lol.vlines(x + off, 0, vals, color=col, lw=2.2, alpha=0.8)
        ax_lol.scatter(x + off, vals, color=col, s=58, marker=mk, zorder=4, label=lbl, edgecolor="white", lw=0.6)
        for xi, v in zip(x + off, vals):
            if lbl in (r"Unc ($10^{-3}$)", r"Unc$_{\mathrm{L2}}$ ($10^{-3}$)", "DMEHO (0%)"):
                ax_lol.text(xi, v + 3.2, f"{v:.0f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color=col)

    ax_lol.set_xticks(x)
    ax_lol.set_xticklabels(r_labels, fontsize=8.5)
    ax_lol.set_ylim(-2, 118)
    ax_lol.set_ylabel("OOD Inversion Rate (%)")
    ax_lol.set_title("(d) Regime-Mean Dual-Threshold & L2 Audit", fontsize=9.6, pad=5)
    ax_lol.legend(frameon=False, loc="upper left", ncol=2, fontsize=7.6)
    ax_lol.grid(axis="y", alpha=0.25, ls="--")

    save_fig(fig, "Fig3_Monotonicity_Ablation_Surfaces")


def make_fig4_joint_marginal_mechanism(df_mech: pd.DataFrame):
    """Joint scatter + polynomial trend with 95% bootstrap band + right-side marginal KDE distributions."""
    fig = plt.figure(figsize=(12.2, 4.7))
    gs = gridspec.GridSpec(1, 5, width_ratios=[1.2, 0.24, 0.14, 1.2, 0.24], wspace=0.06)

    rng = np.random.default_rng(42)
    ai = df_mech["aridity"].values
    xs = np.linspace(ai.min(), ai.max(), 120)

    # --- Panel (a): VPD Dominance Index D_VPD ---
    ax0 = fig.add_subplot(gs[0, 0])
    ax0_m = fig.add_subplot(gs[0, 1], sharey=ax0)
    y0 = df_mech["vpd_dominance"].values

    # Shaded physical regime zones
    ax0.axhspan(0.5, 1.05, color="#FFF7ED", alpha=0.55, zorder=0)
    ax0.axhspan(-0.05, 0.5, color="#F0F9FF", alpha=0.55, zorder=0)
    ax0.axhline(0.5, color="#64748B", ls="--", lw=1.0, zorder=1)
    ax0.scatter(ai, y0, c=ai, cmap="viridis_r", s=40, alpha=0.85, edgecolor="#1E293B", lw=0.45, zorder=3)

    # Bootstrap linear trend 95% band
    boots = np.array([np.polyval(np.polyfit(ai[idx], y0[idx], 1), xs) for idx in rng.integers(0, len(ai), (500, len(ai)))])
    ax0.fill_between(xs, np.percentile(boots, 2.5, axis=0), np.percentile(boots, 97.5, axis=0), color=PAL["unc"], alpha=0.16, zorder=2)
    z0 = np.polyfit(ai, y0, 1)
    ax0.plot(xs, np.polyval(z0, xs), color=PAL["unc"], lw=2.0, label=f"Trend (slope = {z0[0]:+.2f})", zorder=4)
    ax0.text(0.14, 0.93, "VPD-Dominated Regime", fontsize=8.0, color="#B45309", fontweight="bold")
    ax0.text(0.14, 0.06, "Soil-Moisture-Dominated Regime", fontsize=8.0, color="#0E6BA8", fontweight="bold")
    ax0.set_ylim(-0.02, 1.02)
    ax0.set_xlabel("Catchment Aridity Index (PET / P)")
    ax0.set_ylabel(r"VPD Dominance Index $D_{\mathrm{VPD}}$")
    ax0.set_title("(a) Atmospheric VPD vs. Soil Moisture Control", fontsize=9.8, loc="left", pad=8)
    ax0.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right")
    ax0.grid(alpha=0.22, ls="--")

    # Marginal KDE for Panel (a)
    kde0 = gaussian_kde(y0)
    yg0 = np.linspace(0, 1, 150)
    ax0_m.fill_betweenx(yg0, 0, kde0(yg0), color=PAL["dmeho"], alpha=0.35)
    ax0_m.plot(kde0(yg0), yg0, color=PAL["dmeho"], lw=1.4)
    ax0_m.axhline(np.median(y0), color="#1E293B", ls=":", lw=1.1)
    ax0_m.set_xticks([]); plt.setp(ax0_m.get_yticklabels(), visible=False)
    ax0_m.spines["bottom"].set_visible(False)
    ax0_m.set_title("KDE", fontsize=8.5, fontweight="normal", color="#475569")

    # --- Panel (b): Second-Order Compound Curvature ---
    ax1 = fig.add_subplot(gs[0, 3])
    ax1_m = fig.add_subplot(gs[0, 4], sharey=ax1)
    y1 = df_mech["cross_curv"].values

    ax1.axhline(0.0, color="#64748B", ls="--", lw=1.0, zorder=1)
    cols1 = [PAL["dmeho"] if v < 0 else PAL["jarvis"] for v in y1]
    ax1.scatter(ai, y1, c=cols1, s=40, alpha=0.85, edgecolor="#1E293B", lw=0.45, zorder=3)
    boots1 = np.array([np.polyval(np.polyfit(ai[idx], y1[idx], 1), xs) for idx in rng.integers(0, len(ai), (500, len(ai)))])
    ax1.fill_between(xs, np.percentile(boots1, 2.5, axis=0), np.percentile(boots1, 97.5, axis=0), color="#334155", alpha=0.14, zorder=2)
    z1 = np.polyfit(ai, y1, 1)
    ax1.plot(xs, np.polyval(z1, xs), color="#334155", lw=1.8, ls="-", label=f"Trend (slope = {z1[0]:+.2f})", zorder=4)
    ax1.set_xlabel("Catchment Aridity Index (PET / P)")
    ax1.set_ylabel(r"Compound Curvature $\partial^2 f_\theta / (\partial S_{\mathrm{rel}}\,\partial \mathrm{VPD})$")
    ax1.set_ylim(-0.08, 1.56)
    ax1.set_title("(b) Nonlinear Soil–VPD Interaction Curvature", fontsize=9.8, loc="left", pad=8)
    ax1.legend(frameon=True, facecolor="white", framealpha=0.90, edgecolor="none", loc="upper right")
    ax1.grid(alpha=0.22, ls="--")

    kde1 = gaussian_kde(y1)
    yg1 = np.linspace(y1.min(), y1.max(), 150)
    ax1_m.fill_betweenx(yg1, 0, kde1(yg1), color=PAL["jarvis"], alpha=0.35)
    ax1_m.plot(kde1(yg1), yg1, color=PAL["jarvis"], lw=1.4)
    ax1_m.axhline(0.0, color="#64748B", ls="--", lw=1.0)
    ax1_m.set_xticks([]); plt.setp(ax1_m.get_yticklabels(), visible=False)
    ax1_m.spines["bottom"].set_visible(False)
    ax1_m.set_title("KDE", fontsize=8.5, fontweight="normal", color="#475569")

    save_fig(fig, "Fig4_Mechanism_Dominance_Curvature")


def make_fig5_waterfall_and_forest(df: pd.DataFrame, summary: dict):
    """(a) Side-by-Side Waterfall Decomposition (DMEHO vs Jarvis); (b) Forest Plot with 95% Bootstrap CI & IQR."""
    fig = plt.figure(figsize=(14.8, 5.1))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.16, 1.12], wspace=0.52)

    # --- Panel (a): Waterfall Chart comparing DMEHO vs Jarvis (All 101 Catchments) ---
    ax0 = fig.add_subplot(gs[0, 0])
    dm = summary["all_101"]["counterfactual_dmeho"]
    jv = summary["all_101"]["counterfactual_jarvis"]

    # DMEHO waterfall bars at x = 0, 1, 2; Jarvis waterfall bars at x = 4, 5, 6
    d_dem, d_sup, d_net = dm["demand"]["mean"], dm["stomatal"]["mean"], dm["net_et"]["mean"]
    j_dem, j_sup, j_net = jv["demand"]["mean"], jv["stomatal"]["mean"], jv["net_et"]["mean"]

    def draw_waterfall(ax, x0, dem, sup, net, title_lbl, pct_lbl):
        w = 0.62
        # Bar 1: Demand (0 -> dem)
        ax.bar(x0, dem, width=w, bottom=0, color=PAL["demand"], edgecolor="#1E293B", lw=0.7, alpha=0.90)
        ax.text(x0, dem + 0.35, f"+{dem:.2f}", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color=PAL["demand"])
        # Connector 1->2
        ax.plot([x0 + w / 2, x0 + 1 - w / 2], [dem, dem], color="#64748B", ls="--", lw=1.0)
        # Bar 2: Suppression (dem -> dem + sup)
        ax.bar(x0 + 1, abs(sup), width=w, bottom=dem + sup, color=PAL["supp"], edgecolor="#1E293B", lw=0.7, alpha=0.90)
        ax.text(x0 + 1, dem + sup - 0.45, f"{sup:.2f}\n({pct_lbl})", ha="center", va="top", fontsize=7.9, fontweight="bold", color=PAL["supp"])
        # Connector 2->3
        ax.plot([x0 + 1 + w / 2, x0 + 2 - w / 2], [net, net], color="#64748B", ls="--", lw=1.0)
        # Bar 3: Net ET (0 -> net)
        ax.bar(x0 + 2, net, width=w, bottom=0, color=PAL["net"], edgecolor="#1E293B", lw=0.7, alpha=0.90)
        ax.text(x0 + 2, net + 0.35, f"+{net:.2f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color=PAL["net"])
        # Group header
        ax.text(x0 + 1, 15.2, title_lbl, ha="center", va="center", fontsize=9.2, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.28", facecolor="#F1F5F9", edgecolor="#CBD5E1"))

    draw_waterfall(ax0, 0, d_dem, d_sup, d_net, "DMEHO (Flexible Monotone)", "−41.5% offset")
    draw_waterfall(ax0, 3.8, j_dem, j_sup, j_net, "Jarvis (Single-Parameter γ)", "−10.7% offset")

    ax0.axvline(2.9, color="#94A3B8", ls=":", lw=1.2)
    ax0.axhline(0.0, color="#1E293B", lw=0.9)
    ax0.set_xticks([0, 1, 2, 3.8, 4.8, 5.8])
    ax0.set_xticklabels(["Demand\n(+)", "VPD Supp.\n(−)", "Net ET\n(ΔET)", "Demand\n(+)", "VPD Supp.\n(−)", "Net ET\n(ΔET)"], fontsize=8.2)
    ax0.set_ylim(-1.0, 16.8)
    ax0.set_ylabel(r"Offline Penman–Monteith ET Change ($\mathrm{mm\,yr^{-1}}$)")
    ax0.set_title("(a) Waterfall Decomposition of Warm-Dry VPD Impact (n = 101)", pad=10)
    ax0.grid(axis="y", alpha=0.22, ls="--")

    # --- Panel (b): Forest Plot with 95% Bootstrap CI & IQR across Regimes ---
    ax1 = fig.add_subplot(gs[0, 1])
    rows_spec = [
        ("Jarvis — All (n=101)",      summary["all_101"]["counterfactual_jarvis"],     PAL["jarvis"]),
        ("DMEHO — Water-Lim. (n=21)", summary["WaterLimited"]["counterfactual_dmeho"], "#0369A1"),
        ("DMEHO — Trans. (n=25)",     summary["Transitional"]["counterfactual_dmeho"], "#0284C7"),
        ("DMEHO — Humid (n=55)",      summary["Humid"]["counterfactual_dmeho"],        "#0EA5E9"),
        ("DMEHO — All (n=101)",       summary["all_101"]["counterfactual_dmeho"],      PAL["dmeho"]),
    ]

    ax1.axvline(0.0, color="#1E293B", ls="--", lw=1.1, zorder=1)
    y_idx = np.arange(len(rows_spec))
    for y, (lbl, cf_dict, col) in zip(y_idx, rows_spec):
        # Net ET (upper track +0.16)
        et_m = cf_dict["net_et"]["mean"]
        et_lo, et_hi = cf_dict["net_et"]["ci95"]
        ax1.plot([et_lo, et_hi], [y + 0.16, y + 0.16], color=PAL["demand"], lw=3.0, solid_capstyle="round", zorder=3)
        ax1.scatter([et_m], [y + 0.16], color=PAL["demand"], edgecolor="#1E293B", s=62, lw=0.8, zorder=4,
                    label=r"Net ET $\Delta\mathrm{ET}_{\mathrm{net}}$ (95% CI)" if y == 0 else None)
        ax1.text(et_hi + 0.45, y + 0.16, f"+{et_m:.2f}", va="center", ha="left", fontsize=7.9, fontweight="bold", color=PAL["demand"])

        # Net Runoff (lower track -0.16)
        q_m = cf_dict["net_q"]["mean"]
        q_lo, q_hi = cf_dict["net_q"]["ci95"]
        ax1.plot([q_lo, q_hi], [y - 0.16, y - 0.16], color=PAL["dmeho"], lw=3.0, solid_capstyle="round", zorder=3)
        ax1.scatter([q_m], [y - 0.16], color=PAL["dmeho"], edgecolor="#1E293B", s=62, lw=0.8, marker="s", zorder=4,
                    label=r"Net Runoff $\Delta Q_{\mathrm{net}}$ (95% CI)" if y == 0 else None)
        ax1.text(q_lo - 0.45, y - 0.16, f"{q_m:.2f}", va="center", ha="right", fontsize=7.9, fontweight="bold", color=PAL["dmeho"])

    ax1.set_yticks(y_idx)
    ax1.set_yticklabels([r[0] for r in rows_spec], fontsize=8.6)
    ax1.set_xlim(-11.2, 18.2)
    ax1.set_xlabel(r"Mean Annual Flux Response & 95% Bootstrap CI ($\mathrm{mm\,yr^{-1}}$)")
    ax1.set_title("(b) Forest Plot of Net Drought ET & Runoff Responses", pad=10)
    ax1.legend(frameon=False, loc="lower right", fontsize=8.0)
    ax1.grid(axis="x", alpha=0.22, ls="--")

    save_fig(fig, "Fig5_Counterfactual_VPD_Attribution")


def main():
    df_v3 = pd.read_csv(RES_DIR / "v3_101_comprehensive_results.csv")
    df_mech = pd.read_csv(RES_DIR / "full_101_benchmark_results.csv")
    with open(RES_DIR / "v3_101_comprehensive_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    make_fig2_spatial_raincloud_dumbbell(df_v3, summary)
    make_fig3_vectorfield_barcode_lollipop(df_v3, summary, RES_DIR / "representative_surfaces_101.npz")
    make_fig4_joint_marginal_mechanism(df_mech)
    make_fig5_waterfall_and_forest(df_v3, summary)
    print("Generated Figures 2-5 successfully.")


if __name__ == "__main__":
    main()
