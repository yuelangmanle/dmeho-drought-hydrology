"""
Pure Vector Publication-Grade Fig 1 Conceptual Mechanism & Graphical Abstract
(300 DPI PNG + Vector PDF + Pure Editable SVG — ZERO watermark, ZERO raster).
Faithfully adopts the approved 3D watershed cutaway + dual 3D surface comparison layout.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.path import Path as MPath
import matplotlib.patches as mpatches

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "svg.fonttype": "none",  # keep all text editable in SVG!
    "pdf.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "figure.facecolor": "white",
})


def draw_tree(ax, x, y, s=1.0, c1="#2E6B3E", c2="#3E824F"):
    ax.plot([x, x], [y, y + 0.22 * s], color="#5C4033", lw=1.6 * s, zorder=5)
    ax.add_patch(Circle((x, y + 0.30 * s), 0.16 * s, facecolor=c1, edgecolor="#1E4A2A", lw=0.5, zorder=6))
    ax.add_patch(Circle((x - 0.10 * s, y + 0.24 * s), 0.12 * s, facecolor=c2, edgecolor="#1E4A2A", lw=0.4, zorder=6))
    ax.add_patch(Circle((x + 0.10 * s, y + 0.25 * s), 0.11 * s, facecolor=c1, edgecolor="#1E4A2A", lw=0.4, zorder=6))


def draw_pine(ax, x, y, s=1.0, col="#2F6A40"):
    ax.plot([x, x], [y, y + 0.12 * s], color="#5C4033", lw=1.3 * s, zorder=5)
    for k, (dy, w, h) in enumerate([(0.10, 0.14, 0.22), (0.22, 0.11, 0.20), (0.33, 0.08, 0.16)]):
        tri = Polygon([(x - w * s, y + dy * s), (x + w * s, y + dy * s), (x, y + (dy + h) * s)],
                      facecolor=col, edgecolor="#1C4528", lw=0.4, zorder=6 + k)
        ax.add_patch(tri)


def draw_fig1():
    fig = plt.figure(figsize=(13.8, 7.2), facecolor="white")
    # Left panel: 3D Watershed Cutaway Mechanism (x: 0..10, y: 0..6.5)
    ax = fig.add_axes([0.02, 0.04, 0.65, 0.92])
    ax.set_xlim(0, 10.0)
    ax.set_ylim(-0.42, 6.6)
    ax.axis("off")

    # --- Subtle warm VPD atmospheric plume behind hills ---
    for i, alpha in enumerate([0.06, 0.08, 0.10, 0.12]):
        dx = i * 0.18
        plume = Polygon([
            (2.8 + dx, 3.6), (6.8 - dx, 3.6), (6.2 - dx * 0.7, 5.9), (3.4 + dx * 0.7, 5.9)
        ], facecolor="#F59E0B", edgecolor="none", alpha=alpha, zorder=0)
        ax.add_patch(plume)

    # Wavy rising VPD heat lines
    for x0 in [3.55, 4.15, 4.75, 5.35, 5.95]:
        ys = np.linspace(3.9, 5.72, 60)
        xs = x0 + 0.09 * np.sin((ys - 3.9) * 5.0)
        ax.plot(xs, ys, color="#E07A2F", lw=2.2, alpha=0.38, zorder=1)
        ax.annotate("", xy=(xs[-1], ys[-1] + 0.14), xytext=(xs[-3], ys[-3]),
                    arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.28", color="#E07A2F", alpha=0.45, lw=1.8), zorder=1)

    # --- 3D Watershed Surface (Isometric Cutaway) ---
    # Back green hills
    base_green = Polygon([(0.7, 3.0), (1.8, 3.65), (3.1, 3.95), (4.5, 4.05), (6.0, 4.25), (7.6, 3.95), (9.1, 3.55), (7.9, 2.45), (6.0, 1.45), (3.0, 1.95)],
                         facecolor="#8BB264", edgecolor="#4B6B33", lw=0.9, zorder=1)
    ax.add_patch(base_green)
    hill_left = Polygon([(0.7, 3.0), (1.8, 3.65), (3.1, 3.95), (4.5, 4.05), (4.9, 3.25), (3.4, 2.45), (0.7, 3.0)],
                        facecolor="#82AA5B", edgecolor="#4B6B33", lw=0.7, zorder=2)
    hill_right = Polygon([(4.5, 4.05), (6.0, 4.25), (7.6, 3.95), (9.1, 3.55), (7.9, 2.45), (5.2, 2.25), (4.5, 4.05)],
                         facecolor="#769E52", edgecolor="#4B6B33", lw=0.9, zorder=2)
    valley_mid = Polygon([(0.7, 3.0), (3.6, 2.55), (5.2, 2.25), (7.9, 2.45), (6.0, 1.45), (3.0, 1.95)],
                         facecolor="#94BA6B", edgecolor="#4B6B33", lw=0.8, zorder=3)
    ax.add_patch(hill_left)
    ax.add_patch(hill_right)
    ax.add_patch(valley_mid)

    # Winding river channel through valley to outlet pool
    river_pts = [
        (4.75, 3.95), (4.92, 3.60), (4.65, 3.25), (5.15, 2.85), (4.70, 2.45),
        (5.40, 2.05), (5.85, 1.72), (5.10, 1.50), (4.20, 1.68), (4.55, 2.05),
        (4.25, 2.50), (4.65, 2.85), (4.35, 3.25), (4.68, 3.60), (4.65, 3.95)
    ]
    ax.add_patch(Polygon(river_pts, facecolor="#6EA8C4", edgecolor="#386E8C", lw=0.9, zorder=4))

    # Forest cluster on left slope & sparse pines on right hill
    for (tx, ty, ts) in [(1.15, 3.10, 1.05), (1.60, 3.30, 1.15), (2.10, 3.45, 1.05),
                         (2.60, 3.55, 1.10), (1.90, 2.95, 1.15), (2.45, 3.10, 1.05),
                         (2.95, 3.20, 1.15), (3.35, 3.30, 0.95), (1.40, 2.85, 0.95)]:
        draw_tree(ax, tx, ty, ts)
    for (px, py, ps) in [(6.1, 3.70, 0.72), (6.4, 3.82, 0.78), (6.7, 3.68, 0.68), (7.0, 3.75, 0.72)]:
        draw_pine(ax, px, py, ps)

    # --- Front-Left Subsurface Cutaway (3 Mass-Conserving Stores) ---
    # Layer 1: Root Zone (brown soil)
    root_left = Polygon([(0.7, 3.0), (3.0, 1.95), (6.0, 1.45), (6.0, 1.00), (3.0, 1.50), (0.7, 2.48)],
                        facecolor="#8B5E3C", edgecolor="#5A3B22", lw=0.9, zorder=4)
    # Layer 2: Fast Runoff / Vadose Layer (light ochre-tan)
    fast_left = Polygon([(0.7, 2.48), (3.0, 1.50), (6.0, 1.00), (6.0, 0.65), (3.0, 1.15), (0.7, 2.05)],
                        facecolor="#B68B64", edgecolor="#6B4C30", lw=0.8, zorder=4)
    # Layer 3: Slow Groundwater Aquifer (deep slate-blue)
    gw_left = Polygon([(0.7, 2.05), (3.0, 1.15), (6.0, 0.65), (6.0, 0.25), (3.0, 0.78), (0.7, 1.65)],
                      facecolor="#3E7694", edgecolor="#23485E", lw=0.9, zorder=4)
    # Bedrock base
    base_left = Polygon([(0.7, 1.65), (3.0, 0.78), (6.0, 0.25), (6.0, 0.12), (3.0, 0.65), (0.7, 1.50)],
                        facecolor="#64748B", edgecolor="#334155", lw=0.8, zorder=4)

    # Front-Right Subsurface Cutaway (shaded darker for 3D depth)
    root_right = Polygon([(6.0, 1.45), (7.9, 2.45), (9.1, 3.55), (9.1, 3.05), (7.9, 2.00), (6.0, 1.00)],
                         facecolor="#724B2E", edgecolor="#4A301B", lw=0.9, zorder=4)
    fast_right = Polygon([(6.0, 1.00), (7.9, 2.00), (9.1, 3.05), (9.1, 2.65), (7.9, 1.62), (6.0, 0.65)],
                         facecolor="#946E4D", edgecolor="#593F27", lw=0.8, zorder=4)
    gw_right = Polygon([(6.0, 0.65), (7.9, 1.62), (9.1, 2.65), (9.1, 2.25), (7.9, 1.25), (6.0, 0.25)],
                       facecolor="#2F5E78", edgecolor="#1C3C4F", lw=0.9, zorder=4)
    base_right = Polygon([(6.0, 0.25), (7.9, 1.25), (9.1, 2.25), (9.1, 2.10), (7.9, 1.10), (6.0, 0.12)],
                         facecolor="#475569", edgecolor="#1E293B", lw=0.8, zorder=4)

    for poly in [root_left, fast_left, gw_left, base_left, root_right, fast_right, gw_right, base_right]:
        ax.add_patch(poly)

    # Subtle tree roots inside root zone
    for rx, ry in [(1.2, 2.72), (1.7, 2.52), (2.2, 2.30), (2.7, 2.10)]:
        ax.plot([rx, rx - 0.10], [ry, ry - 0.22], color="#D6B588", lw=0.8, alpha=0.8, zorder=5)
        ax.plot([rx, rx + 0.12], [ry, ry - 0.20], color="#D6B588", lw=0.8, alpha=0.8, zorder=5)

    # --- Internal Mass-Conserving Flow Arrows ---
    # Root zone -> Fast runoff
    ax.annotate("", xy=(3.85, 1.52), xytext=(2.45, 1.98),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.30", color="#BAE6FD", lw=2.0, connectionstyle="arc3,rad=0.18"), zorder=7)
    # Root zone -> Slow groundwater (percolation)
    ax.annotate("", xy=(3.10, 1.10), xytext=(2.30, 1.95),
                arrowprops=dict(arrowstyle="-|>,head_width=0.22,head_length=0.30", color="#7DD3FC", lw=2.0, connectionstyle="arc3,rad=0.14"), zorder=7)
    # Fast runoff -> River / Groundwater
    ax.annotate("", xy=(4.75, 1.05), xytext=(4.75, 1.55),
                arrowprops=dict(arrowstyle="-|>,head_width=0.20,head_length=0.28", color="#BAE6FD", lw=1.8), zorder=7)

    # --- Two Big Opposing Climate-VPD Physical Arrows ---
    # 1. Orange upward curved arrow: Atmospheric Evaporative Demand Amplification
    arr_dem = FancyArrowPatch((6.35, 3.85), (6.75, 5.75), connectionstyle="arc3,rad=0.18",
                              arrowstyle="Simple,tail_width=14,head_width=28,head_length=24",
                              facecolor="#E07A2F", edgecolor="#9A3412", lw=1.2, zorder=8)
    ax.add_patch(arr_dem)

    # 2. Teal downward curved arrow: Effective VPD Suppression
    arr_sup = FancyArrowPatch((2.85, 5.15), (2.40, 2.88), connectionstyle="arc3,rad=0.16",
                              arrowstyle="Simple,tail_width=14,head_width=28,head_length=24",
                              facecolor="#0D7A8A", edgecolor="#0F4C5C", lw=1.2, zorder=8)
    ax.add_patch(arr_sup)

    # --- Crisp Editorial Typography Labels (Left Panel) ---
    ax.text(4.85, 6.22, "Warming-Driven VPD Amplification (+16.5%)", ha="center", va="center",
            fontsize=11.5, fontweight="bold", color="#9A3412")
    ax.text(8.35, 4.90, "Atmospheric evaporative\ndemand amplification\n(+12.43 mm yr⁻¹)", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color="#B45309")
    ax.text(1.25, 4.45, "Effective VPD\nsuppression\n(−5.16 mm yr⁻¹)", ha="center", va="center",
            fontsize=10.0, fontweight="bold", color="#0F525E")

    ax.text(1.85, 2.15, r"Root zone ($S_{\mathrm{r}}$)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="white", zorder=9)
    ax.text(4.70, 1.38, r"Fast runoff ($S_{\mathrm{f}}$)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="white", zorder=9)
    ax.text(4.25, 0.78, r"Slow groundwater ($S_{\mathrm{g}}$)", ha="center", va="center", fontsize=9.2, fontweight="bold", color="#E0F2FE", zorder=9)
    ax.text(5.0, -0.26, "Strictly Mass-Conserving 3-Store Catchment Core (|P − ET − Q − ΔS| ≤ 1.02×10⁻¹⁰ mm)",
            ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#334155")

    # =====================================================================
    # Right Panel: Clean Frame with Two Real 3D Vector Response Surfaces
    # =====================================================================
    frame_ax = fig.add_axes([0.69, 0.05, 0.295, 0.90])
    frame_ax.set_xlim(0, 1); frame_ax.set_ylim(0, 1); frame_ax.axis("off")
    frame_ax.add_patch(FancyBboxPatch((0.02, 0.02), 0.96, 0.96, boxstyle="round,pad=0.01,rounding_size=0.02",
                                      facecolor="#FAFCFE", edgecolor="#475569", lw=1.6))
    frame_ax.text(0.50, 0.93, "Unconstrained Hybrid", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#1E293B")
    frame_ax.text(0.75, 0.57, "71.7%\nPhysical\nInversion", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#B91C1C")
    frame_ax.plot([0.10, 0.90], [0.495, 0.495], color="#CBD5E1", lw=1.1, ls="--")
    frame_ax.text(0.50, 0.45, "Monotone DMEHO", ha="center", va="center", fontsize=11.5, fontweight="bold", color="#0F4C5C")
    frame_ax.text(0.76, 0.14, "0.0%\nInversion", ha="center", va="center", fontsize=10.5, fontweight="bold", color="#0D7A8A")
    frame_ax.text(0.50, 0.05, r"Sign-Constrained $\partial f/\partial S_{\mathrm{rel}} \geq 0$, $\partial f/\partial \mathrm{VPD} \leq 0$", ha="center", va="center",
                  fontsize=8.3, style="italic", color="#334155")

    # Top 3D Surface: Unconstrained Hybrid (non-monotone wavy saddle + red reversed arrows)
    ax3d_top = fig.add_axes([0.695, 0.54, 0.21, 0.34], projection="3d")
    ax3d_top.set_facecolor("none")
    xs = np.linspace(0, 1, 18); ys = np.linspace(0, 1, 18)
    X, Y = np.meshgrid(xs, ys)
    Z_unc = 0.50 + 0.25 * np.sin(2.4 * np.pi * X) * np.cos(1.4 * np.pi * Y) + 0.18 * (Y - 0.5)
    ax3d_top.plot_surface(X, Y, Z_unc, cmap="coolwarm", edgecolor="#475569", linewidth=0.35, alpha=0.88)
    ax3d_top.view_init(elev=28, azim=-52)
    ax3d_top.set_xticks([]); ax3d_top.set_yticks([]); ax3d_top.set_zticks([])
    ax3d_top.set_xlabel(r"$S_{\mathrm{rel}}$", fontsize=7.5, labelpad=-10)
    ax3d_top.set_ylabel("VPD", fontsize=7.5, labelpad=-10)
    ax3d_top.xaxis.pane.fill = False; ax3d_top.yaxis.pane.fill = False; ax3d_top.zaxis.pane.fill = False
    ax3d_top.xaxis.pane.set_edgecolor("none"); ax3d_top.yaxis.pane.set_edgecolor("none"); ax3d_top.zaxis.pane.set_edgecolor("none")

    # Bottom 3D Surface: Monotone DMEHO (clean smooth monotone slope)
    ax3d_bot = fig.add_axes([0.695, 0.10, 0.21, 0.34], projection="3d")
    ax3d_bot.set_facecolor("none")
    Z_dm = 1.0 / (1.0 + np.exp(-(3.2 * (X - 0.45) - 2.6 * (Y - 0.45))))
    ax3d_bot.plot_surface(X, Y, Z_dm, cmap="YlGnBu", edgecolor="#0F4C5C", linewidth=0.35, alpha=0.90)
    ax3d_bot.view_init(elev=28, azim=-52)
    ax3d_bot.set_xticks([]); ax3d_bot.set_yticks([]); ax3d_bot.set_zticks([])
    ax3d_bot.set_xlabel(r"$S_{\mathrm{rel}}$", fontsize=7.5, labelpad=-10)
    ax3d_bot.set_ylabel("VPD", fontsize=7.5, labelpad=-10)
    ax3d_bot.xaxis.pane.fill = False; ax3d_bot.yaxis.pane.fill = False; ax3d_bot.zaxis.pane.fill = False
    ax3d_bot.xaxis.pane.set_edgecolor("none"); ax3d_bot.yaxis.pane.set_edgecolor("none"); ax3d_bot.zaxis.pane.set_edgecolor("none")

    # Save pure vector SVG, vector PDF, and 300-DPI PNG (replaces Fig1_Framework_Flowchart for Word build!)
    fig.savefig(FIG_DIR / "Fig1_Framework_Flowchart.png", dpi=300, facecolor="white")
    fig.savefig(FIG_DIR / "Fig1_Framework_Flowchart.pdf", facecolor="white")
    fig.savefig(FIG_DIR / "Fig1_Framework_Flowchart.svg", facecolor="white")
    plt.close(fig)
    print("Saved pure vector Fig1_Framework_Flowchart (.png, .pdf, .svg) with ZERO watermark.")


if __name__ == "__main__":
    draw_fig1()
