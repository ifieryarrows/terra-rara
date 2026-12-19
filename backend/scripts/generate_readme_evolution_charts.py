"""Generate OpenAI-style comet-tail model family evolution charts for README.md.

Usage (from ``backend/``):
    py -3 scripts/generate_readme_evolution_charts.py

Outputs:
    ../docs/assets/model-family-evolution-5d.png
    ../docs/assets/long-term-evolution-frontier.png
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS_DIR = REPO_ROOT / "docs" / "assets"

# Terra Rara Obsidian Dark Palette
BG_FIG = "#0B0F17"
BG_AX = "#101726"
GRID_COLOR = "#1E293B"
SPINE_COLOR = "#334155"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
COPPER = "#E29A5F"
SAPPHIRE = "#60A5FA"
MINT = "#34D399"
VIOLET = "#A78BFA"
CORAL = "#F87171"


def _smooth_curve(xs: np.ndarray, ys: np.ndarray, n_samples: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate a smooth open curve through ordered family points."""
    x = np.asarray(xs, dtype=np.float64)
    y = np.asarray(ys, dtype=np.float64)
    if len(x) < 2:
        return x, y
    if len(x) == 2:
        t = np.linspace(0.0, 1.0, n_samples)
        # Subtle arc curvature so 2-generation comet tails feel organic without overshooting
        dx, dy = x[1] - x[0], y[1] - y[0]
        cx = 0.5 * (x[0] + x[1]) + 0.04 * dy
        cy = 0.5 * (y[0] + y[1]) - 0.04 * dx
        bx = (1 - t) ** 2 * x[0] + 2 * (1 - t) * t * cx + t**2 * x[1]
        by = (1 - t) ** 2 * y[0] + 2 * (1 - t) * t * cy + t**2 * y[1]
        return bx, by

    # Centripetal Catmull-Rom spline for smooth, non-looping trajectories
    pts = np.column_stack([x, y])
    out_pts: list[np.ndarray] = []
    segs = max(16, n_samples // (len(pts) - 1))
    for i in range(len(pts) - 1):
        p0 = pts[i - 1] if i > 0 else pts[i] - (pts[i + 1] - pts[i])
        p1 = pts[i]
        p2 = pts[i + 1]
        p3 = pts[i + 2] if (i + 2) < len(pts) else pts[i + 1] + (pts[i + 1] - pts[i])
        t = np.linspace(0.0, 1.0, segs, endpoint=(i == len(pts) - 2))[:, None]
        t2 = t * t
        t3 = t2 * t
        seg = 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )
        out_pts.append(seg)
    curve = np.vstack(out_pts)
    return curve[:, 0], curve[:, 1]


def draw_comet_trajectory(
    ax: plt.Axes,
    xs: list[float] | np.ndarray,
    ys: list[float] | np.ndarray,
    color: str,
    *,
    sizes: list[float] | None = None,
    highlight_last: bool = True,
    zorder: int = 3,
    n_samples: int = 180,
) -> None:
    """Draw an OpenAI-style comet-tail progression line within one model family."""
    cx, cy = _smooth_curve(np.asarray(xs), np.asarray(ys), n_samples=n_samples)
    if len(cx) >= 2:
        points = np.array([cx, cy]).T.reshape(-1, 1, 2)
        segments = np.concatenate([points[:-1], points[1:]], axis=1)
        prog = np.linspace(0.0, 1.0, len(segments))
        rgb = mcolors.to_rgb(color)

        # Soft outer glow halo
        halo_colors = np.zeros((len(segments), 4))
        halo_colors[:, :3] = rgb
        halo_colors[:, 3] = 0.04 + 0.16 * (prog**1.8)
        halo_widths = 3.6 + 8.0 * (prog**1.5)
        ax.add_collection(
            LineCollection(segments, colors=halo_colors, linewidths=halo_widths, capstyle="round", zorder=zorder)
        )

        # Crisp tapered comet core
        core_colors = np.zeros((len(segments), 4))
        core_colors[:, :3] = rgb
        core_colors[:, 3] = 0.16 + 0.80 * (prog**1.2)
        core_widths = 1.1 + 3.2 * (prog**1.3)
        ax.add_collection(
            LineCollection(segments, colors=core_colors, linewidths=core_widths, capstyle="round", zorder=zorder + 1)
        )

    n = len(xs)
    if sizes is None:
        sizes = [70.0 + 25.0 * i for i in range(n)]

    for i, (px, py, sz) in enumerate(zip(xs, ys, sizes)):
        is_last = i == n - 1
        if is_last and highlight_last:
            ax.scatter([px], [py], s=sz * 2.9, color=color, alpha=0.18, edgecolors="none", zorder=zorder + 2)
            ax.scatter([px], [py], s=sz * 1.75, color=color, alpha=0.35, edgecolors="none", zorder=zorder + 2)
            ax.scatter(
                [px],
                [py],
                s=sz * 1.45,
                marker="*",
                color=color,
                edgecolors="#FFFFFF",
                linewidths=0.9,
                zorder=zorder + 4,
            )
        else:
            alpha = 0.48 + 0.42 * (i / max(1, n - 1))
            ax.scatter(
                [px],
                [py],
                s=sz,
                marker="o",
                color=color,
                alpha=alpha,
                edgecolors="#0B0F17",
                linewidths=1.2,
                zorder=zorder + 3,
            )


def _style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor(BG_AX)
    ax.grid(True, color=GRID_COLOR, linewidth=0.8, linestyle="-", alpha=0.85, zorder=0)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_color(SPINE_COLOR)
        spine.set_linewidth(1.0)
    ax.tick_params(colors=TEXT_MUTED, labelsize=9.5)


def _annotate(
    ax: plt.Axes,
    text: str,
    xy: tuple[float, float],
    xytext: tuple[float, float],
    color: str = TEXT_PRIMARY,
    *,
    fontsize: float = 8.4,
    weight: str = "normal",
    ha: str = "left",
    va: str = "center",
    arrow: bool = False,
) -> None:
    arrowprops = (
        dict(arrowstyle="-", color=color, alpha=0.45, lw=0.85, shrinkA=2, shrinkB=6)
        if arrow
        else None
    )
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        textcoords="offset points",
        color=color,
        fontsize=fontsize,
        fontweight=weight,
        ha=ha,
        va=va,
        arrowprops=arrowprops,
        zorder=8,
    )


def build_5d_evolution_chart(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(16, 7.5), dpi=200)
    fig.patch.set_facecolor(BG_FIG)
    _style_axes(ax)

    # Higher = Better on BOTH axes!
    ax.set_xlim(44.2, 56.2)
    ax.set_ylim(-0.34, 0.44)

    # Sweet spot shaded region: DA >= 52.0% & HAC Sharpe >= +0.20
    sweet = Rectangle((52.0, 0.20), 4.2, 0.24, facecolor=MINT, alpha=0.07, edgecolor=MINT, lw=1.0, ls="--", zorder=1)
    ax.add_patch(sweet)
    ax.text(
        56.02,
        0.214,
        "PRODUCTION FRONTIER\n(DA ≥ 52% · HAC SR ≥ +0.20)",
        color=MINT,
        fontsize=7.9,
        fontweight="bold",
        ha="right",
        va="bottom",
        alpha=0.88,
        zorder=2,
    )

    # Reference axes
    ax.axvline(50.0, color=TEXT_MUTED, lw=1.0, ls="--", alpha=0.55, zorder=1)
    ax.axhline(0.000, color=TEXT_MUTED, lw=1.0, ls="--", alpha=0.45, zorder=1)
    ax.text(49.88, -0.324, "Coin Flip\n(DA = 50.0%)", color=TEXT_MUTED, fontsize=8.0, ha="right", va="bottom", alpha=0.8)

    # 1. TFT-ASRO Family (Copper comet tail)
    tft_x = [45.6, 48.2, 52.1, 52.6, 54.2]
    tft_y = [-0.252, -0.241, 0.176, 0.280, 0.351]
    tft_g = [1, 2, 4, 4, 6]
    tft_sz = [55 + 24 * g for g in tft_g]
    draw_comet_trajectory(ax, tft_x, tft_y, COPPER, sizes=tft_sz, highlight_last=True, zorder=4)

    _annotate(ax, "TFT + 30 Macro/COT\n(1/8 gate · MAE/0 1.012)", (tft_x[0], tft_y[0]), (12, 18), COPPER, fontsize=7.8, ha="left", arrow=True)
    _annotate(ax, "Panel-TFT 15y\n(2/8 gate)", (tft_x[1], tft_y[1]), (14, -10), COPPER, fontsize=7.8, ha="left", arrow=True)
    _annotate(ax, "Modern TFT 15y Exp\n(4/8 gate)", (tft_x[2], tft_y[2]), (-18, 18), COPPER, fontsize=7.9, ha="right", arrow=True)
    _annotate(ax, "Modern TFT-ASRO 5y\n(4/8 gate · MAE/0 0.996)", (tft_x[3], tft_y[3]), (-18, 14), COPPER, fontsize=7.9, ha="right", arrow=True)
    _annotate(
        ax,
        "TFT-ASRO + Chronos-2 ★\n6/8 gate · SR +0.351 · MAE/0 0.994 (#1)",
        (tft_x[4], tft_y[4]),
        (-6, 18),
        "#F6C497",
        fontsize=8.5,
        weight="bold",
        ha="right",
        arrow=True,
    )

    # 2. Foundation Model Family (Sapphire comet tail)
    fnd_x = [50.7, 50.9, 52.3, 52.7]
    fnd_y = [0.039, 0.024, 0.120, 0.199]
    fnd_g = [5, 6, 7, 7]
    fnd_sz = [55 + 24 * g for g in fnd_g]
    draw_comet_trajectory(ax, fnd_x, fnd_y, SAPPHIRE, sizes=fnd_sz, highlight_last=False, zorder=3)

    _annotate(ax, "Chronos-2 + Core5 Cov\n(5/8 gate)", (fnd_x[0], fnd_y[0]), (-6, 44), SAPPHIRE, fontsize=7.7, ha="right", arrow=True)
    _annotate(ax, "TimesFM 2.5\n(200M ZS, 6/8)", (fnd_x[1], fnd_y[1]), (14, -26), SAPPHIRE, fontsize=7.7, ha="left", arrow=True)
    _annotate(ax, "Chronos-Bolt Small\n(7/8 gate)", (fnd_x[2], fnd_y[2]), (16, -10), SAPPHIRE, fontsize=7.8, ha="left", arrow=True)
    _annotate(ax, "Chronos-2 Univariate\n(120M ZS · 7/8 gate)", (fnd_x[3], fnd_y[3]), (16, 2), "#93C5FD", fontsize=8.1, weight="bold", ha="left", arrow=True)

    # 3. Tabular GBDT / Linear Family (Mint comet tail)
    tab_x = [49.7, 50.0, 51.2]
    tab_y = [0.112, -0.023, 0.068]
    tab_g = [2, 2, 2]
    tab_sz = [55 + 24 * g for g in tab_g]
    draw_comet_trajectory(ax, tab_x, tab_y, MINT, sizes=tab_sz, highlight_last=False, zorder=2)

    _annotate(ax, "Ridge VolNorm\n(2/8)", (tab_x[0], tab_y[0]), (-16, 16), MINT, fontsize=7.8, ha="right", arrow=True)
    _annotate(ax, "LightGBM Q\n(2/8)", (tab_x[1], tab_y[1]), (-16, -12), MINT, fontsize=7.8, ha="right", arrow=True)
    _annotate(ax, "CatBoost Q\n(2/8)", (tab_x[2], tab_y[2]), (14, 14), MINT, fontsize=7.8, ha="left", arrow=True)

    # 4. Standalone Baselines (Coral, intentionally unconnected)
    base_pts = [
        ("PatchTST Micro\n(4/8 gate)", 48.2, -0.072, 4, (-14, -18), "right"),
        ("DLinear Quantile\n(4/8 gate · MAE/0 1.080)", 48.6, -0.028, 4, (-14, 16), "right"),
        ("Theta 126d\n(Statistical, 4/8)", 50.1, -0.109, 4, (14, -10), "left"),
    ]
    for lbl, bx, by, bg, offset, ha in base_pts:
        ax.scatter(
            [bx],
            [by],
            s=55 + 24 * bg,
            marker="D",
            color=CORAL,
            alpha=0.82,
            edgecolors="#0B0F17",
            linewidths=1.1,
            zorder=5,
        )
        _annotate(ax, lbl, (bx, by), offset, CORAL, fontsize=7.8, ha=ha, arrow=True)

    # Dec 2026 Chronos-3 NO-GO Callout Box (bottom-right open area)
    box = FancyBboxPatch(
        (51.65, -0.308),
        4.15,
        0.135,
        boxstyle="round,pad=0.015,rounding_size=0.025",
        facecolor="#131C2E",
        edgecolor=SAPPHIRE,
        linewidth=1.0,
        alpha=0.92,
        zorder=6,
    )
    ax.add_patch(box)
    ax.text(
        53.725,
        -0.193,
        "DEC 2026 AUDIT  ·  CHRONOS-3 → NO-GO",
        color="#93C5FD",
        fontsize=8.2,
        fontweight="bold",
        ha="center",
        va="top",
        zorder=7,
    )
    ax.text(
        53.725,
        -0.226,
        "Tested small (156M), base (473M), large (1.5B)\n"
        "+ macro/phys covariates & max/min aggregation.\n"
        "Rejected: CSCV PBO 0.74 · CPU 3.6–7.8 GB RAM\n"
        "· cov eroded TFT orthogonality · MCS parity.",
        color=TEXT_MUTED,
        fontsize=7.6,
        ha="center",
        va="top",
        linespacing=1.42,
        zorder=7,
    )

    # Legend (top-left)
    legend_handles = [
        Line2D([0], [0], color=COPPER, lw=3.0, marker="*", markersize=11, label="TFT-ASRO Family (Active Production)"),
        Line2D([0], [0], color=SAPPHIRE, lw=3.0, marker="o", markersize=7, label="Foundation Family (Zero-Shot)"),
        Line2D([0], [0], color=MINT, lw=3.0, marker="o", markersize=7, label="Tabular GBDT / Linear Family"),
        Line2D([0], [0], color="none", marker="D", markerfacecolor=CORAL, markeredgecolor="#0B0F17", markersize=7, label="Standalone Baselines (Unconnected)"),
    ]
    leg = ax.legend(
        handles=legend_handles,
        loc="upper left",
        frameon=True,
        facecolor="#0F172A",
        edgecolor=SPINE_COLOR,
        fontsize=8.4,
        labelcolor=TEXT_PRIMARY,
        borderpad=0.75,
        handlelength=2.4,
    )
    leg.set_zorder(9)

    ax.set_xlabel("Pooled Directional Accuracy (%)   (Higher = Better  →)", color=TEXT_PRIMARY, fontsize=10.5, labelpad=10, fontweight="medium")
    ax.set_ylabel("Annualized 5D HAC Sharpe Ratio  (√52 Newey-West)", color=TEXT_PRIMARY, fontsize=10.5, labelpad=10, fontweight="medium")
    fig.suptitle(
        "Terra Rara  |  5D Model Family Evolution Frontier (2,000 OOS Days, 8 Purged Folds)",
        color=TEXT_PRIMARY,
        fontsize=14.2,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.918,
        "Higher = better on both axes (DA % × Risk-Adjusted Return) · Distinct families separated · Marker size = strict Quality Gate passes (/8)",
        color=TEXT_MUTED,
        fontsize=9.3,
        ha="center",
    )

    fig.subplots_adjust(left=0.07, right=0.97, top=0.87, bottom=0.11)
    fig.savefig(out_path, dpi=200, facecolor=BG_FIG)
    plt.close(fig)


def build_long_term_evolution_chart(out_path: Path) -> None:
    fig, (ax_l, ax_r) = plt.subplots(
        1,
        2,
        figsize=(16.5, 7.5),
        dpi=200,
        gridspec_kw={"width_ratios": [1.15, 1.0], "wspace": 0.25},
    )
    fig.patch.set_facecolor(BG_FIG)
    _style_axes(ax_l)
    _style_axes(ax_r)

    # -----------------------------------------------------------------------
    # LEFT PANEL: Pure Economic Comet-Tail Evolution (DA % vs Non-Overlapping Sharpe)
    # -----------------------------------------------------------------------
    ax_l.set_xlim(51.8, 61.8)
    ax_l.set_ylim(-0.36, 1.08)
    sweet_l = Rectangle((58.0, 0.40), 3.8, 0.68, facecolor=MINT, alpha=0.06, edgecolor=MINT, lw=0.9, ls="--", zorder=1)
    ax_l.add_patch(sweet_l)
    ax_l.text(
        59.9,
        1.045,
        "ECONOMIC FRONTIER\n(DA ≥ 58% · NOSh ≥ +0.40)",
        color=MINT,
        fontsize=7.7,
        fontweight="bold",
        ha="center",
        va="top",
        alpha=0.86,
        zorder=2,
    )
    ax_l.axhline(0.0, color=TEXT_MUTED, lw=0.9, ls="--", alpha=0.50, zorder=1)
    ax_l.axvline(50.0, color=TEXT_MUTED, lw=0.9, ls="--", alpha=0.35, zorder=1)
    ax_l.text(52.0, 0.022, "Breakeven (NOSh = 0.00)", color=TEXT_MUTED, fontsize=7.5, ha="left", va="bottom", alpha=0.78)

    # 20D Horizon Family (Copper comet tail, size ~ PF)
    x20, y20 = [57.92, 58.60], [0.718, 0.907]
    draw_comet_trajectory(ax_l, x20, y20, COPPER, sizes=[95, 130], highlight_last=True, zorder=4)
    _annotate(ax_l, "20D Old v5\n(CB 0.30 · PF 1.44)", (x20[0], y20[0]), (-14, -12), COPPER, fontsize=7.7, ha="right", arrow=True)
    _annotate(
        ax_l,
        "20D v5 + Arb / LGBM ★\nNOSh +0.91 · PF 1.53 · Gate 85.6",
        (x20[1], y20[1]),
        (-16, 16),
        "#F6C497",
        fontsize=8.0,
        weight="bold",
        ha="right",
        arrow=True,
    )

    # 60D Horizon Family (Mint comet tail + dashed NO-GO branches)
    x60, y60 = [59.68, 58.53], [0.433, 0.495]
    nogo_60 = [
        ("60D Lead60+Ridge\n(NO-GO · PF 1.06)", 53.46, -0.059, (0, -24), "center"),
        ("60D T50/L35\n(NO-GO · PF 1.83)", 57.83, -0.239, (-12, -16), "right"),
    ]
    for lbl, nx, ny, off, ha in nogo_60:
        ax_l.plot([x60[1], nx], [y60[1], ny], color=CORAL, ls="--", lw=1.2, alpha=0.65, zorder=2)
        ax_l.scatter([nx], [ny], s=75, marker="x", color=CORAL, linewidths=2.0, zorder=4)
        _annotate(ax_l, lbl, (nx, ny), off, CORAL, fontsize=7.6, ha=ha, arrow=False)

    draw_comet_trajectory(ax_l, x60, y60, MINT, sizes=[105, 130], highlight_last=True, zorder=4)
    _annotate(ax_l, "60D Old v5 (γ=0.40)\n(DA 59.7% · PF 1.77)", (x60[0], y60[0]), (14, -30), MINT, fontsize=7.5, ha="left", arrow=True)
    _annotate(
        ax_l,
        "60D v5 + Seasonality ★\nNOSh +0.49 · PF 1.74\nHAC +0.235",
        (x60[1], y60[1]),
        (-20, 8),
        "#86EFAC",
        fontsize=7.9,
        weight="bold",
        ha="right",
        arrow=True,
    )

    # 120D Horizon Family (Violet comet tail, larger markers reflect PF ~3.1)
    x120, y120 = [57.34, 59.82], [0.085, 0.493]
    draw_comet_trajectory(ax_l, x120, y120, VIOLET, sizes=[135, 175], highlight_last=True, zorder=4)
    _annotate(
        ax_l,
        "120D Dead FRED OECD\n(NaN '24–'26 · NOSh +0.09 · PF 3.07)",
        (x120[0], y120[0]),
        (-16, -24),
        VIOLET,
        fontsize=7.6,
        ha="right",
        arrow=True,
    )
    _annotate(
        ax_l,
        "120D Live OECD SDMX ★\nDA 59.8% · NOSh +0.49\nPF 3.18 · Gate 100.0",
        (x120[1], y120[1]),
        (0, 34),
        "#DDD6FE",
        fontsize=8.0,
        weight="bold",
        ha="center",
        arrow=True,
    )

    leg_l = ax_l.legend(
        handles=[
            Line2D([0], [0], color=COPPER, lw=2.8, marker="*", markersize=10, label="20D Family (Tactical 4W)"),
            Line2D([0], [0], color=MINT, lw=2.8, marker="*", markersize=10, label="60D Family (Quarterly 12W)"),
            Line2D([0], [0], color=VIOLET, lw=2.8, marker="*", markersize=10, label="120D Family (Cycle 26W)"),
            Line2D([0], [0], color=CORAL, lw=1.4, ls="--", marker="x", markersize=7, label="Audited NO-GO Branches"),
        ],
        loc="upper left",
        frameon=True,
        facecolor="#0F172A",
        edgecolor=SPINE_COLOR,
        fontsize=8.0,
        labelcolor=TEXT_PRIMARY,
        borderpad=0.65,
    )
    leg_l.set_zorder(9)

    ax_l.set_title("15Y Purged Walk-Forward Evolution (Real LightGBM 4.7.0)", color=TEXT_PRIMARY, fontsize=11.0, fontweight="bold", pad=12)
    ax_l.set_xlabel("Out-of-Sample Directional Accuracy (%)   (Higher = Better  →)", color=TEXT_PRIMARY, fontsize=10.0, labelpad=9)
    ax_l.set_ylabel("Non-Overlapping Sharpe Ratio  (15Y Purged WF)", color=TEXT_PRIMARY, fontsize=10.0, labelpad=9)

    # -----------------------------------------------------------------------
    # RIGHT PANEL: Strictly Causal Real-Time Zero-Leakage Replay (mut_diff=0)
    # -----------------------------------------------------------------------
    labels = [
        "120D · Live OECD\n(15Y WF, n=433)",
        "60D · 12 Slices\n(off=0, '24–'26)",
        "60D · 1Y 2026\n(Multi-Off, n=52)",
        "60D · 2Y Replay\n(Multi-Off, n=104)",
        "20D · 25 Slices\n(NoOv, '25–'26)",
    ]
    dir_vals = [59.8, 58.3, 67.3, 62.5, 68.0]
    pi80_vals = [79.2, 66.7, 86.5, 84.6, 80.0]
    rh40_vals = [25.3, 25.0, 26.9, 24.0, 40.0]
    callouts = [
        "NOSh +0.49\nPF 3.18 · Gate 100.0",
        "NetSh8 +0.17\nPF8 1.23 · +11.1%",
        "NetSh8 +0.66 (min +0.03)\nPF8 2.21 · +12.9%",
        "NetSh8 +0.73 (min +0.01)\nPF8 2.37 · +33.0%",
        "NetSh8 +1.13\nPF8 2.38 · +58.9%",
    ]

    y_pos = np.arange(len(labels))
    bar_h = 0.24

    b_pi = ax_r.barh(y_pos + bar_h, pi80_vals, height=bar_h, color=SAPPHIRE, alpha=0.88, label="PI80 Coverage %", zorder=3)
    b_da = ax_r.barh(y_pos, dir_vals, height=bar_h, color=MINT, alpha=0.90, label="Directional Acc %", zorder=3)
    b_rh = ax_r.barh(y_pos - bar_h, rh40_vals, height=bar_h, color=COPPER, alpha=0.92, label="RealHit40 % (Anti-Tiny)", zorder=3)

    ax_r.axvline(50.0, color=TEXT_MUTED, lw=0.9, ls=":", alpha=0.55, zorder=1)
    ax_r.axvline(80.0, color=SAPPHIRE, lw=0.9, ls=":", alpha=0.45, zorder=1)

    for bars, col in ((b_pi, "#93C5FD"), (b_da, "#86EFAC"), (b_rh, "#F6C497")):
        for bar in bars:
            w = bar.get_width()
            ax_r.text(
                w + 1.5,
                bar.get_y() + bar.get_height() / 2.0,
                f"{w:.1f}%",
                color=col,
                fontsize=7.3,
                va="center",
                ha="left",
                zorder=5,
            )

    # Right-side verified net-cost economics callout column
    ax_r.axvline(101.0, color=SPINE_COLOR, lw=0.9, ls="-", alpha=0.7, zorder=2)
    for i, txt in enumerate(callouts):
        ax_r.text(
            104.0,
            y_pos[i],
            txt,
            color=TEXT_PRIMARY,
            fontsize=7.6,
            va="center",
            ha="left",
            linespacing=1.35,
            zorder=5,
        )

    ax_r.set_yticks(y_pos)
    ax_r.set_yticklabels(labels, color=TEXT_PRIMARY, fontsize=8.5)
    ax_r.set_xlim(0, 152)
    ax_r.set_xticks([0, 20, 40, 60, 80, 100])
    ax_r.set_xticklabels(["0%", "20%", "40%", "60%", "80%", "100%"])
    ax_r.set_title("Causal Real-Time Replay (8bp Net · mut_diff = 0.0)", color=TEXT_PRIMARY, fontsize=11.0, fontweight="bold", pad=12)
    ax_r.set_xlabel("Verified Rate (%)   |   Right Column: Net Economics", color=TEXT_PRIMARY, fontsize=10.0, labelpad=9)
    ax_r.legend(
        loc="upper center",
        bbox_to_anchor=(0.35, -0.145),
        ncol=3,
        frameon=True,
        facecolor="#0F172A",
        edgecolor=SPINE_COLOR,
        fontsize=7.8,
        labelcolor=TEXT_PRIMARY,
    )

    fig.suptitle(
        "Terra Rara  |  Long-Term Structural Engine (20D / 60D / 120D) Evolution & Zero-Leakage Audit",
        color=TEXT_PRIMARY,
        fontsize=14.0,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.918,
        "Verified with real LightGBM 4.7.0 (1:1 production parity), PostgreSQL LME persistence (2011–2026) & live OECD SDMX CLI (2026-11)",
        color=TEXT_MUTED,
        fontsize=9.3,
        ha="center",
    )

    fig.subplots_adjust(left=0.055, right=0.975, top=0.84, bottom=0.18, wspace=0.31)
    fig.savefig(out_path, dpi=200, facecolor=BG_FIG)
    plt.close(fig)


def build_benchmark_frontier_chart(out_path: Path) -> None:
    fig, (ax_l, ax_r) = plt.subplots(
        1,
        2,
        figsize=(16.5, 8.0),
        dpi=200,
        gridspec_kw={"width_ratios": [1.0, 1.15]},
    )
    fig.patch.set_facecolor(BG_FIG)
    _style_axes(ax_l)
    _style_axes(ax_r)

    # -----------------------------------------------------------------------
    # LEFT PANEL: 5D Risk-Adjusted Return Leaderboard (Active vs NO-GO vs Base)
    # -----------------------------------------------------------------------
    rows = [
        ("TFT + 30 Macro/COT (Overfit)", -0.252, CORAL),
        ("Theta 126d (Statistical)", -0.109, CORAL),
        ("PatchTST Micro (Expanded)", -0.072, CORAL),
        ("LightGBM Quantile (Expanded)", -0.023, CORAL),
        ("Google TimesFM 2.5 (200M ZS)", 0.024, "#64748B"),
        ("Chronos-2 + Core5 Cov (ZS)", 0.039, "#64748B"),
        ("CatBoost Quantile (Expanded)", 0.068, "#64748B"),
        ("Chronos-3 Base + Phys Cov (NO-GO)", 0.096, "#3B82F6"),
        ("Ridge VolNorm (Expanded)", 0.112, "#64748B"),
        ("Chronos-Bolt Small (ZS)", 0.120, "#64748B"),
        ("Modern TFT (15y ExpDecay)", 0.176, "#94A3B8"),
        ("Chronos-3 Small (156M · NO-GO)", 0.198, SAPPHIRE),
        ("Chronos-2 Univariate (120M ZS)", 0.199, "#93C5FD"),
        ("Chronos-3 Large (1.5B · NO-GO)", 0.272, SAPPHIRE),
        ("Modern TFT-ASRO (5y Core5)", 0.280, "#D4956A"),
        ("TFT-ASRO + Chronos-2 (Active) ★", 0.351, COPPER),
        ("Chronos-3 Base (473M · NO-GO)", 0.374, SAPPHIRE),
        ("Tactical 5D v8 (Two-Pillar) ★", 0.629, MINT),
    ]
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    cols = [r[2] for r in rows]
    y_pos = np.arange(len(rows))

    bars = ax_l.barh(y_pos, vals, height=0.68, color=cols, alpha=0.90, edgecolor="#0B0F17", linewidth=0.5, zorder=3)
    ax_l.axvline(0.0, color=TEXT_MUTED, lw=1.0, ls="--", alpha=0.6, zorder=2)

    for bar, v in zip(bars, vals):
        if v >= 0:
            ax_l.text(v + 0.012, bar.get_y() + bar.get_height() / 2.0, f"{v:+.3f}", color=TEXT_PRIMARY, fontsize=7.5, va="center", ha="left", zorder=5)
        else:
            ax_l.text(v - 0.012, bar.get_y() + bar.get_height() / 2.0, f"{v:+.3f}", color=CORAL, fontsize=7.5, va="center", ha="right", zorder=5)

    ax_l.set_yticks(y_pos)
    ax_l.set_yticklabels(labels, color=TEXT_PRIMARY, fontsize=8.0)
    # Highlight active production row labels
    for tick_lbl in ax_l.get_yticklabels():
        txt = tick_lbl.get_text()
        if "Tactical 5D v8" in txt:
            tick_lbl.set_color("#86EFAC")
            tick_lbl.set_fontweight("bold")
        elif "TFT-ASRO + Chronos-2" in txt:
            tick_lbl.set_color("#F6C497")
            tick_lbl.set_fontweight("bold")

    ax_l.set_xlim(-0.36, 0.75)
    ax_l.set_title("5D Risk-Adjusted Return Leaderboard (Active vs. NO-GO)", color=TEXT_PRIMARY, fontsize=10.8, fontweight="bold", pad=12)
    ax_l.set_xlabel("Annualized Sharpe (HAC √52 classic · 5-Off 4bp for Tactical v8 & Chronos-3)", color=TEXT_PRIMARY, fontsize=8.9, labelpad=9)
    ax_l.legend(
        handles=[
            Rectangle((0, 0), 1, 1, facecolor=MINT, label="Tactical 5D v8 (Active)"),
            Rectangle((0, 0), 1, 1, facecolor=COPPER, label="TFT-ASRO + Chronos-2 (Active)"),
            Rectangle((0, 0), 1, 1, facecolor=SAPPHIRE, label="Chronos-3 Audit (NO-GO)"),
            Rectangle((0, 0), 1, 1, facecolor=CORAL, label="Negative Sharpe Baselines"),
        ],
        loc="lower right",
        frameon=True,
        facecolor="#0F172A",
        edgecolor=SPINE_COLOR,
        fontsize=7.6,
        labelcolor=TEXT_PRIMARY,
    )

    # -----------------------------------------------------------------------
    # RIGHT PANEL: Honest 5-Offset Net Sharpe Uncertainty Range [Min -> Med -> Max]
    # -----------------------------------------------------------------------
    whiskers = [
        # (label, min_sh, med_sh, max_sh, color, note, is_star)
        ("Chronos-2 + Phys Cov (NO-GO)", -0.23, 0.039, 0.21, CORAL, "+0.04 [-0.23, +0.21]", False),
        ("Chronos-3 Base + Phys (NO-GO)", -0.12, 0.096, 0.27, CORAL, "+0.10 [-0.12, +0.27]", False),
        ("Chronos-3 Small 156M (NO-GO)", -0.11, 0.198, 0.49, SAPPHIRE, "+0.20 [-0.11, +0.49]", False),
        ("Chronos-3 Large 1.5B (NO-GO)", -0.17, 0.272, 0.64, SAPPHIRE, "+0.27 [-0.17, +0.64]", False),
        ("TFT-ASRO + Chronos-2 ★", 0.00, 0.318, 0.62, COPPER, "+0.32 [0.00, +0.62] · MCS ✓", True),
        ("TFT-ASRO Only (5D Core)", -0.13, 0.337, 0.61, "#D4956A", "+0.34 [-0.13, +0.61] · MCS ✓", False),
        ("Chronos-3 Base 473M (NO-GO)", 0.08, 0.374, 0.80, SAPPHIRE, "+0.37 [+0.08, +0.80] · DSR 0.07", False),
        ("Chronos-3 Base + Raw4 (NO-GO)", -0.09, 0.447, 0.75, SAPPHIRE, "+0.45 [-0.09, +0.75] · DSR 0.10", False),
        ("Tactical 5D v8 (Active) ★", None, 0.629, None, MINT, "+0.63 (Active-only · PF 1.54)", True),
    ]

    ax_r.set_xlim(-0.32, 1.34)
    ax_r.set_ylim(-0.7, len(whiskers) - 0.1)

    # Noise overlap band showing +0.18..+0.45 spans the same statistical uncertainty
    overlap = Rectangle((0.18, -0.7), 0.27, len(whiskers) + 0.6, facecolor=SAPPHIRE, alpha=0.07, edgecolor=SAPPHIRE, lw=0.9, ls="--", zorder=1)
    ax_r.add_patch(overlap)
    ax_r.text(
        0.315,
        len(whiskers) - 0.22,
        "Noise Overlap\n(PBO 0.74 · DSR ≤ 0.10)",
        color="#93C5FD",
        fontsize=7.3,
        fontweight="bold",
        ha="center",
        va="top",
        alpha=0.88,
        zorder=2,
    )
    ax_r.axvline(0.0, color=TEXT_MUTED, lw=1.0, ls="--", alpha=0.60, zorder=2)

    ry = np.arange(len(whiskers))
    for i, (lbl, mn, md, mx, col, note, is_star) in enumerate(whiskers):
        if mn is not None and mx is not None:
            ax_r.plot([mn, mx], [i, i], color=col, lw=2.6, alpha=0.78, solid_capstyle="round", zorder=3)
            ax_r.plot([mn, mn], [i - 0.16, i + 0.16], color=col, lw=1.9, alpha=0.90, zorder=3)
            ax_r.plot([mx, mx], [i - 0.16, i + 0.16], color=col, lw=1.9, alpha=0.90, zorder=3)
            text_x = mx + 0.025
        else:
            text_x = md + 0.045

        if is_star:
            ax_r.scatter([md], [i], s=260, color=col, alpha=0.22, edgecolors="none", zorder=4)
            ax_r.scatter([md], [i], s=140, marker="*", color=col, edgecolors="#FFFFFF", linewidths=0.8, zorder=6)
        else:
            ax_r.scatter([md], [i], s=78, marker="o", color=col, edgecolors="#0B0F17", linewidths=1.0, zorder=5)

        ax_r.text(text_x, i, note, color=TEXT_PRIMARY if is_star else TEXT_MUTED, fontsize=7.2, va="center", ha="left", fontweight="bold" if is_star else "normal", zorder=5)

    ax_r.set_yticks(ry)
    ax_r.set_yticklabels([w[0] for w in whiskers], color=TEXT_PRIMARY, fontsize=7.9)
    for tick_lbl in ax_r.get_yticklabels():
        txt = tick_lbl.get_text()
        if "Tactical 5D v8" in txt:
            tick_lbl.set_color("#86EFAC")
            tick_lbl.set_fontweight("bold")
        elif "TFT-ASRO + Chronos-2" in txt:
            tick_lbl.set_color("#F6C497")
            tick_lbl.set_fontweight("bold")

    # Plain-language honesty takeaway box in empty bottom-right space
    info = FancyBboxPatch(
        (0.64, -0.52),
        0.66,
        1.78,
        boxstyle="round,pad=0.02,rounding_size=0.04",
        facecolor="#131C2E",
        edgecolor=SAPPHIRE,
        linewidth=0.95,
        alpha=0.94,
        zorder=5,
    )
    ax_r.add_patch(info)
    ax_r.text(0.97, 1.12, "WHY +0.32 vs +0.37 IS NOT A LEAP", color="#93C5FD", fontsize=7.2, fontweight="bold", ha="center", va="top", zorder=6)
    ax_r.text(
        0.97,
        0.74,
        "Across 5 weekday entry offsets, every raw\n"
        "5D blend swings ±0.30 Sharpe (PBO 0.74).\n"
        "Active choice favors 90% MCS tail parity,\n"
        "min offset ≥ 0.00 & lean production cost.",
        color=TEXT_MUTED,
        fontsize=6.8,
        ha="center",
        va="top",
        linespacing=1.42,
        zorder=6,
    )

    ax_r.set_xticks([-0.2, 0.0, 0.2, 0.4, 0.6, 0.8])
    ax_r.set_title("5-Offset Net Sharpe Spread [Min → Med → Max, 4bp]", color=TEXT_PRIMARY, fontsize=10.5, fontweight="bold", pad=12)
    ax_r.set_xlabel("Annualized 5-Offset Net Sharpe (4bp · Identical 2,000 OOS Days)", color=TEXT_PRIMARY, fontsize=9.1, labelpad=9)

    fig.suptitle(
        "Terra Rara  |  70+ Model 5D Audit & Statistical Uncertainty Reality (2010–2026)",
        color=TEXT_PRIMARY,
        fontsize=14.0,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.92,
        "8 purged folds (2,000 OOS days) · Right panel exposes full 5-weekday-offset spread [Min → Median → Max] to separate real signal from noise",
        color=TEXT_MUTED,
        fontsize=9.2,
        ha="center",
    )

    fig.subplots_adjust(left=0.175, right=0.975, top=0.84, bottom=0.11, wspace=0.42)
    fig.savefig(out_path, dpi=200, facecolor=BG_FIG)
    plt.close(fig)


def build_amplitude_polarity_chart(out_path: Path) -> None:
    fig, (ax_l, ax_r) = plt.subplots(
        1,
        2,
        figsize=(16.5, 7.5),
        dpi=200,
        gridspec_kw={"width_ratios": [1.0, 1.08], "wspace": 0.30},
    )
    fig.patch.set_facecolor(BG_FIG)
    _style_axes(ax_l)
    _style_axes(ax_r)

    # -----------------------------------------------------------------------
    # LEFT PANEL: Breaking Historical Bull Bias (2024-26 Pos Forecast Share)
    # -----------------------------------------------------------------------
    pol_rows = [
        ("Old Production TFT (5y)", 74.1, CORAL),
        ("Old Dual TFT (5y + 15y)", 73.5, CORAL),
        ("Chronos-Bolt (ZS)", 64.8, CORAL),
        ("TFT-ASRO + Chronos-2 ★", 50.9, COPPER),
        ("Modern TFT (15y ExpDecay)", 50.1, MINT),
        ("Modern TFT-ASRO (5y)", 49.9, MINT),
    ]
    p_labels = [r[0] for r in pol_rows]
    p_vals = [r[1] for r in pol_rows]
    p_cols = [r[2] for r in pol_rows]
    py = np.arange(len(pol_rows))

    corridor = Rectangle((50.0, -0.65), 12.0, len(pol_rows) + 0.3, facecolor=MINT, alpha=0.07, edgecolor=MINT, lw=0.9, ls="--", zorder=1)
    ax_l.add_patch(corridor)
    ax_l.axvline(55.7, color="#F8FAFC", lw=1.3, ls="--", alpha=0.85, zorder=2, label="Actual Market Pos Rate (55.7%)")

    bars = ax_l.barh(py, p_vals, height=0.58, color=p_cols, alpha=0.92, edgecolor="#0B0F17", linewidth=0.5, zorder=3)
    for bar, v in zip(bars, p_vals):
        ax_l.text(
            v + 1.2,
            bar.get_y() + bar.get_height() / 2.0,
            f"{v:.1f}%",
            color=TEXT_PRIMARY,
            fontsize=8.4,
            fontweight="bold",
            va="center",
            ha="left",
            bbox=dict(facecolor=BG_AX, edgecolor="none", pad=1.3, alpha=0.82),
            zorder=5,
        )

    ax_l.set_yticks(py)
    ax_l.set_yticklabels(p_labels, color=TEXT_PRIMARY, fontsize=8.7)
    for t in ax_l.get_yticklabels():
        if "★" in t.get_text():
            t.set_color("#F6C497")
            t.set_fontweight("bold")

    ax_l.set_xlim(0, 88)
    ax_l.set_ylim(-0.65, len(pol_rows) - 0.35)
    ax_l.set_title("Breaking Historical Bull Bias (2024–2026 Polarity)", color=TEXT_PRIMARY, fontsize=10.8, fontweight="bold", pad=12)
    ax_l.set_xlabel("Share of Positive 5D Forecasts (%)", color=TEXT_PRIMARY, fontsize=9.8, labelpad=9)
    ax_l.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.145),
        frameon=True,
        facecolor="#0F172A",
        edgecolor=SPINE_COLOR,
        fontsize=8.0,
        labelcolor=TEXT_PRIMARY,
    )

    # -----------------------------------------------------------------------
    # RIGHT PANEL: Anti-TinyBenchmaxxing (RealHit40 % vs TinyFalseHit %)
    # -----------------------------------------------------------------------
    stacks = [
        "5D Chronos-2 / 3\n(Raw Point Blends)",
        "60D v5 + Seasonality\n(12 NoOv Slices ★)",
        "120D v5 + Live OECD\n(15Y Purged WF ★)",
        "20D v5 + Arb / LGBM\n(25 NoOv Slices ★)",
        "Tactical 5D v8\n(Two-Pillar Active ★)",
    ]
    rh40 = [5.0, 25.0, 25.3, 40.0, 58.3]
    tiny = [52.3, 33.3, 39.8, 38.5, 1.3]
    rh_lbls = ["1.3–5.0%", "25.0%", "25.3%", "40.0%", "58.3%"]
    tn_lbls = ["47.0–57.5%", "33.3%", "39.8%", "38.5%", "1.3%"]

    sy = np.arange(len(stacks))
    bh = 0.34
    b_rh = ax_r.barh(sy + bh / 2.0, rh40, height=bh, color=MINT, alpha=0.92, label="RealHit40 %  (Higher = Better)", zorder=3)
    b_tn = ax_r.barh(sy - bh / 2.0, tiny, height=bh, color=CORAL, alpha=0.86, label="TinyFalseHit %  (Lower = Better)", zorder=3)

    for bar, lbl in zip(b_rh, rh_lbls):
        ax_r.text(bar.get_width() + 1.3, bar.get_y() + bar.get_height() / 2.0, lbl, color="#86EFAC", fontsize=8.0, fontweight="bold", va="center", ha="left", zorder=5)
    for bar, lbl in zip(b_tn, tn_lbls):
        ax_r.text(bar.get_width() + 1.3, bar.get_y() + bar.get_height() / 2.0, lbl, color="#FCA5A5", fontsize=8.0, fontweight="bold", va="center", ha="left", zorder=5)

    ax_r.set_yticks(sy)
    ax_r.set_yticklabels(stacks, color=TEXT_PRIMARY, fontsize=8.5)
    for t in ax_r.get_yticklabels():
        if "Tactical 5D v8" in t.get_text():
            t.set_color("#86EFAC")
            t.set_fontweight("bold")

    ax_r.set_xlim(0, 74)
    ax_r.set_xticks([0, 15, 30, 45, 60])
    ax_r.set_xticklabels(["0%", "15%", "30%", "45%", "60%"])
    ax_r.set_title("Anti-TinyBenchmaxxing: Real Move Capture vs. Timid Hits", color=TEXT_PRIMARY, fontsize=10.8, fontweight="bold", pad=12)
    ax_r.set_xlabel("Verified Share of Realized Moves (%)  ·  Real LightGBM 4.7.0", color=TEXT_PRIMARY, fontsize=9.8, labelpad=9)
    ax_r.legend(
        loc="upper center",
        bbox_to_anchor=(0.48, -0.145),
        ncol=2,
        frameon=True,
        facecolor="#0F172A",
        edgecolor=SPINE_COLOR,
        fontsize=8.0,
        labelcolor=TEXT_PRIMARY,
    )

    fig.suptitle(
        "Terra Rara  |  Polarity Balance & Anti-TinyBenchmaxxing Audit (2024–2026)",
        color=TEXT_PRIMARY,
        fontsize=14.0,
        fontweight="bold",
        y=0.96,
    )
    fig.text(
        0.5,
        0.918,
        "Eliminating historical bull bias (left) & distinguishing real directional capture from attenuated near-zero predictions (right)",
        color=TEXT_MUTED,
        fontsize=9.3,
        ha="center",
    )

    fig.subplots_adjust(left=0.145, right=0.975, top=0.84, bottom=0.19, wspace=0.33)
    fig.savefig(out_path, dpi=200, facecolor=BG_FIG)
    plt.close(fig)


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out_5d = ASSETS_DIR / "model-family-evolution-5d.png"
    out_lt = ASSETS_DIR / "long-term-evolution-frontier.png"
    out_bf = ASSETS_DIR / "benchmark-frontier.png"
    out_ap = ASSETS_DIR / "amplitude-polarity-audit.png"
    build_5d_evolution_chart(out_5d)
    build_long_term_evolution_chart(out_lt)
    build_benchmark_frontier_chart(out_bf)
    build_amplitude_polarity_chart(out_ap)
    for p in (out_5d, out_lt, out_bf, out_ap):
        print(f"Wrote {p} ({p.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
