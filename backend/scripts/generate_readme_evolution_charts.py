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

    # Inverted X-axis: left = worse MAE/0, right = better MAE/0
    ax.set_xlim(1.088, 0.985)
    ax.set_ylim(-0.34, 0.44)

    # Sweet spot shaded region: MAE/0 < 1.000 & HAC Sharpe > +0.20
    sweet = Rectangle((0.985, 0.20), 0.015, 0.24, facecolor=MINT, alpha=0.07, edgecolor=MINT, lw=1.0, ls="--", zorder=1)
    ax.add_patch(sweet)
    ax.text(
        0.9925,
        0.415,
        "PRODUCTION\nFRONTIER",
        color=MINT,
        fontsize=8.3,
        fontweight="bold",
        ha="center",
        va="top",
        alpha=0.88,
        zorder=2,
    )

    # Reference axes
    ax.axvline(1.000, color=TEXT_MUTED, lw=1.0, ls="--", alpha=0.55, zorder=1)
    ax.axhline(0.000, color=TEXT_MUTED, lw=1.0, ls="--", alpha=0.45, zorder=1)
    ax.text(1.001, -0.325, "Naive-Zero\n(MAE/0 = 1.000)", color=TEXT_MUTED, fontsize=8.0, ha="right", va="bottom", alpha=0.8)

    # 1. TFT-ASRO Family (Copper comet tail)
    tft_x = [1.0116, 1.0008, 1.0062, 0.9955, 0.9944]
    tft_y = [-0.252, -0.241, 0.176, 0.280, 0.351]
    tft_g = [1, 2, 4, 4, 6]
    tft_sz = [55 + 24 * g for g in tft_g]
    draw_comet_trajectory(ax, tft_x, tft_y, COPPER, sizes=tft_sz, highlight_last=True, zorder=4)

    _annotate(ax, "TFT + 30 Macro/COT\n(1/8 gate, DA 45.6%)", (tft_x[0], tft_y[0]), (-14, -22), COPPER, fontsize=7.9, ha="right", arrow=True)
    _annotate(ax, "Panel-TFT 15y\n(2/8 gate)", (tft_x[1], tft_y[1]), (14, -10), COPPER, fontsize=7.9, ha="left", arrow=True)
    _annotate(ax, "Modern TFT 15y Exp\n(4/8 gate)", (tft_x[2], tft_y[2]), (-16, 16), COPPER, fontsize=8.0, ha="right", arrow=True)
    _annotate(ax, "Modern TFT-ASRO 5y\n(4/8 gate, MAE 0.9955)", (tft_x[3], tft_y[3]), (16, -22), COPPER, fontsize=8.0, ha="left", arrow=True)
    _annotate(
        ax,
        "TFT-ASRO + Chronos-2\n★ 6/8 gate · SR +0.351 · MAE 0.9944",
        (tft_x[4], tft_y[4]),
        (-18, 14),
        "#F6C497",
        fontsize=8.6,
        weight="bold",
        ha="right",
        arrow=True,
    )

    # 2. Foundation Model Family (Sapphire comet tail)
    fnd_x = [1.0035, 1.0355, 1.0272, 1.0315]
    fnd_y = [0.024, 0.039, 0.120, 0.199]
    fnd_g = [6, 5, 7, 7]
    fnd_sz = [55 + 24 * g for g in fnd_g]
    draw_comet_trajectory(ax, fnd_x, fnd_y, SAPPHIRE, sizes=fnd_sz, highlight_last=False, zorder=3)

    _annotate(ax, "TimesFM 2.5\n(200M ZS, 6/8)", (fnd_x[0], fnd_y[0]), (-20, -24), SAPPHIRE, fontsize=7.9, ha="right", arrow=True)
    _annotate(ax, "Chronos-2 + Core5 Cov\n(5/8 gate)", (fnd_x[1], fnd_y[1]), (0, -28), SAPPHIRE, fontsize=7.9, ha="center", arrow=True)
    _annotate(ax, "Chronos-Bolt Small\n(7/8 gate)", (fnd_x[2], fnd_y[2]), (14, -6), SAPPHIRE, fontsize=7.9, ha="left", arrow=True)
    _annotate(ax, "Chronos-2 Univariate\n(120M ZS · 7/8 gate)", (fnd_x[3], fnd_y[3]), (0, 18), "#93C5FD", fontsize=8.2, weight="bold", ha="center", arrow=True)

    # 3. Tabular GBDT / Linear Family (Mint comet tail)
    tab_x = [1.0045, 1.0035, 1.0136]
    tab_y = [-0.023, 0.068, 0.112]
    tab_g = [2, 2, 2]
    tab_sz = [55 + 24 * g for g in tab_g]
    draw_comet_trajectory(ax, tab_x, tab_y, MINT, sizes=tab_sz, highlight_last=False, zorder=2)

    _annotate(ax, "LightGBM Q\n(2/8)", (tab_x[0], tab_y[0]), (14, -14), MINT, fontsize=7.8, ha="left", arrow=True)
    _annotate(ax, "CatBoost Q\n(2/8)", (tab_x[1], tab_y[1]), (14, 14), MINT, fontsize=7.8, ha="left", arrow=True)
    _annotate(ax, "Ridge VolNorm\n(2/8)", (tab_x[2], tab_y[2]), (-14, 16), MINT, fontsize=7.9, ha="right", arrow=True)

    # 4. Standalone Baselines (Coral, intentionally unconnected)
    base_pts = [
        ("Theta 126d\n(Statistical, 4/8)", 1.0036, -0.109, 4, (14, -10), "left"),
        ("PatchTST Micro\n(4/8 gate)", 1.0451, -0.072, 4, (0, -24), "center"),
        ("DLinear Quantile\n(4/8 gate, 1.080)", 1.0796, -0.028, 4, (14, 16), "left"),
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
        _annotate(ax, lbl, (bx, by), offset, CORAL, fontsize=7.9, ha=ha, arrow=True)

    # Dec 2026 Chronos-3 NO-GO Callout Box (bottom-left empty area)
    box = FancyBboxPatch(
        (1.031, -0.308),
        0.050,
        0.132,
        boxstyle="round,pad=0.002,rounding_size=0.004",
        facecolor="#131C2E",
        edgecolor=SAPPHIRE,
        linewidth=1.0,
        alpha=0.92,
        zorder=6,
    )
    ax.add_patch(box)
    ax.text(
        1.056,
        -0.194,
        "DEC 2026 AUDIT  ·  CHRONOS-3 → NO-GO",
        color="#93C5FD",
        fontsize=8.3,
        fontweight="bold",
        ha="center",
        va="top",
        zorder=7,
    )
    ax.text(
        1.056,
        -0.226,
        "Tested small (156M), base (473M), large (1.5B)\n"
        "+ macro/phys covariates & max/min aggregation.\n"
        "Rejected: CSCV PBO 0.74 · CPU 3.6–7.8 GB RAM\n"
        "· cov eroded TFT orthogonality · MCS parity.",
        color=TEXT_MUTED,
        fontsize=7.7,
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

    ax.set_xlabel("Pooled MAE / Naive Zero Ratio   (Lower = Better  →)", color=TEXT_PRIMARY, fontsize=10.5, labelpad=10, fontweight="medium")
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
        "Same-family generations connected by comet-tail trajectories; distinct families plotted separately · Marker size = strict Quality Gate passes (/8)",
        color=TEXT_MUTED,
        fontsize=9.4,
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
    # LEFT PANEL: Structural Horizon Comet-Tail Evolution (PF vs Gate Score)
    # -----------------------------------------------------------------------
    ax_l.set_xlim(0.92, 3.88)
    ax_l.set_ylim(59, 108)
    ax_l.axhline(70.0, color=TEXT_MUTED, lw=0.9, ls="--", alpha=0.45, zorder=1)
    ax_l.text(3.84, 68.7, "Gate Score Reference (70)", color=TEXT_MUTED, fontsize=7.6, ha="right", va="top", alpha=0.8)

    # 20D Horizon Family (Copper comet tail)
    x20, y20 = [1.44, 1.53], [80.0, 85.6]
    draw_comet_trajectory(ax_l, x20, y20, COPPER, sizes=[105, 150], highlight_last=True, zorder=4)
    _annotate(ax_l, "20D Old v5\n(CatBoost 0.30, Gate 80.0)", (x20[0], y20[0]), (14, -12), COPPER, fontsize=7.8, ha="left", arrow=True)
    _annotate(
        ax_l,
        "20D v5 + Arb / LGBM ★\nGate 85.6 · 0 warns · NOSh +0.91",
        (x20[1], y20[1]),
        (12, 16),
        "#F6C497",
        fontsize=8.3,
        weight="bold",
        ha="left",
        arrow=True,
    )

    # 60D Horizon Family (Mint comet + dashed NO-GO branches)
    x60_base, y60_base = 1.74, 72.9
    nogo_60 = [
        ("60D Lead60+Ridge\n(NO-GO, Gate 65.2)", 1.17, 65.2, (0, -24), "center"),
        ("60D HybPool\n(NO-GO, Gate 72.9)", 1.49, 72.9, (-10, 18), "center"),
    ]
    for lbl, nx, ny, off, ha in nogo_60:
        ax_l.plot([x60_base, nx], [y60_base, ny], color=CORAL, ls="--", lw=1.2, alpha=0.65, zorder=2)
        ax_l.scatter([nx], [ny], s=75, marker="x", color=CORAL, linewidths=2.0, zorder=4)
        _annotate(ax_l, lbl, (nx, ny), off, CORAL, fontsize=7.6, ha=ha, arrow=False)

    ax_l.scatter([x60_base], [y60_base], s=150 * 2.9, color=MINT, alpha=0.18, edgecolors="none", zorder=3)
    ax_l.scatter([x60_base], [y60_base], s=150 * 1.45, marker="*", color=MINT, edgecolors="#FFFFFF", linewidths=0.9, zorder=5)
    _annotate(
        ax_l,
        "60D v5 + Seasonality ★\nPF 1.74 · Gate 72.9 · NOSh +0.49\n(Live DB Gate 78.3, Tiny 40.2%)",
        (x60_base, y60_base),
        (16, -8),
        "#86EFAC",
        fontsize=8.1,
        weight="bold",
        ha="left",
        arrow=True,
    )

    # 120D Horizon Family (Violet comet tail)
    x120, y120 = [3.50, 3.02], [100.0, 99.2]
    draw_comet_trajectory(ax_l, x120, y120, VIOLET, sizes=[105, 150], highlight_last=True, zorder=4)
    _annotate(
        ax_l,
        "120D Dead FRED OECD\n(NaN '24–'26 · NOSh +0.39 · 2/6 sl)",
        (x120[0], y120[0]),
        (-18, 22),
        VIOLET,
        fontsize=7.7,
        ha="center",
        arrow=True,
    )
    _annotate(
        ax_l,
        "120D Live OECD SDMX ★\nNOSh +0.39 → +0.60 · DA 59.8%\nGate 99.2 · Live 2026-11 data (3/6 sl)",
        (x120[1], y120[1]),
        (-18, -26),
        "#DDD6FE",
        fontsize=8.2,
        weight="bold",
        ha="right",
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
        fontsize=8.1,
        labelcolor=TEXT_PRIMARY,
        borderpad=0.65,
    )
    leg_l.set_zorder(9)

    ax_l.set_title("15Y Purged Walk-Forward Evolution (Real LightGBM 4.7.0)", color=TEXT_PRIMARY, fontsize=11.0, fontweight="bold", pad=12)
    ax_l.set_xlabel("Scenario Profit Factor  (Higher = Better  →)", color=TEXT_PRIMARY, fontsize=10.0, labelpad=9)
    ax_l.set_ylabel("Strict Quality Gate Score  (/100)", color=TEXT_PRIMARY, fontsize=10.0, labelpad=9)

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
    rh40_vals = [22.1, 25.0, 26.9, 24.0, 40.0]
    callouts = [
        "NOSh +0.60\nPF 3.02 · Gate 99.2",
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


def main() -> None:
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    out_5d = ASSETS_DIR / "model-family-evolution-5d.png"
    out_lt = ASSETS_DIR / "long-term-evolution-frontier.png"
    build_5d_evolution_chart(out_5d)
    build_long_term_evolution_chart(out_lt)
    print(f"Wrote {out_5d} ({out_5d.stat().st_size // 1024} KB)")
    print(f"Wrote {out_lt} ({out_lt.stat().st_size // 1024} KB)")


if __name__ == "__main__":
    main()
