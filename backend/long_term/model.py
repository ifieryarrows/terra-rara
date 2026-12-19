"""Empirically validated Long-Term Structural Engine v2 (20D / 60D / 120D).

Architecture grounded in 15-year Colab GPU benchmarks + 12-month real-time
out-of-sample replay (`docs` & benchmark validation):

1. **TabM-Quantile (Gorishniy et al., ICLR 2025)** on compact structural core
   (`STRUCTURAL_CORE_FEATURES`, F0=11): Periodic Linear Embeddings (`PLR`) +
   rank-1 BatchEnsemble (`k=8`) supervised directly with 5-quantile Pinball loss
   ``[0.10, 0.25, 0.50, 0.75, 0.90]``.
2. **CatBoost MultiQuantile** fit on strictly causal per-fold Spearman MRMR
   features (`top_k=12` for 20D/60D, `15` for 120D), failing open to
   ``HistGradientBoostingRegressor(loss="quantile")``.
3. **LightGBM Quantile** fit on strictly causal per-fold Spearman MRMR features,
   failing open to ``HistGradientBoostingRegressor(loss="quantile")``.
4. **RidgeCV Macro Anchor** (`alphas=(5..500)`) on ``F0_CORE`` providing
   empirical residual quantiles and signed ``key_drivers`` attribution.
5. **Damped-trend Theta** econometric baseline + Gaussian quantile envelope.
6. **Gated Causal Split-CQR + Quality Gate v2**: Conformal interval adjustment
   engages only when sliding realized OOS PI80 coverage drifts outside
   ``[0.75, 0.86]``; numeric price target promotion vs. structural regime
   presentation is governed by ``app.quality_gate.evaluate_long_term_quality_gate``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Mapping, Optional

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression, QuantileRegressor, Ridge, RidgeCV
from sklearn.preprocessing import RobustScaler, StandardScaler

from app.quality_gate import evaluate_long_term_quality_gate
from long_term.features import FEATURE_CATALOG, compute_macro_scorecard
from long_term.schemas import (
    DisplayModeType,
    InstitutionalRatingType,
    LongTermDataWindow,
    LongTermDriverItem,
    LongTermEnsembleComponents,
    LongTermHorizonForecast,
    LongTermMacroScorecard,
    LongTermOutlookResponse,
    LongTermValidationSummary,
    StanceType,
    ValuationRegimeType,
)

if TYPE_CHECKING:  # pragma: no cover
    from long_term.backtest import WalkForwardHorizonResult
    from long_term.features import LongTermPanelBundle

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HorizonSpec:
    key: str
    label: str
    days: int
    weeks: int
    annualisation: float
    target_col: str


HORIZONS: dict[str, HorizonSpec] = {
    "20D": HorizonSpec("20D", "1 Month (20D)", 20, 4, 12.0, "target_log_ret_4w"),
    "60D": HorizonSpec("60D", "1 Quarter (60D)", 60, 12, 4.0, "target_log_ret_12w"),
    "120D": HorizonSpec("120D", "6 Months (120D)", 120, 26, 2.0, "target_log_ret_26w"),
}

# Full F2 Theory-of-Storage + non-linear COT + causal macro feature basis.
MODEL_FEATURES: tuple[str, ...] = (
    "hg_sma10w_ratio",
    "hg_sma40w_ratio",
    "hg_dd52",
    "hg_vol26",
    "dxy_ret26",
    "real_yield_10y",
    "real_yield_chg26",
    "breakeven_10y_z",
    "fxa_ret26",
    "cl_ret12",
    "usdcnh_ret12",
    "usdcnh_ret26",
    "miners_vs_hg_12w",
    "copx_vs_hg_12w",
    "hg_gc_ret12",
    "hg_gc_z104",
    "lme_scarcity",
    "lme_stock_pctl_3y",
    "lme_roll_yield_ann",
    "lme_tightness_convex",
    "lme_stock_accel",
    "lme_stock_chg12w",
    "cot_mm_net_pct_oi",
    "cot_mm_flow_4w",
    "cot_mm_flow_12w",
    "cot_mm_crowding_z156",
    "cot_mm_crowding_convex",
    "cot_spec_vs_prod_div",
    "t10y2y",
    "indpro_yoy",
    "vix_z52",
    "season_sin",
)

# Compact F0 structural core (11 macro, USD/CNH, physical LME & CFTC COT signals + restocking seasonality).
STRUCTURAL_CORE_FEATURES: tuple[str, ...] = (
    "real_yield_10y",
    "real_yield_chg26",
    "dxy_ret26",
    "usdcnh_ret26",
    "t10y2y",
    "indpro_yoy",
    "lme_scarcity",
    "lme_stock_pctl_3y",
    "lme_roll_yield_ann",
    "cot_mm_net_pct_oi",
    "cot_mm_crowding_z156",
    "season_sin",
)

# Tactical 20D structural set adding medium-horizon copper trend & China equity impulse.
TACTICAL_STRUCTURAL_FEATURES: tuple[str, ...] = (
    "hg_sma40w_ratio",
    "hg_gc_z104",
    "gxc_ret26",
) + STRUCTURAL_CORE_FEATURES

# Horizon-specific sign-stable leading cores (10-fold purged OOS validated across 2012-19 & 2020-26)
LEADING_20D_CORE: tuple[str, ...] = (
    "ewy_vs_hg_12w",
    "ewy_vs_hg_z52",
    "si_vs_hg_z52",
    "audusd_vs_hg_z52",
    "hg_clp_div_z52",
    "hg_gc_z104",
    "hg_sma40w_ratio",
    "dxy_ret26",
    "lme_roll_yield_ann",
    "comex_lme_arb_chg4w",
)
LEADING_20D_NEW_MARKERS: tuple[str, ...] = (
    "ewy_vs_hg_12w",
    "si_vs_hg_z52",
    "audusd_vs_hg_z52",
    "hg_clp_div_z52",
)
LEADING_20D_POOL_EXTRA: tuple[str, ...] = (
    "ewy_vs_hg_26w",
    "smh_vs_hg_12w",
    "hyg_ret26",
    "comex_lme_arb",
    "lme_stock_pctl_3y",
    "season_sin",
    "real_yield_chg26",
    "hg_dd52",
    "vix_z52",
)

LEADING_120D_CORE: tuple[str, ...] = (
    "oecd_us_cli",
    "oecd_cn_cli_chg12w",
    "fed_liq_impulse",
    "nfci_chg26w",
    "hyg_ret26",
    "ewy_vs_hg_12w",
    "smh_vs_hg_12w",
    "lme_scarcity",
    "lme_roll_yield_ann",
    "dxy_ret26",
)
LEADING_120D_NEW_MARKERS: tuple[str, ...] = (
    "oecd_us_cli",
    "oecd_cn_cli_chg12w",
    "fed_liq_impulse",
    "nfci_chg26w",
    "hyg_ret26",
    "ewy_vs_hg_12w",
    "smh_vs_hg_12w",
)
LEADING_120D_POOL_EXTRA: tuple[str, ...] = (
    "hyg_ret12",
    "lme_stock_pctl_3y",
    "cot_mm_crowding_z156",
    "real_yield_10y",
    "indpro_yoy",
    "fxa_ret26",
    "audusd_vs_hg_z52",
)

QUANTILE_LEVELS: tuple[float, ...] = (0.10, 0.25, 0.50, 0.75, 0.90)


def sample_weights_exp_decay(n: int, half_life_weeks: Optional[float]) -> np.ndarray:
    """Normalized exponential recency weights (mean == 1.0) mitigating macro regime drift."""
    if n <= 0:
        return np.ones(0, dtype=np.float64)
    if half_life_weeks is None or half_life_weeks <= 0:
        return np.ones(n, dtype=np.float64)
    ages = np.arange(n - 1, -1, -1, dtype=np.float64)
    w = np.exp(-math.log(2.0) * ages / float(half_life_weeks))
    m = float(np.mean(w))
    return (w / m) if m > 1e-12 else np.ones(n, dtype=np.float64)


@dataclass(frozen=True)
class LongTermModelParams:
    ridge_alpha: float = 3000.0
    ridge_window: int = 260
    z_clip: float = 3.5
    x_clip: float = 4.5
    theta_lookback: int = 64
    theta_phi: float = 0.85
    ridge_weight: float = 0.20
    logit_C: float = 0.05
    logit_weight: float = 0.0
    regime_k: float = 0.5
    min_z_scale: float = 0.85
    min_feature_coverage: float = 0.70
    min_train_rows: int = 80
    stance_edge: float = 0.12
    enable_committee: bool = True
    # Legacy alias weights + empirically proven v3 horizon committee defaults
    catboost_weight: float = 0.25
    xgboost_weight: float = 0.25
    mlp_weight: float = 0.25
    theta_weight: float = 0.25
    tree_iterations: int = 120
    mlp_epochs: int = 32
    mlp_weight_decay: float = 2e-2
    mlp_hidden: int = 36
    mlp_dropout: float = 0.35
    mlp_lr: float = 1.5e-3
    mlp_seeds: tuple[int, ...] = (42, 137)
    tabm_ensemble_k: int = 8
    mrmr_top_k_short: int = 12
    mrmr_top_k_long: int = 15
    neural_decay_half_life_weeks: float = 260.0
    tree_decay_half_life_weeks: float = 156.0
    ccc_loss_weight: float = 0.25
    madl_loss_weight: float = 0.08
    shrinkage_prior_blocks: float = 6.0
    default_shrinkage_alpha: float = 1.00
    min_shrinkage_alpha: float = 0.85
    max_shrinkage_alpha: float = 1.25
    target_magnitude_ratio: float = 0.55
    enable_shrinkage: bool = False
    consensus_dispersion_gamma_20d: float = 0.0
    consensus_dispersion_gamma_60d: float = 0.0
    consensus_dispersion_gamma_120d: float = 0.0
    consensus_gate_20d_min_agreement: float = 0.70
    consensus_gate_60d_min_agreement: float = 0.65
    consensus_gate_120d_min_agreement: float = 0.65

    def effective_consensus_min_agreement(self, horizon_weeks: int) -> float:
        if horizon_weeks <= 4:
            return float(self.consensus_gate_20d_min_agreement)
        if horizon_weeks <= 12:
            return float(self.consensus_gate_60d_min_agreement)
        return float(self.consensus_gate_120d_min_agreement)

    def effective_consensus_gamma(self, horizon_weeks: int) -> float:
        if horizon_weeks <= 4:
            return float(self.consensus_dispersion_gamma_20d)
        if horizon_weeks <= 12:
            return float(self.consensus_dispersion_gamma_60d)
        return float(self.consensus_dispersion_gamma_120d)

    def effective_ridge_alpha(self, horizon_weeks: int) -> float:
        return float(self.ridge_alpha * max(1.0, horizon_weeks / 4.0) ** 0.8)

    def effective_ridge_weight(self, horizon_weeks: int) -> float:
        if horizon_weeks <= 4:
            return 0.30
        if horizon_weeks <= 12:
            return 0.0
        return 0.30

    def effective_theta_phi(self, horizon_weeks: int) -> float:
        if abs(self.theta_phi - 0.85) < 1e-9:
            if horizon_weeks <= 4:
                return 0.85
            if horizon_weeks <= 12:
                return 0.90
            return 0.92
        return float(self.theta_phi)

    def normalized_v2_weights(
        self, horizon_weeks: Optional[int] = None
    ) -> tuple[float, float, float, float, float]:
        """Return ``(w_tabm, w_catboost, w_lgbm, w_ridge, w_theta)`` summing to 1.0."""
        is_default_equal = (
            abs(self.catboost_weight - 0.25) < 1e-9
            and abs(self.xgboost_weight - 0.25) < 1e-9
            and abs(self.mlp_weight - 0.25) < 1e-9
            and abs(self.theta_weight - 0.25) < 1e-9
        )
        if is_default_equal:
            if horizon_weeks is not None and horizon_weeks <= 4:
                return (0.50, 0.10, 0.15, 0.20, 0.05)
            if horizon_weeks is not None and horizon_weeks <= 12:
                return (0.45, 0.20, 0.25, 0.05, 0.05)
            return (0.40, 0.30, 0.20, 0.00, 0.10)

        w_cb, w_lgbm, w_tabm, w_th = self.normalized_committee_weights(horizon_weeks)
        return (w_tabm, w_cb, w_lgbm, 0.0, w_th)

    def normalized_v3_weights(
        self, horizon_weeks: Optional[int] = None
    ) -> tuple[float, float, float, float, float, float]:
        """Return clean orthogonal v5 ``(w_tabm, w_cb, w_lgbm, w_signmag, w_ridge, w_theta)`` summing to 1.0."""
        is_default_equal = (
            abs(self.catboost_weight - 0.25) < 1e-9
            and abs(self.xgboost_weight - 0.25) < 1e-9
            and abs(self.mlp_weight - 0.25) < 1e-9
            and abs(self.theta_weight - 0.25) < 1e-9
        )
        if is_default_equal:
            if horizon_weeks is not None and horizon_weeks <= 4:
                return (0.50, 0.00, 0.20, 0.00, 0.30, 0.00)
            if horizon_weeks is not None and horizon_weeks <= 12:
                return (0.30, 0.00, 0.55, 0.00, 0.00, 0.15)
            return (0.35, 0.00, 0.35, 0.00, 0.30, 0.00)

        w_cb, w_lgbm, w_tabm, w_th = self.normalized_committee_weights(horizon_weeks)
        return (w_tabm, w_cb, w_lgbm, 0.0, 0.0, w_th)

    def normalized_v4_weights(
        self, horizon_weeks: Optional[int] = None
    ) -> tuple[float, float, float, float, float, float]:
        """Alias for orthogonal weights ``(w_tabm, w_cb, w_lgbm, w_signmag, w_ridge, w_theta)``."""
        return self.normalized_v3_weights(horizon_weeks)

    def normalized_v5_weights(
        self, horizon_weeks: Optional[int] = None
    ) -> tuple[float, float, float, float, float, float]:
        """Horizon-specific leading orthogonal weights ``(w_tabm, w_cb, w_lgbm, w_signmag, w_ridge, w_theta)``."""
        return self.normalized_v3_weights(horizon_weeks)

    def normalized_committee_weights(
        self, horizon_weeks: Optional[int] = None
    ) -> tuple[float, float, float, float]:
        """Legacy 4-tuple adapter ``(catboost, lgbm_or_xgb, tabm_or_mlp, theta)``."""
        is_default_equal = (
            abs(self.catboost_weight - 0.25) < 1e-9
            and abs(self.xgboost_weight - 0.25) < 1e-9
            and abs(self.mlp_weight - 0.25) < 1e-9
            and abs(self.theta_weight - 0.25) < 1e-9
        )
        if horizon_weeks is not None and is_default_equal:
            if horizon_weeks <= 4:
                return (0.10, 0.15, 0.70, 0.05)
            if horizon_weeks <= 12:
                return (0.20, 0.25, 0.50, 0.05)
            return (0.30, 0.20, 0.40, 0.10)
        raw = np.array(
            [
                max(0.0, self.catboost_weight),
                max(0.0, self.xgboost_weight),
                max(0.0, self.mlp_weight),
                max(0.0, self.theta_weight),
            ],
            dtype=np.float64,
        )
        total = float(raw.sum())
        if total <= 1e-12:
            return (0.25, 0.25, 0.25, 0.25)
        raw /= total
        return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))


DEFAULT_PARAMS = LongTermModelParams()


# ---------------------------------------------------------------------------
# Feature selection, causal MRMR screening & horizon frames
# ---------------------------------------------------------------------------


def select_model_features(
    panel: pd.DataFrame,
    params: LongTermModelParams = DEFAULT_PARAMS,
    warmup_rows: int = 52,
    horizon_weeks: Optional[int] = None,
) -> list[str]:
    """Return model features present in the panel with adequate post-warmup coverage."""
    body = panel.iloc[warmup_rows:] if len(panel) > warmup_rows + 20 else panel

    def _filter_available(candidates: tuple[str, ...]) -> list[str]:
        cols: list[str] = []
        for col in candidates:
            if col not in panel.columns:
                continue
            coverage = float(pd.to_numeric(body[col], errors="coerce").notna().mean()) if len(body) else 0.0
            if coverage >= params.min_feature_coverage:
                cols.append(col)
        return cols

    if horizon_weeks is not None:
        if horizon_weeks > 12:
            lead120 = _filter_available(LEADING_120D_CORE)
            lead120_markers = sum(1 for c in LEADING_120D_NEW_MARKERS if c in lead120)
            if len(lead120) >= 6 and lead120_markers >= 3:
                return lead120
            structural = _filter_available(STRUCTURAL_CORE_FEATURES)
            if sum(1 for c in structural if c != "season_sin") >= 5:
                return structural
        elif horizon_weeks >= 12:
            structural = _filter_available(STRUCTURAL_CORE_FEATURES)
            if sum(1 for c in structural if c != "season_sin") >= 5:
                return structural
        else:
            lead20 = _filter_available(LEADING_20D_CORE)
            lead20_markers = sum(1 for c in LEADING_20D_NEW_MARKERS if c in lead20)
            if len(lead20) >= 5 and lead20_markers >= 2:
                return lead20
            tactical = _filter_available(TACTICAL_STRUCTURAL_FEATURES)
            if len(tactical) >= 6:
                return tactical

    return _filter_available(MODEL_FEATURES)


def select_candidate_feature_universe(
    panel: pd.DataFrame,
    horizon_weeks: Optional[int] = None,
) -> list[str]:
    """Return static schema-only candidate features for fold-causal walk-forward selection.

    Inspects ONLY ``panel.columns`` (never future values or NaN coverage) so each
    walk-forward fold can evaluate feature coverage and core-tier switching strictly
    on its own training slice.
    """
    if horizon_weeks is not None:
        if horizon_weeks > 12:
            raw: tuple[str, ...] = (*LEADING_120D_CORE, *STRUCTURAL_CORE_FEATURES)
        elif horizon_weeks >= 12:
            raw = STRUCTURAL_CORE_FEATURES
        else:
            raw = (*LEADING_20D_CORE, *TACTICAL_STRUCTURAL_FEATURES)
        present = list(dict.fromkeys(c for c in raw if c in panel.columns))
        if len(present) >= 5:
            return present
    return [c for c in MODEL_FEATURES if c in panel.columns]


def select_causal_mrmr_indices(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    *,
    top_k: int = 12,
    min_coverage: float = 0.40,
    redundancy_penalty: float = 0.55,
) -> list[int]:
    """Strictly causal Spearman ``|r| - lambda * mean(|corr|)`` MRMR on training matrix."""
    X_arr = np.asarray(X_tr, dtype=np.float64)
    y_arr = np.asarray(y_tr, dtype=np.float64)
    if X_arr.ndim != 2 or X_arr.shape[1] == 0 or X_arr.shape[0] < 10:
        return []

    n_cols = X_arr.shape[1]
    cov = np.mean(np.isfinite(X_arr), axis=0)
    cand = [j for j in range(n_cols) if cov[j] >= min_coverage]
    if not cand:
        cand = list(range(n_cols))

    # Median impute strictly on training slice
    X_imp = X_arr[:, cand].copy()
    meds = np.nanmedian(X_imp, axis=0)
    meds = np.where(np.isfinite(meds), meds, 0.0)
    for idx_j in range(X_imp.shape[1]):
        mask = ~np.isfinite(X_imp[:, idx_j])
        if np.any(mask):
            X_imp[mask, idx_j] = meds[idx_j]

    stds = np.std(X_imp, axis=0)
    active_pos = [pos for pos, sd in enumerate(stds) if float(sd) > 1e-8]
    if not active_pos:
        return cand[: min(top_k, len(cand))]

    cand = [cand[pos] for pos in active_pos]
    X_imp = X_imp[:, active_pos]
    if len(cand) <= top_k:
        return cand

    rel: dict[int, float] = {}
    for pos, orig_idx in enumerate(cand):
        try:
            rho, _ = stats.spearmanr(X_imp[:, pos], y_arr)
            rel[orig_idx] = abs(float(rho)) if np.isfinite(rho) else 0.0
        except Exception:
            rel[orig_idx] = 0.0

    # Rank matrix -> correlation matrix
    ranks = np.apply_along_axis(stats.rankdata, 0, X_imp)
    corr_mat = np.abs(np.corrcoef(ranks, rowvar=False))
    corr_mat = np.nan_to_num(corr_mat, nan=0.0)
    pos_map = {orig_idx: pos for pos, orig_idx in enumerate(cand)}

    selected: list[int] = []
    remaining = set(cand)
    for _ in range(min(top_k, len(cand))):
        best_c: Optional[int] = None
        best_score = -1e9
        for c in remaining:
            r_score = rel[c]
            if not selected:
                red = 0.0
            else:
                ci = pos_map[c]
                red = float(np.mean([corr_mat[ci, pos_map[s]] for s in selected]))
            score = r_score - redundancy_penalty * red
            if score > best_score:
                best_score = score
                best_c = c
        if best_c is None:
            break
        selected.append(best_c)
        remaining.remove(best_c)
    return selected


@dataclass
class HorizonFrame:
    """Aligned numpy views of one horizon's supervised problem."""

    spec: HorizonSpec
    features: list[str]
    X: np.ndarray  # (n, k) primary feature matrix
    y: np.ndarray  # forward log return (NaN where unknown)
    sigma_h: np.ndarray  # causal horizon volatility
    feature_ok: np.ndarray
    trainable: np.ndarray
    index: pd.DatetimeIndex
    pool_features: Optional[list[str]] = None
    pool_X: Optional[np.ndarray] = None


def build_horizon_frame(panel: pd.DataFrame, spec: HorizonSpec, features: list[str]) -> HorizonFrame:
    X = panel[features].to_numpy(dtype=np.float64) if features else np.zeros((len(panel), 0))
    if spec.weeks <= 4 and any(c in features for c in LEADING_20D_NEW_MARKERS):
        extra: tuple[str, ...] = (*LEADING_20D_POOL_EXTRA, *MODEL_FEATURES)
    elif spec.weeks > 12 and any(c in features for c in LEADING_120D_NEW_MARKERS):
        extra = (*LEADING_120D_POOL_EXTRA, *MODEL_FEATURES)
    else:
        extra = MODEL_FEATURES
    pool_cols = list(dict.fromkeys([c for c in (*features, *extra) if c in panel.columns]))
    pool_X = panel[pool_cols].to_numpy(dtype=np.float64) if pool_cols else X
    y = pd.to_numeric(panel[spec.target_col], errors="coerce").to_numpy(dtype=np.float64)
    sigma_w = pd.to_numeric(panel["sigma_w"], errors="coerce").to_numpy(dtype=np.float64)
    sigma_h = sigma_w * math.sqrt(spec.weeks)
    feature_ok = np.isfinite(sigma_h) & (sigma_h > 0.0)
    if X.shape[1]:
        # Strictly row-local availability check evaluated on the horizon's primary
        # tier columns (static schema match only, zero future lookahead) so multi-tier
        # candidate universes do not drop valid early rows due to fallback-tier NaNs.
        if spec.weeks > 12 and sum(1 for c in LEADING_120D_NEW_MARKERS if c in features) >= 3:
            primary_idx = [i for i, c in enumerate(features) if c in LEADING_120D_CORE]
        elif spec.weeks <= 4 and sum(1 for c in LEADING_20D_NEW_MARKERS if c in features) >= 2:
            primary_idx = [i for i, c in enumerate(features) if c in LEADING_20D_CORE]
        else:
            primary_idx = list(range(X.shape[1]))
        X_check = X[:, primary_idx] if primary_idx else X
        finite_ratio = np.mean(np.isfinite(X_check), axis=1)
        feature_ok &= finite_ratio >= 0.50
    trainable = feature_ok & np.isfinite(y)
    return HorizonFrame(
        spec,
        features,
        X,
        y,
        sigma_h,
        feature_ok,
        trainable,
        panel.index,
        pool_features=pool_cols,
        pool_X=pool_X,
    )


# ---------------------------------------------------------------------------
# Damped-trend Theta
# ---------------------------------------------------------------------------

_SES_ALPHAS = np.linspace(0.05, 1.0, 20)


def ses_final_level(values: np.ndarray, alphas: np.ndarray = _SES_ALPHAS) -> float:
    vals = np.asarray(values, dtype=np.float64)
    if vals.size == 0:
        return float("nan")
    level = np.full(alphas.shape, vals[0], dtype=np.float64)
    sse = np.zeros(alphas.shape, dtype=np.float64)
    for obs in vals[1:]:
        err = obs - level
        sse += err * err
        level = level + alphas * err
    return float(level[int(np.argmin(sse))])


@dataclass
class ThetaComponents:
    ses_level: np.ndarray
    slope: np.ndarray
    trend_last: np.ndarray
    y_last: np.ndarray

    def forecast_log_return(self, positions: np.ndarray, horizon_weeks: int, phi: float) -> np.ndarray:
        pos = np.asarray(positions, dtype=int)
        damped_steps = float(sum(phi**k for k in range(1, horizon_weeks + 1)))
        fc = 0.5 * (self.ses_level[pos] + self.trend_last[pos] + self.slope[pos] * damped_steps)
        out = fc - self.y_last[pos]
        return np.where(np.isfinite(out), np.clip(out, -0.45, 0.45), 0.0)


def compute_theta_components(log_prices: np.ndarray, lookback: int = 64, min_obs: int = 24) -> ThetaComponents:
    """Pre-compute causal Theta state for every origin (uses only prices up to the origin)."""
    lp = np.asarray(log_prices, dtype=np.float64)
    n = lp.size
    ses = np.full(n, np.nan)
    slope_arr = np.full(n, np.nan)
    trend_last = np.full(n, np.nan)
    y_last = np.full(n, np.nan)
    for i in range(n):
        window = lp[max(0, i - lookback + 1) : i + 1]
        window = window[np.isfinite(window)]
        if window.size < min_obs:
            continue
        x = np.arange(window.size, dtype=np.float64)
        slope, intercept = np.polyfit(x, window, 1)
        trend = intercept + slope * x
        theta2 = 2.0 * window - trend
        ses[i] = ses_final_level(theta2)
        slope_arr[i] = slope
        trend_last[i] = trend[-1]
        y_last[i] = window[-1]
    return ThetaComponents(ses, slope_arr, trend_last, y_last)


# ---------------------------------------------------------------------------
# Standardization & RidgeCV macro-trend anchor
# ---------------------------------------------------------------------------


@dataclass
class CausalPreprocessor:
    medians: np.ndarray
    scaler: Optional[Any]
    x_clip: float
    selected_indices: Optional[list[int]] = None

    def transform(self, X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
        if self.selected_indices is not None:
            if not self.selected_indices:
                return np.zeros((X2.shape[0], 0), dtype=np.float64)
            X2 = X2[:, self.selected_indices]
        if X2.shape[1] == 0 or self.scaler is None:
            return np.zeros((X2.shape[0], 0), dtype=np.float64)
        imp = np.where(np.isfinite(X2), X2, self.medians[None, :])
        Xs = self.scaler.transform(imp)
        Xs = np.where(np.isfinite(Xs), Xs, 0.0)
        return np.clip(Xs, -self.x_clip, self.x_clip)


def fit_causal_preprocessor(
    X: np.ndarray,
    x_clip: float,
    *,
    use_robust: bool = False,
    selected_indices: Optional[list[int]] = None,
) -> CausalPreprocessor:
    X2 = np.atleast_2d(np.asarray(X, dtype=np.float64))
    if selected_indices is not None:
        if not selected_indices:
            return CausalPreprocessor(np.zeros(0, dtype=np.float64), None, x_clip, selected_indices)
        X2 = X2[:, selected_indices]
    if X2.shape[1] == 0:
        return CausalPreprocessor(np.zeros(0, dtype=np.float64), None, x_clip, selected_indices)
    med = np.nanmedian(X2, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    imp = np.where(np.isfinite(X2), X2, med[None, :])
    scaler = RobustScaler(quantile_range=(15.0, 85.0)).fit(imp) if use_robust else StandardScaler().fit(imp)
    scale = scaler.scale_.copy()
    scale[~np.isfinite(scale) | (scale < 1e-8)] = 1.0
    scaler.scale_ = scale
    return CausalPreprocessor(med, scaler, x_clip, selected_indices)


@dataclass
class FittedRidge:
    prep: CausalPreprocessor
    model: Any
    features: list[str]
    residual_q_offsets_z: np.ndarray = field(
        default_factory=lambda: np.array([-1.2816, -0.6745, 0.0, 0.6745, 1.2816], dtype=np.float64)
    )

    def standardize(self, X: np.ndarray) -> np.ndarray:
        return self.prep.transform(X)

    def predict_z(self, X: np.ndarray) -> np.ndarray:
        Xs = self.standardize(X)
        if Xs.shape[1] == 0:
            return np.zeros(Xs.shape[0], dtype=np.float64)
        return np.asarray(self.model.predict(Xs), dtype=np.float64)

    def predict_quantiles_ret(self, X: np.ndarray, sigma_h: np.ndarray) -> np.ndarray:
        p_z = self.predict_z(X)
        s = np.atleast_1d(np.asarray(sigma_h, dtype=np.float64))
        q_z = np.sort(p_z[:, None] + self.residual_q_offsets_z[None, :], axis=1)
        return q_z * s[:, None]

    def contributions_z(self, x_row: np.ndarray) -> np.ndarray:
        Xs = self.standardize(x_row)
        if Xs.shape[1] == 0:
            return np.zeros(0, dtype=np.float64)
        coef = np.asarray(getattr(self.model, "coef_", np.zeros(Xs.shape[1])), dtype=np.float64)
        return Xs[0] * coef


def fit_ridge(
    X: np.ndarray,
    z: np.ndarray,
    features: list[str],
    params: LongTermModelParams,
    horizon_weeks: int = 4,
) -> FittedRidge:
    prep = fit_causal_preprocessor(X, params.x_clip, use_robust=True)
    Xs = prep.transform(X)
    z_clean = np.clip(np.asarray(z, dtype=np.float64), -params.z_clip, params.z_clip)
    alphas = (
        5.0 * max(1.0, horizon_weeks / 4.0),
        15.0 * max(1.0, horizon_weeks / 4.0),
        40.0 * max(1.0, horizon_weeks / 4.0),
        100.0 * max(1.0, horizon_weeks / 4.0),
        250.0 * max(1.0, horizon_weeks / 4.0),
        500.0 * max(1.0, horizon_weeks / 4.0),
    )
    model = RidgeCV(alphas=alphas, fit_intercept=False)
    if Xs.shape[1] > 0 and Xs.shape[0] >= 12:
        model.fit(Xs, z_clean)
        resid = z_clean - np.asarray(model.predict(Xs), dtype=np.float64)
        q_off = np.quantile(resid, QUANTILE_LEVELS) if resid.size >= 15 else np.array([-1.2816, -0.6745, 0.0, 0.6745, 1.2816])
    else:
        model.coef_ = np.zeros(Xs.shape[1], dtype=np.float64)
        q_off = np.array([-1.2816, -0.6745, 0.0, 0.6745, 1.2816], dtype=np.float64)
    return FittedRidge(prep, model, list(features), residual_q_offsets_z=np.sort(q_off))


# ---------------------------------------------------------------------------
# Regime classifier & institutional rating
# ---------------------------------------------------------------------------


def regime_classes(y: np.ndarray, sigma_h: np.ndarray, k: float) -> np.ndarray:
    thr = k * sigma_h
    return np.where(y > thr, 2, np.where(y < -thr, 0, 1)).astype(int)


@dataclass
class FittedRegime:
    prep: CausalPreprocessor
    clf: Optional[LogisticRegression]
    prior: np.ndarray

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X2 = np.atleast_2d(X)
        if self.clf is None:
            return np.repeat(self.prior[None, :], X2.shape[0], axis=0)
        Xs = self.prep.transform(X2)
        if Xs.shape[1] == 0:
            return np.repeat(self.prior[None, :], X2.shape[0], axis=0)
        raw = self.clf.predict_proba(Xs)
        out = np.full((X2.shape[0], 3), 1e-6)
        for col, cls in enumerate(self.clf.classes_):
            out[:, int(cls)] = raw[:, col]
        return out / out.sum(axis=1, keepdims=True)


def fit_regime_classifier(
    X: np.ndarray, classes: np.ndarray, params: LongTermModelParams
) -> FittedRegime:
    counts = np.bincount(classes, minlength=3).astype(np.float64) + 1.0
    prior = counts / counts.sum()
    prep = fit_causal_preprocessor(X, params.x_clip)
    Xs = prep.transform(X)
    if len(np.unique(classes)) < 2 or Xs.shape[1] == 0:
        return FittedRegime(prep, None, prior)
    clf = LogisticRegression(C=params.logit_C, max_iter=1000)
    clf.fit(Xs, classes)
    return FittedRegime(prep, clf, prior)


def _norm_cdf(x: np.ndarray) -> np.ndarray:
    from scipy.special import ndtr

    return ndtr(x)


def gaussian_regime_proba(z_pred: np.ndarray, z_scale: float, k: float) -> np.ndarray:
    z = np.atleast_1d(np.asarray(z_pred, dtype=np.float64))
    scale = max(float(z_scale), 1e-6)
    p_bear = _norm_cdf((-k - z) / scale)
    p_bull = 1.0 - _norm_cdf((k - z) / scale)
    p_neut = np.clip(1.0 - p_bear - p_bull, 0.0, 1.0)
    out = np.column_stack([p_bear, p_neut, p_bull])
    return out / out.sum(axis=1, keepdims=True)


def blend_regime_proba(p_logit: np.ndarray, p_gauss: np.ndarray, logit_weight: float) -> np.ndarray:
    w = float(np.clip(logit_weight, 0.0, 1.0))
    out = w * np.atleast_2d(p_logit) + (1.0 - w) * np.atleast_2d(p_gauss)
    out = np.clip(out, 1e-6, None)
    return out / out.sum(axis=1, keepdims=True)


def _quantiles_to_3class_proba(
    q_mat: np.ndarray,
    sigma_h: np.ndarray,
    k: float,
    *,
    loc_scale: float = 0.60,
    sigma_scale: float = 0.88,
) -> np.ndarray:
    """Derive calibrated [P(bear), P(neutral), P(bull)] probabilities from the 5-quantile cone."""
    qm = np.atleast_2d(np.asarray(q_mat, dtype=np.float64))
    sig = np.maximum(np.atleast_1d(np.asarray(sigma_h, dtype=np.float64)), 1e-4)
    thr = k * sig
    ls = float(np.clip(loc_scale, 0.35, 1.15))
    ss = float(np.clip(sigma_scale, 0.65, 1.35))
    loc = ls * qm[:, 2]
    iqr_scale = np.maximum((qm[:, 3] - qm[:, 1]) / 1.3490, 1e-4)
    scale = np.maximum(0.75 * (ss * sig) + 0.25 * iqr_scale, 1e-4)
    p_bear = _norm_cdf((-thr - loc) / scale)
    p_bull = 1.0 - _norm_cdf((thr - loc) / scale)
    p_neut = np.clip(1.0 - p_bear - p_bull, 0.0, 1.0)
    out = np.column_stack([p_bear, p_neut, p_bull])
    out = np.clip(out, 1e-4, 1.0)
    return out / out.sum(axis=1, keepdims=True)


def fit_causal_train_sigma_scale(
    y_train: np.ndarray,
    sigma_train: np.ndarray,
    k: float,
    *,
    default_sigma_scale: float = 0.88,
) -> float:
    """Analytical kurtosis-adjusted Gaussian scale matching centered training P(|z - med| <= k)."""
    y_arr = np.asarray(y_train, dtype=np.float64).reshape(-1)
    s_arr = np.asarray(sigma_train, dtype=np.float64).reshape(-1)
    mask = np.isfinite(y_arr) & np.isfinite(s_arr) & (s_arr > 1e-4)
    if int(mask.sum()) < 30:
        return float(default_sigma_scale)
    z_tr = y_arr[mask] / s_arr[mask]
    z_centered = z_tr - float(np.median(z_tr))
    p_neut = float(np.mean(np.abs(z_centered) <= float(k)))
    p_neut = float(np.clip(p_neut, 0.20, 0.65))
    z_q = float(stats.norm.ppf(0.5 * (1.0 + p_neut)))
    if not np.isfinite(z_q) or z_q <= 1e-4:
        return float(default_sigma_scale)
    raw_scale = float(k) / z_q
    return round(float(np.clip(raw_scale, 0.72, 1.05)), 4)


def fit_causal_proba_calibration(
    y_true: np.ndarray,
    q_mat: np.ndarray,
    sigma_h: np.ndarray,
    k: float,
    *,
    horizon_weeks: int = 4,
    min_samples: int = 26,
    default_loc_scale: float = 0.60,
    default_sigma_scale: float = 0.88,
) -> tuple[float, float]:
    """Fit ``(loc_scale, sigma_scale)`` causally on resolved OOF anchored to train kurtosis scale."""
    y_arr = np.asarray(y_true, dtype=np.float64).reshape(-1)
    q_arr = np.atleast_2d(np.asarray(q_mat, dtype=np.float64))
    s_arr = np.maximum(np.asarray(sigma_h, dtype=np.float64).reshape(-1), 1e-4)
    n = min(len(y_arr), len(q_arr), len(s_arr))
    H = max(int(horizon_weeks), 1)
    # Require at least 4 independent non-overlapping horizon blocks before shifting off train prior
    eff_min = max(int(min_samples), 4 * H)
    if n < eff_min:
        return float(default_loc_scale), float(default_sigma_scale)

    y_arr = y_arr[:n]
    q_arr = q_arr[:n]
    s_arr = s_arr[:n]
    mask = np.isfinite(y_arr) & np.all(np.isfinite(q_arr), axis=1) & np.isfinite(s_arr)
    if int(mask.sum()) < eff_min:
        return float(default_loc_scale), float(default_sigma_scale)

    y_f = y_arr[mask]
    q_f = q_arr[mask]
    s_f = s_arr[mask]
    cls = regime_classes(y_f, s_f, k)
    onehot = np.eye(3, dtype=np.float64)[cls]
    thr = float(k) * s_f
    q50 = q_f[:, 2]
    iqr_scale = np.maximum((q_f[:, 3] - q_f[:, 1]) / 1.3490, 1e-4)
    # Bayesian shrinkage scaled to non-overlapping block count prevents chasing single regimes
    n_blocks = max(float(len(y_f)) / float(H), 1.0)
    reg_loc = 0.25 / max(math.sqrt(n_blocks / 8.0), 0.5)
    reg_sig = 0.50 / max(math.sqrt(n_blocks / 8.0), 0.5)

    def _obj(ls_v: float, ss_v: float) -> float:
        loc = ls_v * q50
        sc = np.maximum(0.75 * (ss_v * s_f) + 0.25 * iqr_scale, 1e-4)
        pb = _norm_cdf((-thr - loc) / sc)
        pu = 1.0 - _norm_cdf((thr - loc) / sc)
        pn = np.clip(1.0 - pb - pu, 0.0, 1.0)
        pr = np.clip(np.column_stack([pb, pn, pu]), 1e-4, 1.0)
        pr /= pr.sum(axis=1, keepdims=True)
        brier = float(np.mean(np.sum((pr - onehot) ** 2, axis=1)))
        reg = reg_loc * ((ls_v - default_loc_scale) ** 2) + reg_sig * ((ss_v - default_sigma_scale) ** 2)
        return brier + reg

    best_ls, best_ss = float(default_loc_scale), float(default_sigma_scale)
    best_val = _obj(best_ls, best_ss)
    for ls_c in (0.45, 0.52, 0.60, 0.68, 0.76, 0.85):
        for d_ss in (-0.06, -0.03, 0.0, 0.03, 0.06):
            ss_c = float(np.clip(default_sigma_scale + d_ss, 0.72, 1.05))
            v = _obj(ls_c, ss_c)
            if v < best_val:
                best_val = v
                best_ls, best_ss = ls_c, ss_c

    return round(float(best_ls), 4), round(float(best_ss), 4)


def institutional_rating_from_forecast(
    pred_log_ret: float,
    sigma_h: float,
    p_bear: float,
    p_bull: float,
) -> tuple[InstitutionalRatingType, StanceType, float, str]:
    z_edge = float(pred_log_ret) / max(float(sigma_h), 1e-4)
    p_net = float(p_bull - p_bear)
    score = 0.65 * z_edge + 0.35 * p_net
    if score >= 0.30:
        rating: InstitutionalRatingType = "STRONG_OVERWEIGHT"
        stance: StanceType = "BULLISH"
    elif score >= 0.12:
        rating = "OVERWEIGHT"
        stance = "BULLISH"
    elif score <= -0.30:
        rating = "STRONG_UNDERWEIGHT"
        stance = "BEARISH"
    elif score <= -0.12:
        rating = "UNDERWEIGHT"
        stance = "BEARISH"
    else:
        rating = "NEUTRAL"
        stance = "NEUTRAL"
    conviction = float(np.clip(abs(score) / 0.45, 0.0, 1.0))
    label = "HIGH" if conviction >= 0.5 else ("MEDIUM" if conviction >= 0.2 else "LOW")
    return rating, stance, conviction, label


def stance_from_proba(p_bear: float, p_neut: float, p_bull: float, edge: float) -> tuple[StanceType, float, str]:
    tilt = float(p_bull - p_bear)
    stance: StanceType = "BULLISH" if tilt >= edge else ("BEARISH" if tilt <= -edge else "NEUTRAL")
    conviction = float(np.clip(abs(tilt) * 2.0, 0.0, 1.0))
    label = "HIGH" if conviction >= 0.5 else ("MEDIUM" if conviction >= 0.2 else "LOW")
    return stance, conviction, label


# ---------------------------------------------------------------------------
# Committee Sub-Models: TabM-Quantile (ICLR 2025), CatBoost-MQ, LGBM-Quantile
# ---------------------------------------------------------------------------


@dataclass
class FittedMultiQuantileModel:
    """Wrapper guaranteeing non-crossing 5-quantile predictions in log-return space."""

    models: list[Any]
    fallback_q: np.ndarray
    is_multi_output: bool = False

    def predict_quantiles_ret(self, Xs: np.ndarray, fallback_scale: np.ndarray) -> np.ndarray:
        n = Xs.shape[0]
        if not self.models or Xs.shape[1] == 0:
            return np.sort(np.outer(fallback_scale, self.fallback_q), axis=1)
        if self.is_multi_output:
            raw = np.asarray(self.models[0].predict(Xs), dtype=np.float64)
            return np.sort(raw, axis=1)
        cols = [np.asarray(m.predict(Xs), dtype=np.float64) for m in self.models]
        return np.sort(np.column_stack(cols), axis=1)


def _fit_catboost_multiquantile(
    Xs: np.ndarray,
    y_ret: np.ndarray,
    params: LongTermModelParams,
    horizon_weeks: int = 4,
    sample_weight: Optional[np.ndarray] = None,
) -> FittedMultiQuantileModel:
    fallback_q = np.quantile(y_ret, QUANTILE_LEVELS) if len(y_ret) >= 10 else np.zeros(5)
    if Xs.shape[1] == 0 or Xs.shape[0] < 20:
        return FittedMultiQuantileModel([], fallback_q, is_multi_output=False)

    iters = min(max(60, int(params.tree_iterations)), 120)
    cb_l2 = 14.0 if horizon_weeks <= 12 else 16.0
    depth = 4 if Xs.shape[0] >= 120 else 3
    try:
        from catboost import CatBoostRegressor

        cb = CatBoostRegressor(
            loss_function="MultiQuantile:alpha=0.1,0.25,0.5,0.75,0.9",
            iterations=iters,
            depth=depth,
            learning_rate=0.04,
            l2_leaf_reg=cb_l2,
            random_seed=42,
            thread_count=-1,
            allow_writing_files=False,
            verbose=0,
        )
        cb.fit(Xs, y_ret, sample_weight=sample_weight)
        return FittedMultiQuantileModel([cb], fallback_q, is_multi_output=True)
    except Exception as exc:
        logger.debug("CatBoost MultiQuantile unavailable, falling back to HistGBR quantile: %s", exc)
        models = []
        for q in QUANTILE_LEVELS:
            hgb = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=min(100, iters),
                max_depth=depth,
                l2_regularization=cb_l2,
                learning_rate=0.04,
                random_state=42,
            )
            hgb.fit(Xs, y_ret, sample_weight=sample_weight)
            models.append(hgb)
        return FittedMultiQuantileModel(models, fallback_q, is_multi_output=False)


def _fit_lgbm_quantile(
    Xs: np.ndarray,
    y_ret: np.ndarray,
    params: LongTermModelParams,
    horizon_weeks: int = 4,
    sample_weight: Optional[np.ndarray] = None,
) -> FittedMultiQuantileModel:
    fallback_q = np.quantile(y_ret, QUANTILE_LEVELS) if len(y_ret) >= 10 else np.zeros(5)
    if Xs.shape[1] == 0 or Xs.shape[0] < 20:
        return FittedMultiQuantileModel([], fallback_q, is_multi_output=False)

    iters = min(max(60, int(params.tree_iterations)), 150)
    min_leaf = max(12, min(28, Xs.shape[0] // 12))
    try:
        import lightgbm as lgb

        models = []
        for q in QUANTILE_LEVELS:
            gm = lgb.LGBMRegressor(
                objective="quantile",
                alpha=q,
                n_estimators=iters,
                max_depth=3,
                num_leaves=7,
                min_child_samples=min_leaf,
                learning_rate=0.04,
                subsample=0.75,
                subsample_freq=1,
                colsample_bytree=0.70,
                reg_lambda=12.0,
                n_jobs=2,
                random_state=42,
                verbose=-1,
            )
            gm.fit(Xs, y_ret, sample_weight=sample_weight)
            models.append(gm)
        return FittedMultiQuantileModel(models, fallback_q, is_multi_output=False)
    except Exception as exc:
        logger.debug("LightGBM unavailable, falling back to HistGBR quantile: %s", exc)
        models = []
        for q in QUANTILE_LEVELS:
            hgb = HistGradientBoostingRegressor(
                loss="quantile",
                quantile=q,
                max_iter=min(55, iters),
                max_depth=3,
                min_samples_leaf=min_leaf,
                l2_regularization=12.0,
                learning_rate=0.05,
                random_state=137 if horizon_weeks > 4 else 42,
            )
            hgb.fit(Xs, y_ret, sample_weight=sample_weight)
            models.append(hgb)
        return FittedMultiQuantileModel(models, fallback_q, is_multi_output=False)


class _TabMBlock:
    """Lazy-imported PyTorch TabM-Quantile (ICLR 2025 BatchEnsemble + PLR)."""

    @staticmethod
    def build_model(n_features: int, k: int = 8, d_hidden: int = 32, dropout: float = 0.35):
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        class _PLRLayer(nn.Module):
            def __init__(self, f_in: int, n_bins: int = 6, d_emb: int = 4, sigma: float = 0.25):
                super().__init__()
                self.freqs = nn.Parameter(torch.randn(f_in, n_bins) * sigma)
                self.proj = nn.Linear(f_in * n_bins * 2, f_in * d_emb)
                self.out_dim = f_in * d_emb

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                v = 2.0 * math.pi * x.unsqueeze(-1) * self.freqs.unsqueeze(0)
                pe = torch.cat([torch.sin(v), torch.cos(v)], dim=-1).flatten(1)
                return F.silu(self.proj(pe))

        class _BatchEnsembleLinear(nn.Module):
            def __init__(self, in_dim: int, out_dim: int, ensemble_k: int):
                super().__init__()
                self.k = ensemble_k
                self.weight = nn.Parameter(torch.empty(out_dim, in_dim))
                nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
                r_sign = torch.randint(0, 2, (ensemble_k, in_dim)).float() * 2.0 - 1.0
                self.r = nn.Parameter(r_sign * (1.0 + 0.05 * torch.randn(ensemble_k, in_dim)))
                self.s = nn.Parameter(torch.ones(ensemble_k, out_dim) + 0.05 * torch.randn(ensemble_k, out_dim))
                self.bias = nn.Parameter(torch.zeros(ensemble_k, out_dim))

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                xr = x * self.r.unsqueeze(0)
                out = torch.matmul(xr, self.weight.t())
                return out * self.s.unsqueeze(0) + self.bias.unsqueeze(0)

        class _TabMQuantileNet(nn.Module):
            def __init__(self, f_in: int):
                super().__init__()
                self.k = k
                self.plr = _PLRLayer(f_in, n_bins=6, d_emb=4)
                self.proj = _BatchEnsembleLinear(self.plr.out_dim, d_hidden, k)
                self.norm1 = nn.LayerNorm(d_hidden)
                self.be1 = _BatchEnsembleLinear(d_hidden, d_hidden, k)
                self.norm2 = nn.LayerNorm(d_hidden)
                self.drop = nn.Dropout(dropout)
                self.head = _BatchEnsembleLinear(d_hidden, len(QUANTILE_LEVELS), k)

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                emb = self.plr(x)
                h = emb.unsqueeze(1).expand(-1, self.k, -1)
                h = self.drop(F.silu(self.norm1(self.proj(h))))
                h = h + self.drop(F.silu(self.norm2(self.be1(h))))
                return self.head(h)  # (B, K, Q)

        return _TabMQuantileNet(n_features)


@dataclass
class FittedTabMQuantile:
    models: list[Any]
    y_mean: float
    y_std: float
    fallback_quantiles: list[Any] = field(default_factory=list)

    def predict_quantiles_ret(self, Xs: np.ndarray, sigma_h: np.ndarray) -> np.ndarray:
        n = Xs.shape[0]
        if Xs.shape[1] == 0:
            z_q = np.array([-1.2816, -0.6745, 0.0, 0.6745, 1.2816], dtype=np.float64)
            return np.sort(self.y_mean + np.outer(np.asarray(sigma_h, dtype=np.float64), z_q), axis=1)
        if not self.models and self.fallback_quantiles:
            cols = [np.asarray(m.predict(Xs), dtype=np.float64) for m in self.fallback_quantiles]
            return np.sort(np.column_stack(cols), axis=1)
        if not self.models:
            z_q = np.array([-1.2816, -0.6745, 0.0, 0.6745, 1.2816], dtype=np.float64)
            return np.sort(self.y_mean + np.outer(np.asarray(sigma_h, dtype=np.float64), z_q), axis=1)

        import torch

        X_t = torch.tensor(Xs, dtype=torch.float32)
        q_preds = []
        with torch.no_grad():
            for net in self.models:
                net.eval()
                out = net(X_t)  # (B, K, 5)
                q_ret = (out.mean(dim=1).cpu().numpy().astype(np.float64) * self.y_std) + self.y_mean
                q_preds.append(np.sort(q_ret, axis=1))
        return np.sort(np.mean(np.stack(q_preds, axis=0), axis=0), axis=1)


def _fit_tabm_quantile(
    Xs: np.ndarray,
    y_ret: np.ndarray,
    params: LongTermModelParams,
    sample_weight: Optional[np.ndarray] = None,
) -> FittedTabMQuantile:
    y_arr = np.asarray(y_ret, dtype=np.float64)
    n_tr = Xs.shape[0]
    if sample_weight is not None and len(sample_weight) == len(y_arr):
        w_arr = np.maximum(np.asarray(sample_weight, dtype=np.float64), 1e-6)
        w_arr = w_arr / max(float(np.mean(w_arr)), 1e-8)
    else:
        w_arr = np.ones(len(y_arr), dtype=np.float64)
    y_mean = float(np.average(y_arr, weights=w_arr)) if len(y_arr) else 0.0
    y_std = max(float(np.sqrt(np.average((y_arr - y_mean) ** 2, weights=w_arr))), 1e-4) if len(y_arr) else 1e-4
    if Xs.shape[1] == 0 or n_tr < 20:
        return FittedTabMQuantile([], y_mean, y_std)

    try:
        import torch

        y_z = ((y_arr - y_mean) / y_std).astype(np.float32)
        y_shift = float(y_mean / y_std)
        Xt = torch.tensor(Xs, dtype=torch.float32)
        yt = torch.tensor(y_z, dtype=torch.float32)
        yt_uncentered = yt + y_shift
        wt = torch.tensor(w_arr, dtype=torch.float32)
        q_t = torch.tensor(QUANTILE_LEVELS, dtype=torch.float32)

        eff_epochs = max(8, min(int(params.mlp_epochs), 40))
        eff_lr = float(params.mlp_lr) if n_tr <= 1024 else float(params.mlp_lr) * 0.6
        w_ccc = float(max(0.0, getattr(params, "ccc_loss_weight", 0.25)))
        w_madl = float(max(0.0, getattr(params, "madl_loss_weight", 0.08)))
        w_pb = max(0.25, 1.0 - w_ccc - w_madl)

        models: list[Any] = []
        prev_threads = torch.get_num_threads()
        target_threads = min(2, max(1, prev_threads))
        try:
            if prev_threads != target_threads:
                torch.set_num_threads(target_threads)
            for seed in params.mlp_seeds:
                torch.manual_seed(int(seed))
                np.random.seed(int(seed))
                net = _TabMBlock.build_model(
                    Xs.shape[1],
                    k=max(4, int(params.tabm_ensemble_k)),
                    d_hidden=max(16, int(params.mlp_hidden)),
                    dropout=float(params.mlp_dropout),
                )
                opt = torch.optim.AdamW(
                    net.parameters(), lr=eff_lr, weight_decay=float(params.mlp_weight_decay)
                )
                sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(8, eff_epochs))
                net.train()
                for _ in range(eff_epochs):
                    opt.zero_grad()
                    out = net(Xt)  # (B, K, Q)
                    err = yt.unsqueeze(1).unsqueeze(-1) - out
                    pb = torch.maximum(q_t * err, (q_t - 1.0) * err)
                    pb_loss = (pb.mean(dim=(1, 2)) * wt).mean()
                    if n_tr >= 8 and (w_ccc > 0.0 or w_madl > 0.0):
                        med_p = out[:, :, 2].mean(dim=1)
                        wn = wt / torch.sum(wt).clamp(min=1e-8)
                        mx = torch.sum(wn * med_p)
                        my = torch.sum(wn * yt)
                        dx = med_p - mx
                        dy = yt - my
                        vx = torch.sum(wn * dx * dx) + 1e-6
                        vy = torch.sum(wn * dy * dy) + 1e-6
                        cov = torch.sum(wn * dx * dy)
                        ccc_t = (2.0 * cov) / (vx + vy + (mx - my) ** 2 + 1e-6)
                        # Evaluate MADL sign against true zero return (uncentered in y_std units)
                        madl_t = -(torch.tanh(med_p + y_shift) * yt_uncentered * wt).mean()
                        loss = w_pb * pb_loss + w_ccc * (1.0 - ccc_t) + w_madl * madl_t
                    else:
                        loss = pb_loss
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step()
                    sched.step()
                net.eval()
                models.append(net)
        finally:
            if torch.get_num_threads() != prev_threads:
                torch.set_num_threads(prev_threads)
        return FittedTabMQuantile(models, y_mean, y_std)
    except Exception as exc:
        logger.debug("PyTorch TabM unavailable, falling back to QuantileRegressor: %s", exc)
        fb = []
        for q in QUANTILE_LEVELS:
            qr = QuantileRegressor(quantile=q, alpha=0.05)
            qr.fit(Xs, y_arr, sample_weight=w_arr)
            fb.append(qr)
        return FittedTabMQuantile([], y_mean, y_std, fallback_quantiles=fb)


@dataclass
class FittedSignMagnitudeModel:
    """Decoupled directional classifier + conditional volatility-macro magnitude head."""

    clf: Optional[Any]
    mag_reg: Optional[Ridge]
    prior_p_up: float
    n_mag_extra_cols: int

    def predict_quantiles_ret(self, Xs: np.ndarray, sigma_h: np.ndarray) -> np.ndarray:
        sig = np.maximum(np.atleast_1d(np.asarray(sigma_h, dtype=np.float64)), 1e-4)
        n = sig.shape[0]
        X2 = np.atleast_2d(np.asarray(Xs, dtype=np.float64))
        if self.clf is not None and X2.shape[1] > 0:
            try:
                p_up = np.asarray(self.clf.predict_proba(X2)[:, 1], dtype=np.float64)
            except Exception:
                p_up = np.full(n, self.prior_p_up, dtype=np.float64)
        else:
            p_up = np.full(n, self.prior_p_up, dtype=np.float64)

        if self.mag_reg is not None and self.n_mag_extra_cols > 0 and X2.shape[1] >= self.n_mag_extra_cols:
            Xv = np.column_stack([sig, X2[:, : self.n_mag_extra_cols]])
            raw_m = np.asarray(self.mag_reg.predict(Xv), dtype=np.float64)
            m_hat = np.clip(raw_m, 0.35 * sig, 1.75 * sig)
        elif self.mag_reg is not None:
            raw_m = np.asarray(self.mag_reg.predict(sig[:, None]), dtype=np.float64)
            m_hat = np.clip(raw_m, 0.35 * sig, 1.75 * sig)
        else:
            m_hat = 0.80 * sig

        edge = 1.10 * np.tanh((p_up - 0.50) / 0.16)
        p = edge * m_hat
        z_q = np.array([-1.2816, -0.6745, 0.0, 0.6745, 1.2816], dtype=np.float64)
        return np.sort(p[:, None] + np.outer(sig, z_q), axis=1)


def _fit_sign_magnitude_model(
    Xs_mrmr: np.ndarray,
    y_ret: np.ndarray,
    sigma_h: np.ndarray,
    sample_weight: Optional[np.ndarray],
    params: LongTermModelParams,
    horizon_weeks: int = 12,
) -> FittedSignMagnitudeModel:
    y_arr = np.asarray(y_ret, dtype=np.float64)
    sig = np.maximum(np.asarray(sigma_h, dtype=np.float64), 1e-4)
    y_bin = (y_arr > 0.0).astype(np.int64)
    prior_p_up = float(np.mean(y_bin)) if y_bin.size else 0.5
    if Xs_mrmr.shape[1] == 0 or Xs_mrmr.shape[0] < 25 or len(np.unique(y_bin)) < 2:
        return FittedSignMagnitudeModel(None, None, prior_p_up, 0)

    n_tr = Xs_mrmr.shape[0]
    w_arr = (
        np.maximum(np.asarray(sample_weight, dtype=np.float64), 1e-6)
        if sample_weight is not None and len(sample_weight) == n_tr
        else np.ones(n_tr, dtype=np.float64)
    )
    iters = min(max(60, int(params.tree_iterations)), 150)
    min_leaf = max(12, min(28, n_tr // 12))

    clf: Optional[Any] = None
    try:
        if horizon_weeks > 12:
            try:
                from catboost import CatBoostClassifier

                cb = CatBoostClassifier(
                    iterations=iters,
                    depth=4 if n_tr >= 120 else 3,
                    learning_rate=0.035,
                    l2_leaf_reg=14.0,
                    auto_class_weights="Balanced",
                    random_seed=42,
                    thread_count=-1,
                    allow_writing_files=False,
                    verbose=0,
                )
                cb.fit(Xs_mrmr, y_bin, sample_weight=w_arr)
                clf = cb
            except Exception:
                clf = None
        if clf is None:
            import lightgbm as lgb

            gm = lgb.LGBMClassifier(
                n_estimators=iters,
                max_depth=3,
                num_leaves=7,
                min_child_samples=min_leaf,
                learning_rate=0.035,
                subsample=0.75,
                subsample_freq=1,
                colsample_bytree=0.70,
                reg_lambda=12.0,
                class_weight="balanced",
                n_jobs=2,
                random_state=42,
                verbose=-1,
            )
            gm.fit(Xs_mrmr, y_bin, sample_weight=w_arr)
            clf = gm
    except Exception:
        try:
            lr = LogisticRegression(C=0.08, class_weight="balanced", max_iter=500)
            lr.fit(Xs_mrmr, y_bin, sample_weight=w_arr)
            clf = lr
        except Exception:
            clf = None

    n_extra = min(4, Xs_mrmr.shape[1])
    Xv = np.column_stack([sig, Xs_mrmr[:, :n_extra]]) if n_extra > 0 else sig[:, None]
    mag_reg = Ridge(alpha=25.0)
    mag_reg.fit(Xv, np.abs(y_arr), sample_weight=w_arr)
    return FittedSignMagnitudeModel(clf, mag_reg, prior_p_up, n_extra)


# ---------------------------------------------------------------------------
# Conformal intervals & Gated Split-CQR
# ---------------------------------------------------------------------------


def conformal_quantile(scores: np.ndarray, coverage: float) -> float:
    s = np.asarray(scores, dtype=np.float64)
    s = s[np.isfinite(s)]
    n = s.size
    if n == 0:
        return float("nan")
    level = min(1.0, math.ceil((n + 1) * coverage) / n)
    return float(np.quantile(s, level, method="higher"))


def conformal_halfwidths(abs_norm_residuals: np.ndarray, fallback_scale: float = 1.0) -> tuple[float, float]:
    res = np.asarray(abs_norm_residuals, dtype=np.float64)
    res = res[np.isfinite(res)]
    if res.size >= 20:
        hw50 = conformal_quantile(res, 0.50)
        hw80 = conformal_quantile(res, 0.80)
    else:
        hw50 = 0.6745 * fallback_scale
        hw80 = 1.2816 * fallback_scale
    hw50 = max(float(hw50), 1e-3)
    hw80 = max(float(hw80), hw50 + 1e-3)
    return hw50, hw80


def build_return_quantiles(median: np.ndarray, sigma_h: np.ndarray, hw50: float, hw80: float) -> np.ndarray:
    m = np.atleast_1d(np.asarray(median, dtype=np.float64))
    s = np.atleast_1d(np.asarray(sigma_h, dtype=np.float64))
    return np.column_stack([m - hw80 * s, m - hw50 * s, m, m + hw50 * s, m + hw80 * s])


def apply_gated_split_cqr(
    q_mat: np.ndarray,
    sigma_h: np.ndarray,
    past_y: Optional[np.ndarray],
    past_q: Optional[np.ndarray],
    past_sigma_h: Optional[np.ndarray],
    *,
    min_calib: int = 20,
    low_cov_gate: float = 0.75,
    high_cov_gate: float = 0.86,
    half_life_weeks: float = 52.0,
    overlap_weeks: int = 1,
) -> tuple[np.ndarray, bool, float]:
    """Apply signed Split-CQR only when sliding OOS PI80 coverage drifts outside [0.75, 0.86]."""
    q_out = np.sort(np.asarray(q_mat, dtype=np.float64), axis=1)
    if past_y is None or past_q is None or past_sigma_h is None or len(past_y) < min_calib:
        return q_out, False, 0.0

    y_p = np.asarray(past_y, dtype=np.float64)
    q_p = np.asarray(past_q, dtype=np.float64)
    s_p = np.maximum(np.asarray(past_sigma_h, dtype=np.float64), 1e-4)
    mask = np.isfinite(y_p) & np.all(np.isfinite(q_p), axis=1) & (s_p > 0.0)
    if int(mask.sum()) < min_calib:
        return q_out, False, 0.0

    y_p = y_p[mask][-156:]
    q_p = q_p[mask][-156:]
    s_p = s_p[mask][-156:]

    inside = ((y_p >= q_p[:, 0]) & (y_p <= q_p[:, 4])).astype(np.float64)
    scores = np.maximum(q_p[:, 0] - y_p, y_p - q_p[:, 4]) / s_p
    if half_life_weeks > 0.0:
        ages = np.arange(len(y_p) - 1, -1, -1, dtype=np.float64)
        w = np.exp(-math.log(2.0) * ages / float(half_life_weeks))
        w /= float(w.sum())
        cov_80 = float(np.sum(w * inside))
        if low_cov_gate <= cov_80 <= high_cov_gate:
            return q_out, False, 0.0
        finite_s = np.isfinite(scores) & np.isfinite(w) & (w > 0.0)
        if not np.any(finite_s):
            return q_out, False, 0.0
        s_f = scores[finite_s]
        w_f = w[finite_s]
        w_f = w_f / float(w_f.sum())
        # Account for MA(H-1) overlapping binary coverage autocorrelation in n_eff
        # while avoiding continuity double-counting on midpoint CDF interpolation.
        overlap_factor = math.sqrt(max(float(overlap_weeks), 1.0))
        n_eff = max((1.0 / float(np.sum(w_f ** 2))) / overlap_factor, 1.0)
        level = min(0.84, ((n_eff + 0.25) / n_eff) * 0.80)
        order = np.argsort(s_f)
        s_s = s_f[order]
        w_s = w_f[order]
        cdf_mid = np.cumsum(w_s) - 0.5 * w_s
        q80 = float(np.interp(level, cdf_mid, s_s, left=float(s_s[0]), right=float(s_s[-1])))
    else:
        cov_80 = float(np.mean(inside))
        if low_cov_gate <= cov_80 <= high_cov_gate:
            return q_out, False, 0.0
        q80 = conformal_quantile(scores, 0.80)

    adj_z = float(np.clip(q80, -0.35, 1.25))
    sig = np.maximum(np.atleast_1d(np.asarray(sigma_h, dtype=np.float64)), 1e-4)
    adj = adj_z * sig
    q_cal = q_out.copy()
    q_cal[:, 0] -= adj
    q_cal[:, 4] += adj
    q_cal[:, 1] -= 0.5 * adj
    q_cal[:, 3] += 0.5 * adj
    return np.sort(q_cal, axis=1), True, float(adj_z)


def compute_causal_shrinkage_alpha(
    y: np.ndarray,
    pred_raw: np.ndarray,
    horizon_weeks: int,
    *,
    prior_blocks: float = 6.0,
    min_alpha: float = 0.65,
    default_alpha: float = 0.90,
    max_alpha: float = 1.15,
    target_magnitude_ratio: float = 0.50,
) -> float:
    """50/50 MSE-shrinkage + dispersion-matched scaling preventing amplitude collapse."""
    y_arr = np.asarray(y, dtype=np.float64)
    r_arr = np.asarray(pred_raw, dtype=np.float64)
    mask = np.isfinite(y_arr) & np.isfinite(r_arr)
    if int(mask.sum()) < 26:
        return float(np.clip(default_alpha, min_alpha, max_alpha))
    y_f = y_arr[mask]
    r_f = r_arr[mask]
    var_r = max(float(np.var(r_f)), 1e-6)
    den = float(np.dot(r_f, r_f)) + float(prior_blocks) * max(1.0, float(horizon_weeks)) * var_r
    alpha_mse = float(np.dot(y_f, r_f)) / max(den, 1e-9)
    corr = (
        float(np.corrcoef(y_f, r_f)[0, 1])
        if np.std(y_f) > 1e-9 and np.std(r_f) > 1e-9
        else 0.0
    )
    if alpha_mse <= 0.0 or not math.isfinite(corr) or corr <= 0.02:
        return float(np.clip(alpha_mse, min_alpha, 1.0))

    mr_raw = float(np.mean(np.abs(r_f))) / max(float(np.mean(np.abs(y_f))), 1e-6)
    alpha_disp = float(
        np.clip(max(alpha_mse, target_magnitude_ratio / max(mr_raw, 0.10)), min_alpha, max_alpha)
    )
    skill_w = float(np.clip(corr / 0.15, 0.0, 1.0))
    blended = (1.0 - 0.5 * skill_w) * float(np.clip(alpha_mse, min_alpha, 1.0)) + (
        0.5 * skill_w
    ) * alpha_disp
    return float(np.clip(blended, min_alpha, max_alpha))


# ---------------------------------------------------------------------------
# Ensemble fit & prediction
# ---------------------------------------------------------------------------


@dataclass
class EnsembleFit:
    ridge: FittedRidge
    regime: FittedRegime
    z_scale: float
    hw50: float
    hw80: float
    n_train: int
    tabm_prep: Optional[CausalPreprocessor] = None
    tree_prep: Optional[CausalPreprocessor] = None
    tabm_quantile: Optional[FittedTabMQuantile] = None
    catboost_mq: Optional[FittedMultiQuantileModel] = None
    lgbm_quantile: Optional[FittedMultiQuantileModel] = None
    sign_magnitude: Optional[FittedSignMagnitudeModel] = None
    shrinkage_alpha: float = 0.95
    cqr_applied: bool = False
    cqr_score: float = 0.0
    proba_loc_scale: float = 0.60
    proba_sigma_scale: float = 0.88
    mrmr_features: list[str] = field(default_factory=list)
    f0_features: list[str] = field(default_factory=list)


def _resolve_f0_and_mrmr_indices(
    frame: HorizonFrame,
    train_pos: np.ndarray,
    params: LongTermModelParams,
) -> tuple[list[int], list[str], np.ndarray, list[int], list[str]]:
    """Resolve horizon-matched core and causal MRMR indices strictly on ``train_pos``."""
    pool_cols = frame.pool_features if frame.pool_features is not None else frame.features
    pool_X = frame.pool_X if frame.pool_X is not None else frame.X
    y_tr = frame.y[train_pos]

    # Strictly fold-causal post-warmup feature availability inside train_pos
    body_pos = train_pos[52:] if len(train_pos) > 72 else train_pos
    feat_idx_by_name = {c: i for i, c in enumerate(frame.features)}
    min_cov = float(params.min_feature_coverage)

    def _causal_available(candidates: tuple[str, ...]) -> list[int]:
        out_idx: list[int] = []
        for col in candidates:
            i = feat_idx_by_name.get(col)
            if i is None:
                continue
            cov = float(np.mean(np.isfinite(frame.X[body_pos, i]))) if len(body_pos) else 0.0
            if cov >= min_cov:
                out_idx.append(i)
        return out_idx

    tier_pool_allowed: Optional[set[str]] = None
    if frame.spec.weeks > 12:
        lead120 = _causal_available(LEADING_120D_CORE)
        lead120_names = {frame.features[i] for i in lead120}
        if len(lead120) >= 6 and sum(1 for c in LEADING_120D_NEW_MARKERS if c in lead120_names) >= 3:
            f0_candidates = lead120
            top_k = min(10, pool_X.shape[1])
            tier_pool_allowed = set(LEADING_120D_CORE) | set(LEADING_120D_POOL_EXTRA)
        else:
            f0_candidates = _causal_available(STRUCTURAL_CORE_FEATURES)
            top_k = params.mrmr_top_k_long
            tier_pool_allowed = set(STRUCTURAL_CORE_FEATURES) | set(MODEL_FEATURES)
    elif frame.spec.weeks >= 12:
        f0_candidates = _causal_available(STRUCTURAL_CORE_FEATURES)
        top_k = params.mrmr_top_k_short
        tier_pool_allowed = set(STRUCTURAL_CORE_FEATURES) | set(MODEL_FEATURES)
    else:
        lead20 = _causal_available(LEADING_20D_CORE)
        lead20_names = {frame.features[i] for i in lead20}
        if len(lead20) >= 5 and sum(1 for c in LEADING_20D_NEW_MARKERS if c in lead20_names) >= 2:
            f0_candidates = lead20
            top_k = min(10, pool_X.shape[1])
            tier_pool_allowed = set(LEADING_20D_CORE) | set(LEADING_20D_POOL_EXTRA)
        else:
            f0_candidates = _causal_available(TACTICAL_STRUCTURAL_FEATURES)
            top_k = params.mrmr_top_k_short
            tier_pool_allowed = set(TACTICAL_STRUCTURAL_FEATURES) | set(MODEL_FEATURES)

    if len(f0_candidates) < 4:
        all_avail = [
            i for i in range(len(frame.features))
            if (float(np.mean(np.isfinite(frame.X[body_pos, i]))) if len(body_pos) else 0.0) >= min_cov
        ]
        f0_candidates = all_avail if len(all_avail) >= 4 else list(range(len(frame.features)))
    f0_names = [frame.features[i] for i in f0_candidates]

    tier_pool_idx = (
        [i for i, c in enumerate(pool_cols) if c in tier_pool_allowed]
        if tier_pool_allowed is not None
        else list(range(len(pool_cols)))
    )
    if len(tier_pool_idx) < 4:
        tier_pool_idx = list(range(len(pool_cols)))
    local_mrmr = select_causal_mrmr_indices(
        pool_X[train_pos][:, tier_pool_idx], y_tr, top_k=min(top_k, len(tier_pool_idx))
    )
    if local_mrmr:
        mrmr_idx = [tier_pool_idx[j] for j in local_mrmr]
    else:
        mrmr_idx = tier_pool_idx[: min(top_k, len(tier_pool_idx))]
    mrmr_names = [pool_cols[i] for i in mrmr_idx]
    return f0_candidates, f0_names, pool_X, mrmr_idx, mrmr_names


def fit_ensemble(
    frame: HorizonFrame,
    train_pos: np.ndarray,
    theta: ThetaComponents,
    params: LongTermModelParams,
    conformal_residuals: Optional[np.ndarray] = None,
    shrinkage_alpha: Optional[float] = None,
    compute_inner_conformal: bool = True,
    cqr_score: Optional[float] = None,
    cqr_applied: Optional[bool] = None,
    proba_loc_scale: Optional[float] = None,
    proba_sigma_scale: Optional[float] = None,
) -> EnsembleFit:
    """Fit TabM-Quantile@F0 + CatBoost-MQ@MRMR + LGBM-Quantile@MRMR + RidgeCV@F0 + Theta."""
    if train_pos.size < params.min_train_rows:
        raise ValueError(f"Insufficient training rows ({train_pos.size}) for {frame.spec.key}")

    H = frame.spec.weeks
    y_tr = frame.y[train_pos]
    s_tr = frame.sigma_h[train_pos]
    z_all_raw = np.clip(y_tr / np.maximum(s_tr, 1e-4), -params.z_clip, params.z_clip)
    z_all = z_all_raw - float(np.mean(z_all_raw))
    classes = regime_classes(y_tr, s_tr, params.regime_k)
    z_scale = max(params.min_z_scale, float(np.nanstd(z_all)))

    f0_idx, f0_names, pool_X, mrmr_idx, mrmr_names = _resolve_f0_and_mrmr_indices(
        frame, train_pos, params
    )

    roll = train_pos[-params.ridge_window :]
    z_roll = frame.y[roll] / np.maximum(frame.sigma_h[roll], 1e-4)
    z_roll = z_roll - float(np.nanmean(z_roll))
    X_roll_f0 = frame.X[roll][:, f0_idx] if f0_idx else frame.X[roll]
    X_train_f0 = frame.X[train_pos][:, f0_idx] if f0_idx else frame.X[train_pos]
    ridge = fit_ridge(X_roll_f0, z_roll, f0_names or frame.features, params, horizon_weeks=H)
    regime = fit_regime_classifier(X_train_f0, classes, params)

    tabm_prep = fit_causal_preprocessor(
        frame.X[train_pos], params.x_clip, use_robust=True, selected_indices=f0_idx
    )
    tree_prep = fit_causal_preprocessor(
        pool_X[train_pos], params.x_clip, use_robust=True, selected_indices=mrmr_idx
    )

    Xs_f0 = tabm_prep.transform(frame.X[train_pos])
    Xs_mrmr = tree_prep.transform(pool_X[train_pos])

    tabm_mdl = cb_mdl = lgbm_mdl = signmag_mdl = None
    w_tabm_cfg, w_cb_cfg, w_lgbm_cfg, w_sm_cfg, _w_r_cfg, _w_th_cfg = params.normalized_v3_weights(H)
    if params.enable_committee:
        w_neural = sample_weights_exp_decay(
            len(train_pos), getattr(params, "neural_decay_half_life_weeks", 260.0)
        )
        w_tree = sample_weights_exp_decay(
            len(train_pos), getattr(params, "tree_decay_half_life_weeks", 156.0)
        )
        if w_tabm_cfg > 1e-9:
            tabm_mdl = _fit_tabm_quantile(Xs_f0, y_tr, params, sample_weight=w_neural)
        if w_cb_cfg > 1e-9:
            cb_mdl = _fit_catboost_multiquantile(
                Xs_mrmr, y_tr, params, horizon_weeks=H, sample_weight=w_tree
            )
        if w_lgbm_cfg > 1e-9:
            lgbm_mdl = _fit_lgbm_quantile(
                Xs_mrmr, y_tr, params, horizon_weeks=H, sample_weight=w_tree
            )
        if w_sm_cfg > 1e-9:
            signmag_mdl = _fit_sign_magnitude_model(
                Xs_mrmr, y_tr, s_tr, w_tree, params, horizon_weeks=H
            )

    if conformal_residuals is not None and np.isfinite(conformal_residuals).sum() >= 20:
        residuals = conformal_residuals
    elif compute_inner_conformal and train_pos.size >= params.min_train_rows + 40:
        residuals = np.abs(y_tr - np.median(y_tr)) / np.maximum(s_tr, 1e-4)
    else:
        residuals = np.array([])

    if params.enable_shrinkage:
        alpha_val = (
            float(shrinkage_alpha)
            if shrinkage_alpha is not None and np.isfinite(shrinkage_alpha)
            else params.default_shrinkage_alpha
        )
        effective_alpha = float(np.clip(alpha_val, params.min_shrinkage_alpha, params.max_shrinkage_alpha))
    else:
        effective_alpha = 1.0
    hw50, hw80 = conformal_halfwidths(residuals, fallback_scale=z_scale)
    _ = theta  # preserved signature for existing callers
    train_sigma_scale = fit_causal_train_sigma_scale(y_tr, s_tr, params.regime_k)
    return EnsembleFit(
        ridge=ridge,
        regime=regime,
        z_scale=z_scale,
        hw50=hw50,
        hw80=hw80,
        n_train=int(train_pos.size),
        tabm_prep=tabm_prep,
        tree_prep=tree_prep,
        tabm_quantile=tabm_mdl,
        catboost_mq=cb_mdl,
        lgbm_quantile=lgbm_mdl,
        sign_magnitude=signmag_mdl,
        shrinkage_alpha=effective_alpha,
        cqr_applied=bool(cqr_applied) if cqr_applied is not None else False,
        cqr_score=float(cqr_score) if cqr_score is not None and np.isfinite(cqr_score) else 0.0,
        proba_loc_scale=float(proba_loc_scale) if proba_loc_scale is not None and np.isfinite(proba_loc_scale) else 0.60,
        proba_sigma_scale=float(proba_sigma_scale) if proba_sigma_scale is not None and np.isfinite(proba_sigma_scale) else train_sigma_scale,
        mrmr_features=mrmr_names,
        f0_features=f0_names,
    )


@dataclass
class EnsemblePrediction:
    median: np.ndarray
    raw_median: np.ndarray
    ridge: np.ndarray
    theta: np.ndarray
    quantiles: np.ndarray  # (n, 5) log returns
    proba: np.ndarray  # (n, 3) [bear, neutral, bull]
    sigma_h: np.ndarray
    catboost: Optional[np.ndarray] = None
    xgboost: Optional[np.ndarray] = None
    mlp_plr: Optional[np.ndarray] = None
    tabm_quantile: Optional[np.ndarray] = None
    lgbm_quantile: Optional[np.ndarray] = None
    sign_magnitude: Optional[np.ndarray] = None
    raw_quantiles: Optional[np.ndarray] = None
    cqr_applied: bool = False
    consensus_agreement: Optional[np.ndarray] = None
    dispersion_scale: Optional[np.ndarray] = None


def _resolve_active_committee_weights(
    params: LongTermModelParams,
    horizon_weeks: int,
    *,
    has_tabm: bool,
    has_cb: bool,
    has_lgbm: bool,
    has_sm: bool,
) -> tuple[float, float, float, float, float, float]:
    """Renormalize orthogonal v4 weights across fitted active legs."""
    w_tabm, w_cb, w_lgbm, w_sm, w_r, w_th = params.normalized_v3_weights(horizon_weeks)
    vec = np.array(
        [
            w_tabm if has_tabm else 0.0,
            w_cb if has_cb else 0.0,
            w_lgbm if has_lgbm else 0.0,
            w_sm if has_sm else 0.0,
            w_r,
            w_th,
        ],
        dtype=np.float64,
    )
    total = float(vec.sum())
    if total <= 1e-12:
        return (0.0, 0.0, 0.0, 0.0, 0.55, 0.45)
    vec /= total
    return (float(vec[0]), float(vec[1]), float(vec[2]), float(vec[3]), float(vec[4]), float(vec[5]))


def predict_ensemble(
    fit: EnsembleFit,
    frame: HorizonFrame,
    positions: np.ndarray,
    theta: ThetaComponents,
    params: LongTermModelParams,
    *,
    apply_shrinkage: bool = True,
) -> EnsemblePrediction:
    pos = np.asarray(positions, dtype=int)
    H = frame.spec.weeks
    s = np.maximum(frame.sigma_h[pos], 1e-4)
    X_sub = frame.X[pos]
    pool_X = frame.pool_X if frame.pool_X is not None else frame.X
    pool_sub = pool_X[pos]

    if fit.tabm_prep is not None and fit.tabm_prep.selected_indices is not None:
        X_f0 = X_sub[:, fit.tabm_prep.selected_indices] if fit.tabm_prep.selected_indices else X_sub[:, :0]
    else:
        X_f0 = X_sub

    q_ridge = fit.ridge.predict_quantiles_ret(X_f0, s)
    p_r = q_ridge[:, 2]

    phi = params.effective_theta_phi(H)
    p_t = theta.forecast_log_return(pos, H, phi)
    z_q = np.array([-1.2816, -0.6745, 0.0, 0.6745, 1.2816], dtype=np.float64)
    q_theta = np.sort(p_t[:, None] + np.outer(s, z_q), axis=1)

    p_tabm = p_cb = p_lgbm = p_signmag = None
    has_any_tree_or_nn = (
        fit.tabm_quantile is not None
        or fit.catboost_mq is not None
        or fit.lgbm_quantile is not None
    )
    if params.enable_committee and has_any_tree_or_nn:
        Xs_f0 = fit.tabm_prep.transform(X_sub) if fit.tabm_prep is not None else X_f0
        Xs_tree = fit.tree_prep.transform(pool_sub) if fit.tree_prep is not None else Xs_f0

        q_tabm = np.zeros_like(q_ridge)
        if fit.tabm_quantile is not None:
            q_tabm = fit.tabm_quantile.predict_quantiles_ret(Xs_f0, s)
            p_tabm = q_tabm[:, 2]

        q_cb = np.zeros_like(q_ridge)
        if fit.catboost_mq is not None:
            q_cb_raw = fit.catboost_mq.predict_quantiles_ret(Xs_tree, s)
            p_cb = q_cb_raw[:, 2]
            q_cb = np.sort(0.50 * q_cb_raw + 0.50 * (p_cb[:, None] + np.outer(s, z_q)), axis=1)

        q_lgbm = np.zeros_like(q_ridge)
        if fit.lgbm_quantile is not None:
            q_lgbm_raw = fit.lgbm_quantile.predict_quantiles_ret(Xs_tree, s)
            p_lgbm = q_lgbm_raw[:, 2]
            q_lgbm = np.sort(0.50 * q_lgbm_raw + 0.50 * (p_lgbm[:, None] + np.outer(s, z_q)), axis=1)

        q_sm = np.zeros_like(q_ridge)
        if fit.sign_magnitude is not None:
            q_sm = fit.sign_magnitude.predict_quantiles_ret(Xs_tree, s)
            p_signmag = q_sm[:, 2]

        w_tabm, w_cb, w_lgbm, w_sm, w_r, w_th = _resolve_active_committee_weights(
            params,
            H,
            has_tabm=fit.tabm_quantile is not None,
            has_cb=fit.catboost_mq is not None,
            has_lgbm=fit.lgbm_quantile is not None,
            has_sm=fit.sign_magnitude is not None,
        )
        q_blend = np.sort(
            w_tabm * q_tabm
            + w_cb * q_cb
            + w_lgbm * q_lgbm
            + w_sm * q_sm
            + w_r * q_ridge
            + w_th * q_theta,
            axis=1,
        )
        p_blend = q_blend[:, 2].copy()

        active_meds = []
        active_ws = []
        for w_val, p_val in (
            (w_tabm, p_tabm),
            (w_cb, p_cb),
            (w_lgbm, p_lgbm),
            (w_sm, p_signmag),
            (w_r, p_r),
            (w_th, p_t),
        ):
            if w_val > 1e-9 and p_val is not None:
                active_meds.append(p_val)
                active_ws.append(w_val)

        if active_meds:
            w_vec = np.asarray(active_ws, dtype=np.float64)
            w_vec /= float(w_vec.sum())
            leg_mat = np.column_stack(active_meds)
            cons_A = np.clip(
                np.abs(leg_mat @ w_vec) / ((np.abs(leg_mat) @ w_vec) + 1e-8),
                0.0,
                1.0,
            )
        else:
            cons_A = np.ones(len(pos), dtype=np.float64)

        gamma = params.effective_consensus_gamma(H)
        disp_scale = 1.0 + gamma * (cons_A ** 2)
        p_raw = p_blend * disp_scale
        q_raw = np.sort(q_blend + (p_raw - p_blend)[:, None], axis=1)
    else:
        w_r = max(0.55, params.effective_ridge_weight(H))
        w_th = 1.0 - w_r
        q_raw = np.sort(w_r * q_ridge + w_th * q_theta, axis=1)
        p_raw = q_raw[:, 2].copy()
        leg_mat = np.column_stack([p_r, p_t])
        w_vec = np.array([w_r, w_th], dtype=np.float64)
        cons_A = np.clip(np.abs(leg_mat @ w_vec) / ((np.abs(leg_mat) @ w_vec) + 1e-8), 0.0, 1.0)
        disp_scale = np.ones(len(pos), dtype=np.float64)

    alpha = fit.shrinkage_alpha if (apply_shrinkage and params.enable_shrinkage) else 1.0
    p_cal = alpha * p_raw
    # Preserve learned quantile spreads around shifted median without quantile crossing
    q_cal = np.sort(q_raw + (p_cal - p_raw)[:, None], axis=1)

    cqr_used = False
    if apply_shrinkage and fit.cqr_applied and abs(fit.cqr_score) > 1e-8:
        adj = fit.cqr_score * s
        q_cal[:, 0] -= adj
        q_cal[:, 4] += adj
        q_cal[:, 1] -= 0.5 * adj
        q_cal[:, 3] += 0.5 * adj
        q_cal = np.sort(q_cal, axis=1)
        cqr_used = True

    p_qproba = _quantiles_to_3class_proba(
        q_cal,
        s,
        params.regime_k,
        loc_scale=fit.proba_loc_scale,
        sigma_scale=fit.proba_sigma_scale,
    )
    p_logit = fit.regime.predict_proba(X_f0)
    proba = blend_regime_proba(p_logit, p_qproba, params.logit_weight)

    return EnsemblePrediction(
        median=q_cal[:, 2],
        raw_median=p_raw,
        ridge=p_r,
        theta=p_t,
        quantiles=q_cal,
        proba=proba,
        sigma_h=s,
        catboost=p_cb,
        xgboost=p_lgbm,  # backward-compatible tree leg slot
        mlp_plr=p_tabm,  # backward-compatible neural leg slot
        tabm_quantile=p_tabm,
        lgbm_quantile=p_lgbm,
        sign_magnitude=p_signmag,
        raw_quantiles=q_raw,
        cqr_applied=cqr_used,
        consensus_agreement=cons_A,
        dispersion_scale=disp_scale,
    )


# ---------------------------------------------------------------------------
# Live outlook assembly
# ---------------------------------------------------------------------------


def _last_finite(values: np.ndarray) -> Optional[float]:
    finite = np.where(np.isfinite(values))[0]
    return float(values[finite[-1]]) if finite.size else None


def _round(x: float, nd: int = 6) -> float:
    return float(round(float(x), nd))


def _bounded_upside_downside_ratio(hi_price: float, lo_price: float, ref_price: float) -> float:
    """Compute bounded strictly positive upside/downside ratio around spot."""
    floor_px = max(float(ref_price) * 0.005, 1e-4)
    upside = max(float(hi_price) - float(ref_price), 0.0)
    downside = max(float(ref_price) - float(lo_price), 0.0)
    raw = max(upside, floor_px * 0.1) / max(downside, floor_px)
    return _round(float(np.clip(raw, 0.05, 20.0)), 4)


def _committee_local_contributions(
    fit: EnsembleFit,
    x_row: np.ndarray,
    pool_row: Optional[np.ndarray],
    sigma_h: float,
    lgbm_weight: float,
    tabm_weight: float,
    catboost_weight: float = 0.0,
    ridge_weight: float = 0.0,
) -> tuple[dict[str, float], dict[str, float]]:
    """Compute local signed contributions across ALL active committee legs (CB + LGBM + TabM + Ridge)."""
    contrib_map: dict[str, float] = {}
    z_map: dict[str, float] = {}

    if (
        catboost_weight > 1e-6
        and fit.catboost_mq is not None
        and fit.tree_prep is not None
        and pool_row is not None
        and fit.mrmr_features
    ):
        Xs_row = fit.tree_prep.transform(pool_row.reshape(1, -1))
        width = min(Xs_row.shape[1], len(fit.mrmr_features))
        if width > 0:
            batch = np.repeat(Xs_row, width + 1, axis=0)
            for j in range(width):
                batch[j + 1, j] = 0.0
            preds_cb = fit.catboost_mq.predict_quantiles_ret(
                batch, np.full(width + 1, float(sigma_h), dtype=np.float64)
            )[:, 2]
            raw_c_cb = preds_cb[0] - preds_cb[1:]
            for j in range(width):
                fname = fit.mrmr_features[j]
                contrib_map[fname] = contrib_map.get(fname, 0.0) + float(catboost_weight) * float(raw_c_cb[j])
                z_map.setdefault(fname, float(Xs_row[0, j]))

    if (
        lgbm_weight > 1e-6
        and fit.lgbm_quantile is not None
        and not fit.lgbm_quantile.is_multi_output
        and len(fit.lgbm_quantile.models) >= 3
        and fit.tree_prep is not None
        and pool_row is not None
        and fit.mrmr_features
    ):
        Xs_row = fit.tree_prep.transform(pool_row.reshape(1, -1))
        width = min(Xs_row.shape[1], len(fit.mrmr_features))
        if width > 0:
            m_med = fit.lgbm_quantile.models[2]
            raw_c: Optional[np.ndarray] = None
            try:
                raw_c = np.asarray(m_med.predict(Xs_row, pred_contrib=True), dtype=np.float64)[0][:width]
            except Exception:
                batch = np.repeat(Xs_row, width + 1, axis=0)
                for j in range(width):
                    batch[j + 1, j] = 0.0
                preds = np.asarray(m_med.predict(batch), dtype=np.float64)
                raw_c = preds[0] - preds[1:]
            for j in range(width):
                fname = fit.mrmr_features[j]
                contrib_map[fname] = contrib_map.get(fname, 0.0) + float(lgbm_weight) * float(raw_c[j])
                z_map.setdefault(fname, float(Xs_row[0, j]))

    if (
        tabm_weight > 1e-6
        and fit.tabm_quantile is not None
        and fit.tabm_prep is not None
        and fit.f0_features
    ):
        Xs_f0 = fit.tabm_prep.transform(x_row.reshape(1, -1))
        width_f0 = min(Xs_f0.shape[1], len(fit.f0_features))
        if width_f0 > 0:
            batch_f0 = np.repeat(Xs_f0, width_f0 + 1, axis=0)
            for j in range(width_f0):
                batch_f0[j + 1, j] = 0.0
            preds_f0 = fit.tabm_quantile.predict_quantiles_ret(
                batch_f0, np.full(width_f0 + 1, float(sigma_h), dtype=np.float64)
            )[:, 2]
            raw_c_f0 = preds_f0[0] - preds_f0[1:]
            for j in range(width_f0):
                fname = fit.f0_features[j]
                contrib_map[fname] = contrib_map.get(fname, 0.0) + float(tabm_weight) * float(raw_c_f0[j])
                z_map.setdefault(fname, float(Xs_f0[0, j]))

    if ridge_weight > 1e-6:
        if fit.tabm_prep is not None and fit.tabm_prep.selected_indices is not None:
            x_in = x_row[fit.tabm_prep.selected_indices] if fit.tabm_prep.selected_indices else x_row[:0]
        else:
            x_in = x_row
        contrib_z = fit.ridge.contributions_z(x_in)
        if contrib_z.size > 0:
            z_scores = fit.ridge.standardize(x_in)[0]
            contrib_ret = contrib_z * float(sigma_h) * float(ridge_weight)
            for j, feat in enumerate(fit.ridge.features):
                contrib_map[feat] = contrib_map.get(feat, 0.0) + float(contrib_ret[j])
                z_map.setdefault(feat, float(z_scores[j]))

    return contrib_map, z_map


def _driver_items(
    fit: EnsembleFit,
    x_row: np.ndarray,
    sigma_h: float,
    params: LongTermModelParams,
    horizon_weeks: int,
    top_k: int = 5,
    *,
    pool_row: Optional[np.ndarray] = None,
    ridge_weight: Optional[float] = None,
    lgbm_weight: float = 0.0,
    tabm_weight: float = 0.0,
    catboost_weight: float = 0.0,
) -> list[LongTermDriverItem]:
    eff_rw = (
        float(ridge_weight)
        if ridge_weight is not None
        else float(params.effective_ridge_weight(horizon_weeks))
    )
    if catboost_weight > 1e-6 or lgbm_weight > 1e-6 or tabm_weight > 1e-6:
        contrib_map, z_map = _committee_local_contributions(
            fit,
            x_row,
            pool_row,
            sigma_h,
            lgbm_weight=lgbm_weight,
            tabm_weight=tabm_weight,
            catboost_weight=catboost_weight,
            ridge_weight=max(0.0, eff_rw),
        )
        if contrib_map and any(abs(v) > 1e-9 for v in contrib_map.values()):
            ranked = sorted(contrib_map.items(), key=lambda kv: -abs(kv[1]))[:top_k]
            return [
                LongTermDriverItem(
                    feature=feat,
                    label=FEATURE_CATALOG.get(feat, {"label": feat, "pillar": "trend_structure"})["label"],
                    pillar=FEATURE_CATALOG.get(feat, {"label": feat, "pillar": "trend_structure"})["pillar"],
                    z_score=_round(z_map.get(feat, 0.0), 4),
                    contribution_return=_round(float(c), 6),
                    direction="BULLISH" if c > 1e-6 else ("BEARISH" if c < -1e-6 else "NEUTRAL"),
                )
                for feat, c in ranked
            ]

    if fit.tabm_prep is not None and fit.tabm_prep.selected_indices is not None:
        x_in = x_row[fit.tabm_prep.selected_indices] if fit.tabm_prep.selected_indices else x_row[:0]
    else:
        x_in = x_row
    contrib_z = fit.ridge.contributions_z(x_in)
    if contrib_z.size == 0:
        return []
    z_scores = fit.ridge.standardize(x_in)[0]
    eff_scale_rw = max(0.05, eff_rw)
    contrib_ret = contrib_z * sigma_h * eff_scale_rw
    order = np.argsort(-np.abs(contrib_ret))[:top_k]
    items: list[LongTermDriverItem] = []
    for j in order:
        feat = fit.ridge.features[j]
        meta = FEATURE_CATALOG.get(feat, {"label": feat, "pillar": "trend_structure"})
        c = float(contrib_ret[j])
        items.append(
            LongTermDriverItem(
                feature=feat,
                label=meta["label"],
                pillar=meta["pillar"],
                z_score=_round(z_scores[j], 4),
                contribution_return=_round(c, 6),
                direction="BULLISH" if c > 1e-6 else ("BEARISH" if c < -1e-6 else "NEUTRAL"),
            )
        )
    return items


def _target_date(as_of: str, horizon_days: int) -> Optional[str]:
    try:
        base = pd.Timestamp(datetime.strptime(as_of[:10], "%Y-%m-%d"))
        return (base + pd.offsets.BDay(horizon_days)).strftime("%Y-%m-%d")
    except Exception:
        return None


def resolve_horizon_presentation(
    horizon_weeks: int,
    expected_log_ret: float,
    sigma_h: float,
    p_bear: float,
    p_bull: float,
    validation_summary: Optional[LongTermValidationSummary] = None,
) -> tuple[DisplayModeType, ValuationRegimeType]:
    """Gate point price targets using Quality Gate v2 + 6M structural horizon policy."""
    oos_failed = False
    if validation_summary is not None:
        h_key = validation_summary.horizon_key or (
            "20D" if horizon_weeks <= 4 else ("60D" if horizon_weeks <= 12 else "120D")
        )
        gate = evaluate_long_term_quality_gate(validation_summary.model_dump(), h_key)
        oos_failed = not gate.passed

    display_mode: DisplayModeType = (
        "regime_valuation" if (horizon_weeks >= 20 or oos_failed) else "target_price"
    )
    z_edge = float(expected_log_ret) / max(float(sigma_h), 1e-4)
    p_net = float(p_bull - p_bear)
    val_score = 0.65 * z_edge + 0.35 * p_net
    if val_score >= 0.12:
        valuation_regime: ValuationRegimeType = "UNDERVALUED"
    elif val_score <= -0.12:
        valuation_regime = "OVERVALUED"
    else:
        valuation_regime = "FAIR_VALUE"
    return display_mode, valuation_regime


def build_invalidation_trigger(
    stance: StanceType,
    valuation_regime: ValuationRegimeType,
    price_q25: float,
    price_q75: float,
    ret_q25: float,
    ret_q75: float,
    key_drivers: list[LongTermDriverItem],
    macro_scorecard: Optional[LongTermMacroScorecard] = None,
) -> str:
    is_bearish = stance == "BEARISH" or (stance == "NEUTRAL" and valuation_regime == "OVERVALUED")
    is_bullish = stance == "BULLISH" or (stance == "NEUTRAL" and valuation_regime == "UNDERVALUED")
    aligned_dir = "BEARISH" if is_bearish else ("BULLISH" if is_bullish else None)

    driver = ""
    if key_drivers:
        if aligned_dir is not None:
            aligned = next((d for d in key_drivers if d.direction == aligned_dir), None)
            driver = aligned.label if aligned is not None else key_drivers[0].label
        else:
            driver = key_drivers[0].label
    if not driver and macro_scorecard and macro_scorecard.pillars:
        strongest = max(macro_scorecard.pillars.values(), key=lambda p: abs(float(p.score)))
        driver = strongest.label
    if not driver:
        driver = "macro/physical balance"

    if is_bearish:
        return f"Reverses above ${price_q75:.2f} ({ret_q75 * 100.0:+.1f}%) or if {driver} turns supportive."
    if is_bullish:
        return f"Invalidated below ${price_q25:.2f} ({ret_q25 * 100.0:+.1f}%) or if {driver} weakens."
    return f"Wait for breakout outside ${price_q25:.2f}–${price_q75:.2f} or decisive shift in {driver}."


def forecast_horizon(
    panel: pd.DataFrame,
    spec: HorizonSpec,
    features: list[str],
    theta: ThetaComponents,
    as_of_date: str,
    params: LongTermModelParams = DEFAULT_PARAMS,
    oof_residuals: Optional[np.ndarray] = None,
    oof_shrinkage_alpha: Optional[float] = None,
    validation_summary: Optional[LongTermValidationSummary] = None,
    macro_scorecard: Optional[LongTermMacroScorecard] = None,
    oof_cqr_score: Optional[float] = None,
    oof_cqr_applied: Optional[bool] = None,
    oof_proba_loc_scale: Optional[float] = None,
    oof_proba_sigma_scale: Optional[float] = None,
) -> Optional[LongTermHorizonForecast]:
    frame = build_horizon_frame(panel, spec, features)
    train_pos = np.where(frame.trainable)[0]
    if train_pos.size < params.min_train_rows:
        return None
    fit = fit_ensemble(
        frame,
        train_pos,
        theta,
        params,
        conformal_residuals=oof_residuals,
        shrinkage_alpha=oof_shrinkage_alpha,
        cqr_score=oof_cqr_score,
        cqr_applied=oof_cqr_applied,
        proba_loc_scale=oof_proba_loc_scale,
        proba_sigma_scale=oof_proba_sigma_scale,
    )

    last = len(panel) - 1
    sigma_w_last = _last_finite(pd.to_numeric(panel["sigma_w"], errors="coerce").to_numpy(dtype=np.float64))
    ref_price = _last_finite(pd.to_numeric(panel["target_price"], errors="coerce").to_numpy(dtype=np.float64))
    if sigma_w_last is None or ref_price is None or ref_price <= 0.0:
        return None
    sigma_h = sigma_w_last * math.sqrt(spec.weeks)
    frame.sigma_h[last] = sigma_h

    pred = predict_ensemble(fit, frame, np.array([last]), theta, params)
    q = pred.quantiles[0]
    p_bear, p_neut, p_bull = (float(v) for v in pred.proba[0])
    cons_val = (
        float(pred.consensus_agreement[0])
        if pred.consensus_agreement is not None and pred.consensus_agreement.size > 0
        else None
    )
    disp_val = (
        float(pred.dispersion_scale[0])
        if pred.dispersion_scale is not None and pred.dispersion_scale.size > 0
        else None
    )

    if params.enable_committee:
        rating, stance, conviction, conviction_label = institutional_rating_from_forecast(
            float(q[2]), sigma_h, p_bear, p_bull
        )
    else:
        stance, conviction, conviction_label = stance_from_proba(p_bear, p_neut, p_bull, params.stance_edge)
        rating, _, _, _ = institutional_rating_from_forecast(float(q[2]), sigma_h, p_bear, p_bull)

    # Consensus Hold-Zone Gate across horizons: avoid coin-flip calls when orthogonal legs disagree
    min_cons_gate = params.effective_consensus_min_agreement(spec.weeks)
    held_consensus_neutral = (
        params.enable_committee
        and cons_val is not None
        and cons_val < min_cons_gate
    )
    if held_consensus_neutral:
        stance = "NEUTRAL"
        rating = "NEUTRAL"
        conviction = min(conviction, 0.19)
        conviction_label = "LOW"

    prob_bull = _round(p_bull, 4)
    prob_bear = _round(p_bear, 4)
    prob_neut = _round(max(0.0, 1.0 - prob_bull - prob_bear), 4)

    prices = [ref_price * math.exp(v) for v in q]
    simple = [math.exp(v) - 1.0 for v in q]
    median_log = float(q[2])
    hw_lo80 = float(q[2] - q[0])
    hw_hi80 = float(q[4] - q[2])
    asymmetry_ratio = _bounded_upside_downside_ratio(prices[4], prices[0], ref_price)
    core_asymmetry_ratio = _bounded_upside_downside_ratio(prices[3], prices[1], ref_price)
    display_mode, valuation_regime = resolve_horizon_presentation(
        spec.weeks,
        median_log,
        sigma_h,
        p_bear,
        p_bull,
        validation_summary=validation_summary,
    )
    if held_consensus_neutral:
        valuation_regime = "FAIR_VALUE"

    signal_active = stance != "NEUTRAL"
    if stance == "BULLISH":
        scen_tgt_ret = simple[3]
        scen_tgt_px = prices[3]
        scen_mid_ret = 0.5 * (simple[2] + scen_tgt_ret)
        scen_mid_px = ref_price * (1.0 + scen_mid_ret)
        inval_ret = simple[1]
        inval_px = prices[1]
    elif stance == "BEARISH":
        scen_tgt_ret = simple[1]
        scen_tgt_px = prices[1]
        scen_mid_ret = 0.5 * (simple[2] + scen_tgt_ret)
        scen_mid_px = ref_price * (1.0 + scen_mid_ret)
        inval_ret = simple[3]
        inval_px = prices[3]
    else:
        scen_tgt_ret = scen_tgt_px = scen_mid_ret = scen_mid_px = inval_ret = inval_px = None

    if params.enable_committee and (
        fit.tabm_quantile is not None or fit.catboost_mq is not None or fit.lgbm_quantile is not None
    ):
        w_tabm, w_cb, w_lgbm, w_sm, w_r, w_th = _resolve_active_committee_weights(
            params,
            spec.weeks,
            has_tabm=fit.tabm_quantile is not None,
            has_cb=fit.catboost_mq is not None,
            has_lgbm=fit.lgbm_quantile is not None,
            has_sm=fit.sign_magnitude is not None,
        )
        has_comm = True
    else:
        w_tabm = w_cb = w_lgbm = w_sm = 0.0
        w_r = max(0.55, params.effective_ridge_weight(spec.weeks))
        w_th = 1.0 - w_r
        has_comm = False

    pool_row = frame.pool_X[last] if frame.pool_X is not None else frame.X[last]
    key_drivers = _driver_items(
        fit,
        frame.X[last],
        sigma_h,
        params,
        spec.weeks,
        pool_row=pool_row,
        ridge_weight=w_r,
        lgbm_weight=w_lgbm,
        tabm_weight=w_tabm,
        catboost_weight=w_cb,
    )
    invalidation_trigger = build_invalidation_trigger(
        stance,
        valuation_regime,
        prices[1],
        prices[3],
        simple[1],
        simple[3],
        key_drivers,
        macro_scorecard=macro_scorecard,
    )

    return LongTermHorizonForecast(
        horizon_key=spec.key,  # type: ignore[arg-type]
        horizon_label=spec.label,
        horizon_days=spec.days,
        horizon_weeks=spec.weeks,
        target_date=_target_date(as_of_date, spec.days),
        reference_price=_round(ref_price, 4),
        target_price_q50=_round(prices[2], 4),
        expected_return=_round(simple[2], 6),
        expected_return_pct=_round(simple[2] * 100.0, 4),
        expected_log_return=_round(median_log, 6),
        price_q10=_round(prices[0], 4),
        price_q25=_round(prices[1], 4),
        price_q75=_round(prices[3], 4),
        price_q90=_round(prices[4], 4),
        return_q10=_round(simple[0], 6),
        return_q25=_round(simple[1], 6),
        return_q75=_round(simple[3], 6),
        return_q90=_round(simple[4], 6),
        stance=stance,
        institutional_rating=rating,
        display_mode=display_mode,
        valuation_regime=valuation_regime,
        asymmetry_ratio=asymmetry_ratio,
        core_asymmetry_ratio=core_asymmetry_ratio,
        invalidation_trigger=invalidation_trigger,
        prob_bullish=prob_bull,
        prob_neutral=prob_neut,
        prob_bearish=prob_bear,
        conviction=_round(conviction, 4),
        conviction_label=conviction_label,  # type: ignore[arg-type]
        regime_threshold_pct=_round((math.exp(params.regime_k * sigma_h) - 1.0) * 100.0, 4),
        signal_active=signal_active,
        scenario_mid_return=_round(scen_mid_ret, 6) if scen_mid_ret is not None else None,
        scenario_mid_price=_round(scen_mid_px, 4) if scen_mid_px is not None else None,
        scenario_target_return=_round(scen_tgt_ret, 6) if scen_tgt_ret is not None else None,
        scenario_target_price=_round(scen_tgt_px, 4) if scen_tgt_px is not None else None,
        invalidation_return=_round(inval_ret, 6) if inval_ret is not None else None,
        invalidation_price=_round(inval_px, 4) if inval_px is not None else None,
        components=LongTermEnsembleComponents(
            macro_ridge_return=_round(math.exp(float(pred.ridge[0])) - 1.0, 6),
            theta_damped_return=_round(math.exp(float(pred.theta[0])) - 1.0, 6),
            macro_ridge_weight=_round(w_r, 4),
            theta_weight=_round(w_th, 4),
            realized_vol_annualized=_round(sigma_w_last * math.sqrt(52.0), 6),
            horizon_vol=_round(sigma_h, 6),
            cqr_q10_width=_round(hw_lo80, 6),
            cqr_q90_width=_round(hw_hi80, 6),
            catboost_return=_round(math.exp(float(pred.catboost[0])) - 1.0, 6) if pred.catboost is not None else None,
            xgboost_return=_round(math.exp(float(pred.lgbm_quantile[0])) - 1.0, 6) if pred.lgbm_quantile is not None else None,
            mlp_plr_return=_round(math.exp(float(pred.tabm_quantile[0])) - 1.0, 6) if pred.tabm_quantile is not None else None,
            tree_weight=_round(w_cb + w_lgbm, 4) if has_comm else None,
            mlp_weight=_round(w_tabm, 4) if has_comm else None,
            shrinkage_alpha=_round(fit.shrinkage_alpha, 4),
            tabm_quantile_return=_round(math.exp(float(pred.tabm_quantile[0])) - 1.0, 6) if pred.tabm_quantile is not None else None,
            tabm_weight=_round(w_tabm, 4) if has_comm else None,
            lgbm_quantile_return=_round(math.exp(float(pred.lgbm_quantile[0])) - 1.0, 6) if pred.lgbm_quantile is not None else None,
            lgbm_weight=_round(w_lgbm, 4) if has_comm else None,
            sign_magnitude_return=_round(math.exp(float(pred.sign_magnitude[0])) - 1.0, 6) if pred.sign_magnitude is not None else None,
            sign_magnitude_weight=_round(w_sm, 4) if has_comm else None,
            cqr_applied=bool(pred.cqr_applied),
            consensus_agreement=_round(cons_val, 4) if cons_val is not None else None,
            dispersion_scale=_round(disp_val, 4) if disp_val is not None else None,
        ),
        key_drivers=key_drivers,
    )


def fit_and_predict_long_term_outlook(
    panel_bundle: "LongTermPanelBundle",
    validation: Optional[Mapping[str, "WalkForwardHorizonResult"]] = None,
    model_version: str = "lt_committee_v5",
    symbol: str = "HG=F",
    params: LongTermModelParams = DEFAULT_PARAMS,
    generated_at: Optional[str] = None,
) -> LongTermOutlookResponse:
    panel = panel_bundle.panel
    if panel is None or panel.empty:
        raise ValueError("Empty long-term panel")
    theta = compute_theta_components(
        panel["target_log_price"].to_numpy(dtype=np.float64), lookback=params.theta_lookback
    )
    scorecard = compute_macro_scorecard(panel)

    horizons: dict[str, LongTermHorizonForecast] = {}
    for key, spec in HORIZONS.items():
        features = select_model_features(panel, params, horizon_weeks=spec.weeks)
        oof = None
        oof_alpha = None
        val_summary = None
        cqr_score = None
        cqr_applied = None
        proba_loc_scale = None
        proba_sigma_scale = None
        if validation and key in validation:
            oof = getattr(validation[key], "oof_abs_norm_residuals", None)
            oof_alpha = getattr(validation[key], "oof_shrinkage_alpha", None)
            cqr_score = getattr(validation[key], "oof_cqr_score", None)
            cqr_applied = getattr(validation[key], "oof_cqr_applied", None)
            proba_loc_scale = getattr(validation[key], "oof_proba_loc_scale", None)
            proba_sigma_scale = getattr(validation[key], "oof_proba_sigma_scale", None)
            maybe_sum = getattr(validation[key], "summary", None)
            if isinstance(maybe_sum, LongTermValidationSummary):
                val_summary = maybe_sum
        fc = forecast_horizon(
            panel,
            spec,
            features,
            theta,
            panel_bundle.as_of_date,
            params,
            oof_residuals=oof,
            oof_shrinkage_alpha=oof_alpha,
            validation_summary=val_summary,
            macro_scorecard=scorecard,
            oof_cqr_score=cqr_score,
            oof_cqr_applied=cqr_applied,
            oof_proba_loc_scale=proba_loc_scale,
            oof_proba_sigma_scale=proba_sigma_scale,
        )
        if fc is not None:
            horizons[key] = fc
    if not horizons:
        raise ValueError("Insufficient weekly history to fit any long-term horizon")

    validation_summaries: dict[str, LongTermValidationSummary] = {}
    for key, res in (validation or {}).items():
        summary = getattr(res, "summary", None)
        if isinstance(summary, LongTermValidationSummary):
            validation_summaries[key] = summary

    current_price = _last_finite(pd.to_numeric(panel["target_price"], errors="coerce").to_numpy(dtype=np.float64))
    default_h = "60D" if "60D" in horizons else ("20D" if "20D" in horizons else next(iter(horizons)))
    return LongTermOutlookResponse(
        status="ok",
        symbol=symbol,
        as_of_date=panel_bundle.as_of_date,
        generated_at=generated_at or datetime.now(timezone.utc).replace(microsecond=0).isoformat(),
        model_version=model_version,
        source="snapshot",
        current_price=_round(current_price, 4) if current_price is not None else None,
        available_horizons=list(horizons.keys()),
        default_horizon=default_h,
        data_window=LongTermDataWindow(
            start_date=panel_bundle.start_date,
            end_date=panel_bundle.end_date,
            weekly_bars=panel_bundle.weekly_bars,
            years_covered=panel_bundle.years_covered,
            fred_macro_enabled=panel_bundle.fred_macro_enabled,
            physical_data_enabled=getattr(panel_bundle, "physical_data_enabled", False),
            cot_positioning_enabled=getattr(panel_bundle, "cot_positioning_enabled", False),
            symbols_used=list(panel_bundle.symbols_used),
        ),
        horizons=horizons,
        macro_scorecard=scorecard,
        validation=validation_summaries,
        message=None,
    )
