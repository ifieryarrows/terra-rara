"""Causal Theta prior, macro fair-value residual z-score, and hybrid median blend.

Every routine here is strictly causal at time t (fit/evaluated solely on data
available at or before bar t, with blend weights fit exclusively on the
chronological validation split).
"""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Any, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

_DEFAULT_MACRO_SYMBOLS = (
    "DX-Y.NYB",
    "CL=F",
    "FCX",
    "SCCO",
    "COPX",
    "GXC",
    "BHP",
)


def _column_variants(prefix: str, suffix: str) -> tuple[str, str]:
    sanitized = prefix.replace(".", "_").replace("-", "_")
    return f"{prefix}_{suffix}", f"{sanitized}_{suffix}"


def _find_feature_column(columns: pd.Index | Sequence[str], prefix: str, suffix: str) -> Optional[str]:
    col_set = set(columns)
    for candidate in _column_variants(prefix, suffix):
        if candidate in col_set:
            return candidate
    return None


def compute_causal_theta_5d_series(
    close: pd.Series,
    *,
    horizon: int = 5,
    min_window: int = 60,
    lookback_window: int = 126,
    max_eval_tail: Optional[int] = None,
) -> pd.Series:
    """Compute rolling-origin causal 5D cumulative log-return Theta forecasts.

    For each bar index ``i >= max(min_window - 1, start_idx)``, evaluates
    ``theta_forecast`` over a fixed trailing ``lookback_window`` (preventing
    expanding-origin multi-year drift) and converts the cumulative price
    forecast to log-return ``log(pred_price / last_price)``. When
    ``max_eval_tail`` is supplied (e.g. live inference), earlier rows stay
    neutral ``0.0`` so latency stays sub-second.
    """
    from deep_learning.baselines.theta_model import theta_forecast

    out = pd.Series(0.0, index=close.index, dtype=float, name="theta_5d_prior")
    clean = pd.to_numeric(close, errors="coerce")
    n = len(clean)
    if n < max(int(min_window), 30):
        return out

    start_pos = max(int(min_window) - 1, 29)
    if max_eval_tail is not None and int(max_eval_tail) > 0:
        start_pos = max(start_pos, n - int(max_eval_tail))

    win_len = max(int(lookback_window), int(min_window), 30)
    values = np.zeros(n, dtype=np.float64)
    for idx in range(start_pos, n):
        start_slice = max(0, idx + 1 - win_len)
        window_series = clean.iloc[start_slice : idx + 1].dropna()
        if len(window_series) < 30:
            continue
        last_px = float(window_series.iloc[-1])
        if not np.isfinite(last_px) or last_px <= 0.0:
            continue
        try:
            fc = theta_forecast(window_series, horizon=horizon)
        except Exception:
            continue
        if "error" in fc:
            continue
        pred_px = float(fc.get("predicted_price_final") or 0.0)
        if np.isfinite(pred_px) and pred_px > 0.0:
            log_ret = float(np.clip(np.log(pred_px / last_px), -0.25, 0.25))
            values[idx] = log_ret

    out[:] = values
    return out


def compute_causal_macro_fair_value_zscore(
    price_features: pd.DataFrame,
    *,
    target_prefix: str = "HG=F",
    macro_symbols: Sequence[str] = _DEFAULT_MACRO_SYMBOLS,
    window: int = 60,
    min_periods: int = 40,
    ridge_alpha: float = 1.0,
) -> pd.Series:
    """Compute a strictly causal rolling Ridge macro fair-value residual z-score.

    Standardizes each predictor over the trailing causal window before solving
    Ridge regression so low-volatility macro proxies (e.g. ``DX-Y.NYB``) receive
    balanced regularization alongside volatile equity/commodity proxies. A negative
    z-score indicates copper lags its macro basket; positive indicates overshoot.
    """
    out = pd.Series(0.0, index=price_features.index, dtype=float, name="macro_fair_value_zscore")
    if price_features.empty:
        return out

    target_col = _find_feature_column(price_features.columns, target_prefix, "ret20")
    if target_col is None:
        return out

    predictor_cols: list[str] = []
    target_variants = set(_column_variants(target_prefix, "ret20"))
    for sym in macro_symbols:
        col = _find_feature_column(price_features.columns, sym, "ret20")
        if col is not None and col not in target_variants and col not in predictor_cols:
            predictor_cols.append(col)
        if len(predictor_cols) >= 6:
            break

    if not predictor_cols:
        return out

    y_all = pd.to_numeric(price_features[target_col], errors="coerce").to_numpy(dtype=np.float64)
    X_all = (
        price_features[predictor_cols]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(dtype=np.float64)
    )

    n, p = X_all.shape
    zscores = np.zeros(n, dtype=np.float64)
    win = max(int(window), int(min_periods), p + 5)
    min_req = max(int(min_periods), p + 5)
    alpha_base = float(max(ridge_alpha, 1e-6))

    for i in range(min_req - 1, n):
        start = max(0, i - win + 1)
        yw = y_all[start : i + 1]
        Xw = X_all[start : i + 1]
        valid = np.isfinite(yw) & np.isfinite(Xw).all(axis=1)
        if valid.sum() < min_req or not valid[-1]:
            continue

        yv = yw[valid]
        Xv = Xw[valid]
        x_mean = Xv.mean(axis=0, keepdims=True)
        x_std = Xv.std(axis=0, keepdims=True)
        active = x_std.reshape(-1) > 1e-8
        if not active.any():
            continue

        y_mean = float(yv.mean())
        Xc = Xv - x_mean
        Xs = np.zeros_like(Xc)
        Xs[:, active] = Xc[:, active] / x_std[:, active]
        yc = yv - y_mean

        alpha_eff = alpha_base * max(float(len(yv)) * 0.10, 1.0)
        Xs_act = Xs[:, active]
        eye_act = np.eye(Xs_act.shape[1], dtype=np.float64) * alpha_eff

        try:
            beta_act = np.linalg.solve(Xs_act.T @ Xs_act + eye_act, Xs_act.T @ yc)
        except np.linalg.LinAlgError:
            continue

        residuals = yc - (Xs_act @ beta_act)
        res_std = float(np.std(residuals))
        if res_std > 1e-6 and np.isfinite(residuals[-1]):
            zscores[i] = float(np.clip(residuals[-1] / res_std, -4.0, 4.0))

    out[:] = zscores
    return out


def _blend_validation_score(
    actual_weekly: np.ndarray,
    pred_weekly: np.ndarray,
    *,
    horizon: int = 5,
) -> dict[str, float]:
    from deep_learning.training.metrics import directional_accuracy, sharpe_ratio_hac

    actual = np.asarray(actual_weekly, dtype=np.float64)
    pred = np.asarray(pred_weekly, dtype=np.float64)
    actual_std = max(float(np.std(actual)), 1e-8)
    mae = float(np.mean(np.abs(actual - pred)))
    naive_mae = max(float(np.mean(np.abs(actual))), 1e-8)
    mae_vs_naive = float(mae / naive_mae)
    da = float(directional_accuracy(actual, pred))
    strat = np.sign(pred) * actual
    sh = float(sharpe_ratio_hac(strat, annualisation=52.0, max_lag=max(int(horizon) - 1, 0)))
    score = (
        0.50 * (mae / actual_std)
        - 0.12 * float(np.clip(sh, -2.0, 2.0))
        - 0.40 * (da - 0.50)
    )
    return {
        "score": float(score),
        "da": da,
        "sharpe_hac": sh,
        "mae_vs_naive": mae_vs_naive,
    }


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    a_arr = np.asarray(a, dtype=np.float64)
    b_arr = np.asarray(b, dtype=np.float64)
    if len(a_arr) < 5 or float(np.std(a_arr)) <= 1e-12 or float(np.std(b_arr)) <= 1e-12:
        return 0.0
    corr = float(np.corrcoef(a_arr, b_arr)[0, 1])
    return corr if np.isfinite(corr) else 0.0


def fit_theta_hybrid_blend(
    val_actual_weekly: np.ndarray,
    val_tft_weekly_median: np.ndarray,
    val_theta_weekly_pred: np.ndarray,
    *,
    horizon: int = 5,
    min_tft_weight: float = 0.75,
    max_theta_weight: float = 0.25,
    min_improvement: float = 0.005,
    max_mae_degradation: float = 0.01,
    min_theta_weight: float = 0.15,
    theta_insurance_min_da: float = 0.52,
    theta_insurance_max_mae_ratio: float = 1.01,
    max_prior_pos_skew: float = 0.20,
    max_prior_excess_skew: float = 0.15,
    min_prior_corr: float = 0.05,
    max_corr_degradation: float = 0.015,
) -> dict:
    """Fit a convex ``w_tft * TFT + w_theta * Theta`` blend on validation only.

    Enforces ``w_tft >= min_tft_weight`` so the multi-factor TFT prior remains a
    substantive contributor. Activates strictly when validation composite skill
    improves genuinely without material MAE degradation or extreme single-sign
    prior skew; never forces Theta weight when blending degrades validation score.
    """
    y = np.asarray(val_actual_weekly, dtype=np.float64)
    p_tft = np.asarray(val_tft_weekly_median, dtype=np.float64)
    p_theta = np.asarray(val_theta_weekly_pred, dtype=np.float64)
    n = min(len(y), len(p_tft), len(p_theta))
    y, p_tft, p_theta = y[:n], p_tft[:n], p_theta[:n]
    valid = np.isfinite(y) & np.isfinite(p_tft) & np.isfinite(p_theta)
    y, p_tft, p_theta = y[valid], p_tft[valid], p_theta[valid]

    if len(y) < 20 or float(np.std(y)) <= 1e-8 or float(np.std(p_theta)) <= 1e-8:
        return {
            "enabled": False,
            "fit_split": "validation",
            "prior_feature": "HG=F_theta_5d_prior",
            "w_tft": 1.0,
            "w_theta": 0.0,
            "sample_count": int(len(y)),
            "reason": "insufficient_validation_signal",
        }

    actual_pos_rate = float((y > 0.0).mean())
    tft_pos_rate = float((p_tft > 0.0).mean())
    tft_pos_gap = abs(tft_pos_rate - actual_pos_rate)
    tft_center_skew = abs(tft_pos_rate - 0.50)
    theta_pos_rate = float((p_theta > 0.0).mean())
    theta_is_excessively_skewed = bool(
        abs(theta_pos_rate - 0.50) > float(max_prior_pos_skew)
        and abs(theta_pos_rate - actual_pos_rate) > float(max_prior_excess_skew)
    )

    base = _blend_validation_score(y, p_tft, horizon=horizon)
    theta_base = _blend_validation_score(y, p_theta, horizon=horizon)
    tft_corr = _safe_corr(y, p_tft)
    theta_corr = _safe_corr(y, p_theta)
    theta_has_edge = bool(
        theta_corr >= float(min_prior_corr)
        and theta_base["da"] >= max(0.50, float(theta_insurance_min_da))
        and theta_base["mae_vs_naive"] <= float(theta_insurance_max_mae_ratio)
    )
    theta_has_minimum_skill = bool(
        theta_corr >= float(min_prior_corr)
        and theta_base["da"] >= 0.50
        and theta_base["mae_vs_naive"] <= 1.005
    )
    upper_theta = float(np.clip(max_theta_weight, 0.0, 1.0 - max(0.0, min_tft_weight)))
    grid = [round(w, 2) for w in np.arange(0.0, upper_theta + 1e-9, 0.05)]

    best_w_theta = 0.0
    best_stats = base
    best_corr = tft_corr
    balanced_actual = bool(0.30 <= actual_pos_rate <= 0.70)
    if not theta_is_excessively_skewed and theta_has_minimum_skill:
        for w_th in grid:
            if w_th <= 0.0:
                continue
            w_tf = 1.0 - w_th
            blended = w_tf * p_tft + w_th * p_theta
            blended_pos_rate = float((blended > 0.0).mean())
            if balanced_actual and (blended_pos_rate > 0.75 or blended_pos_rate < 0.25):
                continue
            if abs(blended_pos_rate - actual_pos_rate) > tft_pos_gap + 0.04:
                continue
            if abs(blended_pos_rate - 0.50) > tft_center_skew + 0.02:
                continue
            blended_corr = _safe_corr(y, blended)
            if blended_corr < tft_corr - float(max_corr_degradation):
                continue
            stats = _blend_validation_score(y, blended, horizon=horizon)
            pareto_degraded = bool(
                stats["mae_vs_naive"] > base["mae_vs_naive"] + 1e-4
                and stats["da"] < base["da"] - 1e-4
            )
            if (
                pareto_degraded
                or stats["da"] < base["da"] - 0.015
                or stats["mae_vs_naive"] > base["mae_vs_naive"] - 0.002
            ):
                continue
            if (
                stats["score"] < best_stats["score"]
                and stats["mae_vs_naive"] <= base["mae_vs_naive"] + float(max_mae_degradation)
            ):
                best_w_theta = w_th
                best_stats = stats
                best_corr = blended_corr

    w_floor = round(min(max(0.0, float(min_theta_weight)), upper_theta), 4)

    improved = bool(
        best_w_theta > 0.0
        and best_stats["score"] <= base["score"] - float(min_improvement)
        and best_stats["mae_vs_naive"] <= base["mae_vs_naive"] - 0.002
        and best_stats["mae_vs_naive"] <= base["mae_vs_naive"] + float(max_mae_degradation)
    )

    enabled = False
    selected_theta = 0.0
    selected_stats = base
    selected_corr = tft_corr
    reason = "tft_standalone_preferred"

    if improved:
        selected_theta = float(best_w_theta)
        selected_stats = best_stats
        selected_corr = float(best_corr)
        if theta_has_edge and w_floor > selected_theta:
            blended_floor = (1.0 - w_floor) * p_tft + w_floor * p_theta
            floor_pos_rate = float((blended_floor > 0.0).mean())
            floor_corr = _safe_corr(y, blended_floor)
            floor_ok = not (balanced_actual and (floor_pos_rate > 0.75 or floor_pos_rate < 0.25))
            if (
                floor_corr < tft_corr - float(max_corr_degradation)
                or abs(floor_pos_rate - actual_pos_rate) > tft_pos_gap + 0.04
                or abs(floor_pos_rate - 0.50) > tft_center_skew + 0.02
            ):
                floor_ok = False
            if floor_ok:
                floor_stats = _blend_validation_score(y, blended_floor, horizon=horizon)
                floor_pareto_degraded = bool(
                    floor_stats["mae_vs_naive"] > base["mae_vs_naive"] + 1e-4
                    and floor_stats["da"] < base["da"] - 1e-4
                )
                if (
                    not floor_pareto_degraded
                    and floor_stats["da"] >= base["da"] - 0.015
                    and floor_stats["mae_vs_naive"] <= base["mae_vs_naive"] - 0.002
                    and floor_stats["score"] <= base["score"] - float(min_improvement)
                    and floor_stats["mae_vs_naive"] <= base["mae_vs_naive"] + float(max_mae_degradation)
                    and floor_stats["score"] <= best_stats["score"] + 0.01
                ):
                    selected_theta = float(w_floor)
                    selected_stats = floor_stats
                    selected_corr = float(floor_corr)
        enabled = True
        reason = "validation_skill_improved"

    selected_tft = float(round(1.0 - selected_theta, 4))

    return {
        "enabled": enabled,
        "fit_split": "validation",
        "prior_feature": "HG=F_theta_5d_prior",
        "w_tft": selected_tft,
        "w_theta": float(selected_theta),
        "sample_count": int(len(y)),
        "val_tft_score": round(base["score"], 6),
        "val_hybrid_score": round(selected_stats["score"], 6),
        "val_tft_da": round(base["da"], 4),
        "val_hybrid_da": round(selected_stats["da"], 4),
        "val_tft_sharpe_hac": round(base["sharpe_hac"], 4),
        "val_hybrid_sharpe_hac": round(selected_stats["sharpe_hac"], 4),
        "val_tft_mae_vs_naive": round(base["mae_vs_naive"], 4),
        "val_hybrid_mae_vs_naive": round(selected_stats["mae_vs_naive"], 4),
        "val_tft_corr": round(tft_corr, 4),
        "val_theta_corr": round(theta_corr, 4),
        "val_hybrid_corr": round(selected_corr, 4),
        "val_theta_da": round(theta_base["da"], 4),
        "val_theta_sharpe_hac": round(theta_base["sharpe_hac"], 4),
        "val_theta_mae_vs_naive": round(theta_base["mae_vs_naive"], 4),
        "reason": reason,
    }


def apply_theta_hybrid_shift_to_path(
    pred_path_np: np.ndarray,
    theta_weekly_pred: np.ndarray | float,
    *,
    hybrid_blend: Optional[dict],
    quantiles: Sequence[float] = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98),
    horizon: int = 5,
    already_ordered: bool = False,
) -> np.ndarray:
    """Shift forecast median (or all ordered quantile channels) to match the hybrid blend.

    When ``already_ordered=True``, shifts every quantile channel by the exact
    per-day delta so ordered daily/weekly spreads and strict monotonicity are
    preserved without needing an extra ``monotonic_quantiles_np`` pass. When
    ``already_ordered=False``, shifts only raw median logits prior to
    ``monotonic_quantiles_np``.
    """
    out = np.asarray(pred_path_np, dtype=np.float64).copy()
    if not hybrid_blend or not hybrid_blend.get("enabled"):
        return out

    w_theta = float(hybrid_blend.get("w_theta", 0.0) or 0.0)
    if not np.isfinite(w_theta):
        return out
    combine_mode = str(hybrid_blend.get("combine_mode", "convex") or "convex")

    tft_train_mean = float(hybrid_blend.get("tft_train_mean", 0.0) or 0.0)
    if not np.isfinite(tft_train_mean):
        tft_train_mean = 0.0
    tft_scale = float(hybrid_blend.get("tft_scale", 1.0) or 1.0)
    if not np.isfinite(tft_scale) or tft_scale <= 0.0:
        tft_scale = 1.0

    squeezed = out.ndim == 2
    if squeezed:
        out = out[None, ...]
    if out.ndim != 3 or out.shape[1] < 1:
        return out[0] if squeezed else out

    h = min(int(horizon), out.shape[1])
    median_idx = list(quantiles).index(0.50) if 0.50 in quantiles else len(quantiles) // 2

    theta_arr = np.asarray(theta_weekly_pred, dtype=np.float64)
    if theta_arr.ndim == 0:
        theta_arr = np.full(out.shape[0], float(theta_arr), dtype=np.float64)
    else:
        theta_arr = theta_arr.reshape(-1)
    if len(theta_arr) != out.shape[0]:
        raise ValueError(
            f"theta_weekly_pred length {len(theta_arr)} != batch size {out.shape[0]}"
        )

    if combine_mode == "orthogonal_additive":
        w_prior = float(np.clip(hybrid_blend.get("w_prior", w_theta) or 0.0, 0.0, 1.25))
        w_tft = float(np.clip(hybrid_blend.get("w_tft", 0.50) or 0.0, 0.0, 1.25))
        if w_prior <= 0.0:
            return out[0] if squeezed else out
    else:
        if w_theta <= 0.0:
            return out[0] if squeezed else out
        w_prior = float(np.clip(w_theta, 0.0, 1.0))
        w_tft = 1.0 - w_prior

    valid = np.isfinite(theta_arr)
    if valid.any():
        tft_med = out[:, :h, median_idx].sum(axis=1)
        tft_adj = (tft_med - tft_train_mean) * tft_scale
        blended = np.where(valid, w_tft * tft_adj + w_prior * theta_arr, tft_med)
        delta_per_day = (blended - tft_med) / float(max(h, 1))
        if already_ordered:
            out[:, :h, :] = out[:, :h, :] + delta_per_day[:, None, None]
        else:
            out[:, :h, median_idx] = out[:, :h, median_idx] + delta_per_day[:, None]

    return out[0] if squeezed else out


CORE_LINEAR_PRIOR_FEATURES: tuple[str, ...] = (
    "HG=F_macro_equity_lead_1d",
    "HG=F_miner_copper_lead_5d",
    "HG=F_fx_copper_val_20d",
    "HG=F_signed_vol_ratio",
    "HG=F_clv_1d",
    "HG=F_metal_pl_spread_10d",
)

CORE_LINEAR_PRIOR_SIGNS: dict[str, int] = {
    "HG=F_macro_equity_lead_1d": 1,
    "HG=F_miner_copper_lead_5d": 1,
    "HG=F_fx_copper_val_20d": 1,
    "HG=F_signed_vol_ratio": 1,
    "HG=F_clv_1d": -1,
    "HG=F_metal_pl_spread_10d": 1,
}

LEGACY_CORE_LINEAR_PRIOR_FEATURES: tuple[str, ...] = (
    "HG=F_ret5",
    "HG=F_close_sma_20_ratio",
    "HG=F_signed_vol_ratio",
    "macro_fair_value_zscore",
)

HIGH_VOL_LINEAR_PRIOR_FEATURES: tuple[str, ...] = (
    "HG=F_macro_equity_lead_1d",
    "HG=F_fx_copper_val_20d",
    "HG=F_signed_vol_ratio",
    "HG=F_clv_1d",
    "HG=F_close_sma_20_ratio",
    "HG=F_ret5",
)

HIGH_VOL_LINEAR_PRIOR_SIGNS: dict[str, int] = {
    "HG=F_macro_equity_lead_1d": 1,
    "HG=F_fx_copper_val_20d": 1,
    "HG=F_signed_vol_ratio": 1,
    "HG=F_clv_1d": -1,
    "HG=F_close_sma_20_ratio": -1,
    "HG=F_ret5": -1,
}

VOL_REGIME_FEATURE: str = "realized_vol_20d"


def _sigmoid_np(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -20.0, 20.0)))


def _solve_sign_constrained_ridge(
    Xs: np.ndarray,
    yc: np.ndarray,
    alpha: float,
    signs: Optional[Sequence[int]] = None,
) -> np.ndarray:
    """Solve convex zero-intercept Ridge min 0.5||Xs w - yc||^2 + 0.5*alpha||w||^2 s.t. w_j*s_j >= 0."""
    p = Xs.shape[1]
    gram = Xs.T @ Xs + float(alpha) * np.eye(p, dtype=np.float64)
    rhs = Xs.T @ yc
    try:
        w = np.linalg.solve(gram, rhs)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(gram, rhs, rcond=None)[0]

    if signs is None or not any(int(s) != 0 for s in signs):
        return w

    sign_arr = [int(s) for s in signs]
    for j, s in enumerate(sign_arr):
        if s > 0 and w[j] < 0.0:
            w[j] = 0.0
        elif s < 0 and w[j] > 0.0:
            w[j] = 0.0

    for _ in range(60):
        max_diff = 0.0
        for j in range(p):
            diag = float(gram[j, j])
            if diag <= 1e-12:
                continue
            r_j = float(rhs[j] - (gram[j] @ w - diag * w[j]))
            new_wj = r_j / diag
            s = sign_arr[j]
            if s > 0 and new_wj < 0.0:
                new_wj = 0.0
            elif s < 0 and new_wj > 0.0:
                new_wj = 0.0
            diff = abs(new_wj - float(w[j]))
            if diff > max_diff:
                max_diff = diff
            w[j] = new_wj
        if max_diff < 1e-11:
            break
    return w


def _resolve_feature_column(df: pd.DataFrame, feature_name: str) -> Optional[str]:
    candidates = (
        str(feature_name),
        str(feature_name).replace(".", "_").replace("-", "_"),
        str(feature_name).replace(".", "_").replace("-", "_").replace("=", "_"),
    )
    for col in candidates:
        if col in df.columns:
            return col
    return None


def fit_causal_linear_prior(
    master_df: pd.DataFrame,
    *,
    train_end_pos: int,
    target_col: str = "target_5d_log_return",
    horizon: int = 5,
    feature_cols: Sequence[str] = CORE_LINEAR_PRIOR_FEATURES,
    ridge_alpha: float = 45.0,
    min_samples: int = 120,
    sign_constraints: Optional[Mapping[str, int]] = None,
    enable_vol_regime: bool = True,
    vol_regime_temp_mult: float = 0.45,
    low_vol_alpha: float = 60.0,
    high_vol_alpha: float = 80.0,
) -> dict:
    """Fit a pure-JSON zero-intercept causal Ridge prior strictly on training rows.

    Uses only ``master_df.iloc[:train_end_pos - horizon]`` so neither validation
    nor test targets/features influence scaling or weights. Enforces economic
    sign constraints via exact convex coordinate descent for the default
    structural copper feature set.
    """
    fit_end = max(0, min(int(train_end_pos), len(master_df)) - max(int(horizon), 0))
    if fit_end < int(min_samples) or target_col not in master_df.columns:
        return {
            "enabled": False,
            "reason": f"insufficient_samples:{fit_end}",
        }

    is_default_core = tuple(feature_cols) == CORE_LINEAR_PRIOR_FEATURES
    active_signs_map: Mapping[str, int] = (
        sign_constraints
        if sign_constraints is not None
        else (CORE_LINEAR_PRIOR_SIGNS if is_default_core else {})
    )

    sub_df = master_df.iloc[:fit_end]
    resolved_names: list[str] = []
    resolved_cols: list[str] = []

    def _try_add(feat_name: str) -> None:
        col = _resolve_feature_column(master_df, str(feat_name))
        if col is None or col in resolved_cols:
            return
        ser = pd.to_numeric(sub_df[col], errors="coerce").dropna()
        if ser.empty or float(ser.std()) <= 1e-8:
            return
        resolved_names.append(str(feat_name))
        resolved_cols.append(col)

    for feat in feature_cols:
        _try_add(str(feat))

    if is_default_core and len(resolved_cols) < 3:
        for legacy_feat in LEGACY_CORE_LINEAR_PRIOR_FEATURES:
            if len(resolved_cols) >= 4:
                break
            _try_add(str(legacy_feat))

    if len(resolved_cols) < 2:
        return {
            "enabled": False,
            "reason": "missing_features",
        }

    X_raw = sub_df[resolved_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y_raw = pd.to_numeric(sub_df[target_col], errors="coerce").to_numpy(dtype=np.float64)
    valid = np.isfinite(y_raw) & np.isfinite(X_raw).all(axis=1)
    n_valid = int(valid.sum())
    if n_valid < int(min_samples):
        return {
            "enabled": False,
            "reason": f"insufficient_finite_samples:{n_valid}",
        }

    X = X_raw[valid]
    y = y_raw[valid]
    if float(np.std(y)) <= 1e-8:
        return {
            "enabled": False,
            "reason": "degenerate_target",
        }

    mean = np.mean(X, axis=0)
    scale = np.std(X, axis=0)
    keep_mask = np.isfinite(scale) & (scale > 1e-8)
    if int(keep_mask.sum()) < 2:
        return {
            "enabled": False,
            "reason": "degenerate_features",
        }
    if not bool(np.all(keep_mask)):
        keep_idx = np.where(keep_mask)[0]
        X = X[:, keep_idx]
        mean = mean[keep_idx]
        scale = scale[keep_idx]
        resolved_names = [resolved_names[i] for i in keep_idx]

    scale = np.maximum(scale, 1e-6)
    Xs = np.clip((X - mean) / scale, -4.0, 4.0)
    yc = y - float(np.mean(y))
    alpha = max(float(ridge_alpha), 1e-6)
    resolved_signs = [int(active_signs_map.get(name, 0)) for name in resolved_names]
    coef = _solve_sign_constrained_ridge(Xs, yc, alpha, resolved_signs)

    result: dict = {
        "enabled": True,
        "version": 1,
        "model_family": "causal_sign_guarded_ridge_v3",
        "features": resolved_names,
        "sign_constraints": resolved_signs,
        "scaler_mean": [float(v) for v in mean],
        "scaler_scale": [float(v) for v in scale],
        "coef": [float(v) for v in coef],
        "alpha": float(alpha),
        "n_train": n_valid,
    }

    if enable_vol_regime and is_default_core and sign_constraints is None:
        vol_col = _resolve_feature_column(master_df, VOL_REGIME_FEATURE)
        hi_names: list[str] = []
        hi_cols: list[str] = []
        for feat in HIGH_VOL_LINEAR_PRIOR_FEATURES:
            col = _resolve_feature_column(master_df, str(feat))
            if col is None or col in hi_cols:
                continue
            ser = pd.to_numeric(sub_df[col], errors="coerce").dropna()
            if ser.empty or float(ser.std()) <= 1e-8:
                continue
            hi_names.append(str(feat))
            hi_cols.append(col)

        if vol_col is not None and len(hi_cols) >= 4:
            rv_tr = (
                pd.to_numeric(sub_df[vol_col], errors="coerce")
                .ffill()
                .fillna(0.012)
                .clip(lower=1e-4)
                .to_numpy(dtype=np.float64)
            )
            y_all_tr = pd.to_numeric(sub_df[target_col], errors="coerce").to_numpy(dtype=np.float64)
            log_rv_tr = np.log(rv_tr)
            ok_rv = np.isfinite(y_all_tr) & np.isfinite(log_rv_tr)
            if int(ok_rv.sum()) >= 60:
                log_rv_median = float(np.median(log_rv_tr[ok_rv]))
                iqr = max(
                    float(
                        np.percentile(log_rv_tr[ok_rv], 75)
                        - np.percentile(log_rv_tr[ok_rv], 25)
                    ),
                    0.10,
                )
                log_rv_scale = max(iqr * float(vol_regime_temp_mult), 0.05)
                g_tr = _sigmoid_np((log_rv_tr - log_rv_median) / log_rv_scale)

                def _fit_weighted_branch(
                    branch_feats: list[str],
                    branch_cols: list[str],
                    signs_map: Mapping[str, int],
                    weights: np.ndarray,
                    branch_alpha: float,
                ) -> Optional[dict]:
                    Xb = (
                        sub_df[branch_cols]
                        .apply(pd.to_numeric, errors="coerce")
                        .to_numpy(dtype=np.float64)
                    )
                    mask = (
                        np.isfinite(y_all_tr)
                        & np.isfinite(Xb).all(axis=1)
                        & np.isfinite(weights)
                        & (weights > 1e-6)
                    )
                    if int(mask.sum()) < 60:
                        return None
                    Xv = Xb[mask]
                    yv = y_all_tr[mask]
                    wv = weights[mask]
                    eff_n = float(np.sum(wv))
                    if eff_n < 40.0 or float(np.std(yv)) <= 1e-8:
                        return None
                    mu = np.average(Xv, axis=0, weights=wv)
                    sd = np.maximum(
                        np.sqrt(np.average((Xv - mu) ** 2, axis=0, weights=wv)),
                        1e-6,
                    )
                    Xs_b = np.clip((Xv - mu) / sd, -4.0, 4.0)
                    yc_b = yv - float(np.average(yv, weights=wv))
                    sw = np.sqrt(np.maximum(wv, 1e-6))
                    branch_signs = [int(signs_map.get(name, 0)) for name in branch_feats]
                    coef_b = _solve_sign_constrained_ridge(
                        Xs_b * sw[:, None],
                        yc_b * sw,
                        max(float(branch_alpha), 1e-6),
                        branch_signs,
                    )
                    return {
                        "features": list(branch_feats),
                        "sign_constraints": branch_signs,
                        "scaler_mean": [float(v) for v in mu],
                        "scaler_scale": [float(v) for v in sd],
                        "coef": [float(v) for v in coef_b],
                        "alpha": float(branch_alpha),
                        "eff_n": round(eff_n, 2),
                    }

                low_cols = [_resolve_feature_column(master_df, n) for n in resolved_names]
                if all(c is not None for c in low_cols):
                    low_branch = _fit_weighted_branch(
                        resolved_names,
                        [str(c) for c in low_cols],
                        active_signs_map,
                        1.0 - g_tr,
                        low_vol_alpha,
                    )
                    high_branch = _fit_weighted_branch(
                        hi_names,
                        hi_cols,
                        HIGH_VOL_LINEAR_PRIOR_SIGNS,
                        g_tr,
                        high_vol_alpha,
                    )
                    if low_branch is not None and high_branch is not None:
                        result["vol_regime"] = {
                            "enabled": True,
                            "vol_feature": VOL_REGIME_FEATURE,
                            "log_rv_median": log_rv_median,
                            "log_rv_scale": log_rv_scale,
                            "low": low_branch,
                            "high": high_branch,
                        }

    return result


def _eval_linear_branch(
    df: pd.DataFrame,
    idx: np.ndarray,
    branch: Mapping[str, Any],
) -> Optional[np.ndarray]:
    b_feats = list(branch.get("features") or [])
    b_coef = np.asarray(branch.get("coef") or [], dtype=np.float64)
    b_mean = np.asarray(branch.get("scaler_mean") or [], dtype=np.float64)
    b_scale = np.asarray(branch.get("scaler_scale") or [], dtype=np.float64)
    if (
        not b_feats
        or len(b_coef) != len(b_feats)
        or len(b_mean) != len(b_feats)
        or len(b_scale) != len(b_feats)
    ):
        return None
    b_cols: list[str] = []
    for feat in b_feats:
        col = _resolve_feature_column(df, str(feat))
        if col is None:
            return None
        b_cols.append(col)
    Xb = df[b_cols].iloc[idx].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    Xbs = np.clip(
        (Xb - b_mean.reshape(1, -1)) / np.maximum(b_scale.reshape(1, -1), 1e-6),
        -4.0,
        4.0,
    )
    Xbs = np.where(np.isfinite(Xbs), Xbs, 0.0)
    return (Xbs @ b_coef).astype(np.float64)


def predict_causal_linear_prior_details(
    df: pd.DataFrame,
    origin_pos: np.ndarray | Sequence[int],
    linear_prior_params: Optional[dict],
) -> Optional[dict[str, Any]]:
    """Evaluate a fitted pure-JSON causal Ridge prior with vol-regime branch telemetry (fail-open)."""
    if not isinstance(linear_prior_params, dict) or not linear_prior_params.get("enabled"):
        return None
    features = list(linear_prior_params.get("features") or [])
    coef = np.asarray(linear_prior_params.get("coef") or [], dtype=np.float64)
    mean = np.asarray(linear_prior_params.get("scaler_mean") or [], dtype=np.float64)
    scale = np.asarray(linear_prior_params.get("scaler_scale") or [], dtype=np.float64)
    if (
        not features
        or len(coef) != len(features)
        or len(mean) != len(features)
        or len(scale) != len(features)
    ):
        return None

    resolved_cols: list[str] = []
    for feat in features:
        col = _resolve_feature_column(df, str(feat))
        if col is None:
            return None
        resolved_cols.append(col)

    idx = np.asarray(origin_pos, dtype=int).reshape(-1)
    if len(idx) == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return {
            "blended": empty_f,
            "vol_regime_enabled": False,
        }
    if int(idx.min()) < 0 or int(idx.max()) >= len(df):
        return None

    vr = linear_prior_params.get("vol_regime")
    if isinstance(vr, dict) and vr.get("enabled"):
        vol_col = _resolve_feature_column(df, str(vr.get("vol_feature", VOL_REGIME_FEATURE)))
        low_b = vr.get("low")
        high_b = vr.get("high")
        if vol_col is not None and isinstance(low_b, dict) and isinstance(high_b, dict):
            p_lo = _eval_linear_branch(df, idx, low_b)
            p_hi = _eval_linear_branch(df, idx, high_b)
            if p_lo is not None and p_hi is not None:
                med = float(vr["log_rv_median"])
                sc = max(float(vr["log_rv_scale"]), 1e-4)
                rv_vals = pd.to_numeric(df[vol_col].iloc[idx], errors="coerce").to_numpy(dtype=np.float64)
                rv_vals = np.where(np.isfinite(rv_vals) & (rv_vals > 0.0), rv_vals, math.exp(med))
                rv_vals = np.maximum(rv_vals, 1e-4)
                g = _sigmoid_np((np.log(rv_vals) - med) / sc)
                return {
                    "blended": ((1.0 - g) * p_lo + g * p_hi).astype(np.float64),
                    "vol_regime_enabled": True,
                    "gate_high_vol": g.astype(np.float64),
                    "low_vol_return": p_lo.astype(np.float64),
                    "high_vol_return": p_hi.astype(np.float64),
                    "low_vol_features": list(low_b.get("features") or []),
                    "high_vol_features": list(high_b.get("features") or []),
                }

    X = df[resolved_cols].iloc[idx].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    Xs = np.clip((X - mean.reshape(1, -1)) / np.maximum(scale.reshape(1, -1), 1e-6), -4.0, 4.0)
    Xs = np.where(np.isfinite(Xs), Xs, 0.0)
    return {
        "blended": (Xs @ coef).astype(np.float64),
        "vol_regime_enabled": False,
    }


def predict_causal_linear_prior(
    df: pd.DataFrame,
    origin_pos: np.ndarray | Sequence[int],
    linear_prior_params: Optional[dict],
) -> Optional[np.ndarray]:
    """Evaluate a fitted pure-JSON causal Ridge prior at ``origin_pos`` (fail-open)."""
    details = predict_causal_linear_prior_details(df, origin_pos, linear_prior_params)
    if details is None:
        return None
    return details["blended"]


def resolve_hybrid_prior_values(
    df: pd.DataFrame,
    origin_pos: np.ndarray | Sequence[int],
    hybrid_blend: Optional[dict],
) -> Optional[np.ndarray]:
    """Resolve prior predictions at ``origin_pos`` for linear Ridge or legacy Theta checkpoints."""
    if not isinstance(hybrid_blend, dict) or not hybrid_blend.get("enabled"):
        return None
    if hybrid_blend.get("prior_type") == "causal_linear_ridge":
        return predict_causal_linear_prior(df, origin_pos, hybrid_blend.get("linear_prior"))

    prior_feat = str(hybrid_blend.get("prior_feature", "HG=F_theta_5d_prior"))
    col = _resolve_feature_column(df, prior_feat)
    if col is None:
        return None
    idx = np.asarray(origin_pos, dtype=int).reshape(-1)
    if len(idx) == 0 or int(idx.min()) < 0 or int(idx.max()) >= len(df):
        return None
    return pd.to_numeric(df[col].iloc[idx], errors="coerce").to_numpy(dtype=np.float64)


def fit_linear_hybrid_blend(
    val_actual_weekly: np.ndarray,
    val_tft_weekly_median: np.ndarray,
    val_linear_pred: np.ndarray,
    *,
    linear_prior_params: dict,
    tft_train_mean: float = 0.0,
    horizon: int = 5,
    min_tft_weight: float = 0.15,
    max_prior_weight: float = 0.85,
    min_prior_weight: float = 0.50,
    min_prior_corr: float = -0.10,
    max_prior_mae_vs_naive: float = 1.08,
    min_prior_da: float = 0.40,
    max_mae_degradation: float = 0.045,
    max_da_degradation: float = 0.05,
    combine_mode: str = "orthogonal_additive",
) -> dict:
    """Fit a Wide-&-Deep blend on validation only.

    - ``"orthogonal_additive"`` (default): combines centered/scaled TFT with
      causal structural Ridge cleanly as ``w_tft * (TFT - train_mean) * scale + w_prior * LinearPrior``
      without simplex double-shrinkage or brittle 30-week validation kill-switches.
    - ``"convex"``: legacy convex ``(1 - w_p) * TFT_adj + w_p * LinearPrior``.
    """
    mode = "convex" if combine_mode == "convex" else "orthogonal_additive"
    y = np.asarray(val_actual_weekly, dtype=np.float64)
    p_tft = np.asarray(val_tft_weekly_median, dtype=np.float64)
    p_lin = np.asarray(val_linear_pred, dtype=np.float64)
    n = min(len(y), len(p_tft), len(p_lin))
    y, p_tft, p_lin = y[:n], p_tft[:n], p_lin[:n]
    valid = np.isfinite(y) & np.isfinite(p_tft) & np.isfinite(p_lin)
    y, p_tft, p_lin = y[valid], p_tft[valid], p_lin[valid]

    if len(y) < 20 or float(np.std(y)) <= 1e-8 or float(np.std(p_lin)) <= 1e-8:
        return {
            "enabled": False,
            "fit_split": "validation",
            "combine_mode": mode,
            "prior_type": "causal_linear_ridge",
            "prior_feature": "causal_core6_structural_ridge_5d",
            "w_tft": 1.0,
            "w_theta": 0.0,
            "w_prior": 0.0,
            "tft_train_mean": 0.0,
            "tft_scale": 1.0,
            "sample_count": int(len(y)),
            "reason": "insufficient_validation_signal",
        }

    tft_tr_mu = float(tft_train_mean) if np.isfinite(float(tft_train_mean)) else 0.0
    p_tft_centered = p_tft - tft_tr_mu
    tft_std = float(np.std(p_tft_centered))
    prior_std = float(np.std(p_lin))
    if mode == "orthogonal_additive":
        tft_scale = (
            1.0
            if (tft_std <= 1e-8 or tft_std <= 1.5 * prior_std)
            else float(np.clip((1.5 * prior_std) / max(tft_std, 1e-8), 0.25, 1.0))
        )
    else:
        tft_scale = float(np.clip(prior_std / max(tft_std, 1e-8), 0.25, 1.0)) if tft_std > 1e-8 else 1.0
    p_tft_adj = p_tft_centered * tft_scale

    base = _blend_validation_score(y, p_tft, horizon=horizon)
    prior_base = _blend_validation_score(y, p_lin, horizon=horizon)
    tft_corr = _safe_corr(y, p_tft)
    prior_corr = _safe_corr(y, p_lin)
    prior_pos_rate = float((p_lin > 0.0).mean())
    tft_pos_rate = float((p_tft > 0.0).mean())

    prior_gate_ok = (
        bool(
            prior_corr >= float(min_prior_corr)
            and prior_base["mae_vs_naive"] <= float(max_prior_mae_vs_naive)
            and prior_base["da"] >= float(min_prior_da)
            and 0.15 <= prior_pos_rate <= 0.85
        )
        if mode == "orthogonal_additive"
        else bool(
            prior_corr >= float(min_prior_corr)
            and prior_base["mae_vs_naive"] <= float(max_prior_mae_vs_naive)
            and prior_base["da"] >= float(min_prior_da)
            and 0.25 <= prior_pos_rate <= 0.75
        )
    )

    best_w_prior = 0.0
    best_w_tft = 1.0
    best_stats = base
    best_corr = tft_corr
    best_pos = tft_pos_rate
    best_reg = (
        0.55 * float(base["mae_vs_naive"])
        - 0.35 * (float(base["da"]) - 0.50)
        - 0.25 * float(np.clip(tft_corr, -0.5, 0.5))
        + 0.35 * abs(tft_pos_rate - 0.50)
    )
    anchor_used = False
    light_used = False

    if prior_gate_ok and mode == "orthogonal_additive":
        orth_pairs = (
            (0.55, 1.10),
            (0.60, 1.15),
            (0.60, 1.20),
            (0.65, 1.15),
            (0.50, 1.15),
        )
        found = False
        for w_t, w_p in orth_pairs:
            blended = float(w_t) * p_tft_adj + float(w_p) * p_lin
            blended_pos = float((blended > 0.0).mean())
            blended_corr = _safe_corr(y, blended)
            stats = _blend_validation_score(y, blended, horizon=horizon)
            if not (0.20 <= blended_pos <= 0.80):
                continue
            if stats["mae_vs_naive"] > max(1.025, base["mae_vs_naive"] + float(max_mae_degradation)):
                continue
            if stats["da"] < max(0.45, base["da"] - float(max_da_degradation)):
                continue
            reg_score = (
                0.55 * float(stats["mae_vs_naive"])
                - 0.35 * (float(stats["da"]) - 0.50)
                - 0.25 * float(np.clip(blended_corr, -0.5, 0.5))
                + 0.35 * abs(blended_pos - 0.50)
            )
            if (not found) or (reg_score < best_reg):
                found = True
                best_w_tft = float(w_t)
                best_w_prior = float(w_p)
                best_stats = stats
                best_corr = float(blended_corr)
                best_pos = float(blended_pos)
                best_reg = reg_score
        if not found:
            tft_reg = (
                0.55 * float(base["mae_vs_naive"])
                - 0.35 * (float(base["da"]) - 0.50)
                - 0.25 * float(np.clip(tft_corr, -0.5, 0.5))
                + 0.35 * abs(tft_pos_rate - 0.50)
            )
            light_pairs = (
                (0.85, 0.35),
                (0.90, 0.25),
                (0.75, 0.55),
            )
            for w_t, w_p in light_pairs:
                blended = float(w_t) * p_tft_adj + float(w_p) * p_lin
                blended_pos = float((blended > 0.0).mean())
                blended_corr = _safe_corr(y, blended)
                stats = _blend_validation_score(y, blended, horizon=horizon)
                if not (0.20 <= blended_pos <= 0.80):
                    continue
                if stats["mae_vs_naive"] > max(1.025, base["mae_vs_naive"] + float(max_mae_degradation)):
                    continue
                if stats["da"] < max(0.45, base["da"] - float(max_da_degradation)):
                    continue
                reg_score = (
                    0.55 * float(stats["mae_vs_naive"])
                    - 0.35 * (float(stats["da"]) - 0.50)
                    - 0.25 * float(np.clip(blended_corr, -0.5, 0.5))
                    + 0.35 * abs(blended_pos - 0.50)
                )
                if reg_score > tft_reg + 0.03:
                    continue
                if (not found) or (reg_score < best_reg):
                    found = True
                    light_used = True
                    best_w_tft = float(w_t)
                    best_w_prior = float(w_p)
                    best_stats = stats
                    best_corr = float(blended_corr)
                    best_pos = float(blended_pos)
                    best_reg = reg_score
        if not found:
            w_t_fb, w_p_fb = 0.60, 1.15
            blended_fb = w_t_fb * p_tft_adj + w_p_fb * p_lin
            pos_fb = float((blended_fb > 0.0).mean())
            stats_fb = _blend_validation_score(y, blended_fb, horizon=horizon)
            if (
                base["da"] < 0.54
                and stats_fb["da"] >= base["da"] - 0.03
                and stats_fb["mae_vs_naive"] <= 1.06
                and 0.18 <= pos_fb <= 0.82
            ):
                anchor_used = True
                best_w_tft = w_t_fb
                best_w_prior = w_p_fb
                best_stats = stats_fb
                best_corr = float(_safe_corr(y, blended_fb))
                best_pos = pos_fb
    elif prior_gate_ok:
        upper_p = min(float(max_prior_weight), 1.0 - max(0.0, float(min_tft_weight)))
        lower_p = max(0.0, float(min_prior_weight))
        if (
            prior_base["mae_vs_naive"] < base["mae_vs_naive"] - 0.003
            and prior_base["da"] > base["da"] + 0.02
        ):
            lower_p = max(lower_p, min(0.75, upper_p))
        grid = [
            round(float(w), 2)
            for w in (0.50, 0.60, 0.70, 0.75, 0.80, 0.85)
            if lower_p - 1e-9 <= w <= upper_p + 1e-9
        ]
        found = False
        for w_p in grid:
            blended = (1.0 - w_p) * p_tft_adj + w_p * p_lin
            blended_pos = float((blended > 0.0).mean())
            blended_corr = _safe_corr(y, blended)
            stats = _blend_validation_score(y, blended, horizon=horizon)
            if not (0.25 <= blended_pos <= 0.75):
                continue
            if blended_corr < float(min_prior_corr):
                continue
            if stats["mae_vs_naive"] > max(1.005, base["mae_vs_naive"] + float(max_mae_degradation)):
                continue
            if stats["da"] < max(0.50, base["da"] - float(max_da_degradation)):
                continue
            reg_score = (
                0.55 * float(stats["mae_vs_naive"])
                - 0.35 * (float(stats["da"]) - 0.50)
                - 0.25 * float(np.clip(blended_corr, -0.5, 0.5))
                + 0.35 * abs(blended_pos - 0.50)
                - 0.03 * float(w_p)
            )
            if (not found) or (reg_score < best_reg):
                found = True
                best_w_prior = float(w_p)
                best_w_tft = float(round(1.0 - best_w_prior, 4))
                best_stats = stats
                best_corr = float(blended_corr)
                best_pos = float(blended_pos)
                best_reg = reg_score

    enabled = bool(best_w_prior > 0.0)
    selected_tft = float(round(best_w_tft if enabled else 1.0, 4))
    reason = (
        "orthogonal_light_prior_stabilizer"
        if (enabled and light_used)
        else (
            "orthogonal_anchor_fallback"
            if (enabled and anchor_used)
            else (
                "orthogonal_additive_enabled"
                if (enabled and mode == "orthogonal_additive")
                else (
                    "tft_standalone_strong_on_validation"
                    if (prior_gate_ok and mode == "orthogonal_additive" and not enabled)
                    else ("causal_linear_stabilizer_enabled" if enabled else "prior_validation_gate_not_met")
                )
            )
        )
    )
    return {
        "enabled": enabled,
        "fit_split": "validation",
        "combine_mode": mode,
        "prior_type": "causal_linear_ridge",
        "prior_feature": "causal_core6_structural_ridge_5d",
        "w_tft": selected_tft,
        "w_theta": float(round(best_w_prior, 4)),
        "w_prior": float(round(best_w_prior, 4)),
        "tft_train_mean": round(tft_tr_mu, 6) if enabled else 0.0,
        "tft_scale": round(tft_scale, 4) if enabled else 1.0,
        "linear_prior": dict(linear_prior_params) if enabled else None,
        "sample_count": int(len(y)),
        "val_tft_score": round(base["score"], 6),
        "val_hybrid_score": round(best_stats["score"], 6),
        "val_tft_da": round(base["da"], 4),
        "val_hybrid_da": round(best_stats["da"], 4),
        "val_tft_sharpe_hac": round(base["sharpe_hac"], 4),
        "val_hybrid_sharpe_hac": round(best_stats["sharpe_hac"], 4),
        "val_tft_mae_vs_naive": round(base["mae_vs_naive"], 4),
        "val_hybrid_mae_vs_naive": round(best_stats["mae_vs_naive"], 4),
        "val_tft_corr": round(tft_corr, 4),
        "val_prior_corr": round(prior_corr, 4),
        "val_hybrid_corr": round(best_corr, 4),
        "val_prior_da": round(prior_base["da"], 4),
        "val_prior_sharpe_hac": round(prior_base["sharpe_hac"], 4),
        "val_prior_mae_vs_naive": round(prior_base["mae_vs_naive"], 4),
        "val_prior_pos_rate": round(prior_pos_rate, 4),
        "val_hybrid_pos_rate": round(best_pos, 4),
        "reason": reason,
    }
