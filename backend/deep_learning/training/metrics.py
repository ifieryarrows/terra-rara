"""
Financial evaluation metrics for TFT-ASRO.

These go beyond standard ML metrics (MAE/RMSE) to measure what actually
matters in a trading context:
- Risk-adjusted return (Sharpe, Sortino)
- Directional accuracy
- Tail-event capture rate
- Calibration of prediction intervals
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from app.accel import (
    fast_monotonic_quantiles_np,
    fast_quantile_crossing_rate,
    fast_quantile_median_sort_gap,
    fast_sharpe_ratio_hac,
    fast_softplus_np,
)
from deep_learning.calibration.conformal import apply_weekly_cqr
from deep_learning.models.monotonic_quantiles import (
    DEFAULT_MONOTONIC_GAP_SCALE,
    aggregate_weekly_quantiles_np,
    enforce_monotonic_quantiles,
)


DEFAULT_WEEKLY_INTERVAL_CONDITIONING_POWER = 0.35
WEEKLY_INTERVAL_CONDITIONING_POWER_CANDIDATES = (0.25, 0.35, 0.50, 0.75, 1.00)


def select_prediction_horizon(values: np.ndarray, horizon_idx: int = 0) -> np.ndarray:
    """
    Select one forecast horizon from a target/prediction matrix.

    TFT emits multi-horizon targets with shape ``(n_samples, prediction_length)``.
    Financial metrics used for promotion are T+1 metrics, so predictions from
    horizon 0 must be compared with actuals from horizon 0 only.
    """
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 0:
        return arr.reshape(1)
    if arr.ndim == 1:
        return arr
    if horizon_idx < 0 or horizon_idx >= arr.shape[1]:
        raise IndexError(f"horizon_idx={horizon_idx} outside prediction length {arr.shape[1]}")
    return arr[:, horizon_idx].reshape(-1)


def cumulative_horizon(values: np.ndarray, horizon: int = 5) -> np.ndarray:
    """Sum the first ``horizon`` daily log-return targets into a weekly target."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim == 1:
        return arr
    if arr.shape[1] < horizon:
        raise ValueError(f"Need at least {horizon} horizons, got {arr.shape[1]}")
    return arr[:, :horizon].sum(axis=1)


def cumulative_quantiles(pred: np.ndarray, horizon: int = 5) -> np.ndarray:
    """Aggregate daily quantile predictions to ``horizon``-day cumulative quantiles via RSS."""
    arr = np.asarray(pred, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected [n, horizon, q], got shape {arr.shape}")
    if arr.shape[1] < horizon:
        raise ValueError(f"Need at least {horizon} horizons, got {arr.shape[1]}")
    return aggregate_weekly_quantiles_np(arr[:, :horizon, :])


def monotonic_quantiles_np(
    pred: np.ndarray,
    median_idx: int | None = None,
) -> np.ndarray:
    """Apply the production monotonic quantile transform using Rust or C/NumPy kernels."""
    return fast_monotonic_quantiles_np(
        pred,
        median_idx=median_idx,
        min_gap=1e-5,
        gap_scale=DEFAULT_MONOTONIC_GAP_SCALE,
        init_bias=-3.0,
    )


def apply_weekly_median_cap_np(
    pred: np.ndarray,
    *,
    weekly_median_cap: float | None,
    quantiles: tuple[float, ...] = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98),
    horizon: int = 5,
    eps: float = 1e-12,
    already_ordered: bool = False,
) -> tuple[np.ndarray, dict[str, float]]:
    """
    Bound the cumulative q50 path without using validation/test targets.

    The cap itself must be resolved from training targets before this helper is
    called. When ``already_ordered`` is True, all quantile channels shift with
    the bounded median so quantile spread and monotonicity remain intact.
    """
    arr = np.array(pred, dtype=np.float64, copy=True)
    if arr.ndim != 3:
        raise ValueError(f"Expected quantile prediction tensor [n,horizon,q], got {arr.shape}")
    if arr.shape[1] < horizon:
        raise ValueError(f"Prediction horizon too short: {arr.shape[1]} < {horizon}")
    if arr.shape[2] != len(quantiles):
        raise ValueError(
            f"Quantile dim mismatch: prediction has {arr.shape[2]}, config has {len(quantiles)}"
        )

    median_idx = len(quantiles) // 2
    raw_weekly = arr[:, :horizon, median_idx].sum(axis=1)
    cap_value = 0.0 if weekly_median_cap is None else float(weekly_median_cap)
    applied = np.zeros_like(raw_weekly, dtype=bool)

    if cap_value > 0.0 and raw_weekly.size:
        raw_abs = np.abs(raw_weekly)
        scale = np.minimum(1.0, cap_value / np.maximum(raw_abs, eps))
        applied = raw_abs > cap_value + eps
        if already_ordered:
            old_med = arr[:, :, median_idx : median_idx + 1]
            new_med = old_med * scale.reshape(-1, 1, 1)
            arr = arr + (new_med - old_med)
        else:
            arr[:, :, median_idx] = arr[:, :, median_idx] * scale.reshape(-1, 1)

    bounded_weekly = arr[:, :horizon, median_idx].sum(axis=1)
    diagnostics = {
        "weekly_median_cap": cap_value,
        "weekly_median_bound_applied_rate": float(np.mean(applied)) if applied.size else 0.0,
        "weekly_raw_pred_min": float(np.min(raw_weekly)) if raw_weekly.size else 0.0,
        "weekly_raw_pred_max": float(np.max(raw_weekly)) if raw_weekly.size else 0.0,
        "weekly_raw_pred_mean_abs": float(np.mean(np.abs(raw_weekly))) if raw_weekly.size else 0.0,
        "weekly_raw_pred_abs_median": float(np.median(np.abs(raw_weekly))) if raw_weekly.size else 0.0,
        "weekly_bounded_pred_min": float(np.min(bounded_weekly)) if bounded_weekly.size else 0.0,
        "weekly_bounded_pred_max": float(np.max(bounded_weekly)) if bounded_weekly.size else 0.0,
        "weekly_bounded_pred_mean_abs": (
            float(np.mean(np.abs(bounded_weekly))) if bounded_weekly.size else 0.0
        ),
        "weekly_bounded_pred_abs_median": (
            float(np.median(np.abs(bounded_weekly))) if bounded_weekly.size else 0.0
        ),
    }
    return arr, diagnostics


def apply_weekly_interval_scale_np(
    pred: np.ndarray,
    scale: float,
    *,
    quantiles: tuple[float, ...] = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98),
    conditioning_values: np.ndarray | None = None,
    conditioning_reference: float | None = None,
    conditioning_power: float = DEFAULT_WEEKLY_INTERVAL_CONDITIONING_POWER,
    conditioning_min_factor: float = 0.5,
    conditioning_max_factor: float = 2.0,
    conditioning_min_scale: float = 0.20,
    conditioning_max_scale: float = 2.50,
) -> np.ndarray:
    """Shrink or expand quantile spreads around the median.

    The multiplier is fitted on the chronological validation split only.  A
    value of one leaves the model output unchanged; the median path is kept
    exactly fixed so directional and magnitude metrics are not altered.  When
    ``conditioning_values`` are supplied, each forecast receives a bounded
    multiplier proportional to its forecast-origin condition relative to the
    validation-derived reference.  This changes interval width only; it never
    changes the forecast median.
    """
    arr = np.asarray(pred, dtype=np.float64)
    if arr.ndim != 3:
        raise ValueError(f"Expected quantile prediction tensor [n,horizon,q], got {arr.shape}")
    if arr.shape[-1] != len(quantiles):
        raise ValueError(
            f"Quantile dim mismatch: prediction has {arr.shape[-1]}, config has {len(quantiles)}"
        )
    base_multiplier = float(scale)
    if not np.isfinite(base_multiplier) or base_multiplier <= 0.0:
        raise ValueError(f"Interval scale must be finite and positive, got {scale!r}")

    multiplier: float | np.ndarray = base_multiplier
    if conditioning_values is not None:
        values = np.asarray(conditioning_values, dtype=np.float64).reshape(-1)
        if len(values) != arr.shape[0]:
            raise ValueError(
                "Interval conditioning values must match prediction samples: "
                f"{len(values)} != {arr.shape[0]}"
            )
        if conditioning_reference is None:
            valid = values[np.isfinite(values) & (values > 1e-12)]
            if valid.size == 0:
                raise ValueError("Interval conditioning requires a positive finite reference")
            reference = float(np.median(valid))
        else:
            reference = float(conditioning_reference)
        if not np.isfinite(reference) or reference <= 1e-12:
            raise ValueError(
                "Interval conditioning reference must be finite and positive, "
                f"got {conditioning_reference!r}"
            )
        power = float(conditioning_power)
        min_factor = float(conditioning_min_factor)
        max_factor = float(conditioning_max_factor)
        min_scale = float(conditioning_min_scale)
        max_scale = float(conditioning_max_scale)
        if not np.isfinite(power):
            raise ValueError(f"Interval conditioning power must be finite, got {power!r}")
        if (
            not np.isfinite(min_factor)
            or not np.isfinite(max_factor)
            or min_factor <= 0.0
            or max_factor < min_factor
        ):
            raise ValueError("Interval conditioning factor bounds are invalid")
        if (
            not np.isfinite(min_scale)
            or not np.isfinite(max_scale)
            or min_scale <= 0.0
            or max_scale < min_scale
        ):
            raise ValueError("Interval conditioning scale bounds are invalid")
        valid = np.isfinite(values) & (values > 1e-12)
        ratio = np.ones_like(values, dtype=np.float64)
        ratio[valid] = values[valid] / reference
        factors = np.clip(ratio, min_factor, max_factor) ** power
        multiplier = np.clip(
            base_multiplier * factors,
            min_scale,
            max_scale,
        ).reshape(-1, 1, 1)
    median_idx = len(quantiles) // 2
    median = arr[..., median_idx : median_idx + 1]
    return median + multiplier * (arr - median)


def fit_weekly_interval_scale(
    y_actual_path: np.ndarray,
    y_pred_quantiles_path: np.ndarray,
    *,
    quantiles: tuple[float, ...] = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98),
    horizon: int = 5,
    weekly_median_cap: float | None = None,
    target_coverage: float = 0.80,
    conditioning_values: np.ndarray | None = None,
    conditioning_feature: str | None = None,
    conditioning_power: float | None = None,
    conditioning_min_factor: float = 0.5,
    conditioning_max_factor: float = 2.0,
    conditioning_min_scale: float = 0.20,
    conditioning_max_scale: float = 2.50,
) -> dict[str, float | int | str | bool | None]:
    """Fit validation-only weekly interval width calibration.

    The search is deterministic and uses no final-test labels.  It minimizes
    the proper validation interval score among candidates that remain within
    one empirical observation of nominal coverage.  The finite-sample floor
    avoids selecting an unnecessarily wide interval when the validation
    coverage grid cannot represent the target exactly, while retaining a
    pre-specified coverage safeguard.
    """
    pred = np.asarray(y_pred_quantiles_path, dtype=np.float64)
    actual = np.asarray(y_actual_path, dtype=np.float64)
    if pred.ndim != 3 or pred.shape[-1] != len(quantiles):
        raise ValueError("Expected [n,horizon,q] predictions matching quantiles")
    if pred.shape[1] < horizon:
        raise ValueError(f"Need at least {horizon} horizons, got {pred.shape[1]}")

    n = min(len(actual), len(pred))
    if n == 0:
        return {
            "fit_split": "validation",
            "sample_count": 0,
            "weekly_interval_scale": 1.0,
            "validation_pi80_coverage": 0.0,
            "target_pi80_coverage": float(target_coverage),
        }

    actual_weekly = cumulative_horizon(actual[:n], horizon=horizon)
    median_idx = len(quantiles) // 2
    condition_values = None
    condition_reference = None
    conditioning_enabled = bool(conditioning_feature and conditioning_values is not None)
    conditioning_reason = "disabled"
    if conditioning_enabled:
        condition_values = np.asarray(conditioning_values, dtype=np.float64).reshape(-1)
        if len(condition_values) < n:
            raise ValueError(
                "Interval conditioning values are shorter than validation predictions: "
                f"{len(condition_values)} < {n}"
            )
        condition_values = condition_values[:n]
        valid = condition_values[np.isfinite(condition_values) & (condition_values > 1e-12)]
        if valid.size == 0:
            conditioning_enabled = False
            conditioning_reason = "invalid_reference"
            condition_values = None
        else:
            condition_reference = float(np.median(valid))
            conditioning_reason = "enabled"

    if conditioning_power is None:
        power_candidates = (
            WEEKLY_INTERVAL_CONDITIONING_POWER_CANDIDATES
            if conditioning_enabled
            else (DEFAULT_WEEKLY_INTERVAL_CONDITIONING_POWER,)
        )
    else:
        selected_power = float(conditioning_power)
        if not np.isfinite(selected_power):
            raise ValueError(
                f"Interval conditioning power must be finite, got {conditioning_power!r}"
            )
        power_candidates = (selected_power,)

    # Mirror the production order exactly: interval scaling is applied to the
    # raw quantiles first, then the training-derived median cap, then the
    # monotonic transform. Fitting in a different order can select a scale
    # that does not reproduce the interval path used by the quality gate.
    # Allow widening (scale > 1.0) when validation coverage is below target,
    # not just shrinking when coverage is above target.  The upper bound of
    # 2.5 is capped to avoid overshooting the PI80 width-ratio gate (≤ 2.0
    # when coverage > 0.86).
    # Coverage is quantized in steps of 1/n.  Permit the lower adjacent
    # empirical point, but never a larger departure from nominal coverage;
    # within that pre-specified set, the proper interval score selects the
    # narrowest useful interval without consulting the held-out test split.
    coverage_floor = max(0.0, float(target_coverage) - (1.0 / float(n)))
    candidate_results: list[dict[str, float | str]] = []
    candidates = (
        np.linspace(0.20, 2.5, 231, dtype=np.float64)
        if conditioning_enabled
        else np.linspace(0.05, 2.5, 256, dtype=np.float64)
    )
    q10_idx = quantiles.index(0.10)
    q90_idx = quantiles.index(0.90)

    # Pre-compute constant components across the candidate grid:
    # 1) The capped median path never depends on interval scale or conditioning power.
    # 2) Only channels between q10..median and median..q90 contribute to PI80.
    pred_h = pred[:n, :horizon, :]
    raw_median = pred_h[..., median_idx : median_idx + 1]
    bounded_base, _ = apply_weekly_median_cap_np(
        pred_h,
        weekly_median_cap=weekly_median_cap,
        quantiles=quantiles,
        horizon=horizon,
    )
    weekly_base = bounded_base[:, :horizon, median_idx].sum(axis=1)  # (n,)

    active_idx = list(range(q10_idx, median_idx)) + list(range(median_idx + 1, q90_idx + 1))
    n_low = median_idx - q10_idx
    n_high = q90_idx - median_idx
    centered_active = pred_h[..., active_idx] - raw_median  # (n, horizon, n_active)
    offset_active = raw_median + (-3.0)  # (n, horizon, 1)
    min_gap = 1e-5
    gap_scale = DEFAULT_MONOTONIC_GAP_SCALE
    base_gap_low = float(horizon * n_low) * min_gap
    base_gap_high = float(horizon * n_high) * min_gap

    if conditioning_enabled and condition_values is not None and condition_reference is not None:
        valid_cond = np.isfinite(condition_values) & (condition_values > 1e-12)
        ratio_cond = np.ones_like(condition_values, dtype=np.float64)
        ratio_cond[valid_cond] = condition_values[valid_cond] / float(condition_reference)
        clipped_ratio_cond = np.clip(
            ratio_cond,
            float(conditioning_min_factor),
            float(conditioning_max_factor),
        )
    else:
        clipped_ratio_cond = None

    for power in power_candidates:
        if clipped_ratio_cond is not None:
            factors = clipped_ratio_cond ** float(power)
            mult = np.clip(
                candidates[:, None] * factors[None, :],
                float(conditioning_min_scale),
                float(conditioning_max_scale),
            )[:, :, None, None]
        else:
            mult = candidates[:, None, None, None]

        x = offset_active[None, ...] + mult * centered_active[None, ...]
        sp = fast_softplus_np(x)
        day_low = float(n_low) * min_gap + gap_scale * sp[:, :, :, :n_low].sum(axis=3)
        day_high = float(n_high) * min_gap + gap_scale * sp[:, :, :, n_low:].sum(axis=3)
        low_offset = np.sqrt(np.sum(day_low * day_low, axis=2))
        high_offset = np.sqrt(np.sum(day_high * day_high, axis=2))

        lo = weekly_base[None, :] - low_offset
        hi = weekly_base[None, :] + high_offset
        y_row = actual_weekly[None, :]
        inv_alpha_2 = 2.0 / 0.20

        coverages = ((y_row >= lo) & (y_row <= hi)).mean(axis=1)
        width = hi - lo
        below = np.maximum(lo - y_row, 0.0)
        above = np.maximum(y_row - hi, 0.0)
        interval_scores = (width + inv_alpha_2 * below + inv_alpha_2 * above).mean(axis=1)

        eligible = [
            idx for idx, coverage in enumerate(coverages) if coverage >= coverage_floor
        ]
        target_band = [
            idx
            for idx in eligible
            if float(target_coverage) <= float(coverages[idx]) <= min(0.85, float(target_coverage) + 0.03)
        ]
        pool = target_band or eligible
        if pool:
            chosen_idx = min(
                pool,
                key=lambda idx: (
                    float(interval_scores[idx]),
                    abs(float(coverages[idx]) - float(target_coverage)),
                    float(candidates[idx]),
                ),
            )
            selection_method = "validation_interval_score_with_one_observation_floor"
        else:
            # Defensive fallback for pathological inputs; select closest to target
            # coverage first, breaking ties by lower interval score.
            chosen_idx = min(
                range(len(candidates)),
                key=lambda idx: (
                    abs(float(coverages[idx]) - float(target_coverage)),
                    float(interval_scores[idx]),
                    float(candidates[idx]),
                ),
            )
            selection_method = "coverage_target_fallback"
        candidate_results.append(
            {
                "power": float(power),
                "scale": float(candidates[chosen_idx]),
                "coverage": float(coverages[chosen_idx]),
                "interval_score": float(interval_scores[chosen_idx]),
                "selection_method": selection_method,
            }
        )

    eligible_results = [
        row for row in candidate_results if row["coverage"] >= coverage_floor
    ]
    target_band_results = [
        row
        for row in eligible_results
        if float(target_coverage) <= row["coverage"] <= min(0.85, float(target_coverage) + 0.03)
    ]
    if target_band_results or eligible_results:
        selected_result = min(
            target_band_results or eligible_results,
            key=lambda row: (
                row["interval_score"],
                abs(row["coverage"] - float(target_coverage)),
                row["power"],
            ),
        )
    else:
        selected_result = min(
            candidate_results,
            key=lambda row: (
                abs(row["coverage"] - float(target_coverage)),
                row["interval_score"],
                row["power"],
            ),
        )
    selected_power = float(selected_result["power"])
    calibration_metadata = {
        "weekly_interval_conditioning_enabled": conditioning_enabled,
        "weekly_interval_conditioning_feature": (
            str(conditioning_feature) if conditioning_enabled else None
        ),
        "weekly_interval_conditioning_reference": (
            condition_reference if conditioning_enabled else None
        ),
        "weekly_interval_conditioning_power": selected_power,
        "weekly_interval_conditioning_power_selection": (
            "validation_interval_score_grid" if len(power_candidates) > 1 else "fixed"
        ),
        "weekly_interval_conditioning_min_factor": float(conditioning_min_factor),
        "weekly_interval_conditioning_max_factor": float(conditioning_max_factor),
        "weekly_interval_conditioning_min_scale": float(conditioning_min_scale),
        "weekly_interval_conditioning_max_scale": float(conditioning_max_scale),
        "weekly_interval_conditioning_reason": conditioning_reason,
    }
    result = {
        "fit_split": "validation",
        "sample_count": int(n),
        "weekly_interval_scale": float(selected_result["scale"]),
        "validation_pi80_coverage": float(selected_result["coverage"]),
        "target_pi80_coverage": float(target_coverage),
        "validation_pi80_coverage_floor": float(coverage_floor),
        "validation_pi80_interval_score": float(selected_result["interval_score"]),
        "interval_selection_method": str(selected_result["selection_method"]),
    }
    result.update(calibration_metadata)
    return result


def _target_from_batch(batch) -> np.ndarray:
    y = batch[1] if isinstance(batch, (tuple, list)) and len(batch) > 1 else batch
    if isinstance(y, (tuple, list)):
        y = y[0]
    if hasattr(y, "detach"):
        y = y.detach().cpu().numpy()
    arr = np.asarray(y, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def _target_scale_from_batch(batch) -> np.ndarray | None:
    if not isinstance(batch, (tuple, list)) or not batch:
        return None
    x = batch[0]
    if not isinstance(x, dict) or "target_scale" not in x:
        return None
    scale = x["target_scale"]
    if hasattr(scale, "detach"):
        scale = scale.detach().cpu().numpy()
    return np.asarray(scale, dtype=np.float64)


def _finite_stats(values: np.ndarray) -> dict[str, float]:
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "finite_rate": 0.0}
    finite = np.isfinite(arr)
    if not finite.any():
        return {"mean": 0.0, "std": 0.0, "min": 0.0, "max": 0.0, "finite_rate": 0.0}
    clean = arr[finite]
    return {
        "mean": float(np.mean(clean)),
        "std": float(np.std(clean)),
        "min": float(np.min(clean)),
        "max": float(np.max(clean)),
        "finite_rate": float(np.mean(finite)),
    }


def summarize_dataloader_target_scale(
    dataloader,
    *,
    horizon: int = 5,
    max_batches: int | None = None,
) -> dict[str, float | int | bool]:
    """
    Summarize target and target-scale tensors emitted by a TFT dataloader.

    This helper is intentionally dataloader-based so trainer and hyperopt can
    audit the exact encoded decoder target tensors used by PyTorch Forecasting.
    """
    target_parts: list[np.ndarray] = []
    scale_parts: list[np.ndarray] = []
    for batch_idx, batch in enumerate(dataloader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        target_parts.append(_target_from_batch(batch))
        target_scale = _target_scale_from_batch(batch)
        if target_scale is not None:
            scale_parts.append(target_scale)

    target = np.concatenate(target_parts, axis=0) if target_parts else np.empty((0, horizon))
    target_stats = _finite_stats(target)
    if target.shape[1] >= horizon:
        weekly_actual = cumulative_horizon(target, horizon=horizon)
    else:
        weekly_actual = np.asarray([], dtype=np.float64)
    weekly_abs = np.abs(weekly_actual)

    audit: dict[str, float | int | bool] = {
        "target_decoder_samples": int(target.shape[0]) if target.ndim >= 1 else 0,
        "target_decoder_horizon": int(target.shape[1]) if target.ndim >= 2 else 0,
        "target_decoder_mean": target_stats["mean"],
        "target_decoder_std": target_stats["std"],
        "target_decoder_min": target_stats["min"],
        "target_decoder_max": target_stats["max"],
        "target_decoder_finite_rate": target_stats["finite_rate"],
        "actual_weekly_std": float(np.std(weekly_actual)) if weekly_actual.size else 0.0,
        "actual_weekly_mean_abs": float(np.mean(weekly_abs)) if weekly_abs.size else 0.0,
        "actual_weekly_abs_median": float(np.median(weekly_abs)) if weekly_abs.size else 0.0,
        "actual_weekly_min": float(np.min(weekly_actual)) if weekly_actual.size else 0.0,
        "actual_weekly_max": float(np.max(weekly_actual)) if weekly_actual.size else 0.0,
        "target_scale_present": bool(scale_parts),
    }

    if scale_parts:
        target_scale = np.concatenate(scale_parts, axis=0)
        scale_stats = _finite_stats(target_scale)
        audit.update({
            "target_scale_mean": scale_stats["mean"],
            "target_scale_std": scale_stats["std"],
            "target_scale_min": scale_stats["min"],
            "target_scale_max": scale_stats["max"],
            "target_scale_finite_rate": scale_stats["finite_rate"],
        })
    else:
        audit.update({
            "target_scale_mean": 0.0,
            "target_scale_std": 0.0,
            "target_scale_min": 0.0,
            "target_scale_max": 0.0,
            "target_scale_finite_rate": 0.0,
        })
    return audit


def resolve_weekly_median_cap(
    scale_audit: dict,
    *,
    abs_median_multiple: float = 2.0,
    mean_abs_multiple: float = 1.6,
    std_multiple: float = 1.2,
) -> float:
    """Resolve the structural weekly median cap from training-target scale only."""
    scale_candidates = (
        (scale_audit.get("actual_weekly_abs_median", 0.0), abs_median_multiple),
        (scale_audit.get("actual_weekly_mean_abs", 0.0), mean_abs_multiple),
        (scale_audit.get("actual_weekly_std", 0.0), std_multiple),
    )
    cap_candidates: list[float] = []
    for base_value, multiple in scale_candidates:
        base = float(base_value or 0.0)
        multiplier = float(multiple or 0.0)
        if np.isfinite(base) and np.isfinite(multiplier) and base > 0.0 and multiplier > 0.0:
            cap_candidates.append(base * multiplier)

    if not cap_candidates:
        raise ValueError(
            "Cannot resolve weekly median cap without positive finite weekly actual scale"
        )
    return float(min(cap_candidates))


def magnitude_ratio(y_actual: np.ndarray, y_pred: np.ndarray) -> float:
    """Median predicted absolute move divided by median actual absolute move."""
    denom = np.median(np.abs(np.asarray(y_actual, dtype=np.float64)))
    if denom < 1e-9:
        return 0.0
    return float(np.median(np.abs(np.asarray(y_pred, dtype=np.float64))) / denom)


def quantile_crossing_rate(y_pred_quantiles: np.ndarray, eps: float = 1e-12) -> float:
    """
    Fraction of adjacent quantile pairs that violate monotonic ordering.
    """
    return fast_quantile_crossing_rate(y_pred_quantiles, eps=eps)


def quantile_median_sort_gap(
    y_pred_quantiles: np.ndarray,
    median_idx: int | None = None,
) -> tuple[float, float]:
    """
    Mean and max absolute movement of q50 after monotonic sorting.
    """
    return fast_quantile_median_sort_gap(y_pred_quantiles, median_idx=median_idx)


def sharpe_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    annualisation: float = 252.0,
) -> float:
    """
    Annualised Sharpe Ratio.

    SR = sqrt(annualisation) * (mean(r - rf) / std(r))
    """
    excess = returns - risk_free_rate / annualisation
    std = excess.std()
    if std < 1e-9:
        return 0.0
    return float(np.sqrt(annualisation) * excess.mean() / std)


def sharpe_ratio_hac(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    annualisation: float = 52.0,
    max_lag: int = 4,
) -> float:
    """
    Newey-West (Bartlett kernel) autocorrelation-adjusted Annualised Sharpe Ratio
    for overlapping multi-day cumulative returns (MA(h-1) serial correlation).
    """
    return fast_sharpe_ratio_hac(
        returns,
        risk_free_rate=risk_free_rate,
        annualisation=annualisation,
        max_lag=max_lag,
    )


def sortino_ratio(
    returns: np.ndarray,
    risk_free_rate: float = 0.0,
    annualisation: float = 252.0,
) -> float:
    """
    Annualised Sortino Ratio using RMS downside deviation below target MAR (0).
    """
    arr = np.asarray(returns, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return 0.0
    excess = arr - (risk_free_rate / annualisation if annualisation else 0.0)
    downside = np.minimum(excess, 0.0)
    downside_dev = float(np.sqrt(np.mean(downside ** 2)))
    if not np.isfinite(downside_dev) or downside_dev <= 1e-9 or not np.any(excess < 0.0):
        return 0.0
    return float(np.sqrt(annualisation) * excess.mean() / downside_dev)


def directional_accuracy(
    y_actual: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """
    Fraction of days where predicted and actual returns share the same sign.
    """
    actual_sign = np.sign(y_actual)
    pred_sign = np.sign(y_pred)
    matches = (actual_sign == pred_sign) | ((actual_sign == 0) & (pred_sign == 0))
    return float(matches.mean())


def directional_accuracy_count(
    y_actual: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[int, int]:
    """Return ``(matches, n)`` for directional accuracy confidence intervals."""
    actual_sign = np.sign(y_actual)
    pred_sign = np.sign(y_pred)
    matches = (actual_sign == pred_sign) | ((actual_sign == 0) & (pred_sign == 0))
    return int(matches.sum()), int(matches.size)


def wilson_interval(
    successes: int,
    n: int,
    z: float = 1.959963984540054,
) -> tuple[float, float]:
    """Two-sided Wilson confidence interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 0.0
    phat = successes / n
    denom = 1.0 + z * z / n
    centre = phat + z * z / (2.0 * n)
    margin = z * np.sqrt((phat * (1.0 - phat) + z * z / (4.0 * n)) / n)
    return float((centre - margin) / denom), float((centre + margin) / denom)


def tail_capture_rate(
    y_actual: np.ndarray,
    y_pred: np.ndarray,
    tail_threshold: float = 0.015,
) -> float:
    """
    Directional accuracy on days where |actual_return| > threshold.

    These are the high-impact days that the low-variance trap misses.
    """
    tail_mask = np.abs(y_actual) > tail_threshold
    if tail_mask.sum() == 0:
        return 0.0
    return directional_accuracy(y_actual[tail_mask], y_pred[tail_mask])


def apply_direction_sign_multiplier_np(
    pred: np.ndarray,
    multiplier: int,
) -> np.ndarray:
    """Apply global sign flip respecting both additive quantiles and softplus logits."""
    arr = np.asarray(pred, dtype=np.float64).copy()
    mult = int(multiplier)
    if mult not in (-1, 1):
        raise ValueError(f"Direction sign multiplier must be -1 or 1, got {multiplier!r}")
    if mult == 1 or arr.size == 0:
        return arr
    if arr.ndim < 2 or arr.shape[-1] < 1:
        raise ValueError(f"Expected quantile tensor [..., q], got {arr.shape}")

    q_dim = arr.shape[-1]
    median_idx = q_dim // 2
    if q_dim == 1:
        return -arr

    lower = arr[..., :median_idx]
    upper = arr[..., median_idx + 1 :]
    is_ordered_quantile_space = bool(
        np.all(lower <= arr[..., median_idx : median_idx + 1] + 1e-12)
        and np.all(upper >= arr[..., median_idx : median_idx + 1] - 1e-12)
        and np.any(arr[..., -1] > arr[..., 0] + 1e-12)
    )
    if is_ordered_quantile_space:
        return -arr[..., ::-1].copy()

    arr[..., median_idx] = -arr[..., median_idx]
    if lower.shape[-1] == upper.shape[-1] and lower.shape[-1] > 0:
        old_lower = lower.copy()
        old_upper = upper.copy()
        arr[..., :median_idx] = old_upper[..., ::-1]
        arr[..., median_idx + 1 :] = old_lower[..., ::-1]
    return arr


def fit_direction_sign_calibration(
    y_actual_path: np.ndarray,
    y_pred_quantiles_path: np.ndarray,
    *,
    horizon: int = 5,
    min_samples: int = 30,
) -> dict[str, float | int | str | bool]:
    """Fit validation-only global and weekly sign corrections.

    A global sign flip is accepted only when both the T+1 and weekly validation
    signals are strongly anti-correlated.  A T+1-only sign flip is deliberately
    not promoted: the fixed OOS replay showed that this validation-only choice
    reversed a useful test direction.  When a validation forecast is
    structurally sign-collapsed, a small additive weekly threshold is selected
    from a fixed validation quantile grid only if it improves validation DA
    while keeping the predicted sign rate balanced.  All corrections are
    applied identically to held-out evaluation and live inference; no test
    target is read by this function.
    """
    actual_path = np.asarray(y_actual_path, dtype=np.float64)
    pred_path = np.asarray(y_pred_quantiles_path, dtype=np.float64)
    if actual_path.ndim < 2 or pred_path.ndim != 3:
        raise ValueError("Direction calibration requires [n,horizon] targets and [n,horizon,q] predictions")
    if actual_path.shape[1] < horizon or pred_path.shape[1] < horizon:
        raise ValueError(f"Direction calibration requires a {horizon}-step prediction path")

    n = min(len(actual_path), len(pred_path))
    median_idx = pred_path.shape[2] // 2
    actual_path = actual_path[:n]
    pred_path = pred_path[:n]
    daily_actual = select_prediction_horizon(actual_path, horizon_idx=0)
    daily_pred = pred_path[:, 0, median_idx]
    weekly_actual = cumulative_horizon(actual_path, horizon=horizon)
    weekly_pred = pred_path[:, :horizon, median_idx].sum(axis=1)

    base_daily_da = directional_accuracy(daily_actual, daily_pred) if n else 0.0
    flipped_daily_da = directional_accuracy(daily_actual, -daily_pred) if n else 0.0
    base_weekly_da = directional_accuracy(weekly_actual, weekly_pred) if n else 0.0
    flipped_weekly_da = directional_accuracy(weekly_actual, -weekly_pred) if n else 0.0
    base_daily_sharpe = sharpe_ratio(np.sign(daily_pred) * daily_actual) if n else 0.0
    flipped_daily_sharpe = sharpe_ratio(np.sign(-daily_pred) * daily_actual) if n else 0.0
    base_daily_tail = tail_capture_rate(daily_actual, daily_pred) if n else 0.0
    flipped_daily_tail = tail_capture_rate(daily_actual, -daily_pred) if n else 0.0
    raw_daily_pos_rate = float(np.mean(daily_pred > 0.0)) if n else 0.0
    raw_weekly_pos_rate = float(np.mean(weekly_pred > 0.0)) if n else 0.0

    sign_multiplier = 1
    if (
        n >= min_samples
        and 0.20 <= raw_daily_pos_rate <= 0.80
        and 0.20 <= raw_weekly_pos_rate <= 0.80
        and base_daily_da <= 0.45
        and flipped_daily_da >= 0.55
        and base_weekly_da <= 0.45
        and flipped_weekly_da >= 0.55
        and flipped_daily_sharpe > 0.30
        and flipped_daily_tail >= 0.35
    ):
        sign_multiplier = -1

    oriented_pred_path = apply_direction_sign_multiplier_np(pred_path, sign_multiplier)
    oriented_weekly_pred = oriented_pred_path[:, :horizon, median_idx].sum(axis=1)
    oriented_weekly_da = directional_accuracy(weekly_actual, oriented_weekly_pred) if n else 0.0
    weekly_pred_positive_rate = float(np.mean(oriented_weekly_pred > 0.0)) if n else 0.0
    weekly_actual_positive_rate = float(np.mean(weekly_actual > 0.0)) if n else 0.0
    positive_rate_drift = abs(weekly_pred_positive_rate - weekly_actual_positive_rate)
    weekly_sign_threshold = 0.0
    weekly_sign_threshold_validation_da = oriented_weekly_da
    weekly_sign_threshold_validation_pred_positive_rate = weekly_pred_positive_rate

    # Fit a bounded weekly decision threshold when the raw validation predictions
    # suffer from structural sign collapse or severe bias drift (> 18 pp) relative
    # to the validation positive rate. T+1 daily sign_multiplier remains fixed at 1.
    if n >= min_samples and (
        weekly_pred_positive_rate > 0.85
        or weekly_pred_positive_rate < 0.15
        or positive_rate_drift > 0.18
    ):
        candidate_thresholds = np.unique(
            np.concatenate(
                [
                    np.array([0.0], dtype=np.float64),
                    np.quantile(oriented_weekly_pred, np.linspace(0.10, 0.90, 15)),
                ]
            )
        )
        best: tuple[float, float, float, float, float] | None = None
        for threshold in candidate_thresholds:
            adjusted = oriented_weekly_pred - float(threshold)
            predicted_rate = float(np.mean(adjusted > 0.0))
            if not 0.25 <= predicted_rate <= 0.75:
                continue
            candidate_da = directional_accuracy(weekly_actual, adjusted)
            candidate_key = (
                candidate_da,
                -abs(predicted_rate - weekly_actual_positive_rate),
                -abs(float(threshold)),
                predicted_rate,
                float(threshold),
            )
            if best is None or candidate_key > best:
                best = candidate_key

        if best is not None:
            candidate_da, _, _, candidate_rate, best_threshold = best
            is_sign_collapsed = (
                weekly_pred_positive_rate > 0.85
                or weekly_pred_positive_rate < 0.15
            )
            if (
                is_sign_collapsed
                or candidate_da >= 0.51
                or candidate_da >= max(0.50, oriented_weekly_da + 0.01)
            ):
                weekly_sign_threshold = float(best_threshold)
                weekly_sign_threshold_validation_da = float(candidate_da)
                weekly_sign_threshold_validation_pred_positive_rate = float(candidate_rate)

    weekly_sign_threshold = float(weekly_sign_threshold)

    return {
        "fit_split": "validation",
        "sample_count": int(n),
        "direction_sign_multiplier": sign_multiplier,
        # Retained as a compatibility field; T+1-only validation flips are
        # intentionally not promoted after the fixed OOS replay.
        "daily_sign_multiplier": 1,
        "daily_directional_accuracy": base_daily_da,
        "daily_directional_accuracy_flipped": flipped_daily_da,
        "daily_calibrated_directional_accuracy": (
            base_daily_da
            if n else 0.0
        ),
        "daily_sharpe_ratio": base_daily_sharpe,
        "daily_sharpe_ratio_flipped": flipped_daily_sharpe,
        "daily_tail_capture_rate": base_daily_tail,
        "daily_tail_capture_rate_flipped": flipped_daily_tail,
        "weekly_directional_accuracy": base_weekly_da,
        "weekly_directional_accuracy_flipped": flipped_weekly_da,
        "weekly_sign_threshold": weekly_sign_threshold,
        "weekly_sign_threshold_applied": bool(abs(weekly_sign_threshold) > 1e-12),
        "weekly_sign_threshold_validation_da": weekly_sign_threshold_validation_da,
        "weekly_sign_threshold_validation_pred_positive_rate": (
            weekly_sign_threshold_validation_pred_positive_rate
        ),
    }


def apply_weekly_sign_threshold_np(
    pred: np.ndarray,
    threshold: float,
    *,
    horizon: int = 5,
) -> np.ndarray:
    """Apply a validation-fitted weekly location threshold to all quantiles.

    The same location shift is applied to every quantile, preserving interval
    widths and quantile ordering.  Dividing by the forecast horizon makes the
    cumulative weekly median shift by exactly ``threshold``.
    """
    arr = np.asarray(pred, dtype=np.float64).copy()
    if arr.ndim != 3:
        raise ValueError(f"Expected [n,horizon,q] predictions, got {arr.shape}")
    if not np.isfinite(float(threshold)):
        raise ValueError("Weekly sign threshold must be finite")
    if horizon <= 0 or arr.shape[1] < horizon:
        raise ValueError(f"Need at least {horizon} prediction steps, got {arr.shape[1]}")
    if abs(float(threshold)) <= 1e-12:
        return arr
    arr[:, :horizon, :] -= float(threshold) / float(horizon)
    return arr


def apply_daily_sign_correction_np(
    pred: np.ndarray,
    multiplier: int,
) -> np.ndarray:
    """Flip T+1 while preserving each sample's cumulative weekly median."""
    arr = np.asarray(pred, dtype=np.float64).copy()
    if arr.ndim != 3:
        raise ValueError(f"Expected [n,horizon,q] predictions, got {arr.shape}")
    if int(multiplier) not in (-1, 1):
        raise ValueError(f"Daily sign multiplier must be -1 or 1, got {multiplier!r}")
    if int(multiplier) == -1 and arr.shape[0] > 0:
        horizon = arr.shape[1]
        median_idx = arr.shape[2] // 2
        weekly_before = arr[:, :, median_idx].sum(axis=1)
        arr[:, 0, :] = -arr[:, 0, ::-1]
        weekly_after_first_day_flip = arr[:, :, median_idx].sum(axis=1)
        arr[:, horizon - 1, :] += (
            weekly_before - weekly_after_first_day_flip
        ).reshape(-1, 1)
    return arr


def apply_weekly_sign_correction_np(
    pred: np.ndarray,
    threshold: float,
    *,
    horizon: int = 5,
) -> np.ndarray:
    """Apply a validation-fitted weekly sign decision without changing scale.

    The threshold is evaluated on the cumulative weekly median.  When the
    threshold changes that sign, shift only the final forecast day so the
    cumulative weekly median changes to the opposite sign with the same
    absolute magnitude.  This preserves T+1, the weekly absolute magnitude,
    interval widths, and quantile ordering while applying the same
    validation-only sign decision to held-out evaluation and live inference.
    """
    arr = np.asarray(pred, dtype=np.float64).copy()
    if arr.ndim != 3:
        raise ValueError(f"Expected [n,horizon,q] predictions, got {arr.shape}")
    if not np.isfinite(float(threshold)):
        raise ValueError("Weekly sign threshold must be finite")
    if horizon <= 0 or arr.shape[1] < horizon:
        raise ValueError(f"Need at least {horizon} prediction steps, got {arr.shape[1]}")
    if abs(float(threshold)) <= 1e-12 or arr.shape[0] == 0:
        return arr

    median_idx = arr.shape[2] // 2
    weekly_pred = arr[:, :horizon, median_idx].sum(axis=1)
    raw_sign = weekly_pred > 0.0
    adjusted_sign = (weekly_pred - float(threshold)) > 0.0
    flip = raw_sign != adjusted_sign
    if np.any(flip):
        desired_weekly = np.where(
            flip,
            np.where(adjusted_sign, np.abs(weekly_pred), -np.abs(weekly_pred)),
            weekly_pred,
        )
        delta = desired_weekly - weekly_pred
        arr[flip, horizon - 1, :] += delta[flip, None]
    return arr


def apply_weekly_magnitude_scale_np(
    pred: np.ndarray,
    scale: float = 1.0,
    *,
    quantiles: tuple[float, ...] = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98),
) -> np.ndarray:
    """Scale the median return path while shifting quantiles uniformly to preserve order."""
    arr = np.asarray(pred, dtype=np.float64).copy()
    if arr.ndim != 3:
        raise ValueError(f"Expected [n,horizon,q] predictions, got {arr.shape}")
    if arr.shape[-1] != len(quantiles):
        raise ValueError(
            f"Quantile dim mismatch: prediction has {arr.shape[-1]}, config has {len(quantiles)}"
        )
    s = float(scale)
    if not np.isfinite(s) or s <= 0.0:
        raise ValueError(f"Weekly magnitude scale must be finite and positive, got {scale!r}")
    if abs(s - 1.0) <= 1e-6 or arr.shape[0] == 0:
        return arr

    median_idx = len(quantiles) // 2
    median = arr[..., median_idx : median_idx + 1]
    return arr + (s - 1.0) * median


def fit_weekly_magnitude_scale(
    y_actual_path: np.ndarray,
    y_pred_quantiles_path: np.ndarray,
    *,
    horizon: int = 5,
    quantiles: tuple[float, ...] = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98),
    weekly_median_cap: float | None = None,
    target_ratio: float = 0.88,
    min_ratio_band: float = 0.85,
    max_ratio_band: float = 1.05,
    min_scale: float = 0.15,
    max_scale: float = 1.35,
    min_samples: int = 10,
) -> dict[str, float | int | bool | str]:
    """Fit a validation-only median magnitude scale multiplier.

    Rescales over- or under-confident raw median paths using chronological
    validation targets so validation predictions do not saturate against
    weekly_median_cap and test/live magnitude ratios remain inside gate bounds.
    """
    actual_path = np.asarray(y_actual_path, dtype=np.float64)
    pred_path = np.asarray(y_pred_quantiles_path, dtype=np.float64)
    if actual_path.ndim < 2 or pred_path.ndim != 3:
        raise ValueError("Magnitude calibration requires [n,horizon] targets and [n,horizon,q] predictions")
    if actual_path.shape[1] < horizon or pred_path.shape[1] < horizon:
        raise ValueError(f"Magnitude calibration requires a {horizon}-step prediction path")

    n = min(len(actual_path), len(pred_path))
    median_idx = len(quantiles) // 2
    actual_path = actual_path[:n]
    pred_path = pred_path[:n]
    weekly_actual = cumulative_horizon(actual_path, horizon=horizon)

    raw_ordered = monotonic_quantiles_np(pred_path, median_idx=median_idx)
    raw_weekly_pred = raw_ordered[:, :horizon, median_idx].sum(axis=1)
    raw_ratio = magnitude_ratio(weekly_actual, raw_weekly_pred)

    if weekly_median_cap is not None and float(weekly_median_cap) > 0.0:
        bounded_path, cap_diag = apply_weekly_median_cap_np(
            pred_path,
            weekly_median_cap=weekly_median_cap,
            quantiles=quantiles,
            horizon=horizon,
        )
        val_bound_rate = float(cap_diag.get("weekly_median_bound_applied_rate", 0.0))
        bounded_ordered = monotonic_quantiles_np(bounded_path, median_idx=median_idx)
        bounded_weekly_pred = bounded_ordered[:, :horizon, median_idx].sum(axis=1)
        bounded_ratio = magnitude_ratio(weekly_actual, bounded_weekly_pred)
    else:
        val_bound_rate = 0.0
        bounded_ratio = raw_ratio

    selected_scale = 1.0
    applied = False
    raw_ratio_after = raw_ratio
    bounded_ratio_after = bounded_ratio

    if (
        n >= int(min_samples)
        and raw_ratio > 1e-6
        and (
            bounded_ratio < float(min_ratio_band)
            or bounded_ratio > float(max_ratio_band)
            or raw_ratio > 1.35
            or (val_bound_rate > 0.25 and raw_ratio > 1.15)
        )
    ):
        candidate_scale = float(
            np.clip(float(target_ratio) / raw_ratio, float(min_scale), float(max_scale))
        )
        if weekly_median_cap is not None and float(weekly_median_cap) > 0.0 and raw_weekly_pred.size:
            q75_raw = float(np.quantile(np.abs(raw_weekly_pred), 0.75))
            if q75_raw > float(weekly_median_cap) and (val_bound_rate > 0.25 or raw_ratio > 1.35):
                cap_safe_scale = (0.85 * float(weekly_median_cap)) / max(q75_raw, 1e-9)
                min_ratio_safe_scale = 0.78 / max(raw_ratio, 1e-9)
                blended_cap_scale = max(cap_safe_scale, min_ratio_safe_scale)
                if blended_cap_scale < candidate_scale:
                    candidate_scale = float(
                        np.clip(blended_cap_scale, float(min_scale), float(max_scale))
                    )
        if abs(candidate_scale - 1.0) > 1e-3:
            scaled_path = apply_weekly_magnitude_scale_np(
                pred_path,
                candidate_scale,
                quantiles=quantiles,
            )
            scaled_raw_ordered = monotonic_quantiles_np(scaled_path, median_idx=median_idx)
            scaled_raw_weekly = scaled_raw_ordered[:, :horizon, median_idx].sum(axis=1)
            candidate_raw_ratio = magnitude_ratio(weekly_actual, scaled_raw_weekly)
            if weekly_median_cap is not None and float(weekly_median_cap) > 0.0:
                scaled_bounded_path, _ = apply_weekly_median_cap_np(
                    scaled_path,
                    weekly_median_cap=weekly_median_cap,
                    quantiles=quantiles,
                    horizon=horizon,
                )
                scaled_bounded_ordered = monotonic_quantiles_np(
                    scaled_bounded_path,
                    median_idx=median_idx,
                )
                candidate_bounded_ratio = magnitude_ratio(
                    weekly_actual,
                    scaled_bounded_ordered[:, :horizon, median_idx].sum(axis=1),
                )
            else:
                candidate_bounded_ratio = candidate_raw_ratio

            improves_bounded = abs(candidate_bounded_ratio - float(target_ratio)) < abs(
                bounded_ratio - float(target_ratio)
            )
            improves_raw = (raw_ratio > 1.35 or val_bound_rate > 0.25) and candidate_raw_ratio < raw_ratio
            reduces_heavy_clipping = (
                val_bound_rate > 0.25
                and 0.70 <= candidate_bounded_ratio <= 1.35
            )
            if (improves_bounded or improves_raw or reduces_heavy_clipping) and (
                0.65 <= candidate_bounded_ratio <= 1.35 or improves_bounded
            ):
                selected_scale = candidate_scale
                applied = True
                raw_ratio_after = candidate_raw_ratio
                bounded_ratio_after = candidate_bounded_ratio

    return {
        "fit_split": "validation",
        "sample_count": int(n),
        "applied": bool(applied),
        "scale": float(selected_scale),
        "weekly_magnitude_scale": float(selected_scale),
        "validation_raw_magnitude_ratio_before": float(raw_ratio),
        "validation_magnitude_ratio_before": float(bounded_ratio),
        "validation_raw_magnitude_ratio_after": float(raw_ratio_after),
        "validation_magnitude_ratio_after": float(bounded_ratio_after),
    }


def prediction_interval_coverage(
    y_actual: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """
    Empirical coverage of the [lower, upper] prediction interval.
    Ideal value equals the nominal confidence level (e.g. 0.80 for 80% PI).
    """
    covered = (y_actual >= lower) & (y_actual <= upper)
    return float(covered.mean())


def prediction_interval_width(
    lower: np.ndarray,
    upper: np.ndarray,
) -> float:
    """Mean width of prediction intervals (narrower is better given coverage)."""
    return float((upper - lower).mean())


def interval_score(
    y_actual: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.20,
) -> float:
    """
    Mean interval score for a central prediction interval.

    Lower is better. The score balances interval width with penalties when
    actual values fall below/above the interval.
    """
    y = np.asarray(y_actual, dtype=np.float64)
    lo = np.asarray(lower, dtype=np.float64)
    hi = np.asarray(upper, dtype=np.float64)
    width = hi - lo
    below = np.maximum(lo - y, 0.0)
    above = np.maximum(y - hi, 0.0)
    return float(np.mean(width + (2.0 / alpha) * below + (2.0 / alpha) * above))


def compute_all_metrics(
    y_actual: np.ndarray,
    y_pred_median: np.ndarray,
    y_pred_q10: np.ndarray | None = None,
    y_pred_q90: np.ndarray | None = None,
    y_pred_q02: np.ndarray | None = None,
    y_pred_q98: np.ndarray | None = None,
    y_pred_quantiles: np.ndarray | None = None,
    tail_threshold: float = 0.015,
    annualisation: float = 252.0,
) -> dict[str, float]:
    """
    Compute the full financial metric suite.
    """
    y_actual = np.asarray(y_actual, dtype=np.float64)
    y_pred_median = np.asarray(y_pred_median, dtype=np.float64)

    # Simulated binary long/short strategy: take direction from model, size from actual return.
    # This is the correct series to compute Sharpe/Sortino on — not the raw predictions.
    # Using y_pred_median directly produces an inflated ratio because pred_std << actual_std.
    strategy_returns = np.sign(y_pred_median) * y_actual
    direction_hits, direction_n = directional_accuracy_count(y_actual, y_pred_median)
    da_ci_low, da_ci_high = wilson_interval(direction_hits, direction_n)
    zero_mae = float(np.abs(y_actual).mean())
    zero_rmse = float(np.sqrt((y_actual ** 2).mean()))

    metrics: dict[str, float] = {
        "mae": float(np.abs(y_actual - y_pred_median).mean()),
        "rmse": float(np.sqrt(((y_actual - y_pred_median) ** 2).mean())),
        "directional_accuracy": directional_accuracy(y_actual, y_pred_median),
        "directional_accuracy_ci_low": da_ci_low,
        "directional_accuracy_ci_high": da_ci_high,
        "directional_accuracy_n": float(direction_n),
        "tail_capture_rate": tail_capture_rate(y_actual, y_pred_median, tail_threshold),
        "sharpe_ratio": sharpe_ratio(strategy_returns, annualisation=annualisation),
        "sortino_ratio": sortino_ratio(strategy_returns, annualisation=annualisation),
        "naive_zero_mae": zero_mae,
        "naive_zero_rmse": zero_rmse,
        "mae_vs_naive_zero": float(np.abs(y_actual - y_pred_median).mean() / (zero_mae + 1e-12)),
        "rmse_vs_naive_zero": float(
            np.sqrt(((y_actual - y_pred_median) ** 2).mean()) / (zero_rmse + 1e-12)
        ),
    }

    pred_std = float(y_pred_median.std())
    actual_std = float(y_actual.std())
    metrics["pred_std"] = pred_std
    metrics["actual_std"] = actual_std
    metrics["variance_ratio"] = pred_std / actual_std if actual_std > 1e-9 else 0.0

    if y_pred_q10 is not None and y_pred_q90 is not None:
        q10 = np.asarray(y_pred_q10, dtype=np.float64)
        q90 = np.asarray(y_pred_q90, dtype=np.float64)
        metrics["pi80_coverage"] = prediction_interval_coverage(y_actual, q10, q90)
        metrics["pi80_width"] = prediction_interval_width(q10, q90)
        metrics["pi80_interval_score"] = interval_score(y_actual, q10, q90, alpha=0.20)

    if y_pred_q02 is not None and y_pred_q98 is not None:
        q02 = np.asarray(y_pred_q02, dtype=np.float64)
        q98 = np.asarray(y_pred_q98, dtype=np.float64)
        metrics["pi96_coverage"] = prediction_interval_coverage(y_actual, q02, q98)
        metrics["pi96_width"] = prediction_interval_width(q02, q98)
        metrics["pi96_interval_score"] = interval_score(y_actual, q02, q98, alpha=0.04)

    if y_pred_quantiles is not None:
        q_arr = np.asarray(y_pred_quantiles, dtype=np.float64)
        crossing = quantile_crossing_rate(q_arr)
        gap_mean, gap_max = quantile_median_sort_gap(q_arr)
        metrics["quantile_crossing_rate"] = crossing
        metrics["raw_quantile_crossing_rate"] = crossing
        metrics["ordered_quantile_crossing_rate"] = crossing
        metrics["public_quantile_crossing_rate"] = crossing
        metrics["sorted_quantile_crossing_rate"] = crossing
        metrics["median_sort_gap_mean"] = gap_mean
        metrics["median_sort_gap_max"] = gap_max
        metrics["raw_median_sort_gap_mean"] = gap_mean
        metrics["raw_median_sort_gap_max"] = gap_max
        metrics["ordered_median_sort_gap_mean"] = gap_mean
        metrics["ordered_median_sort_gap_max"] = gap_max
        metrics["sorted_median_sort_gap_mean"] = gap_mean
        metrics["sorted_median_sort_gap_max"] = gap_max

    return metrics


def pinball_loss_np(
    y_actual: np.ndarray,
    y_pred_quantiles: np.ndarray,
    quantiles: tuple[float, ...] = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98),
) -> float:
    """Mean multi-quantile pinball loss in return units (strictly proper scoring rule)."""
    y = np.asarray(y_actual, dtype=np.float64).reshape(-1, 1)
    q_pred = np.asarray(y_pred_quantiles, dtype=np.float64)
    q_arr = np.asarray(quantiles, dtype=np.float64).reshape(1, -1)
    if y.shape[0] == 0 or q_pred.shape[0] == 0:
        return 0.0
    n = min(y.shape[0], q_pred.shape[0])
    err = y[:n] - q_pred[:n]
    return float(np.mean(np.maximum(q_arr * err, (q_arr - 1.0) * err)))


def compute_weekly_metrics(
    y_actual_path: np.ndarray,
    y_pred_quantiles_path: np.ndarray,
    quantiles: tuple[float, ...] = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98),
    horizon: int = 5,
    annualisation: float | None = None,
    weekly_cqr_params: dict | None = None,
    realized_vol: np.ndarray | None = None,
    empirical_train_weekly: np.ndarray | None = None,
    already_ordered: bool = False,
    skew_tilt: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Compute weekly-first metrics from a daily log-return path using RSS quantile
    aggregation and optional ordered-space Split CQR calibration.

    Internal evaluation remains in log-return space. Public API/UI conversion
    to simple returns happens only during inference formatting.
    """
    weekly_actual = cumulative_horizon(y_actual_path, horizon=horizon)
    raw_path = np.asarray(y_pred_quantiles_path, dtype=np.float64)
    median_idx = len(quantiles) // 2
    ordered_path = (
        raw_path
        if already_ordered
        else monotonic_quantiles_np(raw_path, median_idx=median_idx)
    )
    raw_weekly_quantiles = aggregate_weekly_quantiles_np(raw_path[:, :horizon, :], median_idx=median_idx)
    raw_weekly_sum_quantiles = raw_path[:, :horizon, :].sum(axis=1)
    weekly_quantiles = aggregate_weekly_quantiles_np(ordered_path[:, :horizon, :], median_idx=median_idx)
    if weekly_cqr_params:
        weekly_quantiles = apply_weekly_cqr(
            weekly_quantiles,
            quantiles=tuple(quantiles),
            cqr_params=weekly_cqr_params,
            realized_vol=realized_vol,
            skew_tilt=skew_tilt,
        )

    q10_idx = quantiles.index(0.10)
    q90_idx = quantiles.index(0.90)
    q02_idx = quantiles.index(0.02)
    q98_idx = quantiles.index(0.98)

    weekly_pred = weekly_quantiles[:, median_idx]
    tail_threshold = (
        float(np.nanpercentile(np.abs(weekly_actual), 75))
        if len(weekly_actual)
        else 0.0
    )

    effective_annualisation = (
        float(annualisation)
        if annualisation is not None
        else (52.0 if horizon == 5 else 252.0 / max(float(horizon), 1.0))
    )
    metrics = compute_all_metrics(
        weekly_actual,
        weekly_pred,
        y_pred_q10=weekly_quantiles[:, q10_idx],
        y_pred_q90=weekly_quantiles[:, q90_idx],
        y_pred_q02=weekly_quantiles[:, q02_idx],
        y_pred_q98=weekly_quantiles[:, q98_idx],
        y_pred_quantiles=weekly_quantiles,
        tail_threshold=tail_threshold,
        annualisation=effective_annualisation,
    )

    weekly_metrics = {f"weekly_{k}": v for k, v in metrics.items()}
    if len(weekly_pred):
        weekly_metrics["weekly_pred_positive_rate"] = float(np.mean(weekly_pred > 0))
        weekly_metrics["weekly_actual_positive_rate"] = float(np.mean(weekly_actual > 0))
        weekly_metrics["weekly_pred_mean"] = float(np.mean(weekly_pred))
        weekly_metrics["weekly_actual_mean"] = float(np.mean(weekly_actual))
        weekly_metrics["weekly_pred_median"] = float(np.median(weekly_pred))
        weekly_metrics["weekly_actual_median"] = float(np.median(weekly_actual))
    else:
        weekly_metrics["weekly_pred_positive_rate"] = 0.0
        weekly_metrics["weekly_actual_positive_rate"] = 0.0
        weekly_metrics["weekly_pred_mean"] = 0.0
        weekly_metrics["weekly_actual_mean"] = 0.0
        weekly_metrics["weekly_pred_median"] = 0.0
        weekly_metrics["weekly_actual_median"] = 0.0
    weekly_metrics["weekly_directional_accuracy_flipped"] = directional_accuracy(
        weekly_actual,
        -weekly_pred,
    )
    flipped_strategy_returns = np.sign(-weekly_pred) * weekly_actual
    weekly_metrics["weekly_sharpe_ratio_flipped"] = sharpe_ratio(
        flipped_strategy_returns,
        annualisation=effective_annualisation,
    )
    strategy_returns = np.sign(weekly_pred) * weekly_actual
    weekly_metrics["weekly_sharpe_ratio_hac"] = sharpe_ratio_hac(
        strategy_returns,
        annualisation=effective_annualisation,
        max_lag=max(horizon - 1, 0),
    )
    step = max(horizon, 1)
    non_overlapping_actual = weekly_actual[::step]
    non_overlapping_pred = weekly_pred[::step]
    non_overlapping_returns = strategy_returns[::step]
    non_overlapping_n = int(len(non_overlapping_actual))
    non_overlapping_sharpe = (
        sharpe_ratio(non_overlapping_returns, annualisation=effective_annualisation)
        if non_overlapping_n >= 2
        else 0.0
    )
    non_overlapping_da = (
        directional_accuracy(non_overlapping_actual, non_overlapping_pred)
        if non_overlapping_n >= 1
        else 0.0
    )
    weekly_metrics["weekly_sharpe_ratio_non_overlapping"] = non_overlapping_sharpe
    weekly_metrics["weekly_non_overlapping_sharpe"] = non_overlapping_sharpe
    weekly_metrics["weekly_non_overlapping_da"] = non_overlapping_da
    weekly_metrics["weekly_non_overlapping_n"] = float(non_overlapping_n)
    weekly_metrics["weekly_tail_capture_rate_flipped"] = tail_capture_rate(
        weekly_actual,
        -weekly_pred,
        tail_threshold=tail_threshold,
    )
    if np.std(weekly_pred) > 1e-9 and np.std(weekly_actual) > 1e-9:
        weekly_metrics["weekly_sign_correlation"] = float(
            np.corrcoef(weekly_pred, weekly_actual)[0, 1]
        )
    else:
        weekly_metrics["weekly_sign_correlation"] = 0.0
    weekly_metrics["weekly_interval_quantile_source"] = 1.0
    raw_approx_crossing = quantile_crossing_rate(raw_weekly_quantiles)
    raw_sum_crossing = quantile_crossing_rate(raw_weekly_sum_quantiles)
    weekly_metrics["weekly_approx_quantile_crossing_rate"] = raw_approx_crossing
    approx_gap_mean, approx_gap_max = quantile_median_sort_gap(raw_weekly_quantiles)
    weekly_metrics["weekly_approx_median_sort_gap_mean"] = approx_gap_mean
    weekly_metrics["weekly_approx_median_sort_gap_max"] = approx_gap_max
    weekly_metrics["weekly_raw_quantile_crossing_rate"] = max(
        raw_approx_crossing, raw_sum_crossing
    )
    post_cqr_crossing = quantile_crossing_rate(weekly_quantiles)
    weekly_metrics["weekly_ordered_quantile_crossing_rate"] = post_cqr_crossing
    weekly_metrics["weekly_public_quantile_crossing_rate"] = post_cqr_crossing
    weekly_metrics["weekly_magnitude_ratio"] = magnitude_ratio(weekly_actual, weekly_pred)
    weekly_metrics["weekly_mean_actual_abs"] = float(np.mean(np.abs(weekly_actual)))
    weekly_metrics["weekly_mean_pred_abs"] = float(np.mean(np.abs(weekly_pred)))
    weekly_std = float(np.std(weekly_actual))
    weekly_metrics["weekly_actual_std"] = weekly_std
    weekly_metrics["weekly_pred_std"] = float(np.std(weekly_pred))
    weekly_metrics["weekly_pi80_width_ratio"] = float(
        weekly_metrics.get("weekly_pi80_width", 0.0) / (2.56 * weekly_std + 1e-8)
    )
    weekly_metrics["weekly_pi96_width_ratio"] = float(
        weekly_metrics.get("weekly_pi96_width", 0.0) / (4.10 * weekly_std + 1e-8)
    )
    weekly_metrics["weekly_interval_score_80"] = interval_score(
        weekly_actual,
        weekly_quantiles[:, q10_idx],
        weekly_quantiles[:, q90_idx],
        alpha=0.20,
    )
    weekly_metrics["weekly_interval_score_96"] = interval_score(
        weekly_actual,
        weekly_quantiles[:, q02_idx],
        weekly_quantiles[:, q98_idx],
        alpha=0.04,
    )
    w_pinball = pinball_loss_np(weekly_actual, weekly_quantiles, quantiles=tuple(quantiles))
    weekly_metrics["weekly_pinball_loss"] = w_pinball
    ref_sample = (
        np.asarray(empirical_train_weekly, dtype=np.float64)
        if empirical_train_weekly is not None and len(empirical_train_weekly) > 0
        else weekly_actual
    )
    if len(ref_sample) > 0 and len(weekly_actual) > 0:
        emp_q = np.quantile(ref_sample, list(quantiles)).reshape(1, -1)
        emp_pinball = pinball_loss_np(
            weekly_actual,
            np.repeat(emp_q, len(weekly_actual), axis=0),
            quantiles=tuple(quantiles),
        )
        weekly_metrics["weekly_pinball_skill_vs_empirical"] = (
            float(1.0 - (w_pinball / emp_pinball)) if emp_pinball > 1e-12 else 0.0
        )
    else:
        weekly_metrics["weekly_pinball_skill_vs_empirical"] = 0.0

    # Probabilistic proper-score, calibration, Mincer-Zarnowitz & econometric utility diagnostics
    from app.eval_metrics import (
        balanced_directional_accuracy,
        certainty_equivalent_return_bps,
        christoffersen_cc_test,
        clark_west_hac_test,
        crps_from_quantiles,
        crps_skill,
        mincer_zarnowitz_diagnostics,
        pesaran_timmermann_test,
        vol_sized_portfolio_returns,
        winkler_skill,
    )

    qs_tuple = tuple(float(q) for q in quantiles)
    nlags_h = max(1, horizon - 1) if horizon > 1 else 1
    if len(weekly_actual) > 0 and len(ref_sample) > 0:
        emp_q_mat = np.repeat(
            np.quantile(ref_sample, list(quantiles)).reshape(1, -1),
            len(weekly_actual),
            axis=0,
        )
        zero_ref = np.zeros_like(weekly_actual, dtype=np.float64)
        weekly_metrics["weekly_crps"] = crps_from_quantiles(weekly_actual, weekly_quantiles, qs_tuple)
        weekly_metrics["weekly_crps_skill"] = crps_skill(
            weekly_actual, weekly_quantiles, emp_q_mat, qs_tuple
        )
        weekly_metrics["weekly_winkler_skill"] = winkler_skill(
            weekly_actual,
            weekly_quantiles[:, q10_idx],
            weekly_quantiles[:, q90_idx],
            emp_q_mat[:, q10_idx],
            emp_q_mat[:, q90_idx],
            alpha=0.20,
        )
        hits_80 = (weekly_actual >= weekly_quantiles[:, q10_idx]) & (
            weekly_actual <= weekly_quantiles[:, q90_idx]
        )
        _, cc_p = christoffersen_cc_test(hits_80, alpha=0.20, step=max(1, int(horizon)))
        weekly_metrics["weekly_cc_p"] = cc_p
        mz_a, mz_b, mz_r2 = mincer_zarnowitz_diagnostics(weekly_actual, weekly_pred)
        weekly_metrics["weekly_mz_alpha"] = mz_a
        weekly_metrics["weekly_mz_beta"] = mz_b
        weekly_metrics["weekly_mz_r2"] = mz_r2
        weekly_metrics["weekly_balanced_da"] = balanced_directional_accuracy(weekly_actual, weekly_pred)
        pt_stat, pt_p = pesaran_timmermann_test(weekly_actual, weekly_pred)
        weekly_metrics["weekly_pt_stat"] = pt_stat
        weekly_metrics["weekly_pt_p"] = pt_p
        cw_stat, cw_p = clark_west_hac_test(weekly_actual, weekly_pred, zero_ref, nlags=nlags_h)
        weekly_metrics["weekly_cw_stat"] = cw_stat
        weekly_metrics["weekly_cw_p"] = cw_p
        scale_arr = np.full(
            len(weekly_actual),
            max(float(np.std(ref_sample)), 1e-4),
            dtype=np.float64,
        )
        port_r = vol_sized_portfolio_returns(weekly_actual, weekly_pred, scale_arr, cost_bps=10.0)
        weekly_metrics["weekly_delta_cer_bps"] = certainty_equivalent_return_bps(
            port_r, annualisation=effective_annualisation, nlags=nlags_h
        )
    else:
        weekly_metrics["weekly_crps"] = 0.0
        weekly_metrics["weekly_crps_skill"] = 0.0
        weekly_metrics["weekly_winkler_skill"] = 0.0
        weekly_metrics["weekly_cc_p"] = 1.0
        weekly_metrics["weekly_mz_alpha"] = 0.0
        weekly_metrics["weekly_mz_beta"] = 0.0
        weekly_metrics["weekly_mz_r2"] = 0.0
        weekly_metrics["weekly_balanced_da"] = 0.5
        weekly_metrics["weekly_pt_stat"] = 0.0
        weekly_metrics["weekly_pt_p"] = 1.0
        weekly_metrics["weekly_cw_stat"] = 0.0
        weekly_metrics["weekly_cw_p"] = 1.0
        weekly_metrics["weekly_delta_cer_bps"] = 0.0

    weekly_metrics["weekly_sample_count"] = int(len(weekly_actual))
    return weekly_metrics


def evaluate_quantile_predictions(
    y_actual_path: np.ndarray,
    y_pred_quantiles_path: np.ndarray,
    *,
    quantiles: tuple[float, ...] = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98),
    horizon: int = 5,
    weekly_median_cap: float | None = None,
    weekly_interval_scale: float = 1.0,
    weekly_interval_conditioning_values: np.ndarray | None = None,
    weekly_interval_conditioning_reference: float | None = None,
    weekly_interval_conditioning_power: float = 0.35,
    weekly_interval_conditioning_min_factor: float = 0.5,
    weekly_interval_conditioning_max_factor: float = 2.0,
    weekly_interval_conditioning_min_scale: float = 0.20,
    weekly_interval_conditioning_max_scale: float = 2.50,
    weekly_cqr_params: dict | None = None,
    realized_vol: np.ndarray | None = None,
    empirical_train_weekly: np.ndarray | None = None,
    already_ordered: bool = False,
    skew_tilt: np.ndarray | None = None,
) -> dict[str, float]:
    """
    Evaluate multi-horizon quantile predictions through the production metric path.

    Trainer and hyperopt both consume this helper so T+1 and weekly promotion
    signals are calculated with the same monotonic transform, raw-crossing
    diagnostics, and weekly cumulative target semantics.
    """
    quantiles = tuple(quantiles)
    pred_np = np.asarray(y_pred_quantiles_path, dtype=np.float64)
    if pred_np.ndim != 3:
        raise ValueError(f"Expected quantile prediction tensor [n,horizon,q], got {pred_np.shape}")
    if pred_np.shape[1] < horizon:
        raise ValueError(f"Prediction horizon too short: {pred_np.shape[1]} < {horizon}")
    if pred_np.shape[2] != len(quantiles):
        raise ValueError(
            f"Quantile dim mismatch: prediction has {pred_np.shape[2]}, config has {len(quantiles)}"
        )

    median_idx = len(quantiles) // 2
    q10_idx = quantiles.index(0.10) if 0.10 in quantiles else 1
    q90_idx = quantiles.index(0.90) if 0.90 in quantiles else len(quantiles) - 2
    q02_idx = quantiles.index(0.02) if 0.02 in quantiles else 0
    q98_idx = quantiles.index(0.98) if 0.98 in quantiles else len(quantiles) - 1

    y_actual_path = np.asarray(y_actual_path, dtype=np.float64)
    scaled_pred_np = apply_weekly_interval_scale_np(
        pred_np,
        weekly_interval_scale,
        quantiles=quantiles,
        conditioning_values=weekly_interval_conditioning_values,
        conditioning_reference=weekly_interval_conditioning_reference,
        conditioning_power=weekly_interval_conditioning_power,
        conditioning_min_factor=weekly_interval_conditioning_min_factor,
        conditioning_max_factor=weekly_interval_conditioning_max_factor,
        conditioning_min_scale=weekly_interval_conditioning_min_scale,
        conditioning_max_scale=weekly_interval_conditioning_max_scale,
    )
    eval_pred_np, cap_diagnostics = apply_weekly_median_cap_np(
        scaled_pred_np,
        weekly_median_cap=weekly_median_cap,
        quantiles=quantiles,
        horizon=horizon,
        already_ordered=already_ordered,
    )
    ordered_pred_np = (
        eval_pred_np
        if already_ordered
        else monotonic_quantiles_np(eval_pred_np, median_idx=median_idx)
    )
    raw_pred_t1 = pred_np[:, 0, :]
    pred_t1 = ordered_pred_np[:, 0, :]
    y_actual_t1 = select_prediction_horizon(y_actual_path, horizon_idx=0)

    n = min(len(y_actual_t1), len(pred_t1))
    metrics = compute_all_metrics(
        y_actual_t1[:n],
        pred_t1[:n, median_idx],
        y_pred_q10=pred_t1[:n, q10_idx],
        y_pred_q90=pred_t1[:n, q90_idx],
        y_pred_q02=pred_t1[:n, q02_idx],
        y_pred_q98=pred_t1[:n, q98_idx],
        y_pred_quantiles=pred_t1[:n],
    )
    raw_gap_mean, raw_gap_max = quantile_median_sort_gap(raw_pred_t1[:n], median_idx)
    metrics["raw_quantile_crossing_rate"] = quantile_crossing_rate(raw_pred_t1[:n])
    metrics["raw_median_sort_gap_mean"] = raw_gap_mean
    metrics["raw_median_sort_gap_max"] = raw_gap_max

    n_path = min(len(y_actual_path), len(pred_np))
    weekly_metrics_kwargs: dict[str, object] = {
        "quantiles": quantiles,
        "horizon": horizon,
        "already_ordered": already_ordered,
    }
    if weekly_cqr_params is not None:
        weekly_metrics_kwargs["weekly_cqr_params"] = weekly_cqr_params
    if realized_vol is not None:
        weekly_metrics_kwargs["realized_vol"] = realized_vol[:n_path]
    if skew_tilt is not None:
        weekly_metrics_kwargs["skew_tilt"] = np.asarray(skew_tilt, dtype=np.float64).reshape(-1)[:n_path]
    if empirical_train_weekly is not None:
        weekly_metrics_kwargs["empirical_train_weekly"] = empirical_train_weekly
    weekly_metrics = compute_weekly_metrics(
        y_actual_path[:n_path],
        eval_pred_np[:n_path],
        **weekly_metrics_kwargs,
    )
    metrics.update(weekly_metrics)
    if weekly_median_cap is not None:
        weekly_actual = cumulative_horizon(y_actual_path[:n_path], horizon=horizon)
        raw_ordered_pred_np = (
            pred_np[:n_path]
            if already_ordered
            else monotonic_quantiles_np(pred_np[:n_path], median_idx=median_idx)
        )
        bounded_ordered_pred_np = ordered_pred_np[:n_path]
        raw_weekly_pred = raw_ordered_pred_np[:, :horizon, median_idx].sum(axis=1)
        bounded_weekly_pred = bounded_ordered_pred_np[:, :horizon, median_idx].sum(axis=1)
        weekly_abs = np.abs(weekly_actual)
        actual_abs_median = float(np.median(weekly_abs)) if weekly_abs.size else 0.0
        actual_mean_abs = float(np.mean(weekly_abs)) if weekly_abs.size else 0.0
        cap_value = float(weekly_median_cap)
        metrics.update(cap_diagnostics)
        metrics["weekly_raw_magnitude_ratio"] = magnitude_ratio(weekly_actual, raw_weekly_pred)
        metrics["weekly_bounded_magnitude_ratio"] = magnitude_ratio(
            weekly_actual,
            bounded_weekly_pred,
        )
        metrics["cap_to_actual_abs_median_ratio"] = (
            cap_value / actual_abs_median if actual_abs_median > 1e-12 else 0.0
        )
        metrics["cap_to_actual_mean_abs_ratio"] = (
            cap_value / actual_mean_abs if actual_mean_abs > 1e-12 else 0.0
        )
        metrics["weekly_magnitude_ratio"] = metrics["weekly_bounded_magnitude_ratio"]
    else:
        metrics.setdefault("weekly_raw_magnitude_ratio", metrics.get("weekly_magnitude_ratio"))
        metrics.setdefault("weekly_median_bound_applied_rate", 0.0)
    return metrics
