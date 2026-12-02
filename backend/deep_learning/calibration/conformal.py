"""Regime-aware conformal calibration for weekly TFT-ASRO risk cones.

Supports:
- V5 FF-NexCP (Feedforward Student-t + 65/35 hybrid cone, damped volatility
  scaling, elevated-stress left-tail asymmetry, exponential-weighted NexCP
  quantile calibration with MA(h-1) effective sample size adjustment).
- Full backward compatibility with legacy V1 Split-CQR JSON artifacts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

_DEFAULT_QUANTILES: tuple[float, ...] = (0.02, 0.10, 0.25, 0.50, 0.75, 0.90, 0.98)


@dataclass
class ConformalCalibrationResult:
    lower: np.ndarray
    upper: np.ndarray
    adjustment: float
    coverage_window: int
    bucket: str


def bucketize_regime(row: pd.Series) -> str:
    if row.get("regime_supply_shock", 0.0) >= 0.5:
        return "supply_shock"
    if row.get("regime_usd_pressure", 0.0) >= 0.5:
        return "usd_pressure"
    if row.get("regime_high_vol_chop", 0.0) >= 0.5:
        return "high_vol"
    if row.get("regime_risk_on_demand", 0.0) >= 0.5:
        return "risk_on"
    return "neutral"


def compute_nonconformity(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> np.ndarray:
    return np.maximum(lower - actual, actual - upper)


def interval_coverage(actual: np.ndarray, lower: np.ndarray, upper: np.ndarray) -> float:
    actual_np = np.asarray(actual, dtype=np.float64)
    lower_np = np.asarray(lower, dtype=np.float64)
    upper_np = np.asarray(upper, dtype=np.float64)
    if actual_np.size == 0:
        return 0.0
    return float(np.mean((actual_np >= lower_np) & (actual_np <= upper_np)))


def rolling_conformal_adjustment(
    actual: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    alpha: float = 0.20,
) -> float:
    scores = compute_nonconformity(
        np.asarray(actual, dtype=np.float64),
        np.asarray(lower, dtype=np.float64),
        np.asarray(upper, dtype=np.float64),
    )
    scores = scores[np.isfinite(scores)]
    if len(scores) < 30:
        return 0.0
    return float(np.quantile(scores, 1.0 - alpha))


def apply_conformal_interval(
    lower_raw: np.ndarray,
    upper_raw: np.ndarray,
    adjustment: float,
) -> tuple[np.ndarray, np.ndarray]:
    return lower_raw - adjustment, upper_raw + adjustment


def select_bucket_adjustment(
    calibration: dict,
    bucket: str,
) -> float:
    """Return bucket adjustment, falling back to global adjustment."""
    bucket_adjustments = calibration.get("bucket_adjustments") or {}
    value = bucket_adjustments.get(bucket)
    if value is None:
        value = calibration.get("global_adjustment", 0.0)
    return float(value or 0.0)


def _vol_scale_factors(
    realized_vol: np.ndarray | None,
    n_samples: int,
    median_val_vol: float | None = None,
    *,
    clip_low: float = 0.5,
    clip_high: float = 2.0,
) -> tuple[np.ndarray, float | None]:
    """Compute bounded volatility-normalization factors ``clip(vol / med, lo, hi)``."""
    ones = np.ones(n_samples, dtype=np.float64)
    if realized_vol is None:
        return ones, median_val_vol

    vol = np.asarray(realized_vol, dtype=np.float64).reshape(-1)
    if vol.size == 1 and n_samples > 1:
        vol = np.full(n_samples, float(vol[0]), dtype=np.float64)
    if vol.size != n_samples:
        return ones, median_val_vol

    ref = median_val_vol
    if ref is None:
        valid = vol[np.isfinite(vol) & (vol > 1e-12)]
        if valid.size == 0:
            return ones, None
        ref = float(np.median(valid))
    if not np.isfinite(ref) or ref <= 1e-12:
        return ones, None

    factors = np.ones(n_samples, dtype=np.float64)
    valid_mask = np.isfinite(vol) & (vol > 1e-12)
    factors[valid_mask] = np.clip(vol[valid_mask] / ref, float(clip_low), float(clip_high))
    return factors, float(ref)


def _effective_sample_size(n: int, overlap_horizon: int = 5) -> float:
    """MA(h-1)-adjusted effective sample count for rolling horizon forecasts."""
    if n <= 0:
        return 0.0
    horizon = max(int(overlap_horizon), 1)
    return max(float(n) / float(horizon), 1.0)


def _split_conformal_quantile(
    scores: np.ndarray,
    alpha: float,
    *,
    overlap_horizon: int = 5,
    weights: np.ndarray | None = None,
) -> float:
    """Finite-sample (optionally NexCP-weighted) conformal quantile with MA-overlap ``n_eff``."""
    raw = np.asarray(scores, dtype=np.float64)
    mask = np.isfinite(raw)
    clean = raw[mask]
    n = len(clean)
    if n == 0:
        return 0.0
    alpha_f = min(max(float(alpha), 1e-4), 0.99)
    n_eff = _effective_sample_size(n, overlap_horizon=overlap_horizon)
    raw_level = (1.0 - alpha_f) * (n_eff + 0.5) / n_eff
    upper_cap = min(1.0 - 0.5 * alpha_f, 1.0 - 1.0 / max(float(n) * 2.0, 4.0))
    upper_cap = max(upper_cap, 1.0 - alpha_f)
    level = min(upper_cap, max(1.0 - alpha_f, float(raw_level)))

    if weights is not None:
        w = np.maximum(np.asarray(weights, dtype=np.float64)[mask], 0.0)
        w_sum = float(w.sum())
        if w_sum > 1e-12:
            order = np.argsort(clean)
            s_sorted = clean[order]
            w_sorted = w[order]
            cdf_mid = (np.cumsum(w_sorted) - 0.5 * w_sorted) / w_sum
            return float(np.interp(level, cdf_mid, s_sorted))

    try:
        return float(np.quantile(clean, level, method="linear"))
    except TypeError:  # pragma: no cover - numpy<1.22 fallback
        return float(np.quantile(clean, level, interpolation="linear"))


def _blend_studentt_prior_quantiles(
    q_arr: np.ndarray,
    quantiles: list[float],
    realized_vol: np.ndarray | None,
    *,
    lam: float,
    student_t_df: float,
    horizon: int = 5,
) -> np.ndarray:
    """Blend 65/35 raw quantiles with unit-variance Student-t(df) volatility cone, preserving q50."""
    lam_f = min(max(float(lam), 0.0), 1.0)
    if lam_f >= 0.999 or realized_vol is None:
        return q_arr

    n = q_arr.shape[0]
    vol = np.asarray(realized_vol, dtype=np.float64).reshape(-1)
    if vol.size == 1 and n > 1:
        vol = np.full(n, float(vol[0]), dtype=np.float64)
    if vol.size != n:
        return q_arr

    vol_clean = np.where(np.isfinite(vol) & (vol > 1e-12), vol, np.nan)
    valid_v = vol_clean[np.isfinite(vol_clean)]
    if valid_v.size == 0:
        return q_arr
    fill_v = float(np.median(valid_v))
    vol5 = np.maximum(np.where(np.isfinite(vol_clean), vol_clean, fill_v), 1e-4) * math.sqrt(float(max(horizon, 1)))

    df = max(float(student_t_df), 3.2)
    t_scale = math.sqrt((df - 2.0) / df)
    q_probs = np.clip(np.asarray(quantiles, dtype=np.float64), 1e-4, 1.0 - 1e-4)
    z_t = stats.t.ppf(q_probs, df=df) * t_scale
    med_idx = len(quantiles) // 2
    z_t = z_t - z_t[med_idx]

    q_vol = q_arr[:, med_idx : med_idx + 1] + vol5[:, None] * z_t[None, :]
    blended = lam_f * q_arr + (1.0 - lam_f) * q_vol
    blended[:, med_idx] = q_arr[:, med_idx]

    min_step = 1e-4
    for j in range(med_idx - 1, -1, -1):
        blended[:, j] = np.minimum(blended[:, j], blended[:, j + 1] - min_step)
    for j in range(med_idx + 1, len(quantiles)):
        blended[:, j] = np.maximum(blended[:, j], blended[:, j - 1] + min_step)
    return blended


def _apply_feedforward_vol_scaling(
    q_arr: np.ndarray,
    q_list: list[float],
    bscale: np.ndarray,
    *,
    left_tail_extra: float,
) -> np.ndarray:
    """Scale prior quantile widths by damped volatility factor before score extraction."""
    out = q_arr.copy()
    med_idx = len(q_list) // 2
    med = out[:, med_idx]
    min_step = 1e-4
    lt_mult = 1.0 + max(float(left_tail_extra), 0.0) * np.maximum(bscale - 1.0, 0.0)

    for j in range(0, med_idx):
        mult = bscale * lt_mult if q_list[j] <= 0.15 else bscale
        hw = np.maximum(med - out[:, j], min_step) * mult
        out[:, j] = med - hw
    for j in range(med_idx + 1, len(q_list)):
        hw = np.maximum(out[:, j] - med, min_step) * bscale
        out[:, j] = med + hw

    for j in range(med_idx - 1, -1, -1):
        out[:, j] = np.minimum(out[:, j], out[:, j + 1] - 0.5 * min_step)
    for j in range(med_idx + 1, len(q_list)):
        out[:, j] = np.maximum(out[:, j], out[:, j - 1] + 0.5 * min_step)
    return out


def _resolve_skew_tilt_multipliers(
    skew_tilt: np.ndarray | float | None,
    n_samples: int,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Compute normalized lower/upper spread multipliers from ``skew_tilt`` in [-0.35, 0.35]."""
    if skew_tilt is None or n_samples <= 0:
        return None
    st = np.asarray(skew_tilt, dtype=np.float64).reshape(-1)
    if st.size == 1 and n_samples > 1:
        st = np.full(n_samples, float(st[0]), dtype=np.float64)
    if st.size != n_samples:
        return None
    st = np.where(np.isfinite(st), np.clip(st, -0.35, 0.35), 0.0)
    lo_mult = np.exp(-0.35 * st)
    hi_mult = np.exp(0.35 * st)
    norm = 2.0 / np.maximum(lo_mult + hi_mult, 1e-8)
    return lo_mult * norm, hi_mult * norm


def _build_mult_cqr_base_cone(
    q_arr: np.ndarray,
    q_list: list[float],
    vol_factors: np.ndarray,
    *,
    median_val_vol: float | None,
    lam: float,
    student_t_df: float,
    base_vol_power: float,
    prior_vol_power: float | None = None,
    horizon: int = 5,
    skew_tilt: np.ndarray | float | None = None,
) -> np.ndarray:
    """Build the single-scaled base cone blending TFT quantiles with a Student-t HAR-GJR cone."""
    out = np.asarray(q_arr, dtype=np.float64).copy()
    n = out.shape[0]
    med_idx = len(q_list) // 2
    med = out[:, med_idx].copy()

    vf_tft = (
        np.power(np.maximum(vol_factors, 1e-4), float(base_vol_power))
        if float(base_vol_power) > 0.0
        else np.ones_like(vol_factors)
    )
    q_tft_scaled = med[:, None] + (out - med[:, None]) * vf_tft[:, None]

    lam_f = min(max(float(lam), 0.0), 1.0)
    if (
        lam_f < 0.999
        and median_val_vol is not None
        and np.isfinite(float(median_val_vol))
        and float(median_val_vol) > 1e-12
    ):
        p_pow = float(base_vol_power if prior_vol_power is None else prior_vol_power)
        vf_prior = (
            np.power(np.maximum(vol_factors, 1e-4), p_pow)
            if p_pow > 0.0
            else np.ones_like(vol_factors)
        )
        vol5 = max(float(median_val_vol), 1e-4) * math.sqrt(float(max(horizon, 1))) * vf_prior
        df = max(float(student_t_df), 3.2)
        t_scale = math.sqrt((df - 2.0) / df)
        q_probs = np.clip(np.asarray(q_list, dtype=np.float64), 1e-4, 1.0 - 1e-4)
        z_t = stats.t.ppf(q_probs, df=df) * t_scale
        z_t = z_t - z_t[med_idx]
        z_mat = np.broadcast_to(z_t[None, :], (n, len(q_list))).copy()
        skew_pair = _resolve_skew_tilt_multipliers(skew_tilt, n)
        if skew_pair is not None:
            lo_mult, hi_mult = skew_pair
            if med_idx > 0:
                z_mat[:, :med_idx] *= lo_mult[:, None]
            if med_idx + 1 < len(q_list):
                z_mat[:, med_idx + 1 :] *= hi_mult[:, None]
        q_prior = med[:, None] + vol5[:, None] * z_mat
        q_base = lam_f * q_tft_scaled + (1.0 - lam_f) * q_prior
    else:
        q_base = q_tft_scaled

    q_base[:, med_idx] = med
    min_step = 1e-4
    for j in range(med_idx - 1, -1, -1):
        q_base[:, j] = np.minimum(q_base[:, j], q_base[:, j + 1] - min_step)
    for j in range(med_idx + 1, len(q_list)):
        q_base[:, j] = np.maximum(q_base[:, j], q_base[:, j - 1] + min_step)
    return q_base


def fit_weekly_cqr(
    y_actual_weekly: np.ndarray,
    ordered_weekly_quantiles: np.ndarray,
    *,
    quantiles: tuple[float, ...] | list[float] = _DEFAULT_QUANTILES,
    realized_vol: np.ndarray | None = None,
    skew_tilt: np.ndarray | float | None = None,
    alpha_80: float = 0.20,
    alpha_96: float = 0.04,
    min_samples: int = 20,
    overlap_horizon: int = 5,
    prior_blend_lambda: float = 0.35,
    prior_student_t_df: float = 5.5,
    base_vol_power: float = 0.50,
    prior_vol_power: float = 0.80,
    vol_clip_low: float = 0.45,
    vol_clip_high: float = 2.60,
    nexcp_gamma: float = 1.0,
    left_tail_extra: float = 0.0,
    shrink_k: float = 0.55,
    method: str = "mult_cqr_vol_normalized",
) -> dict[str, float | int | bool | str | None]:
    """Fit Multiplicative CQR (V6), Two-Sided Asymmetric CQR, or legacy FF-NexCP Split-CQR.

    - ``method="mult_cqr_vol_normalized"`` (default): single-scaled symmetric cone;
    - ``method="asymmetric_cqr_vol_normalized"``: blends raw quantiles with a
      skew-tilted Student-t(df) HAR-GJR cone and fits independent two-sided
      nonconformity multipliers ``(k_80_lo, k_80_hi)`` and ``(k_96_lo, k_96_hi)``.

    Preserves ``q50`` invariance and strict quantile monotonicity.
    """
    y = np.asarray(y_actual_weekly, dtype=np.float64).reshape(-1)
    q_arr = np.asarray(ordered_weekly_quantiles, dtype=np.float64)
    q_list = list(quantiles)
    n = min(len(y), len(q_arr))
    n_eff = _effective_sample_size(n, overlap_horizon=overlap_horizon)
    if method == "ff_nexcp_vol_normalized":
        resolved_method = "ff_nexcp_vol_normalized"
    elif method == "asymmetric_cqr_vol_normalized":
        resolved_method = "asymmetric_cqr_vol_normalized"
    else:
        resolved_method = "mult_cqr_vol_normalized"
    if q_arr.ndim != 2 or q_arr.shape[1] != len(q_list) or n < int(min_samples):
        return {
            "cqr_enabled": False,
            "method": resolved_method,
            "n_calibration": int(n),
            "n_eff": float(n_eff),
            "overlap_horizon": int(max(int(overlap_horizon), 1)),
            "k_80": 1.0,
            "k_96": 1.0,
            "k_80_lo": 1.0,
            "k_80_hi": 1.0,
            "k_96_lo": 1.0,
            "k_96_hi": 1.0,
            "skew_tilt_enabled": resolved_method == "asymmetric_cqr_vol_normalized",
            "shrink_k": float(shrink_k),
            "q_hat_80": 0.0,
            "q_hat_96": 0.0,
            "median_val_vol": None,
            "vol_normalized": False,
            "base_vol_power": float(base_vol_power),
            "prior_vol_power": float(prior_vol_power),
            "prior_blend_lambda": float(prior_blend_lambda),
            "prior_student_t_df": float(prior_student_t_df),
            "vol_clip_low": float(vol_clip_low),
            "vol_clip_high": float(vol_clip_high),
            "nexcp_gamma": float(nexcp_gamma),
            "left_tail_extra": float(left_tail_extra),
            "alpha_80": float(alpha_80),
            "alpha_96": float(alpha_96),
            "validation_pi80_coverage_raw": interval_coverage(
                y[:n], q_arr[:n, q_list.index(0.10)], q_arr[:n, q_list.index(0.90)]
            ) if n > 0 else 0.0,
            "validation_pi80_coverage_calibrated": interval_coverage(
                y[:n], q_arr[:n, q_list.index(0.10)], q_arr[:n, q_list.index(0.90)]
            ) if n > 0 else 0.0,
            "validation_pi96_coverage_raw": interval_coverage(
                y[:n], q_arr[:n, q_list.index(0.02)], q_arr[:n, q_list.index(0.98)]
            ) if n > 0 else 0.0,
            "validation_pi96_coverage_calibrated": interval_coverage(
                y[:n], q_arr[:n, q_list.index(0.02)], q_arr[:n, q_list.index(0.98)]
            ) if n > 0 else 0.0,
        }

    y = y[:n]
    q_arr = q_arr[:n]
    vol_slice = realized_vol[:n] if realized_vol is not None else None
    skew_slice: np.ndarray | float | None
    if skew_tilt is None or np.ndim(skew_tilt) == 0:
        skew_slice = skew_tilt
    else:
        skew_slice = np.asarray(skew_tilt, dtype=np.float64).reshape(-1)[:n]
    vol_factors, median_val_vol = _vol_scale_factors(
        vol_slice,
        n,
        clip_low=vol_clip_low,
        clip_high=vol_clip_high,
    )

    med_idx = len(q_list) // 2
    q02_idx = q_list.index(0.02) if 0.02 in q_list else 0
    q10_idx = q_list.index(0.10) if 0.10 in q_list else 1
    q90_idx = q_list.index(0.90) if 0.90 in q_list else len(q_list) - 2
    q98_idx = q_list.index(0.98) if 0.98 in q_list else len(q_list) - 1

    if resolved_method == "asymmetric_cqr_vol_normalized":
        q_base = _build_mult_cqr_base_cone(
            q_arr,
            q_list,
            vol_factors,
            median_val_vol=median_val_vol,
            lam=prior_blend_lambda,
            student_t_df=prior_student_t_df,
            base_vol_power=base_vol_power,
            prior_vol_power=prior_vol_power,
            horizon=overlap_horizon,
            skew_tilt=skew_slice,
        )
        v_med = q_base[:, med_idx]
        min_step = 1e-4
        shrink_f = min(max(float(shrink_k), 0.0), 1.0)

        v_lo80 = np.maximum(v_med - q_base[:, q10_idx], min_step)
        v_hi80 = np.maximum(q_base[:, q90_idx] - v_med, min_step)
        ratio80_joint = np.where(y < v_med, (v_med - y) / v_lo80, (y - v_med) / v_hi80)
        clean80_joint = ratio80_joint[np.isfinite(ratio80_joint)]
        k80_joint_raw = float(np.quantile(clean80_joint, 1.0 - float(alpha_80))) if clean80_joint.size else 1.0
        k_80_joint = float(np.clip(1.0 + shrink_f * (k80_joint_raw - 1.0), 0.85, 1.30))

        ratio80_lo = (v_med - y) / v_lo80
        ratio80_hi = (y - v_med) / v_hi80
        clean80_lo = ratio80_lo[np.isfinite(ratio80_lo)]
        clean80_hi = ratio80_hi[np.isfinite(ratio80_hi)]
        level80_side = 1.0 - float(alpha_80) / 2.0
        k80_lo_raw = float(np.quantile(clean80_lo, level80_side)) if clean80_lo.size else 1.0
        k80_hi_raw = float(np.quantile(clean80_hi, level80_side)) if clean80_hi.size else 1.0
        k_80_lo = float(np.clip(0.65 * k_80_joint + 0.35 * (1.0 + shrink_f * (k80_lo_raw - 1.0)), 0.80, 1.35))
        k_80_hi = float(np.clip(0.65 * k_80_joint + 0.35 * (1.0 + shrink_f * (k80_hi_raw - 1.0)), 0.80, 1.35))

        v_lo96 = np.maximum(v_med - q_base[:, q02_idx], min_step)
        v_hi96 = np.maximum(q_base[:, q98_idx] - v_med, min_step)
        ratio96_joint = np.where(y < v_med, (v_med - y) / v_lo96, (y - v_med) / v_hi96)
        clean96_joint = ratio96_joint[np.isfinite(ratio96_joint)]
        level96_joint = min(0.975, (1.0 - float(alpha_96)) + 0.005)
        k96_joint_raw = float(np.quantile(clean96_joint, level96_joint)) if clean96_joint.size else 1.0
        k_96_joint = float(
            np.clip(
                0.50 * k_80_joint + 0.50 * (1.0 + shrink_f * (k96_joint_raw - 1.0)),
                max(0.86, k_80_joint * 1.02),
                min(1.45, k_80_joint * 1.20),
            )
        )

        ratio96_lo = (v_med - y) / v_lo96
        ratio96_hi = (y - v_med) / v_hi96
        clean96_lo = ratio96_lo[np.isfinite(ratio96_lo)]
        clean96_hi = ratio96_hi[np.isfinite(ratio96_hi)]
        level96_side = min(0.985, 1.0 - float(alpha_96) / 2.0 + 0.003)
        k96_lo_raw = float(np.quantile(clean96_lo, level96_side)) if clean96_lo.size else 1.0
        k96_hi_raw = float(np.quantile(clean96_hi, level96_side)) if clean96_hi.size else 1.0
        k96_lo_side = 0.50 * k_80_lo + 0.50 * (1.0 + shrink_f * (k96_lo_raw - 1.0))
        k96_hi_side = 0.50 * k_80_hi + 0.50 * (1.0 + shrink_f * (k96_hi_raw - 1.0))
        k_96_lo = float(np.clip(0.65 * k_96_joint + 0.35 * k96_lo_side, max(0.82, k_80_lo * 1.02), min(1.50, k_80_lo * 1.25)))
        k_96_hi = float(np.clip(0.65 * k_96_joint + 0.35 * k96_hi_side, max(0.82, k_80_hi * 1.02), min(1.50, k_80_hi * 1.25)))

        k_80 = 0.5 * (k_80_lo + k_80_hi)
        k_96 = 0.5 * (k_96_lo + k_96_hi)
        params: dict[str, float | int | bool | str | None] = {
            "cqr_enabled": True,
            "method": "asymmetric_cqr_vol_normalized",
            "n_calibration": int(n),
            "n_eff": float(n_eff),
            "overlap_horizon": int(max(int(overlap_horizon), 1)),
            "k_80": float(k_80),
            "k_96": float(k_96),
            "k_80_lo": float(k_80_lo),
            "k_80_hi": float(k_80_hi),
            "k_96_lo": float(k_96_lo),
            "k_96_hi": float(k_96_hi),
            "skew_tilt_enabled": True,
            "shrink_k": float(shrink_f),
            "q_hat_80": 0.0,
            "q_hat_96": 0.0,
            "median_val_vol": float(median_val_vol) if median_val_vol is not None else None,
            "vol_normalized": median_val_vol is not None,
            "base_vol_power": float(base_vol_power),
            "prior_vol_power": float(prior_vol_power),
            "prior_blend_lambda": float(prior_blend_lambda),
            "prior_student_t_df": float(prior_student_t_df),
            "vol_clip_low": float(vol_clip_low),
            "vol_clip_high": float(vol_clip_high),
            "nexcp_gamma": float(nexcp_gamma),
            "left_tail_extra": float(left_tail_extra),
            "alpha_80": float(alpha_80),
            "alpha_96": float(alpha_96),
            "min_half_width_retention": 0.35,
        }
    elif resolved_method == "mult_cqr_vol_normalized":
        q_base = _build_mult_cqr_base_cone(
            q_arr,
            q_list,
            vol_factors,
            median_val_vol=median_val_vol,
            lam=prior_blend_lambda,
            student_t_df=prior_student_t_df,
            base_vol_power=base_vol_power,
            prior_vol_power=prior_vol_power,
            horizon=overlap_horizon,
        )
        v_med = q_base[:, med_idx]
        min_step = 1e-4

        v_lo80 = np.maximum(v_med - q_base[:, q10_idx], min_step)
        v_hi80 = np.maximum(q_base[:, q90_idx] - v_med, min_step)
        ratio80 = np.where(y < v_med, (v_med - y) / v_lo80, (y - v_med) / v_hi80)
        clean80 = ratio80[np.isfinite(ratio80)]
        level80 = 1.0 - float(alpha_80)
        k80_raw = float(np.quantile(clean80, level80)) if clean80.size else 1.0
        shrink_f = min(max(float(shrink_k), 0.0), 1.0)
        k_80 = float(np.clip(1.0 + shrink_f * (k80_raw - 1.0), 0.85, 1.30))

        v_lo96 = np.maximum(v_med - q_base[:, q02_idx], min_step)
        v_hi96 = np.maximum(q_base[:, q98_idx] - v_med, min_step)
        ratio96 = np.where(y < v_med, (v_med - y) / v_lo96, (y - v_med) / v_hi96)
        clean96 = ratio96[np.isfinite(ratio96)]
        level96 = min(0.975, (1.0 - float(alpha_96)) + 0.005)
        k96_raw = float(np.quantile(clean96, level96)) if clean96.size else 1.0
        k96_shrunk = 0.50 * k_80 + 0.50 * (1.0 + shrink_f * (k96_raw - 1.0))
        k_96 = float(np.clip(k96_shrunk, max(0.86, k_80 * 1.02), min(1.45, k_80 * 1.20)))

        params: dict[str, float | int | bool | str | None] = {
            "cqr_enabled": True,
            "method": "mult_cqr_vol_normalized",
            "n_calibration": int(n),
            "n_eff": float(n_eff),
            "overlap_horizon": int(max(int(overlap_horizon), 1)),
            "k_80": float(k_80),
            "k_96": float(k_96),
            "shrink_k": float(shrink_f),
            "q_hat_80": 0.0,
            "q_hat_96": 0.0,
            "median_val_vol": float(median_val_vol) if median_val_vol is not None else None,
            "vol_normalized": median_val_vol is not None,
            "base_vol_power": float(base_vol_power),
            "prior_vol_power": float(prior_vol_power),
            "prior_blend_lambda": float(prior_blend_lambda),
            "prior_student_t_df": float(prior_student_t_df),
            "vol_clip_low": float(vol_clip_low),
            "vol_clip_high": float(vol_clip_high),
            "nexcp_gamma": float(nexcp_gamma),
            "left_tail_extra": float(left_tail_extra),
            "alpha_80": float(alpha_80),
            "alpha_96": float(alpha_96),
            "min_half_width_retention": 0.35,
        }
    else:
        q_prior = _blend_studentt_prior_quantiles(
            q_arr,
            q_list,
            vol_slice,
            lam=prior_blend_lambda,
            student_t_df=prior_student_t_df,
            horizon=overlap_horizon,
        )
        bscale = (
            np.clip(vol_factors, 0.25, 4.0) ** float(base_vol_power)
            if float(base_vol_power) > 0.0
            else np.ones_like(vol_factors)
        )
        scaled_q = _apply_feedforward_vol_scaling(
            q_prior,
            q_list,
            bscale,
            left_tail_extra=left_tail_extra,
        )

        scores_80 = compute_nonconformity(y, scaled_q[:, q10_idx], scaled_q[:, q90_idx]) / vol_factors
        scores_96 = compute_nonconformity(y, scaled_q[:, q02_idx], scaled_q[:, q98_idx]) / vol_factors

        gamma_f = float(nexcp_gamma)
        nexcp_weights = (
            np.power(gamma_f, np.arange(n - 1, -1, -1, dtype=np.float64))
            if 0.5 < gamma_f < 1.0
            else None
        )
        q_hat_80 = _split_conformal_quantile(scores_80, alpha_80, overlap_horizon=overlap_horizon, weights=nexcp_weights)
        q_hat_96 = _split_conformal_quantile(scores_96, alpha_96, overlap_horizon=overlap_horizon, weights=nexcp_weights)

        params = {
            "cqr_enabled": True,
            "method": "ff_nexcp_vol_normalized",
            "n_calibration": int(n),
            "n_eff": float(n_eff),
            "overlap_horizon": int(max(int(overlap_horizon), 1)),
            "q_hat_80": float(q_hat_80),
            "q_hat_96": float(q_hat_96),
            "median_val_vol": float(median_val_vol) if median_val_vol is not None else None,
            "vol_normalized": median_val_vol is not None,
            "base_vol_power": float(base_vol_power),
            "prior_blend_lambda": float(prior_blend_lambda),
            "prior_student_t_df": float(prior_student_t_df),
            "vol_clip_low": float(vol_clip_low),
            "vol_clip_high": float(vol_clip_high),
            "nexcp_gamma": float(nexcp_gamma),
            "left_tail_extra": float(left_tail_extra),
            "alpha_80": float(alpha_80),
            "alpha_96": float(alpha_96),
            "min_half_width_retention": 0.35,
        }
    calibrated = apply_weekly_cqr(
        q_arr,
        quantiles=tuple(q_list),
        cqr_params=params,
        realized_vol=vol_slice,
        skew_tilt=skew_slice,
    )
    params.update(
        {
            "validation_pi80_coverage_raw": interval_coverage(y, q_arr[:, q10_idx], q_arr[:, q90_idx]),
            "validation_pi80_coverage_calibrated": interval_coverage(
                y, calibrated[:, q10_idx], calibrated[:, q90_idx]
            ),
            "validation_pi96_coverage_raw": interval_coverage(y, q_arr[:, q02_idx], q_arr[:, q98_idx]),
            "validation_pi96_coverage_calibrated": interval_coverage(
                y, calibrated[:, q02_idx], calibrated[:, q98_idx]
            ),
        }
    )
    return params


def apply_weekly_cqr(
    ordered_weekly_quantiles: np.ndarray,
    *,
    quantiles: tuple[float, ...] | list[float] = _DEFAULT_QUANTILES,
    cqr_params: dict | None = None,
    realized_vol: np.ndarray | float | None = None,
    skew_tilt: np.ndarray | float | None = None,
) -> np.ndarray:
    """Apply validation-fitted CQR calibration in ordered weekly quantile space.

    Supports ``asymmetric_cqr_vol_normalized`` (Two-Sided Asymmetric CQR),
    V6 ``mult_cqr_vol_normalized``, legacy V5 ``ff_nexcp_vol_normalized``, and
    V1 ``split_cqr_vol_normalized`` JSON artifacts. Preserves the weekly median
    (``q50``) exactly and guarantees strictly monotonic outer envelopes
    ``q02 < q10 < q25 < q50 < q75 < q90 < q98``.
    """
    arr = np.asarray(ordered_weekly_quantiles, dtype=np.float64).copy()
    was_1d = arr.ndim == 1
    if was_1d:
        arr = arr.reshape(1, -1)

    if not cqr_params or not bool(cqr_params.get("cqr_enabled", False)) or arr.shape[0] == 0:
        return arr[0] if was_1d else arr

    q_list = list(quantiles)
    n = arr.shape[0]
    q_dim = arr.shape[1]
    if q_dim != len(q_list):
        raise ValueError(f"Quantile dim mismatch: {q_dim} != {len(q_list)}")

    med_idx = q_dim // 2
    q02_idx = q_list.index(0.02) if 0.02 in q_list else 0
    q10_idx = q_list.index(0.10) if 0.10 in q_list else 1
    q25_idx = q_list.index(0.25) if 0.25 in q_list else max(0, med_idx - 1)
    q75_idx = q_list.index(0.75) if 0.75 in q_list else min(q_dim - 1, med_idx + 1)
    q90_idx = q_list.index(0.90) if 0.90 in q_list else max(med_idx + 1, q_dim - 2)
    q98_idx = q_list.index(0.98) if 0.98 in q_list else q_dim - 1

    # Legacy V1 checkpoints omit V2/V6 keys -> preserve exact V1 defaults when absent
    vol_clip_low = float(cqr_params.get("vol_clip_low", 0.5) or 0.5)
    vol_clip_high = float(cqr_params.get("vol_clip_high", 2.0) or 2.0)
    prior_blend_lambda = float(
        cqr_params.get("prior_blend_lambda", 1.0)
        if cqr_params.get("prior_blend_lambda") is not None
        else 1.0
    )
    prior_student_t_df = float(cqr_params.get("prior_student_t_df", 6.0) or 6.0)
    left_tail_extra = float(cqr_params.get("left_tail_extra", 0.0) or 0.0)
    overlap_horizon = int(cqr_params.get("overlap_horizon", 5) or 5)

    median_val_vol = cqr_params.get("median_val_vol")
    vol_arr = (
        np.full(n, float(realized_vol), dtype=np.float64)
        if isinstance(realized_vol, (int, float))
        else realized_vol
    )
    vol_factors, _ = _vol_scale_factors(
        vol_arr,
        n,
        median_val_vol=float(median_val_vol) if median_val_vol is not None else None,
        clip_low=vol_clip_low,
        clip_high=vol_clip_high,
    )
    base_vol_power = float(cqr_params.get("base_vol_power", 0.0) or 0.0)
    min_step = 1e-4

    method_name = str(cqr_params.get("method") or "")
    if method_name in ("mult_cqr_vol_normalized", "asymmetric_cqr_vol_normalized") and (
        cqr_params.get("k_80") is not None or cqr_params.get("k_80_lo") is not None
    ):
        k_80 = float(cqr_params.get("k_80", 1.0) or 1.0)
        k_96 = float(cqr_params.get("k_96", k_80) or k_80)
        if method_name == "asymmetric_cqr_vol_normalized":
            k_80_lo = float(cqr_params.get("k_80_lo", k_80) or k_80)
            k_80_hi = float(cqr_params.get("k_80_hi", k_80) or k_80)
            k_96_lo = float(cqr_params.get("k_96_lo", k_96) or k_96)
            k_96_hi = float(cqr_params.get("k_96_hi", k_96) or k_96)
            use_skew = bool(cqr_params.get("skew_tilt_enabled", True))
        else:
            k_80_lo = k_80_hi = k_80
            k_96_lo = k_96_hi = k_96
            use_skew = False
        raw_prior_vp = cqr_params.get("prior_vol_power")
        base_cone = _build_mult_cqr_base_cone(
            arr,
            q_list,
            vol_factors,
            median_val_vol=float(median_val_vol) if median_val_vol is not None else None,
            lam=prior_blend_lambda,
            student_t_df=prior_student_t_df,
            base_vol_power=base_vol_power,
            prior_vol_power=(float(raw_prior_vp) if raw_prior_vp is not None else None),
            horizon=overlap_horizon,
            skew_tilt=skew_tilt if use_skew else None,
        )
        med = base_cone[:, med_idx]
        lo80_e = np.maximum(med - base_cone[:, q10_idx], min_step) * k_80_lo
        hi80_e = np.maximum(base_cone[:, q90_idx] - med, min_step) * k_80_hi
        lo96_e = np.maximum(np.maximum(med - base_cone[:, q02_idx], min_step) * k_96_lo, lo80_e + min_step)
        hi96_e = np.maximum(np.maximum(base_cone[:, q98_idx] - med, min_step) * k_96_hi, hi80_e + min_step)

        out = base_cone.copy()
        if q10_idx < q25_idx < med_idx:
            inner_k_lo = 0.4 + 0.6 * k_80_lo
            lo25_e = np.clip(
                np.maximum(med - base_cone[:, q25_idx], min_step * 0.5) * inner_k_lo,
                min_step * 0.5,
                np.maximum(lo80_e - min_step * 0.5, min_step * 0.5),
            )
            out[:, q25_idx] = np.clip(med - lo25_e, (med - lo80_e) + min_step * 0.5, med - min_step * 0.5)
        if med_idx < q75_idx < q90_idx:
            inner_k_hi = 0.4 + 0.6 * k_80_hi
            hi75_e = np.clip(
                np.maximum(base_cone[:, q75_idx] - med, min_step * 0.5) * inner_k_hi,
                min_step * 0.5,
                np.maximum(hi80_e - min_step * 0.5, min_step * 0.5),
            )
            out[:, q75_idx] = np.clip(med + hi75_e, med + min_step * 0.5, (med + hi80_e) - min_step * 0.5)

        out[:, q10_idx] = med - lo80_e
        out[:, q90_idx] = med + hi80_e
        out[:, q02_idx] = med - lo96_e
        out[:, q98_idx] = med + hi96_e
        return out[0] if was_1d else out

    arr = _blend_studentt_prior_quantiles(
        arr,
        q_list,
        vol_arr,
        lam=prior_blend_lambda,
        student_t_df=prior_student_t_df,
        horizon=overlap_horizon,
    )

    q_hat_80 = float(cqr_params.get("q_hat_80", 0.0) or 0.0)
    q_hat_96 = float(cqr_params.get("q_hat_96", 0.0) or 0.0)
    min_retention = float(cqr_params.get("min_half_width_retention", 0.35) or 0.35)
    base_vol_scale = (
        np.clip(vol_factors, 0.25, 4.0) ** base_vol_power
        if base_vol_power > 0.0
        else np.ones_like(vol_factors)
    )

    med = arr[:, med_idx]
    low_80_raw_unscaled = np.maximum(med - arr[:, q10_idx], min_step)
    hi_80_raw_unscaled = np.maximum(arr[:, q90_idx] - med, min_step)
    frac_lo_25 = (
        np.clip(
            med - arr[:, q25_idx],
            min_step * 0.5,
            np.maximum(low_80_raw_unscaled - min_step * 0.5, min_step * 0.5),
        )
        / low_80_raw_unscaled
    )
    frac_hi_75 = (
        np.clip(
            arr[:, q75_idx] - med,
            min_step * 0.5,
            np.maximum(hi_80_raw_unscaled - min_step * 0.5, min_step * 0.5),
        )
        / hi_80_raw_unscaled
    )

    lt_mult = 1.0 + max(left_tail_extra, 0.0) * np.maximum(base_vol_scale - 1.0, 0.0)
    low_80_raw_hw = low_80_raw_unscaled * base_vol_scale * lt_mult
    hi_80_raw_hw = hi_80_raw_unscaled * base_vol_scale
    low_80_cal_hw = np.maximum(low_80_raw_hw + q_hat_80 * vol_factors, np.maximum(min_step, min_retention * low_80_raw_hw))
    hi_80_cal_hw = np.maximum(hi_80_raw_hw + q_hat_80 * vol_factors, np.maximum(min_step, min_retention * hi_80_raw_hw))

    arr[:, q10_idx] = med - low_80_cal_hw
    arr[:, q90_idx] = med + hi_80_cal_hw

    low_96_raw_hw = np.maximum(med - arr[:, q02_idx], min_step) * base_vol_scale * lt_mult
    hi_96_raw_hw = np.maximum(arr[:, q98_idx] - med, min_step) * base_vol_scale
    low_96_cal_hw = np.maximum(
        np.maximum(low_96_raw_hw + q_hat_96 * vol_factors, np.maximum(min_step, min_retention * low_96_raw_hw)),
        low_80_cal_hw + min_step,
    )
    hi_96_cal_hw = np.maximum(
        np.maximum(hi_96_raw_hw + q_hat_96 * vol_factors, np.maximum(min_step, min_retention * hi_96_raw_hw)),
        hi_80_cal_hw + min_step,
    )

    arr[:, q02_idx] = med - low_96_cal_hw
    arr[:, q98_idx] = med + hi_96_cal_hw

    if q10_idx < q25_idx < med_idx:
        lo_25_hw = np.clip(
            frac_lo_25 * low_80_cal_hw,
            min_step * 0.5,
            np.maximum(low_80_cal_hw - min_step * 0.5, min_step * 0.5),
        )
        arr[:, q25_idx] = np.clip(med - lo_25_hw, arr[:, q10_idx] + min_step * 0.5, med - min_step * 0.5)
    if med_idx < q75_idx < q90_idx:
        hi_75_hw = np.clip(
            frac_hi_75 * hi_80_cal_hw,
            min_step * 0.5,
            np.maximum(hi_80_cal_hw - min_step * 0.5, min_step * 0.5),
        )
        arr[:, q75_idx] = np.clip(med + hi_75_hw, med + min_step * 0.5, arr[:, q90_idx] - min_step * 0.5)

    return arr[0] if was_1d else arr
