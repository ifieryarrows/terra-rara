"""Decoupled Two-Pillar 5D Tactical Scenario, Physical+Financial & Skew Engine (v7).

Pure NumPy / SciPy / scikit-learn, 100% pure-JSON serializable, strictly causal
at forecast origin ``t``. Decomposes 5D forecasting into:
  1. Decoupled 2-head Triple-Barrier classifier (using shock-immune ``rv20_5d`` barrier scale):
       - Head 1A: ``P(Breakout vs Range)`` on volatility compression + LME 20d
         stock & CFTC COT open-interest flows;
       - Head 1B: ``P(Settled Bull vs Bear | Breakout)`` (``breakout_settled_close``)
         combining two orthogonal pillars: financial/macro ``z_dir`` (Core-6
         sign-guarded Ridge) + physical copper ``z_phys`` (LME stock flow, Cash-3M
         spread, COMEX-LME arb) + ``theta_z``, with non-negative weight constraints
         and cooling-only temperature;
  2. Direct affine return-space Ridge heads for ``MFE_5d`` and ``MAE_5d``;
  3. Direct affine return-space conditional scenario targets ``E[R | Bull, X]`` and ``E[R | Bear, X]``;
  4. Temperature-invariant conviction gate (``|z_signal| >= min_signal_z``) + prior-shift stance
     + Two-Pillar non-opposition guard (``max_pillar_opposition``) + ``skew_tilt`` for Two-Sided Asymmetric CQR.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

TACTICAL_5D_FEATURE_NAMES: tuple[str, ...] = (
    # Structural lead / macro-copper factors (0.0 when absent)
    "macro_equity_lead_1d",
    "miner_copper_lead_5d",
    "fx_copper_val_20d",
    "metal_pl_spread_10d",
    "macro_fair_value_zscore",
    "dxy_ret5",
    "cl_ret5",
    "gxc_ret20",
    "emfx_stretch_10d",
    # Causal price-action / momentum / stretch
    "r1",
    "r5",
    "close_sma_20_ratio",
    "signed_vol_ratio",
    "clv_1d",
    "dd_60",
    "rsi_14_c",
    # Causal volatility & asymmetry context
    "log_rv5",
    "log_rv20",
    "vol_accel_5_20",
    "rsv_asym_5",
    "rsv_asym_20",
    "intraday_hl_5d",
    # Orthogonal Physical Copper & Positioning Pillar (0.0 when absent)
    "phys_comex_lme_arb_z60",
    "phys_lme_stock_chg5d",
    "phys_lme_spread_pct",
    "phys_cot_oi_chg20d",
    "phys_lme_stock_chg20d",
    # Extra causal anchors for compact heads
    "theta_5d_prior",
    "rv20",
)

BREAKOUT_FEATURE_NAMES: tuple[str, ...] = (
    "abs_z_dir",
    "vol_accel_5_20",
    "hl_to_rv20",
    "phys_cot_oi_chg20d",
    "phys_lme_stock_chg20d",
)

DIRECTION_FEATURE_NAMES: tuple[str, ...] = (
    "z_dir",
    "z_phys",
    "theta_z",
)

EXCURSION_FEATURE_NAMES: tuple[str, ...] = (
    "sigma_5d",
    "rv20_5d",
    "z_dir_sigma",
    "z_phys_sigma",
)

DEFAULT_BARRIER_KAPPA = 0.85
DEFAULT_CLOSE_THRESH = 0.50
DEFAULT_DIR_PROB_THRESHOLD = 0.515
DEFAULT_MIN_DIR_SHIFT = 0.025
DEFAULT_PROB_MARGIN = 0.025
DEFAULT_MIN_BREAKOUT_PROB = 0.45
DEFAULT_MIN_SIGNAL_Z = 0.85
DEFAULT_MAX_PILLAR_OPPOSITION = 0.15
DEFAULT_SIGMA_FLOOR = 0.008
DEFAULT_INVALIDATION_MULT = 1.05


def _first_numeric_series(
    df: pd.DataFrame,
    candidates: Sequence[str],
) -> Optional[pd.Series]:
    for col in candidates:
        if col in df.columns:
            return pd.to_numeric(df[col], errors="coerce").astype(np.float64)
    return None


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clipped = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _binary_logloss(logits: np.ndarray, y_bin: np.ndarray, temp: float) -> float:
    probs = np.clip(_sigmoid(logits / max(float(temp), 1e-3)), 1e-7, 1.0 - 1e-7)
    y_f = np.asarray(y_bin, dtype=np.float64)
    return float(-np.mean(y_f * np.log(probs) + (1.0 - y_f) * np.log(1.0 - probs)))


def _resolve_causal_sigma_5d(
    df: pd.DataFrame,
    rv20_arr: np.ndarray,
    har_gjr_params: Optional[Mapping[str, Any]] = None,
    *,
    horizon: int = 5,
    positions: Optional[np.ndarray | Sequence[int]] = None,
) -> np.ndarray:
    """Resolve strictly causal 5D volatility scale (HAR-GJR when valid, else rv20 * sqrt(h))."""
    sqrt_h = math.sqrt(float(max(int(horizon), 1)))
    if positions is not None:
        pos = np.asarray(positions, dtype=int).reshape(-1)
        pos = np.clip(pos, 0, max(len(df) - 1, 0))
        rv20_sub = rv20_arr[pos]
    else:
        pos = None
        rv20_sub = rv20_arr

    fallback = np.maximum(rv20_sub * sqrt_h, DEFAULT_SIGMA_FLOOR)
    if har_gjr_params is not None:
        try:
            from deep_learning.calibration.volatility_stress import (
                is_valid_har_gjr_params,
                predict_har_gjr_volatility_stress,
            )

            if is_valid_har_gjr_params(har_gjr_params):
                out = predict_har_gjr_volatility_stress(
                    df,
                    har_gjr_params,
                    positions=pos,
                )
                hv5 = np.asarray(out.get("hat_vol_5d"), dtype=np.float64)
                if hv5.shape == fallback.shape:
                    return np.where(
                        np.isfinite(hv5) & (hv5 > 1e-4),
                        np.maximum(hv5, DEFAULT_SIGMA_FLOOR),
                        fallback,
                    )
        except Exception as exc:
            logger.debug("HAR-GJR sigma_5d fallback to rv20 (%s)", exc)
    return fallback


def build_tactical_5d_features(
    df: pd.DataFrame,
) -> tuple[np.ndarray, list[str], np.ndarray]:
    """Build strictly causal tactical 5D feature matrix ``(N, D)``, names, and ``rv20``.

    Zero backward-fill (``.bfill()``) is used anywhere so mutating rows at
    index ``> t`` never alters features at ``<= t``.
    """
    n = len(df)
    if n == 0:
        return (
            np.empty((0, len(TACTICAL_5D_FEATURE_NAMES)), dtype=np.float64),
            list(TACTICAL_5D_FEATURE_NAMES),
            np.empty(0, dtype=np.float64),
        )

    close_s = _first_numeric_series(df, ("target_close", "close"))
    open_s = _first_numeric_series(df, ("target_open", "open"))
    high_s = _first_numeric_series(df, ("target_high", "high"))
    low_s = _first_numeric_series(df, ("target_low", "low"))

    r1_s = _first_numeric_series(
        df,
        ("HG=F_ret1", "HG_F_ret1", "observed_return_1d", "observed_ret_1d", "target"),
    )
    if r1_s is None and close_s is not None:
        safe_close = close_s.where(close_s > 0.0, np.nan)
        r1_s = np.log(safe_close).diff()
    if r1_s is None:
        r1_s = pd.Series(0.0, index=df.index, dtype=np.float64)
    else:
        r1_s = r1_s.fillna(0.0)

    r5_s = _first_numeric_series(df, ("HG=F_ret5", "HG_F_ret5"))
    if r5_s is None:
        r5_s = r1_s.rolling(5, min_periods=3).sum().fillna(0.0)
    else:
        r5_s = r5_s.fillna(0.0)

    rv20_s = _first_numeric_series(df, ("realized_vol_20d",))
    if rv20_s is None:
        rv20_s = r1_s.rolling(20, min_periods=5).std()
    rv20_s = rv20_s.ffill().fillna(0.012).clip(lower=1e-4)
    rv5_s = r1_s.rolling(5, min_periods=3).std().ffill().fillna(rv20_s).clip(lower=1e-4)

    close_sma20_s = _first_numeric_series(df, ("HG=F_close_sma_20_ratio", "HG_F_close_sma_20_ratio"))
    if close_sma20_s is None:
        if close_s is not None:
            safe_c = close_s.where(close_s > 0.0, np.nan).ffill()
            sma20 = safe_c.rolling(20, min_periods=5).mean()
            close_sma20_s = ((safe_c / sma20.replace(0.0, np.nan)) - 1.0).fillna(0.0)
        else:
            close_sma20_s = r1_s.rolling(20, min_periods=5).sum().fillna(0.0)
    else:
        close_sma20_s = close_sma20_s.fillna(0.0)

    signed_vol_s = _first_numeric_series(df, ("HG=F_signed_vol_ratio", "HG_F_signed_vol_ratio"))
    if signed_vol_s is None:
        r10_s = r1_s.rolling(10, min_periods=3).sum().fillna(0.0)
        signed_vol_s = np.sign(r10_s) * ((rv5_s / (rv20_s + 1e-6)) - 1.0).clip(-3.0, 3.0)
    else:
        signed_vol_s = signed_vol_s.fillna(0.0)

    clv_1d_s = _first_numeric_series(df, ("HG=F_clv_1d", "HG_F_clv_1d"))
    if clv_1d_s is None:
        if close_s is not None and high_s is not None and low_s is not None:
            c = close_s.where(close_s > 0.0, np.nan).ffill()
            h = np.maximum(high_s.where(high_s > 0.0, c).fillna(c), c)
            l = np.minimum(low_s.where(low_s > 0.0, c).fillna(c), c)
            rng_hl = h - l
            clv_1d_s = ((2.0 * c - h - l) / rng_hl.replace(0.0, np.nan)).fillna(0.0).clip(-1.0, 1.0)
        else:
            clv_1d_s = pd.Series(0.0, index=df.index, dtype=np.float64)
    else:
        clv_1d_s = clv_1d_s.fillna(0.0)

    dd_60_s = _first_numeric_series(df, ("HG=F_dd_60", "HG_F_dd_60"))
    if dd_60_s is None:
        if close_s is not None:
            safe_c = close_s.where(close_s > 0.0, np.nan).ffill()
            roll_max = safe_c.rolling(60, min_periods=1).max()
            dd_60_s = ((safe_c / roll_max.replace(0.0, np.nan)) - 1.0).fillna(0.0)
        else:
            cum_log = r1_s.cumsum()
            roll_peak = cum_log.rolling(60, min_periods=1).max()
            dd_60_s = (np.exp(np.minimum(cum_log - roll_peak, 0.0)) - 1.0).fillna(0.0)
    else:
        dd_60_s = dd_60_s.fillna(0.0)

    rsi_14_c_s = _first_numeric_series(df, ("HG=F_rsi_14_c", "HG_F_rsi_14_c"))
    if rsi_14_c_s is None:
        rsi_raw = _first_numeric_series(df, ("HG=F_RSI_14", "HG_F_RSI_14"))
        if rsi_raw is not None:
            rsi_14_c_s = ((rsi_raw - 50.0) / 50.0).fillna(0.0)
        else:
            if close_s is not None:
                safe_c = close_s.where(close_s > 0.0, np.nan).ffill()
                delta = safe_c.diff()
            else:
                delta = r1_s
            gain = delta.clip(lower=0.0).rolling(14, min_periods=5).mean()
            loss = (-delta).clip(lower=0.0).rolling(14, min_periods=5).mean()
            rs = gain / loss.replace(0.0, np.nan)
            rsi_14 = (
                (100.0 - 100.0 / (1.0 + rs))
                .where(loss > 0.0, np.where(gain > 0.0, 100.0, 50.0))
                .fillna(50.0)
            )
            rsi_14_c_s = ((rsi_14 - 50.0) / 50.0).fillna(0.0)
    else:
        rsi_14_c_s = rsi_14_c_s.fillna(0.0)

    neg_sq = np.minimum(r1_s, 0.0) ** 2
    pos_sq = np.maximum(r1_s, 0.0) ** 2
    d5 = neg_sq.rolling(5, min_periods=2).mean().fillna(1e-5)
    u5 = pos_sq.rolling(5, min_periods=2).mean().fillna(1e-5)
    d20 = neg_sq.rolling(20, min_periods=5).mean().fillna(1e-5)
    u20 = pos_sq.rolling(20, min_periods=5).mean().fillna(1e-5)
    rsv_asym_5 = ((d5 - u5) / (d5 + u5 + 1e-8)).fillna(0.0)
    rsv_asym_20 = ((d20 - u20) / (d20 + u20 + 1e-8)).fillna(0.0)

    if (
        close_s is not None
        and high_s is not None
        and low_s is not None
        and int(((high_s > low_s) & (close_s > 0.0)).sum()) >= max(5, int(0.15 * n))
    ):
        c = close_s.where(close_s > 0.0, np.nan).ffill()
        o = open_s.where(open_s > 0.0, c).fillna(c) if open_s is not None else c
        h = np.maximum(high_s.where(high_s > 0.0, c).fillna(c), np.maximum(o, c))
        l = np.minimum(low_s.where(low_s > 0.0, c).fillna(c), np.minimum(o, c))
        valid_hl = (h > l) & (l > 0.0)
        log_hl = np.log(h / l).where(valid_hl, 0.0).fillna(0.0)
        intraday_hl_5d = log_hl.rolling(5, min_periods=2).mean().ffill().fillna(rv5_s)
    else:
        intraday_hl_5d = rv5_s

    def _opt(candidates: Sequence[str]) -> np.ndarray:
        s = _first_numeric_series(df, candidates)
        if s is None:
            return np.zeros(n, dtype=np.float64)
        return np.nan_to_num(s.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)

    rv20_arr = np.maximum(
        np.nan_to_num(rv20_s.to_numpy(dtype=np.float64), nan=0.012, posinf=0.012, neginf=0.012),
        1e-4,
    )
    col_map: dict[str, np.ndarray] = {
        "macro_equity_lead_1d": _opt(("HG=F_macro_equity_lead_1d", "HG_F_macro_equity_lead_1d")),
        "miner_copper_lead_5d": _opt(("HG=F_miner_copper_lead_5d", "HG_F_miner_copper_lead_5d")),
        "fx_copper_val_20d": _opt(("HG=F_fx_copper_val_20d", "HG_F_fx_copper_val_20d")),
        "metal_pl_spread_10d": _opt(("HG=F_metal_pl_spread_10d", "HG_F_metal_pl_spread_10d")),
        "macro_fair_value_zscore": _opt(("macro_fair_value_zscore",)),
        "dxy_ret5": _opt(("DX-Y.NYB_ret5", "DX-Y_NYB_ret5", "DX_Y_NYB_ret5", "dxy_ret5")),
        "cl_ret5": _opt(("CL=F_ret5", "CL_F_ret5", "cl_ret5")),
        "gxc_ret20": _opt(("GXC_ret20",)),
        "emfx_stretch_10d": _opt(("HG=F_emfx_stretch_10d", "HG_F_emfx_stretch_10d")),
        "r1": np.nan_to_num(r1_s.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0),
        "r5": np.nan_to_num(r5_s.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0),
        "close_sma_20_ratio": np.nan_to_num(close_sma20_s.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0),
        "signed_vol_ratio": np.nan_to_num(signed_vol_s.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0),
        "clv_1d": np.nan_to_num(clv_1d_s.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0),
        "dd_60": np.nan_to_num(dd_60_s.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0),
        "rsi_14_c": np.nan_to_num(rsi_14_c_s.to_numpy(dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0),
        "log_rv5": np.log(rv5_s.to_numpy(dtype=np.float64) + 1e-4),
        "log_rv20": np.log(rv20_arr + 1e-4),
        "vol_accel_5_20": (rv5_s.to_numpy(dtype=np.float64) / (rv20_arr + 1e-6)),
        "rsv_asym_5": rsv_asym_5.to_numpy(dtype=np.float64),
        "rsv_asym_20": rsv_asym_20.to_numpy(dtype=np.float64),
        "intraday_hl_5d": intraday_hl_5d.to_numpy(dtype=np.float64),
        "theta_5d_prior": _opt(("HG=F_theta_5d_prior", "HG_F_theta_5d_prior", "theta_5d_prior")),
        "phys_comex_lme_arb_z60": _opt(("phys_comex_lme_arb_z60",)),
        "phys_lme_stock_chg5d": _opt(("phys_lme_stock_chg5d",)),
        "phys_lme_spread_pct": _opt(("phys_lme_spread_pct",)),
        "phys_cot_oi_chg20d": _opt(("phys_cot_oi_chg20d",)),
        "phys_lme_stock_chg20d": _opt(("phys_lme_stock_chg20d",)),
        "rv20": rv20_arr,
    }
    mat = np.column_stack(
        [np.nan_to_num(col_map[name], nan=0.0, posinf=0.0, neginf=0.0) for name in TACTICAL_5D_FEATURE_NAMES]
    )
    return mat, list(TACTICAL_5D_FEATURE_NAMES), rv20_arr


def _build_compact_head_matrices(
    df: pd.DataFrame,
    raw_mat: np.ndarray,
    raw_names: list[str],
    sigma_5d: np.ndarray,
    dir_linear_prior: Optional[dict[str, Any]],
    *,
    phys_linear_prior: Optional[dict[str, Any]] = None,
    positions: Optional[np.ndarray] = None,
    brk_features: Sequence[str] = BREAKOUT_FEATURE_NAMES,
    dir_features: Sequence[str] = DIRECTION_FEATURE_NAMES,
    exc_features: Sequence[str] = EXCURSION_FEATURE_NAMES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Assemble strictly causal compact matrices for Breakout, Two-Pillar Direction, and Excursion."""
    idx_map = {name: i for i, name in enumerate(raw_names)}
    if positions is not None:
        sub_mat = raw_mat[positions]
        pos_arr = positions
    else:
        sub_mat = raw_mat
        pos_arr = np.arange(len(df), dtype=int)

    def _col(name: str) -> np.ndarray:
        i = idx_map.get(name)
        return sub_mat[:, i] if i is not None else np.zeros(len(pos_arr), dtype=np.float64)

    sig = np.maximum(np.asarray(sigma_5d, dtype=np.float64).reshape(-1), DEFAULT_SIGMA_FLOOR)
    z_dir = np.zeros(len(pos_arr), dtype=np.float64)
    if isinstance(dir_linear_prior, dict) and dir_linear_prior.get("enabled"):
        try:
            from deep_learning.calibration.hybrid import predict_causal_linear_prior

            pred_lin = predict_causal_linear_prior(df, pos_arr, dir_linear_prior)
            if pred_lin is not None and len(pred_lin) == len(pos_arr):
                z_dir = np.clip(np.nan_to_num(pred_lin, nan=0.0) / sig, -4.0, 4.0)
        except Exception:
            pass

    z_phys = np.zeros(len(pos_arr), dtype=np.float64)
    if isinstance(phys_linear_prior, dict) and phys_linear_prior.get("enabled"):
        try:
            from deep_learning.calibration.hybrid import predict_causal_linear_prior

            pred_phys = predict_causal_linear_prior(df, pos_arr, phys_linear_prior)
            if pred_phys is not None and len(pred_phys) == len(pos_arr):
                z_phys = np.clip(np.nan_to_num(pred_phys, nan=0.0) / sig, -4.0, 4.0)
        except Exception:
            pass

    theta_z = np.clip(_col("theta_5d_prior") / sig, -4.0, 4.0)
    vol_accel = np.clip(_col("vol_accel_5_20"), 0.25, 3.5)
    log_rv_ratio = np.clip(_col("log_rv5") - _col("log_rv20"), -2.0, 2.0)
    hl_to_rv20 = np.clip(_col("intraday_hl_5d") / (np.maximum(_col("rv20"), 1e-4)), 0.1, 5.0)
    rv20_5d = np.clip(np.maximum(_col("rv20"), 1e-4) * math.sqrt(5.0), DEFAULT_SIGMA_FLOOR, 0.25)
    sig_clip = np.clip(sig, DEFAULT_SIGMA_FLOOR, 0.25)
    z_dir_sigma = np.clip(z_dir * sig_clip, -0.15, 0.15)
    z_phys_sigma = np.clip(z_phys * sig_clip, -0.15, 0.15)
    rsv_asym_5 = np.clip(_col("rsv_asym_5"), -1.0, 1.0)
    signed_vol_ratio = np.clip(_col("signed_vol_ratio"), -3.0, 3.0)
    clv_1d = np.clip(_col("clv_1d"), -1.0, 1.0)
    phys_cot_oi = np.clip(_col("phys_cot_oi_chg20d"), -0.40, 0.40)
    phys_lme_20d = np.clip(_col("phys_lme_stock_chg20d"), -0.50, 0.50)

    zeros = np.zeros(len(pos_arr), dtype=np.float64)
    compact_map: dict[str, np.ndarray] = {
        "abs_z_dir": np.abs(z_dir),
        "z_dir": z_dir,
        "z_phys": z_phys,
        "theta_z": theta_z,
        "vol_accel_5_20": vol_accel,
        "log_rv_ratio": log_rv_ratio,
        "hl_to_rv20": hl_to_rv20,
        "abs_rsv_asym_5": np.abs(rsv_asym_5),
        "rsv_asym_5": rsv_asym_5,
        "signed_vol_ratio": signed_vol_ratio,
        "clv_1d": clv_1d,
        "phys_cot_oi_chg20d": phys_cot_oi,
        "phys_lme_stock_chg20d": phys_lme_20d,
        "sigma_5d": sig_clip,
        "rv20_5d": rv20_5d,
        "z_dir_sigma": z_dir_sigma,
        "z_phys_sigma": z_phys_sigma,
    }
    X_brk = np.column_stack([compact_map.get(str(name), zeros) for name in brk_features])
    X_dir = np.column_stack([compact_map.get(str(name), zeros) for name in dir_features])
    X_exc = np.column_stack([compact_map.get(str(name), zeros) for name in exc_features])
    return X_brk, X_dir, X_exc


def compute_triple_barrier_and_excursion_targets(
    df: pd.DataFrame,
    sigma_5d: np.ndarray | Sequence[float],
    *,
    horizon: int = 5,
    barrier_kappa: float = DEFAULT_BARRIER_KAPPA,
    close_thresh: float = DEFAULT_CLOSE_THRESH,
) -> dict[str, np.ndarray]:
    """Compute forward 5D Triple-Barrier class (0=BEAR, 1=RANGE, 2=BULL) & MFE/MAE excursions."""
    n = len(df)
    h = max(int(horizon), 1)
    sig = np.asarray(sigma_5d, dtype=np.float64).reshape(-1)
    if len(sig) != n:
        raise ValueError(f"sigma_5d length {len(sig)} != df length {n}")

    r_5d = np.full(n, np.nan, dtype=np.float64)
    mfe_5d = np.full(n, np.nan, dtype=np.float64)
    mae_5d = np.full(n, np.nan, dtype=np.float64)
    y_cls = np.full(n, -1, dtype=np.int64)
    if n <= h:
        return {"r_5d": r_5d, "mfe_5d": mfe_5d, "mae_5d": mae_5d, "y_cls": y_cls}

    close_s = _first_numeric_series(df, ("target_close", "close"))
    high_s = _first_numeric_series(df, ("target_high", "high"))
    low_s = _first_numeric_series(df, ("target_low", "low"))

    if close_s is not None:
        c_arr = close_s.to_numpy(dtype=np.float64)
        h_arr = high_s.to_numpy(dtype=np.float64) if high_s is not None else c_arr.copy()
        l_arr = low_s.to_numpy(dtype=np.float64) if low_s is not None else c_arr.copy()
        h_arr = np.where(np.isfinite(h_arr) & (h_arr > 0.0), np.maximum(h_arr, c_arr), c_arr)
        l_arr = np.where(np.isfinite(l_arr) & (l_arr > 0.0), np.minimum(l_arr, c_arr), c_arr)

        kappa = float(barrier_kappa)
        cthr = float(close_thresh)
        for t in range(n - h):
            c0 = c_arr[t]
            ch = c_arr[t + h]
            s5 = sig[t]
            if not (np.isfinite(c0) and c0 > 0.0 and np.isfinite(ch) and ch > 0.0 and np.isfinite(s5) and s5 > 1e-6):
                continue
            win_c = c_arr[t + 1 : t + h + 1]
            win_h = h_arr[t + 1 : t + h + 1]
            win_l = l_arr[t + 1 : t + h + 1]
            if not (np.isfinite(win_c).all() and np.isfinite(win_h).all() and np.isfinite(win_l).all()):
                continue

            ret_5d = math.log(ch / c0)
            r_5d[t] = ret_5d
            max_h = float(np.max(win_h))
            min_l = float(np.min(win_l))
            mfe_5d[t] = float(np.clip(math.log(max(max_h, 1e-8) / c0), 0.0, 0.35))
            mae_5d[t] = float(np.clip(-math.log(max(min_l, 1e-8) / c0), 0.0, 0.35))

            upper_b = c0 * math.exp(kappa * s5)
            lower_b = c0 * math.exp(-kappa * s5)
            cls_val: Optional[int] = None
            for k in range(h):
                hit_u = win_h[k] >= upper_b
                hit_l = win_l[k] <= lower_b
                if hit_u and not hit_l:
                    cls_val = 2
                    break
                if hit_l and not hit_u:
                    cls_val = 0
                    break
                if hit_u and hit_l:
                    cls_val = 2 if win_c[k] >= c0 else 0
                    break
            if cls_val is None:
                if ret_5d >= cthr * s5:
                    cls_val = 2
                elif ret_5d <= -cthr * s5:
                    cls_val = 0
                else:
                    cls_val = 1
            y_cls[t] = cls_val
        return {"r_5d": r_5d, "mfe_5d": mfe_5d, "mae_5d": mae_5d, "y_cls": y_cls}

    r1_s = _first_numeric_series(df, ("target", "observed_return_1d", "observed_ret_1d", "HG=F_ret1"))
    t5_s = _first_numeric_series(df, ("target_5d_log_return", "target_5d_log"))
    if t5_s is not None:
        r_vals = t5_s.to_numpy(dtype=np.float64)
    elif r1_s is not None:
        acc = pd.Series(0.0, index=df.index, dtype=np.float64)
        for step in range(1, h + 1):
            acc = acc + r1_s.shift(-step)
        r_vals = acc.to_numpy(dtype=np.float64)
    else:
        return {"r_5d": r_5d, "mfe_5d": mfe_5d, "mae_5d": mae_5d, "y_cls": y_cls}

    cthr = float(close_thresh)
    for t in range(n - h):
        rv = r_vals[t]
        s5 = sig[t]
        if not (np.isfinite(rv) and np.isfinite(s5) and s5 > 1e-6):
            continue
        r_5d[t] = float(rv)
        mfe_5d[t] = float(np.clip(max(rv, 0.0), 0.0, 0.35))
        mae_5d[t] = float(np.clip(max(-rv, 0.0), 0.0, 0.35))
        if rv >= cthr * s5:
            y_cls[t] = 2
        elif rv <= -cthr * s5:
            y_cls[t] = 0
        else:
            y_cls[t] = 1
    return {"r_5d": r_5d, "mfe_5d": mfe_5d, "mae_5d": mae_5d, "y_cls": y_cls}


def _fit_standard_scaler(X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X)
    mean_arr = np.asarray(scaler.mean_, dtype=np.float64)
    scale_safe = np.where(np.asarray(scaler.scale_, dtype=np.float64) > 1e-12, scaler.scale_, 1.0)
    X_s = np.clip((X - mean_arr) / scale_safe, -6.0, 6.0)
    return mean_arr, scale_safe, X_s


def _fit_2class_logistic(
    X_s: np.ndarray,
    y_bin: np.ndarray,
    *,
    C: float = 0.05,
    X_val_s: Optional[np.ndarray] = None,
    y_val_bin: Optional[np.ndarray] = None,
    nonneg_first_coef: bool = False,
    nonneg_all_coefs: bool = False,
    temp_bounds: tuple[float, float] = (1.0, 3.0),
) -> tuple[np.ndarray, float, float]:
    """Fit binary L2 LogisticRegression and cooling-only validation temperature."""
    from scipy.optimize import minimize_scalar
    from sklearn.linear_model import LogisticRegression

    d = X_s.shape[1]
    y_i = np.asarray(y_bin, dtype=int)
    pos_rate = float(np.mean(y_i)) if len(y_i) else 0.5
    if len(np.unique(y_i)) < 2 or len(y_i) < 20:
        p0 = float(np.clip(pos_rate, 0.05, 0.95))
        return np.zeros(d, dtype=np.float64), float(math.log(p0 / (1.0 - p0))), 1.0

    clf = LogisticRegression(C=float(C), max_iter=500, random_state=42).fit(X_s, y_i)
    coef = np.asarray(clf.coef_[0], dtype=np.float64).reshape(d)
    inter = float(clf.intercept_[0])
    if int(clf.classes_[1]) != 1:
        coef = -coef
        inter = -inter
    if nonneg_all_coefs and d > 0:
        coef = np.maximum(coef, 0.0)
    elif nonneg_first_coef and d > 0 and coef[0] < 0.0:
        coef[0] = 0.0

    t_lo = max(float(temp_bounds[0]), 1.0)
    t_hi = max(float(temp_bounds[1]), t_lo + 0.05)
    temp = 1.0
    if (
        X_val_s is not None
        and y_val_bin is not None
        and len(y_val_bin) >= 20
        and len(np.unique(y_val_bin)) == 2
    ):
        val_logits = X_val_s @ coef + inter
        opt = minimize_scalar(
            lambda t_val: _binary_logloss(val_logits, y_val_bin, t_val),
            bounds=(t_lo, t_hi),
            method="bounded",
        )
        if opt.success and np.isfinite(opt.x):
            temp = float(np.clip(opt.x, t_lo, t_hi))

    return coef, inter, temp


def _fit_ridge_affine_return(
    X_s: np.ndarray,
    target_pos: np.ndarray,
    *,
    mask_tr: np.ndarray,
    val_floor: float = 0.0,
    min_ridge_rows: int = 25,
) -> tuple[np.ndarray, float, float]:
    """Fit direct affine return-space RidgeCV with free additive intercept (scale=1.0)."""
    from sklearn.linear_model import RidgeCV

    d = X_s.shape[1]
    idx_tr = np.where(mask_tr)[0]
    if idx_tr.size == 0:
        return np.zeros(d, dtype=np.float64), max(float(val_floor), 0.02), 1.0

    y_tr = np.clip(target_pos[idx_tr], float(val_floor), 0.35)
    if idx_tr.size >= int(min_ridge_rows):
        ridge = RidgeCV(alphas=np.logspace(1.5, 4.5, 7)).fit(X_s[idx_tr], y_tr)
        coef = np.asarray(ridge.coef_, dtype=np.float64).reshape(d)
        intercept = float(ridge.intercept_)
    else:
        coef = np.zeros(d, dtype=np.float64)
        intercept = float(np.mean(y_tr))

    return coef, intercept, 1.0


def _brier_3class(probs: np.ndarray, y_cls: np.ndarray) -> float:
    if len(y_cls) == 0:
        return 0.0
    onehot = np.eye(3, dtype=np.float64)[y_cls]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def _compute_purged_oof_linear_prior(
    master_df: pd.DataFrame,
    *,
    train_slice_end: int,
    prior_params: Optional[Mapping[str, Any]],
    horizon: int,
    ridge_alpha: float,
    target_col: str = "target_5d_log_return",
    n_splits: int = 5,
    min_fold_samples: int = 40,
) -> Optional[np.ndarray]:
    """Generate purged K-fold OOF predictions strictly inside ``[:train_slice_end]``.

    Eliminates in-sample stacking optimism when fitting Head 1B (and Head 1A / Excursion
    heads) on top of 6-feature financial Ridge and 3-feature physical Ridge priors while
    preserving strict causality (no row >= ``train_slice_end`` is ever read).
    """
    if (
        not isinstance(prior_params, Mapping)
        or not bool(prior_params.get("enabled", False))
        or train_slice_end < max(int(min_fold_samples) + 2 * max(int(horizon), 1), 80)
        or target_col not in master_df.columns
    ):
        return None

    from deep_learning.calibration.hybrid import (
        _resolve_feature_column,
        _solve_sign_constrained_ridge,
    )

    feats = list(prior_params.get("features") or [])
    if not feats:
        return None
    resolved_cols: list[str] = []
    for f in feats:
        col = _resolve_feature_column(master_df, str(f))
        if col is None:
            return None
        resolved_cols.append(col)

    sub_df = master_df.iloc[:train_slice_end]
    X_raw = sub_df[resolved_cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=np.float64)
    y_raw = pd.to_numeric(sub_df[target_col], errors="coerce").to_numpy(dtype=np.float64)
    finite_x = np.isfinite(X_raw).all(axis=1)
    finite_xy = finite_x & np.isfinite(y_raw)
    if int(finite_xy.sum()) < max(int(min_fold_samples) + 20, 60):
        return None

    raw_signs = list(prior_params.get("sign_constraints") or [])
    signs = [int(raw_signs[j]) if j < len(raw_signs) else 0 for j in range(len(resolved_cols))]
    alpha = max(float(prior_params.get("ridge_alpha", ridge_alpha) or ridge_alpha), 1e-6)
    h = max(int(horizon), 1)
    k_folds = max(int(n_splits), 2)
    edges = np.linspace(0, train_slice_end, k_folds + 1, dtype=int)
    oof = np.zeros(train_slice_end, dtype=np.float64)
    idx_all = np.arange(train_slice_end, dtype=int)

    for b in range(k_folds):
        b_start = int(edges[b])
        b_end = int(edges[b + 1])
        if b_end <= b_start:
            continue
        fit_mask = finite_xy & ((idx_all < (b_start - h)) | (idx_all >= (b_end + h)))
        if int(fit_mask.sum()) < int(min_fold_samples):
            continue
        X_f = X_raw[fit_mask]
        y_f = y_raw[fit_mask]
        if float(np.std(y_f)) <= 1e-8:
            continue
        mean = np.mean(X_f, axis=0)
        scale = np.std(X_f, axis=0)
        active_cols = np.isfinite(scale) & (scale > 1e-8)
        if int(active_cols.sum()) == 0:
            continue
        safe_scale = np.where(active_cols, scale, 1.0)
        Xs_f = np.clip((X_f - mean) / safe_scale, -4.0, 4.0)
        Xs_f[:, ~active_cols] = 0.0
        yc_f = y_f - float(np.mean(y_f))
        w = _solve_sign_constrained_ridge(Xs_f, yc_f, alpha, signs)
        w = np.where(active_cols, w, 0.0)

        val_slice = slice(b_start, b_end)
        X_v = X_raw[val_slice]
        ok_v = finite_x[val_slice]
        if np.any(ok_v):
            Xs_v = np.clip((X_v[ok_v] - mean) / safe_scale, -4.0, 4.0)
            Xs_v[:, ~active_cols] = 0.0
            oof_blk = np.zeros(b_end - b_start, dtype=np.float64)
            oof_blk[ok_v] = Xs_v @ w
            oof[val_slice] = oof_blk

    return oof


def fit_tactical_5d_engine(
    master_df: pd.DataFrame,
    *,
    train_end_pos: int,
    val_origin_pos: Optional[np.ndarray | Sequence[int]] = None,
    val_stack_q50: Optional[np.ndarray | Sequence[float]] = None,
    har_gjr_params: Optional[Mapping[str, Any]] = None,
    horizon: int = 5,
    barrier_kappa: float = DEFAULT_BARRIER_KAPPA,
    close_thresh: float = DEFAULT_CLOSE_THRESH,
    dir_prob_threshold: float = DEFAULT_DIR_PROB_THRESHOLD,
    min_dir_shift: float = DEFAULT_MIN_DIR_SHIFT,
    prob_margin: float = DEFAULT_PROB_MARGIN,
    min_breakout_prob: float = DEFAULT_MIN_BREAKOUT_PROB,
    min_signal_z: float = DEFAULT_MIN_SIGNAL_Z,
    max_pillar_opposition: Optional[float] = DEFAULT_MAX_PILLAR_OPPOSITION,
    invalidation_mult: float = DEFAULT_INVALIDATION_MULT,
    min_train_samples: int = 120,
) -> dict[str, Any]:
    """Fit pure-JSON Two-Pillar Physical+Financial Paket A+B (v7) tactical 5D engine."""
    n = len(master_df)
    h = max(int(horizon), 1)
    if n == 0:
        return {"version": 7, "enabled": False, "reason": "empty_dataframe", "n_train": 0}

    # train_end_pos is exclusive ([0 .. train_end_pos - 1]), matching fit_causal_linear_prior.
    train_slice_end = max(0, min(int(train_end_pos), n) - h)
    if train_slice_end < int(min_train_samples):
        return {
            "version": 7,
            "enabled": False,
            "reason": "insufficient_train_slice",
            "n_train": int(train_slice_end),
        }

    raw_mat, raw_names, rv20_arr = build_tactical_5d_features(master_df)
    sigma_5d_all = _resolve_causal_sigma_5d(
        master_df,
        rv20_arr,
        har_gjr_params=har_gjr_params,
        horizon=h,
    )
    barrier_sigma_5d = np.clip(rv20_arr * math.sqrt(float(h)), DEFAULT_SIGMA_FLOOR, 0.25)
    targets = compute_triple_barrier_and_excursion_targets(
        master_df,
        barrier_sigma_5d,
        horizon=h,
        barrier_kappa=barrier_kappa,
        close_thresh=close_thresh,
    )

    from deep_learning.calibration.hybrid import fit_causal_linear_prior
    from deep_learning.data.physical_feeds import (
        PHYSICAL_DIRECTION_FEATURES,
        PHYSICAL_DIRECTION_SIGNS,
    )

    dir_linear_prior = fit_causal_linear_prior(
        master_df,
        train_end_pos=train_end_pos,
        target_col="target_5d_log_return",
        horizon=h,
    )
    phys_linear_prior = fit_causal_linear_prior(
        master_df,
        train_end_pos=train_end_pos,
        target_col="target_5d_log_return",
        horizon=h,
        feature_cols=PHYSICAL_DIRECTION_FEATURES,
        ridge_alpha=120.0,
        sign_constraints=PHYSICAL_DIRECTION_SIGNS,
    )
    X_brk_all, X_dir_all, X_exc_all = _build_compact_head_matrices(
        master_df,
        raw_mat,
        raw_names,
        sigma_5d_all,
        dir_linear_prior,
        phys_linear_prior=phys_linear_prior,
    )

    # Replace in-sample linear prior columns on the training slice with purged K-fold
    # OOF predictions so Head 1B/1A/Excursion stacking sees unbiased pillar strengths.
    X_brk_fit = X_brk_all[:train_slice_end].copy()
    X_dir_fit = X_dir_all[:train_slice_end].copy()
    X_exc_fit = X_exc_all[:train_slice_end].copy()
    sig_tr_safe = np.maximum(sigma_5d_all[:train_slice_end], DEFAULT_SIGMA_FLOOR)
    sig_tr_clip = np.clip(sig_tr_safe, DEFAULT_SIGMA_FLOOR, 0.25)

    oof_dir = _compute_purged_oof_linear_prior(
        master_df,
        train_slice_end=train_slice_end,
        prior_params=dir_linear_prior,
        horizon=h,
        ridge_alpha=45.0,
    )
    if oof_dir is not None:
        z_dir_oof = np.clip(np.nan_to_num(oof_dir, nan=0.0) / sig_tr_safe, -4.0, 4.0)
        if "abs_z_dir" in BREAKOUT_FEATURE_NAMES:
            X_brk_fit[:, BREAKOUT_FEATURE_NAMES.index("abs_z_dir")] = np.abs(z_dir_oof)
        if "z_dir" in DIRECTION_FEATURE_NAMES:
            X_dir_fit[:, DIRECTION_FEATURE_NAMES.index("z_dir")] = z_dir_oof
        if "z_dir_sigma" in EXCURSION_FEATURE_NAMES:
            X_exc_fit[:, EXCURSION_FEATURE_NAMES.index("z_dir_sigma")] = np.clip(
                z_dir_oof * sig_tr_clip, -0.15, 0.15
            )

    oof_phys = _compute_purged_oof_linear_prior(
        master_df,
        train_slice_end=train_slice_end,
        prior_params=phys_linear_prior,
        horizon=h,
        ridge_alpha=120.0,
    )
    if oof_phys is not None:
        z_phys_oof = np.clip(np.nan_to_num(oof_phys, nan=0.0) / sig_tr_safe, -4.0, 4.0)
        if "z_phys" in DIRECTION_FEATURE_NAMES:
            X_dir_fit[:, DIRECTION_FEATURE_NAMES.index("z_phys")] = z_phys_oof
        if "z_phys_sigma" in EXCURSION_FEATURE_NAMES:
            X_exc_fit[:, EXCURSION_FEATURE_NAMES.index("z_phys_sigma")] = np.clip(
                z_phys_oof * sig_tr_clip, -0.15, 0.15
            )

    y_cls_tr = targets["y_cls"][:train_slice_end]
    r_tr = targets["r_5d"][:train_slice_end]
    mfe_tr = targets["mfe_5d"][:train_slice_end]
    mae_tr = targets["mae_5d"][:train_slice_end]
    valid_tr = (
        (y_cls_tr >= 0)
        & np.isfinite(r_tr)
        & np.isfinite(mfe_tr)
        & np.isfinite(mae_tr)
        & np.isfinite(sigma_5d_all[:train_slice_end])
        & np.isfinite(X_brk_fit).all(axis=1)
        & np.isfinite(X_dir_fit).all(axis=1)
        & np.isfinite(X_exc_fit).all(axis=1)
    )
    n_valid_tr = int(valid_tr.sum())
    if n_valid_tr < int(min_train_samples):
        return {
            "version": 7,
            "enabled": False,
            "reason": "insufficient_finite_targets",
            "n_train": n_valid_tr,
        }

    X_brk_tr = X_brk_fit[valid_tr]
    X_dir_tr = X_dir_fit[valid_tr]
    X_exc_tr = X_exc_fit[valid_tr]
    y_cls_v = y_cls_tr[valid_tr]
    r_v = r_tr[valid_tr]
    mfe_v = mfe_tr[valid_tr]
    mae_v = mae_tr[valid_tr]
    sig_v = sigma_5d_all[:train_slice_end][valid_tr]

    unique_classes = np.unique(y_cls_v)
    if len(unique_classes) < 3:
        return {
            "version": 7,
            "enabled": False,
            "reason": f"missing_barrier_classes:{unique_classes.tolist()}",
            "n_train": n_valid_tr,
        }

    brk_mean, brk_scale, X_brk_tr_s = _fit_standard_scaler(X_brk_tr)
    dir_mean, dir_scale, X_dir_tr_s = _fit_standard_scaler(X_dir_tr)
    exc_mean, exc_scale, X_exc_tr_s = _fit_standard_scaler(X_exc_tr)

    # Chronological validation slices (strictly settled < n - h)
    X_brk_val_s: Optional[np.ndarray] = None
    X_dir_val_s: Optional[np.ndarray] = None
    X_exc_val_s: Optional[np.ndarray] = None
    y_cls_val: Optional[np.ndarray] = None
    r_val: Optional[np.ndarray] = None
    mfe_val: Optional[np.ndarray] = None
    mae_val: Optional[np.ndarray] = None
    sig_val: Optional[np.ndarray] = None
    q50_val_aligned: Optional[np.ndarray] = None
    n_val = 0

    if val_origin_pos is not None:
        orig_idx = np.asarray(val_origin_pos, dtype=int).reshape(-1)
        in_bounds = (orig_idx >= 0) & (orig_idx < max(n - h, 0))
        raw_idx = orig_idx[in_bounds]
        raw_q50_in: Optional[np.ndarray] = None
        if val_stack_q50 is not None:
            q50_tmp = np.asarray(val_stack_q50, dtype=np.float64).reshape(-1)
            if len(q50_tmp) == len(orig_idx):
                raw_q50_in = q50_tmp[in_bounds]
        if raw_idx.size > 0:
            yc_raw = targets["y_cls"][raw_idx]
            r_raw = targets["r_5d"][raw_idx]
            mfe_raw = targets["mfe_5d"][raw_idx]
            mae_raw = targets["mae_5d"][raw_idx]
            sig_raw = sigma_5d_all[raw_idx]
            xb_raw = X_brk_all[raw_idx]
            xd_raw = X_dir_all[raw_idx]
            xe_raw = X_exc_all[raw_idx]
            ok_v = (
                (yc_raw >= 0)
                & np.isfinite(r_raw)
                & np.isfinite(mfe_raw)
                & np.isfinite(mae_raw)
                & np.isfinite(sig_raw)
                & np.isfinite(xb_raw).all(axis=1)
                & np.isfinite(xd_raw).all(axis=1)
                & np.isfinite(xe_raw).all(axis=1)
            )
            if int(ok_v.sum()) >= 20:
                X_brk_val_s = np.clip((xb_raw[ok_v] - brk_mean) / brk_scale, -6.0, 6.0)
                X_dir_val_s = np.clip((xd_raw[ok_v] - dir_mean) / dir_scale, -6.0, 6.0)
                X_exc_val_s = np.clip((xe_raw[ok_v] - exc_mean) / exc_scale, -6.0, 6.0)
                y_cls_val = yc_raw[ok_v]
                r_val = r_raw[ok_v]
                mfe_val = mfe_raw[ok_v]
                mae_val = mae_raw[ok_v]
                sig_val = sig_raw[ok_v]
                if raw_q50_in is not None:
                    q50_val_aligned = raw_q50_in[ok_v]
                n_val = int(len(y_cls_val))

    # Head 1A: Breakout (y_cls != 1) vs Range (y_cls == 1)
    y_brk_tr = (y_cls_v != 1).astype(int)
    y_brk_val = (y_cls_val != 1).astype(int) if y_cls_val is not None else None
    brk_coef, brk_intercept, brk_temp = _fit_2class_logistic(
        X_brk_tr_s,
        y_brk_tr,
        C=0.003,
        X_val_s=X_brk_val_s,
        y_val_bin=y_brk_val,
        temp_bounds=(1.0, 3.0),
    )

    # Head 1B: Settled 5D Bull (r_5d >= 0) vs Bear conditioned on Breakout (y_cls != 1)
    brk_mask_tr = y_cls_v != 1
    y_dir_tr = (r_v[brk_mask_tr] >= 0.0).astype(int)
    if X_dir_val_s is not None and y_cls_val is not None and r_val is not None:
        brk_mask_val = y_cls_val != 1
        X_dir_val_brk = X_dir_val_s[brk_mask_val]
        y_dir_val_brk = (r_val[brk_mask_val] >= 0.0).astype(int)
    else:
        X_dir_val_brk = None
        y_dir_val_brk = None

    dir_coef, dir_intercept, dir_temp = _fit_2class_logistic(
        X_dir_tr_s[brk_mask_tr],
        y_dir_tr,
        C=0.01,
        X_val_s=X_dir_val_brk,
        y_val_bin=y_dir_val_brk,
        nonneg_all_coefs=True,
        temp_bounds=(1.0, 2.5),
    )

    # Direct Affine Return-Space MFE & MAE Heads
    mfe_coef, mfe_intercept, mfe_scale = _fit_ridge_affine_return(
        X_exc_tr_s,
        mfe_v,
        mask_tr=np.ones(n_valid_tr, dtype=bool),
        val_floor=0.0,
    )
    mae_coef, mae_intercept, mae_scale = _fit_ridge_affine_return(
        X_exc_tr_s,
        mae_v,
        mask_tr=np.ones(n_valid_tr, dtype=bool),
        val_floor=0.0,
    )

    # Conditional Bull & Bear direct affine return magnitudes aligned with
    # breakout_settled_close (Head 1B target: breakout AND settled close sign).
    bull_settled_mask = brk_mask_tr & (r_v > 0.0)
    bear_settled_mask = brk_mask_tr & (r_v < 0.0)
    bull_tr_mask = bull_settled_mask if int(bull_settled_mask.sum()) >= 10 else (y_cls_v == 2)
    bear_tr_mask = bear_settled_mask if int(bear_settled_mask.sum()) >= 10 else (y_cls_v == 0)

    cond_bull_coef, cond_bull_intercept, cond_bull_scale = _fit_ridge_affine_return(
        X_exc_tr_s,
        np.maximum(r_v, 0.004),
        mask_tr=bull_tr_mask,
        val_floor=0.004,
        min_ridge_rows=25,
    )
    cond_bear_coef, cond_bear_intercept, cond_bear_scale = _fit_ridge_affine_return(
        X_exc_tr_s,
        np.maximum(-r_v, 0.004),
        mask_tr=bear_tr_mask,
        val_floor=0.004,
        min_ridge_rows=25,
    )

    phys_enabled = bool(isinstance(phys_linear_prior, dict) and phys_linear_prior.get("enabled", False))
    val_logloss = 0.0
    val_brier = 0.0
    val_active_da = 0.5
    val_active_coverage = 0.0
    if X_brk_val_s is not None and X_dir_val_s is not None and y_cls_val is not None and r_val is not None:
        p_brk_v = _sigmoid((X_brk_val_s @ brk_coef + brk_intercept) / brk_temp)
        raw_dir_v = X_dir_val_s @ dir_coef
        p_bull_brk_v = _sigmoid((raw_dir_v + dir_intercept) / dir_temp)
        dir_norm_v = float(np.linalg.norm(dir_coef))
        z_sig_v = (raw_dir_v / dir_norm_v) if dir_norm_v > 1e-8 else np.zeros(len(raw_dir_v), dtype=np.float64)
        p_dir_prior_v = float(_sigmoid(np.array([dir_intercept / dir_temp]))[0])
        delta_p_dir_v = p_bull_brk_v - p_dir_prior_v
        p_rng_v = 1.0 - p_brk_v
        p_bull_v = p_brk_v * p_bull_brk_v
        p_bear_v = p_brk_v * (1.0 - p_bull_brk_v)
        val_probs = np.column_stack([p_bear_v, p_rng_v, p_bull_v])
        idx_v = np.arange(len(y_cls_val))
        val_logloss = float(-np.mean(np.log(np.clip(val_probs[idx_v, y_cls_val], 1e-9, 1.0))))
        val_brier = _brier_3class(val_probs, y_cls_val)

        min_sz = float(min_signal_z)
        is_bull = (
            (p_bull_brk_v >= float(dir_prob_threshold))
            & (delta_p_dir_v >= float(min_dir_shift))
            & ((p_bull_v - p_bear_v) >= float(prob_margin))
            & (p_brk_v >= float(min_breakout_prob))
            & ((min_sz <= 0.0) | (z_sig_v >= min_sz))
        )
        is_bear = (
            ((1.0 - p_bull_brk_v) >= float(dir_prob_threshold))
            & ((-delta_p_dir_v) >= float(min_dir_shift))
            & ((p_bear_v - p_bull_v) >= float(prob_margin))
            & (p_brk_v >= float(min_breakout_prob))
            & ((min_sz <= 0.0) | ((-z_sig_v) >= min_sz))
        )
        idx_z_dir_v = DIRECTION_FEATURE_NAMES.index("z_dir") if "z_dir" in DIRECTION_FEATURE_NAMES else None
        idx_z_phys_v = DIRECTION_FEATURE_NAMES.index("z_phys") if "z_phys" in DIRECTION_FEATURE_NAMES else None
        if (
            phys_enabled
            and max_pillar_opposition is not None
            and float(max_pillar_opposition) >= 0.0
            and idx_z_dir_v is not None
            and idx_z_phys_v is not None
        ):
            opp_tol = float(max_pillar_opposition)
            is_bull = is_bull & (X_dir_val_s[:, idx_z_dir_v] >= -opp_tol) & (X_dir_val_s[:, idx_z_phys_v] >= -opp_tol)
            is_bear = is_bear & ((-X_dir_val_s[:, idx_z_dir_v]) >= -opp_tol) & ((-X_dir_val_s[:, idx_z_phys_v]) >= -opp_tol)
        if q50_val_aligned is not None and len(q50_val_aligned) == len(is_bull):
            finite_q50 = np.isfinite(q50_val_aligned)
            bull_veto = finite_q50 & (q50_val_aligned <= -0.005) & (p_bull_brk_v < float(dir_prob_threshold) + 0.04)
            bear_veto = finite_q50 & (q50_val_aligned >= 0.005) & ((1.0 - p_bull_brk_v) < float(dir_prob_threshold) + 0.04)
            is_bull = is_bull & (~bull_veto)
            is_bear = is_bear & (~bear_veto)
        act_mask = is_bull | is_bear
        val_active_coverage = float(np.mean(act_mask))
        if np.any(act_mask):
            pred_dir = np.where(is_bull[act_mask], 1.0, -1.0)
            val_active_da = float(np.mean((pred_dir > 0.0) == (r_val[act_mask] >= 0.0)))

    train_class_counts = {
        "bear": int((y_cls_v == 0).sum()),
        "range": int((y_cls_v == 1).sum()),
        "bull": int((y_cls_v == 2).sum()),
    }

    return {
        "version": 7,
        "enabled": True,
        "model_family": "tactical_5d_2pillar_rv20_v7_json",
        "excursion_mode": "affine_return",
        "barrier_scale_mode": "rv20_5d",
        "dir_target_mode": "breakout_settled_close",
        "head1b_stacking_mode": "purged_oof_k5" if (oof_dir is not None or oof_phys is not None) else "in_sample",
        "physical_pillar_enabled": phys_enabled,
        "horizon": int(h),
        "barrier_kappa": float(barrier_kappa),
        "close_thresh": float(close_thresh),
        "dir_prob_threshold": float(dir_prob_threshold),
        "min_dir_shift": float(min_dir_shift),
        "prob_margin": float(prob_margin),
        "min_breakout_prob": float(min_breakout_prob),
        "min_signal_z": float(min_signal_z),
        "max_pillar_opposition": float(max_pillar_opposition) if max_pillar_opposition is not None else None,
        "invalidation_mult": float(invalidation_mult),
        "dir_linear_prior": dict(dir_linear_prior) if isinstance(dir_linear_prior, dict) else {"enabled": False},
        "phys_linear_prior": dict(phys_linear_prior) if isinstance(phys_linear_prior, dict) else {"enabled": False},
        "brk_features": list(BREAKOUT_FEATURE_NAMES),
        "brk_scaler_mean": [float(v) for v in brk_mean.tolist()],
        "brk_scaler_scale": [float(v) for v in brk_scale.tolist()],
        "brk_coef": [float(v) for v in brk_coef.tolist()],
        "brk_intercept": float(brk_intercept),
        "brk_temperature": float(brk_temp),
        "dir_features": list(DIRECTION_FEATURE_NAMES),
        "dir_scaler_mean": [float(v) for v in dir_mean.tolist()],
        "dir_scaler_scale": [float(v) for v in dir_scale.tolist()],
        "dir_coef": [float(v) for v in dir_coef.tolist()],
        "dir_intercept": float(dir_intercept),
        "dir_temperature": float(dir_temp),
        "exc_features": list(EXCURSION_FEATURE_NAMES),
        "exc_scaler_mean": [float(v) for v in exc_mean.tolist()],
        "exc_scaler_scale": [float(v) for v in exc_scale.tolist()],
        "mfe_coef": [float(v) for v in mfe_coef.tolist()],
        "mfe_intercept": float(mfe_intercept),
        "mfe_scale": float(mfe_scale),
        "mae_coef": [float(v) for v in mae_coef.tolist()],
        "mae_intercept": float(mae_intercept),
        "mae_scale": float(mae_scale),
        "cond_bull_coef": [float(v) for v in cond_bull_coef.tolist()],
        "cond_bull_intercept": float(cond_bull_intercept),
        "cond_bull_scale": float(cond_bull_scale),
        "cond_bear_coef": [float(v) for v in cond_bear_coef.tolist()],
        "cond_bear_intercept": float(cond_bear_intercept),
        "cond_bear_scale": float(cond_bear_scale),
        "n_train": int(n_valid_tr),
        "n_val": int(n_val),
        "train_class_counts": train_class_counts,
        "val_logloss": round(val_logloss, 5),
        "val_brier": round(val_brier, 5),
        "val_active_da": round(val_active_da, 4),
        "val_active_coverage": round(val_active_coverage, 4),
    }


def is_valid_tactical_5d_params(params: Optional[Mapping[str, Any]]) -> bool:
    """Return True when ``params`` contains finite, enabled pure-JSON tactical 5D v2 weights."""
    if not isinstance(params, Mapping) or not bool(params.get("enabled", False)):
        return False
    required = (
        "brk_features",
        "brk_scaler_mean",
        "brk_scaler_scale",
        "brk_coef",
        "brk_intercept",
        "dir_features",
        "dir_scaler_mean",
        "dir_scaler_scale",
        "dir_coef",
        "dir_intercept",
        "exc_features",
        "exc_scaler_mean",
        "exc_scaler_scale",
        "mfe_coef",
        "mfe_intercept",
        "mae_coef",
        "mae_intercept",
        "cond_bull_coef",
        "cond_bull_intercept",
        "cond_bear_coef",
        "cond_bear_intercept",
    )
    if not all(k in params for k in required):
        return False
    try:
        db = len(list(params["brk_features"]))
        dd = len(list(params["dir_features"]))
        de = len(list(params["exc_features"]))
        if db == 0 or dd == 0 or de == 0:
            return False
        for k in ("brk_scaler_mean", "brk_scaler_scale", "brk_coef"):
            arr = np.asarray(params[k], dtype=np.float64)
            if arr.shape != (db,) or not np.isfinite(arr).all():
                return False
        for k in ("dir_scaler_mean", "dir_scaler_scale", "dir_coef"):
            arr = np.asarray(params[k], dtype=np.float64)
            if arr.shape != (dd,) or not np.isfinite(arr).all():
                return False
        for k in (
            "exc_scaler_mean",
            "exc_scaler_scale",
            "mfe_coef",
            "mae_coef",
            "cond_bull_coef",
            "cond_bear_coef",
        ):
            arr = np.asarray(params[k], dtype=np.float64)
            if arr.shape != (de,) or not np.isfinite(arr).all():
                return False
        for k in (
            "brk_intercept",
            "dir_intercept",
            "mfe_intercept",
            "mae_intercept",
            "cond_bull_intercept",
            "cond_bear_intercept",
        ):
            if not np.isfinite(float(params[k])):
                return False
        for tk in ("brk_temperature", "dir_temperature"):
            tv = float(params.get(tk, 1.0))
            if not np.isfinite(tv) or tv <= 0.0:
                return False
        return True
    except Exception:
        return False


def predict_tactical_5d(
    df: pd.DataFrame,
    tactical_params: Mapping[str, Any],
    *,
    har_gjr_params: Optional[Mapping[str, Any]] = None,
    positions: Optional[np.ndarray | Sequence[int]] = None,
    stack_q50: Optional[np.ndarray | Sequence[float] | float] = None,
) -> dict[str, np.ndarray]:
    """Run strictly causal vectorized pure-NumPy inference for tactical 5D outputs."""
    if not is_valid_tactical_5d_params(tactical_params):
        raise ValueError("Invalid or disabled tactical_5d parameters")

    raw_mat, raw_names, rv20_arr = build_tactical_5d_features(df)
    horizon = max(int(tactical_params.get("horizon", 5) or 5), 1)
    sigma_5d = _resolve_causal_sigma_5d(
        df,
        rv20_arr,
        har_gjr_params=har_gjr_params,
        horizon=horizon,
        positions=positions,
    )

    if positions is not None:
        pos = np.asarray(positions, dtype=int).reshape(-1)
        pos = np.clip(pos, 0, max(len(df) - 1, 0))
    else:
        pos = None

    n_out = len(pos) if pos is not None else len(df)
    if n_out == 0:
        empty_f = np.empty(0, dtype=np.float64)
        return {
            "p_bear": empty_f,
            "p_range": empty_f,
            "p_bull": empty_f,
            "p_breakout": empty_f,
            "p_bull_given_brk": empty_f,
            "mfe_5d": empty_f,
            "mae_5d": empty_f,
            "excursion_asymmetry": empty_f,
            "cond_bull_ret": empty_f,
            "cond_bear_ret": empty_f,
            "expected_return_unconditional": empty_f,
            "skew_tilt": empty_f,
            "stance": np.empty(0, dtype=object),
            "signal_active": np.empty(0, dtype=bool),
            "primary_scenario_return": empty_f,
            "invalidation_return": empty_f,
            "risk_reward_ratio": empty_f,
            "sigma_5d": empty_f,
        }

    X_brk, X_dir, X_exc = _build_compact_head_matrices(
        df,
        raw_mat,
        raw_names,
        sigma_5d,
        tactical_params.get("dir_linear_prior"),
        phys_linear_prior=tactical_params.get("phys_linear_prior"),
        positions=pos,
        brk_features=list(tactical_params["brk_features"]),
        dir_features=list(tactical_params["dir_features"]),
        exc_features=list(tactical_params["exc_features"]),
    )

    def _standardize(X: np.ndarray, mean_key: str, scale_key: str) -> np.ndarray:
        m = np.asarray(tactical_params[mean_key], dtype=np.float64)
        s = np.maximum(np.asarray(tactical_params[scale_key], dtype=np.float64), 1e-12)
        return np.clip((X - m) / s, -6.0, 6.0)

    X_brk_s = _standardize(X_brk, "brk_scaler_mean", "brk_scaler_scale")
    X_dir_s = _standardize(X_dir, "dir_scaler_mean", "dir_scaler_scale")
    X_exc_s = _standardize(X_exc, "exc_scaler_mean", "exc_scaler_scale")

    brk_coef = np.asarray(tactical_params["brk_coef"], dtype=np.float64)
    brk_inter = float(tactical_params["brk_intercept"])
    brk_temp = max(float(tactical_params.get("brk_temperature", 1.0) or 1.0), 1e-3)
    p_breakout = _sigmoid((X_brk_s @ brk_coef + brk_inter) / brk_temp)

    dir_coef = np.asarray(tactical_params["dir_coef"], dtype=np.float64)
    dir_inter = float(tactical_params["dir_intercept"])
    dir_temp = max(float(tactical_params.get("dir_temperature", 1.0) or 1.0), 1e-3)
    raw_dir_logit = X_dir_s @ dir_coef
    p_bull_given_brk = _sigmoid((raw_dir_logit + dir_inter) / dir_temp)
    dir_norm = float(np.linalg.norm(dir_coef))
    z_signal = (raw_dir_logit / dir_norm) if dir_norm > 1e-8 else np.zeros(n_out, dtype=np.float64)

    p_range = 1.0 - p_breakout
    p_bull = p_breakout * p_bull_given_brk
    p_bear = p_breakout * (1.0 - p_bull_given_brk)

    excursion_mode = str(tactical_params.get("excursion_mode", "") or "")

    def _eval_linear_pos(
        coef_key: str,
        inter_key: str,
        scale_key: str,
        min_sigma_mult: float,
        lo_abs: float,
        hi_abs: float,
    ) -> np.ndarray:
        coef = np.asarray(tactical_params[coef_key], dtype=np.float64)
        inter = float(tactical_params[inter_key])
        sc = float(tactical_params.get(scale_key, 1.0) or 1.0)
        if excursion_mode == "affine_return":
            raw = (X_exc_s @ coef + inter) * sc
            return np.clip(raw, lo_abs, hi_abs)
        ratio = np.maximum(X_exc_s @ coef + inter, float(min_sigma_mult))
        raw = ratio * np.maximum(sigma_5d, 1e-4) * sc
        return np.clip(raw, np.maximum(float(min_sigma_mult) * sigma_5d, lo_abs), hi_abs)

    if excursion_mode == "affine_return":
        mfe_5d = _eval_linear_pos("mfe_coef", "mfe_intercept", "mfe_scale", 0.15, 0.005, 0.25)
        mae_5d = _eval_linear_pos("mae_coef", "mae_intercept", "mae_scale", 0.15, 0.005, 0.25)
        cond_bull_ret = _eval_linear_pos("cond_bull_coef", "cond_bull_intercept", "cond_bull_scale", 0.45, 0.008, 0.20)
        cond_bear_ret = _eval_linear_pos("cond_bear_coef", "cond_bear_intercept", "cond_bear_scale", 0.45, 0.008, 0.20)
    else:
        mfe_5d = _eval_linear_pos("mfe_coef", "mfe_intercept", "mfe_scale", 0.15, 0.002, 0.30)
        mae_5d = _eval_linear_pos("mae_coef", "mae_intercept", "mae_scale", 0.15, 0.002, 0.30)
        cond_bull_ret = _eval_linear_pos("cond_bull_coef", "cond_bull_intercept", "cond_bull_scale", 0.45, 0.004, 0.25)
        cond_bear_ret = _eval_linear_pos("cond_bear_coef", "cond_bear_intercept", "cond_bear_scale", 0.45, 0.004, 0.25)
    excursion_asymmetry = mfe_5d / np.maximum(mae_5d, 1e-4)

    # Honest unconditional expectation from calibrated 3-class probabilities and
    # settled-breakout conditional magnitudes (E[R | Range] ~ 0).
    expected_return_unconditional = np.clip(
        p_bull * cond_bull_ret - p_bear * cond_bear_ret,
        -0.12,
        0.12,
    )

    skew_tilt = np.clip(
        0.80 * (p_bull - p_bear) + 0.30 * np.log(np.maximum(excursion_asymmetry, 1e-4)),
        -0.35,
        0.35,
    )

    d_thr = float(tactical_params.get("dir_prob_threshold", DEFAULT_DIR_PROB_THRESHOLD) or DEFAULT_DIR_PROB_THRESHOLD)
    raw_shift = tactical_params.get("min_dir_shift")
    d_shift = float(DEFAULT_MIN_DIR_SHIFT if raw_shift is None else raw_shift)
    p_mgn = float(tactical_params.get("prob_margin", DEFAULT_PROB_MARGIN) or DEFAULT_PROB_MARGIN)
    b_thr = float(tactical_params.get("min_breakout_prob", DEFAULT_MIN_BREAKOUT_PROB) or DEFAULT_MIN_BREAKOUT_PROB)
    raw_sig_z = tactical_params.get("min_signal_z")
    min_sig_z = float(0.0 if raw_sig_z is None else raw_sig_z)
    raw_opp = tactical_params.get("max_pillar_opposition")
    max_pillar_opp = None if raw_opp is None else float(raw_opp)
    dir_feats = list(tactical_params["dir_features"])
    idx_z_dir = dir_feats.index("z_dir") if "z_dir" in dir_feats else None
    idx_z_phys = dir_feats.index("z_phys") if "z_phys" in dir_feats else None
    use_opp_guard = (
        bool(tactical_params.get("physical_pillar_enabled", False))
        and (max_pillar_opp is not None)
        and (max_pillar_opp >= 0.0)
        and (idx_z_dir is not None)
        and (idx_z_phys is not None)
    )

    p_dir_prior = float(_sigmoid(np.array([dir_inter / dir_temp]))[0])
    delta_p_dir = p_bull_given_brk - p_dir_prior

    q50_arr: Optional[np.ndarray] = None
    if stack_q50 is not None:
        raw_q = np.asarray(stack_q50, dtype=np.float64)
        if raw_q.ndim == 0:
            q50_arr = np.full(n_out, float(raw_q), dtype=np.float64)
        else:
            q50_arr = raw_q.reshape(-1)
            if len(q50_arr) != n_out:
                q50_arr = None

    stance_list: list[str] = []
    active = np.zeros(n_out, dtype=bool)
    scen_ret = np.full(n_out, np.nan, dtype=np.float64)
    inval_ret = np.full(n_out, np.nan, dtype=np.float64)
    rr_ratio = np.full(n_out, np.nan, dtype=np.float64)

    for i in range(n_out):
        pb = float(p_bull[i])
        ps = float(p_bear[i])
        pbrk = float(p_breakout[i])
        pbg = float(p_bull_given_brk[i])
        dpd = float(delta_p_dir[i])
        zsig = float(z_signal[i])
        margin = pb - ps
        if (
            pbg >= d_thr
            and dpd >= d_shift
            and margin >= p_mgn
            and pbrk >= b_thr
            and (min_sig_z <= 0.0 or zsig >= min_sig_z)
        ):
            st = "BULLISH"
        elif (
            (1.0 - pbg) >= d_thr
            and (-dpd) >= d_shift
            and (-margin) >= p_mgn
            and pbrk >= b_thr
            and (min_sig_z <= 0.0 or (-zsig) >= min_sig_z)
        ):
            st = "BEARISH"
        else:
            st = "RANGE_BOUND"

        if use_opp_guard and st in ("BULLISH", "BEARISH"):
            sgn = 1.0 if st == "BULLISH" else -1.0
            if (
                float(X_dir_s[i, idx_z_dir]) * sgn < -max_pillar_opp
                or float(X_dir_s[i, idx_z_phys]) * sgn < -max_pillar_opp
            ):
                st = "RANGE_BOUND"

        if q50_arr is not None and np.isfinite(q50_arr[i]):
            q50_i = float(q50_arr[i])
            if st == "BULLISH" and q50_i <= -0.005:
                if pbg < d_thr + 0.04:
                    st = "RANGE_BOUND"
            elif st == "BEARISH" and q50_i >= 0.005:
                if (1.0 - pbg) < d_thr + 0.04:
                    st = "RANGE_BOUND"

        stance_list.append(st)
        inv_mult = float(tactical_params.get("invalidation_mult", 0.80) or 0.80)
        if st == "BULLISH":
            active[i] = True
            tgt = float(cond_bull_ret[i])
            inv = -inv_mult * float(mae_5d[i])
            scen_ret[i] = tgt
            inval_ret[i] = inv
            rr_ratio[i] = tgt / max(abs(inv), 1e-4)
        elif st == "BEARISH":
            active[i] = True
            tgt = -float(cond_bear_ret[i])
            inv = inv_mult * float(mfe_5d[i])
            scen_ret[i] = tgt
            inval_ret[i] = inv
            rr_ratio[i] = abs(tgt) / max(abs(inv), 1e-4)

    return {
        "p_bear": p_bear,
        "p_range": p_range,
        "p_bull": p_bull,
        "p_breakout": p_breakout,
        "p_bull_given_brk": p_bull_given_brk,
        "mfe_5d": mfe_5d,
        "mae_5d": mae_5d,
        "excursion_asymmetry": excursion_asymmetry,
        "cond_bull_ret": cond_bull_ret,
        "cond_bear_ret": cond_bear_ret,
        "expected_return_unconditional": expected_return_unconditional,
        "skew_tilt": skew_tilt,
        "stance": np.asarray(stance_list, dtype=object),
        "signal_active": active,
        "primary_scenario_return": scen_ret,
        "invalidation_return": inval_ret,
        "risk_reward_ratio": rr_ratio,
        "sigma_5d": sigma_5d,
    }


def _log_to_simple(val: float) -> float:
    return float(math.expm1(float(np.clip(val, -0.8, 0.8))))


def predict_latest_tactical_5d(
    df: pd.DataFrame,
    tactical_params: Optional[Mapping[str, Any]],
    *,
    har_gjr_params: Optional[Mapping[str, Any]] = None,
    stack_q50: Optional[float] = None,
    reference_price: Optional[float] = None,
) -> Optional[dict[str, Any]]:
    """Evaluate latest bar tactical 5D scenario block for API / UI / commentary (fail-open)."""
    if df is None or df.empty or not is_valid_tactical_5d_params(tactical_params):
        return None
    try:
        out = predict_tactical_5d(
            df,
            tactical_params,
            har_gjr_params=har_gjr_params,
            positions=[len(df) - 1],
            stack_q50=stack_q50,
        )
    except Exception as exc:
        logger.debug("Latest tactical_5d inference skipped (fail-open): %s", exc)
        return None

    stance = str(out["stance"][0])
    signal_active = bool(out["signal_active"][0])
    mfe_log = float(out["mfe_5d"][0])
    mae_log = float(out["mae_5d"][0])
    cond_bull_log = float(out["cond_bull_ret"][0])
    cond_bear_log = float(out["cond_bear_ret"][0])
    exp_uncond_log = float(out["expected_return_unconditional"][0])
    scen_log = float(out["primary_scenario_return"][0]) if np.isfinite(out["primary_scenario_return"][0]) else None
    inval_log = float(out["invalidation_return"][0]) if np.isfinite(out["invalidation_return"][0]) else None
    rr = float(out["risk_reward_ratio"][0]) if np.isfinite(out["risk_reward_ratio"][0]) else None

    valid_ref = (
        reference_price is not None
        and np.isfinite(float(reference_price))
        and float(reference_price) > 0.0
    )
    ref_px = float(reference_price) if valid_ref else None

    def _px(log_r: Optional[float]) -> Optional[float]:
        if ref_px is None or log_r is None:
            return None
        return round(ref_px * math.exp(float(log_r)), 4)

    return {
        "enabled": True,
        "engine_version": str(tactical_params.get("model_family", "tactical_5d_2pillar_rv20_v7_json")),
        "stance": stance,
        "signal_active": signal_active,
        "prob_bull": round(float(out["p_bull"][0]), 4),
        "prob_range": round(float(out["p_range"][0]), 4),
        "prob_bear": round(float(out["p_bear"][0]), 4),
        "mfe_5d_return": round(_log_to_simple(mfe_log), 6),
        "mae_5d_return": round(_log_to_simple(-mae_log), 6),
        "mfe_5d_price": _px(mfe_log),
        "mae_5d_price": _px(-mae_log),
        "excursion_asymmetry": round(float(out["excursion_asymmetry"][0]), 4),
        "conditional_bull_return": round(_log_to_simple(cond_bull_log), 6),
        "conditional_bear_return": round(_log_to_simple(-cond_bear_log), 6),
        "expected_return_unconditional": round(_log_to_simple(exp_uncond_log), 6),
        "primary_scenario_return": round(_log_to_simple(scen_log), 6) if scen_log is not None else None,
        "primary_scenario_price": _px(scen_log),
        "invalidation_return": round(_log_to_simple(inval_log), 6) if inval_log is not None else None,
        "invalidation_price": _px(inval_log),
        "risk_reward_ratio": round(rr, 3) if rr is not None else None,
        "skew_tilt": round(float(out["skew_tilt"][0]), 4),
        "barrier_kappa": float(tactical_params.get("barrier_kappa", DEFAULT_BARRIER_KAPPA)),
    }
